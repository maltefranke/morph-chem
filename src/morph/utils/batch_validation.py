"""Ordered CPU validation for the final frame of bulk generation.

Spawned workers receive only NumPy arrays and immutable vocabulary data.
Keep this module independent of the model, Lightning and CUDA.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np

from morph.utils.rdkit_utils import (
    decode_token_graph,
    prediction_is_valid,
    tensors_to_rdkit_mol,
)


def _validate_chunk(tokens, allow_charged, nodes, offsets, x, a, c, edges, labels):
    flags = []
    implicit = "H" not in tokens[0]
    for i in range(len(nodes) - 1):
        start = nodes[i]
        ns = slice(start, nodes[i + 1])
        es = slice(offsets[i], offsets[i + 1])
        if nodes[i + 1] == start:
            flags.append(False)
            continue
        args = decode_token_graph(
            x[ns], a[ns], c[ns], edges[:, es] - start, labels[es], *tokens
        )
        mol = tensors_to_rdkit_mol(*args, implicit_hydrogens=implicit)
        flags.append(prediction_is_valid(mol, allow_charged))
    return flags


def _ready():
    # Import RDKit in parallel with the first GPU batch.
    return True


class BatchValidator:
    """Submit disjoint graph ranges without pickling the model or graph objects."""

    def __init__(self, pool, workers, module):
        self.pool = pool
        self.workers = workers
        vocab = module.vocab
        self.tokens = (
            tuple(vocab.atom_tokens),
            tuple(vocab.edge_tokens),
            tuple(vocab.charge_tokens),
        )
        self.allow_charged = module.allow_charged

    def submit(self, batch):
        """Return futures in attempt order, or fall back for unsupported layouts."""
        if (
            batch.e is None
            or batch.e.ndim != 1
            or batch.c is None
            or batch.num_graphs == 0
            or batch.num_nodes_per_graph.max().item() > 256
        ):
            return None
        labels = batch.e.numpy()
        if labels.dtype != np.int64:
            return None
        nodes = np.cumsum([0, *batch.num_nodes_per_graph.tolist()])
        offsets = np.cumsum([0, *batch.num_edges_per_graph.tolist()])
        # Zero labels contribute nothing to the duplicate-edge sum. Keep both
        # directions and stable graph order, including graphs with no bonds.
        keep = np.flatnonzero(labels)
        offsets = np.searchsorted(keep, offsets)
        edges = batch.edge_index.numpy()[:, keep]
        labels = labels[keep]
        x, a, c = batch.x.numpy(), batch.a.numpy(), batch.c.numpy()
        chunk = (batch.num_graphs + self.workers - 1) // self.workers
        futures = []
        for first in range(0, batch.num_graphs, chunk):
            last = min(first + chunk, batch.num_graphs)
            start, end = nodes[first], nodes[last]
            lo, hi = offsets[first], offsets[last]
            futures.append(
                self.pool.submit(
                    _validate_chunk,
                    self.tokens,
                    self.allow_charged,
                    nodes[first : last + 1] - start,
                    offsets[first : last + 1] - lo,
                    x[start:end],
                    a[start:end],
                    c[start:end],
                    edges[:, lo:hi] - start,
                    labels[lo:hi],
                )
            )
        return futures


@contextmanager
def validation_workers(module, count):
    """Keep the pool local to one prediction run and join on every exit path."""
    available = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    count = min(count, available or 1)
    with ProcessPoolExecutor(
        max_workers=count, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for _ in range(count):
            pool.submit(_ready)
        module._batch_validator = BatchValidator(pool, count, module)
        try:
            yield
        finally:
            del module._batch_validator
