"""Molecule conversion using this repo's explicit/implicit hydrogen policy."""

from copy import copy

import torch

from morph.dataset.core.batch import ChemBatch
from morph.utils.rdkit_utils import (
    decode_token_graph,
    mol_is_valid,
    sanitized_mol_is_valid,
    tensors_to_rdkit_mol,
)


def _ligands(batch, vocab):
    """Transfer ligand fields once per batch and leave the protein on the GPU."""
    atoms, bonds, charges = map(
        tuple, (vocab.atom_tokens, vocab.edge_tokens, vocab.charge_tokens)
    )
    if (
        type(batch) is not ChemBatch
        or not bonds
        or bonds[0] != "<NO_BOND>"
        or batch.c is None
        or batch.e is None
        or batch.e.ndim != 1
        or batch.e.dtype != torch.long
        or batch.max_seqlen > 256
    ):
        for graph in batch.to_data_list():
            yield graph.to_rdkit_mol(atoms, bonds, charges)
        return

    sizes = torch.stack(
        (batch.num_nodes_per_graph, batch.num_edges_per_graph), 1
    ).tolist()
    x, a, c, edges, e = (
        field.detach().cpu().numpy()
        for field in (batch.x, batch.a, batch.c, batch.edge_index, batch.e)
    )
    i = j = 0
    implicit = "H" not in atoms
    for n, m in sizes:
        if n == 0:
            yield None
        else:
            nodes, pairs = slice(i, i + n), slice(j, j + m)
            args = decode_token_graph(
                x[nodes],
                a[nodes],
                c[nodes],
                edges[:, pairs] - i,
                e[pairs],
                atoms,
                bonds,
                charges,
            )
            yield tensors_to_rdkit_mol(*args, implicit_hydrogens=implicit)
        i += n
        j += m


def _iter_valid_mols(module, trajectory):
    cached = getattr(trajectory, "_reward_mols", None)
    if cached is not None:
        yield from cached
        return
    batch = trajectory.mol_final
    # Both ChemBatch conversions fully sanitize fresh molecules. Preserve the
    # defensive copy and sanitization for custom graph implementations.
    check = sanitized_mol_is_valid if type(batch) is ChemBatch else mol_is_valid
    for mol in _ligands(batch, module.vocab):
        valid = mol is not None and check(mol, allow_charged=module.allow_charged)
        yield mol, valid


def share_valid_mols(reward):
    """Share one conversion across wrappers within this invocation only."""

    def evaluate(module, trajectory):
        scored = copy(trajectory)
        scored._reward_mols = tuple(_iter_valid_mols(module, trajectory))
        return reward(module, scored)

    return evaluate


def _as_tensor(values, device):
    return torch.tensor(values, device=device, dtype=torch.float32)
