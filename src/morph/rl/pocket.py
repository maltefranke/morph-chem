"""Pocket prompts, bundle priors, and restoration of receptor coordinates."""

from __future__ import annotations

import numpy as np
import torch

from morph.dataset.core.atomic_data import (
    ChemBatch,
    batch_translate,
    iter_geometry,
    make_chem_atomic,
)
from morph.inference.generate import _prior_loader
from morph.utils.graph_math import unsorted_segment_sum


def pocket_from_arrays(positions, elements, module, *, pocket_id=0, lig_center=None):
    """Encode ligand-centered Angstroms using the bundle's protein vocabulary.

    Keep the nearest training-configured number of atoms in original order.
    ``lig_center`` is the translation in Angstroms from this input frame to the
    full receptor frame. An unknown origin remains explicitly unavailable.
    Graph-level metadata survives batching, group replication and topology edits.
    """
    positions = np.asarray(positions, dtype=np.float32)
    elements = np.asarray(elements, dtype=str)
    if elements.ndim != 1 or positions.shape != (len(elements), 3):
        raise ValueError("Expected pocket positions [N, 3] and elements [N]")
    if not len(elements) or not np.isfinite(positions).all():
        raise ValueError("Pocket must contain finite heavy-atom positions")
    if (
        isinstance(pocket_id, bool)
        or not isinstance(pocket_id, (int, np.integer))
        or pocket_id < 0
    ):
        raise ValueError("pocket_id must be a nonnegative integer")
    center = np.zeros(3, dtype=np.float32)
    if lig_center is not None:
        center = np.asarray(lig_center, dtype=np.float32)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("lig_center must be a finite Angstrom vector [3]")
    cap = module.model_config.data.max_pocket_atoms
    if cap is not None and len(positions) > int(cap):
        keep = np.sort(
            np.argsort(np.square(positions).sum(axis=1), kind="stable")[: int(cap)]
        )
        positions, elements = positions[keep], elements[keep]
    tokens = list(module.pocket_vocab.atom_tokens)
    unknown = sorted(set(elements) - set(tokens))
    if unknown:
        raise ValueError(f"Unsupported protein elements: {unknown}")
    metadata = {
        "pocket_id": torch.tensor([pocket_id], dtype=torch.long),
        "lig_center": torch.from_numpy(center.copy()).view(1, 3),
        "has_lig_center": torch.tensor([lig_center is not None]),
    }
    graph = make_chem_atomic(
        x=torch.from_numpy(positions.copy())
        / float(module.distributions.coordinate_std),
        a=torch.tensor([tokens.index(element) for element in elements]),
        c=torch.zeros(len(elements), dtype=torch.long),
        e=torch.empty(0, dtype=torch.long),
        edge_index=torch.empty((2, 0), dtype=torch.long),
    )
    for key, value in metadata.items():
        graph.add_system_property(key, value)
    return graph


def load_pocket_npz(path, module, *, pocket_id=None, lig_center=None):
    """Read bundle-style positions/elements, plus optional ID and receptor origin.

    Explicit arguments override optional ``pocket_id`` and ``lig_center`` arrays
    in the NPZ. The supplied example has no receptor origin: it supports centered
    sampling, but cannot be placed in a receptor until that origin is supplied.
    """
    with np.load(path, allow_pickle=False) as payload:
        if pocket_id is None:
            pocket_id = payload["pocket_id"].item() if "pocket_id" in payload else 0
        if lig_center is None and "lig_center" in payload:
            lig_center = payload["lig_center"]
        return pocket_from_arrays(
            payload["positions"],
            payload["elements"],
            module,
            pocket_id=pocket_id,
            lig_center=lig_center,
        )


def pocket_from_dataset(dataset, index, module):
    """Read a preprocessed CrossDocked pocket without using its ligand as a prior."""
    raw = dataset.get_raw_pocket(index)
    metadata = dataset.get_metadata(index)
    return pocket_from_arrays(
        raw["pos"],
        raw["elem"],
        module,
        pocket_id=index,
        lig_center=metadata["lig_center"],
    )


class PocketPriorLoader:
    """Fresh ligand priors for one fixed pocket, compatible with TFPO grouping.

    Uses the same type/count/coordinate prior as the bundle's production sampler.
    ``replicate_groups`` subsequently repeats each selected initial graph and
    pocket G times; the production sampler draws independent actions per copy.
    As in the QM9 loader, iterating again restarts its private prior RNG stream.
    """

    def __init__(self, module, pocket, *, batch_size, n_updates):
        if batch_size < 2 or n_updates < 1:
            raise ValueError("Pocket priors require batch_size >=2 and n_updates >=1")
        self.pocket = ChemBatch.from_data_list([pocket]).to("cpu").to_data_list()[0]
        cfg = module.model_config.data
        self.priors = _prior_loader(
            module.distributions,
            n_mols=batch_size * n_updates,
            batch_size=batch_size,
            n_atoms_strategy=cfg.n_atoms_strategy,
            uniform_n_atoms_padding=int(cfg.uniform_n_atoms_padding),
        )

    def __len__(self):
        """Return the number of update batches."""
        return len(self.priors)

    def __iter__(self):
        """Attach independent pocket copies to each source batch."""
        for initial, _ in self.priors:
            initial.contexts["pocket"] = ChemBatch.from_data_list(
                [self.pocket.clone() for _ in range(initial.num_graphs)]
            )
            yield initial, initial.clone()


def restore_pocket_frame(trajectory, coordinate_std, *, receptor=False):
    """Copy the terminal molecule into input-pocket or full receptor Angstroms.

    Recentring moves the fixed pocket by exactly the same translations as the
    ligand. Undo their net translation using the original pocket, then optionally
    add its saved ligand/site center. Neither replay states nor metadata is scaled.
    """
    original = trajectory.pocket_initial
    if original is None:
        raise ValueError("Trajectory has no original pocket frame")
    result = trajectory.mol_final.clone()
    final = result.contexts["pocket"]
    if not torch.equal(original.num_nodes_per_graph, final.num_nodes_per_graph):
        raise ValueError("Pocket topology changed during sampling")
    shift = unsorted_segment_sum(
        original.positions - final.positions, final.batch, final.num_graphs
    ) / final.num_nodes_per_graph.unsqueeze(1)
    batch_translate(result, shift)
    for graph in iter_geometry(result):
        graph.positions.mul_(coordinate_std)
    if receptor:
        if "has_lig_center" not in original or not original.has_lig_center.all():
            raise ValueError("Receptor coordinates require a known lig_center")
        batch_translate(result, original.lig_center)
    return result
