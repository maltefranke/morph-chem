"""Prior-graph sampling for Morph's native geometric-graph container.

The random-draw order matches the original, so the two agree under the same seed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributions import Categorical

from morph.dataset.core.atomic_data import ChemAtomicData, batch_from_flat
from morph.native import cpu_enabled
from morph.utils.graph_math import complete_graph_layout

if TYPE_CHECKING:
    from morph.dataset.core.vocab import Distributions


# Cache the (fixed) prior categoricals per distributions object with
# validate_args=False: rebuilding + simplex-validating them per __getitem__ cost
# ~6s in the dataloader profile. Construction draws no RNG -> sample stream unchanged.
_PRIOR_CAT_CACHE: dict[int, tuple] = {}


def _prior_categoricals(distributions: Distributions) -> tuple:
    key = id(distributions)
    cats = _PRIOR_CAT_CACHE.get(key)
    if cats is None:
        cats = tuple(
            Categorical(probs=p, validate_args=False)
            for p in (
                distributions.atom_type_distribution,
                distributions.edge_type_distribution,
                distributions.charge_type_distribution,
                distributions.n_atoms_distribution,
            )
        )
        _PRIOR_CAT_CACHE[key] = cats
    return cats


def sample_prior_graph(
    distributions: Distributions,
    n_atoms: int | None = None,
) -> ChemAtomicData:
    """Sample a fully-connected prior graph from the training distributions.

    Atom / charge / edge types are drawn from their categorical priors, and
    coordinates from a centered standard normal.
    """
    cats = _prior_categoricals(distributions)
    if (
        cpu_enabled()
        and isinstance(n_atoms, int)
        and n_atoms >= 2
        and torch.get_default_dtype() == torch.float32
        and torch.get_default_device().type == "cpu"
        and all(p.probs.device.type == "cpu" and p.probs.ndim == 1 for p in cats[:3])
    ):
        edge_index, _, _, triangle = complete_graph_layout(n_atoms)
        coord, atom_types, charge_types, edge_types = torch.ops.morph_native.draw_prior(
            cats[0].probs, cats[2].probs, cats[1].probs, triangle, n_atoms
        )
    else:
        coord, atom_types, charge_types, edge_types, edge_index = _draw(cats, n_atoms)
    return ChemAtomicData(
        positions=coord,
        atom_types=atom_types,
        charge_types=charge_types,
        edge_types=edge_types,
        neighbor_list=edge_index.t().contiguous(),
    )


def _draw(categoricals, n_atoms, generator=None):
    p_atom_types, p_edge_types, p_charge_types, p_n_atoms = categoricals

    if generator is None:
        num_atoms = n_atoms if n_atoms is not None else int(p_n_atoms.sample())
        atom_types = p_atom_types.sample((num_atoms,))
        charge_types = p_charge_types.sample((num_atoms,))
    else:
        num_atoms = (
            n_atoms
            if n_atoms is not None
            else int(torch.multinomial(p_n_atoms, 1, True, generator=generator))
        )
        atom_types = torch.multinomial(
            p_atom_types, num_atoms, True, generator=generator
        ).flatten()
        charge_types = torch.multinomial(
            p_charge_types, num_atoms, True, generator=generator
        ).flatten()

    coord = torch.randn(num_atoms, 3, generator=generator)
    coord = coord - coord.mean(dim=0)

    edge_index, _, _, triu_index = complete_graph_layout(num_atoms)
    num_triu_edges = (num_atoms**2 - num_atoms) // 2
    if generator is None:
        edge_types = p_edge_types.sample((num_triu_edges,))[triu_index]
    else:
        edge_types = torch.multinomial(
            p_edge_types, num_triu_edges, True, generator=generator
        ).flatten()[triu_index]

    return coord, atom_types, charge_types, edge_types, edge_index


def sample_prior_batch(distributions, count, uniform_range=None, *, generator=None):
    """Pack draws directly, preserving the order of the single-graph RNG calls."""
    cats = _prior_categoricals(distributions)
    if generator is not None:
        # Match Categorical.sample's normalized, two-dimensional multinomial
        # input without changing the process-wide CPU RNG in a worker thread.
        cats = tuple(cat.probs.reshape(1, -1) for cat in cats)
    rows, edges, sizes = [], [], []
    offset = 0
    for _ in range(count):
        n = (
            None
            if uniform_range is None
            else int(torch.randint(*uniform_range, (), generator=generator))
        )
        x, a, c, e, ij = _draw(cats, n, generator)
        rows.append((x, a, c, e))
        edges.append(ij + offset)
        sizes.append(x.size(0))
        offset += x.size(0)
    counts = torch.tensor(sizes, dtype=torch.long)
    return batch_from_flat(
        *(torch.cat(items) for items in zip(*rows, strict=True)),
        torch.cat(edges, dim=1),
        torch.repeat_interleave(counts),
        num_graphs=count,
        _already_sorted=True,
        _node_counts=counts,
        _edge_counts=counts * (counts - 1),
    )
