"""RDKit molecule construction, conversion, and checks.

Includes adaptations from SemlaFlow's semlaflow/util/rdkit.py,
Copyright (c) 2024 Ross Irwin. The upstream MIT notice is retained in
morph/_vendor/licenses/SEMLAFLOW_LICENSE; see morph/_vendor/README.md.
"""

import threading
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdqueries
from scipy.spatial.transform import Rotation

# Silence RDKit's noisy validity/kekulize warnings. These fire once per
# generated molecule during validation and, on a shared Lustre stdout,
# can block every Python thread for minutes -- including the TorchElastic
# rendezvous keep-alive thread, which then times out and kills the job.
RDLogger.DisableLog("rdApp.*")

ArrT = np.ndarray


class PeriodicTable:
    """Thread-safe singleton wrapper for RDKit periodic-table queries."""

    _instance = None

    def __new__(cls):
        """Return the shared periodic-table wrapper instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def __init__(self):
        self._table = Chem.GetPeriodicTable()

        # Just to be certain that vocab objects are thread safe
        self._pt_lock = threading.Lock()

    def atomic_from_symbol(self, symbol: str) -> int:
        """Look up an atomic number under the periodic-table lock."""
        with self._pt_lock:
            symbol = symbol.upper() if len(symbol) == 1 else symbol
            atomic = self._table.GetAtomicNumber(symbol)

        return atomic

    def symbol_from_atomic(self, atomic_num: int) -> str:
        """Look up an element symbol under the periodic-table lock."""
        with self._pt_lock:
            token = self._table.GetElementSymbol(atomic_num)

        return token

    def valence(self, atom: str | int) -> int:
        """Look up the default valence for an element symbol or atomic number."""
        with self._pt_lock:
            valence = self._table.GetDefaultValence(atom)

        return valence


PT = PeriodicTable()

IDX_BOND_MAP = {
    0: "NO_BOND",
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}
BOND_IDX_MAP = {bond: idx for idx, bond in IDX_BOND_MAP.items()}

# IDX_CHARGE_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: -1, 5: -2, 6: -3}
# CHARGE_IDX_MAP = {charge: idx for idx, charge in IDX_CHARGE_MAP.items()}


# TODO merge these with check functions in other files


@lru_cache(maxsize=512)
def _atom_template(symbol: str, charge: int, implicit: bool):
    # RWMol.AddAtom copies its argument. Never expose the template as part of
    # a returned molecule or update it during sanitization.
    atom = Chem.Atom(symbol)
    atom.SetFormalCharge(charge)
    atom.SetNoImplicit(not implicit)
    return atom


def tensors_to_rdkit_mol(
    atom_types: list[str],
    coords: np.ndarray,
    charge_types: list[int],
    edge_types: list[Chem.BondType],
    edge_index: list[tuple[int, int]],
    sanitize: bool = True,
    implicit_hydrogens: bool = False,
):
    mol = Chem.RWMol()

    # Add atoms with formal charges
    for idx, atomic in enumerate(atom_types):
        mol.AddAtom(_atom_template(atomic, charge_types[idx], implicit_hydrogens))

    for edge, edge_type in zip(edge_index, edge_types, strict=True):
        start, end = edge
        mol.AddBond(start, end, edge_type)

    conf = Chem.Conformer(len(atom_types))
    conf.SetPositions(np.ascontiguousarray(coords, dtype=np.float64))
    mol.AddConformer(conf, assignId=True)
    try:
        mol = mol.GetMol()
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        return None

    if sanitize:
        # The fresh atoms already carry the requested hydrogen policy.
        return _sanitize_mol(mol, no_implicit=not implicit_hydrogens)

    return mol


@lru_cache(maxsize=64)
def _triangle(n):
    return np.triu_indices(n, k=1)


def decode_token_graph(
    positions, atoms, charges, edges, labels, atom_tokens, edge_tokens, charge_tokens
):
    """Build RDKit constructor arguments for a CPU graph with no-bond token zero."""
    n = len(atoms)
    atom_names = [atom_tokens[int(index)] for index in atoms]
    formal_charges = [int(charge_tokens[int(index)]) for index in charges]
    bond_indices, bond_types = [], []
    if n > 1:
        rows, cols = _triangle(n)
        dense = np.zeros((n, n), dtype=np.int64)
        src, dst = edges
        if (src < 0).any() or (dst < 0).any():
            raise IndexError("Negative molecular edge index")
        if src.size and max(src.max(), dst.max()) >= n:
            # Match to_dense_adj(max_num_nodes=...) on truncated inputs.
            keep = (src < n) & (dst < n)
            src, dst, labels = src[keep], dst[keep], labels[keep]
        np.add.at(dense, (src, dst), labels)
        indices = dense[rows, cols]
        hit = indices != 0
        bond_indices = np.column_stack((rows[hit], cols[hit])).tolist()
        bond_types = [IDX_BOND_MAP[int(edge_tokens[i])] for i in indices[hit]]
    return atom_names, positions, formal_charges, bond_types, bond_indices


def prediction_is_valid(mol, allow_charged):
    """Keep failures in the output even when RDKit cannot check validity."""
    if mol is None:
        return False
    try:
        return sanitized_mol_is_valid(mol, allow_charged=allow_charged)
    except Exception as exc:
        print(f"Error checking validity of molecule: {exc}")
        return False


def sanitize_mol_correctly(mol: Chem.Mol, *, implicit_hydrogens: bool | None = False):
    """Sanitize in place; None preserves each atom's existing hydrogen policy."""
    for a in mol.GetAtoms():
        if implicit_hydrogens is not None:
            a.SetNoImplicit(not implicit_hydrogens)
        if a.HasProp("_MolFileHCount"):
            a.ClearProp("_MolFileHCount")

    return _sanitize_mol(
        mol, no_implicit=all(a.GetNoImplicit() for a in mol.GetAtoms())
    )


def _sanitize_mol(mol, *, no_implicit):
    flags = Chem.SanitizeFlags.SANITIZE_ALL
    if no_implicit:
        flags &= ~Chem.SanitizeFlags.SANITIZE_ADJUSTHS

    # Explicit-H graphs must not acquire extra H; implicit-H graphs need ADJUSTHS.
    err = Chem.SanitizeMol(
        mol,
        sanitizeOps=flags,
        catchErrors=True,
    )
    if err:  # nonzero bitmask means some step failed
        return None
    return mol


def mol_is_valid(
    mol: Chem.Mol, allow_radical: bool = False, allow_charged: bool = True
) -> bool:
    # Validity is a predicate: do not let sanitization mutate the molecule that
    # subsequent metrics, serialization, or dataset processing will consume.
    if mol is None or mol.GetNumAtoms() == 0:
        return False
    sanitized_mol = sanitize_mol_correctly(Chem.Mol(mol), implicit_hydrogens=None)
    return sanitized_mol_is_valid(sanitized_mol, allow_radical, allow_charged)


# The validity predicate only needs to find one radical. RDKit evaluates
# this single-atom query in C++ and can stop at the first match.
_RADICAL_QUERY = Chem.RWMol()
_RADICAL_QUERY.AddAtom(rdqueries.NumRadicalElectronsGreaterQueryAtom(0))


def sanitized_mol_is_valid(
    mol: Chem.Mol, allow_radical: bool = False, allow_charged: bool = True
) -> bool:
    """Check connectivity, radicals and charge after successful RDKit sanitization."""
    return not (
        mol is None
        or mol.GetNumAtoms() == 0
        or len(Chem.GetMolFrags(mol)) > 1
        or (not allow_radical and mol.HasSubstructMatch(_RADICAL_QUERY))
        or (not allow_charged and Chem.GetFormalCharge(mol) != 0)
    )


def calc_energy(mol: Chem.Mol, per_atom: bool = False, level: str = "MMFF94") -> float:
    """Calculate the energy for an RDKit molecule using the MMFF forcefield

    Evaluate the first conformer on a copy, leaving the original unchanged.

    Args:
        mol (Chem.Mol): RDKit molecule
        per_atom (bool): Whether to normalise by the number of atoms.
        level: Force-field variant; currently only "MMFF94" is supported.

    Returns:
        float: Energy of the molecule or None if the energy could not be calculated
    """

    mol_copy = Chem.Mol(mol)

    try:
        if level == "MMFF94":
            mmff_props = AllChem.MMFFGetMoleculeProperties(
                mol_copy, mmffVariant="MMFF94"
            )
            ff = AllChem.MMFFGetMoleculeForceField(mol_copy, mmff_props, confId=0)
            energy = ff.CalcEnergy()
            energy = energy / mol.GetNumAtoms() if per_atom else energy
    except Exception:
        energy = None

    return energy


def optimise_mol(
    mol: Chem.rdchem.Mol, level: str = "MMFF94", max_iters: int = 1000
) -> Chem.rdchem.Mol:
    """Optimise the conformation of an RDKit molecule

    Optimize the first conformer on a copy, leaving the original unchanged.

    Args:
        mol (Chem.Mol): RDKit molecule
        max_iters (int): Maximum iterations for conformer optimization.
        level: Force-field variant; currently only "MMFF94" is supported.

    Returns:
        Chem.Mol: Optimized copy, or None if the force-field call raises an error.
    """

    mol_copy = Chem.Mol(mol)
    try:
        if level == "MMFF94":
            AllChem.MMFFOptimizeMolecule(mol_copy, maxIters=max_iters)
    except Exception:
        return None

    return mol_copy


def conf_distance(
    mol1: Chem.rdchem.Mol, mol2: Chem.rdchem.Mol, fix_order: bool = True
) -> float:
    """Approximately align two molecules and then calculate RMSD between them

    Alignment and distance use the default conformer of each molecule.

    Args:
        mol1 (Chem.Mol): First molecule to align
        mol2 (Chem.Mol): Second molecule to align
        fix_order (bool): Whether to fix the atom order of the molecules

    Returns:
        float: RMSD between molecules after approximate alignment
    """

    assert len(mol1.GetAtoms()) == len(mol2.GetAtoms())

    if not fix_order:
        raise NotImplementedError

    coords1 = np.array(mol1.GetConformer().GetPositions())
    coords2 = np.array(mol2.GetConformer().GetPositions())

    # Firstly, centre both molecules
    coords1 = coords1 - (coords1.sum(axis=0) / coords1.shape[0])
    coords2 = coords2 - (coords2.sum(axis=0) / coords2.shape[0])

    if coords1.shape[0] == 1:
        # catch the case where the molecule is a single atom
        return 0.0

    else:
        # Find the best rotation alignment between the centred mols
        rotation, _ = Rotation.align_vectors(coords1, coords2)
        aligned_coords2 = rotation.apply(coords2)

        sqrd_dists = (coords1 - aligned_coords2) ** 2
        rmsd = np.sqrt(sqrd_dists.sum(axis=1).mean())
        return rmsd


def smiles_from_mol(
    mol: Chem.rdchem.Mol, canonical: bool = True, explicit_hs: bool = False
) -> str | None:
    """Create a SMILES string from a molecule

    Args:
        mol (Chem.Mol): RDKit molecule object
        canonical (bool): Whether to create a canonical SMILES, default True
        explicit_hs (bool): Add explicit hydrogen atoms before creating the SMILES.
            If False, remove hydrogen atoms. Explicit and implicit hydrogen
            representations can produce different strings.

    Returns:
        str: SMILES string which could be None if the SMILES generation failed
    """

    if mol is None:
        return None

    try:
        mol = Chem.AddHs(mol) if explicit_hs else Chem.RemoveHs(mol)
        smiles = Chem.MolToSmiles(mol, canonical=canonical)
    except Exception:
        smiles = None

    return smiles
