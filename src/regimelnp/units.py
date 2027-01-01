"""Variable-length functional-unit decomposition for RegimeLNP.

The decomposition follows the manuscript's formulation grammar

    V_i = {Head, Linker, Tail_1, ..., Tail_T, HL, Chol, PEG}

with one fallback unit when an ionisable lipid cannot be split.  It operates on
the intact ionisable-lipid graph; curated LNPDB fragment columns are *not*
required (they are incomplete and encode synthetic precursors rather than
cleaved product fragments).

The algorithm is deterministic:
  * candidate cut bonds are acyclic single bonds adjacent to N/O/S/P or a
    carbonyl carbon;
  * a candidate is cut when one side is a hydrophobic chain (>=5 carbons,
    carbon fraction >=0.80, no N/P);
  * the remaining core is split into Head (basic-amine neighbourhood, radius
    <=2, carbonyl carbons excluded) and Linker (remaining core atoms);
  * all cut valences are capped with hydrogens implicitly by RDKit.

Unit descriptors are the 12 universal physicochemical features from the paper.
Formal charges at pH 7.4 and 5.5 are computed with a transparent, deterministic
Henderson-Hasselbalch estimator over RDKit-detected basic amines and acidic
groups (documented in ``METHODS_REGIME.md``).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

UNIT_TYPE_NAMES = ["head", "linker", "tail", "hl", "chol", "peg", "il"]
TYPE_HEAD, TYPE_LINKER, TYPE_TAIL, TYPE_HL, TYPE_CHOL, TYPE_PEG, TYPE_IL = range(7)

DESC_NAMES = [
    "logp",
    "q_7_4",
    "q_5_5",
    "delta_q",
    "hbd",
    "hba",
    "tpsa",
    "mw",
    "rotb",
    "n_tert_amine",
    "n_sec_amine",
    "frac_csp3",
]


# ---------------------------------------------------------------------------
# Small graph helpers
# ---------------------------------------------------------------------------


def _is_carbonyl_carbon(atom: Chem.Atom) -> bool:
    if atom.GetSymbol() != "C":
        return False
    for b in atom.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE:
            o = b.GetOtherAtom(atom)
            if o.GetSymbol() in {"O", "S"}:
                return True
    return False


def _is_amide_like_nitrogen(mol: Chem.Mol, idx: int) -> bool:
    atom = mol.GetAtomWithIdx(idx)
    if atom.GetSymbol() != "N":
        return False
    for nb in atom.GetNeighbors():
        if nb.GetSymbol() == "S":
            # sulfonamide
            if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nb).GetSymbol() == "O" for b in nb.GetBonds()):
                return True
        if nb.GetSymbol() != "C":
            continue
        for bond in nb.GetBonds():
            other = bond.GetOtherAtom(nb)
            if other.GetIdx() == idx:
                continue
            if bond.GetBondType() == Chem.BondType.DOUBLE and other.GetSymbol() in {"O", "S"}:
                return True
    return False


def _basic_amine_nitrogens(mol: Chem.Mol) -> List[int]:
    out: List[int] = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "N":
            continue
        if atom.GetDegree() > 3:
            continue
        if atom.GetFormalCharge() > 0:
            out.append(atom.GetIdx())
            continue
        if _is_amide_like_nitrogen(mol, atom.GetIdx()):
            continue
        # nitro / N-oxide / azide-like N are not basic amines
        if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetSymbol() == "O" for b in atom.GetBonds()):
            continue
        if atom.GetDegree() == 0:
            continue
        out.append(atom.GetIdx())
    return out


def _components_without_bond(mol: Chem.Mol, bond: Chem.Bond) -> Tuple[List[int], List[int]]:
    n = mol.GetNumAtoms()
    u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
    adj: List[List[int]] = [[] for _ in range(n)]
    for b in mol.GetBonds():
        if b.GetIdx() == bond.GetIdx():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append(j)
        adj[j].append(i)
    seen = [False] * n
    comps: List[List[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        q = deque([start])
        seen[start] = True
        comp = []
        while q:
            i = q.popleft()
            comp.append(i)
            for j in adj[i]:
                if not seen[j]:
                    seen[j] = True
                    q.append(j)
        comps.append(comp)
    # exactly two components because bond is a bridge
    return comps[0], comps[1]


def _tail_like(mol: Chem.Mol, atoms: Sequence[int]) -> bool:
    if len(atoms) < 5:
        return False
    atom_objs = [mol.GetAtomWithIdx(i) for i in atoms]
    syms = [a.GetSymbol() for a in atom_objs]
    n_c = sum(s == "C" for s in syms)
    if n_c < 5:
        return False
    # Hydrophobic chains may carry hydroxyl substituents (e.g. the
    # hydroxylated branched tails common in LNPDB), but must not contain a
    # carbonyl/ester/ether/amine.  Requiring only hydroxyl O avoids cutting a
    # C(=O)-O-C14 acyl fragment twice.
    if any(s in {"N", "P"} for s in syms):
        return False
    for a in atom_objs:
        if a.GetSymbol() == "C":
            if any(
                b.GetBondType() == Chem.BondType.DOUBLE
                and b.GetOtherAtom(a).GetSymbol() in {"O", "S"}
                for b in a.GetBonds()
            ):
                return False
        elif a.GetSymbol() == "O":
            if a.GetDegree() != 1:
                return False
            b = a.GetBonds()[0]
            if b.GetBondType() != Chem.BondType.SINGLE:
                return False
            nb = b.GetOtherAtom(a)
            if nb.GetSymbol() != "C" or _is_carbonyl_carbon(nb):
                return False
        else:
            return False
    return n_c / max(len(atoms), 1) >= 0.75


def _candidate_bond(mol: Chem.Mol, bond: Chem.Bond) -> bool:
    if bond.GetBondType() != Chem.BondType.SINGLE:
        return False
    if bond.IsInRing():
        return False
    a = bond.GetBeginAtom()
    b = bond.GetEndAtom()
    ca, cb = _is_carbonyl_carbon(a), _is_carbonyl_carbon(b)
    ha = a.GetSymbol() in {"N", "O", "S", "P"}
    hb = b.GetSymbol() in {"N", "O", "S", "P"}
    # Never cut an ester/amide/carbonate C(=O)-heteroatom bond or a
    # heteroatom-heteroatom bond: these would isolate single atoms once the
    # adjacent O-alkyl / N-alkyl bonds are also cut.
    if (ca and hb) or (cb and ha) or (ha and hb):
        return False
    return ca or cb or ha or hb


def _find_cut_bonds(mol: Chem.Mol) -> List[int]:
    cuts: List[int] = []
    for bond in mol.GetBonds():
        if not _candidate_bond(mol, bond):
            continue
        a, b = _components_without_bond(mol, bond)
        ta, tb = _tail_like(mol, a), _tail_like(mol, b)
        if ta != tb:  # exactly one hydrophobic tail side
            cuts.append(bond.GetIdx())
    return sorted(set(cuts))


def _bfs(core: Chem.Mol, seeds: Sequence[int], radius: int, blocked: set[int]) -> set[int]:
    dist = {i: 0 for i in seeds}
    q = deque(seeds)
    while q:
        i = q.popleft()
        if dist[i] >= radius:
            continue
        for nb in core.GetAtomWithIdx(i).GetNeighbors():
            j = nb.GetIdx()
            if j in blocked or j in dist:
                continue
            dist[j] = dist[i] + 1
            q.append(j)
    return set(dist)


def _submol_from_atoms(mol: Chem.Mol, atom_indices: Sequence[int]) -> Chem.Mol | None:
    if not atom_indices:
        return None
    rw = Chem.RWMol(mol)
    keep = set(int(i) for i in atom_indices)
    for i in reversed(range(mol.GetNumAtoms())):
        if i not in keep:
            rw.RemoveAtom(i)
    try:
        sub = rw.GetMol()
        Chem.SanitizeMol(sub)
        return sub
    except Exception:
        try:
            sub = rw.GetMol()
            Chem.SanitizeMol(sub, Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE)
            return sub
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Public decomposition
# ---------------------------------------------------------------------------


def decompose_il(smiles: str) -> Dict:
    """Decompose an ionisable lipid into Head, Linker and variable tails.

    Returns a dict with ``units``: list of (type_id, fragment_smiles), plus
    ``tail_count``, ``fallback``, ``n_cut_bonds``.  The intact ionisable lipid
    is *not* returned as a unit unless decomposition cannot be applied.
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return {"units": [], "tail_count": 0, "fallback": True, "n_cut_bonds": 0}
    mol = Chem.RemoveHs(mol)
    if mol.GetNumAtoms() == 0:
        return {"units": [], "tail_count": 0, "fallback": True, "n_cut_bonds": 0}

    cuts = _find_cut_bonds(mol)
    if cuts:
        try:
            frag = Chem.FragmentOnBonds(mol, cuts, addDummies=False)
            mapping: List[Tuple[int, ...]] = []
            frags = Chem.GetMolFrags(
                frag, asMols=True, sanitizeFrags=True, fragsMolAtomMapping=mapping
            )
        except Exception:
            frags = None
            mapping = []
    else:
        frags = None

    if not frags:
        return {
            "units": [(TYPE_IL, Chem.MolToSmiles(mol))],
            "tail_count": 1,
            "fallback": True,
            "n_cut_bonds": 0,
        }

    mols, mappings = frags, mapping
    tail_units: List[Tuple[int, str]] = []
    core_mol = None
    core_map = None
    for m, amap in zip(mols, mappings):
        if _tail_like(mol, amap):
            tail_units.append((TYPE_TAIL, Chem.MolToSmiles(m)))
        else:
            if core_mol is None or m.GetNumHeavyAtoms() > core_mol.GetNumHeavyAtoms():
                core_mol, core_map = m, amap

    if core_mol is None or not tail_units:
        return {
            "units": [(TYPE_IL, Chem.MolToSmiles(mol))],
            "tail_count": 1,
            "fallback": True,
            "n_cut_bonds": 0,
        }

    # Split the core into Head (amine neighbourhood) and Linker (residual).
    seeds = _basic_amine_nitrogens(core_mol)
    if not seeds:
        seeds = [
            a.GetIdx()
            for a in core_mol.GetAtoms()
            if a.GetSymbol() in {"N", "O", "P"}
        ]
    if not seeds:
        seeds = [0]
    blocked = {
        a.GetIdx()
        for a in core_mol.GetAtoms()
        if _is_carbonyl_carbon(a)
    }
    # also block carbonyl oxygens/sulfurs from head BFS
    for a in core_mol.GetAtoms():
        if a.GetSymbol() in {"O", "S"}:
            if any(
                b.GetBondType() == Chem.BondType.DOUBLE and _is_carbonyl_carbon(b.GetOtherAtom(a))
                for b in a.GetBonds()
            ):
                blocked.add(a.GetIdx())
    head_idx = _bfs(core_mol, seeds, radius=3, blocked=blocked)
    if len(head_idx) < 2 and len(seeds) > 0:
        head_idx = _bfs(core_mol, seeds, radius=1, blocked=blocked)
    # Small cores (e.g. ethanolamine headgroups) may legitimately be entirely
    # Head; do not force a one-atom Linker.
    if core_mol.GetNumAtoms() > 8 and len(head_idx) >= 0.85 * core_mol.GetNumAtoms():
        head_idx = _bfs(core_mol, seeds, radius=2, blocked=blocked)
    if core_mol.GetNumAtoms() > 8 and len(head_idx) >= 0.90 * core_mol.GetNumAtoms():
        head_idx = _bfs(core_mol, seeds, radius=1, blocked=blocked) or set(seeds)
    linker_idx = [i for i in range(core_mol.GetNumAtoms()) if i not in head_idx]

    units: List[Tuple[int, str]] = []
    head_mol = _submol_from_atoms(core_mol, sorted(head_idx))
    if head_mol is not None and head_mol.GetNumHeavyAtoms() > 0:
        units.append((TYPE_HEAD, Chem.MolToSmiles(head_mol)))
    linker_mol = _submol_from_atoms(core_mol, linker_idx)
    if linker_mol is not None and linker_mol.GetNumHeavyAtoms() > 0:
        units.append((TYPE_LINKER, Chem.MolToSmiles(linker_mol)))
    # deterministic tail ordering (canonical SMILES); permutation invariance
    # makes ordering irrelevant, but deterministic caches aid reproducibility
    for _, s in sorted(tail_units, key=lambda x: x[1]):
        units.append((TYPE_TAIL, s))

    if not units:
        return {
            "units": [(TYPE_IL, Chem.MolToSmiles(mol))],
            "tail_count": 1,
            "fallback": True,
            "n_cut_bonds": len(cuts),
        }
    return {
        "units": units,
        "tail_count": len(tail_units),
        "fallback": False,
        "n_cut_bonds": len(cuts),
        "core_atoms": len(core_map) if core_map is not None else 0,
    }


# ---------------------------------------------------------------------------
# Descriptors and pH-dependent formal charge proxy
# ---------------------------------------------------------------------------


def _formal_charge_estimate(mol: Chem.Mol, ph: float) -> float:
    """Small transparent pKa-based charge estimator (not a full microstate model)."""
    # Precompute ring/aromatic status
    q = 0.0
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym == "N":
            if _is_amide_like_nitrogen(mol, atom.GetIdx()):
                continue
            if any(
                b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetSymbol() == "O"
                for b in atom.GetBonds()
            ):
                continue
            deg = atom.GetDegree()
            if atom.GetIsAromatic():
                pka = 5.2
            elif any(nb.GetIsAromatic() for nb in atom.GetNeighbors()):
                pka = 4.6
            elif deg >= 4:
                # quaternary ammonium is permanently charged
                q += 1.0
                continue
            elif deg == 3:
                pka = 9.5
            elif deg == 2:
                pka = 10.5
            else:
                pka = 10.6
            if atom.GetFormalCharge() > 0:
                q += 1.0
            else:
                q += 1.0 / (1.0 + 10.0 ** (ph - pka))
        elif sym == "O":
            # carboxylic acid, phosphate/sulfate acidic O handled below
            if atom.GetFormalCharge() < 0:
                q -= 1.0
            elif atom.GetDegree() == 1 and not atom.GetIsAromatic():
                nb = atom.GetNeighbors()[0]
                if nb.GetSymbol() == "C" and any(
                    b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nb).GetSymbol() == "O"
                    for b in nb.GetBonds()
                ):
                    # carboxylic acid OH; subtract probability of deprotonation
                    q -= 1.0 / (1.0 + 10.0 ** (4.5 - ph))
        elif sym == "P":
            # approximate phosphate deprotonation at 7.4 / 5.5
            n_oh = sum(1 for nb in atom.GetNeighbors() if nb.GetSymbol() == "O" and nb.GetDegree() == 1)
            if n_oh >= 1:
                # first deprotonation ~2, second ~7.2
                q -= 1.0 / (1.0 + 10.0 ** (2.0 - ph))
                if n_oh >= 2:
                    q -= 1.0 / (1.0 + 10.0 ** (7.2 - ph))
        elif sym == "S":
            # sulfonic acid
            if any(nb.GetSymbol() == "O" and nb.GetDegree() == 1 for nb in atom.GetNeighbors()):
                q -= 1.0 / (1.0 + 10.0 ** (-1.0 - ph))
    return float(q)


def unit_descriptors(smiles: str | None) -> np.ndarray:
    """12-d descriptor vector for one (capped) functional unit."""
    out = np.zeros(len(DESC_NAMES), dtype=np.float32)
    if not isinstance(smiles, str) or not smiles or smiles in {"NA", "nan"}:
        return out
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return out
    try:
        out[0] = Crippen.MolLogP(mol)
        out[1] = _formal_charge_estimate(mol, 7.4)
        out[2] = _formal_charge_estimate(mol, 5.5)
        out[3] = out[2] - out[1]
        out[4] = rdMolDescriptors.CalcNumHBD(mol)
        out[5] = rdMolDescriptors.CalcNumHBA(mol)
        out[6] = rdMolDescriptors.CalcTPSA(mol)
        out[7] = Descriptors.MolWt(mol)
        out[8] = rdMolDescriptors.CalcNumRotatableBonds(mol)
        n_tert = n_sec = 0
        for atom in mol.GetAtoms():
            if atom.GetSymbol() != "N" or _is_amide_like_nitrogen(mol, atom.GetIdx()):
                continue
            if atom.GetIsAromatic():
                continue
            if atom.GetDegree() == 3:
                n_tert += 1
            elif atom.GetDegree() == 2:
                n_sec += 1
        out[9] = n_tert
        out[10] = n_sec
        out[11] = rdMolDescriptors.CalcFractionCSP3(mol)
    except Exception:
        pass
    return out


def pH_charge(smiles: str, ph: float) -> float:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    return _formal_charge_estimate(mol, ph)


def whole_il_protonation(smiles: str) -> Tuple[float, float, float]:
    """Return (q_7.4, q_5.5, delta_q) for an intact ionisable lipid."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return 0.0, 0.0, 0.0
    q74 = _formal_charge_estimate(mol, 7.4)
    q55 = _formal_charge_estimate(mol, 5.5)
    return q74, q55, q55 - q74
