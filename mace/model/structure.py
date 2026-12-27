"""Structure loading, layer/interface segmentation, crystal extraction, and cropping."""

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from numpy.typing import NDArray
import spglib

_ANGSTROM_TO_M = 1e-10
_AMU_TO_KG = 1.66053906660e-27

ATOMIC_NUMBERS: dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20,
    "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
    "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40,
    "Nb": 41, "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60,
    "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81,
    "Pb": 82, "Bi": 83,
}
SYMBOL_BY_Z: dict[int, str] = {z: sym for sym, z in ATOMIC_NUMBERS.items()}

ATOMIC_MASSES_AMU: dict[str, float] = {
    "H": 1.00794, "He": 4.00260, "Li": 6.941, "Be": 9.01218, "B": 10.811, "C": 12.0107,
    "N": 14.0067, "O": 15.9994, "F": 18.9984, "Ne": 20.1797, "Na": 22.98977, "Mg": 24.305,
    "Al": 26.98154, "Si": 28.0855, "P": 30.97376, "S": 32.065, "Cl": 35.453, "Ar": 39.948,
    "K": 39.0983, "Ca": 40.078, "Sc": 44.9559, "Ti": 47.867, "V": 50.9415, "Cr": 51.9961,
    "Mn": 54.93805, "Fe": 55.845, "Co": 58.93319, "Ni": 58.6934, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Ge": 72.64, "As": 74.9216, "Se": 78.96, "Br": 79.904, "Kr": 83.798,
    "Rb": 85.4678, "Sr": 87.62, "Y": 88.90585, "Zr": 91.224, "Nb": 92.90638, "Mo": 95.96,
    "Ru": 101.07, "Rh": 102.9055, "Pd": 106.42, "Ag": 107.8682, "Cd": 112.411, "In": 114.818,
    "Sn": 118.71, "Sb": 121.76, "Te": 127.6, "I": 126.9045, "Cs": 132.9055, "Ba": 137.327,
    "La": 138.9055, "Ce": 140.116, "Hf": 178.49, "Ta": 180.9479, "W": 183.84, "Re": 186.207,
    "Os": 190.23, "Ir": 192.217, "Pt": 195.084, "Au": 196.96657, "Hg": 200.59, "Tl": 204.3833,
    "Pb": 207.2, "Bi": 208.9804,
}

METALLIC_ELEMENTS: frozenset[str] = frozenset({
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
})
TRANSITION_METALS: frozenset[str] = frozenset({
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au",
})

def atomic_mass_amu(symbol: str) -> float:
    """Return atomic mass in amu for a chemical symbol."""
    if symbol in ATOMIC_MASSES_AMU:
        return ATOMIC_MASSES_AMU[symbol]
    from pymatgen.core import Element
    return float(Element(symbol).atomic_mass)

def atomic_number(symbol: str) -> int:
    """Return atomic number Z for a chemical symbol."""
    if symbol in ATOMIC_NUMBERS:
        return ATOMIC_NUMBERS[symbol]
    from pymatgen.core import Element
    return int(Element(symbol).Z)

def is_organic_polymer(composition: dict[str, float]) -> bool:
    """Return True when a composition matches an organic polymer (contains C and H)."""
    elements = set(composition)
    return "C" in elements and "H" in elements and composition["C"] >= 0.15 and composition["H"] >= 0.2

def is_metallic_composition(composition: dict[str, float]) -> bool:
    """Classify whether a phase is metallic (pure/alloy metal or metallic carbide/nitride/boride)."""
    if not composition:
        return False
    elements = set(composition)
    if elements.issubset(METALLIC_ELEMENTS):
        return True
    # Metallic interstitial carbides, nitrides, and borides (e.g., TiC, TiN, WC, ZrC, TiB2).
    if "O" not in elements and "H" not in elements and elements.issubset(TRANSITION_METALS | {"C", "N", "B"}):
        tm_frac = sum(frac for elem, frac in composition.items() if elem in TRANSITION_METALS)
        return tm_frac >= 0.3
    return False

def canonical_phase_name(composition: dict[str, float]) -> str:
    """Build a readable, deterministic phase label from fractional element counts."""
    if not composition:
        return "unknown"
    if len(composition) == 1:
        return next(iter(composition))
    if is_organic_polymer(composition):
        c = composition.get("C", 0.0)
        h = composition.get("H", 0.0)
        o = composition.get("O", 0.0)
        if (c + h + o) >= 0.95 and o > 0.0 and abs(c / o - 2.5) < 0.8 and abs(h / o - 4.0) < 1.2:
            return "PMMA"
    # Sort metals first, then non-metals alphabetically.
    ordered = sorted(composition.items(), key=lambda item: (item[0] not in METALLIC_ELEMENTS, item[0]))
    min_frac = min(frac for _, frac in ordered)
    parts = []
    for elem, frac in ordered:
        ratio = round(frac / min_frac)
        parts.append(elem if ratio == 1 else f"{elem}{ratio}")
    return "".join(parts)

@dataclass(frozen=True)
class AtomStructure:
    """Minimal periodic atomistic structure container (positions and lattice in angstrom)."""

    lattice_angstrom: NDArray[np.float64]
    positions_angstrom: NDArray[np.float64]
    symbols: tuple[str, ...]
    pbc: tuple[bool, bool, bool] = (True, True, True)
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        latt = np.asarray(self.lattice_angstrom, dtype=float)
        pos = np.asarray(self.positions_angstrom, dtype=float)
        syms = tuple(str(s) for s in self.symbols)
        if latt.shape != (3, 3) or not np.isfinite(latt).all() or abs(np.linalg.det(latt)) <= 1e-12:
            raise ValueError("lattice_angstrom must be a finite, non-singular (3, 3) array.")
        if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0 or not np.isfinite(pos).all():
            raise ValueError("positions_angstrom must be a finite, nonempty (N, 3) array.")
        if len(syms) != pos.shape[0]:
            raise ValueError("symbols length must match positions_angstrom row count.")
        pbc_tuple = tuple(bool(x) for x in self.pbc)
        if len(pbc_tuple) != 3:
            raise ValueError("pbc must have three boolean entries.")
        object.__setattr__(self, "lattice_angstrom", latt)
        object.__setattr__(self, "positions_angstrom", pos)
        object.__setattr__(self, "symbols", syms)
        object.__setattr__(self, "pbc", pbc_tuple)

    def __len__(self) -> int:
        return len(self.symbols)

    def volume_angstrom3(self) -> float:
        return float(abs(np.linalg.det(self.lattice_angstrom)))

    def scaled_positions(self) -> NDArray[np.float64]:
        return self.positions_angstrom @ np.linalg.inv(self.lattice_angstrom)

    def masses_amu(self) -> NDArray[np.float64]:
        return np.array([atomic_mass_amu(sym) for sym in self.symbols], dtype=float)

    def density_kg_m3(self) -> float:
        total_mass_kg = float(self.masses_amu().sum()) * _AMU_TO_KG
        return total_mass_kg / (self.volume_angstrom3() * _ANGSTROM_TO_M**3)

    def composition(self, indices: NDArray[np.intp] | None = None) -> dict[str, float]:
        subset = self.symbols if indices is None else [self.symbols[i] for i in indices]
        counts = Counter(subset)
        total = float(len(subset))
        return {elem: count / total for elem, count in sorted(counts.items())}

    def axis_normal_and_area(self, axis: int) -> tuple[NDArray[np.float64], float, float]:
        """Return unit normal n_hat, slab height H (angstrom), and cross-section area A (m^2)."""
        other = [idx for idx in (0, 1, 2) if idx != axis]
        cross = np.cross(self.lattice_angstrom[other[0]], self.lattice_angstrom[other[1]])
        area_a2 = float(np.linalg.norm(cross))
        normal = cross / area_a2
        height = float(np.dot(self.lattice_angstrom[axis], normal))
        if height < 0.0:
            normal = -normal
            height = -height
        return normal, height, area_a2 * _ANGSTROM_TO_M**2

    def to_phonopy_atoms(self) -> Any:
        from phonopy.structure.atoms import PhonopyAtoms
        return PhonopyAtoms(
            symbols=list(self.symbols),
            cell=self.lattice_angstrom,
            scaled_positions=self.scaled_positions() % 1.0,
        )

    def to_ase_atoms(self) -> Any:
        from ase import Atoms
        return Atoms(
            symbols=list(self.symbols),
            positions=self.positions_angstrom,
            cell=self.lattice_angstrom,
            pbc=self.pbc,
        )

    def content_hash(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(np.round(self.lattice_angstrom, 6).tobytes())
        hasher.update(np.round(self.positions_angstrom, 5).tobytes())
        hasher.update(",".join(self.symbols).encode("utf-8"))
        hasher.update(bytes(int(b) for b in self.pbc))
        return hasher.hexdigest()[:16]

def _parse_extxyz(path: Path) -> AtomStructure:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"{path}: invalid extxyz file.")
    n_atoms = int(lines[0].strip())
    header = lines[1]
    lattice_match = re.search(r'Lattice="([^"]+)"', header)
    if lattice_match is None:
        raise ValueError(f"{path}: extxyz header missing Lattice attribute.")
    lattice_vals = [float(val) for val in lattice_match.group(1).split()]
    if len(lattice_vals) != 9:
        raise ValueError(f"{path}: Lattice attribute must contain 9 numbers.")
    lattice = np.asarray(lattice_vals, dtype=float).reshape(3, 3)
    pbc_match = re.search(r'pbc="([^"]+)"', header)
    if pbc_match is not None:
        pbc = tuple(token.upper() in ("T", "TRUE", "1") for token in pbc_match.group(1).split())
    else:
        pbc = (True, True, True)
    symbols: list[str] = []
    positions: list[list[float]] = []
    for line in lines[2 : 2 + n_atoms]:
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"{path}: malformed atomic coordinate line.")
        symbols.append(parts[0])
        positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(symbols) != n_atoms:
        raise ValueError(f"{path}: expected {n_atoms} atoms, found {len(symbols)}.")
    return AtomStructure(
        lattice_angstrom=lattice,
        positions_angstrom=np.asarray(positions, dtype=float),
        symbols=tuple(symbols),
        pbc=pbc,
        info={"source": str(path)},
    )

def write_extxyz(structure: AtomStructure, path: str | Path) -> Path:
    """Write an AtomStructure to an extended-XYZ file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    latt_str = " ".join(f"{val:.10f}" for val in structure.lattice_angstrom.ravel())
    pbc_str = " ".join("T" if flag else "F" for flag in structure.pbc)
    lines = [
        str(len(structure)),
        f'Lattice="{latt_str}" Properties=species:S:1:pos:R:3 pbc="{pbc_str}"',
    ]
    for sym, pos in zip(structure.symbols, structure.positions_angstrom, strict=True):
        lines.append(f"{sym} {pos[0]:.10f} {pos[1]:.10f} {pos[2]:.10f}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target

def load_structure(source: str | Path | AtomStructure | Any) -> AtomStructure:
    """Load an AtomStructure from a CIF, POSCAR, extxyz file, pymatgen Structure, or ASE Atoms."""
    if isinstance(source, AtomStructure):
        return source
    if hasattr(source, "lattice") and hasattr(source, "sites") and hasattr(source, "cart_coords"):
        symbols = tuple(site.specie.symbol for site in source.sites)
        return AtomStructure(
            lattice_angstrom=np.asarray(source.lattice.matrix, dtype=float),
            positions_angstrom=np.asarray(source.cart_coords, dtype=float),
            symbols=symbols,
            pbc=tuple(bool(x) for x in getattr(source.lattice, "pbc", (True, True, True))),
        )
    if hasattr(source, "get_positions") and hasattr(source, "get_cell") and hasattr(source, "get_chemical_symbols"):
        return AtomStructure(
            lattice_angstrom=np.asarray(source.get_cell().array, dtype=float),
            positions_angstrom=np.asarray(source.get_positions(), dtype=float),
            symbols=tuple(source.get_chemical_symbols()),
            pbc=tuple(bool(x) for x in source.get_pbc()),
        )
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Structure file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".extxyz", ".xyz"):
        return _parse_extxyz(path)
    try:
        from pymatgen.core import Structure
        pmg = Structure.from_file(str(path))
        return load_structure(pmg)
    except Exception:
        try:
            from ase.io import read as ase_read
            return load_structure(ase_read(str(path)))
        except Exception as error:
            raise ValueError(f"Unable to parse structure file {path}: {error}") from error

@dataclass(frozen=True)
class LayerSpec:
    """One chemically homogeneous (or intentionally intermixed) slab region."""

    index: int
    name: str
    atom_indices: NDArray[np.intp]
    composition: dict[str, float]
    z_min_angstrom: float
    z_max_angstrom: float
    thickness_angstrom: float
    density_kg_m3: float
    is_metal: bool
    is_crystalline: bool
    is_intermixed: bool
    is_thin_bridge: bool
    primitive_cell: AtomStructure | None = None
    core_structure: AtomStructure | None = None
    used_bulk_override: bool = False

@dataclass(frozen=True)
class InterfaceSpec:
    """One physical interface (possibly spanning an ultra-thin <=8 A adhesion bridge)."""

    left_layer_index: int
    right_layer_index: int
    z_interface_angstrom: float
    left_indices: NDArray[np.intp]
    right_indices: NDArray[np.intp]
    bridge_indices: NDArray[np.intp]
    roughness_m: float
    mismatch_length_m: float
    label: str
    is_virtual_self: bool = False
    exposed_left_count: int = 0
    exposed_right_count: int = 0
    gap_init_angstrom: float | None = None

@dataclass(frozen=True)
class SegmentedStack:
    """Complete structural decomposition of an input cell into layers and interfaces."""

    structure: AtomStructure
    axis: int
    normal: NDArray[np.float64]
    height_angstrom: float
    cross_section_area_m2: float
    has_vacuum: bool
    is_perfect_crystal: bool
    z_coords_angstrom: NDArray[np.float64]
    layers: tuple[LayerSpec, ...]
    interfaces: tuple[InterfaceSpec, ...]
    interlayer_indices: tuple[int, ...]

def _detect_stacking_axis(structure: AtomStructure) -> int:
    frac = structure.scaled_positions() % 1.0
    unique_elems = sorted(set(structure.symbols))
    elem_to_idx = {el: idx for idx, el in enumerate(unique_elems)}
    species_idx = np.array([elem_to_idx[s] for s in structure.symbols], dtype=int)

    scores: list[tuple[float, float, int]] = []
    for axis in (0, 1, 2):
        _, height, _ = structure.axis_normal_and_area(axis)
        z = frac[:, axis] * height
        z_sorted = np.sort(z)
        gaps = np.diff(z_sorted, append=z_sorted[0] + height)
        has_vac = 1.0 if float(np.max(gaps)) > 4.0 else 0.0
        n_bins = min(16, max(4, int(round(height / 3.0))))
        bin_ids = np.minimum((frac[:, axis] * n_bins).astype(int), n_bins - 1)
        comp_rows = []
        for b in range(n_bins):
            mask = bin_ids == b
            if np.any(mask):
                counts = np.bincount(species_idx[mask], minlength=len(unique_elems)).astype(float)
                comp_rows.append(counts / counts.sum())
        comp_var = float(np.var(np.asarray(comp_rows), axis=0).sum()) if len(comp_rows) > 1 else 0.0
        scores.append((comp_var + 0.25 * has_vac, height, axis))
    scores.sort(key=lambda item: (round(item[0], 6), item[1]), reverse=True)
    return scores[0][2]

def _phase_distance(comp_a: dict[str, float], comp_b: dict[str, float]) -> float:
    if is_organic_polymer(comp_a) and is_organic_polymer(comp_b):
        return 0.0
    keys = set(comp_a) | set(comp_b)
    return 0.5 * sum(abs(comp_a.get(k, 0.0) - comp_b.get(k, 0.0)) for k in keys)

def _cluster_z_slices(z: NDArray[np.float64], symbols: tuple[str, ...]) -> list[tuple[NDArray[np.intp], dict[str, float], float, float]]:
    order = np.argsort(z)
    z_sorted = z[order]
    slices: list[list[int]] = [[int(order[0])]]
    z_start = float(z_sorted[0])
    for idx_pos in range(1, len(order)):
        atom_idx = int(order[idx_pos])
        dz_prev = float(z_sorted[idx_pos] - z_sorted[idx_pos - 1])
        dz_span = float(z_sorted[idx_pos] - z_start)
        if dz_prev <= 0.65 and dz_span <= 1.8:
            slices[-1].append(atom_idx)
        else:
            slices.append([atom_idx])
            z_start = float(z_sorted[idx_pos])
    result = []
    for atom_list in slices:
        arr = np.asarray(atom_list, dtype=np.intp)
        counts = Counter(symbols[i] for i in atom_list)
        total = float(len(atom_list))
        comp = {el: cnt / total for el, cnt in sorted(counts.items())}
        result.append((arr, comp, float(z[arr].min()), float(z[arr].max())))
    return result

def _group_atomic_planes(slices: list[tuple[NDArray[np.intp], dict[str, float], float, float]]) -> list[tuple[NDArray[np.intp], dict[str, float], float, float]]:
    """Group strictly alternating stoichiometric crystal planes (e.g. Ga/N or Ti/C) before merging."""
    merged: list[tuple[NDArray[np.intp], dict[str, float], float, float]] = []
    i = 0
    while i < len(slices):
        # Detect ABAB alternating bilayers of two single-species planes within 2.6 A (e.g. wurtzite GaN(0001)).
        if (
            i + 3 < len(slices)
            and len(slices[i][1]) == 1
            and len(slices[i + 1][1]) == 1
            and slices[i][1] != slices[i + 1][1]
            and slices[i + 2][1] == slices[i][1]
            and slices[i + 3][1] == slices[i + 1][1]
            and (slices[i + 1][2] - slices[i][3]) < 2.6
            and (slices[i + 2][2] - slices[i + 1][3]) < 2.6
        ):
            elem_a, elem_b = slices[i][1], slices[i + 1][1]
            j = i
            atoms = []
            while j < len(slices):
                expected = elem_a if ((j - i) % 2 == 0) else elem_b
                if slices[j][1] != expected:
                    break
                if j > i and (slices[j][2] - slices[j - 1][3]) > 3.2:
                    break
                atoms.append(slices[j][0])
                j += 1
            # If an odd-length alternating run ends on a species that continues as a pure crystal
            # (e.g. Ti,C,Ti,C,Ti followed by Ti,Ti,Ti), peel back the trailing plane to the pure lead.
            if (j - i) >= 5 and (j - i) % 2 == 1 and j < len(slices) and slices[j][1] == slices[j - 1][1]:
                j -= 1
                atoms.pop()
            arr = np.concatenate(atoms)
            comp = _combine_compositions(slices[i:j])
            merged.append((arr, comp, slices[i][2], slices[j - 1][3]))
            i = j
            continue
        merged.append(slices[i])
        i += 1
    return merged

def _combine_compositions(slice_group: list[tuple[NDArray[np.intp], dict[str, float], float, float]]) -> dict[str, float]:
    totals: Counter[str] = Counter()
    n_all = 0
    for arr, comp, _, _ in slice_group:
        n = len(arr)
        n_all += n
        for el, frac in comp.items():
            totals[el] += frac * n
    return {el: val / n_all for el, val in sorted(totals.items())}

def _absorb_stray_slices(
    slices: list[tuple[NDArray[np.intp], dict[str, float], float, float]],
) -> list[tuple[NDArray[np.intp], dict[str, float], float, float]]:
    """Absorb sparse 1-2 atom stray slices (e.g. a protruding H atom) so they cannot split layers."""
    if len(slices) < 3:
        return slices
    sizes = [len(item[0]) for item in slices]
    median_size = float(np.median(sizes))
    stray_limit = max(2, int(0.15 * median_size))
    if median_size <= stray_limit:
        return slices

    cleaned = list(slices)
    changed = True
    while changed and len(cleaned) >= 3:
        changed = False
        for i in range(len(cleaned)):
            if len(cleaned[i][0]) > stray_limit:
                continue
            left_idx = i - 1 if i > 0 else None
            right_idx = i + 1 if i + 1 < len(cleaned) else None
            cur_comp = cleaned[i][1]
            # Pick the best absorbing neighbor: prefer an organic polymer for H/C/O stray atoms,
            # else the neighbor with smaller compositional distance, else the closer/larger neighbor.
            candidates: list[tuple[float, float, int]] = []
            for nb in (left_idx, right_idx):
                if nb is None:
                    continue
                nb_comp = cleaned[nb][1]
                # Polymer atoms (H, C, O) protruding into a metal bridge belong to the adjacent polymer.
                poly_bonus = -1.0 if (set(cur_comp).issubset({"H", "C", "O"}) and is_organic_polymer(nb_comp)) else 0.0
                dist_comp = _phase_distance(cur_comp, nb_comp) + poly_bonus
                dz_gap = abs(cleaned[i][2] - cleaned[nb][3]) if nb < i else abs(cleaned[nb][2] - cleaned[i][3])
                candidates.append((dist_comp, dz_gap, nb))
            if not candidates:
                continue
            candidates.sort()
            target = candidates[0][2]
            merged_arr = np.concatenate([cleaned[target][0], cleaned[i][0]])
            merged_comp = _combine_compositions([cleaned[target], cleaned[i]])
            z_lo = min(cleaned[target][2], cleaned[i][2])
            z_hi = max(cleaned[target][3], cleaned[i][3])
            cleaned[target] = (merged_arr, merged_comp, z_lo, z_hi)
            cleaned.pop(i)
            changed = True
            break
    return cleaned

def _merge_regions(
    slices: list[tuple[NDArray[np.intp], dict[str, float], float, float]],
) -> list[tuple[NDArray[np.intp], dict[str, float], float, float]]:
    """Group and merge adjacent same-phase slices without folding top and bottom leads together."""
    if not slices:
        return []
    cleaned = _absorb_stray_slices(slices)
    grouped = _group_atomic_planes(cleaned)
    regions: list[list[tuple[NDArray[np.intp], dict[str, float], float, float]]] = [[grouped[0]]]
    for item in grouped[1:]:
        cur_comp = _combine_compositions(regions[-1])
        if _phase_distance(cur_comp, item[1]) < 0.35:
            regions[-1].append(item)
        else:
            regions.append([item])
    collapsed = []
    for reg in regions:
        arr = np.concatenate([s[0] for s in reg])
        comp = _combine_compositions(reg)
        z_min = float(min(s[2] for s in reg))
        z_max = float(max(s[3] for s in reg))
        collapsed.append((arr, comp, z_min, z_max))
    return collapsed

_ORGANIC_SURFACE_ELEMENTS: frozenset[str] = frozenset({"H", "C", "O", "N", "F", "S", "Cl"})

def _region_from_indices(
    structure: AtomStructure,
    indices: NDArray[np.intp],
    z_coords: NDArray[np.float64],
) -> tuple[NDArray[np.intp], dict[str, float], float, float]:
    counts = Counter(structure.symbols[int(i)] for i in indices)
    total = float(indices.size)
    comp = {el: cnt / total for el, cnt in sorted(counts.items())}
    z_sub = z_coords[indices]
    return indices, comp, float(z_sub.min()), float(z_sub.max())

def _covalently_connected_to_polymer(
    structure: AtomStructure,
    polymer_indices: NDArray[np.intp],
    candidate_indices: NDArray[np.intp],
    axis: int,
    normal: NDArray[np.float64],
    z_coords: NDArray[np.float64],
    *,
    h_bond_cutoff_angstrom: float = 1.35,
    heavy_bond_cutoff_angstrom: float = 1.85,
) -> NDArray[np.bool_]:
    """Return boolean mask of candidate organic atoms covalently bonded (BFS) to polymer_indices."""
    n_cand = candidate_indices.size
    if n_cand == 0 or polymer_indices.size == 0:
        return np.zeros(n_cand, dtype=bool)
    z_cand = z_coords[candidate_indices]
    z_poly = z_coords[polymer_indices]
    near_seed = polymer_indices[(z_poly >= float(z_cand.min()) - 3.5) & (z_poly <= float(z_cand.max()) + 3.5)]
    if near_seed.size == 0:
        return np.zeros(n_cand, dtype=bool)

    other = [ax for ax in (0, 1, 2) if ax != axis]
    ab = structure.lattice_angstrom[other]
    ab_proj = ab - np.outer(ab @ normal, normal)
    frac_2d = (structure.scaled_positions() % 1.0)[:, other]
    is_h = np.array([sym == "H" for sym in structure.symbols], dtype=bool)
    is_org = np.array([sym in _ORGANIC_SURFACE_ELEMENTS for sym in structure.symbols], dtype=bool)

    attached = np.zeros(n_cand, dtype=bool)
    frontier = near_seed[is_org[near_seed]]
    h_cut2 = h_bond_cutoff_angstrom**2
    heavy_cut2 = heavy_bond_cutoff_angstrom**2
    while frontier.size > 0 and not np.all(attached):
        rem_pos = np.nonzero(~attached)[0]
        rem_ids = candidate_indices[rem_pos]
        du = frac_2d[rem_ids, None, :] - frac_2d[None, frontier, :]
        du -= np.rint(du)
        d_xy = np.einsum("ijk,kl->ijl", du, ab_proj)
        dz = z_coords[rem_ids, None] - z_coords[None, frontier]
        d2 = np.sum(d_xy**2, axis=2) + dz**2
        rem_h = is_h[rem_ids][:, None]
        fr_h = is_h[frontier][None, :]
        both_h = rem_h & fr_h
        one_h = rem_h ^ fr_h
        cut2 = np.where(both_h, -1.0, np.where(one_h, h_cut2, heavy_cut2))
        newly = np.any((d2 > 1e-6) & (d2 <= cut2), axis=1)
        if not np.any(newly):
            break
        hit_pos = rem_pos[newly]
        attached[hit_pos] = True
        frontier = candidate_indices[hit_pos]
    return attached

def _attach_covalent_polymer_surface_groups(
    structure: AtomStructure,
    raw_regions: list[tuple[NDArray[np.intp], dict[str, float], float, float]],
    axis: int,
    normal: NDArray[np.float64],
    z_coords: NDArray[np.float64],
) -> list[tuple[NDArray[np.intp], dict[str, float], float, float]]:
    """Attach protruding polymer surface groups (-H, -CH3, etc.) via covalent connectivity.

    Avoids turning polymer surface hydrogens into artificial adhesion bridges while leaving
    physically disconnected interlayers (e.g. graphene or amorphous C across a vdW gap) intact.
    Also cleans <5% single-atom boundary contamination between polymers and adjacent metal bridges.
    """
    if len(raw_regions) < 2 or not any(is_organic_polymer(reg[1]) for reg in raw_regions):
        return raw_regions

    regions = list(raw_regions)
    changed = True
    while changed and len(regions) >= 2:
        changed = False
        for i in range(len(regions)):
            arr_i, comp_i, _, _ = regions[i]
            if is_organic_polymer(comp_i) or not set(comp_i).issubset(_ORGANIC_SURFACE_ELEMENTS):
                continue
            for nb in (i - 1, i + 1):
                if nb < 0 or nb >= len(regions) or not is_organic_polymer(regions[nb][1]):
                    continue
                connected = _covalently_connected_to_polymer(structure, regions[nb][0], arr_i, axis, normal, z_coords)
                if not np.any(connected):
                    continue
                if float(np.mean(connected)) >= 0.80:
                    merged_idx = np.concatenate([regions[nb][0], arr_i])
                    regions[nb] = _region_from_indices(structure, merged_idx, z_coords)
                    regions.pop(i)
                else:
                    merged_idx = np.concatenate([regions[nb][0], arr_i[connected]])
                    regions[nb] = _region_from_indices(structure, merged_idx, z_coords)
                    regions[i] = _region_from_indices(structure, arr_i[~connected], z_coords)
                changed = True
                break
            if changed:
                break

    # Clean trace (<5%) boundary atoms exchanged between an organic polymer and an adjacent metal layer.
    for idx in range(len(regions) - 1):
        left_is_poly = is_organic_polymer(regions[idx][1])
        right_is_poly = is_organic_polymer(regions[idx + 1][1])
        if left_is_poly == right_is_poly:
            continue
        p_i, m_i = (idx, idx + 1) if left_is_poly else (idx + 1, idx)
        arr_p, comp_p, z_p_lo, z_p_hi = regions[p_i]
        arr_m, comp_m, z_m_lo, z_m_hi = regions[m_i]
        metal_frac_m = sum(frac for el, frac in comp_m.items() if el in METALLIC_ELEMENTS)
        if metal_frac_m < 0.85:
            continue
        metal_els = {el for el, frac in comp_m.items() if el in METALLIC_ELEMENTS and frac >= 0.1}

        # Reassign stray metal atoms (<3% of polymer) near the metal boundary back to the metal layer.
        z_edge = z_m_lo if m_i > p_i else z_m_hi
        stray_m_mask = np.array(
            [(structure.symbols[int(a)] in metal_els) and (abs(z_coords[int(a)] - z_edge) <= 3.0) for a in arr_p],
            dtype=bool,
        )
        if np.any(stray_m_mask) and float(np.mean(stray_m_mask)) < 0.03:
            arr_m = np.concatenate([arr_m, arr_p[stray_m_mask]])
            arr_p = arr_p[~stray_m_mask]
            regions[p_i] = _region_from_indices(structure, arr_p, z_coords)
            regions[m_i] = _region_from_indices(structure, arr_m, z_coords)

        # Reassign stray covalently-bonded organic atoms (<5% of metal) back to the polymer.
        org_in_m_pos = np.array([k for k, a in enumerate(arr_m) if structure.symbols[int(a)] in _ORGANIC_SURFACE_ELEMENTS], dtype=np.intp)
        if org_in_m_pos.size > 0 and (org_in_m_pos.size / arr_m.size) < 0.05:
            cand_org = arr_m[org_in_m_pos]
            bonded = _covalently_connected_to_polymer(structure, arr_p, cand_org, axis, normal, z_coords)
            if np.any(bonded):
                move_pos = set(org_in_m_pos[bonded].tolist())
                keep_m = np.array([k not in move_pos for k in range(arr_m.size)], dtype=bool)
                arr_p = np.concatenate([arr_p, cand_org[bonded]])
                arr_m = arr_m[keep_m]
                regions[p_i] = _region_from_indices(structure, arr_p, z_coords)
                regions[m_i] = _region_from_indices(structure, arr_m, z_coords)
    return regions

def _spglib_primitive(
    structure: AtomStructure,
    symprecs: tuple[float, ...] = (5e-2, 1.5e-1, 2.5e-1),
) -> tuple[AtomStructure, int] | None:
    """Return orientation-preserving primitive cell and symmetry operation count, or None."""
    cell = (
        structure.lattice_angstrom,
        structure.scaled_positions() % 1.0,
        np.array([atomic_number(sym) for sym in structure.symbols], dtype=int),
    )
    best: tuple[AtomStructure, int] | None = None
    for symprec in symprecs:
        dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
        prim = spglib.standardize_cell(cell, to_primitive=True, no_idealize=True, symprec=symprec)
        if prim is None or dataset is None:
            continue
        prim_latt, prim_frac, prim_nums = prim
        prim_syms = tuple(SYMBOL_BY_Z[int(z)] for z in prim_nums)
        prim_struct = AtomStructure(
            lattice_angstrom=np.asarray(prim_latt, dtype=float),
            positions_angstrom=np.asarray(prim_frac, dtype=float) @ np.asarray(prim_latt, dtype=float),
            symbols=prim_syms,
            pbc=(True, True, True),
        )
        n_ops = len(dataset.rotations)
        if best is None or len(prim_struct) < len(best[0]):
            best = (prim_struct, n_ops)
        if len(prim_struct) <= 8 and n_ops > 1:
            return prim_struct, n_ops
    return best

def _find_bravais_primitive(
    pos_core: NDArray[np.float64],
    syms_core: list[str],
    a_vec: NDArray[np.float64],
    b_vec: NDArray[np.float64],
    normal: NDArray[np.float64],
    tol: float = 0.35,
) -> AtomStructure | None:
    """Recover an orientation-preserving 3D primitive cell directly from interior pair translations."""
    n = len(pos_core)
    if n < 4:
        return None
    z = pos_core @ normal
    z_lo, z_hi = float(z.min()), float(z.max())
    z_mid = 0.5 * (z_lo + z_hi)
    ab = np.vstack([a_vec, b_vec])
    ab_pinv = np.linalg.pinv(ab)

    by_sym: dict[str, NDArray[np.intp]] = {}
    for idx_local, sym in enumerate(syms_core):
        by_sym.setdefault(sym, []).append(idx_local)  # type: ignore[arg-type]
    by_sym_arr = {sym: np.asarray(idxs, dtype=int) for sym, idxs in by_sym.items()}

    # Anchor on an interior atom near the middle of the layer from the least-abundant species.
    anchor_sym = min(by_sym_arr, key=lambda s: by_sym_arr[s].size)
    anchor_cands = by_sym_arr[anchor_sym]
    anchor = int(anchor_cands[int(np.argmin(np.abs(z[anchor_cands] - z_mid)))])
    r0 = pos_core[anchor]

    shifts_2d = np.array([[ix, iy] for ix in (-1, 0, 1) for iy in (-1, 0, 1)], dtype=float) @ ab
    cand_vecs: list[tuple[float, NDArray[np.float64]]] = []
    for d in pos_core[anchor_cands] - r0:
        imgs = d[None, :] + shifts_2d
        lens = np.linalg.norm(imgs, axis=1)
        for vec, length in zip(imgs, lens, strict=True):
            if 1.3 <= length <= 8.0:
                cand_vecs.append((float(length), vec))
    cand_vecs.sort(key=lambda item: item[0])

    def verify_and_refine(vec: NDArray[np.float64]) -> NDArray[np.float64] | None:
        vz = float(np.dot(vec, normal))
        mask = (z + vz >= z_lo - tol) & (z + vz <= z_hi + tol)
        test_ids = np.nonzero(mask)[0]
        if test_ids.size < max(3, int(0.30 * n)):
            return None
        matched_vecs: list[NDArray[np.float64]] = []
        for idx in test_ids:
            target = pos_core[idx] + vec
            same = by_sym_arr[syms_core[idx]]
            d_all = pos_core[same] - target
            dz_all = d_all @ normal
            near = d_all[np.abs(dz_all) <= tol + 0.2]
            if near.shape[0] == 0:
                continue
            in_pl = near - np.outer(near @ normal, normal)
            uv = in_pl @ ab_pinv
            uv -= np.rint(uv)
            d_img = uv @ ab + np.outer(near @ normal, normal)
            dists = np.linalg.norm(d_img, axis=1)
            best_k = int(np.argmin(dists))
            if dists[best_k] <= tol:
                matched_vecs.append(vec + d_img[best_k])
        if len(matched_vecs) / test_ids.size < 0.85:
            return None
        return np.mean(np.asarray(matched_vecs, dtype=float), axis=0)

    basis: list[NDArray[np.float64]] = []
    for _, cand in cand_vecs:
        if len(basis) == 1:
            if float(np.linalg.norm(np.cross(basis[0], cand))) < 0.8 * float(np.linalg.norm(basis[0])):
                continue
        elif len(basis) == 2:
            vol = abs(float(np.linalg.det(np.vstack([basis[0], basis[1], cand]))))
            area = float(np.linalg.norm(np.cross(basis[0], basis[1])))
            if vol / max(area, 1e-9) < 0.8:
                continue
        refined = verify_and_refine(cand)
        if refined is not None:
            basis.append(refined)
            if len(basis) == 3:
                break
    if len(basis) < 3:
        return None

    prim_latt = np.vstack(basis)
    if np.linalg.det(prim_latt) < 0.0:
        prim_latt[2] = -prim_latt[2]

    # Fold all core atoms into the refined primitive cell and cluster motif sites.
    inv_p = np.linalg.inv(prim_latt)
    frac_all = ((pos_core - r0) @ inv_p) % 1.0
    prim_pos: list[NDArray[np.float64]] = []
    prim_syms: list[str] = []
    for sym, idxs in sorted(by_sym_arr.items()):
        clusters: list[list[NDArray[np.float64]]] = []
        for f_vec in frac_all[idxs]:
            placed = False
            for cl in clusters:
                df = f_vec - cl[0]
                df -= np.rint(df)
                if float(np.linalg.norm(df @ prim_latt)) < 0.55:
                    cl.append(f_vec)
                    placed = True
                    break
            if not placed:
                clusters.append([f_vec])
        max_count = max(len(cl) for cl in clusters)
        for cl in clusters:
            if len(cl) < max(1, int(0.25 * max_count)):
                continue
            ref = cl[0]
            offs = np.array([(x - ref) - np.rint(x - ref) for x in cl], dtype=float)
            mean_f = (ref + offs.mean(axis=0)) % 1.0
            prim_pos.append(mean_f @ prim_latt)
            prim_syms.append(sym)
    if not prim_pos or len(prim_pos) > 16:
        return None
    candidate = AtomStructure(prim_latt, np.asarray(prim_pos, dtype=float), tuple(prim_syms), pbc=(True, True, True))
    reduced = _spglib_primitive(candidate, symprecs=(5e-2, 1.5e-1))
    if reduced is not None and len(reduced[0]) <= len(candidate):
        return reduced[0]
    return candidate

def extract_bulk_primitive_cell(
    structure: AtomStructure,
    atom_indices: NDArray[np.intp],
    axis: int,
    normal: NDArray[np.float64],
    z_coords: NDArray[np.float64],
    *,
    is_perfect_crystal: bool = False,
) -> tuple[bool, AtomStructure | None, AtomStructure]:
    """Classify crystalline vs amorphous and extract an orientation-preserving bulk cell.

    Returns (is_crystalline, primitive_cell_or_None, core_structure).
    """
    comp = structure.composition(atom_indices)
    if is_perfect_crystal:
        if is_organic_polymer(comp):
            return False, None, structure
        reduced = _spglib_primitive(structure)
        if reduced is not None:
            prim_struct, n_ops = reduced
            if len(prim_struct) <= 16 and (n_ops > 1 or len(prim_struct) <= 8):
                return True, prim_struct, structure
        return False, None, structure

    # Build a core slab structure for amorphous/fallback elasticity.
    other = [idx for idx in (0, 1, 2) if idx != axis]
    a_vec, b_vec = structure.lattice_angstrom[other[0]], structure.lattice_angstrom[other[1]]
    z_sub = z_coords[atom_indices]
    z_span = float(z_sub.max() - z_sub.min())
    margin = min(2.0, 0.15 * z_span) if z_span > 10.0 else 0.0
    core_mask = (z_sub >= z_sub.min() + margin - 1e-6) & (z_sub <= z_sub.max() - margin + 1e-6)
    core_idx = atom_indices[core_mask] if int(core_mask.sum()) >= 4 else atom_indices
    z_core = z_coords[core_idx]
    core_height = max(float(z_core.max() - z_core.min()) + 2.0, 3.0)
    core_latt = np.vstack([a_vec, b_vec, normal * core_height])
    core_pos = structure.positions_angstrom[core_idx].copy()
    core_pos -= np.outer(z_core.min() - 1.0, normal)
    core_struct = AtomStructure(
        lattice_angstrom=core_latt,
        positions_angstrom=core_pos,
        symbols=tuple(structure.symbols[i] for i in core_idx),
        pbc=(True, True, True),
    )

    if is_organic_polymer(comp) or len(core_idx) < 4:
        return False, None, core_struct

    pos_core = structure.positions_angstrom[core_idx]
    syms_core = [structure.symbols[i] for i in core_idx]

    # Primary method: direct Bravais translation search on the interior (robust to strain, flips, and thermal jitter).
    bravais_prim = _find_bravais_primitive(pos_core, syms_core, a_vec, b_vec, normal)
    if bravais_prim is not None and len(bravais_prim) <= 16:
        return True, bravais_prim, core_struct

    # Secondary method: search for a 1D vertical repeat vector modulo (a_vec, b_vec) and reduce via spglib.
    ab_mat = np.vstack([a_vec, b_vec])
    ab_pinv = np.linalg.pinv(ab_mat)
    z_order = np.argsort(z_core)
    ref_local = int(z_order[0])
    ref_sym = syms_core[ref_local]
    ref_pos = pos_core[ref_local]
    z_lo, z_hi = float(z_core.min()), float(z_core.max())

    candidates: list[tuple[float, NDArray[np.float64]]] = []
    for k in z_order[1:]:
        if syms_core[k] != ref_sym:
            continue
        vec = pos_core[k] - ref_pos
        dz = float(np.dot(vec, normal))
        if dz < 1.4 or dz > 0.85 * (z_hi - z_lo) + 0.5:
            continue
        in_plane = vec - dz * normal
        uv = in_plane @ ab_pinv
        uv -= np.rint(uv)
        vec_red = uv @ ab_mat + dz * normal
        candidates.append((dz, vec_red))
    candidates.sort(key=lambda item: item[0])

    by_species: dict[str, NDArray[np.intp]] = {}
    for idx_local, sym in enumerate(syms_core):
        by_species.setdefault(sym, []).append(idx_local)  # type: ignore[arg-type]
    by_species_arr = {sym: np.asarray(idxs, dtype=int) for sym, idxs in by_species.items()}

    tested_vecs: list[NDArray[np.float64]] = []
    for dz, shift_vec in candidates:
        if any(np.linalg.norm(shift_vec - prev) < 0.4 for prev in tested_vecs):
            continue
        tested_vecs.append(shift_vec)
        test_mask = z_core <= (z_hi - dz + 0.35)
        test_locals = np.nonzero(test_mask)[0]
        if test_locals.size < 2:
            continue
        hits = 0
        for loc in test_locals:
            target = pos_core[loc] + shift_vec
            same = by_species_arr[syms_core[loc]]
            diff = pos_core[same] - target
            dz_diff = diff @ normal
            near = same[np.abs(dz_diff) < 0.45]
            if near.size == 0:
                continue
            d_near = pos_core[near] - target
            uv = (d_near - np.outer(d_near @ normal, normal)) @ ab_pinv
            uv -= np.rint(uv)
            d_img = uv @ ab_mat + np.outer(d_near @ normal, normal)
            if float(np.min(np.linalg.norm(d_img, axis=1))) <= 0.35:
                hits += 1
        if hits / test_locals.size < 0.88:
            continue

        z_ref = float(z_core[ref_local])
        slab_mask = (z_core >= z_ref - 0.15) & (z_core < z_ref + dz - 0.15)
        slab_locals = np.nonzero(slab_mask)[0]
        if slab_locals.size == 0:
            continue
        sub_latt = np.vstack([a_vec, b_vec, shift_vec])
        sub_pos = pos_core[slab_locals] - ref_pos
        sub_syms = tuple(syms_core[i] for i in slab_locals)
        sub_struct = AtomStructure(
            lattice_angstrom=sub_latt,
            positions_angstrom=sub_pos,
            symbols=sub_syms,
            pbc=(True, True, True),
        )
        reduced = _spglib_primitive(sub_struct)
        if reduced is not None:
            prim_struct, n_ops = reduced
            if len(prim_struct) <= 16 and (n_ops > 1 or len(prim_struct) <= 8):
                return True, prim_struct, core_struct
        if len(sub_struct) <= 8:
            return True, sub_struct, core_struct
    return False, None, core_struct

def _exposed_surface_atoms(
    structure: AtomStructure,
    indices: NDArray[np.intp],
    z_coords: NDArray[np.float64],
    axis: int,
    normal: NDArray[np.float64],
    *,
    side: str,
    max_depth_angstrom: float = 8.0,
    shadow_radius_angstrom: float = 2.6,
    shadow_dz_angstrom: float = 0.45,
) -> NDArray[np.intp]:
    """Identify the 2D exposed surface atoms facing an interface via lateral height shadowing.

    An atom is exposed if no other atom on the same side lies laterally within shadow_radius
    and closer to the interface by more than shadow_dz. This excludes buried sub-planes (such
    as diamond (111) 0.78 A or wurtzite (0001) 0.64 A bilayers) while capturing arbitrary
    multi-angstrom steps and corrugations with no artificial roughness cap.
    """
    if indices.size <= 1:
        return indices
    elev = z_coords[indices] if side == "left" else -z_coords[indices]
    cand_mask = elev >= float(elev.max()) - max_depth_angstrom
    cand_idx = indices[cand_mask]
    cand_h = elev[cand_mask]
    if cand_idx.size <= 1:
        return cand_idx

    other = [ax for ax in (0, 1, 2) if ax != axis]
    ab = structure.lattice_angstrom[other]
    ab_proj = ab - np.outer(ab @ normal, normal)
    frac_2d = (structure.scaled_positions()[cand_idx] % 1.0)[:, other]

    r2_cut = shadow_radius_angstrom**2
    n_cand = cand_idx.size
    shadowed = np.zeros(n_cand, dtype=bool)
    chunk = 256
    for start in range(0, n_cand, chunk):
        end = min(start + chunk, n_cand)
        du = frac_2d[start:end, None, :] - frac_2d[None, :, :]
        du -= np.rint(du)
        d_xy = np.einsum("ijk,kl->ijl", du, ab_proj)
        r2_xy = np.sum(d_xy**2, axis=2)
        higher = cand_h[None, :] > (cand_h[start:end, None] + shadow_dz_angstrom)
        shadowed[start:end] = np.any(higher & (r2_xy < r2_cut), axis=1)
    exposed = cand_idx[~shadowed]
    return exposed if exposed.size > 0 else cand_idx[np.argmax(cand_h) : np.argmax(cand_h) + 1]

def _interface_roughness_and_mismatch(
    structure: AtomStructure,
    left_indices: NDArray[np.intp],
    right_indices: NDArray[np.intp],
    z_coords: NDArray[np.float64],
    z_interface: float,
    area_m2: float,
    left_comp: dict[str, float],
    right_comp: dict[str, float],
    axis: int = 2,
    normal: NDArray[np.float64] | None = None,
    diag: dict[str, int] | None = None,
) -> tuple[float, float]:
    """Compute 2D exposed-surface RMS roughness eta_geom (m) and lattice/mass mismatch eta_mismatch (m)."""
    area_a2 = area_m2 / (_ANGSTROM_TO_M**2)
    n_hat = normal if normal is not None else structure.axis_normal_and_area(axis)[0]
    near_left = _exposed_surface_atoms(structure, left_indices, z_coords, axis, n_hat, side="left")
    near_right = _exposed_surface_atoms(structure, right_indices, z_coords, axis, n_hat, side="right")
    if diag is not None:
        diag["exposed_left_count"] = int(near_left.size)
        diag["exposed_right_count"] = int(near_right.size)
    rms_left = float(np.std(z_coords[near_left])) if near_left.size > 1 else 0.0
    rms_right = float(np.std(z_coords[near_right])) if near_right.size > 1 else 0.0
    eta_geom = math.hypot(rms_left, rms_right) * _ANGSTROM_TO_M

    d_left = math.sqrt(area_a2 / max(near_left.size, 1))
    d_right = math.sqrt(area_a2 / max(near_right.size, 1))
    if _phase_distance(left_comp, right_comp) < 1e-6 and abs(d_left - d_right) < 1e-3:
        eta_mismatch = 0.0
    else:
        m_left = sum(atomic_mass_amu(el) * frac for el, frac in left_comp.items())
        m_right = sum(atomic_mass_amu(el) * frac for el, frac in right_comp.items())
        d_avg = 0.5 * (d_left + d_right)
        mass_contrast = abs(m_left - m_right) / max(m_left + m_right, 1e-12)
        eta_mismatch = 0.5 * math.hypot(d_left - d_right, mass_contrast * d_avg) * _ANGSTROM_TO_M
    return eta_geom, eta_mismatch

def segment_structure(
    structure: AtomStructure,
    *,
    transport_axis: int | str | None = 2,
    thin_bridge_max_angstrom: float = 8.0,
    vacuum_gap_angstrom: float = 4.0,
    left_bulk_structure: AtomStructure | None = None,
    right_bulk_structure: AtomStructure | None = None,
) -> SegmentedStack:
    """Decompose an atomistic structure into bulk layers, interlayers, and interfaces.

    Defaults to transport_axis=2 (the c-axis, matching the challenge harness). Pass
    transport_axis="auto" to infer the stacking axis from compositional variance.
    Optional left_bulk_structure / right_bulk_structure supply clean bulk crystal cells
    (e.g. context['left_cif'] and context['right_cif']) for the outer leads.
    """
    if transport_axis is None or transport_axis == "auto":
        axis = _detect_stacking_axis(structure)
    else:
        axis = int(transport_axis)
    if axis not in (0, 1, 2):
        raise ValueError("transport_axis must be 0, 1, 2, or 'auto'.")
    normal, height, area_m2 = structure.axis_normal_and_area(axis)
    frac = structure.scaled_positions() % 1.0
    z_raw = frac[:, axis] * height

    # Detect vacuum gap and rotate z-origin into the vacuum gap if present.
    z_sorted = np.sort(z_raw)
    gaps = np.diff(z_sorted, append=z_sorted[0] + height)
    max_gap_idx = int(np.argmax(gaps))
    max_gap = float(gaps[max_gap_idx])
    has_vacuum = max_gap > vacuum_gap_angstrom
    if has_vacuum:
        cut = float(z_sorted[max_gap_idx] + 0.5 * max_gap) % height
        z_coords = (z_raw - cut) % height
    else:
        z_coords = z_raw.copy()

    slices = _cluster_z_slices(z_coords, structure.symbols)
    raw_regions = _attach_covalent_polymer_surface_groups(structure, _merge_regions(slices), axis, normal, z_coords)

    # Reunite a single wrapped boundary plane (thickness < 2.5 A at z ~ 0 / height) with its matching
    # opposite-end lead, while preserving genuine repeating stacks like Si/Ge/Si where both ends are real slabs.
    if not has_vacuum and len(raw_regions) >= 3:
        first_span = raw_regions[0][3] - raw_regions[0][2]
        last_span = raw_regions[-1][3] - raw_regions[-1][2]
        if _phase_distance(raw_regions[0][1], raw_regions[-1][1]) < 0.35 and min(first_span, last_span) < 2.5:
            shift = (raw_regions[-1][2] - 0.1) if last_span <= first_span else (raw_regions[0][3] + 0.1)
            z_coords = (z_coords - shift) % height
            slices = _cluster_z_slices(z_coords, structure.symbols)
            raw_regions = _attach_covalent_polymer_surface_groups(structure, _merge_regions(slices), axis, normal, z_coords)

    # Helper to classify an explicit clean bulk CIF (e.g. left_cif / right_cif from context).
    def _bulk_override(ref_struct: AtomStructure | None, layer_comp: dict[str, float]) -> tuple[bool, AtomStructure | None, AtomStructure] | None:
        if ref_struct is None:
            return None
        ref_comp = ref_struct.composition()
        if _phase_distance(ref_comp, layer_comp) > 0.35:
            return None
        if is_organic_polymer(ref_comp):
            return False, None, ref_struct
        reduced = _spglib_primitive(ref_struct)
        if reduced is not None:
            prim_struct, n_ops = reduced
            if len(prim_struct) <= 16 and (n_ops > 1 or len(prim_struct) <= 8):
                return True, prim_struct, ref_struct
        return False, None, ref_struct

    # 0-interface perfect crystal case: route through a virtual self-interface.
    if len(raw_regions) == 1:
        arr, comp, z_min, z_max = raw_regions[0]
        override = _bulk_override(left_bulk_structure, comp) or _bulk_override(right_bulk_structure, comp)
        if override is not None:
            is_cryst, prim, core = override
        else:
            is_cryst, prim, core = extract_bulk_primitive_cell(
                structure, arr, axis, normal, z_coords, is_perfect_crystal=True
            )
        layer = LayerSpec(
            index=0,
            name=canonical_phase_name(comp),
            atom_indices=arr,
            composition=comp,
            z_min_angstrom=z_min,
            z_max_angstrom=z_max,
            thickness_angstrom=height,
            density_kg_m3=structure.density_kg_m3(),
            is_metal=is_metallic_composition(comp),
            is_crystalline=is_cryst,
            is_intermixed=False,
            is_thin_bridge=False,
            primitive_cell=prim,
            core_structure=core,
            used_bulk_override=override is not None,
        )
        z_mid = 0.5 * (z_min + z_max)
        left_half = arr[z_coords[arr] < z_mid]
        right_half = arr[z_coords[arr] >= z_mid]
        virtual = InterfaceSpec(
            left_layer_index=0,
            right_layer_index=0,
            z_interface_angstrom=z_mid,
            left_indices=left_half,
            right_indices=right_half,
            bridge_indices=np.empty(0, dtype=np.intp),
            roughness_m=0.0,
            mismatch_length_m=0.0,
            label=f"{layer.name}/{layer.name} ({'ballistic' if is_cryst else 'bulk'})",
            is_virtual_self=True,
            exposed_left_count=0,
            exposed_right_count=0,
            gap_init_angstrom=0.0,
        )
        return SegmentedStack(
            structure=structure,
            axis=axis,
            normal=normal,
            height_angstrom=height,
            cross_section_area_m2=area_m2,
            has_vacuum=has_vacuum,
            is_perfect_crystal=is_cryst,
            z_coords_angstrom=z_coords,
            layers=(layer,),
            interfaces=(virtual,),
            interlayer_indices=(),
        )

    # Deduplicate periodic mirror symmetry (e.g., [A, I, B, I] -> [A, I, B]) only when leads differ.
    if not has_vacuum and len(raw_regions) == 4:
        if _phase_distance(raw_regions[1][1], raw_regions[3][1]) < 0.25 and _phase_distance(raw_regions[0][1], raw_regions[2][1]) > 0.35:
            raw_regions = raw_regions[:3]

    # Compute midpoint-to-midpoint layer thicknesses and classify each layer.
    n_reg = len(raw_regions)
    midpoints = [0.5 * (raw_regions[i][3] + raw_regions[i + 1][2]) for i in range(n_reg - 1)]
    layers: list[LayerSpec] = []
    for idx, (arr, comp, z_min, z_max) in enumerate(raw_regions):
        left_bound = z_min if idx == 0 else midpoints[idx - 1]
        right_bound = z_max if idx == n_reg - 1 else midpoints[idx]
        thickness_a = max(right_bound - left_bound, z_max - z_min, 1.0)
        mass_kg = sum(atomic_mass_amu(structure.symbols[i]) for i in arr) * _AMU_TO_KG
        density = mass_kg / (area_m2 * thickness_a * _ANGSTROM_TO_M)
        is_interior = 0 < idx < n_reg - 1
        is_poly = is_organic_polymer(comp)
        is_bridge = is_interior and (not is_poly) and (thickness_a <= thin_bridge_max_angstrom)
        is_intermixed = is_interior and (not is_bridge) and (not is_poly) and _is_intermixed_region(
            comp, raw_regions[idx - 1][1], raw_regions[idx + 1][1]
        )
        used_override = False
        if is_bridge:
            is_cryst, prim, core = False, None, None
        else:
            override = None
            if idx == 0:
                override = _bulk_override(left_bulk_structure, comp) or _bulk_override(right_bulk_structure, comp)
            elif idx == n_reg - 1:
                override = _bulk_override(right_bulk_structure, comp) or _bulk_override(left_bulk_structure, comp)
            if override is not None:
                is_cryst, prim, core = override
                used_override = True
            else:
                is_cryst, prim, core = extract_bulk_primitive_cell(
                    structure, arr, axis, normal, z_coords, is_perfect_crystal=False
                )
            if is_intermixed:
                is_cryst, prim = False, None
        layers.append(
            LayerSpec(
                index=idx,
                name=canonical_phase_name(comp),
                atom_indices=arr,
                composition=comp,
                z_min_angstrom=z_min,
                z_max_angstrom=z_max,
                thickness_angstrom=thickness_a,
                density_kg_m3=density,
                is_metal=is_metallic_composition(comp),
                is_crystalline=is_cryst,
                is_intermixed=is_intermixed,
                is_thin_bridge=is_bridge,
                primitive_cell=prim,
                core_structure=core,
                used_bulk_override=used_override,
            )
        )

    # Assemble interfaces, collapsing any consecutive run of thin bridges into ONE combined interface.
    # Because layers[0] and layers[n_reg - 1] are outer leads (never thin bridges), both endpoints of
    # every InterfaceSpec are guaranteed to be non-bridge bulk/interlayer regions.
    interfaces: list[InterfaceSpec] = []
    interlayer_indices: list[int] = []
    idx = 0
    while idx < n_reg - 1:
        left_layer = layers[idx]
        j = idx + 1
        bridge_layers: list[LayerSpec] = []
        while j < n_reg - 1 and layers[j].is_thin_bridge:
            bridge_layers.append(layers[j])
            j += 1
        right_layer = layers[j]
        left_ids = left_layer.atom_indices
        right_ids = right_layer.atom_indices
        if bridge_layers:
            # A thin mixed slice whose elements are purely a subset of left and right leads (e.g. a
            # stepped or rough Al/Si plane) is geometric interface roughness, NOT a foreign adhesion bridge.
            left_els = set(left_layer.composition)
            right_els = set(right_layer.composition)
            foreign_bridges: list[LayerSpec] = []
            extra_left: list[int] = []
            extra_right: list[int] = []
            for bl in bridge_layers:
                if _is_intermixed_region(bl.composition, left_layer.composition, right_layer.composition):
                    for atom_i in bl.atom_indices:
                        sym = structure.symbols[int(atom_i)]
                        in_l, in_r = sym in left_els, sym in right_els
                        if in_l and not in_r:
                            extra_left.append(int(atom_i))
                        elif in_r and not in_l:
                            extra_right.append(int(atom_i))
                        elif z_coords[int(atom_i)] <= 0.5 * (bl.z_min_angstrom + bl.z_max_angstrom):
                            extra_left.append(int(atom_i))
                        else:
                            extra_right.append(int(atom_i))
                else:
                    foreign_bridges.append(bl)
            if extra_left:
                left_ids = np.concatenate([left_ids, np.asarray(extra_left, dtype=np.intp)])
            if extra_right:
                right_ids = np.concatenate([right_ids, np.asarray(extra_right, dtype=np.intp)])
            if foreign_bridges:
                bridge_indices = np.concatenate([bl.atom_indices for bl in foreign_bridges])
                z_int = 0.5 * (foreign_bridges[0].z_min_angstrom + foreign_bridges[-1].z_max_angstrom)
                bridge_names = "/".join(dict.fromkeys(bl.name for bl in foreign_bridges))
                label = f"{left_layer.name}/{bridge_names}/{right_layer.name}"
            else:
                bridge_indices = np.empty(0, dtype=np.intp)
                z_int = 0.5 * (bridge_layers[0].z_min_angstrom + bridge_layers[-1].z_max_angstrom)
                label = f"{left_layer.name}/{right_layer.name}"
        else:
            bridge_indices = np.empty(0, dtype=np.intp)
            z_int = midpoints[idx]
            label = f"{left_layer.name}/{right_layer.name}"
        surf_diag: dict[str, int] = {}
        eta_g, eta_m = _interface_roughness_and_mismatch(
            structure,
            left_ids,
            right_ids,
            z_coords,
            z_int,
            area_m2,
            left_layer.composition,
            right_layer.composition,
            axis=axis,
            normal=normal,
            diag=surf_diag,
        )
        gap_init = (
            float(z_coords[right_ids].min() - z_coords[left_ids].max())
            if (left_ids.size > 0 and right_ids.size > 0)
            else None
        )
        interfaces.append(
            InterfaceSpec(
                left_layer_index=left_layer.index,
                right_layer_index=right_layer.index,
                z_interface_angstrom=z_int,
                left_indices=left_ids,
                right_indices=right_ids,
                bridge_indices=bridge_indices,
                roughness_m=eta_g,
                mismatch_length_m=eta_m,
                label=label,
                exposed_left_count=surf_diag.get("exposed_left_count", 0),
                exposed_right_count=surf_diag.get("exposed_right_count", 0),
                gap_init_angstrom=gap_init,
            )
        )
        idx = j
        if idx < n_reg - 1:
            interlayer_indices.append(idx)

    return SegmentedStack(
        structure=structure,
        axis=axis,
        normal=normal,
        height_angstrom=height,
        cross_section_area_m2=area_m2,
        has_vacuum=has_vacuum,
        is_perfect_crystal=False,
        z_coords_angstrom=z_coords,
        layers=tuple(layers),
        interfaces=tuple(interfaces),
        interlayer_indices=tuple(interlayer_indices),
    )

def _is_intermixed_region(
    comp: dict[str, float],
    left_comp: dict[str, float],
    right_comp: dict[str, float],
) -> bool:
    left_els, right_els, mid_els = set(left_comp), set(right_comp), set(comp)
    return bool(mid_els & left_els) and bool(mid_els & right_els) and mid_els.issubset(left_els | right_els)

def crop_interface_window(
    stack: SegmentedStack,
    interface: InterfaceSpec,
    *,
    half_width_angstrom: float | None = 24.0,
    vacuum_padding_angstrom: float = 20.0,
) -> tuple[AtomStructure, NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]:
    """Extract a local slab window around one interface with vacuum along the transport axis.

    Returns (window_structure, left_local_indices, right_local_indices, bridge_local_indices).
    Default half_width_angstrom=24.0 respects MACE's 24 A force receptive field; pass None for full slab.
    """
    structure = stack.structure
    axis = stack.axis
    normal = stack.normal
    height = stack.height_angstrom
    z0 = interface.z_interface_angstrom
    z_all = stack.z_coords_angstrom

    # Keep only atoms belonging to the left, bridge, and right regions of this interface.
    left_set = set(interface.left_indices.tolist())
    right_set = set(interface.right_indices.tolist())
    bridge_set = set(interface.bridge_indices.tolist())
    active_ids = sorted(left_set | right_set | bridge_set)

    # Signed offset relative to z0 (layers are already contiguous in [0, height]).
    dz = z_all[active_ids] - z0
    if half_width_angstrom is not None:
        keep_mask = np.array(
            [(idx in bridge_set) or (abs(offset) <= half_width_angstrom) for idx, offset in zip(active_ids, dz, strict=True)],
            dtype=bool,
        )
        selected = [idx for idx, flag in zip(active_ids, keep_mask, strict=True) if flag]
        dz_sel = dz[keep_mask]
    else:
        selected = active_ids
        dz_sel = dz

    # Reconstruct Cartesian positions unwrapped cleanly around z0 with vacuum padding along normal.
    other = [idx for idx in (0, 1, 2) if idx != axis]
    a_vec, b_vec = structure.lattice_angstrom[other[0]], structure.lattice_angstrom[other[1]]
    pos = structure.positions_angstrom[selected].copy()
    # Replace normal component with unwrapped z_offset + margin so periodic images never cross-talk.
    z_shift = dz_sel - (pos @ normal)
    min_dz = float(dz_sel.min())
    max_dz = float(dz_sel.max())
    box_height = (max_dz - min_dz) + vacuum_padding_angstrom
    pad = 0.5 * vacuum_padding_angstrom - min_dz
    pos = pos + np.outer(z_shift + pad, normal)

    new_lattice = np.zeros((3, 3), dtype=float)
    new_lattice[other[0]] = a_vec
    new_lattice[other[1]] = b_vec
    new_lattice[axis] = normal * box_height
    pbc_list = [True, True, True]
    pbc_list[axis] = False

    window = AtomStructure(
        lattice_angstrom=new_lattice,
        positions_angstrom=pos,
        symbols=tuple(structure.symbols[i] for i in selected),
        pbc=tuple(pbc_list),  # type: ignore[arg-type]
    )
    local_left = np.array([i for i, orig in enumerate(selected) if orig in left_set], dtype=np.intp)
    local_right = np.array([i for i, orig in enumerate(selected) if orig in right_set], dtype=np.intp)
    local_bridge = np.array([i for i, orig in enumerate(selected) if orig in bridge_set], dtype=np.intp)
    return window, local_left, local_right, local_bridge
