"""Pluggable force engines, Phonopy ir-BZ phonons, amorphous elasticity, and interface stiffness."""

import contextlib
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from benchmarks.amm import IsotropicSolid
from model.structure import (
    AtomStructure,
    InterfaceSpec,
    LayerSpec,
    SegmentedStack,
    crop_interface_window,
    is_organic_polymer,
)
from model.transport import BulkThermalData, InterfaceData, InterlayerData, cahill_pohl_kappa, debye_bulk_data

_EV_TO_J = 1.602176634e-19
_ANGSTROM_TO_M = 1e-10
_EV_A_TO_N = _EV_TO_J / _ANGSTROM_TO_M
_THZ_TO_RAD_S = 2.0 * np.pi * 1e12
_K_B = 1.380649e-23
_HBAR = 6.62607015e-34 / (2.0 * np.pi)

@dataclass(frozen=True)
class ForceResult:
    """Energy (eV) and atomic forces (eV/angstrom) returned by a ForceEngine."""

    energy_ev: float
    forces_ev_angstrom: NDArray[np.float64]

@runtime_checkable
class ForceEngine(Protocol):
    """Minimal protocol implemented by MACE and test/analytic force backends."""

    @property
    def name(self) -> str: ...

    def evaluate(self, structure: AtomStructure) -> ForceResult: ...

class MaceForceEngine:
    """MACE-OMAT-0 / MPA-0 + D3(BJ) universal MLIP force engine with lazy imports and offline weight support."""

    def __init__(
        self,
        model: str = "medium-omat-0",
        *,
        dispersion: bool = True,
        d3_damping: str = "bj",
        device: str | None = None,
        default_dtype: str = "float64",
    ) -> None:
        self._model = str(model)
        self._dispersion = bool(dispersion)
        self._d3_damping = str(d3_damping)
        self._device = device
        self._default_dtype = str(default_dtype)
        self._calc: Any = None
        self._cueq_enabled: bool = False

    @property
    def name(self) -> str:
        tag = Path(self._model).name if Path(self._model).exists() else self._model
        disp = f"+d3{self._d3_damping}" if self._dispersion else ""
        return f"mace:{tag}{disp}:{self._default_dtype}"

    @property
    def cueq_enabled(self) -> bool:
        return self._cueq_enabled

    def _ensure_calculator(self) -> Any:
        if self._calc is not None:
            return self._calc
        # Redirect MACE / cuequivariance / torch_dftd startup banners away from stdout so --json CLIs stay clean.
        with contextlib.redirect_stdout(sys.stderr):
            try:
                import torch
                from mace.calculators import mace_mp
            except ModuleNotFoundError as error:
                raise ImportError("Install mace-torch, ase, and torch-dftd to run MaceForceEngine.") from error
            device = self._device
            if device is None:
                if torch.cuda.is_available():
                    device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            kwargs: dict[str, Any] = {
                "model": self._model,
                "dispersion": self._dispersion,
                "default_dtype": self._default_dtype,
                "device": device,
            }
            if self._dispersion:
                kwargs["dispersion_damping"] = self._d3_damping
                kwargs["dispersion_cutoff"] = 15.0
                kwargs["dispersion_coord_cutoff"] = 12.0
            if device == "cuda":
                try:
                    import cuequivariance_ops_torch  # noqa: F401
                except ImportError:
                    self._cueq_enabled = False
                else:
                    kwargs["enable_cueq"] = True
                    self._cueq_enabled = True
            self._calc = mace_mp(**kwargs)
            self._device_resolved = device
        return self._calc

    def evaluate(self, structure: AtomStructure) -> ForceResult:
        calc = self._ensure_calculator()
        atoms = structure.to_ase_atoms()
        atoms.calc = calc
        forces = np.asarray(atoms.get_forces(), dtype=float)
        energy = float(atoms.get_potential_energy())
        if len(structure) >= 1000 and getattr(self, "_device_resolved", None) == "cuda":
            import torch
            torch.cuda.empty_cache()
        return ForceResult(energy_ev=energy, forces_ev_angstrom=forces)

class HarmonicSpringEngine:
    """Exact harmonic central pair-spring potential for fast offline verification and tests.

    Each species pair (a, b) defines one or more shells (k_r, r0, r_cut) or
    (k_r, r0, r_min, r_max) with radial stiffness k_r (eV/A^2) and equilibrium length r0 (A).
    Forces are exact analytic derivatives summed over all periodic images.
    """

    def __init__(
        self,
        pair_params: dict[tuple[str, str], tuple[float, ...] | list[tuple[float, ...]]],
        *,
        default_pair: tuple[float, float, float] = (1.5, 2.5, 3.3),
        engine_name: str = "harmonic-spring",
    ) -> None:
        self._pairs: dict[tuple[str, str], list[tuple[float, float, float, float]]] = {}
        for (a, b), val in pair_params.items():
            key = (a, b) if a <= b else (b, a)
            shells = [val] if isinstance(val, tuple) else list(val)
            parsed = []
            for shell in shells:
                if len(shell) == 3:
                    parsed.append((float(shell[0]), float(shell[1]), 1e-8, float(shell[2])))
                elif len(shell) == 4:
                    parsed.append((float(shell[0]), float(shell[1]), float(shell[2]), float(shell[3])))
                else:
                    raise ValueError("Each harmonic spring shell must be (k_r, r0, r_cut) or (k_r, r0, r_min, r_max).")
            self._pairs[key] = parsed
        self._default = [(float(default_pair[0]), float(default_pair[1]), 1e-8, float(default_pair[2]))]
        self._name = engine_name

    @property
    def name(self) -> str:
        return self._name

    def _shells_for(self, sym_a: str, sym_b: str) -> list[tuple[float, float, float, float]]:
        key = (sym_a, sym_b) if sym_a <= sym_b else (sym_b, sym_a)
        return self._pairs.get(key, self._default)

    def evaluate(self, structure: AtomStructure) -> ForceResult:
        latt = structure.lattice_angstrom
        syms = structure.symbols
        n = len(syms)
        max_cut = max(
            [self._default[0][3], *(shell[3] for shells in self._pairs.values() for shell in shells)]
        )

        # Determine periodic image range along each lattice vector from perpendicular heights.
        ranges = []
        for axis in range(3):
            if not structure.pbc[axis]:
                ranges.append([0])
            else:
                _, h, _ = structure.axis_normal_and_area(axis)
                n_rep = max(1, int(math.ceil(max_cut / max(h, 1e-6))))
                ranges.append(list(range(-n_rep, n_rep + 1)))
        shifts = np.array(
            [[ix, iy, iz] for ix in ranges[0] for iy in ranges[1] for iz in ranges[2]],
            dtype=float,
        )
        shift_cart = shifts @ latt

        energy = 0.0
        forces = np.zeros((n, 3), dtype=float)
        frac = structure.scaled_positions()
        for axis in range(3):
            if structure.pbc[axis]:
                frac[:, axis] %= 1.0
        wrapped = frac @ latt

        n_shifts = len(shift_cart)
        img_pos = (wrapped[None, :, :] + shift_cart[:, None, :]).reshape(-1, 3)
        img_atom = np.tile(np.arange(n, dtype=np.intp), n_shifts)
        tree_base = cKDTree(wrapped)
        tree_img = cKDTree(img_pos)
        neighbor_lists = tree_base.query_ball_tree(tree_img, r=max_cut)

        i_idx_list: list[NDArray[np.intp]] = []
        j_img_list: list[NDArray[np.intp]] = []
        for i, nbrs in enumerate(neighbor_lists):
            if nbrs:
                arr = np.asarray(nbrs, dtype=np.intp)
                i_idx_list.append(np.full(arr.size, i, dtype=np.intp))
                j_img_list.append(arr)
        if not i_idx_list:
            return ForceResult(energy_ev=0.0, forces_ev_angstrom=forces)

        i_idx = np.concatenate(i_idx_list)
        j_img = np.concatenate(j_img_list)
        j_atom = img_atom[j_img]
        vecs = img_pos[j_img] - wrapped[i_idx]
        dists = np.linalg.norm(vecs, axis=1)
        pos_mask = dists > 1e-8
        i_idx, j_atom, vecs, dists = i_idx[pos_mask], j_atom[pos_mask], vecs[pos_mask], dists[pos_mask]

        sym_arr = np.asarray(syms)
        unique_syms = sorted(set(syms))
        for a_idx, sym_a in enumerate(unique_syms):
            for sym_b in unique_syms[a_idx:]:
                shells = self._shells_for(sym_a, sym_b)
                if sym_a == sym_b:
                    pair_mask = (sym_arr[i_idx] == sym_a) & (sym_arr[j_atom] == sym_b)
                else:
                    pair_mask = ((sym_arr[i_idx] == sym_a) & (sym_arr[j_atom] == sym_b)) | (
                        (sym_arr[i_idx] == sym_b) & (sym_arr[j_atom] == sym_a)
                    )
                if not np.any(pair_mask):
                    continue
                pi = i_idx[pair_mask]
                pv = vecs[pair_mask]
                pd = dists[pair_mask]
                for k_r, r0, r_min, r_max in shells:
                    if k_r == 0.0:
                        continue
                    smask = (pd > r_min) & (pd <= r_max)
                    if not np.any(smask):
                        continue
                    r_sel = pd[smask]
                    dr = r_sel - r0
                    u_sel = pv[smask] / r_sel[:, None]
                    # Every undirected bond (i, j, +S) and (j, i, -S) appears twice across wrapped x img_pos.
                    energy += 0.25 * k_r * float(np.sum(dr**2))
                    np.add.at(forces, pi[smask], (k_r * dr)[:, None] * u_sel)
        return ForceResult(energy_ev=energy, forces_ev_angstrom=forces)

class ReferenceBondSpringEngine:
    """Born-von-Karman harmonic bond engine anchored to a reference equilibrium geometry.

    Each reference bond (i, j, image) with vector r_0 gets exact central (k_r) and shear (k_t)
    restoring forces: F = -k_r * ((du . u) u) - k_t * (du - (du . u) u). Ideal for exact tests
    of Phonopy phonons, bulk elastic moduli, and normal/shear interface stiffness K_perp, K_par.
    """

    def __init__(
        self,
        reference: AtomStructure,
        pair_stiffness: dict[tuple[str, str], tuple[float, float, float]],
        *,
        default_stiffness: tuple[float, float, float] = (2.0, 0.5, 3.2),
        engine_name: str = "bvk-spring",
    ) -> None:
        self._name = engine_name
        self._ref = reference
        self._bonds = _extract_reference_bonds(reference, pair_stiffness, default_stiffness)

    @property
    def name(self) -> str:
        return self._name

    def evaluate(self, structure: AtomStructure) -> ForceResult:
        if len(structure) != len(self._ref):
            raise ValueError("ReferenceBondSpringEngine requires the same atom count as its reference structure.")
        pos = structure.positions_angstrom
        latt = structure.lattice_angstrom
        ref_pos = self._ref.positions_angstrom
        ref_latt = self._ref.lattice_angstrom
        forces = np.zeros_like(pos)
        energy = 0.0
        for i, j, shift, u_hat, k_r, k_t in self._bonds:
            r_cur = pos[j] - pos[i] + shift @ latt
            r_ref = ref_pos[j] - ref_pos[i] + shift @ ref_latt
            du = r_cur - r_ref
            du_par = float(np.dot(du, u_hat)) * u_hat
            du_perp = du - du_par
            f_on_j = -(k_r * du_par + k_t * du_perp)
            pair_scale = 0.5 if i == j else 1.0
            energy += pair_scale * (0.5 * k_r * float(np.dot(du_par, du_par)) + 0.5 * k_t * float(np.dot(du_perp, du_perp)))
            if i != j:
                forces[j] += f_on_j
                forces[i] -= f_on_j
        return ForceResult(energy_ev=energy, forces_ev_angstrom=forces)

def _extract_reference_bonds(
    reference: AtomStructure,
    pair_stiffness: dict[tuple[str, str], tuple[float, float, float]],
    default_stiffness: tuple[float, float, float],
) -> list[tuple[int, int, NDArray[np.float64], NDArray[np.float64], float, float]]:
    pairs = {((a, b) if a <= b else (b, a)): val for (a, b), val in pair_stiffness.items()}
    max_cut = max([default_stiffness[2], *(v[2] for v in pairs.values())])
    latt = reference.lattice_angstrom
    pos = reference.positions_angstrom
    syms = reference.symbols
    ranges = []
    for axis in range(3):
        if not reference.pbc[axis]:
            ranges.append([0])
        else:
            _, h, _ = reference.axis_normal_and_area(axis)
            n_rep = max(1, int(math.ceil(max_cut / max(h, 1e-6))))
            ranges.append(list(range(-n_rep, n_rep + 1)))
    shifts = np.array([[ix, iy, iz] for ix in ranges[0] for iy in ranges[1] for iz in ranges[2]], dtype=float)
    shift_cart = shifts @ latt
    bonds = []
    for i in range(len(syms)):
        for j in range(i, len(syms)):
            key = (syms[i], syms[j]) if syms[i] <= syms[j] else (syms[j], syms[i])
            k_r, k_t, r_cut = pairs.get(key, default_stiffness)
            if k_r == 0.0 and k_t == 0.0:
                continue
            d0 = pos[j] - pos[i]
            vecs = d0[None, :] + shift_cart
            dists = np.linalg.norm(vecs, axis=1)
            for idx in np.nonzero((dists > 1e-8) & (dists <= r_cut))[0]:
                bonds.append((i, j, shifts[idx].copy(), vecs[idx] / dists[idx], float(k_r), float(k_t)))
    return bonds

def _orthonormal_frame(normal: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    n_hat = np.asarray(normal, dtype=float)
    n_hat = n_hat / np.linalg.norm(n_hat)
    trial = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = trial - np.dot(trial, n_hat) * n_hat
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n_hat, e1)
    return n_hat, e1, e2

def _laue_group_cartesian(phonon: Any) -> NDArray[np.float64]:
    from phonopy.structure.symmetry import similarity_transformation
    latt = phonon.primitive.cell
    ops: list[NDArray[np.float64]] = []
    for rot in phonon.primitive_symmetry.pointgroup_operations:
        r_cart = similarity_transformation(latt.T, rot)
        for op in (r_cart, -r_cart):
            if not any(np.allclose(op, existing, atol=1e-7) for existing in ops):
                ops.append(op)
    return np.asarray(ops, dtype=float)

def irbz_incident_flux_histogram(
    phonon: Any,
    normal: NDArray[np.float64],
    mesh_numbers: tuple[int, int, int],
    bin_width_thz: float,
    *,
    gamma_imag_tol_thz: float = 0.05,
    diag: dict[str, Any] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Compute exact full-BZ incident flux phi(omega) via ir-BZ + Laue star expansion.

    Returns (omega_edges_rad_s, phi_m2_s_rad, omega_max_rad_s, debye_temperature_k).
    """
    mesh = phonon.run_mesh(
        list(mesh_numbers),
        is_mesh_symmetry=True,
        is_gamma_center=True,
        with_group_velocities=True,
    )
    freqs_thz = np.asarray(mesh.frequencies, dtype=float)
    qpoints = np.asarray(mesh.qpoints, dtype=float)
    neg_q, neg_b = np.nonzero(freqs_thz < 0.0)
    if diag is not None:
        diag["n_imag_modes"] = int(neg_q.size)
        diag["min_freq_thz"] = float(freqs_thz.min()) if freqs_thz.size > 0 else 0.0
    if neg_q.size:
        at_gamma = np.all(np.abs(qpoints[neg_q] - np.rint(qpoints[neg_q])) <= 1e-6, axis=1)
        near_gamma_tol = (neg_b < 3) & (freqs_thz[neg_q, neg_b] >= -gamma_imag_tol_thz)
        if not np.all((at_gamma & near_gamma_tol) | (freqs_thz[neg_q, neg_b] >= -1e-2)):
            min_freq = float(freqs_thz[neg_q, neg_b].min())
            raise ValueError(f"Unstable imaginary phonon modes detected (min {min_freq:.4f} THz).")
        freqs_thz = np.maximum(freqs_thz, 0.0)

    weights = np.asarray(mesh.weights, dtype=float)
    weights /= weights.sum()
    gv_m_s = np.asarray(mesh.group_velocities, dtype=float) * 100.0
    prim_vol_m3 = float(phonon.primitive.volume) * _ANGSTROM_TO_M**3

    n_hat = np.asarray(normal, dtype=float)
    n_hat /= np.linalg.norm(n_hat)
    r_laue = _laue_group_cartesian(phonon)
    # (R @ v) . n_hat = v . (R.T @ n_hat), averaged across the full Laue group (exact by Orbit-Stabilizer).
    n_stars = r_laue.transpose(0, 2, 1) @ n_hat
    incident_speed = np.maximum(np.tensordot(gv_m_s, n_stars, axes=([2], [1])), 0.0).mean(axis=-1)
    mode_flux = weights[:, None] * incident_speed / prim_vol_m3

    omega = freqs_thz * _THZ_TO_RAD_S
    omega_max = float(max(omega.max(), bin_width_thz * _THZ_TO_RAD_S))
    width = bin_width_thz * _THZ_TO_RAD_S
    n_bins = max(2, int(np.floor(omega_max / width)) + 1)
    edges = np.arange(n_bins + 1, dtype=float) * width
    if omega_max > edges[-1]:
        edges = np.append(edges, edges[-1] + width)
    bin_flux, _ = np.histogram(omega.ravel(), bins=edges, weights=mode_flux.ravel())
    phi = bin_flux / np.diff(edges)

    # Effective Debye temperature from the second moment of the phonon DOS: Theta_D = sqrt(5/3) * hbar * sqrt(<w^2>) / k_B.
    positive = omega > 0.0
    if np.any(positive):
        w_pos = np.broadcast_to(weights[:, None], omega.shape)[positive]
        w2_mean = float(np.sum(w_pos * omega[positive] ** 2) / np.sum(w_pos))
        theta_d = math.sqrt(5.0 / 3.0) * (_HBAR / _K_B) * math.sqrt(w2_mean)
    else:
        theta_d = (_HBAR / _K_B) * omega_max
    return edges, phi, omega_max, float(max(theta_d, 10.0))

def _acoustic_resolution_cutoff(phonon: Any, mesh_numbers: tuple[int, int, int], c_t: float, omega_max: float, bin_width_thz: float) -> float:
    """Return frequency cutoff below which the discrete q-mesh under-resolves the linear acoustic cone."""
    recip_norms = np.linalg.norm(2.0 * np.pi * np.linalg.inv(phonon.primitive.cell).T, axis=1) / _ANGSTROM_TO_M
    dq_max = float(np.max(recip_norms / np.asarray(mesh_numbers, dtype=float)))
    omega_mesh = 1.5 * c_t * dq_max
    omega_min_bins = 2.0 * bin_width_thz * _THZ_TO_RAD_S
    return float(min(max(omega_mesh, omega_min_bins), 0.25 * omega_max, 2.5 * _THZ_TO_RAD_S))

def _adaptive_mesh_numbers(primitive: AtomStructure, target_dq_inv_angstrom: float = 0.06) -> tuple[int, int, int]:
    """Choose reciprocal mesh dimensions targeting uniform q-spacing (~34-40 for 1-2 atom cells)."""
    recip_norms = np.linalg.norm(2.0 * np.pi * np.linalg.inv(primitive.lattice_angstrom).T, axis=1)
    dims = [int(np.clip(math.ceil(norm / target_dq_inv_angstrom), 14, 40)) for norm in recip_norms]
    return dims[0], dims[1], dims[2]

def _anisotropic_acoustic_properties(
    phonon: Any,
    normal: NDArray[np.float64],
    n_dirs: int = 128,
) -> tuple[float, float, float]:
    """Return flux-consistent effective speeds (c_L, c_T) in m/s and exact directional A(n_hat).

    Uses phase speeds c_ph = omega / |q| and group-velocity projections v_g . n_hat over a
    128-point Fibonacci sphere at |q| = 0.01 A^-1, eliminating Jensen and anisotropy bias at 2-10 K.
    """
    golden = math.pi * (3.0 - math.sqrt(5.0))
    latt = np.asarray(phonon.primitive.cell, dtype=float)
    n_hat = np.asarray(normal, dtype=float)
    n_hat = n_hat / np.linalg.norm(n_hat)
    q_cart_mag = 0.01  # 1/A
    q_list = []
    for k in range(n_dirs):
        y = 1.0 - (2.0 * (k + 0.5) / n_dirs)
        r = math.sqrt(max(1.0 - y * y, 0.0))
        theta = golden * k
        u_dir = np.array([math.cos(theta) * r, y, math.sin(theta) * r])
        q_frac = (u_dir * q_cart_mag @ latt.T) / (2.0 * np.pi)
        q_list.append(q_frac.tolist())

    phonon.run_qpoints(q_list, with_group_velocities=True)
    freqs_thz = np.asarray(phonon.qpoints.frequencies, dtype=float)[:, :3]
    gvs_m_s = np.asarray(phonon.qpoints.group_velocities, dtype=float)[:, :3, :] * 100.0
    c_phase = (freqs_thz * _THZ_TO_RAD_S) / (q_cart_mag * 1e10)
    valid = np.all(np.isfinite(c_phase) & (c_phase > 1.0), axis=1) & np.all(np.isfinite(gvs_m_s), axis=(1, 2))
    if not np.any(valid):
        raise ValueError("Unable to extract positive acoustic sound speeds from Phonopy dynamical matrix.")
    c_ph = c_phase[valid]
    gv_val = gvs_m_s[valid]
    vn_pos = np.maximum(gv_val @ n_hat, 0.0)
    a_prefactor = float(np.mean(np.sum(vn_pos / (c_ph**3), axis=1))) / (2.0 * np.pi**2)
    # Inverse-mean-square phase speeds match <c^-2> flux weighting without Jensen bias.
    c_t = float(np.mean(c_ph[:, :2] ** -2) ** (-0.5))
    c_l = max(float(np.mean(c_ph[:, 2] ** -2) ** (-0.5)), c_t * math.sqrt(4.0 / 3.0) * 1.05)
    return c_l, c_t, a_prefactor

def compute_crystalline_bulk(
    primitive: AtomStructure,
    engine: ForceEngine,
    normal: NDArray[np.float64],
    *,
    name: str | None = None,
    is_metal: bool = False,
    mesh_numbers: tuple[int, int, int] | None = None,
    bin_width_thz: float = 0.1,
    min_supercell_angstrom: float = 12.5,
    displacement_angstrom: float = 0.01,
    max_supercell_atoms: int = 512,
    gamma_imag_tol_thz: float = 0.05,
) -> BulkThermalData:
    """Compute crystalline BulkThermalData using Phonopy finite displacements and ir-BZ star expansion."""
    from phonopy import Phonopy

    active_mesh = _adaptive_mesh_numbers(primitive) if mesh_numbers is None else mesh_numbers
    repeats = []
    for axis in range(3):
        _, h, _ = primitive.axis_normal_and_area(axis)
        repeats.append(max(2, int(math.ceil(min_supercell_angstrom / max(h, 1e-6)))))
    while len(primitive) * repeats[0] * repeats[1] * repeats[2] > max_supercell_atoms and max(repeats) > 2:
        max_r = max(repeats)
        # Decrement all axes sharing the maximum repeat together to preserve crystal symmetry (e.g. [7,7,7] -> [6,6,6]).
        for idx in range(3):
            if repeats[idx] == max_r and repeats[idx] > 2:
                repeats[idx] -= 1
    sc_mat = np.diag(repeats)

    phonon = Phonopy(primitive.to_phonopy_atoms(), supercell_matrix=sc_mat, primitive_matrix="P", calculator="vasp")
    phonon.generate_displacements(distance=displacement_angstrom)

    # Subtract equilibrium residual forces on the undisplaced supercell for robustness on unrelaxed cells.
    sc_zero = AtomStructure(
        lattice_angstrom=np.asarray(phonon.supercell.cell, dtype=float),
        positions_angstrom=np.asarray(phonon.supercell.positions, dtype=float),
        symbols=tuple(phonon.supercell.symbols),
        pbc=(True, True, True),
    )
    f0 = engine.evaluate(sc_zero).forces_ev_angstrom

    force_sets = []
    for sc in phonon.supercells_with_displacements:
        sc_struct = AtomStructure(
            lattice_angstrom=np.asarray(sc.cell, dtype=float),
            positions_angstrom=np.asarray(sc.positions, dtype=float),
            symbols=tuple(sc.symbols),
            pbc=(True, True, True),
        )
        force_sets.append(engine.evaluate(sc_struct).forces_ev_angstrom - f0)
    phonon.forces = force_sets
    phonon.produce_force_constants()
    phonon.symmetrize_force_constants()

    hist_diag: dict[str, Any] = {}
    edges, phi, omega_max, theta_d = irbz_incident_flux_histogram(
        phonon, normal, active_mesh, bin_width_thz, gamma_imag_tol_thz=gamma_imag_tol_thz, diag=hist_diag
    )
    c_l, c_t, a_prefactor = _anisotropic_acoustic_properties(phonon, normal)
    density = primitive.density_kg_m3()
    solid = IsotropicSolid(density_kg_m3=density, longitudinal_m_s=c_l, transverse_m_s=c_t)
    omega_ac = _acoustic_resolution_cutoff(phonon, active_mesh, c_t, omega_max, bin_width_thz)

    # Measure bulk interlayer stiffness with the same rigid-shift operator when supported,
    # falling back to elastic-modulus scaling for fixed-size engines.
    v_atom_m3 = (primitive.volume_angstrom3() / len(primitive)) * _ANGSTROM_TO_M**3
    d_eff = v_atom_m3 ** (1.0 / 3.0)
    k_bulk_n = density * c_l**2 / d_eff
    k_bulk_s = density * c_t**2 / d_eff
    k_bulk_source = "elastic_debye"
    try:
        measured_n, measured_s = compute_bulk_slab_stiffness(primitive, engine, normal)
        if measured_n > 0.0 and measured_s > 0.0:
            k_bulk_n, k_bulk_s = measured_n, measured_s
            k_bulk_source = "primitive_slab"
    except (ValueError, RuntimeError):
        pass

    return BulkThermalData(
        name=name or "".join(sorted(set(primitive.symbols))),
        solid=solid,
        omega_edges_rad_s=edges,
        phi_m2_s_rad=phi,
        debye_temperature_k=theta_d,
        omega_max_rad_s=omega_max,
        is_metal=is_metal,
        is_crystalline=True,
        composition=primitive.composition(),
        bulk_stiffness_normal_n_m3=float(k_bulk_n),
        bulk_stiffness_shear_n_m3=float(k_bulk_s),
        acoustic_cutoff_rad_s=omega_ac,
        acoustic_flux_prefactor_m2_s_rad3=a_prefactor,
        primitive_atoms=len(primitive),
        atomic_volume_m3=float(v_atom_m3),
        diagnostics={
            "supercell_repeats": list(repeats),
            "supercell_atoms": int(len(primitive) * repeats[0] * repeats[1] * repeats[2]),
            "mesh_numbers": list(active_mesh),
            "n_imag_modes": hist_diag.get("n_imag_modes", 0),
            "min_freq_thz": round(float(hist_diag.get("min_freq_thz", 0.0)), 4),
            "k_bulk_source": k_bulk_source,
            "f_max_thz": round(float(omega_max / _THZ_TO_RAD_S), 4),
        },
    )

_COVALENT_ELEMENTS: frozenset[str] = frozenset({"H", "B", "C", "N", "O", "F", "P", "S", "Si"})

def _find_covalent_bonds(
    structure: AtomStructure,
    max_bond_angstrom: float = 1.65,
) -> list[tuple[int, int, NDArray[np.float64], float]]:
    """Identify short intramolecular covalent bonds (i, j, lattice_shift, r0) for preconditioning."""
    pos = structure.positions_angstrom
    latt = structure.lattice_angstrom
    syms = structure.symbols
    n = len(syms)
    ranges = [[-1, 0, 1] if p else [0] for p in structure.pbc]
    shifts = np.array([[ix, iy, iz] for ix in ranges[0] for iy in ranges[1] for iz in ranges[2]], dtype=float)
    shift_cart = shifts @ latt
    bonds: list[tuple[int, int, NDArray[np.float64], float]] = []
    for i in range(n):
        if syms[i] not in _COVALENT_ELEMENTS:
            continue
        for j in range(i + 1, n):
            if syms[j] not in _COVALENT_ELEMENTS:
                continue
            vecs = (pos[j] - pos[i])[None, :] + shift_cart
            dists = np.linalg.norm(vecs, axis=1)
            k = int(np.argmin(dists))
            if 0.6 < dists[k] <= max_bond_angstrom:
                bonds.append((i, j, shifts[k].copy(), float(dists[k])))
    return bonds

def _project_covalent_bonds(
    positions: NDArray[np.float64],
    lattice: NDArray[np.float64],
    bonds: list[tuple[int, int, NDArray[np.float64], float]],
    n_sweeps: int = 15,
) -> NDArray[np.float64]:
    """SHAKE-style projection restoring intramolecular covalent bonds to r0 after affine strain."""
    if not bonds:
        return positions
    pos = positions.copy()
    for _ in range(n_sweeps):
        for i, j, shift, r0 in bonds:
            vec = pos[j] - pos[i] + shift @ lattice
            dist = float(np.linalg.norm(vec))
            if dist > 1e-8:
                corr = 0.5 * (dist - r0) * (vec / dist)
                pos[i] += corr
                pos[j] -= corr
    return pos

def _compact_amorphous_core(core: AtomStructure, max_atoms: int) -> AtomStructure:
    """Keep a compact central slab of at most max_atoms so relaxed-ion elasticity stays fast."""
    if len(core) <= max_atoms:
        return core
    normal, height, _ = core.axis_normal_and_area(2)
    z = (core.scaled_positions() % 1.0)[:, 2] * height
    z_mid = float(np.median(z))
    order = np.argsort(np.abs(z - z_mid))[:max_atoms]
    order.sort()
    z_sel = z[order]
    new_h = max(float(z_sel.max() - z_sel.min()) + 2.2, 4.0)
    new_latt = core.lattice_angstrom.copy()
    new_latt[2] = normal * new_h
    new_pos = core.positions_angstrom[order].copy()
    new_pos -= np.outer(z_sel.min() - 1.1, normal)
    return AtomStructure(new_latt, new_pos, tuple(core.symbols[i] for i in order), pbc=core.pbc)

def compute_amorphous_bulk(
    core: AtomStructure,
    engine: ForceEngine,
    *,
    name: str,
    is_metal: bool = False,
    strain: float = 0.02,
    bin_width_thz: float = 0.1,
    relax_internal: bool = True,
    max_relax_steps: int = 40,
    max_base_relax_steps: int = 120,
    max_relax_disp_angstrom: float = 0.6,
    max_core_atoms: int = 300,
) -> BulkThermalData:
    """Relaxed-ion homogeneous-strain elastic + Debye/Cahill-Pohl bulk path for amorphous solids.

    Converges the unstrained baseline tightly first, then SHAKE-projects short covalent bonds
    (< 1.65 A) before bounded L-BFGS-B internal relaxation on each strained cell. If a strained
    polymer ever undergoes a conformational basin hop (negative relaxed energy curvature), falls
    back on that mode to the SHAKE-projected curvature rather than clamping to an unphysical floor.
    """
    sample = _compact_amorphous_core(core, max_core_atoms) if relax_internal else core
    vol_m3 = sample.volume_angstrom3() * _ANGSTROM_TO_M**3

    def relaxed_energy(
        deformation: NDArray[np.float64],
        base_pos: NDArray[np.float64],
        covalent_bonds: list[tuple[int, int, NDArray[np.float64], float]],
        n_steps: int,
        grad_tol: float,
        relax_stats: dict[str, Any] | None = None,
    ) -> tuple[float, float, NDArray[np.float64]]:
        new_latt = sample.lattice_angstrom @ deformation.T
        init_pos = base_pos @ deformation.T
        if not relax_internal:
            res = engine.evaluate(AtomStructure(new_latt, init_pos, sample.symbols, sample.pbc))
            return res.energy_ev, res.energy_ev, init_pos
        if covalent_bonds and not np.allclose(deformation, np.eye(3)):
            init_pos = _project_covalent_bonds(init_pos, new_latt, covalent_bonds)
        x0 = init_pos.ravel()
        bounds = list(zip(x0 - max_relax_disp_angstrom, x0 + max_relax_disp_angstrom, strict=True))
        first_energy: list[float] = []
        first_fmax: list[float] = []

        def fun_grad(x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            res = engine.evaluate(AtomStructure(new_latt, x.reshape(-1, 3), sample.symbols, sample.pbc))
            if not first_energy:
                first_energy.append(res.energy_ev)
                first_fmax.append(float(np.max(np.linalg.norm(res.forces_ev_angstrom, axis=1))))
            return res.energy_ev, -res.forces_ev_angstrom.ravel()

        opt = minimize(
            fun_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": n_steps, "gtol": grad_tol, "ftol": 1e-12},
        )
        e_init = first_energy[0] if first_energy else float(opt.fun)
        if relax_stats is not None:
            relax_stats["base_relax_steps"] = int(opt.nit)
            relax_stats["base_fmax_init_ev_angstrom"] = first_fmax[0] if first_fmax else None
            relax_stats["base_fmax_final_ev_angstrom"] = float(np.max(np.linalg.norm(opt.jac.reshape(-1, 3), axis=1)))
        return float(opt.fun), e_init, opt.x.reshape(-1, 3)

    base_stats: dict[str, Any] = {
        "base_relax_steps": 0,
        "base_fmax_init_ev_angstrom": None,
        "base_fmax_final_ev_angstrom": None,
    }
    e0, _, pos0 = relaxed_energy(np.eye(3), sample.positions_angstrom, [], max_base_relax_steps, 1e-2, base_stats)
    relaxed_ref = AtomStructure(sample.lattice_angstrom, pos0, sample.symbols, sample.pbc)
    cov_bonds = _find_covalent_bonds(relaxed_ref) if relax_internal else []
    basin_hop_fallbacks = 0

    def _safe_d2e(e_rel_p: float, e_rel_m: float, e_init_p: float, e_init_m: float) -> float:
        nonlocal basin_hop_fallbacks
        d2e_rel = (e_rel_p - 2.0 * e0 + e_rel_m) * _EV_TO_J / (strain**2)
        if d2e_rel > 0.0:
            return d2e_rel
        basin_hop_fallbacks += 1
        # Basin hop or residual baseline drift: fall back to SHAKE-projected curvature.
        return (e_init_p - 2.0 * e0 + e_init_m) * _EV_TO_J / (strain**2)

    # Isotropic bulk modulus B from volumetric strain (1 + eps)*I: d2E/deps^2 = 9 * B * V.
    e_vol_p, e_vol_p0, _ = relaxed_energy(np.eye(3) * (1.0 + strain), pos0, cov_bonds, max_relax_steps, 2e-2)
    e_vol_m, e_vol_m0, _ = relaxed_energy(np.eye(3) * (1.0 - strain), pos0, cov_bonds, max_relax_steps, 2e-2)
    d2e_vol = _safe_d2e(e_vol_p, e_vol_m, e_vol_p0, e_vol_m0)
    bulk_mod = max(d2e_vol / (9.0 * vol_m3), 5e8)

    # Isotropic shear modulus G from strictly volume-preserving pure shear (det(F) == 1):
    # F_ii = F_jj = sqrt(1 + eps^2), F_ij = F_ji = eps eliminates pressure contamination P_0 dV.
    diag_shear = math.sqrt(1.0 + strain**2)
    shear_samples = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        def_p = np.eye(3)
        def_m = np.eye(3)
        def_p[i, i] = def_p[j, j] = diag_shear
        def_m[i, i] = def_m[j, j] = diag_shear
        def_p[i, j] = def_p[j, i] = strain
        def_m[i, j] = def_m[j, i] = -strain
        e_p, e_p0, _ = relaxed_energy(def_p, pos0, cov_bonds, max_relax_steps, 2e-2)
        e_m, e_m0, _ = relaxed_energy(def_m, pos0, cov_bonds, max_relax_steps, 2e-2)
        d2e_s = _safe_d2e(e_p, e_m, e_p0, e_m0)
        shear_samples.append(max(d2e_s / (4.0 * vol_m3), 2e8))
    shear_mod = float(np.mean(shear_samples))

    density = sample.density_kg_m3()
    c_l = math.sqrt((bulk_mod + 4.0 * shear_mod / 3.0) / density)
    c_t = math.sqrt(shear_mod / density)
    solid = IsotropicSolid(density_kg_m3=density, longitudinal_m_s=c_l, transverse_m_s=c_t)
    comp = sample.composition()
    # For organic polymers (e.g. PMMA), localized high-frequency C-H modes do not carry acoustic heat;
    # count heavy (non-H) atoms in the Debye / Cahill-Pohl acoustic density.
    if is_organic_polymer(comp):
        n_acoustic = sum(1 for sym in sample.symbols if sym != "H")
    else:
        n_acoustic = len(sample)
    number_density = max(n_acoustic, 1) / vol_m3
    return debye_bulk_data(
        name=name,
        solid=solid,
        number_density_m3=number_density,
        is_metal=is_metal,
        is_crystalline=False,
        composition=comp,
        bin_width_thz=bin_width_thz,
        diagnostics={
            "core_atoms": int(len(sample)),
            "bulk_modulus_gpa": round(bulk_mod / 1e9, 4),
            "shear_modulus_gpa": round(shear_mod / 1e9, 4),
            "basin_hop_fallbacks": basin_hop_fallbacks,
            **base_stats,
        },
    )

def _rigid_shift_stiffness_component(
    window: AtomStructure,
    engine: ForceEngine,
    moved_indices: NDArray[np.intp],
    measured_indices: NDArray[np.intp],
    direction: NDArray[np.float64],
    area_m2: float,
    delta_angstrom: float,
    *,
    sign: float = -1.0,
) -> float:
    """Central-difference restoring stiffness sign * dF_measured / (2 * A * delta) in N/m^3."""
    pos_p = window.positions_angstrom.copy()
    pos_m = window.positions_angstrom.copy()
    pos_p[moved_indices] += delta_angstrom * direction
    pos_m[moved_indices] -= delta_angstrom * direction
    f_p = engine.evaluate(AtomStructure(window.lattice_angstrom, pos_p, window.symbols, window.pbc)).forces_ev_angstrom
    f_m = engine.evaluate(AtomStructure(window.lattice_angstrom, pos_m, window.symbols, window.pbc)).forces_ev_angstrom
    df_ev_a = float(np.dot(f_p[measured_indices].sum(axis=0) - f_m[measured_indices].sum(axis=0), direction))
    df_n = df_ev_a * _EV_A_TO_N
    return sign * df_n / (2.0 * area_m2 * delta_angstrom * _ANGSTROM_TO_M)

def relax_interface_window(
    window: AtomStructure,
    engine: ForceEngine,
    normal: NDArray[np.float64],
    left_indices: NDArray[np.intp],
    right_indices: NDArray[np.intp],
    bridge_indices: NDArray[np.intp] | None = None,
    *,
    mobile_half_width_angstrom: float = 4.5,
    anchor_margin_angstrom: float = 2.5,
    force_trigger_ev_angstrom: float = 0.08,
    fmax_tol_ev_angstrom: float = 0.04,
    max_steps: int = 45,
    max_disp_angstrom: float = 0.4,
    diag: dict[str, Any] | None = None,
) -> tuple[AtomStructure, float, float, int]:
    """Conditionally relax interfacial atoms with outer bulk anchors frozen.

    Eliminates unrelaxed on-top repulsive forces (which cancel rigid-shift shear stiffness K_par)
    while keeping the macroscopic lead separation strictly fixed by freezing outer planes.
    Returns (relaxed_window, fmax_init, fmax_final, n_steps).
    """
    n_hat = np.asarray(normal, dtype=float)
    n_hat = n_hat / np.linalg.norm(n_hat)
    z_win = window.positions_angstrom @ n_hat
    z_min, z_max = float(z_win.min()), float(z_win.max())
    z_l_edge = float(z_win[left_indices].max())
    z_r_edge = float(z_win[right_indices].min())
    gap_init = float(z_r_edge - z_l_edge)
    z_lo_band = min(z_l_edge, z_r_edge) - mobile_half_width_angstrom
    z_hi_band = max(z_l_edge, z_r_edge) + mobile_half_width_angstrom

    mobile_mask = (
        (z_win >= z_lo_band)
        & (z_win <= z_hi_band)
        & (z_win >= z_min + anchor_margin_angstrom)
        & (z_win <= z_max - anchor_margin_angstrom)
    )
    if bridge_indices is not None and bridge_indices.size > 0:
        mobile_mask[bridge_indices] = True
    mobile_idx = np.nonzero(mobile_mask)[0]
    if mobile_idx.size == 0:
        if diag is not None:
            diag.update({
                "n_mobile_atoms": 0,
                "n_subwindow_atoms": int(len(window)),
                "gap_init_angstrom": gap_init,
                "gap_final_angstrom": gap_init,
                "max_atom_disp_angstrom": 0.0,
                "hit_disp_bound": False,
                "delta_energy_ev": 0.0,
                "opt_success": True,
                "opt_message": "no_mobile_atoms",
            })
        return window, 0.0, 0.0, 0

    # For very large windows (>1600 atoms, e.g. Al/GaN), relax inside a 16.5 A sub-window around the
    # mobile band (>2x MACE 6 A cutoff) and copy relaxed mobile coordinates back into the full window.
    if len(window) > 1600:
        sub_mask = (z_win >= z_lo_band - 12.0) & (z_win <= z_hi_band + 12.0)
        sub_mask[mobile_idx] = True
        sub_ids = np.nonzero(sub_mask)[0]
        sub_struct = AtomStructure(
            window.lattice_angstrom,
            window.positions_angstrom[sub_ids].copy(),
            tuple(window.symbols[i] for i in sub_ids),
            window.pbc,
        )
        sub_map = {int(orig): loc for loc, orig in enumerate(sub_ids)}
        sub_mobile = np.array([sub_map[int(i)] for i in mobile_idx], dtype=np.intp)
    else:
        sub_ids = np.arange(len(window), dtype=np.intp)
        sub_struct = window
        sub_mobile = mobile_idx

    res0 = engine.evaluate(sub_struct)
    e_init = float(res0.energy_ev)
    f0 = res0.forces_ev_angstrom
    fmax_init = float(np.max(np.linalg.norm(f0[sub_mobile], axis=1)))
    if fmax_init <= force_trigger_ev_angstrom or max_steps <= 0:
        if diag is not None:
            diag.update({
                "n_mobile_atoms": int(mobile_idx.size),
                "n_subwindow_atoms": int(len(sub_struct)),
                "gap_init_angstrom": gap_init,
                "gap_final_angstrom": gap_init,
                "max_atom_disp_angstrom": 0.0,
                "hit_disp_bound": False,
                "delta_energy_ev": 0.0,
                "opt_success": True,
                "opt_message": "below_force_trigger" if max_steps > 0 else "max_steps_zero",
            })
        return window, fmax_init, fmax_init, 0

    base_pos = sub_struct.positions_angstrom.copy()
    x0 = base_pos[sub_mobile].ravel()
    bounds = list(zip(x0 - max_disp_angstrom, x0 + max_disp_angstrom, strict=True))

    def fun_grad(x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        trial = base_pos.copy()
        trial[sub_mobile] = x.reshape(-1, 3)
        res = engine.evaluate(AtomStructure(sub_struct.lattice_angstrom, trial, sub_struct.symbols, sub_struct.pbc))
        f_mob = res.forces_ev_angstrom[sub_mobile]
        return res.energy_ev, -f_mob.ravel()

    opt = minimize(
        fun_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": max_steps, "gtol": fmax_tol_ev_angstrom / math.sqrt(3.0), "ftol": 1e-12},
    )
    fmax_final = float(np.max(np.linalg.norm(opt.jac.reshape(-1, 3), axis=1)))
    new_full_pos = window.positions_angstrom.copy()
    new_full_pos[mobile_idx] = opt.x.reshape(-1, 3)
    if diag is not None:
        z_final = new_full_pos @ n_hat
        gap_final = float(z_final[right_indices].min() - z_final[left_indices].max())
        max_atom_disp = float(np.max(np.linalg.norm(new_full_pos[mobile_idx] - window.positions_angstrom[mobile_idx], axis=1)))
        hit_bound = bool(np.any(np.abs(opt.x - x0) >= max_disp_angstrom - 1e-4))
        diag.update({
            "n_mobile_atoms": int(mobile_idx.size),
            "n_subwindow_atoms": int(len(sub_struct)),
            "gap_init_angstrom": gap_init,
            "gap_final_angstrom": gap_final,
            "max_atom_disp_angstrom": max_atom_disp,
            "hit_disp_bound": hit_bound,
            "delta_energy_ev": float(opt.fun - e_init),
            "opt_success": bool(opt.success),
            "opt_message": str(opt.message),
        })
    relaxed = AtomStructure(window.lattice_angstrom, new_full_pos, window.symbols, window.pbc, dict(window.info))
    return relaxed, fmax_init, fmax_final, int(opt.nit)

def compute_interface_stiffness_with_anharmonicity(
    window: AtomStructure,
    engine: ForceEngine,
    normal: NDArray[np.float64],
    area_m2: float,
    left_indices: NDArray[np.intp],
    right_indices: NDArray[np.intp],
    bridge_indices: NDArray[np.intp] | None = None,
    *,
    delta_angstrom: float = 0.02,
    f0_ev_angstrom: NDArray[np.float64] | None = None,
    diag: dict[str, Any] | None = None,
) -> tuple[float, float, float]:
    """Compute interfacial normal/shear stiffness (K_perp, K_par) in N/m^3 and normal cubic K_3 in N/m^4.

    Uses 6 central-difference rigid-shift force evaluations for a bare interface (plus F(0) when
    not supplied) to extract K_3 = -(F(+d) + F(-d) - 2*F(0)) / (A * d^2), or exact 3-block static
    condensation (12 force evaluations) when an ultra-thin adhesion bridge is present.
    """
    n_hat, e1, e2 = _orthonormal_frame(normal)
    has_bridge = bridge_indices is not None and bridge_indices.size > 0
    f0 = f0_ev_angstrom if f0_ev_angstrom is not None else engine.evaluate(window).forces_ev_angstrom
    delta_m = delta_angstrom * _ANGSTROM_TO_M
    k3_normal = 0.0

    z_win = window.positions_angstrom @ n_hat
    z_r_min = float(z_win[right_indices].min())
    near_r_mask = (z_win[right_indices] - z_r_min) <= 3.5
    near_r = right_indices[near_r_mask] if np.any(near_r_mask) else right_indices
    shear_raw: dict[str, float] = {}
    shear_unsigned: list[float] = []
    shear_neg_fracs: list[float] = []
    bridge_shear_comps: list[tuple[float, float, float]] = []

    def stiffness_along(direction: NDArray[np.float64], record_k3: bool = False, shear_tag: str | None = None) -> float:
        nonlocal k3_normal
        pos_rp = window.positions_angstrom.copy()
        pos_rm = window.positions_angstrom.copy()
        pos_rp[right_indices] += delta_angstrom * direction
        pos_rm[right_indices] -= delta_angstrom * direction
        f_rp = engine.evaluate(AtomStructure(window.lattice_angstrom, pos_rp, window.symbols, window.pbc)).forces_ev_angstrom
        f_rm = engine.evaluate(AtomStructure(window.lattice_angstrom, pos_rm, window.symbols, window.pbc)).forces_ev_angstrom
        fr_p = float(np.dot(f_rp[right_indices].sum(axis=0), direction)) * _EV_A_TO_N
        fr_m = float(np.dot(f_rm[right_indices].sum(axis=0), direction)) * _EV_A_TO_N
        if record_k3:
            fr_0 = float(np.dot(f0[right_indices].sum(axis=0), direction)) * _EV_A_TO_N
            k3_normal = -(fr_p + fr_m - 2.0 * fr_0) / (area_m2 * delta_m**2)
        denom = 2.0 * area_m2 * delta_m
        if shear_tag is not None and near_r.size > 0:
            per_atom_k = -((f_rp[near_r] - f_rm[near_r]) @ direction) * _EV_A_TO_N / denom
            shear_unsigned.append(float(np.sum(np.abs(per_atom_k))))
            shear_neg_fracs.append(float(np.mean(per_atom_k < 0.0)))
        if not has_bridge:
            raw_val = -(fr_p - fr_m) / denom
            if diag is not None and record_k3:
                diag["k_normal_raw_signed_n_m3"] = float(raw_val)
            if shear_tag is not None:
                shear_raw[shear_tag] = float(raw_val)
            return max(raw_val, 0.0)
        # Exact 3-block (L, M, R) static condensation:
        # Cut A: shift R by +-delta -> measures k_LR (force on L) and k_MR + k_LR (restoring force on R).
        k_lr = float(np.dot(f_rp[left_indices].sum(axis=0) - f_rm[left_indices].sum(axis=0), direction)) * _EV_A_TO_N / denom
        k_r_tot = -(fr_p - fr_m) / denom
        k_mr = k_r_tot - k_lr

        # Cut B: shift L by +-delta -> measures k_LM + k_LR (restoring force on L).
        k_l_tot = _rigid_shift_stiffness_component(
            window, engine, left_indices, left_indices, direction, area_m2, delta_angstrom, sign=-1.0
        )
        k_lm = k_l_tot - k_lr
        if diag is not None and record_k3:
            diag["bridge_k_lr_normal_n_m3"] = float(k_lr)
            diag["bridge_k_lm_normal_n_m3"] = float(k_lm)
            diag["bridge_k_mr_normal_n_m3"] = float(k_mr)
        if shear_tag is not None:
            bridge_shear_comps.append((float(k_lr), float(k_lm), float(k_mr)))

        k_lr = max(k_lr, 0.0)
        k_lm = max(k_lm, 0.0)
        k_mr = max(k_mr, 0.0)
        series = (k_lm * k_mr / (k_lm + k_mr)) if (k_lm > 0.0 and k_mr > 0.0) else 0.0
        eff = k_lr + series
        if diag is not None and record_k3:
            diag["k_normal_raw_signed_n_m3"] = float(eff)
        if shear_tag is not None:
            shear_raw[shear_tag] = float(eff)
        return eff

    k_perp = stiffness_along(n_hat, record_k3=True)
    k_par_e1 = stiffness_along(e1, shear_tag="e1")
    k_par_e2 = stiffness_along(e2, shear_tag="e2")
    k_par = 0.5 * (k_par_e1 + k_par_e2)
    if diag is not None:
        raw_e1 = shear_raw.get("e1", k_par_e1)
        raw_e2 = shear_raw.get("e2", k_par_e2)
        raw_shear = 0.5 * (raw_e1 + raw_e2)
        unsigned_mean = float(np.mean(shear_unsigned)) if shear_unsigned else 0.0
        neg_frac_mean = float(np.mean(shear_neg_fracs)) if shear_neg_fracs else 0.0
        diag.update({
            "k_shear_e1_raw_signed_n_m3": float(raw_e1),
            "k_shear_e2_raw_signed_n_m3": float(raw_e2),
            "k_shear_raw_signed_n_m3": float(raw_shear),
            "k_shear_e1_over_e2": float(raw_e1 / raw_e2) if abs(raw_e2) > 1e-12 else None,
            "k_shear_unsigned_sum_n_m3": unsigned_mean,
            "k_shear_neg_atom_frac": neg_frac_mean,
            "k_shear_cancel_ratio": float(unsigned_mean / abs(raw_shear)) if abs(raw_shear) > 1e-12 else None,
            "near_right_atoms": int(near_r.size),
        })
        if bridge_shear_comps:
            diag["bridge_k_lr_shear_n_m3"] = float(np.mean([c[0] for c in bridge_shear_comps]))
            diag["bridge_k_lm_shear_n_m3"] = float(np.mean([c[1] for c in bridge_shear_comps]))
            diag["bridge_k_mr_shear_n_m3"] = float(np.mean([c[2] for c in bridge_shear_comps]))
    return float(k_perp), float(k_par), float(k3_normal)

def compute_interface_stiffness(
    window: AtomStructure,
    engine: ForceEngine,
    normal: NDArray[np.float64],
    area_m2: float,
    left_indices: NDArray[np.intp],
    right_indices: NDArray[np.intp],
    bridge_indices: NDArray[np.intp] | None = None,
    *,
    delta_angstrom: float = 0.02,
) -> tuple[float, float]:
    """Compute interfacial normal and shear stiffness (K_perp, K_par) in N/m^3."""
    n_hat, e1, e2 = _orthonormal_frame(normal)
    has_bridge = bridge_indices is not None and bridge_indices.size > 0

    def stiffness_along(direction: NDArray[np.float64]) -> float:
        if not has_bridge:
            k_val = _rigid_shift_stiffness_component(
                window, engine, right_indices, right_indices, direction, area_m2, delta_angstrom, sign=-1.0
            )
            return max(k_val, 0.0)
        pos_rp = window.positions_angstrom.copy()
        pos_rm = window.positions_angstrom.copy()
        pos_rp[right_indices] += delta_angstrom * direction
        pos_rm[right_indices] -= delta_angstrom * direction
        f_rp = engine.evaluate(AtomStructure(window.lattice_angstrom, pos_rp, window.symbols, window.pbc)).forces_ev_angstrom
        f_rm = engine.evaluate(AtomStructure(window.lattice_angstrom, pos_rm, window.symbols, window.pbc)).forces_ev_angstrom
        denom = 2.0 * area_m2 * delta_angstrom * _ANGSTROM_TO_M
        k_lr = float(np.dot(f_rp[left_indices].sum(axis=0) - f_rm[left_indices].sum(axis=0), direction)) * _EV_A_TO_N / denom
        k_r_tot = -float(np.dot(f_rp[right_indices].sum(axis=0) - f_rm[right_indices].sum(axis=0), direction)) * _EV_A_TO_N / denom
        k_mr = k_r_tot - k_lr
        k_l_tot = _rigid_shift_stiffness_component(
            window, engine, left_indices, left_indices, direction, area_m2, delta_angstrom, sign=-1.0
        )
        k_lm = k_l_tot - k_lr
        k_lr, k_lm, k_mr = max(k_lr, 0.0), max(k_lm, 0.0), max(k_mr, 0.0)
        series = (k_lm * k_mr / (k_lm + k_mr)) if (k_lm > 0.0 and k_mr > 0.0) else 0.0
        return k_lr + series

    k_perp = stiffness_along(n_hat)
    k_par = 0.5 * (stiffness_along(e1) + stiffness_along(e2))
    return float(k_perp), float(k_par)

def compute_layer_bulk_stiffness(
    stack: SegmentedStack,
    layer: LayerSpec,
    engine: ForceEngine,
    *,
    crop_half_width_angstrom: float | None = 24.0,
    delta_angstrom: float = 0.02,
) -> tuple[float, float] | None:
    """Measure bulk stiffness (K_bulk_perp, K_bulk_par) on the layer's actual interface plane.

    Cleaves the interior of the oriented layer along stack.normal between atomic planes near
    the midpoint so bulk reference compliance matches the exact crystallographic plane (e.g.
    Cu(001) vs Cu(111)) and slab strain of the interface. Returns None if the layer is too thin.
    """
    idx = layer.atom_indices
    if idx.size < 8 or layer.thickness_angstrom < 5.5:
        return None
    z_sub = stack.z_coords_angstrom[idx]
    order = np.argsort(z_sub)
    z_sorted = z_sub[order]
    z_lo, z_hi = float(z_sorted[0]), float(z_sorted[-1])
    span = z_hi - z_lo
    if span < 4.5:
        return None

    # Find the widest interplanar gap in the central 50% of the layer to cleave cleanly between planes.
    gaps = np.diff(z_sorted)
    mids = 0.5 * (z_sorted[:-1] + z_sorted[1:])
    center_mask = (mids >= z_lo + 0.25 * span) & (mids <= z_hi - 0.25 * span)
    if not np.any(center_mask):
        return None
    cand_gaps = np.where(center_mask, gaps, -1.0)
    cut_pos = int(np.argmax(cand_gaps))
    z_cut = float(mids[cut_pos])

    left_ids = idx[z_sub < z_cut]
    right_ids = idx[z_sub >= z_cut]
    if left_ids.size < 4 or right_ids.size < 4:
        return None
    if float(z_sub[z_sub < z_cut].max() - z_lo) < 1.5 or float(z_hi - z_sub[z_sub >= z_cut].min()) < 1.5:
        return None

    virtual_itf = InterfaceSpec(
        left_layer_index=layer.index,
        right_layer_index=layer.index,
        z_interface_angstrom=z_cut,
        left_indices=left_ids,
        right_indices=right_ids,
        bridge_indices=np.empty(0, dtype=np.intp),
        roughness_m=0.0,
        mismatch_length_m=0.0,
        label=f"{layer.name}_bulk_cleave",
    )
    effective_crop = None if idx.size <= 1500 else crop_half_width_angstrom
    window, loc_l, loc_r, _ = crop_interface_window(stack, virtual_itf, half_width_angstrom=effective_crop)
    if loc_l.size < 4 or loc_r.size < 4:
        return None
    k_perp, k_par = compute_interface_stiffness(
        window, engine, stack.normal, stack.cross_section_area_m2, loc_l, loc_r, delta_angstrom=delta_angstrom
    )
    if k_perp <= 0.0 or k_par <= 0.0:
        return None
    return k_perp, k_par

def compute_bulk_slab_stiffness(
    primitive: AtomStructure,
    engine: ForceEngine,
    normal: NDArray[np.float64],
    *,
    delta_angstrom: float = 0.02,
    min_slab_angstrom: float = 12.0,
) -> tuple[float, float]:
    """Measure bulk interlayer stiffness (K_bulk_perp, K_bulk_par) on a repeated crystal slab."""
    # Repeat along the lattice vector most aligned with normal and cleave along that plane's true normal.
    projections = [abs(float(np.dot(primitive.lattice_angstrom[k], normal))) for k in range(3)]
    stack_axis = int(np.argmax(projections))
    cleave_normal, h, area_m2 = primitive.axis_normal_and_area(stack_axis)
    n_rep = max(4, int(math.ceil(min_slab_angstrom / max(h, 1e-6))))
    if n_rep % 2 == 1:
        n_rep += 1
    shift_vec = primitive.lattice_angstrom[stack_axis]
    positions = np.vstack([primitive.positions_angstrom + k * shift_vec for k in range(n_rep)])
    symbols = primitive.symbols * n_rep
    new_latt = primitive.lattice_angstrom.copy()
    new_latt[stack_axis] = shift_vec * n_rep + cleave_normal * 20.0
    pbc_list = [True, True, True]
    pbc_list[stack_axis] = False
    slab = AtomStructure(new_latt, positions, symbols, tuple(pbc_list))  # type: ignore[arg-type]
    half = len(primitive) * (n_rep // 2)
    left_idx = np.arange(0, half, dtype=np.intp)
    right_idx = np.arange(half, len(slab), dtype=np.intp)
    return compute_interface_stiffness(slab, engine, cleave_normal, area_m2, left_idx, right_idx, delta_angstrom=delta_angstrom)

class FeatureCache:
    """Disk cache storing precomputed BulkThermalData and InterfaceData for fast CPU calibration."""

    def __init__(self, cache_dir: str | Path) -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _key_path(self, key: str) -> tuple[Path, Path]:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self._dir / f"{digest}.json", self._dir / f"{digest}.npz"

    def save_stack_features(
        self,
        key: str,
        interfaces: list[InterfaceData],
        interlayers: list[InterlayerData],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        json_path, npz_path = self._key_path(key)
        arrays: dict[str, NDArray[np.float64]] = {}
        bulk_list: list[dict[str, Any]] = []
        bulk_id_map: dict[int, int] = {}

        def register_bulk(bulk: BulkThermalData) -> int:
            obj_id = id(bulk)
            if obj_id in bulk_id_map:
                return bulk_id_map[obj_id]
            idx = len(bulk_list)
            bulk_id_map[obj_id] = idx
            arrays[f"edges_{idx}"] = bulk.omega_edges_rad_s
            arrays[f"phi_{idx}"] = bulk.phi_m2_s_rad
            bulk_list.append({
                "name": bulk.name,
                "density_kg_m3": bulk.solid.density_kg_m3,
                "longitudinal_m_s": bulk.solid.longitudinal_m_s,
                "transverse_m_s": bulk.solid.transverse_m_s,
                "debye_temperature_k": bulk.debye_temperature_k,
                "omega_max_rad_s": bulk.omega_max_rad_s,
                "is_metal": bulk.is_metal,
                "is_crystalline": bulk.is_crystalline,
                "composition": dict(bulk.composition),
                "bulk_stiffness_normal_n_m3": None if math.isinf(bulk.bulk_stiffness_normal_n_m3) else bulk.bulk_stiffness_normal_n_m3,
                "bulk_stiffness_shear_n_m3": None if math.isinf(bulk.bulk_stiffness_shear_n_m3) else bulk.bulk_stiffness_shear_n_m3,
                "kappa_w_m_k": bulk.kappa_w_m_k if isinstance(bulk.kappa_w_m_k, (int, float)) else None,
                "electron_phonon_g_w_m3_k": bulk.electron_phonon_g_w_m3_k,
                "lattice_kappa_300k_w_m_k": bulk.lattice_kappa_300k_w_m_k,
                "acoustic_cutoff_rad_s": bulk.acoustic_cutoff_rad_s,
                "acoustic_flux_prefactor_m2_s_rad3": bulk.acoustic_flux_prefactor_m2_s_rad3,
                "primitive_atoms": bulk.primitive_atoms,
                "atomic_volume_m3": bulk.atomic_volume_m3,
                "diagnostics": dict(bulk.diagnostics),
            })
            return idx

        payload = {
            "cache_key": key,
            "meta": dict(metadata or {}),
            "bulks": bulk_list,
            "interfaces": [
                {
                    "left": register_bulk(itf.left),
                    "right": register_bulk(itf.right),
                    "k_normal_n_m3": None if math.isinf(itf.k_normal_n_m3) else itf.k_normal_n_m3,
                    "k_shear_n_m3": None if math.isinf(itf.k_shear_n_m3) else itf.k_shear_n_m3,
                    "roughness_m": itf.roughness_m,
                    "mismatch_length_m": itf.mismatch_length_m,
                    "label": itf.label,
                    "is_virtual_self": itf.is_virtual_self,
                    "fmax_init_ev_angstrom": itf.fmax_init_ev_angstrom,
                    "fmax_final_ev_angstrom": itf.fmax_final_ev_angstrom,
                    "relax_steps": itf.relax_steps,
                    "k3_normal_n_m4": itf.k3_normal_n_m4,
                    "gamma_int": itf.gamma_int,
                    "diagnostics": dict(itf.diagnostics),
                }
                for itf in interfaces
            ],
            "interlayers": [
                {
                    "bulk": register_bulk(layer.bulk),
                    "thickness_m": layer.thickness_m,
                    "label": layer.label,
                }
                for layer in interlayers
            ],
        }
        np.savez_compressed(npz_path, **arrays)
        json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def load_entry_paths(
        self,
        json_path: Path,
        npz_path: Path,
    ) -> tuple[list[InterfaceData], list[InterlayerData], dict[str, Any]]:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as data:
            bulks = [
                BulkThermalData(
                    name=b["name"],
                    solid=IsotropicSolid(b["density_kg_m3"], b["longitudinal_m_s"], b["transverse_m_s"]),
                    omega_edges_rad_s=np.asarray(data[f"edges_{idx}"], dtype=float),
                    phi_m2_s_rad=np.asarray(data[f"phi_{idx}"], dtype=float),
                    debye_temperature_k=b["debye_temperature_k"],
                    omega_max_rad_s=b["omega_max_rad_s"],
                    is_metal=b["is_metal"],
                    is_crystalline=b["is_crystalline"],
                    composition=b["composition"],
                    bulk_stiffness_normal_n_m3=math.inf if b["bulk_stiffness_normal_n_m3"] is None else b["bulk_stiffness_normal_n_m3"],
                    bulk_stiffness_shear_n_m3=math.inf if b["bulk_stiffness_shear_n_m3"] is None else b["bulk_stiffness_shear_n_m3"],
                    kappa_w_m_k=b["kappa_w_m_k"],
                    electron_phonon_g_w_m3_k=b["electron_phonon_g_w_m3_k"],
                    lattice_kappa_300k_w_m_k=b["lattice_kappa_300k_w_m_k"],
                    acoustic_cutoff_rad_s=b.get("acoustic_cutoff_rad_s", 0.0),
                    acoustic_flux_prefactor_m2_s_rad3=b.get("acoustic_flux_prefactor_m2_s_rad3"),
                    primitive_atoms=b.get("primitive_atoms", 1),
                    atomic_volume_m3=b.get("atomic_volume_m3"),
                    diagnostics=dict(b.get("diagnostics", {})),
                )
                for idx, b in enumerate(payload["bulks"])
            ]
        interfaces = [
            InterfaceData(
                left=bulks[itf["left"]],
                right=bulks[itf["right"]],
                k_normal_n_m3=math.inf if itf["k_normal_n_m3"] is None else itf["k_normal_n_m3"],
                k_shear_n_m3=math.inf if itf["k_shear_n_m3"] is None else itf["k_shear_n_m3"],
                roughness_m=itf["roughness_m"],
                mismatch_length_m=itf["mismatch_length_m"],
                label=itf["label"],
                is_virtual_self=bool(itf.get("is_virtual_self", False)),
                fmax_init_ev_angstrom=itf.get("fmax_init_ev_angstrom"),
                fmax_final_ev_angstrom=itf.get("fmax_final_ev_angstrom"),
                relax_steps=int(itf.get("relax_steps", 0)),
                k3_normal_n_m4=itf.get("k3_normal_n_m4"),
                gamma_int=itf.get("gamma_int"),
                diagnostics=dict(itf.get("diagnostics", {})),
            )
            for itf in payload["interfaces"]
        ]
        interlayers = [
            InterlayerData(
                bulk=bulks[layer["bulk"]],
                thickness_m=layer["thickness_m"],
                label=layer["label"],
            )
            for layer in payload["interlayers"]
        ]
        return interfaces, interlayers, dict(payload.get("meta", {}))

    def load_stack_features(self, key: str) -> tuple[list[InterfaceData], list[InterlayerData]] | None:
        json_path, npz_path = self._key_path(key)
        if not json_path.is_file() or not npz_path.is_file():
            return None
        interfaces, interlayers, _ = self.load_entry_paths(json_path, npz_path)
        return interfaces, interlayers

    def list_entries(self) -> list[tuple[list[InterfaceData], list[InterlayerData], dict[str, Any]]]:
        """Load every cached stack entry in this directory for offline transport ablations."""
        entries: list[tuple[str, list[InterfaceData], list[InterlayerData], dict[str, Any]]] = []
        for json_path in sorted(self._dir.glob("*.json")):
            npz_path = json_path.with_suffix(".npz")
            if not npz_path.is_file():
                continue
            interfaces, interlayers, meta = self.load_entry_paths(json_path, npz_path)
            sort_key = str(meta.get("case_id") or json_path.stem)
            entries.append((sort_key, interfaces, interlayers, meta))
        entries.sort(key=lambda item: item[0])
        return [(itfs, ils, meta) for _, itfs, ils, meta in entries]

def extract_stack_features(
    stack: SegmentedStack,
    engine: ForceEngine,
    *,
    mesh_numbers: tuple[int, int, int] | None = None,
    bin_width_thz: float = 0.1,
    crop_half_width_angstrom: float | None = 24.0,
    delta_angstrom: float = 0.02,
    relax_interface: bool = True,
    cache: FeatureCache | None = None,
    stage_meta: dict[str, Any] | None = None,
    cache_meta: dict[str, Any] | None = None,
) -> tuple[list[InterfaceData], list[InterlayerData]]:
    """Compute (or load from disk cache) all bulk and interface features for a segmented stack."""
    # Include bulk-override cell hashes, checkpoint identity, and transport axis/normal in cache key.
    override_sig = "|".join(
        layer.primitive_cell.content_hash() if layer.primitive_cell is not None else (layer.core_structure.content_hash() if layer.core_structure is not None else "bridge")
        for layer in stack.layers
    )
    normal_sig = tuple(np.round(stack.normal, 5).tolist())
    cache_key = (
        f"v6|{stack.structure.content_hash()}|{override_sig}|{engine.name}|"
        f"{stack.axis}|{normal_sig}|{mesh_numbers}|{bin_width_thz}|"
        f"{crop_half_width_angstrom}|{delta_angstrom}|{relax_interface}"
    )
    if cache is not None:
        cached = cache.load_stack_features(cache_key)
        if cached is not None:
            if stage_meta is not None:
                stage_meta.update({
                    "cache_hit": True,
                    "t_bulk_phonons_s": 0.0,
                    "t_bulk_cleave_s": 0.0,
                    "t_bulk_s": 0.0,
                    "t_relax_s": 0.0,
                    "t_stiffness_s": 0.0,
                })
            return cached

    t_bulk_phonons_s = 0.0
    t_bulk_cleave_s = 0.0
    bulks: dict[int, BulkThermalData] = {}
    for layer in stack.layers:
        if layer.is_thin_bridge:
            continue
        t_bp0 = time.perf_counter()
        bulk = _compute_layer_bulk(
            layer,
            engine,
            stack.normal,
            mesh_numbers=mesh_numbers,
            bin_width_thz=bin_width_thz,
        )
        t_bulk_phonons_s += time.perf_counter() - t_bp0
        # Measure bulk cleavage stiffness directly on the layer's actual interface plane when thick enough.
        t_bc0 = time.perf_counter()
        plane_k = compute_layer_bulk_stiffness(
            stack,
            layer,
            engine,
            crop_half_width_angstrom=crop_half_width_angstrom,
            delta_angstrom=delta_angstrom,
        )
        t_bulk_cleave_s += time.perf_counter() - t_bc0
        if plane_k is not None:
            updated_diag = dict(bulk.diagnostics)
            updated_diag["k_bulk_source"] = "layer_cleave"
            bulk = replace(
                bulk,
                bulk_stiffness_normal_n_m3=plane_k[0],
                bulk_stiffness_shear_n_m3=plane_k[1],
                diagnostics=updated_diag,
            )
        bulks[layer.index] = bulk

    t_relax_s = 0.0
    t_stiffness_s = 0.0
    interfaces: list[InterfaceData] = []
    for itf in stack.interfaces:
        left_bulk = bulks[itf.left_layer_index]
        right_bulk = bulks[itf.right_layer_index]
        fmax_init: float | None = None
        fmax_final: float | None = None
        relax_steps = 0
        k3_normal: float | None = None
        gamma_int: float | None = None
        itf_diag: dict[str, Any] = {
            "exposed_left_atoms": int(itf.exposed_left_count),
            "exposed_right_atoms": int(itf.exposed_right_count),
            "bridge_atoms": int(itf.bridge_indices.size),
            "gap_init_angstrom": itf.gap_init_angstrom,
        }
        if itf.is_virtual_self:
            k_perp = left_bulk.bulk_stiffness_normal_n_m3
            k_par = left_bulk.bulk_stiffness_shear_n_m3
        else:
            effective_crop = None if len(stack.structure) <= 1500 else crop_half_width_angstrom
            window, local_l, local_r, local_b = crop_interface_window(
                stack, itf, half_width_angstrom=effective_crop
            )
            itf_diag["window_atoms"] = int(len(window))
            if relax_interface:
                t_r0 = time.perf_counter()
                relax_diag: dict[str, Any] = {}
                window, fmax_init, fmax_final, relax_steps = relax_interface_window(
                    window, engine, stack.normal, local_l, local_r, local_b, diag=relax_diag
                )
                t_relax_s += time.perf_counter() - t_r0
                itf_diag["relax"] = relax_diag
            t_s0 = time.perf_counter()
            stiff_diag: dict[str, Any] = {}
            k_perp, k_par, k3_normal = compute_interface_stiffness_with_anharmonicity(
                window,
                engine,
                stack.normal,
                stack.cross_section_area_m2,
                local_l,
                local_r,
                local_b,
                delta_angstrom=delta_angstrom,
                diag=stiff_diag,
            )
            t_stiffness_s += time.perf_counter() - t_s0
            itf_diag["stiffness"] = stiff_diag
            d_l = (left_bulk.atomic_volume_m3 ** (1.0 / 3.0)) if left_bulk.atomic_volume_m3 else 2.5e-10
            d_r = (right_bulk.atomic_volume_m3 ** (1.0 / 3.0)) if right_bulk.atomic_volume_m3 else 2.5e-10
            d_int = 0.5 * (d_l + d_r)
            gamma_int = float(abs(k3_normal) * d_int / k_perp) if k_perp > 0.0 else 0.0
        interfaces.append(
            InterfaceData(
                left=left_bulk,
                right=right_bulk,
                k_normal_n_m3=k_perp,
                k_shear_n_m3=k_par,
                roughness_m=itf.roughness_m,
                mismatch_length_m=itf.mismatch_length_m,
                label=itf.label,
                is_virtual_self=itf.is_virtual_self,
                fmax_init_ev_angstrom=fmax_init,
                fmax_final_ev_angstrom=fmax_final,
                relax_steps=relax_steps,
                k3_normal_n_m4=k3_normal,
                gamma_int=gamma_int,
                diagnostics=itf_diag,
            )
        )

    interlayers = [
        InterlayerData(
            bulk=bulks[layer_idx],
            thickness_m=stack.layers[layer_idx].thickness_angstrom * _ANGSTROM_TO_M,
            label=stack.layers[layer_idx].name,
        )
        for layer_idx in stack.interlayer_indices
    ]
    if cache is not None:
        cache.save_stack_features(cache_key, interfaces, interlayers, metadata=cache_meta)
    if stage_meta is not None:
        stage_meta.update({
            "cache_hit": False,
            "t_bulk_phonons_s": t_bulk_phonons_s,
            "t_bulk_cleave_s": t_bulk_cleave_s,
            "t_bulk_s": t_bulk_phonons_s + t_bulk_cleave_s,
            "t_relax_s": t_relax_s,
            "t_stiffness_s": t_stiffness_s,
        })
    return interfaces, interlayers

def _compute_layer_bulk(
    layer: LayerSpec,
    engine: ForceEngine,
    normal: NDArray[np.float64],
    *,
    mesh_numbers: tuple[int, int, int] | None,
    bin_width_thz: float,
) -> BulkThermalData:
    if layer.is_crystalline and layer.primitive_cell is not None:
        return compute_crystalline_bulk(
            layer.primitive_cell,
            engine,
            normal,
            name=layer.name,
            is_metal=layer.is_metal,
            mesh_numbers=mesh_numbers,
            bin_width_thz=bin_width_thz,
        )
    if layer.core_structure is None:
        raise ValueError(f"Layer {layer.name} has neither a primitive cell nor a core structure.")
    return compute_amorphous_bulk(
        layer.core_structure,
        engine,
        name=layer.name,
        is_metal=layer.is_metal,
        bin_width_thz=bin_width_thz,
    )
