"""Physics-based interfacial thermal conductance transport model."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import math
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from benchmarks._prediction_arrays import real_prediction_array
from benchmarks.amm import IsotropicSolid, MODES, _angle_average, _wave_speed
from model.params import UniversalParams

_K_B = 1.380649e-23
_HBAR = 6.62607015e-34 / (2 * np.pi)
_DEBYE_TAIL_X = 60.0
_DEBYE_NODES, _DEBYE_WEIGHTS = np.polynomial.legendre.leggauss(32)
_ACOUSTIC_NODES, _ACOUSTIC_WEIGHTS = np.polynomial.legendre.leggauss(48)
_AMM_NODES, _AMM_WEIGHTS = np.polynomial.legendre.leggauss(64)

# Elemental bulk electron-phonon coupling g (W / m^3 / K) and room-temperature
# lattice thermal conductivity Lambda_p(300 K) (W / m / K) from literature
# (Lin et al. PRB 2008; Wang et al. PRB 2016; Tong et al. PRB 2019; Majumdar & Reddy 2004).
METAL_EP_TABLE: dict[str, tuple[float, float]] = {
    "Ag": (2.5e16, 4.0),
    "Al": (2.45e17, 5.8),
    "Au": (2.3e16, 2.6),
    "Co": (4.5e17, 14.0),
    "Cr": (4.2e17, 15.0),
    "Cu": (1.0e17, 16.0),
    "Fe": (5.0e17, 13.0),
    "Hf": (3.0e17, 6.0),
    "Ir": (3.5e17, 12.0),
    "Mg": (1.5e17, 8.0),
    "Mo": (1.3e17, 16.0),
    "Nb": (3.5e17, 9.0),
    "Ni": (3.6e17, 15.0),
    "Pb": (1.2e17, 2.0),
    "Pd": (5.0e17, 7.0),
    "Pt": (2.5e17, 5.5),
    "Rh": (4.0e17, 12.0),
    "Ru": (4.5e17, 14.0),
    "Sn": (1.0e17, 4.0),
    "Ta": (3.0e17, 8.0),
    "Ti": (1.3e18, 7.0),
    "V": (6.5e17, 8.0),
    "W": (2.0e17, 25.0),
    "Zn": (1.2e17, 8.0),
    "Zr": (4.0e17, 7.0),
}

# Metallic refractory carbides, nitrides, and borides: (g in W/m^3/K, Lambda_p(300 K) in W/m/K).
# Hybridized d-p bonding reduces electronic DOS at E_F (and g) relative to pure transition metals.
COMPOUND_EP_TABLE: dict[str, tuple[float, float]] = {
    "HfC": (3.0e17, 10.0),
    "NbC": (4.0e17, 12.0),
    "TaC": (3.5e17, 12.0),
    "TiB2": (5.0e17, 25.0),
    "TiC": (4.5e17, 12.0),
    "TiN": (6.0e17, 10.0),
    "WC": (4.0e17, 20.0),
    "ZrC": (3.5e17, 12.0),
    "ZrN": (5.0e17, 10.0),
}

# Fraction of 300 K lattice thermal resistivity from T-independent electron-phonon scattering
# (Wang et al. PRB 2016; Tong et al. PRB 2019). Noble metals are Umklapp-dominated (~0.25);
# polyvalent/transition metals and metallic carbides/nitrides are e-p dominated (~0.60-0.65).
METAL_EP_RESISTIVITY_FRAC: dict[str, float] = {
    "Ag": 0.20,
    "Al": 0.65,
    "Au": 0.20,
    "Cu": 0.30,
}

# Electronic Sommerfeld coefficient times Fermi velocity: gamma * v_F in W / (m^2 K^2),
# giving Z_e(T) = (1/4) * (gamma * v_F) * T for electronic diffuse mismatch (Gundrum et al. PRB 2005).
METAL_GAMMA_VF_TABLE: dict[str, float] = {
    "Ag": 8.8e7,
    "Al": 2.74e8,
    "Au": 9.9e7,
    "Co": 5.3e8,
    "Cr": 1.75e8,
    "Cu": 1.52e8,
    "Fe": 5.6e8,
    "Hf": 1.5e8,
    "Ir": 2.8e8,
    "Mg": 1.6e8,
    "Mo": 2.0e8,
    "Nb": 4.5e8,
    "Ni": 6.4e8,
    "Pb": 2.5e8,
    "Pd": 6.4e8,
    "Pt": 5.2e8,
    "Rh": 3.5e8,
    "Ru": 2.8e8,
    "Sn": 1.7e8,
    "Ta": 4.1e8,
    "Ti": 2.2e8,
    "V": 4.5e8,
    "W": 1.29e8,
    "Zn": 1.1e8,
    "Zr": 1.6e8,
}

COMPOUND_GAMMA_VF_TABLE: dict[str, float] = {
    "HfC": 2.5e7,
    "NbC": 4.0e7,
    "TaC": 3.5e7,
    "TiB2": 5.0e7,
    "TiC": 3.0e7,
    "TiN": 7.5e7,
    "WC": 4.5e7,
    "ZrC": 3.0e7,
    "ZrN": 7.0e7,
}

# Room-temperature total (electronic + lattice) bulk thermal conductivity kappa(300 K) in W/(m K)
# for metallic interlayers (CRC Handbook / Pierson refractory carbides & nitrides).
METAL_KAPPA_300K: dict[str, float] = {
    "Ag": 429.0, "Al": 237.0, "Au": 317.0, "Co": 100.0, "Cr": 93.7, "Cu": 401.0,
    "Fe": 80.2, "Hf": 23.0, "Ir": 147.0, "Mg": 156.0, "Mo": 138.0, "Nb": 53.7,
    "Ni": 90.9, "Pb": 35.3, "Pd": 71.8, "Pt": 71.6, "Rh": 150.0, "Ru": 117.0,
    "Sn": 66.6, "Ta": 57.5, "Ti": 21.9, "V": 30.7, "W": 173.0, "Zn": 116.0, "Zr": 22.7,
}

COMPOUND_KAPPA_300K: dict[str, float] = {
    "HfC": 20.0, "NbC": 14.0, "TaC": 22.0, "TiB2": 60.0,
    "TiC": 21.0, "TiN": 29.0, "WC": 84.0, "ZrC": 20.5, "ZrN": 20.5,
}

def checked_temperatures(temperatures_k: ArrayLike) -> NDArray[np.float64]:
    """Return a validated 1D float64 array of positive temperatures in kelvin."""
    try:
        temperatures = np.atleast_1d(real_prediction_array(temperatures_k))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Temperatures must be finite, positive real numbers in kelvin.") from error
    if temperatures.ndim != 1 or temperatures.size == 0 or not np.isfinite(temperatures).all() or (temperatures <= 0.0).any():
        raise ValueError("Temperatures must be finite, positive real numbers in kelvin.")
    return temperatures

def _checked_positive_or_inf(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number.")
    number = float(value)
    if math.isnan(number) or number < 0.0 or (number == 0.0 and not allow_zero):
        requirement = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {requirement}.")
    return number

def debye_sound_speed(solid: IsotropicSolid) -> float:
    """Return the isotropic 3D Debye average sound speed in m/s."""
    return float((3.0 / (solid.longitudinal_m_s**-3 + 2.0 * solid.transverse_m_s**-3)) ** (1.0 / 3.0))

def mode_heat_capacity(omega_rad_s: NDArray[np.float64], temperatures_k: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return Bose-Einstein modal heat capacity C(omega, T) in J/K with shape (n_T, n_omega)."""
    with np.errstate(over="ignore"):
        x = (_HBAR / _K_B) * omega_rad_s[None, :] / temperatures_k[:, None]
    ratio = (x == 0.0).astype(float)
    finite_pos = (x > 0.0) & np.isfinite(x)
    fx = x[finite_pos]
    ratio[finite_pos] = fx * np.exp(-0.5 * fx) / (-np.expm1(-fx))
    return _K_B * ratio**2

def debye_heat_capacity_fraction(theta_d_k: float, temperatures_k: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return normalized 3D Debye heat capacity f_C(T) = C_V(T) / (3 N k_B) in (0, 1]."""
    x_d = theta_d_k / temperatures_k
    upper = np.minimum(x_d, _DEBYE_TAIL_X)
    half = 0.5 * upper
    x = half[:, None] * (_DEBYE_NODES + 1.0)
    ratio = np.divide(x * np.exp(-0.5 * x), -np.expm1(-x), out=np.ones_like(x), where=x > 0.0)
    integral = half * ((x**2 * ratio**2) @ _DEBYE_WEIGHTS)
    return np.clip(3.0 * integral / x_d**3, 0.0, 1.0)

def rebin_spectral_flux(
    edges_src: NDArray[np.float64],
    phi_src: NDArray[np.float64],
    edges_dst: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Flux-conservingly rebin spectral density phi(omega) onto a new edge grid."""
    if np.array_equal(edges_src, edges_dst):
        return phi_src.copy()
    cumulative = np.concatenate(([0.0], np.cumsum(phi_src * np.diff(edges_src))))
    sampled = np.interp(edges_dst, edges_src, cumulative, left=0.0, right=cumulative[-1])
    return np.maximum(np.diff(sampled) / np.diff(edges_dst), 0.0)

def align_spectral_fluxes(
    edges_a: NDArray[np.float64],
    phi_a: NDArray[np.float64],
    edges_b: NDArray[np.float64],
    phi_b: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Align two spectral fluxes onto a shared symmetric angular-frequency grid."""
    if np.array_equal(edges_a, edges_b):
        return edges_a, phi_a, phi_b
    d_omega = float(min(np.min(np.diff(edges_a)), np.min(np.diff(edges_b))))
    omega_top = float(max(edges_a[-1], edges_b[-1]))
    n_bins = max(1, int(np.ceil(omega_top / d_omega)))
    edges = np.linspace(0.0, n_bins * d_omega, n_bins + 1)
    return edges, rebin_spectral_flux(edges_a, phi_a, edges), rebin_spectral_flux(edges_b, phi_b, edges)

@lru_cache(maxsize=256)
def compute_amm_efficiency(solid_a: IsotropicSolid, solid_b: IsotropicSolid) -> float:
    """Return symmetric dimensionless AMM transmission efficiency tau_AMM in [0, 1]."""
    if solid_a == solid_b:
        return 1.0
    avg_ab = np.array([_angle_average(solid_a, solid_b, mode, _AMM_NODES, _AMM_WEIGHTS) for mode in MODES])
    speeds_a = np.array([_wave_speed(solid_a, mode) for mode in MODES])
    speeds_b = np.array([_wave_speed(solid_b, mode) for mode in MODES])
    num_ab = float(np.sum(avg_ab / speeds_a**2))
    denom = float(min(np.sum(1.0 / speeds_a**2), np.sum(1.0 / speeds_b**2)))
    if denom <= 0.0:
        return 0.0
    return float(np.clip(num_ab / denom, 0.0, 1.0))

def polarization_flux_weights(solid_a: IsotropicSolid, solid_b: IsotropicSolid) -> tuple[float, float]:
    """Return symmetric radiation-limit longitudinal and transverse flux weights (w_L, w_T)."""
    f_l = min(solid_a.longitudinal_m_s**-2, solid_b.longitudinal_m_s**-2)
    f_t = min(2.0 * solid_a.transverse_m_s**-2, 2.0 * solid_b.transverse_m_s**-2)
    total = f_l + f_t
    w_l = float(f_l / total)
    return w_l, 1.0 - w_l

@dataclass(frozen=True)
class BulkThermalData:
    """Bulk vibrational, elastic, and electronic properties of one material phase."""

    name: str
    solid: IsotropicSolid
    omega_edges_rad_s: NDArray[np.float64]
    phi_m2_s_rad: NDArray[np.float64]
    debye_temperature_k: float
    omega_max_rad_s: float
    is_metal: bool
    is_crystalline: bool = True
    composition: Mapping[str, float] = field(default_factory=dict)
    bulk_stiffness_normal_n_m3: float = math.inf
    bulk_stiffness_shear_n_m3: float = math.inf
    kappa_w_m_k: float | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None
    electron_phonon_g_w_m3_k: float | None = None
    lattice_kappa_300k_w_m_k: float | None = None
    acoustic_cutoff_rad_s: float = 0.0
    acoustic_flux_prefactor_m2_s_rad3: float | None = None
    primitive_atoms: int = 1
    atomic_volume_m3: float | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        edges = np.asarray(self.omega_edges_rad_s, dtype=float)
        phi = np.asarray(self.phi_m2_s_rad, dtype=float)
        if edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0.0) or edges[0] < 0.0:
            raise ValueError(f"{self.name}: omega_edges_rad_s must be strictly increasing, finite, and nonnegative.")
        if phi.shape != (edges.size - 1,) or not np.isfinite(phi).all() or np.any(phi < 0.0):
            raise ValueError(f"{self.name}: phi_m2_s_rad must be finite, nonnegative, and match omega_edges_rad_s.")
        if not np.isfinite(self.debye_temperature_k) or self.debye_temperature_k <= 0.0:
            raise ValueError(f"{self.name}: debye_temperature_k must be finite and positive.")
        if not np.isfinite(self.omega_max_rad_s) or self.omega_max_rad_s <= 0.0:
            raise ValueError(f"{self.name}: omega_max_rad_s must be finite and positive.")
        if not np.isfinite(self.acoustic_cutoff_rad_s) or self.acoustic_cutoff_rad_s < 0.0:
            raise ValueError(f"{self.name}: acoustic_cutoff_rad_s must be finite and nonnegative.")
        if self.acoustic_flux_prefactor_m2_s_rad3 is not None:
            if not np.isfinite(self.acoustic_flux_prefactor_m2_s_rad3) or self.acoustic_flux_prefactor_m2_s_rad3 <= 0.0:
                raise ValueError(f"{self.name}: acoustic_flux_prefactor_m2_s_rad3 must be finite and positive.")
        if isinstance(self.primitive_atoms, bool) or not isinstance(self.primitive_atoms, (int, np.integer)) or self.primitive_atoms < 1:
            raise ValueError(f"{self.name}: primitive_atoms must be a positive integer.")
        if self.atomic_volume_m3 is not None and (not np.isfinite(self.atomic_volume_m3) or self.atomic_volume_m3 <= 0.0):
            raise ValueError(f"{self.name}: atomic_volume_m3 must be finite and positive.")
        k_n = _checked_positive_or_inf(self.bulk_stiffness_normal_n_m3, f"{self.name} bulk_stiffness_normal_n_m3")
        k_s = _checked_positive_or_inf(self.bulk_stiffness_shear_n_m3, f"{self.name} bulk_stiffness_shear_n_m3")
        object.__setattr__(self, "omega_edges_rad_s", edges)
        object.__setattr__(self, "phi_m2_s_rad", phi)
        object.__setattr__(self, "bulk_stiffness_normal_n_m3", k_n)
        object.__setattr__(self, "bulk_stiffness_shear_n_m3", k_s)
        object.__setattr__(self, "acoustic_cutoff_rad_s", float(self.acoustic_cutoff_rad_s))
        object.__setattr__(self, "primitive_atoms", int(self.primitive_atoms))

    def acoustic_flux_prefactor(self) -> float:
        """Return directional low-frequency acoustic flux prefactor A(n) where Phi(w) = A * w^2."""
        if self.acoustic_flux_prefactor_m2_s_rad3 is not None:
            return float(self.acoustic_flux_prefactor_m2_s_rad3)
        return float((self.solid.longitudinal_m_s**-2 + 2.0 * self.solid.transverse_m_s**-2) / (8.0 * np.pi**2))

    def evaluate_kappa(self, temperatures_k: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate bulk thermal conductivity kappa(T) in W/(m K).

        Metallic interlayers include electronic thermal conductivity; amorphous non-metals use
        Cahill-Pohl kappa_min(T); crystalline non-metals use Slack Umklapp conductivity floored
        by kappa_min(T).
        """
        if callable(self.kappa_w_m_k):
            values = np.asarray(self.kappa_w_m_k(temperatures_k), dtype=float)
            if values.shape != temperatures_k.shape or not np.isfinite(values).all() or np.any(values <= 0.0):
                raise ValueError(f"{self.name}: kappa_w_m_k callable must return finite positive values.")
            return values
        if self.kappa_w_m_k is not None:
            val = float(self.kappa_w_m_k)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{self.name}: kappa_w_m_k must be finite and positive.")
            return np.full_like(temperatures_k, val)
        n_dens = None if self.atomic_volume_m3 is None else (1.0 / self.atomic_volume_m3)
        k_min = cahill_pohl_kappa(self.solid, self.debye_temperature_k, temperatures_k, number_density_m3=n_dens)
        if self.is_metal:
            return np.maximum(bulk_metal_kappa(self, temperatures_k), k_min)
        if not self.is_crystalline:
            return k_min
        return np.maximum(slack_crystalline_kappa(self, temperatures_k), k_min)

@dataclass(frozen=True)
class InterfaceData:
    """Properties of a single solid-solid interface (or combined thin-bridge interface)."""

    left: BulkThermalData
    right: BulkThermalData
    k_normal_n_m3: float = math.inf
    k_shear_n_m3: float = math.inf
    roughness_m: float = 0.0
    mismatch_length_m: float = 0.0
    label: str = ""
    is_virtual_self: bool = False
    fmax_init_ev_angstrom: float | None = None
    fmax_final_ev_angstrom: float | None = None
    relax_steps: int = 0
    k3_normal_n_m4: float | None = None
    gamma_int: float | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        k_n = _checked_positive_or_inf(self.k_normal_n_m3, "k_normal_n_m3", allow_zero=True)
        k_s = _checked_positive_or_inf(self.k_shear_n_m3, "k_shear_n_m3", allow_zero=True)
        eta_g = _checked_positive_or_inf(self.roughness_m, "roughness_m", allow_zero=True)
        eta_m = _checked_positive_or_inf(self.mismatch_length_m, "mismatch_length_m", allow_zero=True)
        if not math.isfinite(eta_g) or not math.isfinite(eta_m):
            raise ValueError("roughness_m and mismatch_length_m must be finite.")
        object.__setattr__(self, "k_normal_n_m3", k_n)
        object.__setattr__(self, "k_shear_n_m3", k_s)
        object.__setattr__(self, "roughness_m", eta_g)
        object.__setattr__(self, "mismatch_length_m", eta_m)

@dataclass(frozen=True)
class InterlayerData:
    """A thick bulk-like interlayer contributing series film resistance d / kappa(T)."""

    bulk: BulkThermalData
    thickness_m: float
    label: str = ""

    def __post_init__(self) -> None:
        thickness = _checked_positive_or_inf(self.thickness_m, "thickness_m", allow_zero=False)
        if not math.isfinite(thickness):
            raise ValueError("thickness_m must be finite and positive.")
        object.__setattr__(self, "thickness_m", thickness)

def slack_crystalline_kappa(
    bulk: BulkThermalData,
    temperatures_k: NDArray[np.float64],
    *,
    gruneisen: float = 1.3,
) -> NDArray[np.float64]:
    """Compute Slack bulk Umklapp lattice thermal conductivity kappa_L(T) in W/(m K).

    Used for crystalline interlayers so diffusive bulk resistance d/kappa(T) scales physically
    (and vanishes as T -> 0, avoiding double-counting ballistic Landauer contact resistance).
    """
    c_d = debye_sound_speed(bulk.solid)
    if bulk.atomic_volume_m3 is not None:
        v_atom_m3 = bulk.atomic_volume_m3
    else:
        omega_d = (_K_B / _HBAR) * bulk.debye_temperature_k
        v_atom_m3 = (6.0 * np.pi**2) / max((omega_d / c_d) ** 3, 1e20)
    delta_angstrom = (v_atom_m3 ** (1.0 / 3.0)) * 1e10
    mean_mass_amu = (bulk.solid.density_kg_m3 * v_atom_m3) / 1.66053906660e-27
    # Morelli-Slack form: kappa_L = A(gamma) * M_bar * Theta_D^3 * delta / (gamma^2 * n^(2/3) * T),
    # equivalently A(gamma) * M_bar * Theta_a^3 * delta * n^(1/3) / (gamma^2 * T) with Theta_a = Theta_D / n^(1/3).
    prefactor = 2.43e-6 / (1.0 - 0.514 / gruneisen + 0.228 / (gruneisen**2))
    kappa_l = prefactor * mean_mass_amu * (bulk.debye_temperature_k**3) * delta_angstrom / (
        (gruneisen**2) * (bulk.primitive_atoms ** (2.0 / 3.0)) * temperatures_k
    )
    return kappa_l

def bulk_metal_kappa(bulk: BulkThermalData, temperatures_k: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return bulk metallic thermal conductivity kappa(T) in W/(m K) including electronic transport.

    Uses Wiedemann-Franz T-independence above ~Theta_D/3 (with smooth low-T roll-off) so
    thick metallic interlayers (e.g. 22 A Ti/Ni or 10 nm TiC) are not treated as phonon-only glass.
    """
    kappa_300: float | None = None
    if bulk.name in COMPOUND_KAPPA_300K:
        kappa_300 = COMPOUND_KAPPA_300K[bulk.name]
    else:
        matched: list[tuple[float, float]] = []
        total_frac = 0.0
        if bulk.composition:
            total_frac = sum(max(frac, 0.0) for frac in bulk.composition.values())
            for elem, frac in bulk.composition.items():
                if elem in METAL_KAPPA_300K and frac > 0.0:
                    matched.append((frac, METAL_KAPPA_300K[elem]))
        elif bulk.name in METAL_KAPPA_300K:
            matched.append((1.0, METAL_KAPPA_300K[bulk.name]))
            total_frac = 1.0
        w_sum = sum(w for w, _ in matched)
        if matched and total_frac > 0.0 and (w_sum / total_frac) >= 0.8:
            kappa_300 = float(math.exp(sum((w / w_sum) * math.log(v) for w, v in matched)))
        else:
            kappa_300 = 25.0
    # Disordered/amorphous metallic films have shorter electron mean free path (~0.35x bulk crystal).
    if not bulk.is_crystalline:
        kappa_300 *= 0.35
    theta_scale = bulk.debye_temperature_k / 5.0
    # Electronic thermal conductivity is roughly flat above Theta_D/5 and rises modestly below it.
    temp_scale = temperatures_k / np.sqrt(temperatures_k**2 + (0.2 * theta_scale) ** 2)
    ref_scale = 300.0 / math.sqrt(300.0**2 + (0.2 * theta_scale) ** 2)
    return np.full_like(temperatures_k, kappa_300) * (temp_scale / ref_scale)

def cahill_pohl_kappa(
    solid: IsotropicSolid,
    debye_temperature_k: float,
    temperatures_k: NDArray[np.float64],
    number_density_m3: float | None = None,
) -> NDArray[np.float64]:
    """Compute Cahill-Pohl minimum thermal conductivity kappa_min(T) in W/(m K)."""
    c_d = debye_sound_speed(solid)
    if number_density_m3 is None:
        omega_d = (_K_B / _HBAR) * debye_temperature_k
        number_density_m3 = (omega_d / c_d) ** 3 / (6.0 * np.pi**2)
    prefactor = (np.pi / 6.0) ** (1.0 / 3.0) * _K_B * (number_density_m3 ** (2.0 / 3.0))
    total = np.zeros_like(temperatures_k, dtype=float)
    for speed, mult in ((solid.longitudinal_m_s, 1.0), (solid.transverse_m_s, 2.0)):
        theta_j = speed * (_HBAR / _K_B) * (6.0 * np.pi**2 * number_density_m3) ** (1.0 / 3.0)
        x_j = theta_j / temperatures_k
        upper = np.minimum(x_j, _DEBYE_TAIL_X)
        half = 0.5 * upper
        x = half[:, None] * (_DEBYE_NODES + 1.0)
        ratio = np.divide(x * np.exp(-0.5 * x), -np.expm1(-x), out=np.ones_like(x), where=x > 0.0)
        integral = half * ((x * ratio**2) @ _DEBYE_WEIGHTS)
        total += mult * speed * (temperatures_k / theta_j) ** 2 * integral
    return prefactor * total

def debye_bulk_data(
    name: str,
    solid: IsotropicSolid,
    number_density_m3: float,
    *,
    is_metal: bool,
    is_crystalline: bool = False,
    composition: Mapping[str, float] | None = None,
    bin_width_thz: float = 0.1,
    kappa_w_m_k: float | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    bulk_stiffness_normal_n_m3: float | None = None,
    bulk_stiffness_shear_n_m3: float | None = None,
    primitive_atoms: int = 1,
    diagnostics: Mapping[str, Any] | None = None,
) -> BulkThermalData:
    """Build isotropic Debye BulkThermalData from sound speeds and atomic density."""
    if not np.isfinite(number_density_m3) or number_density_m3 <= 0.0:
        raise ValueError("number_density_m3 must be finite and positive.")
    c_d = debye_sound_speed(solid)
    q_d = (6.0 * np.pi**2 * number_density_m3) ** (1.0 / 3.0)
    omega_d = c_d * q_d
    theta_d = (_HBAR / _K_B) * omega_d
    d_omega = bin_width_thz * 2.0 * np.pi * 1e12
    n_bins = max(4, int(np.ceil(omega_d / d_omega)))
    edges = np.linspace(0.0, omega_d, n_bins + 1)
    # Exact bin-averaged omega^2 on [w_lo, w_hi]: (w_hi^3 - w_lo^3) / (3 * d_w)
    omega2_avg = (edges[1:] ** 3 - edges[:-1] ** 3) / (3.0 * np.diff(edges))
    inv_c2_sum = solid.longitudinal_m_s**-2 + 2.0 * solid.transverse_m_s**-2
    phi = omega2_avg * inv_c2_sum / (8.0 * np.pi**2)
    d_eff = number_density_m3 ** (-1.0 / 3.0)
    k_bulk_n = bulk_stiffness_normal_n_m3 if bulk_stiffness_normal_n_m3 is not None else solid.density_kg_m3 * solid.longitudinal_m_s**2 / d_eff
    k_bulk_s = bulk_stiffness_shear_n_m3 if bulk_stiffness_shear_n_m3 is not None else solid.density_kg_m3 * solid.transverse_m_s**2 / d_eff
    if kappa_w_m_k is None and (not is_crystalline) and (not is_metal):
        kappa_w_m_k = lambda temps: cahill_pohl_kappa(solid, theta_d, temps, number_density_m3=number_density_m3)
    diag = {
        "k_bulk_source": "elastic_debye",
        "f_max_thz": round(float(omega_d / (2.0 * np.pi * 1e12)), 4),
    }
    if diagnostics:
        diag.update(diagnostics)
    return BulkThermalData(
        name=name,
        solid=solid,
        omega_edges_rad_s=edges,
        phi_m2_s_rad=phi,
        debye_temperature_k=float(theta_d),
        omega_max_rad_s=float(omega_d),
        is_metal=is_metal,
        is_crystalline=is_crystalline,
        composition=dict(composition or {}),
        bulk_stiffness_normal_n_m3=float(k_bulk_n),
        bulk_stiffness_shear_n_m3=float(k_bulk_s),
        kappa_w_m_k=kappa_w_m_k,
        acoustic_cutoff_rad_s=float(min(omega_d, 2.0 * np.diff(edges)[0])),
        primitive_atoms=primitive_atoms,
        atomic_volume_m3=float(1.0 / number_density_m3),
        diagnostics=diag,
    )

def _metal_ep_resistivity_fraction(bulk: BulkThermalData) -> float:
    if bulk.name in METAL_EP_RESISTIVITY_FRAC:
        return METAL_EP_RESISTIVITY_FRAC[bulk.name]
    if bulk.composition:
        total = sum(max(frac, 0.0) for frac in bulk.composition.values())
        if total > 0.0:
            weighted = sum(max(frac, 0.0) * METAL_EP_RESISTIVITY_FRAC.get(el, 0.60) for el, frac in bulk.composition.items())
            return float(np.clip(weighted / total, 0.15, 0.85))
    return 0.60

def bulk_metal_g_ep(bulk: BulkThermalData, temperatures_k: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return bulk metal electron-phonon conductance G_ep(T) = sqrt(g * Lambda_p(T)) in W/(m^2 K).

    Uses Matthiessen's rule for Lambda_p(T), separating T-independent electron-phonon lattice
    resistivity from T-dependent Umklapp phonon-phonon resistivity above Theta_D / 3.
    """
    g_val = bulk.electron_phonon_g_w_m3_k
    lam_300 = bulk.lattice_kappa_300k_w_m_k
    if g_val is None or lam_300 is None:
        if bulk.name in COMPOUND_EP_TABLE:
            g_c, l_c = COMPOUND_EP_TABLE[bulk.name]
            if g_val is None:
                g_val = g_c
            if lam_300 is None:
                lam_300 = l_c
        else:
            matched_g: list[tuple[float, float]] = []
            matched_lam: list[tuple[float, float]] = []
            total_frac = 0.0
            if bulk.composition:
                total_frac = sum(max(frac, 0.0) for frac in bulk.composition.values())
                for elem, frac in bulk.composition.items():
                    if elem in METAL_EP_TABLE and frac > 0.0:
                        g_e, l_e = METAL_EP_TABLE[elem]
                        matched_g.append((frac, g_e))
                        matched_lam.append((frac, l_e))
            elif bulk.name in METAL_EP_TABLE:
                g_e, l_e = METAL_EP_TABLE[bulk.name]
                matched_g.append((1.0, g_e))
                matched_lam.append((1.0, l_e))
                total_frac = 1.0
            w_sum = sum(w for w, _ in matched_g)
            # Only average elemental metal values for true metals/alloys (>=80% metal atoms),
            # never renormalizing metallic carbides/nitrides/borides to pure elemental metal.
            if matched_g and total_frac > 0.0 and (w_sum / total_frac) >= 0.8:
                if g_val is None:
                    g_val = float(math.exp(sum((w / w_sum) * math.log(v) for w, v in matched_g)))
                if lam_300 is None:
                    lam_300 = float(math.exp(sum((w / w_sum) * math.log(v) for w, v in matched_lam)))
            else:
                # Physics-based fallback for unseen metals and non-table metallic compounds.
                theta_ratio = max(bulk.debye_temperature_k / 300.0, 0.25)
                if g_val is None:
                    g_val = 1.5e17 * theta_ratio**2
                if lam_300 is None:
                    c_d = debye_sound_speed(bulk.solid)
                    lam_300 = float(np.clip(8.0 * (c_d / 3500.0) * theta_ratio, 2.0, 35.0))
    f_ep = _metal_ep_resistivity_fraction(bulk)
    theta_scale = bulk.debye_temperature_k / 3.0
    umklapp_ratio = np.sqrt((temperatures_k**2 + theta_scale**2) / (300.0**2 + theta_scale**2))
    lambda_p = lam_300 / (f_ep + (1.0 - f_ep) * umklapp_ratio)
    return np.sqrt(g_val * lambda_p)

def bulk_metal_z_e(bulk: BulkThermalData, temperatures_k: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return bulk electronic heat flux impedance Z_e(T) = (1/4) * gamma * v_F * T in W/(m^2 K)."""
    gamma_vf: float | None = None
    if bulk.name in COMPOUND_GAMMA_VF_TABLE:
        gamma_vf = COMPOUND_GAMMA_VF_TABLE[bulk.name]
    else:
        matched: list[tuple[float, float]] = []
        total_frac = 0.0
        if bulk.composition:
            total_frac = sum(max(frac, 0.0) for frac in bulk.composition.values())
            for elem, frac in bulk.composition.items():
                if elem in METAL_GAMMA_VF_TABLE and frac > 0.0:
                    matched.append((frac, METAL_GAMMA_VF_TABLE[elem]))
        elif bulk.name in METAL_GAMMA_VF_TABLE:
            matched.append((1.0, METAL_GAMMA_VF_TABLE[bulk.name]))
            total_frac = 1.0
        w_sum = sum(w for w, _ in matched)
        if matched and total_frac > 0.0 and (w_sum / total_frac) >= 0.8:
            gamma_vf = float(math.exp(sum((w / w_sum) * math.log(v) for w, v in matched)))
        else:
            # Free-electron fallback (n_e ~ 1/v_atom) scaled for refractory/unseen metals.
            n_m3 = 6e28 if bulk.atomic_volume_m3 is None else (1.0 / bulk.atomic_volume_m3)
            gamma_vf = 1.5e8 * ((n_m3 / 6e28) ** (2.0 / 3.0))
    return 0.25 * gamma_vf * temperatures_k

def _excess_stiffness(k_int: float, k_bulk_a: float, k_bulk_b: float) -> float:
    if k_int == 0.0:
        return 0.0
    if math.isinf(k_int):
        return math.inf
    inv_bulk = (0.0 if math.isinf(k_bulk_a) else 0.5 / k_bulk_a) + (0.0 if math.isinf(k_bulk_b) else 0.5 / k_bulk_b)
    excess_compliance = max(1.0 / k_int - inv_bulk, 0.0)
    if excess_compliance == 0.0:
        return math.inf
    return 1.0 / excess_compliance

def _prasher_branch_factor(omega_rad_s: NDArray[np.float64], omega_k_rad_s: float) -> NDArray[np.float64]:
    if math.isinf(omega_k_rad_s):
        return np.ones_like(omega_rad_s)
    if omega_k_rad_s <= 0.0:
        return np.zeros_like(omega_rad_s)
    return 1.0 / (1.0 + (omega_rad_s / omega_k_rad_s) ** 2)

def _series_conductance(g_a: NDArray[np.float64], g_b: NDArray[np.float64]) -> NDArray[np.float64]:
    smaller = np.minimum(g_a, g_b)
    larger = np.maximum(g_a, g_b)
    finite_pos = (larger > 0.0) & np.isfinite(larger)
    ratio = np.divide(smaller, larger, out=np.zeros_like(smaller), where=finite_pos)
    return np.where(smaller > 0.0, smaller / (1.0 + ratio), 0.0)

def _interval_overlap_widths(
    edges: NDArray[np.float64],
    lower_bound: float,
    upper_bound: float,
) -> NDArray[np.float64]:
    """Return the exact overlap width of each bin [edges[i], edges[i+1]] with [lower_bound, upper_bound]."""
    hi = np.minimum(edges[1:], upper_bound)
    lo = np.maximum(edges[:-1], lower_bound)
    return np.maximum(hi - lo, 0.0)

def _acoustic_low_omega_integrals(
    left: BulkThermalData,
    right: BulkThermalData,
    temperatures: NDArray[np.float64],
    omega_split: float,
    *,
    tau_amm: float,
    c_eta_eta_over_c: float,
    omega_k_l: float,
    omega_k_t: float,
    w_l: float,
    w_t: float,
) -> dict[str, NDArray[np.float64]]:
    """Exact 48-node Gauss-Legendre integration over [0, omega_split] in the linear acoustic cone."""
    keys = (
        "g_el",
        "g_a_gap",
        "g_b_gap",
        "g_bal_a",
        "g_bal_b",
        "g_bal_a_diff",
        "g_bal_b_diff",
        "g_dmm_nobond",
        "g_amm_nobond",
        "g_mixed_nobond",
        "g_el_l",
        "g_el_t",
        "g_spec_num",
        "g_spec_den",
    )
    if omega_split <= 0.0:
        return {k: np.zeros_like(temperatures, dtype=float) for k in keys}
    thermal_omega = (_K_B / _HBAR) * temperatures
    half = 0.5 * np.minimum(omega_split, _DEBYE_TAIL_X * thermal_omega)
    omega = half[:, None] * (_ACOUSTIC_NODES + 1.0)
    x = omega / thermal_omega[:, None]
    ratio = np.divide(x * np.exp(-0.5 * x), -np.expm1(-x), out=np.ones_like(x), where=x > 0.0)
    c_mode = _K_B * ratio**2

    pref_a = left.acoustic_flux_prefactor()
    pref_b = right.acoustic_flux_prefactor()
    phi_a = pref_a * omega**2
    phi_b = pref_b * omega**2
    phi_min = np.minimum(phi_a, phi_b)
    m_smooth = tau_amm * phi_min
    m_dmm = (pref_a * pref_b / (pref_a + pref_b)) * omega**2

    if c_eta_eta_over_c == 0.0:
        spec = np.ones_like(omega)
    else:
        spec = np.exp(-4.0 * (c_eta_eta_over_c * omega) ** 2)
    b_l = _prasher_branch_factor(omega, omega_k_l)
    b_t = _prasher_branch_factor(omega, omega_k_t)
    bond = w_l * b_l + w_t * b_t
    m_mixed = spec * m_smooth + (1.0 - spec) * m_dmm
    m_el = m_mixed * bond

    return {
        "g_el": half * ((c_mode * m_el) @ _ACOUSTIC_WEIGHTS),
        "g_a_gap": half * ((c_mode * (phi_a * bond - m_el)) @ _ACOUSTIC_WEIGHTS),
        "g_b_gap": half * ((c_mode * (phi_b * bond - m_el)) @ _ACOUSTIC_WEIGHTS),
        "g_bal_a": half * ((c_mode * phi_a) @ _ACOUSTIC_WEIGHTS),
        "g_bal_b": half * ((c_mode * phi_b) @ _ACOUSTIC_WEIGHTS),
        "g_bal_a_diff": half * ((c_mode * (phi_a - m_el)) @ _ACOUSTIC_WEIGHTS),
        "g_bal_b_diff": half * ((c_mode * (phi_b - m_el)) @ _ACOUSTIC_WEIGHTS),
        "g_dmm_nobond": half * ((c_mode * m_dmm) @ _ACOUSTIC_WEIGHTS),
        "g_amm_nobond": half * ((c_mode * m_smooth) @ _ACOUSTIC_WEIGHTS),
        "g_mixed_nobond": half * ((c_mode * m_mixed) @ _ACOUSTIC_WEIGHTS),
        "g_el_l": half * ((c_mode * (m_mixed * b_l)) @ _ACOUSTIC_WEIGHTS),
        "g_el_t": half * ((c_mode * (m_mixed * b_t)) @ _ACOUSTIC_WEIGHTS),
        "g_spec_num": half * ((c_mode * (phi_min * spec)) @ _ACOUSTIC_WEIGHTS),
        "g_spec_den": half * ((c_mode * phi_min) @ _ACOUSTIC_WEIGHTS),
    }

def _normal_contact_factor(interface: InterfaceData) -> float:
    """Dimensionless symmetric contact factor in [0, 1] for metal/metal electronic transmission."""
    if interface.k_normal_n_m3 == 0.0:
        return 0.0
    inv_a = 0.0 if math.isinf(interface.left.bulk_stiffness_normal_n_m3) else 0.5 / interface.left.bulk_stiffness_normal_n_m3
    inv_b = 0.0 if math.isinf(interface.right.bulk_stiffness_normal_n_m3) else 0.5 / interface.right.bulk_stiffness_normal_n_m3
    inv_harm = inv_a + inv_b
    if math.isinf(interface.k_normal_n_m3) or inv_harm == 0.0:
        return 1.0
    return float(min(interface.k_normal_n_m3 * inv_harm, 1.0))

SHEAR_MODES: tuple[str, ...] = ("rigid", "adhesion_floor", "normal_scaled", "none")
PROBE_MODES: tuple[str, ...] = ("4p", "2p")

def _effective_shear_stiffness(
    k_normal_n_m3: float,
    k_shear_n_m3: float,
    k_bulk_n_a: float,
    k_bulk_n_b: float,
    k_bulk_s_a: float,
    k_bulk_s_b: float,
    shear_mode: str,
) -> float:
    """Resolve effective interfacial shear stiffness according to the selected transport shear_mode."""
    if shear_mode == "rigid":
        return k_shear_n_m3
    if shear_mode == "none":
        return 0.0 if (k_normal_n_m3 == 0.0 and k_shear_n_m3 == 0.0) else math.inf
    inv_bulk_n = (0.0 if math.isinf(k_bulk_n_a) else 0.5 / k_bulk_n_a) + (
        0.0 if math.isinf(k_bulk_n_b) else 0.5 / k_bulk_n_b
    )
    inv_bulk_s = (0.0 if math.isinf(k_bulk_s_a) else 0.5 / k_bulk_s_a) + (
        0.0 if math.isinf(k_bulk_s_b) else 0.5 / k_bulk_s_b
    )
    if k_normal_n_m3 == 0.0:
        k_s_from_n = 0.0
    elif math.isinf(k_normal_n_m3) or inv_bulk_n == 0.0 or inv_bulk_s == 0.0:
        k_s_from_n = math.inf
    else:
        r_n = k_normal_n_m3 * inv_bulk_n
        k_s_from_n = r_n / inv_bulk_s
    if shear_mode == "normal_scaled":
        return float(k_s_from_n)
    if shear_mode == "adhesion_floor":
        return float(max(k_shear_n_m3, k_s_from_n))
    raise ValueError(f"Unsupported shear_mode {shear_mode!r}; expected one of {SHEAR_MODES}.")

def single_interface_conductance(
    interface: InterfaceData,
    temperatures_k: ArrayLike,
    params: UniversalParams | None = None,
    *,
    shear_mode: str = "rigid",
    probe_mode: str = "4p",
    inelastic_enabled: bool = True,
) -> dict[str, Any]:
    """Compute conductance and per-channel diagnostics for one interface."""
    if shear_mode not in SHEAR_MODES:
        raise ValueError(f"Unsupported shear_mode {shear_mode!r}; expected one of {SHEAR_MODES}.")
    if probe_mode not in PROBE_MODES:
        raise ValueError(f"Unsupported probe_mode {probe_mode!r}; expected one of {PROBE_MODES}.")
    temperatures = checked_temperatures(temperatures_k)
    active = params if params is not None else UniversalParams()
    left, right = interface.left, interface.right

    edges, phi_a, phi_b = align_spectral_fluxes(
        left.omega_edges_rad_s, left.phi_m2_s_rad, right.omega_edges_rad_s, right.phi_m2_s_rad
    )
    centers = 0.5 * (edges[:-1] + edges[1:])

    # 1. Symmetric elastic fluxes M_smooth and M_DMM.
    tau_amm = compute_amm_efficiency(left.solid, right.solid)
    m_smooth = tau_amm * np.minimum(phi_a, phi_b)
    phi_sum = phi_a + phi_b
    m_dmm = np.divide(phi_a * phi_b, phi_sum, out=np.zeros_like(phi_sum), where=phi_sum > 0.0)

    # 2. Mismatch-aware Ziman specularity p(omega).
    eta_eff = math.hypot(interface.roughness_m, interface.mismatch_length_m)
    c_eff = 0.5 * (debye_sound_speed(left.solid) + debye_sound_speed(right.solid))
    c_eta_eta_over_c = (active.c_eta * eta_eff / c_eff) if (eta_eff > 0.0 and active.c_eta > 0.0) else 0.0
    if c_eta_eta_over_c == 0.0:
        specularity = np.ones_like(centers)
    else:
        specularity = np.exp(-4.0 * (c_eta_eta_over_c * centers) ** 2)

    # 3. Excess interfacial compliance and flux-weighted Prasher bonding B(omega).
    k_shear_eff = _effective_shear_stiffness(
        interface.k_normal_n_m3,
        interface.k_shear_n_m3,
        left.bulk_stiffness_normal_n_m3,
        right.bulk_stiffness_normal_n_m3,
        left.bulk_stiffness_shear_n_m3,
        right.bulk_stiffness_shear_n_m3,
        shear_mode,
    )
    k_ex_n = _excess_stiffness(interface.k_normal_n_m3, left.bulk_stiffness_normal_n_m3, right.bulk_stiffness_normal_n_m3)
    k_ex_s = _excess_stiffness(k_shear_eff, left.bulk_stiffness_shear_n_m3, right.bulk_stiffness_shear_n_m3)
    z_l_a = left.solid.density_kg_m3 * left.solid.longitudinal_m_s
    z_l_b = right.solid.density_kg_m3 * right.solid.longitudinal_m_s
    z_t_a = left.solid.density_kg_m3 * left.solid.transverse_m_s
    z_t_b = right.solid.density_kg_m3 * right.solid.transverse_m_s
    omega_k_l = active.c_k * k_ex_n * (z_l_a + z_l_b) / (z_l_a * z_l_b)
    omega_k_t = active.c_k * k_ex_s * (z_t_a + z_t_b) / (z_t_a * z_t_b)
    w_l, w_t = polarization_flux_weights(left.solid, right.solid)
    b_l = _prasher_branch_factor(centers, omega_k_l)
    b_t = _prasher_branch_factor(centers, omega_k_t)
    bonding = w_l * b_l + w_t * b_t

    # 4. Split Landauer integral: exact Gauss-Legendre on [0, omega_split] + discrete full-BZ above omega_split.
    omega_soft_max = min(left.omega_max_rad_s, right.omega_max_rad_s)
    omega_split = min(max(left.acoustic_cutoff_rad_s, right.acoustic_cutoff_rad_s), omega_soft_max)
    low = _acoustic_low_omega_integrals(
        left,
        right,
        temperatures,
        omega_split,
        tau_amm=tau_amm,
        c_eta_eta_over_c=c_eta_eta_over_c,
        omega_k_l=omega_k_l,
        omega_k_t=omega_k_t,
        w_l=w_l,
        w_t=w_t,
    )

    c_mode = mode_heat_capacity(centers, temperatures)
    d_omega_above = _interval_overlap_widths(edges, omega_split, float(edges[-1]))
    phi_min = np.minimum(phi_a, phi_b)
    m_mixed_nobond = specularity * m_smooth + (1.0 - specularity) * m_dmm
    m_elastic = m_mixed_nobond * bonding
    el_integrand = m_elastic * d_omega_above
    g_elastic = low["g_el"] + c_mode @ el_integrand
    g_bal_a = low["g_bal_a"] + c_mode @ (phi_a * d_omega_above)
    g_bal_b = low["g_bal_b"] + c_mode @ (phi_b * d_omega_above)

    # Stage 5 ablation waterfall & flux-averaged channel factors (zero extra force calls).
    g_2p_dmm_nobond = low["g_dmm_nobond"] + c_mode @ (m_dmm * d_omega_above)
    g_2p_amm_nobond = low["g_amm_nobond"] + c_mode @ (m_smooth * d_omega_above)
    g_2p_mixed_nobond = low["g_mixed_nobond"] + c_mode @ (m_mixed_nobond * d_omega_above)
    g_el_l_only = low["g_el_l"] + c_mode @ (m_mixed_nobond * b_l * d_omega_above)
    g_el_t_only = low["g_el_t"] + c_mode @ (m_mixed_nobond * b_t * d_omega_above)
    spec_num = low["g_spec_num"] + c_mode @ (phi_min * specularity * d_omega_above)
    spec_den = low["g_spec_den"] + c_mode @ (phi_min * d_omega_above)
    mean_specularity = np.divide(spec_num, spec_den, out=np.ones_like(spec_num), where=spec_den > 0.0)
    mean_bonding = np.divide(g_elastic, g_2p_mixed_nobond, out=np.ones_like(g_elastic), where=g_2p_mixed_nobond > 0.0)
    mean_bonding_l = np.divide(g_el_l_only, g_2p_mixed_nobond, out=np.ones_like(g_el_l_only), where=g_2p_mixed_nobond > 0.0)
    mean_bonding_t = np.divide(g_el_t_only, g_2p_mixed_nobond, out=np.ones_like(g_el_t_only), where=g_2p_mixed_nobond > 0.0)

    # 5. 3-phonon-capped (2 * omega_max_soft), bond-coupled, Debye-scaled inelastic channel.
    # Subtract elastic flux from each side's ceiling integrand before BLAS summation to prevent
    # float64 cancellation / ULP drift when g_ceil == g_elastic (e.g. identical crystals).
    omega_cap = 2.0 * omega_soft_max
    d_omega_ceil = _interval_overlap_widths(edges, omega_split, omega_cap)
    g_a_gap = low["g_a_gap"] + c_mode @ (phi_a * bonding * d_omega_ceil - el_integrand)
    g_b_gap = low["g_b_gap"] + c_mode @ (phi_b * bonding * d_omega_ceil - el_integrand)
    g_min_gap = np.minimum(g_a_gap, g_b_gap)
    g_ceil = g_elastic + g_min_gap

    theta_min = min(left.debye_temperature_k, right.debye_temperature_k)
    f_c = debye_heat_capacity_fraction(theta_min, temperatures)
    if inelastic_enabled:
        activation = -np.expm1(-active.alpha_inel * (temperatures / theta_min) * f_c)
        g_inelastic = activation * np.maximum(g_min_gap, 0.0)
    else:
        activation = np.zeros_like(temperatures, dtype=float)
        g_inelastic = np.zeros_like(g_elastic, dtype=float)
    g_phonon_2p = g_elastic + g_inelastic

    # 6. Separate 2-probe ballistic conductance from intrinsic 4-probe Kapitza boundary resistance
    # (Simons 1974; Landry & McGaughey PRB 2009) strictly pointwise per temperature using the
    # cancellation-free difference:
    #   R_kapitza = 0.5 * ((G_bal_A - G_2p)/(G_2p * G_bal_A) + (G_bal_B - G_2p)/(G_2p * G_bal_B)).
    # Virtual self-interfaces (and probe_mode='2p') report 2-probe Landauer phonon conductance.
    diff_a = (low["g_bal_a_diff"] + c_mode @ ((phi_a - m_elastic) * d_omega_above)) - g_inelastic
    diff_b = (low["g_bal_b_diff"] + c_mode @ ((phi_b - m_elastic) * d_omega_above)) - g_inelastic
    term_a = np.divide(diff_a, g_phonon_2p * g_bal_a, out=np.full_like(diff_a, np.inf), where=(g_phonon_2p > 0.0) & (g_bal_a > 0.0))
    term_b = np.divide(diff_b, g_phonon_2p * g_bal_b, out=np.full_like(diff_b, np.inf), where=(g_phonon_2p > 0.0) & (g_bal_b > 0.0))
    r_diff = 0.5 * (term_a + term_b)
    r_kapitza = np.where(np.isfinite(r_diff), np.maximum(r_diff, 0.0), np.inf)
    if interface.is_virtual_self:
        r_kapitza = np.zeros_like(temperatures, dtype=float)
        g_phonon = g_phonon_2p
    elif probe_mode == "2p":
        g_phonon = g_phonon_2p
    else:
        g_phonon = np.where(
            ~np.isfinite(r_kapitza),
            0.0,
            np.divide(1.0, r_kapitza, out=np.full_like(r_kapitza, np.inf), where=r_kapitza > 0.0),
        )

    # 7. Electronic channels: bulk metal G_ep in series at metal/non-metal contacts, and
    # parallel EDMM electron-electron conductance G_ee at real metal/metal contacts.
    g_ee = np.zeros_like(temperatures, dtype=float)
    if left.is_metal != right.is_metal:
        metal_side = left if left.is_metal else right
        g_ep = bulk_metal_g_ep(metal_side, temperatures)
        g_total = _series_conductance(g_phonon, g_ep)
    elif left.is_metal and right.is_metal and not interface.is_virtual_self:
        g_ep = np.full_like(temperatures, np.inf)
        bond_contact = _normal_contact_factor(interface)
        if bond_contact > 0.0:
            z_e_a = bulk_metal_z_e(left, temperatures)
            z_e_b = bulk_metal_z_e(right, temperatures)
            g_ee = bond_contact * _series_conductance(z_e_a, z_e_b)
        g_total = g_phonon + g_ee
    else:
        g_ep = np.full_like(temperatures, np.inf)
        g_total = g_phonon

    r_total = np.where(
        np.isinf(g_total),
        0.0,
        np.divide(1.0, g_total, out=np.full_like(g_total, np.inf), where=g_total > 0.0),
    )

    # Stiffness saturation diagnostics (k_int / k_bulk_harm).
    inv_bulk_n = (0.0 if math.isinf(left.bulk_stiffness_normal_n_m3) else 0.5 / left.bulk_stiffness_normal_n_m3) + (
        0.0 if math.isinf(right.bulk_stiffness_normal_n_m3) else 0.5 / right.bulk_stiffness_normal_n_m3
    )
    inv_bulk_s = (0.0 if math.isinf(left.bulk_stiffness_shear_n_m3) else 0.5 / left.bulk_stiffness_shear_n_m3) + (
        0.0 if math.isinf(right.bulk_stiffness_shear_n_m3) else 0.5 / right.bulk_stiffness_shear_n_m3
    )
    k_normal_ratio = (
        float(interface.k_normal_n_m3 * inv_bulk_n)
        if (math.isfinite(interface.k_normal_n_m3) and inv_bulk_n > 0.0)
        else None
    )
    k_shear_ratio = (
        float(interface.k_shear_n_m3 * inv_bulk_s)
        if (math.isfinite(interface.k_shear_n_m3) and inv_bulk_s > 0.0)
        else None
    )
    k_shear_eff_ratio = (
        float(k_shear_eff * inv_bulk_s)
        if (math.isfinite(k_shear_eff) and inv_bulk_s > 0.0)
        else None
    )
    four_probe_amp = np.divide(
        g_phonon,
        g_phonon_2p,
        out=np.where(np.isinf(g_phonon), np.inf, 0.0),
        where=(g_phonon_2p > 0.0) & np.isfinite(g_phonon),
    )
    return {
        "label": interface.label or f"{left.name}/{right.name}",
        "temperatures_k": temperatures,
        "shear_mode": shear_mode,
        "probe_mode": probe_mode,
        "inelastic_enabled": inelastic_enabled,
        "g_w_m2_k": g_total,
        "r_k_m2_k_w": r_total,
        "r_kapitza_m2_k_w": r_kapitza,
        "g_2p_dmm_nobond_w_m2_k": g_2p_dmm_nobond,
        "g_2p_amm_nobond_w_m2_k": g_2p_amm_nobond,
        "g_2p_mixed_nobond_w_m2_k": g_2p_mixed_nobond,
        "g_elastic_w_m2_k": g_elastic,
        "g_inelastic_w_m2_k": g_inelastic,
        "g_phonon_2p_w_m2_k": g_phonon_2p,
        "g_phonon_w_m2_k": g_phonon,
        "four_probe_amp": four_probe_amp,
        "g_ceil_w_m2_k": g_ceil,
        "g_bal_left_w_m2_k": g_bal_a,
        "g_bal_right_w_m2_k": g_bal_b,
        "g_ep_w_m2_k": g_ep,
        "g_ee_w_m2_k": g_ee,
        "mean_specularity": mean_specularity,
        "mean_bonding": mean_bonding,
        "mean_bonding_l": mean_bonding_l,
        "mean_bonding_t": mean_bonding_t,
        "tau_amm": tau_amm,
        "w_l": w_l,
        "w_t": w_t,
        "roughness_geom_m": interface.roughness_m,
        "mismatch_length_m": interface.mismatch_length_m,
        "eta_eff_m": eta_eff,
        "k_normal_n_m3": interface.k_normal_n_m3,
        "k_shear_n_m3": interface.k_shear_n_m3,
        "k_shear_eff_n_m3": k_shear_eff,
        "k_excess_normal_n_m3": k_ex_n,
        "k_excess_shear_n_m3": k_ex_s,
        "k_normal_ratio": k_normal_ratio,
        "k_shear_ratio": k_shear_ratio,
        "k_shear_eff_ratio": k_shear_eff_ratio,
        "k_normal_saturated": bool(math.isinf(k_ex_n) and math.isfinite(interface.k_normal_n_m3) and inv_bulk_n > 0.0),
        "k_shear_saturated": bool(math.isinf(k_ex_s) and math.isfinite(k_shear_eff) and inv_bulk_s > 0.0),
        "omega_k_l_rad_s": omega_k_l,
        "omega_k_t_rad_s": omega_k_t,
        "inelastic_activation": activation,
        "fmax_init_ev_angstrom": interface.fmax_init_ev_angstrom,
        "fmax_final_ev_angstrom": interface.fmax_final_ev_angstrom,
        "relax_steps": interface.relax_steps,
        "k3_normal_n_m4": interface.k3_normal_n_m4,
        "gamma_int": interface.gamma_int,
        "interface_diagnostics": dict(interface.diagnostics),
    }

def stack_conductance(
    interfaces: Sequence[InterfaceData],
    interlayers: Sequence[InterlayerData],
    temperatures_k: ArrayLike,
    params: UniversalParams | None = None,
    *,
    shear_mode: str = "rigid",
    probe_mode: str = "4p",
    inelastic_enabled: bool = True,
) -> dict[str, Any]:
    """Compose interface and thick-interlayer resistances in series."""
    if not interfaces:
        raise ValueError("At least one interface is required (use a virtual self-interface for a perfect crystal).")
    temperatures = checked_temperatures(temperatures_k)
    active = params if params is not None else UniversalParams()

    r_boundary = np.zeros_like(temperatures, dtype=float)
    interface_reports = []
    for interface in interfaces:
        report = single_interface_conductance(
            interface,
            temperatures,
            active,
            shear_mode=shear_mode,
            probe_mode=probe_mode,
            inelastic_enabled=inelastic_enabled,
        )
        r_boundary = r_boundary + report["r_k_m2_k_w"]
        interface_reports.append(report)

    r_films = np.zeros_like(temperatures, dtype=float)
    interlayer_reports = []
    for layer in interlayers:
        kappa = layer.bulk.evaluate_kappa(temperatures)
        r_film = layer.thickness_m / kappa
        r_films = r_films + r_film
        interlayer_reports.append({
            "label": layer.label or layer.bulk.name,
            "thickness_m": layer.thickness_m,
            "kappa_w_m_k": kappa,
            "r_film_m2_k_w": r_film,
        })

    r_total = r_boundary + r_films
    n_inf = np.zeros_like(r_total, dtype=float)
    for rep in interface_reports:
        n_inf = n_inf + np.isinf(rep["r_k_m2_k_w"]).astype(float)
    for rep in interlayer_reports:
        n_inf = n_inf + np.isinf(rep["r_film_m2_k_w"]).astype(float)
    finite_pos = np.isfinite(r_total) & (r_total > 0.0)
    for rep in interface_reports:
        r_part = rep["r_k_m2_k_w"]
        share = np.divide(100.0 * r_part, r_total, out=np.zeros_like(r_total), where=finite_pos & np.isfinite(r_part))
        rep["r_share_pct"] = np.where(np.isinf(r_part) & (n_inf > 0.0), 100.0 / np.maximum(n_inf, 1.0), share)
    for rep in interlayer_reports:
        r_part = rep["r_film_m2_k_w"]
        share = np.divide(100.0 * r_part, r_total, out=np.zeros_like(r_total), where=finite_pos & np.isfinite(r_part))
        rep["r_share_pct"] = np.where(np.isinf(r_part) & (n_inf > 0.0), 100.0 / np.maximum(n_inf, 1.0), share)
    g_total = np.where(
        ~np.isfinite(r_total),
        0.0,
        np.divide(1.0, r_total, out=np.full_like(r_total, np.inf), where=r_total > 0.0),
    )
    g_boundary = np.where(
        ~np.isfinite(r_boundary),
        0.0,
        np.divide(1.0, r_boundary, out=np.full_like(r_boundary, np.inf), where=r_boundary > 0.0),
    )
    return {
        "temperatures_k": temperatures,
        "g_w_m2_k": g_total,
        "g_mw_m2_k": g_total / 1e6,
        "r_k_m2_k_w": r_total,
        "g_boundary_w_m2_k": g_boundary,
        "g_boundary_mw_m2_k": g_boundary / 1e6,
        "r_boundary_m2_k_w": r_boundary,
        "interfaces": interface_reports,
        "interlayers": interlayer_reports,
    }
