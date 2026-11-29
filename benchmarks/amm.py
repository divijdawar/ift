"""Isotropic elastic acoustic mismatch model for two bonded solids."""

import argparse
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

MODES = ("P", "SV", "SH")
_K_B = 1.380649e-23
_HBAR = 6.62607015e-34 / (2 * np.pi)
_THZ_TO_RAD_S = 2 * np.pi * 1e12
_THERMAL_TAIL_X = 60.0

@dataclass(frozen=True)
class IsotropicSolid:
    density_kg_m3: float
    longitudinal_m_s: float
    transverse_m_s: float

    def __post_init__(self) -> None:
        values = (self.density_kg_m3, self.longitudinal_m_s, self.transverse_m_s)
        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("Density and sound speeds must be finite and positive.")
        if self.longitudinal_m_s / self.transverse_m_s <= np.sqrt(4.0 / 3.0):
            raise ValueError("Sound speeds must give a positive isotropic bulk modulus.")

def _wave_speed(solid: IsotropicSolid, mode: str) -> float:
    return solid.longitudinal_m_s if mode == "P" else solid.transverse_m_s

def _wave_column(solid: IsotropicSolid, mode: str, p: float, sign: int) -> tuple[np.ndarray, float]:
    """Return displacement, traction divided by i*omega, and normal flux weight."""
    speed = _wave_speed(solid, mode)
    inverse_speed = 1.0 / speed
    q = sign * np.sqrt(complex((inverse_speed - p) * (inverse_speed + p)))
    slowness = np.array([p, 0.0, q])
    if mode == "P":
        polarization = speed * slowness
    elif mode == "SV":
        polarization = speed * np.array([q, 0.0, -p])
    else:
        polarization = np.array([0.0, 1.0, 0.0])

    density = solid.density_kg_m3
    shear = density * solid.transverse_m_s**2
    lame_lambda = density * solid.longitudinal_m_s**2 - 2 * shear
    traction = shear * (q * polarization + slowness * polarization[2])
    traction[2] += lame_lambda * (slowness @ polarization)
    return np.r_[polarization, traction], density * speed**2 * abs(q.real)

def scattering(
    a: IsotropicSolid, b: IsotropicSolid, incident_mode: str, p: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return reflected and transmitted energy fractions in P, SV, SH order.

    The horizontal slowness p is sin(incidence angle) / incident sound speed.
    The incident wave propagates from the negative-z side A toward side B.
    """
    if incident_mode not in MODES:
        raise ValueError("Incident mode must be P, SV, or SH.")
    if not np.isfinite(p) or not 0 <= p < 1.0 / _wave_speed(a, incident_mode):
        raise ValueError("Horizontal slowness must give a propagating, non-grazing incident wave.")

    incident, incident_flux = _wave_column(a, incident_mode, p, +1)
    reflected = [_wave_column(a, mode, p, -1) for mode in MODES]
    transmitted = [_wave_column(b, mode, p, +1) for mode in MODES]
    matrix = np.column_stack([column for column, _ in reflected] + [-column for column, _ in transmitted])

    impedance = max(a.density_kg_m3 * a.longitudinal_m_s, b.density_kg_m3 * b.longitudinal_m_s)
    matrix[3:] /= impedance
    incident[3:] /= impedance
    try:
        amplitudes = np.linalg.solve(matrix, -incident)
    except np.linalg.LinAlgError:
        # Coincident critical angles can leave grazing amplitudes undetermined.
        amplitudes = np.linalg.lstsq(matrix, -incident, rcond=None)[0]
        if not np.allclose(matrix @ amplitudes, -incident, rtol=1e-8, atol=1e-10):
            raise

    outgoing_flux = np.array([flux for _, flux in reflected + transmitted])
    fractions = np.abs(amplitudes)**2 * outgoing_flux / incident_flux
    return fractions[:3], fractions[3:]

def _angle_average(a: IsotropicSolid, b: IsotropicSolid, mode: str, nodes: np.ndarray, weights: np.ndarray) -> float:
    incident_speed = _wave_speed(a, mode)
    max_slowness = np.nextafter(1 / incident_speed, 0.0)
    speeds = (a.longitudinal_m_s, a.transverse_m_s, b.longitudinal_m_s, b.transverse_m_s)
    critical = {(incident_speed / speed)**2 for speed in speeds if speed > incident_speed}
    edges = [0.0, *sorted(critical), 1.0]

    # u = sin(theta)**2 includes the normal flux weighting. The quadratic
    # approach to each subinterval endpoint smooths critical-angle cusps.
    phase = (np.pi / 2) * (nodes + 1)
    normalized_u = np.sin(phase / 2)**2
    transformed_weights = np.sin(phase) * weights
    # Normalize the Jacobian-weighted rule to integrate constant transmission exactly.
    transformed_weights /= transformed_weights.sum()
    average = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        width = upper - lower
        u = lower + width * normalized_u
        # Interior nodes in a very narrow interval can round to grazing incidence.
        p = np.minimum(np.sqrt(u) / incident_speed, max_slowness)
        transmission = np.array([scattering(a, b, mode, slowness)[1].sum() for slowness in p])
        average += width * (transformed_weights @ transmission)
    return average

def acoustic_amm(
    a: IsotropicSolid,
    b: IsotropicSolid,
    temperatures_k: ArrayLike,
    omega_cut_rad_s: float,
    *,
    angle_order: int = 96,
    frequency_order: int = 96,
) -> dict[str, np.ndarray | float | str]:
    """Calculate conductance in W/m²/K and resistance in m² K/W.

    Use the same angular frequency cutoff in either direction. The angle
    averages are flux-weighted and follow the P, SV, SH mode order.
    """
    temperatures = np.atleast_1d(np.asarray(temperatures_k, dtype=float))
    if (
        temperatures.ndim != 1
        or temperatures.size == 0
        or not np.isfinite(temperatures).all()
        or np.any(temperatures <= 0)
    ):
        raise ValueError("Temperatures must be a finite, positive scalar or nonempty one-dimensional array in kelvin.")
    if not np.isfinite(omega_cut_rad_s) or omega_cut_rad_s <= 0:
        raise ValueError("Angular frequency cutoff must be finite and positive in rad/s.")
    for name, order in (("angle_order", angle_order), ("frequency_order", frequency_order)):
        if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
            raise ValueError(f"{name} must be a positive integer.")

    nodes, weights = np.polynomial.legendre.leggauss(angle_order)
    averages = np.array([_angle_average(a, b, mode, nodes, weights) for mode in MODES])
    speeds = np.array([_wave_speed(a, mode) for mode in MODES])
    spectrum_prefactor = np.sum(averages / speeds**2) / (8 * np.pi**2)

    nodes, weights = np.polynomial.legendre.leggauss(frequency_order)
    thermal_omega = (_K_B / _HBAR) * temperatures
    half_width = np.minimum(omega_cut_rad_s, _THERMAL_TAIL_X * thermal_omega) / 2
    omega = half_width[:, None] * (nodes + 1)
    x = omega / thermal_omega[:, None]
    ratio = np.divide(x * np.exp(-x / 2), -np.expm1(-x), out=np.ones_like(x), where=x > 0)
    heat_capacity = _K_B * ratio**2
    conductance = spectrum_prefactor * half_width * ((omega**2 * heat_capacity) @ weights)
    resistance = np.divide(1.0, conductance, out=np.full_like(conductance, np.inf), where=conductance > 0)

    return {
        "temperatures_k": temperatures,
        "angle_averaged_transmission": averages,
        "omega_cut_rad_s": float(omega_cut_rad_s),
        "cutoff_source": "caller-supplied cutoff",
        "g_w_m2_k": conductance,
        "r_k_m2_k_w": resistance,
    }

def _acoustic_debye_cutoff(solid: IsotropicSolid, primitive_volume_m3: float) -> float:
    """Return the lowest branch cutoff for one acoustic mode per primitive cell per branch."""
    if not np.isfinite(primitive_volume_m3) or primitive_volume_m3 <= 0:
        raise ValueError("Primitive-cell volume must be finite and positive in m³.")
    return solid.transverse_m_s * np.cbrt(6 * np.pi**2 / primitive_volume_m3)

def fetch_isotropic_solids(mpr: Any, material_ids: list[str]) -> dict[str, tuple[IsotropicSolid, float]]:
    """Get SI sound speeds from Materials Project VRH moduli and primitive-cell volumes."""
    from emmet.core.mpid import AlphaID

    def material_key(material_id: str) -> tuple[str, int]:
        # The API can return a padded alphabetic ID for a numeric request.
        prefix, _, _ = material_id.rpartition("-")
        return prefix or "mp", int(AlphaID(material_id))

    ids = list(dict.fromkeys(material_ids))
    summaries = mpr.materials.summary.search(
        material_ids=ids,
        all_fields=False,
        fields=["material_id", "density", "bulk_modulus", "shear_modulus", "structure"],
    )
    by_id = {material_key(str(summary["material_id"])): summary for summary in summaries}
    materials = {}
    for material_id in ids:
        summary = by_id.get(material_key(material_id))
        if summary is None:
            raise ValueError(f"{material_id}: material not found in Materials Project.")
        density = summary.get("density")
        bulk = (summary.get("bulk_modulus") or {}).get("vrh")
        shear = (summary.get("shear_modulus") or {}).get("vrh")
        structure = summary.get("structure")
        if density is None or bulk is None or shear is None or structure is None:
            raise ValueError(f"{material_id}: Materials Project density, VRH moduli, and structure are required.")
        if not all(np.isfinite(value) and value > 0 for value in (density, bulk, shear)):
            raise ValueError(f"{material_id}: Materials Project density and VRH moduli must be finite and positive.")

        rho = 1e3 * density
        bulk_pa, shear_pa = 1e9 * bulk, 1e9 * shear
        solid = IsotropicSolid(
            density_kg_m3=rho,
            longitudinal_m_s=np.sqrt((bulk_pa + 4 * shear_pa / 3) / rho),
            transverse_m_s=np.sqrt(shear_pa / rho),
        )
        if isinstance(structure, dict):
            from pymatgen.core import Structure
            structure = Structure.from_dict(structure)
        volume_m3 = structure.get_primitive_structure().volume * 1e-30
        materials[material_id] = (solid, volume_m3)
    return materials

def _positive_float(value: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite, positive number")
    return number

def main(argv: list[str] | None = None) -> dict[str, np.ndarray | float | str]:
    parser = argparse.ArgumentParser(description="Compute isotropic elastic AMM conductance for two Materials Project solids.")
    parser.add_argument("material_a", help="Materials Project ID of the first bulk solid")
    parser.add_argument("material_b", help="Materials Project ID of the second bulk solid")
    parser.add_argument(
        "--temperatures", type=_positive_float, nargs="+", metavar="K", default=[30, 300, 700],
        help="Temperatures in kelvin (default: 30 300 700)",
    )
    parser.add_argument("--cutoff-thz", type=_positive_float, metavar="THZ", help="Shared acoustic frequency cutoff (default: lowest acoustic Debye cutoff)")
    args = parser.parse_args(argv)
    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        parser.error("Set MP_API_KEY to your Materials Project API key.")

    try:
        from mp_api.client import MPRester
        from mp_api.client.core.exceptions import MPRestError
    except ModuleNotFoundError as error:
        if error.name != "mp_api":
            raise
        parser.error("Install the Materials Project client using uv sync --extra mp.")

    try:
        with MPRester(api_key=api_key, use_document_model=False) as mpr:
            materials = fetch_isotropic_solids(mpr, [args.material_a, args.material_b])
        solid_a, volume_a = materials[args.material_a]
        solid_b, volume_b = materials[args.material_b]
        if args.cutoff_thz is None:
            omega_cut = min(_acoustic_debye_cutoff(solid_a, volume_a), _acoustic_debye_cutoff(solid_b, volume_b))
            cutoff_source = "lowest acoustic Debye cutoff"
        else:
            omega_cut = args.cutoff_thz * _THZ_TO_RAD_S
            cutoff_source = "user-specified cutoff"
        result = acoustic_amm(solid_a, solid_b, args.temperatures, omega_cut)
        result["cutoff_source"] = cutoff_source
    except (MPRestError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print("Isotropic elastic AMM (Materials Project density and VRH moduli)")
    for material_id, solid in ((args.material_a, solid_a), (args.material_b, solid_b)):
        print(
            f"{material_id}  density {solid.density_kg_m3:.1f} kg/m³  "
            f"c_L {solid.longitudinal_m_s:.1f} m/s  c_T {solid.transverse_m_s:.1f} m/s"
        )
    print(f"Shared cutoff {omega_cut / _THZ_TO_RAD_S:.4g} THz ({cutoff_source})")
    print("\n  T (K)    G (MW/m²/K)    R_K (m² K/W)")
    for temperature, conductance, resistance in zip(
        result["temperatures_k"], result["g_w_m2_k"], result["r_k_m2_k_w"], strict=True
    ):
        print(f"{temperature:7g}    {conductance / 1e6:11.3f}    {resistance:.4e}")
    return result

if __name__ == "__main__":
    main()
