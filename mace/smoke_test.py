"""Step 0 de-risk runner: verify bulk phonons, interface K_perp/K_par, crop convergence, and timing."""

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_MACE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _MACE_DIR.parent
for _path in (_MACE_DIR, _REPO_ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.append(_path_str)

from model.forces import (
    ForceEngine,
    HarmonicSpringEngine,
    MaceForceEngine,
    compute_crystalline_bulk,
    compute_interface_stiffness,
    extract_stack_features,
)
from model.params import load_default_params
from model.structure import AtomStructure, crop_interface_window, load_structure, segment_structure
from model.transport import stack_conductance

_THZ_TO_RAD_S = 2.0 * np.pi * 1e12

def _fcc_primitive(symbol: str, a_angstrom: float) -> AtomStructure:
    latt = 0.5 * a_angstrom * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    return AtomStructure(latt, np.zeros((1, 3)), (symbol,))

def _diamond_primitive(symbol: str, a_angstrom: float) -> AtomStructure:
    latt = 0.5 * a_angstrom * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    pos = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ latt
    return AtomStructure(latt, pos, (symbol, symbol))

def _rocksalt_primitive(sym_a: str, sym_b: str, a_angstrom: float) -> AtomStructure:
    latt = 0.5 * a_angstrom * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    pos = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) @ latt
    return AtomStructure(latt, pos, (sym_a, sym_b))

def default_bulk_crystals() -> dict[str, tuple[AtomStructure, bool]]:
    """Standard challenge bulk reference crystals for Step 0 phonon verification."""
    return {
        "Al": (_fcc_primitive("Al", 4.05), True),
        "Cu": (_fcc_primitive("Cu", 3.615), True),
        "Si": (_diamond_primitive("Si", 5.431), False),
        "C_diamond": (_diamond_primitive("C", 3.567), False),
        "TiC": (_rocksalt_primitive("Ti", "C", 4.328), True),
    }

def _default_spring_engine() -> HarmonicSpringEngine:
    # Include 2nd-neighbor shells on tetrahedral diamond-cubic Si and C to stabilize shear modes.
    return HarmonicSpringEngine(
        pair_params={
            ("Al", "Al"): (1.5, 2.86, 3.3),
            ("Cu", "Cu"): (1.8, 2.556, 3.0),
            ("Si", "Si"): [(4.0, 2.352, 1e-8, 2.8), (0.8, 3.840, 3.2, 4.1)],
            ("C", "C"): [(12.0, 1.544, 1e-8, 1.9), (2.5, 2.522, 2.1, 2.8)],
            ("Ti", "C"): (6.0, 2.164, 2.6),
            ("Ti", "Ti"): (2.0, 3.06, 3.5),
            ("Al", "Si"): (2.2, 2.60, 3.2),
            ("Cu", "C"): (0.6, 2.20, 2.9),
        },
        engine_name="step0-spring-demo",
    )

def run_bulk_phonon_checks(
    engine: ForceEngine,
    *,
    mesh_numbers: tuple[int, int, int] = (12, 12, 12),
) -> dict[str, Any]:
    """Run Step 0a: bulk phonon sound speeds, Debye temperatures, and bulk stiffnesses."""
    report: dict[str, Any] = {}
    for name, (prim, is_metal) in default_bulk_crystals().items():
        t0 = time.perf_counter()
        bulk = compute_crystalline_bulk(
            prim,
            engine,
            np.array([0.0, 0.0, 1.0]),
            name=name,
            is_metal=is_metal,
            mesh_numbers=mesh_numbers,
        )
        elapsed = time.perf_counter() - t0
        report[name] = {
            "density_kg_m3": round(bulk.solid.density_kg_m3, 1),
            "c_l_m_s": round(bulk.solid.longitudinal_m_s, 1),
            "c_t_m_s": round(bulk.solid.transverse_m_s, 1),
            "debye_k": round(bulk.debye_temperature_k, 1),
            "f_max_thz": round(bulk.omega_max_rad_s / _THZ_TO_RAD_S, 2),
            "k_bulk_normal_n_m3": bulk.bulk_stiffness_normal_n_m3,
            "k_bulk_shear_n_m3": bulk.bulk_stiffness_shear_n_m3,
            "elapsed_s": round(elapsed, 3),
        }
    return report

def run_interface_stiffness_checks(
    cif_paths: list[Path],
    engine: ForceEngine,
    *,
    crop_radii_angstrom: list[float | None],
    mesh_numbers: tuple[int, int, int] = (12, 12, 12),
) -> dict[str, Any]:
    """Run Step 0b & 0c: interface K_perp/K_par, f_K, crop-radius convergence, and timing."""
    params = load_default_params()
    report: dict[str, Any] = {}
    for path in cif_paths:
        structure = load_structure(path)
        stack = segment_structure(structure)
        t_single0 = time.perf_counter()
        engine.evaluate(structure)
        single_call_s = time.perf_counter() - t_single0

        crop_sweep: list[dict[str, Any]] = []
        for radius in crop_radii_angstrom:
            itf_entries = []
            t_crop0 = time.perf_counter()
            for itf in stack.interfaces:
                if itf.is_virtual_self:
                    continue
                window, loc_l, loc_r, loc_b = crop_interface_window(stack, itf, half_width_angstrom=radius)
                k_n, k_s = compute_interface_stiffness(
                    window, engine, stack.normal, stack.cross_section_area_m2, loc_l, loc_r, loc_b
                )
                itf_entries.append({
                    "label": itf.label,
                    "window_atoms": len(window),
                    "k_normal_n_m3": k_n,
                    "k_shear_n_m3": k_s,
                })
            crop_sweep.append({
                "half_width_angstrom": "full" if radius is None else radius,
                "elapsed_s": round(time.perf_counter() - t_crop0, 3),
                "interfaces": itf_entries,
            })

        interfaces, interlayers = extract_stack_features(
            stack, engine, mesh_numbers=mesh_numbers, crop_half_width_angstrom=crop_radii_angstrom[-1]
        )
        scored = stack_conductance(interfaces, interlayers, [300.0], params)
        report[str(path)] = {
            "n_atoms": len(structure),
            "single_full_eval_s": round(single_call_s, 3),
            "g_300k_mw_m2_k": float(scored["g_mw_m2_k"][0]),
            "g_boundary_300k_mw_m2_k": None if math.isinf(scored["g_boundary_mw_m2_k"][0]) else float(scored["g_boundary_mw_m2_k"][0]),
            "interfaces_300k": [
                {
                    "label": itf["label"],
                    "omega_k_l_thz": None if math.isinf(itf["omega_k_l_rad_s"]) else round(itf["omega_k_l_rad_s"] / _THZ_TO_RAD_S, 2),
                    "omega_k_t_thz": None if math.isinf(itf["omega_k_t_rad_s"]) else round(itf["omega_k_t_rad_s"] / _THZ_TO_RAD_S, 2),
                    "k_normal_ratio": itf["k_normal_ratio"],
                    "k_shear_ratio": itf["k_shear_ratio"],
                    "k_normal_saturated": itf["k_normal_saturated"],
                    "k_shear_saturated": itf["k_shear_saturated"],
                    "eta_eff_angstrom": round(itf["eta_eff_m"] * 1e10, 3),
                    "g_el_mw": round(float(itf["g_elastic_w_m2_k"][0]) / 1e6, 2),
                    "g_inel_mw": round(float(itf["g_inelastic_w_m2_k"][0]) / 1e6, 2),
                    "g_ee_mw": round(float(itf["g_ee_w_m2_k"][0]) / 1e6, 2),
                    "fmax_init": itf["fmax_init_ev_angstrom"],
                    "fmax_final": itf["fmax_final_ev_angstrom"],
                    "relax_steps": itf["relax_steps"],
                    "k3_normal_n_m4": itf["k3_normal_n_m4"],
                    "gamma_int": itf["gamma_int"],
                }
                for itf in scored["interfaces"]
            ],
            "crop_convergence": crop_sweep,
        }
    return report

def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Step 0 de-risk smoke test for MACE + physics transport.")
    parser.add_argument("cifs", type=Path, nargs="*", help="Optional interface CIF/extxyz files to measure K and crop convergence")
    parser.add_argument("--engine", choices=("mace", "spring"), default="mace", help="Force engine backend")
    parser.add_argument("--model", default="medium-omat-0", help="MACE model name or local path")
    parser.add_argument("--no-dispersion", action="store_true", help="Disable D3(BJ) dispersion")
    parser.add_argument("--device", default=None, help="Torch device (cuda, mps, cpu)")
    parser.add_argument("--mesh", type=int, nargs=3, default=[12, 12, 12], metavar=("NX", "NY", "NZ"))
    parser.add_argument("--crop-radii", nargs="+", default=["12", "18", "24", "full"], help="Half-widths in A or 'full'")
    parser.add_argument("--skip-bulk", action="store_true", help="Skip built-in bulk crystal phonon checks")
    args = parser.parse_args(argv)

    engine: ForceEngine
    if args.engine == "spring":
        engine = _default_spring_engine()
    else:
        engine = MaceForceEngine(model=args.model, dispersion=not args.no_dispersion, device=args.device)

    radii: list[float | None] = [None if token.lower() == "full" else float(token) for token in args.crop_radii]
    mesh = (int(args.mesh[0]), int(args.mesh[1]), int(args.mesh[2]))
    output: dict[str, Any] = {"engine": engine.name}
    try:
        if not args.skip_bulk:
            output["bulk_phonons"] = run_bulk_phonon_checks(engine, mesh_numbers=mesh)
        if args.cifs:
            output["interfaces"] = run_interface_stiffness_checks(
                args.cifs, engine, crop_radii_angstrom=radii, mesh_numbers=mesh
            )
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(json.dumps(output, indent=2, allow_nan=False))
    return output

if __name__ == "__main__":
    main()
