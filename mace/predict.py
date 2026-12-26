"""Challenge entrypoint and CLI for predicting interfacial thermal conductance G(T)."""

import argparse
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
import warnings

import numpy as np
from numpy.typing import ArrayLike

# Support direct script invocation (`python mace/predict.py ...`) without shadowing `mace-torch`.
_MACE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _MACE_DIR.parent
for _path in (_MACE_DIR, _REPO_ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.append(_path_str)

from benchmarks.amm import IsotropicSolid
from model.forces import FeatureCache, ForceEngine, MaceForceEngine, extract_stack_features
from model.params import UniversalParams, load_default_params
from model.structure import (
    AtomStructure,
    LayerSpec,
    SegmentedStack,
    load_structure,
    segment_structure,
)
from model.transport import (
    BulkThermalData,
    InterfaceData,
    InterlayerData,
    checked_temperatures,
    debye_bulk_data,
    stack_conductance,
)

# Composition-based fallback elastic constants (density kg/m^3, c_L m/s, c_T m/s) used only when
# force evaluation or crystal parsing fails and allow_fallback=True.
_FALLBACK_ELASTICS: dict[str, tuple[float, float, float]] = {
    "Al": (2700.0, 6420.0, 3040.0),
    "Au": (19300.0, 3240.0, 1200.0),
    "Cu": (8960.0, 4760.0, 2325.0),
    "C": (3515.0, 18000.0, 12300.0),
    "GaN": (6150.0, 7960.0, 4130.0),
    "Ni": (8908.0, 6040.0, 3000.0),
    "PMMA": (1180.0, 2730.0, 1390.0),
    "Si": (2329.0, 8433.0, 5843.0),
    "SiO2": (2200.0, 5970.0, 3760.0),
    "Ti": (4506.0, 6070.0, 3125.0),
    "TiC": (4930.0, 9900.0, 6200.0),
}

def _resolve_params(context: Mapping[str, Any]) -> UniversalParams:
    raw = context.get("params")
    if raw is None:
        return load_default_params()
    if isinstance(raw, UniversalParams):
        return raw
    if isinstance(raw, (str, Path)):
        return UniversalParams.load(raw)
    if isinstance(raw, Mapping):
        return UniversalParams.from_dict(dict(raw))
    raise ValueError("context['params'] must be a UniversalParams, mapping, or JSON path.")

_ENGINE_CACHE: dict[tuple[str, bool, str, str | None, str], MaceForceEngine] = {}

def _resolve_engine(context: Mapping[str, Any]) -> ForceEngine:
    engine = context.get("engine")
    if engine is not None:
        return engine
    model_path = str(context.get("model") or os.environ.get("IFT_MACE_MODEL", "medium-omat-0"))
    dispersion = bool(context.get("dispersion", os.environ.get("IFT_MACE_DISPERSION", "1") != "0"))
    d3_damping = str(context.get("d3_damping", "bj"))
    device = context.get("device")
    default_dtype = str(context.get("default_dtype", "float64"))
    key = (model_path, dispersion, d3_damping, None if device is None else str(device), default_dtype)
    cached = _ENGINE_CACHE.get(key)
    if cached is not None:
        return cached
    created = MaceForceEngine(
        model=model_path,
        dispersion=dispersion,
        d3_damping=d3_damping,
        device=device,
        default_dtype=default_dtype,
    )
    _ENGINE_CACHE[key] = created
    return created

def _fallback_bulk_for_layer(layer: LayerSpec, stack: SegmentedStack) -> BulkThermalData:
    if layer.name in _FALLBACK_ELASTICS:
        rho, c_l, c_t = _FALLBACK_ELASTICS[layer.name]
    else:
        rho = max(layer.density_kg_m3, 500.0)
        c_l = 5200.0 if layer.is_metal else 6500.0
        c_t = 2600.0 if layer.is_metal else 3600.0
    solid = IsotropicSolid(density_kg_m3=rho, longitudinal_m_s=c_l, transverse_m_s=c_t)
    vol_m3 = stack.cross_section_area_m2 * max(layer.thickness_angstrom, 1.0) * 1e-10
    n_density = max(len(layer.atom_indices) / vol_m3, 1e27)
    return debye_bulk_data(
        name=layer.name,
        solid=solid,
        number_density_m3=n_density,
        is_metal=layer.is_metal,
        is_crystalline=layer.is_crystalline,
        composition=layer.composition,
    )

def _load_optional_bulk(context: Mapping[str, Any], key: str) -> AtomStructure | None:
    raw = context.get(key)
    if raw is None:
        return None
    return load_structure(raw)

def _fallback_predict(
    structure: AtomStructure,
    temperatures: np.ndarray,
    params: UniversalParams,
    reason: str,
    transport_axis: int | str | None,
    left_bulk: AtomStructure | None,
    right_bulk: AtomStructure | None,
) -> dict[str, Any]:
    warnings.warn(f"Falling back to Debye estimate because MACE/physics pipeline failed: {reason}", RuntimeWarning, stacklevel=3)
    stack = segment_structure(
        structure,
        transport_axis=transport_axis,
        left_bulk_structure=left_bulk,
        right_bulk_structure=right_bulk,
    )
    bulks = {layer.index: _fallback_bulk_for_layer(layer, stack) for layer in stack.layers if not layer.is_thin_bridge}
    interfaces = [
        InterfaceData(
            left=bulks[itf.left_layer_index],
            right=bulks[itf.right_layer_index],
            k_normal_n_m3=math.inf,
            k_shear_n_m3=math.inf,
            roughness_m=itf.roughness_m,
            mismatch_length_m=itf.mismatch_length_m,
            label=itf.label,
            is_virtual_self=itf.is_virtual_self,
        )
        for itf in stack.interfaces
    ]
    interlayers = [
        InterlayerData(
            bulk=bulks[idx],
            thickness_m=stack.layers[idx].thickness_angstrom * 1e-10,
            label=stack.layers[idx].name,
        )
        for idx in stack.interlayer_indices
    ]
    result = stack_conductance(interfaces, interlayers, temperatures, params)
    return _format_result(result, stack, params, used_fallback=True, fallback_reason=reason)

def _serialize_diagnostics(result: dict[str, Any], stack: SegmentedStack, params: UniversalParams) -> dict[str, Any]:
    return {
        "params": params.to_dict(),
        "n_atoms": len(stack.structure),
        "transport_axis": stack.axis,
        "normal": stack.normal.tolist(),
        "is_perfect_crystal": stack.is_perfect_crystal,
        "has_vacuum": stack.has_vacuum,
        "layers": [
            {
                "name": layer.name,
                "n_atoms": int(layer.atom_indices.size),
                "thickness_angstrom": layer.thickness_angstrom,
                "is_metal": layer.is_metal,
                "is_crystalline": layer.is_crystalline,
                "is_thin_bridge": layer.is_thin_bridge,
                "is_intermixed": layer.is_intermixed,
            }
            for layer in stack.layers
        ],
        "interfaces": [
            {
                "label": itf["label"],
                "g_w_m2_k": [None if math.isinf(v) else float(v) for v in itf["g_w_m2_k"]],
                "g_elastic_w_m2_k": itf["g_elastic_w_m2_k"].tolist(),
                "g_inelastic_w_m2_k": itf["g_inelastic_w_m2_k"].tolist(),
                "g_phonon_2p_w_m2_k": itf["g_phonon_2p_w_m2_k"].tolist(),
                "g_phonon_w_m2_k": [None if math.isinf(v) else float(v) for v in itf["g_phonon_w_m2_k"]],
                "r_kapitza_m2_k_w": [None if math.isinf(v) else float(v) for v in itf["r_kapitza_m2_k_w"]],
                "g_ep_w_m2_k": [None if math.isinf(v) else float(v) for v in itf["g_ep_w_m2_k"]],
                "g_ee_w_m2_k": itf["g_ee_w_m2_k"].tolist(),
                "tau_amm": itf["tau_amm"],
                "w_l": itf["w_l"],
                "w_t": itf["w_t"],
                "eta_eff_angstrom": itf["eta_eff_m"] * 1e10,
                "k_normal_ratio": itf["k_normal_ratio"],
                "k_shear_ratio": itf["k_shear_ratio"],
                "k_normal_saturated": itf["k_normal_saturated"],
                "k_shear_saturated": itf["k_shear_saturated"],
                "omega_k_l_thz": None if math.isinf(itf["omega_k_l_rad_s"]) else itf["omega_k_l_rad_s"] / (2 * np.pi * 1e12),
                "omega_k_t_thz": None if math.isinf(itf["omega_k_t_rad_s"]) else itf["omega_k_t_rad_s"] / (2 * np.pi * 1e12),
                "fmax_init_ev_angstrom": itf["fmax_init_ev_angstrom"],
                "fmax_final_ev_angstrom": itf["fmax_final_ev_angstrom"],
                "relax_steps": itf["relax_steps"],
                "k3_normal_n_m4": itf["k3_normal_n_m4"],
                "gamma_int": itf["gamma_int"],
            }
            for itf in result["interfaces"]
        ],
        "interlayers": [
            {
                "label": layer["label"],
                "thickness_nm": layer["thickness_m"] * 1e9,
                "kappa_w_m_k": layer["kappa_w_m_k"].tolist(),
                "r_film_m2_k_w": layer["r_film_m2_k_w"].tolist(),
            }
            for layer in result["interlayers"]
        ],
    }

def _format_result(
    result: dict[str, Any],
    stack: SegmentedStack,
    params: UniversalParams,
    *,
    used_fallback: bool,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "temperatures_k": result["temperatures_k"],
        "g_w_m2_k": result["g_w_m2_k"],
        "g_mw_m2_k": result["g_mw_m2_k"],
        "r_k_m2_k_w": result["r_k_m2_k_w"],
        "g_boundary_w_m2_k": result["g_boundary_w_m2_k"],
        "g_boundary_mw_m2_k": result["g_boundary_mw_m2_k"],
        "r_boundary_m2_k_w": result["r_boundary_m2_k_w"],
        "used_fallback": used_fallback,
        "fallback_reason": fallback_reason,
        "diagnostics": _serialize_diagnostics(result, stack, params),
    }

def predict_detailed(
    cif_path: str | Path | AtomStructure,
    temperatures: ArrayLike,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict G(T), R_K(T), and per-channel diagnostics from a structure file.

    Defaults to transport_axis=2 (c-axis) and allow_fallback=False so MACE or
    parsing errors surface loudly rather than silently returning Debye estimates.
    Honors context['left_cif'] and context['right_cif'] when provided by the harness.
    """
    ctx = dict(context or {})
    temps = checked_temperatures(temperatures)
    params = _resolve_params(ctx)
    structure = load_structure(cif_path)
    transport_axis = ctx.get("transport_axis", 2)
    allow_fallback = bool(ctx.get("allow_fallback", False))
    left_bulk = _load_optional_bulk(ctx, "left_cif")
    right_bulk = _load_optional_bulk(ctx, "right_cif")

    try:
        stack = segment_structure(
            structure,
            transport_axis=transport_axis,
            left_bulk_structure=left_bulk,
            right_bulk_structure=right_bulk,
        )
        engine = _resolve_engine(ctx)
        cache_dir = ctx.get("cache_dir")
        cache = FeatureCache(cache_dir) if cache_dir is not None else None
        raw_mesh = ctx.get("mesh_numbers")
        mesh_numbers = tuple(int(m) for m in raw_mesh) if raw_mesh is not None else None
        interfaces, interlayers = extract_stack_features(
            stack,
            engine,
            mesh_numbers=mesh_numbers,  # type: ignore[arg-type]
            bin_width_thz=float(ctx.get("bin_width_thz", 0.1)),
            crop_half_width_angstrom=ctx.get("crop_half_width_angstrom", 24.0),
            delta_angstrom=float(ctx.get("delta_angstrom", 0.02)),
            relax_interface=bool(ctx.get("relax_interface", True)),
            cache=cache,
        )
        result = stack_conductance(interfaces, interlayers, temps, params)
        return _format_result(result, stack, params, used_fallback=False)
    except Exception as error:
        if not allow_fallback:
            raise
        return _fallback_predict(structure, temps, params, str(error), transport_axis, left_bulk, right_bulk)

def predict(
    cif_path: str | Path | AtomStructure,
    temperatures: ArrayLike,
    context: Mapping[str, Any] | None = None,
) -> list[float]:
    """Challenge harness entrypoint returning predicted conductance G(T) in MW/(m^2 K)."""
    detailed = predict_detailed(cif_path, temperatures, context)
    return [float(val) for val in detailed["g_mw_m2_k"]]

def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Predict interfacial thermal conductance G(T) from a structure file.")
    parser.add_argument("structure", type=Path, help="Path to CIF, POSCAR, or extxyz structure file")
    parser.add_argument("--temperatures", type=float, nargs="+", default=[80.0, 300.0, 700.0], metavar="K")
    parser.add_argument("--left-cif", type=Path, default=None, help="Optional clean bulk CIF for the left lead")
    parser.add_argument("--right-cif", type=Path, default=None, help="Optional clean bulk CIF for the right lead")
    parser.add_argument("--axis", default="2", help="Transport lattice axis: 0, 1, 2 (default: 2 = c-axis), or 'auto'")
    parser.add_argument("--model", default=None, help="MACE model name or path to local .model weights")
    parser.add_argument("--no-dispersion", action="store_true", help="Disable D3(BJ) dispersion correction")
    parser.add_argument("--device", default=None, help="Torch device (cuda, mps, cpu)")
    parser.add_argument("--params", type=Path, default=None, help="Path to calibrated universal params JSON")
    parser.add_argument("--mesh", type=int, nargs=3, default=None, metavar=("NX", "NY", "NZ"))
    parser.add_argument("--bin-width", type=float, default=0.1, metavar="THZ")
    parser.add_argument("--crop-half-width", type=float, default=24.0, metavar="ANGSTROM")
    parser.add_argument("--no-relax", action="store_true", help="Disable conditional local interface relaxation")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for cached bulk/interface features")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow Debye fallback if force evaluation fails")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print full output as JSON")
    args = parser.parse_args(argv)

    transport_axis: int | str = "auto" if args.axis == "auto" else int(args.axis)
    context: dict[str, Any] = {
        "transport_axis": transport_axis,
        "dispersion": not args.no_dispersion,
        "bin_width_thz": args.bin_width,
        "crop_half_width_angstrom": args.crop_half_width,
        "relax_interface": not args.no_relax,
        "allow_fallback": args.allow_fallback,
    }
    if args.mesh is not None:
        context["mesh_numbers"] = tuple(args.mesh)
    if args.left_cif is not None:
        context["left_cif"] = args.left_cif
    if args.right_cif is not None:
        context["right_cif"] = args.right_cif
    if args.model is not None:
        context["model"] = args.model
    if args.device is not None:
        context["device"] = args.device
    if args.params is not None:
        context["params"] = args.params
    if args.cache_dir is not None:
        context["cache_dir"] = args.cache_dir

    try:
        output = predict_detailed(args.structure, args.temperatures, context)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    if args.as_json:
        payload = {
            **output,
            "temperatures_k": output["temperatures_k"].tolist(),
            "g_w_m2_k": [None if math.isinf(v) else float(v) for v in output["g_w_m2_k"]],
            "g_mw_m2_k": [None if math.isinf(v) else float(v) for v in output["g_mw_m2_k"]],
            "r_k_m2_k_w": [None if math.isinf(v) else float(v) for v in output["r_k_m2_k_w"]],
            "g_boundary_w_m2_k": [None if math.isinf(v) else float(v) for v in output["g_boundary_w_m2_k"]],
            "g_boundary_mw_m2_k": [None if math.isinf(v) else float(v) for v in output["g_boundary_mw_m2_k"]],
            "r_boundary_m2_k_w": [None if math.isinf(v) else float(v) for v in output["r_boundary_m2_k_w"]],
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        status = "FALLBACK (Debye)" if output["used_fallback"] else "MACE + Physics"
        print(f"Structure: {args.structure}  [{status}]")
        if output["fallback_reason"]:
            print(f"Fallback reason: {output['fallback_reason']}")
        print("\n  T (K)    G (MW/m²/K)    R_K (m² K/W)")
        for t_k, g_mw, r_k in zip(output["temperatures_k"], output["g_mw_m2_k"], output["r_k_m2_k_w"], strict=True):
            print(f"{t_k:7g}    {g_mw:11.3f}    {r_k:.4e}")
    return output

if __name__ == "__main__":
    main()
