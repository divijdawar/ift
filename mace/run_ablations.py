"""Offline 16-variant transport ablation runner over a persisted FeatureCache (zero GPU calls)."""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

_MACE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _MACE_DIR.parent
for _path in (_MACE_DIR, _REPO_ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.append(_path_str)

from model.forces import FeatureCache
from model.params import UniversalParams, load_default_params
from model.transport import PROBE_MODES, SHEAR_MODES, stack_conductance

def _load_latest_cached_cases(cache_dir: str | Path) -> dict[str, tuple[list[Any], list[Any], dict[str, Any]]]:
    cache = FeatureCache(cache_dir)
    root = Path(cache_dir)
    by_case: dict[str, tuple[float, list[Any], list[Any], dict[str, Any]]] = {}
    for json_path in sorted(root.glob("*.json")):
        npz_path = json_path.with_suffix(".npz")
        if not npz_path.is_file():
            continue
        interfaces, interlayers, meta = cache.load_entry_paths(json_path, npz_path)
        case_id = str(meta.get("case_id") or json_path.stem)
        mtime = json_path.stat().st_mtime
        prev = by_case.get(case_id)
        if prev is None or mtime >= prev[0]:
            by_case[case_id] = (mtime, interfaces, interlayers, meta)
    return {cid: (itfs, ils, meta) for cid, (_, itfs, ils, meta) in sorted(by_case.items())}

def _geom_mean(values: list[float]) -> float | None:
    pos = [v for v in values if math.isfinite(v) and v > 0.0]
    if not pos:
        return None
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))

def _interp_at(temps: list[float], values: list[float], target_k: float) -> float | None:
    if not temps or not values:
        return None
    idx = min(range(len(temps)), key=lambda i: abs(temps[i] - target_k))
    val = values[idx]
    return float(val) if (val is not None and math.isfinite(val)) else None

def evaluate_ablation_grid(
    cache_dir: str | Path,
    *,
    params: UniversalParams | None = None,
    inputs_json: str | Path | None = None,
    default_temperatures: list[float] | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Replay all 16 (shear_mode x probe_mode x inelastic) variants over cached stack features."""
    active_params = params if params is not None else load_default_params()
    cases = _load_latest_cached_cases(cache_dir)
    if not cases:
        raise ValueError(f"No cached FeatureCache entries found in {cache_dir}.")

    inputs_temps: dict[str, list[float]] = {}
    total_structures = len(cases)
    if inputs_json is not None:
        raw_inputs = json.loads(Path(inputs_json).read_text(encoding="utf-8"))
        structs = raw_inputs.get("structures", {})
        total_structures = len(structs) or total_structures
        for cid, entry in structs.items():
            inputs_temps[cid] = [float(t) for t in entry.get("temperatures_K", [])]

    fallback_temps = default_temperatures or [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0]
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    grid: dict[str, dict[str, Any]] = {}
    for shear_mode in SHEAR_MODES:
        for probe_mode in PROBE_MODES:
            for inelastic_enabled in (True, False):
                variant = f"{shear_mode}__{probe_mode}__{'inel' if inelastic_enabled else 'el'}"
                answers: dict[str, dict[str, list[float]]] = {}
                boundary: dict[str, dict[str, list[float]]] = {}
                status: dict[str, dict[str, Any]] = {}
                for cid, (interfaces, interlayers, meta) in cases.items():
                    temps = inputs_temps.get(cid) or [float(t) for t in meta.get("temperatures_k", [])] or fallback_temps
                    res = stack_conductance(
                        interfaces,
                        interlayers,
                        temps,
                        active_params,
                        shear_mode=shear_mode,
                        probe_mode=probe_mode,
                        inelastic_enabled=inelastic_enabled,
                    )
                    g_list = [float(v) for v in res["g_mw_m2_k"]]
                    gb_list = [float(v) for v in res["g_boundary_mw_m2_k"]]
                    answers[cid] = {"T": temps, "G": g_list}
                    boundary[cid] = {"T": temps, "G": gb_list}
                    status[cid] = {"status": "ok", "seconds": 0.0}
                payload = {
                    "answers": answers,
                    "status": status,
                    "harness": "05-2",
                    "set": "public",
                    "predict": f"ablation:{variant}",
                    "name": variant,
                    "structures": total_structures,
                    "seconds": 0.0,
                }
                if out_path is not None:
                    (out_path / f"{variant}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                grid[variant] = {
                    "shear_mode": shear_mode,
                    "probe_mode": probe_mode,
                    "inelastic_enabled": inelastic_enabled,
                    "answers": answers,
                    "boundary": boundary,
                }
    return grid

def _fmt_opt(val: float | None, spec: str = "6.1f") -> str:
    return "-" if val is None else f"{val:{spec}}"

def format_ablation_summary(grid: dict[str, dict[str, Any]], target_temp_k: float = 300.0) -> str:
    """Format a compact 16-row comparison table across benchmark families (or all cached cases)."""
    sample_answers = next(iter(grid.values()))["answers"]
    case_ids = sorted(sample_answers)
    has_public_families = any(cid.startswith(("al_si", "al_gan", "cu_dia", "au_")) for cid in case_ids)

    lines: list[str] = []
    if has_public_families:
        lines.append("=== 16-VARIANT OFFLINE ABLATION SUMMARY (MW/m2K; PMMA ratios = stack / boundary) ===")
        lines.append(
            f"{'variant':28s} {'AlSi(100/300/700)':>19s} {'AlGaN(100/300/700)':>19s} "
            f"{'CuDia':>6s} {'Ti/Au':>11s} {'Ni/Au':>11s}"
        )
        for variant, data in grid.items():
            ans = data["answers"]
            bnd = data["boundary"]

            def group_t(prefix: str, t_k: float, src: dict[str, dict[str, list[float]]]) -> float | None:
                vals = [
                    v
                    for cid, entry in src.items()
                    if cid.startswith(prefix) and (v := _interp_at(entry["T"], entry["G"], t_k)) is not None
                ]
                return _geom_mean(vals)

            alsi_str = "/".join(_fmt_opt(group_t("al_si111_", t, ans), "5.0f").strip() for t in (100.0, 300.0, 700.0))
            algan_str = "/".join(_fmt_opt(group_t("al_gan_", t, ans), "5.0f").strip() for t in (100.0, 300.0, 700.0))
            cudia = group_t("cu_dia_", 300.0, ans)

            au_s, ti_s, ni_s = group_t("au_pmma_si_", 300.0, ans), group_t("au_ti_pmma_si_", 300.0, ans), group_t("au_ni_pmma_si_", 300.0, ans)
            au_b, ti_b, ni_b = group_t("au_pmma_si_", 300.0, bnd), group_t("au_ti_pmma_si_", 300.0, bnd), group_t("au_ni_pmma_si_", 300.0, bnd)
            ti_ratio_s = (ti_s / au_s) if (ti_s and au_s) else None
            ti_ratio_b = (ti_b / au_b) if (ti_b and au_b) else None
            ni_ratio_s = (ni_s / au_s) if (ni_s and au_s) else None
            ni_ratio_b = (ni_b / au_b) if (ni_b and au_b) else None
            ti_str = f"{_fmt_opt(ti_ratio_s, '.2f')}/{_fmt_opt(ti_ratio_b, '.2f')}"
            ni_str = f"{_fmt_opt(ni_ratio_s, '.2f')}/{_fmt_opt(ni_ratio_b, '.2f')}"
            lines.append(f"{variant:28s} {alsi_str:>19s} {algan_str:>19s} {_fmt_opt(cudia, '6.1f')} {ti_str:>11s} {ni_str:>11s}")
        return "\n".join(lines)

    lines.append(f"=== 16-VARIANT OFFLINE ABLATION SUMMARY (MW/m2K at nearest T={target_temp_k:g} K) ===")
    header = f"{'variant':28s} " + " ".join(f"{cid[:12]:>12s}" for cid in case_ids)
    lines.append(header)
    for variant, data in grid.items():
        vals = [_fmt_opt(_interp_at(data["answers"][cid]["T"], data["answers"][cid]["G"], target_temp_k), "12.2f") for cid in case_ids]
        lines.append(f"{variant:28s} " + " ".join(vals))
    return "\n".join(lines)

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run 16-variant offline transport ablations from FeatureCache.")
    parser.add_argument("cache_dir", type=Path, help="Directory populated via IFT_CACHE_DIR")
    parser.add_argument("--inputs-json", type=Path, default=None, help="Optional challenge inputs.json for exact T grids")
    parser.add_argument("--params", type=Path, default=None, help="Optional universal params JSON")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to write score.py JSONs")
    parser.add_argument("--temp", type=float, default=300.0, metavar="K", help="Temperature for generic table")
    args = parser.parse_args(argv)
    params = UniversalParams.load(args.params) if args.params is not None else load_default_params()
    grid = evaluate_ablation_grid(
        args.cache_dir,
        params=params,
        inputs_json=args.inputs_json,
        out_dir=args.out_dir,
    )
    print(format_ablation_summary(grid, target_temp_k=args.temp))

if __name__ == "__main__":
    main()
