"""Compact stage-by-stage reader for IFT_DIAG_LOG JSONL diagnostic traces."""

import argparse
import json
from pathlib import Path
from typing import Any

def _fmt(val: float | None, spec: str = ".1f", suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:{spec}}{suffix}"

def _nearest_temp_index(temps: list[float], target_k: float) -> int:
    return min(range(len(temps)), key=lambda i: abs(temps[i] - target_k))

def _case_name(rec: dict[str, Any]) -> str:
    run = rec.get("diagnostics", {}).get("run", {})
    if run.get("case_id"):
        return str(run["case_id"])
    if run.get("cif_path"):
        return Path(str(run["cif_path"])).stem
    return "unknown"

def _compact_error(message: str) -> str:
    lines = [ln.strip() for ln in str(message).splitlines() if ln.strip()]
    return lines[-1][:140] if lines else ""

def summarize_records(records: list[dict[str, Any]], target_temp_k: float = 300.0) -> str:
    """Format Stage 0-5 diagnostic tables from parsed JSONL records."""
    lines: list[str] = []

    lines.append(f"=== STAGE 0: RUN, TIMINGS & TOTAL CONDUCTANCE (nearest T={target_temp_k:g} K) ===")
    lines.append(
        f"{'case':20s} {'st':4s} {'cq':2s} {'atoms':>5s} {'tot_s':>6s} {'bulk':>5s} {'rel':>5s} {'stf':>5s} "
        f"{'vram':>5s} {'T_K':>5s} {'G_tot':>7s} {'G_bnd':>7s}  layers"
    )
    for rec in records:
        name = _case_name(rec)
        status = str(rec.get("status", "ok"))[:4]
        diag = rec.get("diagnostics", {})
        run = diag.get("run", {})
        t = run.get("timings_s", {})
        cq_val = run.get("cueq_enabled")
        cq = "Y" if cq_val is True else ("N" if cq_val is False else "-")
        if status == "erro":
            lines.append(f"{name:20s} ERR  {cq:2s} {rec.get('error_type', '')}: {_compact_error(rec.get('error', ''))}")
            continue
        temps = rec.get("temperatures_k", [])
        idx = _nearest_temp_index(temps, target_temp_k) if temps else 0
        t_k = temps[idx] if temps else None
        g_tot = rec.get("g_mw_m2_k", [None])[idx] if temps else None
        g_bnd = rec.get("g_boundary_mw_m2_k", [None])[idx] if temps else None
        layer_tags = [
            f"{ly['name']}({'C' if ly['is_crystalline'] else 'A'}{'*' if ly.get('used_bulk_override') else ''}{'B' if ly['is_thin_bridge'] else ''}:{ly['n_atoms']})"
            for ly in diag.get("layers", [])
        ]
        lines.append(
            f"{name:20s} {status:4s} {cq:2s} {diag.get('n_atoms', 0):5d} "
            f"{_fmt(t.get('total'), '6.1f')} {_fmt(t.get('bulk'), '5.1f')} {_fmt(t.get('relax'), '5.1f')} "
            f"{_fmt(t.get('stiffness'), '5.1f')} {_fmt(run.get('peak_vram_gb'), '5.2f')} "
            f"{_fmt(t_k, '5.0f')} {_fmt(g_tot, '7.1f')} {_fmt(g_bnd, '7.1f')}  {', '.join(layer_tags)}"
        )

    lines.append("\n=== STAGES 3-4: RELAXATION, STIFFNESS & SUPERLUBRICITY CHECK ===")
    lines.append(
        f"{'case / interface':34s} {'fmax(i->f)':>13s} {'st':>3s} {'bnd':>3s} "
        f"{'KN/Kb':>6s} {'KS/Kb':>6s} {'KSeff':>6s} {'fKL':>6s} {'fKT':>6s} {'neg%':>5s} {'canc':>5s} {'gam':>5s}"
    )
    for rec in records:
        if rec.get("status") == "error":
            continue
        name = _case_name(rec)
        for itf in rec.get("diagnostics", {}).get("interfaces", []):
            det = itf.get("details", {})
            rel = det.get("relax", {})
            stf = det.get("stiffness", {})
            tag = f"{name}/{itf['label']}"[:34]
            f_str = f"{_fmt(itf.get('fmax_init_ev_angstrom'), '.2f')}->{_fmt(itf.get('fmax_final_ev_angstrom'), '.2f')}"
            hit = "Y" if rel.get("hit_disp_bound") else ("N" if "hit_disp_bound" in rel else "-")
            neg_pct = None if stf.get("k_shear_neg_atom_frac") is None else 100.0 * stf["k_shear_neg_atom_frac"]
            lines.append(
                f"{tag:34s} {f_str:>13s} {int(itf.get('relax_steps', 0)):3d} {hit:>3s} "
                f"{_fmt(itf.get('k_normal_ratio'), '6.2f')} {_fmt(itf.get('k_shear_ratio'), '6.2f')} "
                f"{_fmt(itf.get('k_shear_eff_ratio'), '6.2f')} "
                f"{_fmt(itf.get('omega_k_l_thz'), '6.1f')} {_fmt(itf.get('omega_k_t_thz'), '6.2f')} "
                f"{_fmt(neg_pct, '5.0f')} {_fmt(stf.get('k_shear_cancel_ratio'), '5.1f')} "
                f"{_fmt(itf.get('gamma_int'), '5.1f')}"
            )

    lines.append(f"\n=== STAGE 5: CONDUCTANCE WATERFALL (MW/m2K at nearest T={target_temp_k:g} K) ===")
    lines.append(
        f"{'case / interface':30s} {'Gbal':>6s} {'DMM':>6s} {'AMM':>6s} {'Mix':>6s} {'Bond':>6s} "
        f"{'2p':>6s} {'4p':>6s} {'4p/2p':>5s} {'+El':>6s} {'p':>4s} {'BL':>4s} {'BT':>4s} {'R%':>5s}"
    )
    for rec in records:
        if rec.get("status") == "error":
            continue
        name = _case_name(rec)
        temps = rec.get("temperatures_k", [])
        if not temps:
            continue
        idx = _nearest_temp_index(temps, target_temp_k)
        for itf in rec.get("diagnostics", {}).get("interfaces", []):
            tag = f"{name}/{itf['label']}"[:30]
            gb_l = itf.get("g_bal_left_mw_m2_k", [None])[idx]
            gb_r = itf.get("g_bal_right_mw_m2_k", [None])[idx]
            gb_min = min(gb_l, gb_r) if (gb_l is not None and gb_r is not None) else None
            g_el = itf["g_elastic_w_m2_k"][idx] / 1e6
            g_2p = itf["g_phonon_2p_w_m2_k"][idx] / 1e6
            g_4p_raw = itf["g_phonon_w_m2_k"][idx]
            g_4p = None if g_4p_raw is None else g_4p_raw / 1e6
            g_tot_raw = itf["g_w_m2_k"][idx]
            g_tot = None if g_tot_raw is None else g_tot_raw / 1e6
            lines.append(
                f"{tag:30s} {_fmt(gb_min, '6.0f')} "
                f"{_fmt(itf.get('g_2p_dmm_nobond_mw_m2_k', [None])[idx], '6.0f')} "
                f"{_fmt(itf.get('g_2p_amm_nobond_mw_m2_k', [None])[idx], '6.0f')} "
                f"{_fmt(itf.get('g_2p_mixed_nobond_mw_m2_k', [None])[idx], '6.0f')} "
                f"{_fmt(g_el, '6.1f')} {_fmt(g_2p, '6.1f')} {_fmt(g_4p, '6.1f')} "
                f"{_fmt(itf.get('four_probe_amp', [None])[idx], '5.2f')} {_fmt(g_tot, '6.1f')} "
                f"{_fmt(itf.get('mean_specularity', [None])[idx], '4.2f')} "
                f"{_fmt(itf.get('mean_bonding_l', [None])[idx], '4.2f')} "
                f"{_fmt(itf.get('mean_bonding_t', [None])[idx], '4.2f')} "
                f"{_fmt(itf.get('r_share_pct', [None])[idx], '5.1f')}"
            )
        for il in rec.get("diagnostics", {}).get("interlayers", []):
            tag = f"{name}/[film:{il['label']}]"[:30]
            kappa = il["kappa_w_m_k"][idx]
            r_gw = il["r_film_m2_k_w"][idx] * 1e9
            r_pct = il.get("r_share_pct", [None])[idx]
            lines.append(
                f"{tag:30s}  d={il['thickness_nm']:.2f} nm, kappa={kappa:.2f} W/mK, "
                f"R={r_gw:.1f} m2K/GW, R%={_fmt(r_pct, '.1f')}%"
            )

    return "\n".join(lines)

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect IFT_DIAG_LOG JSONL traces stage by stage.")
    parser.add_argument("log_path", type=Path, help="Path to JSONL file written by IFT_DIAG_LOG")
    parser.add_argument("--temp", type=float, default=300.0, metavar="K", help="Temperature for waterfall table")
    args = parser.parse_args(argv)
    if not args.log_path.is_file():
        parser.exit(1, f"{parser.prog}: Diagnostic log not found: {args.log_path}\n")
    records = [json.loads(line) for line in args.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(summarize_records(records, target_temp_k=args.temp))

if __name__ == "__main__":
    main()
