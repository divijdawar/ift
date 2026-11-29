"""Evaluate the Sandell et al. (2020) PMMA thickness and boundary conductance benchmark."""

import argparse
from collections.abc import Mapping
import csv
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from benchmarks._prediction_arrays import real_prediction_array

_DATA = Path(__file__).with_name("data")
_CURVE_COLUMNS = (
    "pmma_thickness_nm",
    "fig4_g_eff_mw_m2_k",
    "fig4_g_eff_lower_mw_m2_k",
    "fig4_g_eff_upper_mw_m2_k",
    "fig5_kappa_eff_w_m_k",
    "fig5_kappa_eff_lower_w_m_k",
    "fig5_kappa_eff_upper_w_m_k",
)

def _load_stacks() -> dict[str, Any]:
    return json.loads((_DATA / "sandell2020_stacks.json").read_text(encoding="utf-8"))

def load_curves() -> dict[str, dict[str, NDArray[np.float64]]]:
    """Return measured markers and error bars, ordered by thickness within each stack.

    Unavailable conductivity or error-bar values are NaN.
    """
    stacks: dict[str, list[tuple[float, ...]]] = {}
    with (_DATA / "sandell2020_fig4_fig5.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            values = tuple(float(row[column] or "nan") for column in _CURVE_COLUMNS)
            stacks.setdefault(row["stack_id"], []).append(values)
    return {
        stack: dict(zip(_CURVE_COLUMNS, np.asarray(sorted(rows)).T, strict=True))
        for stack, rows in stacks.items()
    }

def load_specimens() -> dict[str, dict[str, Any]]:
    """Return the sample metadata and matching model thicknesses."""
    source = _load_stacks()
    curves = load_curves()
    return {
        stack: {
            **source["experiment"],
            **details,
            "pmma_thickness_nm": curves[stack]["pmma_thickness_nm"].tolist(),
        }
        for stack, details in source["stacks"].items()
    }

def _checked_scalar(value: Any, label: str, *, allow_zero: bool = False) -> float:
    if (
        isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
        or value < 0 or (value == 0 and not allow_zero)
    ):
        requirement = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} must be finite and {requirement}.")
    return float(value)

def evaluate(predictions: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Score a combined boundary conductance and an effective curve for each stack.

    Supply g_boundary_w_m2_k and either kappa_pmma_w_m_k for the series model
    or g_eff_w_m2_k in the thickness order returned by load_specimens().
    """
    table_2 = _load_stacks()["table_2"]
    fits = table_2["fits"]
    exp_tol = table_2["total_experimental_error_percent"] / 100.0
    if not isinstance(predictions, Mapping) or predictions.keys() != fits.keys():
        raise ValueError("Provide predictions for aps, atps and anps.")
    report = {}
    boundaries = {}
    for stack, curve in load_curves().items():
        prediction = predictions[stack]
        series = {"g_boundary_w_m2_k", "kappa_pmma_w_m_k"}
        direct = {"g_boundary_w_m2_k", "g_eff_w_m2_k"}
        if not isinstance(prediction, Mapping) or prediction.keys() not in (series, direct):
            raise ValueError(f"{stack} must give g_boundary_w_m2_k and either kappa_pmma_w_m_k or g_eff_w_m2_k.")

        g_boundary = _checked_scalar(prediction["g_boundary_w_m2_k"], f"{stack} g_boundary_w_m2_k", allow_zero=True)
        boundaries[stack] = g_boundary
        thickness_m = curve["pmma_thickness_nm"] * 1e-9
        bulk_kappa = None
        if prediction.keys() == series:
            bulk_kappa = _checked_scalar(prediction["kappa_pmma_w_m_k"], f"{stack} kappa_pmma_w_m_k")
            # Combine the film and boundary conductances as series resistances.
            with np.errstate(over="ignore"):
                g_film = bulk_kappa / thickness_m
            smaller = np.minimum(g_boundary, g_film)
            larger = np.maximum(g_boundary, g_film)
            g_eff = smaller / (1.0 + smaller / larger)
        else:
            try:
                g_eff = real_prediction_array(prediction["g_eff_w_m2_k"])
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{stack} g_eff_w_m2_k must be a numeric array in thickness order.") from error
            if g_eff.shape != thickness_m.shape or not np.isfinite(g_eff).all() or (g_eff < 0).any():
                raise ValueError(f"{stack} g_eff_w_m2_k must give {thickness_m.size} finite, nonnegative values.")

        fig4_g = curve["fig4_g_eff_mw_m2_k"]
        fig5_kappa = curve["fig5_kappa_eff_w_m_k"]
        has_fig5 = np.isfinite(fig5_kappa)
        g_errors = np.abs(g_eff / 1e6 - fig4_g)
        kappa_errors = np.abs(thickness_m[has_fig5] * g_eff[has_fig5] - fig5_kappa[has_fig5])
        reference = fits[stack]
        ref_g = reference["g_boundary_mw_m2_k"]
        g_boundary_mw = g_boundary / 1e6
        boundary_error = g_boundary_mw - ref_g
        report[stack] = {
            "reference_g_boundary_mw_m2_k": ref_g,
            "predicted_g_boundary_mw_m2_k": g_boundary_mw,
            "g_boundary_error_mw_m2_k": boundary_error,
            "g_boundary_rel_error": boundary_error / ref_g,
            "g_boundary_within_experimental_error": ref_g * (1 - exp_tol) <= g_boundary_mw <= ref_g * (1 + exp_tol),
            "fig4_n_points": fig4_g.size,
            "fig4_g_eff_mae_mw_m2_k": float(np.mean(g_errors)),
            "fig4_g_eff_mape": float(np.mean(g_errors / fig4_g)),
            "fig5_n_points": int(has_fig5.sum()),
            "fig5_kappa_eff_mae_w_m_k": float(np.mean(kappa_errors)),
            "fig5_kappa_eff_mape": float(np.mean(kappa_errors / fig5_kappa[has_fig5])),
            "reference_kappa_pmma_w_m_k": reference["kappa_pmma_w_m_k"],
        }
        if bulk_kappa is not None:
            report[stack]["predicted_kappa_pmma_w_m_k"] = bulk_kappa
            report[stack]["kappa_pmma_error_w_m_k"] = bulk_kappa - reference["kappa_pmma_w_m_k"]

    g_aps = boundaries["aps"]
    comparisons = {
        "preserves_boundary_ordering": boundaries["anps"] > boundaries["atps"] > g_aps,
    }
    for stack in ("atps", "anps"):
        ratio = boundaries[stack] / g_aps if g_aps > 0 else math.inf
        comparisons[f"{stack}_to_aps_predicted_ratio"] = ratio if math.isfinite(ratio) else None
        comparisons[f"{stack}_to_aps_target_ratio"] = fits[stack]["g_boundary_mw_m2_k"] / fits["aps"]["g_boundary_mw_m2_k"]
    return {"comparisons": comparisons, "stacks": report}

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inputs", help="Print stack and thickness inputs as JSON.")
    score = commands.add_parser("score", help="Score model predictions from a JSON file.")
    score.add_argument("predictions", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "inputs":
            result = load_specimens()
        else:
            result = evaluate(json.loads(args.predictions.read_text(encoding="utf-8")))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(result, allow_nan=False, indent=2))

if __name__ == "__main__":
    main()
