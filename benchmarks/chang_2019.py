"""Evaluate the Chang et al. Cu/TiC/diamond conductance comparison."""

import argparse
from collections.abc import Mapping
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any

_DATA_PATH = Path(__file__).with_name("data") / "chang_2019.json"

def _load_dataset() -> dict[str, Any]:
    return json.loads(_DATA_PATH.read_text(encoding="utf-8"))

def load_specimens() -> dict[str, dict[str, Any]]:
    """Return the model inputs keyed by benchmark specimen ID."""
    return _load_dataset()["specimens"]

def evaluate(predictions_w_m2_k: Mapping[str, float]) -> dict[str, Any]:
    """Score effective conductance predictions in W/(m² K) for both specimens."""
    dataset = _load_dataset()
    comparison = dataset["comparison"]
    coated_id = comparison["numerator"]
    bare_id = comparison["denominator"]
    specimen_ids = dataset["specimens"].keys()
    if not isinstance(predictions_w_m2_k, Mapping) or predictions_w_m2_k.keys() != specimen_ids:
        raise ValueError(f"Provide one conductance for each specimen: {', '.join(specimen_ids)}.")

    conductances = {}
    for specimen_id in specimen_ids:
        value = predictions_w_m2_k[specimen_id]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{specimen_id} conductance must be finite and positive in W/(m² K).")
        conductances[specimen_id] = float(value)

    ratio = conductances[coated_id] / conductances[bare_id]
    target_ratio = comparison["target_ratio"]
    enhancement_percent = 100 * (ratio - 1)
    if not math.isfinite(enhancement_percent):
        raise ValueError("The ratio of predicted conductances is outside the finite numerical range.")

    specimens = {}
    for specimen_id, predicted in conductances.items():
        measurement = dataset["measurements"][specimen_id]
        reference = measurement["g_w_m2_k"] / 1e6
        predicted_mw = predicted / 1e6
        error = predicted_mw - reference
        bounds = measurement["error_bar_w_m2_k"]
        bounds_mw = [bound / 1e6 for bound in bounds] if bounds is not None else None
        specimens[specimen_id] = {
            "predicted_g_mw_m2_k": predicted_mw,
            "reference_g_mw_m2_k": reference,
            "g_error_mw_m2_k": error,
            "g_rel_error": error / reference,
            "reference_error_bar_mw_m2_k": bounds_mw,
            "within_error_bar": bounds_mw[0] <= predicted_mw <= bounds_mw[1] if bounds_mw is not None else None,
        }

    return {
        "predicted_ratio": ratio,
        "target_ratio": target_ratio,
        "ratio_error": ratio - target_ratio,
        "absolute_ratio_error": abs(ratio - target_ratio),
        "predicted_enhancement_percent": enhancement_percent,
        "specimens": specimens,
    }

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inputs", help="Print the model inputs as JSON.")
    score = commands.add_parser("score", help="Score conductances from a JSON file.")
    score.add_argument("predictions", type=Path, help="JSON object keyed by specimen ID, with conductances in W/(m² K).")
    args = parser.parse_args(argv)
    try:
        if args.command == "inputs":
            result = load_specimens()
        else:
            predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
            result = evaluate(predictions)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
