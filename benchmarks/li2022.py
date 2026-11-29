"""Evaluate conductance predictions against Li et al. (2022), Fig. 1a–b."""

import argparse
from collections.abc import Callable
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

import numpy as np
from numpy.typing import ArrayLike, NDArray

from benchmarks._prediction_arrays import real_prediction_array

DATASET = Path(__file__).with_name("data") / "li2022_fig1.csv"
ROOM_TEMPERATURE_K = 300.0
HIGH_TEMPERATURE_K = 400.0
CONTROL = "al_si_diffuse"
ROOM_TEMPERATURE_G = {"al_si_sharp": 379, "al_gan_sharp": 423, CONTROL: 309}
_SPECIMENS = {
    "al_si_sharp": {
        "role": "challenge", "stack": ["Al", "Si"], "orientation": "Al(111)/Si(111)",
        "interface": "atomically sharp", "al_thickness_nm": 80, "al_growth_temperature_c": 100,
    },
    "al_gan_sharp": {
        "role": "challenge", "stack": ["Al", "GaN"], "orientation": "Al(111)/GaN(0001)",
        "interface": "atomically sharp", "al_thickness_nm": 112, "al_growth_temperature_c": 150,
    },
    CONTROL: {
        "role": "control", "stack": ["Al", "Si"], "orientation": "Al(111)/Si(111)",
        "interface": "1.2-1.38 nm Al-Si intermixing", "al_thickness_nm": 153, "al_growth_temperature_c": 300,
    },
}
Prediction = Callable[[str, NDArray[np.float64]], ArrayLike]

def load_curves(*, include_control: bool = True) -> dict[str, dict[str, NDArray[np.float64]]]:
    """Return the Fig. 1 measurements grouped by specimen in temperature order."""
    columns = ("temperature_k", "g_mw_m2_k", "g_lower_mw_m2_k", "g_upper_mw_m2_k")
    points: dict[str, list[list[float]]] = {specimen: [] for specimen in ROOM_TEMPERATURE_G}
    with DATASET.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            points[row["specimen_id"]].append([float(row[column]) for column in columns])
    return {
        specimen: dict(zip(columns, np.asarray(sorted(rows)).T, strict=True))
        for specimen, rows in points.items()
        if include_control or specimen != CONTROL
    }

def evaluation_temperatures(curve: dict[str, NDArray[np.float64]]) -> NDArray[np.float64]:
    """Combine the Fig. 1 marker temperatures with the challenge's 300 K anchor."""
    return np.union1d(curve["temperature_k"], ROOM_TEMPERATURE_K)

def load_specimens(*, include_control: bool = True) -> dict[str, dict[str, object]]:
    """Return specimen metadata and requested temperatures without conductance labels."""
    return {
        specimen: {**deepcopy(_SPECIMENS[specimen]), "temperatures_k": evaluation_temperatures(curve).tolist()}
        for specimen, curve in load_curves(include_control=include_control).items()
    }

def _conductance(values: ArrayLike, temperatures: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    message = f"{name} must give one finite, nonnegative conductance per requested temperature."
    try:
        conductance = real_prediction_array(values)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if conductance.shape != temperatures.shape or not np.isfinite(conductance).all() or (conductance < 0).any():
        raise ValueError(message)
    return conductance

def evaluate(
    predict: Prediction,
    *,
    electron_phonon: Prediction | None = None,
    include_control: bool = True,
) -> dict:
    """Score a predictor that returns conductance in W/m²/K at the requested temperatures.

    With electron_phonon, predict supplies G_pp and electron_phonon supplies G_ep.
    Otherwise predict supplies total G. Neither callable receives measured conductance.
    """
    report = {}
    for specimen, curve in load_curves(include_control=include_control).items():
        temperatures = evaluation_temperatures(curve)
        prediction = _conductance(predict(specimen, temperatures), temperatures, specimen)
        if electron_phonon is not None:
            g_ep = _conductance(electron_phonon(specimen, temperatures), temperatures, f"{specimen} G_ep")
            if (g_ep == 0).any():
                raise ValueError(f"{specimen} G_ep must be strictly positive.")
            smaller, larger = np.minimum(prediction, g_ep), np.maximum(prediction, g_ep)
            prediction = smaller / (1 + smaller / larger)
        prediction = prediction / 1e6

        measured_t = curve["temperature_k"]
        measured_g = curve["g_mw_m2_k"]
        predicted_g = prediction[np.searchsorted(temperatures, measured_t)]
        predicted_room_g = float(prediction[np.searchsorted(temperatures, ROOM_TEMPERATURE_K)])
        high = measured_t >= HIGH_TEMPERATURE_K
        measured_slope = float(np.polyfit(measured_t[high], measured_g[high], 1)[0])
        predicted_slope = float(np.polyfit(measured_t[high], predicted_g[high], 1)[0])
        ref_room_g = ROOM_TEMPERATURE_G[specimen]
        within_bounds = (predicted_g >= curve["g_lower_mw_m2_k"]) & (predicted_g <= curve["g_upper_mw_m2_k"])
        errors = np.abs(predicted_g - measured_g)
        report[specimen] = {
            "role": _SPECIMENS[specimen]["role"],
            "n_measurements": measured_t.size,
            "room_temperature_k": ROOM_TEMPERATURE_K,
            "reference_room_g_mw_m2_k": ref_room_g,
            "predicted_room_g_mw_m2_k": predicted_room_g,
            "room_g_error_mw_m2_k": predicted_room_g - ref_room_g,
            "room_g_rel_error": (predicted_room_g - ref_room_g) / ref_room_g,
            "curve_mae_mw_m2_k": float(np.mean(errors)),
            "curve_mape": float(np.mean(errors / measured_g)),
            "within_error_bar_count": int(within_bounds.sum()),
            "high_temperature_threshold_k": HIGH_TEMPERATURE_K,
            "high_temperature_n_measurements": int(high.sum()),
            "measured_slope_mw_m2_k2": measured_slope,
            "predicted_slope_mw_m2_k2": predicted_slope,
            "slope_error_mw_m2_k2": predicted_slope - measured_slope,
        }
    return report

def _read_predictions(path: Path, *, include_control: bool) -> tuple[Prediction, Prediction | None]:
    keys = ("specimen_id", "temperature_k")
    total_columns = ("g_w_m2_k",)
    phonon_columns = ("g_pp_w_m2_k", "g_ep_w_m2_k")
    expected = {
        (specimen, round(float(temperature), 6))
        for specimen, curve in load_curves(include_control=include_control).items()
        for temperature in evaluation_temperatures(curve)
    }
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        if set(keys + total_columns) <= fields and not fields.intersection(phonon_columns):
            value_columns = total_columns
        elif set(keys + phonon_columns) <= fields and not fields.intersection(total_columns):
            value_columns = phonon_columns
        else:
            raise ValueError("Provide specimen_id and temperature_k with g_w_m2_k or with both g_pp_w_m2_k and g_ep_w_m2_k.")

        values = {}
        for row in reader:
            try:
                key = (row["specimen_id"], round(float(row["temperature_k"]), 6))
                prediction = tuple(float(row[column]) for column in value_columns)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid numeric value on CSV line {reader.line_num}.") from error
            if key in values or key not in expected:
                raise ValueError(f"Unexpected or duplicate prediction for {key[0]} at {key[1]:g} K.")
            values[key] = prediction
    missing = expected - values.keys()
    if missing:
        specimen, temperature = min(missing)
        raise ValueError(f"Missing {len(missing)} prediction rows, including {specimen} at {temperature:g} K.")

    def predict(specimen: str, temperatures: NDArray[np.float64]) -> list[float]:
        return [values[specimen, round(float(temperature), 6)][0] for temperature in temperatures]

    def electron_phonon(specimen: str, temperatures: NDArray[np.float64]) -> list[float]:
        return [values[specimen, round(float(temperature), 6)][1] for temperature in temperatures]

    return predict, electron_phonon if value_columns == phonon_columns else None

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("predictions", nargs="?", type=Path, help="Score a completed prediction CSV and print JSON.")
    action.add_argument("--inputs", action="store_true", help="Print specimen and temperature inputs as JSON.")
    action.add_argument("--template", action="store_true", help="Print the prediction CSV template.")
    parser.add_argument("--challenge-only", action="store_true", help="Evaluate only the two sharp interfaces.")
    args = parser.parse_args(argv)
    include_control = not args.challenge_only
    if args.inputs:
        print(json.dumps(load_specimens(include_control=include_control), indent=2, allow_nan=False))
        return
    if args.template:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("specimen_id", "temperature_k", "g_w_m2_k"))
        for specimen, curve in load_curves(include_control=include_control).items():
            writer.writerows((specimen, f"{temperature:g}", "") for temperature in evaluation_temperatures(curve))
        return
    try:
        predict, electron_phonon = _read_predictions(args.predictions, include_control=include_control)
        report = evaluate(predict, electron_phonon=electron_phonon, include_control=include_control)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
