"""Whole-material leave-one-out calibration for the three universal transport constants."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from model.params import UniversalParams
from model.transport import InterfaceData, InterlayerData, checked_temperatures, stack_conductance

DEFAULT_BOUNDS: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (0.0, 0.05, 0.0),
    (10.0, 20.0, 5.0),
)

@dataclass(frozen=True)
class CalibrationRecord:
    """Precomputed feature bundle and experimental measurements for one external specimen."""

    record_id: str
    material_group: str
    interfaces: tuple[InterfaceData, ...]
    interlayers: tuple[InterlayerData, ...]
    temperatures_k: NDArray[np.float64]
    measured_g_w_m2_k: NDArray[np.float64]
    held_out: bool = False

    def __post_init__(self) -> None:
        temps = checked_temperatures(self.temperatures_k)
        meas = np.atleast_1d(np.asarray(self.measured_g_w_m2_k, dtype=float))
        if meas.shape != temps.shape or not np.isfinite(meas).all() or np.any(meas <= 0.0):
            raise ValueError(f"{self.record_id}: measured_g_w_m2_k must give finite positive values matching temperatures_k.")
        if not self.interfaces:
            raise ValueError(f"{self.record_id}: at least one interface is required.")
        if not self.material_group.strip():
            raise ValueError(f"{self.record_id}: material_group must be a non-empty string.")
        object.__setattr__(self, "temperatures_k", temps)
        object.__setattr__(self, "measured_g_w_m2_k", meas)
        object.__setattr__(self, "interfaces", tuple(self.interfaces))
        object.__setattr__(self, "interlayers", tuple(self.interlayers))

@dataclass(frozen=True)
class FitMetrics:
    """Aggregate log-space and relative accuracy statistics across calibration records."""

    n_records: int
    n_points: int
    log_rmse: float
    mape: float
    median_factor_error: float

@dataclass(frozen=True)
class FitResult:
    """Result of fitting (c_eta, c_k, alpha_inel) on precomputed external features."""

    params: UniversalParams
    metrics: FitMetrics
    success: bool
    cost: float

def _log_residuals(records: Sequence[CalibrationRecord], params: UniversalParams) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    preds: list[NDArray[np.float64]] = []
    meas: list[NDArray[np.float64]] = []
    for rec in records:
        out = stack_conductance(rec.interfaces, rec.interlayers, rec.temperatures_k, params)
        g_pred = np.maximum(out["g_w_m2_k"], 1e-30)
        preds.append(g_pred)
        meas.append(rec.measured_g_w_m2_k)
    pred_all = np.concatenate(preds)
    meas_all = np.concatenate(meas)
    return np.log(pred_all) - np.log(meas_all), pred_all, meas_all

def evaluate_records(records: Sequence[CalibrationRecord], params: UniversalParams) -> FitMetrics:
    """Score UniversalParams against a sequence of precomputed CalibrationRecords."""
    if not records:
        raise ValueError("At least one calibration record is required.")
    log_err, pred_all, meas_all = _log_residuals(records, params)
    log_rmse = float(np.sqrt(np.mean(log_err**2)))
    mape = float(np.mean(np.abs(pred_all - meas_all) / meas_all))
    median_factor = float(np.exp(np.median(np.abs(log_err))))
    return FitMetrics(
        n_records=len(records),
        n_points=int(log_err.size),
        log_rmse=log_rmse,
        mape=mape,
        median_factor_error=median_factor,
    )

def fit_universal_params(
    records: Sequence[CalibrationRecord],
    *,
    initial: UniversalParams | None = None,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = DEFAULT_BOUNDS,
    huber_delta: float = 0.25,
) -> FitResult:
    """Fit (c_eta, c_k, alpha_inel) via Huber loss on log-conductance residuals."""
    if not records:
        raise ValueError("Provide at least one calibration record.")
    if any(rec.held_out for rec in records):
        raise ValueError("Refusing to fit on records marked held_out=True.")
    if not math.isfinite(huber_delta) or huber_delta <= 0.0:
        raise ValueError("huber_delta must be finite and positive.")

    start = initial if initial is not None else UniversalParams()
    x0 = np.array([start.c_eta, start.c_k, start.alpha_inel], dtype=float)
    lower, upper = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    x0 = np.clip(x0, lower + 1e-9, upper - 1e-9)

    def residual_vec(vec: NDArray[np.float64]) -> NDArray[np.float64]:
        params = UniversalParams(c_eta=float(vec[0]), c_k=float(vec[1]), alpha_inel=float(vec[2]))
        log_err, _, _ = _log_residuals(records, params)
        return log_err

    opt = least_squares(
        residual_vec,
        x0,
        bounds=(lower, upper),
        loss="huber",
        f_scale=huber_delta,
        max_nfev=400,
    )
    fitted = UniversalParams(c_eta=float(opt.x[0]), c_k=float(opt.x[1]), alpha_inel=float(opt.x[2]))
    metrics = evaluate_records(records, fitted)
    return FitResult(params=fitted, metrics=metrics, success=bool(opt.success), cost=float(opt.cost))

def lomo_cross_validate(
    records: Sequence[CalibrationRecord],
    *,
    initial: UniversalParams | None = None,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = DEFAULT_BOUNDS,
    huber_delta: float = 0.25,
) -> dict[str, Any]:
    """Run whole-material-group leave-one-out cross-validation and report parameter stability."""
    if any(rec.held_out for rec in records):
        raise ValueError("Exclude held_out=True challenge records before cross-validation.")
    groups = sorted({rec.material_group for rec in records})
    if len(groups) < 2:
        raise ValueError("Leave-one-material-out cross-validation requires at least two material groups.")

    folds = []
    oof_log_errors: list[NDArray[np.float64]] = []
    oof_preds: list[NDArray[np.float64]] = []
    oof_meas: list[NDArray[np.float64]] = []
    fold_params: list[tuple[float, float, float]] = []

    for held_group in groups:
        train = [rec for rec in records if rec.material_group != held_group]
        val = [rec for rec in records if rec.material_group == held_group]
        fit = fit_universal_params(train, initial=initial, bounds=bounds, huber_delta=huber_delta)
        log_err, pred_val, meas_val = _log_residuals(val, fit.params)
        oof_log_errors.append(log_err)
        oof_preds.append(pred_val)
        oof_meas.append(meas_val)
        fold_params.append((fit.params.c_eta, fit.params.c_k, fit.params.alpha_inel))
        folds.append({
            "held_out_group": held_group,
            "params": fit.params.to_dict(),
            "train_log_rmse": fit.metrics.log_rmse,
            "val_log_rmse": float(np.sqrt(np.mean(log_err**2))),
            "val_mape": float(np.mean(np.abs(pred_val - meas_val) / meas_val)),
            "val_median_factor_error": float(np.exp(np.median(np.abs(log_err)))),
        })

    all_log = np.concatenate(oof_log_errors)
    all_pred = np.concatenate(oof_preds)
    all_meas = np.concatenate(oof_meas)
    param_arr = np.asarray(fold_params, dtype=float)
    full_fit = fit_universal_params(records, initial=initial, bounds=bounds, huber_delta=huber_delta)
    return {
        "full_fit_params": full_fit.params.to_dict(),
        "oof_log_rmse": float(np.sqrt(np.mean(all_log**2))),
        "oof_mape": float(np.mean(np.abs(all_pred - all_meas) / all_meas)),
        "oof_median_factor_error": float(np.exp(np.median(np.abs(all_log)))),
        "param_mean_across_folds": {
            "c_eta": float(param_arr[:, 0].mean()),
            "c_k": float(param_arr[:, 1].mean()),
            "alpha_inel": float(param_arr[:, 2].mean()),
        },
        "param_std_across_folds": {
            "c_eta": float(param_arr[:, 0].std()),
            "c_k": float(param_arr[:, 1].std()),
            "alpha_inel": float(param_arr[:, 2].std()),
        },
        "folds": folds,
    }
