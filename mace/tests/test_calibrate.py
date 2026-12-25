"""Tests for whole-material LOMO-CV calibration and held-out benchmark guards."""

import numpy as np
import pytest

from benchmarks.amm import IsotropicSolid
from model.calibrate import CalibrationRecord, fit_universal_params, lomo_cross_validate
from model.params import UniversalParams
from model.transport import InterfaceData, debye_bulk_data, stack_conductance

def _synthetic_dataset(true_params: UniversalParams) -> list[CalibrationRecord]:
    bulks = {
        "Al": debye_bulk_data("Al", IsotropicSolid(2700.0, 6420.0, 3040.0), 6.02e28, is_metal=True, composition={"Al": 1.0}),
        "Si": debye_bulk_data("Si", IsotropicSolid(2329.0, 8433.0, 5843.0), 5.00e28, is_metal=False, composition={"Si": 1.0}),
        "Cu": debye_bulk_data("Cu", IsotropicSolid(8960.0, 4760.0, 2325.0), 8.49e28, is_metal=True, composition={"Cu": 1.0}),
        "Ge": debye_bulk_data("Ge", IsotropicSolid(5323.0, 5400.0, 3550.0), 4.42e28, is_metal=False, composition={"Ge": 1.0}),
        "Au": debye_bulk_data("Au", IsotropicSolid(19300.0, 3240.0, 1200.0), 5.90e28, is_metal=True, composition={"Au": 1.0}),
        "C": debye_bulk_data("C", IsotropicSolid(3515.0, 18000.0, 12300.0), 1.76e29, is_metal=False, composition={"C": 1.0}),
        "Pt": debye_bulk_data("Pt", IsotropicSolid(21450.0, 3960.0, 1670.0), 6.62e28, is_metal=True, composition={"Pt": 1.0}),
        "MgO": debye_bulk_data("MgO", IsotropicSolid(3580.0, 9100.0, 5600.0), 1.07e29, is_metal=False, composition={"Mg": 0.5, "O": 0.5}),
    }
    specs = [
        ("rec_al_si", "Al/Si", "Al", "Si", 4e19, 1.5e19, 0.8e-10),
        ("rec_cu_c", "Cu/C", "Cu", "C", 2e19, 8e18, 0.7e-10),
        ("rec_au_ge", "Au/Ge", "Au", "Ge", 1.2e19, 5e18, 1.1e-10),
        ("rec_pt_mgo", "Pt/MgO", "Pt", "MgO", 6e19, 2.5e19, 0.6e-10),
    ]
    temps = np.array([80.0, 150.0, 300.0, 500.0, 700.0])
    records = []
    for rec_id, group, left, right, k_n, k_s, eta in specs:
        itf = InterfaceData(bulks[left], bulks[right], k_normal_n_m3=k_n, k_shear_n_m3=k_s, mismatch_length_m=eta)
        g_true = stack_conductance([itf], [], temps, true_params)["g_w_m2_k"]
        records.append(
            CalibrationRecord(
                record_id=rec_id,
                material_group=group,
                interfaces=(itf,),
                interlayers=(),
                temperatures_k=temps,
                measured_g_w_m2_k=g_true,
            )
        )
    return records

def test_fit_and_lomo_cv_recover_true_universal_constants():
    true_params = UniversalParams(c_eta=1.35, c_k=0.85, alpha_inel=0.4)
    records = _synthetic_dataset(true_params)

    fit = fit_universal_params(records, initial=UniversalParams(c_eta=0.6, c_k=1.8, alpha_inel=0.1))
    assert fit.success is True
    assert fit.metrics.log_rmse < 1e-4
    assert fit.params.c_eta == pytest.approx(true_params.c_eta, rel=2e-2)
    assert fit.params.c_k == pytest.approx(true_params.c_k, rel=2e-2)
    assert fit.params.alpha_inel == pytest.approx(true_params.alpha_inel, rel=2e-2)

    cv = lomo_cross_validate(records, initial=UniversalParams(c_eta=0.8, c_k=1.4, alpha_inel=0.2))
    assert len(cv["folds"]) == 4
    assert cv["oof_log_rmse"] < 1e-3
    assert cv["oof_median_factor_error"] == pytest.approx(1.0, abs=1e-3)
    assert cv["param_std_across_folds"]["alpha_inel"] < 0.05

def test_refuses_to_fit_or_cv_on_held_out_challenge_records():
    records = _synthetic_dataset(UniversalParams())
    held = CalibrationRecord(
        record_id="challenge_al_si",
        material_group="Al/Si",
        interfaces=records[0].interfaces,
        interlayers=(),
        temperatures_k=records[0].temperatures_k,
        measured_g_w_m2_k=records[0].measured_g_w_m2_k,
        held_out=True,
    )
    with pytest.raises(ValueError, match="held_out"):
        fit_universal_params([records[1], held])
    with pytest.raises(ValueError, match="held_out"):
        lomo_cross_validate([records[1], held])
