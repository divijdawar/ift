import json

import numpy as np
import pytest

from benchmarks import sandell2020

FITS = {"aps": (59e6, 0.198), "atps": (115e6, 0.211), "anps": (139e6, 0.212)}

def series_predictions():
    return {stack: {"g_boundary_w_m2_k": g, "kappa_pmma_w_m_k": k} for stack, (g, k) in FITS.items()}

def test_cli_inputs_and_table2_series_roundtrip(tmp_path, capsys):
    sandell2020.main(["inputs"])
    inputs = json.loads(capsys.readouterr().out)
    assert [len(row["pmma_thickness_nm"]) for row in inputs.values()] == [7, 6, 7]
    assert all(not key.startswith(("table_2", "fig4", "fig5")) for row in inputs.values() for key in row)
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(series_predictions()))
    sandell2020.main(["score", str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report["comparisons"]["preserves_boundary_ordering"]
    assert report["comparisons"]["atps_to_aps_predicted_ratio"] == pytest.approx(115 / 59)
    assert report["comparisons"]["anps_to_aps_predicted_ratio"] == pytest.approx(139 / 59)
    assert [row["fig4_n_points"] for row in report["stacks"].values()] == [7, 6, 7]
    for row in report["stacks"].values():
        assert row["g_boundary_error_mw_m2_k"] == row["g_boundary_rel_error"] == row["kappa_pmma_error_w_m_k"] == 0
        assert row["g_boundary_within_experimental_error"] and row["fig5_n_points"] == 6

def test_direct_g_eff_mode_computes_fig5_kappa():
    curves = sandell2020.load_curves()
    assert np.isnan(curves["aps"]["fig4_g_eff_upper_mw_m2_k"][0])
    assert curves["atps"]["fig5_kappa_eff_upper_w_m_k"][0] > curves["atps"]["fig5_kappa_eff_w_m_k"][0]
    predictions = {stack: {"g_boundary_w_m2_k": FITS[stack][0], "g_eff_w_m2_k": curve["fig4_g_eff_mw_m2_k"] * 1e6}
                   for stack, curve in curves.items()}
    for row in sandell2020.evaluate(predictions)["stacks"].values():
        assert row["fig4_g_eff_mae_mw_m2_k"] == row["fig4_g_eff_mape"] == pytest.approx(0)
        assert row["fig5_kappa_eff_mae_w_m_k"] < 0.001
        assert "predicted_kappa_pmma_w_m_k" not in row

def test_series_extreme_boundary_limits(monkeypatch):
    curves = sandell2020.load_curves()
    predictions = series_predictions()
    for row in predictions.values():
        row["g_boundary_w_m2_k"] = 0
    report = sandell2020.evaluate(predictions)
    assert report["comparisons"]["atps_to_aps_predicted_ratio"] is None
    assert report["stacks"]["aps"]["fig4_g_eff_mae_mw_m2_k"] == pytest.approx(np.mean(curves["aps"]["fig4_g_eff_mw_m2_k"]))
    for row in predictions.values():
        row["g_boundary_w_m2_k"] = 1e308
        row["kappa_pmma_w_m_k"] = 0.2
    report = sandell2020.evaluate(predictions)
    for stack, curve in curves.items():
        assert report["stacks"][stack]["fig5_kappa_eff_mae_w_m_k"] == pytest.approx(
            np.nanmean(np.abs(0.2 - curve["fig5_kappa_eff_w_m_k"]))
        )
        # These synthetic reference values exercise the overflow in the old formulation.
        curve["fig4_g_eff_mw_m2_k"] = 1e-100 / (curve["pmma_thickness_nm"] * 1e-9) / 1e6
        predictions[stack]["kappa_pmma_w_m_k"] = 1e-100
    monkeypatch.setattr(sandell2020, "load_curves", lambda: curves)
    assert sandell2020.evaluate(predictions)["stacks"]["aps"]["fig4_g_eff_mape"] == pytest.approx(0)

@pytest.mark.parametrize("aps", [
    None, {"g_boundary_w_m2_k": 1, "kappa_pmma_w_m_k": 1, "g_eff_w_m2_k": [1] * 7},
    {"g_boundary_w_m2_k": -1, "kappa_pmma_w_m_k": 1}, {"g_boundary_w_m2_k": 1, "kappa_pmma_w_m_k": 0},
    {"g_boundary_w_m2_k": True, "kappa_pmma_w_m_k": 1}, {"g_boundary_w_m2_k": 1, "g_eff_w_m2_k": [1] * 6 + [True]},
    {"g_boundary_w_m2_k": 1, "g_eff_w_m2_k": [1] * 6},
])
def test_evaluate_rejects_invalid_predictions(aps):
    predictions = series_predictions()
    predictions["aps"] = aps
    if aps is None:
        del predictions["aps"]
    with pytest.raises(ValueError):
        sandell2020.evaluate(predictions)
