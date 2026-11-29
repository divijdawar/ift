import json

import pytest

from benchmarks import chang_2019

def test_cli_scores_independent_predictions_in_the_challenge_order(tmp_path, capsys):
    chang_2019.main(["inputs"])
    specimens = json.loads(capsys.readouterr().out)
    assert specimens["cu_diamond"]["stack"] == ["Cu", "diamond"]
    assert specimens["cu_tic_10nm_diamond"]["stack"] == ["Cu", "TiC", "diamond"]
    assert specimens["cu_tic_10nm_diamond"]["interlayer_thickness_nm"] == 10
    assert "measurements" not in specimens
    assert "g_w_m2_k" not in specimens["cu_diamond"]

    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps({"cu_tic_10nm_diamond": 120e6, "cu_diamond": 80e6}))
    chang_2019.main(["score", str(predictions)])
    result = json.loads(capsys.readouterr().out)
    assert result["predicted_ratio"] == pytest.approx(1.5)
    assert result["target_ratio"] == 1.48
    assert result["ratio_error"] == pytest.approx(0.02)
    assert result["absolute_ratio_error"] == pytest.approx(0.02)
    assert result["predicted_enhancement_percent"] == pytest.approx(50)
    assert result["specimens"]["cu_diamond"]["reference_g_mw_m2_k"] == 63
    assert result["specimens"]["cu_diamond"]["within_error_bar"] is None
    coated = result["specimens"]["cu_tic_10nm_diamond"]
    assert coated["reference_g_mw_m2_k"] == 93
    assert coated["g_error_mw_m2_k"] == 27
    assert coated["g_rel_error"] == pytest.approx(27 / 93)
    assert coated["within_error_bar"] is False
    assert coated["reference_error_bar_mw_m2_k"] == [88, 103]

@pytest.mark.parametrize("invalid_value", [0, -1, float("inf"), float("nan"), True, "80e6"])
def test_evaluate_rejects_invalid_conductance(invalid_value):
    with pytest.raises(ValueError, match="finite and positive"):
        chang_2019.evaluate({"cu_diamond": invalid_value, "cu_tic_10nm_diamond": 120e6})

def test_evaluate_requires_the_reference_prediction():
    with pytest.raises(ValueError, match="each specimen"):
        chang_2019.evaluate({"cu_tic_10nm_diamond": 120e6})

def test_invalid_json_exits_with_code_one(tmp_path):
    predictions = tmp_path / "invalid.json"
    predictions.write_text("{invalid")
    with pytest.raises(SystemExit) as error:
        chang_2019.main(["score", str(predictions)])
    assert error.value.code == 1
