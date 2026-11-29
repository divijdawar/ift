import csv
import json

import numpy as np
import pytest

from benchmarks import li2022

def test_load_specimens_and_control_filtering(capsys):
    specimens = li2022.load_specimens()
    assert set(specimens) == {"al_si_sharp", "al_gan_sharp", "al_si_diffuse"}
    assert all(300.0 in row["temperatures_k"] and "g_mw_m2_k" not in row for row in specimens.values())
    filtered = li2022.load_specimens(include_control=False)
    assert set(filtered) == set(specimens) - {"al_si_diffuse"}
    li2022.main(["--inputs", "--challenge-only"])
    assert json.loads(capsys.readouterr().out) == filtered

def test_evaluate_oracle_and_series_electron_phonon():
    curves = li2022.load_curves()
    def oracle(specimen, temperatures):
        curve = curves[specimen]
        values = dict(zip(curve["temperature_k"], curve["g_mw_m2_k"], strict=True))
        values[300.0] = li2022.ROOM_TEMPERATURE_G[specimen]
        return [values[t] * 1e6 for t in temperatures]

    for row in li2022.evaluate(oracle).values():
        for field in ("room_g_error_mw_m2_k", "room_g_rel_error", "curve_mae_mw_m2_k", "curve_mape", "slope_error_mw_m2_k2"):
            assert row[field] == pytest.approx(0)
        assert row["within_error_bar_count"] == row["n_measurements"]

    pp = lambda _, t: np.where(t == t[0], 0, 400e6)
    ep = lambda _, t: np.full(t.shape, 800e6)
    series = li2022.evaluate(pp, electron_phonon=ep)
    total = li2022.evaluate(lambda _, t: np.where(t == t[0], 0, 1 / (1 / 400e6 + 1 / 800e6)))
    for specimen, row in series.items():
        assert row["predicted_room_g_mw_m2_k"] == pytest.approx(800 / 3)
        assert row["curve_mae_mw_m2_k"] == pytest.approx(total[specimen]["curve_mae_mw_m2_k"])

def test_cli_template_and_csv_scoring_roundtrip(tmp_path, capsys):
    li2022.main(["--template", "--challenge-only"])
    rows = list(csv.reader(capsys.readouterr().out.splitlines()))
    path = tmp_path / "predictions.csv"
    for columns, values, expected in [
        (["g_w_m2_k"], [250e6], 250),
        (["g_pp_w_m2_k", "g_ep_w_m2_k"], [200e6, 200e6], 100),
    ]:
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(rows[0][:2] + columns)
            writer.writerows([specimen, float(temperature) + 1e-12, *values] for specimen, temperature, _ in rows[1:])
        li2022.main([str(path), "--challenge-only"])
        report = json.loads(capsys.readouterr().out)
        assert set(report) == {"al_si_sharp", "al_gan_sharp"}
        assert all(row["predicted_room_g_mw_m2_k"] == expected for row in report.values())
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(SystemExit) as error:
        li2022.main([str(path), "--challenge-only"])
    assert error.value.code == 1
    assert "Missing 1 prediction" in capsys.readouterr().err

@pytest.mark.parametrize("invalid", [-1, np.nan, True, np.bool_(False), "invalid", "wrong-length", "zero-ep"])
def test_rejects_invalid_predictions(invalid):
    def predict(_, t):
        return [1e8] if invalid == "wrong-length" else [1e8] * (len(t) - 1) + [invalid if invalid != "zero-ep" else 1e8]

    ep = (lambda _, t: np.zeros(t.shape)) if invalid == "zero-ep" else None
    with pytest.raises(ValueError, match="nonnegative|strictly positive"):
        li2022.evaluate(predict, electron_phonon=ep)
