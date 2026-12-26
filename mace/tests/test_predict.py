"""End-to-end tests for predict.py entrypoint, CLI, loud error handling, context CIFs, and Step 0 smoke test."""

import json
import math
import sys
import types

import numpy as np
import pytest

import predict as predict_mod
import smoke_test as smoke_mod
from model.forces import HarmonicSpringEngine, MaceForceEngine
from model.structure import AtomStructure, write_extxyz

def _fcc_crystal(symbol: str, a: float, nz: int) -> AtomStructure:
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]) * a
    positions = np.vstack([basis + np.array([0.0, 0.0, iz * a]) for iz in range(nz)])
    return AtomStructure(np.diag([a, a, nz * a]), positions, (symbol,) * len(positions))

def _fcc_bilayer(sym_a: str, sym_b: str, a: float, nz_each: int) -> AtomStructure:
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]) * a
    positions, symbols = [], []
    for iz in range(2 * nz_each):
        sym = sym_a if iz < nz_each else sym_b
        for b in basis:
            positions.append(b + np.array([0.0, 0.0, iz * a]))
            symbols.append(sym)
    return AtomStructure(np.diag([a, a, 2 * nz_each * a]), np.asarray(positions), tuple(symbols))

def test_predict_returns_plain_list_in_mw_m2_k_and_uses_context_bulk_cifs(tmp_path):
    # Regression for Bug 1 (plain list in MW/m^2K) and Bug 4 (context['left_cif'] / ['right_cif']).
    a = 4.0
    r_nn = a / math.sqrt(2.0)
    engine = HarmonicSpringEngine(
        {("Al", "Al"): (2.0, r_nn, 3.2), ("Cu", "Cu"): (2.5, r_nn, 3.2), ("Al", "Cu"): (1.2, r_nn, 3.2)},
        engine_name="e2e-spring",
    )

    cryst_path = write_extxyz(_fcc_crystal("Al", a, 3), tmp_path / "al_bulk.extxyz")
    g_list = predict_mod.predict(cryst_path, [80.0, 300.0], context={"engine": engine, "mesh_numbers": (6, 6, 6)})
    assert isinstance(g_list, list)
    assert len(g_list) == 2
    assert all(isinstance(val, float) and math.isfinite(val) and val > 0.0 for val in g_list)

    cryst_det = predict_mod.predict_detailed(cryst_path, [80.0, 300.0], context={"engine": engine, "mesh_numbers": (6, 6, 6)})
    assert cryst_det["used_fallback"] is False
    assert cryst_det["diagnostics"]["is_perfect_crystal"] is True
    np.testing.assert_allclose(g_list, cryst_det["g_mw_m2_k"], rtol=1e-12)

    # Disordered/jittered bilayer where clean left_cif and right_cif supply exact 1-atom primitive cells.
    rng = np.random.default_rng(5)
    bi = _fcc_bilayer("Al", "Cu", a, 3)
    noisy_bi = AtomStructure(bi.lattice_angstrom, bi.positions_angstrom + rng.uniform(-0.3, 0.3, size=bi.positions_angstrom.shape), bi.symbols)
    bilayer_path = write_extxyz(noisy_bi, tmp_path / "al_cu_noisy.extxyz")
    left_cif = write_extxyz(_fcc_crystal("Al", a, 1), tmp_path / "left_al.extxyz")
    right_cif = write_extxyz(_fcc_crystal("Cu", a, 1), tmp_path / "right_cu.extxyz")

    bi_det = predict_mod.predict_detailed(
        bilayer_path,
        [80.0, 300.0, 700.0],
        context={
            "engine": engine,
            "left_cif": left_cif,
            "right_cif": right_cif,
            "mesh_numbers": (6, 6, 6),
            "cache_dir": tmp_path / "feat_cache",
        },
    )
    assert bi_det["used_fallback"] is False
    assert all(layer["is_crystalline"] is True for layer in bi_det["diagnostics"]["layers"])
    assert np.all(np.diff(bi_det["g_mw_m2_k"]) > 0.0)

def test_predict_surfaces_engine_failures_by_default_and_warns_on_opt_in_fallback(tmp_path, capsys, monkeypatch):
    # Regression for Bug 2: MACE/engine errors must NOT be silently swallowed by default.
    bilayer_path = write_extxyz(_fcc_bilayer("Al", "Si", 4.0, 3), tmp_path / "al_si.extxyz")

    class _FailingEngine:
        name = "failing"
        def evaluate(self, _structure):
            raise ImportError("mace-torch not installed")

    with pytest.raises(ImportError, match="mace-torch"):
        predict_mod.predict(bilayer_path, [300.0], context={"engine": _FailingEngine()})

    with pytest.warns(RuntimeWarning, match="mace-torch"):
        out = predict_mod.predict_detailed(
            bilayer_path,
            [80.0, 300.0],
            context={"engine": _FailingEngine(), "allow_fallback": True},
        )
    assert out["used_fallback"] is True
    assert "mace-torch" in out["fallback_reason"]
    assert np.all(np.isfinite(out["g_w_m2_k"]) & (out["g_w_m2_k"] > 0.0))

    # CLI fails loudly by default when the force engine fails, and succeeds only with --allow-fallback.
    # Mock _resolve_engine so the test stays deterministic even when mace-torch is installed.
    monkeypatch.setattr(predict_mod, "_resolve_engine", lambda _ctx: _FailingEngine())
    with pytest.raises(SystemExit) as exc:
        predict_mod.main([str(bilayer_path), "--temperatures", "300", "--json"])
    assert exc.value.code == 1
    captured_fail = capsys.readouterr()
    assert "mace-torch" in captured_fail.err

    with pytest.warns(RuntimeWarning, match="mace-torch"):
        predict_mod.main([str(bilayer_path), "--temperatures", "300", "--allow-fallback", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["used_fallback"] is True
    assert payload["temperatures_k"] == [300.0]
    assert payload["g_mw_m2_k"][0] > 0.0

def test_mace_engine_redirects_startup_banners_from_stdout_to_stderr(capsys, monkeypatch):
    # Regression: mace_mp() prints cuequivariance/model banners to stdout, which must not break --json CLI output.
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    fake_mace = types.ModuleType("mace")
    fake_calc_mod = types.ModuleType("mace.calculators")

    def _noisy_mace_mp(**kwargs):
        print("cuequivariance or cuequivariance_torch is not available.")
        print(f"Using medium MPA-0 model: {kwargs['model']}")
        return object()

    fake_calc_mod.mace_mp = _noisy_mace_mp
    fake_mace.calculators = fake_calc_mod
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "mace", fake_mace)
    monkeypatch.setitem(sys.modules, "mace.calculators", fake_calc_mod)

    engine = MaceForceEngine(model="medium-mpa-0", dispersion=True)
    calc = engine._ensure_calculator()
    assert calc is not None
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cuequivariance" in captured.err
    assert "medium-mpa-0" in captured.err

def test_smoke_test_cli_runs_offline_with_spring_engine(tmp_path, capsys):
    bilayer_path = write_extxyz(_fcc_bilayer("Al", "Cu", 4.0, 3), tmp_path / "al_cu.extxyz")
    smoke_mod.main([str(bilayer_path), "--engine", "spring", "--mesh", "4", "4", "4", "--crop-radii", "8", "full"])
    report = json.loads(capsys.readouterr().out)
    assert report["engine"] == "step0-spring-demo"
    assert set(report["bulk_phonons"]) == {"Al", "Cu", "Si", "C_diamond", "TiC"}
    entry = report["interfaces"][str(bilayer_path)]
    assert entry["g_300k_mw_m2_k"] > 0.0
    assert len(entry["crop_convergence"]) == 2
