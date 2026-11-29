import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import amm
from benchmarks.amm import MODES, IsotropicSolid, acoustic_amm, fetch_isotropic_solids, main, scattering

SOLID_A = IsotropicSolid(2700.0, 6400.0, 3100.0)
SOLID_B = IsotropicSolid(6050.0, 8100.0, 4300.0)
OMEGA_CUT = 2 * np.pi * 5e12
BOLTZMANN = 1.380649e-23

@pytest.mark.parametrize("mode", MODES)
def test_identical_solids_transmit_without_conversion(mode):
    expected = np.eye(3)[MODES.index(mode)]
    for p in (0.0, 0.9 / SOLID_A.longitudinal_m_s):
        reflected, transmitted = scattering(SOLID_A, SOLID_A, mode, p)
        np.testing.assert_allclose(reflected, 0.0, atol=1e-12)
        np.testing.assert_allclose(transmitted, expected, atol=1e-12)

def _normal_incidence_transmission(speed_a, speed_b):
    impedance_a = SOLID_A.density_kg_m3 * speed_a
    impedance_b = SOLID_B.density_kg_m3 * speed_b
    return 4 * impedance_a * impedance_b / (impedance_a + impedance_b)**2

NORMAL_P = _normal_incidence_transmission(SOLID_A.longitudinal_m_s, SOLID_B.longitudinal_m_s)
NORMAL_S = _normal_incidence_transmission(SOLID_A.transverse_m_s, SOLID_B.transverse_m_s)

@pytest.mark.parametrize(
    "solid_b,mode,p,expected_transmission",
    [
        pytest.param(SOLID_B, "P", 0.0, (NORMAL_P, 0.0, 0.0), id="normal-p"),
        pytest.param(SOLID_B, "SV", 0.0, (0.0, NORMAL_S, 0.0), id="normal-sv"),
        pytest.param(SOLID_B, "SH", 0.0, (0.0, 0.0, NORMAL_S), id="normal-sh"),
        pytest.param(
            SOLID_B, "P", 0.9 / SOLID_A.longitudinal_m_s, (0.0, None, 0.0), id="oblique-p-to-sv"
        ),
        pytest.param(
            SOLID_B, "SV", 0.95 / SOLID_A.transverse_m_s, (0.0, 0.0, 0.0), id="total-internal-reflection"
        ),
        pytest.param(
            SOLID_A, "SV", 1 / SOLID_A.longitudinal_m_s, (0.0, 1.0, 0.0), id="shared-critical-angle"
        ),
    ],
)
def test_scattering_core_and_edge_cases(solid_b, mode, p, expected_transmission):
    reflected, transmitted = scattering(SOLID_A, solid_b, mode, p)

    np.testing.assert_allclose(reflected.sum() + transmitted.sum(), 1.0, rtol=1e-12)
    assert np.all(reflected >= 0)
    for fraction, expected in zip(transmitted, expected_transmission, strict=True):
        # Mode conversion must transmit energy without prescribing an exact fraction.
        if expected is None:
            assert fraction > 0.0
        else:
            assert fraction == pytest.approx(expected, rel=1e-12, abs=1e-12)

def test_acoustic_amm_end_to_end():
    temperatures = [1, 2, 300]
    forward = acoustic_amm(SOLID_A, SOLID_B, temperatures, OMEGA_CUT)
    reverse = acoustic_amm(SOLID_B, SOLID_A, temperatures, OMEGA_CUT)
    g = forward["g_w_m2_k"]

    assert forward["omega_cut_rad_s"] == OMEGA_CUT
    assert forward["cutoff_source"] == "caller-supplied cutoff"
    assert np.all(np.isfinite(g) & (g > 0))
    np.testing.assert_allclose(g * forward["r_k_m2_k_w"], 1.0, rtol=1e-12)
    np.testing.assert_allclose(g[1] / g[0], 8.0, rtol=1e-10)
    np.testing.assert_allclose(g, reverse["g_w_m2_k"], rtol=1e-6, atol=0)

@pytest.mark.parametrize(
    "a,b",
    [
        pytest.param(SOLID_A, SOLID_B, id="original-pair"),
        pytest.param(
            IsotropicSolid(3515.0, 18000.0, 12300.0),
            IsotropicSolid(1180.0, 2730.0, 1390.0),
            id="large-speed-contrast",
        ),
    ],
)
def test_low_order_angle_quadrature_converges_in_both_directions(a, b):
    reference = acoustic_amm(a, b, 300, OMEGA_CUT, angle_order=96)["g_w_m2_k"]
    for source, destination in ((a, b), (b, a)):
        conductance = acoustic_amm(source, destination, 300, OMEGA_CUT, angle_order=np.int64(32))["g_w_m2_k"]
        np.testing.assert_allclose(conductance, reference, rtol=2e-8, atol=0)

def test_one_angle_node_preserves_unit_transmission_for_identical_solids():
    result = acoustic_amm(SOLID_A, SOLID_A, 300, OMEGA_CUT, angle_order=1)
    np.testing.assert_allclose(result["angle_averaged_transmission"], 1.0, rtol=1e-12, atol=0)

@pytest.mark.parametrize("order_name", ("angle_order", "frequency_order"))
@pytest.mark.parametrize("order", (True, np.bool_(True)))
def test_acoustic_amm_rejects_boolean_quadrature_orders(order_name, order):
    with pytest.raises(ValueError, match=rf"^{order_name} must be a positive integer\.$"):
        acoustic_amm(SOLID_A, SOLID_B, 300, OMEGA_CUT, **{order_name: order})

def test_nearly_equal_transverse_speeds_match_the_equal_speed_limit():
    equal = IsotropicSolid(SOLID_B.density_kg_m3, SOLID_B.longitudinal_m_s, SOLID_A.transverse_m_s)
    near = IsotropicSolid(equal.density_kg_m3, equal.longitudinal_m_s, np.nextafter(equal.transverse_m_s, np.inf))
    reference = acoustic_amm(SOLID_A, equal, [30, 300], OMEGA_CUT)["g_w_m2_k"]
    actual = acoustic_amm(SOLID_A, near, [30, 300], OMEGA_CUT)["g_w_m2_k"]

    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="non-grazing"):
        scattering(SOLID_A, near, "SV", 1 / SOLID_A.transverse_m_s)

def test_absolute_temperature_limits_for_identical_solids():
    g = acoustic_amm(SOLID_A, SOLID_A, [1, 1e7], OMEGA_CUT)["g_w_m2_k"]
    inverse_speeds_squared = SOLID_A.longitudinal_m_s**-2 + 2 * SOLID_A.transverse_m_s**-2
    classical_limit = BOLTZMANN * OMEGA_CUT**3 * inverse_speeds_squared / (24 * np.pi**2)

    hbar = 6.62607015e-34 / (2 * np.pi)
    # The acoustic low-temperature integral is 4*pi**4/15 at infinite cutoff.
    low_temperature_limit = np.pi**2 * BOLTZMANN**4 * inverse_speeds_squared / (30 * hbar**3)

    np.testing.assert_allclose(g, [low_temperature_limit, classical_limit], rtol=1e-9, atol=0)

@pytest.fixture
def mp_client():
    pytest.importorskip("emmet.core.mpid")
    records = [
        {
            "material_id": "mp-a",
            "density": 2.7,
            "bulk_modulus": {"vrh": 76.0},
            "shear_modulus": {"vrh": 26.0},
            "structure": SimpleNamespace(get_primitive_structure=lambda: SimpleNamespace(volume=16.0)),
        },
        {
            "material_id": "mp-b",
            "density": 3.1,
            "bulk_modulus": {"vrh": 100.0},
            "shear_modulus": {"vrh": 45.0},
            "structure": SimpleNamespace(get_primitive_structure=lambda: SimpleNamespace(volume=35.0)),
        },
    ]
    return SimpleNamespace(materials=SimpleNamespace(summary=SimpleNamespace(search=Mock(return_value=records))))

def test_materials_project_input_units(mp_client):
    solid, primitive_volume = fetch_isotropic_solids(mp_client, ["mp-a"])["mp-a"]

    assert solid.density_kg_m3 == 2700.0
    np.testing.assert_allclose(solid.longitudinal_m_s, np.sqrt((76e9 + 4 * 26e9 / 3) / 2700))
    np.testing.assert_allclose(solid.transverse_m_s, np.sqrt(26e9 / 2700))
    np.testing.assert_allclose(primitive_volume, 16e-30, atol=0)

def test_materials_project_matches_numeric_requests_to_encoded_ids(mp_client):
    records = mp_client.materials.summary.search.return_value
    records[0]["material_id"] = "mp-aaaaaaft"
    records[1]["material_id"] = "mp-aaaaabey"
    records.reverse()

    materials = fetch_isotropic_solids(mp_client, ["mp-149", "mp-804"])

    assert list(materials) == ["mp-149", "mp-804"]
    assert materials["mp-149"][0].density_kg_m3 == 2700.0
    assert materials["mp-804"][0].density_kg_m3 == 3100.0

def test_reports_missing_elastic_properties(mp_client):
    mp_client.materials.summary.search.return_value[0]["shear_modulus"] = None

    with pytest.raises(ValueError, match="mp-a.*VRH moduli"):
        fetch_isotropic_solids(mp_client, ["mp-a"])

def test_cli_prints_default_and_explicit_cutoffs(mp_client, monkeypatch, capsys):
    client_module = ModuleType("mp_api.client")
    context = Mock()
    context.__enter__ = Mock(return_value=mp_client)
    context.__exit__ = Mock(return_value=False)
    client_module.MPRester = Mock(return_value=context)
    exceptions_module = ModuleType("mp_api.client.core.exceptions")
    exceptions_module.MPRestError = type("MPRestError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "mp_api.client", client_module)
    monkeypatch.setitem(sys.modules, "mp_api.client.core.exceptions", exceptions_module)
    monkeypatch.setenv("MP_API_KEY", "offline-test")

    def conductance_fixture(solid_a, solid_b, temperatures_k, omega_cut_rad_s):
        temperatures = np.asarray(temperatures_k, dtype=float)
        return {
            "temperatures_k": temperatures,
            "g_w_m2_k": np.full_like(temperatures, 100e6),
            "r_k_m2_k_w": np.full_like(temperatures, 1e-8),
            "omega_cut_rad_s": omega_cut_rad_s,
        }

    solver = Mock(side_effect=conductance_fixture)
    monkeypatch.setattr(amm, "acoustic_amm", solver)
    solids = fetch_isotropic_solids(mp_client, ["mp-a", "mp-b"])
    cutoff = min(solid.transverse_m_s * (6 * np.pi**2 / volume)**(1 / 3) for solid, volume in solids.values())

    default_result = main(["mp-a", "mp-b"])
    default_output = capsys.readouterr().out
    solid_a, solid_b, temperatures, omega_cut = solver.call_args.args
    assert (solid_a, solid_b) == (solids["mp-a"][0], solids["mp-b"][0])
    assert temperatures == [30, 300, 700]
    assert omega_cut == pytest.approx(cutoff)
    assert default_result["omega_cut_rad_s"] == pytest.approx(cutoff)
    assert default_result["cutoff_source"] == "lowest acoustic Debye cutoff"
    assert f"Shared cutoff {cutoff / (2 * np.pi * 1e12):.4g} THz (lowest acoustic Debye cutoff)" in default_output

    result = main(["mp-a", "mp-b", "--temperatures", "80", "300", "--cutoff-thz", "5"])
    output = capsys.readouterr().out
    solver.assert_called_with(solid_a, solid_b, [80.0, 300.0], OMEGA_CUT)
    assert result["cutoff_source"] == "user-specified cutoff"
    assert "Shared cutoff 5 THz (user-specified cutoff)" in output
    assert "G (MW/m²/K)" in output and "R_K (m² K/W)" in output
