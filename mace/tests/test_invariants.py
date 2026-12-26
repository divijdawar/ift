"""Physics invariant and analytic-limit tests for the transport model."""

import math

import numpy as np
import pytest

from benchmarks.amm import IsotropicSolid, acoustic_amm
from benchmarks.dmm import elastic_dmm
from model.params import UniversalParams
from model.transport import (
    BulkThermalData,
    InterfaceData,
    InterlayerData,
    bulk_metal_g_ep,
    debye_bulk_data,
    mode_heat_capacity,
    polarization_flux_weights,
    single_interface_conductance,
    stack_conductance,
)

def _sample_bulks() -> dict[str, BulkThermalData]:
    return {
        "Al": debye_bulk_data("Al", IsotropicSolid(2700.0, 6420.0, 3040.0), 6.02e28, is_metal=True, is_crystalline=True, composition={"Al": 1.0}),
        "Si": debye_bulk_data("Si", IsotropicSolid(2329.0, 8433.0, 5843.0), 5.00e28, is_metal=False, is_crystalline=True, composition={"Si": 1.0}),
        "Cu": debye_bulk_data("Cu", IsotropicSolid(8960.0, 4760.0, 2325.0), 8.49e28, is_metal=True, is_crystalline=True, composition={"Cu": 1.0}),
        "TiC": debye_bulk_data("TiC", IsotropicSolid(4930.0, 9900.0, 6200.0), 9.86e28, is_metal=True, is_crystalline=True, composition={"Ti": 0.5, "C": 0.5}),
        "C": debye_bulk_data("C", IsotropicSolid(3515.0, 18000.0, 12300.0), 1.76e29, is_metal=False, is_crystalline=True, composition={"C": 1.0}),
        "Au": debye_bulk_data("Au", IsotropicSolid(19300.0, 3240.0, 1200.0), 5.90e28, is_metal=True, is_crystalline=True, composition={"Au": 1.0}),
        "PMMA": debye_bulk_data("PMMA", IsotropicSolid(1180.0, 2730.0, 1390.0), 1.06e29, is_metal=False, is_crystalline=False, composition={"C": 5 / 15, "H": 8 / 15, "O": 2 / 15}),
    }

def test_universal_params_validation_and_roundtrip(tmp_path):
    params = UniversalParams(c_eta=1.25, c_k=0.9, alpha_inel=0.3)
    path = params.save(tmp_path / "params.json")
    assert UniversalParams.load(path) == params
    for bad in (
        {"c_eta": -0.1},
        {"c_eta": True},
        {"c_k": 0.0},
        {"c_k": float("inf")},
        {"alpha_inel": float("nan")},
        {"unknown": 1.0},
    ):
        with pytest.raises(ValueError):
            UniversalParams.from_dict(bad)

@pytest.mark.parametrize("pair", [("Al", "Si"), ("Cu", "C"), ("Au", "PMMA"), ("Cu", "TiC")])
def test_exact_reciprocity_under_side_swap(pair):
    bulks = _sample_bulks()
    a, b = bulks[pair[0]], bulks[pair[1]]
    params = UniversalParams(c_eta=1.3, c_k=0.85, alpha_inel=0.4)
    temps = np.array([30.0, 80.0, 300.0, 700.0])

    itf_ab = InterfaceData(a, b, k_normal_n_m3=1.8e20, k_shear_n_m3=4.5e19, roughness_m=0.8e-10, mismatch_length_m=0.6e-10)
    itf_ba = InterfaceData(b, a, k_normal_n_m3=1.8e20, k_shear_n_m3=4.5e19, roughness_m=0.8e-10, mismatch_length_m=0.6e-10)
    res_ab = single_interface_conductance(itf_ab, temps, params)
    res_ba = single_interface_conductance(itf_ba, temps, params)

    for key in ("g_w_m2_k", "g_elastic_w_m2_k", "g_inelastic_w_m2_k", "g_phonon_w_m2_k", "g_ceil_w_m2_k"):
        np.testing.assert_allclose(res_ab[key], res_ba[key], rtol=1e-12, atol=0.0)
    assert res_ab["tau_amm"] == pytest.approx(res_ba["tau_amm"], rel=1e-12)
    assert res_ab["w_l"] == pytest.approx(res_ba["w_l"], rel=1e-15)

def test_perfect_crystal_smoothly_recovers_ballistic_limit_without_special_branch():
    bulks = _sample_bulks()
    al = bulks["Al"]
    params = UniversalParams(c_eta=2.5, c_k=0.5, alpha_inel=1.5)
    temps = np.array([30.0, 300.0, 700.0])
    # Finite bulk stiffness (NOT infinity) equals interface stiffness -> excess compliance vanishes smoothly.
    itf = InterfaceData(
        left=al,
        right=al,
        k_normal_n_m3=al.bulk_stiffness_normal_n_m3,
        k_shear_n_m3=al.bulk_stiffness_shear_n_m3,
        roughness_m=0.0,
        mismatch_length_m=0.0,
    )
    res = single_interface_conductance(itf, temps, params)
    # Exact ballistic conductance matches acoustic_amm(al, al) (both integrate omega^2 * C_mode over [0, omega_D]).
    expected_ballistic = acoustic_amm(al.solid, al.solid, temps, al.omega_max_rad_s)["g_w_m2_k"]

    assert math.isinf(res["k_excess_normal_n_m3"])
    assert math.isinf(res["k_excess_shear_n_m3"])
    assert res["tau_amm"] == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(res["g_inelastic_w_m2_k"], 0.0, atol=1e-9)
    np.testing.assert_allclose(res["g_inelastic_w_m2_k"] / res["g_elastic_w_m2_k"], 0.0, atol=1e-12)
    assert np.all(np.isinf(res["g_ep_w_m2_k"]))
    np.testing.assert_allclose(res["g_w_m2_k"], expected_ballistic, rtol=5e-4, atol=0.0)

def test_vacuum_gap_conducts_zero_heat():
    bulks = _sample_bulks()
    params = UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=2.0)
    temps = np.array([80.0, 300.0, 700.0])
    itf = InterfaceData(bulks["Au"], bulks["PMMA"], k_normal_n_m3=0.0, k_shear_n_m3=0.0, mismatch_length_m=1e-10)
    res = single_interface_conductance(itf, temps, params)

    np.testing.assert_array_equal(res["g_elastic_w_m2_k"], 0.0)
    np.testing.assert_array_equal(res["g_inelastic_w_m2_k"], 0.0)
    np.testing.assert_array_equal(res["g_w_m2_k"], 0.0)
    assert np.all(np.isinf(res["r_k_m2_k_w"]))

def test_strict_monotonicity_in_normal_and_shear_bond_stiffness():
    bulks = _sample_bulks()
    params = UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=0.8)
    temps = np.array([80.0, 300.0, 700.0])
    k_values = [1e18, 5e18, 2e19, 8e19, 3e20]

    g_by_k = [
        single_interface_conductance(
            InterfaceData(bulks["Cu"], bulks["C"], k_normal_n_m3=k, k_shear_n_m3=0.4 * k, mismatch_length_m=0.8e-10),
            temps,
            params,
        )["g_w_m2_k"]
        for k in k_values
    ]
    for weaker, stronger in zip(g_by_k[:-1], g_by_k[1:], strict=True):
        assert np.all(stronger > weaker)

def test_flux_weighted_bonding_emphasizes_transverse_modes():
    bulks = _sample_bulks()
    for a_name, b_name in (("Al", "Si"), ("Cu", "C"), ("Au", "PMMA")):
        w_l, w_t = polarization_flux_weights(bulks[a_name].solid, bulks[b_name].solid)
        assert 0.80 <= w_t <= 0.94
        assert w_l + w_t == pytest.approx(1.0)

    # Weakening shear stiffness alone lowers G more than weakening normal stiffness alone.
    params = UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=0.0)
    soft_shear = single_interface_conductance(
        InterfaceData(bulks["Au"], bulks["PMMA"], k_normal_n_m3=math.inf, k_shear_n_m3=2e18, mismatch_length_m=1e-10),
        [300.0],
        params,
    )["g_phonon_w_m2_k"][0]
    soft_normal = single_interface_conductance(
        InterfaceData(bulks["Au"], bulks["PMMA"], k_normal_n_m3=2e18, k_shear_n_m3=math.inf, mismatch_length_m=1e-10),
        [300.0],
        params,
    )["g_phonon_w_m2_k"][0]
    assert soft_shear < soft_normal

def test_three_phonon_inelastic_cap_ignores_modes_above_twice_soft_cutoff():
    bulks = _sample_bulks()
    cu, diamond = bulks["Cu"], bulks["C"]
    assert diamond.omega_max_rad_s > 2.5 * cu.omega_max_rad_s
    # Perturb diamond flux strictly above 2 * omega_max_Cu: g_ceil must be completely unchanged.
    centers_d = 0.5 * (diamond.omega_edges_rad_s[:-1] + diamond.omega_edges_rad_s[1:])
    phi_mod = diamond.phi_m2_s_rad.copy()
    above = diamond.omega_edges_rad_s[:-1] > 2.0 * cu.omega_max_rad_s
    assert np.any(above)
    phi_mod[above] *= 10.0
    diamond_mod = BulkThermalData(
        name="C_mod",
        solid=diamond.solid,
        omega_edges_rad_s=diamond.omega_edges_rad_s,
        phi_m2_s_rad=phi_mod,
        debye_temperature_k=diamond.debye_temperature_k,
        omega_max_rad_s=diamond.omega_max_rad_s,
        is_metal=False,
        acoustic_cutoff_rad_s=diamond.acoustic_cutoff_rad_s,
    )
    params = UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=0.5)
    base = single_interface_conductance(InterfaceData(cu, diamond, mismatch_length_m=0.8e-10), [300.0, 700.0], params)
    mod = single_interface_conductance(InterfaceData(cu, diamond_mod, mismatch_length_m=0.8e-10), [300.0, 700.0], params)
    np.testing.assert_allclose(base["g_ceil_w_m2_k"], mod["g_ceil_w_m2_k"], rtol=1e-12)
    np.testing.assert_allclose(base["g_w_m2_k"], mod["g_w_m2_k"], rtol=1e-12)
    assert centers_d.size == phi_mod.size

def test_cryogenic_t3_scaling_preserved_with_inelasticity():
    # Acoustic continuum integration on [0, omega_split] preserves exact T^3 scaling even at 1-4 K on default 0.1 THz bins!
    al = debye_bulk_data("Al", IsotropicSolid(2700.0, 6420.0, 3040.0), 6.02e28, is_metal=True, bin_width_thz=0.1)
    si = debye_bulk_data("Si", IsotropicSolid(2329.0, 8433.0, 5843.0), 5.00e28, is_metal=False, bin_width_thz=0.1)
    params = UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=1.0)
    itf = InterfaceData(al, si, k_normal_n_m3=3e20, k_shear_n_m3=1.2e20, mismatch_length_m=0.8e-10)
    res = single_interface_conductance(itf, [1.0, 2.0, 4.0], params)
    g = res["g_phonon_w_m2_k"]
    assert g[1] / g[0] == pytest.approx(8.0, rel=1e-2)
    assert g[2] / g[1] == pytest.approx(8.0, rel=2e-2)

def test_bulk_metal_g_ep_rules_and_unseen_metal_fallback():
    bulks = _sample_bulks()
    # Au bulk G_ep at 300 K is ~245 MW/(m^2 K) (NOT reduced by thin CIF lead thickness).
    g_ep_au = bulk_metal_g_ep(bulks["Au"], np.array([300.0]))[0] / 1e6
    assert 200.0 < g_ep_au < 290.0

    # Metal/metal skips G_ep; non-metal/non-metal skips G_ep; metal/non-metal applies G_ep.
    cu_tic = single_interface_conductance(InterfaceData(bulks["Cu"], bulks["TiC"]), [300.0])
    si_c = single_interface_conductance(InterfaceData(bulks["Si"], bulks["C"]), [300.0])
    al_si = single_interface_conductance(InterfaceData(bulks["Al"], bulks["Si"]), [300.0])
    assert math.isinf(cu_tic["g_ep_w_m2_k"][0])
    assert math.isinf(si_c["g_ep_w_m2_k"][0])
    assert np.isfinite(al_si["g_ep_w_m2_k"][0]) and al_si["g_w_m2_k"][0] < al_si["g_phonon_w_m2_k"][0]

    # Unseen synthetic metal falls back cleanly without crashing and decays at high T.
    exotic = debye_bulk_data("Unobtainium", IsotropicSolid(7000.0, 5000.0, 2600.0), 6e28, is_metal=True, composition={"Ux": 1.0})
    g_ep_exotic = bulk_metal_g_ep(exotic, np.array([300.0, 700.0]))
    assert np.all(np.isfinite(g_ep_exotic) & (g_ep_exotic > 1e7))
    assert g_ep_exotic[1] < g_ep_exotic[0]

def test_analytic_limits_match_existing_amm_and_dmm_benchmarks():
    bulks = _sample_bulks()
    al, si = bulks["Al"], bulks["Si"]

    # 1. Low-T smooth limit matches benchmarks.amm.acoustic_amm.
    omega_cut = min(al.omega_max_rad_s, si.omega_max_rad_s)
    amm_ref = acoustic_amm(al.solid, si.solid, [5.0], omega_cut)["g_w_m2_k"][0]
    smooth = single_interface_conductance(
        InterfaceData(al, si, k_normal_n_m3=math.inf, k_shear_n_m3=math.inf, roughness_m=0.0, mismatch_length_m=0.0),
        [5.0],
        UniversalParams(c_eta=0.0, c_k=1.0, alpha_inel=0.0),
    )["g_phonon_w_m2_k"][0]
    assert smooth == pytest.approx(amm_ref, rel=2e-2)

    # 2. Pure diffuse limit (large c_eta * eta_eff, B=1, alpha_inel=0) matches benchmarks.dmm.elastic_dmm.
    mesh_a = {
        "material_id": "A",
        "qpoints": np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]),
        "q_weights": np.array([0.4, 0.6]),
        "frequencies_thz": np.array([[1.5, 2.5], [1.5, 3.5]]),
        "group_velocities_m_s": np.array([[[4000.0, 0.0, 0.0], [2000.0, 0.0, 0.0]], [[3000.0, 0.0, 0.0], [2500.0, 0.0, 0.0]]]),
        "primitive_volume_m3": 2e-29,
    }
    mesh_b = {
        "material_id": "B",
        "qpoints": np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]),
        "q_weights": np.array([0.5, 0.5]),
        "frequencies_thz": np.array([[1.5, 2.5], [2.5, 4.5]]),
        "group_velocities_m_s": np.array([[[3500.0, 0.0, 0.0], [1800.0, 0.0, 0.0]], [[2200.0, 0.0, 0.0], [3000.0, 0.0, 0.0]]]),
        "primitive_volume_m3": 2.5e-29,
    }
    dmm_ref = elastic_dmm(mesh_a, mesh_b, [1, 0, 0], [1, 0, 0], [80.0, 300.0], 1.0)
    bulk_a = BulkThermalData("A", al.solid, dmm_ref["omega_edges_rad_s"], dmm_ref["phi_a"], 400.0, dmm_ref["omega_edges_rad_s"][-1], is_metal=False)
    bulk_b = BulkThermalData("B", si.solid, dmm_ref["omega_edges_rad_s"], dmm_ref["phi_b"], 500.0, dmm_ref["omega_edges_rad_s"][-1], is_metal=False)
    diffuse = single_interface_conductance(
        InterfaceData(bulk_a, bulk_b, k_normal_n_m3=math.inf, k_shear_n_m3=math.inf, roughness_m=1e-7),
        [80.0, 300.0],
        UniversalParams(c_eta=10.0, c_k=1.0, alpha_inel=0.0),
    )
    np.testing.assert_allclose(diffuse["g_w_m2_k"], dmm_ref["g_w_m2_k"], rtol=1e-12)

def test_stack_conductance_combines_interfaces_and_interlayers_in_series():
    bulks = _sample_bulks()
    params = UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=0.2)
    i1 = InterfaceData(bulks["Cu"], bulks["TiC"], mismatch_length_m=0.5e-10)
    i2 = InterfaceData(bulks["TiC"], bulks["C"], mismatch_length_m=0.5e-10)
    tic_film = InterlayerData(
        BulkThermalData(
            name="TiC",
            solid=bulks["TiC"].solid,
            omega_edges_rad_s=bulks["TiC"].omega_edges_rad_s,
            phi_m2_s_rad=bulks["TiC"].phi_m2_s_rad,
            debye_temperature_k=bulks["TiC"].debye_temperature_k,
            omega_max_rad_s=bulks["TiC"].omega_max_rad_s,
            is_metal=True,
            kappa_w_m_k=20.0,
        ),
        thickness_m=10e-9,
    )
    stack_out = stack_conductance([i1, i2], [tic_film], [300.0], params)
    r1 = single_interface_conductance(i1, [300.0], params)["r_k_m2_k_w"][0]
    r2 = single_interface_conductance(i2, [300.0], params)["r_k_m2_k_w"][0]
    expected_r = r1 + r2 + 10e-9 / 20.0
    assert stack_out["r_k_m2_k_w"][0] == pytest.approx(expected_r, rel=1e-12)
    assert stack_out["g_w_m2_k"][0] == pytest.approx(1.0 / expected_r, rel=1e-12)

def test_crystalline_interlayers_use_slack_not_glass_conductivity():
    # Regression for Fix 1: crystalline Ge/TiC interlayers must NOT use Cahill-Pohl glass kappa_min.
    temps = np.array([80.0, 300.0])
    ge_cryst = debye_bulk_data("Ge", IsotropicSolid(5323.0, 5400.0, 3550.0), 4.42e28, is_metal=False, is_crystalline=True, primitive_atoms=2)
    ge_glass = debye_bulk_data("a-Ge", IsotropicSolid(5323.0, 5400.0, 3550.0), 4.42e28, is_metal=False, is_crystalline=False)
    pmma = _sample_bulks()["PMMA"]

    k_ge_cryst = ge_cryst.evaluate_kappa(temps)
    k_ge_glass = ge_glass.evaluate_kappa(temps)
    assert k_ge_cryst[1] > 15.0 * k_ge_glass[1]
    assert k_ge_cryst[0] > k_ge_cryst[1]  # Crystalline Umklapp kappa rises at lower T.
    assert pmma.evaluate_kappa(np.array([300.0]))[0] < 1.0  # Amorphous PMMA still uses Cahill-Pohl.

    # In a 3 nm crystalline Si/Ge/Si stack, Ge film resistance must be a small (<5%) correction, not ~25-55%.
    si = _sample_bulks()["Si"]
    itf = InterfaceData(si, ge_cryst, mismatch_length_m=0.4e-10)
    g_no_film = stack_conductance([itf, itf], [], [300.0])["g_mw_m2_k"][0]
    g_with_film = stack_conductance([itf, itf], [InterlayerData(ge_cryst, 3e-9)], [300.0])["g_mw_m2_k"][0]
    assert (g_no_film - g_with_film) / g_no_film < 0.05

def test_compound_metal_g_ep_does_not_alias_pure_elemental_metal():
    # Regression for Fix 4: TiC uses compound table and unlisted carbides do not renormalize to pure metal.
    bulks = _sample_bulks()
    ti = debye_bulk_data("Ti", IsotropicSolid(4506.0, 6070.0, 3125.0), 5.66e28, is_metal=True, composition={"Ti": 1.0})
    tic = bulks["TiC"]
    vc = debye_bulk_data("VC", IsotropicSolid(5770.0, 9500.0, 5800.0), 1.05e29, is_metal=True, composition={"V": 0.5, "C": 0.5})
    v_pure = debye_bulk_data("V", IsotropicSolid(6110.0, 6000.0, 2780.0), 7.22e28, is_metal=True, composition={"V": 1.0})

    g_ep_ti = bulk_metal_g_ep(ti, np.array([300.0]))[0]
    g_ep_tic = bulk_metal_g_ep(tic, np.array([300.0]))[0]
    g_ep_v = bulk_metal_g_ep(v_pure, np.array([300.0]))[0]
    g_ep_vc = bulk_metal_g_ep(vc, np.array([300.0]))[0]

    assert g_ep_tic == pytest.approx(math.sqrt(4.5e17 * 12.0), rel=1e-6)
    assert abs(g_ep_tic - g_ep_ti) / g_ep_ti > 0.15
    assert abs(g_ep_vc - g_ep_v) / g_ep_v > 0.10
