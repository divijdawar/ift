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
    bulk_metal_kappa,
    bulk_metal_z_e,
    debye_bulk_data,
    mode_heat_capacity,
    polarization_flux_weights,
    single_interface_conductance,
    slack_crystalline_kappa,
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
    itf_virtual = InterfaceData(
        left=al,
        right=al,
        k_normal_n_m3=al.bulk_stiffness_normal_n_m3,
        k_shear_n_m3=al.bulk_stiffness_shear_n_m3,
        roughness_m=0.0,
        mismatch_length_m=0.0,
        is_virtual_self=True,
    )
    res = single_interface_conductance(itf_virtual, temps, params)
    # Exact ballistic conductance matches acoustic_amm(al, al) (both integrate omega^2 * C_mode over [0, omega_D]).
    expected_ballistic = acoustic_amm(al.solid, al.solid, temps, al.omega_max_rad_s)["g_w_m2_k"]

    assert math.isinf(res["k_excess_normal_n_m3"])
    assert math.isinf(res["k_excess_shear_n_m3"])
    assert res["tau_amm"] == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(res["g_inelastic_w_m2_k"], 0.0, atol=1e-9)
    np.testing.assert_allclose(res["g_inelastic_w_m2_k"] / res["g_elastic_w_m2_k"], 0.0, atol=1e-12)
    assert np.all(np.isinf(res["g_ep_w_m2_k"]))
    np.testing.assert_allclose(res["g_w_m2_k"], expected_ballistic, rtol=5e-4, atol=0.0)
    np.testing.assert_array_equal(res["r_kapitza_m2_k_w"], 0.0)

    # Without is_virtual_self, intrinsic 4-probe Kapitza resistance vanishes smoothly (R_K = 0, G_2p = ballistic).
    itf_real = InterfaceData(
        left=al,
        right=al,
        k_normal_n_m3=al.bulk_stiffness_normal_n_m3,
        k_shear_n_m3=al.bulk_stiffness_shear_n_m3,
    )
    res_real = single_interface_conductance(itf_real, temps, params)
    np.testing.assert_allclose(res_real["g_phonon_2p_w_m2_k"], expected_ballistic, rtol=5e-4, atol=0.0)
    np.testing.assert_array_equal(res_real["r_kapitza_m2_k_w"], 0.0)
    assert np.all(np.isinf(res_real["g_phonon_w_m2_k"]))

def test_four_probe_continuity_and_pointwise_temperature_independence():
    # Regression for Issue A: intrinsic R_kapitza shrinks continuously to 0 as K -> K_bulk
    # (never jumping back to 1/G_b) and G(T) at one temperature never depends on sibling temperatures.
    bulks = _sample_bulks()
    si = bulks["Si"]
    params = UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=0.0)
    k_n0, k_s0 = si.bulk_stiffness_normal_n_m3, si.bulk_stiffness_shear_n_m3

    # Sweep interfacial stiffness monotonically up to bulk stiffness (transmission -> 100%).
    r_seq = []
    for frac in (0.2, 0.5, 0.9, 0.99, 0.999, 1.0):
        itf = InterfaceData(si, si, k_normal_n_m3=frac * k_n0, k_shear_n_m3=frac * k_s0)
        res = single_interface_conductance(itf, [300.0], params)
        r_seq.append(float(res["r_kapitza_m2_k_w"][0]))
    for r_prev, r_next in zip(r_seq[:-1], r_seq[1:], strict=True):
        assert r_next < r_prev
    assert r_seq[-1] == 0.0

    # Pointwise independence: 300 K result must be invariant whether evaluated alone or alongside 2 K / 700 K.
    itf_near = InterfaceData(si, si, k_normal_n_m3=0.999999 * k_n0, k_shear_n_m3=0.999999 * k_s0)
    single_300 = single_interface_conductance(itf_near, [300.0], params)
    multi_300 = single_interface_conductance(itf_near, [2.0, 300.0, 700.0], params)
    assert single_300["g_w_m2_k"][0] == pytest.approx(multi_300["g_w_m2_k"][1], rel=1e-13)
    assert single_300["r_kapitza_m2_k_w"][0] == pytest.approx(multi_300["r_kapitza_m2_k_w"][1], rel=1e-13)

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
    np.testing.assert_allclose(base["g_phonon_2p_w_m2_k"], mod["g_phonon_2p_w_m2_k"], rtol=1e-12)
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

    # 1. Low-T smooth 2-probe limit matches benchmarks.amm.acoustic_amm.
    omega_cut = min(al.omega_max_rad_s, si.omega_max_rad_s)
    amm_ref = acoustic_amm(al.solid, si.solid, [5.0], omega_cut)["g_w_m2_k"][0]
    smooth = single_interface_conductance(
        InterfaceData(al, si, k_normal_n_m3=math.inf, k_shear_n_m3=math.inf, roughness_m=0.0, mismatch_length_m=0.0),
        [5.0],
        UniversalParams(c_eta=0.0, c_k=1.0, alpha_inel=0.0),
    )["g_phonon_2p_w_m2_k"][0]
    assert smooth == pytest.approx(amm_ref, rel=2e-2)

    # 2. Pure diffuse 2-probe limit (large c_eta * eta_eff, B=1, alpha_inel=0) matches benchmarks.dmm.elastic_dmm.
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
    np.testing.assert_allclose(diffuse["g_phonon_2p_w_m2_k"], dmm_ref["g_w_m2_k"], rtol=1e-12)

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
    assert stack_out["r_boundary_m2_k_w"][0] == pytest.approx(r1 + r2, rel=1e-12)
    assert stack_out["g_boundary_w_m2_k"][0] == pytest.approx(1.0 / (r1 + r2), rel=1e-12)
    assert stack_out["g_boundary_w_m2_k"][0] > stack_out["g_w_m2_k"][0]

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

def test_four_probe_and_matthiessen_g_ep_remove_high_temperature_al_ceiling():
    # Regression for high-T Al/Si ceiling: 4-probe Kapitza conversion + Matthiessen G_ep
    # allow Al/Si at 705 K to exceed 532 MW/(m^2 K) with a positive 300 -> 705 K slope.
    bulks = _sample_bulks()
    al, si = bulks["Al"], bulks["Si"]
    temps = np.array([300.0, 500.0, 705.0])

    # Matthiessen Al G_ep stays ~1000 MW/(m^2 K) at 705 K (not ~799 from pure 1/T decay).
    g_ep_al = bulk_metal_g_ep(al, temps) / 1e6
    assert g_ep_al[0] == pytest.approx(1192.0, rel=1e-2)
    assert g_ep_al[2] > 950.0
    assert g_ep_al[2] < g_ep_al[0]

    itf = InterfaceData(al, si, k_normal_n_m3=math.inf, k_shear_n_m3=math.inf, mismatch_length_m=0.8e-10)
    res = single_interface_conductance(itf, temps, UniversalParams(c_eta=2.5, c_k=1.0, alpha_inel=0.4))

    # Exact Landry-McGaughey 4-probe identity: 1/G_ph_4p = 1/G_ph_2p - 0.5*(1/G_bal_A + 1/G_bal_B).
    expected_r4p = 1.0 / res["g_phonon_2p_w_m2_k"] - 0.5 * (
        1.0 / res["g_bal_left_w_m2_k"] + 1.0 / res["g_bal_right_w_m2_k"]
    )
    np.testing.assert_allclose(res["g_phonon_w_m2_k"], 1.0 / expected_r4p, rtol=1e-12)
    # High-T conductance rises above 300 K and comfortably exceeds Li et al.'s 532 MW/(m^2 K) at 705 K.
    g_mw = res["g_w_m2_k"] / 1e6
    assert g_mw[2] > g_mw[0]
    assert g_mw[2] > 550.0

def test_metal_metal_parallel_g_ee_enhances_contact_and_vanishes_at_vacuum():
    # Regression for metal/metal electronic transport: parallel EDMM G_ee enhances bonded
    # Cu/TiC and Au/Ti contacts, is symmetric under side swap, and vanishes at a vacuum gap.
    bulks = _sample_bulks()
    cu, tic, au = bulks["Cu"], bulks["TiC"], bulks["Au"]
    ti = debye_bulk_data("Ti", IsotropicSolid(4506.0, 6070.0, 3125.0), 5.66e28, is_metal=True, composition={"Ti": 1.0})
    temps = np.array([100.0, 300.0, 700.0])

    assert bulk_metal_z_e(cu, temps)[1] > 1e9
    res_ab = single_interface_conductance(InterfaceData(cu, tic, mismatch_length_m=0.6e-10), temps)
    res_ba = single_interface_conductance(InterfaceData(tic, cu, mismatch_length_m=0.6e-10), temps)
    np.testing.assert_allclose(res_ab["g_ee_w_m2_k"], res_ba["g_ee_w_m2_k"], rtol=1e-12)
    np.testing.assert_allclose(res_ab["g_w_m2_k"], res_ba["g_w_m2_k"], rtol=1e-12)
    assert np.all(res_ab["g_ee_w_m2_k"] > 0.0)
    assert np.all(res_ab["g_w_m2_k"] > res_ab["g_phonon_w_m2_k"])
    assert res_ab["g_ee_w_m2_k"][2] > res_ab["g_ee_w_m2_k"][1] > res_ab["g_ee_w_m2_k"][0]

    # Au/Ti metal/metal contact has strong electronic conductance (~5 GW/(m^2 K) at 300 K).
    res_auti = single_interface_conductance(InterfaceData(au, ti, mismatch_length_m=0.5e-10), [300.0])
    assert res_auti["g_ee_w_m2_k"][0] > 3e9

    # Vacuum gap (K = 0) shuts off BOTH phonon and electronic transmission completely.
    vac = single_interface_conductance(InterfaceData(cu, tic, k_normal_n_m3=0.0, k_shear_n_m3=0.0), temps)
    np.testing.assert_array_equal(vac["g_ee_w_m2_k"], 0.0)
    np.testing.assert_array_equal(vac["g_w_m2_k"], 0.0)

def test_slack_absolute_reference_no_primitive_cell_double_counting_and_metal_kappa():
    # Regression for Issue B (Morelli-Slack Theta_D^3 / n^(2/3), not n^(5/3)) and Issue E (metallic interlayer kappa).
    t300 = np.array([300.0])
    # Exact Morelli & Slack (2006) reference inputs: Diamond (n=2), Si (n=2), Ge (n=2).
    edges = np.array([0.0, 1e13])
    phi = np.array([1.0])
    diamond = BulkThermalData(
        "C", IsotropicSolid(3515.0, 18000.0, 12300.0), edges, phi,
        debye_temperature_k=2250.0, omega_max_rad_s=1e13, is_metal=False,
        is_crystalline=True, primitive_atoms=2, atomic_volume_m3=(1.783e-10) ** 3,
    )
    si = BulkThermalData(
        "Si", IsotropicSolid(2329.0, 8433.0, 5843.0), edges, phi,
        debye_temperature_k=645.0, omega_max_rad_s=1e13, is_metal=False,
        is_crystalline=True, primitive_atoms=2, atomic_volume_m3=(2.715e-10) ** 3,
    )
    ge = BulkThermalData(
        "Ge", IsotropicSolid(5323.0, 5400.0, 3550.0), edges, phi,
        debye_temperature_k=374.0, omega_max_rad_s=1e13, is_metal=False,
        is_crystalline=True, primitive_atoms=2, atomic_volume_m3=(2.829e-10) ** 3,
    )
    assert slack_crystalline_kappa(diamond, t300, gruneisen=0.90)[0] == pytest.approx(2163.0, rel=2e-2)
    assert slack_crystalline_kappa(si, t300, gruneisen=1.06)[0] == pytest.approx(129.4, rel=2e-2)
    assert slack_crystalline_kappa(ge, t300, gruneisen=1.06)[0] == pytest.approx(68.0, rel=2e-2)

    # Metallic interlayers (crystalline TiC, disordered 22 A Ti film) include electronic kappa instead of glass kappa_min.
    tic = _sample_bulks()["TiC"]
    ti_am = debye_bulk_data("Ti", IsotropicSolid(4506.0, 6070.0, 3125.0), 5.66e28, is_metal=True, is_crystalline=False, composition={"Ti": 1.0})
    assert tic.evaluate_kappa(t300)[0] == pytest.approx(21.0, rel=5e-2)
    assert ti_am.evaluate_kappa(t300)[0] > 5.0
    assert bulk_metal_kappa(ti_am, t300)[0] == pytest.approx(21.9 * 0.35, rel=5e-2)

def test_selectable_shear_modes_probe_modes_and_inelastic_toggle_preserve_invariants():
    bulks = _sample_bulks()
    al, si = bulks["Al"], bulks["Si"]
    temps = np.array([100.0, 300.0, 700.0])
    params = UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=0.25)

    k_harm_n = 2.0 * al.bulk_stiffness_normal_n_m3 * si.bulk_stiffness_normal_n_m3 / (
        al.bulk_stiffness_normal_n_m3 + si.bulk_stiffness_normal_n_m3
    )
    k_harm_s = 2.0 * al.bulk_stiffness_shear_n_m3 * si.bulk_stiffness_shear_n_m3 / (
        al.bulk_stiffness_shear_n_m3 + si.bulk_stiffness_shear_n_m3
    )

    # Case 1: collapsed rigid shear (r_S = 0.05 < r_N = 0.65).
    itf_soft_s = InterfaceData(al, si, k_normal_n_m3=0.65 * k_harm_n, k_shear_n_m3=0.05 * k_harm_s, mismatch_length_m=0.45e-10)
    r_rig = single_interface_conductance(itf_soft_s, temps, params, shear_mode="rigid")
    r_flr = single_interface_conductance(itf_soft_s, temps, params, shear_mode="adhesion_floor")
    r_nrm = single_interface_conductance(itf_soft_s, temps, params, shear_mode="normal_scaled")
    r_non = single_interface_conductance(itf_soft_s, temps, params, shear_mode="none")
    assert np.all(r_rig["g_w_m2_k"] < r_flr["g_w_m2_k"])
    np.testing.assert_allclose(r_flr["g_w_m2_k"], r_nrm["g_w_m2_k"], rtol=1e-12)
    assert np.all(r_flr["g_w_m2_k"] < r_non["g_w_m2_k"])
    assert r_flr["k_shear_ratio"] == pytest.approx(0.05, rel=1e-6)
    assert r_flr["k_shear_eff_ratio"] == pytest.approx(0.65, rel=1e-6)

    # Case 2: strong covalent shear (r_S = 0.90 > r_N = 0.65) -> adhesion_floor preserves rigid shear.
    itf_stiff_s = InterfaceData(al, si, k_normal_n_m3=0.65 * k_harm_n, k_shear_n_m3=0.90 * k_harm_s, mismatch_length_m=0.45e-10)
    r_stiff_rig = single_interface_conductance(itf_stiff_s, temps, params, shear_mode="rigid")
    r_stiff_flr = single_interface_conductance(itf_stiff_s, temps, params, shear_mode="adhesion_floor")
    r_stiff_nrm = single_interface_conductance(itf_stiff_s, temps, params, shear_mode="normal_scaled")
    np.testing.assert_allclose(r_stiff_flr["g_w_m2_k"], r_stiff_rig["g_w_m2_k"], rtol=1e-12)
    assert np.all(r_stiff_flr["g_w_m2_k"] > r_stiff_nrm["g_w_m2_k"])

    # Case 3: broken-bond (K_N = K_S = 0) gives G = 0 across all 4 shear modes, and 2p / elastic-only toggle cleanly.
    vac = InterfaceData(al, si, k_normal_n_m3=0.0, k_shear_n_m3=0.0)
    for mode in ("rigid", "adhesion_floor", "normal_scaled", "none"):
        np.testing.assert_array_equal(single_interface_conductance(vac, temps, params, shear_mode=mode)["g_w_m2_k"], 0.0)

    r_2p = single_interface_conductance(itf_soft_s, temps, params, shear_mode="adhesion_floor", probe_mode="2p")
    np.testing.assert_allclose(r_2p["g_phonon_w_m2_k"], r_2p["g_phonon_2p_w_m2_k"], rtol=1e-12)
    assert np.all(r_flr["g_w_m2_k"] > r_2p["g_w_m2_k"])

    r_el = single_interface_conductance(itf_soft_s, temps, params, shear_mode="adhesion_floor", probe_mode="2p", inelastic_enabled=False)
    np.testing.assert_array_equal(r_el["g_inelastic_w_m2_k"], 0.0)
    assert np.all(r_el["g_w_m2_k"] < r_2p["g_w_m2_k"])
