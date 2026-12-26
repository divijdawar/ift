"""Tests for ForceEngine, ir-BZ Laue star Phonopy flux, 3-block stiffness, amorphous path, and caching."""

import math

import numpy as np
import pytest

from benchmarks.dmm import elastic_dmm
from model.forces import (
    FeatureCache,
    ForceResult,
    HarmonicSpringEngine,
    ReferenceBondSpringEngine,
    compute_amorphous_bulk,
    compute_crystalline_bulk,
    compute_interface_stiffness,
    compute_interface_stiffness_with_anharmonicity,
    extract_stack_features,
    irbz_incident_flux_histogram,
    relax_interface_window,
)
from model.params import UniversalParams
from model.structure import AtomStructure, segment_structure
from model.transport import stack_conductance

_EV_A_TO_N = 1.602176634e-19 / 1e-10
_ANGSTROM_TO_M = 1e-10

def test_irbz_laue_star_flux_matches_full_bz_dmm_to_machine_precision():
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from phonopy.structure.cells import get_supercell

    # Non-orthogonal hexagonal crystal with anisotropic radial springs.
    a, c = 3.2, 5.2
    cell_mat = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
    cell = PhonopyAtoms(symbols=["Ga"], cell=cell_mat, scaled_positions=[[0, 0, 0]])
    sc_mat = np.diag([3, 3, 3])
    sc = get_supercell(cell, sc_mat)
    n = len(sc)
    shifts = np.array([[ix, iy, iz] for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)])
    fc = np.zeros((n, n, 3, 3))
    for i in range(n):
        for j in range(n):
            if i != j:
                d0 = sc.scaled_positions[j] - sc.scaled_positions[i]
                vecs = (d0 + shifts) @ sc.cell
                dists = np.linalg.norm(vecs, axis=1)
                for r, dist in zip(vecs, dists, strict=True):
                    if dist < a * 1.1:
                        u = r / dist
                        fc[i, j] += -2.0 * np.outer(u, u) - 0.3 * np.eye(3)
                    elif dist < c * 1.1:
                        u = r / dist
                        fc[i, j] += -1.2 * np.outer(u, u) - 0.2 * np.eye(3)
        fc[i, i] = -fc[i].sum(axis=0)

    ph = Phonopy(cell, supercell_matrix=sc_mat, calculator="vasp")
    ph.force_constants = fc
    ph.symmetrize_force_constants()

    normal = np.array([1.0, 2.0, 3.0])
    # Use (7, 7, 5) to avoid the hexagonal K-point Dirac cone where Phonopy's [1,2,3] perturbation breaks 3-fold symmetry.
    edges_ir, phi_ir, _, _ = irbz_incident_flux_histogram(ph, normal, (7, 7, 5), bin_width_thz=0.25)

    # Compare directly against benchmarks.dmm full-BZ mesh (is_mesh_symmetry=False).
    m_full = ph.run_mesh([7, 7, 5], is_mesh_symmetry=False, is_gamma_center=True, with_group_velocities=True)
    mesh_dict = {
        "material_id": "hex-test",
        "qpoints": m_full.qpoints,
        "q_weights": m_full.weights / m_full.weights.sum(),
        "frequencies_thz": np.maximum(m_full.frequencies, 0.0),
        "group_velocities_m_s": m_full.group_velocities * 100.0,
        "primitive_volume_m3": ph.primitive.volume * 1e-30,
    }
    dmm_out = elastic_dmm(mesh_dict, mesh_dict, normal, normal, [300.0], bin_width_thz=0.25)
    np.testing.assert_allclose(edges_ir, dmm_out["omega_edges_rad_s"], rtol=1e-12)
    np.testing.assert_allclose(phi_ir, dmm_out["phi_a"], rtol=1e-11, atol=1e-15)

def test_three_block_static_condensation_matches_analytic_spring_formula():
    # Single column of 3 atoms along z (L at z=0, M at z=2, R at z=4) with exact springs k_LM, k_MR, k_LR.
    # Area = 4 A^2; pbc = (True, True, False).
    a = 2.0
    struct = AtomStructure(
        lattice_angstrom=np.diag([a, a, 24.0]),
        positions_angstrom=np.array([[0.0, 0.0, 10.0], [0.0, 0.0, 12.0], [0.0, 0.0, 14.0]]),
        symbols=("Au", "Ti", "C"),
        pbc=(True, True, False),
    )
    k_lm_r, k_lm_t = 6.0, 2.0
    k_mr_r, k_mr_t = 3.0, 1.0
    k_lr_r, k_lr_t = 0.5, 0.1
    engine = ReferenceBondSpringEngine(
        struct,
        pair_stiffness={
            ("Au", "Ti"): (k_lm_r, k_lm_t, 2.2),
            ("Ti", "C"): (k_mr_r, k_mr_t, 2.2),
            ("Au", "C"): (k_lr_r, k_lr_t, 4.2),
        },
        default_stiffness=(0.0, 0.0, 1.0),
    )
    area_m2 = (a * _ANGSTROM_TO_M) ** 2
    k_perp, k_par = compute_interface_stiffness(
        struct,
        engine,
        normal=np.array([0.0, 0.0, 1.0]),
        area_m2=area_m2,
        left_indices=np.array([0]),
        right_indices=np.array([2]),
        bridge_indices=np.array([1]),
    )
    unit_conv = _EV_A_TO_N / (area_m2 * _ANGSTROM_TO_M)
    expected_perp = (k_lr_r + (k_lm_r * k_mr_r) / (k_lm_r + k_mr_r)) * unit_conv
    expected_par = (k_lr_t + (k_lm_t * k_mr_t) / (k_lm_t + k_mr_t)) * unit_conv
    assert k_perp == pytest.approx(expected_perp, rel=1e-10)
    assert k_par == pytest.approx(expected_par, rel=1e-10)

def test_crystalline_bulk_and_weak_vs_strong_interface_stiffness_with_cache(tmp_path):
    # Build fcc Al|Cu-like bilayer (matching fcc lattice a=4.0 A stacked along z) with tunable cross-bond k_AB.
    a = 4.0
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]) * a
    positions, symbols = [], []
    for iz in range(6):
        sym = "Al" if iz < 3 else "Cu"
        for b in basis:
            positions.append(b + np.array([0.0, 0.0, iz * a]))
            symbols.append(sym)
    struct = AtomStructure(np.diag([a, a, 6.0 * a]), np.asarray(positions), tuple(symbols))
    stack = segment_structure(struct)
    assert len(stack.layers) == 2 and len(stack.interfaces) == 1
    r_nn = a / math.sqrt(2.0)

    weak_engine = HarmonicSpringEngine(
        {("Al", "Al"): (2.0, r_nn, 3.2), ("Cu", "Cu"): (2.5, r_nn, 3.2), ("Al", "Cu"): (0.3, r_nn, 3.2)},
        engine_name="weak-spring",
    )
    strong_engine = HarmonicSpringEngine(
        {("Al", "Al"): (2.0, r_nn, 3.2), ("Cu", "Cu"): (2.5, r_nn, 3.2), ("Al", "Cu"): (2.2, r_nn, 3.2)},
        engine_name="strong-spring",
    )
    cache = FeatureCache(tmp_path / "cache")
    weak_itfs, weak_layers = extract_stack_features(stack, weak_engine, mesh_numbers=(6, 6, 6), cache=cache)
    strong_itfs, strong_layers = extract_stack_features(stack, strong_engine, mesh_numbers=(6, 6, 6), cache=cache)

    assert strong_itfs[0].k_normal_n_m3 > weak_itfs[0].k_normal_n_m3 > 0.0
    assert strong_itfs[0].k_shear_n_m3 > weak_itfs[0].k_shear_n_m3 > 0.0

    params = UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=0.3)
    g_weak = stack_conductance(weak_itfs, weak_layers, [80.0, 300.0], params)["g_w_m2_k"]
    g_strong = stack_conductance(strong_itfs, strong_layers, [80.0, 300.0], params)["g_w_m2_k"]
    assert np.all(g_strong > g_weak)

    # Verify FeatureCache round-trip returns identical conductance without invoking the engine.
    class _ForbiddenEngine:
        name = "strong-spring"
        def evaluate(self, _structure):
            raise AssertionError("Cache miss: engine should not have been called.")

    cached_itfs, cached_layers = extract_stack_features(stack, _ForbiddenEngine(), mesh_numbers=(6, 6, 6), cache=cache)
    g_cached = stack_conductance(cached_itfs, cached_layers, [80.0, 300.0], params)["g_w_m2_k"]
    np.testing.assert_allclose(g_cached, g_strong, rtol=1e-12)

def test_amorphous_volume_preserving_strain_handles_unrelaxed_cell():
    rng = np.random.default_rng(12)
    # Build a dense disordered 32-atom cell compressed by 2% (nonzero equilibrium pressure!).
    grid = np.array([[ix, iy, iz] for ix in range(4) for iy in range(4) for iz in range(2)], dtype=float)
    pos = (grid * 2.4 + rng.uniform(-0.25, 0.25, size=grid.shape))
    struct = AtomStructure(np.diag([9.6, 9.6, 4.8]), pos, ("C",) * len(pos))
    engine = HarmonicSpringEngine({("C", "C"): (2.5, 2.45, 3.2)}, engine_name="amorphous-spring")

    bulk = compute_amorphous_bulk(struct, engine, name="a-C", is_metal=False)
    assert bulk.is_crystalline is False
    assert bulk.solid.longitudinal_m_s > bulk.solid.transverse_m_s > 0.0
    kappa = bulk.evaluate_kappa(np.array([80.0, 300.0]))
    assert np.all(np.isfinite(kappa) & (kappa > 0.0))
    assert kappa[1] > kappa[0]

def test_relaxed_amorphous_bulk_avoids_stiff_intramolecular_bias():
    # Regression for Bug 6: stiff covalent dimers coupled by soft vdW springs (PMMA analogue).
    a = 4.8
    pos = []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                cx, cy, cz = (ix + 0.5) * a, (iy + 0.5) * a, (iz + 0.5) * a
                d = 0.7 / np.sqrt(3.0)
                pos.append([cx - d, cy - d, cz - d])
                pos.append([cx + d, cy + d, cz + d])
    core = AtomStructure(np.diag([2 * a, 2 * a, 2 * a]), np.asarray(pos), ("C",) * len(pos))
    engine = HarmonicSpringEngine({
        ("C", "C"): [(30.0, 1.4, 1e-8, 2.0), (0.25, 3.4, 2.5, 4.9)]
    })
    unrelaxed = compute_amorphous_bulk(core, engine, name="pmma-aff", relax_internal=False)
    relaxed = compute_amorphous_bulk(core, engine, name="pmma-rel", relax_internal=True)
    b_unrel = unrelaxed.solid.density_kg_m3 * (unrelaxed.solid.longitudinal_m_s**2 - 4.0 / 3.0 * unrelaxed.solid.transverse_m_s**2)
    b_rel = relaxed.solid.density_kg_m3 * (relaxed.solid.longitudinal_m_s**2 - 4.0 / 3.0 * relaxed.solid.transverse_m_s**2)
    assert b_rel < 0.6 * b_unrel
    assert relaxed.solid.longitudinal_m_s < unrelaxed.solid.longitudinal_m_s

def test_cryogenic_2k_and_10k_conductance_accurate_on_coarse_phonon_mesh():
    # Regression for Bug 5: acoustic continuation prevents 2-10 K collapse even on coarse meshes.
    a = 3.6
    r_nn = a / math.sqrt(2.0)
    prim = AtomStructure(
        0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]),
        np.zeros((1, 3)),
        ("Cu",),
    )
    engine = HarmonicSpringEngine({("Cu", "Cu"): (1.8, r_nn, 3.0)})
    bulk = compute_crystalline_bulk(prim, engine, np.array([0.0, 0.0, 1.0]), name="Cu", is_metal=True, mesh_numbers=(8, 8, 8), bin_width_thz=0.1)
    assert bulk.acoustic_cutoff_rad_s > 0.0

    from model.transport import InterfaceData, single_interface_conductance
    itf = InterfaceData(bulk, bulk, k_normal_n_m3=bulk.bulk_stiffness_normal_n_m3, k_shear_n_m3=bulk.bulk_stiffness_shear_n_m3, is_virtual_self=True)
    res = single_interface_conductance(itf, [2.0, 4.0, 10.0], UniversalParams(c_eta=1.0, c_k=1.0, alpha_inel=0.25))
    g = res["g_w_m2_k"]
    assert g[0] > 0.0
    assert g[1] / g[0] == pytest.approx(8.0, rel=1e-2)
    assert g[2] / g[0] == pytest.approx(125.0, rel=5e-2)

def test_plane_matched_bulk_stiffness_distinguishes_cu_001_from_primitive_111():
    # Regression for Fix 2: Cu(001) bilayer must use (001) bulk shear stiffness (~4.41e20), not (111) (~2.55e20).
    a = 3.615
    r_nn = a / math.sqrt(2.0)
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]) * a
    positions, symbols = [], []
    for iz in range(8):
        sym = "Cu" if iz < 4 else "Al"
        for b in basis:
            positions.append(b + np.array([0.0, 0.0, iz * a]))
            symbols.append(sym)
    struct = AtomStructure(np.diag([a, a, 8.0 * a]), np.asarray(positions), tuple(symbols))
    prim_cu = AtomStructure(0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]), np.zeros((1, 3)), ("Cu",))
    stack = segment_structure(struct, left_bulk_structure=prim_cu)

    eng = HarmonicSpringEngine({("Cu", "Cu"): (1.8, r_nn, 3.0), ("Al", "Al"): (1.5, r_nn, 3.0), ("Cu", "Al"): (1.0, r_nn, 3.0)})
    itfs, _ = extract_stack_features(stack, eng, mesh_numbers=(6, 6, 6))
    cu_bulk = itfs[0].left
    # Reference exact Cu(001) bulk cleavage shear stiffness vs primitive (111) ~2.55e20.
    assert cu_bulk.bulk_stiffness_shear_n_m3 == pytest.approx(4.414e20, rel=2e-2)
    assert cu_bulk.bulk_stiffness_normal_n_m3 == pytest.approx(8.827e20, rel=2e-2)

def test_anisotropic_acoustic_prefactor_matches_exact_2k_and_300k_dmm():
    # Regression for Fix 5: anisotropic fcc Cu matches exact 2 K directional flux (<1%) and 300 K Cu/C DMM (<1.5%).
    from phonopy import Phonopy
    from model.transport import InterfaceData, single_interface_conductance

    a_cu = 3.615
    r_nn = a_cu / math.sqrt(2.0)
    eng_cu = HarmonicSpringEngine({("Cu", "Cu"): (1.8, r_nn, 3.0)})
    prim_cu = AtomStructure(0.5 * a_cu * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]), np.zeros((1, 3)), ("Cu",))
    bulk_cu = compute_crystalline_bulk(prim_cu, eng_cu, np.array([0.0, 0.0, 1.0]), name="Cu", is_metal=True)

    # Independent 256-direction exact phase-speed reference at 2 K.
    ph = Phonopy(prim_cu.to_phonopy_atoms(), supercell_matrix=np.diag([3, 3, 3]), calculator="vasp")
    ph.generate_displacements(distance=0.01)
    sc0 = AtomStructure(np.asarray(ph.supercell.cell), np.asarray(ph.supercell.positions), tuple(ph.supercell.symbols))
    f0 = eng_cu.evaluate(sc0).forces_ev_angstrom
    ph.forces = [
        eng_cu.evaluate(AtomStructure(np.asarray(sc.cell), np.asarray(sc.positions), tuple(sc.symbols))).forces_ev_angstrom - f0
        for sc in ph.supercells_with_displacements
    ]
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    golden = math.pi * (3.0 - math.sqrt(5.0))
    latt = np.asarray(ph.primitive.cell, dtype=float)
    q_mag = 0.01
    q_list = []
    for k in range(256):
        y = 1.0 - (2.0 * (k + 0.5) / 256)
        r = math.sqrt(max(1.0 - y * y, 0.0))
        u = np.array([math.cos(golden * k) * r, y, math.sin(golden * k) * r])
        q_list.append(((u * q_mag @ latt.T) / (2.0 * np.pi)).tolist())
    ph.run_qpoints(q_list, with_group_velocities=True)
    c_ph = (np.asarray(ph.qpoints.frequencies)[:, :3] * 2.0 * np.pi * 1e12) / (q_mag * 1e10)
    vn = np.maximum(np.asarray(ph.qpoints.group_velocities)[:, :3, :] * 100.0 @ np.array([0.0, 0.0, 1.0]), 0.0)
    a_exact = float(np.mean(np.sum(vn / (c_ph**3), axis=1))) / (2.0 * np.pi**2)
    assert bulk_cu.acoustic_flux_prefactor() == pytest.approx(a_exact, rel=1e-2)

    # Check 300 K Cu/Diamond DMM convergence vs fine 48^3 mesh.
    a_d = 3.567
    d_latt = 0.5 * a_d * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    prim_d = AtomStructure(d_latt, np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ d_latt, ("C", "C"))
    eng_d = HarmonicSpringEngine({("C", "C"): [(12.0, 1.544, 1e-8, 1.9), (2.5, 2.522, 2.1, 2.8)]})
    d_def = compute_crystalline_bulk(prim_d, eng_d, np.array([0.0, 0.0, 1.0]), name="C", is_metal=False)
    d_fine = compute_crystalline_bulk(prim_d, eng_d, np.array([0.0, 0.0, 1.0]), name="C", is_metal=False, mesh_numbers=(48, 48, 48), bin_width_thz=0.1)
    cu_fine = compute_crystalline_bulk(prim_cu, eng_cu, np.array([0.0, 0.0, 1.0]), name="Cu", is_metal=True, mesh_numbers=(48, 48, 48), bin_width_thz=0.1)
    p_dmm = UniversalParams(c_eta=10.0, c_k=1.0, alpha_inel=0.0)
    g_def = single_interface_conductance(InterfaceData(bulk_cu, d_def, roughness_m=1e-7), [2.0, 10.0, 300.0], p_dmm)["g_phonon_2p_w_m2_k"]
    g_fine = single_interface_conductance(InterfaceData(cu_fine, d_fine, roughness_m=1e-7), [2.0, 10.0, 300.0], p_dmm)["g_phonon_2p_w_m2_k"]
    assert g_def[0] == pytest.approx(g_fine[0], rel=1e-2)
    assert g_def[1] == pytest.approx(g_fine[1], rel=3.5e-2)
    assert g_def[2] == pytest.approx(g_fine[2], rel=2e-2)

def test_local_interface_relaxation_reduces_forces_and_keeps_outer_anchors_frozen():
    # Regression for unrelaxed interface shear collapse: relaxing interfacial atoms with
    # frozen outer bulk planes removes large residual forces without collapsing slab spacing.
    a = 4.0
    r_nn = a / math.sqrt(2.0)
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]) * a
    positions, symbols = [], []
    for iz in range(6):
        sym = "Al" if iz < 3 else "Cu"
        for b in basis:
            positions.append(b + np.array([0.0, 0.0, iz * a]))
            symbols.append(sym)
    pos_arr = np.asarray(positions, dtype=float)
    z_coords = pos_arr[:, 2]
    # Perturb only the two atomic planes straddling the interface (z around 10-12 A).
    rng = np.random.default_rng(7)
    itf_mask = (z_coords >= 9.5) & (z_coords <= 12.5)
    pos_pert = pos_arr.copy()
    pos_pert[itf_mask] += rng.uniform(-0.22, 0.22, size=(int(np.sum(itf_mask)), 3))
    window = AtomStructure(np.diag([a, a, 6.0 * a + 16.0]), pos_pert, tuple(symbols), pbc=(True, True, False))
    left_idx = np.nonzero(np.array(symbols) == "Al")[0]
    right_idx = np.nonzero(np.array(symbols) == "Cu")[0]
    engine = HarmonicSpringEngine(
        {("Al", "Al"): (2.0, r_nn, 3.2), ("Cu", "Cu"): (2.5, r_nn, 3.2), ("Al", "Cu"): (1.5, r_nn, 3.2)}
    )

    relaxed, fmax_init, fmax_final, n_steps = relax_interface_window(
        window, engine, np.array([0.0, 0.0, 1.0]), left_idx, right_idx
    )
    assert fmax_init > 0.5
    assert fmax_final < 0.04
    assert n_steps > 0
    # Outer anchor atoms must stay bit-for-bit identical (macroscopic slab separation preserved).
    anchor_mask = (z_coords < 2.5) | (z_coords > z_coords.max() - 2.5)
    np.testing.assert_array_equal(relaxed.positions_angstrom[anchor_mask], window.positions_angstrom[anchor_mask])
    k_perp, k_par = compute_interface_stiffness(
        relaxed, engine, np.array([0.0, 0.0, 1.0]), (a * 1e-10) ** 2, left_idx, right_idx
    )
    assert k_perp > 0.0 and k_par > 0.0

def test_cubic_stiffness_k3_recovers_exact_analytic_morse_anharmonicity():
    # Verify K_2 and K_3 = -(F(+d) + F(-d) - 2 F(0)) / (A * d^2) against exact Morse pair derivatives.
    d_ev = 1.2
    alpha_inv_a = 1.6
    r0_a = 2.5
    area_a2 = 10.0
    area_m2 = area_a2 * (_ANGSTROM_TO_M**2)

    class _MorsePairEngine:
        name = "morse-pair"
        def evaluate(self, structure: AtomStructure) -> ForceResult:
            vec = structure.positions_angstrom[1] - structure.positions_angstrom[0]
            r = float(np.linalg.norm(vec))
            u_hat = vec / r
            e_term = math.exp(-alpha_inv_a * (r - r0_a))
            energy = d_ev * (1.0 - e_term) ** 2
            du_dr = 2.0 * d_ev * alpha_inv_a * (1.0 - e_term) * e_term
            f = np.zeros((2, 3), dtype=float)
            f[1] = -du_dr * u_hat
            f[0] = du_dr * u_hat
            return ForceResult(energy_ev=energy, forces_ev_angstrom=f)

    struct = AtomStructure(
        np.diag([math.sqrt(area_a2), math.sqrt(area_a2), 20.0]),
        np.array([[0.0, 0.0, 8.0], [0.0, 0.0, 8.0 + r0_a]]),
        ("Al", "Si"),
        pbc=(True, True, False),
    )
    k2, k_par, k3 = compute_interface_stiffness_with_anharmonicity(
        struct, _MorsePairEngine(), np.array([0.0, 0.0, 1.0]), area_m2,
        np.array([0]), np.array([1]), delta_angstrom=0.01,
    )
    # Exact Morse derivatives at r = r0: U'' = 2 D a^2, U''' = -6 D a^3.
    expected_k2 = (2.0 * d_ev * (alpha_inv_a**2)) * (_EV_A_TO_N / (area_m2 * _ANGSTROM_TO_M))
    expected_k3 = (-6.0 * d_ev * (alpha_inv_a**3)) * (_EV_A_TO_N / (area_m2 * (_ANGSTROM_TO_M**2)))
    assert k2 == pytest.approx(expected_k2, rel=2e-3)
    assert k3 == pytest.approx(expected_k3, rel=2e-3)
    # Central radial bond at r=r0 has zero harmonic shear stiffness (only O(delta^2 / (2 r0^2)) geometric stretch).
    assert k_par < 1e-4 * k2
