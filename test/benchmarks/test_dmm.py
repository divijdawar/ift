from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks.dmm import elastic_dmm, fetch_material_phonons, reconstruct_mesh

def test_fetch_reports_missing_phonon_task_document():
    mpr = Mock()
    mpr.materials.summary.search.return_value = [{"phonon_IDs": {"pheasy": ["task-1"]}}]
    mpr.materials.phonon.search.return_value = []

    with pytest.raises(ValueError, match=r"mp-804 \(task-1\): Pheasy phonon task document not found"):
        fetch_material_phonons(mpr, "mp-804")

    mpr.materials.phonon.get_forceconstants_from_phonon_id.assert_not_called()

@pytest.fixture
def one_bin_inputs():
    frequencies = np.array([[0.0, 0.0, 0.0, 0.75], [0.75, 0.75, 0.75, 0.75]])
    common_mesh = {
        "qpoints": np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]]),
        "q_weights": np.array([0.25, 0.75]),
        "frequencies_thz": frequencies,
    }

    velocities_a = np.zeros((2, 4, 3))
    velocities_a[0, :2] = [[5000.0, 1000.0, 0.0], [3000.0, 0.0, 0.0]]
    velocities_a[1, 0] = [-4000.0, 0.0, 0.0]

    velocities_b = np.zeros((2, 4, 3))
    velocities_b[0, 0] = [0.0, 4000.0, 0.0]
    velocities_b[1, [0, 3]] = [[0.0, -2000.0, 0.0], [0.0, -6000.0, 0.0]]

    return {
        "mesh_a": {
            **common_mesh,
            "material_id": "A",
            "group_velocities_m_s": velocities_a,
            "primitive_volume_m3": 1e-29,
        },
        "mesh_b": {
            **common_mesh,
            "material_id": "B",
            "group_velocities_m_s": velocities_b,
            "primitive_volume_m3": 2e-29,
        },
        "normal_a": [2.0, 0.0, 0.0],
        "normal_b": [0.0, -3.0, 0.0],
        "temperatures_k": np.array([10.0, 300.0]),
        "bin_width_thz": 1.0,
    }

def test_two_transmitting_bins_match_hand_calculation(one_bin_inputs):
    mesh_a = one_bin_inputs["mesh_a"]
    mesh_b = one_bin_inputs["mesh_b"]
    mesh_a["frequencies_thz"] = mesh_a["frequencies_thz"].copy()
    mesh_b["frequencies_thz"] = mesh_b["frequencies_thz"].copy()
    mesh_a["frequencies_thz"][0, 1] = 1.5
    mesh_b["frequencies_thz"][1, 3] = 1.5
    result = elastic_dmm(**one_bin_inputs)

    # The two projected fluxes on each side are w_q times inward speed divided by V.
    flux_scale = 1e32
    bin_width_rad_s = 2 * np.pi * 1e12
    np.testing.assert_allclose(result["phi_a"] * bin_width_rad_s, [1.25e32, 0.75e32])
    np.testing.assert_allclose(result["phi_b"] * bin_width_rad_s, [0.75e32, 2.25e32])
    np.testing.assert_allclose(result["alpha_ab"], [0.375, 0.75])
    np.testing.assert_allclose(result["alpha_ba"], [0.625, 0.25])

    # Evaluate the thermal weights at 0.5 and 1.5 THz using ordinary frequency.
    boltzmann = 1.380649e-23
    planck = 6.62607015e-34
    frequencies_hz = np.array([0.5e12, 1.5e12])
    temperatures = one_bin_inputs["temperatures_k"]
    x = planck * frequencies_hz / (boltzmann * temperatures[:, None])
    heat_capacity = boltzmann * x**2 * np.exp(x) / (np.exp(x) - 1)**2
    expected = flux_scale * (0.46875 * heat_capacity[:, 0] + 0.5625 * heat_capacity[:, 1])
    np.testing.assert_allclose(result["g_w_m2_k"], expected, atol=0)
    np.testing.assert_allclose(result["r_k_m2_k_w"], 1 / expected, atol=0)

def test_no_spectral_overlap(one_bin_inputs):
    mesh_b = one_bin_inputs["mesh_b"]
    mesh_b["frequencies_thz"] = np.full_like(mesh_b["frequencies_thz"], 2.75)

    result = elastic_dmm(**one_bin_inputs)

    np.testing.assert_array_equal(result["g_w_m2_k"], [0.0, 0.0])
    np.testing.assert_array_equal(result["r_k_m2_k_w"], [np.inf, np.inf])
    np.testing.assert_array_equal(result["alpha_ab"], [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(result["alpha_ba"], [1.0, 0.0, 0.0])

def test_swapping_materials_and_normals_preserves_conductance(one_bin_inputs):
    forward = elastic_dmm(**one_bin_inputs)
    swapped = {
        **one_bin_inputs,
        "mesh_a": one_bin_inputs["mesh_b"],
        "mesh_b": one_bin_inputs["mesh_a"],
        "normal_a": one_bin_inputs["normal_b"],
        "normal_b": one_bin_inputs["normal_a"],
    }
    reverse = elastic_dmm(**swapped)

    np.testing.assert_allclose(forward["g_w_m2_k"], reverse["g_w_m2_k"])
    np.testing.assert_allclose(forward["alpha_ab"], reverse["alpha_ba"])
    np.testing.assert_allclose(forward["alpha_ba"], reverse["alpha_ab"])

def test_tiny_negative_gamma_acoustic_frequency_matches_zero(one_bin_inputs):
    expected = elastic_dmm(**one_bin_inputs)
    mesh_a = one_bin_inputs["mesh_a"]
    frequencies = mesh_a["frequencies_thz"].copy()
    frequencies[0, 0] = -1e-6
    mesh_a["frequencies_thz"] = frequencies

    result = elastic_dmm(**one_bin_inputs)

    np.testing.assert_array_equal(result["phi_a"], expected["phi_a"])
    np.testing.assert_array_equal(result["g_w_m2_k"], expected["g_w_m2_k"])

@pytest.mark.parametrize(
    ("q_index", "branch", "frequency"),
    [
        pytest.param(1, 0, -1e-6, id="away-from-gamma"),
        pytest.param(0, 3, -1e-6, id="gamma-optical"),
        pytest.param(0, 0, -1e-3, id="gamma-outside-tolerance"),
    ],
)
def test_rejects_imaginary_frequencies(one_bin_inputs, q_index, branch, frequency):
    mesh_a = one_bin_inputs["mesh_a"]
    frequencies = mesh_a["frequencies_thz"].copy()
    frequencies[q_index, branch] = frequency
    mesh_a["frequencies_thz"] = frequencies

    with pytest.raises(ValueError, match="imaginary phonon frequencies"):
        elastic_dmm(**one_bin_inputs)

@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        pytest.param("normal_a", [0.0, 0.0, 0.0], "interface normal", id="zero-normal"),
        pytest.param("q_weights", [0.25, 0.5], "q-weights", id="unnormalized-weights"),
        pytest.param("group_velocities_m_s", np.zeros((2, 4, 2)), "group velocities", id="velocity-shape"),
        pytest.param("primitive_volume_m3", 0.0, "primitive-cell volume", id="zero-volume"),
        pytest.param("temperatures_k", [0.0, 300.0], "Temperatures", id="zero-temperature"),
        pytest.param("bin_width_thz", 0.0, "Bin width", id="zero-bin-width"),
    ],
)
def test_rejects_invalid_inputs(one_bin_inputs, field, value, message):
    if field in one_bin_inputs:
        one_bin_inputs[field] = value
    else:
        one_bin_inputs["mesh_a"][field] = value

    with pytest.raises(ValueError, match=message):
        elastic_dmm(**one_bin_inputs)

def test_reconstruct_mesh_matches_a_cubic_spring_lattice():
    pytest.importorskip("phonopy")
    from phonopy.structure.atoms import PhonopyAtoms
    from phonopy.structure.cells import get_supercell

    lattice_angstrom = 3.5
    spring_ev_angstrom2 = 1.0
    lattice = np.eye(3) * lattice_angstrom
    supercell_matrix = np.eye(3, dtype=int) * 3
    cell = PhonopyAtoms(symbols=["Si"], cell=lattice, scaled_positions=[[0, 0, 0]])
    supercell = get_supercell(cell, supercell_matrix)
    positions = np.rint(supercell.scaled_positions * 3).astype(int)
    offsets = (positions[:, None] - positions[None, :] + 1) % 3 - 1
    distance = np.abs(offsets).sum(axis=-1)
    couplings = 6 * (distance == 0) - (distance == 1).astype(int)
    material = {
        "material_id": "cubic-spring",
        "phonon_task_id": "offline-fixture",
        "structure": {
            "lattice": {"matrix": lattice},
            "sites": [{"abc": [0, 0, 0], "species": [{"element": "Si", "occu": 1.0}]}],
        },
        "supercell_matrix": supercell_matrix,
        "primitive_matrix": np.eye(3),
        "force_constants": spring_ev_angstrom2 * couplings[:, :, None, None] * np.eye(3),
    }

    mesh = reconstruct_mesh(material, [5, 3, 3])

    assert mesh["frequencies_thz"].shape == (45, 3)
    assert mesh["group_velocities_m_s"].shape == (45, 3, 3)
    np.testing.assert_allclose(mesh["q_weights"], np.full(45, 1 / 45))
    np.testing.assert_allclose(mesh["primitive_volume_m3"], (lattice_angstrom * 1e-10)**3, atol=0)

    spring_si = spring_ev_angstrom2 * 1.602176634e-19 / (1e-10)**2
    mass_kg = float(cell.masses[0]) * 1.66053906660e-27
    q = 0.2
    omega = 2 * np.sqrt(spring_si / mass_kg) * np.sin(np.pi * q)
    speed = lattice_angstrom * 1e-10 * np.sqrt(spring_si / mass_kg) * np.cos(np.pi * q)
    for sign in (-1, +1):
        matching = np.all(np.isclose(mesh["qpoints"], [sign * q, 0, 0]), axis=1)
        assert matching.sum() == 1
        np.testing.assert_allclose(mesh["frequencies_thz"][matching][0], omega / (2 * np.pi * 1e12), rtol=1e-5)
        expected_velocity = np.broadcast_to([sign * speed, 0, 0], (3, 3))
        np.testing.assert_allclose(mesh["group_velocities_m_s"][matching][0], expected_velocity, rtol=1e-5, atol=1e-7)
