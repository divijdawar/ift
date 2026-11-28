from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import convergence

KEY_A = ("mp-a", "phonon-a")
KEY_B = ("mp-b", "phonon-b")
COARSE = (12, 12, 12)
FINE = (24, 24, 24)

@pytest.mark.parametrize(
    "coarse_scale,frequencies_b,status,expected_mesh_change",
    [
        pytest.param(1.0, [0.04, 0.19], "converged", 0.0, id="stable"),
        pytest.param(0.5, [0.04, 0.19], "unconverged", 0.5, id="mesh-sensitive"),
        pytest.param(1.0, [0.04, 0.21], "unconverged", 0.0, id="bin-sensitive"),
        pytest.param(1.0, [0.55, 0.85], "zero_conductance", 0.0, id="no-overlap"),
    ],
)
def test_dmm_convergence_uses_both_residuals_and_shared_meshes(
    coarse_scale, frequencies_b, status, expected_mesh_change
):
    def build_mesh(material, shape):
        is_a = material == KEY_A
        scale = coarse_scale if shape == COARSE else 1.0
        return {
            "frequencies_thz": [[0.04, 0.19] if is_a else frequencies_b],
            "group_velocities_m_s": np.array([[[3000.0, 0.0, 0.0], [3000.0, 0.0, 0.0]]]) * (scale if is_a else -scale),
            "q_weights": [1.0],
            "primitive_volume_m3": 1e-29,
        }

    load = Mock(side_effect=build_mesh)
    report = convergence.dmm_convergence(
        KEY_A,
        KEY_B,
        load_mesh=load,
        meshes=[COARSE, FINE],
        bin_widths_thz=[0.1, 0.3],
        temperatures_k=[80, 300],
        normal_a=[1, 0, 0],
        normal_b=[-1, 0, 0],
    )

    assert [call.args for call in load.call_args_list] == [(KEY_A, COARSE), (KEY_B, COARSE), (KEY_A, FINE), (KEY_B, FINE)]
    assert report["status"] == status
    assert report["converged"] == (status == "converged")
    assert report["material_a"] == {"material_id": "mp-a", "phonon_task_id": "phonon-a"}
    assert np.asarray(report["runs"][-1]["g_w_m2_k"]).shape == (2, 2)
    np.testing.assert_allclose(report["mesh_relative_change"], expected_mesh_change, atol=1e-12)
    if frequencies_b == [0.04, 0.21]:
        assert min(report["bin_width_relative_spread"]) > report["rtol"]

def test_bulk_mesh_cache_reuses_material_across_pairs(monkeypatch):
    material_a = {"material_id": "mp-a", "phonon_task_id": "phonon-a"}
    material_b = {"material_id": "mp-b", "phonon_task_id": "phonon-b"}
    material_c = {"material_id": "mp-c", "phonon_task_id": "phonon-c"}
    reconstruct = Mock(side_effect=lambda material, shape: {"material": material, "mesh_numbers": shape})
    monkeypatch.setattr(convergence, "reconstruct_mesh", reconstruct)
    load = convergence.cached_bulk_mesh_loader([material_a, material_b, material_c])

    first = load(KEY_A, FINE)
    load(KEY_B, FINE)
    assert load(KEY_A, FINE) is first
    load(("mp-c", "phonon-c"), FINE)

    assert [call.args for call in reconstruct.call_args_list] == [
        (material_a, list(FINE)), (material_b, list(FINE)), (material_c, list(FINE))
    ]
