"""Check full-dispersion DMM mesh and bin-width convergence for an interface."""

import argparse
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
import json
import os
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from benchmarks.dmm import _checked_normal, _checked_temperatures, elastic_dmm, fetch_material_phonons, reconstruct_mesh

MaterialKey = tuple[str, str]
MeshShape = tuple[int, int, int]
MeshLoader = Callable[[MaterialKey, MeshShape], dict[str, Any]]

def cached_bulk_mesh_loader(materials: Iterable[dict[str, Any]], *, maxsize: int = 2) -> MeshLoader:
    """Create a bounded loader reusable across interface pairs and orientations."""
    records = {(material["material_id"], material["phonon_task_id"]): material for material in materials}

    @lru_cache(maxsize=maxsize)
    def load(material: MaterialKey, mesh: MeshShape) -> dict[str, Any]:
        return reconstruct_mesh(records[material], list(mesh))

    return load

def _mesh_shapes(meshes: Sequence[Sequence[int]]) -> list[MeshShape]:
    shapes = [tuple(shape) for shape in meshes]
    if len(shapes) < 2 or any(
        len(shape) != 3
        or any(isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1 for size in shape)
        for shape in shapes
    ):
        raise ValueError("Provide at least two meshes with three positive integer dimensions each.")
    for coarse, fine in zip(shapes, shapes[1:]):
        if coarse == fine or any(new < old for old, new in zip(coarse, fine, strict=True)):
            raise ValueError("Each mesh must refine the preceding mesh in at least one direction without coarsening another.")
    return shapes

def _sweep_inputs(
    meshes: Sequence[Sequence[int]],
    bin_widths_thz: ArrayLike,
    temperatures_k: ArrayLike,
    normal_a: ArrayLike,
    normal_b: ArrayLike,
    rtol: float,
) -> tuple[list[MeshShape], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shapes = _mesh_shapes(meshes)
    widths = np.asarray(bin_widths_thz, dtype=float)
    if (
        widths.ndim != 1 or widths.size < 2 or np.unique(widths).size != widths.size
        or not np.isfinite(widths).all() or np.any(widths <= 0)
    ):
        raise ValueError("Provide at least two distinct, finite, positive bin widths in THz.")
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("Relative tolerance must lie strictly between zero and one.")

    temperatures = _checked_temperatures(temperatures_k)
    direction_a = _checked_normal(normal_a, "Interface normal A")
    direction_b = _checked_normal(normal_b, "Interface normal B")
    return shapes, widths, temperatures, direction_a, direction_b

def dmm_convergence(
    material_a: MaterialKey,
    material_b: MaterialKey,
    *,
    load_mesh: MeshLoader,
    meshes: Sequence[Sequence[int]],
    bin_widths_thz: ArrayLike,
    temperatures_k: ArrayLike,
    normal_a: ArrayLike,
    normal_b: ArrayLike,
    rtol: float = 0.02,
) -> dict[str, Any]:
    """Compare the last two meshes at every width and bin spread on the finest mesh.

    Each residual is scaled by the larger conductance at that temperature.
    Each run stores conductance indexed by bin width, then temperature.
    A zero on the finest mesh leaves convergence unresolved.
    """
    shapes, widths, temperatures, direction_a, direction_b = _sweep_inputs(
        meshes, bin_widths_thz, temperatures_k, normal_a, normal_b, rtol,
    )
    runs = []
    for shape in shapes:
        mesh_a, mesh_b = load_mesh(material_a, shape), load_mesh(material_b, shape)
        conductances = np.array([
            elastic_dmm(mesh_a, mesh_b, direction_a, direction_b, temperatures, width)["g_w_m2_k"]
            for width in widths
        ])
        if not np.isfinite(conductances).all():
            raise ValueError(f"DMM returned non-finite conductance at mesh {shape}.")
        runs.append({"mesh_numbers": [int(size) for size in shape], "g_w_m2_k": conductances.tolist()})
        del mesh_a, mesh_b

    coarse, fine = (np.asarray(run["g_w_m2_k"]) for run in runs[-2:])
    mesh_scale = np.maximum(coarse, fine)
    mesh_change = np.divide(np.abs(fine - coarse), mesh_scale, out=np.zeros_like(fine), where=mesh_scale > 0).max(axis=0)
    width_scale = fine.max(axis=0)
    width_spread = np.divide(
        width_scale - fine.min(axis=0), width_scale, out=np.zeros_like(width_scale), where=width_scale > 0
    )
    if np.any(fine <= 0):
        status = "zero_conductance"
    elif np.all(mesh_change <= rtol) and np.all(width_spread <= rtol):
        status = "converged"
    else:
        status = "unconverged"

    return {
        "material_a": {"material_id": material_a[0], "phonon_task_id": material_a[1]},
        "material_b": {"material_id": material_b[0], "phonon_task_id": material_b[1]},
        "normal_a": direction_a.tolist(),
        "normal_b": direction_b.tolist(),
        "temperatures_k": temperatures.tolist(),
        "bin_widths_thz": widths.tolist(),
        "rtol": float(rtol),
        "runs": runs,
        "mesh_relative_change": mesh_change.tolist(),
        "bin_width_relative_spread": width_spread.tolist(),
        "converged": status == "converged",
        "status": status,
    }

def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Report DMM convergence across meshes and frequency bin widths as JSON.")
    parser.add_argument("material_a", help="Materials Project ID of the first solid")
    parser.add_argument("material_b", help="Materials Project ID of the second solid")
    parser.add_argument("--task-a", help="Pheasy phonon task ID for the first solid")
    parser.add_argument("--task-b", help="Pheasy phonon task ID for the second solid")
    parser.add_argument("--normal-a", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--normal-b", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--mesh", type=int, nargs=3, action="append", required=True, metavar=("NX", "NY", "NZ"),
        help="Repeat for at least two progressively finer meshes",
    )
    parser.add_argument("--bin-widths", type=float, nargs="+", required=True, metavar="THZ")
    parser.add_argument("--temperatures", type=float, nargs="+", required=True, metavar="K")
    parser.add_argument("--rtol", type=float, default=0.02, help="Relative tolerance (default: 0.02)")
    args = parser.parse_args(argv)
    try:
        _sweep_inputs(args.mesh, args.bin_widths, args.temperatures, args.normal_a, args.normal_b, args.rtol)
    except ValueError as error:
        parser.error(str(error))

    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        parser.error("Set MP_API_KEY to your Materials Project API key.")
    try:
        from mp_api.client import MPRester
        from mp_api.client.core.exceptions import MPRestError
    except ModuleNotFoundError as error:
        if error.name != "mp_api":
            raise
        parser.error("Install the Materials Project client using uv sync --extra mp.")

    try:
        request_a, request_b = (args.material_a, args.task_a), (args.material_b, args.task_b)
        with MPRester(api_key=api_key, use_document_model=False, mute_progress_bars=True) as mpr:
            materials = {request: fetch_material_phonons(mpr, *request) for request in dict.fromkeys((request_a, request_b))}
        key_a, key_b = (
            (materials[request]["material_id"], materials[request]["phonon_task_id"]) for request in (request_a, request_b)
        )
        report = dmm_convergence(
            key_a,
            key_b,
            load_mesh=cached_bulk_mesh_loader(materials.values()),
            meshes=args.mesh,
            bin_widths_thz=args.bin_widths,
            temperatures_k=args.temperatures,
            normal_a=args.normal_a,
            normal_b=args.normal_b,
            rtol=args.rtol,
        )
    except ModuleNotFoundError as error:
        if error.name != "phonopy":
            raise
        parser.error("Install Phonopy using uv sync --extra phonons.")
    except (MPRestError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return report

if __name__ == "__main__":
    raise SystemExit(0 if main()["converged"] else 1)
