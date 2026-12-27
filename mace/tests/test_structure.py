"""Structure loading, segmentation, primitive extraction, and cropping tests."""

import numpy as np
import pytest

from model.structure import (
    AtomStructure,
    crop_interface_window,
    load_structure,
    segment_structure,
    write_extxyz,
)

def _build_fcc111_slab(symbol: str, a: float, n_xy: int, n_layers: int, z_offset: float = 0.0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build orthorhombic fcc(111) planes stacked along z."""
    lx = a / np.sqrt(2.0)
    ly = a * np.sqrt(1.5)
    dz = a / np.sqrt(3.0)
    basis_shifts = [(0.0, 0.0), (0.0, 1.0 / 3.0), (0.0, 2.0 / 3.0)]
    positions = []
    for k in range(n_layers):
        sx, sy = basis_shifts[k % 3]
        z = z_offset + k * dz
        for ix in range(n_xy):
            for iy in range(n_xy):
                for bx, by in ((0.0, 0.0), (0.5, 0.5)):
                    x = ((ix + bx + sx) % n_xy) * lx
                    y = ((iy + by + sy) % n_xy) * ly
                    positions.append([x, y, z])
    return np.array([n_xy * lx, n_xy * ly, n_layers * dz]), np.asarray(positions, dtype=float), [symbol] * len(positions)

def test_extxyz_roundtrip(tmp_path):
    dims, pos, syms = _build_fcc111_slab("Al", 4.05, 2, 3)
    struct = AtomStructure(np.diag(dims), pos, tuple(syms))
    out = write_extxyz(struct, tmp_path / "al.extxyz")
    reloaded = load_structure(out)
    assert reloaded.symbols == struct.symbols
    np.testing.assert_allclose(reloaded.lattice_angstrom, struct.lattice_angstrom, atol=1e-8)
    np.testing.assert_allclose(reloaded.positions_angstrom, struct.positions_angstrom, atol=1e-8)
    assert reloaded.content_hash() == struct.content_hash()

def test_perfect_crystal_preserves_111_orientation_and_has_virtual_interface():
    dims, pos, syms = _build_fcc111_slab("Al", 4.05, 2, 6)
    struct = AtomStructure(np.diag(dims), pos, tuple(syms))
    stack = segment_structure(struct)

    assert stack.is_perfect_crystal is True
    assert len(stack.layers) == 1
    assert len(stack.interfaces) == 1
    assert stack.interfaces[0].is_virtual_self is True
    assert stack.interfaces[0].roughness_m == 0.0
    assert stack.interfaces[0].mismatch_length_m == 0.0

    layer = stack.layers[0]
    assert layer.name == "Al"
    assert layer.is_metal is True
    assert layer.is_crystalline is True
    assert layer.primitive_cell is not None
    assert len(layer.primitive_cell) == 1
    # Verify Cartesian orientation is preserved: original lattice vectors are integer multiples of primitive.
    transform = struct.lattice_angstrom @ np.linalg.inv(layer.primitive_cell.lattice_angstrom)
    np.testing.assert_allclose(transform, np.rint(transform), atol=1e-6)

def test_periodic_sharp_bilayer_has_one_interface_and_extracts_both_primitives():
    # Simple-cubic A|B bilayer with matching in-plane cell (clean periodic supercell, no vacuum).
    a = 3.0
    nx, ny, nz_each = 2, 2, 5
    positions = []
    symbols = []
    for iz in range(2 * nz_each):
        sym = "Al" if iz < nz_each else "Si"
        for ix in range(nx):
            for iy in range(ny):
                positions.append([ix * a, iy * a, iz * a])
                symbols.append(sym)
    latt = np.diag([nx * a, ny * a, 2 * nz_each * a])
    struct = AtomStructure(latt, np.asarray(positions, dtype=float), tuple(symbols))
    stack = segment_structure(struct)

    assert stack.is_perfect_crystal is False
    assert stack.has_vacuum is False
    assert len(stack.layers) == 2
    assert len(stack.interfaces) == 1
    assert len(stack.interlayer_indices) == 0
    assert {layer.name for layer in stack.layers} == {"Al", "Si"}
    assert all(layer.is_crystalline and layer.primitive_cell is not None for layer in stack.layers)
    assert all(len(layer.primitive_cell) == 1 for layer in stack.layers)  # type: ignore[arg-type]
    assert stack.interfaces[0].roughness_m == pytest.approx(0.0, abs=1e-12)
    assert stack.interfaces[0].mismatch_length_m > 0.0

def test_thin_adhesion_bridge_merges_into_single_combined_interface():
    # Vacuum-terminated Au | 3 A Ti bridge | amorphous PMMA | Si stack.
    rng = np.random.default_rng(7)
    lx, ly = 10.0, 10.0
    positions = []
    symbols = []
    # Au lead: 4 planes at z = 2, 4.3, 6.6, 8.9 A
    for z in (2.0, 4.3, 6.6, 8.9):
        for x in (1.5, 4.5, 7.5):
            for y in (1.5, 4.5, 7.5):
                positions.append([x, y, z])
                symbols.append("Au")
    # 3 A Ti adhesion layer: 2 planes at z = 11.2, 13.5 A (thickness ~4.6 A <= 8 A)
    for z in (11.2, 13.5):
        for x in (1.5, 4.5, 7.5):
            for y in (1.5, 4.5, 7.5):
                positions.append([x, y, z])
                symbols.append("Ti")
    # Amorphous PMMA slab: z in [16.0, 32.0] A (C5 H8 O2 stoichiometry)
    pmma_elems = ["C"] * 5 + ["H"] * 8 + ["O"] * 2
    for z_bin in np.linspace(16.5, 31.5, 8):
        for el in pmma_elems:
            positions.append([rng.uniform(0, lx), rng.uniform(0, ly), z_bin + rng.uniform(-0.4, 0.4)])
            symbols.append(el)
    # Si substrate: 4 planes at z = 34.0, 36.5, 39.0, 41.5 A
    for z in (34.0, 36.5, 39.0, 41.5):
        for x in (1.5, 4.5, 7.5):
            for y in (1.5, 4.5, 7.5):
                positions.append([x, y, z])
                symbols.append("Si")
    latt = np.diag([lx, ly, 58.0])  # >15 A vacuum gap
    struct = AtomStructure(latt, np.asarray(positions, dtype=float), tuple(symbols))
    stack = segment_structure(struct)

    assert stack.has_vacuum is True
    names = [layer.name for layer in stack.layers]
    assert names == ["Au", "Ti", "PMMA", "Si"]
    assert stack.layers[1].is_thin_bridge is True
    assert stack.layers[2].is_crystalline is False
    assert stack.layers[2].is_metal is False
    assert stack.layers[2].is_thin_bridge is False

    # Au/Ti/PMMA collapsed into ONE combined interface + PMMA/Si second interface; PMMA is the thick interlayer.
    assert len(stack.interfaces) == 2
    assert stack.interfaces[0].label == "Au/Ti/PMMA"
    assert stack.interfaces[0].bridge_indices.size == 18
    assert stack.interfaces[1].label == "PMMA/Si"
    assert stack.interlayer_indices == (2,)

def test_trilayer_cu_tic_diamond_and_diffuse_intermixed_detection():
    # Vacuum-terminated Cu | 12 A TiC | diamond trilayer.
    a = 3.0
    positions, symbols = [], []
    # Cu (z = 2..11 A)
    for iz in range(4):
        for ix in range(2):
            for iy in range(2):
                positions.append([ix * a, iy * a, 2.0 + iz * a])
                symbols.append("Cu")
    # TiC rocksalt-like (z = 14..26 A, thickness > 8 A)
    for iz in range(5):
        for ix in range(2):
            for iy in range(2):
                positions.append([ix * a, iy * a, 14.0 + iz * a])
                symbols.append("Ti" if (ix + iy + iz) % 2 == 0 else "C")
    # Diamond C (z = 29..38 A)
    for iz in range(4):
        for ix in range(2):
            for iy in range(2):
                positions.append([ix * a, iy * a, 29.0 + iz * a])
                symbols.append("C")
    struct = AtomStructure(np.diag([6.0, 6.0, 56.0]), np.asarray(positions, dtype=float), tuple(symbols))
    stack = segment_structure(struct)

    assert [layer.name for layer in stack.layers] == ["Cu", "TiC", "C"]
    assert stack.layers[1].is_metal is True
    assert stack.layers[1].is_thin_bridge is False
    assert len(stack.interfaces) == 2
    assert stack.interlayer_indices == (1,)

    # Test cropping respects half_width and disables z-PBC.
    window, loc_l, loc_r, loc_b = crop_interface_window(stack, stack.interfaces[0], half_width_angstrom=6.5)
    assert window.pbc == (True, True, False)
    assert loc_l.size > 0 and loc_r.size > 0 and loc_b.size == 0
    assert len(window) < len(struct)

def test_stray_hydrogen_atom_in_ti_bridge_does_not_split_or_crash():
    # Regression for Bug 3: single H atom from PMMA inside 3 A Ti layer must not split Ti into 3 bridges.
    rng = np.random.default_rng(19)
    lx, ly = 10.0, 10.0
    positions, symbols = [], []
    for z in (2.0, 4.3, 6.6, 8.9):
        for x in (1.5, 4.5, 7.5):
            for y in (1.5, 4.5, 7.5):
                positions.append([x, y, z])
                symbols.append("Au")
    # Two Ti planes with a stray H atom sitting right between them at z = 12.35 A!
    for z in (11.2, 13.5):
        for x in (1.5, 4.5, 7.5):
            for y in (1.5, 4.5, 7.5):
                positions.append([x, y, z])
                symbols.append("Ti")
    positions.append([4.5, 4.5, 12.35])
    symbols.append("H")
    # Also add a tiny 3-atom Ni/H cluster at z = 14.7 A to stress-test multi-bridge collapsing!
    for x in (2.0, 5.0, 8.0):
        positions.append([x, 5.0, 14.7])
        symbols.append("Ni")
    pmma_elems = ["C"] * 5 + ["H"] * 8 + ["O"] * 2
    for z_bin in np.linspace(16.8, 31.8, 8):
        for el in pmma_elems:
            positions.append([rng.uniform(0, lx), rng.uniform(0, ly), z_bin + rng.uniform(-0.35, 0.35)])
            symbols.append(el)
    for z in (34.5, 37.0, 39.5, 42.0):
        for x in (1.5, 4.5, 7.5):
            for y in (1.5, 4.5, 7.5):
                positions.append([x, y, z])
                symbols.append("Si")
    struct = AtomStructure(np.diag([lx, ly, 58.0]), np.asarray(positions), tuple(symbols))
    stack = segment_structure(struct)

    non_bridge_ids = {layer.index for layer in stack.layers if not layer.is_thin_bridge}
    for itf in stack.interfaces:
        assert itf.left_layer_index in non_bridge_ids
        assert itf.right_layer_index in non_bridge_ids
    assert len(stack.interfaces) == 2
    assert stack.interfaces[0].bridge_indices.size >= 18

def test_strained_noisy_fcc_cu_and_rocksalt_tic_detected_as_crystalline():
    # Regression for Bug 4: strained/jittered Cu and TiC slabs must yield 1-2 atom primitive cells.
    rng = np.random.default_rng(42)
    a_cu = 3.615
    lx, ly, dz = a_cu / np.sqrt(2.0) * 1.03, a_cu * np.sqrt(1.5) * 0.98, a_cu / np.sqrt(3.0)
    shifts = [(0.0, 0.0), (0.0, 1.0 / 3.0), (0.0, 2.0 / 3.0)]
    positions, symbols = [], []
    # Strained noisy Cu(111) slab
    for k in range(6):
        sx, sy = shifts[k % 3]
        for ix in range(3):
            for iy in range(2):
                for bx, by in ((0.0, 0.0), (0.5, 0.5)):
                    positions.append([((ix + bx + sx) % 3) * lx, ((iy + by + sy) % 2) * ly, 2.0 + k * dz])
                    symbols.append("Cu")
    n_cu = len(positions)
    # Rocksalt TiC slab stacked above Cu
    a_tic = 4.328
    z_base = 2.0 + 6 * dz + 1.8
    for iz in range(5):
        for ix in range(4):
            for iy in range(4):
                positions.append([ix * (3 * lx / 4), iy * (2 * ly / 4), z_base + iz * (a_tic / 2)])
                symbols.append("Ti" if (ix + iy + iz) % 2 == 0 else "C")
    pos_arr = np.asarray(positions) + rng.uniform(-0.07, 0.07, size=(len(positions), 3))
    struct = AtomStructure(np.diag([3 * lx, 2 * ly, z_base + 5 * (a_tic / 2) + 15.0]), pos_arr, tuple(symbols))
    stack = segment_structure(struct)

    assert len(stack.layers) == 2
    cu_layer, tic_layer = stack.layers[0], stack.layers[1]
    assert cu_layer.name == "Cu" and cu_layer.is_crystalline is True
    assert cu_layer.primitive_cell is not None and len(cu_layer.primitive_cell) == 1
    assert tic_layer.name == "TiC" and tic_layer.is_crystalline is True
    assert tic_layer.primitive_cell is not None and len(tic_layer.primitive_cell) == 2
    assert n_cu == cu_layer.atom_indices.size

def test_default_transport_axis_is_c_even_when_a_axis_is_longer():
    # Regression for Bug 7: perfect crystal with L_a > L_c must still use c-axis (axis=2).
    a = 4.05
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]) * a
    positions = np.vstack([basis + np.array([ix * a, 0.0, 0.0]) for ix in range(4)])
    struct = AtomStructure(np.diag([4 * a, a, a]), positions, ("Al",) * len(positions))
    stack = segment_structure(struct)
    assert stack.axis == 2
    np.testing.assert_allclose(stack.normal, [0.0, 0.0, 1.0], atol=1e-12)

def test_repeating_si_ge_si_cell_preserves_both_interfaces():
    # Regression for Bug 8: periodic Si/Ge/Si cell without vacuum must keep 2 interfaces and 1 Ge interlayer.
    a = 3.0
    positions, symbols = [], []
    for iz in range(12):
        sym = "Ge" if 4 <= iz < 8 else "Si"
        for ix in range(2):
            for iy in range(2):
                positions.append([ix * a, iy * a, iz * a])
                symbols.append(sym)
    struct = AtomStructure(np.diag([2 * a, 2 * a, 12 * a]), np.asarray(positions), tuple(symbols))
    stack = segment_structure(struct)

    assert stack.has_vacuum is False
    assert [layer.name for layer in stack.layers] == ["Si", "Ge", "Si"]
    assert len(stack.interfaces) == 2
    assert [itf.label for itf in stack.interfaces] == ["Si/Ge", "Ge/Si"]
    assert stack.interlayer_indices == (1,)

def test_diamond_111_bilayer_not_double_counted_in_roughness_or_spacing():
    # Regression: atomically flat diamond Si(111) (0.78 A bilayer sub-spacing) must report
    # zero geometric roughness and single-plane lateral spacing (not sqrt(2)-shrunk double plane).
    a_al = 4.05
    dims_al, pos_al, syms_al = _build_fcc111_slab("Al", a_al, 4, 4, z_offset=2.0)
    # Build atomically sharp diamond Si(111) bilayers (3x3 lateral grid matching 4x4 Al cell)
    # with intra-bilayer spacing 0.784 A and inter-bilayer spacing 2.352 A.
    lx, ly = dims_al[0], dims_al[1]
    z0 = float(pos_al[:, 2].max()) + 2.3
    pos_si: list[list[float]] = []
    for k in range(4):
        z_a = z0 + k * 3.136
        z_b = z_a + 0.784
        for ix in range(3):
            for iy in range(3):
                for bx, by in ((0.0, 0.0), (0.5, 0.5)):
                    x = ((ix + bx) / 3.0) * lx
                    y = ((iy + by) / 3.0) * ly
                    pos_si.append([x, y, z_a])
                    pos_si.append([x, y, z_b])
    all_pos = np.vstack([pos_al, np.asarray(pos_si, dtype=float)])
    all_syms = tuple(syms_al + ["Si"] * len(pos_si))
    struct = AtomStructure(np.diag([lx, ly, float(all_pos[:, 2].max()) + 16.0]), all_pos, all_syms)
    stack = segment_structure(struct)
    assert len(stack.interfaces) == 1
    itf = stack.interfaces[0]
    assert itf.roughness_m == pytest.approx(0.0, abs=1e-12)
    # Single-plane Si(111) has 18 atoms vs Al(111) 32 atoms -> |d_Si - d_Al| ~ 0.9 A -> eta_mismatch > 0.35 A.
    assert itf.mismatch_length_m * 1e10 > 0.35

def test_2d_height_field_measures_large_step_roughness_without_artificial_cap():
    # Regression for Issue D: genuinely stepped interface (3.0 A terrace step) must NOT be capped at 0.318 A.
    a = 3.0
    nx, ny = 8, 8
    positions, symbols = [], []
    for ix in range(nx):
        # Left half ends at iz=3 (z=9 A); right half ends at iz=4 (z=12 A) -> 3.0 A terrace step!
        z_top_al = 4 if ix < nx // 2 else 5
        for iy in range(ny):
            for iz in range(10):
                positions.append([ix * a, iy * a, 2.0 + iz * a])
                symbols.append("Al" if iz < z_top_al else "Si")
    struct = AtomStructure(np.diag([nx * a, ny * a, 46.0]), np.asarray(positions, dtype=float), tuple(symbols))
    stack = segment_structure(struct)
    assert len(stack.interfaces) == 1
    eta_geom_a = stack.interfaces[0].roughness_m * 1e10
    # True RMS of a 3.0 A half-area step on each side is ~1.5 A -> combined ~2.1 A (well above old 0.318 A cap).
    assert eta_geom_a > 1.2

def test_alternating_tic_111_planes_do_not_absorb_adjacent_diamond_carbon():
    # Regression for Issue D: alternating Ti,C,Ti,C planes followed by pure C,C,C,C diamond planes
    # must segment into 2 layers ["TiC", "C"], never swallowing diamond into TiC.
    a = 3.0
    positions, symbols = [], []
    plane_species = ["Ti", "C", "Ti", "C", "Ti", "C", "C", "C", "C", "C"]
    for iz, sym in enumerate(plane_species):
        for ix in range(2):
            for iy in range(2):
                positions.append([ix * a, iy * a, 2.0 + iz * 2.1])
                symbols.append(sym)
    struct = AtomStructure(np.diag([2 * a, 2 * a, 40.0]), np.asarray(positions, dtype=float), tuple(symbols))
    stack = segment_structure(struct)
    assert [layer.name for layer in stack.layers] == ["TiC", "C"]
    assert len(stack.interfaces) == 1
    assert stack.interfaces[0].label == "TiC/C"

def test_single_amorphous_region_not_labeled_perfect_crystal():
    # Regression for Issue D: disordered single-phase slab must report is_perfect_crystal=False.
    rng = np.random.default_rng(11)
    pmma_syms = ("C",) * 15 + ("H",) * 24 + ("O",) * 6
    pos = rng.uniform(0.0, 9.0, size=(len(pmma_syms), 3))
    struct = AtomStructure(np.diag([9.0, 9.0, 9.0]), pos, pmma_syms)
    stack = segment_structure(struct)
    assert len(stack.layers) == 1
    assert stack.layers[0].is_crystalline is False
    assert stack.is_perfect_crystal is False

def test_polymer_covalent_surface_groups_merge_into_pmma_and_preserve_disconnected_graphene():
    # Regression: protruding polymer -H / -CH3 groups must attach to PMMA by covalent connectivity
    # (never creating fake H adhesion bridges), trace boundary Ti/H swaps must be cleaned up, and
    # a physically disconnected carbon/graphene layer across a 3.3 A vdW gap must stay separate.
    lx, ly = 12.0, 12.0
    positions: list[list[float]] = []
    symbols: list[str] = []

    # 1) Si lead (z = 2.0 .. 11.0 A)
    for iz in range(4):
        for ix in range(4):
            for iy in range(4):
                positions.append([ix * 3.0, iy * 3.0, 2.0 + iz * 3.0])
                symbols.append("Si")

    # 2) Protruding polymer H layer (z = 13.6 A) covalently bonded (1.09 A) to PMMA C atoms at z = 14.69 A
    for ix in range(4):
        for iy in range(4):
            positions.append([ix * 3.0 + 0.5, iy * 3.0 + 0.5, 13.6])
            symbols.append("H")

    # 3) PMMA interior (z = 14.69 .. 23.0 A) with stoichiometry ~C5H8O2
    for iz in range(4):
        z_c = 14.69 + iz * 2.5
        for ix in range(4):
            for iy in range(4):
                x0, y0 = ix * 3.0 + 0.5, iy * 3.0 + 0.5
                positions.append([x0, y0, z_c])
                symbols.append("C")
                positions.append([x0 + 1.0, y0, z_c + 0.4])
                symbols.append("H")
                if (ix + iy) % 2 == 0:
                    positions.append([x0, y0 + 1.2, z_c + 0.2])
                    symbols.append("O")
                else:
                    positions.append([x0, y0 + 1.0, z_c + 0.5])
                    symbols.append("H")
    # Stray Ti atom overlapping the top of PMMA + stray covalently-bonded H overlapping Ti
    positions.append([1.0, 1.0, 23.1])
    symbols.append("Ti")
    positions.append([0.5, 0.5, 23.25])
    symbols.append("H")

    # 4) Thin Ti adhesion bridge (z = 24.5 .. 27.5 A)
    for iz in range(2):
        for ix in range(4):
            for iy in range(4):
                positions.append([ix * 3.0, iy * 3.0, 24.5 + iz * 2.4])
                symbols.append("Ti")
    # Add 1 stray H inside the Ti z-band covalently bonded (1.09 A) to PMMA C at z=22.19? Put C at 23.6 to bond.
    positions.append([2.0, 2.0, 23.6])
    symbols.append("C")
    positions.append([2.0, 2.0, 24.65])
    symbols.append("H")

    # 5) Au lead (z = 29.8 .. 38.8 A)
    for iz in range(4):
        for ix in range(4):
            for iy in range(4):
                positions.append([ix * 3.0, iy * 3.0, 29.8 + iz * 2.8])
                symbols.append("Au")

    struct = AtomStructure(np.diag([lx, ly, 55.0]), np.asarray(positions, dtype=float), tuple(symbols))
    stack = segment_structure(struct)

    assert [ly_spec.name for ly_spec in stack.layers] == ["Si", "PMMA", "Ti", "Au"]
    assert stack.layers[1].is_thin_bridge is False
    assert stack.layers[2].is_thin_bridge is True
    assert [itf.label for itf in stack.interfaces] == ["Si/PMMA", "PMMA/Ti/Au"]
    assert stack.interfaces[0].bridge_indices.size == 0
    assert stack.interfaces[1].bridge_indices.size == 33  # 32 Ti + 1 reassigned stray Ti

    # Disconnected carbon/graphene layer across a 3.3 A vdW gap from PMMA must NOT be swallowed into PMMA.
    g_pos: list[list[float]] = []
    g_syms: list[str] = []
    for iz in range(3):
        for ix in range(4):
            for iy in range(4):
                g_pos.append([ix * 3.0, iy * 3.0, 2.0 + iz * 3.0])
                g_syms.append("Si")
    # Disconnected carbon sheet at z = 11.5 A, separated by 3.3 A from PMMA starting at z = 14.8 A.
    for ix in range(4):
        for iy in range(4):
            g_pos.append([ix * 3.0, iy * 3.0, 11.5])
            g_syms.append("C")
    for iz in range(4):
        z_c = 14.8 + iz * 2.4
        for ix in range(4):
            for iy in range(4):
                g_pos.append([ix * 3.0, iy * 3.0, z_c])
                g_syms.append("C")
                g_pos.append([ix * 3.0 + 1.0, iy * 3.0, z_c + 0.3])
                g_syms.append("H")
                g_pos.append([ix * 3.0, iy * 3.0 + 1.0, z_c + 0.4])
                g_syms.append("H")
                if (ix + iy) % 2 == 0:
                    g_pos.append([ix * 3.0 + 1.1, iy * 3.0 + 1.1, z_c + 0.2])
                    g_syms.append("O")
    for iz in range(3):
        for ix in range(4):
            for iy in range(4):
                g_pos.append([ix * 3.0, iy * 3.0, 26.5 + iz * 2.8])
                g_syms.append("Au")
    g_struct = AtomStructure(np.diag([lx, ly, 45.0]), np.asarray(g_pos, dtype=float), tuple(g_syms))
    g_stack = segment_structure(g_struct)
    assert [ly_spec.name for ly_spec in g_stack.layers] == ["Si", "C", "PMMA", "Au"]
    assert g_stack.interfaces[0].label == "Si/C/PMMA"
