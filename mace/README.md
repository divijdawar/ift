# MACE + Physics Interfacial Heat Transport Simulator (`mace/`)

This folder implements the hybrid ML-force + physics-transport simulator for the [Discovered Materials Interfacial Heat Transport Grand Challenge](https://discoveredmaterials.com/grand-challenges/interfacial-heat-transport/).

MACE-MPA-0 + D3(BJ) performs **one job**: predicting interatomic forces. Everything downstream—bulk phonons, amorphous elasticity, excess interfacial stiffness, symmetric elastic/inelastic transmission, bulk metal electron–phonon coupling, and multilayer series composition—is transport physics governed by **three universal dimensionless constants** (`c_eta`, `c_k`, `alpha_inel`).

## Layout

Note that `mace/` intentionally has **no `__init__.py`** so it never shadows the installed `mace` (`mace-torch`) Python package.

- `predict.py` — Challenge entrypoint `predict(cif_path, temperatures, context) -> list[float]` (conductances in MW/(m² K)), `predict_detailed(...)` for full diagnostics, and CLI (`allow_fallback=False` and `transport_axis=2` by default; honors `context["left_cif"]` / `context["right_cif"]`).
- `smoke_test.py` — Step 0 de-risk script verifying bulk phonons, interfacial $K_\perp / K_\parallel$, $f_K$, crop-radius convergence, and full-slab timing.
- `model/params.py` — `UniversalParams` (`c_eta`, `c_k`, `alpha_inel`) with validation and JSON I/O.
- `model/structure.py` — CIF/POSCAR/extxyz loader, layer/interface segmentation, 0-interface perfect crystal detection, thin $\le 8\text{ \AA}$ adhesion bridge collapsing (`Au/(Ti|Ni)/PMMA`), orientation-preserving `spglib` primitive cell extraction, $\eta_{\text{geom}}$ & $\eta_{\text{mismatch}}$, and window cropping.
- `model/forces.py` — `ForceEngine` protocol, `MaceForceEngine` (MACE-MPA-0 + D3-BJ, offline `.model` weight path support), `HarmonicSpringEngine` & `ReferenceBondSpringEngine` (fast offline tests), Phonopy ir-BZ + exact Laue-group star expansion, volume-preserving amorphous strain elasticity, central-difference rigid-shift $K_\perp, K_\parallel$ (with exact 3-block static condensation for thin bridges), and `FeatureCache`.
- `model/transport.py` — Symmetric flux mixing ($M_{\text{smooth}} / M_{\text{DMM}}$ reusing `benchmarks/amm.py`), mismatch-aware Ziman $p(\omega)$, excess-compliance flux-weighted Prasher $B(\omega)$, 3-phonon-capped ($2\omega_{\max,\text{soft}}$) bond-coupled Debye-scaled inelastic conductance, bulk metal $G_{ep}(T)$, and series stack composer.
- `model/calibrate.py` — Whole-material leave-one-group-out cross-validation (`lomo_cross_validate`) with log-space Huber loss.

## Running MACE (CPU or GPU / A100)

Install the MLIP runtime dependencies into your environment (or Docker container):

```sh
uv pip install mace-torch ase torch-dftd
```

For offline Docker containers, point `IFT_MACE_MODEL` (or `--model`) to the bundled MACE-MPA-0 `.model` checkpoint file.

### Step 0 Smoke Test

Verify the pipeline immediately offline with the built-in spring engine:

```sh
uv run python mace/smoke_test.py --engine spring --mesh 6 6 6
```

Run the real MACE-MPA-0 + D3(BJ) de-risk check on your public interface CIFs:

```sh
uv run python mace/smoke_test.py path/to/cu_diamond.cif path/to/al_si.cif path/to/au_ti_pmma.cif \
  --engine mace --model medium-mpa-0 --crop-radii 12 18 24 full
```

### Predicting on a Structure File

```sh
uv run python mace/predict.py path/to/interface.cif --temperatures 80 300 700 --cache-dir .mace_cache
```

Or in Python (matching the challenge harness signature):

```python
from predict import predict

g_mw_m2_k = predict(
    "path/to/interface.cif",
    [80.0, 300.0, 700.0],
    context={"left_cif": "path/to/left.cif", "right_cif": "path/to/right.cif", "cache_dir": ".mace_cache"},
)
print(g_mw_m2_k)  # plain list[float] in MW/(m^2 K)
```

## Tests

```sh
uv run pytest -v
```
