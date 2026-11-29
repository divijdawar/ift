# Interfacial Heat Transport (IFT)

IFT is a Python project for predicting phonon-mediated thermal boundary conductance at solid–solid interfaces.

## Problem and challenge

When heat crosses the boundary between two solids, some phonons transmit and others reflect. The boundary can sustain a temperature drop even when both materials conduct heat well, which makes interfaces important to chip cooling. The acoustic and diffuse mismatch models use bulk properties to estimate this resistance. Their predictions can miss effects such as inelastic phonon scattering and changes in interfacial bonding.

The Discovered Materials Grand Challenge asks for a computationally tractable model that predicts thermal boundary conductance `G(T)` and its reciprocal resistance `R_K(T) = 1/G(T)` across different interfaces using a single transferable method. The published benchmarks cover the temperature dependence of Al/Si and Al/GaN, the conductance enhancement from a TiC interlayer in Cu/diamond, and the effect of Ti or Ni adhesion layers in Au/PMMA/Si stacks. The challenge also tests whether the model improves on both mismatch models for unseen interfaces. [Challenge overview](https://discoveredmaterials.com/grand-challenges/interfacial-heat-transport/)

## Benchmarks

### AMM and DMM baselines

- **Acoustic mismatch model (AMM).** Treats the two solids as isotropic elastic media. It uses their densities and sound speeds to compute specular phonon transmission and longitudinal–transverse mode conversion at a bonded interface. [Implementation](benchmarks/amm.py)
- **Diffuse mismatch model (DMM).** Assumes phonons scatter diffusely at the interface while conserving frequency. It estimates transmission from the two solids' incident phonon fluxes in each frequency bin, using full phonon dispersions and group velocities. [Implementation](benchmarks/dmm.py)

Run from the repository root with `uv` and set `MP_API_KEY` in `.env`. Both examples use Si (`mp-149`) and wurtzite GaN (`mp-804`) and print conductance `G` in MW/(m² K) and resistance `R_K` in m² K/W at the requested temperatures.

**AMM** uses a shared acoustic frequency cutoff. Pass `--cutoff-thz` to override the default.

```sh
uv run --env-file .env --extra mp python -m benchmarks.amm mp-149 mp-804 \
  --temperatures 80 300 700
```

**DMM** reconstructs phonon meshes from Materials Project Pheasy data. Each normal is a Cartesian vector pointing toward the interface in its material's mesh frame. The normals below are illustrative. Use `--task-a` or `--task-b` to select a phonon task when a material has multiple records.

```sh
uv run --env-file .env --extra mp --extra phonons python -m benchmarks.dmm mp-149 mp-804 \
  --normal-a 1 1 1 --normal-b 0 0 -1 \
  --mesh 24 24 24 --bin-width 0.1 --temperatures 80 300 700
```

For DMM, check sensitivity to mesh resolution and frequency bin width before using the result for comparison. The convergence command reports both checks as JSON.

```sh
uv run --env-file .env --extra mp --extra phonons python -m benchmarks.convergence mp-149 mp-804 \
  --normal-a 1 1 1 --normal-b 0 0 -1 \
  --mesh 24 24 24 --mesh 36 36 36 --bin-widths 0.05 0.1 --temperatures 80 300 700
```

### Literature datasets

- [Li et al. sharp metal/semiconductor temperature sweeps](benchmarks/data/li2022_fig1.md)
- [Chang et al. Cu/TiC/diamond dataset and evaluator](benchmarks/data/chang_2019.md)
- [Sandell et al. PMMA thickness and adhesion-layer benchmark](benchmarks/data/sandell2020.md)

Supply conductance predictions in W/(m² K). The reports give conductance scores in MW/(m² K), with relative errors expressed as fractions. Invalid prediction data exit with status 1.
