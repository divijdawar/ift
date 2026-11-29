# Sandell et al. (2020) PMMA stack benchmark

The [Discovered Materials challenge](https://discoveredmaterials.com/grand-challenges/interfacial-heat-transport/)
asks a model to reproduce how Au/PMMA/Si stacks conduct heat as the PMMA
thickness changes, and how nominal 2 nm Ti and Ni adhesion layers change the
combined boundary conductance. At small thickness the boundary resistance
accounts for more of the effective response. At large thickness the PMMA
film resistance dominates.

| Stack ID | Paper stack | Fig. 4 points | Fig. 5 points | Table 2 combined G (MW/m² K) | Table 2 PMMA conductivity (W/m K) |
| --- | --- | ---: | ---: | ---: | ---: |
| `aps` | Au/PMMA/Si | 7 | 6 | 59 | 0.198 |
| `atps` | Au/Ti/PMMA/Si | 6 | 6 | 115 | 0.211 |
| `anps` | Au/Ni/PMMA/Si | 7 | 6 | 139 | 0.212 |

The fit targets and experiment metadata are in
[sandell2020_stacks.json](sandell2020_stacks.json). The conductance values in
Table 2 are in millions of W/(m² K), as specified in the paper's abstract and
conclusion. Its stated total experimental error is 10%. Table 1 reports 84.3 ± 3
nm for Au, 2.4 ± 0.1 nm for Ti, and 2.0 ± 0.1 nm for Ni on the reference samples.
The Si chips have a measured 2.05 nm native oxide. The absolute FDTR sample
temperature is unspecified in the paper.

## Measured curves

[sandell2020_fig4_fig5.csv](sandell2020_fig4_fig5.csv) has one row per physical
stack and film thickness. Figure 4 reports effective conductance
$G_{\mathrm{eff}}(t)$. Figure 5 plots the same thin-film points as effective
conductivity $\kappa_{\mathrm{eff}}(t) = t G_{\mathrm{eff}}(t)$.
For APS, panel 5a supplies the stored values and the duplicate in panel 5b
served as an extraction check. The two 37 nm points appear in Fig. 4. The
APS thickness is stated in the Fig. 2 caption and the ANPS point shares its
horizontal position in Fig. 4.

Both digitized curves use the embedded raster figures on page 6 of the
[archived publisher PDF](https://ddd.uab.cat/pub/artpub/2020/233985/nanomaterials_a2020m4v10n4p670.pdf).
The PDF SHA-256 is
`4d7105af3546655efc6ca284ad22de2654b970d08541a0be6ae13966a8c94314`.
Use the original images at 2432 × 1884 pixels for Fig. 4 and 2074 × 3036 for
Fig. 5. Pixel coordinates below start at the top-left of the image.

| Plot | Thickness calibration in nm | Vertical calibration |
| --- | --- | --- |
| Fig. 4, log–log | x = 1531, 1903.5, 2121, 2274.5 at 10, 20, 30, 40 | y = 399.5, 1293.5 at 100, 10 MW/(m² K) |
| Fig. 5a, linear | x = 439, 813, 1281, 1749 at 1, 5, 10, 15 | y = 70, 1117 at 0.25, 0.05 W/(m K) |
| Fig. 5b, linear | x = 439, 813, 1281, 1749 at 1, 5, 10, 15 | y = 1729, 2750.5 at 0.25, 0.05 W/(m K) |

The extracted coordinates use the square marker centers and the midlines of visible error-bar caps.
The CSV uses the Fig. 5 thicknesses where both figures show the same point.
Figure 4 and Fig. 5 marker values agree within 0.001 W/(m K) after applying
$\kappa_{\mathrm{eff}} = t G_{\mathrm{eff}}$. Blank error bounds indicate
caps that are overplotted or too small to resolve. The figure captions
attribute the bars to the standard deviation of the thermal measurements.
The 10% shaded bands around the Fig. 5 fits represent total experimental
uncertainty. Decimal places in the CSV preserve digitization coordinates.

The dataset is a digitized adaptation of Susanne Sandell et al.,
*Nanomaterials* **10**, 670 (2020), Figures 4–5 and Tables 1–2.
[Article](https://doi.org/10.3390/nano10040670) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Run the evaluator

Run from the repository root.

```sh
python -m benchmarks.sandell2020 inputs
python -m benchmarks.sandell2020 score /tmp/sandell_predictions.json
```

For each stack, supply `g_boundary_w_m2_k` in W/(m² K). If your model
predicts the two PMMA-facing conductances, combine their resistances in
series so that $1/G_{\mathrm{boundary}}=1/G_{\mathrm{top}}+1/G_{\mathrm{bottom}}$.
The bottom term represents the PMMA-to-substrate boundary with the
wafer's native oxide. In the paper's FDTR model the explicit oxide
correction was under 1%.

To predict the thickness curve through the paper's resistance model, also
supply `kappa_pmma_w_m_k` in W/(m K). The evaluator computes
$G_{\mathrm{eff}}(t)=[1/G_{\mathrm{boundary}} + t/\kappa_{\mathrm{PMMA}}]^{-1}$
with $t$ in metres. This example uses synthetic predictions.

```json
{
  "aps": {"g_boundary_w_m2_k": 65000000, "kappa_pmma_w_m_k": 0.20},
  "atps": {"g_boundary_w_m2_k": 105000000, "kappa_pmma_w_m_k": 0.20},
  "anps": {"g_boundary_w_m2_k": 125000000, "kappa_pmma_w_m_k": 0.20}
}
```

A model that predicts the full effective response can supply an array
`g_eff_w_m2_k` in place of `kappa_pmma_w_m_k`, in the thickness order
given by `inputs`. The evaluator converts the same predicted conductance
at each thickness to the Fig. 5 conductivity. Python callers can use
`load_specimens()`, `load_curves()` and `evaluate(predictions)`.

The JSON report gives signed and relative Table 2 boundary errors, coverage of
the 10% experimental band, and separate MAE and MAPE for Figures 4 and 5 under `stacks`. Relative errors are fractions.
The `comparisons` object reports the Ti-to-bare and Ni-to-bare boundary ratios
and whether the predictions preserve Ni > Ti > bare. A zero bare conductance
gives a null predicted ratio. The two curve errors
describe different views of the measurements. Table 2 is scored as
published. A new unweighted fit to the six Fig. 5 markers per stack gives
different boundary estimates. Use the complete study as held-out data.
