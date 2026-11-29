# Chang et al. Cu/TiC/diamond benchmark

Predict the effective conductance between Cu and diamond for each specimen. The challenge target is the prediction for the highly crystalline 10 nm TiC specimen divided by the prediction for the direct Cu/diamond reference, **1.48**. The per-specimen conductance errors are diagnostics. [Challenge specification](https://discoveredmaterials.com/grand-challenges/interfacial-heat-transport/)

| Specimen ID | Stack | Experimental conductance (MW/m² K) |
| --- | --- | ---: |
| `cu_diamond` | Cu / diamond | 63 |
| `cu_tic_10nm_diamond` | Cu / highly crystalline 10 nm TiC / diamond | ≈93 (plotted error bar ≈88–103) |

Figure 27 on page 2261 of Jia and Yang reproduces the Chang et al. plot. The reference line is labeled 63. The coated value and error-bar endpoints were read from the blue 10 nm bar on the logarithmic axis and rounded to the nearest MW/(m² K). The figure gives no error bar for the direct reference. The plotted endpoints have no confidence level assigned here. The published ratio of 1.48 is scored directly. [Reproduced figure](https://d-nb.info/1223359530/34#page=21) · [Original study](https://doi.org/10.1021/acsami.9b08106)

The TDTR measurement temperature, specimen IDs and surface details remain unverified. The dataset uses local specimen IDs and leaves `temperature_k` null. The 873 K value is the TiC deposition temperature. If the model needs a measurement temperature for a provisional run, use the same explicitly documented assumption for both specimens.

## Run from the repository root

```sh
python -m benchmarks.chang_2019 inputs
python -m benchmarks.chang_2019 score predictions.json
```

Run your model on each input and write its conductance in W/(m² K) to `predictions.json`, keyed by specimen ID. The JSON below uses synthetic predictions.

```json
{
  "cu_diamond": 80000000,
  "cu_tic_10nm_diamond": 120000000
}
```

This example scores a ratio of 1.50, an absolute ratio error of 0.02 and a predicted enhancement of 50%. The evaluator also reports the signed ratio error and, for each specimen, the predicted and reference conductance in MW/(m² K), the signed and relative errors, and membership in the published error bar where one is available. Python callers can import `load_specimens()` and `evaluate(predictions_w_m2_k)` from `benchmarks.chang_2019`.

Exclude the Chang measurements and copies of them when fitting a model for this benchmark. An AMM or DMM comparison can use the same scoring interface if it supplies an effective conductance for the coated stack.
