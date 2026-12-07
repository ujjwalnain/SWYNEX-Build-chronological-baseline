# Build chronological baseline

SWYNEX ML Engineer Internship, Task 2. The required deliverable is the executed **[baseline notebook](baseline.ipynb)**. It compares last-value and moving-average forecasts on a chronological holdout using only the supplied synthetic data.

## Reproduce

Use Python 3.10 or newer from this repository's folder. No third-party packages or network access are required.

```sh
python3 baseline.py
python3 run_validation.py
python3 build_notebook.py
```

The notebook contains actual outputs from seven sequentially executed Python cells, including the comparison, forecasts, leakage check, and validation log. `build_notebook.py` executes those cells in one shared namespace, captures their real stdout, and stops on any error. It does not require a Jupyter kernel. A Python Jupyter environment can also open and rerun the notebook.

## Original-to-output workflow

1. Task 2 supplies `practice-data.csv`, `data-dictionary.csv`, and the original validation template, saved as `validation-template-blank.csv`.
2. Begin with `clean-series.csv` from [Task 1](https://github.com/ujjwalnain/SWYNEX-Prepare-time-series), commit `186850a036f563398a8105bae37c95ee4812a7a0`. The new supplied practice file matches Task 1's original input byte for byte. To reconstruct preparation, run `python3 prepare_time_series.py`; it preserves the supplied input and produces the same clean series.
3. Validate dates, required fields, integer non-negative units, binary promotion, and unique SKU/date pairs. Reject internal gaps rather than filling them. Sort dates within each SKU.
4. Split the 54 unique dates at `floor(0.8 * 54) = 43`. All SKUs use one common cutoff. Train on 129 observations from Jan 1 through Feb 12, 2026, and evaluate on 31 observations from Feb 13 through Feb 23. No shuffling or target-based split selection occurs.
5. Fit both baseline levels from training data only. Last-value repeats each SKU's final training value. The moving-average baseline repeats its final seven training days' mean for every holdout date. This is a fixed-origin, frozen-level protocol; held-out actuals never update a forecast.
6. Save `model-levels.csv`, `holdout-predictions.csv`, `baseline-metrics.csv`, and `baseline-summary.json`. Compute both models on the same holdout keys. The summary includes the prepared input's SHA-256 digest.
7. Execute the validation cases and the notebook. The completed `validation-template.csv` records expectations, observed results, pass/fail status, and log evidence.

## Observed comparison

| Model | Held-out observations | MAE (units) | RMSE (units) | Mean error (forecast - actual) |
| --- | ---: | ---: | ---: | ---: |
| Last value | 31 | 4.7097 | 5.8088 | -1.4194 |
| Seven-day moving average | 31 | 4.2212 | 4.9959 | -1.9816 |

The mean has lower pooled MAE and RMSE on this holdout. It does not win every metric for every SKU: SKU-03's MAE is 3.6000 for last-value and 3.6571 for the mean. Overall errors pool the 31 residuals, rather than equally averaging per-SKU error scores.

## Decisions and limitations

The 80% date split and seven-day window are explicit assumptions chosen before comparison. The baselines estimate a constant level. They do not model promotion effects, trend, or seasonality. No hyperparameters were optimized on the holdout. A single small fictional holdout does not establish future performance or a production model choice.

SKU-01 contributes 11 holdout observations; the other two SKUs each contribute 10 because their supplied data end on Feb 22. Those unobserved trailing dates are not created or treated as zero. Missing values, internal date gaps, insufficient training history, and new SKUs without history produce explicit errors.

Units remain unit counts. Dates are ISO daily observations without a time zone. Promotion is retained in the original and prepared data but is not used by these univariate baselines. Mean forecasts can be fractional and are not rounded before scoring.

## Validation

Ten observed cases cover the supplied input, empty input, a zero-length window, a hand-calculated DEMO-01 series, future-value perturbation, insufficient history, a missing file, an invalid split, pooled metric reconciliation, and a SKU appearing only in holdout. The DEMO example is labeled synthetic and separate from the supplied data.

The leakage case changes every held-out actual to 999999 and verifies that all 31 forecast pairs and all three fitted model levels remain unchanged. The hand-calculated case independently checks both forecast formulas and MAE/RMSE calculations.

## Provenance

The practice input and dictionary come from the SWYNEX Task 2 resource links and are labeled fictional practice data in the brief. The clean series continues the approved Task 1 workflow. No external datasets, student/customer records, credentials, or production systems are used.
