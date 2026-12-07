"""Execute authored notebook cells and save their actual stdout in an ipynb file.

This standard-library runner uses one shared Python namespace. It stops on the
first error. Jupyter is optional for viewing or rerunning the resulting notebook.
"""
import contextlib
import io
import json
import os
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    cells = []

    def markdown(text):
        cells.append(dict(cell_type="markdown", metadata={}, source=text.strip() + "\n"))

    def code(text):
        cells.append(dict(cell_type="code", metadata={}, source=text.strip() + "\n", execution_count=None, outputs=[]))

    markdown("""
# Build chronological baseline

SWYNEX ML Engineer Internship, Task 2. Compare last-value and seven-day moving-average baselines on the supplied **synthetic** demand data. All tables below are actual outputs from the accompanying Python code.

This continues Task 1's clean series. The Task 2 practice input was checked against Task 1's original input and is identical. No external data, credentials, or real customer records are used.
""")
    code("""
import csv
import hashlib
import json
from pathlib import Path
from baseline import build_baselines, read_prepared, run

rows = read_prepared(Path("clean-series.csv"))
print(f"Prepared observations: {len(rows)}")
print("SKUs:", ", ".join(sorted({row["sku"] for row in rows})))
print("Prepared-input SHA-256:", hashlib.sha256(Path("clean-series.csv").read_bytes()).hexdigest())
print("Raw-input SHA-256:", hashlib.sha256(Path("practice-data.csv").read_bytes()).hexdigest())
""")
    markdown("""
## Chronological protocol

Sort unique calendar dates and reserve the last 20% for a holdout. The split uses the first `floor(0.8 * 54) = 43` dates for training and the remaining 11 dates for evaluation. One common cutoff applies to every SKU. No rows are shuffled.

Both forecasts originate at the end of training. Last-value repeats the SKU's final training demand. Moving-average repeats the mean of its final seven training days. This mean is frozen across the holdout. No held-out actual, promotion, or other future value updates either forecast. The window and split are declared in advance, rather than tuned on this holdout.
""")
    code("""
predictions, report, levels = run()
print(f"Training: {report['train_start']} to {report['train_end']} ({report['train_dates']} dates, {report['train_rows']} rows)")
print(f"Holdout:  {report['holdout_start']} to {report['holdout_end']} ({report['holdout_dates']} dates, {report['holdout_rows']} rows)")
assert report["train_end"] < report["holdout_start"]
print("No overlapping train/holdout dates:", True)
""")
    code("""
print(f"{'SKU':<9} {'Last train date':<17} {'Train rows':>10} {'Last value':>12} {'7-day mean':>12}")
for row in levels:
    print(f"{row['sku']:<9} {row['last_training_date']:<17} {row['training_observations']:>10} {row['last_value']:>12.3f} {row['moving_average']:>12.3f}")
""")
    markdown("""
## Compare the same held-out observations

MAE is the mean absolute forecast error. RMSE is the square root of the mean squared error. Both are in demand units; lower is better. Mean error is forecast minus actual, so a negative number indicates underforecasting. Overall metrics pool all 31 residuals instead of averaging per-SKU RMSEs.
""")
    code("""
print(f"{'Model':<18} {'SKU':<8} {'n':>4} {'MAE':>10} {'RMSE':>10} {'Mean error':>12}")
for model, results in report["metrics"].items():
    for sku, metric in [("ALL", results["overall"]), *results["by_sku"].items()]:
        print(f"{model:<18} {sku:<8} {metric['n']:>4} {metric['mae_units']:>10.4f} {metric['rmse_units']:>10.4f} {metric['mean_error_units']:>12.4f}")
""")
    code("""
print("First six holdout forecasts:")
print(json.dumps(predictions[:6], indent=2))
print("Final observed holdout row:")
print(json.dumps(predictions[-1], indent=2))
""")
    markdown("""
## Check future-value independence

Replace every held-out demand value by 999999. The forecast dates and fitted baseline levels must stay unchanged. Only the evaluation actuals and resulting error measures can change.
""")
    code("""
changed_rows = [dict(row, units="999999") if row["date"] >= report["holdout_start"] else row for row in rows]
changed_predictions, _, changed_levels = build_baselines(changed_rows)
keys = ("date", "sku", "last_value", "moving_average")
assert [{key: row[key] for key in keys} for row in predictions] == [{key: row[key] for key in keys} for row in changed_predictions]
assert levels == changed_levels
print("PASS: all 31 prediction pairs and all 3 fitted levels are independent of holdout demand values.")
""")
    markdown("""
## Validation evidence

Execute the normal, empty-input, and constraint cases required by the brief, together with a hand-calculated example, leakage checks, insufficient history, missing files, split validation, pooled-metric reconciliation, and a new SKU without training history. `validation-template.csv` stores expected and observed outcomes and references `test-log.txt`.
""")
    code("""
from run_validation import main as validate
assert validate() == 0
""")
    markdown("""
## Interpretation and limitations

The seven-day training mean has lower pooled MAE and RMSE on this holdout. Its MAE is not lower for every SKU: SKU-03's last-value MAE is 3.6000, compared with 3.6571 for the mean. This is a comparison on one small synthetic holdout, not a validated model-selection or deployment claim.

Neither baseline models promotions, trend, or seasonality. The frozen mean estimates a constant demand level for an eleven-day horizon. SKU-01 contributes 11 evaluation observations; SKU-02 and SKU-03 contribute 10 each because their supplied histories end a day earlier. Unobserved dates are not inserted or treated as zero. Missing values and internal gaps require investigation rather than silent filling.

Regenerate predictions and metrics with `python3 baseline.py`, validation with `python3 run_validation.py`, and this executed notebook with `python3 build_notebook.py`. Run commands from the repository folder. Python 3.10+ and the standard library are sufficient. The notebook can also be opened and rerun in a Python Jupyter environment.
""")
    namespace = {"__name__": "__main__"}
    previous_directory = Path.cwd()
    counter = 0
    try:
        os.chdir(ROOT)
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            counter += 1
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                exec(compile(cell["source"], f"baseline.ipynb cell {counter}", "exec"), namespace)
            cell["execution_count"] = counter
            cell["outputs"] = [dict(output_type="stream", name="stdout", text=capture.getvalue())]
    finally:
        os.chdir(previous_directory)
    notebook = dict(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": platform.python_version(), "file_extension": ".py"},
        "execution": {"runner": "build_notebook.py", "protocol": "Sequential execution in one shared Python namespace; actual stdout captured"}
    }, nbformat=4, nbformat_minor=4)
    path = ROOT / "baseline.ipynb"
    path.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    print(f"Executed {counter} code cells successfully and saved {path.name}")


if __name__ == "__main__":
    main()
