"""Compare two fixed-origin baselines on a chronological demand holdout."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from prepare_time_series import prepare, read_input

ROOT = Path(__file__).resolve().parent
PREDICTION_FIELDS = ("date", "sku", "actual_units", "last_value", "moving_average")


def read_prepared(path):
    rows = prepare(read_input(path))
    if any(row["gap_detected"] for row in rows):
        raise ValueError("Internal date gaps require investigation before baseline fitting")
    return rows


def errors(actual, forecast):
    if not actual or len(actual) != len(forecast):
        raise ValueError("Metrics require non-empty, aligned actual and forecast values")
    residuals = [prediction - observed for observed, prediction in zip(actual, forecast)]
    return {"n": len(actual), "mae_units": sum(abs(x) for x in residuals) / len(actual),
            "rmse_units": math.sqrt(sum(x * x for x in residuals) / len(actual)),
            "mean_error_units": sum(residuals) / len(actual)}


def build_baselines(rows, train_fraction=0.8, window=7):
    rows = prepare(rows)
    if any(row["gap_detected"] for row in rows):
        raise ValueError("Internal date gaps require investigation before baseline fitting")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between 0 and 1")
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError("Moving-average window must be a positive integer")
    dates = sorted({row["date"] for row in rows})
    split_index = math.floor(len(dates) * train_fraction)
    if split_index < 1 or split_index >= len(dates):
        raise ValueError("Chronological split requires non-empty train and holdout periods")
    holdout_start = dates[split_index]
    train = [row for row in rows if row["date"] < holdout_start]
    holdout = [row for row in rows if row["date"] >= holdout_start]
    grouped = defaultdict(list)
    for row in train:
        grouped[row["sku"]].append(row)
    forecast_skus = sorted({row["sku"] for row in holdout})
    model_levels = []
    lookup = {}
    for sku in forecast_skus:
        history = grouped[sku]
        if len(history) < window:
            raise ValueError(f"SKU {sku}: at least {window} training observations are required; found {len(history)}")
        level = {"sku": sku, "last_training_date": history[-1]["date"],
                 "training_observations": len(history), "window": window,
                 "last_value": int(history[-1]["units"]),
                 "moving_average": sum(int(row["units"]) for row in history[-window:]) / window}
        model_levels.append(level)
        lookup[sku] = level
    predictions = [dict(date=row["date"], sku=row["sku"], actual_units=int(row["units"]),
                        last_value=lookup[row["sku"]]["last_value"],
                        moving_average=lookup[row["sku"]]["moving_average"])
                   for row in sorted(holdout, key=lambda row: (row["date"], row["sku"]))]
    models = {}
    for name in ["last_value", "moving_average"]:
        models[name] = {"overall": errors([row["actual_units"] for row in predictions], [row[name] for row in predictions]),
                        "by_sku": {sku: errors([row["actual_units"] for row in predictions if row["sku"] == sku],
                                                [row[name] for row in predictions if row["sku"] == sku]) for sku in forecast_skus}}
    report = {
        "input_rows": len(rows), "train_rows": len(train), "holdout_rows": len(holdout),
        "unique_dates": len(dates), "train_dates": split_index, "holdout_dates": len(dates) - split_index,
        "train_start": dates[0], "train_end": dates[split_index - 1],
        "holdout_start": holdout_start, "holdout_end": dates[-1],
        "train_fraction_requested": train_fraction, "moving_average_window": window,
        "forecast_protocol": "Fixed origin. Last value and trailing training-window mean stay frozen for the holdout.",
        "metrics": models,
        "lower_mae_model_on_this_holdout": min(models, key=lambda name: models[name]["overall"]["mae_units"]),
        "selection_note": "Descriptive comparison on one holdout; no hyperparameter tuning or future performance claim.",
        "missing_dates_policy": "Score observed holdout rows only; do not invent zeros or unobserved dates."
    }
    return predictions, report, model_levels


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(input_path=ROOT / "clean-series.csv", output_dir=ROOT):
    predictions, report, levels = build_baselines(read_prepared(input_path))
    report["prepared_input_sha256"] = hashlib.sha256(Path(input_path).read_bytes()).hexdigest()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "holdout-predictions.csv", predictions, PREDICTION_FIELDS)
    write_csv(output_dir / "model-levels.csv", levels, list(levels[0]))
    metrics = []
    for model, results in report["metrics"].items():
        metrics.append(dict(model=model, sku="ALL", **results["overall"]))
        metrics.extend(dict(model=model, sku=sku, **values) for sku, values in results["by_sku"].items())
    write_csv(output_dir / "baseline-metrics.csv", metrics, list(metrics[0]))
    (output_dir / "baseline-summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return predictions, report, levels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "clean-series.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        _, report, _ = run(args.input, args.output_dir)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(2, f"Baseline failed: {error}\n")
    print(json.dumps(report, indent=2))
