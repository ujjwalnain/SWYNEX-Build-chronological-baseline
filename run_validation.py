"""Record observed acceptance evidence for the chronological baseline."""
import csv
import math
import tempfile
from pathlib import Path
from baseline import ROOT, build_baselines, errors, read_prepared


def main():
    cases = []

    def check(test_id, name, expected, action):
        try:
            observed = action()
            status = "PASS"
        except Exception as error:
            observed = f"{type(error).__name__}: {error}"
            status = "FAIL"
        cases.append(dict(test_id=test_id, test_case=name, expected=expected, observed=observed,
                          pass_fail=status, evidence=f"test-log.txt [{test_id}]"))

    def rejects(action, text, error_type=ValueError):
        try:
            action()
        except error_type as error:
            assert text in str(error), str(error)
            if isinstance(error, FileNotFoundError):
                return f"FileNotFoundError: {Path(error.filename).name} was not supplied"
            return f"{type(error).__name__}: {error}"
        raise AssertionError("Invalid input was accepted")

    source = read_prepared(ROOT / "clean-series.csv")

    def normal():
        predictions, report, levels = build_baselines(list(reversed(source)))
        assert report["train_rows"] == 129 and report["holdout_rows"] == 31
        assert report["train_dates"] == 43 and report["holdout_dates"] == 11
        assert report["train_end"] == "2026-02-12" and report["holdout_start"] == "2026-02-13"
        assert len(predictions) == 31 and len(levels) == 3
        assert max(row["last_training_date"] for row in levels) < min(row["date"] for row in predictions)
        assert all(report["metrics"][model]["overall"]["n"] == 31 for model in report["metrics"])
        return "129 train rows through Feb 12; 31 holdout rows Feb 13-23; 3 SKUs; both models score the same keys"

    check("T01", "Normal input and global chronological split", "43 train dates and 11 holdout dates; 129/31 rows; no date overlap", normal)
    check("T02", "Empty input", "Reject empty input explicitly", lambda: rejects(lambda: build_baselines([]), "empty"))
    check("T03", "Invalid moving-average window", "Reject a zero-length window", lambda: rejects(lambda: build_baselines(source, window=0), "positive integer"))

    synthetic = [dict(date=f"2026-01-{i:02d}", sku="DEMO-01", units=str(i * 10), promotion="0") for i in range(1, 9)]

    def manual():
        predictions, report, _ = build_baselines(synthetic, train_fraction=0.75, window=3)
        assert [row["actual_units"] for row in predictions] == [70, 80]
        assert [row["last_value"] for row in predictions] == [60, 60]
        assert [row["moving_average"] for row in predictions] == [50, 50]
        last = report["metrics"]["last_value"]["overall"]
        mean = report["metrics"]["moving_average"]["overall"]
        assert last["mae_units"] == 15 and math.isclose(last["rmse_units"], math.sqrt(250))
        assert mean["mae_units"] == 25 and math.isclose(mean["rmse_units"], math.sqrt(650))
        return "DEMO-01: last-value forecasts [60,60], MAE=15; mean forecasts [50,50], MAE=25; RMSE matches hand calculation"

    check("T04", "Hand-calculated synthetic forecast and error example", "Train values 10-60; actuals 70/80; forecasts 60 and 50; MAEs 15 and 25", manual)

    def leakage():
        original, report, levels = build_baselines(source)
        changed_rows = [dict(row, units="999999") if row["date"] >= report["holdout_start"] else row for row in source]
        changed, _, changed_levels = build_baselines(changed_rows)
        forecast_keys = ("date", "sku", "last_value", "moving_average")
        assert [{key: row[key] for key in forecast_keys} for row in original] == [{key: row[key] for key in forecast_keys} for row in changed]
        assert levels == changed_levels
        return "All 31 prediction pairs and all 3 fitted levels unchanged after every holdout demand value becomes 999999"

    check("T05", "Holdout-value perturbation", "Changing future actuals must not change fitted levels or forecasts", leakage)
    check("T06", "Insufficient training history", "Reject a window longer than training history", lambda: rejects(lambda: build_baselines(synthetic, train_fraction=0.75, window=7), "at least 7"))

    def missing_file():
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not-supplied.csv"
            return rejects(lambda: read_prepared(path), "not-supplied.csv", FileNotFoundError)

    check("T07", "Missing input file", "Report the missing file without inventing data", missing_file)
    check("T08", "Invalid chronological split", "Reject train_fraction=1", lambda: rejects(lambda: build_baselines(source, train_fraction=1), "strictly between"))

    def weights():
        predictions, report, _ = build_baselines(source)
        for model in report["metrics"]:
            sum_absolute = sum(abs(row[model] - row["actual_units"]) for row in predictions)
            sum_squared = sum((row[model] - row["actual_units"]) ** 2 for row in predictions)
            actual = report["metrics"][model]["overall"]
            assert math.isclose(actual["mae_units"], sum_absolute / 31)
            assert math.isclose(actual["rmse_units"], math.sqrt(sum_squared / 31))
            assert sorted(values["n"] for values in report["metrics"][model]["by_sku"].values()) == [10, 10, 11]
        return "Both pooled metrics reconcile to all 31 residuals; per-SKU sample counts are 11,10,10"

    check("T09", "Pooled metrics with unequal SKU coverage", "Pool residuals over 31 observations; do not average per-SKU RMSEs", weights)
    cold_start = synthetic + [dict(date="2026-01-08", sku="DEMO-NEW", units="5", promotion="0")]
    check("T10", "New SKU only in holdout", "Reject a SKU without training history", lambda: rejects(lambda: build_baselines(cold_start, train_fraction=0.75, window=3), "SKU DEMO-NEW"))

    with (ROOT / "validation-template.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["test_id", "test_case", "expected", "observed", "pass_fail", "evidence"])
        writer.writeheader()
        writer.writerows(cases)
    log = "\n".join(f"[{case['test_id']}] {case['test_case']}: {case['pass_fail']}\nExpected: {case['expected']}\nObserved: {case['observed']}\n" for case in cases)
    (ROOT / "test-log.txt").write_text(log + "\n", encoding="utf-8")
    print(log)
    failures = sum(case["pass_fail"] == "FAIL" for case in cases)
    print(f"{len(cases)-failures}/{len(cases)} validation cases passed")
    return failures


if __name__ == "__main__":
    raise SystemExit(bool(main()))
