"""Prepare the supplied synthetic demand history without imputing future values."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = ("date", "sku", "units", "promotion")
OUTPUT_FIELDS = (*REQUIRED, "days_since_previous", "missing_days_before", "gap_detected")


def iso_date(value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"Expected an ISO date YYYY-MM-DD, received {value!r}")
    return date.fromisoformat(value)


def prepare(rows, as_of=None):
    """Return SKU/date-sorted records; gaps use only the preceding timestamp.

    Missing observations are reported, never replaced by zeros or interpolated.
    as_of is an optional observation cutoff, not a train/test split.
    """
    if not rows:
        raise ValueError("Input dataset is empty (0 rows)")
    cutoff = iso_date(as_of) if as_of else None
    seen = set()
    selected = []
    for line_number, row in enumerate(rows, start=2):
        if not str(row.get("date", "") or "").strip():
            raise ValueError(f"Row {line_number}: missing date")
        timestamp = iso_date(row["date"])
        if cutoff and timestamp > cutoff:
            continue
        missing = [field for field in REQUIRED if not str(row.get(field, "") or "").strip()]
        if missing:
            raise ValueError(f"Row {line_number}: missing fields or values: {', '.join(missing)}")
        sku = row["sku"]
        if sku != sku.strip():
            raise ValueError(f"Row {line_number}: SKU contains surrounding whitespace")
        if not re.fullmatch(r"\d+", row["units"]):
            raise ValueError(f"Row {line_number}: units must be a non-negative integer")
        if row["promotion"] not in ("0", "1"):
            raise ValueError(f"Row {line_number}: promotion must be 0 or 1")
        key = (sku, timestamp)
        if key in seen:
            raise ValueError(f"Duplicate SKU/date pair: {sku}, {timestamp}")
        seen.add(key)
        selected.append({field: row[field] for field in REQUIRED})
    if not selected:
        raise ValueError("No observations on or before the requested cutoff")
    selected.sort(key=lambda row: (row["sku"], row["date"]))
    previous = {}
    for row in selected:
        sku = row["sku"]
        current = iso_date(row["date"])
        distance = (current - previous[sku]).days if sku in previous else None
        missing_days = max(distance - 1, 0) if distance is not None else 0
        row.update(days_since_previous="" if distance is None else distance,
                   missing_days_before=missing_days, gap_detected=int(missing_days > 0))
        previous[sku] = current
    return selected


def read_input(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(REQUIRED).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input schema is missing columns: {', '.join(sorted(missing))}")
        return list(reader)


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sku"]].append(row)
    latest = max(row["date"] for row in rows)
    return {
        "row_count": len(rows), "sku_count": len(grouped),
        "sort_order": ["sku", "date"], "daily_frequency_assumed": True,
        "internal_gap_events": sum(row["gap_detected"] for row in rows),
        "internal_missing_days": sum(row["missing_days_before"] for row in rows),
        "imputed_values": 0, "dataset_latest_date": latest,
        "coverage": [
            {"sku": sku, "rows": len(group), "first_date": group[0]["date"],
             "last_date": group[-1]["date"],
             "days_before_dataset_latest_date": (iso_date(latest) - iso_date(group[-1]["date"])).days}
            for sku, group in sorted(grouped.items())
        ],
        "coverage_note": "A shorter observed span is reported; absent activity dates are not invented.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "practice-data.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "clean-series.csv")
    parser.add_argument("--summary", type=Path, default=ROOT / "summary.json")
    parser.add_argument("--as-of", help="Include observations through YYYY-MM-DD")
    args = parser.parse_args()
    try:
        cleaned = prepare(read_input(args.input), args.as_of)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(2, f"Preparation failed: {error}\n")
    report = summarize(cleaned)
    report["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    report["as_of"] = args.as_of
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(cleaned)
    args.summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
