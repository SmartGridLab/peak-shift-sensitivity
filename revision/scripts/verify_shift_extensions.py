"""Check regenerated shift-extension tables against the recorded reference values."""

import argparse
import csv
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check(actual, expected, label, tolerance=None):
    if tolerance is None:
        agrees = actual == expected
    else:
        agrees = math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance)
    if not agrees:
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def compare_circular(directory, summary):
    fields = ("config_id", "shift_slots", "delay_min")
    actual = {tuple(row[key] for key in fields): row
              for row in read_csv(directory / "shift_delay_table.csv") if row["mode"] == "circular"}
    expected = read_csv(DATA / "circular_shifts_reference.csv")
    check(len(actual), len(expected), "circular table cells")
    for row in expected:
        key = tuple(row[field] for field in fields)
        check(actual[key]["mean_reduction_percent"], row["mean_reduction_percent"], key, 5e-7)
        check(actual[key]["amplified_days"], row["amplified_days"], key)
    baseline = summary["circular_amplification"]["baseline"]
    for key, value in {"nonzero_cases": 320, "amplified_cases": 85, "different_peak_slot": 85}.items():
        check(baseline[key], value, key)
    check(baseline["median_excess_percent"], 5.43, "baseline median excess percent", 0.005)
    check(baseline["within_one_hour_of_original_peak"], 3, "peak within one hour of original")
    check(baseline["within_two_hours_of_original_peak"], 14, "peak within two hours of original")
    pairs = summary["paired_configuration_agreement"]
    check([item["reduction_matches"] for item in pairs.values()], [149, 119, 278],
          "same-day same-shift agreement for selected configuration pairs")
    timing = summary["circular_baseline_peak_timing"]
    check(timing["advance"]["in_window"], 36, "advanced peaks at 21:00–24:00")
    check(timing["advance"]["wrapped_at_peak_in_window"], 32, "wrapped value at late advanced peak")
    check(timing["delay"]["in_window"], 42, "delayed peaks at 06:00–09:00")
    check(timing["delay"]["wrapped_at_peak"], 0, "wrapped value at delayed peak")
    charging = summary["circular_baseline_day_start_charging"]
    check(charging["unshifted_charging_cases"], 40, "unshifted charging at the start of delayed cases")
    check(charging["shifted_charging_cases"], 0, "shifted charging at the start of delayed cases")
    if summary["start"] == "idle":
        one_minute = summary["baseline_zero_shift_one_minute"]
        check(one_minute["min_change_pp"], -0.10067, "minimum one-minute change", 5e-6)
        check(one_minute["max_change_pp"], 0.08611, "maximum one-minute change", 5e-6)


def compare_noncircular(directory, summary):
    comparison = summary["boundary_comparison"]
    actual = {row["shift_slots"]: row for row in read_csv(directory / "boundary_comparison_by_shift.csv")}
    expected = read_csv(DATA / "noncircular_shifts_reference.csv")
    check(len(actual), len(expected), "non-circular table rows")
    for row in expected:
        shift = row["shift_slots"]
        for field, value in row.items():
            if field != "shift_slots":
                tolerance = None
                if field.endswith("_pp"):
                    tolerance = 0.0005
                elif field.endswith("_percent"):
                    tolerance = 0.005
                check(actual[shift][field], value, f"non-circular comparison {shift} {field}", tolerance)
    check(comparison["nonzero_cases"], 320, "nonzero non-circular cases")
    check(comparison["resolved_amplification"], 3, "resolved amplifications")
    check(comparison["new_amplification"], 2, "new amplifications")
    ranges = comparison["paired_change_ranges"]
    check(ranges["advance"]["changed_cases"], 76, "changed advance cases")
    check(ranges["delay"]["changed_cases"], 1, "changed delay cases")
    check(ranges["advance"]["min_change_pp"], -4.16, "minimum advance change", 0.005)
    check(ranges["advance"]["max_change_pp"], 3.64, "maximum advance change", 0.005)
    check(ranges["delay"]["max_change_pp"], 2.38, "maximum delay change", 0.005)
    timing = comparison["noncircular_peak_timing"]
    check(timing["advance"]["in_window"], 28, "non-circular advanced peaks at 21:00–24:00")
    check(timing["delay"]["in_window"], 42, "non-circular delayed peaks at 06:00–09:00")
    rankings = sorted((row for row in summary["delay_rankings"] if row["mode"] == "noncircular"),
                      key=lambda row: row["delay_min"])
    check([row["best_shift_slots"] for row in rankings], [0, 0, 0, 0, 0, -1], "non-circular best shifts")
    check([row["nonzero_amplified_cases"] for row in rankings], [84, 82, 82, 80, 74, 73],
          "non-circular amplification counts for six delays")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--circular-only", action="store_true", help="Check output from a circular-only run")
    args = parser.parse_args()
    summary = json.loads((args.analysis / "summary.json").read_text(encoding="utf-8"))
    if summary["start"] != "idle":
        parser.error("Run verification on the primary analysis with --start idle")
    compare_circular(args.analysis, summary)
    if not args.circular_only:
        compare_noncircular(args.analysis, summary)
    print("Shift extension tables match the recorded reference values.")


if __name__ == "__main__":
    main()
