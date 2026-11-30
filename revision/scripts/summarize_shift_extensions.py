"""Regenerate peak-amplification, day-boundary and hypothetical-delay tables."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

SLOTS = 48
DELAY_MINUTES = (0, 1, 2, 5, 10, 15)
THRESHOLD_KW = 0.05
CONFIGS = {
    "baseline", "power_10pct", "power_30pct", "duration_2h", "duration_6h",
    "soc_25pct", "soc_75pct", "roundtrip_80pct", "roundtrip_90pct",
}
SHIFTS = tuple(range(-8, 9))


@dataclass(frozen=True)
class Schedule:
    case_id: str
    config: str
    day: str
    season: str
    shift: int
    demand: tuple
    charge: tuple
    command: tuple
    original_slot: int

    def peak_result(self, delay=0, wrap_start=False):
        prior = self.command[-1] if wrap_start else 0.0
        previous = (prior, *self.command[:-1])
        controlled = [
            load + command + delay / 30 * (last - command)
            for load, command, last in zip(self.demand, self.command, previous, strict=True)
        ]
        new_peak = max(controlled)
        old_peak = self.demand[self.original_slot]
        return {
            "case_id": self.case_id, "config_id": self.config, "date": self.day, "season": self.season,
            "shift_slots": self.shift, "delay_min": delay, "uncontrolled_peak_kw": old_peak,
            "controlled_peak_kw": new_peak, "original_peak_slot": self.original_slot,
            "new_peak_slot": controlled.index(new_peak),
            "reduction_percent": 100 * (old_peak - new_peak) / old_peak,
            "amplified": new_peak - old_peak > THRESHOLD_KW,
        }


def read_schedules(path, configs, expected_sha256=None, *, noncircular=False):
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 and checksum != expected_sha256:
        raise ValueError(f"Unexpected SHA-256 for {path}: {checksum}")
    raw = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            raw[row["config_id"], row["date"], int(row["shift_slots"])].append(row)
    days = {key[1] for key in raw}
    if len(days) != 20 or set(raw) != {(c, day, s) for c in configs for day in days for s in SHIFTS}:
        raise ValueError(f"Incomplete schedule grid: {path}")
    schedules = {}
    ids = set()
    for key, rows in sorted(raw.items()):
        config, day, shift = key
        rows.sort(key=lambda row: int(row["slot"]))
        if [int(row["slot"]) for row in rows] != list(range(SLOTS)):
            raise ValueError(f"Incomplete or duplicated intervals: {key}")
        case_id = rows[0]["case_id"]
        season = rows[0]["season"]
        if case_id in ids or any(row["case_id"] != case_id or row["season"] != season for row in rows):
            raise ValueError(f"Case metadata mismatch: {key}")
        ids.add(case_id)
        if all("source_forecast_slot" in row for row in rows):
            for slot, row in enumerate(rows):
                expected_slot = (slot - shift) % SLOTS
                if int(row["source_forecast_slot"]) != expected_slot:
                    raise ValueError(f"Incorrect source forecast slot: {key}, {slot}")
                if noncircular and "forecast_origin_timestamp" in row:
                    prior_or_next = (slot - shift) // SLOTS
                    expected_day = date.fromisoformat(day) + timedelta(days=prior_or_next)
                    if datetime.fromisoformat(row["forecast_origin_timestamp"]).date() != expected_day:
                        raise ValueError(f"Incorrect forecast origin: {key}, {slot}")
        demand = tuple(float(row["actual_demand_kw"]) for row in rows)
        charge = tuple(float(row["charge_kw"]) for row in rows)
        discharge = tuple(float(row["discharge_kw"]) for row in rows)
        if any(not math.isfinite(value) for value in (*demand, *charge, *discharge)) or max(demand) <= 0:
            raise ValueError(f"Invalid demand or battery power: {key}")
        command = tuple(ch - dis for ch, dis in zip(charge, discharge, strict=True))
        for load, power, row in zip(demand, command, rows, strict=True):
            if not math.isclose(load + power, float(row["controlled_actual_kw"]), rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Controlled demand differs from the saved output: {case_id}")
        schedules[key] = Schedule(case_id, config, day, season, shift, demand, charge, command,
                                  demand.index(max(demand)))
    return schedules, checksum


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def describe_peaks(results):
    nonzero = [row for row in results if row["shift_slots"]]
    amplified = [row for row in nonzero if row["amplified"]]
    return {
        "nonzero_cases": len(nonzero),
        "amplified_cases": len(amplified),
        "different_peak_slot": sum(row["new_peak_slot"] != row["original_peak_slot"] for row in amplified),
        "median_excess_percent": median(-row["reduction_percent"] for row in amplified) if amplified else None,
        "season_counts": dict(Counter(row["season"] for row in amplified)),
        "excess_at_least_half_percent": sum(-row["reduction_percent"] >= 0.5 for row in amplified),
        "within_one_hour_of_original_peak": sum(abs(row["new_peak_slot"] - row["original_peak_slot"]) <= 2
                                                for row in amplified),
        "within_two_hours_of_original_peak": sum(abs(row["new_peak_slot"] - row["original_peak_slot"]) <= 4
                                                 for row in amplified),
    }


def boundary_counts(rows):
    counts = {}
    for name, sign, window in (("advance", -1, range(42, 48)), ("delay", 1, range(12, 18))):
        amplified = [row for row in rows if row["amplified"] and sign * row["shift_slots"] > 0]
        by_time = [row for row in amplified if row["new_peak_slot"] in window]
        counts[name] = {
            "amplified_cases": len(amplified),
            "in_window": len(by_time),
            "wrapped_at_peak": sum(row["wrapped_at_peak"] for row in amplified),
            "wrapped_at_peak_in_window": sum(row["wrapped_at_peak"] for row in by_time),
            "median_peak_distance_hours": median(abs(row["new_peak_slot"] - row["original_peak_slot"]) / 2
                                                 for row in amplified) if amplified else None,
        }
    return counts


def analyze(schedules, *, mode, wrap_start):
    rows = []
    for case in schedules.values():
        immediate = case.peak_result()
        for minutes in DELAY_MINUTES:
            row = case.peak_result(minutes, wrap_start) if minutes else immediate.copy()
            peak_slot = row["new_peak_slot"]
            row["mode"] = mode
            row["delay_change_pp"] = (100 * (immediate["controlled_peak_kw"] - row["controlled_peak_kw"])
                                      / row["uncontrolled_peak_kw"])
            row["wrapped_at_peak"] = mode == "circular" and not 0 <= peak_slot - case.shift < SLOTS
            rows.append(row)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["config_id"], row["shift_slots"], row["delay_min"]].append(row)
    cells = [
        {"mode": mode, "config_id": config, "shift_slots": shift, "shift_hours": shift / 2,
         "delay_min": delay, "days": len(part), "mean_reduction_percent": mean(r["reduction_percent"] for r in part),
         "mean_delay_change_pp": mean(r["delay_change_pp"] for r in part),
         "amplified_days": sum(row["amplified"] for row in part)}
        for (config, shift, delay), part in sorted(grouped.items())
    ]
    return rows, cells


def rankings(rows, cells):
    by_config_delay = defaultdict(list)
    for row in rows:
        by_config_delay[row["mode"], row["config_id"], row["delay_min"]].append(row)
    cells_by_config_delay = defaultdict(list)
    for cell in cells:
        cells_by_config_delay[cell["mode"], cell["config_id"], cell["delay_min"]].append(cell)
    summary = []
    for key, part in sorted(by_config_delay.items()):
        mode, config, delay = key
        cells_for_rank = sorted(cells_by_config_delay[key],
                                key=lambda cell: (-cell["mean_reduction_percent"], abs(cell["shift_slots"]),
                                                  cell["shift_slots"]))
        zero = next(cell for cell in cells_for_rank if not cell["shift_slots"])
        best_nonzero = next(cell for cell in cells_for_rank if cell["shift_slots"])
        summary.append({
            "mode": mode, "config_id": config, "delay_min": delay, "cases": len(part),
            "min_delay_change_pp": min(row["delay_change_pp"] for row in part),
            "max_delay_change_pp": max(row["delay_change_pp"] for row in part),
            "best_shift_slots": cells_for_rank[0]["shift_slots"],
            "best_nonzero_shift_slots": best_nonzero["shift_slots"],
            "zero_rank": cells_for_rank.index(zero) + 1,
            "zero_reduction_percent": zero["mean_reduction_percent"],
            "zero_minus_best_nonzero_pp": zero["mean_reduction_percent"] - best_nonzero["mean_reduction_percent"],
            "nonzero_amplified_cases": sum(row["amplified"] and row["shift_slots"] != 0 for row in part),
        })
    return summary


def compare_noncircular(circular, noncircular, zero_rows):
    circular_baseline = {key: case for key, case in circular.items() if key[0] == "baseline"}
    if set(circular_baseline) != set(noncircular):
        raise ValueError("The boundary comparison must use the same days and shifts")
    paired = []
    for key, other in noncircular.items():
        same = circular_baseline[key]
        if same.demand != other.demand or (same.shift == 0 and same.command != other.command):
            raise ValueError(f"Mismatched actual demand or zero-shift plan: {key}")
        before, after = same.peak_result(), other.peak_result()
        paired.append({
            "date": same.day, "shift_slots": same.shift,
            "circular_reduction_percent": before["reduction_percent"],
            "noncircular_reduction_percent": after["reduction_percent"],
            "noncircular_minus_circular_pp": after["reduction_percent"] - before["reduction_percent"],
            "circular_amplified": before["amplified"], "noncircular_amplified": after["amplified"],
            "circular_peak_slot": before["new_peak_slot"], "noncircular_peak_slot": after["new_peak_slot"],
        })
    by_shift = []
    for shift in SHIFTS:
        part = [row for row in paired if row["shift_slots"] == shift]
        by_shift.append({
            "shift_slots": shift, "shift_hours": shift / 2, "days": len(part),
            **{name: mean(row[name] for row in part) for name in
               ("circular_reduction_percent", "noncircular_reduction_percent", "noncircular_minus_circular_pp")},
            "circular_amplified_days": sum(row["circular_amplified"] for row in part),
            "noncircular_amplified_days": sum(row["noncircular_amplified"] for row in part),
        })
    nonzero = [row for row in paired if row["shift_slots"]]
    ranges = {}
    for direction, sign in (("advance", -1), ("delay", 1)):
        differences = [row["noncircular_minus_circular_pp"] for row in nonzero if sign * row["shift_slots"] > 0]
        ranges[direction] = {
            "changed_cases": sum(abs(diff) > 1e-10 for diff in differences),
            "min_change_pp": min(differences), "max_change_pp": max(differences),
        }
    return paired, by_shift, {
        "nonzero_cases": len(nonzero),
        "resolved_amplification": sum(row["circular_amplified"] and not row["noncircular_amplified"] for row in nonzero),
        "new_amplification": sum(not row["circular_amplified"] and row["noncircular_amplified"] for row in nonzero),
        "paired_change_ranges": ranges,
        "noncircular_peak_timing": boundary_counts([row for row in zero_rows if row["mode"] == "noncircular"]),
    }


def paired_configuration_agreements(rows):
    by_cell = {(row["config_id"], row["date"], row["shift_slots"]): row for row in rows}
    summary = {}
    for left, right, shifts in (
        ("duration_6h", "soc_25pct", range(1, 9)),
        ("duration_2h", "soc_75pct", range(1, 9)),
        ("baseline", "power_30pct", SHIFTS),
    ):
        pairs = [(row, by_cell[right, day, shift]) for (config, day, shift), row in by_cell.items()
                 if config == left and shift in shifts]
        summary[f"{left}/{right}"] = {
            "cases": len(pairs),
            "reduction_matches": sum(abs(a["reduction_percent"] - b["reduction_percent"]) < 1e-10
                                     for a, b in pairs),
            "amplification_matches": sum(a["amplified"] == b["amplified"] for a, b in pairs),
            "amplified_left": sum(a["amplified"] for a, _ in pairs),
            "amplified_right": sum(b["amplified"] for _, b in pairs),
        }
    return summary


def build_tables(circular, noncircular, output, *, wrap_start=False):
    rows, cells = analyze(circular, mode="circular", wrap_start=wrap_start)
    if noncircular:
        boundary_rows, boundary_cells = analyze(noncircular, mode="noncircular", wrap_start=wrap_start)
        rows.extend(boundary_rows)
        cells.extend(boundary_cells)
    zero = [row for row in rows if row["delay_min"] == 0]
    circular_zero = [row for row in zero if row["mode"] == "circular"]
    circular_baseline = [row for row in circular_zero if row["config_id"] == "baseline"]
    scope = [row for row in rows if row["mode"] == "circular" and row["config_id"] == "baseline"
             and row["delay_min"] == 1 and row["shift_slots"] == 0]
    starts = [row for row in circular_baseline if row["amplified"] and row["shift_slots"] > 0]
    zero_charging_at_day_start = 0
    shifted_charging_at_day_start = 0
    for row in starts:
        day, width = row["date"], row["shift_slots"]
        zero_charging_at_day_start += any(power > THRESHOLD_KW for power in circular["baseline", day, 0].charge[:width])
        shifted_charging_at_day_start += any(power > THRESHOLD_KW for power in circular["baseline", day, width].charge[:width])
    summary = {
        "start": "wrap" if wrap_start else "idle",
        "circular_amplification": {
            config: describe_peaks([row for row in circular_zero if row["config_id"] == config])
            for config in sorted(CONFIGS)
        },
        "circular_baseline_peak_timing": boundary_counts(circular_baseline),
        "paired_configuration_agreement": paired_configuration_agreements(circular_zero),
        "circular_baseline_day_start_charging": {
            "amplified_delay_cases": len(starts),
            "unshifted_charging_cases": zero_charging_at_day_start,
            "shifted_charging_cases": shifted_charging_at_day_start,
        },
        "baseline_zero_shift_one_minute": {
            "days": len(scope), "min_change_pp": min(row["delay_change_pp"] for row in scope),
            "max_change_pp": max(row["delay_change_pp"] for row in scope),
        },
        "delay_rankings": rankings(rows, cells),
    }
    if noncircular:
        paired, by_shift, summary["boundary_comparison"] = compare_noncircular(circular, noncircular, zero)
    output.mkdir(parents=True)
    write_rows(output / "daily_changes.csv", rows)
    write_rows(output / "shift_delay_table.csv", cells)
    write_rows(output / "baseline_shift_by_delay.csv",
               [cell for cell in cells if cell["mode"] == "circular" and cell["config_id"] == "baseline"])
    if noncircular:
        write_rows(output / "boundary_comparison_daily.csv", paired)
        write_rows(output / "boundary_comparison_by_shift.csv", by_shift)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circular", type=Path, help="Circular schedule CSV or CSV.GZ")
    parser.add_argument("output", type=Path, help="New analysis output directory")
    parser.add_argument("--noncircular", type=Path, help="Optional baseline non-circular schedule CSV or CSV.GZ")
    parser.add_argument("--expected-sha256", help="Verify the circular schedule against this SHA-256")
    parser.add_argument("--expected-noncircular-sha256", help="Verify the non-circular schedule against this SHA-256")
    parser.add_argument("--start", default="idle", choices=("idle", "wrap"))
    args = parser.parse_args()
    if args.expected_noncircular_sha256 and not args.noncircular:
        parser.error("--expected-noncircular-sha256 requires --noncircular")
    circular, circular_hash = read_schedules(args.circular, CONFIGS, args.expected_sha256)
    noncircular, noncircular_hash = {}, None
    if args.noncircular:
        noncircular, noncircular_hash = read_schedules(
            args.noncircular, {"baseline"}, args.expected_noncircular_sha256, noncircular=True)
    summary = build_tables(circular, noncircular, args.output, wrap_start=args.start == "wrap")
    summary["input_sha256"] = {"circular": circular_hash, "noncircular": noncircular_hash}
    write_json(args.output / "summary.json", summary)
    print(f"Regenerated {len(circular)} circular and {len(noncircular)} non-circular schedule summaries in {args.output}")


if __name__ == "__main__":
    main()
