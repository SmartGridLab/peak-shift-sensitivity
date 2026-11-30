"""Reproduce the BESS-by-shift grid and the adjacent-day boundary comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timedelta
import gzip
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pulp

from reproduce import FROZEN_FORECAST, INPUTS, ROOT
from experiments.eneres_bess import (
    CHARGE_TIEBREAK, OPTIMIZER_PATH, SolverSettings, digest, evaluate_schedule, load_design, solve_forecast, write_csv,
)
from experiments.eneres_sensitivity import CONFIG_IDS, load_configs
from experiments.eneres_shift import SHIFT_SLOTS, cyclic_shift
from forecast.demand_data import JST

SLOTS = 48
BOUNDARY_DAY = "2025-03-31"


class StageTwoRetry(SolverSettings):
    """Disable integer preprocessing in the second stage of a targeted retry."""

    def make_solver(self, log_path=None):
        solver = super().make_solver(log_path)
        if log_path is not None and log_path.name.endswith(".tiebreak.log"):
            solver.options.append("preprocess off")
        return solver


def solve_with_retry(forecast, battery, log_path):
    try:
        return solve_forecast(forecast, battery, log_path=log_path), False
    except RuntimeError:
        stage_two = log_path.with_suffix(".tiebreak.log")
        if (not stage_two.is_file() or not log_path.is_file()
                or "Pre-processing says infeasible or unbounded" not in stage_two.read_text()
                or "Result - Optimal solution found" not in log_path.read_text()):
            raise
        log_path.rename(log_path.with_suffix(".initial.log"))
        stage_two.rename(log_path.with_suffix(".initial.tiebreak.log"))
        return solve_forecast(forecast, battery, StageTwoRetry(), log_path), True


def read_forecast_slots(path, dates, slots, *, compressed=False):
    expected = {
        (datetime.fromisoformat(day).replace(tzinfo=JST) + timedelta(minutes=30 * slot)).isoformat()
        for day in dates for slot in slots
    }
    values = {}
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            stamp = row["timestamp"]
            if stamp in expected:
                value = float(row["lstm_forecast_kw"])
                if stamp in values or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid or duplicate LSTM forecast at {stamp}")
                values[stamp] = value
    if set(values) != expected:
        raise ValueError(f"Missing LSTM forecast timestamps in {path}: {sorted(expected - set(values))}")
    return {day: np.array([values[stamp] for stamp in sorted(values) if stamp[:10] == day])
            for day in dates}


def adjacent_forecasts(days, profiles, validation_path):
    prior_dates, next_dates = {}, {}
    for day in days:
        date = datetime.fromisoformat(day["date"]).date()
        prior_dates[day["date"]] = (date - timedelta(days=1)).isoformat()
        next_dates[day["date"]] = (date + timedelta(days=1)).isoformat()
    evaluation_days = {day["date"] for day in days}
    evaluation_days.update(prior_dates.values())
    evaluation_days.update(next_dates.values())
    needs_validation = BOUNDARY_DAY in evaluation_days
    evaluation_days.discard(BOUNDARY_DAY)
    forecasts = read_forecast_slots(FROZEN_FORECAST, evaluation_days, range(SLOTS), compressed=True)
    if needs_validation:
        forecasts.update(read_forecast_slots(validation_path, {BOUNDARY_DAY}, range(SLOTS - 8, SLOTS)))
    pairs = {}
    for date, group in profiles.items():
        current = np.array([float(row["lstm_forecast_kw"]) for row in group])
        if not np.array_equal(current, forecasts[date]):
            raise ValueError(f"Design does not use the frozen evaluation forecast on {date}")
        previous, following = prior_dates[date], next_dates[date]
        pairs[date] = (previous, forecasts[previous], following, forecasts[following])
    return pairs


def write_case(writer, metadata, group, actual, original, forecast, result, forecast_net, actual_net,
               previous_date=None, following_date=None):
    shift = metadata["shift_slots"]
    target_date = metadata["date"]
    for slot, row in enumerate(group):
        source_slot = slot - shift
        source_date = target_date
        if source_slot < 0 and previous_date:
            source_date = previous_date
        if source_slot >= SLOTS and following_date:
            source_date = following_date
        writer.writerow({
            **metadata, "slot": slot, "timestamp": row["timestamp"],
            "forecast_origin_timestamp": source_date + "T00:00:00+09:00",
            "source_forecast_slot": source_slot % SLOTS,
            "actual_demand_kw": actual[slot], "unshifted_forecast_kw": original[slot],
            "forecast_demand_kw": forecast[slot], "charge_kw": result["c_t"][slot],
            "discharge_kw": result["d_t"][slot], "is_charging": result["is_charging_t"][slot],
            "soc_start_kwh": result["soc_t"][slot], "soc_end_kwh": result["soc_t"][slot + 1],
            "controlled_forecast_kw": forecast_net[slot], "controlled_actual_kw": actual_net[slot],
        })


def solve_config(output, config, days, profiles, battery):
    logs = output / "solver_logs" / config
    logs.mkdir(parents=True)
    case_fields = ("case_id", "config_id", "date", "season", "season_rank", "shift_slots")
    fields = (*case_fields, "slot", "timestamp", "forecast_origin_timestamp", "source_forecast_slot",
              "actual_demand_kw", "unshifted_forecast_kw", "forecast_demand_kw", "charge_kw",
              "discharge_kw", "is_charging", "soc_start_kwh", "soc_end_kwh", "controlled_forecast_kw",
              "controlled_actual_kw")
    metrics, validations = [], []
    with gzip.open(output / f"{config}.csv.gz", "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for day in days:
            date = day["date"]
            group = profiles[date]
            actual = np.array([float(row["actual_demand_kw"]) for row in group])
            original = np.array([float(row["lstm_forecast_kw"]) for row in group])
            for shift in SHIFT_SLOTS:
                case_id = f"{date}_{config}_{shift:+d}"
                meta = {"case_id": case_id, "config_id": config, "date": date, "season": day["season"],
                        "season_rank": int(day["season_rank"]), "shift_slots": shift}
                forecast = cyclic_shift(original, shift)
                result, retried = solve_with_retry(forecast, battery, logs / f"{case_id}.log")
                values, forecast_net, actual_net = evaluate_schedule(actual, forecast, result, battery)
                metrics.append({**meta, "stage2_preprocess_off_retry": retried, **values})
                validations.append({**meta, **result["independent_validation"]})
                write_case(writer, meta, group, actual, original, forecast, result, forecast_net, actual_net)
    return metrics, validations


def solve_noncircular(output, days, profiles, battery, adjacent):
    logs = output / "solver_logs" / "noncircular"
    logs.mkdir(parents=True)
    path = output / "noncircular.csv.gz"
    metrics, validations = [], []
    with gzip.open(output / "baseline.csv.gz", "rt", encoding="utf-8", newline="") as source:
        circular = csv.DictReader(source)
        zero_rows = {}
        for row in circular:
            if row["shift_slots"] == "0":
                zero_rows.setdefault(row["date"], []).append(row)
        fields = circular.fieldnames
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for day in days:
            date = day["date"]
            group = profiles[date]
            actual = np.array([float(row["actual_demand_kw"]) for row in group])
            original = np.array([float(row["lstm_forecast_kw"]) for row in group])
            previous_date, previous, following_date, following = adjacent[date]
            for shift in SHIFT_SLOTS:
                if shift == 0:
                    writer.writerows(zero_rows[date])
                    continue
                if shift < 0:
                    forecast = np.concatenate((original[-shift:], following[:-shift]))
                else:
                    forecast = np.concatenate((previous[-shift:], original[:-shift]))
                case_id = f"{date}_baseline_{shift:+d}"
                meta = {"case_id": case_id, "config_id": "baseline", "date": date, "season": day["season"],
                        "season_rank": int(day["season_rank"]), "shift_slots": shift}
                result, retried = solve_with_retry(forecast, battery, logs / f"{case_id}.log")
                values, forecast_net, actual_net = evaluate_schedule(actual, forecast, result, battery)
                metrics.append({**meta, "stage2_preprocess_off_retry": retried, **values})
                validations.append({**meta, **result["independent_validation"]})
                write_case(writer, meta, group, actual, original, forecast, result, forecast_net,
                           actual_net, previous_date, following_date)
    write_csv(output / "noncircular_daily_metrics.csv", metrics)
    return validations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design-dir", required=True, type=Path, help="Design produced by reproduce.py")
    parser.add_argument("--out-dir", required=True, type=Path, help="New run directory")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 10))
    parser.add_argument("--validation-forecasts", type=Path,
                        help="Archived validation predictions. Enables the full non-circular run")
    args = parser.parse_args()
    output = args.out_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    days, profiles, baseline, upstream, input_hashes = load_design(args.design_dir)
    batteries, _ = load_configs(args.design_dir)
    if batteries["baseline"] != baseline:
        raise ValueError("Baseline configurations differ")
    known_hash = json.loads(INPUTS.read_text())["forecast_sha256"]
    if digest(FROZEN_FORECAST) != known_hash or upstream["forecast_input_sha256"] != known_hash:
        raise ValueError("Use the frozen evaluation forecast to generate the manuscript design")
    code_files = (
        Path(__file__).resolve(), OPTIMIZER_PATH, ROOT / "src/experiments/eneres_bess.py",
        ROOT / "src/experiments/eneres_sensitivity.py", ROOT / "src/experiments/eneres_shift.py",
    )
    validation_hash = digest(args.validation_forecasts) if args.validation_forecasts else None
    adjacent = None
    if args.validation_forecasts:
        adjacent = adjacent_forecasts(days, profiles, args.validation_forecasts)
    solver = SolverSettings().make_solver()
    if not solver.available():
        raise RuntimeError("Bundled CBC is unavailable")
    binary = Path(solver.path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {config: pool.submit(solve_config, stage, config, days, profiles, batteries[config])
                    for config in CONFIG_IDS}
            results = {config: job.result() for config, job in jobs.items()}
        metrics = [row for config in CONFIG_IDS for row in results[config][0]]
        validations = [row for config in CONFIG_IDS for row in results[config][1]]
        if len({row["case_id"] for row in metrics}) != 3060 or len(validations) != 3060:
            raise ValueError("Incomplete circular grid")
        write_csv(stage / "circular_daily_metrics.csv", metrics)
        extra = solve_noncircular(stage, days, profiles, baseline, adjacent) if adjacent else []
        if adjacent and len(extra) != 320:
            raise ValueError("Incomplete non-circular grid")
        with gzip.open(stage / "circular.csv.gz", "wt", encoding="utf-8", newline="") as target:
            for index, config in enumerate(CONFIG_IDS):
                part = stage / f"{config}.csv.gz"
                with gzip.open(part, "rt", encoding="utf-8", newline="") as source:
                    if index:
                        next(source)
                    shutil.copyfileobj(source, target)
                part.unlink()
        with gzip.open(stage / "solver_validation.json.gz", "wt", encoding="utf-8") as handle:
            json.dump({"circular": validations, "noncircular": extra}, handle, allow_nan=False)
        manifest = {
            "design_sha256": {Path(path).name: value for path, value in input_hashes.items()},
            "evaluation_forecast_sha256": known_hash,
            "validation_forecast_sha256": validation_hash,
            "code_sha256": {str(path.relative_to(ROOT)): digest(path) for path in code_files},
            "solver": {"pulp_version": pulp.__version__, "binary_sha256": digest(binary),
                       "configuration": solver.toDict(),
                       "banner": subprocess.check_output([str(binary), "-stop"], text=True)},
            "charge_tiebreak": CHARGE_TIEBREAK,
            "circular_cases": len(metrics), "new_noncircular_cases": len(extra),
            "outputs_sha256": {path.name: digest(path) for path in sorted(stage.iterdir()) if path.is_file()},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f"Saved {len(metrics)} circular and {len(extra)} new non-circular cases to {output}")


if __name__ == "__main__":
    main()
