# BESS peak-shaving sensitivity to circular shifts of demand forecasts

This repository reproduces the numerical experiment (Experiment 2) of the
revised IEEE Access manuscript. It uses the original-scale Tokyo-area demand
published by TEPCO Power Grid and a hypothetical aggregate BESS.

## Reproduce the revised results

Use Python 3.12. The requirements pin the numerical libraries, including
PuLP 3.3.0 and its bundled CBC solver, and the manuscript's Matplotlib 3.9.4.
The manuscript reference environment was macOS arm64, Python 3.12.13 and
CBC 2.10.3. The numerical checks below also passed on Linux x86-64, Python
3.12.14 and CBC 2.10.3.

```sh
python3.12 -m venv .venv-revision
source .venv-revision/bin/activate
python -m pip install -r revision/requirements.txt
python revision/scripts/reproduce.py \
    --raw-dir data/tepco/revision --out-dir data/output/revised --download
python revision/scripts/verify_outputs.py data/output/revised
```

The run directory must be new. Keep completed runs and choose a different
`--out-dir` when repeating a run. To run without network access, omit
`--download` and point `--raw-dir` at the official TEPCO input files
described below. With `--main-only`, the pipeline skips the BESS and lambda
sweeps. Pass the same flag to `verify_outputs.py` for this run.

| Output | Path within the run |
| --- | --- |
| Fig. 5, reduction distributions over 17 shifts | `figures/fig5.pdf` and `fig5.svg` |
| Fig. 6, three unshifted planning inputs | `figures/fig6.pdf` and `fig6.svg` |
| Fig. 7, paired daily changes from three ex post corrections | `figures/fig7.pdf` and `fig7.svg` |
| Fig. 8, demand, BESS power and SoC for 3 March 2026 | `figures/fig8.pdf` and `fig8.svg` |
| Tables 3 and 5, forecast errors and peak-reduction statistics | `tables/table3.csv`, `tables/table5.csv` |
| Tables S1–S3, lambda, BESS and seasonal statistics | `tables/tableS1.csv` through `tableS3.csv` |

The run also saves selected dates, interval-level schedules, daily metrics,
input hashes, and CBC logs. Verification checks the tabulated values and the
figure statistics at the precision printed in the revised manuscript. The
observed CBC wall-clock times depend on the host.

## Shift extensions

After the main run, use its `design/` directory to solve the full circular
grid of 9 BESS settings × 17 shifts × 20 days and 320 additional baseline
cases using non-circular shifts. Both methods share the 20 zero-shift plans.

```sh
python revision/scripts/run_shift_extensions.py \
    --design-dir data/output/revised/design --out-dir data/output/shift-extensions \
    --validation-forecasts revision/data/lstm_validation_boundary.csv
python revision/scripts/summarize_shift_extensions.py \
    data/output/shift-extensions/circular.csv.gz data/output/shift-tables \
    --noncircular data/output/shift-extensions/noncircular.csv.gz
python revision/scripts/verify_shift_extensions.py data/output/shift-tables
```

The run stores interval schedules, daily metrics, both CBC logs per solve,
independent constraint checks, and input and output checksums. The runner
retries only when the first solve is proven optimal and CBC reports an
infeasibility or unboundedness during second-stage integer preprocessing.
It keeps the initial logs and disables integer preprocessing only in the
second stage of that retry. Both stages must prove optimality.

The analysis writes the paired non-circular comparison
(`boundary_comparison_by_shift.csv`), the baseline delay table
(`baseline_shift_by_delay.csv`), the full grid (`shift_delay_table.csv`)
and case-level results (`daily_changes.csv`). `summary.json` reports
amplification counts, peak timing and shift rankings. An amplified peak
exceeds the uncontrolled peak by more than 0.05 kW. The check covers all
918 circular table cells and the recorded non-circular comparison at its
reported precision. At zero execution delay, 85 of 320 circular cases and
84 of 320 non-circular cases amplify the peak in the baseline BESS. For
circular-only reproduction, omit
`--validation-forecasts` and `--noncircular`, and add `--circular-only` to
the verification command. The analysis accepts optional
`--expected-sha256` and `--expected-noncircular-sha256` to check schedule
inputs before reading them.

### Boundary inputs and delay assumptions

Non-circular shifts use forecasts from the previous day for delays and the
following day for advances. The latter makes this a retrospective check.
The April 1, 2025 cases with positive shifts use eight forecast values
from March 31, 20:00–23:30 JST, outside the frozen evaluation period.
The [boundary fixture](revision/data/lstm_validation_boundary.csv)
contains exactly those eight frozen predictions from the same fitted LSTM
that produced the evaluation forecasts. The values were extracted from
the archived interval schedules and cross-checked across all 36 uses in
the eight positive-shift cases. All other forecast inputs come from the
frozen evaluation fixture. The pipeline needs no LSTM retraining to
reproduce either shift experiment. An archived validation forecast can
also be supplied as a CSV with `timestamp` and `lstm_forecast_kw` columns
and ISO 8601 timestamps in JST with a `+09:00` offset.

The delay grid uses 0, 1, 2, 5, 10 and 15 minutes. A delay of `d` minutes
uses the previous command for the first `d` minutes of each 30-minute
interval and the current command for the remainder. The initial command
is zero by default. Repeat the analysis with `--start wrap` and a new
output directory to use the last command of the same day at the start.
The fixed plans are evaluated over the same 48 intervals. This
calculation models neither telemetry delay nor physical battery response
and does not re-optimize or re-check the delayed state-of-charge trajectory.

## Inputs and evaluation

- The official source URLs and archive checksums are listed in
  [the input manifest](revision/data/inputs.json). For an offline run place
  `AREA_YYYYMM.zip` files under `<raw-dir>/primary/` and
  `eria_jukyu_202506_03.csv` under `<raw-dir>/supplement/`. A flat directory
  containing these same files also works. TEPCO archives are downloaded from
  the provider or supplied locally.
- The 30-minute interval-energy records (`AREA_JISEKI`, April 2022 to March
  2026) are converted from kWh to average kW. The 38 intervals on 14 June 2025,
  05:00–24:00 JST, use the separate official mean-power series. The assembled
  series is checked against the manuscript snapshot before case selection.
  If the provider has revised the source values and the snapshot check fails,
  supply the original archives at `--raw-dir`.
- Each season contributes the five evaluation-year dates with the largest
  uncontrolled daily peak. The earlier date breaks a tie. All dates are
  selected from actual demand, before reading the forecasts. The supplied
  LSTM forecast fixture contains timestamps and the frozen forecasts only.
  Seasonal naïve input is computed from the same slots one week earlier.
- Use `--retrain` to train the LSTM from the official data and run the full
  pipeline with the resulting predictions. Training uses April 2022–March
  2024, validation uses April 2024–March 2025, and evaluation uses April
  2025–March 2026, all in JST. It uses seed 42, two CPU threads, and early
  stopping with a patience of 12 epochs. The manuscript run selected epoch
  44. The independent [Linux training history](revision/data/lstm_training_history_linux.csv)
  also selects epoch 44 and stops at epoch 56. It used Python 3.12.14,
  NumPy 2.2.6 and PyTorch 2.7.0+cpu. Evaluation predictions from that run
  differ from the frozen evaluation forecasts by up to about 19.37 kW. Use the
  frozen forecasts for manuscript reproduction. To reproduce the training
  run alone with a prepared demand series, use
  `python revision/scripts/train_eneres_forecast.py --prepared-dir data/output/revised/prepared --out-dir data/output/retrained-forecast`.
- The baseline BESS is 11.4012 GW and 45.6048 GWh, with equal initial and
  terminal SoC of 50% and 85% round-trip efficiency. The values retain the
  fixed settings of the preceding regional-scale experiment. They were not
  resized using the expanded demand history. The daily runs use the
  same two-stage MILP, 30-minute slots, `lambda = 1e-4`, and the fixed
  schedule applied to actual demand. The main run tests the additional
  BESS settings at zero shift. The shift extensions cross all nine
  settings with all 17 shifts. The lambda sweep uses the baseline BESS.
- Circular shifting displaces the whole forecast, including wraparound at
  the day boundary. Perfect foresight and the ex post corrections use
  evaluation-day actuals as diagnostic inputs. The separate DERMS staging
  experiment is outside the scope of this reproduction.

The earlier single-day experiment is retained in
[the initial-submission instructions](docs/initial-submission.md).
