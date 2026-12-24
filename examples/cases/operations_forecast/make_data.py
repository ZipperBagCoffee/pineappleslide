"""Weekly demand for three years (156 weeks), to forecast the next 12 weeks.

Planted answer: a steady upward trend (+2.5 units a week), a yearly season that
peaks in early December (180 units above and below the trend), and five promotion
weeks that stand far above their neighbours. The data ends just before a seasonal
peak, so the next 12 weeks rise to the peak and then fall.

Run with no argument to rewrite data.csv and expected.yaml next to this file,
or pass a folder to write them there.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import GENERATED_HEADER, target_dir, write_csv, write_yaml  # noqa: E402

SEED = 20261205
FIRST_WEEK, N_WEEKS, HORIZON = "2023-12-04", 156, 12      # weeks start on Monday
LEVEL, SLOPE_PER_WEEK = 1200.0, 2.5                       # units in week 0, added units per week
SEASON_AMPLITUDE, SEASON_PEAK_DAY_OF_YEAR = 180.0, 340    # peak around 6 December
DAYS_PER_YEAR = 365.25
NOISE_SD = 35.0
PROMOTION_LIFT = {18: 1.35, 44: 1.40, 70: 1.30, 109: 1.45, 131: 1.38}   # week index: multiplier
MISSING_WEEKS = [33, 83]                                  # week indexes with no value recorded
DUPLICATED_WEEK = 57                                      # week index exported twice
NEIGHBOUR_WEEKS = 4                                       # weeks on each side used to size a spike


def expected_units(week_start: pd.Timestamp, index: int) -> float:
    """Planted mean demand of a week: trend plus yearly season, no promotion and no noise."""
    angle = 2 * math.pi * (week_start.day_of_year - SEASON_PEAK_DAY_OF_YEAR) / DAYS_PER_YEAR
    return LEVEL + SLOPE_PER_WEEK * index + SEASON_AMPLITUDE * math.cos(angle)


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    weeks = pd.date_range(FIRST_WEEK, periods=N_WEEKS, freq="7D")
    noise = rng.normal(0, NOISE_SD, size=N_WEEKS)
    units = []
    for index, week in enumerate(weeks):
        value = (expected_units(week, index) + noise[index]) * PROMOTION_LIFT.get(index, 1.0)
        units.append("" if index in MISSING_WEEKS else str(round(value)))
    frame = pd.DataFrame({"week_start": weeks.strftime("%Y-%m-%d"), "units": units})
    # Flaws a real export has: two weeks with no value, one week exported twice.
    frame = pd.concat([frame, frame.iloc[[DUPLICATED_WEEK]]], ignore_index=True)
    return frame.sort_values("week_start", kind="stable").reset_index(drop=True)


def measure(frame: pd.DataFrame) -> dict:
    """Plain formulas on the rows of data.csv, after dropping exact duplicate rows."""
    rows = frame.drop_duplicates().reset_index(drop=True)
    units = pd.to_numeric(rows["units"]).to_numpy(dtype=float)            # NaN where missing
    index = np.arange(len(rows))
    day = pd.to_datetime(rows["week_start"]).dt.day_of_year.to_numpy()

    # Least squares of units on [1, week index, cos, sin of the yearly angle], without promotion and missing weeks.
    regular = ~np.isnan(units) & ~np.isin(index, list(PROMOTION_LIFT))
    angle = 2 * math.pi * day / DAYS_PER_YEAR
    design = np.column_stack([np.ones(len(rows)), index, np.cos(angle), np.sin(angle)])
    level, slope, cos_part, sin_part = np.linalg.lstsq(design[regular], units[regular], rcond=None)[0]
    peak_day = math.degrees(math.atan2(sin_part, cos_part)) % 360 / 360 * DAYS_PER_YEAR
    residual_sd = float(np.std(units[regular] - design[regular] @ [level, slope, cos_part, sin_part], ddof=4))

    spikes = []
    for week in PROMOTION_LIFT:
        near = [k for k in range(week - NEIGHBOUR_WEEKS, week + NEIGHBOUR_WEEKS + 1) if k != week]
        typical = float(np.nanmedian(units[near]))
        spikes.append({"week_start": rows["week_start"][week], "units": int(units[week]),
                       "median_of_neighbours": round(typical, 1),
                       "ratio_to_neighbours": round(units[week] / typical, 4)})

    years = {f"year_{k + 1}": units[52 * k: 52 * (k + 1)] for k in range(3)}
    holdout = np.arange(len(rows) - HORIZON, len(rows))
    actual = units[holdout]
    return {
        "basis": "rows of data.csv after dropping exact duplicate rows; fits and means skip weeks with no value; "
                 "the trend and season fit also skips the five promotion weeks",
        "weeks": len(rows),
        "first_week": rows["week_start"].iloc[0],
        "last_week": rows["week_start"].iloc[-1],
        "mean_units_by_year": {name: round(float(np.nanmean(values)), 2) for name, values in years.items()},
        "least_squares_fit": {
            "level_units": round(float(level), 2),
            "slope_units_per_week": round(float(slope), 4),
            "season_amplitude_units": round(math.hypot(cos_part, sin_part), 2),
            "season_peak_day_of_year": round(peak_day, 1),
            "residual_sd_units": round(residual_sd, 2),
        },
        "spike_weeks": spikes,
        "last_12_weeks": {
            "definition": "the last 12 weeks of data.csv are held out; naive repeats the value of the week "
                          "before them; seasonal naive uses the value 52 weeks earlier; error = mean absolute error",
            "first_week": rows["week_start"][holdout[0]],
            "actual_units": [int(v) for v in actual],
            "actual_total_units": int(actual.sum()),
            "naive_mean_abs_error": round(float(np.mean(np.abs(actual - units[holdout[0] - 1]))), 2),
            "seasonal_naive_mean_abs_error": round(float(np.mean(np.abs(actual - units[holdout - 52]))), 2),
        },
    }


def truth() -> dict:
    last = pd.Timestamp(FIRST_WEEK) + pd.Timedelta(weeks=N_WEEKS - 1)
    future = [(last + pd.Timedelta(weeks=step), N_WEEKS - 1 + step) for step in range(1, HORIZON + 1)]
    means = [round(expected_units(week, index), 1) for week, index in future]
    return {
        "design": "units = level + slope x week index + amplitude x cos(yearly angle) + normal noise, "
                  "then multiplied by the lift in promotion weeks",
        "level_units": LEVEL,
        "slope_units_per_week": SLOPE_PER_WEEK,
        "slope_units_per_year": round(SLOPE_PER_WEEK * DAYS_PER_YEAR / 7, 2),
        "season_amplitude_units": SEASON_AMPLITUDE,
        "season_peak_day_of_year": SEASON_PEAK_DAY_OF_YEAR,
        "noise_sd_units": NOISE_SD,
        "promotion_weeks": [
            {"week_start": (pd.Timestamp(FIRST_WEEK) + pd.Timedelta(weeks=index)).strftime("%Y-%m-%d"),
             "lift_multiplier": lift}
            for index, lift in PROMOTION_LIFT.items()
        ],
        "next_12_weeks": {
            "note": "planted mean demand with no promotion; actual weeks would scatter around it by the noise",
            "week_start": [week.strftime("%Y-%m-%d") for week, _ in future],
            "mean_units": means,
            "total_units": round(sum(means), 1),
            "peak_week": future[int(np.argmax(means))][0].strftime("%Y-%m-%d"),
        },
        "not_planted": "no change of trend, no change in the size of the season, no promotion in the next 12 weeks",
    }


REFERENCE_STEPS = [
    "Update forecast", "Review inventory position", "Calculate order quantity",
    "Approve order", "Place purchase order", "Receive and check goods",
]


def expected(frame: pd.DataFrame) -> dict:
    deduplicated = frame.drop_duplicates()
    realized, planted = measure(frame), truth()
    fit, future, held = realized["least_squares_fit"], planted["next_12_weeks"], realized["last_12_weeks"]
    return {
        "case": "operations_forecast",
        "format_version": 1,
        "domain": "operations, demand forecasting",
        "seed": SEED,
        "data": {"file": "data.csv", "rows": len(frame), "columns": list(frame.columns)},
        "truth": planted,
        "realized": realized,
        "conclusion": {
            "statement": f"Plan for about {future['total_units'] / HORIZON:,.0f} units a week over the next 12 weeks "
                         f"(about {future['total_units']:,.0f} in total): demand keeps growing by roughly "
                         f"{fit['slope_units_per_week'] * 52:.0f} units a year, stays near its seasonal peak "
                         "through December and then falls back.",
            "keys": {
                "measure": "units",
                "horizon_weeks": HORIZON,
                "trend_direction": "increase",
                "seasonal": True,
                "season_peak": "early December",
                "next_12_weeks_shape": "near the seasonal peak through December, then falls",
                "next_12_weeks_peak_week": future["peak_week"],
                "interval_kind": "prediction",
                "beats_naive_forecasts": True,
            },
        },
        "standard_charts": [
            {"name": "forecast line with prediction interval bands after the history (fan chart)",
             "catalog_id": "SPC-042", "source": "research doc 05 section 3 row 2"},
            {"name": "forecast accuracy against the naive forecast on held-out weeks",
             "catalog_id": "SPC-067", "source": "research doc 05 section 3 rows 6 and 8, section 4.2 (baselines)"},
        ],
        "planted_facts": [
            {"id": "upward_trend", "fact_type": "F08",
             "description": "demand grows steadily over the three years",
             "where": {"measure": "units", "breakdown": "week_start", "from": realized["first_week"],
                       "to": realized["last_week"]}},
            {"id": "yearly_season", "fact_type": "F10",
             "description": "demand repeats every year, highest in early December and lowest in early June",
             "where": {"measure": "units", "period": "1 year", "peak": "early December"}},
            {"id": "promotion_spikes", "fact_type": "F11",
             "description": "five promotion weeks stand far above the weeks around them (planted lift 30 % to 45 %)",
             "where": {"measure": "units", "week_start": [spike["week_start"] for spike in realized["spike_weeks"]]}},
        ],
        "planted_diagram": {
            "source_file": "reference.txt",
            "kind": "process",
            "steps_in_order": REFERENCE_STEPS,
            "loops": [
                {"from": "Approve order", "to": "Calculate order quantity", "when": "the order is above the budget limit"},
                {"from": "Receive and check goods", "to": "Update forecast", "when": "the next weekly cycle starts"},
            ],
        },
        "tolerance": {
            "proposed": True,
            "note": "Proposed by the example author. The future has no realized values, so the forecast is "
                    "judged against the planted means.",
            "forecast_total_next_12_weeks": {"value": "truth.next_12_weeks.total_units", "rel": 0.03},
            "forecast_total_basis": "3 % passes a fit of trend plus yearly season and fails repeating the values "
                                    "of 52 weeks earlier, which misses a year of growth and repeats a promotion "
                                    "(both checked in tests/engine/test_examples_data.py)",
            "interval_must_contain_truth": ["truth.next_12_weeks.mean_units (each week, 95 % prediction interval)"],
            "holdout_error_must_be_below": ["realized.last_12_weeks.naive_mean_abs_error",
                                            "realized.last_12_weeks.seasonal_naive_mean_abs_error"],
            "match_realized": [
                {"value": "realized.last_12_weeks.naive_mean_abs_error", "abs": 0.01},
                {"value": "realized.last_12_weeks.seasonal_naive_mean_abs_error", "abs": 0.01},
                {"value": "realized.least_squares_fit.slope_units_per_week", "abs": 0.5,
                 "for": "the engine's trend slope"},
            ],
            "match_realized_basis": "naive errors are plain arithmetic on the same held-out weeks; 0.5 units a "
                                    "week allows for a different trend estimator",
            "spikes_must_be_found": len(PROMOTION_LIFT),
        },
        "quality": {
            "rows_in_file": len(frame),
            "duplicate_rows": len(frame) - len(deduplicated),
            "rows_after_removing_duplicates": len(deduplicated),
            "duplicate_key": "week_start",
            "missing_values_in_file": {"units": int((frame["units"] == "").sum())},
            "missing_weeks": list(frame.loc[frame["units"] == "", "week_start"]),
            "note": "the missing weeks are present as rows with an empty units cell; they are placed by hand "
                    "away from the promotion weeks and the last 12 weeks",
        },
    }


def main() -> None:
    out = target_dir(__file__)
    frame = build()
    write_yaml(expected(frame), out / "expected.yaml", GENERATED_HEADER)
    write_csv(frame, out / "data.csv")
    print(f"wrote {out / 'data.csv'} ({len(frame)} rows) and expected.yaml")


if __name__ == "__main__":
    main()
