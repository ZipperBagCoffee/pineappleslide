"""Two-arm randomized trial with a time-to-event outcome and censoring: 600 patients.

Planted answer: treatment lowers the hazard of progression or death by 30 %
(hazard ratio 0.70) and the ratio is the same in every subgroup. Older patients
and patients with ECOG status 1 do worse in both arms.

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
from _common import GENERATED_HEADER, fixed, target_dir, write_csv, write_yaml  # noqa: E402

SEED = 20261204
N_PATIENTS = 600                                   # 300 per arm
HAZARD_RATIO = 0.70                                # treatment against control, every subgroup
REFERENCE_MEDIAN_MONTHS = 14.0                     # control, under 65, ECOG 0
HAZARD_MULTIPLIER = {"age_65_or_over": 1.15, "ecog_1": 1.30}
SHARE = {"age_65_or_over": 0.45, "female": 0.48, "ecog_1": 0.40}
ACCRUAL_MONTHS, CUTOFF_MONTH = 18.0, 30.0          # entry spread evenly; analysis 30 months after the first patient
DROPOUT_RATE_PER_MONTH = 0.004
AT_RISK_MONTHS = [0, 6, 12, 18, 24]
SUBGROUPS = {"age_group": ["under_65", "65_or_over"], "sex": ["female", "male"], "ecog_status": [0, 1]}
N_DUPLICATE_ROWS, N_MISSING_SEX, N_MISSING_ECOG = 3, 5, 4


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    treated = rng.permutation(np.repeat([0, 1], N_PATIENTS // 2))
    older = rng.random(N_PATIENTS) < SHARE["age_65_or_over"]
    female = rng.random(N_PATIENTS) < SHARE["female"]
    ecog = (rng.random(N_PATIENTS) < SHARE["ecog_1"]).astype(int)

    hazard = (math.log(2) / REFERENCE_MEDIAN_MONTHS
              * np.where(older, HAZARD_MULTIPLIER["age_65_or_over"], 1.0)
              * np.where(ecog == 1, HAZARD_MULTIPLIER["ecog_1"], 1.0)
              * np.where(treated == 1, HAZARD_RATIO, 1.0))
    event_time = rng.exponential(1 / hazard)
    follow_up = CUTOFF_MONTH - rng.uniform(0, ACCRUAL_MONTHS, size=N_PATIENTS)       # administrative censoring
    censor_time = np.minimum(follow_up, rng.exponential(1 / DROPOUT_RATE_PER_MONTH, size=N_PATIENTS))

    frame = pd.DataFrame({
        "patient_id": [f"P{i:04d}" for i in range(1, N_PATIENTS + 1)],
        "arm": np.where(treated == 1, "treatment", "control"),
        "age_group": np.where(older, "65_or_over", "under_65"),
        "sex": np.where(female, "female", "male"),
        "ecog_status": ecog.astype(str),
        "time_months": np.maximum(np.minimum(event_time, censor_time).round(2), 0.01),
        "event": (event_time <= censor_time).astype(int),
    })
    # Flaws a real trial export has: a few baseline values not recorded, a few rows exported twice.
    frame.loc[rng.choice(N_PATIENTS, size=N_MISSING_SEX, replace=False), "sex"] = ""
    frame.loc[rng.choice(N_PATIENTS, size=N_MISSING_ECOG, replace=False), "ecog_status"] = ""
    copies = frame.iloc[rng.choice(N_PATIENTS, size=N_DUPLICATE_ROWS, replace=False)]
    frame = pd.concat([frame, copies], ignore_index=True)
    return frame.sort_values("patient_id", kind="stable").reset_index(drop=True)


def median_survival(time: np.ndarray, event: np.ndarray) -> float | None:
    """Kaplan-Meier median: the first event time at which the survival estimate is 0.5 or lower."""
    survival = 1.0
    for moment in np.unique(time[event == 1]):
        survival *= 1 - np.sum((time == moment) & (event == 1)) / np.sum(time >= moment)
        if survival <= 0.5:
            return round(float(moment), 2)
    return None                                    # not reached


def arm_summary(part: pd.DataFrame) -> dict:
    time, event = part["time_months"].to_numpy(), part["event"].to_numpy()
    return {
        "patients": len(part),
        "events": int(event.sum()),
        "censored": int(len(part) - event.sum()),
        "person_months": round(float(time.sum()), 2),
        "events_per_100_person_months": round(float(event.sum() / time.sum() * 100), 4),
        "median_months": median_survival(time, event),
        "at_risk": [int(np.sum(time >= month)) for month in AT_RISK_MONTHS],
    }


def rate_ratio(part: pd.DataFrame) -> float:
    """Events per person-month in treatment divided by the same in control."""
    rate = {arm: g["event"].sum() / g["time_months"].sum() for arm, g in part.groupby("arm")}
    return round(float(rate["treatment"] / rate["control"]), 4)


def measure(frame: pd.DataFrame) -> dict:
    """Plain formulas on the rows of data.csv, after dropping exact duplicate rows."""
    rows = frame.drop_duplicates()
    by_subgroup = {}
    for column, levels in SUBGROUPS.items():
        for level in levels:
            part = rows[rows[column] == str(level)]
            counts = part.groupby("arm")["event"].agg(["size", "sum"])
            by_subgroup[f"{column}={level}"] = {
                "patients_control": int(counts.loc["control", "size"]),
                "patients_treatment": int(counts.loc["treatment", "size"]),
                "events_control": int(counts.loc["control", "sum"]),
                "events_treatment": int(counts.loc["treatment", "sum"]),
                "rate_ratio": rate_ratio(part),
            }
    return {
        "basis": "rows of data.csv after dropping exact duplicate rows; rate ratio = events per person-month, "
                 "treatment over control; subgroup figures skip rows where that baseline value is missing",
        "at_risk_months": AT_RISK_MONTHS,
        "control": arm_summary(rows[rows["arm"] == "control"]),
        "treatment": arm_summary(rows[rows["arm"] == "treatment"]),
        "rate_ratio": rate_ratio(rows),
        "by_subgroup": by_subgroup,
    }


def expected(frame: pd.DataFrame) -> dict:
    deduplicated = frame.drop_duplicates()
    realized = measure(frame)
    control, treatment = realized["control"], realized["treatment"]
    ratios = [item["rate_ratio"] for item in realized["by_subgroup"].values()]
    return {
        "case": "clinical_survival",
        "format_version": 1,
        "domain": "clinical trial, survival analysis",
        "seed": SEED,
        "data": {"file": "data.csv", "rows": len(frame), "columns": list(frame.columns)},
        "truth": {
            "design": "1:1 randomization; exponential time to event; hazard = reference hazard x multipliers; "
                      "patients enter evenly over the accrual period and are followed to the cutoff",
            "hazard_ratio": HAZARD_RATIO,
            "hazard_ratio_in_every_subgroup": HAZARD_RATIO,
            "hazard_ratio_is": "conditional on age group and ECOG status; an unadjusted estimate can sit "
                               "slightly closer to 1",
            "reference_median_months": REFERENCE_MEDIAN_MONTHS,
            "hazard_multiplier": HAZARD_MULTIPLIER,
            "baseline_share": SHARE,
            "accrual_months": ACCRUAL_MONTHS,
            "cutoff_month": CUTOFF_MONTH,
            "dropout_rate_per_month": DROPOUT_RATE_PER_MONTH,
            "not_planted": "no effect of sex, no treatment-by-subgroup interaction, hazards are proportional",
        },
        "realized": realized,
        "conclusion": {
            "statement": f"Treatment lowered the risk of progression or death by about "
                         f"{(1 - realized['rate_ratio']) * 100:.0f}% (ratio {realized['rate_ratio']:.2f}; median "
                         f"{treatment['median_months']:.1f} against {control['median_months']:.1f} months), and "
                         "every subgroup points the same way.",
            "keys": {
                "measure": "time_months with event",
                "direction": "decrease",
                "direction_of": "hazard of the event in treatment against control",
                "winner": "treatment",
                "interval_excludes_one": True,
                "same_direction_in_every_subgroup": max(ratios) < 1,
                "causal_wording_allowed": True,
            },
        },
        "standard_charts": [
            {"name": "Kaplan-Meier survival curves with a number-at-risk table", "catalog_id": "SPC-101",
             "source": "research doc 04 section 3 (time to event)"},
            {"name": "subgroup forest plot", "catalog_id": "SPC-108",
             "source": "research doc 04 section 3 (is the effect consistent across subgroups)"},
        ],
        "planted_facts": [
            {"id": "survival_difference", "fact_type": "F02",
             "description": "the event comes later in the treatment arm; the hazard ratio is below 1",
             "where": {"measure": "time_months with event", "breakdown": "arm", "focus": "treatment vs control"}},
            {"id": "subgroup_consistency", "fact_type": "F18",
             "description": "the ratio is below 1 in each of the six subgroups",
             "where": {"breakdown": "age_group, sex, ecog_status", "focus": list(realized["by_subgroup"])}},
        ],
        "tolerance": {
            "proposed": True,
            "note": "Proposed by the example author. The engine is expected to report a Cox hazard ratio; "
                    "the realized rate ratio is its plain-formula counterpart for exponential data.",
            "match_realized": [
                {"value": "realized.rate_ratio", "abs": 0.05, "for": "the engine's unadjusted hazard ratio"},
                {"value": "realized.control.median_months", "abs": 0.01},
                {"value": "realized.treatment.median_months", "abs": 0.01},
                {"value": "realized.control.at_risk", "abs": 0},
                {"value": "realized.treatment.at_risk", "abs": 0},
            ],
            "match_realized_basis": "0.05 covers the gap between a rate ratio and a Cox estimate (checked in "
                                    "tests/engine/test_examples_data.py); medians and at-risk counts are exact",
            "interval_must_contain_truth": ["truth.hazard_ratio"],
        },
        "quality": {
            "rows_in_file": len(frame),
            "duplicate_rows": len(frame) - len(deduplicated),
            "rows_after_removing_duplicates": len(deduplicated),
            "duplicate_key": "patient_id",
            "missing_values_in_file": {"sex": int((frame["sex"] == "").sum()),
                                       "ecog_status": int((frame["ecog_status"] == "").sum())},
            "note": "duplicates are exact copies of a patient's row; a missing baseline value is an empty cell",
        },
    }


def main() -> None:
    out = target_dir(__file__)
    frame = build()
    write_yaml(expected(frame), out / "expected.yaml", GENERATED_HEADER)
    frame["time_months"] = fixed(frame["time_months"], 2)
    write_csv(frame, out / "data.csv")
    print(f"wrote {out / 'data.csv'} ({len(frame)} rows) and expected.yaml")


if __name__ == "__main__":
    main()
