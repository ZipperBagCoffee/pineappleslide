"""Checkout A/B test: about 40,000 users randomly assigned to control or treatment.

Planted answer: the new checkout raises conversion from 10.0 % to 11.5 % of users
(+1.5 points), in the same direction on every device. The value of an order, once
a user buys, is the same in both groups.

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

SEED = 20261201
N_USERS = 40_000
START_DATE, N_DAYS = "2026-10-05", 14            # two full weeks, Monday to Sunday
DEVICES = ["desktop", "mobile", "tablet"]
DEVICE_SHARE = [0.40, 0.50, 0.10]
CONTROL_RATE = {"desktop": 0.125, "mobile": 0.082, "tablet": 0.090}      # weighted: 0.100
TREATMENT_RATE = {"desktop": 0.140, "mobile": 0.096, "tablet": 0.110}    # weighted: 0.115
ORDER_VALUE_MEAN, ORDER_VALUE_SIGMA = 62.0, 0.55   # lognormal; same in both groups
N_DUPLICATE_ROWS, N_MISSING_DEVICE = 15, 40
Z95 = 1.959964                                    # 97.5th percentile of the standard normal


def weighted(rates: dict[str, float]) -> float:
    return sum(share * rates[device] for device, share in zip(DEVICES, DEVICE_SHARE))


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    device = rng.choice(DEVICES, size=N_USERS, p=DEVICE_SHARE)
    variant = rng.choice(["control", "treatment"], size=N_USERS)          # 50/50 by design
    day = rng.integers(0, N_DAYS, size=N_USERS)
    rate = np.where(
        variant == "treatment",
        pd.Series(device).map(TREATMENT_RATE).to_numpy(),
        pd.Series(device).map(CONTROL_RATE).to_numpy(),
    )
    converted = (rng.random(N_USERS) < rate).astype(int)
    mu = math.log(ORDER_VALUE_MEAN) - ORDER_VALUE_SIGMA**2 / 2             # so the mean is ORDER_VALUE_MEAN
    order_value = np.where(converted == 1, rng.lognormal(mu, ORDER_VALUE_SIGMA, size=N_USERS).round(2), 0.0)

    frame = pd.DataFrame({
        "user_id": [f"U{i:06d}" for i in range(1, N_USERS + 1)],
        "exposure_date": (pd.Timestamp(START_DATE) + pd.to_timedelta(day, unit="D")).strftime("%Y-%m-%d"),
        "device": device,
        "variant": variant,
        "converted": converted,
        "order_value": order_value,
    })
    # Flaws a real export has: a few users with no device recorded, a few rows exported twice.
    frame.loc[rng.choice(N_USERS, size=N_MISSING_DEVICE, replace=False), "device"] = ""
    copies = frame.iloc[rng.choice(N_USERS, size=N_DUPLICATE_ROWS, replace=False)]
    frame = pd.concat([frame, copies], ignore_index=True)
    return frame.sort_values(["exposure_date", "user_id"], kind="stable").reset_index(drop=True)


def measure(frame: pd.DataFrame) -> dict:
    """Plain formulas on the rows of data.csv, after dropping exact duplicate rows."""
    rows = frame.drop_duplicates()
    groups = {name: rows[rows["variant"] == name] for name in ("control", "treatment")}
    users = {name: len(g) for name, g in groups.items()}
    conversions = {name: int(g["converted"].sum()) for name, g in groups.items()}
    rate = {name: conversions[name] / users[name] for name in groups}
    diff = rate["treatment"] - rate["control"]
    se = math.sqrt(sum(rate[name] * (1 - rate[name]) / users[name] for name in groups))
    expected = len(rows) / 2
    chi_square = sum((users[name] - expected) ** 2 / expected for name in groups)

    by_device = {}
    for device in DEVICES:
        part = {name: g[g["device"] == device] for name, g in groups.items()}
        rates = {name: float(p["converted"].mean()) for name, p in part.items()}
        by_device[device] = {
            "users_control": len(part["control"]),
            "users_treatment": len(part["treatment"]),
            "rate_control": round(rates["control"], 6),
            "rate_treatment": round(rates["treatment"], 6),
            "difference_points": round((rates["treatment"] - rates["control"]) * 100, 4),
        }
    return {
        "basis": "rows of data.csv after dropping exact duplicate rows; device figures skip rows with no device",
        "users": users,
        "conversions": conversions,
        "conversion_rate": {name: round(rate[name], 6) for name in groups},
        "difference_points": round(diff * 100, 4),
        "relative_lift_pct": round((rate["treatment"] / rate["control"] - 1) * 100, 4),
        "difference_ci95_points": [round((diff - Z95 * se) * 100, 4), round((diff + Z95 * se) * 100, 4)],
        "sample_ratio": {
            "designed_share_per_group": 0.5,
            "chi_square": round(chi_square, 6),
            "p_value": round(math.erfc(math.sqrt(chi_square / 2)), 6),     # chi-square, 1 degree of freedom
        },
        "by_device": by_device,
        "revenue_per_user": {name: round(float(g["order_value"].mean()), 4) for name, g in groups.items()},
        "average_order_value": {
            name: round(float(g.loc[g["converted"] == 1, "order_value"].mean()), 4) for name, g in groups.items()
        },
    }


def expected(frame: pd.DataFrame) -> dict:
    deduplicated = frame.drop_duplicates()
    control, treatment = weighted(CONTROL_RATE), weighted(TREATMENT_RATE)
    realized = measure(frame)
    seen = realized["conversion_rate"]
    return {
        "case": "product_experiment",
        "format_version": 1,
        "domain": "product experimentation",
        "seed": SEED,
        "data": {"file": "data.csv", "rows": len(frame), "columns": list(frame.columns)},
        "truth": {
            "design": "each user is assigned to control or treatment with probability 0.5, independent of device and date",
            "conversion_rate": {"control": round(control, 6), "treatment": round(treatment, 6)},
            "difference_points": round((treatment - control) * 100, 6),
            "relative_lift_pct": round((treatment / control - 1) * 100, 6),
            "device_share": dict(zip(DEVICES, DEVICE_SHARE)),
            "conversion_rate_by_device": {
                device: {"control": CONTROL_RATE[device], "treatment": TREATMENT_RATE[device],
                         "difference_points": round((TREATMENT_RATE[device] - CONTROL_RATE[device]) * 100, 6)}
                for device in DEVICES
            },
            "average_order_value": {"control": ORDER_VALUE_MEAN, "treatment": ORDER_VALUE_MEAN},
            "revenue_per_user": {"control": round(control * ORDER_VALUE_MEAN, 6),
                                 "treatment": round(treatment * ORDER_VALUE_MEAN, 6)},
            "not_planted": "no effect of the day of exposure, no novelty effect, no sample ratio mismatch",
        },
        "realized": realized,
        "conclusion": {
            "statement": f"The new checkout raises conversion from {seen['control']:.1%} to {seen['treatment']:.1%} "
                         f"of users (+{realized['difference_points']:.1f} points), and the gain shows on desktop, "
                         "mobile and tablet alike.",
            "keys": {
                "measure": "converted",
                "direction": "increase",
                "winner": "treatment",
                "interval_excludes_zero": True,
                "same_direction_on_every_device": True,
                "sample_ratio_ok": True,
                "causal_wording_allowed": True,
            },
        },
        "standard_charts": [
            {"name": "difference with confidence interval (lift scorecard, forest format)",
             "catalog_id": "SPC-077", "source": "Airbnb, Experiment Reporting Framework; Statsig documentation"},
            {"name": "effect by segment (device) as a forest", "catalog_id": "SPC-080",
             "source": "Airbnb, Experiments at Airbnb; GrowthBook documentation"},
        ],
        "planted_facts": [
            {"id": "conversion_difference", "fact_type": "F02",
             "description": "treatment converts more users than control",
             "where": {"measure": "converted", "breakdown": "variant", "focus": "treatment vs control"}},
            {"id": "device_consistency", "fact_type": "F18",
             "description": "the difference is positive on all three devices",
             "where": {"measure": "converted", "breakdown": "device", "focus": "desktop, mobile, tablet"}},
            {"id": "order_value_unchanged", "fact_type": "F02",
             "description": "average order value among buyers does not differ by design; revenue per user "
                            "rises only because more users buy",
             "where": {"measure": "order_value", "breakdown": "variant", "focus": "treatment vs control"}},
        ],
        "tolerance": {
            "proposed": True,
            "note": "Rates are fractions, differences are percentage points.",
            "match_realized": [
                {"value": "realized.conversion_rate.control", "abs": 0.0005},
                {"value": "realized.conversion_rate.treatment", "abs": 0.0005},
                {"value": "realized.difference_points", "abs": 0.05},
                {"value": "realized.difference_ci95_points", "abs": 0.1},
            ],
            "match_realized_basis": "covers rounding, the choice of interval formula for two proportions, and "
                                    "whether the duplicate rows are removed",
            "interval_must_contain_truth": ["truth.difference_points"],
        },
        "quality": {
            "rows_in_file": len(frame),
            "duplicate_rows": len(frame) - len(deduplicated),
            "rows_after_removing_duplicates": len(deduplicated),
            "duplicate_key": "user_id",
            "missing_values_in_file": {"device": int((frame["device"] == "").sum())},
            "note": "duplicates are exact copies of a user's row; a missing device is an empty cell",
        },
    }


def main() -> None:
    out = target_dir(__file__)
    frame = build()
    write_yaml(expected(frame), out / "expected.yaml", GENERATED_HEADER)
    frame["order_value"] = fixed(frame["order_value"], 2)
    write_csv(frame, out / "data.csv")
    print(f"wrote {out / 'data.csv'} ({len(frame)} rows) and expected.yaml")


if __name__ == "__main__":
    main()
