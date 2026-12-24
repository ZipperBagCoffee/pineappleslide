"""Monthly operating costs against budget: 7 cost categories x 4 departments x 12 months of 2025.

Planted answer: the year ends about 4.2 % over budget. Nearly all of the overrun
comes from two categories (cloud infrastructure, which drifts further over budget
every month, and contractors, which go over from July). Travel and events is under
budget all year.

Run with no argument to rewrite data.csv and expected.yaml next to this file,
or pass a folder to write them there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import GENERATED_HEADER, target_dir, write_csv, write_yaml  # noqa: E402

SEED = 20261202
YEAR = 2025
DEPARTMENTS = ["Engineering", "Sales", "Marketing", "Operations"]
# category: (annual budget in USD, share of it per department, month-to-month noise of actuals)
CATEGORIES = {
    "Salaries and benefits": (14_400_000, [0.40, 0.25, 0.15, 0.20], 0.005),
    "Contractors":           (2_400_000,  [0.55, 0.10, 0.20, 0.15], 0.03),
    "Cloud infrastructure":  (3_600_000,  [0.70, 0.05, 0.10, 0.15], 0.03),
    "Software licenses":     (1_800_000,  [0.35, 0.25, 0.20, 0.20], 0.03),
    "Travel and events":     (1_200_000,  [0.10, 0.50, 0.30, 0.10], 0.03),
    "Professional services": (1_500_000,  [0.15, 0.20, 0.25, 0.40], 0.03),
    "Facilities":            (2_100_000,  [0.30, 0.20, 0.15, 0.35], 0.005),
}
CLOUD_JAN, CLOUD_DEC = 0.05, 0.39                 # overrun grows in a straight line through the year
CONTRACTOR_STEP_MONTH, CONTRACTOR_STEP = 7, 0.36  # on budget until June, 36 % over from July
FLAT_DRIFT = {
    "Salaries and benefits": 0.005,
    "Software licenses": 0.01,
    "Travel and events": -0.15,
    "Professional services": -0.01,
    "Facilities": 0.005,
}
N_DUPLICATE_ROWS, N_MISSING_DEPARTMENT = 3, 4


def drift(category: str, month: int) -> float:
    """Planted share by which actual cost differs from budget in a month (1 = January)."""
    if category == "Cloud infrastructure":
        return CLOUD_JAN + (CLOUD_DEC - CLOUD_JAN) * (month - 1) / 11
    if category == "Contractors":
        return CONTRACTOR_STEP if month >= CONTRACTOR_STEP_MONTH else 0.0
    return FLAT_DRIFT[category]


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    records = []
    for month in range(1, 13):
        for category, (annual, shares, noise) in CATEGORIES.items():
            for department, share in zip(DEPARTMENTS, shares):
                budget = round(annual * share / 12)
                actual = round(budget * (1 + drift(category, month)) * (1 + rng.normal(0, noise)))
                records.append((f"{YEAR}-{month:02d}-01", department, category, budget, actual))
    frame = pd.DataFrame(records, columns=["month", "department", "cost_category", "budget_usd", "actual_usd"])
    # Flaws a real ledger export has: a few rows exported twice, a few with the department left empty.
    copies = frame.iloc[rng.choice(len(frame), size=N_DUPLICATE_ROWS, replace=False)]
    frame.loc[rng.choice(len(frame), size=N_MISSING_DEPARTMENT, replace=False), "department"] = ""
    frame = pd.concat([frame, copies], ignore_index=True)
    return frame.sort_values(["month", "cost_category", "department"], kind="stable").reset_index(drop=True)


def variance_table(rows: pd.DataFrame, by: str, order: list[str]) -> dict:
    table = rows.groupby(by)[["budget_usd", "actual_usd"]].sum().loc[order]
    return {
        name: {
            "budget_usd": int(row.budget_usd),
            "actual_usd": int(row.actual_usd),
            "variance_usd": int(row.actual_usd - row.budget_usd),
            "variance_pct": round((row.actual_usd / row.budget_usd - 1) * 100, 4),
        }
        for name, row in table.iterrows()
    }


def pct_over(rows: pd.DataFrame) -> float:
    return round((rows["actual_usd"].sum() / rows["budget_usd"].sum() - 1) * 100, 4)


def measure(frame: pd.DataFrame) -> dict:
    """Plain sums on the rows of data.csv, after dropping exact duplicate rows."""
    rows = frame.drop_duplicates()
    rows = rows.assign(month_number=rows["month"].str[5:7].astype(int))
    budget, actual = int(rows["budget_usd"].sum()), int(rows["actual_usd"].sum())
    by_category = variance_table(rows, "cost_category", list(CATEGORIES))
    ranked = sorted(by_category, key=lambda name: by_category[name]["variance_usd"], reverse=True)
    over = [name for name in ranked if by_category[name]["variance_usd"] > 0]
    gross_overrun = sum(by_category[name]["variance_usd"] for name in over)
    top_two = sum(by_category[name]["variance_usd"] for name in ranked[:2])
    cloud = rows[rows["cost_category"] == "Cloud infrastructure"]
    contractors = rows[rows["cost_category"] == "Contractors"]
    return {
        "basis": "rows of data.csv after dropping exact duplicate rows; variance = actual_usd - budget_usd, "
                 "positive = over budget; department figures skip rows with no department",
        "total": {
            "budget_usd": budget,
            "actual_usd": actual,
            "variance_usd": actual - budget,
            "variance_pct": round((actual / budget - 1) * 100, 4),
        },
        "by_category": by_category,
        "categories_by_variance": ranked,
        "categories_over_budget": over,
        "categories_under_budget": [name for name in ranked if by_category[name]["variance_usd"] < 0],
        "gross_overrun_usd": gross_overrun,
        "top_two_share_of_gross_overrun_pct": round(top_two / gross_overrun * 100, 4),
        "top_two_share_of_net_variance_pct": round(top_two / (actual - budget) * 100, 4),
        "by_department": variance_table(rows[rows["department"] != ""], "department", DEPARTMENTS),
        "cloud_variance_pct_by_month": [pct_over(cloud[cloud["month_number"] == m]) for m in range(1, 13)],
        "contractors_variance_pct_by_month": [
            pct_over(contractors[contractors["month_number"] == m]) for m in range(1, 13)
        ],
        "contractors_variance_pct_jan_to_jun": pct_over(contractors[contractors["month_number"] < CONTRACTOR_STEP_MONTH]),
        "contractors_variance_pct_jul_to_dec": pct_over(contractors[contractors["month_number"] >= CONTRACTOR_STEP_MONTH]),
    }


def truth() -> dict:
    by_category = {}
    for category, (annual, _, _) in CATEGORIES.items():
        pct = sum(drift(category, m) for m in range(1, 13)) / 12
        by_category[category] = {"budget_usd": annual, "variance_usd": round(annual * pct),
                                 "variance_pct": round(pct * 100, 4)}
    budget = sum(item["budget_usd"] for item in by_category.values())
    variance = sum(item["variance_usd"] for item in by_category.values())
    return {
        "design": "actual = budget x (1 + planted variance share of the category and month) x (1 + noise); "
                  "budget is flat across months",
        "total": {"budget_usd": budget, "variance_usd": variance, "variance_pct": round(variance / budget * 100, 4)},
        "by_category": by_category,
        "cloud_variance_pct": {"january": CLOUD_JAN * 100, "december": CLOUD_DEC * 100, "shape": "straight line"},
        "contractors_variance_pct": {"january_to_june": 0.0, "july_to_december": CONTRACTOR_STEP * 100,
                                     "first_month_over": f"{YEAR}-{CONTRACTOR_STEP_MONTH:02d}"},
        "not_planted": "no difference between departments beyond their share of each category",
    }


def expected(frame: pd.DataFrame) -> dict:
    deduplicated = frame.drop_duplicates()
    realized = measure(frame)
    total, cats = realized["total"], realized["by_category"]
    first, second = realized["categories_by_variance"][:2]
    saver = realized["categories_under_budget"][-1]
    return {
        "case": "finance_variance",
        "format_version": 1,
        "domain": "finance, budget variance",
        "seed": SEED,
        "data": {"file": "data.csv", "rows": len(frame), "columns": list(frame.columns)},
        "truth": truth(),
        "realized": realized,
        "conclusion": {
            "statement": f"{YEAR} costs ended {total['variance_pct']:.1f}% over budget "
                         f"(+${total['variance_usd'] / 1e6:.2f}M on ${total['budget_usd'] / 1e6:.1f}M); "
                         f"{first} and {second} account for "
                         f"{realized['top_two_share_of_gross_overrun_pct']:.0f}% of the overrun, "
                         f"while {saver} came in {abs(cats[saver]['variance_pct']):.1f}% under budget.",
            "keys": {
                "measure": "actual_usd against budget_usd",
                "direction": "over_budget",
                "top_drivers": [first, second],
                "largest_saving": saver,
                "unfavorable_when": "actual above budget (these are costs)",
            },
        },
        "standard_charts": [
            {"name": "variance waterfall (budget, then the variance of each category, then actual)",
             "catalog_id": "GEN-087", "source": "research doc 02 section 3 row 1"},
            {"name": "variance chart by category (actual against budget with the difference)",
             "catalog_id": "GEN-060", "source": "research doc 02 section 3 row 4"},
        ],
        "planted_facts": [
            {"id": "total_over_budget", "fact_type": "F03",
             "description": "total actual cost for the year is above total budget",
             "where": {"measure": "actual_usd", "basis": "budget_usd", "focus": "all rows"}},
            {"id": "two_drivers", "fact_type": "F17",
             "description": "two categories carry nearly all of the overrun",
             "where": {"breakdown": "cost_category", "focus": f"{first}; {second}"}},
            {"id": "one_saving", "fact_type": "F17",
             "description": "one category is clearly under budget and offsets part of the overrun",
             "where": {"breakdown": "cost_category", "focus": saver}},
            {"id": "cloud_drifts_up", "fact_type": "F08",
             "description": "the cloud overrun grows month after month",
             "where": {"breakdown": "month", "focus": "cost_category = Cloud infrastructure",
                       "from": f"{YEAR}-01", "to": f"{YEAR}-12"}},
            {"id": "contractors_step", "fact_type": "F09",
             "description": "contractor cost is on budget until June and over budget from July",
             "where": {"breakdown": "month", "focus": "cost_category = Contractors",
                       "change_at": f"{YEAR}-{CONTRACTOR_STEP_MONTH:02d}"}},
        ],
        "tolerance": {
            "proposed": True,
            "note": "Proposed by the example author. These are sums, so the engine should reproduce them "
                    "exactly once the duplicate rows are removed.",
            "match_realized": [
                {"value": "realized.total.variance_usd", "abs": 1},
                {"value": "realized.by_category.*.variance_usd", "abs": 1},
                {"value": "realized.total.variance_pct", "abs": 0.05},
            ],
            "match_realized_basis": "whole-dollar sums; 0.05 points allows for rounding of the percentage",
            "if_duplicates_are_kept": "totals move by the three repeated rows; the conclusion keys must not change",
        },
        "quality": {
            "rows_in_file": len(frame),
            "duplicate_rows": len(frame) - len(deduplicated),
            "rows_after_removing_duplicates": len(deduplicated),
            "duplicate_key": "month + department + cost_category",
            "missing_values_in_file": {"department": int((frame["department"] == "").sum())},
            "note": "duplicates are exact copies of a ledger row; a missing department is an empty cell",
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
