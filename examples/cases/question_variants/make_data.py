"""Monthly revenue by region and product line: 5 regions x 4 product lines x 24 months.

One data set, three questions (change over time, region ranking, product line
share), so the chart must change with the question. Planted answers: total
revenue grows; West is the largest region with a clear order behind it; Hardware
has the largest share while Software grows fastest and gains share.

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

SEED = 20261206
FIRST_MONTH, N_MONTHS = "2024-12-01", 24
BASE_MONTHLY_REVENUE = 2_000_000                       # USD, all regions and product lines, first month
REGION_SHARE = {"West": 0.30, "North": 0.24, "East": 0.20, "South": 0.15, "Central": 0.11}
# product line: (share of revenue in the first month, growth per month)
PRODUCT_LINES = {
    "Hardware": (0.40, 0.002),
    "Software": (0.25, 0.020),
    "Services": (0.20, 0.008),
    "Accessories": (0.15, -0.003),
}
NOISE_SD = 0.04                                        # of the log of each cell
N_DUPLICATE_ROWS, N_MISSING_REVENUE = 4, 6
MISSING_ONLY_IN_MONTHS = range(3, 21)                  # month indexes; keeps the first and last quarters complete


def planted_revenue(product_line: str, month_index: int) -> float:
    """Planted revenue of a product line in a month, all regions together, before noise."""
    share, growth = PRODUCT_LINES[product_line]
    return BASE_MONTHLY_REVENUE * share * (1 + growth) ** month_index


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    months = pd.date_range(FIRST_MONTH, periods=N_MONTHS, freq="MS").strftime("%Y-%m-%d")
    records = []
    for month_index, month in enumerate(months):
        for region, region_share in REGION_SHARE.items():
            for product_line in PRODUCT_LINES:
                value = planted_revenue(product_line, month_index) * region_share * np.exp(rng.normal(0, NOISE_SD))
                records.append((month, region, product_line, str(round(value))))
    frame = pd.DataFrame(records, columns=["month", "region", "product_line", "revenue_usd"])
    # Flaws a real export has: a few rows exported twice, a few cells with no revenue recorded.
    copies = frame.iloc[rng.choice(len(frame), size=N_DUPLICATE_ROWS, replace=False)]
    allowed = frame.index[frame["month"].isin(months[list(MISSING_ONLY_IN_MONTHS)])]
    frame.loc[rng.choice(allowed, size=N_MISSING_REVENUE, replace=False), "revenue_usd"] = ""
    frame = pd.concat([frame, copies], ignore_index=True)
    return frame.sort_values(["month", "region", "product_line"], kind="stable").reset_index(drop=True)


def pct_change(new: float, old: float) -> float:
    return round((new / old - 1) * 100, 4)


def measure(frame: pd.DataFrame) -> dict:
    """Plain sums on the rows of data.csv, after dropping exact duplicate rows; empty cells are skipped."""
    rows = frame.drop_duplicates()
    rows = rows.assign(revenue=pd.to_numeric(rows["revenue_usd"]))
    months = sorted(rows["month"].unique())
    first_year, last_year = rows[rows["month"].isin(months[:12])], rows[rows["month"].isin(months[12:])]
    total = float(rows["revenue"].sum())
    monthly = rows.groupby("month")["revenue"].sum().loc[months]
    slope = float(np.polyfit(np.arange(len(months)), monthly.to_numpy(), 1)[0])

    region_total = rows.groupby("region")["revenue"].sum().sort_values(ascending=False)
    product_total = rows.groupby("product_line")["revenue"].sum().sort_values(ascending=False)
    by_product = {}
    for name in product_total.index:
        early = float(first_year.loc[first_year["product_line"] == name, "revenue"].sum())
        late = float(last_year.loc[last_year["product_line"] == name, "revenue"].sum())
        by_product[name] = {
            "revenue_usd": int(product_total[name]),
            "share_pct": round(product_total[name] / total * 100, 4),
            "growth_last_12_over_first_12_pct": pct_change(late, early),
            "share_first_12_months_pct": round(early / float(first_year["revenue"].sum()) * 100, 4),
            "share_last_12_months_pct": round(late / float(last_year["revenue"].sum()) * 100, 4),
        }
    return {
        "basis": "rows of data.csv after dropping exact duplicate rows; sums skip cells with no revenue",
        "months": len(months),
        "first_month": months[0],
        "last_month": months[-1],
        "total_revenue_usd": int(total),
        "monthly_total_usd": [int(v) for v in monthly],
        "first_month_total_usd": int(monthly.iloc[0]),
        "last_month_total_usd": int(monthly.iloc[-1]),
        "change_first_to_last_month_pct": pct_change(monthly.iloc[-1], monthly.iloc[0]),
        "first_12_months_total_usd": int(first_year["revenue"].sum()),
        "last_12_months_total_usd": int(last_year["revenue"].sum()),
        "growth_last_12_over_first_12_pct": pct_change(last_year["revenue"].sum(), first_year["revenue"].sum()),
        "least_squares_slope_usd_per_month": round(slope, 2),
        "regions_by_revenue": list(region_total.index),
        "by_region": {name: {"revenue_usd": int(value), "share_pct": round(value / total * 100, 4)}
                      for name, value in region_total.items()},
        "product_lines_by_revenue": list(product_total.index),
        "by_product_line": by_product,
        "fastest_growing_product_line": max(by_product, key=lambda n: by_product[n]["growth_last_12_over_first_12_pct"]),
    }


def truth() -> dict:
    by_month = {name: [planted_revenue(name, m) for m in range(N_MONTHS)] for name in PRODUCT_LINES}
    total = sum(sum(values) for values in by_month.values())
    first, last = (sum(values[m] for values in by_month.values()) for m in (0, N_MONTHS - 1))
    return {
        "design": "revenue of a cell = first-month revenue x region share x product line share x "
                  "(1 + monthly growth of the product line) ^ month index x lognormal noise",
        "first_month_total_usd": BASE_MONTHLY_REVENUE,
        "change_first_to_last_month_pct": pct_change(last, first),
        "region_share_pct": {name: round(share * 100, 4) for name, share in REGION_SHARE.items()},
        "regions_by_revenue": sorted(REGION_SHARE, key=REGION_SHARE.get, reverse=True),
        "product_line": {
            name: {"share_first_month_pct": round(share * 100, 4), "growth_per_month_pct": round(growth * 100, 4),
                   "share_of_24_months_pct": round(sum(by_month[name]) / total * 100, 4)}
            for name, (share, growth) in PRODUCT_LINES.items()
        },
        "fastest_growing_product_line": max(PRODUCT_LINES, key=lambda name: PRODUCT_LINES[name][1]),
        "not_planted": "no seasonality, no difference in growth between regions, no region-by-product pattern",
    }


def expected(frame: pd.DataFrame) -> dict:
    deduplicated = frame.drop_duplicates()
    realized = measure(frame)
    regions, lines = realized["regions_by_revenue"], realized["product_lines_by_revenue"]
    top_region, top_line = realized["by_region"][regions[0]], realized["by_product_line"][lines[0]]
    fastest = realized["fastest_growing_product_line"]
    return {
        "case": "question_variants",
        "format_version": 1,
        "domain": "sales reporting; same data, three questions",
        "seed": SEED,
        "data": {"file": "data.csv", "rows": len(frame), "columns": list(frame.columns)},
        "truth": truth(),
        "realized": realized,
        "questions": [
            {
                "id": "question_1",
                "file": "question_1.txt",
                "paraphrases_file": "question_1_paraphrases.txt",
                "about": "change over time",
                "intent": "TREND",
                "chart": {"family": "time", "typical": "line chart of the monthly total",
                          "decision_table_row": "C1", "catalog_ids": ["GEN-025"],
                          "source": "Financial Times Visual Vocabulary"},
                "conclusion": {
                    "statement": f"Total monthly revenue has grown over the two years: the last 12 months brought "
                                 f"in {realized['growth_last_12_over_first_12_pct']:.1f}% more than the first 12.",
                    "keys": {"measure": "revenue_usd", "direction": "increase", "time_field": "month"},
                },
            },
            {
                "id": "question_2",
                "file": "question_2.txt",
                "paraphrases_file": "question_2_paraphrases.txt",
                "about": "ranking of regions",
                "intent": "RANKING",
                "chart": {"family": "ranking", "typical": "horizontal bars sorted by revenue",
                          "decision_table_row": "B1", "catalog_ids": ["GEN-002"],
                          "source": "Financial Times Visual Vocabulary"},
                "conclusion": {
                    "statement": f"{regions[0]} brings in the most revenue ({top_region['share_pct']:.0f}% of the "
                                 f"total), followed by {', '.join(regions[1:-1])} and {regions[-1]}.",
                    "keys": {"measure": "revenue_usd", "breakdown": "region", "top": regions[0],
                             "bottom": regions[-1], "order": regions},
                },
            },
            {
                "id": "question_3",
                "file": "question_3.txt",
                "paraphrases_file": "question_3_paraphrases.txt",
                "about": "share by product line",
                "intent": "PART_WHOLE",
                "chart": {"family": "part_whole",
                          "typical": "sorted bars on a percent axis, or a pie or donut (four parts)",
                          "decision_table_row": "D2", "catalog_ids": ["GEN-002", "GEN-047", "GEN-048"],
                          "source": "UK Government Analysis Function, Data visualisation: charts"},
                "conclusion": {
                    "statement": f"{lines[0]} is the largest product line with {top_line['share_pct']:.0f}% of "
                                 f"revenue; {fastest} is second and growing fastest.",
                    "keys": {"measure": "revenue_usd", "breakdown": "product_line", "largest": lines[0],
                             "order": lines, "fastest_growing": fastest},
                },
            },
        ],
        "question_rules": {
            "charts_must_differ_between_questions": True,
            "paraphrases_must_give_the_same_intent_and_chart": True,
        },
        "planted_facts": [
            {"id": "total_grows", "fact_type": "F08",
             "description": "total monthly revenue rises over the 24 months",
             "where": {"measure": "revenue_usd", "breakdown": "month", "from": realized["first_month"],
                       "to": realized["last_month"]}},
            {"id": "region_order", "fact_type": "F06",
             "description": "regions have a clear order by revenue with the same region on top throughout",
             "where": {"measure": "revenue_usd", "breakdown": "region", "order": regions}},
            {"id": "product_shares", "fact_type": "F04",
             "description": "one product line holds the largest share of revenue",
             "where": {"measure": "revenue_usd", "breakdown": "product_line", "focus": lines[0]}},
            {"id": "software_gains_share", "fact_type": "F16",
             "description": "the fastest-growing product line gains share between the first and the last 12 months",
             "where": {"measure": "revenue_usd", "breakdown": "product_line", "focus": fastest}},
        ],
        "tolerance": {
            "proposed": True,
            "note": "These are sums and shares, so the engine should reproduce "
                    "them once the duplicate rows are removed.",
            "match_realized": [
                {"value": "realized.by_region.*.share_pct", "abs": 0.5},
                {"value": "realized.by_product_line.*.share_pct", "abs": 0.5},
                {"value": "realized.growth_last_12_over_first_12_pct", "abs": 1.0},
            ],
            "match_realized_basis": "wide enough for an engine that fills the six empty cells instead of skipping "
                                    "them or keeps the duplicate rows, and much narrower than the gaps between ranks",
            "orders_must_match": ["realized.regions_by_revenue", "realized.product_lines_by_revenue"],
        },
        "quality": {
            "rows_in_file": len(frame),
            "duplicate_rows": len(frame) - len(deduplicated),
            "rows_after_removing_duplicates": len(deduplicated),
            "duplicate_key": "month + region + product_line",
            "missing_values_in_file": {"revenue_usd": int((frame["revenue_usd"] == "").sum())},
            "note": "duplicates are exact copies of a row; a missing revenue is an empty cell, placed only in "
                    "months 4 to 21 so the first and last quarters are complete",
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
