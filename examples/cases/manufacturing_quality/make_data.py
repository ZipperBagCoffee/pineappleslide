"""Shaft diameter measurements: 30 subgroups of 5 consecutive parts.

Planted answer: the process mean moves up by 0.020 mm from subgroup 21 on, which
shows as points beyond the upper control limit and a long run above the centre
line; the spread within a subgroup does not change. Capability drops as a result.
Specification: 10.000 mm target, 9.950 to 10.050 mm (given in inputs.yaml).

Run with no argument to rewrite data.csv and expected.yaml next to this file,
or pass a folder to write them there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import GENERATED_HEADER, fixed, target_dir, write_csv, write_yaml  # noqa: E402

SEED = 20261203
N_SUBGROUPS, SUBGROUP_SIZE = 30, 5
TARGET, LOWER_SPEC, UPPER_SPEC = 10.000, 9.950, 10.050     # mm; the same values are in inputs.yaml
SIGMA_WITHIN = 0.010                                       # mm, spread between consecutive parts
SHIFT_FROM_SUBGROUP, SHIFT_MM = 21, 0.020                  # mean moves up from this subgroup on
START_TIME, HOURS_BETWEEN_SUBGROUPS = "2026-11-02 06:00", 2
N_DUPLICATE_ROWS, N_MISSING_OPERATOR = 2, 2
# Control chart constants for subgroups of 5 (NIST/SEMATECH e-Handbook of Statistical Methods,
# section 6.3.2; Montgomery, Introduction to Statistical Quality Control, appendix table VI).
D2, A2, D3, D4 = 2.326, 0.577, 0.0, 2.114
CAPABILITY_GUIDELINE = 1.33   # minimum Cpk for an existing process, two-sided spec (research doc 03 section 4.3)


def operator_on_shift(hour: int) -> str:
    return "A" if 6 <= hour < 14 else "B" if 14 <= hour < 22 else "C"


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    records = []
    for subgroup in range(1, N_SUBGROUPS + 1):
        mean = TARGET + (SHIFT_MM if subgroup >= SHIFT_FROM_SUBGROUP else 0.0)
        taken = pd.Timestamp(START_TIME) + pd.Timedelta(hours=HOURS_BETWEEN_SUBGROUPS * (subgroup - 1))
        for sample, value in enumerate(rng.normal(mean, SIGMA_WITHIN, size=SUBGROUP_SIZE), start=1):
            records.append((subgroup, sample, (taken + pd.Timedelta(minutes=sample - 1)).strftime("%Y-%m-%d %H:%M"),
                            operator_on_shift(taken.hour), round(float(value), 3)))
    frame = pd.DataFrame(records, columns=["subgroup", "sample", "measured_at", "operator", "diameter_mm"])
    # Flaws a real measurement log has: a couple of rows entered twice, a couple with no operator.
    copies = frame.iloc[rng.choice(len(frame), size=N_DUPLICATE_ROWS, replace=False)]
    frame.loc[rng.choice(len(frame), size=N_MISSING_OPERATOR, replace=False), "operator"] = ""
    frame = pd.concat([frame, copies], ignore_index=True)
    return frame.sort_values(["subgroup", "sample"], kind="stable").reset_index(drop=True)


def capability(mean: float, sigma: float) -> tuple[float, float]:
    """(potential, actual) capability: spec width over 6 sigma, and distance to the nearer limit over 3 sigma."""
    return (UPPER_SPEC - LOWER_SPEC) / (6 * sigma), min(UPPER_SPEC - mean, mean - LOWER_SPEC) / (3 * sigma)


def longest_run_above(values: list[float], centre: float) -> dict:
    best_length, best_start, length = 0, 0, 0
    for position, value in enumerate(values, start=1):
        length = length + 1 if value > centre else 0
        if length > best_length:
            best_length, best_start = length, position - length + 1
    return {"length": best_length, "first_subgroup": best_start, "last_subgroup": best_start + best_length - 1}


def measure(frame: pd.DataFrame) -> dict:
    """Textbook Xbar-R and capability formulas on the rows of data.csv, after dropping exact duplicate rows."""
    rows = frame.drop_duplicates()
    groups = rows.groupby("subgroup")["diameter_mm"]
    means, ranges = groups.mean(), groups.max() - groups.min()
    grand_mean, mean_range = float(means.mean()), float(ranges.mean())
    sigma_within, sigma_overall = mean_range / D2, float(rows["diameter_mm"].std(ddof=1))
    upper, lower = grand_mean + A2 * mean_range, grand_mean - A2 * mean_range
    cp, cpk = capability(grand_mean, sigma_within)
    pp, ppk = capability(grand_mean, sigma_overall)

    before = rows[rows["subgroup"] < SHIFT_FROM_SUBGROUP]
    after = rows[rows["subgroup"] >= SHIFT_FROM_SUBGROUP]
    segments = {}
    for name, part in (("subgroups_1_to_20", before), ("subgroups_21_to_30", after)):
        part_groups = part.groupby("subgroup")["diameter_mm"]
        part_sigma = float((part_groups.max() - part_groups.min()).mean()) / D2
        part_mean = float(part["diameter_mm"].mean())
        segments[name] = {"mean_mm": round(part_mean, 6), "sigma_within_mm": round(part_sigma, 6),
                          "cpk": round(capability(part_mean, part_sigma)[1], 4)}
    outside = rows[(rows["diameter_mm"] < LOWER_SPEC) | (rows["diameter_mm"] > UPPER_SPEC)]
    return {
        "basis": "rows of data.csv after dropping exact duplicate rows; control limits from all 30 subgroups; "
                 "sigma within = mean range / d2",
        "subgroups": int(means.size),
        "measurements": len(rows),
        "subgroup_means_mm": [round(float(v), 6) for v in means],
        "subgroup_ranges_mm": [round(float(v), 6) for v in ranges],
        "xbar_chart": {"centre_mm": round(grand_mean, 6), "upper_limit_mm": round(upper, 6),
                       "lower_limit_mm": round(lower, 6)},
        "range_chart": {"centre_mm": round(mean_range, 6), "upper_limit_mm": round(D4 * mean_range, 6),
                        "lower_limit_mm": round(D3 * mean_range, 6)},
        "subgroups_above_upper_limit": [int(k) for k in means.index[means > upper]],
        "subgroups_below_lower_limit": [int(k) for k in means.index[means < lower]],
        "ranges_above_upper_limit": [int(k) for k in ranges.index[ranges > D4 * mean_range]],
        "longest_run_above_centre": longest_run_above(list(means), grand_mean),
        "sigma_within_mm": round(sigma_within, 6),
        "sigma_overall_mm": round(sigma_overall, 6),
        "capability": {"cp": round(cp, 4), "cpk": round(cpk, 4), "pp": round(pp, 4), "ppk": round(ppk, 4)},
        "by_segment": segments,
        "shift_mm": round(segments["subgroups_21_to_30"]["mean_mm"] - segments["subgroups_1_to_20"]["mean_mm"], 6),
        "measurements_outside_spec": len(outside),
    }


def truth() -> dict:
    share_after = (N_SUBGROUPS - SHIFT_FROM_SUBGROUP + 1) / N_SUBGROUPS
    overall_mean = TARGET + SHIFT_MM * share_after
    overall_sigma = (SIGMA_WITHIN**2 + SHIFT_MM**2 * share_after * (1 - share_after)) ** 0.5
    return {
        "design": "each measurement = process mean of its subgroup + normal noise; the mean is the target "
                  "for subgroups 1 to 20 and the target plus the shift from subgroup 21 on",
        "spec": {"target_mm": TARGET, "lower_spec_mm": LOWER_SPEC, "upper_spec_mm": UPPER_SPEC},
        "sigma_within_mm": SIGMA_WITHIN,
        "shift": {"first_subgroup": SHIFT_FROM_SUBGROUP, "size_mm": SHIFT_MM, "direction": "increase"},
        "mean_mm": {"subgroups_1_to_20": TARGET, "subgroups_21_to_30": round(TARGET + SHIFT_MM, 6),
                    "all": round(overall_mean, 6)},
        "capability": {
            "cp": round(capability(TARGET, SIGMA_WITHIN)[0], 4),
            "cpk_subgroups_1_to_20": round(capability(TARGET, SIGMA_WITHIN)[1], 4),
            "cpk_subgroups_21_to_30": round(capability(TARGET + SHIFT_MM, SIGMA_WITHIN)[1], 4),
            "ppk_all": round(capability(overall_mean, overall_sigma)[1], 4),
        },
        "not_planted": "no change in spread, no trend within a segment, no operator effect; a subgroup below "
                       "the lower control limit is a side effect of limits computed across the shift",
    }


def expected(frame: pd.DataFrame) -> dict:
    deduplicated = frame.drop_duplicates()
    realized = measure(frame)
    signals = realized["subgroups_above_upper_limit"]
    run = realized["longest_run_above_centre"]
    ppk = realized["capability"]["ppk"]
    return {
        "case": "manufacturing_quality",
        "format_version": 1,
        "domain": "manufacturing quality, process control",
        "seed": SEED,
        "data": {"file": "data.csv", "rows": len(frame), "columns": list(frame.columns)},
        "truth": truth(),
        "realized": realized,
        "conclusion": {
            "statement": f"The process is not stable: the mean diameter moved up by about "
                         f"{realized['shift_mm']:.3f} mm from subgroup {SHIFT_FROM_SUBGROUP}, and with that shift "
                         f"overall capability (Ppk {ppk:.2f}) is below the {CAPABILITY_GUIDELINE} guideline.",
            "keys": {
                "measure": "diameter_mm",
                "stable": False,
                "shift_direction": "increase",
                "shift_first_subgroup": SHIFT_FROM_SUBGROUP,
                "spread_changed": False,
                "capable": False,
                "capable_judged_on": "Ppk of all data and Cpk of subgroups 21 to 30",
                "capability_guideline": CAPABILITY_GUIDELINE,
            },
        },
        "standard_charts": [
            {"name": "Xbar-R control chart", "catalog_id": "SPC-186",
             "source": "research doc 03 section 3.1 (is the process stable)"},
            {"name": "capability histogram with spec limits and capability indices", "catalog_id": "SPC-198",
             "source": "research doc 03 section 3.1 (is the process capable)"},
        ],
        "planted_facts": [
            {"id": "mean_shift", "fact_type": "F09",
             "description": "the level of the subgroup means changes once and stays higher",
             "where": {"measure": "diameter_mm", "breakdown": "subgroup", "change_at": SHIFT_FROM_SUBGROUP,
                       "direction": "increase"}},
            {"id": "beyond_upper_limit", "fact_type": "F11",
             "description": "subgroup means beyond the upper control limit, all after the shift",
             "where": {"chart": "Xbar", "subgroups": signals}},
            {"id": "run_above_centre", "fact_type": "F11",
             "description": "a long run of subgroup means above the centre line (9 or more in a row signals "
                            "a shift under the Nelson rules, 8 under the Western Electric rules)",
             "where": {"chart": "Xbar", "first_subgroup": run["first_subgroup"],
                       "last_subgroup": run["last_subgroup"], "length": run["length"]}},
            {"id": "capability_drop", "fact_type": "F03",
             "description": "capability against the spec is lower after the shift and below the guideline overall",
             "where": {"measure": "diameter_mm", "basis": "spec limits", "focus": "subgroups 21 to 30 and all data"}},
        ],
        "tolerance": {
            "proposed": True,
            "note": "Proposed by the example author. Limits and indices follow textbook formulas, so the engine "
                    "should reproduce them closely once the duplicate rows are removed.",
            "match_realized": [
                {"value": "realized.xbar_chart.*", "abs": 0.0005},
                {"value": "realized.range_chart.*", "abs": 0.0005},
                {"value": "realized.capability.cpk", "abs": 0.05},
                {"value": "realized.capability.ppk", "abs": 0.05},
            ],
            "match_realized_basis": "0.0005 mm is half the measurement resolution and covers constants given to "
                                    "more digits; 0.05 covers a pooled-standard-deviation estimate of sigma "
                                    "within instead of mean range / d2",
            "signal_must_include": {"change_at_subgroup": SHIFT_FROM_SUBGROUP, "allowed_offset_subgroups": 2},
        },
        "quality": {
            "rows_in_file": len(frame),
            "duplicate_rows": len(frame) - len(deduplicated),
            "rows_after_removing_duplicates": len(deduplicated),
            "duplicate_key": "subgroup + sample",
            "missing_values_in_file": {"operator": int((frame["operator"] == "").sum())},
            "note": "duplicates are exact copies of a measurement row; a missing operator is an empty cell",
        },
    }


def main() -> None:
    out = target_dir(__file__)
    frame = build()
    write_yaml(expected(frame), out / "expected.yaml", GENERATED_HEADER)
    frame["diameter_mm"] = fixed(frame["diameter_mm"], 3)
    write_csv(frame, out / "data.csv")
    print(f"wrote {out / 'data.csv'} ({len(frame)} rows) and expected.yaml")


if __name__ == "__main__":
    main()
