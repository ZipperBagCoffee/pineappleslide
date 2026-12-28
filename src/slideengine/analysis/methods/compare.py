"""Group comparison methods: two proportions (MTH-014), Welch (MTH-004), rank-based
(MTH-005), bootstrap interval (MTH-007), paired t (MTH-008), signed-rank (MTH-009),
several pairs together (MTH-269), chi-square (MTH-016), multiplicity
correction (MTH-019), assignment ratio (MTH-022), experiment design (MTH-068), monitoring (MTH-071)
subgroup effects (MTH-040), repeated measures (MTH-013) and mixed models (MTH-033).
"""

from __future__ import annotations

import re
from dataclasses import replace
from itertools import combinations
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.special import nctdtrinc, roots_legendre
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
    test_proportions_2indep,
)

from ...config import load_text, read_registry_yaml
from ...specs import PairedSpec
from ...units import name_and_unit, uncertainty_decimals, with_unit
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable, attention, level_text, passed, sign_word
from ..context import GroupInfo, _plural, goals_in


def _two_groups(task: MethodTask, describes: bool = False) -> tuple[GroupInfo, pd.Series, pd.Series]:
    """Outcome values of the baseline group and of the other group (missing values dropped).

    `describes`: the method can leave out its interval and test, so it also takes units that each group holds once
    but no column links (DataContext.unpaired_repeat)."""
    group = task.data.group
    if group is None or len(group.levels) != 2:
        raise NotApplicable(f"method {task.ref.key} compares exactly two groups")
    if task.data.dependence and not (describes and task.data.unpaired_repeat):
        raise NotApplicable(task.data.dependence)
    frame = task.complete(group.column, task.measure.field)
    labels = frame[group.column].astype(str)
    values = frame[task.measure.field].astype("float64")
    base, other = (values[labels == name] for name in group.levels)
    if base.empty or other.empty:
        raise NotApplicable("one arm has no observed outcomes")
    return group, base, other


# ---------------------------------------------------------------- estimators shared with subgroup analysis

def proportion_estimate(base: pd.Series, other: pd.Series, level: float) -> dict[str, Any]:
    """Difference of two proportions in percentage points, other minus baseline (Newcombe interval)."""
    x0, n0, x1, n1 = int(base.sum()), len(base), int(other.sum()), len(other)
    p0, p1 = x0 / n0, x1 / n1
    low, high = confint_proportions_2indep(x1, n1, x0, n0, method="newcomb", compare="diff", alpha=1 - level)
    test = test_proportions_2indep(x1, n1, x0, n0, compare="diff", method="score", correction=False)
    se = float(np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0))
    return {"estimate": 100 * (p1 - p0), "ci_low": 100 * low, "ci_high": 100 * high, "se": 100 * se,
            "p_value": float(test.pvalue), "n": n0 + n1, "n_baseline": n0, "n_other": n1,
            "events": x0 + x1, "scale": "pp_difference", "null_value": 0.0, "log_scale": False}


def mean_estimate(base: pd.Series, other: pd.Series, level: float) -> dict[str, Any]:
    """Difference of two means, other minus baseline (Welch interval)."""
    test = stats.ttest_ind(other, base, equal_var=False)
    interval = test.confidence_interval(level)
    se = float(np.sqrt(other.var(ddof=1) / len(other) + base.var(ddof=1) / len(base)))
    return {"estimate": float(other.mean() - base.mean()), "ci_low": float(interval.low), "ci_high": float(interval.high),
            "se": se, "p_value": float(test.pvalue), "n": len(base) + len(other), "n_baseline": len(base),
            "n_other": len(other), "events": None, "scale": "mean_difference", "null_value": 0.0, "log_scale": False}


def games_howell(task: MethodTask) -> MethodOutput:
    """All simultaneous contrasts of group means without assuming equal variances (Games-Howell).

    Like the Welch interval for two groups, it is the only form used: no test of equal variance picks the method."""
    group, m = task.data.group, task.measure
    frame = task.complete(group.column, m.field)
    labels = frame[group.column].astype(str)
    samples = [frame.loc[labels == label, m.field].to_numpy(float) for label in group.levels]
    if min(map(len, samples)) < 2 or sum(np.ptp(x) == 0 for x in samples) > 1:
        raise NotApplicable("Games-Howell comparisons need replication in every group and a spread in at least one group of each pair")
    level = task.limit("confidence_level")
    result = stats.tukey_hsd(*samples, equal_var=False)
    ci = result.confidence_interval(level)
    adjustment = "Games-Howell"
    spread = [{"mean": x.mean(), "sd": x.std(ddof=1), "median": float(np.median(x))} for x in samples]
    rows, cells, facts = [], [], []
    for i, j in combinations(range(len(samples)), 2):
        a, b = group.levels[i], group.levels[j]
        diff, low, high = result.statistic[j, i], ci.low[j, i], ci.high[j, i]
        p = result.pvalue[j, i]
        label = f"{b} - {a}"
        rows.append((label, diff, low, high, p, level, *(v for k in (i, j) for v in (len(samples[k]), *spread[k].values()))))
        cells.extend([(a, b, p), (b, a, p)])
        clear = bool(p < task.limit("significance_level"))
        facts.append(FactDraft(key=f"pair.{i}.{j}", type="F02", number=diff, unit=m.unit,
            definition=f"Mean difference in {m.field} ({label}) with simultaneous {adjustment} limits{_unclear(clear)}",
            ci=(low, high), ci_level=level, ci_kind="confidence", n=len(samples[i])+len(samples[j]),
            decimals=m.decimals+1, breakdown=group.column, focus=[(group.column, b), (group.column, a)],
            direction=sign_word(diff),
            params={"adjustment": adjustment, "p_adjusted": p, "rejects_null": clear, "baseline": a, "comparison": b,
                    # The n of the pair is its two groups. The figure shows every pair, so its sample is all of them.
                    "n_baseline": len(samples[i]), "n_other": len(samples[j]), "n_total": sum(map(len, samples)),
                    **{f"{name}_{side}": spread[k][name] for side, k in (("baseline", i), ("other", j)) for name in spread[k]}}))
    for fact in facts:
        fact.params["comparisons"] = len(rows)
    # A pair that may not differ at all never speaks for the comparison while another pair clearly does.
    facts.sort(key=lambda fact: (not fact.params["rejects_null"], -abs(fact.number)))
    pairs = pd.DataFrame(rows, columns=["comparison", "difference", "lower", "upper", "p_adjusted", "ci_level", *(
        f"{side}_{name}" for side in ("baseline", "other") for name in ("n", "mean", "sd", "median"))])
    matrix = pd.DataFrame(cells, columns=["row", "column", "p_adjusted"])
    alpha = task.limit("significance_level")
    matrix["significance"] = np.where(matrix.p_adjusted < alpha, "Significant", "Not significant")
    matrix["alpha"] = alpha
    facts.append(FactDraft(key="significant", type="F01", definition=f"Pairs differing after {adjustment} adjustment",
        number=int((pairs.p_adjusted < alpha).sum()), decimals=0, n=len(frame),
        params={"adjustment": adjustment, "alpha": alpha, "comparisons": len(pairs)}))
    return MethodOutput(facts=facts, tables={"contrasts": pairs, "pairwise": matrix},
        assumptions=["Games-Howell comparisons assume independent observations and group means that are close to normal; "
                     "they do not assume equal spread. The sample, mean, median and standard deviation of each group stand "
                     "beside its differences in the data of the chart."])


def equivalence(task: MethodTask) -> MethodOutput:
    """Welch TOST for a pre-specified symmetric margin, other minus baseline."""
    group, base, other = _two_groups(task)
    if min(len(base), len(other)) < 2 or base.var()+other.var() == 0:
        raise NotApplicable("TOST needs replication in both arms and a positive standard error")
    m = task.measure
    margin, alpha = m.targets["equivalence_margin"], task.limit("significance_level")
    level = 1 - 2*alpha  # dual interval of the two one-sided tests
    est = mean_estimate(base, other, level)
    low, high, diff = est["ci_low"], est["ci_high"], est["estimate"]
    p_low = stats.ttest_ind(other + margin, base, equal_var=False, alternative="greater").pvalue
    p_high = stats.ttest_ind(other - margin, base, equal_var=False, alternative="less").pvalue
    p = max(p_low, p_high)
    equivalent = p < alpha
    label = f"{group.others[0]} - {group.baseline}"
    verdict = "Equivalent" if equivalent else "Equivalence not established"
    fact = FactDraft(key="difference", type="F02", definition=f"{verdict} for mean {m.field} ({label}) by Welch TOST",
        number=diff, unit=m.unit, n=est["n"], decimals=m.decimals+1, ci=(low, high), ci_level=level,
        ci_kind="confidence", breakdown=group.column, focus=[(group.column, group.others[0])],
        params={"baseline": group.baseline, "alpha": alpha, "margin": margin, "source": "input equivalence_margin",
                "p_lower": p_low, "p_upper": p_high, "p_value": p, "equivalent": equivalent,
                "n_baseline": len(base), "n_other": len(other)})
    table = pd.DataFrame([dict(comparison=label, difference=diff, lower=low, upper=high, margin_low=-margin,
                               margin_high=margin, p_value=p, verdict=verdict)])
    return MethodOutput(facts=[fact], tables={"equivalence": table},
        assumptions=["The equivalence margin was set before observing the data."])


def power_plan(task: MethodTask) -> MethodOutput:
    """Prospective equal-allocation, two-sided t test. No observed outcomes enter this calculation."""
    m = task.measure
    alpha = task.limit("significance_level")
    goal = m.targets.get("target_power", 0.8)  # convention (Kohavi, Deng and Vermeer 2022)
    effect, sd = m.targets["planned_effect"], m.targets["planned_sd"]
    model = TTestIndPower()

    def power(n, standardized):
        value = model.power(standardized, n, alpha, ratio=1, alternative="two-sided")
        if not np.isfinite(value).all():
            raise NotApplicable("power is undefined at the supplied design scale")
        return value

    # Two observations per arm allow variance estimation. Bracket the first
    # adequate integer n, then bisect so cost is logarithmic in sample size.
    left, right = 1, 2
    standardized = effect/sd
    while power(right, standardized) < goal:
        left, right = right, 2*right
        if right > np.iinfo(np.int64).max // 2:
            raise NotApplicable("planned effect requires more samples than the design table can represent")
    while right - left > 1:
        mid = (left+right)//2
        if power(mid, standardized) >= goal:
            right = mid
        else:
            left = mid
    required = right
    # 41 group sizes from a quarter to twice the required one draw a smooth curve (engine default).
    sizes = np.unique(np.r_[np.linspace(max(2, required//4), 2*required, 41, dtype=int), required])
    achieved = power(sizes, standardized)
    mdes = []
    for n in sizes:
        upper = standardized
        while power(n, upper) < goal:
            upper *= 2
        mdes.append(sd*brentq(lambda d: power(n, d) - goal, 0, upper))
    params = dict(alpha=alpha, target_power=goal, planned_effect=effect, planned_sd=sd, variance=sd**2,
                  alternative="two-sided", ratio=1, n_per_arm=required)
    curves = pd.DataFrame(dict(n_per_arm=sizes, power=achieved, mde=mdes, target_power=goal,
                               planned_effect=effect, alpha=alpha, design_n=required))
    at_design = curves.loc[curves.n_per_arm == required].iloc[0]
    facts = [
        FactDraft(key="required", type="F01", definition=f"Required sample size per arm for {m.field}",
                  number=required, decimals=0, unit="units per arm", params=params.copy()),
        FactDraft(key="mde", type="F01", definition=f"Minimum detectable difference in {m.field} at the planned size",
                  number=at_design.mde, decimals=m.decimals+2, unit=m.unit, params=dict(params, power=at_design.power))]
    return MethodOutput(facts=facts, tables={"power_design": curves},
        assumptions=["Planning assumes independent arms of equal size, a common standard deviation and a two-sided t test."])


# ---------------------------------------------------------------- MTH-014

def _group_rates(task: MethodTask, group: GroupInfo, base: pd.Series, other: pd.Series) -> tuple[list[dict], list[FactDraft]]:
    """The share with outcome 1 in each group, baseline first, with its Wilson interval."""
    level, field = task.limit("confidence_level"), task.measure.field
    rows, facts = [], []
    for label, values in ((group.baseline, base), (group.others[0], other)):       # rows - missing = n, the denominator
        events, n = int(values.sum()), len(values)
        low, high = proportion_confint(events, n, alpha=1 - level, method="wilson")
        rows.append({"group": label, "n": n, "events": events, "rate_pct": 100 * values.mean(),
                     "ci_low_pct": 100 * low, "ci_high_pct": 100 * high,
                     "rows": task.rows_by_group[label], "missing": task.missing_by_group[label]})
        facts.append(FactDraft(
            key=f"rate.{label}", type="F01", definition=f"Share of rows with {field} = 1 in {group.column} = {label}",
            number=rows[-1]["rate_pct"], unit="%", decimals=task.limit("display.decimals")["percent"], n=n,
            ci=(100 * low, 100 * high), ci_level=level, ci_kind="confidence", focus=[(group.column, label)],
            params={"events": events, "interval": "Wilson",
                    **({"goal": task.data.goal, "goal_side": task.data.goal_side} if task.data.goal is not None else {})},
            breakdown=group.column, aggregation="rate"))
    return rows, facts + _goal_gap(task, group, rows)


def _goal_gap(task: MethodTask, group: GroupInfo, rows: list[dict]) -> list[FactDraft]:
    """How far the one group the question singles out is from the goal the question states. Nothing without both."""
    goal, field = task.data.goal, task.measure.field
    focus = {f.value for f in task.data.spec.focus if f.field == group.column}
    row = next((row for row in rows if row["group"] in focus), None)
    if goal is None or len(focus) != 1 or row is None:
        return []
    for each in rows:                    # the goal and the distance to it stand on the sheet of the shares
        each.update(goal_pct=goal, goal_gap_pp=each["rate_pct"] - goal)
    gap, side = row["goal_gap_pp"], task.data.goal_side
    met = None if side is None else gap >= 0 if side == "at_least" else gap <= 0
    low, high = row["ci_low_pct"] - goal, row["ci_high_pct"] - goal
    words = {"at_least": "at least ", "at_most": "at most "}.get(side, "")
    asking = [sq.id for sq in task.data.spec.sub_questions if goals_in(sq.text, task.data.limits) == {goal}]
    return [FactDraft(
        key=f"goal_gap.{row['group']}", type="F03",
        definition=(f"Share of rows with {field} = 1 in {group.column} = {row['group']} minus the goal of {words}{goal:g}% "
                    "stated in the question, in percentage points"),
        number=gap, unit="pp", decimals=task.limit("display.decimals")["points"], n=row["n"],
        ci=(low, high), ci_level=task.limit("confidence_level"), ci_kind="confidence",
        direction=sign_word(gap), focus=[(group.column, row["group"])], breakdown=group.column, aggregation="rate",
        answers=asking, params={"goal": goal, "rate_pct": row["rate_pct"], "goal_side": side, "goal_met": met, "favorable": met,
                                "interval": "Wilson, less the goal"},
        checks={"interval_excludes_zero": bool(low > 0 or high < 0)})]


def _described_difference(task: MethodTask, group: GroupInfo, base: pd.Series, other: pd.Series, **values) -> FactDraft:
    """The difference between two groups that hold the same units, when no column says which rows belong together.
    Its size is known. How certain it is depends on the pairs, so it carries no interval and no p-value."""
    return FactDraft(
        n=len(base) if len(base) == len(other) else None,            # units, not the rows of both groups
        direction=sign_word(values["number"]), breakdown=group.column, focus=[(group.column, group.others[0])],
        params={"baseline": group.baseline, "favorable": task.measure.favorable(values["number"]), "unpaired_repeat": True,
                "n_baseline": len(base), "n_other": len(other)}, compares_groups=True, **values)


def _own_sample(facts: list[FactDraft]) -> None:
    """The sample behind a group of repeated units is that group's own. Adding the groups would count each unit twice."""
    for fact in facts:
        fact.params.update(unpaired_repeat=True, n_total=fact.n)


def _described_rates(task: MethodTask, group: GroupInfo, base: pd.Series, other: pd.Series) -> MethodOutput:
    rows, facts = _group_rates(task, group, base, other)
    _own_sample(facts)
    p0, p1 = (row["rate_pct"] for row in rows)
    field, dec = task.measure.field, task.limit("display.decimals")
    comparison = f"{group.others[0]} vs {group.baseline}"
    facts.append(_described_difference(
        task, group, base, other, key="difference", type="F02", aggregation="rate", number=p1 - p0, unit="pp",
        decimals=dec["points"], definition=f"Difference in the share with {field} = 1, {comparison}, in percentage points"))
    if p0 > 0:
        facts.append(_described_difference(
            task, group, base, other, key="relative_change", type="F02", aggregation="rate", number=100 * (p1 / p0 - 1),
            unit="%", decimals=dec["percent"], definition=f"Relative change in the share with {field} = 1, {comparison}"))
    # Each interval holds for its own group. Side by side they would be read as a test of the difference, which needs the pairs.
    table = pd.DataFrame(rows).drop(columns=["ci_low_pct", "ci_high_pct"])
    return MethodOutput(facts=facts, tables={"group_rates": table}, limitations=[task.data.unpaired_repeat])


def two_proportions(task: MethodTask) -> MethodOutput:
    group, base, other = _two_groups(task, describes=True)
    if task.data.unpaired_repeat:
        return _described_rates(task, group, base, other)
    level, field = task.limit("confidence_level"), task.measure.field
    dec = task.limit("display.decimals")
    est = proportion_estimate(base, other, level)
    rows, rate_facts = _group_rates(task, group, base, other)
    p0, p1 = (row["rate_pct"] for row in rows)
    r_low, r_high = np.nan, np.nan
    if p0 > 0 and p1 > 0:
        r_low, r_high = confint_proportions_2indep(int(other.sum()), len(other), int(base.sum()), len(base),
                                                   method="log", compare="ratio", alpha=1 - level)
    relative = (100 * (p1 / p0 - 1), 100 * (r_low - 1), 100 * (r_high - 1)) if p0 > 0 else (np.nan,) * 3
    comparison = f"{group.others[0]} vs {group.baseline}"
    excludes_zero = est["ci_low"] > 0 or est["ci_high"] < 0
    shared = {"breakdown": group.column, "aggregation": "rate"}
    facts = rate_facts
    facts.append(FactDraft(
        key="difference", type="F02",
        definition=f"Difference in the share with {field} = 1, {comparison}, in percentage points",
        number=est["estimate"], unit="pp", decimals=dec["points"], n=est["n"],
        ci=(est["ci_low"], est["ci_high"]), ci_level=level, ci_kind="confidence",
        direction=sign_word(est["estimate"]), focus=[(group.column, group.others[0])],
        params={"p_value": est["p_value"], "interval": "Newcombe", "test": "score test", "baseline": group.baseline,
                "favorable": task.measure.favorable(est["estimate"])},
        checks={"interval_excludes_zero": bool(excludes_zero)},
        compares_groups=True, headline=True, null_value=0.0, scale="pp_difference", **shared))
    if p0 > 0:
        facts.append(FactDraft(
            key="relative_change", type="F02",
            definition=f"Relative change in the share with {field} = 1, {comparison}",
            number=relative[0], unit="%", decimals=dec["percent"], n=est["n"],
            ci=(relative[1], relative[2]), ci_level=level, ci_kind="confidence",
            direction=sign_word(relative[0]), focus=[(group.column, group.others[0])],
            # Equal shares mean no relative change, so the test of the difference is the test of this number too.
            params={"interval": "log method for a ratio of proportions" if p1 else "unavailable with zero events",
                    "p_value": est["p_value"], "test": "score test", "baseline": group.baseline},
            compares_groups=True, **shared))
    effect = pd.DataFrame([{
        "metric": field, "comparison": comparison, "baseline": group.baseline,
        "difference_pp": est["estimate"], "ci_low_pp": est["ci_low"], "ci_high_pp": est["ci_high"],
        "relative_change_pct": relative[0], "relative_ci_low_pct": relative[1], "relative_ci_high_pct": relative[2],
        "p_value": est["p_value"], "n": est["n"], "ci_level": level,
    }])
    return MethodOutput(facts=facts, tables={"group_rates": pd.DataFrame(rows), "effect": effect})


# ---------------------------------------------------------------- MTH-004, MTH-005, MTH-007

def welch(task: MethodTask) -> MethodOutput:
    group, base, other = _two_groups(task, describes=True)
    level, field, unit = task.limit("confidence_level"), task.measure.field, task.measure.unit
    dec, mdec = task.limit("display.decimals"), task.measure.decimals + 1
    est = mean_estimate(base, other, level)
    comparison = f"{group.others[0]} vs {group.baseline}"
    n0, n1 = len(base), len(other)
    pooled = np.sqrt(((n0 - 1) * base.var(ddof=1) + (n1 - 1) * other.var(ddof=1)) / (n0 + n1 - 2))
    hedges_g = est["estimate"] / pooled * (1 - 3 / (4 * (n0 + n1) - 9)) if pooled > 0 else np.nan
    rows = [{"group": label, "n": len(v), "mean": v.mean(), "sd": v.std(ddof=1), "median": v.median(),
             "skew": float(stats.skew(v))} for label, v in ((group.baseline, base), (group.others[0], other))]
    skew = max(abs(row["skew"]) for row in rows)
    shared = {"breakdown": group.column, "aggregation": "mean"}
    facts = [FactDraft(key=f"mean.{row['group']}", type="F01",
                       definition=f"Mean {field} in {group.column} = {row['group']}",
                       number=row["mean"], unit=unit, decimals=mdec, n=row["n"], focus=[(group.column, row["group"])],
                       params={"sd": row["sd"], "median": row["median"]}, **shared) for row in rows]
    samples = pd.concat([pd.DataFrame({"group": label, "value": values.sort_values()})
                         for label, values in zip(group.levels, (base, other))], ignore_index=True)
    if task.data.unpaired_repeat:
        _own_sample(facts)
        facts.append(_described_difference(
            task, group, base, other, key="difference", type="F02", aggregation="mean", number=est["estimate"], unit=unit,
            decimals=mdec, definition=f"Difference in mean {field}, {comparison}"))
        return MethodOutput(facts=facts, tables={"group_means": pd.DataFrame(rows), "samples": samples},
                            # No interval is given, so no sample size is needed for its normal approximation.
                            stats={"abs_skew_max": float(skew), "n_min_group": float(min(n0, n1)), "n_needed_normal_approx": 0.0},
                            limitations=[task.data.unpaired_repeat])
    facts.append(FactDraft(
        key="difference", type="F02", definition=f"Difference in mean {field}, {comparison}",
        number=est["estimate"], unit=unit, decimals=mdec, n=est["n"], ci=(est["ci_low"], est["ci_high"]),
        ci_level=level, ci_kind="confidence", direction=sign_word(est["estimate"]),
        focus=[(group.column, group.others[0])],
        params={"p_value": est["p_value"], "test": "Welch t-test", "hedges_g": float(hedges_g), "baseline": group.baseline,
                "favorable": task.measure.favorable(est["estimate"])},
        checks={"interval_excludes_zero": bool(est["ci_low"] > 0 or est["ci_high"] < 0)},
        compares_groups=True, headline=True, null_value=0.0, scale="mean_difference", **shared))
    base_mean = rows[0]["mean"]
    effect = pd.DataFrame([{
        "metric": field, "comparison": comparison, "baseline": group.baseline, "difference": est["estimate"],
        "ci_low": est["ci_low"], "ci_high": est["ci_high"],
        "relative_change_pct": 100 * est["estimate"] / base_mean if base_mean else np.nan,
        "p_value": est["p_value"], "n": est["n"], "ci_level": level,
    }])
    stats_out = {"abs_skew_max": float(skew), "n_min_group": float(min(n0, n1)),
                 "n_needed_normal_approx": float(task.limit("two_groups.normal_approx_n_factor") * skew**2)}
    if skew > task.limit("two_groups.skew_abs_min") and stats_out["n_min_group"] < stats_out["n_needed_normal_approx"]:
        facts.extend([
            FactDraft(key="skew", type="F01", number=skew, decimals=1, n=min(n0, n1),
                      definition="Largest absolute within-arm sample skewness"),
            FactDraft(key="normal_n", type="F01", number=stats_out["n_needed_normal_approx"], decimals=0,
                      definition="Approximate group size needed for the normal approximation at this skewness"),
        ])
    return MethodOutput(facts=facts, tables={"group_means": pd.DataFrame(rows), "effect": effect,
                                            "samples": samples}, stats=stats_out)


def rank_two_sample(task: MethodTask) -> MethodOutput:
    """Mann-Whitney U with the probability that a unit of the other group exceeds one of the baseline."""
    group, base, other = _two_groups(task)
    test = stats.mannwhitneyu(other, base, alternative="two-sided")
    superiority = 100 * float(test.statistic) / (len(other) * len(base))
    fact = FactDraft(
        key="probability_of_superiority", type="F02",
        definition=(f"Chance that {task.measure.field} of a random {group.others[0]} row is above that of a random "
                    f"{group.baseline} row (50 % = no difference; ties count half)"),
        number=superiority, unit="%", decimals=task.limit("display.decimals")["percent"], n=len(base) + len(other),
        direction=sign_word(superiority - 50), breakdown=group.column, focus=[(group.column, group.others[0])],
        params={"u_statistic": float(test.statistic), "p_value": float(test.pvalue), "test": "Mann-Whitney U",
                "baseline": group.baseline},
        compares_groups=True, headline=True, null_value=50.0, scale="probability_of_superiority")
    return MethodOutput(facts=[fact], rejects_null=bool(test.pvalue < task.limit("significance_level")))


def bootstrap_difference(task: MethodTask) -> MethodOutput:
    """Bootstrap interval for the difference of two means (resampling rows within each group)."""
    group, base, other = _two_groups(task)
    level = task.limit("confidence_level")
    resamples, method = task.limit("two_groups.bootstrap_resamples"), task.limit("two_groups.bootstrap_method")
    result = stats.bootstrap(
        (other.values, base.values), lambda a, b, axis: a.mean(axis=axis) - b.mean(axis=axis),
        n_resamples=resamples, confidence_level=level, method=method, vectorized=True,
        rng=np.random.default_rng(task.limit("random_seed")))
    low, high = float(result.confidence_interval.low), float(result.confidence_interval.high)
    estimate = float(other.mean() - base.mean())
    fact = FactDraft(
        key="difference", type="F02",
        definition=(f"Difference in mean {task.measure.field}, {group.others[0]} vs {group.baseline}, "
                    f"with a bootstrap interval ({method}, {resamples} resamples)"),
        number=estimate, unit=task.measure.unit, decimals=task.measure.decimals + 1, n=len(base) + len(other),
        ci=(low, high), ci_level=level, ci_kind="confidence", direction=sign_word(estimate),
        breakdown=group.column, aggregation="mean", focus=[(group.column, group.others[0])],
        params={"resamples": resamples, "interval": method, "seed": task.limit("random_seed"), "resampled_unit": "row"},
        checks={"interval_excludes_zero": bool(low > 0 or high < 0)},
        compares_groups=True, headline=True, null_value=0.0, scale="mean_difference")
    draws = pd.DataFrame({"difference": result.bootstrap_distribution, "original": estimate,
                          "low": low, "high": high})
    return MethodOutput(facts=[fact], tables={"bootstrap": draws})


# ---------------------------------------------------------------- MTH-008, MTH-009, MTH-269

def _paired_readings(task: MethodTask, pair: PairedSpec) -> tuple[pd.DataFrame, list[str]]:
    """Before, After and difference (after - before), one row per unit, with the assumptions made."""
    unit = next((c for c, role in task.data.inputs.column_roles.items() if role == "unit_id"), None)
    frame = task.complete(pair.before, pair.after, unit)
    readings = pd.DataFrame({"Before": frame[pair.before].astype("float64"), "After": frame[pair.after].astype("float64")})
    if not np.isfinite(readings.to_numpy()).all():
        raise NotApplicable(f"pair {pair.id} holds infinite readings")
    names = pd.Series(range(1, len(frame) + 1), index=frame.index) if unit is None else frame[unit]
    readings.insert(0, "unit", names.map(level_text))
    notes = []
    if readings["unit"].duplicated().any():
        readings = readings.groupby("unit", sort=False, as_index=False).mean()
        notes.append("A unit with several rows enters a paired comparison once, with the mean of its readings.")
    readings["difference"] = readings["After"] - readings["Before"]
    if len(readings) < 2:
        raise NotApplicable(f"pair {pair.id} needs at least two complete units")
    return readings.reset_index(drop=True), notes


def _standardized_interval(t: float, n: int, level: float) -> tuple[float, float]:
    """Interval of Cohen's d_z: the noncentrality values that leave t in each tail, divided by sqrt(n)."""
    if t < 0:                                                 # scipy inverts the noncentral t for positive statistics
        low, high = _standardized_interval(-t, n, level)
        return -high, -low
    tail = (1 - level) / 2
    low, high = (float(nctdtrinc(n - 1, share, t)) / np.sqrt(n) for share in (1 - tail, tail))
    return low, high


def _paired_estimate(readings: pd.DataFrame, pair: PairedSpec, level: float) -> dict[str, float]:
    difference = readings["difference"]
    n, mean, sd = len(difference), float(difference.mean()), float(difference.std(ddof=1))
    if sd <= np.finfo(float).eps * max(abs(mean), readings[["Before", "After"]].abs().to_numpy().max()):
        raise NotApplicable(f"every unit of pair {pair.id} changed by the same amount, so there is no spread to test against")
    test = stats.ttest_1samp(difference, 0.0)
    interval = test.confidence_interval(level)
    d_low, d_high = _standardized_interval(float(test.statistic), n, level)
    return {"n": n, "mean": mean, "sd": sd, "low": float(interval.low), "high": float(interval.high),
            "t": float(test.statistic), "p_value": float(test.pvalue), "d_z": mean / sd, "d_low": d_low, "d_high": d_high,
            "before": float(readings["Before"].mean()), "after": float(readings["After"].mean())}


_CORRECTIONS = {"holm": "Holm", "fdr_bh": "Benjamini-Hochberg", "none": "no"}


def _corrected(p_values: list[float], method: str, alpha: float) -> np.ndarray:
    raw = np.array(p_values, dtype=float)
    return raw if method == "none" else multipletests(raw, alpha=alpha, method=method)[1]


def _pair_verdict(task: MethodTask, p_value: float, p_of: Callable[[pd.DataFrame, PairedSpec], float]) -> dict[str, Any]:
    """Is the change of this pair clear? With several change pairs the corrected p-value decides, here as in the
    comparison across pairs, so that one pair never gets two verdicts. `p_of` gives another pair's p-value by the same test."""
    alpha, method = task.limit("significance_level"), task.data.inputs.pair_correction
    family = next((m.family for m in task.data.measures if m.family), ())
    p_values = {}
    for pair in family:
        try:                                       # the rows another pair lacks are not exclusions of this one
            p_values[pair.id] = (p_value if pair.id == task.measure.pair.id else
                                 p_of(_paired_readings(replace(task, exclusions={}), pair)[0], pair))
        except NotApplicable:
            continue                               # left out of the comparison across pairs as well
    if len(p_values) < 2:
        return {"p_value": p_value, "rejects_null": bool(p_value < alpha)}
    adjusted = float(_corrected(list(p_values.values()), method, alpha)[list(p_values).index(task.measure.pair.id)])
    return {"p_value": p_value, "p_adjusted": adjusted, "correction": method, "comparisons": len(p_values),
            "rejects_null": bool(adjusted < alpha)}


def _difference_unit(unit: str) -> str:
    return "pp" if unit == "%" else unit


def _pair_params(pair: PairedSpec, name: str) -> dict[str, Any]:
    """What a sentence about a pair needs: the names a reader sees and the columns they stand for."""
    before = pair.before.replace("_", " ")
    return {"pair": pair.id, "pair_label": name, "pair_from": before, "baseline": before,
            "before": pair.before, "after": pair.after}


def _moved(readings: pd.DataFrame) -> dict[str, int]:
    """How many of the complete units went up, went down or stayed."""
    difference = readings["difference"]
    return {"units_up": int((difference > 0).sum()), "units_down": int((difference < 0).sum()),
            "units_unchanged": int((difference == 0).sum())}


NAMED_EXCEPTIONS = 3        # engine default: as many units as the cards of the first slide are named with their own change


def _unit_words(task: MethodTask, n: int) -> dict[str, Any]:
    """What the units of a pair are called ("teams"), from what the person said one row is or from the column that names them."""
    counted = task.data.row_unit
    column = next((c for c, role in task.data.inputs.column_roles.items() if role == "unit_id"), None)
    noun = counted.many if counted else _plural(re.sub(r"[\s_-]+(id|no|code|name)$", "", column.replace("_", " "), flags=re.I)) if column else ""
    return {"units": noun, "of_units": n}


def _unit_facts(task: MethodTask, pair: PairedSpec, readings: pd.DataFrame, key: str) -> list[FactDraft]:
    """How many units went which way and which ones, and by how much the few that went against the others moved. A mean
    says none of this: 24 of 36 units can fall by the same mean as 12 of 36. `key`: the fact of the mean change."""
    n, moved, unit = len(readings), _moved(readings), _difference_unit(task.measure.unit)
    words = {**_pair_params(pair, pair.name), **_unit_words(task, n)}
    named = next((c for c, role in task.data.inputs.column_roles.items() if role == "unit_id"), None)
    few = task.limit("paired.lines_max")
    sides = {"units_down": (readings["difference"] < 0, "lower"), "units_up": (readings["difference"] > 0, "higher"),
             "units_unchanged": (readings["difference"] == 0, "the same")}
    facts = []
    for side, (rows, how) in sides.items():
        names = readings["unit"][rows].tolist() if named and moved[side] <= few else []
        listed = f" ({', '.join(names)})" if names else ""
        facts.append(FactDraft(
            key=f"{key}.{side}", type="F01", number=float(moved[side]), decimals=0, n=n, aggregation="count", measure=pair.after,
            definition=(f"Number of {words['units'] or 'units'}, of {n} in all, whose {pair.after} is {how} "
                        f"{'as' if side == 'units_unchanged' else 'than'} their {pair.before}{listed}"),
            params={**words, "names": names}))
    # The side that fewer units took. With as many on either side there is no exception.
    against = "units_up" if moved["units_up"] < moved["units_down"] else "units_down"
    if named and 0 < moved[against] <= NAMED_EXCEPTIONS and moved["units_up"] != moved["units_down"]:
        for row in readings[sides[against][0]].to_dict("records"):
            facts.append(FactDraft(
                key=f"{key}.unit.{row['unit']}", type="F02", number=row["difference"], unit=unit, decimals=task.measure.decimals, n=1,
                definition=(f"Change in {pair.after} from {pair.before} of {row['unit']}, which went "
                            f"{'up' if row['difference'] > 0 else 'down'} while more {words['units'] or 'units'} went the other way"),
                direction=sign_word(row["difference"]), focus=[(named, row["unit"])],
                params={**{k: v for k, v in words.items() if k != "of_units"}, "one_unit": True,
                        "favorable": task.measure.favorable(row["difference"])}))
    return facts


def _unclear(clear: bool) -> str:
    """The end of a definition when the change could be zero: the slides then state it as uncertain."""
    return "" if clear else ", not clearly different from zero"


def paired_t(task: MethodTask) -> MethodOutput:
    """Mean change of the same units, after minus before (Student interval, Cohen's d_z)."""
    measure, pair = task.measure, task.measure.pair
    if pair is None:
        raise NotApplicable("a paired comparison needs a declared pair")
    level, unit = task.limit("confidence_level"), measure.unit
    dec, mdec = task.limit("display.decimals"), measure.decimals + 1
    readings, notes = _paired_readings(task, pair)
    counts = _unit_facts(task, pair, readings, "difference")
    try:
        est = _paired_estimate(readings, pair, level)
    except NotApplicable as exc:
        # Every unit moved by the same amount: there is nothing to test, and the change itself is known exactly.
        change = float(readings["difference"].mean())
        return MethodOutput(facts=[FactDraft(
            key="difference", type="F02", definition=f"Mean paired change in {pair.after} from {pair.before}", number=change,
            unit=_difference_unit(unit), decimals=mdec, n=len(readings), direction=sign_word(change), aggregation="mean",
            focus=[("pair", pair.name)], headline=True, null_value=0.0, scale="mean_difference",
            params={**_pair_params(pair, pair.name), **_moved(readings), "rejects_null": change != 0, "null_value": 0.0,
                    "favorable": measure.favorable(change)}), *counts],
            limitations=[f"No test was made: {exc}."], assumptions=notes)
    verdict = _pair_verdict(task, est["p_value"], lambda other, spec: _paired_estimate(other, spec, level)["p_value"])
    params = {**_pair_params(pair, pair.name), **verdict}
    facts = [FactDraft(key=key, type="F01", definition=f"Mean {column} of the paired units", number=est[key], unit=unit,
                       decimals=mdec, n=est["n"], aggregation="mean", measure=column, params={"pair": pair.id})
             for key, column in (("before", pair.before), ("after", pair.after))]
    facts.append(FactDraft(
        key="difference", type="F02",
        definition=f"Mean paired change in {pair.after} from {pair.before}{_unclear(params['rejects_null'])}",
        number=est["mean"], unit=_difference_unit(unit), decimals=mdec, n=est["n"], ci=(est["low"], est["high"]),
        ci_level=level, ci_kind="confidence", direction=sign_word(est["mean"]), aggregation="mean",
        focus=[("pair", pair.name)],
        params={**params, **_moved(readings), "null_value": 0.0, "test": "paired t-test", "t_statistic": est["t"],
                "df": est["n"] - 1, "sd": est["sd"], "d_z": est["d_z"], "favorable": measure.favorable(est["mean"]),
                **_change_axis(task, pair, est, level, mdec)},
        checks={"interval_excludes_zero": bool(est["low"] > 0 or est["high"] < 0)},
        headline=True, null_value=0.0, scale="mean_difference"))
    facts.append(FactDraft(
        key="effect_size", type="F02",
        definition=f"Standardized paired change in {pair.after} from {pair.before} "
                   f"(Cohen d_z: mean change / SD of the changes){_unclear(params['rejects_null'])}",
        number=est["d_z"], decimals=dec["ratio"], n=est["n"], ci=(est["d_low"], est["d_high"]), ci_level=level,
        ci_kind="confidence", direction=sign_word(est["mean"]), focus=[("pair", pair.name)],
        params={**params, "null_value": 0.0, "interval": "noncentral t"}))
    facts += counts
    tables = {}
    if len(readings) <= task.limit("paired.lines_max"):
        # The picture has one interval beside the lines: that of the mean change, with the mean itself in `difference`.
        tables["paired_lines"] = readings.assign(change=readings["difference"], difference=est["mean"], lower=est["low"],
                                                 upper=est["high"], interval_level=level)
    elif _stands_alone(task):
        # Too many units for a line each: how their changes spread, every unit counted once, around the same mean and interval.
        tables["paired_changes"] = readings.assign(mean_difference=est["mean"], lower=est["low"], upper=est["high"],
                                                   interval_level=level)
    limitations = []
    if "comparisons" in verdict:
        method = verdict["correction"]
        limitations.append(
            f"This p-value stands for one of {verdict['comparisons']} paired comparisons; "
            + ("it is not corrected for making several of them." if method == "none" else
               f"whether the change is clear follows the p-value after {_CORRECTIONS[method]} correction for all of them."))
    return MethodOutput(facts=facts, tables=tables, limitations=limitations,
                        assumptions=["The units of a paired comparison are independent of each other.", *notes])


def _change_axis(task: MethodTask, pair: PairedSpec, est: dict[str, float], level: float, decimals: int) -> dict[str, Any]:
    """What the title of an axis of changes is made of: the name of the change, and the interval its two outer lines mark.

    The bounds stay numbers: the check of a picture (verify/numbers.py) takes a text of a fact as given, numbers in it included.
    """
    language = task.data.inputs.language
    name, stated = name_and_unit(pair.after, pair.name)
    name = load_text(language)["chart_labels"]["difference_in"].format(name=name)
    return {"change_axis": with_unit(name, _difference_unit(task.measure.unit or stated)),
            "interval_word": read_registry_yaml("story", f"{language}.yaml")["intervals"]["confidence"],
            "change_level": level, "change_low": est["low"], "change_high": est["high"],
            "change_decimals": uncertainty_decimals((est["high"] - est["low"]) / 2, decimals)}


def _stands_alone(task: MethodTask) -> bool:
    """Does this pair need its own interval picture, or does the picture of all pairs already hold it?"""
    family = next((m for m in task.data.measures if m.family), None)
    return family is None or any(
        sq.measures and task.measure.answers_for(sq.measures) and not family.answers_for(sq.measures)
        for sq in task.data.spec.sub_questions)


def _walsh_average(ordered: np.ndarray, rank: int) -> float:
    """The rank-th smallest mean of two values (each also with itself), found without listing all n(n+1)/2 of them."""
    low, high = float(ordered[0]), float(ordered[-1])
    own = np.arange(len(ordered))
    while True:
        middle = (low + high) / 2
        if middle in (low, high):
            return high if np.maximum(np.searchsorted(ordered, 2 * low - ordered, "right") - own, 0).sum() < rank else low
        if np.maximum(np.searchsorted(ordered, 2 * middle - ordered, "right") - own, 0).sum() >= rank:
            high = middle
        else:
            low = middle


def _signed_rank_p(readings: pd.DataFrame, pair: PairedSpec) -> float:
    changed = readings["difference"][readings["difference"] != 0]
    if changed.empty:
        raise NotApplicable(f"no unit of pair {pair.id} changed")
    return float(stats.wilcoxon(changed, alternative="two-sided").pvalue)


def signed_rank(task: MethodTask) -> MethodOutput:
    """Wilcoxon signed-rank test with the Hodges-Lehmann shift. Units that did not change are left out of the test."""
    measure, pair = task.measure, task.measure.pair
    if pair is None:
        raise NotApplicable("a paired comparison needs a declared pair")
    readings, notes = _paired_readings(task, pair)
    difference = np.sort(readings["difference"].to_numpy())
    changed = difference[difference != 0]
    n, zeros = len(difference), len(difference) - len(changed)
    if not len(changed):
        raise NotApplicable(f"no unit of pair {pair.id} changed")
    test = stats.wilcoxon(changed, alternative="two-sided")
    ranks = stats.rankdata(np.abs(changed))
    up, down = float(ranks[changed > 0].sum()), float(ranks[changed < 0].sum())
    level, count = task.limit("confidence_level"), n * (n + 1) // 2
    shift = (_walsh_average(difference, (count + 1) // 2) + _walsh_average(difference, count // 2 + 1)) / 2
    # Hollander, Wolfe and Chicken (2014), section 3.3: normal approximation to the rank of the interval's ends.
    cut = int(np.floor(count / 2 - stats.norm.ppf((1 + level) / 2) * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    interval = (_walsh_average(difference, cut), _walsh_average(difference, count + 1 - cut)) if cut >= 1 else None
    verdict = _pair_verdict(task, float(test.pvalue), _signed_rank_p)
    rejects = verdict["rejects_null"]
    params = {**_pair_params(pair, pair.name), **verdict}
    shared = {"n": n, "unit": _difference_unit(measure.unit), "decimals": measure.decimals + 1, "focus": [("pair", pair.name)]}
    facts = [
        FactDraft(key="shift", type="F02", definition=f"Typical paired change in {pair.after} from {pair.before} (Hodges-Lehmann)",
                  number=shift, ci=interval, ci_level=level, ci_kind="confidence", direction=sign_word(shift),
                  params={**params, **_moved(readings), "null_value": 0.0, "test": "Wilcoxon signed-rank",
                          "w_statistic": float(test.statistic), "rank_biserial": (up - down) / (up + down),
                          "unchanged_units": zeros, "zero_method": "wilcox"},
                  headline=True, null_value=0.0, scale="location_shift", **shared),
        FactDraft(key="median", type="F02", definition=f"Median paired change in {pair.after} from {pair.before}",
                  number=float(np.median(difference)), direction=sign_word(float(np.median(difference))),
                  params=dict(params), **shared)]
    if zeros:
        notes.append(f"{zeros} unchanged units were left out of the signed-rank test of pair {pair.id}.")
    return MethodOutput(facts=facts, rejects_null=rejects, assumptions=notes)


def _same_scale(pairs: list[PairedSpec], units: list[str]) -> bool:
    """May the pairs share one axis? Yes when every unit is known and equal, or shared columns link all pairs.

    Columns without a known unit are not assumed to match: their changes are compared in standard deviations.
    """
    if len(set(units)) == 1 and units[0]:
        return True
    linked = {pairs[0].before, pairs[0].after}
    waiting = list(pairs[1:])
    while found := [p for p in waiting if linked & {p.before, p.after}]:
        for pair in found:
            linked |= {pair.before, pair.after}
            waiting.remove(pair)
    return not waiting


def paired_family(task: MethodTask) -> MethodOutput:
    """Every change pair in one comparison, with p-values corrected for making several of them."""
    pairs = list(task.measure.family)
    if len(pairs) < 2:
        raise NotApplicable("a comparison across pairs needs at least two change pairs")
    contexts = {m.pair.id: m for m in task.data.measures if m.pair}
    level, alpha = task.limit("confidence_level"), task.limit("significance_level")
    method = task.data.inputs.pair_correction
    done, notes, left_out = [], [], []
    for pair in pairs:
        try:
            readings, made = _paired_readings(task, pair)
            done.append((pair, contexts[pair.id], {**_paired_estimate(readings, pair, level), "moved": _moved(readings)}))
            notes += made
        except NotApplicable as exc:
            left_out.append(f"Pair {pair.id} was left out of the comparison across pairs: {exc}.")
    if len(done) < 2:
        raise NotApplicable("fewer than two pairs could be compared")
    adjusted = _corrected([est["p_value"] for _, _, est in done], method, alpha)
    same = _same_scale([pair for pair, _, _ in done], [context.unit for _, context, _ in done])
    names = [pair.name for pair, _, _ in done]
    names = [f"{name} vs {pair.before.replace('_', ' ')}" if names.count(name) > 1 else name
             for name, (pair, _, _) in zip(names, done)]
    correction = _CORRECTIONS[method]
    facts, effects, levels = [], [], []
    for (pair, context, est), p, name in zip(done, adjusted, names):
        clear = bool(p < alpha)
        params = {**_pair_params(pair, name), "rejects_null": clear, "null_value": 0.0, "p_value": est["p_value"],
                  "p_adjusted": float(p), "correction": method, "comparisons": len(done), "d_z": est["d_z"],
                  "favorable": context.favorable(est["mean"]), **est["moved"]}
        shared = {"type": "F02", "n": est["n"], "ci_level": level, "ci_kind": "confidence", "measure": pair.after,
                  "direction": sign_word(est["mean"]), "focus": [("pair", name)]}
        facts.append(FactDraft(
            key=f"change.{pair.id}", definition=f"Mean paired change in {pair.after} from {pair.before}{_unclear(clear)}",
            number=est["mean"], unit=_difference_unit(context.unit), decimals=context.decimals + 1,
            ci=(est["low"], est["high"]), aggregation="mean", params=params, **shared))
        if not same:
            facts.append(FactDraft(
                key=f"standardized.{pair.id}",
                definition=f"Standardized paired change in {pair.after} from {pair.before} (Cohen d_z){_unclear(clear)}",
                number=est["d_z"], decimals=task.limit("display.decimals")["ratio"], ci=(est["d_low"], est["d_high"]),
                params=dict(params), **shared))
        shown = (est["mean"], est["low"], est["high"]) if same else (est["d_z"], est["d_low"], est["d_high"])
        effects.append((name, *shown, "mean_difference" if same else "standardized_change", est["mean"], est["d_z"],
                        est["p_value"], float(p), "Significant" if clear else "Not significant", est["n"], level))
        levels.append((name, est["before"], est["after"], est["mean"]))
    # The clearest change leads: it is the one a title about a single pair should state. A large standardized change of
    # few units that may still be zero does not come before one that is clear.
    facts.sort(key=lambda fact: (not fact.params["rejects_null"], -abs(fact.params["d_z"])))
    significant = int((adjusted < alpha).sum())
    facts.append(FactDraft(
        key="significant", type="F02",
        definition=f"Paired comparisons with a clear change out of {len(done)} ({correction} correction)",
        number=significant, decimals=0, n=min(est["n"] for _, _, est in done),     # units, as for the changes it counts
        params={"comparisons": len(done), "alpha": alpha, "correction": method, "same_scale": same}))
    tables = {"pair_effects": pd.DataFrame(effects, columns=[
        "pair", "estimate", "ci_low", "ci_high", "scale", "difference", "d_z", "p_value", "p_adjusted", "significance",
        "n", "ci_level"])}
    if same:
        tables["pair_levels"] = pd.DataFrame(levels, columns=["pair", "Before", "After", "difference"])
    limitations = [*left_out]
    if method == "none":
        limitations.append(f"The p-values of {len(done)} paired comparisons are not corrected for multiple testing.")
    else:
        limitations.append(f"The {correction} correction applies to the p-values; each interval stands on its own.")
    if not same:
        limitations.append("The pairs have different or unknown units, so their changes are compared in standard deviations.")
    return MethodOutput(facts=facts, tables=tables, limitations=limitations,
                        assumptions=["The units of a paired comparison are independent of each other.", *dict.fromkeys(notes)])


# ---------------------------------------------------------------- MTH-016

def fisher_exact(task: MethodTask) -> MethodOutput:
    group, base, other = _two_groups(task)
    cells = [[int(y.sum()), int(len(y) - y.sum())] for y in (other, base)]
    p = float(stats.fisher_exact(cells, alternative="two-sided").pvalue)
    fact = FactDraft(key="exact_p", type="F02", definition="Two-sided Fisher exact p-value for equal event odds",
                     number=p, decimals=task.limit("display.decimals")["p_value"], n=len(base)+len(other),
                     breakdown=group.column, params={"cells": cells, "p_value": p, "baseline": group.baseline})
    return MethodOutput(facts=[fact], rejects_null=p < task.limit("significance_level"))


def chi_square(task: MethodTask) -> MethodOutput:
    group = task.data.group
    if group is None:
        raise NotApplicable("the chi-square test needs a group column")
    if task.data.dependence:
        raise NotApplicable(task.data.dependence)
    frame = task.complete(group.column, task.measure.field)
    table = pd.crosstab(frame[group.column], frame[task.measure.field])
    chi2, p_value, dof, expected = stats.chi2_contingency(table.values, correction=False)
    cramers_v = float(stats.contingency.association(table.values, method="cramer"))
    fact = FactDraft(
        key="cramers_v", type="F15",
        definition=f"Strength of the association between {group.column} and {task.measure.field} (Cramér's V, 0 to 1)",
        number=cramers_v, decimals=3, n=int(table.values.sum()), breakdown=group.column,
        params={"chi_square": float(chi2), "p_value": float(p_value), "degrees_of_freedom": int(dof),
                "smallest_expected_count": float(expected.min()), "test": "chi-square test of independence"})
    counts = table.reset_index().melt(id_vars=group.column, var_name="outcome", value_name="count")
    counts = counts.rename(columns={group.column: "group"})
    counts["expected"] = [expected[list(table.index).index(g), list(table.columns).index(o)]
                          for g, o in zip(counts["group"], counts["outcome"])]
    return MethodOutput(facts=[fact], tables={"contingency": counts},
                        rejects_null=bool(p_value < task.limit("significance_level")))


# ---------------------------------------------------------------- MTH-022, MTH-068

def sample_ratio(task: MethodTask) -> MethodOutput:
    """Assignment ratio check: observed group sizes against the designed shares (chi-square goodness of fit)."""
    group = task.data.group
    if group is None:
        raise NotApplicable("the assignment ratio check needs a group column")
    if task.data.dependence:
        raise NotApplicable(task.data.dependence)
    frame = task.complete(group.column)
    labels = frame[group.column].astype(str)
    counts = labels.value_counts().reindex(group.levels)
    expected = np.full(len(counts), counts.sum() / len(counts))        # limits: experiment.designed_share = equal
    chi2, p_value = stats.chisquare(counts.values, expected)
    threshold = task.limit("experiment.srm_p_threshold")
    other = group.others[0]
    share = 100 * counts[other] / counts.sum()
    designed = 100 / len(counts)
    detail = (f"{', '.join(f'{label} {int(n):,}' for label, n in counts.items())}; designed share "
              f"{designed:.0f} % each (assumed equal); chi-square p = {p_value:.3f}")
    check = (attention("assignment_ratio", "Assignment ratio matches the design",
                       detail + f", below the {threshold} limit: the groups are not the size the design gives.")
             if p_value < threshold else
             passed("assignment_ratio", "Assignment ratio matches the design", detail + "."))
    fact = FactDraft(
        key="share", type="F03",
        definition=f"Share of rows assigned to {group.column} = {other}, against the designed {designed:.0f} %",
        number=float(share), unit="%", decimals=task.limit("display.decimals")["percent"], n=int(counts.sum()),
        breakdown=group.column, focus=[(group.column, other)],
        params={"chi_square": float(chi2), "p_value": float(p_value), "designed_share_pct": designed,
                "threshold": threshold, "mismatch": bool(p_value < threshold)})
    tables = {"srm": pd.DataFrame({"group": counts.index, "observed": counts.values.astype(int), "expected": expected,
                                   "share_pct": 100 * counts.values / counts.sum(),
                                   "designed_share_pct": designed})}
    time = task.data.time
    if time is not None:
        task.exclusions["undated exposures in daily table"] = int(frame[time.column].isna().sum())
        daily = frame.groupby([time.column, group.column]).size().reset_index(name="exposures")
        tables["srm_by_period"] = daily.rename(columns={time.column: "date", group.column: "group"})
    return MethodOutput(facts=[fact], tables=tables, trust_checks=[check],
                        stats={"srm_mismatch": float(p_value < threshold)},
                        assumptions=["The designed assignment share was not given; equal shares per group are assumed."])


def experiment_design(task: MethodTask) -> MethodOutput:
    """The design side of a randomized experiment: who is in which group, and whether a unit is in more than one."""
    group = task.data.group
    if group is None:
        raise NotApplicable("an experiment needs a group column")
    unit = next((c for c, role in task.data.inputs.column_roles.items() if role == "unit_id"), None)
    frame = task.complete(group.column, unit)
    counts = frame[group.column].astype(str).value_counts().reindex(group.levels, fill_value=0)
    facts = [FactDraft(key=f"units.{label}", type="F01", definition=f"Rows in {group.column} = {label}",
                       number=float(n), decimals=0, n=int(n), aggregation="count", breakdown=group.column,
                       focus=[(group.column, label)]) for label, n in counts.items()]
    checks = []
    if unit:
        mixed = int((frame.groupby(unit)[group.column].nunique() > 1).sum())
        repeated = int(frame.duplicated([unit, group.column]).sum())
        label = "One assignment row per unit"
        detail = f"{mixed} units in multiple groups, {repeated} extra rows within groups."
        if task.data.dependence:
            checks.append(attention("single_exposure", label, detail + " " + task.data.dependence))
        else:
            checks.append(passed("single_exposure", label, detail))
    design = pd.DataFrame({"group": counts.index, "n": counts.values.astype(int),
                           "share_pct": 100 * counts.values / counts.sum()})
    output = MethodOutput(facts=facts, tables={"design": design}, trust_checks=checks)
    if len(group.levels) != 2 or task.data.dependence:
        return output
    if task.measure.outcome_type == "time_to_event":
        if task.measure.unit == "days":
            _exposure_curve(task, output)
        return output
    # Reuse the comparison and segment estimators. Identical pictures from
    # A02/A11, B13 or the SRM check are folded by the deck's same-picture rule.
    binary = task.measure.outcome_type == "binary"
    metric = task.measure.field
    observed = frame.dropna(subset=[metric])
    arms = [observed.loc[observed[group.column].astype(str) == label, metric] for label in group.levels]
    if min(v.nunique() for v in arms) < 2:
        return output
    level = task.limit("confidence_level")
    effect = _estimator(task.measure.outcome_type)(*arms, level)
    unit = "pp" if binary else task.measure.unit
    output.tables["design_effect"] = pd.DataFrame([dict(metric=metric, estimate=effect["estimate"],
        lower=effect["ci_low"], upper=effect["ci_high"])])
    output.facts.append(FactDraft(key="effect", type="F02", definition=f"Difference in {metric} by assignment",
        number=effect["estimate"], unit=unit, decimals=task.measure.decimals+1, n=len(observed),
        ci=(effect["ci_low"], effect["ci_high"]), ci_kind="confidence", ci_level=level, breakdown=group.column))
    if task.data.segment_dims:
        from dataclasses import replace
        try:
            segments = subgroup_effects(replace(task, exclusions={}))
        except NotApplicable as exc:
            output.limitations.append(str(exc))
        else:
            output.tables.update(segments.tables)
            output.facts.append(segments.facts[0])
    if task.data.time:
        date = task.data.time.column
        daily = frame.groupby([date, group.column]).size().reset_index(name="exposures")
        output.tables["srm_by_period"] = daily.rename(columns={date: "date", group.column: "group"})
        if binary:
            output.tables["cumulative"] = _cumulative_effect(observed, date, group, metric, level)
            output.limitations.append("Cumulative intervals are pointwise and do not support early stopping.")
    if binary:
        # A/A randomization under the sharp null. Sampling the number of
        # successes is exactly equivalent to permuting all binary outcomes.
        n, n1 = len(observed), len(arms[1])
        count = int(observed[metric].sum())
        trials = task.limit("two_groups.bootstrap_resamples")
        rng = np.random.default_rng(task.limit("random_seed"))
        hits = rng.hypergeometric(count, n-count, n1, size=trials)
        se = np.sqrt(count/n * (1-count/n) * (1/n1 + 1/(n-n1)))
        p = 2*stats.norm.sf(np.abs(hits/n1 - (count-hits)/(n-n1))/se)
        output.tables["aa_null"] = pd.DataFrame({"p_value": p})
        output.facts.append(FactDraft(key="aa", type="F01", number=float(p.mean()), n=trials, decimals=3,
            definition="Mean score-test p-value across simulated A/A assignments",
            params={"seed": task.limit("random_seed"), "trials": trials}))
    return output


def _obrien_fleming(fractions, alpha):
    """Calibrate the common two-sided Brownian boundary over the entire planned schedule.

    Under the canonical joint null, B(t) = sqrt(t) Z(t) has independent N(0, dt)
    increments. Integrate only paths still inside (-c, c) after each look.
    """
    increments = np.diff(fractions, prepend=0)
    # A Bonferroni boundary brackets the root. Resolve the narrowest transition
    # with at least two quadrature nodes per SD at the widest node spacing.
    ceiling = stats.norm.isf(alpha / (2 * len(fractions)))
    order = int(np.ceil(2 * np.pi * ceiling / np.sqrt(increments.min())))
    nodes, weights = roots_legendre(order)

    def residual(c):
        x = c * nodes
        mass = c * weights * stats.norm.pdf(x, scale=np.sqrt(increments[0]))
        for dt in increments[1:]:
            # Closely spaced looks require a finer grid. Integrate in blocks
            # with a working target of one MiB per double-precision array.
            block = max(1, (1 << 20) // x.nbytes)
            density = np.empty_like(mass)
            for start in range(0, order, block):
                part = slice(start, start + block)
                transition = stats.norm.pdf(x[part, None] - x, scale=np.sqrt(dt))
                density[part] = transition @ mass
            mass = c * weights * density
        return mass.sum() - (1 - alpha)

    return brentq(residual, 0, ceiling) / np.sqrt(fractions)


def sequential_monitoring(task: MethodTask) -> MethodOutput:
    """Cumulative treatment-minus-control Z at the predeclared analysis times."""
    data, metric = task.data, task.measure.field
    group, look, plan = data.group, data.interim_look, data.inputs.planned_looks
    frame = data.frame
    if not np.isfinite(frame[metric].astype(float)).all():
        raise NotApplicable("planned looks need a complete outcome for every assigned unit")
    fractions = np.asarray(plan, dtype=float) / plan[-1]
    alpha = task.limit("significance_level")
    bounds = _obrien_fleming(fractions, alpha)
    binary = task.measure.outcome_type == "binary"
    rows = []
    for i, (fraction, bound) in enumerate(zip(fractions, bounds), 1):
        sample = frame.loc[frame[look] <= i]
        if len(sample) < plan[i-1]:
            break
        labels = sample[group.column].astype(str)
        a, b = (sample.loc[labels == label, metric].astype(float) for label in group.levels)
        if min(len(a), len(b)) < (1 if binary else 2):
            raise NotApplicable(f"too few observations per arm at look {i}")
        if binary:
            pooled = (a.sum() + b.sum()) / len(sample)
            variance = pooled * (1 - pooled) * (1/len(a) + 1/len(b))
        else:
            variance = a.var() / len(a) + b.var() / len(b)
        if variance <= 0:
            raise NotApplicable(f"zero standard error at look {i}")
        z = (b.mean() - a.mean()) / np.sqrt(variance)
        rows.append((i, fraction, z, -bound, bound, len(a), len(b), abs(z) >= bound))
    path = pd.DataFrame(rows, columns=["look", "information_fraction", "observed_z", "lower",
                                       "upper", "n_control", "n_treatment", "crossed"])
    crossing = path.loc[path.crossed, "look"]
    fact = FactDraft(key="sequential_z", type="F02", number=rows[-1][2], n=len(frame), decimals=2, unit="SE",
        definition=f"Observed Z for {metric} at look {len(rows)} under two-sided O'Brien-Fleming monitoring",
        params={"alpha": alpha, "planned_looks": plan, "boundary": "O'Brien-Fleming",
                "baseline": group.baseline, "comparison": group.others[0],
                "first_crossing": int(crossing.iloc[0]) if len(crossing) else None,
                "path": path.to_dict("records")})
    return MethodOutput(facts=[fact], tables={"sequential": path},
        assumptions=["Information follows planned sample size under stable allocation and variance. "
                     "Two-sided O'Brien-Fleming limits use the joint normal approximation."])


def _cumulative_effect(frame, date, group, metric, level):
    counts = frame.groupby([date, frame[group.column].astype(str)])[metric].agg(["sum", "size"])
    totals = counts.unstack(fill_value=0).cumsum()
    rows = []
    for day, row in totals.iterrows():
        (x0, n0), (x1, n1) = [(row["sum", g], row["size", g]) for g in group.levels]
        if min(n0, n1) == 0:
            continue
        lo, hi = confint_proportions_2indep(x1, n1, x0, n0, method="newcomb", compare="diff", alpha=1-level)
        rows.append((day, 100*(x1/n1-x0/n0), 100*lo, 100*hi))
    return pd.DataFrame(rows, columns=["date", "difference_pp", "lower", "upper"])


def _exposure_curve(task, output):
    """Fixed randomized cohorts, comparison minus baseline survival in percentage points."""
    from .survival import _groups, km_estimate
    data = task.data
    level = task.limit("confidence_level")
    curves = []
    # Bonferroni limits for the two arms give a conservative pointwise interval.
    for _, rows in _groups(task):
        if rows.empty:
            return
        curve = km_estimate(rows[data.duration].to_numpy(), rows[data.event].to_numpy(), (1+level)/2)
        curves.append(curve.drop_duplicates("time", keep="last").set_index("time"))
    days = curves[0].index.union(curves[1].index)
    days = days[days <= min(c.index.max() for c in curves)]
    a, b = [c.reindex(days, method="ffill") for c in curves]
    diff = 100*(b.survival-a.survival)
    output.tables["exposure"] = pd.DataFrame({"days": days, "difference_pp": diff,
        "lower": 100*(b.ci_low-a.ci_high), "upper": 100*(b.ci_high-a.ci_low)}).reset_index(drop=True)
    output.facts.append(FactDraft(key="exposure", type="F02", number=float(diff.iloc[-1]), unit="pp",
        definition="Event-free share difference at the last common follow-up in fixed randomized cohorts",
        params={"days": float(days[-1])}, n=sum(int(c.at_risk.iloc[0]) for c in curves)))


# ---------------------------------------------------------------- MTH-040, MTH-019

def _estimator(outcome_type: str) -> Callable[..., dict[str, Any]]:
    from .survival import hazard_estimate          # local import: survival imports nothing from here

    return {"binary": proportion_estimate, "continuous": mean_estimate, "time_to_event": hazard_estimate}[outcome_type]


def _cochran_q(estimates: np.ndarray, errors: np.ndarray) -> float:
    """p-value of the test that the subgroup estimates share one value (the interaction test)."""
    weights = 1 / errors**2
    pooled = (weights * estimates).sum() / weights.sum()
    q = float((weights * (estimates - pooled) ** 2).sum())
    return float(stats.chi2.sf(q, len(estimates) - 1))


def subgroup_effects(task: MethodTask) -> MethodOutput:
    """The two-group effect inside each level of each segment column, with an interaction test per column."""
    data, measure, group = task.data, task.measure, task.data.group
    if group is None or len(group.levels) != 2:
        raise NotApplicable("subgroup analysis compares exactly two groups")
    level = task.limit("confidence_level")
    estimate = _estimator(measure.outcome_type)
    columns = [data.duration, data.event] if measure.outcome_type == "time_to_event" else [measure.field]

    if data.dependence:
        raise NotApplicable(data.dependence)
    complete = task.complete(*columns, group.column)

    def effect(frame: pd.DataFrame) -> dict[str, Any]:
        labels = frame[group.column].astype(str)
        base, other = frame[labels == group.baseline], frame[labels == group.others[0]]
        if min(len(base), len(other)) < 2:
            raise NotApplicable("too few observations in one arm")
        if measure.outcome_type == "binary":
            rate = frame[measure.field].mean()
            if min(rate, 1-rate) * min(len(base), len(other)) < task.limit("two_groups.expected_count_min"):
                raise NotApplicable("small expected count")
            if any(x[measure.field].nunique() < 2 for x in (base, other)):
                raise NotApplicable("zero variance in an arm")
        if measure.outcome_type == "time_to_event":
            if not all(x[data.event].sum() for x in (base, other)):
                raise NotApplicable("no events in an arm")
            return estimate(base[columns], other[columns], level)
        return estimate(base[measure.field].astype("float64"), other[measure.field].astype("float64"), level)

    overall = effect(complete)
    rows = [{"dimension": "(all)", "subgroup": "all", "label": "All", **overall, "interaction_p": np.nan, "is_overall": True}]
    notes = ["Subgroups are exploratory. Their pre-treatment status has not been confirmed."]
    for dimension in data.segment_dims:
        missing = int(complete[dimension].isna().sum())
        task.exclusions[f"unclassified {dimension} in interaction only"] = missing
        found = []
        try:
            for value, part in complete.groupby(dimension, sort=True, observed=True):
                result = effect(part)
                if not np.isfinite(result["se"]) or result["se"] <= 0:
                    raise NotApplicable("invalid standard error")
                found.append({"dimension": dimension, "subgroup": level_text(value),
                              "label": f"{dimension} = {level_text(value)}", **result, "is_overall": False})
            if len(found) < 2:
                raise NotApplicable("fewer than two observed levels")
        except (NotApplicable, np.linalg.LinAlgError) as exc:
            notes.append(f"Skipped {dimension} interaction ({exc}).")
            task.exclusions[f"sparse {dimension} interaction"] = len(complete) - missing
            continue
        values = np.array([r["estimate"] for r in found])
        errors = np.array([r["se"] for r in found])
        if overall["log_scale"]:
            values = np.log(values)                    # a ratio estimate reports its standard error on the log scale
        p_interaction = _cochran_q(values, errors)
        rows += [{**r, "interaction_p": p_interaction} for r in found]
    table = pd.DataFrame(rows)[["dimension", "subgroup", "label", "estimate", "ci_low", "ci_high", "n", "n_other",
                                "n_baseline", "events", "p_value", "interaction_p", "is_overall", "scale", "null_value"]]

    null = overall["null_value"]
    parts = table[~table["is_overall"]]
    along = np.sign(parts["estimate"] - null) == np.sign(overall["estimate"] - null)
    doubtful = (parts["ci_low"] <= null) & (parts["ci_high"] >= null)
    agreeing, exceptions, uncertain, leaning_away = (
        parts.loc[rows, "label"].tolist() for rows in (along & ~doubtful, ~along & ~doubtful, doubtful, ~along & doubtful))
    is_ratio = overall["log_scale"]
    unit = "" if is_ratio else ("pp" if measure.outcome_type == "binary" else measure.unit)
    dec = task.limit("display.decimals")
    decimals = dec["ratio"] if is_ratio else dec["points"] if measure.outcome_type == "binary" else measure.decimals + 1
    what = {"pp_difference": "difference in percentage points", "mean_difference": "difference in means",
            "hazard_ratio": "hazard ratio"}[overall["scale"]]
    comparison = f"{group.others[0]} vs {group.baseline}"
    if parts.empty:
        raise NotApplicable(" ".join(notes))
    interaction = {d: float(parts.loc[parts["dimension"] == d, "interaction_p"].iloc[0]) for d in parts["dimension"].unique()}
    counted = dict(type="F18", decimals=0, n=int(overall["n"]), breakdown=", ".join(data.segment_dims), compares_groups=False)
    # Every subgroup is in one of three lists: it agrees, it goes the other way, or its interval cannot tell.
    facts = [FactDraft(
        key="clear_direction", number=float(len(agreeing)),
        definition=(f"Number of subgroups (of {len(parts)}) in which the {what} for {measure.field}, {comparison}, "
                    "points the same way as in all rows and its interval excludes no difference"),
        params={"subgroups": int(len(parts)), "agreeing": agreeing, "exceptions": exceptions, "uncertain": uncertain,
                "uncertain_opposite": leaning_away, "interaction_p": interaction, "overall_estimate": overall["estimate"]}, **counted)]
    rows_of = {d: {level_text(value): count for value, count in data.frame[d].value_counts().items()} for d in interaction}
    named = parts["subgroup"].value_counts()            # "Yes" in two columns: a reader needs the column too
    for row in parts.to_dict("records"):
        every = int(rows_of[row["dimension"]][row["subgroup"]])         # its rows without an outcome included
        facts.append(FactDraft(
            key=f"effect.{row['dimension']}.{row['subgroup']}", type="F02",
            definition=f"{what.capitalize()} for {measure.field}, {comparison}, where {row['label']}",
            number=row["estimate"], unit=unit, decimals=decimals, n=int(row["n"]),
            ci=(row["ci_low"], row["ci_high"]), ci_level=level, ci_kind="confidence",
            direction=sign_word(row["estimate"] - null, "higher" if is_ratio else "increase", "lower" if is_ratio else "decrease"),
            breakdown=row["dimension"], subspace=[(row["dimension"], row["subgroup"])],
            focus=[(group.column, group.others[0])],
            params={"scale": row["scale"], "p_value": row["p_value"],
                    "interaction_p": row["interaction_p"], "exploratory": True,
                    "n_baseline": int(row["n_baseline"]), "n_other": int(row["n_other"]),
                    "rows": every, "missing": every - int(row["n"]),
                    **({"shared_name": True} if named[row["subgroup"]] > 1 else {})},
            compares_groups=False))
    facts.append(FactDraft(
        key="same_direction", number=float(along.sum()),
        definition=(f"Number of subgroup estimates (of {len(parts)}) on the same side of no difference as in all rows, "
                    f"however uncertain, for {measure.field}, {comparison}"),
        params={"subgroups": int(len(parts)), "opposite_estimates": exceptions + leaning_away}, **counted))
    # The comparison of all rows and the one inside a column rest on different rows. Both counts start from the same table.
    split = {d: {"without_category": task.exclusions[f"unclassified {d} in interaction only"],
                 "used": int(parts.loc[parts["dimension"] == d, "n"].sum())} for d in interaction}
    for fact in facts:
        fact.params["denominator"] = {"rows": len(data.frame), "without_outcome": len(data.frame) - len(complete),
                                      "used": len(complete), "split": split}
    return MethodOutput(facts=facts, tables={"subgroup_effects": table}, limitations=notes)


def multiplicity(task: MethodTask) -> MethodOutput:
    """Holm correction over the dimension-level interactions of the result this cross-checks."""
    table = task.main_table()
    parts = table[~table["is_overall"]].drop_duplicates("dimension").copy()
    if parts.empty:
        raise NotApplicable("no estimable interaction")
    parts["p_value"] = parts["interaction_p"]
    parts["subgroup"] = "all levels"
    parts["label"] = parts["dimension"] + " interaction"
    method, alpha = task.limit("subgroups.multiplicity_method"), task.limit("significance_level")
    reject, adjusted, _, _ = multipletests(parts["p_value"].values, alpha=alpha, method=method)
    parts["p_adjusted"], parts["significant_after_correction"] = adjusted, reject
    raw = int((parts["p_value"] < alpha).sum())
    fact = FactDraft(
        key="remaining", type="F18",
        definition=(f"Number of the {len(parts)} interaction tests that stay significant at {alpha:g} after "
                    f"{method.capitalize()} correction for making {len(parts)} comparisons"),
        number=float(reject.sum()), decimals=0,
        params={"adjusted_interaction_p": dict(zip(parts["dimension"], adjusted)), "comparisons": int(len(parts)), "significant_before_correction": raw, "method": method})
    adjusted_table = parts[["dimension", "subgroup", "label", "p_value", "p_adjusted", "significant_after_correction"]]
    return MethodOutput(facts=[fact], tables={"adjusted": adjusted_table.reset_index(drop=True)})


# ---------------------------------------------------------------- MTH-013, MTH-033

def _panel(task: MethodTask):
    """One observation per person and visit, in stable order. Keep the original visit grid."""
    roles = task.data.domain_columns
    unit, visit = roles["unit_id"][0], roles["visit"][0]
    group = roles.get("group", [None])[0]
    covariates = roles.get("covariate", [])
    frame = task.complete(unit, visit, task.measure.field, group, *covariates).sort_values([unit, visit])
    if frame.duplicated([unit, visit]).any():
        raise NotApplicable("each unit needs at most one observation per visit")
    if group and frame.groupby(unit, observed=True)[group].nunique().max() > 1:
        raise NotApplicable("group must be constant within a unit")
    grid = task.data.frame[visit].dropna().drop_duplicates().sort_values()
    if len(grid) < 2 or frame[unit].nunique() == len(frame):
        raise NotApplicable("a trajectory needs repeated observations across visits")
    labels = frame[group].astype(str) if group else pd.Series("All", index=frame.index)
    series = sorted(labels.unique())
    return frame, unit, visit, grid.tolist(), labels, series, covariates


def _trajectory(task, name, rows, changes, incomplete, assumption):
    """Record each plotted interval and the last-minus-first contrast with its own covariance."""
    table = pd.DataFrame(rows, columns=["visit", "series", "estimate", "lower", "upper", "n"])
    table["difference"] = np.nan
    if len(changes) == 2:
        first, second = changes
        means = table.pivot(index="visit", columns="series", values="estimate")
        table["difference"] = table.visit.map(means[second] - means[first])
    m = task.measure
    common = dict(unit=m.unit, decimals=m.decimals+1, ci_level=task.limit("confidence_level"), ci_kind="confidence")
    facts = []
    for i, (series, (change, radius, n, params)) in enumerate(changes.items()):
        facts.append(FactDraft(key=f"change.{i}" if i else "change", type="F02",
            definition=f"Change in mean {m.field} from first to last visit ({series})",
            number=change, ci=(change-radius, change+radius), n=n, direction=sign_word(change),
            params=dict(params, series=series, first=table.visit.iloc[0], last=table.visit.iloc[-1]), **common))
    for i, row in enumerate(table.itertuples()):
        facts.append(FactDraft(key=f"mean.{i}", type="F01",
            definition=f"Mean {m.field} at visit {row.visit} ({row.series})",
            number=row.estimate, ci=(row.lower, row.upper), n=row.n, aggregation="mean",
            params={"visit": row.visit, "series": row.series, "difference": row.difference}, **common))
    incomplete = incomplete or any(task.exclusions.values())
    return MethodOutput(facts=facts, tables={name: table}, stats={"incomplete": bool(incomplete)},
                        assumptions=[assumption])


def repeated(task: MethodTask) -> MethodOutput:
    """Within each arm, fit the one-factor repeated-measures ANOVA on complete subjects."""
    frame, unit, visit, visits, labels, series, _ = _panel(task)
    if len(visits) < task.limit("longitudinal.min_visits"):
        raise NotApplicable("repeated-measures ANOVA needs at least three visits")
    complete = frame.groupby(unit, observed=True)[visit].transform("size") == len(visits)
    task.exclusions["observed rows of incomplete units"] = int((~complete).sum())
    rows, changes = [], {}
    for name in series:
        cohort = frame[complete & (labels == name)]
        if cohort[unit].nunique() < 2:
            raise NotApplicable("repeated measures need two complete units per series")
        y = cohort.pivot(index=unit, columns=visit, values=task.measure.field)[visits].to_numpy(float)
        n, k = y.shape
        means = y.mean(axis=0)
        residuals = y - means
        residuals -= residuals.mean(axis=1, keepdims=True)
        # Orthogonal visit and unit-by-visit sums of squares. Eigenvalues of the
        # centered covariance give the Greenhouse-Geisser correction without a dense projector.
        eigen = np.linalg.svd(residuals, compute_uv=False)**2
        if eigen.sum() <= 0:
            raise NotApplicable("repeated-measures ANOVA needs positive within-unit residual variance")
        f = n * (n-1) * np.sum((means - means.mean())**2) / eigen.sum()
        epsilon = eigen.sum()**2 / ((k-1) * np.sum(eigen**2))
        df = (k-1, (n-1)*(k-1))
        params = dict(units=n, visits=k, f_statistic=f, df=df, p_uncorrected=stats.f.sf(f, *df),
                      gg_epsilon=epsilon, p_value=stats.f.sf(f, df[0]*epsilon, df[1]*epsilon))
        t = stats.t.ppf((1+task.limit("confidence_level"))/2, n-1)
        radii = t * stats.sem(y, axis=0)
        for v, mean, radius in zip(visits, means, radii):
            rows.append((v, name, mean, mean-radius, mean+radius, n))
        delta = y[:, -1] - y[:, 0]
        changes[name] = (delta.mean(), t * stats.sem(delta), n, params)
    return _trajectory(task, "rm_trajectory", rows, changes, not complete.all(),
        "Complete units only. Visit tests use Greenhouse-Geisser correction within each group. "
        "Mean intervals are pointwise and the change interval uses paired differences.")


def mixed(task: MethodTask) -> MethodOutput:
    """REML subject intercepts. Predict fixed effects at the pooled observed covariate means."""
    frame, unit, visit, visits, labels, series, covariates = _panel(task)
    counts = frame.groupby(unit, observed=True).size()
    if len(counts) < task.limit("longitudinal.min_groups"):
        raise NotApplicable("too few units for random intercepts")
    if len(visits) + len(series) - 1 + len(covariates) >= len(frame):
        raise NotApplicable("mixed model needs residual degrees of freedom")
    v = pd.Categorical(frame[visit], categories=visits).codes
    g = pd.Categorical(labels, categories=series).codes
    cov = frame[covariates].to_numpy(float)
    center = cov.mean(axis=0)
    # One indicator per visit replaces the intercept. The first group is the reference.
    fixed = np.column_stack([np.eye(len(visits))[v], np.eye(len(series))[g, 1:], cov-center])
    if np.linalg.matrix_rank(fixed) < fixed.shape[1]:
        raise NotApplicable("mixed model needs full-rank fixed effects with residual degrees of freedom")
    try:
        fit = MixedLM(frame[task.measure.field].to_numpy(float), fixed, groups=frame[unit].to_numpy()).fit(reml=True)
        covariance = fit.cov_params()[:fixed.shape[1], :fixed.shape[1]]
    except np.linalg.LinAlgError as exc:
        raise NotApplicable("singular mixed model") from exc
    if not fit.converged or not np.isfinite(covariance).all() or np.any(np.diag(covariance) < 0):
        raise NotApplicable("mixed model did not converge to a valid covariance")
    z = stats.norm.ppf((1+task.limit("confidence_level"))/2)
    variance = fit.cov_re[0, 0]
    params = dict(estimation="REML", random_intercept=unit, units=len(counts), observations_per_unit=counts.tolist(),
                  intercept_variance=variance, residual_variance=fit.scale, icc=variance/(variance+fit.scale),
                  covariate_means=dict(zip(covariates, center)), visit_levels=visits, series_levels=series,
                  coefficients=fit.fe_params, coefficient_radius=z*np.sqrt(np.diag(covariance)))

    def estimate(weights):
        var = weights @ covariance @ weights
        if var < 0:
            raise NotApplicable("negative variance for a mixed-model contrast")
        return weights @ fit.fe_params, z*np.sqrt(var)

    rows, changes = [], {}
    for i, name in enumerate(series):
        design = np.eye(len(visits), fixed.shape[1])
        if i:
            design[:, len(visits)+i-1] = 1
        sizes = np.bincount(v[g == i], minlength=len(visits))
        for level, weights, n in zip(visits, design, sizes):
            mean, radius = estimate(weights)
            rows.append((level, name, mean, mean-radius, mean+radius, n))
        change, radius = estimate(design[-1]-design[0])
        changes[name] = (change, radius, len(counts), params if i == 0 else {})
    return _trajectory(task, "mixed_trajectory", rows, changes, bool((counts < len(visits)).any()),
        "REML with independent normal unit intercepts and a common visit effect across groups. "
        "Pointwise Wald intervals use pooled covariate means and assume missingness at random.")
