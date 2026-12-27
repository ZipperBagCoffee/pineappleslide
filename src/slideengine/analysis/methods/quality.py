"""Process quality methods: Xbar-R control chart with run rules (MTH-098) and process
capability against specification limits (MTH-099, with per-segment and percentile
variants), measurement system analysis and factorial designs (MTH-100/101).
Formulas and rules from the NIST/SEMATECH e-Handbook and the Minitab documentation.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable, attention, passed
from .timeseries import mean_shifts


# ---------------------------------------------------------------- shared: limits and rule signals

def _subgroup_table(task: MethodTask) -> tuple[pd.DataFrame, int]:
    """Mean, range and size per subgroup in subgroup order, and the subgroup size the limits use."""
    data = task.data
    if data.subgroup is None:
        raise NotApplicable(f"method {task.ref.key} needs a column with the role `subgroup`")
    frame = task.complete(data.subgroup, task.measure.field)
    grouped = frame.sort_values([data.subgroup, task.measure.field]).groupby(data.subgroup)[task.measure.field]
    table = pd.DataFrame({"n": grouped.size(), "mean": grouped.mean(), "range": grouped.max() - grouped.min()})
    size = int(table["n"].mode().iloc[0])
    constants = task.limit("control_chart.constants")
    if size not in constants:
        raise NotApplicable(f"Xbar-R limits are tabulated for subgroup sizes {min(constants)} to {max(constants)}; got {size}")
    return table.reset_index().rename(columns={data.subgroup: "subgroup"}), size


def xbar_r_limits(table: pd.DataFrame, size: int, task: MethodTask) -> dict[str, float]:
    c = task.limit("control_chart.constants")[size]
    centre, r_bar = float(table["mean"].mean()), float(table["range"].mean())
    return {"xbar_cl": centre, "xbar_ucl": centre + c["A2"] * r_bar, "xbar_lcl": centre - c["A2"] * r_bar,
            "r_cl": r_bar, "r_ucl": c["D4"] * r_bar, "r_lcl": c["D3"] * r_bar, "sigma_within": r_bar / c["d2"]}


def _runs(flags: np.ndarray, length: int) -> list[tuple[int, int]]:
    """(start, end) index pairs of every run of True at least `length` long."""
    runs, start = [], None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= length:
                runs.append((start, i - 1))
            start = None
    return runs


def rule_signals(values: np.ndarray, centre: float, sigma: float, rules: list[dict[str, Any]], chart: str) -> dict[int, list[int]]:
    """Positions that break each enabled rule of a rule set (limits.yaml control_chart.rules)."""
    found: dict[int, list[int]] = {}
    for rule in rules:
        if not rule["enabled"] or chart not in rule["charts"]:
            continue
        hits: set[int] = set()
        if rule["kind"] == "beyond":
            hits = set(np.flatnonzero(np.abs(values - centre) > rule["sigma"] * sigma))
        elif rule["kind"] == "run":
            for side in (values > centre, values < centre):
                for start, end in _runs(side, rule["length"]):
                    hits |= set(range(start + rule["length"] - 1, end + 1))      # from the point that completes the run
        elif rule["kind"] == "trend":
            steps = np.sign(np.diff(values))
            for direction in (1, -1):
                for start, end in _runs(steps == direction, rule["length"] - 1):
                    hits |= set(range(start + rule["length"] - 1, end + 2))
        elif rule["kind"] == "k_of_m":
            for side in (1, -1):
                beyond = side * (values - centre) > rule["sigma"] * sigma
                for i in range(rule["m"] - 1, len(values)):
                    if beyond[i - rule["m"] + 1: i + 1].sum() >= rule["k"] and beyond[i]:
                        hits.add(i)
        else:
            raise SpecError(f"limits.yaml control_chart.rules: rule kind {rule['kind']!r} is not known")
        if hits:
            found[rule["id"]] = sorted(int(i) for i in hits)
    return found


def _chart_signals(table: pd.DataFrame, limits: dict[str, float], task: MethodTask) -> tuple[dict, dict, str]:
    multiple = task.limit("control_chart.sigma_multiple")
    rule_set = task.limit("control_chart.rule_set")
    rules = task.limit("control_chart.rules")[rule_set]
    xbar_sigma = (limits["xbar_ucl"] - limits["xbar_cl"]) / multiple
    r_sigma = (limits["r_ucl"] - limits["r_cl"]) / multiple
    xbar = rule_signals(table["mean"].values, limits["xbar_cl"], xbar_sigma, rules, "xbar")
    ranges = table["range"].values
    r_hits = rule_signals(ranges, limits["r_cl"], r_sigma, rules, "range")
    # a range cannot fall below a lower limit of 0, and the lower limit is not 3 sigma below the centre
    for rule in rules:
        if rule["enabled"] and "range" in rule["charts"] and rule["kind"] == "beyond":
            r_hits[rule["id"]] = np.flatnonzero((ranges > limits["r_ucl"]) | (ranges < limits["r_lcl"])).tolist()
    return xbar, {rid: hits for rid, hits in r_hits.items() if hits}, rule_set


# ---------------------------------------------------------------- MTH-098

def xbar_r_chart(task: MethodTask) -> MethodOutput:
    table, size = _subgroup_table(task)
    limits = xbar_r_limits(table, size, task)
    xbar, r_hits, rule_set = _chart_signals(table, limits, task)
    labels = table["subgroup"].tolist()
    field, unit, mdec = task.measure.field, task.measure.unit, task.measure.decimals + 1
    coverage = task.limit("control_chart.limit_coverage")

    def marks(hits: dict[int, list[int]]) -> list[str]:
        return [",".join(str(rid) for rid, positions in hits.items() if i in positions) for i in range(len(table))]

    chart = table.assign(xbar_cl=limits["xbar_cl"], xbar_ucl=limits["xbar_ucl"], xbar_lcl=limits["xbar_lcl"],
                         r_cl=limits["r_cl"], r_ucl=limits["r_ucl"], r_lcl=limits["r_lcl"],
                         xbar_signal=marks(xbar), r_signal=marks(r_hits))
    above = [labels[i] for i in range(len(table)) if table["mean"].iloc[i] > limits["xbar_ucl"]]
    below = [labels[i] for i in range(len(table)) if table["mean"].iloc[i] < limits["xbar_lcl"]]
    means = table["mean"].values
    longest = {name: max(_runs(side, 1), key=lambda r: r[1] - r[0], default=None)
               for name, side in (("above", means > limits["xbar_cl"]), ("below", means < limits["xbar_cl"]))}
    signal_rows = [{"chart": name, "subgroup": labels[i], "rule": rid}
                   for name, hits in (("xbar", xbar), ("range", r_hits)) for rid, positions in hits.items() for i in positions]
    out_of_control = sorted({row["subgroup"] for row in signal_rows})
    limit_rows = [
        {"chart": "xbar", "centre": limits["xbar_cl"], "ucl": limits["xbar_ucl"], "lcl": limits["xbar_lcl"]},
        {"chart": "range", "centre": limits["r_cl"], "ucl": limits["r_ucl"], "lcl": limits["r_lcl"]},
    ]
    n_values = int(table["n"].sum())
    facts = [
        FactDraft(key="xbar_centre", type="F01",
                  definition=f"Centre line of the Xbar chart of {field} (mean of the subgroup means), with 3-sigma control limits",
                  number=limits["xbar_cl"], unit=unit, decimals=mdec, n=n_values, aggregation="mean",
                  ci=(limits["xbar_lcl"], limits["xbar_ucl"]), ci_level=coverage, ci_kind="control_limit",
                  params={"subgroups": len(table), "subgroup_size": size, "sigma_within": limits["sigma_within"]}),
        FactDraft(key="range_centre", type="F01",
                  definition=f"Centre line of the range chart of {field} (mean subgroup range), with 3-sigma control limits",
                  number=limits["r_cl"], unit=unit, decimals=mdec, n=n_values, aggregation="mean",
                  params={"interval_low": limits["r_lcl"], "interval_high": limits["r_ucl"],
                          "interval_kind": "control_limit", "sigma_multiple": task.limit("control_chart.sigma_multiple"),
                          "subgroups": len(table), "subgroup_size": size}),
        FactDraft(key="signals", type="F11",
                  definition=f"Number of subgroups of {field} that break a control chart rule ({rule_set.capitalize()} rules in use)",
                  number=float(len(out_of_control)), decimals=0, n=len(table),
                  params={"subgroups": out_of_control, "above_upper_limit": above, "below_lower_limit": below,
                          "range_signals": sorted({labels[i] for hits in r_hits.values() for i in hits}),
                          "rule_set": rule_set}),
    ]
    facts += [
        FactDraft(key=f"longest_run_{name}", type="F11",
                  definition=f"Longest run of consecutive subgroup means of {field} {name} the centre line",
                  number=float(run[1] - run[0] + 1), decimals=0, n=len(table),
                  direction="higher" if name == "above" else "lower",
                  params={"first_subgroup": labels[run[0]], "last_subgroup": labels[run[1]]})
        for name, run in longest.items() if run is not None
    ]
    label = "Process in statistical control"
    if out_of_control:
        check = attention("process_stability", label,
                          f"{len(out_of_control)} of {len(table)} subgroups break a {rule_set.capitalize()} rule "
                          f"(first: {out_of_control[0]}); the process is not stable.")
    else:
        check = passed("process_stability", label, f"No rule broken in {len(table)} subgroups ({rule_set.capitalize()} rules).")
    min_groups, min_size = task.limit("control_chart.min_subgroups"), task.limit("control_chart.min_subgroup_size")
    notes = [] if (table["n"] == size).all() else [
        f"Subgroup sizes differ; the limits use the most common size ({size})."]
    return MethodOutput(
        facts=facts,
        tables={"control_chart": chart, "control_limits": pd.DataFrame(limit_rows),
                "signals": pd.DataFrame(signal_rows, columns=["chart", "subgroup", "rule"])},
        stats={"out_of_control_signals": float(len(out_of_control)), "n_subgroups": float(len(table)),
               "subgroup_size": float(size),
               "limit_basis_shortfall": float(len(table) < min_groups or size < min_size)},
        trust_checks=[check], limitations=notes)


# ---------------------------------------------------------------- MTH-099

def _process_frame(task):
    data = task.data
    frame = task.complete(task.measure.field, data.subgroup)
    if not data.subgroup and data.time:
        frame = frame.sort_values(data.time.column, kind="stable")
    return frame


def _segments(task, frame):
    """Individual rows or ordered rational subgroups between detected shifts."""
    group, field = task.data.subgroup, task.measure.field
    means = frame.groupby(group)[field].mean() if group else frame[field].reset_index(drop=True)
    breaks = mean_shifts(means.to_numpy(float), task)
    bounds = [0, *breaks, len(means)]
    for start, end in zip(bounds, bounds[1:]):
        keys = means.index[start:end]
        if group:
            yield keys[0], keys[-1], frame.loc[frame[group].isin(keys)]
        else:
            yield start+1, end, frame.iloc[start:end]


def _sigmas(task, frame):
    """Return within and overall estimates, signal count and effective range df."""
    group, field = task.data.subgroup, task.measure.field
    values = frame[field].astype(float)
    if group:
        table, size = _subgroup_table(task)
        limits = xbar_r_limits(table, size, task)
        df = task.limit("capability.range_df_factor") * (len(frame)-len(table))
    else:
        factors = task.limit("control_chart.constants")[2]
        moving = values.diff().abs()
        rbar = moving.mean()
        sigma = rbar / factors["d2"]
        width = task.limit("control_chart.sigma_multiple") * sigma
        limits = dict(xbar_cl=values.mean(), xbar_ucl=values.mean()+width, xbar_lcl=values.mean()-width,
                      r_cl=rbar, r_ucl=rbar*factors["D4"], r_lcl=rbar*factors["D3"], sigma_within=sigma)
        table = pd.DataFrame({"mean": values, "range": moving})
        df = task.limit("capability.mr_df_factor") * (len(frame)-1)
    if not limits["sigma_within"] > 0 or len(frame)<3:
        raise NotApplicable("capability requires positive within spread and at least three observations")
    xbar, ranges, _ = _chart_signals(table, limits, task)
    signals = len({i for hits in list(xbar.values()) + list(ranges.values()) for i in hits})
    return limits["sigma_within"], float(values.std(ddof=1)), signals, df


def _indices(mean: float, sigma: float, lower: float | None, upper: float | None) -> tuple[float, float]:
    """(Cp-type index, Cpk-type index) for one sigma; a one-sided spec has no Cp."""
    sides = [(upper - mean) / (3 * sigma)] if upper is not None else []
    sides += [(mean - lower) / (3 * sigma)] if lower is not None else []
    both = (upper - lower) / (6 * sigma) if lower is not None and upper is not None else np.nan
    return float(both), float(min(sides))


def _index_fact(task: MethodTask, key: str, name: str, value: float, n: int, scope: str, basis: str,
                df: float | None, extra: dict[str, Any] | None = None) -> FactDraft:
    level, guideline = task.limit("confidence_level"), task.limit("capability.guideline")
    interval = None
    if df and n >= task.limit("capability.ci_n_min"):
        if name in ("Cp", "Pp"):
            q = stats.chi2.ppf([(1-level)/2, (1+level)/2], df)
            interval = tuple(value * np.sqrt(q/df))
        else:
            half = stats.norm.ppf((1+level)/2) * np.sqrt(1/(9*n) + value**2/(2*df))
            interval = (value-half, value+half)
    return FactDraft(
        key=key, type="F03",
        definition=f"{name} of {task.measure.field} against the specification limits, {scope} ({basis})",
        number=value, decimals=task.limit("display.decimals")["index"], n=n,
        ci=interval, ci_level=level if interval else None, ci_kind="confidence" if interval else None,
        direction="higher" if value >= guideline else "lower",
        params={"effective_df": df, "guideline": guideline, "meets_guideline": bool(value >= guideline), **(extra or {})})


def capability(task: MethodTask) -> MethodOutput:
    measure, field = task.measure, task.measure.field
    lower, upper = measure.targets.get("lower_spec"), measure.targets.get("upper_spec")
    frame = _process_frame(task)
    values = frame[field].astype(float)
    n, mean = len(values), float(values.mean())
    within, overall, signals, df = _sigmas(task, frame)
    residuals = np.concatenate([part[field].to_numpy(float) - part[field].mean()
                                for _, _, part in _segments(task, frame)]) if signals else values.to_numpy()
    small = n <= task.limit("capability.shapiro_n_max")
    test = "Shapiro-Wilk" if small else "D'Agostino-Pearson"
    test += " on segment residuals" if signals else " on measurements"
    normality_p = float((stats.shapiro if small else stats.normaltest)(residuals).pvalue)
    if not np.isfinite(normality_p) or np.ptp(residuals) == 0:
        normality_p = None
    normal = normality_p is not None and normality_p >= task.limit("capability.normality_alpha")
    valid = not signals and normal
    overall_df = n-1 if valid else None
    within_df = df if valid else None
    cp, cpk = _indices(mean, within, lower, upper)
    pp, ppk = _indices(mean, overall, lower, upper)
    spec = {"lower_spec": lower, "upper_spec": upper}
    facts = [
        _index_fact(task, "cpk", "Cpk", cpk, n, "all data", "within-process spread", within_df, spec),
        _index_fact(task, "ppk", "Ppk", ppk, n, "all data", "overall spread", overall_df, spec),
    ]
    # FactDraft.headline is the reference for a cross-check, independent of
    # the story answer. Keep the numeric comparison with empirical tails.
    if normal or n >= task.limit("capability.percentile_n_min"):
        facts[1].headline, facts[1].null_value, facts[1].scale = True, task.limit("capability.guideline"), "capability_index"
    if not np.isnan(cp):
        facts += [_index_fact(task, "cp", "Cp", cp, n, "all data", "within-process spread, centring ignored", within_df, spec),
                  _index_fact(task, "pp", "Pp", pp, n, "all data", "overall spread, centring ignored", overall_df, spec)]
    if not valid:
        for fact in facts:
            within_index = fact.key in ("cp", "cpk")
            if within_index or not normal:
                fact.direction = None
                fact.params["meets_guideline"] = None
                fact.definition += (" (descriptive only, capability assumptions unmet)" if within_index
                                    else " (descriptive only, non-normal)")
        if normal:
            facts[0], facts[1] = facts[1], facts[0]
    outside = int((values < lower).sum()) if lower is not None else 0
    if upper is not None:
        outside += int((values > upper).sum())
    expected = (stats.norm.cdf(lower, mean, overall) if lower is not None else 0.0) + \
               (stats.norm.sf(upper, mean, overall) if upper is not None else 0.0)
    facts.append(FactDraft(
        key="outside_spec", type="F01", definition=f"Number of {field} measurements outside the specification limits",
        number=float(outside), decimals=0, n=n, aggregation="count",
        params={"expected_ppm_overall": float(1e6 * expected) if valid else None, **spec}))
    if not normal:
        facts.insert(0, facts.pop())  # Lead with the observed count, including in fallback answers.
    index_rows = [{"index": name, "value": value, "basis": basis} for name, value, basis in (
        ("Cp", cp, "within"), ("Cpk", cpk, "within"), ("Pp", pp, "overall"), ("Ppk", ppk, "overall"))]
    reference_rows = [{"name": name, "value": value} for name, value in (
        ("lower_spec", lower), ("target", measure.targets.get("target")), ("upper_spec", upper), ("mean", mean),
        ("sigma_within", within), ("sigma_overall", overall)) if value is not None]
    grid = np.linspace(min(values.min(), lower if lower is not None else values.min()) - 3 * overall,
                       max(values.max(), upper if upper is not None else values.max()) + 3 * overall, 201)
    curve = pd.DataFrame({"x": grid, "density_within": stats.norm.pdf(grid, mean, within),
                          "density_overall": stats.norm.pdf(grid, mean, overall)})
    measurements = frame[[field]].rename(columns={field: "value"}).reset_index(drop=True)
    n_min = task.limit("capability.n_min")
    label = "Enough measurements for capability"
    check = (passed("capability_sample", label, f"{n} measurements (at least {n_min} are asked for).") if n >= n_min
             else attention("capability_sample", label, f"Only {n} measurements; at least {n_min} are asked for."))
    assumptions = [f"No capability guideline was given; {task.limit('capability.guideline')} is used."]
    if not task.data.subgroup:
        order = task.data.time.column if task.data.time else "input row"
        assumptions.append(f"Individuals and moving ranges use {order} order.")
    return MethodOutput(
        facts=facts,
        tables={"capability": pd.DataFrame(index_rows), "capability_reference": pd.DataFrame(reference_rows),
                "measurements": measurements, "normal_curve": curve},
        stats={"normality_test": test, "tail_min": task.limit("capability.percentile_n_min"),
               "out_of_control_signals": signals, "normality_p": normality_p, "n": float(n)},
        trust_checks=[check], assumptions=assumptions)


def capability_by_segment(task: MethodTask) -> MethodOutput:
    """Capability inside each stable stretch of the process: the stretches between detected shifts of the subgroup means."""
    measure, field = task.measure, task.measure.field
    lower, upper = measure.targets.get("lower_spec"), measure.targets.get("upper_spec")
    from dataclasses import replace
    frame = _process_frame(task)
    segments = list(_segments(task, frame))
    if len(segments) < 2:
        raise NotApplicable("signals without a detectable level break")
    facts, rows = [], []
    for first, last, part in segments:
        local = replace(task, data=replace(task.data, frame=part), exclusions={})
        try:
            within, _, signals, df = _sigmas(local, part)
        except NotApplicable:
            task.exclusions[f"unestimable segment {first}-{last}"] = len(part)
            continue
        values = part[field]
        mean = float(values.mean())
        _, cpk = _indices(mean, within, lower, upper)
        normal = stats.shapiro if len(values) <= task.limit("capability.shapiro_n_max") else stats.normaltest
        valid = not signals and normal(values).pvalue >= task.limit("capability.normality_alpha")
        scope = ("subgroups" if task.data.subgroup else "individuals") + f" {first} to {last}"
        facts.append(_index_fact(task, f"cpk.{first}_{last}", "Cpk", cpk, len(values), scope, "within-process spread",
                                 df if valid else None, {"first_subgroup": first, "last_subgroup": last, "mean": mean,
                                  "signals": signals, **({} if valid else {"meets_guideline": None})}))
        rows.append({"segment": scope, "first_subgroup": first, "last_subgroup": last, "n": len(values),
                     "mean": mean, "sigma_within": within, "cpk": cpk})
    if not facts:
        raise NotApplicable("no segment with estimable within spread")
    return MethodOutput(facts=facts, tables={"capability_by_segment": pd.DataFrame(rows)})


def capability_percentile(task: MethodTask) -> MethodOutput:
    """Capability from percentiles of the data instead of a normal curve (for non-normal measurements)."""
    measure, field = task.measure, task.measure.field
    lower, upper = measure.targets.get("lower_spec"), measure.targets.get("upper_spec")
    values = _process_frame(task)[field].astype(float)
    if len(values) < task.limit("capability.percentile_n_min"):
        raise NotApplicable("too few observations for empirical tail quantiles")
    low_pct, high_pct = task.limit("capability.percentiles")
    p_low, median, p_high = np.percentile(values, [low_pct, 50, high_pct])
    if (upper is not None and p_high == median) or (lower is not None and p_low == median):
        raise NotApplicable("zero empirical tail spread")
    sides = [(upper - median) / (p_high - median)] if upper is not None else []
    sides += [(median - lower) / (median - p_low)] if lower is not None else []
    fact = _index_fact(task, "ppk_percentile", "Ppk", float(min(sides)), len(values), "all data",
                       f"{low_pct}th and {high_pct}th percentiles instead of a normal curve", None,
                       {"lower_percentile": float(p_low), "median": float(median), "upper_percentile": float(p_high)})
    fact.headline, fact.null_value, fact.scale = True, task.limit("capability.guideline"), "capability_index"
    table = pd.DataFrame([{"index": "Ppk (percentile)", "value": fact.number, "lower_percentile": p_low,
                           "median": median, "upper_percentile": p_high}])
    return MethodOutput(facts=[fact], tables={"capability_percentile": table})


# ---------------------------------------------------------------- MTH-100

def _crossed_variances(frame, part, appraiser, outcome):
    """Balanced two-way random-effects ANOVA. Truncate negative component estimates at zero."""
    grouped = frame.groupby([part, appraiser], observed=True)[outcome]
    counts = grouped.size()
    parts, appraisers = frame[part].nunique(), frame[appraiser].nunique()
    repeats = int(counts.min())
    if min(parts, appraisers, repeats) < 2 or len(counts) != parts * appraisers or counts.max() != repeats:
        raise NotApplicable("Gage R&R needs balanced crossed parts and appraisers with repeated readings")
    cells = grouped.mean().unstack().to_numpy(float)
    part_means, operator_means = cells.mean(axis=1), cells.mean(axis=0)
    residual = cells - part_means[:, None] - operator_means + cells.mean()
    interaction_ms = repeats * np.sum(residual ** 2) / ((parts - 1) * (appraisers - 1))
    repeatability = grouped.var().mean()
    interaction = max(0., (interaction_ms - repeatability) / repeats)
    operator = max(0., operator_means.var(ddof=1) - interaction_ms / (parts * repeats))
    between = max(0., part_means.var(ddof=1) - interaction_ms / (appraisers * repeats))
    return dict(part_count=parts, appraisers=appraisers, repeats=repeats, repeatability=repeatability,
                reproducibility=operator + interaction, appraiser_variance=operator,
                interaction_variance=interaction, part_variance=between)


def gage(task: MethodTask) -> MethodOutput:
    """Separate instrument variation from part variation and regress individual biases on standards."""
    from statsmodels.regression.linear_model import OLS

    roles = task.data.domain_columns
    part, appraiser, reference, field = (roles[r][0] for r in ("part", "appraiser", "reference", "outcome"))
    columns = [part, appraiser, reference, field]
    frame = task.complete(*columns).sort_values(columns)
    if (frame.groupby(part, observed=True)[reference].nunique() > 1).any():
        raise SpecError("gage requires one reference value per part")
    x = frame[reference].to_numpy(float)
    standards = np.unique(x)
    if len(standards) < 2:
        raise NotApplicable("linearity requires distinct reference values")
    components = _crossed_variances(frame, part, appraiser, field)
    system = components["repeatability"] + components["reproducibility"]
    between = components["part_variance"]
    if system + between <= 0:
        raise NotApplicable("Gage R&R needs positive total variation")
    grr = 100 * np.sqrt(system / (system + between))
    ndc = max(1, int(np.sqrt(2 * between / system))) if system else None
    accept, reject = task.limit("quality.grr_accept"), task.limit("quality.grr_reject")
    ndc_min, multiplier = task.limit("quality.ndc_min"), task.limit("quality.study_multiplier")
    rating = "acceptable" if grr < accept else "conditional" if grr <= reject else "unacceptable"

    bias = frame[field].to_numpy(float) - x
    level = task.limit("confidence_level")
    # Center the standards to preserve precision when the gauge spans a narrow range.
    fit = OLS(bias, np.column_stack([np.ones(len(x)), x - x.mean()])).fit()
    predictions = fit.get_prediction(np.column_stack([np.ones(len(standards)), standards - x.mean()]))
    bounds = predictions.conf_int(alpha=1 - level)
    slope_interval = fit.conf_int(alpha=1 - level)[1]
    table = pd.DataFrame(dict(reference=standards, bias=pd.Series(bias).groupby(x).mean().to_numpy(),
                              fit=predictions.predicted_mean, lower=bounds[:, 0], upper=bounds[:, 1]))
    facts = [
        FactDraft(key="slope", type="F15", definition=f"Change in {field} bias per unit of reference",
                  number=fit.params[1], decimals=task.measure.decimals + 1, n=len(x),
                  params=dict(intercept=fit.params[0] - fit.params[1] * x.mean(), mean_bias=bias.mean(),
                              interval_low=slope_interval[0], interval_high=slope_interval[1],
                              interval_level=level, interval_kind="confidence", zero_bias=0.,
                              standards=table.to_dict("records"))),
        FactDraft(key="grr_pct", type="F03", definition=f"Measurement system share of study variation in {field}",
                  number=grr, unit="%", decimals=task.limit("display.decimals")["percent"], n=len(x),
                  params=dict(**components, grr_variance=system, ndc=ndc, study_multiplier=multiplier,
                              study_variation=multiplier * np.sqrt(system + between), rating=rating,
                              accept_below=accept, reject_above=reject, ndc_min=ndc_min)),
    ]
    return MethodOutput(facts=facts, tables={"gage_linearity": table},
                        stats={"gage_warning": bool(grr >= accept or (ndc is not None and ndc < ndc_min))})


# ---------------------------------------------------------------- MTH-101

def _lenth(task, effects):
    """Lenth's pseudo-standard error for a saturated orthogonal two-level design."""
    scale = task.limit("quality.lenth_scale")
    absolute = np.abs(effects)
    retain = absolute < task.limit("quality.lenth_trim") * scale * np.median(absolute)
    if not retain.any():
        raise NotApplicable("no estimable Lenth error scale")
    pse = scale * np.median(absolute[retain])
    if pse <= 0:
        raise NotApplicable("zero Lenth error scale")
    return np.full(len(effects), pse), len(effects) / task.limit("quality.lenth_df_divisor")


def doe(task: MethodTask) -> MethodOutput:
    """OLS in centered, half-range units. The reported low-to-high contrast is twice the coefficient."""
    from statsmodels.regression.linear_model import OLS

    factors, field = task.data.domain_columns["factor"], task.measure.field
    frame = task.complete(*factors, field).sort_values([*factors, field])
    n, k = len(frame), len(factors)
    if n < 1 + k + k * (k - 1) // 2:
        raise NotApplicable("too few runs to separate main terms and pairwise interactions")
    raw = frame[factors].to_numpy(float)
    span = np.ptp(raw, axis=0)
    if (span == 0).any():
        raise NotApplicable("each factor must vary")
    coded = 2 * (raw - raw.min(axis=0)) / span - 1
    pairs = list(combinations(range(k), 2))
    terms = [*factors, *(f"{factors[i]} x {factors[j]}" for i, j in pairs)]
    if len(set(terms)) != len(terms):
        raise SpecError("factor labels must be distinguishable from interaction labels")
    design = np.column_stack([np.ones(n), coded, *(coded[:, i] * coded[:, j] for i, j in pairs)])
    y = frame[field].to_numpy(float)
    if np.linalg.matrix_rank(design) != len(terms) + 1:
        raise NotApplicable("aliased main terms or interactions")
    saturated = n == design.shape[1]
    if saturated:
        if not np.array_equal(design.T @ design, n * np.eye(n)):
            raise NotApplicable("Lenth screening needs an orthogonal two-level design")
        # Orthogonal least squares avoids inventing a tiny PSE from pseudoinverse roundoff.
        effects = 2 * (design[:, 1:].T @ (y - y.mean())) / n
        se, df = _lenth(task, effects)
    else:
        if np.linalg.matrix_rank(np.column_stack([design, y])) == design.shape[1]:
            raise NotApplicable("standardized contrasts require residual variation")
        fit = OLS(y, design).fit()
        effects = 2 * fit.params[1:]
        se, df = 2 * fit.bse[1:], fit.df_resid
    alpha = task.limit("quality.doe_alpha")
    limit = stats.t.ppf(1 - alpha / 2, df)
    standardized = effects / se
    table = pd.DataFrame(dict(term=terms, absolute_effect=np.abs(standardized), significance_limit=limit,
                              effect=effects, standardized=standardized, lower=effects - limit * se,
                              upper=effects + limit * se, alpha=alpha))
    table = table.sort_values("absolute_effect", ascending=False, kind="stable", ignore_index=True)
    coding = dict(zip(factors, zip(raw.min(axis=0), raw.max(axis=0))))
    facts = [
        FactDraft(key="effect" if i == 0 else f"effect_{i}", type="F02",
                  definition=f"Signed contrast for {row.term} in {field} on the coded factor scale",
                  number=row.effect, unit=task.measure.unit, decimals=task.measure.decimals, n=n,
                  focus=[("term", row.term)], ci=(row.lower, row.upper), ci_level=1 - alpha, ci_kind="confidence",
                  params=dict(term=row.term, standardized=row.standardized, absolute_effect=row.absolute_effect,
                              alpha=alpha, significance_limit=limit, significant=row.absolute_effect > limit,
                              df=df, error_basis="Lenth PSE" if saturated else "residual", coding=coding))
        for i, row in enumerate(table.itertuples(index=False))
    ]
    return MethodOutput(facts=facts, tables={"doe_effects": table}, stats={"uses_pse": saturated})


# ---------------------------------------------------------------- MTH-222

def _acceptance_curve(plan, points):
    n, c, aql, ltpd = (plan[k] for k in ("n", "c", "aql", "ltpd"))
    if c >= n or aql >= ltpd:
        raise SpecError("Acceptance sampling needs c < n and AQL < LTPD")
    # Include both design points even when neither lies on the regular grid.
    p = np.unique(np.r_[np.linspace(0, 1, points), aql, ltpd])
    curve = pd.DataFrame(dict(x=p, y=stats.binom.cdf(c, n, p), AQL=p == aql, LTPD=p == ltpd))
    # Evaluate the upper tail directly to retain very small rejection probabilities.
    alpha = stats.binom.sf(c, n, aql)
    beta = curve.loc[curve.LTPD, "y"].iat[0]
    risk = FactDraft("oc_curve", "F01", "Probability of accepting a lot at LTPD", beta, decimals=4, n=n,
                     params=dict(sample_size=n, accepted_count=c, aql=aql, ltpd=ltpd, alpha=alpha, beta=beta))
    return risk, curve


def _operating_grid(data, plan):
    if (data[["predictor", "reference"]] <= 0).any().any():
        raise SpecError("Voltage and frequency must be positive")
    if not data.score.isin([0, 1]).all():
        raise SpecError("Operating tests need binary pass indicators")
    # Repeated trials at a setting must all pass for the setting to qualify.
    cells = data.groupby(["predictor", "reference"], observed=True).score.min().reset_index()
    if cells.predictor.nunique() < 2 or cells.reference.nunique() < 2:
        raise SpecError("A Shmoo plot requires variation in both voltage and frequency")
    selected = (cells.predictor == plan["voltage"]) & (cells.reference == plan["frequency"])
    if not selected.any():
        raise SpecError("The specified operating point was not tested")
    table = pd.DataFrame(dict(column=cells.predictor, row=cells.reference,
                              value=np.where(cells.score == 1, "Pass", "Fail"), specified_operating_point=selected))
    margin = FactDraft("shmoo", "F01", "Share of tested settings passing every trial",
                       cells.score.mean(), decimals=3, n=len(cells), params=dict(voltage=plan["voltage"],
                       frequency=plan["frequency"], operating_pass=int(cells.loc[selected, "score"].iat[0])))
    return margin, table


def quality_acceptance(task: MethodTask) -> MethodOutput:
    """One lot at a process step, paired same-product lab readings and an operating test."""
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    data = task.data.frame[list(columns)].rename(columns=columns)
    plan = task.data.inputs.domain_params
    risk, curve = _acceptance_curve(plan, task.limit("engineering.oc_points"))
    margin, grid = _operating_grid(data, plan)
    if not data.event.isin([0, 1]).all():
        raise SpecError("Lot defects need binary indicators")
    rates = data.groupby(["group", "series"], observed=True).event.agg(["mean", "size"]).reset_index()
    common = rates.rename(columns={"group": "column", "series": "row", "mean": "value", "size": "annotation"})
    worst = common.loc[common.value.idxmax()]
    defect = FactDraft("commonality", "F01", "Highest bad-lot rate across step and tool pairs",
                       worst.value, decimals=3, n=int(worst.annotation), params=dict(step=worst.column, tool=worst.row))

    labs = data.groupby("unit_id", observed=True)[["outcome", "paired_measurement"]].mean().reset_index()
    if len(labs) < 2:
        raise SpecError("Youden comparison needs at least two laboratories")
    pairs = labs.rename(columns={"unit_id": "label", "outcome": "x", "paired_measurement": "y"})
    # Orthogonal projections parallel and perpendicular to the equality line.
    along = (pairs.x + pairs.y) / np.sqrt(2)
    across = (pairs.x - pairs.y) / np.sqrt(2)
    spread = FactDraft("youden", "F01", "Lab spread along the equality line", along.std(ddof=1),
                       unit=task.measure.unit, decimals=3, n=len(labs),
                       params=dict(random_sd=across.std(ddof=1), median_x=pairs.x.median(), median_y=pairs.y.median()))
    return MethodOutput([risk, spread, defect, margin],
                        dict(oc_curve=curve, youden=pairs, commonality=common, shmoo=grid),
                        stats=dict(alpha=risk.params["alpha"], beta=risk.number,
                                   operating_pass=margin.params["operating_pass"]))
