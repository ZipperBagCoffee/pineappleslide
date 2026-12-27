"""Descriptive methods: summary (MTH-001), contribution to a gap against a reference
(MTH-043) and concentration (MTH-051). Research doc 18, sections 3.1 and 3.3: a
decomposition is accounting, so it reports that its parts add up instead of an interval.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ...units import uncertainty_decimals
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable, attention, passed, sign_word

NO_ACCEPTABLE_DIFFERENCE = "No acceptable difference was specified. Interchangeability is undetermined."
# Limitations that leave the decision itself open, whatever the numbers say. A report shows them before other limits.
LEAVES_DECISION_OPEN = frozenset({NO_ACCEPTABLE_DIFFERENCE})

_AGGREGATE = {
    "sum": ("Total", lambda v: v.sum()), "mean": ("Mean", lambda v: v.mean()), "median": ("Median", lambda v: v.median()),
    "count": ("Number of rows with", lambda v: float(len(v))), "count_distinct": ("Number of distinct values of", lambda v: float(v.nunique())),
    "min": ("Lowest", lambda v: v.min()), "max": ("Highest", lambda v: v.max()),
    "rate": ("Share of rows with a 1 in", lambda v: 100 * v.mean()), "none": ("Mean", lambda v: v.mean()),
}


# ---------------------------------------------------------------- MTH-001

def _repeated_summary(task: MethodTask) -> MethodOutput:
    """The measure within each group, for groups that hold the same units. A value over all rows would count every unit
    once per group and state a sample that does not exist."""
    group, measure, field = task.data.group, task.measure, task.measure.field
    aggregation = measure.measure.aggregation
    if len(group.levels) == 2 and measure.outcome_type in ("binary", "continuous") and aggregation in ("rate", "mean", "none"):
        raise NotApplicable("the groups hold the same units, so a value over all rows counts each unit twice; "
                            "the comparison gives the value of each group")
    words, function = _AGGREGATE[aggregation]
    is_rate, is_count = aggregation == "rate", aggregation in ("count", "count_distinct")
    frame = task.data.frame if measure.outcome_type == "count" else task.complete(field)
    rows, facts = [], []
    for level in group.levels:
        values = frame.loc[frame[group.column].astype(str) == level, field].dropna()
        if values.empty:
            continue
        if not is_count:
            values = values.astype("float64")
        row = {"value": float(function(values)), "category": level, "n": len(values)}
        if is_rate:
            row["events"] = int(values.sum())
        rows.append(row)
        facts.append(FactDraft(
            key=f"value.{level}", type="F01", definition=f"{words} {field} in {group.column} = {level}", number=row["value"],
            unit="%" if is_rate else "" if is_count else measure.unit,
            decimals=task.limit("display.decimals")["percent"] if is_rate else 0 if is_count else measure.decimals + 1,
            n=len(values), aggregation=aggregation, breakdown=group.column, focus=[(group.column, level)],
            params={"unpaired_repeat": True, "n_total": len(values)} | ({"events": row["events"]} if is_rate else {})))
    if not rows:
        raise NotApplicable("no group has an observed value")
    return MethodOutput(facts=facts, tables={"categories": pd.DataFrame(rows)}, limitations=[task.data.unpaired_repeat])


# Comparison bases that set the groups of a column against each other. "none" and "rest" read every part against all rows.
_BETWEEN_GROUPS = ("peer", "control")


def _group_and_parts(task: MethodTask) -> tuple[str, str] | None:
    """(column of the compared groups, column of their parts) when the question asks how each group splits into parts.

    Each group is then a whole of its own. Shares of all rows would mix how large a group is with how it splits."""
    spec, group = task.data.spec, task.data.group
    names = {b.field for b in spec.breakdowns}
    if (group is None or group.column not in names or len(names) != 2 or spec.intent != "PART_WHOLE"
            or spec.comparison.basis not in _BETWEEN_GROUPS or spec.time or not task.measure.additive):
        return None
    return group.column, next(name for name in names if name != group.column)


def _split_within_groups(task: MethodTask, column: str, part: str) -> MethodOutput:
    """The amount of every part in every group, with its share of that group."""
    data, measure, field = task.data, task.measure, task.measure.field
    aggregation = measure.measure.aggregation
    is_count = measure.outcome_type == "count"
    words, unit, decimals = _AGGREGATE[aggregation][0], "" if is_count else measure.unit, 0 if is_count else measure.decimals
    frame = task.complete(column, field)
    groups, parts = frame[column].astype(str), frame[part].astype("string").fillna("(missing)")
    amounts = measure.aggregate(frame.groupby([groups, parts])[field]).astype(float).unstack(fill_value=0.0)
    amounts = amounts.reindex([level for level in data.group.levels if level in amounts.index])
    totals, sizes = amounts.sum(axis=1), groups.value_counts()
    if (amounts < 0).any().any() or (totals <= 0).any():
        raise NotApplicable(f"shares of {field} within {column} need non-negative parts and a positive total in every group")
    amounts = amounts[amounts.sum().sort_values(ascending=False, kind="stable").index]
    repeated = {"unpaired_repeat": True} if data.unpaired_repeat else {}
    facts = []
    for level, total in totals.items():
        facts.append(FactDraft(
            key=f"group.{level}", type="F01", definition=f"{words} {field} in {column} = {level}", number=float(total),
            unit=unit, decimals=decimals, n=int(sizes[level]), aggregation=aggregation, breakdown=column,
            focus=[(column, level)], params={"n_total": int(sizes.sum()), **repeated}))
    shares = 100 * amounts.div(totals, axis=0)
    for (level, name), share in shares.stack().sort_values(ascending=False, kind="stable").items():
        if not share:
            continue                                # an empty part stays in the table and is no result to state
        counted = {"count": int(amounts.loc[level, name])} if is_count else {}
        facts.append(FactDraft(
            key=f"share.{level}.{name}", type="F04",
            definition=f"Share of {words.lower()} {field} in {column} = {level} that comes from {part} = {name}",
            number=float(share), unit="%", decimals=task.limit("display.decimals")["percent"], n=int(sizes[level]),
            aggregation=aggregation, breakdown=part, subspace=[(column, level)], focus=[(part, name)],
            params={"rank": int(shares.loc[level].rank(ascending=False, method="min")[name]), "of": shares.shape[1],
                    "whole": float(total), "n_total": int(sizes[level]), **counted, **repeated}))
    table = pd.DataFrame([{"value": amounts.loc[level, name], "group": level, "part": name, "n": int(sizes[level])}
                          for level in amounts.index for name in amounts.columns])
    return MethodOutput(facts=facts, tables={"group_parts": table},
                        limitations=[data.unpaired_repeat] if data.unpaired_repeat else [])


def summary(task: MethodTask) -> MethodOutput:
    within = _group_and_parts(task)
    if within and task.data.requested_series(task.measure):
        return _split_within_groups(task, *within)
    if task.data.unpaired_repeat:
        return _repeated_summary(task)
    measure, field = task.measure, task.measure.field
    column = task.data.frame[field]
    values = column.dropna() if measure.outcome_type == "count" else task.complete(field)[field].astype("float64")
    aggregation = measure.measure.aggregation
    words, function = _AGGREGATE[aggregation]
    is_rate, is_count = aggregation == "rate", aggregation in ("count", "count_distinct")
    extra = 0 if aggregation in ("sum", "min", "max") or is_count else 1
    fact = FactDraft(
        key="value", type="F01", definition=f"{words} {field} over all rows analysed",
        number=float(function(values)), unit="%" if is_rate else "" if is_count else measure.unit,
        decimals=task.limit("display.decimals")["percent"] if is_rate else 0 if is_count else measure.decimals + extra,
        n=len(values), aggregation=aggregation, params={"missing": int(column.isna().sum())})
    if is_rate:
        fact.params["events"] = int(values.sum())
        fact.definition = f"{words} {field}: {_counted_share(task, fact)}"
    if measure.outcome_type == "continuous" and aggregation in ("mean", "median", "none") and len(values) > 1:
        fact.decimals = uncertainty_decimals(float(values.std(ddof=1)) / np.sqrt(len(values)), fact.decimals)
    if task.data.requested_series(measure) and not task.data.inputs.table_roles:
        return _observed_summary(task, fact, words)
    facts = [fact]
    if aggregation in ("mean", "none") and measure.outcome_type == "continuous":
        facts.append(FactDraft(
            key="sd", type="F13", definition=f"Standard deviation of {field} over all rows analysed",
            number=float(values.std(ddof=1)), unit=measure.unit, decimals=measure.decimals + 1, n=len(values),
            params={"median": float(values.median()), "min": float(values.min()), "max": float(values.max())}))
    facts += _group_values(task, fact)
    tables = {}
    if task.data.row_values(measure) and values.nunique() > 1:
        for key, side, share in (("lower_quartile", "Lower", 0.25), ("upper_quartile", "Upper", 0.75)):
            facts.append(FactDraft(
                key=key, type="F13", definition=f"{side} quartile of {field} over all rows analysed",
                number=float(values.quantile(share)), unit=measure.unit, decimals=fact.decimals, n=len(values)))
        tables["distribution"] = pd.DataFrame({"value": values.to_numpy()})
    if is_count:
        values = pd.Series(dtype=float)
    table = pd.DataFrame([{"measure": field, "aggregation": aggregation, "value": fact.number, "n": fact.n,
                           "missing": int(column.isna().sum()), "mean": values.mean(), "median": values.median(),
                           "sd": values.std(ddof=1), "min": values.min(), "max": values.max()}])
    return MethodOutput(facts=facts, tables={"summary": table, **tables})


def _group_values(task: MethodTask, overall: FactDraft) -> list[FactDraft]:
    """The median, lowest or highest value of every group, where the question asks for one by a column. The one over all rows
    does not say how the groups differ, and a comparison of the groups is about their means. A column the engine chose by
    itself ("default") was not asked for."""
    measure, field, time = task.measure, task.measure.field, task.data.time
    if not measure.order_statistic or measure.outcome_type != "continuous":
        return []
    facts = []
    for asked in task.data.spec.breakdowns:
        column = asked.field
        if asked.match_type == "default" or column == field or (time and column == time.column):
            continue
        frame = task.data.frame[[column, field]].dropna()       # not `complete`: the overall value keeps rows without a group
        groups = frame[field].astype("float64").groupby(frame[column].astype(str))
        sizes = groups.size()
        for level, value in measure.aggregate(groups).sort_values(ascending=False, kind="stable").items():
            facts.append(FactDraft(
                key=f"{overall.aggregation}.{column}.{level}", type="F01",
                definition=f"{_AGGREGATE[overall.aggregation][0]} {field} in {column} = {level}",
                number=float(value), unit=measure.unit, decimals=overall.decimals, n=int(sizes[level]), aggregation=overall.aggregation,
                breakdown=column, focus=[(column, level)], params={"n_total": int(sizes.sum()), "statistic": overall.aggregation}))
    return facts


def _counted_share(task: MethodTask, fact: FactDraft) -> str:
    """What the share counts, in cases and in all, and what one of them is when the person said so: a reader cannot
    tell from "all rows" which rows the table holds."""
    answered = " with a value" if fact.params["missing"] else ""
    meaning = (task.data.inputs.row_meaning or "").strip().rstrip(".")
    return f"{fact.params['events']} of {fact.n} rows{answered}" + (f", where one row is {meaning}" if meaning else "")


def _observed_summary(task: MethodTask, overall: FactDraft, words: str) -> MethodOutput:
    """Keep the whole-population count separate from counts within each slice."""
    data, measure = task.data, task.measure
    field, aggregation = measure.field, measure.measure.aggregation
    frame = data.frame
    column = frame[field]
    dimensions = [b.field for b in data.spec.breakdowns]
    time = data.time
    timed = time and (data.spec.time or time.column in dimensions or data.spec.intent == "TREND")
    keys = {}
    if timed:
        keys[time.column] = frame[time.column].dt.to_period(time.freq)
    for name in dimensions:
        if name not in keys:
            keys[name] = frame[name].astype("string").fillna("(missing)")
    facts = [overall]
    table = pd.DataFrame([{"value": overall.number, "category": field}])
    name = "categories"
    if keys:
        grouped = column.groupby(list(keys.values()), observed=True)
        values = measure.aggregate(grouped).dropna()
        if not timed:
            values = values.sort_values(ascending=False, kind="stable")
        rows = []
        sizes = grouped.count()
        for i, (key, value) in enumerate(values.items()):
            labels = key if isinstance(key, tuple) else (key,)
            scope = [(name, str(label)) for name, label in zip(keys, labels)]
            where = ", ".join(f"{k} = {v}" for k, v in scope)
            facts.append(FactDraft(key=f"slice.{i}", type="F01", definition=f"{words} {field} where {where}",
                                   number=float(value), unit=measure.unit, decimals=overall.decimals, n=int(sizes.loc[key]),
                                   params={"n_total": int(sizes.sum())}, aggregation=aggregation, breakdown=next(iter(keys)), focus=scope))
            row = {"value": value}
            if timed:
                row["period"] = labels[0].start_time
            categories = labels[1:] if timed else labels
            if categories:
                row["category"] = " / ".join(map(str, categories))
            rows.append(row)
        if not rows:
            raise NotApplicable("no observations at the requested grain")
        table = pd.DataFrame(rows)
        if timed:
            name = "periods"
            if "category" in table:
                name = "period_categories"
                table = table.sort_values(["category", "period"]).reset_index(drop=True)
    return MethodOutput(facts=facts, tables={name: table})


def agreement(task: MethodTask) -> MethodOutput:
    """Bland-Altman limits and two-way absolute single-measure ICC(A,1)."""
    m = task.measure
    second = m.pair.before if m.pair else task.data.paired_measurement
    pairs = task.complete(m.field, second)[[m.field, second]].to_numpy(float)
    n, k = pairs.shape
    if n < 2 or not np.isfinite(pairs).all():
        raise NotApplicable("agreement needs at least two finite pairs to estimate variability")
    means, diff = pairs.mean(axis=1), pairs[:, 0] - pairs[:, 1]
    bias, sd = diff.mean(), diff.std(ddof=1)
    z = 1.96  # doc 18 MTH-023, 95% limits of agreement
    lower, upper = bias-z*sd, bias+z*sd
    # Bland & Altman (1999), eq. 5.9. Uncertainty of each limit is separate
    # from the range of differences and from the bias fact (interval_kind none).
    level = task.limit("confidence_level")
    half = stats.t.ppf((1+level)/2, n-1)*sd*np.sqrt(1/n + z*z/(2*(n-1)))
    # Two-way ANOVA mean squares for subjects, instruments and residuals.
    columns = pairs.mean(axis=0)
    ms_rows = k*means.var(ddof=1)
    ms_cols = n*columns.var(ddof=1)
    ms_error = ((pairs-means[:, None]-columns+pairs.mean())**2).sum()/((k-1)*(n-1))
    denom = ms_rows + (k-1)*ms_error + k*(ms_cols-ms_error)/n
    icc = (ms_rows-ms_error)/denom if denom > 0 else None
    limit = m.targets.get("agreement_limit")
    # The signed mean lets differences in opposite directions cancel. What one unit can expect is the size of its
    # own difference: the median absolute one, and the limits that hold most of them.
    typical = float(np.median(np.abs(diff)))
    decimals = uncertainty_decimals(sd / np.sqrt(n), m.decimals + 1)
    pair = f"({m.field} minus {second})"
    shared = {"unit": m.unit, "n": n}
    table = pd.DataFrame(dict(pair_mean=means, difference=diff, bias=bias, lower_loa=lower, upper_loa=upper,
                              acceptable_low=-limit if limit else np.nan, acceptable_high=limit or np.nan))
    facts = [FactDraft(key="typical", type="F02", definition=f"Median absolute paired difference {pair}",
                       number=typical, decimals=decimals, params={
                           "paired_measurement": second, "bias": bias, "lower_loa": lower, "upper_loa": upper,
                           "agreement_limit": limit}, **shared)]
    facts += [FactDraft(key=key, type="F13", definition=f"{side} limit of agreement {pair}", number=number,
                        decimals=uncertainty_decimals(half, m.decimals + 1),
                        params={"paired_measurement": second, "covers_pct": 95.0}, **shared)
              for key, side, number in (("lower_loa", "Lower", lower), ("upper_loa", "Upper", upper))]
    facts.append(FactDraft(key="bias", type="F02", definition=f"Mean paired difference {pair}",
        number=bias, decimals=decimals, **shared,
        params={"paired_measurement": second, "sd": sd, "lower_loa": lower, "upper_loa": upper,
                "loa_ci_level": level, "lower_loa_ci": [lower-half, lower+half],
                "upper_loa_ci": [upper-half, upper+half], "agreement_limit": limit, "icc_a1": icc}))
    return MethodOutput(facts=facts, tables={"agreement": table},
        assumptions=["Readings use the same units. Paired differences are approximately normal with stable variance."],
        limitations=[] if limit else [NO_ACCEPTABLE_DIFFERENCE])


# ---------------------------------------------------------------- MTH-043

def contribution(task: MethodTask) -> MethodOutput:
    """Actual against a reference column (budget, plan): the total gap and each segment's part of it."""
    data, measure, field = task.data, task.measure, task.measure.field
    reference = data.reference
    if reference is None or field == reference or not data.category_dims:
        raise NotApplicable("a contribution split needs an outcome column distinct from `reference` and a category to split by")
    frame = task.complete(field, reference)
    total_ref, total_act = float(frame[reference].sum()), float(frame[field].sum())
    gap = total_act - total_ref
    unit, dec, pct = measure.unit, measure.decimals, task.limit("display.decimals")["percent"]
    facts = [
        FactDraft(key="reference_total", type="F01", definition=f"Total {reference} over all rows analysed",
                  number=total_ref, unit=unit, decimals=dec, n=len(frame), aggregation="sum"),
        FactDraft(key="gap", type="F03", definition=f"Total {field} minus total {reference}",
                  number=gap, unit=unit, decimals=dec, n=len(frame), aggregation="sum",
                  direction=sign_word(gap, "higher", "lower"),
                  params={"reference": reference, "favorable": measure.favorable(gap)},
                  headline=True, null_value=0.0, scale="absolute_gap"),
        FactDraft(key="gap_pct", type="F03", definition=f"Total {field} against total {reference}, in percent of {reference}",
                  number=100 * gap / total_ref if total_ref else np.nan, unit="%", decimals=pct, n=len(frame),
                  aggregation="sum", direction=sign_word(gap, "higher", "lower"),
                  params={"reference": reference, "favorable": measure.favorable(gap)}),
    ]
    tables, problems = [], []
    tolerance = task.limit("decomposition.sum_tolerance") * max(abs(total_ref), 1.0)
    for dimension in data.category_dims:
        keys = frame[dimension].astype("string").fillna("(missing)")
        parts = frame.groupby(keys.values)[[reference, field]].sum()
        parts = parts.rename(columns={reference: "reference", field: "actual"})
        parts["variance"] = parts["actual"] - parts["reference"]
        parts = parts.sort_values("variance", ascending=False)
        parts["variance_pct"] = 100 * parts["variance"] / parts["reference"].where(parts["reference"] != 0)
        parts["share_of_net_pct"] = 100 * parts["variance"] / gap if gap else np.nan
        parts["favorable"] = [measure.favorable(v) for v in parts["variance"]]
        if abs(parts["variance"].sum() - gap) > tolerance:
            problems.append(dimension)
        for rank, (segment, row) in enumerate(parts.iterrows(), start=1):
            shared = {"n": int((keys == segment).sum()), "aggregation": "sum", "breakdown": dimension,
                      "focus": [(dimension, segment)], "direction": sign_word(row["variance"], "higher", "lower")}
            facts.append(FactDraft(
                key=f"variance.{dimension}.{segment}", type="F17",
                definition=f"{field} minus {reference} where {dimension} = {segment}: this segment's part of the total gap",
                number=float(row["variance"]), unit=unit, decimals=dec,
                params={"rank": rank, "of": len(parts), "share_of_net_pct": float(row["share_of_net_pct"]),
                        "reference": float(row["reference"]), "actual": float(row["actual"]),
                        "favorable": row["favorable"]}, **shared))
            if pd.notna(row["variance_pct"]):
                facts.append(FactDraft(
                    key=f"variance_pct.{dimension}.{segment}", type="F03",
                    definition=f"{field} against {reference} where {dimension} = {segment}, in percent of {reference}",
                    number=float(row["variance_pct"]), unit="%", decimals=pct,
                    params={"favorable": row["favorable"]}, **shared))
        tables.append(parts.reset_index(names="segment").assign(dimension=dimension))
    by_segment = pd.concat(tables, ignore_index=True)[
        ["dimension", "segment", "reference", "actual", "variance", "variance_pct", "share_of_net_pct", "favorable"]]
    first = by_segment[by_segment["dimension"] == data.category_dims[0]]
    steps = [{"label": reference, "kind": "total", "value": total_ref, "start": 0.0, "end": total_ref}]
    running = total_ref
    for row in first.to_dict("records"):
        steps.append({"label": row["segment"], "kind": "change", "value": row["variance"], "start": running,
                      "end": running + row["variance"]})
        running += row["variance"]
    steps.append({"label": field, "kind": "total", "value": total_act, "start": 0.0, "end": total_act})
    label = "Parts add up to the total gap"
    check = (attention("decomposition_sum", label, f"The parts by {', '.join(problems)} do not add up to the total gap of {gap:,.0f}.")
             if problems else
             passed("decomposition_sum", label, f"The parts by {', '.join(data.category_dims)} add up to the total gap of {gap:,.0f} {unit}.".replace(" .", ".")))
    return MethodOutput(facts=facts, tables={"variance_by_segment": by_segment, "waterfall": pd.DataFrame(steps)},
                        trust_checks=[check], assumptions=data.category_note())


# ---------------------------------------------------------------- MTH-051

def _pareto_facts(task: MethodTask, dimension: str, values: pd.Series, what: str, with_values: bool,
                  rows: int, about: dict | None = None) -> tuple[list[FactDraft], pd.DataFrame]:
    """Shares, ranks and the smallest group of categories that holds each concentration share. `rows` = rows behind the total,
    `about` = what else every fact says of the amounts."""
    measure = task.measure
    pct = task.limit("display.decimals")["percent"]
    aggregation = measure.measure.aggregation if with_values else "sum"
    values = values.sort_values(ascending=False)
    total = float(values.sum())
    table = pd.DataFrame({"dimension": dimension, "category": values.index.astype(str), "value": values.values,
                          "share_pct": 100 * values.values / total})
    table["cumulative_share_pct"] = table["share_pct"].cumsum()
    table["rank"] = np.arange(1, len(table) + 1)
    counted = with_values and measure.outcome_type == "count"
    facts = []
    for row in table.to_dict("records"):
        size = {"n_total": rows, **(about or {})} | ({"count": int(row["value"])} if counted else {})
        shared = {"breakdown": dimension, "focus": [(dimension, row["category"])], "aggregation": aggregation}
        if with_values:
            facts.append(FactDraft(
                key=f"value.{dimension}.{row['category']}", type="F06",
                definition=f"{what} where {dimension} = {row['category']} (rank {row['rank']} of {len(table)})",
                number=float(row["value"]), unit=measure.unit, decimals=measure.decimals,
                params={"rank": int(row["rank"]), "of": len(table), **size}, **shared))
        facts.append(FactDraft(
            key=f"share.{dimension}.{row['category']}", type="F04",
            definition=f"Share of {what} that comes from {dimension} = {row['category']}",
            number=float(row["share_pct"]), unit="%", decimals=pct,
            params={"rank": int(row["rank"]), "of": len(table), "whole": total, **size}, **shared))
    seen: set[int] = set()
    for share in task.limit("decomposition.concentration_shares"):
        k = int((table["cumulative_share_pct"] >= 100 * share - 1e-9).idxmax()) + 1
        if k in seen or k == len(table):
            continue
        seen.add(k)
        top = table["category"].head(k).tolist()
        facts.append(FactDraft(
            key=f"top.{dimension}.{k}", type="F05",
            definition=f"Share of {what} held by the {k} largest of {len(table)} values of {dimension} ({', '.join(top)})",
            number=float(table["cumulative_share_pct"].iloc[k - 1]), unit="%", decimals=pct, breakdown=dimension,
            aggregation=aggregation, params={"categories": top, "k": k, "of": len(table), "reaches_share_pct": 100 * share, "n_total": rows,
                                                  **(about or {})}))
    return facts, table


def pareto(task: MethodTask) -> MethodOutput:
    """How the total of the measure is spread over the categories of each breakdown."""
    data, field = task.data, task.measure.field
    if not data.category_dims:
        raise NotApplicable("a concentration analysis needs a category column")
    if within := _group_and_parts(task):
        if data.requested_series(task.measure):
            raise NotApplicable("the question asks how each group splits, which the summary by group and part answers; "
                                "each column alone would pool the groups")
        return _split_within_groups(task, *within)
    facts, tables = [], []
    for dimension in data.category_dims:
        frame = task.complete(field)
        grouped = frame.groupby(frame[dimension].astype("string").fillna("(missing)"))[field]
        totals = task.measure.aggregate(grouped).astype(float)
        if (totals < 0).any() or totals.sum() <= 0:
            raise NotApplicable(f"shares of {field} by {dimension} need non-negative totals")
        new_facts, table = _pareto_facts(task, dimension, totals, f"{_AGGREGATE[task.measure.measure.aggregation][0].lower()} {field}", with_values=True, rows=len(frame))
        facts += new_facts
        tables.append(table)
    return MethodOutput(facts=facts, tables={"pareto": pd.concat(tables, ignore_index=True)},
                        assumptions=data.category_note())


def pareto_of_gap(task: MethodTask) -> MethodOutput:
    """Cross-check of a contribution split: how concentrated the gap is among the segments that push it
    in the direction of the total gap (the gross overrun when the total is over its reference)."""
    table = task.main_table()
    dimension = table["dimension"].iloc[0]
    parts = table[table["dimension"] == dimension].set_index("segment")["variance"].astype(float)
    net = parts.sum()
    same_way = parts[np.sign(parts) == np.sign(net)].abs()
    if net == 0 or same_way.empty:
        raise NotApplicable("the total gap is zero; there is no direction to measure concentration in")
    side = "above" if net > 0 else "below"
    what = f"the gap of the segments that are {side} {task.data.reference}"
    facts, pareto_table = _pareto_facts(task, dimension, same_way, what, with_values=False, rows=len(task.data.frame),
                                        about={"gap_side": side})
    gross = FactDraft(
        key=f"gross.{dimension}", type="F17",
        definition=f"Sum of the gaps of all values of {dimension} that are {side} {task.data.reference} (before the segments on the other side offset it)",
        number=float(same_way.sum()) * (1 if net > 0 else -1), unit=task.measure.unit, decimals=task.measure.decimals,
        breakdown=dimension, aggregation="sum", params={"segments": int(len(same_way)), "net_gap": float(net), "gap_side": side})
    return MethodOutput(facts=[gross] + facts, tables={"pareto": pareto_table})

def variance_trend(task: MethodTask) -> MethodOutput:
    from .timeseries import trend_and_step
    data, field = task.data, task.measure.field
    time, reference = data.time, data.reference
    if reference is None or field == reference:
        raise NotApplicable("a variance trend needs an outcome column distinct from `reference`")
    frame = task.complete(time.column, field, reference)
    facts = []
    for dim in data.category_dims:
        periods = frame[time.column].dt.to_period(time.freq)
        groups = frame[dim].astype("string").fillna("(missing)")
        for name, part in frame.groupby(groups):
            totals = part.groupby(periods)[[field, reference]].sum().reindex(time.periods)
            if totals.isna().any().any() or (totals[reference] <= 0).any():
                task.exclusions[f"incomplete or nonpositive reference for {dim}={name}"] = len(part)
                continue
            gaps = 100*(totals[field]/totals[reference]-1)
            slope, breaks, levels = trend_and_step(gaps.to_numpy(), task)
            shared = dict(n=len(gaps), breakdown=dim, focus=[(dim,name)], decimals=task.limit("display.decimals")["points"])
            facts.append(FactDraft(key=f"slope.{dim}.{name}", type="F08", number=slope, unit="pp",
                definition=f"Trend in percentage over plan per {time.grain} for {name}, allowing for a level shift",
                params={"periods": list(map(str,gaps.index)), "variance_pct": gaps.tolist()}, **shared))
            for pos in breaks:
                shift = levels[pos:].mean()-levels[:pos].mean()
                facts.append(FactDraft(key=f"step.{dim}.{name}", type="F09", number=shift, unit="pp",
                    definition=f"Change in percentage over plan for {name} at {gaps.index[pos]}, adjusted for trend",
                    params={"at": str(gaps.index[pos]), "before": gaps.iloc[:pos].mean(),
                            "after": gaps.iloc[pos:].mean()}, **shared))
    return MethodOutput(facts=facts, assumptions=["Category trends allow a common slope and one level break."])


def share_change(task: MethodTask) -> MethodOutput:
    data, field = task.data, task.measure.field
    time = data.time
    cycle = round(time.season_period)
    frame = task.complete(time.column, field)
    periods = frame[time.column].dt.to_period(time.freq)
    window = time.periods[-2*cycle:]
    keep = periods.isin(window)
    frame, periods = frame.loc[keep], periods.loc[keep]
    if len(window) < 2*cycle or not window.isin(periods).all():
        raise NotApplicable("share comparison requires two complete calendar cycles")
    facts = []
    for dim in data.category_dims:
        groups = frame[dim].astype("string").fillna("(missing)")
        amounts = task.measure.aggregate(frame.groupby([periods, groups])[field]).unstack(fill_value=0.0).reindex(window)
        if (amounts < 0).any().any():
            raise NotApplicable("share comparison requires complete nonnegative category periods")
        totals = amounts.groupby(np.arange(len(amounts))//cycle).sum()
        if (totals.sum(axis=1)<=0).any():
            raise NotApplicable("share comparison requires positive totals")
        shares = totals.div(totals.sum(axis=1), axis=0)*100
        for name, pair in shares.items():
            delta = pair.iloc[1]-pair.iloc[0]
            facts.append(FactDraft(key=f"change.{dim}.{name}", type="F04", number=delta, unit="pp",
                definition=f"Change in {name} share between the last two {cycle}-{time.grain} cycles",
                decimals=task.limit("display.decimals")["points"], direction=sign_word(delta),
                breakdown=dim, focus=[(dim,name)], params={"previous_pct": pair.iloc[0], "latest_pct": pair.iloc[1]}))
    return MethodOutput(facts=facts)
