"""Where a change between the first and the last period sits: for a mean or a rate, the part that goes with a different mix
of cases and the part inside the categories (MTH-042); for a total, the part of each category (MTH-043, variant
`between_periods`). Both are accounting: the parts add up to the change, and none of them is a cause.
"""

from __future__ import annotations

import math

import pandas as pd

from ...config import load_text
from ...units import difference_unit, name_and_unit
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable, level_text, sign_word
from ..context import _is_binary
from .timeseries import rate_in_percent

MISSING = "(missing)"


# ---------------------------------------------------------------- what both methods share

def _two_periods(task: MethodTask) -> tuple[pd.DataFrame, pd.Series, pd.Series, str, str]:
    """(rows with a value in the first or the last period, their values, whether a row is of the last one, both names)."""
    time, field = task.data.time, task.measure.field
    frame = task.complete(time.column, field)
    periods = pd.Series(pd.PeriodIndex(frame[time.column], freq=time.freq), index=frame.index)
    first, last = periods.min(), periods.max()
    if first == last:
        raise NotApplicable("a change needs rows with a value in at least two periods")
    rows, late = frame[periods.isin([first, last])], periods[periods.isin([first, last])] == last
    values = (pd.Series(1.0, index=rows.index) if task.measure.outcome_type == "count" else
              rows[field].astype(float) * rate_in_percent(task.measure, task.data.limits)[1])
    # A week is named by its first day: "2026-10-05/2026-10-11" is too long for an axis.
    names = [str(p.start_time.date()) if time.grain == "week" else str(p) for p in (first, last)]
    return rows, values, late, *names


def _labels(rows: pd.DataFrame, column: str) -> pd.Series:
    return rows[column].map(level_text, na_action="ignore").astype("string").fillna(MISSING).astype(str)


def _columns(task: MethodTask, rows: pd.DataFrame, late: pd.Series) -> tuple[list[str], bool]:
    """(the columns the rows can be split by, whether the question names them)."""
    data, field, limit = task.data, task.measure.field, task.limit

    def splits(column: str) -> bool:
        """A column of names does not split, and neither does one whose values all belong to one period."""
        labels = rows[column]
        return bool(2 <= labels.nunique() < len(rows) and set(labels[late].dropna()) & set(labels[~late].dropna()))

    named = [b.field for b in data.spec.breakdowns if b.match_type != "default" and b.field not in (field, data.time.column)]
    if named:
        if found := [column for column in named if splits(column)]:
            return found, True
        raise NotApplicable(f"the change cannot be split by {', '.join(named)}")
    identifiers = {c.name for c in data.profile.columns if c.is_identifier}
    found = [c.name for c in data.profile.columns
             if c.type in ("N", "O") and c.name not in {field, data.time.column, *identifiers} and splits(c.name)
             and rows[c.name].nunique() <= limit("decomposition.category_levels_max")
             # A 0/1 column can be a result rather than an attribute, and so can one that says what the outcome was.
             and not _is_binary(rows[c.name])
             and not (task.measure.outcome_type == "binary" and rows.groupby(c.name)[field].nunique().max() == 1)]
    if not found:
        raise NotApplicable("no category column to split the change by")
    return found, False


def _best_split(task, rows, late, split) -> tuple[str, pd.DataFrame, list[str]]:
    """(column, its parts, the assumption to log). Of several columns the one whose categories differ most in the change:
    where all of them changed alike, a column says nothing about the change. `split(labels)` gives (parts, that score)."""
    columns, named = _columns(task, rows, late)
    found = {column: split(_labels(rows, column)) for column in columns}
    best = max(found, key=lambda column: found[column][1])
    others = [column for column in columns if column != best]
    note = [] if named else [f"The question names no breakdown; categories were taken from the data: {best}."
                             + (f" Its categories differ more in the change than those of {', '.join(others)}." if others else "")]
    return best, found[best][0], note


def _bars(first: str, last: str, before: float, after: float, steps: list[tuple[str, float]]) -> pd.DataFrame:
    """The waterfall: the value of the first period, one step per part, the value of the last period."""
    bars, level = [{"label": first, "kind": "total", "value": before, "start": 0.0, "end": before}], before
    for label, change in steps:
        bars.append({"label": label, "kind": "change", "value": change, "start": level, "end": level + change})
        level += change
    return pd.DataFrame([*bars, {"label": last, "kind": "total", "value": after, "start": 0.0, "end": after}])


def _words(task: MethodTask, key: str, column: str = "", **words) -> str:
    """The name of a step, in the language of the deck and with the reader's name for the column."""
    name = name_and_unit(column, task.data.inputs.labels.get(column, ""))[0]
    return load_text(task.data.inputs.language)["chart_labels"][key].format(name=name, **words)


# ---------------------------------------------------------------- MTH-042

def _parts_of_mean(labels: pd.Series, values: pd.Series, late: pd.Series) -> tuple[pd.DataFrame, float]:
    """Per category: rows, share of the rows and mean in both periods, and its two parts of the change of the mean.

    Both parts use the average of the two orders (shares first, or means first), so that they add up without a rest. A
    category without rows in one period has no mean there: with its mean of the other period, all it does is mix."""
    cells = values.groupby([labels, late]).agg(["size", "mean"]).unstack()
    size, mean = cells["size"].fillna(0), cells["mean"]
    share, level = size / size.sum(), mean.bfill(axis=1).ffill(axis=1)
    moved, changed, weight = share[True] - share[False], level[True] - level[False], share.mean(axis=1)
    parts = pd.DataFrame({
        "rows_before": size[False].astype(int), "rows_after": size[True].astype(int),
        "share_before": 100 * share[False], "share_after": 100 * share[True],
        "value_before": mean[False], "value_after": mean[True],
        "mix_part": moved * level.mean(axis=1), "within_part": changed * weight})
    mix, within = parts["mix_part"].sum(), parts["within_part"].sum()
    # How far this category moves the whole: a growing one below the average of all rows takes it down.
    overall = float((share * level).sum().mean())
    parts["pull"] = moved * (level.mean(axis=1) - overall)
    # Means of few rows differ by chance, the more so the more categories there are: that much is taken off.
    both = (size > 0).all(axis=1)
    noise = float(values.var(ddof=0) * (weight * (1 / size[False] + 1 / size[True]))[both].sum())
    score = mix ** 2 + float((weight * (changed - within) ** 2).sum()) - noise
    order = (parts["pull"].abs() + parts["within_part"].abs()).sort_values(ascending=False, kind="stable").index
    return parts.loc[order], score


def _amount(value: float, unit: str, decimals: int, sign: str = "") -> str:
    return f"{value:{sign},.{decimals}f}" + ("%" if unit == "%" else f" {unit}" if unit else "")


def _listed(texts: list[str], most: int) -> str:
    return ", ".join(texts[:most]) + (f" and {len(texts) - most} more" if len(texts) > most else "")


def mix_and_within(task: MethodTask) -> MethodOutput:
    """The change of a mean or a rate, split into a different mix of cases and changes within the categories."""
    data, field = task.data, task.measure.field
    if task.measure.measure.aggregation not in ("mean", "rate", "none"):
        raise NotApplicable(f"the parts of a {task.measure.measure.aggregation} do not add up to its change")
    rows, values, late, first, last = _two_periods(task)
    least = task.limit("decomposition.rows_per_period_min")
    if min(late.sum(), (~late).sum()) < least:
        raise NotApplicable(f"a split of a mean needs at least {least} rows in both periods")
    measure = rate_in_percent(task.measure, data.limits)[0]
    column, parts, notes = _best_split(task, rows, late, lambda labels: _parts_of_mean(labels, values, late))
    before, after = float(values[~late].mean()), float(values[late].mean())
    mix, within = float(parts["mix_part"].sum()), float(parts["within_part"].sum())
    unit, points = measure.unit, difference_unit(measure.unit)
    decimals = task.limit("display.decimals")["points"] if unit == "%" else measure.decimals + 1
    told = task.limit("decomposition.categories_told")

    def went(part: pd.Series, key: str, unit: str, decimals: int) -> str:
        ends = [_amount(part[f"{key}_{end}"], unit, decimals) for end in ("before", "after")]
        return f"from {ends[0]} to {ends[1]}"

    shares = [f"{name} {went(part, 'share', '%', 1)}" for name, part in parts.iterrows()]
    measured = parts.dropna(subset=["value_before", "value_after"])
    changes = measured["value_after"] - measured["value_before"]
    moves = [f"{name} {went(part, 'value', unit, decimals)}" for name, part in measured.iterrows()]
    alike = "rose" if (changes > 0).all() else "fell" if (changes < 0).all() else ""
    every = f"every {column}" + (" with rows in both periods" if len(measured) < len(parts) else "")
    inside = f"{field} {alike} inside {every} ({_listed(moves, told)})" if alike else f"{field} by {column}: {_listed(moves, told)}"
    # The category the mix part is told with: it moves the whole the way the mix did, more than any other.
    lead = parts.loc[(parts["pull"] * (1 if mix >= 0 else -1)).idxmax()]
    shared = {"unit": points, "decimals": decimals, "aggregation": measure.measure.aggregation, "breakdown": column}
    ends = {"first_period": first, "last_period": last, "categories_seen": len(parts)}
    span = f"from {first} to {last}"

    def part_fact(key: str, number: float, text: str, **params) -> FactDraft:
        return FactDraft(key=key, type="F17", definition=f"Part of the change in {field} {span} that comes from {text}",
                         number=number, n=len(rows), direction=sign_word(number),
                         params={**ends, "favorable": measure.favorable(number), **params}, **shared)

    both = [part_fact("mix", mix, f"a different mix of {column}, by share of all rows: {_listed(shares, told)}",
                      share_before=lead["share_before"], share_after=lead["share_after"],
                      category=None if lead.name == MISSING else str(lead.name)),
            part_fact("within", within, f"changes within each {column}, whatever the mix: {inside}", inside=alike or "mixed")]
    facts = [
        *sorted(both, key=lambda fact: -abs(fact.number)),           # the larger part is the title of the picture
        FactDraft(key="change", type="F02", number=after - before, n=len(rows), direction=sign_word(after - before),
                  definition=(f"Change in {field} from the first period ({first}, {_amount(before, unit, decimals)}) to the last "
                              f"({last}, {_amount(after, unit, decimals)}) over all rows: {_amount(mix, points, decimals, '+')} from a "
                              f"different mix of {column} and {_amount(within, points, decimals, '+')} from changes within each {column}"),
                  params={**ends, "before": before, "after": after, "value_unit": unit, "favorable": measure.favorable(after - before)},
                  headline=True, null_value=0.0, **shared),
    ]
    for name, part in parts.head(told).iterrows():
        moved = part["share_after"] - part["share_before"]
        if moved:
            facts.append(FactDraft(
                key=f"share.{column}.{name}", type="F16", number=moved, unit="pp", decimals=task.limit("display.decimals")["points"],
                definition=f"Change in the share of all rows with {column} = {name}, {went(part, 'share', '%', 1)}, {first} to {last}",
                n=len(rows), direction=sign_word(moved), breakdown=column, focus=[(column, name)],
                params={**ends, "share_before": part["share_before"], "share_after": part["share_after"], "mix_part": part["mix_part"]}))
        if name in measured.index:
            facts.append(FactDraft(
                key=f"inside.{column}.{name}", type="F02", number=changes[name], n=int(part["rows_before"] + part["rows_after"]),
                definition=(f"Change in {field} where {column} = {name}, {went(part, 'value', unit, decimals)}, {first} to {last}: "
                            f"it makes {_amount(part['within_part'], points, decimals, '+')} of the change over all rows"),
                direction=sign_word(changes[name]), subspace=[(column, name)],
                params={**ends, "before": part["value_before"], "after": part["value_after"], "value_unit": unit,
                        "within_part": part["within_part"], "favorable": measure.favorable(changes[name])}, **shared))
    steps = [(_words(task, "mix_of", column), mix), (_words(task, "within_each", column), within)]
    table = parts.drop(columns="pull").reset_index(names="category")
    return MethodOutput(facts=facts, assumptions=notes, tables={
        "change_split": table.assign(dimension=column)[["dimension", *table.columns]],
        "waterfall": _bars(first, last, before, after, steps)})


# ---------------------------------------------------------------- MTH-043, two periods

def _parts_of_total(labels: pd.Series, values: pd.Series, late: pd.Series) -> tuple[pd.DataFrame, float]:
    """Per category: its amount in both periods and the change, which is its part of the change of the total. The largest
    part on the side of the total comes first. A category without rows in one period has the amount 0 there."""
    sums = values.groupby([labels, late]).sum().unstack(fill_value=0.0)
    parts = pd.DataFrame({"before": sums[False], "after": sums[True], "change": sums[True] - sums[False]})
    whole, start = float(parts["change"].sum()), float(parts["before"].sum())
    alike = whole * parts["before"] / start if start else 0.0
    parts["share_of_change_pct"] = 100 * parts["change"] / whole + 0.0 if whole else float("nan")      # + 0.0: no "-0.0"
    order = (parts["change"] * (1 if whole >= 0 else -1)).sort_values(ascending=False, kind="stable").index
    return parts.loc[order], float(((parts["change"] - alike) ** 2).sum())


def parts_of_total(task: MethodTask) -> MethodOutput:
    """The change of a sum or a count between two periods, as the change of each category."""
    field, measure = task.measure.field, task.measure
    rows, values, late, first, last = _two_periods(task)
    column, parts, notes = _best_split(task, rows, late, lambda labels: _parts_of_total(labels, values, late))
    before, after = float(values[~late].sum()), float(values[late].sum())
    shared = {"unit": measure.unit, "decimals": measure.decimals, "aggregation": measure.measure.aggregation, "breakdown": column}
    ends = {"first_period": first, "last_period": last, "categories_seen": len(parts)}
    what = f"the number of rows with {field}" if measure.outcome_type == "count" else f"the total of {field}"

    def went(start: float, end: float) -> str:
        return f"from {_amount(start, measure.unit, measure.decimals)} to {_amount(end, measure.unit, measure.decimals)}"

    # The bars that have room are the categories that are told; the small ones become one bar.
    most = task.limit("decomposition.steps_max")
    kept = parts if len(parts) <= most else parts.loc[parts.index.isin(parts["change"].abs().nlargest(most - 1).index)]
    facts = [FactDraft(
        key="change", type="F02", number=after - before, n=len(rows), direction=sign_word(after - before),
        definition=(f"Change in {what} from the first period ({first}) to the last ({last}) over all rows, {went(before, after)}: "
                    f"the changes of the {len(parts)} categories of {column} add up to it"),
        params={**ends, "before": before, "after": after, "value_unit": measure.unit, "favorable": measure.favorable(after - before)},
        headline=True, null_value=0.0, **shared)]
    counts = _labels(rows, column).value_counts()
    # One category moved most the way of the total only where no other comes level with it.
    ahead = parts["share_of_change_pct"].iloc[:2].tolist()
    leads = ahead[0] > 0 and not math.isclose(*ahead, rel_tol=1e-9)
    for name, part in kept.iterrows():
        rank = parts.index.get_loc(name) + 1
        facts.append(FactDraft(
            key=f"part.{column}.{name}", type="F17", number=part["change"], n=int(counts[name]), direction=sign_word(part["change"]),
            definition=(f"Change in {what} where {column} = {name}, {went(part['before'], part['after'])}, {first} to {last}: "
                        "its part of the change over all rows"),
            focus=[(column, name)],
            params={**ends, "before": part["before"], "after": part["after"], "value_unit": measure.unit, "rank": rank,
                    "of": len(parts), "largest": rank == 1 and leads, "share_of_change_pct": part["share_of_change_pct"],
                    "favorable": measure.favorable(part["change"])}, **shared))
    steps = [(str(name), float(change)) for name, change in kept["change"].items()]
    if folded := len(parts) - len(kept):
        steps.append((_words(task, "other_categories", n=folded), after - before - float(kept["change"].sum())))
    table = parts.reset_index(names="category")
    return MethodOutput(facts=facts, assumptions=notes, tables={
        "change_by_category": table.assign(dimension=column)[["dimension", *table.columns]],
        "waterfall": _bars(first, last, before, after, steps)})
