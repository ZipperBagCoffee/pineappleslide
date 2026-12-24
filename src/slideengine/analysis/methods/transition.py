"""Moves between states or grades: the transition matrix, its direction and its symmetry (MTH-270).

`transition_counts` is the one place a table of moves is counted; the credit study (credit.py) uses it too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse.csgraph import connected_components
from statsmodels.stats.proportion import proportion_confint

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable, attention, level_text, passed


@dataclass
class TransitionCounts:
    counts: pd.DataFrame      # square: origin rows by destination columns, both in state order
    rates: pd.DataFrame       # the same cells in percent of their origin row; NaN for a state nobody started in
    states: list
    total: float


def transition_counts(df: pd.DataFrame, col_from: str, col_to: str, weight_col: str | None = None,
                      order: list | None = None) -> TransitionCounts:
    """Count (or sum the weights of) every move. States follow `order`, else their sorted labels."""
    if weight_col is None:
        counts = pd.crosstab(df[col_from], df[col_to])
    else:
        counts = pd.crosstab(df[col_from], df[col_to], values=df[weight_col], aggfunc="sum").fillna(0)
        if pd.api.types.is_integer_dtype(df[weight_col]):
            counts = counts.astype("int64")
    observed = counts.columns.union(counts.index).sort_values()
    if order is None:
        states = list(observed)
    else:
        if unknown := [state for state in observed if state not in order]:
            raise SpecError(f"state_order does not name {', '.join(map(str, unknown))} (given: {', '.join(map(str, order))})")
        states = [state for state in order if state in observed]
    counts = counts.reindex(index=states, columns=states, fill_value=0)
    totals = counts.sum(axis=1)
    return TransitionCounts(counts=counts, rates=100 * counts.div(totals.where(totals > 0), axis=0), states=states,
                            total=counts.to_numpy().sum())


# ---------------------------------------------------------------- tests of a square table

def bowker_test(counts: np.ndarray) -> tuple[float, int, float] | None:
    """Symmetry: (statistic, degrees of freedom, p). Only state pairs with a move count, so a sparse table
    neither divides by zero nor spends degrees of freedom on empty pairs. None = no move between states."""
    upper = np.triu_indices(len(counts), 1)
    there, back = counts[upper].astype(float), counts.T[upper].astype(float)
    active = there + back > 0
    if not active.any():
        return None
    there, back = there[active], back[active]
    statistic, df = float(((there - back) ** 2 / (there + back)).sum()), int(active.sum())
    return statistic, df, float(stats.chi2.sf(statistic, df))


def stuart_maxwell_test(counts: np.ndarray) -> tuple[float, int, float] | str:
    """Equal state sizes before and after: (statistic, degrees of freedom, p), or the reason it cannot be computed.

    The covariance of the size changes is the Laplacian of the graph of moves, so it is singular exactly once per
    group of states that moves connect. Sizes can only change inside such a group: each group is tested on its own
    and the statistics and degrees of freedom add up. A state without a move in or out cannot change and adds nothing.
    """
    weights, df = _size_change_weights(counts)
    if not df:
        return "no case changed its state"
    gap = (counts.sum(axis=1) - counts.sum(axis=0)).astype(float)
    statistic = float(gap @ weights @ gap)
    return statistic, df, float(stats.chi2.sf(statistic, df))


def _size_change_weights(counts: np.ndarray) -> tuple[np.ndarray, int]:
    """Inverse covariance of the changes in state size, zero outside the groups that moves connect, and its rank."""
    moved = (counts + counts.T).astype(float)
    np.fill_diagonal(moved, 0)
    covariance, weights, df = np.diag(moved.sum(axis=1)) - moved, np.zeros_like(moved), 0
    groups, member = connected_components(moved > 0, directed=False)
    for group in range(groups):
        # The changes inside a group add up to zero, so one of its states is redundant and left out.
        kept = np.flatnonzero(member == group)[:-1]
        if len(kept):
            weights[np.ix_(kept, kept)] = np.linalg.inv(covariance[np.ix_(kept, kept)])
            df += len(kept)
    return weights, df


def simulated_p_values(counts: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    """Bowker and Stuart-Maxwell p-values for few moves, where the chi-square curve is too optimistic: how often
    are the statistics as large when every observed move is as likely to go one way as the other?"""
    upper = np.triu_indices(len(counts), 1)
    there, moves = counts[upper].astype(np.int64), (counts + counts.T)[upper].astype(np.int64)
    simulated = np.random.default_rng(seed).binomial(moves, 0.5, size=(draws, len(moves)))
    weights, _ = _size_change_weights(counts)

    def statistics(there: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        net = (2 * there - moves).astype(float)
        gaps = np.zeros((len(net), len(counts)))
        for pair, (i, j) in enumerate(zip(*upper)):
            gaps[:, i] += net[:, pair]
            gaps[:, j] -= net[:, pair]
        return (net ** 2 / np.maximum(moves, 1)).sum(axis=1), np.einsum("di,ij,dj->d", gaps, weights, gaps)

    p_values = []
    for observed, drawn in zip(statistics(there[None, :]), statistics(simulated)):
        # The observed table is one of the possible ones, so it counts and no p-value is zero.
        p_values.append(float((1 + (drawn >= observed[0] - 1e-9).sum()) / (1 + draws)))
    return p_values[0], p_values[1]


# ---------------------------------------------------------------- MTH-270

def _moves(task: MethodTask) -> tuple[pd.DataFrame, bool]:
    """One row per record: origin, destination, how many cases it stands for and its weight in a rate."""
    roles = {role: column for column, role in task.data.inputs.column_roles.items()}
    count, weight = roles.get("count"), roles.get("weight")
    frame = task.complete(roles["state_from"], roles["state_to"], count, weight)
    rows = pd.DataFrame({
        "origin": frame[roles["state_from"]].map(level_text).astype(object),
        "destination": frame[roles["state_to"]].map(level_text).astype(object),
        "cases": frame[count].astype("int64") if count else 1})
    rows["mass"] = frame[weight].astype("float64") if weight else rows["cases"]
    rows = rows[(rows["cases"] > 0) & (rows["mass"] > 0)]
    if rows.empty:
        raise NotApplicable("no record has a positive count and weight")
    return rows, weight is not None


def _state_order(rows: pd.DataFrame, given: list[str]) -> list[str]:
    if given:
        return list(given)
    states = set(rows["origin"]) | set(rows["destination"])
    try:                                                 # grades written as numbers sort as numbers
        return sorted(states, key=float)
    except ValueError:
        return sorted(states)


def _symmetry(task: MethodTask, counts: np.ndarray, n: int, states: list[str]) -> tuple[list[FactDraft], object, list[str]]:
    """Bowker and Stuart-Maxwell facts, the check that says whether both could be computed, and limitations."""
    label = "Independent moves for the symmetry tests"
    if task.data.dependence:
        reason = f"The symmetry tests were skipped because they need one independent move per unit. {task.data.dependence}"
        return [], attention("transition_tests", label, reason), [
            "Units repeat, so the moves are described without a symmetry test or intervals."]
    alpha, decimals = task.limit("significance_level"), task.limit("display.decimals")["statistic"]
    facts, omitted, limitations = [], [], []
    results = (("symmetry", "Bowker test statistic for equal moves in both directions", "Bowker",
                bowker_test(counts) or "no case changed its state"),
               ("margins", "Stuart-Maxwell test statistic for equal state sizes before and after", "Stuart-Maxwell",
                stuart_maxwell_test(counts)))
    upper = np.triu_indices(len(counts), 1)
    moved = counts + counts.T
    sparse = bool(moved[upper].any()) and moved[upper][moved[upper] > 0].min() / 2 < task.limit("two_groups.expected_count_min")
    simulated = simulated_p_values(counts, task.limit("two_groups.bootstrap_resamples"), task.limit("random_seed")) if sparse else None
    for index, (key, definition, test, result) in enumerate(results):
        if isinstance(result, str):
            omitted.append(f"The {test} test was omitted because {result}.")
            continue
        statistic, df, p = result
        if simulated:
            p = simulated[index]
        definition += "" if p < alpha else ", no clear difference"
        facts.append(FactDraft(key=key, type="F16", definition=definition, number=statistic, decimals=decimals, n=n,
                               params={"p_value": p, "df": df, "test": test, "rejects_null": bool(p < alpha),
                                       "p_value_from": "simulated move directions" if simulated else "chi-square"}))
    if len(facts) == len(results) and facts[1].params["df"] < len(counts) - 1:
        still = [str(state) for state, moves in zip(states, moved.sum(axis=1) - np.diag(moved)) if not moves]
        limitations.append("The test of equal state sizes compares only states that moves connect"
                           + (f"; no case moved into or out of {', '.join(still)}." if still else "."))
    if facts and sparse:
        limitations.append("Some pairs of states have few moves, so the p-values of the symmetry tests are approximate.")
    limitations += omitted
    check = (attention("transition_tests", label, " ".join(omitted)) if omitted else
             passed("transition_tests", label, "No unit repeats and both symmetry tests could be computed."))
    return facts, check, limitations


def transition(task: MethodTask) -> MethodOutput:
    """How many cases keep their state, where the others go and, for ordered states, in which direction."""
    rows, weighted = _moves(task)
    given = task.data.inputs.state_order
    order = _state_order(rows, given)
    tally = transition_counts(rows, "origin", "destination", "cases", order)
    flow = transition_counts(rows, "origin", "destination", "mass", order) if weighted else tally
    states, mass, n = tally.states, flow.counts.to_numpy(dtype=float), int(tally.total)
    if len(states) < 2:
        raise NotApplicable(f"every case starts and ends in {states[0]}")
    counts, whole = tally.counts.to_numpy(), mass.sum()
    percent, points = (task.limit("display.decimals")[kind] for kind in ("percent", "points"))
    level = task.limit("confidence_level")
    intervals = not weighted and not task.data.dependence     # an interval needs whole, independent cases
    step = np.arange(len(states))[None, :] - np.arange(len(states))[:, None]     # above zero = towards the end of the order

    def share(key: str, definition: str, where: np.ndarray) -> FactDraft:
        interval = None
        if intervals:
            low, high = proportion_confint(int(counts[where].sum()), n, alpha=1 - level, method="wilson")
            interval = (100 * low, 100 * high)
        return FactDraft(key=key, type="F04", definition=definition, number=100 * mass[where].sum() / whole, unit="%",
                         decimals=percent, n=n, ci=interval, ci_level=level, ci_kind="confidence",
                         params={"cases": int(counts[where].sum()), "weighted": weighted})

    facts = [share("stay", "Share of cases that keep their state", step == 0),
             share("moved", "Share of cases that change their state", step != 0)]
    facts[1].params["states"] = states
    if given:
        # Up and down together are the moved share. Only the parts of one whole (up, stay, down = 100%) are F04 and
        # drawn side by side; their subtotal is a plain summary number, so it is never a fourth bar.
        facts[1].type = "F01"
    if given:
        up, down = mass[step > 0].sum() / whole, mass[step < 0].sum() / whole
        net, half = abs(up - down), stats.norm.ppf((1 + level) / 2) * np.sqrt(max(up + down - (up - down) ** 2, 0) / n)
        # The larger side is named first, so the number is never negative and the sentence says which way it goes.
        larger, smaller = ("up", "down") if up >= down else ("down", "up")
        unclear = ", not clearly different from zero" if net == 0 or (intervals and net <= half) else ""
        facts += [share("upgrade", "Share of cases that move up", step > 0),
                  share("downgrade", "Share of cases that move down", step < 0),
                  FactDraft(key="balance", type="F02",
                            definition=f"Share moving {larger} minus share moving {smaller}{unclear}",
                            number=100 * net, unit="pp", decimals=points, n=n,
                            ci=(100 * (net - half), 100 * (net + half)) if intervals else None, ci_level=level,
                            ci_kind="confidence", params={"null_value": 0.0, "weighted": weighted, "states": states})]
    paths = [(origin, destination, mass[i, j], flow.rates.iat[i, j], int(counts[i, j]),
              "Stay" if i == j else "Up" if j > i else "Down")
             for i, origin in enumerate(states) for j, destination in enumerate(states) if mass[i, j] > 0]
    changes = sorted((p for p in paths if p[0] != p[1]), key=lambda p: -p[2])
    for rank, (origin, destination, amount, rate, cases, _) in enumerate(changes[:task.limit("transition.flows_reported")], 1):
        facts.append(FactDraft(
            key=f"flow.{rank}", type="F06", definition=f"Share of {origin} cases that move to {destination}",
            number=rate, unit="%", decimals=percent, n=int(counts[states.index(origin)].sum()),
            focus=[("move", f"{origin} → {destination}")],
            params={"rank": rank, "origin": origin, "destination": destination, "cases": cases,
                    "share_of_all_pct": 100 * amount / whole}))
    tests, check, limitations = _symmetry(task, counts, n, states)
    facts += tests
    matrix = pd.DataFrame([(origin, destination, flow.rates.iat[i, j], int(counts[i, j]), int(counts[i].sum()))
                           for i, origin in enumerate(states) for j, destination in enumerate(states)],
                          # A state nobody started in keeps an empty row, so both axes show every state in order.
                          columns=["origin", "destination", "rate_pct", "moves", "eligible"])
    columns = ["origin", "destination", "amount", "rate_pct", "moves", "direction"]
    table = pd.DataFrame(paths, columns=columns)
    tables = {"transition_matrix": matrix}
    if given:
        tables["transition_paths"] = table
    else:
        tables["transition_flow"] = table.drop(columns="direction")
    if weighted:
        limitations.append("Rates use the row weights; the symmetry tests use the number of cases.")
    return MethodOutput(facts=facts, tables=tables, trust_checks=[check], limitations=limitations,
                        assumptions=[] if given else ["The states have no given order, so moves are not read as up or down."])
