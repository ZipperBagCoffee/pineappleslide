"""Loan vintages, monthly migrations and scorecard validation (MTH-203)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable
from .transition import transition_counts


def _loan_panel(task: MethodTask) -> pd.DataFrame:
    """One consecutive history per loan, observed from origination to a common age."""
    names = {columns[0]: role for role, columns in task.data.domain_columns.items()}
    panel = task.data.frame[list(names)].rename(columns=names)
    for role in ("time", "state_from", "state_to"):
        if not pd.api.types.is_numeric_dtype(panel[role]) or (panel[role] % 1 != 0).any():
            raise SpecError(f"credit needs integer {role} values")
    panel = panel.sort_values(["unit_id", "time"], ignore_index=True)
    loans = panel.groupby("unit_id", observed=True)
    if (loans[["score", "group"]].nunique() != 1).any().any():
        raise SpecError("each loan needs a single origination score and cohort")
    if (loans.time.diff().dropna() != 1).any() or loans.size().nunique() != 1:
        raise SpecError("credit needs consecutive months and equal follow-up for all loans")
    if not panel.outcome.isin([0, 1]).all() or (loans.outcome.diff() < 0).any():
        raise SpecError("cumulative default must be binary and cannot revert")
    prior = loans.state_to.shift()
    if (prior.notna() & prior.ne(panel.state_from)).any():
        raise SpecError("a loan must open each month in its previous closing state")
    panel["age"] = loans.cumcount() + 1
    if panel[panel.age == 1].groupby("group", observed=True).time.nunique().gt(1).any():
        raise SpecError("loans in a vintage must start together")
    return panel


def _migrations(panel):
    """Count all moves for the matrix and worsening transitions for monthly roll rates."""
    moves = transition_counts(panel, "state_from", "state_to")
    states, totals = moves.states, moves.counts.sum(axis=1)
    counts = moves.counts[totals > 0]                    # only the buckets a loan started a month in
    matrix = [(origin, dest, 100 * moves / totals[origin], moves, totals[origin])
              for origin, row in counts.iterrows() for dest, moves in row.items()]

    monthly = pd.crosstab([panel.time, panel.state_from], panel.state_to)
    worsening = [(a, b) for a in counts.index for b in states if a < b and counts.loc[a, b]]
    if not worsening:
        raise NotApplicable("no observed transitions to a worse bucket")
    rates = []
    for origin, dest in worsening:
        rows = monthly.xs(origin, level=1)
        for month, eligible in rows.sum(axis=1).items():
            moves = rows.loc[month, dest]
            rates.append((month, f"{int(origin)} to {int(dest)}", 100 * moves / eligible, moves, eligible))
    columns = ["rate_pct", "moves", "eligible"]
    return (pd.DataFrame(matrix, columns=["origin", "destination", *columns]),
            pd.DataFrame(rates, columns=["month", "transition", *columns]))


def _scorecard(accounts, bins, smoothing):
    """Equal-width bins. Show each occupied bin's observed score range."""
    scores = accounts.score
    if scores.nunique() < bins:
        raise NotApplicable("fewer distinct origination scores than requested bins")
    edges = np.linspace(scores.min(), scores.max(), bins + 1)
    groups = np.searchsorted(edges[1:-1], scores, side="right")
    card = accounts.groupby(groups).agg(low=("score", "min"), high=("score", "max"),
                                        bad=("outcome", "sum"), n=("outcome", "size"))
    card["bin"] = [f"{lo:g}–{hi:g}" if lo != hi else f"{lo:g}" for lo, hi in zip(card.low, card.high)]
    card["good"] = card.n - card.bad
    card["share_pct"] = 100 * card.n / len(accounts)
    smoothed = card[["good", "bad"]] + smoothing
    shares = smoothed / smoothed.sum()
    card["woe"] = np.log(shares.good / shares.bad)
    return card[["bin", "share_pct", "woe", "good", "bad"]].reset_index(drop=True), edges


def credit(task: MethodTask) -> MethodOutput:
    panel = _loan_panel(task)
    vintage = panel.groupby(["group", "age"], observed=True).outcome.agg(["sum", "size"]).reset_index()
    vintage.columns = ["cohort", "age", "defaults", "accounts"]
    vintage.insert(2, "default_pct", 100 * vintage.defaults / vintage.accounts)
    migration, rolls = _migrations(panel)

    params = task.data.inputs.domain_params
    cutoff = params["cutoff"]
    # Score each loan once at the common horizon, regardless of the month it first defaulted.
    accounts = panel[panel.age == panel.age.max()].sort_values(["score", "unit_id"], ignore_index=True)
    if accounts.outcome.nunique() != 2:
        raise NotApplicable("scorecard validation needs both defaulted and performing loans")
    scores = pd.DataFrame(dict(score=accounts.score, status=np.where(accounts.outcome, "Bad", "Good"),
                               cutoff=cutoff))
    card, edges = _scorecard(accounts, params["bins"], params["smoothing"])
    approved = accounts[accounts.score >= cutoff]
    peak = vintage.loc[vintage.default_pct.idxmax()]
    worst = rolls.loc[rolls.rate_pct.idxmax()]
    unchanged = migration[migration.origin == migration.destination].moves.sum()
    facts = [
        FactDraft(key="vintage", type="F01", definition="Highest cumulative default rate",
                  number=peak.default_pct, unit="%", n=int(peak.accounts),
                  params=dict(cohort=peak.cohort, age=peak.age, defaults=peak.defaults)),
        FactDraft(key="roll_rates", type="F01", definition="Highest monthly roll rate",
                  number=worst.rate_pct, unit="%", n=int(worst.eligible),
                  params=dict(month=worst.month, transition=worst.transition, moves=worst.moves)),
        FactDraft(key="credit_scores", type="F01", definition="Share meeting the score cutoff",
                  number=100 * len(approved) / len(accounts), unit="%", n=len(accounts),
                  params=dict(cutoff=cutoff, approved=len(approved),
                              approved_default_pct=100 * approved.outcome.mean() if len(approved) else None)),
        FactDraft(key="scorecard", type="F01", definition="Largest score band population share",
                  number=card.share_pct.max(), unit="%", n=len(accounts),
                  params=dict(edges=edges, smoothing=params["smoothing"], monotone=card.woe.is_monotonic_increasing)),
        FactDraft(key="migration", type="F01", definition="Share staying in the same bucket",
                  number=100 * unchanged / len(panel), unit="%", n=len(panel),
                  params=dict(unchanged=unchanged)),
    ]
    tables = dict(vintage=vintage, roll_rates=rolls, credit_scores=scores, scorecard=card, migration=migration)
    return MethodOutput(facts=facts, tables=tables,
                        stats={"empty_class_bin": bool((card[["good", "bad"]] == 0).any().any())})
