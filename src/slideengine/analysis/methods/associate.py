"""Association of two continuous measures: Pearson (MTH-025) with a rank correlation beside it (MTH-026).
Research doc 18, section 3.3, rule B01."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.api import OLS, add_constant

from ...units import column_unit, difference_unit, name_and_unit, with_unit
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable, sign_word


def _pair(task: MethodTask) -> tuple[str, pd.DataFrame]:
    """The declared predictor and the rows that hold both values."""
    data, outcome = task.data, task.measure.field
    if data.dependence:
        raise NotApplicable(data.dependence)
    if len(data.predictors) != 1:
        raise NotApplicable("an association relates the outcome to exactly one other measure")
    name = data.predictors[0]
    if data.time and not data.frame[data.time.column].dropna().duplicated().any():
        raise NotApplicable("each row is its own point in time: two series with a trend are correlated without being related")
    frame = task.complete(outcome, name)[[name, outcome]].astype("float64")
    if len(frame) < 4 or (frame.nunique() < 2).any():       # the interval of Fisher's z divides by the root of n - 3
        raise NotApplicable("an interval for a correlation needs four rows and two varying measures")
    return name, frame


def _fact(task: MethodTask, key: str, words: str, name: str, frame: pd.DataFrame, r: float,
          ci: tuple[float, float] | None, **params) -> FactDraft:
    label = task.data.inputs.labels.get(name, "")
    params = {"x": name, "x_label": with_unit(name_and_unit(name, label)[0], column_unit(name, label)), **params}
    return FactDraft(
        key=key, type="F15", definition=f"{words} of {task.measure.field} with {name}", number=r,
        decimals=task.limit("display.decimals")["ratio"], n=len(frame), ci=ci, ci_level=task.limit("confidence_level"),
        ci_kind="confidence", direction=sign_word(r), params=params, compares_groups=False, headline=True,
        null_value=0.0, scale="correlation")


def pearson(task: MethodTask) -> MethodOutput:
    """How closely the outcome follows a straight line over the predictor, with the line and its band."""
    name, frame = _pair(task)
    x, y = frame[name], frame[task.measure.field]
    level = task.limit("confidence_level")
    test = stats.pearsonr(x, y)
    interval = test.confidence_interval(level)
    line = OLS(y, add_constant(x)).fit()
    band = line.get_prediction().conf_int(alpha=1 - level)
    points = pd.DataFrame({"x": x, "y": y, "fit": line.fittedvalues, "ci_low": band[:, 0], "ci_high": band[:, 1]})
    low, high = line.conf_int(1 - level).loc[name]
    fact = _fact(task, "r", "Pearson correlation", name, frame, float(test.statistic), (float(interval.low), float(interval.high)),
                 p_value=float(test.pvalue), slope=float(line.params[name]), slope_low=float(low), slope_high=float(high),
                 slope_unit=difference_unit(task.measure.unit))
    return MethodOutput(facts=[fact], tables={"association": points.sort_values(["x", "y"], ignore_index=True)})


def _rank_correlation(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    """Pearson correlation of the ranks (ties share their average rank); not a number where one side does not vary."""
    a, b = (stats.rankdata(values, axis=axis) for values in (a, b))
    a, b = a - a.mean(axis=axis, keepdims=True), b - b.mean(axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(axis=axis) / np.sqrt((a * a).sum(axis=axis) * (b * b).sum(axis=axis))


def spearman(task: MethodTask) -> MethodOutput:
    """The same question about ranks: one far point or a bend moves it less.

    The interval resamples the rows and the p-value permutes the pairs. Beyond `association.rank_resampling_n_max` rows both
    come from large-sample formulas (Bonett and Wright's interval). The fact says which."""
    name, frame = _pair(task)
    x, y = frame[name].to_numpy(), frame[task.measure.field].to_numpy()
    level, rho = task.limit("confidence_level"), float(_rank_correlation(x, y))
    params = {"ties": "average rank" if any(len(np.unique(v)) < len(v) for v in (x, y)) else "none"}
    notes = []
    if len(frame) <= task.limit("association.rank_resampling_n_max"):
        resamples, method = task.limit("two_groups.bootstrap_resamples"), task.limit("two_groups.bootstrap_method")
        seed = task.limit("random_seed")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", stats.DegenerateDataWarning)        # an undefined interval is handled below
            found = stats.bootstrap((x, y), _rank_correlation, paired=True, vectorized=True, n_resamples=resamples,
                                    confidence_level=level, method=method, rng=np.random.default_rng(seed)).confidence_interval
        p_value = stats.permutation_test(
            (x,), lambda shuffled, axis: _rank_correlation(shuffled, np.broadcast_to(y, shuffled.shape), axis),
            permutation_type="pairings", vectorized=True, n_resamples=resamples, rng=np.random.default_rng(seed)).pvalue
        ci, words = (float(found.low), float(found.high)), f"with a bootstrap interval ({method})"
        params.update(interval=method, resamples=resamples, seed=seed, resampled_unit="row", p_method="permutation")
        if not np.isfinite(ci).all():
            ci, words = None, "without an interval"
            params["interval"] = None
            notes.append("The rank correlation has no interval: with so few or so regular values, resampling the rows cannot give one.")
    else:
        half = stats.norm.ppf((1 + level) / 2) * np.sqrt((1 + rho**2 / 2) / (len(frame) - 3))
        with np.errstate(divide="ignore"):                                      # a perfect order is its own interval
            ci = tuple(float(np.tanh(np.arctanh(rho) + side)) for side in (-half, half))
        p_value, words = stats.spearmanr(x, y).pvalue, "with a large-sample interval (Bonett-Wright)"
        params.update(interval="Bonett-Wright", p_method="large-sample")
    fact = _fact(task, "rho", "Spearman rank correlation", name, frame, rho, ci, p_value=float(p_value), **params)
    fact.definition += f", {words}"
    return MethodOutput(facts=[fact], limitations=notes, rejects_null=bool(p_value < task.limit("significance_level")))
