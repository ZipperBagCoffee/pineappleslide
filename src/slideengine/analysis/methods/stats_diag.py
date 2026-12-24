"""Single-sheet statistical graphics. Numerical transformations belong here, before drawing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ...specs import SpecError


def _qq(x, y, values, probability, distribution, censored=None):
    mask = np.zeros(len(x), dtype=bool) if censored is None else censored
    if (not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.ptp(x[~mask]) or not np.ptp(y[~mask])):
        raise SpecError("probability plots need finite, varying uncensored quantiles")
    return pd.DataFrame({
        "value": values, "expected_q": x, "observed_q": y, "reference": x,
        "probability": probability, "distribution": distribution,
        "censored": np.where(mask, "yes", "no"), "n_censored": mask.sum(),
        "n": len(x), "r": np.corrcoef(x[~mask], y[~mask])[0, 1],
    })


def _lifetime(values, censored, distribution):
    """Right-censoring contributes survival likelihood and no event at the censor time."""
    models = {"lognormal": stats.lognorm, "weibull": stats.weibull_min,
              "exponential": stats.expon, "extreme_value": stats.gumbel_r, "normal": stats.norm}
    if distribution not in models or len(np.unique(values[~censored])) < 2:
        raise SpecError("a supported distribution and varying event times are required")
    law = models[distribution]
    data = stats.CensoredData.right_censored(values, censored)
    if law is stats.expon:
        fitted = law(scale=values.sum() / (~censored).sum())
    else:
        # Lifetimes have a fixed zero origin, except for location-scale families on R.
        options = {} if law in (stats.gumbel_r, stats.norm) else {"floc": 0}
        try:
            fitted = law(*law.fit(data if censored.any() else values, **options))
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            raise SpecError(f"cannot fit {distribution} to the measured durations") from exc
    # Kaplan-Meier step midpoints at events. A censor marks the current plateau.
    # Before the first event, use half an observation to avoid the infinite endpoint.
    km = stats.ecdf(data).cdf
    index = np.searchsorted(km.quantiles, values)
    right = km.probabilities[index]
    left = np.r_[0, km.probabilities[:-1]][index]
    probability = np.where(censored, np.maximum(right, .5 / len(values)), (left + right) / 2)
    return _qq(fitted.ppf(probability), values, values, probability, distribution, censored)


def probability_tables(frame, distribution):
    """Observed-duration diagnostics and a separate, censor-adjusted event-time plot."""
    if (not frame.period.is_unique or not frame.event.isin([0, 1]).all()
            or (frame.outcome <= 0).any() or frame.reference.nunique() < 2):
        raise SpecError("need unique periods, binary events, positive durations and a varying reference")
    ordered = frame.sort_values("period")
    sample = ordered.outcome.to_numpy(float)
    index = np.argsort(sample, kind="stable")
    values = sample[index]
    censored = ordered.event.to_numpy()[index] == 0
    chosen = _lifetime(values, censored, distribution)
    p = (np.arange(len(values)) + .5) / len(values)
    normal = stats.norm(*stats.norm.fit(values))
    theoretical = normal.ppf(p)
    reference = np.sort(frame.reference.to_numpy(float))
    comparison = _qq(reference, values, values, p, "Two samples")
    # Preserve the two sample labels in the role columns as well as the matched order statistics.
    two = pd.concat([comparison.assign(value=reference, group="Reference"),
                     comparison.assign(group="Sample")], ignore_index=True)
    run = pd.DataFrame({"value": sample, "order": ordered.period.to_numpy()})
    sequence = pd.concat([
        run.assign(part="run", panel_x=run.order, panel_y=sample),
        run.iloc[1:].assign(part="lag", panel_x=sample[:-1], panel_y=sample[1:]),
        _histogram(values),
        pd.DataFrame({"part": "qq", "panel_x": theoretical, "panel_y": values}),
    ], ignore_index=True)
    return {"chosen": chosen, "two_sample": two, "sequence": sequence,
            "normal": _qq(theoretical, values, values, p, "Normal"),
            "pp": _qq(normal.cdf(values), p, values, p, "Normal")}


def _histogram(values):
    counts, edges = np.histogram(values, bins="sturges")
    return pd.DataFrame({"part": "histogram", "panel_x": (edges[:-1] + edges[1:]) / 2,
                         "panel_y": counts, "width": np.diff(edges)})


def regression(frame):
    """OLS with intercept. Row norms of thin Q give leverage without an n by n hat matrix."""
    x, y = frame.predictor.to_numpy(float), frame.outcome.to_numpy(float)
    design = np.column_stack((np.ones_like(x), x))
    n, terms = design.shape
    if n <= terms or np.linalg.matrix_rank(np.column_stack((design, y))) < terms + 1:
        raise SpecError("regression requires varying predictors and nonzero residual variance")
    q, _ = np.linalg.qr(design)
    leverage = (q**2).sum(axis=1)
    if np.isclose(leverage, 1, atol=0, rtol=np.finfo(float).eps * n).any():
        raise SpecError("unit leverage prevents residual studentization")
    fitted = q @ (q.T @ y)
    residual = y - fitted
    mse = residual @ residual / (n - terms)
    studentized = residual / np.sqrt(mse * (1 - leverage))
    cook = studentized**2 * leverage / (terms * (1 - leverage))
    records = pd.DataFrame({
        "part": "residual", "x": x, "y": y, "fitted": fitted, "residual": residual,
        "studentized": studentized, "leverage": leverage, "cook": cook,
        "panel_x": fitted, "panel_y": residual,
    })
    return pd.concat([
        records,
        pd.DataFrame({"part": "qq", "panel_x": stats.norm.ppf((np.arange(n) + .5) / n),
                      "panel_y": np.sort(studentized)}),
        pd.DataFrame({"part": "scale", "panel_x": fitted, "panel_y": np.sqrt(abs(studentized))}),
        pd.DataFrame({"part": "cook", "panel_x": leverage, "panel_y": cook}),
        _histogram(residual),
        pd.DataFrame({"part": "observed", "panel_x": fitted, "panel_y": y}),
    ], ignore_index=True)


def rootogram(frame, family, max_bins):
    """Group wide supports before counting, retaining empty ranges on the same scale."""
    counts = frame["count"].to_numpy(float)
    if (not len(counts) or not np.isfinite(counts).all() or (counts % 1 != 0).any()
            or counts.min() < 0 or not np.ptp(counts)):
        raise SpecError("rootogram needs varying nonnegative integer counts")
    mu = counts.mean()
    if family == "poisson":
        model = stats.poisson(mu)
    elif family == "negative_binomial":
        variance = counts.var(ddof=1)
        if variance <= mu:
            raise SpecError("negative binomial moment fit requires sample variance above the mean")
        model = stats.nbinom(mu**2 / (variance - mu), mu / variance)
    else:
        raise SpecError(f"unsupported count distribution {family}")
    width = int(counts.max()) // max_bins + 1
    bins = np.fromiter((int(value) // width for value in counts), dtype=int, count=len(counts))
    observed = np.bincount(bins)
    if width == 1:
        centers = np.arange(len(observed))
        mass = model.pmf(centers)
    else:
        # P(a <= X < b) = F(b-1) - F(a-1). Use survival differences in the upper tail.
        ends = np.arange(len(observed) + 1, dtype=float) * width - 1
        cdf, sf = model.cdf(ends), model.sf(ends)
        mass = np.where(cdf[:-1] > sf[:-1], -np.diff(sf), np.diff(cdf))
        centers = ends[1:] - (width - 1) / 2
    expected = len(counts) * mass
    return pd.DataFrame({"count": centers, "observed": observed, "expected": expected,
                         "root_observed": np.sqrt(observed), "root_expected": np.sqrt(expected),
                         "bin_width": width})


def estimation(frame, level, seed, repetitions):
    """Resample units, never individual visits. Memory is linear in units plus replicates."""
    delta = (frame.paired_measurement - frame.outcome).to_numpy(float)
    if not frame.unit_id.is_unique or not len(delta) or not np.ptp(delta):
        raise SpecError("paired estimation needs unique units and varying changes")
    rng = np.random.default_rng(seed)
    draws = np.fromiter((rng.choice(delta, len(delta)).mean() for _ in range(repetitions)),
                        dtype=float, count=repetitions)
    lower, upper = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    raw = pd.concat([pd.DataFrame({"part": "raw", "unit": frame.unit_id.astype(str),
                                   "group": group, "value": values})
                     for group, values in (("Before", frame.outcome), ("After", frame.paired_measurement))])
    means = raw.groupby("group", sort=False, as_index=False).value.mean()
    return pd.concat([
        raw, means.assign(part="mean"),
        pd.DataFrame({"part": "bootstrap", "group": "After", "value": draws}),
        pd.DataFrame([{"part": "estimate", "group": "After", "value": delta.mean(),
                       "lower": lower, "upper": upper, "level": level}]),
    ], ignore_index=True)


def critical_difference(frame, level):
    """Friedman ranks within blocks and the infinite-df Nemenyi critical difference."""
    samples = frame[["outcome", "paired_measurement", "reference"]].to_numpy(float)
    n, k = samples.shape
    if not frame.unit_id.is_unique or n < 2 or not np.ptp(samples, axis=1).any():
        raise SpecError("Friedman comparison needs repeated independent blocks with treatment contrasts")
    test = stats.friedmanchisquare(*samples.T)
    ranks = stats.rankdata(samples, axis=1).mean(axis=0)
    q = stats.studentized_range.ppf(level, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    return pd.concat([
        pd.DataFrame({"treatment": label, "block": frame.unit_id.astype(str), "value": values,
                      "rank": rank, "cd": cd, "clique_right": ranks[ranks <= rank + cd].max(),
                      "friedman": test.statistic, "p": test.pvalue})
        for label, values, rank in zip(("Before", "After", "Alternative"), samples.T, ranks)
    ], ignore_index=True)


def gradient(frame, strips):
    """Equal-mass quantile bins. For ties combine coincident edges before computing density."""
    parts = []
    for label, rows in frame.groupby("group", sort=False, observed=True):
        sample = rows.outcome.to_numpy(float)
        p = np.linspace(0, 1, strips + 1)
        edges, starts, counts = np.unique(np.quantile(sample, p), return_index=True, return_counts=True)
        if len(edges) < 2:
            raise SpecError("gradient intervals require varying observations per group")
        # Average quantile levels at tied edges and retain all mass at the endpoints.
        p = np.add.reduceat(p, starts) / counts
        p[0], p[-1] = 0, 1
        density = np.diff(p) / np.diff(edges)
        parts.append(pd.DataFrame({"label": label, "value": np.median(sample),
                                   "lower": edges[:-1], "upper": edges[1:],
                                   "density": density / density.max()}))
    return pd.concat(parts, ignore_index=True)


def functional(frame, fraction, fence):
    """Modified band depth on a shared grid. Count inclusive bands using tie-aware ranks."""
    n, points = frame.series.nunique(), frame.predictor.nunique()
    if (n < 3 or points < 2 or n * points != len(frame)
            or frame.duplicated(["series", "predictor"]).any()):
        raise SpecError("functional boxplot requires at least three curves on a complete common grid")
    curves = frame.pivot(index="series", columns="predictor", values="outcome")
    y = curves.to_numpy(float)
    if not np.ptp(y, axis=0).any():
        raise SpecError("functional boxplot requires distinct curves")
    below = stats.rankdata(y, axis=0, method="min") - 1
    above = n - stats.rankdata(y, axis=0, method="max")
    # Each of the n choose 2 bands contains the point unless both ends lie strictly to one side.
    depth = 1 - (below * (below - 1) + above * (above - 1)).mean(axis=1) / (n * (n - 1))
    order = np.argsort(-depth, kind="stable")
    central = y[order[:int(np.ceil(n * fraction))]]
    low, high = central.min(axis=0), central.max(axis=0)
    reach = fence * (high - low)
    outlier = ((y < low - reach) | (y > high + reach)).any(axis=1)
    retained = y[~outlier]
    bounds = pd.DataFrame({"x": curves.columns, "median": y[order[0]],
                           "central_low": low, "central_high": high, "fraction": fraction,
                           "outer_low": retained.min(axis=0), "outer_high": retained.max(axis=0)})
    raw = frame[["series", "predictor", "outcome"]].rename(
        columns={"series": "curve", "predictor": "x", "outcome": "y"})
    info = pd.DataFrame({"curve": curves.index, "depth": depth, "outlier": np.where(outlier, "yes", "no")})
    return raw.merge(bounds, on="x").merge(info, on="curve").sort_values(["curve", "x"], ignore_index=True)
