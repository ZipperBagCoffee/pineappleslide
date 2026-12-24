"""Table K. Group comparisons and a pooled Gaussian regression with known noise."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask


def _group_intervals(groups, sigma, z, inner_z):
    """Moment estimate of between-group variance, accounting for unequal sample sizes."""
    summary = groups.agg(["mean", "size"])
    if len(summary) < 2:
        raise SpecError("Estimating between-group variation requires at least two groups")
    means = summary["mean"].to_numpy(float)
    variance = sigma**2 / summary["size"].to_numpy(float)
    margin, inner = z * np.sqrt(variance), inner_z * np.sqrt(variance)
    raw = pd.DataFrame(dict(category=summary.index, estimate=means, lower=means - margin,
                            upper=means + margin, lower2=means - inner, upper2=means + inner))

    # E[sample variance of group means] = between variance + average sampling variance.
    between = max(0.0, means.var(ddof=1) - variance.mean())
    precision = 1 / (between + variance)
    centre = np.average(means, weights=precision)
    weight = between * precision
    estimate = centre + weight * (means - centre)
    # Integrate over the common mean under a flat hyperprior, treating between as fixed.
    margin = z * np.sqrt(weight * variance + (1 - weight)**2 / precision.sum())
    pooled = pd.DataFrame(dict(category=summary.index, estimate=estimate,
                               lower=estimate - margin, upper=estimate + margin))
    return raw, pooled.sort_values("estimate", ascending=False, ignore_index=True), between, centre


def uncertainty(task: MethodTask) -> MethodOutput:
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    data = task.data.frame[list(columns)].rename(columns=columns)
    x, y = data.predictor.to_numpy(float), data.outcome.to_numpy(float)
    if np.ptp(x) == 0:
        raise SpecError("The uncertainty study needs a predictor with variation")
    params = task.data.inputs.domain_params
    sigma, prior_mean, prior_sd = params["sigma"], params["prior_mean"], params["prior_sd"]
    level, inner = task.limit("confidence_level"), task.limit("inference.inner")
    z = norm.ppf((1 + level) / 2)
    raw, pooled, between, centre = _group_intervals(
        data.groupby("group", observed=True).outcome, sigma, z, norm.ppf((1 + inner) / 2))

    # Centering makes the intercept and slope independent. Normal prior on the
    # mean at average x, flat prior on the slope, known observation variance.
    n, dx = len(y), x - x.mean()
    post_var = 1 / (1 / prior_sd**2 + n / sigma**2)
    post_mean = post_var * (prior_mean / prior_sd**2 + y.sum() / sigma**2)
    slope, slope_var = dx @ (y - y.mean()) / (dx @ dx), sigma**2 / (dx @ dx)
    grid = np.linspace(x.min(), x.max(), task.limit("inference.grid"))
    offset = grid - x.mean()
    fitted = post_mean + slope * offset
    margin = z * np.sqrt(post_var + slope_var * offset**2)
    band = pd.DataFrame(dict(x=grid, y=fitted, lower=fitted - margin, upper=fitted + margin))

    seed = task.limit("random_seed")
    rng = np.random.default_rng(seed)
    draws, paths = task.limit("inference.draws"), task.limit("inference.paths")
    panels, replicates = task.limit("inference.panels"), task.limit("inference.replicates")
    post_sd = np.sqrt(post_var)
    prior = pd.DataFrame(dict(value=np.r_[rng.normal(prior_mean, prior_sd, draws),
                                         rng.normal(post_mean, post_sd, draws)],
                              group=np.repeat(["Prior", "Posterior"], draws)))
    intercepts = rng.normal(post_mean, post_sd, paths)
    slopes = rng.normal(slope, np.sqrt(slope_var), paths)
    lines = intercepts[:, None] + slopes[:, None] * offset
    samples = pd.DataFrame(dict(x=np.tile(grid, paths), y=lines.ravel(),
                                series=np.repeat(np.arange(1, paths + 1), len(grid))))
    # Keep the editable workbook's centre line on the same grid as the paths.
    samples["path_mean"] = np.tile(lines.mean(axis=0), paths)
    frames = samples.iloc[:panels * len(grid)].rename(columns={"series": "draw"})[["draw", "x", "y"]]

    # Each replicated dataset shares a single posterior coefficient pair across its rows.
    replicas = rng.normal(post_mean, post_sd, (replicates, 1)) + rng.normal(
        slope, np.sqrt(slope_var), (replicates, 1)) * dx
    replicas += rng.normal(0, sigma, replicas.shape)
    tail = np.mean(replicas.mean(axis=1) >= y.mean())
    check = pd.DataFrame(dict(value=np.r_[y, replicas.ravel()],
                              draw=np.repeat(np.arange(replicates + 1), n),
                              group=np.repeat(["Observed", "Replicated"], [n, replicates * n])))

    # Use a common noise-based Scott bandwidth when a constant observed
    # sample has no empirical scale. The simulated values stay untouched.
    predictive = dict(replicates=replicates, observed_mean=y.mean())
    if np.ptp(y) == 0:
        predictive["bandwidth"] = sigma * n ** (-1 / 5)

    def leaders(table):
        tied = table.loc[table.estimate == table.estimate.max(), "category"]
        return [("group", " / ".join(map(str, tied)))]

    best = raw.loc[raw.estimate.idxmax()]
    top = pooled.iloc[0]
    model = dict(**params, seed=seed, predictor=task.data.domain_columns["predictor"][0],
                 predictor_mean=x.mean(), slope=slope, slope_variance=slope_var,
                 posterior_mean=post_mean, posterior_sd=post_sd)
    credible = dict(ci_level=level, ci_kind="credible", unit=task.measure.unit, decimals=2, n=n)
    facts = [
        FactDraft("graded_means", "F01", "Highest raw group mean", best.estimate, unit=task.measure.unit,
                  focus=leaders(raw), decimals=2, n=int((data.group == best.category).sum()),
                  ci=(best.lower, best.upper),
                  ci_level=level, ci_kind="confidence", params=dict(sigma=sigma, inner_level=inner)),
        FactDraft("mean_band", "F01", "Fitted mean at maximum predictor", fitted[-1],
                  ci=(band.lower.iat[-1], band.upper.iat[-1]), params=dict(model, x=grid[-1]), **credible),
        FactDraft("hop_frames", "F01", "Number of simulated panels", panels, decimals=0, n=n, params=model.copy()),
        FactDraft("sample_paths", "F01", "Number of fitted paths", paths, decimals=0, n=n, params=model.copy()),
        FactDraft("pooled_means", "F01", "Highest pooled group estimate", top.estimate,
                  focus=leaders(pooled), ci=(top.lower, top.upper),
                  params=dict(sigma=sigma, between_variance=between,
                              grand_mean=centre), **credible),
        FactDraft("prior_update", "F01", "Posterior mean of the outcome", post_mean,
                  ci=(post_mean - z * post_sd, post_mean + z * post_sd), params=dict(model, draws=draws), **credible),
        FactDraft("predictive_check", "F01", "Predictive tail probability for the sample mean", tail,
                  decimals=3, n=n, params=dict(model, **predictive)),
    ]
    tables = dict(graded_means=raw, mean_band=band, hop_frames=frames, sample_paths=samples,
                  pooled_means=pooled, prior_update=prior, predictive_check=check)
    return MethodOutput(facts, tables, stats={"complete_pooling": bool(between == 0)})
