"""Explicit time-series and intervention studies (MTH-229 through MTH-232)."""

from itertools import product

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.stattools import acf, ccf, pacf

from ...specs import SpecError
from ..base import MethodOutput, MethodTask
from .diagnostic_studies import _fact


def _data(task):
    columns = task.data.domain_columns
    data = pd.DataFrame({role: task.data.frame[names[0]] for role, names in columns.items() if role != "feature"})
    if "time" in columns:
        data = data.sort_values("time")
        axis = data.time
        if len(axis) < 2 or not axis.is_unique:
            raise SpecError("Time points must be distinct")
        steps = np.diff(axis.astype("int64") if pd.api.types.is_datetime64_any_dtype(axis) else axis)
        if not np.allclose(steps, steps[0], atol=0):
            raise SpecError("Time points must be evenly spaced")
    return data


def _rms(values):
    return np.sqrt(np.mean(np.square(values)))


def _lags(task, values):
    config = task.limit("inference.d5_dependence")
    if len(values) < config["min_points"] or not np.ptp(values):
        raise SpecError("Lag diagnostics require a longer, varying series")
    return config["lags"], task.limit("time_series.acf_z") / np.sqrt(len(values))


def ts_dependence(task: MethodTask) -> MethodOutput:
    data = _data(task)
    y = data.outcome.to_numpy(float)
    x = data.reference.to_numpy(float)
    lags, band = _lags(task, y)
    short, long = sorted(task.data.inputs.domain_params["periods"])
    if short <= 1 or short == long or long * task.limit("time_series.min_cycles") >= len(y):
        raise SpecError("MSTL needs two different seasonal periods with more than two cycles each")
    if not np.ptp(x):
        raise SpecError("Cross-correlation needs a varying reference")
    parts = MSTL(y, periods=(short, long)).fit()
    components = pd.DataFrame(dict(time=data.time.to_numpy(), value=y, trend=parts.trend,
                                   seasonal_short=parts.seasonal[:, 0], seasonal_long=parts.seasonal[:, 1],
                                   remainder=parts.resid, period_short=short, period_long=long))
    # Positive k compares the outcome at t with the reference at t-k.
    positive = ccf(y, x, adjusted=False, nlags=lags + 1)
    negative = ccf(x, y, adjusted=False, nlags=lags + 1)
    cross = np.r_[negative[:0:-1], positive]
    peak = np.argmax(abs(cross))
    serial = acf(y, nlags=lags)
    partial = pacf(y, nlags=lags, method="ywm")
    tables = dict(multi_season=components,
                  serial_acf=pd.DataFrame(dict(lag=np.arange(lags + 1), correlation=serial, band=band)),
                  partial_acf=pd.DataFrame(dict(lag=np.arange(lags + 1), correlation=partial, band=band)),
                  cross_lead=pd.DataFrame(dict(lag=np.arange(-lags, lags + 1), correlation=cross, band=band)))
    facts = [
        _fact(task, "multi_season", _rms(parts.resid), unit=task.measure.unit, params=dict(periods=[short, long])),
        _fact(task, "serial_acf", serial[1], params=dict(band=band)),
        _fact(task, "partial_acf", partial[1], params=dict(band=band, method="Yule-Walker, biased covariance")),
        _fact(task, "cross_lead", cross[peak], params=dict(lag=int(peak - lags), band=band)),
    ]
    return MethodOutput(facts, tables, stats=dict(strong_lag=bool(abs(serial[1]) > band)))


def _single_change(y, minimum):
    """Exact scan of all admissible splits against a constant-mean null.

    The second mean and unknown break date cost two log(n) terms in BIC.
    Center before taking prefix sums to keep large intercepts out of the SSE.
    """
    n = len(y)
    candidates = np.arange(minimum, n - minimum + 1)
    centered = y - y.mean()
    total = centered @ centered
    if not total:
        return n, 0.0
    left = np.cumsum(centered)[candidates - 1]
    explained = np.square(left) * n / (candidates * (n - candidates))
    best = int(candidates[np.argmax(explained)])
    error = sum(np.square(part - part.mean()).sum() for part in (y[:best], y[best:]))
    # Exact piecewise constants reach the floating point resolution of this sample.
    gain = -n * np.log(max(error / total, np.finfo(float).eps)) - 2 * np.log(n)
    return (best if gain > 0 else n), gain


def ts_breaks(task: MethodTask) -> MethodOutput:
    data = _data(task)
    if (data.se <= 0).any():
        raise SpecError("Predictive standard deviations must be positive")
    time = data.time.to_numpy()
    y = data.outcome.to_numpy(float)
    error = y - data.reference.to_numpy()
    residual = error / data.se.to_numpy()
    lags, band = _lags(task, residual)
    settings = task.limit("inference.d5_breaks")
    split, gain = _single_change(y, settings["min_segment"])
    post = np.arange(len(y)) >= split
    means = np.where(post, y[post].mean() if post.any() else y.mean(), y[~post].mean())
    change = pd.DataFrame(dict(x=time, y=y, post=post.astype(int), segment_fit=means, bic_gain=gain))

    pit = stats.norm.cdf(residual)
    density, edges = np.histogram(residual, bins="sturges", density=True)
    center = (edges[1:] + edges[:-1]) / 2
    theoretical, ordered = stats.probplot(residual, fit=False)
    checks = pd.DataFrame(dict(time=time, residual=residual, lag=pd.Series(np.arange(1, lags + 1)),
                               correlation=pd.Series(acf(residual, nlags=lags)[1:]), band=band,
                               bin_center=pd.Series(center), bin_width=np.diff(edges)[0],
                               density=pd.Series(density), normal_density=pd.Series(stats.norm.pdf(center)),
                               theoretical=theoretical, ordered=ordered, pit=pit), index=np.arange(len(y)))
    levels = np.array(settings["levels"])
    coverage = np.array([np.mean(abs(residual) <= stats.norm.ppf((1 + level) / 2)) for level in levels])
    gap = coverage - levels
    calibration = pd.DataFrame(dict(predicted=levels, observed=coverage, gap=gap))
    facts = [
        _fact(task, "mean_break", means[-1] - means[0], unit=task.measure.unit,
              params=dict(method="Single mean shift, BIC", bic_gain=gain, pre_count=split)),
        _fact(task, "error_checks", _rms(error), unit=task.measure.unit),
        _fact(task, "coverage_check", abs(gap).max(), params=dict(nominal=levels[np.argmax(abs(gap))])),
    ]
    return MethodOutput(facts, dict(mean_break=change, error_checks=checks, coverage_check=calibration),
                        stats=dict(undercoverage=bool(gap[-1] < 0)))


def _synthetic(y, controls, pre, tolerance):
    """Least squares on the simplex. The pre-period alone determines the weights."""
    x = controls[:pre]
    target = y[:pre]
    size = x.shape[1]
    # Center each row on its target. The sum constraint leaves the residual unchanged.
    gram = (x - target[:, None]).T @ (x - target[:, None]) / pre
    fit = minimize(lambda w: w @ gram @ w, np.full(size, 1 / size), jac=lambda w: 2 * gram @ w,
                   method="SLSQP", bounds=[(0, 1)] * size,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(size)},
                   options={"ftol": tolerance})
    if not fit.success:
        raise SpecError(f"Synthetic control fit failed: {fit.message}")
    return controls @ fit.x, fit.x


def _placebos(time, post, panel, names, split, settings):
    trajectories, excluded = [], []
    treated = "Treated"
    while treated in names:
        treated += " unit"
    for i, name in enumerate([treated, *names]):
        synthetic, weights = _synthetic(panel[:, i], np.delete(panel, i, axis=1),
                                        split, settings["optimizer_tolerance"])
        gap = panel[:, i] - synthetic
        pre = _rms(gap[:split])
        if i == 0:
            path = pd.DataFrame(dict(x=time, y=panel[:, 0], y2=synthetic, post=post))
            path = pd.concat([path, pd.DataFrame(dict(donor=names, weight=weights))], axis=1)
            limit = settings["fit_ratio_limit"] * pre
        elif pre > limit:
            excluded.append(name)
            continue
        if not pre:
            raise SpecError("The placebo RMS ratio is undefined for an exact pre-treatment fit")
        ratio = _rms(gap[split:]) / pre
        trajectories.append(pd.DataFrame(dict(x=time, y=gap, series=name, post=post, pre_rms=pre, ratio=ratio)))
    if len(trajectories) == 1:
        raise SpecError("No placebo passed the pre-treatment fit rule")
    return path, pd.concat(trajectories, ignore_index=True), excluded


def _impact(path, split, confidence):
    """Structural local level for the gap, conditional on the pre-fitted synthetic control.

    Pre-period estimates are smoothed in-sample. Future baseline uncertainty includes
    the common last state, shared random-walk innovations and independent noise.
    """
    actual, synthetic = path.y.to_numpy(), path.y2.to_numpy()
    gap = (actual - synthetic)[:split]
    model = UnobservedComponents(gap, level="local level").fit(disp=False)
    if not model.mle_retvals["converged"]:
        raise SpecError("The structural local level could not be estimated")
    noise, drift = model.params
    state = model.smoothed_state[0]
    variance = model.smoothed_state_cov[0, 0]
    h = np.arange(1, len(actual) - split + 1, dtype=float)
    baseline = synthetic + np.r_[state, np.full(len(h), state[-1])]
    z = stats.norm.ppf((1 + confidence) / 2)
    radius = z * np.sqrt(noise + np.r_[variance, variance[-1] + drift * h])
    effect = actual - baseline
    cumulative = np.r_[np.full(split, np.nan), effect[split:].cumsum()]
    total_var = h * noise + h**2 * variance[-1] + drift * np.cumsum(h**2)
    total_radius = np.r_[np.full(split, np.nan), z * np.sqrt(total_var)]
    return pd.DataFrame(dict(time=path.x, observed=actual, counterfactual=baseline,
                             lower=baseline - radius, upper=baseline + radius, post=path.post,
                             effect=effect, effect_lower=effect - radius, effect_upper=effect + radius,
                             cumulative=cumulative, cumulative_lower=cumulative - total_radius,
                             cumulative_upper=cumulative + total_radius))


def causal_panel(task: MethodTask) -> MethodOutput:
    data = _data(task)
    settings = task.limit("inference.d5_panel")
    flags = data.post
    split = int((flags == 0).sum())
    if not flags.isin([0, 1]).all() or not flags.is_monotonic_increasing or min(split, len(data) - split) < settings["min_segment"]:
        raise SpecError("The intervention needs consecutive pre and post observations of sufficient length")
    names = task.data.features
    if len(names) < 2:
        raise SpecError("Supply multiple donor series")
    donors = task.data.frame.loc[data.index, names].to_numpy(float)
    time, y, post = data.time.to_numpy(), data.outcome.to_numpy(float), flags.to_numpy(int)
    control = donors.mean(axis=1)
    raw = pd.concat([pd.DataFrame(dict(x=time, y=series, series=name, post=post))
                     for series, name in [(y, "Treated"), (control, "Control")]], ignore_index=True)
    diff = y - control
    did = diff[split:].mean() - diff[:split].mean()
    path, placebos, excluded = _placebos(time, post, np.column_stack([y, donors]), names, split, settings)
    ratios = placebos.drop_duplicates("series").ratio
    probability = (ratios >= ratios.iat[0]).mean()
    prefit = placebos.pre_rms.iat[0]
    confidence = task.limit("confidence_level")
    impact = _impact(path.iloc[:len(time)], split, confidence)
    # Separate intercepts at the first post period give the immediate jump.
    t = np.arange(len(data)) - split
    before = np.polyfit(t[:split], y[:split], 1)
    after = np.polyfit(t[split:], y[split:], 1)
    baseline = np.polyval(before, t)
    interrupted = pd.DataFrame(dict(x=time, y=y, post=post,
                                    segment_fit=np.where(post, np.polyval(after, t), baseline),
                                    counterfactual=np.where(post, baseline, np.nan)))
    unit = task.measure.unit
    facts = [
        _fact(task, "raw_trends", did, unit=unit),
        _fact(task, "synthetic_path", prefit, unit=unit, params=dict(donors=names)),
        _fact(task, "placebo_gap", probability, digits="p_value",
              params=dict(fit_ratio_limit=settings["fit_ratio_limit"], excluded=excluded)),
        _fact(task, "impact_path", impact.cumulative.iat[-1], unit=unit,
              ci=(impact.cumulative_lower.iat[-1], impact.cumulative_upper.iat[-1]),
              ci_level=confidence, ci_kind="prediction", params=dict(model="local level on synthetic-control gaps")),
        _fact(task, "interrupted_fit", after[1] - before[1], unit=unit),
    ]
    tables = dict(raw_trends=raw, synthetic_path=path, placebo_gap=placebos,
                  impact_path=impact, interrupted_fit=interrupted)
    return MethodOutput(facts, tables, stats=dict(poor_prefit=bool(prefit >= y[:split].std())))


def _density(values, cutoff, config, confidence):
    """Cutoff-aligned bins and triangular local linear density on each side.

    McCrary's boundary variance uses the squared equivalent kernel integral
    24/5. For points away from the boundary use the discrete bin weights.
    """
    n = len(values)
    distance = values - cutoff
    sd = values.std(ddof=1)
    if not (distance.min() < 0 < distance.max()):
        raise SpecError("The running variable must span the cutoff")
    width = config["bin_factor"] * sd / np.sqrt(n)
    bandwidth = config["bandwidth_factor"] * sd * n ** (-1 / 5)
    critical = stats.norm.ppf((1 + confidence) / 2)
    rows, limits = [], []
    for side, sign, mask in [("left", -1, distance < 0), ("right", 1, distance >= 0)]:
        d = distance[mask] * sign
        if np.sum(d < bandwidth) < 2:
            raise SpecError("Too few observations near the cutoff for a density estimate")
        counts = np.bincount(np.floor(d / width).astype(int), minlength=int(np.ceil(bandwidth / width)))
        centers = (np.arange(len(counts)) + 0.5) * width
        density = counts / (n * width)
        for point in np.r_[0, centers]:
            relative = (centers - point) / bandwidth
            weights = np.maximum(1 - np.abs(relative), 0)
            design = np.vstack([np.ones_like(relative), relative])
            if np.count_nonzero(weights) < 2:
                raise SpecError("Insufficient bins for a local linear fit")
            kernel = np.linalg.solve((design * weights) @ design.T, design * weights)[0]
            estimate = kernel @ density
            if point == 0:
                if estimate <= 0:
                    raise SpecError("The estimated density at the cutoff must be positive")
                limits.append(estimate)
                variance = (24 / 5) * estimate / (n * bandwidth)
            else:
                variance = (kernel**2 @ density) / (n * width)
            radius = critical * np.sqrt(variance)
            rows.append(dict(fit_x=cutoff + sign * point, fit_density=max(0, estimate),
                             fit_lower=max(0, estimate - radius), fit_upper=max(0, estimate + radius), fit_side=side))
    jump = np.log(limits[1] / limits[0])
    se = np.sqrt((24 / 5) * sum(1 / d for d in limits) / (n * bandwidth))
    z = jump / se
    table = pd.concat([pd.DataFrame(dict(value=values, cutoff=cutoff, bin_width=width)),
                       pd.DataFrame(rows).sort_values("fit_x", kind="stable").reset_index(drop=True)], axis=1)
    return table.assign(jump=jump, z=z, p=2 * stats.norm.sf(abs(z))), bandwidth


def _qini(data):
    ordered = data.sort_values("score", ascending=False, kind="stable")
    t = ordered.treatment.to_numpy(float)
    y = ordered.outcome.to_numpy(float)
    count = t.cumsum()
    controls = (1 - t).cumsum()
    scaling = np.divide(count, controls, out=np.zeros_like(count), where=controls > 0)
    increment = (y * t).cumsum() - (y * (1 - t)).cumsum() * scaling
    # A threshold includes all rows with the same score, in any order.
    ends = ~ordered.score.duplicated(keep="last").to_numpy()
    share = np.r_[0, np.flatnonzero(ends) + 1] / len(y)
    gain = np.r_[0, increment[ends]]
    random = share * gain[-1]
    area = np.trapezoid(gain - random, share)
    table = pd.DataFrame(dict(score=np.r_[np.nan, ordered.score], label=np.r_[np.nan, y],
                              treatment=np.r_[np.nan, t]))
    table.loc[np.r_[True, ends], ["share", "gain", "random"]] = np.column_stack([share, gain, random])
    return table.assign(qini=area)


def _specifications(data, confidence):
    rows = []
    for index, flags in enumerate(product((0, 1), repeat=3), start=1):
        variables = [data.treatment, np.ones(len(data))]
        variables.extend(column for flag, column in zip(flags, [data.reference, data.predictor, data.score]) if flag)
        x = np.column_stack(variables)
        if len(x) <= x.shape[1] or np.linalg.matrix_rank(x) != x.shape[1]:
            raise SpecError("Each treatment specification needs independent predictors and residual degrees of freedom")
        fit = OLS(data.outcome.to_numpy(), x).fit(cov_type="HC1")
        low, high = fit.conf_int(alpha=1 - confidence)[0]
        rows.append(dict(specification=f"Model {index}", estimate=fit.params[0], lower=low, upper=high,
                         choice_baseline=flags[0], choice_predictor=flags[1], choice_score=flags[2],
                         main=int(flags == (1, 1, 0))))
    return pd.DataFrame(rows).sort_values("estimate", kind="stable").reset_index(drop=True)


def causal_robust(task: MethodTask) -> MethodOutput:
    data = _data(task)
    if set(data.treatment) != {0, 1} or set(data.outcome) != {0, 1}:
        raise SpecError("Uplift requires both treatment arms and binary outcomes")
    cutoff = task.data.inputs.domain_params["cutoff"]
    confidence = task.limit("confidence_level")
    density, bandwidth = _density(data.running_var.to_numpy(float), cutoff,
                                  task.limit("inference.d5_robust"), confidence)
    gain = _qini(data)
    models = _specifications(data, confidence)
    main = models[models.main == 1].iloc[0]
    facts = [
        _fact(task, "cutoff_density", density.jump.iat[0],
              params=dict(cutoff=cutoff, bandwidth=bandwidth, z=density.z.iat[0], p=density.p.iat[0])),
        _fact(task, "targeting_gain", gain.qini.iat[0], params=dict(order="descending score")),
        _fact(task, "model_choices", main.estimate, digits="probability", ci=(main.lower, main.upper), ci_level=confidence,
              ci_kind="confidence", params=dict(covariance="HC1", specification=main.specification)),
    ]
    tables = dict(cutoff_density=density, targeting_gain=gain, model_choices=models)
    return MethodOutput(facts, tables, assumptions=["Each row represents an independent observation."],
                        stats=dict(density_jump=bool(density.p.iat[0] < task.limit("significance_level"))))
