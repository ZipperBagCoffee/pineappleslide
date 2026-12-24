"""Explicit two-arm and continuous-dose designs. Each row is an independent observation, including
the repeated cross sections in the two difference-in-differences estimators.
"""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.discrete.discrete_model import Logit
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools.tools import add_constant

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable


def _interval(task, estimate, se):
    half = norm.ppf((1 + task.limit("confidence_level")) / 2) * se
    return estimate - half, estimate + half


def _result(task, definition, estimate, ci, n, tables, params, *, stats=None, credible=False):
    if not np.isfinite([estimate, *ci]).all():
        raise NotApplicable("The estimate or its interval is not finite.")
    fact = FactDraft(key="difference", type="F02", definition=f"{definition} in {task.measure.field}",
                     number=estimate, unit="pp" if credible else task.measure.unit, decimals=3,
                     n=n, ci=tuple(ci), ci_level=task.limit("confidence_level"),
                     ci_kind="credible" if credible else "confidence", params=params,
                     headline=True, compares_groups=True, null_value=0, scale="difference")
    return MethodOutput(facts=[fact], tables=tables, stats=stats or {},
                        assumptions=["Each row represents an independent observation."])


def bayesian_ab(task: MethodTask) -> MethodOutput:
    data, outcome = task.data, task.measure.field
    frame = task.complete(outcome, data.treatment)
    a = data.inputs.prior_alpha or task.limit("causal.prior_alpha")
    b = data.inputs.prior_beta or task.limit("causal.prior_beta")
    draws, seed = task.limit("causal.draws"), task.limit("random_seed")
    rng = np.random.default_rng(seed)
    posteriors, means, samples = [], [], []
    for arm in (0, 1):
        y = frame.loc[frame[data.treatment] == arm, outcome]
        if y.empty:
            raise NotApplicable("Bayesian comparison needs complete observations in both arms.")
        successes = int(y.sum())
        alpha, beta = a + successes, b + (len(y) - successes)
        posteriors.append(dict(arm=arm, n=len(y), successes=successes, alpha=alpha, beta=beta))
        means.append(alpha / (alpha + beta))
        samples.append(rng.beta(alpha, beta, draws))
    diff = (samples[1] - samples[0]) * 100
    benefit = -diff if task.measure.lower_is_better else diff
    win = np.mean(benefit > 0)
    tail = (1 - task.limit("confidence_level")) / 2
    dots = task.limit("causal.dots")
    table = pd.DataFrame({"value": np.quantile(diff, (np.arange(dots) + .5) / dots), "win_pct": win * 100})
    params = dict(model="Beta-Binomial", prior_alpha=a, prior_beta=b, posterior=posteriors,
                  seed=seed, draws=draws, chance_to_win=win, lower_is_better=task.measure.lower_is_better,
                  expected_loss_pp=np.maximum(-benefit, 0).mean(), contrast="treatment minus control")
    return _result(task, "Posterior difference", (means[1] - means[0]) * 100,
                   np.quantile(diff, [tail, 1 - tail]), len(frame), {"posterior_dots": table}, params,
                   credible=True)


def did(task: MethodTask) -> MethodOutput:
    return _event_study(task, staggered=False)


def staggered_did(task: MethodTask) -> MethodOutput:
    return _event_study(task, staggered=True)


def _event_study(task, staggered):
    """Contrast cohort-period means with never-treated means. Combine coefficients
    before computing variance so shared baselines and controls are counted once.
    """
    data, y = task.data, task.measure.field
    frame = task.complete(y, data.treatment, data.period)
    treated = frame[data.treatment] == 1
    if staggered:
        missing = treated & frame[data.cohort_time].isna()
        task.exclusions["missing treated cohort"] = int(missing.sum())
        frame = frame.loc[~missing]
        treated = treated.loc[frame.index]
        start = frame[data.cohort_time]
    else:
        start = pd.Series(data.inputs.treatment_time, index=frame.index)
    cohorts = sorted(start[treated].unique())
    if not cohorts or (staggered and len(cohorts) < 2) or treated.all():
        raise NotApplicable("The design needs treated cohorts and a never-treated comparison group.")

    # None denotes never treated, even if the supplied cohort column contains a control code.
    cells = {}
    for (arm, cohort, period), group in frame.groupby(
            [treated, start.where(treated, 0), frame[data.period]])[y]:
        if len(group) < 2:
            raise NotApplicable("Each cohort-period cell needs replication to estimate its variance.")
        cells[cohort if arm else None, period] = (group.mean(), group.var() / len(group), len(group))

    def contrast(parts):
        total = sum(weight for weight, _ in parts)
        weights = defaultdict(float)
        for weight, terms in parts:
            for key, sign in terms:
                weights[key] += sign * weight / total
        estimate = sum(w * cells[k][0] for k, w in weights.items())
        se = np.sqrt(sum(w ** 2 * cells[k][1] for k, w in weights.items()))
        return estimate, *_interval(task, estimate, se)

    by_event, post, detail = defaultdict(list), [], []
    periods = sorted(frame[data.period].unique())
    for g in cohorts:
        if g - 1 not in periods or g not in periods:
            raise NotApplicable("Each adoption needs its start period and the immediately preceding period.")
        if any((arm, t) not in cells for arm in (None, g) for t in periods):
            raise NotApplicable("Each observed period needs a comparison group and every treated cohort.")
        for t in periods:
            terms = [((g, t), 1), ((None, t), -1), ((g, g - 1), -1), ((None, g - 1), 1)]
            n = cells[g, t][2]
            by_event[t - g].append((n, terms))
            detail.append((g, t, n, *contrast([(n, terms)])))
            if t >= g:
                post.append((n, terms))
    rows = [(event, *contrast(parts), 0) for event, parts in sorted(by_event.items())]
    events = pd.DataFrame(rows, columns=["category", "estimate", "lower", "upper", "treatment"])
    leads = events[events.category < -1]
    flagged = bool(((leads.lower > 0) | (leads.upper < 0)).any()) if len(leads) else None
    tables = {"cohort_events" if staggered else "did_events": events,
              "cohort_time_att": pd.DataFrame(detail, columns=["cohort", "period", "n", "estimate", "lower", "upper"])}
    estimate, low, high = contrast(post)
    params = dict(estimand="ATT", control="never treated", reference_period=-1, cohorts=cohorts,
                  weighting="post-treatment cell counts", pretrend_flag=flagged,
                  inference="independent repeated cross sections", pre_periods=len(leads))
    return _result(task, "Difference in changes", estimate, (low, high), len(frame), tables, params,
                   stats={"lead_outside": flagged})


def rd(task: MethodTask) -> MethodOutput:
    data = task.data
    cutoff, bandwidth = data.inputs.cutoff, data.inputs.bandwidth
    frame = task.complete(data.running_var, task.measure.field)
    centered = frame[data.running_var].to_numpy(float) - cutoff
    # The triangular kernel assigns zero weight at the endpoints.
    keep = np.abs(centered) < bandwidth
    task.exclusions["outside open bandwidth"] = int((~keep).sum())
    x, y = centered[keep], frame[task.measure.field].to_numpy(float)[keep]
    bins, fits, counts = [], [], []
    width = bandwidth / task.limit("causal.bins_per_side")
    for side in (x < 0, x >= 0):
        z, response = x[side], y[side]
        if len(z) <= 2 or np.unique(z).size < 2:
            raise NotApplicable("Each side needs distinct scores and residual degrees of freedom.")
        model = WLS(response, add_constant(z), weights=1 - np.abs(z) / bandwidth).fit(cov_type="HC1")
        fits.append(model)
        counts.append(len(z))
        points = pd.DataFrame({"x": z, "y": response}).groupby(np.floor(z / width)).mean()
        points["fit"] = model.params[0] + model.params[1] * points.x
        points["x"] += cutoff
        points["cutoff"], points["slope"] = cutoff, model.params[1]
        bins.append(points)
    table = pd.concat(bins, ignore_index=True)
    quantiles = pd.qcut(x, q=2 * task.limit("causal.bins_per_side"), duplicates="drop")
    scatter = pd.DataFrame({"x": x, "y": y}).groupby(quantiles, observed=True).mean().reset_index(drop=True)
    scatter["fit"] = OLS(y, add_constant(x)).fit().predict(add_constant(scatter.x))
    scatter["x"] += cutoff
    jump = fits[1].params[0] - fits[0].params[0]
    se = np.hypot(fits[0].bse[0], fits[1].bse[0])
    params = dict(cutoff=cutoff, bandwidth=bandwidth, bandwidth_rule="user supplied", order=1,
                  kernel="triangular", inference="HC1", n_by_side=counts,
                  coefficients=[fit.params.tolist() for fit in fits], running_var=data.running_var)
    return _result(task, "Local jump", jump, _interval(task, jump, se), len(x),
                   {"rd_bins": table, "binscatter": scatter}, params)


def _sample(task):
    data, y = task.data, task.measure.field
    columns = [*data.covariates, data.treatment]
    frame = task.complete(y, *columns).sort_values(columns, kind="stable")
    w = frame[data.treatment].to_numpy(int)
    if np.bincount(w, minlength=2).min() < 2:
        raise NotApplicable("Each arm needs replication after exclusions.")
    return frame[data.covariates].to_numpy(float), w, frame[y].to_numpy(float)


def _propensity(x, w, test):
    scaler = StandardScaler().fit(x)
    design = add_constant(scaler.transform(x), has_constant="add")
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise NotApplicable("Logistic propensity requires independent covariate columns.")
    try:
        fit = Logit(w, design).fit(disp=False)
    except np.linalg.LinAlgError as exc:
        raise NotApplicable("Logistic propensity is unidentified. Check treatment overlap.") from exc
    if not fit.mle_retvals["converged"] or not np.isfinite(fit.params).all():
        raise NotApplicable("Logistic propensity did not converge. Check treatment overlap.")
    return fit.predict(add_constant(scaler.transform(test), has_constant="add"))


def _bounded(task, raw, w, params):
    floor = task.limit("causal.propensity_floor")
    p = np.clip(raw, floor, 1 - floor)
    overlap = min(raw[w == a].max() for a in (0, 1)) >= max(raw[w == a].min() for a in (0, 1))
    params.update(propensity_model="logistic", propensity_min=raw.min(), propensity_max=raw.max(),
                  propensity_floor=floor, clipped=int(np.sum(p != raw)), common_support=overlap)
    return p, {"poor_overlap": not overlap or params["clipped"] > 0}


def ipw(task: MethodTask) -> MethodOutput:
    """Hájek ATE and its fixed-weight sandwich interval. Use the same original
    pooled SD for both standardized differences so changes reflect reweighting.
    """
    x, w, y = _sample(task)
    names = task.data.covariates
    params = dict(estimand="ATE", weighting="normalized IPW", covariates=names,
                  inference="fixed-weight sandwich", n_by_arm=np.bincount(w))
    raw = _propensity(x, w, x)
    p, stats = _bounded(task, raw, w, params)
    weights = np.where(w, 1 / p, 1 / (1 - p))
    control, treated = w == 0, w == 1
    sd = np.sqrt((x[control].var(axis=0, ddof=1) + x[treated].var(axis=0, ddof=1)) / 2)
    if not sd.all():
        raise NotApplicable("Balance needs nonzero pooled variation in every covariate.")
    before = np.abs(x[treated].mean(axis=0) - x[control].mean(axis=0)) / sd
    adjusted, means, variance = [], [], 0.
    for arm in (control, treated):
        normalized = weights[arm] / weights[arm].sum()
        adjusted.append(normalized @ x[arm])
        means.append(normalized @ y[arm])
        variance += np.sum((normalized * (y[arm] - means[-1])) ** 2)
    after = np.abs(adjusted[1] - adjusted[0]) / sd
    stats["max_smd"] = after.max()
    params.update(mean_by_arm=means, max_smd=after.max())
    tables = {
        "balance": pd.DataFrame({"category": names, "value_a": before, "value_b": after,
                                 "threshold": task.limit("causal.smd_threshold")}),
        "overlap": pd.DataFrame({"value": raw, "group": np.where(w, "Treated", "Control")}),
    }
    estimate = means[1] - means[0]
    return _result(task, "Weighted difference", estimate, _interval(task, estimate, np.sqrt(variance)),
                   len(y), tables, params, stats=stats)


def _cross_fit(task, *, augmented):
    """Out-of-fold arm regressions and pointwise uncertainty for their difference.
    The same folds hold out both nuisance models for the augmented score.
    """
    x, w, y = _sample(task)
    k, seed = task.limit("causal.folds"), task.limit("random_seed")
    if np.bincount(w).min() < k:
        raise NotApplicable("Each arm needs at least one observation per validation fold.")
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    n = len(y)
    design = add_constant(x, has_constant="add")
    mu, variance, raw = np.empty((2, n)), np.zeros(n), np.empty(n)
    for train, test in cv.split(x, w):
        if augmented:
            raw[test] = _propensity(x[train], w[train], x[test])
        for arm in (0, 1):
            rows = train[w[train] == arm]
            a, b = design[rows], design[test]
            if len(a) <= a.shape[1] or np.linalg.matrix_rank(a) < a.shape[1]:
                raise NotApplicable("Each training arm needs a full-rank regression with residual variation.")
            fit = OLS(y[rows], a).fit(cov_type="HC1")
            mu[arm, test] = fit.predict(b)
            variance[test] += np.einsum("ij,ij->i", b @ fit.cov_params(), b)
    cate = mu[1] - mu[0]
    params = dict(folds=k, seed=seed, covariates=task.data.covariates, estimand="ATE",
                  outcome_model="arm-specific linear regression", cate_interval="pointwise HC1")
    stats, score = {}, cate
    if augmented:
        p, stats = _bounded(task, raw, w, params)
        score = cate + w * (y - mu[1]) / p - (1 - w) * (y - mu[0]) / (1 - p)
    estimate = score.mean()
    order = np.argsort(cate, kind="stable")
    low, high = _interval(task, cate, np.sqrt(np.maximum(variance, 0)))
    curve = pd.DataFrame({"category": np.arange(1, n + 1).astype(str), "estimate": cate[order],
                          "lower": low[order], "upper": high[order], "mean_effect": estimate})
    if augmented:
        params["inference"] = "cross-fitted AIPW influence function"
        se = score.std(ddof=1) / np.sqrt(n)
        return _result(task, "Doubly robust difference", estimate, _interval(task, estimate, se), n,
                       {"aipw_cate": curve}, params, stats=stats)

    # T-learner standardization: account for both covariate mix and estimation
    # of the two arm means via the linear regression influence function.
    influence = cate - estimate
    for arm, sign in ((1, 1), (0, -1)):
        a = design[w == arm]
        influence[w == arm] += sign * (design.sum(axis=0) @ np.linalg.pinv(a)) * (y[w == arm] - mu[arm, w == arm])
    se = influence.std(ddof=1) / np.sqrt(n)
    bands = task.limit("causal.bands")
    params.update(learner="T-learner", inference="linear standardization influence function",
                  bands=bands, lower_is_better=task.measure.lower_is_better)
    rows = []
    ranked = order if task.measure.lower_is_better else order[::-1]
    for i, indices in enumerate(np.array_split(ranked, bands)):
        arms = w[indices]
        if not len(arms) or arms.min() == arms.max():
            raise NotApplicable("Observed uplift needs both arms in each predicted percentile band.")
        start, end = i * 100 / bands, (i + 1) * 100 / bands
        treated, control = (y[indices][arms == arm].mean() for arm in (1, 0))
        rows.append((f"{start:g}–{end:g}%", treated, control, treated - control, len(arms), start, end))
    uplift = pd.DataFrame(rows, columns=["category", "value", "value2", "difference", "n",
                                        "percentile_low", "percentile_high"])
    return _result(task, "Mean predicted difference", estimate, _interval(task, estimate, se), n,
                   {"uplift": uplift, "uplift_cate": curve}, params)


def aipw(task: MethodTask) -> MethodOutput:
    return _cross_fit(task, augmented=True)


def uplift(task: MethodTask) -> MethodOutput:
    return _cross_fit(task, augmented=False)


def dose_response(task: MethodTask) -> MethodOutput:
    """Standardize a quadratic conditional mean over the observed group and covariate mix."""
    data = task.data
    group, dose_name = (data.domain_columns[k][0] for k in ("group", "predictor"))
    frame = data.frame
    dose = frame[dose_name].to_numpy(float)
    sample = pd.DataFrame({"value": frame[task.measure.field].to_numpy(float),
                           "group": frame[group].to_numpy()})
    groups = sample.groupby("group", observed=True).value
    if groups.ngroups < 2:
        raise SpecError("Group diagnostics require at least two groups")
    if len(np.unique(dose)) < 3:
        raise SpecError("Quadratic dose response needs at least three distinct doses")

    # Remove group fixed effects by subtracting group means. This avoids building
    # a dense indicator matrix and costs one residual degree of freedom per group.
    centered = dose - dose.mean()
    x = np.column_stack([centered, centered ** 2, frame[data.covariates].to_numpy(float)])
    within = x - pd.DataFrame(x).groupby(sample.group, observed=True).transform("mean").to_numpy()
    df = len(sample) - groups.ngroups - x.shape[1]
    if df <= 0 or np.linalg.matrix_rank(within) < x.shape[1]:
        raise SpecError("Dose regression needs a full-rank within-group design and residual degrees of freedom")
    fit = OLS(sample.value - groups.transform("mean"), within, hasconst=False).fit()

    # Retain actual dose locations for the rug even between regular grid points.
    grid = np.union1d(np.linspace(dose.min(), dose.max(), task.limit("inference.grid")), dose)
    z = grid - dose.mean()
    delta = np.column_stack([z, z ** 2]) - x[:, :2].mean(axis=0)
    estimate = sample.value.mean() + delta @ np.asarray(fit.params)[:2]
    # The grand mean is orthogonal to within-group slopes. The covariates
    # cancel in the contrast because their empirical mix stays fixed.
    covariance = np.asarray(fit.normalized_cov_params)[:2, :2]
    leverage = 1 / len(sample) + np.einsum("ij,ij->i", delta @ covariance, delta)
    level = task.limit("confidence_level")
    half = student_t.ppf((1 + level) / 2, df) * np.sqrt(fit.ssr / df * leverage)
    curve = pd.DataFrame(dict(dose=grid, estimate=estimate, lower=estimate - half,
                              upper=estimate + half, observed=np.isin(grid, dose).astype(int)))
    iqr = groups.quantile(.75) - groups.quantile(.25)
    unit = data.inputs.domain_params["dose_unit"]
    params = dict(model="quadratic OLS with group fixed effects", predictor=dose_name,
                  dose_label=f"{dose_name} ({unit})" if unit else dose_name,
                  covariates=data.covariates, group=group, confidence=level, residual_df=df,
                  standardization="observed covariates and group frequencies", maximum_dose=grid[-1])
    facts = [
        FactDraft("dose_curve", "F01", "Adjusted mean at maximum dose", estimate[-1], task.measure.unit,
                  decimals=2, n=len(sample), ci=(curve.lower.iat[-1], curve.upper.iat[-1]),
                  ci_level=level, ci_kind="confidence", params=params),
        FactDraft("sina_points", "F01", "Number of observations across groups", len(sample),
                  decimals=0, n=len(sample)),
        FactDraft("letter_values", "F01", "Largest group interquartile range", iqr.max(),
                  task.measure.unit, decimals=2, n=len(sample)),
    ]
    return MethodOutput(facts, dict(dose_curve=curve, sina_points=sample, letter_values=sample.copy()))
