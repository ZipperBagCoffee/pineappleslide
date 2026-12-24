"""Site estimates, paired oncology observations and outbreak incidence (Table L)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gamma, linregress, norm, t

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask


def _observations(task):
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    rows = task.data.frame[list(columns)].rename(columns=columns)
    if not rows.unit_id.is_unique:
        raise SpecError("Clinical studies require one row per distinct unit")
    return rows


def _forest(labels, effect, se, level):
    """DerSimonian-Laird moment estimate with normal intervals on the effect scale."""
    var = se**2
    w = 1 / var
    q = w @ (effect - np.average(effect, weights=w))**2
    df = len(effect) - 1
    tau2 = max(0.0, (q - df) / (w.sum() - (w @ w) / w.sum()))
    i2 = 100 * (q - df) / q if q > df else 0.0
    random_weights = 1 / (var + tau2)
    pooled = np.average(effect, weights=random_weights)
    estimates = np.r_[effect, pooled]
    margin = norm.ppf((1 + level) / 2) * np.r_[se, 1 / np.sqrt(random_weights.sum())]
    forest = pd.DataFrame(dict(category=[*labels, "Pooled"], estimate=estimates, lower=estimates - margin,
                               upper=estimates + margin, overall=np.arange(len(estimates)) == len(effect),
                               weight=np.r_[random_weights / random_weights.sum(), 0.0]))
    return forest, dict(q=q, tau2=tau2, i2=i2, df=df)


def _egger(effect, se):
    """Two-sided test of the intercept of standard normal deviate on precision."""
    if np.ptp(se) == 0:
        raise SpecError("Egger regression requires different standard errors")
    fit = linregress(1 / se, effect / se)
    if not np.isfinite(fit.intercept_stderr) or fit.intercept_stderr <= 0:
        raise SpecError("Egger regression needs residual variation")
    p = 2 * t.sf(abs(fit.intercept / fit.intercept_stderr), len(effect) - 2)
    return dict(egger_intercept=fit.intercept, egger_se=fit.intercept_stderr, egger_p=p)


def _wilson(rate, n, z):
    """Wilson score bounds evaluated at the common expected event rate."""
    centre = (n * rate + z**2 / 2) / (n + z**2)
    half = z * np.sqrt(n * rate * (1 - rate) + z**2 / 4) / (n + z**2)
    return np.maximum(0, centre - half), np.minimum(1, centre + half)


def clinical_meta(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    effect, se = data.outcome.to_numpy(float), data.se.to_numpy(float)
    volume, events = data["count"].to_numpy(float), data.event_count.to_numpy(float)
    n = len(data)
    if n < task.limit("biomed.min_studies") or (se <= 0).any():
        raise SpecError("Check the minimum study count for Egger regression and supply positive standard errors")
    if (volume <= 0).any() or (volume % 1).any() or (events % 1).any() or ((events < 0) | (events > volume)).any():
        raise SpecError("Each site needs integer events between zero and its positive integer volume")
    level = task.limit("confidence_level")
    unit = task.data.inputs.domain_params["unit"]
    unit_suffix = f" ({unit})" if unit else ""
    forest, heterogeneity = _forest(data.unit_id, effect, se, level)
    pooled = forest.iloc[-1]
    asymmetry = _egger(effect, se)
    rate = events.sum() / volume.sum()
    publication = pd.DataFrame(dict(x=effect, y=se))
    sites = pd.DataFrame(dict(x=volume, y=events / volume))
    levels = task.limit("biomed.funnel_levels")
    for suffix, pct in zip(("", "2"), levels, strict=True):
        z = norm.ppf((1 + pct / 100) / 2)
        lo, hi = "lower" + suffix, "upper" + suffix
        publication[lo], publication[hi] = pooled.estimate - z * se, pooled.estimate + z * se
        sites[lo], sites[hi] = _wilson(rate, volume, z)
    publication["pooled"] = pooled.estimate
    sites["label"] = data.unit_id.to_numpy()
    sites["expected"] = rate
    sites["outlier"] = ~sites.y.between(sites.lower2, sites.upper2)
    facts = [
        FactDraft("meta_forest", "F01", "Random-effects pooled estimate", pooled.estimate, unit,
                  decimals=2, n=n, ci=(pooled.lower, pooled.upper), ci_level=level, ci_kind="confidence",
                  params=heterogeneity),
        FactDraft("publication", "F01", "Two-sided Egger intercept p-value", asymmetry["egger_p"],
                  decimals=3, n=n, params=dict(**asymmetry, pooled=pooled.estimate, levels=levels,
                                               estimate_label="Study estimate" + unit_suffix,
                                               se_label="Standard error" + unit_suffix)),
        FactDraft("institutions", "F01", "Sites beyond the outer Wilson limits", int(sites.outlier.sum()),
                  decimals=0, n=n, params=dict(expected=rate, levels=levels)),
    ]
    return MethodOutput(facts, dict(meta_forest=forest, publication=publication, institutions=sites),
                        stats={**heterogeneity, **asymmetry})


def _decision_curve(scores, events, thresholds):
    """Intervene when risk meets or exceeds threshold, weighting false positives by the odds."""
    n = len(events)
    odds = thresholds / (1 - thresholds)
    positives = np.sort(scores[events == 1])
    negatives = np.sort(scores[events == 0])
    tp = len(positives) - np.searchsorted(positives, thresholds)
    fp = len(negatives) - np.searchsorted(negatives, thresholds)
    model = (tp - fp * odds) / n
    all_cases = (len(positives) - len(negatives) * odds) / n
    return pd.DataFrame(dict(x=np.tile(thresholds, 3), y=np.r_[model, all_cases, np.zeros_like(model)],
                             series=np.repeat(["Model", "treat_all", "treat_none"], len(thresholds))))


def oncology(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    if not data.event.isin([0, 1]).all() or not data.score.between(0, 1).all():
        raise SpecError("Decision curves require binary events and predicted probabilities")
    if (data.outcome < -100).any() or (data[["reference", "post"]] < 0).any().any():
        raise SpecError("Tumour shrinkage cannot exceed 100 percent and lab concentrations must be nonnegative")
    params = task.data.inputs.domain_params
    thresholds = np.asarray(params["thresholds"], dtype=float)
    curve = _decision_curve(data.score.to_numpy(float), data.event.to_numpy(float), thresholds)

    # RECIST 1.1 size guides alone cannot establish progression from nadir or clinical response.
    low, high = task.limit("biomed.recist")
    change = data.outcome
    bands = np.select([change == -100, change <= low, change >= high],
                      ["Complete loss", "Shrinkage", "Growth"], default="Intermediate")
    waterfall = pd.DataFrame(dict(category=data.unit_id, value=change, group=bands))
    waterfall = waterfall.sort_values("value", ascending=False, kind="stable", ignore_index=True)
    uln = params["uln"]
    before, after = data.reference > uln, data.post > uln
    shifts = np.select([before & after, before, after], ["Still high", "Resolved", "New high"], default="Within limit")
    lab = pd.DataFrame(dict(x=data.reference, y=data.post, group=shifts, uln=uln))
    # Keep each scatter series contiguous for the editable workbook.
    lab = lab.sort_values("group", key=lambda x: pd.factorize(x)[0], kind="stable", ignore_index=True)
    new_high = int((~before & after).sum())
    n = len(data)
    facts = [
        FactDraft("waterfall", "F01", "Patients meeting the tumour shrinkage size threshold",
                  int((change <= low).sum()), decimals=0, n=n, params=dict(low=low, high=high)),
        FactDraft("net_benefit", "F01", "Model net benefit at the lowest threshold", curve.y.iat[0],
                  decimals=3, n=n, params=dict(threshold=thresholds[0], thresholds=thresholds.tolist())),
        FactDraft("lab_shift", "F01", "Patients newly above the upper limit of normal", new_high,
                  decimals=0, n=n, params=dict(uln=uln, unit=params["unit"])),
    ]
    return MethodOutput(facts, dict(tumour_change=waterfall, net_benefit=curve, lab_shift=lab),
                        stats=dict(new_high=new_high))


def outbreak(task: MethodTask) -> MethodOutput:
    """Cori renewal model. The first onset day seeds transmission, with no earlier cases."""
    roles = task.data.domain_columns
    params = task.data.inputs.domain_params
    frame = task.data.frame
    days = frame[roles["time"][0]]
    cases = frame[roles["outcome"][0]]
    dated = pd.api.types.is_datetime64_any_dtype(days)
    if (cases < 0).any() or (cases % 1).any() or (not dated and (days % 1).any()):
        raise SpecError("Daily incidence needs integer days or dates and nonnegative integer counts")
    epi = pd.DataFrame(dict(value=days, count=cases)).sort_values("value", ignore_index=True)
    step = pd.Timedelta(days=1) if dated else 1
    if not epi.value.diff().iloc[1:].eq(step).all():
        raise SpecError("Supply consecutive onset days including days with zero cases")
    window = params["window"]
    if len(epi) <= window or epi["count"].iat[0] == 0:
        raise SpecError("Start with a positive seed count followed by at least one full window")

    # w[0] is the probability at lag one. Day zero is excluded from both rolling sums.
    incidence = epi["count"].to_numpy(float)
    force = np.convolve(incidence, params["serial_interval"])[:len(epi) - 1]
    if ((force == 0) & (incidence[1:] > 0)).any():
        raise SpecError("New cases without prior infectiousness require an imported case model")

    def rolling(values):
        cumulative = np.r_[0, np.cumsum(values)]
        return cumulative[window:] - cumulative[:-window]

    shape = params["prior_shape"] + rolling(incidence[1:])
    rate = params["prior_rate"] + rolling(force)
    level = task.limit("confidence_level")
    tail = (1 - level) / 2
    lower, upper = gamma.ppf(np.array([[tail], [1 - tail]]), shape, scale=1 / rate)
    rt = pd.DataFrame(dict(x=epi.value.iloc[window:].to_numpy(), y=shape / rate, lower=lower,
                           upper=upper, shape=shape, rate=rate))
    latest = rt.iloc[-1]
    facts = [
        FactDraft("incidence", "F01", "Peak daily onset count", incidence.max(), decimals=0, n=len(epi)),
        FactDraft("reproduction", "F01", "Latest reproduction number", latest.y, decimals=2,
                  n=int(incidence[-window:].sum()),
                  ci=(latest.lower, latest.upper), ci_kind="credible", ci_level=level,
                  params=dict(params, shape=latest["shape"], rate=latest.rate)),
    ]
    return MethodOutput(facts, dict(incidence=epi, reproduction=rt),
                        stats=dict(prior_only=bool(latest.rate == params["prior_rate"])))
