"""Time-to-event methods: Kaplan-Meier with a number-at-risk table (MTH-094), log-rank
test (MTH-095), Cox hazard ratio (MTH-096) and a Weibull model as its cross-check
(MTH-097). Research doc 18, section 3.7; reporting rules from doc 04, sections 3 and 4.1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import survdiff
from statsmodels.tools.numdiff import approx_hess

from ...specs import SpecError
from ..context import regression_design
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable, passed, sign_word


def _groups(task: MethodTask) -> list[tuple[str, pd.DataFrame]]:
    """(label, rows with duration and event) per group, baseline first; one group 'all' without a group column."""
    data = task.data
    frame = task.complete(data.duration, data.event, data.group.column if data.group else None)
    if data.group is None:
        return [("all", frame)]
    labels = frame[data.group.column].astype(str)
    return [(level, frame[labels == level]) for level in data.group.levels]


# ---------------------------------------------------------------- MTH-094

def km_estimate(time: np.ndarray, event: np.ndarray, level: float) -> pd.DataFrame:
    """Kaplan-Meier estimate at every distinct observed time, with log-log confidence limits."""
    z = stats.norm.ppf(0.5 + level / 2)
    rows = [{"time": 0.0, "survival": 1.0, "ci_low": 1.0, "ci_high": 1.0, "at_risk": len(time), "events": 0, "censored": 0}]
    survival, greenwood = 1.0, 0.0
    for t in np.unique(time):
        at_risk = int((time >= t).sum())
        died = int(((time == t) & (event == 1)).sum())
        censored = int(((time == t) & (event == 0)).sum())
        if died:
            survival *= 1 - died / at_risk
            greenwood += died / (at_risk * (at_risk - died)) if at_risk > died else np.inf
        if 0 < survival < 1 and np.isfinite(greenwood):
            spread = z * np.sqrt(greenwood) / abs(np.log(survival))
            low, high = survival ** np.exp(spread), survival ** np.exp(-spread)
        else:
            low = high = survival
        rows.append({"time": float(t), "survival": survival, "ci_low": low, "ci_high": high,
                     "at_risk": at_risk, "events": died, "censored": censored})
    return pd.DataFrame(rows)


def _first_time_at_or_below(curve: pd.DataFrame, column: str, value: float) -> float:
    # A plateau at 50% ends at the next event, not the next censor.
    close = np.isclose(curve[column], value, rtol=0, atol=np.sqrt(np.finfo(float).eps))
    reached = curve[(curve[column] < value) | close]
    if reached.empty:
        return np.nan
    first = float(reached.iloc[0]["time"])
    if column == "survival" and close[reached.index[0]]:
        below = curve[(curve[column] < value) & ~close]
        if not below.empty:
            return (first + float(below.iloc[0]["time"])) / 2
    return first


def _risk_table_times(max_time: float, unit: str, task: MethodTask) -> np.ndarray:
    steps = task.limit("survival.risk_table_steps")
    candidates = steps.get(unit, steps["default"])
    ticks_max = task.limit("survival.risk_table_ticks_max")
    step = next((s for s in candidates if np.floor(max_time / s) + 1 <= ticks_max), candidates[-1])
    return np.arange(0, max_time + 1e-9, step)


def kaplan_meier(task: MethodTask) -> MethodOutput:
    data, level, unit = task.data, task.limit("confidence_level"), task.measure.unit
    groups = _groups(task)
    column = data.group.column if data.group else None
    all_time = np.concatenate([g[data.duration].values for _, g in groups]).astype(float)
    all_event = np.concatenate([g[data.event].values for _, g in groups]).astype(int)
    times = _risk_table_times(all_time.max(), unit, task)
    landmark = float(times[len(times) // 2])
    dec = task.limit("display.decimals")
    curves, risk_rows, summary, facts = [], [], [], []
    for label, rows in groups:
        time, event = rows[data.duration].values.astype(float), rows[data.event].values.astype(int)
        if not len(time):
            raise NotApplicable(f"no observed follow-up in {label}")
        curve = km_estimate(time, event, level)
        curves.append(curve.assign(group=label))
        median = _first_time_at_or_below(curve, "survival", 0.5)
        median_low = _first_time_at_or_below(curve, "ci_low", 0.5)
        median_high = _first_time_at_or_below(curve, "ci_high", 0.5)
        for t in times:
            risk_rows.append({"group": label, "time": float(t), "at_risk": int((time >= t).sum()),
                              "events_cumulative": int(((time < t) & (event == 1)).sum()),
                              "censored_cumulative": int(((time < t) & (event == 0)).sum())})
        summary.append({"group": label, "n": len(time), "events": int(event.sum()), "censored": int((event == 0).sum()),
                        "censored_pct": 100 * float((event == 0).mean()), "median": median,
                        "median_ci_low": median_low, "median_ci_high": median_high})
        focus = [(column, label)] if column else []
        shared = {"breakdown": column, "focus": focus, "n": len(time)}
        if np.isfinite(median):
            interval = (median_low, median_high) if np.isfinite(median_low) and np.isfinite(median_high) else None
            note = "" if interval else f" ({level:.0%} confidence interval [{median_low:g}, NR])"
            facts.append(FactDraft(
                key=f"median.{label}", type="F01",
                definition=f"Median time to the event ({data.duration}) in {label}: the time by which half have had the event (Kaplan-Meier){note}",
                number=median, unit=unit, decimals=task.measure.decimals, aggregation="median",
                ci=interval, ci_level=level if interval else None, ci_kind="confidence" if interval else None,
                params={"events": int(event.sum()), "censored": int((event == 0).sum()),
                        "median_ci_low": median_low, "median_ci_high": median_high,
                        "interval_low": median_low, "interval_high": median_high,
                        "interval_level": level, "interval_kind": "confidence",
                        "upper_limit_reached": bool(np.isfinite(median_high))}, **shared))
        elif np.isfinite(median_low):
            facts.append(FactDraft(key=f"median_lower.{label}", type="F01", number=median_low,
                definition=f"Median for {label} not reached. Lower bound of {level:.0%} confidence interval (upper NR)",
                unit=unit, decimals=task.measure.decimals, params={"median_reached": False}, **shared))
        at = curve[curve["time"] <= landmark].iloc[-1]
        facts.append(FactDraft(
            key=f"survival_at_{landmark:g}.{label}", type="F01",
            definition=f"Share of {label} still without the event at {landmark:g} {unit} (Kaplan-Meier)".replace("  ", " "),
            number=100 * at["survival"], unit="%", decimals=dec["percent"],
            ci=(100 * at["ci_low"], 100 * at["ci_high"]), ci_level=level, ci_kind="confidence",
            params={"time": landmark, "at_risk": int((time >= landmark).sum()), "interval": "log-log"}, **shared))
        facts.append(FactDraft(
            key=f"events.{label}", type="F01", definition=f"Number of events in {label}",
            number=float(event.sum()), decimals=0, aggregation="count",
            params={"censored": int((event == 0).sum())}, **shared))
    curve_table = pd.concat(curves, ignore_index=True)[
        ["group", "time", "survival", "ci_low", "ci_high", "at_risk", "events", "censored"]]
    marks = curve_table.loc[curve_table["censored"] > 0, ["group", "time", "survival"]].reset_index(drop=True)
    follow_up = _first_time_at_or_below(km_estimate(all_time, 1 - all_event, level), "survival", 0.5)
    last = [r for r in risk_rows if r["time"] == times[-1]]
    follow_text = f"median follow-up {follow_up:.1f} {unit}" if np.isfinite(follow_up) else "median follow-up not reached"
    detail = (f"{follow_text} (reverse Kaplan-Meier); "
              f"{int((all_event == 0).sum())} of {len(all_event)} censored ({100 * (all_event == 0).mean():.0f} %); "
              f"at risk at {times[-1]:g} {unit}: " + ", ".join(f"{r['group']} {r['at_risk']}" for r in last) + ".")
    follow = pd.DataFrame({"start": 0., "end": all_time,
                           "status": np.where(all_event, "event", "censored")})
    follow = follow.sort_values(["end", "status"], ignore_index=True)
    follow["subject"] = (follow.index + 1).astype(str)
    return MethodOutput(
        facts=facts,
        tables={"km_curve": curve_table, "at_risk": pd.DataFrame(risk_rows), "censor_marks": marks,
                "km_summary": pd.DataFrame(summary), "follow_up": follow},
        trust_checks=[passed("follow_up", "Follow-up and censoring", detail)],
        limitations=["The right end of a survival curve rests on few patients still at risk; read it with the number-at-risk table."],
    )


# ---------------------------------------------------------------- MTH-095

def log_rank(task: MethodTask) -> MethodOutput:
    data = task.data
    if data.group is None:
        raise NotApplicable("the log-rank test needs a group column")
    frame = task.complete(data.duration, data.event, data.group.column)
    chi2, p_value = survdiff(frame[data.duration].values, frame[data.event].values,
                             frame[data.group.column].astype(str).values)
    separated = bool(p_value < task.limit("significance_level"))
    fact = FactDraft(
        key="chi_square", type="F02",
        definition=f"Log-rank test statistic for a difference in time to the event between the values of {data.group.column}",
        number=float(chi2), decimals=task.limit("display.decimals")["statistic"], n=len(frame),
        breakdown=data.group.column,
        params={"p_value": float(p_value), "degrees_of_freedom": len(data.group.levels) - 1, "test": "log-rank", "rejects_null": separated,
                "events": int(frame[data.event].sum())},
        compares_groups=True)
    tables = kaplan_meier(task).tables
    tables.pop("follow_up")
    return MethodOutput(facts=[fact], tables=tables, rejects_null=separated)


# ---------------------------------------------------------------- MTH-096

def hazard_estimate(base: pd.DataFrame, other: pd.DataFrame, level: float) -> dict[str, Any]:
    """Cox hazard ratio of `other` against `base` (two columns each: duration, event), unadjusted."""
    time = np.concatenate([base.iloc[:, 0].values, other.iloc[:, 0].values]).astype(float)
    event = np.concatenate([base.iloc[:, 1].values, other.iloc[:, 1].values]).astype(int)
    exposed = np.concatenate([np.zeros(len(base)), np.ones(len(other))])
    result = PHReg(time, exposed[:, None], status=event, ties="efron").fit()
    low, high = np.exp(result.conf_int(alpha=1 - level)[0])
    return {"estimate": float(np.exp(result.params[0])), "ci_low": float(low), "ci_high": float(high),
            "se": float(result.bse[0]), "p_value": float(result.pvalues[0]), "n": len(time), "n_baseline": len(base),
            "n_other": len(other), "events": int(event.sum()), "scale": "hazard_ratio", "null_value": 1.0,
            "log_scale": True, "result": result, "time": time, "event": event}


def _model_data(task: MethodTask, covariates: list[str]):
    data, group = task.data, task.data.group
    frame = task.complete(data.duration, data.event, group.column if group else None, *covariates)
    frame = frame.sort_values([data.duration, data.event] + covariates + ([group.column] if group else []))
    if not group and not covariates:
        raise NotApplicable("a hazard model needs a group or covariates")
    design = regression_design(frame, group, covariates)
    x = design.to_numpy()
    event = frame[data.event].to_numpy(int)
    if not event.any() or not x.shape[1] or np.linalg.matrix_rank(x - x.mean(axis=0)) < x.shape[1]:
        raise NotApplicable("no events or aliased hazard model terms")
    return frame[data.duration].to_numpy(float), event, x, list(design.columns)


def _ratios(task, names, beta, errors, n, events, model, params):
    group, level = task.data.group, task.limit("confidence_level")
    z = stats.norm.ppf((1 + level) / 2)
    rows, facts = [], []
    for j, name in enumerate(names):
        arm = group is not None and j < len(group.others)
        main = j == 0 and (not group or len(group.others) == 1)
        term = f"{group.others[j]} vs {group.baseline}" if arm else name
        estimate, low, high = np.exp([beta[j], beta[j]-z*errors[j], beta[j]+z*errors[j]])
        if not np.isfinite([estimate, low, high]).all() or low <= 0 or errors[j] <= 0:
            raise NotApplicable(f"non-estimable hazard ratio for {term}")
        p = float(2 * stats.norm.sf(abs(beta[j]/errors[j])))
        rows.append(dict(term=term, hazard_ratio=estimate, ci_low=low, ci_high=high, p_value=p, n=n, events=events))
        shared = dict(n=n, ci_level=level, ci_kind="confidence", breakdown=group.column if arm else None,
                      focus=[(group.column, group.others[j])] if arm else [],
                      compares_groups=arm and len(names) == 1)
        adjusted = "adjusted for " + ", ".join(names[:j]+names[j+1:]) if len(names)>1 else "unadjusted"
        metadata = {**params, "events": events, "events_per_variable": events/len(names),
                    "term": name, "terms": names, "p_value": p, "log_hr_se": errors[j],
                    "baseline": group.baseline if arm else None}
        if arm:
            metadata["favorable"] = None if estimate == 1 else ((estimate < 1) != task.measure.lower_is_better)
        facts.append(FactDraft(
            key="hazard_ratio" if arm and main else f"hazard_ratio.{name}", type="F02" if arm else "F15",
            definition=f"Hazard ratio for {term} ({model}, {adjusted})",
            number=estimate, decimals=task.limit("display.decimals")["ratio"], ci=(low, high),
            direction=sign_word(estimate-1, "higher", "lower"), params=metadata,
            checks={"interval_excludes_one": bool(low>1 or high<1)}, headline=main,
            null_value=1.0, scale="hazard_ratio", **shared))
        if main and arm and model == "Cox":
            facts.append(FactDraft(key="hazard_change", type="F02", unit="%", number=100*(estimate-1),
                definition=f"Change in hazard for {term} ({model}, {adjusted})",
                decimals=task.limit("display.decimals")["percent"], ci=(100*(low-1), 100*(high-1)),
                direction=sign_word(estimate-1), params=metadata, **shared))
    return facts, pd.DataFrame(rows)


def _ph_test(result, event_times, names):
    """Grambsch-Therneau rank test using the average event information."""
    ranks = stats.rankdata(event_times)
    if len(ranks) < 3 or not np.ptp(ranks):
        return None, dict.fromkeys(names)
    ranks -= ranks.mean()
    # Centering removes the constant beta from the scaled residuals. Preserve
    # the off-diagonal covariance in both scaling and the joint quadratic form.
    covariance = len(ranks) * result.cov_params()
    residuals = result.schoenfeld_residuals[result.model.status == 1]
    scaled = residuals @ covariance.T
    score = ranks @ scaled / np.linalg.norm(ranks)
    terms = stats.chi2.sf(score**2 / np.diag(covariance), 1)
    joint = score @ np.linalg.solve(covariance, score)
    return float(stats.chi2.sf(joint, len(names))), dict(zip(names, terms))


def _cox(task: MethodTask, covariates: list[str]) -> MethodOutput:
    time, event, design, names = _model_data(task, covariates)
    try:
        result = PHReg(time, design, status=event, ties="efron").fit()
    except np.linalg.LinAlgError as exc:
        raise NotApplicable("singular Cox information matrix") from exc
    ph_p, term_p = _ph_test(result, time[event == 1], names)
    events = int(event.sum())
    facts, table = _ratios(task, names, result.params, result.bse, len(event), events, "Cox",
                            {"ties": "Efron", "ph_test_p": ph_p, "ph_test_p_by_term": term_p})
    tables = {"hazard_ratios": table}
    if not task.ref.variant:
        tables.update(_cox_views(task, result, time, event, design, names))
    return MethodOutput(facts=facts, tables=tables,
                        stats={"ph_test_p": ph_p, "events_per_variable": events / len(names)})


def _cox_views(task, result, time, event, design, names):
    failed = event == 1
    scaled = result.schoenfeld_residuals[failed] @ (event.sum()*result.cov_params()).T
    tables = {"schoenfeld": pd.DataFrame(dict(time=time[failed], term=names[0], scaled=scaled[:, 0]))}
    level = task.limit("confidence_level")
    curves = []
    for label, group in _groups(task):
        curve = km_estimate(group[task.data.duration].values, group[task.data.event].values, level)
        valid = curve[(curve.time > 0) & (curve.survival > 0) & (curve.survival < 1)]
        curves.append(pd.DataFrame(dict(time=valid.time, group=label, log_log=np.log(-np.log(valid.survival)))))
    tables["log_survival"] = pd.concat(curves, ignore_index=True)

    # Breslow cumulative baseline at the observed failures (sorted by _model_data).
    score = design @ result.params
    times, counts = np.unique(time[failed], return_counts=True)
    at_risk = np.cumsum(np.exp(score[::-1]))[::-1][np.searchsorted(time, times)]
    hazard = np.cumsum(counts/at_risk)
    baseline = design.mean(axis=0)
    group = task.data.group
    if group:
        baseline[:len(group.others)] = 0
        profiles = [(label, baseline.copy()) for label in group.levels]
        for i, (_, profile) in enumerate(profiles[1:]):
            profile[i] = 1
    else:
        profiles = []
        for value in np.unique([design[:, 0].min(), design[:, 0].max()]):
            profile = baseline.copy()
            profile[0] = value
            profiles.append((f"{names[0]} = {value:g}", profile))
    tables["adjusted_survival"] = pd.concat([
        pd.DataFrame(dict(time=np.r_[0., times], profile=label,
                          survival=np.exp(-np.r_[0., hazard]*np.exp(profile @ result.params))))
        for label, profile in profiles], ignore_index=True)

    # Cumulative/dynamic apparent AUC. Inverse censoring weights use G(t-).
    censor = km_estimate(time, 1-event, level)
    prob = censor.survival.values[np.searchsorted(censor.time.values[1:], time)]
    ticks = _risk_table_times(time.max(), task.measure.unit, task)
    rows = []
    for t in ticks:
        cases = failed & (time <= t) & (prob > 0)
        controls = np.sort(score[time > t])
        if not cases.any() or not len(controls):
            continue
        ranks = sum(np.searchsorted(controls, score[cases], side) for side in ("left", "right")) / 2
        rows.append((t, np.average(ranks / len(controls), weights=1/prob[cases])))
    tables["time_auc"] = pd.DataFrame(rows, columns=["time", "apparent_auc"])
    return tables


def cox(task: MethodTask) -> MethodOutput:
    return _cox(task, task.data.covariates)


def cox_sensitivity(task: MethodTask) -> MethodOutput:
    output = _cox(task, task.data.segment_dims)
    output.stats["exploratory"] = True
    for fact in output.facts:
        fact.headline = False
        fact.params.update(exploratory=True, adjustment_columns=task.data.segment_dims)
    note = ("Exploratory Cox adjustment for " + ", ".join(task.data.segment_dims)
            + f" excluded {sum(task.exclusions.values())} incomplete rows. Pre-treatment status is unconfirmed. "
            "The conditional hazard ratio can differ from the marginal ratio even without confounding.")
    output.assumptions.append(note)
    output.limitations.append(note)
    return output


def _weibull_fit(time: np.ndarray, event: np.ndarray, design: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weibull PH likelihood, log scale and log shape followed by one beta per design column."""
    log_time = np.log(time)
    def objective(params):
        rate, shape = params[0], np.exp(params[1])
        log_cumulative = rate + design @ params[2:] + shape * log_time
        cumulative = np.exp(log_cumulative)
        diff = cumulative - event
        loss = np.sum(cumulative - event * (log_cumulative + params[1] - log_time))
        return loss, np.r_[diff.sum(), shape * (diff @ log_time) - event.sum(), design.T @ diff]

    start = np.r_[np.log(event.sum()/time.sum()), 0., np.zeros(design.shape[1])]
    fit = minimize(objective, start, jac=True, method="BFGS")
    if not fit.success:
        raise NotApplicable(f"Weibull optimization failed ({fit.message})")
    try:
        covariance = np.linalg.inv(approx_hess(fit.x, lambda x: objective(x)[0]))
    except np.linalg.LinAlgError as exc:
        raise NotApplicable("singular Weibull information matrix") from exc
    return fit.x, covariance


def mean_cumulative_function(task: MethodTask) -> MethodOutput:
    """Nelson-Aalen mean repairs per system with a system-level sandwich variance."""
    data = task.data
    frame, system, age = data.frame, data.system_id, data.event_time
    ends = frame.groupby(system, observed=True)[data.end_of_observation].first()
    level = task.limit("confidence_level")
    z = stats.norm.isf((1 - level) / 2)
    # Sum each system's centered increments before squaring. A system retains
    # its past contribution after censoring, even if it never had a repair.
    influence = np.zeros(len(ends))
    estimate = 0.0
    rows = [(0., len(ends), 0, 0., 0., 0., 0.)]
    for time, events in frame.groupby(age, sort=True, observed=True):
        active = ends.to_numpy() >= time  # repairs precede censoring at the same age
        risk = int(active.sum())
        increment = len(events) / risk
        estimate += increment
        influence[active] -= increment / risk
        np.add.at(influence, ends.index.get_indexer(events[system]), 1 / risk)
        variance = influence @ influence
        radius = z * np.sqrt(variance)
        rows.append((time, risk, len(events), estimate, variance, max(0., estimate-radius), estimate+radius))
    last = ends.max()
    if rows[-1][0] < last:
        rows.append((last, int(ends.eq(last).sum()), 0, *rows[-1][3:]))
    curve = pd.DataFrame(rows, columns=["age", "at_risk", "repairs", "mean_repairs", "variance", "lower", "upper"])
    fact = FactDraft(key="mcf", type="F01", definition=f"Mean cumulative repairs per system through age {last:g}",
        number=estimate, n=len(ends), decimals=2, ci=rows[-1][-2:], ci_level=level, ci_kind="confidence",
        params={"systems": len(ends), "repairs": int(frame[age].count()), "end": last,
                "variance": rows[-1][4], "estimator": "Nelson-Aalen", "variance_method": "system sandwich"})
    return MethodOutput(facts=[fact], tables={"mcf": curve},
        assumptions=["The nonparametric mean cumulative function counts systems with a blank repair age as repair-free. "
                     "Systems enter at age zero and censoring is independent of the repair process. "
                     "Pointwise intervals account for repeated repairs within each system."])


def weibull(task: MethodTask) -> MethodOutput:
    time, event, design, names = _model_data(task, task.data.covariates)
    if (time <= 0).any():
        raise NotApplicable("the Weibull model needs positive durations")
    # Center and scale predictors to keep the likelihood well conditioned.
    scale = design.std(axis=0)
    params, covariance = _weibull_fit(time, event, (design-design.mean(axis=0))/scale)
    errors = np.sqrt(np.diag(covariance))
    shape = float(np.exp(params[1]))
    facts, table = _ratios(task, names, params[2:]/scale, errors[2:]/scale, len(event), int(event.sum()),
                            "Weibull", {"shape": shape})
    level = task.limit("confidence_level")
    half = stats.norm.ppf((1+level)/2)*errors[1]
    low, high = np.exp([params[1]-half, params[1]+half])
    facts.append(FactDraft(key="shape", type="F13", definition="Weibull shape (1 means constant hazard)",
        number=shape, decimals=task.limit("display.decimals")["ratio"], n=len(time),
        ci=(low, high), ci_level=level, ci_kind="confidence"))
    rows = table.rename(columns={"hazard_ratio":"estimate"})[["term","estimate","ci_low","ci_high"]].copy()
    rows.loc[len(rows)] = ["shape", shape, low, high]
    # At centered predictors, log cumulative hazard is intercept + shape*log(t).
    times = np.unique(time)
    gradient = np.column_stack((np.ones_like(times), shape*np.log(times)))
    half = stats.norm.ppf((1+level)/2)*np.sqrt(((gradient @ covariance[:2, :2])*gradient).sum(axis=1))
    log_h = params[0] + shape*np.log(times)
    landmark = task.measure.targets.get("target", float(np.median(time)))
    reliability = pd.DataFrame(dict(time=times, survival=np.exp(-np.exp(log_h)),
        lower=np.exp(-np.exp(log_h+half)), upper=np.exp(-np.exp(log_h-half)), landmark=landmark))
    tables = {"weibull": rows, "reliability": reliability}
    # Duane plot needs a test sequence, never the order of sorted lifetimes.
    data = task.data
    order = next((c for c, role in data.inputs.column_roles.items() if role == "time"), None)
    if order:
        tests = data.frame.dropna(subset=[order, data.duration, data.event]).sort_values(order)
        elapsed, failures = tests[data.duration].cumsum(), tests[data.event].cumsum()
        keep = tests[data.event].eq(1)
        if tests[order].is_unique and keep.sum() >= 2 and (tests[data.duration] > 0).all():
            tables["growth"] = pd.DataFrame({"test_time": elapsed[keep],
                "cumulative_mtbf": elapsed[keep]/failures[keep]}).reset_index(drop=True)
            growth = tables["growth"]
            slope, intercept = np.polyfit(np.log(growth.test_time), np.log(growth.cumulative_mtbf), 1)
            growth["fit"] = np.exp(intercept) * growth.test_time**slope
            facts.append(FactDraft(key="mtbf", type="F01", number=float(elapsed.iloc[-1]/failures.iloc[-1]),
                definition="Total test time per failure across ordered tests", n=len(tests), unit=task.measure.unit))
    return MethodOutput(facts=facts, tables=tables)


# ---------------------------------------------------------------- MTH-224

def _basquin(data, unit, level):
    from statsmodels.regression.linear_model import OLS

    if (data.duration <= 0).any() or (data.predictor <= 0).any():
        raise SpecError("Basquin regression needs positive cycles and stress amplitudes")
    if not data.event.isin([0, 1]).all():
        raise SpecError("Fatigue records require binary failure indicators")
    failed = data.event == 1
    if failed.sum() <= 2 or data.duration[failed].nunique() < 2:
        raise SpecError("Basquin regression needs varying failure cycles and residual degrees of freedom")
    # Runouts are right-censored. Plot them with open markers but omit them from the OLS fit.
    design = np.column_stack((np.ones(len(data)), np.log10(data.duration)))
    model = OLS(np.log10(data.predictor[failed].to_numpy(float)), design[failed]).fit()
    prediction = model.get_prediction(design)
    lower, upper = prediction.conf_int(alpha=1 - level).T
    with np.errstate(over="ignore", under="ignore"):
        band = np.power(10., [prediction.predicted_mean, lower, upper])
    if not np.isfinite(band).all() or (band <= 0).any():
        raise SpecError("Basquin fit or its confidence band is outside the representable stress range")
    table = pd.DataFrame(dict(x=data.duration, y=data.predictor, flag=~failed, fit=band[0],
                              lower=band[1], upper=band[2], band_label=f"{level:.0%} confidence band"))
    a, b = model.params
    slope = FactDraft("fatigue", "F01", "Basquin slope for observed failures", b, decimals=4,
                      n=int(failed.sum()), ci=tuple(model.conf_int(alpha=1 - level)[1]),
                      ci_level=level, ci_kind="confidence", params=dict(intercept=a, slope=b,
                      interval_level=level, unit=unit, runouts=int((~failed).sum())))
    return slope, table.sort_values(["x", "y", "flag"], kind="stable", ignore_index=True)


def reliability_stress(task: MethodTask) -> MethodOutput:
    """Independent normal stress and strength, with separate fatigue measurements."""
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    data = task.data.frame[list(columns)].rename(columns=columns)
    unit = task.data.inputs.domain_params["unit"]
    if data.reference.nunique() < 2 or data.outcome.nunique() < 2:
        raise SpecError("Stress and strength must each vary to estimate their distributions")
    samples = pd.DataFrame(dict(Stress=data.reference, Strength=data.outcome))
    means, sd = samples.mean(), samples.std(ddof=1)
    z = (means.Strength - means.Stress) / np.hypot(sd.Strength, sd.Stress)
    reliability = FactDraft("stress_strength", "F01", "Normal probability of strength exceeding stress",
                            stats.norm.cdf(z), decimals=4, n=len(data),
                            params=dict(unit=unit, stress_mean=means.Stress, stress_sd=sd.Stress,
                                        strength_mean=means.Strength, strength_sd=sd.Strength,
                                        failure_probability=stats.norm.sf(z)))
    slope, curve = _basquin(data, unit, task.limit("confidence_level"))
    return MethodOutput([reliability, slope], dict(stress_strength=samples, fatigue=curve),
                        stats=dict(reliability=reliability.number, runouts=slope.params["runouts"], slope=slope.number))
