"""Explicit studies for distribution diagnostics and uncertainty (MTH-225 through MTH-228)."""

import numpy as np

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask
from ..registry import load_method_registry
from . import stats_diag, stats_reuse


def _observations(task):
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    return task.data.frame[list(columns)].rename(columns=columns)


def _fact(task, key, number, *, digits="statistic", **kwargs):
    if not np.isfinite(number):
        raise SpecError(f"Cannot estimate {key} with these observations")
    table = load_method_registry().get(task.ref.id).implementation.tables[key]
    return FactDraft(key, "F01", table.description, number, n=len(task.data.frame),
                     decimals=task.limit("display.decimals")[digits], **kwargs)


def dist_prob(task: MethodTask) -> MethodOutput:
    data = _observations(task).rename(columns={"visit": "period"})
    family = task.data.inputs.domain_params["distribution"]
    plots = stats_diag.probability_tables(data, family)
    pp = plots["pp"]
    tables = dict(normal_match=plots["normal"], sample_match=plots["two_sample"],
                  probability_gap=pp, probability_fit=plots["chosen"], observed_sequence=plots["sequence"])
    censored = int(plots["chosen"].n_censored.iat[0])
    facts = [
        _fact(task, "normal_match", plots["normal"].r.iat[0]),
        _fact(task, "sample_match", data.outcome.median() - data.reference.median(), unit=task.measure.unit),
        _fact(task, "probability_gap", (pp.observed_q - pp.expected_q).abs().max()),
        _fact(task, "probability_fit", plots["chosen"].r.iat[0],
              params=dict(distribution=family, censored=censored)),
        _fact(task, "observed_sequence", data.outcome.mean(), unit=task.measure.unit),
    ]
    return MethodOutput(facts, tables, stats=dict(censored_times=censored > 0))


def reg_diag(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    family = task.data.inputs.domain_params["family"]
    panels = stats_diag.regression(data)
    mosaic = stats_reuse.mosaic(data)
    counts = stats_diag.rootogram(data, family, task.limit("inference.root_max_bins"))
    minimum = data.group.value_counts().min() * data.series.value_counts().min() / len(data)
    facts = [
        _fact(task, "residual_panel", np.sqrt(panels.residual.pow(2).mean()), unit=task.measure.unit),
        _fact(task, "count_mosaic", mosaic.residual.abs().max(), params=dict(min_expected=minimum)),
        _fact(task, "count_fit", data["count"].mean(), params=dict(family=family)),
    ]
    tables = dict(residual_panel=panels, count_mosaic=mosaic, count_fit=counts)
    return MethodOutput(facts, tables, stats=dict(sparse_mosaic=minimum < task.limit("two_groups.expected_count_min")))


def group_est(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    level = task.limit("confidence_level")
    seed = task.limit("random_seed")
    repetitions = task.limit("inference.paired_resamples")
    paired = stats_reuse.paired(data, level)
    cloud = stats_reuse.raincloud(data)
    estimate = stats_diag.estimation(data, level, seed, repetitions)
    summary = estimate.loc[estimate.part == "estimate"].iloc[0]
    ranks = stats_diag.critical_difference(data, level)
    tied = ranks.duplicated(["block", "value"]).any()
    facts = [
        _fact(task, "paired_estimate", summary.value, unit=task.measure.unit,
              ci=(summary.lower, summary.upper), ci_level=level, ci_kind="confidence",
              params=dict(seed=seed, repetitions=repetitions, interval_method="paired percentile bootstrap")),
        _fact(task, "raincloud", data.paired_measurement.median(), unit=task.measure.unit),
        _fact(task, "paired_change", paired.difference.iat[0], unit=task.measure.unit,
              ci=(paired.lower.iat[0], paired.upper.iat[0]), ci_level=level, ci_kind="confidence",
              params=dict(interval_method="paired Student t")),
        _fact(task, "rank_gap", ranks.cd.iat[0], params=dict(friedman=ranks.friedman.iat[0],
              p=ranks.p.iat[0], level=level, ranking="lower is better")),
    ]
    tables = dict(paired_estimate=estimate, raincloud=cloud, paired_change=paired, rank_gap=ranks)
    return MethodOutput(facts, tables, stats=dict(tied_blocks=bool(tied)))


def unc_curves(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    level = task.limit("confidence_level")
    threshold = task.data.inputs.domain_params["threshold"]
    curves = stats_diag.functional(data, task.limit("inference.central_fraction"),
                                   task.limit("inference.fence_factor"))
    outliers = curves.loc[curves.outlier == "yes", "curve"].nunique()
    tail = stats_reuse.exceedance(data, threshold)
    ellipse = stats_reuse.ellipse(data, level)
    medians = data.groupby("group", observed=True).outcome.median()
    tables = dict(half_eye=stats_reuse.eye(data, level), pooled_eye=stats_reuse.eye(data.assign(group="All"), level),
                  gradient_bands=stats_diag.gradient(data, task.limit("inference.gradient_strips")),
                  tail_probability=tail, curve_depth=curves, joint_region=ellipse)
    facts = [
        _fact(task, "half_eye", medians.max(), unit=task.measure.unit),
        _fact(task, "pooled_eye", data.outcome.median(), unit=task.measure.unit),
        _fact(task, "gradient_bands", medians.max() - medians.min(), unit=task.measure.unit),
        _fact(task, "tail_probability", tail.probability.iat[0], params=dict(threshold=threshold)),
        _fact(task, "curve_depth", outliers, digits="count", params=dict(curves=data.series.nunique())),
        _fact(task, "joint_region", data.outcome.corr(data.reference), params=dict(level=level)),
    ]
    return MethodOutput(facts, tables, stats=dict(flagged_curves=outliers > 0))
