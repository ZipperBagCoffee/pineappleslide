"""Clinical and genomic studies with one reproducible sheet per chart."""

import math
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, ward
from scipy.special import expit
from scipy.stats import beta, chi2, norm, zscore
from sklearn.linear_model import LogisticRegression

from ...specs import SpecError
from ..base import MethodOutput, MethodTask
from .diagnostic_studies import _fact, _observations


def _life(rows):
    # Withdrawals at an event time still belong to that risk set.
    counts = rows.groupby("outcome").event.agg(["size", "sum"])
    risk = len(rows) - counts["size"].cumsum() + counts["size"]
    jump = counts["sum"] / risk
    return pd.DataFrame(dict(duration=counts.index, event=counts["sum"], at_risk=risk,
                             survival=(1 - jump).cumprod(), cumulative_hazard=jump.cumsum(),
                             variance=(jump / risk).cumsum())).reset_index(drop=True)


def _steps(life, group):
    origin = dict(duration=0, event=0, survival=1., cumulative_hazard=0., variance=0.)
    return pd.concat([pd.DataFrame([origin]), life], ignore_index=True).assign(part="km_curve", group=group)


def _risk(rows, times, group, cause=None):
    def before(subset):
        return np.searchsorted(np.sort(subset.outcome), times, side="left")

    events = rows[rows.event == 1]
    if cause is not None:
        events = events[events.series == cause]
    return pd.DataFrame(dict(part="at_risk", duration=times, group=group,
                             at_risk=len(rows) - before(rows), censored_cumulative=before(rows[rows.event == 0]),
                             events_cumulative=before(events)))


def _survival_bins(data, tau, bins):
    calibration = []
    for _, rows in data.groupby(pd.qcut(data.score, bins, duplicates="drop"), observed=True):
        if rows.outcome.max() < tau:
            raise SpecError("Calibration bins require follow-up through the evaluation time")
        life = _life(rows)
        observed = life.loc[life.duration <= tau, "survival"]
        calibration.append((rows.score.mean(), observed.iat[-1] if len(observed) else 1., tau, len(rows)))
    if len(calibration) < 2:
        raise SpecError("Survival calibration requires distinct predicted probabilities")
    return pd.DataFrame(calibration, columns=["predicted", "observed", "evaluation_time", "count"])


def survival(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    params = task.data.inputs.domain_params
    tau = params["tau"]
    if (data.outcome <= 0).any() or not data.event.isin([0, 1]).all() or not data.score.between(0, 1).all():
        raise SpecError("Supply positive follow-up, binary events and survival probabilities")
    arms = list(data.groupby("group", sort=True))
    if len(arms) != 2 or any(rows.outcome.max() < tau for _, rows in arms):
        raise SpecError("Both arms must be observed through tau")
    causes = data.loc[data.event == 1, "series"].unique()
    if len(causes) < 2:
        raise SpecError("Competing incidence needs distinct causes of failure")
    level = task.limit("confidence_level")
    z = norm.ppf((1 + level) / 2)
    times = np.linspace(0, data.outcome.max(), params["risk_ticks"])
    incidence, hazards, restricted = [], [], []
    for name, rows in arms:
        steps = _steps(_life(rows), name)
        incidence.extend([steps.assign(cumulative_incidence=1 - steps.survival), _risk(rows, times, name)])
        radius = z * np.sqrt(steps.variance)
        hazard = steps.cumulative_hazard
        hazards.append(steps.assign(ci_low=(hazard - radius).clip(lower=0), ci_high=hazard + radius, ci_level=level))
        area = np.diff(steps.duration.clip(upper=tau)) @ steps.survival.to_numpy()[:-1]
        restricted.append(steps.assign(tau=tau, rmst=area))
    difference = restricted[0].rmst.iat[0] - restricted[1].rmst.iat[0]

    # Aalen–Johansen weights cause-specific jumps by prior all-cause survival.
    life = _life(data)
    competing = []
    for cause in causes:
        failures = data[(data.event == 1) & (data.series == cause)].groupby("outcome").size()
        counts = life.duration.map(failures).fillna(0)
        cif = (life.survival.shift(fill_value=1) * counts / life.at_risk).cumsum()
        curve = _steps(life.assign(event=counts), cause).assign(cumulative_incidence=np.r_[0., cif])
        competing.extend([curve, _risk(data, times, cause, cause)])

    columns = ["part", "duration", "event", "group"]
    risk_columns = columns + ["cumulative_incidence", "at_risk", "censored_cumulative", "events_cumulative"]
    cumulative = pd.concat(incidence, ignore_index=True)[risk_columns]
    competing = pd.concat(competing, ignore_index=True)[risk_columns]
    hazards = pd.concat(hazards, ignore_index=True)[columns + ["cumulative_hazard", "ci_low", "ci_high", "ci_level"]]
    rmst = pd.concat(restricted, ignore_index=True)[columns + ["survival", "tau", "rmst"]]
    rmst["rmst_difference"] = difference
    calibrated = _survival_bins(data, tau, params["bins"])
    tables = dict(all_incidence=cumulative, cause_incidence=competing, accumulated_hazard=hazards,
                  survival_fit=calibrated, restricted_time=rmst)
    gap = np.average(abs(calibrated.predicted - calibrated.observed), weights=calibrated["count"])
    facts = [
        _fact(task, "all_incidence", cumulative.cumulative_incidence.max()),
        _fact(task, "cause_incidence", competing.cumulative_incidence.max()),
        _fact(task, "accumulated_hazard", hazards.cumulative_hazard.max(), params=dict(interval_level=level)),
        _fact(task, "survival_fit", gap, params=dict(evaluation_time=tau)),
        _fact(task, "restricted_time", difference, params=dict(tau=tau, first_arm=arms[0][0], second_arm=arms[1][0])),
    ]
    return MethodOutput(facts, tables, stats=dict(empty_arm=any(not rows.event.any() for _, rows in arms)))


def safety(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    if data.series.duplicated().any():
        raise SpecError("Supply one record per adverse event")
    rates, variances = [], []
    for events, n in [(data.outcome, data["count"]), (data.event_count, data.reference)]:
        if (n <= 0).any() or not events.between(0, n).all() or (n % 1).any() or (events % 1).any():
            raise SpecError("Arm counts must be integers from zero to the arm size")
        p = events / n
        rates.append(p)
        variances.append(p * (1 - p) / n)
    a, b = rates
    level = task.limit("confidence_level")
    radius = norm.ppf((1 + level) / 2) * np.sqrt(sum(variances))
    diff = a - b
    forest = pd.DataFrame(dict(event=data.series, rate_a=a, rate_b=b, risk_difference=diff,
                               lower=diff - radius, upper=diff + radius))
    paired = pd.DataFrame(dict(x=b, y=a, label=data.series))
    facts = [_fact(task, "paired_rates", diff.mean()),
             _fact(task, "adverse_rates", diff.abs().max(), params=dict(interval_level=level))]
    return MethodOutput(facts, dict(paired_rates=paired, adverse_rates=forest),
                        stats=dict(boundary_rate=any(p.isin([0, 1]).any() for p in rates)))


def response(task: MethodTask) -> MethodOutput:
    data = _observations(task).sort_values(["unit_id", "visit"])
    if data.duplicated(["unit_id", "visit"]).any() or (data.outcome < 0).any() or not data.event.isin([0, 1]).all():
        raise SpecError("Supply unique patient visits, nonnegative sizes and binary lesion flags")
    markers, paths = [], []
    for patient, rows in data.groupby("unit_id"):
        end = rows.visit.iat[-1]
        if rows.visit.iat[0] != 0 or rows.outcome.iat[0] <= 0 or end <= 0:
            raise SpecError("Each patient needs positive baseline size at time zero and follow-up")
        if rows[["group", "series"]].nunique().max() != 1:
            raise SpecError("Arm and best response must be constant for each patient")
        annotations = rows[rows.text != "Visit"]
        if not annotations.text.isin(["Start", "End", "Ongoing"]).all():
            raise SpecError("Unknown response marker")
        if annotations.empty:
            markers.append((patient, end, np.nan, None, rows.group.iat[0]))
        for row in annotations.itertuples():
            if row.text == "Ongoing" and row.visit != end:
                raise SpecError("Mark ongoing status only at last follow-up")
            markers.append((patient, end, row.visit, row.text, row.group))
        paths.append(pd.DataFrame(dict(series=patient, x=rows.visit, y=100 * (rows.outcome / rows.outcome.iat[0] - 1),
                                       flag=rows.event, best_response=rows.series)))
    timeline = pd.DataFrame(markers, columns=["row", "end", "marker_at", "marker_kind", "color"])
    paths = pd.concat(paths, ignore_index=True)
    facts = [_fact(task, "patient_course", data.groupby("unit_id").visit.max().median()),
             _fact(task, "lesion_change", paths.y.min(), unit="%")]
    return MethodOutput(facts, dict(patient_course=timeline, lesion_change=paths),
                        stats=dict(uneven_visits=data.groupby("unit_id").size().nunique() > 1))


def trial(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    if not data.post.isin([0, 1, 2]).all() or not data.outcome.isin([0, 1]).all():
        raise SpecError("Supply last completed stage codes and binary outcomes")
    flow = []
    for arm, rows in data.groupby("group"):
        for stage, label in enumerate(["Allocated", "Treated", "Analysed"]):
            reasons = rows.loc[rows.post == stage - 1, "text"].unique()
            flow.append((label, arm, int((rows.post >= stage).sum()), ", ".join(reasons)))
    flow = pd.DataFrame(flow, columns=["stage", "group", "count", "reason"])
    flow["stage"] = pd.Categorical(flow.stage, categories=flow.stage.unique(), ordered=True)
    included = data[data.post == 2]
    x = included[["predictor", "reference"]].to_numpy()
    if included.outcome.nunique() != 2 or (np.ptp(x, axis=0) == 0).any():
        raise SpecError("Analysed cases need both outcomes and varying predictors")
    model = LogisticRegression().fit(x, included.outcome)
    coef = model.coef_[0]
    start, stop = x.min(axis=0), x.max(axis=0)
    contribution = np.ptp(x, axis=0) * abs(coef)
    if contribution.min() == 0:
        raise SpecError("A flat predictor cannot define a points scale")
    # SPC-120 sets the largest contribution to a hundred points.
    scale = 100 / contribution.max()
    minimum = model.intercept_[0] + np.minimum(start * coef, stop * coef).sum()
    ticks = task.data.inputs.domain_params["ticks"]
    marks = [("reference", "Points", p, p) for p in np.linspace(0, 100, ticks)]
    for i, role in enumerate(["predictor", "reference"]):
        name = task.data.domain_columns[role][0].replace("_", " ").capitalize()
        for value in np.linspace(start[i], stop[i], ticks):
            points = (value - (start[i] if coef[i] > 0 else stop[i])) * coef[i] * scale
            marks.append(("predictor", name, value, points))
    total = contribution.sum() * scale
    for p in np.linspace(0, total, ticks):
        marks.append(("total", "Probability", expit(minimum + p / scale), p))
    points = pd.DataFrame(marks, columns=["part", "variable", "value", "points"])
    facts = [_fact(task, "trial_flow", len(included), digits="count"), _fact(task, "risk_points", points.value.iat[-1])]
    return MethodOutput(facts, dict(trial_flow=flow, risk_points=points),
                        stats=dict(reduced_sample=len(included) < len(data)))



def loci(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    p = data.outcome
    if (p <= 0).any() or (p > 1).any() or (data["count"] < 0).any():
        raise SpecError("Loci need nonnegative coordinates and probabilities in (0, 1]")
    cutoff = task.limit("significance_level") / len(p)
    scan = pd.DataFrame(dict(chromosome=data.series, position=data["count"], p_value=p,
                             threshold=-np.log10(cutoff), label=data.gene.where(p <= cutoff, ""),
                             locus=data.gene))
    if not (p <= cutoff).any():
        peak = p.idxmin()
        scan.loc[peak, "label"] = data.gene.loc[peak]
    # Uniform order statistics are Beta(i, n + 1 - i). The negative log reverses the bounds.
    level = task.limit("confidence_level")
    rank = np.arange(1, len(p) + 1)
    lo, hi = beta.interval(level, rank, len(p) + 1 - rank)
    inflation = np.median(chi2.isf(p, 1)) / chi2.median(1)
    values = np.sort(p)
    quantiles = pd.DataFrame(dict(value=values, expected_q=-np.log10(rank / (len(p) + 1)),
                                  observed_q=-np.log10(values), lower=-np.log10(hi),
                                  upper=-np.log10(lo), inflation=inflation))
    facts = [
        _fact(task, "locus_scan", int((p <= cutoff).sum()), digits="count", params=dict(cutoff=cutoff)),
        _fact(task, "null_quantiles", inflation, params=dict(interval_level=level)),
    ]
    return MethodOutput(facts, dict(locus_scan=scan, null_quantiles=quantiles),
                        stats=dict(tied_loci=not p.is_unique))


def _expression_tree(values, part):
    merges = ward(values)
    tree = dendrogram(merges, no_plot=True)
    segments = []
    for xs, ys in zip(tree["icoord"], tree["dcoord"]):
        # scipy dendrogram puts leaf centers at 5, 15, ... in display order.
        x = (np.array(xs) - 5) / 10
        segments.extend(dict(part=part, x1=a, y1=b, x2=c, y2=d)
                        for a, b, c, d in zip(x, ys, x[1:], ys[1:]))
    return tree["leaves"], segments, merges[-1, 2]


def _expression_map(matrix, groups):
    scaled = pd.DataFrame(zscore(matrix.to_numpy(), axis=1), index=matrix.index, columns=matrix.columns)
    rows, row_tree, _ = _expression_tree(scaled.to_numpy(), "row_tree")
    cols, col_tree, distance = _expression_tree(scaled.to_numpy().T, "column_tree")
    grid = scaled.iloc[rows, cols]
    cells = pd.DataFrame(dict(part="cell", row=grid.index.repeat(len(cols)),
                              column=np.tile(grid.columns, len(rows)), value=grid.to_numpy().ravel(),
                              column_group=np.tile(groups.loc[grid.columns], len(rows))))
    result = pd.concat([cells, pd.DataFrame(row_tree + col_tree)], ignore_index=True)
    return result.assign(method="Row z-score · Euclidean distance · Ward linkage"), distance


def _set_enrichment(contrast, membership, config):
    """Weighted running sum under gene-set permutations for a single prespecified set."""
    ranked = contrast.sort_values(ascending=False, kind="stable")
    metric = ranked.to_numpy()
    selected = membership.loc[ranked.index].to_numpy(dtype=int)
    n, hits = len(metric), int(selected.sum())
    if hits == 0 or hits == n:
        raise SpecError("Enrichment needs genes inside and outside the set")

    def walk(indices):
        weights = np.abs(metric[indices])
        increments = np.full(n, -1 / (n - hits))
        increments[indices] = weights / weights.sum() if weights.sum() else 1 / hits
        running = increments.cumsum()
        return running, running[np.argmax(abs(running))]

    curve, score = walk(np.flatnonzero(selected))
    budget = config["permutations"]
    if n <= budget and math.comb(n, hits) <= budget:
        sets = (list(subset) for subset in combinations(range(n), hits))
        correction = 0
    else:
        rng = np.random.default_rng(config["seed"])
        sets = (rng.choice(n, size=hits, replace=False) for _ in range(budget))
        correction = 1  # Include the observed statistic in the Monte Carlo tail.
    null = np.array([walk(indices)[1] for indices in sets])
    same_sign = abs(null[np.sign(null) == np.sign(score)])
    if not len(same_sign):
        raise SpecError("The null sample has no scores with the observed sign")
    nes = score / same_sign.mean()
    # For one prespecified set, BH correction leaves the one-sided tail probability unchanged.
    fdr = ((same_sign >= abs(score)).sum() + correction) / (len(same_sign) + correction)
    return pd.DataFrame(dict(rank=np.arange(1, n + 1), running_score=curve, in_set=selected,
                             rank_metric=metric, gene=ranked.index, nes=nes, fdr=fdr))


def expression(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    if data.duplicated(["gene", "series"]).any() or data.groupby("series").group.nunique().max() != 1:
        raise SpecError("Each sample needs one group and one observation per gene")
    if not data.score.isin([0, 1]).all() or data.groupby("gene").score.nunique().max() != 1:
        raise SpecError("Each gene needs consistent binary set membership")
    groups = data.groupby("series", sort=False).group.first()
    if groups.nunique() != 2 or groups.value_counts().min() < 2:
        raise SpecError("Supply two groups with replicates for expression distributions")
    matrix = data.pivot(index="gene", columns="series", values="outcome")
    if len(matrix) < 2 or matrix.isna().any().any() or (matrix.nunique(axis=1) < 2).any():
        raise SpecError("Supply a complete matrix with at least two varying gene profiles")
    heatmap, distance = _expression_map(matrix, groups)
    violins = data.rename(columns={"series": "sample", "outcome": "value"})[["gene", "group", "value", "sample"]]
    baseline, comparison = groups.unique()
    means = data.groupby(["gene", "group"]).outcome.mean().unstack()
    contrast = means[comparison] - means[baseline]
    scores = _set_enrichment(contrast, data.groupby("gene").score.first(), task.limit("inference.d6_enrichment"))
    alterations = data.rename(columns={"series": "sample", "text": "alteration"})[["gene", "sample", "alteration"]]
    share = data.text.ne("Wild type").groupby(data.series).any().mean()
    facts = [
        _fact(task, "expression_map", distance),
        _fact(task, "expression_groups", abs(contrast).max()),
        _fact(task, "set_enrichment", scores.nes.iat[0], params=dict(fdr=scores.fdr.iat[0],
              baseline=str(baseline), comparison=str(comparison))),
        _fact(task, "alteration_map", share, digits="probability"),
    ]
    tables = dict(expression_map=heatmap, expression_groups=violins, set_enrichment=scores,
                  alteration_map=alterations)
    return MethodOutput(facts, tables, stats=dict(tied_contrasts=not contrast.is_unique))


def _symbol_information(strings):
    if (not all(isinstance(s, str) and s and not any(c.isspace() for c in s) for s in strings)
            or strings.str.len().nunique() != 1):
        raise SpecError("Supply nonempty aligned strings of equal width without whitespace")
    alphabet = sorted(set().union(*strings))
    if len(alphabet) < 2:
        raise SpecError("The alignment must contain multiple symbols")
    rows = []
    for position, column in enumerate(zip(*strings), start=1):
        counts = Counter(column)
        # Each glyph gets its share of divergence from the uniform reference alphabet.
        p = np.array([counts[symbol] for symbol in alphabet]) / len(strings)
        observed = p[p > 0]
        bits = max(0., observed @ np.log2(observed * len(alphabet)))
        rows.extend((position, symbol, height, counts[symbol]) for symbol, height in zip(alphabet, p * bits))
    return pd.DataFrame(rows, columns=["position", "symbol", "information", "count"])


def links(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    symbols = _symbol_information(data.text)
    peak = symbols.groupby("position").information.sum().max()
    if (data["count"] < 0).any() or (data.reference <= data["count"]).any() or (data.score < 0).any():
        raise SpecError("Links require nonnegative coordinates and positive interval widths")
    table = pd.DataFrame(dict(chromosome=data.series, start=data["count"], end=data.reference,
                              target_chromosome=data.group, target_position=data.score, value=data.outcome))
    share = table.chromosome.ne(table.target_chromosome).mean()
    repeated = table.drop(columns="value").duplicated().any()
    facts = [_fact(task, "symbol_information", peak), _fact(task, "interval_links", share, digits="probability")]
    return MethodOutput(facts, dict(symbol_information=symbols, interval_links=table),
                        stats=dict(repeated_links=bool(repeated)))
