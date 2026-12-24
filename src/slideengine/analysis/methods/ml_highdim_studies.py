"""Explicit model and multivariate studies (MTH-233 through MTH-236)."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import silhouette_samples
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask
from .diagnostic_studies import _fact


def _column(task, role):
    return task.data.frame[task.data.domain_columns[role][0]].to_numpy()


def _binary(task):
    labels = _column(task, "outcome")
    if set(labels) != {0, 1}:
        raise SpecError("Supply both binary outcomes, coded zero and one")
    return labels.astype(int)


def _features(task):
    values = task.data.frame[task.data.features].to_numpy(float)
    if (np.ptp(values, axis=0) == 0).any():
        raise SpecError("Each feature must vary")
    return values


def _auc_interval(y, scores, level):
    # DeLong's one-curve variance from positive and negative placements.
    # Search both ends of each tied run instead of allocating a pair matrix.
    pos, neg = (np.sort(scores[y == label]) for label in (1, 0))
    if min(len(pos), len(neg)) < 2:
        raise SpecError("AUC uncertainty needs at least two examples of each class")

    def midrank(a, b):
        return (a.searchsorted(b, "left") + a.searchsorted(b, "right")) / (2 * len(a))

    wins, losses = midrank(neg, pos), midrank(pos, neg)
    variance = wins.var(ddof=1) / len(pos) + losses.var(ddof=1) / len(neg)
    auc = wins.mean()
    radius = norm.ppf((1 + level) / 2) * np.sqrt(variance)
    return auc, max(auc - radius, 0), min(auc + radius, 1)


def _calibration(y, scores, bins):
    edges = np.linspace(0, 1, bins + 1)
    groups = np.searchsorted(edges[1:-1], scores, side="left")
    means = pd.DataFrame(dict(predicted=scores, observed=y)).groupby(groups).mean().reindex(range(bins))
    counts = np.bincount(groups, minlength=bins)
    ece = (abs(means.predicted - means.observed) * counts).sum() / len(y)
    return means.assign(count=counts, bin_center=(edges[1:] + edges[:-1]) / 2, bin_width=1 / bins,
                        ece=ece, brier=np.mean((scores - y) ** 2))


def ml_ranking(task: MethodTask) -> MethodOutput:
    config = task.limit("inference.d5_ranking")
    level = task.limit("confidence_level")
    scores = _column(task, "score").astype(float)
    if (scores < 0).any() or (scores > 1).any():
        raise SpecError("Classifier scores must be probabilities")
    order = np.argsort(-scores, kind="stable")
    y, scores = _binary(task)[order], scores[order]
    auc, low, high = _auc_interval(y, scores, level)
    # Plot thresholds only at the end of tied runs. Keep every original pair for audit.
    ends = np.r_[0, np.flatnonzero(np.diff(scores)) + 1, len(y)]
    hits = np.r_[0, y.cumsum()][ends]
    fpr, tpr = (ends - hits) / (len(y) - y.sum()), hits / y.sum()
    precision = np.r_[1, hits[1:] / ends[1:]]
    ap = np.diff(tpr) @ precision[1:]
    eer = np.interp(1, fpr + tpr, fpr)
    threshold = config["threshold"]
    base = pd.DataFrame(dict(score=np.r_[np.nan, scores], label=np.r_[np.nan, y]))
    operating = (base.index == (scores >= threshold).sum()).astype(int)
    roc = base.assign(fpr=np.nan, tpr=np.nan, auc=auc, operating=operating, auc_low=low, auc_high=high)
    roc.loc[ends, ["fpr", "tpr"]] = np.column_stack([fpr, tpr])
    pr = base.assign(recall=roc.tpr, precision=np.nan, prevalence=y.mean(), ap=ap, operating=operating)
    pr.loc[ends, "precision"] = precision

    def probit(rate, n):
        floor = config["tail_count"] / n
        return norm.ppf(rate.clip(floor, 1 - floor))

    det = base.assign(fpr_z=probit(roc.fpr, len(y) - y.sum()), fnr_z=probit(1 - roc.tpr, y.sum()),
                      eer=eer, operating=operating)
    ticks = config["ticks"]
    det = pd.concat([det, pd.DataFrame(dict(tick_z=norm.ppf(ticks), tick_label=[f"{p:.0%}" for p in ticks]))], axis=1)
    bins = config["bins"]
    calibration = _calibration(y, scores, bins)
    ece, brier = calibration.ece.iat[0], calibration.brier.iat[0]
    share = ends / len(y)
    gain = base.assign(share=np.nan, gain=roc.tpr, random=np.nan, optimal=np.nan)
    gain.loc[ends, ["share", "random", "optimal"]] = np.column_stack([share, share, np.minimum(1, share / y.mean())])
    # A tied block can span the point where a perfect ranking captures every positive.
    # Keep this extra vertex separate from the actual score/label pairs.
    positives = int(y.sum())
    if positives not in ends:
        prevalence = y.mean()
        vertex = pd.DataFrame([dict(share=prevalence, gain=np.interp(prevalence, share, tpr),
                                    random=prevalence, optimal=1.)])
        gain = pd.concat([gain.iloc[:positives], vertex, gain.iloc[positives:]], ignore_index=True)
    # Linear interpolation gives a tied score block proportional credit at a decile boundary.
    deciles = np.arange(1, bins + 1) / bins
    captured = np.interp(deciles, share, tpr)
    lift = pd.DataFrame(dict(share=deciles, lift=captured / deciles))
    # Attach each lift to the observation crossing its decile cutoff. Use
    # integer ceilings so rounding cannot move an exact boundary by one row.
    lift.index = (np.arange(1, bins + 1) * len(y) + bins - 1) // bins
    lift = base.iloc[1:].join(lift).reset_index(drop=True)
    tables = dict(roc_eval=roc, pr_eval=pr, det_eval=det, score_calibration=calibration,
                  ranking_gain=gain, ranking_lift=lift)
    facts = [
        _fact(task, "roc_eval", auc, ci=(low, high), ci_level=level, ci_kind="confidence",
              params=dict(interval_method="DeLong normal", threshold=threshold)),
        _fact(task, "pr_eval", ap, params=dict(prevalence=y.mean(), threshold=threshold)),
        _fact(task, "det_eval", eer, params=dict(threshold=threshold, tail_count=config["tail_count"])),
        _fact(task, "score_calibration", ece, digits="probability", params=dict(brier=brier, bins=bins)),
        _fact(task, "ranking_gain", captured[0], params=dict(share=deciles[0])),
        _fact(task, "ranking_lift", lift.lift.dropna().iat[0], params=dict(share=deciles[0])),
    ]
    return MethodOutput(facts, tables, stats=dict(worse_brier=bool(brier >= y.mean() * (1 - y.mean()))))


def _rug_curve(x, y, observed, feature):
    return pd.concat([pd.DataFrame(dict(part="curve", x=x, y=y)),
                      pd.DataFrame(dict(part="rug", x=observed))], ignore_index=True).assign(feature=feature)


def ml_explain(task: MethodTask) -> MethodOutput:
    config = task.limit("inference.d5_explanation")
    x = _features(task)
    names = np.asarray(task.data.features)
    model = LinearRegression().fit(x, _column(task, "outcome"))
    base = model.predict(x.mean(axis=0, keepdims=True))[0]
    predictions = model.predict(x)
    # Interventional SHAP and partial dependence are exact for this additive model.
    contributions = (x - x.mean(axis=0)) * model.coef_
    order = np.argsort(abs(contributions).mean(axis=0), kind="stable")
    paths = pd.DataFrame(dict(observation=np.repeat(np.arange(1, len(x) + 1), len(names)),
                              feature=np.tile(names[order], len(x)), shap_value=contributions[:, order].ravel(),
                              base_value=base, prediction=predictions.repeat(len(names)),
                              cumulative=(base + contributions[:, order].cumsum(axis=1)).ravel()))
    a, b = x[:, 0], x[:, 1]
    grid = np.linspace(x.min(axis=0), x.max(axis=0), config["grid"])
    pdp = base + (grid[:, 0] - a.mean()) * model.coef_[0]
    xx, yy = np.meshgrid(grid[:, 0], grid[:, 1])
    zz = pdp + (yy - b.mean()) * model.coef_[1]
    surface = pd.concat([pd.DataFrame(dict(part="grid", x=xx.ravel(), y=yy.ravel(), z=zz.ravel())),
                         pd.DataFrame(dict(part="points", x=a, y=b))], ignore_index=True)
    sample = min(config["ice_rows"], len(x))
    chosen = np.linspace(0, len(x) - 1, sample, dtype=int)
    individual = [pd.DataFrame(dict(x=grid[:, 0], y=pdp, series="Average"))]
    for i in chosen:
        curve = predictions[i] + (grid[:, 0] - a[i]) * model.coef_[0]
        individual.append(pd.DataFrame(dict(x=grid[:, 0], y=curve, series=f"Case {i + 1}")))

    # First-order ALE: every conditional difference in a bin is slope times bin width.
    # Center by the empirical mean of interpolated effects, not the mean of grid vertices.
    edges = np.unique(np.quantile(a, np.linspace(0, 1, config["intervals"] + 1)))
    ale = np.r_[0, np.cumsum(np.diff(edges) * model.coef_[0])]
    ale -= np.interp(a, edges, ale).mean()
    tables = dict(local_force=paths.iloc[:len(names)].copy(), decision_paths=paths,
                  mean_response=_rug_curve(grid[:, 0], pdp, a, names[0]),
                  joint_response=surface.assign(x_name=names[0], y_name=names[1]),
                  individual_response=pd.concat(individual, ignore_index=True).assign(feature=names[0]),
                  local_effect=_rug_curve(edges, ale, a, names[0]))
    values = [predictions[0], predictions.mean(), np.ptp(pdp), np.ptp(zz), pdp[-1], np.ptp(ale)]
    facts = [_fact(task, key, value, unit=task.measure.unit,
                   params=dict(model="LinearRegression", features=names.tolist(), base_value=base))
             for key, value in zip(tables, values)]
    facts += _global_importance(task, names[order[::-1]], abs(contributions).mean(axis=0)[order[::-1]])
    facts.append(FactDraft("fit", "F01", "Share of the outcome variation the model explains in the rows it was fitted to",
                           100 * model.score(x, _column(task, "outcome")), unit="%", n=len(x),
                           decimals=task.limit("display.decimals")["percent"], params=dict(model="LinearRegression")))
    return MethodOutput(facts, tables, stats=dict(collinear=bool(model.rank_ < len(names))))


def _global_importance(task, names, sizes):
    """What the whole model leans on: one fact per feature, the largest mean absolute contribution first."""
    facts = []
    for rank, (name, size) in enumerate(zip(names, sizes), 1):
        definition = f"{'Largest mean' if rank == 1 else 'Mean'} absolute contribution to the predictions ({name})"
        facts.append(FactDraft(f"importance.{name}", "F01", definition, size, unit=task.measure.unit, n=len(task.data.frame),
                               decimals=task.limit("display.decimals")["statistic"], aggregation="mean", focus=[("feature", name)],
                               params=dict(rank=rank, of=len(names), order=list(names))))
    return facts


def _regions(task, x, y, config):
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, y)
    pad = np.ptp(x, axis=0) * config["padding"]
    axes = np.linspace(x.min(axis=0) - pad, x.max(axis=0) + pad, config["grid"])
    xx, yy = np.meshgrid(*axes.T)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    threshold = task.limit("inference.d5_ranking")["threshold"]
    prediction = model.predict_proba(grid)[:, 1]
    surface = pd.DataFrame(dict(part="grid", feature_a=grid[:, 0], feature_b=grid[:, 1],
                                label=(prediction >= threshold).astype(int), probability=prediction))
    observed = pd.DataFrame(dict(part="points", feature_a=x[:, 0], feature_b=x[:, 1],
                                 label=y, probability=model.predict_proba(x)[:, 1]))
    regions = pd.concat([surface, observed], ignore_index=True)
    a, b = task.data.features
    return regions.assign(threshold=threshold, x_name=a, y_name=b), ((observed.probability >= threshold) == y).mean()


def _search(x, y, config, folds, seed):
    # Learn the scaling inside each fold to avoid leaking held-out observations.
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    search = GridSearchCV(make_pipeline(StandardScaler(), SVC()),
                          dict(svc__C=config["penalty"], svc__gamma=config["gamma"]),
                          scoring="accuracy", cv=cv, refit=False, error_score="raise").fit(x, y)
    results = search.cv_results_
    return pd.DataFrame(dict(label=[f"Trial {i + 1}" for i in range(len(results["params"]))],
                             regularization=results["param_svc__C"].astype(float),
                             gamma=results["param_svc__gamma"].astype(float),
                             accuracy=results["mean_test_score"]))


def ml_inspection(task: MethodTask) -> MethodOutput:
    config = task.limit("inference.d5_inspection")
    seed, folds = task.limit("random_seed"), task.limit("modeling.folds")
    x, y = _features(task), _binary(task)
    if x.shape[1] != 2 or np.bincount(y).min() < folds:
        raise SpecError("Inspection requires two features and both classes in every validation fold")
    k = config["clusters"]
    if len(np.unique(x, axis=0)) < k or k >= len(x):
        raise SpecError("Silhouette needs distinct centroids and more observations than clusters")
    tokens = pd.DataFrame(dict(unit=_column(task, "series"), attribution=_column(task, "score")))
    regions, accuracy = _regions(task, x, y, config)
    trials = _search(x, y, config, folds, seed)
    scaled = StandardScaler().fit_transform(x)
    labels = KMeans(k, random_state=seed, n_init=task.limit("modeling.n_init"),
                    max_iter=task.limit("modeling.kmeans_max_iter")).fit_predict(scaled)
    silhouette = silhouette_samples(scaled, labels)
    profile = pd.DataFrame(dict(observation=np.arange(1, len(y) + 1), silhouette=silhouette,
                                cluster=labels + 1, mean_score=silhouette.mean(), size=np.bincount(labels)[labels]))
    tables = dict(token_weights=tokens, class_regions=regions, search_trials=trials, cluster_profile=profile)
    facts = [
        _fact(task, "token_weights", tokens.attribution.abs().max(), params=dict(baseline="neutral")),
        _fact(task, "class_regions", accuracy, params=dict(model="LogisticRegression", evaluation="training")),
        _fact(task, "search_trials", trials.accuracy.max(), params=dict(model="RBF SVC", folds=folds, seed=seed)),
        _fact(task, "cluster_profile", silhouette.mean(), params=dict(k=k, seed=seed, standardized=True)),
    ]
    return MethodOutput(facts, tables, stats=dict(low_separation=bool(silhouette.mean() <= 0)))


def _components(x, names, ids, scale):
    model = PCA(n_components=2, svd_solver="full").fit(x)
    scores = model.transform(x)
    loadings = model.components_.T * np.sqrt(model.explained_variance_)
    factor = scale * np.linalg.norm(scores, axis=1).max() / np.linalg.norm(loadings, axis=1).max()
    arrows = loadings * factor
    observations = pd.DataFrame(dict(part="scores", label=ids, x=scores[:, 0], y=scores[:, 1]))
    vectors = pd.DataFrame(dict(part="loadings", label=names, x=arrows[:, 0], y=arrows[:, 1]))
    vx, vy = model.explained_variance_ratio_
    return pd.concat([observations, vectors], ignore_index=True).assign(variance_x=vx, variance_y=vy), factor


def _ward(x, ids):
    tree = linkage(x, method="ward")
    order = leaves_list(tree)
    positions = np.arange(len(ids))
    leaves = pd.DataFrame(dict(part="leaves", x0=positions, y0=0., label=ids[order]))
    coordinates = {node: (i, 0.) for i, node in enumerate(order)}
    segments = []
    for node, (left, right, height, _) in enumerate(tree, start=len(ids)):
        x0, y0 = coordinates[int(left)]
        x1, y1 = coordinates[int(right)]
        segments.extend([(x0, y0, x0, height), (x0, height, x1, height), (x1, height, x1, y1)])
        coordinates[node] = ((x0 + x1) / 2, height)
    lines = pd.DataFrame(segments, columns=["x0", "y0", "x1", "y1"]).assign(part="segments")
    previous, height = tree[-2:, 2]
    cut = (previous + height) / 2 if previous < height else np.nan
    table = pd.concat([leaves, lines], ignore_index=True).assign(cut=cut)
    return table[["part", "x0", "y0", "x1", "y1", "label", "cut"]], height, bool(previous == height)


def _andrews(scaled, names, ids, groups, samples):
    t = np.linspace(-np.pi, np.pi, samples)
    basis = [np.full_like(t, 1 / np.sqrt(2))]
    for j in range(1, len(names)):
        wave = np.sin if j % 2 else np.cos
        basis.append(wave(((j + 1) // 2) * t))
    return pd.DataFrame(dict(observation=np.repeat(ids, samples), group=np.repeat(groups, samples),
                             t=np.tile(t, len(ids)), value=(scaled @ basis).ravel(), variable_order=", ".join(names)))


def _radial(x, names, ids, groups):
    phase = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
    anchors = np.column_stack([np.cos(phase), np.sin(phase)])
    weights = (x - x.min(axis=0)) / np.ptp(x, axis=0)
    totals = weights.sum(axis=1, keepdims=True)
    # An observation at every coordinate minimum exerts no spring force.
    normalized = np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)
    points = normalized @ anchors
    return pd.concat([pd.DataFrame(dict(part="points", group=groups, label=ids, x=points[:, 0], y=points[:, 1])),
                      pd.DataFrame(dict(part="anchors", label=names, x=anchors[:, 0], y=anchors[:, 1]))],
                     ignore_index=True)


def highdim_structure(task: MethodTask) -> MethodOutput:
    config = task.limit("inference.d5_projection")
    x, names = _features(task), task.data.features
    ids, groups = _column(task, "unit_id"), _column(task, "group")
    if len(ids) < 3 or len(pd.unique(ids)) != len(ids):
        raise SpecError("Ward cuts require at least three uniquely identified observations")
    if len(names) > config["max_features"]:
        raise SpecError("Too many features for RadViz anchors")
    scaled = StandardScaler().fit_transform(x)
    components, factor = _components(scaled, names, ids, config["arrow_scale"])
    tree, height, tied = _ward(scaled, ids)
    tables = dict(component_map=components, ward_tree=tree,
                  fourier_profiles=_andrews(scaled, names, ids, groups, config["samples"]),
                  radial_map=_radial(x, names, ids, groups))
    facts = [
        _fact(task, "component_map", components.variance_x.iat[0] + components.variance_y.iat[0],
              params=dict(standardized=True, loading_scale=factor)),
        _fact(task, "ward_tree", height, params=dict(metric="Euclidean", method="Ward", standardized=True)),
        _fact(task, "fourier_profiles", len(x), digits="count", params=dict(features=names, standardized=True)),
        _fact(task, "radial_map", len(names), digits="count", params=dict(features=names, normalization="min-max")),
    ]
    return MethodOutput(facts, tables, stats=dict(tied_merges=tied))
