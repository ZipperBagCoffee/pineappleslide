"""Model diagnostics from explicit designs. Fitting, evaluation and explanations share one holdout."""

from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, Ridge
from sklearn.manifold import MDS, TSNE, trustworthiness
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve, silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.api import GLM, add_constant, families
from statsmodels.stats.proportion import proportion_confint

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable, level_text


def _estimate(key, label, value, n, *, unit="", decimals=4, **params):
    return FactDraft(key=key, type="F01", definition=label, number=value, n=n, decimals=decimals,
                     unit=unit, focus=[("metric", label)], params=params)


def pca(task: MethodTask) -> MethodOutput:
    names = task.data.features
    frame = task.complete(*names)
    if len(frame) < 3 or (frame[names].nunique() < 2).any():
        raise NotApplicable("Two centered axes require three complete rows and nonconstant features.")
    scaled = StandardScaler().fit_transform(frame[names])
    fit = PCA(svd_solver="full").fit(scaled)
    points = fit.transform(scaled)
    pct = fit.explained_variance_ratio_ * 100
    components = [f"PC{i + 1}" for i in range(len(pct))]
    # SPC-133 displays the first two axes. Keep all component weights for reproducibility.
    tables = {
        "scores": pd.DataFrame({"row": frame.index, "pc1": points[:, 0], "pc2": points[:, 1]}),
        "scree": pd.DataFrame({"component": components, "variance_pct": pct, "cumulative_pct": pct.cumsum()}),
        "loadings": pd.DataFrame({"component": np.repeat(components, len(names)),
                                  "feature": np.tile(names, len(pct)), "weight": fit.components_.ravel()}),
    }
    fact = _estimate("explained", "Variation explained by the first two components", pct[:2].sum(),
                     len(frame), unit="%", decimals=2, standardized=True, features=names, retained=2,
                     pc1_pct=pct[0], pc2_pct=pct[1])
    return MethodOutput(facts=[fact], tables=tables)


def cluster(task: MethodTask) -> MethodOutput:
    """Compare K-means partitions on one standardized population, breaking ties toward smaller k."""
    names = task.data.features
    frame = task.complete(*names)
    config, seed = task.data.limits.group("modeling"), task.limit("random_seed")
    # Silhouette needs fewer labels than observations. Identical points cannot form distinct centers.
    k_min = config["k_min"]
    k_max = min(config["k_max"], len(frame) - 1, len(frame[names].drop_duplicates()))
    if k_max <= k_min:
        raise NotApplicable("An elbow plot needs at least two feasible cluster counts.")
    x = StandardScaler().fit_transform(frame[names])
    rows = []
    for k in range(k_min, k_max + 1):
        fit = KMeans(n_clusters=k, random_state=seed, n_init=config["n_init"],
                     max_iter=config["kmeans_max_iter"]).fit(x)
        rows.append((k, fit.inertia_, silhouette_score(x, fit.labels_)))
    table = pd.DataFrame(rows, columns=["k", "wcss", "silhouette"])
    chosen, wcss, score = max(rows, key=lambda row: row[2])
    table["chosen_k"] = table["k"] == chosen
    params = dict(features=names, standardized=True, k_min=k_min, k_max=k_max, seed=seed,
                  n_init=config["n_init"], max_iter=config["kmeans_max_iter"], chosen_k=chosen,
                  selection="maximum mean silhouette", silhouette=score, wcss=wcss)
    return MethodOutput(
        facts=[_estimate("chosen_k", "Cluster count with the highest mean silhouette", chosen, len(frame),
                         decimals=0, **params),
               _estimate("silhouette", "Mean silhouette at the selected cluster count", score, len(frame), **params)],
        tables={"cluster_validation": table}, stats={"silhouette": score},
        limitations=["Silhouette ranks candidate partitions. Confirm their stability before using them as segments."],
    )


def embedding(task: MethodTask) -> MethodOutput:
    """Project features only. A supplied label controls colour, never geometry."""
    names = task.data.features
    groups = task.data.domain_columns.get("group", [])
    frame = task.complete(*names, *groups)
    n = len(frame)
    if n < 3 or frame[names].nunique().max() < 2:
        raise NotApplicable("Neighborhood preservation needs at least three rows and varying features.")
    config, seed = task.data.limits.group("modeling"), task.limit("random_seed")
    perplexity = min(config["perplexity"], max(1., (n - 1) / config["tsne_perplexity_divisor"]))
    # sklearn trustworthiness requires fewer than half the observations as neighbors.
    neighbors = min(config["trust_neighbors"], (n - 1) // 2)
    scaled = StandardScaler().fit_transform(frame[names])
    xy = TSNE(perplexity=perplexity, max_iter=config["tsne_iterations"], random_state=seed).fit_transform(scaled)
    score = trustworthiness(scaled, xy, n_neighbors=neighbors)
    labels = frame[groups[0]].map(level_text).to_numpy() if groups else "All"
    table = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "group": labels})
    fact = _estimate("trustworthiness", "Trustworthiness of local neighborhoods", score, n,
                     features=names, standardized=True, seed=seed, perplexity=perplexity,
                     iterations=config["tsne_iterations"], n_neighbors=neighbors, group=groups[0] if groups else None)
    return MethodOutput(
        facts=[fact], tables={"embedding": table}, stats={"trustworthiness": score},
        limitations=["Only local neighborhoods are informative. Cluster sizes and distances between clusters are not interpretable."],
    )


def _score_bands(x_name, x, train, validation):
    """Long form for line_band. The spread is one population SD across observed folds."""
    rows = []
    for series, values in (("Training", train), ("Validation", validation)):
        mean, sd = np.mean(values), np.std(values)
        rows.append({x_name: x, "series": series, "mean": mean, "lower": mean - sd, "upper": mean + sd,
                     "folds": len(values)})
    return rows


def regularized(task: MethodTask) -> MethodOutput:
    names, outcome = task.data.predictors, task.measure.field
    frame = task.complete(outcome, *names).sort_values(names)
    n = len(frame)
    x, y = frame[names].to_numpy(float), frame[outcome].to_numpy(float)
    if n < 3 or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.ptp(y):
        raise NotApplicable("Cross-validation needs finite predictors and three or more rows with a varying outcome.")
    penalty = task.data.inputs.regularization or "ridge"
    # Proposed grid for SPC-180: four points per decade either side of unit strength.
    grid = np.logspace(-3, 3, 25)
    # sklearn KFold default (5), reduced for small samples. Fixed seed for replay.
    folds = KFold(n_splits=min(5, n), shuffle=True, random_state=0)
    errors = np.empty((len(grid), 2, folds.n_splits))

    def fit_path(train, target):
        for strength in grid:
            # Tighten sklearn's default tolerance for the coefficient traces of correlated predictors.
            model = Ridge(alpha=strength) if penalty == "ridge" else Lasso(alpha=strength, tol=1e-8, max_iter=100000)
            yield model.fit(train, target)

    for k, (train, valid) in enumerate(folds.split(x)):
        scaler = StandardScaler().fit(x[train])
        a, b = scaler.transform(x[train]), scaler.transform(x[valid])
        for i, model in enumerate(fit_path(a, y[train])):
            errors[i, 0, k] = np.mean((model.predict(a) - y[train]) ** 2)
            errors[i, 1, k] = np.mean((model.predict(b) - y[valid]) ** 2)

    means = errors[:, 1].mean(axis=1)
    best = int(means.argmin())
    chosen = grid[best]
    validation = pd.DataFrame([row for strength, pair in zip(grid, errors)
                               for row in _score_bands("penalty", strength, *pair)])
    path = []
    for strength, model in zip(grid, fit_path(StandardScaler().fit_transform(x), y)):
        path.extend((strength, name, coef) for name, coef in zip(names, model.coef_))
        if strength == chosen:
            selected = [name for name, coef in zip(names, model.coef_) if coef != 0]
            intercept = model.intercept_
    coefficients = pd.DataFrame(path, columns=["penalty", "feature", "coefficient"])
    params = dict(penalty=penalty, chosen_lambda=chosen, selected=selected, standardized=True,
                  intercept=intercept, folds=folds.n_splits, selection="minimum mean validation MSE")
    return MethodOutput(
        facts=[_estimate("cv_mse", "Mean validation squared error", means[best], n, **params),
               _estimate("penalty", "Selected penalty strength", chosen, n, **params)],
        tables={"regularization": coefficients, "validation": validation},
        limitations=["Validation error was used to choose the penalty. Evaluate performance on separate data."],
    )


def classification(task: MethodTask) -> MethodOutput:
    roles = task.data.model_columns
    score, label = roles["predicted_score"], roles["true_label"]
    frame = task.complete(score, label)
    y, s = frame[label].to_numpy(int), frame[score].to_numpy(float)
    if len(np.unique(y)) != 2:
        raise NotApplicable("Both classes must remain in the held-out sample after exclusions.")
    targets = {t.kind: t.value for t in task.data.inputs.targets if t.measure == score}
    # With only a fixed threshold, the cost series is the fraction misclassified.
    fp_cost, fn_cost = targets.get("false_positive_cost", 1.), targets.get("false_negative_cost", 1.)
    # Compare conditional losses (1-p)*FP and p*FN without tuning on evaluation labels.
    chosen = targets.get("threshold", fp_cost / (fp_cost + fn_cost))
    reason = "pre-specified" if "threshold" in targets else "minimum conditional loss for calibrated probabilities"
    counts = confusion_matrix(y, s >= chosen, labels=[0, 1])
    tn, fp, fn, tp = counts.ravel()
    n = len(frame)
    params = dict(chosen_threshold=chosen, threshold_rule=reason, false_positive_cost=fp_cost,
                  false_negative_cost=fn_cost, base_rate=y.mean(), evaluation="supplied held-out rows",
                  score=score, true_label=label, tn=tn, fp=fp, fn=fn, tp=tp,
                  precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn),
                  roc_auc=roc_auc_score(y, s), average_precision=average_precision_score(y, s))
    # One sort and a prefix sum handle ties and arbitrary score scales.
    order = np.argsort(s)
    thresholds = np.unique(np.r_[s, chosen])
    below = np.searchsorted(s[order], thresholds)
    misses = np.r_[0, np.cumsum(y[order])][below]
    hits, positives = y.sum() - misses, n - below
    loss = (fp_cost * (positives - hits) + fn_cost * misses) / n
    precision = np.divide(hits, positives, out=np.full_like(loss, np.nan), where=positives > 0)
    metrics = {"Precision": precision, "Recall": hits / y.sum(),
               "Cost per case" if "false_positive_cost" in targets else "Error rate": loss}
    fpr, tpr, roc_t = roc_curve(y, s, drop_intermediate=False)
    pr, recall, pr_t = precision_recall_curve(y, s)
    classes = ["Negative", "Positive"]
    tables = {
        "confusion": pd.DataFrame({"actual": np.repeat(classes, 2), "predicted": np.tile(classes, 2),
                                   "count": counts.ravel()}),
        "threshold_metrics": pd.concat([pd.DataFrame({"threshold": thresholds, "metric": name, "value": values})
                                        for name, values in metrics.items()], ignore_index=True),
        "roc": pd.DataFrame({"threshold": roc_t, "false_positive_rate": fpr, "true_positive_rate": tpr}),
        "precision_recall": pd.DataFrame({"threshold": np.r_[pr_t, np.nan], "precision": pr, "recall": recall}),
    }
    facts = [_estimate("recall", "Share of positives detected", params["recall"] * 100, n,
                       unit="%", decimals=1, **params),
             _estimate("cost", "Error cost per case", (fp_cost * fp + fn_cost * fn) / n, n, **params)]
    return MethodOutput(facts=facts, tables=tables, stats={"predicted_positives": int(tp + fp)},
                        assumptions=["Scores are held out from model fitting and threshold selection."])


def monitoring(task: MethodTask) -> MethodOutput:
    roles = task.data.model_columns
    if "history" in task.data.model_tasks[task.measure.field]:
        size, train, valid = (roles[r] for r in ("train_size", "train_score", "validation_score"))
        frame = task.complete(size, train, valid)
        if frame[size].nunique() < 2:
            raise NotApplicable("Training history needs at least two distinct training sizes.")
        curve = pd.DataFrame([row for count, part in frame.groupby(size, sort=True)
                              for row in _score_bands("size", count, part[train], part[valid])])
        last = curve.iloc[-1]
        return MethodOutput(tables={"learning": curve},
            facts=[_estimate("validation", "Validation score at the largest training size", last["mean"],
                             len(frame), folds=int(last["folds"]), train_size=last["size"], metric=valid)])
    return _drift(task, roles["monitor_period"])


def _drift(task, period):
    field = task.measure.field
    frame = task.complete(field, period)
    reference = task.data.inputs.reference_period
    windows = {key.date().isoformat() if isinstance(key, pd.Timestamp) else level_text(key): rows[field].to_numpy(float)
               for key, rows in frame.groupby(period, observed=True, sort=True)}
    if reference not in windows or len(windows) < 2:
        raise NotApplicable("Monitoring requires the declared reference period and another complete window.")
    base = windows.pop(reference)
    # Proposed PSI design: frozen reference deciles, merging duplicate cuts.
    # The two tails include future values outside the reference range.
    cuts = np.unique(np.quantile(base, np.arange(1, 10) / 10))
    edges = np.r_[-np.inf, cuts, np.inf]
    baseline = np.histogram(base, edges)[0]
    trend = [(reference, 0., len(base))]
    details = []
    for name, sample in windows.items():
        current = np.histogram(sample, edges)[0]
        # Jeffreys half-count smoothing for empty cells, renormalized within each window.
        smooth = .5 if (baseline == 0).any() or (current == 0).any() else 0.
        p = (baseline + smooth) / (len(base) + smooth * len(baseline))
        q = (current + smooth) / (len(sample) + smooth * len(current))
        contribution = (q - p) * np.log(q / p)
        trend.append((name, contribution.sum(), len(sample)))
        details.extend((name, i, a, b, c) for i, (a, b, c) in enumerate(zip(p, q, contribution), 1))
    latest, psi, n = trend[-1]
    distribution = pd.concat([pd.DataFrame({"bin": np.arange(1, len(counts) + 1), "period": key,
                                             "share_pct": 100 * counts / counts.sum(), "count_raw": counts,
                                             "n": counts.sum(), "psi_contribution": contribution})
                              for key, counts in ((reference, baseline), (latest, current))], ignore_index=True)
    drift = pd.DataFrame(trend, columns=["period", "psi", "n"])
    drift["period"] = pd.Categorical(drift.period, categories=drift.period, ordered=True)
    tables = {"drift": drift,
              "drift_bins": pd.DataFrame(details, columns=["period", "bin", "baseline", "current", "contribution"]),
              "distribution_shift": distribution}
    return MethodOutput(tables=tables, facts=[
        _estimate("psi", "Latest population stability index", psi, n, reference_period=reference,
                  current_period=latest, reference_n=len(base), cuts=cuts,
                  binning="reference deciles, equal cuts merged, half counts if a cell is empty")],
        limitations=["PSI measures distribution shift. Its guide lines are conventions and do not test accuracy."])


def _split(task, frame, binary=False):
    y = frame[task.measure.field]
    if len(frame) < 2 or y.nunique() < 2:
        raise NotApplicable("A training split needs a varying outcome and a separate evaluation sample.")
    if binary and y.value_counts().min() < 2:
        raise NotApplicable("Both classes need observations for training and evaluation.")
    return train_test_split(frame, test_size=task.limit("modeling.test_size"),
                            random_state=task.limit("random_seed"), stratify=y if binary else None)


def glm(task: MethodTask) -> MethodOutput:
    names, target = task.data.predictors, task.measure.field
    exposure = task.data.model_columns.get("exposure")
    columns = [*names, target] + ([exposure] if exposure else [])
    frame = task.complete(*columns).sort_values(columns)
    train, test = _split(task, frame)
    design = task.data.inputs.model_design
    alpha = task.limit("modeling.nb_alpha")
    family = {"poisson": families.Poisson(), "negative_binomial": families.NegativeBinomial(alpha=alpha),
              "gamma": families.Gamma(link=families.links.Log())}[design]
    x = add_constant(train[names].to_numpy(float), has_constant="add")
    if len(x) <= x.shape[1] or np.linalg.matrix_rank(x) < x.shape[1] or train[target].nunique() < 2:
        raise NotApplicable("The GLM needs independent predictors, response variation and residual degrees of freedom.")
    from scipy.stats import norm

    test_x = add_constant(test[names].to_numpy(float), has_constant="add")
    level = task.limit("confidence_level")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            fit = GLM(train[target].to_numpy(float), x, family=family,
                      exposure=train[exposure].to_numpy(float) if exposure else None).fit()
            prediction = fit.predict(test_x, exposure=test[exposure].to_numpy(float) if exposure else None)
            ratios = np.exp(np.column_stack((fit.params, fit.conf_int(alpha=1 - level)))[1:])
            dispersion = fit.pearson_chi2 / fit.df_resid
            # At fixed holdout covariates the gradient of log(mean(exp(Xb + offset)))
            # is the prediction-weighted design. All rows share the same fitted coefficients.
            mean = prediction.mean()
            gradient = prediction @ test_x / prediction.sum()
            se = np.sqrt(gradient @ fit.cov_params() @ gradient)
            bounds = mean * np.exp(norm.ppf((1 + level) / 2) * np.array([-se, se]))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise NotApplicable(f"The GLM fit or confidence calculation failed: {exc}") from exc
    if (not fit.converged or not np.isfinite(dispersion) or not np.isfinite(fit.params).all()
            or any(not np.isfinite(v).all() or (v <= 0).any() for v in (ratios, prediction, bounds))):
        raise NotApplicable("The GLM did not yield finite positive predictions and confidence limits.")
    params = dict(family=design, link="log", intercept=fit.params[0], exposure=exposure, dispersion=dispersion,
                  alpha=alpha if design == "negative_binomial" else None, seed=task.limit("random_seed"),
                  train_n=len(train), holdout_n=len(test), predictors=names, offset="log exposure" if exposure else None)
    facts = []
    for i, name in enumerate(names, 1):
        value, low, high = ratios[i - 1]
        facts.append(FactDraft(key="ratio" if i == 1 else f"ratio_{i}", type="F01",
                               definition=f"Mean ratio per unit of {name}", number=value, decimals=3, n=len(train),
                               focus=[("metric", f"Mean ratio per unit of {name}")], params=dict(params, term=name),
                               ci=(low, high), ci_level=level, ci_kind="confidence"))
    label = "Mean prediction on held-out rows"
    facts.append(FactDraft(key="mean_prediction", type="F01", definition=label, number=mean,
                           unit=task.measure.unit, decimals=3, n=len(test), focus=[("metric", label)],
                           params=dict(params, interval_method="log delta at fixed holdout predictors and exposure"),
                           ci=tuple(bounds), ci_level=level, ci_kind="confidence"))
    return MethodOutput(facts=facts, tables={
        "glm_predictions": pd.DataFrame({"actual": test[target].to_numpy(), "predicted": prediction}),
        "rate_ratios": pd.DataFrame(ratios, columns=["ratio", "lower", "upper"]).assign(
            term=names)[["term", "ratio", "lower", "upper"]]},
        stats={"overdispersed": design == "poisson" and dispersion > task.limit("modeling.dispersion_warning")})


@dataclass
class _TreeFit:
    model: object
    binary: bool
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    params: dict
    exclusions: dict

    @property
    def scoring(self):
        return "accuracy" if self.binary else "neg_root_mean_squared_error"

    def predict(self, x):
        return self.model.predict_proba(x)[:, 1] if self.binary else self.model.predict(x)


def _candidates(task, binary):
    config = task.data.limits.group("modeling")
    options = dict(n_estimators=config["n_estimators"], max_depth=config["max_depth"], random_state=task.limit("random_seed"))
    forest = RandomForestClassifier if binary else RandomForestRegressor
    boosting = GradientBoostingClassifier if binary else GradientBoostingRegressor
    return {"Forest": forest(**options), "Boosting": boosting(**options, learning_rate=config["learning_rate"])}


def _rmse(errors):
    return np.sqrt(np.mean(np.square(errors)))


def _tree(task) -> _TreeFit:
    # A single declared outcome per context. Companion methods reuse its fitted model and exclusions.
    data = task.data
    if data.tree_fit is not None:
        task.exclusions.update(data.tree_fit.exclusions)
        return data.tree_fit
    names, target = data.predictors, task.measure.field
    frame = task.complete(*names, target).sort_values([*names, target])
    if len(frame) < task.limit("modeling.tree_min_rows"):
        raise NotApplicable("Too few complete independent rows for a tree ensemble.")
    algorithm, kind = data.inputs.model_design.split("_")
    binary = kind == "classification"
    train, test = _split(task, frame, binary)
    x, y = train[names].to_numpy(float), train[target].to_numpy(float)
    xt, yt = test[names].to_numpy(float), test[target].to_numpy(float)
    if not np.ptp(y) or (binary and not np.ptp(yt)):
        raise NotApplicable("The split lacks variation in the training outcome or both held-out classes.")
    model = _candidates(task, binary)[algorithm.title()].fit(x, y)
    if binary:
        score = model.score(xt, yt)
        baseline = np.mean(yt == (y.mean() > .5))
    else:
        score, baseline = _rmse(yt - model.predict(xt)), _rmse(yt - y.mean())
    params = dict(model=algorithm.title(), seed=task.limit("random_seed"), n_estimators=model.n_estimators,
                  max_depth=model.max_depth, learning_rate=getattr(model, "learning_rate", None),
                  metric="Accuracy" if binary else "RMSE", output="Probability" if binary else target,
                  evaluation="stratified holdout" if binary else "random holdout", predictors=names,
                  train_n=len(y), holdout_n=len(yt), heldout_metric=score, baseline_metric=baseline,
                  baseline="training majority" if binary else "training mean")
    data.tree_fit = _TreeFit(model, binary, x, y, xt, yt, params, task.exclusions.copy())
    return data.tree_fit


def tree_ensemble(task: MethodTask) -> MethodOutput:
    fit = _tree(task)
    params = fit.params
    score, baseline = params["heldout_metric"], params["baseline_metric"]
    facts = [_estimate("score", "Held-out " + params["metric"], score, len(fit.y_test), **params)]
    tables = {"tree_predictions": pd.DataFrame({"actual": fit.y_test, "predicted": fit.predict(fit.x_test)})}
    if not task.data.inputs.detailed_explanations:
        importance = permutation(task)
        shap = shap_explanation(task)
        facts.extend(importance.facts + shap.facts)
        tables.update(tree_importance=importance.tables["permutation_scores"],
                      tree_summary=shap.tables["shap_summary"], tree_waterfall=shap.tables["shap_waterfall"])
    return MethodOutput(facts=facts, tables=tables,
                        stats={"weak_fit": score <= baseline if fit.binary else score >= baseline},
                        limitations=["Feature contributions describe the model and do not establish causality."])


def compare_folds(task: MethodTask) -> MethodOutput:
    fit = _tree(task)
    k, seed = task.limit("modeling.folds"), task.limit("random_seed")
    if fit.binary and np.unique(fit.y_train, return_counts=True)[1].min() < k:
        raise NotApplicable("Each class needs at least one training observation per validation fold.")
    splitter = (StratifiedKFold if fit.binary else KFold)(n_splits=k, shuffle=True, random_state=seed)
    splits = list(splitter.split(fit.x_train, fit.y_train))
    rows, means, spread = [], {}, {}
    for name, candidate in _candidates(task, fit.binary).items():
        scores = cross_val_score(candidate, fit.x_train, fit.y_train, cv=splits, scoring=fit.scoring, error_score="raise")
        if not fit.binary:
            scores = -scores
        means[name], spread[name] = scores.mean(), scores.std(ddof=1)
        rows.extend((name, i, value) for i, value in enumerate(scores, 1))
    chosen = fit.params["model"]
    fact = _estimate("score", f"{chosen} mean validation {fit.params['metric']}", means[chosen], len(fit.y_train),
                     folds=k, splitter=type(splitter).__name__, means=means, standard_deviations=spread,
                     disjoint_folds=all(not np.intersect1d(a, b).size for a, b in splits), **fit.params)
    return MethodOutput(facts=[fact], tables={"cv_scores": pd.DataFrame(rows, columns=["model", "fold", "score"])})


def regression_accuracy(task: MethodTask) -> MethodOutput:
    supplied = task.data.model_columns.get("predicted_value")
    if supplied:
        target = task.measure.field
        frame = task.complete(target, supplied).sort_values([target, supplied])
        y, predicted = frame[target].to_numpy(float), frame[supplied].to_numpy(float)
        params = dict(evaluation="supplied held-out rows", predicted_value=supplied, baseline="evaluation mean",
                      baseline_metric=_rmse(y - y.mean()))
    else:
        fit = _tree(task)
        y, predicted, params = fit.y_test, fit.predict(fit.x_test), fit.params
    residual = y - predicted
    facts = [_estimate("mae", "Held-out mean absolute error", np.abs(residual).mean(), len(y),
                       unit=task.measure.unit, **params),
             _estimate("rmse", "Held-out root mean squared error", _rmse(residual), len(y),
                       unit=task.measure.unit, **params)]
    total = np.sum((y - y.mean()) ** 2)
    if total > 0:
        facts.append(_estimate("r2", "Held-out coefficient of determination", 1 - residual @ residual / total,
                               len(y), **params))
    return MethodOutput(facts=facts, tables={"regression_predictions": pd.DataFrame(
        {"actual": y, "predicted": predicted, "residual": residual})}, stats={"constant_target": total == 0})


def permutation(task: MethodTask) -> MethodOutput:
    fit = _tree(task)
    repeats = task.limit("modeling.repeats")
    result = permutation_importance(fit.model, fit.x_test, fit.y_test, scoring=fit.scoring,
                                    n_repeats=repeats, random_state=task.limit("random_seed"))
    names = task.data.predictors
    top = result.importances_mean.argmax()
    label = "Accuracy loss" if fit.binary else "RMSE increase"
    fact = _estimate("importance", f"{label} after shuffling {names[top]}", result.importances_mean[top],
                     len(fit.y_test), repeats=repeats, feature=names[top], means=result.importances_mean,
                     standard_deviations=result.importances_std, **fit.params)
    table = pd.DataFrame({"feature": np.repeat(names, repeats), "repeat": np.tile(np.arange(1, repeats + 1), len(names)),
                          "importance": result.importances.ravel()})
    return MethodOutput(facts=[fact], tables={"permutation_scores": table},
                        limitations=["Permutation losses measure model reliance. Correlated features can share importance."])


def _shapley(predict, x, background, *, max_exact, permutations, seed):
    """Interventional values. Replace absent coordinates with the same empirical training row."""
    n, p = x.shape
    base = float(predict(background).mean())
    contributions = np.zeros_like(x, dtype=float)

    def value(mask):
        samples = np.where(mask, x[:, None, :], background[None, :, :])
        return predict(samples.reshape(-1, p)).reshape(n, len(background)).mean(axis=1)

    if p <= max_exact:
        # A predecessor set of size s has probability 1 / (p * C(p-1,s)).
        bits = 1 << np.arange(p)
        scores = [value((bits & subset) != 0) for subset in range(1 << p)]
        for j, bit in enumerate(bits):
            for subset, before in enumerate(scores):
                if not subset & bit:
                    weight = 1 / (p * comb(p - 1, subset.bit_count()))
                    contributions[:, j] += weight * (scores[subset | bit] - before)
    else:
        rng = np.random.default_rng(seed)
        for _ in range(permutations):
            before = base
            mask = np.zeros(p, dtype=bool)
            for j in rng.permutation(p):
                mask[j] = True
                after = value(mask)
                contributions[:, j] += (after - before) / permutations
                before = after
    return base, contributions


def shap_explanation(task: MethodTask) -> MethodOutput:
    fit = _tree(task)
    config, seed = task.data.limits.group("modeling"), task.limit("random_seed")
    # Both partitions were shuffled in the seeded split. Take the sample before sorting for display.
    background = fit.x_train[:config["background_rows"]]
    sample = fit.x_test[:config["explain_rows"]]
    predicted = fit.predict(sample)
    order = np.argsort(predicted, kind="stable")
    x, predicted = sample[order], predicted[order]
    base, phi = _shapley(fit.predict, x, background, max_exact=config["max_exact"],
                         permutations=config["permutations"], seed=seed)
    tol = config["additivity_tolerance"]
    if not np.allclose(base + phi.sum(axis=1), predicted, atol=tol, rtol=tol):
        raise ArithmeticError("SHAP contributions do not reconstruct the held-out predictions.")
    n, p = x.shape
    means = np.abs(phi).mean(axis=0)
    rank = np.argsort(-means, kind="stable")
    top = rank[0]
    interaction = rank[1] if p > 1 else top
    names = np.array(task.data.predictors)
    params = dict(fit.params, feature=names[top], interaction=names[interaction], base_value=base,
                  background="seeded training rows", background_n=len(background), explained_n=n,
                  exact=p <= config["max_exact"], permutations=0 if p <= config["max_exact"] else config["permutations"])
    # Explain the highest prediction in the displayed sample. The levels are totals, not contributions.
    facts = [_estimate("impact", f"Mean absolute contribution of {names[top]}", means[top], n, **params),
             _estimate("prediction", "Highest prediction in the explained sample", predicted[-1], n, **params)]
    observations = np.arange(1, n + 1).astype(str)
    summary = pd.DataFrame({"observation": np.tile(observations, p), "feature": np.repeat(names[rank], n),
                            "feature_value": x[:, rank].T.ravel(), "contribution": phi[:, rank].T.ravel()})
    tables = {
        "shap_global": pd.DataFrame({"feature": names[rank], "mean_abs": means[rank]}),
        "shap_summary": summary,
        "shap_waterfall": pd.DataFrame({"step": ["Base", *names[rank], "Prediction"],
                                         "contribution": np.r_[base, phi[-1, rank], predicted[-1]],
                                         "feature_value": np.r_[np.nan, x[-1, rank], np.nan]}),
        "shap_dependence": pd.DataFrame({"feature_value": x[:, top], "contribution": phi[:, top],
                                          "interaction_value": x[:, interaction]}),
        "shap_heatmap": summary[["observation", "feature", "contribution"]].assign(top=np.tile(predicted, p)),
    }
    return MethodOutput(facts=facts, tables=tables,
                        limitations=["Feature contributions describe the model and do not establish causality."])


def profiles(task: MethodTask) -> MethodOutput:
    """Measure missingness before filling gaps. Use the same entities in all three views."""
    data = task.data
    names = data.features
    labels = data.frame[data.domain_columns["unit_id"][0]].astype(str)
    n = len(labels)
    low, high = task.limit("inference.profile_axes")
    if not low <= len(names) <= high:
        raise SpecError(f"Star profiles require {low} to {high} feature axes")
    if not labels.is_unique or not 3 <= n <= task.limit("inference.entities"):
        raise SpecError("Profiles need distinct entities that fit the star grid and a two-dimensional map")
    values = data.frame[names].astype(float)
    missing = values.isna()
    if (values.nunique() < 2).any() or missing.all(axis=1).any():
        raise SpecError("Profiles need variation on each axis and observations for every entity")
    # A feature mean contributes zero to a centered coordinate. Scaling the star
    # axes to their observed range keeps them nonnegative and comparable.
    filled = values.fillna(values.mean())
    stars = (filled - values.min()) / (values.max() - values.min())
    scaled = StandardScaler().fit_transform(filled)
    seed = task.limit("random_seed")
    # The leading principal scores are the classical MDS solution for Euclidean
    # distances. Refine that start with metric SMACOF, measuring Stress-1 directly.
    initial = PCA(n_components=2, svd_solver="full").fit_transform(scaled)
    coords = MDS(n_components=2, random_state=seed, n_init=1).fit_transform(scaled, init=initial)
    distances = pdist(coords)
    original = pdist(scaled)
    stress = np.linalg.norm(original - distances) / np.linalg.norm(distances)
    star_distances = pdist(stars)
    a, b = (indices[star_distances.argmin()] for indices in np.triu_indices(n, 1))
    pair = [labels.iloc[a], labels.iloc[b]]
    cells = dict(entity=np.repeat(labels.to_numpy(), len(names)), feature=np.tile(names, n))
    tables = {
        "star_profiles": pd.DataFrame(dict(**cells, score=stars.to_numpy().ravel())),
        "mds_map": pd.DataFrame(dict(entity=labels.to_numpy(), x=coords[:, 0], y=coords[:, 1])),
        "missing_cells": pd.DataFrame(dict(**cells, missing=missing.to_numpy().ravel().astype(int))),
    }
    count = int(missing.to_numpy().sum())
    facts = [
        FactDraft("star_profiles", "F01", "Closest range-scaled profile distance", star_distances.min(),
                  n=n, decimals=2, focus=[("pair", " / ".join(pair))], params={"features": names, "pair": pair}),
        _estimate("mds_map", "Kruskal stress of the distance map", stress, n, seed=seed,
                  scaling="standardized features after mean imputation"),
        _estimate("missing_cells", "Number of missing feature cells", count, n, decimals=0,
                  rate=count / values.size),
    ]
    return MethodOutput(facts, tables, stats={"stress": float(stress)})


def ml_training(task: MethodTask) -> MethodOutput:
    """Inspect one attention head at the first minimum of validation loss."""
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    log = task.data.frame[list(columns)].rename(columns=columns)
    log = log.rename(columns={"count": "epoch", "reference": "train_loss", "score": "validation_loss",
                              "series": "row", "group": "column", "outcome": "value"})
    if (log.epoch < 0).any() or (log.epoch % 1 != 0).any() or log.epoch.nunique() < 2:
        raise SpecError("Loss curves require at least two distinct nonnegative integer epochs")
    if (log[["train_loss", "validation_loss", "value"]] < 0).any().any():
        raise SpecError("Losses and attention weights must be nonnegative")
    curve = log[["epoch", "train_loss", "validation_loss"]].drop_duplicates().sort_values("epoch", ignore_index=True)
    if not curve.epoch.is_unique:
        raise SpecError("Each epoch needs one training and validation loss pair")
    cells = ["epoch", "row", "column"]
    if log.duplicated(cells).any() or len(log) != len(curve) * log.row.nunique() * log.column.nunique():
        raise SpecError("Each epoch needs a complete grid of unique query and key pairs")
    total = log.groupby(["epoch", "row"], observed=True).value.transform("sum")
    if (total <= 0).any() or not np.isfinite(total).all():
        raise SpecError("Each query needs positive finite total attention")
    best = curve.loc[curve.validation_loss.idxmin()]
    curve["early_stopping"] = int(best.epoch)
    attention = log.loc[log.epoch == best.epoch, ["row", "column", "value"]].copy()
    attention["value"] = attention.value / total.loc[attention.index]
    peak = attention.loc[attention.value.idxmax()]
    loss = _estimate("loss_curve", "Epoch of lowest validation loss", int(best.epoch), len(curve),
                     decimals=0, train_loss=best.train_loss, validation_loss=best.validation_loss)
    weight = FactDraft("attention", "F01", "Largest attention weight at the selected epoch", peak.value,
                       n=len(attention), decimals=3, params=dict(epoch=int(best.epoch), query=peak.row,
                       key=peak.column, **task.data.inputs.domain_params))
    return MethodOutput([loss, weight], dict(loss_curve=curve, attention=attention.reset_index(drop=True)),
                        stats=dict(loss_rebound=curve.validation_loss.iat[-1] - best.validation_loss))


def _decision_nodes(model, features):
    """Label each branch by its path through the parent questions."""
    tree = model.tree_
    rows = []

    def visit(index, path, parent):
        left, right = tree.children_left[index], tree.children_right[index]
        count = tree.n_node_samples[index]
        share = count / tree.n_node_samples[0]
        name = f"{path or 'Root'} ({share:.1%})"
        prediction = int(model.classes_[tree.value[index].argmax()])
        threshold = None if left == right else tree.threshold[index]
        attribute = (f"Class {prediction}" if left == right else
                     f"{features[tree.feature[index]]} <= {threshold:.6g}?")
        # Keep every number in the node labels available as a numeric source cell.
        rows.append((name, parent, attribute, count, share, threshold, prediction))
        if left != right:
            prefix = path + " / " if path else ""
            visit(left, prefix + "Yes", name)
            visit(right, prefix + "No", name)

    visit(0, "", None)
    return pd.DataFrame(rows, columns=["child", "parent", "attribute", "value", "share", "threshold", "prediction"])


def _wilson_by_group(labels, indicator, metric, level):
    groups = indicator.groupby(labels.astype(str), observed=True)
    counts, n = groups.sum(), groups.size()
    if len(n) < 2:
        raise SpecError(f"Evaluation requires multiple held-out groups for {labels.name}")
    low, high = proportion_confint(counts, n, alpha=1 - level, method="wilson")
    return pd.DataFrame({"category": n.index, metric: counts / n, "n": n, "lower": low, "upper": high,
                         "overall": indicator.mean()}).reset_index(drop=True)


def ml_diagnostics(task: MethodTask) -> MethodOutput:
    """Explain a tree fitted on training rows and compare errors only on unseen rows."""
    data = task.data
    roles = {role: data.frame[names[0]] for role, names in data.domain_columns.items() if role != "feature"}
    partition, target = roles["group"], roles["outcome"]
    if set(partition) != {"train", "test"}:
        raise SpecError("Tree evaluation needs explicit train and test partitions")
    train, test = partition == "train", partition == "test"
    if not target.isin([0, 1]).all() or target[train].nunique() != 2:
        raise SpecError("Tree evaluation requires binary outcomes with both classes in training")
    features = data.frame[data.features]
    depth, seed = data.inputs.domain_params["max_depth"], task.limit("random_seed")
    model = DecisionTreeClassifier(max_depth=depth, random_state=seed)
    try:
        model.fit(features.loc[train], target[train])
        errors = target[test] != model.predict(features.loc[test])
    except ValueError as exc:
        raise SpecError("The classifier requires valid numeric features and binary classes") from exc
    if model.get_n_leaves() == 1:
        raise SpecError("Training features must allow a split to measure impurity reduction")

    gain = pd.DataFrame({"category": data.features, "value": model.feature_importances_})
    gain = gain.sort_values("value", ascending=False, kind="stable", ignore_index=True)
    nodes = _decision_nodes(model, data.features)
    level = task.limit("confidence_level")
    slices = _wilson_by_group(roles["series"][test], errors, "value", level)
    accuracy = _wilson_by_group(roles["subgroup"][test], ~errors, "estimate", level)
    worst = slices.loc[slices.value.idxmax()]
    gap = accuracy.estimate.max() - accuracy.estimate.min()
    facts = [
        FactDraft("slice_error", "F01", "Highest held-out slice error rate", worst.value, decimals=3,
                  n=int(worst.n), ci=(worst.lower, worst.upper), ci_level=level, ci_kind="confidence",
                  params=dict(category=worst.category, overall=worst.overall, interval="Wilson")),
        _estimate("group_accuracy", "Gap between highest and lowest held-out group accuracy", gap, len(errors),
                  overall=accuracy.overall.iat[0], interval="Wilson per group", interval_level=level),
        _estimate("gini_gain", "Largest share of Gini impurity reduction", gain.value.iat[0], int(train.sum()),
                  category=gain.category.iat[0], seed=seed, max_depth=depth),
        _estimate("decision_nodes", "Leaves in the fitted tree", model.get_n_leaves(), int(train.sum()),
                  decimals=0, seed=seed, max_depth=depth, features=data.features, thresholds=model.tree_.threshold),
    ]
    return MethodOutput(facts, dict(slice_error=slices, group_accuracy=accuracy, gini_gain=gain, decision_nodes=nodes),
                        stats=dict(parity_gap=gap, test_error=errors.mean()))
