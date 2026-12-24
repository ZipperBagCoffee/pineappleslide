"""Synthetic, single-sheet gallery data for model and projection charts."""

from statistics import NormalDist

import numpy as np
import pandas as pd


def classifier_curve(options):
    # A held-out ranking with ties represented by one row per distinct score.
    fpr = np.array([0, 0, .02, .04, .08, .12, .20, .31, .44, .62, .79, 1])
    tpr = np.array([0, .15, .28, .44, .60, .70, .8, .88, .92, .96, .99, 1])
    score = np.linspace(1, 0, len(fpr))
    data = pd.DataFrame(dict(score=score, label=np.r_[0, np.diff(tpr)], operating=(score == score[5])))
    kind = options.get("kind", "roc")
    if kind == "roc":
        data = data.assign(fpr=fpr, tpr=tpr, auc=np.trapezoid(tpr, fpr), auc_low=.81, auc_high=.92)
    elif kind == "pr":
        precision = np.r_[1, (tpr[1:] / (tpr[1:] + 2 * fpr[1:]))]
        data = data.assign(recall=tpr, precision=precision, ap=np.diff(tpr) @ precision[1:], prevalence=1 / 3)
    else:
        transform = NormalDist().inv_cdf
        ticks = [.01, .05, .2, .5, .8, .95, .99]
        data = data.assign(fpr_z=[transform(x) for x in fpr.clip(.005, .995)],
                           fnr_z=[transform(x) for x in (1 - tpr).clip(.005, .995)], eer=.2,
                           tick_z=pd.Series([transform(x) for x in ticks]),
                           tick_label=pd.Series([f"{x:.0%}" for x in ticks]))
    return data, {"score": "score", "label": "label"}


def shap_decision(options):
    frames = []
    for i, values in enumerate([[2, -4, -6, 13], [-1, 3, 7, 8], [2, 5, -5, 9], [-3, -3, -4, -12],
                                [-1, 1, 6, -14], [1, -3, 4, 12], [1, 2, 6, 15], [-2, -1, -3, 8]]):
        frames.append(pd.DataFrame(dict(observation=i, feature=["Distance", "Weight", "Speed", "Volume"],
                                        shap_value=values, base_value=40, prediction=40 + sum(values),
                                        cumulative=40 + np.cumsum(values))))
    return pd.concat(frames, ignore_index=True), dict(observation="observation", feature="feature",
                                                       shap_value="shap_value")


def shap_force(options):
    frame, fields = shap_decision(options)
    fields.pop("observation")
    return frame[frame.observation == 0], fields


def partial_dependence(options):
    x = np.linspace(0, 5, 21)
    kind = options.get("kind", "average")
    prediction = 8 + 2 * np.tanh(x - 2.5)
    if kind in ("both", "individual"):
        frames = [pd.DataFrame(dict(x=x, y=prediction + i * (.1 + x / 14), series=f"Route {i}", feature="Distance"))
                  for i in range(-5, 6)]
        frames.append(pd.DataFrame(dict(x=x, y=prediction, series="Average", feature="Distance")))
        return pd.concat(frames, ignore_index=True), dict(x="x", y="y", series="series")
    y = prediction - 8 if kind == "ale" else prediction
    curve = pd.DataFrame(dict(part="curve", x=x, y=y, feature="Distance"))
    rug = pd.DataFrame(dict(part="rug", x=2.5 + 2.5 * np.sin(np.arange(60))))
    return pd.concat([curve, rug], ignore_index=True), dict(x="x", y="y")


def _response():
    x, y = np.meshgrid(np.linspace(-3, 3, 31), np.linspace(-2, 2, 21))
    grid = pd.DataFrame(dict(part="grid", x=x.ravel(), y=y.ravel()))
    t = np.arange(60)
    points = pd.DataFrame(dict(part="points", x=1.25 * np.cos(t) + 1.2 * np.sin(t / 5),
                               y=1.3 * np.sin(t) + .4 * np.cos(t / 3)))
    return grid, points


def contour_plot(options):
    grid, points = _response()
    grid["z"] = 14 + 3 * grid.x - (grid.y + grid.x / 2) ** 2
    grid["feasible"] = (grid.z > 12) & (grid.z < 18)
    rows = [grid, points]
    for name in options.get("mark_points", []):
        rows.append(grid.nlargest(1, "z").assign(part=name))
    data = pd.concat(rows, ignore_index=True).assign(x_name="Speed", y_name="Weight")
    if options.get("shade_feasible_region"):
        data = data.assign(upper=data.z, upper_limit=18, z_limit=12)
        return data, dict(x="x", y="y", z="z", z2="upper")
    if options.get("contour_labels") and options.get("design_points"):
        data["z_limit"] = pd.Series([8, 11, 14, 17])
    return data, dict(x="x", y="y", z="z")


def decision_boundary(options):
    grid, points = _response()
    grid["probability"] = 1 / (1 + np.exp(-grid.x + grid.y))
    points["label"] = np.where(points.x - points.y > np.sin(points.index), "B", "A")
    frame = pd.concat([grid, points], ignore_index=True)
    frame = frame.assign(x_name="Speed", y_name="Weight", threshold=.5)
    return frame, dict(feature_a="x", feature_b="y", label="label")


def attribution_map(options):
    words = "The vehicle arrived late but the driver was careful and the package was delivered in perfect condition".split()
    values = [0, .1, -.1, -.8, .1, 0, .12, 0, .65, .15, 0, .03, 0, .32, 0, 1, .28]
    return pd.DataFrame(dict(unit=words, attribution=values)), dict(unit="unit", attribution="attribution")


def silhouette(options):
    rows = []
    for name, count, offset in [("North", 28, -.04), ("East", 18, .12), ("West", 24, .26)]:
        values = offset + .6 * np.sqrt(np.linspace(0, 1, count))
        rows.append(pd.DataFrame(dict(cluster=name, size=count, silhouette=values)))
    frame = pd.concat(rows, ignore_index=True)
    frame = frame.assign(observation=frame.index, mean_score=frame.silhouette.mean())
    return frame, dict(observation="observation", cluster="cluster", silhouette="silhouette")


def pca_biplot(options):
    t = np.arange(36)
    scores = pd.DataFrame(dict(part="scores", x=np.sin(t) * 2 + np.sin(t / 3), y=np.cos(t / 2),
                               label=[f"Site {i}" for i in t]))
    loadings = pd.DataFrame(dict(part="loadings", x=[1.6, 2, -1.6, -1.1], y=[1.4, -.8, 1.3, -1.5],
                                 label=["Weight", "Volume", "Speed", "Distance"]))
    frame = pd.concat([scores, loadings], ignore_index=True).assign(variance_x=.49, variance_y=.31)
    return frame, dict(variable="x", label="label")


def dendrogram(options):
    nodes = [(i, 0) for i in range(8)]
    rows = []
    for a, b, height in [(0, 1, 1.5), (2, 3, .9), (4, 5, 2), (6, 7, 1.2),
                         (8, 9, 3), (10, 11, 4), (12, 13, 8)]:
        (x, p), (y, q) = nodes[a], nodes[b]
        rows.extend([(x, p, x, height), (x, height, y, height), (y, height, y, q)])
        nodes.append(((x + y) / 2, height))
    segments = pd.DataFrame(rows, columns=["x0", "y0", "x1", "y1"]).assign(part="segments")
    leaves = pd.DataFrame(dict(part="leaves", x0=np.arange(8), label=list("ABCDEFGH")))
    return pd.concat([segments, leaves], ignore_index=True).assign(cut=5), dict(label="label")


def andrews_curves(options):
    t = np.linspace(-np.pi, np.pi, 121)
    rows = []
    for i in range(12):
        z = 1 if i < 6 else -1
        values = z * (.5 + np.cos(t)) + np.sin(t) * np.cos(i) + np.sin(2*t) * np.sin(i) / 2
        rows.append(pd.DataFrame(dict(t=t, value=values, observation=i, group="East" if z > 0 else "West",
                                      variable_order="Distance, speed, weight, volume")))
    return pd.concat(rows, ignore_index=True), dict(variable="value", group="group")


def radviz(options):
    t = np.arange(32)
    x = np.where(t < 16, -.32, .4) + .2 * np.sin(t)
    y = np.where(t < 16, .28, -.23) + .2 * np.cos(t * 2)
    points = pd.DataFrame(dict(part="points", x=x, y=y, group=np.where(t < 16, "East", "West")))
    anchors = pd.DataFrame(dict(part="anchors", x=[1, 0, -1, 0], y=[0, 1, 0, -1],
                                label=["Speed", "Weight", "Volume", "Distance"]))
    return pd.concat([points, anchors], ignore_index=True), dict(variable="x", group="group")


SAMPLES = {factory.__name__: factory for factory in (
    classifier_curve, shap_force, shap_decision, partial_dependence, contour_plot, attribution_map,
    decision_boundary, silhouette, pca_biplot, dendrogram, andrews_curves, radviz,
)}
