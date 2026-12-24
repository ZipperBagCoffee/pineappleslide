"""Deterministic, synthetic analysis sheets for the statistical gallery."""

from statistics import NormalDist

import numpy as np
import pandas as pd


def _normal_quantiles(n):
    p = (np.arange(n) + .5) / n
    return p, np.array([NormalDist().inv_cdf(q) for q in p])


def qq_plot(options):
    p, z = _normal_quantiles(40)
    x, y = 12 + 3 * z, 12 + 3 * z + .5 * z**2
    frame = pd.DataFrame(dict(value=y, expected_q=x, observed_q=y, reference=x, n=len(x),
                              probability=p, distribution="Normal"))
    fields = {"value": "value"}
    if options.get("label_points") == "outliers":
        half = options.get("distribution") == "half_normal"
        q = np.array([NormalDist().inv_cdf((1 + prob) / 2) for prob in p]) if half else z
        effect = .2 * q + .015 * np.sin(4 * q)
        effect[-2:] = [.8, 1.15]
        if not half:
            effect[0] = -.9
        labels = np.full(len(q), "", dtype=object)
        labels[-2:] = ["Pressure", "Speed"]
        labels[0] = "" if half else "Heat"
        frame = frame.assign(value=effect, expected_q=q, observed_q=effect, reference=.2*q,
                             distribution=options["distribution"], label=labels, outlier=labels != "")
        fields["label"] = "label"
    elif options.get("distribution") == "weibull" or options.get("scale") == "cumulative_hazard":
        shape, scale = 1.6, 750
        time = np.geomspace(35, 2100, len(z))
        hazard = (time / scale) ** shape
        observed = hazard * (1 + .12 * np.sin(z * 5))
        if options.get("probability_axis"):
            observed, hazard = -np.expm1(-observed), -np.expm1(-hazard)
        frame = frame.assign(value=time, expected_q=time, observed_q=observed, reference=hazard,
                             distribution="Weibull", shape=shape, scale_parameter=scale,
                             characteristic_probability=1 - np.exp(-1), n_censored=3, censored="no")
        frame.loc[[7, 25, 32], "censored"] = "yes"
        fields["censored"] = "censored"
    elif options.get("mode") == "two_sample":
        frame = pd.concat([frame.assign(value=x, group="Baseline"), frame.assign(group="Pilot")], ignore_index=True)
        fields["group"] = "group"
    elif options.get("scale") == "probability":
        frame["expected_q"] = [NormalDist(12, 3).cdf(v) for v in y]
        frame["observed_q"] = p
        frame["reference"] = frame.expected_q
    elif options.get("probability_axis"):
        expected = np.exp(2 + .45 * z)
        observed = expected * (1 + .05 * np.sin(4 * z))
        frame = frame.assign(value=observed, expected_q=expected, observed_q=observed,
                             distribution="Lognormal", reference=expected, censored="no")
        frame.loc[[26, 32, 35], "censored"] = "yes"
        events = frame.censored == "no"
        frame["n_censored"] = (~events).sum()
        frame["r"] = np.corrcoef(expected[events], observed[events])[0, 1]
        fields["censored"] = "censored"
    return frame, fields


def diagnostic_panels(options):
    order = np.arange(1, 41)
    _, z = _normal_quantiles(len(order))
    noise = np.sin(order) + np.cos(order * 2.7)

    def panel(name, px, py, **columns):
        return pd.DataFrame(dict(part=name, panel_x=px, panel_y=py, **columns))

    if options.get("layout") == "ts_residual":
        errors = (noise - noise.mean()) / noise.std()
        lag = np.arange(1, 12)
        corr = np.correlate(errors, errors, mode="full")[len(errors)-1+lag] / len(errors)
        density, edges = np.histogram(errors, bins="auto", density=True)
        mid = (edges[1:] + edges[:-1]) / 2
        data = pd.DataFrame(dict(time=pd.Series(order), residual=errors, theoretical=z, ordered=np.sort(errors),
                                 lag=pd.Series(lag), correlation=pd.Series(corr), band=1.96/np.sqrt(len(errors)),
                                 density=pd.Series(density), bin_center=pd.Series(mid),
                                 bin_width=pd.Series(np.diff(edges)),
                                 normal_density=pd.Series(np.exp(-mid**2 / 2) / np.sqrt(2*np.pi))))
        return data, dict(time="time", residual="residual")

    values = noise
    if options.get("layout") == "four_plot":
        values = 5 + noise + .04 * order
        parts = [panel("run", order, values, value=values, order=order),
                 panel("lag", values[:-1], values[1:]),
                 panel("qq", values.mean() + values.std() * z, np.sort(values))]
        fields = ("order", "value")
    else:
        fitted = 2 + order * .25
        leverage = 1 / len(order) + (order - order.mean())**2 / ((order - order.mean())**2).sum()
        parts = [panel("residual", fitted, noise, x=order, y=fitted + noise, fitted=fitted, residual=noise),
                 panel("qq", z, np.sort(noise)),
                 panel("scale", fitted, np.sqrt(abs(noise))),
                 panel("cook", leverage, noise**2 * leverage / (2 * (1 - leverage))),
                 panel("observed", fitted, fitted + noise)]
        fields = ("x", "y", "fitted", "residual")
    counts, edges = np.histogram(values, bins="sturges")
    parts.append(panel("histogram", (edges[:-1] + edges[1:]) / 2, counts, width=np.diff(edges)))
    return pd.concat(parts, ignore_index=True), {k: k for k in fields}


def estimation_plot(options):
    before = np.array([14, 13, 10, 16, 12, 15, 9, 12, 10, 11, 10, 13])
    after = before + [4, 3, 5, 4, 2, -1, 0, 2, 1, 3, 2, 4]
    raw = pd.DataFrame(dict(group=np.repeat(["Before", "After"], len(before)), value=np.r_[before, after],
                            unit=np.tile(np.arange(len(before)), 2), part="raw"))
    means = raw.groupby("group", sort=False, as_index=False).value.mean().assign(part="mean")
    # registry/methods/limits.yaml: random_seed, inference.paired_resamples, confidence_level.
    seed, repetitions, level = 20261219, 1000, .95
    rng = np.random.default_rng(seed)
    delta = after - before
    values = rng.choice(delta, size=(repetitions, len(delta))).mean(axis=1)
    draws = pd.DataFrame(dict(group="After", part="bootstrap", value=values))
    lo, hi = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    estimate = pd.DataFrame([dict(group="After", part="estimate", value=delta.mean(), lower=lo, upper=hi, level=level)])
    return pd.concat([raw, means, draws, estimate], ignore_index=True), dict(value="value", group="group", unit="unit")


def critical_difference(options):
    frame = pd.DataFrame(dict(treatment=["Oak", "Pine", "Elm", "Ash", "Birch"], block="Trial",
                              value=[8, 12, 20, 30, 36], rank=[1.2, 2.2, 3, 4.1, 4.5],
                              cd=1.3, clique_right=[2.2, 3, 4.1, 4.5, 4.5]))
    return frame, dict(treatment="treatment", block="block", value="value")


def rootogram(options):
    frame = pd.DataFrame(dict(count=np.arange(10), observed=[16, 9, 18, 26, 15, 12, 12, 6, 3, 2],
                              expected=[6, 18, 27, 27, 20, 12, 6, 2, .9, .3]))
    frame["root_expected"] = np.sqrt(frame.expected)
    frame["root_observed"] = np.sqrt(frame.observed)
    return frame, dict(count="count", observed="observed", expected="expected")


def gradient_interval(options):
    _, z = _normal_quantiles(51)
    frames = []
    for label, center, spread in [("North", 48, 6), ("South", 56, 8), ("East", 52, 4), ("West", 40, 6)]:
        edges = center + z * spread
        frames.append(pd.DataFrame(dict(label=label, value=center, lower=edges[:-1], upper=edges[1:],
                                        density=np.exp(-z[:-1]**2 / 2))))
    return pd.concat(frames, ignore_index=True), dict(value="value", label="label")


def functional_boxplot(options):
    grid = np.arange(25)
    median = 14 + 4 * np.sin(grid / 4)
    width = 1.5 + .5 * np.cos(grid / 2)
    curves = [pd.DataFrame(dict(curve=str(i), x=grid, y=median + k * width, median=median,
                                central_low=median - width, central_high=median + width,
                                outer_low=median - 2 * width, outer_high=median + 2 * width,
                                outlier="yes" if k > 4 else "no", fraction=.5))
              for i, k in enumerate([-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 5])]
    return pd.concat(curves, ignore_index=True), dict(curve="curve", x="x", y="y")


SAMPLES = {
    "qq_plot": qq_plot, "diagnostic_panels": diagnostic_panels, "estimation_plot": estimation_plot,
    "critical_difference": critical_difference, "rootogram": rootogram, "gradient_interval": gradient_interval,
    "functional_boxplot": functional_boxplot,
}
