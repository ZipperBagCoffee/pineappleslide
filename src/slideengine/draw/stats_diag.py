"""Render fitted diagnostics and uncertainty summaries from one analysis sheet."""

from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as SD_Path
from matplotlib.ticker import MaxNLocator
import numpy as np

from ._base import archetype, new_axes, new_figure, place_annotations, style_axes


def _sd_part(data, name):
    rows = data[data["part"] == name]
    if rows.empty:
        raise ValueError("Missing diagnostic rows for " + name)
    return rows


def _sd_name(value):
    return str(value).replace("_", " ")


def _sd_identity(ax, style):
    limits = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.set(xlim=limits, ylim=limits)
    ax.plot(limits, limits, "--", lw=1.4, color=style["colors"]["axis"], zorder=0.8)


def _sd_probability_ticks(ax, frame, style):
    # Sample the fitted quantile grid in display order. Allow a full character
    # width per digit so that labels stay apart even in a long distribution tail.
    ticks, labels = [], []
    transform = ax.xaxis.get_transform()
    span = np.ptp(transform.transform(ax.get_xlim()))
    text_width = style["font_size_min_pt"] * 96 / 72 * 6
    spacing = span * text_width / (ax.get_position().width * style["width_px"])
    positions = transform.transform(frame["expected_q"].to_numpy())
    for q, p, position in zip(frame["expected_q"], frame["probability"], positions):
        label = f"{p:.1%}"
        if not ticks or (position - previous >= spacing and labels[-1] != label):
            ticks.append(q)
            labels.append(label)
            previous = position
    ax.set_xticks(ticks, labels)
    if ax.get_xscale() == "log":
        ax.minorticks_off()


def _sd_weibull_axis(ax, frame, style):
    """Probability paper: log cumulative hazard vertically and log time horizontally."""
    row = frame.iloc[0]
    p = row["characteristic_probability"]
    scale = row["scale_parameter"]
    def probability_position(f):
        # Matplotlib probes both endpoints when building an axis. Neither
        # endpoint belongs to the open probability scale.
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(-np.log1p(-f))

    ax.set_yscale("function", functions=(probability_position, lambda z: -np.expm1(-np.exp(z))))
    ax.axhline(p, color=style["colors"]["axis"], ls=":")
    ax.axvline(scale, color=style["colors"]["axis"], ls=":")
    ax.scatter([scale], [p], color=style["colors"]["text_primary"], zorder=4)
    # Standard percent graduations with the characteristic probability in place of the median.
    ticks = [.001, .01, .05, .15, .3, p, .9, .99, .999]
    ax.set_yticks(ticks, [f"{q:.1%}" for q in ticks])
    ax.set_ylabel("Failure\nprobability", rotation=0, ha="right", va="center")
    ax.set_xlabel(f"Time (log scale)   ·   Weibull shape = {row['shape']:.2f}\n"
                  f"Scale = {scale:.2f}   ·   Censored (open) = {row['n_censored']:g}")


@archetype("qq_plot")
def draw_qq_plot(data, fields, options, style):
    """All distribution-specific transformations, including censoring, precede drawing."""
    band = options.get("band", "none")
    if band not in ("none", "confidence"):
        raise ValueError(f"Unsupported qq_plot band {band!r}")
    scale = options.get("scale", "quantile")
    if scale not in ("quantile", "probability", "neg_log10", "cumulative_hazard"):
        raise ValueError(f"Unsupported qq_plot scale {scale!r}")
    label_points = options.get("label_points", "none")
    if label_points not in ("none", "outliers"):
        raise ValueError(f"Unsupported qq_plot label_points {label_points!r}")
    if options.get("mode", "one_sample") not in ("one_sample", "two_sample"):
        raise ValueError("Unsupported qq_plot mode")
    if options.get("x_scale", "linear") not in ("linear", "log"):
        raise ValueError("Unsupported qq_plot x_scale")
    distribution = options.get("distribution", "normal")
    if distribution not in ("normal", "half_normal", "uniform", "lognormal", "exponential",
                            "weibull", "extreme_value", "chosen"):
        raise ValueError("Unsupported qq_plot distribution")
    weibull = distribution == "weibull" and options.get("probability_axis")
    life = weibull or scale == "cumulative_hazard"
    time = fields["value"] if life and "value" in fields and fields["value"] in data else "expected_q"
    frame = data.sort_values(time, kind="stable")
    two = options.get("mode") == "two_sample"
    if two:
        # Both original observations are retained for each probability.
        frame = frame.drop_duplicates("probability")
    x = frame[time]
    y = frame[fields["value"] if label_points == "outliers" and "outlier" in frame else "observed_q"]
    first = frame.iloc[0]
    colors = style["colors"]
    fig, ax = new_axes(style, grid="both")
    ax.tick_params(axis="x", pad=9)
    ax.set_xscale(options.get("x_scale", "linear"))
    if band == "confidence":
        if not {"lower", "upper"} <= set(frame) or not frame["lower"].le(frame["upper"]).all():
            raise ValueError("Confidence band requires ordered lower and upper bounds")
        ax.fill_between(x, frame["lower"], frame["upper"], alpha=.18, color=colors["accent"])
    censored = np.zeros(len(x), dtype=bool)
    cens_col = fields.get("censored")
    if cens_col is not None:
        censored = frame[cens_col].isin(["yes", True]).to_numpy()
    elif (options.get("probability_axis") or life) and "censored" in frame:
        censored = frame["censored"].isin(["yes", True]).to_numpy()
    if life:
        # A withdrawal before any failure has no positive point on log-probability paper.
        # Keep it at the time of withdrawal on the lower edge of the chart.
        edge = censored & (y <= 0)
        if edge.any():
            ax.scatter(x[edge], np.zeros(edge.sum()), marker="o", facecolor="none",
                       edgecolor=colors["status"]["critical"], transform=ax.get_xaxis_transform(),
                       clip_on=False, s=66, lw=1.8, zorder=3)
            y = y.mask(edge)
    ax.scatter(x[~censored], y[~censored], color=colors["accent"], s=46, zorder=3)
    if censored.any():
        ax.scatter(x[censored], y[censored], facecolor="none", edgecolor=colors["status"]["critical"],
                   s=66, lw=1.8, zorder=3)
    if weibull:
        ax.plot(x, frame["reference"], "--", color=colors["axis"], lw=1.6)
        _sd_weibull_axis(ax, frame, style)
    elif scale == "neg_log10":
        inflation, = frame["inflation"].dropna().unique()
        ax.set_xlabel(f"Expected −log₁₀(p)   ·   Inflation λ = {inflation:.3f}", fontfamily="DejaVu Sans")
        ax.set_ylabel("Observed\n−log₁₀(p)", rotation=0, va="center", ha="right", fontfamily="DejaVu Sans")
        _sd_identity(ax, style)
    elif scale == "cumulative_hazard":
        ax.set_xlabel("Time (log scale)" if ax.get_xscale() == "log" else "Time")
        ax.set_ylabel("Cumulative\nhazard", rotation=0, va="center", ha="right")
        if ax.get_xscale() == "log":
            ax.set_yscale("log")
            # Plain decimals keep the log graduations legible with Korean fonts
            # that lack the mathematical minus sign in exponent labels.
            ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}")
            ax.yaxis.set_minor_formatter(lambda value, _: "")
        ax.plot(x, frame["reference"], "--", color=colors["axis"], lw=1.6)
    elif scale == "probability":
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Fitted probability")
        ax.set_ylabel("Observed\nprobability", rotation=0, va="center", ha="right")
        _sd_identity(ax, style)
    elif two:
        sample_x, sample_y = data[fields["group"]].unique()
        ax.set_xlabel(_sd_name(sample_x) + " quantiles")
        ax.set_ylabel(_sd_name(sample_y) + "\nquantiles", rotation=0, va="center", ha="right")
        _sd_identity(ax, style)
        ax.set_aspect("equal", adjustable="box")
    else:
        ax.plot(x, frame["reference"], "--", color=colors["axis"], lw=1.6)
        ax.set_ylabel("Observed\nquantiles", rotation=0, va="center", ha="right")
        name = _sd_name(first["distribution"]).capitalize()
        if options.get("probability_axis"):
            _sd_probability_ticks(ax, frame, style)
            ax.set_xlabel(f"{name} probability   ·   r = {first['r']:.3f}   ·   censored (open) = {first['n_censored']:g}")
        else:
            ax.set_xlabel(f"{name} theoretical quantiles   ·   n = {first['n']:g}")
    if label_points == "outliers" and fields.get("label"):
        labels = frame[fields["label"]].fillna("")
        if "outlier" in frame:
            labels = labels.where(frame["outlier"], "")
        notes = [ax.annotate(_sd_name(label), (qx, qy), xytext=(0, 6), textcoords="offset points",
                             ha="center", va="bottom", fontsize=style["font_size_min_pt"])
                 for qx, qy, label in zip(x, y, labels) if str(label).strip()]
        place_annotations(ax, notes)
    return fig


SD_PANELS = {
    "six_plot": ("residual", "qq", "scale", "cook", "histogram", "observed"),
    "four_plot": ("run", "lag", "histogram", "qq"),
}

SD_LABELS = {
    "residual": "Residual vs fitted", "qq": "Normal Q-Q", "scale": "Scale vs fitted",
    "cook": "Cook's D vs leverage", "observed": "Observed vs fitted",
    "run": "Value vs run order", "lag": "Value vs previous value",
}


def _sd_ts_residual(data, fields, style):
    """Shorter lag and density series are padded to the length of the residuals."""
    fig = new_figure(style)
    (run, acf), (hist, qq) = fig.subplots(2, 2)
    colors = style["colors"]
    for ax in (run, acf, hist, qq):
        style_axes(ax, style)
        ax.tick_params(axis="x", pad=9)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=ax in (run, acf)))
    errors = data.dropna(subset=[fields["residual"]])
    run.plot(errors[fields["residual"]].to_numpy(), color=colors["accent"], lw=1.5)
    time = errors[fields["time"]]
    labels = time.dt.strftime("%Y-%m-%d") if hasattr(time, "dt") else time.astype(str)
    # Leave room for a full date at the start, middle and end.
    ticks = np.linspace(0, len(time) - 1, 3).round().astype(int)
    run.set_xticks(ticks, labels.iloc[ticks])
    run.axhline(0, color=colors["axis"], lw=1)
    run.set_xlabel("Standardized errors over time")

    lags = data.dropna(subset=["lag"])
    limit = lags["band"].iat[0]
    acf.axhspan(-limit, limit, color=colors["context"], alpha=.35)
    acf.axhline(0, color=colors["axis"], lw=1)
    acf.bar(lags["lag"], lags["correlation"], color=colors["accent"])
    acf.set_xlabel("Error autocorrelation by lag")

    bins = data.dropna(subset=["bin_center"])
    hist.bar(bins["bin_center"], bins["density"], bins["bin_width"],
             color=colors["context"], edgecolor=colors["surface"])
    hist.plot(bins["bin_center"], bins["normal_density"], color=colors["accent"])
    hist.set_xlabel("Error density vs normal")
    qq.scatter(data["theoretical"], data["ordered"], s=20, color=colors["accent"])
    _sd_identity(qq, style)
    qq.set_xlabel("Error vs normal quantiles")
    return fig


@archetype("diagnostic_panels")
def draw_diagnostic_panels(data, fields, options, style):
    layout = options.get("layout", "six_plot")
    if layout == "ts_residual":
        return _sd_ts_residual(data, fields, style)
    if layout not in SD_PANELS:
        raise ValueError(f"Unknown diagnostic layout {layout}")
    panels = SD_PANELS[layout]
    rows = [_sd_part(data, name) for name in panels]
    fig = new_figure(style)
    colors = style["colors"]
    axes = fig.subplots(2, len(panels) // 2)
    for ax, name, group in zip(axes.flat, panels, rows):
        style_axes(ax, style)
        ax.tick_params(axis="x", pad=9)
        x, y = group["panel_x"], group["panel_y"]
        if name == "histogram":
            ax.bar(x, y, group["width"], color=colors["accent"], edgecolor=colors["surface"])
            ax.set_xlabel("Residual frequency" if layout == "six_plot" else "Value frequency")
        else:
            if name == "run":
                ax.plot(x, y, color=colors["accent"], lw=1.4)
            ax.scatter(x, y, s=24, color=colors["accent"], alpha=.8)
            if name == "residual":
                ax.axhline(0, color=colors["axis"], ls="--", lw=1.3)
            elif name in ("qq", "observed"):
                _sd_identity(ax, style)
            ax.set_xlabel(SD_LABELS[name])
        # Small panels have room for three numeric intervals on each axis.
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=name == "histogram"))
    return fig


@archetype("estimation_plot")
def draw_estimation_plot(data, fields, options, style):
    raw, means, samples, estimates = [_sd_part(data, name) for name in ("raw", "mean", "bootstrap", "estimate")]
    value, group = fields["value"], fields["group"]
    names = means[group].tolist()
    positions = np.arange(len(names))
    colors = style["colors"]
    fig = new_figure(style)
    points, effects = fig.subplots(1, 2)
    for ax in (points, effects):
        style_axes(ax, style)
    if "unit" in fields:
        pairs = raw.pivot(index=fields["unit"], columns=group, values=value)
        points.plot(positions, pairs[names].to_numpy().T, color=colors["context_line"], lw=1, zorder=1)
    points.scatter(raw[group].map(dict(zip(names, positions))), raw[value], color=colors["accent"], s=36)
    points.scatter(positions, means[value], marker="_", s=850, color=colors["text_primary"], lw=4, zorder=3)
    points.set_xticks(positions, [_sd_name(n) for n in names])
    points.set_xlabel("Observations and group means")
    points.margins(x=.2)
    effects.axhline(0, ls="--", color=colors["axis"], lw=1.3)
    for i, (_, row) in enumerate(estimates.iterrows()):
        draws = samples.loc[samples[group] == row[group], value]
        if draws.empty:
            raise ValueError("Missing bootstrap distribution for " + str(row[group]))
        violin = effects.violinplot(draws, positions=[i], widths=.9, showextrema=False, side="high")
        violin["bodies"][0].set(facecolor=colors["accent"], alpha=.45)
        effects.plot([i, i], [row["lower"], row["upper"]], lw=4, color=colors["text_primary"])
        effects.scatter(i, row[value], color=colors["accent"], edgecolor=colors["surface"], s=108, zorder=4)
    effects.set_xticks(range(len(estimates)), [f"{_sd_name(n)} minus {_sd_name(names[0])}" for n in estimates[group]])
    effects.set_xlim(-.55, len(estimates) - .45)
    effects.set_xlabel(f"Mean difference and {estimates['level'].iloc[0]:.0%} CI\nBootstrap distribution")
    return fig


@archetype("critical_difference")
def draw_critical_difference(data, fields, options, style):
    """Demšar diagram with maximal connected bars from the Nemenyi comparisons."""
    name = fields["treatment"]
    rows = data.drop_duplicates(name).sort_values("rank")
    k = len(rows)
    cd = rows["cd"].iloc[0]
    colors = style["colors"]
    # Intervals with the same right endpoint are nested, keep only the widest.
    bars = rows[rows["clique_right"] > rows["rank"]].drop_duplicates("clique_right")
    fig, ax = new_axes(style, grid=None)
    ax.yaxis.set_visible(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    pad = (k - 1) * .12
    left, right = 1 - pad, k + pad
    ax.set_xlim(left, max(right, 1 + cd + pad))
    top = len(bars) + 1
    ax.set_ylim(-((k + 1) // 2 + .6), top + 2.7)
    ax.plot([1, k], [top, top], color=colors["axis"])
    ax.spines["top"].set_position(("data", top))
    ax.xaxis.tick_top()
    ax.set_xticks(range(1, k + 1))
    ax.tick_params("x", length=6)
    ax.plot([1, 1 + cd], [top + 1.25] * 2, "|-", ms=12, color=colors["accent"])
    ax.text(1, top + 1.6, f"Nemenyi CD = {cd:.2f}", va="bottom", color=colors["accent"])
    for i, (_, row) in enumerate(rows.iterrows()):
        on_left = i < (k + 1) // 2
        end = left if on_left else right
        y = -(i + 1 if on_left else k - i)
        rank = row["rank"]
        ax.plot([rank, rank, end], [top, y, y], color=colors["axis"], lw=1.3)
        ax.annotate(f"{_sd_name(row[name])}  {rank:.2f}", (end, y), xytext=(-6 if on_left else 6, 0),
                    textcoords="offset points", ha="right" if on_left else "left", va="center")
    for i, (_, row) in enumerate(bars.iterrows()):
        ax.plot([row["rank"], row["clique_right"]], [top - i - 1] * 2,
                lw=7, color=colors["accent"], solid_capstyle="round")
    return fig


@archetype("rootogram")
def draw_rootogram(data, fields, options, style):
    rows = data.sort_values(fields["count"])
    x = rows[fields["count"]].to_numpy()
    observed, expected = rows["root_observed"].to_numpy(), rows["root_expected"].to_numpy()
    fig, ax = new_axes(style)
    colors = style["colors"]
    fill = np.where(observed > expected, colors["diverging"]["negative"], colors["accent"])
    widths = rows["bin_width"].to_numpy() if "bin_width" in rows else np.ones(len(x))
    ax.bar(x, -observed, bottom=expected, width=.86 * widths, color=fill, alpha=.56)
    # Join the fitted points with monotone cubic segments. The control points
    # affect only the path between adjacent counts, preserving every fitted root.
    slopes = np.diff(expected)
    tangent = np.zeros_like(expected, dtype=float)
    tangent[1:-1] = np.where(slopes[:-1] * slopes[1:] > 0,
                            np.sign(slopes[1:]) * np.minimum(abs(slopes[:-1]), abs(slopes[1:])), 0)
    points = [(x[0], expected[0])]
    for i in range(len(x) - 1):
        third = (x[i + 1] - x[i]) / 3
        points.extend([(x[i] + third, expected[i] + tangent[i] / 3),
                       (x[i + 1] - third, expected[i + 1] - tangent[i + 1] / 3),
                       (x[i + 1], expected[i + 1])])
    path = SD_Path(points, [SD_Path.MOVETO] + [SD_Path.CURVE4] * (len(points) - 1))
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=colors["text_primary"], lw=2))
    ax.scatter(x, expected, color=colors["text_primary"], s=32, zorder=3)
    ax.axhline(0, lw=1.4, color=colors["axis"])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Square root\nof frequency", rotation=0, va="center", ha="right")
    ax.tick_params(axis="x", pad=9)
    axis = "Count bin centre" if (widths > 1).any() else "Count"
    ax.set_xlabel(f"{axis}   ·   curve = expected   ·   bar length = observed")
    return fig


@archetype("gradient_interval")
def draw_gradient_interval(data, fields, options, style):
    fig, ax = new_axes(style, grid="x")
    colors = style["colors"]
    groups = data.groupby(fields["label"], sort=False) if "label" in fields else [("", data)]
    labels = []
    for i, (label, rows) in enumerate(groups):
        labels.append(_sd_name(label))
        strips = ax.barh(np.full(len(rows), i), rows["upper"] - rows["lower"], left=rows["lower"], height=.52,
                color=colors["accent"], linewidth=0)
        for patch, density in zip(strips, rows["density"]):
            patch.set_alpha(.1 + .9 * np.sqrt(density))
        ax.scatter(rows[fields["value"]].iloc[0], i, color=colors["text_primary"], edgecolor=colors["surface"],
                   s=100, zorder=4, label="Median" if not i else None)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .4, -.6)
    handles = [Patch(color=colors["accent"], alpha=a, label=name)
               for a, name in ((.1, "Low density"), (1, "High density"))]
    fig.legend(handles=handles + [ax.collections[0]], loc="outside lower center", ncols=3)
    return fig


@archetype("functional_boxplot")
def draw_functional_boxplot(data, fields, options, style):
    frame = data.drop_duplicates(fields["x"]).sort_values(fields["x"])
    x = frame[fields["x"]]
    colors = style["colors"]
    fig, ax = new_axes(style)
    ax.tick_params(axis="x", pad=9)
    ax.fill_between(x, frame["outer_low"], frame["outer_high"], color=colors["accent"], alpha=.15,
                    label="Inlier range")
    ax.fill_between(x, frame["central_low"], frame["central_high"], color=colors["accent"], alpha=.4,
                    label=f"Central {frame['fraction'].iloc[0]:.0%}")
    ax.plot(x, frame["median"], lw=3, color=colors["accent"], label="Median")
    outliers = data[data["outlier"] == "yes"]
    for i, (_, curve) in enumerate(outliers.groupby(fields["curve"])):
        curve = curve.sort_values(fields["x"])
        ax.plot(curve[fields["x"]], curve[fields["y"]], ls="--", color=colors["status"]["critical"],
                label="Outlier" if not i else None)
    fig.legend(loc="outside lower center", ncols=4)
    return fig
