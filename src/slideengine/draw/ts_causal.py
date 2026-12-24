"""Single-sheet renderers for dependence, interventions and treatment response.

The analysis supplies the model paths, intervals, reference curves and flags.
The horizontal time axis uses the common ordered observation grid.
"""

from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from ._base import archetype, new_axes, new_figure, style_axes, validate_options


def _tc_name(value):
    return str(value).replace("_", " ")


def _tc_time(ax, time, style):
    if time.empty or time.isna().any() or not time.is_unique or not time.is_monotonic_increasing:
        raise ValueError("Time points must be distinct and ordered")
    if pd.api.types.is_numeric_dtype(time):
        labels = [_tc_name(v) for v in time]
    else:
        labels = pd.to_datetime(time).dt.strftime("%Y-%m-%d").tolist()
    # Reserve one character width per glyph plus a space at each end.
    space = (max(map(len, labels)) + 2) * style["font_size_min_pt"] * 96 / 72
    budget = max(2, int(ax.get_position().width * style["width_px"] / space))
    ticks = np.linspace(0, len(time) - 1, min(len(time), budget)).round().astype(int)
    ax.set_xticks(ticks, [labels[i] for i in ticks])
    return np.arange(len(time))


def _tc_breaks(post, required=True):
    cuts = np.flatnonzero(post.to_numpy()[1:] != post.to_numpy()[:-1]) + 1
    if required and not len(cuts):
        raise ValueError("Missing change or intervention")
    return cuts


@archetype("acf_bar")
def draw_acf_bar(data, fields, options, style):
    kind = options.get("kind", "acf")
    if kind not in ("acf", "pacf", "ccf"):
        raise ValueError(f"Unsupported correlation bar kind {kind!r}")
    if options.get("log_scale") or not options.get("zero_baseline", True):
        raise ValueError("Correlation bars require a linear scale with a zero baseline")
    lag_col = fields["time"]
    corr_col = fields["value"][0] if isinstance(fields["value"], (list, tuple)) else fields["value"]
    colors = style["colors"]
    fig, ax = new_axes(style)
    frame = data.dropna(subset=[lag_col, corr_col])
    band = frame["band"].iat[0]
    ax.axhspan(-band, band, color=colors["context"], alpha=.3, label="Null band")
    for edge in (-band, band):
        ax.axhline(edge, color=colors["axis"], ls="--", lw=1)
    ax.bar(frame[lag_col], frame[corr_col], width=.48,
           color=colors["accent"], label=kind.upper())
    ax.axhline(0, color=colors["text_primary"], lw=1)
    label = "Lag in periods"
    if kind == "ccf":
        ax.axvline(0, color=colors["axis"], ls=":", lw=1.5)
        label += "    •    Positive lag means the reference leads the outcome"
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(label)
    fig.legend(loc="outside upper center", ncols=2)
    return fig


@archetype("segmented_line")
def draw_segmented_line(data, fields, options, style):
    colors = style["colors"]
    fig, ax = new_axes(style)
    x, y = fields["x"], fields["y"]
    segment = options.get("segment_line", "none")
    spaghetti = options.get("style") == "spaghetti"
    # Donor weights can occupy more sheet rows than the time series.
    paths = data.dropna(subset=[x]) if "y2" in fields else data
    groups = list(paths.groupby(fields["series"], sort=False)) if "series" in fields else [("Observed", paths)]
    first = groups[0][1]
    t = _tc_time(ax, first[x], style)
    cuts = _tc_breaks(first["post"], required=segment != "mean")
    for index, (name, group) in enumerate(groups):
        if not np.array_equal(group[x].values, first[x].values):
            raise ValueError("Series need the same time grid")
        if spaghetti and index:
            ax.plot(t, group[y], color=colors["axis"], alpha=.35, lw=1.2,
                    label="Placebos" if index == 1 else None, zorder=1)
        else:
            ax.plot(t, group[y], color=colors["text_secondary"] if index or segment != "none" else colors["accent"],
                    lw=3 if spaghetti else 2, label="Treated" if spaghetti else _tc_name(name), zorder=2)
    if spaghetti:
        ax.set_xlabel(options.get("x_label") or "Placebos passing the pre-intervention fit check")
    elif "y2" in fields:
        ax.plot(t, paths[fields["y2"]], "--", color=colors["text_secondary"], label="Synthetic control")
        if "weight" in data:
            weights = data.dropna(subset=["weight"])
            labels = [f"{_tc_name(k)}  {w:.1%}" for k, w in zip(weights["donor"], weights["weight"])]
            line, lines = "Donor weights", []
            for label in labels:
                candidate = line + "    " + label
                if len(candidate) * style["font_size_min_pt"] * 96 / 72 > style["width_px"]:
                    lines.append(line)
                    line = label
                else:
                    line = candidate
            ax.set_xlabel("\n".join([*lines, line]), fontsize=style["font_size_min_pt"])
    if segment != "none":
        for i, rows in enumerate(np.split(t, cuts)):
            ax.plot(rows, data["segment_fit"].iloc[rows], color=colors["accent"], lw=3,
                    label=segment.capitalize() if i == 0 else None)
    if options.get("counterfactual") == "dashed":
        ax.plot(t, data["counterfactual"], "--", color=colors["axis"], label="No intervention")
    for level in options.get("reference_lines", []):
        ax.axhline(level, color=colors["axis"], lw=1.2)
    divider = "Change (BIC)" if segment == "mean" else "Intervention"
    for index, cut in enumerate(cuts):
        ax.axvline(cut, color=colors["text_primary"], ls=":", lw=1.5, label=divider if index == 0 else None)
    fig.legend(loc="outside upper center", ncols=3)
    return fig


@archetype("calibration_curve")
def draw_calibration_curve(data, fields, options, style):
    """Calibration pairs are already grouped. Optional counts use the same probability scale."""
    colors = style["colors"]
    kind = options.get("kind", "probability")
    if kind not in ("probability", "interval_coverage", "survival"):
        raise ValueError(f"Unsupported calibration kind {kind!r}")
    coverage = kind == "interval_coverage"
    fig = new_figure(style)
    if options.get("histogram"):
        ax, hist = fig.subplots(2, sharex=True, height_ratios=[3, 1])
        style_axes(hist, style)
        hist.bar(data["bin_center"], data["count"], data["bin_width"], color=colors["context"])
        hist.set_ylabel("Count", rotation=0, ha="right", va="center")
        bottom = hist
    else:
        ax = bottom = fig.add_subplot()
    style_axes(ax, style, grid="both")
    frame = data.dropna(subset=[fields["observed"]]).sort_values(fields["predicted"])
    x, y = frame[fields["predicted"]], frame[fields["observed"]]
    ax.plot([0, 1], [0, 1], "--", color=colors["axis"], label="Perfect calibration")
    ax.fill_between(x, x, y, color=colors["accent"], alpha=.18, label="Gap")
    label = {"interval_coverage": "Actual coverage", "probability": "Observed rate", "survival": "Observed survival"}
    ax.plot(x, y, "o-", color=colors["accent"], label=label[kind])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bottom.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bottom.tick_params(axis="x", pad=style["font_size_min_pt"])
    if kind == "survival":
        xlabel = "Predicted survival"
        if "evaluation_time" in data:
            evaluation, = data["evaluation_time"].dropna().unique()
            xlabel += f"   ·   Evaluation time = {evaluation:g}"
        bottom.set_xlabel(xlabel)
        ax.set_ylabel("Observed\nsurvival", rotation=0, ha="right", va="center")
    else:
        bottom.set_xlabel("Nominal coverage" if coverage else "Predicted probability")
    fig.legend(loc="outside upper center", ncols=3)
    return fig


@archetype("causal_impact_panels")
def draw_causal_impact_panels(data, fields, options, style):
    fig = new_figure(style)
    colors = style["colors"]
    axes = fig.subplots(3, sharex=True)
    t = _tc_time(axes[-1], data[fields["time"]], style)
    cut, = _tc_breaks(data["post"])
    for ax, label, key in zip(axes, ("Outcome", "Effect", "Cumulative"), ("counterfactual", "effect", "cumulative")):
        style_axes(ax, style)
        if key == "counterfactual":
            ax.plot(t, data[fields["observed"]], color=colors["text_primary"], label="Observed")
            ax.plot(t, data[fields[key]], "--", color=colors["accent"], label="Counterfactual")
            lo, hi = fields["lower"], fields["upper"]
        else:
            ax.axhline(0, color=colors["axis"], lw=1)
            ax.plot(t, data[key], color=colors["accent"])
            lo, hi = key + "_lower", key + "_upper"
        ax.fill_between(t, data[lo], data[hi], color=colors["accent"], alpha=.2)
        ax.axvline(cut, color=colors["text_primary"], ls=":", lw=1.5,
                   label="Intervention" if ax is axes[0] else None)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.set_ylabel(label, rotation=0, ha="right", va="center")
    fig.legend(loc="outside upper center", ncols=3)
    return fig


@archetype("cumulative_gain_curve")
def draw_cumulative_gain_curve(data, fields, options, style):
    validate_options(options, lists=("reference_series",), kind=("gain", "lift", "cap", "uplift"))
    if any(not isinstance(col, str) or col not in data for col in options.get("reference_series", [])):
        raise ValueError("Each reference series must name a sheet column")
    kind = options.get("kind", "gain")
    colors = style["colors"]
    fig, ax = new_axes(style)
    # Tied scores share one plotted threshold but retain every observation on the sheet.
    data = data.dropna(subset=["share"])
    x = data["share"]
    labels = {"uplift": "Incremental gain", "cap": "Captured share", "gain": "Gains", "lift": "Lift"}
    if kind not in labels:
        raise ValueError(f"Unsupported cumulative gain kind {kind!r}")
    ax.plot(x, data["lift" if kind == "lift" else "gain"], color=colors["accent"], label=labels[kind])
    refs = options.get("reference_series") or ([] if kind == "lift" else ["random"])
    for i, key in enumerate(refs):
        ax.plot(x, data[key], ls="--" if i == 0 else ":", lw=1.6,
                color=colors["text_secondary"], label=_tc_name(key).capitalize())
    for level in options.get("reference_lines", []):
        ax.axhline(level, ls="--", color=colors["axis"], label="Baseline")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="x", pad=style["font_size_min_pt"])
    if kind in ("gain", "cap"):
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    caption = "Share targeted in score order"
    if kind == "cap" and "accuracy_ratio" in data:
        caption += f"    ·    Accuracy ratio {data['accuracy_ratio'].dropna().iat[0]:.3f}"
    if kind == "uplift" and "qini" in data:
        caption += f"    •    Evaluation Qini area {data['qini'].dropna().iat[0]:.2f}"
    ax.set_xlabel(caption)
    fig.legend(loc="outside upper center", ncols=3)
    return fig


@archetype("specification_curve")
def draw_specification_curve(data, fields, options, style):
    colors = style["colors"]
    frame = data.sort_values(fields["estimate"], kind="stable")
    choices = [key for key in frame if key.startswith("choice_")]
    if not choices:
        raise ValueError("Missing specification choices")
    fig = new_figure(style)
    ax, matrix = fig.subplots(2, sharex=True, height_ratios=[2, 1])
    style_axes(ax, style)
    style_axes(matrix, style, grid=None)
    x = np.arange(len(frame))
    main = frame["main"].eq(1).to_numpy()
    ax.axhline(0, color=colors["axis"], ls="--", lw=1.3)
    for selected, color, label in ((~main, colors["text_secondary"], "Alternative"),
                                   (main, colors["accent"], "Main model")):
        group = frame.loc[selected]
        ax.vlines(x[selected], group[fields["lower"]], group[fields["upper"]], color=color)
        ax.scatter(x[selected], group[fields["estimate"]], color=color, label=label)
    for row, key in enumerate(choices):
        active = frame[key].eq(1).to_numpy()
        matrix.scatter(x, np.full(len(x), row), marker="s", s=70,
                       color=np.where(active, colors["accent"], colors["grid"]))
    matrix.set_yticks(range(len(choices)), [_tc_name(k.removeprefix("choice_")).capitalize() for k in choices])
    matrix.set_ylim(len(choices) - .5, -.5)
    matrix.set_xticks([])
    matrix.set_xlabel("Specifications by estimate   •   Filled squares mark included choices")
    fig.legend(loc="outside upper center", ncols=2)
    return fig
