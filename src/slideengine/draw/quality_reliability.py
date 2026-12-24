"""Quality and reliability exhibits drawn from one workbook sheet per chart."""

from collections import Counter
from itertools import product

import matplotlib as mpl
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, NullFormatter
import numpy as np
import pandas as pd

from ._base import archetype, new_axes, new_figure, series_colors, style_axes


def _qr_name(value):
    return str(value).replace("_", " ")


def _qr_columns(fields, role="factor"):
    first = fields[role]
    columns = list(first) if isinstance(first, (tuple, list)) else [first]
    while role + str(len(columns) + 1) in fields:
        columns.append(fields[role + str(len(columns) + 1)])
    return columns


def _qr_bool(options, key, default=False):
    value = options.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _qr_panels(data, options, keys):
    """The control slots consume the subgroup location and dispersion results in order."""
    panels = options.get("panels", [])
    if not isinstance(panels, list) or any(not isinstance(k, str) for k in panels):
        raise ValueError("Expected a list of panel names in panels")
    panels = panels or keys
    if Counter(panels) != Counter(keys):
        raise ValueError(f"Expected panels {keys}")
    slots = iter(("xbar", "s" if "s" in set(data["part"]) else "range"))
    parts = [next(slots) if k == "control_chart" else k for k in panels]
    mapping = {"last_subgroups_run": "run", "capability_histogram": "histogram",
               "normal_probability_plot": "probability", "capability_interval_plot": "interval"}
    names = [mapping.get(name, name) for name in parts]
    if set(data["part"]) != set(names):
        raise ValueError(f"Sheet needs parts {names}")
    return [(name, data[data["part"] == name]) for name in names]


def _qr_limits(ax, frame, style):
    for key in ("lcl", "ucl", "cl"):
        center = key == "cl"
        color = style["colors"]["axis"] if center else style["colors"]["status"]["critical"]
        ax.axhline(frame[key].dropna().iat[0], color=color, lw=1.2, ls="-" if center else "--")


@archetype("capability_sixpack")
def draw_capability_sixpack(data, fields, options, style):
    value, group = fields["value"], fields.get("subgroup")
    keys = ["control_chart", "control_chart", "last_subgroups_run", "capability_histogram",
            "normal_probability_plot", "capability_interval_plot"]
    panels = _qr_panels(data, options, keys)
    fig = new_figure(style)
    colors = style["colors"]
    names = dict(xbar="Subgroup mean", range="Subgroup range", s="Subgroup std dev", run="Recent observations",
                 histogram="Distribution and specs", probability="Normal probability", interval="Process intervals")
    for ax, (name, frame) in zip(fig.subplots(2, 3).flat, panels):
        style_axes(ax, style)
        ax.set_xlabel(names[name])
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_major_locator(MaxNLocator(3))
        y = frame[value]
        if name in ("xbar", "range", "s", "run"):
            x = pd.factorize(frame[group])[0] if group else np.arange(len(frame))
            if name == "run":
                if len(np.unique(x)) == len(x):
                    ax.plot(x, y, lw=1.5, color=colors["accent"])
                ax.scatter(x, y, color=colors["accent"], s=20)
            else:
                _qr_limits(ax, frame, style)
                ax.plot(x, y, "o-", color=colors["accent"], ms=4)
            if group:
                levels = frame[group].unique()
                ticks = np.unique([0, len(levels) // 2, len(levels) - 1])
                ax.set_xticks(ticks, [_qr_name(levels[i]) for i in ticks])
        elif name == "histogram":
            ax.hist(y, bins="auto", color=colors["accent"], edgecolor=colors["surface"])
            for col in ("lower_spec", "upper_spec"):
                ax.axvline(frame[col].dropna().iat[0], color=colors["status"]["critical"], ls="--")
        elif name == "probability":
            ax.scatter(frame["theoretical"], y, color=colors["accent"], s=18)
        else:
            idx = np.arange(len(frame))
            ax.hlines(idx, frame["lower"], frame["upper"], color=colors["accent"], lw=3)
            ax.scatter(y, idx, color=colors["accent"], s=55)
            for col in ("lower_spec", "upper_spec"):
                if col in frame and frame[col].notna().any():
                    ax.axvline(frame[col].dropna().iat[0], color=colors["status"]["critical"], ls="--")
            if group:
                ax.set_yticks(idx, [_qr_name(k) for k in frame[group]])
            else:
                ax.set_yticks([])
            ax.margins(y=.6)
    return fig


@archetype("multi_vari_chart")
def draw_multi_vari_chart(data, fields, options, style):
    factors, value = _qr_columns(fields), fields["value"]
    if len(factors) < 2:
        raise ValueError("Multi-vari chart requires at least two factors")
    frame = data.drop_duplicates(factors).sort_values(factors[:-1], kind="stable")
    fig, ax = new_axes(style)
    index = pd.MultiIndex.from_frame(frame[factors])
    codes = index.get_indexer(pd.MultiIndex.from_frame(data[factors]))
    ax.scatter(codes, data[value], color=style["colors"]["context"], label="Observations", s=42)
    grouping = " / ".join(map(_qr_name, factors[:-1]))
    ax.plot(np.arange(len(frame)), frame["mean"], "o-", color=style["colors"]["accent"],
            label="Cell mean by " + grouping)
    # Place the outer levels once above each group, keeping the child levels
    # directly below the observations even for a crossed operator study.
    ax.set_xticks(range(len(index)), [_qr_name(pair[-1]) for pair in index])
    ax.set_xlabel(_qr_name(factors[-1]))
    start = 0
    for i, pair in enumerate(index):
        if i + 1 < len(index) and pair[:-1] == index[i + 1][:-1]:
            continue
        if start:
            ax.axvline(start - .5, lw=1.2, color=style["colors"]["axis"], ls=":")
        ax.text((start + i) / 2, 1.02, " / ".join(map(_qr_name, pair[:-1])),
                transform=ax.get_xaxis_transform(), ha="center", va="bottom")
        start = i + 1
    ax.margins(x=.06)
    fig.legend(loc="outside upper center", ncols=2)
    return fig


@archetype("gage_rr_panels")
def draw_gage_rr_panels(data, fields, options, style):
    piece, operator, value = fields["part"], fields["operator"], fields["measurement"]
    panels = _qr_panels(data, options, ["variance_components", "r_chart_by_operator", "xbar_chart_by_operator",
                                       "by_part", "by_operator"])
    fig = new_figure(style)
    grid = fig.add_gridspec(2, 3)
    colors = style["colors"]
    positions = iter([grid[:, 0], grid[0, 1], grid[0, 2], grid[1, 1], grid[1, 2]])
    for name, frame in panels:
        ax = fig.add_subplot(next(positions))
        style_axes(ax, style)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        if name == "variance_components":
            i = np.arange(len(frame))
            for offset, col, color, label in zip((-.27, 0, .27), (value, "study_pct", "tolerance_pct"),
                                                  series_colors(style, 3), ("Contribution", "Study", "Tolerance")):
                ax.barh(i + offset, frame[col], height=.25, color=color, label=label)
            ax.set_yticks(i, [_qr_name(k) for k in frame[piece]])
            ax.xaxis.set_major_locator(MaxNLocator(3))
            limit = frame["acceptance_pct"].dropna().iat[0]
            ndc = frame["ndc"].dropna().iat[0]
            ax.axvline(limit, color=colors["axis"], ls="--", label=f"Acceptance {limit:g}%")
            ax.set_xlabel(f"Variation (%)    NDC {ndc:g}")
        elif name.endswith("_chart_by_operator"):
            _qr_limits(ax, frame, style)
            groups = frame.groupby(operator, sort=False)
            ticks, labels, start = [], [], 0
            for (op, rows), color in zip(groups, series_colors(style, len(groups))):
                ax.plot(start + np.arange(len(rows)), rows[value], "o-", ms=4, color=color)
                ticks.append(start + (len(rows) - 1) / 2)
                labels.append(_qr_name(op))
                start += len(rows)
            ax.set_xticks(ticks, labels)
            ax.set_xlabel("Range by operator" if name.startswith("r_") else "Mean by operator")
        else:
            key = piece if name == "by_part" else operator
            x, labels = pd.factorize(frame[key])
            ax.scatter(x, frame[value], color=colors["accent"], s=24, alpha=.75)
            ax.set_xticks(range(len(labels)), [_qr_name(k) for k in labels])
            ax.set_xlabel(_qr_name(name).capitalize())
    fig.legend(loc="outside upper center", ncols=4)
    return fig


def _qr_effect(ax, frame, x, col, style):
    means = frame.drop_duplicates(x)
    ax.plot(np.arange(len(means)), means[col], "o-", color=style["colors"]["accent"], ms=7)
    ax.set_xticks(range(len(means)), [_qr_name(v) for v in means[x]])


@archetype("interaction_plot")
def draw_interaction_plot(data, fields, options, style):
    factors, value = _qr_columns(fields), fields["response"]
    matrix = _qr_bool(options, "matrix")
    dots = _qr_bool(options, "show_replicates")
    if len(factors) < 2:
        raise ValueError("Interaction requires at least two factors")
    n = len(factors) if matrix else 1
    fig = new_figure(style)
    axes = fig.subplots(n, n, sharex="col", sharey=True, squeeze=False)
    for i, row in enumerate(axes):
        series = factors[i if matrix else 1]
        levels = data[series].unique()
        handles = []
        for j, ax in enumerate(row):
            x = factors[j]
            style_axes(ax, style)
            ax.yaxis.set_major_locator(MaxNLocator(3 if matrix else 6))
            if i == n - 1:
                ax.set_xlabel(_qr_name(x))
            if matrix and i == j:
                _qr_effect(ax, data, x, f"mean_{i+1}", style)
                ax.set_facecolor(style["colors"]["diverging"]["neutral"])
                continue
            col = f"mean_{min(i,j)+1}_{max(i,j)+1}" if matrix else "mean"
            ticks = pd.Index(data[x].unique())
            handles = []
            for level, color in zip(levels, series_colors(style, len(levels))):
                frame = data[data[series] == level]
                if dots:
                    ax.scatter(ticks.get_indexer(frame[x]), frame[value], color=color, alpha=.45, s=40)
                means = frame.drop_duplicates(x).set_index(x)[col].reindex(ticks)
                line, = ax.plot(np.arange(len(ticks)), means, "o-", color=color, label=_qr_name(level))
                handles.append(line)
            ax.set_xticks(range(len(ticks)), [_qr_name(k) for k in ticks])
        row[-1].legend(handles=handles, loc="center left", bbox_to_anchor=(1, .5), title=_qr_name(series))
    return fig


@archetype("main_effects_plot")
def draw_main_effects_plot(data, fields, options, style):
    factors = _qr_columns(fields)
    shared = _qr_bool(options, "share_y", True)
    fig = new_figure(style)
    axes = fig.subplots(1, len(factors), sharey=shared, squeeze=False)
    for i, (x, ax) in enumerate(zip(factors, axes[0]), 1):
        style_axes(ax, style)
        line = ax.axhline(data["overall"].dropna().iat[0], color=style["colors"]["axis"], ls="--")
        _qr_effect(ax, data, x, f"mean_{i}", style)
        ax.set_xlabel(_qr_name(x))
    fig.legend([line], ["Overall mean of " + _qr_name(fields["response"])], loc="outside upper center")
    return fig


@archetype("surface_3d")
def draw_surface_3d(data, fields, options, style):
    companion = _qr_bool(options, "contour_companion", True)
    x, y, z = fields["x"], fields["y"], fields["z"]
    grid = data.pivot(index=y, columns=x, values=z)
    if min(grid.shape) < 2 or not np.isfinite(grid).all().all():
        raise ValueError("The surface requires a complete rectangular grid")
    xx, yy = np.meshgrid(grid.columns, grid.index)
    zz = grid.to_numpy(float)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("surface", style["colors"]["sequential"])
    fig = new_figure(style)
    # The projected labels extend beyond the axes box. Keep space between
    # views for the horizontal response label, and below both for the scale.
    fig.set_layout_engine("none")
    slots = fig.add_gridspec(1, 2 if companion else 1, left=.03, right=.96,
                             top=.92, bottom=.26, wspace=.55)
    ax = fig.add_subplot(slots[0], projection="3d")
    ax.view_init(elev=27, azim=-55)
    surface = ax.plot_surface(xx, yy, zz, cmap=cmap, linewidth=0, antialiased=True)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_rotate_label(False)
        axis.set_major_locator(MaxNLocator(3, prune="both"))
    labels = options.get("display_names", {})
    xlab, ylab, zlab = [_qr_name(labels.get(k, k)) for k in (x, y, z)]
    ax.set_xlabel(xlab, rotation=0, labelpad=14)
    ax.set_ylabel(ylab, rotation=0, labelpad=22)
    ax.set_zlabel(zlab, rotation=0, labelpad=22)
    if companion:
        view = fig.add_subplot(slots[1])
        view.contourf(xx, yy, zz, cmap=cmap, levels=12, norm=surface.norm)
        view.contour(xx, yy, zz, colors=style["colors"]["surface"], levels=12, linewidths=.8)
        view.set_xlabel(xlab)
        view.set_ylabel(ylab, rotation=0, va="bottom", ha="left")
        view.yaxis.set_label_coords(0, 1.02)
        view.xaxis.set_major_locator(MaxNLocator(4, prune="both"))
        view.yaxis.set_major_locator(MaxNLocator(5))
    fig.colorbar(surface, cax=fig.add_axes([.23, .09, .54, .032]), orientation="horizontal",
                 ticks=MaxNLocator(5))
    return fig


@archetype("cube_plot")
def draw_cube_plot(data, fields, options, style):
    factors, value = _qr_columns(fields), fields["response"]
    levels = [data[f].unique() for f in factors]
    if len(levels) != 3 or any(len(v) != 2 for v in levels) or len(data) != 8 or data.duplicated(factors).any():
        raise ValueError("Cube needs every combination of three two-level factors")
    frame = data.set_index(factors)
    fig, ax = new_axes(style, grid=None)
    ax.set_axis_off()
    colors = style["colors"]
    coords = {(i, j, k): (i + .32 * k, j + .36 * k) for i, j, k in product((0, 1), repeat=3)}
    palette = series_colors(style, 3)
    for key, (x, y) in coords.items():
        for axis, high in enumerate(key):
            if not high:
                dest = key[:axis] + (1,) + key[axis+1:]
                x2, y2 = coords[dest]
                ax.plot([x, x2], [y, y2], color=palette[axis], lw=2.5)
        vertex = tuple(v[i] for v, i in zip(levels, key))
        number = frame.at[vertex, value]
        ax.text(x, y, f"{number:,.2f}", ha="center", va="center", weight="bold",
                bbox=dict(boxstyle="round,pad=.45", fc=colors["surface"], ec=colors["axis"]))
    ax.set(xlim=(-.2, 1.52), ylim=(-.16, 1.52))
    for factor, pair, color in zip(factors, levels, palette):
        label = f"{_qr_name(factor)}\n{_qr_name(pair[0])} → {_qr_name(pair[1])}"
        ax.plot([], [], color=color, label=label, lw=3)
    fig.legend(loc="outside right center", labelspacing=2)
    return fig


@archetype("block_plot")
def draw_block_plot(data, fields, options, style):
    primary, response = fields["primary_factor"], fields["response"]
    blocks = _qr_columns(fields, "block")
    frame = data.pivot(index=blocks, columns=primary, values=response)
    if frame.isna().any().any():
        raise ValueError("Each block needs all primary factor levels")
    fig, ax = new_axes(style)
    ax.use_sticky_edges = False
    x = np.arange(len(frame))
    ax.bar(x, frame.max(axis=1) - frame.min(axis=1), bottom=frame.min(axis=1),
           width=.55, color=style["colors"]["diverging"]["neutral"])
    for label, color, marker in zip(frame, series_colors(style, len(frame.columns)), "oD^svP*X"):
        ax.scatter(x, frame[label], color=color, s=110, marker=marker, label=_qr_name(label), zorder=3)
    ax.set_xticks(x, ["\n".join(map(_qr_name, k)) if isinstance(k, tuple) else _qr_name(k) for k in frame.index])
    ax.set_xlabel(" / ".join(map(_qr_name, blocks)))
    leader = _qr_name(data["leader"].dropna().iat[0])
    ahead, total = data["ahead"].dropna().iat[0], data["total"].dropna().iat[0]
    fig.legend(loc="outside upper center", ncols=len(frame.columns),
               title=f"{leader} ahead in {ahead:g} of {total:g} blocks")
    return fig


@archetype("wafer_map")
def draw_wafer_map(data, fields, options, style):
    x, y = fields["die_x"], fields["die_y"]
    code, value = fields.get("bin"), fields.get("value")
    if not (code or value) or data.duplicated([x, y]).any():
        raise ValueError("Provide a bin or value for each unique die")
    fig, ax = new_axes(style, grid=None)
    colors = style["colors"]
    if code:
        bins = data[code].unique()
        mapping = dict(zip(bins, series_colors(style, len(bins))))
        fills = data[code].map(mapping)
        handles = [mpl.patches.Patch(color=c, label=_qr_name(k)) for k, c in mapping.items()]
        fig.legend(handles=handles, loc="outside right center", title="Bin")
    else:
        cmap = mpl.colors.LinearSegmentedColormap.from_list("die", colors["sequential"])
        scale = mpl.cm.ScalarMappable(mpl.colors.Normalize(data[value].min(), data[value].max()), cmap)
        fills = scale.to_rgba(data[value])
        fig.colorbar(scale, ax=ax, orientation="horizontal", label=_qr_name(value))
    for a, b, color in zip(data[x], data[y], fills):
        ax.add_patch(Rectangle((a - .47, b - .47), .94, .94, facecolor=color))
    cx = (data[x].min() + data[x].max()) / 2
    cy = (data[y].min() + data[y].max()) / 2
    radius = np.hypot(abs(data[x] - cx) + .5, abs(data[y] - cy) + .5).max()
    angle = np.linspace(-np.pi / 2 + .06, 3 * np.pi / 2 - .06, 240)
    ax.plot(np.r_[cx, cx + radius * np.cos(angle), cx],
            np.r_[cy - radius * .93, cy + radius * np.sin(angle), cy - radius * .93], color=colors["axis"])
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    caption = ["Single wafer"]
    if "wafer" in data:
        caption.append(_qr_name(data["wafer"].iat[0]))
    if "lot" in data:
        caption.append("Lot " + _qr_name(data["lot"].iat[0]))
    if "yield_pct" in data:
        caption.append(f"Yield {data['yield_pct'].iat[0]:.1f}%")
    ax.set_xlabel("    ".join(caption))
    return fig


@archetype("bathtub_curve")
def draw_bathtub_curve(data, fields, options, style):
    time, rate = fields.get("time", "time"), fields.get("hazard_rate", "hazard_rate")
    frame = data.sort_values(time)
    fig, ax = new_axes(style)
    ax.plot(frame[time], frame[rate], color=style["colors"]["accent"], lw=3)
    ax.set_ylim(bottom=0, top=frame[rate].max() * 1.25)
    ax.set_xlabel("Time in service     ·     Conceptual diagram")
    ax.set_ylabel("Hazard\nrate", rotation=0, va="center", ha="right")
    for i, phase in enumerate(("Early failures", "Useful life", "Wear-out")):
        ax.text((i + .5) / 3, .92, phase, transform=ax.transAxes, ha="center", va="center", weight="bold")
    return fig


@archetype("life_stress_plot")
def draw_life_stress_plot(data, fields, options, style):
    stress, life, event = fields["stress"], fields["life"], fields.get("event")
    frame = data.sort_values(stress)
    ea = frame["ea"].dropna().iat[0]
    ci = frame["ci_level"].dropna().iat[0]
    fig, ax = new_axes(style)
    colors = style["colors"]
    observed = frame[life].notna()
    failed = frame[event].isin((1, True, "1", "Failure")) if event else observed
    ax.plot(frame[stress], frame["fit"], color=colors["accent"], label=f"Fit    Ea {ea:.3f} eV")
    if {"lower", "upper"} <= set(frame):
        ax.fill_between(frame[stress], frame["lower"], frame["upper"], color=colors["accent"],
                        alpha=.16, label=f"{ci:.0%} CI")
    for mask, symbol, label in ((failed, "o", "Failure"), (~failed, ">", "Censored")):
        rows = frame[observed & mask]
        if not rows.empty:
            ax.scatter(rows[stress], rows[life], marker=symbol, color=colors["text_primary"], label=label, zorder=3)
    use = frame[~observed]
    if not use.empty:
        ax.scatter(use[stress], use["fit"], color=colors["status"]["serious"], s=95, marker="D", label="Use condition")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Inverse temperature (per kilokelvin)")
    ax.set_ylabel("Life", rotation=0, va="center", ha="right")
    fig.legend(loc="outside upper center", ncols=3)
    return fig
