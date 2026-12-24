"""Single-sheet model diagnostics and multivariate projections.

The sheets carry fitted values, paths, summaries, transforms and geometry.
The renderers arrange the marks without fitting or recomputing statistics.
"""

import matplotlib as mpl
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
import numpy as np

from ._base import archetype, new_axes, place_annotations, series_colors


def _mh_name(value):
    return str(value).replace("_", " ")


def _mh_part(data, name):
    frame = data[data["part"] == name]
    if frame.empty:
        raise ValueError(f"Missing {name} rows")
    return frame


def _mh_axes(ax, x, y, style):
    ax.set_xlabel(_mh_name(x))
    ax.set_ylabel(_mh_name(y), rotation=0, ha="right", va="center")
    ax.tick_params(axis="x", pad=style["font_size_min_pt"])


@archetype("classifier_curve")
def draw_classifier_curve(data, fields, options, style):
    kind = options.get("kind", "roc")
    spec = {
        "roc": ("fpr", "tpr", "auc", "False positive rate", "True positive\nrate"),
        "pr": ("recall", "precision", "ap", "Recall", "Precision"),
        "det": ("fpr_z", "fnr_z", "eer", "False positive rate", "False negative\nrate"),
    }
    if kind not in spec:
        raise ValueError(f"Unsupported classifier curve kind {kind!r}")
    x, y, measure, xlabel, ylabel = spec[kind]
    fig, ax = new_axes(style, grid="both")
    colors = style["colors"]
    frame = data.dropna(subset=[x, y])
    metric = f"Evaluation {measure.upper()} {data[measure].dropna().iat[0]:.3f}"
    if kind == "det":
        ticks = data.dropna(subset=["tick_z", "tick_label"])
        labels = list(ticks["tick_label"].astype(str))
        ax.set_xticks(ticks["tick_z"], labels)
        ax.set_yticks(ticks["tick_z"], labels)
    else:
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "--", color=colors["axis"], label="Chance")
            metric += f"  (CI {data['auc_low'].dropna().iat[0]:.3f} to {data['auc_high'].dropna().iat[0]:.3f})"
        else:
            ax.axhline(data["prevalence"].dropna().iat[0], ls="--", color=colors["axis"], label="Prevalence")
    # At a recall step the precision of its upper-recall endpoint applies.
    steps = "steps-post" if frame[x].is_monotonic_decreasing else "steps-pre"
    ax.plot(frame[x], frame[y], color=colors["accent"], lw=2.6, label=metric,
            drawstyle=steps if kind == "pr" else "default")
    point = frame[frame["operating"].eq(1)]
    ax.scatter(point[x], point[y], color=colors["categorical"][1], s=105, edgecolor=colors["surface"],
               zorder=4, clip_on=False, label="Operating point")
    _mh_axes(ax, xlabel, ylabel, style)
    fig.legend(loc="outside upper center", ncols=3)
    return fig


def _mh_callout_spots(centres, room, line):
    """Label places (axes fractions, left to right) over the arrow centres: `room` apart, inside the
    picture and beside the vertical line at `line`, not on it."""
    spots = [line + (room / 2 if centre >= line else -room / 2) if abs(centre - line) < room / 2 else centre
             for centre in centres]
    for i, spot in enumerate(spots):
        spots[i] = max(spot, spots[i - 1] + room if i else room / 2)
    for i in reversed(range(len(spots))):
        spots[i] = min(spots[i], spots[i + 1] - room if i + 1 < len(spots) else 1 - room / 2)
    return spots


@archetype("shap_force")
def draw_shap_force(data, fields, options, style):
    """Stack the positive pushes, then walk back along the negative band."""
    fig, ax = new_axes(style, grid=None)
    colors = style["colors"]
    base, prediction = data["base_value"].iat[0], data["prediction"].iat[0]
    value = fields["shap_value"]
    positive = data[data[value] >= 0]
    negative = data[data[value] < 0]
    turn = base + positive[value].sum()
    ax.set(ylim=(-1, 2), xlabel="Predicted response")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.axvline(base, color=colors["axis"], ls="--", lw=1.4, label=f"Base {base:.2f}")
    ax.axvline(prediction, color=colors["text_primary"], label=f"Prediction {prediction:.2f}")
    ax.plot([turn, turn], [0, 1], color=colors["context_line"], ls=":", zorder=0)
    ax.margins(x=.08)
    callouts = []
    for rows, start, y, sign in [(positive, base, 1, "positive"), (negative, turn, 0, "negative")]:
        color = colors["diverging"][sign]
        direction = 1 if y == 1 else -1
        for _, row in rows.iterrows():
            dx = row[value]
            if dx:
                ax.arrow(start, y, dx, 0, head_length=abs(dx) * .15, width=.29, head_width=.46,
                         length_includes_head=True, edgecolor=colors["surface"], facecolor=color)
            callouts.append((y, direction, start, start + dx, f"{_mh_name(row[fields['feature']])}\n{dx:+.2f}", color))
            start += dx
    left, right = ax.get_xlim()
    for y in (1, 0):
        row = sorted((item for item in callouts if item[0] == y), key=lambda item: item[2] + item[3])
        if not row:
            continue
        letters = max(len(line) for item in row for line in item[4].split("\n"))
        room = min(1 / len(row), (letters * .6 + 1) * style["font_size_min_pt"] * 96 / 72 / (style["width_px"] * .85))
        spots = _mh_callout_spots([((a + b) / 2 - left) / (right - left) for _, _, a, b, _, _ in row], room,
                                  (base - left) / (right - left))
        for spot, (_, direction, a, b, label, color) in zip(spots, row):
            # The leader starts on the arrow as near under its label as the arrow reaches.
            foot = min(max(left + spot * (right - left), min(a, b)), max(a, b))
            ax.annotate(label, (foot, y + direction * .16), xytext=(spot, y + direction * .65),
                        textcoords=("axes fraction", "data"), ha="center", va="center",
                        fontsize=style["font_size_min_pt"], color=color,
                        bbox=dict(facecolor=colors["surface"], edgecolor="none", pad=2),
                        arrowprops=dict(arrowstyle="-", color=color, lw=1))
    fig.legend(loc="outside upper center", ncols=2)
    return fig


@archetype("shap_decision")
def draw_shap_decision(data, fields, options, style):
    fig, ax = new_axes(style)
    colors = style["colors"]
    base = data["base_value"].iat[0]
    feature = fields["feature"]
    names = data[feature].unique()
    y = np.arange(len(names) + 1)
    ax.axvline(base, ls="--", color=colors["axis"], label=f"Base {base:.2f}")
    ramp = mpl.colors.LinearSegmentedColormap.from_list("output", style["colors"]["sequential"][2:])
    scale = mpl.colors.Normalize(data["prediction"].min(), data["prediction"].max())
    for _, frame in data.groupby(fields["observation"], sort=False):
        values = frame.set_index(feature).loc[names, "cumulative"]
        color = ramp(scale(frame["prediction"].iat[0]))
        ax.plot(np.r_[base, values], y, "o-", markersize=2.5, linewidth=.7, color=color, alpha=.25)
    # One whole path stands out of the crowd: the observation whose prediction is nearest the median.
    predictions = data.drop_duplicates(fields["observation"])
    typical = (predictions["prediction"] - predictions["prediction"].median()).abs().idxmin()
    frame = data[data[fields["observation"]] == predictions.at[typical, fields["observation"]]]
    ax.plot(np.r_[base, frame.set_index(feature).loc[names, "cumulative"]], y, "o-", markersize=4, linewidth=2.0,
            color=colors["accent"], zorder=3, label=options.get("words", {}).get("typical", "Median prediction"))
    ax.set_yticks(y, ["Base"] + [_mh_name(name) for name in names])
    ax.set_xlabel("Cumulative prediction   ·   larger average impacts at the top")
    ax.margins(y=.08)
    fig.legend(loc="outside upper center", ncols=2)
    return fig


@archetype("partial_dependence")
def draw_partial_dependence(data, fields, options, style):
    fig, ax = new_axes(style)
    x, y = fields["x"], fields["y"]
    colors = style["colors"]
    kind = options.get("kind", "average")
    if kind not in ("average", "both", "individual", "ale"):
        raise ValueError(f"Unsupported partial dependence kind {kind!r}")
    is_ale = kind == "ale"
    curves = _mh_part(data, "curve") if "part" in data else data
    if options.get("centered"):
        ax.axhline(0, ls="--", color=colors["axis"], label="Zero effect")
    if kind in ("both", "individual"):
        group = fields["series"]
        for i, (_, frame) in enumerate(curves[curves[group] != "Average"].groupby(group, sort=False)):
            ax.plot(frame[x], frame[y], color=colors["categorical"][0], lw=1.3, alpha=.4,
                    label="Individual predictions" if i == 0 else None)
        curves = curves[curves[group] == "Average"]
    if kind != "individual":
        ax.plot(curves[x], curves[y], color=colors["accent"], lw=3, marker="o" if is_ale else None,
                label="Accumulated local effect" if is_ale else "Average prediction")
    if options.get("rug"):
        rug = _mh_part(data, "rug")
        ax.plot(rug[x], np.zeros(len(rug)), "|", color=colors["axis"], ms=11,
                transform=ax.get_xaxis_transform(), clip_on=False, label="Observed values")
    ylabel = "Centered\neffect" if options.get("centered") else "Prediction"
    xlabel = (options.get("x_label") or
              (data["feature"].dropna().iat[0] if "feature" in data and data["feature"].notna().any()
               else _mh_axis_name(data, "x", x, options)))
    _mh_axes(ax, xlabel, ylabel, style)
    fig.legend(loc="outside upper center", ncols=3)
    return fig


def _mh_grid(frame, x, y, z):
    grid = frame.pivot(index=y, columns=x, values=z)
    if grid.isna().any().any():
        raise ValueError(f"Incomplete grid for {z}")
    return grid.columns, grid.index, grid.to_numpy(float)


def _mh_axis_name(data, axis, col, options):
    name = axis + "_name"
    if options.get(axis + "_label"):
        return options[axis + "_label"]
    if name in data:
        return data[name].dropna().iat[0]
    return options.get("display_names", {}).get(col, col)


@archetype("contour_plot")
def draw_contour_plot(data, fields, options, style):
    """One rectangular grid, optional observations, design points and a feasibility mask."""
    for key in ("overlay_points", "filled", "contour_labels", "design_points", "shade_feasible_region"):
        if key in options and not isinstance(options[key], bool):
            raise ValueError(f"{key} must be a boolean")
    marks = options.get("mark_points", [])
    if not isinstance(marks, (list, tuple)) or any(not isinstance(m, str) or not m.strip() for m in marks):
        raise ValueError("mark_points must be a list or tuple of point groups")
    fig, ax = new_axes(style, grid=None)
    colors = style["colors"]
    x, y = fields["x"], fields["y"]
    grid = _mh_part(data, "grid") if "part" in data else data
    first = fields["z"]
    columns = list(first) if isinstance(first, (tuple, list)) else [first]
    while f"z{len(columns)+1}" in fields:
        columns.append(fields[f"z{len(columns)+1}"])
    guide_handles = []
    if options.get("shade_feasible_region"):
        ax.contourf(*_mh_grid(grid, x, y, fields.get("feasible", "feasible")), levels=[.5, 1.5],
                    colors=[colors["status"]["good"]], alpha=.22)
        guide_handles.append(mpl.patches.Patch(color=colors["status"]["good"], alpha=.22, label="Feasible"))
    for col, color in zip(columns, series_colors(style, len(columns))):
        coords = _mh_grid(grid, x, y, col)
        if options.get("filled"):
            cmap = mpl.colors.LinearSegmentedColormap.from_list("response", colors["sequential"])
            filled = ax.contourf(*coords, cmap=cmap)
            label = options.get("display_names", {}).get(col, "Prediction" if col == "z" else col)
            fig.colorbar(filled, ax=ax, orientation="horizontal", aspect=44, label=_mh_name(label))
        if not options.get("filled") or options.get("contour_labels"):
            levels = np.unique(grid[col + "_limit"].dropna()) if col + "_limit" in grid else None
            lines = ax.contour(*coords, colors=[color], levels=levels)
            if options.get("shade_feasible_region") and levels is not None:
                title = _mh_name(_mh_axis_name(grid, col, col, options))
                values = ", ".join(np.format_float_positional(float(level), trim="-") for level in levels)
                guide_handles.append(mpl.lines.Line2D([], [], color=color, label=f"{title}  {values}"))
            if options.get("contour_labels"):
                for text in ax.clabel(lines, inline=False, fontsize=style["font_size_min_pt"]):
                    text.set_rotation(0)
                    text.set_bbox(dict(facecolor=colors["surface"], edgecolor="none", pad=1))
    if options.get("overlay_points") or options.get("design_points"):
        points = _mh_part(data, "points")
        ax.scatter(points[x], points[y], color=colors["surface"], edgecolor=colors["text_primary"],
                   s=44, zorder=3, clip_on=False)
    mark_colors = series_colors(style, max(len(marks) + 1, 2))[1:]
    for name, color in zip(marks, mark_colors):
        points = _mh_part(data, name)
        ax.scatter(points[x], points[y], marker="*", s=200, color=color,
                   label=_mh_name(name), zorder=4)
    if guide_handles:
        fig.legend(handles=guide_handles + ax.get_legend_handles_labels()[0],
                   loc="outside upper center", ncols=min(len(guide_handles) + len(marks), 4))
    elif marks:
        fig.legend(loc="outside upper center", ncols=min(len(marks), 4))
    _mh_axes(ax, _mh_axis_name(data, "x", x, options), _mh_axis_name(data, "y", y, options), style)
    return fig


@archetype("attribution_map")
def draw_attribution_map(data, fields, options, style):
    """Measure the words before wrapping so neither wide glyphs nor short words dictate the grid."""
    fig, ax = new_axes(style, grid=None)
    colors = style["colors"]
    diverging = colors["diverging"]
    ramp = mpl.colors.LinearSegmentedColormap.from_list(
        "attribution", [diverging[k] for k in ("negative", "neutral", "positive")])
    values = data[fields["attribution"]]
    extent = values.abs().max() or 1
    scale = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-extent, extent), cmap=ramp)
    ax.set_axis_off()
    fig.colorbar(scale, ax=ax, orientation="horizontal", aspect=42,
                 label="Signed contribution relative to neutral")
    fig.draw_without_rendering()
    tokens = []
    for word, value in zip(data[fields["unit"]], values):
        rgba = scale.to_rgba(value)
        ink = "white" if sum(rgba[:3]) < 1.5 else colors["text_primary"]
        text = ax.text(0, 0, _mh_name(word), va="center", color=ink, transform=ax.transAxes,
                       bbox=dict(boxstyle="round,pad=.32", facecolor=rgba, edgecolor="none"))
        text.set_in_layout(False)
        tokens.append(text)
    size = style["font_size_pt"]
    while True:
        em = size * fig.dpi / 72
        gap = em / ax.bbox.width
        rows = [[]]
        left = gap / 2
        for text in tokens:
            text.set_fontsize(size)
            width = text.get_window_extent().width / ax.bbox.width
            if rows[-1] and left + width + gap / 2 > 1:
                rows.append([])
                left = gap / 2
            rows[-1].append((left, text))
            left += width + gap
        if len(rows) * 2.35 * em <= ax.bbox.height and all(
                t.get_window_extent().width + em <= ax.bbox.width for t in tokens):
            break
        size -= 1
        if size <= 0:
            raise ValueError("Attribution text does not fit the available area")
    pitch = min(3 * em / ax.bbox.height, 1 / len(rows))
    for i, row in enumerate(rows):
        y = .5 + ((len(rows) - 1) / 2 - i) * pitch
        for x, text in row:
            text.set_position((x, y))
    return fig


@archetype("decision_boundary")
def draw_decision_boundary(data, fields, options, style):
    fig, ax = new_axes(style, grid=None)
    x, y = fields["feature_a"], fields["feature_b"]
    grid, points = _mh_part(data, "grid"), _mh_part(data, "points")
    threshold = grid["threshold"].dropna().iat[0]
    coords = _mh_grid(grid, x, y, "probability")
    colors = series_colors(style, 2)
    ax.contourf(*coords, levels=[0, threshold, 1], colors=colors, alpha=.18)
    ax.contour(*coords, levels=[threshold], colors=[style["colors"]["text_primary"]], linewidths=2)
    for (name, frame), color in zip(points.groupby(fields["label"]), colors):
        ax.scatter(frame[x], frame[y], s=55, color=color, label=f"Class {_mh_name(name)}",
                   edgecolor=style["colors"]["surface"], linewidth=.8)
    _mh_axes(ax, _mh_axis_name(data, "x", x, options), _mh_axis_name(data, "y", y, options), style)
    fig.legend(loc="outside upper center", ncols=2)
    return fig


@archetype("silhouette")
def draw_silhouette(data, fields, options, style):
    fig, ax = new_axes(style, grid="x")
    groups = data.groupby(fields["cluster"], sort=False)
    labels, ticks = [], []
    start = 0
    for (name, frame), color in zip(groups, series_colors(style, groups.ngroups)):
        values = frame[fields["silhouette"]].sort_values()
        y = start + np.arange(len(values))
        ax.barh(y, values, height=1, color=color, linewidth=0)
        ticks.append((y[0] + y[-1]) / 2)
        labels.append(f"{_mh_name(name)}\n(n = {frame['size'].iat[0]:.0f})")
        start = y[-1] + 1 + len(data) * .03
    mean = data["mean_score"].iat[0]
    ax.axvline(0, color=style["colors"]["axis"], lw=1)
    ax.axvline(mean, ls="--", color=style["colors"]["text_primary"], label=f"Mean {mean:.3f}")
    ax.set_yticks(ticks, labels)
    ax.set(xlabel="Silhouette coefficient", xlim=(min(0, ax.get_xlim()[0]), 1))
    fig.legend(loc="outside upper center")
    return fig


@archetype("pca_biplot")
def draw_pca_biplot(data, fields, options, style):
    fig, ax = new_axes(style, grid=None)
    colors = style["colors"]
    scores, loadings = _mh_part(data, "scores"), _mh_part(data, "loadings")
    ax.axhline(0, color=colors["grid"], lw=1)
    ax.axvline(0, color=colors["grid"], lw=1)
    x = fields["variable"]
    ax.scatter(scores[x], scores["y"], s=65, color=colors["accent"], alpha=.65, label="Standardized input scores")
    notes = []
    color = colors["categorical"][1]
    for i, (_, row) in enumerate(loadings.iterrows()):
        end = row[x], row["y"]
        ax.add_patch(FancyArrowPatch((0, 0), end, arrowstyle="-|>", mutation_scale=16, lw=2,
                                     color=color, label="Scaled loadings" if not i else None))
        notes.append(ax.annotate(_mh_name(row[fields.get("label", "label")]), end, xytext=(0, 0),
                                 textcoords="offset points", fontsize=style["font_size_min_pt"]))
    _mh_axes(ax, f"First component  ({data['variance_x'].dropna().iat[0]:.1%})",
             f"Second\ncomponent\n({data['variance_y'].dropna().iat[0]:.1%})", style)
    ax.margins(.22)
    ax.set_aspect("equal", adjustable="datalim")
    fig.legend(loc="outside upper center", ncols=2)
    place_annotations(ax, notes)
    return fig


@archetype("dendrogram")
def draw_dendrogram(data, fields, options, style):
    fig, ax = new_axes(style, grid="x")
    colors = style["colors"]
    segments = _mh_part(data, "segments")
    leaves = _mh_part(data, "leaves")
    # Swap position and height for a left-hand leaf list.
    ax.plot(segments[["y0", "y1"]].to_numpy().T, segments[["x0", "x1"]].to_numpy().T,
            color=colors["accent"])
    names = [_mh_name(value) for value in leaves[fields["label"]]]
    ax.set_yticks(leaves["x0"], names)
    ax.set_xlabel("Ward linkage height   ·   Euclidean distance on standardized inputs")
    ax.set_xlim(left=0)
    ax.margins(y=.04)
    if "cut" in data and data["cut"].notna().any():
        cut = data["cut"].dropna().iat[0]
        ax.axvline(cut, ls="--", color=colors["categorical"][1], label=f"Cut at {cut:.2f}")
        fig.legend(loc="outside upper center")
    return fig


@archetype("andrews_curves")
def draw_andrews_curves(data, fields, options, style):
    fig, ax = new_axes(style)
    groups = data.groupby(fields["group"], sort=False)
    for (name, frame), color in zip(groups, series_colors(style, groups.ngroups)):
        for i, (_, curve) in enumerate(frame.groupby("observation", sort=False)):
            ax.plot(curve["t"], curve[fields["variable"]], color=color, alpha=.76,
                    label=_mh_name(name) if i == 0 else None)
    ax.set_xticks(np.pi * np.arange(-2, 3) / 2, ["−π", "−π/2", "0", "π/2", "π"])
    order = _mh_name(data["variable_order"].dropna().iat[0])
    _mh_axes(ax, "t    ·    Variable order: " + order, "f(t)", style)
    fig.legend(loc="outside upper center", ncols=groups.ngroups)
    return fig


@archetype("radviz")
def draw_radviz(data, fields, options, style):
    fig, ax = new_axes(style, grid=None)
    colors = style["colors"]
    anchors, points = _mh_part(data, "anchors"), _mh_part(data, "points")
    x = fields["variable"]
    ax.spines[:].set_visible(False)
    ax.set(xticks=[], yticks=[], xlim=(-1.5, 1.5), ylim=(-1.28, 1.28), aspect="equal",
           xlabel="Min–max scaling within each variable")
    ax.add_patch(Circle((0, 0), 1, fill=False, color=colors["axis"], lw=1.5))
    for u, v, label in anchors[[x, "y", "label"]].itertuples(index=False, name=None):
        ax.plot([0, u], [0, v], color=colors["grid"], lw=1, zorder=0)
        ax.text(u * 1.12, v * 1.12, _mh_name(label), va="center",
                ha="center" if np.isclose(u, 0) else "left" if u > 0 else "right")
    ax.scatter(anchors[x], anchors["y"], s=45, color=colors["axis"], zorder=3)
    groups = points.groupby(fields["group"], sort=False)
    for (name, frame), color in zip(groups, series_colors(style, groups.ngroups)):
        ax.scatter(frame[x], frame["y"], s=80, color=color, alpha=.85,
                   edgecolor=colors["surface"], linewidth=.85, label=_mh_name(name))
    fig.legend(loc="outside upper center", ncols=groups.ngroups)
    return fig
