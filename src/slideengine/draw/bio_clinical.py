"""Clinical and molecular results. Each exhibit uses one analysis sheet."""

import matplotlib as mpl
from matplotlib.patches import Patch, PathPatch, Wedge
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from ._base import archetype, new_axes, new_figure, place_annotations, series_colors, style_axes


def _bc_name(value):
    return str(value).replace("_", " ")


def _bc_ylabel(ax, label):
    ax.set_ylabel(label, rotation=0, ha="right", va="center")


@archetype("consort_flow")
def draw_consort_flow(data, fields, options, style):
    """The reason on a stage describes attrition since the preceding stage."""
    group, stage, count = fields["group"], fields["stage"], fields["count"]
    stages = data[stage].unique()
    arms = data[group].unique()
    counts = data.pivot(index=stage, columns=group, values=count).reindex(index=stages, columns=arms)
    if (counts.isna().any().any() or (counts < 0).any().any() or (counts % 1 != 0).any().any()
            or (counts.diff() > 0).any().any()):
        raise ValueError("Each arm needs non-increasing whole participant counts for all stages")
    fig, ax = new_axes(style, grid=None)
    ax.set_axis_off()
    ax.set(xlim=(-.5, len(arms) - .5), ylim=(.48 - len(stages), .94))
    colors = style["colors"]
    for i, (arm, color) in enumerate(zip(arms, series_colors(style, len(arms)))):
        rows = data[data[group] == arm].set_index(stage)
        ax.text(i, .66, _bc_name(arm), ha="center", va="center", color=color, weight="bold")
        for j, name in enumerate(stages):
            ax.add_patch(mpl.patches.Rectangle((i - .41, -j - .22), .82, .44,
                                                facecolor=mpl.colors.to_rgba(color, .08), edgecolor=color))
            ax.text(i, -j, f"{_bc_name(name)}    {counts.at[name, arm]:,.0f}",
                    ha="center", va="center", weight="bold")
            if j:
                x = i - .32
                ax.annotate("", xy=(x, -j + .22), xytext=(x, -j + .78),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
                if fields.get("reason"):
                    reason = rows.at[name, fields["reason"]]
                    if pd.notna(reason):
                        ax.text(i + .04, -j + .50, _bc_name(reason), ha="center", va="center",
                                color=colors["text_secondary"], fontsize=style["font_size_min_pt"])
    return fig


@archetype("nomogram")
def draw_nomogram(data, fields, options, style):
    """Align predictor points with one common ruler and total points with probabilities."""
    variable, value, points = fields["variable"], fields["value"], fields["points"]
    reference = data[data["part"] == "reference"]
    total = data[data["part"] == "total"]
    predictors = data[data["part"] == "predictor"]
    if reference.empty or total.empty or predictors.empty:
        raise ValueError("Nomogram requires reference, predictor and total rows")
    maximum = reference[points].max()
    peak = predictors[points].max()
    if (maximum <= 0 or total[points].max() <= 0 or not np.isfinite(data[points]).all()
            or (peak > maximum and not np.isclose(peak, maximum))):
        raise ValueError("Nomogram points must fit the supplied scales")
    rows = [("Points", reference, points, maximum)]
    rows.extend((_bc_name(k), frame, value, maximum) for k, frame in predictors.groupby(variable, sort=False))
    rows.extend([("Total points", total, points, total[points].max()),
                 ("Probability", total, value, total[points].max())])
    fig, ax = new_axes(style, grid=None)
    ax.set(xlim=(-.06, 1.07), ylim=(.26 - len(rows), .42))
    ax.set_yticks(-np.arange(len(rows)), [row[0] for row in rows])
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    tick_font = mpl.font_manager.FontProperties(size=style["font_size_min_pt"])
    for j, (_, frame, column, scale) in enumerate(rows):
        color = style["colors"]["axis" if 0 < j < len(rows) - 2 else "accent"]
        frame = frame.sort_values(points)
        x = frame[points].to_numpy() / scale
        ax.plot([x.min(), x.max()], [-j, -j], lw=1.5, color=color)
        ax.vlines(x, -j - .09, -j + .09, color=color)
        labels = []
        for label in frame[column]:
            if isinstance(label, (float, int)):
                label = f"{label:.3f}" if j == len(rows) - 1 else f"{label:.2f}"
                label = label.rstrip("0").rstrip(".")
            labels.append(_bc_name(label))
        # For small coefficients the whole predictor ruler may occupy only a few
        # pixels. Keep tick positions exact and fan out labels with leaders.
        width = max(renderer.get_text_width_height_descent(s + "  ", tick_font, False)[0] for s in labels)
        gap = width * np.ptp(ax.get_xlim()) / ax.bbox.width
        narrow = (np.diff(x) < gap).any()
        span = gap * (len(x) - 1)
        left = np.clip((x[0] + x[-1] - span) / 2, 0, max(0, 1 - span))
        slots = left + np.arange(len(x)) * gap if narrow else x
        for pos, slot, label in zip(x, slots, labels):
            if narrow:
                ax.plot([pos, slot], [-j - .09, -j - .26], color=color, lw=.7)
            ax.text(slot, -j - (.28 if narrow else .16), label, ha="center", va="top",
                    fontproperties=tick_font, color=color)
    return fig


@archetype("ae_dot_forest")
def draw_ae_dot_forest(data, fields, options, style):
    difference = fields["risk_difference"]
    frame = data.iloc[np.argsort(-data[difference].abs().to_numpy(), kind="stable")]
    fig = new_figure(style)
    rates, effects = fig.subplots(1, 2, sharey=True)
    y = np.arange(len(frame))
    colors = style["colors"]
    for ax in rates, effects:
        style_axes(ax, style, grid="y")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    rates.set_yticks(y, [_bc_name(k) for k in frame[fields["event"]]])
    rates.set_ylim(len(y) - .5, -.5)
    a, b = frame[fields["rate_a"]], frame[fields["rate_b"]]
    rates.hlines(y, a, b, color=colors["context"])
    for values, color, label, marker in zip((a, b), series_colors(style, 2), ("Arm A", "Arm B"), ("o", "D")):
        rates.scatter(values, y, color=color, label=label, s=82, marker=marker, zorder=3, clip_on=False)
    rates.set_xlim(left=0)
    rates.set_xlabel("Incidence")
    effects.axvline(0, color=colors["axis"], linestyle="--")
    effects.hlines(y, frame[fields["lower"]], frame[fields["upper"]], color=colors["accent"], lw=2)
    effects.scatter(frame[difference], y, color=colors["accent"], marker="s", s=68, label="Risk difference with CI")
    effects.set_xlabel("Arm A minus arm B")
    fig.legend(loc="outside upper center", ncols=3)
    return fig


@archetype("manhattan")
def draw_manhattan(data, fields, options, style):
    chromosome, position, p = fields["chromosome"], fields["position"], fields["p_value"]
    if not ((data[p] > 0) & (data[p] <= 1)).all():
        raise ValueError("Manhattan p-values must be positive and at most one")
    fig, ax = new_axes(style)
    offset, ticks, labels, notes = 0, [], [], []
    colors = series_colors(style, 2)
    for i, (name, rows) in enumerate(data.groupby(chromosome, sort=False)):
        x = offset + rows[position]
        y = -np.log10(rows[p])
        ax.scatter(x, y, color=colors[i % 2], s=24, rasterized=options.get("rasterize_points", False))
        ticks.append((offset + x.max()) / 2)
        labels.append(_bc_name(name))
        offset = x.max()
        if "label" in rows:
            for a, b, label in zip(x, y, rows["label"]):
                if pd.notna(label) and str(label).strip():
                    notes.append(ax.annotate(_bc_name(label), (a, b), xytext=(0, 8), textcoords="offset points",
                                             ha="center", fontsize=style["font_size_min_pt"]))
    ax.set_xticks(ticks, labels)
    ax.set_xlabel("Position by chromosome")
    _bc_ylabel(ax, "−log₁₀ p")
    ax.yaxis.label.set_fontfamily("DejaVu Sans")  # Includes the subscript glyphs.
    ax.axhline(data["threshold"].dropna().iat[0], ls="--", color=style["colors"]["axis"],
               label="Significance threshold")
    ax.margins(x=.04, y=.18)
    ax.set_ylim(bottom=0)
    fig.legend(loc="outside upper center")
    place_annotations(ax, notes)
    return fig


@archetype("gsea_running_score")
def draw_gsea_running_score(data, fields, options, style):
    frame = data.sort_values(fields["rank"])
    x, score = frame[fields["rank"]], frame[fields["running_score"]]
    metric = frame[fields["rank_metric"]]
    hit = frame[fields["in_set"]].astype(str).str.lower().isin(["1", "1.0", "true", "yes"])
    fig = new_figure(style)
    trace, barcode, ranks = fig.subplots(3, 1, height_ratios=[3, .65, 1.25], sharex=True)
    colors = style["colors"]
    for ax in trace, barcode, ranks:
        style_axes(ax, style, grid=None)
    trace.axhline(0, lw=1, color=colors["axis"])
    trace.plot(x, score, color=colors["accent"], lw=2.5,
               label=f"NES {frame['nes'].dropna().iat[0]:.3f}     FDR {frame['fdr'].dropna().iat[0]:.3f}")
    _bc_ylabel(trace, "Running\nscore")
    barcode.vlines(x[hit], 0, 1, color=colors["text_primary"])
    barcode.spines[:].set_visible(False)
    barcode.set_yticks([])
    _bc_ylabel(barcode, "Hits")
    for sign, mask in (("positive", metric >= 0), ("negative", metric <= 0)):
        ranks.fill_between(x, 0, metric, where=mask, interpolate=True, color=colors["diverging"][sign])
    ranks.yaxis.set_major_locator(MaxNLocator(nbins=3))
    _bc_ylabel(ranks, "Rank\nmetric")
    ranks.set_xlabel("Rank in ordered gene list")
    fig.legend(loc="outside upper center")
    return fig


@archetype("oncoprint")
def draw_oncoprint(data, fields, options, style):
    gene, sample, alteration = fields["gene"], fields["sample"], fields["alteration"]
    # Keep repeated alterations in one cell, but count each altered sample only once per gene.
    changed = data[data[alteration].notna() & data[alteration].ne("Wild type")]
    observed = changed.drop_duplicates([gene, sample])

    def frequency(role):
        counts = observed.groupby(role).size().reindex(data[role].unique(), fill_value=0)
        return counts.sort_values(ascending=False, kind="stable")

    rows, cols = frequency(gene), frequency(sample)
    types = list(changed[alteration].unique())
    palette = dict(zip(types, series_colors(style, len(types))))
    palette["Wild type"] = style["colors"]["diverging"]["neutral"]
    fig = new_figure(style)
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 4], width_ratios=[4, 1])
    ax = fig.add_subplot(grid[1, 0])
    above = fig.add_subplot(grid[0, 0], sharex=ax)
    side = fig.add_subplot(grid[1, 1], sharey=ax)
    above.bar(np.arange(len(cols)), cols, color=style["colors"]["axis"])
    side.barh(np.arange(len(rows)), rows, color=style["colors"]["axis"])
    style_axes(above, style, grid=None)
    style_axes(side, style, grid=None)
    above.tick_params(labelbottom=False)
    side.tick_params(labelleft=False)
    above.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
    side.xaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
    _bc_ylabel(above, "Genes")
    side.set_xlabel("Samples")
    ax.set_facecolor(palette["Wild type"])
    for (g, s), records in changed.groupby([gene, sample], sort=False):
        i, j = rows.index.get_loc(g), cols.index.get_loc(s)
        labels = records[alteration].unique()
        for k, label in enumerate(labels):
            ax.add_patch(mpl.patches.Rectangle((j - .5, i - .5 + k / len(labels)), 1, 1 / len(labels),
                                                facecolor=palette[label]))
    ax.set(xlim=(-.5, len(cols) - .5), ylim=(len(rows) - .5, -.5), xlabel="Sample")
    ax.set_xticks(range(len(cols)), [_bc_name(k) for k in cols.index])
    ax.set_yticks(range(len(rows)), [_bc_name(k) for k in rows.index])
    ax.set_xticks(np.arange(len(cols)) - .5, minor=True)
    ax.set_yticks(np.arange(len(rows)) - .5, minor=True)
    ax.tick_params(which="both", length=0)
    ax.grid(which="minor", color=style["colors"]["surface"], lw=3)
    ax.spines[:].set_visible(False)
    fig.legend(handles=[Patch(color=c, label=_bc_name(k)) for k, c in palette.items()],
               loc="outside upper center", ncols=3)
    return fig


@archetype("sequence_logo")
def draw_sequence_logo(data, fields, options, style):
    """Map the exact outline bounds of each glyph to its allotted stack height in bits."""
    position, symbol, information = fields["position"], fields["symbol"], fields["information"]
    if (data[information] < 0).any():
        raise ValueError("Sequence logo information must be nonnegative")
    alphabet = sorted(data[symbol].unique())
    palette = style["colors"]["categorical"]
    glyphs = {s: TextPath((0, 0), str(s), prop=mpl.font_manager.FontProperties(weight="bold"))
              for s in alphabet}
    fig, ax = new_axes(style)
    positions = data[position].unique()
    peak = 0
    for j, (_, frame) in enumerate(data.groupby(position, sort=False)):
        bottom = 0
        for s, height in frame.sort_values(information)[[symbol, information]].itertuples(index=False, name=None):
            if height == 0:
                continue
            path = glyphs[s]
            bounds = path.get_extents()
            transform = (mpl.transforms.Affine2D().translate(-bounds.x0, -bounds.y0)
                         .scale(.86 / bounds.width, height / bounds.height).translate(j - .43, bottom))
            ax.add_patch(PathPatch(path, transform=transform + ax.transData, lw=0,
                                   facecolor=palette[alphabet.index(s) % len(palette)]))
            bottom += height
        peak = max(peak, bottom)
    ax.set(xlim=(-.5, len(positions) - .5), ylim=(0, peak * 1.06 if peak else 1), xlabel="Position")
    ax.set_xticks(range(len(positions)), positions)
    _bc_ylabel(ax, "Information\n(bits)")
    return fig


@archetype("circos")
def draw_circos(data, fields, options, style):
    """Equal chromosome sectors, genomic intervals on the inner track, and curved links."""
    chromosome, start, end = fields["chromosome"], fields["start"], fields["end"]
    target, value = fields.get("target_chromosome"), fields.get("value")
    if (data[start] < 0).any() or (data[end] < data[start]).any():
        raise ValueError("Chromosome intervals require nonnegative, ordered coordinates")
    lengths = data.groupby(chromosome, sort=False)[end].max().to_dict()
    if target:
        for key, rows in data.groupby(target, sort=False):
            size = rows["target_position"].max() if "target_position" in rows else 0
            lengths[key] = max(lengths.get(key, 0), size)
    fig, ax = new_axes(style, grid=None)
    ax.set_axis_off()
    ax.set(aspect="equal", xlim=(-1.25, 1.25), ylim=(-1.25, 1.25))
    colors = style["colors"]
    sector = 360 / len(lengths)
    span = sector * .94
    mid = {key: 90 - (i + .5) * sector for i, key in enumerate(lengths)}

    def angle(key, pos):
        return mid[key] + (.5 - pos / lengths[key]) * span if lengths[key] else mid[key]

    def point(degrees, radius):
        return radius * np.array([np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))])

    for i, (key, center) in enumerate(mid.items()):
        ax.add_patch(Wedge((0, 0), 1, center - span / 2, center + span / 2, width=.075,
                           color=colors["axis" if i % 2 else "context"]))
        ax.text(*point(center, 1.13), _bc_name(key), rotation=0, ha="center", va="center")
    legend = {"Chromosome": colors["axis"], "Interval": colors["accent"]}
    for _, row in data.iterrows():
        key = row[chromosome]
        a, b = angle(key, row[end]), angle(key, row[start])
        ax.add_patch(Wedge((0, 0), .90, a, b, width=.06, color=colors["accent"]))
        if target and pd.notna(row[target]):
            other = row[target]
            dest = angle(other, row["target_position"]) if "target_position" in row else mid[other]
            path = mpl.path.Path([point((a + b) / 2, .84), (0, 0), point(dest, .84)],
                                 [mpl.path.Path.MOVETO, mpl.path.Path.CURVE3, mpl.path.Path.CURVE3])
            if value:
                sign = "positive" if row[value] > 0 else "negative" if row[value] < 0 else "neutral"
                color = colors["diverging"][sign]
                legend[f"{sign.capitalize()} link"] = color
            else:
                color = legend["Link"] = colors["categorical"][1]
            ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, lw=2.5, alpha=.8))
    fig.legend(handles=[Patch(color=c, label=k) for k, c in legend.items()], loc="outside right center")
    return fig
