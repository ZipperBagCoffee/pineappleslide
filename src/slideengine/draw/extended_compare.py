"""Comparison and distribution forms for table-based extended charts."""

from ._base import (
    archetype, emphasis_colors, format_number, matplotlib, new_axes, new_figure,
    np, pd, place_annotations, series_colors, validate_options,
)


def _xc_name(column, options):
    return options.get("display_names", {}).get(column, str(column).replace("_", " "))


def _xc_number(value, options, *, with_unit=True):
    decimals = options.get("value_decimals")
    if decimals is None:
        decimals = 0 if float(value).is_integer() else max(2, -int(np.floor(np.log10(abs(value)))))
    unit = options.get("value_unit", "") if with_unit else ""
    return format_number(value, decimals, unit)


def _xc_references(ax, frame, options, style):
    notes = []
    for vertical, key in ((True, "x_reference_lines"), (False, "reference_lines")):
        for item in options.get(key, []):
            if isinstance(item, str):
                values, label = frame[item].dropna().unique(), _xc_name(item, options)
            elif isinstance(item, dict):
                values, label = [item["value"]], item.get("label")
            else:
                values, label = [item], None
            for v in values:
                rule = ax.axvline if vertical else ax.axhline
                rule(v, color=style["colors"]["axis"], lw=1.2, ls="--")
                if label:
                    notes.append(ax.annotate(label, (v, .95) if vertical else (.95, v),
                                             xycoords=("data", "axes fraction") if vertical else ("axes fraction", "data"),
                                             xytext=(0, 0), textcoords="offset points", ha="center", va="center",
                                             fontsize=style["font_size_min_pt"]))
    place_annotations(ax, notes)


@archetype("polar_bar")
def draw_polar_bar(data, fields, options, style):
    category, value = fields["category"], fields["value"]
    rows = data.dropna(subset=[category, value])
    values = rows[value].to_numpy(float)
    if not len(values) or values.min() < 0 or options.get("log_scale") or not options.get("zero_baseline", True):
        raise ValueError("Polar sectors require nonnegative values on a linear scale from zero")
    radii = np.sqrt(values) if options.get("encoding", "area") == "area" else values
    labels = [str(x) for x in rows[category]]
    colors = emphasis_colors(labels, options.get("emphasis") or [labels[np.argmax(values)]], style)
    angles = np.arange(len(rows)) * (2 * np.pi / len(rows))
    fig = new_figure(style)
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.grid(False)
    ax.spines["polar"].set_visible(False)
    ax.set(xticks=[], yticks=[])
    ax.bar(angles, radii, width=2 * np.pi / len(rows), color=colors, edgecolor=style["colors"]["surface"])
    outside = radii.max() or 1
    ax.set_ylim(0, 1.35 * outside)
    for theta, label, quantity in zip(angles, labels, values):
        if options.get("value_labels", True):
            label += "\n" + _xc_number(quantity, options)
        ax.text(theta, 1.16 * outside, label, ha="center", va="center", fontsize=style["font_size_min_pt"])
    return fig


@archetype("parallel_coordinates")
def draw_parallel_coordinates(data, fields, options, style):
    first = fields["value"]
    columns = list(first) if isinstance(first, (tuple, list)) else [first]
    while f"value{len(columns) + 1}" in fields:
        columns.append(fields[f"value{len(columns) + 1}"])
    rows = data.dropna(subset=columns + [fields["label"]] + ([fields["color"]] if "color" in fields else []))
    log = options.get("y_scale") == "log"
    fig, ax = new_axes(style, grid=None)
    ax.spines[:].set_visible(False)
    ax.set(ylim=(-.12, 1.12), yticks=[])
    profiles = []
    for i, col in enumerate(columns):
        if pd.api.types.is_numeric_dtype(rows[col]):
            a = rows[col].to_numpy(float)
            endpoints = [_xc_number(v, options, with_unit=False) for v in (a.min(), a.max())]
            if log:
                if a.min() <= 0:
                    raise ValueError("Log axes require positive measurements")
                a = np.log(a)
        else:
            a, names = pd.factorize(rows[col])
            endpoints = [str(names[0]), str(names[-1])]
        profiles.append((a - a.min()) / np.ptp(a) if np.ptp(a) else np.full(len(a), .5))
        ax.vlines(i, 0, 1, color=style["colors"]["axis"], lw=1)
        for y, label in zip((-.06, 1.06), endpoints):
            ax.text(i, y, label, ha="center", va="center", fontsize=style["font_size_min_pt"])
    x = np.arange(len(columns))
    ax.set_xticks(x, [_xc_name(c, options) for c in columns])
    scale = "log" if log else "linear"
    ax.set_xlabel(f"Sheet order  ·  min to max on each axis ({scale})")
    if "color" in fields:
        group = rows[fields["color"]]
        if pd.api.types.is_numeric_dtype(group):
            ramp = matplotlib.colors.LinearSegmentedColormap.from_list("score", style["colors"]["sequential"])
            key = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(group.min(), group.max()), cmap=ramp)
            fig.colorbar(key, ax=ax, orientation="horizontal", label=_xc_name(group.name, options), aspect=50)
            colors, labels = key.to_rgba(group), [None] * len(group)
        else:
            codes, names = pd.factorize(group)
            palette = series_colors(style, names, fields["color"])
            colors = [palette[k] for k in codes]
            labels = [None if duplicate else str(label) for label, duplicate in zip(group, group.duplicated())]
    else:
        names = rows[fields["label"]].astype(str)
        colors = emphasis_colors(names, options.get("emphasis") or [names.iloc[0]], style)
        labels = [name if c == style["colors"]["accent"] else None for name, c in zip(names, colors)]
    lines = np.array(profiles).T
    if options.get("highlight") == "top" and "color" in fields:
        scores = rows[fields["color"]]
        if pd.api.types.is_numeric_dtype(scores):
            best = scores.argmax()
            ax.plot(x, lines[best], color=colors[best], marker="o", lw=4, zorder=3, label="Best trial")
    for profile, color, label in zip(lines, colors, labels):
        context = isinstance(color, str) and color == style["colors"]["context"]
        ax.plot(x, profile, color=color, alpha=.65 if context else .95, lw=1.4 if context else 2.6,
                zorder=1 if context else 2, label=label)
    handles, names = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, names, loc="outside upper center", ncols=min(len(names), 4))
    return fig


def _xc_drawing_values(name, fields, frame, options):
    """Sheet rows and formulas shared by the renderer and the number ledger."""
    value = fields["value"]
    if name == "violin":
        group = fields.get("group")
        rows = frame.dropna(subset=[value, group] if group else [value])
        if group:
            n = rows.groupby(group, observed=True)[value].transform("size")[~rows[group].duplicated()]
        else:
            n = pd.Series([len(rows)], index=rows.index[:1])
        yield "violin_n", n, f"count of observed {value} per {group or 'sample'}", "count"
    elif name == "mekko" and "series" in fields:
        cat, series = fields["category"], fields["series"]
        rows = frame.dropna(subset=[cat, series, value])
        totals = rows.groupby(cat, observed=True)[value].transform("sum")
        if (totals <= 0).any() or (rows[value] < 0).any():
            raise ValueError("Each Mekko stack requires nonnegative segments and a positive total")
        widths = totals[~rows[cat].duplicated()]
        cells = rows.groupby([cat, series], observed=True)[value].transform("sum")
        first = ~rows.duplicated([cat, series])
        yield "mekko_total", widths, f"sum({value}) by {cat}", options.get("value_unit", "")
        yield "mekko_share", 100 * widths / widths.sum(), f"100 * sum({value}) by {cat} / grand total", "%"
        yield "mekko_pct", (100 * cells / totals)[first], f"100 * sum({value}) by {cat}, {series} / stack total", "%"
        if options.get("shading") == "residual":
            by_series = rows.groupby(series, observed=True)[value].transform("sum")
            expected = totals * by_series / widths.sum()
            if (expected <= 0).any():
                raise ValueError("Pearson residuals need positive expected counts")
            yield "residual", ((cells - expected) / np.sqrt(expected))[first], (
                f"({value} - expected) / sqrt(expected), expected = {cat} total * {series} total / grand total"
            ), ""
    elif name == "mekko":
        if "width" not in fields:
            raise ValueError("Mekko requires either a series or a width field")
        width = fields["width"]
        rows = frame.dropna(subset=[fields["category"], width, value])
        if rows.empty:
            raise ValueError("Mekko requires at least one complete row")
        yield "mekko_width", pd.Series([rows[width].sum()], index=rows.index[:1]), f"sum({width})", ""


def _xc_stack(ax, rows, fields, options, style, metrics):
    cat, series, value = fields["category"], fields["series"], fields["value"]
    sort = options.get("sort", "none")
    totals = metrics["mekko_total"]
    if sort != "none":
        totals = totals.sort_values(ascending=sort == "asc", kind="stable")
    names = rows.loc[totals.index, cat]
    groups = list(rows[series].unique())
    cells = rows.loc[metrics["mekko_pct"].index, [cat, series]].copy()
    matrix = metrics["mekko_pct"].set_axis(pd.MultiIndex.from_frame(cells)).unstack()
    shares = matrix.reindex(index=names, columns=groups).fillna(0)
    left = totals.cumsum().to_numpy() - totals.to_numpy()
    center = left + totals.to_numpy() / 2
    labels = [f"{c}\n{_xc_number(totals[i], options)} ({metrics['mekko_share'][i]:.0f}%)"
              for i, c in names.items()]
    ax.set_xticks(center, labels)
    ax.set(xlim=(0, totals.sum()), ylim=(0, 100), xlabel=options.get("x_label") or _xc_name(value, options))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    residual = options.get("shading") == "residual"
    bottom = np.zeros(len(totals))
    if residual:
        deviations = metrics["residual"].set_axis(pd.MultiIndex.from_frame(cells)).unstack()
        dev = deviations.reindex(index=names, columns=groups).fillna(0).to_numpy()
        limit = np.max(np.abs(dev)) or 1
        colors = style["colors"]["diverging"]
        ramp = matplotlib.colors.LinearSegmentedColormap.from_list("residual", list(colors.values()))
        key = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-limit, limit), cmap=ramp)
        ax.figure.colorbar(key, ax=ax, orientation="horizontal", label="Pearson residual", aspect=50)
    else:
        palette = series_colors(style, len(groups))
    for j, group in enumerate(groups):
        heights = shares[group].to_numpy()
        color = key.to_rgba(dev[:, j]) if residual else palette[j]
        ax.bar(left, heights, width=totals, bottom=bottom, align="edge", color=color,
               alpha=.7, edgecolor=style["colors"]["surface"], label=str(group))
        for x, y, h in zip(center, bottom, heights):
            if h > 0 and options.get("value_labels", True):
                text = f"{group}\n{h:.0f}%" if residual else f"{h:.0f}%"
                ax.text(x, y + h / 2, text, ha="center", va="center", fontsize=style["font_size_min_pt"])
        bottom += heights
    if not residual:
        _xc_legend(ax.figure, *ax.get_legend_handles_labels())


def _xc_legend(fig, handles, texts):
    """A legend above the plot, in as many columns as fit the picture's width."""
    for columns in range(len(handles), 0, -1):
        legend = fig.legend(handles, texts, loc="outside upper center", ncols=columns)
        fig.draw_without_rendering()
        if columns == 1 or legend.get_window_extent().width <= fig.bbox.width:
            return legend
        legend.remove()


@archetype("mekko")
def draw_mekko(data, fields, options, style):
    if options.get("log_scale") or not options.get("zero_baseline", True):
        raise ValueError("Mekko bars require a linear scale from zero")
    if "series" not in fields and "width" not in fields:
        raise ValueError("Mekko requires either a series or a width field")
    cat, value = fields["category"], fields["value"]
    rows = data.dropna(subset=[cat, value, fields["series"] if "series" in fields else fields["width"]])
    if rows.empty:
        raise ValueError("Mekko requires at least one complete row")
    metrics = {key: cells for key, cells, _, _ in _xc_drawing_values("mekko", fields, rows, options)}
    fig, ax = new_axes(style)
    if "series" in fields:
        _xc_stack(ax, rows, fields, options, style, metrics)
    else:
        width = fields["width"]
        if (rows[width] <= 0).any() or ((rows[value] < 0).any() and not options.get("allow_negative")):
            raise ValueError("Mekko bars need positive widths and nonnegative heights unless allow_negative is set")
        sort = options.get("sort", "none")
        key = fields[options.get("sort_by", "value")]
        if sort != "none":
            rows = rows.sort_values(key, ascending=sort == "asc", kind="stable")
        total = metrics["mekko_width"].iloc[0]
        left = rows[width].cumsum() - rows[width]
        centers = left + rows[width] / 2
        colors = emphasis_colors(rows[cat], options.get("emphasis"), style)
        ax.bar(left, rows[value], width=rows[width], align="edge", color=colors, edgecolor=style["colors"]["surface"])
        ax.axhline(0, color=style["colors"]["axis"], lw=1)
        ax.set_xlim(0, total)
        ax.margins(y=.15)
        ax.set_ylabel(options.get("y_label") or _xc_name(value, options), rotation=0, loc="top", va="top")
        x_label = options.get("x_label") or _xc_name(width, options)
        if options.get("cumulative_width_axis"):
            x_label = f"Cumulative {x_label}\nOrdered by {_xc_name(key, options)}"
        else:
            ax.set_xticks(centers, rows[cat].astype(str))
        ax.set_xlabel(f"{x_label}  ·  total {_xc_number(total, {})}")
        notes = []
        for x, label, v in zip(centers, rows[cat], rows[value]):
            text = str(label) if options.get("cumulative_width_axis") else ""
            if options.get("value_labels", True):
                text = (text + "\n" + _xc_number(v, options)).strip()
            if text:
                notes.append(ax.annotate(text, (x, v), xytext=(0, 4 if v >= 0 else -4),
                                         textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top",
                                         fontsize=style["font_size_min_pt"]))
        place_annotations(ax, notes)
    _xc_references(ax, rows, options, style)
    return fig


def _xc_time_table(data, fields, key):
    time, group, value = fields["time"], fields[key], fields["value"]
    frame = data.dropna(subset=[time, group])
    wide = frame.pivot(index=group, columns=time, values=value).reindex(index=frame[group].unique())
    if pd.api.types.is_string_dtype(frame[time]):
        wide = wide.reindex(columns=frame[time].unique())
    return wide


def _xc_time_names(times, style):
    """The periods as the reader names them. Dates written as text ("2025-01-01") are dates too; other text stays."""
    if not isinstance(times, pd.DatetimeIndex):
        texts = times.astype(str)
        dates = pd.to_datetime(texts, format="%Y-%m-%d", errors="coerce")
        if dates.isna().any():
            return list(texts)
        times = dates
    english = style.get("language", "en") == "en"              # month names of other languages are not in strftime
    if times.to_period("M").is_unique:
        return list(times.strftime("%b %Y" if english else "%Y-%m"))
    return list(times.strftime("%d %b %Y" if english else "%Y-%m-%d"))


def _xc_time_ticks(ax, times, style):
    """Name every period, or every 2nd, 3rd, ... from the first where the names need more room. Call it last: the room is
    measured on the plot as it is."""
    names, fig = _xc_time_names(times, style), ax.figure
    fig.draw_without_rendering()
    probe = fig.text(0, 0, "", fontsize=style["font_size_min_pt"])
    widest = 0
    for name in names:
        probe.set_text(name)
        widest = max(widest, probe.get_window_extent(fig.canvas.get_renderer()).width)
    probe.remove()
    air = style["font_size_min_pt"] * fig.dpi / 72              # one em between neighbours
    apart = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    step = max(1, int(np.ceil((widest + air) / apart)))
    ticks = np.arange(0, len(names), step)
    ax.set_xticks(ticks, [names[tick] for tick in ticks])


@archetype("bump")
def draw_bump(data, fields, options, style):
    wide = _xc_time_table(data, fields, "category")
    ribbon, words = options.get("mark") == "ribbon", options.get("words") or {}
    fig, ax = new_axes(style, grid=None if ribbon else "y")
    x = np.arange(wide.shape[1])
    ax.set_xlim(0, len(x) - 1)
    ax.spines[:].set_visible(False)
    if ribbon:
        wide = wide.fillna(0)
        if wide.min().min() < 0:
            raise ValueError("Area bump requires nonnegative band thicknesses")
        top = wide.apply(lambda col: col.sort_values(ascending=False, kind="stable").cumsum().reindex(col.index))
        centers = top - wide / 2
        ax.set_ylim(wide.sum().max(), 0)
        ax.set_yticks([])
        colors = series_colors(style, len(wide))
        # Smoothstep interpolation keeps the two edges parallel at each period.
        u = np.linspace(0, 1, 33)
        mix = u**2 * (3 - 2 * u)
        grid = (x[:-1, None] + u).ravel()

        def smooth(values):
            return (values[:-1, None] * (1 - mix) + values[1:, None] * mix).ravel()

        for (_, end), (_, thickness), color in zip(top.iterrows(), wide.iterrows(), colors):
            ax.fill_between(grid, smooth((end - thickness).to_numpy()), smooth(end.to_numpy()),
                            facecolor=color, alpha=.78, edgecolor=style["colors"]["surface"])
        ax.set_xlabel(words.get("band_width", "Band width reflects {name}").format(name=_xc_name(fields["value"], options)))
    else:
        # The rank transform occurs before drawing. Preserve ties.
        centers = wide
        colors = emphasis_colors(wide.index, options.get("emphasis") or [wide.iloc[:, -1].idxmin()], style)
        ax.set_ylim(wide.max().max() + .5, .5)
        ax.set_yticks(np.arange(1, wide.max().max() + 1), labels=[])
        for (_, rank), color in zip(wide.iterrows(), colors):
            # The first and last dots stand on the edge of the plot: they are drawn whole, not cut there.
            ax.plot(x, rank, marker="o", lw=3, ms=8, color=color, clip_on=False,
                    zorder=3 if color == style["colors"]["accent"] else 2)
        ax.set_xlabel(words.get("rank_axis", "Rank  ·  highest first"))
    for side, align, offset in ((0, "right", -9), (-1, "left", 9)):
        ends = centers.iloc[:, side].dropna().sort_values(kind="stable")
        for name, y in ends.items():
            label = str(name) if ribbon else f"{int(y)}   {name}"
            tied = ends[ends == y]
            shift = ((len(tied) - 1) / 2 - tied.index.get_loc(name)) * style["font_size_pt"] * 1.25
            ax.annotate(label, (x[side], y), xytext=(offset, shift), textcoords="offset points",
                        ha=align, va="center", fontsize=style["font_size_min_pt"])
    _xc_time_ticks(ax, wide.columns, style)
    return fig


@archetype("horizon")
def draw_horizon(data, fields, options, style):
    wide = _xc_time_table(data, fields, "series")
    fig, ax = new_axes(style, grid=None)
    ax.spines[:].set_visible(False)
    ax.set(xlim=(0, wide.shape[1] - 1), ylim=(-.1, len(wide)))
    ax.set_yticks(np.arange(len(wide)) + .42, wide.index[::-1])
    # Three equal bands per side of zero (CH-0041). Interpolate before clipping
    # so a sign change leaves a valley, not overlapping positive/negative ink.
    width = (np.nanmax(np.abs(wide.to_numpy())) or 1) / 3
    x = np.arange(wide.shape[1])
    dense = np.linspace(0, x[-1], max(len(x), style["width_px"]))
    palette = style["colors"]["diverging"]
    for i, y in enumerate(wide.to_numpy()[::-1]):
        values = np.interp(dense, x, y) / width
        for sign, key in ((1, "positive"), (-1, "negative")):
            for band, opacity in enumerate((.28, .55, 1)):
                level = np.clip(sign * values - band, 0, 1)
                ax.fill_between(dense, i, i + .85 * level, color=palette[key], alpha=opacity,
                                lw=0, label=key.capitalize() if i == 0 and band == 2 else None)
    fig.legend(loc="outside upper center", ncols=2)
    ax.set_xlabel(f"{_xc_name(fields['value'], options)}  ·  three bands per sign, darker for larger values")
    _xc_time_ticks(ax, wide.columns, style)
    return fig


def _xc_groups(data, fields):
    value = fields["value"]
    if "group" in fields:
        groups = data.groupby(fields["group"], observed=True, sort=False)[value]
    else:
        groups = [("", data[value])]
    return [(str(name), np.sort(v.dropna().to_numpy(float))) for name, v in groups if v.count()]


def _xc_densities(groups):
    """Use one Scott bandwidth for all groups and the same grid for every curve."""
    values = np.concatenate([a for _, a in groups])
    std = np.std(values, ddof=1) if len(values) > 1 else 0
    bandwidth = std * len(values) ** (-.2)
    if not bandwidth:
        raise ValueError("Density needs at least two distinct observations")
    # As in distribution.py, evaluate at 256 points in chunks of 2000 samples.
    # Three Gaussian standard deviations cover the tails beyond the sample.
    grid = np.linspace(values.min() - 3 * bandwidth, values.max() + 3 * bandwidth, 256)
    for name, sample in groups:
        density = np.zeros_like(grid)
        for start in range(0, len(sample), 2000):
            z = (grid[:, None] - sample[start:start + 2000]) / bandwidth
            density += np.exp(-.5 * z**2).sum(axis=1)
        yield name, sample, grid, density / density.max()


@archetype("ridgeline")
def draw_ridgeline(data, fields, options, style):
    groups = sorted(_xc_groups(data, fields), key=lambda item: np.median(item[1]))
    fig, ax = new_axes(style, grid="x")
    ax.spines["left"].set_visible(False)
    colors = style["colors"]
    for i, (_, _, grid, density) in enumerate(_xc_densities(groups)):
        y = len(groups) - 1 - i
        profile = y + 1.2 * density
        ax.fill_between(grid, y, profile, color=colors["sequential"][1], zorder=2 * i + 1)
        ax.plot(grid, profile, color=colors["accent"], lw=1.3, zorder=2 * i + 2)
    ax.set_yticks(np.arange(len(groups)), [name for name, _ in reversed(groups)])
    ax.set_xlabel(f"{_xc_name(fields['value'], options)}  ·  median order, peak overlap of one fifth")
    ax.margins(x=0, y=.02)
    return fig


@archetype("violin")
def draw_violin(data, fields, options, style):
    groups = _xc_groups(data, fields)
    split = options.get("split")
    if split and len(groups) != 2:
        raise ValueError("A split violin requires two groups")
    horizontal = options.get("orientation", "h") == "h"
    fig, ax = new_axes(style, grid="x" if horizontal else "y")
    fill = ax.fill_between if horizontal else ax.fill_betweenx
    set_groups = ax.set_yticks if horizontal else ax.set_xticks
    set_limits = ax.set_ylim if horizontal else ax.set_xlim
    set_label = ax.set_xlabel if horizontal else ax.set_ylabel
    inner = options.get("inner", "none")
    colors = style["colors"]
    labels = []

    def xy(value, position):
        return (value, position) if horizontal else (position, value)

    for i, (name, sample, grid, density) in enumerate(_xc_densities(groups)):
        pos = 0 if split else i
        side = -1 if split and i == 0 else 1
        half = split or options.get("side") == "half"
        extent = density * .4
        color = colors["categorical"][i] if split else colors["accent"]
        fill(grid, pos if half else pos - extent, pos + side * extent, alpha=.5, color=color)
        axis = pos + side * .05 if split else pos
        quartiles = np.quantile(sample, [.25, .5, .75])
        if inner == "box":
            ax.boxplot(sample, positions=[axis], orientation="horizontal" if horizontal else "vertical",
                       manage_ticks=False, widths=.13, patch_artist=True, showfliers=False,
                       boxprops={"facecolor": colors["surface"]}, medianprops={"color": color})
        elif inner in ("quartiles", "interval"):
            bounds = quartiles[::2]
            if inner == "interval":
                # The central half is the interquartile interval unless supplied by the analysis.
                level = float(data["interval_level"].dropna().iloc[0]) if "interval_level" in data else .5
                level = level / 100 if level > 1 else level
                if {"lower", "upper"}.issubset(data):
                    rows = data[data[fields["group"]].astype(str) == name] if "group" in fields else data
                    limits = rows[["lower", "upper"]].dropna().drop_duplicates()
                    if len(limits) != 1 or limits.iloc[0].lower > limits.iloc[0].upper:
                        raise ValueError("Each eye needs one central interval")
                    bounds = limits.iloc[0].to_numpy(float)
                else:
                    bounds = np.quantile(sample, [(1 - level) / 2, (1 + level) / 2])
            ax.plot(*xy(bounds, [axis, axis]), color=colors["text_primary"], lw=4, solid_capstyle="round")
        ax.scatter(*xy(quartiles[1], axis), s=64, c=colors["text_primary"], edgecolors=colors["surface"], zorder=4)
        if options.get("points"):
            jitter = np.random.default_rng(i).uniform(.15, .35, len(sample))
            ax.scatter(*xy(sample, pos + jitter * (side if split else -1)), s=12, alpha=.45, color=color)
        labels.append(f"{name}  (n = {len(sample)})" if name else f"n = {len(sample)}")
    set_groups([-.25, .25] if split else range(len(groups)), labels)
    set_limits(-.55, .55 if split else len(groups) - .45)
    text = _xc_name(fields["value"], options) + "  ·  dot marks median"
    if inner == "interval":
        text += f"\nCentral {level:.0%} interval" if "interval_level" in data else "\nInterquartile interval"
    if horizontal:
        set_label(text)
    else:
        set_label(text.replace("  ·  ", "\n"), rotation=0, loc="top", va="top")
    return fig


@archetype("ecdf")
def draw_ecdf(data, fields, options, style):
    validate_options(options, flags=("swap_axes", "mark_max_gap"), curve=("ecdf", "ccdf", "lorenz"),
                     sort=("asc", "desc"), x_scale=("linear", "log"), y_scale=("linear", "log"))
    for key in ("reference_lines", "x_reference_lines"):
        for item in options.get(key, []):
            value = item.get("value") if isinstance(item, dict) else item
            if isinstance(item, str) and item in data:
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int, np.number)) or not np.isfinite(value):
                raise ValueError(f"{key} requires a numeric position or a column name")
    groups = [(name.replace("_", " "), values) for name, values in _xc_groups(data, fields)]
    curve = options.get("curve", "ecdf")
    swap = options.get("swap_axes")
    gap = options.get("mark_max_gap")
    if gap and len(groups) != 2:
        raise ValueError("A maximum gap needs two groups")
    fig, ax = new_axes(style)
    ax.tick_params(axis="x", pad=8)
    ax.set_xscale(options.get("x_scale", "linear"))
    ax.set_yscale(options.get("y_scale", "linear"))
    # Plain ticks avoid mathtext's missing minus glyph in Korean fonts.
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "log":
            axis.set_major_formatter(lambda value, _: f"{value:g}")
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    colors = series_colors(style, groups, fields.get("group"))
    value_label = _xc_name(fields["value"], options)
    share_label = "Share above" if curve == "ccdf" else "Share at or below"

    def xy(x, y):
        return (y, x) if swap else (x, y)

    if curve == "lorenz":
        value_label, share_label = "Share of items", "Share of value"
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=style["colors"]["axis"], label="Equality")
    elif not gap and curve == "ecdf":
        for quantile, label in ((.5, "Median"), (.9, "Upper decile")):
            rule = ax.axvline if swap else ax.axhline
            rule(quantile, color=style["colors"]["axis"], ls="--" if quantile == .5 else ":", lw=1.5, label=label)
    for (name, sample), color in zip(groups, colors):
        n = len(sample)
        if curve == "lorenz":
            if sample.min() < 0 or not sample.sum():
                raise ValueError("A Lorenz curve needs nonnegative values and a positive total")
            if options.get("sort") == "desc":
                sample = sample[::-1]  # ABC cumulative value starts with the largest items
            ax.plot(*xy(np.arange(n + 1) / n, np.r_[0, np.cumsum(sample) / sample.sum()]),
                    color=color, label=name)
        elif curve == "ccdf" and swap and "capacity" in data:
            # Each hour owns its entire duration interval, including the peak.
            value_label, share_label = "Load", "Share of hours, from peak to base load"
            ax.step(np.arange(n + 1) / n, np.r_[sample[::-1], sample[0]], where="post", color=color)
            ax.scatter([0, 1], [sample[-1], sample[0]], color=color, zorder=3)
        else:
            if (ax.get_yscale() if swap else ax.get_xscale()) == "log" and sample.min() <= 0:
                raise ValueError("Log scale requires positive observations")
            x = np.r_[sample[0], sample]
            p = np.arange(n + 1) / n
            if curve == "ccdf":
                p = 1 - p
            if (ax.get_xscale() if swap else ax.get_yscale()) == "log":
                p[p == 0] = np.nan
            if curve == "ccdf" and ax.get_yscale() == "log" and not swap:
                # The last strictly positive tail probability extends up to the maximum loss.
                x, p = sample, np.arange(n, 0, -1) / n
                ax.step(x, p, where="pre", color=color, label=name)
            else:
                ax.step(*xy(x, p), where="pre" if swap else "post", color=color, label=name)
            if not gap and curve == "ecdf":
                q = np.quantile(sample, [.5, .9], method="inverted_cdf")
                ax.scatter(*xy(q, [.5, .9]), color=color, edgecolor=style["colors"]["surface"], zorder=4)
    if curve == "ccdf" and {"threshold", "probability"}.issubset(data):
        periods = "return_period" in data
        columns = ["threshold", "probability"] + (["return_period"] if periods else [])
        marks = data[columns].dropna().drop_duplicates()
        if periods and len(marks):
            # One central and one extreme return period, separated on a log scale.
            marks = marks.sort_values("return_period")
            midpoint = np.sqrt(marks.return_period.min() * marks.return_period.max())
            marks = marks.iloc[[(marks.return_period - midpoint).abs().argmin(), -1]].drop_duplicates()
        for threshold, probability, *period in marks.itertuples(index=False):
            guide = ax.axhline if swap else ax.axvline
            guide(threshold, color=style["colors"]["axis"], ls="--")
            label = (f"Return period {period[0]:,.1f}  ·  {probability:.1%}" if period else
                     f"Above {_xc_number(threshold, options)}  ·  {probability:.1%}")
            ax.scatter(*xy(threshold, probability), color=style["colors"]["text_primary"], zorder=4,
                       label=label, clip_on=False)
    if gap:
        x = np.unique(np.concatenate([sample for _, sample in groups]))
        p = np.array([np.searchsorted(v, x, side="right") / len(v) for _, v in groups])
        if curve == "ccdf":
            p = 1 - p
        i = np.argmax(np.abs(p[1] - p[0]))
        label = "Maximum gap"
        if {"ks", "gap_score"}.issubset(data):
            label = f"KS {data.ks.dropna().iat[0]:.3f} at score {data.gap_score.dropna().iat[0]:.3f}"
            value_label = "Score (higher indicates greater risk)"
        ax.plot(*xy([x[i], x[i]], p[:, i]), color=style["colors"]["text_primary"], lw=3, label=label)
    for axis in ([ax.xaxis, ax.yaxis] if curve == "lorenz" else [ax.xaxis if swap else ax.yaxis]):
        if axis.get_scale() == "linear":
            axis.set_view_interval(0, 1, ignore=True)
            axis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
    xlabel, ylabel = xy(value_label, share_label)
    ax.set_xlabel((options.get("x_label") or xlabel).replace("_", " "))
    ax.set_ylabel((options.get("y_label") or ylabel).replace("_", " "), rotation=0, loc="top", va="top")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncols=min(len(labels), 2))
    _xc_references(ax, data, options, style)
    return fig
