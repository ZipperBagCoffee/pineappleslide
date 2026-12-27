"""Flow: waterfall.

The generated script carries a copy of this source without the package around
it, next to the copies of the other drawing modules, all in one namespace. So
everything here uses only what `_base` provides, and every module-level name
starts with `_wf_` or `WF_` so that it cannot replace a name of another module.
"""

from ._base import (PX_PER_INCH, archetype, chart_number, currency_apart, format_number, matplotlib, new_axes, np, pd,
                    pick_scale, scale_decimals, short_ticks, unit_note)

# Mark sizes in slide pixels (dataviz skill, references/marks-and-anatomy.md).
WF_BAR_MAX_PX = 44            # a bar is at most this thick
WF_BAR_SLOT_SHARE = 0.64      # and never fills its slot
WF_MARKER_PX = 9              # visible dot diameter: at least 8 px
WF_RING_PX = 2                # surface-coloured ring around a dot
WF_LABEL_GAP_PX = 6           # between a mark and its direct label
WF_HAIRLINE_PX = 1            # connectors and the zero line
WF_BASE_VALUE_SHARE = 0.05    # steps that span less than this share of the total are drawn from a base level
WF_WORDS = {"no_zero": "Axis does not start at zero"}      # options["words"] replaces it
WF_CHAR_SHARE = 0.55          # average width of a character, in font sizes (Arial and Malgun Gothic digits and
                              # Latin letters; measured widths are checked after drawing by the layout tests)


def _wf_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _wf_labels(values, totals, decimals, unit, language):
    """The printed totals and signed steps, and whether their currency is left to one note beside the picture.

    Large totals and large steps are each shortened on their own scale. A step between two percentages is in points."""
    values, totals = np.asarray(values, dtype=float), np.asarray(totals, dtype=bool)
    labels = [""] * len(values)
    apart = any(currency_apart(unit, pick_scale(values[chosen], language)) for chosen in (totals, ~totals))
    said = "" if apart else unit
    for chosen in (totals, ~totals):
        scale = None if unit == "%" else pick_scale(values[chosen], language)
        places = scale_decimals(values[chosen], scale) if scale else decimals
        for index in np.flatnonzero(chosen):
            value, shown = values[index], "pp" if said == "%" and not totals[index] else said
            labels[index] = (chart_number(value, places, shown, scale=scale) if scale else _wf_number(value, places, shown))
            if not totals[index] and value > 0:
                labels[index] = "+" + labels[index]
    return labels, apart


def _wf_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _wf_wrap(text, width):
    """Break a text into lines of about `width` characters at its spaces."""
    lines, current = [], ""
    for word in str(text).split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = (current + " " + word).strip()
    return "\n".join(lines + [current])


def _wf_truthy(column):
    """Rows a flag column marks: true, a non-zero number, or the words true / yes / y / 1."""
    if pd.api.types.is_bool_dtype(column.dtype):
        return column.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(column.dtype):
        return (column.fillna(0) != 0).to_numpy(dtype=bool)
    return column.astype(str).str.strip().str.lower().isin(["true", "yes", "y", "1"]).to_numpy(dtype=bool)


@archetype("waterfall")
def draw_waterfall(data, fields, options, style):
    """A start value, signed steps and an end value: each step floats from where the last one ended.

    fields   category, value, annotation (optional: a note per row, written after its name),
             total (optional: marks the rows that are totals; without it the first and the last
             row are the totals)
    options  orientation   "v" (default: categories along the bottom) or "h" (categories down the side)
             start         "zero": totals are bars from zero. "base_value": the first row is a
                           base level the steps start from and the last row is the level they reach;
                           both are dots, and the value axis need not show zero. When it is not given,
                           steps that span under 5% of the largest total start from the base level
                           (beside bars from zero they would be hairlines), and the picture says so
             zero_baseline True; False is allowed only with start "base_value"
             log_scale     False; True is refused
             emphasis      steps drawn in their colour while the other steps turn gray
             value_labels  True (default): signed value at each step, plain value at each total, no value axis
             value_decimals, value_unit, value_axis_label
    A step is the row's value; where it floats is the running total, which is this chart's
    own arithmetic. Every total must equal the running total there (to the printed precision,
    allowing for rounded steps), otherwise the drawing stops and names the row.
    """
    if options.get("log_scale"):
        raise ValueError("a waterfall cannot have a logarithmic value axis")
    floating = options.get("start") == "base_value"
    if options.get("zero_baseline", True) is False and not floating:
        raise ValueError("waterfall totals are bars read from the zero line: zero_baseline cannot be off "
                         "unless start is 'base_value'")
    category_name, value_name = fields["category"], fields["value"]
    note_name, total_name = fields.get("annotation"), fields.get("total")
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    horizontal = options.get("orientation", "v") == "h"
    labeled = options.get("value_labels", True)
    palette = style["colors"]
    table = data.dropna(subset=[category_name, value_name])
    if len(table) < 2:
        raise ValueError("a waterfall needs a start row and at least one more row")
    values = table[value_name].astype(float).to_numpy()
    names = [str(item) for item in table[category_name]]
    if total_name:
        totals = _wf_truthy(table[total_name])
        if not totals[0]:
            raise ValueError("the first row of a waterfall is its start value: mark it in %r" % total_name)
    else:
        totals = np.zeros(len(values), dtype=bool)
        totals[[0, -1]] = True

    broken = False                                     # the engine, not the caller, chose an axis without zero
    if "start" not in options:
        path = [values[0]]
        for value, total in zip(values[1:], totals[1:]):
            path.append(value if total else path[-1] + value)
        broken = 0 < max(path) - min(path) < WF_BASE_VALUE_SHARE * max(abs(values[totals]))
        floating = broken

    # Where each mark starts and ends. Totals are checked against the running total.
    starts, ends, running, steps_so_far = np.zeros(len(values)), np.zeros(len(values)), values[0], 0
    for index, value in enumerate(values):
        if totals[index]:
            tolerance = 0.5 * 10.0 ** -(1 if decimals is None else decimals) * (steps_so_far + 1)       # each printed step may be off by half a unit
            if index and abs(value - running) > tolerance + 1e-9 * max(1.0, abs(running)):
                raise ValueError("row %r is a total of %s, but the rows before it add up to %s: a waterfall's "
                                 "totals must equal its start plus its steps"
                                 % (names[index], _wf_number(value, decimals), _wf_number(running, decimals)))
            starts[index], ends[index], running = (value if floating else 0.0), value, value
        else:
            starts[index], ends[index], running = running, running + value, running + value
            steps_so_far += 1

    emphasis = {str(item) for item in options.get("emphasis") or []}
    rise, fall = palette["diverging"]["positive"], palette["diverging"]["negative"]
    colors = [palette["text_primary"] if total else
              palette["context"] if emphasis and name not in emphasis else (rise if value >= 0 else fall)
              for name, value, total in zip(names, values, totals)]
    display = options.get("display_names", {})
    labels = [display.get(name, name.replace("_", " ")) if total else name for name, total in zip(names, totals)]
    if note_name:
        notes = [_wf_number(item, decimals) if isinstance(item, (int, float, np.number)) else str(item)
                 for item in table[note_name]]
        labels = ["%s = %s" % (name, note) if note and note != "nan" else name for name, note in zip(labels, notes)]

    count = len(values)
    fig, ax = new_axes(style, grid=None if labeled else ("x" if horizontal else "y"))
    place = np.arange(count, dtype=float)
    along_px = style["height_px"] if horizontal else style["width_px"]
    thick = min(WF_BAR_SLOT_SHARE, WF_BAR_MAX_PX * count / along_px)
    hair, gap = _wf_pt(WF_HAIRLINE_PX), _wf_pt(WF_LABEL_GAP_PX)
    bars = ~(totals & floating)                        # with start "base_value" the two levels are dots, not bars
    dots = {"edgecolors": palette["surface"], "linewidths": _wf_pt(WF_RING_PX), "s": _wf_pt(WF_MARKER_PX + WF_RING_PX) ** 2}
    if horizontal:
        ax.barh(place[bars], (ends - starts)[bars], left=starts[bars], height=thick,
                color=[color for color, bar in zip(colors, bars) if bar], zorder=2)
        ax.scatter(ends[~bars], place[~bars], color=palette["axis"], zorder=3, **dots)
        ax.vlines(ends[:-1], place[:-1], place[1:], color=palette["axis"],
                  linestyle=":", linewidth=_wf_pt(1.2), zorder=1.5)
        size = style["font_size_pt"] if count * style["font_size_pt"] * 1.3 * PX_PER_INCH / 72 <= style["height_px"] * 0.85 \
            else style["font_size_min_pt"]
        ax.set_yticks(place, labels, fontsize=size)
        ax.set_ylim(count - 0.5, -0.5)                 # first row of the sheet on top
        ax.spines["left"].set_visible(False)
        value_axis, value_spine = ax.xaxis, "bottom"
        if not floating:
            ax.axvline(0, color=palette["axis"], linewidth=hair, zorder=2.5)
    else:
        ax.bar(place[bars], (ends - starts)[bars], bottom=starts[bars], width=thick,
               color=[color for color, bar in zip(colors, bars) if bar], zorder=2)
        ax.scatter(place[~bars], ends[~bars], color=palette["axis"], zorder=3, **dots)
        ax.hlines(ends[:-1], place[:-1], place[1:], color=palette["axis"],
                  linestyle=":", linewidth=_wf_pt(1.2), zorder=1.5)
        size = style["font_size_pt"] if count <= 8 else style["font_size_min_pt"]
        slot_chars = max(4, int(style["width_px"] * 0.9 / count / (size * PX_PER_INCH / 72 * WF_CHAR_SHARE)) - 1)
        ax.set_xticks(place, [_wf_wrap(label, slot_chars) for label in labels], fontsize=size)
        ax.set_xlim(-0.5, count - 0.5)
        ax.spines["bottom"].set_visible(False)
        value_axis, value_spine = ax.yaxis, "left"
        if not floating:
            ax.axhline(0, color=palette["axis"], linewidth=hair, zorder=2.5)

    ticks = ax.get_yticklabels() if horizontal else ax.get_xticklabels()
    for tick, total in zip(ticks, totals):
        if total:
            tick.set_fontweight("bold")
    if labeled:
        value_axis.set_visible(False)
        ax.spines[value_spine].set_visible(False)
        # Room for a label beyond the outermost mark, so that it stays clear of the category names.
        text_px = style["font_size_pt"] * PX_PER_INCH / 72
        texts, apart = _wf_labels(values, totals, decimals, unit, style.get("language", "en"))
        if apart:
            ax.annotate(unit_note(unit, options), (0.0, 1.0), xycoords="axes fraction", xytext=(0, gap),
                        textcoords="offset points", ha="left", va="bottom", annotation_clip=False,
                        fontsize=style["font_size_min_pt"], color=palette["text_secondary"])
        longest = max(map(len, texts))
        share = ((longest * text_px * WF_CHAR_SHARE + 2 * WF_LABEL_GAP_PX) / (style["width_px"] * 0.6) if horizontal
                 else (text_px * 1.3 + 2 * WF_LABEL_GAP_PX) / (style["height_px"] * 0.7))
        # Room only where a label stands: beyond the tips, on the side the label is written.
        levels = np.concatenate([starts, ends] + ([] if floating else [[0.0]]))
        low, high = levels.min(), levels.max()
        room = share * ((high - low) or 1.0)
        upward = (values >= 0) | (totals & floating)
        tops, bottoms = np.maximum(starts, ends)[upward], np.minimum(starts, ends)[~upward]
        edge = 0.03 * ((high - low) or 1.0) if floating else 0.0           # a dot at the lowest level stays whole
        (ax.set_xlim if horizontal else ax.set_ylim)(
            min([low - edge, *(bottoms - room)]), max([high, *(tops + room)]))
        for index, (value, text) in enumerate(zip(values, texts)):
            tip = ends[index] if totals[index] else max(starts[index], ends[index]) if value >= 0 \
                else min(starts[index], ends[index])
            up = value >= 0
            label_style = {"fontsize": style["font_size_pt"], "fontweight": "bold" if totals[index] else "normal"}
            if totals[index] and floating:             # beside a dot: clear of the connector that leaves it
                away = _wf_pt(WF_MARKER_PX / 2 + WF_LABEL_GAP_PX)
                if horizontal:
                    ax.annotate(text, (tip, index), xytext=(away, 0), textcoords="offset points", va="center",
                                ha="left", **label_style)
                else:
                    ax.annotate(text, (index, tip), xytext=(0, away), textcoords="offset points", ha="center",
                                va="bottom", **label_style)
            elif horizontal:
                ax.annotate(text, (tip, index), xytext=(gap if up else -gap, 0), textcoords="offset points",
                            va="center", ha="left" if up else "right", **label_style)
            else:
                ax.annotate(text, (index, tip), xytext=(0, gap if up else -gap), textcoords="offset points",
                            ha="center", va="bottom" if up else "top", **label_style)
    else:
        value_axis.set_major_formatter(short_ticks(lambda value: _wf_number(value, decimals, unit), unit, style))
        title = options.get("value_axis_label", "")
        if title and horizontal:
            ax.set_xlabel(title, fontsize=style["font_size_min_pt"])
        elif title:
            ax.annotate(title, (0.0, 1.0), xycoords="axes fraction", xytext=(0, gap), textcoords="offset points",
                        ha="left", va="bottom", annotation_clip=False, fontsize=style["font_size_min_pt"],
                        color=palette["text_secondary"])
    if broken:
        ax.annotate(options.get("words", {}).get("no_zero", WF_WORDS["no_zero"]), (1.0, 1.0), xycoords="axes fraction",
                    xytext=(0, gap), textcoords="offset points", ha="right", va="bottom", annotation_clip=False,
                    fontsize=style["font_size_min_pt"], color=palette["text_secondary"])
    return fig
