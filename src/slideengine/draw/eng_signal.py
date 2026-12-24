"""Workbook-driven signal, field and frequency-response exhibits."""

from numbers import Real

import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator, NullFormatter

from ._base import archetype, new_axes, new_figure, series_colors, style_axes


def _es_name(value):
    return str(value).replace("_", " ")


def _es_choice(options, key, choices):
    value = options.get(key, choices[0])
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{key} must be one of {choices}")
    return value


def _es_flag(options, key):
    value = options.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be boolean")
    return value


def _es_list(options, key):
    value = options.get(key, [])
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{key} must be a list or tuple")
    return list(value)


def _es_value(data, column, default=None):
    """A sheet annotation, stored once or repeated along the series."""
    if column in data:
        values = data[column].dropna()
        if len(values):
            return values.iat[0]
    return default


def _es_ylabel(ax, label):
    # Reserve a row above the marks via constrained layout. A horizontal
    # yaxis.label only reserves space on the left in Matplotlib.
    ax.text(0, 1.025, _es_name(label), transform=ax.transAxes, ha="left", va="bottom",
            color=ax.yaxis.label.get_color())


def _es_references(data, options):
    for entry in _es_list(options, "x_reference_lines"):
        if isinstance(entry, str) and entry in data:
            values, label = data[entry].dropna().unique(), _es_name(entry).capitalize()
        elif isinstance(entry, dict) and isinstance(entry.get("label", ""), str):
            values, label = [entry.get("value")], _es_name(entry.get("label", ""))
        else:
            values, label = [entry], ""
        for i, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError("x_reference_lines requires numeric positions or sheet columns")
            yield value, label if not i else ""


@archetype("spectrum_plot")
def draw_spectrum_plot(data, fields, options, style):
    kind = _es_choice(options, "kind", ("psd", "envelope", "coherence"))
    limits = _es_list(options, "y_range")
    if limits and (len(limits) != 2 or any(isinstance(t, bool) or not isinstance(t, Real)
                                           or not np.isfinite(t) for t in limits) or limits[0] >= limits[1]):
        raise ValueError("y_range requires increasing numeric limits")
    refs = list(_es_references(data, options))
    if kind == "psd" and "peak_frequency" in data:
        refs.extend((x, "Peak" if i == 0 else "") for i, x in enumerate(data.peak_frequency.dropna().unique()))
    x, first = fields["time"], fields["signal"]
    signals = list(first) if isinstance(first, (tuple, list)) else [first]
    if "signal2" in fields:
        signals.append(fields["signal2"])
    if not 1 <= len(signals) <= 2:
        raise ValueError("spectrum_plot requires one or two signal columns")
    frame = data.sort_values(x)
    labels = {"psd": "Power density per Hz", "envelope": "Envelope spectrum", "coherence": "Squared coherence"}
    notes = [labels[kind]]
    if kind == "psd":
        notes.append(_es_name(_es_value(data, "window", "Hann")) + " window")
        if "resolution" in data:
            notes.append(f'{_es_value(data, "resolution"):g} Hz resolution')
    elif kind == "coherence" and "averages" in data:
        notes.append(f'{_es_value(data, "averages"):g} averages')
    elif kind == "envelope" and {"band_low", "band_high"} <= set(data):
        notes.append(f'{_es_name(_es_value(data, "filter", "Butterworth"))} band '
                     f'{_es_value(data, "band_low"):g}–{_es_value(data, "band_high"):g} Hz')
    fig, ax = new_axes(style)
    names = options.get("display_names", {})
    for signal, color in zip(signals, series_colors(style, len(signals))):
        label = _es_name(names.get(signal, signal)) if len(signals) > 1 else ""
        ax.plot(frame[x], frame[signal], label=label, color=color)
    for value, label in refs:
        ax.axvline(value, ls="--", lw=1.5, color=style["colors"]["categorical"][1], label=label)
    if ax.get_legend_handles_labels()[0]:
        fig.legend(loc="outside right center")
    ax.set_xlabel(_es_name(options.get("x_label", "Frequency (Hz)")))
    _es_ylabel(ax, options.get("y_label", "   |   ".join(notes)))
    ax.margins(x=.01)
    if limits:
        ax.set_ylim(limits)
    return fig


@archetype("spectrogram")
def draw_spectrogram(data, fields, options, style):
    kind = _es_choice(options, "kind", ("stft", "scalogram"))
    scale = _es_choice(options, "y_scale", ("linear", "log"))
    cone = _es_flag(options, "cone_of_influence")
    time, power = fields["time"], fields["signal"]
    frequency = fields.get("frequency", "frequency")
    grid = data.pivot(index=frequency, columns=time, values=power)
    if scale == "log" and grid.index.min() <= 0:
        raise ValueError("y_scale log requires positive frequencies")
    if cone and "coi" not in data and not {"coi_left", "coi_right"} <= set(data):
        raise ValueError("cone_of_influence requires cone boundaries on the sheet")
    notes = ["Frequency (Hz)"]
    if kind == "stft":
        notes.append(_es_name(_es_value(data, "window", "Hann")) + " window")
        if {"window_length", "overlap"} <= set(data):
            notes.append(f'{_es_value(data, "window_length"):g} samples, '
                         f'{_es_value(data, "overlap"):g} overlap')
    else:
        notes.append(_es_name(_es_value(data, "wavelet", "Morlet")) + " wavelet")
    fig, ax = new_axes(style, grid=None)
    ax.set_yscale(scale)
    if scale == "log":
        ax.yaxis.set_minor_formatter(NullFormatter())
        ticks = grid.index[np.unique(np.linspace(0, len(grid)-1, 5).round().astype(int))]
        ax.set_yticks(ticks, [f"{t:.3g}" for t in ticks])
    image = ax.pcolormesh(grid.columns, grid.index, grid, cmap="viridis", shading="nearest")
    if cone:
        shade = dict(color=style["colors"]["surface"], alpha=.6)
        if "coi" in data:
            edge = data.groupby(time)["coi"].first().clip(*ax.get_ylim())
            ax.fill_between(edge.index, ax.get_ylim()[0], edge, **shade)
        else:
            for bound, limit in zip(("coi_left", "coi_right"), ax.get_xlim()):
                edge = data.groupby(frequency)[bound].first().clip(*ax.get_xlim())
                ax.fill_betweenx(edge.index, limit, edge, **shade)
        notes.append("Shading marks edge effects")
    fig.colorbar(image, ax=ax, pad=.025, ticks=MaxNLocator(6)).ax.set_xlabel("dB", labelpad=12)
    ax.set_xlabel(_es_name(options.get("x_label", "Time (s)")))
    _es_ylabel(ax, options.get("y_label", "   |   ".join(notes)))
    return fig


@archetype("eye_diagram")
def draw_eye_diagram(data, fields, options, style):
    time, voltage = fields["time"], fields["waveform"]
    # A trace starts over at the beginning of each folded interval.
    group = fields.get("trace", "trace")
    if group not in data:
        group = data[time].diff().lt(0).cumsum()
    fig, ax = new_axes(style, grid="both")
    for _, trace in data.groupby(group, sort=False):
        ax.plot(trace[time], trace[voltage], color=style["colors"]["accent"], alpha=.36, lw=1.1)
    center = _es_value(data, "eye_time", (data[time].max() + data[time].min()) / 2)
    level = _es_value(data, "eye_center", 0)
    notes = ["Amplitude"]
    for key, dx, dy in (("eye_height", 0, 1), ("eye_width", 1, 0)):
        value = _es_value(data, key)
        if value is not None:
            label = np.format_float_positional(float(value), precision=4, fractional=False, trim="-")
            notes.append(f"{_es_name(key).capitalize()} {label}" + (" s" if dx else ""))
            start = center - dx * value / 2, level - dy * value / 2
            end = center + dx * value / 2, level + dy * value / 2
            ax.annotate("", xy=end, xytext=start, arrowprops=dict(
                arrowstyle="<->", color=style["colors"]["categorical"][1], lw=2, shrinkA=0, shrinkB=0))
    ax.margins(x=0)
    ax.set_xlabel(_es_name(options.get("x_label", "Time (s)")))
    _es_ylabel(ax, options.get("y_label", "   |   ".join(notes)))
    return fig


@archetype("polar_plot")
def draw_polar_plot(data, fields, options, style):
    mark = _es_choice(options, "mark", ("line", "bar"))
    stack = _es_choice(options, "stack", ("none", "stacked"))
    zero = _es_choice(options, "zero_direction", ("east", "north"))
    angle, value = fields["angle"], fields["value"]
    frame = data.sort_values(angle, kind="stable")
    fig = new_figure(style)
    ax = fig.add_subplot(projection="polar")
    if zero == "north":
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.arange(0, 360, 45), ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
    if mark == "line":
        t, r = np.deg2rad(frame[angle].to_numpy()), frame[value].to_numpy()
        ax.plot(np.r_[t, t[0]], np.r_[r, r[0]], color=style["colors"]["accent"], lw=2.4)
        ax.fill(t, r, color=style["colors"]["accent"], alpha=.12)
        if r.min() >= 0:
            ax.set_rmin(0)
        for key, label, line in (("main_lobe", "Main lobe", "-"),
                                 ("beam_left", "Beam edges", "--"), ("beam_right", "", "--")):
            direction = _es_value(data, key)
            if direction is not None:
                ax.axvline(np.deg2rad(direction), color=style["colors"]["categorical"][1], ls=line, label=label)
        caption = "Linear power"
    else:
        # Each sheet row is already a sector total or one band within a sector.
        band = fields.get("band", "band")
        if stack == "stacked":
            group = frame[band] if band in frame else frame.groupby(angle).cumcount()
            bars = frame.pivot_table(index=angle, columns=group, values=value, aggfunc="sum",
                                     sort=False, fill_value=0)
        else:
            bars = frame.groupby(angle)[value].sum().to_frame()
        theta = np.deg2rad(bars.index.to_numpy())
        width = .84 * np.diff(np.r_[theta, theta[0]+2*np.pi]).min()
        base = np.zeros(len(bars))
        for key, color in zip(bars, series_colors(style, bars.shape[1])):
            label = _es_name(key) if stack == "stacked" and band in frame else ""
            ax.bar(theta, bars[key], width=width, bottom=base.copy(), color=color, label=label)
            base += bars[key].to_numpy()
        caption = "Share (%)"
    ax.set_xlabel(_es_name(options.get("x_label", caption)), labelpad=20)
    if ax.get_legend_handles_labels()[0]:
        fig.legend(loc="outside right center")
    return fig


@archetype("smith_chart")
def draw_smith_chart(data, fields, options, style):
    frequency = fields["frequency"]
    frame = data.sort_values(frequency)
    x, y = frame[fields["reflection_real"]], frame[fields["reflection_imag"]]
    fig, ax = new_axes(style, grid=None)
    colors = style["colors"]
    # Geometry in the reflection plane: resistance circles are tangent at
    # the open circuit, reactance arcs are clipped to the unit disk.
    rim = Circle((0, 0), 1, fill=False, ec=colors["axis"], lw=1.3)
    ax.add_patch(rim)
    ax.plot([-1, 1], [0, 0], color=colors["grid"], lw=1)
    for level in (.2, .5, 1, 2, 5):
        radius = 1 / (1 + level)
        ax.add_patch(Circle((1-radius, 0), radius, fill=False, ec=colors["grid"]))
        for side in (-1, 1):
            arc = Circle((1, side/level), 1/level, fill=False, ec=colors["grid"])
            ax.add_patch(arc)
            arc.set_clip_path(rim)
    ax.plot(x, y, color=colors["accent"], lw=2.5)
    for i, marker, label in ((0, "o", "Start"), (-1, "s", "End")):
        ax.scatter(x.iat[i], y.iat[i], marker=marker, color=colors["categorical"][i+1],
                   s=65, zorder=3, label=f"{label}  {frame[frequency].iat[i]:,.2f} Hz")
    limit = max(1, x.abs().max(), y.abs().max()) * 1.035
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set(xticks=[], yticks=[])
    caption = "Normalized impedance"
    zref = _es_value(frame, "reference_impedance")
    if zref is not None:
        caption += f"   |   Reference {zref:g} Ω"
    ax.set_xlabel(caption)
    fig.legend(loc="outside right center")
    return fig


@archetype("vector_field")
def draw_vector_field(data, fields, options, style):
    kind = _es_choice(options, "kind", ("quiver", "streamline"))
    by_speed = _es_choice(options, "color_by", ("none", "speed")) == "speed"
    x, y, u, v = (fields[k] for k in ("x", "y", "u", "v"))
    scalar = fields.get("scalar")
    # The stored speed belongs to the original vector columns only.
    speed = fields.get("speed", "speed" if (u, v) == ("u", "v") else None)
    frame = data.sort_values([y, x])
    xs, ys = frame[x].unique(), frame[y].unique()
    if kind == "streamline" and (min(len(xs), len(ys)) < 2 or len(xs)*len(ys) != len(frame)
                                 or frame.duplicated([x, y]).any()):
        raise ValueError("streamline requires a complete rectangular velocity grid")
    fig, ax = new_axes(style, grid=None)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(6, prune="both"))
    ax.yaxis.set_major_locator(MaxNLocator(5, prune="both"))
    color = style["colors"]["accent"]
    speeds = frame[speed] if speed in frame else np.hypot(frame[u], frame[v])
    legend, label = None, "Speed"
    if scalar and not by_speed:
        legend = ax.scatter(frame[x], frame[y], c=frame[scalar], cmap="Blues", s=80, alpha=.6)
        label = _es_name(scalar)
    if kind == "quiver":
        args = [frame[x], frame[y], frame[u], frame[v]]
        if by_speed:
            args.append(speeds)
        arrows = ax.quiver(*args, angles="xy", color=color)
        if by_speed:
            legend = arrows
        if speed in frame and speeds.max() > 0:
            # QuiverKey's internal text is invisible to the number audit.
            # Position the label as a regular Text artist beside the key.
            ax.quiverkey(arrows, .73, 1.045, speeds.max(), "", labelpos="E")
            ax.text(.75, 1.045, f"{speeds.max():.2f}", transform=ax.transAxes, ha="left", va="center")
        ax.margins(.14)
    else:
        shape = (len(ys), len(xs))
        flow = ax.streamplot(xs, ys, frame[u].to_numpy().reshape(shape), frame[v].to_numpy().reshape(shape),
                             color=speeds.to_numpy().reshape(shape) if by_speed else color,
                             linewidth=1.4, arrowsize=1.2)
        if by_speed:
            legend = flow.lines
    if legend is not None:
        bar = fig.colorbar(legend, ax=ax, pad=.04, ticks=MaxNLocator(5))
        bar.ax.set_xlabel(label, labelpad=12, loc="right")
    labels = options.get("display_names", {})
    caption = labels.get(x, x)
    if "spacing" in frame:
        caption += f'   |   Grid spacing {_es_value(frame, "spacing"):g}'
    ax.set_xlabel(_es_name(options.get("x_label", caption)))
    _es_ylabel(ax, options.get("y_label", labels.get(y, y)))
    return fig


@archetype("waterfall_3d")
def draw_waterfall_3d(data, fields, options, style):
    x, y, z = (fields[k] for k in ("frequency", "condition", "amplitude"))
    fig = new_figure(style)
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=.18, bottom=.22, right=.82, top=.97)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=30, azim=-55)
    ax.set_box_aspect((1.45, 1, .75))
    numeric = pd.api.types.is_numeric_dtype(data[y])
    groups = data.groupby(y, sort=numeric, observed=True)
    palette = style["colors"]["sequential"]
    for i, (level, rows) in enumerate(groups):
        rows = rows.sort_values(x)
        shade = round(i * (len(palette)-2) / max(1, len(groups)-1))
        ax.plot(rows[x], rows[z], zs=level if numeric else i, zdir="y", color=palette[-1-shade], lw=2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_rotate_label(False)
        axis.set_major_locator(MaxNLocator(3, prune="both"))
    if not numeric:
        levels = list(groups.groups)
        ticks = np.unique(np.linspace(0, len(levels)-1, 3).round().astype(int))
        ax.set_yticks(ticks, [_es_name(levels[t]) for t in ticks], rotation=0)
    names = {"frequency": "Frequency (Hz)", "amplitude": "Linear amplitude",
             **options.get("display_names", {})}
    ax.set_xlabel(_es_name(names.get(x, x)), rotation=0, labelpad=26)
    ax.set_ylabel(_es_name(names.get(y, y)), rotation=0, labelpad=38)
    ax.set_zlabel(_es_name(names.get(z, z)), rotation=0, labelpad=30)
    return fig


@archetype("bode_plot")
def draw_bode_plot(data, fields, options, style):
    panels = _es_list(options, "panels")
    if panels and (not all(isinstance(p, str) for p in panels) or
                   panels not in (["magnitude_db", "phase_deg"], ["magnitude_db", "phase"])):
        raise ValueError("panels must be magnitude_db followed by phase_deg or phase")
    margins = _es_flag(options, "show_margins")
    x = fields.get("frequency", "frequency")
    magnitude = fields.get("magnitude", "magnitude_db" if "magnitude_db" in data else "magnitude")
    phase = fields.get("phase", "phase_deg" if "phase_deg" in data else "phase")
    if not {x, magnitude, phase} <= set(data):
        raise ValueError("Bode sheet requires frequency, magnitude and phase results")
    frame = data.sort_values(x)
    if (frame[x] <= 0).any():
        raise ValueError("Bode frequency must be positive")
    fig = new_figure(style)
    top, bottom = fig.subplots(2, 1, sharex=True)
    for ax, key, name in ((top, magnitude, "Magnitude (dB)"), (bottom, phase, "Phase (deg)")):
        style_axes(ax, style, grid="both")
        ax.semilogx(frame[x], frame[key], color=style["colors"]["accent"])
        ax.xaxis.set_major_formatter("{x:g}")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(MaxNLocator(4, prune="upper"))
        ax.margins(x=.01)
        _es_ylabel(ax, name)
    marker = style["colors"]["categorical"][1]
    if margins:
        gain_cross = _es_value(frame, "gain_crossover", _es_value(frame, "gain_cross"))
        phase_cross = _es_value(frame, "phase_crossover", _es_value(frame, "phase_cross"))
        gain = _es_value(frame, "gain_margin", _es_value(frame, "gain_margin_db"))
        angle = _es_value(frame, "phase_margin", _es_value(frame, "phase_margin_deg"))
        # Gain margin spans the vertical gap at phase crossover and vice versa.
        for ax, crossover, baseline, span, name, unit in (
                (top, phase_cross, 0, gain, "Gain margin", "dB"),
                (bottom, gain_cross, -180, angle, "Phase margin", "deg")):
            ax.axhline(baseline, color=style["colors"]["axis"], lw=1, ls="--")
            if crossover is not None and span is not None and np.isfinite(span):
                end = baseline - span if ax is top else baseline + span
                ax.plot([crossover]*2, [baseline, end], "o-", color=marker, ms=5,
                        label=f"{name} {span:.2f} {unit}")
                ax.legend(loc="best")
    elif "cutoff" in frame:
        for ax in (top, bottom):
            ax.axvline(_es_value(frame, "cutoff"), color=marker, ls="--", label="Cutoff")
        top.legend(loc="best")
    bottom.set_xlabel(_es_name(options.get("x_label", "Angular frequency (rad/s)")))
    return fig
