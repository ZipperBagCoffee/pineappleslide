"""Continuous-time control diagrams from the workbook's response tables."""

import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

from ._base import archetype, new_axes, series_colors


def _ec_axes(style, x, y, *, equal=False):
    fig, ax = new_axes(style, grid="both")
    ax.set_xlabel(x.replace("_", " "))
    ax.set_ylabel(y.replace("_", " "), rotation=0, ha="right", va="center")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.margins(.10)
    if equal:
        ax.set_aspect("equal", adjustable="box")
    return fig, ax


def _ec_order(data, fields, key):
    column = fields.get(key, key)
    return data.sort_values(column, kind="stable") if column in data else data


def _ec_column(data, fields, role):
    """With no explicit binding use the analysis table's canonical column."""
    column = fields.get(role, role)
    if column not in data:
        raise ValueError(f"Missing {role} coordinates in the response table")
    return column


def _ec_curve(ax, x, y, color, *, arrow=True, **kwargs):
    ax.plot(x, y, color=color, **kwargs)
    if not arrow or len(x) < 2:
        return
    # Use arc length to keep the arrow away from dense tails.
    x, y = np.asarray(x), np.asarray(y)
    arc = np.cumsum(np.hypot(np.diff(x), np.diff(y)))
    i = np.searchsorted(arc, arc[-1] * .35)
    j = np.searchsorted(arc, arc[-1] * .41) + 1
    ax.annotate("", xy=(x[j], y[j]), xytext=(x[i], y[i]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2, shrinkA=0, shrinkB=0))


@archetype("nyquist_plot")
def draw_nyquist_plot(data, fields, options, style):
    data = _ec_order(data, fields, "frequency")
    x, y = (data[_ec_column(data, fields, role)] for role in ("real", "imaginary"))
    colors = style["colors"]
    fig, ax = _ec_axes(style, "Real", "Imaginary", equal=True)
    ax.add_patch(Circle((0, 0), 1, fill=False, color=colors["axis"], ls=":", lw=1.3))
    _ec_curve(ax, x, y, colors["accent"], label="Increasing frequency")
    if len(data) and (fields.get("frequency", "frequency") not in data
                      or data[fields.get("frequency", "frequency")].min() >= 0):
        _ec_curve(ax, x.iloc[::-1], -y.iloc[::-1], colors["context"], ls="--", label="Mirror")
    ax.scatter([-1], [0], marker="x", s=110, color=colors["status"]["critical"], label="Critical point")
    fig.legend(loc="outside upper center", ncols=3)
    return fig


def _ec_nichols_grid(ax, style):
    """Constant modulus and angle grid lines in Nichols coordinates.

    This reference graticule is independent of the supplied system trace.
    Map unit-feedback chart paper by L = T / (1 - T).
    """
    phase = np.linspace(-np.pi, np.pi, 401)
    radius = np.geomspace(.001, 100, 301)
    for guide in [*(r * np.exp(1j*phase) for r in (.001, .01, .1, .25, .5, .7, .9, 1.1, 1.4, 2, 4)),
                  *(radius * np.exp(1j*t) for t in np.linspace(-np.pi, np.pi, 25) if t != 0)]:
        points = guide / (1-guide)
        x = np.angle(points, deg=True) % 360 - 360
        x[1:][abs(np.diff(x)) > 180] = np.nan
        ax.plot(x, 20*np.log10(abs(points)), color=style["colors"]["axis"], lw=.8,
                alpha=.52, zorder=0, scalex=False, scaley=False)


@archetype("nichols_plot")
def draw_nichols_plot(data, fields, options, style):
    grid = options.get("grid", False)
    if not isinstance(grid, bool):
        raise ValueError("grid must be a boolean")
    data = _ec_order(data, fields, "frequency")
    x, y = (data[_ec_column(data, fields, role)] for role in ("phase", "gain"))
    fig, ax = _ec_axes(style, "Phase (deg)", "Gain (dB)")
    _ec_curve(ax, x, y, style["colors"]["accent"], lw=2.5)
    ax.scatter([-180], [0], marker="x", color=style["colors"]["status"]["critical"], s=90)
    if grid:
        ax.set_xlim(ax.get_xlim())
        ax.set_ylim(ax.get_ylim())
        _ec_nichols_grid(ax, style)
    return fig


def _ec_markers(ax, data, fields, style, x, y):
    kind = data.get(fields.get("kind", "kind"), pd.Series("pole", index=data.index))
    for key, marker, label, color in zip(("pole", "zero", "chosen"), ("x", "o", "D"),
                                          ("Pole", "Zero", "Chosen gain"), series_colors(style, 3)):
        subset = data[kind == key]
        if len(subset):
            if key == "chosen" and fields.get("gain", "gain") in subset:
                label += f" {subset[fields.get('gain', 'gain')].iat[0]:g}"
            ax.plot(subset[x], subset[y], marker, ms=9, color=color, mew=2, label=label,
                    mfc=style["colors"]["surface"] if key == "zero" else color, zorder=4)
    ax.axvline(0, lw=1.2, color=style["colors"]["axis"])
    ax.axhline(0, lw=1.2, color=style["colors"]["axis"])
    if ax.get_legend_handles_labels()[0]:
        ax.figure.legend(loc="outside upper center", ncols=3)


@archetype("root_locus_plot")
def draw_root_locus_plot(data, fields, options, style):
    x, y = (_ec_column(data, fields, role) for role in ("real", "imaginary"))
    gain = fields.get("gain", "gain")
    label = "Real"
    if gain in data:
        label += f"     Gain range {data[gain].min():g} to {data[gain].max():g}"
    fig, ax = _ec_axes(style, label, "Imaginary", equal=True)
    paths = data[data.kind != "zero"] if "kind" in data else data
    groups = paths.groupby("branch") if "branch" in paths else [(None, paths)]
    for _, branch in groups:
        path = _ec_order(branch, fields, "gain")
        ax.plot(path[x], path[y], color=style["colors"]["accent"])
    if "kind" not in data:
        data = paths.assign(kind="path")
        if gain in data:
            data.loc[data[gain] == data[gain].min(), "kind"] = "pole"
    _ec_markers(ax, data, fields, style, x, y)
    # Damping rays and natural-frequency arcs on the stable half-plane.
    ax.set_xlim(ax.get_xlim())
    ax.set_ylim(ax.get_ylim())
    radius = np.hypot(*[max(map(abs, bounds)) for bounds in (ax.get_xlim(), ax.get_ylim())])
    angle = np.linspace(np.pi/2, 3*np.pi/2, 151)
    guide = dict(color=style["colors"]["axis"], alpha=.55, lw=.8, zorder=0, ls=":")
    for r in MaxNLocator(6).tick_values(0, radius)[1:]:
        ax.plot(r*np.cos(angle), r*np.sin(angle), **guide)
    for a in angle[::15]:
        ax.plot([0, radius*np.cos(a)], [0, radius*np.sin(a)], **guide)
    return fig


@archetype("pole_zero_map")
def draw_pole_zero_map(data, fields, options, style):
    x, y = (_ec_column(data, fields, role) for role in ("real", "imaginary"))
    fig, ax = _ec_axes(style, "Real (continuous time)", "Imaginary")
    # Purely real poles and zeros still need a full imaginary-axis scale.
    ax.set_aspect("equal", adjustable="datalim")
    _ec_markers(ax, data, fields, style, x, y)
    return fig


@archetype("time_response")
def draw_time_response(data, fields, options, style):
    kind = options.get("kind", "step")
    if not isinstance(kind, str) or kind not in ("step", "impulse"):
        raise ValueError("Expected a step or impulse response")
    metrics = options.get("annotate_metrics", [])
    if (not isinstance(metrics, (list, tuple))
            or any(not isinstance(k, str) or k not in ("rise_time", "settling_time", "overshoot") for k in metrics)
            or len(set(metrics)) != len(metrics) or (kind != "step" and metrics)):
        raise ValueError("Expected a list of distinct step response metrics")
    data = _ec_order(data, fields, "time")
    t = data.get(fields.get("time", "time"), np.arange(len(data)))
    y = data[_ec_column(data, fields, "response")]
    required = dict(rise_time={"rise_start", "rise_end", "low_pct", "high_pct"},
                    settling_time={"band_pct"}, overshoot={"peak_time"})
    if any(not ({k} | required[k]) <= set(data.columns) for k in metrics):
        raise ValueError("Missing step response measurements")
    label = "Time (s)" if fields.get("time", "time") in data else "Sample"
    fig, ax = _ec_axes(style, label, kind.capitalize() + "\nresponse")
    colors = style["colors"]
    ax.plot(t, y, color=colors["accent"], lw=2.5)
    if kind == "step" and "target" in data:
        ax.axhline(data.target.iat[0], color=colors["axis"], ls="--", lw=1.5, label="Target")
    row = data.iloc[0]
    for metric, color in zip(metrics, series_colors(style, len(metrics))):
        if metric == "rise_time":
            label = f"Rise {row.low_pct:g} to {row.high_pct:g}% · {row.rise_time:.2f} s"
            ax.axvspan(row.rise_start, row.rise_end, color=color, alpha=.18, label=label)
        elif metric == "settling_time":
            label = f"Settle ±{row.band_pct:g}% · {row.settling_time:.2f} s"
            ax.axvline(row.settling_time, color=color, ls="--", label=label)
        else:
            ax.scatter(row.peak_time, y.iloc[np.argmin(abs(t-row.peak_time))], color=color, s=75,
                       zorder=4, label=f"Overshoot {row.overshoot:.1f}%")
    if ax.get_legend_handles_labels()[0]:
        fig.legend(loc="outside upper center", ncols=2)
    return fig


@archetype("phase_portrait")
def draw_phase_portrait(data, fields, options, style):
    x, y = fields["state_x"], fields["state_y"]
    fig, ax = _ec_axes(style, x, y)
    parts = data.get("part", pd.Series("trajectory", index=data.index))
    field = data[parts == "field"]
    if len(field):
        ax.quiver(field[x], field[y], field.u, field.v, angles="xy", color=style["colors"]["axis"],
                  alpha=.7, pivot="middle")
    paths = data[parts == "trajectory"]
    branches = paths.groupby("branch") if "branch" in paths else [(None, paths)]
    for (_, path), color in zip(branches, series_colors(style, len(branches))):
        _ec_curve(ax, path[x], path[y], color)
    center = data[parts == "equilibrium"]
    if len(center):
        ax.scatter(center[x], center[y], s=85, color=style["colors"]["text_primary"],
                   edgecolor=style["colors"]["surface"], zorder=4)
    return fig
