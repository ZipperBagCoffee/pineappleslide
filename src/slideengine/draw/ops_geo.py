"""Operations and site maps from single-sheet exhibit data."""

import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.patches import PathPatch
from matplotlib.path import Path as OG_Path

from ._base import archetype, date_locator, date_ticks, new_axes, place_annotations, validate_options


def _og_name(value):
    return str(value).replace("_", " ")


def _og_value(data, name):
    if name in data:
        values = data[name].dropna()
        if len(values):
            return values.iat[0]
    return None


@archetype("inventory_sawtooth")
def draw_inventory_sawtooth(data, fields, options, style):
    validate_options(options)
    time, level = fields["time"], fields["inventory_level"]
    series = data.dropna(subset=[time, level]).sort_values(time, kind="stable")
    if series.empty:
        raise ValueError("Inventory needs observed levels and times")
    dated = not pd.api.types.is_numeric_dtype(series[time])
    x = pd.to_datetime(series[time]) if dated else series[time]
    y = series[level].to_numpy(float)
    fig, ax = new_axes(style)
    colors = style["colors"]
    ax.plot(x, y, color=colors["accent"], zorder=3)
    if dated:
        date_ticks(ax.xaxis, date_locator(ax.xaxis, style))
    for key, label, line in (("reorder_point", "Reorder point", "--"), ("safety_stock", "Safety stock", ":")):
        value = _og_value(data, key)
        if value is not None:
            ax.axhline(value, ls=line, color=colors["text_secondary"], label=f"{label}  {value:,.2f}")
    quantity, lead = _og_value(data, "order_quantity"), _og_value(data, "lead_time")
    if lead is not None and lead > 0:
        duration = pd.Timedelta(days=lead) if dated else lead
        for i, j in enumerate(np.flatnonzero(np.diff(y) > 0) + 1):
            end = x.iloc[j]
            ax.axvspan(max(x.iloc[0], end - duration), end, color=colors["accent"], alpha=.12,
                       label=None if i else f"Lead time  {lead:g} days")
    for i, j in enumerate(np.flatnonzero(y[:-1] <= 0)):
        ax.axvspan(x.iloc[j], x.iloc[j+1], color=colors["diverging"]["negative"], alpha=.35,
                   label=None if i else "Stockout")
    caption = _og_name(options.get("x_label") or ("Date" if dated else "Elapsed days"))
    if quantity is not None:
        caption += f"    ·    Order quantity  {quantity:,.2f}"
    ax.set_xlabel(caption)
    ax.set_ylabel(_og_name(options.get("y_label") or "Units"), rotation=0, loc="top", va="top")
    ax.tick_params(axis="x", pad=8)
    if ax.get_legend_handles_labels()[0]:
        fig.legend(loc="outside upper center", ncols=2)
    return fig


def _og_map(data, fields, options, style):
    validate_options(options)
    lon, lat = fields["longitude"], fields["latitude"]
    if "part" not in data or not np.isfinite(data[[lon, lat]].to_numpy(float)).all():
        raise ValueError("Maps need part and finite coordinates on each row")
    fig, ax = new_axes(style, grid=None)
    # Match the local distance projection used to construct the territory polygons.
    mid = (data[lat].min() + data[lat].max()) / 2
    ax.set_aspect(1 / np.cos(np.deg2rad(mid)))
    ax.axis("off")
    return fig, ax, lon, lat


def _og_rings(rows):
    if "ring" in rows:
        return [part for _, part in rows.groupby("ring", sort=False, dropna=False)]
    return [rows]


@archetype("isochrone_map")
def draw_isochrone_map(data, fields, options, style):
    fig, ax, lon, lat = _og_map(data, fields, options, style)
    rows = data[data.part == "ring"]
    points = data[data.part == "origin"]
    if rows.empty or points.empty:
        raise ValueError("Isochrone map requires contours and an origin")
    time = fields.get("travel_time", "travel_time")
    levels = (list(rows.groupby(time, sort=True))[::-1] if time in rows
              else [(None, ring) for ring in _og_rings(rows)])
    colors = style["colors"]
    ramp = mcolors.LinearSegmentedColormap.from_list("minutes", colors["sequential"])
    for i, (value, contours) in enumerate(levels):
        color = ramp((i + 1) / len(levels))
        label = "Travel contour" if value is None else f"{value:g} min"
        # Each level can contain multiple catchments and clockwise exclusion rings.
        paths = [OG_Path(ring[[lon, lat]].to_numpy(float)) for ring in _og_rings(contours)]
        ax.add_patch(PathPatch(OG_Path.make_compound_path(*paths), facecolor=color,
                               edgecolor=colors["surface"], label=label if i == 0 or value is not None else None))
    ax.scatter(points[lon], points[lat], marker="D", s=120, color=colors["text_primary"],
               edgecolors=colors["surface"], label="Origin", zorder=3)
    context = [_og_value(data, col) for col in ("mode", "departure")]
    caption = " · ".join(_og_name(value) for value in context if value is not None)
    fig.legend(loc="outside right center", title=caption or None)
    return fig


@archetype("voronoi_map")
def draw_voronoi_map(data, fields, options, style):
    fig, ax, lon, lat = _og_map(data, fields, options, style)
    site = fields["site"]
    if not {"site", "boundary", "territory"} <= set(data.part):
        raise ValueError("Voronoi map requires site points, clipped territories and boundary")
    colors = style["colors"]
    palette = colors["categorical"]
    for i, (_, rows) in enumerate(data[data.part == "territory"].groupby(site, sort=False)):
        for ring in _og_rings(rows):
            ax.fill(ring[lon], ring[lat], facecolor=palette[i % len(palette)], alpha=.42,
                    edgecolor=colors["surface"], lw=2)
    for ring in _og_rings(data[data.part == "boundary"]):
        ax.plot(ring[lon], ring[lat], color=colors["axis"], lw=1.5)
    points = data[data.part == "site"]
    ax.scatter(points[lon], points[lat], color=colors["text_primary"], s=110,
               edgecolors=colors["surface"], label="Nearest site by straight-line distance", zorder=3)
    fig.legend(loc="outside upper center")
    notes = [ax.annotate(_og_name(name), (x, y), textcoords="offset points", xytext=(0, 0),
                         ha="center", va="center", fontsize=style["font_size_min_pt"])
             for x, y, name in points[[lon, lat, site]].itertuples(index=False)]
    place_annotations(ax, notes)
    return fig
