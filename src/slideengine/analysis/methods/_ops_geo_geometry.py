"""Build map polygons once so every renderer uses the same worksheet geometry."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation

from ...specs import SpecError


def _coordinates(points):
    if (not np.isfinite(points).all() or (abs(points) > [180, 90]).any()
            or len(np.unique(points, axis=0)) != len(points)):
        raise SpecError("Supply distinct longitude and latitude pairs in degrees")
    return points


def _area(ring):
    # Centre the shoelace sum before multiplying nearly identical coordinates.
    x, y = (ring - ring[0]).T
    return (x[:-1] @ y[1:] - y[:-1] @ x[1:]) / 2


def travel(data, params):
    """Interpolate observed journey times within the sampled road junctions."""
    data = data.sort_values(["reference", "score"])
    xy = _coordinates(data[["reference", "score"]].to_numpy(float))
    duration = data.outcome.to_numpy(float)
    origin = np.flatnonzero(duration == 0)
    if len(origin) != 1 or not np.isfinite(duration).all() or (duration < 0).any():
        raise SpecError("Supply one zero-time origin and positive destination times")
    if np.linalg.matrix_rank(xy - xy[0]) < 2:
        raise SpecError("Junction coordinates must span a two-dimensional area")
    levels = params["minutes"]
    if len(set(levels)) != len(levels):
        raise SpecError("Choose distinct positive travel times in minutes")

    # Triangulate using local planar distances, then extract *filled* contours in
    # degrees. The hull closes bands that meet the edge of the survey.
    lon, lat = xy.T
    mesh = Triangulation(lon * np.cos(np.deg2rad(lat.mean())), lat)
    surface = Triangulation(lon, lat, triangles=mesh.triangles)
    rows = [(lat[origin[0]], lon[origin[0]], "origin", 0, "Depot", 0)]
    axes = Figure().subplots()
    for cutoff in sorted(levels, reverse=True):
        # The lower endpoint lies below the minimum so the origin is included.
        contours = axes.tricontourf(surface, duration, levels=[-cutoff, cutoff])
        for polygon in contours.get_paths()[0].to_polygons():
            # Keep clockwise interior rings so disconnected slow areas stay open.
            ring = len(rows)
            rows.extend((y, x, "ring", ring, "Depot", cutoff) for x, y in polygon)
        contours.remove()
    table = pd.DataFrame(rows, columns=["latitude", "longitude", "part", "ring", "site", "travel_time"])
    table["mode"], table["departure"] = params["mode"], params["departure"]
    covered = np.count_nonzero((duration > 0) & (duration <= max(levels)))
    return table, 100 * covered / (len(duration) - 1)


def _cell(polygon, site, sites):
    """Clip an open vertex list to every nearer-site half-plane."""
    for other in sites:
        if np.array_equal(other, site):
            continue
        # The perpendicular bisector has normal other-site and goes through
        # their midpoint. A nonpositive signed distance is on the site's side.
        signed = (polygon - (site + other) / 2) @ (other - site)
        if (signed <= 0).all():
            continue
        clipped = []
        for i, vertex in enumerate(polygon):
            a, b = signed[i - 1], signed[i]
            if a * b < 0:
                previous = polygon[i - 1]
                clipped.append(previous + (vertex - previous) * (a / (a - b)))
            if b <= 0:
                clipped.append(vertex)
        if len(clipped) < 3:
            return None
        polygon = np.asarray(clipped)
    return polygon


def territory(data, boundary_path):
    """Voronoi cells in a local equirectangular plane, clipped to the study area."""
    from ...charts.handover import load_boundary

    data = data.sort_values("series")
    names = data.series.astype(str).str.strip()
    if not names.is_unique or (names == "").any() or data.series.isna().any() or len(names) < 2:
        raise SpecError("Supply at least two distinct, named sites")
    points = _coordinates(data[["reference", "outcome"]].to_numpy(float))
    boundary = pd.DataFrame(load_boundary(boundary_path))
    mid_lat = (boundary.y.min() + boundary.y.max()) / 2
    scale = np.array([np.cos(np.deg2rad(mid_lat)), 1])
    sites = points * scale
    rows = [(y, x, "site", 0, name) for name, (x, y) in zip(names, points)]
    areas = np.zeros(len(sites))
    for _, block in boundary.groupby("part"):
        outline = block[["x", "y"]].to_numpy(float)
        if (abs(outline) > [180, 90]).any() or not _area(outline):
            raise SpecError("Supply service polygons of positive area in longitude and latitude")
        ring = len(rows)
        rows.extend((y, x, "boundary", ring, block.region.iat[0]) for x, y in outline)
        polygon = outline[:-1] * scale
        for i, (name, site) in enumerate(zip(names, sites)):
            cell = _cell(polygon, site, sites)
            if cell is None:
                continue
            areas[i] += abs(_area(cell))
            ring = len(rows)
            rows.extend((y, x, "territory", ring, name) for x, y in np.vstack([cell, cell[0]]) / scale)
    table = pd.DataFrame(rows, columns=["latitude", "longitude", "part", "ring", "site"])
    return table, 100 * areas.max() / areas.sum()
