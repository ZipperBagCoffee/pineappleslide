"""Synthetic policy and travel examples in the same single-sheet form as analysis."""

import numpy as np
import pandas as pd


def inventory_sawtooth(options):
    data = pd.DataFrame(dict(time=[0, 8, 8, 16, 16, 24, 24, 32], inventory_level=[90, 10]*4,
                             reorder_point=30, safety_stock=10, order_quantity=80, lead_time=2))
    return data, dict(time="time", inventory_level="inventory_level")


def isochrone_map(options):
    theta = np.linspace(0, 2*np.pi, 81)
    rows = [("origin", 0, 0, 0, 0)]
    for minutes in (5, 10, 15):
        radius = minutes * (.003 + .0004*np.cos(3*theta))
        rows.extend(("ring", minutes, minutes, x, y)
                    for x, y in zip(1.6*radius*np.cos(theta), radius*np.sin(theta)))
    data = pd.DataFrame(rows, columns=["part", "ring", "travel_time", "longitude", "latitude"])
    data["mode"], data["departure"] = "Driving", "Morning peak"
    return data, dict(longitude="longitude", latitude="latitude", travel_time="travel_time")


def voronoi_map(options):
    rows = []
    for i, name in enumerate(("West_Depot", "Central", "East_Depot")):
        rows.append(("site", i, name, 2*i, 0))
        rows.extend(("territory", i, name, 2*i + x, y)
                    for x, y in [(-1,-1), (1,-1), (1,1), (-1,1), (-1,-1)])
    rows.extend(("boundary", 0, "", x, y) for x, y in [(-1,-1), (5,-1), (5,1), (-1,1), (-1,-1)])
    data = pd.DataFrame(rows, columns=["part", "ring", "site", "longitude", "latitude"])
    return data, dict(longitude="longitude", latitude="latitude", site="site")


SAMPLES = {"inventory_sawtooth": inventory_sawtooth, "isochrone_map": isochrone_map, "voronoi_map": voronoi_map}
