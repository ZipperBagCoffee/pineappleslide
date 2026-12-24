"""Synthetic, reproducible gallery tables for the extended comparison and flow charts."""

import numpy as np
import pandas as pd


def polar_bar(options):
    frame = pd.DataFrame({"Day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                          "Visitors": [125, 108, 146, 149, 185, 320, 254]})
    return frame, {"category": "Day", "value": "Visitors"}


def parallel_coordinates(options):
    frame = pd.DataFrame({
        "Hub": ["Bay", "Hill", "Port", "Lake", "Vale", "Park"],
        "Routes": [18, 12, 26, 24, 15, 20],
        "Drivers": [25, 14, 35, 31, 20, 16],
        "Parcels": [890, 410, 675, 750, 530, 445],
        "On time (%)": [97, 85, 88, 92, 91, 94],
    })
    return frame, {"label": "Hub", "value": "Routes", "value2": "Drivers", "value3": "Parcels",
                   "value4": "On time (%)"}


def mekko(options):
    if options.get("value_axis") == "percent" or options.get("shading") == "residual":
        frame = pd.DataFrame({"City": np.repeat(["Bay", "Hill", "Port", "Lake"], 3),
                              "Plan": ["Basic", "Plus", "Pro"] * 4,
                              "Users": [18, 24, 18, 16, 12, 12, 20, 44, 16, 25, 15, 10]})
        return frame, {"category": "City", "series": "Plan", "value": "Users"}
    if options.get("cumulative_width_axis"):
        frame = pd.DataFrame({"Plant": ["Wind", "Gas", "Solar", "Hydro"],
                              "Capacity (MW)": [310, 275, 180, 235], "Cost per MWh": [14, 53, -4, 29]})
        return frame, {"category": "Plant", "width": "Capacity (MW)", "value": "Cost per MWh"}
    frame = pd.DataFrame({"Line": ["Coats", "Shoes", "Hats", "Belts"],
                          "Units sold": [160, 195, 230, 145], "Profit per unit": [32, 21, 12, 15]})
    return frame, {"category": "Line", "width": "Units sold", "value": "Profit per unit"}


def bump(options):
    frame = pd.DataFrame({"Month": np.repeat(["Jan", "Feb", "Mar", "Apr", "May"], 4),
                          "Region": ["North", "East", "South", "West"] * 5,
                          "Orders": [45, 33, 26, 18, 38, 40, 31, 21, 35, 43, 36, 25,
                                     31, 41, 49, 30, 29, 38, 56, 32]})
    value = "Orders"
    if options.get("transform") == "rank":
        frame["Rank"] = frame.groupby("Month")["Orders"].rank(ascending=False).astype(int)
        value = "Rank"
    return frame, {"category": "Region", "time": "Month", "value": value}


def horizon(options):
    hubs = ["Bay", "Hill", "Port", "Lake", "Vale", "Park", "Elm", "Oak", "Ash", "Pine"]
    days = np.arange(1, 32)
    signal = np.sin(days / 4 + np.arange(len(hubs))[:, None]) * 12
    noise = np.random.default_rng(41).normal(0, 3, signal.shape)
    frame = pd.DataFrame({"Hub": np.repeat(hubs, len(days)), "Day": np.tile(days, len(hubs)),
                          "Change (%)": (signal + noise).ravel().round(1)})
    return frame, {"series": "Hub", "time": "Day", "value": "Change (%)"}


def upset(options):
    frame = pd.DataFrame({
        "Channels": ["App", "Chat", "Mail", "Store", "App & Chat", "App & Mail", "Chat & Store",
                     "Mail & Store", "App & Chat & Mail", "Chat & Mail & Store"],
        "Buyers": [112, 54, 88, 75, 95, 33, 19, 25, 41, 13],
    })
    return frame, {"set": "Channels", "count": "Buyers"}


def violin(options):
    rng = np.random.default_rng(66)
    frame = pd.DataFrame({"Route": np.repeat(["Local", "Cross city", "Suburban"], 100),
                          "Minutes": np.r_[rng.normal(28, 4, 100), rng.normal(23, 3, 50),
                                           rng.normal(40, 5, 50), rng.normal(46, 6, 100)].round(1)})
    return frame, {"group": "Route", "value": "Minutes"}


def ecdf(options):
    rng = np.random.default_rng(72)
    if options.get("mark_max_gap"):
        scores = rng.beta([4, 2], [2, 4], size=(100, 2))
        x = np.unique(scores)
        cdf = np.array([np.searchsorted(np.sort(col), x, side="right") / len(col) for col in scores.T])
        gaps = np.abs(cdf[1] - cdf[0])
        frame = pd.DataFrame(dict(score=scores.T.ravel(), group=np.repeat(["Events", "Non-events"], len(scores)),
                                  ks=gaps.max(), gap_score=x[gaps.argmax()]))
        return frame, {"value": "score", "group": "group"}
    if options.get("curve") == "lorenz":
        values = np.geomspace(300, 5, 24)
        frame = pd.DataFrame(dict(item=[f"Item {i}" for i in range(len(values))], value=values))
        share = values.cumsum() / values.sum()
        frame["a_boundary"], frame["b_boundary"] = (np.searchsorted(share, [.8, .95]) + 1) / len(values)
        return frame, {"value": "value", "label": "item"}
    if options.get("swap_axes"):
        hours = pd.date_range("2025-02-01", periods=168, freq="h")
        load = 50 + 15*np.sin(hours.hour * np.pi / 12) + rng.normal(0, 6, len(hours))
        return pd.DataFrame(dict(hour=hours, load=load, capacity=67)), {"value": "load", "label": "hour"}
    if options.get("x_scale") == "log":
        losses = np.sort(rng.lognormal(5, 1, 200))
        prob = np.arange(len(losses)-1, -1, -1)/len(losses)
        return pd.DataFrame(dict(loss=losses, threshold=losses, probability=prob,
                                 return_period=1/np.where(prob > 0, prob, np.nan))), {"value": "loss"}
    frame = pd.DataFrame({"Line": np.repeat(["Express", "Standard"], 100),
                          "Wait (min)": np.r_[rng.gamma(3, 2, 100), rng.gamma(4, 3, 100)].round(2)})
    if options.get("curve") == "ccdf":
        # A ten-minute service target in the synthetic waiting-time example.
        frame["threshold"] = 10
        frame["probability"] = (frame["Wait (min)"] > frame.threshold).mean()
        return frame, {"value": "Wait (min)"}
    return frame, {"value": "Wait (min)", "group": "Line"}


def ridgeline(options):
    rng = np.random.default_rng(74)
    means = [24, 31, 33, 44, 46, 52]
    frame = pd.DataFrame({"Hub": np.repeat(["Ash", "Bay", "Elm", "Hill", "Lake", "Oak"], 80),
                          "Minutes": rng.normal(np.repeat(means, 80), 6).round(1)})
    return frame, {"group": "Hub", "value": "Minutes"}


def sankey(options):
    mode = options.get("mode", "sankey")
    if mode == "sankey":
        frame = pd.DataFrame({"Channel": ["Chat", "Chat", "Email", "Email", "Phone", "Phone"],
                              "Outcome": ["Solved", "Open"] * 3, "Cases": [46, 8, 26, 18, 22, 11]})
        frame["source_total"] = frame.groupby("Channel")["Cases"].transform("sum")
        frame["target_total"] = frame.groupby("Outcome")["Cases"].transform("sum")
        return frame, {"source": "Channel", "target": "Outcome", "value": "Cases"}
    if mode == "alluvial":
        frame = pd.DataFrame({"Jan": ["Free", "Free", "Free", "Paid", "Paid", "Paid"],
                              "Feb": ["Free", "Free", "Paid", "Free", "Paid", "Paid"],
                              "Mar": ["Free", "Paid", "Paid", "Free", "Paid", "Free"],
                              "Users": [36, 12, 22, 14, 45, 8]})
    else:
        frame = pd.DataFrame({"Device": ["Phone", "Phone", "Phone", "Tablet", "Tablet", "Tablet"],
                              "Source": ["Ads", "Web", "Web", "Ads", "Ads", "Web"],
                              "Plan": ["Free", "Free", "Plus", "Free", "Plus", "Plus"],
                              "Users": [25, 18, 14, 16, 28, 21]})
    return frame, dict(zip(["stage", "stage2", "stage3", "value"], frame.columns))


def chord(options):
    frame = pd.DataFrame({"From": ["Bay", "Bay", "Hill", "Hill", "Port", "Port", "Lake", "Lake"],
                          "To": ["Hill", "Port", "Bay", "Lake", "Hill", "Lake", "Port", "Bay"],
                          "Trips": [28, 19, 10, 16, 15, 32, 21, 48]})
    return frame, {"source": "From", "target": "To", "value": "Trips"}


def cartogram(options):
    regions = {
        "Hill": [(1, 5), (2, 8), (5, 9), (5, 5)],
        "Bay": [(5, 5), (5, 9), (9, 8), (10, 5)],
        "Lake": [(1, 5), (5, 5), (5, 1), (0, 2)],
        "Port": [(5, 5), (10, 5), (9, 0), (5, 1)],
    }
    frame = pd.DataFrame({"Area": list(regions), "Residents": [360, 740, 590, 920],
                          "Transit share (%)": [18, 30, 13, 24]})
    boundary = pd.DataFrame([(area, x, y) for area, polygon in regions.items() for x, y in polygon],
                            columns=["boundary_region", "boundary_x", "boundary_y"])
    return pd.concat([frame, boundary], ignore_index=True), {
        "region": "Area", "value": "Residents", "color_value": "Transit share (%)"}


def network(options):
    frame = pd.DataFrame({"Hub": ["Ash", "Bay", "Elm", "Hill", "Lake", "Ash", "Bay", "Elm"],
                          "Peer": ["Bay", "Elm", "Hill", "Lake", "Oak", "Hill", "Oak", "Lake"],
                          "Trips": [32, 19, 26, 42, 15, 10, 22, 34]})
    return frame, {"source": "Hub", "target": "Peer", "weight": "Trips"}


SAMPLES = {
    "polar_bar": polar_bar,
    "parallel_coordinates": parallel_coordinates,
    "mekko": mekko,
    "bump": bump,
    "horizon": horizon,
    "upset": upset,
    "violin": violin,
    "ecdf": ecdf,
    "ridgeline": ridgeline,
    "sankey": sankey,
    "chord": chord,
    "cartogram": cartogram,
    "network": network,
}
