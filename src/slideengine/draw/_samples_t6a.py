"""Example data for the gallery: change over time, waterfall and the composite forms (ticket D001_T006, part a).

    SAMPLES = {"<archetype>": function}      function(options) -> (pandas.DataFrame, fields)

Each function looks at the registry item's draw_options and returns data that suits them.
The numbers are made up and fixed (seeded), small enough to read on a contact sheet. A
drawing function prints only what is in the data, so whatever a picture names or marks (a
target level, a chosen threshold, a shaded period, the point to mark) is a column here:
a reference a registry item gives by name is a column of that name.

The registry items give no options for the parts of a composite, so the parts travel in
fields["parts"] / fields["base"] here (in a deck they are options; see draw/composite.py).
"""

import numpy as np
import pandas as pd

MONTHS = pd.date_range("2024-01-01", periods=12, freq="MS")


def _walk(seed, count, start, step, noise):
    """A fixed wandering series: start, a steady step, and seeded noise."""
    rng = np.random.default_rng(seed)
    return start + step * np.arange(count) + np.cumsum(rng.normal(0.0, noise, count))


def _long(x_name, xs, series_name, y_name, columns):
    """Long form: one row per x and series."""
    return pd.concat([pd.DataFrame({x_name: xs, series_name: name, y_name: np.round(values, 2)})
                      for name, values in columns.items()], ignore_index=True)


def _names(options, key):
    return [item for item in options.get(key) or [] if isinstance(item, str)]


def _numbers(options, key):
    return [float(item) for item in options.get(key) or [] if isinstance(item, (int, float))]


# ------------------------------------------------------------------ line

def line(options):
    levels = _numbers(options, "reference_lines")
    low, high = (min(levels), max(levels)) if levels else (0.0, 1.0)
    reach = (high - low) or abs(high) or 1.0
    x_marks = _names(options, "x_reference_lines")
    marks = _names(options, "mark_points")

    if options.get("style") == "spaghetti":                                    # CH-1049, CH-1115, CH-2067
        steps = np.arange(0, 25)
        paths = {"Run %02d" % (index + 1): (low + high) / 2 + _walk(100 + index, 25, 0.0, 0.0, reach * 0.09)
                 for index in range(18)}
        data = _long("step", steps, "run", "value", paths)
        fields = {"x": "step", "y": "value", "series": "run"}
        if options.get("highlight") == "flagged":
            data["abnormal"] = data["run"] == "Run 07"
            fields["flag"] = "abnormal"
        for name in x_marks:                                                   # e.g. process step boundaries
            data[name] = pd.Series([8.0, 16.0])
        return data, fields

    if options.get("fill_between") == "by_sign":                               # CH-0034
        data = pd.DataFrame({"month": MONTHS, "Revenue": [42, 44, 47, 45, 43, 46, 51, 55, 58, 57, 61, 64],
                             "Cost": [45, 46, 46, 47, 47, 48, 49, 50, 52, 55, 56, 57]}).astype({"Revenue": float, "Cost": float})
        return data, {"x": "month", "y": "Revenue", "y2": "Cost"}

    if options.get("context_style") == "dashed":                               # CH-0037 cumulative against plan
        actual = np.cumsum([8, 9, 11, 10, 12, 13, 12, 14]).astype(float)
        data = pd.DataFrame({"month": MONTHS, "Actual, cumulative": list(actual) + [np.nan] * 4,
                             "Plan, cumulative": np.cumsum([9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14]).astype(float)})
        return data, {"x": "month", "y": "Actual, cumulative", "context": "Plan, cumulative"}

    if "context_style" in options:                                             # CH-0036 raw series with rolling mean
        days = pd.date_range("2024-03-01", periods=90, freq="D")
        raw = pd.Series(np.round(_walk(5, 90, 120.0, 0.5, 4.0) + 14 * np.sin(np.arange(90) * 2 * np.pi / 7), 1))
        data = pd.DataFrame({"day": days, "Daily orders": raw, "7-day average": raw.rolling(7).mean().round(1)})
        return data, {"x": "day", "y": "7-day average", "context": "Daily orders"}

    if options.get("count_panel"):                                             # CH-2137
        data = pd.DataFrame({"month": MONTHS, "Net sentiment": np.round(_walk(8, 12, 0.12, 0.015, 0.03), 2),
                             "Documents": [310, 280, 350, 420, 390, 510, 480, 530, 600, 570, 640, 700]})
        return data, {"x": "month", "y": "Net sentiment", "count": "Documents"}

    if "base" in marks:                                                        # CH-2090 sensitivity spider
        change = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
        data = _long("Change from base (%)", change, "variable", "NPV",
                     {"Price": 100 + 4.0 * change, "Volume": 100 + 2.5 * change, "Unit cost": 100 - 3.0 * change})
        data["base"] = data["Change from base (%)"] == 0
        return data, {"x": "Change from base (%)", "y": "NPV", "series": "variable"}

    if marks:                                                                  # CH-1005/1006/1183/2042/2098
        xs = np.linspace(1, 10, 10)
        curve = np.round(0.99 - 0.004 * (xs - 6.0) ** 2, 3) if "maximum" in marks else np.round(95 * np.exp(-0.45 * (xs - 1)) + 5, 1)
        data = pd.DataFrame({"parameter": xs, "value": curve})
        spots = [int(np.argmax(curve))] if "maximum" in marks else [2, 6][:len(marks)] if len(marks) > 1 else [3]
        for name, spot in zip(marks, spots):
            data[name] = data.index == spot
        return data, {"x": "parameter", "y": "value"}

    if options.get("reference_series"):                                        # CH-1069, CH-1121, CH-2073
        xs = np.arange(1, 13)
        columns = {"Model": _walk(21, 12, 1.0, 0.04, 0.02)}
        for index, name in enumerate(options["reference_series"]):
            columns[name] = _walk(31 + index, 12, 1.0, 0.02 - 0.03 * index, 0.01)
        return _long("period", xs, "series", "value", columns), {"x": "period", "y": "value", "series": "series"}

    if options.get("x_scale") == "log":                                        # CH-1180 regularisation path
        penalty = np.logspace(-3, 1, 21)
        shrink = 1.0 / (1.0 + penalty[:, None] * np.array([0.6, 1.5, 4.0, 9.0, 30.0]))
        paths = dict(zip(["Tenure", "Price", "Usage", "Region", "Channel"], (shrink * np.array([0.9, -0.6, 0.45, 0.3, -0.2])).T))
        data = _long("lambda", penalty, "feature", "coefficient", paths)
        for name in x_marks:
            data[name] = pd.Series([0.1])
        return data, {"x": "lambda", "y": "coefficient", "series": "feature"}

    if options.get("highlight") == "latest":                                   # CH-0038 one line per year
        season = 10 * np.sin((np.arange(12) - 2) * np.pi / 6)
        years = {"2022": 100 + season, "2023": 108 + season * 1.1, "2024": 121 + season * 1.2}
        return _long("month", np.arange(1, 13), "year", "orders", years), {"x": "month", "y": "orders", "series": "year"}

    if options.get("highlight") == "top":                                      # CH-2135 topics over time
        documents = 500
        topics = {}
        for index, name in enumerate(["Delivery", "Pricing", "App", "Support", "Returns", "Quality"]):
            # Model mentions as integer counts. A random walk in log odds
            # keeps each topic's probability bounded even with a strong drift.
            odds = _walk(40 + index, len(MONTHS), -2.6 + 0.25 * index, 0.02 * (index - 2), 0.04)
            mentions = np.rint(documents / (1 + np.exp(-odds)))
            topics[name] = 100 * mentions / documents
        data = _long("month", MONTHS, "topic", "share", topics)
        data["Documents"] = documents
        data["Mentions"] = (data.share * documents / 100).round().astype(int)
        return data, {"x": "month", "y": "share", "series": "topic"}

    if options.get("shaded_spans"):                                            # CH-1076 event-shaded series
        months = pd.date_range("2019-01-01", periods=60, freq="MS")
        data = pd.DataFrame({"month": months, "Output index": np.round(_walk(3, 60, 100.0, 0.25, 0.8), 1)})
        data["from"] = pd.Series(pd.to_datetime(["2020-02-01", "2022-07-01"]))
        data["to"] = pd.Series(pd.to_datetime(["2020-07-01", "2023-01-01"]))
        data["period"] = pd.Series(["Lockdown", "Energy shock"])
        return data, {"x": "month", "y": "Output index", "span_start": "from", "span_end": "to", "span_label": "period"}

    if "early_stopping" in x_marks:                                            # CH-1156 training and validation loss
        epochs = np.arange(1, 31)
        data = pd.DataFrame({"epoch": epochs, "Training loss": np.round(0.9 * np.exp(-epochs / 7) + 0.08, 3),
                             "Validation loss": np.round(0.9 * np.exp(-epochs / 6) + 0.16 + 0.00035 * (epochs - 14) ** 2, 3)})
        data["early_stopping"] = pd.Series([14])
        return data, {"x": "epoch", "y": "Training loss", "y2": "Validation loss"}

    if x_marks:                                                                # CH-1153 metrics by threshold
        cut = np.round(np.linspace(0.05, 0.95, 19), 2)
        data = _long("threshold", cut, "metric", "value",
                     {"Precision": 0.35 + 0.6 * cut, "Recall": 1.0 - 0.85 * cut ** 1.5,
                      "Expected cost": 0.25 + 1.6 * (cut - 0.4) ** 2})
        for name in x_marks:
            data[name] = pd.Series([0.4])
        return data, {"x": "threshold", "y": "value", "series": "metric"}

    if options.get("reference_lines"):                                         # CH-0033, 1020, 1123, 1171, 2077
        names = _names(options, "reference_lines")
        if names or len(levels) > 1 or levels[0] in (0.5,):                    # one line across its levels
            values = np.round(low + reach * (0.45 + 0.5 * np.linspace(0, 1, 12) ** 2) + _walk(9, 12, 0, 0, reach * 0.03), 3)
            data = pd.DataFrame({"month": MONTHS, "value": values})
            for name in names:
                data[name] = round(float(values.mean()), 3)
            return data, {"x": "month", "y": "value"}
        scale = levels[0]                                                      # several lines around one level
        if 0 < scale < 1:                                                      # a share: curves rising towards 1 (CH-1020)
            size = np.arange(100, 1300, 100)
            data = _long("Sample size", size, "Effect size", "Power",
                         {name: 1 - np.exp(-size * rate) for name, rate in (("0.5", 0.006), ("0.3", 0.0028), ("0.2", 0.0012))})
            return data, {"x": "Sample size", "y": "Power", "series": "Effect size"}
        data = _long("month", MONTHS, "series", "value",
                     {"Product A": scale * np.linspace(1.0, 1.32, 12), "Product B": scale * np.linspace(1.0, 1.12, 12),
                      "Product C": scale * np.linspace(1.0, 0.88, 12)})
        return data, {"x": "month", "y": "value", "series": "series"}

    if options.get("direct_labels") or options.get("transform") == "cumulative":      # CH-0026, CH-2082, CH-1081
        lines = {"North": _walk(1, 12, 52, 1.6, 0.8), "South": _walk(2, 12, 47, 0.9, 0.8),
                 "East": _walk(3, 12, 40, 0.5, 0.8), "West": _walk(4, 12, 33, 0.2, 0.8)}
        return _long("month", MONTHS, "region", "orders", lines), {"x": "month", "y": "orders", "series": "region"}

    months = pd.date_range("2023-01-01", periods=24, freq="MS")                # CH-0025 and the other plain lines
    return pd.DataFrame({"month": months, "orders": np.round(_walk(6, 24, 50.0, 1.1, 1.6), 1)}), {"x": "month", "y": "orders"}


# ------------------------------------------------------------------ step_line, area, stacked_area

def step_line(options):
    if options.get("band", "none") != "none":                                  # CH-2037 mean cumulative function
        hours = np.array([0, 150, 310, 480, 620, 800, 950, 1100, 1300, 1500], dtype=float)
        repairs = np.array([0, 0.2, 0.5, 0.7, 1.1, 1.4, 1.9, 2.3, 2.6, 3.2])
        data = pd.DataFrame({"hours": hours, "Repairs per system": repairs,
                             "lower": np.round(repairs * 0.8, 2), "upper": np.round(repairs * 1.2 + 0.1, 2)})
        return data, {"x": "hours", "y": "Repairs per system", "lower": "lower", "upper": "upper"}
    if options.get("x_scale") == "log":                                        # CH-1105 log(-log) survival
        days = np.array([5, 9, 16, 30, 55, 100, 180, 320, 560, 1000], dtype=float)
        data = _long("days", days, "group", "log(-log S)",
                     {"Treatment": -3.4 + 1.05 * np.log10(days), "Control": -2.7 + 1.05 * np.log10(days)})
        return data, {"x": "days", "y": "log(-log S)", "series": "group"}
    rate = [3.0, 3.0, 3.25, 3.25, 3.25, 3.5, 3.5, 3.5, 3.5, 3.25, 3.25, 3.0]  # CH-0027 a policy rate
    return pd.DataFrame({"month": MONTHS, "Policy rate (%)": rate}), {"x": "month", "y": "Policy rate (%)"}


def area(options):
    if options.get("transform") == "drawdown":                                 # CH-2074 values at or below zero
        months = pd.date_range("2021-01-01", periods=36, freq="MS")
        path = np.minimum(0.0, np.round(-9 * np.abs(np.sin(np.arange(36) * np.pi / 17)) * (1 + np.arange(36) / 60), 1))
        frame = pd.DataFrame({"month": months, "Drawdown (%)": path})
        trough = int(path.argmin())
        recovery = trough + int(np.flatnonzero(path[trough:] == 0)[0])
        frame.loc[trough, "Annotation"] = f"Max drawdown {path[trough]:g}%"
        frame.loc[recovery, "Annotation"] = f"Recovery {recovery - trough} months from trough"
        return frame, {"x": "month", "y": "Drawdown (%)"}
    users = [10, 12, 15, 14, 18, 22, 25, 24, 28, 30, 33, 35]
    return pd.DataFrame({"month": MONTHS, "Active users (k)": np.array(users, dtype=float)}), {"x": "month", "y": "Active users (k)"}


def stacked_area(options):
    plans = {"Basic": [20, 21, 22, 22, 23, 24, 24, 25, 25, 26, 26, 27], "Plus": [8, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24],
             "Team": [2, 2, 3, 3, 4, 5, 6, 7, 9, 10, 12, 14]}
    if options.get("stack") == "centered":                                     # CH-0031 more, wavier bands
        plans = {name: 6 + 4 * np.sin(np.arange(12) / 2.0 + index) + index for index, name in
                 enumerate(["Rock", "Pop", "Jazz", "Hip-hop", "Classical", "Electronic"])}
    data = _long("month", MONTHS, "plan", "Subscribers (k)", {name: np.array(values, dtype=float) for name, values in plans.items()})
    return data, {"x": "month", "series": "plan", "y": "Subscribers (k)"}


# ------------------------------------------------------------------ line_band

def line_band(options):
    band = options.get("band", "confidence")
    months = pd.date_range("2024-01-01", periods=18, freq="MS")
    if band == "none":                                                         # CH-2092 scenario paths
        actual = np.round(_walk(12, 12, 100.0, 1.5, 0.8), 1)
        ahead = np.arange(0, 7)
        data = pd.concat([pd.DataFrame({"month": months[:12], "scenario": "Actual", "Demand": actual})] + [
            pd.DataFrame({"month": months[11:], "scenario": name, "Demand": np.round(actual[-1] + slope * ahead, 1)})
            for name, slope in (("Upside", 3.2), ("Base", 1.5), ("Downside", -0.8))], ignore_index=True)
        return data, {"x": "month", "y": "Demand", "series": "scenario"}
    if band == "quantile":                                                     # CH-0035 fan: three nested levels
        demand = np.round(np.concatenate([_walk(12, 12, 100.0, 1.5, 0.8), 118 + 1.5 * np.arange(1, 7)]), 1)
        data = pd.DataFrame({"month": months, "Demand": demand})
        fields = {"x": "month", "y": "Demand"}
        for number, (level, width) in enumerate((("50%", 1.2), ("80%", 2.4), ("95%", 3.8))):
            spread = np.concatenate([np.full(11, np.nan), [0.0], width * np.sqrt(np.arange(1, 7))])
            data["%s lower" % level], data["%s interval" % level] = np.round(demand - spread, 1), np.round(demand + spread, 1)
            suffix = "" if number == 0 else str(number + 1)
            fields["lower" + suffix], fields["upper" + suffix] = "%s lower" % level, "%s interval" % level
        return data, fields
    if band == "spread":                                                       # CH-1154, CH-1155 two curves, each with a band
        size = np.array([100, 200, 400, 800, 1600, 3200, 6400], dtype=float)
        train, valid = np.array([0.99, 0.97, 0.95, 0.93, 0.92, 0.91, 0.905]), np.array([0.71, 0.76, 0.80, 0.83, 0.86, 0.875, 0.885])
        gap = np.array([0.05, 0.04, 0.035, 0.03, 0.02, 0.015, 0.01])
        data = pd.DataFrame({"Training examples": size.astype(int).astype(str), "Training score": train,
                             "Validation score": valid, "train low": train - gap / 3, "Training folds": train + gap / 3,
                             "valid low": valid - gap, "Validation folds": valid + gap})
        for name in _names(options, "x_reference_lines"):
            data[name] = pd.Series([data["Training examples"].iloc[3]])
        return data, {"x": "Training examples", "y": "Training score", "y2": "Validation score", "lower": "train low",
                      "upper": "Training folds", "lower2": "valid low", "upper2": "Validation folds"}
    levels = _numbers(options, "reference_lines")
    if options.get("rug"):                                                     # CH-1098 dose-response
        dose = np.round(np.sort(np.random.default_rng(4).uniform(0, 10, 40)), 2)
        effect = np.round(4.0 * (1 - np.exp(-dose / 3.0)), 2)
        data = pd.DataFrame({"Dose (mg)": dose, "Response": effect, "lower": np.round(effect - 0.4 - dose / 25, 2),
                             "95% interval": np.round(effect + 0.4 + dose / 25, 2)})
        return data, {"x": "Dose (mg)", "y": "Response", "lower": "lower", "upper": "95% interval"}
    if levels:                                                                 # CH-1075, 1078, 1118 a path around a level
        days = np.arange(1, 29)
        value = np.round(levels[0] + 0.9 * (1 - np.exp(-days / 6.0)) + _walk(15, 28, 0, 0, 0.03), 2)
        width = np.round(1.1 / np.sqrt(days), 2)
        data = pd.DataFrame({"day": days, "Cumulative lift": value, "lower": value - width, "95% interval": value + width})
        return data, {"x": "day", "y": "Cumulative lift", "lower": "lower", "upper": "95% interval"}
    if options.get("band_style") == "lines":                                   # CH-1073, CH-1082 a path between boundaries
        look = np.arange(1, 21)
        data = pd.DataFrame({"observation": look, "Statistic": np.round(_walk(17, 20, 0.0, 0.45, 0.5), 2),
                             "Lower bound": np.round(-3.0 - 0.35 * look, 2), "Upper bound": np.round(3.0 + 0.35 * look, 2)})
        return data, {"x": "observation", "y": "Statistic", "lower": "Lower bound", "upper": "Upper bound"}
    if options.get("flag_points"):                                             # CH-1066 expected band and anomalies
        days = pd.date_range("2024-05-01", periods=60, freq="D")
        expected = 200 + 25 * np.sin(np.arange(60) * 2 * np.pi / 7)
        seen = np.round(expected + _walk(19, 60, 0, 0, 0.0) + np.random.default_rng(19).normal(0, 6, 60), 1)
        seen[[21, 22, 23]] += 70
        seen[47] -= 65
        data = pd.DataFrame({"day": days, "Requests": seen, "lower": np.round(expected - 22, 1),
                             "Expected range": np.round(expected + 22, 1)})
        data["from"], data["to"] = pd.Series([days[21]]), pd.Series([days[23]])
        data["what"] = pd.Series(["Outage"])
        return data, {"x": "day", "y": "Requests", "lower": "lower", "upper": "Expected range",
                      "span_start": "from", "span_end": "to", "span_label": "what"}
    x_marks = _names(options, "x_reference_lines")
    if x_marks:                                                                # CH-2034 reliability with bounds
        hours = np.arange(0, 5001, 250, dtype=float)
        alive = np.round(np.exp(-(hours / 4200.0) ** 1.6), 3)
        data = pd.DataFrame({"hours": hours, "Reliability": alive, "lower": np.round(alive ** 1.25, 3),
                             "95% interval": np.round(alive ** 0.8, 3)})
        for name in x_marks:
            data[name] = pd.Series([2000.0])
        return data, {"x": "hours", "y": "Reliability", "lower": "lower", "upper": "95% interval"}
    value = np.round(_walk(23, 18, 50.0, 0.8, 0.9), 1)                         # CH-1041 and the other single bands
    name = "Moving average" if band == "envelope" else "Estimate"
    data = pd.DataFrame({"month": months, name: value, "lower": value - 4.0,
                         ("2 SD band" if band == "envelope" else "95% interval"): value + 4.0})
    return data, {"x": "month", "y": name, "lower": "lower", "upper": data.columns[-1]}


# ------------------------------------------------------------------ combo_bar_line

def combo_bar_line(options):
    quarters = ["2023 Q1", "2023 Q2", "2023 Q3", "2023 Q4", "2024 Q1", "2024 Q2", "2024 Q3", "2024 Q4"]
    if options.get("dual_axis"):                                               # CH-0032 amount bars, rate line
        data = pd.DataFrame({"quarter": quarters, "Revenue (USD m)": [120.0, 135, 150, 160, 155, 170, 182, 195],
                             "Margin (%)": [10.5, 11.2, 12.0, 11.5, 12.4, 13.1, 12.8, 13.6]})
        return data, {"category": "quarter", "bar_value": "Revenue (USD m)", "line_value": "Margin (%)"}
    if options.get("highlight") == "flagged":                                  # CH-2094 daily result against a limit
        days = pd.bdate_range("2024-09-02", periods=20)
        result = np.round(np.random.default_rng(27).normal(0.2, 1.3, 20), 2)
        result[[6, 15]] = [-3.4, -2.9]
        data = pd.DataFrame({"day": days, "Daily P&L": result, "VaR limit": -2.5, "breach": result < -2.5})
        return data, {"category": "day", "bar_value": "Daily P&L", "line_value": "VaR limit", "flag": "breach"}
    data = pd.DataFrame({"quarter": quarters, "Sales": [120.0, 135, 150, 160, 155, 170, 182, 195],   # CH-0126: one unit
                         "4-quarter average": [118.0, 124, 131, 141, 150, 159, 167, 176]})
    return data, {"category": "quarter", "bar_value": "Sales", "line_value": "4-quarter average"}


# ------------------------------------------------------------------ calendar, candles, gantt, timeline

def calendar_heatmap(options):
    days = pd.date_range("2024-01-01", "2024-06-30", freq="D")
    rng = np.random.default_rng(33)
    orders = np.round(90 + 35 * (days.day_of_week < 5) + 0.25 * np.arange(len(days)) + rng.normal(0, 12, len(days)))
    data = pd.DataFrame({"day": days, "orders": orders})
    data.loc[data["day"].isin(pd.to_datetime(["2024-02-09", "2024-02-10", "2024-02-11", "2024-02-12"])), "orders"] = np.nan
    return data, {"date": "day", "value": "orders"}


def candlestick(options):
    days = pd.bdate_range("2024-03-01", periods=40)
    rng = np.random.default_rng(41)
    close = np.round(100 + np.cumsum(rng.normal(0.15, 1.4, 40)), 2)
    opened = np.round(np.concatenate([[100.0], close[:-1]]) + rng.normal(0, 0.5, 40), 2)
    data = pd.DataFrame({"day": days, "open": opened, "high": np.round(np.maximum(opened, close) + rng.uniform(0.2, 1.4, 40), 2),
                         "low": np.round(np.minimum(opened, close) - rng.uniform(0.2, 1.4, 40), 2), "close": close,
                         "volume": rng.integers(1200, 5200, 40)})
    fields = {"time": "day", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}
    if options.get("moving_average"):
        data["5-day average"] = data["close"].rolling(5).mean().round(2)
        fields["moving_average"] = "5-day average"
    return data, fields


def gantt(options):
    if options.get("bar_style") == "line":                                     # CH-1116 follow-up lines
        months = [14.0, 11.5, 9.0, 16.0, 6.5, 12.0, 3.5, 8.0]
        data = pd.DataFrame({"subject": ["S%02d" % (index + 1) for index in range(8)], "months": months,
                             "status": ["Event", "Censored", "Event", "Censored", "Event", "Censored", "Event", "Event"]})
        return data, {"row": "subject", "end": "months", "marker_kind": "status"}
    data = pd.DataFrame({                                                      # CH-0045 a project plan with a milestone
        "task": ["Discovery", "Design", "Build API", "Build UI", "Testing", "Pilot", "Launch"],
        "start": pd.to_datetime(["2024-01-08", "2024-02-01", "2024-03-01", "2024-03-15", "2024-05-01", "2024-06-03", None]),
        "end": pd.to_datetime(["2024-02-02", "2024-03-08", "2024-05-10", "2024-05-24", "2024-06-07", "2024-06-28", "2024-07-01"]),
    })
    return data, {"row": "task", "start": "start", "end": "end"}


def timeline(options):
    data = pd.DataFrame({
        "date": pd.to_datetime(["2023-01-15", "2023-02-01", "2023-06-10", "2023-09-01", "2024-02-20", "2024-03-01", "2024-10-05"]),
        "event": ["Pilot starts", "First customer signed", "Pricing change", "Series A funding closes", "EU launch",
                  "Second plant opens", "Version 2 release"]})
    return data, {"time": "date", "event": "event"}


# ------------------------------------------------------------------ waterfall

def waterfall(options):
    if options.get("start") == "base_value":                                   # CH-1162 one prediction explained
        data = pd.DataFrame({"feature": ["Base value", "Contract type", "Monthly charge", "Tenure", "Support calls", "Prediction"],
                             "contribution": [0.27, 0.15, 0.11, -0.08, 0.04, 0.49],
                             "feature value": [None, "Monthly", "89.5", "34 months", "3", None]})
        return data, {"category": "feature", "value": "contribution", "annotation": "feature value"}
    data = pd.DataFrame({"item": ["Revenue 2023", "Price", "Volume", "Product mix", "Currency", "Discounts", "Revenue 2024"],
                         "USD m": [120.0, 8.5, 14.0, -6.2, -3.1, -4.0, 129.2]})
    return data, {"category": "item", "value": "USD m"}


# ------------------------------------------------------------------ composite forms

_REGIONS = ["Seoul", "Busan", "Incheon", "Daegu", "Daejeon"]
_SALES = [412.0, 251.0, 198.0, 152.0, 120.0]


def composite_layout(options):
    slots = list(options.get("slots") or ["chart", "chart"])
    month_names = MONTHS.strftime("%Y-%m")
    trend = pd.DataFrame({"part": "trend", "month": month_names, "Orders (k)": np.round(_walk(51, 12, 50.0, 2.4, 1.2), 1)})
    trend_part = {"draw_function": "line", "part": "trend", "fields": {"x": "month", "y": "Orders (k)"}, "options": {}}
    rank = pd.DataFrame({"part": "rank", "region": _REGIONS, "Sales (USD k)": _SALES})
    rank_part = {"draw_function": "bar", "part": "rank", "fields": {"category": "region", "value": "Sales (USD k)"},
                 "options": {"sort": "desc", "value_decimals": 0}}
    if "zoom_panel" in slots:                                                  # CH-0136 the last months, enlarged
        flat = trend.assign(**{"Orders (k)": [50.0, 50.4, 50.1, 50.6, 50.3, 50.9, 51.2, 50.8, 62.0, 63.5, 61.8, 64.2]})
        zoom = flat.iloc[:8].assign(part="zoom")
        parts = [dict(trend_part, options={"y_from_zero": True}, title="All months"),
                 dict(trend_part, part="zoom", options={"markers": True}, title="January to August, enlarged")]
        return pd.concat([flat, zoom], ignore_index=True), {"part": "part", "parts": parts}
    if "extension" in slots:                                                   # CH-0128 months, then the average
        months = pd.DataFrame({"part": "months", "month": ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                               "Sales (USD k)": [96.0, 104.0, 99.0, 112.0, 118.0, 131.0]})
        context = pd.DataFrame({"part": "context", "month": ["Average", "Market"], "Sales (USD k)": [110.0, 92.0]})
        look = {"orientation": "v", "value_decimals": 0}
        parts = [{"draw_function": "bar", "part": "months", "fields": {"category": "month", "value": "Sales (USD k)"}, "options": look},
                 {"draw_function": "bar", "part": "context", "fields": {"category": "month", "value": "Sales (USD k)"}, "options": look}]
        return pd.concat([months, context], ignore_index=True), {"part": "part", "parts": parts}
    if "table" in slots:                                                       # CH-0123 bars with a table under them
        bars = pd.DataFrame({"part": "chart", "region": _REGIONS, "Sales (USD k)": _SALES})
        cells = pd.DataFrame({"part": "table", "region": _REGIONS * 2,
                              "measure": ["Growth (%)"] * 5 + ["Orders"] * 5,
                              "value": [12.4, -3.1, 8.0, 1.5, 21.9, 18240.0, 11020.0, 9034.0, 6688.0, 5120.0]})
        parts = [{"draw_function": "bar", "part": "chart", "fields": {"category": "region", "value": "Sales (USD k)"},
                  "options": {"orientation": "v", "value_decimals": 0}},
                 {"draw_function": "table", "part": "table", "fields": {"row": "measure", "column": "region", "value": "value"},
                  "options": {}}]
        return pd.concat([bars, cells], ignore_index=True), {"part": "part", "parts": parts}
    if "kpi_tiles" in slots:                                                   # CH-0125, CH-0137 numbers over their trend
        revenue = [61.2, 63.0, 62.4, 65.1, 66.8, 66.1, 68.9, 70.2, 71.5, 70.8, 73.4, 75.9]
        renewal = [84.0, 84.6, 85.1, 84.9, 85.8, 86.0, 86.3, 86.1, 86.9, 87.0, 87.2, 87.4]
        tiles = pd.DataFrame({"part": "tiles", "month": month_names, "Net revenue (USD bn)": revenue, "Renewal rate (%)": renewal})
        parts = [{"draw_function": "kpi_tiles", "part": "tiles",
                  "fields": {"value": ["Net revenue (USD bn)", "Renewal rate (%)"]}, "options": {"tiles": 2}},
                 {"draw_function": "line", "part": "trend", "fields": {"x": "month", "y": "Net revenue (USD bn)"}, "options": {}}]
        return pd.concat([tiles, tiles.assign(part="trend")], ignore_index=True), {"part": "part", "parts": parts}
    if "choropleth" in slots:                                                  # CH-0132 made-up outlines as the boundary
        values = pd.DataFrame({"part": "map", "region": _REGIONS, "Sales (USD k)": _SALES})
        corners = {"Seoul": (2, 4), "Busan": (5, 0), "Incheon": (0, 4), "Daegu": (4, 2), "Daejeon": (2, 2)}
        outline = pd.DataFrame([{"part": "map", "boundary_region": name, "boundary_x": float(x + dx), "boundary_y": float(y + dy)}
                                for name, (x, y) in corners.items() for dx, dy in ((0, 0), (2, 0), (2, 2), (0, 2))])
        parts = [{"draw_function": "choropleth", "part": "map", "fields": {"region": "region", "value": "Sales (USD k)"},
                  "options": {"emphasis": ["Busan"], "value_decimals": 0}},
                 dict(rank_part, options={"sort": "desc", "value_decimals": 0, "emphasis": ["Busan"]})]
        return pd.concat([values, outline, rank], ignore_index=True), {"part": "part", "parts": parts}
    parts = [dict(trend_part, title="Orders per month"), dict(rank_part, title="Sales by region")]     # CH-0135
    return pd.concat([trend, rank], ignore_index=True), {"part": "part", "parts": parts}


def annotation_overlay(options):
    kind = options.get("kind", "summary_or_threshold_line")
    if kind == "period_shading_and_event_labels":                              # CH-0124
        data = pd.DataFrame({"month": MONTHS.strftime("%Y-%m"), "Orders (k)": [50.0, 52, 55, 61, 63, 58, 57, 59, 66, 70, 73, 78]})
        data["from"], data["to"], data["period"] = pd.Series(["2024-03"]), pd.Series(["2024-05"]), pd.Series(["Spring promotion"])
        data["note at"], data["note level"], data["note"] = pd.Series(["2024-09"]), pd.Series([66.0]), pd.Series(["New pricing starts"])
        base = {"draw_function": "line", "fields": {"x": "month", "y": "Orders (k)"}, "options": {}}
        return data, {"base": base, "span_start": "from", "span_end": "to", "span_label": "period",
                      "note_x": "note at", "note_y": "note level", "note_text": "note"}
    data = pd.DataFrame({"team": ["North", "South", "East", "West", "Central"], "Score": [62.0, 81.0, 74.0, 55.0, 90.0]})
    base = {"draw_function": "bar", "fields": {"category": "team", "value": "Score"}, "options": {"orientation": "v"}}
    if kind == "difference_or_growth_arrow":                                   # CH-0134: the difference is a column
        precision = options.get("value_decimals", 1)
        base["options"]["value_decimals"] = precision
        start, end = data.iloc[0], data.iloc[-1]
        delta = end.Score - start.Score
        data.loc[0, ["from", "to", "difference"]] = [
            start.team, end.team, f"{delta:+.{precision}f} ({delta / abs(start.Score):+.0%})"]
        return data, {"base": base, "arrow_from": "from", "arrow_to": "to", "arrow_label": "difference"}
    data["target"], data["target name"] = pd.Series([75.0]), pd.Series(["Target 75"])                 # CH-0131
    return data, {"base": base, "level": "target", "level_label": "target name"}


SAMPLES = {
    "line": line,
    "step_line": step_line,
    "area": area,
    "stacked_area": stacked_area,
    "line_band": line_band,
    "combo_bar_line": combo_bar_line,
    "calendar_heatmap": calendar_heatmap,
    "candlestick": candlestick,
    "gantt": gantt,
    "timeline": timeline,
    "waterfall": waterfall,
    "composite_layout": composite_layout,
    "annotation_overlay": annotation_overlay,
}
