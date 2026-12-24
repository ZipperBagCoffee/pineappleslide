"""Example data for the gallery: distribution, relation, hierarchy and map archetypes (ticket D001_T006).

    SAMPLES = {"<archetype>": function}
    function(options) -> (pandas.DataFrame, fields)

Each function gets a registry item's draw_options and returns data that suits them. Every number
is made up; random draws use a fixed seed, so the same options always give the same table.
What a chart spec would resolve by name (a reference line called "cutoff", a marked point) is a
column of the table, as the drawing functions expect. Map samples use an invented island of a
few straight-edged regions: no real boundary data is used.
"""

import numpy as np
import pandas as pd


def _rng(seed):
    return np.random.RandomState(seed)


def _named_levels(frame, names, values):
    """Add one constant column per named reference line; the level is evenly spread over `values`."""
    worded = [name for name in names or [] if isinstance(name, str) and name != "diagonal"]
    for index, name in enumerate(worded):
        level = float(np.quantile(values, (index + 1) / (len(worded) + 1)))
        frame[name] = pd.Series([round(level, 2)], index=frame.index[:1])
    return frame


# ---------------------------------------------------------------- distribution


def histogram(options):
    rng = _rng(11)
    if options.get("bin_width") == 0.05:                       # p-values of repeated A/A tests
        frame = pd.DataFrame({"p-value": np.round(rng.uniform(0, 1, 400), 4)})
        frame["uniform"] = pd.Series([20.0])
        return frame, {"value": "p-value"}
    two = options.get("mirrored") or options.get("overlay_groups") or options.get("stack") == "stacked"
    if two:
        frame = pd.DataFrame({
            "Score": np.round(np.concatenate([rng.normal(52, 9, 300), rng.normal(64, 8, 260)]), 1),
            "Group": ["Baseline"] * 300 + ["Current"] * 260,
        })
        fields = {"value": "Score", "group": "Group"}
    else:
        frame = pd.DataFrame({"Delivery time (days)": np.round(rng.normal(5.0, 1.2, 240), 2)})
        fields = {"value": "Delivery time (days)"}
    values = frame[fields["value"]].to_numpy()
    _named_levels(frame, options.get("x_reference_lines"), values)
    if options.get("stats_box"):
        frame["note"] = pd.Series(["Cp 1.33", "Cpk 1.21", "n 240"])
        fields["note"] = "note"
    return frame, fields


def density(options):
    rng = _rng(12)
    if options.get("bundle") == "predictive_draws":
        observed = pd.DataFrame({"Weekly orders": np.round(rng.normal(100, 12, 150), 1), "Source": "Observed",
                                 "Draw": "observed"})
        draws = [pd.DataFrame({"Weekly orders": np.round(rng.normal(100 + rng.normal(0, 2), 12, 150), 1),
                               "Source": "Model draws", "Draw": "draw %02d" % index}) for index in range(15)]
        return pd.concat([observed] + draws, ignore_index=True), {"value": "Weekly orders", "group": "Source",
                                                                  "draw": "Draw"}
    if options.get("shade_overlap"):
        frame = pd.DataFrame({"Stress (MPa)": np.round(rng.normal(310, 22, 300), 1),
                              "Strength (MPa)": np.round(rng.normal(390, 26, 300), 1)})
        return frame, {"value": ["Stress (MPa)", "Strength (MPa)"]}
    if options.get("overlay_groups"):
        frame = pd.DataFrame({
            "Conversion rate (%)": np.round(np.concatenate([rng.normal(3.2, 0.9, 400), rng.normal(3.8, 0.35, 400)]), 3),
            "Belief": ["Prior"] * 400 + ["Posterior"] * 400,
        })
        return frame, {"value": "Conversion rate (%)", "group": "Belief"}
    return pd.DataFrame({"Session length (min)": np.round(rng.gamma(4.0, 2.5, 400), 2)}), {
        "value": "Session length (min)"}


def box(options):
    rng = _rng(13)
    size = 400 if options.get("kind") == "letter_value" else 60
    names = ["Checkout", "Search", "Cart", "Login"]
    centres = [220, 180, 260, 150]
    frame = pd.DataFrame({
        "Service": np.repeat(names, size),
        "Response time (ms)": np.round(np.concatenate([rng.lognormal(np.log(c), 0.28, size) for c in centres]), 1),
    })
    return frame, {"group": "Service", "value": "Response time (ms)"}


def strip(options):
    rng = _rng(14)
    layout = options.get("layout", "strip")
    if options.get("paired_lines"):
        models, folds = ["Baseline", "Boosted trees", "Neural net"], ["Fold %d" % index for index in range(1, 6)]
        lift = {"Baseline": 0.0, "Boosted trees": 0.035, "Neural net": 0.028}
        base = 0.80 + rng.normal(0, 0.012, len(folds))
        rows = [(model, fold, round(float(base[index] + lift[model] + rng.normal(0, 0.004)), 3))
                for model in models for index, fold in enumerate(folds)]
        frame = pd.DataFrame(rows, columns=["Model", "Fold", "AUC"])
        return frame, {"group": "Model", "unit": "Fold", "value": "AUC"}
    if layout == "stacked":
        if options.get("transform") == "quantiles":
            values = np.round(np.quantile(rng.gamma(6.0, 2.0, 5000), (np.arange(50) + 0.5) / 50), 1)
            return pd.DataFrame({"Arrival delay (min)": values}), {"value": "Arrival delay (min)"}
        return pd.DataFrame({"Defects per lot": rng.poisson(4.0, 70)}), {"value": "Defects per lot"}
    size = {"swarm": 70, "density_jitter": 150}.get(layout, 40)
    names = ["North", "Central", "South"]
    frame = pd.DataFrame({
        "Region": np.repeat(names, size),
        "Store": ["Store %03d" % index for index in range(3 * size)],
        "Basket value ($)": np.round(np.concatenate([rng.normal(c, 6.5, size) for c in (48, 55, 43)]), 1),
    })
    return frame, {"group": "Region", "value": "Basket value ($)", "unit": "Store"}


def interval_plot(options):
    rng = _rng(15)
    kind = "95% confidence interval"
    vertical = options.get("orientation") == "v"
    if vertical and options.get("connect"):                    # mean trajectory of two arms over visits
        weeks = [0, 2, 4, 8, 12, 16]
        rows = []
        for arm, slope in (("Treatment", -0.9), ("Placebo", -0.3)):
            for week in weeks:
                mean = 24.0 + slope * week + rng.normal(0, 0.3)
                rows.append((week, arm, round(mean, 1), round(mean - 1.6, 1), round(mean + 1.6, 1), 120 - week))
        frame = pd.DataFrame(rows, columns=["Week", "Arm", "Mean score", "Lower", "Upper", "n"])
        means = frame.pivot(index="Week", columns="Arm", values="Mean score")
        frame["Treatment minus Placebo"] = frame.Week.map(means.Treatment - means.Placebo).round(1)
        frame["Interval"] = pd.Series([kind])
        return frame, {"category": "Week", "series": "Arm", "estimate": "Mean score", "lower": "Lower",
                       "upper": "Upper", "n": "n", "interval_label": "Interval"}
    if vertical:                                               # event study: periods around a change
        periods = list(range(-5, 6))
        effect = [0.1, -0.2, 0.0, 0.2, -0.1, 0.0, 1.1, 1.6, 1.9, 2.1, 2.0]
        frame = pd.DataFrame({"Months from launch": periods, "Effect": effect})
        frame["Lower"], frame["Upper"] = frame["Effect"] - 0.6, frame["Effect"] + 0.6
        frame["treatment"] = pd.Series([-0.5])
        frame["Interval"] = pd.Series([kind])
        return frame, {"category": "Months from launch", "estimate": "Effect", "lower": "Lower", "upper": "Upper",
                       "interval_label": "Interval"}
    if options.get("category_labels") is False:                # many units, sorted
        effect = np.round(np.sort(rng.normal(1.2, 1.5, 120))[::-1], 2)
        frame = pd.DataFrame({"Customer": ["C%03d" % index for index in range(120)], "Effect": effect})
        frame["Lower"], frame["Upper"] = frame["Effect"] - 1.1, frame["Effect"] + 1.1
        frame["Interval"] = pd.Series([kind])
        return frame, {"category": "Customer", "estimate": "Effect", "lower": "Lower", "upper": "Upper",
                       "interval_label": "Interval"}
    if options.get("mark") == "bar":                           # ranges
        frame = pd.DataFrame({
            "Method": ["Discounted cash flow", "Trading multiples", "Past deals", "52-week range"],
            "Low ($)": [41.0, 38.5, 44.0, 33.0], "High ($)": [58.0, 52.0, 61.5, 55.0],
            "Midpoint ($)": [49.5, 45.0, 52.0, 46.0],
        })
        return frame, {"category": "Method", "lower": "Low ($)", "upper": "High ($)", "estimate": "Midpoint ($)"}
    ratio = bool(options.get("log_axis_for_ratios"))
    names = ["Age under 40", "Age 40 to 64", "Age 65 and over", "Women", "Men", "New customers"]
    if ratio:
        estimate = np.array([0.72, 0.81, 0.95, 0.78, 0.86, 0.64])
        lower, upper = estimate / 1.22, estimate * 1.22
    else:
        estimate = np.array([2.4, 1.1, -0.3, 1.8, 0.9, 3.1])
        lower, upper = estimate - 1.2, estimate + 1.2
    frame = pd.DataFrame({"Segment": names, "Estimate": estimate, "Lower": np.round(lower, 2),
                          "Upper": np.round(upper, 2), "n": [420, 610, 380, 730, 680, 240]})
    fields = {"category": "Segment", "estimate": "Estimate", "lower": "Lower", "upper": "Upper"}
    if options.get("graded"):
        for share, half in (("50", 0.4), ("80", 0.8), ("95", 1.2)):
            frame["Lower " + share], frame["Upper " + share] = estimate - half, estimate + half
        fields["lower"] = ["Lower 50", "Lower 80", "Lower 95"]
        fields["upper"] = ["Upper 50", "Upper 80", "Upper 95"]
        frame["Interval"] = pd.Series(["50% interval", "80% interval", "95% interval"])
    else:
        frame["Interval"] = pd.Series([kind])
    fields["interval_label"] = "Interval"
    if options.get("text_columns") or any(name == "overall" for name in options.get("reference_lines") or []):
        fields["n"] = "n"
    if options.get("color_by") == "significance":
        frame["Metric type"] = ["Revenue", "Revenue", "Revenue", "Engagement", "Engagement", "Engagement"]
        frame["Control"] = [41.2, 38.0, 35.5, 12.4, 11.9, 9.8]
        fields.update(section="Metric type", text="Control")
    if options.get("overall_row") or options.get("pooled_diamond"):
        pooled = {"Segment": "Overall", "Estimate": 0.8 if ratio else 1.5, "Lower": 0.72 if ratio else 1.0,
                  "Upper": 0.89 if ratio else 2.0, "n": 3060, "Overall": True}
        frame = pd.concat([frame, pd.DataFrame([pooled])], ignore_index=True)
        frame["Weight"] = frame["n"] / frame["n"].iloc[:-1].sum()
        fields["overall"] = "Overall"
        if options.get("pooled_diamond"):
            fields["weight"] = "Weight"
    return _named_levels(frame, options.get("reference_lines"), frame["Estimate"].to_numpy()), fields


def pareto(options):
    if options.get("sort") == "none":                          # components in their own order
        frame = pd.DataFrame({"Component": ["PC%d" % index for index in range(1, 9)],
                              "Explained variance (%)": [38.0, 21.0, 13.0, 9.0, 7.0, 5.0, 4.0, 3.0]})
        return frame, {"category": "Component", "value": "Explained variance (%)"}
    frame = pd.DataFrame({
        "Defect": ["Scratch", "Misalignment", "Wrong label", "Dent", "Missing part", "Stain", "Loose screw", "Other"],
        "Count": [182, 121, 77, 49, 30, 21, 12, 8],
    })
    return frame, {"category": "Defect", "value": "Count"}


# ---------------------------------------------------------------- relation


def scatter(options):
    if options.get("ellipse"):
        # Bivariate normal covariance contour, default level from methods/limits.yaml.
        data = pd.DataFrame({"Distance": [3, 4, 5, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                             "Duration": [6, 9, 8, 7, 10, 9, 13, 11, 14, 12, 13, 17],
                             "center_x": 7, "center_y": 10.75, "width": 20.8948923,
                             "height": 4.63445511, "angle": 47.1445766644, "interval_level": .95})
        return data, {"x": "Distance", "y": "Duration"}
    rng = _rng(21)
    refs = [name for name in (options.get("reference_lines") or []) + (options.get("x_reference_lines") or [])
            if isinstance(name, str) and name != "diagonal"]
    if options.get("connect"):                                 # a path through the years
        years = list(range(2015, 2027))
        frame = pd.DataFrame({"Year": years,
                              "Unemployment (%)": [5.3, 4.9, 4.4, 3.9, 3.7, 8.1, 5.4, 3.6, 3.6, 4.0, 4.2, 4.4],
                              "Inflation (%)": [0.1, 1.3, 2.1, 2.4, 1.8, 1.2, 4.7, 8.0, 4.1, 2.9, 2.7, 2.4]})
        return frame, {"x": "Unemployment (%)", "y": "Inflation (%)", "order": "Year"}
    if options.get("funnel_limits"):                           # rates against the number of cases behind them
        cases = np.sort(rng.randint(40, 900, 30))
        overall = 0.12
        rate = np.clip(overall + rng.normal(0, 1, 30) * np.sqrt(overall * (1 - overall) / cases), 0.01, None)
        frame = pd.DataFrame({"Hospital": ["H%02d" % index for index in range(30)], "Cases": cases,
                              "Complication rate": np.round(rate, 4)})
        fields = {"x": "Cases", "y": "Complication rate", "label": "Hospital", "lower": [], "upper": []}
        for share, z in zip(options.get("limit_levels") or [95], (1.96, 3.09)):
            half = z * np.sqrt(overall * (1 - overall) / cases)
            frame["Lower %s" % share], frame["Upper %s" % share] = overall - half, overall + half
            fields["lower"].append("Lower %s" % share)
            fields["upper"].append("Upper %s" % share)
        return frame, fields
    if options.get("frontier_line"):                           # risk against return, with the efficient edge
        risk = np.round(rng.uniform(4, 22, 16), 1)
        gain = np.round(1.5 + 4.2 * np.sqrt(risk / 4.0) - rng.uniform(0, 4.5, 16), 1)
        frame = pd.DataFrame({"Portfolio": ["P%02d" % index for index in range(16)], "Risk (%)": risk,
                              "Return (%)": gain})
        ordered = frame.sort_values("Risk (%)")
        frame["Frontier"] = False
        frame.loc[ordered.index[ordered["Return (%)"] >= ordered["Return (%)"].cummax()], "Frontier"] = True
        for name, row in zip(options.get("mark_points") or [], (3, 9)):
            frame[name] = frame.index == row
        return frame, {"x": "Risk (%)", "y": "Return (%)", "label": "Portfolio", "frontier": "Frontier"}
    if options.get("quadrant_lines") and options.get("label_points") == "selected":
        data = pd.DataFrame({"Process": ["Weld", "Cut", "Mold", "Polish", "Drill", "Seal", "Plate", "Stamp"],
                             "Instability": [.08, .45, .31, .21, .22, .14, .36, .03],
                             "Capability": [1.54, .94, 1.25, 1.7, .96, 1.44, .72, .84],
                             "x split": .2, "y split": 1.0})
        data["Problem"] = (data.Instability >= data["x split"]) & (data.Capability < data["y split"])
        return data, dict(x="Instability", y="Capability", label="Process",
                          x_split="x split", y_split="y split", selected="Problem")
    if options.get("quadrant_lines") or options.get("median_lines") or options.get("transform") == "mds":
        names = ["Billing", "Search", "Checkout", "Returns", "Chat", "Delivery", "App speed", "Pricing", "Catalogue",
                 "Login", "Loyalty", "Reviews"]
        frame = pd.DataFrame({"Item": names, "Importance": np.round(rng.uniform(2.0, 4.8, 12), 2),
                              "Performance": np.round(rng.uniform(2.2, 4.7, 12), 2)})
        fields = {"x": "Importance", "y": "Performance", "label": "Item"}
        if options.get("quadrant_lines"):
            frame["x split"] = pd.Series([round(float(frame["Importance"].mean()), 2)])
            frame["y split"] = pd.Series([round(float(frame["Performance"].mean()), 2)])
            right, top = frame["Importance"] >= frame["x split"][0], frame["Performance"] >= frame["y split"][0]
            frame["Quadrant"] = np.select([right & top, right & ~top, ~right & top],
                                          ["Keep up", "Fix first", "Possible overkill"], "Low priority")
            fields.update(x_split="x split", y_split="y split", quadrant="Quadrant")
        return frame, fields
    if options.get("equal_axes") and options.get("mark_points"):       # received symbols around four ideal points
        ideal = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)], dtype=float)
        cloud = np.repeat(ideal, 60, axis=0) + rng.normal(0, 0.12, (240, 2))
        frame = pd.DataFrame(np.vstack([cloud, ideal]), columns=["In-phase", "Quadrature"]).round(3)
        frame[options["mark_points"][0]] = [False] * 240 + [True] * 4
        return frame, {"x": "In-phase", "y": "Quadrature"}
    if options.get("fit") == "logistic4":                      # response against dose on a log axis
        dose = np.repeat(10.0 ** np.arange(-2, 3.01, 0.5), 3)
        curve = 5 + 90 / (1 + (1.8 / dose) ** 1.1)
        frame = pd.DataFrame({"Dose (uM)": dose, "Response (%)": np.round(curve + rng.normal(0, 4, len(dose)), 1),
                              "Fit": np.round(curve, 2)})
        for name in options.get("mark_points") or []:
            frame[name] = frame.index == int(np.argmin(np.abs(dose - 1.8)))
        frame["Fit note"] = pd.Series(["Four-parameter logistic fit"])
        return frame, {"x": "Dose (uM)", "y": "Response (%)", "fit": "Fit", "fit_label": "Fit note"}

    count = 3000 if options.get("rasterize_points") else 150 if options.get("marginals", "none") != "none" else 60
    if options.get("group_means"):
        x = np.repeat([2.0, 4.0, 6.0, 8.0, 10.0], 8)
        y = 0.05 - 0.012 * x + rng.normal(0, 0.05, len(x))
        count = len(x)
    elif options.get("x_scale") == "log":
        x = np.round(10 ** rng.uniform(3, 6.5, count), 0)
        y = 900 * x ** -0.11 * np.exp(rng.normal(0, 0.05, count))
    else:
        x = rng.uniform(10, 90, count)
        y = 20 + 0.8 * x + rng.normal(0, 9, count)
    x_name, y_name = ("PC1 (41.2% of variance)", "PC2 (18.6% of variance)") \
        if options.get("axis_label_suffix", "none") != "none" else ("Ad spend ($k)", "Sales ($k)")
    frame = pd.DataFrame({x_name: np.round(x, 3), y_name: np.round(y, 3)})
    fields = {"x": x_name, "y": y_name}
    if count <= 60:
        frame["Store"] = ["Store %02d" % index for index in range(count)]
        fields["label"] = "Store"
    log_x, log_y = options.get("x_scale") == "log", options.get("y_scale") == "log"
    fx, fy = (np.log10(x) if log_x else x), (np.log10(y) if log_y else y)
    slope, start = np.polyfit(fx, fy, 1)
    line = slope * fx + start
    if options.get("fit", "none") != "none":
        frame["Fit"] = np.round(10 ** line if log_y else line, 4)
        frame["Fit note"] = pd.Series(["Least-squares line, R-squared %.2f" % np.corrcoef(fx, fy)[0, 1] ** 2])
        fields.update(fit="Fit", fit_label="Fit note")
    if options.get("smoother"):
        ordered = np.argsort(x)
        smooth = pd.Series(y[ordered]).rolling(max(5, count // 8), center=True, min_periods=3).mean().to_numpy()
        frame["Smooth"] = pd.Series(np.round(smooth, 4), index=ordered)
        fields["smooth"] = "Smooth"
    if options.get("band", "none") != "none":
        half = 1.96 * (fy - line).std() * np.sqrt(1.0 / count + (fx - fx.mean()) ** 2 / ((fx - fx.mean()) ** 2).sum())
        frame["Lower"], frame["Upper"] = np.round(line - half, 4), np.round(line + half, 4)
        frame["Band"] = pd.Series(["95% confidence band of the line"])
        fields.update(lower="Lower", upper="Upper", band_label="Band")
        if log_x:
            frame["Run-out"] = x > 2e6
            fields["flag"] = "Run-out"
    if options.get("facet_by_group") or options.get("axis_label_suffix", "none") != "none" \
            or options.get("ellipse") or (options.get("axis_ticks") is False and not options.get("label_points")):
        frame["Group"] = np.where(np.arange(count) % 2 == 0, "Treatment", "Control") if options.get("facet_by_group") \
            else np.array(["Cluster A", "Cluster B", "Cluster C"])[(np.arange(count) * 7) % 3]
        fields["group"] = "Group"
    if options.get("axis_label_suffix", "none") != "none":
        frame["Batch"] = np.where(np.arange(count) % 3 == 0, "Batch 2", "Batch 1")
        fields["shape"] = "Batch"
    if options.get("rug"):
        frame["Tenure (years)"] = np.round(rng.uniform(0, 12, count), 1)
        fields["color"] = "Tenure (years)"
    low, high = float(np.min(y)), float(np.max(y))
    for index, name in enumerate(refs):
        over_x = name in (options.get("x_reference_lines") or [])
        span = (float(np.min(x)), float(np.max(x))) if over_x else (low, high)
        frame[name] = pd.Series([round(span[0] + (span[1] - span[0]) * (index + 1) / (len(refs) + 1), 2)])
    return frame, fields


def bubble(options):
    rng = _rng(22)
    names = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu"]
    frame = pd.DataFrame({
        "Product": names,
        "Growth (%)": np.round(rng.uniform(-4, 22, 12), 1),
        "Margin (%)": np.round(rng.uniform(5, 42, 12), 1),
        "Revenue ($M)": np.round(rng.uniform(4, 120, 12), 1),
        "Line": np.array(["Hardware", "Software", "Services"])[np.arange(12) % 3],
    })
    fields = {"x": "Growth (%)", "y": "Margin (%)", "size": "Revenue ($M)", "label": "Product", "group": "Line"}
    for index, name in enumerate(name for name in options.get("reference_lines") or [] if isinstance(name, str)):
        frame[name] = pd.Series([12.0 + 14 * index, 34.0])
    return frame, fields


def heatmap(options):
    rng = _rng(23)
    transform, palette = options.get("transform"), options.get("palette", "sequential")
    if transform == "correlation" or options.get("triangle", "full") != "full":
        names = ["Price", "Ad spend", "Visits", "Orders", "Returns", "Rating"]
        mixed = rng.normal(0, 1, (300, 6)) + rng.normal(0, 1, (300, 1)) * [0.2, 0.9, 1.1, 1.2, -0.6, 0.4]
        matrix = np.corrcoef(mixed, rowvar=False)
        rows = [(a, b, round(float(matrix[i, j]), 2)) for i, a in enumerate(names) for j, b in enumerate(names)]
        return pd.DataFrame(rows, columns=["Measure", "Other measure", "Correlation"]), {
            "row": "Measure", "column": "Other measure", "value": "Correlation"}
    if transform == "bin_2d":
        x, y = rng.normal(50, 12, 6000), rng.normal(30, 8, 6000)
        y = y + 0.4 * (x - 50)
        counts, xe, ye = np.histogram2d(x, y, bins=[np.arange(10, 95, 5), np.arange(0, 65, 5)])
        rows = [(float(ye[j] + 2.5), float(xe[i] + 2.5), int(counts[i, j]))
                for i in range(len(xe) - 1) for j in range(len(ye) - 1)]
        return pd.DataFrame(rows, columns=["Basket size", "Age", "Customers"]), {
            "row": "Basket size", "column": "Age", "value": "Customers"}
    if palette == "categorical":                               # pass or fail over two settings
        rows = [(v, f, "Pass" if f <= 60 + 55 * (v - 0.8) else "Fail") for v in np.round(np.arange(0.8, 1.31, 0.05), 2)
                for f in range(50, 105, 5)]
        frame = pd.DataFrame(rows, columns=["Voltage (V)", "Frequency (MHz)", "Result"])
        for name in options.get("mark_points") or []:
            frame[name] = (frame["Voltage (V)"] == 1.1) & (frame["Frequency (MHz)"] == 70)
        return frame, {"row": "Voltage (V)", "column": "Frequency (MHz)", "value": "Result"}
    if palette == "binary":
        if transform == "recurrence_matrix":
            steps = np.arange(40)
            signal = np.sin(steps / 3.0)
            epsilon = 0.25
            rows = [(int(a), int(b), "Close" if abs(signal[a] - signal[b]) < epsilon else "Apart")
                    for a in steps for b in steps]
            frame = pd.DataFrame(rows, columns=["Time step", "Other time step", "State"])
            frame["Epsilon"] = epsilon
            return frame, {
                "row": "Time step", "column": "Other time step", "value": "State"}
        columns = ["Age", "Income", "Tenure", "Region", "Channel", "Score"]
        rows = [("Row %02d" % r, c, "Missing" if rng.uniform() < (0.35 if c == "Income" else 0.08) else "Present")
                for r in range(1, 25) for c in columns]
        return pd.DataFrame(rows, columns=["Record", "Field", "State"]), {"row": "Record", "column": "Field",
                                                                           "value": "State"}
    if options.get("color_bins", "none") != "none":
        names = ["Plan A", "Plan B", "Plan C", "Plan D", "Plan E"]
        bands = ["p < 0.001", "p < 0.01", "p < 0.05", "Not significant"]
        rows = [(a, b, bands[(i * 3 + j * 2) % 4]) for i, a in enumerate(names) for j, b in enumerate(names) if i != j]
        return pd.DataFrame(rows, columns=["Group", "Compared with", "Adjusted p"]), {
            "row": "Group", "column": "Compared with", "value": "Adjusted p"}
    if transform == "abc_xyz_classes":
        share = [41.0, 18.5, 9.2, 12.4, 7.1, 3.6, 4.0, 2.7, 1.5]
        items = [22, 31, 18, 64, 80, 55, 190, 240, 310]
        rows = [(a, x, share[i * 3 + j], items[i * 3 + j]) for i, a in enumerate("ABC") for j, x in enumerate("XYZ")]
        return pd.DataFrame(rows, columns=["Value class", "Variability class", "Value share (%)", "Items"]), {
            "row": "Value class", "column": "Variability class", "value": "Value share (%)", "annotation": "Items"}
    if options.get("highlight_diagonal") or options.get("square") or options.get("same_order") \
            or options.get("order") == "cluster" or transform == "crosstab_count":
        names = ["AAA", "AA", "A", "BBB", "BB", "B"] if options.get("highlight_diagonal") else \
            ["North", "East", "South", "West", "Centre"]
        rows = []
        for i, a in enumerate(names):
            weights = np.array([max(0.02, 0.8 - 0.35 * abs(i - j)) + rng.uniform(0, 0.05) for j in range(len(names))])
            for b, weight in zip(names, 100 * weights / weights.sum()):
                rows.append((a, b, round(float(weight), 1)))
        return pd.DataFrame(rows, columns=["From", "To", "Share (%)"]), {"row": "From", "column": "To",
                                                                        "value": "Share (%)"}
    if options.get("total_column"):
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        rows = []
        for year in (2023, 2024, 2025, 2026):
            monthly = np.round(rng.normal(0.8, 3.0, 12), 1)
            total = round(float((np.prod(1 + monthly / 100.0) - 1) * 100), 1)
            rows += [(str(year), month, value, total) for month, value in zip(months, monthly)]
        return pd.DataFrame(rows, columns=["Year", "Month", "Return (%)", "Year total"]), {
            "row": "Year", "column": "Month", "value": "Return (%)", "total": "Year total"}
    rows_n, columns_n = ["Onboarding", "Support", "Pricing", "Product", "Delivery", "Billing"], \
        ["Sales", "Finance", "Legal", "IT", "Ops", "HR", "R&D", "Design"]
    centre = 3.6
    rows = [(a, b, round(float(np.clip(centre + rng.normal(0, 0.55), 1, 5)), 2), int(rng.randint(4, 60)))
            for a in rows_n for b in columns_n]
    frame = pd.DataFrame(rows, columns=["Topic", "Team", "Score", "Answers"])
    fields = {"row": "Topic", "column": "Team", "value": "Score"}
    if isinstance(options.get("center"), str):
        frame[options["center"]] = pd.Series([round(float(frame["Score"].mean()), 2)])
    if options.get("mask_small_n"):
        frame["min_n"] = pd.Series([10])
        fields["n"] = "Answers"
    if options.get("top_line"):
        frame["Mean prediction"] = frame.groupby("Team")["Score"].transform("mean").round(2)
        fields["top"] = "Mean prediction"
    for name in options.get("mark_points") or []:
        frame[name] = frame["Team"].isin(["Sales", "Design"]) & frame["Topic"].isin(["Onboarding", "Billing"])
    if options.get("annotate") and "annotation" not in fields and not options.get("mask_small_n") \
            and palette == "sequential" and not options.get("center"):
        fields["annotation"] = "Answers"
    return frame, fields


# ---------------------------------------------------------------- hierarchy


def _business():
    rows = [("Devices", "Phones", 420.0), ("Devices", "Tablets", 180.0), ("Devices", "Wearables", 95.0),
            ("Devices", "Accessories", 40.0), ("Services", "Cloud", 310.0), ("Services", "Support", 120.0),
            ("Services", "Payments", 75.0), ("Media", "Video", 150.0), ("Media", "Music", 85.0),
            ("Media", "Games", 60.0), ("Media", "Books", 15.0)]
    return pd.DataFrame(rows, columns=["Unit", "Product", "Revenue ($M)"])


def treemap(options):
    return _business(), {"level": ["Unit", "Product"], "value": "Revenue ($M)"}


def sunburst(options):
    return _business(), {"level": ["Unit", "Product"], "value": "Revenue ($M)"}


def tree(options):
    node = options.get("node", "point")
    if node == "metric_box":                                   # a measure broken into its drivers
        rows = [("Profit", None, 84.0, 70.0, None), ("Revenue", "Profit", 420.0, 390.0, None),
                ("Cost", "Profit", 336.0, 320.0, "-"), ("Price", "Revenue", 21.0, 20.0, None),
                ("Volume", "Revenue", 20.0, 19.5, "x"), ("Fixed cost", "Cost", 120.0, 118.0, None),
                ("Variable cost", "Cost", 216.0, 202.0, "+")]
        frame = pd.DataFrame(rows, columns=["Measure", "Part of", "Actual", "Plan", "Sign"])
        return frame, {"child": "Measure", "parent": "Part of", "value": "Actual", "reference": "Plan",
                       "operator": "Sign"}
    if node == "box":
        rows = [("Maria Chen", None, "Chief executive", 6), ("Omar Haddad", "Maria Chen", "Finance", 14),
                ("Lena Fischer", "Maria Chen", "Product", 42), ("Raj Patel", "Maria Chen", "Sales", 65),
                ("Ana Souza", "Lena Fischer", "Design", 9), ("Tom Berg", "Lena Fischer", "Engineering", 28),
                ("Yuki Sato", "Raj Patel", "Field sales", 40), ("Sam Okoro", "Raj Patel", "Partners", 18)]
        frame = pd.DataFrame(rows, columns=["Person", "Reports to", "Area", "Headcount"])
        return frame, {"child": "Person", "parent": "Reports to", "attribute": ["Area"], "value": "Headcount"}
    rows = [("Animals", None), ("Mammals", "Animals"), ("Birds", "Animals"), ("Fish", "Animals"),
            ("Dogs", "Mammals"), ("Cats", "Mammals"), ("Whales", "Mammals"), ("Owls", "Birds"),
            ("Ducks", "Birds"), ("Sharks", "Fish"), ("Salmon", "Fish")]
    return pd.DataFrame(rows, columns=["Group", "Belongs to"]), {"child": "Group", "parent": "Belongs to"}


# ---------------------------------------------------------------- maps


def _island():
    """An invented island of six straight-edged regions, as a boundary table (not real geography)."""
    regions = {
        "Northfold": [(0, 10), (2, 18), (9, 20), (11, 11)],
        "Highmoor": [(9, 20), (19, 19), (20, 11), (11, 11)],
        "Eastmere": [(19, 19), (27, 17), (30, 10), (20, 11)],
        "Westvale": [(0, 10), (11, 11), (10, 3), (3, 1)],
        "Midlow": [(11, 11), (20, 11), (21, 2), (10, 3)],
        "Southbay": [(20, 11), (30, 10), (28, 3), (21, 2)],
    }
    rows = [(name, float(x), float(y)) for name, corners in regions.items() for x, y in corners]
    return pd.DataFrame(rows, columns=["boundary_region", "boundary_x", "boundary_y"])


def _on_island(frame):
    return pd.concat([frame, _island()], ignore_index=True)


def choropleth(options):
    if options.get("geometry") == "tile_grid":
        rows = [("NF", 0, 0, 12.4), ("HM", 1, 0, 9.1), ("EM", 2, 0, 15.8), ("WV", 0, 1, 7.3), ("ML", 1, 1, 11.0),
                ("SB", 2, 1, 18.2), ("CP", 3, 1, 6.4), ("IS", 1, 2, 13.5)]
        frame = pd.DataFrame(rows, columns=["Region", "tile_x", "tile_y", "Churn rate (%)"])
        return frame, {"region": "Region", "value": "Churn rate (%)"}
    if options.get("palette") == "categorical":
        frame = pd.DataFrame({"Region": ["Northfold", "Highmoor", "Eastmere", "Westvale", "Midlow", "Southbay"],
                              "Value": [4., 8., 7., -5., -5., -9.],
                              "Significant": [True, True, True, True, False, True]})
        # The six synthetic polygons share edges on a 2 by 3 grid.
        z = (frame.Value - frame.Value.mean()).to_numpy()
        rc = np.array(np.unravel_index(np.arange(len(z)), (2, 3))).T
        neighbours = np.abs(rc[:, None] - rc).sum(axis=2) == 1
        lag = (neighbours @ z) / neighbours.sum(axis=1)
        frame["Spatial lag"] = lag
        frame.loc[0, "Moran I"] = z @ lag / (z @ z)
        frame["Cluster"] = [
            ("High" if value > 0 else "Low") + "-" + ("High" if local > 0 else "Low")
            if significant else "Not significant"
            for value, local, significant in zip(z, lag, frame.Significant)]
        return _on_island(frame), {"region": "Region", "value": "Cluster"}
    frame = pd.DataFrame({"Region": ["Northfold", "Highmoor", "Eastmere", "Westvale", "Midlow"],
                          "Churn rate (%)": [12.4, 9.1, 15.8, 7.3, 11.0]})
    return _on_island(frame), {"region": "Region", "value": "Churn rate (%)"}


def symbol_map(options):
    rng = _rng(31)
    symbol = options.get("symbol", "circle")
    names = ["Northfold", "Highmoor", "Eastmere", "Westvale", "Midlow", "Southbay"]
    if symbol == "mini_chart":
        frame = pd.DataFrame({"Region": names, "2024": [12.0, 30.0, 18.0, 9.0, 25.0, 14.0],
                              "2025": [15.0, 28.0, 22.0, 11.0, 27.0, 13.0], "2026": [19.0, 27.0, 26.0, 12.0, 31.0, 16.0]})
        return _on_island(frame), {"location": "Region", "value": ["2024", "2025", "2026"]}
    if symbol == "circle" and options.get("sized") is False:
        spots = [(4, 13), (7, 17), (13, 16), (17, 13), (23, 15), (26, 12), (5, 6), (8, 4), (14, 8), (17, 5),
                 (24, 8), (26, 5), (12, 13), (20, 16)]
        frame = pd.DataFrame(spots, columns=["Longitude", "Latitude"])
        frame["Kind"] = np.array(["Store", "Warehouse"])[(np.arange(len(spots)) % 4 == 0).astype(int)]
        frame["Site"] = ["Site %02d" % index for index in range(1, len(spots) + 1)]
        return _on_island(frame), {"longitude": "Longitude", "latitude": "Latitude", "group": "Kind", "label": "Site"}
    frame = pd.DataFrame({"Region": names, "Customers": [5200, 12800, 3100, 7400, 9600, 1800]})
    return _on_island(frame), {"location": "Region", "value": "Customers"}


def flow_map(options):
    rows = [("Highmoor", "Northfold", 420), ("Highmoor", "Midlow", 380), ("Midlow", "Southbay", 260),
            ("Westvale", "Midlow", 150), ("Eastmere", "Highmoor", 310), ("Southbay", "Eastmere", 90)]
    frame = pd.DataFrame(rows, columns=["From", "To", "Shipments"])
    return _on_island(frame), {"origin": "From", "destination": "To", "value": "Shipments"}


def surface_map(options):
    rng = _rng(32)
    if options.get("source") == "gridded_values":
        longitude, latitude = np.meshgrid(np.arange(0, 31, 2.0), np.arange(0, 21, 2.0))
        height = 12 + 8 * np.exp(-((longitude - 11) ** 2 + (latitude - 12) ** 2) / 60.0) \
            + 5 * np.exp(-((longitude - 24) ** 2 + (latitude - 7) ** 2) / 30.0)
        frame = pd.DataFrame({"Longitude": longitude.ravel(), "Latitude": latitude.ravel(),
                              "Temperature (C)": np.round(height.ravel(), 1)})
        return _on_island(frame), {"longitude": "Longitude", "latitude": "Latitude", "value": "Temperature (C)"}
    centres = np.array([(8, 14), (16, 7), (24, 12)], dtype=float)
    cloud = centres[rng.randint(0, 3, 3000)] + rng.normal(0, 2.2, (3000, 2))
    frame = pd.DataFrame(np.round(cloud, 2), columns=["Longitude", "Latitude"])
    return _on_island(frame), {"longitude": "Longitude", "latitude": "Latitude"}


SAMPLES = {
    "histogram": histogram,
    "density": density,
    "box": box,
    "strip": strip,
    "interval_plot": interval_plot,
    "pareto": pareto,
    "scatter": scatter,
    "bubble": bubble,
    "heatmap": heatmap,
    "treemap": treemap,
    "sunburst": sunburst,
    "tree": tree,
    "choropleth": choropleth,
    "symbol_map": symbol_map,
    "flow_map": flow_map,
    "surface_map": surface_map,
}
