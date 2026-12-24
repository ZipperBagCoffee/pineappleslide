"""Field-standard charts. All statistics, limits, signals and intervals come from the sheet.

For multi-table charts, concatenate analysis tables with a 'part' column containing
the table name. The column names within each part are those of implemented.yaml.
"""

import numpy as np
import pandas as pd

from ._base import archetype, format_number, limit_decimals, new_figure, series_colors, style_axes


def _dom_part(data, name, required=True):
    rows = data.loc[data["part"] == name]
    if required and rows.empty:
        raise ValueError("Missing analysis rows for " + name)
    return rows


def _dom_numbers(data, column):
    values = data[column].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Missing or non-finite value in " + column)
    return values


def _dom_one(data, column):
    values = data[column].dropna().unique()
    if len(values) != 1:
        raise ValueError("Expected one value for " + column)
    return values[0]


def _dom_label(value):
    if isinstance(value, (float, int, np.number)):
        return format_number(value, 0 if float(value).is_integer() else 2)
    return str(value).replace("_", " ")


def _dom_ticks(ax, labels, style):
    # Budget one text line per tick, using the theme's minimum size in slide pixels.
    width = max(map(len, labels)) * style["font_size_min_pt"] * 96 / 72
    count = max(2, int(ax.get_position().width * style["width_px"] / width))
    ticks = np.linspace(0, len(labels) - 1, min(len(labels), count)).round().astype(int)
    ax.set_xticks(ticks, [labels[i] for i in ticks])


def _dom_panels(style, heights):
    fig = new_figure(style)
    axes = np.atleast_1d(fig.subplots(len(heights), sharex=True, height_ratios=heights))
    for ax in axes:
        style_axes(ax, style)
        ax.margins(y=0.14, x=0.035)
    return fig, axes


DOM_PANEL_NAMES = {
    "xbar_r": ("xbar", "r"), "xbar_s": ("xbar", "s"),
    "i_mr": ("individuals", "moving_range"), "cusum": ("upper_cusum", "lower_cusum"),
    **{name: (name,) for name in ("p", "np", "c", "u", "laney", "ewma", "hotelling_t2", "run")},
}
DOM_AXIS_NAMES = {
    "xbar": "Xbar", "individuals": "Individuals", "moving_range": "Moving\nrange",
    "upper_cusum": "Upper\nCUSUM", "lower_cusum": "Lower\nCUSUM",
    "hotelling_t2": "Hotelling\nT²", "run": "Value", "laney": "Laney p′",
}


def _dom_control_values(data, fields, kind, key):
    if kind in ("p", "np", "c", "u", "laney"):
        count = _dom_numbers(data, fields["count"])
        if kind == "c" or (kind == "laney" and "size" not in fields):
            return count
        size = _dom_numbers(data, fields["size"])
        if (size <= 0).any():
            raise ValueError("Expected positive subgroup sizes")
        return count if kind == "np" else count / size
    if key == DOM_PANEL_NAMES[kind][0]:
        return _dom_numbers(data, fields["value"])
    column = {"r": "range"}.get(key, key)
    values = data[fields.get("value2", fields.get(column, column))].to_numpy(dtype=float)
    # A moving range has no predecessor at the first observation.
    if not np.isfinite(values[int(key == "moving_range"):]).all():
        raise ValueError("Missing or non-finite value in " + column)
    return values


def _dom_control_lines(ax, data, fields, key, x, options, style):
    limits = options.get("limits", "both")
    center = options.get("center", "mean")
    colours = style["colors"]
    guides = {}
    if limits == "both":
        guides["LCL"] = key + "_lcl"
    if key == "run":
        guides[center.capitalize()] = key + "_" + center if key + "_" + center in data else key + "_cl"
    elif limits != "upper_only" or key + "_cl" in data:
        guides["CL"] = key + "_cl"
    if limits != "none":
        guides["UCL"] = key + "_ucl"
    levels = {}
    for label, name in guides.items():
        values = _dom_numbers(data, fields.get(name, name))
        line = dict(color=colours["status"]["critical"] if label in ("UCL", "LCL") else colours["axis"],
                    linestyle="--" if label in ("UCL", "LCL") else "-", linewidth=1, label=label)
        if (options.get("stepped_limits") or key == "laney") and label in ("UCL", "LCL"):
            ax.step(x, values, where="mid", **line)
        elif options.get("time_varying_limits") and label in ("UCL", "LCL"):
            ax.plot(x, values, **line)
        elif np.all(values == values[0]):
            ax.axhline(values[0], **line)
        else:
            raise ValueError(f"Expected fixed {label} for {key}")
        levels[label] = values
    if "CL" in levels and limits == "both":
        if (levels["LCL"] > levels["CL"]).any() or (levels["CL"] > levels["UCL"]).any():
            raise ValueError("Expected LCL <= CL <= UCL for " + key)
    # Label the final limits on a changing chart. Collapsed one-sided
    # cumulative sums share a tick at the reset level.
    ticks = {}
    for name, values in levels.items():
        ticks.setdefault(values[-1], []).append(name)
    decimals = limit_decimals(ticks, options.get("value_decimals", 4))
    ax.set_yticks(list(ticks), ["/".join(names) + "  " + format_number(v, decimals)
                                for v, names in ticks.items()])


@archetype("control_chart")
def draw_control_chart(data, fields, options, style):
    """Panel statistics, control limits, decision parameters and alarms come from the sheet."""
    kind = options.get("kind", "xbar_r")
    if kind not in DOM_PANEL_NAMES:
        raise ValueError(f"Unsupported control kind {kind!r}")
    panels = DOM_PANEL_NAMES[kind]
    requested_panels = options.get("panels")
    if requested_panels is not None:
        if not isinstance(requested_panels, (list, tuple)) or (requested_panels and tuple(requested_panels) != panels):
            raise ValueError(f"Expected panels {panels} for {kind}")
    for flag in ("stepped_limits", "time_varying_limits"):
        if flag in options and not isinstance(options[flag], bool):
            raise ValueError(f"{flag} must be a boolean")
    if options.get("center", "mean") not in ("mean", "median"):
        raise ValueError("Expected center mean or median")
    if options.get("limits", "both") not in ("both", "upper_only", "none"):
        raise ValueError("Expected limits both, upper_only or none")
    groups = data[fields["subgroup"]]
    if groups.empty or groups.isna().any() or not groups.is_unique:
        raise ValueError("Expected one record per subgroup in process order")
    labels = [_dom_label(v) for v in groups]
    x = np.arange(len(labels))
    colors = style["colors"]
    alert = colors["status"]["critical"]
    words = options.get("words", {})
    fig, axes = _dom_panels(style, [1] * len(panels))
    for ax, key in zip(axes, panels):
        y = _dom_control_values(data, fields, kind, key)
        name = "Laney c′" if key == "laney" and "size" not in fields else DOM_AXIS_NAMES.get(
            key, key.upper() if key in ("s", "r", "ewma") else key)
        ax.grid(False)
        _dom_control_lines(ax, data, fields, key, x, options, style)
        ax.set_ylabel(name, rotation=0, ha="right", va="center", weight="bold")
        ax.plot(x, y, "o-", color=colors["accent"], markersize=4)
        # Align rule labels in a separate strip so adjacent excursions never hide each other.
        if kind == "run":
            ax.axhline(_dom_one(data, fields.get("target", "target")), color=alert, linestyle="--")
        extra = {"run": "event", "hotelling_t2": "contributor"}.get(kind)
        column = extra or key + "_signal"
        column = fields.get(column, column)
        if column not in data:
            continue
        signals = data[column].astype("string").fillna("").str.strip()
        bad = signals.ne("").to_numpy()
        if bad.any():
            ax.scatter(x[bad], y[bad], color=alert, marker="D", zorder=3)
            title = {"event": "Event", "contributor": "Driver"}.get(extra, words.get("rule", "Rule"))
            ax.text(0, 1.03, _dom_label(title), transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=style["font_size_min_pt"])
            for i in x[bad]:
                rules = ([_dom_label(signals.iloc[i])] if extra else
                         [format_number(float(rule), 0) for rule in signals.iloc[i].split(",")])
                ax.text(i, 1.03, "\n".join(rules), transform=ax.get_xaxis_transform(), ha="center",
                        va="bottom", fontsize=style["font_size_min_pt"], weight="bold")
    _dom_ticks(axes[-1], labels, style)
    if kind in ("xbar_r", "xbar_s"):
        size = _dom_one(data, fields.get("size", "n"))
        label = (_dom_label(words.get("basis", "Limits based on subgroups")) + " " + labels[0] + "–" +
                 labels[-1] + "     n = " + format_number(size, 0))
    else:
        label = _dom_label(fields["subgroup"]).capitalize()
        parameters = {"laney": [("Sigma-z", "sigma_z")], "ewma": [("Weight λ", "weight")],
                      "cusum": [("h", "h"), ("k", "k"), ("Target", "target")],
                      "run": [("Target", "target"), ("n", "n")]}
        for name, param in parameters.get(kind, []):
            label += "     " + name + " = " + _dom_label(_dom_one(data, fields.get(param, param)))
    axes[-1].set_xlabel(label)
    return fig


def _dom_risk_table(ax, risk, group, duration, groups, colors, words, style):
    columns = ("at_risk", "censored_cumulative", "events_cumulative")
    names = (words.get("risk", "At risk"), words.get("censored", "Censored"), words.get("events", "Events"))
    times = np.sort(risk[duration].unique())
    labels = []
    for index, name in enumerate(groups):
        rows = risk[risk[group] == name].sort_values(duration)
        if not np.array_equal(rows[duration], times):
            raise ValueError("Risk table needs one row per group at every risk time")
        for offset, (column, title) in enumerate(zip(columns, names)):
            labels.append((_dom_label(name) + "    " if not offset else "") + title)
            for time, count in zip(times, _dom_numbers(rows, column)):
                ax.text(time, index * len(columns) + offset, format_number(count, 0), ha="center", va="center",
                        weight="bold" if not offset else "normal", fontsize=style["font_size_min_pt"])
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    for label, color in zip(ax.get_yticklabels()[::len(columns)], colors):
        label.set_color(color)
        label.set_weight("bold")
    ax.set_xticks(times, [_dom_label(t) for t in times])
    ax.tick_params(length=0, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)


@archetype("km_curve")
def draw_km_curve(data, fields, options, style):
    """Step estimates, pointwise bounds and censor locations are independent analysis outputs.

    Optional hazard_ratios rows carry the term and Cox bounds. ci_level (fraction),
    test and time_unit are optional sheet metadata from the analysis and input spec.
    """
    function = options.get("function", "survival")
    estimators = {"survival": ("kaplan_meier",), "cumulative_incidence": ("one_minus_km", "aalen_johansen"),
                  "cumulative_hazard": ("nelson_aalen",)}
    if function not in estimators:
        raise ValueError(f"Unsupported step function {function!r}")
    estimator = options.get("estimator", estimators[function][0])
    if estimator not in estimators[function]:
        raise ValueError(f"Invalid estimator {estimator!r} for {function}")
    shade = options.get("shade_area_to")
    if shade and (shade != "tau" or function != "survival"):
        raise ValueError("RMST shading requires survival and shade_area_to='tau'")
    group, duration = fields.get("group"), fields["duration"]
    if estimator == "aalen_johansen" and not group:
        # The competing risks item declares no group role. Each cause is a separate curve.
        group = "event_type" if "event_type" in data else "group"
    if not group:
        group = "_dom_group"
        data = data.assign(_dom_group=options.get("words", {}).get("all", "All"))
    if "part" not in data:
        data = data.assign(part="km_curve")
    curve = _dom_part(data, "km_curve")
    groups = curve[group].unique()
    if curve[group].isna().any() or curve.duplicated([group, duration]).any():
        raise ValueError("Expected one survival estimate per group and time")
    risk = _dom_part(data, "at_risk") if options.get("risk_table") else None
    marks = _dom_part(data, "censor_marks", False)
    if options.get("censor_marks") and "censored" in curve:
        needed = curve.loc[curve["censored"].gt(0), [group, duration]]
        if not pd.MultiIndex.from_frame(needed).isin(pd.MultiIndex.from_frame(marks[[group, duration]])).all():
            raise ValueError("Missing censor_marks for censored observations")
    summary = _dom_part(data, "km_summary", False)
    hazard = _dom_part(data, "hazard_ratios", False)
    colors = series_colors(style, groups, group)
    words = options.get("words", {})
    band = options.get("band", "confidence" if function == "cumulative_hazard" and "ci_low" in curve else "none")
    if band not in ("none", "confidence"):
        raise ValueError("Expected a confidence band or none")
    ci = words.get("confidence", "confidence interval")
    if "ci_level" in data:
        ci = format_number(100 * _dom_one(data, "ci_level"), 0, "%") + " " + ci
    notes = []
    if function == "cumulative_incidence":
        notes.append("Aalen–Johansen" if estimator == "aalen_johansen" else "One minus Kaplan–Meier")
    elif function == "cumulative_hazard":
        notes.append("Nelson–Aalen · linear scale")
    if shade:
        tau = _dom_one(data, shade)
        difference = _dom_one(data, "rmst_difference")
        first, second = groups
        notes.append(f"τ = {_dom_label(tau)}    RMST difference ({_dom_label(first)} − {_dom_label(second)}) = {format_number(difference, 2)}")
    if band == "confidence" or not hazard.empty:
        notes.append(ci)
    if "test" in data:
        notes.append(str(_dom_one(data, "test")))
    for row in hazard.itertuples():
        notes.append(str(row.term) + "  HR " + format_number(row.hazard_ratio, 2) +
                     " [" + format_number(row.ci_low, 2) + "–" + format_number(row.ci_high, 2) + "]")
    fig = new_figure(style)
    if risk is not None:
        # Three count rows per group. Leave the time labels between the curve and the counts.
        ax, table = fig.subplots(2, sharex=True, height_ratios=[10, 3 * len(groups)])
        ax.tick_params(labelbottom=True)
        _dom_risk_table(table, risk, group, duration, groups, colors, words, style)
        table.set_xlabel(words.get("cumulative", "Censored and event counts are cumulative"),
                         fontsize=style["font_size_min_pt"])
    else:
        ax = fig.add_subplot()
    style_axes(ax, style)
    for name, color in zip(groups, colors):
        rows = curve[curve[group] == name].sort_values(duration)
        x, y = _dom_numbers(rows, duration), _dom_numbers(rows, function)
        if function == "survival":
            if (np.diff(y) > 0).any() or y[0] > 1 or y[-1] < 0:
                raise ValueError("Survival must be non-increasing and between zero and one")
        elif (np.diff(y) < 0).any() or y[0] < 0:
            raise ValueError("Cumulative estimates must be non-negative and non-decreasing")
        elif function == "cumulative_incidence" and (y[0] != 0 or y[-1] > 1):
            raise ValueError("Cumulative incidence must begin at zero and stay at or below one")
        label = _dom_label(name)
        if shade:
            if not x[0] <= tau <= x[-1]:
                raise ValueError("tau must fall within the observed survival curve")
            # Clip the final horizontal segment even when tau lies between event times.
            stop = np.searchsorted(x, tau, side="right")
            ax.fill_between(np.r_[x[:stop], tau], np.r_[y[:stop], y[stop - 1]],
                            step="post", color=color, alpha=.2, linewidth=0)
            label += "   RMST " + format_number(_dom_one(rows, "rmst"), 2)
        elif function == "survival" and not summary.empty:
            medians = summary.loc[summary[group] == name, "median"]
            if len(medians) != 1:
                raise ValueError("Expected one median per group in km_summary")
            median = medians.iloc[0]
            label += "   " + words.get("median", "median") + " "
            if pd.isna(median):
                label += words.get("nr", "NR")
            else:
                label += format_number(median, 2)
                ax.plot([0, median, median], [0.5, 0.5, 0], color=color, ls=":", lw=1)
        ax.step(x, y, where="post", color=color, label=label)
        if band == "confidence":
            low, high = _dom_numbers(rows, "ci_low"), _dom_numbers(rows, "ci_high")
            if (low > y).any() or (high < y).any():
                raise ValueError("Step estimates must fall within their confidence bounds")
            ax.fill_between(x, low, high, step="post", alpha=0.16, linewidth=0, color=color)
        if options.get("censor_marks") and not marks.empty:
            ticks = marks[marks[group] == name]
            ax.plot(_dom_numbers(ticks, duration), _dom_numbers(ticks, function),
                    marker="|", linestyle="none", color=color)
    if shade:
        ax.axvline(tau, color=style["colors"]["axis"], ls="--")
    if function == "cumulative_hazard":
        ax.set_ylim(bottom=0)
    else:
        ax.set_ylim(0, 1.03)  # Leave space for strokes along the upper boundary.
        ax.set_yticks([0, 0.5, 1], [format_number(t, 1) for t in (0, 0.5, 1)])
    ax.set_ylabel(words.get(function, function.replace("_", "\n").capitalize()), rotation=0, ha="right", va="center")
    ax.set_xlabel(str(_dom_one(data, "time_unit")) if "time_unit" in data else words.get("time", "Time"))
    ax.margins(x=0.04)
    if risk is None:
        ax.xaxis.set_major_formatter(lambda v, pos: _dom_label(v))
    fig.legend(loc="outside upper center", ncols=len(groups), title="    ".join(notes),
               title_fontsize=style["font_size_min_pt"])
    return fig


def _dom_periods(data, fields, allow_numeric=False):
    periods = data[fields["time"]]
    numeric = allow_numeric and pd.api.types.is_numeric_dtype(periods)
    if not numeric:
        periods = pd.to_datetime(periods)
    if periods.empty or periods.isna().any() or not periods.is_unique or not periods.is_monotonic_increasing:
        raise ValueError("Expected distinct periods in chronological order")
    if numeric:
        return [_dom_label(v) for v in periods]
    return periods.dt.strftime("%Y-%m-%d").tolist()


@archetype("forecast_vs_actual")
def draw_forecast_vs_actual(data, fields, options, style):
    """Plot MTH-066 holdout errors as supplied. Optional accuracy rows add per-method MAE."""
    holdout = _dom_part(data, "holdout") if "part" in data else data
    dates = _dom_periods(holdout, fields)
    accuracy = _dom_part(data, "accuracy", False) if "part" in data else None
    words = options.get("words", {})
    colors = style["colors"]
    x = np.arange(len(dates))
    fig, (ax, errors) = _dom_panels(style, [2, 1])
    actual = holdout[fields["actual"]]
    if not actual.notna().any():
        raise ValueError("No actual observations in holdout")
    ax.plot(x, actual, color=colors["text_primary"], label=words.get("actual", "Actual"))
    methods = [("model", fields["forecast"], "Forecast", "--", colors["accent"]),
               ("naive", "naive", "Naive", ":", colors["axis"]),
               ("seasonal_naive", "seasonal_naive", "Seasonal naive", "-.", colors["categorical"][1])]
    for method, column, name, dash, color in methods:
        if method == "seasonal_naive" and column not in holdout:
            continue
        label = words.get(method, name)
        if accuracy is not None and not accuracy.empty:
            mae = _dom_one(accuracy[accuracy["method"] == method], "mae")
            label += "   MAE " + format_number(mae, options.get("value_decimals", 2))
        ax.plot(x, _dom_numbers(holdout, column), linestyle=dash, color=color, label=label)
    fig.legend(loc="outside upper center", ncols=2)
    values = holdout["error"].to_numpy(dtype=float)
    if not np.isfinite(values).any():
        raise ValueError("Expected forecast errors in holdout")
    errors.bar(x, values, color=colors["accent"])
    errors.axhline(0, color=colors["axis"], lw=1)
    errors.set_ylabel(words.get("error", "Model\nerror"), rotation=0, va="center", ha="right")
    for panel in (ax, errors):
        panel.yaxis.set_major_formatter(lambda value, pos: _dom_label(value))
    _dom_ticks(errors, dates, style)
    if "lag" in holdout:
        lag = holdout["lag"]
        errors.set_xlabel(words.get("lag", "Forecast lag in periods") + "  " +
                          _dom_label(lag.iloc[0]) + "–" + _dom_label(lag.iloc[-1]))
    else:
        errors.set_xlabel(words.get("holdout", "Held-out periods in forecast order"))
    return fig


@archetype("decomposition_panels")
def draw_decomposition_panels(data, fields, options, style):
    """Additive components, including one panel per MSTL period."""
    mode = options.get("seasonal_components", "single")
    if mode == "multiple":
        seasonal = [key for key in data if key.startswith("seasonal_")]
        if len(seasonal) < 2:
            raise ValueError("Expected at least two seasonal components")
    elif mode == "single":
        seasonal = ["seasonal"]
    else:
        raise ValueError("Unknown seasonal component mode " + mode)
    dates = _dom_periods(data, fields, allow_numeric=mode == "multiple")
    words = options.get("words", {})
    keys = ["observed", "trend", *seasonal, "remainder"]
    fig, axes = _dom_panels(style, [1] * len(keys))
    for ax, key in zip(axes, keys):
        column = fields["value"] if key == "observed" else key
        values = data[column].to_numpy(dtype=float)
        if not np.isfinite(values).any():
            raise ValueError("No values to plot for " + column)
        ax.plot(values, color=style["colors"]["accent"])
        label = key.capitalize()
        if key.startswith("seasonal_"):
            period = _dom_one(data, "period_" + key.removeprefix("seasonal_"))
            label = "Cycle " + _dom_label(period)
        ax.set_ylabel(words.get(key, label), rotation=0, ha="right", va="center")
        # A heavy scale bar spans the labelled extremes of this panel, in the original units.
        limits = np.unique([np.nanmin(values), np.nanmax(values)])
        ax.set_yticks(limits, [_dom_label(t) for t in limits])
        ax.plot([1, 1], [limits[0], limits[-1]], transform=ax.get_yaxis_transform(),
                color=style["colors"]["axis"], linewidth=3, clip_on=False)
    _dom_ticks(axes[-1], dates, style)
    caption = words.get("additive", "Additive")
    if mode == "single":
        caption += "    " + dates[0] + " – " + dates[-1]
    else:
        caption += "    •    Cycle lengths in periods"
    if "periods_per_cycle" in data:
        caption += "    " + _dom_label(_dom_one(data, "periods_per_cycle")) + " " + words.get("cycle", "periods per cycle")
    axes[-1].set_xlabel(caption)
    return fig
