"""Small, deterministic gallery fixtures for the field-standard charts."""

import numpy as np
import pandas as pd


def control_chart(options):
    kind = options.get("kind", "xbar_r")
    if kind != "xbar_r":
        return _control_variant(kind)
    data = pd.DataFrame({
        "subgroup": range(1, 13), "n": 5,
        "mean": [50, 49, 51, 50, 48, 51, 52, 50, 54, 52, 52, 51],
        "range": [3, 5, 6, 4, 3, 4, 9, 5, 3, 5, 4, 3],
        "xbar_cl": 50, "xbar_lcl": 47, "xbar_ucl": 53,
        "r_cl": 4, "r_lcl": 0, "r_ucl": 8,
        "xbar_signal": "", "r_signal": "",
    })
    data.loc[8, "xbar_signal"] = "1"
    data.loc[6, "r_signal"] = "1"
    return data, {"subgroup": "subgroup", "value": "mean"}


def _control_variant(kind):
    """Illustrative SPC sheets with named statistics for each panel."""
    sample = np.arange(1, 21)
    data = pd.DataFrame(dict(subgroup=sample))
    fields = dict(subgroup="subgroup")

    def limits(panel, low, center, high):
        for name, value in (("lcl", low), ("cl", center), ("ucl", high)):
            if value is not None:
                data[panel + "_" + name] = value

    if kind in ("p", "np", "c", "u", "laney"):
        data["count"] = [6, 7, 4, 11, 3, 1, 4, 6, 7, 2, 5, 8, 2, 5, 4, 5, 3, 6, 7, 4]
        fields["count"] = "count"
        if kind != "c":
            data["size"] = 100 if kind in ("np", "laney") else 80 + 20 * (sample % 3)
            fields["size"] = "size"
        if kind == "c":
            limits(kind, 0, 5, 11.7)
        elif kind == "np":
            limits(kind, 0, 5, 11.54)
        elif kind == "laney":
            data["sigma_z"] = 1.25
            limits(kind, 0, .05, .132)
        else:
            limits(kind, 0, .05, .05 + 3 * np.sqrt((.0475 if kind == "p" else .05) / data["size"]))
        return data, fields

    data["value"] = 50 + np.sin(sample) * 1.1 + .15 * (sample - 10)
    fields["value"] = "value"
    if kind == "xbar_s":
        data["n"], data["s"] = 10, 2 + np.cos(sample)
        data["xbar_signal"] = np.where(sample == 20, "1", "")
        limits("xbar", 48, 50, 52)
        limits("s", .57, 2, 3.43)
    elif kind == "i_mr":
        data["moving_range"] = data.value.diff().abs()
        limits("individuals", 48.1, 50, 51.9)
        limits("moving_range", 0, .71, 2.32)
    elif kind == "ewma":
        data["weight"] = .2
        data["value"] = data.value.ewm(alpha=.2, adjust=False).mean()
        delta = 1.5 * np.sqrt(1 - .8 ** (2 * sample))
        limits(kind, 50 - delta, 50, 50 + delta)
    elif kind == "cusum":
        data["h"], data["k"], data["target"] = 5, .5, 50
        data["value"] = [0, 1, 0, 0, 0, 0, 1, 3, 4, 3, 2, 2, 2, 0, 1, 2, 4, 5, 4, 6]
        data["lower_cusum"] = [0, 0, -1, -3, -4, -3, -1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0]
        limits("upper_cusum", 0, 0, 5)
        limits("lower_cusum", -5, 0, 0)
    elif kind == "hotelling_t2":
        data["value"] = (data.value - 50) ** 2
        data["contributor"] = np.where(data.value > 5, "Heat", "")
        limits(kind, None, None, 5)
    elif kind == "run":
        data["target"], data["n"] = 51, len(sample)
        data["event"] = np.where(sample == 12, "Repair", "")
        limits("run", None, data.value.median(), None)
    else:
        raise ValueError(f"Unknown control kind {kind!r}")
    return data, fields


def km_curve(options):
    parts = []
    for group, survival, low, high, risk, events, censored, median in [
        ("Control", [1, .8, .6, .4, .3], [1, .61, .4, .23, .14], [1, .91, .76, .6, .5],
         [40, 40, 32, 24, 15], [0, 0, 8, 16, 24], [0, 0, 0, 0, 1], 9),
        ("Treatment", [1, .9, .8, .7, .6], [1, .74, .61, .5, .4], [1, .96, .91, .85, .76],
         [40, 40, 36, 32, 28], [0, 0, 4, 8, 12], [0, 0, 0, 0, 0], None),
    ]:
        times = [0, 3, 6, 9, 12]
        parts.extend([
            pd.DataFrame(dict(part="km_curve", group=group, time=times, survival=survival,
                              events=[0, 8, 8, 8, 4] if group == "Control" else [0, 4, 4, 4, 4],
                              ci_low=low, ci_high=high)),
            pd.DataFrame(dict(part="at_risk", group=group, time=times, at_risk=risk,
                              events_cumulative=events, censored_cumulative=censored)),
            pd.DataFrame([dict(part="censor_marks", group=group, time=9 if median else 12,
                               survival=.4 if median else .6)]),
            pd.DataFrame([dict(part="km_summary", group=group, median=median)]),
        ])
    parts.append(pd.DataFrame([dict(part="hazard_ratios", term="Treatment vs control", hazard_ratio=.48,
                                    ci_low=.26, ci_high=.9, ci_level=.95, test="Log-rank", time_unit="Months")]))
    return pd.concat(parts, ignore_index=True), {"duration": "time", "event": "events", "group": "group"}


def forecast_vs_actual(options):
    holdout = pd.DataFrame({
        "part": "holdout", "period": pd.date_range("2025-01-06", periods=6, freq="W-MON"),
        "actual": [40, 44, 47, 46, 50, 55], "forecast": [41, 43, 45, 47, 51, 53],
        "naive": 39, "error": [-1, 1, 2, -1, -1, 2], "lag": range(1, 7),
    })
    accuracy = pd.DataFrame({"part": "accuracy", "method": ["model", "naive"], "mae": [1.3333, 8]})
    return pd.concat([holdout, accuracy], ignore_index=True), {
        "time": "period", "actual": "actual", "forecast": "forecast"}


def decomposition_panels(options):
    data = pd.DataFrame({
        "period": pd.date_range("2025-01-01", periods=12, freq="MS"), "periods_per_cycle": 4,
        "observed": [40, 44, 46, 42, 44, 46, 52, 46, 46, 52, 54, 51],
        "trend": range(40, 52), "seasonal": [-1, 2, 4, -1] * 3,
        "remainder": [1, 1, 0, 0, 1, -1, 2, 0, -1, 1, 0, 1],
    })
    if options.get("seasonal_components") == "multiple":
        data["seasonal_short"] = data.pop("seasonal")
        data["seasonal_long"] = [2, 1, 0, -2, -1, 0] * 2
        data["observed"] += data["seasonal_long"]
        data["period_short"] = data.pop("periods_per_cycle")
        data["period_long"] = 6
    return data, {"time": "period", "value": "observed"}


SAMPLES = {"control_chart": control_chart, "km_curve": km_curve,
           "forecast_vs_actual": forecast_vs_actual, "decomposition_panels": decomposition_panels}
