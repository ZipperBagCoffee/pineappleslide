"""One synthetic workbook sheet per quality or reliability exhibit."""

from itertools import product
from statistics import NormalDist

import numpy as np
import pandas as pd


def capability_sixpack(options):
    rng = np.random.default_rng(2014)
    readings = rng.normal(20, .5, (16, 5))
    groups = np.arange(1, len(readings) + 1)
    values = readings.flatten()
    x = [NormalDist().inv_cdf((i + .5) / len(values)) for i in range(len(values))]
    frames = [
        pd.DataFrame(dict(part="xbar", value=readings.mean(axis=1), subgroup=groups, lcl=19.3, cl=20, ucl=20.7)),
        pd.DataFrame(dict(part="range", value=np.ptp(readings, axis=1), subgroup=groups, lcl=0, cl=1.16, ucl=2.45)),
        pd.DataFrame(dict(part="run", value=readings[-6:].flatten(), subgroup=np.repeat(groups[-6:], 5))),
        pd.DataFrame(dict(part="histogram", value=values, lower_spec=18, upper_spec=22)),
        pd.DataFrame(dict(part="probability", value=np.sort(values), theoretical=x)),
        pd.DataFrame(dict(part="interval", value=20, lower=[18.6, 18.5], upper=[21.4, 21.5],
                          subgroup=["Within", "Overall"])),
    ]
    return pd.concat(frames, ignore_index=True), dict(value="value", subgroup="subgroup")


def multi_vari_chart(options):
    frame = pd.DataFrame(product(["East", "West", "North"], ["Day", "Night"], range(6)),
                         columns=["plant", "shift", "repeat"])
    frame["value"] = np.repeat([4, 6, 5, 8, 7, 9], 6) + np.random.default_rng(2016).normal(size=len(frame))
    frame["mean"] = frame.groupby(["plant", "shift"])["value"].transform("mean")
    return frame, dict(value="value", factor="plant", factor2="shift")


def _gage():
    frame = pd.DataFrame(product(["Ada", "Bo", "Cy"], list("ABCDE"), [1, 2, 3]),
                         columns=["operator", "piece", "replicate"])
    frame["measurement"] = (10 + np.tile(np.repeat([1, 4, 2, 3, 5], 3), 3)
                            + np.random.default_rng(2017).normal(scale=.3, size=len(frame)))
    return frame


def gage_rr_panels(options):
    frame = _gage()
    cells = frame.groupby(["operator", "piece"], as_index=False)["measurement"]
    frames = [
        pd.DataFrame(dict(part="variance_components", piece=["Repeat", "Operator", "Part"],
                          measurement=[4, 1, 95], study_pct=[20, 10, 97.47], tolerance_pct=[12, 6, 58.48],
                          ndc=6, acceptance_pct=30)),
        cells.agg(np.ptp).assign(part="r_chart_by_operator", lcl=0, cl=.5, ucl=1.29),
        cells.mean().assign(part="xbar_chart_by_operator", lcl=12.49, cl=13, ucl=13.51),
        frame.assign(part="by_part"), frame.assign(part="by_operator")
    ]
    return pd.concat(frames, ignore_index=True), dict(measurement="measurement", part="piece",
                                                     operator="operator", replicate="replicate")


def _design():
    factors = ["heat", "pressure", "feed"]
    frame = pd.DataFrame(product(["Low", "High"], repeat=3), columns=factors)
    frame["response"] = [58, 61, 55, 54, 70, 82, 78, 77]
    return frame, dict(response="response", factor="heat", factor2="pressure", factor3="feed")


def main_effects_plot(options):
    frame, fields = _design()
    for i, factor in enumerate(["heat", "pressure", "feed"], 1):
        frame[f"mean_{i}"] = frame.groupby(factor)["response"].transform("mean")
    return frame.assign(overall=frame.response.mean()), fields


def interaction_plot(options):
    if options.get("matrix"):
        frame, fields = main_effects_plot(options)
        factors = ["heat", "pressure", "feed"]
        for i, j in ((1, 2), (1, 3), (2, 3)):
            frame[f"mean_{i}_{j}"] = frame.groupby([factors[i-1], factors[j-1]])["response"].transform("mean")
        return frame, fields
    frame = _gage()
    frame["mean"] = frame.groupby(["piece", "operator"])["measurement"].transform("mean")
    return frame, dict(response="measurement", factor="piece", factor2="operator")


def cube_plot(options):
    return _design()


def block_plot(options):
    frame, _ = _design()
    frame["leader"], frame["ahead"], frame["total"] = "High", 4, 4
    return frame, dict(response="response", primary_factor="heat", block="pressure", block2="feed")


def surface_3d(options):
    x, y = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 21))
    z = 80 + 3*x - 4*y - 7*x*y - 10*x*x - 6*y*y
    frame = pd.DataFrame(dict(heat=x.ravel(), pressure=y.ravel(), yield_pct=z.ravel()))
    return frame, dict(x="heat", y="pressure", z="yield_pct")


def wafer_map(options):
    rows = [(x, y, "Pass" if (x+y) % 7 else "Open") for x, y in product(range(-8, 9), repeat=2) if x*x + y*y <= 64]
    frame = pd.DataFrame(rows, columns=["die_x", "die_y", "bin"])
    frame["wafer"], frame["lot"], frame["yield_pct"] = "Alpha", "East", (frame.bin == "Pass").mean() * 100
    return frame, dict(die_x="die_x", die_y="die_y", bin="bin")


def bathtub_curve(options):
    x = np.linspace(0, 20, 100)
    return pd.DataFrame(dict(time=x, hazard_rate=.02 + .2*np.exp(-x) + .2*(x/20)**8)), dict(
        time="time", hazard_rate="hazard_rate")


def life_stress_plot(options):
    stress = np.r_[np.repeat([2.5, 2.7, 2.9], 12), 3.2]
    fit = np.exp(5 + 7*(stress-2.5))
    life = fit * np.random.default_rng(2035).lognormal(0, .2, size=len(fit))
    life[-1] = np.nan
    frame = pd.DataFrame(dict(stress=stress, life=life, event=1, fit=fit, ea=.603, ci_level=.95,
                              lower=fit*.8, upper=fit*1.25))
    return frame, dict(stress="stress", life="life", event="event")


SAMPLES = {factory.__name__: factory for factory in (
    capability_sixpack, multi_vari_chart, gage_rr_panels, interaction_plot, main_effects_plot,
    surface_3d, cube_plot, block_plot, wafer_map, bathtub_curve, life_stress_plot,
)}
