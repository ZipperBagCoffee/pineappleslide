"""Opt-in process monitoring, designed experiments and reliability studies."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.constants import physical_constants
from scipy.special import gammaln
from statsmodels.regression.linear_model import OLS

from ...specs import SpecError
from ..base import MethodOutput, MethodTask
from .diagnostic_studies import _fact, _observations
from .quality import _crossed_variances


def _study(task, results, **checks):
    # Nelson rule one, beyond the control limits (doc 03, section 4.1).
    for frame, _ in results.values():
        for name in list(frame):
            if not name.endswith("_lcl"):
                continue
            panel = name.removesuffix("_lcl")
            column = {"s": "s", "moving_range": "moving_range", "lower_cusum": "lower_cusum",
                      "np": "count", "c": "count", "p": "rate", "u": "rate", "laney": "rate"}.get(panel, "value")
            y = frame[column]
            outside = (y < frame[name]) | (y > frame[panel+"_ucl"])
            frame[panel+"_signal"] = np.where(outside, "1", "")
    counts = {"block_wins", "process_screen"}
    facts = [_fact(task, key, value, digits="count" if key in counts else "statistic")
             for key, (_, value) in results.items()]
    return MethodOutput(facts, {key: table for key, (table, _) in results.items()},
                        stats={name: bool(flag) for name, flag in checks.items()})


def _specs(task):
    targets = task.measure.targets
    if not {"lower_spec", "upper_spec"} <= targets.keys():
        raise SpecError("Supply both specification limits for the measured outcome")
    return targets["lower_spec"], targets["upper_spec"]


def _limits(panel, center, lower, upper):
    return {panel + "_cl": center, panel + "_lcl": lower, panel + "_ucl": upper}


def _ordered(task):
    data = _observations(task).sort_values("visit").reset_index(drop=True)
    if data.visit.duplicated().any():
        raise SpecError("Each period must have one observation")
    return data.rename(columns={"visit": "subgroup"})


def subgroups(task: MethodTask) -> MethodOutput:
    data = _observations(task).sort_values("visit")
    lo, hi = _specs(task)
    groups = data.groupby("visit").outcome
    rows = groups.agg(["mean", "std", "size"]).reset_index()
    n = int(rows["size"].min())
    # SPC-187 and SPC-199 require large, balanced subgroups and 50 measurements.
    if n < 9 or rows["size"].max() != n or len(data) < 50 or len(rows) < 2:
        raise SpecError("Use equal subgroups of at least nine and at least fifty observations")
    k = task.limit("control_chart.sigma_multiple")
    # Normal sample SD bias correction, computed in log space for large n.
    c4 = np.sqrt(2 / (n - 1)) * np.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
    center, s = rows["mean"].mean(), rows["std"].mean()
    if s <= 0:
        raise SpecError("Within-group variation is required")
    sigma = s / c4
    dx, ds = k * sigma / np.sqrt(n), k * sigma * np.sqrt(1 - c4**2)
    control = pd.DataFrame(dict(subgroup=rows.visit, value=rows["mean"], s=rows["std"], n=n,
                                **_limits("xbar", center, center - dx, center + dx),
                                **_limits("s", s, max(0, s - ds), s + ds)))
    panels = []
    for panel, column in [("xbar", "value"), ("s", "s")]:
        panels.append(pd.DataFrame(dict(part=panel,
                                        subgroup=control.subgroup, value=control[column],
                                        **{key: control[panel + "_" + key] for key in ("cl", "lcl", "ucl")})))
    latest = control.tail(task.data.inputs.domain_params["recent"])
    recent = data.loc[data.visit.isin(latest.subgroup), ["visit", "outcome"]]
    panels.append(recent.rename(columns={"visit": "subgroup", "outcome": "value"}).assign(part="run"))
    panels.append(pd.DataFrame(dict(part="histogram", value=data.outcome, lower_spec=lo, upper_spec=hi)))
    quantiles = stats.norm.ppf((np.arange(len(data)) + .5) / len(data))
    panels.append(pd.DataFrame(dict(part="probability", value=np.sort(data.outcome), theoretical=quantiles)))
    widths = k * np.array([sigma, data.outcome.std()])
    panels.append(pd.DataFrame(dict(part="interval", subgroup=["Within", "Overall"], value=center,
                                    lower=center - widths, upper=center + widths, lower_spec=lo, upper_spec=hi)))
    outside = abs(rows["mean"] - center) > dx
    return _study(task, dict(subgroup_spread=(control, s),
                             process_width=(pd.concat(panels, ignore_index=True), min(hi-center, center-lo) / widths[0])),
                  unstable_subgroups=outside.any() or (abs(rows["std"] - s) > ds).any())


def individuals(task: MethodTask) -> MethodOutput:
    data = _ordered(task)
    x, t = data.outcome, data.subgroup
    params = task.data.inputs.domain_params
    if "target" not in task.measure.targets:
        raise SpecError("Supply a target for individual measurements")
    target = task.measure.targets["target"]
    k = task.limit("control_chart.sigma_multiple")
    constants = task.limit("control_chart.constants")[2]
    mr = x.diff().abs()
    sigma = mr.mean() / constants["d2"]
    n = len(data)
    if n <= 3 or sigma <= 0:
        raise SpecError("Use more than three observations with nonzero moving range")
    individual = pd.DataFrame(dict(subgroup=t, value=x, moving_range=mr,
                                   **_limits("individuals", x.mean(), x.mean()-k*sigma, x.mean()+k*sigma),
                                   **_limits("moving_range", mr.mean(), 0., mr.mean()*constants["D4"])))
    weight = params["weight"]
    decay = (1 - weight) ** np.arange(1, n+1)
    smoothed = x.ewm(alpha=weight, adjust=True).mean() * (1-decay) + target * decay
    width = k * sigma * np.sqrt(weight / (2-weight) * (1-decay**2))
    ewma = pd.DataFrame(dict(subgroup=t, value=smoothed, weight=weight,
                             **_limits("ewma", target, target-width, target+width)))
    h, allowance = params["h"], params["k"]
    high, low = [0.], [0.]
    for delta in (x - target) / sigma:
        high.append(max(0., high[-1] + delta - allowance))
        low.append(min(0., low[-1] + delta + allowance))
    sums = pd.DataFrame(dict(subgroup=t, value=high[1:], lower_cusum=low[1:], h=h, k=allowance, target=target,
                             **_limits("upper_cusum", 0., 0., h), **_limits("lower_cusum", 0., -h, 0.)))
    # NIST e-Handbook 6.5.4.3.3, Phase I individual observations, upper tail only.
    values = data[["outcome", "reference"]].to_numpy()
    centered = values - values.mean(axis=0)
    if np.linalg.matrix_rank(centered) < 2:
        raise SpecError("Hotelling monitoring requires independent measurement axes")
    contributions = centered * np.linalg.solve(np.cov(centered.T), centered.T).T
    distance = contributions.sum(axis=1)
    names = [task.data.domain_columns[key][0] for key in ("outcome", "reference")]
    limit = (n-1)**2 / n * stats.beta.ppf(task.limit("control_chart.limit_coverage"), 1, (n-3)/2)
    joint = pd.DataFrame(dict(subgroup=t, value=distance, hotelling_t2_cl=distance.mean(), hotelling_t2_ucl=limit,
                              contributor=np.where(distance > limit, np.array(names)[contributions.argmax(axis=1)], "")))
    run = pd.DataFrame(dict(subgroup=t, value=x, run_cl=x.median(), run_mean=x.mean(), target=target,
                            event=data.text.where(data.text != params["no_event"], ""), n=n))
    return _study(task, dict(moving_spread=(individual, mr.mean()), smoothed_level=(ewma, smoothed.iat[-1]),
                             shift_sums=(sums, max(max(high), -min(low))), joint_distance=(joint, distance.max()),
                             run_center=(run, x.median())), joint_alarm=(distance > limit).any())


def attributes(task: MethodTask) -> MethodOutput:
    data = _ordered(task)
    t, defects, sizes = data.subgroup, data.outcome, data["count"]
    fixed, area = data.reference, data.inspection_units
    m = task.data.inputs.domain_params["fixed_size"]
    counts = data[["outcome", "count", "reference", "event_count", "score", "inspection_units"]]
    if ((counts < 0).any().any() or (counts % 1).any().any() or min(sizes.min(), area.min()) <= 0
            or (defects > sizes).any() or (fixed > m).any() or len(data) < 2):
        raise SpecError("Use integer counts and positive sizes with defectives within sample sizes")
    k = task.limit("control_chart.sigma_multiple")
    rate = defects / sizes
    p = defects.sum() / sizes.sum()
    if not 0 < p < 1:
        raise SpecError("The pooled defective fraction must be inside the unit interval")
    se = np.sqrt(p*(1-p)/sizes)
    sigma_z = ((rate-p)/se).diff().abs().mean() / task.limit("control_chart.constants")[2]["d2"]
    base = pd.DataFrame(dict(subgroup=t, count=defects, size=sizes, rate=rate))
    fraction = base.assign(**_limits("p", p, (p-k*se).clip(lower=0), (p+k*se).clip(upper=1)))
    width = k*se*sigma_z
    laney = base.assign(sigma_z=sigma_z, **_limits("laney", p, (p-width).clip(lower=0), (p+width).clip(upper=1)))
    npbar = fixed.mean()
    delta = k*np.sqrt(npbar*(1-npbar/m))
    numbers = pd.DataFrame(dict(subgroup=t, count=fixed, size=m,
                                **_limits("np", npbar, max(0, npbar-delta), min(m, npbar+delta))))
    c = data.event_count.mean()
    totals = pd.DataFrame(dict(subgroup=t, count=data.event_count,
                               **_limits("c", c, max(0, c-k*np.sqrt(c)), c+k*np.sqrt(c))))
    u = data.score.sum() / area.sum()
    delta = k*np.sqrt(u/area)
    units = pd.DataFrame(dict(subgroup=t, count=data.score, size=area, rate=data.score/area,
                              **_limits("u", u, (u-delta).clip(lower=0), u+delta)))
    return _study(task, dict(defective_share=(fraction, p), defective_count=(numbers, npbar),
                             defect_total=(totals, c), defects_per_unit=(units, u), laney_spread=(laney, sigma_z)),
                  extra_dispersion=sigma_z > 1)


def gage(task: MethodTask) -> MethodOutput:
    raw = _observations(task).rename(columns=dict(part="piece", appraiser="operator", outcome="measurement",
                                                 series="replicate"))
    if raw.duplicated(["piece", "operator", "replicate"]).any():
        raise SpecError("Replicate identifiers must be unique within each operator and part")
    components = _crossed_variances(raw, "piece", "operator", "measurement")
    constants = task.limit("control_chart.constants")
    if components["repeats"] not in constants:
        raise SpecError("No range factors available for this number of repeats")
    levels = np.array([components[key] for key in ("repeatability", "reproducibility", "part_variance")])
    system = levels[:2].sum()
    if system <= 0:
        raise SpecError("The measurement system needs positive variance")
    share = 100 * np.sqrt(system / levels.sum())
    accept = task.limit("quality.grr_accept")
    contribution = pd.DataFrame(dict(part="variance_components", piece=["Repeat", "Reprod", "Part"],
                                     measurement=100*levels/levels.sum(), study_pct=100*np.sqrt(levels/levels.sum()),
                                     tolerance_pct=100*task.limit("quality.study_multiplier")*np.sqrt(levels)
                                     / task.data.inputs.domain_params["tolerance"],
                                     ndc=max(1, int(np.sqrt(2*levels[-1]/system))), acceptance_pct=accept))
    grouped = raw.groupby(["operator", "piece"]).measurement
    means, ranges = grouped.mean(), grouped.max()-grouped.min()
    limits = constants[components["repeats"]]
    r, mu = ranges.mean(), means.mean()
    panels = [contribution,
              ranges.rename("measurement").reset_index().assign(part="r_chart_by_operator", cl=r,
                                                                 lcl=r*limits["D3"], ucl=r*limits["D4"]),
              means.rename("measurement").reset_index().assign(part="xbar_chart_by_operator", cl=mu,
                                                                lcl=mu-r*limits["A2"], ucl=mu+r*limits["A2"]),
              raw.assign(part="by_part"), raw.assign(part="by_operator")]
    readings = raw[["piece", "operator", "measurement"]].assign(mean=grouped.transform("mean"))
    gaps = means.unstack(0)
    return _study(task, dict(within_piece=(readings, ranges.max()),
                             gage_components=(pd.concat(panels, ignore_index=True), share),
                             operator_gap=(readings.copy(), (gaps.max(axis=1)-gaps.min(axis=1)).max())),
                  gage_alert=share >= accept)


def factorial(task: MethodTask) -> MethodOutput:
    data = _observations(task).rename(columns=dict(outcome="response", group="block", predictor="heat",
                                                  reference="speed", score="feed"))
    factors = ["heat", "speed", "feed"]
    cells = data.groupby(["block", *factors]).size()
    if (not data[factors].isin([-1, 1]).all().all() or len(cells) != 2**len(factors)*data.block.nunique()
            or cells.min() != cells.max() or data.block.nunique() < 2):
        raise SpecError("Each block requires a complete balanced factorial coded minus one and plus one")
    coded = data[factors]
    terms = {}
    for order in range(1, len(factors)+1):
        for names in combinations(factors, order):
            sign = coded[list(names)].prod(axis=1)
            terms[" × ".join(names)] = 2 * (data.response * sign).mean()
    for factor in factors:
        data[factor] = pd.Categorical(coded[factor].map({-1: "Low", 1: "High"}),
                                      categories=["Low", "High"], ordered=True)
    base = data[[*factors, "response"]].copy()
    for i, column in enumerate(factors, 1):
        base[f"mean_{i}"] = data.groupby(column).response.transform("mean")
    main = base.assign(overall=data.response.mean())
    for i, j in combinations(range(len(factors)), 2):
        base[f"mean_{i+1}_{j+1}"] = data.groupby([factors[i], factors[j]]).response.transform("mean")
    cube = data.groupby(factors, as_index=False, sort=False).response.mean()
    block = data.groupby(["block", "heat"], as_index=False, sort=False).response.mean()
    leader = block.groupby("heat").response.mean().idxmax()
    contrasts = block.pivot(index="block", columns="heat", values="response")
    ahead = int((contrasts[leader] > contrasts.drop(columns=leader).iloc[:, 0]).sum())
    block = block.assign(leader=leader, ahead=ahead, total=len(contrasts))
    # Orthogonal contrasts have common SE. Estimate it from replicated cells after blocking.
    residual = data.response - data.groupby(factors).response.transform("mean") - (
        data.groupby("block").response.transform("mean") - data.response.mean())
    df = len(data) - len(cube) - len(contrasts) + 1
    se = 2 * np.sqrt(residual.dot(residual) / df / len(data))
    cutoff = stats.t.ppf((1+task.limit("confidence_level"))/2, df) * se

    def quantiles(family):
        values = pd.Series(terms)
        half = family == "half_normal"
        ordered = (values.abs() if half else values).sort_values()
        q = (stats.halfnorm if half else stats.norm).ppf((np.arange(len(terms))+.5)/len(terms))
        return pd.DataFrame(dict(label=ordered.index, observed_q=ordered.values, expected_q=q, reference=q*se,
                                 n=len(q), distribution=family, outlier=abs(ordered.values) > cutoff))

    peak = max(terms.values(), key=abs)
    return _study(task, dict(level_means=(main, max(abs(terms[c]) for c in factors)),
                             paired_settings=(base, max(abs(v) for key, v in terms.items() if key.count("×") == 1)),
                             absolute_contrasts=(quantiles("half_normal"), abs(peak)),
                             signed_contrasts=(quantiles("normal"), peak),
                             corner_means=(cube, cube.response.max()), block_wins=(block, ahead)),
                  mixed_wins=ahead != len(contrasts))


def surface(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    lo, hi = _specs(task)
    params = task.data.inputs.domain_params

    def basis(x, y):
        return np.column_stack([np.ones(len(x)), x, y, x*y, x*x, y*y])

    design = basis(data.predictor, data.reference)
    coefficients, _, rank, _ = np.linalg.lstsq(design, data[["outcome", "score"]], rcond=None)
    if rank < design.shape[1]:
        raise SpecError("Quadratic response models require a full rank design")
    x, y = (np.linspace(s.min(), s.max(), params["points"]) for s in [data.predictor, data.reference])
    grid = pd.DataFrame([(i, j) for i in x for j in y], columns=["x", "y"])
    grid[["z", "z3"]] = basis(grid.x, grid.y) @ coefficients
    best = grid.loc[[grid.z.idxmax()]]
    feasible = grid.z.between(lo, hi) & (grid.z3 <= params["max_secondary"])
    points = pd.DataFrame(dict(x=data.predictor, y=data.reference, z=data.outcome, z3=data.score, part="points"))
    joint = pd.concat([grid.assign(part="grid"), points], ignore_index=True)
    contour = pd.concat([joint, best.assign(part="optimum")], ignore_index=True).drop(columns="z3")
    levels = np.linspace(grid.z.min(), grid.z.max(), params["levels"]+2)[1:-1]
    contour["z_limit"] = pd.Series(levels)
    overlay = joint.assign(z2=joint.z, z_limit=lo, z2_limit=hi, z3_limit=params["max_secondary"],
                           z_name="Strength minimum", z2_name="Strength maximum", z3_name="Cost ceiling",
                           feasible=joint.z.between(lo, hi) & (joint.z3 <= params["max_secondary"]))
    return _study(task, dict(contour_peak=(contour, grid.z.max()), response_span=(grid[["x", "y", "z"]], grid.z.max()-grid.z.min()),
                             operating_window=(overlay, feasible.mean())), no_window=not feasible.any())


def wafer(task: MethodTask) -> MethodOutput:
    data = _observations(task).rename(columns=dict(predictor="die_x", reference="die_y", series="bin",
                                                  group="wafer", text="lot", outcome="value"))
    if (data.duplicated(["die_x", "die_y"]).any() or (data[["die_x", "die_y"]] % 1).any().any()
            or data.wafer.nunique() != 1 or data.lot.nunique() != 1):
        raise SpecError("Use distinct integer sites from a single wafer and lot")
    passed = data.bin == task.data.inputs.domain_params["pass_bin"]
    data["yield_pct"] = 100 * passed.mean()
    params = task.data.inputs.domain_params
    lo, hi = _specs(task)
    rows = []
    for label, part in data.groupby("unit_id"):
        if part.visit.duplicated().any() or len(part) < 2:
            raise SpecError("Supply distinct periods for each process")
        values = part.sort_values("visit").value
        sigma = values.diff().abs().mean() / task.limit("control_chart.constants")[2]["d2"]
        if sigma <= 0:
            raise SpecError("Each process needs nonzero variation")
        cpk = min(hi-values.mean(), values.mean()-lo) / (task.limit("control_chart.sigma_multiple")*sigma)
        rows.append((label, values.std()/sigma, cpk))
    frame = pd.DataFrame(rows, columns=["label", "x", "y"]).assign(x_split=params["ratio"], y_split=params["cpk"])
    frame["selected"] = (frame.x > frame.x_split) | (frame.y < frame.y_split)
    return _study(task, dict(site_yield=(data.drop(columns=["visit", "unit_id"]), passed.mean()),
                             process_screen=(frame, frame.selected.sum())),
                  no_pass=not passed.any(), low_capability=(frame.y < frame.y_split).any())


def lifetime(task: MethodTask) -> MethodOutput:
    data = _observations(task).sort_values("outcome").reset_index(drop=True)
    t = data.outcome
    if (t <= 0).any() or not data.event.isin([0, 1]).all() or t[data.event == 1].nunique() < 2:
        raise SpecError("Weibull fitting needs positive times, binary events and distinct failures")
    censored = data.event == 0
    sample = stats.CensoredData.right_censored(t, censored)
    shape, _, scale = stats.weibull_min.fit(sample, floc=0)
    counts = data.groupby("outcome").event.agg(["sum", "size"])
    risk = len(data) - counts["size"].cumsum() + counts["size"]
    hazard = t.map((counts["sum"]/risk).cumsum())
    fitted = (t/scale)**shape
    common = pd.DataFrame(dict(value=t, expected_q=t, censored=np.where(censored, "yes", "no")))
    weibull = common.assign(observed_q=-np.expm1(-hazard), reference=-np.expm1(-fitted),
                            shape=shape, scale_parameter=scale, n_censored=int(censored.sum()),
                            characteristic_probability=-np.expm1(-1.))
    cumulative = common.assign(observed_q=hazard, reference=fitted)
    return _study(task, dict(weibull_life=(weibull, scale), lifetime_hazard=(cumulative, hazard.max())),
                  censored_tail=censored.iat[-1])


def stress(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    use = task.data.inputs.domain_params["use_kelvin"]
    if (data.outcome <= 0).any() or (data.predictor <= 0).any() or data.predictor.nunique() < 2 or len(data) <= 2:
        raise SpecError("Use positive lifetimes and distinct positive absolute temperatures")
    # Arrhenius regression on complete failures. One inverse kilokelvin is 0.001 per kelvin.
    x = 1000 / data.predictor
    design = np.column_stack([np.ones(len(x)), x])
    model = OLS(np.log(data.outcome), design).fit()
    k = physical_constants["Boltzmann constant in eV/K"][0]
    ea = model.params.iloc[1] * k * 1000
    level = task.limit("confidence_level")
    rows = pd.DataFrame(dict(stress=x, life=data.outcome, event=1))
    rows.loc[len(rows)] = [1000/use, np.nan, np.nan]
    predicted = model.get_prediction(np.column_stack([np.ones(len(rows)), rows.stress]))
    rows["fit"] = np.exp(predicted.predicted_mean)
    rows["ea"], rows["ci_level"] = ea, level
    rows[["lower", "upper"]] = np.exp(predicted.conf_int(alpha=1-level))
    # Explicit conceptual scenario, independent of the estimated Weibull model.
    params = task.data.inputs.domain_params
    time = np.linspace(0, data.outcome.max(), params["points"])
    rate = params["floor"] + params["early"]*np.exp(-time/params["decay"]) + params["wear"]*(time/data.outcome.max())**params["power"]
    # Display rates per thousand hours so two-decimal titles retain small nonzero rates.
    concept = pd.DataFrame(dict(time=time, hazard_rate=1000 * rate))
    return _study(task, dict(use_life=(rows, rows.fit.iat[-1]),
                             conceptual_hazard=(concept, concept.hazard_rate.min())), nonpositive_energy=ea <= 0)
