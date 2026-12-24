"""Table J. Inventory policies, queue capacity and regional flows."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask


def _observations(task):
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    data = task.data.frame[list(columns)].rename(columns=columns)
    if (data.outcome < 0).any():
        raise SpecError("Volumes and rates must be nonnegative")
    return data


def _classes(data, value_cuts, cv_cuts):
    """The item crossing a cumulative boundary completes the earlier class."""
    totals = (data.outcome * data.reference).groupby(data.series).sum().sort_values(
        ascending=False, kind="stable")
    demand = data.groupby("series").outcome
    if totals.min() <= 0:
        raise SpecError("Each item needs positive demand value")
    cv = (demand.std() / demand.mean()).reindex(totals.index)
    prior = totals.cumsum().shift(fill_value=0) / totals.sum()
    abc = np.array(list("ABC"))[np.searchsorted(value_cuts, prior, side="right")]
    xyz = np.array(list("XYZ"))[np.searchsorted(cv_cuts, cv)]
    return pd.DataFrame(dict(share=100 * totals / totals.sum(), cv=cv, abc=abc, xyz=xyz))


def supply(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    if (data.reference <= 0).any() or (data["count"] < 0).any():
        raise SpecError("Supply requires positive prices and nonnegative orders")
    if (data.duplicated(["time", "series"]).any() or data.time.nunique() < 2
            or len(data) != data.time.nunique() * data.series.nunique()):
        raise SpecError("Supply needs one observation per SKU in each of at least two periods")
    value_cuts, cv_cuts = task.limit("operations.value_cuts"), task.limit("operations.cv_cuts")
    items = _classes(data, value_cuts, cv_cuts)
    grid = pd.MultiIndex.from_product([list("ABC"), list("XYZ")], names=["abc", "xyz"])
    matrix = items.groupby(["abc", "xyz"]).share.agg(share="sum", skus="size").reindex(
        grid, fill_value=0).reset_index()

    totals = data.groupby("time")[["outcome", "count"]].sum()
    if totals.outcome.var() == 0:
        raise SpecError("A bullwhip ratio requires varying total demand")
    ratio = totals["count"].var() / totals.outcome.var()
    stages = totals.rename(columns={"outcome": "Demand", "count": "Orders"}).reset_index().melt(
        id_vars="time", var_name="tier", value_name="units")
    stages["variance_ratio"] = ratio

    # Pooled, interchangeable units. One-period empirical cycle service at each stock level.
    params = task.data.inputs.domain_params
    loads = np.sort(totals.outcome.to_numpy())
    levels = np.unique(np.r_[loads, params["current"], params["proposed"]])
    service = 100 * np.searchsorted(loads, levels, side="right") / len(loads)
    policies = pd.DataFrame(dict(stock=levels, service=service, frontier=np.diff(service, prepend=-1) > 0,
                                 current=levels == params["current"], proposed=levels == params["proposed"]))
    facts = [
        FactDraft("abc_xyz", "F01", "Share of value in stable high-value items", matrix.share.iat[0],
                  "%", 1, len(items), params={"a": value_cuts[0], "b": value_cuts[1],
                                             "x": cv_cuts[0], "y": cv_cuts[1]}),
        FactDraft("service_curve", "F01", "Proposed inventory service level",
                  service[policies.proposed][0], "%", 1, len(loads)),
        FactDraft("bullwhip", "F01", "Order to demand variance ratio", ratio, decimals=2, n=len(loads)),
    ]
    return MethodOutput(facts, dict(abc_xyz=matrix, service_curve=policies, bullwhip=stages))


def flow(task: MethodTask) -> MethodOutput:
    data = _observations(task).sort_values("time")
    params = task.data.inputs.domain_params
    capacity, proposed = params["service_rate"], params["proposed_rate"]
    current = data.outcome.iat[-1]
    if data.time.nunique() != len(data) or len(data) < 2:
        raise SpecError("Flow needs distinct, ordered snapshots")
    stages = data[["count", "wip", "backlog"]]
    if (stages < 0).any().any() or (stages % 1 != 0).any().any() or (stages.cumsum(axis=1).diff() < 0).any().any():
        raise SpecError("Stage counts must be whole and cumulative flow boundaries cannot fall")
    if max(data.outcome.max(), proposed) >= capacity or proposed == current:
        raise SpecError("Use distinct current and proposed arrival rates below service capacity")
    rates = np.unique(np.r_[np.linspace(0, max(data.outcome.max(), proposed),
                                        task.limit("operations.curve_points")), current, proposed])
    rho = rates / capacity
    # M/M/1 mean queue delay excludes service time.
    wait = pd.DataFrame(dict(utilization=100 * rho, delay=rho / (capacity - rates),
                             current=rates == current, proposed=rates == proposed))
    cfd = data.rename(columns={"count": "Done", "wip": "In progress", "backlog": "Backlog"}).melt(
        id_vars="time", value_vars=["Done", "In progress", "Backlog"], var_name="stage", value_name="jobs")
    facts = [
        FactDraft("queue_wait", "F01", "Current mean queue delay", wait.loc[wait.current, "delay"].iat[0],
                  params["unit"], 2, len(data), params={"unit": params["unit"], "service_rate": capacity}),
        FactDraft("cumulative_flow", "F01", "Latest work in progress", data.wip.iat[-1],
                  decimals=0, n=len(data), aggregation="count"),
    ]
    return MethodOutput(facts, dict(queue_wait=wait, cumulative_flow=cfd))


def _neighbors(path, regions):
    """Queen contiguity on a common vertex mesh, including multipart polygons."""
    from ...charts.handover import load_boundary

    vertices = defaultdict(set)
    names = set()
    for point in load_boundary(path):
        names.add(point["region"])
        vertices[point["x"], point["y"]].add(point["region"])
    if names != set(regions):
        raise SpecError("Boundary regions must match the OD region set")
    links = defaultdict(set)
    for group in vertices.values():
        for region in group:
            links[region].update(group - {region})
    if any(not links[name] for name in regions):
        raise SpecError("Each region needs at least one neighboring polygon")
    indices = {name: i for i, name in enumerate(regions)}
    return [sorted(indices[j] for j in links[name]) for name in regions]


def _moran(values, neighbors, draws, seed, alpha):
    """Population-standardized Local Moran I with row-standardized queen weights.

    Conditional on each focal observation, draw neighbors without replacement.
    Compare absolute deviations from the conditional expectation, including ties.
    """
    n = len(values)
    if n < 3 or np.ptp(values) == 0:
        raise SpecError("Moran statistics require variation across at least three regions")
    z = (values - values.mean()) / values.std()
    lag = np.array([z[js].mean() for js in neighbors])
    local = z * lag
    rng = np.random.default_rng(seed)
    p = np.empty(n)
    for i, js in enumerate(neighbors):
        expected = -z[i] ** 2 / (n - 1)
        observed = abs(local[i] - expected)
        others = np.delete(z, i)
        hits = 0
        for _ in range(draws):
            sample = rng.choice(others, len(js), replace=False)
            simulated = z[i] * sample.mean()
            hits += abs(simulated - expected) >= observed or np.isclose(
                abs(simulated - expected), observed, rtol=np.finfo(float).eps * n, atol=0)
        p[i] = (1 + hits) / (draws + 1)
    cluster = [("H" if a > 0 else "L") + ("H" if b > 0 else "L")
               if prob <= alpha and a * b != 0 else "NS" for a, b, prob in zip(z, lag, p)]
    return pd.DataFrame(dict(z=z, lag=lag, local_i=local, global_i=local.mean(), p=p, cluster=cluster))


def spatial(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    names = sorted(set(data.region.astype(str)) | set(data.group.astype(str)))
    flows = data.groupby([data.region.astype(str), data.group.astype(str)]).outcome.sum()
    od = flows.reindex(pd.MultiIndex.from_product([names, names], names=["origin", "destination"]),
                       fill_value=0).rename("volume").reset_index()
    totals = od.groupby("origin").volume.sum()
    links = _neighbors(task.data.inputs.boundary_path, names)
    draws, seed = task.limit("operations.permutations"), task.limit("random_seed")
    alpha = task.limit("significance_level")
    lisa = _moran(totals.to_numpy(float), links, draws, seed, alpha)
    lisa["region"], lisa["outbound"] = names, totals.to_numpy()
    lisa["neighbors"] = list(map(len, links))
    lisa["pattern"] = lisa.cluster.map({"HH": "High-High", "LL": "Low-Low", "LH": "Low-High",
                                        "HL": "High-Low", "NS": "Not significant"})
    facts = [
        FactDraft("od_matrix", "F01", "Largest origin destination flow", od.volume.max(),
                  decimals=1, n=len(data)),
        FactDraft("lisa", "F01", "Global Moran index of outbound volume", lisa.global_i.iat[0],
                  decimals=3, n=len(names), params={"permutations": draws, "seed": seed, "alpha": alpha}),
    ]
    return MethodOutput(facts, dict(od_matrix=od, lisa=lisa))
