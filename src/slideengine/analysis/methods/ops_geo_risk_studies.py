"""Opt-in score, loss, inventory, service coverage and survey studies."""

from collections import Counter
from itertools import combinations
import re

import numpy as np
import pandas as pd

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask
from ..select import PlannedRun
from . import _ops_geo_geometry
from .diagnostic_studies import _fact, _observations


def _study(task, results, *, breakdown=None, **checks):
    facts = [_fact(task, key, number) for key, (_, number) in results.items()]
    if breakdown:
        # Name every component in the ledger so the driver tree can verify the sum.
        run_id = PlannedRun(task.ref, task.role, task.measure).run_id
        total, *components = breakdown
        for key, en, ko, amount in [*components, total]:
            label = ko if task.data.inputs.language == "ko" else en
            facts.append(FactDraft(key, "F01", label, float(amount), decimals=0,
                                   focus=[("component", label)]))
        facts[-1].params["parts"] = {"operator": "sum", "of": [f"{run_id}.{c[0]}" for c in components]}
    return MethodOutput(facts, {key: table for key, (table, _) in results.items()},
                        stats={key: bool(flag) for key, flag in checks.items()})


def risk_scores(task: MethodTask) -> MethodOutput:
    data = _observations(task).sort_values(["score", "outcome"], ascending=False)
    if set(data.outcome) != {0, 1}:
        raise SpecError("Risk scores require both events (1) and non-events (0)")
    # Evaluate both right-continuous CDFs at the union of score thresholds.
    counts = pd.crosstab(data.score, data.outcome)
    cdf = counts.cumsum() / counts.sum()
    gap = (cdf[1] - cdf[0]).abs()
    ks = gap.max()
    sample = pd.DataFrame(dict(value=data.score, group=np.where(data.outcome, "Events", "Non-events"),
                               ks=ks, gap_score=gap.idxmax())).reset_index(drop=True)

    # Equal scores have no internal ranking. Interpolate within each tied block,
    # including the elbow of the perfect profile even if it falls inside a tie.
    blocks = counts.iloc[::-1]
    events = counts[1].sum()
    n = len(data)
    x = np.r_[0, blocks.sum(axis=1).cumsum()] / n
    y = np.r_[0, blocks[1].cumsum()] / events
    share = np.arange(n + 1) / n
    gain = np.interp(share, x, y)
    perfect = np.minimum(share / (events / n), 1)
    # Trapezoidal areas relative to random capture on the same uniform grid.
    ratio = (gain - share).sum() / (perfect - share).sum()
    cap = pd.DataFrame(dict(score=np.r_[np.nan, data.score],
                            label=["Origin", *sample.group], share=share, gain=gain,
                            perfect=perfect, random=share, accuracy_ratio=ratio))
    return _study(task, dict(risk_gap=(sample, ks), risk_cap=(cap, ratio)),
                  tied_scores=data.score.duplicated().any())


def risk_losses(task: MethodTask) -> MethodOutput:
    losses = np.sort(_observations(task).outcome.to_numpy(float))
    if losses[0] <= 0 or losses[0] == losses[-1]:
        raise SpecError("The log loss curve requires distinct positive loss levels")
    p = (len(losses) - np.searchsorted(losses, losses, side="right")) / len(losses)
    periods = np.divide(1, p, where=p > 0, out=np.full_like(p, np.nan))
    tail = pd.DataFrame(dict(value=losses, threshold=losses, probability=p, return_period=periods))
    above = (losses > losses.mean()).sum()
    return _study(task, dict(loss_tail=(tail, 100 * above / len(losses))),
                  breakdown=[("losses", "All losses", "전체 손실 건수", len(losses)),
                             ("above_mean", "Above mean", "평균 초과", above),
                             ("within_mean", "At or below mean", "평균 이하", len(losses) - above)],
                  repeated_max=losses[-1] == losses[-2])


def ops_load(task: MethodTask) -> MethodOutput:
    data = _observations(task).sort_values("time")
    step = pd.Timedelta(hours=1) if pd.api.types.is_datetime64_any_dtype(data.time) else 1
    if not data.time.diff().iloc[1:].eq(step).all() or data.outcome.min() < 0:
        raise SpecError("Supply consecutive hourly readings of nonnegative load")
    capacity = task.data.inputs.domain_params["capacity"]
    ordered = data.sort_values("outcome", ascending=False, kind="stable").reset_index(drop=True)
    load = pd.DataFrame(dict(label=ordered.time, value=ordered.outcome,
                             duration_share=np.arange(1, len(data) + 1) / len(data), capacity=capacity))
    hours = (load.value > capacity).sum()
    return _study(task, dict(load_peak=(load, hours)), capacity_shortfall=hours > 0,
                  breakdown=[("hours", "Hours", "전체 시간", len(load)),
                             ("above", "Over capacity", "용량 초과", hours),
                             ("within", "Within capacity", "용량 이내", len(load) - hours)])


def ops_inventory(task: MethodTask) -> MethodOutput:
    demand = _observations(task).outcome
    if demand.min() < 0 or demand.max() <= 0:
        raise SpecError("Demand must be nonnegative with a positive daily mean")
    p = task.data.inputs.domain_params
    rate = demand.mean()
    # Wilson EOQ with holding cost per unit per day, matching the demand period.
    quantity = np.sqrt(2 * rate * p["order_cost"] / p["daily_holding_cost"])
    cycle = quantity / rate
    safety, lead = p["safety_stock"], p["lead_time"]
    # The order trigger is an inventory position including outstanding orders.
    reorder = safety + lead * rate
    # Show the steady-state policy independently of the demand sampling horizon.
    cycles = task.limit("operations.inventory_cycles")
    time = np.repeat(np.arange(cycles + 1) * cycle, 2)[1:-1]
    stock = pd.DataFrame(dict(time=time, inventory_level=np.tile([safety + quantity, safety], cycles),
                              safety_stock=safety, reorder_point=reorder,
                              order_quantity=quantity, lead_time=lead))
    return _study(task, dict(order_lot=(stock, quantity)), overlap_orders=lead >= cycle,
                  breakdown=[("reorder", "Reorder point", "재주문점", reorder),
                             ("buffer", "Safety stock", "안전 재고", safety),
                             ("demand", "Lead time demand", "조달 기간 수요", lead * rate)])


def ops_abc(task: MethodTask) -> MethodOutput:
    data = _observations(task).sort_values(["outcome", "series"], ascending=[False, True])
    if not data.series.is_unique or data.outcome.min() < 0 or data.outcome.sum() <= 0:
        raise SpecError("Supply unique item names and nonnegative usage values with a positive total")
    value = data.outcome.to_numpy(float)
    cumulative = value.cumsum() / value.sum()
    # As in the ABC/XYZ study, the crossing item belongs to the earlier class.
    a, b = (np.searchsorted(cumulative, task.limit("operations.value_cuts")) + 1) / len(data)
    curve = pd.DataFrame(dict(label=data.series.to_numpy(), value=value,
                              item_share=np.arange(1, len(data) + 1) / len(data), value_share=cumulative,
                              a_boundary=a, b_boundary=b))
    first, second = round(a * len(data)), round(b * len(data))
    return _study(task, dict(abc_share=(curve, 100 * a)), merged_cuts=a == b,
                  breakdown=[("items", "All items", "전체 품목", len(data)),
                             ("class_a", "Class A", "A 등급", first),
                             ("class_b", "Class B", "B 등급", second - first),
                             ("class_c", "Class C", "C 등급", len(data) - second)])


def geo_travel(task: MethodTask) -> MethodOutput:
    data, params = _observations(task), task.data.inputs.domain_params
    coverage = _ops_geo_geometry.travel(data, params)
    limit = max(params["minutes"])
    outside = (data.outcome > limit).sum()
    return _study(task, dict(travel_coverage=coverage), open_band=data.outcome.max() <= limit,
                  breakdown=[("destinations", "Destinations", "목적지", len(data) - 1),
                             ("inside", "Within range", "시간 이내", len(data) - 1 - outside),
                             ("outside", "Beyond range", "시간 초과", outside)])


def geo_territory(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    cells, share = _ops_geo_geometry.territory(data, task.data.inputs.boundary_path)
    served = cells.loc[cells.part == "territory", "site"].nunique()
    return _study(task, dict(territory_share=(cells, share)), empty_cell=served < len(data),
                  breakdown=[("area", "Area share (%)", "면적 비중 (%)", 100),
                             ("largest", "Largest territory", "최대 권역", share),
                             ("others", "Other territories", "나머지 권역", 100 - share)])


def text_nps(task: MethodTask) -> MethodOutput:
    scores = _observations(task).outcome
    # Standard NPS scale (SPC-316): 0–6 detractors, 7–8 passives, 9–10 promoters.
    if not scores.isin(range(11)).all():
        raise SpecError("Recommendation ratings must be whole numbers from zero to ten")
    counts = np.bincount(np.searchsorted([6, 8], scores), minlength=3)
    score = 100 * (counts[2] - counts[0]) / len(scores)
    bars = pd.DataFrame(dict(series=["Detractors", "Passives", "Promoters"], value=100 * counts / len(scores),
                             summary=score, n=len(scores), previous_nps=task.data.inputs.domain_params["previous_nps"]))
    result = _study(task, dict(nps_breakdown=(bars, score)), missing_band=(counts == 0).any(),
                    breakdown=[("respondents", "Respondents", "응답자", len(scores)),
                               ("detractors", "Detractors", "비추천", counts[0]),
                               ("passives", "Passives", "중립", counts[1]),
                               ("promoters", "Promoters", "추천", counts[2])])
    result.facts[0].type = "F04"
    return result


def _communities(pairs):
    """Greedy weighted modularity. Merge the pair with the largest positive gain."""
    words = sorted({term for pair in pairs for term in pair})
    index = {word: i for i, word in enumerate(words)}
    weights = np.zeros((len(words), len(words)))
    for (a, b), weight in pairs.items():
        i, j = index[a], index[b]
        weights[i, j] = weights[j, i] = weight
    degree = weights.sum(axis=1)
    gain = weights - np.outer(degree, degree) / degree.sum()
    groups = [[word] for word in words]
    while True:
        np.fill_diagonal(gain, 0)
        i, j = np.unravel_index(gain.argmax(), gain.shape)
        if gain[i, j] <= 0:
            break
        groups[i].extend(groups[j])
        groups[j].clear()
        gain[i] += gain[j]
        gain[:, i] = gain[i]
        gain[j] = gain[:, j] = 0
    return {word: i for i, group in enumerate(filter(bool, groups)) for word in group}


def text_words(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    minimum = task.data.inputs.domain_params["min_frequency"]
    if (data.outcome <= 0).any() or (data.outcome % 1 != 0).any():
        raise SpecError("Response frequencies must be positive whole counts")
    # Each respondent contributes once per unordered pair, even for repeated words.
    documents = [(set(re.findall(r"[^\W_]+", text.casefold())), int(n))
                 for text, n in zip(data.text.astype(str), data.outcome)]
    totals = Counter()
    for terms, n in documents:
        for term in terms:
            totals[term] += n
    keep = set(sorted(totals, key=lambda w: (-totals[w], w))[:task.limit("operations.word_limit")])
    counts = Counter()
    for terms, n in documents:
        for pair in combinations(sorted(terms & keep), 2):
            counts[pair] += n
    pairs = {pair: n for pair, n in sorted(counts.items()) if n >= minimum}
    if not pairs:
        raise SpecError("No word pairs meet the response frequency threshold")
    clusters = _communities(pairs)
    rows = [(a, b, n, clusters[a], clusters[b], minimum) for (a, b), n in pairs.items()]
    edges = pd.DataFrame(rows, columns=["source", "target", "weight", "source_cluster", "target_cluster",
                                        "min_frequency"])
    most, total = max(pairs.values()), int(data.outcome.sum())
    result = _study(task, dict(word_pairs=(edges, most)),
                    breakdown=[("responses", "Responses", "전체 응답", total),
                               ("with_pair", "With top pair", "최빈 단어쌍 포함", most),
                               ("without_pair", "Without top pair", "최빈 단어쌍 미포함", total - most)],
                    one_community=len(set(clusters.values())) == 1)
    result.facts[0].n = total
    return result
