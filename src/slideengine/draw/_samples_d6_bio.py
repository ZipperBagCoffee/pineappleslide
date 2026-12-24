"""Single-sheet synthetic clinical and molecular gallery studies."""

import numpy as np
import pandas as pd


def _sample(data, *roles):
    return data, {role: role for role in roles}


def consort_flow(options):
    data = pd.DataFrame(dict(stage=["Allocated", "Treated", "Analysed"] * 2,
                             group=["Arm A"] * 3 + ["Arm B"] * 3, count=[120, 112, 108, 120, 117, 110],
                             reason=["", "Declined", "Lost to follow-up", "", "Ineligible", "Withdrew"]))
    return _sample(data, "stage", "group", "count", "reason")


def nomogram(options):
    rows = []
    for part, variable, maximum, values in [
        ("reference", "Points", 100, range(0, 101, 10)),
        ("predictor", "Age", 100, range(30, 81, 10)),
        ("predictor", "Marker", 60, [0, 2, 4, 6]),
        ("total", "Probability", 160, [.04, .09, .20, .41, .66, .84, .94]),
    ]:
        rows.extend((part, variable, v, p) for v, p in zip(values, np.linspace(0, maximum, len(values))))
    return _sample(pd.DataFrame(rows, columns=["part", "variable", "value", "points"]),
                   "variable", "value", "points")


def ae_dot_forest(options):
    a, b = np.array([.28, .22, .06, .18, .12]), np.array([.12, .30, .03, .06, .14])
    data = pd.DataFrame(dict(event=["Nausea", "Fatigue", "Headache", "Rash", "Cough"],
                             rate_a=a, rate_b=b, risk_difference=a - b, lower=a - b - .09, upper=a - b + .09))
    return _sample(data, *data.columns)


def manhattan(options):
    rng = np.random.default_rng(310)
    data = pd.DataFrame(dict(chromosome=np.repeat(list("ABCDEF"), 80), position=np.tile(np.arange(1, 81), 6),
                             p_value=rng.uniform(size=480), threshold=4, label=""))
    data.loc[[97, 301], "p_value"] = [1e-6, 3e-8]
    data.loc[[97, 301], "label"] = ["Locus A", "Locus B"]
    return _sample(data, "chromosome", "position", "p_value")


def gsea_running_score(options):
    rank = np.arange(1, 81)
    metric = np.linspace(3, -2, len(rank))
    hit = np.isin(rank, [3, 4, 8, 13, 17, 18, 21, 22, 27, 36, 39, 56, 71])
    weight = hit * abs(metric)
    score = np.cumsum(weight / weight.sum() - (~hit) / (~hit).sum())
    data = pd.DataFrame(dict(rank=rank, running_score=score, in_set=hit.astype(int), rank_metric=metric,
                             nes=1.57, fdr=.023))
    return _sample(data, "rank", "running_score", "in_set", "rank_metric")


def oncoprint(options):
    rows = []
    for gene, codes in zip(["APC", "KRAS", "EGFR", "PTEN"], ["1020102110", "0200303010", "2030100000", "0030000100"]):
        for sample, code in zip("ABCDEFGHIJ", codes):
            rows.append((gene, sample, ["Wild type", "Mutation", "Gain", "Loss"][int(code)]))
    data = pd.DataFrame(rows, columns=["gene", "sample", "alteration"])
    return _sample(data, *data.columns)


def sequence_logo(options):
    rows = []
    for i, bases in enumerate(["AAACCGGT", "CCCCCCCG", "AGGGGGGG", "TTTTTTTT", "AACCGTTT", "AAAAAACC"], 1):
        freq = np.array([bases.count(s) / len(bases) for s in "ACGT"])
        info = 2 + sum(p * np.log2(p) for p in freq if p > 0)
        rows.extend((i, s, p * info) for s, p in zip("ACGT", freq))
    data = pd.DataFrame(rows, columns=["position", "symbol", "information"])
    return _sample(data, *data.columns)


def circos(options):
    data = pd.DataFrame(dict(chromosome=list("AABBCCDD"), start=[10, 50, 15, 70, 5, 42, 24, 67],
                             end=[25, 70, 22, 100, 26, 55, 39, 85], target_chromosome=list("CDCADDAB"),
                             target_position=[32, 64, 12, 23, 74, 14, 62, 19], value=[1, -1, 1, 1, -1, 1, -1, -1]))
    return _sample(data, "chromosome", "start", "end", "target_chromosome", "value")


SAMPLES = {factory.__name__: factory for factory in (
    consort_flow, nomogram, ae_dot_forest, manhattan, gsea_running_score, oncoprint, sequence_logo, circos,
)}
