"""Table J. One paired rating per response or one pre-tagged document per row."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask


def survey(task: MethodTask) -> MethodOutput:
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    data = task.data.frame[list(columns)].rename(columns=columns)
    ratings = task.limit("operations.ratings")
    if not data[["outcome", "score"]].isin(ratings).all().all():
        raise SpecError("Performance and importance must use the declared Likert scale")
    counts = pd.crosstab(data.series, data.outcome).reindex(columns=ratings, fill_value=0)
    sizes = counts.sum(axis=1)
    shares = counts.div(sizes, axis=0) * 100
    half = len(ratings) // 2
    net = shares[ratings[-half:]].sum(axis=1) - shares[ratings[:half]].sum(axis=1)
    likert = shares.rename_axis("item").reset_index().melt(
        id_vars="item", var_name="rating", value_name="share")
    likert["rating"] = pd.Categorical(likert.rating, ratings, ordered=True).rename_categories(
        ["Poor", "Fair", "Average", "Good", "Excellent"])
    likert.attrs["scale"] = "likert"
    likert["net"] = likert["item"].map(net)
    likert["n"] = likert["item"].map(sizes)

    cells = data.groupby(["series", "group"]).outcome.agg(mean_score="mean", n="size").reset_index()
    cells["overall_mean"] = data.outcome.mean()
    cells["min_n"] = task.data.inputs.domain_params["min_n"]
    visible = cells.n >= cells.min_n
    if not visible.any():
        raise SpecError("No survey cells meet min_n")
    ipa = data.groupby("series", as_index=False).agg(performance=("outcome", "mean"),
                                                      importance=("score", "mean"))
    ipa["x_split"] = ipa.performance.mean()
    ipa["y_split"] = ipa.importance.mean()
    priority = (ipa.performance < ipa.x_split) & (ipa.importance > ipa.y_split)
    facts = [
        FactDraft("likert", "F01", "Highest net positive score", net.max(), "pp", 1, len(data), aggregation="count"),
        FactDraft("survey_cells", "F01", "Lowest visible group rating",
                  cells.loc[visible, "mean_score"].min(), decimals=2, n=len(data)),
        FactDraft("ipa", "F01", "Items with high importance and low performance",
                  priority.sum(), decimals=0, n=len(ipa)),
    ]
    return MethodOutput(facts, dict(likert=likert, survey_cells=cells, ipa=ipa),
                        stats={"small_cells": bool((~visible).any())})


def topics(task: MethodTask) -> MethodOutput:
    """Whitespace-separated, stopword-filtered tokens. Each document has one topic."""
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    data = task.data.frame[list(columns)].rename(columns=columns)
    params = task.data.inputs.domain_params
    if not data.outcome.between(-1, 1).all():
        raise SpecError("Sentiment must lie between -1 and 1")
    terms = data.text.astype(str).str.casefold().str.split()
    if terms.str.len().eq(0).any():
        raise SpecError("Every document needs at least one retained term")
    tokens = data.assign(term=terms).explode("term")
    freq = pd.crosstab(tokens.term, tokens.group)
    if freq.shape[1] != 2 or len(freq) < 2:
        raise SpecError("Keyness needs two groups and at least two distinct terms")
    # Symmetric Dirichlet prior over the full vocabulary, before top-N selection.
    adjusted = freq + params["smoothing"]
    odds = np.log(adjusted / (adjusted.sum() - adjusted))
    contrast = odds.iloc[:, 0] - odds.iloc[:, 1]
    top = params["top_n"]
    words = freq.sum(axis=1).nlargest(top).rename("frequency").reset_index()
    keyness = pd.DataFrame(dict(first=freq.iloc[:, 0], second=freq.iloc[:, 1], log_odds=contrast))
    keyness = keyness.loc[contrast.abs().nlargest(top).index].reset_index()

    counts = pd.crosstab(data.time, data.series)
    prevalence = counts.div(counts.sum(axis=1), axis=0).mul(100).reset_index().melt(
        id_vars="time", var_name="topic", value_name="share")
    weights = tokens.groupby(["series", "term"]).size().rename("frequency").reset_index()
    weights["weight"] = 100 * weights.frequency / weights.groupby("series").frequency.transform("sum")
    weights = weights.sort_values(["series", "weight"], ascending=[True, False])
    weights = weights.groupby("series").head(params["terms_per_topic"]).reset_index(drop=True)
    trend = data.groupby(["group", "time"], as_index=False).outcome.mean()[["time", "group", "outcome"]]
    trend["documents"] = trend.time.map(counts.sum(axis=1))
    facts = [
        FactDraft("word_counts", "F01", "Most frequent term count", words.frequency.iat[0],
                  decimals=0, n=len(data), params={"documents": len(data)}),
        FactDraft("keyness", "F01", "Strongest signed term contrast", keyness.log_odds.iat[0],
                  decimals=2, n=len(data), params={"first": freq.columns[0], "second": freq.columns[1],
                                                  "smoothing": params["smoothing"]}),
        FactDraft("prevalence", "F01", "Largest final topic share", counts.iloc[-1].max() * 100 /
                  counts.iloc[-1].sum(), "%", 1, len(data)),
        FactDraft("topic_words", "F01", "Largest within-topic term share", weights.weight.max(),
                  "%", 1, len(data)),
        FactDraft("sentiment", "F01", "Highest final group sentiment",
                  trend.loc[trend.time == trend.time.max(), "outcome"].max(), decimals=2, n=len(data)),
    ]
    return MethodOutput(facts, dict(word_counts=words, keyness=keyness, prevalence=prevalence,
                                    topic_words=weights, sentiment=trend))
