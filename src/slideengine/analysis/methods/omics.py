"""Table L. Differential expression and pathway enrichment on a normalized gene panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, ttest_ind_from_stats
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import fdrcorrection

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask


def _contrast(data, pseudocount, fdr):
    """Welch tests on log expression, with one BH family across the entire panel."""
    logged = np.log2(data.outcome + pseudocount)
    by_arm = logged.groupby([data.gene, data.predictor], observed=True).agg(["size", "mean", "std"])
    arms = by_arm.unstack()
    if set(arms["size"].columns) != {0, 1} or not arms["size"].ge(2).all().all():
        raise SpecError("Each gene needs at least two observations in each arm (0 and 1)")
    means, sd, n = arms["mean"], arms["std"], arms["size"]
    change = means[1] - means[0]
    # A gene absent from both arms provides no evidence of a difference.
    fixed = (sd == 0).all(axis=1)
    if (fixed & change.ne(0)).any():
        raise SpecError("Welch inference needs variation in at least one arm for genes that differ")
    p = np.ones(len(arms))
    if not fixed.all():
        p[~fixed] = ttest_ind_from_stats(
            means[1][~fixed], sd[1][~fixed], n[1][~fixed],
            means[0][~fixed], sd[0][~fixed], n[0][~fixed], equal_var=False).pvalue
    hits, q = fdrcorrection(p, alpha=fdr)
    # BH step-up boundary on the raw p scale. With no hits show the first-rank threshold.
    critical = fdr * max(1, hits.sum()) / len(p)
    group = np.where(hits, np.where(change > 0, "Up", "Down"), "Other")
    volcano = pd.DataFrame(dict(gene=arms.index, log2_fc=change.to_numpy(),
                                neg_log10_p=-np.log10(np.maximum(p, np.finfo(float).tiny)),
                                p_value=p, q_value=q, group=group, bh_cutoff=-np.log10(critical)))
    ma = volcano[["gene", "log2_fc", "group"]].copy()
    ma["mean_log"] = means.mean(axis=1).to_numpy()
    # Fit once per distinct intensity to keep the smooth line single-valued at ties.
    trend = ma.groupby("mean_log").log2_fc.mean()
    if len(trend) >= 3:  # local linear fit and a neighbour on each side
        trend[:] = lowess(trend, trend.index, return_sorted=False)
    ma["smooth"] = ma.mean_log.map(trend)
    return volcano, ma, hits


def _enrichment(gene_pathways, hits, top_n):
    """One-sided hypergeometric overrepresentation, adjusting before taking the top terms."""
    terms = hits.groupby(gene_pathways, observed=True).agg(count="sum", genes="size")
    total = int(hits.sum())
    if not total:  # The fold relative to a zero background hit rate is undefined.
        return pd.DataFrame(columns=["pathway", "fold", "count", "neg_log10_fdr"])
    p = hypergeom.sf(terms["count"] - 1, len(hits), total, terms.genes)
    _, q = fdrcorrection(p)
    terms["fold"] = (terms["count"] / terms.genes) / (total / len(hits))
    terms["neg_log10_fdr"] = -np.log10(np.maximum(q, np.finfo(float).tiny))
    terms = terms[terms["count"] > 0].sort_values(["neg_log10_fdr", "fold"], ascending=False)
    return terms.head(top_n).drop(columns="genes").rename_axis("pathway").reset_index()


def omics(task: MethodTask) -> MethodOutput:
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    data = task.data.frame[list(columns)].rename(columns=columns)
    params = task.data.inputs.domain_params
    if (data.outcome < 0).any():
        raise SpecError("Normalized expression must be nonnegative")
    if not data.outcome.gt(0).any():
        raise SpecError("At least one gene must have detectable expression")
    membership = data.groupby("gene", observed=True).series
    if membership.nunique().ne(1).any():
        raise SpecError("Each gene requires one pathway assignment")
    volcano, ma, hits = _contrast(data, params["pseudocount"], params["fdr"])
    pathways = _enrichment(membership.first(), pd.Series(hits, index=volcano.gene), params["top_n"])
    # Workbook scatter series need contiguous rows. Keep first-seen colours and gene order within each series.
    order = np.argsort(pd.factorize(volcano.group, sort=False)[0], kind="stable")
    volcano = volcano.iloc[order].reset_index(drop=True)
    ma = ma.iloc[order].reset_index(drop=True)
    cells = data.assign(detected=data.outcome > 0).groupby(
        ["series", "gene", "group"], observed=True).agg(
            fraction=("detected", "mean"), mean_expression=("outcome", "mean"))
    cells = cells.droplevel("series").rename_axis(["gene", "cell_type"]).reset_index()
    facts = [
        FactDraft("volcano", "F01", "Genes passing the BH threshold", int(hits.sum()), decimals=0,
                  n=len(volcano), params=dict(params, adjustment="Benjamini-Hochberg")),
        FactDraft("ma_plot", "F01", "Largest absolute log fold change", ma.log2_fc.abs().max(),
                  decimals=2, n=len(ma), params=dict(pseudocount=params["pseudocount"])),
        FactDraft("expression_cells", "F01", "Highest gene and cell type mean expression",
                  cells.mean_expression.max(), decimals=2, n=len(cells)),
    ]
    if not pathways.empty:
        facts.append(FactDraft("pathways", "F01", "Fold enrichment of the top pathway",
                               pathways.fold.iat[0], decimals=2, n=membership.ngroups,
                               params=dict(params, pathway=pathways.pathway.iat[0], hits=int(hits.sum()))))
    return MethodOutput(facts, dict(volcano=volcano, ma_plot=ma, expression_cells=cells, pathways=pathways),
                        stats={"hits": int(hits.sum())})
