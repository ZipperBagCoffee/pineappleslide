"""Distribution diagnostics on an explicitly identified raw measurement (doc 18 MTH-024)."""

import numpy as np
import pandas as pd
from scipy import stats

from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable


def normality(task: MethodTask) -> MethodOutput:
    field = task.measure.field
    values = task.complete(field)[field].to_numpy(float)
    n = len(values)
    if n < 3 or not np.isfinite(values).all() or not np.ptp(values):  # Shapiro-Wilk, doc 18 MTH-024
        raise NotApplicable("normality needs at least three finite, nonconstant observations")
    if n <= task.limit("capability.shapiro_n_max"):
        test, result = "Shapiro-Wilk", stats.shapiro(values)
    else:
        test, result = "D'Agostino-Pearson", stats.normaltest(values)
    qq, ordered = stats.probplot(values, fit=False)
    tables = {"normal_qq": pd.DataFrame({"normal_quantile": qq, "observed": ordered})}
    facts = [FactDraft(key="normality", type="F13", definition=f"{test} statistic for raw {field}",
        number=result.statistic, decimals=4, n=n,
        params={"test": test, "p_value": result.pvalue, "skewness": stats.skew(values),
                "excess_kurtosis": stats.kurtosis(values), "sample": "raw"})]
    limitations = []

    def profile(key, name, x, y):
        if not np.isfinite(y).all():
            limitations.append(f"The {name} profile could not be evaluated across the grid.")
            return
        best = int(np.argmax(y))
        tables[key] = pd.DataFrame({"shape": x, "correlation": y})
        facts.append(FactDraft(key=key, type="F13", definition=f"{name} at peak probability plot correlation for {field}",
            number=x[best], decimals=2, n=n, params={"correlation": y[best], "grid": [x[0], x[-1], len(x)]}))

    # Profile grids follow the Weibull and Box-Cox examples in draw/_samples_items.py.
    profile("ppcc", "Weibull shape", *stats.ppcc_plot(values, 0.5, 4.5, N=41, dist="weibull_min"))
    if np.all(values > 0):
        profile("boxcox", "Box-Cox exponent", *stats.boxcox_normplot(values, -2, 2, N=41))
    else:
        limitations.append("Box-Cox requires positive readings. No values were shifted or dropped.")
    return MethodOutput(facts=facts, tables=tables, limitations=limitations,
                        stats={"normality_p": result.pvalue})
