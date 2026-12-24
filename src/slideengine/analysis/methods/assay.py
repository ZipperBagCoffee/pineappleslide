"""Assay precision, calibration and potency on one microplate."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import expit
from scipy.stats import t
from statsmodels.regression.linear_model import OLS

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask


def _response(log_x, left, right, midpoint, hill):
    # Positive Hill coefficient fixes the parameter order. Either direction is possible.
    return left + (right - left) * expit(hill * (log_x - midpoint))


def _gradient(log_x, left, right, midpoint, hill):
    offset = log_x - midpoint
    weight = expit(hill * offset)
    change = (right - left) * weight * (1 - weight)
    return np.column_stack((1 - weight, weight, -hill * change, offset * change))


def _potency(wells, level, unit):
    x, y = wells.predictor.to_numpy(float), wells.outcome.to_numpy(float)
    if (x <= 0).any() or len(np.unique(x)) < 4 or len(x) <= 4 or np.ptp(y) == 0:
        raise SpecError("A four-parameter fit needs four distinct positive doses, varying signal and residual degrees of freedom")
    log_x = np.log(x)
    start = (y[x == x.min()].mean(), y[x == x.max()].mean(), np.median(log_x), 1.)
    try:
        pars, covariance = curve_fit(_response, log_x, y, p0=start, jac=_gradient,
                                     bounds=([-np.inf, -np.inf, -np.inf, 0], np.inf))
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        raise SpecError("The logistic dose response could not be fitted") from exc
    left, right, midpoint, hill = pars
    if (not np.isfinite(covariance).all() or np.linalg.matrix_rank(_gradient(log_x, *pars)) < len(pars)
            or not log_x.min() <= midpoint <= log_x.max()):
        raise SpecError("Dose response requires an identifiable midpoint within the observed dose range")

    # Append the fitted midpoint as a distinct, explicitly marked row. Replicates stay individual.
    ec50 = np.exp(midpoint)
    grid = np.r_[log_x, midpoint]
    predicted = _response(grid, *pars)
    gradient = _gradient(grid, *pars)
    variance = np.einsum("ij,ij->i", gradient @ covariance, gradient)
    critical = t.ppf((1 + level) / 2, len(x) - len(pars))
    half = critical * np.sqrt(np.maximum(variance, 0))
    table = pd.DataFrame(dict(x=np.r_[x, ec50], y=np.r_[y, predicted[-1]], fit=predicted,
                              lower=predicted - half, upper=predicted + half,
                              band_label="Mean response confidence band", ec50=np.arange(len(grid)) == len(x)))
    margin = critical * np.sqrt(covariance[2, 2])
    ci = np.exp([midpoint - margin, midpoint + margin])
    if not np.isfinite(ci).all():
        raise SpecError("The dose response midpoint interval is unbounded")
    fact = FactDraft("potency", "F01", "Half-maximal effective concentration", ec50, unit,
                     decimals=3, n=len(x), ci=tuple(ci), ci_level=level, ci_kind="confidence",
                     params=dict(left=left, right=right, hill=hill, log_midpoint=midpoint,
                                 interval_level=level, model="Four-parameter logistic"))
    return fact, table.sort_values("x", ignore_index=True)


def _standards(wells, level, multiplier, params):
    x, y = wells.predictor.to_numpy(float), wells.outcome.to_numpy(float)
    if len(x) <= 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise SpecError("Calibration needs varying concentrations and signals with residual degrees of freedom")
    regression = OLS(y, np.column_stack((np.ones(len(x)), x))).fit()
    intercept, slope = regression.params
    if np.linalg.matrix_rank(regression.model.exog) < 2 or regression.rsquared <= 0 or slope == 0:
        raise SpecError("Calibration requires a nonzero slope")
    lower, upper = regression.get_prediction().conf_int(alpha=1 - level).T
    table = pd.DataFrame(dict(x=x, y=y, fit=regression.fittedvalues, lower=lower, upper=upper,
                              band_label="Mean signal confidence band"))
    # ICH Q2(R2), standard deviation of the linear response and slope.
    lod = multiplier * np.sqrt(regression.mse_resid) / abs(slope)
    unit = "/".join(filter(None, (params["unit"], params["dose_unit"])))
    fact = FactDraft("calibration_line", "F01", "Calibration slope", slope, unit, decimals=3,
                     n=len(x), ci=tuple(regression.conf_int(alpha=1 - level)[1]), ci_level=level,
                     ci_kind="confidence", params=dict(model="OLS", intercept=intercept,
                     interval_level=level, r_squared=regression.rsquared, lod=lod,
                     lod_multiplier=multiplier, lod_unit=params["dose_unit"]))
    return fact, table.sort_values("x", ignore_index=True)


def assay(task: MethodTask) -> MethodOutput:
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    wells = task.data.frame[list(columns)].rename(columns=columns).copy()
    if not wells.group.isin(["positive", "negative", "sample", "dose", "standard"]).all():
        raise SpecError("Unknown assay well group")
    if (wells.predictor < 0).any():
        raise SpecError("Concentrations must be nonnegative")
    if (wells["count"] < 1).any() or (wells["count"] % 1 != 0).any() or wells.duplicated(["series", "count"]).any():
        raise SpecError("Plate coordinates need unique wells with positive integer column numbers")
    positive, negative = (wells.loc[wells.group == group, "outcome"] for group in ("positive", "negative"))
    if min(len(positive), len(negative)) < 2 or positive.mean() == negative.mean():
        raise SpecError("Assay quality requires replicated positive and negative controls with distinct means")
    # Zhang, Chung & Oldenburg (1999), control separation with three sample SDs on each side.
    gap = abs(positive.mean() - negative.mean())
    z_prime = 1 - 3 * (positive.std(ddof=1) + negative.std(ddof=1)) / gap
    plate = pd.DataFrame(dict(row=wells.series, column=wells["count"].astype(int), value=wells.outcome,
                              controls=wells.group.isin(["positive", "negative"])))
    plate = plate.sort_values(["row", "column"], ignore_index=True)
    quality = FactDraft("plate_signal", "F01", "Control separation Z-prime", z_prime, decimals=3,
                        n=len(positive) + len(negative), params=dict(positive_mean=positive.mean(),
                        negative_mean=negative.mean(), positive_sd=positive.std(), negative_sd=negative.std()))
    level, params = task.limit("confidence_level"), task.data.inputs.domain_params
    potency, curve = _potency(wells[wells.group == "dose"], level, params["dose_unit"])
    calibration, line = _standards(wells[wells.group == "standard"], level, task.limit("biomed.lod_multiplier"), params)
    dose_unit, signal_unit = params["dose_unit"], params["unit"]
    dose_suffix = f" ({dose_unit})" if dose_unit else ""
    signal_suffix = f" ({signal_unit})" if signal_unit else ""
    for fact in (potency, calibration):
        fact.params.update(dose_unit=dose_unit, signal_unit=signal_unit,
                           dose_label="Dose" + dose_suffix, concentration_label="Concentration" + dose_suffix,
                           signal_label="Signal" + signal_suffix)
    return MethodOutput([potency, calibration, quality],
                        dict(potency=curve, calibration_line=line, plate_signal=plate),
                        stats=dict(z_prime=z_prime, r_squared=calibration.params["r_squared"],
                                   lod=calibration.params["lod"]))
