"""Single-sheet summaries for paired observations, counts and uncertainty."""

import numpy as np
import pandas as pd
from scipy import stats

from ...specs import SpecError


def _study(data, labels, measures):
    frame = data[labels + measures].reset_index(drop=True)
    if frame.empty or frame.isna().any().any():
        raise SpecError("Study observations must be complete")
    try:
        frame = frame.astype({key: float for key in measures})
    except (TypeError, ValueError) as exc:
        raise SpecError("Expected numeric study measurements") from exc
    if not np.isfinite(frame[measures].to_numpy(dtype=float)).all():
        raise SpecError("Study measurements must be finite")
    return frame


def _check_level(level):
    if not 0 < level < 1:
        raise SpecError("The interval level must lie strictly between zero and one")


def mosaic(data):
    """Supply the full Cartesian table, retaining cells with zero observations."""
    frame = _study(data, ["group", "series"], [])
    cells = pd.crosstab(frame["group"], frame["series"])
    if min(cells.shape) < 2:
        raise SpecError("A mosaic needs variation in both categorical variables")
    expected = stats.contingency.expected_freq(cells)
    counts = cells.rename_axis("category").stack().reset_index(name="count")
    counts["residual"] = ((cells.to_numpy() - expected) / np.sqrt(expected)).ravel()
    return counts


def _pairs(data):
    pairs = _study(data, ["unit_id"], ["outcome", "paired_measurement"])
    if pairs.unit_id.duplicated().any():
        raise SpecError("Expected one before and after pair for each unit")
    return pairs.rename(columns={"outcome": "Before", "paired_measurement": "After"})


def paired(data, level):
    """Student interval on within-unit differences, ordered after minus before."""
    _check_level(level)
    pairs = _pairs(data)
    delta = pairs.After - pairs.Before
    if delta.nunique() < 2:
        raise SpecError("Paired differences must vary for a Student interval")
    mean = delta.mean()
    low, high = stats.t.interval(level, len(delta) - 1, loc=mean, scale=stats.sem(delta))
    return pairs.assign(difference=mean, lower=low, upper=high, interval_level=level)


def raincloud(data):
    pairs = _pairs(data)
    if min(pairs.Before.nunique(), pairs.After.nunique()) < 2:
        raise SpecError("Each raincloud sample needs variation")
    return pairs.melt(id_vars="unit_id", var_name="group", value_name="value")


def eye(data, level):
    """Quantile limits describe observation spread, not uncertainty in the mean."""
    _check_level(level)
    frame = _study(data, ["group"], ["outcome"]).rename(columns={"outcome": "value"})
    by_group = frame.groupby("group", observed=True)["value"]
    if by_group.nunique().min() < 2:
        raise SpecError("Every density group needs variation")
    tail = (1 - level) / 2
    return frame.assign(interval_level=level, lower=by_group.transform("quantile", tail),
                        upper=by_group.transform("quantile", 1 - tail))


def exceedance(data, threshold):
    sample = _study(data, [], ["outcome"]).outcome
    if sample.nunique() < 2 or not np.isfinite(threshold):
        raise SpecError("Exceedance needs variation and a finite threshold")
    return pd.DataFrame({"value": sample, "threshold": threshold, "probability": (sample > threshold).mean()})


def ellipse(data, level):
    """Normal covariance contours for observations, based on the unbiased sample covariance."""
    _check_level(level)
    frame = _study(data, ["group"], ["outcome", "reference"]).rename(columns={"outcome": "x", "reference": "y"})
    radius_squared = stats.chi2.ppf(level, df=2)
    contours = []
    for _, group in frame.groupby("group", sort=False, observed=True):
        points = group[["x", "y"]].to_numpy()
        center = points.mean(axis=0)
        if len(points) < 3 or np.linalg.matrix_rank(points - center) < 2:
            raise SpecError("Each ellipse needs at least three non-collinear points")
        variances, axes = np.linalg.eigh(np.cov(points.T))
        if not np.isfinite(variances).all() or variances.min() <= 0:
            raise SpecError("An ellipse needs a positive definite covariance matrix")
        height, width = 2 * np.sqrt(radius_squared * variances)
        angle = np.degrees(np.arctan2(axes[1, 1], axes[0, 1]))
        contours.append(group.assign(center_x=center[0], center_y=center[1], width=width,
                                     height=height, angle=angle, interval_level=level))
    return pd.concat(contours).sort_index()
