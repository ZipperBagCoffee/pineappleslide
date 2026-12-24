"""Synthetic gallery examples of the six single-sheet analysis forms."""

import numpy as np
import pandas as pd


def acf_bar(options):
    kind = options.get("kind", "acf")
    lag = np.arange(-12 if kind == "ccf" else 1, 13)
    if kind == "ccf":
        y = .78 * np.cos((lag - 3) / 2) * np.exp(-.2 * abs(lag - 3))
    elif kind == "pacf":
        y = np.array([.67, -.43, .11, -.04, .05, .1, -.16, .09, -.05, .03, .09, -.07])
    else:
        y = .92 * np.cos(lag / 2.4) * np.exp(-.1 * lag)
    data = pd.DataFrame(dict(lag=lag, correlation=y, band=.196))
    return data, dict(time="lag", value="correlation")


def segmented_line(options):
    t = np.arange(40)
    post = t >= 24
    trend = 50 + .35*t
    y = trend + 2*np.cos(t * 1.8)
    fields = dict(x="time", y="value")
    if options.get("style") == "spaghetti":
        curves = {"Treated": 2*np.sin(t) + post*(t - 18)}
        curves.update({f"Region {i}": 3*np.sin(t / (i + 1)) + .08*i*np.cos(t)
                       for i in range(1, 10)})
        data = pd.concat([pd.DataFrame(dict(time=t, value=z, post=post, series=k))
                          for k, z in curves.items()], ignore_index=True)
        return data, dict(fields, series="series")
    if options.get("segment_line") == "mean":
        level = np.where(post, 62, 50)
        data = pd.DataFrame(dict(time=t, post=post, value=level + 2*np.cos(t * 1.8), segment_fit=level))
    else:
        effect = post * (.7*t - 9)
        data = pd.DataFrame(dict(time=t, post=post, value=y + effect, segment_fit=trend + effect,
                                 counterfactual=np.where(post, trend, np.nan)))
    return data, fields


def calibration_curve(options):
    p = np.arange(1, 10) / 10
    data = pd.DataFrame(dict(predicted=p, observed=[.06, .16, .23, .32, .39, .51, .59, .72, .85]))
    if options.get("histogram"):
        data["bin_center"], data["bin_width"] = p, .1
        data["count"] = [60, 36, 30, 15, 12, 10, 6, 4, 2]
    return data, dict(predicted="predicted", observed="observed")


def causal_impact_panels(options):
    t = np.arange(40)
    post = t >= 24
    prediction = 100 + t/3 + 2*np.sin(t)
    effect = np.cos(t * 2) + post * (.5*t - 7)
    cumulative = (effect * post).cumsum()
    width = 2*np.sqrt(post.cumsum())
    data = pd.DataFrame(dict(time=t, post=post, observed=prediction + effect, counterfactual=prediction,
                             lower=prediction - 2, upper=prediction + 2, effect=effect,
                             effect_lower=effect - 2, effect_upper=effect + 2, cumulative=cumulative,
                             cumulative_lower=cumulative - width, cumulative_upper=cumulative + width))
    return data, {key: key for key in ("time", "observed", "counterfactual", "lower", "upper")}


def cumulative_gain_curve(options):
    share = np.linspace(0, 1, 51)
    data = pd.DataFrame(dict(share=share, gain=1-(1-share)**3, random=share, perfect=np.minimum(share*3, 1),
                             lift=3-3*share+share**2, score=1-share, label=share < .35))
    fields = {"score": "score", "label": "label"}
    if options.get("kind") == "cap":
        data["perfect"] = np.minimum(share / .2, 1)
        data["gain"] = 1 - (1 - share)**4
        data["accuracy_ratio"] = (np.trapezoid(data.gain - share, share) /
                                  np.trapezoid(data.perfect - share, share))
    if options.get("kind") == "uplift":
        data["gain"] = 60*share + 28*np.sin(np.pi*share)
        data["random"] = 60*share
        data["qini"] = np.trapezoid(data["gain"] - data["random"], share)
        data["treatment"] = np.arange(len(share)) % 2
        fields["treatment"] = "treatment"
    return data, fields


def specification_curve(options):
    t = np.arange(16)
    y = .3 + .2*np.sin(2*t) + .01*t
    data = pd.DataFrame(dict(specification=[f"Model {i}" for i in t], estimate=y, lower=y-.18,
                             upper=y+.18, main=t == 0, choice_region=t % 2, choice_income=t//2 % 2,
                             choice_age=t//4 % 2, choice_tenure=t//8))
    return data, {key: key for key in ("specification", "estimate", "lower", "upper")}


SAMPLES = {"acf_bar": acf_bar, "segmented_line": segmented_line, "calibration_curve": calibration_curve,
           "causal_impact_panels": causal_impact_panels, "cumulative_gain_curve": cumulative_gain_curve,
           "specification_curve": specification_curve}
