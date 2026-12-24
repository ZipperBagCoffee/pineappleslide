"""Synthetic, deterministic examples of the result tables supplied to drawing functions.

These are illustrations, including their model settings and diagnostics. The renderer
receives the coordinates, intervals, fitted values and annotations, never a raw model.
"""
import math

import numpy as np
import pandas as pd

SAMPLES = {}  # archetype defaults live in _samples_t*.py
ITEMS = {}


def examples(*numbers):
    def register(function):
        for number in numbers:
            key = f"CH-{number:04d}"
            if key in ITEMS:
                raise ValueError(key)
            ITEMS[key] = function
        return function
    return register


def _xy(xlabel, x, ylabel, y, **options):
    frame = pd.DataFrame({xlabel: x, ylabel: y})
    return frame, {"x": xlabel, "y": ylabel}, dict(x_label=xlabel, **options)


def _series(xlabel, x, ylabel, curves, **options):
    frame = pd.concat([pd.DataFrame({xlabel: x, ylabel: y, "Series": name})
                       for name, y in curves.items()], ignore_index=True)
    return frame, dict(x=xlabel, y=ylabel, series="Series"), dict(x_label=xlabel, **options)


def _levels(frame, key, *values):
    frame[key] = pd.Series(values, index=frame.index[:len(values)])


@examples(1085)
def parallel_trends(item, default):
    time = np.arange(24)
    post = time >= 15
    control = 25 + time/2 + np.sin(time)
    data, fields, options = _series("Week", time, "Sales",
                                     {"Treated": control + 3 + 6*post, "Control": control})
    data["post"] = np.tile(post, 2)
    return data, fields, options


@examples(1088)
def density_jump(item, default):
    # Synthetic local density estimates on either side, on the same scale as the histogram.
    data = pd.DataFrame({"Running score": np.linspace(-2, 2, 240, endpoint=False),
                         "cutoff": 0., "bin_width": .25})
    data["fit_side"] = ["left"] * 120 + ["right"] * 120
    data["fit_x"] = np.r_[np.linspace(-2, 0, 120), np.linspace(0, 2, 120)]
    data["fit_density"] = .25
    data["fit_lower"], data["fit_upper"] = .18, .32
    return data, {"value": "Running score"}, {"density": True}


@examples(1090)
def synthetic_path(item, default):
    time = np.arange(36)
    post = time >= 20
    synthetic = 60 + .5*time + 4*np.cos(time/2)
    actual = synthetic + np.sin(time) - post * (time - 15)
    data = pd.DataFrame(dict(time=pd.Series(time), post=post, actual=actual, synthetic=synthetic,
                             donor=pd.Series(["North", "West", "East"]), weight=pd.Series([.55, .35, .10])))
    return data, dict(x="time", y="actual", y2="synthetic"), {}


@examples(79)
def automation_priorities(item, default):
    frame = pd.DataFrame({"Task": ["Imports", "Billing", "Alerts", "Reports", "Backups", "Routing", "Sync", "Logs"],
                          "Build time (days)": [2, 4, 5, 8, 12, 14, 16, 19],
                          "Hours saved per week": [6, 17, 12, 3, 18, 7, 2, 14]})
    x, y = frame["Build time (days)"], frame["Hours saved per week"]
    _levels(frame, "Median days", x.median())
    _levels(frame, "Median hours", y.median())
    slow, high = x >= x.median(), y >= y.median()
    frame["Priority"] = np.select([slow & high, slow, high], ["Plan", "Defer", "Do first"], "Fit in")
    return frame, dict(x=x.name, y=y.name, label="Task", x_split="Median days",
                       y_split="Median hours", quadrant="Priority"), {}


@examples(1005, 1006, 1081, 1083, 1121, 1171, 1183, 2042, 2080, 2081, 2082, 2083, 2098, 2103)
def profiles(item, default):
    key = item.id
    if key in ("CH-1005", "CH-1006"):
        if key == "CH-1005":
            x = np.linspace(0.5, 4.5, 41)
            label, y = "Weibull shape", 0.995 - 0.063 * np.log(x / 2.1)**2
        else:
            x = np.linspace(-2, 2, 41)
            label, y = "Box-Cox power (lambda)", 0.998 - 0.033 * (x - 0.3)**2
        a, f, o = _xy(label, x, "Probability plot correlation", y)
        a["maximum"] = y == y.max()
        return a, f, o
    if key == "CH-1081":
        x = np.arange(1, 15)
        # Cumulative treatment share. Two-sided, one degree of freedom.
        n = x * 1000
        treated = np.cumsum([501, 487, 518, 490, 506, 490, 479, 473, 451, 457, 471, 458, 461, 471])
        p = math.erfc(abs(treated[-1] - n[-1]/2) / math.sqrt(n[-1]/2))
        return _series(f"Day   |   SRM p = {p:.4g}   |   alert below 0.001", x,
                       "Cumulative treatment share (%)", {"Designed": 50, "Observed": 100 * treated / n})
    if key == "CH-1083":
        x = np.arange(1, 31)
        return _xy("Duration (days)   |   80% power, alpha 0.05", x, "Minimum detectable lift (pp)",
                   5 / np.sqrt(x), reference_lines=[dict(label="Target 1.5 pp", value=1.5)])
    if key == "CH-1121":
        x = np.linspace(0.01, 0.65, 65)
        odds = x / (1 - x)
        return _series("Threshold probability", x, "Net benefit",
                       {"Model": .27 * (1-x)**2 - .07 * odds * (1-x)**3,
                        "treat_all": .3 - .7*odds, "treat_none": 0})
    if key == "CH-1171":
        x = pd.date_range("2025-01-01", periods=12, freq="MS")
        return _xy("Month   |   Reference Q4 2024   |   internal policy thresholds", x,
                   "Population stability index", [.04,.06,.05,.08,.12,.14,.13,.17,.19,.22,.28,.27])
    if key == "CH-1183":
        x = np.arange(1, 11)
        a, f, o = _xy("Number of clusters (k)", x, "Within-cluster sum of squares",
                      [165, 96, 48, 24, 21, 19, 18, 17, 16, 15])
        a["chosen_k"] = x == 4
        return a, f, o
    if key == "CH-2042":
        x = np.arange(0, 10.1, .1)
        y = sum(math.comb(100, k)*(x/100)**k*(1-x/100)**(100-k) for k in range(4))
        a, f, o = _xy("Defect rate (%)   |   producer risk 5%, consumer risk 10%", x,
                      "Acceptance probability", y)
        for mark, p in [("AQL", .95), ("LTPD", .1)]:
            a[mark] = x == x[np.argmin(abs(y-p))]
        return a, f, o
    if key == "CH-2080":
        return _series("Time to maturity (years)", [.25,.5,1,2,3,5,7,10,20,30], "US Treasury yield (%)",
                       {"March 2025": [4.3,4.2,4.1,4,4.1,4.2,4.3,4.4,4.7,4.8],
                        "June 2025": [4,3.9,3.8,3.75,3.8,3.9,4,4.1,4.3,4.4]})
    if key == "CH-2081":
        x = np.linspace(.7, 1.3, 25)
        return _xy("Strike / spot   |   30 Jun 2025, 3-month options, linear interpolation", x,
                   "Implied volatility (%)", 18 + 104*(x-1.04)**2)
    if key == "CH-2082":
        x = np.arange(13)
        return _series("Months on book", x, "Cumulative bad rate (%)",
                       {name: np.where(x <= end, rate * (x/12)**1.3, np.nan)
                        for name, end, rate in [("Jan",12,2), ("Apr",9,5), ("Jul",6,3)]})
    if key == "CH-2083":
        x = pd.date_range("2025-01-01", periods=12, freq="MS")
        return _series("Month   |   stages in days past due", x, "Roll rate (%)",
                       {"Current to 1-30": [6,7,6,5,6,7,5,4,4,4,3,3],
                        "1-30 to 31-60": [19,21,20,19,20,21,17,15,14,15,13,12]},
                       x_reference_lines=[dict(value="2025-07-01", label="New policy")])
    if key == "CH-2098":
        x = np.arange(1, 20)/20
        a, f, o = _xy("Utilization   |   Poisson arrivals, exponential service (mean 3 min)", x,
                      "Mean queue wait (min)", 3*x/(1-x))
        a["current"], a["proposed"] = x == .9, x == .7
        return a, f, o
    x = np.arange(1, 25)
    noise = np.random.default_rng(2103).integers(-12, 13, len(x))
    return _series("Week   |   factory / retail variance = 9", x, "Units ordered",
                   {"Retail": 100+noise, "Wholesale": 100+2*noise, "Factory": 100+3*noise})


@examples(1015, 1074, 1075, 1079, 1082, 1118, 1154, 1155, 2078)
def bands(item, default):
    key = item.id
    x = np.arange(1, 25)
    if key in ("CH-1154", "CH-1155"):
        learning = key == "CH-1154"
        if learning:
            xlabel, x = "Training examples", np.arange(1, 13)*500
            train, valid = .89 + .09*np.exp(-x/2500), .88 - .27*np.exp(-x/1600)
        else:
            xlabel, x = "Maximum depth (linear scale)", np.arange(1, 13)
            train, valid = .98 - .37*np.exp(-x/3), .89 - .006*(x-6)**2
        a, f, o = _xy(xlabel, x, "Training", train, y_label="Accuracy")
        a["Validation"] = valid
        f["y2"] = "Validation"
        for suffix, label, scores in [("", "Training", train), ("2", "Validation", valid)]:
            low, high = label+" low", label+" +/- SD"
            a[low], a[high] = scores-.015, scores+.015
            f["lower"+suffix], f["upper"+suffix] = low, high
        if not learning:
            o["x_reference_lines"] = [dict(label="Selected depth", value=int(x[valid.argmax()]))]
        return a, f, o
    if key == "CH-1082":
        x = np.arange(1,6)/5
        a,f,o = _xy("Information fraction   |   O'Brien-Fleming spending", x, "Observed Z",
                    [.2, .8, 1.6, 1.55, 2.3], band_labels=["Efficacy / futility"])
        a["Futility"], a["Efficacy"] = [-2,-1.3,-.6,.3,2.04], [4.56,3.23,2.63,2.28,2.04]
        return a, dict(f, lower="Futility", upper="Efficacy"), o
    if key == "CH-2078":
        price = pd.Series(90 + np.cumsum(np.random.default_rng(2078).normal(size=85)))
        roll = price.rolling(20)
        a,f,o = _xy("Trading day", np.arange(20,86), "20-day average ($)", roll.mean().values[19:])
        a["Price"], spread = price.values[19:], 2*roll.std().values[19:]
        a["Low"], a["2 SD envelope"] = a[f["y"]]-spread, a[f["y"]]+spread
        return a, dict(f, lower="Low", upper="2 SD envelope", context="Price"), o
    xlabel, ylabel, y, spread = {
        "CH-1015": ("Dose (mg), age fixed at 50", "Response probability", .8/(1+np.exp((12-x)/3)), .06),
        "CH-1074": ("Sample size after 30 initial cases", "Recursive coefficient", .2+np.cos(x)/np.sqrt(x), .45/np.sqrt(x)),
        "CH-1075": ("Month after one SD shock (Cholesky)", "Impulse response (pp)", 1.8*np.exp(-x/7)*np.sin(x/3), .17),
        "CH-1079": ("Days since exposure, fixed cohort", "Lift (pp)", 2.4*np.exp(-x/5)-.15, .4/np.sqrt(x)),
        "CH-1118": ("Day   |   latest estimates provisional", "Reproduction number", 1+.35*np.cos(x/6), .12+.2*(x/24)**8),
    }[key]
    a,f,o = _xy(xlabel, x+30 if key=="CH-1074" else x, ylabel, y)
    a["Low"], a["95% CI"] = y-spread, y+spread
    if key in ("CH-1074", "CH-1079"):
        o["reference_lines"] = [0]
    return a, dict(f, lower="Low", upper="95% CI"), o


@examples(1070, 1107, 2087, 2102, 1048)
def paths(item, default):
    if item.id == "CH-1070":
        a = pd.DataFrame([(f"Fold {i}", start, end, phase) for i in range(1,6)
                          for start,end,phase in [(0, 2*i+6, "Train"), (2*i+6, 2*i+8, "Test")]],
                         columns=["Fold", "Start", "End", "Window"])
        return a, dict(row="Fold", start="Start", end="End", color="Window"), dict(x_label="Week")
    if item.id == "CH-1107":
        x = np.arange(0, 37, 3)
        return _series("Months   |   age fixed at 60", x, "Adjusted survival probability",
                       {group: np.exp(-rate*x) for group, rate in
                        [("Baseline", .013), ("Low dose", .009), ("High dose", .005)]})
    if item.id == "CH-2087":
        good, bad = np.array([80,160,280,340,240]), np.array([40,45,38,21,6])
        a = pd.DataFrame({"Score": ["<500","500-549","550-599","600-649","650+"],
                          "Accounts": good+bad, "Weight of evidence": np.log((good/good.sum())/(bad/bad.sum()))})
        return a, dict(category="Score", bar_value="Accounts", line_value="Weight of evidence"), dict(split_panels=True)
    if item.id == "CH-2102":
        x = np.arange(1, 22)
        return _series("Day", x, "Work items", {"Done": 5*x, "Testing": 4+x//2, "Building": 12+x, "Queued": 30-x})
    rng = np.random.default_rng(1048)
    a = pd.concat([pd.DataFrame({"Outcome": f"Possible path {k}", "Week": np.arange(1,13),
                                 "Demand": 100+rng.normal(2,4,12).cumsum()}) for k in range(1,7)], ignore_index=True)
    return a, dict(panel="Outcome", x="Week", y="Demand"), {}


@examples(1008, 1009, 1013, 1014, 1021, 1061, 1087, 1089, 1106, 1110, 1126, 1128, 1129,
          1133, 1135, 1137, 1157, 1164, 2019, 2030, 2036, 2039, 2101, 2127)
def diagnostics(item, default):
    key = item.id
    rng = np.random.default_rng(int(key[3:]))
    x = np.linspace(-3, 3, 120)
    z = rng.normal(size=len(x))
    if key in ("CH-1008", "CH-1009", "CH-1106"):
        if key == "CH-1009":
            y = np.sqrt(abs(z * (1+x/5)))
            a,f,o = _xy("Fitted value", x+8, "Square root of absolute standardized residual", y)
        elif key == "CH-1106":
            a,f,o = _xy("Event time (months)   |   PH test p = 0.32", x*6+18, "Scaled Schoenfeld residual", z)
        else:
            a,f,o = _xy("Fitted value", x+8, "Residual (observed minus predicted)", z+.15*(x*x-3))
        a["Trend"] = a[f["y"]].rolling(25, center=True, min_periods=10).mean()
        return a, dict(f, smooth="Trend"), dict(o, smoother=True, reference_lines=[0])
    if key == "CH-1061":
        y = np.sin(np.arange(121)*.3)+rng.normal(0,.25,121)
        return _xy("Y(i-1), lag 1", y[:-1], "Y(i)", y[1:])
    if key == "CH-1021":
        diff = .25+z*.6
        a,f,o = _xy("Mean of paired readings (mm)", 30+5*x, "Difference A minus B (mm)", diff)
        a["Bias"] = diff.mean()
        _levels(a, "Agreement", *(diff.mean()+np.array([-1,1])*1.96*diff.std(ddof=1)))
        _levels(a, "Acceptable", -2, 2)
        return a,f,dict(o, reference_lines=["Bias","Agreement","Acceptable"], value_decimals=2)
    if key in ("CH-1087", "CH-1089"):
        raw = np.linspace(-10,10,1000)
        rd = key == "CH-1087"
        outcome = 12+.4*raw+rng.normal(0,3,len(raw))
        if rd:
            outcome += (raw>=0)*(5-.55*raw)
        x,y = [v.reshape(20,-1).mean(axis=1) for v in [raw,outcome]]
        label = "Running variable (bandwidth 10, order 1)" if rd else "Income ($k), quantile means, age adjusted"
        a,f,o = _xy(label, x if rd else x+45, "Mean outcome", y)
        a["Fit"] = np.nan
        for side in [x<0,x>=0] if rd else [x==x]:
            a.loc[side,"Fit"] = np.polyval(np.polyfit(x[side],y[side],1),x[side])
        if rd:
            a["cutoff"] = 0
        return a,dict(f,fit="Fit"),dict(o,fit="linear")
    if key == "CH-1110":
        se = np.linspace(.01,.32,len(x))
        a,f,o = _xy("Effect (log risk ratio)", -.1+se*z, "Standard error", se)
        a["Lower"], a["Upper"] = -.1-1.96*se, -.1+1.96*se
        return a,dict(f,lower="Lower",upper="Upper"),dict(o, funnel_axis="y", x_reference_lines=[-.1])
    if key == "CH-1126":
        a,f,o = _xy("Baseline (U/L)", 25+x*6, "Follow-up (U/L)", 25+x*5+z*6)
        a["Arm"] = np.tile(["Control","Active"],60)
        _levels(a,"normal_range",10,40)
        return a,dict(f,group="Arm"),dict(o,equal_axes=True)
    if key in ("CH-1128","CH-1129"):
        mean = rng.uniform(1,12,500)
        m = rng.normal(0,1.7/np.sqrt(mean))
        y = -np.log10(np.maximum(1e-12, [math.erfc(abs(v)) for v in m*np.sqrt(mean)/1.7]))
        hit = (abs(m)>1) & (y > -np.log10(.05))
        if key == "CH-1128":
            a,f,o = _xy("Log2 fold change",m,"-log10 p (unadjusted)", y)
            _levels(a,"Effect",-1,1)
            a["Significance"] = -np.log10(.05)
            o.update(reference_lines=["Significance"], x_reference_lines=["Effect"])
        else:
            a,f,o = _xy("A (mean log expression)",mean,"M (log2 fold change)",m)
            a["Trend"] = a.sort_values(f["x"])[f["y"]].rolling(71,center=True,min_periods=20).mean()
            f["smooth"] = "Trend"
        a["Class"] = np.where(hit,"Significant","Other")
        a["Feature"] = [f"G{i}" for i in range(len(a))]
        a["Key"] = y>=np.sort(y)[-2]
        return a,dict(f,group="Class",label="Feature",selected="Key"),o
    if key == "CH-1133":
        scores = np.linalg.qr(rng.normal(size=(120,2)))[0]
        scores = np.linalg.qr(scores - scores.mean(axis=0))[0]
        a,f,o = _xy("PC1 (41.2%, n = 120)", scores[:,0]*np.sqrt(41.2), "PC2 (18.6%)", scores[:,1]*np.sqrt(18.6))
        a["Group"], a["Batch"] = np.where(a[f["x"]]+z*.4>0,"Case","Control"),np.tile(["Run A","Run B"],60)
        return a,dict(f,group="Group",shape="Batch"),o
    if key == "CH-1135":
        cluster = np.repeat(np.arange(3),40)
        a,f,o = _xy("UMAP 1 (15 neighbors, seed 1135)", np.array([-3,0,3])[cluster]+.5*z,
                    "UMAP 2", np.array([1,-2,2])[cluster]+rng.normal(0,.55,120))
        a["Group"] = np.array(["B cells","T cells","Monocytes"])[cluster]
        a["Case"], a["Selected"] = [f"C{i}" for i in range(120)],np.arange(120)%40==0
        return a,dict(f,group="Group",label="Case",selected="Selected"),o
    if key == "CH-1157":
        return _xy("Predicted (kg)", 50+x*8, "Actual (kg)", 50+x*8+z*5)
    if key == "CH-1164":
        a,f,o = _xy("Account age (months)", (x+3)*10, "SHAP value (log odds)", np.tanh(x)+.2*z)
        a["Spend"] = 50+10*z
        return a,dict(f,color="Spend"),o
    if key in ("CH-2030","CH-2127"):
        mds = key=="CH-2127"
        a,f,o = (_xy("Dimension 1 (arbitrary axes, stress 0.08)",[-2,-1.6,-1,.3,.9,1.2,2], "Dimension 2",
                     [0,.8,-1,1.5,.4,-.7,1]) if mds else
                 _xy("Sample A (mg)", [3,4,5,6,7,8,9], "Sample B (mg)", [3.2,5.1,4,6.5,8.2,7.4,9]))
        a["ID"] = list("ABCDEFG")
        return a,dict(f,label="ID"),dict(o,equal_axes=not mds)
    if key == "CH-2101":
        x = np.linspace(100,500,20)
        a,f,o = _xy("Inventory (units), 7-day lead, daily SD 20",x,"Service level (%)",100-35*np.exp(-(x-100)/110))
        a["Frontier"], a["current"], a["proposed"] = True,x==x[4],x==x[13]
        return a,dict(f,frontier="Frontier"),o
    if key == "CH-2036":
        failures = np.arange(1,121)
        t = np.cumsum(rng.exponential(size=120))**1.4 * 10
        a,f,o = _xy("Cumulative hours (log)",t,"Cumulative failures (log)",failures)
        slope,intercept = np.polyfit(np.log(t),np.log(failures),1)
        fit,note = np.exp(intercept)*t**slope, f"Crow-AMSAA slope {slope:.2f}"
    elif key == "CH-2039":
        fit,note = 320-25*x,"Stress fit"
        a,f,o = _xy("Cycles (log)",10**(x+5),"Stress (MPa)",fit+15*z)
        a["Run-out"] = x>2.7
        f["flag"] = "Run-out"
        o["reference_lines"] = [dict(value=235,label="Endurance")]
    elif key == "CH-2019":
        x = np.repeat(np.arange(1,7),20)
        fit,note = .04*x-.13,"Bias fit"
        a,f,o = _xy("Reference (mm)",x,"Bias (mm)",fit+z*.05)
    elif key == "CH-1137":
        fit = 5*(x+4)
        a,f,o = _xy("Concentration (mg/L), above LOQ 0.5",x+4,"Signal (mV)",fit+z)
        note = f"Calibration, R-squared {np.corrcoef(fit,fit+z)[0,1]**2:.3f}"
    else:
        partial = key=="CH-1014"
        fit,note = 1.3*x,"Component" if partial else "Partial slope 1.3"
        a,f,o = _xy("Dose" if partial else "Residual dose",x,"Partial residual" if partial else "Residual response",
                    fit+z+(.3*(x*x-3) if partial else 0))
        if partial:
            a["Trend"] = fit+.3*(x*x-3)
            f["smooth"] = "Trend"
    a["Fit"], a["Fit note"] = fit,note
    if item.draw_options.get("band"):
        spread = {"CH-2019":.025,"CH-2039":8,"CH-1137":.5}[key]
        a["Low"],a["High"] = fit-spread,fit+spread
        f.update(lower="Low",upper="High")
        o["band_label"] = "95% CI"
    return a,dict(f,fit="Fit",fit_label="Fit note"),o


@examples(46,84,1011,1138)
def circles(item, default):
    rng = np.random.default_rng(int(item.id[3:]))
    if item.id=="CH-1011":
        h = rng.uniform(.01,.15,40)
        z = rng.normal(size=40)
        h[:2],z[:2] = [.25,.34],[2.8,-2.6]
        a,f,o = _xy("Leverage",h,"Studentized residual",z)
        a["Cook's D"],a["Case"] = z*z*h/(4*(1-h)), [f"Row {j}" for j in range(40)]
        _levels(a,"influence_limits",-2,2)
        return a,dict(f,size="Cook's D",label="Case"),dict(o,emphasis=["Row 0","Row 1"],x_reference_lines=[.2])
    if item.id=="CH-1138":
        cols,rows = ["T: CD3D","T: CD4","B: CD19","B: CD79A"],["T cells","B cells","Monocytes"]
        size,values = "Cells (%)",[94,74,1,3,3,2,85,93,4,6,2,1]
        a = pd.DataFrame([(x,y) for y in rows for x in cols],columns=["Marker family and gene","Cell type"])
        a["Mean expression"] = np.sqrt(values)*rng.uniform(.2,.6,len(values))
        f = dict(color="Mean expression")
    else:
        time = item.id=="CH-0046"
        cols = pd.date_range("2025-01-01",periods=8,freq="MS") if time else list("ABCDE")
        rows = ["Research","Prototype","Pilot","Release"] if time else ["North","South","East","West"]
        a = pd.DataFrame([(x,y) for y in rows for x in cols],
                         columns=["Month","Phase"] if time else ["Grade","Region"])
        size = "Hours" if time else "Orders"
        values = rng.integers(10,100,len(a)) if time else np.outer([8,6,3,1],[9,7,5,3,1]).ravel()
        f = {}
    a[size] = values
    return a,dict(f,x=a.columns[0],y=a.columns[1],size=size),{}


@examples(1037,1144,1150,1166,1174,2041)
def matrices(item, default):
    key = item.id
    rng = np.random.default_rng(int(key[3:]))
    f,o = {},{}
    if key=="CH-1037":
        rows = cols = list("ABCDE")
        bands = ["Not significant","p < 0.05","p < 0.01","p < 0.001"]
        z = np.abs(np.subtract.outer(np.arange(5),np.arange(5)))
        values = np.array(bands)[np.clip(z-1,0,3)].astype(object)
        np.fill_diagonal(values,None)
        name = "Holm adjusted p"
        o.update(class_order=bands, same_order=True,x_label="Holm-adjusted pairwise tests")
    elif key=="CH-1144":
        rows,cols = list("ABCDEFGH"),range(1,13)
        values,name = rng.normal(40,5,(8,12)),"Signal"
        values[:,0], values[:,-1] = 10,80
        o["x_label"] = "Outlined wells are controls"
    elif key=="CH-1150":
        rows=cols=["Legitimate","Fraud"]
        name,values="Transactions",np.array([[840,60],[15,85]])
        o.update(x_label="Predicted (threshold 0.5, fraud prevalence 10%)",y_label="Actual")
    elif key=="CH-1166":
        rows,cols=["Income","Debt","Tenure","Age"],np.arange(1,31)
        values = rng.normal(size=(4,30))*np.array([1,.7,.5,.3])[:,None]
        values = values[:,np.argsort(values.sum(axis=0))]
        name = "SHAP"
        o["x_label"] = "Observation rank by prediction"
    elif key=="CH-1174":
        rows=cols="We ship the order today".split()
        values = rng.uniform(size=(5,5))
        values /= values.sum(axis=1,keepdims=True)
        name="Attention"
        o.update(x_label="Key token (layer 3, head 2)", y_label="Query token")
    else:
        rows,cols=["Etch","Clean","Inspect"],["Tool A","Tool B","Tool C","Tool D"]
        lots = rng.integers(50,120,12)
        bad = rng.binomial(lots,.08)
        bad[2] = 32
        name,values="Bad lots (%)",100*bad/lots
        o["x_label"] = "Cells show lots processed and test p-value"
    a = pd.DataFrame([(r,c) for r in rows for c in cols],columns=["Row","Column"])
    a[name] = values.ravel()
    if key=="CH-1144":
        a["controls"] = a.Column.isin([1,12])
    if key=="CH-1166":
        a["Prediction"] = np.tile(values.sum(axis=0),len(rows))
        f["top"]="Prediction"
    if key=="CH-2041":
        a["Lots"] = [f"{n}\np={math.erfc(abs(b-.08*n)/math.sqrt(2*n*.08*.92)):.2g}" for b,n in zip(bad,lots)]
        f["annotation"]="Lots"
    return a,dict(f,row="Row",column="Column",value=name),o


@examples(1034,1095,1117,1184,2075,2086,2093)
def histograms(item, default):
    key=item.id
    rng=np.random.default_rng(int(key[3:]))
    o,f={},{}
    if key=="CH-1117":
        a=pd.DataFrame({"Onset":pd.date_range("2025-04-01",periods=16),
                        "Cases":[0,0,1,2,4,9,17,23,18,14,9,5,3,2,1,0]})
        a["Exposure"],a["Intervention"]=a.Onset.iloc[1],a.Onset.iloc[8]
        return a,dict(value="Onset",count="Cases"),dict(x_reference_lines=["Exposure","Intervention"],bin_width=1)
    if key=="CH-1034":
        a=pd.DataFrame({"Bootstrap mean (1,000 replicates)":rng.normal(12,.6,1000)})
        a["estimate"]=12
        _levels(a,"interval",*np.quantile(a.iloc[:,0],[.025,.975]))
        o.update(value_decimals=2, x_label="Bootstrap mean, 1,000 replicates, 95% percentile CI")
    elif key=="CH-1095":
        x,y=rng.beta(4,3,500),rng.beta(3,4,500)
        a=pd.DataFrame({"Propensity score":np.r_[x,y],"Group":np.repeat(["Treated","Control"],500)})
        f["group"]="Group"
        _levels(a,"Support",max(x.min(),y.min()),min(x.max(),y.max()))
        o.update(x_reference_lines=["Support"],value_decimals=2)
    elif key=="CH-1184":
        x=rng.gamma(2,.5,1000)
        a=pd.DataFrame({f"Anomaly score ({(x>3).sum()} above threshold)":x,"threshold":3})
    elif key=="CH-2075":
        x=pd.Series(rng.standard_t(5,1200))
        a=pd.DataFrame({"Daily return (%)":x})
        a["VaR"]=x.quantile(.05)
        a["ES"]=x[x<=a.VaR].mean()
        a["Stats"]=pd.Series(["95% tail risk",f"Skew {x.skew():.2f}",f"Excess kurtosis {x.kurt():.2f}"])
        f["note"]="Stats"
        o.update(stats_box=True,value_decimals=2)
    elif key=="CH-2086":
        x=rng.normal(np.repeat([690,530], [800,200]),55)
        a=pd.DataFrame({"Credit score":x,"Class":np.repeat(["Good","Bad"],[800,200]),"cutoff":610})
        f["group"]="Class"
        o["direct_labels"] = True
        o["x_label"]=f"Credit score, approval {(x>=610).mean():.1%}, bad rate {(x[800:]>=610).sum()/(x>=610).sum():.1%}"
    else:
        x=rng.lognormal(4,.4,1000)
        a=pd.DataFrame({"NPV ($k)":x,"target":110})
        for p in [10,50,90]:
            a[f"P{p}"]=np.percentile(x,p)
        o["x_label"]=f"NPV ($k), 1,000 lognormal draws, {(x>=110).mean():.1%} meet target"
    return a,dict(f,value=a.columns[0]),o


@examples(1016,1017,1019,1051,1080,1108,1109,1177)
def intervals(item,default):
    key=item.id
    a,f=default(item.draw_options)
    o={}
    if key=="CH-1019":
        a=pd.DataFrame({"Segment":["Assay A","Assay B"],"Estimate":[.12,.43],"Lower":[-.06,.23],
                        "Upper":[.30,.63],"Interval":["90% CI","90% CI"],"equivalence_margins":[-.5,.5]})
        o["value_axis_label"]="Pre-specified margins   |   A equivalent, B inconclusive"
    if key=="CH-1017":
        a["Segment"]=["B - A","C - A","D - A","C - B","D - B","D - C"]
        a["Estimate"]=[1,2,4,1,3,2]
        a["Lower"],a["Upper"]=a.Estimate-1.5,a.Estimate+1.5
        a["Interval"]="Tukey simultaneous 95% CI"
    if key in ("CH-1016","CH-1108"):
        a["null_value"]=1
        if key=="CH-1016":
            a["Segment"]=["Dose","Age","Weight","Duration","Activity","Diet"]
            o["value_axis_label"]="Adjusted odds ratio per SD (log scale)"
        else:
            a["Events"]=[34,47,36,60,49,20,246]
            f["text"]="Events"
            o["value_axis_label"]="Exploratory risk ratio (log), below 1 favors treatment"
    if key=="CH-1109":
        a["Segment"]=[f"Trial {n}" for n in "ABCDEF"]+["Pooled"]
        a.loc[a.index[-1],"Weight"]=np.nan
        o.update(reference_lines=[0],value_axis_label="Mean difference (I-squared 32%)")
    if key=="CH-1051":
        a["Interval"]="95% highest density interval"
        o.update(reference_lines=[0])
    if key=="CH-1080":
        o["value_axis_label"]="Exploratory lift (pp), unadjusted"
    if key=="CH-1177":
        o["value_axis_label"]="Error gap (pp)"
    return a,f,o


@examples(1158,1161,1179,1159,1160,2132)
def features(item,default):
    key=item.id
    rng=np.random.default_rng(int(key[3:]))
    names=["Balance","Debt ratio","Tenure","Income","Age"]
    if key=="CH-1179":
        root="Debt > 30%?"
        a=pd.DataFrame({"Rule":[root,"Yes: high risk","No: low risk"],"Parent":[None,root,root],
                        "Counts":["500 (100%)","160 (32%)","340 (68%)"],"Depth":["Max depth 1",None,None]})
        return a,dict(child="Rule",parent="Parent",attribute="Counts",attribute2="Depth"),{}
    if key in ("CH-1158","CH-1161"):
        v=rng.uniform(size=500)
        y=np.repeat([1,.75,.48,.26,.09],100)*(v-.5)+rng.normal(0,.03,500)
        if key=="CH-1158":
            a=pd.DataFrame({"Feature":np.repeat(names,100),"AUC loss (baseline 0.89)":.15*y+.1*np.repeat([1,.75,.48,.26,.09],100)})
            return a,dict(group="Feature",value=a.columns[1]),dict(reference_lines=[0])
        a=pd.DataFrame({"Feature":np.repeat(names,100),"SHAP value (relative to mean prediction)":y,"Feature value":v})
        return a,dict(group="Feature",value=a.columns[1],color="Feature value"),dict(reference_lines=[0])
    if key=="CH-2132":
        names=["delivery","quality","refund","return","billing"]
        label,values="Tokens (500 documents, lowercase, stop words excluded)",[340,298,241,165,120]
    elif key=="CH-1159":
        label,values="Gain (%)",[37,28,16,12,7]
    else:
        names+=["Others (7 features)"]
        label,values="Mean absolute SHAP (log odds)",[.48,.36,.27,.22,.18,.12]
    a=pd.DataFrame({"Feature":names,label:values})
    return a,dict(category="Feature",value=label),dict(value_axis_label=label,value_labels=False)


@examples(33, 134, 2034, 2068, 2071, 2074, 2090, 2094, 2128)
def axis_context(item, default):
    options = {}
    if item.id == "CH-0134":
        options["value_decimals"] = 0
    frame, fields = default(dict(item.draw_options, **options))
    if item.id == "CH-0033":
        options["y_label"] = "Index (first month = 100)"
    elif item.id == "CH-2034":
        options["x_label"] = "Operating time (hours)"
    elif item.id == "CH-2068":
        options.update(x_reference_lines=["Event"], x_label="Event window boundaries shown by vertical lines")
    elif item.id == "CH-2071":
        options["x_label"] = f"Close if absolute distance < epsilon = {frame.Epsilon.iloc[0]:g}"
    elif item.id == "CH-2074":
        options["mark_points"] = ["Annotation"]
    elif item.id == "CH-2090":
        options["x_label"] = fields["x"]
    elif item.id == "CH-2094":
        # Illustrative model settings for the daily P&L limit.
        confidence = 0.95
        frame["Confidence"] = confidence
        frame["Holding days"] = 1
        frame["Expected exceedances"] = round(len(frame) * (1 - confidence), 2)
        options["x_label"] = (f"{confidence:.0%} VaR, 1-day holding period   •   "
                              f"{frame.breach.sum()} exceedances vs {frame['Expected exceedances'].iloc[0]:g} expected")
        options["display_names"] = {"breach": "Exceedance"}
    elif item.id == "CH-2128":
        missing = frame.State.eq("Missing")
        rates = missing.groupby(frame.Field).mean()
        frame["Missing rate"] = frame.Field.map(rates)
        frame["Missing count"] = missing.groupby(frame.Record).transform("sum")
        frame = frame.sort_values("Missing count", ascending=False, kind="stable")
        options.update(x_label=f"Missing rate {missing.mean():.1%} overall   •   Rows sorted by missing count, highest first",
                       display_names={name: f"{name} ({rate:.0%})" for name, rate in rates.items()})
    return frame, fields, options


@examples(1052, 1053, 1127, 2038, 2059)
def diagnostics(item, default):
    frame, fields = default(item.draw_options)
    options = {}
    if item.id == "CH-1052":
        posterior = frame.loc[frame.Belief == "Posterior", fields["value"]]
        lo, hi = posterior.quantile([.025, .975])
        frame.loc[0, ["Lower", "Upper"]] = [lo, hi]
        options["y_label"] = f"Density   •   Posterior 95% credible interval {lo:.2f}% to {hi:.2f}%"
    elif item.id == "CH-1053":
        means = frame.groupby("Draw")[fields["value"]].mean()
        observed = means.pop("observed")
        frame["Mean orders"] = frame.Draw.map(dict(means, observed=observed))
        options["y_label"] = (f"Density   •   Test statistic = mean orders   •   Observed {observed:.1f}, "
                              f"predicted {means.mean():.1f}")
    elif item.id == "CH-1127":
        fields["text"] = "Treatment minus Placebo"
        options["direct_labels"] = True
    elif item.id == "CH-2038":
        stress, strength = (frame[name] for name in fields["value"])
        frame["Failure"] = stress > strength
        options["y_label"] = f"Density   •   Failure probability (stress > strength, paired sample) {frame.Failure.mean():.1%}"
    else:
        ideal = frame[item.draw_options["mark_points"][0]]
        coordinates = frame[[fields["x"], fields["y"]]].to_numpy()
        symbols = coordinates[ideal]
        received = coordinates[~ideal]
        error = ((received[:, None] - symbols) ** 2).sum(axis=2)
        nearest = symbols[error.argmin(axis=1)]
        evm = np.sqrt(error.min(axis=1).sum() / (nearest ** 2).sum())
        frame.loc[0, "RMS EVM"] = evm
        options["y_label"] = f"Quadrature   •   RMS EVM {evm:.2%}"
    return frame, fields, options


@examples(1172)
def distribution_shift(item, default):
    frame, fields = default(item.draw_options)
    # Use common 10-point score bands and decompose total variation by band.
    width = 10
    edges = np.arange(frame.Score.min() // width, frame.Score.max() // width + 2) * width
    counts = np.array([np.histogram(group.Score, bins=edges)[0] for _, group in frame.groupby("Group", sort=False)])
    totals = counts.sum(axis=1)
    shares = counts / totals[:, None]
    contribution = np.abs(shares[1] - shares[0]) / 2
    bins = pd.DataFrame({"Score": np.tile((edges[1:] + edges[:-1]) / 2, 2),
                         "Group": np.repeat(frame.Group.unique(), len(contribution)),
                         "Count": counts.ravel(), "Share (%)": 100 * shares.ravel(),
                         "Contribution": np.tile(contribution, 2)})
    bins["Bin note"] = bins.Contribution.map(lambda v: f"{v:.1%}")
    fields.update(count="Share (%)", note="Bin note")
    labels = {name: f"{name} (n = {n})" for name, n in zip(frame.Group.unique(), totals)}
    return bins, fields, dict(direct_labels=True, display_names=labels, bin_width=width,
                              y_label="Sample share (%)", x_label="Score",
                              words={"bin_note": "Contribution to total variation by score band"})


@examples(26,30,61,137,1069,1123,1140,1153,1162,2067,2073,2077,2099,2112)
def variants(item,default):
    a,f=default(item.draw_options)
    o={
        "CH-0026":dict(emphasis=["North"]),
        "CH-0030":dict(y_label="Subscriber share (%)"),
        "CH-0061":dict(value_unit="%"),
        "CH-1069":dict(x_label="Forecast horizon (months), 12 cutoffs",y_label="MASE"),
        "CH-1140":dict(reverse_color=True),
        "CH-1153":dict(x_label="Classification threshold",y_label="Metric / scaled cost"),
        "CH-1162":dict(value_decimals=2,value_axis_label="Prediction probability"),
        "CH-2067":dict(x_label="Step from start", y_label="Temperature (C)"),
        "CH-2077":dict(y_label="Rolling volatility (30 days, %)"),
    }.get(item.id,{})
    if item.id == "CH-2099":
        cumulative = a.groupby(f["row"])[f["value"]].sum().cumsum()
        o["x_label"] = (f"ABC by cumulative value (≤{cumulative.A:g}%, ≤{cumulative.B:g}%, rest)"
                        "   •   XYZ by demand CV (≤0.5, ≤1, >1)")
    if item.id == "CH-2112":
        moran = a["Moran I"].iloc[0]
        o["x_label"] = f"Moran's I = {moran:.3f}   •   Shared-edge neighbours, row-standardized weights"
    if item.id=="CH-1123":
        values = np.array([.88,.86,.85,.82,.81,.80,.77,.76,.73,.75,.72,.70])
        return _xy("Follow-up (months)", np.arange(1,13), f"Time-dependent AUC (mean {values.mean():.2f})", values)
    if item.id=="CH-0137":
        kpi=f["parts"][0]
        kpi["fields"]["value"]=kpi["fields"]["value"][0]
        kpi["options"]["tiles"]=1
    if item.id=="CH-2073":
        x=pd.date_range("2024-01-01",periods=24,freq="MS")
        y=np.r_[1,np.cumprod(1+np.random.default_rng(2073).normal(.015,.03,23))]
        return _series("Month",x,"Wealth index (net, linear)",{"Strategy":y,"benchmark":1+.008*np.arange(24)})
    return a,f,o


@examples(1012,1020,1043,1049,1066,1073,1078,1084,1094,1100,1111,1136,1156,2022,2079,2135,2137)
def context(item, default):
    a,f=default(item.draw_options)
    key=item.id
    o={
        "CH-1012":dict(value_axis_label="Cook's distance"),
        "CH-1020":dict(x_label="Sample size, alpha 0.05"),
        "CH-1043":dict(value_axis_label="Arrival delay (min), one dot = 2%", bin_width=1, reference_lines=[15]),
        "CH-1049":dict(y_label="Projected demand (18 paths)"),
        "CH-1066":dict(y_label="Requests outside the 95% band are flagged"),
        "CH-1073":dict(x_label="Observation, alpha 0.05"),
        "CH-1078":dict(x_label="Day after launch, planned end at day 28"),
        "CH-1094":dict(x_label="Absolute standardized difference"),
        "CH-1136":dict(display_names={"ec50":"EC50"}),
        "CH-1156":dict(x_label="Epoch (linear scale)"),
        "CH-2022":dict(value_axis_label="Absolute standardized effect, alpha 0.05",value_labels=False),
        "CH-2135":dict(y_from_zero=True),
        "CH-2137":dict(y_label="Net sentiment (lexicon, positive minus negative share)"),
    }.get(key,{})
    if key == "CH-2135":
        o["y_label"] = (f"Documents mentioning topic (%, {a.Documents.iloc[0]} per month)"
                        f"   •   Color marks the top {item.draw_options['highlight_count']} in the final month")
    if key == "CH-1020":
        target, = item.draw_options["reference_lines"]
        design = a[(a["Effect size"] == "0.3") & (a.Power >= target)].iloc[0]
        o["mark_points"] = [dict(x=int(design["Sample size"]), y=float(design.Power),
                                 label=f"Design n = {int(design['Sample size'])}")]
        o["display_names"] = {v: f"Effect size {v}" for v in a["Effect size"].unique()}
    if key=="CH-1084":
        a["uniform"]=len(a)*item.draw_options["bin_width"]
    if key=="CH-1100":
        o["reference_lines"]=[0,dict(label="Mean",value=float(a.Effect.mean()))]
    if key=="CH-1111":
        a.loc[12,"Complication rate"]=a.loc[12,"Upper 99.8"]+.025
        a["Outlier"]=a["Complication rate"]>a["Upper 99.8"]
        f["selected"]="Outlier"
        o.update(reference_lines=[.12], value_decimals=2)
    if key=="CH-1136":
        row = a.index[a["ec50"]][0]
        a.loc[row, [f["x"], f["y"], "Fit"]] = [1.8, 50, 50]
        a["Fit note"] = "Four-parameter logistic fit, EC50 1.8 (95% CI 1.5 to 2.1)"
        o["x_label"] = "Dose (uM, log)"
    if key=="CH-2079":
        a["current"],a["proposed"]=a.index==3,a.index==9
        o["mark_points"]=["current","proposed"]
    return a,f,o


@examples(18)
def profile_axes(item, default):
    data, fields = default(item.draw_options)
    return data, fields, {}


@examples(1181)
def tuning_axes(item, default):
    c = np.repeat([0.1, 1., 10.], 3)
    gamma = np.tile([0.01, 0.1, 1.], 3)
    scores = [.62, .69, .71, .72, .84, .78, .81, .79, .73]
    data = pd.DataFrame({"Trial": list("ABCDEFGHI"), "Regularization": c, "Gamma": gamma,
                         "Validation accuracy": scores})
    fields = dict(label="Trial", value="Regularization", value2="Gamma", color="Validation accuracy")
    return data, fields, dict(y_scale="log", value_decimals=2, highlight="top")


@examples(1151)
def evaluation_gain(item, default):
    data, fields = default(item.draw_options)
    return data, fields, dict(reference_series=["random", "perfect"])


@examples(1102, 1103, 1104, 1124)
def clinical_curves(item, default):
    times = [0, 3, 6, 9, 12]
    parts = []
    competing = item.id == "CH-1103"
    fields = dict(duration="duration", event="event")
    if not competing:
        fields["group"] = "group"
    for i, name in enumerate(("Relapse", "Other cause") if competing else ("Arm A", "Arm B")):
        events = np.array([0, 6, 7, 8, 9] if not i else [0, 4, 3, 5, 6])
        total = np.array([0, 10, 10, 13, 15]) if competing else events
        censored = np.array([0, 1, 0, 1, 0])
        previous = np.cumsum(total + censored) - (total + censored)
        risk = (56 if competing else 34) - previous
        survival = np.cumprod(1 - total / risk)
        frame = pd.DataFrame(dict(part="km_curve", duration=times, event=events, group=name, time_unit="Months"))
        if item.draw_options.get("risk_table"):
            frame["cumulative_incidence"] = np.cumsum(np.r_[1, survival[:-1]] * events / risk)
            parts.append(pd.DataFrame(dict(part="at_risk", duration=times, group=name, at_risk=risk,
                                           events_cumulative=events.cumsum() - events,
                                           censored_cumulative=censored.cumsum() - censored)))
        elif item.id == "CH-1104":
            hazard = np.cumsum(events / risk)
            error = 1.96 * np.sqrt(np.cumsum(events / risk**2))
            frame = frame.assign(cumulative_hazard=hazard, ci_low=np.maximum(0, hazard - error),
                                 ci_high=hazard + error, ci_level=.95)
        else:
            tau = 10
            rmst = np.diff(np.minimum(times, tau)) @ survival[:-1]
            frame = frame.assign(survival=survival, tau=tau, rmst=rmst)
        parts.append(frame)
    if item.id == "CH-1124":
        for part in parts:
            part["rmst_difference"] = parts[0].rmst.iat[0] - parts[1].rmst.iat[0]
    return pd.concat(parts, ignore_index=True), fields, {}


@examples(1112)
def labbe_rates(item, default):
    return _xy("Control rate", [.09, .13, .22, .33, .41, .45, .52, .64, .71],
               "Treatment rate", [.12, .07, .15, .28, .33, .37, .56, .54, .57],
               equal_axes=True, reference_lines=["diagonal"])


@examples(1114)
def swimmer_followup(item, default):
    rows = []
    for i, (patient, length) in enumerate(zip("ABCDEFGH", [27, 25, 22, 19, 17, 16, 12, 10])):
        rows.append((patient, length, 3 + i % 5, "Response start", "Arm A" if i % 2 else "Arm B"))
        rows.append((patient, length, None if i % 3 == 0 else length - 2,
                     "Ongoing" if i % 3 == 0 else "Response end", rows[-1][-1]))
    frame = pd.DataFrame(rows, columns=["row", "end", "marker_at", "marker_kind", "color"])
    return frame, {name: name for name in frame}, {"x_label": "Weeks"}


@examples(1115)
def spider_response(item, default):
    curves = {"A": [0, -16, -32, -51], "B": [0, -8, -23, -38], "C": [0, 3, -8, -21],
              "D": [0, 12, 6, 11], "E": [0, 8, 24, 31], "F": [0, 20, 30, 46]}
    frame, fields, options = _series("Week", [0, 4, 8, 12], "Change from baseline (%)", curves)
    frame["flag"] = (frame.Series == "E") & (frame.Week == 8)
    frame["best_response"] = np.repeat(["Partial response", "Stable", "Progression"], 8)
    fields["flag"] = "flag"
    return frame, fields, options


@examples(1122)
def survival_calibration(item, default):
    frame = pd.DataFrame(dict(predicted=[.15, .35, .55, .75, .93], observed=[.1, .26, .49, .84, .95],
                              evaluation_time=12))
    return frame, dict(predicted="predicted", observed="observed"), {}


@examples(1131)
def uniform_qq(item, default):
    rng = np.random.default_rng(1131)
    p = np.sort(rng.random(100))
    p[:2] = [.00002, .001]
    ordered = np.sort(rng.random((2000, len(p))), axis=1)
    lower, upper = np.quantile(-np.log10(ordered), [.025, .975], axis=0)
    expected = -np.log10((np.arange(len(p)) + .5) / len(p))
    # Median ratio for a one-degree-of-freedom chi-square reference distribution.
    from statistics import NormalDist
    inv = NormalDist().inv_cdf
    inflation = np.median([inv(1 - x / 2)**2 for x in p]) / inv(.75)**2
    data = pd.DataFrame(dict(value=p, observed_q=-np.log10(p), expected_q=expected,
                             lower=lower, upper=upper, inflation=inflation))
    data["label"] = np.where(data.index == 0, "Peak", "")
    return data, dict(value="value", label="label"), {}


@examples(1132)
def clustered_expression(item, default):
    values = np.array([[5, 6, 2, 1], [6, 6, 1, 1], [1, 2, 5, 6], [1, 1, 6, 6]])
    z = (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True)
    cells = [dict(part="cell", row=gene, column=sample, value=z[i, j],
                  column_group="Baseline" if j < 2 else "Treated")
             for i, gene in enumerate(["KIT", "MET", "ALK", "RET"])
             for j, sample in enumerate(["A", "B", "C", "D"])]
    # Both the row and column orders have two adjacent pairs, with a final average-link merge.
    for part, matrix in [("row_tree", z), ("column_tree", z.T)]:
        distance = np.linalg.norm(matrix[:, None] - matrix[None, :], axis=2)
        a, b, root = distance[0, 1], distance[2, 3], distance[:2, 2:].mean()
        for l, r, y, left, right in [(0, 1, a, 0, 0), (2, 3, b, 0, 0), (.5, 2.5, root, a, b)]:
            for x1, y1, x2, y2 in [(l, left, l, y), (l, y, r, y), (r, y, r, right)]:
                cells.append(dict(part=part, x1=x1, y1=y1, x2=x2, y2=y2))
    frame = pd.DataFrame(cells)
    frame["method"] = "Row z-score · Euclidean distance · Average linkage"
    return frame, dict(row="row", column="column", value="value", column_group="column_group"), dict(palette="diverging")


@examples(1139)
def expression_violins(item, default):
    rng = np.random.default_rng(1139)
    frame = pd.concat([pd.DataFrame(dict(gene=gene, group=group, value=rng.normal(mean, .6, 40)))
                       for gene, means in [("KIT", [3, 4, 5]), ("MET", [6, 4, 3]), ("RET", [4, 5, 4])]
                       for group, mean in zip(("Baseline", "Low dose", "High dose"), means)], ignore_index=True)
    return frame, dict(panel="gene", category="group", y="value"), {}


@examples(2064, 2065)
def plate_temperature(item, default):
    """Two views of the same plate with a hot zone and a smaller heat sink."""
    x, y = np.meshgrid(np.linspace(0, 12, 31), np.linspace(0, 8, 21))
    hot = np.exp(-((x-4)**2 + (y-5)**2) / 6)
    cold = np.exp(-((x-9)**2 + (y-3)**2) / 4)
    frame = pd.DataFrame(dict(x=x.ravel(), y=y.ravel(), temperature=(30 + 40*hot - 15*cold).ravel()))
    labels = dict(x="X (cm)", y="Y (cm)", temperature="Temp (°C)")
    return frame, dict(x="x", y="y", z="temperature"), dict(display_names=labels)


@examples(2085)
def risk_capture(item, default):
    frame, fields = default(item.draw_options)
    return frame, fields, {"reference_series": ["perfect", "random"]}


@examples(2100)
def abc_value(item, default):
    frame, fields = default(item.draw_options)
    return frame, fields, {"sort": "desc", "display_names": {"a_boundary": "End of A", "b_boundary": "End of B"}}


@examples(2138)
def survey_terms(item, default):
    frame = pd.DataFrame({
        "term": ["Fast", "Fast", "Delivery", "Value", "Value", "Price", "Service"],
        "peer": ["Delivery", "Service", "Service", "Price", "Quality", "Quality", "Quality"],
        "frequency": [16, 8, 12, 21, 18, 14, 3],
        "source_cluster": ["Shipping"]*3 + ["Cost"]*3 + ["Shipping"],
        "target_cluster": ["Shipping"]*3 + ["Cost"]*4, "min_frequency": 3,
    })
    return frame, dict(source="term", target="peer", weight="frequency"), {"label_points": "all"}
