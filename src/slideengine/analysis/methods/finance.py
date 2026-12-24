"""Finance studies on explicitly declared observations. Returns and quotes are percentages."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable


def _observations(task: MethodTask, *order: str) -> pd.DataFrame:
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    frame = task.data.frame[list(columns)].rename(columns=columns)
    if frame.duplicated(list(order)).any():
        raise SpecError(f"Expected one observation per {', '.join(order)}")
    return frame.sort_values(list(order), ignore_index=True)


def _fact(key, definition, number, n, unit="%", decimals=2, **params):
    return FactDraft(key=key, type="F01", definition=definition, number=number, unit=unit,
                     decimals=decimals, n=n, params=params)


def _frontier(returns, benchmark, annual, count):
    """Long-only constant weights. Retain only non-dominated risk/return pairs."""
    weight = np.linspace(0, 1, count)
    mean = weight * returns.mean() + (1 - weight) * benchmark.mean()
    cov = np.cov(returns, benchmark)
    w = np.column_stack([weight, 1 - weight])
    variance = ((w @ cov) * w).sum(axis=1)
    table = pd.DataFrame(dict(weight=weight, risk=np.sqrt(annual * variance.clip(min=0)),
                              expected=annual * mean))
    table = table.sort_values(["risk", "expected"], ascending=[True, False], ignore_index=True)
    table["frontier"] = table.expected.gt(table.expected.cummax().shift(fill_value=-np.inf))
    return table


def _backtest(data, confidence):
    """Kupiec unconditional coverage of supplied one-period lower return limits."""
    breach = data.outcome < data.lower
    n, k = len(data), int(breach.sum())
    p = 1 - confidence
    # xlogy defines the zero-count terms at both endpoints.
    lr = 2 * (xlogy(k, k / n / p) + xlogy(n - k, (1 - k / n) / confidence))
    prob = float(chi2.sf(max(0, lr), 1))
    table = pd.DataFrame(dict(date=data.time, pnl=data.outcome, var_limit=data.lower,
                              breach=breach, confidence=confidence, expected=n * p, kupiec_p=prob))
    fact = _fact("backtest", "Periods below the VaR limit", k, n, "", 0,
                 confidence=confidence, expected=n * p, kupiec_p=prob)
    return table, fact


def portfolio(task: MethodTask) -> MethodOutput:
    """Compound period returns, retaining the initial high-water mark even on a first loss."""
    data = _observations(task, "time")
    params = task.data.inputs.domain_params
    window, annual = params["window"], params["periods_per_year"]
    width, confidence = params["band_width"], params["confidence"]
    n = len(data)
    if n <= window:
        raise NotApplicable("Need at least two complete rolling windows")
    if (data[["outcome", "reference"]] <= -100).any().any():
        raise SpecError("Simple returns must exceed minus one hundred percent")
    r = data.outcome.astype(float)
    wealth = (1 + r / 100).cumprod()
    benchmark = (1 + data.reference / 100).cumprod()
    equity = pd.concat([pd.DataFrame(dict(date=data.time, wealth=path, series=name))
                        for name, path in (("Portfolio", wealth), ("benchmark", benchmark))],
                       ignore_index=True)
    dd = 100 * (wealth / wealth.cummax().clip(lower=1) - 1)
    var = r.quantile(1 - confidence)
    es = r[r <= var].mean()

    month = data.time.dt.to_period("M")
    monthly = (1 + r / 100).groupby(month).prod()
    annual_factor = monthly.groupby(monthly.index.year).transform("prod")
    calendar = pd.DataFrame(dict(year=monthly.index.year, month=monthly.index.strftime("%b"),
                                 return_pct=100 * (monthly - 1), total=100 * (annual_factor - 1)))
    rolling = r.rolling(window).std().dropna() * np.sqrt(annual)
    volatility = pd.DataFrame(dict(date=data.time.loc[rolling.index], volatility=rolling,
                                   full_period_mean=rolling.mean()))
    average = wealth.rolling(window).mean()
    band = width * wealth.rolling(window).std()
    envelope = pd.DataFrame(dict(date=data.time, average=average, lower=average - band,
                                 upper=average + band, wealth=wealth)).dropna()
    frontier = _frontier(r, data.reference, annual, task.limit("finance.weights"))
    backtest, coverage = _backtest(data, confidence)
    tables = {
        "equity": equity,
        "drawdown": pd.DataFrame(dict(date=data.time, drawdown=dd)),
        "tail_returns": pd.DataFrame(dict(return_pct=r, VaR=var, ES=es)),
        "monthly_returns": calendar.reset_index(drop=True),
        "rolling_vol": volatility.reset_index(drop=True),
        "price_band": envelope.reset_index(drop=True),
        "frontier": frontier,
        "backtest": backtest,
    }
    facts = [
        _fact("equity", "Cumulative portfolio return", 100 * (wealth.iat[-1] - 1), n,
              benchmark_return=100 * (benchmark.iat[-1] - 1)),
        _fact("drawdown", "Worst portfolio drawdown", dd.min(), n),
        _fact("tail_returns", "Mean return in the lower tail", es, n, VaR=var, confidence=confidence),
        _fact("monthly_returns", "Worst monthly return", calendar.return_pct.min(), n),
        _fact("rolling_vol", "Latest annualized volatility", rolling.iat[-1], n,
              window=window, periods_per_year=annual, full_period_mean=rolling.mean()),
        _fact("price_band", "Latest moving average of wealth", average.iat[-1], n, "", 3,
              window=window, band_width=width),
        _fact("frontier", "Lowest annualized blend volatility", frontier.risk.min(), n,
              portfolio_weight=frontier.weight.iat[0], periods_per_year=annual),
        coverage,
    ]
    return MethodOutput(facts=facts, tables=tables, stats={"kupiec_p": coverage.params["kupiec_p"]})


def markets(task: MethodTask) -> MethodOutput:
    """One yield per date and tenor. Compare volatility smiles from the latest snapshot."""
    data = _observations(task, "time", "maturity", "strike")
    if (data.maturity <= 0).any() or (data.outcome < 0).any():
        raise SpecError("Maturities must be positive and implied volatility nonnegative")
    quotes = data.groupby(["time", "maturity"]).reference
    if quotes.nunique().gt(1).any():
        raise SpecError("Yield must agree across strikes at each date and maturity")
    curve = quotes.first().rename("yield_pct").reset_index()
    latest = data[data.time == data.time.max()]
    if curve.groupby("time").size().min() < 2 or latest.groupby("maturity").size().min() < 2:
        raise NotApplicable("Curves need distinct maturities and smiles need distinct strikes")
    smile = latest[["strike", "maturity", "outcome"]].rename(columns={"outcome": "volatility"})
    smile["tenor"] = smile.maturity.map(lambda years: f"{years:g} yr")
    facts = [
        _fact("yield_curve", "Latest long maturity yield", curve.yield_pct.iat[-1], len(curve)),
        _fact("smile", "Peak implied volatility in the latest quotes", smile.volatility.max(), len(smile)),
    ]
    return MethodOutput(facts=facts, tables={"yield_curve": curve, "smile": smile.reset_index(drop=True)})


def sensitivity(task: MethodTask) -> MethodOutput:
    """One-at-a-time changes on a common signed percentage grid."""
    data = _observations(task, "series", "reference")
    matrix = data.pivot(index="series", columns="reference", values="outcome")
    if (matrix.isna().any().any() or 0 not in matrix or matrix.columns.min() >= 0
            or matrix.columns.max() <= 0 or matrix[0].nunique() != 1):
        raise SpecError("Drivers need a shared grid of negative, zero and positive shocks with one base value")
    base = matrix[0].iloc[0]
    swings = pd.DataFrame(dict(driver=matrix.index, low=matrix.min(axis=1), high=matrix.max(axis=1),
                               base=base)).reset_index(drop=True)
    paths = data[["series", "reference", "outcome"]].rename(columns={"reference": "shock", "outcome": "value"})
    paths["base"] = paths.shock == 0
    unit = task.data.inputs.domain_params["unit"]
    span = swings.high - swings.low
    facts = [
        _fact("tornado", "Largest one-way range", span.max(), len(data), unit,
              driver=swings.driver[span.idxmax()], base=base),
        _fact("spider", "Common unshocked value", base, len(data), unit),
    ]
    return MethodOutput(facts=facts, tables={"tornado": swings, "spider": paths})


def scenarios(task: MethodTask) -> MethodOutput:
    """Bootstrap independent increments one period at a time with bounded working memory."""
    data = _observations(task, "time")
    if len(data) < 3:
        raise NotApplicable("Scenario sampling needs at least two observed changes")
    params = task.data.inputs.domain_params
    horizon, target = params["horizon"], params["target"]
    time = data.time
    if pd.api.types.is_datetime64_any_dtype(time):
        freq = pd.infer_freq(time)
        if not freq:
            raise SpecError("Scenario dates must follow a regular calendar")
        future = pd.date_range(time.iat[-1], periods=horizon + 1, freq=freq)
    else:
        if time.diff().dropna().nunique() != 1:
            raise SpecError("Scenario time steps must be equally spaced")
        future = time.iat[-1] + np.arange(horizon + 1) * (time.iat[1] - time.iat[0])
    seed, draws = task.limit("random_seed"), task.limit("finance.draws")
    levels = task.limit("finance.percentiles")
    rng = np.random.default_rng(seed)
    changes = np.diff(data.outcome.to_numpy(float))
    values = np.full(draws, data.outcome.iat[-1], dtype=float)
    quantiles = [np.percentile(values, levels)]
    for _ in range(horizon):
        values += rng.choice(changes, size=draws)
        quantiles.append(np.percentile(values, levels))
    paths = [pd.DataFrame(dict(time=time, series="Actual", value=data.outcome))]
    for name, path in zip(("Downside", "Base", "Upside"), np.array(quantiles).T):
        paths.append(pd.DataFrame(dict(time=future, series=name, value=path)))
    terminal = pd.DataFrame(dict(value=values, P10=quantiles[-1][0], P50=quantiles[-1][1],
                                 P90=quantiles[-1][2], target=target))
    terminal["percentile"] = pd.Series(levels)
    details = dict(seed=seed, draws=draws, horizon=horizon, target=target)
    facts = [
        _fact("scenario_fan", "Median terminal value", terminal.P50.iat[0], len(data), params["unit"], **details),
        _fact("terminal", "Simulations reaching the target", 100 * np.mean(values >= target), draws, balance_unit=params["unit"], **details),
    ]
    return MethodOutput(facts=facts, tables={"scenario_fan": pd.concat(paths, ignore_index=True),
                                             "terminal": terminal})
