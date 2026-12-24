"""Time-aligned transmitter power, supply current and IQ measurements."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...specs import SpecError
from ..base import FactDraft, MethodOutput, MethodTask


def _constellation(run):
    # Symbols are paired with their transmitted references before deduplication.
    received = run[["predictor", "score"]].to_numpy(float)
    ideal = run[["reference", "post"]].to_numpy(float)
    energy = np.sum(ideal**2)
    if energy == 0:
        raise SpecError("EVM needs nonzero reference symbol energy")
    error_energy = np.sum((received - ideal)**2)
    evm = 100 * np.sqrt(error_energy / energy)
    points = np.vstack([received, np.unique(ideal, axis=0)])
    table = pd.DataFrame(points, columns=["x", "y"])
    table["ideal_constellation"] = table.index >= len(run)
    return table, evm, energy, error_energy


def _recurrence(run, epsilon):
    """RR over the full grid. DET excludes self-matches and counts lines of length two or more."""
    x = run.outcome.to_numpy(float)
    times = run.time.to_numpy()
    matches = np.abs(x[:, None] - x) <= epsilon
    # A point belongs to a diagonal line iff it has a matching diagonal neighbour.
    adjacent = matches[:-1, :-1] & matches[1:, 1:]
    np.fill_diagonal(adjacent, False)
    on_line = np.zeros_like(matches)
    on_line[:-1, :-1] |= adjacent
    on_line[1:, 1:] |= adjacent
    off_diagonal = int(matches.sum()) - len(x)
    det = float(on_line.sum() / off_diagonal) if off_diagonal else None
    matrix = pd.DataFrame(dict(row=np.repeat(times, len(x)), column=np.tile(times, len(x)),
                               value=matches.ravel().astype(int)))
    return matrix, float(matches.mean()), det


def signal(task: MethodTask) -> MethodOutput:
    """Compare each run to a golden trace and inspect one named test run in detail."""
    columns = {names[0]: role for role, names in task.data.domain_columns.items()}
    data = task.data.frame[list(columns)].rename(columns=columns).sort_values(["series", "time"])
    params = task.data.inputs.domain_params
    selected, golden = params["run"], params["golden"]
    if not pd.api.types.is_numeric_dtype(data.time):
        raise SpecError("Signal studies require numeric sample times")
    data["series"] = data.series.astype(str)
    runs = set(data.series)
    if selected == golden or not {selected, golden} <= runs:
        raise SpecError("Name distinct observed test and golden runs")
    if data.duplicated(["series", "time"]).any() or len(data) != len(runs) * data.time.nunique():
        raise SpecError("Each run needs one reading per shared sample time")
    run = data[data.series == selected]
    n = len(run)
    if n > task.limit("engineering.recurrence_samples"):
        raise SpecError("Select a shorter aligned window for the quadratic recurrence table")
    start, end = params["step_start"], params["step_end"]
    if not run.time.min() <= start < end <= run.time.max():
        raise SpecError("Step boundaries must increase within the sampled interval")

    reference = data[data.series == golden].set_index("time").outcome
    delta = data.outcome - data.time.map(reference)
    flags = delta.abs() > params["tolerance"]
    excursions = int(flags.sum())
    trace = pd.DataFrame(dict(x=data.time, y=data.outcome, series=data.series, flag=flags,
                              step_start=start, step_end=end)).reset_index(drop=True)
    sensors = pd.DataFrame(dict(time=run.time, Power_dBm=run.outcome, Current_mA=run.paired_measurement,
                                step_start=start, step_end=end)).reset_index(drop=True)
    constellation, evm, energy, error_energy = _constellation(run)
    matrix, rr, det = _recurrence(run, params["epsilon"])

    facts = [
        FactDraft("constellation", "F01", "RMS error vector magnitude", evm, "%", 2, n,
                  params=dict(run=selected, reference_energy=energy, error_energy=error_energy)),
        FactDraft("run_trace", "F01", "Samples outside the golden run tolerance", excursions,
                  decimals=0, n=len(data) - n, params=dict(golden=golden, tolerance=params["tolerance"],
                                                         step_start=start, step_end=end)),
        FactDraft("sensor_panel", "F01", "Peak supply current", sensors.Current_mA.max(), "mA", 2, n,
                  params=dict(run=selected, step_start=start, step_end=end)),
        FactDraft("recurrence", "F01", "Power recurrence rate", 100 * rr, "%", 2, n,
                  params=dict(run=selected, epsilon=params["epsilon"], rr=rr, det=det,
                              min_line_length=2, rr_includes_identity=True, det_includes_identity=False)),
    ]
    return MethodOutput(facts, dict(constellation=constellation, run_trace=trace,
                                    sensor_panel=sensors, recurrence=matrix),
                        stats=dict(evm=evm, excursions=excursions, rr=rr, det=det))
