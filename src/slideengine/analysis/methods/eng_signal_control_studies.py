"""Opt-in frequency, transient and signal measurements from engineering studies."""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, linear_sum_assignment

from ...specs import SpecError
from ..base import MethodOutput, MethodTask
from .diagnostic_studies import _fact, _observations


def _study(task, results, **checks):
    facts = [_fact(task, key, value) for key, (_, value) in results.items()]
    return MethodOutput(facts, {key: table for key, (table, _) in results.items()},
                        stats={name: bool(flag) for name, flag in checks.items()})


def _transfer(task):
    """Independent lists of coefficients in descending powers of s."""
    params = task.data.inputs.domain_params
    num = np.asarray(params["numerator"], dtype=float)
    den = np.asarray(params["denominator"], dtype=float)
    if num.ndim == 1:
        num = np.trim_zeros(num, trim="f")
    if (num.ndim != 1 or den.ndim != 1 or not len(num) or len(num) >= len(den) or not den[0]
            or not np.isfinite(num).all() or not np.isfinite(den).all()):
        raise SpecError("Supply a finite, nonzero, strictly proper transfer function")
    return num / den[0], den / den[0]


def _frequency_response(num, den, w):
    _, magnitude, phase = signal.bode((num, den), w=w)
    return pd.DataFrame(dict(frequency=w, magnitude=magnitude, phase=phase))


def _crossing(trace, offsets, residual):
    crossings = np.flatnonzero(offsets[:-1] * offsets[1:] <= 0)
    if not len(crossings):
        raise SpecError("No crossover within the sampled frequency range")
    k = crossings[0]
    return brentq(residual, trace.frequency.iat[k], trace.frequency.iat[k+1])


def _locus(num, den, poles, zeros, critical_gain):
    # Cover the nominal gain and extend beyond the stability boundary.
    gains = np.unique(np.r_[np.linspace(0, 2 * max(critical_gain, 1), 201), 1, critical_gain])
    paths, last = [], poles
    for gain in gains:
        roots = np.roots(np.polyadd(den, gain * num))
        # np.roots does not keep branches in order as gain changes.
        _, order = linear_sum_assignment(abs(last[:, None] - roots))
        last = roots[order]
        kind = "pole" if gain == 0 else "chosen" if gain == 1 else "path"
        paths.extend((z.real, z.imag, gain, i, kind) for i, z in enumerate(last))
    paths.extend((z.real, z.imag, np.nan, -1, "zero") for z in zeros)
    return pd.DataFrame(paths, columns=["real", "imaginary", "gain", "branch", "kind"])


def ctrl_loop(task: MethodTask) -> MethodOutput:
    num, den = _transfer(task)
    poles, zeros = np.roots(den), np.roots(num)
    w = _observations(task).outcome.to_numpy(float)
    # A crossover bracket needs two ordered samples and SPC-235 uses a log axis.
    if len(w) < 2 or not np.isfinite(w).all() or w[0] <= 0 or np.any(np.diff(w) <= 0):
        raise SpecError("Use strictly increasing positive angular frequencies")
    trace = _frequency_response(num, den, w)

    def response(w):
        return np.polyval(num, 1j*w) / np.polyval(den, 1j*w)

    # First unity-gain and negative-real-axis crossings of the open loop.
    gc = _crossing(trace, trace.magnitude.to_numpy(), lambda w: abs(response(w)) - 1)
    pc = _crossing(trace, trace.phase.to_numpy() + 180, lambda w: response(w).imag)
    pm = np.angle(-response(gc), deg=True)
    critical_gain = 1 / abs(response(pc))
    bode = trace.assign(gain_crossover=gc, phase_crossover=pc, phase_margin=pm,
                        gain_margin=20 * np.log10(critical_gain))
    _, h = signal.freqresp((num, den), w=w)
    nyquist = pd.DataFrame(dict(real=h.real, imaginary=h.imag, frequency=w))
    nichols = trace.rename(columns={"magnitude": "gain"})
    locus = _locus(num, den, poles, zeros, critical_gain)
    chosen = locus.loc[locus.kind == "chosen", "real"].max()
    points = np.r_[poles, zeros]
    plant = pd.DataFrame(dict(real=points.real, imaginary=points.imag,
                              kind=["pole"] * len(poles) + ["zero"] * len(zeros)))
    return _study(task, dict(loop_margin=(bode, pm), loop_distance=(nyquist, np.min(abs(h + 1))),
                             loop_gain=(nichols, nichols.gain.max()), loop_poles=(locus, chosen),
                             plant_poles=(plant, poles.real.max())), unstable_feedback=chosen >= 0)


def _filter_cutoff(task):
    num, den = _transfer(task)
    if not num[-1] or np.any(np.roots(den).real >= 0):
        raise SpecError("Use a stable analog low-pass filter with nonzero DC gain")
    # SciPy chooses an analog frequency span from the given poles and zeros.
    # 601 points on it are an engine default for how finely the curve is drawn; the cutoff is solved between two of them.
    trace = _frequency_response(num, den, signal.findfreqs(num, den, 601))
    dc = abs(num[-1] / den[-1])
    half_power = dc**2 / 2
    cutoff = _crossing(trace, trace.magnitude.to_numpy() - 10 * np.log10(half_power),
                       lambda w: abs(np.polyval(num, 1j*w) / np.polyval(den, 1j*w))**2 - half_power)
    return trace.assign(cutoff=cutoff), cutoff


def _phase_plane(den, times):
    # Free motion of the same second-order system in position and velocity.
    _, b, c = den
    natural = np.sqrt(c)
    positions = np.linspace(-1, 1, 17)
    x, y = np.meshgrid(positions, positions * natural)
    frames = [pd.DataFrame(dict(state_x=x.ravel(), state_y=y.ravel(), part="field",
                                u=y.ravel(), v=(-c*x - b*y).ravel(), branch=-1)),
              pd.DataFrame([dict(state_x=0., state_y=0., part="equilibrium", u=0., v=0., branch=-1)])]
    for branch, start in enumerate([(1, 0), (-1, 0), (0, natural), (0, -natural)]):
        solution = solve_ivp(lambda t, z: (z[1], -c*z[0] - b*z[1]), (0, times[-1]), start,
                             t_eval=times, rtol=1e-8, atol=1e-10)
        if not solution.success:
            raise SpecError(solution.message)
        x, y = solution.y
        frames.append(pd.DataFrame(dict(state_x=x, state_y=y, part="trajectory",
                                        u=y, v=-c*x - b*y, branch=branch)))
    return pd.concat(frames, ignore_index=True)


def ctrl_transient(task: MethodTask) -> MethodOutput:
    num, den = _transfer(task)
    if len(den) != 3 or not num[-1] or np.any(np.roots(den).real >= 0):
        raise SpecError("Supply a stable two-state plant with a nonzero steady response")
    decay = -np.roots(den).real.max()
    # SPC-240 defines the rise and settling bands as percentages.
    low, high, band = 10, 90, 2
    times = _observations(task).outcome.to_numpy(float)
    delta = np.diff(times)
    # SciPy's continuous-time step and impulse solvers require a uniform grid.
    if (not len(delta) or not np.isfinite(times).all() or times[0] != 0 or delta.min() <= 0
            or not np.allclose(delta, delta[0], atol=0)):
        raise SpecError("Use increasing, evenly spaced times beginning at zero")
    _, y = signal.step((num, den), T=times)
    _, impulse = signal.impulse((num, den), T=times)
    target = num[-1] / den[-1]
    relative = y / target

    def passage(level):
        i = np.flatnonzero(relative >= level)[0]
        return np.interp(level, relative[i-1:i+1], times[i-1:i+1])

    outside = np.flatnonzero(abs(relative-1) > band/100)
    if outside[-1] == len(times)-1:
        raise SpecError("Step response did not settle in the sampled time span")
    start, end = passage(low/100), passage(high/100)
    overshoot = max(0., 100*(relative.max()-1))
    step = pd.DataFrame(dict(time=times, response=y, target=target, rise_start=start, rise_end=end,
                             rise_time=end-start, settling_time=times[outside[-1]+1], overshoot=overshoot,
                             peak_time=times[relative.argmax()], low_pct=low, high_pct=high, band_pct=band))
    pulse = pd.DataFrame(dict(time=times, response=impulse))
    # Retain the endpoints when thinning trajectories for the phase panel.
    phase_times = times[np.unique(np.r_[np.arange(0, len(times), 4), len(times)-1])]
    return _study(task, dict(step_peak=(step, overshoot), impulse_peak=(pulse, abs(impulse).max()),
                             phase_decay=(_phase_plane(den, phase_times), decay)), nonmonotone_step=overshoot > 0)


def _samples(task):
    data = _observations(task).sort_values("visit")
    times = data.visit.to_numpy(float)
    delta = np.diff(times)
    if not len(delta) or delta.min() <= 0 or not np.allclose(delta, delta.mean(), atol=0):
        raise SpecError("Use distinct, uniformly spaced sample times in seconds")
    return data, 1 / delta.mean()


def _scalogram(samples, fs, times, params):
    # Morlet transform, Torrence & Compo (1998), Table 1. The e-folding
    # boundary is sqrt(2) scales from either end of the record.
    omega = params["wave_number"]
    factor = (omega + np.sqrt(omega**2 + 2)) / (4 * np.pi)
    centers = np.rint(times * fs).astype(int)
    offset = np.arange(1-len(samples), len(samples))
    rows = []
    for freq in np.geomspace(params["min_frequency"], fs/2, params["bands"]):
        scale = fs * factor / freq
        t = offset / scale
        kernel = np.exp(1j * omega * t - .5 * t**2) / (np.pi**.25 * np.sqrt(scale))
        power = abs(signal.fftconvolve(samples, kernel, mode="same")[centers])**2
        edge = np.sqrt(2) * scale / fs
        rows.append(pd.DataFrame(dict(time=times, frequency=freq, power_db=_db(power),
                                      coi_left=edge, coi_right=(len(samples)-1)/fs-edge, wavelet="Morlet")))
    return pd.concat(rows, ignore_index=True)


def _db(power):
    return 10 * np.log10(np.maximum(power, np.finfo(float).tiny))


def sig_spectrum(task: MethodTask) -> MethodOutput:
    data, fs = _samples(task)
    p = task.data.inputs.domain_params
    n, overlap = p["window_length"], p["overlap"]
    hop = n - overlap
    if not 0 < hop <= n or len(data) < n + hop:
        raise SpecError("Coherence requires at least two overlapping or adjacent windows")
    if not (p["band_low"] < p["band_high"] < fs/2 and p["min_frequency"] < fs/2
            and max(p["fault_frequencies"]) < fs/2):
        raise SpecError("Use ordered, in-band frequencies below Nyquist")
    samples, reference = (v.to_numpy(float) for v in (data.outcome, data.reference))
    if any(np.ptp(v) == 0 for v in (samples, reference)):
        raise SpecError("Both channels must vary")
    settings = dict(fs=fs, nperseg=n, noverlap=overlap, window="hann")
    f, psd = signal.welch(samples, **settings)
    peak = f[psd.argmax()]
    spectrum = pd.DataFrame(dict(frequency=f, power=psd, peak_frequency=peak, resolution=fs/n))
    sos = signal.butter(p["order"], [p["band_low"], p["band_high"]], fs=fs, btype="bandpass", output="sos")
    try:
        carrier = signal.sosfiltfilt(sos, samples)
    except ValueError as exc:
        raise SpecError("Record too short for the requested bandpass order") from exc
    _, env = signal.welch(abs(signal.hilbert(carrier)), **settings)
    if len(p["fault_frequencies"]) > len(f):
        raise SpecError("Increase the spectral resolution to locate the requested fault frequencies")
    envelope = pd.DataFrame(dict(frequency=f, power=env, fault_frequencies=pd.Series(p["fault_frequencies"]).reindex(range(len(f))),
                                 band_low=p["band_low"], band_high=p["band_high"]))
    _, times, stft = signal.stft(samples, boundary=None, padded=False, **settings)
    matrix = pd.DataFrame(dict(time=np.tile(times, len(f)), frequency=np.repeat(f, len(times)),
                               power_db=_db(abs(stft.ravel())**2), window_length=n, overlap=overlap))
    wave = _scalogram(samples-samples.mean(), fs, times, p)
    with np.errstate(invalid="ignore", divide="ignore"):
        _, coherence = signal.coherence(samples, reference, **settings)
    if not np.isfinite(coherence).all():
        raise SpecError("Coherence needs power in both channels at each frequency")
    paired = pd.DataFrame(dict(frequency=f, coherence=np.clip(coherence, 0, 1), averages=len(times)))
    return _study(task, dict(carrier_peak=(spectrum, peak), modulation_peak=(envelope, f[env.argmax()]),
                             burst_time=(matrix, matrix.time.iat[matrix.power_db.argmax()]),
                             wave_peak=(wave, wave.frequency.iat[wave.power_db.argmax()]),
                             peak_coupling=(paired, paired.coherence.iat[psd.argmax()])),
                  outside_band=not p["band_low"] <= peak <= p["band_high"])


def sig_eye(task: MethodTask) -> MethodOutput:
    data, fs = _samples(task)
    period = task.data.inputs.domain_params["symbol_period"]
    n = round(period*fs)
    # SPC-243 overlays two symbols, offset by half a symbol. At least two
    # samples per symbol are needed to distinguish the center from its edge.
    if n < 2 or not np.isclose(n, period*fs) or len(data) < 3*n:
        raise SpecError("Supply at least three symbols with an integral sample count per symbol")
    values = data.outcome.to_numpy()
    # Shift half a symbol to center the decision instant in a two-symbol span.
    traces = np.lib.stride_tricks.sliding_window_view(values, 2*n)[n//2::n]
    center = (values.min()+values.max())/2
    high = traces[:, n] > center
    if not high.any() or high.all():
        raise SpecError("Both binary levels must occur at the decision instant")
    upper, lower = traces[high].min(axis=0), traces[~high].max(axis=0)
    closed = np.flatnonzero((upper <= center) | (lower >= center))
    left = max(closed[closed < n], default=-1)+1
    right = min(closed[closed >= n], default=2*n)
    height = upper[n]-lower[n]
    eye = pd.DataFrame(dict(time=np.tile(np.arange(2*n)/fs, len(traces)), waveform=traces.ravel(),
                            trace=np.repeat(np.arange(len(traces)), 2*n), eye_width=(right-left)/fs,
                            eye_height=height, eye_time=period, eye_center=(upper[n]+lower[n])/2))
    # The measured samples are already downstream of the supplied filter.
    return _study(task, dict(eye_opening=(eye, height), filter_cutoff=_filter_cutoff(task)),
                  closed_eye=right <= left)


def sig_pattern(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    pattern = pd.DataFrame(dict(angle=data.predictor % 360, value=data.outcome)).sort_values("angle")
    if pattern.angle.duplicated().any() or pattern.value.min() < 0 or pattern.value.max() <= 0:
        raise SpecError("Use unique directions and nonnegative linear power with a positive peak")
    peak = pattern.angle.loc[pattern.value.idxmax()]
    # Linear interpolation to the nearest half-power crossings on a circle.
    angles = (pattern.angle.to_numpy()-peak) % 360
    delta = pattern.value.to_numpy()-pattern.value.max()/2
    if delta.min() > 0:
        raise SpecError("A beamwidth requires samples at or below half power")

    def crossing(sign):
        distance = (sign*angles) % 360
        order = distance.argsort()
        i = np.flatnonzero(delta[order] <= 0)[0]
        a, b = order[i-1:i+1]
        return distance[a]+(distance[b]-distance[a])*delta[a]/(delta[a]-delta[b])

    left, right = crossing(-1), crossing(1)
    pattern = pattern.assign(main_lobe=peak, beam_left=peak-left, beam_right=peak+right)
    # The impedance sweep has its own frequency order, independent of bearing.
    impedance = data.sort_values("visit")
    frequency = impedance.visit.to_numpy()
    z0 = task.data.inputs.domain_params["reference_impedance"]
    z = impedance.score.to_numpy() + 1j * impedance.reference.to_numpy()
    if (frequency <= 0).any() or (np.diff(frequency) <= 0).any() or (z.real < 0).any():
        raise SpecError("Use distinct positive frequencies and passive impedances")
    gamma = (z-z0)/(z+z0)
    smith = pd.DataFrame(dict(frequency=frequency, reflection_real=gamma.real,
                              reflection_imag=gamma.imag, reference_impedance=z0))
    return _study(task, dict(beam_width=(pattern, left+right), best_match=(smith, frequency[abs(gamma).argmin()])),
                  tied_lobes=(delta == delta.max()).sum() > 1)


def sig_flow(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    if data.duplicated(["predictor", "reference"]).any():
        raise SpecError("Use a single stream function value per grid location")
    x, y = (np.sort(col.unique()) for col in (data.predictor, data.reference))
    if len(x)*len(y) != len(data) or any(len(a) < 2 or not np.allclose(np.diff(a), a[1]-a[0]) for a in (x,y)):
        raise SpecError("Use a complete, evenly spaced rectangular grid")
    psi = data.pivot(index="reference", columns="predictor", values="outcome")
    # Planar incompressible velocity from the stream function (metres squared per second).
    u, minus_v = np.gradient(psi.to_numpy(), y, x)
    speed = np.hypot(u, minus_v)
    if np.ptp(speed) == 0:
        raise SpecError("Use a flow with spatially varying speed")
    field = pd.DataFrame(dict(x=np.tile(x, len(y)), y=np.repeat(y, len(x)),
                              u=u.ravel(), v=-minus_v.ravel(), speed=speed.ravel()))
    surface = field[["x", "y", "speed"]].rename(columns={"x":"x_m", "y":"y_m", "speed":"m_per_s"})
    return _study(task, dict(flow_peak=(field, speed.max()), flow_mean=(field.copy(), speed.mean()),
                             speed_span=(surface, np.ptp(speed)), slowest_speed=(surface.copy(), speed.min())),
                  edge_flow=max(speed[[0,-1]].max(), speed[:,[0,-1]].max()) == speed.max())


def sig_sweep(task: MethodTask) -> MethodOutput:
    data = _observations(task)
    rows = []
    for label, part in data.groupby("series", sort=False):
        d = part.sort_values("visit")
        delta = np.diff(d.visit)
        if len(delta) < 2 or delta.min() <= 0 or not np.allclose(delta, delta.mean(), atol=0):
            raise SpecError("Use evenly sampled traces for each operating condition")
        f, power = signal.periodogram(d.outcome.to_numpy(), fs=1/delta.mean(), window="hann", scaling="spectrum")
        rows.append(pd.DataFrame(dict(condition=label, frequency=f, amplitude=np.sqrt(power))))
    if len(rows) < 2 or any(len(r) != len(rows[0]) or not np.allclose(r.frequency, rows[0].frequency) for r in rows):
        raise SpecError("Compare at least two conditions on the same frequency grid")
    sweep = pd.concat(rows, ignore_index=True)
    peaks = sweep.loc[sweep.groupby("condition").amplitude.idxmax()]
    if (data.reference < 0).any():
        raise SpecError("Wind speeds must be nonnegative")
    p = task.data.inputs.domain_params
    arc = 360/p["sectors"]
    direction = (np.floor((data.predictor % 360)/arc + .5) % p["sectors"]) * arc
    band = np.where(data.reference >= p["threshold"], "Strong", "Light")
    counts = pd.crosstab(direction, band).reindex(index=np.arange(p["sectors"])*arc,
                                                 columns=["Light", "Strong"], fill_value=0)
    rose = (100*counts/len(data)).rename_axis("angle").reset_index().melt("angle", var_name="band")
    return _study(task, dict(sweep_shift=(sweep, np.ptp(peaks.frequency.to_numpy())),
                             wind_share=(rose, 100*counts.sum(axis=1).max()/len(data))),
                  edge_sweep=peaks.frequency.isin([0, sweep.frequency.max()]).any())
