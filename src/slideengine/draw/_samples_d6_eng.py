"""Deterministic synthetic result sheets for the engineering gallery."""

import numpy as np
import pandas as pd


def spectrum_plot(options):
    f = np.arange(121)
    frame = pd.DataFrame(dict(frequency=f, resolution=1, window="Hann"))
    kind = options.get("kind", "psd")
    if kind == "coherence":
        frame["coherence"] = .1 + .8*np.exp(-((f-70)/16)**2) + .06*np.sin(f*2)
        frame["averages"] = 12
        return frame, dict(time="frequency", signal="coherence")
    if kind == "envelope":
        frame["power"] = sum(np.exp(-((f-25*i)/2)**2)/i for i in range(1, 5))
        frame["fault_frequencies"] = pd.Series([25, 50, 75, 100])
        frame["band_low"], frame["band_high"], frame["filter"] = 200, 500, "Butterworth"
    else:
        frame["power"] = .03 + .02*np.sin(f*3) + np.exp(-((f-68)/3)**2) + .4*np.exp(-((f-22)/4)**2)
        frame["peak_frequency"] = 68
    return frame, dict(time="frequency", signal="power")


def spectrogram(options):
    wavelet = options.get("kind") == "scalogram"
    bins = np.geomspace(4, 128, 32) if wavelet else np.arange(0, 130, 4)
    t, f = np.meshgrid(np.linspace(0, 4, 51), bins)
    ridge = np.exp(-((f - 15 - 5*t*t)/8)**2)
    power = -60 + 40*ridge + 18*np.exp(-((f-35)/5)**2)
    frame = pd.DataFrame(dict(time=t.ravel(), frequency=f.ravel(), power_db=power.ravel()))
    if wavelet:
        frame["wavelet"] = "Morlet"
        frame["coi"] = 2/np.maximum(.02, np.minimum(frame.time, 4-frame.time))
    else:
        frame["window"], frame["window_length"], frame["overlap"] = "Hann", 64, 44
    return frame, dict(time="time", signal="power_db")


def eye_diagram(options):
    rng = np.random.default_rng(2058)
    t = np.linspace(0, 2, 81)
    traces = []
    for i in range(48):
        left, middle, right = rng.choice([-1, 1], 3)
        a, b = rng.normal([.5, 1.5], .035)
        v = middle + (middle-left)*(np.tanh(9*(t-a))-1)/2 + (right-middle)*(1+np.tanh(9*(t-b)))/2
        traces.append(pd.DataFrame(dict(trace=i, time=t, waveform=v + rng.normal(0, .025, len(t)))))
    data = pd.concat(traces, ignore_index=True)
    data["eye_width"], data["eye_height"], data["eye_time"], data["eye_center"] = .8, 1.8, 1, 0
    return data, dict(time="time", waveform="waveform")


def polar_plot(options):
    fields = dict(angle="angle", value="value")
    if options.get("mark") == "bar":
        theta = np.arange(0, 360, 30)
        weight = np.array([9, 6, 3, 2, 1, 2, 3, 1, 2, 5, 10, 16])
        bands = [("Light_air", weight), ("Breeze", weight**2), ("Gale", weight**3/40)]
        total = sum(v.sum() for _, v in bands)
        return pd.concat([pd.DataFrame(dict(angle=theta, value=v*100/total, band=name))
                          for name, v in bands], ignore_index=True), fields
    angle = np.arange(0, 360, 2)
    # Half-power edges twenty degrees either side of the boresight.
    offset = np.deg2rad(angle-30)
    gain = 12*np.exp2((np.cos(offset)-1)/(1-np.cos(np.deg2rad(20))))
    return pd.DataFrame(dict(angle=angle, value=gain, main_lobe=30, beam_left=10, beam_right=50)), fields


def smith_chart(options):
    f = np.arange(100, 301, 2)
    angle = np.linspace(-2.5, 2.5, len(f))
    frame = pd.DataFrame(dict(frequency=f, reflection_real=.2-.55*np.cos(angle),
                              reflection_imag=.55*np.sin(angle), reference_impedance=50))
    return frame, dict(frequency="frequency", reflection_real="reflection_real", reflection_imag="reflection_imag")


def vector_field(options):
    x, y = np.meshgrid(np.linspace(-2, 2, 17), np.linspace(-1.5, 1.5, 13))
    x, y = x.ravel(), y.ravel()
    u, v = -y-.25*x, x-.25*y
    frame = pd.DataFrame(dict(x=x, y=y, u=u, v=v, speed=np.hypot(u, v), spacing=.25))
    return frame, dict(x="x", y="y", u="u", v="v")


def waterfall_3d(options):
    f, rpm = np.meshgrid(np.arange(81), np.arange(600, 1801, 150))
    amplitude = np.exp(-((f-rpm/60)/2)**2) + .52*np.exp(-((f-rpm/30)/3)**2)
    frame = pd.DataFrame({"Hz": f.ravel(), "rpm": rpm.ravel(), "Level (V)": amplitude.ravel()})
    return frame, dict(condition="rpm", frequency="Hz", amplitude="Level (V)")


def _loop():
    omega = np.geomspace(.05, 40, 181)
    # Illustrative repeated-pole response, with separate columns for each plot.
    phase = -3*np.arctan(omega)
    gain = 4/(1 + omega**2)**1.5
    return pd.DataFrame(dict(frequency=omega, magnitude=20*np.log10(gain), phase=np.rad2deg(phase),
                             real=gain*np.cos(phase), imaginary=gain*np.sin(phase)))


def bode_plot(options):
    if options.get("show_margins"):
        data = _loop()
        cross = np.sqrt(4**(2/3) - 1)
        data["gain_crossover"], data["phase_crossover"] = cross, np.sqrt(3)
        data["phase_margin"], data["gain_margin"] = 180-3*np.rad2deg(np.arctan(cross)), 20*np.log10(2)
    else:
        f = np.geomspace(.1, 100, 121)
        data = pd.DataFrame(dict(frequency=f, magnitude=-10*np.log10(1+(f/5)**2),
                                 phase=-np.rad2deg(np.arctan(f/5)), cutoff=5))
    return data, dict(frequency="frequency", magnitude="magnitude", phase="phase")


def nyquist_plot(options):
    return _loop(), dict(real="real", imaginary="imaginary", frequency="frequency")


def nichols_plot(options):
    data = _loop().rename(columns={"magnitude": "gain"})
    return data, dict(phase="phase", gain="gain", frequency="frequency")


def root_locus_plot(options):
    gain = np.linspace(0, 10, 101)
    branches = []
    for sign in (-1, 1):
        real = -2 + sign*np.sqrt(np.maximum(0, 1-gain))
        imag = sign*np.sqrt(np.maximum(0, gain-1))
        kind = np.select([gain == 0, gain == 5], ["pole", "chosen"], "path")
        branches.append(pd.DataFrame(dict(real=real, imaginary=imag, branch=sign, kind=kind, gain=gain)))
    return pd.concat(branches, ignore_index=True), dict(real="real", imaginary="imaginary", gain="gain")


def pole_zero_map(options):
    data = pd.DataFrame(dict(real=[-1, -1, -4, -2], imaginary=[2, -2, 0, 0], kind=["pole"]*3 + ["zero"]))
    return data, dict(real="real", imaginary="imaginary", kind="kind")


def time_response(options):
    t = np.linspace(0, 10, 501)
    if options.get("kind") == "impulse":
        data = pd.DataFrame(dict(time=t, response=2.5*np.exp(-t)*np.sin(2*t)))
    else:
        v = 1 - np.exp(-t)*(np.cos(2*t) + .5*np.sin(2*t))
        a, b = t[v >= .1][0], t[v >= .9][0]
        data = pd.DataFrame(dict(time=t, response=v, target=1, rise_start=a, rise_end=b, rise_time=b-a,
                                 settling_time=t[np.flatnonzero(abs(v-1) > .02)[-1]+1], peak_time=t[v.argmax()],
                                 low_pct=10, high_pct=90, band_pct=2, overshoot=100*(v.max()-1)))
    return data, dict(time="time", response="response")


def phase_portrait(options):
    x, y = np.meshgrid(np.linspace(-2, 2, 13), np.linspace(-2, 2, 13))
    x, y = x.ravel(), y.ravel()
    frames = [pd.DataFrame(dict(part="field", state_x=x, state_y=y, u=-y-.25*x, v=x-.25*y)),
              pd.DataFrame(dict(part="equilibrium", state_x=[0.], state_y=[0.]))]
    t = np.linspace(0, 15, 201)
    radius = 2*np.exp(-.25*t)
    for branch in (-1, 1):
        frames.append(pd.DataFrame(dict(part="trajectory", branch=branch, state_x=branch*radius*np.cos(t),
                                        state_y=branch*radius*np.sin(t))))
    return pd.concat(frames, ignore_index=True), dict(state_x="state_x", state_y="state_y")


SAMPLES = {factory.__name__: factory for factory in (
    spectrum_plot, spectrogram, eye_diagram, polar_plot, smith_chart, vector_field, waterfall_3d, bode_plot,
    nyquist_plot, nichols_plot, root_locus_plot, pole_zero_map, time_response, phase_portrait,
)}
