"""Sound -> Johnston's organ (JO) spike-rate encoder.

Pipeline (every number is an EncoderConfig field; the biomechanics is a design approximation, not a fit):
  audio (mono or stereo, 44.1 kHz; the microphone signal stands in for near-field particle velocity)
  -> antenna: 2nd-order resonator (f0, Q), one per side
  -> bands: JO-B  "lf"  < 100 Hz and "env" (envelope of 100-800 Hz, carries the pulse rhythm)
            JO-D  100-150 / 150-200 Hz
            JO-A  200-400 / 400-800 Hz
  -> half-wave rectification (oscillatory bands split into push (+) and pull (-) halves)
  -> low-pass (lp_tau_ms) -> adaptation (subtract adapt_alpha x a adapt_tau_ms low-pass, clip at 0;
     env_adapt_alpha for the envelope, so steady tones fade and the pulse rhythm stays)
  -> rate = r0 + (r_max - r0) * tanh(gain_i * drive / sat), 1 ms bins
JO subtypes are spread over the sub-bands of their group, neurons alternate push/pull, and each neuron
listens to the antenna on its rootSide. JO-C / JO-E (wind, gravity) and JO-F / JO-mz are not driven.
"""
import json
import subprocess
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from . import paths

GROUP_BANDS = {
    "JO-B": ["lf", "env"],
    "JO-D": ["d1", "d2"],
    "JO-A": ["a1", "a2"],
}


@dataclass
class EncoderConfig:
    fs: int = 44100
    antenna_f0: float = 250.0   # Hz, assumption (broadly tuned antenna)
    antenna_q: float = 1.0
    bands: dict = field(default_factory=lambda: {
        "lf": ("low", 100.0), "env": ("band", (100.0, 800.0)),
        "d1": ("band", (100.0, 150.0)), "d2": ("band", (150.0, 200.0)),
        "a1": ("band", (200.0, 400.0)), "a2": ("band", (400.0, 800.0)),
    })
    filter_order: int = 4
    env_tau_ms: float = 3.0      # envelope smoothing before the common band processing
    lp_tau_ms: float = 7.0
    adapt_tau_ms: float = 50.0
    adapt_alpha: float = 0.6
    env_adapt_alpha: float = 1.0  # the envelope channel keeps modulation (pulse rhythm), not steady level
    sat: float = 0.05            # drive giving tanh(1) of the range; 0.1 RMS in-band tone -> ~0.045
    r_max: float = 175.0
    r0: float = 0.0
    gain_jitter: float = 0.2     # per-neuron log-normal gain sd
    normalize_rms: float | None = 0.1   # user songs are scaled to this RMS (None = keep level)
    gain_db: float = 0.0
    seed: int = 0
    groups: tuple = ("JO-A", "JO-B", "JO-D")


# ---------------------------------------------------------------- audio I/O --
def load_audio(path, fs=44100, start_s=None, dur_s=None, channels=1):
    """Decode any ffmpeg-readable file to float32 [n, channels] at fs."""
    cmd = ["ffmpeg", "-v", "error"]
    if start_s:
        cmd += ["-ss", str(start_s)]
    if dur_s:
        cmd += ["-t", str(dur_s)]
    cmd += ["-i", str(path), "-ac", str(channels), "-ar", str(fs), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels).copy()


def synth(name, dur_s=2.0, fs=44100, rms=0.1, ipi_ms=35.0, carrier=170.0, sine_hz=160.0, click_at_s=None,
          click_rms=1.0, click_ms=10.0, seed=0, pulse_peak=None):
    """Calibration sounds: pulse, sine, noise, silence, click. Returns float32 [n, 1].
    pulse_peak: scale pulse trains to this peak instead of `rms` (keeps pulses identical across IPIs)."""
    n = int(dur_s * fs)
    t = np.arange(n) / fs
    if name == "pulse":
        x = np.zeros(n)
        sd = 0.0025  # Gaussian window sd (s): ~3-4 carrier cycles per pulse
        for c in np.arange(0.05, dur_s - 0.02, ipi_ms / 1000.0):
            x += np.exp(-0.5 * ((t - c) / sd) ** 2) * np.sin(2 * np.pi * carrier * (t - c))
    elif name == "sine":
        x = np.sin(2 * np.pi * sine_hz * t)
    elif name == "noise":
        x = np.random.default_rng(seed).standard_normal(n)
    elif name == "silence":
        return np.zeros((n, 1), np.float32)
    elif name == "click":  # broadband burst, 20 dB above the 0.1 RMS songs by default
        x = np.zeros(n)
        i = int((dur_s / 2 if click_at_s is None else click_at_s) * fs)
        w = int(click_ms / 1000 * fs)
        b = np.random.default_rng(seed).standard_normal(w)
        x[i:i + w] = b * click_rms / np.sqrt(np.mean(b ** 2))
        return x.astype(np.float32)[:, None]
    else:
        raise ValueError(name)
    if name == "pulse" and pulse_peak is not None:
        x *= pulse_peak / np.abs(x).max()
    else:
        x *= rms / np.sqrt(np.mean(x ** 2))
    return x.astype(np.float32)[:, None]


# ------------------------------------------------------------------- bands --
def _one_pole(x, tau_ms, fs):
    a = np.exp(-1000.0 / (tau_ms * fs))
    return signal.lfilter([1 - a], [1, -a], x, axis=0)


def _per_ms(v, fs):
    """Mean over 1 ms bins (bin edges rounded to samples, so any fs works)."""
    m = int(len(v) * 1000 // fs)
    edges = np.round(np.arange(m + 1) * fs / 1000.0).astype(np.int64)
    return np.add.reduceat(v[: edges[-1]], edges[:-1]) / np.diff(edges)


def antenna(x, cfg):
    w0 = 2 * np.pi * cfg.antenna_f0
    b, a = signal.bilinear([w0 ** 2], [1, w0 / cfg.antenna_q, w0 ** 2], cfg.fs)
    return signal.lfilter(b, a, x, axis=0)


def band_drives(x, cfg):
    """x [n] (one antenna) -> {band+polarity: drive at 1 ms resolution}."""
    y = antenna(x, cfg)
    out = {}
    for name, (kind, f) in cfg.bands.items():
        if kind == "low":
            sos = signal.butter(cfg.filter_order, f, "lowpass", fs=cfg.fs, output="sos")
        else:
            sos = signal.butter(cfg.filter_order, f, "bandpass", fs=cfg.fs, output="sos")
        z = signal.sosfilt(sos, y)
        if name == "env":
            parts = {"env": _one_pole(np.abs(z), cfg.env_tau_ms, cfg.fs)}
        else:
            parts = {f"{name}+": np.maximum(z, 0), f"{name}-": np.maximum(-z, 0)}
        for k, v in parts.items():
            v = _one_pole(v, cfg.lp_tau_ms, cfg.fs)
            alpha = cfg.env_adapt_alpha if k == "env" else cfg.adapt_alpha
            v = np.maximum(v - alpha * _one_pole(v, cfg.adapt_tau_ms, cfg.fs), 0)
            out[k] = _per_ms(v, cfg.fs)
    return out


# ----------------------------------------------------------------- neurons --
def jo_table(neurons, roles, cfg):
    """One row per driven JO neuron: global idx, group, type, side, band key."""
    import pandas as pd
    rows = []
    for grp in cfg.groups:
        idx = np.asarray(roles[grp])
        sub = neurons.iloc[idx]
        types = sorted(set(sub["type"]))
        bands = GROUP_BANDS[grp]
        band_of = {t: bands[i % len(bands)] for i, t in enumerate(types)}
        per_neuron = len(types) < len(bands)  # e.g. FlyWire has one JO-B type: alternate bands over its neurons
        side = sub["rootSide"].fillna(sub["somaSide"]).fillna("L").to_numpy()
        for j, (i, t) in enumerate(zip(idx, sub["type"].to_numpy())):
            b = bands[j % len(bands)] if per_neuron else band_of[t]
            pol = j // len(bands) if per_neuron else j  # push/pull alternate within each band
            key = b if b == "env" else f"{b}{'+-'[pol % 2]}"
            rows.append((int(i), grp, t, "R" if side[j] == "R" else "L", key))
    return pd.DataFrame(rows, columns=["idx", "group", "type", "side", "band"])


def encode(x, neurons, roles, cfg=None):
    """Audio [n, 1 or 2] -> (global neuron indices, rates [n_ms, n_neurons] in Hz, table)."""
    cfg = cfg or EncoderConfig()
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if cfg.normalize_rms:
        r = np.sqrt(np.mean(x ** 2))
        if r > 0:
            x = x * (cfg.normalize_rms / r)
    x = x * 10 ** (cfg.gain_db / 20)
    tab = jo_table(neurons, roles, cfg)
    drives = {"L": band_drives(x[:, 0], cfg), "R": band_drives(x[:, -1], cfg)}
    n_ms = len(next(iter(drives["L"].values())))
    gain = np.exp(np.random.default_rng(cfg.seed).normal(0, cfg.gain_jitter, len(tab)))
    rates = np.empty((n_ms, len(tab)), np.float32)
    for j, (side, band) in enumerate(zip(tab["side"], tab["band"])):
        d = drives[side][band] * gain[j]
        rates[:, j] = cfg.r0 + (cfg.r_max - cfg.r0) * np.tanh(d / cfg.sat)
    return tab["idx"].to_numpy(), rates, tab


def summarize(rates, tab):
    """Mean rate per group and per band (Hz)."""
    m = rates.mean(0)
    return {"group": {g: float(m[tab["group"] == g].mean()) for g in tab["group"].unique()},
            "band": {b: float(m[tab["band"] == b].mean()) for b in sorted(tab["band"].unique())},
            "peak_group": {g: float(rates[:, (tab["group"] == g).to_numpy()].mean(1).max())
                           for g in tab["group"].unique()}}
