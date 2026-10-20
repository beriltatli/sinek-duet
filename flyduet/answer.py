"""Answer song synthesis from the model's song-circuit readout.

The waveform is synthetic. What comes from the simulation: which 50 ms windows the fly sings, pulse or sine
(pulse vs sine premotor activity), loudness (song-motor score) and the inter-pulse interval (pulse premotor
spike timing, or the literature default when the model shows no rhythm). Carrier frequencies are literature
values (pulse ~170 Hz, sine ~160 Hz), optionally shifted up an octave for small speakers.

"Beatbox" mode is musicalized: pulse bouts become drum hits on the song's 8th-note grid and sine bouts a hum on
the song's tonic. Tempo and key are estimated from the user's audio with simple signal processing (no model).
"""
import numpy as np
from scipy import signal
from scipy.io import wavfile

FS = 44100
PULSE_HZ = 170.0
SINE_HZ = 160.0
PULSE_SD_MS = 2.5  # same Gaussian pulse as audio.synth

PITCH = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _env(modes, amps, kind, win_n, n, ramp_ms, fs):
    e = np.repeat([a if m == kind else 0.0 for m, a in zip(modes, amps)], win_n)[:n]
    e = np.pad(e, (0, n - len(e)))
    a = np.exp(-1000.0 / (ramp_ms * fs))
    return signal.lfilter([1 - a], [1, -a], e)


def fly_song(modes, amps, window_ms, ipi_ms, octave=0, fs=FS):
    """Pulse trains at `ipi_ms` in pulse windows, a sine tone in sine windows. Returns (x, pulse times s)."""
    win_n = int(round(window_ms / 1000 * fs))
    n = len(modes) * win_n
    x = np.zeros(n)
    f_p, f_s = PULSE_HZ * 2 ** octave, SINE_HZ * 2 ** octave
    sd = PULSE_SD_MS / 1000
    half = int(4 * sd * fs)
    tk = np.arange(-half, half + 1) / fs
    kernel = np.exp(-0.5 * (tk / sd) ** 2) * np.sin(2 * np.pi * f_p * tk)
    times, t_next, was_pulse = [], None, False
    for w, (m, a) in enumerate(zip(modes, amps)):
        t0, t1 = w * window_ms / 1000, (w + 1) * window_ms / 1000
        if m != "pulse":
            was_pulse = False
            continue
        if not was_pulse:
            t_next = t0 + ipi_ms / 2000
        while t_next < t1:
            c = int(round(t_next * fs))
            lo, hi = max(0, c - half), min(n, c + half + 1)
            x[lo:hi] += a * kernel[lo - (c - half): hi - (c - half)]
            times.append(round(t_next, 4))
            t_next += ipi_ms / 1000
        was_pulse = True
    t = np.arange(n) / fs
    x += _env(modes, amps, "sine", win_n, n, 10.0, fs) * np.sin(2 * np.pi * f_s * t)
    return _normalize(x), times


# ------------------------------------------------------------- song analysis --
def _spec(x, fs, n_fft=2048, hop=512):
    x = np.asarray(x, np.float64).ravel()
    f, _, Z = signal.stft(x, fs, nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False)
    return f, np.abs(Z), fs / hop


def tempo(x, fs=FS, bpm_range=(60.0, 180.0), prior_bpm=120.0, prior_octaves=1.0):
    """Tempo (BPM) and beat times from a spectral-flux onset envelope (autocorrelation + log-Gaussian prior
    around 120 BPM, then the best beat phase)."""
    f, S, fr = _spec(x, fs)
    if S.shape[1] < 8 or not S.any():
        return {"bpm": None, "beats_s": [], "confidence": 0.0}
    L = np.log1p(100 * S / (S.max() + 1e-12))
    o = np.maximum(np.diff(L, axis=1), 0).sum(0)
    k = max(1, int(round(0.5 * fr)))
    o = np.maximum(o - np.convolve(o, np.ones(k) / k, "same"), 0)
    if not o.any():
        return {"bpm": None, "beats_s": [], "confidence": 0.0}
    oc = o - o.mean()
    n = len(oc)
    F = np.fft.rfft(oc, 2 * n)
    ac = np.fft.irfft(F * np.conj(F))[:n]
    ac /= ac[0]
    bpms = np.arange(bpm_range[0], bpm_range[1] + 0.25, 0.5)
    lags = 60.0 * fr / bpms
    ok = lags < n - 1
    vals = np.interp(lags[ok], np.arange(n), ac)
    w = np.exp(-0.5 * (np.log2(bpms[ok] / prior_bpm) / prior_octaves) ** 2)
    i = int(np.argmax(vals * w))
    bpm, P = float(bpms[ok][i]), float(lags[ok][i])
    phases = np.arange(0, P, 0.5)
    sc = [np.interp(np.arange(p, n, P), np.arange(n), o).sum() for p in phases]
    ph = float(phases[int(np.argmax(sc))])
    beats = np.arange(ph, n, P) / fr + 0.5 * (2048 / fs)  # frame centre
    return {"bpm": bpm, "beats_s": [round(float(b), 3) for b in beats], "confidence": round(float(vals[i]), 3)}


def key(x, fs=FS, fmin=55.0, fmax=2000.0):
    """Key from a time-averaged chroma vector correlated with the Krumhansl-Kessler profiles."""
    f, S, _ = _spec(x, fs, n_fft=8192, hop=2048)
    m = (f >= fmin) & (f <= fmax)
    if not S[m].any():
        return {"key": None, "tonic_pc": None, "mode": None, "tonic_hz": None, "confidence": 0.0}
    pc = np.round(69 + 12 * np.log2(f[m] / 440.0)).astype(int) % 12
    chroma = np.bincount(pc, weights=S[m].mean(1), minlength=12)
    best = (-2.0, 0, "major")
    for mode, prof in (("major", KK_MAJOR), ("minor", KK_MINOR)):
        for t in range(12):
            r = np.corrcoef(chroma, np.roll(prof, t))[0, 1]
            if r > best[0]:
                best = (r, t, mode)
    r, t, mode = best
    hz = 440.0 * 2 ** ((t - 9) / 12)
    while hz < 110:
        hz *= 2
    while hz >= 220:
        hz /= 2
    return {"key": f"{PITCH[t]} {mode}", "tonic_pc": t, "mode": mode, "tonic_hz": round(hz, 2),
            "confidence": round(float(r), 3)}


# ------------------------------------------------------------------ beatbox --
def _kick(fs, v):
    t = np.arange(int(0.15 * fs)) / fs
    f = 50 + 70 * np.exp(-t / 0.03)
    return v * np.sin(2 * np.pi * np.cumsum(f) / fs) * np.exp(-t / 0.08)


def _snare(fs, v, rng):
    t = np.arange(int(0.12 * fs)) / fs
    b, a = signal.butter(2, (1500, 6000), "bandpass", fs=fs)
    noise = signal.lfilter(b, a, rng.standard_normal(len(t)))
    return v * (0.6 * noise / (np.abs(noise).max() + 1e-9) + 0.4 * np.sin(2 * np.pi * 185 * t)) * np.exp(-t / 0.05)


def _hat(fs, v, rng):
    t = np.arange(int(0.04 * fs)) / fs
    b, a = signal.butter(2, 7000, "highpass", fs=fs)
    noise = signal.lfilter(b, a, rng.standard_normal(len(t)))
    return 0.5 * v * noise / (np.abs(noise).max() + 1e-9) * np.exp(-t / 0.012)


def beatbox(modes, amps, window_ms, beats_s, tonic_hz, fs=FS, seed=0):
    """Pulse windows -> kick (odd beats) / snare (even beats) / hi-hat (off-beats) on the song's 8th-note grid.
    Sine windows -> a hum on the tonic (3 harmonics, 5 Hz vibrato). Returns (x, hits)."""
    rng = np.random.default_rng(seed)
    win_s = window_ms / 1000
    n = int(round(len(modes) * win_s * fs))
    x = np.zeros(n)
    beats = np.asarray(beats_s, float)
    if len(beats) < 2:  # no tempo found: 120 BPM grid
        beats = np.arange(0, len(modes) * win_s, 0.5)
    grid = [(b, "beat", i) for i, b in enumerate(beats)]
    grid += [((a + b) / 2, "off", i) for i, (a, b) in enumerate(zip(beats[:-1], beats[1:]))]
    hits = []
    for t, kind, i in sorted(grid):
        w = int(t / win_s)
        if w >= len(modes) or modes[w] != "pulse":
            continue
        v = float(amps[w])
        s = _hat(fs, v, rng) if kind == "off" else _kick(fs, v) if i % 2 == 0 else _snare(fs, v, rng)
        name = "hat" if kind == "off" else "kick" if i % 2 == 0 else "snare"
        c = int(round(t * fs))
        if c >= n:
            continue
        m = min(len(s), n - c)
        x[c:c + m] += s[:m]
        hits.append({"t": round(float(t), 3), "sound": name})
    if tonic_hz:
        tt = np.arange(n) / fs
        ph = 2 * np.pi * np.cumsum(tonic_hz * (1 + 0.005 * np.sin(2 * np.pi * 5 * tt))) / fs
        hum = np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph)
        win_n = int(round(win_s * fs))
        x += 0.5 * _env(modes, amps, "sine", win_n, n, 30.0, fs) * hum
    return _normalize(x), hits


# ------------------------------------------------------------------------ io --
def _normalize(x, peak=0.9):
    m = np.abs(x).max()
    return (x * (peak / m) if m > 0 else x).astype(np.float32)


def write_wav(path, x, fs=FS):
    wavfile.write(str(path), fs, (np.clip(x, -1, 1) * 32767).astype(np.int16))
