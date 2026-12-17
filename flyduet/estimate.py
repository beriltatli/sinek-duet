"""Fast estimate for the website: fits web/estimator.json, which web/estimate.js uses for a visitor's own song.

    python3 -m flyduet.estimate PLAYER_DIR      # PLAYER_DIR = the built player/ with the four demo songs

The full simulation needs a GPU. In the demo simulations only the hearing groups and the Giant Fiber clearly follow the
sound, and their rate is close to a linear function of the antenna (JO) input. So the browser computes the JO input
exactly as audio.py does, and these groups get a non-negative linear fit: three 50 ms lags of the six JO bands. All
other groups replay the recorded silence run (with the female) or stay silent (alone). This is an estimate of the
model, not a simulation; the player labels it.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d
from scipy.optimize import nnls

from . import audio

FIT = ["AMMC-B1 candidates", "AMMC-B2/LN candidates", "aPN1", "jump: DNp01 (GF)"]
SONGS = ["music_vf1", "courtship_vf1", "music_vf0"]
LAGS, WIN = 3, 50


def features(wav, cfg):
    """[windows, bands]: mean JO rate per band (gain 1) in 50 ms windows."""
    x = audio.load_audio(wav)[:, 0].astype(float)
    rms = np.sqrt(np.mean(x ** 2))
    d = audio.band_drives(x * (cfg.normalize_rms / rms if rms else 1), cfg)
    out = []
    for b in cfg.bands:
        v = np.mean([cfg.r_max * np.tanh(d[k] / cfg.sat) for k in d if k.rstrip("+-") == b], 0)
        out.append(v[:len(v) // WIN * WIN].reshape(-1, WIN).mean(1))
    return np.array(out).T


def design(X):
    n = len(X)
    return np.hstack([np.vstack([np.zeros((k, X.shape[1])), X[:n - k]]) for k in range(LAGS)] + [np.ones((n, 1))])


def zparams(tl, key):
    """Baseline mean and sd of each role, recovered from the timeline's rates and z-scores."""
    out = {}
    for r, z in tl[key].items():
        hz = uniform_filter1d(np.array(tl["roles_hz"][r], float), 5, mode="nearest")
        z = np.array(z, float)
        if hz.std() > 1e-6 and z.std() > 1e-6:
            a, b = np.polyfit(hz, z, 1)
            out[r] = [round(-b / a, 4), round(1 / a, 4)]
        else:  # silent role: the sd floor of readout.baseline_stats
            out[r] = [0.0, round(1 / (tl["roles_n_neurons"][r] * 10 * WIN / 1000), 4)]
    return out


def build(player, out=Path(__file__).parent / "web" / "estimator.json"):
    player = Path(player)
    cfg = audio.EncoderConfig()
    tls = {c: json.loads((player / f"songs/{c}/timeline.json").read_text()) for c in SONGS + ["silence_vf1"]}
    D = {c: design(features(player / f"songs/{c}/song.wav", cfg)) for c in SONGS}

    def target(c, r):
        return np.array(tls[c]["network_spikes_per_s"] if r == "network" else tls[c]["roles_hz"][r], float)

    def fit(r, songs):
        # the offset column is the female's share; the weights are the sound's share
        M = np.vstack([np.c_[D[c][:, :-1], D[c][:, -1:] * c.endswith("vf1")] for c in songs])
        return nnls(M, np.concatenate([target(c, r) for c in songs]))[0][:-1]

    weights = {r: np.round(fit(r, SONGS), 5).tolist() for r in FIT + ["network"]}
    check = {}
    for r in FIT:  # fitted on one kind of sound, tested on the other
        for tr, te in ((["music_vf1", "music_vf0"], "courtship_vf1"), (["courtship_vf1"], "music_vf0")):
            p = D[te][:, :-1] @ fit(r, tr)
            check[f"{r} | {te}"] = round(float(np.corrcoef(p, target(te, r))[0, 1]), 2)
    w0 = 2 * np.pi * cfg.antenna_f0
    b, a = signal.bilinear([w0 ** 2], [1, w0 / cfg.antenna_q, w0 ** 2], cfg.fs)
    bands = {k: signal.butter(cfg.filter_order, f, "lowpass" if kind == "low" else "bandpass", fs=cfg.fs,
                              output="sos").tolist() for k, (kind, f) in cfg.bands.items()}
    enc = {k: getattr(cfg, k) for k in ("fs", "env_tau_ms", "lp_tau_ms", "adapt_tau_ms", "adapt_alpha",
                                        "env_adapt_alpha", "sat", "r_max", "normalize_rms")}
    js = {"encoder": {**enc, "antenna": [*b, *a], "bands": bands}, "lags": LAGS, "weights": weights,
          "z": {"female": zparams(tls["music_vf1"], "roles_z"), "alone": zparams(tls["music_vf0"], "roles_z")},
          "energy_ref": {"female": tls["silence_vf1"]["character"]["energy_ref_spikes_per_s"],
                         "alone": tls["music_vf0"]["character"]["energy_ref_spikes_per_s"]},
          "held_out_correlation": check}
    Path(out).write_text(json.dumps(js))
    return js


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1])["held_out_correlation"], indent=1))
