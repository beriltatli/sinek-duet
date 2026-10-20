"""score_song(): a song file -> model readout timeline.json + answer songs (+ the female jury), cached on Drive.

Process first, play later: a 20 s segment (the loudest 20 s, a simple stand-in for the chorus, unless
`start_s` is given) is encoded into JO spikes and simulated; the results go to
results/<song>-<key>/ where <key> hashes the file content and every parameter. The user's audio is not
copied there (only its hash, the segment start and its length). The raw simulation output is cached in
results/sims/ so a readout or character change does not re-simulate.
"""
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import answer, audio, character, data, paths, readout
from .stage1 import _jsonable, network, roles
from .stage3 import COURT, DANCE, LISTEN, SONG_MOTOR, vf_rate

VERSION = 2      # timeline format / readout rules
SIM_VERSION = 1  # simulation output format (results/sims/)
SEGMENT_S = 20.0
BASE_DIR = paths.RESULTS / "baselines"
SIM_DIR = paths.RESULTS / "sims"
SIM_CFG = ("window_ms", "rec_bin_ms", "warmup_ms", "baseline_ms", "smooth_ms")  # fields the simulation depends on

# What each timeline field is. "model output" = computed by the connectome simulation (not a measurement of a
# real fly); "design" = a choice made for the app.
LABELS = {
    "scores.listen": "model output: mean z of " + ", ".join(LISTEN),
    "scores.court": "model output: mean z of " + ", ".join(COURT),
    "scores.song_motor": "model output: mean z of " + ", ".join(SONG_MOTOR),
    "scores.pulse": "model output: mean z of " + ", ".join(readout.PULSE),
    "scores.sine": "model output: mean z of " + ", ".join(readout.SINE),
    "scores.energy": "model output: z of whole-network spikes/s (raw values in network_spikes_per_s)",
    "scores_vs_alone": "model output: mean z vs silence WITHOUT the virtual female (female + sound effect)",
    "roles_z_vs_alone": "model output: dance-role z vs silence without the virtual female (used for the moves)",
    "roles_hz": "model output: mean rate per neuron of each cell-type role, 50 ms windows, mean of trials",
    "roles_z": "model output: z of the 250 ms moving average vs the silence baseline",
    "moves": "design: role -> move table, threshold, hysteresis, 600 ms minimum clip, answer-song windows = sing "
             "(the roles' activity is model output; dance z is vs silence without the virtual female)",
    "events": "model output (role z vs silence + female above threshold, 1 s cooldown); the event -> mood mapping "
              "in the app is design. startle = Giant Fiber (DNp01), shown as a short headphone-throw clip",
    "answer.modes": "song-motor score above a relative threshold (design: the song's top 25% windows and >= 1 z); "
                    "pulse vs sine premotor activity (model output)",
    "answer.amplitude": "design: song-motor score relative to its maximum in the sing windows (floor 0.3)",
    "answer.ipi": "model output when a rhythm is found in the pulse premotor spikes, else the literature default",
    "answer.waveform": "design: synthetic pulses (170 Hz) and sine (160 Hz); beatbox mode is musicalized",
    "song.tempo/key": "signal processing of the user's audio (not the fly model)",
    "character": "design: bars, mood card and speech bubbles built on the model outputs above (see bar_labels)",
    "female": "jury='both': the FlyWire 783 female brain hears answer_fly.wav (see flyduet.female.LABELS)",
}


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()[:40] or "song"


def pick_segment(x, fs, dur_s, start_s=None):
    """(start s, samples, rule): the loudest `dur_s` (1 s steps) unless start_s is given."""
    n, d = len(x), int(dur_s * fs)
    if n <= d:
        return 0.0, x, "whole file (shorter than the segment)"
    if start_s is not None:
        s = min(int(start_s * fs), n - d)
        return s / fs, x[s:s + d], "start given by the user"
    e = np.add.reduceat(x.astype(np.float64) ** 2, np.arange(0, n, fs))
    k = int(dur_s)
    c = np.convolve(e, np.ones(k), "valid")
    s = int(np.argmax(c)) * fs
    s = min(s, n - d)
    return s / fs, x[s:s + d], f"loudest {dur_s:g} s (stand-in for the chorus)"


def _cfg_key(*objs):
    return hashlib.sha256(json.dumps(_jsonable(objs), sort_keys=True, default=str).encode()).hexdigest()[:8]


def _sim_cfg(cfg):
    return {k: getattr(cfg, k) for k in SIM_CFG}


def baseline(net, R, preset, dt, vf_hz, trials, cfg):
    """Silence (+ the virtual female at vf_hz, 0 = alone) run, cached in results/baselines/."""
    p = BASE_DIR / f"baseline_{preset}_dt{dt:g}_vf{vf_hz:g}_tr{trials}_{_cfg_key(_sim_cfg(cfg), readout.RECORD, SIM_VERSION)}.json"
    if p.exists():
        b = json.loads(p.read_text())
    else:
        sim = readout.simulate(net, R, cfg, vf_hz=vf_hz, trials=trials, dur_ms=cfg.baseline_ms)
        b = _jsonable(readout.baseline_stats(sim, cfg))
        b.update(preset=preset, dt=dt, vf_hz=vf_hz, trials=trials, dur_ms=cfg.baseline_ms, wall_s=sim["wall_s"])
        BASE_DIR.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(b, indent=1))
        print(f"[ok] {p.name} ({sim['wall_s']:.1f} s)")
    for k in ("mean", "sd", "raw_mean", "sd_floor"):
        b[k] = np.asarray(b[k])
    return b


def _r(a, nd=2):
    return np.round(np.asarray(a, np.float64), nd).tolist()


def _save_sim(p, sim):
    arr = {k: np.asarray(sim[k]) for k in ("counts_5ms", "rate_win", "pop_win")}
    for k, v in sim.get("turn_lr", {}).items():
        for sd in "LR":
            arr[f"turn_lr|{k}|{sd}"] = np.asarray(v[sd])
    meta = {k: sim[k] for k in ("roles", "n_neurons", "trials", "wall_s")}
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, meta=np.array(json.dumps(meta)), **arr)


def _load_sim(p):
    z = np.load(p)
    sim = json.loads(str(z["meta"]))
    for k in ("counts_5ms", "rate_win", "pop_win"):
        sim[k] = z[k]
    for k in z.files:
        if k.startswith("turn_lr|"):
            _, role, sd = k.split("|")
            sim.setdefault("turn_lr", {}).setdefault(role, {})[sd] = z[k]
    return sim


def score_song(path, jury="male", dur_s=SEGMENT_S, start_s=None, preset="stable", vf=True, dt=0.5, trials=10,
               force=False, cfg=None, enc=None, out_dir=None):
    """Score one song. jury: "male" = the MaleCNS male hears the song (timeline.json + answer songs);
    "female" = the FlyWire 783 female brain hears the song itself (female.json, see female.score_female);
    "both" = the male's timeline plus the female hearing the male's answer song (timeline["female"]).
    vf: True = calibrated virtual-female rate for the preset (Stage 3), False = off, or a rate in Hz."""
    if jury not in ("male", "female", "both"):
        raise ValueError(f"jury must be 'male', 'female' or 'both', not {jury!r}")
    if jury == "female":
        from . import female
        return female.score_female(path, dur_s=dur_s, start_s=start_s, preset=preset, dt=dt, trials=trials,
                                   force=force)
    tl, out = _score_male(path, dur_s, start_s, preset, vf, dt, trials, force, cfg, enc, out_dir)
    if jury == "both" and ("female" not in tl or force):
        from . import female
        tl["female"] = female.judge_answer(out, tl, preset=preset, dt=dt, trials=trials, force=force)
        (out / "timeline.json").write_text(json.dumps(_jsonable(tl)))
        print(f"[ok] {out.name}/timeline.json: female verdict {tl['female']['verdict']['decision']}")
    return tl


def _score_male(path, dur_s, start_s, preset, vf, dt, trials, force, cfg, enc, out_dir):
    """The male part of score_song. Returns (timeline, its directory)."""
    path = Path(path)
    cfg = cfg or readout.ReadoutConfig()
    enc = enc or audio.EncoderConfig()
    vf_hz = float(vf_rate(preset)) if vf is True else float(vf or 0.0)
    sha = file_sha256(path)
    sim_params = {"sha256": sha, "dur_s": dur_s, "start_s": start_s, "preset": preset, "vf_hz": vf_hz, "dt": dt,
                  "trials": trials, "sim_version": SIM_VERSION, "readout_sim": _sim_cfg(cfg), "encoder": asdict(enc)}
    params = {**sim_params, "version": VERSION, "readout": asdict(cfg)}
    key = _cfg_key(params)
    out = Path(out_dir) if out_dir else paths.RESULTS / f"{slug(path.stem)}-{key}"
    tl_p = out / "timeline.json"
    if tl_p.exists() and not force:
        print(f"[skip] {out.name}/timeline.json exists")
        return json.loads(tl_p.read_text()), out

    fs = enc.fs
    x = audio.load_audio(path, fs=fs)[:, 0]
    st, seg, rule = pick_segment(x, fs, dur_s, start_s)
    neu, R = data.load_neurons(), roles()
    idx, rates, tab = audio.encode(seg[:, None], neu, R, enc)
    env_cols = (tab["band"] == "env").to_numpy()
    env = rates[:, env_cols].mean(1) if env_cols.any() else None
    net = network(preset, dt)
    base = baseline(net, R, preset, dt, vf_hz, trials, cfg)
    base_alone = baseline(net, R, preset, dt, 0.0, trials, cfg) if vf_hz else None
    sim_p = SIM_DIR / f"{slug(path.stem)}-{_cfg_key(sim_params)}.npz"
    if sim_p.exists() and not force:
        sim = _load_sim(sim_p)
        print(f"[skip] simulation cached ({sim_p.name})")
    else:
        sides = neu["rootSide"].fillna(neu["somaSide"]).fillna("?").to_numpy()
        sim = readout.simulate(net, R, cfg, idx, rates, vf_hz, trials, sides=sides)
        _save_sim(sim_p, sim)
    ro = readout.readout(sim, base, cfg, input_env=env, base_alone=base_alone)

    tem, k = answer.tempo(seg, fs), answer.key(seg, fs)
    sm = np.asarray(ro["scores"]["song_motor"])
    on = np.array(ro["modes"]) != "quiet"
    amps = np.clip(sm / sm[on].max(), 0.3, 1.0) if on.any() and sm[on].max() > 0 else np.full(len(sm), 0.3)
    out.mkdir(parents=True, exist_ok=True)
    fly, ptimes = answer.fly_song(ro["modes"], amps, cfg.window_ms, ro["ipi"]["ipi_ms"])
    fly8, _ = answer.fly_song(ro["modes"], amps, cfg.window_ms, ro["ipi"]["ipi_ms"], octave=1)
    bb, hits = answer.beatbox(ro["modes"], amps, cfg.window_ms, tem["beats_s"], k["tonic_hz"])
    files = {"fly": "answer_fly.wav", "fly_octave_up": "answer_fly_8va.wav", "beatbox": "answer_beatbox.wav"}
    for name, sig in (("fly", fly), ("fly_octave_up", fly8), ("beatbox", bb)):
        answer.write_wav(out / files[name], sig)

    n_win = len(ro["modes"])
    modes = np.array(ro["modes"])
    tl = {
        "version": VERSION,
        "id": out.name,
        "song": {"file": path.name, "sha256": sha, "segment_start_s": round(st, 3), "segment_s": round(len(seg) / fs, 3),
                 "segment_rule": rule, "tempo_bpm": tem["bpm"], "tempo_confidence": tem["confidence"],
                 "beats_s": tem["beats_s"], "key": k["key"], "key_confidence": k["confidence"],
                 "tonic_hz": k["tonic_hz"]},
        "model": {"connectome": "MaleCNS v1.0 (Berg et al. 2026)", "jury": "male", "preset": preset, "dt_ms": dt,
                  "trials": trials, "seed": net.cfg.seed, "sim_wall_s": round(sim["wall_s"], 1),
                  "virtual_female": {"on": vf_hz > 0, "rate_hz": vf_hz,
                                     "inputs": ["ppk23 GRNs", "ppk25 GRNs", "LC10a"]},
                  "baseline": f"silence + same virtual female, {cfg.baseline_ms / 1000:g} s, {trials} trials",
                  "baseline_alone": None if base_alone is None else
                  f"silence without the virtual female, {cfg.baseline_ms / 1000:g} s, {trials} trials (dance moves)",
                  "readout_config": asdict(cfg), "encoder_config": asdict(enc)},
        "labels": LABELS,
        "window_ms": cfg.window_ms,
        "t_s": _r(np.arange(n_win) * cfg.window_ms / 1000, 3),
        "scores": {k2: _r(v) for k2, v in ro["scores"].items()},
        "scores_vs_alone": {k2: _r(v) for k2, v in ro["scores_vs_alone"].items()},
        "network_spikes_per_s": _r(sim["pop_win"], 1),
        "roles_hz": {k2: _r(sim["rate_win"][:, i]) for i, k2 in enumerate(sim["roles"])},
        "roles_z": {k2: _r(v) for k2, v in ro["z"].items()},
        "roles_n_neurons": dict(zip(sim["roles"], sim["n_neurons"])),
        "roles_z_vs_alone": {k2: _r(ro["z_alone"][k2]) for k2 in DANCE if k2 in ro["z_alone"]},
        "dance_roles": [d for d in DANCE if d in sim["roles"]],
        "move_scores": {k2: _r(v) for k2, v in ro["move_scores"].items()},
        "turn_left_minus_right_hz": None if ro["turn_lr"] is None else _r(ro["turn_lr"]),
        "moves": ro["moves"],
        "events": ro["events"],
        "answer": {"modes": ro["modes"], "amplitude": _r(amps), "ipi": ro["ipi"], "sing_rule": ro["sing_rule"],
                   "fraction": {m: round(float((modes == m).mean()), 3) for m in ("pulse", "sine", "quiet")},
                   "pulse_times_s": ptimes, "beatbox_hits": hits, "files": files,
                   "waveform": "synthetic; rhythm and pulse/sine choice from the simulation",
                   "beatbox_musicalized": True},
    }
    # energy bar full scale (design): 3x the silence baseline, or the song's peak if that is higher
    tl["character"] = character.build(tl, max(3 * base["pop_mean"], float(np.max(sim["pop_win"]))))
    tl_p.write_text(json.dumps(_jsonable(tl)))
    print(f"[ok] {out.name}/timeline.json ({sim['wall_s']:.1f} s simulated wall time)")
    return json.loads(tl_p.read_text()), out
