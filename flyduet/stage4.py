"""Stage 4: readouts, timeline.json and answer synthesis, tested on self-made sounds (no copyrighted audio).

Sounds (results/stage4/sounds/): fly_courtship (pulse 35 ms IPI 2 s, pause 1 s, sine 160 Hz 2 s, pause 1 s,
repeated), demo_music (synthetic 120 BPM, C major pop loop), silence. Each case runs score_song() and its
summary goes to results/stage4/<case>.json; the timelines live in results/<sound>-<key>/.
"""
import json

import numpy as np

from . import answer, audio, paths, progress, readout, song
from .stage1 import cached

OUT = paths.RESULTS / "stage4"
SOUND_DIR = OUT / "sounds"
DUR_S = 20.0
FS = 44100
CASES = [  # (case, sound, preset, virtual female)
    ("courtship_stable_vf1", "fly_courtship", "stable", True),
    ("music_stable_vf1", "demo_music", "stable", True),
    ("silence_stable_vf1", "silence", "stable", True),
    ("music_stable_vf0", "demo_music", "stable", False),
    ("courtship_base_vf1", "fly_courtship", "base", True),
    ("music_base_vf1", "demo_music", "base", True),
]


# ------------------------------------------------------------------ sounds --
def _note(f, dur, fs, kind="sine", decay=None):
    t = np.arange(int(dur * fs)) / fs
    ph = 2 * np.pi * f * t
    w = {"sine": np.sin(ph), "saw": 2 * ((f * t) % 1) - 1,
         "tri": 2 * np.abs(2 * ((f * t) % 1) - 1) - 1}[kind]
    env = np.minimum(1, t / 0.005) * (np.exp(-t / decay) if decay else 1)
    return w * env


def demo_music(dur_s=DUR_S, fs=FS, bpm=120.0, seed=0):
    """Self-made pop loop: C - F - G - C, kick/snare/hat, bass, pad and an 8th-note C-major melody."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * fs)
    x = np.zeros(n)
    beat = 60.0 / bpm
    bar = 4 * beat
    roots = [0, 5, 7, 0]  # C F G C (semitones above C), all major triads
    scale = [0, 2, 4, 7, 9, 12]  # C major pentatonic

    def add(sig, t, gain):
        i = int(t * fs)
        m = min(len(sig), n - i)
        if m > 0:
            x[i:i + m] += gain * sig[:m]

    def hz(semi, octave):  # C4 = 261.63 Hz
        return 261.63 * 2 ** (octave - 4 + semi / 12)

    for b in range(int(np.ceil(dur_s / bar))):
        t0 = b * bar
        r = roots[b % 4]
        for q in range(4):
            t = t0 + q * beat
            add(answer._kick(fs, 1.0) if q % 2 == 0 else answer._snare(fs, 0.8, rng), t, 0.6)
            add(_note(hz(r, 2), beat * 0.9, fs, "saw", 0.25), t, 0.25)
        for e in range(8):
            add(answer._hat(fs, 0.6, rng), t0 + e * beat / 2, 0.4)
            add(_note(hz(r + scale[rng.integers(len(scale))], 5), beat / 2 * 0.9, fs, "tri", 0.15),
                t0 + e * beat / 2, 0.15)
        for s in (r, r + 4, r + 7):
            add(_note(hz(s, 4), bar, fs, "sine"), t0, 0.06)
    return (0.5 * x / np.abs(x).max()).astype(np.float32)


def fly_courtship(dur_s=DUR_S, fs=FS):
    """Pulse (35 ms IPI, 170 Hz) 2 s, pause 1 s, sine (160 Hz) 2 s, pause 1 s, repeated."""
    p = audio.synth("pulse", 2.0, fs=fs, ipi_ms=35.0)[:, 0]
    s = audio.synth("sine", 2.0, fs=fs)[:, 0]
    gap = np.zeros(fs, np.float32)
    cyc = np.concatenate([p, gap, s, gap])
    return np.tile(cyc, int(np.ceil(dur_s * fs / len(cyc))))[: int(dur_s * fs)]


def make_sounds():
    SOUND_DIR.mkdir(parents=True, exist_ok=True)
    gens = {"fly_courtship": fly_courtship, "demo_music": demo_music,
            "silence": lambda: np.zeros(int(DUR_S * FS), np.float32)}
    out = {}
    for name, g in gens.items():
        p = SOUND_DIR / f"{name}.wav"
        if not p.exists():
            answer.write_wav(p, g(), FS)
            print(f"[ok] wrote {p.name}")
        out[name] = p
    return out


# ------------------------------------------------------------------- tests --
def t_detect():
    """Tempo and key estimates on the self-made sounds (demo_music is 120 BPM, C major by construction)."""
    def run():
        res = {}
        for name, p in make_sounds().items():
            x = audio.load_audio(p)[:, 0]
            res[name] = {"tempo": {k: v for k, v in answer.tempo(x).items() if k != "beats_s"},
                         "n_beats": len(answer.tempo(x)["beats_s"]), "key": answer.key(x)}
        res["expected"] = {"demo_music": {"bpm": 120.0, "key": "C major"}}
        return res
    return cached("detect", run, OUT)


def summarize(tl):
    a = tl["answer"]
    moves = {}
    for m in tl["moves"]:
        moves[m["move"]] = round(moves.get(m["move"], 0) + m["t1"] - m["t0"], 2)
    sc = tl["scores"]
    return {
        "dir": None, "model": {k: tl["model"][k] for k in ("preset", "dt_ms", "trials", "seed", "virtual_female", "sim_wall_s")},
        "song": {k: tl["song"][k] for k in ("tempo_bpm", "key", "segment_rule")},
        "scores_mean": {k: round(float(np.mean(v)), 2) for k, v in sc.items()},
        "scores_max": {k: round(float(np.max(v)), 2) for k, v in sc.items()},
        "move_seconds": moves, "n_move_segments": len(tl["moves"]),
        "events": {k: len(v) for k, v in tl["events"].items()},
        "answer_fraction": a["fraction"], "ipi": a["ipi"], "n_pulses": len(a["pulse_times_s"]),
        "n_beatbox_hits": len(a["beatbox_hits"]),
        "dance_mean_hz": {k: round(float(np.mean(tl["roles_hz"][k])), 2) for k in tl["dance_roles"]},
        "song_roles_mean_hz": {k: round(float(np.mean(tl["roles_hz"][k])), 2)
                               for k in ("pIP10", "P1 (pC1_*)", "dPR1", "vPR6", "TN1a", "AMMC-B1 candidates", "aPN1")
                               if k in tl["roles_hz"]},
    }


def t_case(case, sound, preset, vf):
    def run():
        p = make_sounds()[sound]
        tl = song.score_song(p, preset=preset, vf=vf, dur_s=DUR_S)
        s = summarize(tl)
        s["dir"] = tl["id"]
        return {"case": case, "sound": sound, **s}
    return cached(case, run, OUT)


def run_all():
    t_detect()
    for c in CASES:
        t_case(*c)
    return figure()


# ------------------------------------------------------------------ report --
def _j(n):
    return json.loads((OUT / f"{n}.json").read_text())


def timeline(case):
    return json.loads((paths.RESULTS / _j(case)["dir"] / "timeline.json").read_text())


MOVE_COLORS = {"idle": "#dddddd", "moonwalk": "C4", "sing": "C3", "jump": "C1", "turn": "C2", "groom": "C5",
               "fly": "C9", "walk": "C0"}
MODE_COLORS = {"quiet": "#eeeeee", "pulse": "C3", "sine": "C0"}


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(len(CASES), 2, figsize=(18, 3.0 * len(CASES)), squeeze=False)
    for r, (case, *_rest) in enumerate(CASES):
        tl = timeline(case)
        t = np.array(tl["t_s"])
        a = axes[r, 0]
        for k, c in (("listen", "C0"), ("court", "C3"), ("song_motor", "C1")):
            a.plot(t, tl["scores"][k], color=c, lw=1, label=k)
        a.axhline(0, color="k", lw=0.5)
        a2 = a.twinx()  # whole-network energy has a much larger range
        a2.plot(t, tl["scores"]["energy"], color="0.6", lw=0.8, ls="--")
        a2.set_ylabel("energy z (dashed)", fontsize=7, color="0.4")
        vf = tl["model"]["virtual_female"]
        a.set_title(f"{case}: scores (z vs silence), VF {'on ' + str(vf['rate_hz']) + ' Hz' if vf['on'] else 'off'}",
                    fontsize=9)
        a.set_xlim(0, t[-1])
        if r == 0:
            a.legend(fontsize=7, ncol=4)
        a = axes[r, 1]
        ms = tl["move_scores"]
        names = list(ms)
        M = np.array([ms[m] for m in names])
        lim = max(3.0, float(np.nanpercentile(np.abs(M), 99)))
        a.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(0, t[-1] + 0.05, len(names) - 0.5, -0.5))
        a.set_yticks(range(len(names)), names, fontsize=7)
        for seg in tl["moves"]:
            a.axvspan(seg["t0"], seg["t1"], ymin=1.0, ymax=1.06, color=MOVE_COLORS[seg["move"]], clip_on=False)
        w = tl["window_ms"] / 1000
        for i, m in enumerate(tl["answer"]["modes"]):
            if m != "quiet":
                a.axvspan(i * w, (i + 1) * w, ymin=-0.08, ymax=-0.02, color=MODE_COLORS[m], clip_on=False)
        a.set_title(f"move scores (z); top strip = chosen move, bottom strip = answer song mode; "
                    f"IPI {tl['answer']['ipi']['ipi_ms']:.1f} ms", fontsize=9)
    handles = [Patch(color=c, label=m) for m, c in MOVE_COLORS.items()] + \
              [Patch(color=MODE_COLORS[m], label=f"answer: {m}") for m in ("pulse", "sine")]
    fig.legend(handles=handles, loc="lower center", ncol=10, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    p = OUT / "stage4_summary.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def _nz(d):
    z = [k for k, v in d.items() if not v]
    return ", ".join(f"{k} {v}" for k, v in d.items() if v) + (f" (0 Hz: {', '.join(z)})" if z else "")


def log_step():
    det = _j("detect")
    lines = [
        f"Pipeline: flyduet/song.py score_song(path, jury='male') -> results/<song>-<key>/timeline.json + "
        f"answer_fly.wav, answer_fly_8va.wav, answer_beatbox.wav; key = sha256(file + all parameters); segment = "
        f"{DUR_S:g} s (loudest, chorus stand-in, or user start); 500 ms silent warm-up dropped; baseline = 5 s silence "
        "with the same virtual female (cached in results/baselines/).",
        "Readout (flyduet/readout.py): 50 ms windows, 5 ms recording bins; z = (250 ms moving average - baseline "
        "mean) / baseline sd (floor: one spike per role per window); scores = mean z of LISTEN / COURT / SONG_MOTOR "
        f"roles (Stage 3 lists); pulse = {', '.join(readout.PULSE)}, sine = {', '.join(readout.SINE)}; moves: "
        "highest move score >= 3 z, hysteresis (stay >= 1.5 z, switch margin 1 z), 600 ms minimum clip, else idle; "
        "events = rising edges >= 4 z; IPI = autocorrelation peak (15-100 ms) of the pulse premotor spikes, "
        "literature 35 ms if no rhythm (normalized peak < 0.1 or < 50 spikes).",
        "Answer (flyduet/answer.py): waveform synthetic (170 Hz Gaussian pulses, 160 Hz sine, optional octave up); "
        "sing windows = song-motor score >= 2 z, pulse vs sine by premotor scores; beatbox = musicalized "
        "(kick/snare/hat on the song's 8th-note grid in pulse bouts, tonic hum in sine bouts).",
        "Tempo/key check (signal processing, not the model): " + "; ".join(
            f"{k}: {v['tempo']['bpm']} BPM (conf {v['tempo']['confidence']}), key {v['key']['key']} "
            f"(r {v['key']['confidence']})" for k, v in det.items() if isinstance(v, dict) and "tempo" in v) +
        "; expected demo_music 120 BPM, C major.",
    ]
    for case, sound, preset, vf in CASES:
        s = _j(case)
        lines.append(
            f"{case} ({sound}, {preset}, VF {'on ' + str(s['model']['virtual_female']['rate_hz']) + ' Hz' if s['model']['virtual_female']['on'] else 'off'}, "
            f"{s['model']['trials']} trials, seed {s['model']['seed']}, dt {s['model']['dt_ms']} ms, sim {s['model']['sim_wall_s']} s): "
            f"mean/max z listen {s['scores_mean']['listen']}/{s['scores_max']['listen']}, court "
            f"{s['scores_mean']['court']}/{s['scores_max']['court']}, song-motor {s['scores_mean']['song_motor']}/"
            f"{s['scores_max']['song_motor']}, energy {s['scores_mean']['energy']}/{s['scores_max']['energy']}; moves (s) "
            f"{s['move_seconds']}; events {s['events']}; answer {s['answer_fraction']}, IPI {s['ipi']['ipi_ms']:.1f} ms "
            f"({'measured' if s['ipi']['measured_ipi_ms'] is not None and s['ipi']['strength'] >= 0.1 else 'default'}; "
            f"premotor peak {s['ipi']['measured_ipi_ms']}, strength {s['ipi']['strength']:.2f}; input envelope "
            f"{s['ipi']['input_envelope_ipi_ms']}); dance Hz {_nz(s['dance_mean_hz'])}; song roles Hz {_nz(s['song_roles_mean_hz'])}; "
            f"dir results/{s['dir']}/.")
    lines.append("Results: results/stage4/*.json, results/stage4/stage4_summary.png, results/<song>-<key>/.")
    progress.set_section("stage4", "Stage 4 - readouts, timeline.json, answer synthesis", lines)
    print((paths.DOCS / "PROGRESS.md").read_text().split("<!-- stage4 -->")[1])
