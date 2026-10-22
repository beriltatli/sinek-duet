"""Stage 2: audio encoder calibration (encoder alone, then through the connectome).

Results go to results/stage2/<name>.json; a test is skipped when its file exists.
"""
import json
from dataclasses import asdict

import numpy as np

from . import audio, data, paths, progress
from .stage1 import SONG_ROLES, _jsonable, cached, network, role_rates, roles, summary

OUT = paths.RESULTS / "stage2"
SOUNDS = ("pulse", "sine", "noise", "silence", "click")
DUR_MS = 2000.0
N_TRIALS = 10
DANCE_ROLES = ["moonwalk: MDN", "jump: DNp01 (GF)", "turn: DNa01", "turn: DNa02", "groom: DNg11",
               "groom: aDN1/aDN2", "fly: DNg02", "fly: DNa08", "walk: DNp09"]
TRACE_ROLES = ["JO-B", "AMMC-B1 candidates", "jump: DNp01 (GF)"]
SONG_DIR = paths.ROOT / "songs"
AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac")


def calibration_config():
    # synthetic sounds are made at known levels, so they are not re-normalized
    return audio.EncoderConfig(normalize_rms=None)


def t_encoder():
    """Encoder alone: group/band rates per calibration sound, time traces, and a level sweep."""
    def run():
        neu, R = data.load_neurons(), roles()
        cfg = calibration_config()
        out = {"config": asdict(cfg), "sounds": {}}
        for name in SOUNDS:
            idx, rates, tab = audio.encode(audio.synth(name, DUR_MS / 1000), neu, R, cfg)
            trace = {g: rates[:, (tab["group"] == g).to_numpy()].mean(1).reshape(-1, 5).mean(1).round(2)
                     for g in cfg.groups}  # 5 ms resolution
            out["sounds"][name] = {**audio.summarize(rates, tab), "trace_5ms": trace}
        tab = audio.jo_table(neu, R, cfg)
        out["n_neurons"] = tab.groupby(["group", "side"]).size().unstack(fill_value=0).to_dict()
        out["band_assignment"] = tab.groupby(["group", "type"])["band"].agg(lambda s: sorted(set(s))).to_dict()
        sweep = {}
        for db in range(-40, 25, 5):
            c = calibration_config()
            c.gain_db = float(db)
            _, rates, tab = audio.encode(audio.synth("pulse", 1.0), neu, R, c)
            sweep[db] = audio.summarize(rates, tab)["group"]
        out["pulse_level_sweep_db"] = sweep
        return out
    return cached("encoder", run, OUT)


def t_network(preset="stable", dt=0.5):
    """Each calibration sound through the connectome: song and dance readouts, GF time course."""
    def run():
        neu, R = data.load_neurons(), roles()
        cfg = calibration_config()
        net = network(preset, dt)
        rec_names = TRACE_ROLES
        rec = np.concatenate([net.local(R[k]) for k in rec_names])
        bounds = np.cumsum([0] + [len(net.local(R[k])) for k in rec_names])
        out = {"preset": preset, "dt": dt, "config": asdict(net.cfg), "encoder": asdict(cfg), "sounds": {}}
        for name in SOUNDS:
            idx, rates, tab = audio.encode(audio.synth(name, DUR_MS / 1000), neu, R, cfg)
            r = net.run(DUR_MS, N_TRIALS, drive=[(net.local(idx), rates)], drive_bin_ms=1.0,
                        record=rec, bin_ms=50.0)
            b = r["binned"].mean(2) / 0.05  # Hz per neuron, 50 ms bins
            out["sounds"][name] = {
                "summary": summary(net, r),
                "roles": role_rates(net, r, R, SONG_ROLES + DANCE_ROLES),
                "trace_50ms": {k: b[:, bounds[i]:bounds[i + 1]].mean(1).round(2) for i, k in enumerate(rec_names)},
                "pop_spikes_per_s": (r["pop_binned"].mean(1) / 0.05).round(1)}
        return out
    return cached(f"network_{preset}_dt{dt}", run, OUT)


def t_songs(preset="stable", dt=0.5, max_s=20.0):
    """Optional: encode the first `max_s` seconds of every audio file in Drive songs/ (none required)."""
    files = sorted(p for p in SONG_DIR.glob("*") if p.suffix.lower() in AUDIO_EXT) if SONG_DIR.exists() else []
    if not files:
        print(f"[skip] no audio files in {SONG_DIR} (optional; put your own songs there)")
        return None
    neu, R = data.load_neurons(), roles()
    res = {}
    for f in files:
        def run(f=f):
            x = audio.load_audio(f, dur_s=max_s)
            idx, rates, tab = audio.encode(x, neu, R, audio.EncoderConfig())
            net = network(preset, dt)
            r = net.run(len(rates) * 1.0, N_TRIALS, drive=[(net.local(idx), rates)], drive_bin_ms=1.0)
            return {"file": f.name, "seconds": len(rates) / 1000, "encoder": audio.summarize(rates, tab),
                    "roles": role_rates(net, r, R, SONG_ROLES + DANCE_ROLES), "summary": summary(net, r)}
        res[f.name] = cached(f"song_{f.stem}", run, OUT)
    return res


def figure(preset="stable", dt=0.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    enc = json.loads((OUT / "encoder.json").read_text())
    net = json.loads((OUT / f"network_{preset}_dt{dt}.json").read_text())
    fig = plt.figure(figsize=(16, 9))
    cols = {"JO-A": "#1b9e77", "JO-B": "#d95f02", "JO-D": "#7570b3"}
    for i, name in enumerate(SOUNDS):
        ax = fig.add_subplot(3, 5, i + 1)
        for g, tr in enc["sounds"][name]["trace_5ms"].items():
            t = np.arange(len(tr)) * 5
            ax.plot(t, tr, color=cols[g], lw=0.8, label=g)
        ax.set_title(f"{name}: JO input")
        ax.set_ylim(0, 180)
        if i == 0:
            ax.set_ylabel("mean rate (Hz)")
            ax.legend(fontsize=7)
        ax.set_xlabel("ms")
    names = SONG_ROLES[1:] + [k for k in DANCE_ROLES if k not in SONG_ROLES]
    M = np.array([[net["sounds"][s]["roles"][k].get("mean_hz", 0) for s in SOUNDS] for k in names])
    ax = fig.add_subplot(3, 5, (6, 13))
    im = ax.imshow(np.log1p(M), aspect="auto", cmap="magma")
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xticks(range(len(SOUNDS)), SOUNDS)
    for (a, b), v in np.ndenumerate(M):
        ax.text(b, a, f"{v:.1f}", ha="center", va="center", fontsize=6, color="w" if v < 20 else "k")
    ax.set_title(f"Model readout (Hz), preset {preset}, dt {dt} ms, {N_TRIALS} trials")
    fig.colorbar(im, ax=ax, label="log(1 + Hz)")
    ax = fig.add_subplot(3, 5, 14)
    sw = enc["pulse_level_sweep_db"]
    dbs = sorted(sw, key=float)
    for g in cols:
        ax.plot([float(d) for d in dbs], [sw[d][g] for d in dbs], color=cols[g], label=g)
    ax.set_xlabel("pulse song level (dB re 0.1 RMS)")
    ax.set_ylabel("mean rate (Hz)")
    ax.set_title("Encoder level curve")
    ax = fig.add_subplot(3, 5, 15)
    tr = net["sounds"]["click"]["trace_50ms"]
    t = np.arange(len(tr["jump: DNp01 (GF)"])) * 50
    for k, c in zip(TRACE_ROLES, ["#d95f02", "#666", "k"]):
        ax.plot(t, tr[k], label=k, color=c)
    ax.axvline(1000, color="r", ls=":")
    ax.set_title("click at 1000 ms")
    ax.set_xlabel("ms")
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = OUT / "stage2_calibration.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def run_all():
    t_encoder()
    t_network("stable", 0.5)
    t_network("base", 0.5)
    t_songs()
    return figure()


def log_step():
    enc = json.loads((OUT / "encoder.json").read_text())
    st = json.loads((OUT / "network_stable_dt0.5.json").read_text())
    ba = json.loads((OUT / "network_base_dt0.5.json").read_text())
    c = enc["config"]
    g = lambda s: ", ".join(f"{k} {v:.0f}" for k, v in enc["sounds"][s]["group"].items())
    rr = lambda d, s, keys: ", ".join(f"{k.split(': ')[-1]} {d['sounds'][s]['roles'][k]['mean_hz']:.1f}" for k in keys)
    keys = ["AMMC-B1 candidates", "aPN1", "vPN1", "vpoEN", "P1 (pC1_*)", "pIP10", "dPR1", "TN1a", "jump: DNp01 (GF)"]
    lines = [
        f"Encoder (flyduet/audio.py): antenna resonator f0 {c['antenna_f0']} Hz Q {c['antenna_q']} (assumption); "
        "bands JO-B <100 Hz + envelope of 100-800 Hz, JO-D 100-150/150-200, JO-A 200-400/400-800 Hz; "
        f"half-wave rectification with push/pull halves, LP {c['lp_tau_ms']} ms, adaptation {c['adapt_tau_ms']} ms "
        f"(alpha {c['adapt_alpha']}, envelope {c['env_adapt_alpha']}), rate = {c['r_max']:.0f} tanh(drive/{c['sat']}), "
        f"per-neuron gain jitter {c['gain_jitter']}; user songs normalized to RMS {audio.EncoderConfig().normalize_rms} "
        "(calibration sounds keep their level). Driven: JO-A, JO-B, "
        "JO-D by rootSide; JO-C/E/F/mz silent.",
        "Encoder mean rates (Hz, 2 s, songs at 0.1 RMS, click 10 ms at 1.0 RMS): " + "; ".join(
            f"{s}: {g(s)}" for s in SOUNDS) + ".",
        "Through the network (stable, dt 0.5, 10 trials, Hz): " + "; ".join(
            f"{s}: {rr(st, s, keys)}" for s in ("pulse", "sine", "click")) + ".",
        "Base preset, pulse: " + rr(ba, "pulse", keys) + ".",
        "Silence through the network: "
        f"{st['sounds']['silence']['summary']['total_spikes']:.0f} spikes (stable), "
        f"{ba['sounds']['silence']['summary']['total_spikes']:.0f} (base).",
        "Results: results/stage2/*.json, results/stage2/stage2_calibration.png. Package versions: "
        f"{progress.package_versions(('numpy', 'scipy', 'torch'))}; ffmpeg decodes user songs (songs/ on Drive).",
    ]
    progress.set_section("stage2", "Stage 2 - audio encoder and calibration", lines)
    print((paths.DOCS / "PROGRESS.md").read_text().split("<!-- stage2 -->")[1])
