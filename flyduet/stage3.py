"""Stage 3: IPI sweep, duet test and controls (shuffled network, lesions, AMMC-B2/LN deletion, dt check).

Each condition: 2 s, 10 trials, seed 0. Readouts are per-trial mean rates of the roles in cell_types.json.
Scores are z-scores against the silence condition of the same network and input set (virtual female on/off).
Results: results/stage3/<name>.json, figure results/stage3/stage3_summary.png.
"""
import json

import numpy as np

from . import audio, data, paths, progress
from .stage1 import _jsonable, cached, network, roles

OUT = paths.RESULTS / "stage3"
DUR_MS = 2000.0
N_TRIALS = 10
IPIS = (15, 25, 35, 45, 60, 90)
VF_RATES = (10, 20, 40, 80)
VF_ROLES = ("ppk23 GRNs", "ppk25 GRNs", "LC10a")

LISTEN = ["AMMC-B1 candidates", "aPN1", "vPN1", "vpoEN", "WED118"]
COURT = ["P1 (pC1_*)", "P1_6a", "P1_5", "P1_10c", "P1_14a", "pIP10"]
SONG_MOTOR = ["dPR1", "vPR6", "vMS11", "TN1a", "vPR9", "dMS2", "vMS12", "vPR13", "dMS1", "wing direct MNs"]
DANCE = ["moonwalk: MDN", "jump: DNp01 (GF)", "turn: DNa01", "turn: DNa02", "groom: DNg11", "groom: aDN1/aDN2",
         "fly: DNg02", "fly: DNa08", "walk: DNp09"]
EXTRA = ["JO-B", "AMMC-B2/LN candidates", "pMP2", "DNp13", "DNa12 (aSP22)", "AN08B074", "pC1x"]
READ = LISTEN + COURT + SONG_MOTOR + DANCE + EXTRA
PLOT_ROLES = ["vPN1", "vpoEN", "P1 (pC1_*)", "pIP10", "AMMC-B1 candidates", "aPN1"]


# ---------------------------------------------------------------- helpers --
def _pulse_peak():
    return float(np.abs(audio.synth("pulse", 1.0, ipi_ms=35.0)).max())  # 35 ms train at 0.1 RMS


def sound(name, ipi_ms=35.0):
    if name == "pulse":
        return audio.synth("pulse", DUR_MS / 1000, ipi_ms=ipi_ms, pulse_peak=_pulse_peak())
    return audio.synth(name, DUR_MS / 1000)


_ENC = {}


def encoded(name, ipi_ms=35.0):
    k = (name, ipi_ms)
    if k not in _ENC:
        idx, rates, _ = audio.encode(sound(name, ipi_ms), data.load_neurons(), roles(),
                                     audio.EncoderConfig(normalize_rms=None))
        _ENC[k] = (idx, rates)
    return _ENC[k]


def vf_idx(R):
    return np.concatenate([R[k] for k in VF_ROLES])


def run_cond(net, R, snd="silence", ipi_ms=35.0, vf_hz=0.0, lesion=(), trials=N_TRIALS, dur=DUR_MS):
    """One condition -> {role: per-trial mean rate list}."""
    drive = []
    if snd != "silence":
        idx, rates = encoded(snd, ipi_ms)
        drive.append((net.local(idx), rates))
    if vf_hz:
        drive.append((net.local(vf_idx(R)), float(vf_hz)))
    les = np.concatenate([net.local(R[k]) for k in lesion]) if lesion else ()
    r = net.run(dur, trials, drive=drive, drive_bin_ms=1.0, lesion=les)
    pt = r["counts"] / (dur / 1000.0)
    out = {k: pt[net.local(R[k])].mean(0).tolist() for k in READ if len(net.local(R[k]))}
    out["_active_frac"] = float((r["rate_hz"] > 1).mean())
    out["_wall_s"] = r["wall_s"]
    return out


def zscore(cond, base):
    """Per role: (mean_cond - mean_base) / sd, sd = silence sd or, if 0, the pooled sd."""
    z = {}
    for k in READ:
        if k not in cond:
            continue
        a, b = np.array(cond[k]), np.array(base[k])
        sd = b.std(ddof=1)
        if sd == 0:
            sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        z[k] = 0.0 if sd == 0 else float((a.mean() - b.mean()) / sd)
    return z


def score(z, keys):
    v = [z[k] for k in keys if k in z]
    return float(np.mean(v)) if v else 0.0


def welch_t(a, b):
    a, b = np.asarray(a), np.asarray(b)
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return 0.0 if se == 0 else float((a.mean() - b.mean()) / se)


def mean(d, k):
    return float(np.mean(d[k])) if k in d else float("nan")


# ------------------------------------------------------------------ tests --
def t_vf_calibration(preset="stable", dt=0.5, target_pip10_hz=2.0):
    """Virtual female = constant Poisson input to ppk23/ppk25 GRNs and LC10a. Rule fixed in advance: the
    smallest rate in VF_RATES that gives pIP10 >= target Hz in silence (room to go up or down)."""
    def run():
        R, net = roles(), network(preset, dt)
        rows = {hz: run_cond(net, R, "silence", vf_hz=hz, trials=5, dur=1000.0) for hz in VF_RATES}
        ok = [hz for hz in VF_RATES if mean(rows[hz], "pIP10") >= target_pip10_hz]
        return {"preset": preset, "rule": f"smallest rate with pIP10 >= {target_pip10_hz} Hz in silence",
                "chosen_hz": ok[0] if ok else VF_RATES[-1], "rule_met": bool(ok),
                "by_rate": {hz: {k: mean(v, k) for k in COURT + ["DNp13", "TN1a", "dPR1", "_active_frac"]}
                            for hz, v in rows.items()}}
    return cached(f"vf_{preset}", run, OUT)


def vf_rate(preset):
    return t_vf_calibration(preset)["chosen_hz"]


def t_ipi(preset="stable", vf=True, lesion=(), shuffle_seed=None, dt=0.5, tag=None):
    """Pulse trains at each IPI (identical pulses), plus sine and silence."""
    name = tag or f"ipi_{preset}_vf{int(vf)}" + ("_shuffled" if shuffle_seed is not None else "")

    def run():
        R = roles()
        net = network(preset, dt, shuffle_seed=shuffle_seed)
        hz = vf_rate(preset) if vf else 0.0
        conds = {"silence": run_cond(net, R, "silence", vf_hz=hz, lesion=lesion)}
        for ipi in IPIS:
            conds[f"pulse{ipi}"] = run_cond(net, R, "pulse", ipi, vf_hz=hz, lesion=lesion)
        conds["sine"] = run_cond(net, R, "sine", vf_hz=hz, lesion=lesion)
        z = {c: zscore(v, conds["silence"]) for c, v in conds.items() if c != "silence"}
        curves = {k: [mean(conds[f"pulse{i}"], k) for i in IPIS] for k in READ if k in conds["silence"]}
        best = {k: (IPIS[int(np.argmax(v))] if max(v) > mean(conds["silence"], k) else None) for k, v in curves.items()}
        return {"preset": preset, "vf_hz": hz, "lesion": list(lesion), "shuffle_seed": shuffle_seed, "ipis": IPIS,
                "conds": conds, "z": z, "curves_hz": curves, "best_ipi": best,
                "scores": {c: {"listen": score(zc, LISTEN), "court": score(zc, COURT), "song_motor": score(zc, SONG_MOTOR)}
                           for c, zc in z.items()}}
    return cached(name, run, OUT)


DUET_LESIONS = {"none": (), "vpoEN": ("vpoEN",), "AN08B074": ("AN08B074",), "vpoEN+AN08B074": ("vpoEN", "AN08B074"),
                "JO-B": ("JO-B",), "pIP10": ("pIP10",)}


def t_duet(preset="stable", vf=True, shuffle_seed=None, dt=0.5, lesions=DUET_LESIONS, tag=None):
    """Does a 35 ms pulse song raise pIP10 and the song circuit over silence, and does the rise survive lesions?"""
    name = tag or f"duet_{preset}_vf{int(vf)}" + ("_shuffled" if shuffle_seed is not None else "") + (f"_dt{dt}" if dt != 0.5 else "")

    def run():
        R = roles()
        net = network(preset, dt, shuffle_seed=shuffle_seed)
        hz = vf_rate(preset) if vf else 0.0
        out = {"preset": preset, "vf_hz": hz, "dt": dt, "shuffle_seed": shuffle_seed, "lesions": {}}
        for lname, les in lesions.items():
            sil = run_cond(net, R, "silence", vf_hz=hz, lesion=les)
            pul = run_cond(net, R, "pulse", 35.0, vf_hz=hz, lesion=les)
            z = zscore(pul, sil)
            out["lesions"][lname] = {
                "silence": sil, "pulse": pul, "z": z,
                "delta_hz": {k: mean(pul, k) - mean(sil, k) for k in READ if k in sil},
                "welch_t": {k: welch_t(pul[k], sil[k]) for k in READ if k in sil},
                "scores": {"listen": score(z, LISTEN), "court": score(z, COURT), "song_motor": score(z, SONG_MOTOR)},
                "song_motor_hz": {c: float(np.mean([mean(d, k) for k in SONG_MOTOR if k in d])) for c, d in (("silence", sil), ("pulse", pul))}}
        return out
    return cached(name, run, OUT)


def downstream_types(group_idx, top=5):
    """Top postsynaptic types (by synapses) of a neuron set, excluding its own types."""
    pre, post, w = data.load_edges(mmap=True)
    neu = data.load_neurons()
    t = neu["type"].fillna("?").to_numpy()
    m = np.zeros(len(neu), bool)
    m[group_idx] = True
    sel = m[pre]
    own = set(t[group_idx])
    import pandas as pd
    s = pd.Series(np.asarray(w[sel]), index=t[np.asarray(post[sel])]).groupby(level=0).sum()
    s = s[[k not in own for k in s.index]].sort_values(ascending=False)
    return list(s.index[:top])


def t_dance_lesions(preset="stable", dt=0.5):
    """Each dance group: intact vs lesioned under pulse song + virtual female (and click for the GF):
    the group's own rate and its top downstream types."""
    def run():
        R = roles()
        neu = data.load_neurons()
        t = neu["type"].fillna("?").to_numpy()
        net = network(preset, dt)
        hz = vf_rate(preset)
        out = {"preset": preset, "vf_hz": hz, "groups": {}}
        for stim in ("pulse", "click"):
            drive = []
            idx, rates = encoded(stim)
            drive.append((net.local(idx), rates))
            if stim == "pulse":
                drive.append((net.local(vf_idx(R)), float(hz)))
            intact = net.run(DUR_MS, N_TRIALS, drive=drive, drive_bin_ms=1.0)["rate_hz"]
            for g in DANCE if stim == "pulse" else ["jump: DNp01 (GF)"]:
                ds = downstream_types(R[g])
                les = net.run(DUR_MS, N_TRIALS, drive=drive, drive_bin_ms=1.0, lesion=net.local(R[g]))["rate_hz"]
                dsr = {d: (float(intact[np.flatnonzero(t == d)].mean()), float(les[np.flatnonzero(t == d)].mean())) for d in ds}
                out["groups"][f"{g} | {stim}"] = {"own_intact_hz": float(intact[net.local(R[g])].mean()),
                                                   "own_lesioned_hz": float(les[net.local(R[g])].mean()),
                                                   "downstream_intact_vs_lesioned_hz": dsr}
        return out
    return cached(f"dance_lesions_{preset}", run, OUT)


def run_all():
    for p in ("stable", "base"):
        t_vf_calibration(p)
    t_ipi("stable", vf=False)
    t_ipi("stable", vf=True)
    t_ipi("base", vf=True)
    t_ipi("stable", vf=True, shuffle_seed=1)
    t_ipi("stable", vf=True, lesion=("AMMC-B2/LN candidates",), tag="ipi_stable_vf1_ammcB2_lesion")
    t_duet("stable", vf=True)
    t_duet("base", vf=True)
    t_duet("stable", vf=False, lesions={"none": ()})
    t_duet("stable", vf=True, shuffle_seed=1, lesions={"none": ()})
    t_dance_lesions("stable")
    t_duet("stable", vf=True, dt=0.1, lesions={"none": ()})
    return figure()


# ----------------------------------------------------------------- report --
def _j(n):
    return json.loads((OUT / f"{n}.json").read_text())


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets = [("ipi_stable_vf1", "stable + VF", "C0", "-"), ("ipi_stable_vf0", "stable, no VF", "C0", ":"),
            ("ipi_base_vf1", "base + VF", "C3", "-"), ("ipi_stable_vf1_shuffled", "shuffled + VF", "0.5", "--"),
            ("ipi_stable_vf1_ammcB2_lesion", "AMMC-B2/LN lesion + VF", "C2", "-.")]
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for i, role in enumerate(PLOT_ROLES):
        a = ax.flat[i]
        for name, lab, col, ls in sets:
            d = _j(name)
            y = np.array(d["curves_hz"].get(role, [np.nan] * len(IPIS))) - mean(d["conds"]["silence"], role)
            a.plot(IPIS, y, ls, color=col, marker="o", ms=3, label=lab)
        a.axvline(35, color="k", lw=0.5, ls=":")
        a.axhline(0, color="k", lw=0.5)
        a.set_title(f"{role}: pulse - silence (Hz)")
        a.set_xlabel("IPI (ms)")
    ax.flat[0].legend(fontsize=7)
    a = ax.flat[6]
    names = list(DUET_LESIONS)
    for j, (pre, col) in enumerate((("stable", "C0"), ("base", "C3"))):
        d = _j(f"duet_{pre}_vf1")["lesions"]
        a.bar(np.arange(len(names)) + 0.4 * j, [d[n]["delta_hz"]["pIP10"] for n in names], 0.4, color=col, label=pre)
    a.set_xticks(np.arange(len(names)) + 0.2, names, rotation=30, fontsize=7)
    a.set_title("Duet: pIP10 pulse - silence (Hz), VF on, by lesion")
    a.axhline(0, color="k", lw=0.5)
    a.legend(fontsize=7)
    a = ax.flat[7]
    for j, (pre, col) in enumerate((("stable", "C0"), ("base", "C3"))):
        d = _j(f"duet_{pre}_vf1")["lesions"]
        a.bar(np.arange(len(names)) + 0.4 * j, [d[n]["scores"]["song_motor"] for n in names], 0.4, color=col, label=pre)
    a.set_xticks(np.arange(len(names)) + 0.2, names, rotation=30, fontsize=7)
    a.set_title("Duet: song-motor score (mean z), VF on")
    a.axhline(0, color="k", lw=0.5)
    fig.tight_layout()
    p = OUT / "stage3_summary.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def log_step():
    vs, vb = _j("vf_stable"), _j("vf_base")
    ipi = {k: _j(k) for k in ("ipi_stable_vf1", "ipi_stable_vf0", "ipi_base_vf1", "ipi_stable_vf1_shuffled",
                              "ipi_stable_vf1_ammcB2_lesion")}
    du = {k: _j(k) for k in ("duet_stable_vf1", "duet_base_vf1", "duet_stable_vf0", "duet_stable_vf1_shuffled",
                             "duet_stable_vf1_dt0.1")}
    dl = _j("dance_lesions_stable")

    def best(d):
        return ", ".join(f"{k} {d['best_ipi'].get(k)}" for k in ("vPN1", "vpoEN", "P1 (pC1_*)", "pIP10", "AMMC-B1 candidates", "aPN1"))

    def duet_line(d, lname="none"):
        x = d["lesions"][lname]
        return (f"pIP10 {mean(x['silence'], 'pIP10'):.1f}->{mean(x['pulse'], 'pIP10'):.1f} Hz (t {x['welch_t']['pIP10']:.1f}), "
                f"P1 {mean(x['silence'], 'P1 (pC1_*)'):.2f}->{mean(x['pulse'], 'P1 (pC1_*)'):.2f}, song-motor mean "
                f"{x['song_motor_hz']['silence']:.2f}->{x['song_motor_hz']['pulse']:.2f} Hz, scores court {x['scores']['court']:.2f} "
                f"song {x['scores']['song_motor']:.2f}")

    lines = [
        "Setup: 2 s per condition, 10 trials, seed 0, dt 0.5 ms (dt 0.1 spot check), identical pulses (170 Hz, Gaussian sd 2.5 ms) "
        "at every IPI with the 35 ms train's peak; scores = mean z vs silence of the same input set. Virtual female (VF) = "
        f"Poisson to {' + '.join(VF_ROLES)}; rule: {vs['rule']} -> stable {vs['chosen_hz']} Hz, base {vb['chosen_hz']} Hz.",
        "IPI preferred (argmax of rate, None = no rise over silence): " + "; ".join(f"{k}: {best(v)}" for k, v in ipi.items()) + ".",
        "Duet (35 ms pulse vs silence): " + "; ".join(f"{k}: {duet_line(v)}" for k, v in du.items()) + ".",
        "Duet lesions (stable + VF): " + "; ".join(f"{n}: {duet_line(du['duet_stable_vf1'], n)}" for n in DUET_LESIONS if n != "none") + ".",
        "Duet lesions (base + VF): " + "; ".join(f"{n}: {duet_line(du['duet_base_vf1'], n)}" for n in DUET_LESIONS if n != "none") + ".",
        "Dance lesions (stable, pulse + VF; GF also click): " + "; ".join(
            f"{g}: own {v['own_intact_hz']:.1f}->{v['own_lesioned_hz']:.1f} Hz, downstream "
            + ", ".join(f"{d} {a:.1f}->{b:.1f}" for d, (a, b) in list(v["downstream_intact_vs_lesioned_hz"].items())[:3])
            for g, v in dl["groups"].items()) + ".",
        "Results: results/stage3/*.json, results/stage3/stage3_summary.png.",
    ]
    progress.set_section("stage3", "Stage 3 - IPI sweep, duet test, controls", lines)
    print((paths.DOCS / "PROGRESS.md").read_text().split("<!-- stage3 -->")[1])
