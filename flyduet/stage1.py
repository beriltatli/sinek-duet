"""Stage 1: baseline simulation, timing, dt check, regime check, sanity path, subgraph mode.

Every test writes results/stage1/<name>.json (config, seed, numbers) and is skipped when that file exists.
"""
import json
import time
from dataclasses import asdict
from typing import Any

import numpy as np

from . import data, paths, progress, sim

OUT = paths.RESULTS / "stage1"
T_RUN = 1000.0
N_TRIALS = 10
DRIVE_HZ = 150.0  # Shiu's default Poisson rate


# ------------------------------------------------------------------ helpers --
def roles():
    ct = json.loads((paths.CACHE / "cell_types.json").read_text())
    return {k: np.array(v["idx"], np.int64) for k, v in ct["roles"].items()}


def _jsonable(x) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def cached(name, fn, out=None):
    out = out or OUT
    p = out / f"{name}.json"
    if p.exists():
        print(f"[skip] {p.name} exists")
        return json.loads(p.read_text())
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    res = fn()
    res["elapsed_s"] = round(time.time() - t, 1)
    p.write_text(json.dumps(_jsonable(res), indent=1))
    print(f"[ok] {p.name} ({res['elapsed_s']} s)")
    return res


def role_rates(net, r, R, names):
    """Mean rate (Hz) per role, with the across-trial sd of the role mean."""
    out = {}
    per_trial = r["counts"] / (r["t_run"] / 1000.0)
    for k in names:
        li = net.local(R[k])
        if len(li) == 0:
            out[k] = {"n": 0}
            continue
        m = per_trial[li].mean(0)
        out[k] = {"n": int(len(li)), "mean_hz": float(m.mean()), "sd_hz": float(m.std()),
                  "per_neuron_hz": per_trial[li].mean(1).round(2).tolist()}
    return out


def summary(net, r, top=10):
    rate = r["rate_hz"]
    t = net.neurons["type"].fillna("?").to_numpy()
    o = np.argsort(-rate)[:top]
    return {"active_gt1hz": int((rate > 1).sum()), "active_frac": float((rate > 1).mean()),
            "gt100hz": int((rate > 100).sum()), "max_hz": float(rate.max()), "total_spikes": float(r["counts"].sum()),
            "wall_s": r["wall_s"], "steps": r["steps"], "ms_per_step": 1000 * r["wall_s"] / max(r["steps"], 1),
            "sec_per_sim_sec": r["wall_s"] / (r["t_run"] / 1000.0),
            "top": [(t[i], round(float(rate[i]), 1)) for i in o]}


_NET = {}


def network(preset, dt, keep=None, key=None, shuffle_seed=None):
    """Reuse built networks within a session (building the full graph takes a few seconds)."""
    k = (preset, dt, key, shuffle_seed)
    if k not in _NET:
        cfg = sim.preset(preset, dt=dt)
        net = sim.Network(cfg, keep=keep, shuffle_seed=shuffle_seed)
        print(f"  built {preset} dt={dt} {key or 'full'}{' shuffled' if shuffle_seed is not None else ''}: "
              f"{net.n:,} neurons, {net.n_edges:,} edges "
              f"in {net.build_s:.1f}s on {net.device}")
        _NET.clear()  # keep one network on the GPU at a time
        _NET[k] = net
    return _NET[k]


SONG_ROLES = ["JO-B", "AMMC-B1 candidates", "AMMC-B2/LN candidates", "aPN1", "vPN1", "vpoEN", "WED118",
              "P1 (pC1_*)", "P1_6a", "P1_14a", "pIP10", "pMP2", "dPR1", "vPR6", "TN1a", "jump: DNp01 (GF)"]
SUGAR_ROLES = ["sugar GRN (putative)", "sweet 2nd-order", "proboscis: MN9"]


# -------------------------------------------------------------------- tests --
def t_silence(preset="base", dt=0.1):
    """No input for 1 s: the network must stay silent."""
    def run():
        net = network(preset, dt)
        r = net.run(T_RUN, N_TRIALS)
        return {"preset": preset, "config": asdict(net.cfg), "summary": summary(net, r)}
    return cached(f"silence_{preset}_dt{dt}", run)


def t_sugar(preset="base", dt=0.1):
    """Sanity path: putative sugar GRNs at 150 Hz -> MN9; controls: no input, sweet 2nd-order silenced;
    then 500 ms on / 500 ms off to show the network returns to rest."""
    def run():
        R = roles()
        net = network(preset, dt)
        grn = net.local(R["sugar GRN (putative)"])
        out = {"preset": preset, "config": asdict(net.cfg), "drive_hz": DRIVE_HZ, "n_grn": len(grn)}
        conds = {"sugar": dict(drive=[(grn, DRIVE_HZ)]), "none": {},
                 "sugar_sweet2_silenced": dict(drive=[(grn, DRIVE_HZ)], silence=net.local(R["sweet 2nd-order"]))}
        for name, kw in conds.items():
            r = net.run(T_RUN, N_TRIALS, **kw)
            out[name] = {"roles": role_rates(net, r, R, SUGAR_ROLES), "summary": summary(net, r)}
        rate = np.zeros((20, len(grn)), np.float32)
        rate[:10] = DRIVE_HZ  # 50 ms bins: on for 500 ms, then off
        r = net.run(T_RUN, N_TRIALS, drive=[(grn, rate)], record=net.local(R["proboscis: MN9"]))
        out["on_off"] = {"pop_spikes_per_bin": r["pop_binned"].mean(1).tolist(),
                         "mn9_spikes_per_bin": r["binned"].sum(1).mean(1).tolist(), "bin_ms": r["bin_ms"]}
        return out
    return cached(f"sugar_{preset}_dt{dt}", run)


def t_jo_regime(preset, dt=0.5):
    """JO-B at 150 Hz: is the network quiet, local, or epileptic under this preset?"""
    def run():
        R = roles()
        net = network(preset, dt)
        r = net.run(T_RUN, N_TRIALS, drive=[(net.local(R["JO-B"]), DRIVE_HZ)])
        return {"preset": preset, "config": asdict(net.cfg), "roles": role_rates(net, r, R, SONG_ROLES),
                "summary": summary(net, r)}
    return cached(f"jo_{preset}_dt{dt}", run)


def t_dt(preset="base"):
    """dt 0.1 vs 0.5 ms on the sugar and JO-B conditions: accuracy and speed."""
    def run():
        R = roles()
        out: dict = {"preset": preset}
        rates = {}
        for dt in (0.1, 0.5):
            net = network(preset, dt)
            for cond, idx in (("sugar", R["sugar GRN (putative)"]), ("jo", R["JO-B"])):
                r = net.run(T_RUN, N_TRIALS, drive=[(net.local(idx), DRIVE_HZ)])
                rates[(cond, dt)] = r["rate_hz"]
                out[f"{cond}_dt{dt}"] = {"summary": summary(net, r),
                                         "roles": role_rates(net, r, R, SUGAR_ROLES if cond == "sugar" else SONG_ROLES)}
        for cond in ("sugar", "jo"):
            a, b = rates[(cond, 0.1)], rates[(cond, 0.5)]
            act = (a > 1) | (b > 1)
            out[f"{cond}_compare"] = {
                "n_active_either": int(act.sum()),
                "pearson_log_rate": float(np.corrcoef(np.log1p(a[act]), np.log1p(b[act]))[0, 1]) if act.sum() > 2 else None,
                "mean_abs_diff_hz": float(np.abs(a[act] - b[act]).mean()) if act.any() else 0.0,
                "jaccard_active": float(((a > 1) & (b > 1)).sum() / max(act.sum(), 1))}
        return out
    return cached(f"dt_{preset}", run)


def t_subgraph(preset="base", dt=0.5, lengths=(4, 5), min_w=5):
    """Subgraph of short paths JO / sugar GRNs -> song and dance neurons; compare to the full graph."""
    def run():
        R = roles()
        pre, post, w = data.load_edges(mmap=False)
        n = len(data.load_neurons())
        src = np.concatenate([R[k] for k in ("JO-A", "JO-B", "JO-D", "sugar GRN (putative)")])
        tgt = np.concatenate([R[k] for k, (grp) in _role_groups().items()
                              if grp in ("song", "song_vnc", "song_motor", "dance")])
        full = network(preset, dt)
        ref = {}
        for cond, idx in (("jo", R["JO-B"]), ("sugar", R["sugar GRN (putative)"])):
            r = full.run(T_RUN, N_TRIALS, drive=[(full.local(idx), DRIVE_HZ)])
            ref[cond] = (r["rate_hz"], summary(full, r))
        out = {"preset": preset, "dt": dt, "min_w": min_w, "full": {c: v[1] for c, v in ref.items()}}
        for k in lengths:
            keep = sim.path_mask(pre, post, w, n, src, tgt, max_len=k, min_w=min_w)
            net = network(preset, dt, keep=keep, key=f"k{k}")
            row = {"n_neurons": int(keep.sum()), "frac_neurons": float(keep.mean()), "n_edges": net.n_edges}
            for cond, idx in (("jo", R["JO-B"]), ("sugar", R["sugar GRN (putative)"])):
                r = net.run(T_RUN, N_TRIALS, drive=[(net.local(idx), DRIVE_HZ)])
                a = ref[cond][0][net.global_idx]
                b = r["rate_hz"]
                act = (a > 1) | (b > 1)
                names = SUGAR_ROLES if cond == "sugar" else SONG_ROLES
                row[cond] = {"summary": summary(net, r), "roles": role_rates(net, r, R, names),
                             "pearson_log_rate_vs_full": float(np.corrcoef(np.log1p(a[act]), np.log1p(b[act]))[0, 1])
                             if act.sum() > 2 else None,
                             "speedup_vs_full": ref[cond][1]["wall_s"] / max(r["wall_s"], 1e-9)}
            out[f"k{k}"] = row
        return out
    return cached(f"subgraph_{preset}_dt{dt}", run)


def _role_groups():
    ct = json.loads((paths.CACHE / "cell_types.json").read_text())
    return {k: v["group"] for k, v in ct["roles"].items()}


# ------------------------------------------------------------------- report --
def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    s = json.loads((OUT / "sugar_base_dt0.1.json").read_text())
    conds = ["none", "sugar", "sugar_sweet2_silenced"]
    m = [s[c]["roles"]["proboscis: MN9"]["mean_hz"] for c in conds]
    e = [s[c]["roles"]["proboscis: MN9"]["sd_hz"] for c in conds]
    ax[0].bar(range(3), m, yerr=e, color=["#999", "#d95f02", "#7570b3"])
    ax[0].set_xticks(range(3), ["no input", "sugar GRN 150 Hz", "+ sweet 2nd-order\nsilenced"])
    ax[0].set_ylabel("MN9 rate (Hz)")
    ax[0].set_title("Sanity path: sugar -> MN9 (base, dt 0.1 ms)")
    oo = s["on_off"]
    tt = np.arange(len(oo["pop_spikes_per_bin"])) * oo["bin_ms"]
    ax[1].plot(tt, np.array(oo["pop_spikes_per_bin"]) / (oo["bin_ms"] / 1000), color="k")
    ax[1].axvspan(0, 500, color="#d95f02", alpha=0.15)
    ax[1].set_xlabel("time (ms)")
    ax[1].set_ylabel("network spikes / s")
    ax[1].set_title("Sugar on 0-500 ms, then off")
    names = ["shiu", "base", "stable"]
    vals = []
    for p in names:
        f = OUT / f"jo_{p}_dt0.5.json"
        vals.append(100 * json.loads(f.read_text())["summary"]["active_frac"] if f.exists() else np.nan)
    ax[2].bar(range(3), vals, color=["#e7298a", "#1b9e77", "#66a61e"])
    ax[2].set_xticks(range(3), ["Shiu signs\n(unknown +1)", "base\n(unknown 0)", "stable\n(fixes on)"])
    ax[2].set_ylabel("% of neurons > 1 Hz")
    ax[2].set_title("JO-B 150 Hz: network regime (dt 0.5 ms)")
    fig.tight_layout()
    p = OUT / "stage1_summary.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def run_all():
    t_silence("base", 0.1)
    t_sugar("base", 0.1)
    t_sugar("stable", 0.1)
    for p in ("shiu", "base", "stable"):
        t_jo_regime(p, 0.5)
    t_dt("base")
    t_subgraph("base", 0.5)
    return figure()


def log_step():
    J = lambda n: json.loads((OUT / f"{n}.json").read_text())
    sil, sug, sst, dtc, sub = J("silence_base_dt0.1"), J("sugar_base_dt0.1"), J("sugar_stable_dt0.1"), J("dt_base"), J("subgraph_base_dt0.5")
    jo = {p: J(f"jo_{p}_dt0.5") for p in ("shiu", "base", "stable")}
    mn9 = lambda d, c: d[c]["roles"]["proboscis: MN9"]
    t01, t05 = dtc["sugar_dt0.1"]["summary"], dtc["sugar_dt0.5"]["summary"]
    lines = [
        "Model: Shiu et al. 2024 LIF (model.py default_params read from GitHub: v_0 = v_rst = -52, v_th = -45 mV, "
        "t_mbr 20, tau 5, t_rfc 2.2, t_dly 1.8 ms, w_syn 0.275 mV, Poisson 150 Hz x f_poi 250); exact linear "
        "integration, PyTorch on CUDA, event-driven propagation (only spiking neurons' outgoing edges; identical "
        "spike counts to the CSR SpMM path in a CPU check, ~7x faster on the T4), 10 trials batched, seed 0.",
        "Sign rule: ACh +, GABA/Glu/histamine -; unknown NT and monoamines = 0 by default (config flags "
        "unknown_sign, monoamine_sign). Shiu's model.py does not set signs (they come with its connectivity file).",
        f"Silence (no input, 1 s, full graph): {sil['summary']['total_spikes']:.0f} spikes.",
        f"Sanity (putative sugar GRNs LB3a-d at 150 Hz, base, dt 0.1): MN9 {mn9(sug, 'sugar')['mean_hz']:.1f} +- "
        f"{mn9(sug, 'sugar')['sd_hz']:.1f} Hz (per cell {mn9(sug, 'sugar')['per_neuron_hz']}); no input "
        f"{mn9(sug, 'none')['mean_hz']:.1f} Hz; sweet 2nd-order silenced {mn9(sug, 'sugar_sweet2_silenced')['mean_hz']:.1f} Hz. "
        f"Stable preset: MN9 {mn9(sst, 'sugar')['mean_hz']:.1f} Hz.",
        "JO-B 150 Hz regime (dt 0.5): " + "; ".join(
            f"{p} {100 * jo[p]['summary']['active_frac']:.2f}% active, {jo[p]['summary']['gt100hz']} cells > 100 Hz"
            for p in jo) + ".",
        "JO-B 150 Hz song readout (base): " + ", ".join(
            f"{k} {v['mean_hz']:.1f}" for k, v in jo["base"]["roles"].items() if v.get("n")) + " Hz.",
        f"dt: sugar MN9 {dtc['sugar_dt0.1']['roles']['proboscis: MN9']['mean_hz']:.1f} Hz (0.1 ms) vs "
        f"{dtc['sugar_dt0.5']['roles']['proboscis: MN9']['mean_hz']:.1f} Hz (0.5 ms); log-rate r = "
        f"{dtc['sugar_compare']['pearson_log_rate']:.3f} (sugar), {dtc['jo_compare']['pearson_log_rate']:.3f} (JO-B); "
        f"speed {t01['sec_per_sim_sec']:.1f} vs {t05['sec_per_sim_sec']:.1f} s per simulated s (10 trials).",
        "Subgraph (neurons on paths JO/sugar GRN -> song/dance types of <= k hops, edges >= 5 synapses): " + "; ".join(
            f"k={k[1:]} {sub[k]['n_neurons']:,} neurons, r(JO-B) {sub[k]['jo']['pearson_log_rate_vs_full']:.3f}, "
            f"speedup {sub[k]['jo']['speedup_vs_full']:.1f}x" for k in ("k4", "k5")) + ".",
        "On/off (sugar 0-500 ms, then nothing): base keeps "
        f"{np.mean(sug['on_off']['pop_spikes_per_bin'][12:]) * 20:,.0f} network spikes/s after the input stops "
        "(self-sustained loops); stable falls to "
        f"{np.mean(sst['on_off']['pop_spikes_per_bin'][12:]) * 20:,.0f} within 100 ms.",
        "Decision: default preset for Stages 2-4 = 'stable' (adaptation 1.5 mV/200 ms, soft cap 120, same-type x0.1, "
        "fan-in (5000/n)^0.5, DN->VNC x3; ideas from flyverse-core notes, no code copied); 'base' and 'shiu' kept "
        "as comparisons. Shiu-style signs (unknown NT +1) are epileptic on MaleCNS.",
        "Decision: full graph at dt 0.5 ms for sweeps (log-rate r vs 0.1 ms >= 0.95, 5x faster), 0.1 ms spot checks "
        "for final numbers. Path subgraphs are not worth it (k=4: 2.1x faster but r = 0.62 vs full).",
        "Finding: JO-B alone does not reach the song decision circuit (vPN1, vpoEN, pC1, pIP10 ~0 Hz in every "
        "preset); it drives AMMC candidates and the Giant Fiber (base 81 Hz, stable 39 Hz).",
        "SpMM baseline timing for the record: 149 s per simulated s at dt 0.1 (10 trials, T4).",
        "Results: results/stage1/*.json, results/stage1/stage1_summary.png.",
    ]
    progress.set_section("stage1", "Stage 1 - baseline simulation and sanity tests", lines)
    print((paths.DOCS / "PROGRESS.md").read_text().split("<!-- stage1 -->")[1])
