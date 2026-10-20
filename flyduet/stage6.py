"""Stage 6: the female jury (the pink-bow female). The FlyWire 783 female brain hears the male's answer song.

Tests (results/stage6/<name>.json, skipped when present):
  data     download + verify the FlyWire 783 tables, schemas, neuron/edge cache, docs/data_dictionary_female.md
  types    female cell-type roles with connectivity evidence and the male -> female map (docs/cell_types_female.md)
  sanity   silence stays quiet; labelled sugar GRNs -> MN9 (Shiu et al. 2024 ran this test on FlyWire 783, dt 0.1;
           here dt 0.5, whose effect Stage 1 measured, so it also runs on a CPU runtime)
  ipi      pulse trains at each IPI + sine, 2 s, 10 trials; side by side with the male (Stage 3, no virtual female)
  gain     35 ms pulse song with the female JO afferents' synapses x1, x4, x16, x32 (how much input the path needs)
  lesions  35 ms pulse song vs silence with JO-B, AMMC-B1, aPN1, vpoEN or pC1a-e silenced; shuffled control
  jury     verdicts: the reference fly song, silence and demo music heard directly, and the male's answer songs of
           the Stage 5 cases (score_song(jury="both"))
"""
import json
from dataclasses import asdict

import numpy as np

from . import app, audio, data, female, paths, progress, song, stage3, stage4, stage5
from .stage1 import cached, summary

OUT = female.OUT
PRESET, DT, TRIALS = "stable", 0.5, 10
DUR_MS = stage3.DUR_MS
IPIS = stage3.IPIS
READ = female.RECORD + ["JO-B"]
LESIONS = {"none": (), "JO-B": ("JO-B",), "AMMC-B1": ("AMMC-B1",), "aPN1": ("aPN1",), "vpoEN": ("vpoEN",),
           "pC1 (a-e)": ("pC1 (a-e)",)}
PLOT_ROLES = ["AMMC-B1", "aPN1", "vpoEN", "pC2l", "pC1 (a-e)", "vpoDN"]
JURY_DIRECT = [  # (case, sound): the female hears the sound itself
    ("reference_f", "fly_courtship"), ("music_f", "demo_music"), ("silence_f", "silence")]

COLUMN_NOTES = {
    "root_id": "FlyWire 783 neuron id (int64), the key of every table",
    "flow": "afferent / efferent / intrinsic", "super_class": "coarse class (optic, central, sensory, descending, ...)",
    "class": "class within the super class", "sub_class": "finer class", "hemilineage": "developmental hemilineage",
    "side": "left / right / center", "nerve": "nerve of entry or exit (sensory, motor, ...)",
    "primary_type": "consolidated cell type (the `type` used here)",
    "additional_type(s)": "other names / synonyms (e.g. 'vpoDN, pMN2', 'B1, aPN1')",
    "group": "neuropils with the neuron's input/output", "nt_type": "predicted neurotransmitter (neurons.csv: per "
    "neuron; connections.csv: per row)", "nt_type_score": "confidence of nt_type",
    "da_avg": "mean synapse NT probability (dopamine)", "ser_avg": "... serotonin", "gaba_avg": "... GABA",
    "glut_avg": "... glutamate", "ach_avg": "... acetylcholine", "oct_avg": "... octopamine",
    "cell_type": "FlyWire cell type", "hemibrain_type": "matched hemibrain type",
    "label": "community label (free text; several per neuron)", "user_id": "labeller id", "position": "label point "
    "(nm)", "supervoxel_id": "supervoxel of the label point", "label_id": "label id", "date_created": "label date",
    "user_name": "labeller", "user_affiliation": "labeller's lab",
    "pre_root_id": "presynaptic neuron", "post_root_id": "postsynaptic neuron", "neuropil": "neuropil of the synapses",
    "syn_count": "synapses of the pair in that neuropil (pairs with >= 5 synapses in total)",
}


# ---------------------------------------------------------------- helpers --
_ENC = {}


def encoded(name, ipi_ms=35.0):
    """Same calibration sounds as Stage 3 (identical pulses at every IPI), encoded onto the female JO."""
    k = (name, ipi_ms)
    if k not in _ENC:
        idx, rates, _ = audio.encode(stage3.sound(name, ipi_ms), female.load_neurons(), female.roles(),
                                     audio.EncoderConfig(normalize_rms=None))
        _ENC[k] = (idx, rates)
    return _ENC[k]


def run_cond(net, R, snd="silence", ipi_ms=35.0, lesion=(), trials=TRIALS, dur=DUR_MS):
    drive = []
    if snd != "silence":
        idx, rates = encoded(snd, ipi_ms)
        drive.append((net.local(idx), rates))
    les = np.concatenate([net.local(R[k]) for k in lesion]) if lesion else ()
    r = net.run(dur, trials, drive=drive, drive_bin_ms=1.0, lesion=les)
    pt = r["counts"] / (dur / 1000.0)
    out = {k: pt[net.local(R[k])].mean(0).tolist() for k in READ if len(net.local(R[k]))}
    out["_active_frac"] = float((r["rate_hz"] > 1).mean())
    out["_wall_s"] = r["wall_s"]
    return out


def zscore(cond, base):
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


def scores(z):
    return {"listen": stage3.score(z, female.LISTEN), "receptivity": stage3.score(z, female.RECEPT)}


# ------------------------------------------------------------------ tests --
def t_data():
    def run():
        files = {k: str(female.ensure_raw(k)) for k in female.FILES}
        schemas = {k: female.describe(k) for k in female.FILES}
        st = female.build()
        man = data.load_manifest()
        L = ["# Data dictionary: FlyWire 783 (female brain)", "", f"Source: {female.BASE_URL} ({female.CITATION}). "
             f"{female.LICENSE}.", "", "Built by flyduet.female.build(): data_cache/fw783/neurons_v1.feather (one row "
             "per neuron, `idx` = row) and data_cache/fw783/edges_v1/{pre,post,weight}.npy (connection rows summed per "
             "neuron pair over neuropils).", ""]
        for k, sch in schemas.items():
            m = man.get(f"fw783/{sch['file']}", {})
            L += [f"## {sch['file']} ({sch['rows']:,} rows, {m.get('bytes', 0) / 1e6:.1f} MB, md5 matches GCS: "
                  f"{m.get('md5_matches_gcs')})", "", "| column | dtype | nulls | meaning |", "|---|---|---|---|"]
            L += [f"| {c} | {t} | {sch['nulls'][c]:,} | {COLUMN_NOTES.get(c, '')} |" for c, t in sch["columns"].items()]
            L.append("")
        L += ["## Derived neuron table", "", "Columns renamed for the shared simulator: super_class -> superclass, "
              "primary_type -> type, additional_type(s) -> additional_types; side -> rootSide/somaSide (L/R); "
              "consensus_nt = nt_type mapped to MaleCNS names (ACH -> acetylcholine, ...), filled from the connection "
              "table where neurons.csv has none (nt_source); labels = all community labels joined by ' || '.", "",
              "```", json.dumps(st, indent=1), "```"]
        (paths.DOCS / "data_dictionary_female.md").write_text("\n".join(L) + "\n")
        return {"files": files, "manifest": {k: man.get(f"fw783/{v}") for k, v in female.FILES.items()},
                "schemas": schemas, "edges": st}
    return cached("data", run, OUT)


def t_types():
    def run():
        res = female.build_roles()
        return {"roles": {k: {x: v[x] for x in ("group", "n", "n_L", "n_R", "types", "nt", "n_with_output")}
                          for k, v in res["roles"].items()},
                "not_found": res["not_found"], "evidence": res["evidence"], "crossmap": res["crossmap"]}
    return cached("types", run, OUT)


def t_sanity(preset="base", dt=0.5):
    """1 s, 10 trials: no input; labelled sugar GRNs at 150 Hz (Shiu's drive) -> MN9."""
    def run():
        R = female.roles()
        net = female.network(preset, dt)
        out = {"preset": preset, "dt": dt, "config": asdict(net.cfg)}
        r = net.run(1000.0, TRIALS)
        out["silence"] = summary(net, r)
        grn = net.local(R["sugar GRN (labelled)"])
        for name, drive in (("sugar", [(grn, 150.0)]), ("none", [])):
            r = net.run(1000.0, TRIALS, drive=drive)
            rate = r["counts"] / 1.0  # 1 s -> Hz
            out[name] = {"n_grn": int(len(grn)),
                         "mn9_hz": float(rate[net.local(R["proboscis: MN9"])].mean()),
                         "mn9_per_neuron_hz": rate[net.local(R["proboscis: MN9"])].mean(1).round(1).tolist(),
                         "grn_hz": float(rate[grn].mean()) if len(grn) else None, "summary": summary(net, r)}
        return out
    return cached(f"sanity_{preset}_dt{dt}", run, OUT)


def t_ipi(preset=PRESET, dt=DT, shuffle_seed=None):
    name = f"ipi_{preset}" + ("_shuffled" if shuffle_seed is not None else "")

    def run():
        R = female.roles()
        net = female.network(preset, dt, shuffle_seed)
        conds = {"silence": run_cond(net, R)}
        for ipi in IPIS:
            conds[f"pulse{ipi}"] = run_cond(net, R, "pulse", ipi)
        conds["sine"] = run_cond(net, R, "sine")
        z = {c: zscore(v, conds["silence"]) for c, v in conds.items() if c != "silence"}
        curves = {k: [stage3.mean(conds[f"pulse{i}"], k) for i in IPIS] for k in READ if k in conds["silence"]}
        best = {k: (IPIS[int(np.argmax(v))] if max(v) > stage3.mean(conds["silence"], k) else None)
                for k, v in curves.items()}
        return {"preset": preset, "dt": dt, "shuffle_seed": shuffle_seed, "ipis": IPIS, "conds": conds, "z": z,
                "curves_hz": curves, "best_ipi": best, "scores": {c: scores(zc) for c, zc in z.items()}}
    return cached(name, run, OUT)


GAINS = (1.0, 4.0, 16.0, 32.0)


def t_gain(preset=PRESET, dt=DT):
    """How much hearing input does the female song path need? 35 ms pulse song vs silence with the JO afferents'
    synapses scaled by each gain (sim type_gains flag). A test, not a fit: the jury runs at gain 1."""
    def run():
        R = female.roles()
        out = {"preset": preset, "gains": GAINS, "by_gain": {}}
        for g in GAINS:
            net = female.network(preset, dt, jo_gain=g)
            sil, pul = run_cond(net, R, "silence"), run_cond(net, R, "pulse", 35.0)
            z = zscore(pul, sil)
            out["by_gain"][g] = {"pulse_hz": {k: stage3.mean(pul, k) for k in READ if k in pul},
                                 "silence_hz": {k: stage3.mean(sil, k) for k in READ if k in sil},
                                 "z": z, "scores": scores(z), "active_frac": pul["_active_frac"]}
        return out
    return cached(f"gain_{preset}", run, OUT)


def t_compare():
    """Male (Stage 3, stable, no virtual female) vs female on the same sounds, matched roles side by side."""
    def run():
        m = stage3.t_ipi("stable", vf=False)
        f = t_ipi()
        rows = []
        for mr, fr in female.MALE_MATCH.items():
            if mr not in m["conds"]["silence"] or fr not in f["conds"]["silence"]:
                rows.append({"male_role": mr, "female_role": fr, "missing": True})
                continue
            row = {"male_role": mr, "female_role": fr,
                   "silence_hz": [stage3.mean(m["conds"]["silence"], mr), stage3.mean(f["conds"]["silence"], fr)],
                   "best_ipi": [m["best_ipi"].get(mr), f["best_ipi"].get(fr)]}
            for c in ("pulse35", "sine", "pulse90"):
                row[f"z_{c}"] = [round(m["z"][c].get(mr, np.nan), 2), round(f["z"][c].get(fr, np.nan), 2)]
                row[f"delta_hz_{c}"] = [stage3.mean(m["conds"][c], mr) - stage3.mean(m["conds"]["silence"], mr),
                                        stage3.mean(f["conds"][c], fr) - stage3.mean(f["conds"]["silence"], fr)]
            rows.append(row)
        return {"note": "[male, female]; male = MaleCNS stable preset without the virtual female (results/stage3/"
                        "ipi_stable_vf0.json), female = FlyWire 783 stable preset; same sounds and encoder",
                "rows": rows,
                "scores": {"male": m["scores"]["pulse35"], "female": f["scores"]["pulse35"]}}
    return cached("compare", run, OUT)


def t_lesions(preset=PRESET, dt=DT):
    """35 ms pulse song vs silence with each lesion (silenced cells never spike); plus the degree-preserving
    shuffled female network (negative control)."""
    def run():
        R = female.roles()
        out = {"preset": preset, "lesions": {}}
        for tag, shuf, lesions in (("intact", None, LESIONS), ("shuffled", 1, {"none": ()})):
            net = female.network(preset, dt, shuf)
            for lname, les in lesions.items():
                sil = run_cond(net, R, "silence", lesion=les)
                pul = run_cond(net, R, "pulse", 35.0, lesion=les)
                z = zscore(pul, sil)
                key = lname if tag == "intact" else "shuffled network"
                out["lesions"][key] = {
                    "z": z, "scores": scores(z),
                    "delta_hz": {k: stage3.mean(pul, k) - stage3.mean(sil, k) for k in READ if k in sil},
                    "welch_t": {k: stage3.welch_t(pul[k], sil[k]) for k in READ if k in sil},
                    "silence_hz": {k: stage3.mean(sil, k) for k in READ if k in sil}}
        return out
    return cached(f"lesions_{preset}", run, OUT)


def _female_summary(r):
    sc = r["scores"]
    return {"verdict": r["verdict"], "verdict_stat": r["verdict_stat"], "input_level": r["model"]["input_level"],
            "mean_z": {k: round(float(np.mean(v)), 2) for k, v in sc.items()},
            "max_z": {k: round(float(np.max(v)), 2) for k, v in sc.items()},
            "roles_mean_z": {k: round(float(np.mean(v)), 2) for k, v in r["roles_z"].items()},
            "heart_mean": round(float(np.mean(r["heart"])), 3), "sim_wall_s": r["model"]["sim_wall_s"]}


def t_jury():
    def run():
        snd = stage4.make_sounds()
        out = {"preset": PRESET, "dt": DT, "trials": TRIALS, "config": asdict(female.FemaleConfig()), "cases": {}}
        for case, s in JURY_DIRECT:
            r = song.score_song(snd[s], jury="female", preset=PRESET, dt=DT, trials=TRIALS, dur_s=stage4.DUR_S)
            out["cases"][case] = {"heard": f"{s}.wav directly", "dir": r["id"], **_female_summary(r)}
        for case, s, preset, vf, title in stage5.CASES:
            tl = song.score_song(snd[s], jury="both", preset=preset, vf=vf, dt=DT, trials=TRIALS, dur_s=stage4.DUR_S)
            r = json.loads((paths.RESULTS / tl["id"] / tl["female"]["file"]).read_text())
            out["cases"][case] = {"heard": f"male answer song to {s}.wav ({title})", "dir": tl["id"],
                                  "male_answer_fraction": {m: round(float(np.mean(np.array(tl["answer"]["modes"]) == m)), 3)
                                                           for m in ("pulse", "sine", "quiet")},
                                  "male_court_mean_z": round(float(np.mean(tl["scores"]["court"])), 2),
                                  **_female_summary(r)}
        return out
    return cached("jury", run, OUT)


def build_player():
    """Rebuild the player with the Stage 5 demo songs, whose timelines now carry the female's verdict."""
    def run():
        snd = stage4.make_sounds()
        out = app.build_player()
        for case, s, *_rest, title in stage5.CASES:
            app.add_song(out, paths.RESULTS / stage5._j(case)["dir"], title, song_id=case, audio_path=snd[s],
                         self_made=True)
        z = app.zip_player()
        return {"player": str(out), "zip": str(z), "zip_mb": round(z.stat().st_size / 1e6, 2),
                "songs_with_female": [c[0] for c in stage5.CASES]}
    return cached("player", run, OUT)


def run_all():
    t_data()
    t_types()
    t_sanity("base", 0.5)
    t_sanity("stable", 0.5)
    t_ipi()
    t_ipi(shuffle_seed=1)
    t_compare()
    t_gain()
    t_lesions()
    t_jury()
    build_player()
    return figure()


# ----------------------------------------------------------------- report --
def _j(n):
    return json.loads((OUT / f"{n}.json").read_text())


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 4, figsize=(19, 12))
    f, fs, m = _j("ipi_stable"), _j("ipi_stable_shuffled"), stage3.t_ipi("stable", vf=False)
    inv = {v: k for k, v in female.MALE_MATCH.items()}
    for i, role in enumerate(PLOT_ROLES):
        a = ax.flat[i]
        for d, lab, col, ls, r in ((f, "female", "C3", "-", role), (fs, "female shuffled", "0.5", "--", role),
                                   (m, f"male ({inv.get(role, '-')})", "C0", ":", inv.get(role))):
            if r is None or r not in d["curves_hz"]:
                continue
            y = np.array(d["curves_hz"][r]) - stage3.mean(d["conds"]["silence"], r)
            a.plot(IPIS, y, ls, color=col, marker="o", ms=3, label=lab)
        a.axvline(35, color="k", lw=0.5, ls=":")
        a.axhline(0, color="k", lw=0.5)
        a.set_title(f"{role}: pulse - silence (Hz)", fontsize=10)
        a.set_xlabel("IPI (ms)")
        a.legend(fontsize=7)
    c = _j("compare")["rows"]
    c = [r for r in c if not r.get("missing")]
    a = ax.flat[6]
    x = np.arange(len(c))
    a.bar(x - 0.2, [r["z_pulse35"][0] for r in c], 0.4, color="C0", label="male")
    a.bar(x + 0.2, [r["z_pulse35"][1] for r in c], 0.4, color="C3", label="female")
    a.set_xticks(x, [r["female_role"] for r in c], rotation=40, fontsize=7, ha="right")
    a.set_title("35 ms pulse song: z vs silence, matched roles", fontsize=10)
    a.axhline(0, color="k", lw=0.5)
    a.legend(fontsize=7)
    le = _j("lesions_stable")["lesions"]
    a = ax.flat[7]
    names = list(le)
    a.bar(np.arange(len(names)) - 0.2, [le[n]["delta_hz"].get("vpoDN", 0) for n in names], 0.4, color="C3", label="vpoDN")
    a.bar(np.arange(len(names)) + 0.2, [le[n]["scores"]["receptivity"] for n in names], 0.4, color="C1",
          label="receptivity (z)")
    a.set_xticks(np.arange(len(names)), names, rotation=40, fontsize=7, ha="right")
    a.set_title("Lesions: pulse - silence (vpoDN Hz) and receptivity z", fontsize=10)
    a.axhline(0, color="k", lw=0.5)
    a.legend(fontsize=7)
    jy = _j("jury")["cases"]
    a = ax.flat[8]
    a.axis("off")
    txt = ["Jury (female verdicts):"]
    for case, v in jy.items():
        vd = v["verdict"]
        txt.append(f"{case}: {vd['decision']}  stat {vd['stat']} z  share {vd['share']}  ({v['heard'][:46]})")
    a.text(0, 1, "\n".join(txt), va="top", fontsize=8, family="monospace")
    for j, case in enumerate(["reference_f", "courtship_vf1", "music_vf1"]):
        a = ax.flat[9 + j]
        if case not in jy:
            a.axis("off")
            continue
        d = paths.RESULTS / jy[case]["dir"]
        r = json.loads((d / "female.json" if case.endswith("_f") else d / "female" / "female.json").read_text())
        t = np.array(r["t_s"])
        for key, col in (("listen", "C0"), ("receptivity", "C3"), ("vpoDN", "C1")):
            a.plot(t, r["scores"][key], color=col, lw=1, label=key)
        a.axhline(0, color="k", lw=0.5)
        a.set_title(f"{case}: female z vs silence -> {r['verdict']['decision']}", fontsize=10)
        a.legend(fontsize=7)
    fig.suptitle("Stage 6: female jury (FlyWire 783), model predictions, not measurements", fontsize=12)
    fig.tight_layout()
    p = OUT / "stage6_summary.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def log_step():
    d, ty = _j("data"), _j("types")
    sb, ss = _j("sanity_base_dt0.5"), _j("sanity_stable_dt0.5")
    f, fs, cmp_, le, jy, pl = (_j("ipi_stable"), _j("ipi_stable_shuffled"), _j("compare"), _j("lesions_stable"),
                               _j("jury"), _j("player"))
    gn = _j("gain_stable")
    st = d["edges"]
    roles_line = "; ".join(f"{k} {v['n']} ({', '.join(v['types'][:4])}{'...' if len(v['types']) > 4 else ''}; "
                           f"{v['n_with_output']} with output)" for k, v in ty["roles"].items())
    ev = ty["evidence"]
    frac = lambda k: f"{ev[k]['syn']} syn = {ev[k]['frac_of_dst_input']:.1%}"  # noqa: E731
    lines = [
        f"Data: FlyWire 783 Codex tables ({female.CITATION}; {female.LICENSE}); md5 matches GCS for all files: "
        f"{all(v and v['md5_matches_gcs'] for v in d['manifest'].values())}. {st['n_neurons']:,} neurons, "
        f"{st['pairs']:,} neuron pairs, {st['synapses_kept']:,} synapses (rows summed over neuropils; pairs >= "
        f"{st['min_pair_synapses']} synapses, as in Shiu et al. 2024). NT: {st['nt_source']} (source), "
        f"{st['unknown_nt_with_output']} neurons with output but no NT (sign 0 in BASE/stable). docs/"
        "data_dictionary_female.md.",
        f"Roles (docs/cell_types_female.md): {roles_line}.",
        f"Not found: {', '.join(female.NOT_FOUND)}. Evidence: JO-B -> AMMC-B1 {frac('JO-B -> AMMC-B1')} of AMMC-B1 input; "
        f"vpoEN -> vpoDN {frac('vpoEN -> vpoDN')}; pC1 -> vpoDN {frac('pC1 (a-e) -> vpoDN')}; vpoIN -> vpoDN "
        f"{frac('vpoIN -> vpoDN')}; hops from JO-B {ev['hops from JO-B']}; sugar GRN -> MN9 hops "
        f"{ev['hops from sugar GRNs to MN9']}.",
        f"Sanity (dt 0.5): silence active>1Hz {sb['silence']['active_gt1hz']} (base), {ss['silence']['active_gt1hz']} "
        f"(stable dt0.5); sugar GRNs ({sb['sugar']['n_grn']}) 150 Hz -> MN9 {sb['sugar']['mn9_hz']:.1f} Hz (base), "
        f"{ss['sugar']['mn9_hz']:.1f} Hz (stable); no input {sb['none']['mn9_hz']:.1f} Hz.",
        "IPI (female, stable, best IPI; None = no rise): " + ", ".join(f"{k} {f['best_ipi'].get(k)}" for k in PLOT_ROLES)
        + "; shuffled: " + ", ".join(f"{k} {fs['best_ipi'].get(k)}" for k in PLOT_ROLES)
        + f". Scores at 35 ms: female {f['scores']['pulse35']}, shuffled {fs['scores']['pulse35']}.",
        "Male vs female, 35 ms pulse z [male, female]: " + "; ".join(
            f"{r['male_role']}/{r['female_role']} {r['z_pulse35']}" for r in cmp_["rows"] if not r.get("missing")) + ".",
        "JO gain test (35 ms pulse, rate Hz; the jury runs at gain 1): " + "; ".join(
            f"x{float(g):g}: " + ", ".join(f"{k} {v['pulse_hz'].get(k, 0):.1f}" for k in ("AMMC-B1", "WED118 match",
                                                                                     "vpoEN", "pC1 (a-e)", "vpoDN"))
            for g, v in gn["by_gain"].items()) + ".",
        "Lesions (35 ms pulse vs silence; vpoDN delta Hz, receptivity z): " + "; ".join(
            f"{k}: {v['delta_hz'].get('vpoDN', 0):.2f} Hz, {v['scores']['receptivity']:.2f} z" for k, v in le["lesions"].items()) + ".",
        f"Verdict rule (design, FemaleConfig): receptivity = mean z of {', '.join(female.RECEPT)} vs silence; statistic = "
        f"mean of the top 25% windows; accept at >= 50% of the reference fly song's statistic and >= 1 z. Input level: "
        "sounding 50 ms windows at 0.1 RMS. Only the song's share of a female's choice is modelled (no smell, no sight).",
        "Jury: " + "; ".join(f"{c}: {v['verdict']['decision']} (stat {v['verdict']['stat']} z, share "
                             f"{v['verdict']['share']}, '{v['verdict']['text']}'"
                             + (f", male answer {v['male_answer_fraction']}" if "male_answer_fraction" in v else "") + ")"
                             for c, v in jy["cases"].items()) + ".",
        f"Player: rebuilt with the female (heart meter during the song, verdict finale after it); zip {pl['zip']} "
        f"({pl['zip_mb']} MB). score_song(path, jury='male'|'female'|'both').",
        "Results: results/stage6/*.json, results/stage6/stage6_summary.png; female sims cached in results/sims/female-*.",
    ]
    progress.set_section("stage6", "Stage 6 - female jury (FlyWire 783)", lines)
    print((paths.DOCS / "PROGRESS.md").read_text().split("<!-- stage6 -->")[1])
