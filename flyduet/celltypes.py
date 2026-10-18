"""Cell-type mapping for the song and dance circuits, with connectivity evidence.

Every literature name is looked up with a regex on the MaleCNS `type` column
(and, where noted, `synonyms`). Names that do not exist are reported as
NOT FOUND together with connectivity-derived candidates. Running `build()`
writes docs/cell_types.md and data_cache/cell_types.json.
"""
import json

import numpy as np
import pandas as pd

from . import paths
from .graph import Connectome

# Sweet second-order neurons found by literature name in the `synonyms` column.
SWEET2_RX = r"^(GNG232|GNG132|GNG175|GNG229|DNge173|DNge174|ANXXX462a|GNG215|DNg67|GNG108)$"

# role -> (group, regex on `type`, literature name / note)
ROLES = {
    # --- hearing (Johnston's organ and second/third order)
    "JO-A": ("hearing", r"^JO-A", "JO-A: >100 Hz vibration"),
    "JO-B": ("hearing", r"^JO-B", "JO-B: <100 Hz, main song channel"),
    "JO-D": ("hearing", r"^JO-D", "JO-D: 100-200 Hz (types JO-DA, JO-DP)"),
    "JO-C": ("hearing_silent", r"^JO-C", "JO-C: wind/gravity, silent in song path"),
    "JO-E": ("hearing_silent", r"^JO-E", "JO-E: wind/gravity, silent in song path"),
    "JO-F": ("hearing_other", r"^JO-F", "JO-F (FD/FV): not in the prompt's scheme; not driven by default"),
    "JO-mz": ("hearing_other", r"^JO-mz$", "JO-mz: unassigned zone; not driven by default"),
    "aPN1": ("hearing", r"^(SAD051_[ab]|CB1078|CB1542)$", "aPN1 (Vaughan 2014 synonym); Zhou 2015 2nd-order song neuron"),
    "aLN(al)": ("hearing", r"^CB2380$", "aLN(al) (Vaughan 2014 synonym)"),
    "vPN1": ("hearing", r"^AVLP76[123]m$", "vPN1 (Zhou 2015 synonym)"),
    "vpoEN": ("hearing", r"^vpoEN$", "vpoEN, song-responsive excitatory input to P1"),
    "WED118": ("hearing", r"^WED118$", "top input to vPN1 (12%) and vpoEN (17%); connectivity-derived"),
    # Connectivity-derived stand-ins for unnamed AMMC types (JO-B table, Stage 0 run 2026-10-15):
    # >=11% of the type's input comes from JO-B and >=200 JO-B synapses.
    "AMMC-B1 candidates": ("hearing_candidate", r"^(SAD001|AMMC034_[ab]|CB2789|SAD057)$",
                           "NOT the named AMMC-B1: cholinergic types dominated by JO-B input"),
    "AMMC-B2/LN candidates": ("hearing_candidate", r"^(CB0758|AMMC035|AMMC023)$",
                              "NOT the named AMMC-B2/AMMC-LN: GABAergic types dominated by JO-B input"),
    # --- courtship decision (brain)
    "P1 (pC1_*)": ("courtship", r"^pC1_\d", "male-specific pC1 lineage types = 'P1_*' of the Oct-2025 preprint"),
    "P1_6a": ("courtship", r"^pC1_6a$", "preprint P1_6a (vpoEN ~13% of input)"),
    "P1_5": ("courtship", r"^pC1_5[ab]$", "preprint P1_5"),
    "P1_10c": ("courtship", r"^pC1_10c$", "preprint P1_10c"),
    "P1_14a": ("courtship", r"^pC1_14a$", "preprint P1_14a (input via AN08B074)"),
    "pC1x": ("courtship", r"^pC1x_[a-d]$", "dimorphic pC1x types"),
    "AN08B074": ("courtship", r"^AN08B074$", "ascending neuron, VNC song circuit -> P1_14a"),
    # --- song descending + VNC song circuit
    "pIP10": ("song", r"^pIP10$", "pIP10 descending neuron"),
    "pMP2": ("song", r"^pMP2$", "pMP2 descending neuron"),
    "DNp13": ("song", r"^DNp13$", "DNp13"),
    "DNa12 (aSP22)": ("song", r"^aSP22$", "aSP22, synonym McKellar 2019: DNa12"),
    "dPR1": ("song_vnc", r"^(dPR1|IN08B001)$", "dPR1 type + IN08B001 (synonym 'Lillvis 2024: dPr1')"),
    "vPR6": ("song_vnc", r"^vPR6$", "vPR6"),
    "vMS11": ("song_vnc", r"^vMS11$", "vMS11"),
    "TN1a": ("song_vnc", r"^TN1a_[a-i]$", "TN1A (sine song)"),
    "vPR9": ("song_vnc", r"^(vPR9_[abc]|IN00A017)$", "vPR9 (+ IN00A017, synonym 'Lillvis 2024: vPR9')"),
    "dMS2": ("song_vnc", r"^dMS2$", "dMS2 (Lillvis 2024 synonym)"),
    "vMS12": ("song_vnc", r"^vMS12_[a-e]$", "vMS12"),
    "vPR13": ("song_vnc", r"^AN08B0(31|43|59|69)$", "synonym 'Lillvis 2024: vPR13'"),
    "dMS1": ("song_vnc", r"^IN10B013$", "synonym 'von Philipsborn 2014: dMS1'"),
    "wing direct MNs": ("song_motor", r"^(b[123]|hg[1-4]|i[12]|iii[13]|ps[12]|tp[12]|tpn) MN$|^MNwm3[56]$",
                        "direct wing motor neurons (subclass wm)"),
    "wing indirect MNs": ("song_motor", r"^(DLMn|DVMn) ", "indirect flight muscle MNs"),
    # --- dance (descending neurons)
    "moonwalk: MDN": ("dance", r"^MDN$", "moonwalker DN (Bidaye 2014), backward walking"),
    "jump: DNp01 (GF)": ("dance", r"^DNp01$", "Giant Fiber, escape takeoff"),
    "turn: DNa01": ("dance", r"^DNa01$", "steering (L/R difference)"),
    "turn: DNa02": ("dance", r"^DNa02$", "steering (L/R difference)"),
    "groom: DNg11": ("dance", r"^DNg11$", "named in the prompt; grooming role NOT verified in data"),
    "groom: aDN1/aDN2": ("dance", r"^(DNg62|DNge078)$", "synonyms 'Hampel 2015: aDN1/aDN2' (antennal grooming)"),
    "fly: DNg02": ("dance", r"^DNg02_[a-g]$", "flight power"),
    "fly: DNa08": ("dance", r"^DNa08$", "flight"),
    "walk: DNp09": ("dance", r"^DNp09$", "forward walking"),
    "proboscis: MN9": ("dance", r"^MN9$", "proboscis extension MN (only with 'sugar')"),
    # --- sanity path (Shiu et al. 2024: sugar GRNs -> MN9)
    "sugar GRN (putative)": ("sanity", r"^LB3[a-d]$",
                             "no receptor label; chosen by connectivity: 15-36% of output to sweet 2nd-order types"),
    "sweet 2nd-order": ("sanity", SWEET2_RX,
                        "synonyms G2N-1, Rattle, Usnea, Phantom, Bract, Clavicle, Zorro, Fudog, Roundup"),
    # --- virtual female (tonic input for P1)
    "LC10a": ("virtual_female", r"^LC10a$", "visual female tracking (fru_high)"),
    "vAB3": ("virtual_female", r"^AN09B017[efg]$", "synonym 'Yu 2010: vAB3'"),
    "PPN1": ("virtual_female", r"^AN05B102a$", "synonym 'Kallman 2015: PPN1'"),
    "mAL": ("virtual_female", r"^mAL_m", "mAL male-specific (aDT2)"),
}
# Pheromone-receptor neurons are flagged in a column, not a type name.
RECEPTOR_ROLES = {"ppk23 GRNs": r"putative_ppk23", "ppk25 GRNs": r"putative_ppk25"}

NOT_FOUND = {
    "AMMC-B1": "no type/synonym match. Stand-ins: role 'AMMC-B1 candidates' (cholinergic, JO-B dominated) "
               "and the aPN1 types (Zhou 2015 name for the 2nd-order song neuron).",
    "AMMC-B2 / AMMC-LN": "no type/synonym match. Stand-ins: role 'AMMC-B2/LN candidates' (GABAergic, JO-B "
                         "dominated); aLN(al)=CB2380 is not among the JO-B dominated types.",
    "P1_* names": "no 'P1_' type; the preprint's P1_* correspond to v1.0 pC1_* (evidence below).",
    "sugar GRNs": "no sugar/receptor label on gustatory types; stand-in: role 'sugar GRN (putative)' = LB3a-d, "
                  "the GRN types sending the largest share of their output to the sweet 2nd-order types.",
    "vpoDN": "not in MaleCNS (female neuron; Stage 6, FlyWire).",
}

VERSION = 3  # bump to force docs_step() to rebuild cell_types.{md,json}

# Reading of the evidence tables from the Stage 0 run (MaleCNS v1.0, 2026-10-15).
# Numbers are copied from the generated tables; rerunning build() regenerates the tables.
SUMMARY = [
    "P1_* (preprint) = pC1_* (v1.0): vpoEN gives 13.3% of pC1_6a input (preprint: ~13% of P1_6a) and also "
    "inputs pC1_10c (2.2%) and pC1_5a/5b; AN08B074's largest pC1 target is pC1_14a (12.3% of its input); "
    "pC1 inputs to pIP10 are led by pC1_14a, 5b, 7b, 19, 7a (preprint: P1_5b, 7a, 7b, 14a, 19); to pMP2 by "
    "pC1_14a, pC1x_c, pC1_14b (preprint: P1_14a, P1_14b, pC1x_c); to aSP22 by pC1_16a/16b (preprint: P1_16).",
    "Hearing path: JO-B -> vPN1 is weak in this connectome. Best two-hop route is via aPN1 types (SAD051_b, "
    "SAD051_a, CB1078; score <=0.002). vPN1's top input is WED118 (12%), which gets only 0.2% of its input "
    "from JO-B. vPN1 is GABAergic here and targets pC1_2c (3.8%), pC1_4a (2.6%), pC1_2b (2.3%).",
    "Giant Fiber: JO-B -> DNp01 direct, 695 synapses = 1.9% of GF input; JO-A only 3 synapses. GF input is "
    "dominated by visual LC4 (17.3%) and LPLC2 (13.2%), so a loud-sound startle has a weak direct route.",
    "pIP10 -> VNC: direct to dPR1 (1112 syn), TN1a (all 22 neurons at 1 hop), vPR9, vPR6 (4/8 at 1 hop); every "
    "named VNC song type and the wing MNs are reachable within 2-3 hops (edges >=5 synapses). pMP2's top "
    "output is dPR1 (16.3% of pMP2 output).",
    "Sugar path: no receptor label. LB3a-d (77 labellar GRNs) send 15-36% of their output to the sweet "
    "2nd-order types named in `synonyms` (G2N-1=GNG232, Rattle=GNG132, ...); they are the putative sugar GRNs "
    "for the Stage 1 sanity test. MN9's top input is DNge062 (8.5%).",
]

AMBIGUITIES = [
    "DNa01: hemibrainType of `DNa01` is VES006, while `DNae001` has hemibrainType DNa01. We use `type` (= FlyWire/MANC DNa01).",
    "DNp09: `DNp71` has hemibrainType DNp09. We use `type` DNp09 (FlyWire/MANC DNp09).",
    "DNa08: `aSP22` (=DNa12) has hemibrainType DNa08. We use `type` DNa08 for flight, aSP22 for courtship.",
    "dPR1: both `dPR1` and `IN08B001` (synonym 'Lillvis 2024: dPr1') exist; both kept.",
]


def _md(df, floatfmt="{:.3f}"):
    df = df.reset_index() if df.index.name else df
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v).replace("|", "\\|")
                                     for v in r) + " |")
    return "\n".join(out)


def role_table(C):
    # sensory neurons carry their side in rootSide, not somaSide
    N = C.neurons.assign(somaSide=C.neurons["somaSide"].fillna(C.neurons["rootSide"]))
    rows = []
    for role, (group, rx, note) in ROLES.items():
        ii = C.idx(rx)
        sub = N.iloc[ii]
        rows.append({
            "role": role, "group": group, "regex": rx,
            "types": ", ".join(sorted(set(sub["type"]))) or "NOT FOUND",
            "n": len(ii), "L/R/M": "/".join(str((sub["somaSide"] == s).sum()) for s in "LRM"),
            "nt": ",".join(sorted(set(sub["consensus_nt"].dropna()))),
            "fruDsx": ",".join(sorted(set(sub["fruDsx"].dropna()))),
            "dimorphism": ",".join(sorted(set(sub["dimorphism"].dropna()))),
            "note": note, "bodyIds": sub["bodyId"].astype(int).tolist(), "idx": ii.tolist(),
        })
    for role, rx in RECEPTOR_ROLES.items():
        ii = np.flatnonzero(N["receptorType"].fillna("").str.fullmatch(rx).to_numpy())
        sub = N.iloc[ii]
        rows.append({"role": role, "group": "virtual_female", "regex": f"receptorType=={rx}",
                     "types": ", ".join(sorted(set(sub["type"].dropna()))), "n": len(ii),
                     "L/R/M": "/".join(str((sub["somaSide"] == s).sum()) for s in "LRM"),
                     "nt": ",".join(sorted(set(sub["consensus_nt"].dropna()))), "fruDsx": "", "dimorphism": "",
                     "note": "receptorType column (putative)", "bodyIds": sub["bodyId"].astype(int).tolist(),
                     "idx": ii.tolist()})
    return pd.DataFrame(rows)


def evidence(C):
    """Connectivity checks; returns list of (title, markdown)."""
    E = []
    f = C.input_fraction(r"^pC1", r"^vpoEN$").head(6)
    E.append(("vpoEN -> pC1 types (fraction of target input). Preprint: vpoEN gives ~13% of P1_6a input, "
              "also inputs P1_5 and P1_10c.", _md(f)))
    f = C.input_fraction(r"^pC1", r"^AN08B074$").head(4)
    E.append(("AN08B074 -> pC1 types. Preprint: AN08B074 -> P1_14a.", _md(f)))
    for dst, claim in [("pIP10", "P1_5b, P1_7a, P1_7b, P1_14a, P1_19"), ("pMP2", "P1_14a, P1_14b, pC1x_c"),
                       ("aSP22", "P1_16"), ("DNp13", "seven P1 types")]:
        p = C.partners(C.idx(f"^{dst}$"), "in", 10**6)
        p = p[p.index.str.startswith("pC1")].head(10)
        E.append((f"pC1 inputs to {dst}. Preprint: {claim} upstream.", _md(p[["syn", "n_partners", "frac"]])))
    jo = C.type_input_fraction(C.idx(r"^JO-B"))
    p = C.partners(C.idx(r"^JO-B"), "out", 10**6)
    t = pd.DataFrame({"syn_from_JO-B": p["syn"], "frac_of_JO-B_output": p["frac"],
                      "frac_of_target_input": jo.reindex(p.index), "nt": p["nt"]})
    t = t[t["syn_from_JO-B"] >= 100].sort_values("frac_of_target_input", ascending=False).head(15)
    E.append(("Types most dominated by JO-B input (>=100 synapses) - AMMC-B1 (ACh) and AMMC-B2/LN (GABA) candidates.", _md(t)))
    E.append(("Top inputs to vPN1.", _md(C.partners(C.idx(ROLES["vPN1"][1]), "in", 8))))
    E.append(("Top inputs to vpoEN.", _md(C.partners(C.idx(r"^vpoEN$"), "in", 8))))
    E.append(("Two-hop JO-B -> X -> vPN1 (score = frac X input from JO-B x frac vPN1 input from X).",
              _md(C.two_hop(r"^JO-B", ROLES["vPN1"][1], 8))))
    E.append(("vPN1 -> pC1 types (fraction of target input).", _md(C.input_fraction(r"^pC1", ROLES["vPN1"][1]).head(6))))
    rows = [C.direct(s, r"^DNp01$") for s in [r"^JO-A", r"^JO-B", r"^JO-C", r"^JO-D", r"^JO-E", r"^JO-F", r"^AMMC-A1$"]]
    E.append(("Direct JO -> Giant Fiber (DNp01).", _md(pd.DataFrame(rows))))
    E.append(("Top inputs to Giant Fiber (DNp01).", _md(C.partners(C.idx(r"^DNp01$"), "in", 8))))
    vnc = "|".join(ROLES[k][1] for k in ROLES if ROLES[k][0] in ("song_vnc", "song_motor")).replace("(", "(?:")
    for src in ["pIP10", "pMP2"]:
        p = C.partners(C.idx(f"^{src}$"), "out", 10**6)
        hit = p[p.index.str.contains(vnc)]
        E.append((f"{src} -> named VNC song-circuit types (direct).", _md(hit[["syn", "n_partners", "frac", "nt"]]) if len(hit) else "none"))
        E.append((f"{src} top outputs.", _md(C.partners(C.idx(f"^{src}$"), "out", 8))))
    d = C.hops(C.idx(r"^pIP10$"), 3, min_w=5)
    rows = []
    for k in ROLES:
        if ROLES[k][0] in ("song_vnc", "song_motor"):
            ii = C.idx(ROLES[k][1])
            rows.append({"role": k, "n": len(ii), **{f"{h} hop": int((d[ii] == h).sum()) for h in (1, 2, 3)}})
    E.append(("Hops from pIP10 to VNC song types (edges with >=5 synapses).", _md(pd.DataFrame(rows))))
    E.append(("Top inputs to MN9.", _md(C.partners(C.idx(r"^MN9$"), "in", 8))))
    gust = (C.neurons["class"] == "gustatory").to_numpy()
    sweet = C.mask(C.idx(SWEET2_RX))
    to_s = np.bincount(C.pre, weights=np.where(sweet[C.post], C.w, 0), minlength=C.n)
    df = pd.DataFrame({"type": C.type[gust], "out": C._out_tot[gust], "to_sweet2": to_s[gust]})
    g = df.groupby("type").agg(n=("out", "size"), out=("out", "sum"), to_sweet2=("to_sweet2", "sum"))
    g["frac"] = g["to_sweet2"] / g["out"]
    E.append(("Gustatory types ranked by synapses onto sweet 2nd-order types (putative sugar GRNs).",
              _md(g.sort_values("to_sweet2", ascending=False).head(10))))
    return E


def build(C=None):
    C = C or Connectome()
    roles = role_table(C)
    js = {r["role"]: {k: r[k] for k in ("group", "regex", "types", "n", "note", "bodyIds", "idx")}
          for _, r in roles.iterrows()}
    out = {"version": VERSION, "roles": js, "not_found": NOT_FOUND, "ambiguities": AMBIGUITIES,
           "summary": SUMMARY,
           "neuron_table": "data_cache/neurons_v1.feather"}
    (paths.CACHE / "cell_types.json").write_text(json.dumps(out, indent=1))
    md = ["# Cell-type mapping (MaleCNS v1.0)",
          "", "Generated by `flyduet.celltypes.build()`. `idx` refers to rows of `data_cache/neurons_v1.feather`; "
          "full bodyId lists are in `data_cache/cell_types.json`.",
          "", "## Summary (Stage 0 reading of the evidence below)", ""]
    md += [f"- {x}" for x in SUMMARY]
    md += ["", "## Roles", "",
          _md(roles.drop(columns=["bodyIds", "idx"])),
          "", "## Not found by name", ""]
    md += [f"- **{k}**: {v}" for k, v in NOT_FOUND.items()]
    md += ["", "## Ambiguities", ""] + [f"- {a}" for a in AMBIGUITIES]
    md += ["", "## Connectivity evidence", ""]
    for title, tab in evidence(C):
        md += [f"### {title}", "", tab, ""]
    (paths.DOCS / "cell_types.md").write_text("\n".join(md))
    print(f"[ok] wrote {paths.DOCS/'cell_types.md'} and {paths.CACHE/'cell_types.json'}")
    return roles
