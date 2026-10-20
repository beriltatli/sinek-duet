"""Stage 6 female jury: the FlyWire 783 female brain connectome hears a song (usually the male's answer song).

Data: FlyWire Codex export of materialization 783 (Dorkenwald et al. 2024, Nature 634:124; Schlegel et al. 2024,
Nature 634:139), https://storage.googleapis.com/flywire-data/codex/data/fafb/783/. Non-commercial use only
(FlyWire / Codex terms). Raw files go to paths.RAW_DATA/fw783 (ephemeral); the small tables are copied to
data_cache/fw783/raw on Drive and the connection table is reduced to int32 neuron-to-neuron edges in
data_cache/fw783/edges_v1 (rows summed over neuropils; Codex keeps pairs with >= 5 synapses, Shiu et al. 2024 used
the same table).

FlyWire is the brain only (no ventral nerve cord), so the female's answer is read in the brain and at her
descending neurons: vpoDN (DNp37) opens the vaginal plate when she accepts a male (Wang et al. 2021, Nature
589:577). A real female's choice also depends on smell and sight; here only the song's share is modelled. Same LIF
model and presets as the male (sim.py); signs from the per-neuron NT prediction (neurons.csv, else the
synapse-weighted majority NT of the neuron's rows in the connection table).
"""
import datetime as _dt
import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import audio, data, paths, readout, sim

BASE_URL = "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/"
FILES = {
    "classification": "classification.csv.gz",          # flow, super_class, class, sub_class, side, nerve
    "types": "consolidated_cell_types.csv.gz",          # primary_type, additional_type(s)
    "nt": "neurons.csv.gz",                             # nt_type (+ per-NT scores)
    "hemibrain": "fw_and_hemibrain_types.csv.gz",       # hemibrain_type
    "labels": "labels.csv.gz",                          # community labels (free text, several per neuron)
    "connections": "connections.csv.gz",                # pre_root_id, post_root_id, neuropil, syn_count, nt_type
}
LICENSE = "FlyWire 783 (Codex): non-commercial use only"
CITATION = "Dorkenwald et al. 2024, Nature 634:124; Schlegel et al. 2024, Nature 634:139"
FW_RAW = paths.RAW_DATA / "fw783"
FW_CACHE = paths.CACHE / "fw783"
CACHE_RAW = FW_CACHE / "raw"
NEURONS = FW_CACHE / "neurons_v1.feather"
EDGE_DIR = FW_CACHE / "edges_v1"
ROLE_JSON = FW_CACHE / "cell_types.json"
OUT = paths.RESULTS / "stage6"
LABEL_SEP = " || "
NT_NAMES = {"ACH": "acetylcholine", "GABA": "gaba", "GLUT": "glutamate", "DA": "dopamine", "SER": "serotonin",
            "OCT": "octopamine", "HIST": "histamine"}
ROLES_VERSION = 1
VERSION = 1      # female.json format / verdict rule

# role -> (group, column, regex, note). column: "type" = primary_type, "add" = additional_type(s),
# "label" = any community label of the neuron. Every name was looked up in the 783 tables.
ROLES = {
    "JO-A": ("hearing", "type", r"^JO-A$", "JO-A: >100 Hz vibration"),
    "JO-B": ("hearing", "type", r"^JO-B$", "JO-B: <100 Hz, main song channel (one type in FlyWire)"),
    "JO-D": ("hearing", "type", r"^JO-D[AP]?$", "JO-D, JO-DA, JO-DP: 100-200 Hz"),
    "JO-C": ("hearing_silent", "type", r"^JO-C", "JO-C*: wind/gravity, silent in the song path"),
    "JO-E": ("hearing_silent", "type", r"^JO-E", "JO-E*: wind/gravity, silent in the song path"),
    "JO-F": ("hearing_other", "type", r"^JO-F", "JO-F*: not driven (as in the male)"),
    "AMMC-B1": ("hearing", "label", r"^AMMC-B1(, (left|right))?$",
                "community label 'AMMC-B1' (named type; '-like' labels excluded)"),
    "AMMC-B2": ("hearing", "label", r"^AMMC-B2(, (left|right))?$", "community label 'AMMC-B2'"),
    "aPN1": ("hearing", "add", r"aPN1", "additional type 'B1, aPN1' (CB1078, CB1542)"),
    "aLN(al)": ("hearing", "add", r"aLN/al", "additional type 'aLN/al' (CB2380)"),
    "pC2l": ("hearing", "add", r"pC2l", "pC2l song detectors (Deutsch et al. 2019), additional types pC2la-d"),
    "vpoEN": ("hearing", "type", r"^vpoEN$", "vpoEN: song-responsive excitatory input to vpoDN (Wang et al. 2021)"),
    "WED118 match": ("hearing", "type", r"^(CB1484|CB1869|CB1908)$",
                     "FlyWire types of MaleCNS WED118 (its flywireType column)"),
    "pC1 (a-e)": ("receptivity", "type", r"^pC1[a-e]$", "pC1a-e: female mating drive"),
    "vpoDN": ("receptivity", "type", r"^DNp37$", "DNp37, additional types 'vpoDN, pMN2': vaginal plate opening"),
    "vpoIN": ("receptivity", "add", r"vpoIN", "vpoIN: inhibitory input to vpoDN (Wang et al. 2021)"),
    "DNp13 (pMN1)": ("receptivity_other", "type", r"^DNp13$",
                     "additional type 'pMN1/DNp13': ovipositor extrusion; reported, not used in the verdict"),
    "oviDN": ("receptivity_other", "type", r"^oviDN", "egg-laying descending neurons; reported only"),
    "jump: DNp01 (GF)": ("dance", "type", r"^DNp01$", "Giant Fiber"),
    "sugar GRN (labelled)": ("sanity", "label",
                             r"(?i)^(sensory; )?(putative|possible) sugar gustatory receptor neuron",
                             "community label 'Putative/Possible Sugar GRN' (Engert 2022; Shiu, Sterne 2022)"),
    "proboscis: MN9": ("sanity", "type", r"^CB0701$", "label 'Motor neuron 9; MN9'"),
}
JO_INPUT = ("JO-A", "JO-B", "JO-D")
LISTEN = ["AMMC-B1", "aPN1", "pC2l", "vpoEN"]
RECEPT = ["vpoEN", "pC1 (a-e)", "vpoDN"]
RECORD = [k for k in ROLES if ROLES[k][0] in ("hearing", "receptivity", "receptivity_other", "dance")
          and k not in JO_INPUT]

NOT_FOUND = {
    "vPN1": "no FlyWire type, additional type or label; MaleCNS vPN1 (AVLP761-763m) has no flywireType.",
    "P1 (male pC1_*)": "P1 is male-specific; the female members of the pC1 lineage are pC1a-e.",
    "pIP10, pMP2, VNC song circuit, wing MNs": "male song production; FlyWire 783 has no ventral nerve cord.",
    "AN08B074": "MaleCNS ascending neuron without a flywireType; no FlyWire match.",
}
# male role (celltypes.ROLES) -> female role, for the side-by-side table. P1 vs pC1a-e: same lineage, dimorphic.
MALE_MATCH = {
    "JO-B": "JO-B", "AMMC-B1 candidates": "AMMC-B1", "AMMC-B2/LN candidates": "AMMC-B2", "aPN1": "aPN1",
    "aLN(al)": "aLN(al)", "WED118": "WED118 match", "vpoEN": "vpoEN", "P1 (pC1_*)": "pC1 (a-e)",
    "DNp13": "DNp13 (pMN1)", "jump: DNp01 (GF)": "jump: DNp01 (GF)",
}

LABELS = {
    "scores.listen": "model output: mean z of " + ", ".join(LISTEN) + " (female brain, vs silence)",
    "scores.receptivity": "model output: mean z of " + ", ".join(RECEPT) + " (vs silence)",
    "scores.vpoDN": "model output: z of vpoDN (DNp37)",
    "scores.vpoIN": "model output: z of vpoIN (inhibitory input to vpoDN)",
    "heart": "design: receptivity score / heart_full_z, 0..1, for the heart meter",
    "verdict": "design rule on model output: accept when the receptivity statistic reaches accept_share of the "
               "conspecific reference song's and z_floor",
    "input_level": "design: the sound is scaled so its sounding 50 ms windows have level_rms RMS",
    "scope": "only the song's share of the female's choice; a real female also uses smell and sight",
}


# ---------------------------------------------------------------- download --
def raw_path(key):
    p = FW_RAW / FILES[key]
    return p if p.exists() or not (CACHE_RAW / FILES[key]).exists() else CACHE_RAW / FILES[key]


def ensure_raw(key):
    """Download (resumable) + verify one file; small tables are kept on Drive."""
    name = FILES[key]
    keep = key != "connections"
    man = data.load_manifest()
    mk = f"fw783/{name}"
    if keep and (CACHE_RAW / name).exists() and man.get(mk, {}).get("bytes") == (CACHE_RAW / name).stat().st_size:
        print(f"[skip] {name}: already on Drive")
        return CACHE_RAW / name
    info = data.remote_info(name, base=BASE_URL)
    local = FW_RAW / name
    local.parent.mkdir(parents=True, exist_ok=True)
    if not (local.exists() and local.stat().st_size == info["bytes"]):
        print(f"[download] {name} ({info['bytes'] / 1e6:.1f} MB) -> {local}")
        subprocess.run(["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-sS", "-o", str(local), BASE_URL + name],
                       check=True)
    size = local.stat().st_size
    if size != info["bytes"]:
        raise IOError(f"{name}: size {size} != remote {info['bytes']}; rerun to resume")
    sha, md5 = data._hashes(local)
    if info["md5"] and md5 != info["md5"]:
        raise IOError(f"{name}: md5 mismatch (local {md5}, GCS {info['md5']}); delete and rerun")
    man = data.load_manifest()
    man[mk] = {"bytes": size, "sha256": sha, "md5": md5, "md5_matches_gcs": bool(info["md5"]), "url": BASE_URL + name,
               "license": LICENSE, "verified_at": _dt.datetime.now().isoformat(timespec="seconds")}
    data._save_manifest(man)
    print(f"[ok] {name}: {size:,} bytes, md5 matches GCS: {bool(info['md5'])}")
    if keep:
        CACHE_RAW.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, CACHE_RAW / name)
        return CACHE_RAW / name
    return local


def describe(key, n_head=3):
    """Columns, inferred dtypes, first rows and row count of one table."""
    df = pd.read_csv(raw_path(key))
    print(f"===== {FILES[key]}: {len(df):,} rows")
    print(df.dtypes.to_string())
    print(df.head(n_head).T.to_string())
    return {"file": FILES[key], "rows": int(len(df)), "columns": {c: str(t) for c, t in df.dtypes.items()},
            "nulls": {c: int(v) for c, v in df.isna().sum().items()}}


# ------------------------------------------------------------ neuron table --
def _read_connections():
    return pd.read_csv(raw_path("connections"), dtype={"neuropil": "category", "nt_type": "category"})


def build(force=False):
    """neurons_v1.feather (one row per neuron, idx 0..N-1 sorted by root_id) and edges_v1 (int32 pairs)."""
    stats_p = EDGE_DIR / "stats.json"
    if stats_p.exists() and NEURONS.exists() and not force:
        print(f"[skip] {NEURONS.name} and {EDGE_DIR.name} exist")
        return json.loads(stats_p.read_text())
    cl = pd.read_csv(raw_path("classification"))
    ty = pd.read_csv(raw_path("types")).rename(columns={"primary_type": "type",
                                                         "additional_type(s)": "additional_types"})
    nt = pd.read_csv(raw_path("nt"), usecols=["root_id", "nt_type", "nt_type_score"])
    hb = pd.read_csv(raw_path("hemibrain"), usecols=["root_id", "hemibrain_type"])
    lab = pd.read_csv(raw_path("labels"), usecols=["root_id", "label"])
    labs = lab.groupby("root_id")["label"].agg(lambda s: LABEL_SEP.join(sorted(set(s.astype(str).str.strip()))))
    neu = (cl.merge(ty, on="root_id", how="left").merge(nt, on="root_id", how="left")
           .merge(hb, on="root_id", how="left").sort_values("root_id").reset_index(drop=True))
    assert neu["root_id"].is_unique
    neu["labels"] = neu["root_id"].map(labs)
    neu = neu.rename(columns={"super_class": "superclass"})
    side = neu["side"].map({"left": "L", "right": "R"})
    neu["rootSide"], neu["somaSide"] = side, side

    e = _read_connections()
    body = neu["root_id"].to_numpy(np.int64)
    n = len(body)
    pre_id, post_id = e["pre_root_id"].to_numpy(np.int64), e["post_root_id"].to_numpy(np.int64)
    pre = np.minimum(np.searchsorted(body, pre_id), n - 1)
    post = np.minimum(np.searchsorted(body, post_id), n - 1)
    ok = (body[pre] == pre_id) & (body[post] == post_id)
    w = e["syn_count"].to_numpy(np.int64)
    # NT fill: synapse-weighted majority NT of the neuron's outgoing rows, where neurons.csv has none
    cnt = (e.assign(pre_idx=pre).loc[ok].groupby(["pre_idx", "nt_type"], observed=True)["syn_count"].sum()
           .reset_index().sort_values("syn_count").drop_duplicates("pre_idx", keep="last"))
    conn_nt = pd.Series(cnt["nt_type"].astype(str).to_numpy(), index=cnt["pre_idx"].to_numpy())
    raw_nt = neu["nt_type"].copy()
    fill = raw_nt.isna() & neu.index.isin(conn_nt.index)
    raw_nt[fill] = conn_nt.reindex(neu.index[fill]).to_numpy()
    neu["nt_source"] = np.where(neu["nt_type"].notna(), "neurons.csv", np.where(fill, "connections.csv", None))
    neu["consensus_nt"] = raw_nt.map(NT_NAMES)
    neu.insert(0, "idx", np.arange(len(neu), dtype=np.int32))
    for c in neu.columns:
        if isinstance(neu[c].dtype, pd.CategoricalDtype):
            neu[c] = neu[c].astype(str)

    key = pre[ok].astype(np.int64) * n + post[ok]
    uk, inv = np.unique(key, return_inverse=True)
    ww = np.bincount(inv, weights=w[ok]).astype(np.int64)
    P, Q = (uk // n).astype(np.int32), (uk % n).astype(np.int32)
    has_out = np.zeros(n, bool)
    has_out[P] = True
    st = {"rows_total": int(len(e)), "rows_kept": int(ok.sum()), "synapses_total": int(w.sum()),
          "synapses_kept": int(ww.sum()), "pairs": int(len(ww)), "min_pair_synapses": int(ww.min()),
          "max_pair_synapses": int(ww.max()), "self_loops": int((P == Q).sum()), "n_neurons": int(n),
          "neurons_with_edges": int(len(np.union1d(P, Q))),
          "nt_source": {str(k): int(v) for k, v in neu["nt_source"].fillna("none").value_counts().items()},
          "nt_counts": {str(k): int(v) for k, v in neu["consensus_nt"].fillna("unknown").value_counts().items()},
          "unknown_nt_with_output": int((neu["consensus_nt"].isna().to_numpy() & has_out).sum()),
          "superclass": {str(k): int(v) for k, v in neu["superclass"].value_counts().items()},
          "source": FILES["connections"], "aggregation": "rows summed per (pre, post) over neuropils"}
    assert st["max_pair_synapses"] < 2 ** 31
    NEURONS.parent.mkdir(parents=True, exist_ok=True)
    neu.to_feather(NEURONS)
    EDGE_DIR.mkdir(parents=True, exist_ok=True)
    for name, a in (("pre", P), ("post", Q), ("weight", ww.astype(np.int32))):
        np.save(EDGE_DIR / f"{name}.npy", a)
    stats_p.write_text(json.dumps(st, indent=2))  # written last = cache complete
    print(json.dumps(st, indent=2))
    return st


def load_neurons():
    return pd.read_feather(NEURONS)


def load_edges():
    return tuple(np.load(EDGE_DIR / f"{n}.npy") for n in ("pre", "post", "weight"))


def edge_stats():
    return json.loads((EDGE_DIR / "stats.json").read_text())


# ------------------------------------------------------------------- roles --
def role_index(neu, column, rx):
    r = re.compile(rx)
    if column == "label":
        vals = neu["labels"].fillna("").to_numpy()
        return np.flatnonzero([bool(v) and any(r.search(x) for x in v.split(LABEL_SEP)) for v in vals])
    col = {"type": "type", "add": "additional_types"}[column]
    return np.flatnonzero([bool(r.search(v)) for v in neu[col].fillna("").astype(str)])


def roles():
    ct = json.loads(ROLE_JSON.read_text())
    return {k: np.array(v["idx"], np.int64) for k, v in ct["roles"].items()}


def _frac(C, src, dst):
    sel = C.mask(src)[C.pre] & C.mask(dst)[C.post]
    syn = int(C.w[sel].sum())
    tot = int(C._in_tot[dst].sum())
    return {"syn": syn, "frac_of_dst_input": round(syn / max(tot, 1), 4)}


def _partners(C, idx, direction, top=8):
    p = C.partners(idx, direction, top=top)
    return [{"type": t, "syn": int(r["syn"]), "frac": round(float(r["frac"]), 4), "nt": r["nt"]} for t, r in p.iterrows()]


def crossmap(R_f, neu_f):
    """MaleCNS flywireType of each male role -> number of FlyWire neurons of those types."""
    male = data.load_neurons()
    ct = json.loads((paths.CACHE / "cell_types.json").read_text())
    fw_counts = neu_f["type"].value_counts()
    rows = []
    for role, v in ct["roles"].items():
        sub = male.iloc[v["idx"]]
        names = sorted({t.strip() for s in sub["flywireType"].dropna().astype(str) for t in s.split(",")})
        rows.append({"male_role": role, "n_male": len(sub), "flywireTypes": names,
                     "n_male_with_flywireType": int(sub["flywireType"].notna().sum()),
                     "n_female": int(sum(fw_counts.get(t, 0) for t in names)),
                     "female_role": MALE_MATCH.get(role)})
    return rows


def build_roles(force=False):
    """data_cache/fw783/cell_types.json + docs/cell_types_female.md, with connectivity evidence."""
    if ROLE_JSON.exists() and not force and json.loads(ROLE_JSON.read_text()).get("version") == ROLES_VERSION:
        print(f"[skip] {ROLE_JSON.name} exists")
        return json.loads(ROLE_JSON.read_text())
    from .graph import Connectome
    neu = load_neurons()
    C = Connectome(neurons=neu, edges=load_edges())
    out_deg = np.bincount(C.pre, minlength=C.n)
    R, rows = {}, {}
    for role, (group, col, rx, note) in ROLES.items():
        ii = role_index(neu, col, rx)
        R[role] = ii
        sub = neu.iloc[ii]
        rows[role] = {"group": group, "column": col, "regex": rx, "note": note, "idx": ii.tolist(), "n": int(len(ii)),
                      "types": sorted(set(sub["type"].fillna("untyped").astype(str))),
                      "n_L": int((sub["rootSide"] == "L").sum()), "n_R": int((sub["rootSide"] == "R").sum()),
                      "nt": {str(k): int(v) for k, v in sub["consensus_nt"].fillna("unknown").value_counts().items()},
                      "n_with_output": int((out_deg[ii] > 0).sum())}
    ev = {
        "JO-B -> AMMC-B1": _frac(C, R["JO-B"], R["AMMC-B1"]),
        "JO-B -> aPN1": _frac(C, R["JO-B"], R["aPN1"]),
        "AMMC-B1 -> vpoEN": _frac(C, R["AMMC-B1"], R["vpoEN"]),
        "aPN1 -> vpoEN": _frac(C, R["aPN1"], R["vpoEN"]),
        "vpoEN -> vpoDN": _frac(C, R["vpoEN"], R["vpoDN"]),
        "pC1 (a-e) -> vpoDN": _frac(C, R["pC1 (a-e)"], R["vpoDN"]),
        "vpoIN -> vpoDN": _frac(C, R["vpoIN"], R["vpoDN"]),
        "pC2l -> pC1 (a-e)": _frac(C, R["pC2l"], R["pC1 (a-e)"]),
        "sugar GRN (labelled) -> MN9": _frac(C, R["sugar GRN (labelled)"], R["proboscis: MN9"]),
        "top outputs of AMMC-B1": _partners(C, R["AMMC-B1"], "out"),
        "top inputs of vpoEN": _partners(C, R["vpoEN"], "in"),
        "top inputs of vpoDN": _partners(C, R["vpoDN"], "in", top=12),
        "top inputs of pC1 (a-e)": _partners(C, R["pC1 (a-e)"], "in"),
        "top outputs of vpoDN": _partners(C, R["vpoDN"], "out"),
    }
    d_jo = C.hops(R["JO-B"], max_hops=6)
    d_su = C.hops(R["sugar GRN (labelled)"], max_hops=6)
    hop = lambda d, k: sorted(int(x) for x in set(d[R[k]].tolist()))  # noqa: E731
    ev["hops from JO-B"] = {k: hop(d_jo, k) for k in ("AMMC-B1", "aPN1", "vpoEN", "pC2l", "pC1 (a-e)", "vpoDN",
                                                        "vpoIN", "jump: DNp01 (GF)")}
    ev["hops from sugar GRNs to MN9"] = hop(d_su, "proboscis: MN9")
    res = {"version": ROLES_VERSION, "roles": rows, "not_found": NOT_FOUND, "evidence": ev,
           "male_match": MALE_MATCH, "crossmap": crossmap(R, neu)}
    ROLE_JSON.write_text(json.dumps(res, indent=1, default=str))
    write_md(res)
    print(f"[ok] {ROLE_JSON.name}: {len(rows)} roles")
    return res


def write_md(res):
    L = ["# Female cell-type mapping (FlyWire 783)", "",
         f"Source: {CITATION}. {LICENSE}. Generated by flyduet.female.build_roles().", "",
         "Columns: `type` = consolidated primary_type, `add` = additional_type(s), `label` = community labels.", "",
         "| role | group | rule | n | L/R | types | NT | with output | note |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["roles"].items():
        L.append(f"| {k} | {v['group']} | {v['column']} `{v['regex']}` | {v['n']} | {v['n_L']}/{v['n_R']} | "
                 f"{', '.join(v['types'][:8])}{' ...' if len(v['types']) > 8 else ''} | "
                 f"{', '.join(f'{a}:{b}' for a, b in v['nt'].items())} | {v['n_with_output']} | {v['note']} |")
    L += ["", "## Not found", ""] + [f"- **{k}**: {v}" for k, v in res["not_found"].items()]
    L += ["", "## Connectivity evidence", ""]
    for k, v in res["evidence"].items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            L.append(f"- **{k}**: " + "; ".join(f"{p['type']} {p['syn']} syn ({p['frac']:.1%}, {p['nt']})" for p in v))
        else:
            L.append(f"- **{k}**: {v}")
    L += ["", "## Male roles -> FlyWire (MaleCNS `flywireType` column)", "",
          "| male role | male n | with flywireType | flywireTypes | FlyWire neurons | female role used |",
          "|---|---|---|---|---|---|"]
    for r in res["crossmap"]:
        t = r["flywireTypes"]
        L.append(f"| {r['male_role']} | {r['n_male']} | {r['n_male_with_flywireType']} | "
                 f"{', '.join(t[:6])}{' ...' if len(t) > 6 else ''} | {r['n_female']} | {r['female_role'] or ''} |")
    (paths.DOCS / "cell_types_female.md").write_text("\n".join(L) + "\n")


# --------------------------------------------------------------- simulate --
_NET = {}


def network(preset="stable", dt=0.5, shuffle_seed=None, jo_gain=1.0):
    """The female network. jo_gain != 1 scales the JO afferents' outgoing synapses (sim type_gains flag): a test
    of how much hearing input the female song path needs, off by default."""
    k = (preset, dt, shuffle_seed, jo_gain)
    if k not in _NET:
        over = {"type_gains": ((r"^JO-", float(jo_gain)),)} if jo_gain != 1.0 else {}
        net = sim.Network(sim.preset(preset, dt=dt, **over), neurons=load_neurons(), edges=load_edges(),
                          shuffle_seed=shuffle_seed)
        print(f"  built female {preset} dt={dt}{' shuffled' if shuffle_seed is not None else ''}"
              f"{f' JO gain {jo_gain:g}' if jo_gain != 1.0 else ''}: {net.n:,} neurons, "
              f"{net.n_edges:,} edges in {net.build_s:.1f}s on {net.device}")
        _NET.clear()
        _NET[k] = net
    return _NET[k]


@dataclass
class FemaleConfig:
    window_ms: float = 50.0
    rec_bin_ms: float = 5.0
    warmup_ms: float = 500.0
    baseline_ms: float = 5000.0
    smooth_ms: float = 250.0
    level_rms: float = 0.1       # sounding 50 ms windows are scaled to this RMS (the male's songs use 0.1 too)
    sound_frac: float = 0.05     # a window "sounds" when its RMS is >= this fraction of the loudest window
    silent_rms: float = 1e-4     # loudest window below this = silence
    top_frac: float = 0.25       # receptivity statistic: mean of the top 25% windows of the receptivity score
    accept_share: float = 0.5    # accept at >= half the statistic of the conspecific reference song ...
    z_floor: float = 1.0         # ... and >= this many z above silence
    heart_full_z: float = 3.0    # receptivity score that fills the heart meter (display)
    jo_gain: float = 1.0         # gain on the JO afferents' synapses (1 = connectome as is; see network())


def level(x, fs, cfg):
    """Scale so the sounding 50 ms windows have level_rms RMS (sparse answer songs are not inflated by the pauses,
    and silence stays silence)."""
    x = np.asarray(x, np.float64)
    w = int(fs * cfg.window_ms / 1000)
    n = len(x) // w * w
    r = np.sqrt((x[:n].reshape(-1, w) ** 2).mean(1)) if n else np.zeros(0)
    if not len(r) or r.max() < cfg.silent_rms:
        return np.zeros_like(x, np.float32), {"sounding_frac": 0.0, "gain": 0.0, "rule": "silence"}
    on = r >= cfg.sound_frac * r.max()
    g = cfg.level_rms / float(np.sqrt((r[on] ** 2).mean()))
    return (x * g).astype(np.float32), {"sounding_frac": round(float(on.mean()), 4), "gain": round(g, 4),
                                       "rule": f"sounding windows (>= {cfg.sound_frac:g} x loudest) at "
                                               f"{cfg.level_rms:g} RMS"}


def baseline(net, R, preset, dt, trials, cfg):
    from .song import BASE_DIR, _cfg_key, _jsonable
    p = BASE_DIR / (f"female_baseline_{preset}_dt{dt:g}_tr{trials}_jo{cfg.jo_gain:g}"
                    f"{'_shuf' + str(net.shuffle_seed) if net.shuffle_seed is not None else ''}_"
                    f"{_cfg_key(asdict(cfg), RECORD, ROLES_VERSION)}.json")
    if p.exists():
        b = json.loads(p.read_text())
    else:
        s = readout.simulate(net, R, cfg, trials=trials, dur_ms=cfg.baseline_ms, names=RECORD)
        b = _jsonable(readout.baseline_stats(s, cfg))
        b.update(preset=preset, dt=dt, trials=trials, dur_ms=cfg.baseline_ms, wall_s=s["wall_s"],
                 mean_hz=dict(zip(s["roles"], np.round(s["rate_win"].mean(0), 3).tolist())))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(b, indent=1))
        print(f"[ok] {p.name} ({s['wall_s']:.1f} s)")
    for k in ("mean", "sd", "raw_mean", "sd_floor"):
        b[k] = np.asarray(b[k])
    return b


def top_mean(x, frac):
    x = np.sort(np.asarray(x, np.float64))[::-1]
    return float(x[: max(1, int(round(frac * len(x))))].mean()) if len(x) else 0.0


def decide(stat, ref, lev, cfg):
    """accept / reject (design rule on model output), with the Turkish bubble and its reason."""
    rule = (f"receptivity statistic (mean of the top {cfg.top_frac:.0%} windows) >= {cfg.accept_share:.0%} of the "
            f"reference fly song's and >= {cfg.z_floor:g} z")
    if lev["sounding_frac"] == 0:
        return {"decision": "reject", "heard_song": False, "stat": round(stat, 3), "reference": ref, "share": None,
                "rule": rule, "text": "Şarkı nerede?", "because": "erkek şarkı söylemedi: dişi sessizlik duydu"}
    calibrated = ref is not None and ref >= cfg.z_floor
    share = stat / ref if calibrated else None
    ok = stat >= cfg.z_floor and (share is None or share >= cfg.accept_share)
    why = (f"alıcılık skoru (vpoEN, pC1a-e, vpoDN) {stat:.1f} z" +
           (f", referans sinek şarkısının %{100 * share:.0f}'i" if share is not None else
            ", referans kalibre edilemedi (referans şarkı da eşiğin altında)"))
    return {"decision": "accept" if ok else "reject", "heard_song": True, "stat": round(stat, 3),
            "reference": None if ref is None else round(ref, 3), "share": None if share is None else round(share, 3),
            "calibrated": calibrated, "rule": rule,
            "text": "Aşka doyamıyorum!" if ok else "Hıh. Bu şarkı bana göre değil.", "because": why}


def reference(preset="stable", dt=0.5, trials=10, cfg=None):
    """Receptivity statistic for the conspecific reference song (self-made fly courtship song, Stage 4)."""
    from . import stage4
    r = score_female(stage4.make_sounds()["fly_courtship"], dur_s=stage4.DUR_S, preset=preset, dt=dt,
                     trials=trials, cfg=cfg, use_reference=False)
    return r["verdict_stat"]


def score_female(path, dur_s=20.0, start_s=None, preset="stable", dt=0.5, trials=10, force=False, cfg=None, enc=None,
                 out_dir=None, use_reference=True, shuffle_seed=None):
    """The female brain hears a sound file -> female.json (scores, heart meter, verdict), cached on Drive."""
    from .song import SIM_DIR, _cfg_key, _jsonable, _load_sim, _save_sim, file_sha256, pick_segment, slug
    path = Path(path)
    cfg = cfg or FemaleConfig()
    enc = enc or audio.EncoderConfig(normalize_rms=None)
    sha = file_sha256(path)
    params = {"sha256": sha, "dur_s": dur_s, "start_s": start_s, "preset": preset, "dt": dt, "trials": trials,
              "shuffle_seed": shuffle_seed, "version": VERSION, "roles": ROLES_VERSION, "cfg": asdict(cfg),
              "encoder": asdict(enc)}
    key = _cfg_key(params)
    out = Path(out_dir) if out_dir else paths.RESULTS / f"{slug(path.stem)}-{key}-female"
    p = out / "female.json"
    if p.exists() and not force:
        res = json.loads(p.read_text())
        if res.get("verdict") is not None or not use_reference:
            print(f"[skip] {out.name}/female.json exists")
            return res
    x = audio.load_audio(path, fs=enc.fs)[:, 0]
    st, seg, rule = pick_segment(x, enc.fs, dur_s, start_s)
    seg, lev = level(seg, enc.fs, cfg)
    neu, R = load_neurons(), roles()
    net = network(preset, dt, shuffle_seed, cfg.jo_gain)
    base = baseline(net, R, preset, dt, trials, cfg)
    sim_p = SIM_DIR / f"female-{slug(path.stem)}-{key}.npz"
    if lev["sounding_frac"] == 0:  # no sound: the run would be the silence baseline itself, so it is not simulated
        n_win = int(len(seg) / enc.fs * 1000 / cfg.window_ms)
        s = {"roles": list(base["roles"]), "n_neurons": [int(len(net.local(R[k]))) for k in base["roles"]],
             "rate_win": np.tile(np.asarray(base["mean"], np.float32), (n_win, 1)),
             "pop_win": np.full(n_win, base["pop_mean"], np.float32), "wall_s": 0.0}
        print("[skip] silent input: not simulated (= the silence baseline)")
    elif sim_p.exists() and not force:
        s = _load_sim(sim_p)
        print(f"[skip] female simulation cached ({sim_p.name})")
    else:
        idx, rates, _ = audio.encode(seg[:, None], neu, R, enc)
        s = readout.simulate(net, R, cfg, idx, rates, 0.0, trials, names=RECORD)
        _save_sim(sim_p, s)
    z = readout.zscores(s, base, cfg)
    sc = {"listen": readout.group_score(z, LISTEN), "receptivity": readout.group_score(z, RECEPT),
          "vpoDN": readout.group_score(z, ["vpoDN"]), "vpoIN": readout.group_score(z, ["vpoIN"])}
    sc["energy"] = (readout.smooth(s["pop_win"], cfg) - base["pop_mean"]) / base["pop_sd"]
    stat = top_mean(sc["receptivity"], cfg.top_frac)
    ref = reference(preset, dt, trials, cfg) if use_reference and shuffle_seed is None else None
    n_win = len(sc["listen"])
    r2 = lambda a: np.round(np.asarray(a, np.float64), 2).tolist()  # noqa: E731
    res = {
        "version": VERSION, "id": out.name,
        "song": {"file": path.name, "sha256": sha, "segment_start_s": round(st, 3), "segment_s": round(len(seg) / enc.fs, 3),
                 "segment_rule": rule},
        "model": {"connectome": "FlyWire 783 female brain (" + CITATION + "); brain only, no VNC", "license": LICENSE,
                  "jury": "female", "preset": preset, "dt_ms": dt, "trials": trials, "seed": net.cfg.seed,
                  "shuffle_seed": shuffle_seed, "sim_wall_s": round(s["wall_s"], 1),
                  "baseline": f"silence, {cfg.baseline_ms / 1000:g} s, {trials} trials", "input_level": lev,
                  "simulated": lev["sounding_frac"] > 0,
                  "config": asdict(cfg), "encoder_config": asdict(enc),
                  "scope": "Gerçek dişinin kabulü koku ve görüntüye de bağlıdır; burada yalnızca şarkının payı ölçülüyor."},
        "labels": LABELS, "window_ms": cfg.window_ms, "t_s": r2(np.arange(n_win) * cfg.window_ms / 1000),
        "scores": {k: r2(v) for k, v in sc.items()},
        "roles_hz": {k: r2(s["rate_win"][:, i]) for i, k in enumerate(s["roles"])},
        "roles_z": {k: r2(v) for k, v in z.items()},
        "roles_n_neurons": dict(zip(s["roles"], s["n_neurons"])),
        "heart": r2(np.clip(readout.smooth(sc["receptivity"], cfg) / cfg.heart_full_z, 0, 1)),
        "verdict_stat": round(stat, 3),
        "verdict": decide(stat, ref, lev, cfg) if use_reference and shuffle_seed is None else None,
    }
    out.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_jsonable(res)))
    print(f"[ok] {out.name}/female.json ({s['wall_s']:.1f} s simulated wall time)")
    return res


def judge_answer(tl_dir, tl, preset="stable", dt=0.5, trials=10, force=False):
    """The female hears the male's answer song (literature-pitch fly song) of one timeline. Returns the compact
    female section stored in timeline["female"]."""
    a = Path(tl_dir) / tl["answer"]["files"]["fly"]
    r = score_female(a, dur_s=tl["song"]["segment_s"] + 1.0, preset=preset, dt=dt, trials=trials, force=force,
                     out_dir=Path(tl_dir) / "female")
    keep = ("model", "labels", "scores", "roles_z", "roles_n_neurons", "heart", "verdict", "verdict_stat")
    return {"file": "female/female.json", "heard": "answer_fly.wav (the male's answer song)",
            **{k: r[k] for k in keep}}
