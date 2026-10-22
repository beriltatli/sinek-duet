"""MaleCNS v1.0 flat-connectome download, manifest and compact cache.

Raw files land in paths.RAW_DATA (ephemeral on Colab). The two small
annotation tables are also copied to data_cache/raw/ on Drive; the 1.1 GB
weights table is reduced to neuron-to-neuron edges stored as int32 .npy
arrays in data_cache/, so later sessions never need the raw download.
"""
import base64
import datetime as _dt
import hashlib
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

from . import paths

BASE_URL = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
FILES = {
    "annotations": "body-annotations-male-cns-v1.0-minconf-0.5.feather",
    "neurotransmitters": "body-neurotransmitters-male-cns-v1.0.feather",
    "weights": "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
}
MANIFEST = paths.CACHE / "MANIFEST.json"
CACHE_RAW = paths.CACHE / "raw"
EDGE_DIR = paths.CACHE / "edges_v1"
NEURONS = paths.CACHE / "neurons_v1.feather"

# A body counts as a neuron if it has a superclass annotation. This is the
# documented filter; bodies without one are fragments, glia, orphans etc.
NEURON_FILTER = "superclass notna"


# ---------------------------------------------------------------- download --
def remote_info(name, base=BASE_URL):
    """Size and GCS md5 (from x-goog-hash) via a HEAD request (curl, like the download)."""
    out = subprocess.run(["curl", "-sSI", "--fail", "--retry", "3", base + name],
                         capture_output=True, text=True, check=True).stdout
    size, md5 = None, None
    for line in out.splitlines():
        k, _, v = line.partition(":")
        k, v = k.strip().lower(), v.strip()
        if k == "content-length":
            size = int(v)
        elif k == "x-goog-hash" and v.startswith("md5="):
            md5 = base64.b64decode(v[4:]).hex()
    return {"bytes": size, "md5": md5}


def _hashes(path, chunk=1 << 22):
    s, m = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            s.update(b)
            m.update(b)
    return s.hexdigest(), m.hexdigest()


def load_manifest():
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def _save_manifest(man):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(man, indent=2, sort_keys=True))


def raw_path(key):
    """Local raw file; small tables fall back to the Drive copy."""
    p = paths.RAW_DATA / FILES[key]
    if not p.exists() and (CACHE_RAW / FILES[key]).exists():
        return CACHE_RAW / FILES[key]
    return p


def ensure_raw(key, keep_on_drive=None):
    """Download (resumable) + verify one file; record size/sha256 in MANIFEST.json."""
    name = FILES[key]
    keep_on_drive = key != "weights" if keep_on_drive is None else keep_on_drive
    drive_copy = CACHE_RAW / name
    local = paths.RAW_DATA / name
    man = load_manifest()
    if keep_on_drive and drive_copy.exists() and man.get(name, {}).get("bytes") == drive_copy.stat().st_size:
        print(f"[skip] {name}: already on Drive ({drive_copy.stat().st_size/1e6:.1f} MB)")
        return drive_copy
    info = remote_info(name)
    local.parent.mkdir(parents=True, exist_ok=True)
    if not (local.exists() and local.stat().st_size == info["bytes"]):
        print(f"[download] {name} ({info['bytes']/1e6:.1f} MB) -> {local}")
        subprocess.run(["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-sS",
                        "-o", str(local), BASE_URL + name], check=True)
    size = local.stat().st_size
    if size != info["bytes"]:
        raise IOError(f"{name}: size {size} != remote {info['bytes']}; rerun to resume")
    sha, md5 = _hashes(local)
    if info["md5"] and md5 != info["md5"]:
        raise IOError(f"{name}: md5 mismatch (local {md5}, GCS {info['md5']}); delete and rerun")
    man[name] = {"bytes": size, "sha256": sha, "md5": md5, "md5_matches_gcs": bool(info["md5"]),
                 "url": BASE_URL + name,
                 "verified_at": _dt.datetime.now().isoformat(timespec="seconds")}
    _save_manifest(man)
    print(f"[ok] {name}: {size:,} bytes, sha256 {sha[:16]}..., md5 matches GCS: {bool(info['md5'])}")
    if keep_on_drive:
        CACHE_RAW.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, drive_copy)
        return drive_copy
    return local


# ------------------------------------------------------------------ schema --
def describe_feather(path, n_head=3, count_rows=True):
    """Print schema, first rows and row count without loading the whole file."""
    with pa.memory_map(str(path)) as src:
        r = ipc.open_file(src)
        print(f"===== {path.name}")
        print(r.schema.remove_metadata())
        nb = r.num_record_batches
        first = r.get_batch(0)
        print(f"record batches: {nb}, rows in batch 0: {first.num_rows}")
        print(first.slice(0, n_head).to_pandas().T.to_string())
        rows = sum(r.get_batch(i).num_rows for i in range(nb)) if count_rows else None
        if rows is not None:
            print(f"total rows: {rows:,}\n")
        return {"schema": r.schema.remove_metadata(), "rows": rows, "batches": nb}


# ------------------------------------------------------------ neuron table --
def build_neurons(force=False):
    """One row per neuron, index 0..N-1 (sorted by bodyId), with NT predictions."""
    if NEURONS.exists() and not force:
        print(f"[skip] {NEURONS.name} exists")
        return pd.read_feather(NEURONS)
    ann = pd.read_feather(raw_path("annotations"))
    neu = ann[ann["superclass"].notna()].sort_values("bodyId").reset_index(drop=True)
    nt = pd.read_feather(raw_path("neurotransmitters"),
                         columns=["body", "predicted_nt", "predicted_nt_confidence",
                                  "celltype_predicted_nt", "celltype_predicted_nt_confidence",
                                  "consensus_nt", "ground_truth"])
    neu = neu.merge(nt.rename(columns={"body": "bodyId", "ground_truth": "nt_ground_truth"}),
                    on="bodyId", how="left", validate="one_to_one")
    soma = neu["somaLocation"].map(lambda v: list(v) if v is not None and len(v) == 3 else [np.nan] * 3)
    neu[["soma_x", "soma_y", "soma_z"]] = pd.DataFrame(soma.tolist(), index=neu.index).astype("float32")
    neu = neu.drop(columns=["somaLocation", "tosomaLocation"])
    neu.insert(0, "idx", np.arange(len(neu), dtype=np.int32))
    for c in neu.columns:  # feather needs plain types
        if isinstance(neu[c].dtype, pd.CategoricalDtype):
            neu[c] = neu[c].astype(str)
    NEURONS.parent.mkdir(parents=True, exist_ok=True)
    neu.to_feather(NEURONS)
    print(f"[ok] {NEURONS.name}: {len(neu):,} neurons ({NEURON_FILTER}) "
          f"out of {len(ann):,} annotated bodies")
    return neu


def load_neurons():
    return pd.read_feather(NEURONS)


# -------------------------------------------------------------- edge cache --
def build_edges(force=False):
    """Stream the weights table batch by batch; keep neuron->neuron edges as int32."""
    stats_p = EDGE_DIR / "stats.json"
    if stats_p.exists() and not force:
        print(f"[skip] {EDGE_DIR.name} exists")
        return json.loads(stats_p.read_text())
    body = load_neurons()["bodyId"].to_numpy(np.int64)  # sorted
    src = paths.RAW_DATA / FILES["weights"]
    if not src.exists():
        raise FileNotFoundError(f"{src} missing: run ensure_raw('weights') first")
    st: dict = dict(rows_total=0, synapses_total=0, rows_kept=0, synapses_kept=0,
              rows_pre_only=0, rows_post_only=0, self_loops_kept=0, max_weight=0)
    pre_l, post_l, w_l = [], [], []

    def lookup(ids):
        i = np.searchsorted(body, ids)
        i[i == len(body)] = 0
        return i.astype(np.int32), body[i] == ids

    with pa.memory_map(str(src)) as mm:
        r = ipc.open_file(mm)
        names = r.schema.names
        st["schema"] = {f.name: str(f.type) for f in r.schema}
        for k in range(r.num_record_batches):
            b = r.get_batch(k)
            pre = b.column(names.index("body_pre")).to_numpy()
            post = b.column(names.index("body_post")).to_numpy()
            w = b.column(names.index("weight")).to_numpy()
            ip, okp = lookup(pre)
            iq, okq = lookup(post)
            keep = okp & okq
            st["rows_total"] += len(w)
            st["synapses_total"] += int(w.sum())
            st["rows_pre_only"] += int((okp & ~okq).sum())
            st["rows_post_only"] += int((~okp & okq).sum())
            pre_l.append(ip[keep]); post_l.append(iq[keep]); w_l.append(w[keep])
            if k % 200 == 0:
                print(f"  batch {k}/{r.num_record_batches}")
    pre, post, w = (np.concatenate(x) for x in (pre_l, post_l, w_l))
    st["max_weight"] = int(w.max())
    assert st["max_weight"] < 2**31
    w = w.astype(np.int32)
    st.update(rows_kept=int(len(w)), synapses_kept=int(w.sum(dtype=np.int64)),
              self_loops_kept=int((pre == post).sum()), n_neurons=int(len(body)),
              neuron_filter=NEURON_FILTER, source=FILES["weights"])
    tmp = paths.RAW_DATA / "edges_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for n, a in (("pre", pre), ("post", post), ("weight", w)):
        np.save(tmp / f"{n}.npy", a)
    EDGE_DIR.mkdir(parents=True, exist_ok=True)
    for n in ("pre", "post", "weight"):
        shutil.copy2(tmp / f"{n}.npy", EDGE_DIR / f"{n}.npy")
    stats_p.write_text(json.dumps(st, indent=2))  # written last = cache complete
    print(json.dumps(st, indent=2))
    return st


def load_edges(mmap=True):
    """(pre_idx, post_idx, weight) int32 arrays indexing neurons_v1.feather rows."""
    mode = "r" if mmap else None
    return tuple(np.load(EDGE_DIR / f"{n}.npy", mmap_mode=mode) for n in ("pre", "post", "weight"))


def edge_stats():
    return json.loads((EDGE_DIR / "stats.json").read_text())
