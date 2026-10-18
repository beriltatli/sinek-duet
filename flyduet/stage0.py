"""Stage 0 orchestration: data, cache, docs, progress log. Every step is skip-if-done."""
import json

from . import celltypes, data, datadict, paths, progress


def data_step(describe=True):
    paths.ensure_dirs()
    for key in ("annotations", "neurotransmitters"):
        data.ensure_raw(key)
    edges_done = (data.EDGE_DIR / "stats.json").exists()
    if edges_done:
        print("[skip] weights download: edge cache already on Drive")
    else:
        data.ensure_raw("weights")
    if describe:
        for key in data.FILES:
            p = data.raw_path(key)
            if p.exists():
                data.describe_feather(p)
            else:
                print(f"[skip schema] {p.name}: raw file not present this session (see docs/data_dictionary.md)")
    neu = data.build_neurons()
    st = data.build_edges()
    return neu, st


def docs_step():
    paths.ensure_dirs()
    if not (paths.DOCS / "data_dictionary.md").exists():
        datadict.build()
    else:
        print("[skip] data_dictionary.md exists")
    ct = paths.CACHE / "cell_types.json"
    if not ct.exists() or json.loads(ct.read_text()).get("version") != celltypes.VERSION:
        roles = celltypes.build()
    else:
        print(f"[skip] cell_types.json v{celltypes.VERSION} exists")
        roles = None
    return roles


def log_step(hw):
    from .env import summary_line
    neu = data.load_neurons()
    st = data.edge_stats()
    man = data.load_manifest()
    ct = json.loads((paths.CACHE / "cell_types.json").read_text())
    lines = [
        f"Hardware: {summary_line(hw)}",
        f"Packages: {progress.package_versions()}",
        "Data: MaleCNS v1.0 flat connectome (CC BY 4.0), files verified against GCS md5; sha256 in data_cache/MANIFEST.json:",
    ] + [f"  - `{k}`: {v['bytes']:,} bytes, sha256 `{v['sha256'][:16]}...`" for k, v in man.items()] + [
        f"Neuron set: `{data.NEURON_FILTER}` -> {len(neu):,} neurons (paper: 166,691), "
        f"{neu['type'].nunique():,} distinct types (paper: 11,691).",
        f"Edges kept (neuron->neuron): {st['rows_kept']:,} pairs, {st['synapses_kept']:,} synapses "
        f"(paper: ~125 M connections). Raw table: {st['rows_total']:,} rows / {st['synapses_total']:,} synapses "
        "including non-neuron fragments.",
        "Cache: data_cache/neurons_v1.feather, data_cache/edges_v1/{pre,post,weight}.npy (int32), cell_types.json.",
        "Cell types: see docs/cell_types.md. Not found by name: " + ", ".join(ct["not_found"]) + ".",
        "Decision: preprint 'P1_*' names = v1.0 'pC1_*' types; verified by connectivity "
        "(vpoEN = 13.3% of pC1_6a input; AN08B074 -> pC1_14a 12.3%; pIP10/pMP2/aSP22 pC1 inputs match the preprint).",
        "Decision: AMMC-B1 / AMMC-B2 have no names; roles 'AMMC-B1 candidates' (SAD001, AMMC034_a/b, CB2789, SAD057) "
        "and 'AMMC-B2/LN candidates' (CB0758, AMMC035, AMMC023) are connectivity stand-ins for the readout and the "
        "Stage 3 deletion experiment.",
        "Finding: JO-B -> vPN1 is weak (vPN1's main input WED118 gets 0.2% from JO-B); expect weak vPN1 song responses.",
        "Finding: JO-B -> Giant Fiber direct = 1.9% of GF input (GF is mostly visual: LC4 17%, LPLC2 13%).",
        "Finding: pIP10 reaches every named VNC song type within 2-3 hops (direct to dPR1, TN1a, vPR9, vPR6).",
        "Open: no labelled sugar GRNs -> choose the Stage 1 sanity path among MN9 inputs (top DNge062).",
        "Workflow: notebook runs in browser Colab (free T4); Drive root /content/drive/MyDrive/sinek-duet.",
    ]
    progress.set_section("stage0", "Stage 0 - environment, data, dictionary, cell types", lines)
    print((paths.DOCS / "PROGRESS.md").read_text())
