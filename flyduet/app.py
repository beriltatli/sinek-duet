"""The app around score_song(): the static player package, the Colab preview and the Gradio interface.

player/ (on Drive) is a self-contained static web package: index.html + player.js + style.css (PixiJS 7.4.2 from
a CDN), sprites/ (atlas + female), cards/ (mood cards), brainmap.png/json and songs/<id>/ (timeline.json and the
answer songs). Only self-made sounds carry their audio in the package; for any other song the player asks for the
same file and checks its sha256, so no copyrighted song ends up in the shared package or the zip.
"""
import json
import shutil
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from . import answer, audio, data, paths, readout, rig, song, sprites
from .stage1 import roles

WEB = Path(__file__).parent / "web"
LIVE = Path("/content/sinek_player_live")  # Gradio session copy (not on Drive: may hold the user's song)
CARD_PX = 480


# ------------------------------------------------------------------ package --
def brainmap(out, size=420, max_bg=60000, max_per_role=60, seed=0):
    """Soma positions: all neurons (grey) and each recorded role (points in brainmap.json). The left-right axis
    (x) is horizontal, the longer of y/z vertical (data coordinates, 8 nm voxels); neurons without a soma (e.g. JO
    sensory) are absent."""
    neu = data.load_neurons()
    R = roles()
    xyz = neu[["soma_x", "soma_y", "soma_z"]].to_numpy(np.float64)
    ok = np.isfinite(xyz).all(1)
    sd = xyz[ok].std(0)
    h = 0                                  # x = left-right
    v = 1 if sd[1] >= sd[2] else 2         # the longer of y / z (brain -> nerve cord) is vertical
    lo, hi = xyz[ok].min(0), xyz[ok].max(0)
    span = max(hi[h] - lo[h], hi[v] - lo[v]) * 1.06
    ch, cv = (lo[h] + hi[h]) / 2, (lo[v] + hi[v]) / 2

    def norm(p):
        return np.c_[(p[:, h] - ch) / span + 0.5, (p[:, v] - cv) / span + 0.5]

    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(ok)
    idx = rng.choice(idx, min(max_bg, len(idx)), replace=False)
    pts = norm(xyz[idx])
    img = np.zeros((size, size), np.float32)
    px = np.clip((pts * size).astype(int), 0, size - 1)
    np.add.at(img, (px[:, 1], px[:, 0]), 1)
    img = np.clip(np.log1p(img) / np.log1p(img.max() or 1), 0, 1)
    rgb = (np.dstack([img * 0.55, img * 0.5, img * 0.62]) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(out / "brainmap.png")
    rp, missing = {}, []
    for k in readout.RECORD:
        ii = R.get(k, np.array([], int))
        ii = ii[ok[ii]] if len(ii) else ii
        if not len(ii):
            missing.append(k)
            continue
        if len(ii) > max_per_role:
            ii = rng.choice(ii, max_per_role, replace=False)
        rp[k] = np.round(norm(xyz[ii]), 4).tolist()
    names = "xyz"
    meta = {"image": "brainmap.png", "roles": rp, "axes": {"horizontal": names[h], "vertical": names[v]},
            "note": f"Soma konumları (veri koordinatları; yatay {names[h]}, dikey {names[v]}). Parlaklık = o anki z. "
                    + (f"Somasız (haritada yok): {', '.join(missing)}." if missing else "")}
    (out / "brainmap.json").write_text(json.dumps(meta))
    return meta


def _cards(out, raw=paths.ASSETS_RAW):
    (out / "cards").mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(raw).glob("kart-*.png")):
        im = Image.open(p).convert("RGB")
        im.thumbnail((CARD_PX, CARD_PX), Image.LANCZOS)
        im.save(out / "cards" / (p.stem + ".jpg"), quality=85)


def _index(out):
    p = out / "songs" / "index.json"
    return (json.loads(p.read_text()) if p.exists() else []), p


def add_song(out, tl_dir, title, song_id=None, audio_path=None, self_made=False):
    """Copy a timeline + answer songs into out/songs/<id>/. audio_path: the song, whose segment is packaged as
    song.wav; self_made=True marks it as one of our synthetic sounds (only those may go into the shared zip)."""
    tl_dir = Path(tl_dir)
    tl = json.loads((tl_dir / "timeline.json").read_text())
    sid = song_id or tl["id"]
    d = out / "songs" / sid
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tl_dir / "timeline.json", d / "timeline.json")
    for f in tl["answer"]["files"].values():
        shutil.copy2(tl_dir / f, d / f)
    entry = {"id": sid, "title": title, "audio": None, "audio_offset_s": 0.0, "sha256": tl["song"]["sha256"],
             "preset": tl["model"]["preset"], "virtual_female": tl["model"]["virtual_female"]["on"],
             "self_made": bool(self_made)}
    if audio_path is not None:
        x = audio.load_audio(audio_path, fs=answer.FS)[:, 0]
        s0 = int(tl["song"]["segment_start_s"] * answer.FS)
        answer.write_wav(d / "song.wav", x[s0:s0 + int(tl["song"]["segment_s"] * answer.FS)])
        entry["audio"] = "song.wav"
    idx, p = _index(out)
    idx = [e for e in idx if e["id"] != sid] + [entry]
    p.write_text(json.dumps(idx, indent=1, ensure_ascii=False))
    return entry


def build_player(out=paths.PLAYER, sprite_dir=sprites.OUT, rig_dir=rig.OUT):
    """Static files, sprites, cards and the brain map (songs are added with add_song)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in WEB.iterdir():
        shutil.copy2(f, out / f.name)
    (out / "sprites").mkdir(exist_ok=True)
    sd = Path(sprite_dir)
    for f in ("atlas.png", "atlas.webp"):
        (out / "sprites" / f).unlink(missing_ok=True)
    if (sd / "atlas.webp").exists() and (sd / "atlas.json").exists():  # WebP: ~5x smaller than the PNG
        shutil.copy2(sd / "atlas.webp", out / "sprites" / "atlas.webp")
        js = json.loads((sd / "atlas.json").read_text())
        js["meta"]["image"] = "atlas.webp"
        (out / "sprites" / "atlas.json").write_text(json.dumps(js))
    else:
        for f in ("atlas.png", "atlas.json"):
            if (sd / f).exists():
                shutil.copy2(sd / f, out / "sprites" / f)
            else:
                print(f"[warn] sprites/{f} not found (run sprites.build first)")
    if (sd / "female.png").exists():
        shutil.copy2(sd / "female.png", out / "sprites" / "female.png")
    rd = Path(rig_dir)
    if (rd / "rig.json").exists():  # cut-out rig (rig.js); without it the player falls back to the atlas frames
        shutil.rmtree(out / "rig", ignore_errors=True)
        (out / "rig").mkdir()
        for f in [rd / "rig.json", *rd.glob("*.png")]:
            if f.name != "preview.png":
                shutil.copy2(f, out / "rig" / f.name)
    else:
        print("[warn] rig/rig.json not found (run rig.build first); the player uses the sprite atlas")
    _cards(out)
    if not (out / "brainmap.json").exists():
        brainmap(out)
    (out / "songs").mkdir(exist_ok=True)
    (out / "README.txt").write_text(
        "Sinek Duet player (Kucuk Ama Efsane)\n\nOpen it through a local web server (browsers block fetch() on "
        "file://):\n  cd player && python3 -m http.server 8000\n  then open http://localhost:8000\n\nOnly self-made "
        "demo sounds are included. For your own song, choose the same file in the player; it checks the sha256.\n"
        "The model's predictions are not measurements of a real fly.\n")
    return out


def zip_player(src=paths.PLAYER, dest=None):
    dest = Path(dest or paths.ROOT / "player")
    idx, _ = _index(Path(src))
    bad = [e["id"] for e in idx if e["audio"] and not e.get("self_made")]
    assert not bad, f"only self-made sounds may carry audio in the shared zip: {bad}"
    return Path(shutil.make_archive(str(dest), "zip", root_dir=Path(src).parent, base_dir=Path(src).name))


# ----------------------------------------------------------------- preview --
_SERVERS = {}


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # keep request logs out of the notebook cells
        pass


def serve(directory=paths.PLAYER, port=8000):
    """Serve a player folder over HTTP in a background thread (idempotent per port). If the port is held by a
    server this module no longer knows (e.g. after importlib.reload), the next free port is used. Returns the port."""
    if port in _SERVERS:
        _SERVERS[port].shutdown()
        _SERVERS[port].server_close()
    handler = partial(_QuietHandler, directory=str(directory))
    for p in range(port, port + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), handler)
            break
        except OSError:
            continue
    else:
        raise OSError(f"no free port in {port}-{port + 19}")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _SERVERS[p] = srv
    return p


def colab_preview(song_id=None, port=8000, height=980, directory=paths.PLAYER):
    port = serve(directory, port)
    from google.colab import output
    output.serve_kernel_port_as_iframe(port, path="/" + (f"?song={song_id}" if song_id else ""), height=height)


# ----------------------------------------------------------------- science --
def science_figure(tl):
    """Bilim modu: scores, chosen moves, dance-role z, the answer song mode and (jury "both") the female."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array(tl["t_s"])
    fem = tl.get("female")
    ratios = [2, 2, 0.6] + ([2] if fem else [])
    fig, ax = plt.subplots(len(ratios), 1, figsize=(11, 2.6 * sum(ratios) / 1.55), sharex=True,
                           gridspec_kw={"height_ratios": ratios})
    for k, c, name in (("listen", "C0", "dinleme"), ("court", "C3", "kur"), ("song_motor", "C1", "şarkı motoru")):
        ax[0].plot(t, tl["scores"][k], color=c, lw=1, label=name)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("z (sessizlik + dişiye göre)")
    ax[0].legend(fontsize=8, ncol=3)
    ax[0].set_title("Konnektom tabanlı modelin öngörüsü (gerçek sinek ölçümü değil)", fontsize=10)
    for k, v in tl["roles_z_vs_alone"].items():
        ax[1].plot(t, v, lw=0.9, label=k)
    ax[1].set_ylabel("dans nöronları z\n(dişisiz sessizliğe göre)")
    ax[1].legend(fontsize=7, ncol=3)
    cols = {"sing": "C3", "walk": "C0", "turn": "C2", "moonwalk": "C4", "groom": "C5", "fly": "C9"}
    for m in tl["moves"]:
        if m["move"] != "idle":
            ax[2].axvspan(m["t0"], m["t1"], color=cols.get(m["move"], "0.5"))
            ax[2].text((m["t0"] + m["t1"]) / 2, 0.5, m["move"], ha="center", va="center", fontsize=7)
    for e in tl["events"].get("startle", []):
        ax[2].axvline(e, color="k", lw=1.5)
    ax[2].set_yticks([])
    ax[2].set_xlabel("s (çizgi = Giant Fiber irkilmesi)")
    if fem:
        for k, c, name in (("listen", "C0", "dişi dinleme"), ("receptivity", "C3", "alıcılık (vpoEN, pC1, vpoDN)"),
                           ("vpoDN", "C1", "vpoDN")):
            ax[3].plot(t[: len(fem["scores"][k])], fem["scores"][k], color=c, lw=1, label=name)
        ax[3].axhline(0, color="k", lw=0.5)
        v = fem["verdict"]
        ax[3].set_ylabel("dişi z\n(sessizliğe göre)")
        ax[3].set_title(f"Dişi jüri (FlyWire 783) erkeğin cevap şarkısını dinliyor -> "
                        f"{'kabul' if v['decision'] == 'accept' else 'ret'}: {v['because']}", fontsize=9)
        ax[3].legend(fontsize=8, ncol=3)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Gradio --
def _file_url(path):
    import gradio as gr
    major = int(gr.__version__.split(".")[0])
    return ("/gradio_api/file=" if major >= 5 else "/file=") + str(path)


def gradio_app(share=True, preset="stable"):
    """Upload a song -> score_song -> the player in an iframe + Bilim modu plots + answer songs."""
    import gradio as gr

    def run(path, start_s, vf, jury, progress=gr.Progress()):
        if not path:
            raise gr.Error("Önce bir şarkı yükle.")
        progress(0.05, desc="Şarkı okunuyor, en yüksek sesli 20 s seçiliyor…")
        progress(0.15, desc="Tam beyin simülasyonu (T4'te birkaç dakika)…")
        tl = song.score_song(path, preset=preset, vf=bool(vf), start_s=float(start_s) if start_s else None,
                             jury="both" if jury else "male")
        progress(0.85, desc="Oynatıcı hazırlanıyor…")
        tl_dir = paths.RESULTS / tl["id"]
        if not (LIVE / "index.html").exists():
            shutil.copytree(paths.PLAYER, LIVE, dirs_exist_ok=True)
        for f in WEB.iterdir():
            shutil.copy2(f, LIVE / f.name)
        add_song(LIVE, tl_dir, Path(path).stem, audio_path=path)  # session copy only, not on Drive
        url = _file_url(LIVE / "index.html") + f"?song={tl['id']}"
        frame = f'<iframe src="{url}" style="width:100%;height:1000px;border:0;border-radius:12px"></iframe>'
        a = tl["answer"]
        txt = (f"**{tl['id']}** · tempo {tl['song']['tempo_bpm']} BPM · ton {tl['song']['key']} · "
               f"şarkı penceresi oranı {a['fraction']} · IPI {a['ipi']['ipi_ms']:.1f} ms "
               f"({'modelden' if a['ipi']['measured_ipi_ms'] and a['ipi']['strength'] >= 0.1 else 'literatür'}) · "
               f"hareketler: {', '.join(sorted({m['move'] for m in tl['moves']}))}")
        if tl.get("female"):
            v = tl["female"]["verdict"]
            txt += (f"  \n**Dişi jüri:** {'kabul ♥' if v['decision'] == 'accept' else 'ret'} ({v['because']}). "
                    "Gerçek dişinin kabulü koku ve görüntüye de bağlıdır; burada yalnızca şarkının payı ölçülüyor.")
        progress(1.0)
        return (frame, science_figure(tl), txt, str(tl_dir / a["files"]["fly"]),
                str(tl_dir / a["files"]["beatbox"]), str(tl_dir / "timeline.json"))

    with gr.Blocks(title="Küçük Ama Efsane") as demo:
        gr.Markdown("# Küçük Ama Efsane: Sinek Düeti\nŞarkını yükle; erkek meyve sineği beyninin konnektom tabanlı "
                    "modeli (MaleCNS v1.0) şarkıyı dinlesin, dans etsin ve kur şarkısıyla cevap versin. "
                    "**Bu bir model öngörüsüdür, gerçek sinek ölçümü değildir.** Karakter çizgi film: hareketin seçimi "
                    "simülasyondan, görüntüsü tasarımdan. Şarkın yalnızca bu oturumda kullanılır, paylaşılan pakete girmez.")
        with gr.Row():
            inp = gr.Audio(type="filepath", label="Şarkı (wav/mp3)")
            with gr.Column():
                start = gr.Number(label="Başlangıç (s, boş = en yüksek sesli 20 s)", value=None)
                vf = gr.Checkbox(label="Sanal dişi sahnede (feromon + görüntü girdisi)", value=True)
                jury = gr.Checkbox(label="Dişi jüri: FlyWire 783 dişi beyni erkeğin cevabını dinlesin", value=True)
                go = gr.Button("Sineğe dinlet", variant="primary")
        player = gr.HTML()
        info = gr.Markdown()
        with gr.Accordion("Bilim modu", open=False):
            plot = gr.Plot()
        with gr.Row():
            a1 = gr.Audio(label="Sineğin cevabı (sinek şarkısı)")
            a2 = gr.Audio(label="Beatbox (müzikalleştirilmiş)")
            tlf = gr.File(label="timeline.json")
        gr.Markdown("Demo oynatıcı paketi (yalnızca kendi sentezlediğimiz sesler): Drive'da `sinek-duet/player.zip`.")
        go.click(run, [inp, start, vf, jury], [player, plot, info, a1, a2, tlf])
    LIVE.mkdir(parents=True, exist_ok=True)
    return demo.launch(share=share, allowed_paths=[str(LIVE), str(paths.RESULTS)], debug=False)
