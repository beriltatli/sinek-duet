"""Stage 5: the app. Readout v2 (relative sing threshold, Giant Fiber as a startle event, dance vs silence without
the virtual female), the sprite atlas, the player package (zip), the share video and the Gradio interface.

The demo cases use the self-made Stage 4 sounds only (no copyrighted audio).
"""
import json

import numpy as np

from . import app, paths, progress, song, sprites, stage4, video
from .stage1 import cached

OUT = paths.RESULTS / "stage5"
CASES = [  # (case, sound, preset, virtual female, player title)
    ("courtship_vf1", "fly_courtship", "stable", True, "Sinek kur şarkısı (sentetik), dişi sahnede"),
    ("music_vf1", "demo_music", "stable", True, "Demo pop (sentetik, 120 BPM), dişi sahnede"),
    ("music_vf0", "demo_music", "stable", False, "Demo pop (sentetik, 120 BPM), tek başına"),
    ("silence_vf1", "silence", "stable", True, "Sessizlik, dişi sahnede"),
]


def t_sprites(backend="auto", model="isnet-general-use"):
    def run():
        rep = sprites.build(backend=backend, model=model, force=True)
        sprites.write_assets_md()
        return {k: v for k, v in rep.items() if k != "frames"}
    return cached("sprites", run, OUT)


def t_case(case, sound, preset, vf, title):
    def run():
        tl = song.score_song(stage4.make_sounds()[sound], preset=preset, vf=vf, dur_s=stage4.DUR_S)
        s = stage4.summarize(tl)
        s["dir"] = tl["id"]
        s["sing_rule"] = tl["answer"]["sing_rule"]
        s["events_s"] = tl["events"]
        s["bars_mean"] = {k: round(float(np.mean(v)), 3) for k, v in tl["character"]["bars"].items()}
        s["moods"] = {m: round(tl["character"]["mood"].count(m) * tl["window_ms"] / 1000, 2)
                      for m in sorted(set(tl["character"]["mood"]))}
        s["bubbles"] = tl["character"]["bubbles"]
        s["dance_vs_alone_mean_z"] = {k: round(float(np.mean(v)), 2) for k, v in tl["roles_z_vs_alone"].items()}
        return {"case": case, "sound": sound, "title": title, **s}
    return cached(case, run, OUT)


def _j(n):
    return json.loads((OUT / f"{n}.json").read_text())


def build_player():
    def run():
        out = app.build_player()
        for case, sound, *_rest, title in CASES:
            app.add_song(out, paths.RESULTS / _j(case)["dir"], title, song_id=case,
                         audio_path=stage4.make_sounds()[sound], self_made=True)
        z = app.zip_player()
        files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
        return {"player": str(out), "zip": str(z), "zip_mb": round(z.stat().st_size / 1e6, 2), "files": files}
    return cached("player", run, OUT)


def t_video(case="music_vf1"):
    def run():
        s = _j(case)
        p = video.render(paths.RESULTS / s["dir"], song_path=stage4.make_sounds()[s["sound"]])
        return {"case": case, "mp4": str(p), "mb": round(p.stat().st_size / 1e6, 2)}
    return cached("video", run, OUT)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(CASES), 1, figsize=(16, 2.6 * len(CASES)), squeeze=False)
    cols = {"sing": "C3", "walk": "C0", "turn": "C2", "moonwalk": "C4", "groom": "C5", "fly": "C9", "idle": "#eeeeee"}
    for r, (case, *_rest) in enumerate(CASES):
        tl = json.loads((paths.RESULTS / _j(case)["dir"] / "timeline.json").read_text())
        a = axes[r, 0]
        t = np.array(tl["t_s"])
        for k, c in (("music", "C0"), ("flirt", "C3"), ("energy", "0.5"), ("grumpy", "C1"), ("funny", "C4")):
            a.plot(t, tl["character"]["bars"][k], color=c, lw=1, label=k)
        for m in tl["moves"]:
            a.axvspan(m["t0"], m["t1"], ymin=1.0, ymax=1.08, color=cols.get(m["move"], "0.5"), clip_on=False)
        for e in tl["events"].get("startle", []):
            a.axvline(e, color="k", lw=0.8, ls=":")
        for b in tl["character"]["bubbles"]:
            a.text(b["t"], 1.02, b["text"], fontsize=7, va="bottom")
        a.set_ylim(0, 1.0)
        a.set_xlim(0, t[-1])
        a.set_title(f"{case}: bars (lines), moves (top strip), startles (dotted); sing threshold "
                    f"{tl['answer']['sing_rule']['threshold_z']} z, song-motor max {tl['answer']['sing_rule']['max_song_motor_z']} z",
                    fontsize=9, pad=14)
        if r == 0:
            a.legend(fontsize=7, ncol=5, loc="upper right")
    fig.tight_layout()
    p = OUT / "stage5_summary.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def log_step():
    sp, pl = _j("sprites"), _j("player")
    lines = [
        "Readout v2 (user decisions after Stage 4): (a) relative sing threshold (design): the song's top 25% "
        "song-motor windows and >= 1 z, hysteresis down to half the threshold, bouts >= 200 ms; amplitude relative to "
        "the bout maximum; the fraction of windows above the old absolute 2 z is still reported. (b) Giant Fiber "
        "(DNp01) is a startle event (z >= 4, 1 s cooldown) shown as the headphone-throw clip, not a move. (c) dance "
        "moves use z vs silence WITHOUT the virtual female (female + sound effect); listen/court scores stay vs "
        "silence with the female. Answer-song windows override the move with 'sing'. Raw simulations are cached in "
        "results/sims/.",
        f"Sprites: {sp['n_frames']} frames cut ({sp['matting']}), {sp['in_atlas']} in the atlas "
        f"{sp['atlas_px'][0]}x{sp['atlas_px'][1]} px ({sp['atlas_mb']} MB); text frames {len(sp['text_frames'])}; "
        f"skipped {list(sp['skipped'])}; clipped by the cell {len(sp['clipped'])}; clips {sp['clips']}. Labels: "
        "assets/manifest.yaml; contents and problems: docs/assets.md.",
    ]
    for case, sound, preset, vf, title in CASES:
        s = _j(case)
        lines.append(
            f"{case} ({sound}, {preset}, VF {'on' if vf else 'off'}): moves (s) {s['move_seconds']}; events "
            f"{s['events']}; answer {s['answer_fraction']} (threshold {s['sing_rule']['threshold_z']} z, song-motor max "
            f"{s['sing_rule']['max_song_motor_z']} z, above 2 z {s['sing_rule']['fraction_above_abs_z']}); IPI "
            f"{s['ipi']['ipi_ms']:.1f} ms; dance z vs alone (mean) {s['dance_vs_alone_mean_z']}; bars mean "
            f"{s['bars_mean']}; moods (s) {s['moods']}; bubbles {[b['text'] for b in s['bubbles']]}.")
    lines.append(f"Player: {pl['player']} ({len(pl['files'])} files), zip {pl['zip']} ({pl['zip_mb']} MB, self-made "
                 "sounds only). PixiJS 7.4.2 from jsDelivr; animation clock = Web Audio clock.")
    if (OUT / "video.json").exists():
        v = _j("video")
        lines.append(f"Share video: {v['mp4']} ({v['mb']} MB, 540x960, 15 fps).")
    lines.append("Results: results/stage5/*.json, results/stage5/stage5_summary.png.")
    progress.set_section("stage5", "Stage 5 - app: sprites, player, Gradio", lines)
    print((paths.DOCS / "PROGRESS.md").read_text().split("<!-- stage5 -->")[1])
