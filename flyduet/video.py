"""9:16 share video (MP4): the fly, its bars, speech bubbles and the answer song over the song segment.

Frames are drawn with Pillow from the sprite atlas and the timeline, with the same clip rules as the web player
(player.js), and piped into ffmpeg together with the audio mix. Use self-made sounds for anything you share.
"""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import answer, audio, sprites

W, H, FPS = 540, 960, 15
LISTEN_DANCE, TIRED, SPEED = 0.3, 0.12, 0.12  # same as player.js
BAR_ORDER = ["flirt", "grumpy", "music", "funny", "energy"]
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",            # Colab
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
         "/System/Library/Fonts/Supplemental/Arial Bold.ttf",                 # macOS
         "/Library/Fonts/Arial Unicode.ttf"]


def _font(size):
    for f in FONTS:  # needs Turkish glyphs (ç, ğ, ı, ö, ş, ü)
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _segments(tl):
    n, win = len(tl["t_s"]), tl["window_ms"] / 1000
    move, dirs = ["idle"] * n, [None] * n
    for m in tl["moves"]:
        for w in range(round(m["t0"] / win), min(n, round(m["t1"] / win))):
            move[w], dirs[w] = m["move"], m.get("dir")
    xs, face = np.zeros(n), np.ones(n, int)
    x, f = 0.0, 1
    for w in range(n):
        if move[w] == "turn" and dirs[w]:
            f = -1 if dirs[w] == "L" else 1
        v = f if move[w] == "walk" else -f if move[w] == "moonwalk" else 0
        x += v * SPEED * win
        if abs(x) > 0.28:
            x, f = float(np.clip(x, -0.28, 0.28)), -f
        xs[w], face[w] = x, f
    return move, xs, face


def clip_at(tl, meta, anims, move, t, w):
    """(clip name, clip start s, play once) at time t: startle events override the move (as in player.js)."""
    st = meta["clips"].get("startle")
    if st:
        for e in tl["events"].get("startle", []):
            if e <= t < e + len(anims["startle"]) / st["fps"]:
                return "startle", e, True
    m = move[w]
    k = w
    while k > 0 and move[k - 1] == m:
        k -= 1
    t0 = k * tl["window_ms"] / 1000
    if m != "idle":
        return m, t0, False
    b = tl["character"]["bars"]
    if b["energy"][w] < TIRED:
        return "tired", t0, False
    return ("dance" if b["music"][w] > LISTEN_DANCE else "idle"), t0, False


def render(tl_dir, sprite_dir=sprites.OUT, song_path=None, answer_kind="fly", out=None, fps=FPS):
    """Write <tl_dir>/share_9x16.mp4. song_path: the song file (its segment is used); None = answer only."""
    tl_dir, sprite_dir = Path(tl_dir), Path(sprite_dir)
    tl = json.loads((tl_dir / "timeline.json").read_text())
    atlas = json.loads((sprite_dir / "atlas.json").read_text())
    sheet = Image.open(sprite_dir / "atlas.png").convert("RGBA")
    meta, anims = atlas["meta"], atlas["animations"]
    tiles = {k: sheet.crop((v["frame"]["x"], v["frame"]["y"], v["frame"]["x"] + v["frame"]["w"],
                            v["frame"]["y"] + v["frame"]["h"])) for k, v in atlas["frames"].items()}
    fem = Image.open(sprite_dir / "female.png") if (sprite_dir / "female.png").exists() else None
    move, xs, face = _segments(tl)
    win = tl["window_ms"] / 1000
    n = len(tl["t_s"])
    dur = n * win
    # audio mix
    fs = answer.FS
    mix = np.zeros(int(dur * fs), np.float32)
    if song_path:
        x = audio.load_audio(song_path, fs=fs)[:, 0]
        s0 = int(tl["song"]["segment_start_s"] * fs)
        seg = x[s0:s0 + len(mix)]
        mix[:len(seg)] += 0.8 * seg
    if answer_kind:
        a = audio.load_audio(tl_dir / tl["answer"]["files"][answer_kind], fs=fs)[:, 0]
        mix[:min(len(a), len(mix))] += 0.6 * a[:len(mix)]
    out = Path(out or tl_dir / "share_9x16.mp4")
    tmp = Path(tempfile.mkdtemp())
    answer.write_wav(tmp / "mix.wav", mix / max(1.0, float(np.abs(mix).max())), fs)
    bg = _background()
    f_big, f_mid, f_small, f_tiny = _font(34), _font(22), _font(15), _font(13)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-i", str(tmp / "mix.wav"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-b:a", "160k", "-shortest", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    c = tl["character"]
    vf = tl["model"]["virtual_female"]["on"]
    for i in range(int(dur * fps)):
        t = i / fps
        w = min(n - 1, int(t / win))
        im = bg.copy()
        d = ImageDraw.Draw(im)
        d.text((W / 2, 40), "Küçük Ama Efsane", font=f_big, fill="#f2c14e", anchor="mm")
        d.text((W / 2, 76), "Sinek Düeti", font=f_mid, fill="#f6eedd", anchor="mm")
        ground = int(H * 0.62)
        if fem is not None and vf:
            fh = int(H * 0.22)
            f2 = fem.resize((int(fem.width * fh / fem.height), fh)).transpose(Image.FLIP_LEFT_RIGHT)
            im.alpha_composite(f2, (W - f2.width + 10, ground - fh + 6))
        name, t0, once = clip_at(tl, meta, anims, move, t, w)
        frames = anims.get(name) or anims["idle"]
        k = int((t - t0) * meta["clips"].get(name, {"fps": 4})["fps"])
        k = min(k, len(frames) - 1) if once else k % len(frames)
        tile = tiles[frames[k]]
        size = int(H * 0.42)
        spr = tile.resize((size, size), Image.LANCZOS)
        if face[w] < 0:
            spr = spr.transpose(Image.FLIP_LEFT_RIGHT)
        cx = int(W / 2 - (W * 0.08 if vf else 0) + xs[w] * W * 0.8)
        cy = ground
        if name == "fly":
            cy -= int(H * 0.08 * min(1, (t - t0) / 0.6))
        if name == "dance":
            cy -= int(abs(np.sin(t * np.pi * (tl["song"]["tempo_bpm"] or 120) / 60)) * 6)
        im.alpha_composite(spr, (cx - size // 2, cy - int(size * meta["foot_y"] / meta["cell"])))
        b = next((b for b in c["bubbles"] if b["t"] <= t < b["t"] + b["dur"]), None)
        if b:
            _bubble(d, b["text"], f_mid, (W * 0.5, H * 0.16))
        mode = tl["answer"]["modes"][w]
        if mode != "quiet":
            d.text((W / 2, ground + 20), f"♪ kur şarkısı: {mode}", font=f_mid, fill="#ff8fb8", anchor="mm")
        _bars(d, c, w, f_small, top=int(H * 0.69))
        d.text((W / 2, H - 46), "Konnektom tabanlı model öngörüsü (MaleCNS v1.0), gerçek sinek ölçümü değil.",
               font=f_tiny, fill="#b9ab98", anchor="mm")
        d.text((W / 2, H - 24), "Hareketin seçimi simülasyondan, görüntüsü tasarımdan.", font=f_tiny,
               fill="#b9ab98", anchor="mm")
        proc.stdin.write(np.asarray(im.convert("RGB")).tobytes())
    proc.stdin.close()
    proc.wait()
    return out


def _background():
    y = np.linspace(0, 1, H)[:, None, None]
    top, bot = np.array([27, 18, 42]), np.array([13, 34, 20])
    a = (top + (bot - top) * y) * np.ones((1, W, 1))
    im = Image.fromarray(a.astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(im)
    d.ellipse((W * -0.1, H * 0.6, W * 1.1, H * 0.66), fill=(46, 74, 38, 255))
    return im


def _bubble(d, text, font, center):
    x, y = center
    l, t, r, b = d.textbbox((x, y), text, font=font, anchor="mm")
    d.rounded_rectangle((l - 16, t - 12, r + 16, b + 12), radius=18, fill="#fffaf0")
    d.polygon([(x - 20, b + 10), (x, b + 34), (x + 4, b + 10)], fill="#fffaf0")
    d.text((x, y), text, font=font, fill="#2a1c10", anchor="mm")


def _bars(d, c, w, font, top, pips=7):
    d.rounded_rectangle((30, top - 14, W - 30, top + 5 * 34 + 4), radius=16, outline="#f2c14e", width=2,
                        fill="#15101a")
    for i, k in enumerate(BAR_ORDER):
        y = top + i * 34
        lab = c["bar_labels"][k]
        d.text((48, y), lab["label"], font=font, fill="#f2c14e")
        kind = "ölçülen" if lab["kind"] == "ölçülen" else "tasarım"
        d.text((W - 48, y), kind, font=font, fill="#7fd6a4" if kind == "ölçülen" else "#f2a65a", anchor="ra")
        on = round(c["bars"][k][w] * pips)
        for j in range(pips):
            x0 = 48 + j * 62
            d.rounded_rectangle((x0, y + 18, x0 + 54, y + 28), radius=5, fill="#e9a948" if j < on else "#3b3238")
