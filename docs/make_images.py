"""README images that are not charts drawn in the browser, plus the data for the "sound" chart.

    python3 docs/make_images.py PLAYER_DIR      # PLAYER_DIR = the unzipped player/ (has songs/, rig/, brainmap.*)

Writes docs/img/{hero,parts,brain_live}.webp, docs/img/mood/*.webp and PLAYER_DIR/sound.json (read by figures.html).
Needs numpy, scipy, Pillow and ffmpeg. The neuron activity comes from the player's timelines; nothing is simulated here.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flyduet import audio  # noqa: E402

P, OUT, RAW = Path(sys.argv[1]), ROOT / "docs/img", ROOT / "assets/raw"
BG, PANEL, INK, SUB = (25, 25, 25), (11, 11, 11), (239, 239, 239), (156, 156, 156)
HEAR, MOVE, SONG = (51, 140, 237), (210, 142, 5), (226, 77, 139)
COLOR = {**dict.fromkeys(["AMMC-B1 candidates", "AMMC-B2/LN candidates", "aPN1"], HEAR),
         **dict.fromkeys(["jump: DNp01 (GF)", "turn: DNa02", "walk: DNp09", "moonwalk: MDN", "turn: DNa01"], MOVE),
         **dict.fromkeys(["pIP10", "DNp13", "P1 (pC1_*)", "pMP2", "TN1a", "vPR9", "dMS2", "dPR1", "vPR13", "vMS12",
                          "wing direct MNs"], SONG)}


def font(size, bold=False):
    for f, i in (("/System/Library/Fonts/HelveticaNeue.ttc", 1 if bold else 0), ("DejaVuSans.ttf", 0)):
        try:
            return ImageFont.truetype(f, size, index=i)
        except OSError:
            pass
    return ImageFont.load_default(size)


def timeline(song):
    return json.loads((P / f"songs/{song}/timeline.json").read_text())


def hero_and_cards():
    im = Image.open(RAW / "afis-capkin-ve-disi.png").convert("RGB")
    im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS).save(OUT / "hero.webp", quality=86)
    (OUT / "mood").mkdir(exist_ok=True)
    for f in RAW.glob("kart-*.png"):
        if "ozellikler" in f.name:
            continue
        im = Image.open(f).convert("RGB")
        im.resize((480, round(im.height * 480 / im.width)), Image.LANCZOS).save(OUT / "mood" / f"{f.stem[5:]}.webp", quality=84)


def parts():
    W, H = 1600, 640
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    rig = json.loads((P / "rig/rig.json").read_text())["parts"]

    def put(name, cx, h, label):
        p = Image.open(P / "rig" / f"{name}.png").convert("RGBA")
        p = p.resize((round(p.width * h / p.height), h), Image.LANCZOS)
        x, y = round(cx - p.width / 2), 90 + (400 - h) // 2
        im.paste(p, (x, y), p)
        if name != "body":
            ax, ay = rig[name]["anchor"]
            jx, jy = x + ax * p.width, y + ay * p.height
            d.ellipse((jx - 8, jy - 8, jx + 8, jy + 8), fill=HEAR, outline=BG, width=2)
        d.text((cx, 535), label, font=font(24), fill=INK, anchor="mm")
    put("body", 165, 270, "Head and body")
    put("wing", 455, 110, "Wing")
    for n, x, h in (("leg_upper", 655, 250), ("leg_lower", 735, 280)):
        put(n, x, h, "")
    d.text((695, 535), "Leg: 2 parts", font=font(24), fill=INK, anchor="mm")
    for n, x, h in (("front_leg_upper", 855, 250), ("front_leg_lower", 955, 290)):
        put(n, x, h, "")
    d.text((905, 535), "Arm: 2 parts", font=font(24), fill=INK, anchor="mm")
    stage = Image.open(OUT / "app.webp").convert("RGB").crop((196, 490, 796, 1010))
    im.paste(stage.resize((540, 468), Image.LANCZOS), (1036, 50))
    d.text((1306, 535), "Assembled and animated in code", font=font(24), fill=INK, anchor="mm")
    d.ellipse((26, 584, 42, 600), fill=HEAR)
    d.text((54, 592), "Joint: the point each part rotates around", font=font(22), fill=SUB, anchor="lm")
    im.save(OUT / "parts.webp", quality=88)


def brain_live(t0=4.0, dur=4.0, k=2):
    """Animated map: 4 s of the demo at its real speed, 50 ms per frame. 8 beats at 120 BPM, so it loops."""
    roles = json.loads((P / "brainmap.json").read_text())["roles"]
    base = Image.open(P / "brainmap.png").convert("RGB")
    S, M, TOP = 470 * k, 20 * k, 52 * k
    W, H = 2 * S + 3 * M, TOP + S + 122 * k
    still = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(still)
    x0s = [M, 2 * M + S]
    for x0, title in zip(x0s, ("Music, fly alone", "Music, female present")):
        still.paste(base.resize((S, S), Image.LANCZOS), (x0, TOP))
        d.text((x0, 28 * k), title, font=font(20 * k, True), fill=INK, anchor="lm")
        d.text((x0 + S / 2, TOP + S * .335), "brain", font=font(13 * k), fill=SUB, anchor="mm")
        d.text((x0 + S * .66, TOP + S * .8), "nerve cord", font=font(13 * k), fill=SUB, anchor="lm")
    x = M
    for c, name in ((HEAR, "Hearing"), (MOVE, "Movement commands"), (SONG, "Courtship and song")):
        y = H - 20 * k
        d.ellipse((x, y - 6 * k, x + 12 * k, y + 6 * k), fill=c)
        d.text((x + 20 * k, y), name, font=font(15 * k), fill=INK, anchor="lm")
        x += 20 * k + d.textlength(name, font=font(15 * k)) + 28 * k
    d.text((W - M, H - 20 * k), "dot area = firing rate of the group", font=font(15 * k), fill=SUB, anchor="rm")
    # the sound of these 4 s
    wav = audio.load_audio(P / "songs/music_vf0/song.wav", start_s=t0, dur_s=dur)[:, 0]
    n, mid, half = W - 2 * M, TOP + S + 46 * k, 28 * k
    env = np.array([np.abs(c).max() for c in np.array_split(wav, n // (3 * k))])
    env /= env.max()
    for i, e in enumerate(env):
        d.rectangle((M + i * 3 * k, mid - e * half, M + i * 3 * k + 2 * k - 1, mid + e * half), fill=(110, 110, 110))
    tls = [timeline("music_vf0"), timeline("music_vf1")]
    frames = []
    for w in range(round(t0 / .05), round((t0 + dur) / .05)):
        f = still.copy()
        d = ImageDraw.Draw(f)
        for x0, tl in zip(x0s, tls):
            dots = []
            for r, c in COLOR.items():
                v = tl["roles_hz"][r][w]
                dots += [(v, c, x0 + px * S, TOP + py * S) for px, py in roles[r]] if v > 0 else []
            for v, c, x, y in sorted(dots, key=lambda q: -q[0]):
                q = max(1.6, 1.9 * v ** .5) * k
                d.ellipse((x - q, y - q, x + q, y + q), fill=c, outline=PANEL, width=k)
        px = M + (w * .05 + .025 - t0) / dur * n
        d.line((px, mid - half - 6 * k, px, mid + half + 6 * k), fill=INK, width=2 * k)
        frames.append(f.resize((W // k, H // k), Image.LANCZOS))
    frames[0].save(OUT / "brain_live.webp", save_all=True, append_images=frames[1:], duration=50, loop=0, quality=72,
                   method=6)


def sound(dur=3.0):
    """Input side of the model for the first seconds of the demo: waveform and antenna neuron rates (gain 1)."""
    cfg = audio.EncoderConfig()
    x = audio.load_audio(P / "songs/music_vf0/song.wav")[:, 0].astype(float)
    x *= cfg.normalize_rms / np.sqrt(np.mean(x ** 2))
    dr = audio.band_drives(x, cfg)
    n = int(dur * 1000)
    out = {"dur": dur, "wave": [[float(c.min()), float(c.max())] for c in np.array_split(x[:int(dur * cfg.fs)], 535)]}
    for g, bands in audio.GROUP_BANDS.items():
        # each band counts once; push and pull halves are averaged first
        by = {b: np.mean([cfg.r_max * np.tanh(v / cfg.sat) for q, v in dr.items() if q.rstrip("+-") == b], 0)
              for b in bands}
        out[g] = np.mean(list(by.values()), 0)[:n].reshape(-1, 5).mean(1).round(2).tolist()
    (P / "sound.json").write_text(json.dumps(out))


if __name__ == "__main__":
    hero_and_cards()
    parts()
    brain_live()
    sound()
