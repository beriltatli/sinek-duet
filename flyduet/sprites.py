"""Sprite atlas from the AI-made move sheets (assets/raw/hareket-*.png) and the hand labels in assets/manifest.yaml.

Steps: split each grid (cut lines found per row from the image), cut the background (rembg; GrabCut fallback),
drop the corner number, notes, hearts and text strokes (connected components away from the body), remove the
ground under the feet (moss, disco floor), take the background colour out of the semi-transparent edges, pull the
disco sheet's purple light towards the forest sheets, scale every frame by its eye height (the eyes keep their
size when the pose changes), align the feet on one baseline and pack a fixed-cell atlas (PNG + PixiJS JSON with
the clips; the player gets a WebP copy).
Frames that contain text are flagged in the JSON and kept out of the clips unless the manifest lists them.
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import paths

MANIFEST = paths.ROOT / "assets" / "manifest.yaml"
OUT = paths.ROOT / "assets" / "sprites"
CELL = 256          # atlas cell (px); the player draws the fly ~400 px tall, so keep the sources' resolution
TARGET_H = 194      # median body height per sheet after scaling (px)
FOOT_Y = 245        # feet baseline inside the cell (px from the top)
INSET = 3           # px cut from each cell edge (grid lines)
KEEP_FRAC = 0.04    # extra components kept if at least this fraction of the body (flying headphones)
ALPHA_T = 0.25      # matte threshold for the connected components
AUTO_MIN_H = 0.6    # backend="auto": rembg body shorter than this fraction of the cell ...
AUTO_MIN_A = 0.6    # ... or fainter than this mean alpha -> try GrabCut
NUMBER_BOX = (0.24, 0.17)  # top-left corner (w, h fractions) holding the frame number
MODEL_HOME = paths.CACHE / "u2net"  # rembg models cached on Drive
SPLIT_VERSION = 2  # grid cutting (part of the matte cache key)
SPRITE_VERSION = 3  # post-processing below (ground, edge colour, harmony, eye scale, WebP)
GROUND_FRAC = 0.3   # ground is searched in this bottom fraction of the body box ...
GROUND_HUES = ((58, 170), (200, 340))  # ... with these hues (deg): moss/leaves, blue-purple-pink disco floor
GROUND_MIN_S = 0.25
EDGE_SIGMA = 8.0    # px, local background colour estimate for the edge decontamination
ALPHA_LO, ALPHA_HI = 0.04, 0.94  # alpha below LO -> 0, above HI -> 1 (faint background haze, see-through bodies)
EYE_CLAMP = (0.8, 1.25)   # eye correction (square root of the eye ratio: sunglasses and headphones hide parts of
                          # the eyes) stays within this factor of the body-based sheet scale
HARMONIZE = {"h4": 0.6}   # sheet -> strength of the colour transfer towards the forest sheets (Lab mean/sd)
WEBP_QUALITY = 90


def load_manifest(path=MANIFEST):
    import yaml
    m = yaml.safe_load(Path(path).read_text())
    ids = [f"{s}-{n:02d}" for s, sh in m["sheets"].items() for n in sh["numbers"]]
    missing = [i for i in ids if i not in m["frames"]]
    extra = [i for i in m["frames"] if i not in ids]
    bad = [f"{c}:{f}" for c, v in m["clips"].items() for f in v["frames"] if f not in m["frames"]]
    for s, sh in m["sheets"].items():
        assert len(sh["numbers"]) == sh["grid"][0] * sh["grid"][1], f"{s}: numbers do not fill the grid"
    assert not (missing or extra or bad), f"manifest: missing {missing}, extra {extra}, bad clip frames {bad}"
    return m


# ------------------------------------------------------------------ split --
def _cuts(a, axis, k, lo=0.6, hi=1.4):
    """k cells along `axis`: the k-1 cut lines with the largest summed full-line edge strength, every cell between
    lo and hi times the uniform width (the AI-made sheets are not uniform grids: h1 is off by up to 30 px)."""
    d = np.abs(np.diff(a.astype(np.float32), axis=axis)).sum(2)
    prof = np.median(d, axis=1 - axis).astype(np.float64)
    n = len(prof) + 1                      # pixels; a cut at c (1..n-1) splits pixel c-1 from c
    w = n / k
    g0, g1 = int(np.floor(lo * w)), int(np.ceil(hi * w))
    gain = np.concatenate([[0.0], prof])   # gain[c] = edge between c-1 and c
    best = np.full((k, n + 1), -np.inf)
    arg = np.zeros((k, n + 1), int)
    best[0, 0] = 0.0
    end_arg = None
    for j in range(1, k + 1):
        row = best[j - 1]
        for c in range(j * g0, min(n if j == k else n - 1, j * g1) + 1):
            s, e = max(0, c - g1), c - g0
            if e < s:
                continue
            p = s + int(np.argmax(row[s:e + 1]))
            if row[p] == -np.inf:
                continue
            if j == k:
                if c == n:
                    best_end, end_arg = row[p], p
                continue
            best[j, c], arg[j, c] = row[p] + gain[c], p
    if end_arg is None:
        raise ValueError(f"no valid {k}-cell split of {n} px")
    out, c = [n], end_arg
    for j in range(k - 1, 0, -1):
        out.append(c)
        c = arg[j, c]
    return [0] + [int(c) for c in out[::-1][:-1]] + [n]


def split(sheet_path, cols, rows):
    """[(row, col, RGB array)] in reading order."""
    a = np.asarray(Image.open(sheet_path).convert("RGB"))
    af = a.astype(np.float32)
    ys = _cuts(af, 0, rows)
    out = []
    for r in range(rows):
        xs = _cuts(af[ys[r]:ys[r + 1]], 1, cols)
        for c in range(cols):
            cell = a[ys[r] + INSET:ys[r + 1] - INSET, xs[c] + INSET:xs[c + 1] - INSET]
            out.append((r, c, np.ascontiguousarray(cell)))
    return out


# ------------------------------------------------------------- background --
class Cutter:
    """Alpha matte for one cell: rembg (model downloaded on first use into MODEL_HOME) or OpenCV GrabCut."""

    def __init__(self, backend="rembg", model="isnet-general-use"):
        self.backend, self.model, self.session = backend, model, None

    def __call__(self, rgb):
        if self.backend == "rembg":
            from rembg import new_session, remove
            if self.session is None:  # lazy: no model load when every matte is cached
                MODEL_HOME.mkdir(parents=True, exist_ok=True)
                os.environ["U2NET_HOME"] = str(MODEL_HOME)
                self.session = new_session(self.model)
            return np.asarray(remove(Image.fromarray(rgb), session=self.session, only_mask=True), np.float32) / 255
        import cv2
        h, w = rgb.shape[:2]
        m = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
        m[int(.12 * h):int(.97 * h), int(.08 * w):int(.92 * w)] = cv2.GC_PR_FGD
        m[:, :3] = m[:, -3:] = m[:3] = cv2.GC_BGD
        bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(rgb[:, :, ::-1].copy(), m, None, bg, fg, 8, cv2.GC_INIT_WITH_MASK)
        return ((m == 1) | (m == 3)).astype(np.float32)


def _body_stats(alpha):
    """(body height / cell height, mean alpha inside the body) of the largest component."""
    lab, n = ndimage.label(ndimage.binary_closing(alpha > ALPHA_T, iterations=3))
    if n == 0:
        return 0.0, 0.0
    body = lab == int(np.argmax(ndimage.sum(np.ones_like(alpha), lab, range(1, n + 1)))) + 1
    ys = np.nonzero(body)[0]
    return (ys.max() - ys.min()) / alpha.shape[0], float(alpha[body].mean())


def clean(alpha):
    """Keep the body (largest component) and big separate parts (flying headphones); drop the corner number,
    notes, hearts and text. Returns (alpha, body mask, info)."""
    h, w = alpha.shape
    # wings and the dark body come out semi-transparent: a low threshold plus a small closing keeps head, body and
    # legs in one component (at > 0.5 the body was often just the head)
    lab, n = ndimage.label(ndimage.binary_closing(alpha > ALPHA_T, iterations=3))
    if n == 0:
        return alpha * 0, np.zeros_like(alpha, bool), {"components": 0}
    area = ndimage.sum(np.ones_like(alpha), lab, range(1, n + 1))
    cy, cx = np.array(ndimage.center_of_mass(np.ones_like(alpha), lab, range(1, n + 1))).T
    body = int(np.argmax(area)) + 1
    keep = [body] + [i + 1 for i in range(n) if i + 1 != body and area[i] >= KEEP_FRAC * area[body - 1]
                     and not (cx[i] < NUMBER_BOX[0] * w and cy[i] < NUMBER_BOX[1] * h)]
    m = ndimage.binary_dilation(np.isin(lab, keep), iterations=2)
    return alpha * m, lab == body, {"components": int(n), "kept": len(keep)}


# ------------------------------------------------------------- touch-up --
def _hsv(rgb):
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"), np.float32)
    return hsv[..., 0] * (360 / 255), hsv[..., 1] / 255, hsv[..., 2] / 255


def remove_ground(rgb, alpha, body):
    """Zero the moss / leaf / disco-floor pixels in the bottom GROUND_FRAC of the body box (they stick to the feet
    and come out as part of the body). Returns (alpha, removed pixel count)."""
    ys = np.nonzero(body)[0]
    y0 = int(ys.max() - GROUND_FRAC * (ys.max() - ys.min()))
    h, s, v = _hsv(rgb)
    g = np.zeros(alpha.shape, bool)
    for lo, hi in GROUND_HUES:
        g |= (h >= lo) & (h <= hi)
    g &= (s >= GROUND_MIN_S) & (v >= 0.1) & (alpha > 0.02)
    g[:y0] = False
    g = ndimage.binary_opening(g, iterations=1)
    lab, n = ndimage.label(g)
    if n:
        area = ndimage.sum(g, lab, range(1, n + 1))
        g = np.isin(lab, 1 + np.flatnonzero(area >= 12))
        g = ndimage.binary_dilation(g, iterations=1) & (alpha > 0.02)
    return alpha * ~g, int(g.sum())


def decontaminate(rgb, alpha):
    """Edge colour: solve I = a F + (1 - a) B for F with B the local background colour (blurred from the clearly
    transparent pixels), so the green forest / purple disco does not shine through wings and fur edges. Alpha is
    also tightened (ALPHA_LO..ALPHA_HI -> 0..1)."""
    x = rgb.astype(np.float32)
    bw = (alpha < 0.1).astype(np.float32)
    den = ndimage.gaussian_filter(bw, EDGE_SIGMA)[..., None]
    B = ndimage.gaussian_filter(x * bw[..., None], (EDGE_SIGMA, EDGE_SIGMA, 0)) / np.maximum(den, 1e-4)
    a = alpha[..., None]
    F = (x - (1 - a) * B) / np.maximum(a, 0.25)
    edge = (alpha < 0.97) & (den[..., 0] > 0.02)  # background known nearby
    out = np.where(edge[..., None], np.clip(F, 0, 255), x).astype(np.uint8)
    return out, np.clip((alpha - ALPHA_LO) / (ALPHA_HI - ALPHA_LO), 0, 1)


def eye_height(rgb, body):
    """Height (px) of the largest saturated red blob on the body: the big red compound eyes, whose height barely
    changes with the pose or a head turn. None when there is no clear eye."""
    h, s, v = _hsv(rgb)
    red = ((h <= 14) | (h >= 346)) & (s >= 0.55) & (v >= 0.45) & ndimage.binary_dilation(body, iterations=2)
    lab, n = ndimage.label(ndimage.binary_opening(red, iterations=1))
    if not n:
        return None
    area = ndimage.sum(red, lab, range(1, n + 1))
    k = int(np.argmax(area))
    if area[k] < 25:
        return None
    ys = np.nonzero(lab == k + 1)[0]
    return float(ys.max() - ys.min() + 1)


def _lab(rgb):
    import cv2
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def harmonize(rgb, alpha, src, ref, strength):
    """Lab mean/sd transfer of the visible pixels from the sheet's statistics `src` to `ref`, blended by strength."""
    import cv2
    L = _lab(rgb)
    T = (L - src[0]) / np.maximum(src[1], 1e-3) * ref[1] + ref[0]
    L = L + strength * (T - L) * (alpha[..., None] > 0)
    return cv2.cvtColor(np.clip(L, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _lab_stats(items):
    v = np.concatenate([_lab(rgb)[a > 0.5] for rgb, a in items])
    return v.mean(0), v.std(0)


# ------------------------------------------------------------------ place --
def place(rgb, alpha, body, scale):
    """Scale the cut-out and put it in a CELL x CELL RGBA tile, feet at FOOT_Y, legs centred."""
    ys, xs = np.nonzero(body)
    foot = ys.max()
    low = ys >= foot - 0.25 * (foot - ys.min())
    ax = xs[low].mean()
    rgba = np.dstack([rgb, (np.clip(alpha, 0, 1) * 255).astype(np.uint8)])
    im = Image.fromarray(rgba, "RGBA")
    W, H = max(1, round(im.width * scale)), max(1, round(im.height * scale))
    im = im.resize((W, H), Image.LANCZOS)
    tile = Image.new("RGBA", (CELL, CELL))
    ox, oy = round(CELL / 2 - ax * scale), round(FOOT_Y - foot * scale)
    tile.paste(im, (ox, oy), im)
    l, t, r, b = im.getchannel("A").point(lambda v: 255 if v > 32 else 0).getbbox() or (0, 0, 0, 0)
    clipped = ox + l < 0 or oy + t < 0 or ox + r > CELL or oy + b > CELL  # visible pixels cut by the tile
    return tile, {"body_h": int(foot - ys.min()), "scale": round(float(scale), 3), "clipped": bool(clipped)}


# ------------------------------------------------------------------ build --
def build(backend="rembg", model="isnet-general-use", out=OUT, raw=paths.ASSETS_RAW, force=False):
    """All frames -> out/frames/<id>.png, out/atlas.png + atlas.json, out/preview.png, out/report.json."""
    out = Path(out)
    rep_p = out / "report.json"
    if rep_p.exists() and not force and json.loads(rep_p.read_text()).get("version") == SPRITE_VERSION:
        print(f"[skip] {rep_p} exists")
        return json.loads(rep_p.read_text())
    m = load_manifest()
    (out / "frames").mkdir(parents=True, exist_ok=True)
    # per-frame mattes on Drive, so a dropped runtime resumes instead of starting over (~10 s/frame on CPU)
    cutters = {k: (Cutter(k, model), out / "mattes" / f"{k}-{model if k == 'rembg' else 'cv'}-split{SPLIT_VERSION}")
               for k in (("rembg", "grabcut") if backend == "auto" else (backend,))}

    def matte(fid, rgb, k):
        cut, d = cutters[k]
        mp = d / f"{fid}.png"
        if mp.exists():
            return np.asarray(Image.open(mp), np.float32) / 255
        alpha = cut(rgb)
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.round(alpha * 255).astype(np.uint8)).save(mp)
        return alpha

    def best(fid, rgb):
        """auto: rembg, or GrabCut where rembg lost the body (only the head, or a faint ghost) and GrabCut finds a
        clearly taller one; lying poses are short in both and keep rembg."""
        if backend != "auto":
            return matte(fid, rgb, backend), backend
        ar = matte(fid, rgb, "rembg")
        hr, mr = _body_stats(ar)
        if hr >= AUTO_MIN_H and mr >= AUTO_MIN_A:
            return ar, "rembg"
        ag = matte(fid, rgb, "grabcut")
        return (ag, "grabcut") if _body_stats(ag)[0] > hr + 0.15 or mr < AUTO_MIN_A else (ar, "rembg")

    cutouts, eyes = {}, {}
    for s, sh in m["sheets"].items():
        cols, rows = sh["grid"]
        for (r, c, rgb), num in zip(split(Path(raw) / sh["file"], cols, rows), sh["numbers"]):
            fid = f"{s}-{num:02d}"
            alpha, used = best(fid, rgb)
            a, body, info = clean(alpha)
            info = {**info, "matte": used}
            if not body.any():
                print(f"[warn] {fid}: no foreground")
                continue
            a, n_ground = remove_ground(rgb, a, body)
            a, body, _ = clean(a)
            if not body.any():
                print(f"[warn] {fid}: nothing left after the ground removal")
                continue
            rgb2, a = decontaminate(rgb, a)
            eyes[fid] = eye_height(rgb, body)  # before the colour harmony shifts the reds
            cutouts[fid] = (rgb2, a, body, r, {**info, "ground_px": n_ground})
        print(f"  {s}: {sum(k.startswith(s) for k in cutouts)} frames cut")
    # colour: pull the disco sheet towards the forest sheets (the clips mix sheets)
    ref = _lab_stats([(v[0], v[1]) for f, v in cutouts.items() if f[:2] not in HARMONIZE])
    for sh, k in HARMONIZE.items():
        ids_sh = [f for f in cutouts if f[:2] == sh]
        if not ids_sh:
            continue
        src = _lab_stats([(cutouts[f][0], cutouts[f][1]) for f in ids_sh])
        for f in ids_sh:
            rgb, a, body, r, info = cutouts[f]
            cutouts[f] = (harmonize(rgb, a, src, ref, k), a, body, r, info)
    # scale: per sheet, median body height -> TARGET_H; then per frame, the eye height -> the sheet's median eye
    # height at that scale (a lying, falling or close-up fly keeps the character's size), clamped to EYE_CLAMP.
    # Per sheet, because the AI sheets draw different head-to-body proportions.
    sheet_h = {}
    for fid, (rgb, a, body, r, info) in cutouts.items():
        ys = np.nonzero(body)[0]
        sheet_h.setdefault(fid[:2], []).append(ys.max() - ys.min())
    sc_body = {fid: TARGET_H / float(np.median(sheet_h[fid[:2]])) for fid in cutouts}
    target_eye = {sh: float(np.median([eyes[f] * sc_body[f] for f in cutouts if f[:2] == sh and eyes[f]] or [0]))
                  for sh in {f[:2] for f in cutouts}}
    tiles, frames = {}, {}
    for fid, (rgb, a, body, r, info) in cutouts.items():
        sc = sc_body[fid]
        if eyes[fid] and target_eye[fid[:2]]:
            sc = float(np.clip(sc * np.sqrt(target_eye[fid[:2]] / sc / eyes[fid]), sc * EYE_CLAMP[0], sc * EYE_CLAMP[1]))
        info = {**info, "eye_px": eyes[fid], "scale_body": round(sc_body[fid], 3)}
        tile, pinfo = place(rgb, a, body, sc)
        tile.save(out / "frames" / f"{fid}.png")
        lab = m["frames"][fid]
        tiles[fid] = tile
        frames[fid] = {**{k: lab[k] for k in ("move", "mood", "hp")}, "text": lab.get("text"),
                       "skip": lab.get("skip"), **info, **pinfo}
    ids = [i for i in m["frames"] if i in tiles and not frames[i]["skip"]]
    n_cols = int(np.ceil(np.sqrt(len(ids))))
    n_rows = int(np.ceil(len(ids) / n_cols))
    atlas = Image.new("RGBA", (n_cols * CELL, n_rows * CELL))
    jf = {}
    for k, fid in enumerate(ids):
        x, y = (k % n_cols) * CELL, (k // n_cols) * CELL
        atlas.paste(tiles[fid], (x, y))
        jf[fid] = {"frame": {"x": x, "y": y, "w": CELL, "h": CELL}, "rotated": False, "trimmed": False,
                   "spriteSourceSize": {"x": 0, "y": 0, "w": CELL, "h": CELL}, "sourceSize": {"w": CELL, "h": CELL},
                   "anchor": {"x": 0.5, "y": FOOT_Y / CELL}}
    atlas.save(out / "atlas.png", optimize=True)
    atlas.save(out / "atlas.webp", quality=WEBP_QUALITY, method=6)  # the player's copy
    clips = {k: {**{kk: vv for kk, vv in v.items() if kk != "frames"},
                 "frames": [f for f in v["frames"] if f in jf]} for k, v in m["clips"].items()}
    meta = {"app": "sinek-duet flyduet.sprites", "image": "atlas.png", "format": "RGBA8888",
            "size": {"w": atlas.width, "h": atlas.height}, "scale": "1", "cell": CELL, "foot_y": FOOT_Y,
            "clips": {k: {kk: vv for kk, vv in v.items() if kk != "frames"} for k, v in clips.items()},
            "text_frames": [f for f in ids if frames[f]["text"]],
            "labels": {f: {k: frames[f][k] for k in ("move", "mood", "hp")} for f in ids},
            "matting": f"{backend}" + (f" ({model})" if backend in ("rembg", "auto") else ""),
            "version": SPRITE_VERSION,
            "target_eye_px": {k: round(v, 1) for k, v in target_eye.items()}}
    (out / "atlas.json").write_text(json.dumps({"frames": jf, "animations": {k: v["frames"] for k, v in clips.items()},
                                                "meta": meta}))
    preview(tiles, ids, frames, out / "preview.png")
    fem = female(lambda rgb: best("female", rgb)[0], raw, out)
    rep = {"n_frames": len(frames), "in_atlas": len(ids), "atlas_px": [atlas.width, atlas.height],
           "atlas_mb": round((out / "atlas.png").stat().st_size / 1e6, 2),
           "atlas_webp_mb": round((out / "atlas.webp").stat().st_size / 1e6, 2), "version": SPRITE_VERSION,
           "ground_removed": [f for f in frames if frames[f].get("ground_px")],
           "no_eye": [f for f in frames if not frames[f].get("eye_px")], "matting": meta["matting"],
           "grabcut_frames": [f for f in frames if frames[f].get("matte") == "grabcut"],
           "clipped": [f for f in ids if frames[f]["clipped"]], "text_frames": meta["text_frames"],
           "skipped": {f: frames[f]["skip"] for f in frames if frames[f]["skip"]},
           "clips": {k: len(v["frames"]) for k, v in clips.items()}, "female": fem, "frames": frames}
    rep_p.write_text(json.dumps(rep, indent=1, default=str))
    print(f"[ok] atlas {atlas.width}x{atlas.height}, {len(ids)} frames -> {out}")
    return rep


def female(cut, raw=paths.ASSETS_RAW, out=OUT, box=(1490, 200, 1884, 835)):
    """The female with the pink bow, cut from the poster (right edge, so she is cropped there): sprites/female.png.
    She stands for the virtual female input (ppk23/ppk25 GRNs, LC10a) on the stage."""
    rgb = np.asarray(Image.open(Path(raw) / "afis-capkin-ve-disi.png").convert("RGB").crop(box))
    rgb = np.ascontiguousarray(rgb)
    a, body, info = clean(cut(rgb))
    a, _ = remove_ground(rgb, a, body)
    a, body, _ = clean(a)
    rgb, a = decontaminate(rgb, a)
    ys, xs = np.nonzero(a > 0.1)
    im = Image.fromarray(np.dstack([rgb, (a * 255).astype(np.uint8)]), "RGBA").crop(
        (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    im.thumbnail((360, 360), Image.LANCZOS)
    p = Path(out) / "female.png"
    im.save(p)
    return {"female_px": list(im.size), **info}


def preview(tiles, ids, frames, path, per_row=16, size=112):
    """Contact sheet on a checkerboard with ids and labels (for checking the cut-outs)."""
    from PIL import ImageDraw
    n_rows = int(np.ceil(len(ids) / per_row))
    lab_h = 22
    im = Image.new("RGB", (per_row * size, n_rows * (size + lab_h)), "white")
    yy, xx = np.indices((size, size))
    chk = Image.fromarray((((yy // 8 + xx // 8) % 2) * 60 + 150).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(im)
    for k, fid in enumerate(ids):
        x, y = (k % per_row) * size, (k // per_row) * (size + lab_h)
        t = chk.copy()
        t.alpha_composite(tiles[fid].resize((size, size), Image.LANCZOS))
        im.paste(t.convert("RGB"), (x, y))
        f = frames[fid]
        d.text((x + 2, y + size), f"{fid} {f['move']}", fill="black")
        d.text((x + 2, y + size + 10), f"{f['mood']}{' T' if f['text'] else ''}{' !' if f['clipped'] else ''}",
               fill="red" if f["text"] else "black")
    im.save(path)
    return path


# ----------------------------------------------------------------- report --
def write_assets_md(path=None, raw=paths.ASSETS_RAW):
    """docs/assets.md: what each raw image shows, the problems and the manifest summary."""
    m = load_manifest()
    path = Path(path or paths.DOCS / "assets.md")
    desc = {
        "hareket-1-hikaye.png": "Move sheet 1 (story, forest), 10x7 grid, frames 1-70: dancing with headphones, taking "
                                "them off and throwing them, grumpy/proud/flirty poses, lying tired, tumbling; 15 frames "
                                "carry Turkish text.",
        "hareket-2-kulaklik-firlatma.png": "Move sheet 2 (headphone throw, forest), 9x4 grid, frames 1-40 with 9, 16, 29, "
                                           "38 missing: dancing, headphones lift off and fly away (Giant Fiber startle "
                                           "clip), dancing without headphones.",
        "hareket-3-orman-dansi.png": "Move sheet 3 (forest dance), 7x5 grid, frames 1-40 with 7, 15, 23, 31, 39 missing: "
                                     "dance poses with headphones, some with one wing out.",
        "hareket-4-disko-dansi.png": "Move sheet 4 (disco dance), 8x5 grid, frames 1-40: dance poses on a purple/blue "
                                     "disco stage, hands on headphones, wings spread.",
        "kart-huysuz.png": "Mood card 'Huysuz': arms crossed, sulking; text 'Hümmm... kimse beni ciddiye almıyor ya!'.",
        "kart-capkin.png": "Mood card 'Çapkın': flirty grin, neon hearts; text 'Hey prenses...'.",
        "kart-muzikten-etkilenir.png": "Mood card 'Müzikten etkilenir': eyes closed with headphones, blue neon notes; "
                                       "text 'Müzik = Hayat...'.",
        "kart-komik.png": "Mood card 'Komik': shocked face, tongue out; text 'Ne diyorsun yaa?!'.",
        "kart-muzik-varsa-gelirim.png": "Mood card 'Müzik varsa gelirim': flying in with sunglasses, neon notes.",
        "kart-aska-doyamiyorum.png": "Mood card 'Aşka doyamıyorum': the male with heart eyes next to the female with "
                                     "the pink bow (used in Stage 6 when the female accepts).",
        "kart-ozellikler.png": "Feature card 'ÖZELLİKLER': five bars (Çapkınlık, Huysuzluk, Müzik Hissi, Komiklik, Yaşam "
                               "Enerjisi) and 'Küçük Ama Efsane!'. The app redraws these bars live.",
        "afis-capkin-ve-disi.png": "Poster: 'MEYVE SİNEĞİ', 'Küçük beden Büyük egolar!', the male with sunglasses "
                                   "pointing at the female with the pink bow; 'Sen çok tatlısın... (ve evet, sana "
                                   "bakıyorum)'.",
    }
    lines = ["# Assets", "", "Raw images (assets/raw/, AI-generated, provided by the user). Characters are cartoons: "
             "the simulation picks the move, the picture is design.", "", "| File | Size (px) | Content |",
             "|---|---|---|"]
    for f in sorted(desc):
        p = Path(raw) / f
        size = "x".join(map(str, Image.open(p).size)) if p.exists() else "not found"
        lines.append(f"| {f} | {size} | {desc[f]} |")
    lines += ["", "## Problems of the move sheets", ""] + [f"- {p}" for p in m["problems"]]
    moves = {}
    for fid, v in m["frames"].items():
        moves.setdefault(v["move"], []).append(fid)
    lines += ["", "## Frame labels (assets/manifest.yaml)", "", "| Move | Frames |", "|---|---|"]
    lines += [f"| {k} | {len(v)}: {', '.join(v)} |" for k, v in sorted(moves.items())]
    lines += ["", "## Clips", "", "| Clip | fps | Motion (player) | Frames |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['fps']} | {v.get('motion', '-')}{' (once)' if v.get('once') else ''} | {', '.join(v['frames'])} |"
              for k, v in m["clips"].items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path
