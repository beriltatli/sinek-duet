"""Cut-out rig of the fly: the separate part images (assets/raw/rig/*.jpeg, AI-made on plain backgrounds) become
transparent PNG pieces with their joint points, which the player assembles and animates in code (one consistent
character, smooth motion driven by the timeline, instead of stop-motion sprite frames).

Pieces: body (head + thorax + abdomen, one piece), wing, leg (split at the knee: upper + lower), front leg (split:
upper + lower with the glove hand) and the headphones, split into the head band and the two ear cups so they can be
worn on the tilted 3/4 head (band behind the head, cups at its sides; the image is drawn from the front). The plain
background is keyed out by colour distance (no rembg needed); semi-transparent edges get the background colour taken
out. The wing keeps a see-through membrane.

The female (the jury, on the right of the stage) is one piece: she is cut once from the mood card "Aşka
doyamıyorum" (the only picture with all of her) with OpenCV GrabCut and kept as assets/raw/rig/disi.png; the player
moves her with squash, sway and hops.

Output: out/<piece>.png + out/rig.json (anchor = joint inside each piece as a fraction of its size; body
attachment points as fractions of the body piece; relative scale of every piece to the body).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import paths

RAW = paths.ASSETS_RAW / "rig"
OUT = paths.ROOT / "assets" / "rig"
RIG_VERSION = 3
MAX_SIDE = 640          # px, longest side of a stored piece (the player draws the fly ~0.55 of the stage height)
KEY_LO, KEY_HI = 24, 70  # colour distance to the background: below LO transparent, above HI opaque
MIN_PART = 0.002         # connected pieces smaller than this fraction of the image are dropped (JPEG specks)

# file, knee (fraction of the leg's height, measured on the joint ball between the two long segments)
SOURCES = {
    "body": ("govde.jpeg", None),
    "wing": ("kanat.jpeg", None),
    "leg": ("bacak.jpeg", 0.462),
    "front_leg": ("on-bacak.jpeg", 0.452),
}
HEADPHONES_SRC = "kulaklik.jpeg"
HP_CUT = (0.482, 0.46)   # band: rows above the first fraction of the cropped image; cups: rows below the second
FEMALE_SRC = "disi.png"  # RGBA, made by cut_female() from the card below
FEMALE_CARD = "kart-aska-doyamiyorum.png"
FEMALE_BOX = (680, 350, 1275, 1062)  # px in the card: the female with her bow, wings and feet

# Body piece (fractions of the cropped body image, measured on govde.jpeg with a grid): where the other pieces
# attach. The head is the upper right, the thorax the fuzzy part left of the face, the abdomen hangs below it.
BODY_ATTACH = {
    "wing": (0.13, 0.43),                                  # back of the thorax
    "legs": [(0.44, 0.59), (0.36, 0.64), (0.27, 0.67)],   # front, middle, hind hip (near side)
    "far_offset": (0.05, -0.03),                           # far-side legs and wing: shifted, drawn behind the body
    "head": (0.62, 0.35),                                  # head centre (grooming target)
}
# Size of each piece relative to the body piece's height (design: proportions of the poster). Wing: length;
# legs: hip-to-foot length (the front leg is longer: its hip sits higher and it has to reach the ground).
SCALE = {"wing": 0.9, "leg": 0.6, "front_leg": 0.7}
# Headphones worn (body fractions, measured on govde.jpeg): the tops of the two ear cups, where the band ends. The
# line between them follows the head's left-right axis (eye to eye), so the band arches over the crown and the cups
# sit at the sides of the head, as in the move sheets. band: rise of the band above that line; cup: ear cup height
# (units = body heights).
HEADPHONES = {"joint_l": (0.245, 0.035), "joint_r": (1.03, 0.37), "band": 0.165, "cup": 0.19}


def _key(rgb, wing=False):
    """Alpha from the distance to the background colour (median of the border), holes inside the silhouette filled
    (white eye highlights, cream face). The wing keeps its membrane see-through: alpha follows the contrast."""
    x = rgb.astype(np.float32)
    border = np.concatenate([x[:6].reshape(-1, 3), x[-6:].reshape(-1, 3), x[:, :6].reshape(-1, 3),
                             x[:, -6:].reshape(-1, 3)])
    bg = np.median(border, 0)
    d = np.sqrt(((x - bg) ** 2).sum(-1))  # no blur: a blurred distance gives the white pixels next to the
                                          # thin black bristles some alpha -> white halo
    a = np.clip((d - KEY_LO) / (KEY_HI - KEY_LO), 0, 1)
    solid = a > 0.5
    lab, n = ndimage.label(ndimage.binary_dilation(solid, iterations=2))
    if n:
        area = ndimage.sum(np.ones_like(d), lab, range(1, n + 1))
        keep = np.isin(lab, 1 + np.flatnonzero(area >= MIN_PART * d.size))
        a *= keep
    inside = ndimage.binary_erosion(ndimage.binary_fill_holes(a > 0.5), iterations=2)
    if wing:
        # membrane: contrast to the grey background is weak -> 0.35..0.85 alpha, veins and edge opaque
        a = np.where(inside, np.clip(0.35 + d / 140.0, 0.35, 1.0), a)
    else:
        a = np.maximum(a, inside)
    # take the background colour out of the semi-transparent pixels: I = a F + (1 - a) B
    A = a[..., None]
    F = np.where(A > 0.02, (x - (1 - A) * bg) / np.maximum(A, 0.02), x)
    return np.clip(F, 0, 255).astype(np.uint8), a, bg


def _crop(rgb, a, pad=4):
    ys, xs = np.nonzero(a > 0.03)
    y0, y1 = max(0, ys.min() - pad), min(a.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(a.shape[1], xs.max() + 1 + pad)
    return rgb[y0:y1, x0:x1], a[y0:y1, x0:x1], (x0, y0)


def _rgba(rgb, a):
    return Image.fromarray(np.dstack([rgb, (a * 255).round().astype(np.uint8)]), "RGBA")


def _save(img, path):
    s = MAX_SIDE / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    img.save(path, optimize=True)
    return img.size


def _top_pivot(a, frac=0.04):
    """Joint at the top of a hanging leg piece: centre of the opaque pixels in the top rows."""
    h = a.shape[0]
    ys, xs = np.nonzero(a[: max(3, int(frac * h))] > 0.5)
    return float(np.median(xs)) / a.shape[1], float(ys.mean() + 0.02 * h) / h


def build(raw=RAW, out=OUT, force=False):
    raw, out = Path(raw), Path(out)
    js_p = out / "rig.json"
    if js_p.exists() and not force and json.loads(js_p.read_text()).get("version") == RIG_VERSION:
        print(f"[skip] {js_p} exists")
        return json.loads(js_p.read_text())
    missing = [f for f, _ in SOURCES.values() if not (raw / f).exists()]
    missing += [HEADPHONES_SRC] if not (raw / HEADPHONES_SRC).exists() else []
    if missing:  # no half rig: the player then keeps the sprite atlas
        print(f"[warn] rig: {missing} missing in {raw}; rig not built")
        return None
    out.mkdir(parents=True, exist_ok=True)
    parts, report = {}, {}
    for name, (f, knee) in SOURCES.items():
        p = raw / f
        rgb = np.asarray(Image.open(p).convert("RGB"))
        F, a, bg = _key(rgb, wing=name == "wing")
        F, a, _ = _crop(F, a)
        report[name] = {"source_px": list(rgb.shape[1::-1]), "background": [round(v) for v in bg],
                        "crop_px": list(a.shape[::-1]), "mean_alpha": round(float(a.mean()), 3)}
        if knee is None:
            size = _save(_rgba(F, a), out / f"{name}.png")
            if name == "wing":   # joint at the narrow base (left end)
                xs = np.nonzero(a.max(0) > 0.5)[0]
                cols = a[:, xs[0]: xs[0] + max(3, int(0.03 * a.shape[1]))] > 0.5
                anchor = ((xs[0] + 0.02 * a.shape[1]) / a.shape[1], float(np.nonzero(cols)[0].mean()) / a.shape[0])
            else:
                anchor = (0.5, 0.5)
            parts[name] = {"file": f"{name}.png", "size": size, "anchor": [round(v, 4) for v in anchor],
                           "aspect": round(a.shape[1] / a.shape[0], 4)}
            continue
        # leg: cut at the knee with a small overlap, so the joint stays covered when the lower part bends
        h = a.shape[0]
        k = int(knee * h)
        ov = int(0.025 * h)
        up_a, lo_a = a[: k + ov].copy(), a[k - ov:].copy()
        up = _crop(F[: k + ov], up_a, pad=2)
        lo = _crop(F[k - ov:], lo_a, pad=2)
        for sub, (Fc, ac, off) in (("upper", up), ("lower", lo)):
            size = _save(_rgba(Fc, ac), out / f"{name}_{sub}.png")
            ax, ay = _top_pivot(ac)
            parts[f"{name}_{sub}"] = {"file": f"{name}_{sub}.png", "size": size, "anchor": [round(ax, 4), round(ay, 4)],
                                      "aspect": round(ac.shape[1] / ac.shape[0], 4),
                                      "frac_of_leg": round(ac.shape[0] / h, 4)}
        # knee position inside the upper piece (fraction): where the lower piece hangs
        ua = up[1]
        parts[f"{name}_upper"]["knee"] = [_knee_x(ua), round((k - up[2][1]) / ua.shape[0], 4)]
    rgb = np.asarray(Image.open(raw / HEADPHONES_SRC).convert("RGB"))
    F, a, _ = _key(rgb)
    F, a, _ = _crop(F, a)
    parts.update(_headphones(F, a, out))
    fem = _female(raw, out)
    if fem:
        parts["female"] = fem
    meta = {"version": RIG_VERSION, "parts": parts, "body_attach": BODY_ATTACH, "scale": SCALE,
            "headphones": HEADPHONES,
            "note": "Cut-out rig: the AI-made part images are design; every motion is driven by the timeline.",
            "report": report}
    js_p.write_text(json.dumps(meta, indent=1))
    keep = {v["file"] for v in parts.values()} | {"preview.png"}
    for f in out.glob("*.png"):   # pieces of an older rig version (e.g. the one-piece headphones)
        if f.name not in keep:
            f.unlink()
    preview(out)
    print(f"rig: {len(parts)} pieces -> {out}")
    return meta


def _runs(mask_cols):
    """[(start, end)] of the True runs in a 1-D mask."""
    xs = np.nonzero(mask_cols)[0]
    if not len(xs):
        return []
    br = np.nonzero(np.diff(xs) > 1)[0]
    return list(zip([xs[0], *xs[br + 1]], [*xs[br], xs[-1]]))


def _headphones(F, a, out):
    """Band and the two ear cups. Band anchor: the middle of its two ends (bottom); ends: where the ends are (x
    fractions). Cup anchor: the top of the slider rod on its outer side, where the band ends."""
    h, w = a.shape
    parts = {}
    cut = int(HP_CUT[0] * h)
    Fb, ab, _ = _crop(F[:cut], a[:cut].copy(), pad=2)
    r = _runs((ab[-max(3, int(0.03 * ab.shape[0])):] > 0.5).any(0))
    ends = [((r[0][0] + r[0][1]) / 2) / ab.shape[1], ((r[-1][0] + r[-1][1]) / 2) / ab.shape[1]]
    size = _save(_rgba(Fb, ab), out / "hp_band.png")
    parts["hp_band"] = {"file": "hp_band.png", "size": size, "anchor": [round(sum(ends) / 2, 4), 0.985],
                        "ends": [round(v, 4) for v in ends], "aspect": round(ab.shape[1] / ab.shape[0], 4)}
    lo = int(HP_CUT[1] * h)
    for side, sl in (("l", slice(0, w // 2)), ("r", slice(w // 2, w))):
        Fc, ac, _ = _crop(F[lo:, sl], a[lo:, sl].copy(), pad=2)
        r = _runs((ac[: max(3, int(0.02 * ac.shape[0]))] > 0.5).any(0))
        run = r[0] if side == "l" else r[-1]
        size = _save(_rgba(Fc, ac), out / f"hp_cup_{side}.png")
        parts[f"hp_cup_{side}"] = {"file": f"hp_cup_{side}.png", "size": size,
                                   "anchor": [round((run[0] + run[1]) / 2 / ac.shape[1], 4), 0.02],
                                   "aspect": round(ac.shape[1] / ac.shape[0], 4),
                                   "src_h": int(ac.shape[0])}  # source px: both cups get the same scale
    return parts


def cut_female(raw=paths.ASSETS_RAW, dst=None):
    """Cut the female out of the mood card (busy forest background) with OpenCV GrabCut, seeded with her body and
    bow; keep the largest piece, fill holes, soften the edge 1 px. Run once; the result is a raw asset."""
    import cv2  # Colab has it; only needed when disi.png is not there yet
    raw = Path(raw)
    dst = Path(dst) if dst else raw / "rig" / FEMALE_SRC
    img = cv2.imread(str(raw / FEMALE_CARD))
    if img is None:
        return None
    x0, y0, x1, y1 = FEMALE_BOX
    mask = np.full(img.shape[:2], cv2.GC_BGD, np.uint8)
    mask[y0:y1, x0:x1] = cv2.GC_PR_BGD
    cv2.ellipse(mask, (960, 650), (250, 270), 0, 0, 360, cv2.GC_PR_FGD, -1)
    cv2.ellipse(mask, (950, 650), (170, 200), 0, 0, 360, cv2.GC_FGD, -1)   # face and body
    cv2.ellipse(mask, (1060, 450), (110, 50), 0, 0, 360, cv2.GC_FGD, -1)   # bow
    cv2.grabCut(img, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 10, cv2.GC_INIT_WITH_MASK)
    fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    lab, n = ndimage.label(fg)
    fg = lab == 1 + int(np.argmax(ndimage.sum(fg, lab, range(1, n + 1))))
    fg = ndimage.binary_opening(ndimage.binary_fill_holes(fg), iterations=1)
    a = np.clip((cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 1.0) - 0.15) / 0.7, 0, 1)
    rgb = img[..., ::-1]
    _, ac, (cx, cy) = _crop(rgb, a, pad=3)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _rgba(np.ascontiguousarray(rgb[cy: cy + ac.shape[0], cx: cx + ac.shape[1]]), ac).save(dst, optimize=True)
    print(f"female cut from {FEMALE_CARD} -> {dst}")
    return dst


def _female(raw, out):
    """female.png piece (anchor: between her feet, at the bottom)."""
    p = Path(raw) / FEMALE_SRC
    if not p.exists():
        try:
            p = cut_female(Path(raw).parent, p)
        except ImportError:
            p = None
        if not p:
            print(f"[warn] rig: {FEMALE_SRC} missing and could not be cut; the player keeps sprites/female.png")
            return None
    im = Image.open(p).convert("RGBA")
    a = np.asarray(im)[..., 3] / 255.0
    ys, xs = np.nonzero(a[int(0.9 * a.shape[0]):] > 0.5)   # feet row: centre of the lowest opaque pixels
    size = _save(im, out / "female.png")
    return {"file": "female.png", "size": size, "anchor": [round(float(xs.mean()) / a.shape[1], 4), 0.985],
            "aspect": round(a.shape[1] / a.shape[0], 4)}


def _knee_x(ua):
    """Horizontal centre of the bottom rows of the upper leg piece (where the knee is)."""
    h = ua.shape[0]
    ys, xs = np.nonzero(ua[int(0.92 * h):] > 0.5)
    return round(float(np.median(xs)) / ua.shape[1], 4) if len(xs) else 0.5


def preview(out=OUT, h=320):
    """out/preview.png: all pieces side by side on a dark background (cut-out check; the assembled fly is drawn
    by the player)."""
    out = Path(out)
    m = json.loads((out / "rig.json").read_text())
    ims = []
    for info in m["parts"].values():
        im = Image.open(out / info["file"]).convert("RGBA")
        ims.append(im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS))
    sheet = Image.new("RGBA", (sum(i.width for i in ims) + 16 * (len(ims) + 1), h + 32), (30, 25, 45, 255))
    x = 16
    for im in ims:
        sheet.alpha_composite(im, (x, 16))
        x += im.width + 16
    sheet.convert("RGB").save(out / "preview.png")
    return out / "preview.png"
