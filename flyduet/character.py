"""Character layer of the app: the feature-card bars, the mood card and the speech bubbles.

Everything here is design built on model outputs. Each bar names the measurement it comes from and whether the
mapping is measured or design; each speech bubble carries the measurement that triggered it ("because"). The
texts are short Turkish templates; no neuron name is made up (all names come from the role lists).
"""
import numpy as np

from .stage3 import COURT, LISTEN

LISTEN_FULL_Z = 10.0   # listening score that fills the "Müzik Hissi" bar
COURT_FULL_Z = 5.0     # courtship score (vs. alone) that fills "Çapkınlık"
EVENT_WINDOW_S = 5.0   # events counted over the last 5 s
STARTLES_FULL = 3      # startles in 5 s that fill the event part of "Huysuzluk"
FUNNY_FULL = 4         # moonwalk + groom + startle events in 5 s that fill "Komiklik"
BAR_SMOOTH_S = 0.5
MOOD_HOLD_S = 2.0
SILENT_BAR = 0.05      # "Müzik Hissi" below this = no music heard
BUBBLE_GAP_S = 3.0
BUBBLE_S = 2.2
MAX_BUBBLES = 6

BARS = {  # key: (card label, source, measured/design)
    "flirt": ("Çapkınlık", "kur skoru: " + ", ".join(COURT) + " (dişisiz sessizliğe göre z)", "ölçülen"),
    "grumpy": ("Huysuzluk", "düşük dinleme skoru + Giant Fiber (DNp01) irkilmeleri",
               "olaylar ölçülen, eşleme tasarım"),
    "music": ("Müzik Hissi", "dinleme skoru: " + ", ".join(LISTEN), "ölçülen"),
    "funny": ("Komiklik", "moonwalk (MDN), temizlenme (DNg11, aDN1/aDN2) ve irkilme olaylarının sıklığı",
              "olaylar ölçülen, eşleme tasarım"),
    "energy": ("Yaşam Enerjisi", "tüm ağın toplam spike/s değeri (log ölçek)", "ölçülen"),
}
MOODS = {  # mood card id -> (title, image)
    "muzikten-etkilenir": ("Müzikten etkilenir", "kart-muzikten-etkilenir.png"),
    "capkin": ("Çapkın", "kart-capkin.png"),
    "huysuz": ("Huysuz", "kart-huysuz.png"),
    "komik": ("Komik", "kart-komik.png"),
    "muzik-varsa-gelirim": ("Müzik varsa gelirim", "kart-muzik-varsa-gelirim.png"),
    "aska-doyamiyorum": ("Aşka doyamıyorum", "kart-aska-doyamiyorum.png"),  # Stage 6: female accepts
}


def _smooth(x, win_s, k_s):
    k = max(1, int(round(k_s / win_s)))
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, "valid")


def _recent(times, n, win_s, span_s):
    """Number of events in the last span_s seconds, per window."""
    c = np.zeros(n)
    for t in times:
        i0 = int(t / win_s)
        c[i0:min(n, i0 + int(round(span_s / win_s)))] += 1
    return c


def bars(scores, scores_alone, events, spikes_per_s, energy_ref, win_s):
    """Five card bars in [0, 1] per window (smoothed for display)."""
    n = len(scores["listen"])
    music = np.clip(np.asarray(scores["listen"]) / LISTEN_FULL_Z, 0, 1)
    flirt = np.clip(np.asarray(scores_alone["court"]) / COURT_FULL_Z, 0, 1)
    st = _recent(events.get("startle", []), n, win_s, EVENT_WINDOW_S)
    fun = sum(_recent(events.get(k, []), n, win_s, EVENT_WINDOW_S) for k in ("startle", "moonwalk", "groom"))
    grumpy = 0.5 * (1 - music) + 0.5 * np.minimum(1, st / STARTLES_FULL)
    funny = np.minimum(1, fun / FUNNY_FULL)
    r = np.maximum(np.asarray(spikes_per_s, np.float64), 0)
    energy = np.clip(np.log1p(r) / np.log1p(max(energy_ref, 1.0)), 0, 1)
    out = {"flirt": flirt, "grumpy": grumpy, "music": music, "funny": funny, "energy": energy}
    return {k: np.clip(_smooth(v, win_s, BAR_SMOOTH_S), 0, 1) for k, v in out.items()}


def moods(b, modes, win_s):
    """Mood card per window: the highest of music / flirt (+0.3 while singing) / grumpy / funny, held at least
    MOOD_HOLD_S; "Müzik varsa gelirim" while no music is heard."""
    n = len(b["music"])
    sing = np.array([m != "quiet" for m in modes], float)
    cand = {"muzikten-etkilenir": b["music"], "capkin": b["flirt"] + 0.3 * sing, "huysuz": b["grumpy"],
            "komik": b["funny"]}
    names = list(cand)
    S = np.array([cand[k] for k in names])
    hold = int(round(MOOD_HOLD_S / win_s))
    cur, since, out = None, -hold, []
    for w in range(n):
        want = "muzik-varsa-gelirim" if b["music"][w] < SILENT_BAR else names[int(np.argmax(S[:, w]))]
        if cur is None or (want != cur and w - since >= hold):
            cur, since = want, w
        out.append(cur)
    return out


def bubbles(tl, b, win_s):
    """Speech bubbles, each tied to a measurement. Candidates by time, then spaced >= BUBBLE_GAP_S apart."""
    sc, ev, moves = tl["scores"], tl["events"], tl["moves"]
    listen = np.asarray(sc["listen"])
    sm = np.asarray(sc["song_motor"])
    vf = tl["model"]["virtual_female"]["on"]
    dur = len(listen) * win_s
    cand = []  # (priority, t, text, because)
    if b["music"].max() >= 0.6:
        i = int(np.argmax(listen))
        cand.append((1, i * win_s, "Bu ritim tam bana göre!", f"dinleme skoru {listen[i]:.1f} z"))
    if b["music"].max() < SILENT_BAR:
        cand.append((1, 0.5, "Müzik varsa gelirim…", f"dinleme skoru en fazla {listen.max():.1f} z"))
    for i, t in enumerate(ev.get("startle", [])[:2]):
        cand.append((2, t, "Hıh." if i else "Ayy, kulaklığım!", "Giant Fiber (DNp01) irkilmesi"))
    sing = [m for m in moves if m["move"] == "sing"]
    if sing:
        w0 = int(sing[0]["t0"] / win_s)
        text = "Prenses, bu şarkı senin için." if vf else "Kanatlarım kendiliğinden açılıyor!"
        cand.append((0, sing[0]["t0"], text, f"şarkı motoru skoru {sm[w0]:.1f} z (pIP10 ve kordon şarkı devresi)"))
    elif listen.max() > 1:
        cand.append((1, max(0.0, dur - 3.0), "Dinledim… ama söyleyecek sözüm yok.",
                     f"şarkı motoru skoru en fazla {sm.max():.1f} z, şarkı eşiğinin altında"))
    first = {}
    for m in moves:
        first.setdefault(m["move"], m)
    texts = {"moonwalk": ("Moonwalk zamanı!", "MDN"), "groom": ("Saçım bozuldu, bir saniye.", "DNg11, aDN1/aDN2"),
             "turn": ("Prenses nerede?" if vf else "Bu ses nereden geliyor?", "DNa01, DNa02 (sağ/sol farkı)"),
             "walk": ("Geliyorum!", "DNp09"), "fly": ("Uçarak geliyorum!", "DNg02, DNa08")}
    for k, (text, who) in texts.items():
        if k in first:
            m = first[k]
            z = m.get("peak_z")
            cand.append((3, m["t0"], text, f"{who} aktif" + (f" ({z:.1f} z)" if z is not None else "")))
    if b["energy"].max() > 0 and b["energy"].mean() < 0.15:
        cand.append((4, 1.0, "Biraz uykum var…", "tüm ağ aktivitesi düşük"))
    out = []
    for pri, t, text, why in sorted(cand, key=lambda c: (c[0], c[1])):
        t = float(min(max(t, 0.0), max(0.0, dur - BUBBLE_S)))
        if len(out) < MAX_BUBBLES and all(abs(t - o["t"]) >= BUBBLE_GAP_S for o in out):
            out.append({"t": round(t, 2), "dur": BUBBLE_S, "text": text, "because": why})
    return sorted(out, key=lambda o: o["t"])


def build(tl, energy_ref):
    """The timeline's "character" section."""
    win_s = tl["window_ms"] / 1000.0
    b = bars(tl["scores"], tl["scores_vs_alone"], tl["events"], tl["network_spikes_per_s"], energy_ref, win_s)
    return {
        "note": "Karakter çizgi film: hareketin seçimi simülasyondan, görüntüsü tasarımdan.",
        "bars": {k: np.round(v, 3).tolist() for k, v in b.items()},
        "bar_labels": {k: {"label": v[0], "source": v[1], "kind": v[2]} for k, v in BARS.items()},
        "energy_ref_spikes_per_s": round(float(energy_ref), 1),
        "mood": moods(b, tl["answer"]["modes"], win_s),
        "mood_cards": {k: {"title": v[0], "image": v[1]} for k, v in MOODS.items()},
        "bubbles": bubbles(tl, b, win_s),
    }
