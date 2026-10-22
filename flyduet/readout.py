"""Model readouts of a song in 50 ms windows, the dance-move choice and the pulse-song IPI.

Measured (model output): spike rates of the cell-type roles, z-scores against a silence baseline with the same
virtual-female input (what the sound adds), z-scores of the dance and courtship roles against silence without the
virtual female (what the female + sound add), whole-network activity, pulse/sine circuit activity and the IPI of
the pulse premotor population. Design (not measured): the 250 ms smoothing, thresholds, the role -> move table, the
move choice rule (hysteresis, 600 ms minimum clip), the relative sing threshold and the startle cooldown. Every
number is a ReadoutConfig field.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from .stage3 import COURT, DANCE, LISTEN, READ, SONG_MOTOR, vf_idx

RECORD = [k for k in READ if k != "JO-B"]  # JO-B is the input; its drive is known from the encoder
PULSE = ["dPR1", "vPR6"]  # pulse-song premotor types (von Philipsborn et al. 2011)
SINE = ["TN1a"]           # sine-song type (TN1A; prompt / Shirangi et al. 2016)
TURN = ["turn: DNa01", "turn: DNa02"]
STARTLE = ["jump: DNp01 (GF)"]

# move -> roles that select it. "sing" is not chosen from these scores: the fly sings (one wing out) in the
# windows of the answer song (see song_modes), which override the other moves. The Giant Fiber (DNp01) escape is
# a short event ("startle", headphones fly off), not a sustained move. MN9 (proboscis) needs a sugar input and is
# not driven by sound, so it is not a move here.
MOVES = {
    "moonwalk": ["moonwalk: MDN"],
    "turn": TURN,
    "groom": ["groom: DNg11", "groom: aDN1/aDN2"],
    "fly": ["fly: DNg02", "fly: DNa08"],
    "walk": ["walk: DNp09"],
}
SING_ROLES = ["pIP10", "song-motor score"]
EVENTS = {"startle": STARTLE, "moonwalk": MOVES["moonwalk"], "groom": MOVES["groom"]}


@dataclass
class ReadoutConfig:
    window_ms: float = 50.0
    rec_bin_ms: float = 5.0       # recording resolution (IPI estimate); windows are sums of these bins
    warmup_ms: float = 500.0      # silence (+ virtual female) before the song; dropped from the timeline
    baseline_ms: float = 5000.0   # silence (+ same virtual female) used for the z-score baseline
    smooth_ms: float = 250.0      # moving average before z-scoring (song and baseline alike)
    z_move_on: float = 3.0        # a move can start when its score reaches this
    z_move_off: float = 1.5       # ... and ends (after the minimum clip) when it drops below this
    switch_margin: float = 1.0    # another move takes over only if it beats the current one by this much
    min_clip_ms: float = 600.0
    z_event: float = 4.0          # rising edge of a role z above this = one event (startle, moonwalk, groom)
    event_cooldown_ms: float = 1000.0  # a new event of the same kind needs this much time since the last one
    z_sing: float = 2.0           # absolute reference: fraction of windows above it is reported, not used
    sing_top_frac: float = 0.25   # relative rule: sing in the song's top 25% song-motor windows ...
    z_sing_floor: float = 1.0     # ... that are also at least this far above silence (else no singing)
    min_sing_ms: float = 200.0    # shorter sing bouts are dropped
    ipi_lag_ms: tuple = (15.0, 100.0)
    ipi_min_strength: float = 0.1  # normalized autocorrelation peak needed to call a rhythm
    ipi_min_spikes: int = 50
    default_ipi_ms: float = 35.0   # literature value (D. melanogaster), used when no rhythm is found


# ------------------------------------------------------------------ simulate --
def simulate(net, R, cfg, idx=None, rates=None, vf_hz=0.0, trials=10, dur_ms=None, sides=None, names=None):
    """Run the network on a JO rate array (or silence) after `warmup_ms` of silence.

    Returns per-role arrays without the warm-up: counts_5ms [bins, roles] (summed over neurons and trials),
    rate_win [windows, roles] (Hz per neuron, mean over trials), side-split rates for the turn roles and the
    whole-network rate per window. `names`: the roles to record (default RECORD; roles without neurons are
    skipped)."""
    names = [k for k in (names or RECORD) if k in R and len(net.local(R[k]))]
    locs = [net.local(R[k]) for k in names]
    rec = np.concatenate(locs)
    bounds = np.cumsum([0] + [len(l) for l in locs])
    warm = int(cfg.warmup_ms)
    drive = []
    if rates is not None:
        rates = np.concatenate([np.zeros((warm, rates.shape[1]), np.float32), rates])
        drive.append((net.local(idx), rates))
        dur_ms = len(rates)
    else:
        if dur_ms is None:
            raise ValueError("dur_ms is required when rates is None")
        dur_ms = warm + int(dur_ms)
    if vf_hz:
        drive.append((net.local(vf_idx(R)), float(vf_hz)))
    r = net.run(float(dur_ms), trials, drive=drive, drive_bin_ms=1.0, record=rec, bin_ms=cfg.rec_bin_ms)
    b = r["binned"]  # [bins, rec, trials] spike counts
    skip = int(round(cfg.warmup_ms / cfg.rec_bin_ms))
    b = b[skip:]
    per = int(round(cfg.window_ms / cfg.rec_bin_ms))
    n_win = b.shape[0] // per
    b = b[: n_win * per]
    counts = np.stack([b[:, bounds[i]:bounds[i + 1]].sum((1, 2)) for i in range(len(names))], 1)
    win_s = cfg.window_ms / 1000.0
    rate = np.stack([b[:, bounds[i]:bounds[i + 1]].reshape(n_win, per, -1, trials).sum(1).mean((1, 2)) / win_s
                     for i in range(len(names))], 1)
    out = {"roles": names, "n_neurons": [int(len(l)) for l in locs], "counts_5ms": counts.astype(np.float32),
           "rate_win": rate.astype(np.float32), "trials": trials, "wall_s": r["wall_s"]}
    if sides is not None:  # L/R split for the steering DNs
        side = sides[net.global_idx[rec]]
        for k in TURN:
            if k not in names:
                continue
            i = names.index(k)
            seg = b[:, bounds[i]:bounds[i + 1]].reshape(n_win, per, -1, trials).sum(1).mean(2) / win_s
            s = side[bounds[i]:bounds[i + 1]]
            out.setdefault("turn_lr", {})[k] = {sd: seg[:, s == sd].mean(1) if (s == sd).any() else np.zeros(n_win)
                                               for sd in "LR"}
    pop = r["pop_binned"][skip:][: n_win * per].reshape(n_win, per, trials).sum(1).mean(1) / win_s
    out["pop_win"] = pop.astype(np.float32)
    return out


def smooth(x, cfg):
    k = max(1, int(round(cfg.smooth_ms / cfg.window_ms)))
    return uniform_filter1d(np.asarray(x, np.float64), k, axis=0, mode="nearest")


def baseline_stats(sim, cfg):
    """Mean and sd over windows of the smoothed silence run, per role and for the whole network."""
    s = smooth(sim["rate_win"], cfg)
    p = smooth(sim["pop_win"], cfg)
    # sd floor: one extra spike in one window of the role, averaged over its neurons and trials
    quantum = 1.0 / (np.array(sim["n_neurons"]) * sim["trials"] * cfg.window_ms / 1000.0)
    return {"roles": sim["roles"], "mean": s.mean(0), "sd": np.maximum(s.std(0), quantum),
            "raw_mean": sim["rate_win"].mean(0), "pop_mean": float(p.mean()),
            "pop_sd": float(max(p.std(), 1.0 / (sim["trials"] * cfg.window_ms / 1000.0))),
            "sd_floor": quantum}


# ------------------------------------------------------------------- readout --
def zscores(sim, base, cfg):
    assert sim["roles"] == list(base["roles"])
    s = smooth(sim["rate_win"], cfg)
    z = (s - np.asarray(base["mean"])) / np.asarray(base["sd"])
    return {k: z[:, i] for i, k in enumerate(sim["roles"])}


def group_score(z, keys):
    v = [z[k] for k in keys if k in z]
    return np.mean(v, 0) if v else np.zeros(len(next(iter(z.values()))))


def move_scores(z):
    out = {}
    for m, keys in MOVES.items():
        v = [z[k] for k in keys if k in z]
        if v:
            out[m] = np.max(v, 0)
    return out


def choose_moves(scores, cfg):
    """One move per window: highest score above z_move_on, with hysteresis and a minimum clip length.
    The idle pose can be left at any time."""
    names = list(scores)
    S = np.array([scores[m] for m in names])
    n = S.shape[1]
    min_w = int(round(cfg.min_clip_ms / cfg.window_ms))
    cur, start, seq = None, 0, []
    for w in range(n):
        best = int(np.argmax(S[:, w]))
        b = S[best, w]
        if cur is None:
            if b >= cfg.z_move_on:
                cur, start = best, w
        elif w - start >= min_w:
            sc = S[cur, w]
            if sc < cfg.z_move_off:
                cur, start = (best, w) if b >= cfg.z_move_on else (None, w)
            elif best != cur and b >= cfg.z_move_on and b > sc + cfg.switch_margin:
                cur, start = best, w
        seq.append("idle" if cur is None else names[cur])
    return seq


def apply_sing(seq, modes):
    """Answer-song windows override the chosen move with "sing" (design: singing = one wing out)."""
    return ["sing" if m != "quiet" else s for s, m in zip(seq, modes)]


def segments(seq, cfg, scores=None, turn_dir=None):
    out, w0 = [], 0
    win = cfg.window_ms / 1000.0
    for w in range(1, len(seq) + 1):
        if w == len(seq) or seq[w] != seq[w0]:
            m = seq[w0]
            seg = {"t0": round(w0 * win, 3), "t1": round(w * win, 3), "move": m}
            if m != "idle":
                seg["roles"] = SING_ROLES if m == "sing" else MOVES[m]
                if scores is not None and m in scores:
                    seg["peak_z"] = round(float(np.max(scores[m][w0:w])), 2)
                if m == "turn" and turn_dir is not None:
                    d = float(np.mean(turn_dir[w0:w]))
                    seg["dir"] = "L" if d > 0 else "R"
            out.append(seg)
            w0 = w
    return out


def events(z, cfg):
    """Rising edges of any role of the event above z_event (times in s), at most one per event_cooldown_ms."""
    win = cfg.window_ms / 1000.0
    out = {}
    for name, keys in EVENTS.items():
        v = [z[k] for k in keys if k in z]
        if not v:
            continue
        above = np.max(v, 0) >= cfg.z_event
        on = np.flatnonzero(above & ~np.concatenate([[False], above[:-1]]))
        kept = []
        for t in on * win:
            if not kept or t - kept[-1] >= cfg.event_cooldown_ms / 1000.0:
                kept.append(t)
        out[name] = [round(float(t), 3) for t in kept]
    return out


def autocorr_ipi(x, bin_ms, cfg, min_count=None):
    """IPI (ms) = lag of the highest autocorrelation peak within ipi_lag_ms, with parabolic refinement.
    Returns (ipi_ms or None, normalized peak height)."""
    x = np.asarray(x, np.float64)
    if min_count is not None and x.sum() < min_count:
        return None, 0.0
    x = x - x.mean()
    if not x.any():
        return None, 0.0
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / ac[0]
    lo, hi = int(np.ceil(cfg.ipi_lag_ms[0] / bin_ms)), int(np.floor(cfg.ipi_lag_ms[1] / bin_ms))
    hi = min(hi, n - 2)
    if hi <= lo:
        return None, 0.0
    seg = ac[lo:hi + 1]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]]
    if not peaks:
        return None, float(seg.max())
    i = max(peaks, key=lambda j: seg[j])
    a, b, c = seg[i - 1], seg[i], seg[i + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return float((lo + i + d) * bin_ms), float(b)


def sing_threshold(song_motor, cfg):
    """Relative rule (design): the song's top `sing_top_frac` windows, but never below z_sing_floor."""
    return max(cfg.z_sing_floor, float(np.quantile(song_motor, 1.0 - cfg.sing_top_frac)))


def song_modes(song_motor, pulse, sine, cfg):
    """quiet / pulse / sine per window. A bout starts at the sing threshold and lasts while the score stays above
    half of it (hysteresis, never below z_sing_floor); bouts shorter than min_sing_ms are dropped."""
    th = sing_threshold(song_motor, cfg)
    off = max(cfg.z_sing_floor, 0.5 * th)
    on = np.zeros(len(song_motor), bool)
    for w, s in enumerate(song_motor):
        on[w] = s >= th or (w > 0 and on[w - 1] and s >= off)
    min_w = int(round(cfg.min_sing_ms / cfg.window_ms))
    w = 0
    while w < len(on):
        if on[w]:
            e = w
            while e < len(on) and on[e]:
                e += 1
            if e - w < min_w:
                on[w:e] = False
            w = e
        else:
            w += 1
    return ["pulse" if (o and p >= q) else "sine" if o else "quiet" for o, p, q in zip(on, pulse, sine)], th


def readout(sim, base, cfg, input_env=None, base_alone=None):
    """All timeline fields that come from the model. `base` = silence with the same virtual female (the sound's
    effect); `base_alone` = silence without the virtual female, used for the dance moves and the "vs alone"
    scores (the female's + the sound's effect); None = same as `base`. `input_env` = JO-B envelope drive (1 ms)
    for the input-IPI reference."""
    z = zscores(sim, base, cfg)
    za = z if base_alone is None else zscores(sim, base_alone, cfg)
    sc = {"listen": group_score(z, LISTEN), "court": group_score(z, COURT),
          "song_motor": group_score(z, SONG_MOTOR), "pulse": group_score(z, PULSE), "sine": group_score(z, SINE)}
    sc["energy"] = (smooth(sim["pop_win"], cfg) - base["pop_mean"]) / base["pop_sd"]
    sc_alone = {"court": group_score(za, COURT), "song_motor": group_score(za, SONG_MOTOR)}
    turn_dir = None
    if "turn_lr" in sim:
        turn_dir = sum(v["L"] - v["R"] for v in sim["turn_lr"].values())
    ms = move_scores(za)
    modes, sing_th = song_modes(sc["song_motor"], sc["pulse"], sc["sine"], cfg)
    seq = apply_sing(choose_moves(ms, cfg), modes)
    # IPI from the pulse premotor population, over the windows where the model sings pulse (else all windows)
    names = sim["roles"]
    pc = sim["counts_5ms"][:, [names.index(k) for k in PULSE if k in names]].sum(1)
    per = int(round(cfg.window_ms / cfg.rec_bin_ms))
    mask = np.repeat(np.array(modes) == "pulse", per)
    used = "pulse windows" if mask.sum() >= 2 * per * 4 else "all windows"
    x = pc[mask] if used == "pulse windows" else pc
    ipi, strength = autocorr_ipi(x, cfg.rec_bin_ms, cfg, cfg.ipi_min_spikes)
    rhythm = ipi is not None and strength >= cfg.ipi_min_strength
    in_ipi, in_strength = (None, 0.0)
    if input_env is not None:
        e = np.asarray(input_env, np.float64)
        k = int(cfg.rec_bin_ms)
        e = e[: len(e) // k * k].reshape(-1, k).mean(1)
        in_ipi, in_strength = autocorr_ipi(e, cfg.rec_bin_ms, cfg)
    sm = np.asarray(sc["song_motor"])
    return {
        "z": z, "z_alone": za, "scores": sc, "scores_vs_alone": sc_alone, "move_scores": ms, "move_seq": seq,
        "moves": segments(seq, cfg, ms, turn_dir), "events": events(z, cfg), "modes": modes,
        "turn_lr": turn_dir,
        "sing_rule": {"threshold_z": round(sing_th, 3), "rule": f"top {cfg.sing_top_frac:.0%} song-motor windows "
                      f"and >= {cfg.z_sing_floor:g} z (relative, design)",
                      "fraction_above_abs_z": round(float((sm >= cfg.z_sing).mean()), 3),
                      "abs_z": cfg.z_sing, "max_song_motor_z": round(float(sm.max()), 3)},
        "ipi": {"ipi_ms": ipi if rhythm else cfg.default_ipi_ms,
                "source": "pulse premotor spike timing (" + ", ".join(PULSE) + ")" if rhythm
                else f"literature default ({cfg.default_ipi_ms:g} ms): no rhythm in the pulse premotor spikes",
                "measured_ipi_ms": ipi, "strength": strength, "computed_over": used,
                "pulse_premotor_spikes": float(pc.sum()),
                "input_envelope_ipi_ms": in_ipi, "input_envelope_strength": in_strength},
    }
