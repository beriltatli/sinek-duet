// Fast estimate of the model for a visitor's own song, computed in the browser (see flyduet/estimate.py).
// Same antenna encoder as audio.py; hearing groups and the Giant Fiber from a linear fit to the demo simulations; every
// other group replays the recorded silence run. The result has the shape of timeline.json, so the player needs no
// second code path. Rules for events, bars, moods and bubbles are those of readout.py and character.py.
"use strict";
const Estimate = (() => {
  const SEGMENT_S = 20, WIN_S = 0.05;
  const LISTEN = ["AMMC-B1 candidates", "aPN1", "vPN1", "vpoEN", "WED118"], GF = "jump: DNp01 (GF)";

  // Loudest 20 s in 1 s steps, like song.pick_segment. Returns the start in samples and the length.
  function pickSegment(x, fs) {
    const d = SEGMENT_S * fs;
    if (x.length <= d) return [0, x.length];
    const c = new Float64Array(Math.floor(x.length / fs) + 1);
    for (let s = 1; s < c.length; s++) { let e = 0; for (let i = (s - 1) * fs; i < s * fs; i++) e += x[i] * x[i]; c[s] = c[s - 1] + e; }
    let best = 0;
    for (let s = 1; s + SEGMENT_S < c.length; s++) if (c[s + SEGMENT_S] - c[s] > c[best + SEGMENT_S] - c[best]) best = s;
    return [best * fs, d];
  }

  function biquad(x, b0, b1, b2, a1, a2) {  // in place, transposed direct form II
    let z1 = 0, z2 = 0;
    for (let i = 0; i < x.length; i++) { const u = x[i], y = b0 * u + z1; z1 = b1 * u - a1 * y + z2; z2 = b2 * u - a2 * y; x[i] = y; }
    return x;
  }

  function onePole(x, tau, fs) {
    const a = Math.exp(-1000 / (tau * fs)), y = new Float64Array(x.length);
    let s = 0;
    for (let i = 0; i < x.length; i++) y[i] = s = (1 - a) * x[i] + a * s;
    return y;
  }

  // Mono samples at 44.1 kHz -> {band: rate per ms}, push and pull halves averaged (neuron gain 1).
  function encode(samples, E) {
    const fs = E.fs, n = samples.length, x = Float64Array.from(samples);
    let p = 0;
    for (const v of x) p += v * v;
    const g = p ? E.normalize_rms / Math.sqrt(p / n) : 1;
    for (let i = 0; i < n; i++) x[i] *= g;
    const [b0, b1, b2, , a1, a2] = E.antenna;
    biquad(x, b0, b1, b2, a1, a2);
    const ms = Math.floor(n * 1000 / fs), out = {};
    for (const [name, sos] of Object.entries(E.bands)) {
      const z = x.slice();
      for (const s of sos) biquad(z, s[0], s[1], s[2], s[4], s[5]);
      const parts = name === "env" ? [onePole(z.map(Math.abs), E.env_tau_ms, fs)]
        : [z.map((v) => Math.max(v, 0)), z.map((v) => Math.max(-v, 0))];
      const r = new Float64Array(ms), alpha = name === "env" ? E.env_adapt_alpha : E.adapt_alpha;
      for (const part of parts) {
        const v = onePole(part, E.lp_tau_ms, fs), slow = onePole(v, E.adapt_tau_ms, fs);
        for (let k = 0; k < ms; k++) {
          const i0 = Math.round(k * fs / 1000), i1 = Math.round((k + 1) * fs / 1000);
          let s = 0;
          for (let i = i0; i < i1; i++) s += Math.max(v[i] - alpha * slow[i], 0);
          r[k] += E.r_max * Math.tanh(s / (i1 - i0) / E.sat) / parts.length;
        }
      }
      out[name] = r;
    }
    return out;
  }

  // Tempo from the autocorrelation of the rhythm channels, 60-180 BPM, with a mild preference for 120.
  function tempo(jo) {
    const k = 10, n = Math.floor(jo.env.length / k), e = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) e[i] += jo.env[i * k + j] + jo.lf[i * k + j];
    const m = e.reduce((a, b) => a + b, 0) / n;
    let best = null, top = 0, r0 = 0;
    for (let i = 0; i < n; i++) r0 += (e[i] - m) ** 2;
    if (!r0) return null;
    for (let lag = 33; lag <= Math.min(100, n - 2); lag++) {
      let r = 0;
      for (let i = lag; i < n; i++) r += (e[i] - m) * (e[i - lag] - m);
      r *= Math.exp(-0.5 * (Math.log2(6000 / lag / 120) / 0.7) ** 2);
      if (r > top) { top = r; best = lag; }
    }
    return top / r0 > 0.1 ? Math.round(60000 / best) / 10 : null;
  }

  const smooth = (v, k) => v.map((_, i) => {  // moving average, edges repeated
    let s = 0;
    for (let j = i - (k >> 1); j < i - (k >> 1) + k; j++) s += v[Math.max(0, Math.min(v.length - 1, j))];
    return s / k;
  });
  const clip = (v) => Math.max(0, Math.min(1, v));
  const mean = (rows) => rows[0].map((_, i) => rows.reduce((s, r) => s + r[i], 0) / rows.length);

  function bars(listen, court, starts, net, ref) {
    const n = listen.length, st = new Array(n).fill(0);
    for (const t of starts) for (let w = Math.floor(t / WIN_S); w < Math.min(n, Math.floor(t / WIN_S) + 100); w++) st[w]++;
    const music = listen.map((v) => clip(v / 10)), b = {
      flirt: court.map((v) => clip(v / 5)),
      grumpy: music.map((m, i) => 0.5 * (1 - m) + 0.5 * Math.min(1, st[i] / 3)),
      music, funny: st.map((v) => Math.min(1, v / 4)),
      energy: net.map((v) => clip(Math.log1p(Math.max(0, v)) / Math.log1p(ref))) };
    for (const k in b) b[k] = smooth(b[k], 10).map(clip);
    return b;
  }

  function moods(b) {
    const c = { "muzikten-etkilenir": b.music, capkin: b.flirt, huysuz: b.grumpy, komik: b.funny };
    let cur = null, since = -40;
    return b.music.map((m, w) => {
      const want = m < 0.05 ? "muzik-varsa-gelirim" : Object.keys(c).reduce((p, k) => (c[k][w] > c[p][w] ? k : p));
      if (cur === null || (want !== cur && w - since >= 40)) { cur = want; since = w; }
      return cur;
    });
  }

  function bubbles(listen, b, starts, moves, dur) {
    const top = Math.max(...listen), top3 = Math.max(...b.music), c = [];
    if (top3 >= 0.6) c.push([1, listen.indexOf(top) * WIN_S, "Bu ritim tam bana göre!", `dinleme skoru ${top.toFixed(1)} z (tahmin)`]);
    if (top3 < 0.05) c.push([1, 0.5, "Müzik varsa gelirim…", `dinleme skoru en fazla ${top.toFixed(1)} z (tahmin)`]);
    starts.slice(0, 2).forEach((t, i) => c.push([2, t, i ? "Hıh." : "Ayy, ne oluyor?!", "Giant Fiber (DNp01) irkilmesi (tahmin)"]));
    if (top > 1) c.push([1, Math.max(0, dur - 3), "Dinledim… ama söyleyecek sözüm yok.", "modelde müzik, şarkı devresini çalıştırmıyor"]);
    if (moves[0].move === "turn") c.push([3, 0, "Prenses nerede?", "DNa02 aktif (dişinin kokusu ve görüntüsü)"]);
    const out = [];
    for (const [, t0, text, because] of c.sort((p, q) => p[0] - q[0] || p[1] - q[1])) {
      const t = Math.min(t0, Math.max(0, dur - 2.2));
      if (out.every((o) => Math.abs(t - o.t) >= 3)) out.push({ t, dur: 2.2, text, because });
    }
    return out.sort((p, q) => p.t - q.t);
  }

  // samples: mono, 44.1 kHz, the chosen segment. model: estimator.json. silence: timeline of songs/silence_vf1.
  function timeline(samples, female, model, silence, startS) {
    const jo = encode(samples, model.encoder), names = Object.keys(model.encoder.bands);
    const n = Math.min(silence.t_s.length, Math.floor(jo.env.length / 50)), side = female ? "female" : "alone";
    const X = names.map((b) => Array.from({ length: n }, (_, w) => jo[b].subarray(w * 50, w * 50 + 50).reduce((p, q) => p + q, 0) / 50));
    const driven = (r) => Array.from({ length: n }, (_, w) => {
      let s = 0;
      for (let l = 0; l < model.lags && l <= w; l++) for (let j = 0; j < names.length; j++) s += model.weights[r][l * names.length + j] * X[j][w - l];
      return s;
    });
    const rest = (v) => (female ? v.slice(0, n) : new Array(n).fill(0));
    const plus = (a, b) => a.map((v, i) => v + b[i]);
    const hz = {}, z = {};
    for (const r of Object.keys(silence.roles_hz)) {
      hz[r] = rest(silence.roles_hz[r]);
      if (model.weights[r]) hz[r] = plus(hz[r], driven(r));
      const [m, sd] = model.z[side][r];
      z[r] = smooth(hz[r], 5).map((v) => (v - m) / sd);
    }
    const cut = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, rest(v)]));
    const scores = { ...cut(silence.scores), listen: mean(LISTEN.filter((r) => z[r]).map((r) => z[r])) };
    const alone = cut(silence.roles_z_vs_alone), net = plus(rest(silence.network_spikes_per_s), driven("network"));
    alone[GF] = z[GF];
    const starts = [];
    z[GF].forEach((v, w) => {
      if (v >= 4 && !(w && z[GF][w - 1] >= 4) && (!starts.length || w * WIN_S - starts[starts.length - 1] >= 1 - 1e-9)) starts.push(+(w * WIN_S).toFixed(3));
    });
    const dur = n * WIN_S;
    const moves = female ? silence.moves.filter((m) => m.t0 < dur).map((m) => ({ ...m, t1: Math.min(m.t1, dur) })) : [{ t0: 0, t1: dur, move: "idle" }];
    const b = bars(scores.listen, female ? silence.scores_vs_alone.court.slice(0, n) : new Array(n).fill(0), starts, net, model.energy_ref[side]);
    const labels = Object.fromEntries(Object.entries(silence.character.bar_labels).map(([k, v]) => [k, { ...v, kind: "hızlı tahmin" }]));
    // He does not sing in the estimate, so the female hears silence: her recorded silence run applies as it is.
    const f = silence.female, fem = female && f && { ...f, heart: f.heart.slice(0, n), scores: Object.fromEntries(Object.entries(f.scores).map(([k, v]) => [k, v.slice(0, n)])) };
    return {
      estimate: true, window_ms: 50, t_s: silence.t_s.slice(0, n), scores, roles_hz: hz, roles_z: z, roles_z_vs_alone: alone,
      roles_n_neurons: silence.roles_n_neurons, network_spikes_per_s: net, moves, events: { startle: starts, moonwalk: [], groom: [] },
      answer: { ...silence.answer, modes: new Array(n).fill("quiet"), files: {} },
      song: { segment_start_s: startS, segment_s: dur, segment_rule: "en yüksek sesli bölüm", tempo_bpm: tempo(jo), key: null },
      model: { ...silence.model, virtual_female: { ...silence.model.virtual_female, on: female } },
      character: { bars: b, bar_labels: labels, mood: moods(b), mood_cards: silence.character.mood_cards, bubbles: bubbles(scores.listen, b, starts, moves, dur) },
      ...(fem ? { female: fem } : {}),
    };
  }
  return { pickSegment, encode, timeline, FS: 44100 };
})();
if (typeof module !== "undefined") module.exports = Estimate;
