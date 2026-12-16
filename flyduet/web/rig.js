// Cut-out rig of the fly (rig/rig.json + pieces made by flyduet.rig): one body piece, a wing on each side, three
// two-part legs on each side and the headphones (band behind the head, ear cups at its sides, along the head's
// tilt), animated in code. The female is one piece, moved with squash, sway and hops (femalePose). Which move plays comes from the timeline
// (player.js clipFor); how it looks is design, with the timing taken from the song where there is one: the dance
// bounces on the song's tempo, the singing wing trembles at the answer song's inter-pulse interval (IPI).
"use strict";

const FlyRig = (() => {
  const FAR_TINT = 0x8f88a0;  // far-side legs and wing are darker (depth)
  const BLEND_S = 0.22;       // cross-fade between two moves
  const STARTLE_S = 1.2;      // Giant Fiber escape: crouch, jump, headphones fly off and drop back
  const FLIP_S = 0.3;         // turning round (the fly flattens and flips)
  // rest pose: [upper, lower] angles (rad) of the near legs (front, middle, hind), then the far legs.
  // 0 = hanging straight down, + = the foot swings backwards (to the left when the fly faces right).
  const REST = [[-0.68, 0.72], [-0.27, 0.51], [0.55, -0.55], [-0.64, 0.46], [-0.38, 0.48], [0.52, -0.68]];
  const WING_REST = -0.75;    // wing angle (rad, + = tip up): folded back over the abdomen
  const TRIPOD = [0, 1, 0, 1, 0, 1];  // walking gait: front+hind near with middle far, and the other three

  const SHOW_PHONES = false;  // the fly wears no headphones (design choice); true brings them back
  const SHADOW_K = 0.001;     // shadow: drawn 1000x, see build()
  const OUTLINE = 0.007;      // body units: dark rim round the front legs while they are in front of the face

  const ease = (p) => p * p * (3 - 2 * p);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const TAU = Math.PI * 2;

  async function load(base = "rig/") {
    const m = await (await fetch(base + "rig.json")).json();
    const tex = {};
    for (const [k, p] of Object.entries(m.parts)) tex[k] = await PIXI.Assets.load(base + p.file);
    return build(m, tex);
  }

  function sprite(tex, info, hUnits, tint) {
    const s = new PIXI.Sprite(tex);
    s.anchor.set(info.anchor[0], info.anchor[1]);
    s.scale.set(hUnits / tex.height);
    if (tint !== undefined) s.tint = tint;
    return s;
  }

  function build(m, tex) {
    const P = m.parts, A = m.body_attach, SC = m.scale;
    const bw = P.body.aspect;  // body piece: 1 unit tall, bw wide
    const root = new PIXI.Container();   // at the ground point under the fly, scaled to stage px
    const shadow = new PIXI.Graphics();
    // drawn large and scaled down: Pixi picks the number of segments from the radius, a 0.42 one comes out angular
    shadow.beginFill(0x000000, 0.35).drawEllipse(0, 0, 420, 60).endFill();
    shadow.scale.set(SHADOW_K);
    root.addChild(shadow);
    const bodyC = new PIXI.Container();  // everything that moves with the body
    root.addChild(bodyC);
    const at = (f) => ({ x: f[0] * bw, y: f[1] });
    const far = (p) => ({ x: p.x + A.far_offset[0] * bw, y: p.y + A.far_offset[1] });

    function leg(kind, hip, tint) {
      const L = SC[kind], u = P[kind + "_upper"], l = P[kind + "_lower"];
      const uh = L * u.frac_of_leg, lh = L * l.frac_of_leg;
      const hipC = new PIXI.Container();
      hipC.position.set(hip.x, hip.y);
      const rims = [];
      const rim = (parent, t, info, hu) => {  // dark copies behind the piece, shown by pose.rim (grooming)
        if (kind !== "front_leg") return;
        const c = new PIXI.Container();
        for (let i = 0; i < 8; i++) {
          const s = sprite(t, info, hu, 0x000000);
          s.position.set(OUTLINE * Math.cos(TAU * i / 8), OUTLINE * Math.sin(TAU * i / 8));
          c.addChild(s);
        }
        c.visible = false;
        rims.push(c);
        parent.addChild(c);
      };
      rim(hipC, tex[kind + "_upper"], u, uh);
      hipC.addChild(sprite(tex[kind + "_upper"], u, uh, tint));
      const knee = new PIXI.Container();
      const k = { x: (u.knee[0] - u.anchor[0]) * uh * u.aspect, y: (u.knee[1] - u.anchor[1]) * uh };
      knee.position.set(k.x, k.y);
      rim(knee, tex[kind + "_lower"], l, lh);
      knee.addChild(sprite(tex[kind + "_lower"], l, lh, tint));
      hipC.addChild(knee);
      return { hipC, knee, hip, k, rims, foot: (1 - l.anchor[1]) * lh * 0.97 };
    }
    function wing(pos, tint) {
      const c = new PIXI.Container();
      c.position.set(pos.x, pos.y);
      const s = sprite(tex.wing, P.wing, SC.wing / P.wing.aspect, tint);
      s.scale.x *= -1;  // the piece points right (base on the left): flip it to point backwards
      c.addChild(s);
      return c;
    }

    const hips = A.legs.map(at);
    const kinds = ["front_leg", "leg", "leg"];
    const legs = [];
    const wingFar = wing(far(at(A.wing)), FAR_TINT);
    bodyC.addChild(wingFar);
    for (let i = 0; i < 3; i++) { const g = leg(kinds[i], far(hips[i]), FAR_TINT); legs[i + 3] = g; bodyC.addChild(g.hipC); }
    const HP = m.headphones;
    const jl = at(HP.joint_l), jr = at(HP.joint_r);
    const D = Math.hypot(jr.x - jl.x, jr.y - jl.y);
    const hp = { x: (jl.x + jr.x) / 2, y: (jl.y + jr.y) / 2, tilt: Math.atan2(jr.y - jl.y, jr.x - jl.x) };
    const phBack = new PIXI.Container(), phFront = new PIXI.Container();
    const bP = P.hp_band, band = new PIXI.Sprite(tex.hp_band);
    band.anchor.set(bP.anchor[0], bP.anchor[1]);
    band.scale.set(D / ((bP.ends[1] - bP.ends[0]) * tex.hp_band.width), HP.band / tex.hp_band.height);
    phBack.addChild(band);
    const k = HP.cup / P.hp_cup_l.src_h;
    for (const [side, cx] of [["l", -D / 2], ["r", D / 2]]) {
      const cp = P["hp_cup_" + side], s = new PIXI.Sprite(tex["hp_cup_" + side]);
      s.anchor.set(cp.anchor[0], cp.anchor[1]);
      s.scale.set((k * cp.src_h) / tex["hp_cup_" + side].height);
      s.position.set(cx, 0);
      phFront.addChild(s);
    }
    bodyC.addChild(phBack);
    const body = sprite(tex.body, P.body, 1);
    body.anchor.set(0, 0);
    bodyC.addChild(body);
    for (let i = 0; i < 3; i++) { const g = leg(kinds[i], hips[i], undefined); legs[i] = g; bodyC.addChild(g.hipC); }
    const wingNear = wing(at(A.wing), undefined);
    bodyC.addChild(wingNear);
    // headphones: the band goes behind the head (only the arch above the crown shows), the cups in front; both
    // containers share one transform (worn, or flying off on the startle)
    bodyC.addChild(phFront);
    // the body turns round the middle hip
    const pivot = hips[1];
    bodyC.pivot.set(pivot.x, pivot.y);
    const R = { m, root, bodyC, shadow, legs, wingNear, wingFar, phones: [phBack, phFront], hp, pivot,
                head: at(A.head), bw, blend: null, last: null, height: 0, farFront: false,
                female: P.female ? { tex: tex.female, anchor: P.female.anchor } : null };
    // ground to the top of the head band in the rest pose, in units (the player sizes the fly with it)
    const phTop = Math.min(jl.y, jr.y) - HP.band;
    R.height = pivot.y - Math.min(0, phTop) + groundOffset(R, restPose());
    return R;
  }

  // ------------------------------------------------------------------ poses --
  function restPose() {
    return { rot: 0, sq: 1, lift: 0, dx: 0, legs: REST.map((l) => l.slice()), plant: true,
             wN: WING_REST, wF: WING_REST + 0.1, wA: 1, wS: 1, phX: 0, phY: 0, phR: 0, phA: 1, rim: 0 };
  }

  function lerpPose(a, b, f) {
    const o = {};
    for (const k of Object.keys(b)) {
      if (k === "legs") o.legs = b.legs.map((l, i) => [a.legs[i][0] + (l[0] - a.legs[i][0]) * f,
                                                     a.legs[i][1] + (l[1] - a.legs[i][1]) * f]);
      else if (typeof b[k] === "number") o[k] = a[k] + (b[k] - a[k]) * f;
      else o[k] = f < 0.5 ? a[k] : b[k];
    }
    return o;
  }

  // name: clip name from player.js; u: seconds since the clip started; t: song time; c: timeline context
  function pose(name, u, t, c) {
    const p = restPose();
    const breathe = Math.sin(TAU * 0.4 * t);
    p.sq = 1 + 0.012 * breathe;
    if (name === "walk" || name === "moonwalk" || name === "turn") {
      // tripod gait; moonwalk runs the step cycle backwards, so the feet slide forward while the fly glides back
      const f = name === "turn" ? 3.2 : 2.4, dir = name === "moonwalk" ? -1 : 1;
      for (let i = 0; i < 6; i++) {
        const ph = dir * TAU * f * u + (TRIPOD[i] ? Math.PI : 0);
        const swing = name === "turn" ? 0.18 : 0.28;
        const up = Math.max(0, -Math.cos(ph) * dir);  // the leg moving forward is lifted
        p.legs[i][0] += swing * Math.sin(ph);
        p.legs[i][1] += (i % 3 === 2 ? -0.4 : 0.4) * up;
      }
      p.lift = 0.012 * Math.abs(Math.sin(TAU * f * u));
      p.rot = name === "moonwalk" ? -0.06 : 0.03;
      p.wN = WING_REST + 0.06 * Math.sin(TAU * f * u);
    } else if (name === "dance") {
      // bounce on the song's beat (tempo from the signal processing), sway every other beat
      const b = t * (c.bpm || 120) / 60, amp = 0.5 + c.music;
      const hop = Math.abs(Math.sin(Math.PI * b));
      p.lift = 0.035 * hop * amp;
      p.sq = 1 - 0.05 * (1 - hop) * amp;
      p.rot = 0.07 * Math.sin(Math.PI * b) * amp;
      for (let i = 0; i < 6; i++) {
        const on = Math.max(0, Math.sin(Math.PI * b + (TRIPOD[i] ? Math.PI : 0)));
        p.legs[i][0] += 0.25 * on * (i % 3 === 0 ? -1 : 1);
        p.legs[i][1] += 0.3 * on * (i % 3 === 2 ? -1 : 1);
      }
      p.legs[0] = [-1.1 - 0.4 * hop, 0.2];      // front leg waves to the beat
      p.wN = WING_REST + 0.35 * Math.max(0, Math.sin(TAU * b));
      p.wF = p.wN + 0.1;
      p.phR = 0.05 * Math.sin(Math.PI * b);
    } else if (name === "groom") {
      // both front legs up to the head, rubbing
      const r = Math.sin(TAU * 4 * u);
      p.legs[0] = [-2.05 + 0.2 * r, -1.55 + 0.4 * r];
      p.legs[3] = [-1.95 - 0.2 * r, -1.65 - 0.4 * r];
      p.rot = -0.05;
      p.rim = 1;
      p.plant = true;
    } else if (name === "fly") {
      const a = ease(clamp(u / 0.6, 0, 1));
      p.lift = 0.28 * a + 0.02 * Math.sin(TAU * 1.5 * t);
      p.plant = false;
      const flap = Math.sin(TAU * 13 * t);
      p.wN = 0.35 + 0.85 * flap;
      p.wF = 0.45 + 0.85 * flap;
      p.wA = 0.8;
      p.rot = -0.08 * a;
      for (let i = 0; i < 6; i++) {
        p.legs[i][0] = REST[i][0] * 0.35 + 0.35 + 0.05 * Math.sin(TAU * 0.8 * t + i);
        p.legs[i][1] = 0.25;
      }
    } else if (name === "startle") {
      Object.assign(p, startle(u));
    } else if (name === "tired") {
      const slow = Math.sin(TAU * 0.25 * t);
      p.sq = 0.96 + 0.015 * slow;
      p.rot = 0.09;
      p.legs = REST.map(([a, b], i) => [a * 1.7 + (i % 3 === 1 ? 0.35 : 0), b * 1.9 + (i % 3 === 1 ? -0.5 : 0)]);
      p.wN = WING_REST - 0.25;
      p.wF = p.wN + 0.1;
    } else {  // idle / listen without music: weight shifts now and then
      const shift = Math.sin(TAU * 0.13 * t);
      p.rot = 0.015 * shift;
      p.legs[0][0] += 0.12 * Math.max(0, Math.sin(TAU * 0.21 * t));
    }
    if (c.singing || name === "sing") Object.assign(p, sing(p, u, t, c));
    return p;
  }

  function sing(p, u, t, c) {
    // courtship song: ONE wing out to the side, trembling. Pulse song: in trains, at the answer's IPI; sine song:
    // a steady hum. (The real wing vibrates at ~160-170 Hz; the tremble here is slowed down to be visible.)
    const pulse = c.mode !== "sine";
    const hz = pulse ? Math.min(30, 1000 / (c.ipi || 35)) : 24;
    const train = pulse ? (Math.sin(TAU * 1.3 * u) > -0.3 ? 1 : 0.15) : 0.6;
    const out = ease(clamp(u / 0.25, 0, 1));
    return { wN: WING_REST + (1.35 - WING_REST) * out + 0.12 * train * Math.sin(TAU * hz * t) * out,
             wS: 1 - 0.25 * out, rot: p.rot - 0.04 * out };
  }

  function startle(u) {
    // Giant Fiber escape (design of the shape, the event is measured): crouch, jump with flared wings and
    // stretched legs, headphones fly up and out, land, headphones drop back onto the head
    const o = { legs: REST.map((l) => l.slice()), plant: true, phX: 0, phY: 0, phR: 0, phA: 1 };
    if (u < 0.1) {
      const k = u / 0.1;
      o.sq = 1 - 0.12 * k;
      o.legs = REST.map(([a, b]) => [a * (1 + 0.6 * k), b * (1 + 0.8 * k)]);
    } else if (u < 0.6) {
      const k = (u - 0.1) / 0.5;
      o.lift = 0.32 * Math.sin(Math.PI * k);
      o.sq = 1 + 0.08 * Math.sin(Math.PI * k);
      o.plant = false;
      o.legs = REST.map(([a], i) => [a * 0.3 + (i % 3) * 0.15, 0.05]);
      o.wN = 0.9 + 0.3 * Math.sin(TAU * 11 * u);
      o.wF = o.wN + 0.15;
      o.rot = -0.12 * Math.sin(Math.PI * k);
    } else if (u < 0.75) {
      o.sq = 1 - 0.12 * Math.sin(Math.PI * (u - 0.6) / 0.15);
    } else {
      o.rot = 0.04 * Math.sin(TAU * 7 * u) * (1 - (u - 0.75) / 0.45);
    }
    if (u >= 0.06 && u < 0.7) {         // headphones: up, back and spinning, out of the picture
      const k = (u - 0.06) / 0.64;
      o.phX = -0.9 * k; o.phY = -3.2 * k + 0.6 * k * k; o.phR = -7 * k;
    } else if (u >= 0.7 && u < 1.1) {   // ... and falling back from above
      const k = (u - 0.7) / 0.4;
      o.phY = -2.6 * (1 - k) * (1 - k); o.phR = 0.6 * (1 - k);
    } else if (u >= 1.1) {
      o.phY = -0.04 * Math.sin(Math.PI * clamp((u - 1.1) / 0.1, 0, 1));
    }
    return o;
  }

  // --------------------------------------------------------------- applying --
  function feet(R, p) {
    // foot positions in body units (before the body's own rotation is undone), for the ground contact
    return R.legs.map((g, i) => {
      const [a, b] = p.legs[i];
      const kx = g.hip.x + g.k.x * Math.cos(a) - g.k.y * Math.sin(a);
      const ky = g.hip.y + g.k.x * Math.sin(a) + g.k.y * Math.cos(a);
      return { x: kx - g.foot * Math.sin(a + b), y: ky + g.foot * Math.cos(a + b) };
    });
  }

  function groundOffset(R, p) {
    // how far below the pivot the lowest foot is, with the body rotation and squash applied
    let lo = 0;
    for (const f of feet(R, p)) {
      const x = f.x - R.pivot.x, y = (f.y - R.pivot.y) * p.sq;
      lo = Math.max(lo, x * Math.sin(p.rot) + y * Math.cos(p.rot));
    }
    return lo;
  }

  // clip: {name, t0}; t: song time; c: context; x, y: ground point (stage px); scale: stage px per unit;
  // flip: -1..1 facing (passes through 0 while turning)
  function draw(R, clip, t, c, x, y, scale, flip) {
    const u = t - clip.t0;
    let target = pose(clip.name, u, t, c);
    const key = clip.name + "@" + clip.t0;
    if (!R.blend || R.blend.key !== key || t < R.blend.ts) {
      R.blend = { key, ts: t, from: R.last || target, dur: clip.name === "startle" ? 0.06 : BLEND_S };
    }
    const f = ease(clamp((t - R.blend.ts) / R.blend.dur, 0, 1));
    const p = f < 1 ? lerpPose(R.blend.from, target, f) : target;
    R.last = p;

    R.root.position.set(x, y);
    R.root.scale.set(scale * flip, scale);
    const g0 = groundOffset(R, { ...p, legs: p.plant ? p.legs : REST });
    R.bodyC.position.set(0, -g0 - p.lift);
    R.bodyC.rotation = p.rot;
    R.bodyC.scale.set(1 / Math.sqrt(p.sq), p.sq);
    R.legs.forEach((g, i) => { g.hipC.rotation = p.legs[i][0]; g.knee.rotation = p.legs[i][1]; });
    for (const g of R.legs) for (const c of g.rims) { c.visible = p.rim > 0.02; c.alpha = p.rim; }
    // grooming: the far front leg comes round in front of the face too (otherwise it stays hidden behind the head)
    const ff = R.legs[3].hipC, front = p.rim > 0.5;
    if (front !== R.farFront) {
      R.bodyC.setChildIndex(ff, front ? R.bodyC.getChildIndex(R.legs[0].hipC) - 1 : 1);
      R.farFront = front;
    }
    R.wingNear.rotation = p.wN; R.wingNear.scale.x = p.wS; R.wingNear.alpha = p.wA;
    R.wingFar.rotation = p.wF; R.wingFar.alpha = p.wA;
    for (const ph of R.phones) {
      ph.visible = SHOW_PHONES;
      ph.position.set(R.hp.x + p.phX, R.hp.y + p.phY);
      ph.rotation = R.hp.tilt + p.phR; ph.alpha = p.phA;
    }
    const s = 1 / (1 + 2.5 * p.lift);
    R.shadow.scale.set(s * SHADOW_K);
    R.shadow.alpha = s;
    R.shadow.x = 0.05;
  }

  // ------------------------------------------------------------------ female --
  // c: {t: song time, bpm, heart: 0..1 (her meter), singing, fin: seconds since the song ended or null, decision}.
  // Returns offsets in her heights (dx, dy), lean (top of her moves +x by lean heights), squash (sx, sy), mirror
  // (-1..1, she faces the male at 1) and alpha. Design: listening sway, accept = happy hops toward him, reject =
  // a "no" shake, turning round and hopping away.
  function femalePose(c) {
    const o = { dx: 0, dy: 0, lean: 0, sx: 1, sy: 1, rot: 0, mirror: 1, alpha: 1 };
    const br = Math.sin(TAU * 0.35 * c.t);
    o.sy = 1 + 0.012 * br; o.sx = 1 - 0.008 * br;
    const land = (k) => { const q = Math.pow(1 - k, 4); o.sy *= 1 - 0.08 * q; o.sx *= 1 + 0.06 * q; };
    if (c.fin === null || c.fin === undefined) {
      const b = c.t * (c.bpm || 100) / 60, amp = 0.3 + 0.7 * (c.heart || 0);
      o.lean = 0.035 * amp * Math.sin(Math.PI * b);
      if (c.singing) { const k = Math.abs(Math.sin(Math.PI * b)); o.sy *= 1 + 0.025 * amp * k; o.sx *= 1 - 0.015 * amp * k; }
      return o;
    }
    const f = c.fin;
    if (c.decision === "accept") {
      if (f < 2.4) {
        const k = Math.abs(Math.sin(Math.PI * 2.5 * f));
        o.dy = -0.1 * k; land(k);
        o.dx = -0.15 * ease(f / 2.4);
        o.rot = -0.06 * Math.sin(Math.PI * 2.5 * f);
      } else {
        o.dx = -0.15;
        o.lean = -0.05 - 0.015 * Math.sin(TAU * 0.8 * f);
      }
      return o;
    }
    if (f < 0.9) {                       // "no": quick shake, dying out
      o.lean = 0.05 * Math.sin(TAU * 4 * f) * (1 - f / 0.9);
      o.rot = 0.04 * Math.sin(TAU * 4 * f + 1) * (1 - f / 0.9);
    } else if (f < 1.2) {                // turning round
      o.mirror = Math.cos(Math.PI * ease((f - 0.9) / 0.3));
    } else {                             // hopping away
      const g = f - 1.2, k = Math.abs(Math.sin(TAU * 1.6 * g));
      o.mirror = -1;
      o.dx = 0.9 * g; o.dy = -0.05 * k; land(k);
      o.rot = 0.05 * Math.sin(TAU * 1.6 * g);
      o.alpha = clamp(1 - (g - 0.8) / 1.5, 0, 1);
    }
    return o;
  }

  return { load, draw, femalePose, STARTLE_S, FLIP_S };
})();
