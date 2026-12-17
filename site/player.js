// Sinek Düeti player: reads timeline.json (made by flyduet.song.score_song) and animates the fly while the song
// plays. The animation clock is the Web Audio clock, so picture and sound cannot drift apart. The fly is the
// cut-out rig of rig.js when rig/ is there (?sprites=1 forces the older sprite-atlas frames).
"use strict";

const BAR_ORDER = ["flirt", "grumpy", "music", "funny", "energy"];
const PIPS = 7;
const MOVE_TR = {
  idle: "bekleme", listen: "dinliyor", walk: "ileri yürüyüş", turn: "dönüş", sing: "tek kanat şarkı",
  groom: "saç düzeltme", fly: "uçarak gelme", moonwalk: "moonwalk", startle: "irkilip zıplama",
  tired: "yorgun", beat: "ritme uyup dans",
};
const SPEED = 0.12;          // walk / moonwalk speed, stage widths per second (design)
const LISTEN_DANCE = 0.3;    // "Müzik Hissi" above this: the idle fly grooves (design)
const BEAT_GAP_S = 3.5;      // startles closer than this follow a steady beat: only the first is shown, then he dances (design)
const DANCE_MIN_S = 0.8;     // shorter breaks in that dance are bridged
const TIRED = 0.12;          // "Yaşam Enerjisi" below this: tired pose (design)
const FINALE_S = 4.5;        // the female's verdict scene after the song (design)
const HEARTS = 5;            // heart meter pips above the female (design)
const FEM_X = 0.85, FEM_H = 0.44;  // the female (rig): x as a fraction of the stage width, height of the stage

const $ = (id) => document.getElementById(id);
const S = { songs: [], tl: null, sheet: null, female: null, ctx: null, buf: {}, src: [], t0: 0, pos: 0,
            playing: false, entry: null, xs: null, face: null, brain: null, brainImg: null, scoresBg: null,
            fem: null };

// ------------------------------------------------------------------ loading --
async function getJSON(u) { const r = await fetch(u); if (!r.ok) throw new Error(u + " " + r.status); return r.json(); }

async function boot() {
  status("Yükleniyor…");
  try { S.songs = await getJSON("songs/index.json"); } catch (e) { status("songs/index.json bulunamadı"); return; }
  const sel = $("song");
  for (const s of S.songs) sel.add(new Option(s.title, s.id));
  const want = new URLSearchParams(location.search).get("song");
  if (want && S.songs.some((s) => s.id === want)) sel.value = want;
  sel.onchange = () => loadSong(sel.value);
  $("answer").onchange = () => { if (S.playing) { pause(); play(); } };
  $("play").onclick = () => (S.playing ? pause() : play());
  $("science").onchange = (e) => {
    document.body.classList.toggle("sci", e.target.checked);
    $("science-panel").classList.toggle("hidden", !e.target.checked);
  };
  $("own-file").onchange = ownFile;
  initUpload();
  await initStage();
  try {
    S.brain = await getJSON("brainmap.json");
    S.brainImg = await loadImg(S.brain.image);
  } catch (e) { $("brain-note").textContent = "Beyin haritası bulunamadı."; }
  await loadSong(sel.value);
}

function loadImg(u) {
  return new Promise((ok, bad) => { const i = new Image(); i.onload = () => ok(i); i.onerror = bad; i.src = u; });
}

async function decode(u) {
  const r = await fetch(u);
  if (!r.ok) throw new Error(u);
  return S.ctx.decodeAudioData(await r.arrayBuffer());
}

async function loadSong(id) {
  pause(); S.pos = 0; S.ready = false;
  S.entry = S.songs.find((s) => s.id === id);
  status("Zaman çizelgesi yükleniyor…");
  const mine = S.entry.mine;  // a song added on this page
  S.tl = mine ? mine.tl : await getJSON(`songs/${id}/timeline.json`);
  S.ctx = S.ctx || new (window.AudioContext || window.webkitAudioContext)();
  S.buf = { answers: {} };
  for (const [k, f] of Object.entries(S.tl.answer.files)) {
    try { S.buf.answers[k] = await decode(`songs/${id}/${f}`); } catch (e) { /* optional */ }
  }
  $("own").classList.add("hidden");
  if (mine) {
    S.buf.song = mine.buffer;
    S.buf.offset = S.tl.song.segment_start_s;
  } else if (S.entry.audio) {
    S.buf.song = await decode(`songs/${id}/${S.entry.audio}`);
    S.buf.offset = S.entry.audio_offset_s || 0;
  } else {
    S.buf.song = null;
    $("own").classList.remove("hidden");
  }
  prepare();
  S.ready = true;
  S.brainAt = -1;
  $("estimate-note").classList.toggle("hidden", !S.tl.estimate);
  $("sci-tables").classList.toggle("hidden", !!S.tl.estimate);
  $("play").disabled = !S.buf.song;
  status(S.buf.song ? "Hazır." : "Şarkı dosyanı seç.");
  if (S.app) render(0);
}

async function ownFile(e) {
  const f = e.target.files[0];
  if (!f) return;
  const data = await f.arrayBuffer();
  if (crypto.subtle && S.tl.song.sha256) {
    const h = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", data)))
      .map((b) => b.toString(16).padStart(2, "0")).join("");
    if (h !== S.tl.song.sha256) { status("Bu dosya, çizelgesi yapılan şarkı değil (özet tutmuyor)."); return; }
  }
  S.buf.song = await S.ctx.decodeAudioData(data);
  S.buf.offset = S.tl.song.segment_start_s;
  $("play").disabled = false;
  status("Hazır.");
}

// ---------------------------------------------------------------- add a song --
// The song is read and analysed in this browser (estimate.js); nothing is uploaded. Choosing a timeline.json of the
// Colab notebook together with its song plays the full simulation instead of the estimate.
async function initUpload() {
  try {
    S.model = await getJSON("estimator.json");
    S.silence = await getJSON("songs/silence_vf1/timeline.json");
  } catch (e) { return; }  // package without the estimator: the demo songs still play
  $("add").classList.remove("hidden");
  $("add-file").onchange = (e) => { addFiles([...e.target.files]); e.target.value = ""; };
  $("add-female").onchange = () => { if (S.entry && S.entry.mine && S.tl.estimate) addEstimate(S.entry); };
  const stage = document.querySelector(".stage-wrap");
  for (const k of ["dragover", "dragleave", "drop"]) stage.addEventListener(k, (e) => {
    e.preventDefault();
    stage.classList.toggle("drop", k === "dragover");
    if (k === "drop") addFiles([...e.dataTransfer.files]);
  });
}

async function addFiles(files) {
  const json = files.find((f) => /\.json$/i.test(f.name)), song = files.find((f) => f !== json);
  if (!song) { status(json ? "timeline.json ile birlikte şarkı dosyasını da seç." : ""); return; }
  pause();
  status("Şarkı okunuyor…");
  S.ctx = S.ctx || new (window.AudioContext || window.webkitAudioContext)();
  const data = await song.arrayBuffer();
  let buffer;
  try { buffer = await S.ctx.decodeAudioData(data.slice(0)); } catch (e) { status("Bu dosya açılamadı. MP3, WAV veya M4A dene."); return; }
  if (buffer.duration < 3) { status("Şarkı çok kısa: en az 3 saniye olmalı."); return; }
  const entry = { id: "mine-" + Date.now(), title: "🎵 " + song.name.replace(/\.[^.]+$/, ""), mine: { buffer, tl: null } };
  if (json) {
    const text = await json.text();
    let tl = null;
    try { tl = JSON.parse(text); } catch (e) { /* reported below */ }
    if (!tl || !tl.t_s || !tl.character || !tl.roles_hz || /</.test(text)) { status("Bu dosya, not defterinin ürettiği timeline.json değil."); return; }
    if (await sha256(data) !== tl.song.sha256) { status("timeline.json bu şarkıya ait değil."); return; }
    tl.answer.files = {};  // the answer songs stay in Colab
    entry.mine.tl = tl;
    await showMine(entry);
  } else await addEstimate(entry);
}

async function addEstimate(entry) {
  pause();
  status("Sinek şarkını dinliyor…");
  await new Promise((ok) => setTimeout(ok, 30));  // let the message appear
  const b = entry.mine.buffer, fs = b.sampleRate, x = new Float32Array(b.length);
  for (let c = 0; c < b.numberOfChannels; c++) b.getChannelData(c).forEach((v, i) => { x[i] += v / b.numberOfChannels; });
  const [at, len] = Estimate.pickSegment(x, fs);
  const off = new OfflineAudioContext(1, Math.floor(len / fs * Estimate.FS), Estimate.FS);
  const seg = off.createBuffer(1, len, fs), src = off.createBufferSource();
  seg.copyToChannel(x.subarray(at, at + len), 0);
  src.buffer = seg; src.connect(off.destination); src.start();
  const samples = (await off.startRendering()).getChannelData(0);
  entry.mine.tl = Estimate.timeline(samples, $("add-female").checked, S.model, S.silence, at / fs);
  await showMine(entry);
}

async function showMine(entry) {
  if (!S.songs.includes(entry)) { S.songs.push(entry); $("song").add(new Option(entry.title, entry.id)); }
  $("song").value = entry.id;
  await loadSong(entry.id);
  status("Hazır: ▶ Çal'a bas.");
}

async function sha256(data) {
  if (!crypto.subtle) return null;
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", data))].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// ------------------------------------------------------------------- audio --
function play() {
  if (!S.buf.song) return;
  S.ctx.resume();
  const dur = songDur();
  if (S.pos >= dur - 0.05) S.pos = 0;
  const at = S.ctx.currentTime + 0.08;
  const song = S.ctx.createBufferSource();
  song.buffer = S.buf.song;
  song.connect(S.ctx.destination);
  song.start(at, S.buf.offset + S.pos, dur - S.pos);
  S.src = [song];
  const kind = $("answer").value;
  if (kind && S.buf.answers[kind]) {
    const a = S.ctx.createBufferSource();
    const g = S.ctx.createGain();
    g.gain.value = 0.8;
    a.buffer = S.buf.answers[kind];
    a.connect(g).connect(S.ctx.destination);
    a.start(at, S.pos);
    S.src.push(a);
  }
  song.onended = () => { if (S.playing && !S.fem && now() >= dur - 0.1) { pause(); S.pos = 0; } };
  S.t0 = at - S.pos;
  S.playing = true;
  $("play").textContent = "⏸ Durdur";
}

function songDur() { return S.tl.t_s.length * S.tl.window_ms / 1000; }

function pause() {
  if (S.playing) S.pos = now();
  for (const s of S.src) { try { s.stop(); } catch (e) { /* already stopped */ } }
  S.src = [];
  S.playing = false;
  $("play").textContent = "▶ Çal";
}

function now() { return S.playing ? Math.max(0, S.ctx.currentTime - S.t0) : S.pos; }

// ---------------------------------------------------------- precomputation --
function prepare() {
  const tl = S.tl, n = tl.t_s.length, win = tl.window_ms / 1000;
  S.moveAt = new Array(n).fill("idle");
  S.dirAt = new Array(n).fill(null);
  for (const m of tl.moves) {
    for (let w = Math.round(m.t0 / win); w < Math.round(m.t1 / win) && w < n; w++) {
      S.moveAt[w] = m.move; S.dirAt[w] = m.dir || null;
    }
  }
  // Loud regular beats fire the Giant Fiber again and again. Showing every startle would hide all other moves, so
  // only the first one of a run is shown; during the run he dances while the music bar is up (also instead of
  // "turn", which the virtual female causes in silence too). The events, bars and scores keep every startle.
  const ev = tl.events.startle || [];
  S.startles = ev.filter((e, i) => !i || e - ev[i - 1] > BEAT_GAP_S);
  S.beatDance = new Array(n).fill(false);
  for (let i = 1; i < ev.length; i++) {
    if (ev[i] - ev[i - 1] > BEAT_GAP_S) continue;
    const end = i === ev.length - 1 || ev[i + 1] - ev[i] > BEAT_GAP_S ? ev[i] + 1.5 * (ev[i] - ev[i - 1]) : ev[i];
    for (let w = Math.floor(ev[i - 1] / win); w < Math.min(n, Math.ceil(end / win)); w++) {
      S.beatDance[w] = tl.character.bars.music[w] > LISTEN_DANCE;
    }
  }
  const gap = Math.round(DANCE_MIN_S / win);
  for (let w = 1, off = 0; w < n; w++) {
    if (!S.beatDance[w]) { if (S.beatDance[w - 1]) off = w; continue; }
    if (off && !S.beatDance[w - 1] && w - off < gap) S.beatDance.fill(true, off, w);
  }
  for (let w = 0; w < n; w++) if (S.beatDance[w] && ["turn", "idle"].includes(S.moveAt[w])) S.moveAt[w] = "beat";
  // facing and x position, integrated window by window (design: walk forward, moonwalk backward, bounce)
  S.xs = new Float32Array(n); S.face = new Int8Array(n);
  S.faceT = new Float32Array(n).fill(-1);  // when the current facing began (-1: from the start, no flip shown)
  let x = 0, face = 1, faceT = -1;
  for (let w = 0; w < n; w++) {
    if (S.moveAt[w] === "turn" && S.dirAt[w]) face = S.dirAt[w] === "L" ? -1 : 1;
    const v = S.moveAt[w] === "walk" ? face : S.moveAt[w] === "moonwalk" ? -face : 0;
    x += v * SPEED * win;
    if (x > 0.28 || x < -0.28) { x = Math.max(-0.28, Math.min(0.28, x)); face = -face; }
    if (w && face !== S.face[w - 1]) faceT = w * win;
    S.xs[w] = x; S.face[w] = face; S.faceT[w] = faceT;
  }
  buildBars();
  buildTable();
  drawScoresBg();
  const vf = tl.model.virtual_female;
  S.fem = tl.female || null;
  if (S.femaleSprite) S.femaleSprite.visible = !!vf.on || !!S.fem;
  if (S.femaleLabel) S.femaleLabel.text = S.fem ? (vf.on ? "sanal dişi + dişi jüri" : "dişi jüri") : "sanal dişi";
  $("jury-note").classList.toggle("hidden", !S.fem);
  buildJury();
  $("sci-model").textContent = tl.estimate ? `Hızlı tahmin. Bölüm: ${tl.song.segment_start_s.toFixed(0)}. saniyeden ` +
    `${tl.song.segment_s.toFixed(0)} s (en yüksek sesli). Tempo ${tl.song.tempo_bpm ?? "?"} BPM (sinyal işleme).` :
    `Model: ${tl.model.connectome}, ön ayar ${tl.model.preset}, dt ${tl.model.dt_ms} ms, ${tl.model.trials} deneme, ` +
    `tohum ${tl.model.seed}. Sanal dişi: ${vf.on ? "açık, " + vf.rate_hz + " Hz (" + vf.inputs.join(", ") + ")" : "kapalı"}. ` +
    `Karşılaştırma: ${tl.model.baseline}. Bölüm: ${tl.song.segment_start_s} s'den ${tl.song.segment_s} s ` +
    `(${tl.song.segment_rule}). Tempo ${tl.song.tempo_bpm ?? "?"} BPM, ton ${tl.song.key ?? "?"} (sinyal işleme, model değil).`;
}

function buildBars() {
  const c = S.tl.character, box = $("bars");
  box.innerHTML = "";
  for (const k of BAR_ORDER) {
    const lab = c.bar_labels[k];
    const d = document.createElement("div");
    d.className = "bar " + k;
    const kind = lab.kind === "ölçülen" ? "m" : "d";
    d.innerHTML = `<div class="lab"><span>${lab.label}</span><span class="kind ${kind}">${lab.kind}</span></div>` +
      `<div class="pips">${"<i class='pip'></i>".repeat(PIPS)}</div><div class="src">${lab.source}</div>`;
    box.appendChild(d);
  }
}

function buildTable() {
  const tl = S.tl, c = tl.character, rows = [];
  for (const k of BAR_ORDER) {
    const l = c.bar_labels[k];
    rows.push([`Çubuk: ${l.label}`, l.source, l.kind]);
  }
  rows.push(["Dans hareketi", "İnen nöronların z-skoru (dişisiz sessizliğe göre); eşik, histerezis, 600 ms klip",
             "nöron aktivitesi ölçülen (model), seçim kuralı tasarım"]);
  rows.push(["İrkilip zıplama", "Giant Fiber (DNp01) z ≥ 4, 1 s bekleme; düzenli vuruşlarda yalnızca ilki gösterilir",
             "olay ölçülen (model), gösterim kuralı tasarım"]);
  rows.push(["Ritme uyup dans", "düzenli vuruş sürerken ve Müzik Hissi yüksekken; tempo şarkının sinyal işlemesinden", "tasarım"]);
  const sr = tl.answer.sing_rule;
  rows.push(["Cevap şarkısı: ne zaman, pulse mu sine mı",
             `şarkı motoru skorunun en yüksek %25'lik pencereleri ve en az 1 z (bu şarkıda eşik ${sr.threshold_z} z, ` +
             `en yüksek ${sr.max_song_motor_z} z); pulse: dPR1/vPR6, sine: TN1a`,
             "eşik tasarım, devre aktivitesi ölçülen (model)"]);
  const measured = tl.answer.ipi.measured_ipi_ms && tl.answer.ipi.strength >= 0.1;
  rows.push(["Cevap şarkısı: ritim (IPI)", measured ? "pulse ön-motor nöronlarının (dPR1, vPR6) spike ritmi"
             : "modelde ritim bulunamadı; literatür değeri 35 ms", measured ? "ölçülen (model)" : "literatür"]);
  rows.push(["Cevap şarkısı: ses dalgası", "sentetik 170 Hz pulse, 160 Hz sine; beatbox müzikalleştirilmiş", "tasarım"]);
  rows.push(["Ruh hâli kartı, konuşma balonları", "çubuklardan ve olaylardan kurallarla", "tasarım"]);
  rows.push(["Karakterin görüntüsü", "yapay zekâyla üretilmiş çizimler", "tasarım"]);
  rows.push(["Tempo ve ton", "şarkının sinyal işlemesi", "model değil"]);
  if (tl.female) {
    const v = tl.female.verdict;
    rows.push(["Dişinin kalpleri (♥)", "FlyWire 783 dişi beyni erkeğin cevap şarkısını dinliyor: vpoEN, pC1a-e, " +
               "vpoDN z (sessizliğe göre)", "ölçülen (model), kalp ölçeği tasarım"]);
    rows.push(["Dişinin kararı", `${v.rule} · bu şarkıda: ${v.because}`, "kural tasarım, skor ölçülen (model)"]);
    rows.push(["Dişinin kabulünün kapsamı", tl.female.model.scope, "sınır"]);
  }
  $("sci-table").innerHTML = rows.map(([a, b, k]) =>
    `<tr><td>${a}</td><td>${b}</td><td class="${/ölçülen|literatür/.test(k) ? "m" : "d"}">${k}</td></tr>`).join("");
}

function buildJury() {
  const box = $("sci-jury"), tl = S.tl, f = tl.female;
  if (!f) { box.innerHTML = ""; return; }
  const m = (a) => a.reduce((x, y) => x + y, 0) / a.length, mx = (a) => Math.max(...a);
  const r = (a) => `${m(a).toFixed(1)} / ${mx(a).toFixed(1)}`;
  const DEC = { accept: "kabul ♥", reject: "ret" };
  box.innerHTML =
    "<tr><th></th><th>Erkek (MaleCNS)</th><th>Dişi (FlyWire 783)</th></tr>" +
    `<tr><td>Dinledi</td><td>şarkının kendisi</td><td>erkeğin cevap şarkısı</td></tr>` +
    `<tr><td>Dinleme skoru (ort / en yüksek z)</td><td>${r(tl.scores.listen)}</td><td>${r(f.scores.listen)}</td></tr>` +
    `<tr><td>Kur / alıcılık (ort / en yüksek z)</td><td>${r(tl.scores.court)}</td><td>${r(f.scores.receptivity)}</td></tr>` +
    `<tr><td>Çıkış</td><td>şarkı motoru en fazla ${tl.answer.sing_rule.max_song_motor_z} z</td>` +
    `<td>vpoDN en fazla ${mx(f.scores.vpoDN).toFixed(1)} z</td></tr>` +
    `<tr><td>Sonuç</td><td>${tl.answer.fraction.quiet >= 0.99 ? "şarkı söylemedi" : "şarkı söyledi"}</td>` +
    `<td>${DEC[f.verdict.decision]}</td></tr>`;
}

// ------------------------------------------------------------------- stage --
async function initStage() {
  const el = $("stage");
  S.app = new PIXI.Application({ resizeTo: el, backgroundAlpha: 0, antialias: true });
  el.appendChild(S.app.view);
  S.bg = new PIXI.Graphics();
  S.app.stage.addChild(S.bg);
  PIXI.Assets.setPreferences({ preferWorkers: false });  // workers are blocked on some hosts
  if (!new URLSearchParams(location.search).has("sprites")) {
    try { S.rig = await FlyRig.load("rig/"); } catch (e) { console.warn("rig not loaded, using the sprite atlas", e); }
  }
  if (!S.rig) {  // older look: frames of the sprite atlas
    try { S.sheet = await PIXI.Assets.load("sprites/atlas.json"); } catch (e) { status("Sprite atlası bulunamadı."); }
  }
  if (S.rig && S.rig.female) {  // the whole female from the love card, moved by FlyRig.femalePose
    S.femaleSprite = new PIXI.Sprite(S.rig.female.tex);
    S.femaleSprite.anchor.set(S.rig.female.anchor[0], S.rig.female.anchor[1]);
    S.femaleRig = true;
  } else {
    try {
      S.femaleSprite = new PIXI.Sprite(await PIXI.Assets.load("sprites/female.png"));
      S.femaleSprite.anchor.set(0.5, 0.97);
    } catch (e) { S.femaleSprite = null; }
  }
  if (S.femaleSprite) S.app.stage.addChild(S.femaleSprite);
  S.fly = new PIXI.Sprite(PIXI.Texture.EMPTY);
  S.fly.anchor.set(0.5, S.sheet ? S.sheet.data.meta.foot_y / S.sheet.data.meta.cell : 0.95);
  S.fly.visible = !S.rig;
  S.app.stage.addChild(S.fly);
  if (S.rig) S.app.stage.addChild(S.rig.root);
  S.notes = new PIXI.Container();
  S.app.stage.addChild(S.notes);
  S.femaleLabel = new PIXI.Text("sanal dişi", { fill: "#ff9cc6", fontSize: 13, fontFamily: "Trebuchet MS" });
  S.app.stage.addChild(S.femaleLabel);
  S.hearts = new PIXI.Text("", { fill: "#ff6f9e", fontSize: 20, fontFamily: "Trebuchet MS" });
  S.app.stage.addChild(S.hearts);
  S.burstBox = new PIXI.Container();
  S.app.stage.addChild(S.burstBox);
  S.app.ticker.add(() => {
    if (!S.ready) return;
    const t = now();
    if (S.playing && S.fem && t >= songDur() + FINALE_S) { pause(); S.pos = 0; }
    render(S.playing || !S.fem ? t : Math.min(t, songDur() + FINALE_S));
  });
}

function drawBackground(W, H, music) {
  const g = S.bg;
  g.clear();
  const top = [0x1b, 0x12, 0x2a], bot = [0x0d, 0x22, 0x14];
  const steps = 24;
  for (let i = 0; i < steps; i++) {
    const f = i / (steps - 1);
    const c = top.map((v, j) => Math.round(v + (bot[j] - v) * f));
    g.beginFill((c[0] << 16) | (c[1] << 8) | c[2]);
    g.drawRect(0, (H * i) / steps, W, H / steps + 1);
    g.endFill();
  }
  g.beginFill(0xffe9a8, 0.06 + 0.12 * music);
  g.drawPolygon([W * 0.42, 0, W * 0.58, 0, W * 0.75, H * 0.86, W * 0.25, H * 0.86]);
  g.endFill();
  g.beginFill(0x2e4a26);
  g.drawEllipse(W / 2, H * 0.9, W * 0.55, H * 0.08);
  g.endFill();
}

function clipFor(t, w) {
  const tl = S.tl, c = tl.character, meta = S.sheet ? S.sheet.data.meta.clips : {};
  const st = S.sheet ? S.sheet.data.animations.startle : null;
  if (S.rig || (st && meta.startle)) {
    const len = S.rig ? FlyRig.STARTLE_S : st.length / meta.startle.fps;
    for (const e of S.startles) {
      if (t >= e && t < e + len) return { name: "startle", t0: e, once: true, label: "startle" };
    }
  }
  const m = S.moveAt[w];
  let t0 = 0;
  for (let k = w; k >= 0 && S.moveAt[k] === m; k--) t0 = k * tl.window_ms / 1000;
  if (m === "beat") return { name: "dance", t0, label: "beat" };
  if (m !== "idle") return { name: m, t0, label: m };
  if (c.bars.energy[w] < TIRED) return { name: "tired", t0, label: "tired" };
  if (c.bars.music[w] > LISTEN_DANCE) return { name: "dance", t0, label: "listen" };
  return { name: "idle", t0, label: "idle" };
}

function render(t) {
  const tl = S.tl, n = tl.t_s.length, win = tl.window_ms / 1000;
  const w = Math.min(n - 1, Math.max(0, Math.floor(t / win)));
  const W = S.app.renderer.width / S.app.renderer.resolution, H = S.app.renderer.height / S.app.renderer.resolution;
  const c = tl.character;
  drawBackground(W, H, c.bars.music[w]);
  const clip = clipFor(t, w);
  const groundY = H * 0.9;
  const shift = S.femaleSprite && S.femaleSprite.visible ? W * 0.1 : 0;
  let x, y;
  if (S.rig) {
    // x glides between the windows; turning flips the fly through a thin edge-on moment
    const fw = Math.min(n - 1, w + 1), fr = t / win - w;
    const xs = S.xs[w] + (S.xs[fw] - S.xs[w]) * Math.max(0, Math.min(1, fr));
    if (S.femaleRig && S.femaleSprite.visible) {
      // his walking range (xs: -0.28..0.28) is fitted between the left edge and the female, so he never walks
      // into her, whatever the stage's shape
      const lo = W * 0.06 + H * 0.2, hi = W * FEM_X - H * FEM_H * 0.45 - H * 0.2;
      x = lo + ((xs + 0.28) / 0.56) * Math.max(0, hi - lo);
    } else x = W / 2 + xs * W - shift;
    const face = S.face[w], ft = S.faceT[w];
    const fp = ft < 0 ? 1 : Math.max(0, Math.min(1, (t - ft) / FlyRig.FLIP_S));
    const flip = face * (fp >= 1 ? 1 : 2 * fp * fp * (3 - 2 * fp) - 1);
    const scale = (H * 0.62) / S.rig.height;  // ground to the top of the headphones: 62 % of the stage
    const mode = tl.answer.modes[w];
    FlyRig.draw(S.rig, clip, t, { bpm: tl.song.tempo_bpm, music: c.bars.music[w], mode, singing: mode !== "quiet",
                                  ipi: tl.answer.ipi.ipi_ms }, x, groundY, scale, flip);
    y = groundY;
  } else {
  if (S.sheet) {
    const frames = S.sheet.data.animations[clip.name] || S.sheet.data.animations.idle;
    const fps = (S.sheet.data.meta.clips[clip.name] || { fps: 4 }).fps;
    let k = Math.floor((t - clip.t0) * fps);
    k = clip.once ? Math.min(k, frames.length - 1) : ((k % frames.length) + frames.length) % frames.length;
    S.fly.texture = S.sheet.textures[frames[k]];
  }
  const sc = (H * 0.78) / (S.sheet ? S.sheet.data.meta.cell : 224);
  const face = S.face[w];
  S.fly.scale.set(sc * face, sc);
  x = W / 2 + S.xs[w] * W - shift;
  y = groundY;
  if (clip.name === "fly") {
    const a = Math.min(1, (t - clip.t0) / 0.6);
    y -= H * 0.18 * a + Math.sin(t * 14) * 4;
  }
  if (clip.name === "startle") { x += Math.sin(t * 60) * 3; }
  if (clip.name === "dance") { y -= Math.abs(Math.sin(t * Math.PI * (tl.song.tempo_bpm || 120) / 60)) * 6; }
  S.fly.skew.x = clip.name === "sing" ? Math.sin(t * 2 * Math.PI * 9) * 0.04 : 0;
  S.fly.position.set(x, y);
  }
  const fin = S.fem && t >= songDur() ? t - songDur() : null;
  if (S.femaleSprite && S.femaleRig) {
    const fh = H * FEM_H, fs = fh / S.femaleSprite.texture.height;
    const o = FlyRig.femalePose({ t, bpm: tl.song.tempo_bpm, heart: S.fem ? S.fem.heart[w] || 0 : 0.5,
                                  singing: tl.answer.modes[w] !== "quiet", fin,
                                  decision: S.fem ? S.fem.verdict.decision : null });
    const fx = W * FEM_X + o.dx * fh, fy = groundY + 2 + o.dy * fh;
    const fe = S.femaleSprite;
    fe.scale.set(fs * o.sx * o.mirror, fs * o.sy);
    fe.skew.x = -Math.atan(o.lean);
    fe.rotation = o.rot;
    fe.position.set(fx, fy);
    fe.alpha = o.alpha;
    S.femaleLabel.visible = fe.visible;
    S.femaleLabel.position.set(fx - S.femaleLabel.width / 2, groundY - fh * 1.12);
    S.femaleLabel.alpha = o.alpha;
    S.hearts.visible = !!S.fem && fe.visible;
    if (S.fem) {
      const k = Math.round((S.fem.heart[w] || 0) * HEARTS);
      S.hearts.text = "♥".repeat(k) + "♡".repeat(HEARTS - k);
      S.hearts.position.set(fx - S.hearts.width / 2, groundY - fh * 1.12 - 24);
      S.hearts.alpha = o.alpha;
    }
  } else if (S.femaleSprite) {
    const fs = (H * 0.55) / S.femaleSprite.texture.height;
    let fx = W * 0.86, away = false;
    if (fin !== null && S.fem.verdict.decision !== "accept") {  // design: she turns away and leaves
      away = fin > 0.6;
      fx += Math.max(0, fin - 0.9) * W * 0.12;
    }
    S.femaleSprite.scale.set(away ? fs : -fs, fs);
    S.femaleSprite.position.set(fx, groundY + 4);
    S.femaleSprite.alpha = away ? Math.max(0, 1 - (fin - 0.9) / 3) : 1;
    S.femaleLabel.visible = S.femaleSprite.visible;
    S.femaleLabel.position.set(fx - W * 0.06, groundY - H * 0.6);
    S.femaleLabel.alpha = S.femaleSprite.alpha;
    S.hearts.visible = !!S.fem && S.femaleSprite.visible;
    if (S.fem) {
      const k = Math.round((S.fem.heart[w] || 0) * HEARTS);
      S.hearts.text = "♥".repeat(k) + "♡".repeat(HEARTS - k);
      S.hearts.position.set(fx - W * 0.06, groundY - H * 0.66);
      S.hearts.alpha = S.femaleSprite.alpha;
    }
  } else { S.femaleLabel.visible = false; S.hearts.visible = false; }
  burst(fin, W, H, groundY);
  notes(t, w, x, y - H * 0.55);
  // HUD
  const mode = tl.answer.modes[w];
  $("now").textContent = fin !== null
    ? `Dişinin kararı: ${S.fem.verdict.decision === "accept" ? "kabul" : "ret"} (karar kuralı tasarım)`
    : `${t.toFixed(1)} s · ${MOVE_TR[clip.label] || clip.label}` +
      (clip.label === "listen" || clip.label === "idle" || clip.label === "tired" || clip.label === "beat" ? " (tasarım)" : "") +
      (mode !== "quiet" ? ` · şarkı: ${mode}` : "");
  bars(w);
  mood(fin !== null && S.fem.verdict.decision === "accept" ? "aska-doyamiyorum" : c.mood[w]);
  bubble(t, fin);
  $("progress-bar").style.width = `${Math.min(100, (100 * t) / (n * win))}%`;
  if (w !== S.brainAt) { S.brainAt = w; brain(w); }  // always on: the working neurons are part of the show
  if (!$("science-panel").classList.contains("hidden")) science(t, w, clip);
}

function notes(t, w, x, y) {
  // musical notes rise while the model sings (pulse times from the timeline; sine = steady stream)
  const mode = S.tl.answer.modes[w];
  if (mode !== "quiet" && Math.random() < (mode === "pulse" ? 0.25 : 0.12)) {
    const n = new PIXI.Text(mode === "pulse" ? "♪" : "♫", { fill: mode === "pulse" ? "#ff8fb8" : "#8fd3ff", fontSize: 22 });
    n.position.set(x + (Math.random() - 0.5) * 40, y);
    n.born = performance.now();
    S.notes.addChild(n);
  }
  for (const n of [...S.notes.children]) {
    const age = (performance.now() - n.born) / 1000;
    n.y -= 1.2; n.alpha = Math.max(0, 1 - age / 1.5);
    if (age > 1.5) { S.notes.removeChild(n); n.destroy(); }
  }
}

function bars(w) {
  const c = S.tl.character, els = $("bars").children;
  BAR_ORDER.forEach((k, i) => {
    const on = Math.round(c.bars[k][w] * PIPS);
    const pips = els[i].querySelectorAll(".pip");
    pips.forEach((p, j) => p.classList.toggle("on", j < on));
  });
}

function mood(id) {
  if (S.mood === id) return;
  S.mood = id;
  const card = S.tl.character.mood_cards[id];
  $("mood-img").src = "cards/" + card.image.replace(/\.png$/, ".jpg");
  $("mood-title").textContent = card.title + " (ruh hâli: tasarım)";
}

function burst(fin, W, H, groundY) {
  // design: hearts rise around the female when she accepts
  const on = fin !== null && !!S.femaleSprite && S.femaleSprite.visible && S.fem.verdict.decision === "accept";
  if (on && S.burstBox.children.length < 40 && Math.random() < 0.5) {
    const h = new PIXI.Text("♥", { fill: "#ff6f9e", fontSize: 18 + Math.random() * 18 });
    h.position.set(W * (0.72 + Math.random() * 0.22), groundY - H * (0.2 + Math.random() * 0.35));
    h.born = performance.now();
    S.burstBox.addChild(h);
  }
  for (const h of [...S.burstBox.children]) {
    const age = (performance.now() - h.born) / 1000;
    h.y -= 0.8; h.alpha = Math.max(0, 1 - age / 2);
    if (age > 2 || !on) { S.burstBox.removeChild(h); h.destroy(); }
  }
}

// timelines scored before the headphones were removed still carry the old startle line
const fixBubbles = (bs) => bs.map((b) => b.text === "Ayy, kulaklığım!" ? { ...b, text: "Ayy, ne oluyor?!" } : b);

function bubble(t, fin) {
  const b = fin != null ? { text: S.fem.verdict.text, because: S.fem.verdict.because }
    : fixBubbles(S.tl.character.bubbles).find((b) => t >= b.t && t < b.t + b.dur);
  const el = $("bubble");
  el.classList.toggle("hidden", !b);
  if (b) { el.querySelector(".text").textContent = b.text; el.querySelector(".why").textContent = "çünkü: " + b.because; }
}

// ----------------------------------------------------------------- science --
function drawScoresBg() {
  const cv = $("sci-scores"), g = cv.getContext("2d"), tl = S.tl;
  const W = cv.width, H = cv.height, n = tl.t_s.length;
  const series = [["listen", "#6fb7ff", "dinleme"], ["court", "#ff6fae", "kur"], ["song_motor", "#f2c14e", "şarkı motoru"]];
  const val = (k) => (k === "female" ? tl.female.scores.receptivity : tl.scores[k]);
  if (tl.female) series.push(["female", "#c79bff", "dişi alıcılık"]);
  let lo = -2, hi = 5;
  for (const [k] of series) for (const v of val(k)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  hi = Math.min(hi, 60);
  g.clearRect(0, 0, W, H);
  const y = (v) => H - 22 - ((Math.min(v, hi) - lo) / (hi - lo)) * (H - 34);
  g.strokeStyle = "#444"; g.beginPath(); g.moveTo(0, y(0)); g.lineTo(W, y(0)); g.stroke();
  series.forEach(([k, col, name], i) => {
    g.strokeStyle = col; g.lineWidth = 1.4; g.beginPath();
    val(k).forEach((v, j) => { const xx = (j / n) * W; j ? g.lineTo(xx, y(v)) : g.moveTo(xx, y(v)); });
    g.stroke();
    g.fillStyle = col; g.font = "12px sans-serif"; g.fillText(name, 8 + i * 110, 14);
  });
  const col = { sing: "#ff6fae", walk: "#6fb7ff", turn: "#7fd6a4", moonwalk: "#b48cff", groom: "#f2a65a", fly: "#8fe3ff" };
  for (const m of tl.moves) {
    if (m.move === "idle") continue;
    g.fillStyle = col[m.move] || "#999";
    g.fillRect((m.t0 / (n * tl.window_ms / 1000)) * W, H - 14, ((m.t1 - m.t0) / (n * tl.window_ms / 1000)) * W, 10);
  }
  g.fillStyle = "#f2c14e";
  for (const e of tl.events.startle || []) g.fillRect((e / (n * tl.window_ms / 1000)) * W - 1, H - 18, 2, 4);
  S.scoresBg = g.getImageData(0, 0, W, H);
}

function science(t, w, clip) {
  const tl = S.tl, cv = $("sci-scores"), g = cv.getContext("2d");
  if (S.scoresBg) g.putImageData(S.scoresBg, 0, 0);
  const xx = Math.min(1, t / songDur()) * cv.width;
  g.strokeStyle = "#fff"; g.beginPath(); g.moveTo(xx, 0); g.lineTo(xx, cv.height); g.stroke();
  // current move and the neurons that chose it
  const seg = tl.moves.find((m) => t >= m.t0 && t < m.t1) || { move: "idle" };
  const roles = clip.name === "startle" ? ["jump: DNp01 (GF)"] : clip.label === "beat" ? [] : seg.roles || [];
  const zOf = (r) => (tl.roles_z_vs_alone[r] || tl.roles_z[r] || [])[w];
  const hz = (r) => (tl.roles_hz[r] || [])[w];
  let html = `<b>${MOVE_TR[clip.label] || clip.label}</b>` +
    (roles.length ? " ← seçen nöronlar:" : clip.label === "beat" ? " (tasarım: düzenli vuruşlarda irkilme ve dönüş yerine dans gösterilir)" : " (hiçbir hareket grubu eşiği geçmiyor)");
  for (const r of roles) {
    if (r === "song-motor score") { html += `<div class="role"><span>şarkı motoru skoru</span><span>${tl.scores.song_motor[w].toFixed(1)} z</span></div>`; continue; }
    const z = zOf(r), h = hz(r);
    html += `<div class="role"><span>${r} (${tl.roles_n_neurons[r] ?? "?"} nöron)</span><span>` +
      `${h !== undefined ? h.toFixed(1) + " Hz" : ""} ${z !== undefined ? "· " + z.toFixed(1) + " z" : ""}</span></div>`;
  }
  const ipi = tl.answer.ipi;
  const MODE_TR = { quiet: "sessiz", pulse: "pulse", sine: "sine" };
  html += `<div class="small">Cevap: ${MODE_TR[tl.answer.modes[w]]} · IPI ${ipi.ipi_ms.toFixed(1)} ms ` +
    `(${ipi.measured_ipi_ms && ipi.strength >= 0.1 ? "modelden ölçülen" : "literatür varsayılanı"}) · ` +
    `şarkı eşiği ${tl.answer.sing_rule.threshold_z} z, şarkı motoru en fazla ${tl.answer.sing_rule.max_song_motor_z} z</div>`;
  $("sci-now").innerHTML = html;
}

// Recorded groups by job, for the brain map: [title, colour, {role: what it does}]. The colours stay apart for
// colour-blind viewers. Groups that are not listed here are drawn as silent grey dots.
const BRAIN_GROUPS = [
  ["İşitme", "#338ced", { "AMMC-B1 candidates": "ilk işitme nöronları", "AMMC-B2/LN candidates": "işitme, baskılayıcı",
    aPN1: "şarkıyı beyne taşıyan", vPN1: "şarkı işitme", vpoEN: "şarkı işitme", WED118: "işitme ara durağı" }],
  ["Hareket komutu", "#d28e05", { "jump: DNp01 (GF)": "dev lif, irkilip kaçma", "turn: DNa02": "dönme", "turn: DNa01": "dönme",
    "walk: DNp09": "ileri yürüme", "moonwalk: MDN": "geri yürüme", "groom: DNg11": "temizlenme",
    "groom: aDN1/aDN2": "anten temizleme", "fly: DNg02": "uçuş", "fly: DNa08": "uçuş" }],
  ["Kur ve şarkı", "#e24d8b", { "P1 (pC1_*)": "kur kararı", pIP10: "şarkı komutu", pMP2: "şarkı komutu", DNp13: "kur, inen nöron",
    dPR1: "pulse şarkı devresi", vPR6: "pulse şarkı devresi", TN1a: "sine şarkı devresi", vPR9: "şarkı devresi", dMS2: "şarkı devresi",
    vMS11: "şarkı devresi", vMS12: "şarkı devresi", vPR13: "şarkı devresi", dMS1: "şarkı devresi", "wing direct MNs": "kanat kasları" }],
];
const FIRING_HZ = 0.5;   // a group counts as firing above this mean rate per neuron (design)
const BRAIN_SMOOTH = 5;  // windows (250 ms) averaged, so the map glows instead of flickering

function brain(w) {
  const cv = $("sci-brain"), g = cv.getContext("2d"), b = S.brain, k = cv.width / 420;
  if (!b || !S.brainImg) return;
  g.clearRect(0, 0, cv.width, cv.height);
  g.drawImage(S.brainImg, 0, 0, cv.width, cv.height);
  const rate = (role) => {
    const v = S.tl.roles_hz[role];
    if (!v) return 0;
    const part = v.slice(Math.max(0, w - BRAIN_SMOOTH + 1), w + 1);
    return part.reduce((x, y) => x + y, 0) / part.length;
  };
  g.fillStyle = "rgba(150,140,155,.45)";
  for (const pts of Object.values(b.roles)) for (const [x, y] of pts) g.fillRect(x * cv.width - k, y * cv.height - k, 2 * k, 2 * k);
  let html = "";
  for (const [title, col, roles] of BRAIN_GROUPS) {
    const on = Object.keys(roles).map((r) => [r, rate(r)]).filter((x) => x[1] >= FIRING_HZ).sort((x, y) => y[1] - x[1]);
    for (const [r, hz] of on) {
      const rad = (2 + 1.3 * Math.sqrt(hz)) * k;
      for (const [x, y] of b.roles[r] || []) {
        g.fillStyle = col + "40"; g.beginPath(); g.arc(x * cv.width, y * cv.height, rad * 1.9, 0, 7); g.fill();
        g.fillStyle = col; g.beginPath(); g.arc(x * cv.width, y * cv.height, rad, 0, 7); g.fill();
      }
    }
    html += `<div class="bgroup"><b><i style="background:${col}"></i>${title}</b> ` +
      (on.length ? on.map(([r, hz]) => `<span>${r.replace(/^.*: /, "")} <small>${roles[r]}, ${hz.toFixed(1)} Hz</small></span>`).join("")
                 : "<span class='off'>sessiz</span>") + "</div>";
  }
  $("brain-now").innerHTML = html;
  $("brain-note").textContent = "Hücre gövdelerinin gerçek konumu (MaleCNS v1.0). Büyük nokta = daha hızlı ateşleme (model, son 250 ms); gri = sessiz." +
    (S.tl.estimate ? " Bu şarkıda işitme nöronları ve Giant Fiber hızlı tahmin, diğerleri kayıttan." : "");
}

function status(s) { $("status").textContent = s; }

boot();
