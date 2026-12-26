{
const $ = id => document.getElementById(id), L = 30, F = 1536, H = 9, N = L * F, NH = L * H;
const AREAS = ['Code', 'Numbers', 'Body and nature', 'Places', 'Feelings', 'Stories', 'General'];
const css = getComputedStyle(document.documentElement), HUE = AREAS.map((_, i) => css.getPropertyValue('--a' + i).trim());
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
const Z = Float32Array.from({ length: 129 }, (_, i) => (i / 127) ** 2 * 60); // stored strength back to 'times its usual'
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const pct = p => p >= .995 ? '100%' : p < .01 ? '<1%' : Math.round(p * 100) + '%';
const name = t => t === '' ? 'part of a character' : show(t).trim() || 'space';
const show = t => t.replace(/\n/g, '↵').replace(/\ufffd/g, '·');

let frames = [], cur = 0, t0 = 0, playing = !calm, live = false, busy = false, area, sel, rms, headRms, base, pos3, target = new Float32Array(N + NH), glow = new Float32Array(N + NH);
let head = -1, cell = -1, silenced = new Set(), ranWith = '', worker = null, loading = null, lastAsk = '', lastReply = '', pushKey = '', turns = [];

/* ---------- the brain ---------- */
const stage = $('stage'), gl = $('gl').getContext('webgl', { antialias: false, alpha: false });
let yaw = .5, roll = .4, zoom = 1, W = 1, HT = 1, prog, buf = {}, u = {}, drag = null;

function layout(sel) { // each area is a lobe running through all 30 layers; choosier neurons sit further out
  pos3 = new Float32Array((N + NH) * 3);
  let s = 9; const rnd = () => (s = s * 16807 % 2147483647) / 2147483647;
  for (let l = 0; l < L; l++) {
    const groups = AREAS.map(() => []), x0 = (l - 14.5) / 14.5, R = Math.sqrt(1 - (x0 * .93) ** 2) * (1 + .1 * x0);
    for (let i = 0; i < F; i++) groups[area[l * F + i]].push(l * F + i);
    groups.forEach((g, a) => {
      g.sort((p, q) => sel[p] - sel[q]);
      g.forEach((k, j) => {
        const f = (j + .5) / g.length, r = a === 6 ? .5 * Math.sqrt(f) : Math.sqrt(.3 + .7 * f);
        const th = a === 6 ? rnd() * 6.2832 : (a + .5 + (rnd() - .5) * .84) / 6 * 6.2832;
        const fold = 1 + .045 * Math.sin(th * 9 + l * .9);
        pos3.set([x0 * 1.45 + (rnd() - .5) * .085, Math.sin(th) * r * R * fold, Math.cos(th) * r * R * fold], k * 3);
      });
    });
    for (let h = 0; h < H; h++) { const th = h / H * 6.2832; pos3.set([x0 * 1.45, Math.sin(th) * .1 * R, Math.cos(th) * .1 * R], (N + l * H + h) * 3); }
  }
}
function initGL() {
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); gl.attachShader(prog, o); };
  prog = gl.createProgram();
  sh(gl.VERTEX_SHADER, `attribute vec3 p;attribute vec3 c;attribute float b;attribute float g;uniform mat3 m;uniform vec3 v;varying vec4 k;
    void main(){vec3 q=m*p;float d=1./(1.-q.z*.24);gl_Position=vec4(q.xy*v.xy*d,0.,1.);
    gl_PointSize=v.z*d*(g>.5?2.4+15.*b:2.1+17.*b);float depth=.55+.45*smoothstep(-1.2,1.2,q.z);
    k=vec4(mix(c,vec3(1.),b*b*.35)*(g>.5?.14+.6*b:.34+1.1*b)*depth,b);}`);
  sh(gl.FRAGMENT_SHADER, `precision mediump float;varying vec4 k;void main(){float r=length(gl_PointCoord-.5)*2.;if(r>1.)discard;
    float halo=.5*pow(1.-r,2.2),core=smoothstep(.3,.12,r);float s=mix(1.,halo+core,min(1.,k.a*6.));gl_FragColor=vec4(k.rgb*s,1.);}`);
  gl.linkProgram(prog); gl.useProgram(prog);
  const col = new Float32Array((N + NH) * 3), hue = HUE.map(rgb);
  for (let i = 0; i < N + NH; i++) col.set(i < N ? hue[area[i]] : [.95, .93, .94], i * 3);
  const plain = Float32Array.from({ length: N + NH }, (_, i) => i < N && area[i] === 6 ? 1 : 0); // the General core stays quieter so the areas read
  for (const [n, d, z] of [['g', plain, 1], ['p', pos3, 3], ['c', col, 3], ['b', glow, 1]]) {
    const a = gl.getAttribLocation(prog, n); gl.bindBuffer(gl.ARRAY_BUFFER, buf[n] = gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, d, n === 'b' ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, z, gl.FLOAT, false, 0, 0);
  }
  u.m = gl.getUniformLocation(prog, 'm'); u.v = gl.getUniformLocation(prog, 'v');
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.clearColor(...rgb('#0b0a0b'), 1);
}
const view = () => { // roll about the long axis, then yaw, then a slight tilt
  const a = Math.cos(yaw), b = Math.sin(yaw), c = Math.cos(roll), s = Math.sin(roll), t = Math.cos(.16), w = Math.sin(.16);
  const r = [[a, b * s, b * c], [0, c, -s], [-b, a * s, a * c]], o = [r[0], r[1].map((v, i) => v * t - r[2][i] * w), r[1].map((v, i) => v * w + r[2][i] * t)];
  const k = Math.min(W / 3.7, HT / 2.4) * zoom; return { o, sx: 2 * k / W, sy: 2 * k / HT, k };
};
const project = (v, x, y, z) => { const q = v.o.map(r => r[0] * x + r[1] * y + r[2] * z), d = 1 / (1 - q[2] * .24); return [W / 2 + q[0] * v.k * d, HT / 2 - q[1] * v.k * d, q[2]]; };
const tags = AREAS.slice(0, 6).map((n, a) => { const e = document.createElement('div'); e.className = 'tag'; e.innerHTML = `<i style="background:${HUE[a]}"></i>${n}`; $('tags').append(e); return e; });
const ends = ['First layer', 'Last layer'].map(n => { const e = document.createElement('div'); e.className = 'tag soft'; e.textContent = n; $('tags').append(e); return e; });

let prev = 0;
function draw(now) {
  requestAnimationFrame(draw);
  const dt = Math.min(60, now - prev), dur = +$('speed').value; prev = now;
  if (!frames.length || document.hidden) return;
  if (playing && now - t0 > dur) { if (cur < frames.length - 1) go(cur + 1); else if (!busy) setPlay(false); }
  // each token sweeps through the layers in order, as it does in the model
  const wave = calm || !playing ? 1e3 : (now - t0) / (dur * .75) * (L + 3), fade = Math.exp(-dt / (Math.max(dur, 260) * .55)), hold = playing ? .3 : .85;
  for (let l = 0; l < L; l++) {
    const near = calm ? 1 : Math.max(0, 1 - Math.abs(wave - l) / 2.5), past = wave > l;
    const lift = past ? Math.max(near, hold) : near;
    for (let i = l * F, e = i + F; i < e; i++) glow[i] = Math.max(glow[i] * fade, target[i] * lift);
    for (let i = N + l * H, e = i + H; i < e; i++) glow[i] = Math.max(glow[i] * fade, target[i] * lift);
  }
  if (!drag && !calm && playing) roll += dt * .00012;
  const v = view();
  if (gl) {
    const m = v.o; gl.viewport(0, 0, gl.canvas.width, gl.canvas.height); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniformMatrix3fv(u.m, false, [m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]]);
    gl.uniform3f(u.v, v.sx, v.sy, gl.canvas.width / W * Math.max(1, v.k / 230));
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.b); gl.bufferSubData(gl.ARRAY_BUFFER, 0, glow); gl.drawArrays(gl.POINTS, 0, N + NH);
  }
  const place = (e, x, y, z, o) => { const [px, py, pz] = project(v, x, y, z), w = e.offsetWidth; e.style.transform = `translate(${Math.max(4, Math.min(W - w - 4, px - w / 2))}px,${Math.max(2, Math.min(HT - 24, py - 11))}px)`; e.style.opacity = o ?? Math.max(0, Math.min(1, pz * 3 + .55)); };
  tags.forEach((e, a) => { const th = (a + .5) / 6 * 6.2832, x = (a % 3 - 1) * .5; place(e, x, Math.sin(th) * 1.08, Math.cos(th) * 1.08); });
  place(ends[0], -1.62, 0, 0, 1); place(ends[1], 1.66, 0, 0, 1);
  const ring = $('ring'); ring.hidden = cell < 0;
  if (cell >= 0) { const [x, y] = project(v, ...pos3.subarray(cell * 3, cell * 3 + 3)); ring.style.left = x + 'px'; ring.style.top = y + 'px'; }
}
const sizer = new ResizeObserver(() => { W = stage.clientWidth; HT = stage.clientHeight; const r = Math.min(2, devicePixelRatio || 1); $('gl').width = W * r; $('gl').height = HT * r; drawHeads(); });
stage.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, yaw, roll, moved: 0 }; stage.setPointerCapture(e.pointerId); });
stage.addEventListener('pointermove', e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.moved = Math.max(drag.moved, Math.hypot(dx, dy)); yaw = Math.max(-1.45, Math.min(1.45, drag.yaw + dx * .006)); roll = drag.roll - dy * .006; });
stage.addEventListener('pointerup', e => {
  const d = drag; drag = null; if (!d || d.moved > 6 || !pos3) return;
  const b = stage.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top, v = view(); let best = -1, score = 0;
  for (let i = 0; i < N; i++) { const [x, y, z] = project(v, pos3[i * 3], pos3[i * 3 + 1], pos3[i * 3 + 2]), r = Math.hypot(x - mx, y - my); if (r < 16) { const s = (1 - r / 16) * (.15 + target[i]) * (1.5 + z * .4); if (s > score) { score = s; best = i; } } }
  if (best >= 0) pick(best);
});
stage.addEventListener('pointercancel', () => drag = null);

/* ---------- playback ---------- */
function setPlay(p) { playing = p; $('play').textContent = p ? 'Pause' : 'Play'; }
function go(i) {
  if (!frames.length) return;
  cur = Math.max(0, Math.min(frames.length - 1, i)); t0 = performance.now();
  const f = frames[cur];
  for (let k = 0; k < N; k++) { const z = Z[Math.abs(f.act[k])]; target[k] = z < 1.5 ? 0 : Math.min(1, .16 + (z - 1.5) / 7); }
  for (let k = 0; k < NH; k++) target[N + k] = Math.max(0, Math.min(1, (f.head[k] / 85 - .8) / 1.6));
  paint();
}
function paint() {
  const f = frames[cur]; if (!f) return;
  $('seek').max = frames.length - 1; $('seek').value = cur;
  $('nowWhat').textContent = f.role === 1 ? 'Reading your word' : f.role === 3 ? 'Finished reading, choosing the first word' : 'Just said';
  $('nowTok').textContent = f.role === 3 ? '…' : name(f.text);
  paintAttention(f); paintAreas(f); drawHeads();
  $('lens').innerHTML = f.lens.map(() => `<div class="g"><span class="soft num"></span><div><b></b><span></span></div><span class="num"></span></div>`).join('');
  [...$('lens').children].forEach((r, i) => { const [l, w, p] = f.lens[i]; r.children[0].textContent = l === 30 ? 'Final' : 'Layer ' + l; r.children[1].firstChild.style.width = p * 100 + '%'; r.children[1].lastChild.textContent = show(w).trim() || 'space'; r.children[2].textContent = pct(p); });
  if (!playing || busy === false || cur % 2 === 0) paintStrong(f);
  if (cell >= 0) paintCell();
}
function paintAttention(f) {
  const n = f.pos + 1, w = new Float32Array(n);
  for (let h = 0; h < NH; h++) if (head < 0 || h === head) for (let p = 0; p < n; p++) w[p] += f.att[h * n + p];
  let sum = 0, seen = 0, max = 0; for (const x of w) sum += x;
  const vis = frames.map((g, i) => i <= cur && g.role !== 3 ? w[g.pos] : 0);
  vis.forEach((x, i) => { seen += x; if (i !== cur) max = Math.max(max, x); });
  document.querySelectorAll('#log s').forEach(e => {
    const i = +e.dataset.i; e.className = i === cur ? 'cur' : i > cur ? 'later' : '';
    e.style.background = i < cur && max ? `rgba(243,239,240,${(.62 * Math.sqrt(vis[i] / max)).toFixed(3)})` : '';
    e.style.color = i < cur && max && vis[i] / max > .55 ? '#0b0a0b' : '';
  });
  const c = document.querySelector('#log s.cur'), log = $('log'); if (c) { const a = c.getBoundingClientRect(), b = log.getBoundingClientRect(); if (a.top < b.top || a.bottom > b.bottom) log.scrollTop += a.top - b.top - b.height / 2; }
  $('attNote').textContent = `Brighter words are getting more attention from ${head < 0 ? 'this token' : `layer ${(head / H | 0) + 1}, head ${head % H + 1}`}. ${pct(1 - seen / (sum || 1))} of it goes to hidden formatting marks, which is normal for these models.`;
}
$('areas').innerHTML = AREAS.map((n, a) => `<div class="area"><i style="background:${HUE[a]}"></i><span>${n}</span><span class="num small"></span><div class="bar"><b style="background:${HUE[a]}"></b><u></u></div>${a < 6 ? `<button aria-pressed="false" data-a="${a}" aria-label="Silence ${n}">Silence</button>` : ''}</div>`).join('');
function paintAreas(f) {
  const s = new Float32Array(7), c = new Float32Array(7);
  for (let i = 0; i < N; i++) { s[area[i]] += Z[Math.abs(f.act[i])]; c[area[i]]++; }
  [...$('areas').children].forEach((e, a) => { const x = s[a] / c[a] / base[a]; e.children[2].textContent = x.toFixed(1) + '×'; e.children[3].firstChild.style.width = Math.min(100, x * 40) + '%'; });
}
function drawHeads() {
  const f = frames[cur], c = $('heads'); if (!f || !c.clientWidth) return;
  const r = Math.min(2, devicePixelRatio || 1), w = c.clientWidth * r, h = w * 11 / 30, x = c.getContext('2d'); c.width = w; c.height = h;
  const cw = w / L, ch = h / H;
  for (let i = 0; i < NH; i++) { const l = i / H | 0, k = i % H, v = Math.min(1, f.head[i] / 170); x.fillStyle = `rgb(${[23, 21, 23].map((a, j) => a + ([243, 239, 240][j] - a) * v * v | 0)})`; x.fillRect(l * cw + r, k * ch + r, cw - 2 * r, ch - 2 * r); }
  if (head >= 0) { x.strokeStyle = HUE[1]; x.lineWidth = 3 * r; x.strokeRect((head / H | 0) * cw + r, head % H * ch + r, cw - 2 * r, ch - 2 * r); }
}
$('hsel').innerHTML = '<option value="-1">All heads together</option>' + Array.from({ length: L }, (_, l) => `<optgroup label="Layer ${l + 1}">` + Array.from({ length: H }, (_, h) => `<option value="${l * H + h}">Layer ${l + 1}, head ${h + 1}</option>`).join('') + '</optgroup>').join('');
const setHead = h => { head = h; $('hsel').value = h; paint(); };
$('hsel').onchange = e => setHead(+e.target.value);
$('heads').onclick = e => { const b = e.target.getBoundingClientRect(), h = Math.min(29, (e.clientX - b.left) / b.width * L | 0) * H + Math.min(8, (e.clientY - b.top) / b.height * H | 0); setHead(h === head ? -1 : h); };

/* ---------- single neurons ---------- */
function paintStrong(f) {
  if (!f) return;
  const t = []; for (let i = 0; i < N; i++) { const v = Math.abs(f.act[i]); if (t.length < 5 || v > t[4][0]) { t.push([v, i]); t.sort((a, b) => b[0] - a[0]); t.length = Math.min(5, t.length); } }
  if (!$('strong').children.length) $('strong').innerHTML = '<button type="button"><i></i><span></span><span class="num"></span></button>'.repeat(5);
  t.forEach(([v, i], j) => { const b = $('strong').children[j]; b.dataset.k = i; b.setAttribute('aria-pressed', i === cell); b.children[0].style.background = HUE[area[i]]; b.children[1].textContent = `Layer ${(i / F | 0) + 1}, neuron ${i % F}`; b.children[2].textContent = (v === 127 ? 'over 60' : Z[v].toFixed(Z[v] < 10 ? 1 : 0)) + '× usual'; });
}
$('strong').onclick = e => { const b = e.target.closest('button'); if (b) pick(+b.dataset.k); };
const words = a => a.map(w => { const s = document.createElement('span'); s.className = 'w'; s.textContent = name(w); return s; });
let pushed = null;
function pick(k) { cell = k; pushed = null; pushKey = String(k); if (live) worker.postMessage({ type: 'pushes', layer: k / F | 0, n: k % F, key: pushKey }); paint(); paintStrong(frames[cur]); paintCell(); }
function paintCell() {
  if (!frames[cur]) return;
  const box = $('cell'), f = frames[cur], a = area[cell], z = Math.sign(f.act[cell]) * Z[Math.abs(f.act[cell])]; box.textContent = '';
  const row = (t, kids) => { const d = document.createElement('div'); d.append(t, ...(kids || [])); box.append(d); };
  row(`Layer ${(cell / F | 0) + 1}, neuron ${cell % F}, ${AREAS[a]} area. ${Math.abs(z).toFixed(1)}× its usual strength on this token.`);
  const best = frames.map((g, i) => [Math.abs(g.act[cell]), i]).filter(x => frames[x[1]].role !== 3 && Z[x[0]] > 2).sort((p, q) => q[0] - p[0]).slice(0, 6);
  row('Fires hardest here on: ', best.length ? words(best.map(b => frames[b[1]].text)) : ['nothing in this conversation']);
  if (pushed) { const up = z >= 0; row('Right now it nudges the next word toward: ', words(up ? pushed.up : pushed.down)); row('And away from: ', words(up ? pushed.down : pushed.up)); }
  else if (!live) { const b = document.createElement('button'); b.textContent = loading ? 'Loading the model…' : 'Load the model to see which words it pushes'; b.disabled = !!loading; b.className = 'small'; b.onclick = () => wake().then(() => pick(cell)).catch(() => {}); box.append(b); }
}

/* ---------- conversation ---------- */
function addToken(f) {
  frames.push(f); const i = frames.length - 1;
  if (f.role !== 3) {
    let t = $('log').lastElementChild; const who = f.role === 1 ? 'You' : 'Model';
    if (!t || t.dataset.who !== who || (f.role === 1 && t.dataset.done)) { t = document.createElement('div'); t.className = 'turn'; t.dataset.who = who; t.innerHTML = `<span>${who}</span><div class="toks"></div>`; $('log').append(t); }
    const s = document.createElement('s'); s.dataset.i = i; s.textContent = f.text; s.className = 'later'; t.lastChild.append(s);
  }
  $('seek').max = i;
}
$('log').onclick = e => { const s = e.target.closest('s'); if (s) { setPlay(false); go(+s.dataset.i); } };
function cutTo(n) { frames.length = n; document.querySelectorAll('#log s').forEach(s => { if (+s.dataset.i >= n) s.remove(); }); document.querySelectorAll('.turn').forEach(t => { if (!t.lastChild.children.length) t.remove(); }); }

const status = t => $('status').textContent = t;
function wake() { // fetch the weights once, with real progress
  return loading ??= (async () => {
    $('load').hidden = false; let got = 0, failed = false; const total = 96576768;
    const get = async n => { const r = await fetch(n); if (!r.ok) throw new Error('A model file did not arrive.'); return r; };
    const part = async n => { const r = await get(n), rd = r.body.getReader(), bits = []; let size = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; bits.push(value); size += value.length; got += value.length; $('load').firstChild.style.width = got / total * 100 + '%'; if (!failed) status(`Loading the model: ${Math.round(got / 1e6)} of 97 MB`); } const o = new Uint8Array(size); let p = 0; for (const b of bits) { o.set(b, p); p += b.length; } return o; };
    const [tok, wasm, ...weights] = await (p => p.catch(e => { failed = true; throw e; }))(Promise.all([get('tok.json').then(r => r.json()), get('engine.wasm').then(r => r.arrayBuffer()), ...[0, 1, 2, 3].map(i => part(`weights-${i}.bin`))]));
    worker = new Worker('worker.js');
    await new Promise((ok, no) => {
      worker.onmessage = ({ data: m }) => { if (m.type === 'ready') ok(); else if (m.type === 'error') no(new Error(m.message)); else hear(m); };
      worker.onerror = e => no(new Error(e.message || 'The model could not start.'));
      worker.postMessage({ type: 'load', tok, wasm, weights, rms, headRms, area, sel }, [wasm, ...weights.map(w => w.buffer)]);
    });
    worker.onerror = e => hear({ type: 'error', message: e.message });
    live = true; $('load').hidden = true; status('The model is running in your browser.');
  })().catch(e => { loading = null; $('load').hidden = true; status(`The model did not load (${e.message}). Send again to retry.`); throw e; });
}
let mark = 0;
function hear(m) {
  if (m.type === 'start') { if (m.first && mark) { cutTo(0); mark = 0; } }
  if (m.type === 'frame') { addToken(m.frame); if (frames.length === mark + 1) { setPlay(!calm); go(mark); } }
  if (m.type === 'done') { finish(); if (m.capped) $('status').textContent += ' It stopped at the 120-token limit.'; }
  if (m.type === 'pushes' && m.key === pushKey) { pushed = m; paintCell(); }
  if (m.type === 'error') { finish(); status('The model stopped: ' + m.message); }
}
const replyText = from => frames.slice(from).filter(f => f.role === 2).map(f => f.text).join('');
function finish() {
  if (!frames.slice(mark).some(f => f.role === 3)) { cutTo(mark); if (frames.length) go(frames.length - 1); } // stopped before the message was read: drop it
  busy = false; $('send').textContent = 'Send'; const t = $('log').lastElementChild; if (t) t.dataset.done = 1;
  const r = replyText(mark), now = asked.map(a => AREAS[a]).join(', ');
  if (compare) { const b = $('before'); b.hidden = false; b.textContent = ''; const q = document.createElement('span'); q.className = 'soft'; q.textContent = `Reply before this change (${compare.set || 'nothing silenced'}): `; b.append(q, compare.text.trim() || 'no words'); compare = null; }
  lastReply = r; ranWith = now; $('again').disabled = !lastAsk; status(now ? `Running with ${now} silenced.` : 'The model is running in your browser.');
}
let compare = null, recorded = true, asked = [], request = 0;
async function ask(text, again) {
  if (busy || !text.trim()) return;
  const mine = ++request; busy = true; $('send').textContent = 'Stop'; $('again').disabled = true;
  try { await wake(); } catch { if (mine === request) { busy = false; $('send').textContent = 'Send'; if (!$('msg').value) $('msg').value = text; } return; }
  if (!busy || mine !== request) return;
  if (again) { compare = { text: lastReply, set: ranWith }; cutTo(mark); } else { $('before').hidden = true; }
  const fresh = recorded && !again; if (recorded) { cutTo(0); recorded = false; }
  mark = frames.length; lastAsk = text; asked = [...silenced]; status('Thinking…');
  worker.postMessage({ type: 'ask', text, silenced: asked, fresh, again: !!again });
}
$('ask').onsubmit = e => { e.preventDefault(); if (busy) { if (live) worker.postMessage({ type: 'stop' }); else { request++; busy = false; $('send').textContent = 'Send'; } return; } const t = $('msg').value; if (t.trim()) { $('msg').value = ''; ask(t); } };
$('again').onclick = () => ask(lastAsk, true);
$('areas').onclick = e => { const b = e.target.closest('button'); if (!b) return; const a = +b.dataset.a; silenced.has(a) ? silenced.delete(a) : silenced.add(a); const on = silenced.has(a); b.setAttribute('aria-pressed', on); b.textContent = on ? 'Silenced' : 'Silence'; $('again').disabled = busy || !lastAsk; if (!busy) status(lastAsk ? 'Ask again, or send something new, to hear the change.' : 'Send a message to hear the change.'); };
const IDEAS = ['I feel nervous about my new job', 'What is 12 plus 30?', 'Write a Python loop that counts to 5', 'Tell me a story about a whale in Paris'];
$('ideas').innerHTML = IDEAS.map(t => `<button type="button">${t}</button>`).join('');
$('ideas').onclick = e => { const b = e.target.closest('button'); if (b && !busy) ask(b.textContent); };
$('play').onclick = () => { if (!playing && cur >= frames.length - 1 && !busy) go(0); setPlay(!playing); t0 = performance.now(); };
$('back').onclick = () => { setPlay(false); go(cur - 1); }; $('fwd').onclick = () => { setPlay(false); go(cur + 1); };
$('seek').oninput = e => { setPlay(false); go(+e.target.value); };

/* ---------- start ---------- */
const boot = async kept => {
  if (kept?.draft) $('msg').value = kept.draft;
  const get = async n => { const r = await fetch(n); if (!r.ok) throw new Error(n); return r; };
  const [meta, map, dj] = await Promise.all(['map.json', 'map-layers.json', 'demo.json'].map(n => get(n).then(r => r.json())));
  const join = (T, k) => T.from(map.flatMap(l => l[k])); // one record per layer, laid end to end
  rms = join(Float32Array, 'usual'); headRms = join(Float32Array, 'headUsual'); area = join(Uint8Array, 'area'); sel = join(Uint8Array, 'choosy');
  base = meta.base; $('mapNote').textContent = meta.note; layout(sel);
  if (gl) initGL(); else { $('nowWhat').textContent = ''; status('This browser has WebGL turned off, so the neuron view is blank. The other panels still work.'); }
  dj.forEach(addToken);
  sizer.observe(stage); setPlay(playing); go(calm ? 8 : 0); requestAnimationFrame(draw);
};
const start = k => boot(k).catch(e => status(`The recording did not load (${e.message}). Reload the page to try again.`));
const hot = window.claude?.hot; hot?.snapshot?.(() => ({ draft: $('msg').value }));
hot?.ready ? hot.ready(start) : start(hot?.data);
}
