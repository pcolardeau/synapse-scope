// Runs the model off the main thread and reports what every part of it did, token by token.
importScripts('lm.js');
let engine, tok, rms, headRms, area, sel, run = 0, turn = 0, lastTurnPos = 0;
const { L, F, H, D, T } = DIM, LENS = [5, 10, 15, 20, 25, 28, 30];
const breathe = () => new Promise(r => setTimeout(r));

let letters; // characters such as emoji span several tokens; each appears on its last one
function snapshot(id, role) {
  const act = new Int8Array(L * F), head = new Uint8Array(L * H), n = engine.pos, att = new Uint8Array(L * H * n);
  // stored as a signed square root: 127 stands for 60 times the neuron's usual (root-mean-square) strength
  for (let i = 0; i < act.length; i++) { const z = engine.act[i] / rms[i]; act[i] = Math.sign(z) * Math.min(127, Math.round(Math.sqrt(Math.abs(z) / 60) * 127)); }
  for (let h = 0; h < L * H; h++) {
    head[h] = Math.min(255, engine.head[h] / headRms[h] * 85);
    for (let p = 0; p < n; p++) att[h * n + p] = engine.att[h * T + p] * 255;
  }
  const name = ([i, p]) => [tok.text(i), p], top = engine.top(5).map(name), picks = engine.top(64);
  const lens = LENS.map(l => l === L ? [l, ...top[0]] : [l, ...name(engine.lens(engine.res.slice(l * D, (l + 1) * D), 1)[0])]);
  for (let i = 0; i < picks.length; i++) [engine.topi[i], engine.topp[i]] = picks[i];
  return { id, text: role === 3 ? '' : letters.decode(new Uint8Array(tok.bytes(id)), { stream: true }), role, pos: n - 1, act, head, att, top, lens };
}
function send(m) { postMessage(m, m.frame ? [m.frame.act.buffer, m.frame.head.buffer, m.frame.att.buffer] : []); }

async function ask({ limit = 120, text, silenced, fresh, again }) {
  const me = ++run;
  engine.gain.fill(1);
  for (let i = 0; i < area.length; i++) if (sel[i] > 127 && silenced.includes(area[i])) engine.gain[i] = 0; // only the most specialized
  if (again) engine.pos = lastTurnPos;
  if (fresh || engine.pos > T - 190 || tok.chat(text, false).ids.length > T - engine.pos - 130) engine.pos = 0;
  lastTurnPos = engine.pos;
  const first = engine.pos === 0, { ids, role } = tok.chat(text, first);
  // a very long message keeps its beginning
  const room = T - engine.pos - 130;
  if (ids.length > room) { const cut = ids.length - room, at = role.lastIndexOf(1) + 1 - cut; ids.splice(at, cut); role.splice(at, cut); }
  letters = new TextDecoder(); send({ type: 'start', first });
  for (let i = 0; i < ids.length; i++) {
    const last = i === ids.length - 1, show = role[i] === 1 || last;
    engine.forward(ids[i], show);
    if (show) send({ type: 'frame', frame: snapshot(ids[i], last ? 3 : 1) });
    await breathe(); if (me !== run) { engine.pos = lastTurnPos; return; }
  }
  letters = new TextDecoder();
  const said = []; // the likeliest word, with recent ones marked down 25% to avoid loops. No randomness, so the same question gives the same reply
  while (said.length < limit && engine.pos < T - 4) {
    const id = engine.sample(0, said.slice(-40));
    if (id === 2 || id === 0) break;
    said.push(id); engine.forward(id, true);
    send({ type: 'frame', frame: snapshot(id, 2) });
    await breathe(); if (me !== run) break;
  }
  // close the reply so the next question follows on properly
  engine.forward(2, false); for (const id of tok.encode('\n')) engine.forward(id, false);
  if (me === run) send({ type: 'done', capped: said.length === limit });
}

onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'load') {
      tok = new Tokenizer(m.tok); ({ rms, headRms, area, sel } = m);
      engine = await Engine.create(m.wasm, m.weights);
      send({ type: 'ready' });
    }
    if (m.type === 'ask') await ask(m);
    if (m.type === 'stop') { run++; send({ type: 'done' }); }
    if (m.type === 'pushes') {
      const w = s => engine.pushes(m.layer, m.n, s, 8).map(([i]) => tok.text(i));
      const keep = engine.top(64), up = w(1), down = w(-1);
      keep.forEach(([i, p], k) => { engine.topi[k] = i; engine.topp[k] = p; });
      send({ type: 'pushes', key: m.key, up, down });
    }
  } catch (e) { send({ type: 'error', message: String(e.message || e) }); }
};
