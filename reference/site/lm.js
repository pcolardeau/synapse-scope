// Tokenizer and engine wrapper for SmolLM2-135M. Runs in a Web Worker (worker.js) and in Node.
const DIM = { L: 30, D: 576, F: 1536, H: 9, V: 49152, T: 512 };

class Tokenizer {
  constructor({ tokens, merges }) {
    this.tokens = tokens;
    this.ids = new Map(tokens.map((t, i) => [t, i]));
    this.rank = new Map(merges.map((m, i) => [m, i]));
    // GPT-2 byte alphabet: every byte gets a printable character
    const keep = [];
    for (const [a, b] of [[33, 126], [161, 172], [174, 255]]) for (let i = a; i <= b; i++) keep.push(i);
    this.b2c = []; this.c2b = new Map();
    let extra = 0;
    for (let b = 0; b < 256; b++) {
      const c = String.fromCharCode(keep.includes(b) ? b : 256 + extra++);
      this.b2c[b] = c; this.c2b.set(c, b);
    }
  }
  encode(text) {
    const out = [], enc = new TextEncoder();
    // digits are always split one by one, then the usual GPT-2 word pattern
    for (const part of text.split(/(\p{N})/u)) {
      if (!part) continue;
      const words = /^\p{N}$/u.test(part) ? [part] : part.match(/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu) || [];
      for (const w of words) {
        let s = [...enc.encode(w)].map(b => this.b2c[b]);
        while (s.length > 1) {
          let best = Infinity, at = -1;
          for (let i = 0; i < s.length - 1; i++) {
            const r = this.rank.get(s[i] + ' ' + s[i + 1]);
            if (r !== undefined && r < best) { best = r; at = i; }
          }
          if (at < 0) break;
          s.splice(at, 2, s[at] + s[at + 1]);
        }
        for (const p of s) out.push(this.ids.get(p) ?? 0);
      }
    }
    return out;
  }
  bytes(id) { return id < 17 ? [...new TextEncoder().encode(this.tokens[id])] : [...this.tokens[id]].map(c => this.c2b.get(c) ?? 63); }
  text(id) { return new TextDecoder().decode(new Uint8Array(this.bytes(id))); }
  // [ids, parts]: part 0 = hidden template, 1 = the person's words
  chat(user, first) {
    const e = s => this.encode(s), ids = [], role = [];
    const add = (a, r) => { for (const i of a) { ids.push(i); role.push(r); } };
    if (first) { add([1, ...e('system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face'), 2, ...e('\n')], 0); }
    add([1, ...e('user\n')], 0); add(e(user), 1); add([2, ...e('\n'), 1, ...e('assistant\n')], 0);
    return { ids, role };
  }
}

class Engine {
  static async create(wasm, weights) {
    const { instance } = await WebAssembly.instantiate(wasm, {});
    const x = instance.exports, e = new Engine();
    x._initialize?.();
    const n = weights.reduce((a, w) => a + w.byteLength, 0);
    const base = x.weights(n); let p = base;
    for (const w of weights) { new Uint8Array(x.memory.buffer).set(new Uint8Array(w.buffer || w, w.byteOffset || 0, w.byteLength), p); p += w.byteLength; }
    e.buf = x.weights(DIM.D * 4); // scratch space, taken before the views below: growing memory would detach them
    if (!x.setup(base, n)) throw new Error('The model file is the wrong size.');
    const { L, D, F, H, T } = DIM, f = (q, n) => new Float32Array(x.memory.buffer, q, n);
    e.x = x; e.pos = 0;
    e.act = f(x.pAct(), L * F); e.att = f(x.pAtt(), L * H * T); e.res = f(x.pRes(), (L + 1) * D);
    e.head = f(x.pHead(), L * H); e.gain = f(x.pGain(), L * F);
    e.topi = new Int32Array(x.memory.buffer, x.pTopI(), 64); e.topp = f(x.pTopP(), 64);
    return e;
  }
  forward(id, want) { this.x.forward(id, this.pos++, want ? 1 : 0); }
  top(k) { return Array.from({ length: k }, (_, i) => [this.topi[i], this.topp[i]]); }
  sample(temp, recent, rnd = Math.random) {
    const seen = new Set(recent);
    const c = this.top(40).map(([i, p]) => [i, (seen.has(i) ? p * 0.75 : p)]);
    if (temp <= 0) return c.reduce((a, b) => b[1] > a[1] ? b : a)[0];
    const w = c.map(([, p]) => Math.pow(p, 1 / temp)), s = w.reduce((a, b) => a + b, 0);
    let r = rnd() * s * 0.95;
    for (let i = 0; i < w.length; i++) if ((r -= w[i]) <= 0) return c[i][0];
    return c[0][0];
  }
  lens(residual, k) { this.x.lens(this.scratch(residual), k); return this.top(k); }
  scratch(v) { new Float32Array(this.x.memory.buffer, this.buf, DIM.D).set(v); return this.buf; }
  pushes(l, n, sign, k) { this.x.pushes(l, n, sign, k); return this.top(k); }
}
if (typeof module !== 'undefined') module.exports = { DIM, Tokenizer, Engine };
