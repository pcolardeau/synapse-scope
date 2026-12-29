# Synapse Scope: Rust specification

Build a Rust version of an existing, working LLM visualizer. A small chat model (SmolLM2-135M-Instruct) runs live in the browser while the page shows every MLP neuron and attention head firing on each token.

**The browser version was removed after 1.3.0.** `synapse-web`, `synapse-worker`, the opening recording, `split-model`, `dist` and `pages.yml` no longer exist, so what this document says about them is history. The engine, its numbers and its tests still follow it.

This document is written for Claude Code. The working C and JavaScript version is in `reference/`, with test data in `fixtures/`. Port from it. Do not redesign what already works. `reference/rust-proof/` is a small native Rust engine written from this document to test it. Use it to compare numbers, not as the design: it is scalar, slow and was not written for production.

## 0. How to use this document

**Order of authority when sources disagree**

1. `fixtures/` (measured behavior)
2. This specification
3. `reference/` source code

If fixtures and this document disagree, stop and report it. Do not adjust a fixture or loosen a tolerance to make a test pass.

**Working rules**

- Work through the milestones in section 13 in order. Each has a gate. Do not start the next one until its gate passes.
- Before each milestone, state the steps you will take. Then execute them.
- The model file must never be committed to git.
- Do not claim a check passed unless you ran it. If something cannot run in your environment, say so.
- Dependency versions in section 4 were current on 2026-12-26. Use them as minimums and commit `Cargo.lock`.

**Owner decisions, with defaults**

| Decision | Default if not told otherwise |
|---|---|
| Repository and crate prefix | `synapse-scope`, `synapse-*` |
| License for this code | MIT |
| GitHub owner | Ask before creating a remote or pushing |
| Public or private repo | Ask. Do not create a public repo without a yes |

## 1. Goals and non-goals

**Goals**

- G1. All inference, tokenizing, analysis, state and UI logic in Rust. The only JavaScript is what `wasm-bindgen` and Trunk generate.
- G2. Same features as the reference (section 9), plus one new view: "What drove this word" (section 8).
- G3. Runs entirely in the browser. No server, no telemetry. Messages never leave the page.
- G4. One command to build, one to test. Deploys to GitHub Pages from GitHub Actions.
- G5. A native CLI that shares the engine, for testing and for rebuilding the area map.

**Non-goals**

- Support for other models or quantizations. Constants may be fixed to this model.
- GPU inference, multi-threaded WebAssembly, training or fine-tuning.
- Accounts, saved conversations or sharing.

## 2. What the display means

These facts must survive into the UI text and README. Do not strengthen them.

- Weights are fixed. All are used on every token. What varies is **activations**. The app shows activations.
- Each neuron maps to 1,728 specific weights: 576 `ffn_gate`, 576 `ffn_up` and 576 `ffn_down`.
- Brightness is a neuron's strength relative to its own usual level. **It is not importance.** Section 8 addresses influence.
- The brain shape is drawn. A language model has no physical layout.
- The areas were derived by running 60 chats on six topics and filing each neuron under the topic it responded to most. In 24 held-out chats the matching area lit up most every time (24 of 24). About half the neurons (23,063 of 46,080) showed no clear favorite and are labeled General.
- Silencing an area turns off its most specialized neurons, 0.74% to 3.15% of all neurons depending on the area. In a small test of one prompt per area, silencing Code, Numbers and Feelings removed the matching skill while an equal number of random neurons mostly did not. The effect was weak for Places and for Body and nature.
- Findings about individual neurons do not transfer to other models.

## 3. Architecture

```
 Browser main thread                         Web Worker
+------------------------------+            +------------------------------+
| synapse-web (Leptos, CSR)    |  Command   | synapse-worker               |
|  state, playback, panels     | ---------> |  model download and checksum |
|  WebGL2 renderer             |            |  chat loop, cancellation     |
|  reads demo + area map       | <--------- |  frame capture               |
+------------------------------+   Event    +--------------+---------------+
                                 (transferable             |
                                  buffers)        +--------v---------+
 Native                                           | synapse-core     |
+------------------------------+                  |  GGUF, tokenizer |
| synapse-cli                  | ---------------> |  engine, sampler |
|  fetch, chat, bench, probe,  |                  |  frames, lens,   |
|  build-map, record-demo      |                  |  attribution     |
+------------------------------+                  +------------------+
```

```
synapse-scope/
  Cargo.toml                 workspace, edition 2024
  rust-toolchain.toml        pinned stable + wasm32-unknown-unknown, rustfmt, clippy
  .cargo/config.toml         xtask alias only; do not enable simd128 globally
  .gitignore                 /target /dist /models *.gguf *.whl
  LICENSE  NOTICE  README.md  CLAUDE.md  SPEC.md
  assets/                    area-map.json  area-meta.json  demo.json  probes.json
  crates/
    synapse-core/            no web dependencies, no I/O
    synapse-protocol/        Command, Event, Frame; shared by web and worker
    synapse-worker/          wasm binary, runs in the worker
    synapse-web/             wasm binary, UI and renderer; index.html, styles.css
    synapse-cli/             native binary
    xtask/                   fetch-model, split-model, dist
  fixtures/                  provided, read-only
  reference/                 provided, read-only
  .github/workflows/         ci.yml  pages.yml
```

`synapse-core` must compile for native and `wasm32-unknown-unknown` with no feature flags needed by callers.

**Why these choices**

| Choice | Reason | Trade-off |
|---|---|---|
| Own engine, not `candle` or `llama.cpp` bindings | Needs every activation, attention weight and per-neuron gain; the whole engine is small | Fixed to one architecture |
| Leptos client-side rendering | Real HTML gives selectable tokens, accessibility and reuse of the existing CSS | Larger wasm than hand-written DOM code |
| Raw WebGL2 through `web-sys` | One draw call of 46,350 points; no engine needed | Verbose setup code |
| Single-threaded worker | Wasm threads need cross-origin isolation headers, which GitHub Pages does not let you set | Slower than native |
| Load the GGUF directly | One source for weights and tokenizer, one checksum | Needs a small GGUF parser |

## 4. Dependencies

A native `cargo check` of the non-dev crates below passed on Rust 1.100.1. It was **not** compiled for `wasm32`. Verify that in milestone 0. Nothing in this document has been tested as Rust in a browser.

| Crate | Version | Used by |
|---|---|---|
| `leptos` (feature `csr`) | 0.8.23 | web |
| `wasm-bindgen`, `web-sys`, `js-sys` | 0.2.131, 0.3.108, 0.3.108 | web, worker |
| `wasm-bindgen-futures` | 0.4.81 | web, worker |
| `serde`, `serde_json` | 1 | protocol, all |
| `half`, `bytemuck` | 2.7, 1.25 | core |
| `fancy-regex` | 0.22 | core (needs lookahead) |
| `sha2` | 0.11 | worker, xtask |
| `thiserror`, `anyhow` | 2, 1 | libraries, binaries |
| `clap`, `rayon` | 4.6, 1.12 | cli |
| `ureq`, `zip` | 3.6, 9.10 | xtask |
| `wasm-bindgen-test`, `criterion` | 0.3.81, 0.8 | dev only |
| Trunk (tool) | 0.22.3, needs Rust 1.96.1+ | build |

Add nothing else without a stated reason.

## 5. Model file

| Item | Value |
|---|---|
| Model | SmolLM2-135M-Instruct by Hugging Face, Apache-2.0 |
| File | `SmolLM2-135M-Instruct.Q4_1.gguf`, 98,362,432 bytes |
| GGUF SHA-256 | `b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53` |
| Source | PyPI wheel `llm-smollm2` 0.1.2, path inside: `llm_smollm2/SmolLM2-135M-Instruct.Q4_1.gguf` |
| Wheel URL | `https://files.pythonhosted.org/packages/06/be/9df8343f073e455d94f4acda2c211e84dec4d2879ee959c8dfbaa40d7d1b/llm_smollm2-0.1.2-py3-none-any.whl` |
| Wheel SHA-256 | `bcc81830d10ce7d9e76640cad826a4b79ed3e4547c78a0be5c4f2fb0e2448c70` (92,871,040 bytes) |

`cargo xtask fetch-model` downloads the wheel, checks its hash, extracts the GGUF to `models/`, and checks that hash. It does nothing if a valid file is already there. Do not substitute another Q4_1 conversion: the fixtures belong to this exact file.

`cargo xtask split-model` writes `model-0.bin` to `model-3.bin` and `model.json` (`{ total, sha256, parts: [{ name, size, sha256 }] }`). Parts are the GGUF bytes cut into four, about 24.6 MB each. Splitting gives parallel downloads and stays well under GitHub's 100 MiB per-file block.

### 5.1 Constants

| Name | Value | | Name | Value |
|---|---|---|---|---|
| Layers `L` | 30 | | Vocabulary `V` | 49,152 |
| Width `D` | 576 | | Context used `T` | 512 (the model allows 8,192) |
| MLP neurons per layer `F` | 1,536 | | RoPE base | 100,000 |
| Heads `H` / KV heads | 9 / 3 | | RMSNorm epsilon | 1e-5 |
| Head size | 64 | | Output head | tied to `token_embd` |

Derived: 46,080 neurons, 270 heads. Read these from GGUF metadata at load and return an error if they differ.

### 5.2 Tensors

272 tensors. Names: `token_embd.weight`, `output_norm.weight`, and per layer `blk.{l}.` + `attn_norm`, `ffn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down` (all `.weight`).

- Norms are F32. `token_embd` is Q8_0. The rest are Q4_1.
- GGUF lists the row length first. `ffn_down` is `[1536, 576]`: 576 rows (outputs) of 1,536 (inputs).
- Respect the GGUF data alignment. Do not assume tensors are aligned for `f32`: read with `from_le_bytes` or copy.

**Q4_1 block, 20 bytes per 32 values:** `f16` scale `d`, `f16` minimum `m`, then 16 bytes. Low nibbles hold values 0 to 15, high nibbles 16 to 31. Value = `d * q + m`.

**Q8_0 block, 34 bytes per 32 values:** `f16` scale `d`, then 32 `i8`. Value = `d * q`.

Note: an earlier draft of the reference wrongly assumed `f32` scales. They are `f16`.

## 6. Engine (`synapse-core`)

### 6.1 Public API

Shape, not exact signatures. Return typed errors, never panic on bad input.

```rust
pub struct Model { /* owns the GGUF bytes, tensor views, tokenizer */ }
impl Model { pub fn from_gguf(bytes: Vec<u8>) -> Result<Self, ModelError>; }

pub struct Session { /* KV cache, captures, gains, position */ }
impl Session {
    pub fn forward(&mut self, model: &Model, token: TokenId, logits: bool) -> Result<(), EngineError>;
    pub fn position(&self) -> usize;
    pub fn rewind(&mut self, position: usize);           // truncate the KV cache
    pub fn set_gains(&mut self, gains: &NeuronGains);
    pub fn activations(&self) -> &[f32];                 // L * F, signed, after gain
    pub fn attention(&self, layer: usize, head: usize) -> &[f32]; // position() entries
    pub fn head_norms(&self) -> &[f32];                  // L * H
    pub fn residual(&self, depth: usize) -> &[f32];      // depth 0 = embedding, 1..=30 = after layer
    pub fn logits(&self) -> &[f32];
}
pub fn lens(model: &Model, residual: &[f32], k: usize) -> Vec<TokenProb>;
pub fn pushes(model: &Model, neuron: NeuronId, sign: Sign, k: usize) -> Vec<TokenProb>;
pub fn attribute(model: &Model, session: &Session, target: TokenId, against: Contrast) -> Attribution;
```

`lens`, `pushes` and `attribute` must not disturb the session's logits. The reference shares buffers here and has to save and restore them. Fix that.

**Indexing:** code, fixtures and storage count layers and neurons from 0. The UI shows layers and heads from 1 and neurons from 0. In lens data, `layer` means "after this many layers" (5 to 30).

### 6.2 Forward pass for one token at position `pos`

1. `x = dequantize(token_embd[token])`. Save as residual 0.
2. For each layer:
   1. `t = rmsnorm(x) * attn_norm`, where `rmsnorm(x) = x / sqrt(mean(x^2) + eps)`.
   2. `q = Wq t`, `k = Wk t`, `v = Wv t`. Apply RoPE to `q` and `k`. Store `k` and `v` in the cache.
   3. For head `h`, with KV head `h / 3`: `scores = q . k / 8` over positions `0..=pos`. Softmax. Save as attention.
   4. `z_h = sum(attention * v)`. Head norm is `|z_h|`, taken before the output projection.
   5. `x' = x + Wo z`
   6. `t = rmsnorm(x') * ffn_norm`
   7. `a = silu(Wgate t) * (Wup t) * gain`. Save `a` as activations. `silu(g) = g / (1 + exp(-g))`.
   8. `x = x' + Wdown a`. Save as residual `l + 1`.
3. If logits are wanted: `logits = E (rmsnorm(x) * output_norm)`.

**RoPE:** rotate consecutive pairs `(2i, 2i+1)` in each 64-wide head by `pos * 100000^(-2i/64)`. The GGUF weights are already permuted for this layout. Do not use the split-half variant.

### 6.3 Matrix multiply

Before each multiply, quantize the input vector to `i8` in blocks of 32: `s = max|x| / 127`, `q = round(x / s)` with ties to even, and keep the block sum. If the block is all zero, use `s = 0`.

- Q4_1 row: `sum over blocks of s * (d * dot(nibbles, q) + m * sum(q))`
- Q8_0 row: `sum over blocks of s * d * dot(weights, q)`

Precompute the 65,536-entry `f16` to `f32` table once.

Provide a scalar version and a `core::arch::wasm32` SIMD version. Mark the SIMD functions `#[target_feature(enable = "simd128")]`. Only `synapse-worker` may link them, so the UI still loads in a browser without SIMD and can show the message in section 9. Verify that the `synapse-web` wasm contains no SIMD, and detect support before starting the worker. The SIMD version widens to `i16` and uses `i32x4_dot_i16x8`, as in `reference/engine.c`. The integer dot products must be **bit-identical** between the two: property-test this with random blocks. Native can rely on autovectorization at first. Keep `unsafe` inside one small module with documented invariants.

### 6.4 Tokenizer

GPT-2 style byte-level BPE from GGUF metadata: `tokenizer.ggml.tokens` (49,152) and `tokenizer.ggml.merges` (48,900).

1. Split on every single Unicode number character (`\p{N}`). Each number character is its own piece.
2. Split the rest with `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
3. Map UTF-8 bytes to the GPT-2 byte alphabet, then repeatedly merge the lowest-rank adjacent pair, leftmost first on ties.

User text is never parsed for special tokens. `<|im_start|>` typed by a user encodes as ordinary text. Ids 0 to 16 are special and decode to their literal names.

Check that the regex engine treats `\s` as JavaScript and llama.cpp do for U+00A0 and U+3000. The fixtures cover both. Rust and JavaScript also differ on U+FEFF (JavaScript matches it) and U+0085 (Rust matches it). Follow JavaScript and add a unit test.

**Streaming decode:** one emoji or non-Latin character can span several tokens. Keep a stateful UTF-8 decoder, reset at the start of the user message and again at the start of the reply. A token that only completes part of a character yields an empty string, and the completing token yields the character.

### 6.5 Chat template

`1` is `<|im_start|>` and `2` is `<|im_end|>`. First turn only:

```
<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n
```

Every turn:

```
<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n
```

Track a role per token: `Template`, `User`. Encode each text segment separately, as the reference does, so boundaries match `fixtures/chat_template.json`.

### 6.6 Choosing the next word

No randomness in the app.

1. Take the 40 most likely tokens.
2. Multiply the probability of any token among the last 40 reply tokens by 0.75.
3. Pick the highest. On an exact tie, keep the higher-ranked original.
4. Stop on token 2 or 0, or at 120 reply tokens. Do not emit the stop token.

The map builder needs temperature sampling. Port `Engine.sample` from `reference/site/lm.js`, with a seeded generator.

## 7. Frames

One frame is captured per visible token: each user token, the final template token (which predicts the first reply word), and each reply token. Other template tokens produce no frame.

```rust
pub struct Frame {
    pub token: TokenId,
    pub text: String,        // streaming-decoded; empty for ReplyStart or a partial character
    pub role: FrameRole,     // User, ReplyStart, Reply
    pub position: u16,       // position in the context
    pub activations: Vec<i8>,// 46,080, encoded below
    pub heads: Vec<u8>,      // 270
    pub attention: Vec<u8>,  // 270 * (position + 1), row per head
    pub lens: Vec<LensRow>,  // depths 5, 10, 15, 20, 25, 28, 30
    pub drivers: Option<Drivers>, // section 8
}
```

| Field | Encoding |
|---|---|
| Activation | `z = a / usual[i]`; store `sign(z) * min(127, round(sqrt(abs(z) / 60) * 127))`. Decode: `(abs(q) / 127)^2 * 60` |
| Head | `min(255, head_norm / head_usual * 85)`, so 85 means its usual strength |
| Attention | `weight * 255`, truncated |

`usual` and `head_usual` are root-mean-square and mean values from `area-map.json`.

Memory: activations cost 46 KB per frame. Attention averages about 70 KB and reaches 138 KB at position 511. A full context stays under 60 MB.

### 7.1 Worker protocol

```rust
pub enum Command {
    Load { base_url: String, usual: Vec<f32>, head_usual: Vec<f32>, area: Vec<u8>, choosy: Vec<u8> },
    Ask { request: u32, text: String, silenced: Vec<Area>, mode: AskMode }, // New, Fresh, Again
    Stop { request: u32 },
    Pushes { neuron: NeuronId },
}
pub enum Event {
    Progress { received: u64, total: u64 },
    Ready,
    Started { request: u32, restarted: bool },
    Frame { request: u32, frame: Frame },
    Done { request: u32, reason: DoneReason }, // EndOfReply, TokenLimit, ContextFull, Stopped
    Pushes { neuron: NeuronId, toward: Vec<String>, away: Vec<String> },
    Failed { request: Option<u32>, message: String },
}
```

- Every request carries an id. The UI ignores events from an old id.
- Send large arrays as transferred `ArrayBuffer`s, not JSON.
- Yield to the event loop after every token so `Stop` is handled within one token.
- The worker downloads the parts, reports real bytes, writes them into one preallocated buffer, then checks the SHA-256 before use.

### 7.2 Conversation rules

- Context limit is 512 tokens. Start a fresh context when `position > T - 190`, or when the tokenized message will not fit in `T - position - 130`.
- If a message is still too long in a fresh context, keep its beginning and drop the end. Tell the user.
- **Again** rewinds to where the last turn started and asks the same text with the current silencing.
- After a reply, feed token 2 and `\n` so the next turn is well formed.
- **Stop while reading** a message rewinds to the start of that turn and removes its tokens from the UI.
- **Stop during a reply** keeps what was said and closes the turn.

### 7.3 Silencing

Gain is 0 for neurons where `area == silenced && choosy > 127`, otherwise 1. Resulting counts: Code 1,033, Numbers 1,451, Body and nature 654, Places 339, Feelings 653, Stories 499. General cannot be silenced. Assert these counts in a test.

## 8. New view: "What drove this word"

The brain view shows which neurons are active. This one estimates how much each pushed the word the model chose. It uses activations and weights together. It is new: it is not in the reference app, but the math has been validated and has fixtures.

**Definition.** For the final residual `r`, let `s = 1 / sqrt(mean(r^2) + eps)`. For target token `t`:

```
u        = (E[t] - contrast) * output_norm * s        (elementwise)
neuron   = a[l][i] * dot(Wdown[l][:, i], u)
mlp[l]   = sum of neuron contributions in layer l
attn[l]  = dot(residual[l+1] - residual[l] - Wdown[l] a[l], u)
embed    = dot(residual[0], u)
```

`embed + sum(attn) + sum(mlp)` equals `dot(r, u)`. This identity is the main test.

**Contrast matters.** Measured across four prompts, the average overlap between top-10 lists was:

| Contrast | Shared neurons (of 10) | Use |
|---|---|---|
| None | 6.0 | Do not ship. The same few late neurons top every word |
| Mean of all token embeddings | 3.3 | Default: "why this word" |
| Embedding of the runner-up token | 1.2 | Option: "why this word and not that one" |

**Target.** On `ReplyStart` and `Reply` frames, the token actually chosen next, so choose before capturing the frame. If the model chose a stop token, that is the target. On `User` frames, the most likely next token. The runner-up is the most likely token other than the target.

**Capture.** Compute it in the worker while exact activations are available, because stored activations are rounded. Keep the top 12 neurons by absolute contribution, plus `embed`, `attn` and `mlp` by layer and MLP totals by area, for both contrasts.

**UI.** A panel titled "What drove this word", showing the target word, a switch between the two contrasts, a diverging bar for each of the 12 neurons (pushed toward or away), and a compact per-layer bar for attention and MLP. Selecting a neuron selects it in the brain. A toggle recolors the brain by contribution instead of activity.

**Required caption:** "Direct effect only. A neuron can also matter by feeding later layers, which this does not count."

## 9. User interface

Port the layout, text and CSS from `reference/site/index.html` and behavior from `app.js`. Single dark theme. Colors, in area order 0 to 6: `#338ced #e76624 #00a888 #d28e05 #e24d8b #0aac23 #8d8789`. Background `#0b0a0b`.

| Element | Behavior |
|---|---|
| Brain | 46,080 neurons and 270 heads. Drag to turn, click to pick a neuron. Labels for areas, first layer and last layer |
| Transport | Back, play or pause, forward, scrubber, speed (900, 340 or 170 ms per token; default 340) |
| Conversation | One element per token. Current token inverted, future tokens dimmed, earlier tokens highlighted by attention. Click a token to jump to it |
| Attention note | Share of attention going to hidden template tokens |
| Composer | 600 characters max. Send becomes Stop while busy. Four example prompts |
| Areas | Seven bars against each area's own average (the tick). Silence buttons on six. Ask again shows the previous reply for comparison |
| Next word | Best guess at seven depths, with probability |
| Attention heads | 30 by 9 grid. Pick one, or choose from the menu, to see only that head's attention |
| Single neurons | Five strongest on this token. Details: area, strength, tokens that fired it hardest, words it pushes toward and away |
| What drove this word | Section 8 |
| What is real | The facts in section 2 |

**Opening state.** Plays the recording in `assets/demo.json` without loading the model. The model downloads on first send, or from the button in the neuron panel.

Start from `reference/site/demo.json`. Its fields are `text`, `role` (1 User, 2 Reply, 3 ReplyStart), `pos`, `lens` as `[depth, word, probability]`, `act`, `head` and `att`. It has no token ids and no drivers. Convert it for M4. In M5, regenerate it with `synapse record-demo` so it has both. Until then the drivers panel says it needs the live model.

**Layout of the brain.** Port `layout()` from `app.js`: layers run along the long axis, each area is a lobe spanning all layers, more specialized neurons sit further out, General fills the core. Positions must be deterministic.

**Animation.** Each token sweeps through the layers in order, then fades. Port the timing from `draw()`. Upload one dynamic buffer of 46,350 brightness values per frame. Allocate nothing per frame.

**Labels.** "Final" in the next-word panel can differ from the word said, because of the repeat rule in 6.6. Keep the caption that explains it.

**Accessibility**

- All controls reachable by keyboard with visible focus. Targets at least 44 px, except inline tokens.
- The token list acts as one tab stop with arrow keys to move.
- With `prefers-reduced-motion`: no rotation, no sweep, no autoplay.
- Status changes use a live region. Color is never the only signal: areas also have names.
- No horizontal page scroll at 360 px.

**Failure states:** no WebGL2 (panels still work), no wasm SIMD (say so, recording still plays), download failure (keep the typed message, allow retry), checksum mismatch, worker crash.

## 10. Command-line tool

| Command | Purpose |
|---|---|
| `synapse chat "text" [--silence code]` | Print a reply |
| `synapse inspect "text"` | Strongest neurons, lens and drivers per token |
| `synapse bench` | Tokens per second, with and without capture |
| `synapse probe` | Run `assets/probes.json` through the model and store per-chat statistics |
| `synapse build-map` | Turn those statistics into an area map and print the held-out score |
| `synapse record-demo "text" --limit N` | Write a recording |

### 10.1 Area map

`assets/area-map.json` is the supplied `reference/site/map-layers.json`: one record per layer with `area` (0 to 6), `choosy` (0 to 255), `usual` and `headUsual`. **Ship this file.** A rebuilt map goes to a different path until the owner approves it. The `layer` field in this file runs from 1 to 30: use array order.

`assets/area-meta.json` is the supplied `reference/site/map.json`. `base` holds each area's average strength in area order 0 to 6. An area bar shows the mean of `|z|` over the area's neurons, divided by `base`. `note` is page text.

`assets/probes.json` is a conversion of `reference/probes.js`.

Method, from `reference/map.py` and `probe.js`:

1. Six topics, 14 chats each. The first 10 of each build the map, the last 4 are held out.
2. Generate up to 110 tokens per chat at temperature 0.7. Accumulate over user and reply tokens only, never template tokens.
3. `usual` is each neuron's root-mean-square activation over the 60 building chats, floored at 1e-4.
4. For each chat, take the mean of `|a| / usual`.
5. `score = (best topic mean - mean of the other five) / (pooled within-topic standard deviation + 0.02)`
6. Area is the best topic if `score > 1`, else General. `choosy = clamp(score / 4 * 255, 0, 255)`, so `choosy > 127` means a score of about 2 or more.

Expected area counts: 4,984, 5,186, 3,319, 2,453, 4,276, 2,799, 23,063. A rebuild will not match these exactly, because sampling differs. Accept it if at least 22 of 24 held-out chats light their own area most.

## 11. Testing

### 11.1 Fixtures

| File | Contents |
|---|---|
| `tokenizer.json` | 20 strings with ids, all confirmed identical to llama.cpp |
| `chat_template.json` | Ids and roles for a first and a follow-up turn |
| `forward.json` | 4 prompts: top 10 logits, activation and residual norms per layer, 20 strongest neurons, head norms, attention to the first and current position, lens rows |
| `llama_cpp_forward.json` | llama.cpp's top 10 logits for the same prompts |
| `generate.json` | 8 replies, 4 with an area silenced, with prompt ids |
| `pushes.json` | Words three neurons push toward and away |
| `attribution.json` | Section 8 values for 4 prompts, mean contrast |

### 11.2 Tolerances

**Do not require identical generated text.** Compiling the reference with and without `-ffast-math` changed logits by up to 0.39, and one reply differed from its first word. Rounding to `i8` amplifies tiny floating-point differences. Both builds are correct. A native Rust proof written from this spec (`reference/rust-proof/`) showed the same thing: changing only the rounding order moved logits by up to 0.74. The limits below leave room above what was measured.

| Check | Measured variation | Pass if |
|---|---|---|
| Tokenizer, chat template | exact | exact |
| Top-10 logits, max difference, both forward files | 0.39 between reference builds; up to 0.67 (fixtures) and 0.74 (llama.cpp) across 8 valid Rust variants | at most 1.0 |
| Top-10 set overlap | 9 to 10 | at least 8 of 10 |
| Top-1 token | differs on near ties | same when the fixture margin exceeds 1.0 |
| Activation L2 per layer | 2.5% | within 6% |
| 20 strongest neurons, each value | 7.6% | within 15% |
| Forced replay, max gap | 0.36 | at most 0.6 |
| Forced replay, steps agreeing | 85.7% to 100% | at least 80% for replies over 20 tokens; at most 2 misses for shorter ones |
| Pushes, 8 ids each way | exact in the Rust proof | exact |
| Attribution identity | 0.0001 | 0.001 relative |
| Head norms | 12.6% in one build | within 25% |
| Attention, first and current position | 0.049 | within 0.10 absolute |
| Residual L2 | 1.4% in one build | within 4% |
| Lens probability | 0.081 in one build | within 0.2; same top word only when the model is not near a tie |
| Attribution per layer, and total | 0.13 and 0.25 in one build | within 0.4 and 0.8 absolute |

The last five rows were measured on one Rust build only, so treat them as provisional. If a correct build exceeds one, report the numbers to the owner.

**Forced replay** replaces comparing text. Feed the fixture reply one token at a time. At each step apply the repeat rule to the logits (add `ln 0.75` to recent tokens), ignore token 0, and measure how far the fixture token is below the best token.

**Attribution fixtures.** Pass the fixture's `token` as the target. Do not use your own top choice: the France prompt is a near tie (margin 0.03) and correct builds disagree on it. Compare each listed neuron's contribution by id, not the order or membership of the top 10. The fixtures cover the mean contrast only, so test the runner-up contrast with the identity.

### 11.3 Other tests

- **Unit:** GGUF parsing including truncated and corrupt files, block decoding, SIMD against scalar, RoPE, softmax sums to 1, encoding round trips.
- **Rewind:** forward, rewind and replay gives bit-identical logits within one build.
- **Determinism:** the same question in the same build gives the same reply.
- **Un-silencing:** silence, ask again, un-silence, ask again returns the original reply exactly.
- **Protocol:** round trip for every message type.
- **Browser, using Playwright or `wasm-bindgen-test`:** each regression below.

### 11.4 Regressions found in the reference

Each was a real bug, now fixed. Write a test for each.

1. Stopping while a follow-up is being read left orphan tokens that corrupted attention for later turns.
2. Clicking back, the scrubber or a neuron while no frames exist threw an error.
3. Text said the most likely word is always chosen. The repeat rule makes that false.
4. Toggling Silence during a reply mislabeled that reply.
5. Emoji and non-Latin text showed as replacement characters.
6. Stop did nothing while the model was downloading.
7. A failed download hid its error behind progress text and lost the message.
8. Long follow-up messages were cut without notice.

## 12. Performance

Reference numbers: a 2-core cloud machine, wasm SIMD, single thread.

| Measure | Reference | Target |
|---|---|---|
| One token, no capture | about 40 to 45 ms | within 1.25x of the reference on the same machine |
| One token with frame and 6 extra lens rows | about 150 ms | at most 200 ms including attribution |
| Drawing | not measured | 60 fps on a recent laptop, 30 on a mid-range phone |
| Page before the model | about 6.2 MB uncompressed | at most 8 MB uncompressed |

Lens rows cost a full vocabulary multiply each. If attribution breaks the budget, reduce lens depths before cutting activations, and tell the owner.

Build with `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`. Check that `wasm-opt` runs with SIMD enabled.

## 13. Milestones

**M0. Skeleton.** Workspace, toolchain, CI, `fetch-model`.
Gate: every crate builds for its target, a Leptos page and an empty worker exchange one message in a browser, and the model hash verifies.

**M1. Tokenizer and GGUF.**
Gate: `tokenizer.json` and `chat_template.json` pass exactly.

**M2. Engine, native.**
Gate: `forward.json`, `llama_cpp_forward.json`, `generate.json` and `pushes.json` pass within tolerance. `synapse chat` answers sensibly.

**M3. WebAssembly and worker.** SIMD kernels, download, chat loop, cancellation.
Gate: the M2 tests pass in a browser. Speed is reported against section 12.

**M4. Interface at parity.** Everything in section 9 except the new view.
Gate: all regressions in 11.4 pass. Screenshots at 1280, 700 and 360 px compared with the reference.

**M5. What drove this word, and `record-demo`.**
Gate: `attribution.json` passes and the identity holds on every frame of a live chat.

**M6. Map tools.** `probe` and `build-map`.
Gate: a rebuilt map scores at least 22 of 24.

**M7. Release.** README, NOTICE, Pages deployment.
Gate: the deployed site loads the model and answers in a clean browser profile.

**Splitting work across agents.** M0 to M2 are sequential. After M3 fixes the protocol, M4 rendering, M4 panels and M6 can run in parallel. Have an agent that did not write the code review each gate.

## 14. GitHub

**Never commit** the GGUF, the wheel or model parts. GitHub blocks files over 100 MiB and warns above 50 MB, and the GGUF is about 94 MiB.

**`ci.yml`**, on pull requests and `main`: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` for native and wasm crates, tests, `trunk build --release`. Cache the model by its hash.

**`pages.yml`**, on `main` and manual: fetch and split the model, build with `--public-url /<repo>/`, copy the parts into the output, deploy with the official Pages actions. All URLs must be relative or use the public URL. Pin third-party actions to commit hashes and give the workflow only the permissions it needs.

**GitHub Pages limits**

- Site size up to 1 GB. This one is about 110 MB.
- Soft bandwidth limit of 100 GB per month. At roughly 98 MB per first load, that is about 1,000 new visitors a month. If traffic grows, move the parts to other hosting and make the base URL configurable.
- Not intended for running a commercial business site.
- Deployments time out after 10 minutes.

**README** covers: what it shows, a screenshot, a live link, the limits from section 2, how to build and test, how it works, credits.

**NOTICE** credits SmolLM2-135M-Instruct (Hugging Face, Apache-2.0), the `llm-smollm2` package as the download source, and any bundled font. Prefer bundling Hanken Grotesk (SIL Open Font License) over loading it from Google, so the page makes no third-party requests.

**Content Security Policy** through a meta tag: `default-src 'self'`, `script-src 'self' 'wasm-unsafe-eval'`, `worker-src 'self' blob:`, `connect-src 'self'`. Adjust only as far as Trunk's generated loader requires, preferring hashes over `'unsafe-inline'`. This policy also blocks inline styles, which the reference page uses, so move its CSS to `styles.css` and set dynamic styles through the DOM style API.

## 15. Definition of done

- [ ] All gates passed, with real output shown
- [ ] No hand-written JavaScript
- [ ] No `unwrap` or `expect` on input-dependent paths in library crates
- [ ] No model files in git history
- [ ] No network requests after the model loads, confirmed in browser tools
- [ ] UI and README claims match section 2
- [ ] Known limits listed in the README

## 16. Risks

| Risk | Response |
|---|---|
| Trunk worker support or Leptos details differ from expectations | Proven first, in M0. Check current docs rather than memory |
| Rust output drifts beyond tolerance | Compare residuals layer by layer to find the first divergence. Usual causes: RoPE layout, nibble order, rounding mode |
| Phones run out of memory | About 98 MB of weights plus 24 MB of cache plus frames. Avoid a second copy of the weights when loading |
| People read brightness as importance | Section 2 wording, plus the view in section 8 |

## Appendix A. Suggested `CLAUDE.md`

```markdown
# Synapse Scope
Read SPEC.md before changing anything. Fixtures outrank the spec, which outranks reference/.

- Test: `cargo test --workspace` (needs `cargo xtask fetch-model` once)
- Run: `trunk serve` in crates/synapse-web
- Lint: `cargo clippy --workspace --all-targets -- -D warnings`

Rules
- Never commit model files. Never edit fixtures/ or reference/.
- Never loosen a tolerance to pass a test. Report it.
- Code counts layers from 0. The UI counts from 1.
- Do not describe brightness as importance.
- Explain the steps before starting a milestone.
```

## Appendix B. First prompt for Claude Code

```text
Read SPEC.md fully, then look through reference/ and fixtures/.
Before writing code, give me:
1. The steps you will take for milestone M0.
2. Anything in the spec that is ambiguous, contradictory or wrong.
3. Anything you cannot run or verify in this environment.
Then wait for my go-ahead. Do not create a GitHub remote or push until I say so.
```
