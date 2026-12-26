# Reference implementation

The working C and JavaScript version. Read-only: port from it, do not edit it.

- `engine.c`: inference engine. `build.sh` compiles it to `site/engine.wasm` with `ziglang` from pip.
- `site/`: the page. `lm.js` (tokenizer, sampler), `worker.js` (chat loop, frames), `app.js` (interface, WebGL).
- `probes.js`, `probe.js`, `map.py`, `pack.py`, `tojson.js`: how the area map was made.
- `golden.js`: how most fixtures were made. `prep.py` repacks the GGUF into the older weight layout the page uses.

To run the page you also need `weights-0.bin` to `weights-3.bin` and `tok.json`, which `prep.py` and `pack.py` produce. The scripts are working files with paths relative to one folder, kept as a record of the method. `pack.py`, `demo.js` and `wk.js` use an earlier binary map format that `tojson.js` converts to JSON. The Rust version loads the GGUF directly and needs none of this.
