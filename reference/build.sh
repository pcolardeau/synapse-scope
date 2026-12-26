python3 -m ziglang cc -target wasm32-wasi -mexec-model=reactor -O3 -ffast-math -msimd128 -s -Wl,--initial-memory=67108864,--max-memory=536870912 engine.c -o site/engine.wasm
