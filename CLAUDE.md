# Synapse Scope
Read SPEC.md before changing anything. Fixtures outrank the spec, which outranks reference/.

- Test: `cargo test --workspace` (needs `cargo xtask fetch-model` once)
- Run: `trunk serve` in crates/synapse-web
- Local version (Ollama): `cargo xtask build-local`, then `Synapse Scope.cmd`
- Lint: `cargo clippy --workspace --all-targets -- -D warnings`
- Before pushing code: `cargo xtask check` runs what CI runs, one step at a time

Rules
- Never commit model files. Never edit fixtures/ or reference/.
- Never loosen a tolerance to pass a test. Report it.
- Code counts layers from 0. The UI counts from 1.
- Do not describe brightness as importance.
- Explain the steps before starting a milestone.
