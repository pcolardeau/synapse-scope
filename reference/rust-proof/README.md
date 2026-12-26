# Rust proof

A small native engine written from SPEC.md to check that the document is correct. It compares itself with `fixtures/`. Scalar, slow, test-quality code: use it to compare numbers, not as the design.

    cargo run --release -- <path to model.gguf> ../../fixtures ../site/map-layers.json
