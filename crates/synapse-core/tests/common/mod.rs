//! The real model file and the supplied fixtures.
//! Run `cargo xtask fetch-model` once first.

#![allow(dead_code)] // each test file uses a part of this

use std::sync::LazyLock;

use serde_json::Value;
use synapse_core::{AreaMap, Model, TokenId};

/// Natively the model is read when needed. A browser test has no files, so there it is built in.
#[cfg(not(target_arch = "wasm32"))]
pub static FILE: LazyLock<Vec<u8>> = LazyLock::new(|| {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/SmolLM2-135M-Instruct.Q4_1.gguf"
    ))
    .expect("the model is missing: run `cargo xtask fetch-model`")
});
#[cfg(target_arch = "wasm32")]
pub static FILE: LazyLock<Vec<u8>> =
    LazyLock::new(|| include_bytes!("../../../../models/SmolLM2-135M-Instruct.Q4_1.gguf").to_vec());

pub static MODEL: LazyLock<Model> = LazyLock::new(|| Model::from_gguf(FILE.clone()).unwrap());

pub fn fixture(name: &str) -> Value {
    let text = match name {
        "tokenizer" => include_str!("../../../../fixtures/tokenizer.json"),
        "chat_template" => include_str!("../../../../fixtures/chat_template.json"),
        "forward" => include_str!("../../../../fixtures/forward.json"),
        "llama_cpp_forward" => include_str!("../../../../fixtures/llama_cpp_forward.json"),
        "generate" => include_str!("../../../../fixtures/generate.json"),
        "pushes" => include_str!("../../../../fixtures/pushes.json"),
        "attribution" => include_str!("../../../../fixtures/attribution.json"),
        _ => panic!("no fixture called {name}"),
    };
    serde_json::from_str(text).unwrap()
}

pub fn numbers(value: &Value) -> Vec<TokenId> {
    serde_json::from_value(value.clone()).unwrap()
}

pub fn area_map() -> AreaMap {
    AreaMap::from_json(include_str!("../../../../assets/area-map.json")).unwrap()
}

/// Runs each case on its own thread, since each is slow. A browser test has one thread.
pub fn each<T: Sync>(cases: &[T], test: impl Fn(&T) + Sync) {
    if cfg!(target_arch = "wasm32") {
        return cases.iter().for_each(test);
    }
    std::thread::scope(|scope| {
        for case in cases {
            scope.spawn(|| test(case));
        }
    });
}
