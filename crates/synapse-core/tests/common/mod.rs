//! The real model file and the supplied fixtures.
//! Run `cargo xtask fetch-model` once first.

use std::sync::LazyLock;

use serde_json::Value;
use synapse_core::{Model, TokenId};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");

pub static FILE: LazyLock<Vec<u8>> = LazyLock::new(|| {
    std::fs::read(format!("{ROOT}models/SmolLM2-135M-Instruct.Q4_1.gguf"))
        .expect("the model is missing: run `cargo xtask fetch-model`")
});
pub static MODEL: LazyLock<Model> = LazyLock::new(|| Model::from_gguf(FILE.clone()).unwrap());

pub fn fixture(name: &str) -> Value {
    let text = std::fs::read_to_string(format!("{ROOT}fixtures/{name}.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

pub fn numbers(value: &Value) -> Vec<TokenId> {
    serde_json::from_value(value.clone()).unwrap()
}
