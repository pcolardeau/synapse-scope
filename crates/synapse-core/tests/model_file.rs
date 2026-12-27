//! Tests against the real model file and the supplied fixtures.

mod common;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::{console_log as println, wasm_bindgen_test as test};
#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_dedicated_worker);

use common::{FILE, MODEL, fixture, numbers};
use synapse_core::chat::{Prompt, TokenRole};
use synapse_core::{Model, ModelError, Utf8Stream};

#[test]
fn tokenizer_matches_the_fixture() {
    let cases = fixture("tokenizer");
    let cases = cases.as_array().unwrap();
    assert_eq!(cases.len(), 20);
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let ids = MODEL.tokenizer().encode(text).unwrap();
        assert_eq!(ids, numbers(&case["ids"]), "{text:?}");
    }
}

#[test]
fn chat_template_matches_the_fixture() {
    let expected = fixture("chat_template");
    for (turn, message, first) in [
        ("first", "What is 12 plus 30?", true),
        ("followup", "And 5 more?", false),
    ] {
        let prompt = Prompt::new(MODEL.tokenizer(), message, first).unwrap();
        let roles: Vec<u32> = prompt
            .roles
            .iter()
            .map(|r| u32::from(*r == TokenRole::User))
            .collect();
        assert_eq!(prompt.ids, numbers(&expected[turn]["ids"]), "{turn}");
        assert_eq!(roles, numbers(&expected[turn]["role"]), "{turn}");
    }
}

#[test]
fn text_survives_encoding_and_streaming() {
    for case in fixture("tokenizer").as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let mut stream = Utf8Stream::default();
        let back: String = numbers(&case["ids"])
            .iter()
            .map(|&id| stream.push(MODEL.tokenizer().bytes(id).unwrap()))
            .collect();
        assert_eq!(back, text);
    }
}

#[test]
fn special_tokens_and_bad_ids_decode_safely() {
    let tokenizer = MODEL.tokenizer();
    assert_eq!(tokenizer.text(1).as_deref(), Some("<|im_start|>"));
    assert_eq!(tokenizer.text(2).as_deref(), Some("<|im_end|>"));
    assert_eq!(tokenizer.text(49_152), None);
    // The vocabulary has no token for this control character.
    assert_eq!(tokenizer.encode("\u{4}").unwrap(), [0]);
}

#[test]
fn a_shortened_model_is_an_error() {
    let n = FILE.len();
    for length in [0, 100, 1_000_000, n / 2, n - 1] {
        let error = Model::from_gguf(FILE[..length].to_vec()).unwrap_err();
        assert!(matches!(error, ModelError::Gguf(_)), "{length}: {error}");
    }
}

/// Changes the bytes `offset` past the end of the first `name` in the file.
fn patched(name: &str, offset: usize, bytes: &[u8]) -> Result<Model, ModelError> {
    let mut file = FILE.clone();
    let at = file
        .windows(name.len())
        .position(|w| w == name.as_bytes())
        .unwrap();
    let start = at + name.len() + offset;
    file[start..start + bytes.len()].copy_from_slice(bytes);
    Model::from_gguf(file)
}

#[test]
fn a_different_model_is_refused() {
    // A metadata value follows its name and a four-byte type.
    let error = patched("llama.block_count", 4, &12u32.to_le_bytes()).unwrap_err();
    assert_eq!(
        error.to_string(),
        "this is a different model: llama.block_count is 12, not 30"
    );
    let error = patched("llama.rope.freq_base", 4, &10_000f32.to_le_bytes()).unwrap_err();
    assert!(matches!(error, ModelError::DifferentModel { .. }));
    // A tensor's name is followed by its dimension count, then its row length.
    let error = patched("blk.3.ffn_down.weight", 4, &576u64.to_le_bytes()).unwrap_err();
    assert_eq!(error, ModelError::Tensor("blk.3.ffn_down.weight".into()));
}
