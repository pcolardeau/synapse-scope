//! The loaded model: the file's bytes, where each tensor is, and the tokenizer.

use std::ops::Range;

use crate::dims::{HEAD_SIZE, HEADS, KV_HEADS, LAYERS, NEURONS, ROPE_BASE, VOCABULARY, WIDTH};
use crate::gguf::{GgufError, Header, TensorKind};
use crate::tokenizer::{Tokenizer, TokenizerError};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Gguf(#[from] GgufError),
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    #[error("this is a different model: {key} is {found}, not {expected}")]
    DifferentModel {
        key: &'static str,
        expected: String,
        found: String,
    },
    #[error("tensor {0} is missing or has the wrong shape")]
    Tensor(String),
    #[error("expected {expected} tensors, found {found}")]
    TensorCount { expected: usize, found: usize },
}

/// Where one layer's tensors are in the file.
#[derive(Debug, Clone)]
#[expect(dead_code, reason = "the engine reads these from milestone 2 on")]
pub(crate) struct LayerTensors {
    pub attn_norm: Range<usize>,
    pub attn_q: Range<usize>,
    pub attn_k: Range<usize>,
    pub attn_v: Range<usize>,
    pub attn_output: Range<usize>,
    pub ffn_norm: Range<usize>,
    pub ffn_gate: Range<usize>,
    pub ffn_up: Range<usize>,
    pub ffn_down: Range<usize>,
}

#[derive(Debug)]
#[expect(dead_code, reason = "the engine reads the tensors from milestone 2 on")]
pub struct Model {
    bytes: Vec<u8>,
    token_embd: Range<usize>,
    output_norm: Range<usize>,
    layers: Vec<LayerTensors>,
    tokenizer: Tokenizer,
}

impl Model {
    /// Takes ownership of the file, so the weights are never copied.
    pub fn from_gguf(bytes: Vec<u8>) -> Result<Self, ModelError> {
        let header = Header::parse(&bytes)?;
        check_dimensions(&header)?;

        let find = |name: String, kind: TensorKind, shape: &[usize]| {
            header
                .tensors
                .get(&name)
                .filter(|t| t.kind == kind && t.shape == shape)
                .map(|t| t.bytes.clone())
                .ok_or(ModelError::Tensor(name))
        };
        let layers = (0..LAYERS)
            .map(|l| {
                let norm = |part| find(format!("blk.{l}.{part}.weight"), TensorKind::F32, &[WIDTH]);
                let matrix = |part, columns, rows| {
                    let name = format!("blk.{l}.{part}.weight");
                    find(name, TensorKind::Q4_1, &[columns, rows])
                };
                let kv_width = KV_HEADS * HEAD_SIZE;
                Ok(LayerTensors {
                    attn_norm: norm("attn_norm")?,
                    attn_q: matrix("attn_q", WIDTH, WIDTH)?,
                    attn_k: matrix("attn_k", WIDTH, kv_width)?,
                    attn_v: matrix("attn_v", WIDTH, kv_width)?,
                    attn_output: matrix("attn_output", WIDTH, WIDTH)?,
                    ffn_norm: norm("ffn_norm")?,
                    ffn_gate: matrix("ffn_gate", WIDTH, NEURONS)?,
                    ffn_up: matrix("ffn_up", WIDTH, NEURONS)?,
                    ffn_down: matrix("ffn_down", NEURONS, WIDTH)?,
                })
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        let token_embd = find(
            "token_embd.weight".into(),
            TensorKind::Q8_0,
            &[WIDTH, VOCABULARY],
        )?;
        let output_norm = find("output_norm.weight".into(), TensorKind::F32, &[WIDTH])?;

        // A separate output head, for example, would change the results without a word.
        let expected = 2 + 9 * LAYERS;
        if header.tensors.len() != expected {
            return Err(ModelError::TensorCount {
                expected,
                found: header.tensors.len(),
            });
        }

        let tokenizer = Tokenizer::new(
            header.strings("tokenizer.ggml.tokens")?,
            header.strings("tokenizer.ggml.merges")?,
        )?;
        Ok(Self {
            bytes,
            token_embd,
            output_norm,
            layers,
            tokenizer,
        })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
}

fn check_dimensions(header: &Header) -> Result<(), ModelError> {
    fn same<T: PartialEq + ToString>(
        key: &'static str,
        found: T,
        expected: T,
    ) -> Result<(), ModelError> {
        if found == expected {
            return Ok(());
        }
        Err(ModelError::DifferentModel {
            key,
            expected: expected.to_string(),
            found: found.to_string(),
        })
    }

    for (key, expected) in [
        ("general.architecture", "llama"),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "smollm"),
    ] {
        same(key, header.string(key)?, expected)?;
    }
    for (key, expected) in [
        ("llama.block_count", LAYERS),
        ("llama.embedding_length", WIDTH),
        ("llama.feed_forward_length", NEURONS),
        ("llama.attention.head_count", HEADS),
        ("llama.attention.head_count_kv", KV_HEADS),
        ("llama.rope.dimension_count", HEAD_SIZE),
        ("llama.vocab_size", VOCABULARY),
    ] {
        same(key, header.u32(key)? as usize, expected)?;
    }
    for (key, expected) in [
        ("llama.rope.freq_base", ROPE_BASE),
        (
            "llama.attention.layer_norm_rms_epsilon",
            crate::dims::NORM_EPSILON,
        ),
    ] {
        same(key, header.f32(key)?, expected)?;
    }
    Ok(())
}
