//! The loaded model: the file's bytes, where each tensor is, and the tokenizer.

use std::ops::Range;

use crate::attribution::average_embedding;
use crate::dims::{HEAD_SIZE, HEADS, KV_HEADS, LAYERS, NEURONS, ROPE_BASE, VOCABULARY, WIDTH};
use crate::engine::Residual;
use crate::gguf::{GgufError, Header, TensorKind};
use crate::kernel::HalfTable;
use crate::tokenizer::{TokenId, Tokenizer, TokenizerError};

/// The size of the one supported file, `SmolLM2-135M-Instruct.Q4_1.gguf`.
pub const FILE_SIZE: usize = 98_362_432;
/// Its SHA-256. Another conversion of the same model gives different results.
pub const FILE_SHA256: [u8; 32] = [
    0xb1, 0x79, 0xc9, 0x52, 0x3d, 0x0e, 0x6a, 0x0f, 0x98, 0xa3, 0x30, 0xc7, 0x56, 0x2b, 0x68, 0x27,
    0x50, 0xa6, 0xf8, 0xc8, 0xc1, 0x5e, 0x5b, 0xc7, 0x0e, 0xa3, 0x73, 0x72, 0x81, 0x10, 0xdb, 0x53,
];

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

/// One layer's norm weights, and where its matrices are in the file.
#[derive(Debug, Clone)]
pub(crate) struct LayerTensors {
    pub attn_norm: Residual,
    pub attn_q: Range<usize>,
    pub attn_k: Range<usize>,
    pub attn_v: Range<usize>,
    pub attn_output: Range<usize>,
    pub ffn_norm: Residual,
    pub ffn_gate: Range<usize>,
    pub ffn_up: Range<usize>,
    pub ffn_down: Range<usize>,
}

#[derive(Debug)]
pub struct Model {
    bytes: Vec<u8>,
    pub(crate) token_embd: Range<usize>,
    pub(crate) output_norm: Residual,
    pub(crate) average_embedding: Residual,
    pub(crate) layers: Vec<LayerTensors>,
    pub(crate) half: HalfTable,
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
        // Copied out, because tensors in the file may not be aligned for `f32`.
        let norm = |name: String| -> Result<Residual, ModelError> {
            let (words, _) = bytes[find(name, TensorKind::F32, &[WIDTH])?].as_chunks::<4>();
            Ok(std::array::from_fn(|i| f32::from_le_bytes(words[i])))
        };
        let layers = (0..LAYERS)
            .map(|l| {
                let norm = |part| norm(format!("blk.{l}.{part}.weight"));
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
        let output_norm = norm("output_norm.weight".into())?;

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
        let half = HalfTable::new();
        Ok(Self {
            average_embedding: average_embedding(&bytes[token_embd.clone()], &half),
            bytes,
            token_embd,
            output_norm,
            layers,
            half,
            tokenizer,
        })
    }

    pub(crate) fn data(&self, range: &Range<usize>) -> &[u8] {
        &self.bytes[range.clone()]
    }

    /// The compressed embedding of one token.
    pub(crate) fn embedding_row(&self, token: TokenId) -> Option<&[u8]> {
        let table = self.data(&self.token_embd);
        table
            .chunks_exact(table.len() / VOCABULARY)
            .nth(token as usize)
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
