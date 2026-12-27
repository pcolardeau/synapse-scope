//! Inference for SmolLM2-135M-Instruct with every activation exposed.
//!
//! This crate does no I/O and has no web dependencies.

pub mod areas;
pub mod attribution;
pub mod chat;
pub mod conversation;
pub mod engine;
pub mod frame;
pub mod gguf;
mod kernel;
pub mod model;
pub mod predict;
pub mod random;
pub mod recording;
pub mod tokenizer;

pub use areas::{Area, AreaMap, NeuronGains};
pub use attribution::{Attribution, Contrast, attribute};
pub use conversation::{AskMode, Conversation, DoneReason, Opening, Step};
pub use engine::{EngineError, Residual, Session};
pub use frame::{Frame, FrameRole};
pub use model::{Model, ModelError};
pub use predict::{NeuronId, Sign, TokenProb, lens, pushes};
pub use tokenizer::{TokenId, Tokenizer, Utf8Stream};

/// Dimensions of the one model this project supports.
pub mod dims {
    pub const LAYERS: usize = 30;
    pub const WIDTH: usize = 576;
    /// MLP neurons in each layer.
    pub const NEURONS: usize = 1536;
    pub const HEADS: usize = 9;
    pub const KV_HEADS: usize = 3;
    pub const HEAD_SIZE: usize = 64;
    pub const VOCABULARY: usize = 49_152;
    pub const ROPE_BASE: f32 = 100_000.0;
    pub const NORM_EPSILON: f32 = 1e-5;
    /// Context used here. The model allows 8,192.
    pub const CONTEXT: usize = 512;

    pub const ALL_NEURONS: usize = LAYERS * NEURONS;
    pub const ALL_HEADS: usize = LAYERS * HEADS;
}

#[cfg(test)]
mod tests {
    use super::dims::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn dimensions_agree() {
        assert_eq!(ALL_NEURONS, 46_080);
        assert_eq!(ALL_HEADS, 270);
        assert_eq!(HEADS * HEAD_SIZE, WIDTH);
    }
}
