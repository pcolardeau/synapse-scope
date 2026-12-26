//! Inference for SmolLM2-135M-Instruct with every activation exposed.
//!
//! This crate does no I/O and has no web dependencies.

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
    /// Context used here. The model allows 8,192.
    pub const CONTEXT: usize = 512;

    pub const ALL_NEURONS: usize = LAYERS * NEURONS;
    pub const ALL_HEADS: usize = LAYERS * HEADS;
}

#[cfg(test)]
mod tests {
    use super::dims::*;

    #[test]
    fn dimensions_agree() {
        assert_eq!(ALL_NEURONS, 46_080);
        assert_eq!(ALL_HEADS, 270);
        assert_eq!(HEADS * HEAD_SIZE, WIDTH);
    }
}
