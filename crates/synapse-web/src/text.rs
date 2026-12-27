//! How values are written on the page. Layers and heads count from 1 here, neurons from 0.

pub use synapse_brain::text::{percent, strength, token_name, visible};
use synapse_core::NeuronId;
use synapse_core::dims::HEADS;

/// The word that a token is, or what it does if it is not a word.
pub fn word(token: &str) -> String {
    match token {
        "<|im_end|>" | "<|endoftext|>" => "the end of the reply".into(),
        token => format!("“{}”", token_name(token)),
    }
}

/// A push on a word's score, with a real minus sign.
pub fn signed(push: f32) -> String {
    let size = format!("{:.2}", push.abs());
    match (size.as_str(), push < 0.0) {
        ("0.00", _) => size,
        (_, true) => format!("−{size}"),
        (_, false) => format!("+{size}"),
    }
}

pub fn neuron_name(id: NeuronId) -> String {
    format!("Layer {}, neuron {}", id.layer() + 1, id.neuron())
}

/// A head by its place in the list of all 270.
pub fn head_name(index: usize) -> String {
    format!("layer {}, head {}", index / HEADS + 1, index % HEADS + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_read_as_intended() {
        assert_eq!(word(" is"), "“is”");
        assert_eq!(word("<|im_end|>"), "the end of the reply");
        assert_eq!(signed(1.234), "+1.23");
        assert_eq!(signed(-0.5), "−0.50");
        assert_eq!(signed(-0.001), "0.00");
        assert_eq!(head_name(0), "layer 1, head 1");
        assert_eq!(head_name(269), "layer 30, head 9");
        let neuron = NeuronId::new(29, 0).unwrap();
        assert_eq!(neuron_name(neuron), "Layer 30, neuron 0");
    }
}
