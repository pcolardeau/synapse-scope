//! How values are written on the page. Layers and heads count from 1 here, neurons from 0.

use synapse_core::NeuronId;
use synapse_core::dims::HEADS;
use synapse_core::frame::decode_strength;

pub fn percent(share: f32) -> String {
    if share >= 0.995 {
        "100%".into()
    } else if share < 0.01 {
        "<1%".into()
    } else {
        format!("{:.0}%", share * 100.0)
    }
}

/// A token as it reads in running text, with line breaks made visible.
pub fn visible(token: &str) -> String {
    token.replace('\n', "↵").replace('\u{FFFD}', "·")
}

/// A token on its own, where an empty one would look like a mistake.
pub fn token_name(token: &str) -> String {
    if token.is_empty() {
        return "part of a character".into();
    }
    match visible(token).trim() {
        "" => "space".into(),
        name => name.into(),
    }
}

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

pub fn strength(stored: i8) -> String {
    let times = decode_strength(stored);
    if stored.unsigned_abs() == 127 {
        "over 60× usual".into()
    } else if times < 10.0 {
        format!("{times:.1}× usual")
    } else {
        format!("{times:.0}× usual")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_read_as_intended() {
        assert_eq!(percent(1.0), "100%");
        assert_eq!(percent(0.004), "<1%");
        assert_eq!(percent(0.456), "46%");
        assert_eq!(token_name(""), "part of a character");
        assert_eq!(token_name("  "), "space");
        assert_eq!(token_name(" a\n"), "a↵");
        assert_eq!(word(" is"), "“is”");
        assert_eq!(word("<|im_end|>"), "the end of the reply");
        assert_eq!(signed(1.234), "+1.23");
        assert_eq!(signed(-0.5), "−0.50");
        assert_eq!(signed(-0.001), "0.00");
        assert_eq!(head_name(0), "layer 1, head 1");
        assert_eq!(head_name(269), "layer 30, head 9");
        let neuron = NeuronId::new(29, 0).unwrap();
        assert_eq!(neuron_name(neuron), "Layer 30, neuron 0");
        assert_eq!(strength(-127), "over 60× usual");
        assert_eq!(strength(16), "1.0× usual");
    }
}
