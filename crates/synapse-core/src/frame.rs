//! What the page gets for each visible token: every measurement, packed small.

use serde::{Deserialize, Serialize};

use crate::areas::AreaMap;
use crate::attribution::Drivers;
use crate::dims::{ALL_HEADS, HEADS, LAYERS};
use crate::engine::Session;
use crate::model::Model;
use crate::predict::{TokenProb, lens, top};
use crate::tokenizer::TokenId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrameRole {
    User,
    /// The last formatting token of a message. The model predicts its first word here.
    ReplyStart,
    Reply,
}

/// The model's best guess if it had to stop after `depth` layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensRow {
    /// From 1 to 30.
    pub depth: u8,
    pub text: String,
    pub probability: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub token: TokenId,
    /// Empty for `ReplyStart`, and for a token that only completes part of a character.
    pub text: String,
    pub role: FrameRole,
    /// Where the token is in the context.
    pub position: u16,
    /// One for each neuron, layer by layer. See [`encode_activation`].
    pub activations: Vec<i8>,
    /// One for each head, layer by layer. [`USUAL_HEAD`] is the head's usual strength.
    pub heads: Vec<u8>,
    /// A row for each head, with its share of attention for each position up to this one.
    pub attention: Vec<u8>,
    pub lens: Vec<LensRow>,
    /// What drove the next word.
    pub drivers: Option<Drivers>,
}

/// The depths at which the page shows a guess.
pub const LENS_DEPTHS: [u8; 7] = [5, 10, 15, 20, 25, 28, 30];
/// The most a stored activation can show, as a multiple of the neuron's usual strength.
pub const STRONGEST: f32 = 60.0;
/// How a head at its usual strength is stored.
pub const USUAL_HEAD: f32 = 85.0;

/// Stores an activation, given as a multiple of the neuron's usual strength, in one byte.
/// The square root keeps detail near zero.
pub fn encode_activation(times_usual: f32) -> i8 {
    let size = ((times_usual.abs() / STRONGEST).sqrt() * 127.0)
        .round()
        .min(127.0);
    size.copysign(times_usual) as i8
}

/// The size of a stored activation, as a multiple of the neuron's usual strength.
pub fn decode_strength(stored: i8) -> f32 {
    (f32::from(stored.unsigned_abs()) / 127.0).powi(2) * STRONGEST
}

impl Frame {
    /// Packs the session's latest token. It must have been read with logits. `next` is the token the
    /// model chose to follow it, if it is choosing.
    pub(crate) fn capture(
        model: &Model,
        session: &Session,
        map: &AreaMap,
        token: TokenId,
        text: String,
        role: FrameRole,
        next: Option<TokenId>,
    ) -> Self {
        let activations = session.activations().iter().zip(&map.usual);
        let heads = session.head_norms().iter().zip(&map.head_usual);
        let mut attention = Vec::with_capacity(ALL_HEADS * session.position());
        for (layer, head) in (0..LAYERS).flat_map(|l| (0..HEADS).map(move |h| (l, h))) {
            let weights = session.attention(layer, head).unwrap_or_default();
            attention.extend(weights.iter().map(|w| (w * 255.0) as u8));
        }
        Self {
            token,
            text,
            role,
            position: session.position().saturating_sub(1) as u16,
            activations: activations.map(|(a, u)| encode_activation(a / u)).collect(),
            heads: heads.map(|(h, u)| (h / u * USUAL_HEAD) as u8).collect(),
            attention,
            lens: guesses(model, session),
            drivers: Drivers::capture(model, session, map, next),
        }
    }
}

fn guesses(model: &Model, session: &Session) -> Vec<LensRow> {
    let row = |depth: u8, best: Vec<TokenProb>| {
        let best = best.first()?;
        Some(LensRow {
            depth,
            text: model.tokenizer().text(best.id)?,
            probability: best.probability,
        })
    };
    LENS_DEPTHS
        .iter()
        .filter_map(|&depth| match usize::from(depth) {
            // The last guess is the prediction itself, which is already there.
            LAYERS => row(depth, top(session.logits(), 1)),
            at => row(depth, lens(model, session.residual(at)?, 1)),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn activations_survive_one_byte() {
        for stored in -127..=127i8 {
            let value = decode_strength(stored) * f32::from(stored.signum());
            assert_eq!(encode_activation(value), stored);
        }
        assert_eq!(encode_activation(1e9), 127);
        assert_eq!(encode_activation(-1e9), -127);
        assert_eq!(encode_activation(60.0), 127);
        assert_eq!(encode_activation(1.0), 16);
    }
}
