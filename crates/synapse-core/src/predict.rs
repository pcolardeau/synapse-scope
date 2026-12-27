//! What the model would say: the likeliest tokens, the next word, and what one neuron pushes.

use serde::{Deserialize, Serialize};

use crate::dims::{LAYERS, NEURONS, VOCABULARY, WIDTH};
use crate::engine::{Residual, output_logits};
use crate::kernel::{Rounded, multiply_q8_0, value_q4_1};
use crate::model::Model;
use crate::random::Random;
use crate::tokenizer::{IM_END, TokenId, UNKNOWN};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenProb {
    pub id: TokenId,
    pub probability: f32,
}

/// The `k` likeliest tokens, likeliest first. On a tie the lower id goes first.
pub fn top(logits: &[f32], k: usize) -> Vec<TokenProb> {
    let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f64 = logits.iter().map(|l| f64::from((l - largest).exp())).sum();
    let mut best: Vec<(f32, TokenId)> = Vec::with_capacity(k + 1);
    for (id, &logit) in logits.iter().enumerate() {
        if best.len() == k && best.last().is_none_or(|b| logit <= b.0) {
            continue;
        }
        let at = best.partition_point(|b| b.0 >= logit);
        best.insert(at, (logit, id as TokenId));
        best.truncate(k);
    }
    best.into_iter()
        .map(|(logit, id)| TokenProb {
            id,
            probability: (f64::from((logit - largest).exp()) / total) as f32,
        })
        .collect()
}

/// The model's best guesses if it had to stop at this residual.
pub fn lens(model: &Model, residual: &Residual, k: usize) -> Vec<TokenProb> {
    let mut logits = vec![0.0; VOCABULARY];
    output_logits(model, residual, &mut Rounded::default(), &mut logits);
    top(&logits, k)
}

/// The longest reply, in tokens.
pub const REPLY_LIMIT: usize = 120;
/// How many of the reply's latest tokens are marked down.
const RECENT: usize = 40;
const REPEAT_FACTOR: f32 = 0.75;
/// How many of the likeliest tokens are considered.
const CANDIDATES: usize = 40;

/// The next token of a reply, or `None` when the model is done. There is no randomness.
///
/// Tokens used recently are marked down by a quarter to avoid loops, so this is not always the
/// likeliest one.
pub fn choose(logits: &[f32], reply: &[TokenId]) -> Option<TokenId> {
    best_after_repeats(logits, reply).filter(|&id| !ends_reply(id))
}

/// Whether the model says nothing more after choosing this token.
pub fn ends_reply(id: TokenId) -> bool {
    id == IM_END || id == UNKNOWN
}

/// What [`choose`] picks, including a token that ends the reply.
pub fn best_after_repeats(logits: &[f32], reply: &[TokenId]) -> Option<TokenId> {
    let mut best: Option<TokenProb> = None;
    for candidate in candidates(logits, reply) {
        if best.is_none_or(|b| candidate.probability > b.probability) {
            best = Some(candidate);
        }
    }
    best.map(|b| b.id)
}

/// A varied choice, for building the area map. The page never uses it. A higher temperature
/// favors unlikely tokens more.
pub fn sample(
    logits: &[f32],
    reply: &[TokenId],
    temperature: f64,
    random: &mut Random,
) -> Option<TokenId> {
    let candidates = candidates(logits, reply);
    let weight = |c: &TokenProb| f64::from(c.probability).powf(1.0 / temperature);
    let total: f64 = candidates.iter().map(weight).sum();
    // As in the reference, the last 5% is left out.
    let mut left = random.draw() * total * 0.95;
    let chosen = candidates.iter().find(|c| {
        left -= weight(c);
        left <= 0.0
    });
    chosen.or(candidates.first()).map(|c| c.id)
}

/// The likeliest tokens, with recent ones marked down.
fn candidates(logits: &[f32], reply: &[TokenId]) -> Vec<TokenProb> {
    let recent = &reply[reply.len().saturating_sub(RECENT)..];
    let mut candidates = top(logits, CANDIDATES);
    for candidate in &mut candidates {
        if recent.contains(&candidate.id) {
            candidate.probability *= REPEAT_FACTOR;
        }
    }
    candidates
}

/// One MLP neuron. Layers and neurons count from 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "UncheckedNeuron")]
pub struct NeuronId {
    layer: usize,
    neuron: usize,
}

#[derive(Deserialize)]
struct UncheckedNeuron {
    layer: usize,
    neuron: usize,
}

impl TryFrom<UncheckedNeuron> for NeuronId {
    type Error = &'static str;

    fn try_from(id: UncheckedNeuron) -> Result<Self, Self::Error> {
        Self::new(id.layer, id.neuron).ok_or("there is no such neuron")
    }
}

impl NeuronId {
    /// From its place in a list of every neuron, layer by layer.
    pub fn from_index(index: usize) -> Option<Self> {
        Self::new(index / NEURONS, index % NEURONS)
    }

    pub fn index(self) -> usize {
        self.layer * NEURONS + self.neuron
    }

    pub fn new(layer: usize, neuron: usize) -> Option<Self> {
        (layer < LAYERS && neuron < NEURONS).then_some(Self { layer, neuron })
    }

    pub fn layer(self) -> usize {
        self.layer
    }

    pub fn neuron(self) -> usize {
        self.neuron
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sign {
    /// What the neuron does when its activation is positive.
    Toward,
    /// What it does when negative.
    Away,
}

/// The tokens a neuron's output weights favor most, read straight through the output head.
pub fn pushes(model: &Model, id: NeuronId, sign: Sign, k: usize) -> Vec<TokenProb> {
    let sign = match sign {
        Sign::Toward => 1.0,
        Sign::Away => -1.0,
    };
    let matrix = model.data(&model.layers[id.layer].ffn_down);
    let mut push = [0.0; WIDTH];
    for ((push, row), norm) in push
        .iter_mut()
        .zip(matrix.chunks_exact(matrix.len() / WIDTH))
        .zip(&model.output_norm)
    {
        *push = value_q4_1(row, id.neuron, &model.half) * sign * norm;
    }
    let mut rounded = Rounded::default();
    rounded.set(&push);
    let mut logits = vec![0.0; VOCABULARY];
    multiply_q8_0(
        &mut logits,
        model.data(&model.token_embd),
        &rounded,
        &model.half,
    );
    top(&logits, k)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    fn ids(list: &[TokenProb]) -> Vec<TokenId> {
        list.iter().map(|t| t.id).collect()
    }

    #[test]
    fn top_is_sorted_and_ties_keep_the_lower_id() {
        let list = top(&[1.0, 3.0, 2.0, 3.0, 0.0], 3);
        assert_eq!(ids(&list), [1, 3, 2]);
        let all: f32 = top(&[1.0, 3.0, 2.0, 3.0, 0.0], 9)
            .iter()
            .map(|t| t.probability)
            .sum();
        assert!((all - 1.0).abs() < 1e-6);
        assert!(top(&[1.0], 0).is_empty());
    }

    #[test]
    fn a_recent_token_loses_a_close_race_only() {
        let mut logits = [0.0f32; 60];
        logits[20] = 5.0;
        logits[21] = 4.9;
        assert_eq!(choose(&logits, &[]), Some(20));
        assert_eq!(choose(&logits, &[20]), Some(21));
        logits[21] = 4.0;
        assert_eq!(choose(&logits, &[20]), Some(20));
        // Forty-one tokens ago no longer counts.
        logits[21] = 4.9;
        let mut reply = vec![20];
        reply.extend([30; 40]);
        assert_eq!(choose(&logits, &reply), Some(20));
    }

    #[test]
    fn an_exact_tie_keeps_the_higher_ranked_token() {
        let mut logits = [0.0f32; 60];
        logits[20] = 5.0;
        logits[25] = 5.0;
        assert_eq!(choose(&logits, &[]), Some(20));
    }

    #[test]
    fn sampling_follows_the_probabilities_and_repeats_with_its_seed() {
        let mut logits = [-20.0f32; 60];
        logits[20] = 2f32.ln();
        logits[21] = 0.0;
        let draw = |seed, temperature| {
            let mut random = Random::new(seed);
            let draws = (0..2000).map(|_| sample(&logits, &[], temperature, &mut random));
            draws.map(Option::unwrap).collect::<Vec<_>>()
        };
        let draws = draw(7, 1.0);
        assert_eq!(draws, draw(7, 1.0));
        let first = draws.iter().filter(|&&t| t == 20).count() as f64 / 2000.0;
        assert!((first - 2.0 / 3.0 / 0.95).abs() < 0.04, "{first}");
        let cold = draw(7, 0.2).iter().filter(|&&t| t == 20).count();
        assert!(cold > 1950, "{cold}");
        assert_eq!(sample(&[], &[], 0.7, &mut Random::new(1)), None);
    }

    #[test]
    fn stop_tokens_end_the_reply() {
        for stop in [0, 2] {
            let mut logits = [0.0f32; 60];
            logits[stop] = 9.0;
            assert_eq!(choose(&logits, &[]), None);
        }
        assert_eq!(choose(&[], &[]), None);
    }
}
