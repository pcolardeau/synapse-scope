//! Runs the model one token at a time and keeps everything it computed on the way.

use crate::areas::NeuronGains;
use crate::dims::{
    ALL_HEADS, ALL_NEURONS, CONTEXT, HEAD_SIZE, HEADS, KV_HEADS, LAYERS, NEURONS, NORM_EPSILON,
    ROPE_BASE, VOCABULARY, WIDTH,
};
use crate::kernel::{Rounded, multiply_q4_1, multiply_q8_0, unpack_q8_0};
use crate::model::Model;
use crate::tokenizer::TokenId;

/// The running total that every layer reads and adds to.
pub type Residual = [f32; WIDTH];

const KV_WIDTH: usize = KV_HEADS * HEAD_SIZE;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EngineError {
    #[error("the conversation has reached {CONTEXT} tokens")]
    ContextFull,
    #[error("there is no token {0}")]
    BadToken(TokenId),
}

/// One conversation: what it has read so far, and the captures from its latest token.
#[derive(Debug)]
pub struct Session {
    position: usize,
    gains: NeuronGains,
    rotation: Rotation,
    /// Keys and values by layer, then position.
    keys: Vec<f32>,
    values: Vec<f32>,

    activations: Vec<f32>,
    /// By layer, head, then position.
    attention: Vec<f32>,
    /// How many positions the latest token could attend to.
    attended: usize,
    head_norms: Vec<f32>,
    residuals: Vec<Residual>,
    /// What each layer's attention added.
    attention_outputs: Vec<Residual>,
    logits: Vec<f32>,

    work: Work,
}

/// Buffers reused by every layer.
#[derive(Debug)]
struct Work {
    rounded: Rounded,
    normed: Residual,
    queries: Residual,
    mixed: Residual,
    output: Residual,
    gate: Vec<f32>,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    pub fn new() -> Self {
        Self {
            position: 0,
            gains: NeuronGains::default(),
            rotation: Rotation::new(),
            keys: vec![0.0; LAYERS * CONTEXT * KV_WIDTH],
            values: vec![0.0; LAYERS * CONTEXT * KV_WIDTH],
            activations: vec![0.0; ALL_NEURONS],
            attention: vec![0.0; ALL_HEADS * CONTEXT],
            attended: 0,
            head_norms: vec![0.0; ALL_HEADS],
            residuals: vec![[0.0; WIDTH]; LAYERS + 1],
            attention_outputs: vec![[0.0; WIDTH]; LAYERS],
            logits: Vec::with_capacity(VOCABULARY),
            work: Work {
                rounded: Rounded::default(),
                normed: [0.0; WIDTH],
                queries: [0.0; WIDTH],
                mixed: [0.0; WIDTH],
                output: [0.0; WIDTH],
                gate: vec![0.0; NEURONS],
            },
        }
    }

    /// Reads one token. Ask for logits only when they are needed: they cost a fifth of the work.
    #[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
    pub fn forward(
        &mut self,
        model: &Model,
        token: TokenId,
        logits: bool,
    ) -> Result<(), EngineError> {
        if self.position >= CONTEXT {
            return Err(EngineError::ContextFull);
        }
        let row = model
            .embedding_row(token)
            .ok_or(EngineError::BadToken(token))?;
        unpack_q8_0(&mut self.residuals[0], row, &model.half);

        self.attended = self.position + 1;
        for layer in 0..LAYERS {
            let mut x = self.residuals[layer];
            self.attend(model, layer, &mut x);
            self.activate(model, layer, &mut x);
            self.residuals[layer + 1] = x;
        }

        self.logits.clear();
        if logits {
            self.logits.resize(VOCABULARY, 0.0);
            output_logits(
                model,
                &self.residuals[LAYERS],
                &mut self.work.rounded,
                &mut self.logits,
            );
        }
        self.position += 1;
        Ok(())
    }

    /// Attention: each head gathers from the positions so far. Adds the result to `x`.
    #[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
    fn attend(&mut self, model: &Model, layer: usize, x: &mut Residual) {
        let tensors = &model.layers[layer];
        let Work {
            rounded,
            normed,
            queries,
            mixed,
            output,
            ..
        } = &mut self.work;
        let slots = layer * CONTEXT * KV_WIDTH..(layer + 1) * CONTEXT * KV_WIDTH;
        let keys = &mut self.keys[slots.clone()];
        let values = &mut self.values[slots];
        let here = self.position * KV_WIDTH..(self.position + 1) * KV_WIDTH;

        normalize(normed, x, &tensors.attn_norm);
        rounded.set(normed);
        let half = &model.half;
        multiply_q4_1(queries, model.data(&tensors.attn_q), rounded, half);
        multiply_q4_1(
            &mut keys[here.clone()],
            model.data(&tensors.attn_k),
            rounded,
            half,
        );
        multiply_q4_1(
            &mut values[here.clone()],
            model.data(&tensors.attn_v),
            rounded,
            half,
        );
        self.rotation.apply(queries, self.position);
        self.rotation.apply(&mut keys[here], self.position);

        for (head, (query, mixed)) in queries
            .as_chunks::<HEAD_SIZE>()
            .0
            .iter()
            .zip(mixed.as_chunks_mut::<HEAD_SIZE>().0)
            .enumerate()
        {
            // Three heads share each set of keys and values.
            let shared = head / (HEADS / KV_HEADS) * HEAD_SIZE;
            let index = layer * HEADS + head;
            let weights = &mut self.attention[index * CONTEXT..][..self.attended];
            for (weight, keys) in weights.iter_mut().zip(keys.as_chunks::<KV_WIDTH>().0) {
                *weight = dot(query, &keys[shared..shared + HEAD_SIZE]) / 8.0;
            }
            softmax(weights);
            mixed.fill(0.0);
            for (&weight, values) in weights.iter().zip(values.as_chunks::<KV_WIDTH>().0) {
                for (m, v) in mixed.iter_mut().zip(&values[shared..shared + HEAD_SIZE]) {
                    *m += weight * v;
                }
            }
            self.head_norms[index] = dot(mixed, mixed).sqrt();
        }

        rounded.set(mixed);
        multiply_q4_1(output, model.data(&tensors.attn_output), rounded, half);
        self.attention_outputs[layer] = *output;
        add(x, output);
    }

    /// The MLP: 1,536 neurons read `x`, fire, and add their results to it.
    #[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
    fn activate(&mut self, model: &Model, layer: usize, x: &mut Residual) {
        let tensors = &model.layers[layer];
        let Work {
            rounded,
            normed,
            output,
            gate,
            ..
        } = &mut self.work;
        let neurons = layer * NEURONS..(layer + 1) * NEURONS;
        let activations = &mut self.activations[neurons.clone()];
        let half = &model.half;

        normalize(normed, x, &tensors.ffn_norm);
        rounded.set(normed);
        multiply_q4_1(gate, model.data(&tensors.ffn_gate), rounded, half);
        multiply_q4_1(activations, model.data(&tensors.ffn_up), rounded, half);
        for ((a, g), gain) in activations
            .iter_mut()
            .zip(gate.iter())
            .zip(&self.gains.values()[neurons])
        {
            *a *= g / (1.0 + (-g).exp()) * gain;
        }
        rounded.set(activations);
        multiply_q4_1(output, model.data(&tensors.ffn_down), rounded, half);
        add(x, output);
    }

    /// How many tokens have been read.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Forgets everything after the first `position` tokens. The captures stay as they were.
    pub fn rewind(&mut self, position: usize) {
        self.position = self.position.min(position);
    }

    /// Applies from the next token on.
    pub fn set_gains(&mut self, gains: NeuronGains) {
        self.gains = gains;
    }

    /// Every MLP neuron's activation on the latest token, layer by layer, after its gain.
    pub fn activations(&self) -> &[f32] {
        &self.activations
    }

    /// How one head divided its attention over the positions so far. Adds up to 1.
    pub fn attention(&self, layer: usize, head: usize) -> Option<&[f32]> {
        let valid = layer < LAYERS && head < HEADS;
        valid.then(|| &self.attention[(layer * HEADS + head) * CONTEXT..][..self.attended])
    }

    /// The size of each head's result, before the layer's output matrix.
    pub fn head_norms(&self) -> &[f32] {
        &self.head_norms
    }

    /// The running total after `depth` layers. Depth 0 is the token's embedding.
    pub fn residual(&self, depth: usize) -> Option<&Residual> {
        self.residuals.get(depth)
    }

    /// What one layer's attention added to the running total.
    pub fn attention_output(&self, layer: usize) -> Option<&Residual> {
        self.attention_outputs.get(layer)
    }

    /// A score for each possible next token. Empty if the latest token was read without them.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
}

/// Reads any residual through the model's own output head.
pub(crate) fn output_logits(
    model: &Model,
    residual: &Residual,
    rounded: &mut Rounded,
    out: &mut [f32],
) {
    let mut normed = [0.0; WIDTH];
    normalize(&mut normed, residual, &model.output_norm);
    rounded.set(&normed);
    multiply_q8_0(out, model.data(&model.token_embd), rounded, &model.half);
}

/// Keeps four running sums, the width of a WebAssembly register, because the compiler may not
/// reorder a single one to use SIMD.
/// Every vector here has a multiple of four values.
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 4;
    debug_assert!(a.len() == b.len() && a.len().is_multiple_of(LANES));
    let mut sums = [0f32; LANES];
    for (a, b) in a
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(b.as_chunks::<LANES>().0)
    {
        for i in 0..LANES {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum()
}

fn add(x: &mut Residual, more: &Residual) {
    for (x, m) in x.iter_mut().zip(more) {
        *x += m;
    }
}

/// Root-mean-square normalization, then the layer's own weights.
fn normalize(out: &mut Residual, x: &Residual, weights: &Residual) {
    let scale = 1.0 / (dot(x, x) / WIDTH as f32 + NORM_EPSILON).sqrt();
    for ((out, x), w) in out.iter_mut().zip(x).zip(weights) {
        *out = x * scale * w;
    }
}

fn softmax(scores: &mut [f32]) {
    let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for s in scores.iter_mut() {
        *s = (*s - largest).exp();
        sum += *s;
    }
    for s in scores {
        *s /= sum;
    }
}

/// Rotary position encoding: turns neighboring pairs of values by an angle that grows with
/// position. The file's weights are already ordered for this pairing.
#[derive(Debug)]
struct Rotation {
    /// Cosine and sine for each position and pair.
    turns: Vec<[(f32, f32); HEAD_SIZE / 2]>,
}

impl Rotation {
    fn new() -> Self {
        let turn = |position: usize, pair: usize| {
            let speed = ROPE_BASE.powf(-2.0 * pair as f32 / HEAD_SIZE as f32);
            let (sin, cos) = (position as f32 * speed).sin_cos();
            (cos, sin)
        };
        Self {
            turns: (0..CONTEXT)
                .map(|position| std::array::from_fn(|pair| turn(position, pair)))
                .collect(),
        }
    }

    fn apply(&self, heads: &mut [f32], position: usize) {
        let turns = &self.turns[position];
        for head in heads.as_chunks_mut::<HEAD_SIZE>().0 {
            for ([a, b], (cos, sin)) in head.as_chunks_mut::<2>().0.iter_mut().zip(turns) {
                (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn softmax_adds_up_to_one() {
        let mut scores = [1000.0, 999.0, -1000.0];
        softmax(&mut scores);
        assert!((scores.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((scores[0] / scores[1] - 1f32.exp()).abs() < 1e-3);
    }

    #[test]
    fn rotation_turns_neighboring_pairs() {
        let rotation = Rotation::new();
        let start: [f32; HEAD_SIZE] = std::array::from_fn(|i| i as f32 - 20.0);
        let mut x = start;
        rotation.apply(&mut x, 0);
        assert_eq!(x, start, "position 0 does not turn");
        rotation.apply(&mut x, 3);
        // The first pair turns by exactly one radian for each position.
        let (sin, cos) = 3f32.sin_cos();
        assert!((x[0] - (start[0] * cos - start[1] * sin)).abs() < 1e-4);
        assert!((x[1] - (start[0] * sin + start[1] * cos)).abs() < 1e-4);
        assert!((dot(&x, &x) / dot(&start, &start) - 1.0).abs() < 1e-5);
    }
}
