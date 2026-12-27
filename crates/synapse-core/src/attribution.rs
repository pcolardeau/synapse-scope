//! What drove a word: how much each neuron pushed the model toward one token and away from others.
//!
//! This is the direct effect only. A neuron can also matter by feeding later layers, which this
//! does not count.

use serde::{Deserialize, Serialize};

use crate::areas::AreaMap;
use crate::dims::{ALL_NEURONS, LAYERS, NEURONS, NORM_EPSILON, VOCABULARY, WIDTH};
use crate::engine::{Residual, Session, dot};
use crate::kernel::{HalfTable, multiply_back_q4_1, unpack_q8_0};
use crate::model::Model;
use crate::predict::{NeuronId, top};
use crate::tokenizer::TokenId;

/// What the target token is compared with. Without a contrast, the same few neurons top every word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Contrast {
    /// The mean of all tokens: why this word.
    Average,
    /// Another token: why this word and not that one.
    Token(TokenId),
}

/// The score of the target over the contrast, divided among everything that wrote to the residual.
#[derive(Debug, Clone, PartialEq)]
pub struct Attribution {
    /// The whole difference. Equal to the sum of the parts below, apart from rounding.
    pub total: f32,
    pub embedding: f32,
    /// By layer.
    pub attention: Vec<f32>,
    /// By layer.
    pub mlp: Vec<f32>,
    /// For every neuron, layer by layer.
    pub neurons: Vec<f32>,
}

impl Attribution {
    pub fn sum(&self) -> f32 {
        self.embedding + self.attention.iter().sum::<f32>() + self.mlp.iter().sum::<f32>()
    }
}

/// Divides up the session's latest token. `None` if a token does not exist.
pub fn attribute(
    model: &Model,
    session: &Session,
    target: TokenId,
    against: Contrast,
) -> Option<Attribution> {
    let [attribution] = divide(
        model,
        session,
        [direction(model, session, target, against)?],
    )?;
    Some(attribution)
}

/// The direction in the residual that raises the target's score over the contrast's.
pub fn direction(
    model: &Model,
    session: &Session,
    target: TokenId,
    against: Contrast,
) -> Option<Residual> {
    let last = session.residual(LAYERS)?;
    let scale = 1.0 / (dot(last, last) / WIDTH as f32 + NORM_EPSILON).sqrt();
    let target = embedding(model, target)?;
    let against = match against {
        Contrast::Average => model.average_embedding,
        Contrast::Token(token) => embedding(model, token)?,
    };
    Some(std::array::from_fn(|i| {
        (target[i] - against[i]) * model.output_norm[i] * scale
    }))
}

fn embedding(model: &Model, token: TokenId) -> Option<Residual> {
    let mut out = [0.0; WIDTH];
    unpack_q8_0(&mut out, model.embedding_row(token)?, &model.half);
    Some(out)
}

/// The mean of every token's embedding.
pub(crate) fn average_embedding(table: &[u8], half: &HalfTable) -> Residual {
    let rows = table.chunks_exact(table.len() / VOCABULARY);
    let mut sum = [0f64; WIDTH];
    let mut row = [0.0; WIDTH];
    for packed in rows {
        unpack_q8_0(&mut row, packed, half);
        for (sum, &value) in sum.iter_mut().zip(&row) {
            *sum += f64::from(value);
        }
    }
    sum.map(|s| (s / VOCABULARY as f64) as f32)
}

/// Several directions at once, because unpacking the weights is most of the work.
fn divide<const N: usize>(
    model: &Model,
    session: &Session,
    directions: [Residual; N],
) -> Option<[Attribution; N]> {
    let along = |depth, u| Some(dot(session.residual(depth)?, u));
    let mut parts = Vec::with_capacity(N);
    for u in &directions {
        parts.push(Attribution {
            total: along(LAYERS, u)?,
            embedding: along(0, u)?,
            attention: Vec::with_capacity(LAYERS),
            mlp: Vec::with_capacity(LAYERS),
            neurons: Vec::with_capacity(ALL_NEURONS),
        });
    }
    let mut readings = [[0f32; NEURONS]; N];
    for (layer, tensors) in model.layers.iter().enumerate() {
        let matrix = model.data(&tensors.ffn_down);
        multiply_back_q4_1(&mut readings, matrix, &directions, &model.half);
        let activations = &session.activations()[layer * NEURONS..][..NEURONS];
        let (before, after) = (session.residual(layer)?, session.residual(layer + 1)?);
        for ((part, u), reading) in parts.iter_mut().zip(&directions).zip(&readings) {
            let pushes = activations.iter().zip(reading).map(|(a, r)| a * r);
            part.neurons.extend(pushes);
            let mlp: f32 = part.neurons[layer * NEURONS..].iter().sum();
            part.mlp.push(mlp);
            // Everything the layer added that did not come from its neurons.
            let added: Residual = std::array::from_fn(|i| after[i] - before[i]);
            part.attention.push(dot(&added, u) - mlp);
        }
    }
    parts.try_into().ok()
}

/// How many neurons are listed for each word.
const LISTED: usize = 12;
/// How many are kept for coloring the brain.
const COLORED: usize = 400;

/// What the page shows about one word.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Drivers {
    /// The word this is about: the one said next, or the likeliest one while reading.
    pub target: TokenId,
    pub target_text: String,
    /// The likeliest other word.
    pub runner_up_text: String,
    pub over_average: Shares,
    pub over_runner_up: Shares,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Shares {
    pub total: f32,
    pub embedding: f32,
    pub attention: Vec<f32>,
    pub mlp: Vec<f32>,
    /// The neurons' part of the total, by the area each belongs to.
    pub areas: [f32; 7],
    /// The largest pushes either way, largest first.
    pub neurons: Vec<(NeuronId, f32)>,
    /// More of them for coloring the brain: places in the list of all neurons, and pushes from
    /// -127 to 127, where 127 is the largest.
    pub colored: (Vec<u16>, Vec<i8>),
}

impl Drivers {
    /// `next` is the token the model chose, if it is choosing.
    pub(crate) fn capture(
        model: &Model,
        session: &Session,
        map: &AreaMap,
        next: Option<TokenId>,
    ) -> Option<Self> {
        let likeliest = top(session.logits(), 2);
        let target = next.or(likeliest.first().map(|t| t.id))?;
        let runner_up = likeliest.iter().map(|t| t.id).find(|&id| id != target)?;
        let toward = |against| direction(model, session, target, against);
        let directions = [
            toward(Contrast::Average)?,
            toward(Contrast::Token(runner_up))?,
        ];
        let [average, runner] = divide(model, session, directions)?;
        Some(Self {
            target,
            target_text: model.tokenizer().text(target)?,
            runner_up_text: model.tokenizer().text(runner_up)?,
            over_average: Shares::new(average, map),
            over_runner_up: Shares::new(runner, map),
        })
    }
}

impl Shares {
    fn new(all: Attribution, map: &AreaMap) -> Self {
        let mut areas = [0.0; 7];
        for (&push, &area) in all.neurons.iter().zip(&map.area) {
            areas[area as usize] += push;
        }
        let size = |i: &u16| all.neurons[usize::from(*i)].abs();
        let mut order: Vec<u16> = (0..ALL_NEURONS as u16).collect();
        order.select_nth_unstable_by(COLORED, |a, b| size(b).total_cmp(&size(a)));
        order.truncate(COLORED);
        order.sort_unstable_by(|a, b| size(b).total_cmp(&size(a)));
        let largest = order.first().map_or(1.0, size).max(f32::MIN_POSITIVE);
        let scaled = |i: &u16| (all.neurons[usize::from(*i)] / largest * 127.0).round() as i8;
        let listed = order.iter().take(LISTED).filter_map(|&i| {
            let index = usize::from(i);
            Some((NeuronId::from_index(index)?, all.neurons[index]))
        });
        Self {
            total: all.total,
            embedding: all.embedding,
            areas,
            neurons: listed.collect(),
            colored: (order.clone(), order.iter().map(scaled).collect()),
            attention: all.attention,
            mlp: all.mlp,
        }
    }
}
