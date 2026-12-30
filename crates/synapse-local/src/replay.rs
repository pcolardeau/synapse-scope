//! Reads tokens through a model and keeps what fired.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use synapse_protocol::local::{LOOKS, Unit};

use crate::llama::{Llama, Model, Observer, Tensor};

/// How many tokens a chat can have.
pub const CONTEXT: usize = 4096;
/// How many tokens are read at once when nothing is shown.
pub const BATCH: usize = 256;

/// Results that hold one number for each neuron, best first. The last one computed in a layer is
/// what the neuron passes on.
const NEURONS: [&str; 11] = [
    "ffn_gate_par",
    "ffn_swiglu",
    "ffn_geglu",
    "ffn_geglu_erf",
    "ffn_reglu",
    "ffn_silu",
    "ffn_gelu",
    "ffn_gelu_erf",
    "ffn_relu",
    "ffn_sqr(relu)",
    "ffn_act",
];
/// Results that hold how much each picked expert counts, best first.
const WEIGHTS: [&str; 3] = [
    "ffn_moe_weights_scaled",
    "ffn_moe_weights_norm",
    "ffn_moe_weights",
];
const PICKED: &str = "ffn_moe_topk";
const EXPERTS: &str = "ffn_moe_probs";
/// The stream running through the model, as it stands after each layer.
const RESIDUAL: &str = "l_out";
const ATTENTION: &str = "kq_soft_max";
const HEADS: &str = "kqv";

/// What a model is made of.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Body {
    pub layers: usize,
    pub unit: Unit,
    pub units: usize,
    pub heads: usize,
    pub attends: Vec<bool>,
}

/// Totals over many tokens.
#[derive(Debug, Clone, Default)]
pub struct Sums {
    pub tokens: usize,
    pub size: Vec<f32>,
    pub square: Vec<f32>,
    pub head: Vec<f32>,
}

enum Mode {
    /// Look at nothing.
    Off,
    /// Note the name and size of every result.
    Explore(HashMap<String, Vec<(usize, [usize; 4])>>),
    /// Keep everything about one token.
    Moment,
    /// Add up the tokens of a batch that are marked.
    Sum { counts: Vec<bool>, sums: Sums },
    /// Keep the stream after one layer for every token of a batch, one row after another.
    Stream { layer: usize, rows: Vec<f32> },
}

struct Capture {
    mode: Mode,
    body: Option<Body>,
    /// Which of [`NEURONS`] or [`WEIGHTS`] this model has.
    source: &'static str,
    buffer: Vec<u8>,
    /// The experts picked for each token, in the layer being computed.
    picked: Vec<Vec<usize>>,
    units: Vec<f32>,
    heads: Vec<f32>,
    /// The attention of each head, one after another.
    attention: Vec<Vec<f32>>,
    /// The stream as it stands after each layer, for the token being looked at.
    residual: Vec<Vec<f32>>,
}

impl Observer for Capture {
    fn wants(&mut self, name: &str, layer: usize, tensor: &Tensor) -> bool {
        match &mut self.mode {
            Mode::Off => false,
            Mode::Explore(found) => {
                let list = found.entry(name.into()).or_default();
                list.push((layer, tensor.size()));
                false
            }
            Mode::Moment => {
                name == self.source || [PICKED, ATTENTION, HEADS, RESIDUAL].contains(&name)
            }
            Mode::Sum { .. } => name == self.source || [PICKED, HEADS].contains(&name),
            // Only the one layer asked for, and only the stream leaving it.
            Mode::Stream { layer: want, .. } => name == RESIDUAL && layer == *want,
        }
    }

    fn see(&mut self, name: &str, layer: usize, tensor: &Tensor) {
        if let Mode::Stream { rows, .. } = &mut self.mode {
            // Every row, not only the last: a whole batch is kept in one go.
            tensor.rows::<f32>(&mut self.buffer, |_, _, row| rows.extend(row));
            return;
        }
        let Some(body) = &self.body else { return };
        let (units, heads) = (body.units, body.heads);
        let first = layer * units;
        let buffer = &mut self.buffer;
        if name == PICKED {
            self.picked.clear();
            let picked = &mut self.picked;
            tensor.rows::<i32>(buffer, |_, _, row| {
                picked.push(row.filter_map(|e| usize::try_from(e).ok()).collect());
            });
        } else if name == self.source && body.unit == Unit::Expert {
            // One weight for each picked expert, token after token, however it is shaped.
            let mut weights = Vec::new();
            tensor.rows::<f32>(buffer, |_, _, row| weights.extend(row));
            let mut weights = weights.into_iter();
            for (token, picked) in self.picked.iter().enumerate() {
                for (&expert, weight) in picked.iter().zip(&mut weights) {
                    add(
                        &mut self.mode,
                        &mut self.units,
                        token,
                        first + expert,
                        weight,
                    );
                }
            }
        } else if name == self.source {
            let (mode, own) = (&mut self.mode, &mut self.units);
            tensor.rows::<f32>(buffer, |token, _, row| match mode {
                Mode::Sum { counts, sums } => {
                    if counts.get(token) == Some(&true) {
                        let size = sums.size.iter_mut().skip(first).take(units);
                        let square = sums.square.iter_mut().skip(first).take(units);
                        for ((size, square), value) in size.zip(square).zip(row) {
                            *size += value.abs();
                            *square += value * value;
                        }
                    }
                }
                _ => {
                    for (own, value) in own.iter_mut().skip(first).take(units).zip(row) {
                        *own = value;
                    }
                }
            });
        } else if name == HEADS {
            let (mode, own) = (&mut self.mode, &mut self.heads);
            tensor.rows::<f32>(buffer, |token, head, row| {
                let size = row.map(|v| v * v).sum::<f32>().sqrt();
                let at = layer * heads + head;
                match mode {
                    Mode::Sum { counts, sums } if counts.get(token) == Some(&true) => {
                        if let Some(sum) = sums.head.get_mut(at) {
                            *sum += size;
                        }
                    }
                    Mode::Moment => {
                        if let Some(own) = own.get_mut(at) {
                            *own = size;
                        }
                    }
                    _ => {}
                }
            });
        } else if name == RESIDUAL {
            if self.residual.len() <= layer {
                self.residual.resize(layer + 1, Vec::new());
            }
            // One token is read at a time here, but if a batch arrives the last row is the one
            // the next word is drawn from.
            let own = &mut self.residual[layer];
            tensor.rows::<f32>(buffer, |_, _, row| {
                own.clear();
                own.extend(row);
            });
        } else if name == ATTENTION {
            let attention = &mut self.attention;
            tensor.rows::<f32>(buffer, |_, head, row| {
                if let Some(own) = attention.get_mut(layer * heads + head) {
                    own.clear();
                    own.extend(row);
                }
            });
        }
    }
}

fn add(mode: &mut Mode, own: &mut [f32], token: usize, unit: usize, value: f32) {
    match mode {
        Mode::Sum { counts, sums } => {
            if counts.get(token) == Some(&true)
                && let (Some(size), Some(square)) =
                    (sums.size.get_mut(unit), sums.square.get_mut(unit))
            {
                *size += value.abs();
                *square += value * value;
            }
        }
        _ => {
            if let Some(own) = own.get_mut(unit) {
                *own = value;
            }
        }
    }
}

/// Everything about the token read last.
pub struct Reading<'a> {
    /// One for each unit, layer by layer.
    pub units: &'a [f32],
    pub heads: &'a [f32],
    /// The share each position gets, averaged over the heads that attend.
    pub attention: Vec<f32>,
    /// For each head, the [`LOOKS`] positions it attends to most.
    pub looks: Vec<(u32, f32)>,
    /// The stream as it stands after each layer. Empty if the engine did not hand it over.
    pub residual: &'a [Vec<f32>],
}

pub struct Replay {
    model: Model<Capture>,
    body: Body,
    /// What each token is as bytes, and back.
    ids: HashMap<Vec<u8>, i32>,
    /// The tokens it has read.
    read: Vec<i32>,
}

impl Replay {
    pub fn load(llama: &Arc<Llama>, file: &Path) -> Result<Self> {
        crate::intake::gate(file)?;
        let threads = std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).max(1));
        let capture = Capture {
            mode: Mode::Off,
            body: None,
            source: "",
            buffer: Vec::new(),
            picked: Vec::new(),
            units: Vec::new(),
            heads: Vec::new(),
            attention: Vec::new(),
            residual: Vec::new(),
        };
        let mut model = Model::load(llama, file, CONTEXT, BATCH, threads, capture)?;
        let body = explore(&mut model)?;
        let mut ids = HashMap::with_capacity(model.words);
        for id in 0..i32::try_from(model.words)? {
            ids.entry(model.piece(id)).or_insert(id);
        }
        let capture = model.observer();
        capture.units = vec![0.0; body.layers * body.units];
        capture.heads = vec![0.0; body.layers * body.heads];
        capture.attention = vec![Vec::new(); body.layers * body.heads];
        capture.body = Some(body.clone());
        Ok(Self {
            model,
            body,
            ids,
            read: Vec::new(),
        })
    }

    /// Every result the engine hands out while reading one token, with its name and shape. This
    /// is how a tensor is found by what it is called in this build, rather than by guesswork.
    pub fn names(&mut self) -> Result<Vec<(String, usize, [usize; 4])>> {
        self.model.observer().mode = Mode::Explore(HashMap::new());
        let read = self.read.len();
        self.model.read(&[0], 0, true)?;
        self.model.forget_from(read);
        let capture = self.model.observer();
        let Mode::Explore(found) = std::mem::replace(&mut capture.mode, Mode::Off) else {
            anyhow::bail!("nothing was seen");
        };
        let mut out: Vec<(String, usize, [usize; 4])> = found
            .into_iter()
            .flat_map(|(name, at)| at.into_iter().map(move |(l, s)| (name.clone(), l, s)))
            .collect();
        out.sort_by_key(|(name, layer, _)| (*layer, name.clone()));
        Ok(out)
    }

    pub fn body(&self) -> &Body {
        &self.body
    }

    /// The tokens it has read and not forgotten.
    pub fn memory(&self) -> &[i32] {
        &self.read
    }

    pub fn tokens(&self, text: &str, start: bool) -> Result<Vec<i32>> {
        self.model.tokens(text, start)
    }

    pub fn piece(&self, token: i32) -> Vec<u8> {
        self.model.piece(token)
    }

    pub fn id(&self, piece: &[u8]) -> Option<i32> {
        self.ids.get(piece).copied()
    }

    /// The tokens behind a piece of Ollama's reply. That is one, except where a character takes
    /// several: Ollama reports those together.
    pub fn ids(&self, piece: &[u8]) -> Result<Vec<i32>> {
        if let Some(id) = self.id(piece) {
            return Ok(vec![id]);
        }
        let text = std::str::from_utf8(piece).ok();
        let ids = text.map_or(Ok(Vec::new()), |text| self.tokens(text, false))?;
        ensure!(
            !ids.is_empty(),
            "Ollama wrote something that the replay does not know: {piece:?}"
        );
        Ok(ids)
    }

    pub fn ends_reply(&self, token: i32) -> bool {
        self.model.ends_reply(token)
    }

    pub fn is_start(&self, token: i32) -> bool {
        self.model.start() == token
    }

    /// Goes back to the first `length` tokens.
    pub fn rewind(&mut self, length: usize) -> Result<()> {
        if length >= self.read.len() {
            return Ok(());
        }
        let kept = self.read[..length].to_vec();
        let partial = self.model.forget_from(length);
        self.read.truncate(length);
        if !partial {
            self.read.clear();
            self.skim(&kept)?;
        }
        Ok(())
    }

    /// Reads tokens without looking.
    pub fn skim(&mut self, tokens: &[i32]) -> Result<()> {
        self.model.observer().mode = Mode::Off;
        for part in tokens.chunks(BATCH) {
            self.model.read(part, self.read.len(), false)?;
            self.read.extend(part);
        }
        Ok(())
    }

    /// Reads one token and keeps everything.
    /// Reads a run of tokens and hands over the stream leaving one layer for each of them, a
    /// batch at a time. Reading a batch in one pass is far cheaper than reading its tokens one
    /// after another, which is what makes gathering a large number of them bearable.
    ///
    /// The window is cleared whenever it would overflow, so the tokens are read as a series of
    /// windows rather than one unbroken run.
    pub fn stream(
        &mut self,
        tokens: &[i32],
        layer: usize,
        mut hear: impl FnMut(&[f32], usize) -> Result<()>,
    ) -> Result<()> {
        for part in tokens.chunks(BATCH) {
            if self.read.len() + part.len() > CONTEXT {
                self.rewind(0)?;
            }
            let capture = self.model.observer();
            capture.mode = Mode::Stream {
                layer,
                rows: Vec::new(),
            };
            let at = self.read.len();
            self.model.read(part, at, false)?;
            self.read.extend(part);
            let Mode::Stream { rows, .. } = &mut self.model.observer().mode else {
                bail!("the capture was changed under us");
            };
            let kept = std::mem::take(rows);
            hear(&kept, part.len())?;
        }
        self.model.observer().mode = Mode::Off;
        Ok(())
    }

    pub fn look(&mut self, token: i32) -> Result<Reading<'_>> {
        let position = self.read.len();
        let capture = self.model.observer();
        capture.mode = Mode::Moment;
        capture.units.fill(0.0);
        capture.heads.fill(0.0);
        capture.attention.iter_mut().for_each(Vec::clear);
        capture.residual.iter_mut().for_each(Vec::clear);
        self.model.read(&[token], position, true)?;
        self.read.push(token);
        let capture = self.model.observer();
        capture.mode = Mode::Off;

        let mut attention = vec![0.0; position + 1];
        let mut attending = 0.0;
        let mut looks = Vec::with_capacity(capture.attention.len() * LOOKS);
        for row in &capture.attention {
            let row = &row[..row.len().min(position + 1)];
            if !row.is_empty() {
                attending += 1.0;
            }
            for (sum, share) in attention.iter_mut().zip(row) {
                *sum += share;
            }
            looks.extend(largest(row));
        }
        for share in &mut attention {
            *share /= f32::max(attending, 1.0);
        }
        Ok(Reading {
            units: &capture.units,
            heads: &capture.heads,
            attention,
            looks,
            residual: &capture.residual,
        })
    }

    /// Forgets everything, reads tokens, and adds up those that are marked.
    pub fn sum(&mut self, tokens: &[i32], marked: &[bool]) -> Result<Sums> {
        self.rewind(0)?;
        let mut sums = Sums {
            tokens: 0,
            size: vec![0.0; self.body.layers * self.body.units],
            square: vec![0.0; self.body.layers * self.body.units],
            head: vec![0.0; self.body.layers * self.body.heads],
        };
        for part in tokens.chunks(BATCH) {
            let position = self.read.len();
            let counts = marked.iter().skip(position).take(part.len());
            let counts: Vec<bool> = counts.copied().collect();
            sums.tokens += counts.iter().filter(|&&c| c).count();
            self.model.observer().mode = Mode::Sum { counts, sums };
            // Predictions after each token, because the last layer skips the others.
            self.model.read(part, position, true)?;
            self.read.extend(part);
            let mode = std::mem::replace(&mut self.model.observer().mode, Mode::Off);
            let Mode::Sum { sums: back, .. } = mode else {
                anyhow::bail!("the totals were lost");
            };
            sums = back;
        }
        Ok(sums)
    }

    /// How likely each token is to come next, after the token read last.
    pub fn chances(&self) -> Vec<f32> {
        let scores = self.model.scores(0).unwrap_or_default();
        let most = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut chances: Vec<f32> = scores.iter().map(|s| (s - most).exp()).collect();
        let total: f32 = chances.iter().sum();
        chances.iter_mut().for_each(|c| *c /= total);
        chances
    }
}

/// The [`LOOKS`] largest shares with their positions, largest first. Always that many.
fn largest(row: &[f32]) -> [(u32, f32); LOOKS] {
    let mut best = [(0, 0.0); LOOKS];
    for (position, &share) in row.iter().enumerate() {
        if share > best[LOOKS - 1].1 {
            let at = best.partition_point(|b| b.1 >= share);
            best[at..].rotate_right(1);
            best[at] = (position as u32, share);
        }
    }
    best
}

/// Reads one token to find out what the model is made of.
fn explore(model: &mut Model<Capture>) -> Result<Body> {
    model.observer().mode = Mode::Explore(HashMap::new());
    model.read(&[0], 0, true)?;
    model.forget_from(0);
    let layers = model.layers;
    let capture = model.observer();
    let Mode::Explore(found) = std::mem::replace(&mut capture.mode, Mode::Off) else {
        anyhow::bail!("nothing was seen");
    };
    let has = |names: &[&'static str]| names.iter().copied().find(|n| found.contains_key(*n));
    let (unit, source, sizes) = match (has(&WEIGHTS), found.get(EXPERTS)) {
        (Some(source), Some(sizes)) => (Unit::Expert, source, sizes),
        _ => {
            let source = has(&NEURONS).context("its neurons are not in a form this can read")?;
            (Unit::Neuron, source, &found[source])
        }
    };
    let units = sizes.first().map_or(0, |(_, size)| size[0]);
    ensure!(
        units > 0 && sizes.len() == layers && sizes.iter().all(|(_, size)| size[0] == units),
        "its layers differ in ways this cannot show"
    );
    let attention = found.get(ATTENTION).map_or(&[][..], Vec::as_slice);
    let heads = attention.first().map_or(0, |(_, size)| size[2]);
    capture.source = source;
    Ok(Body {
        layers,
        unit,
        units,
        heads,
        attends: (0..layers)
            .map(|layer| attention.iter().any(|(l, _)| *l == layer))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_shares_come_first() {
        let row: Vec<f32> = (0..20).map(|i| ((i * 7) % 20) as f32 / 20.0).collect();
        let best = largest(&row);
        assert_eq!(best[0], (17, 0.95));
        assert!(best.windows(2).all(|w| w[0].1 >= w[1].1));
        assert_eq!(best[7].1, 0.6);
        assert_eq!(largest(&[0.4])[..2], [(0, 0.4), (0, 0.0)]);
    }
}
