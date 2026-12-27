//! The logit lens: what the model would say if it stopped at each layer.
//!
//! The stream running through a model is in the same space from end to end, so the model's own
//! final norm and output matrix can be applied to it at any depth, not only at the end. Doing that
//! layer by layer shows an answer taking shape in the model's own vocabulary. Nothing here is
//! drawn or guessed: it is the model's real weights applied to its real stream.
//!
//! It is a lens, not a transcript. Early layers are read through a head trained on the last one,
//! so what it shows is "what this would mean if the model stopped here", which is not the same as
//! what the model is doing there.

use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::gguf::{Block, Place, Weights};
use crate::llama::Llama;

/// Rows of the output matrix read at a time.
const CHUNK: u64 = 8192;
/// Used when the file does not say.
const EPS: f32 = 1e-5;

pub struct Lens {
    weights: Weights,
    output: Block,
    /// The final norm's weight, one for each place in the stream.
    norm: Vec<f32>,
    eps: f32,
    pub width: usize,
    pub vocab: usize,
}

impl Lens {
    /// Reads the final norm and the output matrix out of the model's own file.
    pub fn open(llama: &Llama, file: &Path) -> Result<Self> {
        let weights = Weights::open(Place::here(file))?;
        // Models that share one matrix for reading and writing words have no separate output.
        let name = ["output.weight", "token_embd.weight"]
            .into_iter()
            .find(|name| weights.blocks.contains_key(*name));
        let name = name.context("this model has no output matrix this can read")?;
        let output = weights.blocks[name].clone();
        let norm = weights
            .blocks
            .get("output_norm.weight")
            .context("this model has no final norm this can read")?
            .clone();

        let width = usize::try_from(norm.across())?;
        let vocab = usize::try_from(output.rows())?;
        ensure!(
            usize::try_from(output.across())? == width,
            "its output matrix does not match the width of its stream"
        );
        let bytes = weights.rows(&norm, 0, 1, llama.row_size(norm.kind, norm.across())?)?;
        let norm = llama.numbers(norm.kind, &bytes, width)?;

        // The file usually says how much is added before the square root is taken. It barely
        // moves the order of the words, so a miss here is not worth failing over.
        let eps = (weights.settings.iter())
            .find(|(name, _)| name.ends_with("layer_norm_rms_epsilon"))
            .and_then(|(_, value)| value.get(..4))
            .and_then(|head| Some(f32::from_le_bytes(head.try_into().ok()?)))
            .filter(|eps| (1e-9..1e-2).contains(eps))
            .unwrap_or(EPS);

        Ok(Self {
            weights,
            output,
            norm,
            eps,
            width,
            vocab,
        })
    }

    /// The model's own final norm, applied to one layer's stream.
    fn normed(&self, stream: &[f32]) -> Vec<f32> {
        let mean = stream.iter().map(|v| v * v).sum::<f32>() / self.width.max(1) as f32;
        let scale = 1.0 / (mean + self.eps).sqrt();
        (stream.iter().zip(&self.norm))
            .map(|(value, weight)| value * scale * weight)
            .collect()
    }

    /// For each layer given, the `top` likeliest words and their chances, and where `wanted`
    /// ranked. The output matrix is read once and weighed against every layer at the same time,
    /// because reading it is the slow part, not the arithmetic.
    pub fn look(
        &self,
        llama: &Llama,
        streams: &[Vec<f32>],
        top: usize,
        wanted: i32,
    ) -> Result<Vec<Layer>> {
        let ready: Vec<Vec<f32>> = streams
            .iter()
            .filter(|stream| stream.len() == self.width)
            .map(|stream| self.normed(stream))
            .collect();
        ensure!(!ready.is_empty(), "the stream was not handed over");
        let deep = ready.len();
        // One word's scores sit together, so threads can be handed slices that do not overlap.
        let mut scores = vec![0f32; self.vocab * deep];
        let row = usize::try_from(llama.row_size(self.output.kind, self.output.across())?)?;
        let hands = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 16));
        let (kind, width) = (self.output.kind, self.width);
        let total = usize::try_from(self.output.rows())?;

        let mut first = 0usize;
        while first < total {
            let count = usize::try_from(CHUNK)?.min(total - first);
            // Reading stays on one thread: it is the arithmetic that takes the time, not the file.
            let bytes = self
                .weights
                .rows(&self.output, first as u64, count as u64, row as u64)?;
            let share = count.div_ceil(hands).max(1);
            let ready = &ready;
            let bytes = &bytes;
            let part = &mut scores[first * deep..(first + count) * deep];
            std::thread::scope(|scope| -> Result<()> {
                let mut running = Vec::new();
                for (step, out) in part.chunks_mut(share * deep).enumerate() {
                    let low = step * share;
                    let high = low + out.len() / deep;
                    let mine = &bytes[low * row..high * row];
                    running.push(scope.spawn(move || -> Result<()> {
                        let numbers = llama.numbers(kind, mine, (high - low) * width)?;
                        for (at, word) in numbers.chunks_exact(width).enumerate() {
                            for (layer, stream) in ready.iter().enumerate() {
                                let dot: f32 = stream.iter().zip(word).map(|(a, b)| a * b).sum();
                                out[at * deep + layer] = dot;
                            }
                        }
                        Ok(())
                    }));
                }
                for hand in running {
                    hand.join()
                        .map_err(|_| anyhow::anyhow!("a reader stopped"))??;
                }
                Ok(())
            })?;
            first += count;
        }

        // Back into one list of scores for each layer.
        Ok((0..deep)
            .map(|layer| {
                let own = (0..self.vocab)
                    .map(|at| scores[at * deep + layer])
                    .collect();
                Layer::of(own, top, wanted)
            })
            .collect())
    }
}

/// What one layer would have said.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// The likeliest words, best first, as token and chance.
    pub best: Vec<(i32, f32)>,
    /// Where the word that was actually written came, and the chance it was given here.
    pub wanted: (u32, f32),
}

impl Layer {
    fn of(scores: Vec<f32>, top: usize, wanted: i32) -> Self {
        let most = scores.iter().copied().fold(f32::MIN, f32::max);
        let exp: Vec<f32> = scores.iter().map(|s| (s - most).exp()).collect();
        let total: f32 = exp.iter().sum();
        let chance = |at: usize| exp.get(at).copied().unwrap_or(0.0) / total.max(f32::MIN_POSITIVE);

        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_unstable_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        let best = (order.iter().take(top))
            .map(|&at| (at as i32, chance(at)))
            .collect();
        let place = usize::try_from(wanted).ok();
        let rank = place
            .and_then(|wanted| order.iter().position(|at| *at == wanted))
            .map_or(u32::MAX, |rank| rank as u32 + 1);
        Self {
            best,
            wanted: (rank, place.map_or(0.0, chance)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_is_ordered_and_adds_up() {
        let layer = Layer::of(vec![1.0, 3.0, 2.0, 0.0], 3, 2);
        assert_eq!(layer.best.len(), 3);
        assert_eq!(layer.best[0].0, 1);
        assert_eq!(layer.best[1].0, 2);
        assert_eq!(layer.best[2].0, 0);
        // The word asked after came second, and its chance is the one from that place.
        assert_eq!(layer.wanted.0, 2);
        assert!((layer.wanted.1 - layer.best[1].1).abs() < 1e-6);
        let total: f32 = layer.best.iter().map(|(_, c)| c).sum();
        assert!(total > 0.9 && total <= 1.0, "{total}");
    }

    #[test]
    fn a_word_that_is_not_there_has_no_place() {
        let layer = Layer::of(vec![1.0, 2.0], 1, 9);
        assert_eq!(layer.wanted, (u32::MAX, 0.0));
    }

    #[test]
    fn the_largest_score_wins_whatever_its_size() {
        // Scores far apart must not overflow when turned into chances.
        let layer = Layer::of(vec![800.0, 799.0, -800.0], 2, 0);
        assert_eq!(layer.best[0].0, 0);
        assert!(layer.best[0].1.is_finite() && layer.best[0].1 > 0.5);
        assert_eq!(layer.wanted.0, 1);
    }
}
