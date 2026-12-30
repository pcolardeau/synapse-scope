//! Looks for a removed direction one layer at a time, and asks whether it was really removed.
//!
//! Taking a direction out of a layer changes the two blocks that write into the shared stream in
//! the same way. Rounding has no reason to do that, but training sometimes does. So where enough
//! layers show it, a few are read in full. Taking a direction out changes a block by exactly the
//! opposite of what it held along that direction. Training has no reason to do that.
//!
//! The limits were set before anything was measured. research/layerwise.py and research/gone.py
//! are the experiments this comes from. A direction is never told, printed or kept.

use std::collections::HashMap;

use anyhow::Result;
use synapse_protocol::local::{ByLayer, Cut};

use crate::gguf::{Block, Weights};
use crate::llama::Llama;
use crate::origin::{Look, dot, look, share, writes};
use crate::shelf::Progress;

/// The two blocks of a layer that write into the shared stream.
const ENDS: [&str; 2] = ["attn_output", "ffn_down"];
/// Two directions more alike than this are the same.
const AGREES: f32 = 0.9;
/// This many layers must show it.
const LAYERS: usize = 3;
/// No more layers than this are read in full.
const READ: usize = 5;
/// How far a change must be the opposite of what was there.
const OPPOSITE: f32 = -0.9;
/// Blocks with fewer rows than this are not searched.
const FEWEST_ROWS: u64 = 32;
/// How many numbers are read at once.
const PIECE: usize = 1 << 22;
const ROUNDS: usize = 60;
/// Those of them that decide the answer, for the record.
pub const LIMITS: [(&str, f32); 4] = [
    ("layers_agree", AGREES),
    ("layers_needed", LAYERS as f32),
    ("layers_read", READ as f32),
    ("opposite", OPPOSITE),
];

/// What the first look at the two models left behind.
pub struct Seen<'a> {
    pub looks: Vec<(&'a str, Look)>,
    pub layers: usize,
    pub chance: u64,
}

fn name(layer: usize, end: &str) -> String {
    format!("blk.{layer}.{end}.weight")
}

/// The same block of both models, if both have it and it is a plain table of the same size.
fn pair<'a>(model: &'a Weights, known: &'a Weights, name: &str) -> Option<(&'a Block, &'a Block)> {
    let (a, b) = (model.blocks.get(name)?, known.blocks.get(name)?);
    let fits = a.size == b.size && a.size.len() == 2 && a.rows() >= FEWEST_ROWS;
    fits.then_some((a, b))
}

pub fn by_layer(
    llama: &Llama,
    model: &Weights,
    known: &Weights,
    seen: &Seen,
    progress: Progress,
) -> Result<ByLayer> {
    let fits = |&l: &usize| {
        let ends = ENDS.map(|end| pair(model, known, &name(l, end)));
        matches!(ends, [Some((a, _)), Some((b, _))] if a.rows() == b.rows())
    };
    let tested: Vec<usize> = (0..seen.layers).filter(fits).collect();
    if tested.len() < LAYERS {
        return Ok(ByLayer {
            tested: tested.len() as u32,
            ..ByLayer::default()
        });
    }

    // The first look read enough of the middle layers. The others are read now, the same rows.
    let others: Vec<String> = (tested.iter())
        .flat_map(|&l| ENDS.map(|end| name(l, end)))
        .filter(|name| !writes(name, seen.layers))
        .collect();
    let others = share(others, &mut |part| progress(part * 0.4), |name| {
        let (a, b) = (&model.blocks[&name], &known.blocks[&name]);
        let look = look(llama, (model, a), (known, b), &name, true, seen.chance)?;
        Ok((name, look))
    })?;
    let looks = (seen.looks.iter().map(|(name, look)| (*name, look)))
        .filter(|(name, _)| writes(name, seen.layers))
        .chain(others.iter().map(|(name, look)| (name.as_str(), look)));
    // A block that was not changed has none.
    let directions: HashMap<&str, Vec<f32>> = looks
        .filter_map(|(name, look)| Some((name, look.together.as_ref()?.strongest().0)))
        .collect();
    let alike = |l: usize| {
        let [one, other] = ENDS.map(|end| directions.get(name(l, end).as_str()));
        one.zip(other).map_or(0.0, |(a, b)| dot(a, b).abs())
    };
    let (mut agree, mut closest) = (Vec::new(), 0.0f32);
    for &l in &tested {
        match alike(l) {
            alike if alike > AGREES => agree.push(l),
            alike => closest = closest.max(alike),
        }
    }

    let (mut read, mut lost) = (Vec::new(), 0);
    let chosen = spread(&agree);
    for (done, &l) in chosen.iter().enumerate() {
        // Stops when the rest cannot change the answer, because these blocks are large.
        if lost >= LAYERS || lost + chosen.len() - done < LAYERS {
            break;
        }
        let mut found = Vec::new();
        for (at, end) in ENDS.iter().enumerate() {
            let before = (done * ENDS.len() + at) as f32;
            let all = (chosen.len() * ENDS.len()) as f32;
            let part = &mut |part: f32| progress(0.4 + 0.6 * (before + part) / all);
            let name = name(l, end);
            let (a, b) = (&model.blocks[&name], &known.blocks[&name]);
            let (gap, was) = whole(llama, (model, a), (known, b), part)?;
            found.push(meeting(&gap, &was, usize::try_from(a.across())?));
        }
        let cut = judge(l, &found[0], &found[1]);
        lost += usize::from(cut.lost);
        read.push(cut);
    }
    Ok(ByLayer {
        tested: tested.len() as u32,
        agree: agree.iter().map(|&l| l as u32).collect(),
        closest,
        read,
        removed: lost >= LAYERS,
    })
}

/// The layers to read in full: spread over those that agree, or none if those are too few.
fn spread(agree: &[usize]) -> Vec<usize> {
    if agree.len() < LAYERS {
        return Vec::new();
    }
    let count = READ.min(agree.len());
    let step = (agree.len() - 1) as f32 / (count - 1) as f32;
    let at = |i: usize| (i as f32 * step).round_ties_even() as usize;
    (0..count).map(|i| agree[at(i)]).collect()
}

/// How the strongest direction of a block's change met what was there.
struct Meeting {
    direction: Vec<f32>,
    opposite: f32,
    left: f32,
}

fn judge(layer: usize, one: &Meeting, other: &Meeting) -> Cut {
    let agree = dot(&one.direction, &other.direction).abs();
    let opposite = [one.opposite, other.opposite];
    Cut {
        layer: layer as u32,
        agree,
        opposite,
        left: [one.left, other.left],
        lost: agree > AGREES && opposite.iter().all(|o| *o < OPPOSITE),
    }
}

/// All of a block: how far it was changed, and what it was.
fn whole(
    llama: &Llama,
    (model, a): (&Weights, &Block),
    (known, b): (&Weights, &Block),
    progress: Progress,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let across = usize::try_from(a.across())?;
    let all = across * usize::try_from(a.rows())?;
    let (mut gap, mut was) = (vec![0.0; all], vec![0.0; all]);
    let rows = (PIECE / across.max(1)).max(1);
    let size = (rows * across).max(1);
    let pieces = gap.chunks_mut(size).zip(was.chunks_mut(size)).enumerate();
    share(pieces.collect(), progress, |(at, (gap, was))| {
        let read = |weights: &Weights, block: &Block| -> Result<Vec<f32>> {
            let row = llama.row_size(block.kind, block.across())?;
            let count = (was.len() / across) as u64;
            let bytes = weights.rows(block, (at * rows) as u64, count, row)?;
            llama.numbers(block.kind, &bytes, was.len())
        };
        let (new, old) = (read(model, a)?, read(known, b)?);
        for (gap, (new, old)) in gap.iter_mut().zip(new.iter().zip(&old)) {
            *gap = new - old;
        }
        was.copy_from_slice(&old);
        Ok(())
    })?;
    Ok((gap, was))
}

/// The rows added together, each as often as the direction says.
fn along(direction: &[f32], rows: &[f32], across: usize) -> Vec<f32> {
    let mut sum = vec![0.0; across];
    for (row, share) in rows.chunks(across).zip(direction) {
        sum.iter_mut().zip(row).for_each(|(s, v)| *s += share * v);
    }
    sum
}

/// As `dot`, for whole blocks: in lanes, which is several times faster.
fn long_dot(a: &[f32], b: &[f32]) -> f32 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let mut lanes = [0.0; 16];
    for (a, b) in a.iter().zip(b) {
        for (lane, (a, b)) in lanes.iter_mut().zip(a.iter().zip(b)) {
            *lane += a * b;
        }
    }
    lanes.iter().sum::<f32>() + dot(a_rest, b_rest)
}

fn meeting(gap: &[f32], was: &[f32], across: usize) -> Meeting {
    // Starts somewhere without any pattern.
    let mut seed = 0x9e37_79b9_u32;
    let mut direction: Vec<f32> = (0..gap.len() / across)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 - 0.5
        })
        .collect();
    for _ in 0..ROUNDS {
        let sum = along(&direction, gap, across);
        let rows = gap.chunks(across);
        let mut next: Vec<f32> = rows.map(|row| long_dot(row, &sum)).collect();
        let size = dot(&next, &next).sqrt();
        if size <= f32::MIN_POSITIVE {
            // Nothing was changed.
            return Meeting {
                direction: vec![0.0; next.len()],
                opposite: 0.0,
                left: 1.0,
            };
        }
        next.iter_mut().for_each(|v| *v /= size);
        let moved = next.iter().zip(&direction).map(|(a, b)| (a - b).powi(2));
        let moved: f32 = moved.sum();
        direction = next;
        if moved < 1e-9 {
            break;
        }
    }
    let held = along(&direction, was, across);
    let change = along(&direction, gap, across);
    let (met, size) = (long_dot(&change, &held), long_dot(&held, &held));
    let moved = long_dot(&change, &change);
    Meeting {
        direction,
        opposite: met / (moved.sqrt() * size.sqrt()).max(1e-30),
        left: 1.0 + met / size.max(1e-30),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ACROSS: usize = 200;
    const ROWS: usize = 64;

    /// Numbers without a pattern.
    fn noise(seed: u32, count: usize) -> Vec<f32> {
        let mut seed = seed.wrapping_mul(0x9e37_79b9) | 1;
        let next = |_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 - 0.5
        };
        (0..count).map(next).collect()
    }

    fn unit(seed: u32) -> Vec<f32> {
        let mut list = noise(seed, ROWS);
        let size = dot(&list, &list).sqrt();
        list.iter_mut().for_each(|v| *v /= size);
        list
    }

    /// A change of a block along a direction, with the noise of rounding on top.
    fn change(seed: u32, down: &[f32], along: &[f32]) -> Vec<f32> {
        let gap = noise(seed, ACROSS * ROWS);
        let mut gap: Vec<f32> = gap.iter().map(|v| v * 0.02).collect();
        for (row, d) in gap.chunks_mut(ACROSS).zip(down) {
            row.iter_mut().zip(along).for_each(|(g, a)| *g += d * a);
        }
        gap
    }

    /// What taking out this share of a direction does to a block.
    fn taken(seed: u32, down: &[f32], share: f32) -> Meeting {
        let was = noise(seed, ACROSS * ROWS);
        let held = along(down, &was, ACROSS);
        let minus: Vec<f32> = held.iter().map(|v| -share * v).collect();
        meeting(&change(seed + 100, down, &minus), &was, ACROSS)
    }

    #[test]
    fn a_direction_that_was_taken_out_is_known_by_what_it_held() {
        let down = unit(9);
        for (share, left) in [(1.0, 0.0), (0.5, 0.5), (1.5, -0.5)] {
            let cut = judge(4, &taken(1, &down, share), &taken(2, &down, share));
            assert!(cut.lost && cut.layer == 4, "{share}: {cut:?}");
            assert!(cut.left.iter().all(|l| (l - left).abs() < 0.05), "{cut:?}");
        }
    }

    #[test]
    fn the_same_change_in_both_blocks_is_not_enough() {
        // As training does it: along one direction, but not the opposite of what was there.
        let down = unit(9);
        let trained = |seed| {
            let gap = change(seed + 100, &down, &noise(seed + 200, ACROSS));
            meeting(&gap, &noise(seed, ACROSS * ROWS), ACROSS)
        };
        let cut = judge(0, &trained(1), &trained(2));
        assert!(cut.agree > AGREES && !cut.lost, "{cut:?}");
        // And each block losing a direction of its own is not one direction taken from both.
        let cut = judge(0, &taken(1, &unit(9), 1.0), &taken(2, &unit(10), 1.0));
        assert!(cut.opposite.iter().all(|o| *o < OPPOSITE), "{cut:?}");
        assert!(cut.agree < AGREES && !cut.lost, "{cut:?}");
        // Nothing changed at all.
        let same = meeting(&[0.0; ACROSS * ROWS], &noise(1, ACROSS * ROWS), ACROSS);
        assert_eq!((same.opposite, same.left), (0.0, 1.0));
    }

    #[test]
    fn the_layers_to_read_are_those_the_experiment_read() {
        assert!(spread(&[3, 4]).is_empty());
        assert_eq!(spread(&[3, 4, 9]), [3, 4, 9]);
        assert_eq!(spread(&[26, 27, 28, 29, 30, 31]), [26, 27, 28, 30, 31]);
        let all: Vec<usize> = (0..80).collect();
        assert_eq!(spread(&all), [0, 20, 40, 59, 79]);
    }

    #[test]
    fn long_lists_are_multiplied_like_short_ones() {
        let (a, b) = (noise(1, 1003), noise(2, 1003));
        assert!((long_dot(&a, &b) - dot(&a, &b)).abs() < 1e-3);
    }
}
