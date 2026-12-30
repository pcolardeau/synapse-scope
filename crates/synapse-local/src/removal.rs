//! Asks of each block on its own whether a direction was taken out of it.
//!
//! Taking a direction out changes a block by exactly the opposite of what it held along that
//! direction. Rounding and training have no reason to do that. So one block is enough to see it,
//! whatever was done to the others.
//!
//! A sample of every block is looked at first. If enough of them hint at it, those that do so most are
//! read in full, where the answer is clear.
//!
//! Rescaling a whole block hides that, because every direction of it shrinks. So if this finds
//! nothing, layers count too if the strongest changes of both their blocks run along one and the same
//! direction, and both lost what they held there. Rescaling does not do that.
//!
//! research/bench.py is where the limits come from. A direction is never told, printed or kept.

use anyhow::Result;
use synapse_protocol::local::{Alone, Cut, Hint};

use crate::gguf::{Block, Weights};
use crate::llama::Llama;
use crate::origin::{Look, dot, look, share, writes};
use crate::shelf::Progress;

/// The blocks of a layer that write into the shared stream.
const ENDS: [&str; 2] = ["attn_output", "ffn_down"];
/// A sample that is the opposite of what was there by this much is worth reading in full.
const HINT: f32 = -0.15;
/// How far the change of a whole block must be the opposite of what was there.
const OPPOSITE: f32 = -0.9;
/// And no more than this may be left of it. Rounding can shrink a block by a little.
const LEFT: f32 = 0.9;
/// This many blocks must show it.
const BLOCKS: usize = 3;
/// No more blocks than this are read in full.
const READ: usize = 6;
/// How alike the strongest changes of both blocks of a layer must be, whichever way they point.
const AGREES: f32 = 0.9;
/// And no more such layers than this are read.
const LAYERS_READ: usize = 5;
/// If its strongest directions explain this much of a change, it is a narrow one.
const NARROW: f32 = 0.4;
/// A change with more than this in a single row or column is about that one, not a direction. Packing
/// treats a row or a column of very large weights in a way of its own.
const SINGLE: f32 = 0.5;
/// If more of its directions than this went the other way, the whole block was made smaller.
const MANY: usize = 4;
/// A direction of a whole block went the other way if it is this much the opposite.
const SMALLER: f32 = -0.5;
/// Blocks with fewer rows than this are not searched.
const FEWEST_ROWS: u64 = 32;
/// How many directions of a change are looked at, and how many more are carried along to find them.
const TOP: usize = 8;
const EXTRA: usize = 4;
const ROUNDS: usize = 12;
/// How many numbers are read at once.
const PIECE: usize = 1 << 22;
/// How many threads work on a whole block.
const WORKERS: usize = 4;

/// Those that decide the answer, for the record.
pub const LIMITS: [(&str, f32); 12] = [
    ("hint", HINT),
    ("opposite", OPPOSITE),
    ("left", LEFT),
    ("blocks_needed", BLOCKS as f32),
    ("blocks_read", READ as f32),
    ("narrow", NARROW),
    ("directions", TOP as f32),
    ("single", SINGLE),
    ("many", MANY as f32),
    ("smaller", SMALLER),
    ("agrees", AGREES),
    ("layers_read", LAYERS_READ as f32),
];

/// What the first look at the two models left behind.
pub struct Seen<'a> {
    pub looks: Vec<(&'a str, Look)>,
    pub layers: usize,
    pub chance: u64,
}

/// One direction of a block's change, and how it met what was there.
#[derive(Debug, Clone)]
pub struct Met {
    direction: Vec<f32>,
    /// -1 if the change is exactly the opposite of what was there.
    opposite: f32,
    /// The share of what was there that is left.
    left: f32,
    /// The share of the whole change that lies along it.
    share: f32,
    /// The largest share of it that lies in a single column, and in a single row.
    column: f32,
    row: f32,
}

impl Met {
    /// Whether it is about more than a single row or column.
    fn wide(&self) -> bool {
        self.column < SINGLE && self.row < SINGLE
    }

    fn lost(&self) -> bool {
        self.wide() && self.opposite < OPPOSITE && self.left < LEFT
    }
}

/// Whether the whole block was made smaller, which rescaling does. That is no direction taken out.
fn smaller(met: &[Met], than: f32) -> bool {
    met.iter().filter(|m| m.opposite < than).count() > MANY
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

fn hint(layer: usize, end: &str, met: &[Met]) -> Hint {
    let wide = || met.iter().filter(|m| m.wide());
    let few = wide().map(|m| m.share).sum();
    let opposite = match smaller(met, HINT) {
        true => 0.0,
        false => wide().map(|m| m.opposite).fold(0.0, f32::min),
    };
    Hint {
        layer: layer as u32,
        forward: end == ENDS[1],
        opposite,
        few,
        narrow: few > NARROW,
    }
}

pub fn alone(
    llama: &Llama,
    model: &Weights,
    known: &Weights,
    seen: &Seen,
    progress: Progress,
) -> Result<Alone> {
    let all = (0..seen.layers).flat_map(|l| ENDS.map(|end| (l, end)));
    let tested: Vec<(usize, &str)> = all
        .filter(|(l, end)| pair(model, known, &name(*l, end)).is_some())
        .collect();

    // The first look read enough of the middle layers. The others are read now, the same rows.
    let others = tested.iter().copied();
    let others = others.filter(|(l, end)| !writes(&name(*l, end), seen.layers));
    let others = share(
        others.collect(),
        &mut |part| progress(part * 0.4),
        |(l, end)| {
            let name = name(l, end);
            let (a, b) = (&model.blocks[&name], &known.blocks[&name]);
            let look = look(llama, (model, a), (known, b), &name, true, seen.chance)?;
            Ok((name, look))
        },
    )?;
    let first = seen.looks.iter().map(|(name, look)| (*name, look));
    let first = first.filter(|(name, _)| writes(name, seen.layers));
    let looks: std::collections::HashMap<&str, &Look> = first
        .chain(others.iter().map(|(name, look)| (name.as_str(), look)))
        .collect();
    let each: Vec<Hint> = (tested.iter())
        .map(|&(l, end)| {
            let met = looks.get(name(l, end).as_str()).map(|look| &look.met[..]);
            hint(l, end, met.unwrap_or_default())
        })
        .collect();

    let chosen = worth_reading(&each);
    let (mut read, mut lost) = (Vec::new(), 0);
    for (done, one) in chosen.iter().enumerate() {
        // Stops when the rest cannot change the answer, because these blocks are large.
        if lost >= BLOCKS || lost + chosen.len() - done < BLOCKS {
            break;
        }
        let part = &mut |part: f32| progress(0.4 + 0.6 * (done as f32 + part) / READ as f32);
        let layer = one.layer as usize;
        let name = name(layer, ENDS[usize::from(one.forward)]);
        let (a, b) = (&model.blocks[&name], &known.blocks[&name]);
        let (gap, was) = whole(llama, (model, a), (known, b), part)?;
        let met = strongest(&gap, &was, usize::try_from(a.across())?, WORKERS);
        let cut = judge(one, &met);
        lost += usize::from(cut.lost());
        read.push(cut);
    }
    let narrow = each.iter().filter(|h| h.narrow).count();
    let mut removed = lost >= BLOCKS;
    if !removed {
        let alike = |l: usize| {
            let [one, other] = ENDS.map(|end| {
                let look = looks.get(name(l, end).as_str())?;
                Some(look.together.as_ref()?.strongest().0)
            });
            matches!((one, other), (Some(a), Some(b)) if a.len() == b.len() && dot(&a, &b).abs() > AGREES)
        };
        let agree: Vec<usize> = (0..seen.layers).filter(|&l| alike(l)).collect();
        let both = both_lost(llama, (model, known), &spread(&agree), &mut |part| {
            progress(0.7 + 0.3 * part)
        })?;
        removed = !both.is_empty();
        read.extend(both);
    }
    Ok(Alone {
        narrow: narrow as u32,
        patched: narrow >= BLOCKS,
        each,
        read,
        removed,
    })
}

/// The layers of which both blocks lost one and the same direction, or none if those are too few.
fn both_lost(
    llama: &Llama,
    (model, known): (&Weights, &Weights),
    layers: &[usize],
    progress: Progress,
) -> Result<Vec<Cut>> {
    let (mut cuts, mut lost) = (Vec::new(), 0);
    for (done, &layer) in layers.iter().enumerate() {
        if lost >= BLOCKS || lost + layers.len() - done < BLOCKS {
            break;
        }
        let mut found = Vec::new();
        for (at, end) in ENDS.iter().enumerate() {
            let before = (done * ENDS.len() + at) as f32;
            let all = (layers.len() * ENDS.len()) as f32;
            let name = name(layer, end);
            let (a, b) = (&model.blocks[&name], &known.blocks[&name]);
            let part = &mut |part: f32| progress((before + part) / all);
            let (gap, was) = whole(llama, (model, a), (known, b), part)?;
            let met = strongest(&gap, &was, usize::try_from(a.across())?, WORKERS);
            found.extend(met.into_iter().next());
        }
        if let [one, other] = &found[..]
            && same_lost(one, other)
        {
            lost += 1;
            cuts.extend([(false, one), (true, other)].map(|(forward, met)| Cut {
                layer: layer as u32,
                forward,
                opposite: met.opposite,
                left: met.left,
                directions: 1,
            }));
        }
    }
    Ok(if lost >= BLOCKS { cuts } else { Vec::new() })
}

fn same_lost(one: &Met, other: &Met) -> bool {
    let alike = one.direction.len() == other.direction.len()
        && dot(&one.direction, &other.direction).abs() > AGREES;
    alike && [one, other].iter().all(|m| m.opposite < OPPOSITE)
}

/// The layers to read in full: spread over those that agree, or none if those are too few.
fn spread(agree: &[usize]) -> Vec<usize> {
    if agree.len() < BLOCKS {
        return Vec::new();
    }
    let count = LAYERS_READ.min(agree.len());
    let step = (agree.len() - 1) as f32 / (count - 1) as f32;
    let at = |i: usize| (i as f32 * step).round_ties_even() as usize;
    (0..count).map(|i| agree[at(i)]).collect()
}

/// The blocks to read in full: those that hint at it most, or none if those are too few.
fn worth_reading(each: &[Hint]) -> Vec<Hint> {
    let mut found: Vec<Hint> = each.iter().filter(|h| h.opposite < HINT).copied().collect();
    if found.len() < BLOCKS {
        return Vec::new();
    }
    found.sort_by(|a, b| a.opposite.total_cmp(&b.opposite));
    found.truncate(READ);
    found
}

fn judge(one: &Hint, met: &[Met]) -> Cut {
    let clearest = met.iter().min_by(|a, b| {
        // One that was taken out counts before one that only points the other way.
        (b.lost().cmp(&a.lost())).then(a.opposite.total_cmp(&b.opposite))
    });
    Cut {
        layer: one.layer,
        forward: one.forward,
        opposite: clearest.map_or(0.0, |m| m.opposite),
        left: clearest.map_or(1.0, |m| m.left),
        directions: match smaller(met, SMALLER) {
            true => 0,
            false => met.iter().filter(|m| m.lost()).count() as u32,
        },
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

/// As `dot`, for long rows: in lanes, which is several times faster.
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

/// Runs a job over pieces of the rows at once, and gives the results in order.
fn at_once<T: Send>(
    rows: usize,
    workers: usize,
    job: impl Fn(std::ops::Range<usize>) -> T + Sync,
) -> Vec<T> {
    let piece = rows.div_ceil(workers).max(1);
    let pieces: Vec<_> = (0..rows).step_by(piece).collect();
    if pieces.len() < 2 {
        return vec![job(0..rows)];
    }
    std::thread::scope(|scope| {
        let job = &job;
        let started: Vec<_> = (pieces.into_iter())
            .map(|from| scope.spawn(move || job(from..(from + piece).min(rows))))
            .collect();
        let ended = started.into_iter().map(|one| one.join());
        ended
            .map(|one| one.unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
            .collect()
    })
}

/// The rows of a table added together, each as often as each of the directions says.
fn along(directions: &[Vec<f32>], table: &[f32], across: usize, workers: usize) -> Vec<Vec<f32>> {
    let rows = table.len() / across.max(1);
    let parts = at_once(rows, workers, |part| {
        let mut sums = vec![vec![0.0f32; across]; directions.len()];
        for at in part {
            let row = &table[at * across..(at + 1) * across];
            for (sum, direction) in sums.iter_mut().zip(directions) {
                let share = direction[at];
                sum.iter_mut().zip(row).for_each(|(s, v)| *s += share * v);
            }
        }
        sums
    });
    let mut parts = parts.into_iter();
    let mut all = parts.next().unwrap_or_default();
    for part in parts {
        for (sum, more) in all.iter_mut().zip(&part) {
            sum.iter_mut().zip(more).for_each(|(s, v)| *s += v);
        }
    }
    all
}

/// Makes directions stand at right angles to each other, each of size 1. One with nothing of its own
/// becomes 0.
fn square_up(directions: &mut [Vec<f32>]) {
    for at in 0..directions.len() {
        let (before, rest) = directions.split_at_mut(at);
        let own = &mut rest[0];
        let size = long_dot(own, own).sqrt();
        // Twice, because once leaves an error in half precision.
        for _ in 0..2 {
            for other in &*before {
                let shared = long_dot(own, other);
                own.iter_mut()
                    .zip(other)
                    .for_each(|(v, o)| *v -= shared * o);
            }
        }
        let left = long_dot(own, own).sqrt();
        let scale = match left > size * 1e-5 && left > f32::MIN_POSITIVE {
            true => 1.0 / left,
            false => 0.0,
        };
        own.iter_mut().for_each(|v| *v *= scale);
    }
}

/// The axes of a small symmetric table, as rows, longest first. By turning two at a time (Jacobi).
fn axes(mut table: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let size = table.len();
    let mut axes: Vec<Vec<f64>> = (0..size)
        .map(|i| (0..size).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    for _ in 0..30 {
        for p in 0..size {
            for q in p + 1..size {
                if table[p][q].abs() < 1e-300 {
                    continue;
                }
                let turn = 0.5 * (2.0 * table[p][q]).atan2(table[p][p] - table[q][q]);
                let (sin, cos) = turn.sin_cos();
                for row in &mut table {
                    (row[p], row[q]) = (cos * row[p] + sin * row[q], cos * row[q] - sin * row[p]);
                }
                for k in 0..size {
                    let (a, b) = (table[p][k], table[q][k]);
                    (table[p][k], table[q][k]) = (cos * a + sin * b, cos * b - sin * a);
                    let (a, b) = (axes[p][k], axes[q][k]);
                    (axes[p][k], axes[q][k]) = (cos * a + sin * b, cos * b - sin * a);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..size).collect();
    order.sort_by(|&a, &b| table[b][b].total_cmp(&table[a][a]));
    order
        .into_iter()
        .map(|at| std::mem::take(&mut axes[at]))
        .collect()
}

/// How much of a list's size its largest number has.
fn peak(list: &[f32]) -> f32 {
    let most = list.iter().map(|v| v * v).fold(0.0, f32::max);
    most / long_dot(list, list).max(1e-30)
}

/// The strongest directions of a block's change, strongest first, and how each met what was there.
pub fn strongest(gap: &[f32], was: &[f32], across: usize, workers: usize) -> Vec<Met> {
    let rows = gap.len() / across.max(1);
    let all = at_once(rows, workers, |part| {
        let part = &gap[part.start * across..part.end * across];
        f64::from(long_dot(part, part))
    });
    let all: f64 = all.iter().sum();
    if all <= 0.0 {
        return Vec::new();
    }
    // Starts somewhere without any pattern.
    let mut seed = 0x9e37_79b9_u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32 - 0.5
    };
    let mut found: Vec<Vec<f32>> = (0..(TOP + EXTRA).min(rows))
        .map(|_| (0..rows).map(|_| next()).collect())
        .collect();
    square_up(&mut found);
    for _ in 0..ROUNDS {
        let sums = along(&found, gap, across, workers);
        let parts = at_once(rows, workers, |part| {
            let of = |sum: &Vec<f32>| -> Vec<f32> {
                let rows = gap[part.start * across..part.end * across].chunks(across);
                rows.map(|row| long_dot(row, sum)).collect()
            };
            sums.iter().map(of).collect::<Vec<_>>()
        });
        for (at, one) in found.iter_mut().enumerate() {
            *one = parts.iter().flat_map(|part| &part[at]).copied().collect();
        }
        square_up(&mut found);
    }
    let change = along(&found, gap, across, workers);
    let held = along(&found, was, across, workers);
    let table = (change.iter())
        .map(|a| (change.iter().map(|b| f64::from(long_dot(a, b)))).collect())
        .collect();
    let turned = |axis: &[f64], from: &[Vec<f32>]| {
        let mut sum = vec![0.0f32; across];
        for (share, one) in axis.iter().zip(from) {
            sum.iter_mut()
                .zip(one)
                .for_each(|(s, v)| *s += *share as f32 * v);
        }
        sum
    };
    let turned_rows = |axis: &[f64]| {
        let mut sum = vec![0.0f32; rows];
        for (share, one) in axis.iter().zip(&found) {
            (sum.iter_mut().zip(one)).for_each(|(s, v)| *s += *share as f32 * v);
        }
        sum
    };
    let axes = axes(table).into_iter().take(TOP);
    axes.map(|axis| {
        let (change, held) = (turned(&axis, &change), turned(&axis, &held));
        let (met, size) = (long_dot(&change, &held), long_dot(&held, &held));
        let moved = long_dot(&change, &change);
        let direction = turned_rows(&axis);
        Met {
            opposite: met / (moved.sqrt() * size.sqrt()).max(1e-30),
            left: 1.0 + met / size.max(1e-30),
            share: (f64::from(moved) / all) as f32,
            column: peak(&change),
            row: peak(&direction),
            direction,
        }
    })
    .collect()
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

    /// The same change with the noise of rounding on top, and what a block held before.
    fn rounded(seed: u32, change: &[f32]) -> Vec<f32> {
        let noise = noise(seed, ACROSS * ROWS);
        change
            .iter()
            .zip(noise)
            .map(|(c, n)| c + 0.02 * n)
            .collect()
    }

    fn directions(seeds: &[u32]) -> Vec<Vec<f32>> {
        let mut all: Vec<Vec<f32>> = seeds.iter().map(|s| noise(*s, ROWS)).collect();
        square_up(&mut all);
        all
    }

    /// A change along some directions, by what each is changed by.
    fn change(down: &[Vec<f32>], by: &[Vec<f32>]) -> Vec<f32> {
        let mut gap = vec![0.0; ACROSS * ROWS];
        for (down, by) in down.iter().zip(by) {
            for (row, d) in gap.chunks_mut(ACROSS).zip(down) {
                row.iter_mut().zip(by).for_each(|(g, a)| *g += d * a);
            }
        }
        gap
    }

    fn taken(seed: u32, down: &[Vec<f32>], share: f32) -> Cut {
        let was = noise(seed, ACROSS * ROWS);
        let mut by = along(down, &was, ACROSS, 1);
        by.iter_mut().flatten().for_each(|v| *v *= -share);
        let gap = rounded(seed + 100, &change(down, &by));
        judge(&hint(4, ENDS[0], &[]), &strongest(&gap, &was, ACROSS, 2))
    }

    #[test]
    fn a_direction_that_was_taken_out_is_known_by_what_it_held() {
        for (share, left) in [(1.0, 0.0), (0.5, 0.5), (0.25, 0.75), (1.5, -0.5)] {
            let cut = taken(1, &directions(&[9]), share);
            assert!(cut.lost() && cut.layer == 4, "{share}: {cut:?}");
            assert_eq!(cut.directions, 1, "{share}: {cut:?}");
            assert!((cut.left - left).abs() < 0.05, "{share}: {cut:?}");
        }
        // Several at once are each seen.
        assert_eq!(taken(1, &directions(&[9, 10, 11]), 1.0).directions, 3);
    }

    #[test]
    fn a_change_that_is_not_the_opposite_is_no_removal() {
        let was = noise(1, ACROSS * ROWS);
        let seen = |gap: &[f32]| judge(&hint(0, ENDS[1], &[]), &strongest(gap, &was, ACROSS, 1));
        // As training does it: along one direction, whatever was there.
        let down = directions(&[9]);
        let trained = change(&down, &[noise(300, ACROSS)]);
        assert!(!seen(&rounded(2, &trained)).lost());
        // More of what was there.
        let more = change(&down, &along(&down, &was, ACROSS, 1));
        assert!(seen(&rounded(2, &more)).opposite > OPPOSITE);
        // The whole block a little smaller, as some ways of rounding leave it.
        let smaller: Vec<f32> = was.iter().map(|v| -0.03 * v).collect();
        let cut = seen(&smaller);
        assert!(cut.opposite < OPPOSITE && !cut.lost(), "{cut:?}");
        // Nothing changed at all.
        assert!(strongest(&[0.0; ACROSS * ROWS], &was, ACROSS, 1).is_empty());
    }

    #[test]
    fn a_block_that_was_rescaled_lost_no_direction() {
        // As in Qwen's own packing of Qwen3: all of it shrinks, the larger columns more.
        let large = |at: usize| at % ACROSS < 20;
        let was: Vec<f32> = (noise(1, ACROSS * ROWS).iter().enumerate())
            .map(|(at, v)| if large(at) { 20.0 * v } else { *v })
            .collect();
        let shrunk: Vec<f32> = (was.iter().enumerate())
            .map(|(at, v)| -v * if large(at) { 0.9 } else { 0.01 })
            .collect();
        let met = strongest(&rounded(2, &shrunk), &was, ACROSS, 1);
        assert!(met.iter().all(|m| m.opposite < -0.9), "{met:?}");
        assert!(!judge(&hint(0, ENDS[1], &[]), &met).lost(), "{met:?}");
        assert_eq!(hint(0, ENDS[1], &met).opposite, 0.0);
    }

    #[test]
    fn a_change_of_a_single_row_or_column_is_no_direction() {
        let was = noise(1, ACROSS * ROWS);
        let one = |here: &dyn Fn(usize) -> bool, share: f32| -> Vec<f32> {
            let all = was.iter().enumerate();
            all.map(|(at, v)| if here(at) { share * v } else { 0.0 })
                .collect()
        };
        let row = one(&|at| at / ACROSS == 7, -0.9);
        let column = one(&|at| at % ACROSS == 7, -30.0);
        for gap in [row, column] {
            let met = strongest(&gap, &was, ACROSS, 1);
            assert!(!judge(&hint(0, ENDS[1], &[]), &met).lost(), "{met:?}");
            assert!(!hint(0, ENDS[1], &met).narrow, "{met:?}");
        }
    }

    #[test]
    fn a_change_along_few_directions_is_narrow_and_rounding_is_not() {
        let was = noise(1, ACROSS * ROWS);
        let of = |gap: &[f32]| hint(0, ENDS[0], &strongest(gap, &was, ACROSS, 1));
        let patch = change(&directions(&[9, 10]), &[noise(5, ACROSS), noise(6, ACROSS)]);
        assert!(of(&rounded(2, &patch)).narrow);
        assert!(!of(&noise(2, ACROSS * ROWS)).narrow);
    }

    #[test]
    fn work_shared_out_gives_the_same_answer() {
        let (gap, was) = (noise(3, ACROSS * ROWS), noise(4, ACROSS * ROWS));
        let [one, four] = [1, 4].map(|workers| strongest(&gap, &was, ACROSS, workers));
        assert_eq!(one.len(), TOP);
        for (a, b) in one.iter().zip(&four) {
            assert!((a.share - b.share).abs() < 1e-3 && (a.left - b.left).abs() < 1e-3);
        }
    }

    #[test]
    fn both_blocks_losing_the_same_direction_counts_even_if_rescaled() {
        // Every direction shrinks by a tenth of what it held, and one is gone.
        let met = |seed: u32, down: &[Vec<f32>]| {
            let was = noise(seed, ACROSS * ROWS);
            let mut by = along(down, &was, ACROSS, 1);
            by.iter_mut().flatten().for_each(|v| *v *= -0.9);
            let gone = change(down, &by);
            let gap: Vec<f32> = gone.iter().zip(&was).map(|(g, w)| g - 0.1 * w).collect();
            strongest(&gap, &was, ACROSS, 1)
        };
        let (one, other) = (met(1, &directions(&[9])), met(2, &directions(&[9])));
        assert!(!judge(&hint(0, ENDS[0], &[]), &one).lost(), "{one:?}");
        assert!(same_lost(&one[0], &other[0]));
        // Rescaled alone, the strongest directions of two blocks have nothing in common.
        let scaled = |seed: u32| {
            let was = noise(seed, ACROSS * ROWS);
            let gap: Vec<f32> = was.iter().map(|v| -0.5 * v).collect();
            strongest(&gap, &was, ACROSS, 1)
        };
        assert!(!same_lost(&scaled(1)[0], &scaled(2)[0]));
    }

    #[test]
    fn the_layers_to_read_are_spread_over_those_that_agree() {
        assert!(spread(&[3, 4]).is_empty());
        assert_eq!(spread(&[3, 4, 9]), [3, 4, 9]);
        let all: Vec<usize> = (0..80).collect();
        assert_eq!(spread(&all), [0, 20, 40, 59, 79]);
    }

    #[test]
    fn only_blocks_that_hint_at_it_are_read() {
        let of = |layer, opposite| Hint {
            layer,
            forward: false,
            opposite,
            few: 0.0,
            narrow: false,
        };
        assert!(worth_reading(&[of(1, -0.3), of(2, -0.4), of(3, -0.1)]).is_empty());
        let all: Vec<Hint> = (0..9).map(|l| of(l, -0.2 - l as f32 / 100.0)).collect();
        let chosen: Vec<u32> = worth_reading(&all).iter().map(|h| h.layer).collect();
        assert_eq!(chosen, [8, 7, 6, 5, 4, 3]);
    }
}
