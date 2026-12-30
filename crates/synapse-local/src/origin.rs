//! Compares a model's weights with a release that people know, to show whether they were altered.
//!
//! It reads a random sample of every block. The limits below were set on published versions of
//! Llama 3.1 8B: the same model converted by others, a retrained one, and two whose refusals were
//! removed.

use std::collections::BTreeSet;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::Mutex;
use std::sync::PoisonError;

use anyhow::Result;
use synapse_protocol::local::{Finding, Origin, Run, Search};

use crate::around::lines_apart;
use crate::gguf::{Block, Weights};
use crate::llama::Llama;
use crate::removal::{Met, Seen, alone, strongest};
use crate::shelf::Progress;

/// How many rows of each block are read.
const ROWS: u64 = 16;
/// And of those searched for a shared direction.
const MANY_ROWS: u64 = 256;
const READERS: usize = 8;
/// Numbers stored in full only differ by this much if they came by another way of rounding.
const FULL: f32 = 0.002;
/// A block this many times further apart than rounding explains was changed.
const BEYOND: f32 = 1.5;
/// A model of which more than this share of blocks was changed is a changed model.
const FEW: f32 = 0.02;
/// Fewer blocks than this stand out in untouched models too, where a sample happens to fall badly.
const NOISE: u32 = 3;
/// Rounding never puts the middle block further apart than this multiple of it. The untouched models
/// measured were all below 1.
const TYPICAL: f32 = 1.05;
/// Models that have nothing to do with each other are about 1 apart.
const STRANGERS: f32 = 0.7;
/// How far the shared direction must stand out from the next one.
const STANDS_OUT: f32 = 1.35;
/// Which layers count as having the shared direction, and how many of them must.
const ALIGNED: f32 = 0.9;
const MOST: f32 = 0.8;
const FEWEST_BLOCKS: usize = 6;

/// How far rounding moves numbers stored in each way, as a share of their size. Measured on Llama
/// 3.1 8B against the version stored in half precision.
fn rounding(kind: i32) -> f32 {
    match kind {
        0 | 28 => 0.0,
        1 | 30 => 0.002,
        8 => 0.006,
        14 => 0.0185,
        13 => 0.037,
        6 | 7 => 0.043,
        12 | 20 | 23 => 0.073,
        3 => 0.079,
        2 => 0.087,
        11 | 21 | 22 | 19 => 0.155,
        _ => 0.3,
    }
}

/// What was found in one block.
pub struct Look {
    layer: Option<usize>,
    /// How far apart the two are, as a share of their size.
    apart: f32,
    identical: bool,
    /// How far rounding puts them apart.
    explained: f32,
    /// As a multiple of what rounding explains.
    beyond: f32,
    /// How the changes of the rows go together, if it was searched.
    pub together: Option<Square>,
    /// The strongest directions of its change, if it was searched.
    pub met: Vec<Met>,
    /// Whether this block is one that removing a direction would change.
    wrote: bool,
}

/// A symmetric table of numbers.
pub struct Square {
    size: usize,
    cells: Vec<f32>,
}

impl Square {
    fn of(rows: &[Vec<f32>]) -> Self {
        let size = rows.len();
        let mut cells = vec![0.0; size * size];
        for i in 0..size {
            for j in 0..=i {
                let sum: f32 = rows[i].iter().zip(&rows[j]).map(|(a, b)| a * b).sum();
                cells[i * size + j] = sum;
                cells[j * size + i] = sum;
            }
        }
        Self { size, cells }
    }

    fn add(&mut self, other: &Self) {
        for (own, other) in self.cells.iter_mut().zip(&other.cells) {
            *own += other;
        }
    }

    /// The strongest direction, and its strength.
    pub fn strongest(&self) -> (Vec<f32>, f32) {
        // Starts somewhere without any pattern.
        let mut seed = 0x9e37_79b9_u32;
        let mut direction: Vec<f32> = (0..self.size)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as f32 / u32::MAX as f32 - 0.5
            })
            .collect();
        let mut strength = 0.0;
        for _ in 0..200 {
            let rows = self.cells.chunks(self.size.max(1));
            let mut next: Vec<f32> = rows.map(|row| dot(row, &direction)).collect();
            strength = dot(&next, &next).sqrt();
            if strength <= f32::MIN_POSITIVE {
                return (vec![0.0; self.size], 0.0);
            }
            next.iter_mut().for_each(|v| *v /= strength);
            direction = next;
        }
        (direction, strength)
    }

    fn without(&mut self, direction: &[f32], strength: f32) {
        for (row, a) in self.cells.chunks_mut(self.size.max(1)).zip(direction) {
            for (cell, b) in row.iter_mut().zip(direction) {
                *cell -= strength * a * b;
            }
        }
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn layer(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// Blocks that write into the stream that all layers share, in the middle layers. Removing one
/// direction from a model changes these.
pub fn writes(name: &str, layers: usize) -> bool {
    let ends = [
        ".attn_output.weight",
        ".ffn_down.weight",
        ".ffn_down_shexp.weight",
    ];
    ends.iter().any(|end| name.ends_with(end))
        && layer(name).is_some_and(|l| l >= layers / 4 && l < layers * 3 / 4)
}

/// Well-known releases that are built like this model, so it may come from one of them.
pub fn relatives(model: &str, (design, layers, width): &(String, u64, u64)) -> Vec<String> {
    let known: &[&str] = match (design.as_str(), layers, width) {
        ("llama", 16, 2048) => &["llama3.2:1b"],
        ("llama", 28, 3072) => &["llama3.2:3b"],
        ("llama", 32, 4096) => &["llama3.1:8b", "llama3:8b", "mistral:7b"],
        ("llama", 80, 8192) => &["llama3.3:70b", "llama3.1:70b"],
        ("llama", 30, 576) => &["smollm2:135m"],
        ("llama", 32, 960) => &["smollm2:360m"],
        ("llama", 24, 2048) => &["smollm2:1.7b"],
        ("qwen2", 24, 896) => &["qwen2.5:0.5b"],
        ("qwen2", 28, 1536) => &["qwen2.5:1.5b"],
        ("qwen2", 36, 2048) => &["qwen2.5:3b"],
        ("qwen2", 28, 3584) => &["qwen2.5:7b"],
        ("qwen2", 48, 5120) => &["qwen2.5:14b"],
        ("qwen2", 64, 5120) => &["qwen2.5:32b"],
        ("qwen3", 28, 1024) => &["qwen3:0.6b"],
        ("qwen3", 28, 2048) => &["qwen3:1.7b"],
        ("qwen3", 36, 2560) => &["qwen3:4b"],
        ("qwen3", 36, 4096) => &["qwen3:8b"],
        ("qwen3", 40, 5120) => &["qwen3:14b"],
        ("qwen3", 64, 5120) => &["qwen3:32b"],
        ("qwen3moe", 48, 2048) => &["qwen3:30b", "qwen3-coder:30b"],
        ("qwen35", 32, 4096) => &["qwen3.5:9b"],
        ("qwen35moe", 40, 2048) => &["qwen3.5:35b"],
        _ => &[],
    };
    let others = known.iter().filter(|name| **name != model);
    others.map(|name| (*name).into()).collect()
}

pub fn compare(
    llama: &Llama,
    model: &Weights,
    known: &Weights,
    against: &str,
    seed: Option<u64>,
    progress: Progress,
) -> Result<Origin> {
    let shared: Vec<(&String, &Block, &Block)> = (model.blocks.iter())
        .filter_map(|(name, block)| Some((name, block, known.blocks.get(name)?)))
        .collect();
    let layers = model.blocks.keys().filter_map(|n| layer(n)).max();
    let layers = layers.map_or(0, |l| l + 1);
    let mut origin = Origin {
        against: against.into(),
        finding: Finding::Unrelated,
        shared: shared.len() as u32,
        identical: 0,
        changed: 0,
        layers: vec![0.0; layers],
        direction: None,
        extra: (model.blocks.len() - shared.len()) as u32,
        missing: (known.blocks.len() - shared.len()) as u32,
        settings: changed_settings(model, known),
        template: {
            let [here, there] = [model, known].map(|w| w.text(LAID_OUT).unwrap_or_default());
            lines_apart("the chat template in the file of weights", &here, &there)
        },
        ..Origin::default()
    };
    let fitting = shared.iter().filter(|(_, a, b)| a.size == b.size).count();
    if shared.is_empty() || fitting * 10 < shared.len() * 9 {
        return Ok(origin);
    }

    // The same rows everywhere, because the direction runs down the rows.
    let chance = seed.unwrap_or_else(|| {
        // Short enough for tools that keep every number in JSON as a double.
        RandomState::new().build_hasher().finish() >> 11
    });
    origin.run = Some(run(chance));
    let mut looks = share(
        shared.clone(),
        &mut |part| progress(part * 0.5),
        |(name, a, b)| {
            let many = writes(name, layers);
            let look = look(llama, (model, a), (known, b), name, many, chance)?;
            Ok((name.as_str(), look))
        },
    )?;
    // They come back in any order, and adding numbers in another order changes the last digits.
    looks.sort_by_key(|(name, _)| *name);
    let (names, looks): (Vec<&str>, Vec<Look>) = looks.into_iter().unzip();

    origin.identical = looks.iter().filter(|l| l.identical).count() as u32;
    origin.changed = looks.iter().filter(|l| l.beyond > 1.0).count() as u32;
    for (index, own) in origin.layers.iter_mut().enumerate() {
        let of_layer = looks.iter().filter(|l| l.layer == Some(index));
        let (sum, count) = of_layer.fold((0.0, 0), |(sum, n), l| (sum + l.apart, n + 1));
        *own = sum / count.max(1) as f32;
    }
    let wrote = looks.iter().filter(|l| l.wrote);
    let (eligible, untouched) = wrote.fold((0, 0), |(n, same), l| {
        (n + 1, same + u32::from(l.identical))
    });
    let (found, mut searched) =
        direction(looks.iter().filter_map(|l| l.together.as_ref()).collect());
    origin.direction = found;
    if let Some(searched) = searched.as_mut() {
        searched.eligible = eligible;
        searched.untouched = untouched;
    }
    origin.searched = searched;
    let rounded = looks.iter().filter(|l| !l.identical && l.explained > 0.0);
    let typical = middle(rounded.map(|l| l.apart / l.explained).collect());
    let many = origin.changed as f32 > FEW * shared.len() as f32;
    origin.finding = if middle(looks.iter().map(|l| l.apart).collect()) > STRANGERS {
        Finding::Unrelated
    } else if origin.direction.is_some() {
        Finding::OneDirection
    } else if many || typical > TYPICAL {
        Finding::Changed
    } else if origin.changed >= NOISE {
        Finding::FewChanged
    } else if origin.identical == origin.shared && origin.extra + origin.missing == 0 {
        Finding::Same
    } else {
        Finding::Repackaged
    };
    // A second look, which never changes the finding.
    if !matches!(origin.finding, Finding::Unrelated | Finding::Same) {
        let seen = Seen {
            looks: names.into_iter().zip(looks).collect(),
            layers,
            chance,
        };
        let progress = &mut |part: f32| progress(0.5 + part * 0.5);
        origin.alone = Some(alone(llama, model, known, &seen, progress)?);
    }
    Ok(origin)
}

/// Shares work out over a few readers. The results come back in no special order.
pub fn share<T: Send, R: Send>(
    items: Vec<T>,
    progress: Progress,
    work: impl Fn(T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let count = items.len();
    let waiting = Mutex::new(items.into_iter());
    let results = Mutex::new(Vec::with_capacity(count));
    let failure = Mutex::new(None);
    let next = || lock(&waiting).next();
    let stop = || lock(&waiting).by_ref().for_each(drop);
    let mut told = Ok(());
    std::thread::scope(|scope| {
        for _ in 0..READERS.min(count) {
            scope.spawn(|| {
                while let Some(item) = next() {
                    match work(item) {
                        Ok(result) => lock(&results).push(result),
                        Err(error) => {
                            stop();
                            *lock(&failure) = Some(error);
                        }
                    }
                }
            });
        }
        loop {
            let done = lock(&results).len();
            told = progress(done as f32 / count.max(1) as f32);
            if told.is_err() {
                stop();
            }
            if lock(&waiting).len() == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    });
    told?;
    if let Some(error) = lock(&failure).take() {
        return Err(error);
    }
    Ok(std::mem::take(&mut *lock(&results)))
}

fn middle(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

fn lock<T>(what: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    what.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn look(
    llama: &Llama,
    (model, a): (&Weights, &Block),
    (known, b): (&Weights, &Block),
    name: &str,
    many: bool,
    chance: u64,
) -> Result<Look> {
    let layer = layer(name);
    if a.size != b.size {
        // Such as a longer list of words.
        return Ok(Look {
            layer,
            apart: 1.0,
            identical: false,
            explained: 0.0,
            beyond: f32::INFINITY,
            together: None,
            met: Vec::new(),
            wrote: many,
        });
    }
    let (across, rows) = (a.across(), a.rows());
    // Rows of one expert, if there are several.
    let near = a.size.get(1).copied().unwrap_or(1);
    let count = near.min(if many { MANY_ROWS } else { ROWS });
    let first = match many {
        true => chance % (near - count + 1),
        false => chance.rotate_left(name.len() as u32) % (rows - count + 1),
    };
    let read = |weights: &Weights, block: &Block| -> Result<Vec<u8>> {
        weights.rows(block, first, count, llama.row_size(block.kind, across)?)
    };
    let (x, y) = (read(model, a)?, read(known, b)?);
    if a.kind == b.kind && x == y {
        return Ok(Look {
            layer,
            apart: 0.0,
            identical: true,
            explained: 0.0,
            beyond: 0.0,
            together: None,
            met: Vec::new(),
            wrote: many,
        });
    }
    let numbers = usize::try_from(across * count)?;
    let x = llama.numbers(a.kind, &x, numbers)?;
    let y = llama.numbers(b.kind, &y, numbers)?;
    let gap: Vec<f32> = x.iter().zip(&y).map(|(x, y)| x - y).collect();
    let apart = dot(&gap, &gap).sqrt() / dot(&y, &y).sqrt().max(1e-12);
    let explained = rounding(a.kind).hypot(rounding(b.kind));
    let allowed = (explained * BEYOND).max(FULL);
    let met = match many && count >= 32 {
        true => strongest(&gap, &y, across as usize, 1),
        false => Vec::new(),
    };
    let together = (many && count >= 32).then(|| {
        // Against each row's own size, or a few large rows would hide the rest.
        let across = across as usize;
        let rows = gap.chunks(across).zip(y.chunks(across));
        let rows = rows.map(|(gap, own)| {
            let size = dot(own, own).sqrt().max(1e-9);
            gap.iter().map(|g| g / size).collect()
        });
        Square::of(&rows.collect::<Vec<Vec<f32>>>())
    });
    Ok(Look {
        layer,
        apart,
        identical: false,
        explained,
        beyond: apart / allowed,
        together,
        met,
        wrote: many,
    })
}

/// Whether most blocks were changed along one and the same direction: how many were, and of how many.
fn direction(blocks: Vec<&Square>) -> (Option<(u32, u32)>, Option<Search>) {
    let Some(size) = blocks.first().map(|b| b.size) else {
        // Nothing to search. Said plainly, so it is not read as "no direction was there".
        return (None, Some(Search::of(0, 0.0, 0)));
    };
    if blocks.len() < FEWEST_BLOCKS || blocks.iter().any(|b| b.size != size) {
        // Too few to tell anything from, or not alike enough to add together.
        let blocks = blocks.len() as u32;
        return (None, Some(Search::of(blocks, 0.0, 0)));
    }
    let mut all = Square {
        size,
        cells: vec![0.0; size * size],
    };
    blocks.iter().for_each(|b| all.add(b));
    let (shared, strength) = all.strongest();
    all.without(&shared, strength);
    let next = all.strongest().1;
    let aligned = blocks
        .iter()
        .filter(|b| dot(&b.strongest().0, &shared).abs() > ALIGNED)
        .count();
    let found = strength > STANDS_OUT * next && aligned as f32 >= MOST * blocks.len() as f32;
    let search = Search::of(
        blocks.len() as u32,
        if next > 0.0 {
            strength / next
        } else {
            f32::INFINITY
        },
        aligned as u32,
    );
    (
        found.then_some((aligned as u32, blocks.len() as u32)),
        Some(search),
    )
}

/// What it takes to make a comparison again.
fn run(seed: u64) -> Run {
    let limits = [
        ("full", FULL),
        ("beyond", BEYOND),
        ("few", FEW),
        ("noise", NOISE as f32),
        ("typical", TYPICAL),
        ("strangers", STRANGERS),
        ("stands_out", STANDS_OUT),
        ("aligned", ALIGNED),
        ("most", MOST),
        ("fewest_blocks", FEWEST_BLOCKS as f32),
    ];
    let limits = limits.into_iter().chain(crate::removal::LIMITS);
    Run {
        seed,
        rows: (ROWS, MANY_ROWS),
        limits: limits.map(|(name, limit)| (name.into(), limit)).collect(),
    }
}

/// The setting that holds the chat template.
const LAID_OUT: &str = "tokenizer.chat_template";

/// Settings that change how a model reads, thinks or writes, and differ. Those that only describe
/// the file, such as its title or who packed it, are left out.
fn changed_settings(model: &Weights, known: &Weights) -> Vec<String> {
    let design = known.text("general.architecture").unwrap_or_default();
    let matters = |name: &str| {
        let of_design = name.strip_prefix(design.as_str());
        name == "general.architecture"
            || name.starts_with("tokenizer.")
            || (!design.is_empty() && of_design.is_some_and(|rest| rest.starts_with('.')))
    };
    let differs = |name: &str| match (model.settings.get(name), known.settings.get(name)) {
        (None, None) => false,
        (a, b) => a != b,
    };
    let known_as = [
        (LAID_OUT, "how a chat is laid out"),
        ("tokenizer.ggml.tokens", "the list of tokens"),
        ("tokenizer.ggml.eos_token_id", "which token ends a reply"),
    ];
    let first = known_as.iter().filter(|(name, _)| differs(name));
    let names: BTreeSet<&String> = model.settings.keys().chain(known.settings.keys()).collect();
    let others = names.into_iter().filter(|name| {
        matters(name) && differs(name) && known_as.iter().all(|(known, _)| known != name)
    });
    let others = others.map(|name| {
        let only = match (
            model.settings.contains_key(name),
            known.settings.contains_key(name),
        ) {
            (true, false) => " (only in this model)",
            (false, true) => " (only in the other)",
            _ => "",
        };
        format!("{name}{only}")
    });
    first
        .map(|(_, what)| (*what).into())
        .chain(others)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn rows(seed: u32) -> Vec<Vec<f32>> {
        noise(seed, 64 * 200).chunks(200).map(Vec::from).collect()
    }

    fn found(blocks: Vec<Square>) -> Option<(u32, u32)> {
        direction(blocks.iter().collect()).0
    }

    #[test]
    fn a_direction_that_all_layers_share_is_found() {
        let down = noise(99, 64);
        let marked = |seed: u32, size: f32| {
            let (mut rows, along) = (rows(seed), noise(seed + 500, 200));
            for (row, d) in rows.iter_mut().zip(&down) {
                for (cell, a) in row.iter_mut().zip(&along) {
                    *cell += size * d * a;
                }
            }
            Square::of(&rows)
        };
        assert_eq!(
            found((1..9).map(|s| marked(s, 3.0)).collect()),
            Some((8, 8))
        );
        assert_eq!(found((1..9).map(|s| Square::of(&rows(s))).collect()), None);
        // Not enough of them.
        assert_eq!(found((1..4).map(|s| marked(s, 3.0)).collect()), None);
        assert_eq!(found(Vec::new()), None);
        // One in each layer, but never the same.
        let own = |seed: u32| {
            let (mut rows, down) = (rows(seed), noise(seed + 900, 64));
            let along = noise(seed + 500, 200);
            for (row, d) in rows.iter_mut().zip(&down) {
                row.iter_mut()
                    .zip(&along)
                    .for_each(|(c, a)| *c += 3.0 * d * a);
            }
            Square::of(&rows)
        };
        assert_eq!(found((1..9).map(own).collect()), None);
    }

    #[test]
    fn work_is_done_once_each_and_stops_when_it_must() {
        let quiet = &mut |_| Ok(());
        let mut done = share((0..50).collect(), quiet, |n: u32| Ok(n * 2)).unwrap();
        done.sort_unstable();
        assert_eq!(done, (0..50).map(|n| n * 2).collect::<Vec<_>>());
        assert!(share(Vec::<u32>::new(), quiet, Ok).unwrap().is_empty());
        let failed = share((0..50).collect(), quiet, |n: u32| {
            anyhow::ensure!(n != 7, "the seventh");
            Ok(n)
        });
        assert_eq!(failed.unwrap_err().to_string(), "the seventh");
        let stop = &mut |_| anyhow::bail!("stopped");
        assert!(share((0..50).collect::<Vec<u32>>(), stop, Ok).is_err());
    }

    #[test]
    fn the_blocks_to_search_are_in_the_middle() {
        assert!(writes("blk.10.attn_output.weight", 32));
        assert!(writes("blk.23.ffn_down.weight", 32));
        assert!(!writes("blk.24.ffn_down.weight", 32));
        assert!(!writes("blk.10.ffn_up.weight", 32));
        assert!(!writes("output.weight", 32));
    }
}
