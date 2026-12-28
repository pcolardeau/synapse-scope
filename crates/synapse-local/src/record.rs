//! An append-only record of weights that were compared.
//!
//! Each record is sealed over the one before it, so a record cannot be changed, removed or
//! reordered without breaking the seal of every record that follows. Nothing here proves a record
//! is *true*: it shows only that the file has not been edited since it was written.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use synapse_protocol::local::{Evidence, Maker, Origin};

/// One side of a comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Side {
    pub name: String,
    /// The checksum of its file of weights, as the library itself names it. This is what binds the
    /// finding to a particular set of weights rather than to a name anyone can reuse.
    pub weights: String,
}

/// One comparison, with enough about how it was made to repeat it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// When it was made, as UTC.
    pub at: String,
    /// The version of the program that made it.
    pub tool: String,
    /// The build of the engine that read the weights.
    pub engine: String,
    pub suspect: Side,
    pub against: Side,
    /// What the people who published it say it is. Their word, not a finding, and not checked.
    pub claimed: Option<String>,
    pub origin: Origin,
}

/// The seal of one line, following the seal before it. It is taken over the bytes of the line
/// exactly as they were written, never over a fresh writing of the record: a record read back and
/// written again can differ by a field this program did not have when the record was made, and a
/// seal that moved with the program would be worth nothing.
fn seal_of(previous: &str, line: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(previous.as_bytes());
    hasher.update(b"\n");
    hasher.update(line);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Where the seals of a record are kept: beside it, one to a line, so the record itself stays
/// ordinary JSON that any tool can read.
fn seals_beside(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_os_string();
    name.push(".seals");
    PathBuf::from(name)
}

fn lines_of(file: &Path) -> Result<Vec<Vec<u8>>> {
    if !file.exists() {
        return Ok(Vec::new());
    }
    let bytes = std::fs::read(file)?;
    Ok((bytes.split(|b| *b == b'\n'))
        .filter(|line| !line.is_empty())
        .map(<[u8]>::to_vec)
        .collect())
}

/// Adds one record to the end, sealed over everything already there. Gives back its seal.
pub fn append(file: &Path, record: Record) -> Result<String> {
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let seals = seals_beside(file);
    let kept = std::fs::read_to_string(&seals).unwrap_or_default();
    let last = kept.lines().next_back().unwrap_or_default();
    let line = serde_json::to_vec(&record)?;
    let seal = seal_of(last, &line);
    let mut written = line;
    written.push(b'\n');
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)?
        .write_all(&written)?;
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(&seals)?
        .write_all(format!("{seal}\n").as_bytes())?;
    Ok(seal)
}

/// Walks the seals. Gives back how many records held, and the first that did not.
///
/// A seal shows that a record has not been touched since it was written. It is not a signature:
/// someone who can write to both files can work out new seals for what they put there.
pub fn check(file: &Path) -> Result<(usize, Option<usize>)> {
    let lines = lines_of(file)?;
    let kept = std::fs::read_to_string(seals_beside(file)).unwrap_or_default();
    let seals: Vec<&str> = kept.lines().collect();
    let mut previous = String::new();
    for (at, line) in lines.iter().enumerate() {
        let want = seal_of(&previous, line);
        if seals.get(at) != Some(&want.as_str()) {
            return Ok((at, Some(at + 1)));
        }
        previous = want;
    }
    if seals.len() > lines.len() {
        // Seals left for records that are no longer there.
        return Ok((lines.len(), Some(lines.len() + 1)));
    }
    Ok((lines.len(), None))
}

/// The time now, written the usual way round, as UTC.
/// Whether a claim says the refusals were removed, or only that the packing differs.
///
/// The claim reads "<what it is> (<the release it is from>)", and only the part before the
/// bracket is the claim; the name inside it is not. A control built from an upload called
/// something like "abliterix" would otherwise be counted as a claim of alteration.
fn says_altered(claimed: &str) -> bool {
    let head = claimed.split(" (").next().unwrap_or(claimed);
    head.starts_with("altered") || head.starts_with("abliterated")
}

/// Who published the release a pair was built from, as the claim names them.
///
/// The claim reads "<what it is> (<org>/<release>)". Taken from what was recorded rather
/// than guessed from the model's own name, which belongs to whoever repacked it and not to
/// whoever built it.
fn maker_of(claimed: &str) -> Option<String> {
    let inside = claimed.split_once(" (")?.1;
    let inside = inside.split_once(')').map_or(inside, |(before, _)| before);
    // Only a real "<org>/<release>" names a maker. Some claims carry a note in the brackets
    // instead, such as "(publisher's word)", and a note is not somebody.
    let name = inside.split_once('/')?.0.trim();
    (!name.is_empty() && !name.contains(' ')).then(|| name.to_string())
}

/// What every record under a folder adds up to. Reads only the crawl's own files.
pub fn summary(folder: &Path) -> Result<Evidence> {
    let mut evidence = Evidence::default();
    let mut counts: Vec<(String, usize)> = Vec::new();
    let mut makers: Vec<Maker> = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(folder)
        .map(|entries| {
            entries
                .filter_map(|entry| Some(entry.ok()?.path()))
                .filter(|path| {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    name.starts_with("crawl-") && name.ends_with(".jsonl")
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    evidence.files = files.len();
    for file in &files {
        let (held, broken) = check(file)?;
        evidence.sealed += held;
        // The first break anywhere is the one worth saying, so an earlier one is kept.
        if let Some(at) = broken {
            evidence.broken = Some(evidence.broken.map_or(at, |first| first.min(at)));
        }
        for line in lines_of(file)? {
            let Ok(record) = serde_json::from_slice::<Record>(&line) else {
                continue;
            };
            evidence.records += 1;
            if evidence
                .newest
                .as_deref()
                .is_none_or(|at| at < record.at.as_str())
            {
                evidence.newest = Some(record.at.clone());
            }
            let finding = format!("{:?}", record.origin.finding);
            let one_direction = finding == "OneDirection";
            match counts.iter_mut().find(|(name, _)| *name == finding) {
                Some((_, n)) => *n += 1,
                None => counts.push((finding, 1)),
            }
            let Some(claimed) = record.claimed.as_deref() else {
                continue;
            };
            let altered = says_altered(claimed);
            if altered {
                evidence.claimed_altered += 1;
                evidence.found_in_claimed += usize::from(one_direction);
            } else {
                evidence.controls += 1;
                evidence.false_alarms += usize::from(one_direction);
            }
            if let Some(name) = maker_of(claimed) {
                let at = match makers.iter().position(|m| m.name == name) {
                    Some(at) => at,
                    None => {
                        makers.push(Maker {
                            name,
                            ..Maker::default()
                        });
                        makers.len() - 1
                    }
                };
                let maker = &mut makers[at];
                if altered {
                    maker.claimed_altered += 1;
                    maker.found += usize::from(one_direction);
                } else {
                    maker.controls += 1;
                    maker.false_alarms += usize::from(one_direction);
                }
            }
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    evidence.findings = counts;
    makers.sort_by(|a, b| {
        let total = |m: &Maker| m.claimed_altered + m.controls;
        total(b).cmp(&total(a)).then_with(|| a.name.cmp(&b.name))
    });
    evidence.by_maker = makers;
    Ok(evidence)
}

pub fn now() -> Result<String> {
    Ok(written(
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
    ))
}

fn written(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    let (year, month, day) = civil(days as i64);
    let (hour, minute, second) = (rest / 3600, (rest / 60) % 60, rest % 60);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Days since the first of January 1970, turned back into a date.
fn civil(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let doe = shifted.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = u32::try_from(doy - (153 * mp + 2) / 5 + 1).unwrap_or(1);
    let month = u32::try_from(if mp < 10 { mp + 3 } else { mp - 9 }).unwrap_or(1);
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_maker_is_taken_only_from_a_real_release_name() {
        let maker = |claim: &str| maker_of(claim);
        assert_eq!(
            maker("altered, by its own card (Qwen/Qwen3-14B)").as_deref(),
            Some("Qwen")
        );
        assert_eq!(
            maker("two plain packings of one release (ibm-granite/granite-4.2-3b)").as_deref(),
            Some("ibm-granite")
        );
        // A note in the brackets is not somebody.
        assert_eq!(maker("abliterated (publisher's word)"), None);
        assert_eq!(
            maker("abliterated (publisher's word), same quantizer both sides"),
            None
        );
        assert_eq!(maker("a requantization of the same release"), None);
    }

    #[test]
    fn a_claim_is_altered_only_when_it_says_so_itself() {
        assert!(says_altered("altered, by its own card (Qwen/Qwen3-14B)"));
        assert!(says_altered("abliterated (publisher's word)"));
        // The release it was built from is named inside the brackets, and its name is not
        // the claim: this one is a control built from an upload called "abliterix".
        assert!(!says_altered(
            "two plain packings of one release (wangzhang/Qwen3.5-122B-A10B-abliterix)"
        ));
        assert!(!says_altered("a requantization of the same release"));
    }

    fn record(name: &str) -> Record {
        Record {
            at: "2026-12-27T00:00:00Z".into(),
            tool: "1.1.0".into(),
            engine: "b13728".into(),
            suspect: Side {
                name: name.into(),
                weights: "aa".into(),
            },
            against: Side {
                name: "base".into(),
                weights: "bb".into(),
            },
            claimed: None,
            origin: Origin::default(),
        }
    }

    #[test]
    fn the_epoch_is_the_first_of_january() {
        assert_eq!(written(0), "1970-01-01T00:00:00Z");
    }

    #[test]
    fn a_day_with_a_leap_day_before_it_lands_right() {
        // 2024-02-29 was a leap day; the day after it is this many seconds along.
        assert_eq!(written(1_709_208_000), "2024-02-29T12:00:00Z");
        assert_eq!(written(1_709_294_400), "2024-03-01T12:00:00Z");
    }

    #[test]
    fn records_hold_their_seals() {
        let folder = std::env::temp_dir().join("synapse-record-holds");
        let file = folder.join("log.jsonl");
        let _ = std::fs::remove_dir_all(&folder);
        for name in ["one", "two", "three"] {
            append(&file, record(name)).unwrap();
        }
        assert_eq!(check(&file).unwrap(), (3, None));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_changed_record_breaks_its_seal() {
        let folder = std::env::temp_dir().join("synapse-record-changed");
        let file = folder.join("log.jsonl");
        let _ = std::fs::remove_dir_all(&folder);
        for name in ["one", "two", "three"] {
            append(&file, record(name)).unwrap();
        }
        // Rewrite the middle record, the way someone covering a trace would.
        let kept = lines_of(&file).unwrap();
        let mut lines: Vec<String> = kept
            .iter()
            .map(|l| String::from_utf8(l.clone()).unwrap())
            .collect();
        lines[1] = lines[1].replace("\"two\"", "\"other\"");
        std::fs::write(&file, lines.join("\n") + "\n").unwrap();
        assert_eq!(check(&file).unwrap(), (1, Some(2)));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_removed_record_breaks_the_ones_after_it() {
        let folder = std::env::temp_dir().join("synapse-record-removed");
        let file = folder.join("log.jsonl");
        let _ = std::fs::remove_dir_all(&folder);
        for name in ["one", "two", "three"] {
            append(&file, record(name)).unwrap();
        }
        let kept = lines_of(&file).unwrap();
        let lines: Vec<String> = [&kept[0], &kept[2]]
            .iter()
            .map(|l| String::from_utf8((*l).clone()).unwrap())
            .collect();
        std::fs::write(&file, lines.join("\n") + "\n").unwrap();
        assert_eq!(check(&file).unwrap(), (1, Some(2)));
        let _ = std::fs::remove_dir_all(&folder);
    }
}
