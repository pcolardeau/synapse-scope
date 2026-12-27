//! An append-only record of weights that were compared.
//!
//! Each record is sealed over the one before it, so a record cannot be changed, removed or
//! reordered without breaking the seal of every record that follows. Nothing here proves a record
//! is *true*: it shows only that the file has not been edited since it was written.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use synapse_protocol::local::Origin;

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
    /// This record and every record before it, in one number.
    #[serde(default)]
    pub seal: String,
}

impl Record {
    /// The seal this record would carry, following `previous`.
    fn sealed_with(&self, previous: &str) -> Result<String> {
        let mut bare = self.clone();
        bare.seal = String::new();
        let body = serde_json::to_vec(&bare)?;
        let mut hasher = Sha256::new();
        hasher.update(previous.as_bytes());
        hasher.update(b"\n");
        hasher.update(&body);
        Ok(hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect())
    }
}

/// Reads every record in order. A line that cannot be read at all stops the walk, because what
/// follows it cannot be sealed against anything.
pub fn read(file: &Path) -> Result<Vec<Record>> {
    if !file.exists() {
        return Ok(Vec::new());
    }
    let mut records = Vec::new();
    for (at, line) in BufReader::new(File::open(file)?).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let record = serde_json::from_str(&line)
            .with_context(|| format!("record {} of {} cannot be read", at + 1, file.display()))?;
        records.push(record);
    }
    Ok(records)
}

/// Adds one record to the end, sealed over everything already there.
pub fn append(file: &Path, mut record: Record) -> Result<Record> {
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let last = read(file)?.pop().map(|last| last.seal).unwrap_or_default();
    record.seal = record.sealed_with(&last)?;
    let mut line = serde_json::to_vec(&record)?;
    line.push(b'\n');
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)?
        .write_all(&line)?;
    Ok(record)
}

/// Walks the seals. Gives back how many records held, and the first that did not.
pub fn check(file: &Path) -> Result<(usize, Option<usize>)> {
    let records = read(file)?;
    let mut previous = String::new();
    for (at, record) in records.iter().enumerate() {
        if record.sealed_with(&previous)? != record.seal {
            return Ok((at, Some(at + 1)));
        }
        previous.clone_from(&record.seal);
    }
    Ok((records.len(), None))
}

/// The time now, written the usual way round, as UTC.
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
            seal: String::new(),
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
        // Rewrite the middle record, keeping its seal, the way someone covering a trace would.
        let mut kept = read(&file).unwrap();
        kept[1].suspect.name = "something else".into();
        let lines: Vec<_> = kept
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect();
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
        let kept = read(&file).unwrap();
        let lines: Vec<_> = [&kept[0], &kept[2]]
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect();
        std::fs::write(&file, lines.join("\n") + "\n").unwrap();
        assert_eq!(check(&file).unwrap(), (1, Some(2)));
        let _ = std::fs::remove_dir_all(&folder);
    }
}
