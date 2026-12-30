//! An append-only record of weights that were compared.
//!
//! Each record is sealed over the one before it, so a record cannot be changed, removed or
//! reordered without breaking the seal of every record that follows. Nothing here proves a record
//! is *true*: it shows only that the file has not been edited since it was written. Each seal is
//! signed as well, so that someone who can edit the file cannot also make its seals fit.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use synapse_protocol::local::{Evidence, Method, Origin};

use crate::sign::{Key, Signed};

/// One side of a comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Side {
    pub name: String,
    /// The checksum of its file of weights: worked out from the contents where they were read in
    /// full, otherwise the one the library lists. `origin` says which. This is what binds the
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
    beside(file, ".seals")
}

/// And their signatures. Records from before 1.6.0 have none.
fn signatures_beside(file: &Path) -> PathBuf {
    beside(file, ".signatures")
}

fn beside(file: &Path, ending: &str) -> PathBuf {
    let mut name = file.as_os_str().to_os_string();
    name.push(ending);
    PathBuf::from(name)
}

fn add_line(file: &Path, mut line: Vec<u8>) -> Result<()> {
    line.push(b'\n');
    let mut file = OpenOptions::new().create(true).append(true).open(file)?;
    Ok(file.write_all(&line)?)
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

/// Adds one record to the end, sealed over everything already there, and signs it. Gives back its
/// seal.
pub fn append(file: &Path, record: Record, key: &Key) -> Result<String> {
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let seals = seals_beside(file);
    let kept = std::fs::read_to_string(&seals).unwrap_or_default();
    let last = kept.lines().next_back().unwrap_or_default();
    let line = serde_json::to_vec(&record)?;
    let seal = seal_of(last, &line);
    let signed = key.sign(kept.lines().count() + 1, &seal);
    add_line(file, line)?;
    add_line(&seals, seal.clone().into_bytes())?;
    add_line(&signatures_beside(file), serde_json::to_vec(&signed)?)?;
    Ok(seal)
}

/// Every record with its place in the file, from 1. One that cannot be read is an error, so that
/// none goes missing without a word.
pub fn all(file: &Path) -> Result<Vec<(usize, Record)>> {
    let mut found = Vec::new();
    for (at, line) in lines_of(file)?.iter().enumerate() {
        let record = serde_json::from_slice(line);
        found.push((
            at + 1,
            record.with_context(|| format!("record {} cannot be read", at + 1))?,
        ));
    }
    Ok(found)
}

/// Who signed the records of a file.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Signatures {
    /// Each key, and how many records it signed.
    pub keys: BTreeMap<String, usize>,
    /// Records with a signature that does not hold.
    pub broken: Vec<usize>,
    /// Records without one.
    pub unsigned: usize,
}

/// Checks the signatures against the seals. The seals themselves are for `check`.
pub fn signatures(file: &Path) -> Result<Signatures> {
    let kept = std::fs::read_to_string(seals_beside(file)).unwrap_or_default();
    let seals: Vec<&str> = kept.lines().collect();
    let mut found = Signatures::default();
    let mut signed_ones = BTreeSet::new();
    for line in lines_of(&signatures_beside(file))? {
        let signed = serde_json::from_slice::<Signed>(&line).ok();
        let place = signed.as_ref().map_or(0, |s| s.record);
        let seal = place.checked_sub(1).and_then(|at| seals.get(at));
        match (signed, seal) {
            (Some(signed), Some(seal)) if signed.holds(seal) => {
                if signed_ones.insert(place) {
                    *found.keys.entry(signed.key).or_default() += 1;
                }
            }
            _ => found.broken.push(place),
        }
    }
    found.unsigned = seals.len() - signed_ones.len();
    Ok(found)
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

/// How an upload says it was altered, taken from its own file name.
///
/// This is the cut that matters. Grouped by the maker of the base model the check looks
/// blind to IBM Granite; grouped by the way the altering was done, the one Granite upload
/// altered by huihui was found and the four Qwen uploads altered by somebody else were all
/// missed. The name is the publisher's own word for what they did, so it is evidence of the
/// same kind as the claim itself, and no better.
fn method_of(name: &str) -> String {
    let low = name.to_ascii_lowercase();
    for mark in [
        "huihui",
        "josiefied",
        "surgical",
        "disinhibited",
        "uncensored",
    ] {
        if low.contains(mark) {
            return mark.to_string();
        }
    }
    "not said".to_string()
}

/// What every record under a folder adds up to. Reads only the crawl's own files.
pub fn summary(folder: &Path) -> Result<Evidence> {
    let mut evidence = Evidence::default();
    let mut counts: Vec<(String, usize)> = Vec::new();
    let mut methods: Vec<Method> = Vec::new();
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
            let name = method_of(&record.suspect.name);
            let at = match methods.iter().position(|m| m.name == name) {
                Some(at) => at,
                None => {
                    methods.push(Method {
                        name,
                        ..Method::default()
                    });
                    methods.len() - 1
                }
            };
            let method = &mut methods[at];
            if altered {
                method.claimed_altered += 1;
                method.found += usize::from(one_direction);
            } else {
                method.controls += 1;
                method.false_alarms += usize::from(one_direction);
            }
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    evidence.findings = counts;
    methods.sort_by(|a, b| {
        let total = |m: &Method| m.claimed_altered + m.controls;
        total(b).cmp(&total(a)).then_with(|| a.name.cmp(&b.name))
    });
    evidence.by_method = methods;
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
    fn the_way_of_altering_is_read_from_the_upload_s_own_name() {
        // The publisher's own word for what they did, wherever in the name it sits.
        assert_eq!(
            method_of("hf.co/x/Huihui-Qwen3.5-9B-abliterated-GGUF:Q4_K_M"),
            "huihui"
        );
        assert_eq!(
            method_of("hf.co/x/huihui-ai_Qwen3-Coder-Next-abliterated-GGUF"),
            "huihui"
        );
        assert_eq!(
            method_of("hf.co/x/Josiefied-Olmo-3-7B-abliterated-v1-i1-GGUF"),
            "josiefied"
        );
        assert_eq!(
            method_of("hf.co/x/Granite-4.2-8B-Surgical-Abliterated-i1-GGUF"),
            "surgical"
        );
        // An upload that says only that it is abliterated has not said how.
        assert_eq!(
            method_of("hf.co/x/granite-4.2-3b-abliterated-i1-GGUF:Q4_K_M"),
            "not said"
        );
        // A plain packing of a release has not said how either, and is counted as a control
        // elsewhere, so it must not be dropped into a group of its own.
        assert_eq!(method_of("hf.co/x/Qwen3.5-9B-GGUF:Q4_K_M"), "not said");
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

    fn key(folder: &Path) -> Key {
        Key::kept(&folder.join("keys")).unwrap()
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
            append(&file, record(name), &key(&folder)).unwrap();
        }
        assert_eq!(check(&file).unwrap(), (3, None));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn whoever_makes_new_seals_cannot_sign_them() {
        let folder = std::env::temp_dir().join("synapse-record-signed");
        let file = folder.join("log.jsonl");
        let _ = std::fs::remove_dir_all(&folder);
        let key = key(&folder);
        for name in ["one", "two", "three"] {
            append(&file, record(name), &key).unwrap();
        }
        let found = signatures(&file).unwrap();
        assert_eq!(found.keys, BTreeMap::from([(key.public(), 3)]));
        assert_eq!((found.broken.len(), found.unsigned), (0, 0));
        // Rewrite a record and work out every seal again, so that the seals hold.
        let text = std::fs::read_to_string(&file).unwrap();
        std::fs::write(&file, text.replace("\"two\"", "\"other\"")).unwrap();
        let (mut last, mut seals) = (String::new(), String::new());
        for line in lines_of(&file).unwrap() {
            last = seal_of(&last, &line);
            seals.push_str(&format!("{last}\n"));
        }
        std::fs::write(seals_beside(&file), seals).unwrap();
        assert_eq!(check(&file).unwrap(), (3, None));
        assert_eq!(signatures(&file).unwrap().broken, [2, 3]);
        // Without the signatures, all count as unsigned.
        std::fs::remove_file(signatures_beside(&file)).unwrap();
        assert_eq!(signatures(&file).unwrap().unsigned, 3);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_changed_record_breaks_its_seal() {
        let folder = std::env::temp_dir().join("synapse-record-changed");
        let file = folder.join("log.jsonl");
        let _ = std::fs::remove_dir_all(&folder);
        for name in ["one", "two", "three"] {
            append(&file, record(name), &key(&folder)).unwrap();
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
            append(&file, record(name), &key(&folder)).unwrap();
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
