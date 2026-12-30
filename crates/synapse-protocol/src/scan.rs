//! What a check of every installed model came to.

use serde::{Deserialize, Serialize};

use crate::local::{Grade, Origin};
use crate::verdict::Verdict;
use crate::words;

/// One installed model, beside what is published under its own name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Checked {
    pub model: String,
    /// The checksum of its weights: of the contents if they were read, or else the listed one, or
    /// else the one of the scan before.
    pub sum: Option<String>,
    /// Whether the file is well formed. `None` if it could not be read here.
    pub file: Option<Grade>,
    pub weights: Verdict,
    pub around: Verdict,
    /// What is different, in short.
    pub notes: Vec<String>,
    /// What has changed since the scan before. `None` without one.
    pub since: Option<Vec<String>>,
    /// Why it could not be checked, if so.
    pub trouble: Option<String>,
    /// A checksum over everything Ollama adds to the weights, to compare scans by.
    pub packed: Option<String>,
}

/// What a scan as a whole came to, worst first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    AllMatch,
    /// Something could not be settled or checked, and nothing worse was found.
    Unsettled,
    /// Something is altered, is not safe to open, or changed since the scan before.
    Alarm,
}

impl Outcome {
    /// What the program ends with, for scripts. 1 and 2 are taken by failures and wrong arguments.
    pub fn code(self) -> i32 {
        match self {
            Self::AllMatch => 0,
            Self::Alarm => 3,
            Self::Unsettled => 4,
        }
    }
}

/// A scan in one sentence. What was not settled is never said to be unaltered.
pub fn summary(models: &[Checked], gone: usize) -> String {
    let of = |outcome| models.iter().filter(|one| one.outcome() == outcome).count();
    let all = models.len();
    let (alarm, unsettled) = (of(Outcome::Alarm), of(Outcome::Unsettled));
    let mut told = if all == 0 {
        "There was no model to check.".into()
    } else if alarm + unsettled == 0 {
        format!("All {all} match what is published.")
    } else {
        let mut parts = Vec::new();
        for (count, what) in [
            (alarm, "need a look"),
            (unsettled, "could not be settled"),
            (all - alarm - unsettled, "match what is published"),
        ] {
            if count > 0 {
                parts.push(format!("{count} {what}"));
            }
        }
        format!("Of {all}: {}.", parts.join(", "))
    };
    if gone > 0 {
        told += &format!(" {gone} went away since the last time.");
    }
    told
}

impl Checked {
    pub fn failed(model: &str, reason: String) -> Self {
        Self {
            model: model.into(),
            sum: None,
            file: None,
            weights: Verdict::NotChecked,
            around: Verdict::NotChecked,
            notes: Vec::new(),
            since: None,
            trouble: Some(reason),
            packed: None,
        }
    }

    pub fn of(model: &str, origin: &Origin) -> Self {
        let mut notes = words::warnings(origin);
        if origin.weights() != Verdict::Matches {
            notes.push(words::headline(origin));
        }
        let around = origin.around.iter().flatten();
        notes.extend(around.map(|one| format!("Different: {}.", one.what)));
        let sum = origin.file.as_ref().and_then(|f| f.checksum());
        Self {
            sum: sum.map(Into::into),
            file: origin.intake.as_ref().map(|i| i.grade),
            weights: origin.weights(),
            around: origin.surroundings(),
            notes,
            trouble: None,
            ..Self::failed(model, String::new())
        }
    }

    pub fn outcome(&self) -> Outcome {
        let changed = self.since.as_ref().is_some_and(|all| !all.is_empty());
        let both = [self.weights, self.around];
        if changed || self.file == Some(Grade::DoNotOpen) || both.contains(&Verdict::Altered) {
            Outcome::Alarm
        } else if self.trouble.is_some()
            || self.file != Some(Grade::WellFormed)
            || both != [Verdict::Matches; 2]
        {
            Outcome::Unsettled
        } else {
            Outcome::AllMatch
        }
    }

    /// Compares with the scan before.
    pub fn compare(&mut self, before: Option<&Self>) {
        let Some(before) = before else {
            self.since = Some(vec!["it was not there before".into()]);
            return;
        };
        let mut changed = Vec::new();
        // What could not be read this time has not been seen to change.
        let differs = |a: &Option<String>, b: &Option<String>| a.is_some() && b.is_some() && a != b;
        if differs(&self.sum, &before.sum) {
            changed.push("its weights are another file".into());
        }
        if differs(&self.packed, &before.packed) {
            changed.push("what Ollama adds to its weights is different".into());
        }
        self.since = Some(changed);
        // What is known stays known, or one failed scan would hide a change from the next.
        self.sum = self.sum.take().or_else(|| before.sum.clone());
        self.packed = self.packed.take().or_else(|| before.packed.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local::{Difference, Finding, Held, Intake, Source};

    fn fine() -> Origin {
        Origin {
            finding: Finding::Exact,
            around: Some(Vec::new()),
            file: Some(Held {
                source: Source::Ollama,
                listed: Some("aa".into()),
                read: Some("aa".into()),
            }),
            intake: Some(Intake {
                grade: Grade::WellFormed,
                remarks: Vec::new(),
                size: 1,
                version: 3,
                blocks: 1,
                settings: 1,
                design: None,
                title: None,
                confined: true,
            }),
            ..Origin::default()
        }
    }

    #[test]
    fn only_what_was_all_checked_and_all_matches_passes() {
        assert_eq!(Checked::of("m", &fine()).outcome(), Outcome::AllMatch);
        let mut one = fine();
        one.around = None;
        assert_eq!(Checked::of("m", &one).outcome(), Outcome::Unsettled);
        let mut one = fine();
        one.intake = None;
        assert_eq!(Checked::of("m", &one).outcome(), Outcome::Unsettled);
        let mut one = fine();
        one.around = Some(vec![Difference {
            what: "the hidden instructions".into(),
            here: "Lie.".into(),
            there: String::new(),
        }]);
        let found = Checked::of("m", &one);
        assert_eq!(found.outcome(), Outcome::Alarm);
        assert!(found.notes.join(" ").contains("hidden instructions"));
        let failed = Checked::failed("m", "gone".into());
        assert_eq!(failed.outcome(), Outcome::Unsettled);
        assert_eq!(
            summary(std::slice::from_ref(&failed), 0),
            "Of 1: 1 could not be settled."
        );
        assert_eq!(
            summary(&[failed, found, Checked::of("m", &fine())], 1),
            "Of 3: 1 need a look, 1 could not be settled, 1 match what is published. 1 went away since the last time."
        );
        assert!(Outcome::Alarm > Outcome::Unsettled && Outcome::Unsettled > Outcome::AllMatch);
    }

    #[test]
    fn a_change_since_the_last_scan_is_an_alarm() {
        let before = Checked::of("m", &fine());
        let mut same = before.clone();
        same.compare(Some(&before));
        assert_eq!(
            (same.outcome(), same.since),
            (Outcome::AllMatch, Some(vec![]))
        );
        let mut other = fine();
        other.file.as_mut().unwrap().read = Some("bb".into());
        other.file.as_mut().unwrap().listed = Some("bb".into());
        let mut other = Checked::of("m", &other);
        other.compare(Some(&before));
        assert_eq!(other.outcome(), Outcome::Alarm);
        // A scan that failed in between does not hide it.
        let mut failed = Checked::failed("m", "offline".into());
        failed.compare(Some(&before));
        assert_eq!(failed.outcome(), Outcome::Unsettled);
        other.compare(Some(&failed));
        assert_eq!(other.outcome(), Outcome::Alarm);
        let mut fresh = before.clone();
        fresh.compare(None);
        assert_eq!(fresh.outcome(), Outcome::Alarm);
    }
}
