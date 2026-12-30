//! Whether a file of weights is well formed, from reading its list and none of its numbers.

use std::fmt;

use serde::{Deserialize, Serialize};

/// How much something in the file matters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Grade {
    WellFormed,
    /// Unusual, and worth reading. It can be harmless.
    Look,
    /// No program that packs models writes this, and it can harm one that reads it.
    DoNotOpen,
}

impl fmt::Display for Grade {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::WellFormed => "well formed",
            Self::Look => "needs a look",
            Self::DoNotOpen => "do not open",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Remark {
    pub grade: Grade,
    pub what: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Intake {
    pub grade: Grade,
    pub remarks: Vec<Remark>,
    pub size: u64,
    pub version: u32,
    pub blocks: u64,
    pub settings: u64,
    /// What it says it is. Its own word.
    pub design: Option<String>,
    pub title: Option<String>,
    /// Whether it was read in a process that can write nothing and start nothing.
    pub confined: bool,
}

impl Intake {
    pub fn headline(&self) -> &'static str {
        match self.grade {
            Grade::WellFormed => {
                "The file is well formed: its list of weights adds up, and nothing is hidden around it. That says nothing about what the model does."
            }
            Grade::Look => "The file can be read, but something in it is unusual.",
            Grade::DoNotOpen => {
                "Do not open this file. It is not built the way any program that packs models builds one."
            }
        }
    }
}
