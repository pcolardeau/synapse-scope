//! Checks every installed model, also where there is no network, and tells what changed since.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use synapse_protocol::local::{Checked, Origin, Outcome};

use crate::llama::Llama;
use crate::ollama::Ollama;
use crate::record;
use crate::shelf::{Listed, Shelf, listed};
use crate::sign::{Key, Mark, hex};

/// What libraries list for some models, taken along to where they cannot be reached.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct Pack {
    /// When it was made, and by which version.
    pub at: String,
    pub tool: String,
    pub models: BTreeMap<String, Listed>,
}

fn mark_beside(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_os_string();
    name.push(".signature");
    name.into()
}

/// What is signed: the checksum of the file.
fn text(bytes: &[u8]) -> String {
    format!("synapse-scope pack {}\n", hex(&Sha256::digest(bytes)))
}

impl Pack {
    /// Asks the libraries what they list under these names, and keeps the answers.
    pub fn make(file: &Path, models: &[String], key: &Key) -> Result<Self> {
        let mut found = BTreeMap::new();
        for model in models {
            let one = listed(model).with_context(|| format!("nothing was kept for {model}"))?;
            found.insert(model.clone(), one);
        }
        let pack = Self {
            at: record::now()?,
            tool: env!("CARGO_PKG_VERSION").into(),
            models: found,
        };
        let bytes = serde_json::to_vec_pretty(&pack)?;
        fs::write(file, &bytes)?;
        let mark = key.mark(&text(&bytes));
        fs::write(mark_beside(file), serde_json::to_vec(&mark)?)?;
        Ok(pack)
    }

    /// Reads one, if its signature holds. Gives back who signed it.
    pub fn open(file: &Path, by: Option<&str>) -> Result<(Self, String)> {
        let bytes = fs::read(file).with_context(|| format!("no pack at {}", file.display()))?;
        let mark = fs::read(mark_beside(file)).context("this pack has no signature beside it")?;
        let mark: Mark = serde_json::from_slice(&mark).context("its signature is damaged")?;
        ensure!(
            mark.holds(&text(&bytes)),
            "this pack was changed after it was signed"
        );
        if let Some(by) = by {
            ensure!(mark.key == by, "this pack was signed by another key");
        }
        Ok((serde_json::from_slice(&bytes)?, mark.key))
    }
}

/// A scan, as it is kept for the next one to be compared with.
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scan {
    pub at: String,
    pub tool: String,
    /// When the pack was made that it was compared with. `None` if the libraries were asked.
    pub offline: Option<String>,
    pub models: Vec<Checked>,
    /// Models of the scan before that are not there any more.
    pub gone: Vec<String>,
}

impl Scan {
    pub fn load(file: &Path) -> Result<Option<Self>> {
        if !file.exists() {
            return Ok(None);
        }
        let scan = serde_json::from_slice(&fs::read(file)?);
        Ok(Some(scan.with_context(|| {
            format!("{} is not an earlier scan", file.display())
        })?))
    }

    pub fn save(&self, file: &Path) -> Result<()> {
        let unfinished = file.with_extension("partial");
        fs::write(&unfinished, serde_json::to_vec_pretty(self)?)?;
        Ok(fs::rename(unfinished, file)?)
    }

    /// Takes over the models of the scan before that this one left out, to be kept with it.
    pub fn with_rest(mut self, before: Option<Self>) -> Self {
        for one in before.into_iter().flat_map(|b| b.models) {
            let known = self.models.iter().any(|m| m.model == one.model);
            if !known && !self.gone.contains(&one.model) {
                self.models.push(one);
            }
        }
        self
    }

    pub fn outcome(&self) -> Outcome {
        let worst = self.models.iter().map(Checked::outcome).max();
        let worst = worst.unwrap_or(Outcome::AllMatch);
        // A model that went away is no danger, but somebody may want to know.
        match self.gone.is_empty() {
            true => worst,
            false => worst.max(Outcome::Unsettled),
        }
    }
}

/// Checks the models that Ollama has, or only those named. `hear` gets each as it is done, with what
/// was found about its weights.
pub fn scan(
    shelf: &Shelf,
    ollama: &Ollama,
    llama: Option<&Llama>,
    only: &[String],
    pack: Option<&Pack>,
    before: Option<&Scan>,
    hear: &mut dyn FnMut(&Checked, Option<&Origin>) -> Result<()>,
) -> Result<Scan> {
    let there: Vec<String> = ollama.models()?.into_iter().map(|t| t.name).collect();
    for name in only {
        ensure!(there.contains(name), "Ollama has no model called {name}");
    }
    let wanted = |name: &String| only.is_empty() || only.contains(name);
    let mut done = Scan {
        at: record::now()?,
        tool: env!("CARGO_PKG_VERSION").into(),
        offline: pack.map(|p| p.at.clone()),
        ..Scan::default()
    };
    for model in there.iter().filter(|name| wanted(name)) {
        let look = || -> Result<(Checked, Origin)> {
            let card = ollama.card(model)?;
            let packed = card.packed_sum()?;
            let origin = match (pack, llama) {
                (Some(pack), _) => shelf.origin_of_listed(model, &card, pack.models.get(model))?,
                (None, Some(llama)) => {
                    shelf.origin(llama, (model, Some(&card)), None, None, &mut |_| Ok(()))?
                }
                (None, None) => anyhow::bail!("the engine is needed to compare weights"),
            };
            let mut checked = Checked::of(model, &origin);
            checked.packed = Some(packed);
            Ok((checked, origin))
        };
        let (mut checked, origin) = match look() {
            Ok((checked, origin)) => (checked, Some(origin)),
            Err(error) => (Checked::failed(model, format!("{error:#}")), None),
        };
        if let Some(before) = before {
            checked.compare(before.models.iter().find(|one| one.model == *model));
        }
        hear(&checked, origin.as_ref())?;
        done.models.push(checked);
    }
    if let Some(before) = before.filter(|_| only.is_empty()) {
        let gone = before.models.iter().map(|one| &one.model);
        done.gone = gone.filter(|name| !there.contains(name)).cloned().collect();
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pack_is_only_opened_as_it_was_signed() {
        let folder = std::env::temp_dir().join(format!("synapse-pack-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let (key, file) = (Key::kept(&folder).unwrap(), folder.join("pack.json"));
        let made = Pack::make(&file, &[], &key).unwrap();
        let (read, by) = Pack::open(&file, None).unwrap();
        assert_eq!((read, by.as_str()), (made, key.public().as_str()));
        assert!(Pack::open(&file, Some(&key.public())).is_ok());
        assert!(Pack::open(&file, Some("ab")).is_err());
        let mut bytes = fs::read(&file).unwrap();
        bytes.push(b' ');
        fs::write(&file, bytes).unwrap();
        assert!(Pack::open(&file, None).is_err());
        fs::remove_file(mark_beside(&file)).unwrap();
        assert!(Pack::open(&file, None).is_err());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_scan_of_one_model_does_not_forget_the_others() {
        let of = |names: &[&str]| Scan {
            models: (names.iter().map(|n| Checked::failed(n, String::new()))).collect(),
            ..Scan::default()
        };
        let mut part = of(&["b"]);
        part.gone.push("c".into());
        let kept = part.with_rest(Some(of(&["a", "b", "c"])));
        let names: Vec<_> = kept.models.iter().map(|m| m.model.as_str()).collect();
        assert_eq!(names, ["b", "a"]);
    }

    #[test]
    fn a_model_that_went_away_is_told_but_is_no_alarm() {
        let mut scan = Scan::default();
        assert_eq!(scan.outcome(), Outcome::AllMatch);
        scan.gone.push("a:1b".into());
        assert_eq!(scan.outcome(), Outcome::Unsettled);
    }
}
