//! Where downloads and area maps are kept.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use synapse_core::Area;
use synapse_protocol::intake::{Grade, Intake};
use synapse_protocol::local::{Finding, Held, Origin, Source};

use crate::around::{self, Layout, Packed, listed_settings, messages};
use crate::chat::Style;
use crate::gguf::{Place, Weights};
use crate::guard::Guard;
use crate::intake;
use crate::llama::{Llama, RELEASE};
use crate::ollama::{ADAPTER, Card, PICTURES, agent};
use crate::origin;
use crate::replay::Body;
use crate::sign::hex;

const ENGINE_SHA256: &str = "3e924e1cdf2bbcd260e8e3083f9f16cffe32e405c8a1c4cbbb6e6231cf2df139";

/// No text that a library lists for a model is longer than this.
const LONGEST_TEXT: u64 = 16 << 20;

/// Hears how far a step is, from 0 to 1. An error stops the step.
pub type Progress<'a> = &'a mut dyn FnMut(f32) -> Result<()>;

/// The set of questions in `assets/topics.json`. Raise it when they change, so that no area keeps a
/// name that it was not learned under.
pub const TOPIC_SET: u32 = 1;

pub struct Shelf {
    root: PathBuf,
}

/// Everything learned about a model.
#[derive(Debug, Clone, PartialEq)]
pub struct Lesson {
    pub about: About,
    pub area: Vec<Area>,
    pub choosy: Vec<u8>,
    /// Each unit's usual strength.
    pub usual: Vec<f32>,
    pub head_usual: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct About {
    /// Which set of questions the areas were learned from. Sets before 1.13.0 are not numbered.
    #[serde(default)]
    pub topics: u32,
    /// The checksum of the weights that it was learned from.
    pub file: String,
    pub style: Style,
    pub body: Body,
    pub base: [f32; 7],
    pub score: (u32, u32),
}

impl Shelf {
    pub fn new(root: &Path) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn engine(&self) -> PathBuf {
        self.root.join(format!("llama.cpp-{RELEASE}"))
    }

    /// Where the key that signs records is kept.
    pub fn keys(&self) -> PathBuf {
        self.root.join("keys")
    }

    pub fn weights(&self, file: &str) -> PathBuf {
        self.root.join("weights").join(format!("{file}.gguf"))
    }

    fn guard_file(&self, digest: &str) -> PathBuf {
        self.root.join("areas").join(format!("{digest}.guard"))
    }

    pub fn load_guard(&self, digest: &str, units: usize) -> Result<Guard> {
        Guard::from_bytes(&fs::read(self.guard_file(digest))?, units)
    }

    pub fn save_guard(&self, digest: &str, guard: &Guard) -> Result<()> {
        let file = self.guard_file(digest);
        fs::create_dir_all(self.root.join("areas"))?;
        let unfinished = file.with_extension("partial");
        fs::write(&unfinished, guard.to_bytes()?)?;
        fs::rename(unfinished, file)?;
        Ok(())
    }

    fn lesson_file(&self, digest: &str) -> PathBuf {
        self.root.join("areas").join(format!("{digest}.areas"))
    }

    /// Gets llama.cpp, unless it is here.
    pub fn fetch_engine(&self, progress: Progress) -> Result<()> {
        let folder = self.engine();
        if folder.exists() {
            return Ok(());
        }
        ensure!(
            cfg!(all(windows, target_arch = "x86_64")),
            "llama.cpp is only fetched by itself on 64-bit Windows. Put the libraries of release {RELEASE} in {}",
            folder.display()
        );
        let url = format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/llama-{RELEASE}-bin-win-cpu-x64.zip"
        );
        let file = self.root.join("llama.cpp.zip");
        fetch(&url, &file, ENGINE_SHA256, progress)?;
        let unfinished = folder.with_extension("partial");
        fs::create_dir_all(&unfinished)?;
        zip::ZipArchive::new(File::open(&file)?)?.extract(&unfinished)?;
        fs::rename(&unfinished, &folder)?;
        fs::remove_file(&file)?;
        Ok(())
    }

    /// Gets the file of weights with this checksum from Ollama's library, unless it is here.
    pub fn fetch_weights(&self, model: &str, file: &str, progress: Progress) -> Result<()> {
        let to = self.weights(file);
        if to.exists() {
            return Ok(());
        }
        fetch(&Published::find(model)?.weights(file), &to, file, progress)
    }

    /// The weights of a model, from this computer when it has them, else from the library.
    pub fn weights_of(&self, model: &str, file: &str) -> Result<Weights> {
        self.open_weights(model, file)
    }

    fn open_weights(&self, model: &str, file: &str) -> Result<Weights> {
        let here = self.weights(file);
        if here.exists() {
            return Weights::open(Place::here(&here));
        }
        published(model, file)
    }

    /// Compares a model with a published one: `against`, or else what is listed under its own name.
    /// Either can also be a file of weights on this computer. `card` is what Ollama says about the
    /// model, if it is to be read from this computer.
    ///
    /// Files here are read to the end and their checksum worked out. A name is never taken as proof
    /// of what is in a file.
    pub fn origin(
        &self,
        llama: &Llama,
        (model, card): (&str, Option<&Card>),
        against: Option<&str>,
        seed: Option<u64>,
        progress: Progress,
    ) -> Result<Origin> {
        let name = against.unwrap_or(model);
        let file = is_file(model).then(|| PathBuf::from(model));
        ensure!(
            file.is_none() || against.is_some(),
            "say what to compare this file with"
        );
        let mut progress = |part: f32| progress(part.min(1.0));
        let (known_file, listing) = match is_file(name) {
            true => (Some(PathBuf::from(name)), None),
            false => (None, Some(Listing::find(name)?)),
        };
        let mut reference = match (&known_file, &listing) {
            (Some(file), _) => held(Source::File, file, &mut |p| progress(p * 0.2))?,
            (None, listing) => Held {
                source: Source::Library,
                listed: listing.as_ref().map(|l| l.weights.clone()),
                read: None,
            },
        };

        let ours = |file: &Path| File::open(file).is_ok();
        let own = &mut |p: f32| progress(0.2 + p * 0.2);
        let (suspect, place) = match (&file, card) {
            (Some(file), _) => (held(Source::File, file, own)?, Some(file.clone())),
            (None, Some(card)) if ours(&card.path) => {
                let mut suspect = held(Source::Ollama, &card.path, own)?;
                suspect.listed = Some(card.file.clone());
                (suspect, Some(card.path.clone()))
            }
            (None, card) => {
                let listed = card.map_or_else(|| latest_weights(model), |c| Ok(c.file.clone()))?;
                let suspect = Held {
                    source: Source::Library,
                    listed: Some(listed),
                    read: None,
                };
                (suspect, None)
            }
        };
        let around = match (card, &listing) {
            (Some(card), Some(listing)) if file.is_none() => {
                Some(around::compare(&own_packed(card)?, &listing.packed()?))
            }
            _ => None,
        };

        let same = suspect.checksum() == reference.checksum();
        // Before any of it is used. A file that is stopped here is not read any further.
        let intake = match &place {
            Some(file) => Some(intake::file(file)?),
            None => None,
        };
        if let Some(intake) = intake.as_ref().filter(|i| i.grade == Grade::DoNotOpen) {
            return Ok(Origin {
                against: name.into(),
                finding: Finding::Unrelated,
                file: Some(suspect),
                reference: Some(reference),
                around,
                intake: Some(intake.clone()),
                ..Origin::default()
            });
        }
        let mut origin = if same {
            Origin {
                against: name.into(),
                finding: match suspect.read {
                    Some(_) => Finding::Exact,
                    None => Finding::Listed,
                },
                ..Origin::default()
            }
        } else {
            let known = match &known_file {
                Some(file) => Weights::open(Place::here(file))?,
                None => {
                    let listed = reference.listed.clone().context("nothing is listed")?;
                    let copy = self.weights(&listed);
                    // A copy here saves reading it over the network, but only if it is still good.
                    let good =
                        copy.exists() && hash(&copy, &mut |p| progress(0.4 + p * 0.1))? == listed;
                    match good {
                        true => {
                            reference.read = Some(listed);
                            Weights::open(Place::here(&copy))?
                        }
                        false => published(name, &listed)?,
                    }
                }
            };
            let model = match &place {
                Some(file) => Weights::open(Place::here(file))?,
                None => {
                    let listed = suspect.listed.as_deref().context("nothing is listed")?;
                    published(model, listed)?
                }
            };
            let rest = &mut |part: f32| progress(0.5 + part * 0.5);
            origin::compare(llama, &model, &known, name, seed, rest)?
        };
        origin.file = Some(suspect);
        origin.reference = Some(reference);
        origin.around = around;
        origin.intake = intake;
        Ok(origin)
    }

    /// Compares a model with what was listed for it, without any network. Its weights are only known
    /// by their checksum then.
    pub fn origin_of_listed(
        &self,
        model: &str,
        card: &Card,
        listed: Option<&Listed>,
    ) -> Result<Origin> {
        let listed = listed.context("the pack does not have this model")?;
        let mut suspect = match File::open(&card.path) {
            Ok(_) => held(Source::Ollama, &card.path, &mut |_| Ok(()))?,
            Err(_) => Held {
                source: Source::Ollama,
                listed: None,
                read: None,
            },
        };
        suspect.listed = Some(card.file.clone());
        let same = suspect.checksum() == Some(listed.weights.as_str());
        Ok(Origin {
            against: model.into(),
            finding: match (same, &suspect.read) {
                (true, Some(_)) => Finding::Exact,
                (true, None) => Finding::Listed,
                (false, _) => Finding::AnotherFile,
            },
            around: Some(around::compare(&own_packed(card)?, &listed.packed)),
            intake: match suspect.read {
                Some(_) => Some(intake::file(&card.path)?),
                None => None,
            },
            file: Some(suspect),
            reference: Some(Held {
                source: Source::Library,
                listed: Some(listed.weights.clone()),
                read: None,
            }),
            ..Origin::default()
        })
    }

    pub fn load(&self, digest: &str) -> Result<Lesson> {
        Lesson::from_bytes(&fs::read(self.lesson_file(digest))?)
    }

    pub fn save(&self, digest: &str, lesson: &Lesson) -> Result<()> {
        let file = self.lesson_file(digest);
        fs::create_dir_all(self.root.join("areas"))?;
        let unfinished = file.with_extension("partial");
        fs::write(&unfinished, lesson.to_bytes()?)?;
        fs::rename(unfinished, file)?;
        Ok(())
    }
}

/// Where a model is published.
#[derive(Debug, PartialEq)]
struct Published {
    /// Everything before the checksum or the version.
    address: String,
    version: String,
}

impl Published {
    fn find(model: &str) -> Result<Self> {
        let (name, version) = model.rsplit_once(':').unwrap_or((model, "latest"));
        let parts: Vec<&str> = name.split('/').collect();
        let address = match parts.as_slice() {
            ["hf.co" | "huggingface.co", owner, name] => {
                format!("https://hf.co/v2/{owner}/{name}")
            }
            [name] => format!("https://registry.ollama.ai/v2/library/{name}"),
            [owner, name] if !owner.contains('.') => {
                format!("https://registry.ollama.ai/v2/{owner}/{name}")
            }
            _ => bail!("{model} is neither from Ollama's library nor from Hugging Face"),
        };
        Ok(Self {
            address,
            version: version.into(),
        })
    }

    fn weights(&self, file: &str) -> String {
        format!("{}/blobs/sha256:{file}", self.address)
    }
}

/// Whether a name is that of a file of weights on this computer.
pub fn is_file(name: &str) -> bool {
    let ending = Path::new(name).extension();
    ending.is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && Path::new(name).is_file()
}

/// Looks at a file of weights without opening it for real: one here, one that Ollama has, or one in a
/// library that was not downloaded yet.
pub fn inspect(model: &str, card: Option<&Card>) -> Result<Intake> {
    if Path::new(model).is_file() {
        return intake::file(Path::new(model));
    }
    if let Some(card) = card
        && File::open(&card.path).is_ok()
    {
        return intake::file(&card.path);
    }
    let file = card.map_or_else(|| latest_weights(model), |card| Ok(card.file.clone()))?;
    intake::library(&Place::there(&Published::find(model)?.weights(&file))?)
}

/// Weights in a library, read over the network a part at a time.
fn published(model: &str, file: &str) -> Result<Weights> {
    let url = Published::find(model)?.weights(file);
    let place = Place::there(&url).with_context(|| {
        format!(
            "the weights of {model} could not be read from the library, so they cannot be compared"
        )
    })?;
    Weights::open(place)
}

/// Reads a file to its end for its checksum.
fn held(source: Source, file: &Path, progress: Progress) -> Result<Held> {
    Ok(Held {
        source,
        listed: None,
        read: Some(hash(file, progress)?),
    })
}

/// What Ollama adds to a model, with its further files read to the end for their checksums.
fn own_packed(card: &Card) -> Result<Packed> {
    let mut packed = card.packed.clone();
    for (what, file) in &card.parts {
        let sum = match File::open(file) {
            Ok(_) => hash(file, &mut |_| Ok(()))?,
            Err(_) => format!("{} could not be opened", file.display()),
        };
        packed.parts.entry((*what).into()).or_default().insert(sum);
    }
    Ok(packed)
}

/// What a library lists for one model, without its weights.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct Listed {
    pub weights: String,
    pub packed: Packed,
}

pub fn listed(model: &str) -> Result<Listed> {
    let listing = Listing::find(model)?;
    Ok(Listed {
        packed: listing.packed()?,
        weights: listing.weights,
    })
}

impl Card {
    /// A checksum over everything that Ollama adds to the weights.
    pub fn packed_sum(&self) -> Result<String> {
        let packed = serde_json::to_vec(&own_packed(self)?)?;
        Ok(hex(&Sha256::digest(packed)))
    }
}

/// Everything a library lists under one name.
struct Listing {
    published: Published,
    /// The checksum of the weights.
    weights: String,
    /// What each of the files is, and its checksum.
    files: Vec<(String, String)>,
    /// The checksum of the file that says how to run it.
    about: Option<String>,
}

impl Listing {
    /// A small file of text, checked against its checksum.
    fn text(&self, sum: &str) -> Result<String> {
        let url = self.published.weights(sum);
        let reply = agent().get(&url).call();
        let reply = reply.context("could not reach the library")?;
        let status = reply.status().as_u16();
        ensure!(status == 200, "the library answered {status}");
        let mut bytes = Vec::new();
        let body = reply.into_body().into_reader();
        body.take(LONGEST_TEXT).read_to_end(&mut bytes)?;
        let found = hex(&Sha256::digest(&bytes));
        ensure!(
            found == sum,
            "the library sent something else than it lists"
        );
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn packed(&self) -> Result<Packed> {
        let mut packed = Packed::default();
        if let Some(about) = &self.about {
            let about: Value = serde_json::from_str(&self.text(about)?)?;
            let name = |what: &str| about[what].as_str().unwrap_or_default().to_string();
            (packed.renderer, packed.parser) = (name("renderer"), name("parser"));
        }
        for (kind, sum) in &self.files {
            match kind.as_str() {
                "template" => packed.layout = Layout::Template(self.text(sum)?),
                "system" => packed.system = self.text(sum)?,
                "params" => {
                    packed.settings = listed_settings(&serde_json::from_str(&self.text(sum)?)?);
                }
                "messages" => {
                    packed.messages = messages(&serde_json::from_str(&self.text(sum)?)?);
                }
                "projector" | "adapter" => {
                    let what = if kind == "adapter" { ADAPTER } else { PICTURES };
                    packed
                        .parts
                        .entry(what.into())
                        .or_default()
                        .insert(sum.clone());
                }
                _ => {}
            }
        }
        Ok(packed)
    }
}

/// The checksum of the weights that are published under this name today.
pub fn latest_weights(model: &str) -> Result<String> {
    Ok(Listing::find(model)?.weights)
}

impl Listing {
    /// What is published under this name today.
    fn find(model: &str) -> Result<Self> {
        let published = Published::find(model)?;
        let url = format!("{}/manifests/{}", published.address, published.version);
        let reply = agent()
            .get(&url)
            .header(
                "Accept",
                "application/vnd.docker.distribution.manifest.v2+json",
            )
            .call()
            .context("could not reach the library")?;
        match reply.status().as_u16() {
            200 => {}
            401 | 403 | 404 => bail!("{model} is not published under that name"),
            429 => bail!("the library is busy. Try again in a few minutes"),
            status => bail!("the library answered {status}"),
        }
        let reply: Value = serde_json::from_reader(reply.into_body().into_reader())?;
        let sum = |one: &Value| Some(one["digest"].as_str()?.strip_prefix("sha256:")?.to_string());
        let layers = reply["layers"].as_array().into_iter().flatten();
        let files: Vec<(String, String)> = layers
            .filter_map(|l| {
                let kind = l["mediaType"]
                    .as_str()?
                    .strip_prefix("application/vnd.ollama.image.")?;
                Some((kind.into(), sum(l)?))
            })
            .collect();
        let weights = files.iter().find(|(kind, _)| kind == "model");
        let weights = weights.context("the library lists no weights")?.1.clone();
        Ok(Self {
            published,
            weights,
            files,
            about: sum(&reply["config"]),
        })
    }
}

/// Downloads a file, carrying on where an earlier try stopped, and checks it.
fn fetch(url: &str, to: &Path, checksum: &str, progress: Progress) -> Result<()> {
    if let Some(folder) = to.parent() {
        fs::create_dir_all(folder)?;
    }
    let unfinished = to.with_extension("partial");
    let mut size = fs::metadata(&unfinished).map_or(0, |m| m.len());
    let reply = agent()
        .get(url)
        .header("Range", format!("bytes={size}-"))
        .call()
        .context("could not reach the download server")?;
    let status = reply.status().as_u16();
    // 416 means that there is nothing left to get.
    ensure!(
        [200, 206, 416].contains(&status),
        "the download server answered {status}"
    );
    if status != 416 {
        if status == 200 {
            size = 0;
        }
        let left = reply.headers().get("Content-Length");
        let left: Option<u64> = left.and_then(|l| l.to_str().ok()?.parse().ok());
        let total = size + left.unwrap_or(0);
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(status == 200)
            .append(false)
            .open(&unfinished)?;
        std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(size))?;
        let mut body = reply.into_body().into_reader();
        let mut buffer = vec![0; 1 << 20];
        loop {
            let read = body
                .read(&mut buffer)
                .context("the download was interrupted. Try again to carry on")?;
            if read == 0 {
                break;
            }
            file.write_all(&buffer[..read])?;
            size += read as u64;
            progress(size as f32 / total.max(1) as f32)?;
        }
    }
    if hash(&unfinished, &mut |_| Ok(()))? != checksum {
        fs::remove_file(&unfinished)?;
        bail!("the download was damaged. Try again");
    }
    fs::rename(unfinished, to)?;
    Ok(())
}

/// The checksum of a file, from reading all of it.
fn hash(file: &Path, progress: Progress) -> Result<String> {
    let mut file = File::open(file)?;
    let size = file.metadata()?.len().max(1);
    let mut done = 0u64;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        match file.read(&mut buffer)? {
            0 => break,
            read => {
                hasher.update(&buffer[..read]);
                done += read as u64;
                progress(done as f32 / size as f32)?;
            }
        }
    }
    Ok(hex(&hasher.finalize()))
}

impl Lesson {
    /// One line of JSON, then the lists.
    fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = serde_json::to_vec(&self.about)?;
        bytes.push(b'\n');
        bytes.extend(self.area.iter().map(|&a| a as u8));
        bytes.extend(&self.choosy);
        for list in [&self.usual, &self.head_usual] {
            bytes.extend(list.iter().flat_map(|v| v.to_le_bytes()));
        }
        Ok(bytes)
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        const DAMAGED: &str = "the area map is damaged. Set the model up again";
        let end = bytes.iter().position(|&b| b == b'\n').context(DAMAGED)?;
        let about: About = serde_json::from_slice(&bytes[..end]).context(DAMAGED)?;
        ensure!(
            about.topics == TOPIC_SET,
            "its areas were learned from other questions. Set the model up again"
        );
        let units = about.body.layers * about.body.units;
        let heads = about.body.layers * about.body.heads;
        let lists = &bytes[end + 1..];
        ensure!(lists.len() == units * 6 + heads * 4, DAMAGED);
        let (area, rest) = lists.split_at(units);
        let (choosy, rest) = rest.split_at(units);
        let area = area.iter().map(|&a| Area::ALL.get(usize::from(a)).copied());
        let (words, _) = rest.as_chunks::<4>();
        let mut usual: Vec<f32> = words.iter().map(|&w| f32::from_le_bytes(w)).collect();
        let head_usual = usual.split_off(units);
        Ok(Self {
            about,
            area: area.collect::<Option<_>>().context(DAMAGED)?,
            choosy: choosy.into(),
            usual,
            head_usual,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_protocol::local::Unit;

    #[test]
    fn a_lesson_survives_the_file() {
        let lesson = Lesson {
            about: About {
                topics: TOPIC_SET,
                file: "ab".into(),
                style: Style::Llama3,
                body: Body {
                    layers: 1,
                    unit: Unit::Neuron,
                    units: 2,
                    heads: 1,
                    attends: vec![true],
                },
                base: [0.5; 7],
                score: (20, 24),
            },
            area: vec![Area::Stories, Area::General],
            choosy: vec![10, 13],
            usual: vec![0.5, 2.0],
            head_usual: vec![3.0],
        };
        let bytes = lesson.to_bytes().unwrap();
        assert_eq!(Lesson::from_bytes(&bytes).unwrap(), lesson);
        assert!(Lesson::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(Lesson::from_bytes(b"").is_err());
        let mut older = lesson;
        older.about.topics = 0;
        assert!(Lesson::from_bytes(&older.to_bytes().unwrap()).is_err());
    }

    #[test]
    fn names_are_looked_up_in_the_right_place() {
        let find = |model| {
            let found = Published::find(model).ok()?;
            Some(format!("{} {}", found.address, found.version))
        };
        let ollama = |rest: &str| Some(format!("https://registry.ollama.ai/v2/{rest}"));
        assert_eq!(find("llama3.1:8b"), ollama("library/llama3.1 8b"));
        assert_eq!(find("mistral"), ollama("library/mistral latest"));
        assert_eq!(find("someone/model:x"), ollama("someone/model x"));
        let other = Some("https://hf.co/v2/someone/model x".into());
        assert_eq!(find("hf.co/someone/model:x"), other);
        assert_eq!(find("example.com/someone/model:x"), None);
    }
}
