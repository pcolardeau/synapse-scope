//! Where downloads and area maps are kept.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use synapse_core::Area;

use crate::chat::Style;
use crate::llama::RELEASE;
use crate::ollama::agent;
use crate::replay::Body;

const ENGINE_SHA256: &str = "3e924e1cdf2bbcd260e8e3083f9f16cffe32e405c8a1c4cbbb6e6231cf2df139";

/// Hears how far a step is, from 0 to 1. An error stops the step.
pub type Progress<'a> = &'a mut dyn FnMut(f32) -> Result<()>;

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

    pub fn engine(&self) -> PathBuf {
        self.root.join(format!("llama.cpp-{RELEASE}"))
    }

    pub fn weights(&self, file: &str) -> PathBuf {
        self.root.join("weights").join(format!("{file}.gguf"))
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
        let (name, _) = library_name(model)?;
        let url = format!("https://registry.ollama.ai/v2/{name}/blobs/sha256:{file}");
        fetch(&url, &to, file, progress)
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

/// How a model is found in Ollama's library: its name and its version.
fn library_name(model: &str) -> Result<(String, String)> {
    let (name, version) = model.rsplit_once(':').unwrap_or((model, "latest"));
    let parts: Vec<&str> = name.split('/').collect();
    match parts.as_slice() {
        [name] => Ok((format!("library/{name}"), version.into())),
        [owner, name] if !owner.contains('.') => Ok((format!("{owner}/{name}"), version.into())),
        _ => bail!("{model} is not from Ollama's own library, so its weights cannot be fetched"),
    }
}

/// The checksum of the weights that Ollama's library has for this model today.
pub fn latest_weights(model: &str) -> Result<String> {
    let (name, version) = library_name(model)?;
    let url = format!("https://registry.ollama.ai/v2/{name}/manifests/{version}");
    let reply = agent()
        .get(&url)
        .header(
            "Accept",
            "application/vnd.docker.distribution.manifest.v2+json",
        )
        .call()
        .context("could not reach Ollama's library")?;
    ensure!(
        reply.status().is_success(),
        "{model} is not in Ollama's library"
    );
    let reply: Value = serde_json::from_reader(reply.into_body().into_reader())?;
    let layers = reply["layers"].as_array();
    let model_layer = layers.and_then(|l| {
        l.iter()
            .find(|l| l["mediaType"] == "application/vnd.ollama.image.model")
    });
    let digest = model_layer.and_then(|l| l["digest"].as_str()?.strip_prefix("sha256:"));
    Ok(digest.context("Ollama's library lists no weights")?.into())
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
    if hash(&unfinished)? != checksum {
        fs::remove_file(&unfinished)?;
        bail!("the download was damaged. Try again");
    }
    fs::rename(unfinished, to)?;
    Ok(())
}

fn hash(file: &Path) -> Result<String> {
    let mut file = File::open(file)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        match file.read(&mut buffer)? {
            0 => break,
            read => hasher.update(&buffer[..read]),
        }
    }
    let bytes = hasher.finalize();
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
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
    }

    #[test]
    fn names_are_looked_up_in_the_right_place() {
        let name = |model| library_name(model).ok();
        let found = |a: &str, b: &str| Some((a.to_string(), b.to_string()));
        assert_eq!(name("llama3.1:8b"), found("library/llama3.1", "8b"));
        assert_eq!(name("mistral"), found("library/mistral", "latest"));
        assert_eq!(name("someone/model:x"), found("someone/model", "x"));
        assert_eq!(name("hf.co/someone/model:x"), None);
    }
}
