//! Reads the list of weights in a GGUF file, and any part of them, on this computer or in a library.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};

use crate::ollama::agent;

/// How much of the start is read at once.
const PIECE: u64 = 4 << 20;
/// No list of weights is longer than this.
const LONGEST_START: usize = 256 << 20;
const TRIES: usize = 4;

pub enum Place {
    Here(PathBuf),
    There {
        url: String,
        agent: ureq::Agent,
        size: u64,
    },
}

impl Place {
    pub fn here(file: &Path) -> Self {
        Self::Here(file.into())
    }

    pub fn there(url: &str) -> Result<Self> {
        use ureq::ResponseExt;
        let agent = agent();
        // Libraries send readers on to where the file is. Asking them once is enough.
        let reply = agent.get(url).header("Range", "bytes=0-0").call()?;
        let status = reply.status().as_u16();
        ensure!(status == 206, "the library answered {status}");
        let url = reply.get_uri().to_string();
        // Such as "bytes 0-0/4920753328".
        let range = reply.headers().get("Content-Range");
        let size = range.and_then(|r| r.to_str().ok()?.rsplit_once('/')?.1.parse().ok());
        let size = size.context("the library did not say how large the file is")?;
        Ok(Self::There { url, agent, size })
    }

    pub fn size(&self) -> Result<u64> {
        Ok(match self {
            Self::Here(file) => file.metadata()?.len(),
            Self::There { size, .. } => *size,
        })
    }

    /// Up to `count` bytes, fewer only at the end of the file.
    pub fn read(&self, from: u64, count: u64) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        match self {
            Self::Here(file) => {
                let mut file = File::open(file)?;
                file.seek(SeekFrom::Start(from))?;
                file.take(count).read_to_end(&mut bytes)?;
            }
            Self::There { url, agent, .. } => {
                let range = format!("bytes={from}-{}", from + count.max(1) - 1);
                let attempt = || -> Result<Vec<u8>> {
                    let reply = agent.get(url).header("Range", &range).call()?;
                    let status = reply.status().as_u16();
                    // With 200, the server would send all of a very large file.
                    ensure!(status == 206, "the library answered {status}");
                    let mut bytes = Vec::new();
                    let body = reply.into_body().into_reader();
                    body.take(count).read_to_end(&mut bytes)?;
                    Ok(bytes)
                };
                let mut tries = 1;
                bytes = loop {
                    match attempt() {
                        Ok(bytes) => break bytes,
                        Err(error) if tries == TRIES => {
                            return Err(error).context("could not read from the library");
                        }
                        Err(_) => std::thread::sleep(Duration::from_secs(tries as u64)),
                    }
                    tries += 1;
                };
            }
        }
        Ok(bytes)
    }
}

/// One block of weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    /// The sizes, fastest first.
    pub size: Vec<u64>,
    /// How its numbers are stored.
    pub kind: i32,
    offset: u64,
}

impl Block {
    pub fn across(&self) -> u64 {
        self.size.first().copied().unwrap_or(0)
    }

    pub fn rows(&self) -> u64 {
        self.size.iter().skip(1).product()
    }
}

pub struct Weights {
    place: Place,
    pub blocks: BTreeMap<String, Block>,
    /// Each setting as its raw bytes. They are only compared.
    pub settings: HashMap<String, Vec<u8>>,
    start: u64,
}

/// Reads the start of the file as far as it is needed.
struct Start<'a> {
    place: &'a Place,
    bytes: Vec<u8>,
    at: usize,
}

impl Start<'_> {
    fn take(&mut self, count: usize) -> Result<&[u8]> {
        let end = self.at.checked_add(count).context("a damaged file")?;
        ensure!(end <= LONGEST_START, "a damaged file");
        while self.bytes.len() < end {
            let more = self.place.read(self.bytes.len() as u64, PIECE)?;
            ensure!(!more.is_empty(), "the file ends early");
            self.bytes.extend(more);
        }
        let from = std::mem::replace(&mut self.at, end);
        Ok(&self.bytes[from..end])
    }

    fn word(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn long(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn text(&mut self) -> Result<String> {
        let length = usize::try_from(self.long()?)?;
        Ok(String::from_utf8_lossy(self.take(length)?).into_owned())
    }

    fn skip(&mut self, kind: u32) -> Result<()> {
        let size = |kind| {
            Ok(match kind {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4..=6 => 4,
                10..=12 => 8,
                _ => bail!("a damaged file"),
            })
        };
        match kind {
            8 => {
                self.text()?;
            }
            9 => {
                let (kind, count) = (self.word()?, usize::try_from(self.long()?)?);
                if kind == 8 {
                    for _ in 0..count {
                        let length = usize::try_from(self.long()?)?;
                        self.take(length)?;
                    }
                } else {
                    let length = count.checked_mul(size(kind)?);
                    self.take(length.context("a damaged file")?)?;
                }
            }
            _ => {
                self.take(size(kind)?)?;
            }
        }
        Ok(())
    }
}

impl Weights {
    pub fn open(place: Place) -> Result<Self> {
        let mut start = Start {
            place: &place,
            bytes: Vec::new(),
            at: 0,
        };
        ensure!(start.take(4)? == b"GGUF", "this is not a file of weights");
        start.word()?;
        let (block_count, setting_count) = (start.long()?, start.long()?);
        let mut settings = HashMap::new();
        let mut alignment = 32;
        for _ in 0..setting_count {
            let name = start.text()?;
            let kind = start.word()?;
            let from = start.at;
            start.skip(kind)?;
            let value = start.bytes[from..start.at].to_vec();
            if name == "general.alignment" && kind == 4 {
                alignment = u64::from(u32::from_le_bytes(value[..4].try_into()?)).max(1);
            }
            settings.insert(name, value);
        }
        let mut blocks = BTreeMap::new();
        for _ in 0..block_count {
            let name = start.text()?;
            let directions = start.word()?;
            ensure!(directions <= 4, "a damaged file");
            let size = (0..directions).map(|_| start.long());
            let size = size.collect::<Result<Vec<_>>>()?;
            let kind = i32::try_from(start.word()?)?;
            let offset = start.long()?;
            blocks.insert(name, Block { size, kind, offset });
        }
        let start = (start.at as u64).next_multiple_of(alignment);
        Ok(Self {
            place,
            blocks,
            settings,
            start,
        })
    }

    /// A setting that is text.
    pub fn text(&self, name: &str) -> Option<String> {
        // Its length comes first.
        let text = self.settings.get(name)?.get(8..)?;
        Some(String::from_utf8_lossy(text).into_owned())
    }

    /// Some rows of a block, as they are stored. `row` is the size of one in bytes.
    pub fn rows(&self, block: &Block, first: u64, count: u64, row: u64) -> Result<Vec<u8>> {
        let from = self.start + block.offset + first * row;
        let bytes = self.place.read(from, count * row)?;
        ensure!(bytes.len() as u64 == count * row, "the file ends early");
        Ok(bytes)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A file with these blocks of plain numbers.
    pub fn file(name: &str, blocks: &[(&str, [u64; 2], Vec<f32>)]) -> PathBuf {
        let mut bytes = b"GGUF\x03\0\0\0".to_vec();
        let text = |bytes: &mut Vec<u8>, text: &str| {
            bytes.extend((text.len() as u64).to_le_bytes());
            bytes.extend(text.as_bytes());
        };
        bytes.extend((blocks.len() as u64).to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        text(&mut bytes, "words");
        bytes.extend([9, 0, 0, 0, 8, 0, 0, 0]);
        bytes.extend(2u64.to_le_bytes());
        text(&mut bytes, "a");
        text(&mut bytes, "é");
        text(&mut bytes, "general.alignment");
        bytes.extend([4, 0, 0, 0, 64, 0, 0, 0]);
        let mut offset = 0u64;
        for (name, size, numbers) in blocks {
            text(&mut bytes, name);
            bytes.extend(2u32.to_le_bytes());
            size.iter().for_each(|n| bytes.extend(n.to_le_bytes()));
            bytes.extend(0u32.to_le_bytes());
            bytes.extend(offset.to_le_bytes());
            offset = (offset + numbers.len() as u64 * 4).next_multiple_of(64);
        }
        for (_, _, numbers) in blocks {
            bytes.resize(bytes.len().next_multiple_of(64), 0);
            bytes.extend(numbers.iter().flat_map(|n| n.to_le_bytes()));
        }
        let folder = std::env::temp_dir().join(format!("synapse-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join(name);
        std::fs::write(&file, bytes).unwrap();
        file
    }

    #[test]
    fn blocks_are_found_and_read() {
        let numbers: Vec<f32> = (0..12).map(|n| n as f32).collect();
        let blocks = [("a", [3, 1], vec![7.0; 3]), ("b", [4, 3], numbers)];
        let path = file("read.gguf", &blocks);
        let weights = Weights::open(Place::here(&path)).unwrap();
        assert_eq!(weights.settings.len(), 2);
        let block = &weights.blocks["b"];
        assert_eq!((block.across(), block.rows(), block.kind), (4, 3, 0));
        let row = weights.rows(block, 1, 2, 16).unwrap();
        assert_eq!(row[..4], 4f32.to_le_bytes());
        assert!(weights.rows(block, 3, 1, 16).is_err());
        // Cut short, or not a file of weights at all.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..40]).unwrap();
        assert!(Weights::open(Place::here(&path)).is_err());
        std::fs::write(&path, b"hello, this is text").unwrap();
        assert!(Weights::open(Place::here(&path)).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
