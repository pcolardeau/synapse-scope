//! Reads the header of a GGUF version 3 file.
//!
//! The file is untrusted input: every length is checked against the bytes that are really there.

use std::collections::HashMap;
use std::ops::Range;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GgufError {
    #[error("this is not a GGUF file")]
    NotGguf,
    #[error("GGUF version {0} is not supported")]
    Version(u32),
    #[error("the file ends too early")]
    Truncated,
    #[error("the file is damaged: {0}")]
    Damaged(&'static str),
    #[error("metadata entry {0} is missing or has the wrong type")]
    Metadata(String),
}

/// A metadata value. Kinds this project does not use are read past and kept as `Other`.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U32(u32),
    F32(f32),
    String(String),
    Strings(Vec<String>),
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorKind {
    F32,
    /// Blocks of 32 values in 20 bytes: `f16` scale, `f16` minimum, 32 nibbles.
    Q4_1,
    /// Blocks of 32 values in 34 bytes: `f16` scale, 32 `i8`.
    Q8_0,
}

impl TensorKind {
    fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::F32),
            3 => Some(Self::Q4_1),
            8 => Some(Self::Q8_0),
            _ => None,
        }
    }

    /// Values in a block, and the bytes they take.
    const fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::Q4_1 => (32, 20),
            Self::Q8_0 => (32, 34),
        }
    }

    fn byte_len(self, shape: &[usize]) -> Option<usize> {
        let (values, bytes) = self.block();
        let row = *shape.first()?;
        if !row.is_multiple_of(values) {
            return None;
        }
        shape[1..]
            .iter()
            .try_fold((row / values).checked_mul(bytes)?, |size, &n| {
                size.checked_mul(n)
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub kind: TensorKind,
    /// Row length first, then the number of rows.
    pub shape: Vec<usize>,
    /// Where the data is in the file. Always inside the file, not always aligned.
    pub bytes: Range<usize>,
}

#[derive(Debug)]
pub struct Header {
    pub metadata: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
}

impl Header {
    pub fn parse(file: &[u8]) -> Result<Self, GgufError> {
        let mut r = Reader { file, at: 0 };
        if r.take(4).map_err(|_| GgufError::NotGguf)? != b"GGUF" {
            return Err(GgufError::NotGguf);
        }
        match r.u32()? {
            3 => {}
            version => return Err(GgufError::Version(version)),
        }
        let tensor_count = r.u64()?;
        let metadata_count = r.u64()?;

        let mut metadata = HashMap::new();
        for _ in 0..metadata_count {
            let key = r.string()?;
            let kind = r.u32()?;
            if metadata.insert(key, r.value(kind)?).is_some() {
                return Err(GgufError::Damaged("a metadata entry appears twice"));
            }
        }

        let mut described = Vec::new();
        for _ in 0..tensor_count {
            let name = r.string()?;
            let dimensions = r.u32()?;
            if !(1..=4).contains(&dimensions) {
                return Err(GgufError::Damaged(
                    "a tensor has a bad number of dimensions",
                ));
            }
            let shape = (0..dimensions)
                .map(|_| r.length())
                .collect::<Result<Vec<_>, _>>()?;
            let kind = TensorKind::from_code(r.u32()?)
                .ok_or(GgufError::Damaged("a tensor has an unsupported format"))?;
            described.push((name, kind, shape, r.length()?));
        }

        let alignment = match metadata.get("general.alignment") {
            None => 32,
            Some(Value::U32(n)) if n.is_power_of_two() => *n as usize,
            Some(_) => return Err(GgufError::Damaged("the alignment is not a power of two")),
        };
        let data =
            r.at.checked_next_multiple_of(alignment)
                .ok_or(GgufError::Truncated)?;

        let mut tensors = HashMap::new();
        for (name, kind, shape, offset) in described {
            let length = kind
                .byte_len(&shape)
                .ok_or(GgufError::Damaged("a tensor has a bad shape"))?;
            let start = data.checked_add(offset).ok_or(GgufError::Truncated)?;
            let end = start.checked_add(length).ok_or(GgufError::Truncated)?;
            if end > file.len() {
                return Err(GgufError::Truncated);
            }
            let tensor = Tensor {
                kind,
                shape,
                bytes: start..end,
            };
            if tensors.insert(name, tensor).is_some() {
                return Err(GgufError::Damaged("a tensor appears twice"));
            }
        }
        Ok(Self { metadata, tensors })
    }

    pub fn u32(&self, key: &str) -> Result<u32, GgufError> {
        match self.metadata.get(key) {
            Some(Value::U32(n)) => Ok(*n),
            _ => Err(GgufError::Metadata(key.into())),
        }
    }

    pub fn f32(&self, key: &str) -> Result<f32, GgufError> {
        match self.metadata.get(key) {
            Some(Value::F32(n)) => Ok(*n),
            _ => Err(GgufError::Metadata(key.into())),
        }
    }

    pub fn string(&self, key: &str) -> Result<&str, GgufError> {
        match self.metadata.get(key) {
            Some(Value::String(text)) => Ok(text),
            _ => Err(GgufError::Metadata(key.into())),
        }
    }

    pub fn strings(&self, key: &str) -> Result<&[String], GgufError> {
        match self.metadata.get(key) {
            Some(Value::Strings(list)) => Ok(list),
            _ => Err(GgufError::Metadata(key.into())),
        }
    }
}

struct Reader<'a> {
    file: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], GgufError> {
        let end = self.at.checked_add(count).ok_or(GgufError::Truncated)?;
        let bytes = self.file.get(self.at..end).ok_or(GgufError::Truncated)?;
        self.at = end;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        self.take(N)?.try_into().map_err(|_| GgufError::Truncated)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        self.array().map(u64::from_le_bytes)
    }

    /// A 64-bit count or offset. `usize` is 32 bits in WebAssembly.
    fn length(&mut self) -> Result<usize, GgufError> {
        usize::try_from(self.u64()?).map_err(|_| GgufError::Truncated)
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let length = self.length()?;
        let text = std::str::from_utf8(self.take(length)?)
            .map_err(|_| GgufError::Damaged("some text is not UTF-8"))?;
        Ok(text.into())
    }

    fn value(&mut self, kind: u32) -> Result<Value, GgufError> {
        const STRING: u32 = 8;
        const ARRAY: u32 = 9;
        Ok(match kind {
            4 => Value::U32(self.u32()?),
            6 => Value::F32(f32::from_le_bytes(self.array()?)),
            STRING => Value::String(self.string()?),
            ARRAY => {
                let item = self.u32()?;
                let count = self.length()?;
                if item == STRING {
                    // No reserve: the count is not to be trusted before the items are read.
                    let mut list = Vec::new();
                    for _ in 0..count {
                        list.push(self.string()?);
                    }
                    Value::Strings(list)
                } else {
                    let size = scalar_size(item)?;
                    self.take(count.checked_mul(size).ok_or(GgufError::Truncated)?)?;
                    Value::Other
                }
            }
            _ => {
                self.take(scalar_size(kind)?)?;
                Value::Other
            }
        })
    }
}

fn scalar_size(kind: u32) -> Result<usize, GgufError> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(GgufError::Damaged("a metadata entry has an unknown type")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    fn text(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    }

    fn entry(out: &mut Vec<u8>, key: &str, kind: u32, value: &[u8]) {
        text(out, key);
        out.extend(kind.to_le_bytes());
        out.extend(value);
    }

    /// Every kind of metadata, one Q4_1 tensor of 2 rows and one F32 tensor.
    fn small_file() -> Vec<u8> {
        let mut f = b"GGUF".to_vec();
        f.extend(3u32.to_le_bytes());
        f.extend(2u64.to_le_bytes());
        f.extend(6u64.to_le_bytes());
        entry(&mut f, "count", 4, &7u32.to_le_bytes());
        entry(&mut f, "ratio", 6, &0.5f32.to_le_bytes());
        entry(&mut f, "flag", 7, &[1]);
        let mut name = Vec::new();
        text(&mut name, "é");
        entry(&mut f, "name", 8, &name);
        let mut list = 8u32.to_le_bytes().to_vec();
        list.extend(2u64.to_le_bytes());
        text(&mut list, "a");
        text(&mut list, "b c");
        entry(&mut f, "list", 9, &list);
        let mut numbers = 5u32.to_le_bytes().to_vec();
        numbers.extend(3u64.to_le_bytes());
        numbers.extend([0; 12]);
        entry(&mut f, "numbers", 9, &numbers);
        for (name, shape, kind, offset) in
            [("w", &[32u64, 2][..], 3u32, 0u64), ("n", &[4][..], 0, 64)]
        {
            text(&mut f, name);
            f.extend((shape.len() as u32).to_le_bytes());
            shape.iter().for_each(|n| f.extend(n.to_le_bytes()));
            f.extend(kind.to_le_bytes());
            f.extend(offset.to_le_bytes());
        }
        f.resize(f.len().next_multiple_of(32) + 64 + 16, 0);
        f
    }

    #[test]
    fn reads_a_small_file() {
        let file = small_file();
        let header = Header::parse(&file).unwrap();
        assert_eq!(header.u32("count"), Ok(7));
        assert_eq!(header.f32("ratio"), Ok(0.5));
        assert_eq!(header.string("name"), Ok("é"));
        assert_eq!(header.strings("list").unwrap(), ["a", "b c"]);
        assert_eq!(header.metadata["numbers"], Value::Other);
        assert_eq!(
            header.u32("name"),
            Err(GgufError::Metadata("name".into())),
            "the wrong type is an error"
        );
        let (w, n) = (&header.tensors["w"], &header.tensors["n"]);
        assert_eq!(
            (w.kind, w.shape.as_slice()),
            (TensorKind::Q4_1, &[32, 2][..])
        );
        assert_eq!(w.bytes.len(), 40);
        assert_eq!(n.bytes.start, w.bytes.start + 64);
        assert_eq!(n.bytes.end, file.len());
        assert_eq!(w.bytes.start % 32, 0);
    }

    #[test]
    fn a_file_cut_anywhere_is_an_error() {
        let file = small_file();
        for length in 0..file.len() {
            assert!(Header::parse(&file[..length]).is_err(), "cut at {length}");
        }
    }

    #[test]
    fn damage_never_panics() {
        let file = small_file();
        for at in 0..file.len() {
            for value in [0, 1, 9, 0x7f, 0x80, 0xff] {
                let mut damaged = file.clone();
                damaged[at] = value;
                let _ = Header::parse(&damaged);
            }
            // A length near the top of the range must not overflow or allocate.
            let mut damaged = file.clone();
            let end = (at + 8).min(file.len());
            damaged[at..end].fill(0xff);
            let _ = Header::parse(&damaged);
        }
    }

    #[test]
    fn other_files_are_named_as_such() {
        assert_eq!(Header::parse(b"PK\x03\x04").err(), Some(GgufError::NotGguf));
        assert_eq!(Header::parse(b"").err(), Some(GgufError::NotGguf));
        let mut old = small_file();
        old[4] = 1;
        assert_eq!(Header::parse(&old).err(), Some(GgufError::Version(1)));
    }
}
