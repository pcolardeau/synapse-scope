//! A saved chat, for playing back without the model.
//!
//! A JSON list with one entry for each frame. The large arrays are base64 text, which is about
//! half the size of lists of numbers.

use serde::{Deserialize, Serialize};

use crate::dims::{ALL_HEADS, ALL_NEURONS};
use crate::frame::Frame;

#[derive(Debug, thiserror::Error)]
pub enum RecordingError {
    #[error("the recording is not valid: {0}")]
    Json(#[from] serde_json::Error),
    #[error("the recording is damaged")]
    Damaged,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    /// With its large arrays empty.
    frame: Frame,
    activations: String,
    heads: String,
    attention: String,
}

pub fn write(frames: &[Frame]) -> Result<String, RecordingError> {
    let mut lines = Vec::with_capacity(frames.len());
    for frame in frames {
        let mut frame = frame.clone();
        let activations = std::mem::take(&mut frame.activations);
        let activations: Vec<u8> = activations.into_iter().map(i8::cast_unsigned).collect();
        lines.push(serde_json::to_string(&Entry {
            activations: to_base64(&activations),
            heads: to_base64(&std::mem::take(&mut frame.heads)),
            attention: to_base64(&std::mem::take(&mut frame.attention)),
            frame,
        })?);
    }
    Ok(format!("[\n{}\n]\n", lines.join(",\n")))
}

pub fn read(text: &str) -> Result<Vec<Frame>, RecordingError> {
    let entries: Vec<Entry> = serde_json::from_str(text)?;
    let frames = entries.into_iter().map(|entry| {
        let mut frame = entry.frame;
        let activations = from_base64(&entry.activations)?;
        frame.activations = activations.into_iter().map(u8::cast_signed).collect();
        frame.heads = from_base64(&entry.heads)?;
        frame.attention = from_base64(&entry.attention)?;
        let positions = usize::from(frame.position) + 1;
        let fits = frame.activations.len() == ALL_NEURONS
            && frame.heads.len() == ALL_HEADS
            && frame.attention.len() == ALL_HEADS * positions;
        fits.then_some(frame)
    });
    frames.collect::<Option<_>>().ok_or(RecordingError::Damaged)
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn to_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let mut group = [0; 3];
        group[..chunk.len()].copy_from_slice(chunk);
        let bits = u32::from_be_bytes([0, group[0], group[1], group[2]]);
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                char::from(ALPHABET[(bits >> (18 - 6 * i)) as usize & 63])
            } else {
                '='
            });
        }
    }
    out
}

fn from_base64(text: &str) -> Option<Vec<u8>> {
    let mut values = [None; 256];
    for (value, &letter) in ALPHABET.iter().enumerate() {
        values[usize::from(letter)] = Some(value as u32);
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let text = text.trim_end_matches('=').as_bytes();
    for chunk in text.chunks(4) {
        let mut bits = 0;
        for i in 0..4 {
            let value = chunk.get(i).map_or(Some(0), |&c| values[usize::from(c)]);
            bits = bits << 6 | value?;
        }
        let bytes = bits.to_be_bytes();
        out.extend(&bytes[1..chunk.len()]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameRole;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn base64_matches_the_standard() {
        for (plain, coded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(to_base64(plain.as_bytes()), coded);
            assert_eq!(from_base64(coded).unwrap(), plain.as_bytes());
        }
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(from_base64(&to_base64(&all)).unwrap(), all);
        assert!(from_base64("a b=").is_none());
    }

    #[test]
    fn a_recording_round_trips_and_damage_is_noticed() {
        let mut frame = Frame {
            token: 9,
            text: "🙂".into(),
            role: FrameRole::Reply,
            position: 1,
            activations: (0..ALL_NEURONS).map(|i| i as i8).collect(),
            heads: vec![200; ALL_HEADS],
            attention: vec![3; ALL_HEADS * 2],
            lens: vec![],
            drivers: None,
        };
        let text = write(std::slice::from_ref(&frame)).unwrap();
        assert_eq!(read(&text).unwrap(), [frame.clone()]);
        frame.heads.pop();
        let text = write(&[frame]).unwrap();
        assert!(matches!(read(&text), Err(RecordingError::Damaged)));
        assert!(matches!(read("[{}]"), Err(RecordingError::Json(_))));
    }
}
