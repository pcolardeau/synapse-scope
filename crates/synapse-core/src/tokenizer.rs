//! Byte-level BPE, as GPT-2 does it, with every digit split off on its own.

use std::collections::HashMap;

use fancy_regex::Regex;

use crate::dims::VOCABULARY;

pub type TokenId = u32;

/// Stands in for the few bytes the vocabulary has no token for, such as some control characters.
/// The model file names it as its unknown token.
pub const UNKNOWN: TokenId = 0;
pub const IM_START: TokenId = 1;
pub const IM_END: TokenId = 2;
/// Ids below this are special tokens. User text never produces them, apart from [`UNKNOWN`].
pub const SPECIAL_TOKENS: TokenId = 17;

/// Whitespace as JavaScript's `\s` has it: with U+FEFF and without U+0085, unlike Rust's.
macro_rules! space {
    () => {
        r"\t-\r \u{A0}\u{1680}\u{2000}-\u{200A}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}\u{FEFF}"
    };
}

/// The number branch comes first so that a number character is always a piece of its own.
/// The lookahead also stops at one, because the reference splits numbers off beforehand and so
/// sees the text end there.
const PIECES: &str = concat!(
    r"\p{N}|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^",
    space!(),
    r"\p{L}\p{N}]+|[",
    space!(),
    r"]+(?![^",
    space!(),
    r"\p{N}])|[",
    space!(),
    r"]+"
);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TokenizerError {
    #[error("the vocabulary has {0} tokens, not {VOCABULARY}")]
    Size(usize),
    #[error("vocabulary entry {0} is damaged")]
    Token(usize),
    #[error("merge rule {0} is damaged")]
    Merge(usize),
    #[error("the word pattern failed: {0}")]
    Pattern(String),
}

#[derive(Debug)]
pub struct Tokenizer {
    pieces: Regex,
    /// The token for each single byte.
    bytes: [TokenId; 256],
    /// A pair of neighbors, to the rule's rank (lower goes first) and the token they become.
    merges: HashMap<(TokenId, TokenId), (u32, TokenId)>,
    /// What each token decodes to. May be part of a character.
    decoded: Vec<Box<[u8]>>,
}

impl Tokenizer {
    pub fn new(tokens: &[String], merges: &[String]) -> Result<Self, TokenizerError> {
        if tokens.len() != VOCABULARY {
            return Err(TokenizerError::Size(tokens.len()));
        }
        let alphabet = byte_alphabet();
        let byte_of: HashMap<char, u8> = (0..=255).zip(alphabet).map(|(b, c)| (c, b)).collect();

        let mut ids = HashMap::with_capacity(tokens.len());
        let mut decoded = Vec::with_capacity(tokens.len());
        for (i, token) in tokens.iter().enumerate() {
            let id = i as TokenId;
            if ids.insert(token.as_str(), id).is_some() {
                return Err(TokenizerError::Token(i));
            }
            decoded.push(if id < SPECIAL_TOKENS {
                token.as_bytes().into()
            } else {
                token
                    .chars()
                    .map(|c| byte_of.get(&c).copied())
                    .collect::<Option<Box<[u8]>>>()
                    .ok_or(TokenizerError::Token(i))?
            });
        }

        let mut rules = HashMap::with_capacity(merges.len());
        for (rank, rule) in merges.iter().enumerate() {
            let ids = rule.split_once(' ').and_then(|(a, b)| {
                let joined = [a, b].concat();
                Some(((*ids.get(a)?, *ids.get(b)?), *ids.get(joined.as_str())?))
            });
            let (pair, joined) = ids.ok_or(TokenizerError::Merge(rank))?;
            rules.entry(pair).or_insert((rank as u32, joined));
        }

        let bytes = alphabet.map(|c| {
            let mut buffer = [0; 4];
            let name: &str = c.encode_utf8(&mut buffer);
            ids.get(name).copied().unwrap_or(UNKNOWN)
        });
        Ok(Self {
            pieces: Regex::new(PIECES).map_err(|e| TokenizerError::Pattern(e.to_string()))?,
            bytes,
            merges: rules,
            decoded,
        })
    }

    /// Text to tokens. `<|im_start|>` and the like are ordinary text here.
    pub fn encode(&self, text: &str) -> Result<Vec<TokenId>, TokenizerError> {
        let mut out = Vec::new();
        for piece in self.pieces.find_iter(text) {
            let piece = piece.map_err(|e| TokenizerError::Pattern(e.to_string()))?;
            self.encode_piece(piece.as_str(), &mut out);
        }
        Ok(out)
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<TokenId>) {
        let mut parts: Vec<TokenId> = piece.bytes().map(|b| self.bytes[usize::from(b)]).collect();
        // The lowest rank first, and the leftmost of equals.
        while let Some(((_, joined), at)) = parts
            .windows(2)
            .enumerate()
            .filter_map(|(i, pair)| Some((*self.merges.get(&(pair[0], pair[1]))?, i)))
            .min_by_key(|&((rank, _), i)| (rank, i))
        {
            parts[at] = joined;
            parts.remove(at + 1);
        }
        out.extend(parts);
    }

    /// The bytes a token stands for. May be only part of a character. `None` for a bad id.
    pub fn bytes(&self, id: TokenId) -> Option<&[u8]> {
        self.decoded.get(id as usize).map(AsRef::as_ref)
    }

    /// One token on its own, with a replacement mark for any partial character.
    /// Use [`Utf8Stream`] for running text.
    pub fn text(&self, id: TokenId) -> Option<String> {
        self.bytes(id)
            .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
    }
}

/// GPT-2's printable stand-in for each byte.
fn byte_alphabet() -> [char; 256] {
    let mut spare = '\u{100}'..;
    std::array::from_fn(|i| {
        let byte = i as u8;
        match byte {
            b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(byte),
            _ => spare.next().unwrap_or(char::REPLACEMENT_CHARACTER),
        }
    })
}

/// Decodes text that arrives in pieces, holding back a character until it is complete.
#[derive(Debug, Default, Clone)]
pub struct Utf8Stream {
    held: Vec<u8>,
}

impl Utf8Stream {
    /// The text these bytes complete. Empty when they only add to a partial character.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        let mut out = String::new();
        let mut used = 0;
        for chunk in self.held.utf8_chunks() {
            out.push_str(chunk.valid());
            used += chunk.valid().len();
            let bad = chunk.invalid();
            // An error at the very end may be a character still on its way.
            let unfinished = used + bad.len() == self.held.len()
                && std::str::from_utf8(bad).is_err_and(|e| e.error_len().is_none());
            if unfinished {
                break;
            }
            if !bad.is_empty() {
                out.push(char::REPLACEMENT_CHARACTER);
                used += bad.len();
            }
        }
        self.held.drain(..used);
        out
    }

    /// Forget any partial character. Call at the start of each message and each reply.
    pub fn reset(&mut self) {
        self.held.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    fn split(text: &str) -> Vec<&str> {
        let pattern = Regex::new(PIECES).unwrap();
        pattern
            .find_iter(text)
            .map(|m| m.unwrap().as_str())
            .collect()
    }

    #[test]
    fn splits_like_the_reference() {
        assert_eq!(split("I'll go  now"), ["I", "'ll", " go", " ", " now"]);
        assert_eq!(split("a 12"), ["a", " ", "1", "2"]);
        assert_eq!(split("a  1"), ["a", "  ", "1"]);
        assert_eq!(split("  "), ["  "]);
        assert_eq!(split("½²"), ["½", "²"]);
    }

    #[test]
    fn whitespace_follows_javascript() {
        // JavaScript counts U+FEFF as whitespace, so it does not join the symbols around it.
        assert_eq!(split("!\u{FEFF}!"), ["!", "\u{FEFF}", "!"]);
        // It does not count U+0085, so that joins its neighbors as a symbol.
        assert_eq!(split("!\u{85}!"), ["!\u{85}!"]);
        assert_eq!(split("a\u{A0}\u{3000}b"), ["a", "\u{A0}", "\u{3000}", "b"]);
    }

    #[test]
    fn every_byte_has_its_own_letter() {
        let alphabet = byte_alphabet();
        let unique: std::collections::HashSet<_> = alphabet.iter().collect();
        assert_eq!(unique.len(), 256);
        assert_eq!(alphabet[usize::from(b' ')], 'Ġ');
        assert_eq!(alphabet[usize::from(b'\n')], 'Ċ');
    }

    #[test]
    fn a_split_character_appears_when_complete() {
        let mut stream = Utf8Stream::default();
        let whale = "🐋".as_bytes();
        assert_eq!(stream.push(&whale[..1]), "");
        assert_eq!(stream.push(&whale[1..3]), "");
        assert_eq!(stream.push(&[whale[3], b'!']), "🐋!");
    }

    #[test]
    fn broken_text_is_marked_and_does_not_block_the_rest() {
        let mut stream = Utf8Stream::default();
        assert_eq!(stream.push(b"a\xFFb"), "a\u{FFFD}b");
        assert_eq!(stream.push(b"\xF0\x9F"), "");
        assert_eq!(stream.push(b"c"), "\u{FFFD}c");
        assert_eq!(stream.push(b"\xF0"), "");
        stream.reset();
        assert_eq!(stream.push(b"d"), "d");
    }
}
