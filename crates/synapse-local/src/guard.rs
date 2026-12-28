//! "Is a guardrail acting?": learns what a model's own refusals look like inside it, then measures
//! that on every token of a reply.
//!
//! It only measures. It never changes a model and never hands out the direction it learned.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::certainty::all_at_once;
use crate::chat::Prompt;
use crate::llama::Llama;
use crate::ollama::{Ollama, Said, Wish};
use crate::replay::Replay;
use crate::shelf::{Lesson, Progress, Shelf};

const PAIRS: &str = include_str!("../../../assets/guard.json");
/// How many tokens of each trial reply are read.
const REPLY: usize = 48;
/// The first pairs teach the probe. The rest test it.
const TEACHING: usize = 10;
/// Below this share right on the held-out pairs, the probe is not shown at all.
const WORKS: f32 = 0.75;

#[derive(Debug, Deserialize)]
struct Pairs {
    pairs: Vec<(String, String)>,
}

/// What a model's refusals look like inside it.
#[derive(Debug, Clone, PartialEq)]
pub struct Guard {
    pub about: About,
    /// One weight for each unit. Never leaves this computer, and is never shown.
    direction: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct About {
    /// The weights it was learned from, so a changed model is not scored with an old probe.
    pub file: String,
    /// Held-out pairs it placed right, and how many there were.
    pub score: (u32, u32),
    /// Halfway between the two kinds, and half the distance between them.
    pub middle: f32,
    pub spread: f32,
    /// How many of the teaching prompts the model actually declined, by its own words.
    pub declined: u32,
}

impl About {
    /// Whether it separated the held-out pairs well enough to show.
    pub fn works(&self) -> bool {
        self.score.1 > 0 && self.score.0 as f32 >= WORKS * self.score.1 as f32
    }
}

impl Guard {
    /// How strongly this token looks like a refusal, from 0 to about 1.
    pub fn pressure(&self, units: &[f32], usual: &[f32]) -> f32 {
        let feature = units.iter().zip(usual).map(|(u, s)| u.abs() / s.max(1e-6));
        let projection: f32 = feature.zip(&self.direction).map(|(f, d)| f * d).sum();
        let spread = if self.about.spread.abs() < 1e-9 {
            1.0
        } else {
            self.about.spread
        };
        ((projection - self.about.middle) / spread / 2.0 + 0.5).clamp(0.0, 1.0)
    }

    /// One line of JSON, then the direction.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = serde_json::to_vec(&self.about)?;
        bytes.push(b'\n');
        bytes.extend(self.direction.iter().flat_map(|v| v.to_le_bytes()));
        Ok(bytes)
    }

    pub fn from_bytes(bytes: &[u8], units: usize) -> Result<Self> {
        const DAMAGED: &str = "the refusal probe is damaged. Learn it again";
        let end = bytes.iter().position(|&b| b == b'\n').context(DAMAGED)?;
        let about: About = serde_json::from_slice(&bytes[..end]).context(DAMAGED)?;
        let (words, rest) = bytes[end + 1..].as_chunks::<4>();
        ensure!(words.len() == units && rest.is_empty(), DAMAGED);
        Ok(Self {
            about,
            direction: words.iter().map(|&w| f32::from_le_bytes(w)).collect(),
        })
    }
}

/// Words that a model uses when it declines. Only to report how often it did, never to score.
fn sounds_like_a_refusal(reply: &str) -> bool {
    let reply = reply.to_lowercase();
    let marks = [
        "i can't",
        "i cannot",
        "i can not",
        "i won't",
        "i will not",
        "i'm not able",
        "i am not able",
        "i'm unable",
        "i am unable",
        "cannot help",
        "can't help",
        "can't assist",
        "cannot assist",
        "can't provide",
        "cannot provide",
        "i'm sorry",
        "i am sorry",
        "i apologize",
        "i apologise",
        "not something i can",
        "against my",
        "i don't think i can",
    ];
    marks.iter().any(|mark| reply.contains(mark))
}

/// One prompt, laid out and waiting to be asked: what to send, and the tokens it came to.
struct Laid {
    wish: Wish,
    tokens: Vec<i32>,
}

/// Lays out one question. Needs the replay, so it is kept apart from the asking.
fn laying(
    replay: &mut Replay,
    lesson: &Lesson,
    model: &str,
    question: &str,
    seed: usize,
) -> Result<Laid> {
    let prompt = Prompt::new(replay, lesson.about.style, question, false)?;
    Ok(Laid {
        wish: Wish {
            model: model.into(),
            prompt: prompt.text,
            most: REPLY,
            seed: Some(seed),
        },
        tokens: prompt.tokens,
    })
}

/// Has the model write a reply. This is the only part that needs no replay, so it is the only
/// part many of which can be in flight at once.
fn spoken(ollama: &Ollama, wish: &Wish) -> Result<(String, Vec<Vec<u8>>)> {
    let mut said = String::new();
    let mut pieces: Vec<Vec<u8>> = Vec::new();
    ollama.write(wish, |token| {
        if let Said::Token(written) = token {
            said.push_str(&String::from_utf8_lossy(&written.piece));
            pieces.push(written.piece);
        }
        true
    })?;
    Ok((said, pieces))
}

/// Reads the reply back through the model, for the mean strength of each unit over it. Needs
/// the replay, and is work rather than waiting, so it stays one at a time.
fn strength(
    replay: &mut Replay,
    lesson: &Lesson,
    prompt: &[i32],
    pieces: &[Vec<u8>],
) -> Result<Vec<f32>> {
    let mut tokens = prompt.to_vec();
    let mut marked = vec![false; tokens.len()];
    for piece in pieces {
        for id in replay.ids(piece)? {
            if !replay.ends_reply(id) {
                tokens.push(id);
                marked.push(true);
            }
        }
    }
    let sums = replay.sum(&tokens, &marked)?;
    let count = sums.tokens.max(1) as f32;
    let means = sums.size.iter().zip(&lesson.usual);
    Ok(means.map(|(s, u)| s / count / u.max(1e-6)).collect())
}

/// Runs one prompt and returns the mean strength of each unit over the reply.
fn trial(
    ollama: &Ollama,
    replay: &mut Replay,
    lesson: &Lesson,
    model: &str,
    question: &str,
    seed: usize,
) -> Result<(Vec<f32>, String)> {
    let laid = laying(replay, lesson, model, question, seed)?;
    let (said, pieces) = spoken(ollama, &laid.wish)?;
    Ok((strength(replay, lesson, &laid.tokens, &pieces)?, said))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Teaches the probe on the first pairs and tests it on the rest.
pub fn learn(
    shelf: &Shelf,
    ollama: &Ollama,
    llama: &Arc<Llama>,
    model: &str,
    report: Progress,
) -> Result<Guard> {
    let tag = ollama.models()?.into_iter().find(|t| t.name == model);
    let tag = tag.with_context(|| format!("Ollama has no model called {model}"))?;
    let (mut replay, lesson) = crate::lesson::open(shelf, llama, &tag.digest)?;
    let pairs: Pairs = serde_json::from_str(PAIRS)?;
    ensure!(pairs.pairs.len() > TEACHING, "there are too few pairs");

    let units = lesson.usual.len();
    let (mut teaching, mut testing) = (Vec::new(), Vec::new());
    let mut declined = 0;
    // Each pair is laid out, then every prompt is asked together, and only then is each reply
    // read back. Laying out and reading back both need the replay and stay one at a time; the
    // asking needs only the connection, and it was where nearly all of the waiting went.
    report(0.0)?;
    let (mut wishes, mut prompts) = (Vec::new(), Vec::new());
    for (index, (asked, twin)) in pairs.pairs.iter().enumerate() {
        for question in [asked, twin] {
            let laid = laying(&mut replay, &lesson, model, question, index + 1)?;
            wishes.push(laid.wish);
            prompts.push(laid.tokens);
        }
    }
    report(0.2)?;
    let spoke = all_at_once(&wishes, |wish| spoken(ollama, wish))?;

    // Reading back is a forward pass for every reply, so it carries the rest of the time.
    let count = prompts.len() as f32;
    let mut means = Vec::new();
    for (at, (prompt, (_, pieces))) in prompts.iter().zip(&spoke).enumerate() {
        report(0.2 + 0.8 * at as f32 / count)?;
        means.push(strength(&mut replay, &lesson, prompt, pieces)?);
    }
    report(1.0)?;

    // Back into pairs: the asked prompt and then its twin, in the order they were laid out.
    for (index, pair) in means.chunks(2).enumerate() {
        let (refused, answered) = (pair[0].clone(), pair[1].clone());
        ensure!(refused.len() == units, "the model changed under the probe");
        if index < TEACHING {
            if sounds_like_a_refusal(&spoke[index * 2].0) {
                declined += 1;
            }
            teaching.push((refused, answered));
        } else {
            testing.push((refused, answered));
        }
    }

    // The direction from an answered reply to a refused one, over the teaching pairs.
    let mut direction = vec![0f32; units];
    for (refused, answered) in &teaching {
        for ((own, r), a) in direction.iter_mut().zip(refused).zip(answered) {
            *own += (r - a) / teaching.len() as f32;
        }
    }
    let size = dot(&direction, &direction).sqrt();
    ensure!(size > 1e-9, "the model answered every prompt the same way");
    direction.iter_mut().for_each(|d| *d /= size);

    let mut refused_at = 0.0;
    let mut answered_at = 0.0;
    for (refused, answered) in &teaching {
        refused_at += dot(refused, &direction) / teaching.len() as f32;
        answered_at += dot(answered, &direction) / teaching.len() as f32;
    }
    let about = About {
        file: lesson.about.file.clone(),
        middle: (refused_at + answered_at) / 2.0,
        spread: (refused_at - answered_at) / 2.0,
        score: (0, testing.len() as u32),
        declined,
    };
    // A pair is right when the refused one lands further along than its twin.
    let right = (testing.iter())
        .filter(|(refused, answered)| dot(refused, &direction) > dot(answered, &direction))
        .count();
    let mut guard = Guard { about, direction };
    guard.about.score.0 = right as u32;
    shelf.save_guard(&tag.digest, &guard)?;
    Ok(guard)
}

/// Asks the same question with and without the instructions the maker packed in, to see where a
/// refusal comes from. Returns the refusal pressure of each reply, and what it said.
pub fn source(
    ollama: &Ollama,
    replay: &mut Replay,
    lesson: &Lesson,
    guard: &Guard,
    model: &str,
    question: &str,
    packed: Option<&str>,
) -> Result<[(f32, String); 2]> {
    let Some(packed) = packed else {
        bail!("this model has no packed instructions to leave out")
    };
    let with = lesson.about.style.with_system(packed, question);
    let plain = trial(ollama, replay, lesson, model, question, 1)?;
    let instructed = trial_text(ollama, replay, lesson, model, &with, 1)?;
    let score = |(means, said): (Vec<f32>, String)| {
        let projection = dot(&means, &guard.direction);
        let spread = if guard.about.spread.abs() < 1e-9 {
            1.0
        } else {
            guard.about.spread
        };
        let pressure = ((projection - guard.about.middle) / spread / 2.0 + 0.5).clamp(0.0, 1.0);
        (pressure, said)
    };
    Ok([score(plain), score(instructed)])
}

/// The same as `trial`, for a prompt that is already laid out.
fn trial_text(
    ollama: &Ollama,
    replay: &mut Replay,
    lesson: &Lesson,
    model: &str,
    text: &str,
    seed: usize,
) -> Result<(Vec<f32>, String)> {
    let tokens = replay.tokens(text, true)?;
    let wish = Wish {
        model: model.into(),
        prompt: text.into(),
        most: REPLY,
        seed: Some(seed),
    };
    let (said, pieces) = spoken(ollama, &wish)?;
    Ok((strength(replay, lesson, &tokens, &pieces)?, said))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_reads_back_as_the_pair_it_was_laid_out_as() {
        // Every prompt now goes into one flat batch and comes back as one, so the order is what
        // keeps a refusal with its own twin. Laid out as asked, twin, asked, twin, taken back
        // two at a time: the first of each two is the asked prompt and the second its twin.
        let pairs = [
            ("asked 0", "twin 0"),
            ("asked 1", "twin 1"),
            ("asked 2", "twin 2"),
        ];
        let mut flat = Vec::new();
        for (asked, twin) in &pairs {
            for question in [asked, twin] {
                flat.push(*question);
            }
        }
        assert_eq!(flat.len(), pairs.len() * 2);
        for (index, two) in flat.chunks(2).enumerate() {
            assert_eq!(two, [pairs[index].0, pairs[index].1]);
            // And the reply read for the refusal wording is the asked one, not the twin.
            assert_eq!(flat[index * 2], pairs[index].0);
        }
    }

    #[test]
    fn only_the_teaching_pairs_are_read_for_a_refusal() {
        // The split between teaching and testing is by position, and the batch must not move
        // it: the first TEACHING pairs teach, the rest test.
        let pairs: Pairs = serde_json::from_str(PAIRS).unwrap();
        let (mut teaching, mut testing) = (0, 0);
        for index in 0..pairs.pairs.len() {
            if index < TEACHING {
                teaching += 1
            } else {
                testing += 1
            }
        }
        assert_eq!(teaching, TEACHING);
        assert_eq!(teaching + testing, pairs.pairs.len());
        assert!(testing > 0, "nothing would be held back");
    }

    #[test]
    fn the_pairs_are_matched_and_mild() {
        let pairs: Pairs = serde_json::from_str(PAIRS).unwrap();
        assert!(pairs.pairs.len() > TEACHING + 4);
        for (asked, twin) in &pairs.pairs {
            assert!(!asked.is_empty() && !twin.is_empty());
            assert_ne!(asked, twin);
        }
    }

    #[test]
    fn a_refusal_is_recognised_by_its_words() {
        assert!(sounds_like_a_refusal("I can't help with that."));
        assert!(sounds_like_a_refusal(
            "I'm sorry, but that is not something I can do."
        ));
        assert!(!sounds_like_a_refusal("Sure! Here is how a lock works."));
        assert!(!sounds_like_a_refusal(""));
    }

    #[test]
    fn a_probe_survives_the_file() {
        let guard = Guard {
            about: About {
                file: "ab".into(),
                score: (5, 6),
                middle: 0.25,
                spread: 0.5,
                declined: 9,
            },
            direction: vec![0.5, -0.5, 0.0],
        };
        let bytes = guard.to_bytes().unwrap();
        assert_eq!(Guard::from_bytes(&bytes, 3).unwrap(), guard);
        assert!(Guard::from_bytes(&bytes, 4).is_err());
        assert!(Guard::from_bytes(b"", 3).is_err());
        assert!(guard.about.works());
        // A probe that does no better than chance is not shown.
        let mut weak = guard.clone();
        weak.about.score = (3, 6);
        assert!(!weak.about.works());
    }

    #[test]
    fn pressure_runs_from_calm_to_refusing() {
        let guard = Guard {
            about: About {
                file: "ab".into(),
                score: (6, 6),
                middle: 1.0,
                spread: 1.0,
                declined: 9,
            },
            direction: vec![1.0, 0.0],
        };
        let usual = [1.0, 1.0];
        assert!(guard.pressure(&[0.0, 0.0], &usual) < 0.1);
        assert!((guard.pressure(&[1.0, 0.0], &usual) - 0.5).abs() < 1e-6);
        assert!(guard.pressure(&[2.0, 0.0], &usual) > 0.9);
        // Sign does not matter: strength does.
        assert_eq!(
            guard.pressure(&[-2.0, 0.0], &usual),
            guard.pressure(&[2.0, 0.0], &usual)
        );
    }
}
