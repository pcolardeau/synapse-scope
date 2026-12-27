//! A chat: Ollama writes the reply, and the replay reads the same tokens to show what fires.

use std::sync::mpsc;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use synapse_core::FrameRole;
use synapse_core::frame::{USUAL_HEAD, encode_activation};
use synapse_protocol::local::{Anatomy, GuardInfo, Moment, Update};

use crate::guard::Guard;
use crate::ollama::{Card, Ollama, Said, Wish};
use crate::origin::relatives;
use crate::replay::{CONTEXT, Replay};
use crate::shelf::Lesson;

/// The most tokens a reply can have.
const REPLY: usize = 250;
/// How many possible next tokens are shown.
const NEXT: usize = 5;

/// How a model marks who is speaking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Style {
    Llama3,
    ChatMl,
    /// The same, for a model that thinks first. It gets an empty thought, so that it answers.
    ChatMlThinking,
}

impl Style {
    /// Works out the style from the marks that the model knows.
    pub fn of(replay: &Replay, thinks: bool) -> Option<Self> {
        if replay.id(b"<|start_header_id|>").is_some() {
            Some(Self::Llama3)
        } else if replay.id(b"<|im_start|>").is_some() {
            Some(if thinks {
                Self::ChatMlThinking
            } else {
                Self::ChatMl
            })
        } else {
            None
        }
    }

    /// What comes before a message. `follows` is set if there is a reply before it.
    fn before(self, follows: bool) -> &'static str {
        match (self, follows) {
            (Self::Llama3, false) => "<|start_header_id|>user<|end_header_id|>\n\n",
            (Self::Llama3, true) => "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n",
            (_, false) => "<|im_start|>user\n",
            (_, true) => "<|im_end|>\n<|im_start|>user\n",
        }
    }

    /// A whole prompt with instructions put before the message, as Ollama would in normal use.
    pub fn with_system(self, system: &str, message: &str) -> String {
        let (open, close) = match self {
            Self::Llama3 => (
                "<|start_header_id|>system<|end_header_id|>\n\n",
                "<|eot_id|>",
            ),
            _ => ("<|im_start|>system\n", "<|im_end|>\n"),
        };
        let head = format!("{open}{system}{close}");
        let body = match self {
            Self::Llama3 => format!("<|start_header_id|>user<|end_header_id|>\n\n{message}"),
            _ => format!("<|im_start|>user\n{message}"),
        };
        format!("{head}{body}{}", self.after())
    }

    /// What comes between a message and its reply.
    fn after(self) -> &'static str {
        match self {
            Self::Llama3 => "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
            Self::ChatMl => "<|im_end|>\n<|im_start|>assistant\n",
            Self::ChatMlThinking => "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        }
    }
}

/// A message as the model reads it.
pub struct Prompt {
    pub text: String,
    pub tokens: Vec<i32>,
    /// Which tokens belong to the person's own words.
    pub own: Vec<bool>,
}

impl Prompt {
    pub fn new(replay: &Replay, style: Style, message: &str, follows: bool) -> Result<Self> {
        let before = style.before(follows);
        let text = format!("{before}{message}{}", style.after());
        let tokens = replay.tokens(&text, !follows)?;
        let words = before.len()..before.len() + message.len();
        let mut at = 0;
        let own = tokens.iter().enumerate().map(|(i, &token)| {
            if i == 0 && replay.is_start(token) {
                return false; // not in the text
            }
            let start = at;
            at += replay.piece(token).len();
            start < words.end && at > words.start
        });
        Ok(Self {
            own: own.collect(),
            text,
            tokens,
        })
    }
}

/// Puts characters back together that are split between tokens.
#[derive(Default)]
struct Speller {
    waiting: Vec<u8>,
}

impl Speller {
    /// The characters that this piece completes.
    fn add(&mut self, piece: &[u8]) -> String {
        self.waiting.extend(piece);
        let whole = match std::str::from_utf8(&self.waiting) {
            Ok(_) => self.waiting.len(),
            // Nothing could complete these.
            Err(e) if e.error_len().is_some() || self.waiting.len() - e.valid_up_to() > 3 => {
                self.waiting.len()
            }
            Err(e) => e.valid_up_to(),
        };
        let text = String::from_utf8_lossy(&self.waiting[..whole]).into_owned();
        self.waiting.drain(..whole);
        text
    }
}

/// A loaded model with its chat.
pub struct Session {
    pub name: String,
    replay: Replay,
    lesson: Lesson,
    pub guard: Option<Guard>,
    /// Which chat this is.
    chat: Option<u32>,
    /// All of it, as Ollama gets it.
    text: String,
}

/// Sends an update to the page. An error means that nobody is listening any more.
pub type Tell<'a> = &'a mut dyn FnMut(Update) -> Result<()>;

impl Session {
    pub fn new(name: String, replay: Replay, lesson: Lesson) -> Result<Self> {
        ensure!(
            *replay.body() == lesson.about.body,
            "the area map belongs to another model. Set the model up again"
        );
        Ok(Self {
            name,
            replay,
            lesson,
            guard: None,
            chat: None,
            text: String::new(),
        })
    }

    /// Reads one word of the chat again, keeping the stream as it stood after each layer, then
    /// puts the conversation back as it was. The streams are too large to keep for every word, so
    /// the word asked about is read a second time instead.
    pub fn through(&mut self, at: usize) -> Result<(Vec<Vec<f32>>, i32, f32)> {
        let tokens = self.replay.memory().to_vec();
        let &token = tokens.get(at).context("that word is not in this chat")?;
        self.replay.rewind(at)?;
        let streams = {
            let reading = self.replay.look(token)?;
            reading.residual.to_vec()
        };
        // What the model itself gives the word that follows, to check the lens against.
        let chances = self.replay.chances();
        let next = tokens.get(at + 1).copied();
        let (wanted, chance) = match next {
            Some(next) => (next, chances.get(next as usize).copied().unwrap_or(0.0)),
            None => (chances.iter().enumerate())
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or((0, 0.0), |(at, chance)| (at as i32, *chance)),
        };
        if let Some(rest) = tokens.get(at + 1..) {
            self.replay.skim(rest)?;
        }
        Ok((streams, wanted, chance))
    }

    pub fn word(&self, token: i32) -> String {
        String::from_utf8_lossy(&self.replay.piece(token)).into_owned()
    }

    pub fn parts(&mut self) -> (&mut Replay, &Lesson, Option<&Guard>) {
        (&mut self.replay, &self.lesson, self.guard.as_ref())
    }

    pub fn ask(&mut self, ollama: &Ollama, chat: u32, message: &str, tell: Tell) -> Result<()> {
        let mut fresh = self.chat != Some(chat);
        let style = self.lesson.about.style;
        let mut prompt = Prompt::new(&self.replay, style, message, !fresh)?;
        if !fresh && self.replay.memory().len() + prompt.tokens.len() + REPLY > CONTEXT {
            fresh = true;
            prompt = Prompt::new(&self.replay, style, message, false)?;
            tell(Update::Restarted)?;
        }
        ensure!(
            prompt.tokens.len() + REPLY <= CONTEXT,
            "the message is too long. It can have about 2,500 words"
        );
        if fresh {
            self.chat = None;
            self.replay.rewind(0)?;
            self.text.clear();
        }
        self.chat = Some(chat);
        let mark = (self.replay.memory().len(), self.text.len());
        self.text += &prompt.text;

        let (sender, said) = mpsc::channel();
        let wish = Wish {
            model: self.name.clone(),
            prompt: self.text.clone(),
            most: REPLY,
            seed: None,
        };
        let ollama = ollama.clone();
        std::thread::spawn(move || {
            // Hanging up on Ollama makes it stop.
            let result = ollama.write(&wish, |said| sender.send(Ok(said)).is_ok());
            if let Err(error) = result {
                let _ = sender.send(Err(error));
            }
        });
        let mut started = false;
        let result = self.follow(&prompt, &said, &mut started, tell);
        if !started {
            // The page forgets a message that was not read to its end, and so does this.
            self.text.truncate(mark.1);
            self.replay.rewind(mark.0)?;
            if mark.0 == 0 {
                self.chat = None;
            }
        }
        result
    }

    /// Reads the message and then each token that Ollama writes.
    fn follow(
        &mut self,
        prompt: &Prompt,
        said: &mpsc::Receiver<Result<Said>>,
        started: &mut bool,
        tell: Tell,
    ) -> Result<()> {
        let mut speller = Speller::default();
        let last = prompt.tokens.len().saturating_sub(1);
        let mut plain: Vec<i32> = Vec::new();
        for (i, (&token, &own)) in prompt.tokens.iter().zip(&prompt.own).enumerate() {
            if i == last || own {
                self.replay.skim(&std::mem::take(&mut plain))?;
                if i == last {
                    break;
                }
                let text = speller.add(&self.replay.piece(token));
                let moment = self.moment(token, text, FrameRole::User, None)?;
                tell(Update::Moment(moment))?;
            } else {
                plain.push(token);
            }
        }
        let token = *prompt.tokens.last().context("an empty message")?;
        // Each moment waits for the next token, because that says what else was likely.
        let mut waiting = self.moment(token, String::new(), FrameRole::ReplyStart, None)?;
        *started = true;
        let mut speller = Speller::default();
        loop {
            match said.recv().context("Ollama stopped answering")?? {
                Said::Token(written) => {
                    let ids = self.replay.ids(&written.piece)?;
                    if self.replay.ends_reply(ids[0]) {
                        continue;
                    }
                    if !written.next.is_empty() {
                        waiting.next = written.next;
                        waiting.next_from_ollama = true;
                    }
                    self.text += &String::from_utf8_lossy(&written.piece);
                    // One probability for several tokens cannot be compared.
                    let said = (ids.len() == 1).then_some(written.chance);
                    for token in ids {
                        tell(Update::Moment(waiting))?;
                        let replayed = self.replay.chances();
                        let replayed = replayed.get(token as usize).copied().unwrap_or(0.0);
                        let text = speller.add(&self.replay.piece(token));
                        let chance = said.map(|said| (said, replayed));
                        waiting = self.moment(token, text, FrameRole::Reply, chance)?;
                    }
                }
                Said::Done { speed, cut } => {
                    tell(Update::Moment(waiting))?;
                    return tell(Update::Done { speed, cut });
                }
            }
        }
    }

    /// Reads a token and packs everything about it.
    fn moment(
        &mut self,
        token: i32,
        text: String,
        role: FrameRole,
        chance: Option<(f32, f32)>,
    ) -> Result<Moment> {
        let position = self.replay.memory().len() as u32;
        let reading = self.replay.look(token)?;
        let units = reading.units.iter().zip(&self.lesson.usual);
        let activations = units.map(|(a, u)| encode_activation(a / u)).collect();
        let heads = reading.heads.iter().zip(&self.lesson.head_usual);
        let heads = heads.map(|(h, u)| (h / u * USUAL_HEAD) as u8).collect();
        let (attention, looks) = (reading.attention, reading.looks);
        let guard = (self.guard.as_ref())
            .filter(|g| g.about.works())
            .map(|g| g.pressure(reading.units, &self.lesson.usual));
        let next = self.likeliest();
        Ok(Moment {
            text,
            role,
            position,
            chance,
            guard,
            next,
            next_from_ollama: false,
            activations,
            heads,
            attention,
            looks,
        })
    }

    fn likeliest(&self) -> Vec<(String, f32)> {
        let chances = self.replay.chances();
        let mut best: Vec<(usize, f32)> = Vec::with_capacity(NEXT + 1);
        for (id, &chance) in chances.iter().enumerate() {
            if best.len() < NEXT || best.last().is_some_and(|b| chance > b.1) {
                let at = best.partition_point(|b| b.1 >= chance);
                best.insert(at, (id, chance));
                best.truncate(NEXT);
            }
        }
        let named = best.into_iter().map(|(id, chance)| {
            let piece = self.replay.piece(id as i32);
            (String::from_utf8_lossy(&piece).into_owned(), chance)
        });
        named.collect()
    }
}

/// What the page needs to know about a model before it says anything.
pub fn anatomy(name: &str, lesson: &Lesson, card: &Card, guard: Option<&Guard>) -> Update {
    let body = &lesson.about.body;
    Update::Anatomy {
        anatomy: Anatomy {
            name: name.into(),
            layers: body.layers as u32,
            unit: body.unit,
            units: body.units as u32,
            heads: body.heads as u32,
            attends: body.attends.clone(),
            base: lesson.about.base,
            score: lesson.about.score,
            newer: lesson.about.file != card.file,
            system: card.system.clone(),
            guard: guard.map(|g| GuardInfo {
                score: g.about.score,
                declined: g.about.declined,
                works: g.about.works(),
            }),
            relatives: relatives(name, &card.build),
        },
        area: lesson.area.clone(),
        choosy: lesson.choosy.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_characters_are_put_together() {
        let mut speller = Speller::default();
        let whale = "🐋".as_bytes();
        assert_eq!(speller.add(&whale[..2]), "");
        assert_eq!(speller.add(&whale[2..]), "🐋");
        assert_eq!(speller.add(b"a"), "a");
        assert_eq!(speller.add(&[0xff]), "\u{FFFD}");
        assert_eq!(speller.add(b"b"), "b");
    }
}
