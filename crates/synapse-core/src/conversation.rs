//! A chat, one token at a time, so the caller can stop it between any two.

use serde::{Deserialize, Serialize};

use crate::areas::{Area, AreaMap, NeuronGains};
use crate::chat::{Prompt, TokenRole};
use crate::dims::CONTEXT;
use crate::engine::{EngineError, Session};
use crate::frame::{Frame, FrameRole};
use crate::model::Model;
use crate::predict::{REPLY_LIMIT, best_after_repeats, ends_reply};
use crate::tokenizer::{IM_END, TokenId, TokenizerError, Utf8Stream};

/// Room kept free after a message: the longest reply, and closing it.
const REPLY_ROOM: usize = 130;
/// A follow-up starts over when less than this is left.
const TURN_ROOM: usize = 190;
/// A reply ends this many tokens before the context is full, to leave room for closing it.
const CLOSING_ROOM: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AskMode {
    /// Follow on from the conversation so far.
    New,
    /// Forget the conversation first.
    Fresh,
    /// Replace the latest turn.
    Again,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DoneReason {
    EndOfReply,
    TokenLimit,
    ContextFull,
    Stopped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Opening {
    /// The model no longer remembers anything before this message.
    pub restarted: bool,
    /// The end of the message did not fit and was left out.
    pub shortened: bool,
}

#[derive(Debug)]
pub enum Step {
    /// A formatting token was read.
    Hidden,
    Frame(Box<Frame>),
    Done(DoneReason),
}

#[derive(Debug, thiserror::Error)]
pub enum ConversationError {
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    #[error(transparent)]
    Engine(#[from] EngineError),
}

#[derive(Debug, Default)]
pub struct Conversation {
    session: Session,
    /// Where the latest turn began.
    turn_start: usize,
    turn: Option<Turn>,
}

#[derive(Debug)]
struct Turn {
    prompt: Prompt,
    /// How much of the prompt has been read.
    read: usize,
    said: Vec<TokenId>,
    /// The model's choice for the next token, once the prompt has been read.
    next: Option<TokenId>,
    letters: Utf8Stream,
}

impl Conversation {
    /// Prepares a turn. An unfinished one is stopped first.
    pub fn ask(
        &mut self,
        model: &Model,
        map: &AreaMap,
        message: &str,
        mode: AskMode,
        silenced: &[Area],
    ) -> Result<Opening, ConversationError> {
        self.stop(model)?;
        self.session
            .set_gains(NeuronGains::silencing(map, silenced));
        match mode {
            AskMode::New => {}
            AskMode::Fresh => self.session.rewind(0),
            AskMode::Again => self.session.rewind(self.turn_start),
        }

        let mut prompt = Prompt::new(model.tokenizer(), message, self.session.position() == 0)?;
        let position = self.session.position();
        let fits = position + prompt.ids.len() + REPLY_ROOM <= CONTEXT;
        if position > 0 && (position > CONTEXT - TURN_ROOM || !fits) {
            self.session.rewind(0);
            prompt = Prompt::new(model.tokenizer(), message, true)?;
        }
        self.turn_start = self.session.position();

        let room = CONTEXT - REPLY_ROOM - self.turn_start;
        let shortened = prompt.shorten(room);
        self.turn = Some(Turn {
            prompt,
            read: 0,
            said: Vec::new(),
            next: None,
            letters: Utf8Stream::default(),
        });
        Ok(Opening {
            restarted: self.turn_start == 0,
            shortened,
        })
    }

    /// Reads or says one token. Returns `Done` once, and `None` when there is nothing to do.
    pub fn step(
        &mut self,
        model: &Model,
        map: &AreaMap,
    ) -> Result<Option<Step>, ConversationError> {
        let Some(turn) = &mut self.turn else {
            return Ok(None);
        };
        let session = &mut self.session;
        if let Some((&token, &role)) = turn
            .prompt
            .ids
            .get(turn.read)
            .zip(turn.prompt.roles.get(turn.read))
        {
            let last = turn.read + 1 == turn.prompt.ids.len();
            let visible = last || role == TokenRole::User;
            session.forward(model, token, visible)?;
            turn.read += 1;
            if !visible {
                return Ok(Some(Step::Hidden));
            }
            let (role, text) = if last {
                turn.next = best_after_repeats(session.logits(), &[]);
                turn.letters.reset();
                (FrameRole::ReplyStart, String::new())
            } else {
                let bytes = model.tokenizer().bytes(token).unwrap_or_default();
                (FrameRole::User, turn.letters.push(bytes))
            };
            let frame = Frame::capture(model, session, map, token, text, role, turn.next);
            return Ok(Some(Step::Frame(Box::new(frame))));
        }

        let token = match turn.next.filter(|&id| !ends_reply(id)) {
            None => return self.close(model, DoneReason::EndOfReply),
            _ if turn.said.len() >= REPLY_LIMIT => {
                return self.close(model, DoneReason::TokenLimit);
            }
            _ if session.position() >= CONTEXT - CLOSING_ROOM => {
                return self.close(model, DoneReason::ContextFull);
            }
            Some(token) => token,
        };
        session.forward(model, token, true)?;
        turn.said.push(token);
        turn.next = best_after_repeats(session.logits(), &turn.said);
        let bytes = model.tokenizer().bytes(token).unwrap_or_default();
        let text = turn.letters.push(bytes);
        let frame = Frame::capture(
            model,
            session,
            map,
            token,
            text,
            FrameRole::Reply,
            turn.next,
        );
        Ok(Some(Step::Frame(Box::new(frame))))
    }

    /// Ends the turn early. A message that was only partly read is forgotten. A reply is kept.
    pub fn stop(&mut self, model: &Model) -> Result<(), ConversationError> {
        match &self.turn {
            Some(turn) if turn.read < turn.prompt.ids.len() => {
                self.session.rewind(self.turn_start);
                self.turn = None;
            }
            Some(_) => {
                self.close(model, DoneReason::Stopped)?;
            }
            None => {}
        }
        Ok(())
    }

    /// Ends the reply the way the model expects, so that a follow-up reads correctly.
    fn close(
        &mut self,
        model: &Model,
        reason: DoneReason,
    ) -> Result<Option<Step>, ConversationError> {
        self.turn = None;
        self.session.forward(model, IM_END, false)?;
        for id in model.tokenizer().encode("\n")? {
            self.session.forward(model, id, false)?;
        }
        Ok(Some(Step::Done(reason)))
    }

    /// The engine, for looking at the latest token in more detail.
    pub fn session(&self) -> &Session {
        &self.session
    }
}
