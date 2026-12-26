//! Wraps a message in the format the model was trained on.

use crate::tokenizer::{IM_END, IM_START, TokenId, Tokenizer, TokenizerError};

const SYSTEM: &str = "system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenRole {
    /// Formatting the person did not write.
    Template,
    User,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Prompt {
    pub ids: Vec<TokenId>,
    /// One for each id.
    pub roles: Vec<TokenRole>,
}

impl Prompt {
    /// The tokens for one turn, ending where the model's reply begins.
    /// The first turn of a conversation also carries the system message.
    pub fn new(tokenizer: &Tokenizer, message: &str, first: bool) -> Result<Self, TokenizerError> {
        // Each segment is encoded on its own, so nothing merges across a boundary.
        let newline = tokenizer.encode("\n")?;
        let mut prompt = Self::default();
        if first {
            prompt.add(&[IM_START], TokenRole::Template);
            prompt.add(&tokenizer.encode(SYSTEM)?, TokenRole::Template);
            prompt.add(&[IM_END], TokenRole::Template);
            prompt.add(&newline, TokenRole::Template);
        }
        prompt.add(&[IM_START], TokenRole::Template);
        prompt.add(&tokenizer.encode("user\n")?, TokenRole::Template);
        prompt.add(&tokenizer.encode(message)?, TokenRole::User);
        prompt.add(&[IM_END], TokenRole::Template);
        prompt.add(&newline, TokenRole::Template);
        prompt.add(&[IM_START], TokenRole::Template);
        prompt.add(&tokenizer.encode("assistant\n")?, TokenRole::Template);
        Ok(prompt)
    }

    fn add(&mut self, ids: &[TokenId], role: TokenRole) {
        self.ids.extend(ids);
        self.roles.resize(self.ids.len(), role);
    }
}
