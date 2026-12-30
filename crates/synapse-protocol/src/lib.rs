//! Messages between the page and the program that serves it.

pub mod intake;
pub mod local;
pub mod scan;
pub mod verdict;
pub mod words;

#[derive(Debug, thiserror::Error)]
pub enum PacketError {
    #[error("the message is not valid: {0}")]
    Json(#[from] serde_json::Error),
    #[error("the message is not in the expected form")]
    Shape,
}
