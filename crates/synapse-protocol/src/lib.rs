//! Messages between the page and the worker.
//!
//! Milestone 0 holds only a handshake. Section 7.1 of SPEC.md replaces it in milestone 3.

use serde::{Deserialize, Serialize};

/// Page to worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Command {
    Ping { nonce: u32 },
}

/// Worker to page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Event {
    /// The worker is listening. Anything sent before this may be lost.
    Started,
    Pong {
        nonce: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_round_trip() {
        let command = Command::Ping { nonce: 7 };
        let text = serde_json::to_string(&command).unwrap();
        assert_eq!(serde_json::from_str::<Command>(&text).unwrap(), command);
        for event in [Event::Started, Event::Pong { nonce: 7 }] {
            let text = serde_json::to_string(&event).unwrap();
            assert_eq!(serde_json::from_str::<Event>(&text).unwrap(), event);
        }
    }
}
