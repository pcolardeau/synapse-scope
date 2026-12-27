//! Messages between the page and the worker.
//!
//! A message travels as a [`Packet`]: a little JSON, and the large arrays beside it as raw bytes.
//! The browser hands those over without copying them.

use serde::{Deserialize, Serialize};
use synapse_core::{Area, AreaMap, AskMode, DoneReason, Frame, NeuronId};

pub mod local;
mod transfer;
pub use transfer::{from_js, to_js};

/// Page to worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Command {
    /// Download the model from this folder, given as a full address.
    Load {
        base_url: String,
        map: AreaMap,
    },
    Ask {
        request: u32,
        text: String,
        silenced: Vec<Area>,
        mode: AskMode,
    },
    Stop {
        request: u32,
    },
    Pushes {
        neuron: NeuronId,
    },
}

/// Worker to page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Event {
    /// The worker is listening. Anything sent before this may be lost.
    Listening,
    Progress {
        received: u64,
        total: u64,
    },
    /// All bytes are here. Checking them takes a moment.
    Checking,
    Ready,
    Started {
        request: u32,
        /// The model no longer remembers earlier messages.
        restarted: bool,
        /// The end of the message did not fit.
        shortened: bool,
    },
    Frame {
        request: u32,
        frame: Box<Frame>,
    },
    Done {
        request: u32,
        reason: DoneReason,
    },
    Pushes {
        neuron: NeuronId,
        /// What it does when its activation is positive.
        toward: Vec<String>,
        away: Vec<String>,
    },
    Failed {
        /// Empty if loading failed.
        request: Option<u32>,
        message: String,
    },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Packet {
    pub json: String,
    pub buffers: Vec<Vec<u8>>,
}

#[derive(Debug, thiserror::Error)]
pub enum PacketError {
    #[error("the message is not valid: {0}")]
    Json(#[from] serde_json::Error),
    #[error("the message is not in the expected form")]
    Shape,
}

/// Moves its large arrays in and out, so that they are not written as JSON.
trait Bulky: Serialize + for<'a> Deserialize<'a> {
    fn take(&mut self) -> Vec<Vec<u8>>;
    fn put(&mut self, buffers: Vec<Vec<u8>>) -> Result<(), PacketError>;

    fn pack(mut self) -> Result<Packet, PacketError> {
        let buffers = self.take();
        let json = serde_json::to_string(&self)?;
        Ok(Packet { json, buffers })
    }

    fn unpack(packet: Packet) -> Result<Self, PacketError> {
        let mut message: Self = serde_json::from_str(&packet.json)?;
        message.put(packet.buffers)?;
        Ok(message)
    }
}

impl Bulky for Command {
    fn take(&mut self) -> Vec<Vec<u8>> {
        let Self::Load { map, .. } = self else {
            return Vec::new();
        };
        let areas = std::mem::take(&mut map.area);
        vec![
            areas.into_iter().map(|a| a as u8).collect(),
            std::mem::take(&mut map.choosy),
            floats_to_bytes(&std::mem::take(&mut map.usual)),
            floats_to_bytes(&std::mem::take(&mut map.head_usual)),
        ]
    }

    fn put(&mut self, buffers: Vec<Vec<u8>>) -> Result<(), PacketError> {
        if let Self::Load { map, .. } = self {
            let [area, choosy, usual, head_usual] =
                buffers.try_into().map_err(|_| PacketError::Shape)?;
            let area = area.iter().map(|&a| Area::ALL.get(usize::from(a)).copied());
            map.area = area.collect::<Option<_>>().ok_or(PacketError::Shape)?;
            map.choosy = choosy;
            map.usual = bytes_to_floats(&usual);
            map.head_usual = bytes_to_floats(&head_usual);
        }
        Ok(())
    }
}

impl Bulky for Event {
    fn take(&mut self) -> Vec<Vec<u8>> {
        let Self::Frame { frame, .. } = self else {
            return Vec::new();
        };
        let activations = std::mem::take(&mut frame.activations);
        vec![
            activations.into_iter().map(i8::cast_unsigned).collect(),
            std::mem::take(&mut frame.heads),
            std::mem::take(&mut frame.attention),
        ]
    }

    fn put(&mut self, buffers: Vec<Vec<u8>>) -> Result<(), PacketError> {
        if let Self::Frame { frame, .. } = self {
            let [activations, heads, attention] =
                buffers.try_into().map_err(|_| PacketError::Shape)?;
            frame.activations = activations.into_iter().map(u8::cast_signed).collect();
            frame.heads = heads;
            frame.attention = attention;
        }
        Ok(())
    }
}

fn floats_to_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_to_floats(bytes: &[u8]) -> Vec<f32> {
    let (words, _) = bytes.as_chunks::<4>();
    words.iter().map(|&w| f32::from_le_bytes(w)).collect()
}

macro_rules! packable {
    ($type:ty) => {
        impl $type {
            pub fn pack(self) -> Result<Packet, PacketError> {
                Bulky::pack(self)
            }

            pub fn unpack(packet: Packet) -> Result<Self, PacketError> {
                Bulky::unpack(packet)
            }
        }
    };
}
packable!(Command);
packable!(Event);

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_core::FrameRole;
    use synapse_core::attribution::{Drivers, Shares};
    use synapse_core::frame::LensRow;

    fn neuron() -> NeuronId {
        NeuronId::new(29, 1535).unwrap()
    }

    #[test]
    fn every_command_round_trips() {
        let map = AreaMap {
            area: Area::ALL.to_vec(),
            choosy: vec![0, 127, 255],
            usual: vec![0.1, 1e-4, f32::MAX],
            head_usual: vec![2.5],
        };
        for command in [
            Command::Load {
                base_url: "https://example.org/model/".into(),
                map,
            },
            Command::Ask {
                request: 3,
                text: "é 🙂 \"quoted\"\n".into(),
                silenced: vec![Area::Code, Area::BodyAndNature],
                mode: AskMode::Again,
            },
            Command::Stop { request: u32::MAX },
            Command::Pushes { neuron: neuron() },
        ] {
            let packet = command.clone().pack().unwrap();
            assert_eq!(Command::unpack(packet).unwrap(), command);
        }
    }

    #[test]
    fn every_event_round_trips() {
        let shares = Shares {
            total: 1.5,
            embedding: -0.1,
            attention: vec![0.25],
            mlp: vec![1e-9],
            areas: [0.5; 7],
            neurons: vec![(neuron(), -3.25)],
            colored: (vec![0, 46_079], vec![127, -127]),
        };
        let frame = Frame {
            token: 7,
            text: "a".into(),
            role: FrameRole::ReplyStart,
            position: 1,
            activations: vec![-127, 0, 127],
            heads: vec![0, 255],
            attention: vec![1, 2, 3, 4],
            lens: vec![LensRow {
                depth: 30,
                text: " b".into(),
                probability: 0.123_456_79,
            }],
            drivers: Some(Drivers {
                target: 2,
                target_text: "c".into(),
                runner_up_text: "d".into(),
                over_average: shares.clone(),
                over_runner_up: shares,
            }),
        };
        let reasons = [
            DoneReason::EndOfReply,
            DoneReason::TokenLimit,
            DoneReason::ContextFull,
            DoneReason::Stopped,
        ];
        let mut events = vec![
            Event::Listening,
            Event::Progress {
                received: 5,
                total: 98_362_432,
            },
            Event::Checking,
            Event::Ready,
            Event::Started {
                request: 1,
                restarted: true,
                shortened: false,
            },
            Event::Frame {
                request: 1,
                frame: Box::new(frame),
            },
            Event::Pushes {
                neuron: neuron(),
                toward: vec!["x".into()],
                away: vec![],
            },
            Event::Failed {
                request: None,
                message: "no".into(),
            },
        ];
        events.extend(reasons.map(|reason| Event::Done { request: 1, reason }));
        for event in events {
            let packet = event.clone().pack().unwrap();
            if matches!(event, Event::Frame { .. }) {
                assert!(packet.json.contains(r#""activations":[]"#));
            }
            assert_eq!(Event::unpack(packet).unwrap(), event);
        }
    }

    #[test]
    fn a_damaged_message_is_an_error() {
        let garbage = Packet {
            json: "{".into(),
            buffers: vec![],
        };
        assert!(matches!(Event::unpack(garbage), Err(PacketError::Json(_))));
        // A neuron that does not exist must not get through either.
        let json = r#"{"Pushes":{"neuron":{"layer":30,"neuron":0}}}"#.into();
        let packet = Packet {
            json,
            buffers: vec![],
        };
        assert!(matches!(Command::unpack(packet), Err(PacketError::Json(_))));
    }
}
