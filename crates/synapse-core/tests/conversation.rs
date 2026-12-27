//! Whole turns: follow-ups, stopping, asking again and running out of room.

mod common;

use common::{MODEL, area_map};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;
#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_dedicated_worker);

use synapse_core::dims::{ALL_HEADS, ALL_NEURONS, CONTEXT};
use synapse_core::{
    Area, AreaMap, AskMode, Conversation, DoneReason, Frame, FrameRole, Opening, Step,
};

struct Chat {
    map: AreaMap,
    inner: Conversation,
}

impl Chat {
    fn new() -> Self {
        Self {
            map: area_map(),
            inner: Conversation::default(),
        }
    }

    fn open(&mut self, text: &str, mode: AskMode, silenced: &[Area]) -> Opening {
        self.inner
            .ask(&MODEL, &self.map, text, mode, silenced)
            .unwrap()
    }

    /// Runs until the turn ends, or until `limit` frames.
    fn run(&mut self, limit: usize) -> (Vec<Frame>, Option<DoneReason>) {
        let mut frames = Vec::new();
        while frames.len() < limit {
            match self.inner.step(&MODEL, &self.map).unwrap() {
                Some(Step::Hidden) => {}
                Some(Step::Frame(frame)) => frames.push(*frame),
                Some(Step::Done(reason)) => return (frames, Some(reason)),
                None => panic!("the turn ended without a reason"),
            }
        }
        (frames, None)
    }

    fn ask(&mut self, text: &str, mode: AskMode) -> Vec<Frame> {
        self.open(text, mode, &[]);
        self.run(usize::MAX).0
    }

    fn position(&self) -> usize {
        self.inner.session().position()
    }
}

fn text(frames: &[Frame], role: FrameRole) -> String {
    let frames = frames.iter().filter(|f| f.role == role);
    frames.map(|f| f.text.as_str()).collect()
}

#[test]
fn a_turn_gives_one_frame_for_each_visible_token() {
    let mut chat = Chat::new();
    let opening = chat.open("Hi 🙂", AskMode::New, &[]);
    assert_eq!((opening.restarted, opening.shortened), (true, false));
    let (frames, reason) = chat.run(usize::MAX);
    assert_eq!(reason, Some(DoneReason::EndOfReply));
    assert!(chat.inner.step(&MODEL, &chat.map).unwrap().is_none());
    assert_eq!(text(&frames, FrameRole::User), "Hi 🙂");
    assert_eq!(text(&frames, FrameRole::ReplyStart), "");
    assert!(!text(&frames, FrameRole::Reply).is_empty());
    let starts = frames.iter().filter(|f| f.role == FrameRole::ReplyStart);
    assert_eq!(starts.count(), 1);
    for frame in &frames {
        assert_eq!(frame.activations.len(), ALL_NEURONS);
        assert_eq!(frame.heads.len(), ALL_HEADS);
        let positions = usize::from(frame.position) + 1;
        assert_eq!(frame.attention.len(), ALL_HEADS * positions);
        let depths: Vec<u8> = frame.lens.iter().map(|row| row.depth).collect();
        assert_eq!(depths, [5, 10, 15, 20, 25, 28, 30]);
    }
    for pair in frames.windows(2) {
        assert!(pair[1].position > pair[0].position);
    }
}

#[test]
fn stopping_while_reading_leaves_no_trace() {
    let mut plain = Chat::new();
    plain.ask("What is 12 plus 30?", AskMode::New);
    let expected = plain.ask("And 5 more?", AskMode::New);

    let mut chat = Chat::new();
    chat.ask("What is 12 plus 30?", AskMode::New);
    let before = chat.position();
    chat.open("Tell me about whales instead", AskMode::New, &[]);
    chat.run(3);
    assert!(chat.position() > before);
    chat.inner.stop(&MODEL).unwrap();
    assert_eq!(chat.position(), before);
    assert_eq!(chat.ask("And 5 more?", AskMode::New), expected);
}

#[test]
fn stopping_during_a_reply_keeps_it_and_closes_the_turn() {
    let mut chat = Chat::new();
    chat.open("Tell me a story about a whale", AskMode::New, &[]);
    let (frames, _) = chat.run(12);
    assert_eq!(frames.last().unwrap().role, FrameRole::Reply);
    let said = chat.position();
    chat.inner.stop(&MODEL).unwrap();
    assert_eq!(chat.position(), said + 2);
    let opening = chat.open("Hi", AskMode::New, &[]);
    assert!(!opening.restarted);
}

#[test]
fn asking_again_replaces_the_latest_turn() {
    let mut chat = Chat::new();
    chat.ask("Hi", AskMode::New);
    let first = chat.ask("What is 12 plus 30?", AskMode::New);
    chat.open("What is 12 plus 30?", AskMode::Again, &[Area::Numbers]);
    let silenced = chat.run(usize::MAX).0;
    assert_ne!(silenced, first);
    let again = chat.ask("What is 12 plus 30?", AskMode::Again);
    assert_eq!(again, first, "undoing the change restores everything");
    chat.open("What is 12 plus 30?", AskMode::Fresh, &[]);
    assert!(chat.position() == 0);
}

#[test]
fn a_long_message_is_shortened_and_a_long_chat_starts_over() {
    let mut chat = Chat::new();
    let long = "whale ".repeat(600);
    let opening = chat.open(&long, AskMode::New, &[]);
    assert!(opening.shortened && opening.restarted);
    let (_, reason) = chat.run(usize::MAX);
    assert!(reason.is_some());
    assert!(chat.position() <= CONTEXT);

    // There is little room now, so a short follow-up starts over, and nothing is lost.
    let opening = chat.open("Hi", AskMode::New, &[]);
    assert!(opening.restarted && !opening.shortened);
    chat.run(usize::MAX);

    // A follow-up that only fits in an empty context starts over whole.
    let opening = chat.open(&"whale ".repeat(330), AskMode::New, &[]);
    assert!(opening.restarted && !opening.shortened, "{opening:?}");
}
