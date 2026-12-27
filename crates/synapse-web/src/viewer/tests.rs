use synapse_core::dims::{ALL_HEADS, ALL_NEURONS};

use super::*;

fn map() -> Arc<AreaMap> {
    static MAP: std::sync::LazyLock<Arc<AreaMap>> = std::sync::LazyLock::new(|| {
        Arc::new(AreaMap::from_json(include_str!("../../../../assets/area-map.json")).unwrap())
    });
    MAP.clone()
}

fn frame(role: FrameRole, position: u16, text: &str) -> Frame {
    Frame {
        token: 1,
        text: text.into(),
        role,
        position,
        activations: vec![0; ALL_NEURONS],
        heads: vec![0; ALL_HEADS],
        attention: vec![1; ALL_HEADS * (usize::from(position) + 1)],
        lens: Vec::new(),
        drivers: None,
    }
}

fn recording() -> Vec<Frame> {
    let mut frames = vec![
        frame(FrameRole::User, 24, "Hi"),
        frame(FrameRole::User, 25, " there"),
        frame(FrameRole::ReplyStart, 30, ""),
    ];
    frames.extend((31..41).map(|p| frame(FrameRole::Reply, p, " word")));
    frames
}

fn viewer() -> Viewer {
    let mut viewer = Viewer::new(map(), false, true);
    viewer.show_recording(recording());
    viewer
}

/// With the model loaded.
fn live() -> Viewer {
    let mut viewer = viewer();
    assert_eq!(viewer.load_model(), [Effect::LoadModel]);
    assert_eq!(viewer.hear(Event::Ready), []);
    viewer
}

fn request(effects: &[Effect]) -> u32 {
    match effects {
        [Effect::Send(Command::Ask { request, .. })] => *request,
        other => panic!("expected one question, got {other:?}"),
    }
}

impl Viewer {
    fn started(&mut self, request: u32, restarted: bool) {
        self.hear(Event::Started {
            request,
            restarted,
            shortened: false,
        });
    }

    fn frames(&mut self, request: u32, frames: impl IntoIterator<Item = Frame>) {
        for frame in frames {
            let frame = Box::new(frame);
            self.hear(Event::Frame { request, frame });
        }
    }

    fn done(&mut self, request: u32, reason: DoneReason) {
        self.hear(Event::Done { request, reason });
    }

    fn conversation(&self) -> Vec<(Speaker, String)> {
        let text = |turn: &Turn| {
            let tokens = turn.tokens.iter();
            tokens.map(|t| self.frames[t.index].text.as_str()).collect()
        };
        self.turns.iter().map(|t| (t.speaker, text(t))).collect()
    }

    fn whole_turn(&mut self, question: &str, answer: &str, restarted: bool) {
        let effects = self.ask(question.into());
        let id = request(&effects);
        self.started(id, restarted);
        let at = if restarted { 24 } else { 60 };
        self.frames(
            id,
            [
                frame(FrameRole::User, at, question),
                frame(FrameRole::ReplyStart, at + 5, ""),
                frame(FrameRole::Reply, at + 6, answer),
            ],
        );
        self.done(id, DoneReason::EndOfReply);
    }
}

// Regression 1
#[test]
fn stopping_while_a_follow_up_is_read_leaves_no_orphans() {
    let mut v = live();
    v.whole_turn("One", "first", true);
    let before = v.conversation();
    let id = request(&v.ask("Two three".into()));
    v.started(id, false);
    v.frames(id, [frame(FrameRole::User, 60, "Two")]);
    assert_eq!(v.length(), 4);
    assert_eq!(v.stop(), [Effect::Send(Command::Stop { request: id })]);
    assert!(v.busy(), "until the worker confirms");
    v.done(id, DoneReason::Stopped);
    assert!(!v.busy());
    assert_eq!(v.conversation(), before);
    assert_eq!(v.length(), 3);
    assert!(v.frame().is_some());
    v.whole_turn("Four", "second", false);
    assert_eq!(v.conversation().len(), 4);
}

// Regression 2
#[test]
fn every_control_works_with_nothing_to_show() {
    let mut v = Viewer::new(map(), false, true);
    v.step(-1);
    v.step(1);
    v.jump(5);
    v.toggle_play();
    v.advance();
    v.select_head(Some(3));
    let neuron = NeuronId::new(0, 0).unwrap();
    assert_eq!(v.select_neuron(neuron), []);
    assert_eq!(v.activation(neuron), None);
    assert_eq!(v.attention(), Attention::default());
    assert_eq!(v.area_levels(&[1.0; 7]), [0.0; 7]);
    assert!(v.strongest(5).is_empty() && v.fires_on(neuron).is_empty());
    assert!(v.ask_again().is_empty() && v.submit().is_empty() && v.stop().is_empty());
    assert!(v.frame().is_none());

    // The same in the moment between sending and the first token.
    let mut v = live();
    request(&v.ask("Hi".into()));
    assert_eq!(v.length(), 0);
    v.step(-1);
    v.jump(3);
    v.toggle_play();
    v.select_neuron(neuron);
    assert!(v.frame().is_none());
}

// Regression 4
#[test]
fn silencing_during_a_reply_does_not_relabel_it() {
    let mut v = live();
    let effects = v.ask("Hi".into());
    let id = request(&effects);
    v.started(id, true);
    v.toggle_silence(Area::Code);
    v.frames(
        id,
        [
            frame(FrameRole::ReplyStart, 30, ""),
            frame(FrameRole::Reply, 31, "plain"),
        ],
    );
    v.done(id, DoneReason::EndOfReply);
    assert_eq!(v.status(), RUNNING);

    let effects = v.ask_again();
    let [Effect::Send(Command::Ask { silenced, mode, .. })] = effects.as_slice() else {
        panic!("{effects:?}");
    };
    assert_eq!(
        (silenced.as_slice(), *mode),
        ([Area::Code].as_slice(), AskMode::Again)
    );
    let id = request(&effects);
    v.started(id, true);
    v.frames(
        id,
        [
            frame(FrameRole::ReplyStart, 30, ""),
            frame(FrameRole::Reply, 31, "changed"),
        ],
    );
    v.toggle_silence(Area::Code);
    v.done(id, DoneReason::EndOfReply);
    assert_eq!(v.status(), "Running with Code silenced.");
    let before = v.before().unwrap();
    assert_eq!((before.reply.as_str(), before.silenced.len()), ("plain", 0));
    assert_eq!(v.conversation(), [(Speaker::Model, "changed".into())]);
}

// Regression 6
#[test]
fn stop_works_while_the_model_is_downloading() {
    let mut v = viewer();
    v.draft = "Hello".into();
    assert_eq!(v.submit(), [Effect::LoadModel]);
    assert!(v.busy() && v.draft.is_empty());
    v.hear(Event::Progress {
        received: 5_000_000,
        total: 98_362_432,
    });
    assert_eq!(v.status(), "Loading the model: 5 of 98 MB");
    assert_eq!(v.submit(), []);
    assert!(!v.busy());
    assert_eq!(v.draft, "Hello", "the message is not lost");
    // The download finishes, and nothing is asked.
    assert_eq!(v.hear(Event::Ready), []);
    assert_eq!(v.length(), 13, "the recording is still there");
}

// Regression 7
#[test]
fn a_failed_download_says_so_and_keeps_the_message() {
    let mut v = viewer();
    v.draft = "Hello".into();
    v.submit();
    v.hear(Event::Failed {
        request: None,
        message: "a model file could not be reached".into(),
    });
    assert!(v.status().contains("could not be reached"));
    assert_eq!(v.draft, "Hello");
    assert!(!v.busy());
    // Trying again loads again, and then asks.
    assert_eq!(v.submit(), [Effect::LoadModel]);
    let effects = v.hear(Event::Ready);
    assert!(matches!(&effects[..], [Effect::Send(Command::Ask { text, .. })] if text == "Hello"));

    // Something typed in the meantime is not overwritten.
    let mut v = viewer();
    v.draft = "One".into();
    v.submit();
    v.draft = "Two".into();
    v.crashed("its files did not load");
    assert_eq!(v.draft, "Two");
}

// Regression 8
#[test]
fn a_shortened_message_is_reported() {
    let mut v = live();
    let id = request(&v.ask("very long".into()));
    v.hear(Event::Started {
        request: id,
        restarted: true,
        shortened: true,
    });
    v.frames(id, [frame(FrameRole::ReplyStart, 380, "")]);
    v.done(id, DoneReason::EndOfReply);
    assert!(v.status().contains("too long"), "{}", v.status());
}

#[test]
fn events_from_an_old_request_are_ignored() {
    let mut v = live();
    let old = request(&v.ask("One".into()));
    v.started(old, true);
    v.done(old, DoneReason::Stopped);
    let new = request(&v.ask("Two".into()));
    assert_ne!(old, new);
    v.frames(old, [frame(FrameRole::User, 24, "One")]);
    v.done(old, DoneReason::EndOfReply);
    v.hear(Event::Failed {
        request: Some(old),
        message: "late".into(),
    });
    assert_eq!(v.length(), 0);
    assert!(v.busy());
}

#[test]
fn a_crash_ends_the_turn_and_the_next_question_reloads() {
    let mut v = live();
    let id = request(&v.ask("Hi".into()));
    v.started(id, true);
    v.frames(
        id,
        [
            frame(FrameRole::ReplyStart, 30, ""),
            frame(FrameRole::Reply, 31, "half"),
        ],
    );
    v.crashed("out of memory");
    assert!(!v.busy() && v.status().contains("out of memory"));
    assert_eq!(v.conversation(), [(Speaker::Model, "half".into())]);
    assert_eq!(v.ask("Again".into()), [Effect::LoadModel]);
    let id = request(&v.hear(Event::Ready));
    v.started(id, true);
    assert_eq!(v.length(), 0, "the new worker remembers nothing");
}

#[test]
fn a_restart_clears_the_page_and_says_why() {
    let mut v = live();
    v.whole_turn("One", "first", true);
    v.whole_turn("Two", "second", true);
    assert_eq!(
        v.conversation(),
        [
            (Speaker::You, "Two".into()),
            (Speaker::Model, "second".into())
        ]
    );
    assert!(v.status().contains("started over"), "{}", v.status());
}

#[test]
fn playback_runs_to_the_end_and_waits_for_a_reply() {
    let mut v = viewer();
    assert!(v.playing() && v.current() == 0);
    while v.can_advance() {
        v.advance();
    }
    assert!(!v.playing());
    assert_eq!(v.current(), v.length() - 1);
    v.toggle_play();
    assert!(v.playing() && v.current() == 0, "starts from the top");

    let mut v = live();
    let id = request(&v.ask("Hi".into()));
    v.started(id, true);
    v.frames(id, [frame(FrameRole::User, 24, "Hi")]);
    assert!(v.playing() && !v.can_advance(), "waits for the model");
    v.frames(id, [frame(FrameRole::ReplyStart, 30, "")]);
    assert!(v.can_advance());
}

#[test]
fn a_calm_page_does_not_start_playing() {
    let mut v = Viewer::new(map(), true, true);
    v.show_recording(recording());
    assert!(!v.playing());
    assert_eq!(v.current(), 8);
    v.load_model();
    v.hear(Event::Ready);
    let id = request(&v.ask("Hi".into()));
    v.started(id, true);
    v.frames(id, [frame(FrameRole::User, 24, "Hi")]);
    assert!(!v.playing());
}

#[test]
fn without_simd_the_recording_plays_and_the_message_stays() {
    let mut v = Viewer::new(map(), false, false);
    v.show_recording(recording());
    v.draft = "Hi".into();
    assert_eq!(v.submit(), []);
    assert_eq!(v.draft, "Hi");
    assert!(!v.busy() && v.playing());
    assert!(v.status().contains("SIMD"));
}

#[test]
fn attention_counts_hidden_tokens_and_one_head() {
    let mut v = Viewer::new(map(), false, true);
    let mut second = frame(FrameRole::User, 3, "b");
    // Head 0 looks only at position 2, which is the first word. Head 1 only at position 0.
    second.attention = vec![0; ALL_HEADS * 4];
    second.attention[2] = 200;
    second.attention[4] = 100;
    v.show_recording(vec![frame(FrameRole::User, 2, "a"), second]);
    v.jump(1);
    assert!((v.attention().hidden - 1.0 / 3.0).abs() < 1e-6);
    v.select_head(Some(0));
    let attention = v.attention();
    assert_eq!((attention.brightness[0], attention.hidden), (1.0, 0.0));
    v.select_head(Some(1));
    assert_eq!(v.attention().hidden, 1.0);
}

#[test]
fn a_late_answer_about_another_neuron_is_ignored() {
    let mut v = live();
    let (a, b) = (NeuronId::new(1, 2).unwrap(), NeuronId::new(3, 4).unwrap());
    assert_eq!(v.select_neuron(a).len(), 1);
    v.select_neuron(b);
    let answer = |neuron| Event::Pushes {
        neuron,
        toward: vec![],
        away: vec![],
    };
    v.hear(answer(a));
    assert!(v.pushes().is_none());
    v.hear(answer(b));
    assert_eq!(v.pushes().unwrap().neuron, b);
}
