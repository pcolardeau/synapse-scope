//! Everything the page knows and how it changes. No browser code, so it can be tested natively.
//!
//! Actions return [`Effect`]s for the caller to carry out.

use std::sync::Arc;

use synapse_core::attribution::Shares;
use synapse_core::frame::decode_strength;
use synapse_core::{Area, AreaMap, AskMode, DoneReason, Frame, FrameRole, NeuronId};
use synapse_protocol::{Command, Event};

const WATCHING: &str = "You're watching a recording. Send a message to run the model live in your browser (one 98 MB download).";
const RUNNING: &str = "The model is running in your browser.";
const NO_SIMD: &str = "This browser can't run the model, because it lacks WebAssembly SIMD. The recording still plays.";

#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    /// Start the worker if there is none, and have it load the model.
    LoadModel,
    Send(Command),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speaker {
    You,
    Model,
}

/// A token in the conversation. The serial number is never used twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Token {
    pub serial: u64,
    /// Its place in the list of frames.
    pub index: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub serial: u64,
    pub speaker: Speaker,
    pub tokens: Vec<Token>,
    /// Finished, so the next token starts a new turn.
    closed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelState {
    Absent,
    Loading { received: u64, total: u64 },
    Checking,
    Ready,
}

#[derive(Debug, Clone, PartialEq)]
struct Question {
    text: String,
    again: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum Activity {
    Idle,
    /// Waiting for the model to load before asking.
    Waiting(Question),
    /// The model is reading or replying.
    Answering,
}

/// A finished reply, and what was silenced when it was asked for.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Answer {
    pub reply: String,
    pub silenced: Vec<Area>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Pushes {
    pub neuron: NeuronId,
    pub toward: Vec<String>,
    pub away: Vec<String>,
}

/// How the current token divides its attention.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Attention {
    /// For each frame, relative to the frame that gets the most.
    pub brightness: Vec<f32>,
    /// The share that goes to formatting tokens, which are not shown.
    pub hidden: f32,
}

/// What the drivers panel compares the word with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Against {
    Average,
    RunnerUp,
}

#[derive(Debug)]
pub struct Viewer {
    pub map: Arc<AreaMap>,
    frames: Vec<Arc<Frame>>,
    turns: Vec<Turn>,
    serial: u64,

    current: usize,
    playing: bool,
    /// Counts every change of the current token, and every start and stop.
    beat: u64,
    /// The person prefers less motion.
    calm: bool,

    head: Option<usize>,
    neuron: Option<NeuronId>,
    pushes: Option<Pushes>,
    against: Against,
    /// The brain shows what pushed the next word, not what is active.
    showing_pushes: bool,

    /// Whether the frames are the opening recording.
    recorded: bool,
    can_run: bool,
    model: ModelState,
    activity: Activity,
    request: u32,
    /// Where the latest question's frames begin.
    mark: usize,
    /// What is typed but not sent.
    pub draft: String,
    status: String,
    /// Something to add to the status when the reply is done.
    note: Option<&'static str>,

    silenced: Vec<Area>,
    /// What was silenced when the latest question was sent.
    asked_with: Vec<Area>,
    last_question: Option<String>,
    last_answer: Answer,
    /// The answer being replaced by asking again.
    replaced: Option<Answer>,
    /// The previous answer, shown for comparison.
    before: Option<Answer>,
}

impl Viewer {
    pub fn new(map: Arc<AreaMap>, calm: bool, can_run: bool) -> Self {
        Self {
            map,
            frames: Vec::new(),
            turns: Vec::new(),
            serial: 0,
            current: 0,
            playing: false,
            beat: 0,
            calm,
            head: None,
            neuron: None,
            pushes: None,
            against: Against::Average,
            showing_pushes: false,
            recorded: false,
            can_run,
            model: ModelState::Absent,
            activity: Activity::Idle,
            request: 0,
            mark: 0,
            draft: String::new(),
            status: if can_run { WATCHING } else { NO_SIMD }.into(),
            note: None,
            silenced: Vec::new(),
            asked_with: Vec::new(),
            last_question: None,
            last_answer: Answer::default(),
            replaced: None,
            before: None,
        }
    }

    /// Shows the opening recording, unless a conversation has already started.
    pub fn show_recording(&mut self, frames: Vec<Frame>) {
        if !self.frames.is_empty() || self.last_question.is_some() {
            return;
        }
        for frame in frames {
            self.add(frame);
        }
        self.recorded = true;
        self.playing = !self.calm;
        // Without motion, start where there is something to see.
        self.go(if self.calm { 8 } else { 0 });
    }

    pub fn recording_failed(&mut self, reason: &str) {
        if self.frames.is_empty() && self.activity == Activity::Idle {
            self.status = format!(
                "The recording did not load ({reason}). You can still send a message to run the model."
            );
        }
    }

    pub fn warn(&mut self, message: &str) {
        self.status = message.into();
    }

    // Playback

    pub fn frame(&self) -> Option<&Arc<Frame>> {
        self.frames.get(self.current)
    }

    pub fn frame_at(&self, index: usize) -> Option<&Arc<Frame>> {
        self.frames.get(index)
    }

    pub fn length(&self) -> usize {
        self.frames.len()
    }

    pub fn current(&self) -> usize {
        self.current
    }

    pub fn beat(&self) -> u64 {
        self.beat
    }

    pub fn playing(&self) -> bool {
        self.playing
    }

    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }

    /// Shows a token and carries on playing if it was.
    fn go(&mut self, index: usize) {
        self.current = index.min(self.frames.len().saturating_sub(1));
        self.beat += 1;
    }

    /// Shows a token and pauses there.
    pub fn jump(&mut self, index: usize) {
        self.playing = false;
        self.go(index);
    }

    pub fn step(&mut self, by: isize) {
        self.jump(self.current.saturating_add_signed(by));
    }

    pub fn toggle_play(&mut self) {
        let at_end = self.current + 1 >= self.frames.len();
        if !self.playing && at_end && !self.busy() {
            self.go(0);
        }
        self.playing = !self.playing;
        self.beat += 1;
    }

    /// Whether [`Self::advance`] would do something.
    pub fn can_advance(&self) -> bool {
        self.playing && (self.current + 1 < self.frames.len() || !self.busy())
    }

    /// The current token has been shown for long enough.
    pub fn advance(&mut self) {
        if self.current + 1 < self.frames.len() {
            self.go(self.current + 1);
        } else if !self.busy() {
            self.playing = false;
            self.beat += 1;
        }
    }

    fn add(&mut self, frame: Frame) {
        let index = self.frames.len();
        self.serial += 1;
        let speaker = match frame.role {
            FrameRole::User => Some(Speaker::You),
            FrameRole::Reply => Some(Speaker::Model),
            FrameRole::ReplyStart => None,
        };
        self.frames.push(Arc::new(frame));
        let Some(speaker) = speaker else { return };
        let token = Token {
            serial: self.serial,
            index,
        };
        match self.turns.last_mut() {
            Some(turn) if turn.speaker == speaker && !turn.closed => turn.tokens.push(token),
            _ => self.turns.push(Turn {
                serial: self.serial,
                speaker,
                tokens: vec![token],
                closed: false,
            }),
        }
    }

    /// Removes every frame from `length` on.
    fn cut(&mut self, length: usize) {
        self.frames.truncate(length);
        for turn in &mut self.turns {
            turn.tokens.retain(|t| t.index < length);
        }
        self.turns.retain(|t| !t.tokens.is_empty());
        self.go(self.current);
    }

    // What the panels show

    pub fn head(&self) -> Option<usize> {
        self.head
    }

    pub fn select_head(&mut self, head: Option<usize>) {
        self.head = head;
    }

    pub fn attention(&self) -> Attention {
        let Some(frame) = self.frame() else {
            return Attention::default();
        };
        let positions = usize::from(frame.position) + 1;
        let mut weights = vec![0f32; positions];
        for (head, row) in frame.attention.chunks_exact(positions).enumerate() {
            if self.head.is_none_or(|h| h == head) {
                for (sum, &w) in weights.iter_mut().zip(row) {
                    *sum += f32::from(w);
                }
            }
        }
        let visible = self.frames.iter().enumerate().map(|(i, f)| {
            let shown = i <= self.current && f.role != FrameRole::ReplyStart;
            let weight = weights.get(usize::from(f.position)).copied();
            weight.filter(|_| shown).unwrap_or(0.0)
        });
        let mut brightness: Vec<f32> = visible.collect();
        let (seen, total): (f32, f32) = (brightness.iter().sum(), weights.iter().sum());
        let others = brightness.iter().take(self.current);
        let largest = others.copied().fold(0.0, f32::max);
        for b in &mut brightness {
            *b = if largest > 0.0 { *b / largest } else { 0.0 };
        }
        Attention {
            brightness,
            hidden: if total > 0.0 { 1.0 - seen / total } else { 0.0 },
        }
    }

    /// Each area's mean strength on this token, as a multiple of `base`, its own average.
    pub fn area_levels(&self, base: &[f32; 7]) -> [f32; 7] {
        let mut levels = [0f32; 7];
        let Some(frame) = self.frame() else {
            return levels;
        };
        let mut counts = [0f32; 7];
        for (&stored, &area) in frame.activations.iter().zip(&self.map.area) {
            levels[area as usize] += decode_strength(stored);
            counts[area as usize] += 1.0;
        }
        for ((level, count), base) in levels.iter_mut().zip(counts).zip(base) {
            *level /= count.max(1.0) * base;
        }
        levels
    }

    /// The neurons furthest above their own usual level on this token, with stored strengths.
    pub fn strongest(&self, count: usize) -> Vec<(NeuronId, i8)> {
        let Some(frame) = self.frame() else {
            return Vec::new();
        };
        let mut best: Vec<(NeuronId, i8)> = Vec::with_capacity(count + 1);
        for (index, &stored) in frame.activations.iter().enumerate() {
            let size = stored.unsigned_abs();
            if best.len() == count && best.last().is_none_or(|b| size <= b.1.unsigned_abs()) {
                continue;
            }
            let Some(id) = NeuronId::from_index(index) else {
                break;
            };
            let at = best.partition_point(|b| b.1.unsigned_abs() >= size);
            best.insert(at, (id, stored));
            best.truncate(count);
        }
        best
    }

    pub fn neuron(&self) -> Option<NeuronId> {
        self.neuron
    }

    pub fn area_of(&self, neuron: NeuronId) -> Area {
        let area = self.map.area.get(neuron.index());
        area.copied().unwrap_or(Area::General)
    }

    pub fn activation(&self, neuron: NeuronId) -> Option<i8> {
        self.frame()?.activations.get(neuron.index()).copied()
    }

    /// The tokens in this conversation on which a neuron was strongest.
    pub fn fires_on(&self, neuron: NeuronId) -> Vec<String> {
        let frames = self
            .frames
            .iter()
            .filter(|f| f.role != FrameRole::ReplyStart);
        let mut found: Vec<(u8, &str)> = frames
            .filter_map(|f| {
                let stored = *f.activations.get(neuron.index())?;
                (decode_strength(stored) > 2.0).then_some((stored.unsigned_abs(), f.text.as_str()))
            })
            .collect();
        found.sort_by_key(|&(size, _)| std::cmp::Reverse(size));
        found.iter().take(6).map(|(_, t)| t.to_string()).collect()
    }

    pub fn pushes(&self) -> Option<&Pushes> {
        self.pushes.as_ref()
    }

    pub fn select_neuron(&mut self, neuron: NeuronId) -> Vec<Effect> {
        if self.neuron != Some(neuron) {
            self.neuron = Some(neuron);
            self.pushes = None;
        }
        self.request_pushes()
    }

    fn request_pushes(&self) -> Vec<Effect> {
        match self.neuron {
            Some(neuron) if self.model == ModelState::Ready && self.pushes.is_none() => {
                vec![Effect::Send(Command::Pushes { neuron })]
            }
            _ => Vec::new(),
        }
    }

    pub fn against(&self) -> Against {
        self.against
    }

    pub fn compare_against(&mut self, against: Against) {
        self.against = against;
        self.beat += 1;
    }

    pub fn showing_pushes(&self) -> bool {
        self.showing_pushes
    }

    pub fn toggle_pushes(&mut self) {
        self.showing_pushes = !self.showing_pushes;
        self.beat += 1;
    }

    /// What drove the word after the current token, against the chosen contrast.
    pub fn shares(&self) -> Option<&Shares> {
        let drivers = self.frame()?.drivers.as_ref()?;
        Some(match self.against {
            Against::Average => &drivers.over_average,
            Against::RunnerUp => &drivers.over_runner_up,
        })
    }

    // The conversation

    pub fn status(&self) -> &str {
        &self.status
    }

    pub fn model(&self) -> ModelState {
        self.model
    }

    pub fn can_run(&self) -> bool {
        self.can_run
    }

    pub fn busy(&self) -> bool {
        self.activity != Activity::Idle
    }

    pub fn silenced(&self) -> &[Area] {
        &self.silenced
    }

    pub fn can_ask_again(&self) -> bool {
        self.last_question.is_some() && !self.busy()
    }

    /// The answer that asking again replaced.
    pub fn before(&self) -> Option<&Answer> {
        self.before.as_ref()
    }

    pub fn toggle_silence(&mut self, area: Area) {
        if area == Area::General {
            return;
        }
        match self.silenced.iter().position(|&a| a == area) {
            Some(at) => {
                self.silenced.remove(at);
            }
            None => self.silenced.push(area),
        }
        self.silenced.sort_by_key(|&a| a as usize);
        if !self.busy() {
            self.status = match self.last_question {
                Some(_) => "Ask again, or send something new, to hear the change.",
                None => "Send a message to hear the change.",
            }
            .into();
        }
    }

    pub fn load_model(&mut self) -> Vec<Effect> {
        if !self.can_run {
            self.status = NO_SIMD.into();
            return Vec::new();
        }
        if self.model != ModelState::Absent {
            return Vec::new();
        }
        self.model = ModelState::Loading {
            received: 0,
            total: 0,
        };
        self.status = "Loading the model…".into();
        vec![Effect::LoadModel]
    }

    /// Sends what is typed, or stops the model if it is busy.
    pub fn submit(&mut self) -> Vec<Effect> {
        if self.busy() {
            return self.stop();
        }
        let text = self.draft.clone();
        if text.trim().is_empty() {
            return Vec::new();
        }
        if self.can_run {
            self.draft.clear();
        }
        self.ask(text)
    }

    pub fn ask(&mut self, text: String) -> Vec<Effect> {
        self.start(Question { text, again: false })
    }

    pub fn ask_again(&mut self) -> Vec<Effect> {
        match self.last_question.clone() {
            Some(text) => self.start(Question { text, again: true }),
            None => Vec::new(),
        }
    }

    fn start(&mut self, question: Question) -> Vec<Effect> {
        if self.busy() {
            return Vec::new();
        }
        if self.model == ModelState::Ready {
            return self.send(question);
        }
        let effects = self.load_model();
        if self.can_run {
            self.activity = Activity::Waiting(question);
        }
        effects
    }

    fn send(&mut self, Question { text, again }: Question) -> Vec<Effect> {
        self.before = None;
        self.note = None;
        if again {
            self.replaced = Some(std::mem::take(&mut self.last_answer));
            self.cut(self.mark);
        }
        if std::mem::take(&mut self.recorded) {
            self.cut(0);
        }
        self.mark = self.frames.len();
        self.request += 1;
        self.activity = Activity::Answering;
        self.last_question = Some(text.clone());
        self.asked_with = self.silenced.clone();
        self.status = "Thinking…".into();
        vec![Effect::Send(Command::Ask {
            request: self.request,
            text,
            silenced: self.silenced.clone(),
            mode: if again { AskMode::Again } else { AskMode::New },
        })]
    }

    pub fn stop(&mut self) -> Vec<Effect> {
        match std::mem::replace(&mut self.activity, Activity::Idle) {
            Activity::Idle => Vec::new(),
            // The download carries on, so the next message starts sooner.
            Activity::Waiting(question) => {
                self.keep(question);
                Vec::new()
            }
            Activity::Answering => {
                self.activity = Activity::Answering;
                let request = self.request;
                vec![Effect::Send(Command::Stop { request })]
            }
        }
    }

    /// Puts an unsent message back in the box.
    fn keep(&mut self, question: Question) {
        if self.draft.is_empty() && !question.again {
            self.draft = question.text;
        }
    }

    pub fn hear(&mut self, event: Event) -> Vec<Effect> {
        match event {
            Event::Listening => {}
            Event::Progress { received, total } => {
                self.model = ModelState::Loading { received, total };
                self.status = format!(
                    "Loading the model: {} of {} MB",
                    received / 1_000_000,
                    total / 1_000_000
                );
            }
            Event::Checking => {
                self.model = ModelState::Checking;
                self.status = "Checking the model…".into();
            }
            Event::Ready => return self.ready(),
            Event::Started {
                request,
                restarted,
                shortened,
            } if request == self.request => {
                if shortened {
                    self.note = Some("Your message was too long, so the end of it was left out.");
                } else if restarted && self.mark > 0 {
                    self.note = Some(
                        "The model started over, because the conversation no longer fit in its memory.",
                    );
                }
                if restarted {
                    self.cut(0);
                    self.mark = 0;
                }
            }
            Event::Frame { request, frame } if request == self.request => {
                self.add(*frame);
                if self.frames.len() == self.mark + 1 {
                    self.playing = !self.calm;
                    self.go(self.mark);
                }
            }
            Event::Done { request, reason } if request == self.request => {
                match reason {
                    DoneReason::TokenLimit => {
                        self.note = Some("It stopped at the 120-token limit.");
                    }
                    DoneReason::ContextFull => {
                        self.note = Some("It stopped because its memory is full.");
                    }
                    DoneReason::EndOfReply | DoneReason::Stopped => {}
                }
                self.finish();
            }
            Event::Pushes {
                neuron,
                toward,
                away,
            } => {
                if self.neuron == Some(neuron) {
                    self.pushes = Some(Pushes {
                        neuron,
                        toward,
                        away,
                    });
                }
            }
            Event::Failed {
                request: None,
                message,
            } => self.loading_failed(&message),
            Event::Failed {
                request: Some(request),
                message,
            } if request == self.request => {
                self.finish();
                self.status = format!("The model stopped: {message}.");
            }
            // An answer to a question that is no longer open.
            Event::Started { .. }
            | Event::Frame { .. }
            | Event::Done { .. }
            | Event::Failed { .. } => {}
        }
        Vec::new()
    }

    fn ready(&mut self) -> Vec<Effect> {
        self.model = ModelState::Ready;
        self.status = RUNNING.into();
        let mut effects = self.request_pushes();
        if let Activity::Waiting(question) = std::mem::replace(&mut self.activity, Activity::Idle) {
            effects.extend(self.send(question));
        }
        effects
    }

    fn loading_failed(&mut self, message: &str) {
        self.model = ModelState::Absent;
        self.status = format!("The model did not load ({message}). Send again to retry.");
        if let Activity::Waiting(question) = std::mem::replace(&mut self.activity, Activity::Idle) {
            self.keep(question);
        }
    }

    /// The worker is gone, and its memory of the conversation with it.
    pub fn crashed(&mut self, message: &str) {
        match self.activity {
            Activity::Answering => self.finish(),
            _ if self.model != ModelState::Ready => return self.loading_failed(message),
            _ => {}
        }
        self.model = ModelState::Absent;
        self.status = format!("The model stopped working ({message}). Send again to restart it.");
    }

    fn finish(&mut self) {
        let replying = |f: &Arc<Frame>| f.role == FrameRole::ReplyStart;
        let new = self.frames.get(self.mark..).unwrap_or_default();
        let reply = new.iter().filter(|f| f.role == FrameRole::Reply);
        self.last_answer = Answer {
            reply: reply.map(|f| f.text.as_str()).collect(),
            silenced: self.asked_with.clone(),
        };
        if !new.iter().any(replying) {
            // Stopped before the message was read. The model has forgotten it, so the page does too.
            self.cut(self.mark);
        }
        self.activity = Activity::Idle;
        if let Some(turn) = self.turns.last_mut() {
            turn.closed = true;
        }
        self.before = self.replaced.take();
        self.status = match self.asked_with.as_slice() {
            [] => RUNNING.into(),
            areas => format!("Running with {} silenced.", area_names(areas)),
        };
        if let Some(note) = self.note.take() {
            self.status = format!("{} {note}", self.status);
        }
    }
}

pub fn area_names(areas: &[Area]) -> String {
    let names: Vec<&str> = areas.iter().map(|a| a.name()).collect();
    names.join(", ")
}

#[cfg(test)]
mod tests;
