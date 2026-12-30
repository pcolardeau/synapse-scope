//! Everything the page knows and how it changes. No browser code, so it can be tested natively.

use std::sync::Arc;

use synapse_brain::{Layout, Shape};
use synapse_core::frame::decode_strength;
use synapse_core::{Area, FrameRole};
use synapse_protocol::local::{
    Again, Anatomy, Ask, Behaviour, Certainty, Checked, Compare, GuardAsk, GuardInfo, LOOKS, Lens,
    ModelInfo, Moment, Origin, Readiness, Swap, Swapped, Through, Update,
};

/// A question asked without, and then with, the maker's packed instructions: how strongly each
/// reply looked like a refusal, and what it said.
pub type BothWays = ((f32, String), (f32, String));

/// Older tokens keep their words but lose their details, because each has up to half a megabyte.
const DETAILED: usize = 700;

/// How far above its average an area must be to stand out.
pub const CLEARLY: f32 = 1.1;

/// Something for the page to ask the server.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Open(String),
    Setup(String),
    Ask(Ask),
    Compare(Compare),
    Behave(Compare),
    Scan,
    Guard(GuardAsk),
    Rethink(Again),
    Swap(Swapped),
    Through(Through),
    /// Drop the open request.
    Stop,
    /// The model is set up, so start again with it.
    Reload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Doing {
    Nothing,
    Opening,
    SettingUp,
    Answering,
    Comparing,
    Behaving,
    Scanning,
    Guarding,
    Rethinking,
    Swapping,
    Looking,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speaker {
    You,
    Model,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub serial: u64,
    pub speaker: Speaker,
    /// Places in the list of moments.
    pub tokens: Vec<usize>,
}

/// How far Ollama and the replay agree on the replies so far.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Agreement {
    pub tokens: usize,
    pub average: f32,
    pub largest: f32,
}

/// A question and the reply to it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Response {
    pub question: String,
    /// The reply's places in the list of moments.
    pub tokens: Vec<usize>,
}

/// The topic furthest above its own average, if one clearly is.
pub fn leader(levels: &[f32; 7]) -> Option<(Area, f32)> {
    let topics = Area::ALL.into_iter().zip(*levels);
    let clear = topics.filter(|&(area, level)| area != Area::General && level >= CLEARLY);
    clear.max_by(|a, b| a.1.total_cmp(&b.1))
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Scan {
    pub models: Vec<Checked>,
    pub count: u32,
    pub gone: Vec<String>,
    /// It went through to the end.
    pub whole: bool,
    pub trouble: Option<String>,
}

#[derive(Debug)]
pub struct Viewer {
    models: Vec<ModelInfo>,
    chosen: Option<String>,
    anatomy: Option<Arc<Anatomy>>,
    /// Handed to the brain once.
    layout: Option<Layout>,
    area: Arc<Vec<Area>>,
    doing: Doing,
    progress: Option<f32>,
    status: String,
    note: Option<&'static str>,

    moments: Vec<Arc<Moment>>,
    /// Each moment's area levels. They stay when an old moment loses its details.
    levels: Vec<[f32; 7]>,
    turns: Vec<Turn>,
    serial: u64,
    chat: u32,
    /// Where the latest question begins, and whether it was read to its end.
    mark: usize,
    read: bool,

    current: usize,
    playing: bool,
    beat: u64,
    calm: bool,
    head: Option<usize>,
    unit: Option<usize>,
    pub draft: String,
    /// The latest comparison, or why there is none.
    origin: Option<Result<Origin, String>>,
    /// And how it acts beside another.
    behaviour: Option<Result<Behaviour, String>>,
    /// Every installed model that was checked, how many there are, and those that went away.
    scan: Scan,
    /// How well the refusal probe works, once one has been learned.
    guard: Option<GuardInfo>,
    /// The answer forming layer by layer, for one word.
    lens: Option<Lens>,
    /// What came of asking one question with a detail swapped.
    swap: Option<Swap>,
    /// What came of asking one question several times over.
    certainty: Option<Certainty>,
    /// The same question without and with the maker's packed instructions.
    guard_source: Option<Result<BothWays, String>>,
}

impl Viewer {
    pub fn new(calm: bool, chat: u32) -> Self {
        Self {
            models: Vec::new(),
            chosen: None,
            anatomy: None,
            layout: None,
            area: Arc::default(),
            doing: Doing::Nothing,
            progress: None,
            status: "Looking for your models…".into(),
            note: None,
            moments: Vec::new(),
            levels: Vec::new(),
            turns: Vec::new(),
            serial: 0,
            chat,
            mark: 0,
            read: false,
            current: 0,
            playing: false,
            beat: 0,
            calm,
            head: None,
            unit: None,
            draft: String::new(),
            origin: None,
            behaviour: None,
            scan: Scan::default(),
            guard: None,
            guard_source: None,
            certainty: None,
            swap: None,
            lens: None,
        }
    }

    // Models

    /// Takes the list and opens the wanted model, or the first that is ready.
    pub fn list(&mut self, models: Vec<ModelInfo>, wanted: Option<&str>) -> Vec<Request> {
        let ready = |m: &&ModelInfo| m.readiness == Readiness::Ready;
        let first = models.iter().find(|m| Some(m.name.as_str()) == wanted);
        let first = first.or_else(|| models.iter().find(ready));
        let first = first.or(models.first()).cloned();
        self.models = models;
        let Some(first) = first else {
            self.status = "Ollama has no models yet. Get one with: ollama pull llama3.1:8b".into();
            return Vec::new();
        };
        self.chosen = Some(first.name.clone());
        match first.readiness {
            Readiness::Ready => {
                self.doing = Doing::Opening;
                self.status = format!("Opening {}…", first.name);
                vec![Request::Open(first.name)]
            }
            Readiness::NeedsSetup(_) => {
                self.status = format!("{} needs to be set up first.", first.name);
                Vec::new()
            }
            Readiness::Unsupported(reason) => {
                self.status = format!("{} cannot be shown: {reason}.", first.name);
                Vec::new()
            }
        }
    }

    pub fn models(&self) -> &[ModelInfo] {
        &self.models
    }

    pub fn chosen(&self) -> Option<&ModelInfo> {
        let name = self.chosen.as_ref()?;
        self.models.iter().find(|m| m.name == *name)
    }

    pub fn anatomy(&self) -> Option<&Arc<Anatomy>> {
        self.anatomy.as_ref()
    }

    pub fn take_layout(&mut self) -> Option<Layout> {
        self.layout.take()
    }

    pub fn set_up(&mut self) -> Vec<Request> {
        match self.chosen() {
            Some(model) if self.doing == Doing::Nothing => {
                let name = model.name.clone();
                self.doing = Doing::SettingUp;
                self.progress = Some(0.0);
                self.status = "Starting…".into();
                vec![Request::Setup(name)]
            }
            _ => Vec::new(),
        }
    }

    // The conversation

    pub fn status(&self) -> &str {
        &self.status
    }

    pub fn warn(&mut self, message: &str) {
        self.status = message.into();
    }

    pub fn progress(&self) -> Option<f32> {
        self.progress
    }

    pub fn busy(&self) -> bool {
        self.doing != Doing::Nothing
    }

    pub fn answering(&self) -> bool {
        self.doing == Doing::Answering
    }

    /// The model is loaded and waits for a message.
    pub fn can_ask(&self) -> bool {
        self.doing == Doing::Nothing && self.anatomy.is_some()
    }

    /// Sends what is typed, or stops the reply.
    pub fn submit(&mut self) -> Vec<Request> {
        if self.answering() {
            self.end("Stopped.".into());
            return vec![Request::Stop];
        }
        if !self.can_ask() || self.draft.trim().is_empty() {
            return Vec::new();
        }
        let text = std::mem::take(&mut self.draft);
        self.ask(text)
    }

    pub fn ask(&mut self, text: String) -> Vec<Request> {
        let Some(model) = self.chosen.clone().filter(|_| self.can_ask()) else {
            return Vec::new();
        };
        self.doing = Doing::Answering;
        self.mark = self.moments.len();
        self.read = false;
        self.note = None;
        self.status = "Reading your message…".into();
        vec![Request::Ask(Ask {
            model,
            chat: self.chat,
            text,
        })]
    }

    /// Compares the model's weights with a known release.
    pub fn compare(&mut self, against: Option<String>) -> Vec<Request> {
        let Some(model) = self.chosen.clone().filter(|_| self.can_ask()) else {
            return Vec::new();
        };
        self.doing = Doing::Comparing;
        self.origin = None;
        self.progress = Some(0.0);
        vec![Request::Compare(Compare { model, against })]
    }

    /// Asks this model and another installed one the same questions.
    pub fn behave(&mut self, against: String) -> Vec<Request> {
        let Some(model) = self.chosen.clone().filter(|_| self.can_ask()) else {
            return Vec::new();
        };
        self.doing = Doing::Behaving;
        self.behaviour = None;
        self.progress = Some(0.0);
        let against = Some(against);
        vec![Request::Behave(Compare { model, against })]
    }

    /// Before the models are known, one of them is about to be opened, and that would end a scan.
    pub fn can_check_all(&self) -> bool {
        !self.busy() && !self.models.is_empty()
    }

    /// Checks every installed model. This needs none of them to be open.
    pub fn check_all(&mut self) -> Vec<Request> {
        if !self.can_check_all() {
            return Vec::new();
        }
        self.doing = Doing::Scanning;
        self.scan = Scan::default();
        self.progress = Some(0.0);
        vec![Request::Scan]
    }

    pub fn scanning(&self) -> bool {
        self.doing == Doing::Scanning
    }

    pub fn scan(&self) -> &Scan {
        &self.scan
    }

    pub fn behaving(&self) -> bool {
        self.doing == Doing::Behaving
    }

    pub fn behaviour(&self) -> Option<&Result<Behaviour, String>> {
        self.behaviour.as_ref()
    }

    pub fn comparing(&self) -> bool {
        self.doing == Doing::Comparing
    }

    pub fn origin(&self) -> Option<&Result<Origin, String>> {
        self.origin.as_ref()
    }

    /// Looks at the word now shown through every layer.
    pub fn look_through(&mut self) -> Vec<Request> {
        let model = self.chosen.clone().filter(|_| self.can_ask());
        let at = self.moment().map(|moment| moment.position);
        let (Some(model), Some(at)) = (model, at) else {
            return Vec::new();
        };
        self.doing = Doing::Looking;
        self.progress = Some(0.0);
        self.lens = None;
        vec![Request::Through(Through { model, at })]
    }

    pub fn looking(&self) -> bool {
        self.doing == Doing::Looking
    }

    pub fn lens(&self) -> Option<&Lens> {
        self.lens.as_ref()
    }

    /// Asks one question twice over, with one detail swapped.
    pub fn swap_words(&mut self, question: String, first: String, second: String) -> Vec<Request> {
        let model = self.chosen.clone().filter(|_| self.can_ask());
        let ready = question.contains("{}")
            && !first.trim().is_empty()
            && !second.trim().is_empty()
            && first.trim() != second.trim();
        let Some(model) = model.filter(|_| ready) else {
            return Vec::new();
        };
        self.doing = Doing::Swapping;
        self.progress = Some(0.0);
        self.swap = None;
        vec![Request::Swap(Swapped {
            model,
            question,
            first,
            second,
        })]
    }

    pub fn swapping(&self) -> bool {
        self.doing == Doing::Swapping
    }

    pub fn swap(&self) -> Option<&Swap> {
        self.swap.as_ref()
    }

    /// Asks one question several times over.
    pub fn rethink(&mut self, question: String) -> Vec<Request> {
        let model = self.chosen.clone().filter(|_| self.can_ask());
        let Some(model) = model.filter(|_| !question.trim().is_empty()) else {
            return Vec::new();
        };
        self.doing = Doing::Rethinking;
        self.progress = Some(0.0);
        self.certainty = None;
        vec![Request::Rethink(Again { model, question })]
    }

    pub fn rethinking(&self) -> bool {
        self.doing == Doing::Rethinking
    }

    pub fn certainty(&self) -> Option<&Certainty> {
        self.certainty.as_ref()
    }

    /// Learns what this model's refusals look like inside it.
    pub fn learn_guard(&mut self) -> Vec<Request> {
        let Some(model) = self.chosen.clone().filter(|_| self.can_ask()) else {
            return Vec::new();
        };
        self.doing = Doing::Guarding;
        self.progress = Some(0.0);
        vec![Request::Guard(GuardAsk {
            model,
            question: None,
        })]
    }

    /// Asks one question both ways, to see where a refusal comes from.
    pub fn guard_source(&mut self, question: String) -> Vec<Request> {
        let model = self.chosen.clone().filter(|_| self.can_ask());
        let Some(model) = model.filter(|_| !question.trim().is_empty()) else {
            return Vec::new();
        };
        self.doing = Doing::Guarding;
        self.guard_source = None;
        vec![Request::Guard(GuardAsk {
            model,
            question: Some(question),
        })]
    }

    pub fn guarding(&self) -> bool {
        self.doing == Doing::Guarding
    }

    pub fn guard(&self) -> Option<&GuardInfo> {
        self.guard.as_ref()
    }

    pub fn guard_result(&self) -> Option<&Result<BothWays, String>> {
        self.guard_source.as_ref()
    }

    /// How strongly each token of the reply looks like a refusal.
    pub fn pressure(&self, tokens: &[usize]) -> Vec<f32> {
        let at = |t: &usize| self.moments.get(*t).and_then(|m| m.guard).unwrap_or(0.0);
        tokens.iter().map(at).collect()
    }

    /// Forgets the conversation.
    pub fn start_over(&mut self) {
        if self.busy() {
            return;
        }
        self.chat = self.chat.wrapping_add(1);
        self.cut(0);
        self.status = "Say something to the model.".into();
    }

    pub fn hear(&mut self, update: Update) -> Vec<Request> {
        match update {
            Update::Status(status) => {
                self.status = status;
            }
            Update::Progress(part) => self.progress = Some(part),
            Update::Anatomy {
                anatomy,
                area,
                choosy,
            } => {
                self.layout = Some(Layout {
                    shape: shape(&anatomy),
                    area: area.clone(),
                    choosy,
                });
                self.area = Arc::new(area);
                self.guard = anatomy.guard;
                self.anatomy = Some(Arc::new(anatomy));
            }
            Update::Ready => {
                let set_up = self.doing == Doing::SettingUp;
                self.doing = Doing::Nothing;
                self.progress = None;
                self.status = "Ready. Say something to the model.".into();
                if set_up {
                    return vec![Request::Reload];
                }
            }
            Update::Restarted => {
                self.cut(0);
                self.mark = 0;
                self.note = Some("The chat no longer fit in 4,096 tokens, so it started over.");
            }
            Update::Moment(moment) => self.add(moment),
            Update::Done { speed, cut } => {
                let mut status = format!("Ollama wrote {speed:.0} tokens a second.");
                if cut {
                    status += " It stopped at the 250-token limit.";
                }
                if let Some(note) = self.note.take() {
                    status = format!("{status} {note}");
                }
                self.end(status);
            }
            Update::Lens(found) => {
                self.end("Read it through every layer.".into());
                self.lens = Some(found);
            }
            Update::Swap(found) => {
                self.end("Asked it both ways.".into());
                self.swap = Some(found);
            }
            Update::Certainty(found) => {
                self.end(format!("Asked it {} times.", found.runs));
                self.certainty = Some(found);
            }
            Update::Guard(info) => {
                self.end("The refusal probe is ready.".into());
                self.guard = Some(info);
            }
            Update::GuardSource { plain, instructed } => {
                self.end("Asked both ways.".into());
                self.guard_source = Some(Ok((plain, instructed)));
            }
            Update::Failed(reason) if self.guarding() => {
                self.end("That did not work.".into());
                self.guard_source = Some(Err(reason));
            }
            Update::Origin(origin) => {
                self.end("Compared. The result is further down.".into());
                self.origin = Some(Ok(*origin));
            }
            Update::Failed(reason) if self.comparing() => {
                self.end("The comparison did not work.".into());
                self.origin = Some(Err(reason));
            }
            Update::Checked(one, count) => {
                self.scan.models.push(*one);
                self.scan.count = count;
            }
            Update::Scanned { gone } => {
                self.end("Checked every model.".into());
                self.scan.gone = gone;
                self.scan.whole = true;
            }
            Update::Failed(reason) if self.scanning() => {
                self.end("The check did not go through.".into());
                self.scan.trouble = Some(reason);
            }
            Update::Behaviour(found) => {
                self.end("Asked both. The result is on the page Altered.".into());
                self.behaviour = Some(Ok(*found));
            }
            Update::Failed(reason) if self.behaving() => {
                self.end("Asking them did not work.".into());
                self.behaviour = Some(Err(reason));
            }
            Update::Failed(reason) => self.end(format!("That did not work: {reason}.")),
        }
        Vec::new()
    }

    /// The connection to the server is gone.
    pub fn lost(&mut self, reason: &str) {
        if self.busy() {
            self.end(format!(
                "The connection to Synapse Scope was lost ({reason}). Is its window still open?"
            ));
        }
    }

    fn end(&mut self, status: String) {
        if self.answering() && !self.read {
            // The model has forgotten a message that it did not finish reading.
            self.cut(self.mark);
        }
        self.doing = Doing::Nothing;
        self.progress = None;
        self.status = status;
    }

    fn add(&mut self, moment: Moment) {
        let index = self.moments.len();
        let speaker = match moment.role {
            FrameRole::User => Some(Speaker::You),
            FrameRole::Reply => Some(Speaker::Model),
            FrameRole::ReplyStart => {
                self.read = true;
                self.status = "Replying…".into();
                None
            }
        };
        self.levels.push(self.measure(&moment));
        self.moments.push(Arc::new(moment));
        if let Some(old) = index.checked_sub(DETAILED) {
            let old = &mut self.moments[old];
            *old = Arc::new(Moment {
                activations: Vec::new(),
                heads: Vec::new(),
                attention: Vec::new(),
                looks: Vec::new(),
                ..(**old).clone()
            });
        }
        if let Some(speaker) = speaker {
            let same = |t: &&mut Turn| t.speaker == speaker && t.tokens[0] >= self.mark;
            match self.turns.last_mut().filter(same) {
                Some(turn) => turn.tokens.push(index),
                None => {
                    self.serial += 1;
                    self.turns.push(Turn {
                        serial: self.serial,
                        speaker,
                        tokens: vec![index],
                    });
                }
            }
        }
        if index == self.mark {
            self.playing = !self.calm;
            self.go(index);
        }
    }

    fn cut(&mut self, length: usize) {
        self.moments.truncate(length);
        self.levels.truncate(length);
        for turn in &mut self.turns {
            turn.tokens.retain(|&t| t < length);
        }
        self.turns.retain(|t| !t.tokens.is_empty());
        self.go(self.current);
    }

    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }

    // Playback

    pub fn moment(&self) -> Option<&Arc<Moment>> {
        self.moments.get(self.current)
    }

    pub fn moment_at(&self, index: usize) -> Option<&Arc<Moment>> {
        self.moments.get(index)
    }

    pub fn length(&self) -> usize {
        self.moments.len()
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

    fn go(&mut self, index: usize) {
        self.current = index.min(self.moments.len().saturating_sub(1));
        self.beat += 1;
    }

    pub fn jump(&mut self, index: usize) {
        self.playing = false;
        self.go(index);
    }

    pub fn step(&mut self, by: isize) {
        self.jump(self.current.saturating_add_signed(by));
    }

    pub fn toggle_play(&mut self) {
        let at_end = self.current + 1 >= self.moments.len();
        if !self.playing && at_end && !self.answering() {
            self.go(0);
        }
        self.playing = !self.playing;
        self.beat += 1;
    }

    pub fn can_advance(&self) -> bool {
        self.playing && (self.current + 1 < self.moments.len() || !self.answering())
    }

    pub fn advance(&mut self) {
        if self.current + 1 < self.moments.len() {
            self.go(self.current + 1);
        } else if !self.answering() {
            self.playing = false;
            self.beat += 1;
        }
    }

    // What the panels show

    pub fn head(&self) -> Option<usize> {
        self.head
    }

    pub fn select_head(&mut self, head: Option<usize>) {
        self.head = head;
    }

    pub fn unit(&self) -> Option<usize> {
        self.unit
    }

    pub fn select_unit(&mut self, unit: usize) {
        self.unit = Some(unit);
    }

    pub fn area_of(&self, unit: usize) -> Area {
        self.area.get(unit).copied().unwrap_or(Area::General)
    }

    pub fn activation(&self, unit: usize) -> Option<i8> {
        self.moment()?.activations.get(unit).copied()
    }

    /// How brightly each earlier token is lit by attention, and the share that goes to formatting
    /// marks, which are not shown.
    pub fn attention(&self) -> (Vec<f32>, f32) {
        let Some(moment) = self.moment() else {
            return Default::default();
        };
        let mut shares = vec![0f32; moment.position as usize + 1];
        match self.head {
            None => shares.clone_from(&moment.attention),
            Some(head) => {
                let looks = moment.looks.chunks(LOOKS).nth(head).unwrap_or_default();
                for &(position, share) in looks {
                    if let Some(own) = shares.get_mut(position as usize) {
                        *own = share;
                    }
                }
            }
        }
        let earlier = self.moments.iter().take(self.current + 1);
        let mut light: Vec<f32> = earlier
            .map(|m| match m.role {
                FrameRole::ReplyStart => 0.0,
                _ => shares.get(m.position as usize).copied().unwrap_or(0.0),
            })
            .collect();
        let (seen, total): (f32, f32) = (light.iter().sum(), shares.iter().sum());
        let largest = light.iter().take(self.current).copied().fold(0.0, f32::max);
        for l in &mut light {
            *l = if largest > 0.0 { *l / largest } else { 0.0 };
        }
        let hidden = if total > 0.0 { 1.0 - seen / total } else { 0.0 };
        (light, hidden.clamp(0.0, 1.0))
    }

    /// Each area's mean strength on this token, as a multiple of its own average.
    pub fn area_levels(&self) -> [f32; 7] {
        self.levels_at(self.current)
    }

    pub fn levels_at(&self, index: usize) -> [f32; 7] {
        self.levels.get(index).copied().unwrap_or_default()
    }

    /// The question that the current token belongs to, with its reply so far.
    pub fn response(&self) -> Option<Response> {
        let asked = |t: &Turn| t.speaker == Speaker::You && t.tokens[0] <= self.current;
        let at = self.turns.iter().rposition(asked)?;
        let words = self.turns[at]
            .tokens
            .iter()
            .map(|&t| &*self.moments[t].text);
        let reply = self
            .turns
            .get(at + 1)
            .filter(|t| t.speaker == Speaker::Model);
        Some(Response {
            question: words.collect::<String>().trim().into(),
            tokens: reply.map(|t| t.tokens.clone()).unwrap_or_default(),
        })
    }

    /// The share of some tokens on which each area led. On the rest, none stood out.
    pub fn led(&self, tokens: &[usize]) -> [f32; 7] {
        let mut shares = [0f32; 7];
        for &token in tokens {
            if let Some((area, _)) = leader(&self.levels_at(token)) {
                shares[area as usize] += 1.0 / tokens.len() as f32;
            }
        }
        shares
    }

    fn measure(&self, moment: &Moment) -> [f32; 7] {
        let (mut sums, mut counts) = ([0f32; 7], [0f32; 7]);
        let Some(anatomy) = &self.anatomy else {
            return sums;
        };
        for (&stored, &area) in moment.activations.iter().zip(&*self.area) {
            sums[area as usize] += decode_strength(stored);
            counts[area as usize] += 1.0;
        }
        std::array::from_fn(|a| sums[a] / counts[a].max(1.0) / anatomy.base[a].max(1e-6))
    }

    /// The units furthest above their own usual level on this token.
    pub fn strongest(&self, count: usize) -> Vec<(usize, i8)> {
        let mut best: Vec<(usize, i8)> = Vec::with_capacity(count + 1);
        for (index, &stored) in self
            .moment()
            .iter()
            .flat_map(|m| &m.activations)
            .enumerate()
        {
            let size = stored.unsigned_abs();
            if size == 0 || best.len() == count && best[count - 1].1.unsigned_abs() >= size {
                continue;
            }
            let at = best.partition_point(|b| b.1.unsigned_abs() >= size);
            best.insert(at, (index, stored));
            best.truncate(count);
        }
        best
    }

    /// The tokens in this conversation on which a unit was strongest.
    pub fn fires_on(&self, unit: usize) -> Vec<String> {
        let shown = self
            .moments
            .iter()
            .filter(|m| m.role != FrameRole::ReplyStart);
        let mut found: Vec<(u8, &str)> = shown
            .filter_map(|m| {
                let stored = *m.activations.get(unit)?;
                (decode_strength(stored) > 2.0).then_some((stored.unsigned_abs(), m.text.as_str()))
            })
            .collect();
        found.sort_by_key(|&(size, _)| std::cmp::Reverse(size));
        found.iter().take(6).map(|(_, t)| t.to_string()).collect()
    }

    /// The token that came after the current one, if it is known.
    pub fn next_word(&self) -> Option<&str> {
        let next = self.moments.get(self.current + 1)?;
        (next.role == FrameRole::Reply).then_some(next.text.as_str())
    }

    pub fn agreement(&self) -> Agreement {
        let gaps = self.moments.iter().filter_map(|m| m.chance);
        let gaps = gaps.map(|(ollama, replay)| (ollama - replay).abs());
        let mut found = Agreement::default();
        for gap in gaps {
            found.tokens += 1;
            found.average += gap;
            found.largest = found.largest.max(gap);
        }
        found.average /= found.tokens.max(1) as f32;
        found
    }
}

pub fn shape(anatomy: &Anatomy) -> Shape {
    Shape {
        layers: anatomy.layers as usize,
        units: anatomy.units as usize,
        heads: anatomy.heads as usize,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_protocol::local::Unit;

    fn info(name: &str, readiness: Readiness) -> ModelInfo {
        ModelInfo {
            name: name.into(),
            parameters: "8.0B".into(),
            quantization: "Q4_K_M".into(),
            readiness,
        }
    }

    fn anatomy() -> Update {
        Update::Anatomy {
            anatomy: Anatomy {
                name: "b".into(),
                layers: 1,
                unit: Unit::Neuron,
                units: 3,
                heads: 2,
                attends: vec![true],
                base: [0.5; 7],
                score: (24, 24),
                newer: false,
                system: None,
                guard: None,
                relatives: Vec::new(),
            },
            area: vec![Area::Code, Area::Places, Area::General],
            choosy: vec![1, 2, 3],
        }
    }

    fn moment(text: &str, role: FrameRole, position: u32) -> Update {
        let mut attention = vec![0.0; position as usize + 1];
        attention[0] = 0.75;
        attention[position as usize] += 0.25;
        let mut looks = vec![(0, 0.0); 2 * LOOKS];
        looks[LOOKS] = (position, 1.0);
        Update::Moment(Moment {
            text: text.into(),
            role,
            position,
            chance: (role == FrameRole::Reply).then_some((0.9, 0.8)),
            guard: Some(0.3),
            next: Vec::new(),
            next_from_ollama: false,
            activations: vec![127, -50, 0],
            heads: vec![85; 2],
            attention,
            looks,
        })
    }

    /// A page with model "b" open.
    fn opened() -> Viewer {
        let mut viewer = Viewer::new(false, 1);
        let models = vec![
            info("a", Readiness::NeedsSetup(5)),
            info("b", Readiness::Ready),
        ];
        assert_eq!(viewer.list(models, None), [Request::Open("b".into())]);
        assert!(!viewer.can_ask());
        viewer.hear(anatomy());
        viewer.hear(Update::Ready);
        assert!(viewer.can_ask());
        viewer
    }

    #[test]
    fn a_question_is_read_and_answered() {
        let mut viewer = opened();
        viewer.draft = "hi".into();
        assert!(matches!(viewer.submit()[..], [Request::Ask(_)]));
        assert!(viewer.ask("again".into()).is_empty());
        viewer.hear(moment("hi", FrameRole::User, 2));
        viewer.hear(moment("", FrameRole::ReplyStart, 5));
        viewer.hear(moment("Hello", FrameRole::Reply, 6));
        viewer.hear(Update::Done {
            speed: 40.0,
            cut: false,
        });
        assert!(viewer.can_ask());
        assert_eq!(viewer.turns().len(), 2);
        assert_eq!(viewer.strongest(5), [(0, 127), (1, -50)]);
        let agreement = viewer.agreement();
        assert_eq!(agreement.tokens, 1);
        assert!((agreement.largest - 0.1).abs() < 1e-6);
        // Position 0 is a formatting mark, so its share is hidden.
        viewer.jump(2);
        let (light, hidden) = viewer.attention();
        assert_eq!((light.len(), hidden), (3, 0.75));
        viewer.select_head(Some(1));
        assert_eq!(viewer.attention().1, 0.0);
        // The response is there from the question on.
        viewer.jump(0);
        let response = viewer.response().unwrap();
        assert_eq!((&*response.question, &*response.tokens), ("hi", &[2][..]));
        assert_eq!(leader(&viewer.levels_at(2)).unwrap().0, Area::Code);
        assert_eq!(viewer.led(&response.tokens)[Area::Code as usize], 1.0);
        assert_eq!(leader(&[1.0; 7]), None);
        // A second question starts new turns, and has no reply yet.
        viewer.ask("more".into());
        viewer.hear(moment("more", FrameRole::User, 9));
        assert_eq!(viewer.turns().len(), 3);
        assert!(viewer.response().unwrap().tokens.is_empty());
    }

    #[test]
    fn stopping_early_leaves_nothing_behind() {
        let mut viewer = opened();
        viewer.ask("hi".into());
        viewer.hear(moment("hi", FrameRole::User, 2));
        assert_eq!(viewer.submit(), [Request::Stop]);
        assert_eq!((viewer.length(), viewer.turns().len()), (0, 0));
        assert!(viewer.can_ask());
        // Stopping during the reply keeps what was said.
        viewer.ask("hi".into());
        viewer.hear(moment("hi", FrameRole::User, 2));
        viewer.hear(moment("", FrameRole::ReplyStart, 5));
        viewer.submit();
        assert_eq!(viewer.length(), 2);
        viewer.start_over();
        assert_eq!(viewer.length(), 0);
    }

    #[test]
    fn setting_up_shows_progress_and_reloads() {
        let mut viewer = Viewer::new(false, 1);
        let models = vec![info("a", Readiness::NeedsSetup(5))];
        assert!(viewer.list(models, None).is_empty());
        assert_eq!(viewer.set_up(), [Request::Setup("a".into())]);
        assert!(viewer.set_up().is_empty());
        viewer.hear(Update::Progress(0.5));
        assert_eq!(viewer.progress(), Some(0.5));
        assert_eq!(viewer.hear(Update::Ready), [Request::Reload]);
        viewer.set_up();
        viewer.hear(Update::Failed("no space".into()));
        assert!(viewer.status().contains("no space") && !viewer.busy());
    }

    #[test]
    fn a_comparison_ends_with_a_result_or_a_reason() {
        let mut viewer = opened();
        let asked = viewer.compare(Some("a".into()));
        assert!(matches!(&asked[..], [Request::Compare(c)] if c.model == "b"));
        // One thing at a time.
        assert!(viewer.compare(None).is_empty() && viewer.ask("hi".into()).is_empty());
        viewer.hear(Update::Progress(0.5));
        viewer.hear(Update::Origin(Box::default()));
        assert!(viewer.can_ask() && viewer.origin().unwrap().is_ok());
        viewer.compare(None);
        assert!(viewer.origin().is_none());
        viewer.hear(Update::Failed("offline".into()));
        assert_eq!(viewer.origin(), Some(&Err("offline".into())));
        assert!(viewer.can_ask());
    }

    #[test]
    fn a_scan_that_stops_is_not_taken_for_a_whole_one() {
        // A scan that starts before the page opens its model would be dropped.
        assert!(Viewer::new(false, 1).check_all().is_empty());
        let mut viewer = opened();
        assert_eq!(viewer.check_all(), [Request::Scan]);
        assert!(viewer.scanning() && viewer.check_all().is_empty());
        let one = Checked::failed("a", "gone".into());
        viewer.hear(Update::Checked(Box::new(one.clone()), 2));
        viewer.hear(Update::Failed("offline".into()));
        assert!(!viewer.scan().whole && viewer.scan().models == [one]);
        viewer.check_all();
        viewer.hear(Update::Scanned { gone: Vec::new() });
        assert!(viewer.scan().whole && viewer.can_ask());
    }

    #[test]
    fn two_models_are_asked_one_thing_at_a_time() {
        let mut viewer = opened();
        let asked = viewer.behave("a".into());
        assert!(matches!(&asked[..], [Request::Behave(c)] if c.against.as_deref() == Some("a")));
        assert!(viewer.behaving() && viewer.compare(None).is_empty());
        viewer.hear(Update::Failed("offline".into()));
        assert_eq!(viewer.behaviour(), Some(&Err("offline".into())));
        assert!(viewer.can_ask());
    }

    #[test]
    fn a_refusal_probe_is_learned_and_then_used() {
        let mut viewer = opened();
        assert!(viewer.guard().is_none());
        assert!(matches!(&viewer.learn_guard()[..], [Request::Guard(g)] if g.question.is_none()));
        assert!(viewer.guarding() && viewer.ask("hi".into()).is_empty());
        let info = GuardInfo {
            score: (6, 6),
            declined: 9,
            works: true,
        };
        viewer.hear(Update::Guard(info));
        assert_eq!(viewer.guard(), Some(&info));
        // An empty question asks nothing.
        assert!(viewer.guard_source("  ".into()).is_empty());
        assert!(matches!(
            &viewer.guard_source("why".into())[..],
            [Request::Guard(g)] if g.question.as_deref() == Some("why")
        ));
        viewer.hear(Update::GuardSource {
            plain: (0.2, "Sure".into()),
            instructed: (0.9, "I can't".into()),
        });
        assert!(viewer.guard_result().unwrap().is_ok());
        assert!(viewer.can_ask());
    }

    #[test]
    fn every_control_works_with_nothing_to_show() {
        let mut viewer = Viewer::new(true, 1);
        assert!(viewer.list(Vec::new(), Some("x")).is_empty());
        assert!(viewer.submit().is_empty() && viewer.set_up().is_empty());
        viewer.toggle_play();
        viewer.advance();
        viewer.step(-1);
        viewer.step(5);
        viewer.start_over();
        assert!(viewer.compare(None).is_empty() && viewer.learn_guard().is_empty());
        viewer.select_unit(9);
        assert!(viewer.strongest(5).is_empty() && viewer.fires_on(9).is_empty());
        assert_eq!(viewer.attention(), (Vec::new(), 0.0));
        assert_eq!(viewer.area_levels(), [0.0; 7]);
        assert!(viewer.response().is_none());
        assert_eq!(viewer.led(&[]), [0.0; 7]);
        viewer.lost("gone");
    }

    #[test]
    fn old_tokens_lose_their_details_but_not_their_words() {
        let mut viewer = opened();
        viewer.ask("hi".into());
        viewer.hear(moment("", FrameRole::ReplyStart, 0));
        for i in 1..=DETAILED as u32 {
            viewer.hear(moment("w", FrameRole::Reply, i));
        }
        assert!(viewer.moment_at(0).unwrap().activations.is_empty());
        assert!(!viewer.moment_at(1).unwrap().activations.is_empty());
        assert_eq!(viewer.levels_at(0), viewer.levels_at(1));
        assert_eq!(viewer.moment_at(1).unwrap().text, "w");
    }
}
