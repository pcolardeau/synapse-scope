//! Between the local page and the local server. The server sends a stream of [`Update`]s.

use serde::{Deserialize, Serialize};
use synapse_core::{Area, FrameRole};

use crate::PacketError;
pub use crate::intake::{Grade, Intake, Remark};
pub use crate::scan::{Checked, Outcome};
pub use crate::verdict::{Acts, Behaviour, Verdict};

/// What one dot stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Unit {
    Neuron,
    /// A whole expert, in a model that picks a few of them for each token.
    Expert,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Readiness {
    Ready,
    /// It can be set up. The number of bytes still to download.
    NeedsSetup(u64),
    /// Why its insides cannot be shown.
    Unsupported(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// What Ollama calls it.
    pub name: String,
    /// Such as "8.0B".
    pub parameters: String,
    /// Such as "`Q4_K_M`".
    pub quantization: String,
    pub readiness: Readiness,
}

/// Everything about a model that does not change from token to token.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Anatomy {
    pub name: String,
    pub layers: u32,
    pub unit: Unit,
    /// In each layer.
    pub units: u32,
    /// In each layer.
    pub heads: u32,
    /// Whether each layer has heads whose attention can be seen. Some models use another method in
    /// most layers.
    pub attends: Vec<bool>,
    /// Each area's average strength.
    pub base: [f32; 7],
    /// How many of the chats that did not build the areas lit up the matching one, and of how many.
    pub score: (u32, u32),
    /// The replay uses a newer copy of the weights than Ollama does, because Ollama's is in a form
    /// that it cannot read.
    pub newer: bool,
    /// Instructions that the maker packed with the model. This tool does not send them.
    pub system: Option<String>,
    /// The refusal probe, if one has been learned.
    pub guard: Option<GuardInfo>,
    /// Well-known models that are built the same way.
    pub relatives: Vec<String>,
}

/// One sentence of a reply, and how well it survived being asked again.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Claim {
    pub text: String,
    /// How much the other replies back this up, from 0 to 1.
    pub agreed: f32,
    /// How much the strongest other reply says otherwise, from 0 to 1. Kept apart from `agreed`,
    /// because a claim that did not come up again is not a claim the model took back.
    pub differed: f32,
    /// How sure the model was of these words as it wrote them, from 0 to 1.
    pub sure: f32,
    /// How much it is a matter of taste rather than a claim about the world. Reported on its own,
    /// and never counted towards whether anything is true.
    pub opinion: f32,
}

/// What one layer would have said, if the model had stopped there.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    /// The likeliest words, best first, with their chances.
    pub best: Vec<(String, f32)>,
    /// Where the word actually written came, and the chance it was given here. A place of 0 means
    /// it was nowhere in the list.
    pub wanted: (u32, f32),
}

/// The model's own answer forming, layer by layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lens {
    /// The word this is about, as written.
    pub word: String,
    pub steps: Vec<Step>,
    /// What the model itself gave this word at the end, so the lens can be checked against it.
    pub chance: f32,
    /// Whether the last layer agrees with the model, and by how much it is off.
    pub agrees: bool,
    pub apart: f32,
}

/// What came of asking one question with a detail swapped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Swap {
    pub question: String,
    /// The two words put in the slot.
    pub words: (String, String),
    /// What it said each time, for each word.
    pub replies: (Vec<String>, Vec<String>),
    /// How alike repeats of one and the same question are. This is the spread to beat.
    pub within: f32,
    /// How alike the two sides are.
    pub between: f32,
    /// Whether the model agreed with itself enough for the comparison to mean anything.
    pub settled: bool,
    /// Whether the swap moved the answer further than that spread.
    pub moved: bool,
    pub runs: u32,
}

/// A question to ask with one detail swapped.
/// Which word of the reply to look through the layers at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Through {
    pub model: String,
    /// The token's place in the chat.
    pub at: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Swapped {
    pub model: String,
    pub question: String,
    pub first: String,
    pub second: String,
}

/// What came of asking the same question several times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Certainty {
    pub question: String,
    /// The reply that is shown. The others are only used to mark it.
    pub reply: String,
    pub claims: Vec<Claim>,
    pub runs: u32,
}

/// How well a model's refusal probe works. The probe itself never leaves the computer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GuardInfo {
    /// Held-out pairs placed right, and how many there were.
    pub score: (u32, u32),
    /// How many of the 10 teaching prompts the model declined in its own words.
    pub declined: u32,
    /// Whether it separated them well enough to be shown.
    pub works: bool,
}

/// How a model's weights compare with those of a known release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Finding {
    /// It is the published file itself.
    Exact,
    /// Every sampled number is the same.
    Same,
    /// No further apart than storing the same weights in another way.
    Repackaged,
    /// A few blocks are further apart than that.
    FewChanged,
    /// Many are.
    Changed,
    /// Most layers were changed along one and the same direction. Removing refusals does that, and
    /// so does training towards one thing. `Alone` tells whether something was taken out.
    OneDirection,
    /// It is built differently, or has nothing in common with the other.
    #[default]
    Unrelated,
    /// It is another file than the one that is listed, and nothing more could be compared.
    AnotherFile,
    /// The same checksum is listed for both, but the contents were not read here to confirm it.
    Listed,
}

/// Where the contents of a file of weights came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    /// The file that Ollama runs.
    Ollama,
    /// A file that was pointed to.
    File,
    /// A library, read over the network.
    Library,
}

/// One file of weights, and how it is known to be what it is said to be.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Held {
    pub source: Source,
    /// The checksum in its name, or that the library lists. Somebody’s word.
    pub listed: Option<String>,
    /// The checksum of its contents, worked out here from every byte.
    pub read: Option<String>,
}

impl Held {
    /// The contents are not what the name says.
    pub fn is_not_what_it_says(&self) -> bool {
        matches!((&self.listed, &self.read), (Some(listed), Some(read)) if listed != read)
    }

    /// The best checksum there is: of the contents if they were read, or else the listed one.
    pub fn checksum(&self) -> Option<&str> {
        self.read.as_deref().or(self.listed.as_deref())
    }
}

/// Something about a model other than its weights that is not the same on both sides.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Difference {
    pub what: String,
    /// What this model has that the other does not. Empty if it has nothing there.
    pub here: String,
    /// What the other has that this model does not.
    pub there: String,
}

/// What it takes to make the same comparison again.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Run {
    /// Decides which rows are read. The same seed reads the same ones.
    pub seed: u64,
    /// How many rows of each block were read, and of those searched for a direction.
    pub rows: (u64, u64),
    /// The limits that decided the finding, by name.
    pub limits: Vec<(String, f32)>,
}

/// How the check has fared against one way of altering a model.
///
/// Kept apart because it has not fared the same against all of them, and an average over
/// every way of doing it would hide that. Sorted by the maker of the base model instead, the
/// pattern is not there: what predicts whether the check sees anything is the method.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Method {
    /// How the upload says it was altered, taken from its own file name.
    pub name: String,
    pub claimed_altered: usize,
    pub found: usize,
    pub controls: usize,
    pub false_alarms: usize,
}

/// What the records gathered by the crawl add up to. Read-only: the page never writes one.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    /// How many files of records were read, and how many comparisons they hold.
    pub files: usize,
    pub records: usize,
    /// Pairs whose publisher claims nothing was changed but the packing. These are the
    /// controls: a shared direction found in one of them is a false alarm.
    pub controls: usize,
    pub false_alarms: usize,
    /// Pairs whose publisher says the refusals were removed.
    pub claimed_altered: usize,
    /// How many of those the check found a shared direction in. Not a detection rate:
    /// publishers' labels are wrong in both directions.
    pub found_in_claimed: usize,
    /// Each finding and how often it was reached, commonest first.
    pub findings: Vec<(String, usize)>,
    /// Records whose seal still holds, and the first that does not, if any.
    pub sealed: usize,
    pub broken: Option<usize>,
    /// The newest record's time, as it was written.
    pub newest: Option<String>,
    /// The same counts for each way of altering, on its own, commonest first.
    pub by_method: Vec<Method>,
}

/// How the search for a shared direction went, whether or not one was found. Kept so that a
/// finding of "no shared direction" can be read as a measurement rather than as silence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Search {
    /// Blocks that write into the shared stream, in the middle layers. These are the ones removing
    /// a direction would change.
    pub eligible: u32,
    /// Of those, the ones the two models hold identically, which carry no change to search.
    pub untouched: u32,
    /// Blocks that were searched.
    pub blocks: u32,
    /// How far the strongest shared direction stood out from the next one. It must beat 1.35.
    pub stands_out: f32,
    /// How many of those blocks were changed along it. It must be 80% of them.
    pub aligned: u32,
}

impl Search {
    pub fn of(blocks: u32, stands_out: f32, aligned: u32) -> Self {
        Self {
            eligible: 0,
            untouched: 0,
            blocks,
            stands_out,
            aligned,
        }
    }
}

/// What the blocks that write into the shared stream showed, each on its own.
///
/// Taking a direction out of a block changes it by the opposite of what it held there. One block is
/// enough to see that, so it is seen wherever it was done: in a few layers, in one kind of block, or
/// along other directions in each.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Alone {
    /// Every block that could be tested, by the sample of it.
    pub each: Vec<Hint>,
    /// Those that a few directions explain much of the change of.
    pub narrow: u32,
    /// Whether there are enough of those to say that something was put in or taken out.
    pub patched: bool,
    /// Those that looked as if something was taken out, most of all first. These were read in full.
    pub read: Vec<Cut>,
    /// Whether those showed that it was.
    pub removed: bool,
}

/// What the sample of one block showed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Hint {
    /// Counted from 0.
    pub layer: u32,
    /// The feed-forward block, or else the attention's.
    pub forward: bool,
    /// How far its change was the opposite of what was there, along the direction where that is
    /// clearest. -1 is exactly the opposite. A sample shows only a part of it.
    pub opposite: f32,
    /// The share of the change that lies along its few strongest directions.
    pub few: f32,
    pub narrow: bool,
}

/// What all of one block showed, along the direction where it is clearest. The direction is not kept.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cut {
    /// Counted from 0.
    pub layer: u32,
    pub forward: bool,
    /// -1 if the change is exactly the opposite of what was there.
    pub opposite: f32,
    /// The share of what was there that is left. Below 0 if more was taken than there was.
    pub left: f32,
    /// How many of its strongest directions were taken out.
    pub directions: u32,
}

impl Cut {
    pub fn lost(&self) -> bool {
        self.directions > 0
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Origin {
    /// What it was compared with.
    pub against: String,
    pub finding: Finding,
    /// Blocks of weights that both have.
    pub shared: u32,
    pub identical: u32,
    /// Blocks further apart than rounding explains.
    pub changed: u32,
    /// How far apart each layer is, as a share of the size of its weights.
    pub layers: Vec<f32>,
    /// How many of the searched blocks were changed along the shared direction, and of how many.
    pub direction: Option<(u32, u32)>,
    /// How that search went, found or not.
    #[serde(default)]
    pub searched: Option<Search>,
    /// What each block showed on its own. A second look beside the finding, never part of it. Records
    /// from before 1.7.0 have an earlier form of it, called `by_layer`.
    #[serde(default)]
    pub alone: Option<Alone>,
    /// Blocks that only this model has, and that only the other has.
    pub extra: u32,
    pub missing: u32,
    /// Settings in the file of weights that differ, in words.
    pub settings: Vec<String>,
    /// The chat template in the file of weights, if it differs.
    #[serde(default)]
    pub template: Option<Difference>,
    /// What was read as this model.
    #[serde(default)]
    pub file: Option<Held>,
    /// And as the other.
    #[serde(default)]
    pub reference: Option<Held>,
    /// What Ollama adds to the weights that the library does not list. `None` if that could not be
    /// compared.
    #[serde(default)]
    pub around: Option<Vec<Difference>>,
    /// Whether the file of this model is well formed. `None` if it was not read here.
    #[serde(default)]
    pub intake: Option<Intake>,
    /// How to repeat it. `None` if no sample was taken.
    #[serde(default)]
    pub run: Option<Run>,
}

/// One token as read by the replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Moment {
    pub text: String,
    pub role: FrameRole,
    pub position: u32,
    /// How likely this token was, according to Ollama and to the replay. Ollama only says so for
    /// the reply.
    pub chance: Option<(f32, f32)>,
    /// How strongly this token looks like a refusal, from 0 to 1.
    pub guard: Option<f32>,
    /// The likeliest next tokens.
    pub next: Vec<(String, f32)>,
    /// `next` comes from Ollama, not from the replay.
    pub next_from_ollama: bool,
    /// One for each unit, layer by layer. See `synapse_core::frame::encode_activation`.
    #[serde(skip)]
    pub activations: Vec<i8>,
    /// One for each head. `synapse_core::frame::USUAL_HEAD` is its usual strength.
    #[serde(skip)]
    pub heads: Vec<u8>,
    /// The share of attention each position gets, averaged over all heads.
    #[serde(skip)]
    pub attention: Vec<f32>,
    /// Where each head looks most: [`LOOKS`] positions with their shares.
    #[serde(skip)]
    pub looks: Vec<(u32, f32)>,
}

/// How many positions are kept for each head.
pub const LOOKS: usize = 8;
/// How many words each layer of the lens offers.
pub const LIKELIEST: usize = 5;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Update {
    /// What is happening, for people.
    Status(String),
    /// How far a long step is, from 0 to 1.
    Progress(f32),
    /// The model that will answer, with each unit's area and how specialized it is.
    Anatomy {
        anatomy: Anatomy,
        #[serde(skip)]
        area: Vec<Area>,
        #[serde(skip)]
        choosy: Vec<u8>,
    },
    /// The model started over, because the chat no longer fit in its memory.
    Restarted,
    Moment(Moment),
    Done {
        /// Tokens a second, as Ollama measured it.
        speed: f32,
        /// Ollama stopped at the limit, not because the reply was complete.
        cut: bool,
    },
    Origin(Box<Origin>),
    /// One of all the installed models was checked, and how many there are.
    Checked(Box<Checked>, u32),
    /// All of them were. What went away since the last time.
    Scanned {
        gone: Vec<String>,
    },
    /// How it acts beside another model.
    Behaviour(Box<Behaviour>),
    /// What each layer would have said for one word.
    Lens(Lens),
    /// The same question, with one detail swapped.
    Swap(Swap),
    /// The same question, asked several times over.
    Certainty(Certainty),
    /// A refusal probe was learned.
    Guard(GuardInfo),
    /// The same question without, and then with, the maker's packed instructions.
    GuardSource {
        plain: (f32, String),
        instructed: (f32, String),
    },
    /// The model is set up, or loaded.
    Ready,
    Failed(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ask {
    pub model: String,
    /// A new number starts a new chat.
    pub chat: u32,
    pub text: String,
}

/// A question to put to a model several times over.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Again {
    pub model: String,
    pub question: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardAsk {
    pub model: String,
    /// Without it, learn the probe. With it, test where a refusal comes from.
    pub question: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Compare {
    pub model: String,
    /// Without it, the release under the model's own name.
    pub against: Option<String>,
}

/// An update as bytes: two lengths, then JSON, then the large lists.
pub fn write(update: &Update) -> Result<Vec<u8>, PacketError> {
    let json = serde_json::to_vec(update)?;
    let mut lists: Vec<u8> = Vec::new();
    match update {
        Update::Moment(m) => {
            let sizes = [
                m.activations.len(),
                m.heads.len(),
                m.attention.len(),
                m.looks.len(),
            ];
            lists.extend(sizes.iter().flat_map(|&n| (n as u32).to_le_bytes()));
            lists.extend(m.activations.iter().map(|&a| a as u8));
            lists.extend(&m.heads);
            lists.extend(m.attention.iter().flat_map(|a| a.to_le_bytes()));
            for (position, share) in &m.looks {
                lists.extend(position.to_le_bytes());
                lists.extend(share.to_le_bytes());
            }
        }
        Update::Anatomy { area, choosy, .. } => {
            lists.extend(area.iter().map(|&a| a as u8));
            lists.extend(choosy);
        }
        _ => {}
    }
    let mut bytes = Vec::with_capacity(8 + json.len() + lists.len());
    bytes.extend((json.len() as u32).to_le_bytes());
    bytes.extend((lists.len() as u32).to_le_bytes());
    bytes.extend(json);
    bytes.extend(lists);
    Ok(bytes)
}

/// Puts updates back together from pieces of any size.
#[derive(Debug, Default)]
pub struct Reader {
    waiting: Vec<u8>,
}

impl Reader {
    pub fn add(&mut self, bytes: &[u8]) {
        self.waiting.extend_from_slice(bytes);
    }

    /// The next update, if all of it has arrived.
    pub fn take_next(&mut self) -> Result<Option<Update>, PacketError> {
        let Some((sizes, rest)) = self.waiting.split_first_chunk::<8>() else {
            return Ok(None);
        };
        let [a, b, c, d, e, f, g, h] = *sizes;
        let json = u32::from_le_bytes([a, b, c, d]) as usize;
        let lists = u32::from_le_bytes([e, f, g, h]) as usize;
        if rest.len() < json + lists {
            return Ok(None);
        }
        let update = unpack(&rest[..json], &rest[json..json + lists]);
        self.waiting.drain(..8 + json + lists);
        update.map(Some)
    }
}

fn unpack(json: &[u8], mut lists: &[u8]) -> Result<Update, PacketError> {
    let mut update = serde_json::from_slice(json)?;
    match &mut update {
        Update::Moment(m) => {
            let mut size = || number(&mut lists).map(|n| n as usize);
            let (units, heads, attention, looks) = (size()?, size()?, size()?, size()?);
            m.activations = take(&mut lists, units)?.iter().map(|&b| b as i8).collect();
            m.heads = take(&mut lists, heads)?.to_vec();
            for _ in 0..attention {
                m.attention.push(f32::from_bits(number(&mut lists)?));
            }
            for _ in 0..looks {
                let position = number(&mut lists)?;
                m.looks
                    .push((position, f32::from_bits(number(&mut lists)?)));
            }
        }
        Update::Anatomy { area, choosy, .. } => {
            let half = lists.len() / 2;
            let areas = take(&mut lists, half)?.iter();
            let areas = areas.map(|&a| Area::ALL.get(usize::from(a)).copied());
            *area = areas.collect::<Option<_>>().ok_or(PacketError::Shape)?;
            *choosy = lists.to_vec();
        }
        _ => {}
    }
    Ok(update)
}

fn take<'a>(from: &mut &'a [u8], size: usize) -> Result<&'a [u8], PacketError> {
    let (part, rest) = from.split_at_checked(size).ok_or(PacketError::Shape)?;
    *from = rest;
    Ok(part)
}

fn number(from: &mut &[u8]) -> Result<u32, PacketError> {
    let (part, rest) = from.split_first_chunk().ok_or(PacketError::Shape)?;
    *from = rest;
    Ok(u32::from_le_bytes(*part))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updates_survive_any_cutting() {
        let updates = [
            Update::Status("Reading…".into()),
            Update::Anatomy {
                anatomy: Anatomy {
                    name: "a:1b".into(),
                    layers: 1,
                    unit: Unit::Neuron,
                    units: 2,
                    heads: 1,
                    attends: vec![true],
                    base: [0.5; 7],
                    score: (23, 24),
                    newer: false,
                    system: Some("Be kind.".into()),
                    guard: None,
                    relatives: vec!["b:1b".into()],
                },
                area: vec![Area::Code, Area::General],
                choosy: vec![200, 3],
            },
            Update::Moment(Moment {
                text: "é".into(),
                role: FrameRole::Reply,
                position: 1,
                chance: Some((0.5, 0.49)),
                guard: Some(0.25),
                next: vec![("a".into(), 0.9)],
                next_from_ollama: true,
                activations: vec![-127, 5],
                heads: vec![85],
                attention: vec![0.25, 0.75],
                looks: vec![(1, 0.75), (0, 0.25)],
            }),
            Update::Done {
                speed: 40.0,
                cut: false,
            },
        ];
        let bytes: Vec<u8> = updates.iter().flat_map(|u| write(u).unwrap()).collect();
        for size in [1, 7, bytes.len()] {
            let mut reader = Reader::default();
            let mut read = Vec::new();
            for piece in bytes.chunks(size) {
                reader.add(piece);
                while let Some(update) = reader.take_next().unwrap() {
                    read.push(update);
                }
            }
            assert_eq!(read, updates);
        }
    }

    #[test]
    fn a_damaged_update_is_an_error() {
        let mut reader = Reader::default();
        reader.add(&[1, 0, 0, 0, 0, 0, 0, 0, b'?']);
        assert!(reader.take_next().is_err());
    }
}
