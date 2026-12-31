//! Sets a model up: gets its weights, then has it chat about known topics to learn what is usual
//! for each unit and which topic it responds to most. The method is that of `synapse build-map`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, mpsc};

use anyhow::{Context, Result};
use synapse_core::Area;

use crate::chat::{Prompt, Style};
use crate::llama::Llama;
use crate::ollama::{Ollama, Said, Wish};
use crate::replay::{Replay, Sums};
use crate::shelf::{About, Lesson, Shelf, TOPIC_SET, latest_weights};

const PROBES: &str = include_str!("../../../assets/topics.json");
const TOPICS: usize = 6;
/// The first chats on each topic build the areas. The rest test them.
const BUILDING: usize = 10;
const REPLY: usize = 110;
/// Keeps a unit that hardly varies from looking very specialized.
const STEADINESS: f32 = 0.02;

/// Hears what is happening and how far it is.
pub type Report<'a> = &'a mut dyn FnMut(&str, f32) -> Result<()>;

/// Loads the weights that belong to a model, or those that replaced them if they are in an old form.
fn load(
    shelf: &Shelf,
    llama: &Arc<Llama>,
    model: &str,
    file: String,
    report: Report,
) -> Result<(Replay, String)> {
    let get = |file: &str, report: Report| -> Result<Replay> {
        shelf.fetch_weights(model, file, &mut |p| report("Downloading the weights", p))?;
        report("Loading the weights", 0.0)?;
        Replay::load(llama, &shelf.weights(file))
    };
    let first = match get(&file, report) {
        Ok(replay) => return Ok((replay, file)),
        Err(error) => error,
    };
    let newer = latest_weights(model).ok().filter(|f| *f != file);
    let newer = newer.ok_or(first)?;
    report("This copy is in an old form. Getting the current one", 0.0)?;
    std::fs::remove_file(shelf.weights(&file))?; // of no use here, and large
    Ok((get(&newer, report)?, newer))
}

pub fn learn(shelf: &Shelf, ollama: &Ollama, model: &str, report: Report) -> Result<()> {
    let tag = ollama.models()?.into_iter().find(|t| t.name == model);
    let tag = tag.with_context(|| format!("Ollama has no model called {model}"))?;
    let card = ollama.card(model)?;
    shelf.fetch_engine(&mut |p| report("Downloading llama.cpp", p))?;
    let llama = Arc::new(Llama::load(&shelf.engine())?);
    let (mut replay, file) = load(shelf, &llama, model, card.file, report)?;
    let style = Style::of(&replay, card.thinks)
        .context("this program does not know how to chat with this model")?;

    let probes: BTreeMap<String, Vec<String>> = serde_json::from_str(PROBES)?;
    let mut questions = Vec::new();
    for area in &Area::ALL[..TOPICS] {
        let list = probes.get(area.theme()).map_or(&[][..], Vec::as_slice);
        questions.extend(list.iter().enumerate().map(|(i, q)| (*area, i, q.clone())));
    }
    let mut chats = Vec::new();
    for (area, index, question) in &questions {
        chats.push((*area, *index, Prompt::new(&replay, style, question, false)?));
    }

    // Ollama writes on the graphics card while the processor reads what it wrote before.
    let (sender, written) = mpsc::sync_channel(4);
    let wishes: Vec<Wish> = (chats.iter().enumerate())
        .map(|(i, (_, _, prompt))| Wish {
            model: model.into(),
            prompt: prompt.text.clone(),
            most: REPLY,
            seed: Some(i + 1),
        })
        .collect();
    let writer = ollama.clone();
    std::thread::spawn(move || {
        for wish in wishes {
            let mut pieces = Vec::new();
            let result = writer.write(&wish, |said| {
                if let Said::Token(token) = said {
                    pieces.push(token.piece);
                }
                true
            });
            if sender.send(result.map(|()| pieces)).is_err() {
                return;
            }
        }
    });
    let mut learner = Learner::default();
    let count = chats.len();
    for (done, (area, index, prompt)) in chats.into_iter().enumerate() {
        report(
            "Learning what each part responds to",
            done as f32 / count as f32,
        )?;
        let reply = written.recv().context("Ollama stopped answering")??;
        let Prompt {
            mut tokens,
            own: mut marked,
            ..
        } = prompt;
        for piece in &reply {
            let ids = replay.ids(piece)?;
            tokens.extend(ids.into_iter().filter(|&id| !replay.ends_reply(id)));
        }
        marked.resize(tokens.len(), true);
        learner.add(area, index < BUILDING, replay.sum(&tokens, &marked)?);
    }
    let units = replay.body().units;
    let learned = learner.finish(units)?;
    let lesson = Lesson {
        about: About {
            topics: TOPIC_SET,
            file,
            style,
            body: replay.body().clone(),
            base: learned.base,
            score: learned.score,
        },
        area: learned.area,
        choosy: learned.choosy,
        usual: learned.usual,
        head_usual: learned.head_usual,
    };
    shelf.save(&tag.digest, &lesson)
}

/// Opens a model that is set up.
pub fn open(shelf: &Shelf, llama: &Arc<Llama>, digest: &str) -> Result<(Replay, Lesson)> {
    let lesson = shelf.load(digest)?;
    let file: &Path = &shelf.weights(&lesson.about.file);
    Ok((Replay::load(llama, file)?, lesson))
}

/// One chat: its topic, and each unit's mean strength in it.
struct Chat {
    area: Area,
    building: bool,
    means: Vec<f32>,
}

#[derive(Default)]
struct Learner {
    chats: Vec<Chat>,
    tokens: usize,
    square: Vec<f64>,
    head: Vec<f64>,
}

struct Learned {
    area: Vec<Area>,
    choosy: Vec<u8>,
    usual: Vec<f32>,
    head_usual: Vec<f32>,
    base: [f32; 7],
    score: (u32, u32),
}

impl Learner {
    fn add(&mut self, area: Area, building: bool, sums: Sums) {
        let tokens = sums.tokens.max(1) as f32;
        if building {
            self.tokens += sums.tokens;
            self.square.resize(sums.square.len(), 0.0);
            self.head.resize(sums.head.len(), 0.0);
            for (total, s) in self.square.iter_mut().zip(&sums.square) {
                *total += f64::from(*s);
            }
            for (total, s) in self.head.iter_mut().zip(&sums.head) {
                *total += f64::from(*s);
            }
        }
        self.chats.push(Chat {
            area,
            building,
            means: sums.size.iter().map(|s| s / tokens).collect(),
        });
    }

    fn finish(mut self, per_layer: usize) -> Result<Learned> {
        let tokens = self.tokens.max(1) as f64;
        let mut usual: Vec<f32> = (self.square.iter())
            .map(|s| (s / tokens).sqrt() as f32)
            .collect();
        for layer in usual.chunks_mut(per_layer.max(1)) {
            // A unit that was silent in every chat would otherwise look endlessly strong later.
            let mut sorted = layer.to_vec();
            sorted.sort_by(f32::total_cmp);
            let least = (sorted[sorted.len() / 2] * 0.1).max(1e-6);
            layer.iter_mut().for_each(|u| *u = u.max(least));
        }
        for chat in &mut self.chats {
            for (mean, usual) in chat.means.iter_mut().zip(&usual) {
                *mean /= usual;
            }
        }
        let (building, tests): (Vec<_>, Vec<_>) =
            self.chats.into_iter().partition(|chat| chat.building);
        let filed: Vec<(Area, u8)> = (0..usual.len()).map(|unit| file(&building, unit)).collect();
        let area: Vec<Area> = filed.iter().map(|f| f.0).collect();
        let mut base = [0f32; 7];
        for chat in &building {
            for (base, level) in base.iter_mut().zip(levels(&chat.means, &area)) {
                *base += level / building.len() as f32;
            }
        }
        let right = tests
            .iter()
            .filter(|c| strongest(&c.means, &area, &base) == c.area);
        Ok(Learned {
            score: (right.count() as u32, tests.len() as u32),
            choosy: filed.iter().map(|f| f.1).collect(),
            area,
            usual,
            head_usual: (self.head.iter())
                .map(|h| ((h / tokens) as f32).max(1e-6))
                .collect(),
            base,
        })
    }
}

/// The topic a unit responds to most, and how clearly, from 0 to 255.
fn file(chats: &[Chat], unit: usize) -> (Area, u8) {
    let mut means = [0f32; TOPICS];
    let mut variance = 0.0;
    for (mean, topic) in means.iter_mut().zip(Area::ALL) {
        let values = || {
            let chats = chats.iter().filter(|c| c.area == topic);
            chats.map(|c| c.means[unit])
        };
        let count = values().count() as f32;
        *mean = values().sum::<f32>() / count.max(1.0);
        let squares: f32 = values().map(|v| (v - *mean).powi(2)).sum();
        variance += squares / (count - 1.0).max(1.0) / TOPICS as f32;
    }
    let mut best = 0;
    for topic in 1..TOPICS {
        if means[topic] > means[best] {
            best = topic;
        }
    }
    let others = (means.iter().sum::<f32>() - means[best]) / (TOPICS - 1) as f32;
    let score = (means[best] - others) / (variance.sqrt() + STEADINESS);
    let area = match score > 1.0 {
        true => Area::ALL[best],
        false => Area::General,
    };
    (area, (score / 4.0 * 255.0).clamp(0.0, 255.0) as u8)
}

/// The mean strength of each area's units.
fn levels(means: &[f32], area: &[Area]) -> [f32; 7] {
    let (mut sums, mut counts) = ([0f64; 7], [0f64; 7]);
    for (&mean, &area) in means.iter().zip(area) {
        sums[area as usize] += f64::from(mean);
        counts[area as usize] += 1.0;
    }
    std::array::from_fn(|a| (sums[a] / counts[a].max(1.0)) as f32)
}

/// The area furthest above its own average.
fn strongest(means: &[f32], area: &[Area], base: &[f32; 7]) -> Area {
    let levels = levels(means, area);
    let above = |a: Area| levels[a as usize] / base[a as usize].max(f32::MIN_POSITIVE);
    let mut best = Area::ALL[0];
    for &topic in &Area::ALL[1..TOPICS] {
        if above(topic) > above(best) {
            best = topic;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_are_filed_and_the_areas_tested() {
        // Unit 0 likes Places, unit 1 likes Code, unit 2 likes nothing, and unit 3 never fires.
        let mut learner = Learner::default();
        for &topic in &Area::ALL[..TOPICS] {
            for chat in 0..4u8 {
                let wobble = f32::from(chat % 2) * 0.1;
                let place = if topic == Area::Places { 3.0 } else { 0.5 } + wobble;
                let code = if topic == Area::Code { 3.0 } else { 0.5 } + wobble;
                let one = [place, code, 1.0, 0.0];
                let sums = Sums {
                    tokens: 10,
                    size: one.iter().map(|v| v * 10.0).collect(),
                    square: one.iter().map(|v| v * v * 10.0).collect(),
                    head: vec![20.0],
                };
                learner.add(topic, chat < 3, sums);
            }
        }
        let learned = learner.finish(4).unwrap();
        use Area::{Code, General, Places};
        assert_eq!(learned.area, [Places, Code, General, General]);
        assert_eq!(learned.head_usual, [2.0]);
        assert!(learned.usual[3] > 0.0);
        // The two topics with a unit of their own are recognized.
        assert_eq!(learned.score.1, 6);
        assert!(learned.score.0 >= 2);
    }

    #[test]
    fn the_questions_are_there() {
        let probes: BTreeMap<String, Vec<String>> = serde_json::from_str(PROBES).unwrap();
        for area in &Area::ALL[..TOPICS] {
            assert!(probes[area.theme()].len() > BUILDING, "{}", area.name());
        }
    }
}
