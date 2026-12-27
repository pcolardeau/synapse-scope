//! Files each neuron under the topic it responds to most, and tests that on unseen chats.
//! The method is in section 10.1 of SPEC.md.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::json;
use synapse_core::dims::{HEADS, LAYERS, NEURONS};
use synapse_core::{Area, AreaMap};

use crate::probe::{self, Chat, Sums};

/// The first chats on each topic build the map. The rest test it.
const BUILDING: usize = 10;
const TOPICS: usize = 6;
/// Keeps a neuron that hardly varies from looking very specialized.
const STEADINESS: f64 = 0.02;

/// A chat's topic, and each neuron's mean strength in it, as a multiple of its usual one.
type Levels = (Area, Vec<f64>);

pub fn build(from: &Path, out: &Path) -> Result<()> {
    let chats = probe::read(from)?;
    let (building, held_out): (Vec<_>, Vec<_>) = chats
        .into_iter()
        .partition(|(chat, _)| chat.index < BUILDING);
    let topics = &Area::ALL[..TOPICS];
    ensure!(
        topics.iter().all(|t| {
            let count = |list: &[(Chat, Sums)]| list.iter().filter(|(c, _)| c.topic == *t).count();
            count(&building) >= 2 && count(&held_out) >= 1
        }),
        "every topic needs more than {BUILDING} chats"
    );

    let tokens: usize = building.iter().map(|(c, _)| c.tokens).sum();
    let mean = |pick: fn(&Sums) -> &Vec<f32>, i: usize| {
        let sum: f64 = building.iter().map(|(_, s)| f64::from(pick(s)[i])).sum();
        sum / tokens as f64
    };
    let count = building[0].1.size.len();
    let usual: Vec<f64> = (0..count)
        .map(|i| mean(|s| &s.square, i).sqrt().max(1e-4))
        .collect();
    let head_usual: Vec<f64> = (0..LAYERS * HEADS).map(|i| mean(|s| &s.head, i)).collect();
    let levels = |chats: &[(Chat, Sums)]| -> Vec<Levels> {
        let level = |(chat, sums): &(Chat, Sums)| {
            let sizes = sums.size.iter().zip(&usual);
            let levels = sizes.map(|(&s, u)| f64::from(s) / chat.tokens as f64 / u);
            (chat.topic, levels.collect())
        };
        chats.iter().map(level).collect()
    };
    let (building, held_out) = (levels(&building), levels(&held_out));

    let filed: Vec<(Area, u8)> = (0..count).map(|i| file(&building, i)).collect();
    let area: Vec<Area> = filed.iter().map(|f| f.0).collect();
    for topic in Area::ALL {
        let size = area.iter().filter(|&&a| a == topic).count();
        println!("{:16} {size:6} neurons", topic.name());
    }

    let base = area_means(&building, &area);
    let mut right = 0;
    for (topic, levels) in &held_out {
        let lit = strongest_area(levels, &area, &base);
        right += usize::from(lit == *topic);
        if lit != *topic {
            println!("A chat on {} lit up {} most.", topic.name(), lit.name());
        }
    }
    println!(
        "In {right} of {} unseen chats, the matching area lit up most.",
        held_out.len()
    );

    let short = |v: &f64| format!("{v:.3e}").parse::<f64>().unwrap_or(*v);
    let layers: Vec<_> = (0..LAYERS)
        .map(|l| {
            let neurons = l * NEURONS..(l + 1) * NEURONS;
            let filed = &filed[neurons.clone()];
            json!({
                "layer": l + 1,
                "area": filed.iter().map(|f| f.0 as usize).collect::<Vec<_>>(),
                "choosy": filed.iter().map(|f| f.1).collect::<Vec<_>>(),
                "usual": usual[neurons].iter().map(short).collect::<Vec<_>>(),
                "headUsual": head_usual[l * HEADS..][..HEADS].iter().map(short).collect::<Vec<_>>(),
            })
            .to_string()
        })
        .collect();
    let text = format!("[\n{}\n]", layers.join(",\n"));
    AreaMap::from_json(&text).context("the new map is not valid")?;
    std::fs::write(out, text).with_context(|| format!("could not write {}", out.display()))?;
    println!(
        "Saved in {}. The page still uses assets/area-map.json.",
        out.display()
    );
    println!("Average strength by area, for area-meta.json: {base:.4?}");
    Ok(())
}

/// The topic a neuron responds to most, and how clearly, from 0 to 255.
fn file(building: &[Levels], neuron: usize) -> (Area, u8) {
    let mut means = [0.0; TOPICS];
    let mut variance = 0.0;
    for (mean, topic) in means.iter_mut().zip(Area::ALL) {
        let of_topic = building.iter().filter(|(t, _)| *t == topic);
        let values: Vec<f64> = of_topic.map(|(_, levels)| levels[neuron]).collect();
        *mean = values.iter().sum::<f64>() / values.len() as f64;
        let squares: f64 = values.iter().map(|v| (v - *mean).powi(2)).sum();
        variance += squares / (values.len() - 1) as f64 / TOPICS as f64;
    }
    let mut best = 0;
    for topic in 1..TOPICS {
        if means[topic] > means[best] {
            best = topic;
        }
    }
    let others = (means.iter().sum::<f64>() - means[best]) / (TOPICS - 1) as f64;
    let score = (means[best] - others) / (variance.sqrt() + STEADINESS);
    let area = if score > 1.0 {
        Area::ALL[best]
    } else {
        Area::General
    };
    (area, (score / 4.0 * 255.0).clamp(0.0, 255.0) as u8)
}

/// The mean level of each area's neurons over all chats.
fn area_means(chats: &[Levels], area: &[Area]) -> [f64; 7] {
    let mut means = [0.0; 7];
    for (_, levels) in chats {
        for (mean, level) in means.iter_mut().zip(area_levels(levels, area)) {
            *mean += level / chats.len() as f64;
        }
    }
    means
}

fn area_levels(levels: &[f64], area: &[Area]) -> [f64; 7] {
    let (mut sums, mut counts) = ([0.0; 7], [0.0f64; 7]);
    for (level, &area) in levels.iter().zip(area) {
        sums[area as usize] += level;
        counts[area as usize] += 1.0;
    }
    std::array::from_fn(|a| sums[a] / counts[a].max(1.0))
}

fn strongest_area(levels: &[f64], area: &[Area], base: &[f64; 7]) -> Area {
    let levels = area_levels(levels, area);
    let relative = |a: Area| levels[a as usize] / base[a as usize].max(f64::MIN_POSITIVE);
    let mut best = Area::ALL[0];
    for &topic in &Area::ALL[1..TOPICS] {
        if relative(topic) > relative(best) {
            best = topic;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two chats on each topic, and three neurons: one for Places, one that ignores the topic,
    /// and one that varies too much to say.
    fn chats() -> Vec<Levels> {
        let topics = Area::ALL[..TOPICS].iter();
        topics
            .flat_map(|&t| {
                let place = if t == Area::Places { 2.0 } else { 0.5 };
                let noisy = if t == Area::Code { 1.2 } else { 1.0 };
                [
                    (t, vec![place - 0.1, 1.0, noisy - 0.9]),
                    (t, vec![place + 0.1, 1.0, noisy + 0.9]),
                ]
            })
            .collect()
    }

    #[test]
    fn neurons_are_filed_by_a_clear_favorite_only() {
        let chats = chats();
        let (area, choosy) = file(&chats, 0);
        // 1.5 above the others, with a deviation of 0.1414 in each topic: a score of 9.3.
        assert_eq!((area, choosy), (Area::Places, 255));
        assert_eq!(file(&chats, 1), (Area::General, 0));
        assert_eq!(file(&chats, 2).0, Area::General);
    }

    #[test]
    fn the_area_furthest_above_its_own_average_wins() {
        let area = [Area::Code, Area::Places, Area::General];
        let mut base = [1.0; 7];
        base[Area::Places as usize] = 0.5;
        assert_eq!(strongest_area(&[1.1, 0.8, 9.0], &area, &base), Area::Places);
        assert_eq!(strongest_area(&[1.7, 0.8, 9.0], &area, &base), Area::Code);
    }
}
