//! The map from neurons to topics, and switching topics off.

use serde::{Deserialize, Serialize};

use crate::dims::{ALL_HEADS, ALL_NEURONS, HEADS, LAYERS, NEURONS};

/// The topic a neuron responded to most. Numbered as in the map file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Area {
    Code,
    Numbers,
    BodyAndNature,
    Places,
    Feelings,
    Stories,
    /// No clear favorite. About half of all neurons, and never silenced.
    General,
}

impl Area {
    pub const ALL: [Self; 7] = [
        Self::Code,
        Self::Numbers,
        Self::BodyAndNature,
        Self::Places,
        Self::Feelings,
        Self::Stories,
        Self::General,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Code => "Code",
            Self::Numbers => "Numbers",
            Self::BodyAndNature => "Body and nature",
            Self::Places => "Places",
            Self::Feelings => "Feelings",
            Self::Stories => "Stories",
            Self::General => "General",
        }
    }

    /// What this area stands for in Synapse Scope, which asks about cyber forensics. The names above
    /// belong to the map that comes with SmolLM2, which was made with other questions.
    pub fn theme(self) -> &'static str {
        match self {
            Self::Code => "Code",
            Self::Numbers => "Logs and time",
            Self::BodyAndNature => "Disks and memory",
            Self::Places => "Networks",
            Self::Feelings => "People",
            Self::Stories => "Case stories",
            Self::General => "General",
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AreaMapError {
    #[error("the area map is not valid: {0}")]
    Json(#[from] serde_json::Error),
    #[error("the area map does not fit this model")]
    Shape,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AreaMap {
    /// For each neuron, layer by layer.
    pub area: Vec<Area>,
    /// How strongly each neuron prefers its area. Above 127 is about 2 standard deviations.
    pub choosy: Vec<u8>,
    /// Each neuron's root-mean-square activation over the chats that built the map.
    pub usual: Vec<f32>,
    /// Each head's mean output size over the same chats.
    pub head_usual: Vec<f32>,
}

/// The file has one of these for each layer. Its `layer` field counts from 1, so it is ignored.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LayerRecord {
    area: Vec<usize>,
    choosy: Vec<u8>,
    usual: Vec<f32>,
    head_usual: Vec<f32>,
}

impl AreaMap {
    pub fn from_json(text: &str) -> Result<Self, AreaMapError> {
        let layers: Vec<LayerRecord> = serde_json::from_str(text)?;
        let fits = layers.len() == LAYERS
            && layers.iter().all(|l| {
                [l.area.len(), l.choosy.len(), l.usual.len()] == [NEURONS; 3]
                    && l.head_usual.len() == HEADS
                    && l.usual.iter().chain(&l.head_usual).all(|&u| u > 0.0)
            });
        if !fits {
            return Err(AreaMapError::Shape);
        }
        let mut map = Self {
            area: Vec::with_capacity(ALL_NEURONS),
            choosy: Vec::with_capacity(ALL_NEURONS),
            usual: Vec::with_capacity(ALL_NEURONS),
            head_usual: Vec::with_capacity(ALL_HEADS),
        };
        for layer in layers {
            for index in layer.area {
                map.area
                    .push(*Area::ALL.get(index).ok_or(AreaMapError::Shape)?);
            }
            map.choosy.extend(layer.choosy);
            map.usual.extend(layer.usual);
            map.head_usual.extend(layer.head_usual);
        }
        Ok(map)
    }

    /// Whether silencing `area` switches this neuron off. Only the most specialized ones are.
    fn silences(&self, area: Area, neuron: usize) -> bool {
        area != Area::General && self.area[neuron] == area && self.choosy[neuron] > 127
    }
}

/// What each neuron's activation is multiplied by.
#[derive(Debug, Clone, PartialEq)]
pub struct NeuronGains(Vec<f32>);

impl Default for NeuronGains {
    /// Every neuron as it is.
    fn default() -> Self {
        Self(vec![1.0; ALL_NEURONS])
    }
}

impl NeuronGains {
    /// Switches off the most specialized neurons of these areas.
    pub fn silencing(map: &AreaMap, areas: &[Area]) -> Self {
        let gain = |i| f32::from(u8::from(!areas.iter().any(|&a| map.silences(a, i))));
        Self((0..ALL_NEURONS).map(gain).collect())
    }

    /// Layer by layer.
    pub fn values(&self) -> &[f32] {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    const MAP: &str = include_str!("../../../assets/area-map.json");

    #[test]
    fn the_supplied_map_has_the_documented_counts() {
        let map = AreaMap::from_json(MAP).unwrap();
        let sizes = Area::ALL.map(|a| map.area.iter().filter(|&&x| x == a).count());
        assert_eq!(sizes, [4984, 5186, 3319, 2453, 4276, 2799, 23063]);
        let silenced = Area::ALL.map(|a| {
            let gains = NeuronGains::silencing(&map, &[a]);
            gains.values().iter().filter(|&&g| g == 0.0).count()
        });
        assert_eq!(silenced, [1033, 1451, 654, 339, 653, 499, 0]);
        let two = NeuronGains::silencing(&map, &[Area::Code, Area::Places]);
        assert_eq!(two.values().iter().filter(|&&g| g == 0.0).count(), 1372);
        assert_eq!(NeuronGains::silencing(&map, &[]), NeuronGains::default());
    }

    #[test]
    fn a_map_of_the_wrong_size_is_refused() {
        assert!(matches!(AreaMap::from_json("[]"), Err(AreaMapError::Shape)));
        assert!(matches!(
            AreaMap::from_json("{"),
            Err(AreaMapError::Json(_))
        ));
    }
}
