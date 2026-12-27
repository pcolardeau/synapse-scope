//! Where each neuron is drawn, and the view onto it.
//!
//! The shape is made up: a language model has no physical layout. Layers run along the long axis,
//! each area is a lobe through all of them, and more specialized neurons sit further out.

use std::f64::consts::PI;

use synapse_core::Area;
use synapse_core::random::Random;

/// How many of everything a model has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub layers: usize,
    /// Neurons in each layer, or experts.
    pub units: usize,
    /// Attention heads in each layer.
    pub heads: usize,
}

impl Shape {
    pub fn all_units(self) -> usize {
        self.layers * self.units
    }

    pub fn points(self) -> usize {
        self.all_units() + self.layers * self.heads
    }
}

/// What decides where each point goes.
#[derive(Debug, Clone)]
pub struct Layout {
    pub shape: Shape,
    /// Each unit's area, layer by layer.
    pub area: Vec<Area>,
    /// How specialized each unit is, from 0 to 255.
    pub choosy: Vec<u8>,
}

/// As written in the reference, so that points land in the same place.
#[expect(clippy::approx_constant)]
const TURN: f64 = 6.2832;

/// Neurons layer by layer, then heads.
pub fn layout(map: &Layout) -> Vec<[f32; 3]> {
    let Shape {
        layers,
        units,
        heads,
    } = map.shape;
    let middle = (layers as f64 - 1.0) / 2.0;
    let mut points = vec![[0f32; 3]; map.shape.points()];
    let mut random = Random::new(9); // so the brain always looks the same
    for layer in 0..layers {
        let along = (layer as f64 - middle) / middle.max(0.5);
        let radius = (1.0 - (along * 0.93).powi(2)).sqrt() * (1.0 + 0.1 * along);
        let neurons = layer * units..(layer + 1) * units;
        for area in Area::ALL {
            let mut group: Vec<usize> = neurons.clone().filter(|&i| map.area[i] == area).collect();
            group.sort_by_key(|&i| map.choosy[i]);
            let count = group.len() as f64;
            for (rank, neuron) in group.into_iter().enumerate() {
                let outward = (rank as f64 + 0.5) / count;
                let (reach, angle) = if area == Area::General {
                    (0.5 * outward.sqrt(), random.draw() * TURN)
                } else {
                    let spread = (random.draw() - 0.5) * 0.84;
                    let angle = (area as usize as f64 + 0.5 + spread) / 6.0 * TURN;
                    ((0.3 + 0.7 * outward).sqrt(), angle)
                };
                let fold = 1.0 + 0.045 * (angle * 9.0 + layer as f64 * 0.9).sin();
                points[neuron] = [
                    (along * 1.45 + (random.draw() - 0.5) * 0.085) as f32,
                    (angle.sin() * reach * radius * fold) as f32,
                    (angle.cos() * reach * radius * fold) as f32,
                ];
            }
        }
        for head in 0..heads {
            let angle = head as f64 / heads as f64 * TURN;
            points[map.shape.all_units() + layer * heads + head] = [
                (along * 1.45) as f32,
                (angle.sin() * 0.1 * radius) as f32,
                (angle.cos() * 0.1 * radius) as f32,
            ];
        }
    }
    points
}

/// Where an area's label sits.
pub fn area_label(area: usize) -> [f32; 3] {
    let angle = (area as f64 + 0.5) / 6.0 * TURN;
    let along = ((area % 3) as f64 - 1.0) * 0.5;
    [
        along as f32,
        (angle.sin() * 1.08) as f32,
        (angle.cos() * 1.08) as f32,
    ]
}

pub const FIRST_LAYER_LABEL: [f32; 3] = [-1.62, 0.0, 0.0];
pub const LAST_LAYER_LABEL: [f32; 3] = [1.66, 0.0, 0.0];

/// How far the brain is turned, in radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub yaw: f64,
    pub roll: f64,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            yaw: 0.5,
            roll: 0.4,
        }
    }
}

impl Pose {
    pub fn turned(self, yaw: f64, roll: f64) -> Self {
        Self {
            yaw: (self.yaw + yaw).clamp(-1.45, 1.45),
            roll: (self.roll + roll) % (2.0 * PI),
        }
    }
}

/// The view for one pose and canvas size, in CSS pixels.
#[derive(Debug, Clone, Copy)]
pub struct View {
    /// Rows of the rotation.
    pub rotation: [[f64; 3]; 3],
    pub width: f64,
    pub height: f64,
    /// Pixels for each unit.
    pub scale: f64,
}

/// A point on the canvas. Larger depths are nearer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Projected {
    pub x: f64,
    pub y: f64,
    pub depth: f64,
}

/// How strongly nearer points are enlarged. The shader uses the same number.
const PERSPECTIVE: f64 = 0.24;

impl View {
    /// Rolls about the long axis, then turns, then tilts slightly.
    pub fn new(pose: Pose, width: f64, height: f64) -> Self {
        let (b, a) = pose.yaw.sin_cos();
        let (s, c) = pose.roll.sin_cos();
        let (w, t) = 0.16f64.sin_cos();
        let top = [a, b * s, b * c];
        let middle = [0.0, c, -s];
        let bottom = [-b, a * s, a * c];
        Self {
            rotation: [
                top,
                std::array::from_fn(|i| middle[i] * t - bottom[i] * w),
                std::array::from_fn(|i| middle[i] * w + bottom[i] * t),
            ],
            width,
            height,
            scale: (width / 3.7).min(height / 2.4),
        }
    }

    pub fn project(&self, point: [f32; 3]) -> Projected {
        let [x, y, depth] = self.rotation.map(|row| {
            let terms = row.iter().zip(point);
            terms.map(|(r, p)| r * f64::from(p)).sum::<f64>()
        });
        let closer = 1.0 / (1.0 - depth * PERSPECTIVE);
        Projected {
            x: self.width / 2.0 + x * self.scale * closer,
            y: self.height / 2.0 - y * self.scale * closer,
            depth,
        }
    }

    /// The unit under a click. There is a value in `light` for each one.
    /// Brighter and nearer ones win over close neighbors.
    pub fn pick(&self, points: &[[f32; 3]], light: &[f32], x: f64, y: f64) -> Option<usize> {
        const REACH: f64 = 16.0;
        let mut best = (0.0, None);
        for (i, (&point, &light)) in points.iter().zip(light).enumerate() {
            let at = self.project(point);
            let distance = (at.x - x).hypot(at.y - y);
            if distance < REACH {
                let score =
                    (1.0 - distance / REACH) * (0.15 + f64::from(light)) * (1.5 + at.depth * 0.4);
                if score > best.0 {
                    best = (score, Some(i));
                }
            }
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_model() -> Layout {
        let map = include_str!("../../../assets/area-map.json");
        let map = synapse_core::AreaMap::from_json(map).unwrap();
        Layout {
            shape: Shape {
                layers: 30,
                units: 1536,
                heads: 9,
            },
            area: map.area,
            choosy: map.choosy,
        }
    }

    #[test]
    fn a_model_of_one_layer_has_a_shape() {
        let shape = Shape {
            layers: 1,
            units: 3,
            heads: 2,
        };
        let layout = layout(&Layout {
            shape,
            area: vec![Area::General; 3],
            choosy: vec![0; 3],
        });
        assert_eq!(layout.len(), 5);
        assert!(layout.iter().flatten().all(|v| v.is_finite()));
    }

    /// Expected values come from running `layout`, `view` and `project` in reference/site/app.js.
    #[test]
    fn points_land_where_the_reference_puts_them() {
        let points = layout(&small_model());
        let view = View::new(Pose::default(), 800.0, 600.0);
        #[rustfmt::skip]
        let expected = [
            (0, [-1.4169272, 0.0795012, 0.3096657], [95.421655, 355.564152, 0.937019]),
            (1535, [-1.4663172, 0.1437037, 0.0291553], [67.756762, 301.096855, 0.785038]),
            (20000, [-0.1900880, -0.2105304, 0.3246414], [385.646663, 382.574556, 0.226963]),
            (46079, [1.4823509, 0.2134215, 0.3310252], [696.274356, 274.938085, -0.354662]),
            (46080, [-1.45, 0.0, 0.0330804], [72.100511, 333.296085, 0.710633]),
            (46349, [1.45, -0.0259885, 0.0309727], [638.365384, 286.486582, -0.676075]),
        ];
        for (index, place, seen) in expected {
            for (found, expected) in points[index].iter().zip(place) {
                assert!((f64::from(*found) - expected).abs() < 1e-6, "{index}");
            }
            let at = view.project(points[index]);
            for (found, expected) in [at.x, at.y, at.depth].iter().zip(seen) {
                assert!(
                    (found - expected).abs() < 1e-4,
                    "{index}: {found} {expected}"
                );
            }
        }
        let sum: f64 = points.iter().flatten().map(|&v| f64::from(v)).sum();
        assert!((sum - 3139.197).abs() < 0.01, "{sum}");
    }

    #[test]
    fn a_click_finds_the_neuron_under_it() {
        let points = layout(&small_model());
        let view = View::new(Pose::default(), 800.0, 600.0);
        let mut light = vec![0.0; small_model().shape.all_units()];
        light[20_000] = 1.0;
        let at = view.project(points[20_000]);
        let found = view.pick(&points, &light, at.x, at.y).unwrap();
        assert_eq!(found, 20_000);
        assert_eq!(view.pick(&points, &light, -500.0, -500.0), None);
    }
}
