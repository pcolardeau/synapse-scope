//! Colors that code needs. The rest are in styles.css.

use synapse_core::Area;

pub const BACKGROUND: &str = "#0a0712";
pub const SURFACE: &str = "#171517";
pub const INK: &str = "#f3eff0";
pub const MARK: &str = "#e76624";
/// A push toward the word, and away from it. Neither is an area's color.
pub const TOWARD: &str = "#ffd76e";
pub const AWAY: &str = "#9d8cff";

pub fn area_color(area: Area) -> &'static str {
    match area {
        Area::Code => "#338ced",
        Area::Numbers => "#e76624",
        Area::BodyAndNature => "#00a888",
        Area::Places => "#d28e05",
        Area::Feelings => "#e24d8b",
        Area::Stories => "#0aac23",
        Area::General => "#8d8789",
    }
}

/// Red, green and blue from 0 to 1.
pub fn rgb(hex: &str) -> [f32; 3] {
    let value = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap_or_default();
    [16, 8, 0].map(|shift| ((value >> shift) & 255) as f32 / 255.0)
}

/// A color between two others.
pub fn blend(from: &str, to: &str, share: f32) -> String {
    let (from, to) = (rgb(from), rgb(to));
    let [r, g, b] = [0, 1, 2].map(|i| (from[i] + (to[i] - from[i]) * share) * 255.0);
    format!("rgb({r:.0} {g:.0} {b:.0})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colors_are_read_and_blended() {
        assert_eq!(rgb("#ff0033"), [1.0, 0.0, 0.2]);
        assert_eq!(blend("#000000", "#ffffff", 0.0), "rgb(0 0 0)");
        assert_eq!(blend("#000000", "#ffffff", 1.0), "rgb(255 255 255)");
    }
}
