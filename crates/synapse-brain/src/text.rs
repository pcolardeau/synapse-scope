//! How values are written on both pages.

use synapse_core::frame::decode_strength;

pub fn percent(share: f32) -> String {
    if share >= 0.995 {
        "100%".into()
    } else if share < 0.01 {
        "<1%".into()
    } else {
        format!("{:.0}%", share * 100.0)
    }
}

/// A token as it reads in running text, with line breaks made visible.
pub fn visible(token: &str) -> String {
    token.replace('\n', "↵").replace('\u{FFFD}', "·")
}

/// A token on its own, where an empty one would look like a mistake.
pub fn token_name(token: &str) -> String {
    if token.is_empty() {
        return "part of a character".into();
    }
    match visible(token).trim() {
        "" => "space".into(),
        name => name.into(),
    }
}

pub fn strength(stored: i8) -> String {
    let times = decode_strength(stored);
    if stored.unsigned_abs() == 127 {
        "over 60× usual".into()
    } else if times < 10.0 {
        format!("{times:.1}× usual")
    } else {
        format!("{times:.0}× usual")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_read_as_intended() {
        assert_eq!(percent(1.0), "100%");
        assert_eq!(percent(0.004), "<1%");
        assert_eq!(percent(0.456), "46%");
        assert_eq!(token_name(""), "part of a character");
        assert_eq!(token_name("  "), "space");
        assert_eq!(token_name(" a\n"), "a↵");
        assert_eq!(strength(-127), "over 60× usual");
        assert_eq!(strength(16), "1.0× usual");
    }
}
