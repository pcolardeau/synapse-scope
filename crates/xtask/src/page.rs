//! Finishes the page that Trunk built.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use synapse_core::recording::to_base64;

/// Stands in the page's security policy until the hashes are known.
const PLACEHOLDER: &str = "SCRIPT-HASHES";

/// Lets the page run the scripts that Trunk wrote into it, and no others.
pub fn allow_scripts(page: &Path) -> Result<()> {
    let html =
        fs::read_to_string(page).with_context(|| format!("could not read {}", page.display()))?;
    ensure!(
        html.contains(PLACEHOLDER),
        "{} has no {PLACEHOLDER} in its security policy",
        page.display()
    );
    fs::write(page, html.replace(PLACEHOLDER, &hashes(&html)))?;
    Ok(())
}

/// A hash source for each script with its code in the page.
fn hashes(html: &str) -> String {
    let mut found = Vec::new();
    let mut rest = html;
    while let Some((_, after)) = rest.split_once("<script") {
        let Some((attributes, body)) = after.split_once('>') else {
            break;
        };
        let Some((code, after)) = body.split_once("</script>") else {
            break;
        };
        if !attributes.contains("src=") {
            found.push(format!("'sha256-{}'", to_base64(&Sha256::digest(code))));
        }
        rest = after;
    }
    found.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_scripts_in_the_page_are_hashed() {
        let html =
            r#"<script type="module">alert('Hello, world.');</script><script src="a.js"></script>"#;
        // The example from the Content Security Policy documentation.
        let expected = "'sha256-qznLcsROx4GACP2dm0UCKCzCG+HiZ1guq6ZZDob/Tng='";
        assert_eq!(hashes(html), expected);
        assert_eq!(hashes("<p>none</p>"), "");
    }
}
