//! Signs records, so that another person can tell who made them.
//!
//! The key is made on first use and stays on this computer. A signature shows that whoever held the
//! key made the record and that it was not changed since. It does not show that a record is true,
//! nor when it was made: the time in it is this computer's word.
//!
//! These are plain Ed25519 signatures over a short text, so other tools can check them as well.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use ed25519_dalek::pkcs8::spki::der::pem::LineEnding;
use ed25519_dalek::pkcs8::{DecodePrivateKey, DecodePublicKey, EncodePrivateKey, EncodePublicKey};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};

pub struct Key(SigningKey);

/// The signature of one record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Signed {
    /// Which record it is for, counted from 1.
    pub record: usize,
    /// The public key, which must be compared with one that was got in another way.
    pub key: String,
    pub signature: String,
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn unhex<const N: usize>(text: &str) -> Option<[u8; N]> {
    let pairs = text.as_bytes().chunks(2);
    let bytes = pairs.map(|p| u8::from_str_radix(std::str::from_utf8(p).ok()?, 16).ok());
    bytes.collect::<Option<Vec<u8>>>()?.try_into().ok()
}

/// What is signed: the seal, which covers the record and every one before it.
pub fn text(record: usize, seal: &str) -> String {
    format!("synapse-scope record {record} {seal}\n")
}

fn beside(folder: &Path) -> (PathBuf, PathBuf) {
    (
        folder.join("record-key.pem"),
        folder.join("record-key.pub.pem"),
    )
}

impl Key {
    /// The key kept in this folder. Makes one if there is none.
    pub fn kept(folder: &Path) -> Result<Self> {
        let (own, public) = beside(folder);
        if own.exists() {
            let text = fs::read_to_string(&own)?;
            let key = SigningKey::from_pkcs8_pem(&text)
                .map_err(|_| anyhow::anyhow!("{} is damaged", own.display()))?;
            return Ok(Self(key));
        }
        fs::create_dir_all(folder)?;
        let mut seed = [0; 32];
        getrandom::fill(&mut seed)
            .map_err(|error| anyhow::anyhow!("no random numbers to make a key from: {error}"))?;
        let key = SigningKey::from_bytes(&seed);
        let lines = LineEnding::LF;
        let text = key.to_pkcs8_pem(lines).context("the key was not written")?;
        // Several programs may start at once. The first one's key counts.
        let mut options = fs::OpenOptions::new();
        match options.write(true).create_new(true).open(&own) {
            Ok(mut file) => std::io::Write::write_all(&mut file, text.as_bytes())?,
            Err(_) => return Self::kept(folder),
        }
        let text = (key.verifying_key().to_public_key_pem(lines))
            .context("the public key was not written")?;
        fs::write(public, text)?;
        Ok(Self(key))
    }

    pub fn public(&self) -> String {
        hex(self.0.verifying_key().as_bytes())
    }

    pub fn sign(&self, record: usize, seal: &str) -> Signed {
        let Mark { key, signature } = self.mark(&text(record, seal));
        Signed {
            record,
            key,
            signature,
        }
    }

    pub fn mark(&self, text: &str) -> Mark {
        Mark {
            key: self.public(),
            signature: hex(&self.0.sign(text.as_bytes()).to_bytes()),
        }
    }
}

/// The signature of a short text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mark {
    pub key: String,
    pub signature: String,
}

impl Mark {
    pub fn holds(&self, text: &str) -> bool {
        let key = unhex(&self.key).and_then(|k| VerifyingKey::from_bytes(&k).ok());
        let signature = unhex(&self.signature).map(|s| Signature::from_bytes(&s));
        (key.zip(signature)).is_some_and(|(k, s)| k.verify_strict(text.as_bytes(), &s).is_ok())
    }
}

impl Signed {
    pub fn holds(&self, seal: &str) -> bool {
        let mark = Mark {
            key: self.key.clone(),
            signature: self.signature.clone(),
        };
        mark.holds(&text(self.record, seal))
    }
}

/// A public key from a file, or as it was printed.
pub fn public_key(given: &str) -> Result<String> {
    let given = given.trim();
    if given.len() == 64 && given.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Ok(given.to_ascii_lowercase());
    }
    let text = fs::read_to_string(given).with_context(|| format!("{given} could not be read"))?;
    let key = VerifyingKey::from_public_key_pem(&text);
    ensure!(key.is_ok(), "{given} is not a public key");
    Ok(key.map(|k| hex(k.as_bytes())).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_is_made_once_and_its_signatures_hold() {
        let folder = std::env::temp_dir().join(format!("synapse-key-{}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        let key = Key::kept(&folder).unwrap();
        assert_eq!(Key::kept(&folder).unwrap().public(), key.public());
        let public = beside(&folder).1;
        assert_eq!(
            public_key(&public.display().to_string()).unwrap(),
            key.public()
        );
        assert_eq!(public_key(&key.public()).unwrap(), key.public());
        // The private one is not taken for a public one.
        assert!(public_key(&beside(&folder).0.display().to_string()).is_err());

        let signed = key.sign(3, "abcd");
        assert!(signed.holds("abcd"));
        assert!(!signed.holds("abce"));
        let moved = Signed {
            record: 4,
            ..signed.clone()
        };
        assert!(!moved.holds("abcd"));
        let nonsense = Signed {
            signature: "é".into(),
            ..signed
        };
        assert!(!nonsense.holds("abcd"));
        fs::remove_dir_all(folder).unwrap();
    }
}
