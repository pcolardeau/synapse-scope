//! Checks a signature in the OpenSSF Model Signing format: which key signed the list of files, and
//! whether the files are the ones on it.
//!
//! Only signatures by a bare key are followed to who made them. One made with a certificate or
//! through Sigstore has its list compared, and is then said to be unsettled, because anybody could
//! have written that list.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use p256::ecdsa::signature::Verifier;
use p256::pkcs8::DecodePublicKey;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use synapse_protocol::local::Outcome;

use crate::sign::hex;

const PAYLOAD: &str = "application/vnd.in-toto+json";
/// Left out by the format itself, at the top of a folder.
const LEFT_OUT: [&str; 5] = [
    ".git",
    ".gitignore",
    ".gitattributes",
    ".github",
    ".gitmodules",
];
/// A list of files is small. This is far more than any needs.
const LARGEST: u64 = 64 << 20;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Bundle {
    media_type: String,
    verification_material: serde_json::Map<String, serde_json::Value>,
    dsse_envelope: Envelope,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Envelope {
    payload: String,
    payload_type: String,
    signatures: Vec<Signature>,
}

#[derive(Deserialize)]
struct Signature {
    sig: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Statement {
    #[serde(rename = "_type")]
    kind: String,
    subject: Vec<Subject>,
    predicate_type: String,
    predicate: Predicate,
}

#[derive(Deserialize)]
struct Subject {
    digest: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Predicate {
    resources: Vec<Resource>,
    serialization: Serialization,
}

#[derive(Deserialize)]
struct Resource {
    name: String,
    digest: String,
    algorithm: String,
}

#[derive(Deserialize)]
struct Serialization {
    method: String,
    hash_type: String,
    #[serde(default)]
    shard_size: Option<u64>,
    #[serde(default)]
    ignore_paths: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Signer {
    /// The key that was given signed it.
    ThisKey,
    /// It did not, or what it signed was changed.
    NotThisKey,
    /// No key was given to check it with.
    NoKeyGiven,
    /// It was made with a certificate or through Sigstore, which this does not follow.
    NotFollowed,
}

/// What checking a signature came to.
#[derive(Debug, PartialEq, Serialize)]
pub struct Proof {
    pub signer: Signer,
    /// Files that are as they are listed.
    pub same: usize,
    /// Listed files that are different here, and those that are not here.
    pub changed: Vec<String>,
    pub missing: Vec<String>,
    /// Files here that are not listed.
    pub unlisted: Vec<String>,
    /// Files here that the list, or the format, says to leave out.
    pub left_out: Vec<String>,
}

impl Proof {
    pub fn outcome(&self) -> Outcome {
        let differs = [&self.changed, &self.missing, &self.unlisted];
        if self.signer == Signer::NotThisKey || differs.iter().any(|list| !list.is_empty()) {
            Outcome::Alarm
        } else if self.signer == Signer::ThisKey {
            Outcome::AllMatch
        } else {
            Outcome::Unsettled
        }
    }

    pub fn headline(&self) -> &'static str {
        match (self.outcome(), self.signer) {
            (_, Signer::NotThisKey) => {
                "This signature does not hold for that key. Another key made it, or what it signed was changed."
            }
            (Outcome::AllMatch, _) => "That key signed these files, and they match.",
            (Outcome::Alarm, _) => "These are not the files that were signed.",
            (_, Signer::NoKeyGiven) => {
                "The files match the list, but anybody could have made it. Give the public key of whoever should have signed."
            }
            _ => {
                "The files match the list, but who signed it was not checked: it was signed with a certificate or through Sigstore, and this program only follows bare keys."
            }
        }
    }
}

/// The bytes that are signed, by the rules of DSSE.
fn signed_bytes(payload: &[u8]) -> Vec<u8> {
    let mut all = format!("DSSEv1 {} {PAYLOAD} {} ", PAYLOAD.len(), payload.len()).into_bytes();
    all.extend(payload);
    all
}

/// Whether this key, on any of the three curves of the format, made this signature.
fn holds(key: &str, bytes: &[u8], signature: &[u8]) -> Result<bool> {
    if let Ok(key) = p256::ecdsa::VerifyingKey::from_public_key_pem(key) {
        let signature = p256::ecdsa::Signature::from_der(signature);
        return Ok(signature.is_ok_and(|s| key.verify(bytes, &s).is_ok()));
    }
    if let Ok(key) = p384::ecdsa::VerifyingKey::from_public_key_pem(key) {
        let signature = p384::ecdsa::Signature::from_der(signature);
        return Ok(signature.is_ok_and(|s| key.verify(bytes, &s).is_ok()));
    }
    if let Ok(key) = p521::ecdsa::VerifyingKey::from_public_key_pem(key) {
        let signature = p521::ecdsa::Signature::from_der(signature);
        return Ok(signature.is_ok_and(|s| key.verify(bytes, &s).is_ok()));
    }
    bail!("the key is not a public key on the curves P-256, P-384 or P-521")
}

/// Every file under a folder by its name in the list. Links are not followed.
fn walk(folder: &Path, under: &str, found: &mut BTreeMap<String, PathBuf>) -> Result<()> {
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_str().context("a file name is not proper text")?;
        let (name, kind) = (format!("{under}{name}"), entry.file_type()?);
        ensure!(
            !kind.is_symlink(),
            "{name:?} is a link, and links are not followed"
        );
        if kind.is_dir() {
            walk(&entry.path(), &format!("{name}/"), found)?;
        } else {
            found.insert(name, entry.path());
        }
    }
    Ok(())
}

fn covers(path: &str, name: &str) -> bool {
    let path = path.trim_end_matches('/');
    let rest = name.strip_prefix(path);
    !path.is_empty() && rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// The checksums of a file in the pieces that the list has it in, with their names.
fn pieces(name: &str, path: &Path, size: Option<u64>) -> Result<Vec<(String, String)>> {
    let file = File::open(path).with_context(|| format!("{name:?} could not be read"))?;
    let total = file.metadata()?.len();
    let mut file = BufReader::with_capacity(1 << 20, file);
    let mut sum = |most: u64| -> Result<String> {
        let mut hasher = Sha256::new();
        let mut left = most;
        while left > 0 {
            let ready = file.fill_buf()?;
            let some = (ready.len() as u64).min(left) as usize;
            if some == 0 {
                break;
            }
            hasher.update(&ready[..some]);
            file.consume(some);
            left -= some as u64;
        }
        Ok(hex(&hasher.finalize()))
    };
    let Some(size) = size else {
        return Ok(vec![(name.into(), sum(u64::MAX)?)]);
    };
    // Some signers leave an empty file out, and some list it as one empty piece.
    let mut all = Vec::new();
    let mut from = 0;
    while from < total || (total == 0 && all.is_empty()) {
        let to = from.saturating_add(size).min(total);
        all.push((format!("{name}:{from}:{to}"), sum(to - from)?));
        from = to;
    }
    Ok(all)
}

/// Checks the files at `model`, a file or a folder, against a signature. `ignore` are further paths
/// to leave out, and `extra` allows files that are not listed.
pub fn check(
    model: &Path,
    signature: &Path,
    key: Option<&str>,
    ignore: &[String],
    extra: bool,
) -> Result<Proof> {
    let mut bytes = Vec::new();
    let file = File::open(signature)
        .with_context(|| format!("no signature at {}", signature.display()))?;
    file.take(LARGEST + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= LARGEST,
        "the signature is far too large"
    );
    let bundle: Bundle = serde_json::from_slice(&bytes)
        .context("this is not a signature in the OpenSSF Model Signing format")?;
    let envelope = &bundle.dsse_envelope;
    ensure!(
        (bundle.media_type).starts_with("application/vnd.dev.sigstore.bundle"),
        "this is not a signature in the OpenSSF Model Signing format"
    );
    ensure!(
        envelope.payload_type == PAYLOAD,
        "it signs something other than a list of files"
    );
    ensure!(
        envelope.signatures.len() == 1,
        "it must have exactly one signature"
    );
    let payload = (STANDARD.decode(&envelope.payload)).context("its list is damaged")?;
    let made = STANDARD.decode(&envelope.signatures[0].sig);
    let made = made.context("its signature is damaged")?;

    let by_key = bundle.verification_material.contains_key("publicKey");
    let signer = match key {
        _ if !by_key => Signer::NotFollowed,
        None => Signer::NoKeyGiven,
        Some(key) if holds(key, &signed_bytes(&payload), &made)? => Signer::ThisKey,
        Some(_) => Signer::NotThisKey,
    };
    let mut proof = Proof {
        signer,
        same: 0,
        changed: Vec::new(),
        missing: Vec::new(),
        unlisted: Vec::new(),
        left_out: Vec::new(),
    };
    if signer == Signer::NotThisKey {
        // Nothing in its list is worth comparing.
        return Ok(proof);
    }

    let statement: Statement = serde_json::from_slice(&payload)
        .context("its list is not one that this program knows. Versions before 0.3 differ")?;
    ensure!(
        statement.kind == "https://in-toto.io/Statement/v1"
            && statement.predicate_type == "https://model_signing/signature/v1.0",
        "its list is of a kind that this program does not know"
    );
    let (listed, how) = (
        &statement.predicate.resources,
        &statement.predicate.serialization,
    );
    ensure!(!listed.is_empty(), "its list is empty");
    ensure!(
        how.hash_type == "sha256" && listed.iter().all(|one| one.algorithm == "sha256"),
        "it uses checksums other than SHA-256, which this program does not check"
    );
    let size = match (how.method.as_str(), how.shard_size) {
        ("files", _) => None,
        ("shards", Some(size)) if size > 0 => Some(size),
        _ => bail!("it lists files in a way that this program does not know"),
    };
    // The list has a checksum of its own, over the checksums in it.
    let mut whole = Sha256::new();
    let mut left = BTreeMap::new();
    for one in listed {
        let digest =
            crate::sign::unhex::<32>(&one.digest).context("a checksum in it is damaged")?;
        whole.update(digest);
        let twice = left.insert(one.name.as_str(), hex(&digest)).is_some();
        ensure!(!twice, "it lists {:?} twice", one.name);
    }
    let whole = hex(&whole.finalize());
    ensure!(
        statement.subject.len() == 1
            && (statement.subject[0].digest.get("sha256")).is_some_and(|sum| *sum == whole),
        "the checksum of its list is wrong"
    );

    // Names from the list are only ever looked up among the files that are here, never opened.
    let mut here = BTreeMap::new();
    if model.is_dir() {
        walk(model, "", &mut here)?;
    } else {
        let name = model.file_name().and_then(|n| n.to_str());
        let name = name.context("the name of the model is not proper text")?;
        // Early versions call a single file a dot.
        let name = if left.keys().any(|n| *n == "." || n.starts_with(".:")) {
            "."
        } else {
            name
        };
        here.insert(name.into(), model.to_path_buf());
    }
    let own = fs::canonicalize(signature)?;
    let mut seen = BTreeSet::new();
    for (name, path) in &here {
        if fs::canonicalize(path)? == own {
            continue;
        }
        let known = left.contains_key(name.as_str())
            || (size.is_some() && left.keys().any(|n| n.starts_with(&format!("{name}:"))));
        let skipped = (how.ignore_paths.iter().map(String::as_str))
            .chain(ignore.iter().map(String::as_str))
            .chain(LEFT_OUT)
            .any(|path| covers(path, name));
        // A file that is on the list is checked, whatever else is said about it.
        if !known && skipped {
            proof.left_out.push(name.clone());
            continue;
        }
        if !known {
            if !extra && !(size.is_some() && fs::metadata(path)?.len() == 0) {
                proof.unlisted.push(name.clone());
            } else {
                proof.left_out.push(name.clone());
            }
            continue;
        }
        let mut same = true;
        for (piece, sum) in pieces(name, path, size)? {
            same &= left.get(piece.as_str()) == Some(&sum);
            seen.insert(piece);
        }
        // Pieces past the end of what is here.
        if size.is_some() {
            for piece in left.keys().filter(|n| is_piece_of(n, name)) {
                same &= seen.contains(*piece);
                seen.insert((*piece).into());
            }
        }
        if same {
            proof.same += 1;
        } else {
            proof.changed.push(name.clone());
        }
    }
    let gone = left.keys().filter(|name| !seen.contains(**name));
    proof.missing = gone.map(|name| (*name).to_string()).collect();
    Ok(proof)
}

/// Whether a name in the list is `name`, a colon, and two numbers.
fn is_piece_of(listed: &str, name: &str) -> bool {
    let rest = listed.strip_prefix(name).and_then(|r| r.strip_prefix(':'));
    let numbers = rest.and_then(|r| r.split_once(':'));
    let number = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    numbers.is_some_and(|(from, to)| number(from) && number(to))
}

#[cfg(test)]
mod tests {
    use p256::ecdsa::SigningKey;
    use p256::ecdsa::signature::Signer as _;
    use p256::pkcs8::EncodePublicKey;
    use serde_json::json;

    use super::*;

    /// Signed by version 1.1.0 of the project's own tool. From the fixtures of the conformance
    /// suite of the OpenSSF Model Signing specification, under the Apache License 2.0.
    const REAL: &str = include_str!("samples/oms-key.sig");
    const REAL_KEY: &str = include_str!("samples/oms-key.pem");

    struct Bench(PathBuf);

    impl Bench {
        fn new(name: &str) -> Self {
            let folder =
                std::env::temp_dir().join(format!("synapse-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&folder);
            fs::create_dir_all(folder.join("m/sub")).unwrap();
            Self(folder)
        }

        fn put(&self, name: &str, text: &str) {
            fs::write(self.0.join("m").join(name), text).unwrap();
        }

        fn check(&self, key: Option<&str>) -> Result<Proof> {
            check(
                &self.0.join("m"),
                &self.0.join("m/model.sig"),
                key,
                &[],
                false,
            )
        }
    }

    impl Drop for Bench {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_signature_of_the_reference_tool_is_followed() {
        let bench = Bench::new("oms-real");
        bench.put("signme-1", "signme-1\n");
        bench.put("signme-2", "signme-2");
        bench.put("ignore-me", "");
        bench.put("model.sig", REAL);
        let proof = bench.check(Some(REAL_KEY)).unwrap();
        assert_eq!((proof.outcome(), proof.same), (Outcome::AllMatch, 2));
        assert_eq!(proof.left_out, ["ignore-me"]);
        assert_eq!(bench.check(None).unwrap().outcome(), Outcome::Unsettled);

        bench.put("signme-1", "signme-1 \n");
        let proof = bench.check(Some(REAL_KEY)).unwrap();
        assert_eq!(
            (proof.outcome(), proof.changed),
            (Outcome::Alarm, vec!["signme-1".into()])
        );
        fs::remove_file(bench.0.join("m/signme-1")).unwrap();
        bench.put("sub/more.bin", "x");
        let proof = bench.check(Some(REAL_KEY)).unwrap();
        assert_eq!(
            (proof.missing, proof.unlisted),
            (vec!["signme-1".into()], vec!["sub/more.bin".into()])
        );
        assert!(bench.check(Some("nothing")).is_err());
    }

    /// Signs a list for `a` (ten bytes) in pieces of four.
    fn signed(change: impl Fn(&mut serde_json::Value)) -> (String, String) {
        let key = SigningKey::from_slice(&[7; 32]).unwrap();
        let sum = |text: &str| Sha256::digest(text.as_bytes());
        let parts = [
            ("a:0:4", sum("0123")),
            ("a:4:8", sum("4567")),
            ("a:8:10", sum("89")),
        ];
        let mut whole = Sha256::new();
        parts.iter().for_each(|(_, sum)| whole.update(sum));
        let mut list = json!({
            "_type": "https://in-toto.io/Statement/v1",
            "subject": [{ "name": "m", "digest": { "sha256": hex(&whole.finalize()) } }],
            "predicateType": "https://model_signing/signature/v1.0",
            "predicate": {
                "serialization": { "method": "shards", "shard_size": 4, "hash_type": "sha256", "allow_symlinks": false },
                "resources": parts.map(|(name, sum)| json!({ "name": name, "digest": hex(&sum), "algorithm": "sha256" })),
            },
        });
        change(&mut list);
        let payload = list.to_string().into_bytes();
        let made: p256::ecdsa::Signature = key.sign(&signed_bytes(&payload));
        let bundle = json!({
            "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
            "verificationMaterial": { "publicKey": { "hint": "" } },
            "dsseEnvelope": {
                "payload": STANDARD.encode(payload),
                "payloadType": PAYLOAD,
                "signatures": [{ "sig": STANDARD.encode(made.to_der()) }],
            },
        });
        let public = key.verifying_key().to_public_key_pem(Default::default());
        (bundle.to_string(), public.unwrap())
    }

    #[test]
    fn files_in_pieces_are_checked_to_their_end() {
        let bench = Bench::new("oms-parts");
        let (signature, key) = signed(|_| ());
        bench.put("model.sig", &signature);
        for (text, outcome) in [
            ("0123456789", Outcome::AllMatch),
            ("01234567", Outcome::Alarm),
            ("0123456789a", Outcome::Alarm),
            ("0123x56789", Outcome::Alarm),
            ("", Outcome::Alarm),
        ] {
            bench.put("a", text);
            assert_eq!(
                bench.check(Some(&key)).unwrap().outcome(),
                outcome,
                "{text}"
            );
        }
        bench.put("a", "0123456789");
        let proof = bench.check(Some(REAL_KEY)).unwrap();
        assert_eq!(
            (proof.signer, proof.outcome()),
            (Signer::NotThisKey, Outcome::Alarm)
        );
    }

    #[test]
    fn a_list_that_is_not_right_is_turned_down_even_if_it_is_signed() {
        let bench = Bench::new("oms-bad");
        bench.put("a", "0123456789");
        type Change = fn(&mut serde_json::Value);
        let changes: [Change; 7] = [
            |l| l["_type"] = "https://in-toto.io/Statement/v0.1".into(),
            |l| l["predicateType"] = "https://example.com/other".into(),
            |l| l["predicate"]["resources"] = json!([]),
            |l| {
                drop(
                    l["predicate"]
                        .as_object_mut()
                        .unwrap()
                        .remove("serialization"),
                )
            },
            |l| l["predicate"]["serialization"]["hash_type"] = "blake2b".into(),
            |l| l["predicate"]["serialization"]["shard_size"] = 0.into(),
            |l| l["subject"][0]["digest"]["sha256"] = "00".repeat(32).into(),
        ];
        for (at, change) in changes.into_iter().enumerate() {
            let (signature, key) = signed(change);
            bench.put("model.sig", &signature);
            assert!(bench.check(Some(&key)).is_err(), "{at}");
        }
        for text in ["", "{\"garbage\": true}", &REAL[..100]] {
            bench.put("model.sig", text);
            assert!(bench.check(Some(REAL_KEY)).is_err());
        }
    }
}
