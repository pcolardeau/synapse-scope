//! What this needs from Ollama.

use std::io::{BufRead, BufReader};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

use crate::replay::CONTEXT;

#[derive(Clone)]
pub struct Ollama {
    address: String,
    agent: ureq::Agent,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tag {
    pub name: String,
    pub size: u64,
    /// Changes when the model does.
    pub digest: String,
    pub details: Details,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Details {
    #[serde(default)]
    pub parameter_size: String,
    #[serde(default)]
    pub quantization_level: String,
}

/// More about one model.
pub struct Card {
    /// The checksum of its file of weights.
    pub file: String,
    /// It thinks before it answers, unless told not to.
    pub thinks: bool,
    pub chats: bool,
    /// Instructions that the maker packed with it. Ollama puts them before every chat.
    pub system: Option<String>,
    /// How it is built: the design, the number of layers, and their width.
    pub build: (String, u64, u64),
}

/// A token that Ollama wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct Written {
    pub piece: Vec<u8>,
    pub chance: f32,
    /// The likeliest tokens in its place.
    pub next: Vec<(String, f32)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Said {
    Token(Written),
    Done { speed: f32, cut: bool },
}

pub struct Wish {
    pub model: String,
    /// Exactly what the model reads.
    pub prompt: String,
    pub most: usize,
    /// Set to get the same reply every time. Otherwise the model's own settings hold.
    pub seed: Option<usize>,
}

pub fn agent() -> ureq::Agent {
    let tls = TlsConfig::builder()
        .provider(TlsProvider::NativeTls)
        .root_certs(RootCerts::PlatformVerifier)
        .build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_connect(Some(Duration::from_secs(10)))
        .http_status_as_error(false)
        .build()
        .into()
}

impl Ollama {
    pub fn new(address: &str) -> Self {
        let address = address.trim_end_matches('/');
        let address = match address.contains("://") {
            true => address.into(),
            false => format!("http://{address}"),
        };
        Self {
            address,
            agent: agent(),
        }
    }

    fn ask(&self, path: &str, body: Option<Value>) -> Result<impl std::io::Read + use<>> {
        let url = format!("{}{path}", self.address);
        let sent = match body {
            Some(body) => self
                .agent
                .post(&url)
                .content_type("application/json")
                .send(body.to_string()),
            None => self.agent.get(&url).call(),
        };
        let response = sent.with_context(|| {
            format!("Ollama does not answer at {}. Start it first", self.address)
        })?;
        let status = response.status();
        let mut reader = response.into_body().into_reader();
        if !status.is_success() {
            let reply: Value = serde_json::from_reader(&mut reader).unwrap_or_default();
            let reason = reply["error"].as_str().unwrap_or("no reason given");
            bail!("Ollama refused ({}): {reason}", status.as_u16());
        }
        Ok(reader)
    }

    pub fn models(&self) -> Result<Vec<Tag>> {
        #[derive(Deserialize)]
        struct Tags {
            models: Vec<Tag>,
        }
        let tags: Tags = serde_json::from_reader(self.ask("/api/tags", None)?)?;
        Ok(tags.models)
    }

    pub fn card(&self, model: &str) -> Result<Card> {
        let reply = self.ask("/api/show", Some(json!({ "model": model })))?;
        let reply: Value = serde_json::from_reader(reply)?;
        let recipe = reply["modelfile"].as_str().unwrap_or_default();
        let from = recipe.lines().filter(|l| l.starts_with("FROM "));
        // The line has a path that ends with the checksum.
        let mut files = from.filter_map(|l| l.rsplit_once("sha256").map(|(_, end)| end));
        let file = files.next().map(|f| f.trim_matches([':', '-', ' ', '"']));
        let can = |what: &str| {
            let list = reply["capabilities"].as_array();
            list.is_some_and(|l| l.iter().any(|c| c == what))
        };
        let about = &reply["model_info"];
        let design = about["general.architecture"].as_str().unwrap_or_default();
        let number = |what| about[format!("{design}.{what}")].as_u64().unwrap_or(0);
        let system = reply["system"].as_str().map(str::trim);
        Ok(Card {
            system: system.filter(|s| !s.is_empty()).map(String::from),
            build: (
                design.into(),
                number("block_count"),
                number("embedding_length"),
            ),
            file: file
                .context("Ollama did not say which file it uses")?
                .into(),
            thinks: can("thinking"),
            chats: can("completion"),
        })
    }

    /// Has a model carry on a text, and hands over each token. Stops early if `hear` returns
    /// `false`.
    pub fn write(&self, wish: &Wish, mut hear: impl FnMut(Said) -> bool) -> Result<()> {
        let mut options = json!({ "num_ctx": CONTEXT, "num_predict": wish.most });
        if let Some(seed) = wish.seed {
            options["seed"] = json!(seed);
            options["temperature"] = json!(0.7);
        }
        let body = json!({
            "model": wish.model,
            "prompt": wish.prompt,
            "raw": true,
            "stream": true,
            "logprobs": true,
            "top_logprobs": 5,
            "options": options,
        });
        for line in BufReader::new(self.ask("/api/generate", Some(body))?).lines() {
            for said in parse(&line.context("Ollama stopped answering")?)? {
                let done = matches!(said, Said::Done { .. });
                if !hear(said) || done {
                    return Ok(());
                }
            }
        }
        bail!("Ollama stopped in the middle of its reply")
    }
}

#[derive(Deserialize)]
struct Line {
    error: Option<String>,
    #[serde(default)]
    done: bool,
    done_reason: Option<String>,
    #[serde(default)]
    logprobs: Vec<Chance>,
    #[serde(default)]
    eval_count: f64,
    #[serde(default)]
    eval_duration: f64,
}

#[derive(Deserialize)]
struct Chance {
    token: String,
    logprob: f32,
    bytes: Option<Vec<u8>>,
    #[serde(default)]
    top_logprobs: Vec<Chance>,
}

fn parse(line: &str) -> Result<Vec<Said>> {
    let line: Line = serde_json::from_str(line).context("Ollama sent something unexpected")?;
    if let Some(error) = line.error {
        bail!("Ollama failed: {error}");
    }
    let tokens = line.logprobs.into_iter().map(|c| {
        let next = c.top_logprobs.into_iter();
        Said::Token(Written {
            piece: c.bytes.unwrap_or_else(|| c.token.into_bytes()),
            chance: c.logprob.exp(),
            next: next.map(|t| (t.token, t.logprob.exp())).collect(),
        })
    });
    let mut said: Vec<Said> = tokens.collect();
    if line.done {
        said.push(Said::Done {
            speed: (line.eval_count / (line.eval_duration / 1e9).max(1e-9)) as f32,
            cut: line.done_reason.as_deref() == Some("length"),
        });
    }
    Ok(said)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_is_understood() {
        let line = r#"{"response":"12","done":false,"logprobs":[{"token":"12","logprob":0.0,"bytes":[49,50],"top_logprobs":[{"token":"12","logprob":0.0,"bytes":[49,50]}]}]}"#;
        let expected = Said::Token(Written {
            piece: b"12".to_vec(),
            chance: 1.0,
            next: vec![("12".into(), 1.0)],
        });
        assert_eq!(parse(line).unwrap(), [expected]);
        let line = r#"{"response":"","done":true,"done_reason":"length","eval_count":20,"eval_duration":500000000}"#;
        let expected = Said::Done {
            speed: 40.0,
            cut: true,
        };
        assert_eq!(parse(line).unwrap(), [expected]);
        assert!(parse(r#"{"error":"no memory"}"#).is_err());
        assert!(parse("?").is_err());
    }
}
