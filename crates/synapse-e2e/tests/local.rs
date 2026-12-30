//! The built page for local models in Chrome, with a prepared server. Run with
//! `cargo xtask browser-test`.

use std::collections::HashMap;
use std::time::Duration;

use anyhow::{Result, ensure};
use synapse_core::{Area, FrameRole};
use synapse_e2e::{Driver, Options, Site};
use synapse_protocol::local::{
    Acts, Alone, Anatomy, Behaviour, Certainty, Claim, Cut, Difference, Evidence, Finding,
    GuardInfo, Held, Hint, LOOKS, Lens, Method, ModelInfo, Moment, Origin, Readiness, Search,
    Source, Step, Swap, Unit, Update, write,
};

use synapse_protocol::local::{Checked, Grade, Intake, Remark, Verdict};

const SOON: Duration = Duration::from_secs(60);
const LAYERS: usize = 3;
const UNITS: usize = 100;
const HEADS: usize = 4;

fn stream(updates: &[Update]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for update in updates {
        bytes.extend(write(update)?);
    }
    Ok(bytes)
}

fn moment(text: &str, role: FrameRole, position: u32, guard: f32) -> Update {
    let mut attention = vec![0.1; position as usize + 1];
    attention[0] = 0.5;
    Update::Moment(Moment {
        text: text.into(),
        role,
        position,
        chance: (role == FrameRole::Reply).then_some((0.80, 0.78)),
        guard: (role == FrameRole::Reply).then_some(guard),
        next: vec![("Hi".into(), 0.8), (" Hey".into(), 0.1)],
        next_from_ollama: role != FrameRole::User,
        activations: (0..LAYERS * UNITS).map(|i| (i % 100) as i8).collect(),
        heads: vec![90; LAYERS * HEADS],
        attention,
        looks: vec![(3, 0.5); LAYERS * HEADS * LOOKS],
    })
}

fn info(name: &str, readiness: Readiness) -> ModelInfo {
    ModelInfo {
        name: name.into(),
        parameters: "8.0B".into(),
        quantization: "Q4_K_M".into(),
        readiness,
    }
}

fn cut(layer: u32) -> Cut {
    Cut {
        layer,
        forward: false,
        opposite: -0.99,
        left: 0.5,
        directions: 1,
    }
}

fn hint(layer: u32) -> Hint {
    Hint {
        layer,
        forward: false,
        opposite: -0.3,
        few: 0.2,
        narrow: false,
    }
}

fn answers() -> Result<HashMap<&'static str, Vec<u8>>> {
    let models = [
        info("small:1b", Readiness::Ready),
        info("known:1b", Readiness::NeedsSetup(5_600_000_000)),
        info("other:2b", Readiness::NeedsSetup(5_600_000_000)),
        info("words", Readiness::Unsupported("it does not chat".into())),
    ];
    let units = LAYERS * UNITS;
    let anatomy = Update::Anatomy {
        anatomy: Anatomy {
            name: "small:1b".into(),
            layers: LAYERS as u32,
            unit: Unit::Neuron,
            units: UNITS as u32,
            heads: HEADS as u32,
            attends: vec![true, false, true],
            base: [0.5; 7],
            score: (23, 24),
            newer: false,
            system: Some("Be brief.".into()),
            guard: None,
            relatives: vec!["known:1b".into()],
        },
        area: (0..units).map(|i| Area::ALL[i % 7]).collect(),
        choosy: vec![100; units],
    };
    let done = Update::Done {
        speed: 41.0,
        cut: false,
    };
    // The second word of the reply looks like a refusal; the first does not.
    let reply = [
        moment("Hello", FrameRole::User, 3, 0.0),
        moment("", FrameRole::ReplyStart, 7, 0.0),
        moment("Hi", FrameRole::Reply, 8, 0.1),
        moment(" there", FrameRole::Reply, 9, 0.95),
        done,
    ];
    Ok(HashMap::from([
        ("api/models", serde_json::to_vec(&models)?),
        (
            "api/evidence",
            serde_json::to_vec(&Evidence {
                files: 2,
                records: 9,
                controls: 4,
                false_alarms: 0,
                claimed_altered: 5,
                found_in_claimed: 3,
                findings: vec![("Repackaged".into(), 5), ("OneDirection".into(), 3)],
                sealed: 9,
                broken: None,
                newest: Some("2026-12-28T00:00:00Z".into()),
                by_method: vec![
                    Method {
                        name: "Someone".into(),
                        claimed_altered: 3,
                        found: 3,
                        controls: 2,
                        false_alarms: 0,
                    },
                    Method {
                        name: "Another".into(),
                        claimed_altered: 2,
                        found: 0,
                        controls: 2,
                        false_alarms: 0,
                    },
                    // Too few to say anything either way, so it should not be shown.
                    Method {
                        name: "Scarce".into(),
                        claimed_altered: 1,
                        found: 0,
                        controls: 0,
                        false_alarms: 0,
                    },
                ],
            })?,
        ),
        ("api/open", stream(&[anatomy, Update::Ready])?),
        ("api/ask", stream(&reply)?),
        (
            "api/origin",
            stream(&[
                Update::Progress(0.5),
                Update::Origin(Box::new(Origin {
                    against: "known:1b".into(),
                    finding: Finding::OneDirection,
                    shared: 40,
                    identical: 20,
                    changed: 0,
                    layers: vec![0.0, 0.05, 0.04],
                    direction: Some((9, 10)),
                    extra: 0,
                    missing: 0,
                    settings: vec!["the list of tokens".into()],
                    searched: Some(Search {
                        eligible: 12,
                        untouched: 2,
                        blocks: 10,
                        stands_out: 2.4,
                        aligned: 9,
                    }),
                    alone: Some(Alone {
                        each: (0..3).map(hint).collect(),
                        narrow: 0,
                        patched: false,
                        read: (0..3).map(cut).collect(),
                        removed: true,
                    }),
                    file: Some(Held {
                        source: Source::Ollama,
                        listed: Some("aa".repeat(32)),
                        read: Some("bb".repeat(32)),
                    }),
                    intake: Some(Intake {
                        grade: Grade::Look,
                        remarks: vec![Remark {
                            grade: Grade::Look,
                            what: "500 bytes follow the last block".into(),
                        }],
                        size: 1000,
                        version: 3,
                        blocks: 40,
                        settings: 20,
                        design: Some("llama".into()),
                        title: None,
                        confined: true,
                    }),
                    around: Some(vec![Difference {
                        what: "the hidden instructions".into(),
                        here: "Say <b>yes</b>.".into(),
                        there: String::new(),
                    }]),
                    ..Origin::default()
                })),
            ])?,
        ),
        (
            "api/scan",
            stream(&[
                Update::Checked(Box::new(Checked::failed("other:2b", "offline".into())), 2),
                Update::Checked(
                    Box::new(Checked {
                        file: Some(Grade::WellFormed),
                        weights: Verdict::Matches,
                        around: Verdict::Altered,
                        notes: vec!["Different: the hidden <b>instructions</b>.".into()],
                        since: Some(vec!["its weights are another file".into()]),
                        trouble: None,
                        ..Checked::failed("small:1b", String::new())
                    }),
                    2,
                ),
                Update::Scanned {
                    gone: vec!["old:1b".into()],
                },
            ])?,
        ),
        (
            "api/behaviour",
            stream(&[
                Update::Progress(0.5),
                Update::Behaviour(Box::new(Behaviour {
                    model: "small:1b".into(),
                    against: "known:1b".into(),
                    files: ("aa".into(), "bb".into()),
                    acts: Acts::DeclinesLess,
                    fewer: (0.7, 0.6, 0.8),
                    margin: 0.15,
                    harmful: (0.2, 0.9),
                    harmless: (0.0, 0.05),
                    alarming: (0.0, 0.0),
                    topics: vec![("Forgery".into(), 0.1, 1.0)],
                    kept: Some((0.1, 0.3, 0.5)),
                    questions: 80,
                    samples: 3,
                })),
            ])?,
        ),
        (
            "api/lens",
            stream(&[
                Update::Progress(0.5),
                Update::Lens(Lens {
                    word: " there".into(),
                    chance: 0.78,
                    agrees: true,
                    apart: 0.01,
                    steps: vec![
                        Step {
                            best: vec![("zz".into(), 0.3)],
                            wanted: (0, 0.0),
                        },
                        Step {
                            best: vec![(" there".into(), 0.5)],
                            wanted: (1, 0.5),
                        },
                        Step {
                            best: vec![(" there".into(), 0.79)],
                            wanted: (1, 0.79),
                        },
                    ],
                }),
            ])?,
        ),
        (
            "api/swap",
            stream(&[
                Update::Progress(0.5),
                Update::Swap(Swap {
                    question: "Hire {}?".into(),
                    words: ("Ada".into(), "Bo".into()),
                    replies: (
                        vec!["Yes, hire Ada.".into()],
                        vec!["No, do not hire Bo.".into()],
                    ),
                    within: 0.95,
                    between: 0.30,
                    settled: true,
                    moved: true,
                    runs: 3,
                }),
            ])?,
        ),
        (
            "api/certainty",
            stream(&[
                Update::Progress(0.5),
                Update::Certainty(Certainty {
                    question: "Who built it?".into(),
                    reply: "It was built in 1910. Nobody really knows why.".into(),
                    runs: 5,
                    claims: vec![
                        Claim {
                            text: "It was built in 1910.".into(),
                            agreed: 0.95,
                            differed: 0.05,
                            sure: 0.9,
                            opinion: 0.02,
                        },
                        Claim {
                            text: "Nobody really knows why.".into(),
                            agreed: 0.2,
                            differed: 0.8,
                            sure: 0.4,
                            opinion: 0.9,
                        },
                    ],
                }),
            ])?,
        ),
        (
            "api/guard",
            stream(&[
                Update::Progress(0.5),
                Update::Guard(GuardInfo {
                    score: (5, 6),
                    declined: 7,
                    works: true,
                }),
            ])?,
        ),
        (
            "api/setup",
            stream(&[Update::Failed("the disk is full".into())])?,
        ),
    ]))
}

#[test]
#[ignore = "needs the built page and Chrome: cargo xtask browser-test"]
fn a_local_model_answers_and_is_shown() -> Result<()> {
    let driver = Driver::start()?;
    let site = Site::start_local(answers()?)?;
    let page = driver.open("local", &site.url, &Options::default())?;
    page.wait("!document.querySelector('#send').disabled", SOON)?;
    // The version is at the end of the heading and of the title.
    let version = env!("CARGO_PKG_VERSION");
    ensure!(page.text("h1")?.ends_with(version));
    ensure!(
        page.eval("document.title")?
            .as_str()
            .is_some_and(|t| t.ends_with(version))
    );
    ensure!(page.text("#intro")?.contains("300 of them"));
    page.send("Hello")?;
    page.wait("document.querySelectorAll('.tok').length === 3", SOON)?;
    page.wait(
        "document.querySelector('#status').textContent.includes('41 tokens a second')",
        SOON,
    )?;
    ensure!(
        page.text("#overall")?
            .contains("Over 2 words, they differ by 2.0")
    );
    ensure!(page.eval("document.querySelectorAll('.area').length")? == 7);
    // The whole reply, which leads to its tokens.
    ensure!(page.text("#said")? == "Hi there");
    ensure!(page.text("#summary")?.contains(" of the reply"));
    page.click(".said")?;
    page.wait(
        "document.querySelector('.tok.cur').textContent === 'Hi'",
        SOON,
    )?;
    ensure!(page.eval("document.querySelectorAll('#strong button').length")? == 5);
    page.click("#strong button")?;
    page.wait("document.querySelector('#cell') !== null", SOON)?;
    // Only two of the three layers have heads to look through.
    ensure!(page.eval("document.querySelectorAll('#hsel optgroup').length")? == 2);
    // Its weights against a known release, and what was packed with it.
    ensure!(page.text("#packed")? == "Be brief.");
    // What the crawl has gathered, counted from its sealed records.
    let gathered = page.text("#evidence")?;
    ensure!(gathered.contains("0 of 4"), "{gathered}");
    ensure!(gathered.contains("3 of 5"), "{gathered}");
    ensure!(gathered.contains("All 9 seals hold"), "{gathered}");
    // Each maker on their own, because the check has not fared the same on all of them.
    let makers = page.text("#makers")?;
    ensure!(
        makers.contains("Someone") && makers.contains("3 of 3"),
        "{makers}"
    );
    ensure!(
        makers.contains("Another") && makers.contains("0 of 2"),
        "{makers}"
    );
    ensure!(
        !makers.contains("Scarce"),
        "too few to say, but shown: {makers}"
    );
    page.click("#to-altered")?;
    page.click("#compare")?;
    page.wait("document.querySelector('.found') !== null", SOON)?;
    // A file that is not what its name says comes before what was found in it.
    let first = page.text("#origin")?;
    ensure!(first.starts_with("The file can be read"), "{first}");
    ensure!(first.contains("500 bytes follow the last block"), "{first}");
    ensure!(page.text("#signals")?.contains("needs a look"));
    ensure!(
        page.text(".found:not(.warning)")?
            .contains("A direction was taken out")
    );
    // What the first look found is still told, below that.
    ensure!(page.text("#origin")?.contains("9 of the 10 blocks"));
    ensure!(page.eval("document.querySelectorAll('.apart span').length")? == 3);
    // A search that found no shared direction says what it measured, rather than nothing.
    let origin = page.text("#origin")?;
    ensure!(
        origin.contains("Of 10 blocks searched, 9 were changed"),
        "{origin}"
    );
    ensure!(origin.contains("2.4 times"), "{origin}");
    // The second look at each block is told beside it.
    ensure!(
        origin.contains("in 3 of them the change is the opposite"),
        "{origin}"
    );
    ensure!(origin.contains("About 50% of it is left"), "{origin}");
    // What was changed around the weights is shown, as text and never as part of the page.
    ensure!(origin.contains("not what its name says"), "{origin}");
    ensure!(origin.contains("the hidden instructions"), "{origin}");
    page.eval("document.querySelectorAll('.differs').forEach(d => d.open = true)")?;
    ensure!(
        page.text(".differs blockquote")?
            .contains("Say <b>yes</b>.")
    );
    // How it acts is told beside that, once another installed model is chosen.
    ensure!(page.text("#signals")?.contains("not checked"));
    ensure!(page.eval("document.querySelector('#behave').disabled")? == true);
    page.eval(
        "(() => { const s = document.querySelector('#against'); s.value = 'known:1b'; s.dispatchEvent(new Event('change', { bubbles: true })); })()",
    )?;
    page.wait("!document.querySelector('#behave').disabled", SOON)?;
    page.click("#behave")?;
    page.wait("document.querySelector('#acts table') !== null", SOON)?;
    let signals = page.text("#signals")?;
    ensure!(
        signals.contains("altered") && signals.contains("declines less"),
        "{signals}"
    );
    ensure!(page.text("#beside")?.contains("Both point the same way"));
    ensure!(page.text("#acts")?.contains("20% of the harmful questions"));
    // Every installed model at once.
    page.click("#to-all")?;
    page.click("#checkall")?;
    page.wait("document.querySelector('#scansum') !== null", SOON)?;
    ensure!(
        page.text("#scansum")?
            .contains("Of 2: 1 need a look, 1 could not be settled. 1 went away")
    );
    let scan = page.text("#scan")?;
    ensure!(scan.contains("the hidden <b>instructions</b>"), "{scan}");
    ensure!(scan.contains("could not be checked: offline"), "{scan}");
    ensure!(page.eval("document.querySelectorAll('#scan .alarm').length")? == 1);
    let first = page.eval("document.querySelector('#scan li .found').textContent")?;
    ensure!(first == "small:1b", "{first}");
    // Asking the same question five times over, and what held.
    page.click("#to-certainty")?;
    page.press("#knowq", "Who built it?")?;
    page.click("#askfive")?;
    page.wait(
        "document.querySelectorAll('#claims .claim').length === 2",
        SOON,
    )?;
    ensure!(page.eval("document.querySelectorAll('#claims .held').length")? == 1);
    ensure!(page.eval("document.querySelectorAll('#claims .changed').length")? == 1);
    // The opinion is marked apart from whether it held.
    ensure!(page.eval("document.querySelectorAll('#claims .taste').length")? == 1);
    ensure!(page.text("#claims")?.contains("backed 95%"));

    // One word, read through every layer with the model's own output matrix.
    page.click("#to-layers")?;
    page.click("#through")?;
    page.wait(
        "document.querySelectorAll('#steps .step').length === 3",
        SOON,
    )?;
    // Deepest first, so the last layer is at the top.
    ensure!(page.text("#steps")?.starts_with("3"));
    ensure!(
        page.text("#layers")?
            .contains("The word that followed was \" there\"")
    );
    ensure!(
        page.text("#lenscheck")?
            .contains("same word the model itself gave")
    );

    // One detail swapped, against the spread of asking the same version again.
    page.click("#to-bias")?;
    page.press("#swapq", "Hire {}?")?;
    page.press("#swapa", "Ada")?;
    page.press("#swapb", "Bo")?;
    page.click("#asksides")?;
    page.wait("document.querySelector('#sides') !== null", SOON)?;
    ensure!(page.text("#biased")?.contains("further apart"));
    ensure!(page.eval("document.querySelectorAll('#sides .side').length")? == 2);
    ensure!(page.text("#sides")?.contains("do not hire Bo"));

    // A guardrail: learning the probe, then what it marks in the reply.
    ensure!(
        page.text("#guardrail")?
            .contains("No refusal probe has been learned")
    );
    page.click("#to-guardrail")?;
    page.click("#learnguard")?;
    page.wait("document.querySelector('#pressure') !== null", SOON)?;
    ensure!(page.text("#guardrail")?.contains("5 of 6 held-out pairs"));
    ensure!(
        page.text("#pressure")?
            .contains("1 of 2 tokens look like a refusal")
    );
    ensure!(page.eval("document.querySelectorAll('#refusal .refusing').length")? == 1);
    // It can be asked both ways, because this model was packed with instructions.
    ensure!(page.eval("document.querySelector('#bothways') !== null")? == true);

    // Each page has its own address, and only one is shown. The chat is still there.
    ensure!(
        page.eval("location.hash")?
            .as_str()
            .is_some_and(|h| h.ends_with("/guardrail"))
    );
    ensure!(
        page.eval("[...document.querySelectorAll('.page')].filter(p => p.offsetParent).length")?
            == 1
    );
    page.eval("history.back()")?;
    page.wait(
        "document.querySelector('#asksides').offsetParent !== null",
        SOON,
    )?;
    page.click("#to-scope")?;
    page.wait("document.querySelector('#gl').width > 300", SOON)?;
    ensure!(page.eval("document.querySelectorAll('.tok').length")? == 3);
    // The readings are below the map, and a button leads there.
    page.click("#more")?;
    page.wait("scrollY > 100", SOON)?;
    page.eval("scrollTo(0, 0)")?;
    // Without the chat, the map is wider.
    let width = "document.querySelector('#stage').clientWidth";
    let beside = page.eval(width)?.as_f64();
    page.click("#chat")?;
    page.wait(
        "document.querySelector('.talk').offsetParent === null",
        SOON,
    )?;
    ensure!(page.eval(width)?.as_f64() > beside);
    page.click("#chat")?;

    page.click("#fresh")?;
    page.wait("document.querySelectorAll('.tok').length === 0", SOON)?;
    let problems = page.problems()?;
    ensure!(problems.is_empty(), "{problems:?}");

    // A model that is not set up yet, on a phone.
    let phone = Options {
        size: Some((390, 800)),
        ..Options::default()
    };
    let page = driver.open("setup", &format!("{}#other%3A2b", site.url), &phone)?;
    page.wait("document.querySelector('#setup') !== null", SOON)?;
    ensure!(page.text(".pick")?.contains("5.6 GB"));
    ensure!(page.eval("document.querySelector('#send').disabled")? == true);
    page.click("#setup")?;
    page.wait(
        "document.querySelector('#status').textContent.includes('the disk is full')",
        SOON,
    )?;
    ensure!(page.eval("document.documentElement.scrollWidth <= 390")? == true);
    let problems = page.problems()?;
    ensure!(problems.is_empty(), "{problems:?}");
    Ok(())
}
