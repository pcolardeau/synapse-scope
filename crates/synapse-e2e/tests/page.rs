//! The built page in Chrome. Run with `cargo xtask browser-test`.

use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use anyhow::{Result, ensure};
use synapse_e2e::{Browser, Driver, Fault, Options, Site};

/// For things that happen at once.
const SOON: Duration = Duration::from_secs(30);
/// For loading the model, and for a whole reply on a slow machine.
const LONG: Duration = Duration::from_secs(240);

const IDLE: &str = "document.querySelector('#send').textContent === 'Send'";
/// The model is saying something right now. The recording does not count.
const REPLYING: &str = "document.querySelector('#status').textContent === 'Thinking…' && [...document.querySelectorAll('.turn')].at(-1)?.querySelector('.who').textContent === 'Model'";
const TURNS: &str = "[...document.querySelectorAll('.turn')].map(t => t.querySelector('.who').textContent + ': ' + t.querySelector('.toks').textContent)";

/// One chromedriver for all tests. The last test to finish stops it.
static DRIVER: Mutex<std::sync::Weak<Driver>> = Mutex::new(std::sync::Weak::new());

fn driver() -> Result<std::sync::Arc<Driver>> {
    let mut shared = DRIVER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(driver) = shared.upgrade() {
        return Ok(driver);
    }
    let driver = std::sync::Arc::new(Driver::start()?);
    *shared = std::sync::Arc::downgrade(&driver);
    Ok(driver)
}

struct Page {
    browser: Browser,
    site: Site,
    // Dropped last, after the browser.
    _driver: std::sync::Arc<Driver>,
}

impl std::ops::Deref for Page {
    type Target = Browser;

    fn deref(&self) -> &Browser {
        &self.browser
    }
}

impl Page {
    fn open(name: &str, options: &Options, faults: &[(&str, Fault)]) -> Result<Self> {
        let driver = driver()?;
        let site = Site::start()?;
        for &(file, fault) in faults {
            site.set_fault(file, Some(fault));
        }
        let browser = driver.open(name, &site.url, options)?;
        let page = Self {
            browser,
            site,
            _driver: driver,
        };
        page.wait("document.querySelectorAll('.area').length === 7", SOON)?;
        Ok(page)
    }

    /// With the recording playing.
    fn plain(name: &str) -> Result<Self> {
        let page = Self::open(name, &Options::default(), &[])?;
        page.wait("document.querySelectorAll('.tok').length > 20", SOON)?;
        Ok(page)
    }

    fn turns(&self) -> Result<Vec<String>> {
        Ok(serde_json::from_value(self.eval(TURNS)?)?)
    }

    fn status_has(&self, part: &str) -> Result<()> {
        let part = part.replace('\'', "\\'");
        self.wait(
            &format!("document.querySelector('#status').textContent.includes('{part}')"),
            LONG,
        )
    }

    #[track_caller]
    fn no_problems(&self) -> Result<()> {
        let problems = self.problems()?;
        ensure!(problems.is_empty(), "the console says: {problems:#?}");
        Ok(())
    }
}

/// Each browser needs about two processors, because these have no graphics card to use.
fn browsers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 7))
}

/// Room for a few browsers at a time, so that timing stays realistic.
fn slot() -> impl Drop {
    struct Slot;
    static FREE: LazyLock<(Mutex<usize>, std::sync::Condvar)> =
        LazyLock::new(|| (Mutex::new(browsers()), std::sync::Condvar::new()));
    impl Drop for Slot {
        fn drop(&mut self) {
            *FREE.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            FREE.1.notify_one();
        }
    }
    let free = FREE.0.lock().unwrap_or_else(|e| e.into_inner());
    let mut free = FREE
        .1
        .wait_while(free, |n| *n == 0)
        .unwrap_or_else(|e| e.into_inner());
    *free -= 1;
    Slot
}

macro_rules! page_test {
    ($(#[$doc:meta])* fn $name:ident() $body:block) => {
        $(#[$doc])*
        #[test]
        #[ignore = "needs the built page and Chrome: cargo xtask browser-test"]
        fn $name() -> Result<()> {
            let _slot = slot();
            #[allow(unused)]
            const NAME: &str = stringify!($name);
            $body
            #[allow(unreachable_code)]
            Ok(())
        }
    };
}

page_test! {
    fn the_recording_plays_without_the_model() {
        let page = Page::plain(NAME)?;
        page.wait("+document.querySelector('#seek').value > 2", SOON)?;
        ensure!(page.text("#status")?.contains("watching a recording"));
        ensure!(page.eval("document.querySelectorAll('#lens .g').length")? == 7);
        ensure!(page.text("#drivers")?.contains("Direct effect only. A neuron can also matter by feeding later layers, which this does not count."));
        ensure!(page.eval("document.querySelectorAll('#pushers button').length")? == 12, "the recording has drivers");
        // Regression 3: the caption must not claim that the likeliest word is always said.
        ensure!(page.eval("document.body.textContent.includes('sometimes takes the runner-up')")? == true);
        let requests = page.site.take_requests();
        ensure!(!requests.iter().any(|r| r.contains("/model/") || r.contains("worker")), "{requests:?}");
        page.no_problems()?;
    }
}

page_test! {
    fn a_chat_with_stopping_silencing_and_asking_again() {
        let page = Page::plain(NAME)?;
        page.send("What is 12 plus 30?")?;
        page.status_has("The model is running")?;
        page.wait(IDLE, LONG)?;
        let first = page.turns()?;
        ensure!(first.len() == 2 && first[0] == "You: What is 12 plus 30?" && first[1].contains("= 32"), "{first:?}");
        page.site.take_requests();

        // Regression 1: stopping while a follow-up is read.
        page.send(&"Tell me about whales and the sea. ".repeat(12))?;
        page.wait("document.querySelectorAll('.turn').length === 3", LONG)?;
        ensure!(page.eval(REPLYING)? == false, "it was read too fast to test this");
        page.click("#send")?;
        page.wait(IDLE, SOON)?;
        ensure!(page.turns()? == first);

        // Stopping a reply keeps it.
        page.send("Tell me a story about a whale")?;
        page.wait(&format!("document.querySelectorAll('.turn').length === 4 && {REPLYING}"), LONG)?;
        page.click("#send")?;
        page.wait(IDLE, SOON)?;
        ensure!(page.turns()?.len() == 4);

        // Regression 4: a change during a reply belongs to the next one.
        page.send("What is 12 plus 30?")?;
        page.wait(&format!("document.querySelectorAll('.turn').length === 6 && {REPLYING}"), LONG)?;
        page.click("button[aria-label='Silence Numbers']")?;
        page.wait(IDLE, LONG)?;
        ensure!(!page.text("#status")?.contains("silenced"), "{}", page.text("#status")?);
        let plain = page.turns()?;
        page.click("#again")?;
        page.wait(&format!("document.querySelector('#before') !== null && {IDLE}"), LONG)?;
        ensure!(page.text("#status")?.contains("Running with Numbers silenced"));
        ensure!(page.text("#before")?.contains("nothing silenced"));
        let silenced = page.turns()?;
        ensure!(silenced.len() == 6 && silenced[..5] == plain[..5] && silenced[5] != plain[5]);

        page.click("button[aria-label='Silence Numbers']")?;
        page.click("#again")?;
        page.wait(&format!("document.querySelector('#before')?.textContent.includes('Numbers silenced') && {IDLE}"), LONG)?;
        ensure!(page.turns()? == plain, "undoing the change restores the reply");

        // Playback can still be behind the reply. These panels change with each token, so hold one.
        page.click("#back")?;
        page.wait("document.querySelector('#play').textContent === 'Play'", SOON)?;

        // A neuron's words come from the model.
        page.click("#strong button")?;
        page.wait("document.querySelector('#cell').textContent.includes('nudges the next word toward')", SOON)?;
        // What drove a word: each contrast has its own list, and a listed neuron can be selected.
        let pushers = page.text("#pushers")?;
        page.click(".choices button:last-child")?;
        page.wait("document.querySelector('.choices button:last-child').ariaPressed === 'true'", SOON)?;
        ensure!(page.text("#pushers")? != pushers);
        page.click("#pushers button")?;
        page.wait("document.querySelector('#pushers button').ariaPressed === 'true'", SOON)?;
        page.click("#recolor")?;
        page.wait("!document.querySelector('#recolorNote').hidden", SOON)?;
        let requests = page.site.take_requests();
        ensure!(requests.is_empty(), "nothing may be fetched after loading: {requests:?}");
        page.no_problems()?;
    }
}

page_test! {
    /// Regressions 5 and 8.
    fn emoji_stay_whole_and_a_long_message_is_reported() {
        let page = Page::plain(NAME)?;
        page.send("Hola 😀🐋 你好")?;
        page.status_has("The model is running")?;
        page.wait(&format!("{IDLE} || {REPLYING}"), LONG)?;
        ensure!(page.turns()?[0] == "You: Hola 😀🐋 你好");
        ensure!(page.eval("document.querySelector('#log').textContent.includes('\\ufffd')")? == false);
        page.wait(IDLE, LONG)?;

        page.send(&"🐋".repeat(300))?;
        page.wait(REPLYING, LONG)?;
        page.click("#send")?;
        page.wait(IDLE, SOON)?;
        ensure!(page.text("#status")?.contains("Your message was too long"), "{}", page.text("#status")?);
        page.no_problems()?;
    }
}

page_test! {
    /// Regression 2.
    fn every_control_works_with_nothing_to_show() {
        let page = Page::open(NAME, &Options::default(), &[("demo.json", Fault::Missing)])?;
        page.status_has("The recording did not load")?;
        for control in ["#back", "#fwd", "#play", "#stage", "#heads", "#log"] {
            page.click(control)?;
        }
        page.press("#seek", "\u{E014}")?;
        page.press("#log", "\u{E014}\u{E012}")?;
        page.press("#hsel", "Layer 3")?;
        page.click("button[aria-label='Silence Code']")?;
        let problems = page.problems()?;
        ensure!(problems.iter().all(|p| p.contains("demo.json")), "{problems:?}");
        // The model still works.
        page.send("Hi")?;
        page.wait(REPLYING, LONG)?;
    }
}

page_test! {
    /// Regression 6.
    fn stop_works_while_the_model_is_downloading() {
        let slow = ["model-0.bin", "model-1.bin", "model-2.bin", "model-3.bin"].map(|f| (f, Fault::Slow));
        let page = Page::open(NAME, &Options::default(), &slow)?;
        page.send("What is 12 plus 30?")?;
        page.wait("/: [1-9]\\d* of 98 MB/.test(document.querySelector('#status').textContent)", LONG)?;
        ensure!(page.eval("document.querySelector('#load').hidden")? == false);
        page.click("#send")?;
        page.wait(IDLE, SOON)?;
        ensure!(page.eval("document.querySelector('#msg').value")? == "What is 12 plus 30?");
        // The download finishes without asking anything, and then the message can be sent.
        page.status_has("The model is running")?;
        ensure!(page.eval("document.querySelectorAll('.tok').length > 20")? == true, "the recording stays");
        page.click("#send")?;
        page.wait("document.querySelector('#log').textContent.includes('= 32')", LONG)?;
        page.no_problems()?;
    }
}

page_test! {
    /// Regression 7, for each way a download can go wrong.
    fn a_failed_download_says_why_and_can_be_retried() {
        let page = Page::plain(NAME)?;
        for (fault, reason) in [
            (Fault::Missing, "answered 404"),
            (Fault::CutShort, "cut short"),
            (Fault::Damaged, "arrived damaged"),
        ] {
            page.site.set_fault("model-2.bin", Some(fault));
            page.send("What is 12 plus 30?")?;
            page.status_has(reason)?;
            page.wait(IDLE, SOON)?;
            ensure!(page.text("#status")?.contains("Send again to retry"));
            ensure!(page.eval("document.querySelector('#msg').value")? == "What is 12 plus 30?");
            ensure!(page.eval("document.querySelector('#load').hidden")? == true);
        }
        page.site.set_fault("model-2.bin", None);
        page.click("#send")?;
        page.wait("document.querySelector('#log').textContent.includes('= 32')", LONG)?;
    }
}

page_test! {
    fn a_missing_worker_is_an_error_and_can_be_retried() {
        let page = Page::open(NAME, &Options::default(), &[("synapse-worker_loader.js", Fault::Missing)])?;
        page.send("Hi")?;
        page.status_has("did not load")?;
        ensure!(page.eval("document.querySelector('#msg').value")? == "Hi");
        page.site.set_fault("synapse-worker_loader.js", None);
        page.click("#send")?;
        page.wait(REPLYING, LONG)?;
    }
}

page_test! {
    fn a_crash_is_reported_and_the_next_message_restarts_the_model() {
        // Keeps a hold on the worker, to break it from outside.
        let before = "const Real = Worker; window.Worker = class extends Real { constructor(...a) { super(...a); window.held = this } }";
        let page = Page::open(NAME, &Options { before: Some(before), ..Options::default() }, &[])?;
        page.send("Tell me a story about a whale")?;
        page.wait(REPLYING, LONG)?;
        page.eval("(held.dispatchEvent(new ErrorEvent('error', { message: 'out of memory' })), true)")?;
        page.status_has("The model stopped working (out of memory)")?;
        ensure!(page.turns()?.len() == 2, "what was said stays");
        page.send("What is 12 plus 30?")?;
        page.wait("document.querySelector('#log').textContent.includes('= 32')", LONG)?;
        ensure!(page.turns()?.len() == 2, "the new worker remembers nothing");
    }
}

page_test! {
    fn without_webgl_the_panels_still_work() {
        let page = Page::open(NAME, &Options { arguments: &["--disable-3d-apis"], ..Options::default() }, &[])?;
        page.status_has("WebGL2 turned off")?;
        page.wait("+document.querySelector('#seek').value > 2", SOON)?;
        ensure!(page.eval("document.querySelector('#blank').hidden")? == false);
        page.click("#strong button")?;
        page.wait("document.querySelector('#cell') !== null", SOON)?;
    }
}

page_test! {
    fn without_simd_the_recording_still_plays() {
        let before = "WebAssembly.validate = () => false";
        let page = Page::open(NAME, &Options { before: Some(before), ..Options::default() }, &[])?;
        page.status_has("lacks WebAssembly SIMD")?;
        page.wait("+document.querySelector('#seek').value > 2", SOON)?;
        page.send("Hi")?;
        ensure!(page.eval("document.querySelector('#msg').value")? == "Hi");
        ensure!(!page.site.take_requests().iter().any(|r| r.contains("worker")));
        page.no_problems()?;
    }
}

page_test! {
    fn less_motion_means_no_autoplay() {
        let page = Page::open(NAME, &Options { arguments: &["--force-prefers-reduced-motion"], ..Options::default() }, &[])?;
        page.wait("document.querySelectorAll('.tok').length > 20", SOON)?;
        let at = page.eval("document.querySelector('#seek').value")?;
        std::thread::sleep(Duration::from_millis(1200));
        ensure!(page.eval("document.querySelector('#seek').value")? == at);
        ensure!(page.text("#play")? == "Play");
    }
}

page_test! {
    fn the_keyboard_reaches_everything() {
        let page = Page::plain(NAME)?;
        page.press("#log", "\u{E011}")?; // Home
        page.wait("document.querySelector('.tok.cur')?.dataset.index === '0'", SOON)?;
        ensure!(page.text("#play")? == "Play", "moving by hand pauses");
        page.press("#log", "\u{E014}\u{E014}")?; // right, twice
        page.wait("document.querySelector('.tok.cur')?.dataset.index === '2'", SOON)?;
        ensure!(page.eval("document.querySelector('#log').getAttribute('aria-activedescendant') === document.querySelector('.tok.cur').id")? == true);
        ensure!(page.eval("document.querySelectorAll('#log [tabindex]').length")? == 0, "the tokens are one tab stop");
        // Every control is big enough and has a name.
        let small = page.eval("[...document.querySelectorAll('button, select, input')].filter(e => e.offsetParent && (e.getBoundingClientRect().height < 44 || e.getBoundingClientRect().width < 44)).map(e => e.outerHTML.slice(0, 80))")?;
        ensure!(small == serde_json::json!([]), "too small: {small}");
        let nameless = page.eval("[...document.querySelectorAll('button, select, input')].filter(e => !e.textContent.trim() && !e.ariaLabel && !e.labels?.length).map(e => e.outerHTML.slice(0, 80))")?;
        ensure!(nameless == serde_json::json!([]), "no name: {nameless}");
        page.no_problems()?;
    }
}

page_test! {
    fn nothing_scrolls_sideways_on_any_screen() {
        for width in [360, 700, 1280] {
            let page = Page::open(&format!("{NAME}-{width}"), &Options { size: Some((width, 800)), ..Options::default() }, &[])?;
            page.wait("document.querySelectorAll('.tok').length > 20", SOON)?;
            let wide = page.eval("document.documentElement.scrollWidth - innerWidth")?;
            ensure!(wide.as_f64() <= Some(0.0), "{width}: {wide} too wide");
            page.no_problems()?;
        }
    }
}
