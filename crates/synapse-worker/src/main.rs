//! Runs in the Web Worker: loads the model, answers messages, and reports every token.

mod download;

use std::cell::RefCell;
use std::rc::Rc;

use js_sys::Promise;
use synapse_core::{
    AreaMap, AskMode, Conversation, DoneReason, Model, NeuronId, Sign, Step, pushes,
};
use synapse_protocol::{Command, Event, from_js, to_js};
use wasm_bindgen::{JsCast, prelude::*};
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{DedicatedWorkerGlobalScope, MessageChannel, MessageEvent};

/// How many words to list each way for one neuron.
const PUSHED_WORDS: usize = 8;
/// Progress is reported in steps of this many bytes.
const PROGRESS_STEP: usize = 1 << 19;

struct Worker {
    scope: DedicatedWorkerGlobalScope,
    state: RefCell<State>,
}

enum State {
    Empty,
    Loading,
    Ready(Box<Loaded>),
}

struct Loaded {
    model: Model,
    map: AreaMap,
    conversation: Conversation,
    /// The request being answered.
    current: Option<u32>,
}

impl Worker {
    fn send(&self, event: Event) {
        let packet = match event.pack() {
            Ok(packet) => packet,
            Err(error) => return web_log(&error.to_string()),
        };
        let (message, transfer) = to_js(&packet);
        if let Err(error) = self.scope.post_message_with_transfer(&message, &transfer) {
            web_log(&format!("{error:?}"));
        }
    }

    fn fail(&self, request: Option<u32>, message: impl ToString) {
        self.send(Event::Failed {
            request,
            message: message.to_string(),
        });
    }

    fn hear(self: &Rc<Self>, command: Command) {
        match command {
            Command::Load { base_url, map } => {
                if matches!(*self.state.borrow(), State::Empty) {
                    self.state.replace(State::Loading);
                    spawn_local(self.clone().load(base_url, map));
                }
            }
            Command::Ask {
                request,
                text,
                silenced,
                mode,
            } => match self.ask(request, &text, &silenced, mode) {
                Ok(()) => spawn_local(self.clone().answer(request)),
                Err(message) => self.fail(Some(request), message),
            },
            Command::Stop { request } => self.stop(request),
            Command::Pushes { neuron } => self.pushes(neuron),
        }
    }

    async fn load(self: Rc<Self>, base_url: String, map: AreaMap) {
        let (progress, checking) = (self.clone(), self.clone());
        let mut reported = 0;
        let reported = move |received: usize, total: usize| {
            let due = received - reported >= PROGRESS_STEP || received == total;
            if due {
                reported = received;
            }
            due
        };
        let reported = RefCell::new(reported);
        let file = download::model(
            &self.scope,
            &base_url,
            move |received, total| {
                if (reported.borrow_mut())(received, total) {
                    progress.send(Event::Progress {
                        received: received as u64,
                        total: total as u64,
                    });
                }
            },
            move || checking.send(Event::Checking),
        );
        let model = match file.await {
            Ok(bytes) => Model::from_gguf(bytes).map_err(|e| e.to_string()),
            Err(message) => Err(message),
        };
        match model {
            Ok(model) => {
                self.state.replace(State::Ready(Box::new(Loaded {
                    model,
                    map,
                    conversation: Conversation::default(),
                    current: None,
                })));
                self.send(Event::Ready);
            }
            Err(message) => {
                self.state.replace(State::Empty);
                self.fail(None, message);
            }
        }
    }

    fn ask(
        &self,
        request: u32,
        text: &str,
        silenced: &[synapse_core::Area],
        mode: AskMode,
    ) -> Result<(), String> {
        let mut state = self.state.borrow_mut();
        let State::Ready(loaded) = &mut *state else {
            return Err("the model is not loaded yet".into());
        };
        let interrupted = loaded.current.take();
        let opening = loaded
            .conversation
            .ask(&loaded.model, &loaded.map, text, mode, silenced)
            .map_err(|e| e.to_string())?;
        loaded.current = Some(request);
        if let Some(request) = interrupted {
            self.send(Event::Done {
                request,
                reason: DoneReason::Stopped,
            });
        }
        self.send(Event::Started {
            request,
            restarted: opening.restarted,
            shortened: opening.shortened,
        });
        Ok(())
    }

    /// Works through one turn, listening for messages after every token.
    async fn answer(self: Rc<Self>, request: u32) {
        while self.advance(request) {
            if let Err(error) = next_task().await {
                return self.fail(Some(request), format!("{error:?}"));
            }
        }
    }

    /// Reads or says one token. Returns whether there is more to do.
    fn advance(&self, request: u32) -> bool {
        let mut state = self.state.borrow_mut();
        let State::Ready(loaded) = &mut *state else {
            return false;
        };
        if loaded.current != Some(request) {
            return false; // stopped, or replaced by another question
        }
        match loaded.conversation.step(&loaded.model, &loaded.map) {
            Ok(Some(Step::Hidden)) => true,
            Ok(Some(Step::Frame(frame))) => {
                let frame = Box::new(frame);
                self.send(Event::Frame { request, frame });
                true
            }
            Ok(Some(Step::Done(reason))) => {
                loaded.current = None;
                self.send(Event::Done { request, reason });
                false
            }
            Ok(None) => false,
            Err(error) => {
                loaded.current = None;
                self.fail(Some(request), error);
                false
            }
        }
    }

    fn stop(&self, request: u32) {
        let mut state = self.state.borrow_mut();
        let State::Ready(loaded) = &mut *state else {
            return;
        };
        if loaded.current != Some(request) {
            return; // it finished just before this arrived
        }
        loaded.current = None;
        match loaded.conversation.stop(&loaded.model) {
            Ok(()) => self.send(Event::Done {
                request,
                reason: DoneReason::Stopped,
            }),
            Err(error) => self.fail(Some(request), error),
        }
    }

    fn pushes(&self, neuron: NeuronId) {
        let state = self.state.borrow();
        let State::Ready(loaded) = &*state else {
            return;
        };
        let words = |sign| {
            pushes(&loaded.model, neuron, sign, PUSHED_WORDS)
                .iter()
                .filter_map(|t| loaded.model.tokenizer().text(t.id))
                .collect()
        };
        self.send(Event::Pushes {
            neuron,
            toward: words(Sign::Toward),
            away: words(Sign::Away),
        });
    }
}

/// Lets messages that are already waiting be handled. A timer would do too, but browsers make
/// repeated timers wait at least 4 ms.
async fn next_task() -> Result<(), JsValue> {
    let channel = MessageChannel::new()?;
    let ping = Promise::new(&mut |resolve, _| {
        channel.port1().set_onmessage(Some(&resolve));
    });
    channel.port2().post_message(&JsValue::NULL)?;
    JsFuture::from(ping).await?;
    channel.port1().close();
    Ok(())
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn web_log(message: &str);
}

fn main() -> Result<(), JsValue> {
    let scope: DedicatedWorkerGlobalScope = js_sys::global().dyn_into()?;
    std::panic::set_hook(Box::new(|info| web_log(&info.to_string())));
    let worker = Rc::new(Worker {
        scope: scope.clone(),
        state: RefCell::new(State::Empty),
    });
    let listener = worker.clone();
    let listen =
        Closure::<dyn Fn(MessageEvent)>::new(move |message: MessageEvent| {
            match from_js(&message.data()).and_then(Command::unpack) {
                Ok(command) => listener.hear(command),
                Err(error) => web_log(&error.to_string()),
            }
        });
    scope.set_onmessage(Some(listen.as_ref().unchecked_ref()));
    listen.forget(); // lives as long as the worker
    worker.send(Event::Listening);
    Ok(())
}
