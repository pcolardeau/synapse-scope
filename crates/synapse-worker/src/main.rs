//! Runs in the Web Worker. Milestone 0: answers a ping.

use synapse_protocol::{Command, Event};
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{DedicatedWorkerGlobalScope, MessageEvent};

fn send(scope: &DedicatedWorkerGlobalScope, event: &Event) -> Result<(), JsValue> {
    let text = serde_json::to_string(event).map_err(|e| JsValue::from_str(&e.to_string()))?;
    scope.post_message(&JsValue::from_str(&text))
}

fn answer(scope: &DedicatedWorkerGlobalScope, message: &MessageEvent) -> Result<(), JsValue> {
    let text = message.data().as_string().unwrap_or_default();
    match serde_json::from_str(&text).map_err(|e| JsValue::from_str(&e.to_string()))? {
        Command::Ping { nonce } => send(scope, &Event::Pong { nonce }),
    }
}

fn main() -> Result<(), JsValue> {
    let scope: DedicatedWorkerGlobalScope = js_sys::global().dyn_into()?;
    let inner = scope.clone();
    let listen = Closure::<dyn Fn(MessageEvent) -> Result<(), JsValue>>::new(move |message| {
        answer(&inner, &message)
    });
    scope.set_onmessage(Some(listen.as_ref().unchecked_ref()));
    listen.forget(); // lives as long as the worker
    send(&scope, &Event::Started)
}
