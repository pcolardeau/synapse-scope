//! A packet as a JavaScript array: the JSON text first, then one `ArrayBuffer` for each buffer.

use js_sys::{Array, ArrayBuffer, Uint8Array};
use wasm_bindgen::{JsCast, JsValue};

use crate::{Packet, PacketError};

/// The message to post, and the list of buffers to hand over with it.
pub fn to_js(packet: &Packet) -> (Array, Array) {
    let message = Array::of1(&JsValue::from_str(&packet.json));
    let transfer = Array::new();
    for bytes in &packet.buffers {
        let buffer = Uint8Array::from(bytes.as_slice()).buffer();
        message.push(&buffer);
        transfer.push(&buffer);
    }
    (message, transfer)
}

pub fn from_js(message: &JsValue) -> Result<Packet, PacketError> {
    let message: &Array = message.dyn_ref().ok_or(PacketError::Shape)?;
    let mut parts = message.iter();
    let json = parts.next().and_then(|json| json.as_string());
    let buffers = parts.map(|part| {
        let buffer = part.dyn_into::<ArrayBuffer>().ok()?;
        Some(Uint8Array::new(&buffer).to_vec())
    });
    Ok(Packet {
        json: json.ok_or(PacketError::Shape)?,
        buffers: buffers.collect::<Option<_>>().ok_or(PacketError::Shape)?,
    })
}
