//! What the browser tests need: a server for the built page that can misbehave on purpose, and a
//! browser driven through the standard WebDriver protocol.

mod browser;
mod site;

pub use browser::{Browser, Driver, Options};
pub use site::{Fault, Site};
