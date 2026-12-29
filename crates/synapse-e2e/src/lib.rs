//! What the browser tests need: a server for the built page, and a browser driven through the standard WebDriver protocol.

mod browser;
mod site;

pub use browser::{Browser, Driver, Options};
pub use site::Site;
