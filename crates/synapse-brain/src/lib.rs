//! The glowing brain, for a model of any size. Both pages use it.

pub mod brain;
pub mod browser;
pub mod geometry;
mod renderer;
pub mod text;
pub mod theme;

pub use brain::{Brain, Now, Source};
pub use geometry::{Layout, Shape};
