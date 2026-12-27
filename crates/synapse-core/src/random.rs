//! A small repeatable random generator, the same one the reference uses.

#[derive(Debug, Clone)]
pub struct Random(u64);

impl Random {
    const MODULUS: u64 = 2_147_483_647;

    pub fn new(seed: u32) -> Self {
        // Zero would stay zero forever.
        Self((u64::from(seed) % Self::MODULUS).max(1))
    }

    /// The next number between 0 and 1.
    pub fn draw(&mut self) -> f64 {
        self.0 = self.0 * 16_807 % Self::MODULUS;
        self.0 as f64 / Self::MODULUS as f64
    }
}
