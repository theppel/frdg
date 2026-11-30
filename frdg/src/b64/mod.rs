//! Functions making use of a 64-bit Xoshiro256++ algorithm

mod correlated;
mod engine;
mod normal;
mod uniform;

pub use engine::Xoshiro256pp;
pub use uniform::{uniform, uniform_fill, UniformSample};
pub use normal::{normal, normal_fill, NormalSample};
pub use correlated::{correlated, correlated_fill, CorrelatedSample};