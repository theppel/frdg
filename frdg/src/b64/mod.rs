//! Functions making use of a 64-bit Xoshiro256++ algorithm

mod correlated;
pub mod engine;
mod normal;
mod uniform;

pub use engine::{RandomState, next_b64, random, random_fill};
//pub use uniform::{uniform, uniform_fill, UniformSample};
//pub use normal::{normal, normal_fill, NormalSample};
//pub use correlated::{correlated, correlated_fill, CorrelatedSample};