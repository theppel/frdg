//! Functions making use of a 64-bit Xoshiro256++ algorithm

mod correlated;
/// The basic engine for generating random numbers
/// 
/// Functions generate unsigned 64-bit integers that are used and transformed by other functions in the package
pub mod engine;
/// Functions for generating normally distributed data
pub mod normal;
/// Uniform distributions generated from the 64-bit engine.
pub mod uniform;
mod zig_tab;

pub use engine::{RandomState, next_b64, random, random_fill};
pub use uniform::{uniform, uniform_fill, UniformSample};
pub use normal::{normal, normal_fill, NormalSample};
//pub use correlated::{correlated, correlated_fill, CorrelatedSample};
