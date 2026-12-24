//! Functions making use of a 64-bit Xoshiro256++ algorithm

/// Functions for generating correlated normally distributed data
pub mod correlated;
/// The basic engine for generating random numbers
/// 
/// Functions generate unsigned 64-bit integers that are used and transformed by other functions in the package
pub mod engine;
/// Functions for generating normally distributed data
pub mod normal;
/// Uniform distributions generated from the 64-bit engine.
pub mod uniform;
mod zig_tab;
/// A data structure for creating and storing matrices
pub mod matrix;

pub use engine::{RandomState, next_b64, jump, random, random_fill};
pub use uniform::{uniform, uniform_fill, UniformSample};
pub use normal::{normal, normal_fill, next, NormalSample};
pub use correlated::{
    correlated, correlated_fill,
    correlated_from_correlations, correlated_fill_from_correlations,
    correlated_from_covariances, correlated_fill_from_covariances,
    correlated_from_correlation_matrix, correlated_fill_from_correlation_matrix,
    correlated_from_covariance_matrix, correlated_fill_from_covariance_matrix,
};
pub use matrix::Matrix;