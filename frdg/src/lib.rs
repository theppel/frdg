//! # `frng` - The **F**ast **R**andom **D**istribution **G**enerator
//! 
//! 'frng' is a random distribution generator, currently for uniform, normal, and correlated normal distributions.

#[macro_use]
mod macros;

mod error;
mod seed;
mod sealed;

pub mod b64;

pub use error::ParamError;