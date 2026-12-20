use core::fmt;

/// An argument was invalid. The engine itself never returns this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParamError {
    /// The range holds no values, like `5..5`, or the lower bound is above the upper bound.
    EmptyRange,
    /// The range has no lower or upper bound, like `..10`.
    UnboundedRange,
    /// A bound or parameter is NaN or infinite.
    NotFinite,
    /// A scale parameter, such as a standard deviation, is negative.
    NegativeScale,
    /// The state is all zeros. xoshiro cannot leave that state.
    ZeroState,
}

impl fmt::Display for ParamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptyRange => "range is empty: lower bound must be below upper bound",
            Self::UnboundedRange => "range must have both a lower and an upper bound",
            Self::NotFinite => "parameter must be finite (not NaN or infinity)",
            Self::NegativeScale => "scale parameter must be non-negative",
            Self::ZeroState => "state must not be all zeros",
        })
    }
}

impl core::error::Error for ParamError {}