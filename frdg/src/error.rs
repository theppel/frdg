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
    /// Matrix dimensions do not match the supplied data or parameters.
    DimensionMismatch,
    /// A matrix is empty, non-square, or otherwise unsuitable for the operation.
    InvalidMatrix,
    /// A matrix that must be symmetric is not symmetric.
    NotSymmetric,
    /// A matrix that must be positive definite is not positive definite.
    NotPositiveDefinite,
    /// A Cholesky factor must be lower triangular with a positive diagonal.
    NotLowerTriangular,
    /// A correlation matrix diagonal is not 1 or a coefficient is outside
    /// the range `[-1, 1]`.
    InvalidCorrelation,
    /// A variance is negative.
    NegativeVariance,
}

impl fmt::Display for ParamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptyRange => "range is empty: lower bound must be below upper bound",
            Self::UnboundedRange => "range must have both a lower and an upper bound",
            Self::NotFinite => "parameter must be finite (not NaN or infinity)",
            Self::NegativeScale => "scale parameter must be non-negative",
            Self::ZeroState => "state must not be all zeros",
            Self::DimensionMismatch => "matrix dimensions do not match the supplied data or parameters",
            Self::InvalidMatrix => "matrix must be non-empty, square, and valid for the operation",
            Self::NotSymmetric => "matrix must be symmetric",
            Self::NotPositiveDefinite => "matrix must be positive definite",
            Self::NotLowerTriangular => "Cholesky factor must be lower triangular with a positive diagonal",
            Self::InvalidCorrelation => "correlation matrix must have ones on its diagonal and coefficients between -1 and 1",
            Self::NegativeVariance => "variance must be non-negative",
        })
    }
}

impl core::error::Error for ParamError {}