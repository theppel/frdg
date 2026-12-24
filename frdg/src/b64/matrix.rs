use crate::error::ParamError;

// tolerance used when checking symmetry, diagonals, and triangular structure
const EPS: f64 = 1e-12;

/// A row-major matrix used for correlation and covariance data.
///
/// `[1, 2, 3, 4, 5, 6]` with `rows = 2` and `cols = 3` is:
///
/// ```text
/// [1, 2, 3]
/// [4, 5, 6]
/// ```
///
/// and the same data with `rows = 3` and `cols = 2` is:
///
/// ```text
/// [1, 2]
/// [3, 4]
/// [5, 6]
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix<T> {
    /// The raw data points in a matrix
    pub data: Vec<T>,
    /// The number of rows in a matrix
    pub rows: usize,
    /// The number of columns in a matrix
    pub cols: usize,
}

impl<T> Matrix<T> {
    /// Creates a `Matrix` from row-major data.
    ///
    /// Returns `ParamError::DimensionMismatch` when `data.len()` is not
    /// `rows * cols`, and `ParamError::InvalidMatrix` when `cols` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use frdg::b64::matrix::Matrix;
    ///
    /// let m = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
    /// assert_eq!(m.rows, 2);
    /// assert_eq!(m.cols, 3);
    /// ```
    pub fn new(data: Vec<T>, rows: usize, cols: usize) -> Result<Matrix<T>, ParamError> {
        if cols == 0 {
            return Err(ParamError::InvalidMatrix);
        }

        let expected = rows
            .checked_mul(cols)
            .ok_or(ParamError::DimensionMismatch)?;

        if data.len() != expected {
            return Err(ParamError::DimensionMismatch);
        }

        Ok(Matrix { data, rows, cols })
    }

    /// Returns the matrix data as a slice.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Returns the matrix data as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Returns a reference to the value at `row` and `col`, if it exists.
    pub fn get(&self, row: usize, col: usize) -> Option<&T> {
        if row < self.rows && col < self.cols {
            Some(&self.data[row * self.cols + col])
        } else {
            None
        }
    }

    /// Returns a mutable reference to the value at `row` and `col`, if it exists.
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut T> {
        if row < self.rows && col < self.cols {
            Some(&mut self.data[row * self.cols + col])
        } else {
            None
        }
    }

    /// Checks that the matrix has at least one column and that its data length
    /// matches `rows * cols`.
    pub fn validate_shape(&self) -> Result<(), ParamError> {
        if self.cols == 0 {
            return Err(ParamError::InvalidMatrix);
        }

        let expected = self
            .rows
            .checked_mul(self.cols)
            .ok_or(ParamError::DimensionMismatch)?;

        if self.data.len() != expected {
            return Err(ParamError::DimensionMismatch);
        }

        Ok(())
    }
}

impl Matrix<f64> {
    #[inline]
    fn at(&self, row: usize, col: usize) -> f64 {
        self.data[row * self.cols + col]
    }

    /// Checks that the matrix is non-empty and square.
    pub fn validate_square(&self) -> Result<(), ParamError> {
        self.validate_shape()?;

        if self.rows != self.cols {
            return Err(ParamError::InvalidMatrix);
        }

        Ok(())
    }

    /// Checks that the matrix is square, finite, and symmetric.
    pub fn validate_symmetric(&self) -> Result<(), ParamError> {
        self.validate_square()?;

        for row in 0..self.rows {
            for col in 0..self.cols {
                let value = self.at(row, col);

                if !value.is_finite() {
                    return Err(ParamError::NotFinite);
                }

                if col > row {
                    let opposite = self.at(col, row);
                    if !approx_eq(value, opposite) {
                        return Err(ParamError::NotSymmetric);
                    }
                }
            }
        }

        Ok(())
    }

    /// Checks that this is a valid correlation matrix.
    ///
    /// The matrix must be square, symmetric, have ones on its diagonal, and
    /// contain only correlation coefficients in `[-1, 1]`.
    pub fn validate_correlation(&self) -> Result<(), ParamError> {
        self.validate_symmetric()?;

        for row in 0..self.rows {
            if !approx_eq(self.at(row, row), 1.0) {
                return Err(ParamError::InvalidCorrelation);
            }

            for col in row + 1..self.cols {
                let value = self.at(row, col);
                if value < -1.0 - EPS || value > 1.0 + EPS {
                    return Err(ParamError::InvalidCorrelation);
                }
            }
        }

        Ok(())
    }

    /// Checks that this is a valid covariance matrix.
    ///
    /// The matrix must be square, symmetric, finite, and have non-negative
    /// variances on its diagonal.
    pub fn validate_covariance(&self) -> Result<(), ParamError> {
        self.validate_symmetric()?;

        for row in 0..self.rows {
            if self.at(row, row) < 0.0 {
                return Err(ParamError::NegativeVariance);
            }
        }

        Ok(())
    }

    /// Checks that this matrix can be used as a Cholesky factor.
    ///
    /// The matrix must be square, finite, lower triangular, and have a positive
    /// diagonal.
    pub fn validate_cholesky(&self) -> Result<(), ParamError> {
        self.validate_square()?;

        for row in 0..self.rows {
            for col in 0..self.cols {
                let value = self.at(row, col);

                if !value.is_finite() {
                    return Err(ParamError::NotFinite);
                }

                if col > row && value.abs() > EPS {
                    return Err(ParamError::NotLowerTriangular);
                }
            }

            if self.at(row, row) <= 0.0 {
                return Err(ParamError::NotLowerTriangular);
            }
        }

        Ok(())
    }

    /// Computes the lower-triangular Cholesky factor of a symmetric positive
    /// definite matrix.
    ///
    /// Returns `ParamError::InvalidMatrix` if the matrix is not square,
    /// `ParamError::NotFinite` if an entry is not finite,
    /// `ParamError::NotSymmetric` if the matrix is not symmetric, and
    /// `ParamError::NotPositiveDefinite` if a positive definite factor cannot
    /// be computed.
    ///
    /// # Examples
    ///
    /// ```
    /// use frdg::b64::matrix::Matrix;
    ///
    /// let m = Matrix::new(vec![4.0, 2.0, 2.0, 2.0], 2, 2).unwrap();
    /// let l = m.cholesky().unwrap();
    ///
    /// assert!((l.get(0, 0).unwrap() - 2.0).abs() < 1e-12);
    /// ```
    pub fn cholesky(&self) -> Result<Matrix<f64>, ParamError> {
        self.validate_symmetric()?;

        let n = self.rows;
        let mut factor = vec![0.0; n * n];

        for row in 0..n {
            for col in 0..=row {
                let mut sum = self.at(row, col);

                for k in 0..col {
                    sum -= factor[row * n + k] * factor[col * n + k];
                }

                if row == col {
                    if !sum.is_finite() || sum <= 0.0 {
                        return Err(ParamError::NotPositiveDefinite);
                    }
                    factor[row * n + col] = sum.sqrt();
                } else {
                    factor[row * n + col] = sum / factor[col * n + col];
                }
            }
        }

        Ok(Matrix {
            data: factor,
            rows: n,
            cols: n,
        })
    }

    /// Builds a correlation matrix from a vector of pairwise correlations.
    ///
    /// The vector contains the strict upper triangle in row-major order. For
    /// `k` variables it must have `k * (k - 1) / 2` values. Diagonal entries
    /// are set to `1.0`. An empty slice produces a `1` by `1` matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use frdg::b64::matrix::Matrix;
    ///
    /// // three variables with r12 = 0.2, r13 = 0.3, r23 = 0.4
    /// let m = Matrix::from_corrs(&[0.2, 0.3, 0.4]).unwrap();
    /// assert_eq!(m.rows, 3);
    /// assert_eq!(m.cols, 3);
    /// ```
    pub fn from_corrs(corrs: &[f64]) -> Result<Matrix<f64>, ParamError> {
        let dims = triangular_dimension(corrs.len())?;
        let len = dims
            .checked_mul(dims)
            .ok_or(ParamError::DimensionMismatch)?;
        let mut data = vec![0.0; len];

        let mut index = 0;
        for row in 0..dims {
            data[row * dims + row] = 1.0;

            for col in row + 1..dims {
                let value = corrs[index];
                if !value.is_finite() {
                    return Err(ParamError::NotFinite);
                }
                if !(-1.0..=1.0).contains(&value) {
                    return Err(ParamError::InvalidCorrelation);
                }

                data[row * dims + col] = value;
                data[col * dims + row] = value;
                index += 1;
            }
        }

        Ok(Matrix {
            data,
            rows: dims,
            cols: dims,
        })
    }

    /// Builds a covariance matrix from pairwise covariances and standard
    /// deviations.
    ///
    /// `covars` contains the strict lower triangle in row-major order. For `k`
    /// variables it must have `k * (k - 1) / 2` values. The diagonal is set to
    /// `sds[i] * sds[i]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use frdg::b64::matrix::Matrix;
    ///
    /// // two variables with sd 2 and 3, and covariance 1
    /// let m = Matrix::from_covars(&[1.0], &[2.0, 3.0]).unwrap();
    /// assert_eq!(m.get(0, 0), Some(&4.0));
    /// assert_eq!(m.get(1, 1), Some(&9.0));
    /// ```
    pub fn from_covars(covars: &[f64], sds: &[f64]) -> Result<Matrix<f64>, ParamError> {
        let dims = sds.len();
        if dims == 0 {
            return Err(ParamError::InvalidMatrix);
        }

        let expected = dims
            .checked_mul(dims - 1)
            .and_then(|value| value.checked_div(2))
            .ok_or(ParamError::DimensionMismatch)?;

        if covars.len() != expected {
            return Err(ParamError::DimensionMismatch);
        }

        let len = dims
            .checked_mul(dims)
            .ok_or(ParamError::DimensionMismatch)?;
        let mut data = vec![0.0; len];

        for (index, &sd) in sds.iter().enumerate() {
            if !sd.is_finite() {
                return Err(ParamError::NotFinite);
            }
            if sd < 0.0 {
                return Err(ParamError::NegativeScale);
            }

            let variance = sd * sd;
            if !variance.is_finite() {
                return Err(ParamError::NotFinite);
            }

            data[index * dims + index] = variance;
        }

        let mut index = 0;
        for row in 0..dims {
            for col in row + 1..dims {
                let value = covars[index];
                if !value.is_finite() {
                    return Err(ParamError::NotFinite);
                }

                data[row * dims + col] = value;
                data[col * dims + row] = value;
                index += 1;
            }
        }

        Ok(Matrix {
            data,
            rows: dims,
            cols: dims,
        })
    }

    /// Prints the matrix, useful for debugging and inspecting generated data.
    ///
    /// # Examples
    ///
    /// ```
    /// use frdg::b64::matrix::Matrix;
    ///
    /// let m = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
    /// m.print();
    /// ```
    pub fn print(&self) {
        if self.cols == 0 {
            println!();
            return;
        }

        for row in self.data.chunks(self.cols) {
            for value in row {
                print!("{value}  ");
            }
            println!();
        }
    }
}

fn triangular_dimension(len: usize) -> Result<usize, ParamError> {
    let discriminant = len
        .checked_mul(8)
        .and_then(|value| value.checked_add(1))
        .ok_or(ParamError::DimensionMismatch)?;
    let root = discriminant.isqrt();

    if root * root != discriminant {
        return Err(ParamError::DimensionMismatch);
    }

    Ok((root + 1) / 2)
}

#[inline]
fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() <= EPS * (1.0 + a.abs().max(b.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_validates_shape() {
        let mut m = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
        assert_eq!(m.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(m.get(0, 2), Some(&3.0));
        assert_eq!(m.get(2, 0), None);
        *m.get_mut(1, 1).unwrap() = 9.0;
        assert_eq!(m.as_mut_slice()[4], 9.0);
        assert_eq!(m.get_mut(2, 0), None);

        assert_eq!(Matrix::new(vec![1.0], 1, 0), Err(ParamError::InvalidMatrix));
        assert_eq!(
            Matrix::new(vec![1.0, 2.0], 2, 2),
            Err(ParamError::DimensionMismatch)
        );
        assert_eq!(
            Matrix::new(vec![1.0], usize::MAX, 2),
            Err(ParamError::DimensionMismatch)
        );
    }

    #[test]
    fn raw_matrix_validation_rejects_bad_shapes() {
        let bad_len = Matrix {
            data: vec![1.0; 5],
            rows: 2,
            cols: 2,
        };
        assert_eq!(bad_len.validate_shape(), Err(ParamError::DimensionMismatch));

        let zero_cols = Matrix::<f64> {
            data: vec![],
            rows: 0,
            cols: 0,
        };
        assert_eq!(zero_cols.validate_shape(), Err(ParamError::InvalidMatrix));

        let non_square = Matrix {
            data: vec![1.0; 6],
            rows: 2,
            cols: 3,
        };
        assert_eq!(non_square.validate_square(), Err(ParamError::InvalidMatrix));
    }

    #[test]
    fn cholesky_factor_reconstructs_matrix() {
        let m = Matrix::new(vec![4.0, 2.0, 0.5, 2.0, 5.0, 1.0, 0.5, 1.0, 3.0], 3, 3).unwrap();
        let l = m.cholesky().unwrap();

        for row in 0..3 {
            for col in 0..3 {
                if col > row {
                    assert_eq!(*l.get(row, col).unwrap(), 0.0);
                }
                let reconstructed: f64 = (0..3)
                    .map(|k| l.get(row, k).unwrap() * l.get(col, k).unwrap())
                    .sum();
                assert!((reconstructed - m.get(row, col).unwrap()).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn cholesky_rejects_invalid_matrices() {
        let non_symmetric = Matrix::new(vec![4.0, 1.0, 2.0, 4.0], 2, 2).unwrap();
        assert_eq!(non_symmetric.cholesky(), Err(ParamError::NotSymmetric));

        let indefinite = Matrix::new(vec![1.0, 2.0, 2.0, 1.0], 2, 2).unwrap();
        assert_eq!(indefinite.cholesky(), Err(ParamError::NotPositiveDefinite));

        let non_finite = Matrix::new(vec![1.0, 0.0, 0.0, f64::NAN], 2, 2).unwrap();
        assert_eq!(non_finite.cholesky(), Err(ParamError::NotFinite));
    }

    #[test]
    fn matrix_kind_validation() {
        let corr = Matrix::new(vec![1.0, 0.5, 0.5, 1.0], 2, 2).unwrap();
        assert_eq!(corr.validate_correlation(), Ok(()));

        let bad_diag = Matrix::new(vec![1.1, 0.5, 0.5, 1.0], 2, 2).unwrap();
        assert_eq!(
            bad_diag.validate_correlation(),
            Err(ParamError::InvalidCorrelation)
        );

        let asymmetric = Matrix::new(vec![1.0, 0.1, 0.2, 1.0], 2, 2).unwrap();
        assert_eq!(
            asymmetric.validate_correlation(),
            Err(ParamError::NotSymmetric)
        );
        assert_eq!(
            asymmetric.validate_covariance(),
            Err(ParamError::NotSymmetric)
        );

        let out_of_range = Matrix::new(vec![1.0, 1.2, 1.2, 1.0], 2, 2).unwrap();
        assert_eq!(
            out_of_range.validate_correlation(),
            Err(ParamError::InvalidCorrelation)
        );

        let cov = Matrix::new(vec![4.0, 1.0, 1.0, 9.0], 2, 2).unwrap();
        assert_eq!(cov.validate_covariance(), Ok(()));

        let neg_var = Matrix::new(vec![4.0, 1.0, 1.0, -9.0], 2, 2).unwrap();
        assert_eq!(
            neg_var.validate_covariance(),
            Err(ParamError::NegativeVariance)
        );

        let chol = Matrix::new(vec![2.0, 0.0, 1.0, 3.0], 2, 2).unwrap();
        assert_eq!(chol.validate_cholesky(), Ok(()));

        let not_tri = Matrix::new(vec![2.0, 0.1, 1.0, 3.0], 2, 2).unwrap();
        assert_eq!(
            not_tri.validate_cholesky(),
            Err(ParamError::NotLowerTriangular)
        );

        let non_pos_diag = Matrix::new(vec![0.0, 0.0, 1.0, 3.0], 2, 2).unwrap();
        assert_eq!(
            non_pos_diag.validate_cholesky(),
            Err(ParamError::NotLowerTriangular)
        );

        let non_finite = Matrix::new(vec![1.0, 0.0, 0.0, f64::NAN], 2, 2).unwrap();
        assert_eq!(
            non_finite.validate_correlation(),
            Err(ParamError::NotFinite)
        );
        assert_eq!(non_finite.validate_covariance(), Err(ParamError::NotFinite));
        assert_eq!(non_finite.validate_cholesky(), Err(ParamError::NotFinite));
    }

    #[test]
    fn correlation_and_covariance_constructors_validate_inputs() {
        let corr = Matrix::from_corrs(&[0.2, 0.3, 0.4]).unwrap();
        assert_eq!(corr.data, vec![1.0, 0.2, 0.3, 0.2, 1.0, 0.4, 0.3, 0.4, 1.0]);
        assert_eq!(Matrix::from_corrs(&[]).unwrap().rows, 1);
        assert_eq!(
            Matrix::from_corrs(&[0.5, 0.5]),
            Err(ParamError::DimensionMismatch)
        );
        assert_eq!(
            Matrix::from_corrs(&[1.1]),
            Err(ParamError::InvalidCorrelation)
        );
        assert_eq!(
            Matrix::from_corrs(&[-1.1]),
            Err(ParamError::InvalidCorrelation)
        );
        assert_eq!(Matrix::from_corrs(&[f64::NAN]), Err(ParamError::NotFinite));

        let cov = Matrix::from_covars(&[1.0], &[2.0, 3.0]).unwrap();
        assert_eq!(cov.data, vec![4.0, 1.0, 1.0, 9.0]);
        assert_eq!(
            Matrix::from_covars(&[], &[]),
            Err(ParamError::InvalidMatrix)
        );
        assert_eq!(
            Matrix::from_covars(&[], &[1.0, 2.0]),
            Err(ParamError::DimensionMismatch)
        );
        assert_eq!(
            Matrix::from_covars(&[0.0], &[-1.0, 1.0]),
            Err(ParamError::NegativeScale)
        );
        assert_eq!(
            Matrix::from_covars(&[0.0], &[f64::NAN, 1.0]),
            Err(ParamError::NotFinite)
        );
        assert_eq!(
            Matrix::from_covars(&[0.0], &[1e308, 1.0]),
            Err(ParamError::NotFinite)
        );
        assert_eq!(
            Matrix::from_covars(&[f64::NAN], &[1.0, 1.0]),
            Err(ParamError::NotFinite)
        );
    }
}
