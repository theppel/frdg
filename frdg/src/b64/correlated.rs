use super::engine::RandomState;
use super::matrix::Matrix;
use super::normal::{self, NormalSample};
use crate::error::ParamError;

/// Fills `out` with correlated normally distributed values using the Cholesky
/// factor of a correlation matrix.
///
/// `cholesky` must be square, lower triangular, and have a positive diagonal,
/// such as the result of `correlation_matrix.cholesky()`. Because it is a
/// correlation factor, `sds` is applied to each correlated standard normal
/// before `means` is added. `means` and `sds` must each contain one value per
/// variable.
///
/// Each row of `out` contains one observation, so `out.len()` must be a
/// multiple of the number of variables. The type is selected via a turbofish;
/// for a prebuilt covariance factor, use
/// [`correlated_fill_from_covariance_matrix`] instead.
///
/// # Examples
///
/// ```
/// use frdg::b64::{correlated::correlated_fill, engine::RandomState, matrix::Matrix};
///
/// let corr = Matrix::from_corrs(&[0.5]).unwrap();
/// let chol = corr.cholesky().unwrap();
/// let mut state = RandomState::from_seed(42);
/// let mut out = [0.0; 20];
///
/// correlated_fill::<f64>(&mut out, &chol, &[0.0, 0.0], &[1.0, 1.0], &mut state).unwrap();
/// ```
pub fn correlated_fill<T: NormalSample>(
    out: &mut [T],
    cholesky: &Matrix<f64>,
    means: &[T],
    sds: &[T],
    state: &mut RandomState,
) -> Result<(), ParamError> {
    cholesky.validate_cholesky()?;

    let variables = cholesky.rows;
    validate_means_sds(means, sds, variables)?;
    validate_out_len(out.len(), variables)?;

    let (means_f64, sds_f64) = to_f64_params(means, sds);
    fill_with_scales(out, cholesky, &means_f64, &sds_f64, state);

    Ok(())
}

/// Returns an `n` by `k` matrix of correlated normally distributed values
/// using the Cholesky factor of a correlation matrix.
///
/// `k` is the number of variables, determined by the Cholesky matrix and the
/// lengths of `means` and `sds`. As with [`correlated_fill`], the factor is a
/// correlation factor and `sds` supplies the marginal standard deviations.
/// The type is selected via a turbofish.
///
/// # Examples
///
/// ```
/// use frdg::b64::{correlated::correlated, engine::RandomState, matrix::Matrix};
///
/// let corr = Matrix::from_corrs(&[0.5]).unwrap();
/// let chol = corr.cholesky().unwrap();
/// let mut state = RandomState::from_seed(42);
///
/// let data = correlated::<f64>(10, &chol, &[0.0, 0.0], &[1.0, 1.0], &mut state).unwrap();
/// assert_eq!(data.rows, 10);
/// assert_eq!(data.cols, 2);
/// ```
pub fn correlated<T: NormalSample>(
    n: usize,
    cholesky: &Matrix<f64>,
    means: &[T],
    sds: &[T],
    state: &mut RandomState,
) -> Result<Matrix<T>, ParamError> {
    cholesky.validate_cholesky()?;

    let variables = cholesky.rows;
    validate_means_sds(means, sds, variables)?;

    let (means_f64, sds_f64) = to_f64_params(means, sds);
    build_with_scales(n, cholesky, &means_f64, &sds_f64, state)
}

/// Fills `out` with correlated normally distributed values from a vector of
/// pairwise correlations.
///
/// The correlation vector contains the strict upper triangle in row-major
/// order and must be triangular. `means` and `sds` must each contain one value
/// per variable. The type is selected via a turbofish.
pub fn correlated_fill_from_correlations<T: NormalSample>(
    out: &mut [T],
    correlations: &[f64],
    means: &[T],
    sds: &[T],
    state: &mut RandomState,
) -> Result<(), ParamError> {
    let matrix = Matrix::from_corrs(correlations)?;
    matrix.validate_correlation()?;
    let cholesky = matrix.cholesky()?;

    correlated_fill(out, &cholesky, means, sds, state)
}

/// Returns an `n` by `k` matrix of correlated normally distributed values from
/// a vector of pairwise correlations.
///
/// The correlation vector contains the strict upper triangle in row-major
/// order and must be triangular. The type is selected via a turbofish.
pub fn correlated_from_correlations<T: NormalSample>(
    n: usize,
    correlations: &[f64],
    means: &[T],
    sds: &[T],
    state: &mut RandomState,
) -> Result<Matrix<T>, ParamError> {
    let matrix = Matrix::from_corrs(correlations)?;
    matrix.validate_correlation()?;
    let cholesky = matrix.cholesky()?;

    correlated(n, &cholesky, means, sds, state)
}

/// Fills `out` with correlated normally distributed values from a vector of
/// pairwise covariances.
///
/// `covariances` contains the strict upper triangle in row-major order. The
/// covariance matrix is built directly with diagonal variances `sds[i]^2`, so
/// the standard deviations are not applied a second time. The type is selected
/// via a turbofish.
pub fn correlated_fill_from_covariances<T: NormalSample>(
    out: &mut [T],
    covariances: &[f64],
    means: &[T],
    sds: &[T],
    state: &mut RandomState,
) -> Result<(), ParamError> {
    let sds_f64 = to_f64_sds(sds)?;
    let matrix = Matrix::from_covars(covariances, &sds_f64)?;
    matrix.validate_covariance()?;
    let cholesky = matrix.cholesky()?;

    fill_from_covariance(out, &cholesky, means, state)
}

/// Returns an `n` by `k` matrix of correlated normally distributed values from
/// a vector of pairwise covariances.
///
/// `covariances` contains the strict upper triangle in row-major order. The
/// covariance matrix is built directly with diagonal variances `sds[i]^2`, so
/// the standard deviations are not applied a second time. The type is selected
/// via a turbofish.
pub fn correlated_from_covariances<T: NormalSample>(
    n: usize,
    covariances: &[f64],
    means: &[T],
    sds: &[T],
    state: &mut RandomState,
) -> Result<Matrix<T>, ParamError> {
    let sds_f64 = to_f64_sds(sds)?;
    let matrix = Matrix::from_covars(covariances, &sds_f64)?;
    matrix.validate_covariance()?;
    let cholesky = matrix.cholesky()?;

    build_from_covariance(n, &cholesky, means, state)
}

/// Fills `out` with correlated normally distributed values from a correlation
/// matrix.
///
/// `means` and `sds` must each contain one value per variable. The type is
/// selected via a turbofish.
pub fn correlated_fill_from_correlation_matrix<T: NormalSample>(
    out: &mut [T],
    correlation_matrix: &Matrix<f64>,
    means: &[T],
    sds: &[T],
    state: &mut RandomState,
) -> Result<(), ParamError> {
    correlation_matrix.validate_correlation()?;
    let cholesky = correlation_matrix.cholesky()?;

    correlated_fill(out, &cholesky, means, sds, state)
}

/// Returns an `n` by `k` matrix of correlated normally distributed values from
/// a correlation matrix.
///
/// `means` and `sds` must each contain one value per variable. The type is
/// selected via a turbofish.
pub fn correlated_from_correlation_matrix<T: NormalSample>(
    n: usize,
    correlation_matrix: &Matrix<f64>,
    means: &[T],
    sds: &[T],
    state: &mut RandomState,
) -> Result<Matrix<T>, ParamError> {
    correlation_matrix.validate_correlation()?;
    let cholesky = correlation_matrix.cholesky()?;

    correlated(n, &cholesky, means, sds, state)
}

/// Fills `out` with correlated normally distributed values from a covariance
/// matrix.
///
/// The covariance matrix diagonal supplies the marginal variances, so no
/// separate standard deviations are needed. `means` must contain one value per
/// variable. The type is selected via a turbofish.
pub fn correlated_fill_from_covariance_matrix<T: NormalSample>(
    out: &mut [T],
    covariance_matrix: &Matrix<f64>,
    means: &[T],
    state: &mut RandomState,
) -> Result<(), ParamError> {
    covariance_matrix.validate_covariance()?;
    let cholesky = covariance_matrix.cholesky()?;

    fill_from_covariance(out, &cholesky, means, state)
}

/// Returns an `n` by `k` matrix of correlated normally distributed values from
/// a covariance matrix.
///
/// The covariance matrix diagonal supplies the marginal variances, so no
/// separate standard deviations are needed. `means` must contain one value per
/// variable. The type is selected via a turbofish.
pub fn correlated_from_covariance_matrix<T: NormalSample>(
    n: usize,
    covariance_matrix: &Matrix<f64>,
    means: &[T],
    state: &mut RandomState,
) -> Result<Matrix<T>, ParamError> {
    covariance_matrix.validate_covariance()?;
    let cholesky = covariance_matrix.cholesky()?;

    build_from_covariance(n, &cholesky, means, state)
}

fn fill_from_covariance<T: NormalSample>(
    out: &mut [T],
    cholesky: &Matrix<f64>,
    means: &[T],
    state: &mut RandomState,
) -> Result<(), ParamError> {
    let variables = cholesky.rows;
    validate_means(means, variables)?;
    validate_out_len(out.len(), variables)?;

    let means_f64 = means.iter().map(|&mean| mean.as_f64()).collect::<Vec<_>>();
    let scales = vec![1.0; variables];

    fill_with_scales(out, cholesky, &means_f64, &scales, state);

    Ok(())
}

// takes a cholesky-decomposed covariance matrix and the means from the covariance matrix to return a result
fn build_from_covariance<T: NormalSample>(
    n: usize,
    cholesky: &Matrix<f64>,
    means: &[T],
    state: &mut RandomState,
) -> Result<Matrix<T>, ParamError> {
    let variables = cholesky.rows;
    validate_means(means, variables)?;

    let means_f64 = means.iter().map(|&mean| mean.as_f64()).collect::<Vec<_>>();
    let scales = vec![1.0; variables];

    build_with_scales(n, cholesky, &means_f64, &scales, state)
}

// selects how to fill rows given the output length
#[inline(always)]
fn fill_rows<T: NormalSample>(
    out: &mut [T],
    variables: usize,
    means: &[f64],
    coefficients: &[f64],
    z: &mut [f64],
    local: &mut RandomState,
) {
    if variables < 4 {
        match variables {
            1 => fill_rows_small::<T, 1, 1>(out, means, coefficients, z, local),
            2 => fill_rows_small::<T, 2, 3>(out, means, coefficients, z, local),
            _ => fill_rows_small::<T, 3, 6>(out, means, coefficients, z, local),
        }
        return;
    }

    match variables % 4 {
        0 => fill_rows_tiled::<T, 0>(out, variables, means, coefficients, z, local),
        1 => fill_rows_tiled::<T, 1>(out, variables, means, coefficients, z, local),
        2 => fill_rows_tiled::<T, 2>(out, variables, means, coefficients, z, local),
        _ => fill_rows_tiled::<T, 3>(out, variables, means, coefficients, z, local),
    }
}

// fills the last rows where there are under 4 rows left (N < 4)
#[inline(always)]
fn fill_rows_small<T: NormalSample, const W: usize, const N: usize>(
    out: &mut [T],
    means: &[f64],
    coefficients: &[f64],
    z: &mut [f64],
    local: &mut RandomState,
) {
    let tail: &[f64; N] = coefficients[..N].try_into().unwrap();
    let means: &[f64; W] = means[..W].try_into().unwrap();

    for row in out.chunks_exact_mut(W) {
        process_first_block::<T, W, N>(tail, z, row, means, local);
    }
}

// fills rows in 4s
#[inline(always)]
fn fill_rows_tiled<T: NormalSample, const REM: usize>(
    out: &mut [T],
    variables: usize,
    means: &[f64],
    coefficients: &[f64],
    z: &mut [f64],
    local: &mut RandomState,
) {
    let first_tail: &[f64; 10] = coefficients[..10].try_into().unwrap();
    let first_means: &[f64; 4] = means[..4].try_into().unwrap();
    let rest_coefficients = &coefficients[10..];
    let extra_full = variables / 4 - 1;
    let rem_tail_len = REM * (REM + 1) / 2;

    // A single full tile (4..=7 variables) avoids a per-row tile loop.
    if extra_full == 0 {
        for row in out.chunks_exact_mut(variables) {
            let (first_out, rest_out) = row.split_at_mut(4);
            process_first_block::<T, 4, 10>(first_tail, z, first_out, first_means, local);

            if REM != 0 {
                let prefix_len = 4 * REM;
                let block_len = prefix_len + rem_tail_len;
                let (block, _) = rest_coefficients.split_at(block_len);
                let (out_block, _) = rest_out.split_at_mut(REM);
                let mean_block = &means[4..4 + REM];
                process_later_block::<T, REM>(
                    block, prefix_len, 4, z, out_block, mean_block, local,
                );
            }
        }
        return;
    }

    for row in out.chunks_exact_mut(variables) {
        let (first_out, rest_out) = row.split_at_mut(4);
        process_first_block::<T, 4, 10>(first_tail, z, first_out, first_means, local);

        let mut base = 4;
        let mut rest_out_cursor = rest_out;
        let mut cursor = rest_coefficients;
        for _ in 0..extra_full {
            let prefix_len = base * 4;
            let block_len = prefix_len + 10;
            let (block, remaining) = cursor.split_at(block_len);
            cursor = remaining;
            let (out_block, remaining_out) = rest_out_cursor.split_at_mut(4);
            rest_out_cursor = remaining_out;
            let mean_block = &means[base..base + 4];
            process_later_block::<T, 4>(block, prefix_len, base, z, out_block, mean_block, local);
            base += 4;
        }

        if REM != 0 {
            let prefix_len = base * REM;
            let block_len = prefix_len + rem_tail_len;
            let (block, _) = cursor.split_at(block_len);
            let (out_block, _) = rest_out_cursor.split_at_mut(REM);
            let mean_block = &means[base..base + REM];
            process_later_block::<T, REM>(block, prefix_len, base, z, out_block, mean_block, local);
        }
    }
}

// builds a matrix given input parameters
fn build_with_scales<T: NormalSample>(
    n: usize,
    cholesky: &Matrix<f64>,
    means: &[f64],
    scales: &[f64],
    state: &mut RandomState,
) -> Result<Matrix<T>, ParamError> {
    let variables = cholesky.rows;
    let len = checked_len(n, variables)?;
    if n == 0 {
        return Matrix::new(Vec::new(), n, variables);
    }

    let coefficients = scaled_lower_triangle(cholesky, scales);
    let placeholder = T::from_std_f64(0.0, means[0], scales[0]);
    let mut out = vec![placeholder; len];
    let mut z = vec![0.0; variables];
    let mut local = state.clone();

    fill_rows(
        out.as_mut_slice(),
        variables,
        means,
        coefficients.as_slice(),
        &mut z,
        &mut local,
    );

    *state = local;
    Matrix::new(out, n, variables)
}

// fills a mutable reference to a matrix
fn fill_with_scales<T: NormalSample>(
    out: &mut [T],
    cholesky: &Matrix<f64>,
    means: &[f64],
    scales: &[f64],
    state: &mut RandomState,
) {
    if out.is_empty() {
        return;
    }

    fill_with_scales_dynamic(out, cholesky, means, scales, state);
}

fn fill_with_scales_dynamic<T: NormalSample>(
    out: &mut [T],
    cholesky: &Matrix<f64>,
    means: &[f64],
    scales: &[f64],
    state: &mut RandomState,
) {
    let variables = cholesky.rows;
    let coefficients = scaled_lower_triangle(cholesky, scales);

    let mut z = vec![0.0; variables];
    let mut local = state.clone();

    fill_rows(
        out,
        variables,
        means,
        coefficients.as_slice(),
        &mut z,
        &mut local,
    );

    *state = local;
}

// Packs the scaled lower triangle into contiguous 4-wide tile blocks: each
// block stores coefficients for earlier variables first (one chunk per source
// variable), followed by its own lower-triangular tail.
fn scaled_lower_triangle(cholesky: &Matrix<f64>, scales: &[f64]) -> Vec<f64> {
    let variables = cholesky.rows;
    let mut coefficients = Vec::with_capacity(variables * (variables + 1) / 2);
    let mut base = 0usize;

    while base < variables {
        let width = (variables - base).min(4);

        for source in 0..base {
            for offset in 0..width {
                let row = base + offset;
                coefficients.push(cholesky.data[row * variables + source] * scales[row]);
            }
        }
        for offset in 0..width {
            let row = base + offset;
            let scale = scales[row];
            for source in base..=row {
                coefficients.push(cholesky.data[row * variables + source] * scale);
            }
        }

        base += width;
    }

    coefficients
}

#[inline(always)]
fn process_first_block<T: NormalSample, const W: usize, const N: usize>(
    tail: &[f64; N],
    z: &mut [f64],
    out: &mut [T],
    means: &[f64; W],
    local: &mut RandomState,
) {
    let mut sums = [0.0f64; W];
    let standard = normal::next_std(&normal::TABLES, local);
    z[0] = standard;
    for i in 0..W {
        sums[i] = tail[i * (i + 1) / 2] * standard;
    }
    out[0] = T::from_std_f64(sums[0], means[0], 1.0);

    for j in 1..W {
        let standard = normal::next_std(&normal::TABLES, local);
        z[j] = standard;
        for i in j..W {
            sums[i] += tail[i * (i + 1) / 2 + j] * standard;
        }
        out[j] = T::from_std_f64(sums[j], means[j], 1.0);
    }
}

#[inline(always)]
fn process_later_block<T: NormalSample, const W: usize>(
    block: &[f64],
    prefix_len: usize,
    base: usize,
    z: &mut [f64],
    out: &mut [T],
    means: &[f64],
    local: &mut RandomState,
) {
    let (prefix, tail) = block.split_at(prefix_len);
    let mut sums = [0.0f64; W];
    let first = &prefix[..W];
    let first_z = z[0];
    for i in 0..W {
        sums[i] = first[i] * first_z;
    }
    let mut chunks = prefix[W..].chunks_exact(W);
    for (&standard, coeffs) in z[1..base].iter().zip(&mut chunks) {
        for i in 0..W {
            sums[i] += coeffs[i] * standard;
        }
    }

    for j in 0..W {
        let standard = normal::next_std(&normal::TABLES, local);
        z[base + j] = standard;
        for i in j..W {
            sums[i] += tail[i * (i + 1) / 2 + j] * standard;
        }
        out[j] = T::from_std_f64(sums[j], means[j], 1.0);
    }
}

fn validate_means_sds<T: NormalSample>(
    means: &[T],
    sds: &[T],
    variables: usize,
) -> Result<(), ParamError> {
    if means.len() != variables || sds.len() != variables {
        return Err(ParamError::DimensionMismatch);
    }

    validate_means(means, variables)?;

    for &sd in sds {
        T::validate_scale(sd)?;
    }

    Ok(())
}

fn validate_means<T: NormalSample>(means: &[T], variables: usize) -> Result<(), ParamError> {
    if means.len() != variables {
        return Err(ParamError::DimensionMismatch);
    }

    for &mean in means {
        T::validate_mean(mean)?;
    }

    Ok(())
}

fn to_f64_params<T: NormalSample>(means: &[T], sds: &[T]) -> (Vec<f64>, Vec<f64>) {
    (
        means.iter().map(|&value| value.as_f64()).collect(),
        sds.iter().map(|&value| value.as_f64()).collect(),
    )
}

fn to_f64_sds<T: NormalSample>(sds: &[T]) -> Result<Vec<f64>, ParamError> {
    let mut out = Vec::with_capacity(sds.len());

    for &sd in sds {
        T::validate_scale(sd)?;
        out.push(sd.as_f64());
    }

    Ok(out)
}

fn checked_len(rows: usize, cols: usize) -> Result<usize, ParamError> {
    rows.checked_mul(cols).ok_or(ParamError::DimensionMismatch)
}

fn validate_out_len(len: usize, variables: usize) -> Result<(), ParamError> {
    if variables == 0 || len % variables != 0 {
        Err(ParamError::DimensionMismatch)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORRS: [f64; 3] = [0.2, 0.3, 0.4];

    fn corr_matrix() -> Matrix<f64> {
        Matrix::from_corrs(&CORRS).unwrap()
    }

    fn sample_means() -> [f64; 3] {
        [1.5, -2.0, 0.25]
    }

    fn sample_sds() -> [f64; 3] {
        [2.0, 0.5, 3.0]
    }

    fn sample_covariances() -> [f64; 3] {
        let sds = sample_sds();
        [
            CORRS[0] * sds[0] * sds[1],
            CORRS[1] * sds[0] * sds[2],
            CORRS[2] * sds[1] * sds[2],
        ]
    }

    fn sample_cov_matrix() -> Matrix<f64> {
        Matrix::from_covars(&sample_covariances(), &sample_sds()).unwrap()
    }

    fn reference_draws(
        n: usize,
        cholesky: &Matrix<f64>,
        means: &[f64],
        scales: &[f64],
        seed: u64,
    ) -> (Vec<f64>, RandomState) {
        let variables = cholesky.rows;
        let mut scaled = cholesky.data.clone();
        for variable in 0..variables {
            let base = variable * variables;
            for source in 0..=variable {
                scaled[base + source] *= scales[variable];
            }
        }
        let mut state = RandomState::from_seed(seed);
        let mut out = Vec::with_capacity(n * variables);

        for _ in 0..n {
            let mut z = vec![0.0; variables];
            for value in &mut z {
                *value = normal::next_std(&normal::TABLES, &mut state);
            }

            for variable in 0..variables {
                let base = variable * variables;
                let mut correlated = scaled[base] * z[0];
                for source in 1..=variable {
                    correlated += scaled[base + source] * z[source];
                }
                out.push(means[variable] + correlated);
            }
        }

        (out, state)
    }

    fn check_reject<T>(
        state: &mut RandomState,
        result: impl FnOnce(&mut RandomState) -> Result<T, ParamError>,
        expected: ParamError,
    ) {
        let before = state.clone();
        assert_eq!(result(state).err(), Some(expected));
        assert_eq!(*state, before);
    }

    #[test]
    fn correlated_matches_reference_for_cholesky_and_correlation_inputs() {
        let n = 5;
        let seed = 7;
        let correlation = corr_matrix();
        let cholesky = correlation.cholesky().unwrap();
        let means = sample_means();
        let sds = sample_sds();
        let (expected, expected_state) = reference_draws(n, &cholesky, &means, &sds, seed);

        let mut state = RandomState::from_seed(seed);
        let from_cholesky = correlated::<f64>(n, &cholesky, &means, &sds, &mut state).unwrap();
        assert_eq!(from_cholesky.rows, n);
        assert_eq!(from_cholesky.cols, 3);
        assert_eq!(from_cholesky.data, expected);
        assert_eq!(state, expected_state);

        let mut state = RandomState::from_seed(seed);
        let from_correlations =
            correlated_from_correlations::<f64>(n, &CORRS, &means, &sds, &mut state).unwrap();
        assert_eq!(from_correlations.data, expected);
        assert_eq!(state, expected_state);

        let mut state = RandomState::from_seed(seed);
        let from_matrix =
            correlated_from_correlation_matrix::<f64>(n, &correlation, &means, &sds, &mut state)
                .unwrap();
        assert_eq!(from_matrix.data, expected);
        assert_eq!(state, expected_state);
    }

    #[test]
    fn covariance_inputs_do_not_apply_sds_twice() {
        let n = 5;
        let seed = 11;
        let means = sample_means();
        let sds = sample_sds();
        let covars = sample_covariances();
        let covariance = sample_cov_matrix();
        let cholesky = covariance.cholesky().unwrap();
        let scales = [1.0; 3];
        let (expected, expected_state) = reference_draws(n, &cholesky, &means, &scales, seed);

        let mut state = RandomState::from_seed(seed);
        let from_vector =
            correlated_from_covariances::<f64>(n, &covars, &means, &sds, &mut state).unwrap();
        assert_eq!(from_vector.data, expected);
        assert_eq!(state, expected_state);

        let mut state = RandomState::from_seed(seed);
        let from_matrix =
            correlated_from_covariance_matrix::<f64>(n, &covariance, &means, &mut state).unwrap();
        assert_eq!(from_matrix.data, expected);
        assert_eq!(state, expected_state);
    }

    #[test]
    fn fill_and_vector_agree_for_every_input_form() {
        let n = 4;
        let seed = 55;
        let mut buf = [0.0; 12];
        let means = sample_means();
        let sds = sample_sds();
        let correlation = corr_matrix();
        let cholesky = correlation.cholesky().unwrap();
        let covariance = sample_cov_matrix();
        let covars = sample_covariances();

        let mut sv = RandomState::from_seed(seed);
        let vector = correlated::<f64>(n, &cholesky, &means, &sds, &mut sv).unwrap();
        let mut sf = RandomState::from_seed(seed);
        correlated_fill::<f64>(&mut buf, &cholesky, &means, &sds, &mut sf).unwrap();
        assert_eq!(buf.as_slice(), vector.data.as_slice());
        assert_eq!(sv, sf);

        let mut sv = RandomState::from_seed(seed);
        let vector = correlated_from_correlations::<f64>(n, &CORRS, &means, &sds, &mut sv).unwrap();
        let mut sf = RandomState::from_seed(seed);
        correlated_fill_from_correlations::<f64>(&mut buf, &CORRS, &means, &sds, &mut sf).unwrap();
        assert_eq!(buf.as_slice(), vector.data.as_slice());
        assert_eq!(sv, sf);

        let mut sv = RandomState::from_seed(seed);
        let vector =
            correlated_from_correlation_matrix::<f64>(n, &correlation, &means, &sds, &mut sv)
                .unwrap();
        let mut sf = RandomState::from_seed(seed);
        correlated_fill_from_correlation_matrix::<f64>(
            &mut buf,
            &correlation,
            &means,
            &sds,
            &mut sf,
        )
        .unwrap();
        assert_eq!(buf.as_slice(), vector.data.as_slice());
        assert_eq!(sv, sf);

        let mut sv = RandomState::from_seed(seed);
        let vector = correlated_from_covariances::<f64>(n, &covars, &means, &sds, &mut sv).unwrap();
        let mut sf = RandomState::from_seed(seed);
        correlated_fill_from_covariances::<f64>(&mut buf, &covars, &means, &sds, &mut sf).unwrap();
        assert_eq!(buf.as_slice(), vector.data.as_slice());
        assert_eq!(sv, sf);

        let mut sv = RandomState::from_seed(seed);
        let vector =
            correlated_from_covariance_matrix::<f64>(n, &covariance, &means, &mut sv).unwrap();
        let mut sf = RandomState::from_seed(seed);
        correlated_fill_from_covariance_matrix::<f64>(&mut buf, &covariance, &means, &mut sf)
            .unwrap();
        assert_eq!(buf.as_slice(), vector.data.as_slice());
        assert_eq!(sv, sf);
    }

    #[test]
    fn sampling_is_reproducible_and_advances_by_variable_count() {
        let n = 5;
        let means = sample_means();
        let sds = sample_sds();
        let mut out = [0.0; 15];

        let mut first = RandomState::from_seed(42);
        correlated_fill_from_correlations::<f64>(&mut out, &CORRS, &means, &sds, &mut first)
            .unwrap();

        let mut second = RandomState::from_seed(42);
        correlated_fill_from_correlations::<f64>(&mut out, &CORRS, &means, &sds, &mut second)
            .unwrap();
        assert_eq!(first, second);

        let mut expected = RandomState::from_seed(42);
        for _ in 0..(n * 3) {
            normal::next::<f64>(0.0, 1.0, &mut expected).unwrap();
        }
        assert_eq!(first, expected);

        let before = first.clone();
        let mut empty = [];
        correlated_fill_from_correlations::<f64>(&mut empty, &CORRS, &means, &sds, &mut first)
            .unwrap();
        assert_eq!(first, before);

        let empty =
            correlated_from_correlations::<f64>(0, &CORRS, &means, &sds, &mut first).unwrap();
        assert_eq!((empty.rows, empty.cols), (0, 3));
        assert!(empty.data.is_empty());
        assert_eq!(first, before);
    }

    #[test]
    fn invalid_inputs_are_rejected_without_advancing_state() {
        let mut state = RandomState::from_seed(123);
        let means = sample_means();
        let sds = sample_sds();
        let covars = sample_covariances();
        let correlation = corr_matrix();
        let cholesky = correlation.cholesky().unwrap();
        let covariance = sample_cov_matrix();
        let mut short_out = [0.0; 5];

        check_reject(
            &mut state,
            |s| correlated::<f64>(4, &cholesky, &[0.0, 0.0], &sds, s),
            ParamError::DimensionMismatch,
        );
        check_reject(
            &mut state,
            |s| correlated::<f64>(4, &cholesky, &means, &[1.0, 1.0], s),
            ParamError::DimensionMismatch,
        );
        check_reject(
            &mut state,
            |s| correlated::<f64>(4, &cholesky, &[f64::NAN, 0.0, 0.0], &sds, s),
            ParamError::NotFinite,
        );
        check_reject(
            &mut state,
            |s| correlated::<f64>(4, &cholesky, &means, &[1.0, -1.0, 1.0], s),
            ParamError::NegativeScale,
        );
        check_reject(
            &mut state,
            |s| correlated::<f64>(4, &cholesky, &means, &[1.0, f64::INFINITY, 1.0], s),
            ParamError::NotFinite,
        );
        check_reject(
            &mut state,
            |s| correlated_fill::<f64>(&mut short_out, &cholesky, &means, &sds, s),
            ParamError::DimensionMismatch,
        );

        let not_triangular = Matrix::new(vec![1.0, 0.2, 0.0, 1.0], 2, 2).unwrap();
        check_reject(
            &mut state,
            |s| correlated::<f64>(4, &not_triangular, &[0.0, 0.0], &[1.0, 1.0], s),
            ParamError::NotLowerTriangular,
        );
        let zero_diagonal = Matrix::new(vec![0.0, 0.0, 0.0, 1.0], 2, 2).unwrap();
        check_reject(
            &mut state,
            |s| correlated::<f64>(4, &zero_diagonal, &[0.0, 0.0], &[1.0, 1.0], s),
            ParamError::NotLowerTriangular,
        );

        check_reject(
            &mut state,
            |s| correlated_from_correlations::<f64>(4, &[0.5, 0.5], &means, &sds, s),
            ParamError::DimensionMismatch,
        );
        check_reject(
            &mut state,
            |s| correlated_from_correlations::<f64>(4, &[1.1], &[0.0, 0.0], &[1.0, 1.0], s),
            ParamError::InvalidCorrelation,
        );
        check_reject(
            &mut state,
            |s| correlated_from_correlations::<f64>(4, &[f64::NAN], &[0.0, 0.0], &[1.0, 1.0], s),
            ParamError::NotFinite,
        );
        check_reject(
            &mut state,
            |s| correlated_from_correlations::<f64>(4, &[-0.9, -0.9, -0.9], &means, &sds, s),
            ParamError::NotPositiveDefinite,
        );
        check_reject(
            &mut state,
            |s| correlated_fill_from_correlations::<f64>(&mut short_out, &CORRS, &means, &sds, s),
            ParamError::DimensionMismatch,
        );

        check_reject(
            &mut state,
            |s| correlated_from_covariances::<f64>(4, &covars[..2], &means, &sds, s),
            ParamError::DimensionMismatch,
        );
        check_reject(
            &mut state,
            |s| correlated_from_covariances::<f64>(4, &covars, &means, &[2.0, -0.5, 3.0], s),
            ParamError::NegativeScale,
        );
        check_reject(
            &mut state,
            |s| correlated_from_covariances::<f64>(4, &[f64::NAN, 1.8, 0.6], &means, &sds, s),
            ParamError::NotFinite,
        );
        check_reject(
            &mut state,
            |s| {
                correlated_from_covariances::<f64>(
                    4,
                    &[-0.9, -0.9, -0.9],
                    &means,
                    &[1.0, 1.0, 1.0],
                    s,
                )
            },
            ParamError::NotPositiveDefinite,
        );
        check_reject(
            &mut state,
            |s| correlated_fill_from_covariances::<f64>(&mut short_out, &covars, &means, &sds, s),
            ParamError::DimensionMismatch,
        );
        check_reject(
            &mut state,
            |s| correlated_from_covariance_matrix::<f64>(4, &covariance, &[0.0, 0.0], s),
            ParamError::DimensionMismatch,
        );

        let asymmetric = Matrix::new(vec![1.0, 0.2, 0.3, 1.0], 2, 2).unwrap();
        check_reject(
            &mut state,
            |s| {
                correlated_from_correlation_matrix::<f64>(
                    4,
                    &asymmetric,
                    &[0.0, 0.0],
                    &[1.0, 1.0],
                    s,
                )
            },
            ParamError::NotSymmetric,
        );
        let bad_diagonal = Matrix::new(vec![1.0, 0.2, 0.2, 0.5], 2, 2).unwrap();
        check_reject(
            &mut state,
            |s| {
                correlated_from_correlation_matrix::<f64>(
                    4,
                    &bad_diagonal,
                    &[0.0, 0.0],
                    &[1.0, 1.0],
                    s,
                )
            },
            ParamError::InvalidCorrelation,
        );
        let non_pd_corr = Matrix::from_corrs(&[-0.9, -0.9, -0.9]).unwrap();
        check_reject(
            &mut state,
            |s| correlated_from_correlation_matrix::<f64>(4, &non_pd_corr, &means, &sds, s),
            ParamError::NotPositiveDefinite,
        );
        check_reject(
            &mut state,
            |s| {
                correlated_fill_from_correlation_matrix::<f64>(
                    &mut short_out,
                    &correlation,
                    &means,
                    &sds,
                    s,
                )
            },
            ParamError::DimensionMismatch,
        );

        let negative_variance = Matrix::new(vec![1.0, 0.0, 0.0, -1.0], 2, 2).unwrap();
        check_reject(
            &mut state,
            |s| correlated_from_covariance_matrix::<f64>(4, &negative_variance, &[0.0, 0.0], s),
            ParamError::NegativeVariance,
        );
        let asymmetric_covariance = Matrix::new(vec![1.0, 0.1, 0.2, 1.0], 2, 2).unwrap();
        check_reject(
            &mut state,
            |s| correlated_from_covariance_matrix::<f64>(4, &asymmetric_covariance, &[0.0, 0.0], s),
            ParamError::NotSymmetric,
        );
        let non_pd_covariance = Matrix::from_covars(&[-0.9, -0.9, -0.9], &[1.0, 1.0, 1.0]).unwrap();
        check_reject(
            &mut state,
            |s| correlated_from_covariance_matrix::<f64>(4, &non_pd_covariance, &means, s),
            ParamError::NotPositiveDefinite,
        );
        check_reject(
            &mut state,
            |s| correlated_from_covariance_matrix::<f64>(4, &covariance, &[f64::NAN, 0.0, 0.0], s),
            ParamError::NotFinite,
        );
        check_reject(
            &mut state,
            |s| {
                correlated_fill_from_covariance_matrix::<f64>(
                    &mut short_out,
                    &covariance,
                    &means,
                    s,
                )
            },
            ParamError::DimensionMismatch,
        );
    }

    #[test]
    fn supports_f32_and_integer_output_types() {
        let mut state = RandomState::from_seed(9);

        let float_data =
            correlated_from_correlations::<f32>(4, &[0.5], &[1.0, 2.0], &[0.5, 1.5], &mut state)
                .unwrap();
        assert_eq!((float_data.rows, float_data.cols), (4, 2));

        let int_data =
            correlated_from_correlations::<i32>(3, &[0.5], &[0, 0], &[10, 20], &mut state).unwrap();
        assert_eq!((int_data.rows, int_data.cols), (3, 2));

        let unsigned_data =
            correlated_from_correlations::<u32>(3, &[0.5], &[0, 0], &[10, 20], &mut state).unwrap();
        assert_eq!((unsigned_data.rows, unsigned_data.cols), (3, 2));

        let signed_data =
            correlated_from_correlations::<i64>(3, &[0.5], &[0, 0], &[10, 20], &mut state).unwrap();
        assert_eq!((signed_data.rows, signed_data.cols), (3, 2));

        let larger_unsigned =
            correlated_from_correlations::<u64>(3, &[0.5], &[0, 0], &[10, 20], &mut state).unwrap();
        assert_eq!((larger_unsigned.rows, larger_unsigned.cols), (3, 2));

        let before = state.clone();
        let result = correlated_from_correlations::<i32>(3, &[0.5], &[0, 0], &[-1, 1], &mut state);
        assert_eq!(result.err(), Some(ParamError::NegativeScale));
        assert_eq!(state, before);
    }

    #[test]
    fn all_dimension_paths_match_reference() {
        for variables in 1usize..=13 {
            let pairs = variables * (variables - 1) / 2;
            let corrs = vec![0.2; pairs];
            let means = (0..variables)
                .map(|index| index as f64 * 0.5 - 2.0)
                .collect::<Vec<_>>();
            let sds = (0..variables)
                .map(|index| 0.5 + index as f64 * 0.25)
                .collect::<Vec<_>>();
            let n = 6;
            let seed = 123 + variables as u64;

            let correlation = Matrix::from_corrs(&corrs).unwrap();
            let cholesky = correlation.cholesky().unwrap();
            let (expected, expected_state) = reference_draws(n, &cholesky, &means, &sds, seed);

            let mut fill = vec![0.0; n * variables];
            let mut state = RandomState::from_seed(seed);
            correlated_fill_from_correlations::<f64>(&mut fill, &corrs, &means, &sds, &mut state)
                .unwrap();
            assert_eq!(fill, expected, "fill mismatch for {variables} variables");
            assert_eq!(state, expected_state);

            let mut state = RandomState::from_seed(seed);
            let data =
                correlated_from_correlations::<f64>(n, &corrs, &means, &sds, &mut state).unwrap();
            assert_eq!(
                data.data, expected,
                "matrix mismatch for {variables} variables"
            );
            assert_eq!((data.rows, data.cols), (n, variables));
            assert_eq!(state, expected_state);

            let mut covars = Vec::with_capacity(pairs);
            for row in 0..variables {
                for col in row + 1..variables {
                    covars.push(corrs[covars.len()] * sds[row] * sds[col]);
                }
            }
            let covariance = Matrix::from_covars(&covars, &sds).unwrap();
            let c_cholesky = covariance.cholesky().unwrap();
            let ones = vec![1.0; variables];
            let (expected_cov, expected_cov_state) =
                reference_draws(n, &c_cholesky, &means, &ones, seed + 1);

            let mut state = RandomState::from_seed(seed + 1);
            let cov_data =
                correlated_from_covariances::<f64>(n, &covars, &means, &sds, &mut state).unwrap();
            assert_eq!(
                cov_data.data, expected_cov,
                "covariance mismatch for {variables} variables"
            );
            assert_eq!(state, expected_cov_state);

            let mut state = RandomState::from_seed(seed);
            let empty =
                correlated_from_correlations::<f64>(0, &corrs, &means, &sds, &mut state).unwrap();
            assert_eq!((empty.rows, empty.cols), (0, variables));
            assert!(empty.data.is_empty());
            assert_eq!(state, RandomState::from_seed(seed));
        }
    }
}
