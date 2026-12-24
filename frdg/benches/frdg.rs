//! Criterion benchmarks for `frdg`.

use criterion::{Criterion, criterion_group, criterion_main};
use frdg::b64::{Matrix, RandomState, correlated, normal, uniform};
use std::{hint::black_box, time::Duration};

// number of times the for loop is repeated
const BATCHES: usize = 100_000;

// size of output vector for each function
const SAMPLES_PER_BATCH: usize = 10_000;

// correlated setup: 4 variables, 10,000 rows per batch (40,000 values)
const NVARS: usize = 4;
const CORRELATED_ROWS: usize = 10_000;

// AR(1)-style correlation matrix with rho = 0.6, upper triangle in row-major order
const CORRS: [f64; 6] = [0.6, 0.36, 0.216, 0.6, 0.36, 0.6];

// same variables with SDS = [1.0, 2.0, 0.5, 1.5]
const COVARS: [f64; 6] = [1.2, 0.18, 0.324, 0.6, 1.08, 0.45];

const MEANS: [f64; NVARS] = [1.5, -2.0, 0.25, 4.0];
const SDS: [f64; NVARS] = [1.0, 2.0, 0.5, 1.5];

fn corr_matrix() -> Matrix<f64> {
    Matrix::from_corrs(&CORRS).unwrap()
}

fn cov_matrix() -> Matrix<f64> {
    Matrix::from_covars(&COVARS, &SDS).unwrap()
}

fn uniform_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("uniform/f64/100000x10000", |bencher| {
        bencher.iter(|| {
            for _ in 0..BATCHES {
                black_box(uniform::uniform::<f64>(SAMPLES_PER_BATCH, 0.0, 100.0, &mut state).unwrap());
            }
        });
    });
}

fn uniform_fill_f64_vec(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = vec![0f64; SAMPLES_PER_BATCH];

    c.bench_function("uniform/f64/fill_vec/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                black_box(uniform::uniform_fill::<f64>(&mut buff, 0.0, 100.0, &mut state).unwrap())
            }
        });
    });
}

fn uniform_fill_f64_arr(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = [0f64; SAMPLES_PER_BATCH];

    c.bench_function("uniform/f64/fill_arr/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                black_box(uniform::uniform_fill::<f64>(&mut buff, 0.0, 100.0, &mut state).unwrap())
            }
        });
    });
}

fn uniform_i64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("uniform/i64/100000x10000", |bencher| {
        bencher.iter(|| {
            for _ in 0..BATCHES {
                black_box(uniform::uniform::<i64>(SAMPLES_PER_BATCH, 0, 100, &mut state).unwrap());
            }
        });
    });
}

fn uniform_fill_i64_vec(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = vec![0i64; SAMPLES_PER_BATCH];

    c.bench_function("uniform/i64/fill_vec/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                black_box(uniform::uniform_fill::<i64>(&mut buff, 0, 100, &mut state).unwrap())
            }
        });
    });
}

fn uniform_fill_i64_arr(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = [0i64; SAMPLES_PER_BATCH];

    c.bench_function("uniform/i64/fill_arr/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                black_box(uniform::uniform_fill::<i64>(&mut buff, 0, 100, &mut state).unwrap())
            }
        });
    });
}

fn normal_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("normal/f64/100000x10000", |bencher| {
        bencher.iter(|| {
            for _ in 0..BATCHES {
                black_box(normal::normal::<f64>(SAMPLES_PER_BATCH, 0.0, 1.0, &mut state).unwrap());
            }
        });
    });
}

fn normal_fill_f64_vec(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = vec![0f64; SAMPLES_PER_BATCH];

    c.bench_function("normal/f64/fill_vec/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                black_box(normal::normal_fill::<f64>(&mut buff, 0.0, 1.0, &mut state).unwrap())
            }
        });
    });
}

fn normal_fill_f64_arr(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = [0f64; SAMPLES_PER_BATCH];

    c.bench_function("normal/f64/fill_arr/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                black_box(normal::normal_fill::<f64>(&mut buff, 1.0, 0.0, &mut state).unwrap())
            }
        });
    });
}

fn correlated_chol_precomputed_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let cholesky = corr_matrix().cholesky().unwrap();

    c.bench_function("correlated/f64/chol_precomputed/100000x10000x4", |bencher| {
        bencher.iter(|| {
            for _ in 0..BATCHES {
                black_box(
                    correlated::correlated::<f64>(
                        CORRELATED_ROWS,
                        &cholesky,
                        &MEANS,
                        &SDS,
                        &mut state,
                    )
                    .unwrap(),
                );
            }
        });
    });
}

fn correlated_fill_chol_precomputed_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = vec![0f64; CORRELATED_ROWS * NVARS];
    let cholesky = corr_matrix().cholesky().unwrap();

    c.bench_function(
        "correlated/f64/fill_chol_precomputed/100000x10000x4",
        |bencher| {
            bencher.iter(|| {
                for _ in 0..BATCHES {
                    black_box(
                        correlated::correlated_fill::<f64>(
                            &mut buff,
                            &cholesky,
                            &MEANS,
                            &SDS,
                            &mut state,
                        )
                        .unwrap(),
                    );
                }
            });
        },
    );
}

fn correlated_from_correlations_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("correlated/f64/from_correlations/100000x10000x4", |bencher| {
        bencher.iter(|| {
            for _ in 0..BATCHES {
                black_box(
                    correlated::correlated_from_correlations::<f64>(
                        CORRELATED_ROWS,
                        &CORRS,
                        &MEANS,
                        &SDS,
                        &mut state,
                    )
                    .unwrap(),
                );
            }
        });
    });
}

fn correlated_fill_from_correlations_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = vec![0f64; CORRELATED_ROWS * NVARS];

    c.bench_function("correlated/f64/fill_from_correlations/100000x10000x4", |bencher| {
        bencher.iter(|| {
            for _ in 0..BATCHES {
                black_box(
                    correlated::correlated_fill_from_correlations::<f64>(
                        &mut buff,
                        &CORRS,
                        &MEANS,
                        &SDS,
                        &mut state,
                    )
                    .unwrap(),
                );
            }
        });
    });
}

fn correlated_from_covariances_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("correlated/f64/from_covariances/100000x10000x4", |bencher| {
        bencher.iter(|| {
            for _ in 0..BATCHES {
                black_box(
                    correlated::correlated_from_covariances::<f64>(
                        CORRELATED_ROWS,
                        &COVARS,
                        &MEANS,
                        &SDS,
                        &mut state,
                    )
                    .unwrap(),
                );
            }
        });
    });
}

fn correlated_fill_from_covariances_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = vec![0f64; CORRELATED_ROWS * NVARS];

    c.bench_function("correlated/f64/fill_from_covariances/100000x10000x4", |bencher| {
        bencher.iter(|| {
            for _ in 0..BATCHES {
                black_box(
                    correlated::correlated_fill_from_covariances::<f64>(
                        &mut buff,
                        &COVARS,
                        &MEANS,
                        &SDS,
                        &mut state,
                    )
                    .unwrap(),
                );
            }
        });
    });
}

fn correlated_from_correlation_matrix_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let matrix = corr_matrix();

    c.bench_function(
        "correlated/f64/from_correlation_matrix/100000x10000x4",
        |bencher| {
            bencher.iter(|| {
                for _ in 0..BATCHES {
                    black_box(
                        correlated::correlated_from_correlation_matrix::<f64>(
                            CORRELATED_ROWS,
                            &matrix,
                            &MEANS,
                            &SDS,
                            &mut state,
                        )
                        .unwrap(),
                    );
                }
            });
        },
    );
}

fn correlated_fill_from_correlation_matrix_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = vec![0f64; CORRELATED_ROWS * NVARS];
    let matrix = corr_matrix();

    c.bench_function(
        "correlated/f64/fill_from_correlation_matrix/100000x10000x4",
        |bencher| {
            bencher.iter(|| {
                for _ in 0..BATCHES {
                    black_box(
                        correlated::correlated_fill_from_correlation_matrix::<f64>(
                            &mut buff,
                            &matrix,
                            &MEANS,
                            &SDS,
                            &mut state,
                        )
                        .unwrap(),
                    );
                }
            });
        },
    );
}

fn correlated_from_covariance_matrix_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let matrix = cov_matrix();

    c.bench_function(
        "correlated/f64/from_covariance_matrix/100000x10000x4",
        |bencher| {
            bencher.iter(|| {
                for _ in 0..BATCHES {
                    black_box(
                        correlated::correlated_from_covariance_matrix::<f64>(
                            CORRELATED_ROWS,
                            &matrix,
                            &MEANS,
                            &mut state,
                        )
                        .unwrap(),
                    );
                }
            });
        },
    );
}

fn correlated_fill_from_covariance_matrix_f64(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = vec![0f64; CORRELATED_ROWS * NVARS];
    let matrix = cov_matrix();

    c.bench_function(
        "correlated/f64/fill_from_covariance_matrix/100000x10000x4",
        |bencher| {
            bencher.iter(|| {
                for _ in 0..BATCHES {
                    black_box(
                        correlated::correlated_fill_from_covariance_matrix::<f64>(
                            &mut buff,
                            &matrix,
                            &MEANS,
                            &mut state,
                        )
                        .unwrap(),
                    );
                }
            });
        },
    );
}

criterion_group!{
    name = benches;
    config = Criterion::default()
        .sample_size(25)
        .measurement_time(Duration::from_secs(600));
    targets =
        //uniform_f64,
        //uniform_fill_f64_vec,
        //uniform_fill_f64_arr,
        //uniform_i64,
        //uniform_fill_i64_vec,
        //uniform_fill_i64_arr,
        //normal_f64,
        //normal_fill_f64_vec,
        normal_fill_f64_arr,
        correlated_chol_precomputed_f64,
        correlated_fill_chol_precomputed_f64,
        correlated_from_correlations_f64,
        correlated_fill_from_correlations_f64,
        correlated_from_covariances_f64,
        correlated_fill_from_covariances_f64,
        correlated_from_correlation_matrix_f64,
        correlated_fill_from_correlation_matrix_f64,
        correlated_from_covariance_matrix_f64,
        correlated_fill_from_covariance_matrix_f64
}
criterion_main!(benches);
