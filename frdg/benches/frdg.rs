//! Criterion benchmarks for `frdg`.

use criterion::{Criterion, criterion_group, criterion_main};
use frdg::b64::{engine::RandomState, uniform, normal};
use std::{hint::black_box, time::Duration};

// number of times the for loop is repeated
const BATCHES: usize = 100_000;

// size of output vector for each function
const SAMPLES_PER_BATCH: usize = 10_000;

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

criterion_group!{
    name = benches;
    config = Criterion::default()
        .sample_size(50)
        .measurement_time(Duration::from_secs(120));
    targets =
        //uniform_f64,
        //uniform_fill_f64_vec,
        //uniform_fill_f64_arr,
        //uniform_i64,
        //uniform_fill_i64_vec,
        uniform_fill_i64_arr,
        normal_f64,
        normal_fill_f64_vec,
        normal_fill_f64_arr
}
criterion_main!(benches);
