//! Criterion benchmarks for `frdg`.

use criterion::{Criterion, criterion_group, criterion_main};
use frdg::b64::{engine::RandomState, uniform};
use std::{hint::black_box, time::Duration};

const BATCHES: usize = 100_000;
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

fn uniform_fill_f64_vec_in(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("uniform/f64/fill_vec_in/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                let mut buff = black_box(vec![0f64; SAMPLES_PER_BATCH]);
                uniform::uniform_fill::<f64>(&mut buff, 0.0, 100.0, &mut state).unwrap();
                black_box(buff);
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

fn uniform_fill_f64_arr_in(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("uniform/f64/fill_arr_in/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                let mut buff = black_box([0f64; SAMPLES_PER_BATCH]);
                uniform::uniform_fill::<f64>(&mut buff, 0.0, 100.0, &mut state).unwrap();
                black_box(buff);
            }
        });
    });
}

fn uniform_i32(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("uniform/i32/100000x10000", |bencher| {
        bencher.iter(|| {
            for _ in 0..BATCHES {
                black_box(uniform::uniform::<i32>(SAMPLES_PER_BATCH, 0, 100, &mut state).unwrap());
            }
        });
    });
}

fn uniform_fill_i32_vec(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = vec![0i32; SAMPLES_PER_BATCH];

    c.bench_function("uniform/i32/fill_vec/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                black_box(uniform::uniform_fill::<i32>(&mut buff, 0, 100, &mut state).unwrap())
            }
        });
    });
}

fn uniform_fill_i32_vec_in(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("uniform/i32/fill_vec_in/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                let mut buff = black_box(vec![0i32; SAMPLES_PER_BATCH]);
                uniform::uniform_fill::<i32>(&mut buff, 0, 100, &mut state).unwrap();
                black_box(buff);
            }
        });
    });
}

fn uniform_fill_i32_arr(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);
    let mut buff = [0i32; SAMPLES_PER_BATCH];

    c.bench_function("uniform/i32/fill_arr/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                black_box(uniform::uniform_fill::<i32>(&mut buff, 0, 100, &mut state).unwrap())
            }
        });
    });
}

fn uniform_fill_i32_arr_in(c: &mut Criterion) {
    let mut state = RandomState::from_seed(42);

    c.bench_function("uniform/i32/fill_arr_in/100000x10000", |bencher| {
        bencher.iter(||{
            for _ in 0..BATCHES {
                let mut buff = black_box([0i32; SAMPLES_PER_BATCH]);
                uniform::uniform_fill::<i32>(&mut buff, 0, 100, &mut state).unwrap();
                black_box(buff);
            }
        });
    });
}

criterion_group!{
    name = benches;
    config = Criterion::default()
        .sample_size(50)
        .measurement_time(Duration::from_secs(60));
    targets =
        uniform_f64,
        uniform_fill_f64_vec,
        uniform_fill_f64_vec_in,
        uniform_fill_f64_arr,
        uniform_fill_f64_arr_in,
        uniform_i32,
        uniform_fill_i32_vec,
        uniform_fill_i32_vec_in,
        uniform_fill_i32_arr,
        uniform_fill_i32_arr_in
}
criterion_main!(benches);
