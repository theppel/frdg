# `frdg` - The **F**ast **R**andom **D**istribution **G**enerator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Work in progress

A fast, reproducible random distribution generator based on the Xoshiro256++ algorithm, for an eventual port to Python.

### Planned Functionality for version 0.1.0:

- [x] Random uniform
- [x] Random normal
- [x] Correlated normal data
  - [x] From a vector of correlations
  - [x] From a correlation matrix
  - [x] From a covariance matrix

Current approximate benchmarks against numpy (based on functions in a private repo I'm adding into this crate):

| Distribution             |                            | `frdg` - easiest (s) | `frdg` - fastest (s) | `numpy` (s) | Improvement  |
| -------------------------|--------------------------- | -------------------- | -------------------- | ----------- | ------------ |
| Uniform (Integers)       |                            | 0.98                 | 0.98                 | 1.93        | 1.91x        |
| Uniform (Floats)         |                            | 1.03                 | 0.94                 | 1.27        | 1.35x        |
| Normal                   |                            | 1.67                 | 1.60                 | 6.92        | 4.14 - 4.33x |
| Correlated (4 variables) | From Correlations          | 8.24                 | 7.68                 | 32.45       | 3.94 - 4.23x |
|                          | From Covariances           | 8.26                 | 7.74                 | 33.49       | 4.05 - 4.33x |
|                          | From Correlation Matrix    | 8.26                 | 7.66                 | 33.67       | 4.08 - 4.40x |
|                          | From Covariance Matrix     | 8.24                 | 7.68                 | 33.28       | 4.04 - 4.33x |
|                          | From Pre-Decomposed Matrix | 8.23                 | 7.65                 | 32.55       | 3.96 - 4.25x |

For 100,000 iterations of generating 10,000 numbers on my own computer (12<sup>th</sup> gen core i5-1235U × 12) on a single P thread

`numpy` estimations based on the fastest version of `numpy.Generator` using either `PCG64`, `PCG64DXSM`, `SFC64`, `Philox`, and `MT19937`.

Note: This is not entirely fair - based on loops in rust vs python
