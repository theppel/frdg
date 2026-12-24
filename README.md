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
| Uniform (Integers)       |                            | 0.98                 | 0.98                 | 1.93        | 1.97x        |
| Uniform (Floats)         |                            | 1.03                 | 0.94                 | 1.55        | 1.50 - 1.65x |
| Normal                   |                            | 1.67                 | 1.60                 | 6.92        | 4.14 - 4.33x |
| Correlated (4 variables) | From Correlations          | 13.41                | 12.90                | 55.15       | 4.11 - 4.28x |
|                          | From Covariances           | 13.40                | 12.91                | 49.24       | 3.67 - 3.81x |
|                          | From Correlation Matrix    | 13.41                | 12.91                | 54.94       | 4.10 - 4.26x |
|                          | From Covariance Matrix     | 13.40                | 12.91                | 49.01       | 3.66 - 3.80x |
|                          | From Pre-Decomposed Matrix | 13.40                | 12.88                | 42.62       | 3.18 - 3.31x |

For 100,000 iterations of generating 10,000 numbers on my own computer (12<sup>th</sup> gen core i5-1235U × 12) on a single P thread

`numpy` estimations based on the fastest version of `numpy.Generator` using either `PCG64`, `PCG64DXSM`, `SFC64`, `Philox`, and `MT19937`.

Note: This is not entirely fair - based on loops in rust vs python
