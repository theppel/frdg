# `frdg` - The **F**ast **R**andom **D**istribution **G**enerator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Work in progress

A fast, reproducible random distribution generator based on the Xoshiro256++ algorithm, for an eventual port to Python.

### Planned Functionality for version 0.1.0:

- [x] Random uniform
- [x] Random normal
- [ ] Correlated normal data
  - [ ] From a vector of correlations
  - [ ] From a correlation matrix
  - [ ] From a covariance matrix

Current approximate benchmarks against numpy (based on functions in a private repo I'm adding into this crate):

| Distribution             | `frdg` - easiest implementation (s) | `frdg` - fastest implementation (s) | `numpy` (s) | Improvement |
| ------------------------ | ----------------------------------- | ----------------------------------- | ----------- | ----------- |
| Uniform (Integers)       | 0.98                                | 1.03                                | 2.24        | 2.3x        |
| Uniform (Floats)         | 1.03                                | 0.94                                | 2.06        | 2.2x        |
| Normal                   | 1.67                                | 1.60                                | 7.56        | 4.7x        |
| Correlated (4 variables) | 16.7                                | -                                   | 33.5        | 2.0x        |

For 100,000 iterations of generating 10,000 numbers on my own computer (12<sup>th^</sup> gen core i5-1235U × 12) on a single P thread

`numpy` estimations based on the fastest version of `numpy.Generator` using either `PCG64`, `PCG64DXSM`, `SFC64`, `Philox`, and `MT19937`.

Note: This is not entirely fair - based on loops in rust vs python
