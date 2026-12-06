# `frdg` - The **F**ast **R**andom **D**istribution **G**enerator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Work in progress

A fast, reproducible random distribution generator based on the Xoshiro256++ algorithm, for an eventual port to Python.

### Planned Functionality for version 0.1.0:

- [x] Random uniform
- [ ] Random normal
- [ ] Correlated normal data
  - [ ] From a vector of correlations
  - [ ] From a correlation matrix
  - [ ] From a covariance matrix

Current approximate benchmarks against numpy (based on functions in a private repo I'm adding into this crate):

| Distribution             | `frdg` - easiest implementation (s) | `frdg` - fastest implementation (s) | `numpy` (s) | Improvement |
| ------------------------ | ----------------------------------- | ----------------------------------- | ----------- | ----------- |
| Uniform (Integers)       | 1.05                                | 1.03                                | 2.24        | 2.1x        |
| Uniform (Floats)         | 1.07                                | 0.97                                | 2.06        | 1.9x        |
| Normal                   | 1.8                                 | -                                   | 7.56        | 4.2x        |
| Correlated (4 variables) | 16.7                                | -                                   | 33.5        | 2.0x        |

For 100,000 iterations of generating 10,000 numbers on my own machine on a single P thread

`numpy` estimations based on the fastest version of `numpy.Generator` using either `PCG64`, `PCG64DXSM`, `SFC64`, `Philox`, and `MT19937`.

Note: This is not entirely fair - based on loops in rust vs python
