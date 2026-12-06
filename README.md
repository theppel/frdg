# `frdg` - The **F**ast **R**andom **D**istribution **G**enerator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Work in progress

A fast, reproducible random distribution generator based on the Xoshiro256++ algorithm, for an eventual port to Python.

### Planned Functionality for version 0.1.0:

- [ ] Random uniform
- [ ] Random normal
- [ ] Correlated normal data
  - [ ] From a vector of correlations
  - [ ] From a correlation matrix
  - [ ] From a covariance matrix

Current approximate benchmarks against numpy (based on functions in a private repo I'm adding into this crate):

| Distribution             | `frdg` - easiest implementation (s) | `frdg` - fastest implementation (s) | `numpy` (s) | Improvement |
| ------------------------ | ----------------------------------- | ----------------------------------- | ----------- | ----------- |
| Uniform (Integers)       | 1.05                                | 1.03                                | 2.24        | 2.1x        |
| Uniform (Floats)         | 1.07                                | 0.97                                | 2.82        | 2.6x        |
| Normal                   | 1.8                                 | -                                   | 13          | 7.2x        |
| Correlated (4 variables) | 16.7                                | -                                   | 52.8        | 3.1x        |

For 100,000 iterations of generating 10,000 numbers on my own machine on a single P thread

Note: This is not entirely fair - based on loops in rust vs python
