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

| Distribution | `frdg` (s) | `numpy` (s) | Improvement |
| ------------ | ------ | ------- | ----------- |
| Uniform (Integers) | 1.5 | 2.25 | 1.5x |
| Uniform (Floats) | 1 | 2.8 | 2.8x |
| Normal | 1.8 | 13 | 7.2x |
| Correlated (4 variables) | 16.7 | 52.8 | 3.1x |

For 100,000 iterations of generating 10,000 numbers on my own machine

Note: This is not entirely fair - based on loops in rust vs python
