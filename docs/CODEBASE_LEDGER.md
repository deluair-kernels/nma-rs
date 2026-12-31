# Codebase ledger

| Module | Responsibility | Verified property |
|---|---|---|
| `crates/nma-core/src/lib.rs` | Dense Cholesky inverse, log determinant, seeded SplitMix64 and Box–Muller | Singular information fails. Fixed seeds reproduce chains. |
| `network.rs` | Study elimination, grounded graph, DL trace, REML, design Q, split, pairwise sweep | Shared control covariance, direction, design df and Q, no indirect path, equal-variance solutions, scalar/batch agreement |
| `bayes.rs` | Likelihoods, sparse predictors, independent latent coordinates for multi-arm effects, time basis, rankograms | Central differences for all four families, explicit mixture probabilities, ½ correlation, repeated powers, ties |
| `sampler.rs` | Leapfrog, NUTS subtree recursion with reusable frames, HMC, warmup and diagnostics | Both samplers recover conjugate posterior mean 0.8 and variance 0.6 within 0.05 |
| `population.rs` | Damped Newton, tilt influence functions, stratified resampling, standardized GLM, Halton points | Balance, ESS, support rejection, linear transport, marginal logistic effect and robust SE |
| `crates/nma-cli/src/main.rs` | Headerless input, model selection, estimates and draws | Python checks the release binary against inverse-variance fits and numerical posterior integration |
| `crates/nma-cli/src/bin/kernel.rs` | In-process timing of the library | External process launch and I/O excluded |

## Local receipts

`scripts/verify.sh` runs formatting, strict Clippy, release tests and builds, Clang -O3 and `benchmarks/check.py`. The script rejects hosted workflows and tracked runner artifacts. The 11 named tests live in [inference.rs](../crates/nma-core/tests/inference.rs). Algebraic test cases are separate from the published trial counts used for timing.

On the 26-trial HSAUR data, the independent inverse-variance calculation gives Q = 34.873957 on 25 df, DL τ² = 0.04737594 and REML τ² ≈ 0.05483548. Estimates and SEs are compared at absolute tolerance 10⁻⁷ plus relative tolerance 10⁻⁸. For Blondal89, a deterministic 801 × 801 quadrature grid checks the mean and SD of 10,000 NUTS log odds ratio draws within 0.025.

[Machine-readable receipt](../benchmarks/results.json) contains the versions, raw timings, unrounded totals, integer checksums and parity values. The C program and Python implementation are independent of Rust. No external package parity is claimed for the full Bayesian hierarchy, STC or ML-NMR.
