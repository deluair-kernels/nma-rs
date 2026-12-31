# Codebase ledger

## Verified locally on 2026-12-31

| Component | Implementation and checks |
|---|---|
| `crates/nma-core/src/lib.rs` | Dense Cholesky inverse and log determinant, SplitMix64 and Box–Muller. Disconnected graph information must fail. |
| `network.rs` | Study intercept elimination, grounded Laplacian, DL residual trace, REML score, design Q and whole-study evidence splits. Verified fixed, DL and REML against direct inverse-variance pooling and a SciPy score root on 26 trials. |
| `bayes.rs` | Sparse predictors, four likelihoods, noncentral multi-arm deviations, fractional polynomials, ML-NMR integration and rankograms. Checked by finite differences, explicit mixtures, shared-control correlations and tie examples. |
| `sampler.rs` | Slice NUTS and HMC with reusable tree frames, dual averaging and identity mass. Classical split R-hat and initial monotone paired ESS use equal chain lengths and omit the middle draw for odd lengths. |
| `population.rs` | Column-scaled SVD, entropy weights, tilt influence functions, marginal GLM standardization and Halton points. Both stratified bootstraps refit each replicate and hold the target fixed. |
| `crates/nma-cli/src/{input,main}.rs` | Headered CSV, JSON arrays and legacy stdin. Selected-field missingness fails by default. A manual JSON conversion of the smoking file reproduced the CSV estimate. A null quit count failed by default and retained 25 studies with explicit omission. |
| `benchmarks/check.py` | Independent SciPy, NumPy and statsmodels checks, named-file schema and hash checks, full elementwise kernel comparisons. The [receipt](../benchmarks/results.json) stores versions, samples, speedups, checksums, empirical estimates and errors. |

## Resolved on 2026-12-31

- Fixed I² for zero residual df and centered residuals within studies before calculating Q. Reduced the study trace correction from cubic to quadratic in arm count. With arm precision `w` at the current τ² and centered residual `e`, the derivative of negative twice restricted log likelihood is the DL trace term minus `Σ(we)²/2`. The fitted objective is compared with the boundary.
- Connectivity now requires paths through shared study-interval baselines. Random coordinates still group by study. Aggregate binary tails and Poisson rates integrate on the log scale. All-event cloglog skips the zero-count survival contribution. The four-chain smoking example exposed rank probability drift above one from summing fractional per-draw probabilities. Rank masses now normalize once per treatment.
- Redundant STC directions are removed in scaled coordinates. Target designs outside the observed row space fail. Duplicate bed columns preserved the CMS fit. Aliasing the treatment with a covariate rejected counterfactual predictions. Compatible constant MAIC moments do not require a tilt direction.
- STC HC1 uses n/(n−k) with numerical rank k. HC2 and HC3 use working leverage. CRV1 uses G/(G−1) times (n−1)/(n−k). CRV2 and CRV3 apply inverse square-root and inverse cluster residual operators in coefficient space. CRV3 uses (G−1)/G. A separate observation-space eigensolve checks both on the CMS extract. Bartlett HAC has no small-sample multiplier. Its four-lag check uses file order for numerical verification only.
- The [manifest](../data/MANIFEST.md) pins three inputs. A SciPy root and independently calculated tilt influence function verify CMS MAIC. The patient-clustered UCI logistic estimate and SE are checked against a statsmodels fit and marginal delta method. These examples are observational.
- The local gate runs formatting, strict Clippy, the [11 release tests](../crates/nma-core/tests/inference.rs), release build and native references. Rust and Clang use the same grid partition and worker count, with native CPU targeting. Every measured output is checked to absolute tolerance 10⁻¹⁰. The single-trial Bayesian check compares the mean and SD of 10,000 NUTS draws to 801 × 801 quadrature with Monte Carlo tolerance 0.025. Hosted workflows and tracked runner artifacts fail verification.

## Open limitations on 2026-12-31

- **Validation, high for clinical use.** The trial file is a two-treatment comparison. Multi-treatment splits and random covariance have algebraic coverage. Full hierarchical and ML-NMR parity against external packages remains unverified. Rscript was absent, so the optional base R benchmark was unexecuted.
- **Provenance, medium.** The supplied FY2024 CMS extract lacks the originating release date and selection logic. Its descriptive results apply only to the committed reports.
- **Inference, medium.** The REML search assumes a relevant bracketed root. The sampler lacks mass adaptation and rank-normalized diagnostics. Binary aggregate ML-NMR uses a binomial approximation. Nonlinear cluster corrections use local working information. Resampling is by row within arm, without cluster resampling.
