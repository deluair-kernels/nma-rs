# nma-rs

Network meta-analysis and population-adjusted indirect comparisons in dependency-free Rust. The workspace contains the `nma-core` library and the `nma` command. Inference runs locally without JAGS, Stan or an R runtime.

## Run a comparison

Build with a current stable Rust toolchain. The example converts [26 nicotine-gum trials](https://vincentarelbundock.github.io/Rdatasets/doc/HSAUR/smoking.html) into arm log odds and sampling variances. All four cells are positive in each study.

```sh
cargo build --release
awk -F, 'NR>1 {
  print $1,0,log($4/($5-$4)),1/$4+1/($5-$4)
  print $1,1,log($2/($3-$2)),1/$2+1/($3-$2)
}' benchmarks/smoking.csv | target/release/nma network reml

awk -F, 'NR>1 {print NR,0,$4,$5,0,1; print NR,1,$2,$3,0,1}' \
  benchmarks/smoking.csv | target/release/nma bayes logit random 2000 42 - > target/draws.txt
target/release/nma --help
```

Inputs are whitespace-delimited, without headers. Treatments are contiguous integers from zero. The effect of B versus A is B minus A on the analysis scale.

| Command | Input per line | Output |
|---|---|---|
| `network fixed\|dl\|reml [A B]` | study treatment estimate variance | Q components, I², τ², effects and SEs, optional evidence split |
| `bayes family fixed\|random draws seed powers [modifiers]` | study treatment outcome denominator interval time [points…] | parameter draws on stdout, diagnostics and ranking on stderr |
| `maic anchored\|unanchored link external se targets [reps seed]` | active y x… | effect, sandwich SE, ESS, imbalance, optional bootstrap SE |
| `stc anchored\|unanchored link external se modifiers` | active y x… plus lines of `target x…` | standardized effect and robust SE |

For Bayes use `logit` (events, total), `normal` (mean, SE), `poisson` (events, exposure) or `cloglog` (events, total/duration, default duration 1). Use positive evaluation times. Powers, targets and zero-based modifier indices are comma lists. Use `-` for an empty list. Each optional point is a comma-separated covariate vector. Use one for an individual and multiple points for an aggregate population. CLI rankings favor larger effects at time 1 and zero covariates. For mortality, use the library to reverse the ranking.

For MAIC/STC use `identity`, `logit` or `log`. Active is 1 for the index treatment and 0 for the shared anchor. Supply an independent comparator-minus-anchor estimate and SE on the same link scale. For an unanchored comparison supply only active patients and an absolute comparator estimate. Include all relevant prognostic factors for unanchored transport. Target moments are treated as fixed.

## Library

```rust
use nma_core::{Estimate, Result, network::{fit, Method, Study}};
use nma_core::{bayes::{Model, Row, Spec, Ranking, rank}, sampler::{Config, Density, sample}};

fn contrast(studies: &[Study], a: usize, b: usize) -> Result<Estimate> {
    fit(studies, Method::Reml)?.contrast(a, b)
}

fn hazard_ranking(rows: &[Row], time: f64) -> Result<Ranking> {
    let spec = Spec { powers: vec![0.0], random: true, ..Spec::default() };
    let model = Model::new(rows, spec)?;
    let chain = sample(&model, &vec![0.0; model.dim()], Config::default())?;
    let effects = chain.draws.iter().map(|x| model.effects(x, time, &[]))
        .collect::<Result<Vec<_>>>()?;
    rank(&effects, false)
}
```

For ML-NMR, generate aggregate `Row.points` using `population::qmc(dim, count, transform)`. The transform maps an open-unit-cube Halton point to the joint target distribution. Keep these points fixed across draws. Specify treatment interactions in `Spec.modifiers`. See [integration tests](crates/nma-core/tests/inference.rs) for complete calls.

## Estimators

- **Graph GLS** follows [Rücker (2012)](https://doi.org/10.1002/jrsm.1058). Within each study, eliminate the intercept with `P = diag(w) − wwᵀ/Σw`, where `wᵢ = 1/(vᵢ + τ²/2)`. Sum the resulting Laplacians and solve after grounding treatment zero. DL uses `max(0, (Q−df)/(tr(R)/2))` with R the full residual precision at τ² zero. REML minimizes the restricted Gaussian negative log likelihood. Fixed-weight Q splits into within-design heterogeneity and between-design inconsistency. I² is `max(0,1−df/Q)`. Node splitting removes entire direct studies from the indirect network.
- **Bayesian NMA** uses the [NICE DSU TSD 2](https://www.ncbi.nlm.nih.gov/books/NBK310366/) arm model. Independent Gaussian priors default to SD 5 for study-interval baselines and 2.5 for coefficients. Noncentral study deviations have variance τ², shared-reference correlation ½ and a half-normal(1) prior on τ. Fractional polynomials use log(t) for power zero and successive log factors for repeated powers. Exponentiate differences of fitted log hazards for HR(t). Native scalar autodiff and sparse derivative accumulation feed slice NUTS or fixed-step-count HMC with dual averaging. SUCRA equals `(K−E[rank])/(K−1)`, sharing ties uniformly.
- **[TSD 18](https://sheffield.ac.uk/media/34216/download)** MAIC solves `Σwᵢ(xᵢ−target)=0` with normalized exponential weights. The sandwich includes estimation of the tilt. The stratified bootstrap refits it. ESS equals `1/Σwᵢ²`. STC fits a canonical GLM with selected interactions and averages predictions before applying the link.
- **[ML-NMR](https://doi.org/10.1111/rssa.12579)** integrates conditional means over each aggregate population inside the likelihood. Binary aggregates use a binomial approximation. Individual and aggregate rows share regression parameters.

Draw columns follow baseline order of first appearance, prognostic coefficients, then treatment blocks in increasing ID (intercept, powers, modifiers). Random models append log τ and independent standard-normal coordinates in study and treatment order, omitting each study’s lowest treatment.

## Local verification and performance

Run `scripts/verify.sh` with Rust, rustfmt, Clippy, Clang, Python 3, NumPy and SciPy. It checks repository hygiene, runs release tests and reference comparisons, and refreshes this table from [benchmarks/results.json](benchmarks/results.json). No hosted CI is configured.

<!-- timing -->
| Kernel | Rust ms | Clang ms | SciPy ms | vs Clang | vs SciPy |
|---|---:|---:|---:|---:|---:|
| logit | 3.4247 | 3.6960 | 6.6447 | 1.08× | 1.94× |
| sensitivity | 0.1615 | 0.1710 | 0.8705 | 1.06× | 5.39× |
<!-- end timing -->

Each cell is a same-host median over nine timed passes following three warmups. Speedup is reference time divided by Rust time. Each pass evaluates 16,384 grid points across 26 trials. **logit** calculates treated-arm log likelihood and score at offsets from observed control logits. **sensitivity** calculates pooled log odds ratios and conditional SEs over τ² in [0,1). Parsing, startup and checksum reductions are outside the timers. Exact integer checksums sum each output rounded to a millionth. Raw floating-point sums are also compared at relative tolerance 2×10⁻¹². These measurements cover individual kernels only.

## Scope and limitations

This is a research implementation. Independent dossier-level validation remains necessary. Graph inputs assume independent arm summaries, known sampling variances and a common heterogeneity variance. Normal approximations can fail for sparse events. REML uses a one-dimensional bracketed search. The dense solver targets moderate networks. Survival models require grouped risk sets or person-time and a constant hazard within each interval. Study random deviations are constant over time.

The sampler uses an identity mass matrix. Run multiple independent chains, inspect divergences, effective sample sizes and convergence, and assess priors and QMC resolution before interpreting estimates. The CLI runs one chain. Population adjustment depends on overlap, covariate selection, distributional assumptions and comparable outcomes. Failed bootstrap fits return an error. No automated clinical or regulatory decisions are provided.

MIT licensed. Trial counts in [smoking.csv](benchmarks/smoking.csv) come from HSAUR via [Rdatasets](https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/HSAUR/smoking.csv), attributed to Silagy (2003).
