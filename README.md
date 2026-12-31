# nma-rs

Rust library and CLI for graph-based network meta-analysis, Bayesian arm models and population-adjusted comparisons. Inference runs locally. The CLI accepts headered CSV, JSON arrays of records and whitespace-delimited stdin.

## Empirical results

The [input manifest](data/MANIFEST.md) gives sources, transformations and SHA-256 hashes. Estimates below use the committed files. The [verification receipt](benchmarks/results.json) includes unrounded estimates and independent numerical comparisons.

### Nicotine gum and cessation

In the [26 HSAUR trials](benchmarks/smoking.csv), 880 of 3,140 treated participants and 514 of 2,706 controls quit for at least six months. The log odds ratio compares treated with control within each trial. Fixed-weight Q was 34.873957 on 25 df and I² was 28.31%.

| Model | Pooled log odds ratio | Conditional SE | τ² |
|---|---:|---:|---:|
| Fixed | 0.501705 | 0.066436 | 0 |
| DerSimonian–Laird | 0.560422 | 0.084842 | 0.047376 |
| REML | 0.564836 | 0.086984 | 0.054835 |

This two-treatment dataset cannot identify inconsistency. Multi-arm covariance and indirect paths are checked separately in the [inference suite](crates/nma-core/tests/inference.rs).

### Population adjustment on hospital records

These are descriptive associations. Each calculation sets the external estimate and its SE to zero. The group indicators are observational and the examples do not identify treatment effects.

| Input and contrast | Adjustment | Estimate | SE |
|---|---|---:|---:|
| FY2024 CMS extract, teaching code 1 minus 0, mean stay in days | STC on beds and rural code, HC3 | 0.330117 | 0.111123 |
| Same contrast and model | CRV1 by supplied cluster | 0.330117 | 0.093423 |
| Same contrast, different target | MAIC on beds, tilt-adjusted sandwich | 0.558464 | 0.149984 |
| UCI diabetes encounters, medication recorded versus none, log odds of readmission in under 30 days | Marginal logistic STC, CRV1 by patient | 0.157249 | 0.025276 |

The CMS example weights each of 2,977 reports equally before adjustment. Mean stay is inpatient days divided by discharges. MAIC balances the pooled sample to the mean bed count of reports coded 0 for teaching (108.487005 beds). Effective sample size is 2,310.96. The target is treated as fixed. The staged file does not establish the original selection rules or quarterly release.

The [UCI dataset](https://doi.org/10.24432/C5230J) includes 101,766 encounters for 71,518 patients during 1999–2008, with 11,357 early readmissions. STC averages predictions over all encounters under each medication indicator, adjusting for days in hospital, medication count and prior inpatient visits. Repeated encounters share a cluster.

## Run locally

```sh
cargo build --release --locked
target/release/nma network reml --counts --input benchmarks/smoking.csv \
  --columns rownames,qt,tt,qc,tc

target/release/nma bayes logit random 2000 42 - --chains 4 --counts \
  --input benchmarks/smoking.csv --columns rownames,qt,tt,qc,tc > target/draws.txt

target/release/nma stc anchored logit 0 0 - --target self --se crv1 \
  --input data/diabetes.csv \
  --columns diabetes_med,readmit_lt30,time_in_hospital,num_medications,number_inpatient,cluster

target/release/nma stc anchored identity 0 0 - --target self --se hc3 \
  --input data/cms_hcris_fy2024_sth.csv --columns teaching,alos,beds,rural

target/release/nma maic anchored identity 0 0 108.48700495049505 500 42 \
  --input data/cms_hcris_fy2024_sth.csv --columns teaching,alos,beds
```

### Input conventions

Use `--input FILE.csv` or `--input FILE.json` with `--columns` in model order. JSON expects an array of objects with scalar fields. CSV supports quoted values. Empty fields, nulls, NA, NaN, N/A, `?` and `.` fail by default. `--drop-missing` omits incomplete selected records and reports counts to stderr. Inspect study integrity after any exclusions. Without a file, pipe headerless whitespace rows. Treatment IDs are contiguous from zero. A contrast of B versus A means B minus A on the analysis scale.

| Command | Model fields in order |
|---|---|
| `network fixed\|dl\|reml [A B]` | study, treatment, mean, variance |
| `bayes family fixed\|random draws seed powers [modifiers]` | study, treatment, outcome, denominator, interval, time, optional integration points |
| `maic anchored\|unanchored link external se targets [reps seed]` | active, outcome, covariates |
| `stc anchored\|unanchored link external se modifiers [reps seed]` | active, outcome, covariates, optional final cluster ID |

- `--counts` accepts study, treated events, treated total, control events, control total for two-arm networks or Bayesian logit. Graph fits exclude double-zero and double-all-event trials and add 0.5 to all four cells for any remaining zero cell. Bayesian fits retain raw counts.
- For Bayes choose `logit` (events, total), `normal` (mean, SE), `poisson` (events, exposure) or `cloglog` (events, total/duration, default duration 1). Use positive evaluation times. Powers, targets and zero-based modifier indices are comma lists. Use `-` for an empty list. Each point is a comma-separated covariate vector. Use one per individual or multiple for an aggregate.
- NUTS is the default. `--hmc STEPS` selects HMC. `--chains N` uses consecutive seeds starting at the supplied seed. Draws are written in chain order, with the requested number of rows per chain. Diagnostics and ranks go to stderr. `--lower` reverses preference and `--time T` changes ranking time from 1. Ranking covariates are zero.
- For MAIC/STC choose `identity`, `logit` or `log`. Active is 1 for the index group and 0 for the shared anchor. Supply an independent comparator-minus-anchor estimate and SE on the same link scale. For unanchored comparisons supply only active patients, an absolute comparator estimate and all relevant prognostic factors. Both bootstraps resample rows within arms and refit the estimator. They assume independent rows.
- STC accepts `--target self`, a target CSV/JSON path with matching covariate names, or stdin rows beginning with `target` followed by covariates. Choose `--se hc0` (default), `hc1`, `hc2`, `hc3`, `crv1`, `crv2`, `crv3` or `hac:L`. Append a cluster field only for CRV. Bartlett HAC uses input order and lag L. SVD removes redundant directions and rejects non-estimable target predictions.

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
- **Bayesian NMA** uses the [NICE DSU TSD 2](https://sheffield.ac.uk/nice-dsu/tsds/evidence-synthesis) arm model. Independent Gaussian priors default to SD 5 for study-interval baselines and 2.5 for coefficients. Noncentral study deviations have variance τ², shared-reference correlation ½ and a half-normal(1) prior on τ. Fractional polynomials use log(t) for power zero and successive log factors for repeated powers. Exponentiate differences of fitted log hazards for HR(t). Native scalar autodiff and sparse derivative accumulation feed slice NUTS or fixed-step-count HMC with dual averaging. SUCRA equals `(K−E[rank])/(K−1)`, sharing ties uniformly.
- **[TSD 18](https://sheffield.ac.uk/media/34216/download)** MAIC solves `Σwᵢ(xᵢ−target)=0` with normalized exponential weights. The sandwich includes estimation of the tilt. The stratified bootstrap refits it. ESS equals `1/Σwᵢ²`. STC fits a canonical GLM with selected interactions and averages predictions before applying the link.
- **[ML-NMR](https://doi.org/10.1111/rssa.12579)** integrates conditional means over each aggregate population inside the likelihood. Binary aggregates use a binomial approximation. Individual and aggregate rows share regression parameters.

Draw columns follow baseline order of first appearance, prognostic coefficients, then treatment blocks in increasing ID (intercept, powers, modifiers). Random models append log τ and independent standard-normal coordinates in study and treatment order, omitting each study’s lowest treatment.

## Local verification and performance

Run `./scripts/verify.sh` with stable Rust, rustfmt, Clippy, Clang and Python 3.11+ with NumPy, SciPy, pandas and statsmodels. Set `PYTHON` to select an interpreter. The script checks repository hygiene, builds locally, runs release tests, verifies dataset hashes and numerical results, then refreshes the timing table and [JSON receipt](benchmarks/results.json). There are no hosted workflows.

<!-- timing -->
| Kernel | Rows | Grid | Rust ms | Clang ms | Python ms | vs Clang | vs Python | Max abs Δ vs Clang | Max abs Δ vs Python |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logit | 26 | 32,768 | 0.60275 | 0.94900 | 6.80342 | 1.57× | 11.29× | 9.095e-13 | 1.819e-12 |
| sensitivity | 26 | 131,072 | 0.17400 | 0.22200 | 3.56333 | 1.28× | 20.48× | 0.000e+00 | 5.551e-16 |
| standardize | 101,766 | 192 | 0.69179 | 0.73200 | 46.44062 | 1.06× | 67.13× | 7.716e-15 | 5.163e-15 |
<!-- end timing -->

The table gives in-process median milliseconds from nine measurements after three warmups on an Apple M5 Max. Rust and Clang used six workers each, including thread creation in each pass. Rust used native CPU code generation, optimization level 3, fat LTO and one codegen unit. Clang used `-O3 -mcpu=native -pthread`. Python used vectorized NumPy and SciPy with one BLAS thread. Rscript was absent on this host. The script includes base R when available.

- **logit** evaluates treated-arm binomial log likelihood and score at shifts in [−2, 2) from observed control logits. Rust caches exponentials of the fixed logits.
- **sensitivity** computes the pooled log odds ratio and conditional SE over τ² in [0, 1).
- **standardize** computes mean readmission probability and its derivative over 192 logit shifts in [−2, 2). Every shift uses all 101,766 observed covariate rows with the medication indicator set to zero. The shared offsets come from the statsmodels fit. Rust pairs inverse odds and evaluates eight shifts together. C caches individual inverse odds. SciPy uses `expit` in blocks of eight shifts.

Speedup is reference median divided by Rust median. Each comparison checks every element of both outputs on every pass against Rust with absolute tolerance 10⁻¹⁰. Integer checksums sum outputs rounded after multiplication by 100,000. Input preparation, model fitting, process startup, I/O and checksum reductions are outside the timers. These timings apply only to the specified kernels.

## Limitations

Graph GLS assumes independent arm summaries, known variances and common heterogeneity. Dense solves suit moderate treatment counts. Sparse trials can invalidate the normal approximation. REML brackets a score root and compares the fitted likelihood to the zero boundary. Multiple local optima are possible.

The Bayesian sampler uses an identity mass matrix. Multiple chains report classical split R-hat and a paired-autocorrelation ESS capped at the retained split draw count. Check convergence, divergences, prior sensitivity and QMC resolution before interpreting draws. Survival models assume a constant hazard within each interval and a time-invariant study deviation. Aggregate binary ML-NMR approximates the likelihood with a binomial.

Transport requires overlap, appropriate covariates and compatible outcomes. Target sampling uncertainty is excluded. Cluster leverage corrections for nonlinear links use a working linearization. Failed bootstrap fits stop the run. The checks do not establish equivalence with entire gemtc, multinma or netmeta workflows or suitability for clinical decisions.

Code is MIT licensed. Data attribution and licensing are in the [manifest](data/MANIFEST.md).
