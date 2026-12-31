//! Arm likelihoods, fractional polynomial hazards and integrated network regression.
use super::{sampler::Density, *};
use std::ops::{Add, Mul, Neg, Sub};
#[derive(Clone, Copy, Debug)]
pub enum Outcome {
    Binomial { events: u32, n: u32 },
    Normal { mean: f64, se: f64 },
    Poisson { events: u32, exposure: f64 },
    Cloglog { events: u32, n: u32, duration: f64 },
}
#[derive(Clone, Debug)]
pub struct Row {
    pub study: usize,
    pub treatment: usize,
    /// Index of the baseline hazard interval within study.
    pub interval: usize,
    pub time: f64,
    pub outcome: Outcome,
    /// Empty for no covariates, one row for IPD, multiple equal-weight points for AgD.
    pub points: Vec<Vec<f64>>,
}
#[derive(Clone, Debug)]
pub struct Spec {
    pub powers: Vec<f64>,
    pub modifiers: Vec<usize>,
    pub random: bool,
    pub baseline_sd: f64,
    pub coefficient_sd: f64,
    pub tau_sd: f64,
}
impl Default for Spec {
    fn default() -> Self {
        Self {
            powers: vec![],
            modifiers: vec![],
            random: false,
            baseline_sd: 5.,
            coefficient_sd: 2.5,
            tau_sd: 1.,
        }
    }
}
/// Forward-mode scalar AD for nonlinear predictors, composed with sparse linear pullbacks.
#[derive(Clone, Copy)]
struct Dual(f64, f64);
impl Add for Dual {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1)
    }
}
impl Sub for Dual {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + (-b)
    }
}
impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}
impl Mul for Dual {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0, self.0 * b.1 + self.1 * b.0)
    }
}
impl Dual {
    fn exp(self) -> Self {
        let y = self.0.exp();
        Self(y, y * self.1)
    }
    fn ln(self) -> Self {
        Self(self.0.ln(), self.1 / self.0)
    }
    fn scale(self, k: f64) -> Self {
        Self(self.0 * k, self.1 * k)
    }
    fn softplus(self) -> Self {
        let z = (-self.0.abs()).exp();
        Self(
            self.0.max(0.) + z.ln_1p(),
            self.1 * (if self.0 >= 0. { 1. } else { z }) / (1. + z),
        )
    }
    fn log_event(self) -> Self {
        if self.0 < -36. {
            return self;
        }
        let rate = self.exp();
        if rate.0 > 40. {
            return Self(0., 0.);
        }
        Self(-(-rate.0).exp_m1(), (-rate.0).exp() * rate.1).ln()
    }
}
fn binomial(y: f64, n: f64, x: Dual) -> Dual {
    let z = (-x.0.abs()).exp();
    let a = if x.0 > 0. { y - n } else { y };
    let signed_n = if x.0 > 0. { n } else { -n };
    Dual(
        a.mul_add(x.0, -n * z.ln_1p()),
        signed_n.mul_add(z / (1. + z), a) * x.1,
    )
}
/// Log likelihood (without combinatorial constant) and derivative in the logit.
#[inline]
pub fn logit_kernel(y: u32, n: u32, eta: f64) -> (f64, f64) {
    let z = binomial(y as f64, n as f64, Dual(eta, 1.));
    (z.0, z.1)
}
/// Binomial arms with fixed baseline logits and a common varying log odds ratio.
pub struct LogitProfile(Vec<(f64, f64, f64, f64, f64)>);
impl LogitProfile {
    pub fn new(arms: &[(u32, u32, f64)]) -> Result<Self> {
        if arms.is_empty()
            || arms
                .iter()
                .any(|&(y, n, x)| y > n || n == 0 || !x.is_finite())
        {
            return Err("invalid logit profile");
        }
        Ok(Self(
            arms.iter()
                .map(|&(y, n, x)| (y as f64, n as f64, x, x.exp(), (-x).exp()))
                .collect(),
        ))
    }
    pub fn sweep(&self, shifts: &[f64], output: &mut [(f64, f64)]) -> Result<()> {
        if shifts.len() != output.len() || shifts.iter().any(|v| !v.is_finite()) {
            return Err("invalid logit grid");
        }
        for (&shift, out) in shifts.iter().zip(output) {
            let (pos, neg) = (shift.exp(), (-shift).exp());
            let (mut ll, mut grad) = (0., 0.);
            for &(y, n, x, up, down) in &self.0 {
                let eta = x + shift;
                let (mut z, a, b) = if eta > 0. {
                    (down * neg, y - n, n)
                } else {
                    (up * pos, y, -n)
                };
                if !z.is_finite() || x.abs() > 700. || shift.abs() > 700. {
                    z = (-eta.abs()).exp();
                }
                ll += a.mul_add(eta, -n * z.ln_1p());
                grad += b.mul_add(z / (1. + z), a);
            }
            if !ll.is_finite() || !grad.is_finite() {
                return Err("logit profile overflow");
            }
            *out = (ll, grad);
        }
        Ok(())
    }
}
impl Outcome {
    fn valid(self) -> bool {
        match self {
            Self::Binomial { events, n } => n > 0 && events <= n,
            Self::Normal { mean, se } => mean.is_finite() && se > 0. && se.is_finite(),
            Self::Poisson { exposure, .. } => exposure > 0. && exposure.is_finite(),
            Self::Cloglog {
                events,
                n,
                duration,
            } => n > 0 && events <= n && duration > 0. && duration.is_finite(),
        }
    }
    fn ll(self, x: Dual) -> Dual {
        match self {
            Self::Binomial { events, n } => binomial(events as f64, n as f64, x),
            Self::Normal { mean, se } => {
                let r = (x - Dual(mean, 0.)).scale(1. / se);
                (r * r).scale(-0.5)
            }
            Self::Poisson { events, exposure } => x.scale(events as f64) - x.exp().scale(exposure),
            Self::Cloglog {
                events,
                n,
                duration,
            } => {
                let z = x + Dual(duration.ln(), 0.);
                let successes = z.log_event().scale(events as f64);
                if n == events {
                    successes
                } else {
                    successes - z.exp().scale((n - events) as f64)
                }
            }
        }
    }
    // Log probabilities (both tails) or log rate for aggregate observations.
    fn log_means(self, x: Dual) -> (Dual, Dual) {
        match self {
            Self::Binomial { .. } => (-(-x).softplus(), -x.softplus()),
            Self::Cloglog { duration, .. } => {
                let z = x + Dual(duration.ln(), 0.);
                (z.log_event(), -z.exp())
            }
            Self::Poisson { .. } => (x, Dual(0., 0.)),
            Self::Normal { .. } => unreachable!(),
        }
    }
}
fn log_add(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if m.is_infinite() {
        m
    } else {
        m + (-(a - b).abs()).exp().ln_1p()
    }
}
pub fn basis(t: f64, powers: &[f64]) -> Result<Vec<f64>> {
    if !t.is_finite() || t <= 0. {
        return Err("positive finite time required");
    }
    let mut v = vec![1.];
    for (i, &p) in powers.iter().enumerate() {
        let repeats = powers[..i].iter().filter(|&&a| a == p).count();
        let z = if p == 0. { t.ln() } else { t.powf(p) } * t.ln().powi(repeats as i32);
        if !p.is_finite() || !z.is_finite() {
            return Err("invalid fractional polynomial");
        }
        v.push(z)
    }
    Ok(v)
}
type Terms = Vec<(usize, f64)>;
struct ArmModel {
    out: Outcome,
    base: Terms,
    random: Terms,
    points: Vec<Terms>,
}
pub struct Model {
    arms: Vec<ArmModel>,
    sd: Vec<f64>,
    tau: Option<usize>,
    spec: Spec,
    k: usize,
    p: usize,
    offset: usize,
}
fn linear(t: &Terms, x: &[f64]) -> f64 {
    t.iter().map(|&(i, w)| w * x[i]).sum()
}
fn pull(t: &Terms, g: &mut [f64], a: f64) {
    for &(i, w) in t {
        g[i] += w * a
    }
}
impl Model {
    pub fn new(rows: &[Row], spec: Spec) -> Result<Self> {
        use std::collections::{BTreeMap, BTreeSet};
        if rows.is_empty()
            || [spec.baseline_sd, spec.coefficient_sd, spec.tau_sd]
                .iter()
                .any(|&s| s <= 0. || !s.is_finite())
        {
            return Err("invalid data or prior");
        }
        let mut groups = BTreeMap::<usize, BTreeSet<usize>>::new();
        let mut baselines = BTreeMap::new();
        let mut intervals = BTreeMap::<_, BTreeSet<_>>::new();
        let mut ids = BTreeSet::new();
        let p = rows[0].points.first().map_or(0, Vec::len);
        if spec.modifiers.iter().any(|&i| i >= p)
            || spec.modifiers.iter().collect::<BTreeSet<_>>().len() != spec.modifiers.len()
        {
            return Err("invalid modifier");
        }
        for r in rows {
            if std::mem::discriminant(&r.outcome) != std::mem::discriminant(&rows[0].outcome)
                || !r.outcome.valid()
                || (p > 0 && r.points.is_empty())
                || r.points
                    .iter()
                    .any(|v| v.len() != p || v.iter().any(|z| !z.is_finite()))
            {
                return Err("invalid likelihood row");
            }
            groups.entry(r.study).or_default().insert(r.treatment);
            intervals
                .entry((r.study, r.interval))
                .or_default()
                .insert(r.treatment);
            ids.insert(r.treatment);
            let idx = baselines.len();
            baselines.entry((r.study, r.interval)).or_insert(idx);
        }
        let k = ids.len();
        if k < 2 || !ids.into_iter().eq(0..k) {
            return Err("expected treatments 0..K");
        }
        let mut reachable = BTreeSet::from([0]);
        loop {
            let before = reachable.len();
            for group in intervals.values() {
                if !group.is_disjoint(&reachable) {
                    reachable.extend(group);
                }
            }
            if before == reachable.len() {
                break;
            }
        }
        if reachable.len() != k {
            return Err("disconnected treatment network");
        }
        let width = 1 + spec.powers.len() + spec.modifiers.len();
        let offset = baselines.len() + p;
        let mut sd = vec![spec.baseline_sd; baselines.len()];
        sd.resize(offset + (k - 1) * width, spec.coefficient_sd);
        let tau = spec.random.then_some(sd.len());
        let mut random = BTreeMap::new();
        if spec.random {
            sd.push(spec.tau_sd);
            for (&study, ts) in &groups {
                let start = sd.len();
                for (i, &t) in ts.iter().skip(1).enumerate() {
                    sd.push(1.);
                    let mut terms = vec![];
                    for j in 0..=i {
                        let a = j as f64 + 1.;
                        terms.push((
                            start + j,
                            if i == j {
                                ((a + 1.) / (2. * a)).sqrt()
                            } else {
                                (2. * a * (a + 1.)).sqrt().recip()
                            },
                        ))
                    }
                    random.insert((study, t), terms);
                }
            }
        }
        let mut arms = vec![];
        for r in rows {
            let mut base = vec![(baselines[&(r.study, r.interval)], 1.)];
            let b = basis(r.time, &spec.powers)?;
            let start = offset + r.treatment.saturating_sub(1) * width;
            if r.treatment > 0 {
                base.extend(b.iter().enumerate().map(|(j, &z)| (start + j, z)))
            }
            let reference = *groups[&r.study].first().unwrap();
            if reference > 0 {
                let ref_start = offset + (reference - 1) * width;
                base.extend(b.iter().enumerate().map(|(j, &z)| (ref_start + j, -z)));
            }
            let mut points = vec![];
            for v in &r.points {
                let mut terms: Terms = v
                    .iter()
                    .enumerate()
                    .map(|(j, &z)| (baselines.len() + j, z))
                    .collect();
                if r.treatment > 0 {
                    terms.extend(
                        spec.modifiers
                            .iter()
                            .enumerate()
                            .map(|(j, &l)| (start + b.len() + j, v[l])),
                    )
                }
                points.push(terms)
            }
            arms.push(ArmModel {
                base,
                random: random
                    .get(&(r.study, r.treatment))
                    .cloned()
                    .unwrap_or_default(),
                points,
                out: r.outcome,
            })
        }
        Ok(Self {
            arms,
            sd,
            tau,
            spec,
            k,
            p,
            offset,
        })
    }
    pub fn tau_index(&self) -> Option<usize> {
        self.tau
    }
    /// Population-level link effects vs treatment zero. Random study deviations excluded.
    pub fn effects(&self, x: &[f64], time: f64, covariates: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.dim() || covariates.len() != self.p {
            return Err("wrong prediction dimension");
        }
        if x.iter().chain(covariates).any(|v| !v.is_finite()) {
            return Err("nonfinite prediction input");
        }
        let mut b = basis(time, &self.spec.powers)?;
        b.extend(self.spec.modifiers.iter().map(|&i| covariates[i]));
        let mut d = vec![0.];
        d.extend(
            x[self.offset..]
                .chunks_exact(b.len())
                .take(self.k - 1)
                .map(|r| dot(r, &b)),
        );
        if d.iter().any(|z| !z.is_finite()) {
            return Err("prediction overflow");
        }
        Ok(d)
    }
}
impl Density for Model {
    fn dim(&self) -> usize {
        self.sd.len()
    }
    fn logp_grad(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let mut lp = 0.;
        let tau = self.tau.map_or(0., |i| x[i].exp());
        for (i, &sd) in self.sd.iter().enumerate() {
            if Some(i) == self.tau {
                lp += x[i] - 0.5 * (tau / sd).powi(2);
                g[i] = 1. - (tau / sd).powi(2)
            } else {
                g[i] = -x[i] / (sd * sd);
                lp += 0.5 * x[i] * g[i]
            }
        }
        for r in &self.arms {
            let re = tau * linear(&r.random, x);
            let eta = linear(&r.base, x) + re;
            let dl = if r.points.len() <= 1 {
                let z = r.out.ll(Dual(
                    eta + r.points.first().map_or(0., |v| linear(v, x)),
                    1.,
                ));
                if let Some(v) = r.points.first() {
                    pull(v, g, z.1)
                }
                z
            } else if matches!(r.out, Outcome::Normal { .. }) {
                let scale = 1. / r.points.len() as f64;
                let mean = eta + r.points.iter().map(|v| linear(v, x) * scale).sum::<f64>();
                let z = r.out.ll(Dual(mean, 1.));
                for v in &r.points {
                    pull(v, g, z.1 * scale);
                }
                z
            } else {
                let (mut a, mut b) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                let means = |v: &Terms| r.out.log_means(Dual(eta + linear(v, x), 1.));
                for v in &r.points {
                    let (u, w) = means(v);
                    a = log_add(a, u.0);
                    b = log_add(b, w.0);
                }
                let ln_n = (r.points.len() as f64).ln();
                let (value, da, db) = match r.out {
                    Outcome::Poisson { .. } => {
                        let z = r.out.ll(Dual(a - ln_n, 1.));
                        (z.0, z.1, 0.)
                    }
                    Outcome::Binomial { events, n } | Outcome::Cloglog { events, n, .. } => {
                        let term = |k: u32, z: f64| if k == 0 { 0. } else { k as f64 * (z - ln_n) };
                        (
                            term(events, a) + term(n - events, b),
                            events as f64,
                            (n - events) as f64,
                        )
                    }
                    Outcome::Normal { .. } => unreachable!(),
                };
                let contribution = |d: f64, z: Dual, sum: f64| {
                    if d == 0. || z.0 == f64::NEG_INFINITY {
                        0.
                    } else {
                        d * (z.0 - sum).exp() * z.1
                    }
                };
                let mut slope = 0.;
                for v in &r.points {
                    let (u, w) = means(v);
                    let h = contribution(da, u, a) + contribution(db, w, b);
                    pull(v, g, h);
                    slope += h
                }
                Dual(value, slope)
            };
            lp += dl.0;
            pull(&r.base, g, dl.1);
            pull(&r.random, g, dl.1 * tau);
            if let Some(i) = self.tau {
                g[i] += dl.1 * re
            }
        }
        lp
    }
}
#[derive(Debug)]
pub struct Ranking {
    pub probabilities: Vec<Vec<f64>>,
    pub sucra: Vec<f64>,
}
pub fn rank(draws: &[Vec<f64>], higher: bool) -> Result<Ranking> {
    let k = draws.first().map_or(0, Vec::len);
    if k < 2 {
        return Err("need multiple treatments");
    }
    let mut probabilities = vec![vec![0.; k]; k];
    for d in draws {
        if d.len() != k || d.iter().any(|x| !x.is_finite()) {
            return Err("invalid draw");
        }
        for (i, &v) in d.iter().enumerate() {
            let start = d
                .iter()
                .filter(|&&x| if higher { x > v } else { x < v })
                .count();
            let len = d.iter().filter(|&&x| x == v).count();
            for z in &mut probabilities[i][start..start + len] {
                *z += 1. / len as f64
            }
        }
    }
    for row in &mut probabilities {
        let total = row.iter().sum::<f64>();
        for p in row {
            *p /= total;
        }
    }
    let sucra = probabilities
        .iter()
        .map(|r| {
            r.iter()
                .enumerate()
                .map(|(i, z)| z * (k - 1 - i) as f64 / (k - 1) as f64)
                .sum()
        })
        .collect();
    Ok(Ranking {
        probabilities,
        sucra,
    })
}
