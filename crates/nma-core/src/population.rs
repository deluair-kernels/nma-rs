//! Transport an index treatment (arm 1) to a target population.
use super::*;
use nalgebra::{DMatrix, DVector};
// Orthogonal coordinates for the observed row space. A target outside that
// space would make the prediction depend on arbitrary aliased coefficients.
struct Basis {
    scale: Vec<f64>,
    axes: Vec<Vec<f64>>,
    factors: Vec<f64>,
}
impl Basis {
    fn new(rows: &[Vec<f64>]) -> Result<Self> {
        let n = rows.len();
        let p = rows[0].len();
        let mut scale = vec![0_f64; p];
        for row in rows {
            for (s, x) in scale.iter_mut().zip(row) {
                *s = s.max(x.abs());
            }
        }
        for s in &mut scale {
            if *s == 0. {
                *s = 1.;
            }
        }
        if rows.iter().flatten().all(|&x| x == 0.) {
            return Ok(Self {
                scale,
                axes: vec![],
                factors: vec![],
            });
        }
        let matrix = DMatrix::from_fn(n, p, |i, j| rows[i][j] / scale[j]);
        let svd = matrix
            .try_svd(false, true, f64::EPSILON, 1000)
            .ok_or("SVD failed to converge")?;
        let vt = svd.v_t.unwrap();
        let tol = f64::EPSILON * n.max(p) as f64 * svd.singular_values[0];
        let rank = svd.singular_values.iter().take_while(|&&s| s > tol).count();
        let axes = (0..rank)
            .map(|i| vt.row(i).iter().copied().collect())
            .collect();
        let factors = (0..rank)
            .map(|i| (n as f64).sqrt() / svd.singular_values[i])
            .collect();
        Ok(Self {
            scale,
            axes,
            factors,
        })
    }
    fn project(&self, mut row: Vec<f64>, check: bool) -> Result<Vec<f64>> {
        for (x, s) in row.iter_mut().zip(&self.scale) {
            *x /= s;
        }
        let mut out: Vec<_> = self.axes.iter().map(|v| dot(v, &row)).collect();
        if check && self.axes.len() < row.len() {
            let tol = 1e-10 * (1. + dot(&row, &row).sqrt());
            for (axis, &coef) in self.axes.iter().zip(&out) {
                for (x, z) in row.iter_mut().zip(axis) {
                    *x -= coef * z;
                }
            }
            if row.iter().any(|v| v.abs() > tol) {
                return Err("target prediction not estimable");
            }
        }
        for (x, f) in out.iter_mut().zip(&self.factors) {
            *x *= f;
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("projection overflow");
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Link {
    Identity,
    Logit,
    Log,
}
impl Link {
    fn response(self, x: f64) -> (f64, f64) {
        match self {
            Self::Identity => (x, 1.),
            Self::Log => (x.exp(), x.exp()),
            Self::Logit => {
                let z = (-x.abs()).exp();
                (
                    if x >= 0. { 1. } else { z } / (1. + z),
                    z / (1. + z).powi(2),
                )
            }
        }
    }
    fn transform(self, m: f64) -> Result<(f64, f64)> {
        let pair = match self {
            Self::Identity => (m, 1.),
            Self::Log if m > 0. => (m.ln(), 1. / m),
            Self::Logit if m > 0. && m < 1. => ((m / (1. - m)).ln(), 1. / (m * (1. - m))),
            _ => return Err("mean on link boundary"),
        };
        if !pair.0.is_finite() || !pair.1.is_finite() {
            return Err("nonfinite result");
        }
        Ok(pair)
    }
}
#[derive(Clone, Debug)]
pub struct Patient {
    pub active: bool,
    pub x: Vec<f64>,
    pub y: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Comparison {
    pub anchored: bool,
    pub link: Link,
    /// Independent comparator vs anchor, or absolute comparator, on link scale.
    pub external: Estimate,
}
fn validate(ipd: &[Patient], p: usize, c: Comparison) -> Result<()> {
    if !c.external.value.is_finite()
        || !c.external.se.is_finite()
        || c.external.se < 0.
        || ipd.is_empty()
        || !ipd.iter().any(|r| r.active)
        || (c.anchored && ipd.iter().all(|r| r.active))
        || ipd.iter().any(|r| {
            r.x.len() != p
                || r.x.iter().any(|x| !x.is_finite())
                || !r.y.is_finite()
                || (!c.anchored && !r.active)
                || match c.link {
                    Link::Identity => false,
                    Link::Log => r.y < 0.,
                    Link::Logit => !(0. ..=1.).contains(&r.y),
                }
        })
    {
        return Err("invalid patients or comparator");
    }
    Ok(())
}
fn outer(h: &mut [f64], x: &[f64], w: f64) {
    for (row, &a) in h.chunks_exact_mut(x.len()).zip(x) {
        for (v, b) in row.iter_mut().zip(x) {
            *v += w * a * b
        }
    }
}
fn multiply(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.chunks_exact(b.len()).map(|r| dot(r, b)).collect()
}
fn optimize(
    n: usize,
    mut evaluate: impl FnMut(&[f64], &mut [f64], &mut [f64]) -> f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut beta = vec![0.; n];
    let mut g = vec![0.; n];
    let mut h = vec![0.; n * n];
    let mut trial = vec![0.; n];
    for _ in 0..100 {
        g.fill(0.);
        h.fill(0.);
        let f = evaluate(&beta, &mut g, &mut h);
        let inv = inverse(h.clone(), n)?.0;
        let d = multiply(&inv, &g);
        let slope = dot(&d, &g);
        if !f.is_finite() || !slope.is_finite() {
            return Err("nonfinite objective");
        }
        if slope < 1e-20 && d.iter().all(|z| z.abs() < 1e-8) {
            return Ok((beta, inv));
        }
        let mut rate = 1.;
        loop {
            for i in 0..n {
                trial[i] = beta[i] - rate * d[i];
            }
            g.fill(0.);
            h.fill(0.);
            if evaluate(&trial, &mut g, &mut h) <= f - 1e-4 * rate * slope + 1e-14 * (1. + f.abs())
            {
                std::mem::swap(&mut beta, &mut trial);
                break;
            }
            rate *= 0.5;
            if rate < 1e-12 {
                return Err("line search failed");
            }
        }
    }
    Err("Newton iteration limit")
}
#[derive(Debug)]
pub struct Maic {
    pub effect: Estimate,
    pub weights: Vec<f64>,
    pub ess: f64,
    pub imbalance: Vec<f64>,
}
pub fn maic(ipd: &[Patient], target: &[f64], c: Comparison) -> Result<Maic> {
    let p = target.len();
    validate(ipd, p, c)?;
    if p == 0 || target.iter().any(|v| !v.is_finite()) {
        return Err("invalid target moments");
    }
    let centered: Vec<Vec<_>> = ipd
        .iter()
        .map(|r| r.x.iter().zip(target).map(|(a, b)| a - b).collect())
        .collect();
    if centered.iter().flatten().any(|v| !v.is_finite()) {
        return Err("centering overflow");
    }
    for j in 0..p {
        if centered.iter().any(|v| v[j] != 0.)
            && (!centered.iter().any(|v| v[j] < 0.) || !centered.iter().any(|v| v[j] > 0.))
        {
            return Err("target outside interior of observed support");
        }
    }
    let basis = Basis::new(&centered)?;
    let rank = basis.axes.len();
    let x = centered
        .iter()
        .map(|v| basis.project(v.clone(), false))
        .collect::<Result<Vec<_>>>()?;
    let mut w = vec![1. / ipd.len() as f64; ipd.len()];
    let inv = if rank == 0 {
        vec![]
    } else {
        optimize(rank, |beta, g, h| {
            for (v, z) in x.iter().zip(&mut w) {
                *z = dot(v, beta)
            }
            let max = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.;
            for z in &mut w {
                *z = (*z - max).exp();
                sum += *z
            }
            for (v, z) in x.iter().zip(&mut w) {
                *z /= sum;
                for (j, a) in v.iter().enumerate() {
                    g[j] += a * *z
                }
                outer(h, v, *z)
            }
            outer(h, g, -1.);
            max + sum.ln()
        })?
        .1
    };
    let mut imbalance = vec![0.; p];
    for (v, z) in centered.iter().zip(&w) {
        for (j, a) in v.iter().enumerate() {
            imbalance[j] += a * z
        }
    }
    if imbalance.iter().any(|z| !z.is_finite() || z.abs() > 1e-7) {
        return Err("target not balanced");
    }
    let mut value = -c.external.value;
    let mut influence = vec![0.; x.len()];
    for active in [true, false]
        .into_iter()
        .take(if c.anchored { 2 } else { 1 })
    {
        let mut s = 0.;
        let mut m = 0.;
        for (r, z) in ipd.iter().zip(&w) {
            if r.active == active {
                s += z;
                m += r.y * z
            }
        }
        if s <= 0. {
            return Err("empty arm");
        }
        m /= s;
        let (v, grad) = c.link.transform(m)?;
        let sign = if active { 1. } else { -1. };
        value += sign * v;
        for (i, r) in ipd.iter().enumerate() {
            if r.active == active {
                influence[i] = sign * grad * (r.y - m) / s
            }
        }
    }
    let mut cross = vec![0.; rank];
    for (i, v) in x.iter().enumerate() {
        for (j, a) in v.iter().enumerate() {
            cross[j] += a * w[i] * influence[i]
        }
    }
    let correction = if rank == 0 {
        vec![]
    } else {
        multiply(&inv, &cross)
    };
    let var = x
        .iter()
        .enumerate()
        .map(|(i, v)| (w[i] * (influence[i] - dot(v, &correction))).powi(2))
        .sum::<f64>();
    if !var.is_finite() || !value.is_finite() {
        return Err("MAIC overflow");
    }
    Ok(Maic {
        effect: Estimate {
            value,
            se: var.sqrt().hypot(c.external.se),
        },
        ess: 1. / dot(&w, &w),
        weights: w,
        imbalance,
    })
}
/// Stratified nonparametric bootstrap. Failed fits are returned as errors.
pub fn bootstrap(
    ipd: &[Patient],
    target: &[f64],
    c: Comparison,
    reps: usize,
    seed: u64,
) -> Result<f64> {
    maic(ipd, target, c)?;
    resample(ipd, c, reps, seed, |rows| {
        Ok(maic(rows, target, c)?.effect.value)
    })
}

pub fn stc_bootstrap(
    ipd: &[Patient],
    population: &[Vec<f64>],
    modifiers: &[usize],
    c: Comparison,
    reps: usize,
    seed: u64,
) -> Result<f64> {
    stc(ipd, population, modifiers, c)?;
    resample(ipd, c, reps, seed, |rows| {
        Ok(stc(rows, population, modifiers, c)?.value)
    })
}
fn resample(
    ipd: &[Patient],
    c: Comparison,
    reps: usize,
    seed: u64,
    fit: impl Fn(&[Patient]) -> Result<f64>,
) -> Result<f64> {
    if reps < 2 {
        return Err("need two replicates");
    }
    let mut rng = Rng(seed);
    let mut mean = 0.;
    let mut ss = 0.;
    let groups = [true, false].map(|a| ipd.iter().filter(|r| r.active == a).collect::<Vec<_>>());
    let mut data = ipd.to_vec();
    for k in 1..=reps {
        let mut dest = data.iter_mut();
        for group in &groups {
            for _ in group {
                let sample = group[(rng.uniform() * group.len() as f64) as usize];
                let row = dest.next().unwrap();
                row.active = sample.active;
                row.y = sample.y;
                row.x.copy_from_slice(&sample.x);
            }
        }
        let y = fit(&data)?;
        let d = y - mean;
        mean += d / k as f64;
        ss += d * (y - mean)
    }
    Ok((ss / (reps - 1) as f64).sqrt().hypot(c.external.se))
}
#[derive(Clone, Copy, Debug)]
pub enum Variance<'a> {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Hac(usize),
    Crv1(&'a [usize]),
    Crv2(&'a [usize]),
    Crv3(&'a [usize]),
}

fn sandwich(
    rows: &[Vec<f64>],
    ipd: &[Patient],
    link: Link,
    beta: &[f64],
    inv: &[f64],
    grad: &[f64],
    kind: Variance<'_>,
) -> Result<f64> {
    let n = rows.len();
    let k = beta.len();
    if n <= k {
        return Err("no residual degrees of freedom");
    }
    let a = multiply(inv, grad);
    let mut scores = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for (v, r) in rows.iter().zip(ipd) {
        let (m, d) = link.response(dot(v, beta));
        let mut score = (r.y - m) * dot(v, &a);
        if matches!(kind, Variance::Hc2 | Variance::Hc3) {
            let denom = 1. - d * dot(v, &multiply(inv, v));
            if denom <= 1e-12 {
                return Err("unit leverage");
            }
            score /= if matches!(kind, Variance::Hc2) {
                denom.sqrt()
            } else {
                denom
            };
        }
        scores.push(score);
        weights.push(d.sqrt());
    }
    let ss = dot(&scores, &scores);
    let var = match kind {
        Variance::Hc0 | Variance::Hc2 | Variance::Hc3 => ss,
        Variance::Hc1 => ss * n as f64 / (n - k) as f64,
        Variance::Hac(lag) => {
            if lag >= n {
                return Err("HAC lag exceeds series");
            }
            let mut v = ss;
            for j in 1..=lag {
                v += 2. * (1. - j as f64 / (lag + 1) as f64) * dot(&scores[j..], &scores[..n - j]);
            }
            v
        }
        Variance::Crv1(ids) | Variance::Crv2(ids) | Variance::Crv3(ids) => {
            if ids.len() != n {
                return Err("need one cluster per observation");
            }
            let mut groups = std::collections::BTreeMap::new();
            for (i, &id) in ids.iter().enumerate() {
                groups.entry(id).or_insert_with(Vec::new).push(i);
            }
            let g = groups.len();
            if g < 2 {
                return Err("need at least two clusters");
            }
            if matches!(kind, Variance::Crv1(_)) {
                let meat: f64 = groups
                    .values()
                    .map(|idx| idx.iter().map(|&i| scores[i]).sum::<f64>().powi(2))
                    .sum();
                meat * (g as f64 / (g - 1) as f64) * ((n - 1) as f64 / (n - k) as f64)
            } else {
                // Apply (I-H_gg)^(-p) in coefficient space, never form an n_g x n_g hat matrix.
                let l = DMatrix::from_row_slice(k, k, inv)
                    .cholesky()
                    .ok_or("invalid bread")?
                    .l();
                let direction = l.transpose() * DVector::from_column_slice(grad);
                let mut meat = 0.;
                for idx in groups.values() {
                    let mut info = vec![0.; k * k];
                    let mut score = DVector::zeros(k);
                    for &i in idx {
                        let v = &rows[i];
                        outer(&mut info, v, weights[i].powi(2));
                        let residual = ipd[i].y - link.response(dot(v, beta)).0;
                        for j in 0..k {
                            score[j] += residual * v[j];
                        }
                    }
                    let h = l.transpose() * DMatrix::from_row_slice(k, k, &info) * &l;
                    let eig = h.symmetric_eigen();
                    let u = eig.eigenvectors.transpose() * &direction;
                    let mut z = eig.eigenvectors.transpose() * (l.transpose() * score);
                    for (v, &lambda) in z.iter_mut().zip(eig.eigenvalues.iter()) {
                        let r = 1. - lambda;
                        if r <= 1e-12 {
                            return Err("unit cluster leverage");
                        }
                        *v /= if matches!(kind, Variance::Crv2(_)) {
                            r.sqrt()
                        } else {
                            r
                        };
                    }
                    meat += u.dot(&z).powi(2);
                }
                if matches!(kind, Variance::Crv3(_)) {
                    meat * (g - 1) as f64 / g as f64
                } else {
                    meat
                }
            }
        }
    };
    if !var.is_finite() || var < 0. {
        return Err("invalid sandwich variance");
    }
    Ok(var)
}
/// Marginal standardization with canonical GLM and HC0 delta-method uncertainty.
pub fn stc(
    ipd: &[Patient],
    population: &[Vec<f64>],
    modifiers: &[usize],
    c: Comparison,
) -> Result<Estimate> {
    stc_with_variance(ipd, population, modifiers, c, Variance::Hc0)
}

pub fn stc_with_variance(
    ipd: &[Patient],
    population: &[Vec<f64>],
    modifiers: &[usize],
    c: Comparison,
    variance: Variance<'_>,
) -> Result<Estimate> {
    let p = population.first().ok_or("empty target population")?.len();
    validate(ipd, p, c)?;
    if population
        .iter()
        .any(|r| r.len() != p || r.iter().any(|x| !x.is_finite()))
        || modifiers.iter().any(|&i| i >= p)
        || (!c.anchored && !modifiers.is_empty())
    {
        return Err("invalid target or interaction");
    }
    let design = |x: &[f64], active: bool| {
        let mut v = vec![1.];
        v.extend_from_slice(x);
        if c.anchored {
            let a = active as u8 as f64;
            v.push(a);
            v.extend(modifiers.iter().map(|&i| a * x[i]))
        }
        v
    };
    let rows: Vec<_> = ipd.iter().map(|r| design(&r.x, r.active)).collect();
    let basis = Basis::new(&rows)?;
    let rows = rows
        .into_iter()
        .map(|v| basis.project(v, false))
        .collect::<Result<Vec<_>>>()?;
    let n = basis.axes.len();
    if n >= ipd.len() {
        return Err("no residual degrees of freedom");
    }
    let (beta, inv) = optimize(n, |beta, g, h| {
        let mut obj = 0.;
        for (v, r) in rows.iter().zip(ipd) {
            let eta = dot(v, beta);
            let (m, d) = c.link.response(eta);
            obj += match c.link {
                Link::Identity => 0.5 * (eta - r.y).powi(2),
                Link::Log => m - r.y * eta,
                Link::Logit => eta.max(0.) + (-eta.abs()).exp().ln_1p() - r.y * eta,
            };
            for (j, x) in v.iter().enumerate() {
                g[j] += x * (m - r.y)
            }
            outer(h, v, d)
        }
        obj
    })?;
    let mut value = -c.external.value;
    let mut grad = vec![0.; n];
    for active in [true, false]
        .into_iter()
        .take(if c.anchored { 2 } else { 1 })
    {
        let mut s = 0.;
        let mut g = vec![0.; n];
        for x in population {
            let v = basis.project(design(x, active), true)?;
            let (m, d) = c.link.response(dot(&v, &beta));
            s += m;
            for (j, z) in v.iter().enumerate() {
                g[j] += d * z
            }
        }
        let size = population.len() as f64;
        let (m, d) = c.link.transform(s / size)?;
        let sign = if active { 1. } else { -1. };
        value += sign * m;
        for j in 0..n {
            grad[j] += sign * d * g[j] / size
        }
    }
    let var = sandwich(&rows, ipd, c.link, &beta, &inv, &grad, variance)?;
    if !value.is_finite() {
        return Err("nonfinite STC contrast");
    }
    Ok(Estimate {
        value,
        se: var.sqrt().hypot(c.external.se),
    })
}
/// Halton points transformed by a user-supplied joint distribution map.
pub fn qmc(
    dim: usize,
    count: usize,
    transform: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<Vec<f64>>> {
    if dim == 0 || dim > 128 || count == 0 {
        return Err("invalid QMC dimensions");
    }
    let mut primes = vec![];
    let mut base = 2usize;
    while primes.len() < dim {
        if primes.iter().all(|p| !base.is_multiple_of(*p)) {
            primes.push(base)
        }
        base += 1
    }
    let mut out = Vec::new();
    let mut u = vec![0.; dim];
    for i in 1..=count {
        for (z, &b) in u.iter_mut().zip(&primes) {
            let mut k = i;
            let mut factor = 1.;
            *z = 0.;
            while k > 0 {
                factor /= b as f64;
                *z += factor * (k % b) as f64;
                k /= b
            }
        }
        let v = transform(&u);
        if v.is_empty()
            || v.iter().any(|x| !x.is_finite())
            || out.first().is_some_and(|r: &Vec<f64>| r.len() != v.len())
        {
            return Err("invalid distribution transform");
        }
        out.push(v)
    }
    Ok(out)
}

/// Fixed target population for repeated marginal logistic standardization.
pub struct LogisticPopulation {
    offsets: Vec<f64>,
    sums: Vec<f64>,
    products: Vec<f64>,
    safe: bool,
}
impl LogisticPopulation {
    pub fn new(offsets: Vec<f64>) -> Result<Self> {
        if offsets.is_empty() || offsets.iter().any(|v| !v.is_finite()) {
            return Err("invalid linear predictors");
        }
        let safe = offsets.iter().all(|v| v.abs() <= 100.);
        let (sums, products) = offsets
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let a = (-pair[0]).exp();
                let b = (-pair[1]).exp();
                (a + b, a * b)
            })
            .unzip();
        Ok(Self {
            offsets,
            sums,
            products,
            safe,
        })
    }

    /// Fill (mean response, derivative with respect to the common logit shift).
    pub fn sweep(&self, shifts: &[f64], out: &mut [(f64, f64)]) -> Result<()> {
        if shifts.len() != out.len() || shifts.iter().any(|x| !x.is_finite()) {
            return Err("invalid shifts");
        }
        let n = self.offsets.len() as f64;
        for (grid, output) in shifts.chunks(8).zip(out.chunks_mut(8)) {
            if !self.safe || grid.len() < 8 || grid.iter().any(|t| t.abs() > 100.) {
                for (&shift, z) in grid.iter().zip(output) {
                    let mut sum = (0., 0.);
                    for x in &self.offsets {
                        let (m, d) = Link::Logit.response(x + shift);
                        sum.0 += m;
                        sum.1 += d;
                    }
                    *z = (sum.0 / n, sum.1 / n);
                }
                continue;
            }
            let factor: [f64; 8] = std::array::from_fn(|j| (-grid[j]).exp());
            let mut means = [0.; 8];
            let mut slopes = [0.; 8];
            // For two shifted inverse odds x,y, let S=x+y, D=xy and r=1/(1+S+D).
            // The pair contributes (2+S)r and [S(1+D)+4D]r².
            for (&s, &d) in self.sums.iter().zip(&self.products) {
                for j in 0..8 {
                    let u = s * factor[j];
                    let v = d * (factor[j] * factor[j]);
                    let inv = (1. + u + v).recip();
                    means[j] = (2. + u).mul_add(inv, means[j]);
                    slopes[j] = u.mul_add(1. + v, 4. * v).mul_add(inv * inv, slopes[j]);
                }
            }
            for j in 0..8 {
                if !self.offsets.len().is_multiple_of(2) {
                    let (m, d) =
                        Link::Logit.response(self.offsets[self.offsets.len() - 1] + grid[j]);
                    means[j] += m;
                    slopes[j] += d;
                }
                output[j] = (means[j] / n, slopes[j] / n);
            }
        }
        Ok(())
    }
}
