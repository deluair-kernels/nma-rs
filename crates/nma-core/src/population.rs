//! Transport an index treatment (arm 1) to a target population.
use super::*;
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
        if slope < 1e-18 {
            return Ok((beta, inv));
        }
        let mut rate = 1.;
        loop {
            let trial: Vec<_> = beta.iter().zip(&d).map(|(a, b)| a - rate * b).collect();
            g.fill(0.);
            h.fill(0.);
            if evaluate(&trial, &mut g, &mut h) <= f - 1e-4 * rate * slope + 1e-14 * (1. + f.abs())
            {
                beta = trial;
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
    let x: Vec<Vec<_>> = ipd
        .iter()
        .map(|r| r.x.iter().zip(target).map(|(a, b)| a - b).collect())
        .collect();
    for j in 0..p {
        if !x.iter().any(|v| v[j] < 0.) || !x.iter().any(|v| v[j] > 0.) {
            return Err("target outside interior of observed support");
        }
    }
    let mut w = vec![0.; x.len()];
    let (_, inv) = optimize(p, |beta, g, h| {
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
    })?;
    let mut imbalance = vec![0.; p];
    for (v, z) in x.iter().zip(&w) {
        for (j, a) in v.iter().enumerate() {
            imbalance[j] += a * z
        }
    }
    if imbalance.iter().any(|z| z.abs() > 1e-7) {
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
    let mut cross = vec![0.; p];
    for (i, v) in x.iter().enumerate() {
        for (j, a) in v.iter().enumerate() {
            cross[j] += a * w[i] * influence[i]
        }
    }
    let correction = multiply(&inv, &cross);
    let var = x
        .iter()
        .enumerate()
        .map(|(i, v)| (w[i] * (influence[i] - dot(v, &correction))).powi(2))
        .sum::<f64>();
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
    if reps < 2 {
        return Err("need two replicates");
    }
    maic(ipd, target, c)?;
    let mut rng = Rng(seed);
    let mut mean = 0.;
    let mut ss = 0.;
    let groups = [true, false].map(|a| ipd.iter().filter(|r| r.active == a).collect::<Vec<_>>());
    for k in 1..=reps {
        let mut data = Vec::with_capacity(ipd.len());
        for group in &groups {
            for _ in group {
                data.push(group[(rng.uniform() * group.len() as f64) as usize].clone())
            }
        }
        let y = maic(&data, target, c)?.effect.value;
        let d = y - mean;
        mean += d / k as f64;
        ss += d * (y - mean)
    }
    Ok((ss / (reps - 1) as f64).sqrt().hypot(c.external.se))
}
/// Marginal standardization with canonical GLM and HC0 delta-method uncertainty.
pub fn stc(
    ipd: &[Patient],
    population: &[Vec<f64>],
    modifiers: &[usize],
    c: Comparison,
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
    let n = rows[0].len();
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
            let v = design(x, active);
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
    let a = multiply(&inv, &grad);
    let var = rows
        .iter()
        .zip(ipd)
        .map(|(v, r)| ((r.y - c.link.response(dot(v, &beta)).0) * dot(v, &a)).powi(2))
        .sum::<f64>();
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
