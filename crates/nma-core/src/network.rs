//! Graph GLS on independent arm summaries, with study intercepts profiled out.
use super::*;
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug)]
pub struct Arm {
    pub treatment: usize,
    pub mean: f64,
    pub variance: f64,
}
pub type Study = Vec<Arm>;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Fixed,
    Dl,
    Reml,
}
#[derive(Clone, Copy, Debug)]
pub struct Q {
    pub statistic: f64,
    pub df: usize,
}
impl Q {
    pub fn i2(self) -> f64 {
        if self.df == 0 || self.statistic == 0. {
            0.
        } else {
            (1. - self.df as f64 / self.statistic).max(0.)
        }
    }
}
#[derive(Debug)]
pub struct Fit {
    pub effects: Vec<f64>,
    pub covariance: Vec<f64>,
    pub tau2: f64,
    pub total: Q,
    pub within: Q,
    pub inconsistency: Q,
}
impl Fit {
    /// Effect of b minus a.
    pub fn contrast(&self, a: usize, b: usize) -> Result<Estimate> {
        let n = self.effects.len();
        if a >= n || b >= n {
            return Err("unknown treatment");
        }
        Ok(Estimate {
            value: self.effects[b] - self.effects[a],
            se: (self.covariance[a * n + a] + self.covariance[b * n + b]
                - 2. * self.covariance[a * n + b])
                .max(0.)
                .sqrt(),
        })
    }
}
struct Model {
    d: Vec<f64>,
    cov: Vec<f64>,
    q: f64,
    trace: f64,
    nll: f64,
    score: f64,
}
fn solve(studies: &[Study], n: usize, t: f64) -> Result<Model> {
    let p = n - 1;
    let mut l = vec![0.; n * n];
    let mut rhs = vec![0.; n];
    let mut logdet = 0.;
    let mut trace = 0.;
    for s in studies {
        let w = |a: &Arm| 1. / (a.variance + t * 0.5);
        let sum = s.iter().map(w).sum::<f64>();
        logdet += sum.ln();
        for (k, a) in s.iter().enumerate() {
            logdet -= w(a).ln();
            for b in &s[..k] {
                let (i, j) = (a.treatment, b.treatment);
                let v = w(a) / sum * w(b);
                trace += 2. * v;
                l[i * n + i] += v;
                l[j * n + j] += v;
                l[i * n + j] -= v;
                l[j * n + i] -= v;
                rhs[i] += v * (a.mean - b.mean);
                rhs[j] -= v * (a.mean - b.mean);
            }
        }
    }
    let (inv, ld) = inverse(
        l.chunks_exact(n)
            .skip(1)
            .flat_map(|r| r[1..].iter().copied())
            .collect(),
        p,
    )?;
    let mut cov = vec![0.; n * n];
    let mut d = vec![0.; n];
    for (i, row) in inv.chunks_exact(p).enumerate() {
        d[i + 1] = dot(row, &rhs[1..]);
        cov[(i + 1) * n + 1..(i + 2) * n].copy_from_slice(row)
    }
    let mut q = 0.;
    let mut norm = 0.;
    let mut center = vec![0.; n];
    for s in studies {
        let w = |a: &Arm| 1. / (a.variance + t * 0.5);
        let sum = s.iter().map(w).sum::<f64>();
        let residual = |a: &Arm| (a.mean - s[0].mean) - (d[a.treatment] - d[s[0].treatment]);
        let m = s.iter().map(|a| w(a) / sum * residual(a)).sum::<f64>();
        // Diagonal of P Cov P via two weighted means instead of a cubic loop.
        for a in s {
            center[a.treatment] = s
                .iter()
                .map(|b| cov[a.treatment * n + b.treatment] * (w(b) / sum))
                .sum();
        }
        let grand = s
            .iter()
            .map(|a| center[a.treatment] * (w(a) / sum))
            .sum::<f64>();
        for a in s {
            let i = a.treatment;
            let r = residual(a) - m;
            q += w(a) * r * r;
            norm += (w(a) * r).powi(2);
            trace -= w(a) * ((cov[i * n + i] - 2. * center[i] + grand) * w(a));
        }
    }
    if !(logdet + ld + q).is_finite() || !trace.is_finite() || !norm.is_finite() {
        return Err("GLS overflow");
    }
    Ok(Model {
        d,
        cov,
        q,
        trace: trace * 0.5,
        nll: logdet + ld + q,
        score: (trace - norm) * 0.5,
    })
}
fn compact(mut studies: Vec<Study>) -> (Vec<Study>, Vec<usize>) {
    let mut ids: Vec<_> = studies.iter().flatten().map(|a| a.treatment).collect();
    ids.sort_unstable();
    ids.dedup();
    for a in studies.iter_mut().flatten() {
        a.treatment = ids.binary_search(&a.treatment).unwrap()
    }
    (studies, ids)
}
pub fn fit(studies: &[Study], method: Method) -> Result<Fit> {
    let (ss, ids) = compact(studies.to_vec());
    let n = ids.len();
    if n < 2 || !ids.iter().copied().eq(0..n) {
        return Err("use contiguous treatment IDs starting at zero");
    }
    let mut designs = BTreeMap::new();
    let mut df = 0;
    for s in ss {
        let mut key: Vec<_> = s.iter().map(|a| a.treatment).collect();
        key.sort_unstable();
        key.dedup();
        if key.len() < 2
            || key.len() != s.len()
            || s.iter()
                .any(|a| !a.mean.is_finite() || !a.variance.is_finite() || a.variance <= 0.)
        {
            return Err("invalid study arms");
        }
        df += s.len() - 1;
        designs.entry(key).or_insert_with(Vec::new).push(s);
    }
    let fixed = solve(studies, n, 0.)?;
    let df = df.checked_sub(n - 1).ok_or("disconnected network")?;
    let total = Q {
        statistic: if df == 0 { 0. } else { fixed.q },
        df,
    };
    let mut within = Q {
        statistic: 0.,
        df: 0,
    };
    for (key, group) in designs {
        if group.len() > 1 {
            within.df += (group.len() - 1) * (key.len() - 1);
            within.statistic += solve(&compact(group).0, key.len(), 0.)?.q;
        }
    }
    let mut t = 0.;
    if method != Method::Fixed {
        if df == 0 || fixed.trace <= 0. {
            return Err("heterogeneity not identifiable");
        }
        t = ((fixed.q - df as f64) / fixed.trace).max(0.);
        if method == Method::Reml {
            // Derivative of -2 log L_R. Compare the interior solution to the boundary.
            let mut hi = (df as f64 / fixed.trace).max(t);
            while solve(studies, n, hi)?.score < 0. {
                hi *= 2.;
                if !hi.is_finite() {
                    return Err("REML bracket overflow");
                }
            }
            let mut lo = 0.;
            for _ in 0..64 {
                let mid = lo + (hi - lo) * 0.5;
                if mid == lo || mid == hi {
                    break;
                }
                if solve(studies, n, mid)?.score < 0. {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            t = if solve(studies, n, hi)?.nll < fixed.nll {
                hi
            } else {
                0.
            };
        }
    }
    let m = if t == 0. {
        fixed
    } else {
        solve(studies, n, t)?
    };
    Ok(Fit {
        effects: m.d,
        covariance: m.cov,
        tau2: t,
        total,
        within,
        inconsistency: Q {
            statistic: if df == within.df {
                0.
            } else {
                (total.statistic - within.statistic).max(0.)
            },
            df: df - within.df,
        },
    })
}
#[derive(Debug)]
pub struct Split {
    pub direct: Estimate,
    pub indirect: Estimate,
    pub difference: Estimate,
}
/// Remove whole direct studies from the indirect evidence. Use a common supplied tau squared.
pub fn split(studies: &[Study], a: usize, b: usize, tau2: f64) -> Result<Split> {
    if a == b || !tau2.is_finite() || tau2 < 0. {
        return Err("invalid comparison");
    }
    let mut sum = 0.;
    let mut weight = 0.;
    fit(studies, Method::Fixed)?;
    let mut rest = vec![];
    for s in studies {
        let arm = |k| s.iter().find(|x| x.treatment == k);
        if let (Some(x), Some(y)) = (arm(a), arm(b)) {
            let w = 1. / (x.variance + y.variance + tau2);
            sum += w * (y.mean - x.mean);
            weight += w;
        } else {
            rest.push(s.clone())
        }
    }
    if weight == 0. {
        return Err("no direct evidence");
    }
    let mut nodes = vec![a];
    loop {
        let before = nodes.len();
        for s in &rest {
            if s.iter().any(|x| nodes.contains(&x.treatment)) {
                for x in s {
                    if !nodes.contains(&x.treatment) {
                        nodes.push(x.treatment)
                    }
                }
            }
        }
        if nodes.len() == before {
            break;
        }
    }
    if !nodes.contains(&b) {
        return Err("no indirect path");
    }
    rest.retain(|s| s.iter().any(|x| nodes.contains(&x.treatment)));
    let (mut rest, ids) = compact(rest);
    for x in rest.iter_mut().flatten() {
        x.variance += tau2 * 0.5
    }
    let indirect = fit(&rest, Method::Fixed)?.contrast(
        ids.binary_search(&a).unwrap(),
        ids.binary_search(&b).unwrap(),
    )?;
    let direct = Estimate {
        value: sum / weight,
        se: weight.sqrt().recip(),
    };
    Ok(Split {
        direct,
        indirect,
        difference: Estimate {
            value: direct.value - indirect.value,
            se: direct.se.hypot(indirect.se),
        },
    })
}

/// Prevalidated independent contrasts for repeated pairwise sensitivity analyses.
pub struct Pairwise(Vec<(f64, f64)>);
impl Pairwise {
    /// Each observation is (effect, sampling variance).
    pub fn new(data: Vec<(f64, f64)>) -> Result<Self> {
        if data.is_empty()
            || data
                .iter()
                .any(|&(d, v)| !d.is_finite() || v <= 0. || !v.is_finite())
        {
            return Err("invalid contrast");
        }
        Ok(Self(data))
    }
    /// Inverse-variance mean and conditional SE at a given heterogeneity variance.
    pub fn at(&self, tau2: f64) -> Result<Estimate> {
        if tau2 < 0. || !tau2.is_finite() {
            return Err("invalid heterogeneity");
        }
        let (mut w, mut s) = (0., 0.);
        for &(d, v) in &self.0 {
            let a = (v + tau2).recip();
            w += a;
            s = d.mul_add(a, s);
        }
        if !w.is_finite() || w == 0. || !s.is_finite() {
            return Err("weight overflow");
        }
        Ok(Estimate {
            value: s / w,
            se: w.sqrt().recip(),
        })
    }
}

impl Pairwise {
    /// Fill (effect, SE) for a grid of heterogeneity variances, vectorizing across scenarios.
    pub fn sweep(&self, grid: &[f64], output: &mut [(f64, f64)]) -> Result<()> {
        if grid.len() != output.len()
            || grid
                .iter()
                .fold(false, |bad, &t| bad | (t < 0.) | !t.is_finite())
        {
            return Err("invalid variance grid");
        }
        const LANES: usize = 8;
        for (xs, ys) in grid.chunks(LANES).zip(output.chunks_mut(LANES)) {
            if xs.len() < LANES {
                for (&t, z) in xs.iter().zip(ys) {
                    let e = self.at(t)?;
                    *z = (e.value, e.se)
                }
                continue;
            }
            let xs: &[f64; LANES] = xs.try_into().unwrap();
            let mut weights = [0.; LANES];
            let mut sums = [0.; LANES];
            for &(d, v) in &self.0 {
                for i in 0..LANES {
                    let a = 1. / (v + xs[i]);
                    weights[i] += a;
                    sums[i] = d.mul_add(a, sums[i]);
                }
            }
            for (i, z) in ys.iter_mut().enumerate() {
                *z = (sums[i] / weights[i], weights[i].sqrt().recip());
            }
        }
        if output.iter().fold(false, |bad, &(d, s)| {
            bad | !d.is_finite() | !s.is_finite() | (s == 0.)
        }) {
            return Err("weight overflow");
        }
        Ok(())
    }
}
