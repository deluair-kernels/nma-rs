//! Slice-based No-U-Turn sampling or fixed trajectory HMC, with dual averaging.
use super::*;
pub trait Density {
    fn dim(&self) -> usize;
    fn logp_grad(&self, x: &[f64], g: &mut [f64]) -> f64;
}
#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    Nuts(usize),
    Hmc(usize),
}
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub kernel: Kernel,
    pub warmup: usize,
    pub draws: usize,
    pub step: f64,
    pub seed: u64,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            kernel: Kernel::Nuts(9),
            warmup: 500,
            draws: 1000,
            step: 0.05,
            seed: 42,
        }
    }
}
#[derive(Debug)]
pub struct Chain {
    pub draws: Vec<Vec<f64>>,
    pub step: f64,
    pub divergences: usize,
    pub depth_hits: usize,
    pub acceptance: f64,
}
#[derive(Clone)]
struct State {
    q: Vec<f64>,
    p: Vec<f64>,
    g: Vec<f64>,
    lp: f64,
}
impl State {
    fn copy(&mut self, s: &Self) {
        self.q.copy_from_slice(&s.q);
        self.p.copy_from_slice(&s.p);
        self.g.copy_from_slice(&s.g);
        self.lp = s.lp
    }
    fn joint(&self) -> f64 {
        self.lp - 0.5 * dot(&self.p, &self.p)
    }
    fn leap(&mut self, m: &impl Density, h: f64) {
        for i in 0..self.q.len() {
            self.p[i] += 0.5 * h * self.g[i];
            self.q[i] += h * self.p[i]
        }
        self.lp = m.logp_grad(&self.q, &mut self.g);
        for i in 0..self.q.len() {
            self.p[i] += 0.5 * h * self.g[i]
        }
    }
}
fn forward(a: &State, b: &State, sign: f64) -> bool {
    let (mut l, mut r) = (0., 0.);
    for i in 0..a.q.len() {
        let d = sign * (b.q[i] - a.q[i]);
        l += a.p[i] * d;
        r += b.p[i] * d
    }
    l >= 0. && r >= 0.
}
struct Frame {
    first: State,
    pick: State,
}
struct Path<'a> {
    rng: &'a mut Rng,
    start: f64,
    slice: f64,
    alpha: f64,
    count: usize,
    bad: bool,
}
impl Path<'_> {
    fn check(&mut self, s: &State) -> f64 {
        let d = s.joint() - self.start;
        self.bad |= !d.is_finite() || d < -1000.;
        self.count += 1;
        self.alpha += if d.is_finite() { d.min(0.).exp() } else { 0. };
        d
    }
    fn tree(
        &mut self,
        m: &impl Density,
        end: &mut State,
        h: f64,
        stack: &mut [Frame],
    ) -> (usize, bool) {
        let (out, sub) = stack.split_last_mut().unwrap();
        if sub.is_empty() {
            end.leap(m, h);
            let d = self.check(end);
            out.first.copy(end);
            out.pick.copy(end);
            return ((d >= self.slice) as usize, !self.bad);
        }
        let (n, ok) = self.tree(m, end, h, sub);
        if !ok {
            return (0, false);
        }
        let left = sub.last().unwrap();
        out.first.copy(&left.first);
        out.pick.copy(&left.pick);
        let (k, ok) = self.tree(m, end, h, sub);
        if k > 0 && self.rng.uniform() * ((n + k) as f64) < k as f64 {
            out.pick.copy(&sub.last().unwrap().pick)
        }
        (n + k, ok && forward(&out.first, end, h.signum()))
    }
}
pub fn sample(m: &impl Density, initial: &[f64], c: Config) -> Result<Chain> {
    let n = m.dim();
    if n == 0 || initial.len() != n || c.draws == 0 || c.step <= 0. || !c.step.is_finite() {
        return Err("invalid sampler configuration");
    }
    let depth = match c.kernel {
        Kernel::Nuts(d @ 1..=20) => d,
        Kernel::Hmc(1..) => 1,
        _ => return Err("invalid trajectory limit"),
    };
    let mut rng = Rng(c.seed);
    let mut s = State {
        q: initial.to_vec(),
        p: vec![0.; n],
        g: vec![0.; n],
        lp: 0.,
    };
    s.lp = m.logp_grad(&s.q, &mut s.g);
    if !s.lp.is_finite() || s.g.iter().any(|x| !x.is_finite()) {
        return Err("invalid initial state");
    }
    let mut left = s.clone();
    let mut right = s.clone();
    let mut stack: Vec<_> = (0..depth)
        .map(|_| Frame {
            first: s.clone(),
            pick: s.clone(),
        })
        .collect();
    let mut result = Chain {
        draws: Vec::new(),
        step: c.step,
        divergences: 0,
        depth_hits: 0,
        acceptance: 0.,
    };
    let (mut avg, mut err) = (0., 0.);
    let mu = (10. * c.step).ln();
    for iter in 1..=c.warmup.checked_add(c.draws).ok_or("iteration overflow")? {
        for p in &mut s.p {
            *p = rng.normal()
        }
        left.copy(&s);
        right.copy(&s);
        let mut path = Path {
            slice: rng.uniform().ln(),
            rng: &mut rng,
            start: s.joint(),
            alpha: 0.,
            count: 0,
            bad: false,
        };
        let h = result.step;
        match c.kernel {
            Kernel::Hmc(k) => {
                for _ in 0..k {
                    right.leap(m, h)
                }
                let d = path.check(&right);
                if !path.bad && d >= path.slice {
                    s.copy(&right)
                }
            }
            Kernel::Nuts(_) => {
                let mut count = 1;
                for j in 0..depth {
                    let (end, eps) = if path.rng.uniform() < 0.5 {
                        (&mut left, -h)
                    } else {
                        (&mut right, h)
                    };
                    let (k, ok) = path.tree(m, end, eps, &mut stack[..=j]);
                    if !ok {
                        break;
                    }
                    if path.rng.uniform() * (count as f64) < k as f64 {
                        s.copy(&stack[j].pick)
                    }
                    count += k;
                    if !forward(&left, &right, 1.) {
                        break;
                    }
                    if j + 1 == depth && iter > c.warmup {
                        result.depth_hits += 1
                    }
                }
            }
        }
        let accept = path.alpha / path.count as f64;
        if iter <= c.warmup {
            let t = iter as f64;
            err += (0.8 - accept - err) / (t + 10.);
            let logh = (mu - t.sqrt() * err / 0.05).clamp(-25., 3.);
            avg += t.powf(-0.75) * (logh - avg);
            result.step = if iter == c.warmup {
                avg.exp()
            } else {
                logh.exp()
            };
        } else {
            result.acceptance += accept;
            result.divergences += path.bad as usize;
            result.draws.push(s.q.clone())
        }
    }
    result.acceptance /= c.draws as f64;
    Ok(result)
}

/// Classical split R-hat and initial monotone paired-autocorrelation ESS per coordinate.
pub fn diagnostics(chains: &[Chain]) -> Result<Vec<(f64, f64)>> {
    let first = chains.first().ok_or("no chains")?;
    let n = first.draws.len() / 2;
    if chains.len() < 2 || n < 3 {
        return Err("need two chains of at least six draws");
    }
    let dim = first.draws[0].len();
    if chains.iter().any(|c| {
        c.draws.len() != first.draws.len()
            || c.draws
                .iter()
                .any(|d| d.len() != dim || d.iter().any(|x| !x.is_finite()))
    }) {
        return Err("incompatible draws");
    }
    let m = 2 * chains.len();
    let mut out = Vec::with_capacity(dim);
    for j in 0..dim {
        let halves: Vec<_> = chains
            .iter()
            .flat_map(|c| [&c.draws[..n], &c.draws[c.draws.len() - n..]])
            .collect();
        let means: Vec<_> = halves
            .iter()
            .map(|h| h.iter().map(|d| d[j]).sum::<f64>() / n as f64)
            .collect();
        let center = means.iter().sum::<f64>() / m as f64;
        let between = means.iter().map(|x| (x - center).powi(2)).sum::<f64>() / (m - 1) as f64;
        let residuals: Vec<Vec<_>> = halves
            .iter()
            .zip(means)
            .map(|(h, mu)| h.iter().map(|d| d[j] - mu).collect())
            .collect();
        let within = residuals.iter().map(|v| dot(v, v)).sum::<f64>() / (m * (n - 1)) as f64;
        let variance = within * ((n - 1) as f64 / n as f64) + between;
        if within == 0. || !variance.is_finite() {
            return Err("degenerate chains");
        }
        let rho = |lag: usize| {
            if lag == 0 {
                return 1.;
            }
            let cov = residuals
                .iter()
                .map(|v| dot(&v[..n - lag], &v[lag..]))
                .sum::<f64>()
                / (m * n) as f64;
            1. - (within - cov) / variance
        };
        let mut previous = f64::INFINITY;
        let mut tau = -1.;
        for lag in (0..n - 1).step_by(2) {
            previous = previous.min(rho(lag) + rho(lag + 1));
            if previous <= 0. {
                break;
            }
            tau += 2. * previous;
        }
        out.push(((variance / within).sqrt(), (m * n) as f64 / tau.max(1.)));
    }
    Ok(out)
}
