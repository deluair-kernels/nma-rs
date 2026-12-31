//! Treatment comparisons. All treatment and study indices start at zero.
pub mod bayes;
pub mod network;
pub mod population;
pub mod sampler;

pub type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    pub value: f64,
    pub se: f64,
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn inverse(mut a: Vec<f64>, n: usize) -> Result<(Vec<f64>, f64)> {
    let mut logdet = 0.;
    for i in 0..n {
        let scale = a[i * n + i];
        for j in 0..=i {
            let s = a[i * n + j] - dot(&a[i * n..i * n + j], &a[j * n..j * n + j]);
            if i == j {
                if !s.is_finite() || s <= scale * 1e-13 {
                    return Err("singular or ill-conditioned information matrix");
                }
                logdet += s.ln();
                a[i * n + i] = s.sqrt()
            } else {
                a[i * n + j] = s / a[j * n + j]
            }
        }
    }
    let mut b = vec![0.; n * n];
    for j in 0..n {
        for i in j..n {
            b[i * n + j] = ((i == j) as u8 as f64
                - (j..i).map(|k| a[i * n + k] * b[k * n + j]).sum::<f64>())
                / a[i * n + i]
        }
        for i in (0..n).rev() {
            b[i * n + j] = (b[i * n + j]
                - ((i + 1)..n)
                    .map(|k| a[k * n + i] * b[k * n + j])
                    .sum::<f64>())
                / a[i * n + i]
        }
    }
    if b.iter().any(|x| !x.is_finite()) {
        return Err("matrix overflow");
    }
    Ok((b, logdet))
}
struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}
