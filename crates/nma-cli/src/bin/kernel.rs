use nma_core::{bayes::logit_kernel, network::Pairwise};
use std::{hint::black_box, time::Instant};
fn main() {
    let csv = std::io::read_to_string(std::io::stdin()).unwrap();
    let mut arms = vec![];
    let mut contrasts = vec![];
    for line in csv.lines().skip(1) {
        let v: Vec<u32> = line
            .split(',')
            .skip(1)
            .map(|f| f.parse().unwrap())
            .collect();
        let (a, b, c, d) = (
            v[0] as f64,
            (v[1] - v[0]) as f64,
            v[2] as f64,
            (v[3] - v[2]) as f64,
        );
        let base = (c / d).ln();
        arms.push((v[0], v[1], base));
        contrasts.push(((a / b).ln() - base, 1. / a + 1. / b + 1. / c + 1. / d));
    }
    let pw = Pairwise::new(contrasts).unwrap();
    let grid: Vec<_> = (0..16384).map(|i| i as f64 / 16384.).collect();
    let mut out = vec![(0., 0.); 16384];
    for profile in [false, true] {
        for run in 0..12 {
            let input = black_box(&arms);
            let model = black_box(&pw);
            let start = Instant::now();
            if profile {
                model.sweep(&grid, &mut out).unwrap();
            } else {
                for (i, z) in out.iter_mut().enumerate() {
                    let theta = (i as f64 - 8192.) / 4096.;
                    let (mut ll, mut grad) = (0., 0.);
                    for &(y, n, base) in input {
                        let (a, b) = logit_kernel(y, n, base + theta);
                        ll += a;
                        grad += b
                    }
                    *z = (ll, grad)
                }
            }
            black_box(&out);
            let elapsed = start.elapsed().as_secs_f64();
            if run >= 3 {
                let (mut a, mut b, mut ca, mut cb) = (0., 0., 0i64, 0i64);
                for &(x, y) in &out {
                    a += x;
                    b += y;
                    ca += (x * 1e6).round_ties_even() as i64;
                    cb += (y * 1e6).round_ties_even() as i64
                }
                println!("{elapsed:.10} {a:.17} {b:.17} {ca} {cb}")
            }
        }
    }
}
