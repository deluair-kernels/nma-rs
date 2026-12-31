use nma_core::{bayes::*, network::*, population::*, sampler::*, *};
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() < tol, "{x} vs {y}")
}
fn arm(treatment: usize, mean: f64) -> Arm {
    Arm {
        treatment,
        mean,
        variance: 0.5,
    }
}
fn pair(i: usize, j: usize, d: f64) -> Study {
    vec![arm(i, 0.), arm(j, d)]
}
#[test]
fn shared_control() {
    let s = vec![vec![arm(2, 5.), arm(0, 2.), arm(1, 3.)]];
    let m = fit(&s, Method::Fixed).unwrap();
    close(m.covariance[5], 0.5, 1e-12);
    close(m.contrast(1, 2).unwrap().se, 1., 1e-12);
    close(m.effects[2], 3., 1e-12);
    assert!(fit(&s, Method::Dl).is_err());
    assert!(split(&s, 0, 1, 0.).is_err());
}
#[test]
fn design_and_split() {
    let s = vec![
        pair(0, 1, 0.),
        pair(1, 0, -2.),
        pair(1, 2, 1.),
        pair(0, 2, 5.),
    ];
    let m = fit(&s, Method::Fixed).unwrap();
    close(m.within.statistic, 2., 1e-12);
    close(m.inconsistency.statistic, 9. / 2.5, 1e-12);
    assert_eq!((m.total.df, m.inconsistency.df), (2, 1));
    close(m.total.i2(), 1. - 2. / 5.6, 1e-12);
    let z = split(&s, 0, 2, 0.).unwrap();
    close(z.difference.value, 3., 1e-12);
    close(z.difference.se.powi(2), 2.5, 1e-12);
}
#[test]
fn random_equal_variance() {
    let s = vec![pair(0, 1, -2.), pair(0, 1, 0.), pair(0, 1, 2.)];
    for method in [Method::Dl, Method::Reml] {
        let m = fit(&s, method).unwrap();
        close(m.tau2, 3., 2e-7);
        close(m.contrast(0, 1).unwrap().se.powi(2), 4. / 3., 1e-7)
    }
    assert!(fit(&[pair(0, 1, 1.), pair(2, 3, 2.)], Method::Fixed).is_err());
    assert!(fit(&[pair(0, 0, 1.)], Method::Fixed).is_err())
}
#[test]
fn ad_all_likelihoods() {
    for outcome in [
        Outcome::Normal { mean: 2., se: 0.7 },
        Outcome::Binomial { events: 2, n: 5 },
        Outcome::Poisson {
            events: 3,
            exposure: 1.2,
        },
        Outcome::Cloglog {
            events: 1,
            n: 4,
            duration: 0.5,
        },
    ] {
        let rows: Vec<_> = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)]
            .into_iter()
            .map(|(study, treatment)| Row {
                study,
                treatment,
                interval: 0,
                time: 2.,
                outcome,
                points: qmc(2, if treatment == 0 { 1 } else { 17 }, |u| u.to_vec()).unwrap(),
            })
            .collect();
        let model = Model::new(
            &rows,
            Spec {
                powers: vec![0., 0.],
                random: true,
                modifiers: vec![0],
                ..Spec::default()
            },
        )
        .unwrap();
        let mut x: Vec<_> = (0..model.dim()).map(|i| (i as f64 - 7.) / 30.).collect();
        let mut g = vec![0.; x.len()];
        let mut scratch = g.clone();
        model.logp_grad(&x, &mut g);
        for j in 0..x.len() {
            let orig = x[j];
            x[j] = orig + 1e-6;
            let hi = model.logp_grad(&x, &mut scratch);
            x[j] = orig - 1e-6;
            let lo = model.logp_grad(&x, &mut scratch);
            x[j] = orig;
            close(g[j], (hi - lo) / 2e-6, 1e-6)
        }
    }
}
#[test]
fn rank_ties_and_basis() {
    let r = rank(&[vec![1., 1., 2.]], false).unwrap();
    assert_eq!(r.probabilities[0], vec![0.5, 0.5, 0.]);
    assert_eq!(r.sucra, vec![0.75, 0.75, 0.]);
    close(
        basis(3., &[0., 0., 2., 2.]).unwrap()[4],
        9. * 3f64.ln(),
        1e-12,
    );
    assert_eq!(logit_kernel(1, 1, -1000.), (-1000., 1.));
    assert_eq!(logit_kernel(0, 1, 1000.), (-1000., -1.))
}
#[test]
fn normal_conjugacy() {
    let rows: Vec<_> = (0..2)
        .map(|t| Row {
            study: 0,
            treatment: t,
            interval: 0,
            time: 1.,
            points: vec![],
            outcome: Outcome::Normal {
                mean: t as f64 * 2.,
                se: 1.,
            },
        })
        .collect();
    let model = Model::new(
        &rows,
        Spec {
            baseline_sd: 1.,
            coefficient_sd: 1.,
            ..Spec::default()
        },
    )
    .unwrap();
    for kernel in [Kernel::Nuts(8), Kernel::Hmc(7)] {
        let c = sample(
            &model,
            &[0., 0.],
            Config {
                kernel,
                draws: 15000,
                ..Config::default()
            },
        )
        .unwrap();
        let m = c.draws.iter().map(|x| x[1]).sum::<f64>() / 15000.;
        let v = c.draws.iter().map(|x| (x[1] - m).powi(2)).sum::<f64>() / 15000.;
        close(m, 0.8, 0.05);
        close(v, 0.6, 0.05);
        assert_eq!(c.divergences, 0);
    }
}
fn comparison(anchored: bool) -> Comparison {
    Comparison {
        anchored,
        link: Link::Identity,
        external: Estimate {
            value: 0.5,
            se: 0.12,
        },
    }
}
#[test]
fn transport_linear() {
    let mut ipd = vec![];
    for active in [true, false] {
        for i in 0..80 {
            let x = (i % 2) as f64;
            ipd.push(Patient {
                active,
                x: vec![x],
                y: 2. + x + if active { 1. + 2. * x } else { 0. },
            })
        }
    }
    for anchored in [true, false] {
        let c = comparison(anchored);
        if !anchored {
            ipd.retain(|r| r.active)
        }
        let fit = maic(&ipd, &[0.75], c).unwrap();
        close(fit.ess, 0.8 * ipd.len() as f64, 1e-6);
        close(fit.imbalance[0], 0., 1e-8);
        let est = stc(
            &ipd,
            &[vec![0.], vec![1.], vec![1.], vec![1.]],
            if anchored { &[0] } else { &[] },
            c,
        )
        .unwrap();
        close(est.value, if anchored { 2. } else { 4.75 }, 1e-10);
        close(est.se, 0.12, 1e-10);
        close(fit.effect.value, est.value, 1e-8);
        let se = bootstrap(&ipd, &[0.75], c, 300, 12).unwrap();
        close(se, fit.effect.se, 0.035);
        assert!(maic(&ipd, &[1.1], c).is_err());
    }
}
#[test]
fn logistic_standardization() {
    let ipd: Vec<_> = (0..40)
        .map(|i| Patient {
            active: true,
            x: vec![(i / 20) as f64],
            y: if i < 5 || (20..35).contains(&i) {
                1.
            } else {
                0.
            },
        })
        .collect();
    let mut c = comparison(false);
    c.link = Link::Logit;
    let e = stc(&ipd, &[vec![0.], vec![1.]], &[], c).unwrap();
    close(e.value, -0.5, 1e-9);
    close(e.se, maic(&ipd, &[0.5], c).unwrap().effect.se, 1e-8)
}

#[test]
fn sweep_matches_scalar() {
    let obs = Pairwise::new(vec![(-0.3, 0.1), (0.6, 1.3), (0.4, 0.2)]).unwrap();
    let grid: Vec<_> = (0..39).map(|i| i as f64 / 15.).collect();
    let mut out = vec![(0., 0.); grid.len()];
    obs.sweep(&grid, &mut out).unwrap();
    for (&t, (d, se)) in grid.iter().zip(out) {
        let e = obs.at(t).unwrap();
        close(d, e.value, 1e-14);
        close(se, e.se, 1e-14)
    }
}

#[test]
fn integrated_binomial_matches_explicit_mixture() {
    let rows: Vec<_> = (0..2)
        .map(|t| Row {
            study: 0,
            treatment: t,
            interval: 0,
            time: 1.,
            points: if t == 0 {
                vec![vec![0.]]
            } else {
                vec![vec![0.], vec![1.]]
            },
            outcome: Outcome::Binomial {
                events: 1,
                n: if t == 0 { 1 } else { 3 },
            },
        })
        .collect();
    let m = Model::new(
        &rows,
        Spec {
            modifiers: vec![0],
            coefficient_sd: 1.,
            ..Spec::default()
        },
    )
    .unwrap();
    let x = [0., 0.5, -0.5, 1.];
    let p = 0.5 / (1. + 0.5f64.exp()) + 0.5 / (1. + (-1f64).exp());
    close(
        m.logp_grad(&x, &mut [0.; 4]),
        0.5f64.ln() + p.ln() + 2. * (-p).ln_1p() - 0.75,
        1e-12,
    );
    assert_eq!(m.effects(&x, 1., &[1.]).unwrap(), vec![0., 0.5]);
}

#[test]
fn shared_random_effect_covariance() {
    let rows: Vec<_> = (0..4)
        .map(|t| Row {
            study: 0,
            treatment: t,
            interval: 0,
            time: 1.,
            points: vec![],
            outcome: Outcome::Normal { mean: 0., se: 1. },
        })
        .collect();
    let m = Model::new(
        &rows,
        Spec {
            random: true,
            ..Spec::default()
        },
    )
    .unwrap();
    let mut loadings = vec![];
    for i in 1..4 {
        let mut x = vec![0.; m.dim()];
        x[i] = 1.;
        let mut g = vec![0.; m.dim()];
        m.logp_grad(&x, &mut g);
        loadings.push(g[m.tau_index().unwrap() + 1..].to_vec())
    }
    for (i, a) in loadings.iter().enumerate() {
        for (j, b) in loadings.iter().enumerate() {
            close(
                a.iter().zip(b).map(|(x, y)| x * y).sum(),
                if i == j { 1. } else { 0.5 },
                1e-12,
            )
        }
    }
}
