use nma_core::{Estimate, bayes::*, network::*, population::*, sampler::*};
use std::{
    collections::BTreeMap,
    io::{self, BufRead},
    str::FromStr,
};
type Error = Box<dyn std::error::Error>;
fn parse<T: FromStr>(s: &str) -> Result<T, Error> {
    s.parse().map_err(|_| format!("invalid field {s}").into())
}
fn list<T: FromStr>(s: &str) -> Result<Vec<T>, Error> {
    if s == "-" {
        Ok(vec![])
    } else {
        s.split(',').map(parse).collect()
    }
}
fn main() -> Result<(), Error> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let arg = |i: usize| {
        args.get(i)
            .map(String::as_str)
            .ok_or("missing argument, see nma --help")
    };
    if args.is_empty() || arg(0)? == "--help" {
        println!(
            "Whitespace data on stdin. IDs start at zero.\nnetwork fixed|dl|reml [a b]  < study treatment mean variance\nbayes logit|normal|poisson|cloglog fixed|random draws seed powers [modifiers]  < study treatment outcome denominator interval time [points...]\nmaic anchored|unanchored identity|logit|log external se targets [bootstrap_reps seed]  < active y x...\nstc anchored|unanchored identity|logit|log external se modifiers  < active y x... or target x...\nUse comma lists or - for powers, targets and modifiers."
        );
        return Ok(());
    }
    let mut data = vec![];
    for line in io::stdin().lock().lines() {
        let l = line?;
        let r: Vec<String> = l
            .split('#')
            .next()
            .unwrap()
            .split_whitespace()
            .map(String::from)
            .collect();
        if !r.is_empty() {
            data.push(r)
        }
    }
    match arg(0)? {
        "network" => {
            let method = match arg(1)? {
                "fixed" => Method::Fixed,
                "dl" => Method::Dl,
                "reml" => Method::Reml,
                _ => return Err("unknown estimator".into()),
            };
            let mut map = BTreeMap::new();
            for r in data {
                if r.len() != 4 {
                    return Err("expected four fields".into());
                }
                map.entry(r[0].clone()).or_insert_with(Vec::new).push(Arm {
                    treatment: parse(&r[1])?,
                    mean: parse(&r[2])?,
                    variance: parse(&r[3])?,
                })
            }
            let studies: Vec<_> = map.into_values().collect();
            let m = fit(&studies, method)?;
            println!(
                "tau2 {}\nQ {} {}\nI2 {}\nwithin {} {}\ninconsistency {} {}",
                m.tau2,
                m.total.statistic,
                m.total.df,
                m.total.i2(),
                m.within.statistic,
                m.within.df,
                m.inconsistency.statistic,
                m.inconsistency.df
            );
            for b in 1..m.effects.len() {
                let e = m.contrast(0, b)?;
                println!("effect {b} {} {}", e.value, e.se)
            }
            if args.len() > 2 {
                println!(
                    "{:?}",
                    split(&studies, parse(arg(2)?)?, parse(arg(3)?)?, m.tau2)?
                )
            }
        }
        "bayes" => {
            let mut rows = vec![];
            for r in data {
                if r.len() < 6 {
                    return Err("expected at least six fields".into());
                }
                let outcome = match arg(1)? {
                    "normal" => Outcome::Normal {
                        mean: parse(&r[2])?,
                        se: parse(&r[3])?,
                    },
                    "logit" => Outcome::Binomial {
                        events: parse(&r[2])?,
                        n: parse(&r[3])?,
                    },
                    "poisson" => Outcome::Poisson {
                        events: parse(&r[2])?,
                        exposure: parse(&r[3])?,
                    },
                    "cloglog" => Outcome::Cloglog {
                        events: parse(&r[2])?,
                        n: parse(r[3].split('/').next().unwrap())?,
                        duration: r[3].split_once('/').map_or(Ok(1.), |(_, d)| parse(d))?,
                    },
                    _ => return Err("invalid likelihood".into()),
                };
                rows.push(Row {
                    study: parse(&r[0])?,
                    treatment: parse(&r[1])?,
                    interval: parse(&r[4])?,
                    time: parse(&r[5])?,
                    outcome,
                    points: r[6..].iter().map(|s| list(s)).collect::<Result<_, _>>()?,
                })
            }
            let random = match arg(2)? {
                "fixed" => false,
                "random" => true,
                _ => return Err("invalid model".into()),
            };
            let m = Model::new(
                &rows,
                Spec {
                    random,
                    powers: list(arg(5)?)?,
                    modifiers: list(args.get(6).map_or("-", String::as_str))?,
                    ..Spec::default()
                },
            )?;
            let chain = sample(
                &m,
                &vec![0.; m.dim()],
                Config {
                    draws: parse(arg(3)?)?,
                    seed: parse(arg(4)?)?,
                    ..Config::default()
                },
            )?;
            let origin = vec![0.; rows[0].points.first().map_or(0, Vec::len)];
            let effects = chain
                .draws
                .iter()
                .map(|x| m.effects(x, 1., &origin))
                .collect::<nma_core::Result<Vec<_>>>()?;
            eprintln!(
                "divergences {} depth_hits {} acceptance {}\nhigher better at time 1 and zero covariates {:?}",
                chain.divergences,
                chain.depth_hits,
                chain.acceptance,
                rank(&effects, true)?
            );
            for x in chain.draws {
                println!(
                    "{}",
                    x.iter().map(f64::to_string).collect::<Vec<_>>().join(" ")
                )
            }
        }
        "maic" | "stc" => {
            let c = Comparison {
                anchored: match arg(1)? {
                    "anchored" => true,
                    "unanchored" => false,
                    _ => return Err("invalid comparison".into()),
                },
                link: match arg(2)? {
                    "identity" => Link::Identity,
                    "log" => Link::Log,
                    "logit" => Link::Logit,
                    _ => return Err("invalid link".into()),
                },
                external: Estimate {
                    value: parse(arg(3)?)?,
                    se: parse(arg(4)?)?,
                },
            };
            let mut ipd = vec![];
            let mut pop = vec![];
            for r in data {
                if r.len() < 2 {
                    return Err("incomplete row".into());
                }
                if r[0] == "target" && arg(0)? == "stc" {
                    pop.push(r[1..].iter().map(|v| parse(v)).collect::<Result<_, _>>()?)
                } else {
                    ipd.push(Patient {
                        active: match r[0].as_str() {
                            "1" => true,
                            "0" => false,
                            _ => return Err("invalid arm".into()),
                        },
                        y: parse(&r[1])?,
                        x: r[2..].iter().map(|v| parse(v)).collect::<Result<_, _>>()?,
                    })
                }
            }
            if arg(0)? == "maic" {
                let target = list(arg(5)?)?;
                let m = maic(&ipd, &target, c)?;
                println!(
                    "effect {} {}\ness {}\nimbalance {:?}",
                    m.effect.value, m.effect.se, m.ess, m.imbalance
                );
                if args.len() > 6 {
                    println!(
                        "bootstrap_se {}",
                        bootstrap(&ipd, &target, c, parse(arg(6)?)?, parse(arg(7)?)?)?
                    )
                }
            } else {
                let e = stc(&ipd, &pop, &list(arg(5)?)?, c)?;
                println!("effect {} {}", e.value, e.se)
            }
        }
        _ => return Err("unknown subcommand, see --help".into()),
    }
    Ok(())
}
