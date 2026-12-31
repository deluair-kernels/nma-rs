mod input;
use nma_core::{Estimate, bayes::*, network::*, population::*, sampler::*};
use std::{collections::BTreeMap, str::FromStr};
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
    let mut args = vec![];
    let mut flags = BTreeMap::new();
    let mut iter = std::env::args().skip(1);
    while let Some(key) = iter.next() {
        let value = match key.as_str() {
            "--lower" | "--drop-missing" | "--counts" => String::new(),
            "--input" | "--columns" | "--se" | "--target" | "--chains" | "--time" | "--hmc" => {
                iter.next().ok_or("missing option value")?
            }
            _ if key.starts_with("--") && key != "--help" => {
                return Err(format!("unknown option {key}").into());
            }
            _ => {
                args.push(key);
                continue;
            }
        };
        if flags.insert(key, value).is_some() {
            return Err("duplicate option".into());
        }
    }
    let opt = |k: &str| flags.get(k).map(String::as_str);
    let arg = |i: usize| {
        args.get(i)
            .map(String::as_str)
            .ok_or("missing argument, see nma --help")
    };
    if args.is_empty() || arg(0)? == "--help" {
        println!(
            "Whitespace data on stdin. IDs start at zero.\nnetwork fixed|dl|reml [a b]  < study treatment mean variance\nbayes logit|normal|poisson|cloglog fixed|random draws seed powers [modifiers]  < study treatment outcome denominator interval time [points...]\nmaic anchored|unanchored identity|logit|log external se targets [bootstrap_reps seed]  < active y x...\nstc anchored|unanchored identity|logit|log external se modifiers  < active y x... or target x...\nUse comma lists or - for powers, targets and modifiers.\nFiles: --input FILE.csv|FILE.json --columns field,... [--drop-missing]\nnetwork or bayes logit: --counts for study,qt,tt,qc,tc\nstc: --target self|FILE [--se hc0|hc1|hc2|hc3|crv1|crv2|crv3|hac:L] [reps seed] (cluster last for crv)\nbayes: --lower --time T --chains N --hmc STEPS"
        );
        return Ok(());
    }
    let arity = match arg(0)? {
        "network" => matches!(args.len(), 2 | 4),
        "bayes" => matches!(args.len(), 6 | 7),
        "maic" | "stc" => matches!(args.len(), 6 | 8),
        _ => return Err("unknown command, see nma --help".into()),
    };
    if !arity {
        return Err("wrong number of arguments, see nma --help".into());
    }
    if opt("--drop-missing").is_some() && opt("--input").is_none() {
        return Err("--drop-missing applies only to named input files".into());
    }
    for flag in flags.keys() {
        let allowed = match flag.as_str() {
            "--se" | "--target" => arg(0)? == "stc",
            "--counts" => arg(0)? == "network" || (arg(0)? == "bayes" && arg(1)? == "logit"),
            "--chains" | "--time" | "--lower" | "--hmc" => arg(0)? == "bayes",
            _ => true,
        };
        if !allowed {
            return Err(format!("option {flag} does not apply").into());
        }
    }
    let drop_missing = opt("--drop-missing").is_some();
    let mut data = input::read(opt("--input"), opt("--columns"), drop_missing)?;
    if opt("--counts").is_some() {
        data = input::counts(data, arg(0)? == "bayes")?;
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
            let count: usize = parse(opt("--chains").unwrap_or("1"))?;
            if !(1..=64).contains(&count) {
                return Err("use 1 to 64 chains".into());
            }
            let config = Config {
                draws: parse(arg(3)?)?,
                seed: parse(arg(4)?)?,
                kernel: match opt("--hmc") {
                    Some(x) => Kernel::Hmc(parse(x)?),
                    None => Config::default().kernel,
                },
                ..Config::default()
            };
            let time = parse(opt("--time").unwrap_or("1"))?;
            let higher = opt("--lower").is_none();
            basis(time, &[])?;
            if count > 1 && config.draws < 6 {
                return Err("need at least six draws for chain diagnostics".into());
            }
            let chains = std::thread::scope(|scope| {
                let model = &m;
                let jobs: Vec<_> = (0..count)
                    .map(|i| {
                        scope.spawn(move || {
                            sample(
                                model,
                                &vec![0.; model.dim()],
                                Config {
                                    seed: config.seed.wrapping_add(i as u64),
                                    ..config
                                },
                            )
                        })
                    })
                    .collect();
                jobs.into_iter()
                    .map(|job| job.join().map_err(|_| "chain panicked")?)
                    .collect::<nma_core::Result<Vec<_>>>()
            })?;
            if count > 1 {
                eprintln!("split_rhat_ess {:?}", diagnostics(&chains)?);
            }
            for (i, chain) in chains.iter().enumerate() {
                eprintln!(
                    "chain {} divergences {} depth_hits {} acceptance {} step {}",
                    i + 1,
                    chain.divergences,
                    chain.depth_hits,
                    chain.acceptance,
                    chain.step
                );
            }
            let origin = vec![0.; rows[0].points.first().map_or(0, Vec::len)];
            let effects = chains
                .iter()
                .flat_map(|c| &c.draws)
                .map(|x| m.effects(x, time, &origin))
                .collect::<nma_core::Result<Vec<_>>>()?;
            eprintln!(
                "{} better at time {time} and zero covariates {:?}",
                if higher { "higher" } else { "lower" },
                rank(&effects, higher)?
            );
            for x in chains.into_iter().flat_map(|c| c.draws) {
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
            let se = opt("--se").unwrap_or("hc0");
            let clustered = se.starts_with("crv");
            let mut clusters = vec![];
            let mut labels = BTreeMap::new();
            let mut ipd = vec![];
            let mut pop = vec![];
            for mut r in data {
                if clustered && r.first().is_some_and(|x| x != "target") {
                    let n = labels.len();
                    clusters.push(*labels.entry(r.pop().unwrap()).or_insert(n));
                }
                if r.len() < 2 {
                    return Err("incomplete row".into());
                }
                if r[0] == "target" && arg(0)? == "stc" {
                    pop.push(r[1..].iter().map(|v| parse(v)).collect::<Result<_, _>>()?)
                } else {
                    ipd.push(Patient {
                        active: match parse::<f64>(&r[0])? {
                            1. => true,
                            0. => false,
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
                if let Some(path) = opt("--target") {
                    if !pop.is_empty() {
                        return Err("multiple target sources".into());
                    }
                    if path == "self" {
                        pop = ipd.iter().map(|r| r.x.clone()).collect();
                    } else {
                        let fields: Vec<_> = opt("--columns")
                            .ok_or("target file needs --columns")?
                            .split(',')
                            .skip(2)
                            .take(ipd.first().ok_or("empty data")?.x.len())
                            .collect();
                        for r in input::read(Some(path), Some(&fields.join(",")), drop_missing)? {
                            pop.push(r.iter().map(|x| parse(x)).collect::<Result<_, _>>()?);
                        }
                    }
                }
                let kind = match se {
                    "hc0" => Variance::Hc0,
                    "hc1" => Variance::Hc1,
                    "hc2" => Variance::Hc2,
                    "hc3" => Variance::Hc3,
                    "crv1" => Variance::Crv1(&clusters),
                    "crv2" => Variance::Crv2(&clusters),
                    "crv3" => Variance::Crv3(&clusters),
                    _ => Variance::Hac(parse(se.strip_prefix("hac:").ok_or("unknown SE")?)?),
                };
                let mods = list(arg(5)?)?;
                let e = stc_with_variance(&ipd, &pop, &mods, c, kind)?;
                if args.len() > 6 {
                    println!(
                        "bootstrap_se {}",
                        stc_bootstrap(&ipd, &pop, &mods, c, parse(arg(6)?)?, parse(arg(7)?)?)?
                    );
                }
                println!("effect {} {}", e.value, e.se)
            }
        }
        _ => return Err("unknown subcommand, see --help".into()),
    }
    Ok(())
}
