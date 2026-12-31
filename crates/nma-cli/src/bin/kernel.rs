use nma_core::{bayes::LogitProfile, network::Pairwise, population::LogisticPopulation};
use std::{
    hint::black_box,
    io::{Read, Write},
    time::Instant,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap();
    let mut size = || args.next().unwrap().parse::<usize>().unwrap();
    let (n, grid, threads) = (size(), size(), size());
    let mut bytes = vec![];
    std::io::stdin().read_to_end(&mut bytes).unwrap();
    let data: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_ne_bytes(*b))
        .collect();
    let (xs, data) = data.split_at(grid);
    let mut profile = None;
    let mut pw = None;
    let mut pop = None;
    match name.as_str() {
        "logit" => {
            let mut arms = vec![];
            for i in 0..n {
                arms.push((data[i] as u32, data[i + n] as u32, data[i + 2 * n]));
            }
            profile = Some(LogitProfile::new(&arms).unwrap());
        }
        "sensitivity" => {
            pw = Some(Pairwise::new((0..n).map(|i| (data[i], data[i + n])).collect()).unwrap())
        }
        "standardize" => pop = Some(LogisticPopulation::new(data.to_vec()).unwrap()),
        _ => panic!("unknown kernel"),
    }
    let mut out = vec![(0., 0.); grid];
    let block = grid.div_ceil(threads);
    for run in 0..12 {
        let (pw, pop, profile) = black_box((&pw, &pop, &profile));
        let start = Instant::now();
        std::thread::scope(|scope| {
            for (chunk, buf) in xs.chunks(block).zip(out.chunks_mut(block)) {
                scope.spawn(move || {
                    if let Some(pw) = pw {
                        pw.sweep(chunk, buf).unwrap();
                    } else if let Some(pop) = pop {
                        pop.sweep(chunk, buf).unwrap();
                    } else {
                        profile.as_ref().unwrap().sweep(chunk, buf).unwrap();
                    }
                });
            }
        });
        black_box(&out);
        let elapsed = start.elapsed().as_secs_f64();
        if run >= 3 {
            let mut buf = std::io::stdout().lock();
            buf.write_all(&elapsed.to_ne_bytes()).unwrap();
            for &(a, b) in &out {
                buf.write_all(&a.to_ne_bytes()).unwrap();
                buf.write_all(&b.to_ne_bytes()).unwrap();
            }
        }
    }
}
