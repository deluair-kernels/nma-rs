"""Independent likelihood, score, inverse variance and REML checks."""
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize_scalar
from scipy.special import expit

root = Path(__file__).resolve().parents[1]
csv = root / "benchmarks/smoking.csv"


def run(*cmd, stdin=""):
    return subprocess.run(cmd, input=stdin, text=True, capture_output=True,
                          check=True, cwd=root).stdout.strip()


y, n, q, c = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=range(1, 5)).T
assert y.size == 26
baseline = np.log(q / (c - q))
v0, v1 = 1/q + 1/(c-q), 1/y + 1/(n-y)
treated = np.log(y/(n-y))
data = "".join(f"{i} 0 {a} {b}\n{i} 1 {d} {e}\n"
               for i, (a, b, d, e) in enumerate(zip(baseline, v0, treated, v1)))
delta, var = treated - baseline, v0 + v1


def iv(t):
    w = 1 / (var + t)
    d = np.average(delta, weights=w)
    return d, 1/np.sqrt(w.sum()), w @ ((delta-d)**2)


def objective(t):
    return np.log(var+t).sum() + np.log((1/(var+t)).sum()) + iv(t)[2]


w = 1/var
Q = iv(0)[2]
dl = max(0, (Q-25)/(w.sum() - (w @ w)/w.sum()))
reml = minimize_scalar(objective, bounds=(0, 10), method="bounded",
                       options={"xatol": 1e-13}).x
if objective(0) <= objective(reml):
    reml = 0.
for method, t in [("fixed", 0), ("dl", dl), ("reml", reml)]:
    lines = run("target/release/nma", "network", method, stdin=data).splitlines()
    out = {a: list(map(float, b)) for a, *b in map(str.split, lines)}
    np.testing.assert_allclose([out["tau2"][0], *out["effect"][1:], *out["Q"]],
                               [t, *iv(t)[:2], Q, 25], atol=1e-7, rtol=1e-8)

# Quadrature oracle for one trial, using the CLI's independent normal priors.
trial = f"0 0 {int(q[0])} {int(c[0])} 0 1\n0 1 {int(y[0])} {int(n[0])} 0 1\n"
posterior = run("target/release/nma", "bayes", "logit", "fixed", "10000",
                "833", "-", stdin=trial)
draws = np.array([float(line.split()[1]) for line in posterior.splitlines()])
mu = np.linspace(-8, 8, 801)[:, None]
effect = np.linspace(-8, 8, 801)
lp = (mu*q[0] - c[0]*np.logaddexp(0, mu) + (mu+effect)*y[0]
      - n[0]*np.logaddexp(0, mu+effect) - 0.5*((mu/5)**2 + (effect/2.5)**2))
mass = np.exp(lp-lp.max()).sum(axis=0)
mass /= mass.sum()
exact = mass @ effect
sd = np.sqrt(mass @ (effect-exact)**2)
np.testing.assert_allclose([draws.mean(), draws.std()], [exact, sd], atol=0.025, rtol=0)

theta = (np.arange(16384)[:, None]-8192)/4096.


tau_grid = np.arange(16384)[:, None]/16384.


def logit():
    eta = theta + baseline
    return ((y*eta-n*np.logaddexp(0, eta)).sum(axis=1),
            (y-n*expit(eta)).sum(axis=1))


def sensitivity():
    weights = 1 / (var + tau_grid)
    total = weights.sum(axis=1)
    return (weights * delta).sum(axis=1)/total, 1/np.sqrt(total)


def measure(kernel):
    for i in range(12):
        start = time.perf_counter()
        a, b = kernel()
        duration = time.perf_counter() - start
        if i >= 3:
            yield (duration, a.sum(), b.sum(), int(np.rint(a*1e6).sum()),
                   int(np.rint(b*1e6).sum()))


def native(cmd):
    rows = [list(map(float, line.split())) for line in
            run(cmd, stdin=csv.read_text()).splitlines()]
    assert len(rows) == 18
    return rows


rust, clang = native("target/release/kernel"), native("target/reference")
report = dict(host=platform.platform(), cpu=run("sysctl", "-n", "machdep.cpu.brand_string")
              if platform.system() == "Darwin" else platform.processor() or platform.machine(),
              rust=run("rustc", "-V"), clang=run("clang", "--version").splitlines()[0],
              python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
              trials=26, grid=16384, warmup=3, measured=9, results={},
              parity=dict(Q=Q, DL=dl, REML=reml, log_or_quadrature=exact, log_or_nuts=draws.mean()))
table = ["| Kernel | Rust ms | Clang ms | SciPy ms | vs Clang | vs SciPy |",
         "|---|---:|---:|---:|---:|---:|"]
for i, kernel in enumerate([logit, sensitivity]):
    runs = {"rust": rust[i*9:i*9+9], "clang": clang[i*9:i*9+9],
            "scipy": list(measure(kernel))}
    ref = runs["scipy"][0]
    results = {}
    for name, rows in runs.items():
        assert len(rows) == 9
        for t, a, b, ca, cb in rows:
            assert t > 0
            np.testing.assert_allclose([a, b], ref[1:3], rtol=2e-12, atol=1e-9)
            assert (ca, cb) == ref[3:], (name, ca, cb, ref)
        times = [1000*r[0] for r in rows]
        results[name] = dict(median_ms=statistics.median(times), samples_ms=times,
                             raw_totals=list(rows[0][1:3]), checksum_micro=ref[3:])
    r, c_ms, py = [row["median_ms"] for row in results.values()]
    results.update(vs_clang=c_ms/r, vs_scipy=py/r)
    report["results"][kernel.__name__] = results
    table.append(f"| {kernel.__name__} | {r:.4f} | {c_ms:.4f} | {py:.4f} | "
                 f"{c_ms/r:.2f}× | {py/r:.2f}× |")
(root/"benchmarks/results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
print("\n".join(table))
readme = root/"README.md"
before, rest = readme.read_text().split("<!-- timing -->")
_, after = rest.split("<!-- end timing -->")
readme.write_text(before+"<!-- timing -->\n"+"\n".join(table)+"\n<!-- end timing -->"+after)
