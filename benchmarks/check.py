"""Independent likelihood, score, inverse variance and REML checks."""

import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit

root = Path(__file__).resolve().parents[1]
csv = root / "benchmarks/smoking.csv"


def run(*cmd, stdin=""):
    return subprocess.run(
        cmd, input=stdin, text=True, capture_output=True, check=True, cwd=root
    ).stdout.strip()


y, n, q, c = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=range(1, 5)).T
assert y.size == 26
baseline = np.log(q / (c - q))
v0, v1 = 1 / q + 1 / (c - q), 1 / y + 1 / (n - y)
treated = np.log(y / (n - y))
delta, var = treated - baseline, v0 + v1


def iv(t):
    w = 1 / (var + t)
    d = np.average(delta, weights=w)
    return d, 1 / np.sqrt(w.sum()), w @ ((delta - d) ** 2)


def objective(t):
    return np.log(var + t).sum() + np.log((1 / (var + t)).sum()) + iv(t)[2]


w = 1 / var
Q = iv(0)[2]
dl = max(0, (Q - 25) / (w.sum() - (w @ w) / w.sum()))


def score(t):
    weights = 1 / (var + t)
    return (
        weights.sum()
        - weights @ weights / weights.sum()
        - np.sum((weights * (delta - iv(t)[0])) ** 2)
    )


reml = brentq(score, 0, 10, xtol=1e-15)
assert objective(reml) < objective(0)
fits = {}
cli = "target/release/nma"
for_file = ["--input", str(csv), "--columns", "rownames,qt,tt,qc,tc", "--counts"]
for method, t in [("fixed", 0), ("dl", dl), ("reml", reml)]:
    lines = run(cli, "network", method, *for_file).splitlines()
    out = {a: list(map(float, b)) for a, *b in map(str.split, lines)}
    actual = np.array([out["tau2"][0], *out["effect"][1:], *out["Q"], *out["I2"]])
    expected = np.array([t, *iv(t)[:2], Q, 25, max(0, 1 - 25 / Q)])
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    fits[method] = {
        "max_abs_error": np.max(abs(actual - expected)),
        "tau2": out["tau2"][0],
        "log_or": out["effect"][1],
        "se": out["effect"][2],
        "I2": out["I2"][0],
        "Q": out["Q"][0],
        "df": int(out["Q"][1]),
    }

# Quadrature oracle for one trial, using the CLI's independent normal priors.
trial = f"0 0 {int(q[0])} {int(c[0])} 0 1\n0 1 {int(y[0])} {int(n[0])} 0 1\n"
posterior = run(
    "target/release/nma", "bayes", "logit", "fixed", "10000", "833", "-", stdin=trial
)
draws = np.array([float(line.split()[1]) for line in posterior.splitlines()])
mu = np.linspace(-8, 8, 801)[:, None]
effect = np.linspace(-8, 8, 801)
lp = (
    mu * q[0]
    - c[0] * np.logaddexp(0, mu)
    + (mu + effect) * y[0]
    - n[0] * np.logaddexp(0, mu + effect)
    - 0.5 * ((mu / 5) ** 2 + (effect / 2.5) ** 2)
)
mass = np.exp(lp - lp.max()).sum(axis=0)
mass /= mass.sum()
exact = mass @ effect
sd = np.sqrt(mass @ (effect - exact) ** 2)
np.testing.assert_allclose([draws.mean(), draws.std()], [exact, sd], atol=0.025, rtol=0)

cms = root / "data/cms_hcris_fy2024_sth.csv"
uci = root / "data/diabetes.csv"
manifest = (root / "data/MANIFEST.md").read_text()
inputs = {}
for path in (csv, cms, uci):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows, cols = pd.read_csv(path).shape
    key = str(path.relative_to(root))
    assert f"| {key} | {rows} | {cols} | {digest} |" in manifest
    assert path.stat().st_size <= 3_000_000
    inputs[key] = {"sha256": digest, "rows": rows, "columns": cols}


def stc(path, fields, kind, link="identity"):
    line = run(
        cli,
        "stc",
        "anchored",
        link,
        "0",
        "0",
        "-",
        "--target",
        "self",
        "--input",
        str(path),
        "--columns",
        fields,
        "--se",
        kind,
    )
    return np.array(list(map(float, line.split()[1:])))


hospital = pd.read_csv(cms)
assert hospital.rpt_rec_num.is_unique
np.testing.assert_allclose(
    hospital.ip_days / hospital.discharges, hospital.alos, atol=1e-12, rtol=0
)
X = sm.add_constant(hospital[["beds", "rural", "teaching"]]).to_numpy()
ols = sm.OLS(hospital.alos.to_numpy(), X).fit()
groups = hospital.cluster_id.to_numpy()
fields = "teaching,alos,beds,rural"
transport = {}
for kind in ("hc0", "hc1", "hc2", "hc3", "hac:4", "crv1", "crv2", "crv3"):
    columns = fields + (",cluster_id" if kind.startswith("crv") else "")
    actual = stc(cms, columns, kind)
    if kind in ("crv2", "crv3"):
        # Independent observation-space residual correction for each cluster.
        influence = X @ ols.normalized_cov_params[:, -1]
        contributions = []
        for g in np.unique(groups):
            ids = groups == g
            H = X[ids] @ ols.normalized_cov_params @ X[ids].T
            vals, vecs = np.linalg.eigh(np.eye(ids.sum()) - H)
            power = -0.5 if kind == "crv2" else -1.0
            adjusted = vecs @ (vals**power * (vecs.T @ ols.resid[ids]))
            contributions.append(influence[ids] @ adjusted)
        expected = np.linalg.norm(contributions)
        if kind == "crv3":
            expected *= np.sqrt(1 - 1 / len(contributions))
    elif kind == "crv1":
        expected = ols.get_robustcov_results(cov_type="cluster", groups=groups).bse[-1]
    elif kind.startswith("hac"):
        expected = ols.get_robustcov_results(
            cov_type="HAC", maxlags=4, use_correction=False
        ).bse[-1]
    else:
        expected = ols.get_robustcov_results(cov_type=kind).bse[-1]
    ref = np.array([ols.params[-1], expected])
    np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-10)
    transport[kind] = {
        "effect": actual[0],
        "se": actual[1],
        "max_abs_error": np.max(abs(actual - ref)),
    }

np.testing.assert_allclose(
    stc(cms, fields + ",beds", "hc0"),
    [ols.params[-1], ols.HC0_se[-1]],
    rtol=0,
    atol=1e-10,
)
# Balance the full file to the observed mean bed count of teaching=0 reports.
active = hospital.teaching.to_numpy().astype(bool)
outcome = hospital.alos.to_numpy()
target = hospital.beds[~active].mean()
centered = hospital.beds.to_numpy() - target
tilt = brentq(lambda t: np.exp(t * centered) @ centered, -0.1, 0.1, xtol=1e-16)
weights = np.exp(tilt * centered)
weights /= weights.sum()
contrast = 0.0
psi = np.zeros_like(weights)
for mask, sign in [(active, 1), (~active, -1)]:
    mean = np.average(outcome[mask], weights=weights[mask])
    contrast += sign * mean
    psi[mask] = sign * (outcome[mask] - mean) / weights[mask].sum()
adjustment = (weights * centered) @ psi / ((weights * centered) @ centered)
maic_ref = [
    contrast,
    np.linalg.norm(weights * (psi - adjustment * centered)),
    1 / (weights @ weights),
]
maic_fit = run(
    cli,
    "maic",
    "anchored",
    "identity",
    "0",
    "0",
    str(target),
    "--input",
    str(cms),
    "--columns",
    "teaching,alos,beds",
).splitlines()
observed = np.array([float(v) for row in maic_fit[:2] for v in row.split()[1:]])
np.testing.assert_allclose(observed, maic_ref, rtol=0, atol=1e-10)
maic = {
    "target_beds": target,
    "effect": observed[0],
    "se": observed[1],
    "ess": observed[2],
    "max_abs_error": np.max(abs(observed - maic_ref)),
}
diabetes = pd.read_csv(uci)
assert diabetes.cluster.nunique() == 71518
predictors = ["time_in_hospital", "num_medications", "number_inpatient"]
design = sm.add_constant(diabetes[predictors + ["diabetes_med"]]).to_numpy()
model = sm.Logit(diabetes.readmit_lt30.to_numpy(), design).fit(
    disp=False, cov_type="cluster", cov_kwds={"groups": diabetes.cluster.to_numpy()}
)
offsets = design[:, :-1] @ model.params[:-1]
marginal = 0.0
gradient = np.zeros(design.shape[1])
for arm, sign in [(1, 1), (0, -1)]:
    xx = design.copy()
    xx[:, -1] = arm
    pp = expit(xx @ model.params)
    mean = pp.mean()
    marginal += sign * np.log(mean / (1 - mean))
    gradient += sign * ((pp * (1 - pp)) @ xx) / len(pp) / (mean * (1 - mean))
se = np.sqrt(gradient @ model.cov_params() @ gradient)
result = stc(
    uci,
    "diabetes_med,readmit_lt30," + ",".join(predictors) + ",cluster",
    "crv1",
    "logit",
)
np.testing.assert_allclose(result, [marginal, se], atol=1e-10, rtol=0)
empirical = {
    "smoking": {
        "fits": fits,
        "treated": [int(y.sum()), int(n.sum())],
        "control": [int(q.sum()), int(c.sum())],
    },
    "cms": transport,
    "maic": maic,
    "diabetes": {
        "effect": result[0],
        "se": result[1],
        "max_abs_error": np.max(abs(result - [marginal, se])),
        "events": int(diabetes.readmit_lt30.sum()),
        "clusters": int(diabetes.cluster.nunique()),
        "predictors": ["constant", *predictors, "diabetes_med"],
        "beta": model.params.tolist(),
    },
}


def logit(grid):
    eta = grid[:, None] + baseline
    return np.column_stack(
        (
            (y * eta - n * np.logaddexp(0, eta)).sum(axis=1),
            (y - n * expit(eta)).sum(axis=1),
        )
    )


def sensitivity(grid):
    weights = 1 / (var + grid[:, None])
    total = weights.sum(axis=1)
    return np.column_stack(((weights * delta).sum(axis=1) / total, 1 / np.sqrt(total)))


def standardize(grid):
    out = np.empty((len(grid), 2))
    for i in range(0, len(grid), 8):
        p = expit(grid[i : i + 8, None] + offsets)
        out[i : i + 8, 0] = p.mean(axis=1)
        out[i : i + 8, 1] = (p * (1 - p)).mean(axis=1)
    return out


def measure(kernel, grid):
    for i in range(12):
        start = time.perf_counter_ns()
        outputs = kernel(grid)
        elapsed = (time.perf_counter_ns() - start) * 1e-6
        if i >= 3:
            yield elapsed, outputs


def native(cmd, kernel, grid, arrays):
    stream = np.concatenate([grid, *arrays]).astype("=f8").tobytes()
    args = [*cmd, kernel.__name__, str(len(arrays[0])), str(len(grid)), str(workers)]
    if cmd[0] == rscript:
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
            src.write_bytes(stream)
            subprocess.run([*args, src, dst], check=True, cwd=root)
            raw = dst.read_bytes()
    else:
        raw = subprocess.check_output(args, input=stream, cwd=root)
    runs = np.frombuffer(raw, dtype="=f8").reshape(9, 1 + 2 * len(grid))
    return [(r[0] * 1000, r[1:].reshape(-1, 2)) for r in runs]


workers = min(6, os.cpu_count() or 1)
rscript = shutil.which("Rscript")
mac = platform.system() == "Darwin"
report = {
    "recorded_utc": datetime.now(UTC).isoformat(),
    "host": platform.platform(),
    "cpu": run("sysctl", "-n", "machdep.cpu.brand_string")
    if mac
    else platform.processor() or platform.machine(),
    "logical_cpus": os.cpu_count(),
    "native_workers": workers,
    "rust": run("rustc", "-V"),
    "clang": run("clang", "--version").splitlines()[0],
    "rustflags": os.environ.get("RUSTFLAGS"),
    "clang_flags": ["-O3", sys.argv[1], "-pthread"],
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "pandas": pd.__version__,
    "statsmodels": sm.__version__,
    "R": run(rscript, "--vanilla", "-e", "cat(R.version.string)") if rscript else None,
    "inputs": inputs,
    "empirical": empirical,
    "warmup": 3,
    "measured": 9,
    "absolute_tolerance": 1e-10,
    "python_blas_threads": int(os.environ.get("OPENBLAS_NUM_THREADS", "1")),
    "results": {},
    "parity": {
        "log_or_quadrature": exact,
        "log_or_nuts": draws.mean(),
        "sd_quadrature": sd,
        "sd_nuts": draws.std(),
        "reml_scipy": reml,
    },
}
if mac:
    report.update(
        memory_bytes=int(run("sysctl", "-n", "hw.memsize")),
        physical_cpus=int(run("sysctl", "-n", "hw.physicalcpu")),
    )

labels = ["Rust", "Clang", "Python"] + (["R"] if rscript else [])
headers = [
    "Kernel",
    "Rows",
    "Grid",
    *(x + " ms" for x in labels),
    *("vs " + x for x in labels[1:]),
    *("Max abs Δ vs " + x for x in labels[1:]),
]
table = ["| " + " | ".join(headers) + " |", "|---|" + "---:|" * (len(headers) - 1)]
for kernel, grid, arrays in [
    (logit, np.arange(32768) / 8192 - 2, [y, n, baseline]),
    (sensitivity, np.arange(131072) / 131072, [delta, var]),
    (standardize, np.arange(192) / 48 - 2, [offsets]),
]:
    runs = {
        "rust": native(["target/release/kernel"], kernel, grid, arrays),
        "clang": native(["target/reference"], kernel, grid, arrays),
        "python": list(measure(kernel, grid)),
    }
    if rscript:
        runs["r"] = native(
            [rscript, "--vanilla", "benchmarks/reference.R"], kernel, grid, arrays
        )
    ref = runs["rust"][0][1]
    checksum = np.rint(ref * 1e5).astype(np.int64).sum(axis=0)
    entry = {
        "input_sha256": hashlib.sha256(
            np.concatenate([grid, *arrays]).tobytes()
        ).hexdigest(),
        "rows": len(arrays[0]),
        "grid": len(grid),
        "start": grid[0],
        "step": grid[1] - grid[0],
        "engines": {},
        "speedup": {},
        "max_abs_error": {},
    }
    for name, samples in runs.items():
        assert len(samples) == 9
        ms = [t for t, _ in samples]
        assert min(ms) > 0
        error = max(np.max(np.abs(out - ref)) for _, out in samples)
        assert np.isfinite(error) and error <= 1e-10, (name, error)
        for _, out in samples:
            np.testing.assert_array_equal(
                np.rint(out * 1e5).astype(np.int64).sum(axis=0), checksum
            )
        entry["engines"][name] = {
            "samples_ms": ms,
            "median_ms": statistics.median(ms),
            "mean_outputs": samples[0][1].mean(axis=0).tolist(),
            "checksum_1e5": checksum.tolist(),
            "output_sha256": hashlib.sha256(samples[0][1].tobytes()).hexdigest(),
        }
        if name != "rust":
            entry["speedup"][name] = (
                statistics.median(ms) / entry["engines"]["rust"]["median_ms"]
            )
            entry["max_abs_error"][name] = error
    report["results"][kernel.__name__] = entry
    table.append(
        "| "
        + " | ".join(
            [
                kernel.__name__,
                f"{entry['rows']:,}",
                f"{len(grid):,}",
                *(f"{e['median_ms']:.5f}" for e in entry["engines"].values()),
                *(f"{v:.2f}×" for v in entry["speedup"].values()),
                *(f"{v:.3e}" for v in entry["max_abs_error"].values()),
            ]
        )
        + " |"
    )
print("\n".join(table))
(root / "benchmarks/results.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
)
readme = root / "README.md"
before, rest = readme.read_text().split("<!-- timing -->")
_, after = rest.split("<!-- end timing -->")
readme.write_text(
    before + "<!-- timing -->\n" + "\n".join(table) + "\n<!-- end timing -->" + after
)
