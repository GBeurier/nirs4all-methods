"""Qualify selectors against their published implementations.

Each selector follows the algorithm of the paper its method page cites. Its
primary reference is the authors' code, or the most established package when
there is none; secondary references carry a status (equivalent,
equivalent-on-domain, known-divergence). A reference runs with its random
calls recorded (R: base::sample, stats::runif and stats::rnorm traced;
Octave: path-first shadows of rand, randn, randperm, randi and randsample;
numpy: the numpy.random functions wrapped). The records become the native
`draws` fit input (ABI 2.29), so both run on the same draws; the selected
variables and the exposed criteria must then agree within atol 1e-12 +
rtol 1e-10.

    python -m benchmarks.cross_binding.qualify_selector_published \
        --library build/dev-release/cpp/src/libn4m.so --out <dir>

Requirements (executables from $N4M_RSCRIPT and $N4M_OCTAVE, default Rscript and
octave-cli on PATH): R with plsVarSel 0.10 (pls 2.8-5), GNU Octave with the
statistics package, Python pyswarms 1.3.0 and scikit-learn. The libPLS 1.95
sources are the vendored copy in bindings/octave/libPLS_1.95. The authors'
GA-PLS and VISSA codes carry no redistribution license: download them into
$N4M_SELECTOR_REFERENCES (default ~/.cache/n4m-selector-references):
  genpls/  the files of genpls.zip inside the archive of
           https://ucphchemometrics.com/pls-genetic/ (Leardi GA-PLS)
  vissa_S/ the files of VISSA.rar from
           https://sourceforge.net/projects/multivariate-analysis/files/VISSA/
           (Deng et al. 2014, the version the paper links)
Their SHA-256 are pinned below; a cell whose sources are missing is skipped.

Use --deterministic for the stock-package candidate comparisons on the same
seeded band designs. These fits do not use draw injection.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.execution_host import execution_host

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent / "selector_references"
LIBPLS = REPO / "bindings" / "octave" / "libPLS_1.95"
RSCRIPT = os.environ.get("N4M_RSCRIPT", "Rscript")
OCTAVE = os.environ.get("N4M_OCTAVE", "octave-cli")
ARTIFACT = "selector-published-reference-v1.json"
EXTERNAL = Path(
    os.environ.get(
        "N4M_SELECTOR_REFERENCES", Path.home() / ".cache" / "n4m-selector-references"
    )
)
PINNED = {
    "genpls/gapls.m": "f3ffc0dd0d5bafdef3de06a140edf517d78403746e2973f66690fa64ae440e85",
    "genpls/backw.m": "167158c36eaad9b13345bdf690516d12bb95cee3278912f50acc5c431e06ce98",
    "genpls/plsgacv.m": "f86be230e4760791ce58eacb3b2b0ab360eeb8cd19c1fbcde9ced5e3122053b8",
    "genpls/Update.m": "c0bcda21f8997e35f40e11a2c081f36c435fd8f2829002875731478c2ef080bf",
    "genpls/CHECKTW.M": "0c6fe879966f82a4d78924f0769a26db07bbb305db1b83cc729aa176a4ce8e2a",
    "genpls/CHKSUBS.M": "6ba8d245997dbe1999efdd51d2806d02e4b7e1dfae3a471c6c25fe269b42744f",
    "genpls/Err_ga.m": "e479fcaf792abf3bf77369b39d09780e5f4caf6425fb8656be5995ef0935740d",
    "genpls/Pr_ga.m": "4ebd01bb7b29a57a34b355e2ac0c72f9821c474aedb5de65f5fb6dc8aa1481e6",
    "genpls/Reg_ga.m": "eecc20a355b28957166486c4da70a762aba1e161845bacab03f517dc827b7a8c",
    "genpls/Sc_ga.m": "71b6621e9f554cf58cbc1aa54d0ac685ef1c739be5bf176faecd181d4633606b",
    "vissa_S/vissa.m": "d745ae72fa6aa2c9480906e39f7c409c05188cfabbba644aafdd15b01eb514ce",
    "vissa_S/vissa_round.m": "11e2efc43cf3dc635b79e3a6ff10b76f0eebe47e627facd5880397c7a5690fc3",
    "vissa_S/plscvfold.m": "953991b34c8264074d5ade6018eea3d68f760a2b991f560f224e09e4a9a7d3bf",
    "vissa_S/pls_nipals.m": "ea318782414b43c9143224d32be4bf4e1e4cb7a2bd24eb2b4027dc530c3d20ea",
    "vissa_S/pretreat.m": "3837841fd2d64800b24ccaf1bceeb7fabf863a1a2fb24a256ec15b550c78ecfc",
}


def external_source(name: str) -> str:
    """A pinned external reference file (CR/LF normalised), or SkipCell."""
    import hashlib

    path = EXTERNAL / name
    if not path.exists():
        raise SkipCell(f"{name} not found under {EXTERNAL}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINNED[name]:
        raise RuntimeError(f"{path} does not match its pinned SHA-256")
    return data.decode("latin-1").replace("\r", "")


class SkipCell(Exception):
    """A reference whose sources are not available locally."""


def prepare_gapls(text: str) -> str:
    """gapls.m as a function of (X, y, P) returning per-run traces.

    The fixed constants come from P, the display and figure calls are
    dropped, randomiz is not called (the harness seeds the generator) and the
    final backward step tests evaluat against freqb rather than the literal
    100 (identical at the default freqb = 100). Every data-dependent
    statement is kept.
    """
    lines = text.split("\n")
    start = next(i for i, l in enumerate(lines) if l.strip() == "randomiz")
    out = [
        "function [b,fin,sel,T]=gapls_ref(X,yin,P)",
        "dataset=[X yin(:)];",
        "evaluat=P.n_evaluations;",
    ]
    constants = {
        "aut=": "aut=P.autoscaling;",
        "ng=": "ng=P.n_deletion_groups;",
        "cr=": "cr=P.population_size;",
        "probsel=": "probsel=P.initial_variables_mean/v;",
        "maxvar=": "maxvar=P.max_variables;",
        "probmut=": "probmut=P.mutation_probability;",
        "probcross=": "probcross=P.crossover_probability;",
        "freqb=": "freqb=P.backward_frequency;",
        "runs=": "runs=P.n_runs;",
    }
    drop = (
        "disp(",
        "figure",
        "bar(",
        "set(gca",
        "title(",
        "drawnow",
        "plot(",
        "clc",
        "format compact",
    )
    for line in lines[start + 1 :]:
        code = line.split("%", 1)[0].strip()
        if code.startswith(drop):
            if code.startswith("disp('Stepwise according"):
                out.append("T.freq=sel;")
            continue
        key = next((k for k in constants if code.startswith(k)), None)
        if key is not None and code.endswith(";") and key != "sel=":
            out.append(constants[key])
            continue
        if code.startswith("if floor(evaluat/100)==evaluat/100"):
            out.append("if floor(evaluat/freqb)==evaluat/freqb;")
            continue
        if "plsgacv(dataset(:,1:v),y,aut,ng,15)" in code:
            out += [
                code.replace("ng,15)", "ng,P.max_components)"),
                "T.maxcomp=maxcomp; T.start=start;",
                "T.bestresp=zeros(1,runs); T.bestcomp=zeros(1,runs); T.maxrisp=zeros(1,runs);",
                "T.cc=zeros(1,runs); T.best=zeros(runs,v);",
            ]
            continue
        out.append(line)
        if code == "sel=sel(1:v)+crom(1,:);":
            out += [
                "  T.bestresp(r)=resp(1); T.bestcomp(r)=comp(1); T.maxrisp(r)=maxrisp;",
                "  T.cc(r)=cc; T.best(r,:)=crom(1,:);",
            ]
        if code == "[x,k]=max(fin(2,:));":
            out.append("T.k=k;")
    return "\n".join(out) + "\n"


ATOL, RTOL = 1e-12, 1e-10
# Timed repeats per run (--time-repeats); 0 measures parity only.
TIME_REPEATS = 0
# The recording shadows; a timing run leaves them off the Octave path.
RNG_SHADOWS = ("rand.m", "randn.m", "randi.m", "randperm.m", "randsample.m")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def band_data(seed: int, n: int = 40, p: int = 30, noise: float = 0.1):
    """Three Gaussian bands with random amplitudes; y from two of them."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, p)
    amplitudes = rng.uniform(0, 1, (n, 3))
    bands = np.stack([np.exp(-(((t - c) / 0.08) ** 2)) for c in (0.25, 0.5, 0.75)])
    X = amplitudes @ bands + noise * rng.standard_normal((n, p))
    y = 2 * amplitudes[:, 0] - amplitudes[:, 1] + 0.05 * rng.standard_normal(n)
    return X, y


# --------------------------------------------------------------------------
# Reference runners: each returns {"result": {...}, "records": [arrays]}
# --------------------------------------------------------------------------


def _octave_env() -> dict:
    prefix = str(Path(shutil.which(OCTAVE) or OCTAVE).resolve().parents[1])
    return dict(os.environ, OCTAVE_HOME=prefix, LD_LIBRARY_PATH=f"{prefix}/lib")


def run_plsvarsel(method: str, X, y, params: dict, seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.json", Path(tmp) / "out.json"
        src.write_text(
            json.dumps(
                {
                    "method": method,
                    "X": X.tolist(),
                    "y": y.tolist(),
                    "params": params,
                    "seed": seed,
                    "time_repeats": TIME_REPEATS,
                }
            )
        )
        subprocess.run(
            [RSCRIPT, str(HERE / "record_plsvarsel.R"), str(src), str(dst)],
            check=True,
            capture_output=True,
            text=True,
        )
        out = json.loads(dst.read_text())
    # Every recorded sample() here is sample(n) / sample(1:n): a permutation.
    records = [
        np.asarray(c["value"], float) - 1 for c in out["calls"] if c["kind"] == "sample"
    ]
    if method != "mcuve" and len(records) != len(out["calls"]):
        # mcuve_pls is a secondary on its own stream: its draws are not replayed.
        raise RuntimeError(f"unexpected random calls in plsVarSel {method}")
    return {
        "result": out["result"],
        "records": records,
        "versions": out["versions"],
        "elapsed_ms": list(np.atleast_1d(out.get("elapsed_ms", []))),
    }


def _octave_hook_dir(tmp: Path) -> Path:
    """The recording shadows, with statistics' randsample renamed beside them."""
    hooks = tmp / "hooks"
    shutil.copytree(HERE / "octave", hooks)
    where = (
        subprocess.run(
            [
                OCTAVE,
                "--no-gui",
                "--quiet",
                "--eval",
                "pkg load statistics; disp(which('randsample'))",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=_octave_env(),
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    text = Path(where).read_text()
    (hooks / "randsample_orig.m").write_text(
        text.replace("function y = randsample (", "function y = randsample_orig (", 1)
    )
    return hooks


def run_octave(
    entry: str, method: str, X, y, params: dict, seed: int, paths=(), prepare=None
) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        hooks = _octave_hook_dir(tmp)
        if prepare is not None:
            extra = tmp / "reference"
            extra.mkdir()
            prepare(extra)
            paths = (*paths, extra)
        src, dst = tmp / "in.json", tmp / "out.json"
        src.write_text(
            json.dumps(
                {
                    "method": method,
                    "X": X.tolist(),
                    "y": y.tolist(),
                    "params": params,
                    "seed": seed,
                }
            )
        )
        adds = "".join(f"addpath('{p}');" for p in (LIBPLS, *paths))
        code = (
            f"pkg load statistics; {adds} addpath('{hooks}');{entry}('{src}', '{dst}');"
        )
        subprocess.run(
            [OCTAVE, "--no-gui", "--quiet", "--eval", code],
            check=True,
            capture_output=True,
            text=True,
            env=_octave_env(),
        )
        out = json.loads(dst.read_text())
        if TIME_REPEATS:
            # Same entry and sources without the recording shadows: builtin RNG.
            timing = tmp / "timing"
            shutil.copytree(
                hooks, timing, ignore=shutil.ignore_patterns(*RNG_SHADOWS, "randsample_orig.m")
            )
            request = json.loads(src.read_text())
            src.write_text(json.dumps({**request, "time_repeats": TIME_REPEATS}))
            adds = "".join(f"addpath('{p}');" for p in (LIBPLS, *paths, timing))
            subprocess.run(
                [OCTAVE, "--no-gui", "--quiet", "--eval",
                 f"pkg load statistics; {adds}{entry}('{src}', '{dst}');"],
                check=True,
                capture_output=True,
                text=True,
                env=_octave_env(),
            )
            out["elapsed_ms"] = json.loads(dst.read_text())["elapsed_ms"]
        else:
            out["elapsed_ms"] = []
    records = []
    for call in out["calls"] or []:
        value = np.atleast_1d(np.asarray(call["value"], float))
        # randperm / randsample / randi return 1-based indices.
        records.append(
            value - 1 if call["kind"] in ("randperm", "randsample", "randi") else value
        )
    return {
        "result": out["result"],
        "records": records,
        "versions": {"octave": out.get("octave", "")},
        "rounds": out.get("rounds"),
        "elapsed_ms": list(np.atleast_1d(out["elapsed_ms"])),
    }


def _prepare_gapls(dst: Path) -> None:
    (dst / "gapls_ref.m").write_text(prepare_gapls(external_source("genpls/gapls.m")))
    for name in (
        "backw.m",
        "plsgacv.m",
        "Update.m",
        "CHECKTW.M",
        "CHKSUBS.M",
        "Err_ga.m",
        "Pr_ga.m",
        "Reg_ga.m",
        "Sc_ga.m",
    ):
        (dst / name.lower()).write_text(external_source(f"genpls/{name}"))


def _prepare_vissa(dst: Path) -> None:
    for name in ("vissa.m", "plscvfold.m", "pls_nipals.m", "pretreat.m"):
        (dst / name).write_text(external_source(f"vissa_S/{name}"))
    text = external_source("vissa_S/vissa_round.m")
    (dst / "vissa_round_orig.m").write_text(
        text.replace(
            "function VISSA_round=vissa_round(",
            "function VISSA_round=vissa_round_orig(",
            1,
        )
    )


def run_gapls(X, y, params, seed):
    out = run_octave("run_gapls", "ga", X, y, params, seed, prepare=_prepare_gapls)
    R, T = out["result"], out["result"]["T"]
    fin = np.asarray(R["fin"], float).reshape(4, -1)
    k = int(fin[0, int(T["k"]) - 1])
    out["result"] = {
        "selected": (np.asarray(R["b"], int)[:k] - 1).tolist(),
        "frequency": T["freq"],
        "order": (np.asarray(R["b"], int) - 1).tolist(),
        "fin": fin.reshape(-1).tolist(),
        "bestresp": T["bestresp"],
        "bestcomp": T["bestcomp"],
        "maxrisp": T["maxrisp"],
        "cc": T["cc"],
        "best": np.asarray(T["best"]).reshape(-1).tolist(),
    }
    out["versions"]["source"] = "Leardi gapls.m (genpls.zip), constants as parameters"
    return out


def run_vissa(X, y, params, seed):
    out = run_octave("run_vissa", "vissa", X, y, params, seed, prepare=_prepare_vissa)
    res, rounds = out["result"], out["rounds"]
    rounds = rounds if isinstance(rounds, list) else [rounds]
    means, weights = [], []
    for R in rounds:
        means += np.atleast_1d(np.asarray(R["meanRMSECV"], float)).tolist()
        weights += np.asarray(R["W"], float).reshape(-1).tolist()
    out["result"] = {
        "selected": np.atleast_1d(res["selected"]).tolist(),
        "RMSECV": res["RMSECV"],
        "final": [res["minRMSECV"]],
        "means": means,
    }
    out["versions"]["source"] = "Deng et al. 2014 vissa.m (SourceForge VISSA.rar)"
    return out


def run_scars(X, y, params, seed):
    out = run_octave("run_scars", "scars", X, y, params, seed)
    res = out["result"]
    out["result"] = {
        "selected": np.atleast_1d(res["vsel"]).tolist(),
        "stability": np.asarray(res["stability"]).reshape(-1).tolist(),
        "subsets": np.asarray(res["subsets"]).reshape(-1).tolist(),
        "ratio": res["ratio"],
        "RMSECV": res["RMSECV"],
        "LV": res["LV"],
    }
    out["versions"]["source"] = "paper-derived scars_ref.m on libPLS 1.95"
    return out


@contextlib.contextmanager
def numpy_recorder():
    """Wrap numpy.random's legacy functions; record their return values."""
    calls: list[tuple[str, np.ndarray]] = []
    names = (
        "randint",
        "random_sample",
        "uniform",
        "rand",
        "randn",
        "normal",
        "permutation",
    )
    saved = {name: getattr(np.random, name) for name in names}
    depth = [0]

    def wrap(name, fn):
        def inner(*args, **kwargs):
            depth[0] += 1
            try:
                value = fn(*args, **kwargs)
            finally:
                depth[0] -= 1
            if depth[0] == 0:
                calls.append((name, np.asarray(value, float).reshape(-1)))
            return value

        return inner

    for name, fn in saved.items():
        setattr(np.random, name, wrap(name, fn))
    try:
        yield calls
    finally:
        for name, fn in saved.items():
            setattr(np.random, name, fn)


def contiguous_folds(n: int, k: int) -> np.ndarray:
    """The role layer's fold rule: fold of row i is min(i // max(1, n // k), k - 1)."""
    k = n if k == 0 else k
    size = max(1, n // k)
    return np.minimum(np.arange(n) // size, k - 1)


def pls_cv_rmse(X, y, folds, n_components) -> float:
    """CV RMSE of centred PLS1 (scikit-learn NIPALS, unscaled) over the folds."""
    from sklearn.cross_decomposition import PLSRegression

    pred = np.zeros_like(y, dtype=float)
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        model = PLSRegression(n_components=n_components, scale=False).fit(X[tr], y[tr])
        pred[te] = model.predict(X[te]).reshape(-1)
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def run_pyswarms(X, y, params: dict, seed: int) -> dict:
    """pyswarms.discrete.BinaryPSO, global best (Ring over the whole swarm)."""
    import pyswarms
    import pyswarms.discrete as ps

    folds = contiguous_folds(len(y), params["cv"])
    k = params["n_components"]

    def cost(particles):
        out = np.empty(len(particles))
        for i, mask in enumerate(particles):
            idx = np.flatnonzero(mask)
            out[i] = 1e300 if idx.size < k else pls_cv_rmse(X[:, idx], y, folds, k)
        return out

    np.random.seed(seed)
    vmax = params["v_max"]
    with numpy_recorder() as calls:
        opt = ps.BinaryPSO(
            n_particles=params["n_swarm"],
            dimensions=X.shape[1],
            options={
                "c1": params["c1"],
                "c2": params["c2"],
                "w": params["w"],
                "k": params["n_swarm"],
                "p": 2,
            },
            velocity_clamp=(-vmax, vmax),
        )
        _best_cost, best_pos = opt.optimize(
            cost, iters=params["n_iterations"] + 1, verbose=False
        )
    n, d = params["n_swarm"], X.shape[1]
    # The base and BinaryPSO constructors both reset the swarm: the second
    # create_swarm (randint positions, random_sample velocities) is the one used.
    calls = calls[2:]
    kinds = [c[0] for c in calls]
    # create_swarm: randint (positions), random_sample (velocities); each
    # iteration: uniform r1, uniform r2, random_sample (d values shared by all
    # particles, broadcast to the native per-particle record); the update
    # after the last evaluation is not used.
    expected = ["randint", "random_sample"] + [
        "uniform",
        "uniform",
        "random_sample",
    ] * (params["n_iterations"] + 1)
    if kinds != expected:
        raise RuntimeError(f"unexpected pyswarms random calls: {kinds[:8]}...")
    records = [calls[0][1], calls[1][1]]
    for t in range(params["n_iterations"]):
        r1, r2, u = (calls[2 + 3 * t + j][1] for j in range(3))
        records += [r1, r2, np.tile(u, n)]
    costs = np.asarray(opt.cost_history, float)
    if np.any(costs >= 1e300):
        raise RuntimeError(
            "a pyswarms position fell below n_components (outside the domain)"
        )
    return {
        "result": {
            "selected": np.flatnonzero(best_pos).tolist(),
            "best_rmse": costs.tolist(),
        },
        "records": records,
        "versions": {"pyswarms": pyswarms.__version__},
        "n_particles": n,
        "dimensions": d,
    }


def run_pso_paper(X, y, params: dict, seed: int) -> dict:
    """Paper-derived binary PSO (Kennedy & Eberhart 1997) with the declared repair.

    Synchronous global best, velocities clamped to +-v_max, positions
    [u < sigmoid(v)]; a position with fewer than n_components variables gets
    the missing ones uniformly without replacement among its unselected
    variables. Shared draws come from numpy (seeded).
    """
    rng = np.random.default_rng(seed)
    n, d, k = params["n_swarm"], X.shape[1], params["n_components"]
    w, c1, c2, vmax = params["w"], params["c1"], params["c2"], params["v_max"]
    folds = contiguous_folds(len(y), params["cv"])
    records = []

    def repair(pos):
        for i in range(n):
            zeros = np.flatnonzero(pos[i] == 0)
            missing = k - (d - zeros.size)
            if missing > 0:
                pick = rng.permutation(zeros.size)[:missing]
                records.append(pick.astype(float))
                pos[i, zeros[pick]] = 1

    bits = rng.integers(0, 2, size=(n, d))
    records.append(bits.reshape(-1).astype(float))
    pos = bits.copy()
    repair(pos)
    u = rng.random((n, d))
    records.append(u.reshape(-1))
    vel = 2 * vmax * u - vmax
    pbest, pcost = pos.copy(), np.full(n, np.inf)
    best = []
    for t in range(params["n_iterations"] + 1):
        for i in range(n):
            c = pls_cv_rmse(X[:, np.flatnonzero(pos[i])], y, folds, k)
            if c < pcost[i]:
                pcost[i], pbest[i] = c, pos[i]
        g = int(np.argmin(pcost))
        best.append(pcost[g])
        if t == params["n_iterations"]:
            break
        r1, r2 = rng.random((n, d)), rng.random((n, d))
        records += [r1.reshape(-1), r2.reshape(-1)]
        vel = np.clip(
            w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (pbest[g] - pos), -vmax, vmax
        )
        u = rng.random((n, d))
        records.append(u.reshape(-1))
        pos = (u < 1 / (1 + np.exp(-vel))).astype(int)
        repair(pos)
    return {
        "result": {"selected": np.flatnonzero(pbest[g]).tolist(), "best_rmse": best},
        "records": records,
        "versions": {"numpy": np.__version__},
    }


def run_uve_paper(X, y, params: dict, seed: int, ensembles: int = 0) -> dict:
    """Paper-derived UVE (Centner 1996): jackknife coefficients of PLS on
    [X, noise_scale U(0,1)], stability |mean|/sd, threshold max |noise|.
    With ``ensembles`` > 0 it runs EMCUVE members (Han 2008) and votes."""
    from sklearn.cross_decomposition import PLSRegression

    rng = np.random.default_rng(seed)
    n, p = X.shape
    q = params["noise_features"] or p
    folds = contiguous_folds(n, params["cv"])
    records, members = [], []
    for _ in range(max(1, ensembles)):
        u = rng.random((n, q))
        records.append(u.reshape(-1))
        Z = np.hstack([X, params["noise_scale"] * u])
        coefs = []
        for f in np.unique(folds):
            tr = folds != f
            m = PLSRegression(n_components=params["n_components"], scale=False).fit(
                Z[tr], y[tr]
            )
            coefs.append(np.asarray(m.coef_).reshape(-1))
        coefs = np.asarray(coefs)
        stab = np.abs(coefs.mean(0)) / np.maximum(
            coefs.std(0, ddof=1), np.finfo(float).eps
        )
        thr = stab[p:].max()
        members.append((stab[:p], thr, np.flatnonzero(stab[:p] > thr)))
    if not ensembles:
        stab, thr, sel = members[0]
        order = sorted(sel, key=lambda j: (-stab[j], j))
        return {
            "result": {
                "selected": order,
                "real_stability_scores": stab.tolist(),
                "noise_threshold": [thr],
            },
            "records": records,
            "versions": {"scikit-learn": __import__("sklearn").__version__},
        }
    votes = np.zeros(p)
    for _, _, sel in members:
        votes[sel] += 1
    freq = votes / ensembles
    mean_stab = np.mean([m[0] for m in members], axis=0)
    return {
        "result": {
            "vote_frequencies": freq.tolist(),
            "mean_real_stability_scores": mean_stab.tolist(),
            "noise_thresholds": [m[1] for m in members],
        },
        "records": records,
        "versions": {"scikit-learn": __import__("sklearn").__version__},
    }


# --------------------------------------------------------------------------
# Native side
# --------------------------------------------------------------------------


def fit_selector(role: str, params: dict, X, y, **fit_params):
    from n4m import roles

    options = dict(params)
    if "fold_ids" in options:
        fit_params["fold_ids"] = options.pop("fold_ids")
    return getattr(roles, role)(**options).fit(X, y, **fit_params)


def native_fit(role: str, params: dict, X, y, records):
    model = fit_selector(role, params, X, y, draws=records)
    return np.asarray(model.selected_indices_), model.fit_result_ or {}


def native_timing(role: str, params: dict, X, y) -> list[float]:
    """Milliseconds of TIME_REPEATS native fits with the role's own seeded stream."""
    elapsed = []
    for repeat in range(TIME_REPEATS + 1):
        started = time.perf_counter()
        fit_selector(role, params, X, y)
        if repeat:  # the first fit warms the library up
            elapsed.append(1000 * (time.perf_counter() - started))
    return elapsed


def compare(ref, nat) -> tuple[bool, float]:
    a = np.asarray(ref, float).reshape(-1)
    b = np.asarray(nat, float).reshape(-1)
    if a.shape != b.shape:
        return False, float("inf")
    if a.size == 0:
        return True, 0.0
    diff = np.abs(a - b)
    return bool(np.all(diff <= ATOL + RTOL * np.abs(a))), float(diff.max())


@dataclass
class Case:
    method: str
    reference: str  # reference id
    role: str  # n4m.roles class
    params: dict  # native parameters
    reference_params: dict
    runner: Callable[..., dict]
    traces: list[tuple[str, str]] = field(
        default_factory=list
    )  # (reference key, native key)
    data_seed: int = 0
    shape: tuple[int, int] = (40, 30)
    select_ref: Callable[[dict], list] | None = None
    compare_selection: bool = True
    # False: a secondary run on its own stream, measured against the native
    # output of the primary cell with the same data and native parameters.
    uses_draws: bool = True
    deterministic: bool = False
    reference_id: str | None = None
    project_native: Callable[[dict], dict] | None = None

    @property
    def id(self) -> str:
        return (
            f"{self.method}/{self.reference}/{self.shape[0]}x{self.shape[1]}/{self.data_seed}/"
            + ",".join(
                f"{k}={v}"
                for k, v in sorted(self.reference_params.items())
                if not isinstance(v, list)
            )
        )


def plsvarsel_cases():
    def mk(method, role, params, traces, shapes):
        for i, (n, p) in enumerate(shapes):
            yield Case(
                f"selection.{method}",
                f"plsVarSel::{method}_pls",
                role,
                params,
                params,
                lambda X, y, prm, s, m=method: run_plsvarsel(m, X, y, prm, s),
                traces,
                100 + i,
                (n, p),
            )

    bve = [("test_error", "test_error_by_iteration")]
    yield from mk(
        "bve",
        "BVE",
        {"n_components": 3, "ratio": 0.75, "vip_threshold": 1.0},
        bve,
        [(40, 30), (30, 20)],
    )
    yield from mk(
        "bve",
        "BVE",
        {"n_components": 1, "ratio": 0.6, "vip_threshold": 1.0},
        bve,
        [(30, 20)],
    )
    yield from mk(
        "bve",
        "BVE",
        {"n_components": 5, "ratio": 0.8, "vip_threshold": 0.5},
        bve,
        [(50, 60)],
    )
    yield from mk(
        "bve",
        "BVE",
        {"n_components": 10, "ratio": 0.75, "vip_threshold": 1.0},
        bve,
        [(40, 13)],
    )
    rep = [("probability", "selection_frequency")]
    yield from mk(
        "rep",
        "REP",
        {"n_components": 2, "ratio": 0.7, "vip_threshold": 1.0, "n_repeats": 6},
        rep,
        [(40, 25)],
    )
    yield from mk(
        "rep",
        "REP",
        {"n_components": 4, "ratio": 0.8, "vip_threshold": 0.8, "n_repeats": 3},
        rep,
        [(60, 50)],
    )
    ipw = [("importance", "importance")]
    yield from mk(
        "ipw",
        "IPW",
        {"n_components": 3, "n_iterations": 5, "threshold": 0.05, "scale": False},
        ipw,
        [(30, 20)],
    )
    yield from mk(
        "ipw",
        "IPW",
        {"n_components": 10, "n_iterations": 10, "threshold": 0.01, "scale": True},
        ipw,
        [(60, 80)],
    )
    # IPW.threshold large enough to empty the set: the early stop.
    yield from mk(
        "ipw",
        "IPW",
        {"n_components": 4, "n_iterations": 10, "threshold": 0.4, "scale": True},
        ipw,
        [(30, 20)],
    )
    st = [("press", "cv_press"), ("coef", "coefficients")]
    yield from mk(
        "st",
        "ST",
        {"n_components": 4, "shrink": [0.1, 0.3, 0.5, 0.7], "n_segments": 5},
        st,
        [(40, 30)],
    )
    yield from mk(
        "st",
        "ST",
        {"n_components": 2, "shrink": [0.0, 0.5, 0.95], "n_segments": 10},
        st,
        [(40, 30)],
    )
    yield from mk(
        "st",
        "ST",
        {"n_components": 8, "shrink": [0.2], "n_segments": 3},
        st,
        [(25, 40)],
    )


def libpls_cases():
    pre = ["center", "autoscaling"]
    for i, (prm, shape) in enumerate(
        [
            (
                {
                    "n_components": 3,
                    "n_folds": 5,
                    "pretreatment": 0,
                    "n_runs": 20,
                    "select_lv": 1,
                    "order": 0,
                },
                (40, 30),
            ),
            (
                {
                    "n_components": 5,
                    "n_folds": 4,
                    "pretreatment": 1,
                    "n_runs": 50,
                    "select_lv": 0,
                    "order": 1,
                },
                (50, 60),
            ),
            (
                {
                    "n_components": 2,
                    "n_folds": 10,
                    "pretreatment": 0,
                    "n_runs": 30,
                    "select_lv": 1,
                    "order": 2,
                },
                (30, 100),
            ),
        ]
    ):
        native = {
            "n_components": prm["n_components"],
            "n_folds": prm["n_folds"],
            "pretreatment": pre[prm["pretreatment"]],
            "n_runs": prm["n_runs"],
            "lv_rule": "one_sd" if prm["select_lv"] == 1 else "minimum",
            "cv_order": ["sorted", "random", "original"][prm["order"]],
        }
        yield Case(
            "selection.cars",
            "libPLS 1.95 carspls (primary)",
            "CARS",
            native,
            prm,
            lambda X, y, p, s: run_octave("run_libpls", "cars", X, y, p, s),
            [
                ("W", "coefficients_by_run"),
                ("RMSECV", "rmsecv_by_run"),
                ("ratio", "ratio_by_run"),
            ],
            200 + i,
            shape,
            select_ref=lambda r: r["vsel"],
        )
    for i, (prm, shape) in enumerate(
        [
            (
                {
                    "n_components": 3,
                    "pretreatment": 0,
                    "n_iterations": 200,
                    "initial_size": 2,
                    "top_k": 10,
                },
                (40, 30),
            ),
            (
                {
                    "n_components": 5,
                    "pretreatment": 1,
                    "n_iterations": 300,
                    "initial_size": 6,
                    "top_k": 10,
                },
                (50, 40),
            ),
        ]
    ):
        native = {**prm, "pretreatment": pre[prm["pretreatment"]]}
        yield Case(
            "selection.random_frog",
            "libPLS 1.95 randomfrog_pls (primary)",
            "RandomFrog",
            native,
            prm,
            lambda X, y, p, s: run_octave("run_libpls", "random_frog", X, y, p, s),
            [
                ("probability", "probability"),
                ("RMSEP", "rmsecv_by_iteration"),
                ("nVar", "n_variables_by_iteration"),
                ("Vrank", "variable_rank"),
            ],
            210 + i,
            shape,
            select_ref=lambda r, k=prm["top_k"]: r["Vrank"][:k],
        )


def _abs_desc_nan_last(values) -> list[int]:
    v = np.abs(np.asarray(values, float).ravel())
    key = np.where(np.isnan(v), -np.inf, v)
    # Stable descending order of |RI| (NaN last), the declared top_k rule.
    order = sorted(range(v.size), key=lambda j: (np.isnan(v[j]), -key[j]))
    return [int(j) for j in order]


def mcuve_cases():
    pre = {0: "center", 1: "autoscaling"}
    for i, (prm, shape) in enumerate(
        [
            (
                {"n_components": 2, "pretreatment": 0, "n_runs": 200, "ratio": 0.75, "top_k": 8},
                (40, 30),
            ),
            (
                {"n_components": 4, "pretreatment": 1, "n_runs": 300, "ratio": 0.8, "top_k": 10},
                (50, 40),
            ),
        ]
    ):
        native = {**prm, "pretreatment": pre[prm["pretreatment"]]}
        yield Case(
            "selection.stability",
            "libPLS 1.95 mcuvepls (primary)",
            "Stability",
            native,
            prm,
            lambda X, y, p, s: run_octave("run_mcuve", "mcuve", X, y, p, s),
            [
                ("RI", "reliability_index"),
                ("MEAN", "mean_coefficients"),
                ("SD", "std_coefficients"),
                ("SortedVariable", "sorted_variables"),
            ],
            220 + i,
            shape,
            select_ref=lambda r, k=prm["top_k"]: _abs_desc_nan_last(r["RI"])[:k],
        )


def pso_cases():
    base = {
        "n_components": 2,
        "n_swarm": 8,
        "n_iterations": 8,
        "w": 0.729,
        "c1": 1.494,
        "c2": 1.494,
        "v_max": 4.0,
        "cv": 3,
    }
    for i, shape in enumerate([(40, 30), (36, 24)]):
        yield Case(
            "selection.pso",
            "pyswarms 1.3.0 BinaryPSO (secondary)",
            "PSO",
            base,
            base,
            run_pyswarms,
            [("best_rmse", "best_rmse_by_iteration")],
            300 + i,
            shape,
        )
    # The declared repair only triggers with few variables per position.
    for i, (prm, shape) in enumerate(
        [
            ({**base, "n_components": 4, "v_max": 6.0}, (30, 6)),
            (base, (40, 30)),
        ]
    ):
        yield Case(
            "selection.pso",
            "paper-derived binary PSO (primary)",
            "PSO",
            prm,
            prm,
            run_pso_paper,
            [("best_rmse", "best_rmse_by_iteration")],
            310 + i,
            shape,
        )


def uve_cases():
    for i, (prm, shape) in enumerate(
        [
            (
                {"n_components": 3, "noise_features": 0, "noise_scale": 1e-10, "cv": 0},
                (30, 20),
            ),
            (
                {
                    "n_components": 2,
                    "noise_features": 12,
                    "noise_scale": 1e-10,
                    "cv": 5,
                },
                (40, 30),
            ),
        ]
    ):
        native = {**prm, "min_features": 0}
        yield Case(
            "selection.uve",
            "paper-derived UVE (primary)",
            "UVE",
            native,
            prm,
            run_uve_paper,
            [("real_stability_scores", "real_stability_scores")],
            400 + i,
            shape,
        )
        if i == 0:
            # Secondary on its own R stream, in the scope of this primary cell:
            # plsVarSel mcuve_pls (Monte Carlo resampling, unit-amplitude noise).
            yield Case(
                "selection.uve",
                "plsVarSel::mcuve_pls (secondary)",
                "UVE",
                native,
                {"n_components": prm["n_components"], "n_repeats": 3, "ratio": 0.75},
                lambda X, y, p, s: run_plsvarsel("mcuve", X, y, p, s),
                [],
                400 + i,
                shape,
                uses_draws=False,
            )
    prm = {
        "n_components": 2,
        "noise_features": 0,
        "noise_scale": 1e-10,
        "cv": 3,
        "n_ensembles": 4,
        "vote_threshold": 0.5,
    }
    yield Case(
        "selection.emcuve",
        "paper-derived EMCUVE (primary)",
        "EMCUVE",
        prm,
        prm,
        lambda X, y, p, s: run_uve_paper(X, y, p, s, ensembles=p["n_ensembles"]),
        [
            ("vote_frequencies", "vote_frequencies"),
            ("mean_real_stability_scores", "mean_real_stability_scores"),
        ],
        410,
        (40, 30),
        compare_selection=False,
    )


def published_octave_cases():
    ga = {
        "autoscaling": 2,
        "n_deletion_groups": 5,
        "population_size": 30,
        "initial_variables_mean": 5.0,
        "max_variables": 30,
        "mutation_probability": 0.01,
        "crossover_probability": 0.5,
        "backward_frequency": 100,
        "n_runs": 4,
        "max_components": 15,
        "n_evaluations": 60,
    }
    traces = [
        ("frequency", "selection_frequency"),
        ("order", "variable_order"),
        ("fin", "final_stepwise"),
        ("bestresp", "best_response_by_run"),
        ("bestcomp", "best_components_by_run"),
        ("maxrisp", "max_response_by_run"),
        ("cc", "evaluations_by_run"),
        ("best", "best_chromosome_by_run"),
    ]
    names = ["raw", "center", "autoscaling"]
    for i, (prm, shape) in enumerate(
        [
            (ga, (40, 30)),
            ({**ga, "backward_frequency": 40, "n_evaluations": 150}, (40, 30)),
            ({**ga, "autoscaling": 1, "n_deletion_groups": 4}, (50, 20)),
            (
                {
                    **ga,
                    "autoscaling": 0,
                    "population_size": 10,
                    "max_variables": 8,
                    "mutation_probability": 0.05,
                },
                (35, 25),
            ),
        ]
    ):
        native = {**prm, "autoscaling": names[prm["autoscaling"]]}
        yield Case(
            "selection.ga",
            "Leardi gapls.m (primary)",
            "GA",
            native,
            prm,
            run_gapls,
            traces,
            500 + i,
            shape,
        )
    for i, (prm, shape) in enumerate(
        [
            (
                {
                    "n_components": 10,
                    "n_folds": 5,
                    "pretreatment": 0,
                    "n_submodels": 200,
                    "ratio": 0.05,
                },
                (40, 30),
            ),
            (
                {
                    "n_components": 6,
                    "n_folds": 4,
                    "pretreatment": 1,
                    "n_submodels": 300,
                    "ratio": 0.05,
                },
                (50, 24),
            ),
            (
                {
                    "n_components": 4,
                    "n_folds": 6,
                    "pretreatment": 0,
                    "n_submodels": 250,
                    "ratio": 0.05,
                },
                (36, 20),
            ),
        ]
    ):
        native = {**prm, "pretreatment": ["center", "autoscaling"][prm["pretreatment"]]}
        yield Case(
            "selection.vissa",
            "Deng 2014 vissa.m (primary)",
            "VISSA",
            native,
            prm,
            run_vissa,
            [
                ("RMSECV", "rmsecv_by_round"),
                ("final", "final_rmsecv"),
                ("means", "mean_rmsecv_by_step"),
            ],
            600 + i,
            shape,
        )
    for i, (prm, shape) in enumerate(
        [
            (
                {
                    "n_components": 2,
                    "n_folds": 5,
                    "pretreatment": 0,
                    "n_loops": 20,
                    "n_monte_carlo": 30,
                    "sample_ratio": 0.7,
                    "select_lv": 1,
                    "order": 0,
                },
                (40, 30),
            ),
            (
                {
                    "n_components": 5,
                    "n_folds": 5,
                    "pretreatment": 1,
                    "n_loops": 25,
                    "n_monte_carlo": 40,
                    "sample_ratio": 0.8,
                    "select_lv": 0,
                    "order": 2,
                },
                (50, 40),
            ),
            (
                {
                    "n_components": 3,
                    "n_folds": 4,
                    "pretreatment": 0,
                    "n_loops": 15,
                    "n_monte_carlo": 25,
                    "sample_ratio": 0.6,
                    "select_lv": 1,
                    "order": 1,
                },
                (36, 25),
            ),
        ]
    ):
        native = {k: v for k, v in prm.items() if k not in ("select_lv", "order")}
        native.update(
            pretreatment=["center", "autoscaling"][prm["pretreatment"]],
            lv_rule="one_sd" if prm["select_lv"] == 1 else "minimum",
            cv_order=["sorted", "random", "original"][prm["order"]],
        )
        yield Case(
            "selection.scars",
            "paper-derived scars_ref.m (primary)",
            "SCARS",
            native,
            prm,
            run_scars,
            [
                ("stability", "stability_by_loop"),
                ("subsets", "subset_mask_by_loop"),
                ("ratio", "ratio_by_loop"),
                ("RMSECV", "rmsecv_by_loop"),
                ("LV", "n_components_by_loop"),
            ],
            700 + i,
            shape,
        )


def all_cases():
    yield from plsvarsel_cases()
    yield from published_octave_cases()
    yield from libpls_cases()
    yield from mcuve_cases()
    from benchmarks.cross_binding.selector_references import libpls_iriv

    yield from libpls_iriv.cases(sys.modules[__name__])
    yield from pso_cases()
    yield from uve_cases()


def _values(value) -> list:
    return np.asarray(value, float).reshape(-1).tolist()


def numeric_check(ref, nat) -> dict:
    expected, actual = np.asarray(ref, float).ravel(), np.asarray(nat, float).ravel()
    if expected.shape != actual.shape:
        return {
            "within_tolerance": False,
            "reference_size": expected.size,
            "native_size": actual.size,
            "max_abs_diff": None,
            "max_rel_diff": None,
        }
    difference = np.abs(actual - expected)
    nonzero = expected != 0
    relative = difference[nonzero] / np.abs(expected[nonzero])
    return {
        "within_tolerance": bool(np.all(difference <= ATOL + RTOL * np.abs(expected))),
        "max_abs_diff": float(difference.max(initial=0)),
        "max_rel_diff": float(relative.max(initial=0)),
        "nonzero_diff_at_reference_zero": bool(np.any(difference[~nonzero] != 0)),
    }


def run_case(case: Case) -> dict:
    X, y = band_data(case.data_seed, *case.shape)
    cell = {
        "id": case.id,
        "method": case.method,
        "reference": case.reference,
        "role": case.role,
        "data": {"seed": case.data_seed, "shape": list(case.shape)},
        "parameters": case.params,
        "reference_parameters": case.reference_params,
        "uses_draws": case.uses_draws,
    }
    if case.deterministic:
        cell.update(deterministic=True, reference_id=case.reference_id)
    try:
        ref = case.runner(X, y, case.reference_params, case.data_seed)
        if case.uses_draws or case.deterministic:
            sel, fit = native_fit(case.role, case.params, X, y, ref.get("records"))
            if case.project_native is not None:
                fit = case.project_native(fit)
        reference_ms = list(ref.get("elapsed_ms") or [])
        if TIME_REPEATS and not reference_ms:
            # In-process Python references: time the call itself (the recorded
            # run above was the warm-up).
            for _ in range(TIME_REPEATS):
                started = time.perf_counter()
                case.runner(X, y, case.reference_params, case.data_seed)
                reference_ms.append(1000 * (time.perf_counter() - started))
        native_ms = native_timing(case.role, case.params, X, y) if TIME_REPEATS else []
    except SkipCell as exc:
        return {**cell, "status": "skipped", "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 - any reference or native failure is a failed cell
        return {
            **cell,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}"[-800:],
        }
    contract = reference_model.declaration(case.method).get("selection_outputs", ())
    ranking_field = reference_model.declaration(case.method).get("ranking_field")
    ranked_selection = "ordered_ranking" in contract and ranking_field is None
    expected = [
        int(v) for v in np.atleast_1d(
            case.select_ref(ref["result"]) if case.select_ref else ref["result"].get("selected", [])
        )
    ]
    if not ranked_selection:
        expected.sort()
    outputs = {"reference": {"selected": expected} if case.compare_selection else {}}
    timing = (
        {"repeats": TIME_REPEATS, "native_ms": native_ms, "reference_ms": reference_ms}
        if TIME_REPEATS
        else {}
    )
    if not (case.uses_draws or case.deterministic):
        return {
            **cell,
            "status": "measured",
            "reference_versions": ref.get("versions", {}),
            "outputs": outputs,
            "timing": timing,
        }
    checks = {}
    ok = True
    observed = [int(v) for v in sel]
    if not ranked_selection:
        observed.sort()
    outputs["native"] = {"selected": observed} if case.compare_selection else {}
    if case.compare_selection:
        same = expected == outputs["native"]["selected"]
        checks["selected"] = {"equal": same, "n_selected": len(sel)}
        if ranked_selection:
            checks["ordered_ranking"] = {"equal": same}
        ok &= same
    if ranking_field and not any(native == ranking_field for _, native in case.traces):
        checks["ordered_ranking"] = {"equal": False, "reason": f"Missing {ranking_field} trace"}
        ok = False
    for ref_key, nat_key in case.traces:
        native_value = fit.get(nat_key, [])
        if nat_key == ranking_field:
            equal = np.array_equal(
                np.asarray(ref["result"][ref_key]).ravel(), np.asarray(native_value).ravel()
            )
            checks["ordered_ranking"] = {"equal": equal, "field": nat_key}
            checks[nat_key] = {"within_tolerance": equal, "max_abs_diff": 0.0 if equal else None}
        elif case.deterministic:
            checks[nat_key] = numeric_check(ref["result"][ref_key], native_value)
        else:
            good, worst = compare(ref["result"][ref_key], native_value)
            checks[nat_key] = {"within_tolerance": good, "max_abs_diff": worst}
        outputs["reference"][nat_key] = _values(ref["result"][ref_key])
        outputs["native"][nat_key] = _values(native_value)
        ok &= checks[nat_key]["within_tolerance"]
    scalars = {
        k: float(np.asarray(fit[k]).reshape(-1)[0]) for k in ("n_repairs",) if k in fit
    }
    return {
        **cell,
        "status": "pass" if ok else "fail",
        "n_draw_records": len(ref.get("records", ())),
        "reference_versions": ref.get("versions", {}),
        "checks": checks,
        "native_scalars": scalars,
        "outputs": outputs,
        "timing": timing,
        **({"reference_details": ref["details"]} if ref.get("details") else {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--only", default="", help="comma-separated method ids")
    parser.add_argument(
        "--time-repeats",
        type=int,
        default=0,
        help="timed repeats of the native fit (own seed) and of each reference (unrecorded)",
    )
    args = parser.parse_args()
    global TIME_REPEATS
    TIME_REPEATS = args.time_repeats
    os.environ["N4M_LIB_PATH"] = str(args.library.resolve())
    sys.path.insert(0, str(REPO / "bindings" / "python" / "src"))
    only = {m for m in args.only.split(",") if m}
    if args.deterministic:
        from benchmarks.cross_binding.selector_references import (
            deterministic,
            itoolbox,
            libpls_irf,
            plsvarsel_selectors,
            spa,
        )

        lane = sys.modules[__name__]
        selected_cases = [
            *deterministic.cases(lane),
            *itoolbox.cases(lane),
            *libpls_irf.cases(lane),
            *plsvarsel_selectors.cases(lane),
            *spa.cases(lane),
        ]
    else:
        selected_cases = all_cases()
    cells = [run_case(c) for c in selected_cases if not only or c.method in only]
    for cell in cells:
        worst = max(
            (v.get("max_abs_diff") or 0.0 for v in cell.get("checks", {}).values()),
            default=0.0,
        )
        print(
            f"{cell['status']:5s} {cell['id']}  max|diff|={worst:.2e} {cell.get('error', '')}"
        )
    revision = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    artifact = {
        "schema_version": 1,
        "profile": "selector-published-reference-v1",
        "source_revision": revision,
        "library": str(args.library.resolve()),
        "native_version": __import__("n4m").version(),
        "host": execution_host(),
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "time_repeats": TIME_REPEATS,
        "cells": cells,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ARTIFACT).write_text(
        json.dumps(artifact, indent=2, allow_nan=False) + "\n"
    )
    print(args.out / ARTIFACT)
    return int(any(c["status"] not in ("pass", "skipped", "measured") for c in cells))


if __name__ == "__main__":
    raise SystemExit(main())
