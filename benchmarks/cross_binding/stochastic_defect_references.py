"""Published-reference profiles for transfer metrics and X-outlier filters."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np

CKA_COMMIT = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"
CKA_SHA256 = "de82b8f18d8dac00fb92da0ed6bee43cff177203610ad4d5d681aaeb20b475d9"
CKA_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    f"{CKA_COMMIT}/representation_similarity/Demo.ipynb"
)
R_DRIVER = Path(__file__).with_name("qualification_drivers") / "fast_mcd_reference.R"
ATOL, RTOL = 1e-12, 1e-10


def authors_linear_cka(notebook: Path | None = None):
    """Load the original authors' NumPy notebook cell without modifying it."""
    if notebook is None:
        with urlopen(CKA_URL, timeout=30) as response:
            payload = response.read()
    else:
        payload = notebook.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != CKA_SHA256:
        raise ValueError(f"Unexpected CKA notebook SHA-256: {digest}")
    cells = json.loads(payload)["cells"]
    scope = {}
    code = next(
        "".join(cell["source"])
        for cell in cells
        if cell["cell_type"] == "code"
        and "def feature_space_linear_cka(" in "".join(cell["source"])
    )
    exec(compile(code, CKA_URL, "exec"), scope)  # noqa: S102 (pinned authors notebook)
    return scope["feature_space_linear_cka"], digest


def transfer_cases():
    for seed in (42, 11, 7):
        rng = np.random.default_rng(seed)
        source = rng.normal(size=(10, 2))
        yield seed, source, source[rng.permutation(len(source))]


def transfer_reference(source, target, linear_cka):
    from sklearn.manifold import trustworthiness

    return np.array(
        [trustworthiness(source, target, n_neighbors=2), linear_cka(source, target)]
    )


def mcd_case():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(61, 2))
    data[-12:] += [9, -8]
    starts = np.stack([rng.permutation(len(data)) for _ in range(500)])
    return data, starts


def sklearn_mcd(data, starts):
    """Run MinCovDet with the native elemental starts and two initial C-steps."""
    from sklearn.covariance import MinCovDet, empirical_covariance
    from sklearn.covariance import _robust_covariance as sklearn_mcd_impl

    candidates = sklearn_mcd_impl.select_candidates
    elemental = data[starts[:, : data.shape[1] + 1]]
    estimates = (
        elemental.mean(axis=1),
        np.stack([empirical_covariance(subset) for subset in elemental]),
    )
    h_sets = []

    def recorded_candidates(x, h, n_trials, **kwargs):
        if isinstance(n_trials, int):
            # For supplied estimates sklearn takes one C-step before its loop.
            kwargs["n_iter"] = 1
            for mean, cov in zip(*estimates, strict=True):
                support = sklearn_mcd_impl._c_step(
                    x, h, None, remaining_iterations=0, initial_estimates=(mean, cov)
                )[3]
                h_sets.append(np.flatnonzero(support))
            n_trials = estimates
        return candidates(x, h, n_trials, **kwargs)

    with patch.object(sklearn_mcd_impl, "select_candidates", recorded_candidates):
        fitted = MinCovDet(random_state=0).fit(data)
    return fitted, np.stack(h_sets)


def robustbase_mcd(data, h_sets, rscript):
    """Replay the published first C-step supports with robustbase::covMcd."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        np.savetxt(root / "data.csv", data, delimiter=",")
        np.savetxt(root / "starts.csv", h_sets + 1, delimiter=",", fmt="%d")
        process = subprocess.run(
            [rscript, str(R_DRIVER), str(root)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(process.stdout)


def isolation_case():
    # All rows are sampled, and every valid cut separates the same groups.
    return np.array([[0.0], [0.0], [0.0], [10.0]])


def isolation_reference(data):
    from sklearn.ensemble import IsolationForest

    fitted = IsolationForest(
        n_estimators=16, max_samples=len(data), random_state=42
    ).fit(data)
    return -fitted.score_samples(data)


def lof_case():
    return np.r_[np.zeros(23), 10.0][:, None]


def lof_reference(data):
    from sklearn.neighbors import LocalOutlierFactor

    return -LocalOutlierFactor(n_neighbors=20).fit(data).negative_outlier_factor_


def null_p_values(replicates=400):
    from n4m.roles import Randomization

    rng = np.random.default_rng(20261212)
    values = []
    for seed in range(replicates):
        x = rng.normal(size=(20, 1))
        y = rng.normal(size=20)
        result = (
            Randomization(
                n_components=1, n_permutations=99, randomization_seed=seed, alpha=1.0
            )
            .fit(x, y)
            .fit_result_
        )
        values.append(float(np.asarray(result["p_values"]).item()))
    return np.asarray(values)


def uniform_ks_distance(values):
    from scipy.stats import kstest

    return float(kstest(values, "uniform").statistic)


def score_bracket(method, data, reference, *, draws=None, rows=(0, -1), **params):
    """Check selected published scores through the native binary-mask API."""
    from n4m.roles import XOutlierFilter

    for row in rows:
        value = reference[row]
        tolerance = ATOL + RTOL * abs(value)
        for threshold, expected in (
            (value - tolerance, False),
            (value + tolerance, True),
        ):
            fitted = XOutlierFilter(method=method, threshold=threshold, **params).fit(
                data, draws=draws
            )
            if bool(fitted.get_mask(data)[row]) != expected:
                raise AssertionError(
                    f"{method} row {row} does not bracket {value:.17g}"
                )


def measure_mcd_distances(data, starts, upper=32.0):
    """Read each mask decision boundary to binary64-scale precision."""
    from n4m.roles import XOutlierFilter

    scores = []
    for row in data:
        low, high = 0.0, upper
        for _ in range(46):
            mid = (low + high) / 2
            fitted = XOutlierFilter(method="robust_mahalanobis", threshold=mid).fit(
                data, draws=starts
            )
            if fitted.get_mask(row[None, :])[0]:
                high = mid
            else:
                low = mid
        scores.append((low + high) / 2)
    return np.asarray(scores)


def main():
    import sklearn
    from n4m.domain_adaptation.metrics import transfer_metrics
    from n4m.roles import XOutlierFilter
    from scipy.stats import chi2

    notebook = os.environ.get("N4M_CKA_NOTEBOOK")
    linear_cka, digest = authors_linear_cka(Path(notebook) if notebook else None)
    print(f"scikit-learn={sklearn.__version__}; CKA notebook SHA-256={digest}")
    for seed, source, target in transfer_cases():
        expected = transfer_reference(source, target, linear_cka)
        result = transfer_metrics(source, target, 2, 2, paired=True)
        actual = np.array([result["trustworthiness"], result["cka_similarity"]])
        print(
            f"transfer {seed}: values={actual.tolist()}, abs={abs(actual - expected).tolist()}"
        )
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)

    for method, case, reference, params in (
        ("isolation_forest", isolation_case, isolation_reference, {"n_estimators": 16}),
        ("lof", lof_case, lof_reference, {}),
    ):
        data = case()
        scores = reference(data)
        score_bracket(method, data, scores, **params)
        print(
            f"{method}: reference scores {scores[[0, -1]].tolist()} bracketed at budget"
        )

    data, starts = mcd_case()
    sklearn_mcd_fit, h_sets = sklearn_mcd(data, starts)
    distances = np.sqrt(sklearn_mcd_fit.dist_)
    threshold = np.sqrt(chi2.ppf(0.975, data.shape[1]))
    mask = (
        XOutlierFilter(method="robust_mahalanobis")
        .fit(data, draws=starts)
        .get_mask(data)
    )
    np.testing.assert_array_equal(mask, distances <= threshold)
    native_distances = measure_mcd_distances(data, starts)
    difference = np.abs(native_distances - distances)
    print(
        f"FAST-MCD: {len(mask)} exact mask entries; sklearn score differences "
        f"max abs={max(difference):.12g}, max rel={max(difference / distances):.12g}; "
        f"row 0 native={native_distances[0]:.15g}, sklearn={distances[0]:.15g}"
    )
    rscript = os.environ.get("N4M_REFERENCE_RSCRIPT", "Rscript")
    robust = robustbase_mcd(data, h_sets, rscript)
    for correction in ("corrected", "uncorrected"):
        difference = np.abs(np.asarray(robust[correction]) - native_distances)
        print(
            f"robustbase {robust['version']} {correction}: "
            f"max abs={max(difference):.12g}, max rel={max(difference / native_distances):.12g}"
        )
    ks = uniform_ks_distance(null_p_values())
    print(f"Randomization null KS={ks:.6f}")
    assert ks < 0.1
    return 0 if np.allclose(native_distances, distances, atol=ATOL, rtol=RTOL) else 1


if __name__ == "__main__":
    raise SystemExit(main())
