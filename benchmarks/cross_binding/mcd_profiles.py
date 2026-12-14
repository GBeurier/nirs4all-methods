"""Qualify FAST-MCD corrections and scoring with package-selected raw supports."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ATOL, RTOL = 1e-12, 1e-10
R_DRIVER = Path(__file__).with_name("qualification_drivers") / "mcd_profiles.R"


def cases():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(61, 2))
    data[-12:] += [9, -8]
    yield "s3", data, None, 0.5
    data = rng.normal(size=(70, 3))
    data[-12:] += [6, 8, -9]
    yield "three_features", data, 0.72, 0.875
    yield "small_sample", rng.normal(size=(10, 3)), None, 0.5
    yield (
        "all_reweighted",
        np.array(
            [
                [-1.0, -1.0],
                [-1.0, 1.0],
                [1.0, -1.0],
                [1.0, 1.0],
                [-1.1, -0.8],
                [-0.8, 1.1],
                [1.1, 0.8],
                [0.8, -1.1],
            ]
        ),
        0.875,
        0.875,
    )


def sklearn_reference(data, support_fraction, *, assume_centered=False, starts=None):
    import sklearn
    from scipy.stats import chi2
    from sklearn.covariance import MinCovDet

    def scale(before, after):
        # Both published stages return their covariance, before or after scaling.
        return float(np.vdot(before, after) / np.vdot(before, before))

    class ObservedMinCovDet(MinCovDet):
        def correct_covariance(self, data):
            covariance = super().correct_covariance(data)
            self.raw_factor = scale(self.raw_covariance_, covariance)
            return covariance

        def reweight_covariance(self, data):
            center, covariance, mask = super().reweight_covariance(data)
            self.refit_factor = scale(covariance, self.covariance_)
            return center, covariance, mask

    model = ObservedMinCovDet(
        support_fraction=support_fraction,
        random_state=0,
        assume_centered=assume_centered,
    )
    if starts is None:
        fit = model.fit(data)
    else:
        from benchmarks.cross_binding.stochastic_defect_references import sklearn_mcd

        fit, _ = sklearn_mcd(data, starts, estimator=model)
    threshold = chi2.isf(0.025, data.shape[1])
    return {
        "version": sklearn.__version__,
        "raw_support": np.flatnonzero(fit.raw_support_),
        "raw_scatter": fit.raw_covariance_,
        "correction_factors": [fit.raw_factor, 1, fit.refit_factor, 1],
        "reweight_support": np.flatnonzero(fit.support_),
        "scatter": fit.covariance_,
        "distances": np.sqrt(fit.dist_),
        "mask": fit.dist_ < threshold,
    }


def robustbase_reference(data, alpha, correction, rscript):
    # The package refines these recorded starts through DetMCD. initHsets
    # consumes one-based indices in columns; the R driver transposes the CSV.
    n, p = data.shape
    half = (n + p + 1) // 2
    h = int(2 * half - n + 2 * (n - half) * alpha)
    rng = np.random.default_rng(42)
    starts = np.stack([rng.choice(n, h, replace=False) for _ in range(40)])
    with TemporaryDirectory() as directory:
        root = Path(directory)
        np.savetxt(root / "data.csv", data, delimiter=",")
        np.savetxt(root / "starts.csv", starts + 1, delimiter=",", fmt="%d")
        process = subprocess.run(
            [rscript, str(R_DRIVER), directory, str(alpha), str(correction).upper()],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(process.stdout)


def compare(data, preset, reference, **params):
    from n4m.roles import XOutlierFilter

    # Replay the package's final raw h-subset, before correction or reweighting.
    # No covariance, location, scales or weights are passed to the native fit.
    if preset == "robustbase_0_99" and not params.pop("mcd_finite_sample_correction", True):
        # A preset default cannot be overridden by the catalog default (false).
        params.update(
            mcd_raw_ddof=1,
            mcd_exact_fit_support="subset",
            mcd_correct_trivial_fits=True,
            mcd_raw_consistency="normal",
            mcd_cutoff="strict",
            mcd_reweight_consistency="normal_if_trimmed",
            mcd_max_c_steps=200,
        )
    else:
        params["preset"] = preset
    fit = XOutlierFilter(
        method="robust_mahalanobis",
        mcd_input="raw_support",
        **params,
    ).fit(data, draws=[reference["raw_support"]])
    actual = fit.fit_result_
    actual["mask"] = fit.get_mask(data)
    errors = {}
    for key in (
        "raw_support",
        "raw_scatter",
        "correction_factors",
        "reweight_support",
        "scatter",
        "distances",
        "mask",
    ):
        expected = np.asarray(reference[key])
        values = np.asarray(actual[key])
        if expected.ndim == 1:
            values = values.ravel()
        np.testing.assert_equal(values.shape, expected.shape, err_msg=key)
        if key in {"raw_support", "reweight_support", "mask"}:
            np.testing.assert_array_equal(values, expected, err_msg=key)
            errors[key] = (0.0, 0.0)
        else:
            np.testing.assert_allclose(
                values, expected, atol=ATOL, rtol=RTOL, err_msg=key
            )
            delta = np.abs(values - expected)
            nonzero = expected != 0
            errors[key] = (
                float(delta.max()),
                float((delta[nonzero] / abs(expected[nonzero])).max(initial=0.0)),
            )
    return errors


def main():
    rscript = os.environ.get("N4M_REFERENCE_RSCRIPT", "Rscript")
    for case, data, fraction, alpha in cases():
        sk = sklearn_reference(data, fraction)
        errors = compare(data, "sklearn_1_9", sk, mcd_support_fraction=fraction)
        print(f"{case} sklearn {sk['version']}: {errors}")
        for correction in (False, True):
            rb = robustbase_reference(data, alpha, correction, rscript)
            errors = compare(
                data,
                "robustbase_0_99",
                rb,
                mcd_alpha=alpha,
                mcd_finite_sample_correction=correction,
            )
            print(
                f"{case} robustbase {rb['version']} correction={correction}: {errors}"
            )
    from benchmarks.cross_binding.stochastic_defect_references import mcd_case

    data, starts = mcd_case()
    for case, options in (
        ("s3_recorded_elemental_starts", {"starts": starts}),
        ("assume_centered", {"assume_centered": True}),
    ):
        sk = sklearn_reference(data, None, **options)
        errors = compare(
            data,
            "sklearn_1_9",
            sk,
            mcd_assume_centered=options.get("assume_centered", False),
        )
        print(f"{case} sklearn {sk['version']}: {errors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
