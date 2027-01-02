"""Direct calls to the Python implementations named in the reference model."""

from __future__ import annotations

import math
import os
import platform
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version

import numpy as np
from scipy import interpolate, ndimage, optimize, signal, stats
from sklearn import metrics
from sklearn import preprocessing as pp
from sklearn.cross_decomposition import PLSSVD, PLSCanonical, PLSRegression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import BaggingRegressor
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedShuffleSplit

from benchmarks.campaign import composed
from benchmarks.campaign.large_data.cases import (
    PACKAGES,
    SEARCHES,
    Data,
    _panels,
    options,
    reference_spec,
)
from benchmarks.parity_timing.registry import GprPlsSklearnReference
from parity import synthesis_reference as syn


def package_version(method: str) -> str:
    if PACKAGES[method] == "Python":
        return platform.python_version()
    try:
        return version(PACKAGES[method])
    except PackageNotFoundError:
        return reference_spec(method).get("version", "")


Call = Callable[[], object]


def reference(method: str, data: Data) -> Call:
    from benchmarks.cross_binding import exploration_references as explore

    x, y, *_ = data
    if method == explore.UMAP_ID:
        # Compile the published kernels outside the timing interval.
        explore.embedding(x[: min(48, len(x))], 42, 3)
        return lambda: explore.embedding(x, 42)
    if method == explore.DESCRIPTORS:
        return lambda: explore.descriptors(x, data.axis)
    if method == explore.PAIRED:
        return lambda: explore.summaries(x, y)
    if method == explore.SPREAD:
        return lambda: explore.summaries(x, x, groups=data.groups)
    if ".genomic." in method:
        return _breeding(method, data)
    if method == "diagnostics.model_comparison":
        from parity import model_comparison_reference

        params, _ = options(method, data)
        if params["posthoc"] == "nemenyi":
            import scikit_posthocs  # noqa: F401
        else:
            from statsmodels.stats.multitest import multipletests  # noqa: F401
        return lambda: model_comparison_reference.reference(x, params)
    name = method.rsplit(".", 1)[-1]
    if method in (
        "aom_pop.aom_chain_fixed_fit",
        "aom_pop.aom_chain_scores",
        "aom_pop.aom_chain_sweep",
        "aom_pop.calibration",
        "aom_pop.linear_ridge_grid",
        "aom_pop.ridge_global",
        "diagnostics.preflight_pca",
        "utilities.moments",
    ):
        return composed.profile(method, x, y, 0)[-1]
    if method in (
        "augmentation.noise.detector_noise",
        "preprocessing.signal_conversion.component_mixture",
        "utilities.concentration_sampler",
    ):
        params, _ = options(method, data)
        synthesize = getattr(syn, name)
        return lambda: synthesize(x, params)
    if method == "utilities.target_sampler":
        coefficients = np.ones(x.shape[1])

        def sample():
            clean = (x @ coefficients)[:, None]
            return {"y": clean.copy(), "y_noise_free": clean}

        return sample
    family = method.split(".")[0]
    if family == "preprocessing":
        family = method.split(".")[1]
        if family in (
            "signal_conversion",
            "smoothing",
            "specialized",
            "wavelets",
            "resampling",
            "scaling",
        ):
            return _channels(method, data)
        return _preprocessing(method, data)
    factory = {
        "aom_pop": _aom_pop,
        "augmentation": _augmentation,
        "diagnostics": _diagnostics,
        "filters": _filters_and_scores,
        "model_selection": _filters_and_scores,
        "models": _models,
        "selection": _selection_and_utilities,
        "splitters": _selection_and_utilities,
        "utilities": _selection_and_utilities,
    }[family]
    return factory(method, data)


def _breeding(method: str, data: Data) -> Call:
    from benchmarks.cross_binding.breeding_references import python_stock, relationship

    ref = reference_spec(method)["id"]
    params, kwargs = options(method, data)
    x, y, trials, genotype, _, _ = data
    if ref == "scipy-panel-jaccard":
        from scipy.spatial.distance import jaccard  # noqa: F401

        panels, inputs = _panels(data)

        def stability():
            out = python_stock(ref, params, dict(X=panels, **inputs), {})
            # Recorded Monte Carlo draws include the observation in the tail test.
            null = out["null_means"]
            out["upper_tail"] = (1 + np.count_nonzero(null >= out["mean"] - 1e-12)) / (
                1 + len(null)
            )
            out["excess"] = out["mean"] - null.mean()
            out["inclusion"] = out["inclusion"][:, None]
            out["null_means"] = null[:, None]
            return out

        return stability
    if ref == "scipy-candidate-rank":
        return lambda: python_stock(ref, params, dict(X=x, **kwargs), {})
    if ref == "python-inbred-enumeration":

        def parents():
            families = []
            for start in range(0, len(x), 20):
                rows = slice(start, start + 20)
                factors = {k: v[rows] for k, v in kwargs["factors"].items()}
                families.append(
                    python_stock(ref, params, {"X": x[rows], "factors": factors}, {})
                )
            return {k: np.vstack([f[k] for f in families]) for k in families[0]}

        return parents

    if ref == "numpy-parent-enumeration":
        from benchmarks.cross_binding.breeding_references import parent_enumeration

        def doses():
            families = []
            for start in range(0, len(x), 6):
                rows = slice(start, start + 6)
                factors = {k: v[rows] for k, v in kwargs["factors"].items()}
                families.append(
                    parent_enumeration(
                        params, {"X": x[rows], "factors": factors}, x.mean(0) / 2
                    )
                )
            total = sum(f.pop("log_likelihood") for f in families)[:, None]
            out = {k: np.vstack([f[k] for f in families]) for k in families[0]}
            return out | {"log_likelihood": total}

        return doses

    if ref != "numpy-two-stage-joint":
        raise KeyError(method)

    def joint():
        # Plot-space GLS from breeding_references.dense, with arbitrary trial sizes.
        block, residual = params["stage_variance"]
        blocks = kwargs["factors"]["block"].astype(int)
        ids = blocks * (1 + trials.max()) + trials
        design = np.eye(1 + trials.max())[trials]
        markers = x[np.unique(genotype, return_index=True)[1]]
        kernel = params["variance"][0] * relationship(markers)
        cross = kernel[:, genotype]
        v = cross[genotype] + block * np.equal.outer(ids, ids)
        v[np.diag_indices(len(y))] += residual / kwargs["sample_weight"]
        w = np.linalg.solve(v, np.column_stack((design, cross.T)))
        fixed = w[:, : design.shape[1]]
        cov = np.linalg.inv(design.T @ fixed)
        beta = cov @ (fixed.T @ y)
        h = design - (cross @ fixed)[genotype]
        random = w[:, design.shape[1] :]
        mean = design @ beta + (random.T @ (y - design @ beta))[genotype]
        pev = kernel.diagonal() - np.einsum("ij,ji->i", cross, random)
        pev = pev[genotype] + ((h @ cov) * h).sum(1)
        return mean[:, None], pev[:, None]

    return joint


def _summaries(**signals: np.ndarray) -> dict:
    """Summarize the complete, finite rows generated by the campaign."""
    result = {}
    for key, values in signals.items():
        result[key + "_values"] = values[:, None]
        result[key + "_median"], result[key + "_p95"] = np.quantile(values, [0.5, 0.95])
    return result


def _spectral_noise(x: np.ndarray) -> dict:
    second = np.diff(x, n=2, axis=1)
    scale = 1.4826 / np.sqrt(6)
    sigma = stats.median_abs_deviation(second, axis=1) * scale
    amplitude = np.abs(x).mean(1)
    ratio = amplitude / sigma
    bands = np.abs(x[:, 1:-1].mean(0)) / (
        stats.median_abs_deviation(second, axis=0) * scale
    )
    result = _summaries(
        noise_sigma=sigma,
        signal_mean_abs=amplitude,
        signal_noise_ratio=ratio,
        signal_noise_db=20 * np.log10(ratio),
    )
    snr = amplitude.mean() / result["noise_sigma_median"]
    return dict(
        result,
        global_noise_sigma=result["noise_sigma_median"],
        global_signal_mean_abs=amplitude.mean(),
        global_signal_noise_ratio=snr,
        global_signal_noise_db=20 * np.log10(snr),
        bandwise_min=bands.min(),
        worst_band_index=bands.argmin() + 1,
        bandwise_median=np.median(bands),
    )


def _reference_qc(x: np.ndarray) -> dict:
    ref = x.mean(0)
    gain, offset = np.linalg.lstsq(np.c_[ref, np.ones_like(ref)], x.T, rcond=None)[0]
    cosine = (x @ ref) / (np.linalg.norm(x, axis=1) * np.linalg.norm(ref))
    residual = x - offset[:, None] - gain[:, None] * ref
    return dict(
        reference=ref[None, :],
        **_summaries(
            rms=np.sqrt(((x - ref) ** 2).mean(1)),
            sam=np.arccos(cosine.clip(-1, 1)),
            affine_gain=gain,
            affine_offset=offset,
            affine_abs_offset=np.abs(offset),
            affine_abs_gain_delta=np.abs(gain - 1),
            affine_residual_rms=np.sqrt((residual**2).mean(1)),
        ),
    )


def _events(x: np.ndarray) -> dict:
    counts = composed.events(x, False)
    result = {}
    for name, order in (("jump", 1), ("spike", 2)):
        values = counts[name + "_count_values"][:, 0]
        eligible = x.shape[1] - order
        result.update(
            _summaries(
                **{name + "_count": values, name + "_fraction": values / eligible}
            )
        )
        result["global_" + name + "_count"] = values.sum()
        result["global_" + name + "_eligible"] = eligible * len(x)
        result["global_" + name + "_fraction"] = values.mean() / eligible
    low, high = x.min(), x.max()
    eps = max(1e-12, max(abs(low), abs(high)) * 1e-8)
    occupied = np.count_nonzero((x <= low + eps) | (x >= high - eps))
    return dict(
        result,
        observed_extrema_occupancy_count=occupied,
        observed_extrema_occupancy_fraction=occupied / x.size,
    )


def _diagnostics(method: str, data: Data) -> Call:
    x, y, labels, groups = data.x, data.y, data.labels, data.groups
    n, p = x.shape
    if method == "diagnostics.spectral_events_qc":
        return lambda: _events(x)
    if method == "diagnostics.spectral_population_events_qc":
        return lambda: composed.events(x, True)
    if method == "diagnostics.spectral_noise_proxy":
        return lambda: _spectral_noise(x)
    if method == "diagnostics.spectral_reference_qc":
        return lambda: _reference_qc(x)
    if method == "diagnostics.preflight_noise_proxy":

        def residual():
            h = np.eye(7)[3] - signal.savgol_coeffs(7, 2)
            gain = np.linalg.norm(h)
            squares = signal.convolve2d(x, h[None, :], mode="valid") ** 2
            band = np.full(p, np.nan)
            band[3:-3] = np.sqrt(squares.mean(0)) / gain
            counts = np.zeros(p, dtype=int)
            counts[3:-3] = n
            return {
                "band_noise": band[:, None],
                "band_counts": counts,
                "summary": np.array([[np.sqrt(squares.mean()) / gain, gain]]),
            }

        return residual
    if method == "diagnostics.preflight_snv":

        def bounded():
            z = stats.zscore(x, axis=1)
            u = np.finfo(float).eps / 2
            mean = x.mean(1)
            mad = np.abs(x - mean[:, None]).mean(1)
            bound = (
                3 * u * mad
                + (p * u) ** 2 * np.abs(x).mean(1)
                + 2 * u * u * np.abs(mean)
            ) / x.std(1)
            return {
                "snv": z,
                "error_bounds": (bound + 8 * u * np.abs(z).max(1))[:, None],
            }

        return bounded
    if method == "diagnostics.adjusted_rand_index":
        return lambda: metrics.adjusted_rand_score(labels, groups)
    if method == "diagnostics.classification_metrics":
        return lambda: (
            metrics.precision_recall_fscore_support(y, x[:, 0]),
            metrics.confusion_matrix(y, x[:, 0]),
            metrics.accuracy_score(y, x[:, 0]),
            metrics.matthews_corrcoef(y, x[:, 0]),
        )
    if method == "diagnostics.correlation_test":
        return lambda: stats.pearsonr(
            x[:, 0],
            y,
            method=stats.PermutationMethod(
                n_resamples=19, rng=np.random.default_rng(0)
            ),
        )
    if method in ("diagnostics.explain.linear_shap", "diagnostics.explain.tree_shap"):
        import shap

        if method == "diagnostics.explain.linear_shap":
            coefficients = np.ones(p)

            def linear():
                model = shap.LinearExplainer((coefficients, 0.0), x[:1])
                return model.shap_values(x), model.expected_value, x @ coefficients

            return linear
        from sklearn.tree import DecisionTreeRegressor

        # Build the same fixed threshold, leaf values and covers as TreeEnsemble.
        training = np.zeros((8, p))
        training[4:, 0] = 1
        tree = DecisionTreeRegressor(max_depth=1, random_state=0).fit(
            training, np.repeat([1.0, 3.0], 4)
        )

        def stump():
            model = shap.TreeExplainer(tree)
            return model.shap_values(x), model.expected_value, tree.predict(x)

        return stump
    if method == "diagnostics.explain.model_agnostic":
        import shap

        f = shap.ExactExplainer(lambda z: z[:, 0], x[:2])
        f(x[:1])
        return lambda: f(x)
    if method == "diagnostics.factor_association_exact":
        return lambda: stats.permutation_test(
            (y[labels == 0], y[labels == 1]),
            lambda first, second, axis: (
                stats.f_oneway(first, second, axis=axis).statistic
            ),
            alternative="greater",
            batch=32,
            n_resamples=np.inf,
        )
    if method == "diagnostics.group_means":
        import pandas as pd

        return lambda: pd.DataFrame(x).groupby(groups).agg(["mean", "count"])
    if method == "diagnostics.hdbscan":
        from hdbscan import HDBSCAN

        return lambda: HDBSCAN(
            algorithm="generic", min_samples=5, core_dist_n_jobs=1
        ).fit(x)
    if method == "diagnostics.linear_sum_assignment":
        return lambda: optimize.linear_sum_assignment(x)
    if method == "diagnostics.paired_bootstrap":
        params, _ = options(method, data)
        from parity.paired_bootstrap_reference import reference as bootstrap

        return lambda: bootstrap(x, None, None, params)
    if method == "diagnostics.preflight_repeatability":

        def pooled():
            t = x.reshape(n // 5, 5, p)
            w = t.var(1, ddof=1).mean(0)
            h = 5 * t.mean(1).var(0, ddof=1)
            return {
                "pooled_sd": np.sqrt(w)[:, None],
                "icc": ((h - w) / (h + 4 * w))[:, None],
                "n_complete_groups": np.full(p, n // 5),
                "status": np.zeros(p, dtype=int),
            }

        return pooled
    if method == "diagnostics.preflight_factor_association":
        from scipy.special import gammaln

        def association():
            counts = np.bincount(labels)
            _, target_counts = np.unique(y, return_counts=True)
            bound = gammaln(n + 1) - max(
                gammaln(counts + 1).sum(), gammaln(target_counts + 1).sum()
            )
            f = stats.f_oneway(y[labels == 0], y[labels == 1]).statistic
            return {
                "counts": np.zeros(2, dtype=int),
                "factor_levels": len(counts),
                "target_levels": len(target_counts),
                "log10_permutation_bound": bound / np.log(10),
                "p_value": np.nan,
                "statistic": f,
                "df1": 1,
                "df2": n - 2,
                "effect": f / (f + n - 2),
            }

        return association
    if method == "diagnostics.preflight_qualification":
        from scipy.spatial.distance import cdist

        def nearest():
            distances = cdist(x, x[:4])
            indices = np.argsort(distances, axis=1, kind="stable")[:, :2]
            return indices, np.take_along_axis(distances, indices, axis=1)

        return nearest
    raise KeyError(method)


def _aom_pop(method: str, data: Data) -> Call:
    x, _y, labels, _groups, _axis_nm, _target = data
    n, _p = x.shape
    if method == "aom_pop.aom_pls_da":
        from functools import cache

        from parity import aom_pls_da_reference as aom

        aom.pls_version = cache(aom.pls_version)
        aom.pls_version()
        # The helper starts R in its own work directory for each fit.
        # Measure the SIMPLS body there, after loading pls.
        os.environ["N4M_TIMING_DIR"] = os.getcwd()
        aom.SIMPLS = (
            """
        library(pls)
        folder <- Sys.getenv("N4M_TIMING_DIR")
        cpu <- function() sum(proc.time()[1:2])
        writeLines(paste(Sys.getpid(), cpu()), file.path(folder, "child"))
        started <- cpu()
        """
            + aom.SIMPLS
            + """
        elapsed <- cpu() - started
        writeLines(character(), file.path(folder, "child"))
        cat(elapsed, "\\n", file=file.path(folder, "r_cpu"), append=TRUE)
        """
        )
        folds = np.arange(n) % 5
        return lambda: aom.fit_predict(x, labels, x, folds)
    if method == "aom_pop.aom_ridge_classifier":
        from parity.aom_ridge_classifier_reference import fit_predict

        return lambda: fit_predict(
            x,
            labels,
            x,
            np.arange(n) % 5,
            operators=[("identity",), ("difference",)],
            grid=(-6.0, 6.0, 4),
        )
    if method in ("aom_pop.aom_pls_superblock", "aom_pop.ridge_superblock"):
        from sklearn.model_selection import GridSearchCV, PredefinedSplit

        params, inputs = options(method, data)
        folds = PredefinedSplit(inputs["fold_ids"])

        def superblock():
            derivative = signal.convolve2d(x, [[0.5, 0, -0.5]], mode="same")
            design = np.column_stack([x, derivative])
            if "pls_components" in params:
                estimator = PLSRegression(scale=False)
                grid = {"n_components": params["pls_components"]}
            else:
                estimator = Ridge()
                grid = {"alpha": params["alphas"]}
            return (
                GridSearchCV(
                    estimator, grid, cv=folds, scoring="neg_mean_squared_error"
                )
                .fit(design, data.y)
                .predict(design)
            )

        return superblock
    if method == "aom_pop.linear_stack_compress":
        return lambda: np.vstack([x, [0.5, 0.125]]) @ np.array([0.25, 0.75])
    raise KeyError(method)


def _augmentation(method: str, data: Data) -> Call:
    x, y, _labels, _groups, axis_nm, _target = data
    _n, p = x.shape
    if method == "augmentation.noise.multiplicative_noise":
        from benchmarks.cross_binding.stochastic_augmentation_references import (
            UCHIDA_REV,
            _author_function,
        )

        if not os.getenv("N4M_AUG_REFERENCE_ROOT"):
            raise ValueError(
                "Set N4M_AUG_REFERENCE_ROOT to the local augmentation sources"
            )
        scaling = _author_function(
            "uchidalab/time_series_augmentation",
            UCHIDA_REV,
            "utils/augmentation.py",
            "8049f6301353fa1e33354ef66725cd2eeb6a5ba58bb0cbf8872cab37b459dede",
            "scaling",
            {"np": np},
        )
        return lambda: scaling(x[:, :, None], sigma=0.01)
    if method == "augmentation.random.random_x_op":
        import imgaug.augmenters  # noqa: F401

        from benchmarks.cross_binding.published_spectral_augmentation import (
            random_addition,
        )

        image = x.astype("float32")
        return lambda: random_addition(image, (-0.03, 0.03), 0)
    if method in (
        "augmentation.drift.linear_drift",
        "augmentation.drift.poly_drift",
        "augmentation.scattering.scatter_sim_msc",
    ):
        from chemotools.augmentation import ScatterShift

        order = {
            "augmentation.drift.linear_drift": 1,
            "augmentation.drift.poly_drift": 3,
            "augmentation.scattering.scatter_sim_msc": 0,
        }[method]
        return lambda: ScatterShift(
            order=order,
            additive_scale=0.05,
            multiplicative_scale=0.1
            if method == "augmentation.scattering.scatter_sim_msc"
            else 0.0,
            random_state=0,
        ).fit_transform(x)
    if method == "augmentation.mixup.mixup":
        import keras  # noqa: F401

        from benchmarks.cross_binding.stochastic_augmentation_references import (
            keras_mixup,
        )

        return lambda: keras_mixup(x, y[:, None], 0.2, 0)
    if method in (
        "augmentation.spectral.channel_dropout",
        "augmentation.spectral.gauss_jitter",
    ):
        from benchmarks.cross_binding.published_spectral_augmentation import (
            gaussian_jitter,
            zero_dropout,
        )

        if method == "augmentation.spectral.channel_dropout":
            import albumentations  # noqa: F401

            xx = np.uint8(x * 255)
            return lambda: zero_dropout(xx, 0.05, 0)
        import torchvision.transforms.v2  # noqa: F401

        return lambda: gaussian_jitter(x, (0.5, 1.5), 9, 0)
    if method in (
        "augmentation.wavelength.local_warp",
        "augmentation.wavelength.wavelength_shift",
        "augmentation.wavelength.wavelength_stretch",
    ):
        transform = {
            "augmentation.wavelength.local_warp": syn.warp,
            "augmentation.wavelength.wavelength_shift": syn.shift,
            "augmentation.wavelength.wavelength_stretch": syn.stretch,
        }[method]
        return lambda: transform(
            x, {"shift_mean": 0.0, "shift_std": 0.5, "stretch_std": 0.005}, axis_nm
        )
    if method == "augmentation.scattering.instrument_broaden":
        return lambda: ndimage.gaussian_filter1d(x, 5 / np.sqrt(8 * np.log(2)), axis=1)
    if method == "augmentation.spectral.unsharp_mask":
        from skimage.filters import unsharp_mask

        return lambda: np.array(
            [unsharp_mask(z, 1, 0.3, preserve_range=True) for z in x]
        )
    if method == "augmentation.splines.spline_smoothing":
        return lambda: np.array(
            [interpolate.UnivariateSpline(axis_nm, z, k=3, s=1 / p)(axis_nm) for z in x]
        )
    raise KeyError(method)


def _models(method: str, data: Data) -> Call:
    x, y, labels, _groups, _axis_nm, target = data
    n, p = x.shape
    if method == "models.multiblock.on_pls":
        from benchmarks.cross_binding.model_references.stock_latent import (
            onpls_calibration,
            upstream_onpls,
        )

        estimators, _ = upstream_onpls()

        def joint_scores():
            calibration, scale = onpls_calibration(x)
            blocks = np.split(calibration, [p // 2], axis=1)
            op = estimators.OnPLS(
                pred_comp=np.array([[0, 1], [1, 0]], dtype=np.int32),
                orth_comp=np.ones(2, dtype=np.int32),
                verbose=0,
                eps=1e-14,
                max_iter=1000,
            )
            op.fit([block.copy() for block in blocks])
            # Project with the published weights. predict() regresses one
            # block on the others, a different quantity from its own score.
            return (
                np.column_stack(
                    [
                        (block if wo is None else block - (block @ wo) @ po.T) @ w
                        for block, wo, po, w in zip(
                            blocks, op.Wo, op.Po, op.W, strict=True
                        )
                    ]
                )
                / scale
            )

        return joint_scores
    if method == "models.classification.pls_logistic":

        def classify():
            scores = PLSRegression(2, scale=False).fit_transform(x, labels)[0]
            z = scores / np.linalg.norm(scores, axis=0)
            return (
                LogisticRegression(C=1e4, tol=1e-12, max_iter=500)
                .fit(z, labels)
                .predict(z)
            )

        return classify
    if method in (
        "models.ensembles.bagging_pls",
        "models.ensembles.random_subspace_pls",
    ):
        return lambda: (
            BaggingRegressor(
                PLSRegression(2, scale=False),
                n_estimators=50,
                bootstrap=method == "models.ensembles.bagging_pls",
                max_features=1.0
                if method == "models.ensembles.bagging_pls"
                else int(np.sqrt(p)),
                n_jobs=1,
                random_state=0,
            )
            .fit(x, y)
            .predict(x)
        )
    if method == "models.local.local_ridge":

        def local():
            mean_x, mean_y = x.mean(0), y.mean()
            z = x - mean_x
            kernel = z @ z.T
            cross = (target - mean_x) @ z.T
            out = []
            for q in cross:
                j = np.argsort(np.diag(kernel) - 2 * q, kind="stable")[: min(50, n)]
                out.append(
                    q[j]
                    @ np.linalg.solve(
                        kernel[np.ix_(j, j)] + np.eye(len(j)), y[j] - mean_y
                    )
                    + mean_y
                )
            return out

        return local
    if method == "models.pls.dynamic_pls":
        from trendfitter.models import DiPLS

        def dynamic_pls():
            f = DiPLS(tol=1.0e-12)
            f.fit(x - x.mean(0), y[:, None] - y.mean(), latent_variables=2, s=1)
            return f.predict(target - x.mean(0), y[:, None] - y.mean()) + y.mean()

        return dynamic_pls
    if method == "models.pls.pls_canonical":
        return lambda: PLSCanonical(2).fit(x, y).predict(x)
    if method == "models.pls.pls_svd":
        return lambda: PLSSVD(2).fit(x, y).transform(x)
    if method == "models.regularized.ridge":
        return lambda: Ridge(alpha=1.0).fit(x, y).predict(x)
    if method == "models.regularized.weighted_pls":
        _, inputs = options(method, data)
        from ikpls.sklearn import PLS

        return lambda: (
            PLS(
                n_components=2,
                algorithm=1,
                center_X=True,
                center_Y=True,
                scale_X=True,
                scale_Y=True,
                ddof=1,
            )
            .fit(x, y, sample_weight=inputs["sample_weight"])
            .predict(x)
        )
    if method == "models.specialized.exponential_pls":
        from ikpls.numpy import PLS

        def weighted():
            op = PLS(algorithm=2, ddof=0)
            op.fit(x, y, 2, sample_weight=np.ones(n))
            return op.predict(x, n_components=2)

        return weighted
    if method == "models.specialized.gpr_pls":

        def gp():
            m = GprPlsSklearnReference(2, 1.0, 0.001)
            m.fit(x, y)
            return m.predict(x)

        return gp
    if method == "models.specialized.koopman_pls":
        import pydmd  # noqa: F401

        from parity.koopman_pls_reference import fit_predict

        return lambda: fit_predict(x, y, x, {})
    if method == "models.specialized.tensor_pls":
        from tensorly.regression.cp_plsr import CP_PLSR

        xx = x.reshape(n, 10, p // 10)
        return lambda: CP_PLSR(n_components=2).fit(xx, y[:, None]).predict(xx)
    if method == "models.transfer.di_pls":
        from diPLSlib.models import DIPLS

        return lambda: (
            DIPLS(A=2, l=1.0, rescale="Target")
            .fit(x, y[:, None], xs=x, xt=target)
            .predict(x)
        )
    if method in ("models.transfer.ds", "models.transfer.pds"):
        from chemotools.adaptation import (
            DirectStandardization,
            PiecewiseDirectStandardization,
        )

        def transfer():
            op = (
                DirectStandardization()
                if method == "models.transfer.ds"
                else PiecewiseDirectStandardization(window_length=2, n_components=2)
            )
            return op.fit(x, X_source=target).transform(x)

        return transfer
    raise KeyError(method)


def _channels(method: str, data: Data) -> Call:
    x, axis_nm = data.x, data.axis
    _n, p = x.shape
    if method == "preprocessing.signal_conversion.from_kubelka_munk":
        from pathlib import Path
        from runpy import run_path

        from benchmarks.cross_binding.s17a_published import verified_file

        path = verified_file(
            Path(os.environ["N4M_S17A_COLOR_METRICS"]),
            "855e4dabfab1c401cddfc951ea62780bf4a651021e57f01cc96839d25d325284",
        )
        convert = run_path(str(path))["KS_to_reflectance"]
        return lambda: convert(x)
    if method in (
        "preprocessing.resampling.axis_unit_conversion",
        "preprocessing.signal_conversion.fraction_to_percent",
        "preprocessing.signal_conversion.percent_to_fraction",
    ):
        import astropy.units as u

        if method == "preprocessing.resampling.axis_unit_conversion":
            return lambda: (
                (axis_nm * u.nm).to(1 / u.cm, equivalencies=u.spectral())[::-1],
                x[:, ::-1].copy(),
            )
        if method == "preprocessing.signal_conversion.fraction_to_percent":
            return lambda: (x * u.dimensionless_unscaled).to(u.percent)
        return lambda: (x * u.percent).to(u.dimensionless_unscaled)
    if method == "preprocessing.resampling.crop":
        return lambda: x[:, 1 : p - 1].copy()
    if method == "preprocessing.resampling.kbins_discretizer":
        return lambda: (
            pp.KBinsDiscretizer(n_bins=5, strategy="uniform", encode="ordinal")
            .fit(x)
            .transform(x)
        )
    if method == "preprocessing.resampling.range_discretizer":
        params, _ = options(method, data)
        return lambda: np.digitize(x, params["edges"])
    if method in (
        "preprocessing.resampling.resample_transformer",
        "preprocessing.resampling.resampler",
    ):
        return lambda: interpolate.interp1d(axis_nm, x, axis=1)(
            np.linspace(
                axis_nm[0],
                axis_nm[-1],
                p // 2
                if method == "preprocessing.resampling.resample_transformer"
                else p,
            )
        )
    if method == "preprocessing.scaling.baseline":
        return lambda: pp.StandardScaler(with_std=False).fit(x).transform(x)
    if method == "preprocessing.scaling.block_rms":
        return lambda: x / (np.linalg.norm(x) / np.sqrt(len(x)))
    if method == "preprocessing.scaling.log_transform":
        return lambda: np.log(x + max(0.0, 1.0e-8 - x.min()))
    if method in (
        "preprocessing.scaling.normalize",
        "preprocessing.scaling.simple_scale",
    ):
        return lambda: pp.MinMaxScaler().fit(x).transform(x)
    if method == "preprocessing.scaling.row_l2_normalize":
        return lambda: pp.Normalizer().fit(x).transform(x)
    if method == "preprocessing.scaling.standard_scale":
        return lambda: pp.StandardScaler().fit(x).transform(x)
    if method in (
        "preprocessing.signal_conversion.from_absorbance",
        "preprocessing.signal_conversion.to_absorbance",
    ):
        from chemotools.physics import IntensityConversion

        first, second = "absorbance", "transmittance"
        if method == "preprocessing.signal_conversion.to_absorbance":
            first, second = second, first
        return lambda: IntensityConversion(
            input_unit=first, output_unit=second
        ).fit_transform(x)
    if method == "preprocessing.signal_conversion.reflectance_from_references":
        params, _ = options(method, data)
        from plantcv import plantcv  # noqa: F401

        from benchmarks.cross_binding.s17a_published import plantcv_reference

        return lambda: plantcv_reference(
            x, dict(params, dark_reference=[0.0] * p, as_percent=False)
        )
    if method == "preprocessing.signal_conversion.splice_correction":
        params, _ = options(method, data)
        from specdal.operator import jump_correct  # noqa: F401

        from benchmarks.cross_binding.run_transform_qualification import specdal_jump

        return lambda: specdal_jump(x, axis_nm, params["splices"], 1)
    if method == "preprocessing.signal_conversion.to_atr":
        params, _ = options(method, data)
        import tmm  # noqa: F401

        return lambda: syn.to_atr(x, params, axis_nm)
    if method == "preprocessing.smoothing.gaussian":
        return lambda: ndimage.gaussian_filter1d(x, 1, axis=1)
    if method == "preprocessing.specialized.fck_static":

        def fractional():
            # The required sigmas list holds tap spacing, while sigma
            # controls the Gaussian envelope of the signed power kernel.
            taps = np.arange(-1, 2, dtype=float)
            weights = np.sign(taps) * (np.abs(taps) + 1e-8) ** 0.5
            weights *= np.exp(-0.5 * (taps / 3.0) ** 2)
            weights -= weights.mean()
            weights /= np.abs(weights).sum() + 1e-8
            return ndimage.convolve1d(x, weights, axis=1, mode="nearest")

        return fractional
    if method in (
        "preprocessing.wavelets.haar",
        "preprocessing.wavelets.wavelet",
        "preprocessing.wavelets.wavelet_denoise",
        "preprocessing.wavelets.wavelet_features",
        "preprocessing.wavelets.wavelet_pca",
        "preprocessing.wavelets.wavelet_svd",
    ):
        import pywt

        if method in ("preprocessing.wavelets.haar", "preprocessing.wavelets.wavelet"):
            return lambda: np.concatenate(
                pywt.dwt(x, "haar", mode="periodization"), axis=1
            )
        if method == "preprocessing.wavelets.wavelet_denoise":
            from skimage.restoration import denoise_wavelet

            return lambda: np.array(
                [
                    denoise_wavelet(
                        z,
                        wavelet="db4",
                        wavelet_levels=3,
                        method="VisuShrink",
                        mode="soft",
                    )
                    for z in x
                ]
            )

        def coefficients():
            return pywt.wavedec(
                x,
                "haar",
                "periodization",
                level=3 if method == "preprocessing.wavelets.wavelet_features" else 2,
            )

        if method == "preprocessing.wavelets.wavelet_features":
            return lambda: np.column_stack(
                [
                    v
                    for h in coefficients()
                    for v in (
                        h.mean(1),
                        h.std(1),
                        (h * h).sum(1),
                        stats.entropy(h * h, axis=1),
                    )
                ]
            )

        def projection():
            op = (
                PCA(5, svd_solver="full")
                if method == "preprocessing.wavelets.wavelet_pca"
                else TruncatedSVD(5, algorithm="arpack", random_state=20)
            )
            return op.fit(np.concatenate(coefficients(), axis=1)).transform(
                np.concatenate(coefficients(), axis=1)
            )

        return projection
    raise KeyError(method)


def _filters_and_scores(method: str, data: Data) -> Call:
    x, y, _labels, _groups, _axis_nm, _target = data
    n, p = x.shape
    if method in (
        "filters.composite",
        "filters.high_leverage",
        "filters.spectral_quality",
    ):

        def mask():
            keep = np.ones(n, dtype=bool)
            if method != "filters.spectral_quality":
                u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
                if p >= n:
                    u, s = u[:, :5], s[:5]
                v = (u[:, s > s[0] * max(x.shape) * np.finfo(float).eps] ** 2).sum(1)
                keep &= v <= 2 * v.mean()
            if method != "filters.high_leverage":
                keep &= (
                    (np.nanvar(x, axis=1) > 1.0e-8)
                    & (np.isinf(x).sum(1) == 0)
                    & ((x == 0).mean(1) < 0.5)
                    & (np.isnan(x).mean(1) < 0.1)
                )
            return keep

        return mask
    if method == "filters.correlation":
        return lambda: SelectKBest(f_regression, k=min(5, p)).fit_transform(x, y)
    if method == "filters.variance":
        return lambda: VarianceThreshold().fit_transform(x)
    if method == "filters.y_outlier":
        import pandas as pd
        from feature_engine.outliers import OutlierTrimmer

        return lambda: OutlierTrimmer(
            capping_method="iqr", tail="both", fold=1.5
        ).fit_transform(pd.DataFrame(y))
    if method == "model_selection.fanova":
        import ConfigSpace as cs
        from fanova import fANOVA

        space = cs.ConfigurationSpace()
        space.add_hyperparameters(
            [cs.UniformFloatHyperparameter(f"x{j:03}", 0.0, 1.0) for j in range(p)]
        )

        def importance():
            m = fANOVA(x, y, space, n_trees=12, max_depth=8, seed=42, points_per_tree=n)
            return [m.quantify_importance((j,)) for j in range(p)]

        return importance
    if method == "model_selection.normalize_loss":
        return lambda: np.divide(x, y[:, None])
    if method == "model_selection.relative_gain":
        from statsmodels.stats.meta_analysis import combine_effects

        return lambda: combine_effects(x[:, 0], x[:, 1], method_re="dl")
    raise KeyError(method)


def _preprocessing(method: str, data: Data) -> Call:
    x, y, _labels, groups, _axis_nm, target = data
    _n, p = x.shape
    name = method.rsplit(".", 1)[-1]
    if method == "preprocessing.alignment.dtw_align":
        from dtaidistance import dtw

        return lambda: [
            dtw.warp(row, ref, inner_dist="euclidean", use_c=True)
            for ref in [x.mean(0)]
            for row in x
        ]
    if method == "preprocessing.alignment.xcorr_align":
        return lambda: [
            np.roll(z, 5 - np.argmax(signal.correlate(z, r)[p - 6 : p + 5]))
            for r in [x.mean(0)]
            for z in x
        ]
    if method in (
        "preprocessing.baselines.arpls",
        "preprocessing.baselines.asls",
        "preprocessing.baselines.beads",
        "preprocessing.baselines.iasls",
        "preprocessing.baselines.imodpoly",
        "preprocessing.baselines.snip",
    ):
        from pybaselines import Baseline

        opts = {
            "preprocessing.baselines.arpls": {"lam": 1e5},
            "preprocessing.baselines.asls": {"lam": 1e6},
            "preprocessing.baselines.beads": {"lam_0": 100, "lam_1": 0.5, "lam_2": 0.5},
            "preprocessing.baselines.iasls": {"lam": 1e6, "lam_1": 0.0001},
            "preprocessing.baselines.imodpoly": {"poly_order": 2},
            "preprocessing.baselines.snip": {"max_half_window": 20},
        }[method]

        def baseline():
            f = getattr(Baseline(), name)
            return np.array([z - f(z, **opts)[0] for z in x])

        return baseline
    if method == "preprocessing.baselines.detrend":
        return lambda: signal.detrend(x, axis=1)
    if method in (
        "preprocessing.baselines.saps",
        "preprocessing.scatter.local_centering",
        "preprocessing.transfer.robust_direct_standardization",
        "preprocessing.feature_selection.spectral_encoding",
    ):
        from benchmarks.cross_binding.run_domain_transform_qualification import (
            CenteringReference,
            LocalVarianceReference,
            TransferReference,
        )

        if method == "preprocessing.feature_selection.spectral_encoding":
            return lambda: LocalVarianceReference(64, 4).fit(x).transform(x)
        if method == "preprocessing.scatter.local_centering":
            return lambda: CenteringReference().fit(x, X_target=target).transform(x)
        opts = (
            {"score_weight": 1, "n_components": 5}
            if method == "preprocessing.baselines.saps"
            else {"trim_quantile": 0.9, "max_iter": 3}
        )
        return lambda: TransferReference(**opts).fit(x, X_target=target).transform(x)
    if method == "preprocessing.derivatives.derivate":
        return lambda: np.diff(x, axis=1)
    if method == "preprocessing.derivatives.first_derivative":
        return lambda: np.gradient(x, axis=1, edge_order=2)
    if method == "preprocessing.derivatives.norris_williams":
        from chemotools.derivative import NorrisWilliams

        return lambda: NorrisWilliams(window_length=5, gap_size=5).fit_transform(x)
    if method == "preprocessing.derivatives.savitzky_golay":
        return lambda: signal.savgol_filter(x, 11, 2, mode="mirror")
    if method == "preprocessing.feature_selection.flexible_pca":
        # Match the range finder used on large tall designs. sklearn's
        # auto solver switches to covariance_eigh in this regime.
        opts = {}
        if _n >= p > 64 and _n >= 32768 // p:
            opts = {
                "svd_solver": "randomized",
                "iterated_power": 2,
                "n_oversamples": 8,
                "power_iteration_normalizer": "QR",
            }
        return lambda: PCA(5, random_state=0, **opts).fit(x).transform(x)
    if method == "preprocessing.feature_selection.flexible_svd":
        return lambda: (
            TruncatedSVD(5, algorithm="arpack", random_state=0).fit(x).transform(x)
        )
    if method == "preprocessing.orthogonalization.epo":
        from chemotools.projection import ExternalParameterOrthogonalization

        return lambda: (
            ExternalParameterOrthogonalization(1)
            .fit(x, y, X_external=x, sample_ids=groups)
            .transform(x)
        )
    if method == "preprocessing.orthogonalization.osc":
        from pyopls import OPLS

        return lambda: OPLS(n_components=1).fit(x, y).transform(x)
    if method == "preprocessing.scatter.correlation_weighted_snv":

        def weighted_snv():
            w = np.maximum(np.abs(np.corrcoef(x.T, x.mean(1))[-1, :-1]), 1.0e-12)
            z = x - np.average(x, weights=w, axis=1, keepdims=True)
            return z / np.sqrt(np.average(z * z, weights=w, axis=1, keepdims=True))

        return weighted_snv
    if method == "preprocessing.scatter.vsn":
        from nirapi.preprocessing import VSN

        return lambda: VSN(x)
    if method == "preprocessing.scatter.robust_snv":
        from mioXpektron.normalization import robust_snv_normalization

        return lambda: np.stack(
            [robust_snv_normalization(row, mad_scale=1.4826) for row in x]
        )
    raise KeyError(method)


class _FrogDraws(np.random.RandomState):
    """Supply the role's SplitMix64 draws to the unmodified auswahl search.

    An unchanged proposal skips every PLS fit. The same integer seed with
    NumPy's MT19937 therefore need not measure the same number of fits.
    """

    def __init__(self) -> None:
        super().__init__(0)
        self.state = 0

    def random(self, size=None) -> float:
        if size is not None:
            raise ValueError("Expected one acceptance draw")
        mask = (1 << 64) - 1
        self.state = (self.state + 0x9E3779B97F4A7C15) & mask
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return ((z ^ (z >> 31)) >> 11) * 2.0**-53

    def normal(self, loc=0.0, scale=1.0, size=None) -> float:
        if size is not None:
            raise ValueError("Expected one size proposal")
        radius = math.sqrt(-2 * math.log(max(self.random(), 1e-300)))
        return loc + scale * (radius * math.cos(math.tau * self.random()))

    def choice(self, a, size=None, replace=True, p=None) -> np.ndarray:
        if replace or p is not None or size is None:
            raise ValueError("Expected equal weights without replacement")
        pool = list(range(a)) if np.isscalar(a) else list(a)
        return np.asarray(
            [pool.pop(int(self.random() * len(pool))) for _ in range(size)]
        )


def _selection_and_utilities(method: str, data: Data) -> Call:
    x, y, _labels, _groups, _axis_nm, target = data
    n, p = x.shape
    if method == "selection.interval":
        return lambda: np.concatenate(
            [x[:, j : j + 32] for j in range(0, p, 32)], axis=1
        )
    if method == "selection.randomization":
        return lambda: composed.permutation(
            x, y, 0, n_components=2, n_permutations=200, alpha=0.05
        )
    if method in (
        "selection.cars",
        "selection.irf",
        "selection.random_frog",
        "selection.vissa",
    ):
        from auswahl import CARS, VISSA, IntervalRandomFrog, RandomFrog

        search = SEARCHES[method]

        def select():
            pars = {
                "pls": PLSRegression(2, scale=False, tol=1.0e-12),
                "n_cv_folds": search.get("n_folds", search.get("cv", 3)),
                "n_jobs": 1,
                "random_state": 0,
            }
            if method == "selection.cars":
                op = CARS(
                    n_features_to_select=search["top_k"],
                    n_cars_runs=search["n_cars_runs"],
                    n_sample_runs=search["n_sample_runs"],
                    **pars,
                )
            elif method == "selection.irf":
                op = IntervalRandomFrog(
                    interval_width=10,
                    n_iterations=search["n_iterations"],
                    n_initial_intervals=search["initial_intervals"],
                    **pars,
                )
            elif method == "selection.random_frog":
                pars["random_state"] = _FrogDraws()
                op = RandomFrog(
                    n_features_to_select=search["top_k"],
                    n_iterations=search["n_iterations"],
                    n_initial_features=2,
                    **pars,
                )
            else:
                op = VISSA(
                    n_features_to_select=search["top_k"],
                    n_submodels=search["n_submodels"],
                    max_iter=search["max_iter"],
                    **pars,
                )
            return op.fit(x, y).transform(x)

        return select
    if method in ("selection.variable_select", "selection.vip_spa"):
        from auswahl import VIP, VIP_SPA

        return lambda: (
            (VIP if method == "selection.variable_select" else VIP_SPA)(
                n_features_to_select=3,
                n_cv_folds=3,
                pls=PLSRegression(2, scale=False, tol=1.0e-12),
            )
            .fit(x, y)
            .transform(x)
        )
    if method == "splitters.kbins_stratified":

        def stratify():
            labels = (
                pp.KBinsDiscretizer(5, encode="ordinal", strategy="uniform")
                .fit_transform(y[:, None])
                .ravel()
            )
            return next(
                StratifiedShuffleSplit(
                    n_splits=1, test_size=0.25, random_state=0
                ).split(x, labels)
            )

        return stratify
    if method == "splitters.kmeans":
        from sklearn.cluster import KMeans, kmeans_plusplus
        from sklearn.metrics import pairwise_distances_argmin

        def split():
            k = max(1, n - int(np.ceil(0.25 * n)))
            centers, _ = kmeans_plusplus(x, k, random_state=0, n_local_trials=1)
            model = KMeans(
                k,
                init=centers,
                n_init=1,
                max_iter=100,
                tol=0,
                algorithm="lloyd",
                random_state=0,
            ).fit(x)
            train = np.unique(pairwise_distances_argmin(model.cluster_centers_, x))
            return train, np.setdiff1d(np.arange(n), train, assume_unique=True)

        return split
    if method == "utilities.finite_column_quantiles":

        def quartiles():
            return {
                "quantiles": np.nanquantile(
                    x, [0.25, 0.5, 0.75], axis=0, method="linear"
                ),
                "finite_counts": np.isfinite(x).sum(axis=0),
            }

        return quartiles
    if method == "utilities.ragged_summary":

        def summary():
            segments = np.split(x[:, 0], [n // 4, n // 2])
            return {
                "features": np.array(
                    [
                        [z.mean(), z.std(), z.min(), z.max(), len(z), len(z) - 1, 1]
                        for z in segments
                    ]
                ),
                "presence": np.ones(len(segments), dtype=int),
            }

        return summary
    if method == "utilities.transfer_choice":
        from parity.transfer_choice_reference import choose

        return lambda: choose(x, target, {})
    raise KeyError(method)
