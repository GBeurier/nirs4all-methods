"""Small, named stock compositions on latent reflectance and derived responses."""

from __future__ import annotations

import numpy as np
from scipy import signal, stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_predict

from benchmarks.cross_binding.sdk_diagnostic_supplements import (
    linear_ridge_grid_reference,
)
from benchmarks.cross_binding.stochastic_splitter_references import kbins_stratified
from benchmarks.parity_timing.registry import GprPlsSklearnReference


def orient(values):
    """Use one column sign per SVD component, preserving relative sample signs."""
    a = np.asarray(values)
    return a * np.sign(a[np.argmax(abs(a), axis=0), np.arange(a.shape[1])])


def score_candidates(x, y, folds, penalties):
    view = signal.convolve2d(x, [[0.5, 0, -0.5]], mode="same")
    splits = [
        (np.flatnonzero(folds != f), np.flatnonzero(folds == f))
        for f in np.unique(folds)
    ]
    scores = []
    for chain, data in enumerate((x, view)):
        for alpha in penalties:
            pred = cross_val_predict(Ridge(alpha=alpha), data, y, cv=splits)
            scores.append(
                [
                    len(scores),
                    chain,
                    0,
                    alpha,
                    np.sqrt(np.mean((pred.reshape(y.shape) - y) ** 2)),
                ]
            )
    return np.array(scores)


def events(x, population):
    out = {}
    for order, label in ((1, "jump"), (2, "spike")):
        d = np.diff(x, n=order, axis=1)
        axis = 0 if population else 1
        center = np.median(d, axis=axis, keepdims=True)
        scale = stats.median_abs_deviation(d, axis=axis) * 1.4826
        if population:
            scale = np.maximum(scale, np.median(scale))
        else:
            scale = scale[:, None]
        out[label + "_count_values"] = (
            (abs(d - center) > 8 * scale).sum(axis=1, keepdims=True).astype(float)
        )
    return out


def association(y):
    def statistic(a, b):
        return stats.f_oneway(a, b).statistic

    result = stats.permutation_test(
        (y[::2], y[1::2]), statistic, alternative="greater", n_resamples=np.inf
    )
    return dict(
        p_value=float(result.pvalue), arrangements=float(result.null_distribution.size)
    )


def permutation(x, y, seed, *, n_components=1, n_permutations=19, alpha=0.1):
    """Supply the public seeded permutation stream to SciPy's Monte Carlo test."""

    def permutations(size):
        count, n = size
        orders = np.tile(np.arange(n), (count, 1))
        mask = (1 << 64) - 1
        state = seed
        for row in orders:
            for i in range(n - 1, 0, -1):
                state = (state + 0x9E3779B97F4A7C15) & mask
                v = state
                v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & mask
                v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
                j = (v ^ (v >> 31)) % (i + 1)
                row[i], row[j] = row[j], row[i]
        return orders

    # monte_carlo_test assumes one null distribution. Give each wavelength
    # its own coefficient distribution over the same ordered response draws.
    orders = np.vstack([np.arange(len(x)), permutations((n_permutations, len(x)))])
    scores = np.stack(
        [
            abs(
                PLSRegression(n_components=n_components, scale=False)
                .fit(x, y[index])
                .coef_.ravel()
            )
            for index in orders
        ]
    )

    def test(column):
        def replay(size):
            return column[1:].reshape(size)

        return stats.monte_carlo_test(
            column[:1], replay, np.mean, alternative="greater", n_resamples=n_permutations
        ).pvalue

    p = np.array([test(column) for column in scores.T])
    return dict(selected_indices=np.flatnonzero(p <= alpha))


def calibration(x, y, folds, alphas):
    """Select the raw one-stage branch by fold-mean RMSE on the strict ten views."""
    from sklearn.model_selection import GridSearchCV, PredefinedSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    def transform(x, kind):
        if kind == "identity":
            return x
        if isinstance(kind, str) and kind.startswith("detrend"):
            t = np.linspace(-1, 1, x.shape[1])
            return x - np.polynomial.polynomial.polyval(
                t, np.polynomial.polynomial.polyfit(t, x.T, int(kind[-1]))
            )
        if isinstance(kind, str) and kind.startswith("gauss"):
            sigma = int(kind[-1])
            kernel = stats.norm.pdf(np.arange(-4 * sigma, 4 * sigma + 1), scale=sigma)
        else:
            kernel = signal.savgol_coeffs(*kind)
        return signal.convolve2d(x, kernel[None, :], mode="same")

    views = [
        "identity",
        (11, 2, 0),
        (21, 3, 0),
        (11, 2, 1),
        (21, 3, 1),
        (11, 2, 2),
        "detrend1",
        "detrend2",
        "gauss1",
        "gauss2",
    ]
    pipe = Pipeline(
        [("view", FunctionTransformer(transform)), ("ridge", Ridge(solver="svd"))]
    )
    grid = {"view__kw_args": [{"kind": k} for k in views], "ridge__alpha": alphas}
    stock = GridSearchCV(
        pipe,
        grid,
        cv=PredefinedSplit(folds),
        scoring="neg_root_mean_squared_error",
        error_score="raise",
    )
    return dict(predict=stock.fit(x, y).predict(x).reshape(len(x), 1))


def profile(method, x, y, seed):
    name = method.rsplit(".", 1)[-1]
    n = len(x)
    y = y.reshape(n, 1)
    if name in ("spectral_events_qc", "spectral_population_events_qc"):
        x = x.copy()
        x[0, 14] += 0.8
        return (
            x,
            {},
            {},
            "procedure",
            lambda: events(x, name == "spectral_population_events_qc"),
        )
    if name == "spectral_noise_proxy":

        def noise():
            sigma = (
                stats.median_abs_deviation(np.diff(x, n=2, axis=1), axis=1)
                * 1.4826
                / np.sqrt(6)
            )
            return dict(
                global_noise_sigma=np.median(sigma),
                global_signal_mean_abs=np.mean(abs(x)),
            )

        return x, {}, {}, "procedure", noise
    if name == "spectral_reference_qc":

        def affine():
            reference = x.mean(axis=0)
            gain, offset = np.linalg.lstsq(
                np.c_[reference, np.ones(x.shape[1])], x.T, rcond=None
            )[0]
            return dict(
                affine_gain_values=gain[:, None], affine_offset_values=offset[:, None]
            )

        return x, {}, {}, "procedure", affine
    if name == "preflight_snv":
        return x, {}, {}, "procedure", lambda: dict(snv=stats.zscore(x, axis=1))
    if name == "preflight_noise_proxy":

        def residual():
            h = np.eye(7)[3] - signal.savgol_coeffs(7, 2)
            rms = np.sqrt(np.mean(signal.convolve2d(x, h[None, :], mode="valid") ** 2))
            gain = np.linalg.norm(h)
            return dict(summary=np.array([[rms / gain, gain]]))

        return x, dict(window_length=7, polyorder=2), {}, "procedure", residual
    if name == "preflight_repeatability":

        def pooled():
            cube = x.reshape(n // 3, 3, -1)
            w = cube.var(axis=1, ddof=1).mean(0)
            b = 3 * cube.mean(1).var(0, ddof=1)
            return dict(
                pooled_sd=np.sqrt(w)[:, None], icc=((b - w) / (b + 2 * w))[:, None]
            )

        return x, {}, dict(groups=np.arange(n) // 3), "procedure", pooled
    if name in ("preflight_pca", "preflight_qualification"):
        return (
            x,
            {},
            {},
            "procedure",
            lambda: dict(
                eigenvalues=PCA(n_components=2, svd_solver="full")
                .fit(x)
                .explained_variance_.reshape(-1, 1)
            ),
        )
    if name in ("factor_association_exact", "preflight_factor_association"):
        y = y[:10, 0]
        fn = (
            (lambda: association(y))
            if name == "factor_association_exact"
            else (lambda: dict(statistic=stats.f_oneway(y[::2], y[1::2]).statistic))
        )
        return x[:10], {}, dict(y=y, labels=np.arange(10) % 2), "procedure", fn
    if name == "moments":

        def products():
            a = x - x.mean(0)
            b = y - y.mean(0)
            return dict(
                xtx=x.T @ x,
                xty=x.T @ y,
                yty=y.T @ y,
                cxx=a.T @ a,
                cxy=a.T @ b,
                cyy=b.T @ b,
            )

        return x, {}, dict(y=y), "procedure", products
    if name == "normalize_loss":
        loss = (x[:, :1] - y) ** 2
        baseline = y**2
        return (
            loss,
            {},
            dict(y=baseline),
            "procedure",
            lambda: dict(loss_ratios=np.divide(loss, baseline)),
        )
    if name == "ragged_summary":

        def summary():
            return dict(
                features=np.array(
                    [
                        np.r_[
                            np.column_stack(
                                (a.mean(0), a.std(0), a.min(0), a.max(0))
                            ).ravel(),
                            len(a),
                            len(a) - 1,
                            1.0,
                        ]
                        for a in (x[:10], x[10:])
                    ]
                )
            )

        return (
            x,
            dict(offsets=[0, 10, n], time_coordinates=list(range(n))),
            {},
            "procedure",
            summary,
        )
    if name == "linear_ridge_grid":
        return x, {}, {}, "procedure", lambda: linear_ridge_grid_reference(x)
    if name == "aom_chain_scores":
        folds = np.arange(n) % 3
        params = dict(
            chain_offsets=[0, 1, 2],
            op_kinds=[0, 15],
            param_offsets=[0, 0, 1],
            chain_params=[1.0],
            ridge_lambdas=[0.125, 1.0],
            scale_x=False,
            scale_y=False,
            cv=3,
        )
        return (
            x,
            params,
            dict(y=y, fold_ids=folds),
            "procedure",
            lambda: dict(
                candidate_scores=score_candidates(x, y, folds, params["ridge_lambdas"])
            ),
        )
    if name == "calibration":
        folds = np.arange(n) % 3
        params = dict(head="ridge", cv=3, branches=[0], alphas=[0.125, 1.0])
        return (
            x,
            params,
            dict(fold_ids=folds, y=y),
            "predict",
            lambda: calibration(x, y, folds, params["alphas"]),
        )
    if name == "linear_stack_compress":
        x = x[:, :2]
        params = dict(
            base_intercepts=[0.1, 0.2], meta_weights=[2.0, -1.0], meta_intercept=[0.75]
        )

        def compress():
            combined = (
                np.vstack([x, params["base_intercepts"]])
                @ np.array(params["meta_weights"])[:, None]
            )
            return dict(
                coefficients=combined[:-1],
                intercept=combined[-1:] + params["meta_intercept"],
            )

        return x, params, {}, "procedure", compress
    if name in (
        "ridge_superblock",
        "aom_pls_superblock",
        "ridge_global",
        "aom_chain_sweep",
    ):
        from sklearn.model_selection import GridSearchCV, PredefinedSplit
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import FunctionTransformer

        folds = np.arange(n) % 3
        bank = dict(op_kinds=[0, 15], param_offsets=[0, 0, 1], op_params=[1.0], cv=3)
        penalties = [0.125, 1.0]
        params = dict(bank, block_scaling="none")
        if name == "aom_pls_superblock":
            params["pls_components"] = [1]
        elif name == "ridge_superblock":
            params["alphas"] = penalties
        else:
            params = dict(bank, scale_x=False, scale_y=False, ridge_lambdas=penalties)
            if name == "aom_chain_sweep":
                params.update(
                    chain_offsets=[0, 1, 2], chain_params=params.pop("op_params")
                )

        def fit_bank():
            def derivative(a):
                return signal.convolve2d(a, [[0.5, 0, -0.5]], mode="same")

            data = np.column_stack([x, derivative(x)])
            if name == "aom_pls_superblock":
                result = (
                    PLSRegression(n_components=1, scale=False)
                    .fit(data, y)
                    .predict(data)
                )
            else:
                if name == "ridge_superblock":
                    estimator = Ridge()
                    grid = dict(alpha=penalties)
                else:
                    data = x
                    estimator = Pipeline(
                        [("op", FunctionTransformer()), ("ridge", Ridge())]
                    )
                    grid = {"op__func": [None, derivative], "ridge__alpha": penalties}
                result = (
                    GridSearchCV(
                        estimator,
                        grid,
                        cv=PredefinedSplit(folds),
                        scoring="neg_mean_squared_error",
                    )
                    .fit(data, y)
                    .predict(data)
                )
            return dict(predict=result.reshape(n, 1))

        return x, params, dict(y=y, fold_ids=folds), "predict", fit_bank
    if name == "aom_chain_fixed_fit":
        params = dict(
            op_kinds=[15],
            param_offsets=[0, 1],
            chain_params=[1.0],
            head="ridge",
            param=0.5,
            scale_x=False,
            scale_y=False,
        )

        def ridge():
            view = signal.convolve2d(x, [[0.5, 0, -0.5]], mode="same")
            return dict(
                predict=Ridge(alpha=0.5).fit(view, y).predict(view).reshape(n, 1)
            )

        return x, params, dict(y=y), "predict", ridge
    if name == "gpr_pls":
        params = dict(n_components=2, length_scale=1.0, noise_level=0.1)

        def gpr():
            model = GprPlsSklearnReference(**params)
            model.fit(x, y)
            return dict(predict=model.predict(x))

        return x, params, dict(y=y), "predict", gpr
    if name == "pls_logistic":
        labels = (y.ravel() > np.median(y)).astype(int)

        def logistic():
            scores = PLSRegression(n_components=1, scale=False).fit_transform(
                x, labels
            )[0]
            z = scores / np.linalg.norm(scores)
            model = LogisticRegression(C=1e4, tol=1e-12, max_iter=500).fit(z, labels)
            return dict(predict_labels=model.predict(z).reshape(n, 1))

        return x, dict(n_components=1), dict(labels=labels), "classifier", logistic
    if name == "spectral_encoding":

        def encode():
            from benchmarks.cross_binding.run_domain_transform_qualification import spectral_encoding_reference

            model = spectral_encoding_reference("lvse", width=12, rank=2)
            return dict(transform=orient(model.fit(x).transform(x)))

        return x, dict(kind="lvse", width=12, rank=2), {}, "transform", encode
    if name in ("saps", "local_centering", "robust_direct_standardization"):
        target = x * 1.03 + 0.02
        target = target.copy()
        target[1] += 0.15
        params = {
            "saps": dict(ridge=0.2, n_components=2, score_weight=1.0),
            "local_centering": {},
            "robust_direct_standardization": dict(trim_quantile=0.8, max_iter=2),
        }[name]
        x, target = x[:, ::10], target[:, ::10]
        if name == "robust_direct_standardization" and seed == 63:
            params["ridge"] = 0.2

        def transfer():
            from benchmarks.cross_binding.run_domain_transform_qualification import (
                CenteringReference,
                TransferReference,
            )

            if name == "robust_direct_standardization" and seed == 63:
                # The public ridge option penalizes every column, including the constant.
                design = np.column_stack([x, np.ones(n)])
                model = TransferReference(**params, fit_intercept=False).fit(
                    design, X_target=target
                )
                return dict(transform=model.transform(design))
            model = TransferReference(**params) if params else CenteringReference()
            return dict(transform=model.fit(x, X_target=target).transform(x))

        return x, params, dict(X_target=target), "transform", transfer
    if method.startswith("filters."):
        from benchmarks.cross_binding.run_filter_qualification import reference_mask

        lev = dict(method="pca", center=True, n_components=2, absolute_threshold=0.14)
        quality = dict(
            max_nan_ratio=0.1,
            max_zero_ratio=0.5,
            min_variance=1e-8,
            min_value=0.0,
            max_value=0.78,
        )
        p = {
            "high_leverage": lev,
            "spectral_quality": quality,
            "composite": dict(mode="any", leverage=lev, quality=quality),
        }[name]
        opts = (
            p
            if name != "composite"
            else {
                prefix + "_" + k: v
                for prefix in ("leverage", "quality")
                for k, v in p[prefix].items()
            }
        )
        return (
            x,
            opts,
            {},
            "sample_filter",
            lambda: dict(keep=reference_mask(method, x, y, p)),
        )
    if name == "kbins_stratified":
        params = dict(n_bins=3, strategy="quantile", test_size=0.25, seed=seed)

        def bins():
            return kbins_stratified(y, **params)["result"]

        return x, params, dict(y=y), "splitter", bins
    if name == "randomization":
        x = x[:, ::10]
        return (
            x,
            dict(n_components=1, n_permutations=19, randomization_seed=seed, alpha=0.1),
            dict(y=y),
            "selector",
            lambda: permutation(x, y.ravel(), seed),
        )
    raise KeyError(method)


def execute(method, x, params, inputs, role):
    from n4m import roles

    if method == "diagnostics.preflight_qualification":
        from n4m.metrics import preflight

        return dict(eigenvalues=preflight.pca(x, 2).eigenvalues.reshape(-1, 1))
    obj = roles.method_class(method)(**params)
    if role == "procedure":
        return obj.run(x, **inputs)
    if role == "splitter":
        [(train, test)] = obj.split(x, **inputs)
        return dict(train=train, test=test)
    if role == "classifier":
        obj.fit(x, inputs["labels"])
        return dict(predict_labels=obj.predict(x).reshape(-1, 1))
    obj.fit(x, **inputs)
    if role == "selector":
        return dict(selected_indices=np.sort(obj.selected_indices_))
    if role == "sample_filter":
        return dict(keep=obj.get_mask(x))
    if role == "transform":
        return dict(transform=obj.transform(x))
    return dict(predict=obj.predict(x).reshape(-1, 1))


def measure_profile(method, spec, seed, revision, samples, sdk=None):
    import time
    from importlib.metadata import version

    from capture_sdk import serial
    from lanes import declared_run
    from measure import case, elapsed, fields, fixture, native_run
    from realistic import spectrum
    from reference_tasks import write_pair

    from benchmarks.cross_binding import fixture_domain
    from benchmarks.cross_binding.run_standalone_originals import mat

    parent, y = spectrum(seed, 36, 120)
    x, params, inputs, role, stock = profile(method, parent, y, seed)
    first = None
    native_times = []
    ref_times = []
    for i in range(samples + 1):
        start = time.perf_counter_ns()
        result, ref_ms = elapsed(stock)
        wall = time.perf_counter_ns() - start
        actual, native_ms = elapsed(execute, method, x, params, inputs, role)
        if method == "preprocessing.feature_selection.spectral_encoding":
            actual["transform"] = orient(actual["transform"])
        pair = fields({k: actual[k] for k in result}), fields(result)
        if i and pair != first:
            raise ValueError(f"{method}: unstable timing output")
        first = pair
        native_times.append(native_ms)
        ref_times.append(ref_ms)
    request = dict(method_id=method, params=params, roles=[role], inputs={"X": mat(x)})
    for k, v in inputs.items():
        if k in ("y", "X_target"):
            request["inputs"]["Y" if k == "y" else k] = mat(v.reshape(len(x), -1))
        else:
            request["inputs"][k] = serial(v)
    if method == "diagnostics.preflight_qualification":
        request["numerical"] = dict(
            method_id=method, kernel=dict(kind="pca", components=2)
        )
    reference = declared_run(
        method,
        "reference",
        spec["implementation"],
        "Python",
        pair[1],
        ref_ms,
        {p: version(p) for p in ("numpy", "scipy", "scikit-learn")},
    )
    native = native_run(pair[0], native_ms, transport="Python ctypes over the C ABI")
    from reference_tasks import digest

    row = case(
        method,
        f"stock-reflectance-{seed}",
        digest(request),
        revision,
        [native, reference],
        parameters=params,
        parent_sha256=fixture(parent, y),
    )
    row["fixture_domain"] = fixture_domain.classify(derived=True)
    row["clock_samples"] = {
        arm: dict(warmup_ms=values[:1], samples_ms=values[1:])
        for arm, values in (("native", native_times), ("reference", ref_times))
    }
    if sdk:
        job = dict(
            request=request,
            fields=[
                dict(
                    name=f["name"], source=f["name"], dtype=f["dtype"], shape=f["shape"]
                )
                for f in pair[1]
            ],
        )
        if "X_target" in inputs:
            job["domain"] = "paired"
        write_pair(sdk, row, reference, [job], wall)
    return row


SPECTRA = {
    "block_rms",
    "correlation_weighted_snv",
    "log_transform",
    "wavelet_features",
    "wavelet_pca",
    "wavelet_svd",
    "fck_static",
    "xcorr_align",
    "interval",
}


def cases():
    from benchmarks.cross_binding import reference_model

    for method, entry in reference_model.load()["methods"].items():
        spec = entry["primary"]
        if (
            spec
            and spec["id"].startswith("python-stock-")
            and method.rsplit(".", 1)[-1] not in SPECTRA
        ):
            for seed in (51, 63):
                yield method, spec, seed


def measure(args):
    from measure import document

    return document(
        [measure_profile(m, s, i, args.revision, args.samples) for m, s, i in cases()]
    )


def replay(args, rows):
    """Export fresh stock observations after checking the exact phase-one fixture."""
    from reference_tasks import key

    for m, s, i in cases():
        row = measure_profile(m, s, i, next(iter(rows.values()))["revision"], 0, args)
        previous = rows[key(row)]
        for actual, recorded in zip(
            row["runs"]["cli"], previous["runs"]["cli"], strict=True
        ):
            if actual["output"] != recorded["output"]:
                raise ValueError(f"{m}: composed replay changed a CLI output")
