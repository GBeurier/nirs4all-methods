"""Additional reference profiles with qualified spectra and recorded derivations."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from unittest.mock import patch

import numpy as np
from measure import fixture

from benchmarks.cross_binding import fixture_domain
from benchmarks.cross_binding.model_references.partial_outputs import reflectance


def generate(args):
    """Reuse the stock callbacks, changing only the designated data generators."""
    import current_references as current
    import lanes

    parents = {}

    def bands(n, p, seed=21):
        full, y, _ = reflectance(max(n, 40), max(120, p), seed)
        if fixture_domain.classify(full) != fixture_domain.NIRS:
            raise ValueError(f"{seed}: unqualified source")
        columns = np.linspace(0, full.shape[1] - 1, p, dtype=int)
        signature = fixture(full)
        parents[signature] = dict(
            channels=columns.tolist(), seed=seed, shape=list(full.shape)
        )
        return full[:n, columns], y[:n]

    def spectra(seed, n, p, k=3, noise=0.05):
        x, y = bands(n, p, seed)
        return x, y, x[:, :k]

    if args.label == "s17a":
        from benchmarks.cross_binding import s17a_published as source
        from benchmarks.cross_binding.model_references import common

        def profiles():
            seen = set()
            for item in source.model_profiles():
                if item.fixture.startswith("seed-91-") and item.method not in seen:
                    seen.add(item.method)
                    yield replace(item, fixture="derived-" + item.fixture)

        with (
            patch.object(source, "cases", profiles),
            patch.object(common, "spectra", spectra),
        ):
            result = lanes.s17a(args)
    elif args.label == "s17b":
        from benchmarks.cross_binding import qualify_published_diagnostics as diag

        originals = list(diag.cases())

        def cases():
            # With one other neighbour the reachability of each pair is
            # its Euclidean distance. Distinct distances make the Prim
            # order independent of the runtime's equal-key permutation.
            from scipy.spatial.distance import pdist

            x, _ = bands(40, 4)
            if not np.all(np.diff(np.sort(pdist(x))) > 0):
                raise ValueError("The HDBSCAN transfer fixture has tied distances")
            yield (
                diag.HDBSCAN,
                "distinct-distances-reflectance",
                {"X": x},
                dict(min_cluster_size=4, min_samples=2, selection_method=0, allow_single_cluster=0),
                None,
            )
            for method, label, material, options, profile in originals:
                if label == "balanced-6x4x3":
                    # Quarter-scale within-group variation around each standard.
                    x, _ = bands(30, 3)
                    groups = np.asarray(options["groups"])
                    measured = x[:6][groups] + 0.25 * x[6:]
                    # Repeat measurements around the six standard spectra.
                    # Remove the replicate mean in each group and express
                    # the deviations in sample SD units for each channel.
                    standards = x[:6] - x[:6].mean(axis=0)
                    repeats = x[6:].reshape(6, 4, 3)
                    centered = repeats - repeats.mean(axis=1, keepdims=True)
                    deviations = standards[groups] + 0.25 * centered.reshape(-1, 3)
                    scaled = deviations / deviations.std(axis=0, ddof=1)
                    yield method, label, dict(material, X=scaled), options, profile
                elif label == "earlier-within-one-se":
                    x, y = bands(40, 4)
                    measured = np.array(
                        [
                            np.sqrt(
                                np.mean((block[:, 1:] - block[:, 0, None]) ** 2, axis=0)
                            )
                            for block in np.split(np.column_stack((y, x)), 4)
                        ]
                    )
                else:
                    continue
                yield (
                    method,
                    label + "-reflectance",
                    dict(material, X=measured),
                    options,
                    profile,
                )

        with patch.object(diag, "cases", cases):
            result = lanes.s17b(args)
    elif args.label == "current-registry-models":

        def models():
            from inspect import signature

            seen = set()
            for spec in current.model_cases():
                if spec.method in seen or spec.method not in (
                    "models.heads.pls_glm",
                    "models.sparse.sparse_simpls",
                    "models.pls.cppls",
                ):
                    continue
                seen.add(spec.method)
                x, _, q = spec.inputs
                data, target = bands(len(x) + len(q), x.shape[1])
                x, y, q = data[: len(x)], target[: len(x), None], data[len(x) :]
                signature(spec.reference).bind(x=x, y=y, query=q)
                yield replace(
                    spec,
                    scenario="bands-" + spec.scenario,
                    inputs=(x, y, q),
                    native=partial(
                        current.predict, spec.method, spec.parameters, x, y, q
                    ),
                    reference=partial(spec.reference, x=x, y=y, query=q),
                )

        result = current.measure(args, models())
    elif args.label == "current-kernel-trejo":
        x, y = bands(35, 4)
        result = current.measure(
            args,
            [
                s
                for s in current.trejo_cases((x[:28], y[:28, None], x[28:]))
                if s.scenario.endswith("-rbf-1y-3lv")
            ],
        )
    elif args.label == "current-stock":

        def comparisons():
            from n4m.roles import method_class
            from sklearn.feature_selection import VarianceThreshold
            from sklearn.preprocessing import MinMaxScaler

            from benchmarks.cross_binding import diagnostic_live_cases as live
            from benchmarks.cross_binding import reference_model

            x, _ = bands(48, 120)
            from n4m.roles import XOutlierFilter

            from benchmarks.cross_binding import stochastic_defect_references as outlier

            label = "filters.x_outlier"
            rid = "python-sklearn-x-outlier"
            config = dict(method="lof", preset="sklearn_1_9", threshold=1.5)
            yield current.Comparison(
                label,
                rid,
                "lof-reflectance-calibration",
                (x,),
                config,
                lambda: {"mask": XOutlierFilter(**config).fit(x).get_mask(x)},
                lambda: {"mask": outlier.lof_reference(x) <= config["threshold"]},
                "scikit-learn",
                lanes.reference_by_id(label, rid)["implementation"],
            )
            from benchmarks.cross_binding.published_references import (
                alignment,
                baselines,
            )

            spectrum, query = x[0], x[1:12]
            method = "preprocessing.alignment.icoshift_align"
            identity = current.STOCK[method][0]
            options = dict(interval_size=12, max_shift=4, preset="icoshift_octave")
            yield current.Comparison(
                method,
                identity,
                "icoshift-reflectance",
                (spectrum, query),
                options,
                partial(
                    alignment.native_alignment,
                    "IcoshiftAlignment",
                    spectrum,
                    query,
                    **options,
                ),
                lambda r=spectrum, q=query: alignment.icoshift_authors(
                    r, q, interval=12, max_shift=4
                ).outputs["corrected"],
                None,
                lanes.reference_by_id(method, identity)["implementation"],
            )
            fit, _ = bands(40, 120)
            query = fit[:5]
            identity = current.STOCK[current.AIRPLS][0]
            options = dict(
                lam=10.0,
                max_iter=50,
                tol=0.001,
                edge_fraction=0.1,
                edge_weight=0.05,
                preset="authors_m",
            )
            yield current.Comparison(
                current.AIRPLS,
                identity,
                "airpls-authors-reflectance",
                (fit, query),
                options,
                partial(baselines.native_baseline, "AirPLS", fit, query, **options),
                lambda q=query: baselines.airpls_authors_matlab(
                    q, lam=10.0, itermax=51, wep=0.1, p=0.05
                ).outputs["corrected"],
                None,
                lanes.reference_by_id(current.AIRPLS, identity)["implementation"],
            )

            lam = dict(lam=10.0, max_iter=12, tol=0.001)
            settings = dict(**lam, edge_fraction=0.0, edge_weight=0.0)
            identity = current.STOCK[current.AIRPLS][2]
            yield current.Comparison(
                current.AIRPLS,
                identity,
                "pybaselines-reflectance-calibration",
                (x,),
                settings,
                partial(baselines.native_baseline, "AirPLS", x, x, **settings),
                partial(baselines.pybaselines_baseline, "airpls", x, **lam),
                "pybaselines",
                lanes.reference_by_id(current.AIRPLS, identity)["implementation"],
            )
            for spec in current.stock_cases(signal_sample=lambda n, p: bands(n, p)[0]):
                if spec.method in {
                    "preprocessing.alignment.cow_align",
                    "preprocessing.alignment.dtw_align",
                    current.BEADS,
                    "preprocessing.resampling.axis_unit_conversion",
                } and (
                    spec.scenario
                    in (
                        "unstructured-115-channels",
                        "separated-grid",
                        "gaussian",
                        "nm-cm-1",
                    )
                ):
                    yield replace(spec, scenario="bands-" + spec.scenario)
            data = np.column_stack((x[:, 17], x[:, 42], x[:, 77] * 0.001))
            decl = reference_model.declaration(live.RELATIVE_GAIN)["primary"]
            yield current.Comparison(
                live.RELATIVE_GAIN,
                decl["id"],
                "paired-channel-gains",
                (data,),
                {},
                partial(live.binding, live.RELATIVE_GAIN, data, None, {}),
                partial(live.relative_gain_array, data),
                "statsmodels",
                decl["implementation"],
            )
            from benchmarks.cross_binding.model_references.common import run_r
            from benchmarks.cross_binding.published_references import s20b
            from benchmarks.cross_binding.published_references.transfer import (
                native_transfer,
            )

            snv = "preprocessing.scatter.snv"
            snv_ref = reference_model.declaration(snv)["primary"]
            snv_params = dict(ddof=1, zero_spread="nan")
            yield current.Comparison(
                snv,
                snv_ref["id"],
                "snv-sample-variance",
                (x,),
                snv_params,
                lambda: method_class(snv)(**snv_params).fit(x).transform(x),
                lambda: run_r("snv.R", {"X": x})["outputs"]["spectra"],
                "prospectr",
                snv_ref["implementation"],
            )
            pds = "preprocessing.transfer.piecewise_direct_standardization"
            pds_ref = reference_model.declaration(pds)["primary"]
            pds_params = dict(window_size=3, ridge=0, fit_intercept=True)
            for seed in (21, 42):
                source = bands(48, 8, seed)[0]
                target = source * 1.1 + 0.02
                target[:, 1:] += 0.3 * source[:, :-1]
                target[:, :-1] += 0.1 * source[:, 1:]
                yield current.Comparison(
                    pds,
                    pds_ref["id"],
                    f"paired-eight-band-transfer-{seed}",
                    (source, target, source),
                    pds_params,
                    partial(
                        native_transfer,
                        "PiecewiseDirectStandardization",
                        source,
                        target,
                        source,
                        **pds_params,
                    ),
                    lambda x=source, y=target: s20b.specproc_transfer(
                        "pds", x, y, x, radius=1
                    ).outputs["corrected"],
                    "specProc",
                    pds_ref["implementation"],
                )

            from benchmarks.cross_binding.qualify_registry_splitters import twinning

            name = "splitters.split_splitter"
            declaration = reference_model.declaration(name)["primary"]
            paired = bands(48, 8)[0].astype(np.float32).astype(float)
            settings = dict(test_size=0.25, seed=0)
            start = int(np.random.default_rng(settings["seed"]).random() * len(paired))

            def membership(split):
                return {"test_membership": np.isin(np.arange(len(paired)), split[1])}

            def split_native():
                return membership(
                    next(iter(method_class(name)(**settings).split(paired)))
                )

            def split_reference():
                return membership(twinning(paired, settings["test_size"], start))

            yield current.Comparison(
                name,
                declaration["id"],
                "sampled-48x8",
                (paired,),
                settings,
                split_native,
                split_reference,
                "twinning",
                declaration["implementation"],
            )
            from benchmarks.cross_binding.qualify_registry_splitters import (
                kennard_stone,
            )

            method_id = "splitters.kennard_stone"
            params = dict(n_train=12)
            ks = reference_model.declaration(method_id)["primary"]

            def split_result(split):
                return {
                    "training_order": split[0],
                    "test_membership": np.sort(split[1]),
                }

            yield current.Comparison(
                method_id,
                ks["id"],
                "sampled-48x8-training-order",
                (paired,),
                params,
                lambda: split_result(
                    next(iter(method_class(method_id)(**params).split(paired)))
                ),
                lambda: split_result(kennard_stone(paired, 12)),
                "prospectr",
                ks["implementation"],
            )

            for method in ("filters.variance", "preprocessing.scaling.simple_scale"):
                decl = reference_model.declaration(method)["primary"]
                if method == "filters.variance":
                    params = dict(threshold=0.001)

                    def native(method=method, params=params):
                        return {
                            "selected_indices": np.sort(
                                method_class(method)(**params).fit(x).selected_indices_
                            )
                        }

                    def stock():
                        return {
                            "selected_indices": VarianceThreshold(0.001)
                            .fit(x)
                            .get_support(indices=True)
                        }
                else:
                    params = {}

                    def native(method=method, params=params):
                        return method_class(method)(**params).fit(x).transform(x)

                    def stock():
                        return MinMaxScaler().fit_transform(x)

                yield current.Comparison(
                    method,
                    decl["id"],
                    "reflectance-48x120",
                    (x,),
                    params,
                    native,
                    stock,
                    "scikit-learn",
                    decl["implementation"],
                )

        result = current.measure(args, comparisons())
        from benchmarks.cross_binding import mcd_profiles as mcd

        sample, _ = bands(60, 3)
        from benchmarks.cross_binding import qualify_selector_published

        with (
            patch.object(mcd, "cases", lambda: [("bands-60x3", sample, None, 0.5)]),
            patch.object(
                qualify_selector_published,
                "band_data",
                lambda seed, n, p: bands(n, p, seed),
            ),
        ):
            controls = current.recorded_stock(args)
        result["cases"].extend(
            r
            for r in controls["cases"]
            if r["method"]
            in {"filters.x_outlier", "augmentation.noise.multiplicative_noise"}
        )
        result["gaps"].extend(
            r
            for r in controls["gaps"]
            if r["method"]
            in {"filters.x_outlier", "augmentation.noise.multiplicative_noise"}
        )
    elif args.label == "current-mixed":
        from parity import generate_mixed_effects_reference as models

        design = models.design

        def measured(kind):
            x, y, g = design(kind)
            features, targets = bands(len(x), 2)
            x[:, [0, 2]] = features
            return x, y + targets, g

        def within_cell(kind):
            # Two standardized spectral contrasts within each four-replicate
            # cell. Preserve the intercept, random effects and original noise
            # while substituting these bands for the two design covariates.
            x, y, groups = design(kind)
            features = bands(len(x), 2)[0].reshape(-1, 4, 2)
            centered = features - features.mean(axis=1, keepdims=True)
            contrast = centered.reshape(-1, 2)
            contrast /= contrast.std(axis=0)
            slopes = np.array([0.75, -0.2])
            y -= x[:, [0, 2]] @ slopes
            x[:, [0, 2]] = contrast
            y += contrast @ slopes
            return x, y, groups

        with patch.object(models, "design", measured):
            result = current.diagnostics(args)
        with patch.object(models, "design", within_cell):
            balanced = current.diagnostics(args)
        for row in balanced["cases"]:
            row["spectral_design"] = "within-cell contrasts"
        result["cases"].extend(balanced["cases"])
        result["gaps"].extend(balanced["gaps"])
    elif args.label == "current-keras":
        from benchmarks.cross_binding import qualify_draws_published as draws

        with patch.object(draws, "band_data", lambda seed, n, p: bands(n, p, seed)):
            result = current.diagnostics(args)
    elif args.label == "current-diagnostics":
        result = current.diagnostics(args, sampled=bands)
    elif args.label == "partial-outputs":
        from n4m.roles import RecursivePLS

        from benchmarks.cross_binding.model_references import partial_outputs as suite

        example = next(suite.recursive_cases())
        x, y = bands(60, 120)
        params = {**example.parameters, "window_size": 15}

        def profiles():
            yield replace(
                example,
                scenario="bands-48x120-window15",
                parameters=params,
                reference=partial(
                    suite.run_r,
                    "partial_outputs.R",
                    {"X": x[33:48], "y": y[33:48], "Xt": x[48:]},
                    {"kind": "plsr", "ncomp": 2},
                ),
                native=lambda: {
                    "predictions": RecursivePLS(**params)
                    .fit(x[:48], y[:48])
                    .predict(x[48:])
                },
            )

        with patch.object(suite, "cases", profiles):
            result = lanes.compat_models(args)
    elif args.label == "compat-models-imgaug":
        from benchmarks.cross_binding.model_references import run, spectral_augmentation

        with (
            patch.object(
                spectral_augmentation,
                "spectra",
                lambda seed, columns: bands(6, columns, seed)[0],
            ),
            patch.object(
                run,
                "all_cases",
                lambda only: [spectral_augmentation.random_x_op_case(19, (-0.5, 0.5))],
            ),
        ):
            result = lanes.compat_models(args)
    elif args.label == "compat-models":
        from scipy.stats import pearsonr

        from benchmarks.cross_binding.model_references import (
            ari,
            diagnostics,
            multiplicity,
            opls,
            run,
            sparse_local,
            tensor,
        )

        def shap_data(outputs, seed=7, background=50, rows=12):
            x, _ = bands(rows + background, 6)
            rng = np.random.default_rng(seed)
            return (
                x[:background],
                x[background:],
                rng.normal(size=(6, outputs)),
                rng.normal(size=outputs),
            )

        def tensor_data(seed):
            x, y = bands(52, 30, seed)
            matrix = x.reshape(52, 6, 5)
            return matrix[:40], y[:40], matrix[40:]

        def latent(seed, n, p, k, m):
            x, y = bands(n + 15, p, seed)
            return x[:n], y[:n, None], x[n:]

        def probabilities():
            x, y = bands(40, 20)
            yield "bands-pearson", np.array([pearsonr(col, y).pvalue for col in x.T])

        def profiles(only):
            x, y = bands(40, 3)
            yield ari.ari_case(
                "reflectance-labels",
                np.argsort(np.argsort(x[:, 1])) // 10,
                np.argsort(np.argsort(y)) // 10,
                False,
            )
            from benchmarks.cross_binding import (
                published_spectral_augmentation as published,
            )
            from benchmarks.cross_binding.model_references.spectral_augmentation import (
                case,
            )

            data = bands(24, 42)[0]
            levels = np.rint(1 + 254 * (data - data.min()) / np.ptp(data)).astype(
                np.uint8
            )
            yield case(
                "augmentation.spectral.channel_dropout",
                "python-albumentations-pixel-dropout",
                "albumentations.PixelDropout",
                "albumentations",
                "2.0.8",
                dict(dropout_prob=0.25, seed=107, quantization="reflectance-uint8"),
                "Shared PCG64 stream on linearly quantized reflectance.",
                lambda: (published.zero_dropout(levels, 0.25, 107),),
                lambda role: role(dropout_prob=0.25, mode="zero", seed=107).augment(
                    levels.astype(float)
                ),
            )
            yield from multiplicity.cases()
            yield opls.opls_case(False, 2)
            yield next(tensor.tensor_pls_cases())
            yield next(sparse_local.robust_pls_cases())
            yield next(sparse_local.sparse_pls_da_cases())
            yield next(diagnostics.linear_shap_cases())

        with (
            patch.object(run, "all_cases", profiles),
            patch.object(sparse_local, "spectra", spectra),
            patch.object(diagnostics, "shap_data", shap_data),
            patch.object(tensor, "tensor_data", tensor_data),
            patch.object(opls, "data", latent),
            patch.object(multiplicity, "p_values", probabilities),
        ):
            result = lanes.compat_models(args)
            result["cases"] = [
                r
                for r in result["cases"]
                if r["method"] != "preprocessing.baselines.rolling_ball"
            ]
    else:
        raise ValueError(args.label)
    if not parents:
        raise ValueError("missing source operands")
    for row in result["cases"]:
        row["fixture_domain"] = fixture_domain.classify(derived=True)
        row["derived_from"] = parents
    return result
