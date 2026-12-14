"""Measure legacy SDK secondaries with their stock 1.7.0 transforms."""

import importlib
import importlib.metadata

import numpy as np
from lanes import ERRORS, declared_run, problem
from measure import case, document, elapsed, fields, fixture, native_run
from n4m import roles

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.qualify_draws_published import RecordingGenerator

physical_options = {
    "augmentation.edge_artifacts.detector_rolloff": (
        {
            "detector_model": "generic_nir",
            "effect_strength": 0.55,
            "noise_amplification": 0.017,
        },
    ),
    "augmentation.edge_artifacts.edge_artifacts": (
        {"overall_strength": 0.8, "edge_curvature": False, "truncated_peaks": False},
    ),
    "augmentation.edge_artifacts.edge_curvature": (
        {"curvature_strength": 0.018, "curvature_type": "random", "asymmetry": 0.2},
    ),
    "augmentation.edge_artifacts.stray_light": (
        {"stray_light_fraction": 0.005, "edge_enhancement": 2.3},
    ),
    "augmentation.edge_artifacts.truncated_peak": (
        {
            "peak_probability": 0.76,
            "width_range": (25.0, 70.0),
            "amplitude_range": (0.012, 0.09),
        },
    ),
    "augmentation.environmental.moisture": ({"water_activity_delta": 0.09},),
    "augmentation.environmental.temperature": ({"temperature_delta": 4.0},),
    "augmentation.scattering.emsc_distort": (
        {
            "multiplicative_range": (0.93, 1.08),
            "additive_range": (-0.02, 0.04),
            "polynomial_order": 2,
            "polynomial_strength": 0.015,
        },
    ),
    "augmentation.scattering.particle_size": (
        {"mean_size_um": 45.0, "size_variation_um": 10.0},
    ),
}
settings = {
    **physical_options,
    "augmentation.mixup.local_mixup": ({"alpha": 0.6, "k_neighbors": 3},),
    "augmentation.mixup.mixup": ({"alpha": 0.6},),
    "augmentation.splines.spline_curve_simplification": (
        {"spline_points": 7, "uniform": False},
    ),
    "augmentation.splines.spline_x_perturbations": (
        {
            "spline_degree": 3,
            "perturbation_density": 0.15,
            "perturbation_range": (-0.1, 0.12),
        },
    ),
    "augmentation.splines.spline_x_simplification": (
        {"spline_points": 7, "uniform": False},
    ),
    "augmentation.splines.spline_y_perturbations": (
        {"spline_points": 9, "perturbation_intensity": 0.015},
    ),
    "augmentation.wavelength.local_warp": ({"n_control_points": 5, "max_shift": 1.7},),
    "augmentation.noise.spike_noise": (
        {"n_spikes_range": (1, 3), "amplitude_range": (-0.08, 0.12)},
    ),
    "augmentation.scattering.batch_effect": (
        {"offset_std": 0.02, "slope_std": 0.01, "gain_std": 0.03},
    ),
    "augmentation.scattering.dead_band": (
        {"n_bands": 1, "width_range": (5, 10), "noise_std": 0.05, "probability": 0.9},
    ),
    "augmentation.spectral.channel_dropout": (
        {"dropout_prob": 0.2, "mode": "zero"},
        {"dropout_prob": 0.2, "mode": "interp"},
    ),
    "augmentation.spectral.band_perturb": (
        {
            "n_bands": 3,
            "bandwidth_range": (3, 10),
            "gain_range": (0.8, 1.14),
            "offset_range": (-0.01, 0.04),
        },
    ),
    "augmentation.spectral.band_mask": (
        {"n_bands_range": (1, 3), "bandwidth_range": (2, 7), "mode": "interp"},
    ),
    "augmentation.spectral.local_clip": ({"n_regions": 3, "width_range": (4, 9)},),
    "augmentation.spectral.magnitude_warp": (
        {"n_control_points": 5, "gain_range": (0.86, 1.14)},
    ),
    "augmentation.random.random_x_op": ({"operator_range": (0.82, 1.23)},),
    "augmentation.random.rotate_translate": ({"p_range": 2.0, "y_factor": 3.0},),
    "augmentation.noise.hetero_noise": (
        {"noise_base": 0.013, "noise_signal_dep": 0.005},
    ),
    "augmentation.drift.path_length": (
        {"path_length_std": 0.12, "min_path_length": 0.5},
    ),
    "augmentation.drift.linear_drift": (
        {"offset_range": (-0.043, 0.014), "slope_range": (-0.008, 0.016)},
    ),
    "augmentation.drift.poly_drift": (
        {"degree": 2, "coeff_ranges": [(-0.02, 0.04), (-0.03, 0.01), (-0.05, 0.08)]},
    ),
    "augmentation.scattering.scatter_sim_msc": (
        {"a_range": (-0.03, 0.07), "b_range": (0.85, 1.21)},
    ),
    "augmentation.scattering.instrument_broaden": (
        {"fwhm": 1.7},
        {"fwhm_range": (1.7, 4.2)},
    ),
    "augmentation.spectral.gauss_jitter": (
        {"sigma_range": (0.6, 1.5), "kernel_width": 7},
    ),
    "augmentation.spectral.unsharp_mask": (
        {"amount_range": (0.1, 0.45), "sigma": 1.3, "kernel_width": 7},
    ),
    "augmentation.wavelength.wavelength_shift": ({"shift_range": (-0.8, 1.1)},),
    "augmentation.wavelength.wavelength_stretch": ({"stretch_range": (0.95, 1.03)},),
}
axis_methods = {
    *(set(physical_options) - {"augmentation.edge_artifacts.stray_light"}),
    "augmentation.wavelength.local_warp",
    "augmentation.scattering.batch_effect",
    "augmentation.spectral.magnitude_warp",
    "augmentation.scattering.instrument_broaden",
    "augmentation.wavelength.wavelength_shift",
    "augmentation.wavelength.wavelength_stretch",
}


def replay_native(method, stock, params, recorded, x, axis):
    arrays = [draw for _, draw in recorded]
    seed = params.get("seed")
    choice = method.rsplit(".", 1)[-1]
    if method in physical_options:
        params = dict(params)
        if choice == "truncated_peak":
            params["amplitude_min"], params["amplitude_max"] = params.pop(
                "amplitude_range"
            )
            params["width_min"], params["width_max"] = params.pop("width_range")
        elif choice == "emsc_distort":
            params["mult_low"], params["mult_high"] = params.pop("multiplicative_range")
            params["add_low"], params["add_high"] = params.pop("additive_range")
        return stock(**params).augment(x, axis=axis if method in axis_methods else None)
    if choice == "spline_x_perturbations":
        params = dict(params)
        params["perturbation_range_min"], params["perturbation_range_max"] = params.pop(
            "perturbation_range"
        )
        return stock(**params).augment(x)
    if choice in {"local_mixup", "mixup"}:
        return stock(**params).augment(x, np.arange(len(x), dtype=np.float64))[0]
    if choice == "local_warp":
        return stock(**params).augment(x, axis=axis)
    if choice == "spike_noise":
        n_lo, n_hi = params["n_spikes_range"]
        lo, hi = params["amplitude_range"]
        return stock(
            n_spikes_min=n_lo,
            n_spikes_max=n_hi,
            amplitude_min=lo,
            amplitude_max=hi,
            seed=seed,
        ).augment(x)
    if choice == "dead_band":
        lo, hi = params["width_range"]
        return stock(
            n_bands=params["n_bands"],
            width_low=lo,
            width_high=hi,
            noise_std=params["noise_std"],
            probability=params["probability"],
            seed=seed,
        ).augment(x)
    if choice == "band_perturb":
        width_lo, width_hi = params["bandwidth_range"]
        gain_lo, gain_hi = params["gain_range"]
        off_lo, off_hi = params["offset_range"]
        return stock(
            n_bands=params["n_bands"],
            bw_lo=width_lo,
            bw_hi=width_hi,
            gain_lo=gain_lo,
            gain_hi=gain_hi,
            offset_lo=off_lo,
            offset_hi=off_hi,
            seed=seed,
        ).augment(x)
    if choice == "band_mask":
        nlo, nhi = params["n_bands_range"]
        wlo, whi = params["bandwidth_range"]
        return stock(
            n_bands_lo=nlo,
            n_bands_hi=nhi,
            bw_lo=wlo,
            bw_hi=whi,
            mode=params["mode"],
            seed=seed,
        ).augment(x)
    if choice == "local_clip":
        lo, hi = params["width_range"]
        return stock(
            n_regions=params["n_regions"], width_lo=lo, width_hi=hi, seed=seed
        ).augment(x)
    if choice == "magnitude_warp":
        lo, hi = params["gain_range"]
        return stock(
            n_control_points=params["n_control_points"],
            gain_lo=lo,
            gain_hi=hi,
            seed=seed,
        ).augment(x, axis=axis)
    if choice == "random_x_op":
        lo, hi = params["operator_range"]
        return stock(
            op_kind="multiply", operator_range_min=lo, operator_range_max=hi, seed=seed
        ).augment(x)
    if choice == "batch_effect":
        return stock(**params).augment(x)
    if method.endswith("linear_drift"):
        opts = [
            dict(offset_min=a, offset_max=a, slope_min=b, slope_max=b)
            for a, b in zip(*arrays, strict=True)
        ]
    elif method.endswith("poly_drift"):
        opts = [
            dict(coeff_min=tuple(c), coeff_max=tuple(c))
            for c in zip(*arrays, strict=True)
        ]
    elif method.endswith("scatter_sim_msc"):
        opts = [
            dict(a_low=a, a_high=a, b_low=b, b_high=b)
            for a, b in zip(*arrays, strict=True)
        ]
    elif method.endswith("instrument_broaden"):
        opts = [
            dict(fwhm=f) for f in (arrays[0] if arrays else [params["fwhm"]] * len(x))
        ]
    elif method.endswith("gauss_jitter"):
        opts = [
            dict(sigma_lo=s, sigma_hi=s, kernel_width=params["kernel_width"])
            for s in arrays[0]
        ]
    elif method.endswith("unsharp_mask"):
        opts = [
            dict(
                amount_lo=a,
                amount_hi=a,
                sigma=params["sigma"],
                kernel_width=params["kernel_width"],
            )
            for a in arrays[0]
        ]
    elif method.endswith("wavelength_shift"):
        opts = [dict(shift_lo=s, shift_hi=s) for s in arrays[0]]
    elif method.endswith("wavelength_stretch"):
        opts = [dict(stretch_lo=s, stretch_hi=s) for s in arrays[0]]
    else:
        return stock(**params).augment(x)
    role_axis = axis if method in axis_methods else None
    return np.concatenate(
        [
            stock(**p).augment(row[None, :], axis=role_axis)
            for row, p in zip(x, opts, strict=True)
        ]
    )


def ecosystem_cases(args):
    rows, gaps = [], []
    package = importlib.metadata.version("nirs4all")
    if package != "1.7.0":
        raise ValueError(f"Expected nirs4all 1.7.0 legacy operators, found {package}")
    for seed in (107, 1294):
        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(5, 41)) + np.arange(41) / 32
        for method, variants in settings.items():
            x = np.abs(raw) + 0.2 if method in physical_options else raw
            axis = np.linspace(
                *((1100.0, 2300.0) if method in physical_options else (800.0, 840.0)),
                x.shape[1],
            )
            (spec,) = [
                ref
                for ref in reference_model.declaration(method)["secondaries"]
                if ref.get("implementation_kind") == "internal-sdk"
            ]
            module, symbol = spec["implementation"].rsplit(".", 1)
            for index, parameters in enumerate(variants):
                scenario = f"ecosystem-{seed}-profile-{index + 1}"
                try:
                    cls = getattr(importlib.import_module(module), symbol)
                    op = cls(**parameters, random_state=seed)
                    with_axis = method in axis_methods or method.endswith("stray_light")
                    op.fit(x, **({"wavelengths": axis} if with_axis else {}))
                    recorder = RecordingGenerator(
                        getattr(op, "_rng", np.random.default_rng(seed))
                    )
                    op._rng = recorder
                    expected, ref_ms = elapsed(op.transform, x)
                    actual, native_ms = elapsed(
                        replay_native,
                        method,
                        roles.method_class(method),
                        {**parameters, "seed": seed},
                        recorder.records,
                        x,
                        axis,
                    )
                    run = declared_run(
                        method,
                        "reference",
                        spec["implementation"],
                        "Python",
                        fields({"spectra": expected}),
                        ref_ms,
                        {"nirs4all": package},
                    )
                    native_observation = native_run(
                        fields({"spectra": actual}),
                        native_ms,
                        transport="Python ctypes over the C ABI",
                    )
                    rows.append(
                        case(
                            method,
                            scenario,
                            fixture(x, axis),
                            args.revision,
                            [native_observation, run],
                            parameters=parameters,
                            seed=seed,
                            recorded_draws=[
                                {"call": name, "values": values.tolist()}
                                for name, values in recorder.records
                            ],
                        )
                    )
                except ERRORS as error:
                    gaps.append(
                        problem(method, scenario, error, reference_id=spec["id"])
                    )
    return document(rows, gaps)


splitter_settings = {
    "splitters.binned_strat_group_kfold": {
        "n_splits": 4,
        "n_bins": 3,
        "strategy": "quantile",
        "shuffle": False,
    },
    "splitters.kmeans": {"test_size": 0.25},
    "splitters.split_splitter": {"test_size": 0.25},
    "splitters.spxy_fold": {"n_splits": 4},
    "splitters.spxy_g_fold": {"n_splits": 4, "aggregation": "mean"},
    "splitters.systematic_circular": {"test_size": 0.25},
}


def ecosystem_splitters(args):
    package = importlib.metadata.version("nirs4all")
    rows, gaps = [], []

    def splits(operation, x, y, groups, **inputs):
        folds = list(operation.split(x, y, groups, **inputs))
        masks = []
        for train, heldout in folds:
            if sorted([*train, *heldout]) != list(range(len(x))):
                raise ValueError(
                    "A splitter did not return a partition of the input rows"
                )
            masks.append(np.isin(np.arange(len(x)), heldout))
        return np.asarray(masks)

    for seed in (107, 1294):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(40, 6))
        y = 2 * x[:, 0] + x[:, 1]
        groups = np.repeat(np.arange(20), 2)
        for method, parameters in splitter_settings.items():
            (spec,) = [
                ref
                for ref in reference_model.declaration(method)["secondaries"]
                if ref.get("implementation_kind") == "internal-sdk"
            ]
            module, symbol = spec["implementation"].rsplit(".", 1)
            scenario = f"ecosystem-folds-{seed}"
            try:
                cls = getattr(importlib.import_module(module), symbol)
                seed_options = (
                    {} if parameters.get("shuffle") is False else {"random_state": seed}
                )
                reference_split = cls(**parameters, **seed_options)
                native_cls = roles.method_class(method)
                options = {
                    **parameters,
                    **(
                        {"seed": seed}
                        if not method.startswith("splitters.spxy")
                        else {}
                    ),
                }
                reference_y = (
                    y if native_cls.input_requirements()["y"] == "required" else None
                )
                shared_groups = (
                    groups
                    if native_cls.input_requirements()["groups"] == "required"
                    else None
                )
                expected, reference_ms = elapsed(
                    splits, reference_split, x, reference_y, shared_groups
                )
                actual, native_ms = elapsed(
                    splits,
                    native_cls(**options),
                    x,
                    None if reference_y is None else y[:, None],
                    shared_groups,
                )
                ref = declared_run(
                    method,
                    "reference",
                    spec["implementation"],
                    "Python",
                    fields({"heldout_membership": expected}),
                    reference_ms,
                    {"nirs4all": package},
                )
                native = native_run(
                    fields({"heldout_membership": actual}),
                    native_ms,
                    transport="Python ctypes over the C ABI",
                )
                rows.append(
                    case(
                        method,
                        scenario,
                        fixture(x, y, groups),
                        args.revision,
                        [native, ref],
                        parameters=options,
                    )
                )
                if method == "splitters.split_splitter":
                    # Stock twinning takes the first integer from its default_rng(seed).
                    start = int(np.random.default_rng(seed).integers(len(x)))
                    replayed, replay_ms = elapsed(
                        splits,
                        native_cls(**options),
                        x,
                        None,
                        None,
                        draws=[np.array([start], dtype=np.float64)],
                    )
                    anchor = native_run(
                        fields({"heldout_membership": replayed}),
                        replay_ms,
                        transport="Python ctypes over the C ABI with recorded draws",
                    )
                    rows.append(
                        case(
                            method,
                            f"{scenario}-shared-start",
                            fixture(x, y, groups),
                            args.revision,
                            [anchor, ref],
                            parameters=options,
                            start=start,
                        )
                    )
            except ERRORS as error:
                gaps.append(problem(method, scenario, error, reference_id=spec["id"]))
    return document(rows, gaps)
