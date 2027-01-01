"""Fresh operands for the stock reference profiles and original model witnesses."""

import importlib.metadata
import json
import os
import subprocess
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from campaign import ROOT
from lanes import ERRORS, declared_run, problem, reference_by_id
from measure import case, document, elapsed, fields, fixture, native_run


@dataclass
class Comparison:
    method: str
    reference_id: str | None
    scenario: str
    inputs: tuple
    parameters: dict
    native: object
    reference: object | None
    package: str | None = None
    label: str | None = None


REGISTRY_REFERENCES = {
    "models.heads.pls_glm": ("r-plsrglm-plsrglm", "plsRglm", "plsRglm::plsRglm"),
    "models.pls.cppls": (
        "r-r-pls-cppls-with-lower-upper-gamma",
        "pls",
        "R pls::cppls with lower = upper = gamma",
    ),
    "models.sparse.sparse_simpls": (
        "r-r-spls-spls-with-simpls",
        "spls",
        "R spls::spls with SIMPLS",
    ),
}
TREJO = "models.pls.kernel_rosipal_trejo"
TREJO_REFERENCES = {
    "rchemo": ("r-rchemo-kplsr", "rchemo::kplsr", "bilateral"),
    "bigPLSR": (
        "r-bigplsr-rkhs",
        'bigPLSR::pls_fit(algorithm="rkhs", backend="arma")',
        "response_only",
    ),
}
KERNEL = "models.pls.kernel"
COX = "models.heads.pls_cox"
COX_STOCK = "r-survival-coxph-breslow-pls-oscorespls-fit"
FASTPLS = "python-fastpls-gram-simpls"
DETREND = "preprocessing.baselines.detrend"
ASLS = "preprocessing.baselines.asls"
AIRPLS = "preprocessing.baselines.airpls"
KENNARD = "splitters.kennard_stone"
BEADS = "preprocessing.baselines.beads"
BEADS_REFERENCE = "python-pybaselines-baseline-beads"
STOCK = {
    BEADS: (BEADS_REFERENCE,),
    KERNEL: (FASTPLS,),
    COX: (COX_STOCK,),
    DETREND: ("python-pybaselines-baseline-poly",),
    ASLS: ("r-baseline-baseline-als",),
    KENNARD: ("python-astartes-kennard-stone",),
    "augmentation.noise.multiplicative_noise": ("python-uchida-scaling",),
    "filters.x_outlier": (
        "r-robustbase-covmcd",
        "python-sklearn-mincovdet",
        "python-sklearn-x-outlier",
    ),
    "preprocessing.alignment.cow_align": ("octave-authors-cow-m",),
    "preprocessing.alignment.dtw_align": ("python-dtaidistance-dtw-warp",),
    "preprocessing.baselines.modpoly": (
        "r-baseline-baseline-modpolyfit",
        "python-pybaselines-baseline-modpoly-use-original",
    ),
    "preprocessing.baselines.airpls": (
        "octave-authors-airpls-m",
        "r-authors-airpls-r",
        "python-pybaselines-baseline-airpls",
    ),
    "preprocessing.feature_selection.flexible_svd": (
        "python-sklearn-decomposition-truncatedsvd",
    ),
    "preprocessing.orthogonalization.epo": ("python-chemotools-grouped-epo",),
    "preprocessing.orthogonalization.osc": ("python-pyopls-opls",),
    "preprocessing.resampling.resampler": ("python-scipy-interpolate-interp1d",),
    "preprocessing.scaling.normalize": ("python-sklearn-preprocessing-minmaxscaler",),
    "preprocessing.scatter.emsc": ("r-emsc-emsc",),
    "preprocessing.scatter.msc": ("r-prospectr-msc", "r-pls-msc"),
    "preprocessing.signal_conversion.to_absorbance": (
        "python-chemotools-to-absorbance",
    ),
    "preprocessing.signal_conversion.from_absorbance": (
        "python-chemotools-from-absorbance",
    ),
    "preprocessing.transfer.direct_standardization": ("r-specproc-ds",),
    "preprocessing.transfer.piecewise_direct_standardization": ("r-specproc-pds",),
    "preprocessing.transfer.slope_bias": ("r-specproc-slope-bias",),
    "splitters.spxy": ("octave-ios-spxy",),
    "preprocessing.resampling.axis_unit_conversion": (
        "python-astropy-units-spectral-physical-axis-conversion",
    ),
    "preprocessing.alignment.icoshift_align": (
        "octave-authors-icoshift-3-0",
        "python-pyicoshift",
    ),
}
ORIGINALS = {
    "aom_pop.aom_chain_screen_refit",
    "aom_pop.aom_staged_chain_campaign",
    "models.ensembles.boosting_pls",
    "models.ensembles.moment_stack",
    "models.multiblock.mir_pls",
    "models.regularized.continuum_regression",
    "models.sparse.fused_sparse_pls",
    "selection.emcuve",
    "selection.scars",
    "selection.st",
    "utilities.transfer_metrics",
}


def r_version(package):
    return subprocess.check_output(
        [
            os.environ["N4M_RSCRIPT"],
            "--vanilla",
            "-e",
            f'cat(utils::packageDescription("{package}", fields = "Version"))',
        ],
        text=True,
        timeout=30,
    ).strip()


def installed_version(package, language):
    if language == "R":
        return r_version(package)
    return importlib.metadata.version(package)


def predict(method, params, x, y, query, **inputs):
    from n4m.roles import method_class

    return np.asarray(
        method_class(method)(**params).fit(x, y, **inputs).predict(query)
    ).reshape(len(query), -1)


def model_cases():
    from benchmarks.cross_binding.qualify_registry_predictions import cases

    for source in cases(extended_models=True):
        if source.method not in REGISTRY_REFERENCES:
            continue
        identity, package, label = REGISTRY_REFERENCES[source.method]
        x, y, query = source.train, source.target, source.evaluate
        yield Comparison(
            source.method,
            identity,
            source.scenario,
            (x, y, query),
            source.params,
            partial(predict, source.method, source.params, x, y, query),
            source.reference,
            package,
            label,
        )


def trejo_cases(operands=None):
    rng = np.random.default_rng(5157)
    x = rng.normal(size=(28, 4))
    y = np.column_stack((x[:, 0] + x[:, 1] ** 2, x[:, 2] - x[:, 3] * x[:, 1]))
    query = rng.normal(size=(7, 4))

    if operands is not None:
        x, y, query = operands

    def stock(package, kernel, count, opts, target):
        result = subprocess.run(
            [
                os.environ["N4M_RSCRIPT"],
                "--vanilla",
                ROOT / "benchmarks/cross_binding/tests/conventions_published.R",
                "kernel",
                package,
                kernel,
                str(count),
                *(str(opts[k]) for k in ("gamma", "coef0", "degree")),
            ],
            input=json.dumps(
                {"X": x.tolist(), "y": target.tolist(), "test": query.tolist()}
            ),
            text=True,
            capture_output=True,
            timeout=60,
            check=True,
        )
        return json.loads(result.stdout)

    designs = (
        ("linear", 1, 1),
        ("linear", 2, 2),
        ("rbf", 1, 3),
        ("rbf", 2, 1),
        ("rbf", 2, 3),
        ("polynomial", 2, 2),
    )
    for package, (identity, label, deflation) in TREJO_REFERENCES.items():
        for kernel, outputs, count in designs:
            target = y[:, :outputs]
            opts = dict(
                kernel=kernel,
                n_components=count,
                gamma=0.21,
                coef0=0.65,
                degree=2,
                deflation=deflation,
            )
            yield Comparison(
                TREJO,
                identity,
                f"{package}-{kernel}-{outputs}y-{count}lv",
                (x, target, query),
                opts,
                partial(predict, TREJO, opts, x, target, query),
                partial(stock, package, kernel, count, opts, target),
                package,
                label,
            )


def stock_fastpls(x, y, query, parameters):
    request = {
        "x": x.tolist(),
        "y": y.tolist(),
        "query": query.tolist(),
        "params": parameters,
    }
    executable = os.environ["CAMPAIGN_FASTPLS_PYTHON"]
    site = os.environ["CAMPAIGN_FASTPLS_BASE_SITE"]
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": f"{os.environ['CAMPAIGN_CONDA']}/lib",
        "PYTHONPATH": site,
    }
    output = json.loads(
        subprocess.check_output(
            [executable, Path(__file__).with_name("fastpls_stock.py")],
            input=json.dumps(request),
            text=True,
            env=env,
        )
    )
    if output["version"] != "0.1.0":
        raise ValueError(f"Expected fastPLS 0.1.0, found {output['version']}")
    return np.asarray(output["values"]), output["version"]


def cox_stock(x, y, query, components):
    program = """
args <- commandArgs(trailingOnly = TRUE)
source(args[[1L]], local = TRUE)
job <- jsonlite::fromJSON(file("stdin"))
fitted <- fit_pls_cox_reference(job$x, job$y[, 1L], job$y[, 2L], job$components)
cat(jsonlite::toJSON(predict_pls_cox_reference(fitted, job$query), digits = 17))
"""
    source = (
        ROOT / "benchmarks/cross_binding/qualification_drivers/r_pls_cox_reference.R"
    )
    values = subprocess.check_output(
        [os.environ["N4M_RSCRIPT"], "--vanilla", "-e", program, str(source)],
        input=json.dumps(
            {
                "x": x.tolist(),
                "y": y.tolist(),
                "query": query.tolist(),
                "components": components,
            }
        ),
        text=True,
    )
    return np.asarray(json.loads(values))


def supplemental_stock_cases():
    from pybaselines import Baseline

    from benchmarks.cross_binding.model_references.heads import (
        native_cox,
        survival_data,
    )
    from benchmarks.cross_binding.published_references import baselines, splitters
    from benchmarks.cross_binding.published_references.scenarios import (
        SCENARIO_IDS,
        scenario_data,
    )

    def compare(method, identity, scenario, inputs, params, actual, expected, package):
        spec = reference_by_id(method, identity)
        return Comparison(
            method,
            identity,
            scenario,
            inputs,
            params,
            actual,
            expected,
            package,
            spec["implementation"],
        )

    def polynomial(query, order):
        baseline = Baseline()
        return np.stack(
            [row - baseline.poly(row, poly_order=order)[0] for row in query]
        )

    def split_result(split):
        train, test = split
        return {"training_order": train, "test_membership": np.sort(test)}

    for scenario in SCENARIO_IDS:
        x, query = scenario_data(scenario)
        for lam in (10.0, 100.0):
            params = {"lam": lam, "p": 0.02, "max_iter": 25}
            yield compare(
                ASLS,
                STOCK[ASLS][0],
                f"{scenario}-r-als-lambda-{lam:g}",
                (x, query),
                params,
                partial(baselines.native_baseline, "AsLS", x, query, **params),
                lambda q=query, p=params: baselines.asls_baseline(q, **p).outputs[
                    "corrected"
                ],
                "baseline",
            )
        for order in range(4):
            params = {"polyorder": order}
            yield compare(
                DETREND,
                STOCK[DETREND][0],
                f"{scenario}-baseline-poly-{order}",
                (x, query),
                params,
                partial(baselines.native_baseline, "Detrend", x, query, **params),
                partial(polynomial, query, order),
                "pybaselines",
            )
        channels = np.linspace(0.0, 1.0, query.shape[1])
        smooth = np.array(
            [
                0.03
                + trend * channels
                + 0.02 * np.exp(-(((channels - 0.65) / 0.16) ** 2))
                for trend in (0.08, 0.04, 0.02)
            ]
        )
        for lam in (10.0, 100.0):
            common = {"lam": lam, "max_iter": 12, "tol": 0.001}
            params = {**common, "edge_fraction": 0.0, "edge_weight": 0.0}
            yield compare(
                AIRPLS,
                STOCK[AIRPLS][2],
                f"{scenario}-pybaselines-airpls-lambda-{lam:g}",
                (smooth,),
                params,
                partial(baselines.native_baseline, "AirPLS", smooth, smooth, **params),
                partial(baselines.pybaselines_baseline, "airpls", smooth, **common),
                "pybaselines",
            )
        fraction = 0.25
        train_size = splitters.training_count(len(x), fraction)
        yield compare(
            KENNARD,
            STOCK[KENNARD][0],
            f"{scenario}-astartes",
            (x,),
            {"test_size": fraction, "reference_train_size": train_size},
            lambda data=x, test_size=fraction: split_result(
                splitters.native_split("KennardStone", data, test_size=test_size)
            ),
            lambda data=x, count=train_size: split_result(
                splitters.kennard_stone_astartes(data, count)
            ),
            "astartes",
        )

    for seed, rounded in ((81, False), (82, True)):
        x, y, query = survival_data(seed, rounded=rounded)
        for count in (1, 2, 3):
            yield compare(
                COX,
                COX_STOCK,
                f"survival-coxph-{seed}-{count}lv",
                (x, y, query),
                {"n_components": count, "ties": "breslow"},
                lambda x=x, y=y, q=query, k=count: native_cox(x, y, q, k)[
                    "predictions"
                ],
                partial(cox_stock, x, y, query, count),
                "survival",
            )

    for seed in (12, 72):
        rng = np.random.default_rng(seed)
        x, query = rng.normal(size=(27, 8)), rng.normal(size=(9, 8))
        y = (np.sin(x[:, 0]) + 0.3 * x[:, 2] + rng.normal(0.0, 0.02, len(x))).reshape(
            -1, 1
        )
        for kernel in ("linear", "rbf", "polynomial"):
            for count in (1, 2, 3):
                common = {
                    "kernel": kernel,
                    "n_components": count,
                    "gamma": 0.12,
                    "degree": 2,
                }
                params = {**common, "coef0": 0.8}
                yield compare(
                    KERNEL,
                    FASTPLS,
                    f"fastpls-{seed}-{kernel}-{count}lv",
                    (x, y, query),
                    params,
                    partial(predict, KERNEL, params, x, y, query),
                    partial(stock_fastpls, x, y, query, {**common, "offset": 0.8}),
                    "fastPLS",
                )


def stock_cases(*, sampled=None, signal_sample=None):
    from n4m import roles

    from benchmarks.cross_binding.published_references import (
        alignment,
        baselines,
        s20b,
        scatter,
    )
    from benchmarks.cross_binding.published_references.scenarios import (
        SCENARIO_IDS,
        scenario_data,
    )
    from benchmarks.cross_binding.published_references.splitters import training_count
    from benchmarks.cross_binding.published_references.transfer import native_transfer
    from benchmarks.cross_binding.spectral_live_evidence import (
        BEADS_PARAMS,
        beads_input,
        native_beads,
    )

    yield from supplemental_stock_cases()

    from lanes import reference_model

    from benchmarks.cross_binding import diagnostic_live_cases as live

    primary = reference_model.declaration(live.RELATIVE_GAIN)["primary"]
    for count in (7, 37, 128):
        for distribution in ("normal", "student"):
            rng = np.random.default_rng(763)
            base = np.exp(rng.uniform(-14, 14, size=count))
            noise = (
                rng.normal(size=count)
                if distribution == "normal"
                else rng.standard_t(3, size=count)
            )
            data = np.column_stack(
                (
                    base,
                    base * np.exp(0.45 * noise),
                    np.exp(rng.uniform(-8, -5, size=count)),
                )
            )
            yield Comparison(
                live.RELATIVE_GAIN,
                primary["id"],
                f"{distribution}-{count}-pairs",
                (data,),
                {},
                partial(live.binding, live.RELATIVE_GAIN, data, None, {}),
                partial(live.relative_gain_array, data),
                "statsmodels",
                primary["implementation"],
            )

    def stock(
        method, scenario, inputs, params, actual, expected, package, *, secondary=False
    ):
        identity = STOCK[method][int(secondary)]
        spec = reference_by_id(method, identity)
        return Comparison(
            method,
            identity,
            scenario,
            inputs,
            params,
            actual,
            expected,
            package,
            spec["implementation"],
        )

    for scenario in SCENARIO_IDS:
        fit, query = scenario_data(scenario)
        yield stock(
            "preprocessing.scatter.msc",
            f"{scenario}-prospectr",
            (fit, query),
            {"reference": "calibration mean"},
            partial(scatter.native_msc, fit, query),
            lambda x=fit, q=query: scatter.msc_prospectr(x, q).outputs["corrected"],
            "prospectr",
        )
        yield stock(
            "preprocessing.scatter.msc",
            f"{scenario}-pls",
            (fit, query),
            {"reference": "calibration mean"},
            partial(scatter.native_msc, fit, query),
            lambda x=fit, q=query: scatter.msc_pls(x, q).outputs["corrected"],
            "pls",
            secondary=True,
        )
        yield stock(
            "preprocessing.scatter.emsc",
            f"{scenario}-degree-2",
            (fit, query),
            {"degree": 2, "reference": "calibration mean"},
            partial(scatter.native_emsc, fit, query, degree=2),
            lambda x=fit, q=query: scatter.emsc_package(x, q, degree=2).outputs[
                "corrected"
            ],
            "EMSC",
        )
        params = dict(
            polyorder=2, max_iter=250, tol=0.001, reference_spectrum="original"
        )
        for secondary, stop in ((False, "spectrum_change"), (True, "baseline_change")):
            options = {**params, "stop_rule": stop}
            yield stock(
                "preprocessing.baselines.modpoly",
                f"{scenario}-{'pybaselines' if secondary else 'r-baseline'}",
                (fit, query),
                options,
                partial(baselines.native_baseline, "ModPoly", fit, query, **options),
                partial(baselines.pybaselines_baseline, "modpoly", query, **options)
                if secondary
                else lambda q=query: baselines.modpoly_baseline(
                    q, degree=2, tol=0.001, rep=250
                ).outputs["corrected"],
                "pybaselines" if secondary else "baseline",
                secondary=secondary,
            )

        for order, lam in ((1, 10.0), (2, 1.0)):
            options = dict(
                lam=lam,
                max_iter=7,
                difference_order=order,
                **(
                    {"preset": "authors_r"}
                    if order == 1
                    else {"endpoint_mode": "adaptive_endpoints"}
                ),
            )
            yield stock(
                "preprocessing.baselines.airpls",
                f"{scenario}-authors-r-order-{order}",
                (fit, query),
                options,
                partial(baselines.native_baseline, "AirPLS", fit, query, **options),
                lambda q=query, l=lam, o=order: baselines.airpls_authors_r(
                    q, lam=l, itermax=8, differences=o
                ).outputs["corrected"],
                None,
                secondary=True,
            )

    # Smooth spectra with the authors' endpoint weights and a well-conditioned penalty.
    fit, query = scenario_data("pls-reflectance-wide-v1")
    for lam in (10.0, 100.0):
        options = dict(
            lam=lam,
            max_iter=50,
            tol=0.001,
            edge_fraction=0.1,
            edge_weight=0.05,
            preset="authors_m",
        )
        yield stock(
            "preprocessing.baselines.airpls",
            f"reflectance-authors-m-lam-{lam:g}",
            (fit, query),
            options,
            partial(baselines.native_baseline, "AirPLS", fit, query, **options),
            lambda l=lam, q=query: baselines.airpls_authors_matlab(
                q, lam=l, itermax=51, wep=0.1, p=0.05
            ).outputs["corrected"],
            None,
        )

    from parity.scripts.airpls_precision_diagnostic import SCENARIOS

    for key, scenario in SCENARIOS.items():
        fit, query = scenario_data(scenario)
        options = dict(
            lam=4000.0, max_iter=50, tol=0.001, edge_fraction=0.1, edge_weight=0.05
        )
        yield stock(
            AIRPLS,
            f"airpls-authors-m-lam-4000-{key}",
            (fit, query),
            options,
            partial(baselines.native_baseline, "AirPLS", fit, query, **options),
            lambda q=query: baselines.airpls_authors_matlab(
                q, lam=4000.0, itermax=51, wep=0.1, p=0.05
            ).outputs["corrected"],
            None,
        )

    rng_cow = np.random.default_rng(4)
    for width, interval_size, slack in ((60, 10, 3), (47, 8, 2), (115, 11, 5)):
        if signal_sample:
            data = signal_sample(24, width)
            target, spectra = data[0], data[1:]
        else:
            target = rng_cow.normal(size=width)
            spectra = rng_cow.laplace(size=(4, width))
        options = {"interval_size": interval_size, "max_shift": slack}
        yield stock(
            "preprocessing.alignment.cow_align",
            f"unstructured-{width}-channels",
            (target, spectra),
            options,
            partial(
                alignment.native_alignment,
                "CorrelationOptimizedWarping",
                target,
                spectra,
                **options,
            ),
            lambda t=target, x=spectra, w=interval_size, s=slack: alignment.cow_authors(
                t, x, segment=w + 1, slack=s
            ).outputs["corrected"],
            None,
        )

    for profile in ("gaussian", "laplace", "uniform"):
        x = signal_sample(12, 120) if signal_sample else beads_input(profile)
        yield stock(
            BEADS,
            profile,
            (x,),
            BEADS_PARAMS,
            lambda x=x: x - native_beads(x, BEADS_PARAMS),
            partial(s20b.beads_baseline_with_condition, x, **BEADS_PARAMS),
            "pybaselines",
        )

    rng = np.random.default_rng(42)
    axis = 2 * np.arange(30, dtype=float)
    x = axis + rng.uniform(-0.2, 0.2, (4, 30))
    if signal_sample:
        data = signal_sample(18, 30)
        axis, x = data[0], data[1:]
    yield stock(
        "preprocessing.alignment.dtw_align",
        "separated-grid",
        (axis, x),
        {},
        partial(alignment.native_alignment, "DynamicTimeWarpingAlignment", axis, x),
        partial(s20b.dtw_warp, axis, x),
        "dtaidistance",
    )

    for shape, count in (((18, 8), 3), ((8, 18), 2), ((24, 12), 4)):
        x, query = rng.normal(size=shape), rng.normal(size=(5, shape[1]))

        if sampled and shape[0] >= 10:
            data = sampled(shape[0] + 5, shape[1])
            x, query = data[:-5], data[-5:]

        def svd(x=x, query=query, count=count):
            from sklearn.decomposition import TruncatedSVD

            return (
                TruncatedSVD(n_components=count, algorithm="arpack", random_state=20)
                .fit(x)
                .transform(query)
            )

        yield stock(
            "preprocessing.feature_selection.flexible_svd",
            f"{shape[0]}x{shape[1]}-{count}",
            (x, query),
            {"n_components": count, "sign_orientation": "right"},
            lambda x=x, query=query, count=count: (
                roles.FlexibleSVD(n_components=count, sign_orientation="right")
                .fit(x)
                .transform(query)
            ),
            svd,
            "scikit-learn",
        )

    x = rng.normal(size=(16, 8))
    y = x[:, :3].sum(axis=1) + rng.normal(0, 0.1, len(x))
    x, y = np.concatenate((x, -x)), np.concatenate((y, -y))
    query = rng.normal(size=(6, 8))

    if sampled:
        data = sampled(38, 8)
        x, query = data[:-6], data[-6:]
        x = x - x.mean(axis=0)
        y = x[:, :3].sum(axis=1)
        query = x

    def osc(x=x, y=y, query=query):
        from pyopls import OPLS

        return OPLS(n_components=1, scale=False).fit(x, y).transform(query)

    yield stock(
        "preprocessing.orthogonalization.osc",
        "centered",
        (x, y, query),
        {"n_components": 1, "scale": False},
        lambda x=x, y=y, query=query: (
            roles.OSC(n_components=1, scale=False).fit(x, y).transform(query)
        ),
        osc,
        "pyopls",
    )

    groups = np.repeat(np.arange(12), 4)
    x = rng.normal(size=(48, 30)) + 3 * np.outer(
        rng.uniform(-1, 1, 48), np.sin(np.linspace(0, 3, 30))
    )
    query = rng.normal(size=(6, 30)) + 1
    if sampled:
        x = sampled(48, 30)
        query = x
    yield stock(
        "preprocessing.orthogonalization.epo",
        "groups",
        (x, groups, query),
        {"n_components": 2, "scale": True, "differences": "groups"},
        lambda x=x, groups=groups, query=query: (
            roles.EPO(scale=True, n_components=2, differences="groups")
            .fit(x, groups=groups)
            .transform(query)
        ),
        partial(s20b.grouped_epo, x, groups, query, 2),
        "chemotools",
    )

    axis = np.array([1000.0, 1095.0, 1309.0, 1441.0, 1720.0])
    target = np.array([1021.0, 1100.0, 1319.0, 1610.0])
    x = np.random.default_rng(517).normal(size=(4, axis.size))
    if sampled:
        x = sampled(24, len(axis))
    # Descending wavenumbers, the order of FT-NIR files.
    falling = np.array([9800.0, 9000.0, 7600.0, 6900.0, 5800.0])
    lower = np.array([9700.0, 8900.0, 7500.0, 6100.0])
    for case, kind, axis, target, unit in (
        ("linear", "linear", axis, target, "nm"),
        ("nearest", "nearest", axis, target, "nm"),
        ("cubic", "cubic", axis, target, "nm"),
        ("descending-axis", "cubic", falling, lower, "cm-1"),
    ):
        opts = {
            "method": kind,
            "target_wavelengths": target.tolist(),
            "axis_unit": unit,
        }

        def resample(kind=kind, axis=axis, x=x, target=target):
            from scipy.interpolate import interp1d

            return interp1d(axis, x, axis=1, kind=kind)(target)

        yield stock(
            "preprocessing.resampling.resampler",
            case,
            (x, axis, target),
            opts,
            lambda opts=opts, x=x, axis=axis: (
                roles.Resampler(**opts).fit(x, axis=axis).transform(x)
            ),
            resample,
            "scipy",
        )

    x = np.array([[1.0, 5.0, -7.0], [3.0, 5.0, -6.0], [2.0, 5.0, -4.0]])
    query = np.array([[0.0, 6.0, -8.0], [4.0, 3.0, -1.0]])

    if sampled:
        data = sampled(32, 120)
        x, query = data[:-6], data[-6:]

    def normalize(x=x, query=query):
        from sklearn.preprocessing import MinMaxScaler

        return MinMaxScaler(feature_range=(-3, 6), clip=False).fit(x).transform(query)

    yield stock(
        "preprocessing.scaling.normalize",
        "range-and-constant",
        (x, query),
        {"feature_min": -3, "feature_max": 6},
        lambda x=x, query=query: (
            roles.Normalize(feature_min=-3, feature_max=6).fit(x).transform(query)
        ),
        normalize,
        "scikit-learn",
    )

    x = rng.uniform(0.002, 0.99, size=(5, 8))
    if sampled:
        x = sampled(24, 120)
    for prefix, role, start, end in (
        ("to", roles.ToAbsorbance, "transmittance", "absorbance"),
        ("from", roles.FromAbsorbance, "absorbance", "transmittance"),
    ):
        yield stock(
            f"preprocessing.signal_conversion.{prefix}_absorbance",
            start,
            (x,),
            {"is_percent": False},
            lambda role=role, x=x: role(is_percent=False).fit(x).transform(x),
            partial(s20b.absorbance_conversion, x, start, end),
            "chemotools",
        )

    for operation, name, model, width, radius in (
        ("ds", "direct_standardization", "DirectStandardization", 8, None),
        (
            "pds",
            "piecewise_direct_standardization",
            "PiecewiseDirectStandardization",
            20,
            1,
        ),
        ("slope_bias", "slope_bias", "SlopeBiasCorrection", 1, None),
    ):
        x, query = rng.normal(size=(32, width)), rng.laplace(size=(5, width))
        if sampled:
            data = sampled(37, width)
            x, query = data[:-5], data[:-5]
        opts = dict(fit_intercept=True, ridge=0)
        if operation == "ds":
            target = x @ rng.normal(size=(width, width))
        elif operation == "pds":
            target = x * rng.normal(size=width) + 0.4 * np.roll(x, 1, axis=1)
            opts["window_size"] = 2 * radius + 1
        else:
            target = 1.4 * x
            opts = {}
        target += rng.normal(size=width)

        def specproc(op=operation, x=x, target=target, query=query, radius=radius):
            return s20b.specproc_transfer(op, x, target, query, radius=radius).outputs[
                "corrected"
            ]

        yield stock(
            f"preprocessing.transfer.{name}",
            operation,
            (x, target, query),
            opts,
            (
                lambda x=x, target=target, query=query: (
                    roles.SlopeBiasCorrection().fit(x, target).transform(query)
                )
            )
            if operation == "slope_bias"
            else partial(native_transfer, model, x, target, query, **opts),
            specproc,
            "specProc",
        )
    x, y = rng.normal(size=(40, 8)), rng.normal(size=(40, 2))
    if sampled:
        x = sampled(40, 120)
        y = x[:, [12, 87]]
    yield stock(
        "splitters.spxy",
        "two-responses",
        (x, y),
        {"test_size": 0.25},
        lambda x=x, y=y: dict(
            zip(
                ("train", "test"),
                next(iter(roles.SPXY(test_size=0.25).split(x, y))),
                strict=True,
            )
        ),
        lambda x=x, y=y: dict(
            zip(
                ("train", "test"),
                s20b.spxy(x, y, training_count(len(x), 0.25)),
                strict=True,
            )
        ),
        None,
    )

    axis = np.array([1010.0, 1600.0, 1341.0, 2102.0])
    x = np.arange(1.0, 9.0).reshape(2, 4)

    if sampled:
        x = sampled(32, 4)

    if signal_sample:
        axis = np.sort(axis)
        x = signal_sample(24, 4)

    def astropy_axis(axis=axis, x=x):
        from astropy import units

        output = (axis * units.nm).to_value(
            units.cm**-1, equivalencies=units.spectral()
        )
        order = np.argsort(output)
        return {"values": x[:, order], "axis": output[order]}

    def native_axis(axis=axis, x=x):
        fitted = roles.AxisUnitConversion(source_unit="nm", target_unit="cm-1").fit(
            x, axis=axis
        )
        result = fitted.transform(x)
        return {"values": result, "axis": fitted.fit_result_["axis"].ravel()}

    yield stock(
        "preprocessing.resampling.axis_unit_conversion",
        "nm-cm-1",
        (x, axis),
        {"source_unit": "nm", "target_unit": "cm-1"},
        native_axis,
        astropy_axis,
        "astropy",
    )

    from n4m._errors import N4MError

    from benchmarks.cross_binding.tests.test_published_references_baselines import (
        PAPER_RULE,
    )

    calibration, evaluation = scenario_data("pls-normal-tall-v1")

    def airpls_native_solved(calibration=calibration, evaluation=evaluation):
        solved = []
        for row in evaluation:
            try:
                baselines.native_baseline(
                    "AirPLS", calibration, row[None, :], **PAPER_RULE
                )
            except N4MError as error:
                if "NUMERICAL_FAILURE" not in str(error):
                    raise
                solved.append(0)
            else:
                solved.append(1)
        return {"rows_solved": np.array(solved, dtype=np.int64)}

    def airpls_stock_solved(evaluation=evaluation):
        run = baselines.airpls_authors_matlab(
            evaluation, lam=4000.0, itermax=51, wep=0.0, p=0.0
        )
        return {"rows_solved": baselines.rows_solved(run).astype(np.int64)}

    yield stock(
        "preprocessing.baselines.airpls",
        "airpls-singular-cholesky",
        (calibration, evaluation),
        dict(PAPER_RULE),
        airpls_native_solved,
        airpls_stock_solved,
        None,
    )

    from benchmarks.cross_binding.tests.test_published_references_alignment import (
        ICOSHIFT_CASES,
        _icoshift_data,
    )

    for scenario in ICOSHIFT_CASES:
        if scenario.startswith("peaks"):
            continue
        reference, query, length, lag = _icoshift_data(scenario)
        yield stock(
            "preprocessing.alignment.icoshift_align",
            f"icoshift-defect-{scenario}",
            (reference, query),
            {"interval_size": length, "max_shift": lag, "preset": "icoshift_octave"},
            partial(
                alignment.native_alignment,
                "IcoshiftAlignment",
                reference,
                query,
                interval_size=length,
                max_shift=lag,
                preset="icoshift_octave",
            ),
            lambda r=reference, q=query, length=length, lag=lag: (
                alignment.icoshift_authors(
                    r, q, interval=length, max_shift=lag
                ).outputs["corrected"]
            ),
            None,
        )

        options = dict(interval_size=length, max_shift=lag, tail_mode="keep_last")
        yield stock(
            "preprocessing.alignment.icoshift_align",
            f"icoshift-pyicoshift-{scenario}",
            (reference, query),
            options,
            partial(
                alignment.native_alignment,
                "IcoshiftAlignment",
                reference,
                query,
                **options,
            ),
            partial(
                alignment.icoshift_python,
                reference,
                query,
                interval=length,
                max_shift=lag,
            ),
            "pyicoshift",
            secondary=True,
        )

    anchor, x, interval, shift = _icoshift_data("peaks-64-interval-16-shift-3")
    opts = {"interval_size": interval, "max_shift": shift}
    common = (
        "preprocessing.alignment.icoshift_align",
        "translated-peaks",
        (anchor, x),
        dict(opts, preset="icoshift_octave"),
    )
    yield stock(
        *common,
        partial(
            alignment.native_alignment, "IcoshiftAlignment", anchor, x, **common[3]
        ),
        lambda: alignment.icoshift_authors(
            anchor, x, interval=interval, max_shift=shift
        ).outputs["corrected"],
        None,
    )
    yield stock(
        *common[:1],
        "translated-peaks-pyicoshift",
        common[2],
        {**opts, "tail_mode": "keep_last"},
        partial(
            alignment.native_alignment,
            "IcoshiftAlignment",
            anchor,
            x,
            tail_mode="keep_last",
            **opts,
        ),
        partial(
            alignment.icoshift_python, anchor, x, interval=interval, max_shift=shift
        ),
        "pyicoshift",
        secondary=True,
    )


def as_fields(value):
    return fields(value if isinstance(value, dict) else {"values": value})


def recorded_stock(args):
    from n4m.roles import XOutlierFilter, method_class

    from benchmarks.cross_binding import mcd_profiles as mcd
    from benchmarks.cross_binding.qualify_selector_published import band_data
    from benchmarks.cross_binding.stochastic_augmentation_references import (
        UCHIDA_REV,
        uchida_scaling,
    )

    rows, gaps = [], []

    def matched(method, scenario, identity, arrays, params, actual, expected, versions):
        declared = reference_by_id(method, identity)
        native, native_ms = actual
        reference, reference_ms = expected
        ref = declared_run(
            method,
            "reference",
            declared["implementation"],
            declared["language"],
            fields(reference),
            reference_ms,
            versions,
        )
        if ref["reference_id"] != identity:
            raise ValueError(f"{identity}: actual versions {versions} do not match")
        rows.append(
            case(
                method,
                scenario,
                fixture(*arrays),
                args.revision,
                [
                    native_run(
                        fields(native), native_ms, transport="C ABI with recorded draws"
                    ),
                    ref,
                ],
                parameters=params,
            )
        )

    method = "augmentation.noise.multiplicative_noise"
    identity = STOCK[method][0]
    x, _ = band_data(52, 13, 30)
    for sigma in (0.01, 0.4):
        scenario = f"current-uchida-gain-{sigma:g}"
        try:
            (reference, draws), ms = elapsed(uchida_scaling, x, sigma, 73)
            params = {"sigma_gain": sigma}
            values, native_ms = elapsed(
                method_class(method)(**params).augment, x, draws=draws
            )
            matched(
                method,
                scenario,
                identity,
                (x, *draws),
                params,
                ({"values": values}, native_ms),
                ({"values": reference}, ms),
                {"commit": UCHIDA_REV},
            )
        except ERRORS as error:
            gaps.append(
                problem(method, scenario, error, reference_id=identity, required=True)
            )

    method = "filters.x_outlier"
    keys = (
        "raw_support",
        "raw_scatter",
        "correction_factors",
        "reweight_support",
        "scatter",
        "distances",
        "mask",
    )
    for name, data, fraction, alpha in mcd.cases():
        for use_r in (True, False):
            identity = STOCK[method][int(not use_r)]
            scenario = f"current-mcd-{name}-{'robustbase' if use_r else 'sklearn'}"
            params = {
                "method": "robust_mahalanobis",
                "mcd_input": "raw_support",
                "preset": "robustbase_0_99" if use_r else "sklearn_1_9",
            }
            try:
                if use_r:
                    params.update(mcd_alpha=alpha, mcd_finite_sample_correction=True)
                    reference, ms = elapsed(
                        mcd.robustbase_reference,
                        data,
                        alpha,
                        True,
                        os.environ["N4M_RSCRIPT"],
                    )
                    versions = {"robustbase": r_version("robustbase")}
                else:
                    if fraction is not None:
                        params["mcd_support_fraction"] = fraction
                    reference, ms = elapsed(mcd.sklearn_reference, data, fraction)
                    versions = {"scikit-learn": reference["version"]}

                def native(data=data, params=params, reference=reference):
                    fit = XOutlierFilter(**params).fit(
                        data, draws=[reference["raw_support"]]
                    )
                    result = {**fit.fit_result_, "mask": fit.get_mask(data)}
                    return {
                        key: np.asarray(result[key]).reshape(np.shape(reference[key]))
                        for key in keys
                    }

                matched(
                    method,
                    scenario,
                    identity,
                    (data, reference["raw_support"]),
                    params,
                    elapsed(native),
                    ({key: reference[key] for key in keys}, ms),
                    versions,
                )
            except ERRORS as error:
                gaps.append(
                    problem(
                        method, scenario, error, reference_id=identity, required=True
                    )
                )
    return document(rows, gaps)


def xoutlier_secondary(args):
    from n4m.roles import XOutlierFilter

    from benchmarks.cross_binding.stochastic_defect_references import (
        ATOL,
        RTOL,
        isolation_case,
        isolation_reference,
        lof_case,
        lof_reference,
    )

    method = "filters.x_outlier"
    identity = "python-sklearn-x-outlier"
    spec = reference_by_id(method, identity)
    rows, gaps = [], []
    for algorithm, inputs, stock, options in (
        (
            "isolation_forest",
            isolation_case(),
            isolation_reference,
            {"n_estimators": 16},
        ),
        ("lof", lof_case(), lof_reference, {"preset": "sklearn_1_9"}),
    ):
        scenario = f"sklearn-{algorithm}-score-brackets"
        try:
            scores, ref_ms = elapsed(stock, inputs)
            targets = np.asarray([0, len(inputs) - 1])
            target_scores = scores[targets]
            budget = ATOL + RTOL * np.abs(target_scores)
            thresholds = np.column_stack(
                (target_scores - budget, target_scores + budget)
            )

            def masks():
                return [
                    [
                        bool(
                            XOutlierFilter(method=algorithm, threshold=value, **options)
                            .fit(inputs)
                            .get_mask(inputs)[target]
                        )
                        for value in bounds
                    ]
                    for target, bounds in zip(targets, thresholds, strict=True)
                ]

            observed, native_ms = elapsed(masks)
            reference_mask = target_scores[:, None] <= thresholds
            actual = native_run(
                fields({"membership": observed}),
                native_ms,
                transport="Python ctypes over the C ABI",
            )
            ref = declared_run(
                method,
                "reference",
                spec["implementation"],
                "Python",
                fields({"membership": reference_mask}),
                ref_ms,
                {"scikit-learn": importlib.metadata.version("scikit-learn")},
            )
            rows.append(
                case(
                    method,
                    scenario,
                    fixture(inputs, targets, thresholds),
                    args.revision,
                    [actual, ref],
                    options=options,
                    algorithms={"native": algorithm, "reference": stock.__name__},
                    thresholds=thresholds.tolist(),
                    reference_scores=target_scores.tolist(),
                )
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, reference_id=identity))
    return document(rows, gaps)


def measure(args, comparisons):
    from capture_host_inputs import measured, plan

    rows, gaps = [], []
    for spec in comparisons:
        try:
            actual, native_ms, captures = measured(spec.method, spec.native)
            native = native_run(
                as_fields(actual), native_ms, transport="Python ctypes over the C ABI"
            )
            runs = [native]
            if spec.reference:
                declared = reference_by_id(spec.method, spec.reference_id)
                language = declared["language"]
                version = (
                    installed_version(spec.package, language)
                    if spec.package and spec.reference_id != FASTPLS
                    else None
                )
                expected, reference_ms = elapsed(spec.reference)
                if spec.reference_id == FASTPLS:
                    expected, version = expected
                if spec.method == BEADS:
                    expected, kappa = expected
                    expected = {
                        "values": expected.tolist(),
                        "dtype": "float64",
                        "normal_system_kappa_2": kappa,
                    }
                    native["conditioning_inputs"] = {
                        "input_max_abs": float(np.abs(spec.inputs[0]).max())
                    }
                else:
                    expected = as_fields(expected)
                versions = {spec.package: version} if version else {}
                if spec.reference_id == "r-chillr-rpd" and version == "NA":
                    # The stock driver verified the archived source digest before returning.
                    versions = {"chillR": "0.77"}
                if spec.reference_id == "octave-authors-icoshift-3-0":
                    versions = {"archive_release": "3.0"}
                if spec.reference_id == "octave-ios-spxy":
                    # The stock source is SHA-verified by the adapter before invocation.
                    versions = {
                        "source_commit": "65736004cf246d384de4fa52bf6e128c800f5c85"
                    }
                ref = declared_run(
                    spec.method,
                    "reference",
                    spec.label,
                    language,
                    expected,
                    reference_ms,
                    versions,
                )
                if ref["reference_id"] != spec.reference_id:
                    raise ValueError(
                        f"{spec.label}: found version {versions}, expected {declared.get('version')}"
                    )
                runs.append(ref)
            row = case(
                spec.method,
                f"current-{spec.scenario}",
                fixture(*spec.inputs),
                args.revision,
                runs,
                fit=spec.inputs[0],
                parameters=spec.parameters,
            )
            observed = actual if isinstance(actual, dict) else {"values": actual}
            numeric = {
                name: array
                for name, array in observed.items()
                if np.asarray(array).dtype.kind in "biuf"
            }
            if host_plan := plan(captures, numeric, numeric):
                row["host_replay"] = host_plan
            rows.append(row)
        except ERRORS as error:
            gaps.append(
                problem(
                    spec.method, spec.scenario, error, reference_id=spec.reference_id
                )
            )
    return document(rows, gaps)


def diagnostics(args, sampled=None):
    from n4m.roles import method_class

    from benchmarks.cross_binding import qualify_published_diagnostics as diag
    from benchmarks.cross_binding import sdk_diagnostic_supplements as supplement
    from benchmarks.cross_binding.stochastic_diagnostic_references import (
        run_draw_reference,
    )

    rows, gaps = [], []

    def record(
        method,
        identity,
        scenario,
        inputs,
        params,
        stock,
        expected,
        versions,
        *,
        draws=None,
        native_profile="dev-release",
    ):
        declared = reference_by_id(method, identity)
        actual, native_ms = elapsed(stock)
        output, ref_ms = expected
        native_fields, reference_fields = as_fields(actual), as_fields(output)
        if method == "model_selection.mixed_effects":
            from benchmarks.cross_binding.diagnostics_live_evidence import (
                mixed_convergence,
            )

            x, y, groups = inputs
            evidence = mixed_convergence(
                {"X": x, "Y": y, "group_matrix": groups}, params, actual, output
            )
            native_fields, reference_fields = (
                {
                    "fields": {item["name"]: item for item in collection},
                    "convergence": evidence[arm] if evidence else None,
                }
                for arm, collection in (
                    ("native", native_fields),
                    ("reference", reference_fields),
                )
            )
        native = native_run(
            native_fields,
            native_ms,
            profile=native_profile,
            baseline=native_profile,
            transport="Python ctypes over the C ABI",
        )
        ref = declared_run(
            method,
            "reference",
            declared["implementation"],
            declared["language"],
            reference_fields,
            ref_ms,
            versions,
        )
        if ref["reference_id"] != identity:
            raise ValueError(
                f"{identity}: measured reference versions {versions} do not match"
            )
        rows.append(
            case(
                method,
                scenario
                if method == "model_selection.mixed_effects"
                else f"current-{scenario}",
                fixture(*inputs),
                args.revision,
                [native, ref],
                parameters=params,
                draw_records=draws,
            )
        )

    if args.label == "current-keras":
        from benchmarks.cross_binding.qualify_draws_published import band_data
        from benchmarks.cross_binding.stochastic_augmentation_references import (
            keras_mixup,
        )

        method, identity = "augmentation.mixup.mixup", "python-keras-mixup"
        for shape, alpha in (((13, 30), 0.3), ((28, 12), 0.8)):
            scenario = f"keras-{shape[0]}x{shape[1]}"
            try:
                x, y = band_data(40, *shape)
                y = np.column_stack((y, x[:, 2]))
                (result, draws), ms = elapsed(keras_mixup, x, y, alpha, 19)
                result["primary_weights"] = result["primary_weights"][:, None]
                options = {"alpha": alpha, "per_batch": False, "return_lineage": True}
                record(
                    method,
                    identity,
                    scenario,
                    (x, y),
                    options,
                    lambda: method_class(method)(**options).run(x, y, draws=draws),
                    (result, ms),
                    {"keras": installed_version("keras", "Python")},
                    draws=[np.asarray(record).tolist() for record in draws],
                )
            except ERRORS as error:
                gaps.append(problem(method, scenario, error, reference_id=identity))
        return document(rows, gaps)

    if args.label == "current-mixed":
        from n4m.component_analysis import mixed_effects

        from parity.generate_mixed_effects_reference import (
            design,
            live_mixed_effects_reference,
        )

        method, identity = "model_selection.mixed_effects", "r-lme4-lmer"
        for kind in ("crossed", "nested"):
            for reml in (False, True):
                scenario = f"mixed-{kind}-{'reml' if reml else 'ml'}"
                try:
                    x, y, groups = design(kind)
                    params = {"reml": reml, "tolerance": 1e-10, "max_evaluations": 3000}
                    (result, ms) = elapsed(
                        live_mixed_effects_reference, x, y, groups, reml
                    )
                    versions = result.pop("versions")

                    def native():
                        fit = mixed_effects(x, y, groups, **params)
                        if fit["state"] != "ready":
                            raise ValueError(
                                f"Native mixed effects state: {fit['state']}"
                            )
                        fit["log_likelihood"] = fit["diagnostics"]["log_likelihood"]
                        return {name: fit[name] for name in result}

                    record(
                        method,
                        identity,
                        scenario,
                        (x, y, groups),
                        params,
                        native,
                        (result, ms),
                        versions,
                        native_profile="analysis-all",
                    )
                except ERRORS as error:
                    gaps.append(problem(method, scenario, error, reference_id=identity))
        return document(rows, gaps)

    method, identity = "diagnostics.permdisp", "r-vegan-betadisper-permutest"
    for count, permutations in ((30, 199), (45, 999)):
        scenario = f"permdisp-{count}-{permutations}"
        try:
            groups = np.arange(count) % 3
            x = (
                np.random.default_rng(13).normal(size=(count, 5))
                * (groups + 1)[:, None]
            )
            if sampled:
                x = sampled(count, 5)[0]
            inputs = {
                "x": x.ravel().tolist(),
                "groups": groups.tolist(),
                "n_permutations": permutations,
                "seed": 17,
                "bias_adjust": count == 30,
            }
            result, ms = elapsed(run_draw_reference, "permdisp.R", inputs)
            for name in ("distances", "group_mean_distances"):
                result["result"][name] = np.asarray(result["result"][name])[:, None]
            options = {"n_permutations": permutations, "bias_adjust": count == 30}

            def native():
                fit = method_class(method)(**options).run(
                    x, groups=groups, draws=result["records"]
                )
                return {name: fit[name] for name in result["result"]}

            record(
                method,
                identity,
                scenario,
                (x, groups),
                options,
                native,
                (result["result"], ms),
                {"vegan": result["vegan"]},
                draws=result["records"],
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, reference_id=identity))

    if sampled:
        return document(rows, gaps)
    method = supplement.SHAP
    identity = "python-shap-exactexplainer-on-the-empirical-background"
    for scenario in ("three-feature-exact_shap", "nonlinear-exact_shap"):
        try:
            spec = supplement.profiles()[method, scenario]
            material = spec.inputs
            result = elapsed(supplement.shap_outputs, spec, material, True)
            record(
                method,
                identity,
                scenario,
                tuple(material.values()),
                spec.parameters,
                partial(supplement.shap_outputs, spec, material, False),
                result,
                {"shap": installed_version("shap", "Python")},
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, reference_id=identity))

    method, identity = (
        "diagnostics.variance_components",
        "r-vca-anovavca-and-vcainference",
    )
    for source_method, label, material, params, profile in diag.cases():
        if source_method != method or not label.startswith("balanced"):
            continue
        try:
            expected, ms = elapsed(
                diag.evaluate,
                method,
                material,
                {**params, "anova_secondary": True},
                rscript=os.environ["N4M_RSCRIPT"],
            )

            def native():
                actual = diag.native(
                    method,
                    material,
                    params,
                    profile,
                    (ROOT / "build/dev-release/cpp/src/libn4m.so").resolve(),
                )
                return {name: actual[name] for name in expected}

            record(
                method,
                identity,
                f"anovaVCA-{label}",
                tuple(material.values()),
                params,
                native,
                (expected, ms),
                {"VCA": r_version("VCA")},
            )
        except ERRORS as error:
            gaps.append(problem(method, label, error, reference_id=identity))
    return document(rows, gaps)


METRIC_REFERENCES = {
    "yardstick": (
        "r-yardstick-rpd",
        {"rpd_rmse": "rpd", "rpiq_rmse": "rpiq", "r2_correlation": "r2"},
    ),
    "chillR": (
        "r-chillr-rpd",
        {"rpd_rmse": "rpd", "rpiq_rmse": "rpiq", "rmse": "rmsep"},
    ),
    "rchemo": (
        "r-rchemo-rpd",
        {"rpd_rmse_population": "rpd", "sep_population": "sep", "rmse": "rmsep"},
    ),
    "mdatools": (
        "r-mdatools-regres",
        {"rpd_sep_population": "rpd", "sep_population": "sep", "rmse": "rmsep"},
    ),
    "valmetrics": ("r-valmetrics-rpd", {"rpd_rmse": "rpd"}),
    "modelskill": (
        "r-modelskill-rpd",
        {"rpd_rmse": "rpd", "rpiq_rmse": "rpiq", "sep": "sep"},
    ),
    "caret": (
        "r-caret-postresample",
        {"r2_correlation": "r2", "rmse": "rmsep", "mae": "mae"},
    ),
}


def metric_cases():
    from n4m.roles import RegressionMetrics

    method = "diagnostics.regression_metrics"
    y = np.array([1.0, 3.0, 8.0, 11.0, 15.0])
    prediction = np.array([2.5, 2.0, 8.75, 12.5, 18.0])
    for package, (identity, mapping) in METRIC_REFERENCES.items():
        spec = reference_by_id(method, identity)

        def native(mapping=mapping):
            result = RegressionMetrics(conventions="extended").run(
                prediction[:, None], y
            )
            return {key: result[key] for key in mapping}

        def stock(package=package, mapping=mapping):
            result = subprocess.run(
                [
                    os.environ["N4M_RSCRIPT"],
                    "--vanilla",
                    ROOT / "benchmarks/cross_binding/tests/conventions_published.R",
                    "metrics",
                    package,
                ],
                input=json.dumps({"y": y.tolist(), "pred": prediction.tolist()}),
                text=True,
                capture_output=True,
                timeout=60,
                check=True,
            )
            output = json.loads(result.stdout)
            return {key: output[external] for key, external in mapping.items()}

        yield Comparison(
            method,
            identity,
            package,
            (y, prediction),
            {"conventions": "extended"},
            native,
            stock,
            package,
            spec["implementation"],
        )


def optional_matlab(args):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from n4m.roles import WaveletDenoise

    method, identity = "preprocessing.wavelets.wavelet_denoise", "matlab-wden"
    matlab = os.environ.get("CAMPAIGN_MATLAB")
    if not matlab:
        return document(
            gaps=[
                {
                    "method": method,
                    "scenario": identity,
                    "reference_id": identity,
                    "gap_kind": "measurement-gap",
                    "register_id": "wavelet-wden-matlab-runtime-gap",
                    "reason": "MATLAB R2026b with Wavelet Toolbox is unavailable on this host.",
                }
            ]
        )
    try:
        x = np.random.default_rng(42).normal(size=(1, 96))
        params = {
            "family": "db4",
            "level": 2,
            "mode": "symmetric",
            "threshold_mode": "soft",
        }
        with TemporaryDirectory(prefix="wden-") as directory:
            folder = Path(directory)
            np.savetxt(folder / "input.txt", x)
            program = (
                f"cd('{folder.as_posix()}'); "
                "dwtmode('sym','nodisp'); "
                "x=readmatrix('input.txt'); "
                "y=wden(x,'sqtwolog','s','sln',2,'db4'); "
                "writematrix(y,'output.txt'); "
                "fid=fopen('version.txt','w'); fprintf(fid,'%s',version('-release')); fclose(fid);"
            )
            _, ref_ms = elapsed(
                subprocess.run,
                [matlab, "-batch", program],
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
            )
            observed_version = "R" + (
                folder / "version.txt"
            ).read_text().strip().removeprefix("R")
            expected = np.loadtxt(folder / "output.txt")[None, :]
        native, native_ms = elapsed(
            lambda: WaveletDenoise(**params).fit(x).transform(x)
        )
        ref = declared_run(
            method,
            "reference",
            "wden",
            "MATLAB",
            as_fields(expected),
            ref_ms,
            {"MATLAB": observed_version},
        )
        if ref["reference_id"] != identity:
            raise ValueError(f"MATLAB release {observed_version} differs from R2026b")
        return document(
            [
                case(
                    method,
                    "current-matlab-wden",
                    fixture(x),
                    args.revision,
                    [native_run(as_fields(native), native_ms), ref],
                    parameters=params,
                )
            ]
        )
    except ERRORS as error:
        return document(
            gaps=[
                problem(
                    method, "matlab-wden", error, reference_id=identity, required=True
                )
            ]
        )


def original_cases(args):
    from itertools import product

    from n4m._impl.native_sweeps import (
        NativeAOMScreenRefitRegressor,
        NativeAOMStagedChainCampaignRegressor,
    )
    from n4m.domain_adaptation.metrics import transfer_metrics
    from n4m.ensemble import MomentStack

    rows, gaps = [], []

    from capture_host_inputs import measured, plan
    from n4m import roles

    from benchmarks.cross_binding.model_references.partial_outputs import reflectance

    for entry in roles.manifest()["methods"]:
        method = entry["method_id"]
        if not method.startswith("diagnostics.preflight_"):
            continue
        x, y, _ = reflectance(40, 120)
        params = (
            dict(window_length=5, polyorder=2)
            if method.endswith("_noise_proxy")
            else {}
        )
        inputs = {
            key: np.arange(len(x)) // 4 % 2
            for key in ("groups", "labels")
            if entry["inputs"][key] == "required"
        }
        if entry["inputs"]["y"] == "required":
            inputs["y"] = y
        call = partial(roles.method_class(method)(**params).run, x, **inputs)
        actual, ms, captures = measured(method, call)
        numeric = {
            k: v for k, v in actual.items() if np.asarray(v).dtype.kind in "biuf"
        }
        rows.append(
            case(
                method,
                "preflight-reflectance-40x120",
                fixture(x, *inputs.values()),
                args.revision,
                [
                    native_run(
                        fields(numeric), ms, transport="Python ctypes over the C ABI"
                    )
                ],
                fit=x,
                parameters=params,
                host_replay=plan(captures, numeric, numeric),
            )
        )

    def record(method, label, materials, params, fit, expected):
        try:
            actual, ms = elapsed(fit)
            for name in expected:
                np.testing.assert_allclose(
                    actual[name], expected[name], atol=1e-12, rtol=1e-10
                )
            rows.append(
                case(
                    method,
                    label,
                    fixture(*materials),
                    args.revision,
                    [
                        native_run(
                            as_fields(actual),
                            ms,
                            transport="Python ctypes over the C ABI",
                        )
                    ],
                    parameters=params,
                    fit=materials[0],
                    analytic_witness=as_fields(expected),
                )
            )
        except (*ERRORS, AssertionError) as error:
            gaps.append(problem(method, label, error, required=True))

    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = 7 + 4 * x[:, 0]
    query = np.array([[2.0], [-2.0]])
    method = "models.ensembles.boosting_pls"
    params = {"n_components": 1, "n_estimators": 3, "learning_rate": 0.5}
    record(
        method,
        "analytic-rank-one-boosting",
        (x, y, query),
        params,
        lambda: {"prediction": predict(method, params, x, y, query).ravel()},
        {"prediction": [14.0, 0.0]},
    )

    y = np.arange(4.0)
    x, query = (2 * y + 4)[:, None], np.array([[11.0], [1.0]])
    method = "models.multiblock.mir_pls"
    params = {"n_components": 1}
    record(
        method,
        "analytic-regularized-inverse",
        (x, y, query),
        params,
        lambda: {"prediction": predict(method, params, x, y, query).ravel()},
        {"prediction": 1.5 + (query[:, 0] - 7) / 2},
    )

    x = np.array(list(product((-1.0, 1.0), repeat=3)))
    y, query = 3 + 2 * x[:, 1], np.array([[-3.0, 4.0, 7.0]])
    method = "models.sparse.fused_sparse_pls"
    params = {"n_components": 1, "l1_lambda": 0.0, "fusion_lambda": 1.0}
    record(
        method,
        "analytic-three-feature-fusion",
        (x, y, query),
        params,
        lambda: {"prediction": predict(method, params, x, y, query).ravel()},
        {"prediction": [3.5]},
    )

    design = np.random.default_rng(413).normal(size=(28, 5))
    target = 1 + design[:, 1] - 2 * design[:, 2]
    probe = design[:4] + 0.1
    record(
        "models.regularized.continuum_regression",
        "analytic-continuum-ols-limit",
        (design, target, probe),
        {"n_components": 1, "alpha": 0.0},
        lambda: {
            "prediction": predict(
                "models.regularized.continuum_regression",
                {"n_components": 1, "alpha": 0.0},
                design,
                target,
                probe,
            ).ravel(),
        },
        {"prediction": 1 + probe[:, 1] - 2 * probe[:, 2]},
    )
    centered = design - design.mean(axis=0)
    slopes = np.linalg.solve(
        centered.T @ centered + 0.3 * np.eye(design.shape[1]),
        centered.T @ (target - target.mean()),
    )
    expected_ridge = target.mean() + (probe - design.mean(axis=0)) @ slopes
    fold_ids = np.arange(len(design), dtype=np.int32) % 4
    candidates = {
        "cv": 4,
        "ridge_lambdas": (0.3,),
        "pls_components": (),
        "scale_x": False,
        "top_k": 1,
        "refit_top_k": 1,
    }
    for campaign_method, model, options in (
        (
            "aom_pop.aom_chain_screen_refit",
            NativeAOMScreenRefitRegressor,
            {"chains": [("identity",)], "heads": ("ridge",)},
        ),
        (
            "aom_pop.aom_staged_chain_campaign",
            NativeAOMStagedChainCampaignRegressor,
            {
                "heads": ("ridge",),
                "stages": [
                    {
                        "name": "identity",
                        "profile": "lab",
                        "heads": ("ridge",),
                        "ridge_lambdas": (0.3,),
                    }
                ],
                "families": {"identity": ["identity"]},
                "templates": [("identity",)],
            },
        ),
    ):
        configuration = {**candidates, **options}
        record(
            campaign_method,
            "analytic-single-identity-ridge-campaign",
            (design, target, probe, fold_ids),
            configuration,
            lambda cls=model, opts=configuration: {
                "prediction": cls(**opts, fold_ids=fold_ids)
                .fit(design, target)
                .predict(probe),
            },
            {"prediction": expected_ridge},
        )
    record(
        "utilities.transfer_metrics",
        "analytic-identical-paired-domains",
        (design, design),
        {"n_components": 2, "k_neighbors": 3, "paired": True},
        lambda: transfer_metrics(
            design, design, n_components=2, k_neighbors=3, paired=True
        ),
        {
            "centroid_distance": 0.0,
            "spread_distance": 0.0,
            "cka_similarity": 1.0,
            "covariance_similarity": 1.0,
            "trustworthiness": 1.0,
        },
    )

    # The published analytic witness uses fixed folds and two independent basis fits.
    from sklearn.base import clone
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(413)
    x = rng.normal(size=(28, 12)) + 2
    y = 5 + x[:, 2] - 2 * x[:, 3] + rng.normal(size=len(x)) / 5
    query = x[:5] + np.linspace(-1.0, 1.0, x.shape[1])
    folds = np.arange(len(x), dtype=np.int32) % 4
    params = {
        "base_models": ("ridge", "pls"),
        "cv": 4,
        "inner_cv": 3,
        "ridge_alpha": 0.25,
        "meta_alpha": 0.01,
        "n_components": 1,
        "scale_x": False,
    }

    def stack():
        model = MomentStack(**params, fold_ids=folds).fit(x, y)
        return {
            "prediction": model.predict(query).ravel(),
            "base_oof": model.base_oof_predictions_,
        }

    bases = [
        Ridge(alpha=0.25, solver="svd"),
        PLSRegression(n_components=1, scale=False),
    ]
    oof = np.empty((len(x), len(bases)))
    for column, model in enumerate(bases):
        for fold in np.unique(folds):
            train = folds != fold
            oof[~train, column] = (
                clone(model).fit(x[train], y[train]).predict(x[~train]).ravel()
            )
    query_scores = np.column_stack(
        [model.fit(x, y).predict(query).ravel() for model in bases]
    )
    predicted = Ridge(alpha=0.01, solver="svd").fit(oof, y).predict(query_scores)
    record(
        "models.ensembles.moment_stack",
        "witness-fold-local-ridge-pls",
        (x, y, query, folds),
        params,
        stack,
        {"prediction": predicted, "base_oof": oof},
    )

    from n4m import roles

    from benchmarks.cross_binding.qualify_selector_published import band_data

    selectors = {
        "selection.emcuve": {
            "n_components": 2,
            "n_ensembles": 3,
            "n_runs": 15,
            "noise_features": 3,
        },
        "selection.scars": {
            "n_components": 2,
            "n_loops": 5,
            "n_monte_carlo": 10,
            "n_folds": 3,
        },
        "selection.st": {
            "n_components": 2,
            "n_segments": 4,
            "shrink": (0.2, 0.4, 0.6),
        },
    }
    for seed in (199, 637):
        x, y = band_data(seed, 36, 16)
        query = x[:2] + np.linspace(-0.2, 0.2, x.shape[1])
        for method, params in selectors.items():
            scenario = f"original-native-selector-{seed}"
            try:
                fitted, fit_ms = elapsed(roles.method_class(method)(**params).fit, x, y)
                selected = np.asarray(fitted.selected_indices_)
                transformed, transform_ms = elapsed(fitted.transform, query)
                if (
                    selected.size == 0
                    or np.unique(selected).size != selected.size
                    or np.any(selected < 0)
                    or np.any(selected >= x.shape[1])
                ):
                    raise ValueError(f"Invalid selected columns: {selected}")
                np.testing.assert_array_equal(transformed, query[:, np.sort(selected)])
                rows.append(
                    case(
                        method,
                        scenario,
                        fixture(x, y, query),
                        args.revision,
                        [
                            native_run(
                                fields(
                                    {
                                        "selection_order": selected,
                                        "spectra": transformed,
                                    }
                                ),
                                fit_ms + transform_ms,
                                transport="Python ctypes over the C ABI",
                            )
                        ],
                        parameters=params,
                    )
                )
            except (*ERRORS, AssertionError) as error:
                gaps.append(problem(method, scenario, error, required=True))
    return document(rows, gaps)
