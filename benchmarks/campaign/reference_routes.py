"""Plan reference lanes by the callable identity each adapter actually executes."""

from collections import defaultdict

from benchmarks.cross_binding import reference_model

# Extra CLI profiles for existing methods. The ordinary callable may also
# cover other methods (e.g. pywt.dwt on Haar) or run in an archived lane.
RESTORED = {
    "r-caret-plsda-probabilities": ("models.classification.pls_da", (998, 999)),
    "r-rchemo-plslda": ("models.classification.pls_lda", (42,)),
    "python-uve-stability": ("selection.uve", (52,)),
    "python-prospectr-kenstone-with-canonicalized-initial-pair": (
        "splitters.kennard_stone",
        (411, 412),
    ),
    "python-kennard-stone-cdist": ("splitters.kennard_stone", (413, 414)),
    "python-pywt-dwt": ("preprocessing.wavelets.wavelet", (44, 45, 46)),
}


def extended_cli(method: str, spec: dict) -> bool:
    return spec.get("lane") == "extended" or (
        spec["id"] in RESTORED and RESTORED[spec["id"]][0] == method
    )


def specifications():
    for method, declaration in reference_model.load()["methods"].items():
        if primary := declaration["primary"]:
            yield method, primary, "primary"
        for item in declaration.get("additional_primaries", ()):
            yield method, item, "primary"
        for item in declaration["secondaries"]:
            yield method, item, "secondary"


def reference_routes():
    from current_references import (
        METRIC_REFERENCES,
        REGISTRY_REFERENCES,
        STOCK,
        TREJO,
        TREJO_REFERENCES,
    )

    from benchmarks.cross_binding import (
        qualify_draws_published as draws,
    )
    from benchmarks.cross_binding import (
        qualify_published_diagnostics as diagnostics,
    )
    from benchmarks.cross_binding import (
        qualify_selector_published as selectors,
    )
    from benchmarks.cross_binding import (
        s17a_published,
    )
    from benchmarks.cross_binding.model_references.run import all_cases
    from benchmarks.cross_binding.selector_published_campaign import REFERENCE_ALIASES
    from benchmarks.cross_binding.selector_references import (
        deterministic,
        itoolbox,
        libpls_irf,
        mdatools_ipls,
        plsvarsel_selectors,
        spa,
    )

    routes = defaultdict(set)
    by_label = defaultdict(set)
    for method, spec, _ in specifications():
        for label in (spec["implementation"], *spec.get("match", ())):
            by_label[method, label].add(spec["id"])

    def add_label(method, label, lane):
        for identity in by_label[method, label]:
            routes[method, identity].add(lane)

    for cell in all_cases(set()):
        lane = {
            "augmentation.random.random_x_op": "compat-models-imgaug",
            "models.transfer.di_pls": "compat-models-dipls",
            "models.multiblock.on_pls": "compat-models-onpls",
        }.get(cell.method, "compat-models")
        routes[cell.method, cell.reference_id].add(lane)
    from benchmarks.cross_binding.model_references import partial_outputs

    for cell in partial_outputs.cases():
        routes[cell.method, cell.reference_id].add("partial-outputs")
    for cell in s17a_published.cases():
        add_label(cell.method, cell.implementation, s17a_lane(cell))
    for method, row in diagnostics.REFERENCES.items():
        add_label(method, row.implementation, "s17b")
    for cell in draws.all_cases():
        routes[cell.method, cell.reference_id].add("draws-published")
    deterministic_cases = [
        *(
            cell
            for source in (
                deterministic,
                itoolbox,
                libpls_irf,
                plsvarsel_selectors,
                spa,
            )
            for cell in source.cases(selectors)
        ),
        *mdatools_ipls.campaign_cases(selectors),
    ]
    for lane, cases in (
        ("selectors-published", selectors.all_cases()),
        ("selectors-deterministic", deterministic_cases),
    ):
        for cell in cases:
            if identity := cell.reference_id or REFERENCE_ALIASES.get(cell.reference):
                routes[cell.method, identity].add(lane)
            else:
                add_label(cell.method, cell.reference, lane)

    for method, (identity, _, _) in REGISTRY_REFERENCES.items():
        routes[method, identity].add("current-registry-models")
    for identity, _, _ in TREJO_REFERENCES.values():
        routes[TREJO, identity].add("current-kernel-trejo")
    for method, identities in STOCK.items():
        for identity in identities:
            routes[method, identity].add("current-stock")
    routes["preprocessing.scatter.vsn", "matlab-mba-gui-vsn-2b9a2dbf"].add("vsn-mba")
    routes["preprocessing.scatter.vsn", "python-nirapi-vsn"].add("vsn-mba")
    for identity, _ in METRIC_REFERENCES.values():
        routes["diagnostics.regression_metrics", identity].add("current-r-metrics")
    for method, identity, lane in ADDITIONAL_ROUTES:
        routes[method, identity].add(lane)
    from composed import SPECTRA

    for method, spec, _ in specifications():
        if extended_cli(method, spec):
            routes[method, spec["id"]].add("extended")
        if spec["id"].startswith("python-stock-"):
            lane = (
                "archived-spectra"
                if method.rsplit(".", 1)[-1] in SPECTRA
                else "composed"
            )
            routes[method, spec["id"]].add(lane)
    return routes


def s17a_lane(cell):
    if cell.implementation in {
        "numpy.diff (unit spacing)",
        "numpy.gradient",
        "numpy.ndarray.__getitem__",
        "numpy.digitize",
    }:
        return "s17a-numpy126"
    if cell.implementation.startswith("mdatools::"):
        return "s17a-mdatools016"
    return "s17a"


# Legacy sources with an explicit reference adapter or archived fixture route.
ADDITIONAL_ROUTES = (
    ("diagnostics.local_density", "r-dbscan-lof", "compat-models"),
    (
        "model_selection.relative_gain",
        "python-statsmodels-combine-effects-dl",
        "current-stock",
    ),
    (
        "models.local.lw_pls",
        "python-sklearn-reference-weightedlocalpls",
        "archived-prediction",
    ),
    (
        "splitters.split_splitter",
        "r-twinning-integer-ratio-unmatched-size",
        "archived-folds",
    ),
    (
        "preprocessing.baselines.modpoly",
        "python-pybaselines-baseline-modpoly",
        "archived-spectra",
    ),
    (
        "preprocessing.scatter.emsc",
        "python-scipy-linalg-lstsq-emsc",
        "archived-spectra",
    ),
    (
        "preprocessing.scatter.msc",
        "python-scipy-linalg-lstsq-gelsd-msc",
        "archived-spectra",
    ),
    ("preprocessing.scatter.snv", "python-numpy-mean-numpy-std", "archived-spectra"),
    (
        "preprocessing.baselines.rolling_ball",
        "pascal-kneen-annegarn-fitback",
        "compat-models",
    ),
    ("augmentation.mixup.mixup", "python-keras-mixup", "current-keras"),
    (
        "augmentation.noise.multiplicative_noise",
        "python-uchida-scaling",
        "archived-spectra",
    ),
    (
        "augmentation.splines.spline_smoothing",
        "python-scipy-univariate-spline",
        "archived-spectra",
    ),
    (
        "diagnostics.explain.model_agnostic",
        "python-shap-exactexplainer-on-the-empirical-background",
        "current-diagnostics",
    ),
    (
        "diagnostics.explain.tree_shap",
        "python-shap-treeexplainer-and-scikit-learn-tree-models",
        "archived-diagnostics",
    ),
    (
        "diagnostics.linear_sum_assignment",
        "python-scipy-optimize-linear-sum-assignment",
        "archived-diagnostics",
    ),
    (
        "diagnostics.local_density",
        "python-sklearn-neighbors-localoutlierfactor",
        "compat-models",
    ),
    ("diagnostics.permdisp", "r-vegan-betadisper-permutest", "current-diagnostics"),
    (
        "filters.variance",
        "python-sklearn-feature-selection-variancethreshold",
        "archived-selection",
    ),
    ("filters.x_outlier", "r-robustbase-covmcd", "archived-retention"),
    (
        "model_selection.fanova",
        "python-automl-fanova-stock-python-package-fanova-fanova-on-a",
        "archived-diagnostics",
    ),
    ("model_selection.mixed_effects", "r-lme4-lmer", "current-mixed"),
    (
        "models.regularized.ridge",
        "python-sklearn-linear-model-ridge",
        "archived-prediction",
    ),
    ("preprocessing.alignment.cow_align", "octave-authors-cow-m", "archived-spectra"),
    ("preprocessing.baselines.airpls", "octave-authors-airpls-m", "archived-spectra"),
    (
        "preprocessing.baselines.arpls",
        "python-pybaselines-baseline-arpls",
        "archived-spectra",
    ),
    (
        "preprocessing.baselines.asls",
        "python-pybaselines-baseline-asls",
        "archived-spectra",
    ),
    (
        "preprocessing.baselines.detrend",
        "python-scipy-signal-detrend",
        "archived-spectra",
    ),
    (
        "preprocessing.baselines.iasls",
        "python-pybaselines-baseline-iasls",
        "archived-spectra",
    ),
    (
        "preprocessing.baselines.imodpoly",
        "python-pybaselines-baseline-imodpoly",
        "archived-spectra",
    ),
    (
        "preprocessing.baselines.modpoly",
        "r-baseline-baseline-modpolyfit",
        "archived-spectra",
    ),
    (
        "preprocessing.baselines.snip",
        "python-pybaselines-baseline-snip",
        "archived-spectra",
    ),
    (
        "preprocessing.derivatives.savitzky_golay",
        "python-scipy-signal-savgol-filter",
        "archived-spectra",
    ),
    (
        "preprocessing.feature_selection.flexible_pca",
        "python-sklearn-decomposition-pca",
        "archived-spectra",
    ),
    (
        "preprocessing.resampling.kbins_discretizer",
        "python-sklearn-preprocessing-kbinsdiscretizer",
        "archived-spectra",
    ),
    (
        "preprocessing.resampling.resample_transformer",
        "python-scipy-interpolate-interp1d-normalized-position",
        "archived-spectra",
    ),
    (
        "preprocessing.scaling.baseline",
        "python-sklearn-preprocessing-standardscaler",
        "archived-spectra",
    ),
    (
        "preprocessing.scaling.row_l2_normalize",
        "python-sklearn-preprocessing-normalizer",
        "archived-spectra",
    ),
    (
        "preprocessing.scaling.simple_scale",
        "python-sklearn-preprocessing-minmaxscaler",
        "archived-spectra",
    ),
    (
        "preprocessing.scaling.standard_scale",
        "python-sklearn-preprocessing-standardscaler",
        "archived-spectra",
    ),
    ("preprocessing.scatter.emsc", "r-emsc-emsc", "archived-spectra"),
    ("preprocessing.scatter.msc", "r-prospectr-msc", "archived-spectra"),
    (
        "preprocessing.signal_conversion.fraction_to_percent",
        "python-astropy-units-dimensionless-to-percent",
        "archived-spectra",
    ),
    (
        "preprocessing.signal_conversion.percent_to_fraction",
        "python-astropy-units-percent-to-dimensionless",
        "archived-spectra",
    ),
    (
        "preprocessing.signal_conversion.splice_correction",
        "python-specdal-operator-jump-correct",
        "archived-spectra",
    ),
    (
        "preprocessing.smoothing.gaussian",
        "python-scipy-ndimage-gaussian-filter1d",
        "archived-spectra",
    ),
    ("preprocessing.wavelets.haar", "python-pywt-dwt", "archived-spectra"),
    ("preprocessing.wavelets.wavelet", "python-pywt-dwt", "archived-spectra"),
    ("selection.cars", "gnu-octave-libpls-1-95-carspls", "selectors-published"),
    ("selection.cars", "r-carsalgo-fit", "s16-auswahl"),
    ("selection.cars", "python-auswahl-cars", "s16-auswahl"),
    ("selection.enpls_fs", "r-enpls-fs", "s16-r"),
    ("selection.ga", "r-plsvarsel-ga", "s16-r"),
    ("selection.irf", "python-auswahl-intervalrandomfrog", "s16-auswahl"),
    (
        "selection.random_frog",
        "gnu-octave-libpls-1-95-randomfrog-pls",
        "selectors-published",
    ),
    ("selection.stability", "gnu-octave-libpls-1-95-mcuvepls", "selectors-published"),
    ("selection.swpa_pls", "r-plsvarsel-swpa-pls", "s16-r"),
    ("selection.uve", "r-plsvarsel-uve", "s16-r"),
    ("selection.vissa", "gnu-octave-deng-vissa-2014", "selectors-published"),
    (
        "splitters.kennard_stone",
        "python-prospectr-kenstone-with-canonicalized-initial-pair",
        "archived-folds",
    ),
    ("splitters.split_splitter", "r-twinning-twin", "archived-folds"),
    (
        "diagnostics.variance_components",
        "r-vca-anovavca-and-vcainference",
        "current-diagnostics",
    ),
    ("preprocessing.wavelets.wavelet_denoise", "matlab-wden", "current-matlab"),
    ("selection.random_frog", "python-auswahl-randomfrog", "s16-auswahl"),
    ("selection.vissa", "python-auswahl-vissa", "s16-auswahl"),
)


def missing_primary_lanes(registered):
    routes = reference_routes()
    return [
        {
            "method": method,
            "reference": spec["id"],
            "reason": "No registered current-primary lane",
        }
        for method, spec, role in specifications()
        if role == "primary"
        and (not spec.get("modes") or "cli" in spec["modes"])
        and not routes[method, spec["id"]].intersection(registered)
    ]
