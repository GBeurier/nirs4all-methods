# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Declared distinct third-party selector procedures for SDK evidence.

An alternative is a stock procedure of an installed package that is *not* the canonical R ``pls`` policy.
Each entry is ``(package, external callable, host language, the declared difference)``. The language and the package
version a staged row publishes come from the archive's execution receipt (``reference_versions``), never from this table:
the table only says which identity the receipt must agree with (``hosted_reference.alternative_identity``).

An alternative is never promoted to the canonical reference by this table. It may replace the adapted R ``pls`` policy
only when it is a whole selector with the same algorithm, the same settings and a controlled random stream, and both
the CLI and the n4a mode qualify it. Every entry below declares a difference, so none qualifies; a row therefore keeps
its external warning with the declared message and reports ``algorithmEquivalence: "not qualified"``.
"""

WHOLE_METHOD = "whole-method"
ADAPTED_PRIMITIVE = "adapted-primitive"
COLUMN_FILTER_PROFILE = "python-sdk-column-filter-v1"
STANDALONE_LIBRARY_RECEIPT = "standalone-selection-libraries.json"
STANDALONE_LIBRARY_FIELD = "standaloneSelectionLibrariesReceipt"
STANDALONE_LIBRARY_SCHEMA = "nirs4all-methods.standalone-selection-libraries.v1"
COLUMN_REFERENCES = {
    "filters.correlation": ("scipy.stats.pearsonr", "scipy"),
    "filters.variance": ("sklearn.feature_selection.VarianceThreshold", "scikit-learn"),
}

ALTERNATIVES = {
    "selection.cars": {
        "libpls": (
            "libPLS",
            "libPLS::carspls",
            "Octave",
            "Octave-bridged libPLS CARS uses simplified competitive elimination, five-fold validation, and MT19937 seed 0. The canonical R pls procedure differs in elimination, validation and random draws.",
        ),
        "enpls": (
            "enpls",
            "enpls::enpls.fs",
            "R",
            "Monte Carlo ensemble PLS ranks variables by importance and returns the top k without the canonical CARS elimination path.",
        ),
        "carsalgo": (
            "carsAlgo",
            "carsAlgo::fit",
            "R",
            (
                "Stock carsAlgo uses weighted Monte Carlo sampling, a different exponential feature budget and its own "
                "kernel-PLS cross-validation folds. Methods uses a coefficient-ranked elimination path with a minimum "
                "feature count. Seeded runs of the two procedures can consequently select different columns."
            ),
        ),
    },
    "selection.iriv": {
        "libpls": (
            "libPLS",
            "libPLS::iriv",
            "Octave",
            "Stock libPLS IRIV selects latent components by cross-validation and finishes with backward elimination. The canonical R pls procedure uses a fixed component count and a bounded number of refinement rounds.",
        ),
    },
    "selection.random_frog": {
        "libpls": (
            "libPLS",
            "libPLS::randomfrog_pls",
            "Octave",
            "Stock libPLS Random Frog uses Gaussian proposals and its component-selection policy. The canonical R pls procedure uses a bounded proposal size, fixed components and a different random stream.",
        ),
        "auswahl": (
            "auswahl",
            "auswahl::RandomFrog",
            "Python",
            "Stock auswahl RandomFrog draws its initial subset, proposal sizes and acceptance from a NumPy RandomState seeded with the case seed, scores candidates with three internal cross-validation folds and returns the features of highest selection frequency. The canonical R pls procedure proposes coefficient-ranked subsets scored by validation loss on common SplitMix64 draws.",
        ),
    },
    "selection.irf": {
        "libpls": (
            "libPLS",
            "libPLS::irf",
            "Octave",
            "Stock libPLS irf takes the same window width, iteration count and initial interval count, with its own cross-validation and an MT19937 stream seeded from the case seed. The canonical R pls procedure scores the proposal chain on common SplitMix64 draws with a validation-loss acceptance policy.",
        ),
        "auswahl": (
            "auswahl",
            "auswahl::IntervalRandomFrog",
            "Python",
            "Stock auswahl IntervalRandomFrog takes the same window width, iteration count, initial interval count and interval budget, ranks intervals by selection frequency, and draws its proposals from a NumPy RandomState seeded with the case seed, scored by three internal cross-validation folds. The canonical R pls procedure scores the proposal chain on common SplitMix64 draws with a validation-loss acceptance policy.",
        ),
    },
    "selection.spa": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::spa_pls",
            "R",
            "Stock SPA uses Monte Carlo subsampling and a 0.05 selection threshold. The canonical R pls procedure starts at the largest SIMPLS coefficient and selects five columns via QR projections on standardized features.",
        ),
    },
    "selection.stability": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::mcuve_pls",
            "R",
            "Monte Carlo UVE uses three 75% calibration subsamples with seed 11, and caps the survivor list at five. The canonical three-fold R pls procedure ranks coefficient stability and always takes five columns.",
        ),
    },
    "selection.uve": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::mcuve_pls",
            "R",
            "Monte Carlo UVE uses three 75% calibration subsamples with seed 11 and its stock survival criterion. The canonical three-fold R pls procedure thresholds stability against five sample-standardized SplitMix64 noise columns.",
        ),
    },
    "selection.emcuve": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::mcuve_pls",
            "R",
            "Stock mcuve_pls is repeated once per ensemble member (three 75% subsamples, seed 11 plus the member index) and the survivors are vote-aggregated at the cutoff. The canonical R pls procedure votes UVE masks fitted on shared folds with SplitMix64 noise columns appended to every member.",
        ),
    },
    "selection.bve": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::bve_pls",
            "R",
            "Stock bve_pls eliminates variables by a VIP threshold of 1 over Monte Carlo calibration subsamples (ratio 0.75, seed 11). The canonical R pls procedure removes single features greedily along a fixed step budget and keeps the visited subset with the lowest pooled contiguous-fold validation error.",
        ),
    },
    "selection.ga": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::ga_pls",
            "R",
            "Stock ga_pls runs its own genetic search (selection-count threshold 3, the same generation and population counts, the case seed) with its own fitness and random stream. The canonical R pls procedure scores a coefficient-guided genetic search on shared SplitMix64 draws, fold membership, crossover and mutation rules.",
        ),
    },
    "selection.ipw": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::ipw_pls",
            "R",
            "Stock ipw_pls iterates predictor weights with the RC filter, an IPW threshold of 0.01 and scaled inputs. The canonical R pls procedure damps normalized SIMPLS coefficient weights with a common floor and takes the first minimum-error top-k mask on contiguous folds.",
        ),
    },
    "selection.rep": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::rep_pls",
            "R",
            "Stock rep_pls repeats VIP-thresholded elimination (ratio, VIP threshold and repeat count from the case parameters, seed 11). The canonical R pls procedure removes a fixed count of the smallest SIMPLS coefficients per step and takes the first minimum validation error along that path.",
        ),
    },
    "selection.shaving": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::shaving",
            "R",
            "Stock shaving(method='SR') shaves by selectivity ratio and takes the variable set with the lowest error of its own three-segment cross-validation. The canonical R pls procedure trims by coefficient magnitude and selects by pooled validation error on the shared contiguous folds.",
        ),
    },
    "selection.st": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::stpls",
            "R",
            "Stock stpls sweeps the shrink ladder 0.1 to 0.9 and keeps the most aggressive shrink that leaves at least the minimum number of non-zero coefficients, without validation. The canonical R pls procedure thresholds normalized SIMPLS coefficient magnitudes on the case's threshold grid and selects by validation error.",
        ),
    },
    "selection.t2": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::T2_pls",
            "R",
            "Stock T2_pls takes the minimum-error variable set of its Hotelling T2 weight test at alpha 0.1, 0.05 and 0.01, with the calibration rows also serving as its test set. The canonical R pls procedure rounds SIMPLS weight distances against qbeta limits and chooses among the candidates on shared validation folds.",
        ),
    },
    "selection.wvc": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::WVC_pls",
            "R",
            "Stock WVC_pls pools the absolute weighted-variable-component scores over components and takes the top k. The canonical R pls procedure pools squared loading weights of a pls::oscorespls.fit on standardized X with each component's score energy times its fourth-power Y loading.",
        ),
    },
    "selection.wvc_threshold": {
        "plsvarsel": (
            "plsVarSel",
            "plsVarSel::WVC_pls",
            "R",
            "Stock WVC_pls scores are kept above the median times the threshold factor. The canonical R pls procedure keeps pooled score-energy weights above the larger of the score threshold and the threshold factor times the mean, with a minimum-selected guard.",
        ),
    },
    "selection.bipls": {
        "mdatools": (
            "mdatools",
            "mdatools::ipls",
            "R",
            "Stock mdatools backward iPLS validates with three Venetian-blinds segments and returns the variables of the intervals that survive its backward sweep. The canonical R pls procedure removes intervals greedily on shared contiguous folds and keeps the visited subset with the lowest pooled validation error.",
        ),
    },
    "selection.interval": {
        "mdatools": (
            "mdatools",
            "mdatools::ipls",
            "R",
            "Stock mdatools forward iPLS validates with three Venetian-blinds segments and can return a union of several windows. The canonical R pls procedure scans equal-width windows on contiguous folds and returns the first minimum-error band.",
        ),
    },
}

# The older receipts use selection.interval for the supervised operation. New
# selector receipts use its dedicated role, selection.interval_select.
ALTERNATIVES["selection.interval_select"] = ALTERNATIVES["selection.interval"]
ALTERNATIVES["selection.vip_spa"] = {
    "auswahl": (
        "auswahl",
        "auswahl::VIP_SPA",
        "Python",
        "Stock auswahl VIP_SPA masks the columns whose VIP score is not above a hard-coded 0.3 and runs its own successive-projections search over the rest, running its projection chain from every start column and keeping the chain with the best three-fold cross-validation score. The canonical R pls procedure starts only at the maximum VIP score and takes the largest raw residual projection norm.",
    ),
}
ALTERNATIVES["selection.vissa"] = {
    "auswahl": (
        "auswahl",
        "auswahl::VISSA",
        "Python",
        "Stock auswahl VISSA fixes the number of returned columns, weights binary submodel sampling by selection frequency of the best submodel fraction and stops when its cross-validation score stalls, with NumPy RandomState draws. The canonical R pls procedure uses common Bernoulli uniforms, contiguous folds, a fixed iteration count and a final probability cutoff.",
    ),
}
ALTERNATIVES["selection.pso"] = {
    "pyswarms": (
        "pyswarms",
        "pyswarms::BinaryPSO",
        "Python",
        "Stock pyswarms BinaryPSO is only the particle optimizer: its ring neighbourhood and velocity update draw from NumPy's global generator seeded with the case seed, and the fitness is harness code (contiguous three-fold PLS RMSE). The canonical R pls procedure runs a global-best binary swarm on common SplitMix64 draws and updates and evaluates one particle before the next, so neighbourhood topology, update order and draw sequence differ.",
    ),
}

# ``selection.variable_select`` has three registry cells with different stock callables, so its alternatives are
# declared per registry cell. plsVarSel's VIP, SR and RC are filter *scores*: the stock package defines no top-k rule, so
# each cell's selection around the score is harness code (see ``CELL_ALTERNATIVE_SCOPES``).
CELL_ALTERNATIVES = {
    "selection.variable_select": {
        "variable_select_coef": {
            "plsvarsel": (
                "plsVarSel",
                "plsVarSel::RC",
                "R",
                "Stock plsVarSel::RC returns the absolute regression coefficient of the first response of a fitted model and defines no selection of its own. The canonical R pls procedure ranks the largest absolute coefficient over all response columns of the same pls::simpls.fit.",
            ),
        },
        "variable_select_sr": {
            "plsvarsel": (
                "plsVarSel",
                "plsVarSel::SR",
                "R",
                "Stock plsVarSel::SR ranks the selectivity ratio of a pls::plsr SIMPLS fit (scale=FALSE) and takes the top k. The canonical R pls procedure ranks the energy of the SIMPLS reconstruction against its residual, built from pls::simpls.fit scores and loadings.",
            ),
        },
        "variable_select_vip": {
            "plsvarsel": (
                "plsVarSel",
                "plsVarSel::VIP",
                "R",
                "Stock plsVarSel::VIP ranks a pls::plsr kernel-PLS fit (scale=FALSE) at the requested component count and takes the top k. The canonical R pls procedure computes VIP from pls::kernelpls.fit loading weights normalized per component and pooled by explained response energy.",
            ),
        },
    },
}


def alternatives(method: str, registry_id: str | None = None) -> dict:
    """The declared alternatives of one method, narrowed to one registry cell when the method has several."""
    if method in CELL_ALTERNATIVES:
        return CELL_ALTERNATIVES[method].get(registry_id, {}) if registry_id else {}
    return ALTERNATIVES.get(method, {})


def declared_methods() -> list[str]:
    return sorted({*ALTERNATIVES, *CELL_ALTERNATIVES})


# Versions an alternative's receipt may record. A different installed version is refused, not republished.
EXPECTED_VERSIONS = {
    "libpls": {"Octave": "10.3.0", "libPLS": "1.95"},
    "enpls": {"R": "4.3.3", "enpls": "6.1.1"},
    "carsalgo": {"R": "4.3.3", "carsAlgo": "0.5.0"},
    "plsvarsel": {"R": "4.3.3", "plsVarSel": "0.10.0"},
    "mdatools": {"R": "4.3.3", "mdatools": "0.15.0"},
    # A Python library runs in the SDK's own interpreter, so the receipt's host key is that interpreter.
    "auswahl": {"Python": "3.11.14", "auswahl": "0.9.0"},
    "pyswarms": {"Python": "3.11.14", "pyswarms": "1.3.0"},
}
R_ALTERNATIVE_DEPENDENCIES = {"carsAlgo": {"pls": "2.8-5"}}

# Source identity of the Python alternatives, checked against the receipt's ``reference_provenance``.
# auswahl was withdrawn upstream (PyPI and GitHub): its only identity is the git checkout the all-donors audit pinned.
# pyswarms is an index distribution whose installed files must match its RECORD.
PYTHON_SOURCES = {
    "auswahl": {
        "origin": "https://github.com/LSX-UniWue/auswahl.git",
        "revision": "ff7ad99e882603c5c1d7cb8a0e5d9e75bcd2cbe8",
        "note": "withdrawn upstream; local git checkout, no installable release",
    },
    "pyswarms": {"origin": "installed distribution", "note": "installed files verified against the distribution RECORD"},
}
# Library versions the Python alternatives were qualified against (numpy, scipy and scikit-learn change CV and PLS).
PYTHON_DEPENDENCIES = {"numpy": "1.26.4", "scikit-learn": "1.4.2", "scipy": "1.11.4"}

# An alternative is a whole stock selector unless it is listed here: the adapter of a whole selector only sets the stock
# function's parameters (a test checks that it calls the declared callable), while an adapted primitive is one stock
# component (the pyswarms optimizer) whose fitness and selection policy are harness code.
ALTERNATIVE_SCOPES = {
    "selection.pso": {"pyswarms": ADAPTED_PRIMITIVE},
}
# The same, per registry cell: plsVarSel::VIP, SR and RC return one score per column, and the top k taken from it is harness
# code (``plsVarSel`` offers no selection rule for them), so each row is an adapted primitive, not a stock selector.
CELL_ALTERNATIVE_SCOPES = {
    "selection.variable_select": {
        cell: {"plsvarsel": ADAPTED_PRIMITIVE}
        for cell in ("variable_select_coef", "variable_select_sr", "variable_select_vip")
    },
}
# What the package supplies and what the harness supplies in an adapted primitive, as the row words it.
ADAPTED_PARTS = {
    "selection.pso": ("optimizer", "the fitness and the selection policy"),
    "selection.variable_select": ("score", "the top k and its tie-break"),
}


def scope_of(method: str, alternative: str, registry_id: str | None = None) -> str:
    """``whole-method`` for a stock selector, ``adapted-primitive`` when harness code supplies the selection policy."""
    if alternative not in alternatives(method, registry_id):
        raise KeyError(f"{alternative!r} is not a declared alternative of {method}")
    if method in CELL_ALTERNATIVE_SCOPES:
        return CELL_ALTERNATIVE_SCOPES[method].get(registry_id, {}).get(alternative, WHOLE_METHOD)
    return ALTERNATIVE_SCOPES.get(method, {}).get(alternative, WHOLE_METHOD)

# The external callable behind each canonical selector reference adapter of the registry. Every adapter is a Python
# class that writes an R script and runs it with ``Rscript``; the only non-base callable that script calls is the
# ``pls`` primitive named here, and the selection policy around it is harness R code. A test regenerates this table from
# the registry, so a changed adapter cannot keep a stale entry.
CANONICAL_CALLABLES = {
    "_BackwardPlsReference": "pls::simpls.fit",
    "_CarsPathPlsReference": "pls::simpls.fit",
    "_EmcuveNoisePlsReference": "pls::simpls.fit",
    "_FixedWindowPlsReference": "pls::simpls.fit",
    "_GaPathPlsReference": "pls::simpls.fit",
    "_IpwPathPlsReference": "pls::simpls.fit",
    "_IrfPathPlsReference": "pls::simpls.fit",
    "_IrivPathPlsReference": "pls::simpls.fit",
    "_PlsCoefRankReference": "pls::simpls.fit",
    "_PsoPathPlsReference": "pls::simpls.fit",
    "_RandomFrogPathPlsReference": "pls::simpls.fit",
    "_RepPathPlsReference": "pls::simpls.fit",
    "_ScarsPathPlsReference": "pls::simpls.fit",
    "_SelectivityRatioPlsReference": "pls::simpls.fit",
    "_SharedPermutationPlsReference": "pls::simpls.fit",
    "_ShavingPlsReference": "pls::simpls.fit",
    "_SpaPathPlsReference": "pls::simpls.fit",
    "_StThresholdPlsReference": "pls::simpls.fit",
    "_StabilityPlsReference": "pls::simpls.fit",
    "_SynergyPlsReference": "pls::simpls.fit",
    "_T2WeightPlsReference": "pls::simpls.fit",
    "_UveNoisePlsReference": "pls::simpls.fit",
    "_VipKernelRankReference": "pls::kernelpls.fit",
    "_VipSpaPlsReference": "pls::simpls.fit",
    "_VissaPathPlsReference": "pls::simpls.fit",
    "_WvcScoresPlsReference": "pls::oscorespls.fit",
}


def third_party_params(spec, case, shape: tuple[int, int]) -> tuple[dict, dict]:
    """Parameters of a *new* third-party run, and the ambient registry defaults among them.

    The case's own reference parameters win. ``n_samples`` and ``n_features`` are the real fit-matrix shape (earlier
    archives carry the registry cell's 200 x 40, which no adapter reads and which stays in their sealed bytes). A
    registry-cell default the case does not set is returned as ambient so the recipe names it: the registry, not the
    case, asserts it.
    """
    ambient = {
        key: value
        for key, value in spec.cell_params.items()
        if key not in case.reference_parameters and key not in {"n_samples", "n_features"}
    }
    params = {**ambient, **case.reference_parameters, "n_samples": shape[0], "n_features": shape[1]}
    return params, ambient
