# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Declared distinct third-party selector procedures for SDK evidence."""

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
}


EXPECTED_VERSIONS = {
    "libpls": {"Octave": "10.3.0", "libPLS": "1.95"},
    "enpls": {"R": "4.3.3", "enpls": "6.1.1"},
    "plsvarsel": {"R": "4.3.3", "plsVarSel": "0.10.0"},
}
