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
}


EXPECTED_VERSIONS = {
    "libpls": {"Octave": "10.3.0", "libPLS": "1.95"},
    "enpls": {"R": "4.3.3", "enpls": "6.1.1"},
}
