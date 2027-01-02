"""Every public estimator class follows its parameters, its data and its rows.

``CASES`` names, for each class, a set of parameters and one change. For each
class the test checks four things on one data set:

* the change gives a different result (a case that shows nothing is an error);
* ``fit``, ``set_params``, ``fit`` again gives the result of a new object, also
  when the first ``fit`` was on other data;
* a row has the same result alone, in the batch and in another order;
* the attributes learned by ``fit`` are the same after a second ``fit``.

A new public class without a case makes ``test_every_public_class_has_a_case``
fail. ``test_results_equal_an_independent_computation`` compares the refitted
objects with SciPy, scikit-learn, NumPy or the generic native roles.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import warnings

import numpy as np
import pytest

pytest.importorskip("sklearn")

import n4m
import pls4all.sklearn as p4a
from n4m._impl import (
    advanced,
    aom_portfolio,
    augmentation,
    baseline,
    domain_invariant,
    feature_extraction,
    filters,
    linear_ridge_stack,
    native_sweeps,
    preprocessing,
    resampling,
    selection,
    splitters,
)
from n4m._spectral_encoding import GCU, LVSE
from n4m.compose.preprocessing import NativePreprocessingPipeline
from n4m.estimators.regression.sparse import GroupSparsePLS
from n4m.feature_selection.generic import Selector
from n4m.model_selection import aom_calibration
from sklearn.base import BaseEstimator, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

P = 48
AXIS = np.linspace(1100.0, 2480.0, P)


def _spectra(n: int, seed: int):
    rng = np.random.default_rng(seed)
    w = np.linspace(0, 1, P)
    c = rng.uniform(0.2, 1.2, (n, 4))
    bands = np.exp(-0.5 * ((w - np.c_[[0.2, 0.45, 0.65, 0.85]])
                           / np.c_[[0.05, 0.08, 0.04, 0.1]]) ** 2)
    x = (c @ bands) * rng.uniform(0.8, 1.2, (n, 1)) + 0.3
    x += rng.uniform(0, 0.3, (n, 1)) + 0.3 * w * rng.uniform(0.5, 1.5, (n, 1))
    x += rng.normal(0, 0.004, (n, P))
    y = 2 * c[:, 0] - 1.1 * c[:, 1] + 0.6 * c[:, 2] + rng.normal(0, 0.05, n)
    return x, y


X, Y = _spectra(42, 3)
X[3] += np.linspace(0, 3, P)
OTHER_X, OTHER_Y = _spectra(42, 11)
NEW, NEW_Y = _spectra(9, 5)
SECOND = X * 1.07 + 0.02 * np.sin(np.linspace(0, 6, P)) + 0.01
Y_OUT = Y.copy()
Y_OUT[5] += 6
Y_OUT[9] -= 2.2
LABELS = np.digitize(Y, np.quantile(Y, [1 / 3, 2 / 3]))
COUNTS = np.round(np.exp(Y / 2 + 1))
TIMES = np.random.default_rng(5).exponential(np.exp(-(Y - Y.mean())))
EVENTS = (np.random.default_rng(6).random(42) < 0.7).astype(int)
GROUPS = np.random.default_rng(1).permutation(np.repeat(np.arange(14), 3))
WEIGHTS = np.random.default_rng(3).uniform(0.2, 2, 42)
Y2 = np.c_[Y, 3 * X[:, 30] - Y**2]
BLOCKS = [12, 20, 16]


# --- how a class is fitted and read ---------------------------------------
# ``rows`` are the new rows of a runner; ``None`` when the class has no result
# for new rows.

class Transform:
    rows = NEW

    def fit(self, est, x, y):
        est.fit(x, y)

    def read(self, est, rows):
        return np.asarray(est.transform(rows))


class Predict(Transform):
    def read(self, est, rows):
        if hasattr(est, "decision_function"):
            return np.asarray(est.decision_function(rows))
        return np.asarray(est.predict(rows))


class WithTarget(Predict):
    """``fit(x, target)`` where the target is not the continuous ``y``."""

    def __init__(self, target):
        self.target = target

    def fit(self, est, x, y):
        est.fit(x, self.target)


class Survival(Predict):
    def fit(self, est, x, y):
        est.fit(x, TIMES, EVENTS)


class TargetSpectra(Predict):
    def fit(self, est, x, y):
        est.fit(x, y, X_target=SECOND)


class TargetTransform(Transform):
    def fit(self, est, x, y):
        est.fit(x, X_target=SECOND)


class TrainingRows(WithTarget):
    """The class refuses other rows: read its stored training results."""

    rows = None

    def __init__(self, target=None):
        self.target = target

    def fit(self, est, x, y):
        self.data = x
        est.fit(x, y if self.target is None else self.target)

    def read(self, est, rows):
        return super().read(est, self.data)


class WeightedTrainingRows(TrainingRows):
    def fit(self, est, x, y):
        self.data = x
        est.fit(x, y, sample_weight=WEIGHTS)


class Paired(Transform):
    def fit(self, est, x, y):
        est.fit(x, SECOND)


def _peaks(n):
    shift = np.linspace(-0.06, 0.06, n)[:, None]
    w = np.linspace(0, 1, P)
    return (np.exp(-((w - 0.3 - shift) / 0.04) ** 2)
            + 0.7 * np.exp(-((w - 0.7 + shift) / 0.05) ** 2))


class Peaks(Transform):
    """Narrow bands that move from row to row."""

    rows = _peaks(9)

    def fit(self, est, x, y):
        est.fit(_peaks(42) if x is X else x)


class PairedTargets(Transform):
    rows = NEW_Y

    def fit(self, est, x, y):
        est.fit(y, 2 * y + 0.3)


class Axis(Transform):
    def fit(self, est, x, y):
        est.fit(AXIS if x is X else AXIS + 7)


class Mask(Transform):
    def fit(self, est, x, y):
        est.fit(x)

    def read(self, est, rows):
        return np.asarray(est.apply(rows)[0])


class MaskTraining(Mask):
    rows = X


class MaskTargets(Mask):
    rows = Y_OUT

    def fit(self, est, x, y):
        est.fit(Y_OUT if x is X else y)


class Discretize(Transform):
    rows = NEW_Y.reshape(-1, 1)

    def fit(self, est, x, y):
        est.fit(y.reshape(-1, 1))


class Augment(Transform):
    """Random draws belong to the batch: a row alone gets other draws."""

    rows = None

    def read(self, est, rows):
        return np.asarray(est.fit(X).transform(X))


class Split(Transform):
    rows = None

    def __init__(self, *data):
        self.data = data

    def fit(self, est, x, y):
        if x is not X:
            shift = tuple(np.roll(d, 5, axis=0) for d in self.data)
            self._folds(est, shift)

    def read(self, est, rows):
        return self._folds(est, self.data)

    @staticmethod
    def _folds(est, data):
        folds = est.split(*data)
        folds = [folds] if isinstance(folds, tuple) else list(folds)
        return np.concatenate(
            [np.r_[np.asarray(a), -1, np.asarray(b), -2] for a, b in folds])


T, PR, TR = Transform(), Predict(), TrainingRows()
AUG = Augment()
CHAIN_A, CHAIN_B = [("detrend_poly", (1,))], [("savgol_derivative", (7, 2, 1))]
SCREEN = dict(max_chains=4, top_k=4)
FOUR = dict(n_components=4)


def _endpoints():
    return {"ridge": Ridge(1.0), "pls": PLSRegression(3)}


def _routes(alpha):
    names = (
        "p700_truebank_endpoint_portfolio", "default", "small", "p700", "pgt1200")
    return dict.fromkeys(names, Ridge(alpha))


def _composite(mode="any"):
    return dict(mode=mode, filters=[
        filters.HighLeverageFilter(threshold_multiplier=1.0, n_components=3),
        filters.SpectralQualityFilter(
            min_variance=float(np.median(X.var(axis=1)))),
    ])


A, F, S = advanced, filters, splitters
FX, PP, BL, RS = feature_extraction, preprocessing, baseline, resampling
W, AP, NS = native_sweeps, aom_portfolio, selection
CAL = dict(max_components=5)

# class: (parameters, change, runner)
CASES: dict[type, tuple[dict, dict, Transform]] = {
    # transforms
    PP.SNV: ({}, dict(ddof=1), T),
    PP.MSC: ({}, {}, T),
    PP.EMSC: ({}, dict(degree=1), T),
    PP.RNV: ({}, dict(k=1.0), T),
    PP.LSNV: ({}, dict(window=7), T),
    PP.AreaNormalization: (dict(method="sum"), dict(method="trapz"), T),
    PP.BaselineCenter: ({}, {}, T),
    PP.SimpleScale: ({}, {}, T),
    PP.Normalize: ({}, dict(feature_max=3.0), T),
    PP.Derivate: ({}, dict(order=2), T),
    PP.FirstDerivative: ({}, dict(delta=2.0), T),
    PP.SecondDerivative: ({}, dict(delta=2.0), T),
    PP.SavitzkyGolay: (dict(window_length=7), dict(deriv=1), T),
    PP.Gaussian: ({}, dict(sigma=2.0), T),
    PP.NorrisWilliams: ({}, dict(gap=3), T),
    PP.LogTransform: ({}, dict(base=10.0), T),
    PP.ToAbsorbance: ({}, dict(is_percent=True), T),
    PP.FromAbsorbance: ({}, dict(is_percent=True), T),
    PP.KubelkaMunk: ({}, dict(is_percent=True), T),
    PP.FractionToPercent: ({}, {}, T),
    PP.PercentToFraction: ({}, {}, T),
    BL.AirPLS: ({}, dict(lam=100.0), T),
    BL.ArPLS: ({}, dict(lam=100.0), T),
    BL.AsLS: ({}, dict(lam=100.0), T),
    BL.BEADS: ({}, dict(lam_0=1.0), T),
    BL.IAsLS: ({}, dict(lam=100.0), T),
    BL.Detrend: ({}, dict(polyorder=2), T),
    BL.ModPoly: ({}, dict(polyorder=4), T),
    BL.IModPoly: ({}, dict(polyorder=4), T),
    BL.RollingBall: ({}, dict(half_window=5), T),
    BL.SNIP: ({}, dict(max_half_window=5), T),
    FX.EPO: ({}, dict(scale=False), T),
    FX.OSC: ({}, dict(n_components=2), T),
    FX.FlexiblePCA: ({}, dict(n_components=3.0), T),
    FX.FlexibleSVD: ({}, dict(n_components=3.0), T),
    FX.FCKStaticTransformer: (
        dict(kernel_size=7, alphas=[0.5], sigmas=[1.0]), dict(kernel_size=11), T),
    augmentation.Haar: ({}, {}, T),
    augmentation.Wavelet: ({}, dict(family="db4"), T),
    augmentation.WaveletDenoise: ({}, dict(level=1), T),
    augmentation.WaveletFeatures: ({}, dict(max_level=2), T),
    augmentation.WaveletPCA: ({}, dict(n_components=3.0), T),
    augmentation.WaveletSVD: ({}, dict(n_components=3.0), T),
    RS.CropTransformer: (dict(start=0, end=20), dict(start=4), T),
    RS.ResampleTransformer: (dict(num_samples=20), dict(num_samples=30), T),
    RS.Resampler: (
        dict(target_wavelengths=np.linspace(1200, 2300, 30)), dict(method=1), Axis()),
    RS.IntegerKBinsDiscretizer: ({}, dict(n_bins=3), Discretize()),
    RS.RangeDiscretizer: (
        dict(edges=[0.0, 0.5, 1.0]), dict(edges=[0.2, 1.4]), Discretize()),
    A.WeightedSNV: ({}, dict(ddof=1), T),
    A.PiecewiseSNV: ({}, dict(window_size=9), T),
    A.PiecewiseMSC: ({}, dict(window_size=9), T),
    A.LocalizedMSC: ({}, dict(window_size=9), T),
    A.CrossCorrelationAlignment: (dict(max_shift=1), dict(reference=X[0]), T),
    A.IcoshiftAlignment: ({}, dict(interval_size=12), Peaks()),
    A.DynamicTimeWarpingAlignment: ({}, dict(reference=X[0]), T),
    A.CorrelationOptimizedWarping: ({}, dict(interval_size=8), T),
    A.VarianceFilter: (dict(top_k=8), dict(top_k=5), T),
    A.CorrelationFilter: (dict(top_k=8), dict(top_k=5), T),
    A.IntervalGenerator: (dict(interval_size=8), dict(interval_size=12), T),
    A.DirectStandardization: (dict(ridge=1e-3), dict(ridge=1.0), Paired()),
    A.RobustDirectStandardization: (dict(ridge=1e-3), dict(ridge=1.0), Paired()),
    A.PiecewiseDirectStandardization: (
        dict(ridge=1e-3), dict(window_size=3), Paired()),
    A.ScoreAugmentedProjectionStandardization: (
        dict(ridge=1e-3), dict(n_components=2), Paired()),
    A.LocalCentering: ({}, {}, Paired()),
    A.SlopeBiasCorrection: ({}, {}, PairedTargets()),
    # ``transform`` is iterative and stops on the whole batch: with the default
    # ``tol`` a row alone differs in the fourth digit.
    GCU: (dict(rank=2, tol=1e-12, max_iter=5000), dict(rank=4), T),
    LVSE: (dict(width=16, rank=2), dict(rank=3), T),
    NativePreprocessingPipeline: (
        dict(operators=CHAIN_A), dict(operators=[("detrend_poly", (2,))]), T),
    p4a.DSTransformer: ({}, {}, TargetTransform()),
    p4a.PDSTransformer: ({}, dict(window_half_width=2), TargetTransform()),
    # sample filters
    F.YOutlierFilter: ({}, dict(threshold=0.3), MaskTargets()),
    F.XOutlierFilter: (
        dict(use_threshold=True, threshold=5.0, n_components=2),
        dict(threshold=1.0), MaskTraining()),
    F.HighLeverageFilter: (
        dict(threshold_multiplier=1.0, n_components=3), dict(n_components=6), MaskTraining()),
    F.SpectralQualityFilter: (
        {}, dict(min_variance=float(np.median(X.var(axis=1)))), MaskTraining()),
    F.CompositeFilter: (_composite(), dict(mode="all"), MaskTraining()),
    # splitters
    S.KennardStoneSplitter: ({}, dict(test_size=0.4), Split(X)),
    S.SPXYSplitter: ({}, dict(test_size=0.4), Split(X, Y[:, None])),
    S.KMeansSplitter: ({}, dict(test_size=0.4), Split(X)),
    S.SPlitSplitter: ({}, dict(seed=3), Split(X)),
    S.KBinsStratifiedSplitter: ({}, dict(seed=3), Split(Y[:, None])),
    S.SystematicCircularSplitter: ({}, dict(seed=3), Split(Y[:, None])),
    S.SPXYFoldSplitter: (
        dict(y_metric="euclidean"), dict(n_splits=3), Split(X, Y_OUT)),
    S.SPXYGroupFoldSplitter: (
        dict(y_metric="euclidean"), dict(n_splits=3), Split(X, Y_OUT, GROUPS)),
    S.BinnedStratifiedGroupKFoldSplitter: (
        {}, dict(n_splits=3), Split(Y[:, None], GROUPS)),
    # regressors and classifiers of pls4all
    p4a.PLSRegression: ({}, dict(n_components=4), PR),
    p4a.OPLSRegression: ({}, dict(n_components=3), PR),
    p4a.PCR: ({}, dict(n_components=4), PR),
    p4a.SparsePLSRegression: ({}, dict(n_components=4), PR),
    p4a.PLSCanonical: (dict(n_components=1), dict(scale_x=False), PR),
    p4a.PLSSVD: (dict(n_components=1), dict(scale_x=False), PR),
    p4a.Ridge: ({}, dict(alpha=10.0), PR),
    p4a.SparseSimplsRegression: ({}, dict(sparsity_lambda=0.6), PR),
    p4a.CPPLSRegression: ({}, dict(n_components=4), PR),
    p4a.ECRegression: ({}, dict(alpha=0.9), PR),
    p4a.DIPLSRegression: ({}, dict(di_lambda=50.0), TargetSpectra()),
    p4a.MIRPLSRegression: ({}, dict(n_components=1), WithTarget(Y2)),
    p4a.MBPLSRegression: (
        dict(block_sizes=BLOCKS), dict(scale_y=True), WithTarget(Y2)),
    p4a.NPLSRegression: (
        dict(mode_j=8, mode_k=6), dict(n_components=3), PR),
    p4a.O2PLSRegression: (
        dict(n_predictive=1, n_y_orthogonal=0), dict(n_x_orthogonal=0),
        WithTarget(Y2)),
    p4a.PLSGLMRegressor: ({}, dict(poisson=True), WithTarget(COUNTS)),
    p4a.KernelPLSRegression: (dict(gamma=0.1), dict(gamma=0.5), TR),
    p4a.WeightedPLSRegression: (
        {}, dict(n_components=4), WeightedTrainingRows()),
    p4a.RobustPLSRegression: (
        {}, dict(huber_k=0.4), PR),
    p4a.RidgePLSRegression: ({}, dict(ridge_lambda=100.0), PR),
    p4a.ContinuumRegression: ({}, dict(alpha=0.9), PR),
    p4a.RecursivePLSRegression: (
        dict(window_size=20), dict(window_size=25), TR),
    p4a.LWPLSRegression: ({}, dict(n_neighbors=12), TR),
    p4a.MissingAwareNipalsRegression: ({}, dict(n_components=4), TR),
    p4a.GroupSparsePLSRegression: (
        dict(group_assignment=np.repeat(np.arange(8), 6), keep_groups=5),
        dict(keep_groups=2), PR),
    p4a.FusedSparsePLSRegression: ({}, dict(l1_lambda=0.9), PR),
    p4a.BaggingPLSRegression: (dict(n_estimators=5), dict(seed=3), PR),
    p4a.BoostingPLSRegression: (dict(n_estimators=5), dict(learning_rate=0.5), PR),
    p4a.RandomSubspacePLSRegression: (dict(n_estimators=5), dict(seed=3), PR),
    p4a.GPRPLSRegression: ({}, dict(length_scale=0.3), TR),
    p4a.SOPLSRegression: (
        dict(n_components_per_block=[2, 1, 1], block_sizes=BLOCKS),
        dict(n_components_per_block=[1, 1, 2]), TR),
    p4a.ROSARegression: (dict(block_sizes=BLOCKS), dict(n_components=5), TR),
    p4a.PLSDAClassifier: ({}, dict(n_components=4), WithTarget(LABELS)),
    p4a.OPLSDAClassifier: ({}, dict(n_components=3), WithTarget(LABELS)),
    p4a.SparsePLSDAClassifier: ({}, dict(n_components=1), WithTarget(LABELS)),
    p4a.PLSLogisticClassifier: ({}, dict(n_components=1), TrainingRows(LABELS)),
    p4a.PLSLDAClassifier: ({}, dict(n_components=4), WithTarget(LABELS)),
    p4a.PLSQDAClassifier: ({}, dict(n_components=4), WithTarget(LABELS)),
    p4a.PLSCoxRegressor: ({}, dict(n_components=1), Survival()),
    # regressors of n4m
    domain_invariant.DIPLS: ({}, dict(di_lambda=50.0), TargetSpectra()),
    linear_ridge_stack.LinearRidgeStackRegressor: (
        {}, dict(alphas=[100.0], meta_alphas=[10.0]), PR),
    GroupSparsePLS: (
        dict(group_assignment=np.repeat(np.arange(8), 6), keep_groups=5),
        dict(keep_groups=2), PR),
    W.NativeRidgeRegressor: ({}, dict(alpha=50.0), PR),
    W.NativePLSRegressor: ({}, dict(n_components=4), PR),
    W.NativePCRRegressor: ({}, dict(n_components=4), PR),
    W.NativeRidgePLSRegressor: ({}, dict(ridge_lambda=100.0), PR),
    W.NativeRobustPLSRegressor: ({}, dict(huber_k=0.4), PR),
    W.NativeWeightedPLSRegressor: (
        dict(sample_weights=WEIGHTS), dict(n_components=4), PR),
    W.NativeECRRegressor: ({}, dict(alpha=0.9), PR),
    W.NativeContinuumRegressionRegressor: ({}, dict(alpha=0.9), PR),
    W.NativeCPPLSRegressor: ({}, dict(n_components=4), PR),
    W.NativeMomentSweepRegressor: ({}, dict(ridge_lambdas=(100.0,)), PR),
    W.NativeMomentStackRegressor: ({}, dict(n_components=1), PR),
    W.NativePOPPLSRegressor: ({}, dict(max_components=1), PR),
    W.NativeAOMPLSRegressor: ({}, dict(max_components=1), PR),
    W.NativeAOMSweepRegressor: ({}, dict(ridge_lambdas=(100.0,)), PR),
    W.NativeAOMChainSweepRegressor: (
        dict(chains=[CHAIN_A]), dict(chains=[CHAIN_B]), PR),
    W.NativeAOMFixedCandidateRegressor: (
        dict(chain=CHAIN_A), dict(chain=CHAIN_B), PR),
    W.NativeAOMChainRidgePLSRegressor: ({}, dict(n_components=4), PR),
    W.NativeAOMRobustHPORegressor: ({}, dict(heads=("ridge",)), PR),
    W.NativeAOMRidgeBlenderRegressor: ({}, dict(ridge_lambdas=(100.0,)), PR),
    W.NativeAOMRidgeGlobalRegressor: ({}, dict(ridge_lambdas=(100.0,)), PR),
    W.NativeAOMRidgeSuperblockRegressor: ({}, dict(alpha=1e6), PR),
    W.NativeAOMRidgeMKLSuperblockRegressor: ({}, dict(alpha=100.0), PR),
    W.NativeAOMRidgeActiveSuperblockRegressor: ({}, dict(alpha=1e6), PR),
    W.NativeAOMRidgePLSSuperblockRegressor: ({}, dict(n_components=4), PR),
    W.NativeAOMPLSSuperblockRegressor: ({}, dict(n_components=4), PR),
    W.NativeAOMOperatorPLSStackRegressor: ({}, dict(alphas=(1000.0,)), PR),
    W.NativeAOMSavgolFocusRegressor: ({}, dict(ridge_lambdas=(1e4,), heads=("ridge",)), PR),
    W.NativeAOMStrictFamilyLiteRegressor: (
        {}, dict(ridge_lambdas=(1e4,), heads=("ridge",)), PR),
    W.NativeAOMStagedChainCampaignRegressor: (
        SCREEN, dict(ridge_lambdas=(1e4,), heads=("ridge",)), PR),
    W.NativeAOMScreenRefitRegressor: (
        dict(pls_components=(1, 2), **SCREEN),
        dict(ridge_lambdas=(1e4,), heads=("ridge",)), PR),
    W.NativeAOMMomentScreenRefitRegressor: (
        SCREEN, dict(ridge_lambdas=(1e4,), pls_components=(1,)), PR),
    W.NativeAOMMomentRidgeScreenRefitRegressor: (
        SCREEN, dict(ridge_lambdas=(1e4,)), PR),
    W.NativeAOMMomentPLSScreenRefitRegressor: (
        SCREEN, dict(pls_components=(1,)), PR),
    W.NativeAOMMomentPLSExactScreenRefitRegressor: (
        SCREEN, dict(pls_components=(1,)), PR),
    aom_calibration.AOMPLSRegressor: (CAL, dict(max_components=1), PR),
    aom_calibration.FastAOMPLSRegressor: (CAL, dict(branches=("snv",)), PR),
    aom_calibration.AOMRidgeRegressor: (CAL, dict(alphas=[1e4]), PR),
    aom_calibration.FastAOMRidgeRegressor: (CAL, dict(alphas=[1e4]), PR),
    AP.AOMPreprocessingChain: (
        dict(steps=[("d", BL.Detrend(1))]), dict(steps=[("d", BL.Detrend(2))]), T),
    AP.AOMControlSelector: (
        dict(chain_bank={"raw": AP.AOMPreprocessingChain()}),
        dict(alphas=(1e4,)), PR),
    AP.AOMRobustHPORegressor: ({}, dict(heads=("ridge",), alphas=(1e4,)), PR),
    AP.AOMRobustHPOCompact: ({}, dict(cv=2), PR),
    AP.AOMRobustHPOWide: (dict(cv=2), dict(ensemble_top_k=1), PR),
    AP.AOMOperatorPLSStack: ({}, dict(alphas=(1e4,)), PR),
    AP.AOMRidgeBlender: ({}, dict(alphas=(1e4,)), PR),
    AP.AOMFallbackBlendGate: (
        dict(base_estimator=Ridge(100.0), candidate_estimator=PLSRegression(3)),
        dict(blend_weights=(0.0, 0.5)), PR),
    AP.AOMMidPEndpointStack: (
        dict(endpoint_estimators=_endpoints()),
        dict(endpoint_estimators={"ridge": Ridge(9.0), "pls": PLSRegression(2)}), PR),
    AP.AOMTrueBankEndpointPortfolio: (
        dict(endpoint_estimators=_endpoints()),
        dict(endpoint_estimators={"ridge": Ridge(9.0)}), PR),
    AP.AOMEndpointMarginStabilityGate: (
        dict(stack_estimator=Ridge(1.0), endpoint_estimators=_endpoints()),
        dict(endpoint_estimators={"a": Ridge(9.0), "b": Ridge(8.0)},
             stack_estimator=Ridge(5.0)), PR),
    # selectors: ``transform`` gives the selected columns
    Selector: (
        dict(method="selection.spa"),
        dict(method_params={"m_max": 4}), T),
    NS.VariableSelect: (dict(top_k=8), dict(top_k=5), T),
}

_SELECTORS = {
    "BVE": (FOUR, dict(seed=3)),
    "BiPLS": ({}, dict(n_intervals=6)),
    "CARS": (dict(n_runs=20), dict(n_runs=8)),
    "EMCUVE": (dict(n_runs=30, n_ensembles=5), dict(vote_threshold=1.0)),
    "GA": (dict(n_runs=2, n_evaluations=60, max_components=5), dict(seed=3)),
    "IPW": (FOUR, dict(threshold=0.1)),
    "IRF": (dict(n_components=3, n_iterations=60), dict(window_size=6)),
    "IRIV": (dict(n_components=3), dict(n_folds=3)),
    "PSO": (dict(n_swarm=8, n_iterations=10), dict(seed=3)),
    "RandomFrog": (dict(top_k=8, n_components=4, n_iterations=300), dict(top_k=5)),
    "Randomization": (dict(n_permutations=60), dict(alpha=0.6)),
    "REP": (FOUR, dict(seed=3)),
    "SCARS": (dict(n_loops=10, n_monte_carlo=20), dict(n_components=4)),
    "Shaving": (FOUR, dict(method="VIP")),
    "SiPLS": ({}, dict(combination_size=1)),
    "SPA": ({}, dict(m_max=4)),
    "ST": (dict(n_components=3), dict(shrink=(0.7, 0.9))),
    "Stability": (dict(top_k=8, n_runs=60), dict(top_k=5)),
    "T2": (FOUR, dict(alpha_thresholds=(0.5,))),
    "UVE": (dict(noise_features=10, noise_scale=1.0), dict(noise_seed=5)),
    "VIPSPA": ({}, dict(vip_threshold=0.7)),
    "VISSA": (dict(n_components=4, n_submodels=200), dict(seed=3)),
    "WVC": (dict(top_k=8), dict(top_k=5)),
    "WVCThreshold": ({}, dict(threshold=0.8)),
    "VIP": (dict(top_k=8), dict(top_k=5)),
    "Coefficient": (dict(top_k=8), dict(top_k=5)),
    "SelectivityRatio": (dict(top_k=8), dict(top_k=5)),
    "Interval": ({}, dict(interval_width=6)),
}
for _name, (_base, _change) in _SELECTORS.items():
    CASES[getattr(p4a, f"{_name}Selector")] = (_base, _change, T)
    if hasattr(NS, _name):
        CASES[getattr(NS, _name)] = (_base, _change, T)

# ``apply`` of an augmenter draws random numbers. The objects have no
# ``set_params``; the test compares two objects and two seeds.
_AUGMENTER = {
    "DeadBandAugmenter": dict(probability=0.9),
    "MoistureAugmenter": dict(water_activity_delta=0.2),
    "TemperatureAugmenter": dict(temperature_delta=4.0),
    "BatchEffectAugmenter": dict(offset_std=0.02),
    "EdgeCurvatureAugmenter": dict(asymmetry=0.2),
    "ChannelDropout": dict(dropout_prob=0.3),
}
# These draw nothing: the second value is a parameter of the calculation.
_AUGMENTER_CHANGE = {
    "SplineSmoothingAugmenter": {},
    "EdgeArtifactsAugmenter": dict(overall_strength=2.0),
    "EdgeCurvatureAugmenter": dict(curvature_strength=0.05),
    "DetectorRollOffAugmenter": dict(effect_strength=2.0),
    "MoistureAugmenter": dict(water_activity_delta=0.4),
    "TemperatureAugmenter": dict(temperature_delta=8.0),
    "InstrumentalBroadeningAugmenter": dict(fwhm=30.0),
    "StrayLightAugmenter": dict(stray_light_fraction=0.01),
    "ParticleSizeAugmenter": dict(mean_size_um=20.0),
}
for _cls in vars(augmentation).values():
    if (inspect.isclass(_cls) and issubclass(_cls, augmentation._AugmenterBase)
            and not _cls.__name__.startswith("_")):
        _name = _cls.__name__
        _base = _AUGMENTER.get(_name, {}) | dict(seed=5)
        if "wavelengths" in inspect.signature(_cls).parameters:
            _base["wavelengths"] = AXIS
        CASES[_cls] = (_base, _AUGMENTER_CHANGE.get(_name, dict(seed=6)), AUG)

# Public classes that are not estimators of one data set.
NO_CASE = {
    "AffinePredictor": "a fitted linear equation, made by LinearRidgeStackRegressor",
    "AOMStructuralPolicy": "routes to the estimators of the caller",
    "AOMStructuralPolicyWithP700BlockLocalAdmission": "routes, as above",
    "AOMStructuralPolicyWithP700ProtocolUnified": "routes, as above",
    "AOMStructuralPolicyWithPgt1200Admissions": "routes, as above",
}

# ``transform`` returns intervals, not one row for each sample.
NOT_BY_ROW = {A.IntervalGenerator}


def _public_classes():
    names = ["n4m"] + [
        m.name for m in pkgutil.walk_packages(n4m.__path__, "n4m.")
        if not any(part.startswith("_") for part in m.name.split(".")[1:])
        and not m.name.startswith("n4m.roles")
    ]
    found = {getattr(p4a, name) for name in p4a.__all__}
    for name in names:
        module = importlib.import_module(name)
        values = [getattr(module, attr, None)
                  for attr in getattr(module, "__all__", dir(module))]
        found.update(value for value in values if inspect.isclass(value))
    return {
        cls for cls in found
        if inspect.isclass(cls)
        and cls.__module__.split(".")[0] in ("n4m", "pls4all")
        and not cls.__module__.startswith("n4m.roles")
        and any(hasattr(cls, m) for m in ("fit", "transform", "predict", "split"))
    }


def _new(cls, params):
    # Each object gets its own sub-estimators.
    return cls(**(_composite(params["mode"]) if cls is F.CompositeFilter else params))


def _read(runner, est, rows=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return runner.read(est, runner.rows if rows is None else rows)


def _fit(runner, est, x=X, y=Y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runner.fit(est, x, y)
    return est


def _same(a, b):
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def _learned(est):
    found = {}
    for name in dir(est):
        if name.startswith("_") or not name.endswith("_"):
            continue
        try:
            value = np.asarray(getattr(est, name))
        except (AttributeError, NotImplementedError, ValueError):
            continue
        if value.dtype.kind in "biuf":
            found[name] = value.copy()
    return found


def _case_id(cls):
    return f"{cls.__module__.split('.')[0]}.{cls.__name__}"


@pytest.fixture(params=CASES, ids=_case_id)
def case(request):
    return request.param, *CASES[request.param]


def test_every_public_class_has_a_case():
    missing = {c.__name__ for c in _public_classes() - set(CASES)}
    assert missing == set(NO_CASE)


def test_refit_after_a_change_equals_a_new_object(case):
    cls, base, change, runner = case
    before = _read(runner, _fit(runner, _new(cls, base)))
    expected = _read(runner, _fit(runner, _new(cls, base | change)))
    if change:
        assert not _same(before, expected), "the change shows nothing on this data"
    if not hasattr(cls, "set_params"):
        assert _same(_read(runner, _fit(runner, _new(cls, base))), before)
        return
    for x, y in ((X, Y), (OTHER_X, OTHER_Y)):
        used = _fit(runner, _new(cls, base), x, y)
        _read(runner, used)
        used.set_params(**change)
        assert _same(_read(runner, _fit(runner, used)), expected)
    used = _fit(runner, _new(cls, base))
    for name, value in change.items():
        setattr(used, name, value)
    assert _same(_read(runner, _fit(runner, used)), expected)


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if CASES[c][2].rows is not None and c not in NOT_BY_ROW],
    indirect=True,
    ids=_case_id,
)
def test_a_row_does_not_depend_on_the_other_rows(case):
    cls, base, _change, runner = case
    est = _fit(runner, _new(cls, base))
    rows = runner.rows
    batch = _read(runner, est)
    order = np.random.default_rng(0).permutation(len(rows))
    alone = np.concatenate([_read(runner, est, rows[i:i + 1]) for i in range(len(rows))])
    scale = max(1.0, np.abs(batch.astype(float)).max())
    np.testing.assert_allclose(alone, batch, rtol=0, atol=1e-10 * scale)
    np.testing.assert_allclose(
        _read(runner, est, rows[order]), batch[order], rtol=0, atol=1e-10 * scale)


def test_learned_attributes_repeat(case):
    cls, base, _change, runner = case
    first = _learned(_fit(runner, _new(cls, base)))
    # Freed blocks with other values: an array that nobody fills shows them.
    for size in {v.shape for v in first.values()} | {(P,)}:
        _ = [np.full(size, 1.2345) for _ in range(20)]
    second = _learned(_fit(runner, _new(cls, base)))
    assert first.keys() == second.keys()
    for name, value in first.items():
        assert _same(value, second[name]), name


class _AnyKeywords(PP.SavitzkyGolay):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class _AnyArguments(PP.SavitzkyGolay):
    def __init__(self, *args):
        super().__init__(*args)


class _OtherParameter(PP.SavitzkyGolay):
    def __init__(self, half_width):
        super().__init__(window_length=2 * half_width + 1)


class _NoParameter(PP.SavitzkyGolay):
    def __init__(self):
        super().__init__(window_length=7)


@pytest.mark.parametrize("make", [
    lambda: _AnyKeywords(window_length=7), lambda: _AnyArguments(7),
    lambda: _OtherParameter(3), _NoParameter,
], ids=["keywords", "arguments", "other parameter", "no parameter"])
def test_a_subclass_may_have_any_constructor(make):
    from scipy.signal import savgol_filter

    def expected(window):
        return savgol_filter(NEW, window, 2, mode="mirror", axis=1)

    used = make().fit(X)
    np.testing.assert_allclose(used.transform(NEW), expected(7), rtol=0, atol=1e-10)
    # A value assigned before or after the first fit is used, as in the class itself.
    for est in (make(), used):
        est.window_length = 9
        np.testing.assert_allclose(
            est.fit(X).transform(NEW), expected(9), rtol=0, atol=1e-10)


def _savgol():
    from scipy.signal import savgol_filter
    return savgol_filter(NEW, 7, 2, deriv=1, mode="mirror", axis=1)


def _gaussian():
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(NEW, 2.0, axis=1, mode="reflect")


def _detrend():
    t = np.arange(P)
    return NEW - np.stack([np.polyval(np.polyfit(t, row, 2), t) for row in NEW])


def _snv():
    return (NEW - NEW.mean(1, keepdims=True)) / NEW.std(1, ddof=1, keepdims=True)


def _pca():
    from sklearn.decomposition import PCA
    return np.abs(PCA(3).fit(X).transform(NEW))


def _pls(n):
    return PLSRegression(n, scale=True).fit(X, Y).predict(NEW).ravel()


def _ridge():
    return Ridge(10.0).fit(X, Y).predict(NEW)


def _role(name, *fit, read="transform", **params):
    from n4m import roles

    def run():
        model = getattr(roles, name)(**params).fit(X, *fit)
        return np.asarray(getattr(model, read)(NEW))
    return run


REFERENCES = {
    PP.SavitzkyGolay: (_savgol, 1e-10),
    PP.Gaussian: (_gaussian, 1e-10),
    PP.SNV: (_snv, 1e-10),
    BL.Detrend: (_detrend, 1e-9),
    FX.FlexiblePCA: (_pca, 1e-7),
    RS.CropTransformer: (lambda: NEW[:, 4:20], 0),
    p4a.PLSRegression: (lambda: _pls(4), 1e-7),
    p4a.Ridge: (_ridge, 1e-7),
    p4a.PCR: (_role("PCR", Y, read="predict", n_components=4), 1e-7),
    p4a.PLSLDAClassifier: (_role("PLSLDA", LABELS, read="decision_function", n_components=4), 0),
    p4a.PLSQDAClassifier: (_role("PLSQDA", LABELS, read="decision_function", n_components=4), 0),
    BL.AsLS: (_role("AsLS", lam=100.0), 1e-9),
    BL.ArPLS: (_role("ArPLS", lam=100.0), 1e-9),
    BL.SNIP: (_role("SNIP", max_half_window=5), 1e-9),
    PP.NorrisWilliams: (_role(
        "NorrisWilliams", gap=3, formulation="smooth_then_difference"), 1e-9),
}


@pytest.mark.parametrize("cls", REFERENCES, ids=lambda c: c.__name__)
def test_results_equal_an_independent_computation(cls):
    if cls in (PP.SavitzkyGolay, PP.Gaussian):
        pytest.importorskip("scipy")
    base, change, runner = CASES[cls]
    reference, atol = REFERENCES[cls]
    used = _fit(runner, _new(cls, base), OTHER_X, OTHER_Y)
    _read(runner, used)
    used.set_params(**change)
    actual = _read(runner, _fit(runner, used))
    if cls is FX.FlexiblePCA:
        actual = np.abs(actual)
    np.testing.assert_allclose(
        actual.reshape(len(NEW), -1), reference().reshape(len(NEW), -1),
        rtol=0, atol=atol)


def test_scikit_learn_copies_the_classes_with_lists_as_settings():
    """``clone`` wants the settings as they were given: the class must not convert them."""
    from n4m._impl import aom_portfolio, native_sweeps
    from n4m._impl.filters import CompositeFilter, HighLeverageFilter

    copied = 0
    for module in (aom_portfolio, native_sweeps):
        for name, role in vars(module).items():
            if not (isinstance(role, type) and issubclass(role, BaseEstimator) and role.__module__ == module.__name__):
                continue
            settings = inspect.signature(role).parameters
            lists = {key: [2, 3] for key in ("components", "pls_components") if key in settings}
            lists |= {key: [0.1, 1.0] for key in ("alphas", "ridge_lambdas") if key in settings}
            if name.startswith("_") or not lists or any(value.default is value.empty for value in settings.values()):
                continue
            copy = clone(role(**lists))
            assert {key: getattr(copy, key) for key in lists} == lists, name
            copied += 1
    assert copied >= 15
    parts = [HighLeverageFilter()]
    assert len(clone(CompositeFilter(filters=parts)).add(HighLeverageFilter()).filters) == 2
    assert len(parts) == 1
