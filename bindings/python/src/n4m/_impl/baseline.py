# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Baseline correction wrappers."""
from __future__ import annotations

import ctypes

from .._errors import check
from .._ffi import lib
from .estimator_base import StatelessOperator


class Detrend(StatelessOperator):
    """Polynomial baseline subtraction."""

    _C_PREFIX = "n4m_transform_detrend"

    def __init__(self, polyorder: int = 1):
        super().__init__()
        self.polyorder = int(polyorder)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_detrend_create(ctypes.byref(h), ctypes.c_int32(self.polyorder)),
            "n4m_transform_detrend_create",
        )
        return h


class AsLS(StatelessOperator):
    """Asymmetric Least Squares (Eilers & Boelens 2005)."""

    _C_PREFIX = "n4m_transform_asls"

    def __init__(self, lam: float = 1e6, p: float = 1e-2,
                 max_iter: int = 50, tol: float = 1e-3):
        super().__init__()
        self.lam = float(lam)
        self.p = float(p)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_asls_create(
                ctypes.byref(h),
                ctypes.c_double(self.lam),
                ctypes.c_double(self.p),
                ctypes.c_int32(self.max_iter),
                ctypes.c_double(self.tol),
            ),
            "n4m_transform_asls_create",
        )
        return h


class AirPLS(StatelessOperator):
    """airPLS as the authors' airPLS.m (Zhang, Chen and Liang 2010).

    ``edge_fraction`` and ``edge_weight`` are the authors' edge weights (wep, p);
    0 and 0 give Eq. 9 of the paper.
    """

    _C_PREFIX = "n4m_transform_airpls"

    def __init__(
        self,
        lam: float = 1e6,
        max_iter: int = 50,
        tol: float = 1e-3,
        edge_fraction: float = 0.1,
        edge_weight: float = 0.05,
    ):
        super().__init__()
        self.lam = float(lam)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.edge_fraction = float(edge_fraction)
        self.edge_weight = float(edge_weight)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_airpls_create_v2(
                ctypes.byref(h),
                ctypes.c_double(self.lam),
                ctypes.c_int32(self.max_iter),
                ctypes.c_double(self.tol),
                ctypes.c_double(self.edge_fraction),
                ctypes.c_double(self.edge_weight),
            ),
            "n4m_transform_airpls_create_v2",
        )
        return h


class ArPLS(StatelessOperator):
    """Asymmetrically reweighted penalized least squares."""

    _C_PREFIX = "n4m_transform_arpls"

    def __init__(self, lam: float = 1e5, max_iter: int = 50, tol: float = 1e-3):
        super().__init__()
        self.lam = float(lam)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_arpls_create(
                ctypes.byref(h),
                ctypes.c_double(self.lam),
                ctypes.c_int32(self.max_iter),
                ctypes.c_double(self.tol),
            ),
            "n4m_transform_arpls_create",
        )
        return h


class ModPoly(StatelessOperator):
    """Modified polynomial baseline correction.

    ``reference_spectrum="original"`` clips every iteration against the original spectrum (Lieber and
    Mahadevan-Jansen 2003); ``"previous"`` clips against the previous working spectrum (Gan, Ruan and Mo 2006).
    ``stop_rule="paper"`` applies the stop rule of that paper; ``"spectrum_change"`` and ``"baseline_change"``
    reproduce R ``baseline::modpolyfit`` and pybaselines ``modpoly``.
    """

    _C_PREFIX = "n4m_transform_modpoly"
    _REFERENCE_SPECTRA = ("original", "previous")
    _STOP_RULES = ("paper", "spectrum_change", "baseline_change")

    def __init__(
        self,
        polyorder: int = 2,
        max_iter: int = 250,
        tol: float = 1e-3,
        reference_spectrum: str = "original",
        stop_rule: str = "paper",
    ):
        super().__init__()
        if reference_spectrum not in self._REFERENCE_SPECTRA:
            raise ValueError("reference_spectrum must be 'original' or 'previous'")
        if stop_rule not in self._STOP_RULES:
            raise ValueError("stop_rule must be 'paper', 'spectrum_change' or 'baseline_change'")
        self.polyorder = int(polyorder)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.reference_spectrum = reference_spectrum
        self.stop_rule = stop_rule

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_modpoly_create_v2(
                ctypes.byref(h),
                ctypes.c_int32(self.polyorder),
                ctypes.c_int32(self.max_iter),
                ctypes.c_double(self.tol),
                ctypes.c_int32(self._REFERENCE_SPECTRA.index(self.reference_spectrum)),
                ctypes.c_int32(self._STOP_RULES.index(self.stop_rule)),
            ),
            "n4m_transform_modpoly_create_v2",
        )
        return h


class IModPoly(StatelessOperator):
    """Improved modified polynomial baseline correction (Zhao, Lui, McLean and Zeng 2007).

    The defaults are the paper's: peak removal after the first fit, the residual standard deviation over the retained
    points and a stop at a 5 % relative change of that deviation. ``deviation_points="all"`` with ``tol=1e-3``
    reproduces pybaselines ``imodpoly``.
    """

    _C_PREFIX = "n4m_transform_imodpoly"
    _DEVIATION_POINTS = ("retained", "all")

    def __init__(
        self,
        polyorder: int = 2,
        max_iter: int = 250,
        tol: float = 0.05,
        mask_initial_peaks: bool = True,
        deviation_points: str = "retained",
    ):
        super().__init__()
        if deviation_points not in self._DEVIATION_POINTS:
            raise ValueError("deviation_points must be 'retained' or 'all'")
        self.polyorder = int(polyorder)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.mask_initial_peaks = bool(mask_initial_peaks)
        self.deviation_points = deviation_points

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_imodpoly_create_v2(
                ctypes.byref(h),
                ctypes.c_int32(self.polyorder),
                ctypes.c_int32(self.max_iter),
                ctypes.c_double(self.tol),
                ctypes.c_int32(int(self.mask_initial_peaks)),
                ctypes.c_int32(self._DEVIATION_POINTS.index(self.deviation_points)),
            ),
            "n4m_transform_imodpoly_create_v2",
        )
        return h


class SNIP(StatelessOperator):
    """Statistics-sensitive nonlinear iterative peak-clipping baseline."""

    _C_PREFIX = "n4m_transform_snip"

    def __init__(self, max_half_window: int = 20):
        super().__init__()
        self.max_half_window = int(max_half_window)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_snip_create(
                ctypes.byref(h), ctypes.c_int32(self.max_half_window)
            ),
            "n4m_transform_snip_create",
        )
        return h


class RollingBall(StatelessOperator):
    """Rolling-ball morphological baseline correction."""

    _C_PREFIX = "n4m_transform_rolling_ball"

    def __init__(self, half_window: int = 20, smooth_half_window: int = 0):
        super().__init__()
        self.half_window = int(half_window)
        self.smooth_half_window = int(smooth_half_window)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_rolling_ball_create(
                ctypes.byref(h),
                ctypes.c_int32(self.half_window),
                ctypes.c_int32(self.smooth_half_window),
            ),
            "n4m_transform_rolling_ball_create",
        )
        return h


class IAsLS(StatelessOperator):
    """Improved asymmetric least-squares baseline correction."""

    _C_PREFIX = "n4m_transform_iasls"

    def __init__(
        self,
        lam: float = 1e6,
        p: float = 1e-2,
        lam_1: float = 1e-4,
        polyorder: int = 2,
        diff_order: int = 2,
        max_iter: int = 50,
        tol: float = 1e-3,
    ):
        super().__init__()
        self.lam = float(lam)
        self.p = float(p)
        self.lam_1 = float(lam_1)
        self.polyorder = int(polyorder)
        self.diff_order = int(diff_order)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_iasls_create_ex(
                ctypes.byref(h),
                ctypes.c_double(self.lam),
                ctypes.c_double(self.p),
                ctypes.c_double(self.lam_1),
                ctypes.c_int32(self.polyorder),
                ctypes.c_int32(self.diff_order),
                ctypes.c_int32(self.max_iter),
                ctypes.c_double(self.tol),
            ),
            "n4m_transform_iasls_create_ex",
        )
        return h


class BEADS(StatelessOperator):
    """Baseline estimation and denoising with sparsity."""

    _C_PREFIX = "n4m_transform_beads"

    def __init__(
        self,
        lam_0: float = 100.0,
        lam_1: float = 0.5,
        lam_2: float = 0.5,
        max_iter: int = 50,
        tol: float = 1e-3,
    ):
        super().__init__()
        self.lam_0 = float(lam_0)
        self.lam_1 = float(lam_1)
        self.lam_2 = float(lam_2)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_beads_create(
                ctypes.byref(h),
                ctypes.c_double(self.lam_0),
                ctypes.c_double(self.lam_1),
                ctypes.c_double(self.lam_2),
                ctypes.c_int32(self.max_iter),
                ctypes.c_double(self.tol),
            ),
            "n4m_transform_beads_create",
        )
        return h


__all__ = [
    "AirPLS",
    "ArPLS",
    "AsLS",
    "BEADS",
    "Detrend",
    "IAsLS",
    "IModPoly",
    "ModPoly",
    "RollingBall",
    "SNIP",
]
