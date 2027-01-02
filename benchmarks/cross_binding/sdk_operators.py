# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Only SDK runs need the spectral and filter base classes."""

from pathlib import Path
from subprocess import CalledProcessError

import numpy as np
from n4m import roles
from n4m.roles import SpliceCorrection
from nirs4all.operators.base.spectra_mixin import SpectraTransformerMixin
from nirs4all.operators.filters.base import SampleFilter

from benchmarks.cross_binding import run_filter_qualification as filters
from benchmarks.cross_binding.run_augmentation_qualification import _calibration_digest
from benchmarks.cross_binding.run_transform_qualification import declared_unit
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.cross_binding.spectral_live_evidence import verify_declared_unit


class IndependentSampleFilter(filters.IndependentSampleFilter, SampleFilter):
    """Run the reference as an SDK filter."""

    fit = SampleFilter.fit


class CppSampleFilter(filters.CppSampleFilter, SampleFilter):
    """Run the C++ probe as an SDK filter."""


class CompositeSampleFilter(filters.CompositeSampleFilter, SampleFilter):
    """Run the composite filter through the SDK."""


class MethodsSdkSplice(SpectraTransformerMixin):
    """Lower the SDK's wavelength fit input to the Methods axis keyword.

    The recipe carries the complete native invocation; this operator forwards
    it unchanged and supplies no default for any option. The SDK supplies nm
    wavelengths; ``axis_unit`` forwards the unit the recipe declares for them
    (records archived before it existed leave it unspecified, never guessed).
    """

    _requires_wavelengths = True

    def __init__(
        self, splices, reference_segment, method, window, taper, axis_unit=None
    ):
        self.splices = splices
        self.reference_segment = reference_segment
        self.method = method
        self.window = window
        self.taper = taper
        self.axis_unit = axis_unit

    def fit(self, X, y=None, wavelengths=None):
        self.native_ = SpliceCorrection(
            splices=self.splices,
            reference_segment=self.reference_segment,
            method=self.method,
            window=self.window,
            taper=self.taper,
            **declared_unit(self.axis_unit, "nm"),
        ).fit(np.asarray(X, dtype=np.float64), axis=wavelengths)
        verify_declared_unit(self.native_, self.axis_unit)
        return self

    def _transform_impl(self, X, wavelengths):
        return self.native_.transform(np.asarray(X, dtype=np.float64))


class CppProbeSplice(SpectraTransformerMixin):
    """Pass the SDK's wavelength metadata to the native splice operator."""

    def __init__(self, transformer):
        self.transformer = transformer

    def fit(self, X, y=None, wavelengths=None):
        super().fit(X, y, wavelengths=wavelengths)
        self.transformer.fit(X, axis=wavelengths)
        return self

    def _transform_impl(self, X, wavelengths):
        if not np.array_equal(wavelengths, self.transformer.axis_):
            raise ValueError(
                "The splice transform received different wavelengths from the fitted axis"
            )
        return self.transformer.transform(X)


class CppAugmenter(SpectraTransformerMixin):
    """Run the native augmentation on the SDK's full calibration batch."""

    def __init__(self, method, params, probe, input_sha256):
        self.method = method
        self.params = params
        self.probe = probe
        self.input_sha256 = input_sha256

    @property
    def _requires_wavelengths(self):
        requirement = roles.method_class(self.method).input_requirements()["axis"]
        return {"none": False, "optional": "optional", "required": True}[requirement]

    def _transform_impl(self, X, wavelengths):
        if _calibration_digest(X) != self.input_sha256:
            raise ValueError(
                f"{self.method}: the SDK passed a different calibration batch"
            )
        probe = self.probe
        try:
            values, _ = probe_transform(
                Path(probe["probe"]),
                Path(probe["library"]),
                probe["revision"],
                probe["version"],
                self.method,
                self.params,
                X,
                X,
                None,
                wavelengths,
                False,
                threads=probe.get("threads", 1),
            )
        except CalledProcessError as error:
            raise RuntimeError(
                f"{self.method}: {error.stderr.strip() or error}"
            ) from error
        return values
