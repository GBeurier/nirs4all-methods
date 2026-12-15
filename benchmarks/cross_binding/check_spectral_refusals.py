"""Verify the live family sweep's inadmissible inputs through both endpoints."""

import ctypes
import subprocess
import unittest
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import diagnostic_live_cases
from benchmarks.cross_binding import spectral_estimator_probe as probe
from benchmarks.cross_binding import spectral_live_evidence as live


class SpectralRefusals(unittest.TestCase):
    def assert_refused(self, case, parameters, target, reason):
        from n4m import roles, version
        from n4m._errors import N4MError
        from n4m._ffi import lib, library_path

        with self.assertRaises(N4MError) as raised:
            roles.method_class(case.method)(**parameters).fit(case.x, target)
        self.assertEqual(raised.exception.status_name, "INVALID_ARGUMENT")
        library = Path(library_path()).resolve()
        revision = ctypes.string_at(lib.n4m_get_git_revision()).decode()
        with self.assertRaises(subprocess.CalledProcessError) as native:
            probe.probe_transform(
                probe.find_probe(library),
                library,
                revision,
                version(),
                case.method,
                parameters,
                case.x,
                case.evaluation,
                target,
                None,
                False,
            )
        self.assertIn(reason, str(native.exception.stderr))

    def test_absent_calibration_responses(self):
        case = next(
            c
            for c in diagnostic_live_cases.cases(live.Case)
            if c.method.endswith(".missing_aware_nipals") and c.seed == 749
        )
        self.assert_refused(
            case,
            case.params,
            np.full_like(case.target, np.nan),
            "status 1: missing-aware NIPALS needs at least two calibration rows",
        )

    def test_intervals_shorter_than_shift(self):
        cases = [
            c
            for _, x, _ in live.spectra()
            for c in live.alignment_cases(x)
            if c.method.endswith(".icoshift_align") and c.x.shape[1] % 7 == 1
        ]
        self.assertEqual([c.x.shape[1] for c in cases], [29, 36])
        for case in cases:
            with self.subTest(width=case.x.shape[1]):
                self.assert_refused(
                    case,
                    {**case.params, "interval_size": 7},
                    None,
                    "n4m_estimator_fit returned status 1:",
                )


if __name__ == "__main__":
    unittest.main()
