"""The CLI mode of the Kubelka-Munk cases runs the stock callable and the adapter the R SDK mode runs."""

import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import r_external_transform_evidence as ev
from benchmarks.cross_binding import spectral_live_evidence as live

DRIVER = Path(live.__file__).with_name("qualification_drivers") / "r_external_transform.R"
PREFIX = "preprocessing.signal_conversion."


def _stock_r_ready() -> bool:
    rscript = shutil.which("Rscript")
    if not rscript:
        return False
    probe = subprocess.run([rscript, "--vanilla", "-e", "library(mdatools); library(digest); library(jsonlite)"],
                           capture_output=True, timeout=60, check=False)
    return probe.returncode == 0


needs_stock_r = pytest.mark.skipif(not _stock_r_ready(), reason="stock R with mdatools, digest and jsonlite is not available")


def test_both_modes_source_the_one_adapter_file():
    adapter = live.KM_ADAPTER_FILE
    assert adapter == DRIVER.with_name("km_epsilon_clip.R") and adapter.is_file()
    assert "km_epsilon_clip.R" in DRIVER.read_text(encoding="utf-8")
    assert "source(adapter_file)" in live._R_KM_STOCK and "epsilon_clip(x, scale, epsilon)" in live._R_KM_STOCK
    # The adapter is the clamp of the n4m role and nothing else: no other callable, no rounding, no rescaling.
    text = adapter.read_text(encoding="utf-8")
    assert text.count("<- function") == 1 and "reflectance[below] <- epsilon" in text and "round" not in text


def test_the_unchanged_identity_proof_script_is_not_the_protocol_script():
    """The identity proof keeps its own per-value script; the CLI mode's protocol script is separate."""
    assert live._R_KM != live._R_KM_STOCK and "mdatools::prep.ref2km(matrix(x, 1, 1))" in live._R_KM


@needs_stock_r
class TestStockCalls:
    X = np.array([[0.02, 0.3, 0.5], [0.7, 0.97, 0.4]])

    def test_the_forward_runs_the_adapter_then_the_documented_call_and_records_both(self):
        evidence: dict = {}
        rows, versions = live.r_km_stock(self.X * 100, "forward", scale=100.0, epsilon=0.15, evidence=evidence)
        data = {"fit": {"x": (self.X * 100).tolist()}, "evaluate": {"x": (self.X * 100).tolist()}}
        options = {"is_percent": True, "epsilon": 0.15}
        adapter = evidence["adapter"]
        expected = ev.adapter_record(options, data, function_sha256=adapter["function_sha256"],
                                     file_sha256=adapter["file_sha256"])
        assert adapter["file_sha256"] == hashlib.sha256(live.KM_ADAPTER_FILE.read_bytes()).hexdigest()
        assert {key: adapter[key] for key in ("scale", "epsilon", "lower", "upper")} == {
            key: expected[key] for key in ("scale", "epsilon", "lower", "upper")}
        assert {key: adapter[key] for key in expected["heldout"]} == expected["heldout"]
        assert (adapter["below"], adapter["above"]) == (1, 1)
        clipped = ev.km_adapt(options, self.X * 100)[0]
        np.testing.assert_allclose(rows, (1 - clipped) ** 2 / (2 * clipped), rtol=1e-14, atol=0)
        assert versions == {"R": evidence["R"], "mdatools": evidence["mdatools"]} and evidence["stats"] == evidence["R"]
        assert evidence["callable_sha256"].keys() == {"prep.ref2km", "uniroot"}

    def test_the_raw_default_differs_from_the_adapted_rows_at_exactly_the_clipped_elements(self):
        adapted, _ = live.r_km_stock(self.X * 100, "forward", scale=100.0, epsilon=0.15)
        raw_evidence: dict = {}
        raw, _ = live.r_km_stock(self.X * 100, "forward-raw", scale=100.0, evidence=raw_evidence)
        mask = ev.km_clamp_mask({"is_percent": True, "epsilon": 0.15}, self.X * 100)
        assert mask.sum() == 2 and np.array_equal(adapted != raw, mask) and raw_evidence["adapter"] is None

    def test_the_inverse_is_the_per_value_solver_with_no_adapter(self):
        evidence: dict = {}
        rows, _ = live.r_km_stock(np.array([[0.5, 2.0]]), "inverse", evidence=evidence)
        assert evidence["adapter"] is None and evidence["protocol"] == "inverse"
        np.testing.assert_allclose(rows, 1 / (1 + np.array([[0.5, 2.0]]) + np.sqrt(np.array([[0.5, 2.0]]) * (np.array([[0.5, 2.0]]) + 2))),
                                   rtol=0, atol=1e-12)


@pytest.fixture(scope="module")
def cases():
    pytest.importorskip("astropy")
    pytest.importorskip("specdal")
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    _, x, rng = next(live.spectra())
    return [case for case in live.conversion_cases(x, rng) if case.method.startswith(PREFIX) and "kubelka_munk" in case.method]


class TestCases:
    def test_every_forward_variant_has_the_adapter_and_only_the_clip_active_ones_carry_the_raw_default(self, cases):
        forward = {case.variant: case for case in cases if case.method == PREFIX + "kubelka_munk"}
        assert set(forward) == {"fraction", "percent", "fraction-epsilon-clip", "percent-epsilon-clip"}
        for variant, case in forward.items():
            clip = variant.endswith("epsilon-clip")
            assert case.language == "R" and case.symbol == "mdatools::prep.ref2km" and case.evidence == {}
            assert ("epsilon" in case.params) == clip and (case.third_party is not None) == clip
            assert case.params["is_percent"] == variant.startswith("percent")
            if clip:
                assert case.params["epsilon"] == 0.15
                assert case.third_party.key == "mdatools_raw_default" and "raw default" in case.third_party.symbol

    def test_the_inverse_variants_are_unchanged_and_carry_their_own_evidence_holder(self, cases):
        inverse = [case for case in cases if case.method == PREFIX + "from_kubelka_munk"]
        assert {case.variant for case in inverse} == {"fraction", "percent"}
        assert all(case.third_party is None and case.evidence == {} and case.params in ({"is_percent": False},
                                                                                       {"is_percent": True})
                   for case in inverse)
