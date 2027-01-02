"""Check register links and classes without building the documentation."""

import gzip
import json
import re
from pathlib import Path

import pytest
from jinja2 import ChoiceLoader, DictLoader, Environment, FileSystemLoader
from reference_problems import SECTIONS, entry_risk, problem_page, with_summaries

DOCS = Path(__file__).resolve().parents[1]
PARITY = DOCS.parent / "parity"


def _entries() -> list[dict]:
    records = json.loads((PARITY / "discrepancy_register.json").read_bytes())
    notes = json.loads((PARITY / "discrepancy_summaries.json").read_bytes())
    return with_summaries(records["entries"], notes["entries"])


def _template(name: str, **context) -> str:
    env = Environment(
        loader=ChoiceLoader(
            [
                DictLoader({"layout.html": "{% block main %}{% endblock %}"}),
                FileSystemLoader(DOCS / "_templates"),
            ]
        )
    )
    return env.get_template(name).render(
        pathto=lambda path, *_: path, sdk_campaign=True, **context
    )


def test_every_public_entry_has_one_anchor_and_one_class() -> None:
    entries = _entries()
    methods = json.loads((PARITY / "reference_model.json").read_bytes())["methods"]
    # Test the display of raw historical flags independently of the import hash gate.
    with gzip.open(DOCS / "benchmarks/mf1/reference-problems.json.gz") as stream:
        engine = json.load(stream)
    page = problem_page(entries, {}, methods, engine, None)
    html = _template("divergence_register.html", problems=page)
    anchors = re.findall(r'\bid="([^"]+)"', html)
    assert len(anchors) == len(set(anchors))
    public = {
        e["id"] for e in entries if e["nature"] not in {"agreement", "measurement-gap"}
    }
    displayed = {}
    for kind, section in SECTIONS.items():
        refs = [ref for card in page[section] for ref in card["references"]]
        assert len(refs) == page["kinds"][kind]
        for ref in refs:
            assert ref["kind"] == kind
            for entry in ref["entries"]:
                assert entry["id"] not in displayed
                displayed[entry["id"]] = kind
    assert displayed.keys() == public
    assert public.issubset(anchors)
    assert page["total"] == sum(family["count"] for family in page["families"])
    assert "Differences between Methods and reference packages" in html
    assert page["labels"]["faulty"] == "Fault"
    assert "Different choice" in html
    assert "Rounding or solver tolerance" in html
    assert "no practical effect" not in html.casefold()
    assert "What Methods does" in html
    assert "What the paper says" not in html
    assert "deliberately" not in html.lower()
    assert "Faulty reference" not in html
    assert "wavelet-wden-matlab-runtime-gap" in page["internal_anchors"]
    assert "matlab-wden" not in html
    assert "mixed-asreml-manual-components" in anchors
    assert "ASReml-R 4.2 · models.mixed.mixed_model · software not run" in html
    assert "oats and Slate Hall" in html
    assert displayed["rosa-multiblock-response-mean-recycling"] == "faulty"
    assert displayed["r-multiblock-rosa-precision"] == "rounding"
    assert displayed["cppls-pls-uncentred-canonical-responses"] == "faulty"
    assert displayed["swpa-plsvarsel-permutation-loss"] == "faulty"
    assert displayed["robust-pls-prm-recycled-score-medians"] == "faulty"
    assert displayed["airpls-octave-late-residual-cancellation"] == "faulty"
    assert displayed["mixed-effects-lme4-direct-vcov"] == "rounding"
    assert displayed["mixed-effects-statsmodels-optimizer"] == "faulty"
    assert displayed["pds-specproc-rank-and-window"] == "choice"
    assert displayed["pds-specproc-simpls-orthogonality"] == "faulty"
    assert displayed["vsn-matlab-polynomial-correction"] == "choice"
    assert displayed["vsn-matlab-polynomial-precision"] == "faulty"
    assert "vsn-matlab-cubic-conditioning" not in displayed
    assert displayed["mcd-robustbase-inithsets-layout"] == "faulty"
    assert displayed["permdisp-vegan-bias-adjustment"] == "choice"
    assert displayed["airpls-pybaselines-endpoint-profile"] == "choice"
    assert displayed["r-plsrcox-coxplsdr-precision"] == "choice"
    nirapi = [
        ref
        for card in page["problems"]
        for ref in card["references"]
        if ref["package"] == "nirapi"
    ]
    assert len(nirapi) == 1
    assert {e["id"] for e in nirapi[0]["entries"]} == {
        "vsn-nirapi-candidate-direction",
        "vsn-nirapi-singular-resampling",
        "vsn-nirapi-integer-output-storage",
    }
    assert sum(k.startswith("vsn-matlab-") for k in displayed) == 4
    assert all(
        e["reference_id"] == "r-bigplsr-rkhs"
        for e in entries
        if e["implementation"]["package"] == "bigPLSR"
    )


@pytest.mark.parametrize("profile", ["mixomics", {"preset": "mixomics"}])
def test_preset_measurement_stays_with_its_entry(profile: str | dict) -> None:
    entries = [e for e in _entries() if e["method_id"].endswith("missing_aware_nipals")]
    loading = next(e for e in entries if e["nature"] == "defect")
    method = loading["method_id"]
    key = {"method": method, "reference_id": loading["reference_id"]}
    engine = {
        "references": [
            dict(**key, role="primary", state="pass", explained=[loading["id"]])
        ],
        "preset_proofs": [dict(**key, profile=profile, delta=1e-14)],
    }
    page = problem_page(entries, {}, {method: {}}, engine, None)
    ref = page["problems"][0]["references"][0]
    assert ref["entries"][0]["preset_gap"] == "1e-14"
    assert all(
        e["preset_gap"] is None for e in page["choices"][0]["references"][0]["entries"]
    )
    assert entry_risk(loading) == "high"
    assert entry_risk({"nature": "algorithmic-choice", "effect": "discrete"}) == "low"


def test_matrix_keeps_campaign_keys_without_attributing_faults() -> None:
    check = {
        "id": "reference",
        "state": "faulty",
        "full": "Package",
        "comparisons": 1,
        "display": "1e-11",
        "metric": "score",
        "explained": ["rounding-example"],
        "text": "Faulty reference",
    }
    row = {
        "id": "example",
        "name": "Example",
        "status": "faulty",
        "status_label": "Faulty reference",
        "status_note": "Faulty reference",
        "identity": {"fq_name": "example"},
        "original": False,
        "reference_checks": [check],
        "sdk_checks": [],
        "build_checks": [],
        "family": "models",
    }
    html = _template(
        "method_matrix.html",
        anchored_catalog=[row],
        anchored_families=[{"key": "models", "methods": [row]}],
    )
    assert 'data-verdict="faulty"' in html
    assert "faulty reference" not in html.lower()
    assert "divergence-register#rounding-example" in html
    assert "1e-11" in html
