"""The catalogue and validation matrix must show every sealed verdict once."""

import pytest

from scripts.check_reference_campaign_site import _check_verdicts


@pytest.mark.parametrize("bad_page", ["index.html", "matrix.html", "validation.html"])
def test_verdicts_reject_changed_missing_and_duplicate_rows(tmp_path, bad_page):
    expected = {"a": "original", "b": "faulty"}
    for page in ("index.html", "matrix.html", "validation.html"):
        tag, key = ("tr", "method") if page == "validation.html" else ("article", "algo")
        (tmp_path / page).write_text("".join(
            f'<{tag} data-{key}="{name}" data-verdict="{state}"></{tag}>'
            for name, state in expected.items()
        ))
    _check_verdicts(tmp_path, expected)
    path = tmp_path / bad_page
    good = path.read_text()
    for bad in (good.replace("faulty", "pass"), "", good + good):
        path.write_text(bad)
        with pytest.raises(ValueError, match=bad_page):
            _check_verdicts(tmp_path, expected)
