#!/usr/bin/env python3
"""Allow the first R tarball's packaging repair without changing a release tag.

The numerical core and R transport must match the immutable stable release.
The SNV test locator and its canonical fixture mirror may be repaired for the
self-contained R package. Held-out input literals may be encoded exactly,
with no edits to the data or expected results. No artifact is replaced.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

ROLE_FIXTURE = "bindings/r/n4m/tests/testthat/fixture-estimator-roles.R"
ALLOWED = frozenset({
    "bindings/r/n4m/DESCRIPTION",
    "bindings/r/n4m/tests/testthat/test-snv-parameter-contract.R",
    "bindings/r/n4m/tests/testthat/fixtures/snv_parameter_contract_v1.json",
    ".github/workflows/release-r.yml",
    "scripts/validate_r_release_source.py",
    "scripts/tests/test_validate_r_release_source.py",
})


def validate(repo: Path, tag: str, expected: str) -> dict[str, str]:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    if re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag) is None:
        raise ValueError("An existing stable release tag is required")
    if re.fullmatch(r"[0-9a-f]{40}", expected) is None or git("rev-parse", "HEAD") != expected:
        raise ValueError("Exact reviewed source SHA is required")
    base = git("rev-parse", f"refs/tags/{tag}^{{commit}}")
    subprocess.run(["git", "merge-base", "--is-ancestor", base, expected], cwd=repo, check=True)
    changed = set(git("diff", "--name-only", base, expected).splitlines())
    if ROLE_FIXTURE in changed:
        def fixture(revision: str) -> str:
            return subprocess.check_output(
                ["git", "show", f"{revision}:{ROLE_FIXTURE}"], cwd=repo
            ).decode("utf-8")

        original = fixture(base)
        # Require the exact tagged file with only the x_test literal encoding changed.
        pattern = r"(?m)^(  x_test = matrix\(c\()([^)]*)(\), nrow = [0-9]+, byrow = TRUE\),)$"
        encoded = re.sub(pattern, lambda m: m[1] + ", ".join(
            float(x).hex() for x in m[2].split(", ")
        ) + m[3], original)
        if encoded == original or fixture(expected) != encoded:
            raise ValueError("Only lossless x_test encoding may change in the R role fixture")
        changed.remove(ROLE_FIXTURE)
        # Its renderer is a development script, never shipped or run by the R package.
        changed.discard("scripts/generate_estimator_fixtures.py")
    if changed - ALLOWED:
        raise ValueError(f"Recovery changes files outside R packaging: {sorted(changed - ALLOWED)}")
    desc = (repo / "bindings/r/n4m/DESCRIPTION").read_text()
    if re.search(rf"(?m)^Version: {re.escape(tag[1:])}$", desc) is None:
        raise ValueError("R package version differs from the immutable release tag")
    return {"tag": tag, "native_source": base, "packaging_source": expected}


if __name__ == "__main__":
    print(validate(Path(__file__).resolve().parents[1], os.environ.get("RELEASE_TAG", ""), os.environ.get("EXPECTED_SOURCE_SHA", "")))
