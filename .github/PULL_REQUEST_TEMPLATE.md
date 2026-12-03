<!--
  Generic fallback PR template. For change-specific templates (new method,
  binding, subset, etc.), append ?template=<name>.md to the PR URL or pick
  the matching template from .github/PULL_REQUEST_TEMPLATE/. Available:
    - method-add.md       (new method)
    - method-update.md    (existing method behavioural change)
    - external-reference.md  (alternate / pinned version of an external ref)
    - binding-add.md      (new language binding)
    - binding-update.md   (new profile / wrapper update on existing binding)
    - subset.md           (new packaging subset)
    - parity-fix.md       (numerical parity discrepancy fix)
-->

## Summary

<!-- What changed and why, in 1–3 bullet points. -->

## How to verify

<!--
  Concrete commands to run / files to look at. e.g.
    cmake --preset dev-release
    cmake --build --preset dev-release
    ctest --preset dev-release --output-on-failure
-->

## Linked issues

Closes #

## Reviewer checklist

- [ ] The affected public entry points were exercised and commands and results are recorded.
- [ ] Catalog declarations and generated code match the changed behavior.
- [ ] Any scientific change includes the method profile, measured outcome and justified tolerance.
- [ ] Any public ABI change includes regenerated ABI snapshots and a compatibility note.
