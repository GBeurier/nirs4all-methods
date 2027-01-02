# Cross-binding checks

[Scientific qualification](../../parity/SCIENTIFIC_QUALIFICATION.md) describes
the measurements. The [campaign](../campaign/README.md) schedules them.
Use the [testing guide](../../docs/dev/testing.md) to prepare the interpreters
and the native library. Run these commands from the repository root.

```bash
export N4M_REQUIRE_REFERENCES=1
python -m benchmarks.cross_binding.run_tests
"$CAMPAIGN_PYTHON" -m pytest -q -rfE benchmarks/campaign
python -m pytest -q -rfE benchmarks/cross_binding/browser
```

The first command collects every test in [tests](tests) and uses
[the profile runtimes](family_evidence.py) to group cases by Python interpreter
and R library. A new case uses the current Python unless its reference
requires a different environment. The browser checks use the built
Sphinx site and Chromium. Set `N4M_COMPARISON_SITE` for a different HTML directory.

## Drivers

- [Model references](model_references) compare fitted models and held-out predictions.
- [Published references](published_references) run independent Python, R and Octave
  implementations. [The source list](published_references/sources.py) pins author files.
- [Selector references](selector_references) cover masks, scores and fold policies.
  [The draw runner](qualify_selector_published.py) replays the reference draws.
- [Host drivers](qualification_drivers) pass typed inputs and return the measured fields.
- [Reference identities](reference_model.py) and [verdicts](method_verdict.py)
  keep the comparison and its declared scope together.
- [Browser checks](browser) exercise navigation, results, charts and fixture details.

For a small independent comparison, use an empty output directory and the
library built for the profile.

```bash
python -m benchmarks.cross_binding.qualify_selector_published \
  --library "$N4M_LIB_PATH" --out "$out" --only selection.ipw --jobs 1 --time-repeats 0
```

Use [the CLI and SDK runbook](../campaign/README.md) for the full release
and [the reference inventory](../../parity/REFERENCES.md) for package versions.
