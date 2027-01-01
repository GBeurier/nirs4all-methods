# How we validate scientifically

The campaign checks methods against independent implementations where
available. A separate check compares language bindings with native C++.

## Paper defaults

Read the method page for the equations, defaults and choices left open by
the publication. Record the version and the parameter values when you fit
a model. Defaults can change across releases.

## References

A **primary reference** supplies the independent comparison for a specified
operation. It can be a package function, the authors' code or a documented
combination of published operations. Some methods have several primary
profiles. **Secondary references** provide additional comparisons and receive
separate flags. **Original** means the complete profile lacks a qualified
primary reference, even if a paper exists or one stage can be checked.

## What "agreement" means

The same inputs are given to n4m and to the reference, and their outputs are
compared number by number.

- For ordinary binary64 arrays the initial check allows `1e-12` plus
  `1e-10` times the absolute reference value. Direct agreement for the
  published status uses `1e-12` for both terms.
- Discrete outputs are checked under their specified equivalence rule.
  For example, a partition can be identical after renumbering clusters.

Where possible, each comparison is made twice: once directly, and once with
n4m running inside the reference's own language (for example R, Python or Octave), so that
the reference and n4m read exactly the same data in the same environment. The
column **Where it ran** of the run details tells whether each function was
called directly, as in your own script, or as a step of a nirs4all pipeline.

## Package presets

A named `preset` selects the conventions of a particular package version.
Check the method page for the available settings and the
<a href="../divergence-register.html">Reference problems</a> page for
differences in defaults, equations or numerical behaviour.

## Reading the status

After coverage checks, the least favourable primary result determines the
status. The [protocol](../benchmarks/protocol.md) explains the exceptions.

- **Pass** means agreement or independently verified rounding.
- **Pass · reference variant** means n4m reproduces a documented convention
  with the corresponding settings.
- **Pass · faulty reference** means an independent high-precision calculation
  or a verified optimum supports n4m on the recorded difference.
  The matrix calls this a numerical control. Read the explanation for the cause.
- **Original** means there is no qualified independent implementation of the complete
  profile. Tests check the equations or a known solution. A comparison of
  one stage alone cannot establish equivalence of the full method.

The engine has two further statuses, for a difference that the evidence does not
explain and for a failed comparison. No method has either in the current
campaign: {{ campaign_pass }} methods pass, {{ campaign_deviates }} pass with a reference variant,
{{ campaign_faulty }} pass with a faulty reference, and {{ campaign_original }} are original.

## Comparing languages and builds

The matrix summarizes the measured checks against the standard C++ build.
A pass applies to the tested inputs, fields and tolerances. Coverage varies
by binding and build.

## Where the results appear

- The <a href="../index.html">catalogue</a> shows each method's status and its
  largest difference with the references that agree with it; a flagged
  reference's own deviation is shown separately, and the **?** button explains
  the difference.
- The <a href="../validation.html">matrix</a> shows, for every method, one
  column per reference, then one column per language and per build.
- The <a href="../divergence-register.html">Reference problems</a> page lists
  documented conventions, numerical differences and faults.
- The [protocol](../benchmarks/protocol.md) describes how the campaign is run.
