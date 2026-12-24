# How we validate scientifically

Every method in nirs4all Methods is checked against the software that
chemometricians already use. This page explains the ideas behind that check,
so that the results on the catalogue, the matrix and the method pages can be
read with confidence.

## Paper defaults

A method's defaults are the ones its original paper describes: the same
equations, the same order of operations and the same default parameters, such
as the window of a smoothing filter or the stopping rule of an iterative
algorithm. When a paper leaves a choice open, the method page says which choice
n4m makes and why. You can always change a parameter; the defaults are simply
the published method.

## References

A **reference** is a published implementation of the same method, usually the
package that most users run: for example pls or prospectr in R, scikit-learn or
pybaselines in Python, or the authors' own MATLAB code.

- The **main reference** is the implementation closest to the paper, often the
  authors' own code or the most widely cited package.
- **Secondary references** are other widely used packages for the same method.
  Each has a separate flag and explanation. The main reference determines
  the method verdict.

The exact package, version and function of every reference appear on the
method page. A method with no published implementation is called
**original**: it is checked with mathematical controls and known solutions
instead of another package.

## What "agreement" means

The same inputs are given to n4m and to the reference, and their outputs are
compared number by number.

- For continuous outputs, such as corrected spectra, predictions or scores,
  the tolerance is 1e-12 plus 1e-12 times the absolute reference value.
- For discrete outputs, such as selected wavelengths, classes, clusters or the
  samples in a calibration split, they must be **identical**.

Where possible, each comparison is made twice: once directly, and once with
n4m running inside the reference's own language (R, Python or Octave), so that
the reference and n4m read exactly the same data in the same environment. The
column **Where it ran** of the run details tells whether each function was
called directly, as in your own script, or as a step of a nirs4all pipeline.

## Package presets

Packages sometimes depart from the paper: a different default, an extra
normalisation step, or a known defect. When you need to match results obtained
earlier with such a package, a **preset** makes n4m behave like that package,
defects included. For example, `preset="multiblock_0_8_10"` reproduces the R
package multiblock, version 0.8.10. The method page lists the presets
available for each method, and the
<a href="../divergence-register.html">Reference problems</a> page describes
what each package does differently.

## Reading the status

The primary reference determines the method's status. Each secondary reference
has its own flag, so you can see which package disagrees and why. A comparison
uses the same inputs and checks every output. For a reference value $b$, the
allowed absolute difference is $10^{-12} + 10^{-12}|b|$. Labels, variable
selections and sample partitions must match exactly.

- **Pass** means the primary comparison agrees.
- **Pass · reference variant** means a package differs from the paper and
  n4m reproduces the package rule with the corresponding settings.
- **Pass · faulty reference** means an independent high-precision calculation
  or a verified optimum supports n4m and shows where the reference is wrong.
- **Original** means there is no independent implementation of the complete
  profile. Tests check the equations or a known solution. A comparison of
  one stage alone cannot establish equivalence of the full method.

The engine has two further statuses, for a difference that the evidence does not
explain and for a failed comparison. No method has either in the current
campaign: {{ campaign_pass }} methods pass, {{ campaign_deviates }} pass with a reference variant,
{{ campaign_faulty }} pass with a faulty reference, and {{ campaign_original }} are original.

## The same result in every language

The numerical work is written once, in C++. Every language calls that same
code, and the campaign checks that each language, and each optional faster
build, gives the same result as the standard C++ build on every test dataset.
The matrix lists the hosts and builds actually checked for each method.

## Where the results appear

- The <a href="../index.html">catalogue</a> shows each method's status and its
  largest difference with the references that agree with it; a flagged
  reference's own deviation is shown separately, and the **?** button explains
  each flag in one sentence.
- The <a href="../validation.html">matrix</a> shows, for every method, one
  column per reference, then one column per language and per build.
- The <a href="../divergence-register.html">Reference problems</a> page lists
  the differences that packages do not disclose, and separately the choices
  they document.
- The [protocol](../benchmarks/protocol.md) describes how the campaign is run.
