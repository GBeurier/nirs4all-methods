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
  They count just as much in the result: a method shows a plain Pass only if it
  agrees with all of them, as the four statuses below explain.

The exact package, version and function of every reference appear on the
method page. A method with no published implementation is called
**original**: it is checked with mathematical controls and known solutions
instead of another package.

## What "agreement" means

The same inputs are given to n4m and to the reference, and their outputs are
compared number by number.

- For continuous outputs, such as corrected spectra, predictions or scores,
  n4m and the reference **agree** when the largest difference is at most
  1e-12, in absolute or relative terms. That is about twelve significant
  digits, close to the limit of double-precision arithmetic.
- For discrete outputs, such as selected wavelengths, classes, clusters or the
  samples in a calibration split, they must be **identical**.

Where possible, each comparison is made twice: once directly, and once with
n4m running inside the reference's own language (R, Python or Octave), so that
the reference and n4m read exactly the same data in the same environment.

## Package presets

Packages sometimes depart from the paper: a different default, an extra
normalisation step, or a known defect. When you need to match results obtained
earlier with such a package, a **preset** makes n4m behave like that package,
defects included. For example, `preset="multiblock_0_8_10"` reproduces the R
package multiblock, version 0.8.10. The method page lists the presets
available for each method, and the
<a href="../divergence-register.html">Reference problems</a> page describes
what each package does differently.

## The four statuses

Each method receives one status, from one written rule that is the same on
every page of this site.

- **Pass.** n4m, with its paper defaults, agrees with every published
  reference within 1e-12, or exactly for discrete outputs.
- **Pass, reference deviates.** n4m follows the paper. At least one package
  departs from the paper for a documented reason, and a preset reproduces that
  package exactly. A note names the difference and the preset.
- **Warning.** A difference larger than 1e-12 remains that n4m does not
  reproduce exactly. Typical causes are a package that loses precision, which
  a high-precision calculation confirms, an optimiser that stops before the
  optimum, or rounding that grows over many iterations. A note gives the size
  of the difference, its cause and which side is right.
- **Fail.** A difference that nothing explains.

A method whose largest difference exceeds 1e-12 can never show a plain Pass.

## The same result in every language

The numerical work is written once, in C++. Every language calls that same
code, and the campaign checks that each language, and each optional faster
build, gives the same result as the standard C++ build on every test dataset.
A method validated once is therefore validated in every language.

## Where the results appear

- The <a href="../index.html">catalogue</a> shows each method's status and its
  largest difference with the references; the **?** button explains any
  status other than a plain Pass.
- The <a href="../validation.html">matrix</a> shows, for every method, one
  column per reference, then one column per language and per build.
- The <a href="../divergence-register.html">Reference problems</a> page lists
  the differences that packages do not disclose, and separately the choices
  they document.
- The [protocol](../benchmarks/protocol.md) describes how the campaign is run.
