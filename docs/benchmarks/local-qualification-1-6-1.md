# Methods 1.6.1 reference campaign

This historical study used the 10 December 2026 revision `7f492895` of
Methods 1.6.1 (ABI 2.28.0) on Linux under WSL2. Its measurements apply to
that build and the recorded scenarios. See the [validation protocol](protocol.md)
for the revisions used by the current catalogue.

The study paired direct calls and SDK recipes on the same recorded inputs.
It checked bindings and builds against portable C++ in the corresponding
mode. The [replay of failed comparisons](../parity/campaign_divergences.md)
documents subsequent tests of the discrepancies.

## Interpreting the archived timings

The December 2026 augmentation study timed the native operation and the
reference calculation on prepared inputs. It alternated which ran first
and used the median time per call. A ratio above one means the reference
took longer. The study summarized matched fixture ratios by their geometric
mean. A mean above one can therefore hide a slower result on a particular
fixture. Separate pipeline measurements include work outside the operation.
A build name alone cannot establish that an accelerator ran.
