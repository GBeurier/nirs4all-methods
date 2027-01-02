# Write a mixed model

A trial network grows eight genotypes in three trials. Each genotype has
four plots in each trial. The trial shifts the expected yield of every
genotype. Some genotypes yield more across all trials. Others do especially
well in one trial. A mixed model estimates these sources of variation
separately, along with the variation between replicate plots.

## Fit a trial network

This example makes 96 observations. The trigonometric terms just give
reproducible differences among genotypes, trials and plots.

```r
library(n4m)
plots <- expand.grid(genotype = factor(LETTERS[1:8]), trial = factor(1:3), rep = 1:4)
g <- as.integer(plots$genotype)
t <- as.integer(plots$trial)
plots$yield <- 20 + t + 3*sin(g) + cos(t*g) + 0.5*sin(2*g + t + plots$rep*1.6)
fit <- n4m_mixed_model(
    fixed = yield ~ trial,
    random = ~ genotype + genotype:trial,
    residual = ~ units,
    data = plots)
n4m_fit_result(fit)$variance
means <- predict(fit, classify = "genotype", sed = TRUE, vcov = TRUE)
means$pvals
vpredict(fit, h2 ~ V1 / (V1 + V2 + V3))
```

With the same columns in a Python data frame or dictionary, use

```python
from n4m.roles import MixedModel

model = MixedModel(fixed="yield ~ trial", random="~ genotype + genotype:trial")
model.fit(data=plots)
means = model.query("predict", classify="genotype")
h2 = model.query("vpredict", formula="h2 ~ V1 / (V1 + V2 + V3)")
```

Each plot follows $y_{ijk}=\mu+T_j+G_i+U_{ij}+e_{ijk}$. The intercept
$\mu$ and trial differences $T_j$ are fixed. The genotype $G_i$, interaction
$U_{ij}$ and plot error $e_{ijk}$ are independent random effects. Their
estimated variances in squared yield units are 5.20337, 0.59069 and 0.16660.
These are V1, V2 and V3 in this model. Their names are `genotype`,
`genotype:trial` and `units!R`.

Genotype A has an adjusted mean of 24.22447 and a standard error of 0.11770.
The mean gives each trial equal weight. The ratio 0.87295 (delta standard
error 0.07184) describes the genotype share of the random variance **of one
plot**. For a genotype mean over three independent trials and four repeats,
use `V1 / (V1 + V2/3 + V3/12)` under these assumptions.

Use the method for continuous responses with independent errors and adequate
replication. One observation per genotype cannot separate independent genotype
variance from plot variance. A binary response or spatially dependent errors
need a different model. To test performance on new genotypes, withhold all
plots of each test genotype together.

## Read and change the formulas

- The left side of `~` names the response. Omit it if you pass y separately.
  The right side adds terms with `+`. The fixed intercept is present by
  default. Use `0` or `-1` to remove it. A leading tilde is optional in text.
- A factor or string gives groups. Declare numeric group codes as factors.
  An ordinary numeric column gives a slope. The first fixed factor level is
  the baseline with an intercept. Declared dictionaries keep their order.
  Plain strings use ascending UTF-8 byte order.
- `a:b` gives combinations, `a*b` expands to `a+b+a:b` and `a/b` to
  `a+a:b`. Use `b %in% a` for the nested term alone. Subtract a term with
  `-`. The expression `(a+b+c)^2` includes the three main effects and
  their pairwise interactions. Use `pow(x,2)` for a squared number.
- A bare random grouping term has one variance. Use `diag(trial):genotype`
  for a separate variance in each trial. `at(trial,"1"):genotype` selects
  one trial. Unquoted integers in `at` select positions starting at one.
  Two independent scale parameters in one product cannot be identified.
- Replace `genotype` by `vm(genotype,K)` to use a known relationship matrix.
  Give K matching row and column names in R. In Python pass
  `kernels={"K": (ids, K)}`, a labelled data frame or
  `inverse_kernels={"K": (ids, K_inverse)}`. R recognizes the logical
  `INVERSE` attribute. The short form `vm(genotype)` uses the factor name
  as the input key. A following `ide(genotype)` shares its levels.
- `units`, `id(units)` and `idv(units)` specify independent residuals.
  A positive weight $w$ changes the residual variance from $e$ to $e/w$.
  Missing responses are counted in `n_dropped`. Supply complete covariates.
  Use `init` for starting values, including `c(F=2)` to fix a value.
  Bounds and linear equations use component order with the residual last,
  leaving out any fixed display scale.
- For a fixed effect, `lin(f)` gives the level number, `con(f)` uses
  sum contrasts and `C(f,c(-1,0,1))` specifies a contrast on three levels.
  `and(z,2)` adds twice the design for z to the preceding fixed columns.
  Use `grp(x)` for a block of numeric columns passed together under x.
  `mbf(f)` looks up numeric columns by factor level in the table named f.
  As a random term it assigns independent coefficients to these columns.
- Use `pol(x,-2)` or `leg(x,-2)` for an orthogonal or Legendre quadratic
  without its own constant. A positive degree includes the constant.
  Both first map the training range to $[-1,1]$. `leg` gives the normalized
  Legendre polynomials $\sqrt{k+1/2}\,P_k$, usual in random regression: the constant is
  $1/\sqrt{2}$. The columns of `pol` have the same leading coefficients and are orthogonal
  over the training rows. This scale matters when columns share one variance.
  The ASReml-R manual does not state the scale of its `pol` columns, so compare such
  a shared variance with ASReml-R through `leg` or give each column its own variance.
  Prediction reuses that range and basis.

## Let genotypes respond differently to an environment

Suppose x measures water deficit. Include x in the fixed formula for the
average response. In the random formula, `genotype:x` and `x:genotype`
both give a slope for each genotype. Use `genotype + genotype:x` to allow
different starting yields as well. **The intercept and slope are independent,
so the fit depends on the origin of x.** Choose zero at a meaningful water
deficit. A general covariance between the coefficients (`us`) is unavailable.

| Random term | Coefficients and variances |
|---|---|
| `diag(trial):genotype:x` | One slope per genotype and trial, a different variance per trial |
| `vm(genotype,K):x` | Slopes related by K, with one variance multiplier |
| `genotype:pol(x,1)` | Independent constant and linear coefficients sharing one variance |
| `diag(pol(x,1)):genotype` | Independent coefficients with separate constant and linear variances |
| `genotype:leg(x,2)` | Three independent coefficients sharing one variance |
| `genotype:grp(weather)`, `genotype:mbf(site)` | One coefficient per numeric column and genotype, sharing one variance |

The default scaled identity and the diagonal structure follow the
[ASReml-R 4.2 reference manual](https://asreml.kb.vsni.co.uk/wp-content/uploads/sites/3/ASReml-R-Reference-Manual-4.2.pdf),
section 3.6.4 and appendix B.1. For a basis matrix $B$, two plots of
the same genotype have random covariance $a B_i B_j^T$ under the default.
With `diag`, this becomes $B_i D B_j^T$ for diagonal $D$. Dense tests
check both choices. The solver compresses repeated plots within each
combination of random levels and residual group. Distinct x values do
not create additional levels. Many distinct combinations can still be costly.

### Give each trial its own residual variance

Write `residual="~ dsum(~ units | trial)"` or `residual="~ at(trial):units"`.
Errors are independent. In trial $t$ a plot of weight $w$ has variance
$e_t/w$. Supply bounds in random component order followed by one value
per trial in factor order. The final `units!R` in the report is fixed at
one. Only this direct sum of independent units is supported. Nested
correlation models and the `levels` and `outer` options are unavailable.

The live comparisons in `parity/genomic/breeding.R` fit independent
intercepts and slopes for sleepstudy with lme4 using
`(1 | Subject) + (0 + Days | Subject)`. They also compare trial errors
with `nlme::varIdent(form = ~1 | trial)` and hybrid predictions with sommer.

## Predict a hybrid from two parent pools

Four mothers and four fathers give sixteen possible single crosses. Withhold
the last cross, D by z. In [Hybrid GBLUP](models_genomic_hybrid_gblup.md)
each row of X contains the two parents' markers, mother first. Use equal
panel widths, a common locus order and diploid inbred calls 0 or 2.
Missing calls use training frequencies within each pool. The mother and
father labels must be disjoint. The example fixes the two general combining
ability variances, the specific combining ability variance and the plot
variance. Omit `variance` to estimate them with sufficient replication.

```python
import numpy as np
from n4m.roles import HybridGBLUP

A = np.array([[0, 0], [0, 2], [2, 0], [2, 2]], float)
B = A[[1, 3, 0, 2]]
i, j = np.indices((4, 4)).reshape(2, -1)
X = np.c_[A[i], B[j]]
y = np.arange(16.) % 5
parents = dict(mother=np.array(list("ABCD"))[i[:-1]],
               father=np.array(list("wxyz"))[j[:-1]])
fit = HybridGBLUP(variance=[1., 2., .5, 1.]).fit(X[:-1], y[:-1], factors=parents)
cross = fit.query("predict", X[-1:])
print(fit.fit_result_["blue"], cross["effects"], cross["mean"], cross["pev"])
```

The intercept of 1.97381 and effects of 0.53894, −0.17201 and −0.75979
give 1.58095 for D by z, with prediction error variance 1.09899. The three contributions measure the mother, father and
pair effects. Their sum plus the intercept gives the predicted mean.
The prediction error variance excludes future plot noise. The model
covers direct single crosses. Shared parents, reciprocal and multiple
crosses, heterozygous parents, backcrosses and polyploids need different
designs. If only F1 calls are available, [inbred parent recovery](utilities_genomic_inbred_parents.md)
reports unresolved and conflicting calls separately.

## Carry trial uncertainty into genomic prediction

In this [two-stage example](models_genomic_two_stage.md), four genotypes
occur in two trials with two blocks each. Stage one fits a fixed mean for
each genotype within each trial. The block variance is 0.6 and the residual
variance is 1. Stage two fits a trial effect and one additive genomic
effect with variance 1. The relationship K comes from X.

```python
import numpy as np
from n4m.roles import TwoStage

M = np.array([[0, 0], [0, 2], [2, 0], [2, 2]], float)
g, t, b = np.indices((4, 2, 2)).reshape(3, -1)
plots = dict(genotype=g.astype(str), trial=t.astype(str), block=b.astype(str))
model = TwoStage(fixed="~ trial", random="~ vm(genotype, K)",
                 stage_variance=[.6, 1.], variance=[1.])
model.fit(M[g], np.arange(16.) % 5, factors=plots)
C = model.fit_result_["stage_covariance"]
line = model.query("predict", M[:1])
print(C[0, 1], line["mean"], line["pev"])
```

The two means from different genotypes in the first trial share both
blocks, so their error covariance is 0.3. Between trials it is zero.
The prediction for genotype 0 averaged over the plots is 1.52206 with
prediction error variance 0.33015. Keeping the full covariance reproduces
the one-stage predictions at the same fixed variances. Estimating the
field variances separately gives a plug-in analysis.

Each row of X is a genotype marker profile for one plot. Repeated ids must
have identical calls. Use the optional `block` factor for blocks within
trials. Leave out `stage_variance` to estimate field variances by REML per
trial, or supply block (if present) and residual variances once or per trial
in ascending label order. The second-stage fixed formula uses predictors
constant within genotype and trial. Its random formula accepts one
`vm(genotype,K)` term, also written `vm(genotype)`. The residual scale
after whitening by the full covariance is fixed at one. Use `trial_offsets`,
`trials` and `mean_genotype` to identify the rows of `stage_means` and
`stage_covariance`.

For both genomic fits, pass the optional factor `marker` with one unique id
per locus to align new columns by id. Repeat those ids at prediction time
in the order of the new panel. Without labels keep the training order.
Prediction uses the supplied marker rows. For an identity check, also give
`genotype` or both `mother` and `father` in the prediction query. Known ids
must match their training calls. The `unseen` flag marks a new genotype or
pair. Its markers still give relationships to the training set.
Give all fixed predictors for
a specific setting or omit them for the average fitted design over observed
plots. Model export requires `allow_training_rows=True` in Python because
these states contain training marker profiles. Remove validation plots
before estimating frequencies or fitting either stage.

Use [candidate rank](utilities_genomic_candidate_rank.md) to select within
groups while retaining ties. Use [panel stability](diagnostics_genomic_panel_stability.md)
to compare selection overlap across replicates against panels matched on
chromosome and optionally allele frequency bin.

## Predict and compare

Use `classify="genotype:trial"` for a joint table. Supply `levels` as a
named list or dictionary to select and order the grid. Other fixed factors
are averaged uniformly and numeric columns default to their training means.
Classifying by a numeric variable in a polynomial gives the observed design
points unless you supply an explicit grid.
A random term contributes when all its factors are in the grid. The
`status` column flags aliased means. `vcov` is the prediction error covariance.
Compare two levels using `sed`, the standard error of their difference.
The `contrast` query also returns the matrix of signed differences.
For individual rows pass `factors` and `covariates` without `classify`.

`pev` includes uncertainty in the fixed part. Reliability uses the random
part alone, one minus its prediction error variance divided by its prior
variance. It is undefined when that variance is zero. A new independent
random level has a zero predicted contribution and its full prior variance.
The `unseen` flag distinguishes it from known levels. A kernel can include
unobserved genotypes or a prediction can supply a joint matrix preserving
the training block for a simple vm term. Unknown fixed levels are refused.

In `vpredict`, inspect `variance_names` before using V1, V2 and so on.
A residual `idv(units)` lists `units!units` followed by the fixed `units!R` of one. Use backticks around names containing parentheses or spaces.
Allowed arithmetic includes `+ - * / ^`, parentheses, `sqrt`, `log` and
`exp`. The library differentiates the expression and propagates the
covariance of free parameters. A missing error can indicate an active
bound or singular information.

## Coming from ASReml-R

The same formula strings work in all five hosts. R accepts formula objects
and looks up bare kernel and contrast names in the formula environment. Calls inside a
formula never run as host code.

| ASReml-R 4.2 | Methods in R |
|---|---|
| `asreml(yield ~ trial, random=~genotype + genotype:trial, data=plots)` | `n4m_mixed_model(yield ~ trial, random=~genotype + genotype:trial, data=plots)` |
| `fixed=yield ~ trial * irrigation` | Same formula with main effects and the interaction |
| `random=~vm(genotype,K)` | Same formula with a labelled matrix K |
| `residual=~units` | Same independent error model |
| `residual=~dsum(~units \| trial)` | Separate independent error variances per trial |
| `sparse=~block` | Add block to fixed if a dense design fits in memory |
| `weights="precision"` | A data column name or a positive vector |
| `na.action` | Missing y is omitted, missing covariates are refused |
| `G.param` | Use init, start, lower, upper, equations and rhs |
| `family` | Gaussian response with identity link only |
| `predict(fit,classify="genotype")` | Same call, with the grid and covariance in the result |
| `vpredict(fit,h2 ~ V1/(V1+V2))` | Same call, with the order taken from variance_names |
| `wald(fit)` | No automatic Wald table or denominator degrees of freedom |

The native solver rejects negative kernel directions even when `singG`
requests a more permissive treatment. It never adds a ridge. Inverses must
be positive definite. The fitted dictionary travels with the model. Kernel
and lookup table export requires explicit permission to include training
information. The formula subset has no standalone ASReml command flags,
arbitrary R transformations, pedigree construction or automatic selection of
variance structures. The parser limits text to 16,384 bytes, 4,096 tokens
and 48 levels of parentheses. Large expansions and prediction grids have
separate limits.

## Five model comparisons

Each row gives the fixed and random formulas for the indicated data.
Use the first pair with `asreml` or `n4m_mixed_model`. In sommer use
`mmes(fixed, random=random, data=d)`. In nlme use
`lme(fixed, random=grouping, data=d)`. The lme4 column gives the complete
`lmer` formula. The crossed case has no simple nested nlme grouping.

| Data | ASReml-R and Methods | sommer | lme4 | nlme grouping |
|---|---|---|---|---|
| sleepstudy | `Reaction ~ Days`, `~Subject` | `Reaction ~ Days`, `~Subject` | `Reaction ~ Days + (1\|Subject)` | `~1\|Subject` |
| Crossed groups | `y ~ x`, `~a+b` | `y ~ x`, `~a+b` | `y ~ x + (1\|a) + (1\|b)` | No simple grouping |
| Nested groups with unique b | `y ~ x`, `~a+b` | `y ~ x`, `~a+b` | `y ~ x + (1\|a) + (1\|b)` | `~1\|a/b` |
| MASS oats | `Y ~ V*N`, `~B+B:V` | `Y ~ V*N`, `~B+plot` | `Y ~ V*N + (1\|B) + (1\|plot)` | `~1\|B/plot` |
| Trial network | `yield ~ trial`, `~genotype+genotype:trial` | `yield ~ trial`, `~genotype+cell` | `yield ~ trial + (1\|genotype) + (1\|cell)` | `~1\|genotype/cell` |

Here plot is the interaction of B and V, and cell combines genotype and
trial. The live script `parity/genomic/mixed_roles.R` ran lme4 2.0-1,
nlme 3.1-168 and sommer 4.5.32. The largest scaled component difference
was $2.12\times10^{-7}$. The script also compares maximum likelihood
for sleepstudy.

ASReml-R is commercial and was not run. Its reference values come from the
[public 4.2 manual](https://asreml.kb.vsni.co.uk/wp-content/uploads/sites/3/ASReml-R-Reference-Manual-4.2.pdf).
For oats, all twelve means, the mean standard error 9.106977 and the two
standard errors of differences 7.682954 and 9.715025 agree at the displayed
precision. The converged REML variances 214.47708, 106.06181 and 177.08333
differ from the printed 214.4906, 106.0686 and 177.0946. The printed
component errors also differ. The exact fit agrees with the balanced
stratum estimates and the independent R fits. The block, whole plot and
residual mean squares have 5, 10 and 45 degrees of freedom. Propagating
their variances through the balanced design gives standard errors
168.83405, 67.87553 and 37.33244 for the three variance components.

For the Nebraska trial in `nlme::Wheat2`, the first six adjusted means,
their standard error 3.855687 and the average standard error of differences
4.979075 agree at the printed precision. For the incomplete block model
in `agridat::kempton.slatehall`, the first six means, their standard error
54.68156, the average standard error of differences 62.0448 and the REML
log likelihood $-708.1182$ agree after dropping the Gaussian constant from
the likelihood. The largest absolute differences in the three variance
estimates and their standard errors are 1.503 and 4.318. The manual
shows nonzero changes in the final variance tables. An independent dense
calculation on all 150 plots reproduces the component errors at the native
optimum to within $10^{-10}$. Removing the column block term lowers
the restricted log likelihood by 26.60583224, in agreement with lme4.
The script prints the signed differences from the manual separately.

## Coverage

The table comes from the native parser registry. A recognized entry stops
with a column number and a link here. Availability refers to the indicated
role. For the equations and parameter list see [Mixed model](models_mixed_mixed_model.md).

<!-- start mixed functions -->

| Term | Support | Comparison |
|---|---|---|
| `vm(obj, source, singG)` | Available for relationship by id | Dense GLS, labelled inverse and kernel slopes |
| `ide(obj, source)` | Available for independent companion to vm | Companion to a labelled kernel |
| `id(obj)` | Available for identity | Identity incidence |
| `idv(obj, init)` | Available for scaled identity | Analytic intercept model |
| `idh(obj, init)` | Available for independent groups | Group incidence |
| `diag(obj, init)` | Available for independent groups | Trial slopes and separate polynomial variances |
| `at(obj, l)` | Available for conditional effect | Masked incidence and trial residuals |
| `lin(obj)` | Available for level number | Least squares on level numbers |
| `con(obj)` | Available for sum contrasts | Sum contrast design |
| `C(obj, contr)` | Available for supplied contrast | Supplied contrast in R and Python |
| `pol(x, t)` | Available for orthogonal polynomial | Least squares and dense random regression |
| `leg(x, t)` | Available for legendre polynomial | Least squares and dense random regression |
| `pow(obj, p, offset)` | Available for shifted power | Quadratic least squares |
| `and(obj, t)` | Available for add fixed columns | Least squares on summed columns |
| `mbf(obj)` | Available for keyed numeric columns | Keyed design, row Gram matrix and random slopes |
| `grp(obj)` | Available for grouped numeric columns | Numeric design and dense random regression |
| `units` | Available for observation index | lme4, nlme and sommer |
| `sbs(obj)` | Recognised, not available yet | Syntax and refusal |
| `uni(obj)` | Recognised, not available yet | Syntax and refusal |
| `gpf(obj)` | Recognised, not available yet | Syntax and refusal |
| `dsum(form, levels, outer)` | Available for independent residual scales, units by factor | nlme varIdent and dense weighted ML and REML |
| `trait` | Recognised, not available yet | Syntax and refusal |
| `mv` | Recognised, not available yet | Syntax and refusal |
| `spl(x, k)` | Recognised, not available yet | Syntax and refusal |
| `dev(x)` | Recognised, not available yet | Syntax and refusal |
| `ma(obj)` | Recognised, not available yet | Syntax and refusal |
| `str(form, vmodel)` | Recognised, not available yet | Syntax and refusal |
| `own(obj, fun, init, type, con)` | Recognised, not available yet | Syntax and refusal |
| `us(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `chol(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `cholc(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `ante(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `sfa(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `fa(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `facv(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `rr(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `ar1(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ar1v(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ar1h(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ar2(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ar2v(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ar2h(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ar3(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ar3v(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ar3h(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `sar(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `sarv(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `sarh(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `sar2(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `sar2v(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `sar2h(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ma1(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ma1v(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ma1h(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ma2(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ma2v(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `ma2h(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `arma(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `armav(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `armah(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `cor(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `corv(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `corh(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `corg(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `corgv(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `corgh(obj, init)` | Recognised, not available yet | Syntax and refusal |
| `corb(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `corbv(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `corbh(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `exp(x, init, dist)` | Recognised, not available yet | Syntax and refusal |
| `expv(x, init, dist)` | Recognised, not available yet | Syntax and refusal |
| `exph(x, init, dist)` | Recognised, not available yet | Syntax and refusal |
| `gau(x, init, dist)` | Recognised, not available yet | Syntax and refusal |
| `gauv(x, init, dist)` | Recognised, not available yet | Syntax and refusal |
| `gauh(x, init, dist)` | Recognised, not available yet | Syntax and refusal |
| `lvr(x, init, dist)` | Recognised, not available yet | Syntax and refusal |
| `lvrv(x, init, dist)` | Recognised, not available yet | Syntax and refusal |
| `lvrh(x, init, dist)` | Recognised, not available yet | Syntax and refusal |
| `iexp(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `iexpv(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `iexph(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `igau(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `igauv(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `igauh(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `ieuc(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `ieucv(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `ieuch(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `sph(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `sphv(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `sphh(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `cir(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `cirv(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `cirh(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `aexp(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `aexpv(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `aexph(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `agau(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `agauv(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `agauh(x, y, init)` | Recognised, not available yet | Syntax and refusal |
| `mtrn(x, y, phi, nu, delta, alpha, lambda)` | Recognised, not available yet | Syntax and refusal |
| `mtrnv(x, y, phi, nu, delta, alpha, lambda)` | Recognised, not available yet | Syntax and refusal |
| `mtrnh(x, y, phi, nu, delta, alpha, lambda)` | Recognised, not available yet | Syntax and refusal |

<!-- end mixed functions -->
