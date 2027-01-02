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

Use the method for continuous responses and adequate
replication. One observation per genotype cannot separate independent genotype
variance from plot variance. Plots that resemble their neighbours need
[correlated residuals](#correlate-the-plots-of-a-field). A binary response
needs a different model. To test performance on new genotypes, withhold all
plots of each test genotype together.

## Estimate genetic correlations between trials

The first example gives every pair of trials the same genetic covariance.
A factor analytic model lets the trials differ. In the example below, each
genotype has one common genetic score. A loading for each trial multiplies
that score. An independent genetic deviation for each genotype and trial
allows a response specific to that environment. Replicate plots share
both genetic effects.

```r
library(n4m)
set.seed(417)
plots <- expand.grid(genotype = factor(1:36), trial = factor(1:5), rep = 1:3)
g <- as.integer(plots$genotype)
t <- as.integer(plots$trial)
n <- nrow(plots)
a <- rnorm(36)
plots$yield <- 20 + t + a[g] * c(1, 1.4, 0.8, 1.2, 0.5)[t] +
    rnorm(180, sd = 0.4)[g + 36 * (t - 1)] + rnorm(n, sd = 0.6)
network <- n4m_mixed_model(yield ~ trial, random = ~ fa(trial, 1):genotype,
                           data = plots)
fit <- n4m_fit_result(network)
fit$loadings
fit$explained
fit$start_likelihoods
head(predict(network, classify = "genotype:trial")$pvals)
head(predict(network, classify = "genotype")$pvals)
```

In trial 1 the loading is 1.09878. The common factor explains 92.32% of
the **genetic** variance in this trial and 49.93% in trial 5. Genotype 1
has predicted yield 23.01561 (standard error 0.26737) in trial 1. Its
equally weighted mean over the five trials is 24.75789 (standard error
0.15507). The standard error of a mean uses the full error covariance
between trials.

### Choose a covariance and read the parameter table

Use one structured axis with 2 to 64 levels, on its own or paired with a
group such as `genotype`, `id(genotype)` or `vm(genotype,K)`. With K the
genetic covariance between two plots is the corresponding entry of K
times the covariance between their trials. The fit allows up to 2,048
covariance parameters including the residuals. Replication and overlap
matter. With only one genotype, a general covariance across its trials
can have too little information for estimation.

| Structure | Parameters in order for q levels |
|---|---|
| `cor(trial)`, `corv(trial)` | One correlation for all pairs, then one variance |
| `corh(trial)` | One correlation, then q variances |
| `corg(trial)`, `corgv(trial)` | Pair correlations in lower triangle order by row, then one variance |
| `corgh(trial)` | The same correlations, then q variances |
| `us(trial)` | Lower triangle including the diagonal by row, starting with variance 1, covariance 2 with 1, variance 2 |
| `fa(trial,k)` | q specific variances, then k columns of q loadings |
| `rr(trial,k)` | k columns of q loadings, no specific variance |

In the random terms above, `cor` and `corg` acquire an implied scale.
Their `init` can give just the correlations. For three levels the pair
order is (2,1), (3,1), (3,2). Inspect `variance_names`, `variance` and
`variance_se` for component names, values and standard errors. The first
random term has outputs `covariance` and `correlation`. Subsequent terms
use suffixes `_2`, `_3` and so on. See `covariance_terms` for their order.
Residual matrices use `_residual`.

For a factor model with loadings L the common covariance is $LL^T$.
The fitted parameter table uses triangular identification when loadings
are unrestricted. Its first j − 1 entries in column j are zero.
The separate `loadings` matrix gives orthogonal columns in decreasing
order of squared length, with the largest absolute entry positive.
`explained` divides each diagonal of $LL^T$ by the corresponding total
genetic variance. Rotations preserve the covariance. Compare the
covariance across software, since signs and rotations may differ.

Four deterministic starts explore the likelihood when loadings are free.
`start_likelihoods` shows their final log likelihoods, with a missing
value for a failed start. Here all four reach −635.1616. The fit keeps
the highest converged value. A zero specific variance or a singular
unstructured estimate can be optimal. Check `boundary` and
`projected_score`. The solver searches within the positive semidefinite
cone and refuses indefinite input matrices. Standard errors from average
information are local approximations, especially at a boundary. Active
bounds and singular information can make an error unavailable.

## Analyse two traits with incomplete records

Keep the plots above and add height. Each row represents a plot. This
model estimates genetic covariance between yield and height as well as a
separate covariance for the two errors on the same plot. It assumes
the same genetic effects across trials and fits a mean for each trait
in each trial.

```r
plots$height <- 80 + 2*t + 1.5*a[g] + rnorm(36)[g] + rnorm(n)
plots$height[seq(1, n, by = 7)] <- NA_real_
pair <- n4m_mixed_model(cbind(yield, height) ~ trait + trait:trial,
                        random = ~ us(trait):genotype,
                        residual = ~ units:us(trait), data = plots)
n4m_fit_result(pair)$covariance
n4m_fit_result(pair)$covariance_residual
vpredict(pair, rg ~ V2 / sqrt(V1 * V3))
head(predict(pair, classify = "genotype:trait")$pvals)
```

The 78 missing heights leave all 540 yields in the fit. The estimated
genetic covariance is 1.77902, the error covariance −0.01508 and the
genetic correlation 0.88593 (delta standard error 0.04182). Use
`diag(trait)` in either term for separate variances with zero covariance.
`id(units):us(trait)` is another spelling of the residual above. The
trait levels follow the response names in `cbind`. Dropped observation
indices count traits within plots, starting at zero. In Python, supply
both response columns in `data` and leave y out.

Each trait is fitted on its own scale, so grams and tonnes give the same
estimates after conversion. Two traits whose plot errors are almost
proportional (correlation above 0.9996 in our simulations) can stop the
fit with a convergence error. One of them then adds little information.

V1 to V3 describe the genetic covariance. V4 is the fixed
`units:trait!R` scale of one. V5 to V7 describe the residual covariance.
Omit the display scale from `start`, `lower` and `upper`. The score and
average information also omit this scale. The table follows the
bivariate examples in sections 4.7 and 7 of the ASReml-R manual.
Tests use the printed coop components for four derived estimates and
the rice components for the three covariance matrices in Table 7.10.
For the balanced grass example, centered records with the printed
within-group covariance reproduce the restricted log likelihood −158.04
after removing the Gaussian constant. The largest difference from the
15 printed component errors is 0.00092. These comparisons use summary
statistics. Separate simulated records test the fit against dense
likelihood calculations.

### Size and scope

Repeated plots are reduced by genotype, design and observed trait
pattern. A single identity product uses independent blocks. A shared
kernel with matching incidence and precision across genotypes admits
a Kronecker rotation. Unequal profiles or crossed random terms can need
a dense matrix on the reduced rows. The fit reports `solver` and an
estimate of numerical workspace in `required_bytes`. Set `memory_limit`
in bytes to refuse an oversized solve before optimization. A small
positive budget requests a size diagnostic on refusal. Kernel validation or the
initial reduction can reach the limit first and report its own size. Zero leaves the budget unset. Input tables,
host overhead and prediction grids require separate memory.

The structured solver supports bounds and fixed values. Linear ties,
products of two structured axes, arbitrary `str` formulas and structured
residuals beyond the forms shown here are unavailable. ASReml-R counts the
levels of an axis, so rows 2 and 4 are neighbours when row 3 is absent from
the factor. Methods reads the numbers and keeps them two rows apart. Methods reports
variances on the response scale. ASReml-R can use residual ratios
internally and apply other starting, boundary and rotation conventions.
Live comparisons use lme4 for correlated slopes, sommer for trial
structures and nlme for covariance between balanced trial means.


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
deficit.

To estimate their covariance use
`str(~ genotype + genotype:x, ~ us(2):id(genotype))`. The table gives
the intercept variance, covariance and slope variance on the original
scale. The equivalent `us(pol(x,1)):genotype` uses orthogonal coefficients.
Moving the origin changes the raw coefficients and their covariance.
It preserves the fitted means, likelihood and prediction errors for
both unstructured fits.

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
one. The `outer` option is unavailable.

### Correlate the plots of a field

Soil and water change slowly across a field, so neighbouring plots share
part of their error. Name the two axes of the field in the residual
formula. The Nebraska wheat trial that comes with the R package nlme has 224
plots in 22 rows and 11 columns.

```r
library(n4m)
plots <- as.data.frame(nlme::Wheat2)
plots$row <- factor(round(plots$longitude / 1.2))
plots$column <- factor(round(plots$latitude / 4.3))
blocks <- n4m_mixed_model(yield ~ variety, random = ~Block, data = plots)
field <- n4m_mixed_model(yield ~ variety, residual = ~ar1(column):ar1(row),
                         data = plots)
both <- n4m_mixed_model(yield ~ variety, random = ~units,
                        residual = ~ar1(column):ar1(row), data = plots)
sapply(list(blocks, field, both), function(m) n4m_fit_result(m)$aic)
predict(both, classify = "variety")$avsed
```

Two plots $d$ columns and $h$ rows apart have residual covariance
$s\rho^d\phi^h$. The report lists the variance $s$, then the correlation of
each axis. Here the neighbours along a column of plots have correlation
0.65552, those along a row 0.43747. The AIC falls from 1221.7 with blocks to
1113.4. The average standard error of a difference between two varieties
falls from 4.979 to 2.922.

Plots also have an error of their own, from sampling or harvest. Add it with
`random = ~units`. The AIC is then 1075.2. The correlation is
0.92955 between rows and 0.84950 between columns, and the plot error has
variance 12.43. Compare models with the same
fixed effects.

Check these points before a fit.

- The axes are whole numbers, and their differences are the distances
  between plots. Rows can come in any order. A hole in the field, a skipped
  row and a missing yield need no extra line in the data.
- Each position holds one plot. For several fields write
  `~dsum(~ar1(column):ar1(row) | trial)`, with separate parameters for each
  trial. Fields can have different structures, as in
  `~dsum(~ar1(column):ar1(row) + units | trial, levels = list(c(1, 3), 2))`.
  A number is the position of the trial among the levels, a quoted text
  is its label.
- `id(column):ar1(row)` correlates the plots of each column and leaves the
  columns independent. `ar1(time)` is enough for one series.
- `ar1v` puts the variance on an axis, as in ASReml. The model is the same.
  The table then shows `column:row!R` fixed at one.

`variogram` is half the mean squared difference between residuals at each
distance, up to 20 plots along each axis. `variogram_lag` has one column per
axis, in the order of `variogram_axes`. A steady rise along one
axis suggests a trend to add to the fixed effects. Waves every few plots
suggest the passes of a machine, which a random row or column describes.
The fit returns `residuals`, which a saved model leaves out.

With a plot error the likelihood can have several maxima. The fit starts
from correlations 0.1, 0.6 and 0.9. When neighbouring plots differ more
than distant ones along an axis, it also starts from 0.6 and 0.9 with a
negative sign on that axis. It keeps the best result and lists them all in
`start_likelihoods`. When a variance or a correlation of the field stops at
zero, the search also continues from points beside it. Small trials can keep a
higher maximum that no start reaches, so set `start` and compare when a
parameter looks wrong. Correlations stay within ±0.9999, and the variance of
the field stays above one millionth of the variance of the response. A
correlation near this limit with a very large variance describes a smooth
trend, where the data determine only the combination of the two.

Combine the fields of several trials with a covariance between trials, here
one factor for the genetic effects and one field for each trial:

```r
fit <- n4m_mixed_model(yield ~ trial, random = ~fa(trial, 1):vm(variety, G),
                       residual = ~dsum(~ar1(column):ar1(row) | trial),
                       data = trials, kernels = list(G = relationship))
predict(fit, classify = "trial:variety")
```

`us`, `diag`, `cor`, `corh`, `corgh`, `rr` and `str` work in the same way.
These models use REML. Several traits in `cbind` and `sample_weight` are not
available with a field. Random effects can use a relationship matrix that is
positive definite, or its sparse inverse. Give it every level to predict
before the fit.

The live comparisons in `parity/genomic/breeding.R` fit independent
intercepts and slopes for sleepstudy with lme4 using
`(1 | Subject) + (0 + Days | Subject)`. They also compare trial errors
with `nlme::varIdent(form = ~1 | trial)` and hybrid predictions with sommer.

## Let a curve bend with the data

`spl(x)` adds a cubic smoothing spline to a straight line. The data choose
the smoothness, through the variance of the term. Put `x` in the fixed
formula for the line and `spl(x)` in the random formula for the bends.

```r
fit <- n4m_mixed_model(circumference ~ age,
                       random = ~Tree + age:Tree + spl(age) + spl(age):Tree,
                       data = orange)
predict(fit, classify = "age", covariates = list(age = seq(100, 1600, 100)))
```

Each tree then has its own line and its own curve around the common ones.
Python takes the same formulas.

| Random term | Meaning |
|---|---|
| `spl(x)` | One smooth curve |
| `spl(x):genotype` | One curve for each genotype, sharing one variance |
| `at(trial):spl(x)` | One curve for each trial, with a variance for each |
| `at(trial, "North"):spl(x)` | A curve in one trial only |
| `dev(x)` | An independent effect for each value of `x`, around the curve |
| `spl(x):z`, `spl(x):spl(z)` | Curves that change with a second covariate |

- The knots are the distinct values of `x`, up to 50 of them. With more
  values, 50 knots spread evenly over the range. Write `spl(x, 20)` to change
  this number, or give the knots as `knot.points = list(x = c(0, 5, 9))`. In
  Python use `covariates={"knot.points.x": [0, 5, 9]}`. Three knots are the
  minimum.
- The variance refers to a range of 9 between the first and the last knot,
  as in ASReml-R. It stays the same when `x` changes its unit.
- Beyond the knots the curve continues as a straight line.
- `dev(x)` is part of the prediction when `classify` names `x`. At a value
  without data it is zero, and its variance enters the standard error.
- Splines work with correlated plots, `us`, `fa` and the other covariances in
  other terms. A spline inside a covariance, as in `us(trait):spl(x)`, is not
  available.

The tests repeat the published fits for the growth of orange trees in the
ASReml-R manual (section 7.9) and for a wheat field smoothed in two directions
in the vignette of asremlPlus.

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
The prediction error variance excludes future plot noise. If only F1
calls are available, [inbred parent recovery](utilities_genomic_inbred_parents.md)
reports unresolved and conflicting calls separately. Heterozygous parents need
[dose probabilities](utilities_genomic_parent_probabilities.md) instead.

## Use a pedigree

A relationship calculated from a pedigree enters the model as a kernel. In
this example X and Y are two lines from the cross of A and B. Y is a doubled
haploid, given by an infinite number of selfed generations. Only X, Y and A
have marker data, and the last step adds their genomic relationship G.

```python
import numpy as np
from n4m.roles import MixedModel, Pedigree, SingleStep

tree = Pedigree().run(
    factors=dict(id=list("ABXY"), mother=list("00AA"), father=list("00BB")),
    covariates=dict(selfed=np.array([0, 0, 0, np.inf])))
ids, A = tree["ids"], tree["relationship"]
print(A)

y = np.array([4., 6., 5., 7., 4.5, 5.5, 5.5, 7.5])
data = dict(id=np.array(list("ABXYABXY")))
spec = dict(random="vm(id,K)", lower=[1., .5], upper=[1., .5])
fit = MixedModel(**spec).fit(y=y, data=data, kernels=dict(K=(ids, A)))
print(fit.query("predict", classify="id")["mean"])

G = np.array([[1.1, .4, .6], [.4, 1., .5], [.6, .5, 1.9]])
H = SingleStep().run(kernels=dict(A=(ids, A), G=(list("AXY"), G)))["relationship"]
fit = MixedModel(**spec).fit(y=y, data=data, kernels=dict(K=(ids, H)))
print(fit.query("predict", classify="id")["mean"])
```

X and Y share half of their genes by descent, and the relationship of Y with
itself is 2 because the line is homozygous. The predicted means are 4.5635,
5.7635, 5.2212 and 6.9519 with the pedigree, and 4.5645, 5.7648, 5.2556 and
6.9152 with the genomic relationship included. B has no marker data, yet its
prediction changes through its offspring.
The example holds both variances fixed. Remove `lower` and `upper` to
estimate them from a real trial.

### Fit large pedigrees with the sparse inverse

The relationship of 100,000 animals needs 80 gigabytes, but its inverse has only
a few entries per animal. Ask the pedigree for the inverse alone and pass it in
`precisions`, in place of `kernels`. The model, its estimates and its errors
are the same. Memory and time depend on the matings. Few sires with many
progeny need much less than random matings between thousands of parents.

```python
import numpy as np
from n4m.roles import MixedModel, Pedigree

tree = Pedigree(relationship=False, inverse=True).run(
    factors=dict(id=["y", "x"], mother=["x", "a"], father=["x", "b"]))
y = np.array([3., 1., 2., 5., 4., 2.])
fit = MixedModel(random="vm(id,A)", lower=[1., .5], upper=[1., .5])
fit.fit(y=y, data=dict(id=np.array(list("yxabyx"))),
        precisions=dict(A=(tree["ids"], tree["inverse"])))
table = fit.query("predict", classify="id")
print(table["levels"], table["mean"], table["reliability"])
```

The means are 2.1, 4.1, 2.3 and 3.1 for a, b, x and y. In R the same model is

```r
pedigree <- data.frame(id = c("y","x"), mother = c("x","a"), father = c("x","b"))
plots <- data.frame(yield = c(3,1,2,5,4,2), id = c("y","x","a","b","y","x"))
ainv <- ainverse(pedigree)
fit <- n4m_mixed_model(yield ~ 1, random = ~vm(id, ainv), data = plots,
                       lower = c(1,.5), upper = c(1,.5))
predict(fit, classify = "id")
```

Any positive definite sparse inverse works, given as its ids and one row per
entry with the row, the column and the value. Count from zero, and give each
pair once. Python also takes a SciPy sparse matrix, whole or by one triangle.
Nearly identical individuals, such as lines selfed for more than about 38
generations from a recorded parent, leave an inverse without usable digits and
are refused. Keep the ancestors without records in the
inverse. Cutting their rows out of it changes the model and the variances.

The sparse solver covers any number of terms with independent effects,
pedigrees, random slopes, `dsum` residuals, products such as
`vm(id,A):idv(year)`, and covariances between traits or places such as
`us(trait):vm(id,A)` or `fa(place,1):vm(id,A)`, also when some traits are
missing. A model of two traits for 100,000 animals needs about one gigabyte
when a few hundred sires have all the progeny. Maximum likelihood with `us`,
`fa`, `corv` or `corgh` builds the full relationship and needs its memory. Every
animal to predict must be in the inverse before the fit. With `reml=False` the
rule for a full relationship applies instead. Other relationships of the same
model must be positive definite and hold every level before the fit. Above 4,000 rows
`classify` returns the error of each row without the table of differences.
Fixed effects are not sparse: put factors with thousands of levels in `random`.

When some individuals have marker data, `SingleStep` joins their genomic
relationship `G` to the sparse inverse. The result goes into `precisions` in
the same way. In R use `hinv <- hinverse(ainv, G)` and `vm(id, hinv)`.

```python
joint = SingleStep().run(
    precisions=dict(A=(tree["ids"], tree["inverse"])),
    kernels=dict(G=(genotyped, G)))
fit = MixedModel(random="vm(id,H)").fit(
    y=y, data=data, precisions=dict(H=(joint["ids"], joint["inverse"])))
```

Time grows with the cube of the number of genotyped individuals, a few
thousand are practical.

| ASReml-R `ainverse` | `Pedigree` |
|---|---|
| Columns of the pedigree | `id`, `mother` and `father`, in any row order |
| `fgen` with generations | Covariate `selfed`, infinite for a doubled haploid |
| `fgen` with an inbreeding F below 1 for a founder | `selfed` of -log2(1 - F), for example 1 for F = 0.5 |
| `groups` | `groups`, with the shares of the groups in `contributions` as fixed covariates |
| `selfing` | `selfing` |
| `inBreed` | `inbreeding` for the founders. `inBreed` also selfs every cross until it is an inbred line: give these lines an infinite `selfed`. |
| `mgs` | `maternal_grandsire`, with the grandsire in the column `mother`. The R function `ainverse()` keeps the order of ASReml-R, sire then grandsire. |
| `mv` | Always `0`, `*` and `NA` |
| Sparse inverse as result | `inverse=True`, with `relationship=False` for the inverse alone. In R, `ainverse()` returns the same three columns with the attributes `rowNames`, `INVERSE` and `inbreeding`, without the class `ginv`, `logdet` and `geneticGroups`. |

## Predict crosses from a diallel

In a diallel the same parents serve as mothers and fathers. Set
`pools="shared"` to fit one general effect per parent and one specific
effect per pair. Here `reciprocal="general"` also lets a parent differ
between its two roles. The example withholds A by D and keeps D by A.
It then predicts A by D and a three-way cross whose mother is the single
cross of A and B. The expected dose of that mother is the mean of A and B,
which needs `parents="any"`.

```python
import numpy as np
from n4m.roles import HybridGBLUP

doses = np.array([[0, 0, 2], [0, 2, 0], [2, 0, 0], [2, 2, 2]], float)
i, j = np.indices((4, 4)).reshape(2, -1)
observed = (i != j) & ~((i == 0) & (j == 3))
i, j = i[observed], j[observed]
y = np.arange(11.) % 4
names = np.array(list("ABCD"))
fit = HybridGBLUP(variance=[1., .5, .3, 1.], pools="shared", parents="any",
                  reciprocal="general")
fit.fit(np.c_[doses[i], doses[j]], y,
        factors=dict(mother=names[i], father=names[j]))
single = np.r_[doses[0], doses[3]]                       # A by D
three_way = np.r_[(doses[0] + doses[1]) / 2, doses[3]]   # (A by B) by D
cross = fit.query("predict", np.c_[single, three_way].T)
print(fit.fit_result_["variance_names"])
print(cross["mean"].ravel(), cross["pev"].ravel())
print(fit.fit_result_["blue"], cross["effects"])
```

The predicted means are −0.41807 for A by D and 0.16336 for the
three-way cross, with prediction error variances 2.11764 and 0.89468.
The three columns of effects are the general, specific and reciprocal
contributions. For A by D they are −0.94915, −0.37747 and −0.30661.
Added to the intercept of 1.21516 they give the mean.

Records of single plants or small families vary more when a parent is
heterozygous. Pass the number of plants of each record as the covariate
`plants` to add this variance. Polyploids need a different model.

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
A random grouping term contributes when its groups are in the grid.
A structured trial or trait axis omitted from the classification is
averaged over its levels. The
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
| `residual=~ar1v(Column):ar1(Row)` | Same formula and same parameter names. Data need no sorting and no lines for missing plots |
| `residual=~dsum(~ar1(Column):ar1(Row) \| trial, levels=c(1,3))` | Same formula, with every trial named once in a list or in several `dsum` |
| `random=~fa(trial,2):genotype` | Same formula, separate rotated loadings in the fit result |
| `cbind(a,b) ~ trait` | Same response formula, supply a trait residual such as `~ units:us(trait)` |
| `sparse=~block` | Add block to fixed if a dense design fits in memory |
| `weights="precision"` | A data column name or a positive vector |
| `na.action` | Missing y is omitted, missing covariates are refused |
| `G.param` | Use init, start, lower, upper, equations and rhs |
| `spl(x, k)`, `dev(x)` and `knot.points` | Same calls. `knot.points` is an argument of the fit |
| `family` | Gaussian response with identity link only |
| `predict(fit,classify="genotype")` | Same call, with the grid and covariance in the result |
| `ainverse(pedigree)` and `vm(id,ainv)` | Same calls, see [large pedigrees](#fit-large-pedigrees-with-the-sparse-inverse) |
| `vpredict(fit,h2 ~ V1/(V1+V2))` | Same call, with the order taken from variance_names |
| `wald(fit)` | No automatic Wald table or denominator degrees of freedom |

The native solver rejects negative kernel directions even when `singG`
requests a more permissive treatment. It never adds a ridge. Inverses must
be positive definite. The fitted dictionary travels with the model. Kernel
and lookup table export requires explicit permission to include training
information. The formula subset has no standalone ASReml command flags,
arbitrary R transformations or automatic selection of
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

The manual also fits correlated plots to this barley trial. The restricted
log likelihood is $-700.3225$ here and $-700.3226$ in the manual, then
$-696.8227$ in both with a plot error. The correlations are 0.45861 and
0.68377, against 0.45838 and 0.68378. Variances differ by less than
0.1%, adjusted means by less than 0.01% and the average standard error of a
difference by less than 0.1%. The last iteration of the manual still changed
one parameter by 0.3%. Live comparisons fit the same
correlation along one axis with `nlme::gls` and two axes with the covariance
of the plots written out.

## Coverage

The table comes from the native parser registry. A recognized entry stops
with a column number and a link here. Availability refers to the indicated
role. For the equations and parameter list see [Mixed model](models_mixed_mixed_model.md).

<!-- start mixed functions -->

| Term | Support | Comparison |
|---|---|---|
| `vm(obj, source, singG)` | Available for relationship by id | Dense GLS, labelled inverse, kernel slopes and sparse pedigree inverse against sommer |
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
| `dsum(form, levels, outer)` | Available for residual structure repeated for each trial | nlme varIdent, dense weighted ML and REML, and one field structure per trial |
| `cbind(...)` | Available for multiple numeric responses | Incomplete traits against dense GLS |
| `trait` | Available for response factor in cbind models | Trait means, errors and printed component order |
| `mv` | Recognised, not available yet | Syntax and refusal |
| `spl(x, k)` | Available for random part of a cubic spline | Published orange tree and wheat field fits, definition of the curve |
| `dev(x)` | Available for independent effect of each value of a covariate | Published orange tree and wheat field fits |
| `ma(obj)` | Recognised, not available yet | Syntax and refusal |
| `str(form, vmodel)` | Available for correlated intercept and slope | lme4 correlated slopes and origin invariance |
| `own(obj, fun, init, type, con)` | Recognised, not available yet | Syntax and refusal |
| `us(obj, init)` | Available for unstructured covariance | Dense likelihood, singular REML optimum, sommer and nlme |
| `chol(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `cholc(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `ante(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `sfa(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `fa(obj, k, init)` | Available for factor analytic covariance | Dense score, loadings and zero specific variance |
| `facv(obj, k, init)` | Recognised, not available yet | Syntax and refusal |
| `rr(obj, k, init)` | Available for reduced rank covariance | Dense score and rotated loadings |
| `ar1(obj, init)` | Available for residuals correlated along one axis of a field | nlme corCAR1, covariance of the plots and published barley trial |
| `ar1v(obj, init)` | Available for the same with its own variance | Same fit as ar1 and published barley trial |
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
| `cor(obj, init)` | Available for uniform correlation | Dense covariance and score |
| `corv(obj, init)` | Available for uniform correlation and one variance | nlme compound symmetry and dense likelihood |
| `corh(obj, init)` | Available for uniform correlation and unequal variances | Dense covariance and score |
| `corg(obj, init)` | Available for general correlation | Dense covariance and score |
| `corgv(obj, init)` | Available for general correlation and one variance | Dense covariance and score |
| `corgh(obj, init)` | Available for general correlation and unequal variances | Dense likelihood and singular REML optimum |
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
