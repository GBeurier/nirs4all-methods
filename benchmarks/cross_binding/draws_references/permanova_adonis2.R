# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#
# vegan::adonis2 PERMANOVA with its permutations recorded.
#
#   Rscript permanova_adonis2.R <input.json> <output.json>
#
# input: X (row-major values, n x k), labels and groups (integer codes),
# scheme (unrestricted | stratified | freedman_lane), n_permutations, seed and
# timing repeats. The permutation matrix is drawn exactly as adonis2 draws it
# for an integer `permutations` (set.seed(seed), then
# vegan:::getPermuteMatrix(n_permutations, n, strata)) and handed back to
# adonis2 as `permutations = P`; its rows are the recorded draws (1-based row
# permutations). Euclidean distances on the rows of X.
#   unrestricted   adonis2(X ~ term), whole-model test
#   stratified     adonis2(X ~ strata + term, by = "margin"), permutations
#                  within strata
#   freedman_lane  adonis2(X ~ cond + term, by = "margin"), free permutations
#                  of the reduced-model residuals (vegan's default model)
suppressPackageStartupMessages({
  library(vegan)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
input <- fromJSON(args[[1]])
X <- matrix(as.double(input$X), nrow = input$n, byrow = TRUE)
data <- data.frame(term = factor(input$labels), group = factor(input$groups))
strata <- if (input$scheme == "stratified") data$group else NULL

set.seed(input$seed)
P <- vegan:::getPermuteMatrix(input$n_permutations, nrow(X), strata = strata)

fit <- function(permutations) {
  switch(input$scheme,
    unrestricted = adonis2(X ~ term, data = data, method = "euclidean",
                           permutations = permutations, by = NULL),
    stratified = adonis2(X ~ group + term, data = data, method = "euclidean",
                         permutations = permutations, by = "margin"),
    freedman_lane = adonis2(X ~ group + term, data = data, method = "euclidean",
                            permutations = permutations, by = "margin"))
}
table <- fit(P)
row <- if (input$scheme == "unrestricted") "Model" else "term"

# Sanity: the integer form draws the same matrix, so it gives the same table.
set.seed(input$seed)
same <- if (is.null(strata)) fit(input$n_permutations) else
  adonis2(X ~ group + term, data = data, method = "euclidean",
          permutations = input$n_permutations, by = "margin", strata = strata)

elapsed <- numeric()
for (r in seq_len(input$repeats)) {
  set.seed(input$seed)
  started <- proc.time()[["elapsed"]]
  if (is.null(strata)) fit(input$n_permutations) else
    adonis2(X ~ group + term, data = data, method = "euclidean",
            permutations = input$n_permutations, by = "margin", strata = strata)
  elapsed <- c(elapsed, 1000 * (proc.time()[["elapsed"]] - started))
}

out <- list(
  permutations = unname(P),
  ss_term = table[row, "SumOfSqs"],
  ss_residual = table["Residual", "SumOfSqs"],
  ss_total = table["Total", "SumOfSqs"],
  r_squared = table[row, "R2"],
  pseudo_f = table[row, "F"],
  df_term = table[row, "Df"],
  df_residual = table["Residual", "Df"],
  p_value = table[row, "Pr(>F)"],
  integer_form_p_value = same[row, "Pr(>F)"],
  elapsed_ms = elapsed,
  versions = list(R = paste(R.version$major, R.version$minor, sep = "."),
                  vegan = as.character(packageVersion("vegan")),
                  permute = as.character(packageVersion("permute")))
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), args[[2]])
