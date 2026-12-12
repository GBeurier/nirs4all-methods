# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
x <- matrix(input$x, nrow = length(input$groups), byrow = TRUE)
groups <- factor(input$groups)
model <- vegan::betadisper(dist(x), groups, type = "centroid", bias.adjust = FALSE)
set.seed(input$seed)
permutations <- vegan:::getPermuteMatrix(input$n_permutations, nrow(x))
result <- vegan::permutest(model, permutations = permutations, pairwise = FALSE)
fields <- result$tab[1, ]
jsonlite::write_json(
    list(records = permutations - 1L, vegan = as.character(packageVersion("vegan")),
         permute = as.character(packageVersion("permute")),
         result = list(distances = unname(model$distances),
                       group_mean_distances = unname(tapply(model$distances, groups, mean)),
                       f = fields[["F"]], df_between = fields[["Df"]],
                       df_within = result$tab[2, "Df"], p_value = fields[["Pr(>F)"]])),
    args[[2]], digits = NA, auto_unbox = TRUE
)
