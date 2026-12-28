# Calls of the installed R SDK that the campaign entries share.
suppressPackageStartupMessages(library(nirs4all))

methods_library <- function() list(methods_library = Sys.getenv("N4M_LIBRARY_PATH"))

# An object of JSON texts. A member that is NULL is left out.
members <- function(...) {
  given <- Filter(Negate(is.null), list(...))
  paste0("{", paste0("\"", names(given), "\":", given, collapse = ","), "}")
}

# `dataset`, `recipe` and `operands` are JSON texts.
run_recipe <- function(dataset, recipe, operands = NULL, prediction_names = NULL)
  nirs4all_run(recipe, nirs4all_dataset(dataset, operands = operands),
               save_artifacts = FALSE, save_charts = FALSE, prediction_names = unlist(prediction_names))

# Apply the fitted state of a step to the rows of `x`.
apply_role <- function(fitted, x, probabilities = FALSE)
  nirs4all_command("role-apply", methods_library(),
                   c(list(fitted = fitted, x = x), if (probabilities) list(probabilities = TRUE)))
