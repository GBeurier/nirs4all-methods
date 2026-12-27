# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# The call of the installed R SDK that the qualification drivers share.

# Train a recipe on all the rows. The final model is the measurement. A run also needs one fold, which holds out the first row.
fit_recipe <- function(recipe, X, y, ids, ...) {
  fold <- list(fold_id = "fold0", train_sample_ids = ids[-1L], validation_sample_ids = ids[1L])
  nirs4all::nirs4all_run(recipe, nirs4all::nirs4all_dataset(X, y, ids, folds = list(fold), ...),
                         save_artifacts = FALSE, save_charts = FALSE)
}
