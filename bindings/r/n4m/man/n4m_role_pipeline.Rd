\name{n4m_role_pipeline}
\alias{n4m_role_pipeline}
\alias{n4m_estimator_fit.n4m_role_pipeline}
\alias{predict.n4m_role_pipeline}
\alias{n4m_estimator_transform.n4m_role_pipeline}
\alias{n4m_role_pipeline_export}
\alias{n4m_role_pipeline_import}
\alias{n4m_role_pipeline_steps}
\alias{n4m_role_pipeline_info}
\alias{n4m_role_pipeline_fit_result}
\alias{n4m_role_pipeline_input_affine}
\alias{n4m_role_pipeline_fit_keep_mask}
\alias{n4m_classes.n4m_role_pipeline}
\alias{print.n4m_role_pipeline}
\title{Native role pipelines}
\usage{
n4m_role_pipeline(steps)

\method{n4m_estimator_fit}{n4m_role_pipeline}(object, X, y = NULL, sample_weight = NULL,
  groups = NULL, feature_groups = NULL, blocks = NULL, axis = NULL,
  X_target = NULL, fold_ids = NULL, external_parameter = NULL, draws = NULL,
  ...)

\method{predict}{n4m_role_pipeline}(object, newdata, type = c("class", "prob", "decision"), ...)

\method{n4m_estimator_transform}{n4m_role_pipeline}(object, X, external_parameter = NULL, ...)

n4m_role_pipeline_input_affine(object)

n4m_role_pipeline_fit_keep_mask(object)

n4m_role_pipeline_export(object, allow_training_rows = FALSE)

n4m_role_pipeline_import(steps, states, feature_names = NULL, class_names = NULL)

n4m_role_pipeline_steps(object)

n4m_role_pipeline_info(object)

n4m_role_pipeline_fit_result(object, step)

\method{n4m_classes}{n4m_role_pipeline}(object)

\method{print}{n4m_role_pipeline}(x, ...)
}
\arguments{
\item{steps}{A list of steps: method ids (\code{"models.pls.cppls"} or
\code{"n4m:models.pls.cppls"}), \code{list(method_id =, params = list())}
or recipe tokens \code{list(class = "n4m:<id>", params = list())}.}

\item{object}{A role pipeline.}

\item{X, newdata}{Numeric matrix or data frame (rows are samples).}

\item{y}{Responses (regression) or class labels (classification).}

\item{sample_weight, groups, feature_groups, blocks, axis, X_target, fold_ids}{Optional
fit inputs, routed natively to the steps that declare them.}

\item{external_parameter}{Optional measured value per row (ABI 2.28; the
external d of EPO), routed to the steps that declare it: at fit one per
row of \code{X}; at \code{n4m_estimator_transform()} one per new row.
Regression-mode EPO applies the same fitted projection in either case,
so prediction takes no row inputs.}

\item{draws}{Optional recorded random draws (ABI 2.29): a list of numeric
vectors, one record per random call, routed to the one step that
declares the \code{draws} input (the core refuses draws reaching more
than one step).}

\item{type}{For a final classifier: \code{"class"}, \code{"prob"} or
\code{"decision"}.}

\item{allow_training_rows}{Export states that embed training rows.}

\item{states}{List of N4ME raw vectors, one per stateful step (or the list
returned by \code{n4m_role_pipeline_export()}).}

\item{feature_names}{Optional input column names of the imported pipeline.}

\item{class_names}{Optional label table of an imported classifier (index =
class id): a non-empty vector, or list of scalars, of unique strings or
finite numbers with an entry for every class id of the fitted state.}

\item{step}{Index (1-based) of a pipeline step.}

\item{x}{A role pipeline to print.}

\item{...}{Unused.}
}
\value{
\code{n4m_role_pipeline()} an unfitted pipeline;
\code{n4m_estimator_fit()} and \code{n4m_role_pipeline_import()} a fitted
one; \code{predict()} and \code{n4m_estimator_transform()} numeric results
(class labels for \code{type = "class"}); \code{n4m_role_pipeline_export()}
a list of \code{list(method_id, n4me, contains_training_rows)};
\code{n4m_role_pipeline_steps()} a data frame describing each step,
with the native step traits \code{affine} (exact-affine at predict time)
and \code{column_aligned} (output column j is the spectral position of
input column j; also \code{TRUE} for a sample filter and \code{FALSE}
for the terminal step).
\code{n4m_role_pipeline_fit_result()} the named fit-result entries of one
step, as \code{n4m_fit_result()} returns them for that step's estimator (for
example the spectral coordinates of a resampler), or \code{NULL} for a step
without state or a method that publishes none. Only that step's state is
read, in native memory; a step whose state embeds training rows is refused.
\code{n4m_role_pipeline_info()} a list with the input width \code{n_features},
the stored \code{feature_names} (or \code{NULL}), the \code{classes} of a
classifier pipeline (labels when fitted on labels, integer ids otherwise;
\code{NULL} for a regressor), the \code{label_names} table of a classifier
fitted on labels (index = class id + 1; unlike \code{classes} it keeps labels
whose rows a sample filter removed; \code{NULL} otherwise) and the \code{steps}
data frame.
\code{n4m_classes()} the classes of a classifier pipeline.
}
\details{
A recipe may also hold sample filters only (a retention recipe,
ABI 2.27): its fit keeps no state and it has no predict-time operation.
\code{n4m_role_pipeline_fit_keep_mask()} returns the training keep mask of
the fit, one logical per row of \code{X} (\code{TRUE} when every sample
filter kept the row); it is recorded at fit and refused for an imported
pipeline. Hosts map it to their own sample identifiers.

\code{n4m_role_pipeline_input_affine()} returns the fitted raw-input affine
map as a list with a coefficient matrix and an intercept vector. The native
pipeline refuses a recipe with a non-affine predictive step.
}
\description{
\code{n4m_role_pipeline()} builds a trained linear recipe of catalog
estimators: sample filters (training rows only), transformers and selectors,
then an optional regressor or classifier. The recipe is validated natively (role
order, final step, parameters). \code{n4m_estimator_fit()} fits every step
natively: \code{y} holds responses for a final regressor (a vector or a
matrix, one row per sample) or class labels for a final classifier; steps
that require \code{y} receive every response column (or the class ids),
sample filters drop training rows of every row-aligned input, and inputs
no step uses are refused. Column names of \code{X} are stored and checked
at every later call (a reordered, renamed or missing column is refused);
matrices without column names are positional. The fitted state is one N4ME
payload per stateful step: \code{n4m_role_pipeline_export()} refuses states
that embed training rows unless \code{allow_training_rows = TRUE}, and
\code{n4m_role_pipeline_import()} refuses states that contradict the recipe
(method, parameters, widths). The same states are read by the Python,
JS/WASM and Rust bindings.
}
