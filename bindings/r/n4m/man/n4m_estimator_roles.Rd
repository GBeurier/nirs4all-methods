\name{n4m_estimator_roles}
\alias{n4m_estimator_roles}
\alias{n4m_estimator_query}
\alias{ainverse}
\alias{hinverse}
\alias{vpredict}
\alias{n4m_estimator_fit}
\alias{n4m_estimator_fit.n4m_estimator}
\alias{predict.n4m_regressor}
\alias{predict.n4m_classifier}
\alias{n4m_classes}
\alias{n4m_classes.n4m_classifier}
\alias{n4m_sample_mask}
\alias{n4m_sample_mask.n4m_sample_filter}
\alias{n4m_estimator_transform}
\alias{n4m_estimator_transform.n4m_transformer}
\alias{n4m_estimator_inverse_transform}
\alias{n4m_estimator_inverse_transform.n4m_transformer}
\alias{n4m_estimator_transform.n4m_selector}
\alias{n4m_selected_indices}
\alias{n4m_selected_indices.n4m_selector}
\alias{n4m_estimator_export}
\alias{n4m_contains_training_rows}
\alias{n4m_output_columns}
\alias{n4m_fit_result}
\alias{n4m_estimator_import}
\alias{print.n4m_method}
\title{Generic native estimator roles}
\usage{
n4m_estimator_fit(object, X = NULL, y = NULL, ...)

\method{n4m_estimator_fit}{n4m_estimator}(object, X = NULL, y = NULL, sample_weight = NULL,
  groups = NULL, feature_groups = NULL, blocks = NULL, axis = NULL,
  X_target = NULL, fold_ids = NULL, external_parameter = NULL, draws = NULL,
  factors = NULL, covariates = NULL, tables = NULL, kernels = NULL,
  precisions = NULL, ...)

n4m_estimator_query(object, operation, X = NULL, factors = NULL,
  covariates = NULL, tables = NULL, kernels = NULL, precisions = NULL, classify = NULL,
  formula = NULL, levels = NULL, sed = FALSE, vcov = FALSE)

vpredict(object, formula)

ainverse(pedigree, selfed = NULL, groups = 0L, mgs = FALSE, selfing = 0)

hinverse(ainv, G, weight = 0.05, align = TRUE, tau = 1, omega = 1)

\method{predict}{n4m_regressor}(object, newdata = NULL, ...)

\method{predict}{n4m_classifier}(object, newdata, type = c("class", "prob", "decision"), ...)

n4m_classes(object)

\method{n4m_classes}{n4m_classifier}(object)

n4m_sample_mask(object, X, y = NULL)

\method{n4m_sample_mask}{n4m_sample_filter}(object, X, y = NULL)

n4m_estimator_transform(object, X, ...)

\method{n4m_estimator_transform}{n4m_transformer}(object, X, ...)

\method{n4m_estimator_transform}{n4m_selector}(object, X, ...)

n4m_estimator_inverse_transform(object, X, ...)

\method{n4m_estimator_inverse_transform}{n4m_transformer}(object, X, ...)

n4m_selected_indices(object)

\method{n4m_selected_indices}{n4m_selector}(object)

n4m_estimator_export(object, allow_training_rows = FALSE)

n4m_contains_training_rows(object)

n4m_output_columns(object, n_columns)

n4m_fit_result(object)

n4m_estimator_import(bytes)

\method{print}{n4m_method}(x, ...)
}
\arguments{
\item{object}{An estimator from one of the generated constructors
(\code{\link{n4m_estimator_role_constructors}}).}
\item{X}{Numeric matrix (rows are samples).}
\item{y}{Numeric response vector (one value per row of \code{X}) or matrix
(one row per row of \code{X}) for regressors; class labels (factor, character
or numeric vector, one per row) for classifiers: integer labels are the class
ids (within int64), strings and other finite numbers become a label table;
missing (NA) and non-finite labels are refused. Nothing is recycled: another
length is an error.}
\item{sample_weight, groups, feature_groups, blocks, axis, X_target, fold_ids, external_parameter, draws}{
Optional fit inputs; each method declares which ones it requires and the
native core refuses the others. Per-row inputs have one entry per row of
\code{X}, \code{feature_groups} and \code{axis} one per column.
\code{external_parameter} (ABI 2.28) is one finite measured value per row
(the external d of EPO). EPO requires \code{y} in regression mode and uses
univariate \code{y} as d when \code{external_parameter} is absent. Groups
mode requires \code{groups} and can omit \code{y}. \code{draws} (ABI 2.29)
is a list of numeric vectors, one record per random call of a stochastic
method in call order, replayed instead of the method's own seeded draws; the
core refuses a record of the wrong length or domain, a missing record and an
unconsumed one.}
\item{n_columns}{Number of columns of the \code{X} that the step receives.}
\item{factors, covariates}{Named groups of labelled factors and numeric columns.}
\item{tables, kernels}{Named lists of labelled lookup and relationship matrices.}

\item{precisions}{Inverse relationships by their entries: a named list of lists with the ids and
a matrix with the columns row, column and value, counted from zero.}
\item{pedigree}{Data frame whose columns are the individual, its father and its mother, or its maternal grandsire with mgs.}

\item{selfed}{Selfed generations of each individual, \code{Inf} for a doubled haploid.}

\item{ainv}{Result of \code{ainverse()}.}

\item{G}{Genomic relationship of the genotyped individuals, with their names.}

\item{weight, align, tau, omega}{Options of \code{n4m_single_step()}.}

\item{mgs, selfing}{Options \code{maternal_grandsire} and \code{selfing} of \code{n4m_pedigree()}.}

\item{operation}{An operation declared in the manifest, such as predict, contrast or vpredict.}
\item{classify, levels}{Grid terms joined with a colon and an optional named list of subsets.}
\item{formula}{A variance function such as \code{h2 ~ V1/(V1 + V2)}.}
\item{sed, vcov}{Accepted for grid compatibility. Both matrices are returned for a classification.}
\item{newdata}{Numeric matrix of new samples.}
\item{type}{For classifiers: \code{"class"} (labels, a factor when the
estimator was fitted on a factor or character vector), \code{"prob"} (class
probabilities, for methods that define them) or \code{"decision"}
(method-defined class scores). Matrix columns are named by class.}
\item{allow_training_rows}{\code{n4m_estimator_export()} refuses a state that
embeds training rows (\code{n4m_contains_training_rows()}, e.g. kernel PLS,
GPR-PLS, LW-PLS) unless this is \code{TRUE}: sharing the export shares those
rows. \code{saveRDS()} keeps them, as a checkpoint of the in-process object.}
\item{bytes}{Raw vector produced by \code{n4m_estimator_export()}.}
\item{x}{An estimator.}
\item{...}{Unused.}
}
\value{
\code{n4m_estimator_fit()} returns the fitted estimator (a failed fit leaves
the object passed in unchanged); \code{predict()} and
\code{n4m_estimator_transform()} return numeric results (class labels for
\code{predict(type = "class")}); \code{n4m_classes()} the fitted classes; \code{n4m_sample_mask()} a logical
vector (\code{TRUE} keeps the row);
\code{n4m_estimator_export()} a raw vector; \code{n4m_contains_training_rows()}
a logical; \code{n4m_fit_result()} the named diagnostics of the last fit
(\code{NULL} when the method keeps none, including after import; for example
the converted axis of \code{n4m_axis_unit_conversion()});
\code{n4m_output_columns()} a list with \code{form} (\code{"exact"},
\code{"at_most"} when the data decide, or \code{"unknown"}) and \code{columns},
the number of columns of \code{X} after a step with these parameters. It fits
nothing, takes an estimator or a procedure, and stops for a number of columns on
which the fit would stop for the same reason, such as too many PLS components;
\code{n4m_estimator_import()} a fitted estimator.
}
\description{
Constructors such as \code{n4m_pls_regression()} or \code{n4m_cppls()} return
an unfitted estimator whose classes are its role interfaces:
\code{n4m_regressor} (\code{predict}), \code{n4m_classifier}
(\code{predict}, \code{n4m_classes}), \code{n4m_transformer}
(\code{n4m_estimator_transform}, and for the column scalers
\code{n4m_estimator_inverse_transform}, which returns the input of the
transform) and \code{n4m_selector}
(\code{n4m_estimator_transform}, which returns the selected columns in input
order, and \code{n4m_selected_indices}, 1-based in native selection order) and
\code{n4m_sample_filter} (\code{n4m_sample_mask}, a logical keep mask; filters
are train-only, filters on the target read \code{y}). The fitted state is kept as portable N4ME
bytes, so \code{saveRDS()}/\code{readRDS()} and the Python and JS/WASM
bindings reuse it without refitting.
}
