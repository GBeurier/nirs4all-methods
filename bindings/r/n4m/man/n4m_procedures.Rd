\name{n4m_procedures}
\alias{n4m_procedures}
\alias{n4m_split}
\alias{n4m_split.n4m_splitter}
\alias{n4m_augment}
\alias{n4m_augment.n4m_augmenter}
\alias{n4m_run}
\alias{n4m_run.n4m_procedure}
\alias{n4m_run_typed}
\alias{n4m_run_typed.n4m_procedure}
\title{Generic native procedures}
\usage{
n4m_split(object, X, y = NULL, groups = NULL, draws = NULL)

\method{n4m_split}{n4m_splitter}(object, X, y = NULL, groups = NULL, draws = NULL)

n4m_augment(object, X, y = NULL, axis = NULL, draws = NULL)

\method{n4m_augment}{n4m_augmenter}(object, X, y = NULL, axis = NULL, draws = NULL)

n4m_run(object, X = NULL, y = NULL, ...)

\method{n4m_run}{n4m_procedure}(object, X, y = NULL, ...)

n4m_run_typed(object, X = NULL, y = NULL, ...)

\method{n4m_run_typed}{n4m_procedure}(object, X, y = NULL, ...)
}
\arguments{
\item{object}{A procedure from one of the generated constructors
(\code{\link{n4m_estimator_role_constructors}}).}
\item{X}{Numeric matrix (rows are samples).}
\item{y}{Optional target vector or matrix, when the method uses it.}
\item{groups}{Optional sample groups for group-aware splitters.}
\item{axis}{Optional spectral axis for axis-dependent augmenters
(wavelengths in nm for the augmenters with nanometre constants).}
\item{draws}{Optional recorded random draws (methods declaring the
\code{draws} input): a list of numeric vectors, one record per random
call, replayed instead of the seeded stream.}
\item{...}{Further named inputs (\code{X_target}, \code{fold_ids}, ...).}
}
\value{
\code{n4m_split()} a list of folds, each \code{list(train, test)} of 1-based
row indices; \code{n4m_augment()} the augmented matrix, or \code{list(X, Y)}
for the augmenters that mix rows (mixup; \code{y} required, mixed with the
same draw and returned with its shape).
With \code{return_lineage = TRUE}, the list also contains
\code{lineage} with 1-based \code{partner_indices} and numeric
\code{primary_weights}.
\code{n4m_run()} returns a named list of the native outputs; int32
and int64 vectors are doubles (an int64 beyond 2^53 is rounded) and a
scalar is not told apart from a one-element vector.

\code{n4m_run_typed()} returns every native output in native order, as
a list of class \code{n4m_procedure_result} named by output. Each
element is \code{list(name, kind, value)}, where \code{kind} is the
native result kind and \code{value} keeps its type and shape:
\code{"double_matrix"}, a double matrix with the native rows and
columns (none included); \code{"scalar"}, one double without
\code{dim}; \code{"int_vector"}, an integer vector (an int32 minimum,
which is \code{NA_integer_} in R, is refused); \code{"int64_vector"},
the exact decimal text of each int64 (R has no int64 type; use
\code{bit64::as.integer64()} for arithmetic); \code{"string_vector"},
UTF-8 strings. Its parameters must have the R storage of their
native type, without coercion: integer or double numbers, one logical
for a boolean, one string for an enum.
Integer role inputs such as \code{labels} and \code{groups} also accept
a character vector of signed decimal integers for the full int64 range.
}
\description{
Constructors such as \code{n4m_kennard_stone()}, \code{n4m_gaussian_noise()}
or \code{n4m_regression_metrics()} return a procedure: a catalog method run
once, without fitted state. Its class is its role: \code{n4m_splitter}
(\code{n4m_split}), \code{n4m_augmenter} (\code{n4m_augment}, train-only) or
\code{n4m_procedure} (\code{n4m_run}). Parameters, seeds included, are native
and shared with the Python and JS/WASM bindings.
}
