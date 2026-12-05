# Run one stock R package transform on the exact dataset of a Methods scope.
#
#   Rscript --vanilla r_external_transform.R direct DATASET.json PROFILE OUT.json
#       A fresh process that never loads nirs4all: call the package callable exactly as its documentation does
#       (SNV on each block; MSC fitted on the calibration rows, held-out rows through ref_spectrum) and write the
#       exact binary64 result.
#   Rscript --vanilla r_external_transform.R sdk DATASET.json PROFILE OUT.json
#       The public R SDK entry point: the R-native recipe of nirs4all_external_transform(PROFILE) is exported,
#       read back with nirs4all_r_pipeline_from_recipe(), fitted with nirs4all_fit() on the calibration rows and
#       applied to the held-out rows with nirs4all_predict() and nirs4all_preprocess(), with traced call counts of
#       the package callable. The same SDK then runs the equivalent n4m C++ role on the same rows. A refusal of the
#       SDK is recorded verbatim; nothing is retried or adapted.
#
#   Rscript --vanilla r_external_transform.R signature PROFILE OUT.json
#       The formal arguments of the stock callable: what options it can express at all.
#
# Inputs and outputs are binary64 values encoded as base64 little-endian bytes, so no decimal round trip enters
# a comparison. The profile table is closed: it names the package, callable and n4m role, never code.
args <- commandArgs(trailingOnly = TRUE)
mode <- args[[1L]]
if (identical(mode, "signature")) { dataset_path <- NA_character_; profile <- args[[2L]]; out_path <- args[[3L]]
} else { dataset_path <- args[[2L]]; profile <- args[[3L]]; out_path <- args[[4L]] }
if (file.exists(out_path)) stop(out_path, " exists")
sha_raw <- function(bytes) digest::digest(bytes, algo = "sha256", serialize = FALSE)
sha_file <- function(path) digest::digest(file = path, algo = "sha256")
f64 <- function(M) writeBin(as.double(t(M)), raw(), size = 8L, endian = "little")  # row-major
encode <- function(M) list(rows = nrow(M), cols = ncol(M), f64le_base64 = jsonlite::base64_enc(f64(M)),
                           raw_f64le_sha256 = sha_raw(f64(M)))
to_json <- function(x) jsonlite::toJSON(x, auto_unbox = TRUE, digits = I(17L), null = "null", pretty = FALSE)
strip <- function(M) { attributes(M) <- list(dim = dim(M)); M }
profiles <- list(
  prospectr.standardNormalVariate = list(callable = "standardNormalVariate", n4m = "nirs4all_snv(ddof = 1L)"),
  prospectr.msc = list(callable = "msc", n4m = "nirs4all_msc()"))
if (is.null(profiles[[profile]])) stop("unknown profile ", profile)
callable <- profiles[[profile]]$callable
if (identical(mode, "signature")) {
  fn <- getExportedValue("prospectr", callable)
  writeLines(to_json(list(mode = "signature", profile = profile, callable = callable,
                          formals = as.list(names(formals(fn))), prospectr = as.character(utils::packageVersion("prospectr")),
                          nirs4all_loaded = "nirs4all" %in% loadedNamespaces())), out_path, useBytes = TRUE)
  quit(status = 0L)
}
dataset <- jsonlite::read_json(dataset_path)
block <- function(b) {
  ids <- vapply(b$sample_ids, identity, "")
  X <- matrix(as.double(unlist(b$x)), nrow = length(ids), byrow = TRUE,
              dimnames = list(ids, sprintf("cm-1:%.17g", as.double(unlist(b$axis)))))
  list(ids = ids, X = X, axis = as.double(unlist(b$axis)), axis_unit = b$axis_unit,
       y = stats::setNames(seq_along(ids) - 1, ids))  # zero-based row index, like the other R host archives
}
fit <- block(dataset$fit); evaluate <- block(dataset$evaluate)
package_files <- function(package) {
  root <- find.package(package)
  files <- c("DESCRIPTION", file.path("R", paste0(package, c(".rdb", ".rdx"))),
             file.path("libs", paste0(package, ".so")))
  files <- files[file.exists(file.path(root, files))]
  description <- utils::packageDescription(package)
  list(package = package, version = as.character(utils::packageVersion(package)),
       repository = description$Repository, packaged = description$Packaged, built = description$Built,
       files = lapply(stats::setNames(files, files), function(f) sha_file(file.path(root, f))))
}
attempt <- function(expr) tryCatch(list(value = strip(as.matrix(expr))), error = function(e)
  list(error = conditionMessage(e)))
pack <- function(r) if (is.null(r$value)) list(error = r$error) else encode(r$value)
rversion <- paste(R.version$major, R.version$minor, sep = ".")

if (identical(mode, "direct")) {
  fn <- getExportedValue("prospectr", callable)
  if (identical(profile, "prospectr.msc")) {
    calibrated <- attempt(fn(fit$X))
    reference <- if (is.null(calibrated$value)) NULL else attr(fn(fit$X), "Reference spectrum:")
    held <- if (is.null(reference)) list(error = "no reference spectrum") else attempt(fn(evaluate$X, ref_spectrum = reference))
    result <- list(calibration = pack(calibrated), heldout = pack(held),
                   reference = if (is.null(reference)) NULL else encode(matrix(reference, 1L)))
  } else {
    result <- list(calibration = pack(attempt(fn(fit$X))), heldout = pack(attempt(fn(evaluate$X))), reference = NULL)
  }
  result <- c(list(mode = "direct", profile = profile, nirs4all_loaded = "nirs4all" %in% loadedNamespaces(),
                   dataset_sha256 = sha_file(dataset_path),
                   runtime = list(R = rversion, prospectr = package_files("prospectr"))), result)
  writeLines(to_json(result), out_path, useBytes = TRUE)
  quit(status = 0L)
}

suppressPackageStartupMessages(library(nirs4all))
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
invisible(n4m::n4m_git_revision())
entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
mapped <- unique(normalizePath(sub("^[^/]*", "", entries), mustWork = TRUE))
if (!nzchar(native_path) || !identical(mapped, normalizePath(native_path, mustWork = TRUE)))
  stop("The n4m R binding did not load exactly the requested Methods library.")

calls <- new.env()
count <- function(name) assign(name, get0(name, calls, ifnotfound = 0L) + 1L, envir = calls)
suppressMessages(trace(callable, where = asNamespace("prospectr"), print = FALSE,
                       tracer = bquote(.(count)(.(callable)))))
reset_calls <- function() for (n in ls(calls)) assign(n, 0L, envir = calls)
capture_learner <- function(seen) nirs4all_controller(
  fit = function(X, y) { seen$fit <- X; list() },
  predict = function(state, X) { seen$predict <- X; numeric(nrow(X)) },
  name = "qualification_capture_transformed_rows")
refusal <- function(expr) tryCatch({ force(expr); NULL }, error = conditionMessage)

pipeline <- nirs4all_pipeline(list(nirs4all_external_transform(profile)), nirs4all_pls(2L))
recipe_text <- as.character(nirs4all_export_pipeline(pipeline, format = "json", name = profile, scope = "r_native"))
rebuilt <- nirs4all_r_pipeline_from_recipe(recipe_text)
seen <- new.env()
observed <- nirs4all_pipeline(rebuilt$steps, capture_learner(seen))
reset_calls()
fitted <- NULL
fit_refusal <- refusal(fitted <- nirs4all_fit(observed, fit$X, fit$y))
fit_calls <- get0(callable, calls, ifnotfound = 0L)
predict_refusal <- NULL; predict_calls <- 0L; heldout <- NULL; preprocess_equal <- NA
if (is.null(fit_refusal)) {
  reset_calls()
  predict_refusal <- refusal(nirs4all_predict(fitted, evaluate$X))
  predict_calls <- get0(callable, calls, ifnotfound = 0L)
  if (is.null(predict_refusal)) {
    heldout <- seen$predict
    preprocess_equal <- identical(nirs4all_preprocess(fitted, evaluate$X), heldout)
  }
}
state <- if (is.null(fitted)) NULL else fitted$step_states[[1L]]
labels_kept <- function(M, block) !is.null(M) && identical(rownames(M), block$ids) && identical(colnames(M), colnames(block$X))
calibration_labels <- labels_kept(seen$fit, fit)
heldout_labels <- labels_kept(heldout, evaluate)

# The equivalent n4m C++ role through the same SDK, on the same rows.
n4m_step <- if (identical(profile, "prospectr.msc")) nirs4all_msc() else nirs4all_snv(ddof = 1L)
n4m_seen <- new.env()
n4m_fitted <- NULL
n4m_fit_refusal <- refusal(n4m_fitted <- nirs4all_fit(nirs4all_pipeline(list(n4m_step), capture_learner(n4m_seen)),
                                                     fit$X, fit$y))
n4m_heldout <- if (is.null(n4m_fitted)) NULL else tryCatch(nirs4all_preprocess(n4m_fitted, evaluate$X),
                                                             error = function(e) conditionMessage(e))
n4m_reference <- if (!is.null(n4m_fitted) && identical(profile, "prospectr.msc"))
  as.numeric(n4m_fitted$step_states[[1L]]) else NULL

so <- file.path(find.package("n4m"), "libs", "n4m.so")
sdk_root <- find.package("nirs4all")
result <- list(
  mode = "sdk", profile = profile, dataset_sha256 = sha_file(dataset_path), recipe_text = recipe_text,
  rebuilt_profile = rebuilt$steps[[1L]]$profile, fit_calls = fit_calls, predict_calls = predict_calls,
  fit_refusal = fit_refusal, predict_refusal = predict_refusal,
  calibration = if (is.null(seen$fit)) NULL else encode(strip(seen$fit)),
  heldout = if (is.null(heldout)) NULL else encode(strip(heldout)),
  preprocess_equals_predict_input = preprocess_equal,
  calibration_labels_preserved = calibration_labels, heldout_labels_preserved = heldout_labels,
  fitted_state = if (is.null(state)) NULL else state[c("profile", "package", "callable", "operation", "fit_scope",
                                                      "package_version", "n_features")],
  fitted_reference = if (is.null(state) || !identical(profile, "prospectr.msc")) NULL else
    encode(matrix(as.numeric(state$state), 1L)),
  n4m = list(step = profiles[[profile]]$n4m, fit_refusal = n4m_fit_refusal,
             calibration = if (is.null(n4m_seen$fit)) NULL else encode(strip(n4m_seen$fit)),
             heldout = if (is.null(n4m_heldout) || is.character(n4m_heldout)) NULL else encode(strip(n4m_heldout)),
             heldout_refusal = if (is.character(n4m_heldout)) n4m_heldout else NULL,
             reference = if (is.null(n4m_reference)) NULL else encode(matrix(n4m_reference, 1L))),
  runtime = list(R = rversion, sdk = "nirs4all-r", sdk_version = as.character(utils::packageVersion("nirs4all")),
                 sdk_path = sdk_root, sdk_rdb_sha256 = sha_file(file.path(sdk_root, "R", "nirs4all.rdb")),
                 sdk_rdx_sha256 = sha_file(file.path(sdk_root, "R", "nirs4all.rdx")),
                 external_package = package_files("prospectr"),
                 n4m_r_version = as.character(utils::packageVersion("n4m")), n4m_r_so_sha256 = sha_file(so),
                 library_revision = n4m::n4m_git_revision(), native_library = mapped,
                 native_library_sha256 = sha_file(mapped)))
writeLines(to_json(result), out_path, useBytes = TRUE)
