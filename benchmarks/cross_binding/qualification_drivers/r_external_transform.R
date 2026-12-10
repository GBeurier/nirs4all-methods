# Run one stock R package transform on the exact dataset of a Methods scope.
#
#   Rscript --vanilla r_external_transform.R direct DATASET.json PROFILE OUT.json [PARAMS.json [PROTOCOL]]
#       A fresh process that never loads nirs4all: call the package callable exactly as its documentation does
#       (SNV on each block; MSC fitted on the calibration rows, held-out rows through ref_spectrum; Kubelka-Munk
#       forward as one whole-matrix call; Kubelka-Munk inverse as the Methods reference script, per value) and write
#       the exact binary64 result.
#   Rscript --vanilla r_external_transform.R sdk DATASET.json PROFILE OUT.json [PARAMS.json [PROTOCOL]]
#       The public R SDK entry point: the R-native recipe of nirs4all_external_transform(PROFILE) is exported,
#       read back with nirs4all_r_pipeline_from_recipe(), fitted with nirs4all_fit() on the calibration rows and
#       applied to the held-out rows with nirs4all_predict() and nirs4all_preprocess(), with traced call counts of
#       the package callables. The same SDK then runs the equivalent n4m C++ role on the same rows. A refusal of
#       the SDK is recorded verbatim; nothing is retried or adapted.
#   Rscript --vanilla r_external_transform.R signature PROFILE OUT.json
#       The formal arguments of the stock callable: what options it can express at all.
#
# PARAMS is the JSON of the Methods scope options ({"is_percent", "epsilon"} for the Kubelka-Munk forward,
# {"is_percent"} for its inverse); the prospectr profiles take none.
#
# PROTOCOL names what reaches the stock Kubelka-Munk forward. "epsilon-clip" (the default of a measurement) runs the
# named adapter `epsilon_clip` of km_epsilon_clip.R on each block first: it divides by the declared scale and clips the
# reflectance fraction to [epsilon, 1 - epsilon], the physical-domain precondition the n4m role declares, and the stock
# callable then receives the fraction. "raw-default" hands the stock callable the unclipped fraction, which is what its
# own documentation does; it is kept as an external behaviour variant. The inverse has one protocol, "stock-default".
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
  prospectr.standardNormalVariate = list(package = "prospectr", callable = "standardNormalVariate",
                                         n4m = "nirs4all_snv(ddof = 1L)"),
  prospectr.msc = list(package = "prospectr", callable = "msc", n4m = "nirs4all_msc()"),
  mdatools.prep.ref2km = list(package = "mdatools", callable = "prep.ref2km"),
  mdatools.prep.ref2km.uniroot_inverse = list(package = "mdatools", callable = "prep.ref2km"))
if (is.null(profiles[[profile]])) stop("unknown profile ", profile)
package <- profiles[[profile]]$package
callable <- profiles[[profile]]$callable
km_forward <- identical(profile, "mdatools.prep.ref2km")
km <- km_forward || identical(profile, "mdatools.prep.ref2km.uniroot_inverse")
protocol <- if (length(args) >= 6L) args[[6L]] else if (km_forward) "raw-default" else "stock-default"
if (!protocol %in% (if (km_forward) c("epsilon-clip", "raw-default") else "stock-default"))
  stop("unknown protocol ", protocol, " for ", profile)
clip <- identical(protocol, "epsilon-clip")
if (identical(mode, "signature")) {
  fn <- getExportedValue(package, callable)
  writeLines(to_json(list(mode = "signature", profile = profile, callable = callable,
                          formals = as.list(names(formals(fn))), package_version = as.character(utils::packageVersion(package)),
                          nirs4all_loaded = "nirs4all" %in% loadedNamespaces())), out_path, useBytes = TRUE)
  quit(status = 0L)
}
params <- if (length(args) >= 5L) jsonlite::fromJSON(args[[5L]], simplifyVector = TRUE) else list()
unit <- if (isTRUE(params$is_percent)) "percent" else "fraction"
scale <- if (identical(unit, "percent")) 100 else 1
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
# The body of a stock function, as the process sees it before anything is traced: the same text in both processes
# says the SDK called the function the direct process called.
function_sha <- function(pkg, name) sha_raw(charToRaw(paste(deparse(getExportedValue(pkg, name)), collapse = "\n")))

# Call counting on the stock functions of the Kubelka-Munk profiles (trace inserts a counter, bodies are unchanged).
km_calls <- new.env()
km_count <- function(name) assign(name, get0(name, km_calls, ifnotfound = 0L) + 1L, envir = km_calls)
km_reset <- function() { km_calls$prep.ref2km <- 0L; km_calls$uniroot <- 0L }
km_now <- function() list(prep.ref2km = get0("prep.ref2km", km_calls, ifnotfound = 0L),
                          uniroot = get0("uniroot", km_calls, ifnotfound = 0L))
km_trace <- function() invisible(suppressMessages({
  trace("prep.ref2km", where = asNamespace("mdatools"), print = FALSE, tracer = bquote(.(km_count)("prep.ref2km")))
  trace("uniroot", where = asNamespace("stats"), print = FALSE, tracer = bquote(.(km_count)("uniroot")))
}))
km_functions <- if (km) list(prep.ref2km = function_sha("mdatools", "prep.ref2km"),
                             uniroot = function_sha("stats", "uniroot")) else NULL
# What reaches the stock callable. With the adapter it is the clipped reflectance fraction (scale 1); without it, the
# declared unit and scale, as the stock call documents. The n4m role always receives the raw rows and the epsilon option.
stock_scale <- if (clip) 1 else scale
stock_unit <- if (clip) "fraction" else unit
adapter <- NULL
fit$input <- fit$X; evaluate$input <- evaluate$X
if (clip) {
  adapter_file <- file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1L]])),
                            "km_epsilon_clip.R")
  source(adapter_file, local = FALSE)
  epsilon <- as.numeric(params$epsilon)
  adapted <- list(calibration = epsilon_clip(fit$X, scale, epsilon), heldout = epsilon_clip(evaluate$X, scale, epsilon))
  block_record <- function(a) list(elements = length(a$mask), below = a$below, above = a$above,
                                   mask_sha256 = sha_raw(as.raw(as.integer(t(a$mask)))),
                                   input_f64le_sha256 = sha_raw(f64(a$value)))
  adapter <- list(name = "epsilon_clip", file_sha256 = sha_file(adapter_file),
                  function_sha256 = sha_raw(charToRaw(paste(deparse(epsilon_clip), collapse = "\n"))),
                  scale = scale, epsilon = epsilon, lower = epsilon, upper = 1 - epsilon,
                  calibration = block_record(adapted$calibration), heldout = block_record(adapted$heldout))
  fit$input <- adapted$calibration$value; evaluate$input <- adapted$heldout$value
}
km_counted <- function(expr) {
  km_reset()
  value <- attempt(expr)
  c(if (is.null(value$value)) list(error = value$error) else encode(value$value), list(calls = km_now()))
}
# The Methods reference script of the live reference campaign, verbatim in what it computes.
km_one <- function(x) as.numeric(mdatools::prep.ref2km(matrix(x, 1, 1)))
km_inverse_one <- function(f) {
  if (f == 0) return(1)
  stats::uniroot(function(r) km_one(r) - f, c(.Machine$double.xmin ^ 0.5, 1), tol = 1e-16)$root
}
km_methods_script <- function(X) if (km_forward) matrix(vapply(X / stock_scale, km_one, 0.0), nrow(X)) else
  matrix(vapply(X, km_inverse_one, 0.0), nrow(X)) * scale
km_n4m_step <- if (km_forward) sprintf("n4m::n4m_kubelka_munk(is_percent = %s, epsilon = %.17g)",
                                       toupper(isTRUE(params$is_percent)), as.numeric(params$epsilon)) else
  sprintf("n4m::n4m_from_kubelka_munk(is_percent = %s)", toupper(isTRUE(params$is_percent)))
km_n4m <- function(X) {
  estimator <- if (km_forward) n4m::n4m_kubelka_munk(is_percent = isTRUE(params$is_percent), epsilon = as.numeric(params$epsilon)) else
    n4m::n4m_from_kubelka_munk(is_percent = isTRUE(params$is_percent))
  tryCatch(strip(n4m::n4m_estimator_transform(n4m::n4m_estimator_fit(estimator, unname(X)), unname(X))),
           error = function(e) conditionMessage(e))
}
km_n4m_pack <- function(M) if (is.character(M)) list(refusal = M) else encode(M)

if (identical(mode, "direct") && km) {
  km_trace()
  # The forward is the documented call, mdatools::prep.ref2km on the whole matrix; the inverse has no documented
  # call, so it is the Methods reference script. The script is also run for the forward, to show the two agree.
  documented <- function(X) mdatools::prep.ref2km(X / stock_scale)
  started <- microbenchmark::get_nanotime()
  script <- list(calibration = km_counted(km_methods_script(fit$input)), heldout = km_counted(km_methods_script(evaluate$input)))
  if (km_forward) started <- microbenchmark::get_nanotime()
  primary <- if (km_forward) list(calibration = km_counted(documented(fit$input)), heldout = km_counted(documented(evaluate$input))) else script
  elapsed_ms <- (microbenchmark::get_nanotime() - started) / 1e6
  result <- list(mode = "direct", profile = profile, params = params, protocol = protocol, adapter = adapter,
                 nirs4all_loaded = "nirs4all" %in% loadedNamespaces(),
                 dataset_sha256 = sha_file(dataset_path), callable_sha256 = km_functions,
                 call = if (km_forward && clip) "mdatools::prep.ref2km(epsilon_clip(X, scale, epsilon)$value)" else if (km_forward)
                   paste0("mdatools::prep.ref2km(X", if (identical(unit, "percent")) " / 100", ")") else
                   "Methods R_KM_SCRIPT: stats::uniroot per value over mdatools::prep.ref2km, root * scale",
                 calibration = primary$calibration, heldout = primary$heldout, methods_script = script,
                 elapsed_ms = elapsed_ms,
                 runtime = list(R = rversion, stats = as.character(utils::packageVersion("stats")),
                                mdatools = package_files("mdatools")))
  writeLines(to_json(result), out_path, useBytes = TRUE)
  quit(status = 0L)
}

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
if (km) km_trace() else
  suppressMessages(trace(callable, where = asNamespace("prospectr"), print = FALSE,
                         tracer = bquote(.(count)(.(callable)))))
reset_calls <- function() if (km) km_reset() else for (n in ls(calls)) assign(n, 0L, envir = calls)
calls_of <- function() if (km) km_now() else get0(callable, calls, ifnotfound = 0L)
capture_learner <- function(seen) nirs4all_controller(
  fit = function(X, y) { seen$fit <- X; list() },
  predict = function(state, X) { seen$predict <- X; numeric(nrow(X)) },
  name = "qualification_capture_transformed_rows")
refusal <- function(expr) tryCatch({ force(expr); NULL }, error = conditionMessage)

step <- if (km) nirs4all_external_transform(profile, reflectance_unit = stock_unit) else nirs4all_external_transform(profile)
pipeline <- nirs4all_pipeline(list(step), nirs4all_pls(2L))
recipe_text <- as.character(nirs4all_export_pipeline(pipeline, format = "json", name = profile, scope = "r_native"))
recipe_path <- paste0(out_path, ".pipeline.json")
writeChar(recipe_text, recipe_path, eos = NULL, useBytes = TRUE)
started <- microbenchmark::get_nanotime()
rebuilt <- nirs4all_r_pipeline_from_recipe(recipe_path)
seen <- new.env()
observed <- nirs4all_pipeline(rebuilt$steps, capture_learner(seen))
reset_calls()
fitted <- NULL
fit_refusal <- refusal(fitted <- nirs4all_fit(observed, fit$input, fit$y))
fit_calls <- calls_of()
predict_refusal <- NULL; predict_calls <- if (km) list(prep.ref2km = 0L, uniroot = 0L) else 0L; heldout <- NULL; preprocess_equal <- NA
if (is.null(fit_refusal)) {
  reset_calls()
  predict_refusal <- refusal(nirs4all_predict(fitted, evaluate$input))
  predict_calls <- calls_of()
  if (is.null(predict_refusal)) {
    heldout <- seen$predict
    preprocess_equal <- identical(nirs4all_preprocess(fitted, evaluate$input), heldout)
  }
}
elapsed_ms <- (microbenchmark::get_nanotime() - started) / 1e6
state <- if (is.null(fitted)) NULL else fitted$step_states[[1L]]
labels_kept <- function(M, block) !is.null(M) && identical(rownames(M), block$ids) && identical(colnames(M), colnames(block$X))
calibration_labels <- labels_kept(seen$fit, fit)
heldout_labels <- labels_kept(heldout, evaluate)

# The equivalent n4m C++ role through the same SDK, on the same rows.
if (km) {
  n4m_result <- list(step = km_n4m_step, calibration = km_n4m_pack(km_n4m(fit$X)), heldout = km_n4m_pack(km_n4m(evaluate$X)))
} else {
  n4m_step <- if (identical(profile, "prospectr.msc")) nirs4all_msc() else nirs4all_snv(ddof = 1L)
  n4m_seen <- new.env()
  n4m_fitted <- NULL
  n4m_fit_refusal <- refusal(n4m_fitted <- nirs4all_fit(nirs4all_pipeline(list(n4m_step), capture_learner(n4m_seen)),
                                                       fit$X, fit$y))
  n4m_heldout <- if (is.null(n4m_fitted)) NULL else tryCatch(nirs4all_preprocess(n4m_fitted, evaluate$X),
                                                               error = function(e) conditionMessage(e))
  n4m_reference <- if (!is.null(n4m_fitted) && identical(profile, "prospectr.msc"))
    as.numeric(n4m_fitted$step_states[[1L]]) else NULL
  n4m_result <- list(step = profiles[[profile]]$n4m, fit_refusal = n4m_fit_refusal,
             calibration = if (is.null(n4m_seen$fit)) NULL else encode(strip(n4m_seen$fit)),
             heldout = if (is.null(n4m_heldout) || is.character(n4m_heldout)) NULL else encode(strip(n4m_heldout)),
             heldout_refusal = if (is.character(n4m_heldout)) n4m_heldout else NULL,
             reference = if (is.null(n4m_reference)) NULL else encode(matrix(n4m_reference, 1L)))
}

so <- file.path(find.package("n4m"), "libs", "n4m.so")
sdk_root <- find.package("nirs4all")
state_fields <- c("profile", "package", "callable", "operation", "fit_scope", "package_version", "n_features",
                  "params", "solver", "package_versions")
result <- list(
  mode = "sdk", profile = profile, params = params, protocol = protocol, adapter = adapter,
  dataset_sha256 = sha_file(dataset_path), recipe_text = recipe_text,
  recipe_sha256 = sha_file(recipe_path), elapsed_ms = elapsed_ms,
  rebuilt_profile = rebuilt$steps[[1L]]$profile, rebuilt_params = if (km) rebuilt$steps[[1L]]$params else NULL,
  callable_sha256 = km_functions, fit_calls = fit_calls, predict_calls = predict_calls,
  fit_refusal = fit_refusal, predict_refusal = predict_refusal,
  calibration = if (is.null(seen$fit)) NULL else encode(strip(seen$fit)),
  heldout = if (is.null(heldout)) NULL else encode(strip(heldout)),
  preprocess_equals_predict_input = preprocess_equal,
  calibration_labels_preserved = calibration_labels, heldout_labels_preserved = heldout_labels,
  fitted_state = if (is.null(state)) NULL else state[intersect(state_fields, names(state))],
  fitted_reference = if (is.null(state) || !identical(profile, "prospectr.msc")) NULL else
    encode(matrix(as.numeric(state$state), 1L)),
  n4m = n4m_result,
  runtime = list(R = rversion, sdk = "nirs4all-r", sdk_version = as.character(utils::packageVersion("nirs4all")),
                 sdk_path = sdk_root, sdk_rdb_sha256 = sha_file(file.path(sdk_root, "R", "nirs4all.rdb")),
                 sdk_rdx_sha256 = sha_file(file.path(sdk_root, "R", "nirs4all.rdx")),
                 stats = as.character(utils::packageVersion("stats")),
                 external_package = package_files(package),
                 n4m_r_version = as.character(utils::packageVersion("n4m")), n4m_r_so_sha256 = sha_file(so),
                 library_revision = n4m::n4m_git_revision(), native_library = mapped,
                 native_library_sha256 = sha_file(mapped)))
writeLines(to_json(result), out_path, useBytes = TRUE)
