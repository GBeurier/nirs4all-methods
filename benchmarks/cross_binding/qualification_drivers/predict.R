suppressPackageStartupMessages(library(n4m))
suppressPackageStartupMessages(library(jsonlite))
request <- fromJSON(commandArgs(trailingOnly = TRUE)[1L])
algo <- if (request$method == "pls") "pls_simpls" else "pcr_svd"
values <- function(m) matrix(m$data, nrow = m$rows, ncol = m$cols, byrow = TRUE)
train <- values(request$x_train)
target <- values(request$y_train)
evaluate <- values(request$x_eval)
samples <- NULL
if (is.null(request$method_id)) {
  fit <- n4m_fit(train, target, algo, request$components, scale_x = FALSE, scale_y = FALSE)
  predicted <- n4m_predict(fit, evaluate)
} else {
  constructor <- getExportedValue("n4m", paste0("n4m_", request$method))
  samples <- numeric(request$repeats + 1L)
  for (i in seq_along(samples)) {
    start <- Sys.time()
    model <- constructor(n_components = request$components)
    fitted <- n4m_estimator_fit(model, train, target, blocks = request$blocks)
    predicted <- predict(fitted, evaluate)
    samples[i] <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
  }
}
response <- list(output = as.numeric(t(predicted)), rows = nrow(predicted), cols = ncol(predicted),
                 language_version = as.character(getRversion()), library_version = as.character(packageVersion("n4m")),
                 native_version = n4m_version())
if (!is.null(samples)) {
  response$endpoint_path <- getLoadedDLLs()[["n4m"]][["path"]]
  response$samples_ms <- samples
}
cat(toJSON(response, auto_unbox = TRUE, digits = 17))
