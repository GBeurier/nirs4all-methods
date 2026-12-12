# Shared helpers of the published-reference drivers (sourced by each driver).
#
#   Rscript --vanilla DRIVER.R OPERATION WORKDIR
#
# WORKDIR holds request.json ({"params": {...}, "inputs": {name: [rows, cols]}}) and one raw little-endian binary64
# file per input, row-major (name.f64). The driver writes one name.f64 per output and response.json
# ({"outputs": {name: [rows, cols]}, "versions": {...}, "notes": {...}}). No decimal round trip enters a result.
args <- commandArgs(trailingOnly = TRUE)
operation <- args[[1L]]
workdir <- args[[2L]]
request <- jsonlite::read_json(file.path(workdir, "request.json"), simplifyVector = TRUE)
params <- request$params

read_input <- function(name) {
  shape <- as.integer(request$inputs[[name]])
  values <- readBin(file.path(workdir, paste0(name, ".f64")), what = "double", n = prod(shape), size = 8L, endian = "little")
  matrix(values, nrow = shape[[1L]], ncol = shape[[2L]], byrow = TRUE)
}

outputs <- list()
write_output <- function(name, value) {
  value <- as.matrix(value)
  attributes(value) <- list(dim = dim(value))
  writeBin(as.double(t(value)), file.path(workdir, paste0(name, ".f64")), size = 8L, endian = "little")
  outputs[[name]] <<- dim(value)
}

finish <- function(packages, notes = list()) {
  versions <- list(R = paste(R.version$major, R.version$minor, sep = "."))
  for (package in packages) versions[[package]] <- as.character(utils::packageVersion(package))
  response <- list(outputs = outputs, versions = versions, notes = notes)
  writeLines(jsonlite::toJSON(response, auto_unbox = TRUE, digits = NA), file.path(workdir, "response.json"))
}
