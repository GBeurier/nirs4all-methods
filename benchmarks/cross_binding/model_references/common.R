# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Exchange protocol of the published-reference adapters: arrays travel as raw
# little-endian binary64 (column-major), so no decimal conversion enters a
# comparison. `in.json` carries the shapes and the parameters of the call.
read_job <- function(dir) {
  job <- jsonlite::fromJSON(file.path(dir, "in.json"), simplifyVector = FALSE)
  arrays <- list()
  for (name in names(job$shapes)) {
    shape <- as.integer(unlist(job$shapes[[name]]))
    values <- readBin(file.path(dir, paste0(name, ".f64")), "double",
                      n = prod(shape), size = 8L, endian = "little")
    arrays[[name]] <- if (length(shape) == 1L) values else array(values, dim = shape)
  }
  list(arrays = arrays, params = job$params, dir = dir)
}

write_result <- function(dir, outputs, versions = list()) {
  shapes <- list()
  for (name in names(outputs)) {
    value <- outputs[[name]]
    shape <- if (is.null(dim(value))) length(value) else dim(value)
    shapes[[name]] <- as.list(as.integer(shape))
    writeBin(as.double(value), file.path(dir, paste0("out_", name, ".f64")),
             size = 8L, endian = "little")
  }
  writeLines(jsonlite::toJSON(list(shapes = shapes, versions = versions),
                              auto_unbox = TRUE, null = "null"),
             file.path(dir, "out.json"))
}

package_versions <- function(...) {
  names <- c(...)
  out <- lapply(names, function(p) as.character(utils::packageVersion(p)))
  names(out) <- names
  out$R <- paste(R.version$major, R.version$minor, sep = ".")
  out
}
