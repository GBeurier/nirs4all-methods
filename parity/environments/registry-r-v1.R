# Exact live registry reference versions for R 4.3.3.
stopifnot(getRversion() == "4.3.3")
versions <- c(survival = "3.8-3", softImpute = "1.4-3",
              pls = "2.8-5", OmicsPLS = "2.1.0", mdatools = "0.15.0",
              plsVarSel = "0.10.0", mboost = "2.9-11", chemometrics = "1.4.4",
              spls = "2.3-2", enpls = "6.1.1", carsAlgo = "0.5.0", plsRglm = "1.7.0",
              multiblock = "0.8.10", ade4 = "1.7-24", MBAnalysis = "2.1.1",
              prospectr = "0.2.8", quadprog = "1.5-8",
              twinning = "1.1", JICO = "0.1", kernlab = "0.9-33",
              sgPLS = "1.8.1")
bioc <- c(mixOmics = "6.26.0", ropls = "1.34.0")
requested <- commandArgs(trailingOnly = TRUE)
if (length(requested)) {
  unknown <- setdiff(requested, names(c(versions, bioc)))
  if (length(unknown)) stop("Unknown locked references: ", paste(unknown, collapse = ", "))
  versions <- versions[names(versions) %in% requested]
  bioc <- bioc[names(bioc) %in% requested]
}
# Keep resolution of transitive CRAN dependencies on a fixed snapshot. Some
# recommended packages and praznik have already dropped R 4.3 in that snapshot.
repos <- "https://packagemanager.posit.co/cran/2026-05-16"
options(repos = c(CRAN = repos))
has_version <- function(name, version) {
  installed <- suppressWarnings(packageDescription(name, fields = "Version"))
  !is.na(installed) && package_version(installed) == package_version(version)
}
if (!has_version("remotes", "2.5.0")) {
  tarball <- tempfile(fileext = ".tar.gz")
  urls <- paste0(repos, c("/src/contrib/", "/src/contrib/Archive/remotes/"),
                 "remotes_2.5.0.tar.gz")
  downloaded <- FALSE
  for (url in urls) {
    status <- tryCatch(utils::download.file(url, tarball, mode = "wb", quiet = TRUE),
                       error = function(error) 1L)
    if (status == 0L) {
      downloaded <- TRUE
      break
    }
  }
  if (!downloaded) stop("Could not retrieve remotes 2.5.0")
  install.packages(tarball, repos = NULL, type = "source")
  unlink(tarball)
}
stopifnot(has_version("remotes", "2.5.0"))
install_locked <- function(name, version) {
  if (!has_version(name, version)) {
    remotes::install_version(name, version = version, repos = repos,
                             dependencies = NA, upgrade = "never")
  }
}
required <- c(Matrix = "1.6-5", MASS = "7.3-60.0.1", mgcv = "1.9-3",
              Deriv = "4.2.0", praznik = "11.0.0", jsonlite = "2.0.0")
if (!length(requested)) required <- c(required, testthat = "3.3.2")
for (name in names(required)) install_locked(name, required[[name]])
if (length(bioc)) {
  install_locked("BiocManager", "1.30.27")
  required <- c(required, BiocManager = "1.30.27")
  missing_bioc <- names(bioc)[!mapply(has_version, names(bioc), bioc)]
  if (length(missing_bioc)) {
    BiocManager::install(missing_bioc, version = "3.18", ask = FALSE, update = FALSE)
  }
}
for (name in names(versions)) install_locked(name, versions[[name]])
locked <- c(required, versions, bioc)
bad <- names(locked)[!mapply(function(name, version) {
  has_version(name, version) && requireNamespace(name, quietly = TRUE)
}, names(locked), locked)]
if (length(bad)) {
  stop("Missing locked reference versions: ", paste(paste(bad, locked[bad]), collapse = ", "))
}
