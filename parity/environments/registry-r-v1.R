# Exact live registry reference versions for R 4.3.3.
stopifnot(getRversion() == "4.3.3")
versions <- c(survival = "3.8-3", softImpute = "1.4-3",
              pls = "2.8-5", OmicsPLS = "2.1.0", mdatools = "0.15.0",
              plsVarSel = "0.10.0", mboost = "2.9-11", chemometrics = "1.4.4",
              spls = "2.3-2", enpls = "6.1.1", carsAlgo = "0.5.0", plsRglm = "1.7.0",
              multiblock = "0.8.10", ade4 = "1.7-24", MBAnalysis = "2.1.1",
              baseline = "1.3-7", prospectr = "0.2.8", quadprog = "1.5-8",
              twinning = "1.1", JICO = "0.1", kernlab = "0.9-33",
              sgPLS = "1.8.1", rchemo = "0.1-4", bigPLSR = "0.7.2")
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
# Direct reference archives are identified by their upstream source bytes.
checksums <- c(
  pls = "8029018d4c8921fa4c7ec5081551afdcc55d53271d9920db828483b442a033cf",
  mboost = "9f37a50c7ff594b8332a31725ae144c48f50c1c9891d44b721cd37e895bfbc58",
  mdatools = "857e7f9d26b6067ff8571bfb1c6a582764065d75907b57949b91f7aa28d6cc4d",
  plsVarSel = "8c95657027132002404688732b03c1371fc9c161eed1c6866fb8467bd3ee23a5",
  spls = "16c045555fa0cc27b3cc29a2c72310dc24b6ab5b26953ea7706fa1d675051184",
  enpls = "fbfa918cb4fcb6b22efb61c5e84f40af66c0bdd0b39e14aabf38ecc6eeb2c14c",
  baseline = "cab4794e20656054a01bb30c8c67df5baffb81bd172a69a435d2cb36f748bcec",
  MBAnalysis = "65f7998d706a32860f1dced815ce0b1f7e151f67c68bc93c18edf38260a24a8f",
  rchemo = "f41446301d238cd15ebc6c6a7cebd0426df75e03b39c0546d7765ffde5ad4391",
  bigPLSR = "ca46e6fbe94a5384e02a46b1221461f4b3c48e1b836defba8b91efdd805a34c7",
  ropls = "fbdcde1abdf5169f549c645362c5f7fd2072a796f1913d320613ffab160b72cc"
)
verified_archive <- function(name, version) {
  file <- paste0(name, "_", version, ".tar.gz")
  path <- file.path(tempdir(), file)
  base <- if (name == "ropls") {
    "https://bioconductor.org/packages/3.18/bioc/src/contrib/"
  } else {
    paste0("https://cran.r-project.org/src/contrib/", c("", paste0("Archive/", name, "/")))
  }
  for (url in paste0(base, file)) {
    status <- system2("curl", c("-fsSL", "--retry", "3", url, "-o", shQuote(path)))
    if (status != 0L) next
    digest <- system2("sha256sum", shQuote(path), stdout = TRUE)
    if (!identical(substr(digest, 1, 64), checksums[[name]])) stop("Invalid archive: ", file)
    return(path)
  }
  stop("Cannot retrieve ", file)
}
install_locked <- function(name, version) {
  if (!has_version(name, version)) {
    if (name %in% names(checksums)) {
      remotes::install_local(verified_archive(name, version), repos = repos,
                             dependencies = NA, upgrade = "never", force = TRUE)
    } else {
      remotes::install_version(name, version = version, repos = repos,
                               dependencies = NA, upgrade = "never")
    }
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
  if ("ropls" %in% missing_bioc) {
    BiocManager::install(c("Biobase", "ggplot2", "plotly", "MultiAssayExperiment",
                           "MultiDataSet", "SummarizedExperiment"),
                         version = "3.18", ask = FALSE, update = FALSE)
    install.packages(verified_archive("ropls", bioc[["ropls"]]), repos = NULL, type = "source")
    missing_bioc <- setdiff(missing_bioc, "ropls")
  }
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
