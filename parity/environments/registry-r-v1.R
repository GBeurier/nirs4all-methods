# Exact live registry reference versions for R 4.3.3.
stopifnot(getRversion() == "4.3.3")
versions <- c(pls = "2.8-5", OmicsPLS = "2.1.0", mdatools = "0.15.0",
              plsVarSel = "0.10.0", mboost = "2.9-11", chemometrics = "1.4.4",
              enpls = "6.1.1", softImpute = "1.4-3", plsRglm = "1.7.0",
              multiblock = "0.8.10", ade4 = "1.7-24", MBAnalysis = "2.1.1",
              prospectr = "0.2.8", survival = "3.8-3", quadprog = "1.5-8",
              twinning = "1.1", JICO = "0.1", kernlab = "0.9-33",
              spls = "2.3-2", sgPLS = "1.8.1")
bioc <- c(mixOmics = "6.26.0", ropls = "1.34.0")
requested <- commandArgs(trailingOnly = TRUE)
if (length(requested)) {
  unknown <- setdiff(requested, names(c(versions, bioc)))
  if (length(unknown)) stop("Unknown locked references: ", paste(unknown, collapse = ", "))
  versions <- versions[names(versions) %in% requested]
  bioc <- bioc[names(bioc) %in% requested]
}
repos <- "https://cloud.r-project.org"
options(repos = c(CRAN = repos))
has_version <- function(name, version) {
  requireNamespace(name, quietly = TRUE) && packageVersion(name) == package_version(version)
}
tools <- c("jsonlite", "remotes")
missing <- tools[!vapply(tools, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) install.packages(missing, repos = repos)
if (length(bioc)) {
  if (!has_version("BiocManager", "1.30.27")) {
    remotes::install_version("BiocManager", "1.30.27", repos = repos, upgrade = "never")
  }
  missing_bioc <- names(bioc)[!mapply(has_version, names(bioc), bioc)]
  if (length(missing_bioc)) {
    BiocManager::install(missing_bioc, version = "3.18", ask = FALSE, update = FALSE)
  }
}
for (name in names(versions)) {
  if (!has_version(name, versions[[name]])) {
    remotes::install_version(name, version = versions[[name]], repos = repos,
                             dependencies = NA, upgrade = "never")
  }
}
locked <- c(versions, bioc)
bad <- names(locked)[!mapply(has_version, names(locked), locked)]
if (length(bad)) {
  stop("Missing locked reference versions: ", paste(paste(bad, locked[bad]), collapse = ", "))
}
