# Supported R 4.3.3 donor versions. Missing optional donors are reported
# by the registry sweep rather than silently replaced by alternate oracles.
versions <- c(pls = "2.8-5", OmicsPLS = "2.1.0", mdatools = "0.15.0",
              plsVarSel = "0.10.0", mboost = "2.9-11", chemometrics = "1.4.4",
              enpls = "6.1.1", softImpute = "1.4-3", plsRglm = "1.7.0",
              multiblock = "0.8.10", ade4 = "1.7-24", MBAnalysis = "2.1.1",
              prospectr = "0.2.8", survival = "3.8-3", quadprog = "1.5-8",
              twinning = "1.1")
repos <- "https://cloud.r-project.org"
install.packages(c("jsonlite", "remotes"), repos = repos)
for (name in names(versions)) {
  tryCatch({
    remotes::install_version(name, version = versions[[name]], repos = repos,
                             dependencies = NA, upgrade = "never")
    stopifnot(packageVersion(name) == package_version(versions[[name]]))
  }, error = function(error) message("REFERENCE_UNAVAILABLE ", name, ": ", conditionMessage(error)))
}
