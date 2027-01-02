# Exact live registry reference versions for R 4.3.3.
stopifnot(getRversion() == "4.3.3")
versions <- c(survival = "3.8-3", softImpute = "1.4-3",
              pls = "2.8-5", OmicsPLS = "2.1.0", mdatools = "0.15.0",
              plsVarSel = "0.10.0", mboost = "2.9-11", chemometrics = "1.4.4",
              spls = "2.3-2", enpls = "6.1.1", carsAlgo = "0.5.0", plsRglm = "1.7.0",
              multiblock = "0.8.10", ade4 = "1.7-24", MBAnalysis = "2.1.1",
              baseline = "1.3-7", prospectr = "0.2.8", quadprog = "1.5-8",
              twinning = "1.1", JICO = "0.1", kernlab = "0.9-33",
              sgPLS = "1.8.1", rchemo = "0.1-4", bigPLSR = "0.7.2",
              yardstick = "1.5.0", caret = "6.0-94", klaR = "1.7-4")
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
  yardstick = "95ae54b1e94b9172369b447d072cfa8874b2f3d148f9f63a998c4ebdb53fe125",
  caret = "2715e83ca260bb739cd926a55b0d2da1e3f6308b17b56862466e738d930d29a8",
  klaR = "3488b3118960234bb17dbd8936be0599f769cb86dc3c324786fd397880307f0e",
  ropls = "fbdcde1abdf5169f549c645362c5f7fd2072a796f1913d320613ffab160b72cc"
)
# Direct references for the historical family profiles. The short PR job
# supplies an explicit package list and keeps its existing environment.
if (!length(requested)) {
  versions <- c(nleqslv = "3.3.7", versions,
                gsl = "2.1-8",
                MatrixModels = "0.5-3",
                robustbase = "0.99-7",
                lme4 = "2.0-1",
                energy = "1.7-12",
                dbscan = "1.3.0",
                FactoMineR = "2.14",
                OTclust = "1.0.6",
                VCA = "1.5.2",
                agricolae = "1.3-7",
                plsdof = "0.5-0",
                # survAUC imports rms. The snapshot's rms requires a newer R.
                rms = "6.7-1",
                plsRcox = "1.8.2",
                pracma = "2.4.6",
                signal = "1.8-1",
                ptw = "1.9-17",
                dtw = "1.23-3",
                lwpls = "0.3.0",
                EMSC = "0.9.4",
                specProc = "0.9.0",
                modelskill = "0.1.1",
                permute = "0.9-10",
                vegan = "2.7-3",
                microbenchmark = "1.5.0",
                pcaPP = "2.0-5",
                valmetrics = "1.0.0",
                zigg = "0.0.2",
                RcppParallel = "6.2.1",
                Rfast = "2.1.5.2")
  checksums <- c(checksums,
    JICO = "808f64d201064eba34ca468fa12fbfe828969e9bc4f293424e361ca039091fe1",
    nleqslv = "6f29ad65049338006a52e457dbbeba529813b6dd952c4d774ef8b9c42193ef75",
    gsl = "f33609bf485abd190e65ff5d0fdab438b759294c47b921d983d89d6f053a2d95",
    MatrixModels = "c2db5406c6b0b9d348b44eea215a39c64fc087099fea1342a04d50326577f20f",
    robustbase = "9f5d19d1bcace8c9edc3c96fa5b9a7fdff7566528d0b68422ca6a92e7c588cfd",
    lme4 = "a34b75c1ef05d7c023d9d86c9d644381a4098de5b3008f9256b89b3a380917a4",
    energy = "ac2224befa4c6ab62f99816ff670b1ee35288cabb7db362257e9af21c87e6f72",
    dbscan = "aa6d949390fecb6aea231683c50318d7e48f15306888ad2afb156d25f0775808",
    FactoMineR = "fd6f934e9dd1e80a4b094cdeba12a1bb305357a742e9241b1a87dfe4e455c168",
    OTclust = "fac30a8863d7cdc1f91433c44365816880df0b01f0497f5ac4328eebc44fc000",
    VCA = "4ca927ae668d1902d79db47f71f4e43208b7f14179a9e84bd8aba370beaabfc6",
    agricolae = "c5ade90ee23299de1d20e93406d9f4cb39bd92c51094e29306ec74baa1b34a7d",
    plsdof = "7ec1d0d621ed5abcddd4037dd6bc50549f3e205a54cace6b497b22a2ad0d46d6",
    rms = "1f836c12973b39c42230005767e94b075fb6767e6b8c9714476de9fe515a3da5",
    plsRcox = "87b22d8aa58077841ec9906862ee50696b19058d2e64ac7b41d7f4925014cfba",
    pracma = "1857b831ec7da6eb651574ccdb12e1baef4c7150cbdc6380cf9fd70e60ae4552",
    signal = "a322bc13c2d3ff43a7f24970e52277d3d8ebc47fdaa9f63e210ed53655e1eeb0",
    ptw = "3c5ff31b3d5e9a752fe632b7db00ac820a70b36dd52c1a96e502f34c0a8c5558",
    dtw = "7e0e725b2897ffc623f3ad296619edf17877462f3d7ca8f9b5168ae6d834e786",
    lwpls = "08b3d67289c1b8149884a7337a06d1e889dd07b4812f70036dafa0a74a2d2d4e",
    EMSC = "3d4ee6b7e4c1ceebcb9065f2ce99131702de15da071c53a8d7f70c6f1a3a84e1",
    specProc = "4d3b4889a33d0ae134886729cefc73f049d39a15048ebf3a153968280deb23a2",
    modelskill = "04b8fc73f36b6b3f9d936237a62c3d8660910328bd9d0bc57defa47a10f69eb9",
    permute = "dc182b20d2f0dcafbe0384640b949b9d70faee4cbd20bf88ab55de811b105104",
    vegan = "1fcc1f74e8f38bfb25e11a3ac68853147872043a8d4f52cd22a907a5d1120772",
    microbenchmark = "3d1e92a9206811ad128b28795d20a0d31da5f0c29ea7f1caaf1194ed3e49765f",
    pcaPP = "674faed967016a19f9d927506d6b3f4fc7ff2b2ab5679b2368429ee2c61b7c10",
    valmetrics = "a7e8aa295611da2d8b719ded74464c5f44891abb494bdf7a56b8baed9aa4aab9",
    zigg = "6ca47cc54af5b4decd80fbe420952c05c6aa7d3ddba9f489b8cccb2655082cec",
    RcppParallel = "6d076439020f64f502552ae924e93f62b6fefd2bb5c193987751dc7a48826ebc",
    Rfast = "d2032ce3565b6e1e63b8d3ea66d3b4e92fcafd7db46a0e28ff93d60b87dc1697")
}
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

# The published diagnostics use caret 7 and mdatools 0.16 in a separate library.
if (!length(requested) && nzchar(Sys.getenv("CAMPAIGN_R_MDAT016_LIBS"))) {
  target <- Sys.getenv("CAMPAIGN_R_MDAT016_LIBS")
  dir.create(target, recursive = TRUE, showWarnings = FALSE)
  checksums[["mdatools"]] <- "f3f308fcb70b2e8d90e32d3124001670c297ae598875c9492acb609d43f44991"
  install.packages(verified_archive("mdatools", "0.16.0"), lib = target,
                   repos = NULL, type = "source")
  checksums[["caret"]] <- "d1ea51a8ce1948718b424bacda84428bd397d8b7869310a96311553d329a815c"
  install.packages(verified_archive("caret", "7.0-1"), lib = target,
                   repos = NULL, type = "source")
  stopifnot(packageVersion("mdatools", lib.loc = target) == "0.16.0",
            packageVersion("caret", lib.loc = target) == "7.0-1",
            has_version("caret", "6.0-94"))
}
