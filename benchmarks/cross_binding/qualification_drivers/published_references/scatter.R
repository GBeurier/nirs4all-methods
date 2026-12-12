# Published scatter-correction references: prospectr SNV and MSC, pls MSC and the EMSC package.
#
# Operations (calibration rows `fit`, held-out rows `evaluate`; the reference spectrum is always the calibration mean):
#   snv_prospectr    prospectr::standardNormalVariate(evaluate)
#   msc_prospectr    prospectr::msc(evaluate, ref_spectrum = colMeans(fit))
#   msc_pls          pls::msc(evaluate, reference = colMeans(fit)), the corrected spectra of its "scaled" matrix
#   emsc_package     EMSC::EMSC(evaluate, model = EMSC::EMSC_model(fit, degree = params$degree))$corrected
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1L]])), "common.R"))

evaluate <- read_input("evaluate")
if (operation == "snv_prospectr") {
  write_output("corrected", prospectr::standardNormalVariate(evaluate))
  finish("prospectr")
} else if (operation == "msc_prospectr") {
  reference <- colMeans(read_input("fit"))
  write_output("corrected", prospectr::msc(evaluate, ref_spectrum = reference))
  finish("prospectr")
} else if (operation == "msc_pls") {
  reference <- colMeans(read_input("fit"))
  write_output("corrected", unclass(pls::msc(evaluate, reference)))
  finish("pls")
} else if (operation == "emsc_package") {
  model <- EMSC::EMSC_model(read_input("fit"), degree = params$degree)
  write_output("corrected", EMSC::EMSC(evaluate, model = model)$corrected)
  finish("EMSC")
} else {
  stop("unknown operation ", operation)
}
