# Apply the public R SDK refit to an independent evaluation set.
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "sdk_calls.R"))
input <- file("stdin", "r")
repeat {
  root <- readLines(input, n=1L)
  if (!length(root)) break
  cell <- tryCatch({
    request <- jsonlite::fromJSON(file.path(root,"request"), simplifyVector=FALSE)
    x <- matrix(readBin(file.path(root,"probe"), "numeric", n=request$count, endian="little"),
                nrow=length(request$ids), byrow=TRUE)
    start <- proc.time()[["elapsed"]]
    model <- run_recipe(request$dataset, request$pipeline, request$operands, request$prediction_names)
    if (length(model$blocks)) {
      refit <- model$blocks[[length(model$blocks)]]
      stopifnot(identical(unlist(refit$prediction_names), unlist(request$prediction_names)))
      replay <- apply_role(refit$fitted, x, isTRUE(request$probabilities))
    } else replay <- nirs4all_predict(model, x, unlist(request$ids))
    ns <- (proc.time()[["elapsed"]] - start) * 1e9
    writeLines(nirs4all_native_json(replay), file.path(root,"result"))
    list(status="pass", elapsed_ns=ns)
  }, error=function(e) list(status="fail",reason=conditionMessage(e)))
  cat("CATALOG ",jsonlite::toJSON(cell,auto_unbox=TRUE),"\n",sep="")
  flush(stdout())
}
