# Apply the public R SDK refit to an independent evaluation set.
library(nirs4all)
input <- file("stdin", "r")
repeat {
  root <- readLines(input, n=1L)
  if (!length(root)) break
  cell <- tryCatch({
    request <- jsonlite::fromJSON(file.path(root,"request"), simplifyVector=FALSE)
    x <- matrix(readBin(file.path(root,"probe"), "numeric", n=request$count, endian="little"),
                nrow=length(request$ids), byrow=TRUE)
    start <- proc.time()[["elapsed"]]
    model <- nirs4all_run_pipeline(request$dataset, request$pipeline, operands=request$operands,
                                     prediction_names=request$prediction_names)
    if (!is.null(model$blocks)) {
      refit <- model$blocks[[length(model$blocks)]]
      stopifnot(identical(unlist(refit$prediction_names), unlist(request$prediction_names)))
      replay <- nirs4all_role_operation(list(fitted=refit$fitted, x=x, probabilities=isTRUE(request$probabilities)), "apply")
    } else replay <- nirs4all_pipeline_predict(model, x, unlist(request$ids))
    ns <- (proc.time()[["elapsed"]] - start) * 1e9
    writeLines(attr(replay,"native_json"), file.path(root,"result"))
    list(status="pass", elapsed_ns=ns)
  }, error=function(e) list(status="fail",reason=conditionMessage(e)))
  cat("CATALOG ",jsonlite::toJSON(cell,auto_unbox=TRUE),"\n",sep="")
  flush(stdout())
}
