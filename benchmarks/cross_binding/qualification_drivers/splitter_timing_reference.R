# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Resident stock splitters. JSON I/O and input decoding stay outside the clock.

send <- function(value) {
  cat(jsonlite::toJSON(value, auto_unbox = TRUE, digits = 17), "\n", sep = "")
  flush(stdout())
}

now <- microbenchmark::get_nanotime
ken_stone <- prospectr::kenStone
twin <- twinning::twin
forced_gc_ms <- 0
# Keep the package's full garbage collection and report its share of the duration.
environment(ken_stone) <- list2env(list(gc = function(...) {
  started <- now()
  on.exit(forced_gc_ms <<- forced_gc_ms + (now() - started) / 1e6)
  base::gc(...)
}), parent = environment(ken_stone))

send(list(identity = list(
  R = as.character(getRversion()),
  prospectr = as.character(utils::packageVersion("prospectr")),
  twinning = as.character(utils::packageVersion("twinning")),
  microbenchmark = as.character(utils::packageVersion("microbenchmark"))
)))

input <- file("stdin", open = "r")
repeat {
  line <- readLines(input, n = 1L)
  if (!length(line)) break
  request <- jsonlite::fromJSON(line)
  if (request$op == "prepare") {
    X <- request$X
    prepare_hash <- digest::digest(writeBin(as.double(t(X)), raw(), size = 8L,
      endian = "little"), algo = "sha256", serialize = FALSE)
    send(list(input_sha256 = prepare_hash))
  } else {
    duration <- 0
    forced_gc_ms <- 0
    parameters <- request$params
    for (call in seq_len(request$repetitions)) {
      started <- now()
      if (request$method == "kennard_stone") {
        count <- parameters$n_train
        if (is.null(count)) count <- nrow(X) - ceiling(nrow(X) * parameters$test_size)
        split <- ken_stone(X, k = count, metric = "euclid", .center = FALSE, .scale = FALSE)
        train <- split$model
        train[1:2] <- sort(train[1:2])
        validation <- split$test
      } else {
        validation <- twin(X, r = as.integer(1 / parameters$test_size), u1 = request$starts[call])
        train <- setdiff(seq_len(nrow(X)), validation)
      }
      fold <- list(train - 1L, validation - 1L)
      duration <- duration + (now() - started) / 1e6
    }
    send(list(folds = list(lapply(fold, I)), operator_ms = duration,
      forced_gc_ms = forced_gc_ms, operator_calls = request$repetitions))
  }
}
close(input)
