# LMMsolver on the animal model that the Python role received: the inverse of
# the whole pedigree, then the inverse of the relationship of the recorded
# animals alone. Variances of pens, animals and errors.
suppressPackageStartupMessages(library(LMMsolver))
stopifnot(packageVersion("LMMsolver") == "1.0.14.1")
d <- jsonlite::fromJSON(file("stdin"))$inputs
ids <- d$precisions$A[[1]]
v <- d$precisions$A[[2]]
P <- matrix(0, length(ids), length(ids), dimnames = list(ids, ids))
P[v[, 1:2] + 1] <- v[, 3]
P[v[, 2:1] + 1] <- v[, 3]
dat <- data.frame(y = d$y, x = d$data$x, pen = factor(d$data$pen))
seen <- ids[ids %in% d$data$animal]
fitted <- function(inverse) {
  dat$animal <- factor(d$data$animal, levels = rownames(inverse))
  fit <- LMMsolve(y ~ x, random = ~pen + animal, data = dat, tolerance = 1e-10,
                  ginverse = as.ginverse(list(animal = spam::as.spam(inverse)),
                                         levels = list(animal = rownames(inverse))))
  1 / fit$theta
}
Q <- solve(solve(P)[seen, seen])
cat(jsonlite::toJSON(list(whole = fitted(P), recorded = fitted((Q + t(Q)) / 2)),
                     digits = NA))
