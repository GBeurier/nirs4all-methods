# Independent reference results. Run in the directory containing train and query.
options(digits = 17)
suppressPackageStartupMessages(library(caret))
train <- as.matrix(read.table("train"))
query <- as.matrix(read.table("query"))
y <- factor(train[,1], labels = c("A", "B", "C"))
for (kind in c("softmax", "Bayes")) {
  m <- caret::plsda(train[,-1], y, ncomp = 1, probMethod = kind, scale = FALSE)
  p <- predict(m, query, type = "prob")[,,1]
  write.table(p, kind, row.names = FALSE, col.names = FALSE)
}
scores <- as.matrix(read.table("scores"))
tab <- matrix(c(1,3,10,1),2)
blocks <- as.matrix(read.table("blocks"))
r <- colMeans(t(apply(blocks,1,rank)))
pairs <- combn(ncol(blocks),2)
z <- abs(r[pairs[1,]]-r[pairs[2,]])/sqrt(ncol(blocks)*(ncol(blocks)+1)/(6*nrow(blocks)))
writeLines(sprintf("%.17g",c(t.test(scores[,1], scores[,2], paired=TRUE)$p.value,
    mcnemar.test(tab)$p.value, mcnemar.test(tab,correct=FALSE)$p.value,
    friedman.test(blocks)$p.value, p.adjust(2*pnorm(-z),method="holm"))), "tests")
print(sapply(c("caret","klaR","pls","stats"),function(pkg) as.character(packageVersion(pkg))))
