# Compare the native parser with R. Optional second argument is pdftotext -layout
# output from the ASReml-R 4.2 reference manual. The manual stays local.
args <- commandArgs(trailingOnly = TRUE)
parse_all <- function(x) system2(args[1], "terms", input = x, stdout = TRUE)
set.seed(602)
term <- function(depth) {
  if (depth == 0L) return(sample(letters[1:6], 1))
  op <- sample(c("+", "-", "*", "/", ":", "%in%", "^"), 1)
  a <- term(depth - 1L)
  b <- if (op == "^") sample(2:3, 1) else term(depth - 1L)
  paste0("(", a, " ", op, " ", b, ")")
}
x <- replicate(600, paste("y ~", sample(c("0 +", "1 +", ""), 1), term(sample(1:3, 1))))
ref <- vapply(x, function(f) {
  tt <- terms(as.formula(f))
  paste(c(attr(tt, "intercept"), attr(tt, "term.labels")), collapse = " ")
}, "")
out <- parse_all(x)
bad <- which(ref != out)
cat(length(x), "R formulas,", length(bad), "differences\n")
if (length(bad)) print(head(data.frame(x, ref, out)[bad, ], 12), row.names = FALSE)
if (length(args) > 1L) {
  lines <- trimws(readLines(args[2], warn = FALSE))
  key <- "^(fixed|random|residual|sparse|effects|dense) *= *"
  extract <- function(i) {
    value <- sub(key, "", lines[i])
    depth <- function(x) nchar(gsub("[^(]", "", x)) - nchar(gsub("[^)]", "", x))
    while (depth(value) > 0L || grepl("[+:]$", value)) {
      i <- i + 1L
      value <- paste(value, lines[i])
    }
    sub(", *$", "", value)
  }
  formulas <- vapply(grep(paste0(key, ".*~"), lines), extract, "")
  formulas <- c(formulas, vapply(grep("^str[(]~", lines), extract, ""),
                "~ -1 + fac", "~vm(clonefv, nassau.grm)", "~id(units):us(trait)")
  parsed <- parse_all(formulas)
  later <- grepl("recognised, not available yet", parsed, fixed = TRUE)
  errors <- !later & !grepl("^[01]( |$)", parsed)
  cat(length(formulas), "manual formulas,", sum(later), "deferred,", sum(errors), "errors\n")
  if (any(errors)) print(unique(cbind(formulas, parsed)[errors, , drop = FALSE]))
  stopifnot(!any(errors), length(parsed) == length(formulas))
  # The native test driver prints the formal names of positional arguments.
  # Keep their values, interaction order and intercept when comparing with R.
  normalize <- function(s) gsub(",(source|singG|contr|l)=", ",", gsub(", +", ",", gsub(" *= *", "=", s)))
  normalize_labels <- function(s) {
    s <- gsub(" *[+] *", "+", normalize(s))
    gsub("[.]0+([,)])", "\\1", s)
  }
  expected <- vapply(formulas[!later], function(f) {
    if (grepl("^str", f)) f <- paste("~", f)
    tt <- terms(as.formula(f))
    paste(c(attr(tt, "intercept"), attr(tt, "term.labels")), collapse = " ")
  }, "")
  different <- which(normalize_labels(expected) != normalize_labels(parsed[!later]))
  cat(length(expected), "manual expansions,", length(different), "differences from R\n")
  if (length(different)) print(cbind(expected, parsed[!later])[different, , drop = FALSE])
  stopifnot(!length(different))
}
stopifnot(length(out) == length(x), !length(bad))
