suppressPackageStartupMessages(library(n4m))
suppressPackageStartupMessages(library(jsonlite))
request <- fromJSON(commandArgs(trailingOnly = TRUE)[1L])
algo <- if (request$method == "pls") "pls_simpls" else "pcr_svd"
values <- function(m) matrix(m$data, nrow = m$rows, ncol = m$cols, byrow = TRUE)
train <- values(request$x_train)
target <- values(request$y_train)
evaluate <- values(request$x_eval)
fit <- n4m_fit(train, target, algo, request$components, scale_x = FALSE, scale_y = FALSE)
predicted <- n4m_predict(fit, evaluate)
# proc.time() resolution can exceed a full run on tiny inputs. Emit no timing.
cat(toJSON(list(output = as.numeric(t(predicted)), rows = nrow(predicted), cols = ncol(predicted),
                language_version = as.character(getRversion()), library_version = as.character(packageVersion("n4m")),
                native_version = n4m_version()), auto_unbox = TRUE, digits = 17))
