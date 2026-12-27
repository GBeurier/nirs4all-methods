# Persistent R worker of the catalog: each fixture through n4m and through the R SDK.
# catalog_host.py and sdk_runner.py write the requests.
library(n4m)
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "sdk_calls.R"))
encode <- function(x) as.character(jsonlite::toJSON(x, auto_unbox = TRUE, digits = I(17),
  null = "null", na = "string"))
decode <- function(x) jsonlite::fromJSON(x, simplifyVector = FALSE, bigint_as_char = TRUE)
mat <- function(x) do.call(rbind, lapply(x, unlist, use.names = FALSE))
flat <- function(x) as.vector(aperm(x, rev(seq_along(dim(x)))))
ridge <- "models.regularized.ridge"
background <- matrix(c(0,0,0,1,1,0,1,1), ncol=2, byrow=TRUE)
target <- c(0, 1, 2, 6)

numerical <- function(op, d) {
  x <- mat(d$x)
  y <- unlist(d$y)
  result <- switch(op$method_id,
    diagnostics.explain.linear_shap = linear_shap(x, matrix(c(2, -3)), c(.5,.5), 1, c(0,0)),
    diagnostics.explain.tree_shap = {
      tree <- lapply(op$ensemble, unlist)
      tree$value <- matrix(tree$value)
      tree$default_left <- as.logical(tree$default_left)
      tree_shap(x, tree)
    },
    diagnostics.explain.model_agnostic = {
      model <- n4m_estimator_fit(n4m_ridge(), background, target)
      model_agnostic_shap(x, background, function(batch) predict(model, batch),
                          n_permutations=5, max_batch_rows=7, seed=93)
    },
    diagnostics.preflight_qualification = {
      r <- preflight_nearest_neighbors(x, background, 2)
      r$indices <- flat(r$indices)
      r$reference_ids <- paste0("b", 0:3)
      r
    },
    model_selection.fanova = fanova(x, y, c(0,2), matrix(c(0,0,1,1), 2),
      background, target, num_trees=12, seed="9007199254740993"),
    model_selection.mixed_effects = mixed_effects(x, y,
      matrix(unlist(d$groups), ncol=2, byrow=TRUE), reml=op$reml))
  if (identical(result$state, "unavailable")) {
    stop(op$method_id, " unavailable in R n4m: ", result$reason, call. = FALSE)
  }
  if (op$method_id == "model_selection.fanova") {
    result$pair_effects <- matrix(flat(result$pair_effects), ncol=2, byrow=TRUE)
  }
  if (!is.null(result$attributions)) {
    result$n_groups <- dim(result$attributions)[2]
    result$attributions <- flat(result$attributions)
    if (!is.null(result$std_error)) result$std_error <- flat(result$std_error)
  }
  result
}

stack <- function(bases, d) {
  x <- mat(d$x)
  probe <- mat(d$probe)
  y <- unlist(d$y)
  held <- matrix(NA_real_, nrow(x), length(bases))
  full <- matrix(NA_real_, nrow(probe), length(bases))
  inner <- list()
  for (fold in 0:2) {
    valid <- (seq_len(nrow(x))-1L) %% 2L == fold
    fit <- !valid
    if (fold < 2) inner[[fold+1L]] <- list(train=d$train_ids[fit], validation=d$train_ids[valid])
    for (j in seq_along(bases)) {
      step <- bases[[j]]
      params <- lapply(step$params, function(v) if (!length(v)) numeric() else unlist(v))
      model <- n4m_estimator_fit(do.call(n4m_constructor(step$method_id), params),
        x[fit,,drop=FALSE], y[fit], fold_ids=unlist(d$fold_ids)[fit])
      if (fold < 2) held[valid,j] <- predict(model, x[valid,,drop=FALSE])
      else full[,j] <- predict(model, probe)
    }
  }
  model <- n4m_estimator_fit(n4m_ridge(alpha=.25, scale_x=TRUE), held, y)
  out <- list(sample_ids=d$sample_ids, values=as.matrix(predict(model, full)),
              inner=inner, base_oof=held, base_predictions=full)
  if (identical(d$sample_ids, d$train_ids))
    out$meta_training_predictions <- as.matrix(predict(model, held))
  out
}

direct <- function(d, request) {
  if (!is.null(request[["op"]])) return(numerical(request[["op"]], d))
  if (!is.null(request$bases)) return(stack(request$bases, d))
  x <- mat(d$x)
  probe <- mat(d$probe)
  aux <- lapply(d[intersect(names(d), c("labels","sample_weight","groups","feature_groups",
    "blocks","axis","fold_ids","external_parameter"))], unlist)
  if (!is.null(d$target_domain)) aux$X_target <- mat(d$target_domain)
  if (!is.null(d$draws)) aux$draws <- lapply(d$draws, unlist)
  for (i in seq_along(request$steps)) {
    step <- request$steps[[i]]
    role <- step$role
    y <- if (i > 1 || d$first_uses_y || role == "classifier")
      matrix(unlist(d$y), nrow=nrow(x), byrow=TRUE)
    params <- lapply(step$params, unlist)
    if (role == "augmenter" && !is.null(y)) params$return_lineage <- TRUE
    spec <- do.call(n4m_constructor(step$method_id), params)
    # Omitted values use the loaded manifest. An estimator of R without a preset is one of release 1.10.
    spec$params <- c(params, spec$params[setdiff(intersect("preset", names(spec$params)), names(params))])
    args <- c(list(spec, x, y), if (i == 1) aux)
    if (role == "procedure") {
      entries <- do.call(n4m_run_typed, args)
      return(unname(lapply(entries, function(e) {
        if (e$kind == "double_matrix") {
          e$rows <- nrow(e$value)
          e$cols <- ncol(e$value)
          if (!length(e$value)) e$value <- rep(list(list()), e$rows)
        }
        if (endsWith(e$kind, "_vector")) e$value <- as.list(e$value)
        e
      })))
    }
    if (role == "splitter") return(lapply(do.call(n4m_split, args), function(f)
      list(train_sample_ids=d$train_ids[f$train], validation_sample_ids=d$train_ids[f$test])))
    if (role == "augmenter") {
      a <- do.call(n4m_augment, args)
      if (is.matrix(a)) return(list(values=a))
      return(list(values=a$X, targets=as.matrix(a$Y),
        partner_indices=a$lineage$partner_indices-1, primary_weights=a$lineage$primary_weights))
    }
    model <- do.call(n4m_estimator_fit, args)
    if (role == "sample_filter")
      return(list(sample_ids=d$train_ids, keep=as.logical(n4m_sample_mask(model, x, y))))
    if (role %in% c("transformer","selector")) {
      x <- n4m_estimator_transform(model, x)
      probe <- n4m_estimator_transform(model, probe)
      out <- list(sample_ids=d$train_ids, values=x,
        validation=list(sample_ids=d$sample_ids, values=probe))
      if (role == "selector") out$feature_ids <- as.list(paste0("f", sort(n4m_selected_indices(model))-1))
    } else {
      out <- list(sample_ids=d$sample_ids, values=as.matrix(predict(model, probe)))
      if (role == "classifier" && !is.null(request$prediction_names)) {
        out$classes <- n4m_classes(model)
        out$probabilities <- predict(model, probe, type="prob")
      }
    }
  }
  out
}

run_case <- function(root) {
  request <- decode(paste(readLines(file.path(root,"request"), warn=FALSE), collapse=""))
  save <- function(name, value) writeLines(value, file.path(root,name))
  cold <- prob <- FALSE
  timed <- function(f) {
    start <- proc.time()[3]
    cell <- tryCatch({ f(); list(status="pass") },
                     error=function(e) list(status="fail",reason=conditionMessage(e)))
    cell$elapsed_ns <- unname(round((proc.time()[3]-start)*1e9))
    cell
  }
  cli <- timed(function() save("cli", encode(lapply(request$direct, direct, request=request))))
  sdk <- timed(function() {
    if (!is.null(request$numerical)) {
      text <- request$numerical
      if (request[["op"]]$method_id == "diagnostics.explain.model_agnostic") {
        fit <- nirs4all_command("role-fit", methods_library(),
          list(recipe=list(pipeline=list(paste0("n4m:",ridge))), sample_ids=paste0("b",0:3),
               x=background, y=matrix(target)))
        # The fitted model keeps its exact text, as the last member of the operation.
        text <- sub("\\}\\}$", "", text)
        text <- paste0(text, ",\"fitted\":", nirs4all_native_json(fit), "}}")
      }
      value <- nirs4all_command("numerical-procedure-run", methods_library(), text)
    } else if (!is.null(request$operation)) {
      s <- request$source
      matrix <- file.path(root, "matrix")
      writeBin(as.double(unlist(s$x)), matrix, size=8L, endian="little")
      value <- nirs4all_command("procedure-charts-run", c(list(matrix=matrix), methods_library(),
          methods_library_sha256=Sys.getenv("N4M_EXPECTED_LIBRARY_SHA256")),
        members(sample_ids=encode(s$sample_ids), cols=s$cols, package_id="\"package:r:catalog\"",
                operation=request$operation))
    } else {
      recipe <- if (is.null(request$stack)) request$pipeline else request$stack
      value <- run_recipe(request$dataset, recipe, request$operands, request$prediction_names)
      if (request$replay || !is.null(request$stack)) {
        data <- decode(request$dataset)$dataset
        x <- mat(data$sources[[1]]$array$values)
        if (length(value$blocks)) {
          fitted <- value$blocks[[3]]$fitted
          replay <- apply_role(fitted, x)
          if (!is.null(value$blocks[[1]]$probabilities)) {
            save("prob", nirs4all_native_json(apply_role(fitted, x, TRUE)))
            prob <<- TRUE
          }
        } else replay <- nirs4all_predict(value, x, unlist(data$sample_ids))
        if (!is.null(request$stack)) {
          affine <- nirs4all_command("stack-export-affine", methods_library(), nirs4all_native_json(value))
          bytes <- as.raw(unlist(affine$n4mm))
          compressed <- as.numeric(n4m_predict(n4m_model_import(bytes), x))
          graph <- unlist(replay$y_pred)
          stopifnot(length(compressed) == length(graph),
                    all(abs(compressed - graph) <= 1e-12 * (1 + abs(graph))))
        }
        save("cold", nirs4all_native_json(replay))
        cold <<- TRUE
      }
    }
    save("n4a", nirs4all_native_json(value))
  })
  cat("CATALOG ", encode(list(cli=cli,n4a=sdk,cold=cold,prob=prob)), "\n", sep="")
  flush(stdout())
}
input <- file("stdin","r")
repeat {
  root <- readLines(input, n=1L)
  if (!length(root)) break
  run_case(root)
}
