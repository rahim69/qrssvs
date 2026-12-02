#' Fit Bayesian Quantile Regression SSVS Across a Grid of Quantiles
#'
#' Fits \code{\link{qrssvs}} across multiple quantile levels \code{taus} (sequentially
#' or in parallel across CPU cores) and organizes posterior estimates, credible
#' intervals, and marginal PIPs across the quantile process.
#'
#' @param x Numeric predictor matrix (without intercept).
#' @param y Numeric response vector.
#' @param taus Numeric vector of target quantiles in (0, 1). Default is \code{c(0.1, 0.25, 0.5, 0.75, 0.9)}.
#' @param cores Number of CPU cores for parallel execution (default 1).
#' @param ... Additional arguments passed to \code{\link{qrssvs}}.
#' @return An object of S3 class \code{'qrssvs_grid'}.
#' @export
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(120 * 6), 120, 6)
#' y <- 0.5 + 1.5 * X[, 1] + (-1.0 + 1.2 * rnorm(120)) * X[, 2]
#' gfit <- qrssvs_grid(X, y, taus = c(0.25, 0.5, 0.75), n_iter = 500, burn_in = 100)
#' summary(gfit)
#' plot(gfit, type = 'coef', vars = c('X1', 'X2'))
qrssvs_grid <- function(x, y, taus = c(0.1, 0.25, 0.5, 0.75, 0.9), cores = 1L, ...) {
  if (!is.numeric(taus) || length(taus) < 1L || any(taus <= 0 | taus >= 1)) {
    stop('taus must be a numeric vector with all elements strictly in (0, 1).')
  }
  taus <- sort(unique(taus))
  cores <- max(1L, as.integer(cores))
  fit_one <- function(tau_val) qrssvs(x = x, y = y, tau = tau_val, ...)
  if (cores > 1L && length(taus) > 1L) {
    if (.Platform$OS.type == 'windows') {
      cl <- parallel::makeCluster(min(cores, length(taus)))
      on.exit(parallel::stopCluster(cl), add = TRUE)
      parallel::clusterExport(cl, varlist = c('x', 'y'), envir = environment())
      fits <- parallel::parLapply(cl, taus, function(t_val, ...) qrssvs::qrssvs(x = x, y = y, tau = t_val, ...), ...)
    } else {
      fits <- parallel::mclapply(taus, fit_one, mc.cores = min(cores, length(taus)))
    }
  } else {
    fits <- lapply(taus, fit_one)
  }
  tau_labels <- paste0('tau_', formatC(taus, format = 'f', digits = 2))
  names(fits) <- tau_labels
  first <- fits[[1L]]
  var_names <- first$var_names
  all_names <- first$all_names
  has_draws <- !is.null(first$beta_draws) && nrow(first$beta_draws) > 0
  beta_mean <- do.call(cbind, lapply(fits, function(f) f$beta_mean))
  beta_sd   <- do.call(cbind, lapply(fits, function(f) f$beta_sd))
  pip_mat   <- do.call(cbind, lapply(fits, function(f) f$PIP))
  colnames(beta_mean) <- colnames(beta_sd) <- colnames(pip_mat) <- tau_labels
  rownames(beta_mean) <- rownames(beta_sd) <- all_names
  rownames(pip_mat)   <- var_names
  ci_low  <- matrix(NA_real_, nrow = length(all_names), ncol = length(taus), dimnames = list(all_names, tau_labels))
  ci_high <- matrix(NA_real_, nrow = length(all_names), ncol = length(taus), dimnames = list(all_names, tau_labels))
  for (k in seq_along(fits)) {
    fk <- fits[[k]]
    if (has_draws) {
      ci_low[, k]  <- apply(fk$beta_draws, 2, stats::quantile, probs = 0.025)
      ci_high[, k] <- apply(fk$beta_draws, 2, stats::quantile, probs = 0.975)
    } else {
      ci_low[, k]  <- fk$beta_mean - 1.96 * fk$beta_sd
      ci_high[, k] <- fk$beta_mean + 1.96 * fk$beta_sd
    }
  }
  out <- list(
    fits = fits, taus = taus, tau_labels = tau_labels,
    beta_mean = beta_mean, beta_sd = beta_sd, ci_low = ci_low, ci_high = ci_high,
    PIP = pip_mat, var_names = var_names, all_names = all_names,
    intercept = first$intercept, response_type = first$response_type,
    n_obs = first$n_obs, call = match.call()
  )
  class(out) <- 'qrssvs_grid'
  out
}

#' @export
print.qrssvs_grid <- function(x, digits = 3, ...) {
  cat('Multi-Quantile Bayesian Regression SSVS Grid\n')
  cat(sprintf('Response: %s | n = %d, p = %d | Quantiles: %s\n',
              x$response_type, x$n_obs, length(x$var_names), paste(x$taus, collapse = ', ')))
  cat('Selected predictors (PIP > 0.5) per quantile:\n')
  print(colSums(x$PIP > 0.5))
  invisible(x)
}

#' @export
summary.qrssvs_grid <- function(object, threshold = 0.5, top_p = 20, ...) {
  df <- data.frame(
    variable = object$var_names,
    max_PIP = round(apply(object$PIP, 1, max), 3),
    mean_PIP = round(rowMeans(object$PIP), 3),
    quantiles_sel = as.integer(rowSums(object$PIP > threshold)),
    round(object$PIP, 3), check.names = FALSE, stringsAsFactors = FALSE
  )
  df <- df[order(df$max_PIP, df$mean_PIP, decreasing = TRUE), ]
  rownames(df) <- NULL
  cat(sprintf('Multi-Quantile SSVS Summary (%s | n = %d, p = %d)\n\n',
              object$response_type, object$n_obs, length(object$var_names)))
  print(utils::head(df, top_p), row.names = FALSE)
  invisible(df)
}

#' Extract Coefficient Matrix Across Quantiles
#' @param object A \code{qrssvs_grid} object.
#' @param model One of \code{'bma'}, \code{'mpm'}, or \code{'hpm'}.
#' @param threshold PIP cutoff for MPM (default 0.5).
#' @param ... Additional arguments.
#' @return A numeric matrix of regression coefficients across quantiles.
#' @export
coef.qrssvs_grid <- function(object, model = c('bma', 'mpm', 'hpm'), threshold = 0.5, ...) {
  model <- match.arg(model)
  mat <- do.call(cbind, lapply(object$fits, stats::coef, model = model, threshold = threshold))
  colnames(mat) <- object$tau_labels
  mat
}

#' Plot Quantile Coefficient Process Curves or Cross-Quantile PIP Heatmap
#' @param x A \code{qrssvs_grid} object.
#' @param type Either \code{'coef'} or \code{'pip'}.
#' @param vars Optional character or integer vector of predictors to plot.
#' @param top_p Maximum number of predictors to plot when \code{vars} is NULL.
#' @param threshold PIP selection threshold (default 0.5).
#' @param ... Additional graphical parameters.
#' @return Invisibly returns \code{x}.
#' @export
plot.qrssvs_grid <- function(x, type = c('coef', 'pip'), vars = NULL,
                             top_p = 6, threshold = 0.5, ...) {
  type <- match.arg(type)
  if (type == 'coef') {
    if (is.null(vars)) {
      max_pips <- apply(x$PIP, 1, max)
      sel <- names(sort(max_pips[max_pips > threshold], decreasing = TRUE))
      if (length(sel) == 0L) sel <- names(sort(max_pips, decreasing = TRUE))
      vars <- utils::head(sel, top_p)
    } else if (is.numeric(vars)) {
      vars <- x$all_names[vars]
    }
    k <- length(vars)
    ncol_grid <- min(3L, k)
    nrow_grid <- ceiling(k / ncol_grid)
    old_par <- graphics::par(no.readonly = TRUE)
    on.exit(graphics::par(old_par))
    graphics::par(mfrow = c(nrow_grid, ncol_grid), mar = c(4, 4, 2.8, 1))
    for (v in vars) {
      est <- x$beta_mean[v, ]; lo <- x$ci_low[v, ]; hi <- x$ci_high[v, ]
      ylim <- range(c(lo, hi, 0))
      graphics::plot(x$taus, est, type = 'n', ylim = ylim, xlab = expression(tau), ylab = 'Effect', main = v, ...)
      graphics::polygon(c(x$taus, rev(x$taus)), c(lo, rev(hi)), col = grDevices::adjustcolor('#2b5c8f', alpha.f = 0.2), border = NA)
      graphics::abline(h = 0, lty = 2, col = '#d9534f', lwd = 1.2)
      graphics::lines(x$taus, est, col = '#2b5c8f', lwd = 2)
      pips_v <- if (v %in% rownames(x$PIP)) x$PIP[v, ] else rep(1, length(x$taus))
      graphics::points(x$taus, est, pch = 19, cex = 1.2, col = ifelse(pips_v > threshold, '#2b5c8f', '#90a4ae'))
    }
  } else if (type == 'pip') {
    max_pips <- apply(x$PIP, 1, max)
    sub_pip <- x$PIP[utils::head(order(max_pips, decreasing = TRUE), max(top_p, 15L)), , drop = FALSE]
    sub_pip <- sub_pip[rev(seq_len(nrow(sub_pip))), , drop = FALSE]
    old_mar <- graphics::par('mar'); on.exit(graphics::par(mar = old_mar))
    graphics::par(mar = c(4.5, 7, 3, 1.5))
    pal <- grDevices::colorRampPalette(c('#f7fbff', '#6baed6', '#08519c'))(100)
    graphics::image(x$taus, seq_len(nrow(sub_pip)), t(sub_pip), col = pal, zlim = c(0, 1), axes = FALSE,
                    xlab = expression(Quantile ~ (tau)), ylab = '', main = sprintf('Cross-Quantile PIPs (%s)', x$response_type))
    graphics::axis(1, at = x$taus, labels = x$taus)
    graphics::axis(2, at = seq_len(nrow(sub_pip)), labels = rownames(sub_pip), las = 1, cex.axis = 0.85)
    graphics::box()
  }
  invisible(x)
}
