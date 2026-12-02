#' Marginal Posterior Inclusion Probabilities
#'
#' Computes and ranks the marginal posterior inclusion probability (PIP) for
#' each predictor from a fitted \code{qrssvs} model.
#'
#' @param object A \code{qrssvs} object.
#' @param sort Logical; sort predictors by PIP descending (default TRUE).
#' @param threshold Selection threshold in (0, 1) (default 0.5).
#' @return A \code{data.frame} with columns \code{variable}, \code{PIP}, and \code{selected}.
#' @export
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(100 * 6), 100, 6)
#' y <- 1 + 1.5 * X[, 1] - 1.2 * X[, 2] + rnorm(100)
#' fit <- qrssvs(X, y, n_iter = 500, burn_in = 100)
#' pip(fit)
pip <- function(object, sort = TRUE, threshold = 0.5) {
  stopifnot(inherits(object, 'qrssvs'))
  df <- data.frame(
    variable = object$var_names,
    PIP = as.numeric(object$PIP),
    selected = as.numeric(object$PIP) > threshold,
    stringsAsFactors = FALSE
  )
  if (sort) df <- df[order(df$PIP, decreasing = TRUE), ]
  rownames(df) <- NULL
  df
}

#' Ordered List of Most Frequently Visited Models
#'
#' Ranks the unique predictor subsets visited during post-burn-in MCMC sampling
#' by their posterior model probability.
#'
#' @param object A \code{qrssvs} object.
#' @param n_models Number of top models to display (default 10).
#' @return A \code{data.frame} with columns \code{rank}, \code{model}, \code{size},
#'   \code{visits}, \code{post_prob}, and \code{cum_prob}.
#' @export
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(100 * 6), 100, 6)
#' y <- 1 + 1.5 * X[, 1] - 1.2 * X[, 2] + rnorm(100)
#' fit <- qrssvs(X, y, n_iter = 500, burn_in = 100)
#' top_models(fit, n_models = 5)
top_models <- function(object, n_models = 10) {
  stopifnot(inherits(object, 'qrssvs'))
  if (is.null(object$gamma_draws) || nrow(object$gamma_draws) == 0) {
    stop('Full gamma_draws not stored. Re-run qrssvs() with store_draws = TRUE.')
  }
  G <- if (object$intercept) object$gamma_draws[, -1, drop = FALSE] else object$gamma_draws
  keys <- apply(G, 1, function(row) {
    idx <- which(row == 1)
    if (length(idx) == 0) '(Null Model)' else paste(object$var_names[idx], collapse = ' + ')
  })
  tab <- sort(table(keys), decreasing = TRUE)
  k <- min(n_models, length(tab))
  top_tab <- tab[seq_len(k)]
  probs <- as.numeric(top_tab) / nrow(G)
  sizes <- sapply(names(top_tab), function(m) {
    if (m == '(Null Model)') 0L else length(strsplit(m, ' \\+ ')[[1]])
  })
  data.frame(
    rank = seq_len(k), model = names(top_tab), size = as.integer(sizes),
    visits = as.integer(top_tab), post_prob = round(probs, 4),
    cum_prob = round(cumsum(probs), 4), stringsAsFactors = FALSE
  )
}

#' @export
print.qrssvs <- function(x, digits = 3, ...) {
  cat('Bayesian Quantile Regression SSVS\n')
  cat(sprintf('Response: %s | Quantile (tau): %.2f | n = %d, p = %d\n',
              x$response_type, x$tau, x$n_obs, length(x$var_names)))
  cat(sprintf('MCMC: %d iterations (%d burn-in) | Median Prob Model size: %d\n',
              x$n_iter, x$burn_in, length(x$selected)))
  if (length(x$selected) > 0) {
    cat('Selected predictors (PIP > 0.5):', paste(x$selected, collapse = ', '), '\n')
  } else {
    cat('Selected predictors (PIP > 0.5): None\n')
  }
  invisible(x)
}

#' @export
summary.qrssvs <- function(object, top_p = 20, ...) {
  has_draws <- !is.null(object$beta_draws) && nrow(object$beta_draws) > 0
  if (has_draws) {
    ci_low  <- apply(object$beta_draws, 2, stats::quantile, probs = 0.025)
    ci_high <- apply(object$beta_draws, 2, stats::quantile, probs = 0.975)
  } else {
    ci_low  <- object$beta_mean - 1.96 * object$beta_sd
    ci_high <- object$beta_mean + 1.96 * object$beta_sd
  }
  pip_full <- if (object$intercept) c(1.0, object$PIP) else object$PIP
  coef_table <- data.frame(
    Estimate = object$beta_mean, SD = object$beta_sd,
    `2.5%` = ci_low, `97.5%` = ci_high, PIP = pip_full, check.names = FALSE
  )
  if (object$intercept && nrow(coef_table) > 1) {
    ord <- order(coef_table$PIP[-1], decreasing = TRUE) + 1
    coef_table <- coef_table[c(1, ord), ]
  } else {
    coef_table <- coef_table[order(coef_table$PIP, decreasing = TRUE), ]
  }
  coef_table <- utils::head(coef_table, top_p + as.integer(object$intercept))
  ans <- list(
    call = object$call, response_type = object$response_type, tau = object$tau,
    n_obs = object$n_obs, p_vars = length(object$var_names),
    coefficients = coef_table, sigma_mean = mean(object$sigma_draws),
    sigma_sd = stats::sd(object$sigma_draws), pi0_mean = mean(object$pi0_draws),
    top_models = if (has_draws) top_models(object, n_models = 5) else NULL
  )
  class(ans) <- 'summary.qrssvs'
  ans
}

#' @export
print.summary.qrssvs <- function(x, digits = 3, ...) {
  cat('Call:\n'); print(x$call)
  cat(sprintf('\nModel: %s Quantile Regression (tau = %.2f) | n = %d, p = %d\n',
              x$response_type, x$tau, x$n_obs, x$p_vars))
  if (x$response_type == 'binary') {
    cat('Scale parameter sigma: 1.000 (fixed for identifiability)\n')
  } else {
    cat(sprintf('Scale parameter sigma: %.3f (SD = %.3f)\n', x$sigma_mean, x$sigma_sd))
  }
  cat(sprintf('Prior inclusion pi_0 : %.3f\n\n', x$pi0_mean))
  cat('Top Predictors (ordered by PIP):\n')
  print(round(x$coefficients, digits))
  if (!is.null(x$top_models)) {
    cat('\nTop Visited Models:\n')
    print(x$top_models, row.names = FALSE)
  }
  invisible(x)
}

#' Plot SSVS Output
#'
#' Produces diagnostic plots for marginal PIPs, posterior effect sizes with 95\%
#' credible intervals, MCMC model-size/scale traces, or top visited model heatmaps.
#'
#' @param x A \code{qrssvs} object.
#' @param type One of \code{'pip'}, \code{'coef'}, \code{'trace'}, or \code{'models'}.
#' @param top_p Number of top predictors to display.
#' @param threshold PIP cutoff line (default 0.5).
#' @param ... Additional graphical parameters.
#' @return Invisibly returns \code{x}.
#' @export
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(100 * 6), 100, 6)
#' y <- 1 + 1.5 * X[, 1] - 1.2 * X[, 2] + rnorm(100)
#' fit <- qrssvs(X, y, n_iter = 500, burn_in = 100)
#' plot(fit, type = 'pip')
#' plot(fit, type = 'coef')
plot.qrssvs <- function(x, type = c('pip', 'coef', 'trace', 'models'),
                        top_p = 25, threshold = 0.5, ...) {
  type <- match.arg(type)
  if (type == 'pip') {
    df <- utils::head(pip(x, sort = TRUE, threshold = threshold), top_p)
    df <- df[rev(seq_len(nrow(df))), ]
    cols <- ifelse(df$PIP > threshold, '#2b5c8f', '#b0bec5')
    old_mar <- graphics::par('mar'); on.exit(graphics::par(mar = old_mar))
    graphics::par(mar = c(4.5, 7, 3, 1.5))
    graphics::barplot(df$PIP, names.arg = df$variable, horiz = TRUE, las = 1,
                      col = cols, border = NA, xlim = c(0, 1.05),
                      xlab = 'Posterior Inclusion Probability (PIP)',
                      main = sprintf('Marginal PIPs (tau = %.2f, %s)', x$tau, x$response_type))
    graphics::abline(v = threshold, lty = 2, col = '#d9534f', lwd = 1.5)
  } else if (type == 'coef') {
    s <- summary(x, top_p = top_p)$coefficients
    if (x$intercept && nrow(s) > 1) s <- s[-1, , drop = FALSE]
    s <- s[rev(seq_len(nrow(s))), , drop = FALSE]
    idx <- seq_len(nrow(s))
    xlim <- range(c(s$`2.5%`, s$`97.5%`, 0))
    old_mar <- graphics::par('mar'); on.exit(graphics::par(mar = old_mar))
    graphics::par(mar = c(4.5, 7, 3, 1.5))
    graphics::plot(s$Estimate, idx, xlim = xlim, yaxt = 'n', pch = 19,
                   col = ifelse(s$PIP > threshold, '#2b5c8f', '#7f8c8d'),
                   xlab = 'Posterior Mean & 95% Credible Interval', ylab = '',
                   main = sprintf('Posterior Effects (tau = %.2f)', x$tau))
    graphics::axis(2, at = idx, labels = rownames(s), las = 1)
    graphics::segments(s$`2.5%`, idx, s$`97.5%`, idx, lwd = 1.8,
                       col = ifelse(s$PIP > threshold, '#2b5c8f', '#7f8c8d'))
    graphics::abline(v = 0, lty = 2, col = '#d9534f')
  } else if (type == 'trace') {
    if (is.null(x$gamma_draws) || nrow(x$gamma_draws) == 0) stop('Trace plots require store_draws = TRUE.')
    G <- if (x$intercept) x$gamma_draws[, -1, drop = FALSE] else x$gamma_draws
    old_mfrow <- graphics::par('mfrow'); on.exit(graphics::par(mfrow = old_mfrow))
    graphics::par(mfrow = c(2, 1))
    graphics::plot(rowSums(G), type = 'l', col = '#2b5c8f',
                   xlab = 'Post-Burn-In Iteration', ylab = 'Active Predictors',
                   main = 'Active Model Size Trace')
    graphics::plot(x$sigma_draws, type = 'l', col = '#2e7d32',
                   xlab = 'Post-Burn-In Iteration', ylab = expression(sigma),
                   main = 'ALD Scale Parameter Trace')
  } else if (type == 'models') {
    tm <- top_models(x, n_models = min(15, top_p))
    top_vars <- utils::head(pip(x, sort = TRUE)$variable, top_p)
    mat <- matrix(0, nrow = nrow(tm), ncol = length(top_vars))
    for (r in seq_len(nrow(tm))) {
      if (tm$model[r] != '(Null Model)') {
        included <- strsplit(tm$model[r], ' \\+ ')[[1]]
        mat[r, top_vars %in% included] <- 1
      }
    }
    old_mar <- graphics::par('mar'); on.exit(graphics::par(mar = old_mar))
    graphics::par(mar = c(6, 5, 3, 1.5))
    graphics::image(seq_along(top_vars), seq_len(nrow(tm)), t(mat[rev(seq_len(nrow(tm))), , drop = FALSE]),
                    col = c('#f5f5f5', '#2b5c8f'), axes = FALSE,
                    xlab = '', ylab = 'Top Models (Ranked)',
                    main = 'Top Visited Models')
    graphics::axis(1, at = seq_along(top_vars), labels = top_vars, las = 2, cex.axis = 0.85)
    graphics::axis(2, at = seq_len(nrow(tm)), labels = rev(paste0('#', tm$rank, ' (', tm$post_prob, ')')), las = 1, cex.axis = 0.8)
    graphics::box()
  }
  invisible(x)
}

#' Extract Model Coefficients
#'
#' Extracts regression coefficients under Bayesian Model Averaging (BMA),
#' the Median Probability Model (MPM), or the Highest Posterior Model (HPM).
#'
#' @param object A \code{qrssvs} object.
#' @param model One of \code{'bma'}, \code{'mpm'}, or \code{'hpm'}.
#' @param threshold PIP cutoff for MPM (default 0.5).
#' @param ... Additional arguments.
#' @return A named numeric vector of regression coefficients.
#' @export
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(100 * 6), 100, 6)
#' y <- 1 + 1.5 * X[, 1] - 1.2 * X[, 2] + rnorm(100)
#' fit <- qrssvs(X, y, n_iter = 500, burn_in = 100)
#' coef(fit, model = 'mpm')
coef.qrssvs <- function(object, model = c('bma', 'mpm', 'hpm'), threshold = 0.5, ...) {
  model <- match.arg(model)
  b <- object$beta_mean
  if (model == 'bma') return(b)
  if (model == 'mpm') {
    keep <- object$PIP > threshold
    if (object$intercept) keep <- c(TRUE, keep)
    b[!keep] <- 0.0
    return(b)
  }
  tm <- top_models(object, n_models = 1)
  keep <- rep(FALSE, length(object$var_names))
  if (tm$model[1] != '(Null Model)') {
    inc <- strsplit(tm$model[1], ' \\+ ')[[1]]
    keep <- object$var_names %in% inc
  }
  if (object$intercept) keep <- c(TRUE, keep)
  b[!keep] <- 0.0
  b
}

#' Predict Quantiles on New Data
#'
#' Computes out-of-sample conditional quantile predictions for continuous,
#' Tobit, binary, or count models.
#'
#' @param object A \code{qrssvs} object.
#' @param newdata Numeric matrix of new predictors.
#' @param model One of \code{'bma'}, \code{'mpm'}, or \code{'hpm'}.
#' @param ... Additional arguments.
#' @return A numeric vector of predicted quantiles (or a two-column matrix with
#'   latent quantiles and \code{P(Y = 1)} for binary models).
#' @export
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(100 * 6), 100, 6)
#' y <- 1 + 1.5 * X[, 1] - 1.2 * X[, 2] + rnorm(100)
#' fit <- qrssvs(X, y, n_iter = 500, burn_in = 100)
#' predict(fit, X[1:5, ], model = 'mpm')
predict.qrssvs <- function(object, newdata, model = c('bma', 'mpm', 'hpm'), ...) {
  model <- match.arg(model)
  X_new <- as.matrix(newdata)
  if (object$intercept) X_new <- cbind(1, X_new)
  b <- stats::coef(object, model = model)
  eta <- as.vector(X_new %*% b)
  if (object$response_type == 'continuous') return(eta)
  if (object$response_type == 'tobit') return(pmin(object$censor_high, pmax(object$censor_low, eta)))
  if (object$response_type == 'binary') {
    tau <- object$tau
    p1 <- ifelse(eta >= 0, 1 - (1 - tau) * exp(-tau * eta), tau * exp((1 - tau) * eta))
    return(cbind(latent_quantile = eta, prob_y1 = p1))
  }
  pmax(0, ceiling(eta))
}
