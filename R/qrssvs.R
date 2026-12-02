#' Bayesian Quantile Regression with Stochastic Search Variable Selection
#'
#' Fits a Bayesian hierarchical quantile regression model using Stochastic Search
#' Variable Selection (SSVS) with a Dirac spike at zero and Student-t slab priors.
#' Supports continuous, binary, left/right/interval-censored Tobit, and count responses.
#'
#' @param x Numeric predictor matrix (without intercept).
#' @param y Numeric response vector.
#' @param tau Target quantile in (0, 1). Default is 0.5.
#' @param response_type One of \code{'continuous'}, \code{'binary'}, \code{'tobit'}, or \code{'count'}.
#' @param n_iter Total MCMC iterations. Default is 5000.
#' @param burn_in Burn-in iterations discarded. Default is 1000.
#' @param censor_low Lower censoring threshold for Tobit models (default 0).
#' @param censor_high Upper censoring threshold for Tobit models (default Inf).
#' @param exact_count Logical; exact unit-interval augmentation for count data (default TRUE).
#' @param slab_df Degrees of freedom for Student-t slab prior (default 2.0).
#' @param a_sigma,b_sigma Inverse-Gamma hyperparameters for scale sigma.
#' @param a_0,b_0 Beta prior hyperparameters for inclusion probability pi_0.
#' @param pi_0_fixed Optional fixed inclusion probability in (0, 1).
#' @param intercept Logical; include an unpenalized intercept (default TRUE).
#' @param store_draws Logical; store full posterior matrices (set FALSE when p > 10000).
#' @param verbose Logical; print MCMC progress.
#' @return An object of S3 class \code{'qrssvs'} containing posterior means, SDs,
#'   marginal posterior inclusion probabilities (\code{PIP}), selected variables,
#'   and MCMC draws.
#' @export
#' @examples
#' set.seed(123)
#' n <- 120
#' X <- matrix(rnorm(n * 8), n, 8)
#' colnames(X) <- paste0('X', 1:8)
#' y <- 0.5 + 1.5 * X[, 1] - 1.2 * X[, 2] + rnorm(n)
#'
#' # Continuous median regression
#' fit <- qrssvs(X, y, tau = 0.5, n_iter = 600, burn_in = 100)
#' summary(fit)
#'
#' # Left-censored Tobit quantile regression (censored at 0)
#' y_tobit <- pmax(0, y)
#' fit_tobit <- qrssvs(X, y_tobit, tau = 0.5, response_type = 'tobit',
#'                     censor_low = 0, n_iter = 600, burn_in = 100)
#' pip(fit_tobit)
qrssvs <- function(x, y, tau = 0.5,
                   response_type = c('continuous', 'binary', 'tobit', 'count'),
                   n_iter = 5000, burn_in = 1000,
                   censor_low = 0.0, censor_high = Inf,
                   exact_count = TRUE, slab_df = 2.0,
                   a_sigma = 1.0, b_sigma = 1.0,
                   a_0 = 1.0, b_0 = NULL, pi_0_fixed = NULL,
                   intercept = TRUE, store_draws = TRUE, verbose = FALSE) {
  response_type <- match.arg(response_type)
  X_mat <- as.matrix(x)
  y_vec <- as.numeric(y)
  var_names <- colnames(X_mat)
  if (is.null(var_names)) var_names <- paste0('X', seq_len(ncol(X_mat)))
  if (intercept) {
    X_design <- cbind(1, X_mat)
    all_names <- c('(Intercept)', var_names)
  } else {
    X_design <- X_mat
    all_names <- var_names
  }
  censor_high_arg <- if (is.infinite(censor_high) && censor_high > 0) NULL else censor_high
  raw <- qr_ssvs_cpp(
    y = y_vec, X = X_design, tau = tau,
    n_iter = as.integer(n_iter), burn_in = as.integer(burn_in),
    a_sigma = a_sigma, b_sigma = b_sigma,
    a_0 = a_0, b_0_in = b_0, pi_0_fixed = pi_0_fixed,
    intercept = intercept, verbose = verbose,
    response_type = response_type,
    censor_low = censor_low, censor_high_in = censor_high_arg,
    exact_count = exact_count, slab_df = slab_df,
    store_draws = store_draws
  )
  pip_vec <- as.vector(raw$PIP); names(pip_vec) <- var_names
  beta_mean <- as.vector(raw$beta_mean); names(beta_mean) <- all_names
  beta_sd   <- as.vector(raw$beta_sd);   names(beta_sd)   <- all_names
  if (store_draws && nrow(raw$beta_draws) > 0) {
    colnames(raw$beta_draws)  <- all_names
    colnames(raw$gamma_draws) <- all_names
  }
  out <- list(
    beta_mean = beta_mean, beta_sd = beta_sd, PIP = pip_vec,
    selected = var_names[as.vector(raw$selected)],
    selected_idx = as.vector(raw$selected),
    sigma_draws = as.vector(raw$sigma_draws),
    pi0_draws = as.vector(raw$pi0_draws),
    beta_draws = raw$beta_draws, gamma_draws = raw$gamma_draws,
    var_names = var_names, all_names = all_names,
    tau = tau, response_type = response_type,
    censor_low = censor_low, censor_high = censor_high,
    intercept = intercept, n_obs = length(y_vec),
    n_iter = n_iter, burn_in = burn_in, call = match.call()
  )
  class(out) <- 'qrssvs'
  out
}
