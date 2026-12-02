#include <RcppArmadillo.h>
#include <cmath>
#include <string>
// [[Rcpp::depends(RcppArmadillo)]]
using namespace arma;

// Overflow-proof Inverse-Gaussian sampler (Michael, Schucany & Haas, 1976)
inline double rinvgauss_cpp(double mu, double lambda) {
  double v = R::rnorm(0.0, 1.0);
  double y = v * v;
  double r = (mu * y) / (2.0 * lambda);
  double factor = 1.0 / (1.0 + r + std::sqrt(r * (2.0 + r)));
  double x = mu * factor;
  double u = R::runif(0.0, 1.0);
  return (u <= 1.0 / (1.0 + factor)) ? x : (mu / factor);
}

// Truncated Normal sampler on [low, high] with extreme-tail exponential approximations
inline double rtnorm_interval_cpp(double mean, double sd, double low, double high) {
  double a = (low - mean) / sd;
  double b = (high - mean) / sd;

  if (a > 6.0) {
    double range_term = std::isinf(b) ? 0.0 : std::exp(-a * (b - a));
    double z = a - std::log(1.0 - R::runif(0.0, 1.0) * (1.0 - range_term)) / a;
    return mean + sd * std::min(z, b);
  }
  if (b < -6.0) {
    double abs_b = -b;
    double abs_a = -a;
    double range_term = std::isinf(abs_a) ? 0.0 : std::exp(-abs_b * (abs_a - abs_b));
    double z = abs_b - std::log(1.0 - R::runif(0.0, 1.0) * (1.0 - range_term)) / abs_b;
    return mean - sd * std::min(z, abs_a);
  }

  double Fa = R::pnorm(a, 0.0, 1.0, 1, 0);
  double Fb = R::pnorm(b, 0.0, 1.0, 1, 0);
  double diff = Fb - Fa;

  if (diff < 1e-15) {
    if (std::isinf(a)) return high - 1e-12;
    if (std::isinf(b)) return low + 1e-12;
    return mean + sd * (0.5 * (a + b));
  }

  double u = Fa + R::runif(0.0, 1.0) * diff;
  u = std::max(1e-16, std::min(1.0 - 1e-16, u));
  double z = R::qnorm(u, 0.0, 1.0, 1, 0);
  double draw = mean + sd * z;

  if (std::isfinite(low))  draw = std::max(low + 1e-12, draw);
  if (std::isfinite(high)) draw = std::min(high, draw);
  return draw;
}

// Compute exact lower Cholesky factor L of A_S = inv_sig_xi * X_S' W X_S + diag(lambda_S)
inline bool compute_active_chol(const arma::mat& X_S,
                                const arma::vec& W,
                                const arma::vec& lam_S,
                                double inv_sig_xi,
                                arma::mat& L) {
  int q = X_S.n_cols;
  if (q == 0) {
    L.reset();
    return true;
  }
  arma::mat X_SW = X_S.each_col() % W;
  arma::mat A = inv_sig_xi * (X_SW.t() * X_S);
  A.diag() += lam_S;

  bool ok = arma::chol(L, A, "lower");
  if (!ok) {
    A.diag() += 1e-6;
    ok = arma::chol(L, A, "lower");
  }
  return ok;
}

// O(q^2) Givens-rotation Cholesky downdate when removing index `pos` from L (q x q lower triangular)
inline void chol_downdate_delete(arma::mat& L, int pos) {
  int q = L.n_rows;
  if (q <= 1) {
    L.reset();
    return;
  }

  // Delete row `pos` -> (q - 1) x q matrix
  arma::mat L_sub(q - 1, q, arma::fill::zeros);
  if (pos > 0) {
    L_sub.rows(0, pos - 1) = L.rows(0, pos - 1);
  }
  if (pos < q - 1) {
    L_sub.rows(pos, q - 2) = L.rows(pos + 1, q - 1);
  }

  // Eliminate superdiagonal entries in columns pos .. q - 2 via Givens rotations
  for (int k = pos; k < q - 1; ++k) {
    double a = L_sub(k, k);
    double b = L_sub(k, k + 1);
    double r = std::hypot(a, b);
    if (r > 0.0) {
      double c = a / r;
      double s = b / r;
      L_sub(k, k)     = r;
      L_sub(k, k + 1) = 0.0;
      for (int i = k + 1; i < q - 1; ++i) {
        double v1 = L_sub(i, k);
        double v2 = L_sub(i, k + 1);
        L_sub(i, k)     =  c * v1 + s * v2;
        L_sub(i, k + 1) = -s * v1 + c * v2;
      }
    }
  }

  L = L_sub.cols(0, q - 2);
}

// [[Rcpp::export]]
Rcpp::List qr_ssvs_cpp(const arma::vec& y, const arma::mat& X,
                       double tau, int n_iter, int burn_in,
                       double a_sigma = 1.0, double b_sigma = 1.0,
                       double a_0 = 1.0,
                       Rcpp::Nullable<double> b_0_in = R_NilValue,
                       Rcpp::Nullable<double> pi_0_fixed = R_NilValue,
                       bool intercept = true,
                       bool verbose = false,
                       std::string response_type = "continuous",
                       double censor_low = 0.0,
                       Rcpp::Nullable<double> censor_high_in = R_NilValue,
                       bool exact_count = true,
                       double slab_df = 2.0,
                       bool store_draws = true) {

  // 1. Input validation guards
  int n = y.n_elem;
  int p = X.n_cols;
  if ((int)X.n_rows != n) Rcpp::stop("Number of rows in X must match length of y.");
  if (!y.is_finite() || !X.is_finite()) Rcpp::stop("y and X must not contain NA, NaN, or Inf.");
  if (tau <= 0.0 || tau >= 1.0) Rcpp::stop("tau must be strictly between 0 and 1.");
  if (n_iter <= 0) Rcpp::stop("n_iter must be positive.");
  if (burn_in < 0 || burn_in >= n_iter) Rcpp::stop("burn_in must satisfy 0 <= burn_in < n_iter.");
  if (a_sigma <= 0.0 || b_sigma <= 0.0) Rcpp::stop("a_sigma and b_sigma must be positive.");
  if (a_0 <= 0.0) Rcpp::stop("a_0 must be positive.");
  if (slab_df <= 0.0) Rcpp::stop("slab_df must be strictly positive.");

  int start_j = intercept ? 1 : 0;
  int p_vars  = p - start_j;
  int n_keep  = n_iter - burn_in;

  // Resolve Nullable defaults cleanly so Rcpp exports valid R default arguments
  double b_0 = b_0_in.isNotNull() ? Rcpp::as<double>(b_0_in) : std::max(1.0, (double)p_vars);
  if (b_0 <= 0.0) Rcpp::stop("b_0 must be positive.");
  double censor_high = censor_high_in.isNotNull() ? Rcpp::as<double>(censor_high_in) : R_PosInf;

  bool is_cont   = (response_type == "continuous");
  bool is_binary = (response_type == "binary");
  bool is_tobit  = (response_type == "tobit");
  bool is_count  = (response_type == "count");

  if (!is_cont && !is_binary && !is_tobit && !is_count) {
    Rcpp::stop("response_type must be one of: 'continuous', 'binary', 'tobit', or 'count'.");
  }
  if (is_binary) {
    for (int i = 0; i < n; ++i) {
      if (y(i) != 0.0 && y(i) != 1.0) {
        Rcpp::stop("For response_type = 'binary', y must contain only 0 and 1.");
      }
    }
  }
  if (is_tobit) {
    if (censor_low >= censor_high) {
      Rcpp::stop("For response_type = 'tobit', censor_low must be strictly less than censor_high.");
    }
    if (std::isfinite(censor_low) && arma::any(y < censor_low - 1e-12)) {
      Rcpp::stop("For response_type = 'tobit', y cannot be strictly less than censor_low.");
    }
    if (std::isfinite(censor_high) && arma::any(y > censor_high + 1e-12)) {
      Rcpp::stop("For response_type = 'tobit', y cannot be strictly greater than censor_high.");
    }
  }
  if (is_count && arma::any(y < 0.0)) {
    Rcpp::stop("For response_type = 'count', y must be non-negative.");
  }

  double theta = (1.0 - 2.0 * tau) / (tau * (1.0 - tau));
  double xi    = 2.0 / (tau * (1.0 - tau));

  // 2. Initialize latent continuous response y_star
  arma::vec y_star = y;
  arma::uvec tobit_left_idx, tobit_right_idx;
  if (is_tobit) {
    if (std::isfinite(censor_low)) {
      tobit_left_idx = arma::find(y <= censor_low + 1e-12);
      for (arma::uword k = 0; k < tobit_left_idx.n_elem; ++k) {
        y_star(tobit_left_idx(k)) = censor_low - 0.5;
      }
    }
    if (std::isfinite(censor_high)) {
      tobit_right_idx = arma::find(y >= censor_high - 1e-12);
      for (arma::uword k = 0; k < tobit_right_idx.n_elem; ++k) {
        y_star(tobit_right_idx(k)) = censor_high + 0.5;
      }
    }
  } else if (is_binary) {
    for (int i = 0; i < n; ++i) {
      y_star(i) = (y(i) == 1.0) ? 0.5 : -0.5;
    }
  } else if (is_count) {
    if (exact_count) {
      for (int i = 0; i < n; ++i) {
        y_star(i) = y(i) - 0.5;
      }
    } else {
      for (int i = 0; i < n; ++i) {
        y_star(i) = y(i) - 1.0 + R::runif(0.0, 1.0);
      }
    }
  }

  // Allocate full draw storage only if store_draws = true
  arma::mat beta_draws(store_draws ? n_keep : 0, store_draws ? p : 0, arma::fill::zeros);
  arma::mat gamma_draws(store_draws ? n_keep : 0, store_draws ? p : 0, arma::fill::zeros);
  arma::vec sigma_draws(n_keep, arma::fill::ones);
  arma::vec pi0_draws(n_keep,   arma::fill::zeros);

  // Always maintain exact running posterior sums in O(p) memory
  arma::vec beta_sum(p, arma::fill::zeros);
  arma::vec beta_sq_sum(p, arma::fill::zeros);
  arma::vec gamma_sum(p, arma::fill::zeros);

  // Sparse initialization: start empty (only intercept active)
  arma::uvec gamma(p, arma::fill::zeros);
  if (intercept) {
    gamma(0) = 1;
  }
  arma::vec beta(p,   arma::fill::zeros);
  arma::vec w(n,      arma::fill::ones);
  arma::vec lambda(p, arma::fill::ones);
  if (intercept) {
    lambda(0) = 1e-4;
  }
  double sigma = 1.0;

  bool pi_0_flag = pi_0_fixed.isNotNull();
  double pi_0 = pi_0_flag ? Rcpp::as<double>(pi_0_fixed) : (a_0 / (a_0 + b_0));
  pi_0 = std::min(std::max(pi_0, 1e-8), 1.0 - 1e-8);

  double active_shape = 0.5 * (slab_df + 1.0);
  double prior_shape  = 0.5 * slab_df;
  double prior_scale  = 2.0 / slab_df;

  arma::vec Xb(n, arma::fill::zeros);

  for (int iter = 0; iter < n_iter; ++iter) {
    if ((iter + 1) % 250 == 0) {
      Rcpp::checkUserInterrupt();
    }

    // Step 1: Latent data augmentation for discrete / censored outcomes
    if (is_binary) {
      for (int i = 0; i < n; ++i) {
        double mean_i = Xb(i) + theta * w(i);
        double sd_i   = std::sqrt(xi * w(i));
        if (y(i) == 1.0) {
          y_star(i) = rtnorm_interval_cpp(mean_i, sd_i, 0.0, R_PosInf);
        } else {
          y_star(i) = rtnorm_interval_cpp(mean_i, sd_i, R_NegInf, 0.0);
        }
      }
    } else if (is_tobit) {
      for (arma::uword k = 0; k < tobit_left_idx.n_elem; ++k) {
        arma::uword i = tobit_left_idx(k);
        double mean_i = Xb(i) + theta * w(i);
        double sd_i   = std::sqrt(sigma * xi * w(i));
        y_star(i) = rtnorm_interval_cpp(mean_i, sd_i, R_NegInf, censor_low);
      }
      for (arma::uword k = 0; k < tobit_right_idx.n_elem; ++k) {
        arma::uword i = tobit_right_idx(k);
        double mean_i = Xb(i) + theta * w(i);
        double sd_i   = std::sqrt(sigma * xi * w(i));
        y_star(i) = rtnorm_interval_cpp(mean_i, sd_i, censor_high, R_PosInf);
      }
    } else if (is_count && exact_count) {
      for (int i = 0; i < n; ++i) {
        double mean_i = Xb(i) + theta * w(i);
        double sd_i   = std::sqrt(sigma * xi * w(i));
        y_star(i) = rtnorm_interval_cpp(mean_i, sd_i, y(i) - 1.0, y(i));
      }
    }

    // Step 2: Update active regression coefficients beta_S in O(q^3)
    arma::vec W       = 1.0 / w;
    arma::vec y_tilde = y_star - theta * w;
    arma::vec Wy      = W % y_tilde;
    double inv_sig_xi = 1.0 / (sigma * xi);

    arma::uvec idx = arma::find(gamma == 1);
    int p_g = idx.n_elem;
    beta.zeros();
    Xb.zeros();

    if (p_g > 0) {
      arma::mat X_S   = X.cols(idx);
      arma::vec lam_S = lambda.elem(idx);
      arma::vec b_S   = inv_sig_xi * (X_S.t() * Wy);

      arma::mat L;
      if (!compute_active_chol(X_S, W, lam_S, inv_sig_xi, L)) {
        Rcpp::stop("Cholesky decomposition failed in beta update.");
      }

      arma::vec Linvb = arma::solve(arma::trimatl(L), b_S, arma::solve_opts::fast);
      arma::vec mu    = arma::solve(arma::trimatu(L.t()), Linvb, arma::solve_opts::fast);
      arma::vec z     = arma::randn(p_g);
      arma::vec Ltz   = arma::solve(arma::trimatu(L.t()), z, arma::solve_opts::fast);

      arma::vec beta_S = mu + Ltz;
      beta.elem(idx) = beta_S;
      Xb = X_S * beta_S;
    }

    // Step 3: Fast O(p * q^2) Schur-complement + Givens-downdate collapsed Gibbs sweep
    arma::vec diag_XtWX = arma::trans(W.t() * (X % X));
    arma::vec all_XtWy  = inv_sig_xi * (X.t() * Wy);
    double log_prior_odds = std::log(pi_0) - std::log(1.0 - pi_0);

    arma::uvec S = arma::find(gamma == 1);
    arma::mat X_S = (S.n_elem > 0) ? X.cols(S) : arma::mat(n, 0);
    arma::mat L_S;
    arma::vec Linv_bS;
    if (S.n_elem > 0) {
      if (!compute_active_chol(X_S, W, lambda.elem(S), inv_sig_xi, L_S)) {
        Rcpp::stop("Cholesky decomposition failed initializing active set S.");
      }
      Linv_bS = arma::solve(arma::trimatl(L_S), all_XtWy.elem(S), arma::solve_opts::fast);
    }

    for (int j = start_j; j < p; ++j) {
      int q = S.n_elem;
      double a_jj = inv_sig_xi * diag_XtWX(j) + lambda(j);
      double b_j  = all_XtWy(j);

      if (gamma(j) == 0) {
        // Test ADDING j to S via Schur complement in O(q^2)
        double log_bf = 0.0;
        arma::vec v;
        double d_j = a_jj;
        double u_j = b_j;

        if (q > 0) {
          arma::vec xj_W = X.col(j) % W;
          arma::vec a_Sj = inv_sig_xi * (X_S.t() * xj_W);
          v = arma::solve(arma::trimatl(L_S), a_Sj, arma::solve_opts::fast);
          d_j = a_jj - arma::dot(v, v);
          u_j = b_j - arma::dot(v, Linv_bS);
        }

        if (d_j <= 1e-10) {
          log_bf = R_NegInf;
        } else {
          log_bf = 0.5 * std::log(lambda(j)) - 0.5 * std::log(d_j)
                   + 0.5 * (u_j * u_j) / d_j;
        }

        double log_odds = log_prior_odds + log_bf;
        double prob1 = std::isnan(log_odds) ? 0.0 : R::plogis(log_odds, 0.0, 1.0, 1, 0);

        if (R::runif(0.0, 1.0) < prob1) {
          gamma(j) = 1;
          arma::uvec new_elem(1); new_elem(0) = j;
          S = arma::join_cols(S, new_elem);
          X_S = arma::join_rows(X_S, X.col(j));

          // Rank-1 Cholesky append in O(q^2)
          double sqrt_dj = std::sqrt(d_j);
          arma::mat L_new(q + 1, q + 1, arma::fill::zeros);
          if (q > 0) {
            L_new.submat(0, 0, q - 1, q - 1) = L_S;
            L_new.submat(q, 0, q, q - 1) = v.t();
          }
          L_new(q, q) = sqrt_dj;
          L_S = L_new;

          arma::vec Linv_new(q + 1);
          if (q > 0) Linv_new.subvec(0, q - 1) = Linv_bS;
          Linv_new(q) = u_j / sqrt_dj;
          Linv_bS = Linv_new;
        }
      } else {
        // Test REMOVING j from S via precision diagonal in O(q^2)
        arma::uvec pos_vec = arma::find(S == (arma::uword)j, 1);
        int pos = pos_vec(0);

        arma::vec e_pos(q, arma::fill::zeros);
        e_pos(pos) = 1.0;
        arma::vec e_inv = arma::solve(arma::trimatl(L_S), e_pos, arma::solve_opts::fast);
        double inv_A_jj = arma::dot(e_inv, e_inv);
        double beta_hat_j = arma::dot(e_inv, Linv_bS);

        double log_bf = 0.5 * std::log(lambda(j)) + 0.5 * std::log(inv_A_jj)
                        + 0.5 * (beta_hat_j * beta_hat_j) / inv_A_jj;

        double log_odds = log_prior_odds + log_bf;
        double prob1 = std::isnan(log_odds) ? 1.0 : R::plogis(log_odds, 0.0, 1.0, 1, 0);

        if (R::runif(0.0, 1.0) >= prob1) {
          gamma(j) = 0;
          S.shed_row(pos);
          X_S.shed_col(pos);
          // O(q^2) Givens-rotation Cholesky downdate
          chol_downdate_delete(L_S, pos);
          if (S.n_elem > 0) {
            Linv_bS = arma::solve(arma::trimatl(L_S), all_XtWy.elem(S), arma::solve_opts::fast);
          } else {
            Linv_bS.reset();
          }
        }
      }
    }

    // Step 4: Update ALD latent exponential weights w_i via Inverse-Gaussian
    arma::vec mu_w  = y_star - Xb;
    double tau_t    = tau * (1.0 - tau);
    double lam_star = 1.0 / (2.0 * sigma * tau_t);
    for (int i = 0; i < n; ++i) {
      double abs_r   = std::max(std::abs(mu_w(i)), 1e-8);
      double mu_star = 1.0 / (tau_t * abs_r);
      double draw    = rinvgauss_cpp(mu_star, lam_star);
      w(i) = 1.0 / std::max(draw, 1e-12);
    }

    // Step 5: Update Student-t slab precisions lambda_j
    if (intercept) {
      lambda(0) = 1e-4;
    }
    for (int j = start_j; j < p; ++j) {
      if (gamma(j) == 1) {
        double rate_l = 0.5 * (beta(j) * beta(j) + slab_df);
        lambda(j) = R::rgamma(active_shape, 1.0 / rate_l);
      } else {
        lambda(j) = R::rgamma(prior_shape, prior_scale);
      }
    }

    // Step 6: Update ALD scale parameter sigma (fixed at 1.0 for binary)
    if (!is_binary) {
      arma::vec resid = y_star - Xb - theta * w;
      double shape_s = a_sigma + 1.5 * n;
      double rate_s  = b_sigma + arma::sum(w)
                      + arma::sum(resid % resid / (2.0 * xi * w));
      sigma = 1.0 / R::rgamma(shape_s, 1.0 / rate_s);
    }

    // Step 7: Update prior inclusion probability pi_0
    if (!pi_0_flag && p_vars > 0) {
      int p_gamma = 0;
      for (int j = start_j; j < p; ++j) {
        p_gamma += (int) gamma(j);
      }
      pi_0 = R::rbeta(a_0 + p_gamma, b_0 + p_vars - p_gamma);
    }

    // Store post-burn-in draws & running summaries
    if (iter >= burn_in) {
      int k = iter - burn_in;
      beta_sum    += beta;
      beta_sq_sum += beta % beta;
      gamma_sum   += arma::conv_to<arma::vec>::from(gamma);
      sigma_draws(k) = sigma;
      pi0_draws(k)   = pi_0;

      if (store_draws) {
        beta_draws.row(k)  = beta.t();
        gamma_draws.row(k) = arma::conv_to<arma::rowvec>::from(gamma);
      }
    }

    if (verbose && (iter + 1) % 1000 == 0)
      Rcpp::Rcout << "Iter " << (iter + 1) << "/" << n_iter << " | Active: " << S.n_elem << "\n";
  }

  arma::vec beta_mean = beta_sum / (double)n_keep;
  arma::vec beta_sd   = arma::sqrt(arma::max(arma::vec(p, arma::fill::zeros),
                                             beta_sq_sum / (double)n_keep - beta_mean % beta_mean));
  arma::vec PIP_all   = gamma_sum / (double)n_keep;
  arma::vec PIP       = (intercept && p > 1) ? PIP_all.subvec(1, p - 1) : (intercept ? arma::vec() : PIP_all);
  arma::uvec selected = arma::find(PIP > 0.5);

  return Rcpp::List::create(
    Rcpp::Named("beta_mean")   = beta_mean,
    Rcpp::Named("beta_sd")     = beta_sd,
    Rcpp::Named("PIP")         = PIP,
    Rcpp::Named("selected")    = Rcpp::wrap(selected + 1),
    Rcpp::Named("sigma_draws") = sigma_draws,
    Rcpp::Named("pi0_draws")   = pi0_draws,
    Rcpp::Named("beta_draws")  = beta_draws,
    Rcpp::Named("gamma_draws") = gamma_draws
  );
}