# qrssvs

High-dimensional Bayesian quantile regression with Stochastic Search Variable Selection (SSVS) using Student-t slab priors and fast $O(p q^2)$ Schur-complement and Givens-rotation Cholesky updates.

## Installation

```r
# Install remotes if needed
install.packages("remotes")

# Replace <your-username> with your GitHub username
remotes::install_github("<your-username>/qrssvs")
```

*(Note: Windows users need [Rtools](https://cran.r-project.org/bin/windows/Rtools/) installed to compile the C++ backend.)*

## Quick Start

```r
library(qrssvs)
set.seed(42)

X <- matrix(rnorm(200 * 10), 200, 10)
y <- pmax(0, 0.5 + 1.5 * X[, 1] - 1.2 * X[, 2] + rnorm(200))

fit <- qrssvs(X, y, tau = 0.5, response_type = "tobit", censor_low = 0)
pip(fit)
summary(fit)
plot(fit, type = "pip")
```

## Citation

If you use `qrssvs` in your work, please cite the following paper:

> Rahim Alhamzawi and Noor Thair (2026). Variable selection in count quantile regression via Gibbs sampling. *Under review*.

You can also retrieve the BibTeX entry directly in R via:

```r
citation("qrssvs")
```
