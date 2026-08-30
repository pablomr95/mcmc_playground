"""The physics.  Imported by run_mcmc.py and compare.py -- defined once.

Coefficient convention: theta is ASCENDING in powers of x,
    y = theta[0] + theta[1]*x + theta[2]*x**2 + ...
and, when fit_log_f is True, theta[-1] is log(f) and is NOT a coefficient.
"""

import numpy as np


def poly_model(theta, x, fit_log_f=False):
    """Evaluate the polynomial described by theta at x."""
    coeffs = theta[:-1] if fit_log_f else theta
    return np.polyval(np.asarray(coeffs)[::-1], x)


def log_prior(theta, bounds):
    """Flat (uniform) prior inside `bounds`, -inf outside."""
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    if np.all(theta > lo) and np.all(theta < hi):
        return 0.0
    return -np.inf


def log_likelihood(theta, x, y, yerr, fit_log_f=False):
    """Gaussian likelihood (emcee line-fitting tutorial)."""
    model = poly_model(theta, x, fit_log_f)
    if fit_log_f:
        s2 = yerr ** 2 + model ** 2 * np.exp(2.0 * theta[-1])
    else:
        s2 = yerr ** 2
    return -0.5 * np.sum((y - model) ** 2 / s2 + np.log(2.0 * np.pi * s2))


def log_probability(theta, x, y, yerr, bounds, fit_log_f=False):
    lp = log_prior(theta, bounds)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, x, y, yerr, fit_log_f)
