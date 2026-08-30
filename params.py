"""User-editable configuration for the emcee playground.

Nothing here is written by any script -- this file is yours.
"""

# --- model ----------------------------------------------------------------
# Order of the polynomial the MCMC FITS.  This is deliberately allowed to
# disagree with the order the data was generated from: comparing fits at
# several orders against one dataset is the point of the playground.
#   ndim = fit_order + 1        (an order-N polynomial has N+1 coefficients)
#   ndim = fit_order + 2        if fit_log_f is True
fit_order = 3

# Fit the emcee-tutorial error-inflation nuisance parameter log(f), where
#   sigma_eff^2 = yerr^2 + f^2 * model^2
# Adds one dimension.  priors.py must then contain one extra entry.
fit_log_f = False

# --- sampler --------------------------------------------------------------
nwalkers = None        # None -> max(2 * ndim, 32)
n_steps = 20000        # steps per run; a resumed run APPENDS this many more
seed = 42              # None -> different every run

# --- diagnostics ----------------------------------------------------------
# Both default to the emcee-recommended recipe from the autocorrelation time:
#   burn_in = 2 * max(tau),  thin = mean(tau)
burn_in = None
thin = None

# --- output ---------------------------------------------------------------
results_dir = "Results"
checkpoint_every = 500   # steps between progress / running-tau reports
n_posterior_draws = 100  # posterior curves drawn on the fit plot
