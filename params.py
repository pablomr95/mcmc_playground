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
# Adds one dimension, bounded by LOG_F_BOUNDS below.
fit_log_f = False

# Flat (uniform) prior bounds, keyed by the POWER of x.  One entry per
# coefficient.  run_mcmc.py uses keys 0 .. fit_order and ignores anything
# above, so this single dict serves every fit order you want to compare --
# and coefficients shared between two models keep identical priors, which is
# what makes their evidence comparison fair.
#
# The default is the same modest box for every coefficient.  That is a starting
# point, not a recommendation -- and note it is a real constraint: injecting a
# coefficient outside (-1, 1) makes it unreachable, and function_generator.py
# will warn you.  Widen the entries you need.
#
# A sensible bound on c_k is roughly
#     |c_k| < y_scale / x_max**k
# which shrinks fast with k, so one box for every power is a convenience, not a
# principled choice.  Also remember that a prior you widen without reason costs
# that model Occam penalty in compare.py.
BOUNDS = {
    0: (-1.0, 1.0),   # c0  (x^0)
    1: (-1.0, 1.0),   # c1  (x^1)
    2: (-1.0, 1.0),   # c2  (x^2)
    3: (-1.0, 1.0),   # c3  (x^3)
    4: (-1.0, 1.0),   # c4  (x^4)
    5: (-1.0, 1.0),   # c5  (x^5)
}

# Used only when fit_log_f is True; appended to the bounds automatically.
LOG_F_BOUNDS = (-10.0, 1.0)

# --- sampler --------------------------------------------------------------
nwalkers = None        # None -> max(2 * ndim, 32)
n_steps = 10000        # steps per run; a resumed run APPENDS this many more
seed = 20260901              # None -> different every run

# --- diagnostics ----------------------------------------------------------
# Both default to the emcee-recommended recipe from the autocorrelation time:
#   burn_in = 2 * max(tau),  thin = mean(tau)
burn_in = None
thin = None

# --- output ---------------------------------------------------------------
results_dir = "results"
n_posterior_draws = 100  # posterior curves drawn on the fit plot
