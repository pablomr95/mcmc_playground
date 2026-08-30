#!/usr/bin/env python3
"""Fit a polynomial of order params.fit_order to data/data.csv with emcee.

    python run_mcmc.py            # start, or resume an existing chain
    python run_mcmc.py --fresh    # discard the existing chain and start over

This script reads ONLY data/data.csv (the noisy points) and, for drawing,
data/truth_curve.csv.  It never opens data/truth.json, so the true
coefficients cannot leak into the inference.  The fit order is whatever
params.py says and is free to disagree with the truth -- that is the point.

Outputs, suffixed by the FIT order N:
    Results/chain_fitN.h5        full backend, resumable
    Results/trace_fitN.png
    Results/corner_fitN.png
    Results/posterior_fitN.png
    Results/summary_fitN.txt
"""

import argparse
import hashlib
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import corner
import emcee
import h5py
from tqdm import tqdm

import params
from model import log_probability, log_likelihood, poly_model

DATA_PATH = os.path.join("data", "data.csv")
CURVE_PATH = os.path.join("data", "truth_curve.csv")


def die(msg):
    sys.exit(f"\nERROR: {msg}\n")


def load_bounds(ndim, fit_order):
    try:
        import priors
    except ImportError:
        die("priors.py not found -- run  python function_generator.py  first.")

    bounds = list(priors.BOUNDS)
    if params.fit_log_f:
        bounds.append(tuple(priors.LOG_F_BOUNDS))

    if len(bounds) != ndim:
        die(
            f"priors.py defines {len(priors.BOUNDS)} bound(s)"
            + (" (+1 for log_f)" if params.fit_log_f else "")
            + f" = {len(bounds)} total, but fit_order = {fit_order}"
            + (" with fit_log_f = True" if params.fit_log_f else "")
            + f" needs ndim = {ndim}.\n"
            f"       Fix one of them: set fit_order = {len(bounds) - 1 - int(params.fit_log_f)} "
            f"in params.py, or edit BOUNDS in priors.py to have "
            f"{ndim - int(params.fit_log_f)} entries."
        )

    bounds = np.array(bounds, dtype=float)
    if np.any(bounds[:, 1] <= bounds[:, 0]):
        die("every prior bound must be (low, high) with high > low.")
    return bounds


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", action="store_true",
                    help="discard any existing chain for this fit order")
    args = ap.parse_args()

    if not os.path.exists(DATA_PATH):
        die(f"{DATA_PATH} not found -- run  python function_generator.py  first.")

    data = np.loadtxt(DATA_PATH, delimiter=",", skiprows=1)
    x, y, yerr = data[:, 0], data[:, 1], data[:, 2]
    with open(DATA_PATH, "rb") as fh:
        data_id = hashlib.sha256(fh.read()).hexdigest()[:16]

    fit_order = params.fit_order
    ndim = fit_order + 1 + int(params.fit_log_f)
    bounds = load_bounds(ndim, fit_order)
    nwalkers = params.nwalkers or max(2 * ndim, 32)
    if nwalkers <= ndim:
        die(f"nwalkers = {nwalkers} must exceed ndim = {ndim} (emcee requirement).")

    os.makedirs(params.results_dir, exist_ok=True)
    chain_path = os.path.join(params.results_dir, f"chain_fit{fit_order}.h5")

    labels = [f"c{k}" for k in range(fit_order + 1)]
    if params.fit_log_f:
        labels.append("log_f")

    print(f"\nfit order {fit_order}  ->  ndim = {ndim}, nwalkers = {nwalkers}")
    print(f"data: {len(x)} points from {DATA_PATH}  (data_id {data_id})")

    rng = np.random.default_rng(params.seed)
    if params.seed is not None:
        # emcee's moves draw from numpy's GLOBAL random state, not from `rng`,
        # so this line is what actually makes a run reproducible.
        np.random.seed(params.seed)
    backend = emcee.backends.HDFBackend(chain_path)

    resuming = False
    if os.path.exists(chain_path) and not args.fresh:
        with h5py.File(chain_path, "r") as fh:
            stored_id = fh.attrs.get("data_id", "")
            stored_id = stored_id.decode() if isinstance(stored_id, bytes) else str(stored_id)
        if backend.iteration == 0:
            pass
        elif stored_id != data_id:
            die(
                f"{chain_path} was run against a DIFFERENT dataset\n"
                f"       (stored data_id {stored_id}, current {data_id}).\n"
                f"       data/data.csv has been regenerated since that chain was made.\n"
                f"       Run with --fresh to start a new chain, or restore the old data."
            )
        elif tuple(int(v) for v in backend.shape) != (nwalkers, ndim):
            die(
                f"{chain_path} holds a chain of shape "
                f"{tuple(int(v) for v in backend.shape)}, but this run "
                f"wants {(nwalkers, ndim)}.\n       Run with --fresh, or restore the "
                f"params.py settings that produced it."
            )
        else:
            resuming = True

    if resuming:
        print(f"resuming {chain_path} at step {backend.iteration}, "
              f"appending {params.n_steps} more")
        with h5py.File(chain_path, "a") as fh:
            if "prior_bounds" not in fh.attrs:      # chain predates the stamp
                fh.attrs["prior_bounds"] = bounds
        start = None
    else:
        backend.reset(nwalkers, ndim)
        with h5py.File(chain_path, "a") as fh:
            fh.attrs["data_id"] = data_id
            fh.attrs["fit_order"] = fit_order
            fh.attrs["fit_log_f"] = int(params.fit_log_f)
            # Stored so compare.py can recover THIS run's prior volume even
            # after priors.py has been edited for a different fit order.
            fh.attrs["prior_bounds"] = bounds
        # Walkers start as uniform draws from the flat priors -- no least-squares
        # head start, so the trace plot shows a real burn-in.
        start = rng.uniform(bounds[:, 0], bounds[:, 1], size=(nwalkers, ndim))
        print(f"starting fresh: {nwalkers} walkers drawn uniformly from the priors")

    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, log_probability,
        args=(x, y, yerr, bounds, params.fit_log_f),
        backend=backend,
    )

    # emcee's HDFBackend appends to the file every iteration, so nothing is ever
    # lost; checkpoint_every controls how often we report progress and a running
    # autocorrelation estimate.
    state = start
    remaining = params.n_steps
    chunk_size = max(1, params.checkpoint_every)
    with tqdm(total=params.n_steps, desc="sampling", unit="step") as bar:
        while remaining > 0:
            chunk = min(chunk_size, remaining)
            state = sampler.run_mcmc(state, chunk, progress=False)
            remaining -= chunk
            bar.update(chunk)
            tau_now = safe_tau(sampler)
            bar.set_postfix({
                "acc": f"{np.mean(sampler.acceptance_fraction):.2f}",
                "tau": "n/a" if tau_now is None else f"{np.max(tau_now):.0f}",
            })

    n_total = sampler.iteration
    tau = safe_tau(sampler)
    burn, thin, tau_ok = burn_and_thin(tau, n_total)

    chain = sampler.get_chain(discard=burn, thin=thin)
    flat = sampler.get_chain(discard=burn, thin=thin, flat=True)
    if flat.shape[0] < 10:
        die(f"only {flat.shape[0]} samples survived burn-in ({burn}) and thinning "
            f"({thin}) out of {n_total} steps -- raise n_steps in params.py.")

    logl = np.array([log_likelihood(t, x, y, yerr, params.fit_log_f) for t in flat])
    best = flat[np.argmax(logl)]
    max_logl = float(logl.max())
    median = np.median(flat, axis=0)
    q16, q84 = np.percentile(flat, [16, 84], axis=0)

    x_curve, y_truth = load_truth_curve()
    plot_trace(sampler, labels, burn, fit_order)
    plot_corner(flat, labels, fit_order)
    plot_posterior(x, y, yerr, x_curve, y_truth, flat, best, median,
                   labels, fit_order, rng)
    write_summary(fit_order, ndim, nwalkers, n_total, labels, tau, tau_ok,
                  burn, thin, flat, best, max_logl, median, q16, q84,
                  logl, x, y, yerr, data_id, chain_path)

    print(f"\nchain:   {chain_path}  ({n_total} steps)")
    print(f"outputs: {params.results_dir}/[trace|corner|posterior|summary]_fit{fit_order}.*")
    print(f"tau (max) = {'n/a' if tau is None else f'{np.max(tau):.1f}'}   "
          f"burn-in = {burn}   thin = {thin}   samples = {flat.shape[0]}")
    print("CONVERGED" if tau_ok else
          "NOT CONVERGED -- chain is shorter than 50*tau; raise n_steps in params.py")


def safe_tau(sampler):
    try:
        tau = sampler.get_autocorr_time(tol=0)
    except Exception:
        return None
    if not np.all(np.isfinite(tau)) or np.any(tau <= 0):
        return None
    return tau


def burn_and_thin(tau, n_total):
    """emcee's recipe: discard 2*max(tau), thin by mean(tau)."""
    if tau is None:
        burn = params.burn_in if params.burn_in is not None else n_total // 2
        thin = params.thin if params.thin is not None else 1
        return int(burn), int(max(1, thin)), False

    tau_ok = bool(n_total > 50 * np.max(tau))
    burn = params.burn_in if params.burn_in is not None else int(2 * np.max(tau))
    thin = params.thin if params.thin is not None else int(max(1, np.mean(tau)))
    if burn >= n_total:
        burn = n_total // 2
    return int(burn), int(max(1, thin)), tau_ok


def load_truth_curve():
    if not os.path.exists(CURVE_PATH):
        return None, None
    curve = np.loadtxt(CURVE_PATH, delimiter=",", skiprows=1)
    return curve[:, 0], curve[:, 1]


def plot_trace(sampler, labels, burn, fit_order):
    full = sampler.get_chain()
    ndim = full.shape[2]
    fig, axes = plt.subplots(ndim, figsize=(9, 1.8 * ndim + 1), sharex=True,
                             squeeze=False)
    axes = axes[:, 0]
    for i in range(ndim):
        axes[i].plot(full[:, :, i], "k", alpha=0.25, lw=0.5)
        axes[i].axvline(burn, color="C3", ls="--", lw=1.2)
        axes[i].set_ylabel(labels[i])
        axes[i].set_xlim(0, full.shape[0])
    axes[-1].set_xlabel("step")
    axes[0].set_title(f"traces, fit order {fit_order}  "
                      f"(dashed red = burn-in discarded at {burn})")
    fig.tight_layout()
    fig.savefig(os.path.join(params.results_dir, f"trace_fit{fit_order}.png"), dpi=140)
    plt.close(fig)


def plot_corner(flat, labels, fit_order):
    fig = corner.corner(flat, labels=labels, quantiles=[0.16, 0.5, 0.84],
                        show_titles=True, title_fmt=".3g")
    fig.suptitle(f"posterior, fit order {fit_order}", y=1.0)
    fig.savefig(os.path.join(params.results_dir, f"corner_fit{fit_order}.png"), dpi=140)
    plt.close(fig)


def plot_posterior(x, y, yerr, x_curve, y_truth, flat, best, median,
                   labels, fit_order, rng):
    if x_curve is None:
        x_curve = np.linspace(x.min(), x.max(), 500)
    fig, ax = plt.subplots(figsize=(9, 5.5))

    idx = rng.choice(flat.shape[0], size=min(params.n_posterior_draws, flat.shape[0]),
                     replace=False)
    for j, i in enumerate(idx):
        ax.plot(x_curve, poly_model(flat[i], x_curve, params.fit_log_f),
                color="C0", alpha=0.06, lw=1,
                label=f"{len(idx)} posterior draws" if j == 0 else None)

    if y_truth is not None:
        ax.plot(x_curve, y_truth, "k-", lw=2, label="true curve")
    ax.plot(x_curve, poly_model(median, x_curve, params.fit_log_f),
            "C1--", lw=2, label="median fit")
    ax.plot(x_curve, poly_model(best, x_curve, params.fit_log_f),
            "C3-", lw=1.8, label="max-likelihood fit")
    ax.errorbar(x, y, yerr=yerr, fmt="o", ms=4, capsize=2, color="0.25",
                alpha=0.9, zorder=5, label="mock data")

    ax.set_xlim(x_curve.min(), x_curve.max())
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"posterior predictive, fit order {fit_order}")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(params.results_dir, f"posterior_fit{fit_order}.png"), dpi=140)
    plt.close(fig)


def write_summary(fit_order, ndim, nwalkers, n_total, labels, tau, tau_ok,
                  burn, thin, flat, best, max_logl, median, q16, q84,
                  logl, x, y, yerr, data_id, chain_path):
    n_data = len(x)
    resid = (y - poly_model(best, x, params.fit_log_f)) / yerr
    chi2 = float(np.sum(resid ** 2))
    dof = max(1, n_data - ndim)
    bic = ndim * np.log(n_data) - 2.0 * max_logl
    aic = 2.0 * ndim - 2.0 * max_logl

    L = []
    L.append("=" * 68)
    L.append(f" MCMC SUMMARY -- fit order {fit_order}")
    L.append("=" * 68)
    L.append(f" chain file      : {chain_path}")
    L.append(f" data_id         : {data_id}   ({n_data} points)")
    L.append(f" ndim            : {ndim}  (fit_order + 1"
             + (" + 1 for log_f)" if params.fit_log_f else ")"))
    L.append(f" nwalkers        : {nwalkers}")
    L.append(f" steps           : {n_total}")
    L.append("")
    L.append("-" * 68)
    L.append(" CONVERGENCE  (emcee rule of thumb: need N > 50*tau)")
    L.append("-" * 68)
    if tau is None:
        L.append(" tau could not be estimated -- the chain is far too short.")
        L.append(" STATUS: NOT CONVERGED")
    else:
        L.append(f" {'param':>8}  {'tau':>10}  {'N/tau':>10}  {'need':>10}  status")
        for lab, t in zip(labels, tau):
            ratio = n_total / t
            L.append(f" {lab:>8}  {t:10.2f}  {ratio:10.1f}  {50:10d}  "
                     f"{'ok' if ratio > 50 else 'TOO SHORT'}")
        L.append("")
        L.append(f" STATUS: {'CONVERGED' if tau_ok else 'NOT CONVERGED'}"
                 + ("" if tau_ok else "  -- raise n_steps in params.py and re-run "
                                      "(it resumes)"))
    L.append("")
    L.append(f" burn-in discarded : {burn}   (2 * max(tau))")
    L.append(f" thinning          : {thin}   (mean(tau))")
    L.append(f" posterior samples : {flat.shape[0]}")
    L.append("")
    L.append("-" * 68)
    L.append(" BEST FIT  (highest-likelihood sample in the chain)")
    L.append("-" * 68)
    L.append(f" max log-likelihood : {max_logl:.6g}")
    L.append(f" chi2               : {chi2:.6g}   (reduced: {chi2 / dof:.4g}, dof {dof})")
    L.append(f" BIC                : {bic:.6g}")
    L.append(f" AIC                : {aic:.6g}")
    L.append("")
    L.append(f" {'param':>8}  {'max-L':>14}  {'median':>14}  {'-1sigma':>12}  {'+1sigma':>12}")
    for i, lab in enumerate(labels):
        L.append(f" {lab:>8}  {best[i]:14.6g}  {median[i]:14.6g}  "
                 f"{median[i] - q16[i]:12.4g}  {q84[i] - median[i]:12.4g}")
    L.append("")
    L.append(" (No true values are listed here: the fit order may differ from the")
    L.append("  true order, so the parameters need not have true counterparts.")
    L.append("  Compare fits in x-y space with compare.py instead.)")
    L.append("=" * 68)

    path = os.path.join(params.results_dir, f"summary_fit{fit_order}.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
