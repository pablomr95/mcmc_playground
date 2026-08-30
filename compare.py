#!/usr/bin/env python3
"""Compare every completed MCMC run against the same dataset.

    python compare.py

Scans Results/chain_fit*.h5, and for each chain that was run against the
CURRENT data/data.csv it reports the max log-likelihood, chi-squared, BIC and
AIC, then overlays every median fit on the data next to the true curve.

The point: max log-likelihood always improves as you add coefficients.
BIC and AIC penalise that.  Reading the table next to the overlay plot is
how you decide which order actually describes the data.

Outputs:
    Results/comparison.txt
    Results/comparison.png
"""

import glob
import hashlib
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import emcee
import h5py

import params
from model import log_likelihood, poly_model

DATA_PATH = os.path.join("data", "data.csv")
CURVE_PATH = os.path.join("data", "truth_curve.csv")
TRUTH_PATH = os.path.join("data", "truth.json")


def main():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(f"{DATA_PATH} not found -- run function_generator.py first.")

    data = np.loadtxt(DATA_PATH, delimiter=",", skiprows=1)
    x, y, yerr = data[:, 0], data[:, 1], data[:, 2]
    with open(DATA_PATH, "rb") as fh:
        data_id = hashlib.sha256(fh.read()).hexdigest()[:16]

    truth = {}
    if os.path.exists(TRUTH_PATH):
        with open(TRUTH_PATH) as fh:
            truth = json.load(fh)

    chains = sorted(glob.glob(os.path.join(params.results_dir, "chain_fit*.h5")))
    if not chains:
        raise SystemExit(f"no chains found in {params.results_dir}/ -- run run_mcmc.py first.")

    rows, skipped = [], []
    for path in chains:
        row = summarize_chain(path, x, y, yerr, data_id)
        (rows if row is not None else skipped).append(row if row is not None else path)

    if not rows:
        raise SystemExit("no chain matches the current data/data.csv "
                         "(all were run against different data).")

    rows.sort(key=lambda r: r["fit_order"])
    text = render_table(rows, truth, len(x), skipped)
    print(text)
    out_txt = os.path.join(params.results_dir, "comparison.txt")
    with open(out_txt, "w") as fh:
        fh.write(text + "\n")

    plot_overlay(x, y, yerr, rows, truth)
    print(f"wrote {out_txt}")
    print(f"wrote {os.path.join(params.results_dir, 'comparison.png')}")


def summarize_chain(path, x, y, yerr, data_id):
    with h5py.File(path, "r") as fh:
        stored = fh.attrs.get("data_id", "")
        stored = stored.decode() if isinstance(stored, bytes) else str(stored)
        fit_order = int(fh.attrs.get("fit_order", -1))
        fit_log_f = bool(int(fh.attrs.get("fit_log_f", 0)))
    if stored != data_id:
        return None

    backend = emcee.backends.HDFBackend(path, read_only=True)
    if backend.iteration == 0:
        return None

    n_total = backend.iteration
    try:
        tau = backend.get_autocorr_time(tol=0)
        tau = tau if np.all(np.isfinite(tau)) and np.all(tau > 0) else None
    except Exception:
        tau = None

    if tau is None:
        burn, thin, converged = n_total // 2, 1, False
    else:
        burn = min(int(2 * np.max(tau)), n_total // 2)
        thin = int(max(1, np.mean(tau)))
        converged = bool(n_total > 50 * np.max(tau))

    flat = backend.get_chain(discard=burn, thin=thin, flat=True)
    logl = np.array([log_likelihood(t, x, y, yerr, fit_log_f) for t in flat])
    best = flat[np.argmax(logl)]
    max_logl = float(logl.max())
    ndim = flat.shape[1]
    n_data = len(x)

    chi2 = float(np.sum(((y - poly_model(best, x, fit_log_f)) / yerr) ** 2))
    return {
        "path": path, "fit_order": fit_order, "fit_log_f": fit_log_f,
        "ndim": ndim, "steps": n_total, "converged": converged,
        "max_logl": max_logl, "chi2": chi2,
        "chi2_red": chi2 / max(1, n_data - ndim),
        "bic": ndim * np.log(n_data) - 2 * max_logl,
        "aic": 2 * ndim - 2 * max_logl,
        "best": best, "median": np.median(flat, axis=0),
    }


def render_table(rows, truth, n_data, skipped):
    best_bic = min(r["bic"] for r in rows)
    best_aic = min(r["aic"] for r in rows)

    L = ["=" * 92,
         " MODEL COMPARISON -- all fits against the same dataset",
         "=" * 92]
    if truth:
        L.append(f" injected: order {truth['true_order']}, coefficients "
                 f"{[round(c, 4) for c in truth['coefficients']]}")
        L.append(f" data: {n_data} points, sigma = {truth['sigma']:.4g} "
                 f"({truth['noise_pct']:g}% of RMS)")
        L.append("")
    L.append(f" {'fit':>4} {'ndim':>5} {'steps':>8} {'conv':>6} {'max logL':>12} "
             f"{'chi2':>10} {'chi2/dof':>9} {'BIC':>11} {'AIC':>11}")
    L.append("-" * 92)
    for r in rows:
        flag = ""
        if abs(r["bic"] - best_bic) < 1e-9:
            flag += "  <- best BIC"
        if abs(r["aic"] - best_aic) < 1e-9:
            flag += "  <- best AIC"
        L.append(f" {r['fit_order']:>4} {r['ndim']:>5} {r['steps']:>8} "
                 f"{('yes' if r['converged'] else 'NO'):>6} {r['max_logl']:>12.4f} "
                 f"{r['chi2']:>10.3f} {r['chi2_red']:>9.3f} "
                 f"{r['bic']:>11.3f} {r['aic']:>11.3f}{flag}")
    L.append("-" * 92)
    L.append(" max logL never gets worse as ndim grows -- that is why it cannot pick a")
    L.append(" model on its own.  BIC = k*ln(n) - 2*logL and AIC = 2k - 2*logL charge for")
    L.append(" each parameter; lower is better.  chi2/dof near 1 means the residuals are")
    L.append(" consistent with the quoted error bars.")
    if any(not r["converged"] for r in rows):
        L.append("")
        L.append(" WARNING: rows marked NO are not converged (N < 50*tau); their numbers")
        L.append("          are not yet trustworthy.  Raise n_steps and re-run (it resumes).")
    if skipped:
        L.append("")
        L.append(" skipped (run against different data): "
                 + ", ".join(os.path.basename(p) for p in skipped))
    L.append("=" * 92)
    return "\n".join(L)


def plot_overlay(x, y, yerr, rows, truth):
    if os.path.exists(CURVE_PATH):
        curve = np.loadtxt(CURVE_PATH, delimiter=",", skiprows=1)
        x_curve, y_truth = curve[:, 0], curve[:, 1]
    else:
        x_curve, y_truth = np.linspace(x.min(), x.max(), 500), None

    fig, ax = plt.subplots(figsize=(9.5, 6))
    if y_truth is not None:
        label = "true curve"
        if truth:
            label += f" (order {truth['true_order']})"
        ax.plot(x_curve, y_truth, "k-", lw=2.5, zorder=4, label=label)
    for i, r in enumerate(rows):
        ax.plot(x_curve, poly_model(r["median"], x_curve, r["fit_log_f"]),
                lw=1.8, ls="--", color=f"C{i % 9}",
                label=f"fit order {r['fit_order']} (BIC {r['bic']:.1f})")
    ax.errorbar(x, y, yerr=yerr, fmt="o", ms=4, capsize=2, color="0.3",
                alpha=0.85, zorder=5, label="mock data")
    ax.set_xlim(x_curve.min(), x_curve.max())
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("median fit at each order vs the injected truth")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(params.results_dir, "comparison.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
