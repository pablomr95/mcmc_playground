#!/usr/bin/env python3
"""Compare every completed MCMC run against the same dataset.

    python compare.py

Scans Results/chain_fit*.h5, and for each chain that was run against the
CURRENT data/data.csv reports:

  * goodness of fit      -- max log-likelihood, chi2/dof
  * information criteria -- BIC, AIC, AICc  (these COUNT parameters)
  * Bayesian evidence    -- ln Z via the Laplace approximation, with the
                            Occam factor broken out  (this WEIGHS them)

and overlays every median fit on the data next to the true curve.

See the "Reading the results" section of README.md for what the numbers mean
and why the evidence is approximated rather than computed exactly.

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
    text = render_tables(rows, truth, len(x), skipped)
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
        bounds = fh.attrs.get("prior_bounds", None)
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
    aic = 2.0 * ndim - 2.0 * max_logl
    dof_c = n_data - ndim - 1
    aicc = aic + (2.0 * ndim * (ndim + 1)) / dof_c if dof_c > 0 else float("inf")

    row = {
        "path": path, "fit_order": fit_order, "fit_log_f": fit_log_f,
        "ndim": ndim, "steps": n_total, "converged": converged,
        "max_logl": max_logl, "chi2": chi2,
        "chi2_red": chi2 / max(1, n_data - ndim),
        "bic": ndim * np.log(n_data) - 2 * max_logl,
        "aic": aic, "aicc": aicc,
        "best": best, "median": np.median(flat, axis=0),
        "railed": None,
    }
    row.update(laplace_evidence(flat, max_logl, bounds, ndim))
    if bounds is not None:
        row["railed"] = rail_check(flat, np.asarray(bounds, dtype=float))
    return row


def laplace_evidence(flat, max_logl, bounds, ndim):
    """Laplace (Gaussian) approximation to ln Z.

        ln Z ~= ln L_max  +  ln(posterior volume / prior volume)

    with the posterior volume taken as the Gaussian volume
    (2*pi)^(k/2) * |Sigma|^(1/2) built from the chain's own covariance, and
    the prior volume the product of the flat prior widths.

    Exact for a model linear in its parameters with fixed Gaussian errors and
    untruncated flat priors -- which is precisely the fit_log_f = False case
    here.  See README.md.
    """
    blank = {"ln_z": None, "ln_occam": None,
             "ln_prior_vol": None, "ln_post_vol": None}
    if bounds is None:
        return blank

    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (ndim, 2):
        return blank

    cov = np.atleast_2d(np.cov(flat, rowvar=False))
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0 or not np.isfinite(logdet):
        return blank

    ln_prior_vol = float(np.sum(np.log(bounds[:, 1] - bounds[:, 0])))
    ln_post_vol = 0.5 * ndim * np.log(2.0 * np.pi) + 0.5 * float(logdet)
    ln_occam = ln_post_vol - ln_prior_vol
    return {"ln_z": max_logl + ln_occam, "ln_occam": ln_occam,
            "ln_prior_vol": ln_prior_vol, "ln_post_vol": ln_post_vol}


def rail_check(flat, bounds, frac=0.01):
    """Names any parameter whose posterior is pressed against its prior edge.

    The Laplace evidence assumes the posterior falls to zero well inside the
    prior box; if it does not, ln Z is not trustworthy.
    """
    width = bounds[:, 1] - bounds[:, 0]
    lo_hit = (np.percentile(flat, 1, axis=0) - bounds[:, 0]) < frac * width
    hi_hit = (bounds[:, 1] - np.percentile(flat, 99, axis=0)) < frac * width
    return [i for i in range(flat.shape[1]) if lo_hit[i] or hi_hit[i]]


def _fmt(v, spec):
    return "n/a".rjust(int(spec.split(".")[0].lstrip(">"))) if v is None \
        else format(v, spec)


def render_tables(rows, truth, n_data, skipped):
    best_bic = min(r["bic"] for r in rows)
    best_aic = min(r["aic"] for r in rows)
    best_aicc = min(r["aicc"] for r in rows)
    have_z = [r for r in rows if r["ln_z"] is not None]
    best_z = max((r["ln_z"] for r in have_z), default=None)

    W = 100
    L = ["=" * W,
         " MODEL COMPARISON -- all fits against the same dataset",
         "=" * W]
    if truth:
        L.append(f" injected: order {truth['true_order']}, coefficients "
                 f"{[round(c, 4) for c in truth['coefficients']]}")
        L.append(f" data: {n_data} points, sigma = {truth['sigma']:.4g} "
                 f"({truth['noise_pct']:g}% of RMS)")
    L.append("")

    L.append(" [1] FIT QUALITY AND INFORMATION CRITERIA   (lower BIC/AIC/AICc is better)")
    L.append("-" * W)
    L.append(f" {'fit':>4} {'ndim':>5} {'steps':>8} {'conv':>6} {'max logL':>11} "
             f"{'chi2/dof':>9} {'BIC':>10} {'AIC':>10} {'AICc':>10}   best")
    for r in rows:
        marks = []
        if r["bic"] == best_bic:
            marks.append("BIC")
        if r["aic"] == best_aic:
            marks.append("AIC")
        if r["aicc"] == best_aicc:
            marks.append("AICc")
        L.append(f" {r['fit_order']:>4} {r['ndim']:>5} {r['steps']:>8} "
                 f"{('yes' if r['converged'] else 'NO'):>6} {r['max_logl']:>11.4f} "
                 f"{r['chi2_red']:>9.3f} {r['bic']:>10.3f} {r['aic']:>10.3f} "
                 f"{r['aicc']:>10.3f}   {' '.join(marks)}")
    L.append("")
    L.append(" max logL never gets worse as ndim grows, so it cannot choose a model on its")
    L.append(" own.  BIC = k*ln(n) - 2*logL charges ln(n) per parameter; AIC = 2k - 2*logL")
    L.append(" charges 2 and targets prediction rather than truth; AICc adds the small-sample")
    L.append(f" correction 2k(k+1)/(n-k-1), which matters at n = {n_data}.")
    L.append(" chi2/dof near 1 means the residuals match the quoted error bars.")
    L.append("")

    L.append(" [2] BAYESIAN EVIDENCE, LAPLACE APPROXIMATION   (higher ln Z is better)")
    L.append("-" * W)
    L.append(f" {'fit':>4} {'ndim':>5} {'max logL':>11} {'ln V_prior':>11} "
             f"{'ln V_post':>11} {'ln Occam':>10} {'ln Z':>11} {'d ln Z':>9}  verdict")
    for r in rows:
        if r["ln_z"] is None:
            L.append(f" {r['fit_order']:>4} {r['ndim']:>5} {r['max_logl']:>11.4f} "
                     f"{'n/a':>11} {'n/a':>11} {'n/a':>10} {'n/a':>11} {'n/a':>9}  "
                     f"chain has no stored priors -- re-run with --fresh")
            continue
        d = r["ln_z"] - best_z
        L.append(f" {r['fit_order']:>4} {r['ndim']:>5} {r['max_logl']:>11.4f} "
                 f"{r['ln_prior_vol']:>11.3f} {r['ln_post_vol']:>11.3f} "
                 f"{r['ln_occam']:>10.3f} {r['ln_z']:>11.3f} {d:>9.3f}  "
                 f"{jeffreys(d)}")
    L.append("")
    L.append(" ln Z = max logL + ln Occam,  where ln Occam = ln(V_post / V_prior) is the")
    L.append(" fraction of the prior volume the data left standing -- the automatic penalty")
    L.append(" for each parameter you added.  d ln Z is measured against the best model:")
    L.append("   0 to -1  inconclusive     -1 to -2.5  weak against     -2.5 to -5  strong")
    L.append("   below -5  decisive.  (d ln Z = -2.3 means 10:1 odds against.)")
    L.append("")
    L.append(" NOTE: ln Occam depends on the prior widths in priors.py.  Widening a prior")
    L.append(" you have no information about penalises that model more.  That is the method")
    L.append(" working, not a bug -- but it means ln Z is only as defensible as your priors.")

    warn = []
    if any(not r["converged"] for r in rows):
        warn.append(" Rows marked NO are not converged (N < 50*tau); their numbers are not")
        warn.append(" yet trustworthy.  Raise n_steps and re-run (it resumes).")
    for r in rows:
        if r["railed"]:
            names = ", ".join(f"c{i}" if i < r["fit_order"] + 1 else "log_f"
                              for i in r["railed"])
            warn.append(f" Fit order {r['fit_order']}: posterior is pressed against the prior"
                        f" edge in {names}.")
            warn.append("   Widen those bounds in priors.py and re-run: the fit is being")
            warn.append("   shaped by the prior, and its ln Z is not reliable.")
    if skipped:
        warn.append(" Skipped (run against different data): "
                    + ", ".join(os.path.basename(p) for p in skipped))
    if warn:
        L.append("")
        L.append(" WARNINGS")
        L.append("-" * W)
        L.extend(warn)
    L.append("=" * W)
    return "\n".join(L)


def jeffreys(d):
    if d >= -1e-9:
        return "best"
    d = abs(d)
    if d < 1:
        return "inconclusive"
    if d < 2.5:
        return "weak against"
    if d < 5:
        return "strong against"
    return "decisive against"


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
        tag = f"fit order {r['fit_order']}"
        tag += f" (ln Z {r['ln_z']:.1f})" if r["ln_z"] is not None \
            else f" (BIC {r['bic']:.1f})"
        ax.plot(x_curve, poly_model(r["median"], x_curve, r["fit_log_f"]),
                lw=1.8, ls="--", color=f"C{i % 9}", label=tag)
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
