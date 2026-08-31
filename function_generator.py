#!/usr/bin/env python3
"""Generate a mock polynomial dataset for the MCMC to fit.

Interactive by default -- just run

    python function_generator.py

and press Enter to accept any default.  Every prompt has a matching flag
(--order, --coeffs, ...) if you would rather script it.

Writes
    data/data.csv          x, y, yerr        <- the only file the likelihood sees
    data/truth_curve.csv   dense noiseless (x, y) of the true polynomial
    data/truth.json        true order, coefficients, metadata  (NOT read by the sampler)
    priors.py              flat prior bounds at the TRUE order, for you to edit
    results/mock_data.png  visual check of what you just made
"""

import argparse
import hashlib
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import params

DATA_DIR = "data"
CURVE_POINTS = 500


def ask(text, default, cast=float):
    """Prompt with a default; bare Enter accepts it."""
    while True:
        raw = input(f"{text} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            return cast(raw)
        except ValueError:
            print(f"  could not read that as {cast.__name__}, try again")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", type=int, help="true polynomial order")
    ap.add_argument("--coeffs", type=str,
                    help="comma-separated coefficients, ASCENDING: c0,c1,c2,...")
    ap.add_argument("--n-points", type=int, help="number of data points")
    ap.add_argument("--x-min", type=float)
    ap.add_argument("--x-max", type=float)
    ap.add_argument("--noise-pct", type=float,
                    help="noise as a percent of the RMS of the true curve")
    ap.add_argument("--prior-factor", type=float,
                    help="flat priors span truth +/- factor*|truth|")
    ap.add_argument("--seed", type=int, default=params.seed)
    args = ap.parse_args()

    interactive = args.order is None or args.coeffs is None

    if interactive:
        print("\n=== mock polynomial data generator ===\n")

    order = args.order if args.order is not None else ask("polynomial order", 3, int)
    if order < 0:
        raise SystemExit("order must be >= 0")

    if args.coeffs is not None:
        coeffs = np.array([float(c) for c in args.coeffs.split(",")])
        if len(coeffs) != order + 1:
            raise SystemExit(
                f"--order {order} needs {order + 1} coefficients, got {len(coeffs)}"
            )
    else:
        print(f"\nan order-{order} polynomial has {order + 1} coefficients "
              f"(ascending powers of x)")
        coeffs = np.array([ask(f"  c{k}  (coefficient of x^{k})", 1.0)
                           for k in range(order + 1)])

    n_points = args.n_points if args.n_points is not None else ask("number of data points", 50, int)
    x_min = args.x_min if args.x_min is not None else ask("x min", 0.0)
    x_max = args.x_max if args.x_max is not None else ask("x max", 10.0)
    noise_pct = args.noise_pct if args.noise_pct is not None else ask(
        "noise, as percent of the curve's RMS", 10.0)
    prior_factor = args.prior_factor if args.prior_factor is not None else ask(
        "prior width factor (bounds = truth +/- factor*|truth|)", 10.0)

    if x_max <= x_min:
        raise SystemExit("x max must be greater than x min")
    if n_points < order + 2:
        raise SystemExit(f"need at least {order + 2} points to constrain an order-{order} fit")

    rng = np.random.default_rng(args.seed)

    x = np.linspace(x_min, x_max, n_points)
    y_true = np.polyval(coeffs[::-1], x)

    # Constant sigma, set from the RMS of the true curve.  Deliberately NOT a
    # percentage of |y| per point: a polynomial crossing zero would give
    # sigma -> 0 there and the Gaussian likelihood would diverge.
    rms = float(np.sqrt(np.mean(y_true ** 2)))
    sigma = (noise_pct / 100.0) * rms
    if sigma <= 0:
        raise SystemExit("noise came out as zero -- are all coefficients zero?")
    y = y_true + rng.normal(0.0, sigma, size=n_points)
    yerr = np.full(n_points, sigma)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(params.results_dir, exist_ok=True)

    data_path = os.path.join(DATA_DIR, "data.csv")
    np.savetxt(data_path, np.column_stack([x, y, yerr]),
               delimiter=",", header="x,y,yerr", comments="", fmt="%.10g")

    x_curve = np.linspace(x_min, x_max, CURVE_POINTS)
    np.savetxt(os.path.join(DATA_DIR, "truth_curve.csv"),
               np.column_stack([x_curve, np.polyval(coeffs[::-1], x_curve)]),
               delimiter=",", header="x,y", comments="", fmt="%.10g")

    with open(data_path, "rb") as fh:
        data_id = hashlib.sha256(fh.read()).hexdigest()[:16]

    with open(os.path.join(DATA_DIR, "truth.json"), "w") as fh:
        json.dump({
            "true_order": order,
            "coefficients": coeffs.tolist(),
            "x_min": x_min, "x_max": x_max, "n_points": n_points,
            "noise_pct": noise_pct, "sigma": sigma, "rms": rms,
            "seed": args.seed, "data_id": data_id,
        }, fh, indent=2)

    write_priors(coeffs, prior_factor, order)
    plot_mock_data(x, y, yerr, x_curve, coeffs, order, sigma, noise_pct)

    print(f"\nwrote {data_path}  ({n_points} points, sigma = {sigma:.4g})")
    print(f"wrote {DATA_DIR}/truth_curve.csv, {DATA_DIR}/truth.json  (data_id {data_id})")
    print(f"wrote priors.py  ({order + 1} flat bounds, factor {prior_factor:g})")
    print(f"wrote {params.results_dir}/mock_data.png")
    print(f"\nnext: set  fit_order = {order}  in params.py for the matched fit,")
    print("      then  python run_mcmc.py")
    print("      (then try other fit orders and run compare.py)")


def write_priors(coeffs, factor, order):
    """Flat bounds bracketing each injected coefficient."""
    lines = [
        '"""Flat (uniform) prior bounds -- EDIT ME.',
        "",
        f"Auto-generated by function_generator.py for an order-{order} injection,",
        f"as truth +/- {factor:g}*|truth| (absolute +/-10 where a coefficient is ~0).",
        "",
        "BOUNDS must have exactly ndim entries, where",
        "    ndim = params.fit_order + 1   (+1 more if params.fit_log_f)",
        "so if you change fit_order you must add or remove entries here.",
        '"""',
        "",
        "BOUNDS = [",
    ]
    for k, c in enumerate(coeffs):
        span = factor * abs(c) if abs(c) > 1e-12 else 10.0
        lines.append(f"    ({c - span:.6g}, {c + span:.6g}),"
                     f"    # c{k}  (x^{k})   injected: {c:g}")
    lines += [
        "]",
        "",
        "# Used only when params.fit_log_f is True; appended to BOUNDS automatically.",
        "LOG_F_BOUNDS = (-10.0, 1.0)",
        "",
    ]
    with open("priors.py", "w") as fh:
        fh.write("\n".join(lines))


def plot_mock_data(x, y, yerr, x_curve, coeffs, order, sigma, noise_pct):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_curve, np.polyval(coeffs[::-1], x_curve), "k-", lw=2,
            label=f"true curve (order {order})")
    ax.errorbar(x, y, yerr=yerr, fmt="o", ms=4, capsize=2, color="C0",
                alpha=0.8, label="mock data")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"mock data: order {order}, {len(x)} points, "
                 f"sigma = {sigma:.3g} ({noise_pct:g}% of RMS)")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(params.results_dir, "mock_data.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
