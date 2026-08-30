# emcee playground

A small, self-contained sandbox for learning MCMC with
[emcee](https://emcee.readthedocs.io/en/stable/).

You inject a polynomial of a known order, the code makes noisy mock data from
it, and then you fit that data with a polynomial of **whatever order you
choose** — which need not be the order you injected. Fitting the same dataset
at several orders and comparing the posteriors is the point of the exercise.

The sampler never sees the true coefficients. It reads the noisy points and
nothing else.

---

## 1. Install

Everything runs on CPython 3.9+ and pure-pip dependencies. Pick your platform
and paste the whole block.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

If PowerShell refuses to run the activation script, allow it for this session
with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try again.

**Windows (cmd.exe)**

```bat
py -m venv .venv
.venv\Scripts\activate.bat
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

---

## 2. Make some data

```bash
python function_generator.py
```

It asks for the polynomial order, then one coefficient per power (ascending:
`c0 + c1*x + c2*x^2 + ...`), then the number of points, the x range, the noise
level, and the prior width. Press Enter to take any default.

Every prompt has a flag if you would rather not be asked:

```bash
python function_generator.py --order 3 --coeffs 2,-1,0.5,-0.03 --n-points 50 --x-min 0 --x-max 10 --noise-pct 10
```

The noise is **constant**: `sigma = noise_pct% x rms(true curve)`, the same
value for every point. It is deliberately *not* a percentage of `|y|` per
point — a polynomial crossing zero would then have `sigma -> 0` there and the
Gaussian likelihood would diverge.

This writes:

| file | what it is |
|---|---|
| `data/data.csv` | `x, y, yerr` — **the only file the likelihood reads** |
| `data/truth_curve.csv` | 500 noiseless points of the true curve, for drawing |
| `data/truth.json` | true order and coefficients — read by `compare.py`, never by the sampler |
| `priors.py` | flat prior bounds at the true order, **for you to edit** |
| `Results/mock_data.png` | look at it before you fit anything |

---

## 3. Choose what to fit

Open `params.py` and set `fit_order`. This is the order the MCMC fits, and it
is free to disagree with what you injected.

```
ndim = fit_order + 1          an order-N polynomial has N+1 coefficients
ndim = fit_order + 2          if fit_log_f is also True
```

`priors.py` must have exactly one bound per sampled parameter. The generator
wrote it at the *true* order, so changing `fit_order` means adding or removing
entries — by design. If they disagree the run stops and tells you both numbers.

For coefficients with no injected value, a good rule for the bound on `c_k` is
"how big can this coefficient be before its term dominates the data?", i.e.
roughly `|c_k| < y_scale / x_max**k`.

---

## 4. Run it

```bash
python run_mcmc.py
```

Walkers start as **uniform draws from your priors** — no least-squares head
start — so the trace plot shows a real burn-in. Progress, acceptance fraction
and a running autocorrelation estimate print as it goes.

Re-running **resumes** the existing chain and appends `n_steps` more, which is
how you fix a run that came back `NOT CONVERGED`. Use `--fresh` to start over.

Outputs, suffixed by the *fit* order:

| file | what it shows |
|---|---|
| `Results/trace_fitN.png` | every walker per parameter, burn-in marked |
| `Results/corner_fitN.png` | the posterior, with 16/50/84 quantiles |
| `Results/posterior_fitN.png` | data, true curve, max-L fit, median fit, 100 posterior draws |
| `Results/summary_fitN.txt` | tau per parameter, convergence verdict, best fit, BIC/AIC |
| `Results/chain_fitN.h5` | the full chain, resumable |

There are **no truth lines on the corner or trace plots**. When the fit order
differs from the true order the parameters have no true counterparts, so truth
is only ever shown where it is always meaningful: as a curve in x–y space.

### Convergence

The summary reports the integrated autocorrelation time `tau` for each
parameter and checks emcee's rule of thumb, `N > 50 x tau`. Burn-in discards
`2 x max(tau)` and thinning uses `mean(tau)`; override either in `params.py`.
A chain shorter than 50 tau is stamped `NOT CONVERGED` — raise `n_steps` and
re-run, it picks up where it left off.

---

## 5. Compare orders

Fit the same data at several orders, then:

```bash
python compare.py
```

It tabulates every chain that was run against the current dataset and overlays
their median fits. A real run, order-3 data fit at orders 1 through 5:

```
  fit  ndim    steps   conv     max logL       chi2  chi2/dof         BIC         AIC
    1     2    20000    yes     -65.0735     69.996     1.458     137.971     134.147
    2     3    20000    yes     -59.0132     57.875     1.231     129.762     124.026
    3     4    20000    yes     -43.9958     27.840     0.605     103.640      95.992  <- best BIC/AIC
    4     5    20000    yes     -43.9133     27.675     0.615     107.387      97.827
    5     6    20000    yes     -43.9031     27.655     0.629     111.278      99.806
```

Max log-likelihood never gets worse as you add parameters — orders 4 and 5 beat
order 3 on it, by a hair. That is exactly why likelihood alone cannot choose a
model. `BIC = k ln(n) - 2 lnL` and `AIC = 2k - 2 lnL` charge for each parameter
and both recover the truth.

---

## Files

| file | role |
|---|---|
| `model.py` | the polynomial, flat prior, Gaussian likelihood, posterior — defined once |
| `function_generator.py` | makes the mock dataset and the starting `priors.py` |
| `params.py` | your settings; no script ever writes to it |
| `priors.py` | generated once, then yours to edit |
| `run_mcmc.py` | sample, diagnose, plot, summarise |
| `compare.py` | model comparison across fit orders |

## Things to try

- Fit one order below and one above the truth, then read `comparison.txt`.
- Cut `n_points` to 10 and watch the posterior widen.
- Push `noise_pct` to 50 and see whether BIC still finds the true order.
- Set `n_steps = 200` and watch the `NOT CONVERGED` machinery fire.
- Set `nwalkers = 2 * ndim` exactly (emcee's minimum) and compare `tau`.
- Turn on `fit_log_f` and add one entry to `priors.py`: the sampler asks whether
  the error bars were underestimated. On data generated with honest errors it
  drives `log_f` to very negative values — and `tau` grows sharply, because the
  extra parameter is correlated with everything.

## Notes

- **Not parallelised, on purpose.** A polynomial likelihood on 50 points takes
  microseconds; `multiprocessing` costs milliseconds per step in inter-process
  communication, so a pool would make these runs *slower*. Parallelise when the
  likelihood is expensive, not by reflex.
- **Two safety checks.** A chain is refused if `data/data.csv` has changed since
  it was made (so two different posteriors never get mixed in one file), or if
  its shape no longer matches your settings. Both suggest `--fresh`.
- **High orders are hard.** Raw powers of `x` are strongly correlated, so `tau`
  climbs quickly with order: on the reference run it was ~35 at order 3 and ~95
  at order 5. That is honest MCMC behaviour, not a bug.
