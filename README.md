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
their median fits. It reads each chain's stored prior bounds out of the `.h5`
file, so it works no matter what `priors.py` says by the time you run it.

---

## 6. Reading the results

Answer three questions in order. Skipping ahead wastes your time.

### a. Did the chain converge?

`summary_fitN.txt` reports `tau` per parameter and checks `N > 50 x tau`.
Anything stamped `NOT CONVERGED` is a number you have not earned yet — raise
`n_steps` and re-run (it resumes). `compare.py` marks such rows `NO` in the
`conv` column and warns at the bottom.

Then look at `trace_fitN.png`. Walkers should look like a fuzzy band of
constant width after the dashed burn-in line. A slow drift, or a walker stuck
off on its own, means the chain has not mixed no matter what `tau` says.

### b. Does the model fit at all?

`chi2/dof` should sit near 1. Well above 1 means the model cannot reach the
data given the quoted error bars (underfitting). Well below 1 means you are
fitting the noise, or the errors are overstated.

Then look at `posterior_fitN.png`. If the true curve leaves the band of
posterior draws anywhere, that order cannot represent the truth — no summary
statistic makes that acceptable.

### c. Which order should you believe?

This is the part where **the number of parameters has to be paid for**, and
`compare.py` gives you two independent ways of charging for it.

**Table 1 — information criteria.** These *count* parameters:

```
  fit  ndim    steps   conv    max logL  chi2/dof        BIC        AIC       AICc
    1     2    20000    yes    -65.0735     1.458    137.971    134.147    134.402
    2     3    20000    yes    -59.0136     1.231    129.763    124.027    124.549
    3     4    20000    yes    -43.9977     0.605    103.644     95.995     96.884
    4     5    20000    yes    -43.9104     0.615    107.381     97.821     99.185
    5     6    20000    yes    -43.8836     0.628    111.239     99.767    101.721
```

Max log-likelihood climbs monotonically — orders 4 and 5 beat the true order 3
on it, by hundredths — which is exactly why likelihood alone cannot choose a
model. The criteria each add a penalty:

| | formula | charges per parameter | targets |
|---|---|---|---|
| BIC | `k ln(n) - 2 lnL` | `ln(n)` = 3.9 at n=50 | recovering the true model |
| AIC | `2k - 2 lnL` | 2 | out-of-sample prediction |
| AICc | `AIC + 2k(k+1)/(n-k-1)` | 2, plus a small-sample correction | prediction, when `n` is not >> `k` |

AIC is the most permissive and drifts toward larger models as `n` grows. AICc
is the one to quote at `n = 50`: the correction is ~2 units at `k = 6`, not
negligible. All three charge a *fixed* price per parameter regardless of
whether the data says anything about it.

### The Bayesian evidence, and why table 2 approximates it

The quantity that answers "which model does this data support" properly is the
**evidence** (marginal likelihood) of model `M`:

```
Z = P(D | M) = ∫ L(θ) π(θ) d^k θ
```

the likelihood averaged over the *whole* prior, not maximised over it. Two
models are compared by the Bayes factor `Z1 / Z2`. Nothing is counted: a
parameter is charged for exactly as much as it widened the space of predictions
the model could have made.

**Why we cannot compute it directly here.** Three reasons, all fatal:

1. **MCMC never sees `Z`.** emcee samples a distribution proportional to
   `L(θ)π(θ)`, and the proportionality constant — which is `Z` — cancels out of
   every accept/reject decision. The chain contains no information about it.
2. **Reweighting the chain does not recover it.** The harmonic-mean estimator
   of `Z` from posterior samples is famously unusable: its variance is infinite
   in general, and it silently returns a confident wrong answer.
3. **Brute force does not scale.** Grid quadrature over `k` dimensions costs
   `N^k` evaluations — at 6 parameters and 100 points per axis, 10^12 likelihood
   calls for one number.

Getting `Z` honestly means a different algorithm: nested sampling
([dynesty](https://dynesty.readthedocs.io/), [UltraNest](https://johannesbuchner.github.io/UltraNest/))
or thermodynamic integration with parallel tempering. emcee is not one of those,
and bolting one on would double the size of this playground.

**The Laplace approximation.** Expand `ln[L(θ)π(θ)]` to second order about its
peak `θ*`. The integral of a Gaussian is analytic, which gives

```
Z  ~=  L_max  x  π(θ*)  x  (2π)^(k/2) |Σ|^(1/2)
```

and with flat priors, `π(θ*) = 1 / V_prior`, so

```
ln Z  ~=  ln L_max  +  ln( V_post / V_prior )

     V_post  = (2π)^(k/2) |Σ|^(1/2)      Σ = posterior covariance
     V_prior = Π_k (high_k - low_k)      the flat prior box
```

Every ingredient is something the run already has: `L_max` from the chain's best
sample, `Σ` from the chain's sample covariance, and `V_prior` from the bounds
stamped into the `.h5` file. That is what table 2 prints, column by column.

**Why the approximation is adequate here.** The polynomial is **linear in its
parameters** — `y = Σ c_k x^k` is a linear function of the `c_k`. With fixed
Gaussian errors, `ln L` is then *exactly* a quadratic form in `θ`, so with flat
priors the posterior is *exactly* a multivariate Gaussian. The second-order
expansion is not throwing anything away: it is the exact function. For
`fit_log_f = False` the only error left is truncation, where the prior box clips
the Gaussian's tails — and `compare.py` explicitly checks for that, warning if
any posterior is pressed against a prior edge.

It stops being exact in two cases, both of which the playground can produce:

- **`fit_log_f = True`.** `log f` enters the likelihood nonlinearly, so the
  posterior is only approximately Gaussian. Usually still a decent estimate.
- **A railed posterior.** If the data has not pulled a parameter away from its
  prior edge, the Gaussian is clipped, `Σ` is understated, and `ln Z` is not
  trustworthy. Widen the bound and re-run — you will see the warning.

**How it relates to BIC.** They are the same calculation. Take the Laplace
result, assume `n` is large so that `ln|Σ| -> -k ln(n)`, and then discard the
prior term entirely, and you get `-2 ln Z ~= k ln(n) - 2 ln L_max = BIC`. So BIC
is a prior-free, large-`n` shortcut to the evidence. That is why the two usually
agree on the ranking — and it names precisely what BIC throws away: **how much
prior volume each extra parameter was allowed to roam over**.

**Table 2 — the evidence:**

```
  fit  ndim    max logL  ln V_prior   ln V_post   ln Occam        ln Z
    1     2    -65.0735       6.685      -3.785    -10.469     -75.543
    2     3    -59.0136       8.987      -7.188    -16.176     -75.189
    3     4    -43.9977       8.476     -11.545    -20.021     -64.019
    4     5    -43.9104       6.174     -16.854    -23.028     -66.938
    5     6    -43.8836       1.569     -23.333    -24.902     -68.786
```

`ln Occam = ln(V_post / V_prior)` is the fraction of the prior volume the data
left standing — the automatic penalty. Read across the order-3 row: the fit
earned `-44.00` in likelihood and paid `-20.02` in Occam factor, for
`ln Z = -64.02`. Order 5 earns almost the same likelihood (`-43.88`, better by
0.11) but pays `-24.90`, and loses.

### Why `ln Z` is negative

Every `ln Z` in the table is around −65, and that is neither a bug nor a bad
result. Two independent things push it down, and neither carries any meaning
about model quality.

**1. `max logL` is the log of a probability *density* over 50 points.** Expand
the Gaussian log-likelihood:

```
ln L_max = -0.5 * chi2  -  0.5 * n * ln(2 pi sigma^2)
         =    -13.92    -           30.08              =  -44.00
```

The second term has nothing to do with fit quality — it is the normalisation
every Gaussian carries. At `sigma = 0.728`, the peak density of one point is
`1/sqrt(2 pi sigma^2) = 0.548` per unit `y`. That is less than 1, so its log is
negative (−0.60), and there are 50 of them: −30.08 before a single residual is
considered. The fit itself only contributes the −13.92.

This is a *density*, so its size is a statement about units, not about
plausibility. Measure `y` in units 100x smaller and `sigma` becomes 72.8, the
per-point density becomes 0.0055, and `ln L_max` drops by another 230 — on
identical data and an identical fit.

**2. `ln Occam` is the log of a fraction, so it can only subtract.** The data
can only ever *shrink* the prior box: `V_post <= V_prior`, so
`ln(V_post/V_prior) <= 0` always. Here that is −20.02, and it necessarily gets
more negative as you add parameters. An Occam factor is a penalty; a penalty
that helped you would not be one.

Together: `ln Z = -44.00 + (-20.02) = -64.02`. A positive `ln Z` would be no
more encouraging — it would just mean your `y` values happened to be small
numbers.

**Which is why only differences matter.** On its own `Z = P(D|M)` is a
probability density over the data, carrying units of `y^-n`; change your data
from metres to centimetres and every `ln Z` shifts by the same constant.
Evidence enters a real decision only as a **Bayes factor**, the ratio `Z1/Z2`,
whose logarithm is the difference `ln Z1 - ln Z2`. Every constant common to the
models — units included — cancels there.

So subtract two rows to compare them. Order 3 against order 5:
`-64.019 - (-68.786) = 4.77`, i.e. odds of `e^4.77 = 118:1` in favour of the
true order. The conventional reading of those differences (the Jeffreys scale):

| `ln Z` difference | odds | reading |
|---|---|---|
| 0 to 1 | up to 2.7:1 | inconclusive |
| 1 to 2.5 | up to 12:1 | weak |
| 2.5 to 5 | up to 150:1 | strong |
| above 5 | better than 150:1 | decisive |

On that scale both order 4 (`2.92`) and order 5 (`4.77`) are strongly
disfavoured against the true order 3. The evidence separates them far more
sharply than BIC does — `d BIC = 3.7` for order 4, versus `2 x` the `ln Z` gap
`= 5.8` — because it also charges orders 4 and 5 for the prior volume their
extra coefficients were given.

**The catch, stated plainly.** `ln Occam` depends on the prior widths in
`priors.py`. Widen the bound on a coefficient you know nothing about, and you
penalise that model more. This is not a defect — a model that could have
predicted more things gets less credit for fitting the one thing you saw — but
it does mean **your `ln Z` is only as defensible as your priors**. BIC and AIC
dodge this by ignoring priors, which is not the same as being right. If a prior
bound is arbitrary, say so, and check whether the ranking survives changing it.

---

## Glossary

Terms and abbreviations used in the outputs, in the order you meet them.

### Sampling

**walker** — one of the ensemble's parallel positions in parameter space. emcee
proposes each walker's next move by reference to the *other* walkers, which is
why `nwalkers` must exceed `ndim`, and why too few walkers mix badly.

**step** (iteration) — one update of the whole ensemble. A run of `N` steps with
`W` walkers holds `N x W` samples before burn-in and thinning.

**ndim**, also written **k** — the number of parameters being sampled:
`fit_order + 1`, plus 1 more if `fit_log_f` is on.

**n** — the number of *data points* (50 by default). Do not confuse with `N`,
the number of steps.

**flat prior** (uniform prior) — `π(θ)` is a nonzero constant inside a box and
zero outside. All this playground uses. Written `(low, high)` per parameter in
`priors.py`.

**posterior** — what the chain samples: `P(θ|D) ∝ L(θ) π(θ)`. With flat priors
the posterior is just the likelihood, truncated at the prior box.

**burn-in** — the opening stretch of the chain, discarded, covering the walkers'
journey from where they started to where the posterior actually is.

**tau** (`τ`, integrated autocorrelation time) — roughly how many steps a walker
must take before it yields a genuinely new, independent sample. `N/tau` is the
effective number of independent samples per walker. Large `tau` means a chain
that is long but not informative.

**thinning** — keeping only every `tau`-th sample, so what remains is close to
independent.

**acceptance fraction** — the share of proposed moves accepted. For emcee's
default stretch move, roughly 0.2–0.5 is healthy; near 0 or near 1 means the
sampler is struggling.

**max logL** — the highest log-likelihood found anywhere in the chain, and the
parameter vector that achieved it. Reported as the "best fit".

**MAP** (maximum a posteriori) — the peak of the posterior. With flat priors and
a peak inside the bounds this is the *same* vector as max-logL, which is why
this playground uses the two interchangeably.

**posterior predictive** — curves built from parameter vectors drawn at random
from the posterior. The spread of those curves is the model's uncertainty
expressed in data space rather than parameter space.

**log_f** — optional nuisance parameter for underestimated error bars:
`sigma_eff^2 = yerr^2 + f^2 * model^2`. Sampled as `log f` because `f` spans
orders of magnitude. Strongly negative means "the quoted errors were fine".

**backend** — the HDF5 (`.h5`) file emcee appends the chain to as it runs. It is
what makes a run resumable.

### Model comparison

**chi2/dof** — `Σ((y - model)/yerr)^2` divided by `n - k`. Near 1 means the
residuals are the size the error bars claim. Much greater: underfitting. Much
less: fitting noise, or overstated errors.

**BIC** — *Bayesian Information Criterion*, `k ln(n) - 2 ln L_max`. Lower is
better. Despite the name it is not fully Bayesian: it is a large-`n` limit of
the evidence with the prior thrown away. Penalty per parameter is `ln(n)`,
which grows with the size of the dataset.

**AIC** — *Akaike Information Criterion*, `2k - 2 ln L_max`. Lower is better.
Targets out-of-sample predictive accuracy rather than finding the true model, so
its penalty (2 per parameter) does not grow with `n`, making it more permissive
than BIC on large datasets.

**AICc** — *corrected AIC*, `AIC + 2k(k+1)/(n-k-1)`. Lower is better. The
correction matters when `n` is not much larger than `k` and vanishes as `n`
grows. At `n = 50, k = 6` it is worth about 2 units — enough to change a close
call, so it is the one to quote here.

**Z**, the **evidence** (or *marginal likelihood*) — `∫ L(θ) π(θ) d^kθ`, the
likelihood averaged over the whole prior. Higher is better. The quantity BIC
approximates.

**Bayes factor** — the ratio `Z1 / Z2` between two models. Its natural log is
the *difference* `ln Z1 - ln Z2`, which is why only differences between rows of
the `ln Z` column carry meaning, never a single value or its sign.

**Jeffreys scale** — the conventional reading of Bayes factor sizes, tabulated
in section 6. A rule of thumb, not a law.

**Occam factor** — `V_post / V_prior`, the fraction of the prior volume the data
left standing. The evidence's automatic penalty for extra parameters: a
parameter is charged for exactly as much as it let the model roam.

**V_prior** — the flat prior volume, `Π (high_k - low_k)`. Set by you, in
`priors.py`. **V_post** — the Gaussian posterior volume,
`(2π)^(k/2) |Σ|^(1/2)`, measured from the chain's covariance `Σ`.

**Laplace approximation** — approximating the posterior by a Gaussian at its
peak so the evidence integral can be done in closed form. Exact for a model
linear in its parameters, which the polynomial is. See section 6.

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
- Widen one prior bound by 10x, re-run that order with `--fresh`, and run
  `compare.py` again. `max logL`, `BIC`, `AIC` and `AICc` will not move at all.
  `ln Z` will drop by about `ln(10) = 2.3`. That single experiment is the whole
  difference between counting parameters and weighing them.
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
- **Runs are reproducible.** `params.seed` seeds both the walker
  initialisation and numpy's global random state, which is what emcee's moves
  actually draw from. Set it to `None` for a different chain every time.
- **High orders are hard.** Raw powers of `x` are strongly correlated, so `tau`
  climbs quickly with order: on the reference run it was ~35 at order 3 and ~95
  at order 5. That is honest MCMC behaviour, not a bug.
