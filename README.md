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

Prefer a notebook? **`playground_mcmc.ipynb`** runs everything below — generate, sweep
orders 1–5, compare, inspect — in six annotated cells, and it is committed with its
outputs so you can read the whole worked example on GitHub without running anything.
It drives the same scripts by subprocess, so it can never drift from the CLI.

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
python function_generator.py --order 3 --coeffs 0.4,-0.6,0.25,-0.018 --n-points 50 --x-min 0 --x-max 10 --noise-pct 15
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
| `results/mock_data.png` | look at it before you fit anything |

---

## 3. Choose what to fit

Everything you control lives in one file: `params.py`. No script ever writes to
it.

**`fit_order`** is the order the MCMC fits, and it is free to disagree with what
you injected:

```
ndim = fit_order + 1          an order-N polynomial has N+1 coefficients
ndim = fit_order + 2          if fit_log_f is also True
```

**`BOUNDS`** holds the flat prior for each coefficient, keyed by the power of
`x`. `run_mcmc.py` takes keys `0 … fit_order` and ignores anything above, so one
dict serves every order you want to compare:

```python
BOUNDS = {
    0: (-10.0, 10.0),   # c0  (x^0)
    1: (-10.0, 10.0),   # c1  (x^1)
    2: (-10.0, 10.0),   # c2  (x^2)
    3: (-10.0, 10.0),   # c3  (x^3)
    4: (-10.0, 10.0),   # c4  (x^4)
    5: (-10.0, 10.0),   # c5  (x^5)
}
```

Keying by power rather than position matters: comment out a middle entry of a
*list* and every higher coefficient silently shifts down a power, fitting `c3`'s
prior to `c2`. With the dict you get a clear "no entry for `c4`" error instead.
Fitting an order with no bound defined is the one way this can fail, and it
stops the run with the missing coefficient named.

The shipped default is the same generous box for every coefficient. It is a
starting point, not a recommendation. A sensible bound on `c_k` is roughly

```
|c_k| < y_scale / x_max**k
```

because the term `c_k x^k` reaches `|c_k| x_max^k` at the right edge of your
data. For the worked example (`y_scale = 1.5`, `x_max = 10`) that is 1.5 for
`c0` but 1.5e-5 for `c5` — five orders of magnitude of spread that a single box
ignores. Narrowing the entries to match your experiment is a real experiment in
itself, because prior width feeds straight into the Occam factor in section 6.

The shipped `(-1, 1)` is genuinely restrictive, and the worked example shows
what that costs: at fit orders 4 **and** 5 the posterior for `c1` runs past the
boundary, `compare.py` warns, and those models' `ln Z` values become
untrustworthy. The lesson is real — when a model is flexible enough to be
degenerate, a tight prior stops being a background assumption and starts doing
the constraining. (Raising the noise makes this worse, because wider errors mean
wider posteriors: at 10% noise only order 5 railed.)

`function_generator.py` does not set any of this. It only checks the
coefficients you injected against `BOUNDS` and warns if one of them is
unreachable:

```
WARNING: the MCMC cannot reach these injected values with the priors
         currently set in params.py:
   c0 = 50   outside BOUNDS[0] = (-10, 10)   ->  try 0: (-100, 100)
```

## 4. Run it

```bash
python run_mcmc.py
```

`--fit-order N` overrides `params.fit_order` for one run without editing the
file, which is how a sweep over several orders is driven:

```bash
for n in 1 2 3 4 5; do python run_mcmc.py --fit-order $n --fresh; done
```

Walkers start as **uniform draws from your priors** — no least-squares head
start — so the trace plot shows a real burn-in. Progress, acceptance fraction
and a running autocorrelation estimate print as it goes.

Re-running **resumes** the existing chain and appends `n_steps` more, which is
how you fix a run that came back `NOT CONVERGED`. Use `--fresh` to start over.

Outputs, suffixed by the *fit* order:

| file | what it shows |
|---|---|
| `results/trace_fitN.png` | every walker per parameter, burn-in marked |
| `results/corner_fitN.png` | the posterior, with 16/50/84 quantiles |
| `results/posterior_fitN.png` | data, true curve, max-L fit, median fit, 100 posterior draws |
| `results/summary_fitN.txt` | tau per parameter, convergence verdict, best fit, chi2 |
| `results/chain_fitN.h5` | the full chain, resumable |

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
file, so it works no matter what `params.py` says by the time you run it.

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

**Table 1 — fit quality.**

```
  fit  ndim    steps   conv    max logL  chi2/dof
    1     2     6000    yes    -77.1107     4.389
    2     3     6000    yes    -66.7375     4.041
    3     4     6000    yes      4.4939     1.032
    4     5     6000    yes      4.5175     1.054
    5     6     6000    yes      4.4125     1.083
```

The *true* max log-likelihood cannot get worse as `ndim` grows, because an
order-5 polynomial contains every order-3 one as a special case. That is exactly
why likelihood alone cannot choose a model: orders 4 and 5 beat the true order 3
here, by hundredths. (What the column shows is the best *sample found*, not the
true maximum, so at high `ndim` it can wobble by a few hundredths — the peak is
harder to hit in six dimensions than in four. Differences that small mean
nothing.)

**This playground computes no information criteria.** You would normally reach
for one here, so it is worth naming what is being left out and why — **lower is
better** for all three:

| | formula | charges per parameter | targets |
|---|---|---|---|
| BIC | `k ln(n) - 2 lnL` | `ln(n)` = 3.9 at n=50 | recovering the true model |
| AIC | `2k - 2 lnL` | 2 | out-of-sample prediction |
| AICc | `AIC + 2k(k+1)/(n-k-1)` | 2, plus a small-sample correction | prediction, when `n` is not >> `k` |

Every one of them charges a **fixed** price per parameter, regardless of whether
the data says anything about that parameter. Table 2 does the opposite: it
charges each parameter exactly as much as it let the model roam. Printing both
side by side invites reading them as variants of one answer, when they are
answering different questions — so this repo reports only the evidence.

They are easy to add back if you want them: `k` is `ndim`, `n` is the number of
data points, and `lnL` is the `max logL` column above.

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

**How it relates to BIC.** They are the same calculation — which is the real
reason this repo reports only one of them. Take the Laplace result, assume `n`
is large so that `ln|Σ| -> -k ln(n)`, and then discard the prior term entirely,
and you get `-2 ln Z ~= k ln(n) - 2 ln L_max = BIC`. So BIC is a prior-free,
large-`n` shortcut to the evidence. That is why the two usually
agree on the ranking — and it names precisely what BIC throws away: **how much
prior volume each extra parameter was allowed to roam over**.

**Table 2 — the evidence:**

```
  fit  ndim    max logL  ln V_prior   ln V_post   ln Occam        ln Z
    1     2    -77.1107       1.386      -6.128     -7.514     -84.625
    2     3    -66.7375       2.079     -10.682    -12.762     -79.499
    3     4      4.4939       2.773     -16.205    -18.977     -14.484
    4     5      4.5175       3.466     -22.796    -26.262     -21.744
    5     6      4.4125       4.159     -30.285    -34.444     -30.032
```

`ln Occam = ln(V_post / V_prior)` is the fraction of the prior volume the data
left standing — the automatic penalty. Read across the order-3 row: the fit
earned `+4.49` in likelihood and paid `-18.98` in Occam factor, for
`ln Z = -14.48`. Order 5 earns essentially the same likelihood (`+4.41`) but
pays `-34.44`, and loses by a mile.

With the shipped uniform `BOUNDS`, `ln V_prior` is just `k ln(2)`, so it rises
by exactly `0.693` per added parameter — the `1.386 → 2.079 → 2.773 → …`
column. That makes the Occam penalty about as legible as it ever gets: each
coefficient you add costs a fixed slice of prior volume, and the data has to
earn it back in likelihood.

### What the size and sign of `ln Z` mean: nothing

Look at the `max logL` column: `+4.49` for order 3, `-77.11` for order 1. Same
data, same units, opposite signs — and the sign says nothing about model quality.
Two independent things set these numbers.

**1. `max logL` is the log of a probability *density* over 50 points.** Expand
the Gaussian log-likelihood:

```
ln L_max = -0.5 * chi2  +  n * ln( 1 / sqrt(2 pi sigma^2) )
         =    -23.74    +           28.23                    =   +4.49
```

Only the first term is about fit quality. The second is the normalisation every
Gaussian carries, and it is the *same* `+28.23` in every row of the table. At
`sigma = 0.227`, one point's peak density is `1/sqrt(2 pi sigma^2) = 1.76` per
unit `y` — greater than 1, so its log is *positive* (+0.56), and there are 50 of
them: **+28.23 before a single residual is considered.** Order 1's `max logL` is
negative only because its `chi2` of 211 overwhelms that constant; order 3's
`chi2` of 47 does not.

The switch happens at `sigma = 1/sqrt(2 pi) = 0.399`. Below it the term is
positive, above it negative. Earlier versions of this example ran at
`sigma = 0.151`, where the term was **+48.50** and pushed `ln Z` itself positive
for orders 3 and 4, and at `sigma = 0.728`, where the per-point density was
`0.548` and the term came to **−30.08**. Same code, same physics — the number
moves with your units, and every `ln Z` moves with it.

**2. `ln Occam` is the log of a fraction, so it can only subtract.** The data
can only ever *shrink* the prior box: `V_post <= V_prior`, so
`ln(V_post/V_prior) <= 0` always. Here that is −18.98, and it necessarily gets
more negative as you add parameters. An Occam factor is a penalty; a penalty
that helped you would not be one.

Together: `ln Z = +4.49 + (-18.98) = -14.48`. A negative `ln Z` is no more
discouraging than a positive one — at `sigma = 0.151` this same example gave
order 3 an `ln Z` of `+13.97`, and it was neither a better nor a worse fit.

**Which is why only differences matter.** On its own `Z = P(D|M)` is a
probability density over the data, carrying units of `y^-n`; change your data
from metres to centimetres and every `ln Z` shifts by the same constant.
Evidence enters a real decision only as a **Bayes factor**, the ratio `Z1/Z2`,
whose logarithm is the difference `ln Z1 - ln Z2`. Every constant common to the
models — units included — cancels there.

So subtract two rows to compare them. Order 3 against order 5:
`-14.484 - (-30.032) = 15.55`, i.e. odds of `e^15.55 = 6x10^6 : 1` in favour of
the true order. The conventional reading of those differences (the Jeffreys scale):

| `ln Z` difference | odds | reading |
|---|---|---|
| 0 to 1 | up to 2.7:1 | inconclusive |
| 1 to 2.5 | up to 12:1 | weak |
| 2.5 to 5 | up to 150:1 | strong |
| above 5 | better than 150:1 | decisive |

On that scale order 4 (`7.26`) and order 5 (`15.55`) are both decisively
disfavoured against the true order 3. The evidence separates them far more
sharply than a parameter-counting penalty would: BIC would charge order 4 a flat
`ln(50) = 3.9` for its extra coefficient, where the evidence charges `7.3`,
because it also accounts for how much prior volume that coefficient was handed. Widen those priors and the gap grows; narrow them and
it shrinks. That is the point of the note below.

**The catch, stated plainly.** `ln Occam` depends on the prior widths in
`params.py`. Widen the bound on a coefficient you know nothing about, and you
penalise that model more. This is not a defect — a model that could have
predicted more things gets less credit for fitting the one thing you saw — but
it does mean **your `ln Z` is only as defensible as your priors**. BIC and AIC
dodge this by ignoring priors, which is not the same as being right. If a prior
bound is arbitrary, say so, and check whether the ranking survives changing it.

---

## Glossary

Terms and abbreviations used in the outputs and in section 6, in the order you
meet them. BIC, AIC and AICc are defined for reference — this repo does not
compute them.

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
zero outside. All this playground uses. Written as `BOUNDS` in `params.py`,
keyed by the power of `x`.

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
better. Not computed by this repo; see section 6 for why. Despite the name it is not fully Bayesian: it is a large-`n` limit of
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
`params.py`. **V_post** — the Gaussian posterior volume,
`(2π)^(k/2) |Σ|^(1/2)`, measured from the chain's covariance `Σ`.

**Laplace approximation** — approximating the posterior by a Gaussian at its
peak so the evidence integral can be done in closed form. Exact for a model
linear in its parameters, which the polynomial is. See section 6.

## Files

| file | role |
|---|---|
| `model.py` | the polynomial, flat prior, Gaussian likelihood, posterior — defined once |
| `function_generator.py` | makes the mock dataset; warns if a coefficient is outside its prior |
| `params.py` | fit order, prior bounds, sampler and output settings — the only config file |
| `run_mcmc.py` | sample, diagnose, plot, summarise |
| `compare.py` | model comparison across fit orders |
| `playground_mcmc.ipynb` | annotated end-to-end driver; runs the scripts by subprocess |

## Things to try

- Fit one order below and one above the truth, then read `comparison.txt`.
- Cut `n_points` to 10 and watch the posterior widen.
- Push `noise_pct` to 50 and see whether BIC still finds the true order.
- Set `n_steps = 200` and watch the `NOT CONVERGED` machinery fire.
- Set `nwalkers = 2 * ndim` exactly (emcee's minimum) and compare `tau`.
- Widen one bound in `BOUNDS` by 10x, re-run that order with `--fresh`, and run
  `compare.py` again. `max logL` and `chi2/dof` will not move at all.
  `ln Z` will drop by about `ln(10) = 2.3`. That single experiment is the whole
  difference between counting parameters and weighing them.
- Turn on `fit_log_f` (its bound is `LOG_F_BOUNDS` in `params.py`): the sampler asks whether
  the error bars were underestimated. On data generated with honest errors it
  drives `log_f` to very negative values — and `tau` grows sharply, because the
  extra parameter is correlated with everything.

## Notes

- **Not parallelised, on purpose.** A polynomial likelihood on 50 points takes
  microseconds; `multiprocessing` costs milliseconds per step in inter-process
  communication, so a pool would make these runs *slower*. Parallelise when the
  likelihood is expensive, not by reflex.
- **Three safety checks.** A chain is refused if `data/data.csv` has changed
  since it was made (so two different posteriors never get mixed in one file),
  or if its shape no longer matches your settings — both suggest `--fresh`.
  Separately, `compare.py` warns when a posterior is pressed against a prior
  edge, because a truncated Gaussian makes that row's `ln Z` unreliable.
- **Runs are reproducible.** `params.seed` seeds both the walker
  initialisation and numpy's global random state, which is what emcee's moves
  actually draw from. Set it to `None` for a different chain every time.
- **High orders are hard.** Raw powers of `x` are strongly correlated, so `tau`
  climbs quickly with order: on the reference run it was 30 at order 1, 75 at
  order 3 and 100 at order 5. That is honest MCMC behaviour, not a bug — but it
  does mean `n_steps` has to grow with the order you fit. At the shipped
  `n_steps = 6000`, order 5 needs `50 x tau = 5000` to pass the convergence
  check, so the margin is thin: raise `n_steps` before trusting order 6 or
  above.
