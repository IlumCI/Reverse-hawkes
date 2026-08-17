# Reverse-hawkes

Hawkes cascade detection applied to the **buy side**, and extended from a single
asset to a signed cross-asset network.

Sell-side cascade detection is established: Filimonov & Sornette showed the
branching ratio `n` rose to ~0.95 before the May 2010 flash crash and rose
*before* the price collapse, while an exogenous news-driven drop of comparable
size showed no anomaly at all. Volume and trade rate could not tell those two
days apart. Only `n` could.

This repository inverts that, and sharpens the question:

> Does a **buy event in a leader** measurably raise the instantaneous
> probability of a **subsequent buy event in a follower** — and is that effect
> asymmetric in sign, asymmetric in speed, persistent, and out-of-sample?

That is not correlation and not momentum. It is a directed, signed,
time-resolved causal claim, and a multivariate Hawkes branching matrix is the
natural estimator for it.

## Status

`rh-core` is complete and tested: simulation, calibration, diagnostics, and the
signed cross-asset model. Data ingestion and the detector are not yet built.

```
cargo test --release     # 105 tests
cargo bench              # cost measurements used to budget the sweep
cargo run --release --example thinning_study
```

## The model

Univariate:

```
lambda(t) = mu + n*beta * sum_{t_i < t} exp(-beta*(t - t_i))
```

Multivariate, over `d` streams with per-link decay classes:

```
lambda_i(t) = mu_i + sum_j n_ij * beta_c(i,j) * sum_{t_k^j < t} exp(-beta_c(i,j)*(t - t_k^j))
```

`N_ij` is the **branching matrix** — the expected number of direct `i` events
triggered by one `j` event. The diagonal is self-excitation; the off-diagonal
is lead-lag measured at the frequency we actually observe. Group criticality is
the spectral radius of `N`, not any single entry.

Everything is parameterised by the branching matrix rather than by kernel
amplitudes. That is load-bearing: an amplitude parameterisation lets `alpha` and
`beta` drift independently, opening a degenerate direction where their ratio
diverges while the likelihood stays finite.

### Signed streams

Each asset contributes two dimensions, buyer-initiated and seller-initiated, so
the 2×2 block between any two assets is a four-quadrant asymmetry test:

```
                  follower buy   follower sell
leader buy          N[fb, lb]      N[fs, lb]
leader sell         N[fb, ls]      N[fs, ls]
```

All four are estimated, never assumed. Each cross channel can carry its own
decay rate, so a buy channel that propagates in eight minutes and a sell channel
that propagates in two are distinguishable rather than averaged together.

## Guard rails

A high branching ratio is not, on its own, evidence of anything. Three
mechanisms produce one from data containing no triggering at all, so each has a
countermeasure that runs before a detection is believed.

### Identifiability bound on the kernel

Kernel memory is `1/beta`. When it exceeds the observation window the kernel is
constant across all the data and becomes indistinguishable from the background
rate, so the likelihood trades freely between them.

Measured before this bound existed: **roughly 5% of pure Poisson streams
(true `n = 0`) calibrated to `n = 2.0`** — the cap — with kernel memories tens
of times longer than the window that produced them. Those fits converged
cleanly and beat the honest Poisson solution on likelihood. Nothing about them
looked wrong.

| | mean | p95 | max | fits with `n > 0.3` |
|---|---|---|---|---|
| Unbounded memory | 0.137 | **2.000** | **2.000** | 3/60 |
| Memory ≤ window | 0.040 | 0.141 | 0.211 | **0/60** |

This is an identifiability constraint, not regularisation: outside it the
branching ratio is not estimable from the data at hand.

### Business-time transform

Trading activity follows a pronounced intraday U-shape. A model with a constant
background can only explain a rising arrival rate as self-excitation, so
seasonality is read as endogeneity. Integrating an intraday profile gives a
monotone map into a clock where the baseline is flat, satisfying the assumption
the model actually makes. Tested both ways: it removes the spurious
self-excitation from an inhomogeneous Poisson process, and leaves genuine
self-excitation intact.

### Timestamp dithering

Exchange feeds bundle messages onto identical stamps, and a run of zero
inter-event gaps reads as an instantaneous burst — the signature of extreme
self-excitation. Events sharing a stamp are redistributed within their
resolution interval, bounded by the next distinct stamp so the reported
ordering survives. Repeating over independent dithers turns a point estimate
into a distribution whose spread *is* the uncertainty the quantisation injects.

### Null battery

Each null generates surrogates sharing some property of the observed data but
containing no self-excitation, giving the branching ratio that property alone
produces. A detection must beat **all** of them; the battery is a conjunction,
not a vote.

The regime-shift null is the one that matters, and it is partly circular: it is
matched to the observed window's own count trajectory, which for a real cascade
was produced by the triggering being tested. Segment finely enough and it
reproduces the data by construction. Measured on a 3,000-unit window, real
Hawkes (`n = 0.7`) against pure regime-shifting Poisson (true `n = 0`,
observed `n = 0.98`):

| segments | real Hawkes | regime-shift Poisson |
|---|---|---|
| 4 | survives | **survives** — null too weak |
| 8 | survives | rejected |
| **12** | **survives** | **rejected** — default |
| 16 | survives | rejected |
| 32 | **rejected** — null too strict | rejected |

The usable band is roughly 8–16 on this geometry, and the right value depends
on the ratio of window length to excitation timescale. Fix it in advance and
report it, rather than tuning until the answer looks good.

Note also that the add-one correction floors the p-value at `1/(B+1)`, so
testing at `alpha = 0.05` needs at least 20 surrogates. Fewer and no
observation can be significant however strong it is.

## What the tests actually assert

The negative controls matter more than the positive ones:

| Test | Guards against |
|---|---|
| Poisson input yields `n ≈ 0` | Manufacturing self-excitation from nothing |
| Independent streams yield off-diagonal `≈ 0` | Manufacturing lead-lag from nothing |
| Equal-speed channels report no asymmetry | Inventing a speed difference |
| Recursion matches a naive O(N²) oracle | Silent algebra errors in the fast path |
| Analytic gradients match central differences | Silent errors in the derivatives |
| Regime-shift Poisson yields spurious `n > 0.3` | Documents our own dominant false-positive mode |
| Pure Poisson never reaches `n > 0.3` across 40 seeds | Regression guard on the identifiability bound |
| Default null settings separate triggering from rate change | The battery's whole purpose, at shipped settings |
| Dithering reduces the error quantisation introduces | The correction actually corrects |
| Business time leaves genuine self-excitation intact | The transform removes seasonality, not signal |

The regime-shift row is deliberately an assertion that the estimator **is**
fooled. A pure Poisson process with a shifting rate has a true branching ratio
of exactly zero, yet both the moment estimator and full maximum likelihood
report substantial self-excitation. Since a cascade *is* an activity ramp, this
is the failure mode that would otherwise quietly invalidate every detection, so
it is pinned in the test suite rather than left as a caveat — and the null
battery exists to catch it.

## Input validation is not optional

The compensator contains `T - t_k`. An event outside the stated window makes
that negative, the likelihood stays finite, the optimiser converges, and a
plausible-looking answer comes back. Measured: fitting a 211-event stream
against a window half its length returned `n = 0.80, beta = 8.44` with no error,
against true values of `n = 0.5, beta = 2.0`.

The rolling-window sweep slices streams by time, so one off-by-one produces
exactly this input. Every calibration entry point validates that timestamps are
finite, non-decreasing, and inside the window. Repeated timestamps are
explicitly allowed — exchange feeds bundle messages, and the recursion handles a
zero gap correctly.

## Performance

Measured on 4 cores, release build:

| Measurement | Result |
|---|---|
| Likelihood throughput, 1k → 100k events | 34.6 → 39.4 Melem/s (flat: O(N) confirmed) |
| Moment pre-filter, 10k events | 61.6 µs |
| Full multi-start MLE, 10k events | 141 ms |
| **Pre-filter speedup** | **~2,300×** |
| Multivariate fit, shared decay | 487 ms |
| Multivariate fit, per-link decay | 1.08 s (2.2× the shared cost) |

That ratio is what makes the sweep affordable. Screening every window with full
maximum likelihood would take weeks; screening with the moment estimator and
calibrating only the survivors brings it into hours.

The moment estimator is **recall-oriented and never the signal itself**.
Overdispersion from a shifting rate is indistinguishable at the moment level
from overdispersion from self-excitation, so discrimination is done afterwards
by maximum likelihood plus the null battery.

## Sampling bias

`examples/thinning_study.rs` measures how partial observation corrupts `n`,
using simulation because it is the only setting where the true value is known.

- Complete tape: `n` recovered to within 0.5%
- Bias is strongly `n`-dependent. At 2.4% sampling, `n = 0.3` retains 13% of its
  value but `n = 0.9` retains 49% — the near-critical regime that cascade
  detection targets degrades most gracefully
- The relative signal separates a quiet regime from an excited one by 10.7σ at
  2.4% sampling, and collapses entirely at 1%
- `beta` is corrupted well before `n` is, so propagation timescales are not
  recoverable from randomly thinned data even where the branching ratio is

This is why detection keys on deviation from a baseline rather than an absolute
threshold. Note the caveat: this models *random* thinning, while a single
venue's view is venue-selective, so it bounds the real degradation from below.

## Layout

```
crates/rh-core/
  params.rs         univariate parameterisation, unconstrained mapping
  simulate.rs       Ogata thinning, Poisson and regime-shift generators
  likelihood.rs     O(N) recursion, analytic gradients, O(N^2) oracle
  optimize.rs       BFGS with Armijo backtracking, runtime-sized
  mle.rs            multi-start calibration
  diagnostics.rs    time-rescaling residuals, KS test, moment pre-filter
  multivariate.rs   branching matrix, decay classes, spectral radius
  signed.rs         buy/sell streams, quadrants, leader out-degree
  validate.rs       event-stream validation
  dither.rs         timestamp dithering, bootstrap intervals
  seasonality.rs    intraday profile, business-time transform
  nulls.rs          the three-model null battery
```

## License

MIT
