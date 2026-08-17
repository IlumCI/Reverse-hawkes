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
cargo test --release     # 75 tests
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

That last one is deliberately an assertion that the estimator **is** fooled. A
pure Poisson process with a shifting rate has a true branching ratio of exactly
zero, yet both the moment estimator and full maximum likelihood report
substantial self-excitation. Since a cascade *is* an activity ramp, this is the
failure mode that would otherwise quietly invalidate every detection, so it is
pinned in the test suite rather than left as a caveat.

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
```

## License

MIT
