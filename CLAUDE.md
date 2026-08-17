# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Hawkes point-process estimator for detecting **buy-side** cascades in equity order flow, extended to a signed cross-asset network. The research question is whether a buy event in a leader measurably raises the instantaneous probability of a subsequent buy event in a follower, and whether that effect is asymmetric in sign, asymmetric in speed, and persistent out of sample.

The scientific framing lives in `README.md`. This file covers what you need to work on the code without breaking it.

## Commands

```bash
# Tests MUST run in release. The estimator tests calibrate on simulated
# streams of tens of thousands of events; in debug they take minutes.
cargo test --release

# One test, or one module
cargo test --release -p rh-core signed::tests::recovers_asymmetric_propagation_speeds
cargo test --release -p rh-iex book::

cargo clippy --all-targets --all-features -- -D warnings   # must be zero
cargo fmt --all --check

cargo bench                                                 # sweep cost budgeting
cargo run --release --example thinning_study                # sampling-bias study
cargo run --release -p rh-iex --example parse_hist -- <capture.pcap.gz> NVDA,AMD
```

The suite takes ~90s. Most of that is the null battery, which is Monte Carlo and runs many calibrations per test. That cost is inherent, not a regression.

## Architecture

Two crates. `rh-core` is the estimator and knows nothing about market data; `rh-iex` turns exchange captures into the event streams `rh-core` consumes.

```
rh-iex:  pcap frames -> UDP -> IEX-TP segments -> DEEP messages
                                                       |
                                    order books <------+
                                          |
                              signed buy/sell streams
                                          |
rh-core:                    calibration -> guard rails -> branching matrix
```

### rh-core

`params` → `likelihood` → `optimize` → `mle` is the univariate path. `multivariate` generalises it to a branching *matrix* over many streams with per-link decay classes; `signed` sits on top, mapping `(asset, sign)` pairs onto dimensions so the 2×2 block between two assets is a four-quadrant asymmetry test.

Everything else exists to stop the estimator lying to you: `validate` (input structure), `diagnostics` (goodness of fit, cheap moment pre-filter), `dither` (quantised timestamps), `seasonality` (business-time transform), `nulls` (surrogate battery).

### rh-iex

`pcap` → `iextp` → `deep` is pure decoding. `book` rebuilds per-symbol price levels and infers trade aggressor side, because **DEEP does not report it** — the sale-condition flags cover intermarket sweep, extended hours, odd lot, trade-through exemption and cross, and nothing about side. `lib` wires the layers into `DeepPipeline`.

## Invariants that look like cleanup opportunities

Each of these was arrived at by measurement, and each failure mode is silent — plausible numbers, no error.

**Parameterise by the branching matrix, never kernel amplitudes.** Letting `alpha` and `beta` drift independently opens a degenerate direction where their ratio diverges while the likelihood stays finite. It reached 1e61 and half the optimiser starts ran away.

**Never remove the lower bound on `beta`** (`ParamBounds`, `FitConfig::max_kernel_memory`). Kernel memory is `1/beta`; beyond the observation window the kernel is constant across the data and trades freely against the background rate, so `n` stops being identifiable. Without it, ~5% of pure Poisson streams calibrated to the cap of 2.0 with clean convergence and *better* likelihood than the honest solution.

**Keep the decay start grid spanning orders of magnitude** (`start_beta_multipliers`). Self-excitation operates near the inter-event interval; cross-asset propagation takes minutes while events arrive many times a second. Seeding only near the inter-event scale makes the optimiser kill the cross-asset branching entry rather than slow the decay to find it — reporting "no cross-asset excitation", which is a clean, plausible, wrong negative.

**Keep event times as `i64` nanoseconds** (`rh-iex::SignedStreams`), converting to seconds only against an explicit epoch. A double resolves ~238 ns at a magnitude of 1.7e9 seconds, so measuring from the Unix epoch quantises away every sub-microsecond gap before the model sees it.

**Validation belongs at every fit entry point.** The compensator contains `T - t_k`; an event outside the window makes that negative, the likelihood stays finite, and the optimiser returns confident nonsense. A 211-event stream fitted against a half-length window returned `n = 0.80, beta = 8.44` against true values of `n = 0.5, beta = 2.0`, with no error.

**Within-asset cross-sign links stay in signed specs.** Buy and sell streams of the same asset excite each other mechanically through bid-ask bounce. Dropping those links does not remove that excitation; it makes the fit attribute it to whichever cross-*asset* path correlates, manufacturing the lead-lag the project exists to test for.

**Trade classification reads the settled quote, not the live one.** An atomic book transition spans several messages and the BBO is only readable once the event flag is set. Reading a live book also compares a trade against the liquidity it just consumed.

## Tests that assert failure on purpose

`diagnostics::tests::regime_shift_poisson_produces_spurious_self_excitation` asserts the estimator **is** fooled: a Poisson process with a shifting rate has a true branching ratio of exactly zero, yet maximum likelihood reports substantial self-excitation. Since a cascade *is* an activity ramp, this is the dominant false-positive mode, pinned in the suite rather than left as a caveat. Do not "fix" it.

The negative controls generally matter more than the positive ones — Poisson yielding `n ≈ 0`, independent streams yielding no cross-excitation, equal-speed channels reporting no asymmetry, the recursion matching its naive O(N²) oracle, analytic gradients matching central differences.

## Calibrated constants — change only with fresh measurement

**Null battery replicates ≥ 20.** The add-one correction floors the p-value at `1/(B+1)`, so testing at `alpha = 0.05` with fewer surrogates can never pass regardless of effect size. This bit once already.

**`regime_segments` belongs in the 8–16 band** (default 12). Measured: at 4 a pure rate change survives the null; at 32 genuine triggering is rejected. The null is also partly circular — it is matched to the observed window's own count trajectory, which for a real cascade was produced by the triggering under test. The right value depends on window length over excitation timescale, so fix it in advance and report it.

## The data situation

IEX HIST is not reachable programmatically. The legacy API is retired and current downloads sit behind accepting IEX's Historical Data Terms of Use, which is properly a human action. **The DEEP parser is spec-validated, not field-validated** — its field offsets are asserted against the hex worked examples published in the specification, which is the best available ground truth but is not a real capture. Say so rather than implying more confidence.

The specification's own worked examples are inconsistent about timezone: the price-level example decodes to its stated time in Eastern, the system-event and security-event examples to theirs in UTC. The binary encoding is unambiguous, so the decoder handles epoch nanoseconds only. Do not "correct" a passing test against the specification's prose.

## Reporting results

Absolute values of `n` are model-dependent — the exponential versus power-law kernel dispute is unresolved in the literature — so detection keys on deviation from a symbol's own baseline, not an absolute threshold. The sampling-bias study supports this: at 2.4% sampling the relative signal still separates quiet from excited regimes by 10.7σ, and collapses entirely at 1%.

`beta` degrades much faster than `n` under thinning, so propagation *timescales* are not recoverable from randomly sampled data even where the branching ratio is. That caveat applies to sampled trade APIs, not to a complete venue capture like DEEP.
