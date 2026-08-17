//! The null battery: what a branching ratio has to beat before it is believed.
//!
//! # Why this exists
//!
//! Filimonov & Sornette showed that calibrating a Hawkes model on a *pure
//! Poisson process with changes of regime* yields an apparent branching ratio
//! near one when the true value is exactly zero. Our own test suite reproduces
//! that failure inside this estimator, so it is not a distant concern about
//! somebody else's code.
//!
//! This matters more here than in most applications, because a buy cascade *is*
//! an activity ramp. The very pattern being hunted is the pattern that fools
//! the estimator. A high branching ratio, on its own, is therefore not evidence
//! of anything.
//!
//! # What a null test answers
//!
//! Each null generates surrogate streams that share some property of the
//! observed data but contain **no self-excitation whatsoever**. Calibrating
//! those surrogates gives the distribution of branching ratios the estimator
//! produces from that property alone. The Monte Carlo p-value is the fraction
//! of surrogates reaching the observed value, so a small p-value means the
//! observation cannot be explained by that property.
//!
//! The three nulls are deliberately ordered by severity:
//!
//! 1. **Reshuffle** keeps only the event count. Easy to beat; failing it means
//!    the estimate is not even reading clustering.
//! 2. **Inhomogeneous Poisson** keeps the time-of-day intensity shape. Failing
//!    it means the detector is reading intraday seasonality.
//! 3. **Regime shift** keeps the observed count trajectory within the window.
//!    Failing it means the detector is reading a rate change rather than
//!    triggering.
//!
//! # The severity knob, measured
//!
//! The regime-shift null's strength depends entirely on how finely it is
//! segmented, and the dependence is sharp enough to matter. It is also
//! partly circular: the null is matched to the observed window's *own* count
//! trajectory, and for a genuine cascade that trajectory was produced by the
//! very triggering being tested. Segment finely enough and the null reproduces
//! the data by construction.
//!
//! Measured on a 3,000-unit window, comparing a real Hawkes process
//! (`n = 0.7`, excitation timescale 0.5) against a pure regime-shifting
//! Poisson process (true `n = 0`, observed `n = 0.98`):
//!
//! ```text
//!  segments   real Hawkes     regime-shift Poisson
//!     4       survives        SURVIVES  <- false positive, null too weak
//!     8       survives        rejected
//!    12       survives        rejected  <- default
//!    16       survives        rejected
//!    32       REJECTED        rejected  <- false negative, null too strict
//! ```
//!
//! So the usable band is roughly 8 to 16 segments on this geometry. Outside it
//! the null fails in one direction or the other. The default of 12 sits in the
//! middle of the measured band, but the right value depends on the ratio of
//! window length to excitation timescale, so **fix it in advance and report it
//! alongside any result** rather than tuning until the answer looks good.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::mle::{fit, FitConfig};
use crate::seasonality::IntradayProfile;
use crate::simulate::simulate_regime_shift_poisson;
use crate::validate::{validate_events, EventError};

/// How to run the null battery.
#[derive(Debug, Clone)]
pub struct NullConfig {
    /// Surrogate streams generated per null.
    pub replicates: usize,
    /// Segments used by the regime-shift null.
    ///
    /// Fix this in advance. See the module documentation for the measured
    /// usable band; outside it the null produces either false positives or
    /// false negatives.
    pub regime_segments: usize,
    pub seed: u64,
}

impl Default for NullConfig {
    fn default() -> Self {
        Self {
            replicates: 50,
            regime_segments: 12,
            seed: 0,
        }
    }
}

/// Outcome of testing an observation against one null.
#[derive(Debug, Clone, PartialEq)]
pub struct NullOutcome {
    pub name: &'static str,
    /// Surrogates that calibrated successfully.
    pub replicates: usize,
    /// Surrogates whose calibration failed and were excluded.
    pub failures: usize,
    /// Mean branching ratio the null produces from no self-excitation at all.
    pub n_mean: f64,
    pub n_p95: f64,
    /// Fraction of surrogates reaching the observed branching ratio, with the
    /// standard add-one correction so the value is never exactly zero.
    pub p_value: f64,
}

impl NullOutcome {
    /// Whether the observation is distinguishable from this null at `alpha`.
    pub fn beats_null_at(&self, alpha: f64) -> bool {
        self.p_value < alpha
    }
}

/// Results of testing an observation against every null.
#[derive(Debug, Clone, PartialEq)]
pub struct NullBattery {
    pub observed_n: f64,
    pub outcomes: Vec<NullOutcome>,
}

impl NullBattery {
    /// A detection survives only if it beats **every** null. The battery is a
    /// conjunction, not a vote.
    pub fn survives(&self, alpha: f64) -> bool {
        !self.outcomes.is_empty() && self.outcomes.iter().all(|o| o.beats_null_at(alpha))
    }

    /// The least convincing null, which is what any report should quote.
    pub fn worst_p_value(&self) -> f64 {
        self.outcomes
            .iter()
            .map(|o| o.p_value)
            .fold(0.0_f64, f64::max)
    }

    /// Name of the null that came closest to explaining the observation.
    pub fn weakest_link(&self) -> Option<&'static str> {
        self.outcomes
            .iter()
            .max_by(|a, b| a.p_value.partial_cmp(&b.p_value).unwrap())
            .map(|o| o.name)
    }
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum NullError {
    #[error(transparent)]
    InvalidEvents(#[from] EventError),
    #[error("replicates must be at least 2, got {0}")]
    TooFewReplicates(usize),
    #[error("regime segments must be at least 1, got {0}")]
    InvalidSegments(usize),
    #[error("no surrogate calibrated successfully for the {name} null")]
    AllSurrogatesFailed { name: &'static str },
}

/// Calibrate a batch of surrogates and summarise against the observation.
fn summarise(
    name: &'static str,
    surrogates: impl Iterator<Item = Vec<f64>>,
    t_max: f64,
    observed_n: f64,
    fit_cfg: &FitConfig,
) -> Result<NullOutcome, NullError> {
    let mut ns: Vec<f64> = Vec::new();
    let mut failures = 0usize;

    for surrogate in surrogates {
        match fit(&surrogate, t_max, fit_cfg) {
            Ok(res) => ns.push(res.params.n),
            Err(_) => failures += 1,
        }
    }

    if ns.is_empty() {
        return Err(NullError::AllSurrogatesFailed { name });
    }

    let at_least = ns.iter().filter(|&&n| n >= observed_n).count();
    // Add-one correction: with B surrogates the smallest reportable p-value is
    // 1/(B+1), which is honest about the resolution the sample size buys.
    let p_value = (1 + at_least) as f64 / (1 + ns.len()) as f64;

    let mean = ns.iter().sum::<f64>() / ns.len() as f64;
    Ok(NullOutcome {
        name,
        replicates: ns.len(),
        failures,
        n_mean: mean,
        n_p95: percentile(&ns, 0.95),
        p_value,
    })
}

/// Null preserving only the event count.
///
/// Events are redrawn uniformly over the window, destroying all clustering.
/// The weakest of the three: an estimate that cannot beat this one is not
/// measuring temporal structure at all.
pub fn reshuffle_null(
    times: &[f64],
    t_max: f64,
    observed_n: f64,
    fit_cfg: &FitConfig,
    cfg: &NullConfig,
) -> Result<NullOutcome, NullError> {
    validate_events(times, t_max)?;
    if cfg.replicates < 2 {
        return Err(NullError::TooFewReplicates(cfg.replicates));
    }

    let n_events = times.len();
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let surrogates: Vec<Vec<f64>> = (0..cfg.replicates)
        .map(|_| {
            let mut draw: Vec<f64> = (0..n_events).map(|_| rng.gen_range(0.0..t_max)).collect();
            draw.sort_by(|a, b| a.partial_cmp(b).expect("finite draws"));
            draw
        })
        .collect();

    summarise(
        "reshuffle",
        surrogates.into_iter(),
        t_max,
        observed_n,
        fit_cfg,
    )
}

/// Null preserving the observed count trajectory as a piecewise-constant rate.
///
/// This is the null that matters. It contains no triggering at all, yet
/// reproduces how activity rose and fell across the window, so beating it is
/// what separates "events caused events" from "the arrival rate changed".
pub fn regime_shift_null(
    times: &[f64],
    t_max: f64,
    observed_n: f64,
    fit_cfg: &FitConfig,
    cfg: &NullConfig,
) -> Result<NullOutcome, NullError> {
    validate_events(times, t_max)?;
    if cfg.replicates < 2 {
        return Err(NullError::TooFewReplicates(cfg.replicates));
    }
    if cfg.regime_segments == 0 {
        return Err(NullError::InvalidSegments(cfg.regime_segments));
    }

    let segments = observed_segments(times, t_max, cfg.regime_segments);
    let surrogates: Vec<Vec<f64>> = (0..cfg.replicates)
        .map(|r| simulate_regime_shift_poisson(&segments, cfg.seed.wrapping_add(r as u64 + 1)))
        .map(|mut s| {
            // Floating-point accumulation of segment offsets can land an event
            // a hair past the window; clamp rather than reject.
            s.retain(|t| *t <= t_max);
            s
        })
        .collect();

    summarise(
        "regime_shift",
        surrogates.into_iter(),
        t_max,
        observed_n,
        fit_cfg,
    )
}

/// Null preserving the time-of-day intensity shape.
///
/// Failing this one means the detector is reading intraday seasonality rather
/// than triggering. Redundant if calibration already runs in business time,
/// but worth keeping as an independent check that the transform worked.
pub fn inhomogeneous_poisson_null(
    times: &[f64],
    t_max: f64,
    observed_n: f64,
    profile: &IntradayProfile,
    fit_cfg: &FitConfig,
    cfg: &NullConfig,
) -> Result<NullOutcome, NullError> {
    validate_events(times, t_max)?;
    if cfg.replicates < 2 {
        return Err(NullError::TooFewReplicates(cfg.replicates));
    }

    let segments = profile.to_segments(times.len() as f64);
    let surrogates: Vec<Vec<f64>> = (0..cfg.replicates)
        .map(|r| simulate_regime_shift_poisson(&segments, cfg.seed.wrapping_add(1_000 + r as u64)))
        .map(|mut s| {
            s.retain(|t| *t <= t_max);
            s
        })
        .collect();

    summarise(
        "inhomogeneous_poisson",
        surrogates.into_iter(),
        t_max,
        observed_n,
        fit_cfg,
    )
}

/// Run every applicable null against an observed branching ratio.
///
/// The inhomogeneous-Poisson null is included only when a profile is supplied,
/// since without one there is no seasonality hypothesis to test.
pub fn run_null_battery(
    times: &[f64],
    t_max: f64,
    observed_n: f64,
    profile: Option<&IntradayProfile>,
    fit_cfg: &FitConfig,
    cfg: &NullConfig,
) -> Result<NullBattery, NullError> {
    let mut outcomes = vec![
        reshuffle_null(times, t_max, observed_n, fit_cfg, cfg)?,
        regime_shift_null(times, t_max, observed_n, fit_cfg, cfg)?,
    ];
    if let Some(profile) = profile {
        outcomes.push(inhomogeneous_poisson_null(
            times, t_max, observed_n, profile, fit_cfg, cfg,
        )?);
    }
    Ok(NullBattery {
        observed_n,
        outcomes,
    })
}

/// Piecewise-constant `(duration, rate)` segments matching the observed counts.
fn observed_segments(times: &[f64], t_max: f64, n_segments: usize) -> Vec<(f64, f64)> {
    let width = t_max / n_segments as f64;
    let mut counts = vec![0.0_f64; n_segments];
    for &t in times {
        let idx = ((t / width).floor() as usize).min(n_segments - 1);
        counts[idx] += 1.0;
    }
    counts
        .into_iter()
        // A zero-rate segment is legitimate: the surrogate simply emits
        // nothing there, matching what was observed.
        .map(|c| (width, c / width))
        .collect()
}

fn percentile(xs: &[f64], q: f64) -> f64 {
    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ExpParams;
    use crate::simulate::{simulate, simulate_poisson};

    /// Thirty replicates, because the add-one correction floors the p-value at
    /// `1/(B+1)`. Testing at alpha = 0.05 therefore needs at least 20
    /// surrogates, or no observation can ever be significant regardless of how
    /// strong it is.
    fn cfg() -> NullConfig {
        NullConfig {
            replicates: 30,
            regime_segments: 12,
            seed: 42,
        }
    }

    fn fast_fit() -> FitConfig {
        FitConfig {
            min_events: 100,
            ..FitConfig::fast()
        }
    }

    /// The smallest p-value the add-one correction can produce.
    fn p_floor(cfg: &NullConfig) -> f64 {
        1.0 / (cfg.replicates + 1) as f64
    }

    /// Genuine self-excitation must be distinguishable from every null.
    #[test]
    fn a_real_hawkes_process_beats_every_null() {
        let truth = ExpParams::new(1.0, 0.7, 2.0);
        let t_max = 3_000.0;
        let events = simulate(&truth, t_max, 1);
        let fit_cfg = fast_fit();
        let observed = fit(&events, t_max, &fit_cfg).expect("fit").params.n;

        let battery =
            run_null_battery(&events, t_max, observed, None, &fit_cfg, &cfg()).expect("battery");

        assert!(
            battery.survives(0.05),
            "genuine self-excitation failed the battery: worst p = {} on {:?}",
            battery.worst_p_value(),
            battery.weakest_link()
        );
    }

    /// Homogeneous Poisson has no self-excitation, so it must fail even the
    /// weakest null.
    #[test]
    fn homogeneous_poisson_fails_the_reshuffle_null() {
        let t_max = 3_000.0;
        let events = simulate_poisson(3.0, t_max, 2);
        let fit_cfg = fast_fit();
        let observed = fit(&events, t_max, &fit_cfg).expect("fit").params.n;

        let outcome = reshuffle_null(&events, t_max, observed, &fit_cfg, &cfg()).expect("null");
        assert!(
            !outcome.beats_null_at(0.05),
            "Poisson data appeared to beat the reshuffle null, p = {}",
            outcome.p_value
        );
    }

    /// The central demonstration. A regime-shifting Poisson process has a true
    /// branching ratio of exactly zero, yet the estimator reports substantial
    /// self-excitation and it *passes* the reshuffle null, because its
    /// clustering is real. Only the regime-shift null catches it.
    ///
    /// This is the case that would otherwise be reported as a cascade.
    #[test]
    fn regime_shifting_poisson_passes_reshuffle_but_fails_regime_shift() {
        let segments = [
            (400.0, 1.0),
            (400.0, 25.0),
            (400.0, 2.0),
            (400.0, 30.0),
            (400.0, 1.5),
        ];
        let t_max = 2_000.0;
        let events = simulate_regime_shift_poisson(&segments, 3);
        let fit_cfg = fast_fit();
        let observed = fit(&events, t_max, &fit_cfg).expect("fit").params.n;

        assert!(
            observed > 0.3,
            "expected the estimator to be fooled, got n = {observed}"
        );

        let battery =
            run_null_battery(&events, t_max, observed, None, &fit_cfg, &cfg()).expect("battery");

        let reshuffle = &battery.outcomes[0];
        let regime = &battery.outcomes[1];
        assert_eq!(reshuffle.name, "reshuffle");
        assert_eq!(regime.name, "regime_shift");

        assert!(
            reshuffle.beats_null_at(0.05),
            "reshuffle should be beaten by genuine clustering, p = {}",
            reshuffle.p_value
        );
        assert!(
            !regime.beats_null_at(0.05),
            "regime-shift null failed to catch a pure rate change, p = {}",
            regime.p_value
        );
        assert!(
            !battery.survives(0.05),
            "battery must reject: it is a conjunction, not a vote"
        );
        assert_eq!(battery.weakest_link(), Some("regime_shift"));
    }

    /// A null must reproduce the property it claims to preserve.
    #[test]
    fn regime_shift_surrogates_reproduce_observed_self_excitation() {
        let segments = [(400.0, 1.0), (400.0, 25.0), (400.0, 2.0)];
        let events = simulate_regime_shift_poisson(&segments, 5);
        let t_max = 1_200.0;
        let fit_cfg = fast_fit();
        let observed = fit(&events, t_max, &fit_cfg).expect("fit").params.n;

        let outcome = regime_shift_null(&events, t_max, observed, &fit_cfg, &cfg()).expect("null");
        assert!(
            outcome.n_mean > 0.2,
            "surrogates should exhibit the same spurious excitation, got {}",
            outcome.n_mean
        );
    }

    #[test]
    fn seasonality_is_caught_by_the_inhomogeneous_null() {
        let session = 23_400.0;
        let profile = IntradayProfile::from_relative_rates(
            session,
            &(0..26)
                .map(|i| {
                    let x = i as f64 / 25.0;
                    1.0 + 3.0 * (2.0 * x - 1.0).powi(2)
                })
                .collect::<Vec<_>>(),
        );
        let events = simulate_regime_shift_poisson(&profile.to_segments(12_000.0), 6);
        let fit_cfg = fast_fit();
        let observed = fit(&events, session, &fit_cfg).expect("fit").params.n;

        let outcome =
            inhomogeneous_poisson_null(&events, session, observed, &profile, &fit_cfg, &cfg())
                .expect("null");
        assert!(
            !outcome.beats_null_at(0.05),
            "seasonal data appeared to beat the seasonality null, p = {}",
            outcome.p_value
        );
    }

    #[test]
    fn battery_includes_the_seasonality_null_only_when_a_profile_is_given() {
        let events = simulate(&ExpParams::new(1.0, 0.6, 2.0), 1_500.0, 7);
        let fit_cfg = fast_fit();
        let profile = IntradayProfile::flat(1_500.0, 10);

        let without =
            run_null_battery(&events, 1_500.0, 0.6, None, &fit_cfg, &cfg()).expect("battery");
        let with = run_null_battery(&events, 1_500.0, 0.6, Some(&profile), &fit_cfg, &cfg())
            .expect("battery");

        assert_eq!(without.outcomes.len(), 2);
        assert_eq!(with.outcomes.len(), 3);
    }

    /// The smallest reportable p-value is bounded by the surrogate count, and
    /// the add-one correction makes that explicit rather than reporting zero.
    #[test]
    fn p_value_is_bounded_below_by_the_replicate_count() {
        let events = simulate(&ExpParams::new(1.0, 0.9, 2.0), 3_000.0, 8);
        let fit_cfg = fast_fit();
        let outcome = reshuffle_null(&events, 3_000.0, 0.9, &fit_cfg, &cfg()).expect("null");
        assert!(outcome.p_value >= p_floor(&cfg()));
        assert!(outcome.p_value > 0.0, "p-value must never be exactly zero");
        // The chosen replicate count must actually permit significance at the
        // level the battery is used at.
        assert!(
            p_floor(&cfg()) < 0.05,
            "replicate count makes alpha = 0.05 unreachable"
        );
    }

    /// Regression test for an identifiability bug. Before `beta` was bounded
    /// below, roughly 5% of pure Poisson streams calibrated to the
    /// branching-ratio cap of 2.0, with a kernel memory tens of times longer
    /// than the window. Those spurious values landed in the null
    /// distributions and destroyed their resolution.
    #[test]
    fn pure_poisson_never_reaches_a_high_branching_ratio() {
        let cfg = FitConfig::default();
        let mut worst = 0.0_f64;
        for seed in 0..40u64 {
            let events = simulate_poisson(3.0, 2_000.0, 1_000 + seed);
            let n = fit(&events, 2_000.0, &cfg).expect("fit").params.n;
            worst = worst.max(n);
        }
        assert!(
            worst < 0.3,
            "a Poisson stream calibrated to n = {worst}, which the null              battery would read as a cascade"
        );
    }

    /// The property the whole battery exists for, at the default settings:
    /// genuine self-excitation is accepted and a pure rate change is not.
    #[test]
    fn default_settings_separate_triggering_from_rate_change() {
        let fit_cfg = fast_fit();
        let cfg = cfg();

        let hawkes = simulate(&ExpParams::new(1.0, 0.7, 2.0), 3_000.0, 1);
        let hawkes_n = fit(&hawkes, 3_000.0, &fit_cfg).expect("fit").params.n;
        let hawkes_battery =
            run_null_battery(&hawkes, 3_000.0, hawkes_n, None, &fit_cfg, &cfg).expect("battery");

        let shifting = simulate_regime_shift_poisson(
            &[
                (400.0, 1.0),
                (400.0, 25.0),
                (400.0, 2.0),
                (400.0, 30.0),
                (400.0, 1.5),
            ],
            3,
        );
        let shifting_n = fit(&shifting, 2_000.0, &fit_cfg).expect("fit").params.n;
        let shifting_battery =
            run_null_battery(&shifting, 2_000.0, shifting_n, None, &fit_cfg, &cfg)
                .expect("battery");

        assert!(
            hawkes_battery.survives(0.05),
            "real triggering rejected: worst p = {} on {:?}",
            hawkes_battery.worst_p_value(),
            hawkes_battery.weakest_link()
        );
        assert!(
            !shifting_battery.survives(0.05),
            "a pure rate change with true n = 0 survived, having calibrated to              n = {shifting_n}"
        );
    }

    #[test]
    fn observed_segments_match_the_event_counts() {
        let times = vec![0.5, 0.6, 0.7, 5.5, 9.9];
        let segments = observed_segments(&times, 10.0, 2);
        assert_eq!(segments.len(), 2);
        // Three events in the first half, two in the second.
        assert!((segments[0].1 - 3.0 / 5.0).abs() < 1e-12);
        assert!((segments[1].1 - 2.0 / 5.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_configuration() {
        let events = simulate(&ExpParams::new(1.0, 0.5, 2.0), 500.0, 9);
        let fit_cfg = fast_fit();
        let bad = NullConfig {
            replicates: 1,
            ..cfg()
        };
        assert_eq!(
            reshuffle_null(&events, 500.0, 0.5, &fit_cfg, &bad),
            Err(NullError::TooFewReplicates(1))
        );

        let bad_segments = NullConfig {
            regime_segments: 0,
            ..cfg()
        };
        assert_eq!(
            regime_shift_null(&events, 500.0, 0.5, &fit_cfg, &bad_segments),
            Err(NullError::InvalidSegments(0))
        );
    }
}
