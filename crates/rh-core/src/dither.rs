//! Timestamp dithering and bootstrap confidence intervals.
//!
//! # The problem
//!
//! Exchange feeds do not deliver continuous timestamps. Latency and the
//! grouping of messages into packets collapse many events onto identical
//! stamps, and feeds are quantised to a fixed resolution regardless. A Hawkes
//! process, however, is a model of *continuous* arrival times, and its
//! likelihood reads inter-event gaps directly: a run of zero gaps looks like an
//! instantaneous burst, which is precisely the signature of extreme
//! self-excitation.
//!
//! Filimonov & Sornette handle this by randomly redistributing events sharing a
//! timestamp within their resolution interval, which amounts to assuming events
//! inside one interval are unordered relative to each other but ordered
//! relative to other intervals.
//!
//! # Why a bootstrap rather than one dither
//!
//! A single dithering is one arbitrary draw from many consistent orderings, so
//! the resulting branching ratio is one arbitrary draw too. Repeating over
//! independent dithers turns that into a distribution, and the spread of that
//! distribution *is* the uncertainty the quantisation injects. Reporting a bare
//! point estimate hides it.
//!
//! Apply this only to data you know is quantised. On genuinely continuous
//! timestamps dithering adds noise rather than removing it.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::mle::{fit, FitConfig};
use crate::params::ExpParams;
use crate::validate::{validate_events, EventError};

/// Randomly redistribute quantised timestamps within their resolution
/// interval.
///
/// Every event stamped `t` is redrawn uniformly from `[t, upper)` where `upper`
/// is the earliest of `t + resolution`, the next distinct timestamp, and
/// `t_max`. Bounding by the next distinct stamp is what keeps the result
/// sorted and preserves the ordering the feed did report; bounding by `t_max`
/// keeps the stream inside its observation window, which the calibration
/// entry points require.
///
/// The output is always sorted and always valid for the same window.
pub fn dither_timestamps<R: Rng + ?Sized>(
    times: &[f64],
    resolution: f64,
    t_max: f64,
    rng: &mut R,
) -> Vec<f64> {
    assert!(resolution > 0.0, "resolution must be positive");
    let mut out = Vec::with_capacity(times.len());

    let mut i = 0;
    while i < times.len() {
        let stamp = times[i];
        // Extent of the run of events sharing this stamp.
        let mut j = i + 1;
        while j < times.len() && times[j] == stamp {
            j += 1;
        }

        let next_distinct = times.get(j).copied().unwrap_or(f64::INFINITY);
        let upper = (stamp + resolution).min(next_distinct).min(t_max);

        if upper <= stamp {
            // No room to spread into; leave the run where it is.
            out.extend(std::iter::repeat_n(stamp, j - i));
        } else {
            let mut drawn: Vec<f64> = (i..j).map(|_| rng.gen_range(stamp..upper)).collect();
            drawn.sort_by(|a, b| a.partial_cmp(b).expect("finite draws"));
            out.extend(drawn);
        }

        i = j;
    }

    out
}

/// How to run a dithering bootstrap.
#[derive(Debug, Clone)]
pub struct BootstrapConfig {
    /// Independent dithered replicates to calibrate.
    pub replicates: usize,
    /// Timestamp quantisation of the feed, in the same units as the events.
    pub resolution: f64,
    pub seed: u64,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            replicates: 50,
            resolution: 1.0,
            seed: 0,
        }
    }
}

/// Distribution of calibrated parameters across dithered replicates.
#[derive(Debug, Clone, PartialEq)]
pub struct BootstrapSummary {
    /// Replicates that calibrated successfully.
    pub replicates: usize,
    /// Replicates whose calibration failed and were excluded.
    pub failures: usize,
    pub n_mean: f64,
    pub n_sd: f64,
    /// 5th and 95th percentile of the branching ratio across replicates.
    pub n_p05: f64,
    pub n_p95: f64,
    pub beta_mean: f64,
    pub beta_sd: f64,
}

impl BootstrapSummary {
    /// Width of the 5-95 interval, the practical measure of how much the
    /// quantisation costs in precision.
    pub fn n_interval_width(&self) -> f64 {
        self.n_p95 - self.n_p05
    }
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum BootstrapError {
    #[error(transparent)]
    InvalidEvents(#[from] EventError),
    #[error("no replicate calibrated successfully out of {attempted}")]
    AllReplicatesFailed { attempted: usize },
    #[error("replicates must be at least 2 to estimate a spread, got {0}")]
    TooFewReplicates(usize),
}

/// Calibrate across dithered replicates and summarise the spread.
pub fn bootstrap_branching_ratio(
    times: &[f64],
    t_max: f64,
    fit_cfg: &FitConfig,
    boot_cfg: &BootstrapConfig,
) -> Result<BootstrapSummary, BootstrapError> {
    if boot_cfg.replicates < 2 {
        return Err(BootstrapError::TooFewReplicates(boot_cfg.replicates));
    }
    validate_events(times, t_max)?;

    let mut rng = ChaCha8Rng::seed_from_u64(boot_cfg.seed);
    let mut ns: Vec<f64> = Vec::with_capacity(boot_cfg.replicates);
    let mut betas: Vec<f64> = Vec::with_capacity(boot_cfg.replicates);
    let mut failures = 0usize;

    for _ in 0..boot_cfg.replicates {
        let dithered = dither_timestamps(times, boot_cfg.resolution, t_max, &mut rng);
        match fit(&dithered, t_max, fit_cfg) {
            Ok(res) => {
                ns.push(res.params.n);
                betas.push(res.params.beta);
            }
            Err(_) => failures += 1,
        }
    }

    if ns.is_empty() {
        return Err(BootstrapError::AllReplicatesFailed {
            attempted: boot_cfg.replicates,
        });
    }

    let (n_mean, n_sd) = mean_sd(&ns);
    let (beta_mean, beta_sd) = mean_sd(&betas);
    Ok(BootstrapSummary {
        replicates: ns.len(),
        failures,
        n_mean,
        n_sd,
        n_p05: percentile(&ns, 0.05),
        n_p95: percentile(&ns, 0.95),
        beta_mean,
        beta_sd,
    })
}

/// Point estimate on the original stream, for comparison against the
/// bootstrap distribution.
pub fn point_estimate(times: &[f64], t_max: f64, fit_cfg: &FitConfig) -> Option<ExpParams> {
    fit(times, t_max, fit_cfg).ok().map(|r| r.params)
}

fn mean_sd(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

/// Linearly interpolated percentile of an unsorted sample.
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
    use crate::simulate::simulate;
    use crate::validate::validate_events;

    /// Round timestamps onto a grid, emulating a quantised feed.
    fn quantise(times: &[f64], resolution: f64) -> Vec<f64> {
        times
            .iter()
            .map(|t| (t / resolution).floor() * resolution)
            .collect()
    }

    #[test]
    fn dithering_preserves_count_and_ordering() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let times = vec![1.0, 1.0, 1.0, 2.0, 5.0, 5.0];
        let out = dither_timestamps(&times, 1.0, 10.0, &mut rng);
        assert_eq!(out.len(), times.len());
        assert!(out.windows(2).all(|w| w[0] <= w[1]), "must stay sorted");
    }

    /// The output has to remain valid input for calibration, which means
    /// staying inside the observation window even when a run sits on `t_max`.
    #[test]
    fn dithering_stays_inside_the_window() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let times = vec![9.0, 10.0, 10.0, 10.0];
        let out = dither_timestamps(&times, 1.0, 10.0, &mut rng);
        assert!(validate_events(&out, 10.0).is_ok(), "produced {out:?}");
    }

    /// Dithering must not reorder events across distinct stamps, since that
    /// ordering is information the feed actually reported.
    #[test]
    fn dithering_never_crosses_a_distinct_timestamp() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        // A wide resolution relative to the gap between stamps.
        let times = vec![1.0, 1.0, 1.2, 1.2];
        let out = dither_timestamps(&times, 10.0, 100.0, &mut rng);
        assert!(
            out[0] < 1.2 && out[1] < 1.2,
            "first run leaked past 1.2: {out:?}"
        );
        assert!(
            out[2] >= 1.2 && out[3] >= 1.2,
            "second run moved back: {out:?}"
        );
    }

    #[test]
    fn dithering_spreads_a_tied_run() {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let times = vec![5.0; 20];
        let out = dither_timestamps(&times, 1.0, 100.0, &mut rng);
        let distinct = out.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(
            distinct > 15,
            "run stayed collapsed: {distinct} distinct gaps"
        );
        assert!(out.iter().all(|&t| (5.0..6.0).contains(&t)));
    }

    #[test]
    fn dithering_is_reproducible_for_a_given_seed() {
        let times = vec![1.0, 1.0, 2.0, 2.0];
        let a = dither_timestamps(&times, 1.0, 10.0, &mut ChaCha8Rng::seed_from_u64(9));
        let b = dither_timestamps(&times, 1.0, 10.0, &mut ChaCha8Rng::seed_from_u64(9));
        assert_eq!(a, b);
    }

    /// The point of the whole module: quantisation inflates the apparent
    /// branching ratio, because tied stamps read as instantaneous bursts.
    /// Dithering must pull the estimate back toward the truth.
    #[test]
    fn dithering_corrects_the_bias_quantisation_introduces() {
        let truth = ExpParams::new(1.0, 0.5, 2.0);
        let t_max = 4_000.0;
        let continuous = simulate(&truth, t_max, 4242);
        // Quantise onto a grid coarse relative to the mean inter-event gap of
        // roughly 0.5, so many events collide.
        let quantised = quantise(&continuous, 1.0);

        let cfg = FitConfig::default();
        let quantised_fit = fit(&quantised, t_max, &cfg).expect("fit");
        let boot = bootstrap_branching_ratio(
            &quantised,
            t_max,
            &cfg,
            &BootstrapConfig {
                replicates: 12,
                resolution: 1.0,
                seed: 7,
            },
        )
        .expect("bootstrap");

        let raw_error = (quantised_fit.params.n - truth.n).abs();
        let dithered_error = (boot.n_mean - truth.n).abs();
        assert!(
            dithered_error < raw_error,
            "dithering did not help: raw n = {} (error {raw_error:.4}), \
             dithered mean n = {} (error {dithered_error:.4})",
            quantised_fit.params.n,
            boot.n_mean
        );
    }

    #[test]
    fn bootstrap_reports_a_non_degenerate_spread() {
        let truth = ExpParams::new(1.0, 0.5, 2.0);
        let t_max = 2_000.0;
        let quantised = quantise(&simulate(&truth, t_max, 11), 1.0);
        let boot = bootstrap_branching_ratio(
            &quantised,
            t_max,
            &FitConfig::default(),
            &BootstrapConfig {
                replicates: 10,
                resolution: 1.0,
                seed: 3,
            },
        )
        .expect("bootstrap");

        assert_eq!(boot.replicates, 10);
        assert_eq!(boot.failures, 0);
        assert!(boot.n_sd > 0.0, "independent dithers must disagree");
        assert!(boot.n_p05 <= boot.n_mean && boot.n_mean <= boot.n_p95);
        assert!(boot.n_interval_width() > 0.0);
    }

    #[test]
    fn rejects_too_few_replicates() {
        assert_eq!(
            bootstrap_branching_ratio(
                &[1.0, 2.0],
                10.0,
                &FitConfig::fast(),
                &BootstrapConfig {
                    replicates: 1,
                    ..Default::default()
                }
            ),
            Err(BootstrapError::TooFewReplicates(1))
        );
    }

    #[test]
    fn propagates_invalid_event_streams() {
        let err = bootstrap_branching_ratio(
            &[1.0, 99.0],
            10.0,
            &FitConfig::fast(),
            &BootstrapConfig::default(),
        );
        assert!(matches!(
            err,
            Err(BootstrapError::InvalidEvents(
                EventError::OutsideWindow { .. }
            ))
        ));
    }

    #[test]
    fn percentiles_interpolate() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((percentile(&xs, 0.0) - 1.0).abs() < 1e-12);
        assert!((percentile(&xs, 1.0) - 5.0).abs() < 1e-12);
        assert!((percentile(&xs, 0.5) - 3.0).abs() < 1e-12);
    }
}
