//! Intraday seasonality and the business-time transform.
//!
//! # Why this is mandatory rather than a refinement
//!
//! The Hawkes likelihood assumes a *constant* background intensity. Trading
//! activity is emphatically not constant: it follows a pronounced U-shape,
//! heavy at the open and close and thin around midday, often varying by a
//! factor of two or more within one session.
//!
//! A model with a constant background confronted with a rising arrival rate has
//! only one way to explain the extra events: self-excitation. So seasonality is
//! read as endogeneity, and the branching ratio is biased upward. This is the
//! same mechanism that makes a regime-shifting Poisson process appear critical
//! when its true branching ratio is exactly zero, and it is the dominant
//! false-positive mode for cascade detection, because a cascade *is* an
//! activity ramp.
//!
//! # The fix
//!
//! Rather than complicating the model with a time-varying background, change
//! the clock. Given a relative intensity profile over the session, integrate it
//! to get a monotone map from physical time to **business time**, in which the
//! baseline arrival rate is flat by construction. Calibrating in business time
//! then satisfies the constant-background assumption the model actually makes.
//!
//! The profile is normalised to mean one, so the session has the same length in
//! business time as in physical time. That keeps window bounds meaningful and
//! lets a transformed stream be passed straight to calibration.
//!
//! Note what this does *not* do: it removes predictable time-of-day variation,
//! not unpredictable bursts. Genuine cascades survive the transform, which is
//! the entire point.

use crate::validate::{validate_window, EventError};

/// Smallest relative rate a bin may take.
///
/// A bin with no observed events would otherwise get rate zero, making business
/// time flat across it and collapsing any event landing there onto a single
/// instant. The floor keeps the map strictly increasing and therefore
/// invertible.
const MIN_RELATIVE_RATE: f64 = 1e-3;

/// Relative arrival intensity across a trading session.
///
/// Piecewise constant over equal-width bins, normalised so the mean relative
/// rate is one.
#[derive(Debug, Clone, PartialEq)]
pub struct IntradayProfile {
    session_length: f64,
    relative_rate: Vec<f64>,
}

impl IntradayProfile {
    /// A flat profile: business time equals physical time.
    ///
    /// Useful as an explicit "no seasonality assumed" control.
    pub fn flat(session_length: f64, n_bins: usize) -> Self {
        assert!(session_length > 0.0 && n_bins > 0);
        Self {
            session_length,
            relative_rate: vec![1.0; n_bins],
        }
    }

    /// Build directly from relative rates, normalising to mean one.
    pub fn from_relative_rates(session_length: f64, rates: &[f64]) -> Self {
        assert!(session_length > 0.0, "session length must be positive");
        assert!(!rates.is_empty(), "need at least one bin");
        assert!(
            rates.iter().all(|r| r.is_finite() && *r >= 0.0),
            "relative rates must be finite and non-negative"
        );

        let floored: Vec<f64> = rates.iter().map(|r| r.max(MIN_RELATIVE_RATE)).collect();
        let mean = floored.iter().sum::<f64>() / floored.len() as f64;
        Self {
            session_length,
            relative_rate: floored.iter().map(|r| r / mean).collect(),
        }
    }

    /// Estimate the profile by pooling event counts across sessions.
    ///
    /// Each session is a stream of times measured from that session's open, all
    /// within `[0, session_length]`. Pooling over a trailing window of days is
    /// what makes the estimate stable enough to divide by.
    pub fn estimate(sessions: &[Vec<f64>], session_length: f64, n_bins: usize) -> Self {
        assert!(session_length > 0.0 && n_bins > 0);
        let bin_width = session_length / n_bins as f64;
        let mut counts = vec![0.0_f64; n_bins];

        for session in sessions {
            for &t in session {
                if !(0.0..=session_length).contains(&t) {
                    continue;
                }
                let idx = ((t / bin_width).floor() as usize).min(n_bins - 1);
                counts[idx] += 1.0;
            }
        }

        Self::from_relative_rates(session_length, &counts)
    }

    pub fn session_length(&self) -> f64 {
        self.session_length
    }

    pub fn n_bins(&self) -> usize {
        self.relative_rate.len()
    }

    pub fn bin_width(&self) -> f64 {
        self.session_length / self.relative_rate.len() as f64
    }

    /// Relative intensity per bin, mean one.
    pub fn relative_rate(&self) -> &[f64] {
        &self.relative_rate
    }

    /// How pronounced the seasonality is: the ratio of busiest to quietest bin.
    ///
    /// A value near one means the transform will barely move anything and the
    /// constant-background assumption was already reasonable.
    pub fn peak_to_trough(&self) -> f64 {
        let max = self.relative_rate.iter().cloned().fold(f64::MIN, f64::max);
        let min = self.relative_rate.iter().cloned().fold(f64::MAX, f64::min);
        max / min
    }

    /// Map a physical time within the session to business time.
    ///
    /// This is the integral of the relative rate, so it is strictly increasing
    /// and maps `[0, session_length]` onto itself.
    pub fn to_business_time(&self, t: f64) -> f64 {
        let bin_width = self.bin_width();
        let clamped = t.clamp(0.0, self.session_length);
        let idx = ((clamped / bin_width).floor() as usize).min(self.relative_rate.len() - 1);

        let whole: f64 = self.relative_rate[..idx].iter().sum::<f64>() * bin_width;
        let partial = self.relative_rate[idx] * (clamped - idx as f64 * bin_width);
        whole + partial
    }

    /// Transform a whole event stream into business time.
    ///
    /// Ordering is preserved because the map is strictly increasing, so the
    /// result remains valid input for calibration over the same window length.
    pub fn transform(&self, times: &[f64]) -> Vec<f64> {
        times.iter().map(|&t| self.to_business_time(t)).collect()
    }

    /// Piecewise-constant segments reproducing this profile at a given total
    /// event count, as `(duration, rate)` pairs.
    ///
    /// This is what lets the null battery simulate an inhomogeneous Poisson
    /// process with exactly this shape.
    pub fn to_segments(&self, expected_events: f64) -> Vec<(f64, f64)> {
        let bin_width = self.bin_width();
        // Mean relative rate is one, so the base rate reproducing the expected
        // count is simply count / session_length.
        let base = expected_events / self.session_length;
        self.relative_rate
            .iter()
            .map(|r| (bin_width, base * r))
            .collect()
    }
}

/// Estimate a profile and transform one session in a single step.
///
/// Returns the business-time stream alongside the profile used, so callers can
/// report how much seasonality was removed.
pub fn to_business_time(
    session: &[f64],
    reference_sessions: &[Vec<f64>],
    session_length: f64,
    n_bins: usize,
) -> Result<(Vec<f64>, IntradayProfile), EventError> {
    validate_window(session_length)?;
    let profile = IntradayProfile::estimate(reference_sessions, session_length, n_bins);
    Ok((profile.transform(session), profile))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mle::{fit, FitConfig};
    use crate::simulate::simulate_regime_shift_poisson;

    const SESSION: f64 = 23_400.0; // 6.5 hours in seconds

    /// A U-shaped relative-intensity profile, heavy at both ends.
    fn u_shape(n_bins: usize) -> Vec<f64> {
        (0..n_bins)
            .map(|i| {
                let x = i as f64 / (n_bins - 1) as f64; // 0 at open, 1 at close
                                                        // Parabola with minimum at midday; roughly 4x at the ends.
                1.0 + 3.0 * (2.0 * x - 1.0).powi(2)
            })
            .collect()
    }

    #[test]
    fn flat_profile_is_the_identity() {
        let profile = IntradayProfile::flat(100.0, 10);
        for t in [0.0, 12.5, 50.0, 99.9, 100.0] {
            assert!(
                (profile.to_business_time(t) - t).abs() < 1e-9,
                "t = {t} mapped to {}",
                profile.to_business_time(t)
            );
        }
        assert!((profile.peak_to_trough() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn normalisation_preserves_session_length() {
        let profile = IntradayProfile::from_relative_rates(SESSION, &u_shape(13));
        assert!(
            (profile.to_business_time(SESSION) - SESSION).abs() < 1e-6,
            "session end mapped to {}",
            profile.to_business_time(SESSION)
        );
        assert!((profile.to_business_time(0.0)).abs() < 1e-12);
        let mean = profile.relative_rate().iter().sum::<f64>() / profile.n_bins() as f64;
        assert!(
            (mean - 1.0).abs() < 1e-12,
            "rates should have mean 1, got {mean}"
        );
    }

    #[test]
    fn transform_is_strictly_increasing() {
        let profile = IntradayProfile::from_relative_rates(SESSION, &u_shape(13));
        let times: Vec<f64> = (0..500).map(|i| i as f64 * SESSION / 500.0).collect();
        let mapped = profile.transform(&times);
        assert!(
            mapped.windows(2).all(|w| w[1] > w[0]),
            "business time must be strictly increasing"
        );
    }

    /// A bin with no observations must not collapse the map, which would make
    /// business time non-invertible.
    #[test]
    fn empty_bins_do_not_flatten_the_map() {
        let profile = IntradayProfile::from_relative_rates(100.0, &[1.0, 0.0, 1.0, 0.0]);
        let times: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let mapped = profile.transform(&times);
        assert!(
            mapped.windows(2).all(|w| w[1] > w[0]),
            "map flattened: {mapped:?}"
        );
    }

    #[test]
    fn estimate_recovers_a_known_shape() {
        let n_bins = 13;
        let truth = IntradayProfile::from_relative_rates(SESSION, &u_shape(n_bins));
        // Twenty sessions of inhomogeneous Poisson with that shape.
        let sessions: Vec<Vec<f64>> = (0..20)
            .map(|day| simulate_regime_shift_poisson(&truth.to_segments(20_000.0), 100 + day))
            .collect();

        let estimated = IntradayProfile::estimate(&sessions, SESSION, n_bins);
        for (i, (got, want)) in estimated
            .relative_rate()
            .iter()
            .zip(truth.relative_rate())
            .enumerate()
        {
            assert!(
                (got - want).abs() / want < 0.1,
                "bin {i}: estimated {got} vs true {want}"
            );
        }
    }

    /// The decisive test. An inhomogeneous Poisson process has a true branching
    /// ratio of exactly zero: no event triggers any other. Calibrated in
    /// physical time the U-shape is misread as self-excitation; calibrated in
    /// business time it should read as what it is.
    #[test]
    fn business_time_removes_seasonality_induced_self_excitation() {
        let n_bins = 26;
        let profile = IntradayProfile::from_relative_rates(SESSION, &u_shape(n_bins));
        // One long session so a single window has enough events to calibrate.
        let events = simulate_regime_shift_poisson(&profile.to_segments(40_000.0), 555);
        assert!(events.len() > 30_000, "need a large sample");

        let cfg = FitConfig::default();
        let physical = fit(&events, SESSION, &cfg).expect("physical-time fit");

        let transformed = profile.transform(&events);
        let business = fit(&transformed, SESSION, &cfg).expect("business-time fit");

        assert!(
            physical.params.n > 0.15,
            "expected seasonality to be misread as self-excitation, got n = {}",
            physical.params.n
        );
        assert!(
            business.params.n < physical.params.n * 0.5,
            "business time failed to remove the bias: physical n = {}, business n = {}",
            physical.params.n,
            business.params.n
        );
    }

    /// The transform must not destroy real self-excitation, or it would remove
    /// the signal along with the seasonality.
    #[test]
    fn business_time_preserves_genuine_self_excitation() {
        use crate::params::ExpParams;
        use crate::simulate::simulate;

        let truth = ExpParams::new(2.0, 0.6, 0.5);
        let events = simulate(&truth, SESSION, 777);
        // A flat profile is the honest reference: no seasonality to remove.
        let profile = IntradayProfile::flat(SESSION, 26);
        let transformed = profile.transform(&events);

        let cfg = FitConfig::default();
        let before = fit(&events, SESSION, &cfg).expect("fit");
        let after = fit(&transformed, SESSION, &cfg).expect("fit");
        assert!(
            (after.params.n - before.params.n).abs() < 0.02,
            "flat transform changed n: {} -> {}",
            before.params.n,
            after.params.n
        );
    }

    #[test]
    fn segments_reproduce_the_expected_event_count() {
        let profile = IntradayProfile::from_relative_rates(SESSION, &u_shape(13));
        let segments = profile.to_segments(10_000.0);
        let expected: f64 = segments.iter().map(|(d, r)| d * r).sum();
        assert!(
            (expected - 10_000.0).abs() < 1e-6,
            "segments imply {expected} events"
        );
    }

    #[test]
    fn peak_to_trough_reports_seasonality_strength() {
        let profile = IntradayProfile::from_relative_rates(SESSION, &u_shape(13));
        // The U-shape spans 1.0 to 4.0 before normalisation.
        assert!(
            (profile.peak_to_trough() - 4.0).abs() < 0.01,
            "got {}",
            profile.peak_to_trough()
        );
    }
}
