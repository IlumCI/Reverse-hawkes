//! Validation of event streams before calibration.
//!
//! This exists because of a specific and dangerous failure mode. The
//! compensator term of the Hawkes log-likelihood contains `T - t_k`, so an
//! event lying outside the stated observation window makes that quantity
//! negative and the exponential blows up. The likelihood stays *finite*, the
//! optimiser converges, and a plausible-looking set of parameters is returned.
//! Nothing signals that the answer is meaningless.
//!
//! Measured on a 211-event sample: fitting with a window half the length of
//! the data returned `n = 0.80, beta = 8.44` with no error, against true
//! values of `n = 0.5, beta = 2.0`. The log-likelihood at the true parameters
//! was `+3.5e43` rather than `-23.9`.
//!
//! This is not a hypothetical. The rolling-window sweep slices event streams
//! by time, so a single off-by-one on a window boundary produces exactly this
//! input. Unsorted input fails the same way: the inter-event delta goes
//! negative and the decay term becomes a growth term.
//!
//! Validation is therefore mandatory at every calibration entry point. It is a
//! single O(N) pass, negligible against the many likelihood evaluations that
//! follow, and it is deliberately done once at the API boundary rather than
//! inside the hot loop.

/// Why an event stream cannot be calibrated.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum EventError {
    #[error("observation window must be positive and finite, got {0}")]
    InvalidWindow(f64),

    #[error("event at index {index} is not a finite number ({value})")]
    NotFinite { index: usize, value: f64 },

    #[error(
        "events are not in chronological order: index {index} has time {time}, \
         which precedes {previous} at index {}", index.saturating_sub(1)
    )]
    Unsorted {
        index: usize,
        time: f64,
        previous: f64,
    },

    #[error(
        "event at index {index} has time {time}, outside the observation window \
         [0, {t_max}]; the compensator would be evaluated with a negative \
         elapsed time and the fit would silently return meaningless parameters"
    )]
    OutsideWindow { index: usize, time: f64, t_max: f64 },
}

/// Check that `t_max` describes a usable observation window.
pub fn validate_window(t_max: f64) -> Result<(), EventError> {
    if t_max <= 0.0 || !t_max.is_finite() || t_max.is_nan() {
        return Err(EventError::InvalidWindow(t_max));
    }
    Ok(())
}

/// Check an event stream against the observation window `[0, t_max]`.
///
/// Verifies in one pass that the window is usable and that every timestamp is
/// finite, non-decreasing, and inside the window. Repeated timestamps are
/// **allowed**: exchange feeds routinely bundle messages onto identical
/// timestamps, and the recursion handles a zero inter-event gap correctly.
pub fn validate_events(times: &[f64], t_max: f64) -> Result<(), EventError> {
    validate_window(t_max)?;

    let mut previous = f64::NEG_INFINITY;
    for (index, &time) in times.iter().enumerate() {
        if !time.is_finite() {
            return Err(EventError::NotFinite { index, value: time });
        }
        if time < previous {
            return Err(EventError::Unsorted {
                index,
                time,
                previous,
            });
        }
        if time < 0.0 || time > t_max {
            return Err(EventError::OutsideWindow { index, time, t_max });
        }
        previous = time;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_a_well_formed_stream() {
        assert_eq!(validate_events(&[0.0, 1.0, 2.5, 10.0], 10.0), Ok(()));
    }

    #[test]
    fn accepts_an_empty_stream() {
        assert_eq!(validate_events(&[], 10.0), Ok(()));
    }

    /// Exchange feeds bundle messages onto identical timestamps, so ties must
    /// not be treated as an error.
    #[test]
    fn accepts_repeated_timestamps() {
        assert_eq!(validate_events(&[1.0, 1.0, 1.0, 2.0], 10.0), Ok(()));
    }

    #[test]
    fn accepts_events_exactly_on_the_boundaries() {
        assert_eq!(validate_events(&[0.0, 10.0], 10.0), Ok(()));
    }

    #[test]
    fn rejects_a_non_positive_window() {
        assert_eq!(
            validate_events(&[1.0], 0.0),
            Err(EventError::InvalidWindow(0.0))
        );
        assert_eq!(
            validate_events(&[1.0], -5.0),
            Err(EventError::InvalidWindow(-5.0))
        );
        assert!(matches!(
            validate_events(&[1.0], f64::INFINITY),
            Err(EventError::InvalidWindow(_))
        ));
    }

    #[test]
    fn rejects_non_finite_timestamps() {
        assert!(matches!(
            validate_events(&[1.0, f64::NAN, 3.0], 10.0),
            Err(EventError::NotFinite { index: 1, .. })
        ));
        assert!(matches!(
            validate_events(&[1.0, f64::INFINITY], 10.0),
            Err(EventError::NotFinite { index: 1, .. })
        ));
    }

    #[test]
    fn rejects_unsorted_events() {
        assert!(matches!(
            validate_events(&[1.0, 5.0, 2.0], 10.0),
            Err(EventError::Unsorted { index: 2, .. })
        ));
    }

    /// The bug this module exists for: a window shorter than the data.
    #[test]
    fn rejects_events_beyond_the_window() {
        assert!(matches!(
            validate_events(&[1.0, 2.0, 99.0], 10.0),
            Err(EventError::OutsideWindow { index: 2, .. })
        ));
    }

    #[test]
    fn rejects_negative_times() {
        assert!(matches!(
            validate_events(&[-1.0, 2.0], 10.0),
            Err(EventError::OutsideWindow { index: 0, .. })
        ));
    }

    /// Ordering matters: a NaN must be reported as such rather than being
    /// misreported as an ordering failure by a comparison that returns false.
    #[test]
    fn reports_nan_as_non_finite_not_as_unsorted() {
        assert!(matches!(
            validate_events(&[5.0, f64::NAN], 10.0),
            Err(EventError::NotFinite { .. })
        ));
    }
}
