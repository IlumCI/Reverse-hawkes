//! Maximum-likelihood calibration of the exponential Hawkes model.
//!
//! Two things here are not optional conveniences but corrections for
//! documented failure modes:
//!
//! 1. **Multi-start.** Filimonov & Sornette report that the Hawkes
//!    log-likelihood has a complicated shape with multiple local extrema, and
//!    that finding the absolute maximum requires an exhaustive search rather
//!    than a single descent. A single-start fit will silently return a local
//!    optimum on a non-trivial fraction of windows.
//! 2. **Reparameterisation.** Optimising in unconstrained coordinates (see
//!    [`crate::params::ExpParams::to_unconstrained`]) keeps `mu`, `n` and
//!    `beta` in their valid ranges by construction, so no bounded solver or
//!    penalty term is needed.

use crate::likelihood::log_likelihood_and_grad;
use crate::optimize::{minimize, BfgsConfig, BfgsOutcome};
use crate::params::{ExpParams, ParamBounds};
use crate::validate::{validate_events, EventError};

/// Configuration for a calibration run.
#[derive(Debug, Clone)]
pub struct FitConfig {
    /// Branching-ratio values used to seed the multi-start grid.
    pub start_branching_ratios: Vec<f64>,
    /// Multipliers on `1 / mean_interevent_time` used to seed `beta`.
    pub start_beta_multipliers: Vec<f64>,
    pub bfgs: BfgsConfig,
    /// Minimum number of events required to attempt a fit.
    ///
    /// Filimonov & Sornette use windows containing at least ~100 events;
    /// below that the estimate of `n` is too noisy to act on.
    pub min_events: usize,
    /// Longest permitted kernel memory, as a multiple of the window length.
    ///
    /// A kernel whose memory exceeds the observation window is constant across
    /// the data and cannot be told apart from the background rate, so `n`
    /// stops being identifiable. Leaving this unbounded made roughly 5% of
    /// pure Poisson streams calibrate to the branching-ratio cap. See
    /// [`ParamBounds`].
    pub max_kernel_memory: f64,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            start_branching_ratios: vec![0.2, 0.5, 0.8],
            start_beta_multipliers: vec![0.5, 2.0, 10.0],
            bfgs: BfgsConfig::default(),
            min_events: 100,
            max_kernel_memory: 1.0,
        }
    }
}

impl FitConfig {
    /// A cheaper configuration for exploratory work and tests, where the full
    /// nine-point grid is more than the problem needs.
    pub fn fast() -> Self {
        Self {
            start_branching_ratios: vec![0.3, 0.7],
            start_beta_multipliers: vec![1.0, 5.0],
            min_events: 10,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FitResult {
    pub params: ExpParams,
    pub log_likelihood: f64,
    /// Number of multi-start runs that produced a usable optimum.
    pub successful_starts: usize,
    /// Number of starts whose optimum was materially worse than the best,
    /// i.e. direct evidence of multiple local optima on this window.
    pub distinct_local_optima: usize,
    pub converged: bool,
    pub n_events: usize,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum FitError {
    #[error("too few events: {got} < {required}")]
    TooFewEvents { got: usize, required: usize },
    #[error(transparent)]
    InvalidEvents(#[from] EventError),
    #[error("all {0} optimiser starts failed to produce a finite optimum")]
    AllStartsFailed(usize),
}

/// Calibrate `(mu, n, beta)` on `events` observed over `[0, t_max]`.
pub fn fit(events: &[f64], t_max: f64, cfg: &FitConfig) -> Result<FitResult, FitError> {
    // Structural validation first. An event outside the window makes the
    // compensator's elapsed time negative and yields a confident, meaningless
    // fit rather than an error; see `crate::validate`.
    validate_events(events, t_max)?;
    if events.len() < cfg.min_events {
        return Err(FitError::TooFewEvents {
            got: events.len(),
            required: cfg.min_events,
        });
    }

    let bounds = ParamBounds::for_window(t_max, cfg.max_kernel_memory);

    // Objective: negative log-likelihood in unconstrained coordinates.
    let objective = |theta: &[f64], grad_out: &mut [f64]| {
        let t = [theta[0], theta[1], theta[2]];
        let params = ExpParams::from_unconstrained_with(&t, &bounds);
        let (ll, grad) = log_likelihood_and_grad(events, t_max, &params);
        if !ll.is_finite() {
            grad_out.fill(0.0);
            return f64::INFINITY;
        }
        let jac = params.unconstrained_jacobian_with(&bounds);
        // Chain rule, negated because we minimise.
        for i in 0..3 {
            grad_out[i] = -grad[i] * jac[i];
        }
        -ll
    };

    let rate = events.len() as f64 / t_max;
    let mean_interval = t_max / events.len() as f64;

    let mut best: Option<(BfgsOutcome, ExpParams)> = None;
    let mut successful_starts = 0usize;
    let mut optima: Vec<f64> = Vec::new();

    for &n0 in &cfg.start_branching_ratios {
        for &bm in &cfg.start_beta_multipliers {
            // Seed mu consistently with the observed rate: for a stationary
            // process rate = mu / (1 - n), so mu = rate * (1 - n). This puts
            // every start on the manifold that reproduces the observed event
            // count, which converges far more reliably than a fixed guess.
            let mu0 = (rate * (1.0 - n0)).max(1e-8);
            let beta0 = (bm / mean_interval).max(bounds.beta_min * 2.0);
            let start = ExpParams::new(mu0, n0, beta0).to_unconstrained_with(&bounds);

            let outcome = minimize(objective, &start, &cfg.bfgs);
            if !outcome.value.is_finite() {
                continue;
            }
            successful_starts += 1;
            optima.push(outcome.value);

            let theta = [outcome.x[0], outcome.x[1], outcome.x[2]];
            let params = ExpParams::from_unconstrained_with(&theta, &bounds);
            match &best {
                Some((b, _)) if b.value <= outcome.value => {}
                _ => best = Some((outcome, params)),
            }
        }
    }

    let (outcome, params) = best.ok_or(FitError::AllStartsFailed(
        cfg.start_branching_ratios.len() * cfg.start_beta_multipliers.len(),
    ))?;

    // Count starts that landed somewhere materially worse than the best. A
    // non-zero count on real data is the empirical justification for keeping
    // multi-start switched on.
    let tolerance = 1e-4 * outcome.value.abs().max(1.0);
    let distinct_local_optima = optima
        .iter()
        .filter(|&&v| v > outcome.value + tolerance)
        .count();

    Ok(FitResult {
        params,
        log_likelihood: -outcome.value,
        successful_starts,
        distinct_local_optima,
        converged: outcome.converged,
        n_events: events.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulate::{simulate, simulate_poisson};

    /// The central correctness test: calibrate on data generated from known
    /// parameters and check that we recover them.
    #[test]
    fn recovers_known_parameters() {
        let truth = ExpParams::new(1.0, 0.6, 2.0);
        // A long window is needed for the estimates to concentrate; this is
        // roughly 50k events.
        let events = simulate(&truth, 20_000.0, 2024);
        let fit = fit(&events, 20_000.0, &FitConfig::default()).expect("fit should succeed");

        assert!(
            (fit.params.n - truth.n).abs() < 0.05,
            "n: got {} want {}",
            fit.params.n,
            truth.n
        );
        assert!(
            (fit.params.mu - truth.mu).abs() / truth.mu < 0.15,
            "mu: got {} want {}",
            fit.params.mu,
            truth.mu
        );
        assert!(
            (fit.params.beta - truth.beta).abs() / truth.beta < 0.20,
            "beta: got {} want {}",
            fit.params.beta,
            truth.beta
        );
    }

    #[test]
    fn recovers_parameters_across_the_branching_ratio_range() {
        for (n_true, seed) in [(0.3, 11_u64), (0.5, 12), (0.8, 13)] {
            let truth = ExpParams::new(1.0, n_true, 1.5);
            let events = simulate(&truth, 20_000.0, seed);
            let fit = fit(&events, 20_000.0, &FitConfig::default()).expect("fit should succeed");
            assert!(
                (fit.params.n - n_true).abs() < 0.06,
                "n_true {n_true}: recovered {}",
                fit.params.n
            );
        }
    }

    /// A Poisson stream has no self-excitation. If the estimator reports a
    /// meaningful branching ratio here, every downstream detection is suspect.
    #[test]
    fn poisson_data_yields_near_zero_branching_ratio() {
        let events = simulate_poisson(5.0, 20_000.0, 77);
        let fit = fit(&events, 20_000.0, &FitConfig::default()).expect("fit should succeed");
        assert!(
            fit.params.n < 0.1,
            "Poisson data produced n = {}, which would be a false positive",
            fit.params.n
        );
    }

    #[test]
    fn fitted_likelihood_beats_the_truth_on_its_own_sample() {
        // The MLE must, by definition, achieve at least the likelihood of the
        // true parameters on the realised sample. This catches optimiser
        // failures that a parameter-tolerance test can miss.
        let truth = ExpParams::new(1.0, 0.6, 2.0);
        let events = simulate(&truth, 5_000.0, 31);
        let fit = fit(&events, 5_000.0, &FitConfig::default()).expect("fit should succeed");
        let ll_truth = crate::likelihood::log_likelihood(&events, 5_000.0, &truth);
        assert!(
            fit.log_likelihood >= ll_truth - 1e-6,
            "MLE likelihood {} below truth {}",
            fit.log_likelihood,
            ll_truth
        );
    }

    #[test]
    fn rejects_windows_below_the_event_floor() {
        let events = vec![0.1, 0.2, 0.3];
        let err = fit(&events, 1.0, &FitConfig::default()).unwrap_err();
        assert_eq!(
            err,
            FitError::TooFewEvents {
                got: 3,
                required: 100
            }
        );
    }

    #[test]
    fn rejects_invalid_window() {
        let events: Vec<f64> = (0..200).map(|i| i as f64 * 0.01).collect();
        assert!(matches!(
            fit(&events, 0.0, &FitConfig::default()),
            Err(FitError::InvalidEvents(EventError::InvalidWindow(_)))
        ));
    }

    /// Regression test for a bug that returned confident, meaningless
    /// parameters. Fitting a 211-event stream against a window half its
    /// length previously reported n = 0.80 and beta = 8.44 with no error,
    /// against true values of n = 0.5 and beta = 2.0.
    #[test]
    fn rejects_events_beyond_the_window_instead_of_fitting_garbage() {
        let truth = ExpParams::new(1.0, 0.5, 2.0);
        let events = simulate(&truth, 100.0, 1);
        assert!(events.len() > 100, "need enough events to clear the floor");
        assert!(matches!(
            fit(&events, 50.0, &FitConfig::default()),
            Err(FitError::InvalidEvents(EventError::OutsideWindow { .. }))
        ));
    }

    /// Unsorted input turns the kernel's decay term into a growth term. It
    /// previously fitted without complaint.
    #[test]
    fn rejects_unsorted_events_instead_of_fitting_garbage() {
        let truth = ExpParams::new(1.0, 0.5, 2.0);
        let mut events = simulate(&truth, 100.0, 1);
        events.swap(10, 200);
        assert!(matches!(
            fit(&events, 100.0, &FitConfig::default()),
            Err(FitError::InvalidEvents(EventError::Unsorted { .. }))
        ));
    }

    /// A non-finite timestamp previously surfaced only as "all optimiser
    /// starts failed", which points at the solver rather than the data.
    #[test]
    fn reports_non_finite_timestamps_precisely() {
        let truth = ExpParams::new(1.0, 0.5, 2.0);
        let mut events = simulate(&truth, 100.0, 1);
        events[5] = f64::NAN;
        assert!(matches!(
            fit(&events, 100.0, &FitConfig::default()),
            Err(FitError::InvalidEvents(EventError::NotFinite {
                index: 5,
                ..
            }))
        ));
    }

    /// Bundled exchange timestamps are legitimate input and must still fit.
    #[test]
    fn tolerates_repeated_timestamps() {
        let truth = ExpParams::new(1.0, 0.5, 2.0);
        let mut events = simulate(&truth, 2_000.0, 9);
        // Collapse every pair onto a shared timestamp, emulating packet
        // bundling by an exchange feed.
        for i in (1..events.len()).step_by(2) {
            events[i] = events[i - 1];
        }
        let res = fit(&events, 2_000.0, &FitConfig::default())
            .expect("bundled timestamps must remain fittable");
        assert!(res.params.n.is_finite() && res.params.n >= 0.0);
    }
}
