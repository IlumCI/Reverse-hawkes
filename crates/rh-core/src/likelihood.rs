//! Log-likelihood of the exponential-kernel Hawkes process.
//!
//! For an exponential kernel the whole likelihood collapses to a single
//! forward recursion, so evaluating it is O(N) rather than the O(N^2) implied
//! by the double sum. This matters: the rolling-window sweep performs on the
//! order of tens of millions of fits, and each fit needs many likelihood
//! evaluations, so the naive form is not merely slow but infeasible.
//!
//! With `lambda_i = mu + n*beta*R_i` and
//!
//! ```text
//! R_1 = 0
//! R_i = exp(-beta * (t_i - t_{i-1})) * (1 + R_{i-1})
//! ```
//!
//! the log-likelihood on `[0, T]` is
//!
//! ```text
//! LL = sum_i log(lambda_i) - mu*T - n * sum_i (1 - exp(-beta*(T - t_i)))
//! ```

use crate::params::ExpParams;

/// Floor applied to the conditional intensity before taking a logarithm.
///
/// The optimiser explores regions where `mu` is tiny; without this the first
/// event (which has `R_1 = 0`, hence `lambda_1 = mu`) can drive the objective
/// to `-inf` and poison the line search.
const LAMBDA_FLOOR: f64 = 1e-300;

/// Log-likelihood only. See [`log_likelihood_and_grad`] when gradients are
/// also needed; it costs the same asymptotically.
pub fn log_likelihood(events: &[f64], t_max: f64, params: &ExpParams) -> f64 {
    log_likelihood_and_grad(events, t_max, params).0
}

/// Log-likelihood together with its gradient with respect to `(mu, n, beta)`
/// in natural (constrained) coordinates.
///
/// Both are produced by the same single pass over the event stream.
pub fn log_likelihood_and_grad(events: &[f64], t_max: f64, params: &ExpParams) -> (f64, [f64; 3]) {
    let ExpParams { mu, n, beta } = *params;

    if events.is_empty() {
        // No events: only the background term of the compensator survives.
        return (-mu * t_max, [-t_max, 0.0, 0.0]);
    }

    let mut ll = 0.0_f64;
    // Gradient accumulators for the sum-of-log-intensities term.
    let mut d_mu = 0.0_f64;
    let mut d_n = 0.0_f64;
    let mut d_beta = 0.0_f64;

    // R_i and its derivative with respect to beta, carried recursively.
    let mut r = 0.0_f64;
    let mut dr_dbeta = 0.0_f64;

    for i in 0..events.len() {
        if i > 0 {
            let dt = events[i] - events[i - 1];
            let decay = (-beta * dt).exp();
            // Order matters: dr_dbeta depends on the previous r.
            dr_dbeta = -dt * decay * (1.0 + r) + decay * dr_dbeta;
            r = decay * (1.0 + r);
        }

        let lambda = (mu + n * beta * r).max(LAMBDA_FLOOR);
        ll += lambda.ln();

        let inv = 1.0 / lambda;
        d_mu += inv;
        d_n += beta * r * inv;
        d_beta += n * (r + beta * dr_dbeta) * inv;
    }

    // Compensator: mu*T + n * sum_i (1 - exp(-beta*(T - t_i))).
    let mut compensator_kernel = 0.0_f64;
    let mut d_compensator_dbeta = 0.0_f64;
    for &t in events {
        let s = t_max - t;
        let e = (-beta * s).exp();
        compensator_kernel += 1.0 - e;
        d_compensator_dbeta += s * e;
    }

    ll -= mu * t_max + n * compensator_kernel;
    d_mu -= t_max;
    d_n -= compensator_kernel;
    d_beta -= n * d_compensator_dbeta;

    (ll, [d_mu, d_n, d_beta])
}

/// Direct O(N^2) evaluation of the same log-likelihood.
///
/// Kept solely as a correctness oracle for the recursive form; never use it in
/// the sweep.
pub fn log_likelihood_naive(events: &[f64], t_max: f64, params: &ExpParams) -> f64 {
    let ExpParams { mu, n, beta } = *params;
    let alpha = n * beta;

    let mut ll = 0.0_f64;
    for (i, &ti) in events.iter().enumerate() {
        let excitation: f64 = events[..i]
            .iter()
            .map(|&tj| (-beta * (ti - tj)).exp())
            .sum();
        let lambda = (mu + alpha * excitation).max(LAMBDA_FLOOR);
        ll += lambda.ln();
    }

    let compensator: f64 = mu * t_max
        + events
            .iter()
            .map(|&t| n * (1.0 - (-beta * (t_max - t)).exp()))
            .sum::<f64>();

    ll - compensator
}

/// Compensator `Lambda(t_k)` evaluated at each event time.
///
/// Uses the identity `Lambda(t_k) = mu*t_k + n*((k-1) - R_k)`, which reuses the
/// same recursion as the likelihood and so is O(N). Feeding these values
/// through the time-rescaling theorem is how goodness of fit is assessed.
pub fn compensator_at_events(events: &[f64], params: &ExpParams) -> Vec<f64> {
    let ExpParams { mu, n, beta } = *params;
    let mut out = Vec::with_capacity(events.len());
    let mut r = 0.0_f64;
    let mut previous: Option<f64> = None;

    for (i, &t) in events.iter().enumerate() {
        if let Some(prev) = previous {
            r = (-beta * (t - prev)).exp() * (1.0 + r);
        }
        out.push(mu * t + n * (i as f64 - r));
        previous = Some(t);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulate::simulate;

    fn sample_events() -> Vec<f64> {
        simulate(&ExpParams::new(1.0, 0.5, 2.0), 60.0, 99)
    }

    #[test]
    fn recursive_matches_naive() {
        let events = sample_events();
        assert!(events.len() > 20, "need a non-trivial sample");

        for p in [
            ExpParams::new(1.0, 0.5, 2.0),
            ExpParams::new(0.2, 0.9, 0.5),
            ExpParams::new(5.0, 0.1, 10.0),
        ] {
            let fast = log_likelihood(&events, 60.0, &p);
            let slow = log_likelihood_naive(&events, 60.0, &p);
            assert!(
                (fast - slow).abs() < 1e-8 * slow.abs().max(1.0),
                "params {p:?}: recursive {fast} vs naive {slow}"
            );
        }
    }

    #[test]
    fn gradient_matches_central_difference() {
        let events = sample_events();
        let t_max = 60.0;
        let p = ExpParams::new(0.8, 0.55, 1.7);
        let (_, grad) = log_likelihood_and_grad(&events, t_max, &p);

        let h = 1e-6;
        let bump = |i: usize, d: f64| {
            let mut q = p;
            match i {
                0 => q.mu += d,
                1 => q.n += d,
                _ => q.beta += d,
            }
            log_likelihood(&events, t_max, &q)
        };

        for (i, &analytic) in grad.iter().enumerate() {
            let numeric = (bump(i, h) - bump(i, -h)) / (2.0 * h);
            assert!(
                (numeric - analytic).abs() < 1e-4 * numeric.abs().max(1.0),
                "component {i}: analytic {analytic} vs numeric {numeric}"
            );
        }
    }

    #[test]
    fn empty_event_stream_reduces_to_background() {
        let p = ExpParams::new(2.0, 0.5, 1.0);
        let (ll, grad) = log_likelihood_and_grad(&[], 10.0, &p);
        assert!((ll - (-20.0)).abs() < 1e-12);
        assert!((grad[0] - (-10.0)).abs() < 1e-12);
    }

    #[test]
    fn poisson_limit_matches_closed_form() {
        // With n = 0 the process is Poisson(mu) and the likelihood collapses to
        // N*log(mu) - mu*T.
        let events = sample_events();
        let t_max = 60.0;
        let p = ExpParams::new(1.3, 0.0, 2.0);
        let expected = events.len() as f64 * 1.3_f64.ln() - 1.3 * t_max;
        let got = log_likelihood(&events, t_max, &p);
        assert!((got - expected).abs() < 1e-9, "{got} vs {expected}");
    }

    #[test]
    fn compensator_is_increasing_and_matches_direct_sum() {
        let events = sample_events();
        let p = ExpParams::new(1.0, 0.5, 2.0);
        let comp = compensator_at_events(&events, &p);
        assert!(
            comp.windows(2).all(|w| w[1] >= w[0]),
            "compensator must be non-decreasing"
        );

        // Direct O(N^2) evaluation of Lambda(t_k) for a few indices.
        for &k in &[0usize, 5, 17] {
            if k >= events.len() {
                continue;
            }
            let tk = events[k];
            let direct: f64 = p.mu * tk
                + events[..=k]
                    .iter()
                    .map(|&ti| p.n * (1.0 - (-p.beta * (tk - ti)).exp()))
                    .sum::<f64>();
            assert!(
                (comp[k] - direct).abs() < 1e-9 * direct.abs().max(1.0),
                "k={k}: recursive {} vs direct {direct}",
                comp[k]
            );
        }
    }
}
