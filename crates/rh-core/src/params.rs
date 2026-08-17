//! Parameterisation of the exponential-kernel Hawkes process.
//!
//! The conditional intensity is
//!
//! ```text
//! lambda(t) = mu + n*beta * sum_{t_i < t} exp(-beta * (t - t_i))
//! ```
//!
//! We parameterise by `(mu, n, beta)` rather than the more common
//! `(mu, alpha, beta)` because the branching ratio `n = alpha / beta` is the
//! quantity of interest: it is the integral of the memory kernel, and for a
//! stationary process it equals the fraction of events that were generated
//! endogenously.

use serde::{Deserialize, Serialize};

/// Upper bound imposed on `n` during calibration.
///
/// The stationarity condition for a Hawkes process is `n < 1`, but the
/// likelihood remains well defined for `n >= 1` over a finite observation
/// window. Supercritical windows are exactly what cascade detection is looking
/// for, so we deliberately allow the optimiser to report `n > 1` rather than
/// pinning it at the stationarity boundary. Note that the "fraction of events
/// that are endogenous" reading of `n` only holds in the subcritical regime;
/// above 1 it should be read purely as a criticality gauge.
pub const N_MAX: f64 = 2.0;

/// Parameters of a univariate exponential-kernel Hawkes process.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExpParams {
    /// Background (exogenous) intensity, events per unit time.
    pub mu: f64,
    /// Branching ratio, `n = alpha / beta`.
    pub n: f64,
    /// Kernel decay rate; `1/beta` is the excitation timescale.
    pub beta: f64,
}

impl ExpParams {
    pub fn new(mu: f64, n: f64, beta: f64) -> Self {
        Self { mu, n, beta }
    }

    /// Kernel amplitude `alpha = n * beta`.
    pub fn alpha(&self) -> f64 {
        self.n * self.beta
    }

    /// Whether the process is stationary (`n < 1`).
    pub fn is_stationary(&self) -> bool {
        self.n < 1.0
    }

    /// Stationary mean intensity, `mu / (1 - n)`. `None` if supercritical,
    /// where no stationary distribution exists.
    pub fn stationary_intensity(&self) -> Option<f64> {
        if self.is_stationary() {
            Some(self.mu / (1.0 - self.n))
        } else {
            None
        }
    }

    pub fn is_finite_and_valid(&self) -> bool {
        self.mu.is_finite()
            && self.n.is_finite()
            && self.beta.is_finite()
            && self.mu > 0.0
            && self.n >= 0.0
            && self.beta > 0.0
    }

    /// Map to the unconstrained coordinates the optimiser works in.
    ///
    /// Constraints (`mu > 0`, `0 < n < N_MAX`, `beta > 0`) are enforced by
    /// construction through this reparameterisation, which lets us use an
    /// unconstrained quasi-Newton method instead of a bounded solver.
    pub fn to_unconstrained(self) -> [f64; 3] {
        [
            self.mu.ln(),
            logit(self.n / N_MAX),
            self.beta.ln(),
        ]
    }

    /// Inverse of [`ExpParams::to_unconstrained`].
    pub fn from_unconstrained(theta: &[f64; 3]) -> Self {
        Self {
            mu: clamped_exp(theta[0]),
            n: N_MAX * sigmoid(theta[1]),
            beta: clamped_exp(theta[2]),
        }
    }

    /// Chain-rule factors `d(param)/d(theta)` for converting a gradient in
    /// natural coordinates to one in unconstrained coordinates.
    pub fn unconstrained_jacobian(&self) -> [f64; 3] {
        let s = self.n / N_MAX;
        [self.mu, N_MAX * s * (1.0 - s), self.beta]
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        // Numerically stable branch for large negative x.
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    (p / (1.0 - p)).ln()
}

/// `exp` with the argument clamped to keep the optimiser out of overflow.
fn clamped_exp(x: f64) -> f64 {
    x.clamp(-700.0, 700.0).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unconstrained_roundtrip() {
        for p in [
            ExpParams::new(0.5, 0.3, 2.0),
            ExpParams::new(10.0, 0.9, 0.1),
            ExpParams::new(1e-3, 0.01, 100.0),
        ] {
            let theta = p.to_unconstrained();
            let back = ExpParams::from_unconstrained(&theta);
            assert!((back.mu - p.mu).abs() < 1e-9 * p.mu.max(1.0));
            assert!((back.n - p.n).abs() < 1e-9);
            assert!((back.beta - p.beta).abs() < 1e-9 * p.beta.max(1.0));
        }
    }

    #[test]
    fn stationary_intensity_matches_closed_form() {
        let p = ExpParams::new(1.0, 0.5, 3.0);
        assert!((p.stationary_intensity().unwrap() - 2.0).abs() < 1e-12);
        assert!(ExpParams::new(1.0, 1.5, 3.0).stationary_intensity().is_none());
    }

    #[test]
    fn jacobian_matches_numerical_derivative() {
        let theta = [0.3_f64, -0.4, 1.1];
        let p = ExpParams::from_unconstrained(&theta);
        let jac = p.unconstrained_jacobian();
        let h = 1e-6;
        for i in 0..3 {
            let mut up = theta;
            let mut dn = theta;
            up[i] += h;
            dn[i] -= h;
            let pu = ExpParams::from_unconstrained(&up);
            let pd = ExpParams::from_unconstrained(&dn);
            let numeric = match i {
                0 => (pu.mu - pd.mu) / (2.0 * h),
                1 => (pu.n - pd.n) / (2.0 * h),
                _ => (pu.beta - pd.beta) / (2.0 * h),
            };
            assert!(
                (numeric - jac[i]).abs() < 1e-5 * numeric.abs().max(1.0),
                "component {i}: analytic {} vs numeric {numeric}",
                jac[i]
            );
        }
    }
}
