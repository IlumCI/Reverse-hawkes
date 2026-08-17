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

/// Bounds enforced on the parameters during calibration.
///
/// # Why a lower bound on `beta` is necessary
///
/// The kernel memory is `1 / beta`. When that exceeds the observation window
/// the kernel is effectively *constant* across all the data, and becomes
/// indistinguishable from the background rate `mu`. The likelihood can then
/// trade freely between them, and the optimiser will happily walk into that
/// direction because it wins by a fraction of a nat.
///
/// Measured before this bound existed: roughly 5% of pure Poisson streams
/// (true `n = 0`) calibrated to `n = 2.0` — the cap — with `beta` around
/// `1e-5`, a memory 45 times longer than the window that produced the data.
/// Those fits converged cleanly and had higher likelihood than the honest
/// Poisson solution. Nothing about the result looked wrong.
///
/// Bounding `beta` from below so the kernel memory cannot exceed the window is
/// an identifiability constraint, not a regularisation choice: outside it the
/// branching ratio simply is not estimable from the data at hand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamBounds {
    /// Smallest permitted decay rate, i.e. the longest permitted kernel memory.
    pub beta_min: f64,
    /// Largest permitted branching ratio.
    pub n_max: f64,
}

impl Default for ParamBounds {
    fn default() -> Self {
        Self {
            beta_min: 0.0,
            n_max: N_MAX,
        }
    }
}

impl ParamBounds {
    /// Bounds appropriate for a window of length `t_max`, allowing kernel
    /// memory up to `memory_fraction` times the window.
    ///
    /// A fraction of 1.0 means the excitation must decay within the span of
    /// the data, which is the weakest bound that keeps `n` identifiable.
    pub fn for_window(t_max: f64, memory_fraction: f64) -> Self {
        assert!(t_max > 0.0 && memory_fraction > 0.0);
        Self {
            beta_min: 1.0 / (memory_fraction * t_max),
            n_max: N_MAX,
        }
    }

    /// Longest kernel memory this bound permits.
    pub fn max_memory(&self) -> f64 {
        if self.beta_min > 0.0 {
            1.0 / self.beta_min
        } else {
            f64::INFINITY
        }
    }
}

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
    /// Constraints (`mu > 0`, `0 < n < n_max`, `beta > beta_min`) are enforced
    /// by construction through this reparameterisation, which lets us use an
    /// unconstrained quasi-Newton method instead of a bounded solver.
    pub fn to_unconstrained_with(self, bounds: &ParamBounds) -> [f64; 3] {
        [
            self.mu.ln(),
            logit(self.n / bounds.n_max),
            (self.beta - bounds.beta_min).max(1e-300).ln(),
        ]
    }

    /// Inverse of [`ExpParams::to_unconstrained_with`].
    pub fn from_unconstrained_with(theta: &[f64; 3], bounds: &ParamBounds) -> Self {
        Self {
            mu: clamped_exp(theta[0]),
            n: bounds.n_max * sigmoid(theta[1]),
            beta: bounds.beta_min + clamped_exp(theta[2]),
        }
    }

    /// Chain-rule factors `d(param)/d(theta)` under `bounds`.
    pub fn unconstrained_jacobian_with(&self, bounds: &ParamBounds) -> [f64; 3] {
        let s = self.n / bounds.n_max;
        [
            self.mu,
            bounds.n_max * s * (1.0 - s),
            self.beta - bounds.beta_min,
        ]
    }

    /// Unbounded mapping, equivalent to [`ParamBounds::default`].
    pub fn to_unconstrained(self) -> [f64; 3] {
        self.to_unconstrained_with(&ParamBounds::default())
    }

    /// Inverse of [`ExpParams::to_unconstrained`].
    pub fn from_unconstrained(theta: &[f64; 3]) -> Self {
        Self::from_unconstrained_with(theta, &ParamBounds::default())
    }

    /// Chain-rule factors under the default (unbounded) mapping.
    pub fn unconstrained_jacobian(&self) -> [f64; 3] {
        self.unconstrained_jacobian_with(&ParamBounds::default())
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
        assert!(ExpParams::new(1.0, 1.5, 3.0)
            .stationary_intensity()
            .is_none());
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
