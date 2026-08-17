//! A compact BFGS minimiser with Armijo backtracking, specialised to the three
//! parameters of the exponential Hawkes model.
//!
//! Rolling our own rather than pulling in a general optimisation framework is
//! deliberate: the problem is fixed at three dimensions with analytic
//! gradients, so the inverse-Hessian approximation is a 3x3 matrix and the
//! whole method is a few dozen lines. That keeps the hot path free of dynamic
//! allocation, which matters when the sweep runs millions of fits on a modest
//! CPU.

pub const DIM: usize = 3;

type Vec3 = [f64; DIM];
type Mat3 = [[f64; DIM]; DIM];

#[derive(Debug, Clone, Copy)]
pub struct BfgsConfig {
    pub max_iterations: usize,
    /// Convergence threshold on the infinity norm of the gradient.
    pub gradient_tolerance: f64,
    /// Convergence threshold on the infinity norm of the parameter step.
    pub step_tolerance: f64,
    /// Armijo sufficient-decrease constant.
    pub armijo_c1: f64,
    pub max_line_search_halvings: usize,
}

impl Default for BfgsConfig {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            gradient_tolerance: 1e-7,
            step_tolerance: 1e-12,
            armijo_c1: 1e-4,
            max_line_search_halvings: 60,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BfgsOutcome {
    pub x: Vec3,
    pub value: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Minimise `objective`, which returns `(value, gradient)` at a point.
///
/// Returns the best point found. Non-finite objective values encountered
/// during the line search are treated as infinitely bad, which keeps the
/// search inside the feasible region without explicit constraint handling.
pub fn minimize<F>(mut objective: F, x0: Vec3, cfg: &BfgsConfig) -> BfgsOutcome
where
    F: FnMut(&Vec3) -> (f64, Vec3),
{
    let mut x = x0;
    let (mut f, mut g) = objective(&x);
    let mut h = identity();
    let mut iterations = 0;

    if !f.is_finite() {
        return BfgsOutcome { x, value: f, iterations, converged: false };
    }

    for _ in 0..cfg.max_iterations {
        if inf_norm(&g) < cfg.gradient_tolerance {
            return BfgsOutcome { x, value: f, iterations, converged: true };
        }

        // Quasi-Newton direction d = -H g.
        let mut d = neg_mat_vec(&h, &g);

        // If the approximation has degraded to a non-descent direction, reset
        // to steepest descent rather than stalling.
        let mut slope = dot(&g, &d);
        if !slope.is_finite() || slope >= 0.0 {
            h = identity();
            d = [-g[0], -g[1], -g[2]];
            slope = dot(&g, &d);
            if slope >= 0.0 {
                return BfgsOutcome { x, value: f, iterations, converged: false };
            }
        }

        // Armijo backtracking.
        let mut step = 1.0_f64;
        let mut moved = false;
        let mut x_new = x;
        let mut f_new = f;
        let mut g_new = g;

        for _ in 0..cfg.max_line_search_halvings {
            let candidate = [x[0] + step * d[0], x[1] + step * d[1], x[2] + step * d[2]];
            let (fc, gc) = objective(&candidate);
            if fc.is_finite() && fc <= f + cfg.armijo_c1 * step * slope {
                x_new = candidate;
                f_new = fc;
                g_new = gc;
                moved = true;
                break;
            }
            step *= 0.5;
        }

        if !moved {
            // Line search exhausted: we are at a point we cannot improve on.
            return BfgsOutcome { x, value: f, iterations, converged: false };
        }

        iterations += 1;

        let s = [x_new[0] - x[0], x_new[1] - x[1], x_new[2] - x[2]];
        let y = [g_new[0] - g[0], g_new[1] - g[1], g_new[2] - g[2]];

        let converged_on_step = inf_norm(&s) < cfg.step_tolerance;

        x = x_new;
        f = f_new;
        g = g_new;

        if converged_on_step {
            return BfgsOutcome { x, value: f, iterations, converged: true };
        }

        // BFGS update, skipped when the curvature condition fails (which would
        // otherwise destroy positive-definiteness of the approximation).
        let sy = dot(&s, &y);
        if sy > 1e-12 {
            h = bfgs_update(&h, &s, &y, 1.0 / sy);
        }
    }

    BfgsOutcome { x, value: f, iterations, converged: false }
}

fn bfgs_update(h: &Mat3, s: &Vec3, y: &Vec3, rho: f64) -> Mat3 {
    // H <- (I - rho s y^T) H (I - rho y s^T) + rho s s^T
    let mut left = identity();
    for i in 0..DIM {
        for j in 0..DIM {
            left[i][j] -= rho * s[i] * y[j];
        }
    }

    let mut right = identity();
    for i in 0..DIM {
        for j in 0..DIM {
            right[i][j] -= rho * y[i] * s[j];
        }
    }

    let tmp = mat_mul(&left, h);
    let mut out = mat_mul(&tmp, &right);
    for i in 0..DIM {
        for j in 0..DIM {
            out[i][j] += rho * s[i] * s[j];
        }
    }
    out
}

fn identity() -> Mat3 {
    let mut m = [[0.0; DIM]; DIM];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; DIM]; DIM];
    for i in 0..DIM {
        for j in 0..DIM {
            let mut acc = 0.0;
            for k in 0..DIM {
                acc += a[i][k] * b[k][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

fn neg_mat_vec(m: &Mat3, v: &Vec3) -> Vec3 {
    let mut out = [0.0; DIM];
    for i in 0..DIM {
        let mut acc = 0.0;
        for k in 0..DIM {
            acc += m[i][k] * v[k];
        }
        out[i] = -acc;
    }
    out
}

fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn inf_norm(v: &Vec3) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimises_a_quadratic() {
        // f(x) = (x0-1)^2 + 2(x1+2)^2 + 0.5(x2-3)^2
        let objective = |x: &Vec3| {
            let v = (x[0] - 1.0).powi(2) + 2.0 * (x[1] + 2.0).powi(2) + 0.5 * (x[2] - 3.0).powi(2);
            let g = [
                2.0 * (x[0] - 1.0),
                4.0 * (x[1] + 2.0),
                1.0 * (x[2] - 3.0),
            ];
            (v, g)
        };
        let out = minimize(objective, [0.0, 0.0, 0.0], &BfgsConfig::default());
        assert!(out.converged, "should converge on a quadratic");
        assert!((out.x[0] - 1.0).abs() < 1e-6);
        assert!((out.x[1] + 2.0).abs() < 1e-6);
        assert!((out.x[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn minimises_rosenbrock_like_valley() {
        // A curved valley in the first two coordinates exercises the
        // Hessian approximation far more than a quadratic does.
        let objective = |x: &Vec3| {
            let a = 1.0 - x[0];
            let b = x[1] - x[0] * x[0];
            let v = a * a + 100.0 * b * b + x[2] * x[2];
            let g = [
                -2.0 * a - 400.0 * x[0] * b,
                200.0 * b,
                2.0 * x[2],
            ];
            (v, g)
        };
        let cfg = BfgsConfig { max_iterations: 5000, ..Default::default() };
        let out = minimize(objective, [-1.2, 1.0, 0.5], &cfg);
        assert!(out.value < 1e-8, "did not descend the valley: {}", out.value);
        assert!((out.x[0] - 1.0).abs() < 1e-3);
        assert!((out.x[1] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn handles_non_finite_regions_without_escaping() {
        // Objective is +inf for x0 < 0; the line search must stay feasible.
        let objective = |x: &Vec3| {
            if x[0] < 0.0 {
                return (f64::INFINITY, [0.0; DIM]);
            }
            let v = (x[0] - 0.5).powi(2) + x[1] * x[1] + x[2] * x[2];
            (v, [2.0 * (x[0] - 0.5), 2.0 * x[1], 2.0 * x[2]])
        };
        let out = minimize(objective, [1.0, 1.0, 1.0], &BfgsConfig::default());
        assert!(out.x[0] >= 0.0, "escaped the feasible region");
        assert!((out.x[0] - 0.5).abs() < 1e-6);
    }
}
