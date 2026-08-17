//! A compact BFGS minimiser with Armijo backtracking.
//!
//! Rolling our own rather than pulling in a general optimisation framework is
//! deliberate: with analytic gradients available the method is a few dozen
//! lines, and keeping it in-tree means the univariate sweep and the
//! multivariate cross-asset fits share one well-tested implementation.
//!
//! The dimension is a runtime value because cross-asset groups vary in size.
//! All workspace is allocated once per [`minimize`] call and reused across
//! iterations, so the per-iteration cost is pure arithmetic.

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

#[derive(Debug, Clone)]
pub struct BfgsOutcome {
    pub x: Vec<f64>,
    pub value: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Dense row-major square matrix, sized once and mutated in place.
struct Workspace {
    d: usize,
    h: Vec<f64>,
    left: Vec<f64>,
    right: Vec<f64>,
    tmp: Vec<f64>,
    out: Vec<f64>,
    dir: Vec<f64>,
    candidate: Vec<f64>,
    s: Vec<f64>,
    y: Vec<f64>,
}

impl Workspace {
    fn new(d: usize) -> Self {
        Self {
            d,
            h: vec![0.0; d * d],
            left: vec![0.0; d * d],
            right: vec![0.0; d * d],
            tmp: vec![0.0; d * d],
            out: vec![0.0; d * d],
            dir: vec![0.0; d],
            candidate: vec![0.0; d],
            s: vec![0.0; d],
            y: vec![0.0; d],
        }
    }

    fn reset_h_to_identity(&mut self) {
        self.h.fill(0.0);
        for i in 0..self.d {
            self.h[i * self.d + i] = 1.0;
        }
    }
}

/// Minimise `objective`, which writes the gradient into its second argument
/// and returns the objective value.
///
/// Non-finite values encountered during the line search are treated as
/// infinitely bad, which keeps the iterate inside the feasible region without
/// explicit constraint handling.
pub fn minimize<F>(mut objective: F, x0: &[f64], cfg: &BfgsConfig) -> BfgsOutcome
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let d = x0.len();
    assert!(d > 0, "cannot minimise over zero parameters");

    let mut x = x0.to_vec();
    let mut g = vec![0.0; d];
    let mut g_new = vec![0.0; d];
    let mut f = objective(&x, &mut g);
    let mut ws = Workspace::new(d);
    ws.reset_h_to_identity();
    let mut iterations = 0;

    if !f.is_finite() {
        return BfgsOutcome {
            x,
            value: f,
            iterations,
            converged: false,
        };
    }

    for _ in 0..cfg.max_iterations {
        if inf_norm(&g) < cfg.gradient_tolerance {
            return BfgsOutcome {
                x,
                value: f,
                iterations,
                converged: true,
            };
        }

        // Quasi-Newton direction: dir = -H g.
        neg_mat_vec(&ws.h, &g, d, &mut ws.dir);
        let mut slope = dot(&g, &ws.dir);

        // If the approximation has degraded to a non-descent direction, reset
        // to steepest descent rather than stalling.
        if !slope.is_finite() || slope >= 0.0 {
            ws.reset_h_to_identity();
            for (slot, gi) in ws.dir.iter_mut().zip(&g) {
                *slot = -gi;
            }
            slope = dot(&g, &ws.dir);
            if slope >= 0.0 {
                return BfgsOutcome {
                    x,
                    value: f,
                    iterations,
                    converged: false,
                };
            }
        }

        // Armijo backtracking.
        let mut step = 1.0_f64;
        let mut moved = false;
        let mut f_new = f;

        for _ in 0..cfg.max_line_search_halvings {
            for ((cand, xi), di) in ws.candidate.iter_mut().zip(&x).zip(&ws.dir) {
                *cand = xi + step * di;
            }
            let fc = objective(&ws.candidate, &mut g_new);
            if fc.is_finite() && fc <= f + cfg.armijo_c1 * step * slope {
                f_new = fc;
                moved = true;
                break;
            }
            step *= 0.5;
        }

        if !moved {
            return BfgsOutcome {
                x,
                value: f,
                iterations,
                converged: false,
            };
        }

        iterations += 1;

        for i in 0..d {
            ws.s[i] = ws.candidate[i] - x[i];
            ws.y[i] = g_new[i] - g[i];
        }

        let converged_on_step = inf_norm(&ws.s) < cfg.step_tolerance;

        x.copy_from_slice(&ws.candidate);
        f = f_new;
        g.copy_from_slice(&g_new);

        if converged_on_step {
            return BfgsOutcome {
                x,
                value: f,
                iterations,
                converged: true,
            };
        }

        // BFGS update, skipped when the curvature condition fails, which would
        // otherwise destroy positive-definiteness of the approximation.
        let sy = dot(&ws.s, &ws.y);
        if sy > 1e-12 {
            bfgs_update(&mut ws, 1.0 / sy);
        }
    }

    BfgsOutcome {
        x,
        value: f,
        iterations,
        converged: false,
    }
}

/// `H <- (I - rho s y^T) H (I - rho y s^T) + rho s s^T`
fn bfgs_update(ws: &mut Workspace, rho: f64) {
    let d = ws.d;

    ws.left.fill(0.0);
    ws.right.fill(0.0);
    for i in 0..d {
        ws.left[i * d + i] = 1.0;
        ws.right[i * d + i] = 1.0;
    }
    for i in 0..d {
        for j in 0..d {
            ws.left[i * d + j] -= rho * ws.s[i] * ws.y[j];
            ws.right[i * d + j] -= rho * ws.y[i] * ws.s[j];
        }
    }

    mat_mul(&ws.left, &ws.h, d, &mut ws.tmp);
    mat_mul(&ws.tmp, &ws.right, d, &mut ws.out);
    for i in 0..d {
        for j in 0..d {
            ws.out[i * d + j] += rho * ws.s[i] * ws.s[j];
        }
    }
    ws.h.copy_from_slice(&ws.out);
}

fn mat_mul(a: &[f64], b: &[f64], d: usize, out: &mut [f64]) {
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0.0;
            for k in 0..d {
                acc += a[i * d + k] * b[k * d + j];
            }
            out[i * d + j] = acc;
        }
    }
}

fn neg_mat_vec(m: &[f64], v: &[f64], d: usize, out: &mut [f64]) {
    for i in 0..d {
        let mut acc = 0.0;
        for k in 0..d {
            acc += m[i * d + k] * v[k];
        }
        out[i] = -acc;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimises_a_quadratic() {
        let objective = |x: &[f64], g: &mut [f64]| {
            g[0] = 2.0 * (x[0] - 1.0);
            g[1] = 4.0 * (x[1] + 2.0);
            g[2] = x[2] - 3.0;
            (x[0] - 1.0).powi(2) + 2.0 * (x[1] + 2.0).powi(2) + 0.5 * (x[2] - 3.0).powi(2)
        };
        let out = minimize(objective, &[0.0, 0.0, 0.0], &BfgsConfig::default());
        assert!(out.converged);
        assert!((out.x[0] - 1.0).abs() < 1e-6);
        assert!((out.x[1] + 2.0).abs() < 1e-6);
        assert!((out.x[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn minimises_rosenbrock_like_valley() {
        let objective = |x: &[f64], g: &mut [f64]| {
            let a = 1.0 - x[0];
            let b = x[1] - x[0] * x[0];
            g[0] = -2.0 * a - 400.0 * x[0] * b;
            g[1] = 200.0 * b;
            g[2] = 2.0 * x[2];
            a * a + 100.0 * b * b + x[2] * x[2]
        };
        let cfg = BfgsConfig {
            max_iterations: 5000,
            ..Default::default()
        };
        let out = minimize(objective, &[-1.2, 1.0, 0.5], &cfg);
        assert!(
            out.value < 1e-8,
            "did not descend the valley: {}",
            out.value
        );
        assert!((out.x[0] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn handles_non_finite_regions_without_escaping() {
        let objective = |x: &[f64], g: &mut [f64]| {
            if x[0] < 0.0 {
                g.fill(0.0);
                return f64::INFINITY;
            }
            g[0] = 2.0 * (x[0] - 0.5);
            g[1] = 2.0 * x[1];
            g[2] = 2.0 * x[2];
            (x[0] - 0.5).powi(2) + x[1] * x[1] + x[2] * x[2]
        };
        let out = minimize(objective, &[1.0, 1.0, 1.0], &BfgsConfig::default());
        assert!(out.x[0] >= 0.0, "escaped the feasible region");
        assert!((out.x[0] - 0.5).abs() < 1e-6);
    }

    /// The multivariate fits use dimensions well above three, so the dynamic
    /// sizing needs its own coverage.
    #[test]
    fn minimises_in_higher_dimensions() {
        let d = 25;
        let target: Vec<f64> = (0..d).map(|i| (i as f64 * 0.37).sin()).collect();
        let objective = |x: &[f64], g: &mut [f64]| {
            let mut v = 0.0;
            for i in 0..x.len() {
                let w = 1.0 + i as f64 * 0.1;
                let diff = x[i] - target[i];
                v += w * diff * diff;
                g[i] = 2.0 * w * diff;
            }
            v
        };
        let out = minimize(objective, &vec![0.0; d], &BfgsConfig::default());
        assert!(out.converged, "should converge in {d} dimensions");
        for (i, (got, want)) in out.x.iter().zip(&target).enumerate() {
            assert!((got - want).abs() < 1e-5, "component {i}");
        }
    }
}
