//! Multivariate exponential-kernel Hawkes processes for cross-asset cascade
//! detection.
//!
//! For a group of `d` linked assets the conditional intensity of asset `i` is
//!
//! ```text
//! lambda_i(t) = mu_i + sum_j alpha_ij * sum_{t_k^j < t} exp(-beta * (t - t_k^j))
//! ```
//!
//! and the **branching matrix** is `N_ij = alpha_ij / beta`. Its diagonal is
//! each asset's own self-excitation; its off-diagonal entries are lead-lag
//! relationships measured at the frequency we actually observe, rather than
//! imported from monthly-horizon studies. Criticality of the group is the
//! spectral radius of `N`, not any individual entry.
//!
//! # Why this matters for detection
//!
//! A univariate model is structurally blind to a precursor that lives in a
//! *different* asset. If an industry leader's order flow excites a follower
//! before the follower ignites, only the off-diagonal term can see it.
//!
//! It also separates exogenous from endogenous activity without needing a news
//! feed: a genuine outside shock lifts `mu` across the whole group at once,
//! whereas an endogenous cascade lights up specific off-diagonal paths with
//! lags.
//!
//! # A single shared decay
//!
//! `beta` is shared across all pairs rather than fitted per-pair. Two reasons,
//! and the second is the stronger one:
//!
//! 1. Parameter economy. Per-pair decays would add `d^2` parameters to a model
//!    already carrying `d^2` amplitudes.
//! 2. `beta` is poorly identified on the data we can actually get. The thinning
//!    study shows the decay estimate degrades far faster than the branching
//!    ratio under partial observation, so fitting `d^2` separate decays would
//!    be estimating noise with high confidence.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::optimize::{minimize, BfgsConfig};
use crate::params::N_MAX;

/// Which cross-excitation links are free parameters.
///
/// Restricting the branching matrix to a sparse, externally motivated set of
/// links is what keeps a cross-asset fit affordable: a dense `d x d` matrix
/// costs `d^2` amplitudes, while a leader/follower structure costs `2d - 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct MvSpec {
    pub d: usize,
    /// Free links as `(i, j)`, read as "events in `j` excite `i`".
    pub links: Vec<(usize, usize)>,
}

impl MvSpec {
    /// Every possible link, including all self-excitation. `d^2` amplitudes.
    pub fn full(d: usize) -> Self {
        let mut links = Vec::with_capacity(d * d);
        for i in 0..d {
            for j in 0..d {
                links.push((i, j));
            }
        }
        Self { d, links }
    }

    /// Self-excitation only; equivalent to `d` independent univariate models.
    /// Useful as the null against which cross-excitation is tested.
    pub fn diagonal(d: usize) -> Self {
        Self { d, links: (0..d).map(|i| (i, i)).collect() }
    }

    /// Self-excitation plus one-way influence from `leader` to every other
    /// asset.
    ///
    /// This is the topology implied by both adjacency rules we care about:
    /// an industry leader driving its followers, and an ETF driving its
    /// constituents. Costs `2d - 1` amplitudes instead of `d^2`.
    pub fn star(d: usize, leader: usize) -> Self {
        assert!(leader < d, "leader index out of range");
        let mut links: Vec<(usize, usize)> = (0..d).map(|i| (i, i)).collect();
        for i in 0..d {
            if i != leader {
                links.push((i, leader));
            }
        }
        Self { d, links }
    }

    /// Custom link set. Self-excitation is always included, since an asset
    /// with no self-term is not a Hawkes process in any useful sense.
    pub fn from_links(d: usize, links: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let mut all: Vec<(usize, usize)> = (0..d).map(|i| (i, i)).collect();
        for (i, j) in links {
            assert!(i < d && j < d, "link ({i}, {j}) out of range for d = {d}");
            if i != j {
                all.push((i, j));
            }
        }
        all.sort_unstable();
        all.dedup();
        Self { d, links: all }
    }

    /// Total free parameters: `d` backgrounds, one amplitude per link, one
    /// shared decay.
    pub fn n_params(&self) -> usize {
        self.d + self.links.len() + 1
    }
}

/// Fitted or ground-truth parameters of a multivariate Hawkes process.
///
/// Parameterised by the **branching matrix** rather than by kernel
/// amplitudes. This mirrors the univariate model, and it is not merely
/// cosmetic: storing amplitudes lets `alpha` and `beta` drift independently,
/// which opens a degenerate direction where their ratio diverges while the
/// likelihood stays finite. Bounding the branching entries directly closes it.
#[derive(Debug, Clone, PartialEq)]
pub struct MvParams {
    pub d: usize,
    /// Background intensities, one per asset.
    pub mu: Vec<f64>,
    /// Branching matrix, row-major: `n[i * d + j]` is the expected number of
    /// direct `i` events triggered by a single `j` event.
    pub n: Vec<f64>,
    /// Shared kernel decay rate.
    pub beta: f64,
}

impl MvParams {
    /// Construct from a branching matrix. `n` is row-major `d x d`.
    pub fn new(mu: Vec<f64>, n: Vec<f64>, beta: f64) -> Self {
        let d = mu.len();
        assert_eq!(n.len(), d * d, "branching matrix must be d x d");
        Self { d, mu, n, beta }
    }

    /// Kernel amplitude `alpha_ij = n_ij * beta`.
    pub fn alpha_at(&self, i: usize, j: usize) -> f64 {
        self.n[i * self.d + j] * self.beta
    }

    /// Branching matrix, row-major.
    pub fn branching_matrix(&self) -> Vec<f64> {
        self.n.clone()
    }

    pub fn branching_at(&self, i: usize, j: usize) -> f64 {
        self.n[i * self.d + j]
    }

    /// Spectral radius of the branching matrix.
    ///
    /// This, not any single entry, is the criticality measure for a
    /// multivariate process: the group is stationary when it is below 1 and
    /// self-sustaining above it. Computed by power iteration, which converges
    /// to the Perron root because the branching matrix is non-negative.
    pub fn spectral_radius(&self) -> f64 {
        let d = self.d;
        let n = self.branching_matrix();
        let mut v = vec![1.0 / (d as f64).sqrt(); d];
        let mut next = vec![0.0; d];
        let mut estimate = 0.0_f64;

        for _ in 0..500 {
            for i in 0..d {
                let mut acc = 0.0;
                for j in 0..d {
                    acc += n[i * d + j] * v[j];
                }
                next[i] = acc;
            }
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 1e-300 {
                return 0.0;
            }
            for i in 0..d {
                next[i] /= norm;
            }
            if (norm - estimate).abs() < 1e-12 * norm.max(1.0) {
                return norm;
            }
            estimate = norm;
            std::mem::swap(&mut v, &mut next);
        }
        estimate
    }

    /// Whether the group is subcritical, i.e. has a stationary regime.
    pub fn is_stationary(&self) -> bool {
        self.spectral_radius() < 1.0
    }

    /// Total off-diagonal branching mass: how much of the excitation in this
    /// group crosses between assets rather than staying within one.
    pub fn cross_excitation_mass(&self) -> f64 {
        let mut acc = 0.0;
        for i in 0..self.d {
            for j in 0..self.d {
                if i != j {
                    acc += self.branching_at(i, j);
                }
            }
        }
        acc
    }
}

/// Events from all assets in a group, merged into one time-ordered stream.
///
/// The likelihood needs a single chronological pass, so the merged form is the
/// natural representation rather than per-asset vectors.
#[derive(Debug, Clone, Default)]
pub struct MvEvents {
    pub times: Vec<f64>,
    pub dims: Vec<u32>,
    pub d: usize,
}

impl MvEvents {
    pub fn new(d: usize) -> Self {
        Self { times: Vec::new(), dims: Vec::new(), d }
    }

    /// Build from per-asset event times, merging into chronological order.
    pub fn from_per_asset(per_asset: &[Vec<f64>]) -> Self {
        let d = per_asset.len();
        let total: usize = per_asset.iter().map(|v| v.len()).sum();
        let mut pairs: Vec<(f64, u32)> = Vec::with_capacity(total);
        for (dim, times) in per_asset.iter().enumerate() {
            for &t in times {
                pairs.push((t, dim as u32));
            }
        }
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut out = MvEvents::new(d);
        for (t, dim) in pairs {
            out.times.push(t);
            out.dims.push(dim);
        }
        out
    }

    pub fn len(&self) -> usize {
        self.times.len()
    }

    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Event count per asset.
    pub fn counts(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.d];
        for &dim in &self.dims {
            counts[dim as usize] += 1;
        }
        counts
    }

    fn is_sorted(&self) -> bool {
        self.times.windows(2).all(|w| w[0] <= w[1])
    }
}

/// Simulate a multivariate Hawkes process on `[0, t_max]` by Ogata thinning.
///
/// The proposal rate is the total intensity across all assets immediately
/// after the previous event, which upper-bounds the total intensity over the
/// waiting interval because every kernel decays monotonically. On acceptance
/// the asset is drawn in proportion to its share of the total intensity.
pub fn simulate_mv(params: &MvParams, t_max: f64, seed: u64) -> MvEvents {
    let d = params.d;
    assert!(t_max > 0.0);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut events = MvEvents::new(d);
    let mut r = vec![0.0_f64; d];
    let mut lambda = vec![0.0_f64; d];
    let mut t = 0.0_f64;

    loop {
        // Upper bound: total intensity at the current instant.
        let mut lambda_bar = 0.0;
        for i in 0..d {
            let mut acc = params.mu[i];
            for j in 0..d {
                acc += params.alpha_at(i, j) * r[j];
            }
            lambda_bar += acc;
        }
        if lambda_bar <= 0.0 {
            break;
        }

        let u: f64 = rng.gen_range(0.0..1.0);
        let w = -(1.0 - u).ln() / lambda_bar;
        t += w;
        if t > t_max {
            break;
        }

        let decay = (-params.beta * w).exp();
        for x in r.iter_mut() {
            *x *= decay;
        }

        let mut total = 0.0;
        for i in 0..d {
            let mut acc = params.mu[i];
            for j in 0..d {
                acc += params.alpha_at(i, j) * r[j];
            }
            lambda[i] = acc;
            total += acc;
        }

        let accept: f64 = rng.gen_range(0.0..1.0);
        if accept * lambda_bar <= total {
            // Choose which asset fired, proportional to its intensity share.
            let mut pick: f64 = rng.gen_range(0.0..1.0) * total;
            let mut chosen = d - 1;
            for i in 0..d {
                pick -= lambda[i];
                if pick <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            events.times.push(t);
            events.dims.push(chosen as u32);
            r[chosen] += 1.0;
        }
    }

    events
}

/// Log-likelihood and its gradient with respect to `(mu, n, beta)` in natural
/// coordinates.
///
/// One chronological pass, `O(N * d)` for the intensity terms plus `O(N)` for
/// the compensator, with the gradient accumulated in the same pass.
pub fn mv_log_likelihood_and_grad(
    events: &MvEvents,
    t_max: f64,
    spec: &MvSpec,
    params: &MvParams,
    grad: &mut [f64],
) -> f64 {
    let d = spec.d;
    let n_links = spec.links.len();
    debug_assert_eq!(grad.len(), spec.n_params());
    grad.fill(0.0);

    let beta = params.beta;
    let mut ll = 0.0_f64;
    // Decayed kernel sums and their derivatives with respect to beta.
    let mut r = vec![0.0_f64; d];
    let mut dr = vec![0.0_f64; d];
    let mut t_prev = 0.0_f64;

    for k in 0..events.len() {
        let t = events.times[k];
        let i = events.dims[k] as usize;
        let dt = t - t_prev;
        let decay = (-beta * dt).exp();
        for j in 0..d {
            // Order matters: dr depends on the pre-decay r.
            dr[j] = decay * (dr[j] - dt * r[j]);
            r[j] *= decay;
        }

        // lambda_i = mu_i + beta * sum_j n_ij r_j
        let mut excitation = 0.0_f64;
        let mut dlambda_dbeta = 0.0_f64;
        for j in 0..d {
            let nij = params.n[i * d + j];
            excitation += nij * r[j];
            dlambda_dbeta += nij * (r[j] + beta * dr[j]);
        }
        let lambda = (params.mu[i] + beta * excitation).max(LAMBDA_FLOOR);
        ll += lambda.ln();

        let inv = 1.0 / lambda;
        grad[i] += inv; // d/d mu_i
        for (li, &(a_i, a_j)) in spec.links.iter().enumerate() {
            if a_i == i {
                grad[d + li] += beta * r[a_j] * inv;
            }
        }
        grad[d + n_links] += dlambda_dbeta * inv;

        r[i] += 1.0;
        t_prev = t;
    }

    // Compensator. For asset j, c[j] is the kernel mass its events contribute
    // to any excited asset's integrated intensity.
    let mut c = vec![0.0_f64; d];
    let mut dc = vec![0.0_f64; d];
    for k in 0..events.len() {
        let j = events.dims[k] as usize;
        let s = t_max - events.times[k];
        let e = (-beta * s).exp();
        c[j] += 1.0 - e;
        dc[j] += s * e;
    }

    for i in 0..d {
        ll -= params.mu[i] * t_max;
        grad[i] -= t_max;
    }
    for (li, &(i, j)) in spec.links.iter().enumerate() {
        let nij = params.n[i * d + j];
        ll -= nij * c[j];
        grad[d + li] -= c[j];
        grad[d + n_links] -= nij * dc[j];
    }

    ll
}

/// Floor on the conditional intensity before taking a logarithm, matching the
/// univariate model. Without it the optimiser can drive a single event's
/// intensity to zero and poison the line search with `-inf`.
const LAMBDA_FLOOR: f64 = 1e-300;

/// Pack into unconstrained coordinates.
///
/// `mu` and `beta` are positive, so they take a log transform. The branching
/// entries take a scaled logit, bounding them to `(0, N_MAX)`. That bound is
/// what prevents the amplitude/decay ratio from diverging.
pub fn pack(spec: &MvSpec, params: &MvParams) -> Vec<f64> {
    let mut theta = Vec::with_capacity(spec.n_params());
    for i in 0..spec.d {
        theta.push(params.mu[i].max(1e-300).ln());
    }
    for &(i, j) in &spec.links {
        theta.push(logit(params.branching_at(i, j) / N_MAX));
    }
    theta.push(params.beta.max(1e-300).ln());
    theta
}

pub fn unpack(spec: &MvSpec, theta: &[f64]) -> MvParams {
    let d = spec.d;
    let mu: Vec<f64> = (0..d).map(|i| clamped_exp(theta[i])).collect();
    let mut n = vec![0.0_f64; d * d];
    for (li, &(i, j)) in spec.links.iter().enumerate() {
        n[i * d + j] = N_MAX * sigmoid(theta[d + li]);
    }
    let beta = clamped_exp(theta[d + spec.links.len()]);
    MvParams { d, mu, n, beta }
}

/// Chain-rule factors `d(param)/d(theta)` for each free parameter, used to
/// convert a natural-coordinate gradient into an unconstrained one.
fn unconstrained_jacobian(spec: &MvSpec, params: &MvParams) -> Vec<f64> {
    let mut jac = Vec::with_capacity(spec.n_params());
    for i in 0..spec.d {
        jac.push(params.mu[i]);
    }
    for &(i, j) in &spec.links {
        let s = params.branching_at(i, j) / N_MAX;
        jac.push(N_MAX * s * (1.0 - s));
    }
    jac.push(params.beta);
    jac
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    (p / (1.0 - p)).ln()
}

fn clamped_exp(x: f64) -> f64 {
    x.clamp(-700.0, 700.0).exp()
}

/// Configuration for multivariate calibration.
#[derive(Debug, Clone)]
pub struct MvFitConfig {
    /// Group-level branching levels used to seed the multi-start grid.
    pub start_spectral_radii: Vec<f64>,
    /// Multipliers on `1 / mean_interevent_time` used to seed `beta`.
    pub start_beta_multipliers: Vec<f64>,
    pub bfgs: BfgsConfig,
    /// Minimum events per asset required to attempt a fit.
    pub min_events_per_asset: usize,
}

impl Default for MvFitConfig {
    fn default() -> Self {
        Self {
            start_spectral_radii: vec![0.3, 0.7],
            start_beta_multipliers: vec![1.0, 5.0],
            bfgs: BfgsConfig::default(),
            min_events_per_asset: 50,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MvFitResult {
    pub params: MvParams,
    pub log_likelihood: f64,
    pub spectral_radius: f64,
    pub converged: bool,
    pub successful_starts: usize,
    pub counts: Vec<usize>,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum MvFitError {
    #[error("asset {asset} has {got} events, below the required {required}")]
    TooFewEvents { asset: usize, got: usize, required: usize },
    #[error("observation window must be positive, got {0}")]
    InvalidWindow(f64),
    #[error("events are not in chronological order")]
    UnsortedEvents,
    #[error("event dimension {0} is out of range")]
    DimensionOutOfRange(usize),
    #[error("all optimiser starts failed to produce a finite optimum")]
    AllStartsFailed,
}

/// Calibrate a multivariate Hawkes model with the link structure given by
/// `spec`.
pub fn fit_mv(
    events: &MvEvents,
    t_max: f64,
    spec: &MvSpec,
    cfg: &MvFitConfig,
) -> Result<MvFitResult, MvFitError> {
    if t_max <= 0.0 || !t_max.is_finite() {
        return Err(MvFitError::InvalidWindow(t_max));
    }
    if !events.is_sorted() {
        return Err(MvFitError::UnsortedEvents);
    }
    if let Some(&bad) = events.dims.iter().find(|&&dim| dim as usize >= spec.d) {
        return Err(MvFitError::DimensionOutOfRange(bad as usize));
    }

    let counts = events.counts();
    for (asset, &c) in counts.iter().enumerate() {
        if c < cfg.min_events_per_asset {
            return Err(MvFitError::TooFewEvents {
                asset,
                got: c,
                required: cfg.min_events_per_asset,
            });
        }
    }

    let n_params = spec.n_params();
    let mut work = MvParams {
        d: spec.d,
        mu: vec![0.0; spec.d],
        n: vec![0.0; spec.d * spec.d],
        beta: 1.0,
    };

    let objective = |theta: &[f64], grad_out: &mut [f64]| {
        let p = unpack(spec, theta);
        let ll = mv_log_likelihood_and_grad(events, t_max, spec, &p, grad_out);
        if !ll.is_finite() {
            grad_out.fill(0.0);
            return f64::INFINITY;
        }
        // Chain rule into unconstrained coordinates, negated because we
        // minimise.
        let jac = unconstrained_jacobian(spec, &p);
        for k in 0..grad_out.len() {
            grad_out[k] *= -jac[k];
        }
        -ll
    };

    // Links per row, used to spread the seeded branching mass evenly.
    let mut links_per_row = vec![0usize; spec.d];
    for &(i, _) in &spec.links {
        links_per_row[i] += 1;
    }

    let mean_interval = t_max / events.len().max(1) as f64;
    let mut best: Option<(Vec<f64>, f64, bool)> = None;
    let mut successful_starts = 0usize;

    for &rho0 in &cfg.start_spectral_radii {
        for &bm in &cfg.start_beta_multipliers {
            let beta0 = (bm / mean_interval).max(1e-8);

            // Seed each asset's background consistently with its observed rate:
            // for a stationary process rate_i ~ mu_i / (1 - rho).
            for i in 0..spec.d {
                let rate = counts[i] as f64 / t_max;
                work.mu[i] = (rate * (1.0 - rho0)).max(1e-8);
            }
            // Spread the target branching mass across each row's free links, so
            // every row starts with row-sum rho0 and hence spectral radius rho0.
            work.n.fill(0.0);
            for &(i, j) in &spec.links {
                work.n[i * spec.d + j] = rho0 / links_per_row[i] as f64;
            }
            work.beta = beta0;

            let start = pack(spec, &work);
            let outcome = minimize(objective, &start, &cfg.bfgs);
            if !outcome.value.is_finite() {
                continue;
            }
            successful_starts += 1;
            match &best {
                Some((_, v, _)) if *v <= outcome.value => {}
                _ => best = Some((outcome.x.clone(), outcome.value, outcome.converged)),
            }
        }
    }

    let (theta, value, converged) = best.ok_or(MvFitError::AllStartsFailed)?;
    debug_assert_eq!(theta.len(), n_params);
    let params = unpack(spec, &theta);
    let spectral_radius = params.spectral_radius();

    Ok(MvFitResult {
        params,
        log_likelihood: -value,
        spectral_radius,
        converged,
        successful_starts,
        counts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two assets where asset 0 leads asset 1: 0 excites both itself and 1,
    /// while 1 excites only itself. This is the minimal leader/follower case.
    fn leader_follower_params() -> MvParams {
        let d = 2;
        let beta = 1.0;
        let mut n = vec![0.0; d * d];
        n[0 * d + 0] = 0.4; // leader self-excitation
        n[1 * d + 1] = 0.3; // follower self-excitation
        n[1 * d + 0] = 0.5; // leader -> follower
        MvParams::new(vec![1.0, 0.6], n, beta)
    }

    #[test]
    fn spectral_radius_of_a_diagonal_matrix_is_its_largest_entry() {
        let d = 3;
        let mut n = vec![0.0; d * d];
        n[0] = 0.2;
        n[4] = 0.7;
        n[8] = 0.5;
        let p = MvParams::new(vec![1.0; d], n, 1.0);
        assert!((p.spectral_radius() - 0.7).abs() < 1e-9);
    }

    #[test]
    fn spectral_radius_matches_closed_form_for_a_triangular_matrix() {
        // A lower-triangular branching matrix has its eigenvalues on the
        // diagonal, so cross-excitation does not change criticality here.
        let p = leader_follower_params();
        assert!((p.spectral_radius() - 0.4).abs() < 1e-6, "{}", p.spectral_radius());
        assert!(p.is_stationary());
    }

    #[test]
    fn cross_excitation_mass_counts_only_off_diagonal() {
        let p = leader_follower_params();
        assert!((p.cross_excitation_mass() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn spec_star_has_the_expected_link_count() {
        let spec = MvSpec::star(5, 0);
        // d self links plus d-1 leader links.
        assert_eq!(spec.links.len(), 5 + 4);
        assert_eq!(spec.n_params(), 5 + 9 + 1);
        assert!(spec.links.contains(&(3, 0)));
        assert!(!spec.links.contains(&(0, 3)));
    }

    #[test]
    fn spec_from_links_always_includes_self_excitation() {
        let spec = MvSpec::from_links(3, [(1, 0)]);
        for i in 0..3 {
            assert!(spec.links.contains(&(i, i)), "missing self link {i}");
        }
        assert!(spec.links.contains(&(1, 0)));
    }

    #[test]
    fn simulation_produces_sorted_events_for_every_asset() {
        let p = leader_follower_params();
        let ev = simulate_mv(&p, 2_000.0, 1);
        assert!(ev.is_sorted());
        assert_eq!(ev.d, 2);
        let counts = ev.counts();
        assert!(counts.iter().all(|&c| c > 100), "counts {counts:?}");
    }

    /// The stationary rate vector of a multivariate Hawkes process solves
    /// `r = mu + N r`, so `r = (I - N)^-1 mu`. Checking the simulator against
    /// this closed form is the analogue of the univariate rate test.
    #[test]
    fn simulated_rates_match_the_stationary_solution() {
        let p = leader_follower_params();
        let t_max = 20_000.0;
        let ev = simulate_mv(&p, t_max, 2);
        let counts = ev.counts();

        // Solve r = (I - N)^-1 mu for this 2x2 lower-triangular case directly.
        // r0 = mu0 / (1 - N00)
        // r1 = (mu1 + N10 * r0) / (1 - N11)
        let n00 = p.branching_at(0, 0);
        let n11 = p.branching_at(1, 1);
        let n10 = p.branching_at(1, 0);
        let r0 = p.mu[0] / (1.0 - n00);
        let r1 = (p.mu[1] + n10 * r0) / (1.0 - n11);

        let got0 = counts[0] as f64 / t_max;
        let got1 = counts[1] as f64 / t_max;
        assert!((got0 - r0).abs() / r0 < 0.05, "asset 0: {got0} vs {r0}");
        assert!((got1 - r1).abs() / r1 < 0.05, "asset 1: {got1} vs {r1}");
    }

    #[test]
    fn gradient_matches_central_difference() {
        let p = leader_follower_params();
        let ev = simulate_mv(&p, 500.0, 3);
        let spec = MvSpec::from_links(2, [(1, 0)]);
        let theta = pack(&spec, &p);

        let mut grad = vec![0.0; spec.n_params()];
        mv_log_likelihood_and_grad(&ev, 500.0, &spec, &p, &mut grad);

        // The analytic gradient above is in natural coordinates; convert to
        // unconstrained ones for comparison against differences in theta.
        let jac = unconstrained_jacobian(&spec, &p);
        let analytic: Vec<f64> = grad.iter().zip(&jac).map(|(g, j)| g * j).collect();

        let h = 1e-6;
        let mut scratch = vec![0.0; spec.n_params()];
        for k in 0..spec.n_params() {
            let mut up = theta.clone();
            let mut dn = theta.clone();
            up[k] += h;
            dn[k] -= h;
            let fu = mv_log_likelihood_and_grad(&ev, 500.0, &spec, &unpack(&spec, &up), &mut scratch);
            let fd = mv_log_likelihood_and_grad(&ev, 500.0, &spec, &unpack(&spec, &dn), &mut scratch);
            let numeric = (fu - fd) / (2.0 * h);
            assert!(
                (numeric - analytic[k]).abs() < 1e-4 * numeric.abs().max(1.0),
                "param {k}: analytic {} vs numeric {numeric}",
                analytic[k]
            );
        }
    }

    /// The central correctness test: recover a known branching matrix,
    /// including the off-diagonal lead-lag term.
    #[test]
    fn recovers_a_known_leader_follower_structure() {
        let truth = leader_follower_params();
        let t_max = 30_000.0;
        let ev = simulate_mv(&truth, t_max, 4);
        let spec = MvSpec::from_links(2, [(1, 0)]);

        let res = fit_mv(&ev, t_max, &spec, &MvFitConfig::default()).expect("fit should succeed");

        for (i, j, want) in [(0, 0, 0.4), (1, 1, 0.3), (1, 0, 0.5)] {
            let got = res.params.branching_at(i, j);
            assert!(
                (got - want).abs() < 0.08,
                "N[{i}][{j}]: got {got} want {want}"
            );
        }
        assert!((res.params.beta - 1.0).abs() < 0.15, "beta {}", res.params.beta);
    }

    /// The critical negative control for cross-asset work: if the two assets
    /// are genuinely independent, the fitted off-diagonal must be near zero.
    /// A false cross-excitation reading would manufacture lead-lag structure
    /// that is not there.
    #[test]
    fn independent_assets_yield_negligible_cross_excitation() {
        let d = 2;
        let mut n = vec![0.0; d * d];
        n[0] = 0.5; // asset 0 self-excites
        n[3] = 0.5; // asset 1 self-excites
        let truth = MvParams::new(vec![1.0, 1.0], n, 1.0);
        let t_max = 30_000.0;
        let ev = simulate_mv(&truth, t_max, 5);

        // Fit with the cross link left free; it should come back near zero.
        let spec = MvSpec::full(2);
        let res = fit_mv(&ev, t_max, &spec, &MvFitConfig::default()).expect("fit should succeed");

        assert!(
            res.params.branching_at(1, 0) < 0.06,
            "spurious 0->1 cross-excitation: {}",
            res.params.branching_at(1, 0)
        );
        assert!(
            res.params.branching_at(0, 1) < 0.06,
            "spurious 1->0 cross-excitation: {}",
            res.params.branching_at(0, 1)
        );
    }

    /// A cross-asset precursor is invisible to a per-asset model. This is the
    /// structural argument for the multivariate approach, asserted rather than
    /// assumed: fitting the follower alone attributes leader-driven activity to
    /// the follower's own background rate, understating the true coupling.
    #[test]
    fn univariate_fit_misses_cross_asset_excitation() {
        let truth = leader_follower_params();
        let t_max = 30_000.0;
        let ev = simulate_mv(&truth, t_max, 6);

        // Follower events in isolation, fitted as a univariate process.
        let follower: Vec<f64> = ev
            .times
            .iter()
            .zip(&ev.dims)
            .filter(|(_, &dim)| dim == 1)
            .map(|(&t, _)| t)
            .collect();
        let uni = crate::mle::fit(&follower, t_max, &crate::mle::FitConfig::default())
            .expect("univariate fit should succeed");

        let spec = MvSpec::from_links(2, [(1, 0)]);
        let mv = fit_mv(&ev, t_max, &spec, &MvFitConfig::default()).expect("mv fit should succeed");

        // Total excitation reaching the follower is its self term plus the
        // leader term. The univariate model can only express the self term.
        let true_total = truth.branching_at(1, 1) + truth.branching_at(1, 0);
        let mv_total = mv.params.branching_at(1, 1) + mv.params.branching_at(1, 0);

        assert!(
            (mv_total - true_total).abs() < 0.1,
            "multivariate total {mv_total} vs truth {true_total}"
        );
        assert!(
            uni.params.n < true_total - 0.1,
            "univariate n {} should understate total coupling {true_total}",
            uni.params.n
        );
    }

    #[test]
    fn rejects_unsorted_events() {
        let ev = MvEvents { times: vec![1.0, 0.5], dims: vec![0, 1], d: 2 };
        assert_eq!(
            fit_mv(&ev, 10.0, &MvSpec::full(2), &MvFitConfig::default()).unwrap_err(),
            MvFitError::UnsortedEvents
        );
    }

    #[test]
    fn rejects_assets_below_the_event_floor() {
        let per_asset = vec![vec![0.1, 0.2, 0.3], vec![0.15]];
        let ev = MvEvents::from_per_asset(&per_asset);
        assert!(matches!(
            fit_mv(&ev, 1.0, &MvSpec::full(2), &MvFitConfig::default()),
            Err(MvFitError::TooFewEvents { .. })
        ));
    }

    #[test]
    fn from_per_asset_merges_chronologically() {
        let ev = MvEvents::from_per_asset(&[vec![0.1, 0.5], vec![0.2, 0.3]]);
        assert_eq!(ev.times, vec![0.1, 0.2, 0.3, 0.5]);
        assert_eq!(ev.dims, vec![0, 1, 1, 0]);
        assert_eq!(ev.counts(), vec![2, 2]);
    }
}
