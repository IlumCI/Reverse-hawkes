//! Multivariate exponential-kernel Hawkes processes for cross-asset cascade
//! detection.
//!
//! For a group of `d` streams the conditional intensity of stream `i` is
//!
//! ```text
//! lambda_i(t) = mu_i + sum_j n_ij * beta_c(i,j) * sum_{t_k^j < t} exp(-beta_c(i,j) * (t - t_k^j))
//! ```
//!
//! where `N_ij` is the **branching matrix**: the expected number of direct `i`
//! events triggered by one `j` event. Its diagonal is each stream's own
//! self-excitation; its off-diagonal entries are lead-lag relationships
//! measured at the frequency we actually observe, rather than imported from
//! monthly-horizon studies. Criticality of the group is the spectral radius of
//! `N`, not any individual entry.
//!
//! # Why a multivariate model
//!
//! A univariate model is structurally blind to a precursor that lives in a
//! *different* stream. If a leader's order flow excites a follower before the
//! follower ignites, only the off-diagonal term can see it.
//!
//! It also separates exogenous from endogenous activity without needing a news
//! feed: an outside shock lifts `mu` across the whole group at once, whereas an
//! endogenous cascade lights up specific off-diagonal paths with lags.
//!
//! # Decay classes
//!
//! Each link is assigned a **decay class**, and each class has its own `beta`.
//! This is what makes propagation *speed* measurable rather than assumed: a
//! buy channel that takes eight minutes to propagate and a sell channel that
//! takes two are distinguished by their decay rates, so collapsing them onto a
//! single shared `beta` would erase the effect being tested.
//!
//! The scheme subsumes the alternatives. All links in one class recovers a
//! single shared decay; one class per sign-pair gives four; one class per
//! cross-link gives full per-follower resolution.
//!
//! The cost is real. The decayed kernel sum can no longer be one value per
//! source stream, because different targets decay it at different rates, so
//! the recursion carries `R[class][source]` and the inner loop scales as
//! `O(N * n_classes * d)`. That is the main reason to keep groups small.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::optimize::{minimize, BfgsConfig};
use crate::params::{ParamBounds, N_MAX};
use crate::validate::{validate_events, EventError};

/// Floor on the conditional intensity before taking a logarithm, matching the
/// univariate model. Without it the optimiser can drive a single event's
/// intensity to zero and poison the line search with `-inf`.
const LAMBDA_FLOOR: f64 = 1e-300;

/// Which links are free parameters, and which decay class each belongs to.
///
/// Restricting the branching matrix to a sparse, externally motivated link set
/// is what keeps a cross-asset fit affordable: a dense `d x d` matrix costs
/// `d^2` entries, while a leader/follower structure costs `2d - 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct MvSpec {
    pub d: usize,
    /// Free links as `(i, j)`, read as "events in `j` excite `i`".
    pub links: Vec<(usize, usize)>,
    /// Decay class of each link; parallel to `links`.
    pub beta_class: Vec<usize>,
    pub n_beta_classes: usize,
    /// Derived lookup tables for the likelihood hot loop. Private, which also
    /// forces construction through the builders so it can never go stale.
    index: MvIndex,
}

/// Precomputed structure for the likelihood inner loop.
///
/// The naive formulation scans every link for every event and decays every
/// `(class, source)` combination, but most combinations are never referenced:
/// a decay class used by a single cross link needs exactly one source tracked,
/// not `d`. Materialising only the pairs that actually occur turns the
/// per-event cost from `O(n_classes * d + n_links)` into
/// `O(n_slots + links_into_target)`, which for a three-asset signed group with
/// per-link decays is roughly a sixfold reduction.
#[derive(Debug, Clone, PartialEq)]
struct MvIndex {
    /// Decay class of each slot.
    slot_class: Vec<usize>,
    /// Source stream of each slot.
    slot_source: Vec<usize>,
    /// Slot used by each link; parallel to `links`.
    link_slot: Vec<usize>,
    /// Link indices grouped by the stream they excite.
    links_by_target: Vec<Vec<usize>>,
    /// Slot indices grouped by the stream whose events feed them.
    slots_by_source: Vec<Vec<usize>>,
}

impl MvIndex {
    fn build(
        d: usize,
        links: &[(usize, usize)],
        beta_class: &[usize],
        n_beta_classes: usize,
    ) -> Self {
        // Dense lookup from (class, source) to slot; small enough to keep flat.
        let mut lookup = vec![usize::MAX; n_beta_classes * d];
        let mut slot_class = Vec::new();
        let mut slot_source = Vec::new();
        let mut link_slot = Vec::with_capacity(links.len());

        for (li, &(_, j)) in links.iter().enumerate() {
            let c = beta_class[li];
            let key = c * d + j;
            if lookup[key] == usize::MAX {
                lookup[key] = slot_class.len();
                slot_class.push(c);
                slot_source.push(j);
            }
            link_slot.push(lookup[key]);
        }

        let mut links_by_target = vec![Vec::new(); d];
        for (li, &(i, _)) in links.iter().enumerate() {
            links_by_target[i].push(li);
        }

        let mut slots_by_source = vec![Vec::new(); d];
        for (slot, &src) in slot_source.iter().enumerate() {
            slots_by_source[src].push(slot);
        }

        Self {
            slot_class,
            slot_source,
            link_slot,
            links_by_target,
            slots_by_source,
        }
    }

    fn n_slots(&self) -> usize {
        self.slot_class.len()
    }
}

impl MvSpec {
    fn assemble(
        d: usize,
        links: Vec<(usize, usize)>,
        beta_class: Vec<usize>,
        n_beta_classes: usize,
    ) -> Self {
        let index = MvIndex::build(d, &links, &beta_class, n_beta_classes);
        Self {
            d,
            links,
            beta_class,
            n_beta_classes,
            index,
        }
    }

    fn with_shared_decay(d: usize, links: Vec<(usize, usize)>) -> Self {
        let beta_class = vec![0; links.len()];
        Self::assemble(d, links, beta_class, 1)
    }

    /// Every possible link, including all self-excitation. `d^2` entries.
    pub fn full(d: usize) -> Self {
        let mut links = Vec::with_capacity(d * d);
        for i in 0..d {
            for j in 0..d {
                links.push((i, j));
            }
        }
        Self::with_shared_decay(d, links)
    }

    /// Self-excitation only; equivalent to `d` independent univariate models.
    /// Useful as the null against which cross-excitation is tested.
    pub fn diagonal(d: usize) -> Self {
        Self::with_shared_decay(d, (0..d).map(|i| (i, i)).collect())
    }

    /// Self-excitation plus one-way influence from `leader` to every other
    /// stream. Costs `2d - 1` entries instead of `d^2`.
    pub fn star(d: usize, leader: usize) -> Self {
        assert!(leader < d, "leader index out of range");
        let mut links: Vec<(usize, usize)> = (0..d).map(|i| (i, i)).collect();
        for i in 0..d {
            if i != leader {
                links.push((i, leader));
            }
        }
        links.sort_unstable();
        Self::with_shared_decay(d, links)
    }

    /// Custom link set. Self-excitation is always included, since a stream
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
        Self::with_shared_decay(d, all)
    }

    /// Give every link its own decay class.
    ///
    /// This is the resolution needed to read per-follower propagation speeds
    /// directly off a fit, at the cost of one extra parameter per link and a
    /// proportionally larger inner loop.
    pub fn per_link_decay(self) -> Self {
        let n = self.links.len();
        Self::assemble(self.d, self.links, (0..n).collect(), n)
    }

    /// Assign decay classes by an arbitrary rule over `(i, j)`.
    ///
    /// Classes are renumbered densely from the distinct values returned, so
    /// the rule may return any indices.
    pub fn with_decay_classes(self, mut rule: impl FnMut(usize, usize) -> usize) -> Self {
        let raw: Vec<usize> = self.links.iter().map(|&(i, j)| rule(i, j)).collect();
        let mut distinct: Vec<usize> = raw.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let beta_class: Vec<usize> = raw
            .iter()
            .map(|v| distinct.iter().position(|d| d == v).expect("value present"))
            .collect();
        Self::assemble(self.d, self.links, beta_class, distinct.len())
    }

    /// Total free parameters: `d` backgrounds, one branching entry per link,
    /// one decay per class.
    pub fn n_params(&self) -> usize {
        self.d + self.links.len() + self.n_beta_classes
    }

    /// Index into the parameter vector where decays begin.
    fn beta_offset(&self) -> usize {
        self.d + self.links.len()
    }

    /// Position of link `(i, j)` in `links`, if free.
    pub fn link_index(&self, i: usize, j: usize) -> Option<usize> {
        self.links.iter().position(|&l| l == (i, j))
    }
}

/// Fitted or ground-truth parameters of a multivariate Hawkes process.
///
/// Parameterised by the **branching matrix** rather than by kernel amplitudes.
/// This mirrors the univariate model, and it is not merely cosmetic: storing
/// amplitudes lets `alpha` and `beta` drift independently, which opens a
/// degenerate direction where their ratio diverges while the likelihood stays
/// finite. Bounding the branching entries directly closes it.
#[derive(Debug, Clone, PartialEq)]
pub struct MvParams {
    pub d: usize,
    /// Background intensities, one per stream.
    pub mu: Vec<f64>,
    /// Branching matrix, row-major: `n[i * d + j]` is the expected number of
    /// direct `i` events triggered by a single `j` event.
    pub n: Vec<f64>,
    /// Decay rate per class.
    pub betas: Vec<f64>,
}

impl MvParams {
    /// Construct from a branching matrix and per-class decays.
    pub fn new(mu: Vec<f64>, n: Vec<f64>, betas: Vec<f64>) -> Self {
        let d = mu.len();
        assert_eq!(n.len(), d * d, "branching matrix must be d x d");
        assert!(!betas.is_empty(), "need at least one decay class");
        Self { d, mu, n, betas }
    }

    /// Construct with a single decay shared by every link.
    pub fn with_shared_beta(mu: Vec<f64>, n: Vec<f64>, beta: f64) -> Self {
        Self::new(mu, n, vec![beta])
    }

    /// Branching matrix, row-major.
    pub fn branching_matrix(&self) -> Vec<f64> {
        self.n.clone()
    }

    pub fn branching_at(&self, i: usize, j: usize) -> f64 {
        self.n[i * self.d + j]
    }

    /// Decay of the link `(i, j)` under `spec`, or `None` if not a free link.
    pub fn beta_of(&self, spec: &MvSpec, i: usize, j: usize) -> Option<f64> {
        spec.link_index(i, j)
            .map(|li| self.betas[spec.beta_class[li]])
    }

    /// Mean propagation lag of link `(i, j)`: the expectation of the
    /// exponential kernel, `1 / beta`. This is the quantity to read as
    /// "how long does excitation take to travel this edge".
    pub fn mean_lag(&self, spec: &MvSpec, i: usize, j: usize) -> Option<f64> {
        self.beta_of(spec, i, j).map(|b| 1.0 / b)
    }

    /// Spectral radius of the branching matrix.
    ///
    /// This, not any single entry, is the criticality measure for a
    /// multivariate process: the group is stationary below 1 and
    /// self-sustaining above it. Computed by power iteration, which converges
    /// to the Perron root because the branching matrix is non-negative.
    pub fn spectral_radius(&self) -> f64 {
        let d = self.d;
        let mut v = vec![1.0 / (d as f64).sqrt(); d];
        let mut next = vec![0.0; d];
        let mut estimate = 0.0_f64;

        for _ in 0..500 {
            for (i, slot) in next.iter_mut().enumerate() {
                let row = &self.n[i * d..(i + 1) * d];
                *slot = row.iter().zip(&v).map(|(a, b)| a * b).sum();
            }
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 1e-300 {
                return 0.0;
            }
            for x in next.iter_mut() {
                *x /= norm;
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

    /// Total off-diagonal branching mass: how much excitation crosses between
    /// streams rather than staying within one.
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

/// Events from all streams in a group, merged into one time-ordered sequence.
#[derive(Debug, Clone, Default)]
pub struct MvEvents {
    pub times: Vec<f64>,
    pub dims: Vec<u32>,
    pub d: usize,
}

impl MvEvents {
    pub fn new(d: usize) -> Self {
        Self {
            times: Vec::new(),
            dims: Vec::new(),
            d,
        }
    }

    /// Build from per-stream event times, merging into chronological order.
    pub fn from_per_stream(per_stream: &[Vec<f64>]) -> Self {
        let d = per_stream.len();
        let total: usize = per_stream.iter().map(|v| v.len()).sum();
        let mut pairs: Vec<(f64, u32)> = Vec::with_capacity(total);
        for (dim, times) in per_stream.iter().enumerate() {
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

    /// Event count per stream.
    pub fn counts(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.d];
        for &dim in &self.dims {
            counts[dim as usize] += 1;
        }
        counts
    }
}

/// Simulate a multivariate Hawkes process on `[0, t_max]` by Ogata thinning.
///
/// The proposal rate is the total intensity across all streams immediately
/// after the previous event, which upper-bounds the total intensity over the
/// waiting interval because every kernel decays monotonically. That remains
/// true with per-class decays, since each class decays monotonically on its
/// own. On acceptance the stream is drawn in proportion to its intensity
/// share.
pub fn simulate_mv(params: &MvParams, spec: &MvSpec, t_max: f64, seed: u64) -> MvEvents {
    let d = spec.d;
    assert_eq!(params.d, d, "params and spec disagree on dimension");
    assert_eq!(
        params.betas.len(),
        spec.n_beta_classes,
        "params carry {} decays but spec declares {} classes",
        params.betas.len(),
        spec.n_beta_classes
    );
    assert!(t_max > 0.0);

    let idx = &spec.index;
    let n_slots = idx.n_slots();
    let nc = spec.n_beta_classes;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut events = MvEvents::new(d);
    let mut r = vec![0.0_f64; n_slots];
    let mut lambda = vec![0.0_f64; d];
    let mut class_decay = vec![0.0_f64; nc];
    let mut t = 0.0_f64;

    let intensities = |r: &[f64], lambda: &mut [f64]| -> f64 {
        lambda.copy_from_slice(&params.mu);
        for (li, &(i, j)) in spec.links.iter().enumerate() {
            let c = spec.beta_class[li];
            lambda[i] += params.n[i * d + j] * params.betas[c] * r[idx.link_slot[li]];
        }
        lambda.iter().sum()
    };

    loop {
        let lambda_bar = intensities(&r, &mut lambda);
        if lambda_bar <= 0.0 {
            break;
        }

        let u: f64 = rng.gen_range(0.0..1.0);
        let w = -(1.0 - u).ln() / lambda_bar;
        t += w;
        if t > t_max {
            break;
        }

        for (c, slot) in class_decay.iter_mut().enumerate() {
            *slot = (-params.betas[c] * w).exp();
        }
        for slot in 0..n_slots {
            r[slot] *= class_decay[idx.slot_class[slot]];
        }

        let total = intensities(&r, &mut lambda);
        let accept: f64 = rng.gen_range(0.0..1.0);
        if accept * lambda_bar <= total {
            let mut pick: f64 = rng.gen_range(0.0..1.0) * total;
            let mut chosen = d - 1;
            for (i, &li) in lambda.iter().enumerate() {
                pick -= li;
                if pick <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            events.times.push(t);
            events.dims.push(chosen as u32);
            for &slot in &idx.slots_by_source[chosen] {
                r[slot] += 1.0;
            }
        }
    }

    events
}

/// Log-likelihood and its gradient with respect to `(mu, n, betas)` in natural
/// coordinates.
///
/// One chronological pass. The decayed kernel sums are carried per decay class
/// per source stream, so the cost is `O(N * n_classes * d)`.
pub fn mv_log_likelihood_and_grad(
    events: &MvEvents,
    t_max: f64,
    spec: &MvSpec,
    params: &MvParams,
    grad: &mut [f64],
) -> f64 {
    let d = spec.d;
    let nc = spec.n_beta_classes;
    let idx = &spec.index;
    let n_slots = idx.n_slots();
    let beta_off = spec.beta_offset();
    debug_assert_eq!(grad.len(), spec.n_params());
    debug_assert_eq!(params.betas.len(), nc);
    grad.fill(0.0);

    let mut ll = 0.0_f64;
    // Decayed kernel sums per slot, and their derivatives with respect to the
    // slot's decay rate.
    let mut r = vec![0.0_f64; n_slots];
    let mut dr = vec![0.0_f64; n_slots];
    // One exponential per class per event, reused across the slots sharing it.
    let mut class_decay = vec![0.0_f64; nc];
    let mut t_prev = 0.0_f64;

    for k in 0..events.len() {
        let t = events.times[k];
        let i = events.dims[k] as usize;
        let dt = t - t_prev;

        for (c, slot) in class_decay.iter_mut().enumerate() {
            *slot = (-params.betas[c] * dt).exp();
        }
        for slot in 0..n_slots {
            let decay = class_decay[idx.slot_class[slot]];
            // Order matters: dr depends on the pre-decay r.
            dr[slot] = decay * (dr[slot] - dt * r[slot]);
            r[slot] *= decay;
        }

        // Only links that actually excite stream i are visited.
        let incoming = &idx.links_by_target[i];
        let mut lambda = params.mu[i];
        for &li in incoming {
            let (_, j) = spec.links[li];
            let c = spec.beta_class[li];
            lambda += params.n[i * d + j] * params.betas[c] * r[idx.link_slot[li]];
        }
        let lambda = lambda.max(LAMBDA_FLOOR);
        ll += lambda.ln();

        let inv = 1.0 / lambda;
        grad[i] += inv; // d/d mu_i
        for &li in incoming {
            let (_, j) = spec.links[li];
            let c = spec.beta_class[li];
            let b = params.betas[c];
            let slot = idx.link_slot[li];
            let nij = params.n[i * d + j];
            grad[d + li] += b * r[slot] * inv;
            grad[beta_off + c] += nij * (r[slot] + b * dr[slot]) * inv;
        }

        for &slot in &idx.slots_by_source[i] {
            r[slot] += 1.0;
        }
        t_prev = t;
    }

    // Compensator, accumulated per slot for the same reason.
    let mut cc = vec![0.0_f64; n_slots];
    let mut dcc = vec![0.0_f64; n_slots];
    for k in 0..events.len() {
        let j = events.dims[k] as usize;
        let elapsed = t_max - events.times[k];
        for &slot in &idx.slots_by_source[j] {
            let e = (-params.betas[idx.slot_class[slot]] * elapsed).exp();
            cc[slot] += 1.0 - e;
            dcc[slot] += elapsed * e;
        }
    }

    for (i, g) in grad.iter_mut().enumerate().take(d) {
        ll -= params.mu[i] * t_max;
        *g -= t_max;
    }
    for (li, &(i, j)) in spec.links.iter().enumerate() {
        let c = spec.beta_class[li];
        let slot = idx.link_slot[li];
        let nij = params.n[i * d + j];
        ll -= nij * cc[slot];
        grad[d + li] -= cc[slot];
        grad[beta_off + c] -= nij * dcc[slot];
    }

    ll
}

/// Pack into unconstrained coordinates.
///
/// `mu` and the decays are positive, so they take a log transform. The
/// branching entries take a scaled logit, bounding them to `(0, N_MAX)`. That
/// bound is what prevents the amplitude/decay ratio from diverging.
pub fn pack_with(spec: &MvSpec, params: &MvParams, bounds: &ParamBounds) -> Vec<f64> {
    let mut theta = Vec::with_capacity(spec.n_params());
    for i in 0..spec.d {
        theta.push(params.mu[i].max(1e-300).ln());
    }
    for &(i, j) in &spec.links {
        theta.push(logit(params.branching_at(i, j) / N_MAX));
    }
    for c in 0..spec.n_beta_classes {
        theta.push((params.betas[c] - bounds.beta_min).max(1e-300).ln());
    }
    theta
}

pub fn unpack_with(spec: &MvSpec, theta: &[f64], bounds: &ParamBounds) -> MvParams {
    let d = spec.d;
    let mu: Vec<f64> = (0..d).map(|i| clamped_exp(theta[i])).collect();
    let mut n = vec![0.0_f64; d * d];
    for (li, &(i, j)) in spec.links.iter().enumerate() {
        n[i * d + j] = N_MAX * sigmoid(theta[d + li]);
    }
    let beta_off = spec.beta_offset();
    let betas: Vec<f64> = (0..spec.n_beta_classes)
        .map(|c| bounds.beta_min + clamped_exp(theta[beta_off + c]))
        .collect();
    MvParams { d, mu, n, betas }
}

pub fn pack(spec: &MvSpec, params: &MvParams) -> Vec<f64> {
    let mut theta = Vec::with_capacity(spec.n_params());
    for i in 0..spec.d {
        theta.push(params.mu[i].max(1e-300).ln());
    }
    for &(i, j) in &spec.links {
        theta.push(logit(params.branching_at(i, j) / N_MAX));
    }
    for c in 0..spec.n_beta_classes {
        theta.push(params.betas[c].max(1e-300).ln());
    }
    theta
}

pub fn unpack(spec: &MvSpec, theta: &[f64]) -> MvParams {
    let d = spec.d;
    let mu: Vec<f64> = (0..d).map(|i| clamped_exp(theta[i])).collect();
    let mut n = vec![0.0_f64; d * d];
    for (li, &(i, j)) in spec.links.iter().enumerate() {
        n[i * d + j] = N_MAX * sigmoid(theta[d + li]);
    }
    let beta_off = spec.beta_offset();
    let betas: Vec<f64> = (0..spec.n_beta_classes)
        .map(|c| clamped_exp(theta[beta_off + c]))
        .collect();
    MvParams { d, mu, n, betas }
}

/// Chain-rule factors `d(param)/d(theta)`, used to convert a natural-coordinate
/// gradient into an unconstrained one.
fn unconstrained_jacobian_with(spec: &MvSpec, params: &MvParams, bounds: &ParamBounds) -> Vec<f64> {
    let mut jac = Vec::with_capacity(spec.n_params());
    for i in 0..spec.d {
        jac.push(params.mu[i]);
    }
    for &(i, j) in &spec.links {
        let s = params.branching_at(i, j) / N_MAX;
        jac.push(N_MAX * s * (1.0 - s));
    }
    for c in 0..spec.n_beta_classes {
        jac.push(params.betas[c] - bounds.beta_min);
    }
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
    /// Multipliers on `1 / mean_interevent_time` used to seed the decays.
    ///
    /// These must span several orders of magnitude. Self-excitation operates
    /// on the scale of the inter-event interval, but cross-asset propagation
    /// can take minutes while events arrive many times a second. Seeding only
    /// near the inter-event scale starts the optimiser with a kernel far too
    /// fast to see the cross-asset channel at all, and it kills the branching
    /// entry rather than slowing the decay to find it.
    pub start_beta_multipliers: Vec<f64>,
    pub bfgs: BfgsConfig,
    /// Minimum events per stream required to attempt a fit.
    pub min_events_per_stream: usize,
    /// Longest permitted kernel memory, as a multiple of the window length.
    /// See [`crate::params::ParamBounds`]: beyond the window a kernel is
    /// constant across the data and its branching entry stops being
    /// identifiable.
    pub max_kernel_memory: f64,
}

impl Default for MvFitConfig {
    fn default() -> Self {
        Self {
            start_spectral_radii: vec![0.3, 0.7],
            start_beta_multipliers: vec![0.02, 0.2, 2.0],
            bfgs: BfgsConfig::default(),
            min_events_per_stream: 50,
            max_kernel_memory: 1.0,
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
    #[error("stream {stream} has {got} events, below the required {required}")]
    TooFewEvents {
        stream: usize,
        got: usize,
        required: usize,
    },
    #[error(transparent)]
    InvalidEvents(#[from] EventError),
    #[error("event dimension {0} is out of range")]
    DimensionOutOfRange(usize),
    #[error("all optimiser starts failed to produce a finite optimum")]
    AllStartsFailed,
}

/// Calibrate a multivariate Hawkes model with the link and decay-class
/// structure given by `spec`.
pub fn fit_mv(
    events: &MvEvents,
    t_max: f64,
    spec: &MvSpec,
    cfg: &MvFitConfig,
) -> Result<MvFitResult, MvFitError> {
    // Structural validation first; see `crate::validate` for why an event
    // outside the window is far more dangerous than an outright error.
    validate_events(&events.times, t_max)?;
    if let Some(&bad) = events.dims.iter().find(|&&dim| dim as usize >= spec.d) {
        return Err(MvFitError::DimensionOutOfRange(bad as usize));
    }

    let counts = events.counts();
    for (stream, &c) in counts.iter().enumerate() {
        if c < cfg.min_events_per_stream {
            return Err(MvFitError::TooFewEvents {
                stream,
                got: c,
                required: cfg.min_events_per_stream,
            });
        }
    }

    let bounds = ParamBounds::for_window(t_max, cfg.max_kernel_memory);

    let objective = |theta: &[f64], grad_out: &mut [f64]| {
        let p = unpack_with(spec, theta, &bounds);
        let ll = mv_log_likelihood_and_grad(events, t_max, spec, &p, grad_out);
        if !ll.is_finite() {
            grad_out.fill(0.0);
            return f64::INFINITY;
        }
        let jac = unconstrained_jacobian_with(spec, &p, &bounds);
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

    let mut work = MvParams {
        d: spec.d,
        mu: vec![0.0; spec.d],
        n: vec![0.0; spec.d * spec.d],
        betas: vec![1.0; spec.n_beta_classes],
    };

    for &rho0 in &cfg.start_spectral_radii {
        for &bm in &cfg.start_beta_multipliers {
            let beta0 = (bm / mean_interval).max(bounds.beta_min * 2.0);

            // Seed each background consistently with its observed rate: for a
            // stationary process rate_i ~ mu_i / (1 - rho).
            for (i, &count) in counts.iter().enumerate() {
                let rate = count as f64 / t_max;
                work.mu[i] = (rate * (1.0 - rho0)).max(1e-8);
            }
            // Spread the target branching mass across each row's free links so
            // every row starts with row-sum rho0, hence spectral radius rho0.
            work.n.fill(0.0);
            for &(i, j) in &spec.links {
                work.n[i * spec.d + j] = rho0 / links_per_row[i] as f64;
            }
            work.betas.iter_mut().for_each(|b| *b = beta0);

            let start = pack_with(spec, &work, &bounds);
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
    let params = unpack_with(spec, &theta, &bounds);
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

    /// Two streams where 0 leads 1: 0 excites itself and 1, while 1 excites
    /// only itself. The minimal leader/follower case.
    fn leader_follower_params() -> MvParams {
        let d = 2;
        let at = |i: usize, j: usize| i * d + j;
        let mut n = vec![0.0; d * d];
        n[at(0, 0)] = 0.4; // leader self-excitation
        n[at(1, 1)] = 0.3; // follower self-excitation
        n[at(1, 0)] = 0.5; // leader -> follower
        MvParams::with_shared_beta(vec![1.0, 0.6], n, 1.0)
    }

    fn leader_follower_spec() -> MvSpec {
        MvSpec::from_links(2, [(1, 0)])
    }

    #[test]
    fn spectral_radius_of_a_diagonal_matrix_is_its_largest_entry() {
        let d = 3;
        let mut n = vec![0.0; d * d];
        n[0] = 0.2;
        n[4] = 0.7;
        n[8] = 0.5;
        let p = MvParams::with_shared_beta(vec![1.0; d], n, 1.0);
        assert!((p.spectral_radius() - 0.7).abs() < 1e-9);
    }

    #[test]
    fn spectral_radius_matches_closed_form_for_a_triangular_matrix() {
        let p = leader_follower_params();
        assert!(
            (p.spectral_radius() - 0.4).abs() < 1e-6,
            "{}",
            p.spectral_radius()
        );
        assert!(p.is_stationary());
    }

    #[test]
    fn cross_excitation_mass_counts_only_off_diagonal() {
        assert!((leader_follower_params().cross_excitation_mass() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn spec_star_has_the_expected_link_count() {
        let spec = MvSpec::star(5, 0);
        assert_eq!(spec.links.len(), 5 + 4);
        assert_eq!(spec.n_params(), 5 + 9 + 1);
        assert!(spec.links.contains(&(3, 0)));
        assert!(!spec.links.contains(&(0, 3)));
    }

    #[test]
    fn spec_defaults_to_a_single_shared_decay() {
        let spec = MvSpec::full(3);
        assert_eq!(spec.n_beta_classes, 1);
        assert!(spec.beta_class.iter().all(|&c| c == 0));
    }

    #[test]
    fn per_link_decay_gives_each_link_its_own_class() {
        let spec = MvSpec::star(4, 0).per_link_decay();
        assert_eq!(spec.n_beta_classes, spec.links.len());
        assert_eq!(spec.n_params(), 4 + spec.links.len() * 2);
        let mut seen = spec.beta_class.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), spec.links.len(), "classes must be distinct");
    }

    #[test]
    fn decay_classes_are_renumbered_densely() {
        // A rule returning sparse, arbitrary indices must still yield a dense
        // class numbering, since classes index directly into `betas`.
        let spec = MvSpec::full(2).with_decay_classes(|i, j| if i == j { 77 } else { 5 });
        assert_eq!(spec.n_beta_classes, 2);
        assert!(spec.beta_class.iter().all(|&c| c < 2));
    }

    #[test]
    fn simulation_produces_sorted_events_for_every_stream() {
        let p = leader_follower_params();
        let ev = simulate_mv(&p, &leader_follower_spec(), 2_000.0, 1);
        assert!(crate::validate::validate_events(&ev.times, 2_000.0).is_ok());
        assert!(
            ev.counts().iter().all(|&c| c > 100),
            "counts {:?}",
            ev.counts()
        );
    }

    /// The stationary rate vector solves `r = mu + N r`. Checking the simulator
    /// against this closed form is the analogue of the univariate rate test.
    #[test]
    fn simulated_rates_match_the_stationary_solution() {
        let p = leader_follower_params();
        let t_max = 20_000.0;
        let ev = simulate_mv(&p, &leader_follower_spec(), t_max, 2);
        let counts = ev.counts();

        let r0 = p.mu[0] / (1.0 - p.branching_at(0, 0));
        let r1 = (p.mu[1] + p.branching_at(1, 0) * r0) / (1.0 - p.branching_at(1, 1));

        let got0 = counts[0] as f64 / t_max;
        let got1 = counts[1] as f64 / t_max;
        assert!((got0 - r0).abs() / r0 < 0.05, "stream 0: {got0} vs {r0}");
        assert!((got1 - r1).abs() / r1 < 0.05, "stream 1: {got1} vs {r1}");
    }

    #[test]
    fn gradient_matches_central_difference_with_shared_decay() {
        check_gradient(&leader_follower_params(), &leader_follower_spec(), 500.0, 3);
    }

    #[test]
    fn gradient_matches_central_difference_with_per_link_decay() {
        let spec = leader_follower_spec().per_link_decay();
        // Distinct decays per link, so an error in the per-class recursion
        // cannot be masked by the classes coinciding.
        let mut n = vec![0.0; 4];
        n[0] = 0.4;
        n[3] = 0.3;
        n[2] = 0.5;
        let betas: Vec<f64> = spec
            .links
            .iter()
            .enumerate()
            .map(|(li, _)| 0.5 + li as f64 * 0.7)
            .collect();
        let p = MvParams::new(vec![1.0, 0.6], n, betas);
        check_gradient(&p, &spec, 500.0, 4);
    }

    fn check_gradient(p: &MvParams, spec: &MvSpec, t_max: f64, seed: u64) {
        let ev = simulate_mv(p, spec, t_max, seed);
        let theta = pack(spec, p);
        let mut grad = vec![0.0; spec.n_params()];
        mv_log_likelihood_and_grad(&ev, t_max, spec, p, &mut grad);

        let jac = unconstrained_jacobian_with(spec, p, &ParamBounds::default());
        let analytic: Vec<f64> = grad.iter().zip(&jac).map(|(g, j)| g * j).collect();

        let h = 1e-6;
        let mut scratch = vec![0.0; spec.n_params()];
        for k in 0..spec.n_params() {
            let mut up = theta.clone();
            let mut dn = theta.clone();
            up[k] += h;
            dn[k] -= h;
            let fu = mv_log_likelihood_and_grad(&ev, t_max, spec, &unpack(spec, &up), &mut scratch);
            let fd = mv_log_likelihood_and_grad(&ev, t_max, spec, &unpack(spec, &dn), &mut scratch);
            let numeric = (fu - fd) / (2.0 * h);
            assert!(
                (numeric - analytic[k]).abs() < 1e-4 * numeric.abs().max(1.0),
                "param {k}: analytic {} vs numeric {numeric}",
                analytic[k]
            );
        }
    }

    /// Recover a known branching matrix, including the off-diagonal lead-lag
    /// term.
    #[test]
    fn recovers_a_known_leader_follower_structure() {
        let truth = leader_follower_params();
        let spec = leader_follower_spec();
        let t_max = 30_000.0;
        let ev = simulate_mv(&truth, &spec, t_max, 4);

        let res = fit_mv(&ev, t_max, &spec, &MvFitConfig::default()).expect("fit should succeed");

        for (i, j, want) in [(0, 0, 0.4), (1, 1, 0.3), (1, 0, 0.5)] {
            let got = res.params.branching_at(i, j);
            assert!(
                (got - want).abs() < 0.08,
                "N[{i}][{j}]: got {got} want {want}"
            );
        }
        assert!(
            (res.params.betas[0] - 1.0).abs() < 0.15,
            "beta {}",
            res.params.betas[0]
        );
    }

    /// The critical negative control for cross-asset work: genuinely
    /// independent streams must yield near-zero off-diagonal terms. A false
    /// cross-excitation reading would manufacture lead-lag structure that is
    /// not there.
    #[test]
    fn independent_streams_yield_negligible_cross_excitation() {
        let d = 2;
        let mut n = vec![0.0; d * d];
        n[0] = 0.5;
        n[3] = 0.5;
        let truth = MvParams::with_shared_beta(vec![1.0, 1.0], n, 1.0);
        let spec = MvSpec::full(2);
        let t_max = 30_000.0;
        let ev = simulate_mv(&truth, &spec, t_max, 5);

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

    /// A cross-stream precursor is invisible to a per-stream model. This is the
    /// structural argument for the multivariate approach, asserted rather than
    /// assumed.
    #[test]
    fn univariate_fit_misses_cross_stream_excitation() {
        let truth = leader_follower_params();
        let spec = leader_follower_spec();
        let t_max = 30_000.0;
        let ev = simulate_mv(&truth, &spec, t_max, 6);

        let follower: Vec<f64> = ev
            .times
            .iter()
            .zip(&ev.dims)
            .filter(|(_, &dim)| dim == 1)
            .map(|(&t, _)| t)
            .collect();
        let uni = crate::mle::fit(&follower, t_max, &crate::mle::FitConfig::default())
            .expect("univariate fit should succeed");
        let mv = fit_mv(&ev, t_max, &spec, &MvFitConfig::default()).expect("mv fit should succeed");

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
        let ev = MvEvents {
            times: vec![1.0, 0.5],
            dims: vec![0, 1],
            d: 2,
        };
        assert!(matches!(
            fit_mv(&ev, 10.0, &MvSpec::full(2), &MvFitConfig::default()),
            Err(MvFitError::InvalidEvents(EventError::Unsorted { .. }))
        ));
    }

    /// Same silent-garbage regression guarded in the univariate fitter: a
    /// window shorter than the data must be rejected, not fitted.
    #[test]
    fn rejects_events_beyond_the_window() {
        let truth = leader_follower_params();
        let spec = leader_follower_spec();
        let ev = simulate_mv(&truth, &spec, 2_000.0, 77);
        assert!(matches!(
            fit_mv(&ev, 1_000.0, &spec, &MvFitConfig::default()),
            Err(MvFitError::InvalidEvents(EventError::OutsideWindow { .. }))
        ));
    }

    /// Bundled exchange timestamps are legitimate input across streams too.
    #[test]
    fn tolerates_repeated_timestamps_across_streams() {
        let truth = leader_follower_params();
        let spec = leader_follower_spec();
        let t_max = 3_000.0;
        let mut ev = simulate_mv(&truth, &spec, t_max, 78);
        for i in (1..ev.times.len()).step_by(2) {
            ev.times[i] = ev.times[i - 1];
        }
        let res = fit_mv(&ev, t_max, &spec, &MvFitConfig::default())
            .expect("bundled timestamps must remain fittable");
        assert!(res.params.spectral_radius().is_finite());
    }

    #[test]
    fn rejects_streams_below_the_event_floor() {
        let ev = MvEvents::from_per_stream(&[vec![0.1, 0.2, 0.3], vec![0.15]]);
        assert!(matches!(
            fit_mv(&ev, 1.0, &MvSpec::full(2), &MvFitConfig::default()),
            Err(MvFitError::TooFewEvents { .. })
        ));
    }

    #[test]
    fn from_per_stream_merges_chronologically() {
        let ev = MvEvents::from_per_stream(&[vec![0.1, 0.5], vec![0.2, 0.3]]);
        assert_eq!(ev.times, vec![0.1, 0.2, 0.3, 0.5]);
        assert_eq!(ev.dims, vec![0, 1, 1, 0]);
        assert_eq!(ev.counts(), vec![2, 2]);
    }
}
