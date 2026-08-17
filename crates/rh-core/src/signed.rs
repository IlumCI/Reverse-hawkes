//! Signed buy/sell event streams over the multivariate Hawkes model.
//!
//! Each asset contributes **two** dimensions, buyer-initiated and
//! seller-initiated. For any ordered pair of assets the 2x2 block of the
//! branching matrix between them is the four-quadrant asymmetry test:
//!
//! ```text
//!                       follower buy    follower sell
//!   leader buy            N[fb, lb]        N[fs, lb]
//!   leader sell           N[fb, ls]        N[fs, ls]
//! ```
//!
//! All four are estimated, never assumed. A positive cascade and a negative
//! cascade may have entirely different strengths *and* entirely different
//! propagation speeds, and separating those is the point of the decay classes.
//!
//! # Why within-asset cross-sign links matter
//!
//! Buy and sell streams of the *same* asset excite each other through
//! mechanical microstructure: bid-ask bounce, liquidity replenishment,
//! immediate reversal. Those links are included by default. Leaving them out
//! does not make them vanish; it makes the fit attribute that excitation to
//! whichever cross-*asset* path happens to correlate with it, manufacturing
//! lead-lag that is not there.

use crate::multivariate::{MvParams, MvSpec};

/// Side of an event: which party crossed the spread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sign {
    Buy,
    Sell,
}

impl Sign {
    pub fn index(self) -> usize {
        match self {
            Sign::Buy => 0,
            Sign::Sell => 1,
        }
    }

    pub fn other(self) -> Sign {
        match self {
            Sign::Buy => Sign::Sell,
            Sign::Sell => Sign::Buy,
        }
    }

    pub const ALL: [Sign; 2] = [Sign::Buy, Sign::Sell];
}

/// Maps `(asset, sign)` pairs onto the flat dimension indices the
/// multivariate model works in.
///
/// Layout is `dim = 2 * asset + sign`, so an asset's two streams are adjacent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignedLayout {
    pub n_assets: usize,
}

impl SignedLayout {
    pub fn new(n_assets: usize) -> Self {
        assert!(n_assets > 0, "need at least one asset");
        Self { n_assets }
    }

    /// Total dimensions of the underlying process.
    pub fn d(&self) -> usize {
        2 * self.n_assets
    }

    pub fn dim(&self, asset: usize, sign: Sign) -> usize {
        debug_assert!(asset < self.n_assets, "asset index out of range");
        2 * asset + sign.index()
    }

    pub fn asset_of(&self, dim: usize) -> usize {
        dim / 2
    }

    pub fn sign_of(&self, dim: usize) -> Sign {
        if dim.is_multiple_of(2) {
            Sign::Buy
        } else {
            Sign::Sell
        }
    }
}

/// How finely decay rates are resolved across links.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecayGranularity {
    /// One decay for every link. Cheapest, but cannot express any propagation
    /// speed asymmetry.
    Shared,
    /// One decay per `(source sign, target sign)` combination on cross-asset
    /// links. Answers "do buy cascades travel slower than sell cascades"
    /// globally, at four extra parameters.
    BySignPair,
    /// One decay per cross-asset link, so per-follower propagation speeds can
    /// be read directly off the fit. Most expressive and most expensive.
    PerCrossLink,
}

/// Links within a single asset: each stream exciting itself, and the two
/// streams exciting each other.
fn within_asset_links(layout: &SignedLayout, asset: usize) -> Vec<(usize, usize)> {
    let b = layout.dim(asset, Sign::Buy);
    let s = layout.dim(asset, Sign::Sell);
    vec![(b, b), (s, s), (b, s), (s, b)]
}

/// The four quadrant links carrying excitation from `leader` to `follower`.
pub fn quadrant_links(
    layout: &SignedLayout,
    leader: usize,
    follower: usize,
) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(4);
    for src in Sign::ALL {
        for dst in Sign::ALL {
            out.push((layout.dim(follower, dst), layout.dim(leader, src)));
        }
    }
    out
}

/// Assign a decay-class key to a link, given the granularity.
///
/// Same-asset links always share one class: their timescale is microstructural
/// and there is no hypothesis about it worth spending parameters on.
fn decay_key(layout: &SignedLayout, granularity: DecayGranularity, i: usize, j: usize) -> usize {
    const SAME_ASSET: usize = 0;
    if layout.asset_of(i) == layout.asset_of(j) {
        return SAME_ASSET;
    }
    match granularity {
        DecayGranularity::Shared => SAME_ASSET,
        // Offset by 1 so cross-asset classes never collide with SAME_ASSET.
        DecayGranularity::BySignPair => {
            1 + layout.sign_of(j).index() * 2 + layout.sign_of(i).index()
        }
        DecayGranularity::PerCrossLink => 1 + i * layout.d() + j,
    }
}

/// Full four-quadrant connectivity among every ordered pair of assets.
///
/// This is the topology for **discovering** whether a leader exists. Imposing
/// a star would beg exactly that question, so every asset is allowed to excite
/// every other and the branching matrix is left to reveal the direction.
///
/// Costs `4 * n * (n - 1)` cross links plus `4 * n` within-asset links, so it
/// is only affordable for small groups.
pub fn discover_spec(layout: &SignedLayout, granularity: DecayGranularity) -> MvSpec {
    let mut links: Vec<(usize, usize)> = Vec::new();
    for asset in 0..layout.n_assets {
        links.extend(within_asset_links(layout, asset));
    }
    for leader in 0..layout.n_assets {
        for follower in 0..layout.n_assets {
            if leader != follower {
                links.extend(quadrant_links(layout, leader, follower));
            }
        }
    }
    build(layout, links, granularity)
}

/// One-way four-quadrant influence from `leader` to every other asset.
///
/// The cheap topology for **extending** to larger groups once a leader has
/// been established by discovery.
pub fn star_spec(layout: &SignedLayout, leader: usize, granularity: DecayGranularity) -> MvSpec {
    assert!(leader < layout.n_assets, "leader index out of range");
    let mut links: Vec<(usize, usize)> = Vec::new();
    for asset in 0..layout.n_assets {
        links.extend(within_asset_links(layout, asset));
    }
    for follower in 0..layout.n_assets {
        if follower != leader {
            links.extend(quadrant_links(layout, leader, follower));
        }
    }
    build(layout, links, granularity)
}

fn build(
    layout: &SignedLayout,
    links: Vec<(usize, usize)>,
    granularity: DecayGranularity,
) -> MvSpec {
    let spec = MvSpec::from_links(layout.d(), links);
    spec.with_decay_classes(|i, j| decay_key(layout, granularity, i, j))
}

/// Strength and speed of a single directed link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkStat {
    /// Branching ratio: expected number of target events triggered by one
    /// source event.
    pub branching: f64,
    /// Mean propagation lag, `1 / beta`, in the time units of the event
    /// stream. Read as "how long excitation takes to travel this edge".
    pub mean_lag: f64,
}

/// The four-quadrant block describing how one asset drives another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quadrants {
    pub leader: usize,
    pub follower: usize,
    /// Leader buy raises follower buy: the buy cascade channel.
    pub buy_buy: LinkStat,
    /// Leader buy raises follower sell: fading or profit-taking against the
    /// leader.
    pub buy_sell: LinkStat,
    /// Leader sell raises follower buy.
    pub sell_buy: LinkStat,
    /// Leader sell raises follower sell: the sell cascade channel.
    pub sell_sell: LinkStat,
}

impl Quadrants {
    /// Difference in strength between the buy and sell cascade channels.
    ///
    /// Positive means buy-side excitation dominates. The buy-side premise of
    /// this project predicts a value that is not negative; the flash-crash
    /// literature, whose results are all sell-side, predicts the opposite.
    pub fn sign_asymmetry(&self) -> f64 {
        self.buy_buy.branching - self.sell_sell.branching
    }

    /// Ratio of buy-channel to sell-channel propagation lag.
    ///
    /// Greater than 1 means buy cascades travel more slowly than sell
    /// cascades, which is the plausible prior: adverse information tends to
    /// propagate faster than favourable information.
    pub fn speed_asymmetry(&self) -> f64 {
        self.buy_buy.mean_lag / self.sell_sell.mean_lag
    }

    /// How much of this block's excitation preserves sign rather than
    /// reversing it.
    pub fn sign_preserving_mass(&self) -> f64 {
        self.buy_buy.branching + self.sell_sell.branching
    }

    pub fn sign_reversing_mass(&self) -> f64 {
        self.buy_sell.branching + self.sell_buy.branching
    }
}

/// Extract the four-quadrant block for a leader/follower pair from a fit.
///
/// Links absent from `spec` report zero branching and infinite lag, which is
/// the honest reading: no channel was estimated, so none is claimed.
pub fn quadrants(
    layout: &SignedLayout,
    spec: &MvSpec,
    params: &MvParams,
    leader: usize,
    follower: usize,
) -> Quadrants {
    let stat = |src: Sign, dst: Sign| {
        let i = layout.dim(follower, dst);
        let j = layout.dim(leader, src);
        LinkStat {
            branching: params.branching_at(i, j),
            mean_lag: params.mean_lag(spec, i, j).unwrap_or(f64::INFINITY),
        }
    };
    Quadrants {
        leader,
        follower,
        buy_buy: stat(Sign::Buy, Sign::Buy),
        buy_sell: stat(Sign::Buy, Sign::Sell),
        sell_buy: stat(Sign::Sell, Sign::Buy),
        sell_sell: stat(Sign::Sell, Sign::Sell),
    }
}

/// Total outgoing cross-asset branching mass of each asset.
///
/// The argument-maximum is the candidate leader. Tracking how stable that
/// argument-maximum is across time windows is the persistence test: the
/// literature supports a network whose topology rotates, not a fixed
/// hierarchy, so a rotating leader is the expected outcome and its rotation
/// timescale is the quantity of interest.
pub fn out_degree(layout: &SignedLayout, params: &MvParams) -> Vec<f64> {
    let d = layout.d();
    let mut out = vec![0.0; layout.n_assets];
    for i in 0..d {
        for j in 0..d {
            if layout.asset_of(i) != layout.asset_of(j) {
                out[layout.asset_of(j)] += params.branching_at(i, j);
            }
        }
    }
    out
}

/// Index of the asset with the greatest outgoing cross-asset influence.
pub fn dominant_asset(layout: &SignedLayout, params: &MvParams) -> usize {
    let deg = out_degree(layout, params);
    deg.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multivariate::{fit_mv, simulate_mv, MvFitConfig};

    #[test]
    fn layout_roundtrips_asset_and_sign() {
        let layout = SignedLayout::new(3);
        assert_eq!(layout.d(), 6);
        for asset in 0..3 {
            for sign in Sign::ALL {
                let dim = layout.dim(asset, sign);
                assert_eq!(layout.asset_of(dim), asset);
                assert_eq!(layout.sign_of(dim), sign);
            }
        }
    }

    #[test]
    fn quadrant_links_cover_all_four_combinations() {
        let layout = SignedLayout::new(2);
        let links = quadrant_links(&layout, 0, 1);
        assert_eq!(links.len(), 4);
        // Every link must target the follower and originate at the leader.
        for &(i, j) in &links {
            assert_eq!(layout.asset_of(i), 1);
            assert_eq!(layout.asset_of(j), 0);
        }
    }

    #[test]
    fn discover_spec_is_symmetric_in_direction() {
        let layout = SignedLayout::new(3);
        let spec = discover_spec(&layout, DecayGranularity::Shared);
        // Every ordered pair of distinct assets must be connected both ways.
        for a in 0..3 {
            for b in 0..3 {
                if a == b {
                    continue;
                }
                let fwd = quadrant_links(&layout, a, b);
                for l in fwd {
                    assert!(spec.links.contains(&l), "missing link {l:?}");
                }
            }
        }
    }

    #[test]
    fn star_spec_is_one_way() {
        let layout = SignedLayout::new(3);
        let spec = star_spec(&layout, 0, DecayGranularity::Shared);
        // Leader influences followers.
        assert!(spec
            .links
            .contains(&(layout.dim(1, Sign::Buy), layout.dim(0, Sign::Buy))));
        // Followers do not influence the leader.
        assert!(!spec
            .links
            .contains(&(layout.dim(0, Sign::Buy), layout.dim(1, Sign::Buy))));
        // Followers do not influence each other.
        assert!(!spec
            .links
            .contains(&(layout.dim(2, Sign::Buy), layout.dim(1, Sign::Buy))));
    }

    #[test]
    fn within_asset_cross_sign_links_are_always_present() {
        let layout = SignedLayout::new(2);
        for spec in [
            discover_spec(&layout, DecayGranularity::Shared),
            star_spec(&layout, 0, DecayGranularity::Shared),
        ] {
            for asset in 0..2 {
                let b = layout.dim(asset, Sign::Buy);
                let s = layout.dim(asset, Sign::Sell);
                assert!(
                    spec.links.contains(&(b, s)),
                    "missing buy<-sell on asset {asset}"
                );
                assert!(
                    spec.links.contains(&(s, b)),
                    "missing sell<-buy on asset {asset}"
                );
            }
        }
    }

    #[test]
    fn decay_granularity_controls_class_count() {
        let layout = SignedLayout::new(3);
        let shared = discover_spec(&layout, DecayGranularity::Shared);
        let by_pair = discover_spec(&layout, DecayGranularity::BySignPair);
        let per_link = discover_spec(&layout, DecayGranularity::PerCrossLink);

        assert_eq!(shared.n_beta_classes, 1);
        // Four sign-pair classes plus the shared same-asset class.
        assert_eq!(by_pair.n_beta_classes, 5);
        // One class per cross link plus the shared same-asset class.
        let n_cross = 4 * 3 * 2;
        assert_eq!(per_link.n_beta_classes, n_cross + 1);
    }

    #[test]
    fn out_degree_identifies_the_driving_asset() {
        let layout = SignedLayout::new(2);
        let d = layout.d();
        let mut n = vec![0.0; d * d];
        // Asset 0 drives asset 1 on both sign-preserving channels.
        n[layout.dim(1, Sign::Buy) * d + layout.dim(0, Sign::Buy)] = 0.5;
        n[layout.dim(1, Sign::Sell) * d + layout.dim(0, Sign::Sell)] = 0.4;
        let params = MvParams::with_shared_beta(vec![1.0; d], n, 1.0);

        let deg = out_degree(&layout, &params);
        assert!((deg[0] - 0.9).abs() < 1e-12, "leader out-degree {}", deg[0]);
        assert!((deg[1]).abs() < 1e-12, "follower out-degree {}", deg[1]);
        assert_eq!(dominant_asset(&layout, &params), 0);
    }

    /// The test that gates the whole approach: a signed process is built with
    /// deliberately different buy and sell propagation speeds, and the
    /// estimator must separate them. If this fails on clean synthetic data, no
    /// amount of real data will rescue the propagation-speed hypothesis.
    ///
    /// Time units are minutes. The buy channel is given a mean lag of 8
    /// minutes and the sell channel 2 minutes, mirroring the prior that
    /// adverse information propagates faster than favourable information.
    #[test]
    fn recovers_asymmetric_propagation_speeds() {
        let layout = SignedLayout::new(2);
        let d = layout.d();
        let (leader, follower) = (0usize, 1usize);

        let lb = layout.dim(leader, Sign::Buy);
        let ls = layout.dim(leader, Sign::Sell);
        let fb = layout.dim(follower, Sign::Buy);
        let fs = layout.dim(follower, Sign::Sell);

        // Only the two sign-preserving cross channels are active, so the
        // asymmetry is unambiguous.
        let spec = MvSpec::from_links(d, [(fb, lb), (fs, ls)]).with_decay_classes(|i, j| {
            if layout.asset_of(i) == layout.asset_of(j) {
                0
            } else if layout.sign_of(j) == Sign::Buy {
                1
            } else {
                2
            }
        });
        assert_eq!(spec.n_beta_classes, 3);

        let mut n = vec![0.0; d * d];
        n[lb * d + lb] = 0.3;
        n[ls * d + ls] = 0.3;
        n[fb * d + fb] = 0.2;
        n[fs * d + fs] = 0.2;
        n[fb * d + lb] = 0.4; // buy cascade channel
        n[fs * d + ls] = 0.4; // sell cascade channel

        const BUY_LAG: f64 = 8.0;
        const SELL_LAG: f64 = 2.0;
        // Class 0 same-asset, class 1 buy channel, class 2 sell channel.
        let betas = vec![1.0, 1.0 / BUY_LAG, 1.0 / SELL_LAG];
        let truth = MvParams::new(vec![1.0, 1.0, 0.5, 0.5], n, betas);
        assert!(truth.is_stationary(), "test system must be stationary");

        let t_max = 20_000.0;
        let events = simulate_mv(&truth, &spec, t_max, 4242);
        assert!(
            events.len() > 50_000,
            "need a large sample, got {}",
            events.len()
        );

        let res = fit_mv(&events, t_max, &spec, &MvFitConfig::default()).expect("fit succeeds");
        let q = quadrants(&layout, &spec, &res.params, leader, follower);

        // Strengths recovered.
        assert!(
            (q.buy_buy.branching - 0.4).abs() < 0.08,
            "buy channel strength {}",
            q.buy_buy.branching
        );
        assert!(
            (q.sell_sell.branching - 0.4).abs() < 0.08,
            "sell channel strength {}",
            q.sell_sell.branching
        );

        // Speeds recovered, which is the point of the test.
        assert!(
            (q.buy_buy.mean_lag - BUY_LAG).abs() / BUY_LAG < 0.25,
            "buy lag {} should be near {BUY_LAG}",
            q.buy_buy.mean_lag
        );
        assert!(
            (q.sell_sell.mean_lag - SELL_LAG).abs() / SELL_LAG < 0.25,
            "sell lag {} should be near {SELL_LAG}",
            q.sell_sell.mean_lag
        );

        // And the asymmetry itself is resolved in the right direction and
        // roughly the right magnitude.
        let ratio = q.speed_asymmetry();
        assert!(
            ratio > 2.0,
            "buy channel should be clearly slower than sell, ratio {ratio}"
        );
    }

    /// The negative control for the signed case: when the two sign-preserving
    /// channels genuinely share a timescale, the estimator must not invent an
    /// asymmetry.
    #[test]
    fn reports_no_asymmetry_when_speeds_are_equal() {
        let layout = SignedLayout::new(2);
        let d = layout.d();
        let lb = layout.dim(0, Sign::Buy);
        let ls = layout.dim(0, Sign::Sell);
        let fb = layout.dim(1, Sign::Buy);
        let fs = layout.dim(1, Sign::Sell);

        let spec = MvSpec::from_links(d, [(fb, lb), (fs, ls)]).with_decay_classes(|i, j| {
            if layout.asset_of(i) == layout.asset_of(j) {
                0
            } else if layout.sign_of(j) == Sign::Buy {
                1
            } else {
                2
            }
        });

        let mut n = vec![0.0; d * d];
        n[lb * d + lb] = 0.3;
        n[ls * d + ls] = 0.3;
        n[fb * d + fb] = 0.2;
        n[fs * d + fs] = 0.2;
        n[fb * d + lb] = 0.4;
        n[fs * d + ls] = 0.4;

        const LAG: f64 = 4.0;
        let truth = MvParams::new(vec![1.0, 1.0, 0.5, 0.5], n, vec![1.0, 1.0 / LAG, 1.0 / LAG]);
        let t_max = 20_000.0;
        let events = simulate_mv(&truth, &spec, t_max, 909);
        let res = fit_mv(&events, t_max, &spec, &MvFitConfig::default()).expect("fit succeeds");
        let q = quadrants(&layout, &spec, &res.params, 0, 1);

        let ratio = q.speed_asymmetry();
        assert!(
            (0.7..1.4).contains(&ratio),
            "invented a speed asymmetry where none exists: ratio {ratio}"
        );
        assert!(
            q.sign_asymmetry().abs() < 0.1,
            "invented a strength asymmetry: {}",
            q.sign_asymmetry()
        );
    }

    #[test]
    fn absent_links_report_zero_branching_and_infinite_lag() {
        let layout = SignedLayout::new(2);
        // Self-excitation only: no cross-asset channel exists at all.
        let spec = MvSpec::diagonal(layout.d());
        let params = MvParams::with_shared_beta(
            vec![1.0; layout.d()],
            vec![0.0; layout.d() * layout.d()],
            1.0,
        );
        let q = quadrants(&layout, &spec, &params, 0, 1);
        assert_eq!(q.buy_buy.branching, 0.0);
        assert!(q.buy_buy.mean_lag.is_infinite());
    }
}
