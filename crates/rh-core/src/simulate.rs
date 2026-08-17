//! Exact simulation of exponential-kernel Hawkes processes via Ogata's
//! thinning algorithm, plus the random thinning operator used by the
//! sampling-bias study.
//!
//! Everything here is seeded and reproducible: the estimator test suite and the
//! thinning study both depend on being able to regenerate the exact same event
//! stream.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::params::ExpParams;

/// Simulate a univariate exponential-kernel Hawkes process on `[0, t_max]`.
///
/// Uses Ogata's thinning (rejection) method. Because the intensity decays
/// monotonically between events, the intensity immediately after the previous
/// event is a valid upper bound over the whole waiting interval, which makes
/// the rejection step exact rather than approximate.
///
/// The decayed kernel sum is carried in `a`, so each proposal is O(1) and the
/// whole simulation is O(number of proposals) with no history scan.
///
/// Returns event times in increasing order.
pub fn simulate(params: &ExpParams, t_max: f64, seed: u64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    simulate_with(params, t_max, &mut rng)
}

/// As [`simulate`], but driven by a caller-supplied RNG so that many
/// realisations can share one stream.
pub fn simulate_with<R: Rng + ?Sized>(params: &ExpParams, t_max: f64, rng: &mut R) -> Vec<f64> {
    assert!(
        params.is_finite_and_valid(),
        "invalid parameters: {params:?}"
    );
    assert!(t_max > 0.0, "t_max must be positive");

    let mut events: Vec<f64> = Vec::new();
    let mut t = 0.0_f64;
    // Kernel sum sum_i exp(-beta (t - t_i)), decayed to the current time.
    let mut a = 0.0_f64;

    loop {
        // Upper bound on the intensity over the coming interval: the intensity
        // right now, since it only decays until the next accepted event.
        let lambda_bar = params.mu + params.alpha() * a;
        if lambda_bar <= 0.0 {
            break;
        }

        let u: f64 = rng.gen_range(0.0..1.0);
        let w = -(1.0 - u).ln() / lambda_bar;
        t += w;
        if t > t_max {
            break;
        }

        // Decay the kernel sum to the proposed time and evaluate the true
        // intensity there.
        a *= (-params.beta * w).exp();
        let lambda = params.mu + params.alpha() * a;

        let d: f64 = rng.gen_range(0.0..1.0);
        if d * lambda_bar <= lambda {
            events.push(t);
            a += 1.0;
        }
    }

    events
}

/// Independently keep each event with probability `p`.
///
/// This is the sampling operator used to emulate observing only a fraction of
/// a market's true event stream. Note that it models *random* thinning; a
/// single venue's view of consolidated flow is venue-selective rather than
/// random, so results from this operator bound the bias from below rather than
/// reproducing it exactly.
pub fn thin(events: &[f64], p: f64, seed: u64) -> Vec<f64> {
    assert!((0.0..=1.0).contains(&p), "p must be in [0, 1]");
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    events
        .iter()
        .copied()
        .filter(|_| rng.gen_range(0.0..1.0) < p)
        .collect()
}

/// Simulate a homogeneous Poisson process on `[0, t_max]`.
///
/// Used as the `n = 0` control in the null battery.
pub fn simulate_poisson(rate: f64, t_max: f64, seed: u64) -> Vec<f64> {
    assert!(rate > 0.0 && t_max > 0.0);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut events = Vec::new();
    let mut t = 0.0_f64;
    loop {
        let u: f64 = rng.gen_range(0.0..1.0);
        t += -(1.0 - u).ln() / rate;
        if t > t_max {
            break;
        }
        events.push(t);
    }
    events
}

/// Simulate an inhomogeneous Poisson process whose rate is piecewise constant.
///
/// `segments` is a list of `(duration, rate)` pairs. This is the generator for
/// the regime-shift null: Filimonov & Sornette showed that calibrating a Hawkes
/// model on exactly this kind of series yields a spurious branching ratio near
/// 1 even though the true value is 0, which is the dominant false-positive mode
/// for cascade detection.
pub fn simulate_regime_shift_poisson(segments: &[(f64, f64)], seed: u64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut events = Vec::new();
    let mut offset = 0.0_f64;

    for &(duration, rate) in segments {
        assert!(duration > 0.0 && rate >= 0.0);
        if rate > 0.0 {
            let mut t = 0.0_f64;
            loop {
                let u: f64 = rng.gen_range(0.0..1.0);
                t += -(1.0 - u).ln() / rate;
                if t > duration {
                    break;
                }
                events.push(offset + t);
            }
        }
        offset += duration;
    }

    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_are_sorted_and_in_range() {
        let p = ExpParams::new(1.0, 0.5, 2.0);
        let ev = simulate(&p, 500.0, 42);
        assert!(!ev.is_empty());
        assert!(ev.windows(2).all(|w| w[0] <= w[1]));
        assert!(ev.iter().all(|&t| (0.0..=500.0).contains(&t)));
    }

    #[test]
    fn simulation_is_reproducible() {
        let p = ExpParams::new(1.0, 0.5, 2.0);
        assert_eq!(simulate(&p, 200.0, 7), simulate(&p, 200.0, 7));
        assert_ne!(simulate(&p, 200.0, 7), simulate(&p, 200.0, 8));
    }

    /// The stationary event rate of a Hawkes process is `mu / (1 - n)`. This is
    /// the key correctness check on the simulator: if the thinning acceptance
    /// step were wrong, the realised rate would drift from this closed form.
    #[test]
    fn empirical_rate_matches_stationary_intensity() {
        let p = ExpParams::new(1.0, 0.6, 2.0);
        let t_max = 20_000.0;
        let expected = p.stationary_intensity().unwrap();

        // Average over several seeds to keep the tolerance tight without
        // making the test flaky.
        let mean_rate: f64 = (0..5)
            .map(|s| simulate(&p, t_max, s).len() as f64 / t_max)
            .sum::<f64>()
            / 5.0;

        assert!(
            (mean_rate - expected).abs() / expected < 0.05,
            "empirical rate {mean_rate} vs expected {expected}"
        );
    }

    #[test]
    fn poisson_rate_is_correct() {
        let t_max = 50_000.0;
        let ev = simulate_poisson(3.0, t_max, 1);
        let rate = ev.len() as f64 / t_max;
        assert!((rate - 3.0).abs() / 3.0 < 0.05, "rate {rate}");
    }

    #[test]
    fn thinning_keeps_expected_fraction_and_order() {
        let p = ExpParams::new(2.0, 0.5, 1.0);
        let ev = simulate(&p, 20_000.0, 3);
        let kept = thin(&ev, 0.25, 11);
        let frac = kept.len() as f64 / ev.len() as f64;
        assert!((frac - 0.25).abs() < 0.02, "kept fraction {frac}");
        assert!(kept.windows(2).all(|w| w[0] <= w[1]));
        // Thinning must be a subsequence, never a reordering or a resample.
        assert!(kept.iter().all(|t| ev.contains(t)));
    }

    #[test]
    fn regime_shift_segments_produce_expected_counts() {
        let segments = [(1000.0, 1.0), (1000.0, 20.0)];
        let ev = simulate_regime_shift_poisson(&segments, 5);
        let first = ev.iter().filter(|&&t| t < 1000.0).count() as f64;
        let second = ev.iter().filter(|&&t| t >= 1000.0).count() as f64;
        assert!(
            (first / 1000.0 - 1.0).abs() < 0.15,
            "low-rate segment {first}"
        );
        assert!(
            (second / 1000.0 - 20.0).abs() < 1.0,
            "high-rate segment {second}"
        );
    }
}
