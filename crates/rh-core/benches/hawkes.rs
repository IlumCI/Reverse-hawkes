//! Cost measurements used to budget the rolling-window sweep.
//!
//! The sweep runs on a single modest machine, so these numbers decide what is
//! affordable rather than merely being nice to know. Three questions matter:
//!
//! 1. Does the likelihood really scale linearly in the event count? The whole
//!    design rests on the exponential kernel collapsing the double sum into a
//!    recursion, and a regression to quadratic behaviour would be silent.
//! 2. How much cheaper is the moment pre-filter than a full calibration? The
//!    two-stage strategy is only worthwhile if the ratio is large.
//! 3. What do decay classes cost? Per-link decays are what make propagation
//!    speed measurable, and the price is paid on every likelihood evaluation.
//!
//! Run with: cargo bench

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;

use rh_core::diagnostics::moment_branching_ratio;
use rh_core::likelihood::log_likelihood;
use rh_core::mle::{fit, FitConfig};
use rh_core::multivariate::{fit_mv, simulate_mv, MvFitConfig, MvParams, MvSpec};
use rh_core::params::ExpParams;
use rh_core::signed::{Sign, SignedLayout};
use rh_core::simulate::simulate;

/// Simulate a univariate stream with roughly `target` events.
fn univariate_stream(target: usize) -> (Vec<f64>, f64) {
    let params = ExpParams::new(1.0, 0.5, 2.0);
    // Stationary rate is mu / (1 - n) = 2 events per unit time.
    let t_max = target as f64 / 2.0;
    (simulate(&params, t_max, 7), t_max)
}

/// Confirm the recursion is linear in the number of events.
fn bench_likelihood_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("likelihood_scaling");
    let params = ExpParams::new(1.0, 0.5, 2.0);

    for &n in &[1_000usize, 10_000, 100_000] {
        let (events, t_max) = univariate_stream(n);
        group.throughput(Throughput::Elements(events.len() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(events.len()),
            &events,
            |b, ev| b.iter(|| log_likelihood(black_box(ev), black_box(t_max), black_box(&params))),
        );
    }
    group.finish();
}

/// The two-stage sweep depends on this ratio being large: the moment estimator
/// screens every window, and only survivors pay for a full calibration.
fn bench_prefilter_versus_fit(c: &mut Criterion) {
    let mut group = c.benchmark_group("prefilter_vs_fit");
    let (events, t_max) = univariate_stream(10_000);
    let cfg = FitConfig::default();

    group.bench_function("moment_prefilter", |b| {
        b.iter(|| {
            moment_branching_ratio(
                black_box(&events),
                black_box(t_max),
                black_box(t_max / 50.0),
            )
        })
    });

    group.bench_function("full_mle_multistart", |b| {
        b.iter(|| fit(black_box(&events), black_box(t_max), black_box(&cfg)))
    });

    group.finish();
}

/// What per-link decay classes cost relative to a single shared decay, on the
/// signed two-asset structure the cross-asset work actually uses.
fn bench_decay_classes(c: &mut Criterion) {
    let mut group = c.benchmark_group("decay_classes");
    group.sample_size(10);

    let layout = SignedLayout::new(2);
    let d = layout.d();
    let lb = layout.dim(0, Sign::Buy);
    let ls = layout.dim(0, Sign::Sell);
    let fb = layout.dim(1, Sign::Buy);
    let fs = layout.dim(1, Sign::Sell);

    let mut n = vec![0.0; d * d];
    n[lb * d + lb] = 0.3;
    n[ls * d + ls] = 0.3;
    n[fb * d + fb] = 0.2;
    n[fs * d + fs] = 0.2;
    n[fb * d + lb] = 0.4;
    n[fs * d + ls] = 0.4;

    let t_max = 2_000.0;
    let cfg = MvFitConfig::default();

    // Shared decay: one class for every link.
    let shared_spec = MvSpec::from_links(d, [(fb, lb), (fs, ls)]);
    let shared_truth = MvParams::with_shared_beta(vec![1.0, 1.0, 0.5, 0.5], n.clone(), 0.5);
    let shared_events = simulate_mv(&shared_truth, &shared_spec, t_max, 11);

    // Per-link decay: each cross channel gets its own timescale.
    let per_link_spec = MvSpec::from_links(d, [(fb, lb), (fs, ls)]).per_link_decay();
    let per_link_truth = MvParams::new(
        vec![1.0, 1.0, 0.5, 0.5],
        n,
        vec![1.0; per_link_spec.n_beta_classes],
    );
    let per_link_events = simulate_mv(&per_link_truth, &per_link_spec, t_max, 11);

    group.bench_function("fit_shared_decay", |b| {
        b.iter(|| {
            fit_mv(
                black_box(&shared_events),
                t_max,
                black_box(&shared_spec),
                &cfg,
            )
        })
    });

    group.bench_function("fit_per_link_decay", |b| {
        b.iter(|| {
            fit_mv(
                black_box(&per_link_events),
                t_max,
                black_box(&per_link_spec),
                &cfg,
            )
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_likelihood_scaling,
    bench_prefilter_versus_fit,
    bench_decay_classes
);
criterion_main!(benches);
