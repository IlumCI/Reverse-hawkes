//! M1 gate: how much does observing only a fraction of the event stream
//! corrupt the estimated branching ratio?
//!
//! This is the decisive experiment for the whole project's data strategy. A
//! single venue sees only a slice of consolidated order flow, and thinning a
//! point process deletes the offspring that carry the excitation, so the
//! observable branching ratio is biased downward. Simulation is the right tool
//! here rather than real data, because it is the only setting where the true
//! `n` is known exactly.
//!
//! The sampling fractions are chosen to bracket the real options: `1.0` is a
//! complete tape, `0.024` is roughly a single small venue's share of
//! consolidated trades, and `0.01` is a pessimistic floor.
//!
//! Caveat carried into the results: this models *random* thinning. A venue's
//! view is selective rather than random, so the measured degradation is a
//! lower bound on the real thing.
//!
//! Run with:  cargo run --release --example thinning_study

use rh_core::diagnostics::moment_branching_ratio;
use rh_core::mle::{fit, FitConfig};
use rh_core::params::ExpParams;
use rh_core::simulate::{simulate, thin};

/// Sampling fractions to evaluate.
const KEEP_FRACTIONS: [f64; 6] = [1.0, 0.5, 0.25, 0.06, 0.024, 0.01];
/// True branching ratios to evaluate.
const TRUE_N: [f64; 4] = [0.3, 0.5, 0.7, 0.9];
/// Independent realisations per configuration, for dispersion estimates.
const SEEDS: u64 = 5;

/// Observation window. Combined with `TARGET_RATE` this fixes the expected
/// event count before thinning.
const T_MAX: f64 = 20_000.0;
/// Events per unit time before thinning, held constant across branching ratios
/// so that differences in the results are attributable to `n` and not to
/// sample size.
const TARGET_RATE: f64 = 10.0;
/// Kernel decay; the excitation timescale is 1/BETA.
const BETA: f64 = 1.0;

struct Row {
    n_true: f64,
    keep: f64,
    n_hat_mean: f64,
    n_hat_sd: f64,
    beta_hat_mean: f64,
    events_mean: f64,
    fits: usize,
}

fn main() {
    println!("Hawkes thinning-bias study");
    println!(
        "window {T_MAX}, pre-thinning rate {TARGET_RATE}/unit, beta {BETA}, {SEEDS} seeds per cell\n"
    );

    let mut rows: Vec<Row> = Vec::new();

    for &n_true in &TRUE_N {
        // Hold the pre-thinning event rate fixed: rate = mu / (1 - n).
        let mu = TARGET_RATE * (1.0 - n_true);
        let truth = ExpParams::new(mu, n_true, BETA);

        for &keep in &KEEP_FRACTIONS {
            let mut n_hats = Vec::new();
            let mut beta_hats = Vec::new();
            let mut counts = Vec::new();

            for seed in 0..SEEDS {
                let full = simulate(&truth, T_MAX, 1000 + seed);
                let observed = if keep >= 1.0 {
                    full
                } else {
                    thin(&full, keep, 5000 + seed)
                };
                counts.push(observed.len() as f64);

                // Relax the event floor: at aggressive thinning the surviving
                // sample is legitimately small, and refusing to fit would hide
                // exactly the degradation we are trying to measure.
                let cfg = FitConfig {
                    min_events: 50,
                    ..FitConfig::default()
                };
                if let Ok(res) = fit(&observed, T_MAX, &cfg) {
                    n_hats.push(res.params.n);
                    beta_hats.push(res.params.beta);
                }
            }

            let fits = n_hats.len();
            let (mean, sd) = mean_sd(&n_hats);
            rows.push(Row {
                n_true,
                keep,
                n_hat_mean: mean,
                n_hat_sd: sd,
                beta_hat_mean: mean_sd(&beta_hats).0,
                events_mean: mean_sd(&counts).0,
                fits,
            });
        }
    }

    print_table(&rows);
    print_summary(&rows);
    demonstrate_relative_signal_survival();
}

fn print_table(rows: &[Row]) {
    println!(
        "{:>7} {:>7} {:>9} {:>8} {:>10} {:>9} {:>10} {:>5}",
        "n_true", "keep", "n_hat", "sd", "n_hat/n", "beta_hat", "events", "fits"
    );
    println!("{}", "-".repeat(74));
    let mut last_n = f64::NAN;
    for r in rows {
        if r.n_true != last_n && !last_n.is_nan() {
            println!();
        }
        last_n = r.n_true;
        println!(
            "{:>7.2} {:>7.3} {:>9.4} {:>8.4} {:>10.3} {:>9.3} {:>10.0} {:>5}",
            r.n_true,
            r.keep,
            r.n_hat_mean,
            r.n_hat_sd,
            r.n_hat_mean / r.n_true,
            r.beta_hat_mean,
            r.events_mean,
            r.fits
        );
    }
    println!();
}

fn print_summary(rows: &[Row]) {
    println!("Retention of the branching ratio by sampling fraction");
    println!("(mean of n_hat/n_true across the tested true values)\n");
    for &keep in &KEEP_FRACTIONS {
        let ratios: Vec<f64> = rows
            .iter()
            .filter(|r| r.keep == keep && r.fits > 0)
            .map(|r| r.n_hat_mean / r.n_true)
            .collect();
        if ratios.is_empty() {
            continue;
        }
        let (m, _) = mean_sd(&ratios);
        let bar = "#".repeat((m * 40.0).round().clamp(0.0, 60.0) as usize);
        println!(
            "  keep {keep:>6.3}  retained {m:>6.1}%  {bar}",
            m = m * 100.0
        );
    }
    println!();
}

/// The practical question is not whether `n_hat` is unbiased under thinning
/// (it is not) but whether a *relative* rise in self-excitation is still
/// visible after thinning. The detector keys on deviation from a symbol's own
/// baseline, so systematic downward bias is survivable provided the ordering
/// between a quiet regime and an excited one is preserved.
fn demonstrate_relative_signal_survival() {
    println!("Does the relative signal survive thinning?");
    println!("Comparing a quiet regime (n = 0.4) against an excited one (n = 0.85),");
    println!("both observed through the same sampling fraction.\n");

    println!(
        "{:>7} {:>12} {:>12} {:>12} {:>10}",
        "keep", "n_hat quiet", "n_hat excit", "separation", "detected"
    );
    println!("{}", "-".repeat(58));

    for &keep in &KEEP_FRACTIONS {
        let mut quiet = Vec::new();
        let mut excited = Vec::new();

        for seed in 0..SEEDS {
            for (n_true, sink) in [(0.4, &mut quiet), (0.85, &mut excited)] {
                let mu = TARGET_RATE * (1.0 - n_true);
                let truth = ExpParams::new(mu, n_true, BETA);
                let full = simulate(&truth, T_MAX, 7000 + seed);
                let observed = if keep >= 1.0 {
                    full
                } else {
                    thin(&full, keep, 9000 + seed)
                };
                let cfg = FitConfig {
                    min_events: 50,
                    ..FitConfig::default()
                };
                if let Ok(res) = fit(&observed, T_MAX, &cfg) {
                    sink.push(res.params.n);
                }
            }
        }

        let (qm, qsd) = mean_sd(&quiet);
        let (em, esd) = mean_sd(&excited);
        // Separation in pooled standard deviations: how many sigma apart the
        // two regimes are through this sampling fraction.
        let pooled = ((qsd * qsd + esd * esd) / 2.0).sqrt().max(1e-9);
        let separation = (em - qm) / pooled;
        let detected = if separation > 3.0 { "yes" } else { "no" };
        println!("{keep:>7.3} {qm:>12.4} {em:>12.4} {separation:>11.1}s {detected:>10}");
    }
    println!();
}

fn mean_sd(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

#[allow(dead_code)]
fn unused_moment_reference(events: &[f64]) -> Option<f64> {
    moment_branching_ratio(events, T_MAX, 20.0).map(|e| e.n_hat)
}
