//! Core Hawkes machinery for buy-side cascade detection.
//!
//! The model throughout is the univariate exponential-kernel Hawkes process
//!
//! ```text
//! lambda(t) = mu + n*beta * sum_{t_i < t} exp(-beta * (t - t_i))
//! ```
//!
//! parameterised by the branching ratio `n` rather than the kernel amplitude,
//! because `n` is the quantity cascade detection actually reads.
//!
//! # Interpreting `n`
//!
//! For a stationary process with constant background intensity, `n` equals the
//! fraction of events that were triggered endogenously rather than arriving
//! from outside the system. `n -> 1` is the critical point, where activity
//! becomes self-sustaining without external input.
//!
//! Two caveats govern how this crate should be used, both of them load-bearing
//! rather than academic:
//!
//! - **Absolute values of `n` are model-dependent.** Estimates under
//!   exponential and power-law kernels disagree substantially in the
//!   literature, so downstream detection should key on deviation from a
//!   symbol's own baseline rather than on an absolute threshold.
//! - **Non-stationarity inflates `n`.** Calibrating on a Poisson process whose
//!   rate shifts between regimes yields an apparent branching ratio near 1
//!   when the true value is 0. Since a cascade is itself an activity ramp,
//!   this is the dominant false-positive mode for this project, and any
//!   detection must be checked against the regime-shift null before it is
//!   believed.

pub mod diagnostics;
pub mod dither;
pub mod likelihood;
pub mod mle;
pub mod multivariate;
pub mod nulls;
pub mod optimize;
pub mod params;
pub mod seasonality;
pub mod signed;
pub mod simulate;
pub mod validate;

pub use multivariate::{
    fit_mv, simulate_mv, MvEvents, MvFitConfig, MvFitError, MvFitResult, MvParams, MvSpec,
};
pub use signed::{
    discover_spec, dominant_asset, out_degree, quadrants, star_spec, DecayGranularity, LinkStat,
    Quadrants, Sign, SignedLayout,
};

pub use diagnostics::{
    goodness_of_fit, ks_uniform, moment_branching_ratio, GoodnessOfFit, KsTest, MomentEstimate,
};
pub use dither::{
    bootstrap_branching_ratio, dither_timestamps, BootstrapConfig, BootstrapError, BootstrapSummary,
};
pub use likelihood::{compensator_at_events, log_likelihood, log_likelihood_and_grad};
pub use mle::{fit, FitConfig, FitError, FitResult};
pub use nulls::{run_null_battery, NullBattery, NullConfig, NullError, NullOutcome};
pub use params::{ExpParams, N_MAX};
pub use seasonality::{to_business_time, IntradayProfile};
pub use simulate::{simulate, simulate_poisson, simulate_regime_shift_poisson, thin};
pub use validate::{validate_events, validate_window, EventError};
