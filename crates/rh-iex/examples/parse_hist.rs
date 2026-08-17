//! Parse an IEX HIST capture and report what it contains.
//!
//! This is the tool to point at a file downloaded from IEX. It answers three
//! questions in one pass:
//!
//! 1. Did the capture decode at all? A file that yields no DEEP segments has
//!    been misidentified, and the resulting streams would be empty rather than
//!    obviously wrong.
//! 2. How much of the signing rests on observed quotes rather than fallback
//!    inference, since DEEP carries no aggressor side.
//! 3. The liquidity census: how many rolling windows clear the events-per-
//!    window floor that calibration requires. This is what decides whether a
//!    security is usable at all.
//!
//! ```text
//! cargo run --release -p rh-iex --example parse_hist -- <capture.pcap[.gz]> AAPL,MSFT
//! ```

use std::path::Path;

use rh_iex::{open_capture, DeepPipeline, Symbol};

/// Rolling window used for the census, in seconds.
const WINDOW_SECONDS: f64 = 600.0;
/// Events a window needs before its branching ratio is worth calibrating.
const EVENTS_PER_WINDOW_FLOOR: usize = 100;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!(
            "usage: parse_hist <capture.pcap[.gz]> [SYMBOL,SYMBOL,...]\n\n\
             Downloads are available from IEX at \
             https://iextrading.com/trading/market-data/ after accepting their \
             Historical Data Terms of Use."
        );
        std::process::exit(2);
    };
    let symbols: Vec<Symbol> = args
        .next()
        .map(|s| s.split(',').map(Symbol::parse).collect())
        .unwrap_or_default();

    if symbols.is_empty() {
        eprintln!("no symbols given; nothing would be tracked");
        std::process::exit(2);
    }

    let reader = match open_capture(Path::new(&path)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("could not open {path}: {e}");
            std::process::exit(1);
        }
    };

    println!("reading {path}");
    println!(
        "tracking {}\n",
        symbols
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );

    let mut pipeline = DeepPipeline::new(symbols.clone());
    let streams = match pipeline.run(reader) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("parse failed: {e}");
            std::process::exit(1);
        }
    };

    let stats = pipeline.stats();
    println!("capture contents");
    println!("  udp datagrams        {}", stats.udp_datagrams);
    println!("  iex-tp segments      {}", stats.segments_parsed);
    println!("  non-segment payloads {}", stats.segment_errors);
    println!("  deep segments        {}", stats.deep_segments);
    println!("  deep messages        {}", stats.messages);
    println!("  decode errors        {}", stats.decode_errors);
    println!("  price level updates  {}", stats.price_level_updates);
    println!("  trade reports        {}", stats.trades);
    println!("  status changes       {}", stats.trading_status_changes);
    println!(
        "  health               {}",
        if stats.looks_healthy() {
            "ok"
        } else {
            "SUSPECT: this does not look like a decoded DEEP capture"
        }
    );

    let classification = pipeline.classification_stats();
    println!("\ntrade side inference");
    println!("  quote rule (direct)  {}", classification.quote_rule);
    println!("  tick rule            {}", classification.tick_rule);
    println!("  carried forward      {}", classification.carried);
    println!("  unclassified         {}", classification.unknown);
    println!(
        "  direct fraction      {:.1}%{}",
        classification.direct_fraction() * 100.0,
        if classification.direct_fraction() < 0.8 && classification.total() > 0 {
            "   <- much of the signing is inference, treat asymmetries with caution"
        } else {
            ""
        }
    );

    let Some(first) = streams.first_event_ns() else {
        println!("\nno classified trades for the tracked symbols");
        return;
    };
    let last = streams.last_event_ns().unwrap_or(first);
    let span_seconds = (last - first) as f64 / 1e9;

    println!("\nsigned streams (span {:.0} s)", span_seconds);
    println!(
        "{:>10} {:>10} {:>10} {:>12} {:>14}",
        "symbol", "buys", "sells", "windows", "usable windows"
    );
    println!("{}", "-".repeat(60));

    for (asset, symbol) in streams.symbols.iter().enumerate() {
        let buys = streams.buy_seconds(asset, first);
        let sells = streams.sell_seconds(asset, first);
        let (windows, usable) = census(&buys, &sells, span_seconds);
        println!(
            "{:>10} {:>10} {:>10} {:>12} {:>13}{}",
            symbol.to_string(),
            buys.len(),
            sells.len(),
            windows,
            usable,
            if usable == 0 { "  <- unusable" } else { "" }
        );
    }

    println!(
        "\nA window is usable when each signed stream carries at least {} events \
         in {:.0} seconds.",
        EVENTS_PER_WINDOW_FLOOR, WINDOW_SECONDS
    );
}

/// Count rolling windows, and how many clear the per-stream event floor.
///
/// The floor applies to each signed stream separately, because calibration
/// needs both sides. A security with plenty of buys and almost no sells is not
/// usable however large its total.
fn census(buys: &[f64], sells: &[f64], span_seconds: f64) -> (usize, usize) {
    if span_seconds <= 0.0 {
        return (0, 0);
    }
    let windows = (span_seconds / WINDOW_SECONDS).floor() as usize;
    let mut usable = 0;

    for w in 0..windows {
        let start = w as f64 * WINDOW_SECONDS;
        let end = start + WINDOW_SECONDS;
        let in_window = |times: &[f64]| times.iter().filter(|&&t| t >= start && t < end).count();
        if in_window(buys) >= EVENTS_PER_WINDOW_FLOOR && in_window(sells) >= EVENTS_PER_WINDOW_FLOOR
        {
            usable += 1;
        }
    }
    (windows, usable)
}
