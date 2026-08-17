//! Streaming parser for IEX HIST captures of the DEEP depth-of-book feed.
//!
//! IEX publishes historical captures of its own feeds for free download, on a
//! one-day delay and covering a rolling twelve months. Unlike a sampled trade
//! API, a capture is the *complete* record of what happened on that venue, so
//! the branching ratio estimated from it is an unbiased estimate of the venue's
//! own dynamics rather than a thinned view of something larger.
//!
//! The pipeline is deliberately stream-download-parse-discard. A day of DEEP is
//! gigabytes and the archive is terabytes, but a study needs a handful of
//! securities, so filtering during the single pass means the raw capture never
//! needs to land on disk.
//!
//! ```text
//!   pcap frames  ->  UDP payloads  ->  IEX-TP segments  ->  DEEP messages
//!                                                              |
//!                                        order books  <--------+
//!                                              |
//!                                    signed buy/sell streams
//! ```
//!
//! # The inference nobody can avoid
//!
//! DEEP does not report which side initiated a trade. Its sale condition flags
//! cover intermarket sweep, extended hours, odd lot, trade-through exemption
//! and single-price cross, and nothing else. Signed streams therefore require
//! rebuilding the book and inferring initiation from the prevailing quote.
//! [`book::ClassificationStats`] reports what fraction of that rested on
//! observed quotes rather than fallback heuristics, because a stream that is
//! mostly guesswork should not be treated as though it were observed.

pub mod book;
pub mod deep;
pub mod iextp;
pub mod pcap;

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use rh_core::multivariate::MvEvents;
use rh_core::signed::{Sign, SignedLayout};

pub use book::{Bbo, BookSet, ClassificationStats, ClassifiedTrade, Method};
pub use deep::{BookSide, DeepMessage, Symbol, TradingStatus};
pub use iextp::SegmentHeader;
pub use pcap::PcapReader;

/// Nanoseconds in one second, as floating point.
const NANOS_PER_SECOND: f64 = 1e9;

#[derive(Debug, thiserror::Error)]
pub enum HistError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Pcap(#[from] pcap::PcapError),
}

/// Counts describing what a pass over a capture actually saw.
///
/// These are not decoration. A capture that yields no DEEP segments, or whose
/// messages mostly fail to decode, has been misidentified or mis-framed, and
/// the resulting event streams would be silently wrong rather than absent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineStats {
    pub udp_datagrams: u64,
    pub segments_parsed: u64,
    pub segment_errors: u64,
    pub deep_segments: u64,
    pub messages: u64,
    pub decode_errors: u64,
    pub price_level_updates: u64,
    pub trades: u64,
    pub trading_status_changes: u64,
    pub other_messages: u64,
}

impl PipelineStats {
    /// Whether the pass looks like it actually read a DEEP capture.
    pub fn looks_healthy(&self) -> bool {
        self.deep_segments > 0
            && self.messages > 0
            && self.decode_errors * 100 < self.messages.max(1)
    }
}

/// Buy and sell event times for a set of securities.
///
/// Times are kept as exact nanoseconds rather than seconds, and converted only
/// against an explicit epoch. This is not fussiness: a double holds about
/// sixteen significant digits, so seconds measured from the Unix epoch — some
/// 1.7e9 of them — resolve to roughly 240 nanoseconds. Every sub-microsecond
/// gap in the feed would be quantised away before the model ever saw it, and
/// silently. Measured from a session open the magnitude is under 10^5 seconds,
/// where a double resolves far finer than the feed itself.
#[derive(Debug, Clone)]
pub struct SignedStreams {
    pub symbols: Vec<Symbol>,
    /// Buyer-initiated trade times in nanoseconds since the Unix epoch.
    pub buy_ns: Vec<Vec<i64>>,
    /// Seller-initiated trade times in nanoseconds since the Unix epoch.
    pub sell_ns: Vec<Vec<i64>>,
}

impl SignedStreams {
    fn new(symbols: Vec<Symbol>) -> Self {
        let n = symbols.len();
        Self {
            symbols,
            buy_ns: vec![Vec::new(); n],
            sell_ns: vec![Vec::new(); n],
        }
    }

    /// Earliest event across all streams, the natural epoch when none is
    /// supplied.
    pub fn first_event_ns(&self) -> Option<i64> {
        self.buy_ns
            .iter()
            .chain(self.sell_ns.iter())
            .filter_map(|v| v.first().copied())
            .min()
    }

    /// Latest event across all streams.
    pub fn last_event_ns(&self) -> Option<i64> {
        self.buy_ns
            .iter()
            .chain(self.sell_ns.iter())
            .filter_map(|v| v.last().copied())
            .max()
    }

    /// Buyer-initiated times in seconds relative to `epoch_ns`.
    pub fn buy_seconds(&self, asset: usize, epoch_ns: i64) -> Vec<f64> {
        to_seconds(&self.buy_ns[asset], epoch_ns)
    }

    /// Seller-initiated times in seconds relative to `epoch_ns`.
    pub fn sell_seconds(&self, asset: usize, epoch_ns: i64) -> Vec<f64> {
        to_seconds(&self.sell_ns[asset], epoch_ns)
    }

    pub fn layout(&self) -> SignedLayout {
        SignedLayout::new(self.symbols.len())
    }

    /// Total events across every stream.
    pub fn len(&self) -> usize {
        self.buy_ns.iter().map(|v| v.len()).sum::<usize>()
            + self.sell_ns.iter().map(|v| v.len()).sum::<usize>()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Smallest event count across all streams.
    ///
    /// The calibration floor applies per stream, so this is what decides
    /// whether a group is usable — not the total.
    pub fn min_stream_len(&self) -> usize {
        self.buy_ns
            .iter()
            .chain(self.sell_ns.iter())
            .map(|v| v.len())
            .min()
            .unwrap_or(0)
    }

    /// Merge into the chronological form the multivariate model consumes,
    /// with times in seconds relative to `epoch_ns`.
    ///
    /// Dimensions follow [`SignedLayout`]: `2 * asset + sign`.
    pub fn to_mv_events(&self, epoch_ns: i64) -> MvEvents {
        let layout = self.layout();
        let mut per_stream: Vec<Vec<f64>> = vec![Vec::new(); layout.d()];
        for asset in 0..self.symbols.len() {
            per_stream[layout.dim(asset, Sign::Buy)] = self.buy_seconds(asset, epoch_ns);
            per_stream[layout.dim(asset, Sign::Sell)] = self.sell_seconds(asset, epoch_ns);
        }
        MvEvents::from_per_stream(&per_stream)
    }
}

/// Convert nanosecond timestamps to seconds relative to an epoch.
fn to_seconds(times_ns: &[i64], epoch_ns: i64) -> Vec<f64> {
    times_ns
        .iter()
        .map(|&t| (t - epoch_ns) as f64 / NANOS_PER_SECOND)
        .collect()
}

/// Drives a capture through decoding, book reconstruction and signing.
pub struct DeepPipeline {
    books: BookSet,
    symbols: Vec<Symbol>,
    stats: PipelineStats,
}

impl DeepPipeline {
    /// Track the given securities, in the order they will occupy in the
    /// signed layout.
    pub fn new(symbols: Vec<Symbol>) -> Self {
        Self {
            books: BookSet::with_symbols(symbols.clone()),
            symbols,
            stats: PipelineStats::default(),
        }
    }

    pub fn stats(&self) -> PipelineStats {
        self.stats
    }

    pub fn classification_stats(&self) -> ClassificationStats {
        self.books.stats()
    }

    pub fn books(&self) -> &BookSet {
        &self.books
    }

    fn index_of(&self, symbol: Symbol) -> Option<usize> {
        self.symbols.iter().position(|&s| s == symbol)
    }

    /// Consume a capture, returning signed streams for the tracked securities.
    ///
    /// Times are retained as exact nanoseconds; choosing an epoch and
    /// converting to seconds is deferred to the caller, which keeps the
    /// precision discussion on [`SignedStreams`] out of the parsing path.
    pub fn run<R: Read>(&mut self, reader: R) -> Result<SignedStreams, HistError> {
        let mut streams = SignedStreams::new(self.symbols.clone());
        let mut pcap = PcapReader::new(reader)?;

        while let Some(datagram) = pcap.next_payload()? {
            self.stats.udp_datagrams += 1;

            let segment = match iextp::parse_segment(&datagram.payload) {
                Ok(s) => s,
                Err(_) => {
                    // Not every datagram on the capture is a well-formed IEX-TP
                    // segment; count and move on rather than abandoning the file.
                    self.stats.segment_errors += 1;
                    continue;
                }
            };
            self.stats.segments_parsed += 1;
            if !segment.header.is_deep() {
                continue;
            }
            self.stats.deep_segments += 1;

            for body in &segment.messages {
                self.stats.messages += 1;
                let message = match deep::decode(body) {
                    Ok(m) => m,
                    Err(_) => {
                        self.stats.decode_errors += 1;
                        continue;
                    }
                };

                match &message {
                    DeepMessage::PriceLevelUpdate { .. } => self.stats.price_level_updates += 1,
                    DeepMessage::TradeReport { .. } => self.stats.trades += 1,
                    DeepMessage::TradingStatus { .. } => self.stats.trading_status_changes += 1,
                    DeepMessage::Other { .. } | DeepMessage::SystemEvent { .. } => {
                        self.stats.other_messages += 1
                    }
                }

                if let Some(trade) = self.books.apply(&message) {
                    let Some(side) = trade.initiator else {
                        continue;
                    };
                    let Some(asset) = self.index_of(trade.symbol) else {
                        continue;
                    };
                    match side {
                        Sign::Buy => streams.buy_ns[asset].push(trade.timestamp_ns),
                        Sign::Sell => streams.sell_ns[asset].push(trade.timestamp_ns),
                    }
                }
            }
        }

        Ok(streams)
    }
}

/// Open a capture, transparently decompressing a gzip-compressed one.
///
/// HIST files are distributed compressed, and decompressing on the fly keeps
/// the uncompressed form from ever needing disk space.
pub fn open_capture(path: &Path) -> Result<Box<dyn Read>, HistError> {
    let file = File::open(path)?;
    // A large buffer matters: the reader makes many small reads and the files
    // are measured in gigabytes.
    let buffered = BufReader::with_capacity(1 << 20, file);

    let is_gzip = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gz"))
        .unwrap_or(false);

    if is_gzip {
        Ok(Box::new(flate2::read::GzDecoder::new(buffered)))
    } else {
        Ok(Box::new(buffered))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a complete synthetic capture: pcap framing around Ethernet/IPv4/
    /// UDP around an IEX-TP segment around DEEP messages. This exercises every
    /// layer in the same arrangement a real file uses.
    fn synthetic_capture(messages: &[Vec<u8>]) -> Vec<u8> {
        let mut payload = Vec::new();
        for m in messages {
            payload.extend_from_slice(&(m.len() as u16).to_le_bytes());
            payload.extend_from_slice(m);
        }

        let mut segment = vec![0u8; iextp::SEGMENT_HEADER_LEN];
        segment[0] = 1;
        segment[2..4].copy_from_slice(&iextp::DEEP_PROTOCOL_ID.to_le_bytes());
        segment[4..8].copy_from_slice(&1u32.to_le_bytes());
        segment[12..14].copy_from_slice(&(payload.len() as u16).to_le_bytes());
        segment[14..16].copy_from_slice(&(messages.len() as u16).to_le_bytes());
        segment.extend_from_slice(&payload);

        let mut frame = Vec::new();
        frame.extend_from_slice(&[0xff; 6]);
        frame.extend_from_slice(&[0x11; 6]);
        frame.extend_from_slice(&0x0800u16.to_be_bytes());
        let mut ip = vec![0u8; 20];
        ip[0] = 0x45;
        ip[9] = 17;
        frame.extend_from_slice(&ip);
        let mut udp = vec![0u8; 8];
        udp[4..6].copy_from_slice(&((8 + segment.len()) as u16).to_be_bytes());
        frame.extend_from_slice(&udp);
        frame.extend_from_slice(&segment);

        let mut file = Vec::new();
        file.extend_from_slice(&0xa1b2_c3d4u32.to_le_bytes());
        file.extend_from_slice(&2u16.to_le_bytes());
        file.extend_from_slice(&4u16.to_le_bytes());
        file.extend_from_slice(&0i32.to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&65_535u32.to_le_bytes());
        file.extend_from_slice(&1u32.to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        file.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        file.extend_from_slice(&frame);
        file
    }

    fn price_level(
        side: u8,
        ts: i64,
        symbol: &str,
        size: u32,
        price: i64,
        complete: u8,
    ) -> Vec<u8> {
        let mut m = vec![0u8; 30];
        m[0] = side;
        m[1] = complete;
        m[2..10].copy_from_slice(&ts.to_le_bytes());
        m[10..18].copy_from_slice(
            &Symbol::parse(symbol)
                .as_str()
                .as_bytes()
                .iter()
                .chain(std::iter::repeat(&b' '))
                .take(8)
                .copied()
                .collect::<Vec<u8>>(),
        );
        m[18..22].copy_from_slice(&size.to_le_bytes());
        m[22..30].copy_from_slice(&price.to_le_bytes());
        m
    }

    fn trade_report(ts: i64, symbol: &str, size: u32, price: i64) -> Vec<u8> {
        let mut m = vec![0u8; 38];
        m[0] = 0x54;
        m[2..10].copy_from_slice(&ts.to_le_bytes());
        m[10..18].copy_from_slice(
            &Symbol::parse(symbol)
                .as_str()
                .as_bytes()
                .iter()
                .chain(std::iter::repeat(&b' '))
                .take(8)
                .copied()
                .collect::<Vec<u8>>(),
        );
        m[18..22].copy_from_slice(&size.to_le_bytes());
        m[22..30].copy_from_slice(&price.to_le_bytes());
        m[30..38].copy_from_slice(&1i64.to_le_bytes());
        m
    }

    /// End-to-end through every layer, producing signed streams.
    #[test]
    fn parses_a_capture_into_signed_streams() {
        let epoch = 1_000_000_000_000i64;
        let messages = vec![
            price_level(0x38, epoch, "AAA", 500, 990_000, 0),
            price_level(0x35, epoch, "AAA", 400, 991_000, 1),
            // At the ask: buyer initiated, one second in.
            trade_report(epoch + 1_000_000_000, "AAA", 100, 991_000),
            // At the bid: seller initiated, two seconds in.
            trade_report(epoch + 2_000_000_000, "AAA", 100, 990_000),
        ];
        let capture = synthetic_capture(&messages);

        let mut pipeline = DeepPipeline::new(vec![Symbol::parse("AAA")]);
        let streams = pipeline.run(capture.as_slice()).unwrap();

        let stats = pipeline.stats();
        assert_eq!(stats.deep_segments, 1);
        assert_eq!(stats.messages, 4);
        assert_eq!(stats.decode_errors, 0);
        assert_eq!(stats.price_level_updates, 2);
        assert_eq!(stats.trades, 2);
        assert!(stats.looks_healthy());

        assert_eq!(streams.buy_seconds(0, epoch), vec![1.0]);
        assert_eq!(streams.sell_seconds(0, epoch), vec![2.0]);
        assert_eq!(streams.len(), 2);
        assert!((pipeline.classification_stats().direct_fraction() - 1.0).abs() < 1e-12);
    }

    /// Streams must arrive in the merged, dimension-tagged form the
    /// multivariate model consumes, with the layout's dimension mapping.
    #[test]
    fn converts_to_multivariate_events() {
        let epoch = 0i64;
        let messages = vec![
            price_level(0x38, epoch, "AAA", 500, 990_000, 0),
            price_level(0x35, epoch, "AAA", 400, 991_000, 1),
            trade_report(1_000_000_000, "AAA", 100, 991_000),
            trade_report(2_000_000_000, "AAA", 100, 990_000),
        ];
        let capture = synthetic_capture(&messages);
        let mut pipeline = DeepPipeline::new(vec![Symbol::parse("AAA")]);
        let streams = pipeline.run(capture.as_slice()).unwrap();

        let events = streams.to_mv_events(epoch);
        let layout = streams.layout();
        assert_eq!(events.d, 2);
        assert_eq!(events.times, vec![1.0, 2.0]);
        assert_eq!(
            events.dims,
            vec![
                layout.dim(0, Sign::Buy) as u32,
                layout.dim(0, Sign::Sell) as u32
            ]
        );
    }

    /// The reason streams hold nanoseconds rather than seconds.
    ///
    /// A double's spacing at a magnitude of 1.7e9 seconds is about 238
    /// nanoseconds, so gaps finer than that vanish when time is measured from
    /// the Unix epoch. Measured from a session open, at a magnitude of a few
    /// thousand seconds, the spacing is around 5e-13 seconds and the same gap
    /// is exact.
    #[test]
    fn sub_microsecond_resolution_survives_a_session_relative_epoch() {
        // A realistic wall-clock instant, then 100 nanoseconds later.
        let session_open = 1_700_000_000_000_000_000i64;
        let a = session_open + 3_600_000_000_000;
        let b = a + 100;

        let streams = SignedStreams {
            symbols: vec![Symbol::parse("AAA")],
            buy_ns: vec![vec![a, b]],
            sell_ns: vec![vec![]],
        };

        let relative = streams.buy_seconds(0, session_open);
        assert!(
            relative[1] > relative[0],
            "a 100 nanosecond gap collapsed: {relative:?}"
        );
        // Tolerance sits above the double's spacing at this magnitude, which
        // is around 5e-13, and far below the 1e-7 gap being measured.
        assert!(
            (relative[1] - relative[0] - 1e-7).abs() < 1e-11,
            "gap came out as {}",
            relative[1] - relative[0]
        );

        // Against the Unix epoch the same gap is lost entirely, which is what
        // storing seconds throughout would have silently done.
        let absolute = streams.buy_seconds(0, 0);
        assert_eq!(
            absolute[0], absolute[1],
            "expected the Unix-epoch conversion to lose the gap, demonstrating \
             why nanoseconds are retained"
        );
    }

    #[test]
    fn untracked_symbols_never_reach_the_streams() {
        let epoch = 0i64;
        let messages = vec![
            price_level(0x38, 0, "BBB", 500, 990_000, 0),
            price_level(0x35, 0, "BBB", 400, 991_000, 1),
            trade_report(1_000_000_000, "BBB", 100, 991_000),
        ];
        let capture = synthetic_capture(&messages);
        let mut pipeline = DeepPipeline::new(vec![Symbol::parse("AAA")]);
        let streams = pipeline.run(capture.as_slice()).unwrap();
        let _ = epoch;
        assert!(streams.is_empty());
        // The messages were still seen and counted, just not tracked.
        assert_eq!(pipeline.stats().trades, 1);
    }

    #[test]
    fn min_stream_len_reflects_the_scarcest_stream() {
        let mut s = SignedStreams::new(vec![Symbol::parse("A"), Symbol::parse("B")]);
        s.buy_ns[0] = vec![1, 2, 3];
        s.sell_ns[0] = vec![15];
        s.buy_ns[1] = vec![2, 3];
        s.sell_ns[1] = vec![];
        assert_eq!(s.len(), 6);
        assert_eq!(s.min_stream_len(), 0, "an empty stream gates the group");
    }

    #[test]
    fn health_check_flags_a_capture_with_no_deep_content() {
        let empty = PipelineStats::default();
        assert!(!empty.looks_healthy());

        let healthy = PipelineStats {
            deep_segments: 10,
            messages: 1_000,
            decode_errors: 2,
            ..Default::default()
        };
        assert!(healthy.looks_healthy());

        let broken = PipelineStats {
            deep_segments: 10,
            messages: 1_000,
            decode_errors: 500,
            ..Default::default()
        };
        assert!(
            !broken.looks_healthy(),
            "mass decode failure must be visible"
        );
    }
}
