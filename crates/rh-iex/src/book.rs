//! Order book reconstruction and trade-side inference.
//!
//! # Why this is required rather than convenient
//!
//! The signed model needs to know which side *initiated* each trade. DEEP does
//! not say. Its sale condition flags encode intermarket sweep, extended hours,
//! odd lot, trade-through exemption and single-price cross — and nothing about
//! aggressor side. The only route to a signed stream is to rebuild the book
//! from price level updates and infer initiation from where the trade printed
//! relative to the prevailing quote.
//!
//! # Reading the quote at the right instant
//!
//! The specification is explicit that a single order-book event may move
//! several price levels atomically, disseminated as a run of updates with the
//! event flag clear, terminated by one with the flag set. The best bid and
//! offer are only accurately readable when the flag is on.
//!
//! Classification therefore uses the last *settled* quote rather than the live
//! one. This also sidesteps an ordering hazard: an aggressive order both prints
//! a trade and consumes the liquidity it hit, so classifying against a book
//! that has already absorbed the fill would compare the trade to the quote it
//! just removed.
//!
//! # Honesty about inference
//!
//! Every classification records how it was reached. The quote rule is direct
//! evidence; the tick rule is a fallback comparing against the previous trade;
//! carrying the previous side forward is close to a guess. Those are not
//! equally trustworthy, and the proportions are reported so a stream that is
//! mostly guesswork can be recognised as such rather than fed to the model as
//! though it were observed.

use std::collections::BTreeMap;
use std::collections::HashMap;

use rh_core::signed::Sign;

use crate::deep::{BookSide, DeepMessage, Symbol};

/// Best bid and offer, either side possibly absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Bbo {
    /// Best bid price in scaled units, with its aggregate size.
    pub bid: Option<(i64, u32)>,
    pub ask: Option<(i64, u32)>,
}

impl Bbo {
    /// Twice the midpoint, avoiding a division that would lose the half tick.
    fn twice_mid(&self) -> Option<i64> {
        match (self.bid, self.ask) {
            (Some((b, _)), Some((a, _))) => Some(b + a),
            _ => None,
        }
    }

    /// Spread in scaled price units, when both sides are present.
    pub fn spread(&self) -> Option<i64> {
        match (self.bid, self.ask) {
            (Some((b, _)), Some((a, _))) => Some(a - b),
            _ => None,
        }
    }

    pub fn is_two_sided(&self) -> bool {
        self.bid.is_some() && self.ask.is_some()
    }
}

/// How a trade's initiating side was determined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// The trade printed away from the midpoint, so the side is implied
    /// directly by the settled quote. Direct evidence.
    QuoteRule,
    /// The trade printed at the midpoint, so the side was inferred by
    /// comparing against the previous trade price.
    TickRule,
    /// Neither rule applied, so the previous trade's side was carried forward.
    /// Barely better than a guess.
    Carried,
    /// No basis at all; the trade is unclassified.
    Unknown,
}

impl Method {
    /// Whether the classification rests on observed quotes rather than
    /// inference from previous prints.
    pub fn is_direct(&self) -> bool {
        matches!(self, Method::QuoteRule)
    }
}

/// A trade with its inferred initiating side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassifiedTrade {
    pub timestamp_ns: i64,
    pub symbol: Symbol,
    pub size: u32,
    pub price: i64,
    /// `None` when no basis for classification existed.
    pub initiator: Option<Sign>,
    pub method: Method,
    /// Quote the classification was made against.
    pub bbo: Bbo,
}

/// A single security's displayed book, rebuilt from price level updates.
#[derive(Debug, Clone, Default)]
pub struct Book {
    bids: BTreeMap<i64, u32>,
    asks: BTreeMap<i64, u32>,
    /// Quote as of the last completed atomic transition.
    settled: Bbo,
    last_trade_price: Option<i64>,
    last_initiator: Option<Sign>,
}

impl Book {
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply a price level update. A size of zero removes the level.
    ///
    /// Returns true when this update completed an atomic transition, at which
    /// point the settled quote has been refreshed.
    pub fn apply_price_level(
        &mut self,
        side: BookSide,
        price: i64,
        size: u32,
        complete: bool,
    ) -> bool {
        let levels = match side {
            BookSide::Buy => &mut self.bids,
            BookSide::Sell => &mut self.asks,
        };
        if size == 0 {
            levels.remove(&price);
        } else {
            levels.insert(price, size);
        }

        if complete {
            self.settled = self.live_bbo();
        }
        complete
    }

    /// Quote implied by the current levels, including mid-transition states.
    pub fn live_bbo(&self) -> Bbo {
        Bbo {
            bid: self.bids.iter().next_back().map(|(&p, &s)| (p, s)),
            ask: self.asks.iter().next().map(|(&p, &s)| (p, s)),
        }
    }

    /// Quote as of the last completed transition, which is the one safe to
    /// read.
    pub fn settled_bbo(&self) -> Bbo {
        self.settled
    }

    pub fn depth(&self) -> (usize, usize) {
        (self.bids.len(), self.asks.len())
    }

    /// Infer which side initiated a trade.
    fn classify(
        &mut self,
        timestamp_ns: i64,
        symbol: Symbol,
        size: u32,
        price: i64,
    ) -> ClassifiedTrade {
        let bbo = self.settled;

        // Quote rule, on doubled values so a half-tick midpoint stays exact.
        let (initiator, method) = match bbo.twice_mid() {
            Some(twice_mid) if price * 2 > twice_mid => (Some(Sign::Buy), Method::QuoteRule),
            Some(twice_mid) if price * 2 < twice_mid => (Some(Sign::Sell), Method::QuoteRule),
            // Exactly at the midpoint, or a one-sided book: fall back to
            // comparing against the previous print.
            _ => match self.last_trade_price {
                Some(prev) if price > prev => (Some(Sign::Buy), Method::TickRule),
                Some(prev) if price < prev => (Some(Sign::Sell), Method::TickRule),
                Some(_) => (self.last_initiator, Method::Carried),
                None => (None, Method::Unknown),
            },
        };

        self.last_trade_price = Some(price);
        if initiator.is_some() {
            self.last_initiator = initiator;
        }

        ClassifiedTrade {
            timestamp_ns,
            symbol,
            size,
            price,
            initiator,
            method,
            bbo,
        }
    }
}

/// Counts of how trades were classified, so the quality of a signed stream can
/// be judged rather than assumed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClassificationStats {
    pub quote_rule: u64,
    pub tick_rule: u64,
    pub carried: u64,
    pub unknown: u64,
}

impl ClassificationStats {
    pub fn total(&self) -> u64 {
        self.quote_rule + self.tick_rule + self.carried + self.unknown
    }

    /// Fraction resting on observed quotes rather than inference.
    ///
    /// A low value means the signed streams are largely guesswork and any
    /// asymmetry measured from them should be treated with suspicion.
    pub fn direct_fraction(&self) -> f64 {
        let total = self.total();
        if total == 0 {
            return 0.0;
        }
        self.quote_rule as f64 / total as f64
    }

    fn record(&mut self, method: Method) {
        match method {
            Method::QuoteRule => self.quote_rule += 1,
            Method::TickRule => self.tick_rule += 1,
            Method::Carried => self.carried += 1,
            Method::Unknown => self.unknown += 1,
        }
    }
}

/// Books for every tracked security, driven by a DEEP message stream.
#[derive(Debug, Default)]
pub struct BookSet {
    books: HashMap<Symbol, Book>,
    /// When non-empty, only these securities are tracked.
    filter: Option<Vec<Symbol>>,
    stats: ClassificationStats,
    halted: HashMap<Symbol, bool>,
}

impl BookSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Track only the given securities.
    ///
    /// This is the main economy of the pipeline: a day of DEEP covers every
    /// NMS symbol, while a study needs a handful, so filtering at parse time
    /// discards almost everything before it costs anything.
    pub fn with_symbols(symbols: impl IntoIterator<Item = Symbol>) -> Self {
        Self {
            filter: Some(symbols.into_iter().collect()),
            ..Default::default()
        }
    }

    fn tracks(&self, symbol: Symbol) -> bool {
        match &self.filter {
            None => true,
            Some(list) => list.contains(&symbol),
        }
    }

    pub fn stats(&self) -> ClassificationStats {
        self.stats
    }

    pub fn book(&self, symbol: Symbol) -> Option<&Book> {
        self.books.get(&symbol)
    }

    /// Whether the security is currently halted or paused.
    pub fn is_halted(&self, symbol: Symbol) -> bool {
        self.halted.get(&symbol).copied().unwrap_or(false)
    }

    /// Feed one decoded message.
    ///
    /// Returns a classified trade when the message was a trade report for a
    /// tracked security.
    pub fn apply(&mut self, message: &DeepMessage) -> Option<ClassifiedTrade> {
        match message {
            DeepMessage::PriceLevelUpdate {
                side,
                event_complete,
                symbol,
                size,
                price,
                ..
            } => {
                if !self.tracks(*symbol) {
                    return None;
                }
                self.books.entry(*symbol).or_default().apply_price_level(
                    *side,
                    *price,
                    *size,
                    *event_complete,
                );
                None
            }

            DeepMessage::TradeReport {
                timestamp_ns,
                symbol,
                size,
                price,
                ..
            } => {
                if !self.tracks(*symbol) {
                    return None;
                }
                let trade = self.books.entry(*symbol).or_default().classify(
                    *timestamp_ns,
                    *symbol,
                    *size,
                    *price,
                );
                self.stats.record(trade.method);
                Some(trade)
            }

            DeepMessage::TradingStatus { status, symbol, .. } => {
                if self.tracks(*symbol) {
                    self.halted.insert(*symbol, status.is_suspended());
                }
                None
            }

            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deep::TradingStatus;

    fn plu(side: BookSide, price: i64, size: u32, complete: bool) -> DeepMessage {
        DeepMessage::PriceLevelUpdate {
            side,
            event_complete: complete,
            timestamp_ns: 1_000,
            symbol: Symbol::parse("TEST"),
            size,
            price,
        }
    }

    fn trade(price: i64, timestamp_ns: i64) -> DeepMessage {
        DeepMessage::TradeReport {
            sale_condition: 0,
            timestamp_ns,
            symbol: Symbol::parse("TEST"),
            size: 100,
            price,
            trade_id: 1,
        }
    }

    /// A two-sided book at 99.00 / 99.10.
    fn seeded_books() -> BookSet {
        let mut books = BookSet::new();
        books.apply(&plu(BookSide::Buy, 990_000, 500, false));
        books.apply(&plu(BookSide::Sell, 991_000, 400, true));
        books
    }

    #[test]
    fn builds_a_two_sided_book() {
        let books = seeded_books();
        let bbo = books.book(Symbol::parse("TEST")).unwrap().settled_bbo();
        assert_eq!(bbo.bid, Some((990_000, 500)));
        assert_eq!(bbo.ask, Some((991_000, 400)));
        assert_eq!(bbo.spread(), Some(1_000));
        assert!(bbo.is_two_sided());
    }

    #[test]
    fn a_zero_size_update_removes_the_level() {
        let mut books = seeded_books();
        books.apply(&plu(BookSide::Sell, 991_000, 0, true));
        let book = books.book(Symbol::parse("TEST")).unwrap();
        assert_eq!(book.settled_bbo().ask, None);
        assert_eq!(book.depth(), (1, 0));
    }

    #[test]
    fn best_prices_are_the_inside_of_each_side() {
        let mut books = BookSet::new();
        books.apply(&plu(BookSide::Buy, 980_000, 100, false));
        books.apply(&plu(BookSide::Buy, 990_000, 200, false));
        books.apply(&plu(BookSide::Buy, 985_000, 300, false));
        books.apply(&plu(BookSide::Sell, 995_000, 100, false));
        books.apply(&plu(BookSide::Sell, 991_000, 200, true));

        let bbo = books.book(Symbol::parse("TEST")).unwrap().settled_bbo();
        assert_eq!(bbo.bid, Some((990_000, 200)), "highest bid wins");
        assert_eq!(bbo.ask, Some((991_000, 200)), "lowest ask wins");
    }

    /// The core inference: a trade at the ask is buyer-initiated, one at the
    /// bid is seller-initiated. Getting this backwards would invert every
    /// signed stream in the project.
    #[test]
    fn quote_rule_assigns_the_initiating_side() {
        let mut books = seeded_books();

        let at_ask = books.apply(&trade(991_000, 2_000)).unwrap();
        assert_eq!(at_ask.initiator, Some(Sign::Buy));
        assert_eq!(at_ask.method, Method::QuoteRule);

        let at_bid = books.apply(&trade(990_000, 3_000)).unwrap();
        assert_eq!(at_bid.initiator, Some(Sign::Sell));
        assert_eq!(at_bid.method, Method::QuoteRule);
    }

    /// A midpoint print carries no directional information in the quote, so
    /// the fallback must engage and say so.
    #[test]
    fn midpoint_prints_fall_back_to_the_tick_rule() {
        let mut books = seeded_books();
        // Establish a previous print below the midpoint.
        books.apply(&trade(990_000, 1_500));

        let mid = books.apply(&trade(990_500, 2_000)).unwrap();
        assert_eq!(mid.method, Method::TickRule);
        assert_eq!(
            mid.initiator,
            Some(Sign::Buy),
            "price rose from the previous print"
        );
    }

    #[test]
    fn a_repeated_midpoint_print_carries_the_previous_side() {
        let mut books = seeded_books();
        books.apply(&trade(990_000, 1_000));
        books.apply(&trade(990_500, 2_000)); // tick rule -> Buy
        let repeated = books.apply(&trade(990_500, 3_000)).unwrap();
        assert_eq!(repeated.method, Method::Carried);
        assert_eq!(repeated.initiator, Some(Sign::Buy));
    }

    #[test]
    fn the_first_trade_without_a_quote_is_unclassified() {
        let mut books = BookSet::new();
        let first = books.apply(&trade(990_000, 1_000)).unwrap();
        assert_eq!(first.method, Method::Unknown);
        assert_eq!(first.initiator, None);
    }

    /// Classification must use the settled quote, not one caught mid
    /// transition. Reading a half-updated book would compare a trade against a
    /// quote that never simultaneously existed.
    #[test]
    fn classification_uses_the_settled_quote_not_a_transitional_one() {
        let mut books = seeded_books();
        // Begin an atomic transition that widens the book, without completing.
        books.apply(&plu(BookSide::Sell, 991_000, 0, false));
        books.apply(&plu(BookSide::Sell, 999_000, 100, false));

        let book = books.book(Symbol::parse("TEST")).unwrap();
        assert_eq!(
            book.settled_bbo().ask,
            Some((991_000, 400)),
            "settled quote must not move mid-transition"
        );
        assert_eq!(
            book.live_bbo().ask,
            Some((999_000, 100)),
            "live view does reflect the in-flight change"
        );

        // A trade at the old ask is still buyer-initiated against the settled
        // quote, which is the economically correct reading.
        let t = books.apply(&trade(991_000, 4_000)).unwrap();
        assert_eq!(t.initiator, Some(Sign::Buy));
        assert_eq!(t.method, Method::QuoteRule);
    }

    #[test]
    fn completing_a_transition_refreshes_the_settled_quote() {
        let mut books = seeded_books();
        books.apply(&plu(BookSide::Sell, 991_000, 0, false));
        books.apply(&plu(BookSide::Sell, 999_000, 100, true));
        let bbo = books.book(Symbol::parse("TEST")).unwrap().settled_bbo();
        assert_eq!(bbo.ask, Some((999_000, 100)));
    }

    #[test]
    fn statistics_expose_how_much_is_inference() {
        let mut books = seeded_books();
        books.apply(&trade(991_000, 1_000)); // quote rule
        books.apply(&trade(990_000, 2_000)); // quote rule
        books.apply(&trade(990_500, 3_000)); // tick rule
        books.apply(&trade(990_500, 4_000)); // carried

        let stats = books.stats();
        assert_eq!(stats.quote_rule, 2);
        assert_eq!(stats.tick_rule, 1);
        assert_eq!(stats.carried, 1);
        assert_eq!(stats.total(), 4);
        assert!((stats.direct_fraction() - 0.5).abs() < 1e-12);
    }

    /// Symbol filtering is what keeps a full-market feed affordable.
    #[test]
    fn untracked_symbols_are_ignored_entirely() {
        let mut books = BookSet::with_symbols([Symbol::parse("KEEP")]);
        books.apply(&DeepMessage::PriceLevelUpdate {
            side: BookSide::Buy,
            event_complete: true,
            timestamp_ns: 1,
            symbol: Symbol::parse("DROP"),
            size: 100,
            price: 990_000,
        });
        assert!(books.book(Symbol::parse("DROP")).is_none());

        let ignored = books.apply(&DeepMessage::TradeReport {
            sale_condition: 0,
            timestamp_ns: 2,
            symbol: Symbol::parse("DROP"),
            size: 100,
            price: 990_000,
            trade_id: 1,
        });
        assert!(ignored.is_none());
        assert_eq!(books.stats().total(), 0);
    }

    /// Halt transitions are the ground-truth cascade labels, so they have to
    /// survive the pipeline.
    #[test]
    fn tracks_halt_state_from_trading_status_messages() {
        let mut books = BookSet::new();
        let symbol = Symbol::parse("TEST");
        assert!(!books.is_halted(symbol));

        books.apply(&DeepMessage::TradingStatus {
            status: TradingStatus::Halted,
            timestamp_ns: 1,
            symbol,
            reason: *b"T1  ",
        });
        assert!(books.is_halted(symbol));

        books.apply(&DeepMessage::TradingStatus {
            status: TradingStatus::Trading,
            timestamp_ns: 2,
            symbol,
            reason: *b"    ",
        });
        assert!(!books.is_halted(symbol));
    }
}
