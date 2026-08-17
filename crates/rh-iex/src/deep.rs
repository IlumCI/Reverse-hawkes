//! DEEP message decoding, at the offsets given by the IEX DEEP specification.
//!
//! Field layouts are taken verbatim from the specification and asserted in
//! tests against the worked hex examples the specification itself publishes.
//! Those examples are the closest thing to ground truth available without a
//! real capture, and they catch the whole class of off-by-one offset errors
//! that would otherwise decode plausible-looking nonsense.
//!
//! # Two conventions worth stating
//!
//! **Prices** are fixed point with four implied decimal places, so `990500`
//! means `$99.05`. They are decoded to a scaled integer and converted only at
//! the edge, because binary floating point cannot represent tick sizes exactly.
//!
//! **Timestamps** are signed nanoseconds since the Unix epoch. The
//! specification's own worked examples are inconsistent about whether the
//! human-readable time beside them is UTC or Eastern: the price-level example
//! decodes to the stated time in Eastern, while the system-event and
//! security-event examples decode to the stated time in UTC. The binary
//! encoding is unambiguous, so this decoder handles epoch nanoseconds only and
//! leaves session boundaries to the caller. Do not "correct" a passing test
//! against the specification's prose.

/// Implied decimal places in a DEEP price field.
pub const PRICE_SCALE: i64 = 10_000;

/// Length of the fixed-width symbol field.
pub const SYMBOL_LEN: usize = 8;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum DeepError {
    #[error("message is empty")]
    Empty,
    #[error("message type {message_type:#04x} declares {expected} bytes but {got} were present")]
    WrongLength {
        message_type: u8,
        expected: usize,
        got: usize,
    },
}

/// Side of the order book a price level update applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BookSide {
    Buy,
    Sell,
}

/// A fixed-width IEX symbol, space padded in the wire format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Symbol([u8; SYMBOL_LEN]);

impl Symbol {
    pub fn from_bytes(raw: &[u8]) -> Self {
        let mut buf = [b' '; SYMBOL_LEN];
        let n = raw.len().min(SYMBOL_LEN);
        buf[..n].copy_from_slice(&raw[..n]);
        Self(buf)
    }

    /// Parse a human-written ticker into wire form, for filtering.
    pub fn parse(ticker: &str) -> Self {
        Self::from_bytes(ticker.as_bytes())
    }

    /// Ticker with the padding removed.
    pub fn as_str(&self) -> &str {
        let end = self
            .0
            .iter()
            .rposition(|&b| b != b' ')
            .map(|i| i + 1)
            .unwrap_or(0);
        std::str::from_utf8(&self.0[..end]).unwrap_or("")
    }
}

impl std::fmt::Display for Symbol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Trading status of a security, which is where halt labels come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TradingStatus {
    /// Halted across all US equity markets.
    Halted,
    /// Halt released into an order acceptance period (IEX-listed only).
    OrderAcceptancePeriod,
    /// Paused and order acceptance period (IEX-listed only).
    Paused,
    /// Trading normally on IEX.
    Trading,
    Unknown(u8),
}

impl TradingStatus {
    fn from_byte(b: u8) -> Self {
        match b {
            b'H' => Self::Halted,
            b'O' => Self::OrderAcceptancePeriod,
            b'P' => Self::Paused,
            b'T' => Self::Trading,
            other => Self::Unknown(other),
        }
    }

    /// Whether trading is currently suspended.
    ///
    /// A limit-up halt is close to definitional evidence of a buy cascade, so
    /// these transitions are the ground-truth labels the validation protocol
    /// keys on.
    pub fn is_suspended(&self) -> bool {
        matches!(self, Self::Halted | Self::Paused)
    }
}

/// A decoded DEEP message.
///
/// Only the message types this project consumes are given structure; the rest
/// are preserved as `Other` so the stream stays complete and callers can see
/// what was skipped rather than having it silently vanish.
#[derive(Debug, Clone, PartialEq)]
pub enum DeepMessage {
    /// Market-wide or feed-wide event, such as start and end of system hours.
    SystemEvent { event: u8, timestamp_ns: i64 },
    /// A displayed price level was added, changed or removed. A size of zero
    /// means the level was removed.
    PriceLevelUpdate {
        side: BookSide,
        /// When set, the order book has finished an atomic transition and the
        /// best bid and offer can be read consistently. Updates arrive as a run
        /// of flag-clear messages terminated by a flag-set one.
        event_complete: bool,
        timestamp_ns: i64,
        symbol: Symbol,
        size: u32,
        /// Price in units of 1/10000 of a currency unit.
        price: i64,
    },
    /// An order on the IEX book was executed, in whole or in part.
    ///
    /// Note the sale condition flags carry no aggressor side: they encode only
    /// intermarket sweep, extended hours, odd lot, trade-through exempt and
    /// single-price cross. Buyer or seller initiation must therefore be
    /// inferred from book state, which is what [`crate::book`] does.
    TradeReport {
        sale_condition: u8,
        timestamp_ns: i64,
        symbol: Symbol,
        size: u32,
        price: i64,
        trade_id: i64,
    },
    /// Trading status change for a security.
    TradingStatus {
        status: TradingStatus,
        timestamp_ns: i64,
        symbol: Symbol,
        /// Four-character reason code, space padded.
        reason: [u8; 4],
    },
    /// A message type this project does not consume.
    Other { message_type: u8, len: usize },
}

impl DeepMessage {
    /// Event timestamp, where the message carries one.
    pub fn timestamp_ns(&self) -> Option<i64> {
        match self {
            Self::SystemEvent { timestamp_ns, .. }
            | Self::PriceLevelUpdate { timestamp_ns, .. }
            | Self::TradeReport { timestamp_ns, .. }
            | Self::TradingStatus { timestamp_ns, .. } => Some(*timestamp_ns),
            Self::Other { .. } => None,
        }
    }

    /// Security the message concerns, where it concerns one.
    pub fn symbol(&self) -> Option<Symbol> {
        match self {
            Self::PriceLevelUpdate { symbol, .. }
            | Self::TradeReport { symbol, .. }
            | Self::TradingStatus { symbol, .. } => Some(*symbol),
            _ => None,
        }
    }
}

// Message type codes from the specification.
const MSG_SYSTEM_EVENT: u8 = 0x53; // 'S'
const MSG_TRADING_STATUS: u8 = 0x48; // 'H'
const MSG_PRICE_LEVEL_BUY: u8 = 0x38; // '8'
const MSG_PRICE_LEVEL_SELL: u8 = 0x35; // '5'
const MSG_TRADE_REPORT: u8 = 0x54; // 'T'

const LEN_SYSTEM_EVENT: usize = 10;
const LEN_TRADING_STATUS: usize = 22;
const LEN_PRICE_LEVEL_UPDATE: usize = 30;
const LEN_TRADE_REPORT: usize = 38;

fn le_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn le_i64(b: &[u8], at: usize) -> i64 {
    i64::from_le_bytes([
        b[at],
        b[at + 1],
        b[at + 2],
        b[at + 3],
        b[at + 4],
        b[at + 5],
        b[at + 6],
        b[at + 7],
    ])
}

fn require(message_type: u8, body: &[u8], expected: usize) -> Result<(), DeepError> {
    if body.len() < expected {
        return Err(DeepError::WrongLength {
            message_type,
            expected,
            got: body.len(),
        });
    }
    Ok(())
}

/// Decode one DEEP message body.
pub fn decode(body: &[u8]) -> Result<DeepMessage, DeepError> {
    let message_type = *body.first().ok_or(DeepError::Empty)?;

    match message_type {
        MSG_SYSTEM_EVENT => {
            require(message_type, body, LEN_SYSTEM_EVENT)?;
            Ok(DeepMessage::SystemEvent {
                event: body[1],
                timestamp_ns: le_i64(body, 2),
            })
        }

        MSG_PRICE_LEVEL_BUY | MSG_PRICE_LEVEL_SELL => {
            require(message_type, body, LEN_PRICE_LEVEL_UPDATE)?;
            Ok(DeepMessage::PriceLevelUpdate {
                side: if message_type == MSG_PRICE_LEVEL_BUY {
                    BookSide::Buy
                } else {
                    BookSide::Sell
                },
                event_complete: body[1] & 0x1 != 0,
                timestamp_ns: le_i64(body, 2),
                symbol: Symbol::from_bytes(&body[10..18]),
                size: le_u32(body, 18),
                price: le_i64(body, 22),
            })
        }

        MSG_TRADE_REPORT => {
            require(message_type, body, LEN_TRADE_REPORT)?;
            Ok(DeepMessage::TradeReport {
                sale_condition: body[1],
                timestamp_ns: le_i64(body, 2),
                symbol: Symbol::from_bytes(&body[10..18]),
                size: le_u32(body, 18),
                price: le_i64(body, 22),
                trade_id: le_i64(body, 30),
            })
        }

        MSG_TRADING_STATUS => {
            require(message_type, body, LEN_TRADING_STATUS)?;
            let mut reason = [b' '; 4];
            reason.copy_from_slice(&body[18..22]);
            Ok(DeepMessage::TradingStatus {
                status: TradingStatus::from_byte(body[1]),
                timestamp_ns: le_i64(body, 2),
                symbol: Symbol::from_bytes(&body[10..18]),
                reason,
            })
        }

        other => Ok(DeepMessage::Other {
            message_type: other,
            len: body.len(),
        }),
    }
}

/// Convert a scaled DEEP price to a floating-point currency amount.
///
/// Use only at the edge, for display or for ratios where exactness does not
/// matter. Comparisons between prices should stay on the scaled integers.
pub fn price_to_f64(scaled: i64) -> f64 {
    scaled as f64 / PRICE_SCALE as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let cleaned: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        (0..cleaned.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&cleaned[i..i + 2], 16).unwrap())
            .collect()
    }

    /// Verbatim from the specification's Price Level Update example:
    /// 9,700 shares of ZIEXT at $99.05, buy side, event processing complete.
    #[test]
    fn decodes_the_specification_price_level_example() {
        let body = hex("38 01 ac63c02096866d14 5a49455854202020 e4250000 241d0f0000000000");
        assert_eq!(body.len(), LEN_PRICE_LEVEL_UPDATE);

        match decode(&body).unwrap() {
            DeepMessage::PriceLevelUpdate {
                side,
                event_complete,
                timestamp_ns,
                symbol,
                size,
                price,
            } => {
                assert_eq!(side, BookSide::Buy);
                assert!(event_complete);
                assert_eq!(timestamp_ns, 1_471_980_632_572_715_948);
                assert_eq!(symbol.as_str(), "ZIEXT");
                assert_eq!(size, 9_700);
                assert_eq!(price, 990_500);
                assert!((price_to_f64(price) - 99.05).abs() < 1e-9);
            }
            other => panic!("expected a price level update, got {other:?}"),
        }
    }

    /// The sell-side variant differs only in its type byte, and confusing the
    /// two would invert every signed stream the model consumes.
    #[test]
    fn distinguishes_the_sell_side_type_byte() {
        let body = hex("35 00 ac63c02096866d14 5a49455854202020 e4250000 241d0f0000000000");
        match decode(&body).unwrap() {
            DeepMessage::PriceLevelUpdate {
                side,
                event_complete,
                ..
            } => {
                assert_eq!(side, BookSide::Sell);
                assert!(!event_complete, "event flag clear means mid-transition");
            }
            other => panic!("expected a price level update, got {other:?}"),
        }
    }

    /// Verbatim from the specification's System Event example.
    #[test]
    fn decodes_the_specification_system_event_example() {
        let body = hex("53 45 00a09997e93db614");
        assert_eq!(body.len(), LEN_SYSTEM_EVENT);
        assert_eq!(
            decode(&body).unwrap(),
            DeepMessage::SystemEvent {
                event: b'E', // End of System Hours
                timestamp_ns: 1_492_448_400_000_000_000,
            }
        );
    }

    /// Verbatim from the specification's Trading Status example: ZIEXT halted
    /// with reason T1, news pending.
    #[test]
    fn decodes_the_specification_trading_status_example() {
        let body = hex("48 48 ac63c02096866d14 5a49455854202020 54312020");
        assert_eq!(body.len(), LEN_TRADING_STATUS);

        match decode(&body).unwrap() {
            DeepMessage::TradingStatus {
                status,
                timestamp_ns,
                symbol,
                reason,
            } => {
                assert_eq!(status, TradingStatus::Halted);
                assert!(status.is_suspended());
                assert_eq!(timestamp_ns, 1_471_980_632_572_715_948);
                assert_eq!(symbol.as_str(), "ZIEXT");
                assert_eq!(&reason, b"T1  ");
            }
            other => panic!("expected a trading status, got {other:?}"),
        }
    }

    #[test]
    fn decodes_a_trade_report() {
        // Built from the field table: ZIEXT, 100 shares at $99.05, trade id 1.
        let body = hex(
            "54 00 ac63c02096866d14 5a49455854202020 64000000 241d0f0000000000 0100000000000000",
        );
        assert_eq!(body.len(), LEN_TRADE_REPORT);

        match decode(&body).unwrap() {
            DeepMessage::TradeReport {
                symbol,
                size,
                price,
                trade_id,
                sale_condition,
                ..
            } => {
                assert_eq!(symbol.as_str(), "ZIEXT");
                assert_eq!(size, 100);
                assert_eq!(price, 990_500);
                assert_eq!(trade_id, 1);
                assert_eq!(sale_condition, 0);
            }
            other => panic!("expected a trade report, got {other:?}"),
        }
    }

    #[test]
    fn unknown_message_types_are_preserved_not_dropped() {
        let body = hex("44 00 ac63c02096866d14"); // Security Directory
        assert_eq!(
            decode(&body).unwrap(),
            DeepMessage::Other {
                message_type: 0x44,
                len: 10
            }
        );
    }

    /// A short body must be reported rather than read out of bounds.
    #[test]
    fn rejects_a_truncated_message() {
        let body = hex("38 01 ac63c02096866d14");
        assert_eq!(
            decode(&body),
            Err(DeepError::WrongLength {
                message_type: 0x38,
                expected: LEN_PRICE_LEVEL_UPDATE,
                got: 10
            })
        );
    }

    #[test]
    fn rejects_an_empty_message() {
        assert_eq!(decode(&[]), Err(DeepError::Empty));
    }

    #[test]
    fn symbols_round_trip_through_padding() {
        let s = Symbol::parse("AAPL");
        assert_eq!(s.as_str(), "AAPL");
        assert_eq!(s, Symbol::from_bytes(b"AAPL    "));
        // A maximum-length ticker keeps all eight characters.
        assert_eq!(Symbol::parse("ABCDEFGH").as_str(), "ABCDEFGH");
        // Longer input is truncated to the field width rather than panicking.
        assert_eq!(Symbol::parse("ABCDEFGHIJ").as_str(), "ABCDEFGH");
    }

    #[test]
    fn a_zero_size_update_means_the_level_was_removed() {
        let body = hex("38 01 ac63c02096866d14 5a49455854202020 00000000 241d0f0000000000");
        match decode(&body).unwrap() {
            DeepMessage::PriceLevelUpdate { size, .. } => assert_eq!(size, 0),
            other => panic!("expected a price level update, got {other:?}"),
        }
    }
}
