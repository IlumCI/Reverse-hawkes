//! IEX Transport Protocol segment framing.
//!
//! Every UDP datagram on an IEX feed carries one IEX-TP *segment*: a 40-byte
//! header followed by `message_count` messages, each prefixed with its own
//! two-byte length. All integers are little-endian.
//!
//! ```text
//!   0   version                (u8)
//!   1   reserved               (u8)
//!   2   message protocol id    (u16)   0x8004 for DEEP
//!   4   channel id             (u32)
//!   8   session id             (u32)
//!  12   payload length         (u16)   bytes of messages following the header
//!  14   message count          (u16)
//!  16   stream offset          (i64)   byte offset of the first message
//!  24   first message sequence (i64)
//!  32   send time              (i64)   nanoseconds since the Unix epoch
//!  40   messages...
//! ```
//!
//! Heartbeats appear as segments with a message count of zero, and must be
//! tolerated rather than treated as malformed.

/// Message protocol identifier carried by DEEP segments.
pub const DEEP_PROTOCOL_ID: u16 = 0x8004;

/// Size of the IEX-TP segment header in bytes.
pub const SEGMENT_HEADER_LEN: usize = 40;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum SegmentError {
    #[error("segment is {got} bytes, shorter than the {SEGMENT_HEADER_LEN} byte header")]
    TooShortForHeader { got: usize },
    #[error("segment declares a {declared} byte payload but only {available} bytes are present")]
    PayloadTruncated { declared: usize, available: usize },
    #[error("message {index} declares {declared} bytes but only {available} remain")]
    MessageTruncated {
        index: usize,
        declared: usize,
        available: usize,
    },
    #[error("segment declared {declared} messages but only {found} could be framed")]
    MessageCountMismatch { declared: usize, found: usize },
}

/// Parsed IEX-TP segment header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentHeader {
    pub version: u8,
    pub message_protocol_id: u16,
    pub channel_id: u32,
    pub session_id: u32,
    pub payload_length: u16,
    pub message_count: u16,
    pub stream_offset: i64,
    pub first_message_sequence: i64,
    /// Nanoseconds since the Unix epoch.
    pub send_time_ns: i64,
}

impl SegmentHeader {
    /// Whether this segment carries DEEP messages.
    pub fn is_deep(&self) -> bool {
        self.message_protocol_id == DEEP_PROTOCOL_ID
    }

    /// A heartbeat carries no messages and exists only to advance the stream.
    pub fn is_heartbeat(&self) -> bool {
        self.message_count == 0
    }
}

fn le_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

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

/// A segment header together with the raw messages it frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment<'a> {
    pub header: SegmentHeader,
    /// Message bodies, each excluding its length prefix.
    pub messages: Vec<&'a [u8]>,
}

/// Parse one IEX-TP segment from a UDP payload.
pub fn parse_segment(datagram: &[u8]) -> Result<Segment<'_>, SegmentError> {
    if datagram.len() < SEGMENT_HEADER_LEN {
        return Err(SegmentError::TooShortForHeader {
            got: datagram.len(),
        });
    }

    let header = SegmentHeader {
        version: datagram[0],
        message_protocol_id: le_u16(datagram, 2),
        channel_id: le_u32(datagram, 4),
        session_id: le_u32(datagram, 8),
        payload_length: le_u16(datagram, 12),
        message_count: le_u16(datagram, 14),
        stream_offset: le_i64(datagram, 16),
        first_message_sequence: le_i64(datagram, 24),
        send_time_ns: le_i64(datagram, 32),
    };

    let body = &datagram[SEGMENT_HEADER_LEN..];
    let declared = header.payload_length as usize;
    if declared > body.len() {
        return Err(SegmentError::PayloadTruncated {
            declared,
            available: body.len(),
        });
    }
    let body = &body[..declared];

    let mut messages = Vec::with_capacity(header.message_count as usize);
    let mut cursor = 0usize;
    for index in 0..header.message_count as usize {
        if cursor + 2 > body.len() {
            return Err(SegmentError::MessageCountMismatch {
                declared: header.message_count as usize,
                found: index,
            });
        }
        let len = le_u16(body, cursor) as usize;
        cursor += 2;
        if cursor + len > body.len() {
            return Err(SegmentError::MessageTruncated {
                index,
                declared: len,
                available: body.len() - cursor,
            });
        }
        messages.push(&body[cursor..cursor + len]);
        cursor += len;
    }

    Ok(Segment { header, messages })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Assemble a segment with the given message bodies.
    fn segment_bytes(protocol: u16, messages: &[&[u8]], declared_count: Option<u16>) -> Vec<u8> {
        let mut payload = Vec::new();
        for m in messages {
            payload.extend_from_slice(&(m.len() as u16).to_le_bytes());
            payload.extend_from_slice(m);
        }

        let mut out = vec![0u8; SEGMENT_HEADER_LEN];
        out[0] = 1;
        out[2..4].copy_from_slice(&protocol.to_le_bytes());
        out[4..8].copy_from_slice(&1u32.to_le_bytes());
        out[8..12].copy_from_slice(&42u32.to_le_bytes());
        out[12..14].copy_from_slice(&(payload.len() as u16).to_le_bytes());
        out[14..16].copy_from_slice(
            &declared_count
                .unwrap_or(messages.len() as u16)
                .to_le_bytes(),
        );
        out[16..24].copy_from_slice(&1_000i64.to_le_bytes());
        out[24..32].copy_from_slice(&7i64.to_le_bytes());
        out[32..40].copy_from_slice(&1_471_980_632_572_715_948i64.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn parses_header_fields() {
        let bytes = segment_bytes(DEEP_PROTOCOL_ID, &[b"abc"], None);
        let segment = parse_segment(&bytes).unwrap();
        assert_eq!(segment.header.version, 1);
        assert_eq!(segment.header.message_protocol_id, DEEP_PROTOCOL_ID);
        assert!(segment.header.is_deep());
        assert_eq!(segment.header.channel_id, 1);
        assert_eq!(segment.header.session_id, 42);
        assert_eq!(segment.header.message_count, 1);
        assert_eq!(segment.header.stream_offset, 1_000);
        assert_eq!(segment.header.first_message_sequence, 7);
        assert_eq!(segment.header.send_time_ns, 1_471_980_632_572_715_948);
        assert_eq!(segment.messages, vec![b"abc".as_slice()]);
    }

    #[test]
    fn frames_multiple_messages() {
        let bytes = segment_bytes(DEEP_PROTOCOL_ID, &[b"one", b"three!", b"xy"], None);
        let segment = parse_segment(&bytes).unwrap();
        assert_eq!(
            segment.messages,
            vec![b"one".as_slice(), b"three!".as_slice(), b"xy".as_slice()]
        );
    }

    /// Heartbeats carry no messages and are normal traffic, not corruption.
    #[test]
    fn accepts_heartbeat_segments() {
        let bytes = segment_bytes(DEEP_PROTOCOL_ID, &[], None);
        let segment = parse_segment(&bytes).unwrap();
        assert!(segment.header.is_heartbeat());
        assert!(segment.messages.is_empty());
    }

    #[test]
    fn identifies_non_deep_protocols() {
        let bytes = segment_bytes(0x8003, &[b"tops"], None);
        let segment = parse_segment(&bytes).unwrap();
        assert!(!segment.header.is_deep());
    }

    #[test]
    fn rejects_a_datagram_shorter_than_the_header() {
        assert_eq!(
            parse_segment(&[0u8; 10]),
            Err(SegmentError::TooShortForHeader { got: 10 })
        );
    }

    /// A message length that runs past the payload must be reported, not read
    /// out of bounds or silently truncated.
    #[test]
    fn rejects_a_message_running_past_the_payload() {
        let mut bytes = segment_bytes(DEEP_PROTOCOL_ID, &[b"abc"], None);
        // Claim the message is far longer than it is.
        bytes[SEGMENT_HEADER_LEN..SEGMENT_HEADER_LEN + 2].copy_from_slice(&999u16.to_le_bytes());
        assert!(matches!(
            parse_segment(&bytes),
            Err(SegmentError::MessageTruncated { index: 0, .. })
        ));
    }

    #[test]
    fn rejects_a_payload_shorter_than_declared() {
        let mut bytes = segment_bytes(DEEP_PROTOCOL_ID, &[b"abc"], None);
        bytes[12..14].copy_from_slice(&500u16.to_le_bytes());
        assert!(matches!(
            parse_segment(&bytes),
            Err(SegmentError::PayloadTruncated { declared: 500, .. })
        ));
    }

    #[test]
    fn rejects_fewer_messages_than_declared() {
        let bytes = segment_bytes(DEEP_PROTOCOL_ID, &[b"abc"], Some(3));
        assert!(matches!(
            parse_segment(&bytes),
            Err(SegmentError::MessageCountMismatch {
                declared: 3,
                found: 1
            })
        ));
    }
}
