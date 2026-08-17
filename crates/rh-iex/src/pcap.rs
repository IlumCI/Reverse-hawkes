//! Streaming reader for classic pcap captures, down to the UDP payload.
//!
//! IEX distributes HIST as pcap files containing the multicast UDP datagrams
//! that carried the feed. Getting to the feed payload therefore means peeling
//! off the pcap framing, the link layer, IPv4 and UDP.
//!
//! The reader is streaming by design. A single day of DEEP is measured in
//! gigabytes and the whole archive in terabytes, but the pipeline only ever
//! needs the events for a handful of symbols. Downloading, decoding and
//! discarding in one pass means the raw capture never has to land on disk,
//! which suits a machine with plenty of bandwidth and little storage.
//!
//! Only what the format actually requires is implemented, and anything
//! unexpected is reported rather than guessed at. A truncated capture — the
//! normal outcome of an interrupted download — ends the iteration cleanly
//! instead of panicking.

use std::io::{self, Read};

/// Classic pcap magic numbers. The two "swapped" variants indicate the file
/// was written by a host of the opposite endianness.
const MAGIC_MICROS: u32 = 0xa1b2_c3d4;
const MAGIC_MICROS_SWAPPED: u32 = 0xd4c3_b2a1;
const MAGIC_NANOS: u32 = 0xa1b2_3c4d;
const MAGIC_NANOS_SWAPPED: u32 = 0x4d3c_b2a1;

/// LINKTYPE_ETHERNET.
const LINKTYPE_ETHERNET: u32 = 1;
/// LINKTYPE_RAW: the packet begins directly at the IP header.
const LINKTYPE_RAW: u32 = 101;
/// LINKTYPE_NULL / loopback: a 4-byte address-family header precedes IP.
const LINKTYPE_NULL: u32 = 0;

const ETHERTYPE_IPV4: u16 = 0x0800;
const ETHERTYPE_VLAN: u16 = 0x8100;
const ETHERTYPE_QINQ: u16 = 0x88a8;
const IP_PROTO_UDP: u8 = 17;

/// An upper bound on a single captured packet, guarding against a corrupt
/// length field causing an enormous allocation.
const MAX_PACKET_BYTES: u32 = 1 << 20;

#[derive(Debug, thiserror::Error)]
pub enum PcapError {
    #[error("io error: {0}")]
    Io(#[from] io::Error),
    #[error("not a classic pcap file: magic 0x{0:08x}")]
    BadMagic(u32),
    #[error("unsupported link type {0}; expected Ethernet, raw IP or null/loopback")]
    UnsupportedLinkType(u32),
    #[error("packet declares {0} bytes, beyond the {MAX_PACKET_BYTES} byte sanity limit")]
    PacketTooLarge(u32),
}

/// Byte order and timestamp resolution declared by the file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Encoding {
    swapped: bool,
    nanosecond_resolution: bool,
}

impl Encoding {
    fn from_magic(magic: u32) -> Option<Self> {
        match magic {
            MAGIC_MICROS => Some(Self {
                swapped: false,
                nanosecond_resolution: false,
            }),
            MAGIC_MICROS_SWAPPED => Some(Self {
                swapped: true,
                nanosecond_resolution: false,
            }),
            MAGIC_NANOS => Some(Self {
                swapped: false,
                nanosecond_resolution: true,
            }),
            MAGIC_NANOS_SWAPPED => Some(Self {
                swapped: true,
                nanosecond_resolution: true,
            }),
            _ => None,
        }
    }

    fn u32(&self, b: [u8; 4]) -> u32 {
        if self.swapped {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        }
    }
}

/// One captured packet's UDP payload, with the capture timestamp.
///
/// The capture timestamp is when the packet was seen on the wire, which is
/// *not* the same as the feed's own message timestamps. Analysis uses the
/// message timestamps; the capture time is retained only for diagnostics.
#[derive(Debug, Clone)]
pub struct UdpPayload {
    /// Capture time in nanoseconds since the Unix epoch.
    pub capture_time_ns: i64,
    pub payload: Vec<u8>,
}

/// Streaming pcap reader yielding UDP payloads.
pub struct PcapReader<R: Read> {
    inner: R,
    encoding: Encoding,
    link_type: u32,
    /// Packets skipped because they were not IPv4 UDP.
    skipped_non_udp: u64,
    /// Packets whose declared length exceeded what the file actually held.
    truncated: u64,
}

impl<R: Read> PcapReader<R> {
    /// Read the file header and prepare to stream packets.
    pub fn new(mut inner: R) -> Result<Self, PcapError> {
        let mut header = [0u8; 24];
        inner.read_exact(&mut header)?;

        let magic = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let encoding = Encoding::from_magic(magic).ok_or(PcapError::BadMagic(magic))?;

        let link_type = encoding.u32([header[20], header[21], header[22], header[23]]);
        if !matches!(link_type, LINKTYPE_ETHERNET | LINKTYPE_RAW | LINKTYPE_NULL) {
            return Err(PcapError::UnsupportedLinkType(link_type));
        }

        Ok(Self {
            inner,
            encoding,
            link_type,
            skipped_non_udp: 0,
            truncated: 0,
        })
    }

    pub fn skipped_non_udp(&self) -> u64 {
        self.skipped_non_udp
    }

    /// Packets that ended before their declared length, which is what an
    /// interrupted download looks like.
    pub fn truncated(&self) -> u64 {
        self.truncated
    }

    /// Next UDP payload, or `None` at end of file.
    ///
    /// Packets that are not IPv4 UDP are skipped silently and counted.
    pub fn next_payload(&mut self) -> Result<Option<UdpPayload>, PcapError> {
        loop {
            let mut record = [0u8; 16];
            match self.inner.read_exact(&mut record) {
                Ok(()) => {}
                // A clean end of file, including a file cut mid-header.
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(e) => return Err(e.into()),
            }

            let ts_seconds = self
                .encoding
                .u32([record[0], record[1], record[2], record[3]]);
            let ts_fraction = self
                .encoding
                .u32([record[4], record[5], record[6], record[7]]);
            let captured_len = self
                .encoding
                .u32([record[8], record[9], record[10], record[11]]);

            if captured_len > MAX_PACKET_BYTES {
                return Err(PcapError::PacketTooLarge(captured_len));
            }

            let mut frame = vec![0u8; captured_len as usize];
            match self.inner.read_exact(&mut frame) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                    self.truncated += 1;
                    return Ok(None);
                }
                Err(e) => return Err(e.into()),
            }

            let sub_second = if self.encoding.nanosecond_resolution {
                ts_fraction as i64
            } else {
                ts_fraction as i64 * 1_000
            };
            let capture_time_ns = ts_seconds as i64 * 1_000_000_000 + sub_second;

            match extract_udp_payload(&frame, self.link_type) {
                Some(payload) => {
                    return Ok(Some(UdpPayload {
                        capture_time_ns,
                        payload: payload.to_vec(),
                    }))
                }
                None => {
                    self.skipped_non_udp += 1;
                    continue;
                }
            }
        }
    }

    /// Consume the reader as an iterator, stopping at the first error.
    pub fn payloads(self) -> PayloadIter<R> {
        PayloadIter {
            reader: self,
            done: false,
        }
    }
}

pub struct PayloadIter<R: Read> {
    reader: PcapReader<R>,
    done: bool,
}

impl<R: Read> Iterator for PayloadIter<R> {
    type Item = Result<UdpPayload, PcapError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.reader.next_payload() {
            Ok(Some(p)) => Some(Ok(p)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(e) => {
                self.done = true;
                Some(Err(e))
            }
        }
    }
}

/// Peel the link layer, IPv4 and UDP headers off a captured frame.
///
/// Returns `None` for anything that is not IPv4 UDP, or for a frame too short
/// to contain the headers it claims.
fn extract_udp_payload(frame: &[u8], link_type: u32) -> Option<&[u8]> {
    let ip_start = match link_type {
        LINKTYPE_RAW => 0,
        // A 4-byte host-order address family precedes the IP header.
        LINKTYPE_NULL => 4,
        LINKTYPE_ETHERNET => {
            let mut offset = 14usize;
            let mut ethertype = u16::from_be_bytes([*frame.get(12)?, *frame.get(13)?]);
            // Walk any number of stacked VLAN tags.
            while matches!(ethertype, ETHERTYPE_VLAN | ETHERTYPE_QINQ) {
                ethertype = u16::from_be_bytes([*frame.get(offset + 2)?, *frame.get(offset + 3)?]);
                offset += 4;
            }
            if ethertype != ETHERTYPE_IPV4 {
                return None;
            }
            offset
        }
        _ => return None,
    };

    let ip = frame.get(ip_start..)?;
    let version_ihl = *ip.first()?;
    if version_ihl >> 4 != 4 {
        return None;
    }
    // The header length field counts 32-bit words, and options may extend it
    // past the usual 20 bytes.
    let ip_header_len = (version_ihl & 0x0f) as usize * 4;
    if ip_header_len < 20 {
        return None;
    }
    if *ip.get(9)? != IP_PROTO_UDP {
        return None;
    }

    let udp = ip.get(ip_header_len..)?;
    // UDP length covers the header plus payload.
    let udp_len = u16::from_be_bytes([*udp.get(4)?, *udp.get(5)?]) as usize;
    let payload = udp.get(8..)?;
    // Trust the shorter of the declared length and what was actually captured,
    // so a snaplen-truncated packet yields what is present rather than failing.
    let declared = udp_len.saturating_sub(8);
    Some(&payload[..declared.min(payload.len())])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal Ethernet/IPv4/UDP frame around `payload`.
    fn ethernet_udp_frame(payload: &[u8]) -> Vec<u8> {
        let mut frame = Vec::new();
        frame.extend_from_slice(&[0xff; 6]); // destination MAC
        frame.extend_from_slice(&[0x11; 6]); // source MAC
        frame.extend_from_slice(&ETHERTYPE_IPV4.to_be_bytes());

        let mut ip = vec![0u8; 20];
        ip[0] = 0x45; // IPv4, 5 words of header
        ip[9] = IP_PROTO_UDP;
        frame.extend_from_slice(&ip);

        let mut udp = vec![0u8; 8];
        udp[4..6].copy_from_slice(&((8 + payload.len()) as u16).to_be_bytes());
        frame.extend_from_slice(&udp);
        frame.extend_from_slice(payload);
        frame
    }

    fn pcap_file(frames: &[Vec<u8>], link_type: u32, nanos: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let magic: u32 = if nanos { MAGIC_NANOS } else { MAGIC_MICROS };
        out.extend_from_slice(&magic.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&4u16.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&65_535u32.to_le_bytes());
        out.extend_from_slice(&link_type.to_le_bytes());

        for frame in frames {
            out.extend_from_slice(&1_600_000_000u32.to_le_bytes()); // seconds
            out.extend_from_slice(&(if nanos { 500_000_000u32 } else { 500_000u32 }).to_le_bytes());
            out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            out.extend_from_slice(frame);
        }
        out
    }

    #[test]
    fn reads_ethernet_udp_payloads() {
        let frames = vec![ethernet_udp_frame(b"hello"), ethernet_udp_frame(b"world!")];
        let file = pcap_file(&frames, LINKTYPE_ETHERNET, false);
        let payloads: Vec<_> = PcapReader::new(file.as_slice())
            .unwrap()
            .payloads()
            .map(|p| p.unwrap().payload)
            .collect();
        assert_eq!(payloads, vec![b"hello".to_vec(), b"world!".to_vec()]);
    }

    /// Microsecond and nanosecond magics scale the fractional field
    /// differently; getting that wrong shifts every capture time by 1000x.
    #[test]
    fn timestamp_resolution_follows_the_magic() {
        let frames = vec![ethernet_udp_frame(b"x")];

        let micros = pcap_file(&frames, LINKTYPE_ETHERNET, false);
        let p = PcapReader::new(micros.as_slice())
            .unwrap()
            .next_payload()
            .unwrap()
            .unwrap();
        assert_eq!(p.capture_time_ns, 1_600_000_000_000_000_000 + 500_000_000);

        let nanos = pcap_file(&frames, LINKTYPE_ETHERNET, true);
        let p = PcapReader::new(nanos.as_slice())
            .unwrap()
            .next_payload()
            .unwrap()
            .unwrap();
        assert_eq!(p.capture_time_ns, 1_600_000_000_000_000_000 + 500_000_000);
    }

    #[test]
    fn rejects_a_file_that_is_not_pcap() {
        let mut junk = vec![0u8; 24];
        junk[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        assert!(matches!(
            PcapReader::new(junk.as_slice()),
            Err(PcapError::BadMagic(_))
        ));
    }

    /// An interrupted download leaves a partial final packet. That must end
    /// the stream cleanly rather than panicking or erroring, so a partial
    /// capture still yields the events it does contain.
    #[test]
    fn truncated_capture_ends_cleanly() {
        let frames = vec![ethernet_udp_frame(b"complete"), ethernet_udp_frame(b"cut")];
        let mut file = pcap_file(&frames, LINKTYPE_ETHERNET, false);
        file.truncate(file.len() - 10);

        let mut reader = PcapReader::new(file.as_slice()).unwrap();
        let first = reader.next_payload().unwrap().unwrap();
        assert_eq!(first.payload, b"complete".to_vec());
        assert!(reader.next_payload().unwrap().is_none());
        assert_eq!(reader.truncated(), 1);
    }

    #[test]
    fn skips_non_udp_traffic() {
        let mut tcp_frame = ethernet_udp_frame(b"ignored");
        tcp_frame[14 + 9] = 6; // TCP
        let frames = vec![tcp_frame, ethernet_udp_frame(b"kept")];
        let file = pcap_file(&frames, LINKTYPE_ETHERNET, false);

        let mut reader = PcapReader::new(file.as_slice()).unwrap();
        let p = reader.next_payload().unwrap().unwrap();
        assert_eq!(p.payload, b"kept".to_vec());
        assert_eq!(reader.skipped_non_udp(), 1);
    }

    /// IP options push the UDP header past the usual offset. Assuming a fixed
    /// 20-byte IP header would silently read payload from the wrong place.
    #[test]
    fn honours_the_ip_header_length_field() {
        let payload = b"after-options";
        let mut frame = Vec::new();
        frame.extend_from_slice(&[0xff; 6]);
        frame.extend_from_slice(&[0x11; 6]);
        frame.extend_from_slice(&ETHERTYPE_IPV4.to_be_bytes());

        // Six words of IP header: 20 standard bytes plus 4 bytes of options.
        let mut ip = vec![0u8; 24];
        ip[0] = 0x46;
        ip[9] = IP_PROTO_UDP;
        frame.extend_from_slice(&ip);

        let mut udp = vec![0u8; 8];
        udp[4..6].copy_from_slice(&((8 + payload.len()) as u16).to_be_bytes());
        frame.extend_from_slice(&udp);
        frame.extend_from_slice(payload);

        let file = pcap_file(&[frame], LINKTYPE_ETHERNET, false);
        let got = PcapReader::new(file.as_slice())
            .unwrap()
            .next_payload()
            .unwrap()
            .unwrap();
        assert_eq!(got.payload, payload.to_vec());
    }

    #[test]
    fn walks_stacked_vlan_tags() {
        let payload = b"tagged";
        let mut frame = Vec::new();
        frame.extend_from_slice(&[0xff; 6]);
        frame.extend_from_slice(&[0x11; 6]);
        frame.extend_from_slice(&ETHERTYPE_VLAN.to_be_bytes());
        frame.extend_from_slice(&[0x00, 0x64]); // VLAN tag control
        frame.extend_from_slice(&ETHERTYPE_IPV4.to_be_bytes());

        let mut ip = vec![0u8; 20];
        ip[0] = 0x45;
        ip[9] = IP_PROTO_UDP;
        frame.extend_from_slice(&ip);
        let mut udp = vec![0u8; 8];
        udp[4..6].copy_from_slice(&((8 + payload.len()) as u16).to_be_bytes());
        frame.extend_from_slice(&udp);
        frame.extend_from_slice(payload);

        let file = pcap_file(&[frame], LINKTYPE_ETHERNET, false);
        let got = PcapReader::new(file.as_slice())
            .unwrap()
            .next_payload()
            .unwrap()
            .unwrap();
        assert_eq!(got.payload, payload.to_vec());
    }

    #[test]
    fn supports_raw_ip_captures() {
        let payload = b"raw";
        let mut frame = vec![0u8; 20];
        frame[0] = 0x45;
        frame[9] = IP_PROTO_UDP;
        let mut udp = vec![0u8; 8];
        udp[4..6].copy_from_slice(&((8 + payload.len()) as u16).to_be_bytes());
        frame.extend_from_slice(&udp);
        frame.extend_from_slice(payload);

        let file = pcap_file(&[frame], LINKTYPE_RAW, false);
        let got = PcapReader::new(file.as_slice())
            .unwrap()
            .next_payload()
            .unwrap()
            .unwrap();
        assert_eq!(got.payload, payload.to_vec());
    }
}
