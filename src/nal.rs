//! NAL units: Annex B and length-prefixed splitting, the NAL header (7.3.1) and emulation
//! prevention (7.4.1).

use crate::error::{Error, Result};
use crate::ledger::{Held, Ledger};
use std::sync::Arc;

/// One NAL unit. `payload` is what follows the 1-byte header, still escaped.
pub(crate) struct Nal<'a> {
    pub ref_idc: u8,
    pub kind: u8,
    pub payload: &'a [u8],
}

/// Parses the first byte of nal_unit() (7.3.1) of `nal`, which holds the whole NAL unit.
pub(crate) fn header(nal: &[u8]) -> Result<Nal<'_>> {
    let [b0, payload @ ..] = nal else {
        return Err(Error::InvalidData("empty NAL unit"));
    };
    if b0 >> 7 != 0 {
        return Err(Error::InvalidData("forbidden_zero_bit set"));
    }
    Ok(Nal {
        ref_idc: (b0 >> 5) & 3,
        kind: b0 & 0x1F,
        payload,
    })
}

/// Splits an Annex B byte stream (B.1) at the 00 00 01 start codes. Bytes before the first start
/// code are ignored; zero bytes before a start code (the fourth byte of 00 00 00 01, trailing
/// zeros) are trimmed; empty NAL units are skipped.
pub(crate) struct AnnexB<'a> {
    data: &'a [u8],
    pos: usize,
    done: bool,
}

/// Index of the next 00 00 01 at or after `from`.
fn find_start_code(data: &[u8], from: usize) -> Option<usize> {
    let rest = data.get(from..)?;
    rest.windows(3)
        .position(|w| w == [0, 0, 1])
        .map(|p| p + from)
}

pub(crate) fn annexb(stream: &[u8]) -> AnnexB<'_> {
    match find_start_code(stream, 0) {
        Some(i) => AnnexB {
            data: stream,
            pos: i + 3,
            done: false,
        },
        None => AnnexB {
            data: stream,
            pos: 0,
            done: true,
        },
    }
}

impl<'a> Iterator for AnnexB<'a> {
    type Item = Result<Nal<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_unit().map(header)
    }
}

impl<'a> AnnexB<'a> {
    /// The next NAL unit, header byte included.
    pub(crate) fn next_unit(&mut self) -> Option<&'a [u8]> {
        loop {
            if self.done {
                return None;
            }
            let start = self.pos;
            let end = match find_start_code(self.data, start) {
                Some(j) => {
                    self.pos = j + 3;
                    j
                }
                None => {
                    self.done = true;
                    self.data.len()
                }
            };
            let mut nal = self.data.get(start..end).unwrap_or(&[]);
            while let [rest @ .., 0] = nal {
                nal = rest;
            }
            if !nal.is_empty() {
                return Some(nal);
            }
        }
    }
}

/// Splits data made of NAL units, each preceded by a big-endian length of `len_size` bytes
/// (1, 2 or 4), as in the AVC sample format of ISO/IEC 14496-15.
pub(crate) struct LengthPrefixed<'a> {
    data: &'a [u8],
    len_size: usize,
    done: bool,
}

/// The NAL length size and the parameter set NAL units (header byte included, the SPS then the
/// PPS) of an `avcC` record.
pub(crate) struct AvcC<'a> {
    pub length_size: usize,
    pub nals: Vec<&'a [u8]>,
}

/// Parses an AVCDecoderConfigurationRecord (ISO/IEC 14496-15, 5.3.3.1): configurationVersion
/// (must be 1), three profile and level bytes (skipped), lengthSizeMinusOne, then the SPS and
/// the PPS, each list a count followed by 2-byte-length NAL units. What follows (the High
/// profile fields) is not read. The counts bound the list at 31 + 255 entries.
pub(crate) fn parse_avcc(config: &[u8]) -> Result<AvcC<'_>> {
    const SHORT: Error = Error::InvalidData("truncated avcC");
    let [version, _, _, _, len_byte, rest @ ..] = config else {
        return Err(SHORT);
    };
    if *version != 1 {
        return Err(Error::InvalidData("avcC configurationVersion is not 1"));
    }
    let length_size = usize::from(len_byte & 3) + 1;
    if length_size == 3 {
        return Err(Error::InvalidData("avcC lengthSizeMinusOne is 2"));
    }
    let mut rest = rest;
    let mut nals = Vec::new();
    // numOfSequenceParameterSets is 5 bits, numOfPictureParameterSets 8.
    for mask in [0x1F, 0xFF] {
        let (&count, tail) = rest.split_first().ok_or(SHORT)?;
        rest = tail;
        for _ in 0..count & mask {
            let (len, tail) = rest.split_first_chunk::<2>().ok_or(SHORT)?;
            let len = usize::from(u16::from_be_bytes(*len));
            let (nal, tail) = tail.split_at_checked(len).ok_or(SHORT)?;
            nals.push(nal);
            rest = tail;
        }
    }
    Ok(AvcC { length_size, nals })
}

pub(crate) fn length_prefixed(data: &[u8], len_size: usize) -> LengthPrefixed<'_> {
    LengthPrefixed {
        data,
        len_size,
        done: false,
    }
}

impl<'a> Iterator for LengthPrefixed<'a> {
    type Item = Result<Nal<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.data.is_empty() {
            return None;
        }
        // An error ends the iteration: the position after it is unknown.
        self.done = true;
        if !matches!(self.len_size, 1 | 2 | 4) {
            return Some(Err(Error::InvalidData("bad NAL length size")));
        }
        let Some((len_bytes, rest)) = self.data.split_at_checked(self.len_size) else {
            return Some(Err(Error::InvalidData("truncated NAL length")));
        };
        let len = len_bytes
            .iter()
            .fold(0usize, |a, &b| (a << 8) | usize::from(b));
        let Some((nal, rest)) = rest.split_at_checked(len) else {
            return Some(Err(Error::InvalidData("NAL length beyond the data")));
        };
        self.data = rest;
        let item = header(nal);
        self.done = item.is_err();
        Some(item)
    }
}

/// The RBSP of `payload`: the emulation_prevention_three_byte of every 00 00 03 (7.4.1) removed.
/// The buffer is charged to the ledger until the returned guard drops.
pub(crate) fn unescape(payload: &[u8], ledger: &Arc<Ledger>) -> Result<(Held, Vec<u8>)> {
    let held = ledger.charge(payload.len())?;
    let mut out = Vec::new();
    out.try_reserve_exact(payload.len())
        .map_err(|_| Error::OutOfMemory)?;
    let mut zeros = 0u32;
    for &b in payload {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros.saturating_add(1) } else { 0 };
        out.push(b);
    }
    Ok((held, out))
}

/// Test helper, the inverse of [`unescape`]: inserts the emulation_prevention_three_byte.
#[cfg(test)]
pub(crate) fn escape(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut zeros = 0u32;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(b);
        zeros = if b == 0 { zeros.saturating_add(1) } else { 0 };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::SMALL;

    #[test]
    fn header_fields() {
        // SPS: nal_ref_idc 3, nal_unit_type 7.
        let n = header(&[0x67, 0xAA, 0xBB]).unwrap();
        assert_eq!((n.ref_idc, n.kind), (3, 7));
        assert_eq!(n.payload, [0xAA, 0xBB]);
        // Non-IDR slice, nal_ref_idc 2.
        let n = header(&[0x41]).unwrap();
        assert_eq!((n.ref_idc, n.kind), (2, 1));
        assert!(n.payload.is_empty());
        let n = header(&[0x05]).unwrap();
        assert_eq!((n.ref_idc, n.kind), (0, 5));
        assert!(header(&[0xE7, 0x00]).is_err()); // forbidden_zero_bit
        assert!(header(&[]).is_err());
    }

    #[test]
    fn unescape_removes_emulation_bytes() {
        let l = Arc::new(Ledger::default());
        l.reset(SMALL + 100).unwrap();
        let (_h, out) = unescape(&[1, 0, 0, 3, 0, 0, 3, 3, 0, 0, 3], &l).unwrap();
        assert_eq!(out, [1, 0, 0, 0, 0, 3, 0, 0]);
        // 00 03 is not an emulation prevention; 00 00 03 00 00 03: both removed.
        let (_h, out) = unescape(&[0, 3, 0, 0, 3, 1, 0, 0, 0], &l).unwrap();
        assert_eq!(out, [0, 3, 0, 0, 1, 0, 0, 0]);
        let (_h, out) = unescape(&[], &l).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn unescape_is_charged_and_released() {
        let l = Arc::new(Ledger::default());
        l.reset(SMALL + 4).unwrap();
        assert_eq!(unescape(&[0; 5], &l).err(), Some(Error::AllocLimit));
        {
            let _kept = unescape(&[1; 4], &l).unwrap();
            assert_eq!(l.reserve(1).unwrap_err(), Error::AllocLimit);
        }
        l.reserve(4).unwrap();
    }

    #[test]
    fn escape_round_trips() {
        let l = Arc::new(Ledger::default());
        l.reset(SMALL + 100).unwrap();
        let rbsp = [0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0x80];
        let esc = escape(&rbsp);
        assert_eq!(esc, [0, 0, 3, 0, 1, 0, 0, 3, 2, 0, 0, 3, 3, 0x80]);
        assert_eq!(unescape(&esc, &l).unwrap().1, rbsp);
    }

    #[test]
    fn annexb_three_and_four_byte_start_codes() {
        let s = [
            7, 7, // junk before the first start code
            0, 0, 1, 0x67, 0x11, // 3-byte start code, SPS
            0, 0, 0, 1, 0x68, 0x22, 0x33, 0, 0, // 4-byte start code, PPS, trailing zeros
            0, 0, 1, // empty NAL
            0, 0, 1, 0x65, 0x55, // IDR slice, ends the stream
        ];
        let nals: Vec<_> = annexb(&s).map(|n| n.unwrap()).collect();
        assert_eq!(nals.len(), 3);
        assert_eq!((nals[0].kind, nals[0].ref_idc), (7, 3));
        assert_eq!(nals[0].payload, [0x11]);
        assert_eq!(nals[1].kind, 8);
        assert_eq!(nals[1].payload, [0x22, 0x33]);
        assert_eq!(nals[2].kind, 5);
        assert_eq!(nals[2].payload, [0x55]);
    }

    #[test]
    fn annexb_edge_cases() {
        assert_eq!(annexb(&[]).count(), 0);
        assert_eq!(annexb(&[1, 2, 3]).count(), 0);
        assert_eq!(annexb(&[0, 0, 1]).count(), 0);
        assert_eq!(annexb(&[0, 0, 0, 1, 0, 0, 0]).count(), 0);
        // A header-only NAL unit is valid.
        let items: Vec<_> = annexb(&[0, 0, 1, 0x09]).collect();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].as_ref().unwrap().kind, 9);
        // forbidden_zero_bit set is an error, which does not stop the following NAL unit.
        let items: Vec<_> = annexb(&[0, 0, 1, 0xC0, 0, 0, 1, 0x67, 0x01]).collect();
        assert_eq!(items.len(), 2);
        assert!(items[0].is_err() && items[1].is_ok());
    }

    #[test]
    fn length_prefixed_sizes() {
        let nals = [[0x67u8, 0xAA], [0x68, 0xBB]];
        for len_size in [1usize, 2, 4] {
            let mut data = Vec::new();
            for n in &nals {
                let be = (n.len() as u32).to_be_bytes();
                data.extend_from_slice(be.get(4 - len_size..).unwrap());
                data.extend_from_slice(n);
            }
            let got: Vec<_> = length_prefixed(&data, len_size)
                .map(|n| n.unwrap())
                .collect();
            assert_eq!(got.len(), 2);
            assert_eq!(got[0].kind, 7);
            assert_eq!(got[1].payload, [0xBB]);
        }
    }

    #[test]
    fn avcc_records() {
        for len_size in [1u8, 2, 4] {
            let record = [
                1,
                66,
                0,
                40,
                0xFC | (len_size - 1),
                0xE1, // one SPS
                0,
                2,
                0x67,
                0xAA,
                1, // one PPS
                0,
                1,
                0x68,
                0xFF, // trailing bytes are not read
            ];
            let c = parse_avcc(&record).unwrap();
            assert_eq!(c.length_size, usize::from(len_size));
            assert_eq!(c.nals, [&[0x67, 0xAA][..], &[0x68][..]]);
            // Every truncation before the trailing byte is an error.
            for n in 0..record.len() - 1 {
                assert!(parse_avcc(&record[..n]).is_err(), "{n} bytes");
            }
        }
        assert!(parse_avcc(&[1, 66, 0, 40, 0xFE, 0xE0, 0]).is_err()); // length size 3
        assert!(parse_avcc(&[0, 66, 0, 40, 0xFF, 0xE0, 0]).is_err()); // version
    }

    #[test]
    fn length_prefixed_errors() {
        // Length beyond the data.
        let items: Vec<_> = length_prefixed(&[5, 0x67, 0x01], 1).collect();
        assert_eq!(items.len(), 1);
        assert!(items[0].is_err());
        // Truncated length field.
        let items: Vec<_> = length_prefixed(&[0, 0, 0], 4).collect();
        assert!(items.len() == 1 && items[0].is_err());
        // Bad length size.
        let items: Vec<_> = length_prefixed(&[2, 0x67, 0x01], 3).collect();
        assert!(items.len() == 1 && items[0].is_err());
        // Empty data.
        assert_eq!(length_prefixed(&[], 4).count(), 0);
    }
}
