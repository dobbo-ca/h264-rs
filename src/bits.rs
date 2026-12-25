//! Bit reader over an RBSP (H.264 7.2 and 9.1): most significant bit first.

use crate::error::{Error, Result};

const TRUNCATED: Error = Error::InvalidData("truncated");

/// Reads bits from a byte slice. `pos` is the bit position from the start of `data`. Clone: the
/// CABAC engine takes its own copy at the start of the slice data.
#[derive(Clone)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bit(&mut self) -> Result<u32> {
        let b = self.data.get(self.pos >> 3).ok_or(TRUNCATED)?;
        let v = (b >> (7 - (self.pos & 7))) & 1;
        self.pos += 1;
        Ok(u32::from(v))
    }

    /// u(n): `n` bits as an unsigned number, `n <= 32`.
    pub fn u(&mut self, n: u32) -> Result<u32> {
        if n > 32 || (n as usize) > self.bits_left() {
            return Err(TRUNCATED);
        }
        let v = self.peek(n);
        self.pos += n as usize;
        Ok(v)
    }

    /// u(8) as a byte.
    pub fn byte(&mut self) -> Result<u8> {
        Ok(self.u(8)? as u8)
    }

    pub fn flag(&mut self) -> Result<bool> {
        Ok(self.bit()? != 0)
    }

    /// ue(v), 9.1: more than 31 leading zero bits is an error.
    pub fn ue(&mut self) -> Result<u32> {
        let zeros = self.peek(32).leading_zeros();
        if zeros > 31 {
            // Bits past the end peek as 0: too long only when all 32 zeros are in the data.
            return Err(if self.bits_left() < 32 {
                TRUNCATED
            } else {
                Error::InvalidData("ue(v) too long")
            });
        }
        // A 1 bit was peeked, so it and the zeros before it are in the data.
        self.pos += zeros as usize + 1;
        let rest = self.u(zeros)?;
        // zeros <= 31, so the sum is at most u32::MAX - 1.
        Ok(((1u32 << zeros) - 1) + rest)
    }

    /// se(v), 9.1.1: k maps to (-1)^(k+1) * Ceil(k / 2).
    pub fn se(&mut self) -> Result<i32> {
        let k = i64::from(self.ue()?);
        let v = if k & 1 == 1 { (k + 1) / 2 } else { -(k / 2) };
        i32::try_from(v).map_err(|_| Error::InvalidData("se(v) out of range"))
    }

    /// ue(v) that must be at most `max`; `what` names the syntax element.
    pub fn ue_max(&mut self, max: u32, what: &'static str) -> Result<u32> {
        let v = self.ue()?;
        if v > max {
            return Err(Error::InvalidData(what));
        }
        Ok(v)
    }

    /// Like [`BitReader::ue_max`] for a value that fits a byte.
    pub fn ue_u8(&mut self, max: u8, what: &'static str) -> Result<u8> {
        let v = self.ue_max(u32::from(max), what)?;
        Ok(u8::try_from(v).unwrap_or(max))
    }

    /// se(v) that must lie in `lo..=hi`; `what` names the syntax element.
    pub fn se_range(&mut self, lo: i32, hi: i32, what: &'static str) -> Result<i32> {
        let v = self.se()?;
        if !(lo..=hi).contains(&v) {
            return Err(Error::InvalidData(what));
        }
        Ok(v)
    }

    /// The next `n` bits (`n <= 32`, more is read as 32) as an unsigned number, without
    /// consuming them. Bits past the end of the data read as 0, so a VLC table lookup can peek
    /// its longest code length near the end of a slice and then [`BitReader::skip`] only the
    /// matched length (which fails when that length is past the end).
    pub fn peek(&self, n: u32) -> u32 {
        let n = n.min(32);
        let word = match self.data.get(self.pos >> 3..).and_then(<[u8]>::first_chunk) {
            Some(b) => u64::from_be_bytes(*b),
            None => self.last_word(),
        };
        // At most 7 + 32 bits of the word are used. Two shifts, because `n` may be 0.
        ((word << (self.pos & 7)) >> 32 >> (32 - n)) as u32
    }

    /// The word at `pos` when fewer than 8 bytes are left: filled up with zeros.
    #[cold]
    fn last_word(&self) -> u64 {
        let mut word = [0u8; 8];
        for (d, &s) in word.iter_mut().zip(self.data.iter().skip(self.pos >> 3)) {
            *d = s;
        }
        u64::from_be_bytes(word)
    }

    /// Consumes `n` bits.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        if n > self.bits_left() {
            return Err(TRUNCATED);
        }
        self.pos += n;
        Ok(())
    }

    /// The bit position from the start of the data. `pos() % 8 == 0` is byte_aligned() of 7.2.
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn bits_left(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.pos)
    }

    /// more_rbsp_data() of 7.2: true when a bit before the rbsp_stop_one_bit (the last 1 bit of
    /// the RBSP) is still to be read.
    pub fn more_rbsp_data(&self) -> bool {
        self.stop_bit().is_some_and(|s| self.pos < s)
    }

    /// Bit position of the rbsp_stop_one_bit, or None when the RBSP is all zero.
    pub fn stop_bit(&self) -> Option<usize> {
        let i = self.data.iter().rposition(|&b| b != 0)?;
        let b = *self.data.get(i)?;
        Some(i * 8 + 7 - b.trailing_zeros() as usize)
    }
}

/// Test-only writer that builds RBSP bytes: the inverse of [`BitReader`].
#[cfg(test)]
#[derive(Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    nbits: usize,
}

#[cfg(test)]
impl BitWriter {
    pub fn flag(&mut self, b: bool) {
        if self.nbits.is_multiple_of(8) {
            self.bytes.push(0);
        }
        if let Some(last) = self.bytes.last_mut() {
            *last |= (u8::from(b) << 7) >> (self.nbits % 8);
        }
        self.nbits += 1;
    }

    pub fn u(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            self.flag((v >> i) & 1 == 1);
        }
    }

    pub fn ue(&mut self, v: u32) {
        let x = u64::from(v) + 1;
        let len = 64 - x.leading_zeros();
        for _ in 1..len {
            self.flag(false);
        }
        for i in (0..len).rev() {
            self.flag((x >> i) & 1 == 1);
        }
    }

    pub fn se(&mut self, v: i32) {
        let k = if v > 0 {
            2 * i64::from(v) - 1
        } else {
            -2 * i64::from(v)
        };
        self.ue(k as u32);
    }

    /// Zero bits up to the next byte, as pcm_alignment_zero_bit.
    pub fn align(&mut self) {
        while !self.nbits.is_multiple_of(8) {
            self.flag(false);
        }
    }

    /// Appends rbsp_trailing_bits() and returns the bytes.
    pub fn finish(mut self) -> Vec<u8> {
        self.flag(true);
        while !self.nbits.is_multiple_of(8) {
            self.flag(false);
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_bits_and_flags() {
        let mut r = BitReader::new(&[0b1010_1100, 0xFF, 0x00, 0x00, 0x00]);
        assert!(r.flag().unwrap());
        assert!(!r.flag().unwrap());
        assert_eq!(r.u(3).unwrap(), 0b101);
        assert_eq!(r.bits_left(), 35);
        assert_eq!(r.u(3).unwrap(), 0b100);
        assert_eq!(r.byte().unwrap(), 0xFF);
        assert_eq!(r.u(24).unwrap(), 0);
        assert_eq!(r.u(1).unwrap_err(), Error::InvalidData("truncated"));
        assert_eq!(r.u(33).unwrap_err(), Error::InvalidData("truncated"));
    }

    #[test]
    fn ue_values() {
        // 1 | 010 | 011 | 00100 | 00101 | 0001000  -> 0 1 2 3 4 7
        let bits = 0b1010_0110_0100_0010_1000_1000u32;
        let bytes = bits.to_be_bytes();
        let mut r = BitReader::new(bytes.get(1..).unwrap());
        for want in [0, 1, 2, 3, 4, 7] {
            assert_eq!(r.ue().unwrap(), want);
        }
    }

    #[test]
    fn se_values() {
        // ue 1,2,3,4 -> se +1,-1,+2,-2
        // 010 011 00100 00101 -> 0100 1100 1000 0101
        let mut r = BitReader::new(&[0b0100_1100, 0b1000_0101]);
        for want in [1, -1, 2, -2] {
            assert_eq!(r.se().unwrap(), want);
        }
    }

    #[test]
    fn ue_limits() {
        // 31 zeros, a 1, 31 zero bits: value 2^31 - 1.
        let mut r = BitReader::new(&[0, 0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(r.ue().unwrap(), (1 << 31) - 1);
        // 31 zeros, a 1, 31 one bits: u32::MAX - 1.
        let mut r = BitReader::new(&[0, 0, 0, 1, 0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(r.ue().unwrap(), u32::MAX - 1);
        // 32 zeros.
        let mut r = BitReader::new(&[0, 0, 0, 0, 0x80]);
        assert!(r.ue().is_err());
        // Truncated.
        let mut r = BitReader::new(&[0x00, 0x01]); // 15 zeros, a 1, then 15 bits missing
        assert!(r.ue().is_err());
        // se of the largest codes stays in range.
        let mut r = BitReader::new(&[0, 0, 0, 1, 0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(r.se().unwrap(), -i32::MAX);
        let mut r = BitReader::new(&[0, 0, 0, 1, 0xFF, 0xFF, 0xFF, 0xFC]);
        assert_eq!(r.se().unwrap(), i32::MAX);
    }

    #[test]
    fn range_checked_reads() {
        let mut w = BitWriter::default();
        for v in [3, 4, 200] {
            w.ue(v);
        }
        for v in [-2, 5] {
            w.se(v);
        }
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.ue_max(3, "a").unwrap(), 3);
        assert_eq!(r.ue_max(3, "a").unwrap_err(), Error::InvalidData("a"));
        assert_eq!(r.ue_u8(255, "b").unwrap(), 200);
        assert_eq!(r.se_range(-2, 2, "c").unwrap(), -2);
        assert_eq!(r.se_range(-2, 2, "c").unwrap_err(), Error::InvalidData("c"));
    }

    #[test]
    fn writer_round_trip() {
        let mut w = BitWriter::default();
        w.u(5, 0b10110);
        w.ue(0);
        w.ue(u32::MAX - 1);
        w.se(i32::MIN + 1);
        w.se(i32::MAX);
        w.se(0);
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.u(5).unwrap(), 0b10110);
        assert_eq!(r.ue().unwrap(), 0);
        assert_eq!(r.ue().unwrap(), u32::MAX - 1);
        assert_eq!(r.se().unwrap(), i32::MIN + 1);
        assert_eq!(r.se().unwrap(), i32::MAX);
        assert_eq!(r.se().unwrap(), 0);
        assert!(!r.more_rbsp_data());
    }

    #[test]
    fn more_rbsp_data() {
        // The stop bit is the last 1 bit, at bit position 3.
        let mut r = BitReader::new(&[0b1011_0000]);
        assert!(r.more_rbsp_data());
        r.u(2).unwrap();
        assert!(r.more_rbsp_data());
        r.u(1).unwrap();
        assert!(!r.more_rbsp_data());
        // Trailing zero bytes after the stop bit.
        let r = BitReader::new(&[0x80, 0x00, 0x00]);
        assert!(!r.more_rbsp_data());
        let r = BitReader::new(&[0x01, 0x80]);
        assert!(r.more_rbsp_data());
        // No 1 bit at all.
        assert!(!BitReader::new(&[0, 0]).more_rbsp_data());
        assert!(!BitReader::new(&[]).more_rbsp_data());
    }

    /// The word-wise reads must give what reading one bit at a time gives, also near and at the
    /// end of the data.
    #[test]
    fn matches_bit_by_bit_reads() {
        let mut seed = 0x9E37_79B9u32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut too_long = 0;
        for len in (0..14).flat_map(|len| [len; 50]) {
            // Half of the bytes are 0, for long ue(v) prefixes.
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    let x = random();
                    if x & 1 == 0 { 0 } else { (x >> 8) as u8 }
                })
                .collect();
            let bit = |i: usize| {
                data.get(i / 8)
                    .is_some_and(|b| b & (0x80u8 >> (i % 8)) != 0)
            };
            for pos in 0..=len * 8 {
                let mut r = BitReader::new(&data);
                r.skip(pos).unwrap();
                let left = len * 8 - pos;
                let want =
                    |n: usize| (pos..pos + n).fold(0u64, |v, i| (v << 1) | u64::from(bit(i)));
                for n in 0..=33 {
                    assert_eq!(r.peek(n), want(n.min(32) as usize) as u32);
                    let mut c = r.clone();
                    if n <= 32 && n as usize <= left {
                        assert_eq!(c.u(n), Ok(want(n as usize) as u32));
                        assert_eq!(c.pos(), pos + n as usize);
                    } else {
                        assert_eq!(c.u(n), Err(TRUNCATED));
                        assert_eq!(c.pos(), pos);
                    }
                }
                let zeros = (pos..len * 8).take_while(|&i| !bit(i)).count();
                let mut c = r.clone();
                if zeros > 31 {
                    too_long += 1;
                    assert_eq!(c.ue(), Err(Error::InvalidData("ue(v) too long")));
                } else if 2 * zeros + 1 > left {
                    assert_eq!(c.ue(), Err(TRUNCATED));
                } else {
                    assert_eq!(c.ue(), Ok((want(2 * zeros + 1) - 1) as u32));
                    assert_eq!(c.pos(), pos + 2 * zeros + 1);
                }
            }
        }
        assert!(too_long > 0);
    }

    #[test]
    fn peek_skip_pos() {
        let mut r = BitReader::new(&[0b1011_0000]);
        assert_eq!(r.peek(3), 0b101);
        // Bits past the end read as 0.
        assert_eq!(r.peek(12), 0b1011_0000_0000);
        r.skip(2).unwrap();
        assert_eq!(r.pos(), 2);
        assert_eq!(r.peek(2), 0b11);
        assert_eq!(r.skip(7).unwrap_err(), Error::InvalidData("truncated"));
        r.skip(6).unwrap();
        assert_eq!(r.bits_left(), 0);
        assert_eq!(r.peek(32), 0);
    }
}
