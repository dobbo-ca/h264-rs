//! CABAC (9.3): the context variables of a slice (9.3.1.1) and the arithmetic decoding engine
//! (9.3.1.2, 9.3.3.2): DecodeDecision, DecodeBypass and DecodeTerminate.
//!
//! The engine is the one of the HEVC crate of this family (the same arithmetic: 9-bit
//! codIRange / codIOffset, Table 9-44 rangeTabLPS, Table 9-45 transitions), with the offset kept
//! scaled in a 64-bit register refilled 32 bits at a time; the spec bit position and the point
//! where reading past the end fails stay exact. After a terminate bin equal to 1 the reader has
//! consumed the last bit the encoder flushed (9.3.3.2.4), so for I_PCM the caller reads the
//! pcm_alignment_zero_bits and samples through [`Cabac::reader`] and then calls
//! [`Cabac::reinit`] (9.3.1.2).

use crate::bits::BitReader;
use crate::cabac_tables::CABAC_INIT_MN;
use crate::error::{Error, Result};

/// Table 9-44: rangeTabLPS[pStateIdx][qCodIRangeIdx].
const RANGE_TAB_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];

/// Table 9-45, transIdxLPS[pStateIdx].
const TRANS_IDX_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, //
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24, //
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, //
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// State transitions of 9.3.3.2.1.1 for the packed context byte `pStateIdx << 1 | valMPS`:
/// (after an MPS, after an LPS). transIdxMPS is pStateIdx + 1 except 62 -> 62 and 63 -> 63;
/// an LPS in state 0 flips valMPS.
#[allow(clippy::indexing_slicing)] // evaluated at compile time
const fn build_next() -> ([u8; 128], [u8; 128]) {
    let mut mps = [0u8; 128];
    let mut lps = [0u8; 128];
    let mut s = 0usize;
    while s < 64 {
        let mut m = 0usize;
        while m < 2 {
            let up = if s < 62 { s + 1 } else { s };
            mps[(s << 1) | m] = ((up << 1) | m) as u8;
            let nm = if s == 0 { m ^ 1 } else { m };
            lps[(s << 1) | m] = (((TRANS_IDX_LPS[s] as usize) << 1) | nm) as u8;
            m += 1;
        }
        s += 1;
    }
    (mps, lps)
}

static NEXT_MPS: [u8; 128] = build_next().0;
static NEXT_LPS: [u8; 128] = build_next().1;

/// One context variable: pStateIdx (0..=62 after initialisation) and valMPS, packed as
/// `pStateIdx << 1 | valMPS`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Ctx {
    s: u8,
}

impl Ctx {
    /// 9.3.1.1 (9-5): the context for the table entry `(m, n)` and SliceQPY `slice_qp`
    /// (clipped to 0..=51 inside).
    pub(crate) fn new(m: i8, n: i8, slice_qp: i32) -> Self {
        let pre = (((i32::from(m) * slice_qp.clamp(0, 51)) >> 4) + i32::from(n)).clamp(1, 126);
        let mps = pre > 63;
        let state = if mps { pre - 64 } else { 63 - pre };
        Self {
            s: ((state as u8) << 1) | u8::from(mps),
        }
    }

    /// valMPS.
    fn mps(self) -> bool {
        self.s & 1 == 1
    }

    /// The state transition after decoding `bin` (the engine inlines this; the tests' encoder
    /// and reference decoder use it).
    #[cfg(test)]
    fn update(&mut self, bin: bool) {
        let t = if bin == self.mps() {
            &NEXT_MPS
        } else {
            &NEXT_LPS
        };
        self.s = t.get(usize::from(self.s & 127)).copied().unwrap_or(self.s);
    }

    /// rangeTabLPS[pStateIdx][qCodIRangeIdx].
    fn lps_range(self, q_range_idx: u32) -> u32 {
        RANGE_TAB_LPS
            .get(usize::from((self.s >> 1) & 63))
            .and_then(|row| row.get(q_range_idx as usize))
            .map_or(2, |&v| u32::from(v))
    }
}

const TRUNCATED: Error = Error::InvalidData("truncated");

/// 9.3.1.1 for every ctxIdx: column 0 for an I slice (`init_idc` None), `1 + cabac_init_idc`
/// for a P slice.
fn init_contexts(slice_qp: i32, init_idc: Option<u8>) -> Result<[Ctx; 1024]> {
    let col = match init_idc {
        None => 0,
        Some(v) if v <= 2 => 1 + usize::from(v),
        Some(_) => return Err(Error::InvalidData("cabac_init_idc")),
    };
    let mut ctx = [Ctx::default(); 1024];
    for (c, row) in ctx.iter_mut().zip(CABAC_INIT_MN.iter()) {
        if let Some(&(m, n)) = row.get(col) {
            *c = Ctx::new(m, n, slice_qp);
        }
    }
    Ok(ctx)
}

/// The CABAC decoder of one slice: the 1024 context variables (ctxIdx 0..=1023; 276 is unused,
/// see [`Cabac::terminate`]) and the arithmetic decoding engine over the slice's RBSP.
///
/// The 9-bit codIOffset is kept scaled inside a wide register: `value = codIOffset << k | next
/// k bits of the stream`. Comparing the offset with a range is then `value >= range << k`,
/// renormalisation is just `k -= shift` and the bits are fetched 32 at a time. The spec bit
/// position (what the model would have read) is `r.pos() + floor - k`.
///
/// Fetching past the end of the data supplies zero bits (`r` then stays at the end); the model
/// would fail at the first renormalisation bit beyond the end, which is detected exactly: the
/// bits fetched beyond the end are `floor`, and `k < floor` means the model has consumed one of
/// them.
pub(crate) struct Cabac<'a> {
    r: BitReader<'a>,
    /// A copy of the reader as given to [`Cabac::new`], to move `r` back ([`Cabac::reader`]).
    base: BitReader<'a>,
    /// codIRange, 256..=510 between bins.
    range: u32,
    /// `codIOffset << k | look-ahead bits`.
    value: u64,
    /// Look-ahead bits in `value`; at least 7 between bins (a renormalisation shifts by at
    /// most 7).
    k: u32,
    /// Bits fetched beyond the end of the data; `u32::MAX` after [`Cabac::reader`] until
    /// [`Cabac::reinit`], so that any bin fails.
    floor: u32,
    /// `max(floor, 7)`: below this `k` needs attention ([`Cabac::settle`]).
    lim: u32,
    ctx: [Ctx; 1024],
    /// The macroblocks are field coded: residual_block_cabac takes the contexts of Table 9-34
    /// for field coded blocks. False after [`Cabac::new`].
    pub(crate) field: bool,
}

impl<'a> Cabac<'a> {
    /// 9.3.1: initialises every context from `cabac_tables::CABAC_INIT_MN` for SliceQPY
    /// `slice_qp`, column 0 for an I slice (`init_idc` None) or `1 + cabac_init_idc` for a P
    /// slice, then the engine (9.3.1.2) reading 9 bits from `r`. `r` must sit at the first bit
    /// after the cabac_alignment_one_bits (byte aligned).
    ///
    /// Errors: InvalidData("truncated"), InvalidData for codIOffset 510 or 511, InvalidData for
    /// `init_idc` above 2.
    pub(crate) fn new(r: BitReader<'a>, slice_qp: i32, init_idc: Option<u8>) -> Result<Self> {
        let mut c = Self {
            base: r.clone(),
            r,
            range: 510,
            value: 0,
            k: 0,
            floor: 0,
            lim: 7,
            ctx: init_contexts(slice_qp, init_idc)?,
            field: false,
        };
        c.reinit()?;
        Ok(c)
    }

    /// 9.3.1.2 again (after the I_PCM samples): codIRange = 510, codIOffset = read_bits(9).
    /// The contexts are kept; the reader must already be at the right bit (see
    /// [`Cabac::reader`]).
    pub(crate) fn reinit(&mut self) -> Result<()> {
        self.range = 510;
        self.floor = 0;
        self.lim = 7;
        let v = self.r.u(9)?;
        if v >= 510 {
            return Err(Error::InvalidData("codIOffset 510 or 511"));
        }
        self.value = u64::from(v);
        self.k = 0;
        self.refill();
        Ok(())
    }

    /// The underlying reader moved to the spec bit position, for pcm_alignment_zero_bit and
    /// pcm samples after a terminate bin equal to 1. The look-ahead is dropped: call
    /// [`Cabac::reinit`] before the next bin (every bin fails until then).
    pub(crate) fn reader(&mut self) -> &mut BitReader<'a> {
        if self.floor != u32::MAX {
            // Between bins k >= floor, so the position is inside the data.
            let end = self.r.pos().saturating_add(self.floor as usize);
            let target = end.saturating_sub(self.k as usize);
            let mut r = self.base.clone();
            // `target` is at most the data length, so the skip cannot fail.
            let _ = r.skip(target.saturating_sub(r.pos()));
            self.r = r;
            self.value = 0;
            self.k = 0;
            self.floor = u32::MAX;
            self.lim = u32::MAX;
        }
        &mut self.r
    }

    /// The spec bit position, for the tests.
    #[cfg(test)]
    fn spec_pos(&self) -> usize {
        self.r.pos() + self.floor as usize - self.k as usize
    }

    /// Fetches 32 more look-ahead bits. Called with `k < 16`, so `value` (below `range << k`,
    /// 9 bits more than `k`) stays below 2^57.
    fn refill(&mut self) {
        let adv = self.r.bits_left().min(32);
        self.value = (self.value << 32) | u64::from(self.r.peek(32));
        // `adv` is at most the bits left, so the skip cannot fail.
        let _ = self.r.skip(adv);
        self.k += 32;
        // At most 32.
        self.floor = self.floor.saturating_add((32 - adv) as u32);
        self.lim = self.floor.max(7);
    }

    /// Slow path after a bin left `k < lim`: the model read a bit beyond the end of the data
    /// (error), or the look-ahead is running low.
    #[cold]
    #[inline(never)]
    fn settle(&mut self) -> Result<()> {
        if self.k < self.floor {
            return Err(TRUNCATED);
        }
        if self.k < 7 {
            self.refill();
        }
        Ok(())
    }

    /// The engine registers, for a loop of bins ([`Engine`]).
    pub(crate) fn engine(&mut self) -> Engine<'_, 'a> {
        Engine {
            range: self.range,
            value: self.value,
            k: self.k,
            lim: self.lim,
            c: self,
        }
    }

    /// [`Engine::decision`] for one bin.
    pub(crate) fn decision(&mut self, ctx_idx: usize) -> Result<bool> {
        self.engine().decision(ctx_idx)
    }

    /// [`Engine::bypass`] for one bin.
    pub(crate) fn bypass(&mut self) -> Result<bool> {
        self.engine().bypass()
    }

    /// DecodeTerminate (9.3.3.2.4), ctxIdx 276: end_of_slice_flag and the I_PCM bin of mb_type.
    /// On true there is no renormalisation and the spec bit position is just past the last
    /// flushed bit (the rbsp_stop_one_bit for end_of_slice_flag).
    pub(crate) fn terminate(&mut self) -> Result<bool> {
        self.range -= 2;
        if self.value >= u64::from(self.range) << self.k {
            return Ok(true);
        }
        if self.range < 256 {
            self.range <<= 1;
            self.k = self.k.saturating_sub(1);
            if self.k < self.lim {
                self.settle()?;
            }
        }
        Ok(false)
    }
}

/// The arithmetic decoding registers of a [`Cabac`], copied out so that a loop of bins keeps
/// them in machine registers; dropping it stores them back, also after an error.
pub(crate) struct Engine<'c, 'a> {
    c: &'c mut Cabac<'a>,
    range: u32,
    value: u64,
    k: u32,
    lim: u32,
}

impl Engine<'_, '_> {
    /// DecodeDecision (9.3.3.2.1) with the context variable `ctx_idx`, which is updated
    /// (9.3.3.2.1.1), then RenormD (9.3.3.2.2). `ctx_idx` is never 276; an index past 1023 is
    /// InvalidData("ctxIdx").
    #[inline(always)]
    pub(crate) fn decision(&mut self, ctx_idx: usize) -> Result<bool> {
        let ctx = self
            .c
            .ctx
            .get_mut(ctx_idx)
            .ok_or(Error::InvalidData("ctxIdx"))?;
        let s = *ctx;
        let lps = s.lps_range((self.range >> 6) & 3);
        // range >= 256 > lps.
        let mps_range = self.range - lps;
        let scaled = u64::from(mps_range) << self.k;
        let bin = if self.value < scaled {
            self.range = mps_range;
            ctx.s = NEXT_MPS.get(usize::from(s.s & 127)).copied().unwrap_or(s.s);
            s.mps()
        } else {
            self.value -= scaled;
            self.range = lps;
            ctx.s = NEXT_LPS.get(usize::from(s.s & 127)).copied().unwrap_or(s.s);
            !s.mps()
        };
        // RenormD: shift until the range is >= 256 (at most 7 bits).
        let sh = self.range.leading_zeros().saturating_sub(23);
        self.range <<= sh;
        self.k = self.k.saturating_sub(sh);
        if self.k < self.lim {
            self.settle()?;
        }
        Ok(bin)
    }

    /// DecodeBypass (9.3.3.2.3).
    #[inline(always)]
    pub(crate) fn bypass(&mut self) -> Result<bool> {
        self.k = self.k.saturating_sub(1);
        let scaled = u64::from(self.range) << self.k;
        let bin = self.value >= scaled;
        if bin {
            self.value -= scaled;
        }
        if self.k < self.lim {
            self.settle()?;
        }
        Ok(bin)
    }

    /// [`Cabac::settle`] on the copied registers.
    #[inline(always)]
    fn settle(&mut self) -> Result<()> {
        (self.c.value, self.c.k) = (self.value, self.k);
        let done = self.c.settle();
        (self.value, self.k, self.lim) = (self.c.value, self.c.k, self.c.lim);
        done
    }
}

impl Drop for Engine<'_, '_> {
    #[inline(always)]
    fn drop(&mut self) {
        (self.c.range, self.c.value, self.c.k) = (self.range, self.value, self.k);
    }
}

/// Test-only CABAC encoder (9.3.4, informative) with its own copy of the contexts, initialised
/// exactly as [`Cabac::new`]: unit tests of cabac.rs, cabac_mb.rs and mb.rs build slice data
/// with it.
#[cfg(test)]
pub(crate) struct Encoder {
    bits: Vec<bool>,
    low: u32,
    range: u32,
    first: bool,
    outstanding: u32,
    ctx: [Ctx; 1024],
}

#[cfg(test)]
impl Encoder {
    /// 9.3.1.1 for the same arguments as [`Cabac::new`], then 9.3.4.1.
    pub(crate) fn new(slice_qp: i32, init_idc: Option<u8>) -> Self {
        Self {
            bits: Vec::new(),
            low: 0,
            range: 510,
            first: true,
            outstanding: 0,
            ctx: init_contexts(slice_qp, init_idc).expect("cabac_init_idc"),
        }
    }

    /// PutBit (Figure 9-7).
    fn put_bit(&mut self, b: bool) {
        if self.first {
            self.first = false;
        } else {
            self.bits.push(b);
        }
        while self.outstanding > 0 {
            self.bits.push(!b);
            self.outstanding -= 1;
        }
    }

    /// RenormE (Figure 9-6).
    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(false);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(true);
            } else {
                self.low -= 256;
                self.outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    /// EncodeDecision (9.3.4.2) of `bin` with the context `ctx_idx` (not 276).
    pub(crate) fn decision(&mut self, ctx_idx: usize, bin: bool) {
        let ctx = &mut self.ctx[ctx_idx];
        let lps = ctx.lps_range((self.range >> 6) & 3);
        self.range -= lps;
        if bin != ctx.mps() {
            self.low += self.range;
            self.range = lps;
        }
        ctx.update(bin);
        self.renorm();
    }

    /// EncodeBypass (9.3.4.4).
    pub(crate) fn bypass(&mut self, bin: bool) {
        self.low <<= 1;
        if bin {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put_bit(true);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(false);
        } else {
            self.low -= 512;
            self.outstanding += 1;
        }
    }

    /// EncodeTerminate (9.3.4.5), with EncodeFlush when `bin` is true.
    pub(crate) fn terminate(&mut self, bin: bool) {
        self.range -= 2;
        if bin {
            self.low += self.range;
            self.range = 2;
            self.renorm();
            self.put_bit((self.low >> 9) & 1 == 1);
            let v = ((self.low >> 7) & 3) | 1;
            self.bits.push(v & 2 != 0);
            self.bits.push(v & 1 != 0);
        } else {
            self.renorm();
        }
    }

    /// After `terminate(true)` for the I_PCM bin of mb_type: zero bits up to a byte boundary
    /// (pcm_alignment_zero_bit), `samples` as bytes (384 for a 4:2:0 macroblock), then a
    /// restarted engine (9.3.4.1; the contexts are kept), as the decoder's
    /// [`Cabac::reader`] / [`Cabac::reinit`] expect.
    pub(crate) fn pcm(&mut self, samples: &[u8]) {
        while !self.bits.len().is_multiple_of(8) {
            self.bits.push(false);
        }
        for &b in samples {
            for i in (0..8).rev() {
                self.bits.push((b >> i) & 1 == 1);
            }
        }
        self.low = 0;
        self.range = 510;
        self.first = true;
        self.outstanding = 0;
    }

    /// After `terminate(true)` for end_of_slice_flag: the bits packed most significant first,
    /// zero padded to whole bytes (the last flushed 1 bit is the rbsp_stop_one_bit).
    pub(crate) fn finish(self) -> Vec<u8> {
        self.bits
            .chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u8, |b, (i, &x)| if x { b | (0x80 >> i) } else { b })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_of(state: u8, mps: u8) -> Ctx {
        Ctx {
            s: (state << 1) | mps,
        }
    }

    fn lcg(s: &mut u64) -> u32 {
        *s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*s >> 33) as u32
    }

    /// The one-bit-at-a-time engine of the spec model (9.3.3.2): the reference for [`Cabac`].
    struct RefCabac<'a> {
        r: BitReader<'a>,
        range: u32,
        offset: u32,
        ctx: [Ctx; 1024],
    }

    impl<'a> RefCabac<'a> {
        fn new(r: BitReader<'a>, qp: i32, idc: Option<u8>) -> Result<Self> {
            let mut c = Self {
                r,
                range: 510,
                offset: 0,
                ctx: init_contexts(qp, idc)?,
            };
            c.reinit()?;
            Ok(c)
        }

        fn reinit(&mut self) -> Result<()> {
            self.range = 510;
            self.offset = self.r.u(9)?;
            if self.offset >= 510 {
                return Err(Error::InvalidData("codIOffset 510 or 511"));
            }
            Ok(())
        }

        fn renorm(&mut self) -> Result<()> {
            while self.range < 256 {
                self.range <<= 1;
                self.offset = (self.offset << 1) | self.r.u(1)?;
            }
            Ok(())
        }

        fn decision(&mut self, i: usize) -> Result<bool> {
            let ctx = &mut self.ctx[i];
            let lps = ctx.lps_range((self.range >> 6) & 3);
            self.range -= lps;
            let bin = if self.offset >= self.range {
                self.offset -= self.range;
                self.range = lps;
                !ctx.mps()
            } else {
                ctx.mps()
            };
            ctx.update(bin);
            self.renorm()?;
            Ok(bin)
        }

        fn bypass(&mut self) -> Result<bool> {
            self.offset = (self.offset << 1) | self.r.u(1)?;
            if self.offset >= self.range {
                self.offset -= self.range;
                Ok(true)
            } else {
                Ok(false)
            }
        }

        fn terminate(&mut self) -> Result<bool> {
            self.range -= 2;
            if self.offset >= self.range {
                return Ok(true);
            }
            self.renorm()?;
            Ok(false)
        }
    }

    #[test]
    fn known_bins() {
        // Context 0 of an I slice at QP 26: (m, n) = (20, -15), preCtxState = 32 - 15 = 17, so
        // pStateIdx 46, valMPS 0.
        let mut c = Cabac::new(BitReader::new(&[0; 8]), 26, None).unwrap();
        assert_eq!(c.ctx[0], ctx_of(46, 0));
        // codIOffset 0: always the MPS (0) and bypass 0.
        for _ in 0..6 {
            assert!(!c.decision(0).unwrap());
        }
        assert!(!c.bypass().unwrap());
        assert!(!c.terminate().unwrap());
        // 0xFE 0x00...: codIOffset = 0b1_1111_1100 = 508. qCodIRangeIdx = (510 >> 6) & 3 = 3,
        // rangeTabLPS[46][3] = 21, so the MPS range is 489 <= 508: LPS, bin 1, offset 19.
        let mut c = Cabac::new(BitReader::new(&[0xFE, 0, 0, 0, 0, 0]), 26, None).unwrap();
        assert!(c.decision(0).unwrap());
        // New state: transIdxLPS[46] = 32 with valMPS still 0; spec position 9 + 4 renorm bits.
        assert_eq!(c.ctx[0], ctx_of(32, 0));
        assert_eq!(c.spec_pos(), 13);
        // Range 21 << 4 = 336 (qCodIRangeIdx 1), offset 19 << 4 = 304. rangeTabLPS[32][1] = 33,
        // MPS range 303 <= 304: LPS again.
        assert!(c.decision(0).unwrap());
    }

    /// One random operation on both engines; the two results.
    fn step(r: u32, rf: &mut RefCabac, nw: &mut Cabac) -> (Result<bool>, Result<bool>) {
        let i = (r >> 8) as usize % 1024;
        match r % 8 {
            0..=4 => (rf.decision(i), nw.decision(i)),
            5 | 6 => (rf.bypass(), nw.bypass()),
            _ => (rf.terminate(), nw.terminate()),
        }
    }

    #[test]
    fn matches_reference_engine_on_random_streams() {
        for seed in 1..300u64 {
            let mut s = seed;
            let len = (lcg(&mut s) % 48) as usize + if seed.is_multiple_of(5) { 600 } else { 0 };
            let mut data: Vec<u8> = (0..len).map(|_| (lcg(&mut s) >> 5) as u8).collect();
            // Some seeds start with 0xFF: codIOffset 510/511 is rejected by both engines.
            if let Some(b) = data.first_mut().filter(|_| seed.is_multiple_of(16)) {
                *b = 0xFF;
            }
            let qp = (lcg(&mut s) % 52) as i32;
            let idc = [None, Some(0), Some(1), Some(2)][seed as usize % 4];
            let a0 = RefCabac::new(BitReader::new(&data), qp, idc);
            let b0 = Cabac::new(BitReader::new(&data), qp, idc);
            assert_eq!(a0.is_err(), b0.is_err(), "seed {seed}");
            let (Ok(mut rf), Ok(mut nw)) = (a0, b0) else {
                continue;
            };
            for st in 0..800 {
                let r = lcg(&mut s);
                if r.is_multiple_of(61) {
                    // PCM style: reader at the spec position, then re-initialisation.
                    let n = (r >> 8) % 20;
                    assert_eq!(
                        rf.r.u(n).ok(),
                        nw.reader().u(n).ok(),
                        "seed {seed} step {st}"
                    );
                    assert_eq!(rf.r.pos(), nw.reader().pos(), "seed {seed} step {st}");
                    let (x, y) = (rf.reinit(), nw.reinit());
                    assert_eq!(x, y, "seed {seed} step {st}");
                    if x.is_err() {
                        break;
                    }
                    continue;
                }
                let (x, y) = step(r, &mut rf, &mut nw);
                assert_eq!(x, y, "seed {seed} step {st}");
                if x.is_err() {
                    break;
                }
                assert_eq!(rf.r.pos(), nw.spec_pos(), "seed {seed} step {st}");
                if r % 8 == 7 && x == Ok(true) {
                    break;
                }
            }
            assert_eq!(rf.ctx, nw.ctx, "seed {seed}");
        }
    }

    #[test]
    fn a_held_engine_matches_reference_engine() {
        for seed in 1..300u64 {
            let mut s = seed;
            // Short streams end inside a run of bins, long ones refill inside one.
            let len =
                2 + (lcg(&mut s) % 48) as usize + if seed.is_multiple_of(5) { 600 } else { 0 };
            let data: Vec<u8> = (0..len).map(|_| (lcg(&mut s) >> 5) as u8).collect();
            let a0 = RefCabac::new(BitReader::new(&data), 26, Some(0));
            let b0 = Cabac::new(BitReader::new(&data), 26, Some(0));
            let (Ok(mut rf), Ok(mut nw)) = (a0, b0) else {
                continue;
            };
            let mut failed = false;
            for run in 0..40 {
                let mut held = nw.engine();
                for st in 0..1 + lcg(&mut s) % 60 {
                    let r = lcg(&mut s);
                    let i = (r >> 8) as usize % 1025;
                    // Index 1024 is past the contexts; the reference would panic on it.
                    let (x, y) = match r % 3 {
                        0 | 1 if i == 1024 => (Err(Error::InvalidData("ctxIdx")), held.decision(i)),
                        0 | 1 => (rf.decision(i), held.decision(i)),
                        _ => (rf.bypass(), held.bypass()),
                    };
                    assert_eq!(x, y, "seed {seed} run {run} step {st}");
                    failed = x == Err(TRUNCATED);
                    if x.is_err() {
                        break;
                    }
                }
                drop(held);
                assert_eq!(rf.ctx, nw.ctx, "seed {seed} run {run}");
                if failed {
                    // Past the end the engine stays failed.
                    assert!(nw.bypass().is_err(), "seed {seed} run {run}");
                    break;
                }
                assert_eq!(rf.r.pos(), nw.spec_pos(), "seed {seed} run {run}");
                let (x, y) = (rf.terminate(), nw.terminate());
                assert_eq!(x, y, "seed {seed} run {run}");
                if x != Ok(false) {
                    break;
                }
            }
        }
    }

    enum Op {
        Ctx(usize, bool),
        Bypass(bool),
        Terminate0,
    }

    #[test]
    fn round_trip_random_bins_and_terminate_position() {
        for seed in 1..40u64 {
            let mut s = seed;
            let qp = (lcg(&mut s) % 52) as i32;
            let idc = [None, Some(0), Some(1), Some(2)][seed as usize % 4];
            let n = 1 + lcg(&mut s) % 400;
            let mut ops = Vec::new();
            for _ in 0..n {
                let r = lcg(&mut s);
                // Skewed bins so that the contexts adapt and states move.
                let bin = (r >> 8).is_multiple_of(7);
                ops.push(match r % 8 {
                    0..=4 => Op::Ctx((r >> 12) as usize % 1024, bin),
                    5..=6 => Op::Bypass((r >> 8) & 1 == 1),
                    _ => Op::Terminate0,
                });
            }
            let mut e = Encoder::new(qp, idc);
            for op in &ops {
                match *op {
                    Op::Ctx(i, b) => e.decision(i, b),
                    Op::Bypass(b) => e.bypass(b),
                    Op::Terminate0 => e.terminate(false),
                }
            }
            e.terminate(true);
            let nbits = e.bits.len();
            assert_eq!(e.bits.last(), Some(&true));
            let data = e.finish();
            let mut d = Cabac::new(BitReader::new(&data), qp, idc).unwrap();
            for op in &ops {
                match *op {
                    Op::Ctx(i, b) => assert_eq!(d.decision(i).unwrap(), b, "seed {seed}"),
                    Op::Bypass(b) => assert_eq!(d.bypass().unwrap(), b, "seed {seed}"),
                    Op::Terminate0 => assert!(!d.terminate().unwrap(), "seed {seed}"),
                }
            }
            assert!(d.terminate().unwrap(), "seed {seed}");
            // The decoder has read exactly the bits the encoder wrote, the last one being 1.
            assert_eq!(d.reader().pos(), nbits, "seed {seed}");
        }
    }

    #[test]
    fn pcm_then_reinit_keeps_contexts() {
        let samples: Vec<u8> = (0..384u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut e = Encoder::new(30, Some(1));
        e.decision(3, true);
        e.decision(3, true);
        e.terminate(false);
        e.terminate(true);
        e.pcm(&samples);
        // The context of ctxIdx 3 carries over.
        e.decision(3, true);
        e.bypass(true);
        e.terminate(true);
        let data = e.finish();
        let mut d = Cabac::new(BitReader::new(&data), 30, Some(1)).unwrap();
        assert!(d.decision(3).unwrap());
        assert!(d.decision(3).unwrap());
        assert!(!d.terminate().unwrap());
        assert!(d.terminate().unwrap());
        let r = d.reader();
        while !r.pos().is_multiple_of(8) {
            assert!(!r.flag().unwrap());
        }
        for &b in &samples {
            assert_eq!(r.byte().unwrap(), b);
        }
        d.reinit().unwrap();
        assert!(d.decision(3).unwrap());
        assert!(d.bypass().unwrap());
        assert!(d.terminate().unwrap());
    }

    #[test]
    fn invalid_initial_offset_is_an_error() {
        // 0xFF 0x80: 511 and 0xFF 0x00: 510 are invalid, 0xFE 0x80: 509 is fine.
        assert!(Cabac::new(BitReader::new(&[0xFF, 0x80, 0, 0]), 26, None).is_err());
        assert!(Cabac::new(BitReader::new(&[0xFF, 0x00, 0, 0]), 26, None).is_err());
        assert!(Cabac::new(BitReader::new(&[0xFE, 0x80, 0, 0]), 26, None).is_ok());
    }

    #[test]
    fn bad_arguments_are_errors() {
        let data = [0u8; 16];
        assert_eq!(
            Cabac::new(BitReader::new(&data), 26, Some(3)).err(),
            Some(Error::InvalidData("cabac_init_idc"))
        );
        let mut c = Cabac::new(BitReader::new(&data), 26, Some(2)).unwrap();
        assert_eq!(c.decision(1024), Err(Error::InvalidData("ctxIdx")));
        assert!(c.decision(1023).is_ok());
    }

    #[test]
    fn bins_after_reader_without_reinit_do_not_panic() {
        let data = [0u8; 16];
        let mut d = Cabac::new(BitReader::new(&data), 30, None).unwrap();
        let _ = d.reader().u(3);
        assert!(d.decision(0).is_err());
        let mut d = Cabac::new(BitReader::new(&data), 30, None).unwrap();
        d.reader();
        d.reader();
        assert!(d.bypass().is_err());
        let mut d = Cabac::new(BitReader::new(&data), 30, None).unwrap();
        d.reader();
        let _ = d.terminate();
    }

    #[test]
    fn truncated_data_is_an_error() {
        assert!(Cabac::new(BitReader::new(&[0xFF]), 26, None).is_err());
        // 16 bits: 9 at init, then 7 bypass bins, the 8th runs out of data.
        let data = [0u8, 0];
        let mut d = Cabac::new(BitReader::new(&data), 26, None).unwrap();
        for _ in 0..7 {
            assert!(!d.bypass().unwrap());
        }
        assert!(d.bypass().is_err());
    }

    #[test]
    fn ctx_init_by_hand() {
        // (m, n) = (20, -15), QP 26: (20 * 26) >> 4 = 32, - 15 = 17 -> valMPS 0, pStateIdx 46.
        assert_eq!(Ctx::new(20, -15, 26), ctx_of(46, 0));
        // QP 51: (20 * 51) >> 4 = 63, - 15 = 48 -> valMPS 0, pStateIdx 15.
        assert_eq!(Ctx::new(20, -15, 51), ctx_of(15, 0));
        // (m, n) = (-9, 83), QP 26: (-234) >> 4 = -15 (arithmetic shift), + 83 = 68 -> valMPS 1,
        // pStateIdx 4.
        assert_eq!(Ctx::new(-9, 83, 26), ctx_of(4, 1));
        // SliceQPY is clipped to 0..=51: QP -7 acts as 0, QP 60 as 51.
        assert_eq!(Ctx::new(-9, 83, -7), Ctx::new(-9, 83, 0));
        assert_eq!(Ctx::new(-9, 83, 0), ctx_of(19, 1));
        assert_eq!(Ctx::new(-9, 83, 60), Ctx::new(-9, 83, 51));
        // preCtxState clipped to 1: (-50, 0) at QP 51 -> -160 -> 1, valMPS 0, pStateIdx 62.
        assert_eq!(Ctx::new(-50, 0, 51), ctx_of(62, 0));
        // preCtxState clipped to 126: (127, 127) at QP 51 -> 126 -> valMPS 1, pStateIdx 62.
        assert_eq!(Ctx::new(127, 127, 51), ctx_of(62, 1));
        // (0, 0): preCtxState clipped to 1.
        assert_eq!(Ctx::new(0, 0, 30), ctx_of(62, 0));
        // pre 63 -> valMPS 0, pStateIdx 0; pre 64 -> valMPS 1, pStateIdx 0.
        assert_eq!(Ctx::new(0, 63, 30), ctx_of(0, 0));
        assert_eq!(Ctx::new(0, 64, 30), ctx_of(0, 1));
    }

    #[test]
    fn init_uses_the_column() {
        let c = init_contexts(26, None).unwrap();
        assert_eq!(c[0], ctx_of(46, 0));
        // ctxIdx 11, Table 9-13: idc 0 (23, 33) -> (23 * 26) >> 4 = 37, + 33 = 70 -> MPS 1,
        // state 6; idc 2 (29, 16) -> 47 + 16 = 63 -> MPS 0, state 0.
        assert_eq!(init_contexts(26, Some(0)).unwrap()[11], ctx_of(6, 1));
        assert_eq!(init_contexts(26, Some(2)).unwrap()[11], ctx_of(0, 0));
    }

    #[test]
    fn tables_spot_checks() {
        assert_eq!(RANGE_TAB_LPS[0], [128, 176, 208, 240]);
        assert_eq!(RANGE_TAB_LPS[31], [29, 35, 41, 48]);
        assert_eq!(RANGE_TAB_LPS[32], [27, 33, 39, 45]);
        assert_eq!(RANGE_TAB_LPS[62], [6, 7, 8, 9]);
        assert_eq!(RANGE_TAB_LPS[63], [2, 2, 2, 2]);
        for (s, w) in RANGE_TAB_LPS.windows(2).enumerate() {
            assert!(TRANS_IDX_LPS[s + 1] as usize <= s + 1);
            for (a, b) in w[0].iter().zip(&w[1]) {
                assert!(b <= a);
            }
        }
        assert_eq!(TRANS_IDX_LPS[62], 38);
        assert_eq!(TRANS_IDX_LPS[63], 63);
        // transIdxMPS: +1, 62 -> 62, 63 -> 63; an LPS in state 0 flips valMPS.
        assert_eq!(NEXT_MPS[(10 << 1) | 1], (11 << 1) | 1);
        assert_eq!(NEXT_MPS[62 << 1], 62 << 1);
        assert_eq!(NEXT_MPS[63 << 1], 63 << 1);
        assert_eq!(NEXT_LPS[0], 1);
        assert_eq!(NEXT_LPS[1], 0);
        assert_eq!(NEXT_LPS[(40 << 1) | 1], (29 << 1) | 1);
    }
}
