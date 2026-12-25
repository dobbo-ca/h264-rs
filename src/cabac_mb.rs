//! The CABAC syntax elements of I, P and B slices (frame and field macroblocks, 4:2:0): their
//! binarization (9.3.2), ctxIdx derivation (9.3.3.1) including the ctxIdxInc rules that read the
//! neighbouring macroblocks (9.3.3.1.1), and residual_block_cabac (7.3.5.3.3, 9.3.3.1.3). mb.rs
//! owns the syntax order of 7.3.4 / 7.3.5 and the state it stores in [`MbInfo`]; this file
//! turns bins into values.
//!
//! Neighbour data comes in per call: [`Nb`] (mbAddrA / mbAddrB) and, for the rules that look
//! at blocks or partitions inside the current macroblock, `cur`, the current macroblock's
//! record as far as mb.rs has filled it. The [`MbInfo`] storage conventions (I_PCM: cbp 47 and
//! every cbf bit set; P_Skip and B_Skip: skip, cbp 0, cbf 0, mvd 0; direct quadrants: mvd 0) are
//! relied on.

use crate::cabac::{Cabac, Engine};
use crate::error::{Error, Result};
use crate::frame::{BLK_XY, MbInfo, MbKind, blk_at};

/// mbAddrA and mbAddrB (6.4.11.1) of the current macroblock: Some when available in the sense
/// of 6.4.8 (inside the picture, decoded, same slice: `Frame::avail` with `(-1, 0)` and
/// `(0, -1)`), with their stored records; in an MBAFF frame the stand-in of
/// `mbaff::left_column` and mbAddrB of Table 6-4. constrained_intra_pred_flag plays no part here
/// (it only matters for CABAC with data partitioning, which is unsupported).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Nb<'a> {
    pub a: Option<&'a MbInfo>,
    pub b: Option<&'a MbInfo>,
}

/// A transform block of residual() (7.3.5.3) with its ctxBlockCat (Table 9-42).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Block {
    /// Intra16x16DCLevel: ctxBlockCat 0, 16 coefficients.
    LumaDc,
    /// Intra16x16ACLevel[luma4x4BlkIdx]: ctxBlockCat 1, 15 coefficients.
    LumaAc(usize),
    /// LumaLevel4x4[luma4x4BlkIdx]: ctxBlockCat 2, 16 coefficients.
    Luma4x4(usize),
    /// ChromaDCLevel[iCbCr] (4:2:0): ctxBlockCat 3, 4 coefficients.
    ChromaDc(usize),
    /// ChromaACLevel[iCbCr][chroma4x4BlkIdx]: ctxBlockCat 4, 15 coefficients.
    ChromaAc(usize, usize),
    /// LumaLevel8x8[luma8x8BlkIdx] (transform_size_8x8_flag 1): ctxBlockCat 5, 64
    /// coefficients in 8x8 scan order, no coded_block_flag in 4:2:0 (7.3.5.3.3).
    Luma8x8(usize),
}

impl Block {
    /// maxNumCoeff (Table 9-42): the length of the block's coefficient list.
    pub(crate) fn max_num_coeff(self) -> usize {
        match self {
            Self::LumaDc | Self::Luma4x4(_) => 16,
            Self::Luma8x8(_) => 64,
            Self::LumaAc(_) | Self::ChromaAc(..) => 15,
            Self::ChromaDc(_) => 4,
        }
    }

    /// The bit of this block in [`MbInfo::cbf`] (Luma8x8: the bits of its four 4x4 blocks); 0
    /// for an index out of range.
    pub(crate) fn cbf_bit(self) -> u32 {
        let n = match self {
            Self::LumaAc(i) | Self::Luma4x4(i) if i < 16 => i,
            Self::ChromaAc(c, i) if c < 2 && i < 4 => 16 + 4 * c + i,
            // The four 4x4 blocks of the 8x8 block: its coded_block_flag is inferred 1 when it
            // is parsed (4:2:0), and a 4x4 neighbour reads the 8x8 block (9.3.3.1.1.9).
            Self::Luma8x8(i) if i < 4 => return 0xF << (4 * i),
            Self::LumaDc => 24,
            Self::ChromaDc(c) if c < 2 => 25 + c,
            _ => return 0,
        };
        1 << n
    }
}

/// 1 when `m` is available and `f` holds for it: condTermFlagN of the rules that read one
/// neighbouring macroblock.
fn cond(m: Option<&MbInfo>, f: impl Fn(&MbInfo) -> bool) -> usize {
    usize::from(m.is_some_and(f))
}

/// mb_skip_flag of a P slice: ctxIdx 11 + ctxIdxInc, ctxIdxInc (9.3.3.1.1.1) = condTermFlagA +
/// condTermFlagB, condTermFlagN = mbAddrN available and not P_Skip.
pub(crate) fn mb_skip_flag(c: &mut Cabac<'_>, nb: Nb<'_>) -> Result<bool> {
    c.decision(11 + mb_skip_inc(nb))
}

fn mb_skip_inc(nb: Nb<'_>) -> usize {
    cond(nb.a, |m| !m.skip) + cond(nb.b, |m| !m.skip)
}

/// ctxIdxInc of bin 0 of an I slice mb_type (9.3.3.1.1.3, ctxIdxOffset 3): condTermFlagN =
/// mbAddrN available and not I_NxN.
fn mb_type_i_inc(nb: Nb<'_>) -> usize {
    cond(nb.a, |m| m.kind != MbKind::I4x4) + cond(nb.b, |m| m.kind != MbKind::I4x4)
}

/// ctxIdx of bins 2..=6 of the I_16x16 bin strings of Table 9-36 as `[bin 2, bin 3, bin 4 when
/// b3 != 0, bin 4 when b3 == 0, bin 5 when b3 != 0, bin 5 when b3 == 0, bin 6]`: ctxIdxOffset 3
/// (Tables 9-39 and 9-41) in an I slice.
const I_SLICE_CTX: [usize; 7] = [6, 7, 8, 9, 9, 10, 10];
/// The same for the suffix of an intra mb_type in a P slice (ctxIdxOffset 17).
const P_SLICE_CTX: [usize; 7] = [18, 19, 19, 20, 20, 20, 20];

/// Bins 2.. of an I_16x16 mb_type (Table 9-36, after bin 0 = 1 and bin 1 = 0): coded block
/// pattern luma flag, chroma 0 / 1 / 2, prediction mode. Returns the Table 7-11 value 1..=24.
fn mb_type_i16(c: &mut Cabac<'_>, ctx: [usize; 7]) -> Result<u32> {
    let [c2, c3, c4a, c4b, c5a, c5b, c6] = ctx;
    let luma = c.decision(c2)?;
    let b3 = c.decision(c3)?;
    let chroma = if b3 {
        1 + u32::from(c.decision(c4a)?)
    } else {
        0
    };
    let (hi, lo) = if b3 {
        (c.decision(c5a)?, c.decision(c6)?)
    } else {
        (c.decision(c4b)?, c.decision(c5b)?)
    };
    Ok(1 + 2 * u32::from(hi) + u32::from(lo) + 4 * chroma + 12 * u32::from(luma))
}

/// mb_type of an I slice: 0..=25 as in Table 7-11 (0 I_NxN, 1..=24 I_16x16, 25 I_PCM).
/// Binarization Table 9-36, ctxIdxOffset 3: bin 0 ctxIdxInc (9.3.3.1.1.3) = condTermFlagA +
/// condTermFlagB with condTermFlagN = mbAddrN available and not I_NxN; bin 1 is DecodeTerminate
/// (I_PCM when 1); bins 2.. by Tables 9-39 and 9-41. After I_PCM the caller reads the samples
/// through [`Cabac::reader`] and calls [`Cabac::reinit`].
pub(crate) fn mb_type_i(c: &mut Cabac<'_>, nb: Nb<'_>) -> Result<u32> {
    if !c.decision(3 + mb_type_i_inc(nb))? {
        return Ok(0);
    }
    if c.terminate()? {
        return Ok(25);
    }
    mb_type_i16(c, I_SLICE_CTX)
}

/// mb_type of a P slice in the numbering of Table 7-13: 0..=3 (P_L0_16x16, P_L0_L0_16x8,
/// P_L0_L0_8x16, P_8x8; never 4: P_8x8ref0 has no bin string) or 5 + the Table 7-11 value of an
/// intra macroblock (5..=30, 30 = I_PCM). Prefix Table 9-37 at ctxIdxOffset 14, intra suffix
/// Table 9-36 at ctxIdxOffset 17 (no neighbour rule: its bin 0 has ctxIdxInc 0; bin 1 is
/// DecodeTerminate).
pub(crate) fn mb_type_p(c: &mut Cabac<'_>) -> Result<u32> {
    if !c.decision(14)? {
        let b1 = c.decision(15)?;
        let b2 = c.decision(if b1 { 17 } else { 16 })?;
        return Ok(match (b1, b2) {
            (false, false) => 0,
            (true, true) => 1,
            (true, false) => 2,
            (false, true) => 3,
        });
    }
    if !c.decision(17)? {
        return Ok(5);
    }
    if c.terminate()? {
        return Ok(30);
    }
    Ok(5 + mb_type_i16(c, P_SLICE_CTX)?)
}

/// sub_mb_type of a P slice: 0..=3 (Table 7-17), binarization Table 9-38, ctxIdx 21..=23.
pub(crate) fn sub_mb_type_p(c: &mut Cabac<'_>) -> Result<u32> {
    if c.decision(21)? {
        return Ok(0);
    }
    if !c.decision(22)? {
        return Ok(1);
    }
    Ok(if c.decision(23)? { 2 } else { 3 })
}

/// mb_skip_flag of a B slice: ctxIdx 24 + ctxIdxInc, the same neighbour rule as P (9.3.3.1.1.1:
/// condTermFlagN = mbAddrN available and not P_Skip / B_Skip, i.e. `!skip`).
pub(crate) fn mb_skip_flag_b(c: &mut Cabac<'_>, nb: Nb<'_>) -> Result<bool> {
    c.decision(24 + mb_skip_inc(nb))
}

/// The suffix of an intra mb_type in a B slice (ctxIdxOffset 32), as [`P_SLICE_CTX`].
const B_SLICE_CTX: [usize; 7] = [33, 34, 34, 35, 35, 35, 35];

/// mb_type of a B slice in the numbering of Table 7-14: 0..=22, or 23 + the Table 7-11 value of
/// an intra macroblock (23..=48, 48 = I_PCM). Prefix Table 9-37 (B rows) at ctxIdxOffset 27:
/// bin 0 27 + ctxIdxInc (9.3.3.1.1.3: condTermFlagN = mbAddrN available and not B_Skip /
/// B_Direct_16x16, i.e. `!direct_mb`), bin 1 27 + 3, bin 2 27 + (b1 != 0 ? 4 : 5) (Table
/// 9-41), bins 3.. 27 + 5. Intra suffix (prefix 111101) Table 9-36 at ctxIdxOffset 32: bin 0 32,
/// bin 1 DecodeTerminate (I_PCM), bins 2.. 33, 34, 32 + (b3 != 0 ? 2 : 3), 35, 35 (Tables 9-39,
/// 9-41).
pub(crate) fn mb_type_b(c: &mut Cabac<'_>, nb: Nb<'_>) -> Result<u32> {
    if !c.decision(27 + cond(nb.a, |m| !m.direct_mb) + cond(nb.b, |m| !m.direct_mb))? {
        return Ok(0);
    }
    if !c.decision(30)? {
        return Ok(1 + u32::from(c.decision(32)?));
    }
    let b2 = c.decision(31)?;
    let b3 = c.decision(32)?;
    let b4 = c.decision(32)?;
    let b5 = c.decision(32)?;
    let v = 4 * u32::from(b3) + 2 * u32::from(b4) + u32::from(b5);
    if !b2 {
        return Ok(3 + v);
    }
    match v {
        // Prefix 111101: the intra suffix.
        5 => {
            if !c.decision(32)? {
                return Ok(23);
            }
            if c.terminate()? {
                return Ok(48);
            }
            Ok(23 + mb_type_i16(c, B_SLICE_CTX)?)
        }
        6 => Ok(11),
        7 => Ok(22),
        _ => Ok(12 + 2 * v + u32::from(c.decision(32)?)),
    }
}

/// sub_mb_type of a B slice: 0..=12 (Table 7-18), binarization Table 9-38 (B rows),
/// ctxIdxOffset 36: bin 0 36, bin 1 37, bin 2 36 + (b1 != 0 ? 2 : 3), bins 3.. 39.
pub(crate) fn sub_mb_type_b(c: &mut Cabac<'_>) -> Result<u32> {
    if !c.decision(36)? {
        return Ok(0);
    }
    if !c.decision(37)? {
        return Ok(1 + u32::from(c.decision(39)?));
    }
    if !c.decision(38)? {
        let b3 = u32::from(c.decision(39)?);
        return Ok(3 + 2 * b3 + u32::from(c.decision(39)?));
    }
    if c.decision(39)? {
        return Ok(11 + u32::from(c.decision(39)?));
    }
    let b4 = u32::from(c.decision(39)?);
    Ok(7 + 2 * b4 + u32::from(c.decision(39)?))
}

/// ctxIdxInc of bin 0 of ref_idx_lX (9.3.3.1.1.6) for the partition at `(x, y)`: the partitions
/// covering `(x - 1, y)` and `(x, y - 1)`, as 8x8 quadrants of `cur` or `nb`.
fn ref_idx_inc(nb: Nb<'_>, cur: &MbInfo, (x, y): (usize, usize), list: usize) -> usize {
    let a = if x == 0 {
        ref_flag(nb.a, 2 * (y / 8) + 1, list)
    } else {
        ref_flag(Some(cur), 2 * (y / 8) + (x - 1) / 8, list)
    };
    let b = if y == 0 {
        ref_flag(nb.b, 2 + x / 8, list)
    } else {
        ref_flag(Some(cur), 2 * ((y - 1) / 8) + x / 8, list)
    };
    a + 2 * b
}

/// condTermFlagN of ref_idx_lX for the 8x8 quadrant `q` of `m`: predModeEqualFlagN 0 for a
/// direct quadrant (B_Skip and B_Direct_16x16 set every `direct` bit), and refIdxLX -1 (the
/// partition does not use list X) is never > 0.
fn ref_flag(m: Option<&MbInfo>, q: usize, list: usize) -> usize {
    cond(m, |m| {
        m.kind == MbKind::Inter
            && !m.skip
            && (m.direct >> q) & 1 == 0
            && m.ref_idx_lx(list).get(q).is_some_and(|&r| r > 0)
    })
}

/// ref_idx_lX of the partition whose upper-left luma sample is `(x, y)`: U binarization,
/// ctxIdxOffset 54, bin 0 ctxIdxInc by [`ref_idx_inc`], bin 1 58, bins 2.. 59. A value above
/// `max` (at most 31) is InvalidData.
fn ref_idx(
    c: &mut Cabac<'_>,
    nb: Nb<'_>,
    cur: &MbInfo,
    at: (usize, usize),
    max: u32,
    list: usize,
) -> Result<u32> {
    let max = max.min(31);
    let mut ctx = 54 + ref_idx_inc(nb, cur, at, list);
    let mut v = 0;
    while c.decision(ctx)? {
        v += 1;
        if v > max {
            return Err(Error::InvalidData(if list == 0 {
                "ref_idx_l0"
            } else {
                "ref_idx_l1"
            }));
        }
        ctx = if v == 1 { 58 } else { 59 };
    }
    Ok(v)
}

/// ref_idx_l0 of the partition whose upper-left luma sample is `(x, y)` inside the macroblock
/// (a P_8x8 or B_8x8 sub-macroblock: its 8x8 quadrant origin). U binarization, ctxIdxOffset 54.
/// Bin 0 ctxIdxInc (9.3.3.1.1.6) = condTermFlagA + 2 * condTermFlagB from the partitions
/// covering `(x - 1, y)` (A) and `(x, y - 1)` (B): inside the macroblock `cur` (kind Inter, the
/// ref_idx of the partitions before this one stored in `cur.ref_idx`), else `nb.a` / `nb.b`.
/// condTermFlagN = available, kind Inter, not P_Skip / B_Skip, not a direct quadrant, and
/// ref_idx of that 8x8 quadrant > 0. A value above `max` (num_ref_idx_l0_active_minus1, at most
/// 31) is InvalidData("ref_idx_l0"), found after at most `max + 1` bins.
pub(crate) fn ref_idx_l0(
    c: &mut Cabac<'_>,
    nb: Nb<'_>,
    cur: &MbInfo,
    at: (usize, usize),
    max: u32,
) -> Result<u32> {
    ref_idx(c, nb, cur, at, max, 0)
}

/// ref_idx_l1: as [`ref_idx_l0`] with the list 1 fields (`MbInfo::ref_idx_l1`), error
/// InvalidData("ref_idx_l1").
pub(crate) fn ref_idx_l1(
    c: &mut Cabac<'_>,
    nb: Nb<'_>,
    cur: &MbInfo,
    at: (usize, usize),
    max: u32,
) -> Result<u32> {
    ref_idx(c, nb, cur, at, max, 1)
}

/// Abs(mvd_lX) component `comp` of the 4x4 block `blk` of `m` (0 when `m` is unavailable;
/// intra, skipped, direct and not-list-X partitions store 0).
fn abs_mvd(m: Option<&MbInfo>, blk: usize, comp: usize, list: usize) -> usize {
    m.and_then(|m| m.mvd_lx(list).get(blk))
        .and_then(|v| v.get(comp))
        .map_or(0, |&v| usize::from(v))
}

/// ctxIdxInc of bin 0 of mvd_lX (9.3.3.1.1.7) for the partition at `(x, y)`.
fn mvd_inc(nb: Nb<'_>, cur: &MbInfo, (x, y): (usize, usize), comp: usize, list: usize) -> usize {
    let a = if x == 0 {
        abs_mvd(nb.a, blk_at(15, y), comp, list)
    } else {
        abs_mvd(Some(cur), blk_at(x - 1, y), comp, list)
    };
    let b = if y == 0 {
        abs_mvd(nb.b, blk_at(x, 15), comp, list)
    } else {
        abs_mvd(Some(cur), blk_at(x, y - 1), comp, list)
    };
    match a + b {
        0..=2 => 0,
        3..=32 => 1,
        _ => 2,
    }
}

/// mvd_lX[..][..][comp] (comp 0 horizontal, otherwise vertical) of the (sub-)partition whose
/// upper-left luma sample is `(x, y)`. UEG3 with signedValFlag 1 and uCoff 9 (9.3.2.3): prefix
/// at ctxIdxOffset 40 (comp 0) or 47 (comp 1), suffix and sign bypass. Result in
/// -32768..=32767, else InvalidData; the Exp-Golomb suffix loop is bounded.
fn mvd(
    c: &mut Cabac<'_>,
    nb: Nb<'_>,
    cur: &MbInfo,
    at: (usize, usize),
    comp: usize,
    list: usize,
) -> Result<i32> {
    let bad = || Error::InvalidData(if list == 0 { "mvd_l0" } else { "mvd_l1" });
    let comp = usize::from(comp != 0);
    let base = if comp == 0 { 40 } else { 47 };
    if !c.decision(base + mvd_inc(nb, cur, at, comp, list))? {
        return Ok(0);
    }
    let mut abs = 1usize;
    // Bins 1..=8: ctxIdxInc 3, 4, 5, 6, 6, 6, 6, 6 (Table 9-39).
    while abs < 9 && c.decision(base + (abs + 2).min(6))? {
        abs += 1;
    }
    if abs == 9 {
        let mut k = 3u32;
        while c.bypass()? {
            abs += 1 << k;
            k += 1;
            if k > 18 {
                return Err(bad());
            }
        }
        while k > 0 {
            k -= 1;
            abs += usize::from(c.bypass()?) << k;
        }
    }
    let v = i32::try_from(abs).map_err(|_| bad())?;
    let v = if c.bypass()? { -v } else { v };
    if (-32768..=32767).contains(&v) {
        Ok(v)
    } else {
        Err(bad())
    }
}

/// mvd_l0 of the partition at `(x, y)` inside the macroblock. Bin 0 ctxIdxInc (9.3.3.1.1.7)
/// from absMvdCompA + absMvdCompB of the 4x4 blocks at `(x - 1, y)` and `(x, y - 1)`: inside
/// the macroblock `cur.mvd` (the partitions before this one stored), else `nb` (`MbInfo::mvd`;
/// 0 when unavailable). See [`mvd`].
pub(crate) fn mvd_l0(
    c: &mut Cabac<'_>,
    nb: Nb<'_>,
    cur: &MbInfo,
    at: (usize, usize),
    comp: usize,
) -> Result<i32> {
    mvd(c, nb, cur, at, comp, 0)
}

/// mvd_l1: as [`mvd_l0`] with absMvdCompN from `MbInfo::mvd_l1` (0 for direct, skip, intra and
/// partitions without list 1 by the storage convention); error InvalidData("mvd_l1").
pub(crate) fn mvd_l1(
    c: &mut Cabac<'_>,
    nb: Nb<'_>,
    cur: &MbInfo,
    at: (usize, usize),
    comp: usize,
) -> Result<i32> {
    mvd(c, nb, cur, at, comp, 1)
}

/// mb_qp_delta: U binarization of the Table 9-3 mapped value (9.3.2.7), ctxIdxOffset 60. Bin 0
/// ctxIdxInc (9.3.3.1.1.5) is `prev_nonzero` as 0 / 1: the previous macroblock of the slice in
/// decoding order had an mb_qp_delta that was not 0 (false at the first macroblock of a slice
/// and after P_Skip, I_PCM or a macroblock without mb_qp_delta). Result in -26..=25, else
/// InvalidData("mb_qp_delta"); the unary loop stops after 53 bins.
pub(crate) fn mb_qp_delta(c: &mut Cabac<'_>, prev_nonzero: bool) -> Result<i32> {
    const BAD: Error = Error::InvalidData("mb_qp_delta");
    let mut k = 0i32;
    let mut ctx = 60 + usize::from(prev_nonzero);
    while c.decision(ctx)? {
        k += 1;
        if k > 52 {
            return Err(BAD);
        }
        ctx = if k == 1 { 62 } else { 63 };
    }
    let v = if k % 2 == 1 { (k + 1) / 2 } else { -(k / 2) };
    if v > 25 { Err(BAD) } else { Ok(v) }
}

/// prev_intra4x4_pred_mode_flag: one bin, ctxIdx 68.
pub(crate) fn prev_intra4x4_pred_mode_flag(c: &mut Cabac<'_>) -> Result<bool> {
    c.decision(68)
}

/// rem_intra4x4_pred_mode 0..=7: FL cMax 7, three bins at ctxIdx 69, the first bin the least
/// significant bit (9.3.2.4).
pub(crate) fn rem_intra4x4_pred_mode(c: &mut Cabac<'_>) -> Result<u8> {
    let b0 = u8::from(c.decision(69)?);
    let b1 = u8::from(c.decision(69)?);
    let b2 = u8::from(c.decision(69)?);
    Ok(b0 | (b1 << 1) | (b2 << 2))
}

/// condTermFlagN of intra_chroma_pred_mode (9.3.3.1.1.8).
fn chroma_mode_flag(m: &MbInfo) -> bool {
    matches!(m.kind, MbKind::I4x4 | MbKind::I16x16) && m.chroma_pred_mode != 0
}

/// intra_chroma_pred_mode 0..=3: TU cMax 3, ctxIdxOffset 64. Bin 0 ctxIdxInc (9.3.3.1.1.8) =
/// condTermFlagA + condTermFlagB, condTermFlagN = available, kind I4x4 or I16x16 and
/// `chroma_pred_mode` != 0; bins 1 and 2 ctxIdxInc 3.
pub(crate) fn intra_chroma_pred_mode(c: &mut Cabac<'_>, nb: Nb<'_>) -> Result<u8> {
    if !c.decision(64 + cond(nb.a, chroma_mode_flag) + cond(nb.b, chroma_mode_flag))? {
        return Ok(0);
    }
    if !c.decision(67)? {
        return Ok(1);
    }
    Ok(if c.decision(67)? { 3 } else { 2 })
}

/// ctxIdxInc of luma bin `b` of coded_block_pattern (9.3.3.1.1.4, ctxIdxOffset 73): `luma` holds
/// the bins decoded so far. 8x8 block b has left neighbour b - 1 (b odd) or block b + 1 of
/// mbAddrA, upper neighbour b - 2 (b >= 2) or block b + 2 of mbAddrB.
fn cbp_luma_inc(nb: Nb<'_>, luma: u8, b: usize) -> usize {
    let inside = |blk: usize| usize::from((luma >> blk) & 1 == 0);
    let a = if (b & 1) == 1 {
        inside(b - 1)
    } else {
        cbp_outside(nb.a, b + 1)
    };
    let up = if b >= 2 {
        inside(b - 2)
    } else {
        cbp_outside(nb.b, b + 2)
    };
    a + 2 * up
}

/// condTermFlagN of a luma bin for the 8x8 block `blk` of the neighbouring macroblock `m`.
fn cbp_outside(m: Option<&MbInfo>, blk: usize) -> usize {
    // I_PCM stores cbp 47 and a skipped macroblock 0.
    cond(m, |m| (m.cbp >> blk) & 1 == 0)
}

/// ctxIdxInc of chroma bin 0 or 1 of coded_block_pattern (9.3.3.1.1.4, ctxIdxOffset 77),
/// including the +4 of bin 1.
fn cbp_chroma_inc(nb: Nb<'_>, bin1: bool) -> usize {
    // CodedBlockPatternChroma >= 1 for bin 0, == 2 for bin 1.
    let need = if bin1 { 2 } else { 1 };
    cbp_chroma_flag(nb.a, need) + 2 * cbp_chroma_flag(nb.b, need) + if bin1 { 4 } else { 0 }
}

/// condTermFlagN of a chroma bin: I_PCM (stored as cbp 47), or not P_Skip (cbp 0) with
/// CodedBlockPatternChroma >= `need`.
fn cbp_chroma_flag(m: Option<&MbInfo>, need: u8) -> usize {
    cond(m, |m| m.cbp >> 4 >= need)
}

/// coded_block_pattern of a macroblock that is not I_16x16: CodedBlockPatternLuma |
/// CodedBlockPatternChroma << 4 (0..=47). Prefix FL cMax 15 at ctxIdxOffset 73 (bin b is the
/// bit of luma8x8BlkIdx b), suffix TU cMax 2 at ctxIdxOffset 77 (9.3.2.6). ctxIdxInc
/// (9.3.3.1.1.4) with the 8x8 neighbours of 6.4.11.2: for 8x8 blocks inside the current
/// macroblock the prior bins, else `nb.a` / `nb.b` (`MbInfo::cbp`).
pub(crate) fn coded_block_pattern(c: &mut Cabac<'_>, nb: Nb<'_>) -> Result<u8> {
    let mut luma = 0u8;
    for b in 0..4 {
        if c.decision(73 + cbp_luma_inc(nb, luma, b))? {
            luma |= 1 << b;
        }
    }
    let chroma = if !c.decision(77 + cbp_chroma_inc(nb, false))? {
        0
    } else {
        1 + u8::from(c.decision(77 + cbp_chroma_inc(nb, true))?)
    };
    Ok(luma | (chroma << 4))
}

/// transform_size_8x8_flag: one bin, ctxIdx 399 + ctxIdxInc (Table 9-34; 9.3.3.1.1.10, 9-20):
/// condTermFlagN = mbAddrN available and its transform_size_8x8_flag 1.
pub(crate) fn transform_size_8x8_flag(c: &mut Cabac<'_>, nb: Nb<'_>) -> Result<bool> {
    let inc = cond(nb.a, |m| m.transform_8x8) + cond(nb.b, |m| m.transform_8x8);
    c.decision(399 + inc)
}

/// mb_field_decoding_flag: one bin, ctxIdx 70 + `inc` (9.3.3.1.1.2).
pub(crate) fn mb_field_decoding_flag(c: &mut Cabac<'_>, inc: usize) -> Result<bool> {
    c.decision(70 + inc)
}

/// end_of_slice_flag: DecodeTerminate (ctxIdx 276).
pub(crate) fn end_of_slice_flag(c: &mut Cabac<'_>) -> Result<bool> {
    c.terminate()
}

/// The blocks whose coded_block_flag gives condTermFlagA and condTermFlagB of `blk`
/// (9.3.3.1.1.9): `(outside, block)`, outside meaning the block is in mbAddrA / mbAddrB and
/// not in the current macroblock.
fn cbf_neighbours(blk: Block) -> [(bool, Block); 2] {
    match blk {
        // Luma8x8 has no coded_block_flag in 4:2:0 (7.3.5.3.3): never asked.
        Block::LumaDc | Block::ChromaDc(_) | Block::Luma8x8(_) => [(true, blk); 2],
        Block::LumaAc(i) | Block::Luma4x4(i) => {
            let (bx, by) = BLK_XY.get(i).copied().unwrap_or_default();
            [
                if bx == 0 {
                    (true, Block::Luma4x4(blk_at(15, by)))
                } else {
                    (false, Block::Luma4x4(blk_at(bx - 4, by)))
                },
                if by == 0 {
                    (true, Block::Luma4x4(blk_at(bx, 15)))
                } else {
                    (false, Block::Luma4x4(blk_at(bx, by - 4)))
                },
            ]
        }
        Block::ChromaAc(ch, b) => [
            if (b & 1) == 0 {
                (true, Block::ChromaAc(ch, b + 1))
            } else {
                (false, Block::ChromaAc(ch, b - 1))
            },
            if b < 2 {
                (true, Block::ChromaAc(ch, b + 2))
            } else {
                (false, Block::ChromaAc(ch, b - 2))
            },
        ],
    }
}

/// ctxIdxInc of coded_block_flag (9.3.3.1.1.9) = condTermFlagA + 2 * condTermFlagB.
fn cbf_inc(nb: Nb<'_>, cur: &MbInfo, blk: Block) -> usize {
    let flag = |m: Option<&MbInfo>, b: Block| match m {
        None => usize::from(cur.kind.is_intra()),
        // I_PCM stores every bit set.
        Some(m) => usize::from(m.cbf & b.cbf_bit() != 0),
    };
    let [(out_a, blk_a), (out_b, blk_b)] = cbf_neighbours(blk);
    flag(if out_a { nb.a } else { Some(cur) }, blk_a)
        + 2 * flag(if out_b { nb.b } else { Some(cur) }, blk_b)
}

/// coeff_abs_level_minus1 (UEG0, uCoff 14; ctxIdxOffset `base` = 227 + ctxIdxBlockCatOffset).
#[inline(always)]
fn abs_level_minus1(
    c: &mut Engine<'_, '_>,
    base: usize,
    eq1: usize,
    gt1: usize,
    chroma_dc: bool,
) -> Result<usize> {
    let inc0 = if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
    if !c.decision(base + inc0)? {
        return Ok(0);
    }
    let ctx = base + 5 + gt1.min(if chroma_dc { 3 } else { 4 });
    let mut v = 1usize;
    while v < 14 && c.decision(ctx)? {
        v += 1;
    }
    if v == 14 {
        let mut k = 0u32;
        while c.bypass()? {
            v += 1 << k;
            k += 1;
            if k > 16 {
                return Err(Error::InvalidData("coeff_abs_level_minus1"));
            }
        }
        while k > 0 {
            k -= 1;
            v += usize::from(c.bypass()?) << k;
        }
    }
    Ok(v)
}

/// Table 9-43, ctxIdxInc of significant_coeff_flag by levelListIdx 0..=62, frame coded
/// macroblocks (ctxBlockCat 5).
const SIG8: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8,
    7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12,
    13, 11, 14, 10, 12,
];

/// Table 9-43, ctxIdxInc of significant_coeff_flag by levelListIdx 0..=62, field coded
/// macroblocks (ctxBlockCat 5).
const SIG8_FIELD: [u8; 63] = [
    0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 7, 8, 4, 5, 6, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8,
    11, 12, 11, 9, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8, 13, 13, 9, 9, 10, 10, 8, 13, 13, 9,
    9, 10, 10, 14, 14, 14, 14, 14,
];

/// Table 9-43, ctxIdxInc of last_significant_coeff_flag by levelListIdx 0..=62 (ctxBlockCat 5).
const LAST8: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
];

/// residual_block_cabac (7.3.5.3.3) of `blk` with startIdx 0 and endIdx maxNumCoeff - 1: writes
/// the levels in scan order to `coeff[..blk.max_num_coeff()]` (all 0 when coded_block_flag is
/// 0) and returns the number of non-zero levels. coded_block_flag ctxIdxInc (9.3.3.1.1.9) from
/// `nb`, `cur.cbf` (the blocks of this macroblock decoded so far) and `cur.kind` (an
/// unavailable neighbour counts 1 for an intra and 0 for an inter macroblock);
/// significant_coeff_flag, last_significant_coeff_flag and coeff_abs_level_minus1 by 9.3.3.1.3,
/// coeff_sign_flag bypass. `Luma8x8` has no coded_block_flag and takes the ctxIdxInc of the
/// first two from Table 9-43. With `c.field` the two flags have the contexts of field coded blocks
/// (Table 9-34), and `Luma8x8` takes the field column of Table 9-43. `coeff` shorter than
/// maxNumCoeff, or a level magnitude above 2^16 (bounded Exp-Golomb suffix), is InvalidData.
pub(crate) fn residual_block(
    c: &mut Cabac<'_>,
    nb: Nb<'_>,
    cur: &MbInfo,
    blk: Block,
    coeff: &mut [i32],
) -> Result<u8> {
    const BAD_LEVEL: Error = Error::InvalidData("coeff_abs_level_minus1");
    let n = blk.max_num_coeff();
    let out = coeff.get_mut(..n).ok_or(Error::InvalidData("coeff"))?;
    out.fill(0);
    if blk.cbf_bit() == 0 {
        return Err(Error::InvalidData("block index"));
    }
    // ctxIdxBlockCatOffset (Table 9-40) of coded_block_flag, significant / last and
    // coeff_abs_level_minus1.
    let (cbf_off, sig_off, abs_off) = match blk {
        Block::LumaDc => (0, 0, 0),
        Block::LumaAc(_) => (4, 15, 10),
        Block::Luma4x4(_) => (8, 29, 20),
        Block::ChromaDc(_) => (12, 44, 30),
        Block::ChromaAc(..) => (16, 47, 39),
        // ctxBlockCat 5 has its own ctxIdxOffsets (below) and no offset per category.
        Block::Luma8x8(_) => (0, 0, 0),
    };
    // ctxBlockCat 5: no coded_block_flag in 4:2:0; significant_coeff_flag 402 (field coded 436),
    // last_significant_coeff_flag 417 (451), coeff_abs_level_minus1 426 (Table 9-34).
    let cat5 = matches!(blk, Block::Luma8x8(_));
    if !cat5 && !c.decision(85 + cbf_off + cbf_inc(nb, cur, blk))? {
        return Ok(0);
    }
    let (sig_base, last_base, abs_base) = if cat5 {
        let (sig, last) = if c.field { (436, 451) } else { (402, 417) };
        (sig, last, 426)
    } else {
        let (sig, last) = if c.field { (277, 338) } else { (105, 166) };
        (sig + sig_off, last + sig_off, 227 + abs_off)
    };
    let chroma_dc = matches!(blk, Block::ChromaDc(_));
    let mut sig = [false; 64];
    let mut end = n - 1;
    let sig8 = if c.field { &SIG8_FIELD } else { &SIG8 };
    // The engine registers stay in locals for the loops over the coefficients.
    let mut c = c.engine();
    for (i, s) in sig.iter_mut().enumerate().take(n - 1) {
        let table = |t: &[u8; 63]| usize::from(t.get(i).copied().unwrap_or(0));
        let (inc, last_inc) = match blk {
            Block::Luma8x8(_) => (table(sig8), table(&LAST8)),
            Block::ChromaDc(_) => (i.min(2), i.min(2)),
            _ => (i, i),
        };
        if c.decision(sig_base + inc)? {
            *s = true;
            if c.decision(last_base + last_inc)? {
                end = i;
                break;
            }
        }
    }
    if let Some(s) = sig.get_mut(end) {
        *s = true;
    }
    let (mut eq1, mut gt1, mut count) = (0usize, 0usize, 0u8);
    for (i, &s) in sig.iter().enumerate().take(end + 1).rev() {
        if !s {
            continue;
        }
        let m1 = abs_level_minus1(&mut c, abs_base, eq1, gt1, chroma_dc)?;
        if m1 == 0 {
            eq1 += 1;
        } else {
            gt1 += 1;
        }
        let v = i32::try_from(m1 + 1).map_err(|_| BAD_LEVEL)?;
        let v = if c.bypass()? { -v } else { v };
        if let Some(o) = out.get_mut(i) {
            *o = v;
        }
        count += 1;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::cabac::Encoder;

    fn mb(kind: MbKind) -> MbInfo {
        MbInfo {
            kind,
            ..MbInfo::default()
        }
    }

    fn nbs<'a>(a: Option<&'a MbInfo>, b: Option<&'a MbInfo>) -> Nb<'a> {
        Nb { a, b }
    }

    /// Encodes with `enc`, optionally flushes (end_of_slice), decodes with `dec`.
    fn run<T>(
        idc: Option<u8>,
        flush: bool,
        enc: impl FnOnce(&mut Encoder),
        dec: impl FnOnce(&mut Cabac<'_>) -> Result<T>,
    ) -> Result<T> {
        let mut e = Encoder::new(26, idc);
        enc(&mut e);
        if flush {
            e.terminate(true);
        }
        let bytes = e.finish();
        let mut c = Cabac::new(BitReader::new(&bytes), 26, idc)?;
        dec(&mut c)
    }

    fn bits(s: &str) -> Vec<bool> {
        s.chars().map(|c| c == '1').collect()
    }

    /// Table 9-36 bin string of an I mb_type.
    fn i_bins(v: u32) -> Vec<bool> {
        match v {
            0 => vec![false],
            25 => vec![true, true],
            _ => {
                let t = v - 1;
                let (luma, chroma, pred) = (t / 12, (t / 4) % 3, t % 4);
                let mut b = vec![true, false, luma == 1];
                if chroma == 0 {
                    b.push(false);
                } else {
                    b.push(true);
                    b.push(chroma == 2);
                }
                b.push(pred & 2 != 0);
                b.push(pred & 1 != 0);
                b
            }
        }
    }

    /// Encodes `bins` of an I_16x16 style bin string with ctxIdxOffset `off` (3 or 17), bin 0
    /// at `off + inc0`, bin 1 terminate, bins 2.. by Tables 9-39 and 9-41.
    fn put_i(e: &mut Encoder, bins: &[bool], off: usize, inc0: usize) {
        let b3 = bins.get(3).copied().unwrap_or(false);
        for (i, &b) in bins.iter().enumerate() {
            let inc = match (off, i) {
                (_, 0) => inc0,
                (_, 1) => {
                    e.terminate(b);
                    continue;
                }
                (3, 2) => 3,
                (3, 3) => 4,
                (3, 4) => 6 - usize::from(b3),
                (3, 5) => 7 - usize::from(b3),
                (3, _) => 7,
                (_, 2) => 1,
                (_, 3) => 2,
                (_, 4) => 3 - usize::from(b3),
                _ => 3,
            };
            e.decision(off + inc, b);
        }
    }

    /// (9-6): Exp-Golomb suffix of order `k`.
    fn put_eg(e: &mut Encoder, mut suf: usize, mut k: u32) {
        loop {
            if suf >= 1 << k {
                e.bypass(true);
                suf -= 1 << k;
                k += 1;
            } else {
                e.bypass(false);
                while k > 0 {
                    k -= 1;
                    e.bypass((suf >> k) & 1 == 1);
                }
                break;
            }
        }
    }

    #[test]
    fn i_bin_strings_match_table_9_36() {
        for (v, s) in [
            (0, "0"),
            (1, "100000"),
            (4, "100011"),
            (5, "1001000"),
            (8, "1001011"),
            (12, "1001111"),
            (13, "101000"),
            (16, "101011"),
            (17, "1011000"),
            (24, "1011111"),
            (25, "11"),
        ] {
            assert_eq!(i_bins(v), bits(s), "mb_type {v}");
        }
    }

    #[test]
    fn mb_type_i_round_trip() {
        for v in 0..=25 {
            let got = run(
                None,
                v != 25,
                |e| put_i(e, &i_bins(v), 3, 0),
                |c| mb_type_i(c, Nb::default()),
            );
            assert_eq!(got.unwrap(), v);
        }
    }

    #[test]
    fn mb_type_p_round_trip() {
        let inter = [(0, "000"), (1, "011"), (2, "010"), (3, "001")];
        for (v, s) in inter {
            let b = bits(s);
            let put = |e: &mut Encoder| {
                e.decision(14, b[0]);
                e.decision(15, b[1]);
                e.decision(if b[1] { 17 } else { 16 }, b[2]);
            };
            assert_eq!(run(Some(1), true, put, mb_type_p).unwrap(), v);
        }
        for v in 5..=30 {
            let put = |e: &mut Encoder| {
                e.decision(14, true);
                put_i(e, &i_bins(v - 5), 17, 0);
            };
            assert_eq!(run(Some(2), v != 30, put, mb_type_p).unwrap(), v);
        }
    }

    #[test]
    fn sub_mb_type_round_trip() {
        for (v, s) in [(0, "1"), (1, "00"), (2, "011"), (3, "010")] {
            let put = |e: &mut Encoder| {
                for (i, b) in bits(s).into_iter().enumerate() {
                    e.decision(21 + i, b);
                }
            };
            assert_eq!(run(Some(0), true, put, sub_mb_type_p).unwrap(), v);
        }
    }

    #[test]
    fn ref_idx_round_trip_and_range() {
        // Table 9-39: bin 0 ctxIdxInc 0 (no neighbours), bin 1 4, bins 2.. 5.
        let ctx = |i: u32| match i {
            0 => 54,
            1 => 58,
            _ => 59,
        };
        let put = |v: u32| {
            move |e: &mut Encoder| {
                for i in 0..=v {
                    e.decision(ctx(i), i < v);
                }
            }
        };
        let cur = mb(MbKind::Inter);
        let dec = |c: &mut Cabac<'_>| ref_idx_l0(c, Nb::default(), &cur, (0, 0), 3);
        for v in 0..=3 {
            assert_eq!(run(Some(0), true, put(v), dec).unwrap(), v);
        }
        let got = run(Some(0), true, put(4), dec);
        assert_eq!(got, Err(Error::InvalidData("ref_idx_l0")));
    }

    fn put_mvd(e: &mut Encoder, v: i32, base: usize, inc0: usize) {
        let abs = v.unsigned_abs() as usize;
        for i in 0..9 {
            let bin = i < abs;
            let inc = if i == 0 { inc0 } else { (i + 2).min(6) };
            e.decision(base + inc, bin);
            if !bin {
                break;
            }
        }
        if abs >= 9 {
            put_eg(e, abs - 9, 3);
        }
        if v != 0 {
            e.bypass(v < 0);
        }
    }

    #[test]
    fn mvd_round_trip_and_range() {
        let cur = mb(MbKind::Inter);
        for comp in 0..2 {
            let base = 40 + 7 * comp;
            for v in [0, 1, -1, 8, -8, 9, -9, 10, -100, 100, 32767, -32767, -32768] {
                let got = run(
                    Some(0),
                    true,
                    |e| put_mvd(e, v, base, 0),
                    |c| mvd_l0(c, Nb::default(), &cur, (0, 0), comp),
                );
                assert_eq!(got.unwrap(), v, "comp {comp}");
            }
            let got = run(
                Some(0),
                true,
                |e| put_mvd(e, 32768, base, 0),
                |c| mvd_l0(c, Nb::default(), &cur, (0, 0), comp),
            );
            assert_eq!(got, Err(Error::InvalidData("mvd_l0")));
        }
    }

    #[test]
    fn mb_qp_delta_round_trip_and_range() {
        // Table 9-3: k odd -> (k + 1) / 2, k even -> -k / 2.
        let put = |k: usize, prev: bool| {
            move |e: &mut Encoder| {
                for i in 0..=k {
                    let ctx = match i {
                        0 => 60 + usize::from(prev),
                        1 => 62,
                        _ => 63,
                    };
                    e.decision(ctx, i < k);
                }
            }
        };
        for v in -26..=25i32 {
            let k = usize::try_from(if v > 0 { 2 * v - 1 } else { -2 * v }).unwrap();
            for prev in [false, true] {
                let got = run(Some(0), true, put(k, prev), |c| mb_qp_delta(c, prev));
                assert_eq!(got.unwrap(), v);
            }
        }
        for k in [51, 53] {
            let got = run(Some(0), true, put(k, false), |c| mb_qp_delta(c, false));
            assert_eq!(got, Err(Error::InvalidData("mb_qp_delta")), "k {k}");
        }
    }

    #[test]
    fn small_elements_round_trip() {
        for v in 0..8u8 {
            let put = |e: &mut Encoder| {
                for i in 0..3 {
                    e.decision(69, (v >> i) & 1 == 1);
                }
            };
            assert_eq!(run(Some(0), true, put, rem_intra4x4_pred_mode).unwrap(), v);
        }
        for f in [false, true] {
            let got = run(
                None,
                true,
                |e| e.decision(68, f),
                prev_intra4x4_pred_mode_flag,
            );
            assert_eq!(got.unwrap(), f);
        }
        for v in 0..4u8 {
            let put = |e: &mut Encoder| {
                e.decision(64, v > 0);
                if v > 0 {
                    e.decision(67, v > 1);
                }
                if v > 1 {
                    e.decision(67, v > 2);
                }
            };
            let got = run(None, true, put, |c| {
                intra_chroma_pred_mode(c, Nb::default())
            });
            assert_eq!(got.unwrap(), v);
        }
        let got = run(
            None,
            true,
            |e| e.terminate(false),
            |c| Ok((end_of_slice_flag(c)?, end_of_slice_flag(c)?)),
        );
        assert_eq!(got.unwrap(), (false, true));
    }

    #[test]
    fn coded_block_pattern_round_trip() {
        for v in 0..48u8 {
            let put = |e: &mut Encoder| {
                // No neighbour macroblocks: outside blocks count 0, inside blocks 1 when the
                // prior bin of that 8x8 block was 0.
                let bit = |b: usize| (v >> b) & 1 == 1;
                for b in 0..4usize {
                    let a = if b % 2 == 1 {
                        usize::from(!bit(b - 1))
                    } else {
                        0
                    };
                    let up = if b >= 2 { usize::from(!bit(b - 2)) } else { 0 };
                    e.decision(73 + a + 2 * up, bit(b));
                }
                let chroma = v >> 4;
                e.decision(77, chroma > 0);
                if chroma > 0 {
                    e.decision(77 + 4, chroma > 1);
                }
            };
            let got = run(Some(1), true, put, |c| {
                coded_block_pattern(c, Nb::default())
            });
            assert_eq!(got.unwrap(), v);
        }
    }

    #[test]
    fn inc_skip_and_mb_type_and_chroma_mode() {
        let mut skip = mb(MbKind::Inter);
        skip.skip = true;
        let p = mb(MbKind::Inter);
        // mb_type I: condTermFlagN 0 for unavailable and I_NxN.
        assert_eq!(mb_type_i_inc(Nb::default()), 0);
        let nxn = mb(MbKind::I4x4);
        let i16 = mb(MbKind::I16x16);
        let pcm = mb(MbKind::Pcm);
        assert_eq!(mb_type_i_inc(nbs(Some(&nxn), Some(&nxn))), 0);
        assert_eq!(mb_type_i_inc(nbs(Some(&i16), Some(&nxn))), 1);
        assert_eq!(mb_type_i_inc(nbs(Some(&pcm), Some(&i16))), 2);
        // mb_skip_flag: 1 for available and not skipped.
        assert_eq!(mb_skip_inc(nbs(Some(&skip), None)), 0);
        assert_eq!(mb_skip_inc(nbs(Some(&p), Some(&p))), 2);
        assert_eq!(mb_skip_inc(nbs(Some(&p), Some(&skip))), 1);
        // intra_chroma_pred_mode: intra with mode != 0 only.
        let mut m = mb(MbKind::I4x4);
        assert!(!chroma_mode_flag(&m));
        m.chroma_pred_mode = 2;
        assert!(chroma_mode_flag(&m));
        m.kind = MbKind::Pcm;
        assert!(!chroma_mode_flag(&m));
        m.kind = MbKind::Inter;
        assert!(!chroma_mode_flag(&m));
    }

    #[test]
    fn inc_ref_idx() {
        let mut cur = mb(MbKind::Inter);
        let mut left = mb(MbKind::Inter);
        left.ref_idx = [0, 2, 0, 1];
        let mut up = mb(MbKind::Inter);
        up.ref_idx = [0, 0, 3, 0];
        let nb = nbs(Some(&left), Some(&up));
        // (0, 0): A = quadrant 1 of the left MB (2 > 0), B = quadrant 2 of the upper MB (3 > 0).
        assert_eq!(ref_idx_inc(nb, &cur, (0, 0), 0), 3);
        // (0, 8): A = left quadrant 3 (1), B = inside, cur quadrant 0 (0).
        assert_eq!(ref_idx_inc(nb, &cur, (0, 8), 0), 1);
        cur.ref_idx = [1, 0, 0, 0];
        assert_eq!(ref_idx_inc(nb, &cur, (0, 8), 0), 3);
        // (8, 0): A = cur quadrant 0 (1), B = upper MB quadrant 3 (0).
        assert_eq!(ref_idx_inc(nb, &cur, (8, 0), 0), 1);
        // (8, 8): A = cur quadrant 2 (0), B = cur quadrant 1 (0).
        assert_eq!(ref_idx_inc(nb, &cur, (8, 8), 0), 0);
        // Skipped, intra and unavailable neighbours count 0.
        let mut skip = left;
        skip.skip = true;
        let intra = mb(MbKind::I16x16);
        let nb = nbs(Some(&skip), Some(&intra));
        assert_eq!(ref_idx_inc(nb, &cur, (0, 0), 0), 0);
        assert_eq!(ref_idx_inc(Nb::default(), &cur, (0, 0), 0), 0);
    }

    #[test]
    fn inc_mvd() {
        let mut cur = mb(MbKind::Inter);
        let mut left = mb(MbKind::Inter);
        let mut up = mb(MbKind::Inter);
        // Left MB: block at x = 15, y = 0 (luma4x4BlkIdx 5) holds [2, 40]; upper MB: block at
        // x = 0, y = 15 (blkIdx 10) holds [1, 0].
        left.mvd[5] = [2, 40];
        up.mvd[10] = [1, 0];
        let nb = nbs(Some(&left), Some(&up));
        assert_eq!(mvd_inc(nb, &cur, (0, 0), 0, 0), 1); // 2 + 1 = 3 > 2
        assert_eq!(mvd_inc(nb, &cur, (0, 0), 1, 0), 2); // 40 + 0 > 32
        assert_eq!(mvd_inc(Nb::default(), &cur, (0, 0), 0, 0), 0);
        // Inside: (8, 0) reads blkIdx 1 (x = 7, y = 0 is block 1), (4, 4) reads blk 0 and 1.
        cur.mvd[1] = [20, 12];
        assert_eq!(mvd_inc(Nb::default(), &cur, (8, 0), 0, 0), 1);
        assert_eq!(mvd_inc(Nb::default(), &cur, (8, 0), 1, 0), 1);
        // (4, 4): A = blk 2, B = blk 1: 13 + 20 > 32.
        cur.mvd[2] = [13, 0];
        assert_eq!(mvd_inc(Nb::default(), &cur, (4, 4), 0, 0), 2);
    }

    #[test]
    fn inc_coded_block_pattern() {
        let mut left = mb(MbKind::I4x4);
        left.cbp = 0b10_0110; // luma 8x8 blocks 1, 2 coded; chroma 2
        let mut up = mb(MbKind::I4x4);
        up.cbp = 0b01_1000; // luma block 3 coded; chroma 1
        let nb = nbs(Some(&left), Some(&up));
        // Bin 0: A = left block 1 (coded -> 0), B = upper block 2 (not coded -> 1).
        assert_eq!(cbp_luma_inc(nb, 0, 0), 2);
        // Bin 1: A = inside, bin 0 (0 -> 1), B = upper block 3 (coded -> 0).
        assert_eq!(cbp_luma_inc(nb, 0, 1), 1);
        assert_eq!(cbp_luma_inc(nb, 1, 1), 0);
        // Bin 2: A = left block 3 (not coded -> 1), B = inside, bin 0.
        assert_eq!(cbp_luma_inc(nb, 0, 2), 3);
        assert_eq!(cbp_luma_inc(nb, 1, 2), 1);
        // Bin 3: both inside.
        assert_eq!(cbp_luma_inc(nb, 0b0110, 3), 0);
        assert_eq!(cbp_luma_inc(nb, 0b0000, 3), 3);
        // Unavailable neighbours count 0, I_PCM 0, P_Skip 1.
        assert_eq!(cbp_luma_inc(Nb::default(), 0, 0), 0);
        let mut pcm = mb(MbKind::Pcm);
        pcm.cbp = 47;
        let mut skip = mb(MbKind::Inter);
        skip.skip = true;
        assert_eq!(cbp_luma_inc(nbs(Some(&pcm), Some(&skip)), 0, 0), 2);
        // Chroma: bin 0 needs CodedBlockPatternChroma != 0, bin 1 == 2; I_PCM counts 1.
        assert_eq!(cbp_chroma_inc(nb, false), 3);
        assert_eq!(cbp_chroma_inc(nb, true), 4 + 1);
        assert_eq!(cbp_chroma_inc(nbs(Some(&pcm), Some(&skip)), true), 4 + 1);
        assert_eq!(cbp_chroma_inc(Nb::default(), false), 0);
    }

    #[test]
    fn inc_coded_block_flag() {
        let mut cur = mb(MbKind::Inter);
        let none = Nb::default();
        // Unavailable neighbours: 1 for intra, 0 for inter.
        assert_eq!(cbf_inc(none, &cur, Block::Luma4x4(0)), 0);
        cur.kind = MbKind::I4x4;
        assert_eq!(cbf_inc(none, &cur, Block::Luma4x4(0)), 3);
        assert_eq!(cbf_inc(none, &cur, Block::LumaDc), 3);
        assert_eq!(cbf_inc(none, &cur, Block::ChromaDc(1)), 3);
        assert_eq!(cbf_inc(none, &cur, Block::ChromaAc(0, 3)), 0);
        // Inside the current macroblock: block 3 has left block 2 and upper block 1.
        cur.cbf = 1 << 2;
        assert_eq!(cbf_inc(none, &cur, Block::Luma4x4(3)), 1);
        cur.cbf = 1 << 1;
        assert_eq!(cbf_inc(none, &cur, Block::LumaAc(3)), 2);
        // Block 4 (x = 8, y = 0): left block 1 inside, upper from mbAddrB (blk_at(8, 15) = 14).
        let mut up = mb(MbKind::I16x16);
        up.cbf = 1 << 14;
        let nb = nbs(None, Some(&up));
        cur.cbf = 1 << 1;
        assert_eq!(cbf_inc(nb, &cur, Block::Luma4x4(4)), 3);
        // Block 0: left from mbAddrA blk_at(15, 0) = 5, an I_PCM macroblock counts 1.
        let mut pcm = mb(MbKind::Pcm);
        pcm.cbf = 0x07FF_FFFF;
        let mut skip = mb(MbKind::Inter);
        skip.skip = true;
        cur.kind = MbKind::Inter;
        assert_eq!(
            cbf_inc(nbs(Some(&pcm), Some(&skip)), &cur, Block::Luma4x4(0)),
            1
        );
        // DC blocks: MB-level bits 24 / 25 / 26.
        up.cbf = (1 << 24) | (1 << 26);
        let nb = nbs(Some(&up), Some(&up));
        assert_eq!(cbf_inc(nb, &cur, Block::LumaDc), 3);
        assert_eq!(cbf_inc(nb, &cur, Block::ChromaDc(0)), 0);
        assert_eq!(cbf_inc(nb, &cur, Block::ChromaDc(1)), 3);
        // Chroma AC: block 1 has left block 0 inside, upper block 3 of mbAddrB (bit 16 + 3).
        up.cbf = 1 << (16 + 3);
        cur.cbf = 1 << 16;
        let nb = nbs(None, Some(&up));
        assert_eq!(cbf_inc(nb, &cur, Block::ChromaAc(0, 1)), 3);
        // Cr uses bits 20..24: block 2 has left block 3 of mbAddrA, upper block 0 inside.
        up.cbf = 1 << (20 + 3);
        cur.cbf = 0;
        let nb = nbs(Some(&up), None);
        assert_eq!(cbf_inc(nb, &cur, Block::ChromaAc(1, 2)), 1);
    }

    fn offs(blk: Block) -> (usize, usize, usize) {
        match blk {
            Block::LumaDc => (0, 0, 0),
            Block::LumaAc(_) => (4, 15, 10),
            Block::Luma4x4(_) => (8, 29, 20),
            Block::ChromaDc(_) => (12, 44, 30),
            Block::ChromaAc(..) => (16, 47, 39),
            // ctxBlockCat 5 has its own ctxIdxOffsets (put_residual).
            Block::Luma8x8(_) => (0, 0, 0),
        }
    }

    /// 7.3.5.3.3 with the context indices of Tables 9-34, 9-40 and 9-43, for a block without
    /// neighbours in an inter macroblock (coded_block_flag ctxIdxInc 0).
    fn put_residual(e: &mut Encoder, blk: Block, field: bool, lv: &[i32]) {
        let (cbf_off, sig_off, abs_off) = offs(blk);
        let cdc = matches!(blk, Block::ChromaDc(_));
        let cat5 = matches!(blk, Block::Luma8x8(_));
        let n = blk.max_num_coeff();
        let nz: Vec<usize> = (0..n).filter(|&i| lv[i] != 0).collect();
        if !cat5 {
            e.decision(85 + cbf_off, !nz.is_empty());
        }
        let Some(&last) = nz.last() else { return };
        for (i, &l) in lv.iter().enumerate().take(n - 1) {
            let inc = if cdc { i.min(2) } else { i };
            let (sig_ctx, last_ctx) = if cat5 {
                let (sig, last) = if field { (436, 451) } else { (402, 417) };
                let sig8 = if field { &SIG8_FIELD } else { &SIG8 };
                (sig + usize::from(sig8[i]), last + usize::from(LAST8[i]))
            } else {
                let (sig, last) = if field { (277, 338) } else { (105, 166) };
                (sig + sig_off + inc, last + sig_off + inc)
            };
            e.decision(sig_ctx, l != 0);
            if l != 0 {
                e.decision(last_ctx, i == last);
                if i == last {
                    break;
                }
            }
        }
        let abs_base = if cat5 { 426 } else { 227 + abs_off };
        let (mut eq1, mut gt1) = (0usize, 0usize);
        for &i in nz.iter().rev() {
            let m1 = lv[i].unsigned_abs() as usize - 1;
            let inc0 = if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
            let hi = 5 + gt1.min(if cdc { 3 } else { 4 });
            for j in 0..14 {
                let bin = j < m1;
                e.decision(abs_base + if j == 0 { inc0 } else { hi }, bin);
                if !bin {
                    break;
                }
            }
            if m1 >= 14 {
                put_eg(e, m1 - 14, 0);
            }
            e.bypass(lv[i] < 0);
            if m1 == 0 {
                eq1 += 1;
            } else {
                gt1 += 1;
            }
        }
    }

    #[test]
    fn table_9_43_columns() {
        let sum = |t: &[u8; 63]| t.iter().map(|&v| u32::from(v)).sum::<u32>();
        assert_eq!((sum(&SIG8), sum(&LAST8)), (471, 199));
        assert_eq!(sum(&SIG8_FIELD), 554);
        for (i, sig) in [(5, 3), (14, 4), (31, 11), (32, 9), (45, 13), (62, 14)] {
            assert_eq!(SIG8_FIELD[i], sig, "levelListIdx {i}");
        }
        for (i, sig, last) in [
            (0, 0, 0),
            (1, 1, 1),
            (5, 5, 1),
            (16, 4, 2),
            (31, 7, 2),
            (32, 7, 3),
            (42, 14, 4),
            (48, 12, 5),
            (53, 14, 6),
            (59, 11, 7),
            (62, 12, 8),
        ] {
            assert_eq!((SIG8[i], LAST8[i]), (sig, last), "levelListIdx {i}");
        }
    }

    #[test]
    fn transform_size_8x8_flag_counts_8x8_neighbours() {
        let plain = mb(MbKind::Inter);
        let mut big = mb(MbKind::I4x4);
        big.transform_8x8 = true;
        for (nb, ctx) in [
            (Nb::default(), 399),
            (nbs(Some(&plain), Some(&plain)), 399),
            (nbs(Some(&big), Some(&plain)), 400),
            (nbs(Some(&plain), Some(&big)), 400),
            (nbs(Some(&big), Some(&big)), 401),
        ] {
            for v in [false, true] {
                let got = run(
                    Some(0),
                    true,
                    |e| e.decision(ctx, v),
                    |c| transform_size_8x8_flag(c, nb),
                );
                assert_eq!(got.unwrap(), v, "ctx {ctx}");
            }
        }
    }

    #[test]
    fn coded_8x8_block_is_seen_by_4x4_neighbours() {
        assert_eq!(Block::Luma8x8(0).cbf_bit(), 0xF);
        assert_eq!(Block::Luma8x8(3).cbf_bit(), 0xF000);
        assert_eq!(Block::Luma8x8(4).cbf_bit(), 0);
        // Block 0 has block 5 of mbAddrA (in its 8x8 block 1) on the left.
        let mut left = mb(MbKind::Inter);
        left.transform_8x8 = true;
        left.cbf = Block::Luma8x8(1).cbf_bit();
        let cur = mb(MbKind::Inter);
        let nb = nbs(Some(&left), None);
        assert_eq!(cbf_inc(nb, &cur, Block::Luma4x4(0)), 1);
        assert_eq!(cbf_inc(nb, &cur, Block::Luma4x4(8)), 0);
    }

    #[test]
    fn residual_round_trip_every_category() {
        let blocks = [
            Block::LumaDc,
            Block::LumaAc(5),
            Block::Luma4x4(9),
            Block::ChromaDc(0),
            Block::ChromaDc(1),
            Block::ChromaAc(0, 2),
            Block::ChromaAc(1, 3),
            Block::Luma8x8(2),
        ];
        let cur = mb(MbKind::Inter);
        for (blk, field) in blocks.iter().flat_map(|&b| [(b, false), (b, true)]) {
            let n = blk.max_num_coeff();
            let mut cases: Vec<Vec<i32>> = vec![vec![0; n]];
            // Without a coded_block_flag an 8x8 block cannot be all zero.
            if n == 64 {
                cases.clear();
                let mut lv = vec![0; n];
                (lv[0], lv[5], lv[63]) = (7, -1, 2);
                cases.push(lv);
            }
            for pos in [0, n / 2, n - 1] {
                for v in [1, -1, 2, 15, -16, 1000] {
                    let mut lv = vec![0; n];
                    lv[pos] = v;
                    cases.push(lv);
                }
            }
            let ladder = [1, -1, 1, 2, -3, 15, 16, -1000, 1, 5, 14, -13, 2, 1, 40, -1];
            cases.push(ladder.iter().copied().cycle().take(n).collect());
            cases.push((0..n).map(|i| i32::from((i & 1) == 0)).collect());
            for lv in cases {
                let mut out = [99i32; 64];
                let want = lv.iter().filter(|&&v| v != 0).count();
                let got = run(
                    Some(1),
                    true,
                    |e| put_residual(e, blk, field, &lv),
                    |c| {
                        c.field = field;
                        residual_block(c, Nb::default(), &cur, blk, &mut out)
                    },
                );
                assert_eq!(usize::from(got.unwrap()), want, "{blk:?} {field} {lv:?}");
                assert_eq!(out.get(..n).unwrap(), &lv[..], "{blk:?} {field}");
            }
        }
    }

    #[test]
    fn residual_errors() {
        let cur = mb(MbKind::Inter);
        let mut short = [0i32; 3];
        let got = run(
            Some(0),
            true,
            |e| e.decision(85, false),
            |c| residual_block(c, Nb::default(), &cur, Block::LumaDc, &mut short),
        );
        assert_eq!(got, Err(Error::InvalidData("coeff")));
        let mut out = [0i32; 16];
        let got = run(
            Some(0),
            true,
            |e| e.decision(85, false),
            |c| residual_block(c, Nb::default(), &cur, Block::Luma4x4(16), &mut out),
        );
        assert_eq!(got, Err(Error::InvalidData("block index")));
        // coeff_abs_level_minus1 with a 14 ones prefix and 17 suffix ones.
        let got = run(
            Some(0),
            true,
            |e| {
                e.decision(85 + 12, true); // ChromaDc, ctxIdxInc 0
                e.decision(105 + 44, false);
                e.decision(105 + 44 + 1, false);
                e.decision(105 + 44 + 2, true);
                e.decision(166 + 44 + 2, true);
                e.decision(227 + 30 + 1, true); // ctxIdxInc 1: no level decoded yet
                for _ in 0..13 {
                    e.decision(227 + 30 + 5, true);
                }
                for _ in 0..17 {
                    e.bypass(true);
                }
                e.bypass(false);
            },
            |c| residual_block(c, Nb::default(), &cur, Block::ChromaDc(0), &mut out),
        );
        assert_eq!(got, Err(Error::InvalidData("coeff_abs_level_minus1")));
    }

    #[test]
    fn garbage_never_panics() {
        let bufs: [&[u8]; 5] = [
            &[0xFF; 64],
            &[0xFE; 64],
            &[0x00; 64],
            &[0x55; 64],
            &[0xA7; 3],
        ];
        let cur = mb(MbKind::I4x4);
        let mut up = mb(MbKind::Inter);
        up.ref_idx = [3; 4];
        up.mvd = [[200; 2]; 16];
        let nb = nbs(Some(&up), Some(&up));
        for buf in bufs {
            for idc in [None, Some(0), Some(2)] {
                let Ok(mut c) = Cabac::new(BitReader::new(buf), 51, idc) else {
                    continue;
                };
                let mut coeff = [0i32; 64];
                for _ in 0..8 {
                    let _ = mb_skip_flag(&mut c, nb);
                    let _ = mb_type_i(&mut c, nb);
                    let _ = mb_type_p(&mut c);
                    let _ = sub_mb_type_p(&mut c);
                    let _ = ref_idx_l0(&mut c, nb, &cur, (8, 8), 31);
                    let _ = mvd_l0(&mut c, nb, &cur, (4, 4), 1);
                    let _ = mb_qp_delta(&mut c, true);
                    let _ = prev_intra4x4_pred_mode_flag(&mut c);
                    let _ = rem_intra4x4_pred_mode(&mut c);
                    let _ = intra_chroma_pred_mode(&mut c, nb);
                    let _ = coded_block_pattern(&mut c, nb);
                    let _ = transform_size_8x8_flag(&mut c, nb);
                    let _ = end_of_slice_flag(&mut c);
                    let blocks = [
                        Block::LumaDc,
                        Block::Luma4x4(15),
                        Block::ChromaAc(1, 3),
                        Block::Luma8x8(3),
                    ];
                    for blk in blocks {
                        let _ = residual_block(&mut c, nb, &cur, blk, &mut coeff);
                    }
                }
            }
        }
    }

    #[test]
    fn cbf_bits_follow_the_mbinfo_layout() {
        let mut all = 0u32;
        let blocks = (0..16)
            .map(Block::Luma4x4)
            .chain((0..8).map(|i| Block::ChromaAc(i / 4, i % 4)))
            .chain([Block::LumaDc, Block::ChromaDc(0), Block::ChromaDc(1)]);
        for (n, b) in blocks.enumerate() {
            assert_eq!(b.cbf_bit(), 1 << n, "{b:?}");
            all |= b.cbf_bit();
        }
        assert_eq!(all, 0x07FF_FFFF);
        assert_eq!(Block::LumaAc(5).cbf_bit(), Block::Luma4x4(5).cbf_bit());
        assert_eq!(Block::Luma4x4(16).cbf_bit(), 0);
        assert_eq!(Block::ChromaAc(2, 0).cbf_bit(), 0);
        assert_eq!(Block::ChromaDc(2).cbf_bit(), 0);
    }

    /// Table 9-37 bin string of a B mb_type (only the prefix for the intra types 23..=48).
    fn b_bins(v: u32) -> Vec<bool> {
        let tail = |x: u32| [(x >> 2) & 1 == 1, (x >> 1) & 1 == 1, x & 1 == 1];
        match v {
            0 => vec![false],
            1 | 2 => vec![true, false, v == 2],
            3..=10 => [vec![true, true, false], tail(v - 3).to_vec()].concat(),
            11 => bits("111110"),
            12..=19 => [vec![true, true, true, false], tail(v - 12).to_vec()].concat(),
            20 | 21 => [bits("111100"), vec![v == 21]].concat(),
            22 => bits("111111"),
            _ => bits("111101"),
        }
    }

    /// Encodes a B mb_type: prefix bins by Tables 9-39 and 9-41 (bin 0 at 27 + `inc0`), then
    /// for an intra type the Table 9-36 suffix at ctxIdxOffset 32.
    fn put_b(e: &mut Encoder, v: u32, inc0: usize) {
        let b = b_bins(v);
        let b1 = b.get(1).copied().unwrap_or(false);
        for (i, &bin) in b.iter().enumerate() {
            let ctx = match i {
                0 => 27 + inc0,
                1 => 30,
                2 if b1 => 31,
                _ => 32,
            };
            e.decision(ctx, bin);
        }
        if v >= 23 {
            put_i(e, &i_bins(v - 23), 32, 0);
        }
    }

    #[test]
    fn mb_type_b_round_trip() {
        for v in 0..=48 {
            let got = run(
                Some(0),
                v != 48,
                |e| put_b(e, v, 0),
                |c| mb_type_b(c, Nb::default()),
            );
            assert_eq!(got.unwrap(), v, "mb_type {v}");
        }
    }

    #[test]
    fn sub_mb_type_b_round_trip() {
        let table = [
            (0, "0"),
            (1, "100"),
            (2, "101"),
            (3, "11000"),
            (4, "11001"),
            (5, "11010"),
            (6, "11011"),
            (7, "111000"),
            (8, "111001"),
            (9, "111010"),
            (10, "111011"),
            (11, "11110"),
            (12, "11111"),
        ];
        for (v, s) in table {
            let bs = bits(s);
            let b1 = bs.get(1).copied().unwrap_or(false);
            let put = |e: &mut Encoder| {
                for (i, &b) in bs.iter().enumerate() {
                    let ctx = match i {
                        0 => 36,
                        1 => 37,
                        2 if b1 => 38,
                        _ => 39,
                    };
                    e.decision(ctx, b);
                }
            };
            assert_eq!(run(Some(1), true, put, sub_mb_type_b).unwrap(), v);
        }
    }

    #[test]
    fn mb_skip_flag_b_uses_ctx_24_to_26() {
        let p = mb(MbKind::Inter);
        let mut skip = p;
        skip.skip = true;
        for (nb, ctx) in [
            (Nb::default(), 24),
            (nbs(Some(&skip), Some(&skip)), 24),
            (nbs(Some(&p), Some(&skip)), 25),
            (nbs(Some(&p), Some(&p)), 26),
        ] {
            for v in [false, true] {
                let got = run(
                    Some(0),
                    true,
                    |e| e.decision(ctx, v),
                    |c| mb_skip_flag_b(c, nb),
                );
                assert_eq!(got.unwrap(), v, "ctx {ctx}");
            }
        }
    }

    #[test]
    fn mb_type_b_context_follows_direct_neighbours() {
        let mut direct = mb(MbKind::Inter);
        direct.direct_mb = true;
        direct.skip = true;
        // An all-direct B_8x8 is not B_Skip / B_Direct_16x16: condTermFlagN 1.
        let mut all_direct_8x8 = mb(MbKind::Inter);
        all_direct_8x8.direct = 0xF;
        let intra = mb(MbKind::I4x4);
        for (nb, inc) in [
            (nbs(Some(&direct), Some(&direct)), 0),
            (nbs(Some(&all_direct_8x8), Some(&direct)), 1),
            (nbs(Some(&all_direct_8x8), Some(&intra)), 2),
            (Nb::default(), 0),
        ] {
            // B_Direct_16x16 is the single bin 0.
            let got = run(
                Some(2),
                true,
                |e| e.decision(27 + inc, false),
                |c| mb_type_b(c, nb),
            );
            assert_eq!(got.unwrap(), 0, "inc {inc}");
        }
    }

    #[test]
    fn ref_idx_l1_round_trip_and_range() {
        let ctx = |i: u32| match i {
            0 => 54,
            1 => 58,
            _ => 59,
        };
        let put = |v: u32| {
            move |e: &mut Encoder| {
                for i in 0..=v {
                    e.decision(ctx(i), i < v);
                }
            }
        };
        let cur = mb(MbKind::Inter);
        let dec = |c: &mut Cabac<'_>| ref_idx_l1(c, Nb::default(), &cur, (0, 0), 3);
        for v in 0..=3 {
            assert_eq!(run(Some(0), true, put(v), dec).unwrap(), v);
        }
        let got = run(Some(0), true, put(4), dec);
        assert_eq!(got, Err(Error::InvalidData("ref_idx_l1")));
    }

    #[test]
    fn mvd_l1_round_trip_and_range() {
        let cur = mb(MbKind::Inter);
        for comp in 0..2 {
            let base = 40 + 7 * comp;
            for v in [0, 1, -1, 9, -10, 100, 32767, -32768] {
                let got = run(
                    Some(0),
                    true,
                    |e| put_mvd(e, v, base, 0),
                    |c| mvd_l1(c, Nb::default(), &cur, (0, 0), comp),
                );
                assert_eq!(got.unwrap(), v, "comp {comp}");
            }
            let got = run(
                Some(0),
                true,
                |e| put_mvd(e, 32768, base, 0),
                |c| mvd_l1(c, Nb::default(), &cur, (0, 0), comp),
            );
            assert_eq!(got, Err(Error::InvalidData("mvd_l1")));
        }
    }

    #[test]
    fn b_ref_idx_and_mvd_contexts() {
        // A neighbour quadrant with ref_idx_l1 2 counts for list 1 only, and not when it is
        // direct, skipped, intra or does not use the list.
        let mut m = mb(MbKind::Inter);
        m.ref_idx_l1 = [0, 2, -1, 1];
        m.ref_idx = [-1, 2, 0, 0];
        assert_eq!((ref_flag(Some(&m), 1, 1), ref_flag(Some(&m), 1, 0)), (1, 1));
        assert_eq!((ref_flag(Some(&m), 0, 1), ref_flag(Some(&m), 2, 1)), (0, 0));
        assert_eq!((ref_flag(Some(&m), 0, 0), ref_flag(Some(&m), 2, 0)), (0, 0));
        assert_eq!(ref_flag(Some(&m), 3, 1), 1);
        m.direct = 0b0010;
        assert_eq!(ref_flag(Some(&m), 1, 1), 0);
        assert_eq!(ref_flag(Some(&m), 3, 1), 1);
        m.direct = 0;
        m.skip = true;
        assert_eq!(ref_flag(Some(&m), 1, 1), 0);
        assert_eq!(ref_flag(Some(&mb(MbKind::I16x16)), 1, 1), 0);
        assert_eq!(ref_flag(None, 1, 1), 0);
        // Left macroblock quadrant 1 (ref_idx_l1 2) is A, upper quadrant 2 (1) is B.
        let (mut left, mut up) = (mb(MbKind::Inter), mb(MbKind::Inter));
        left.ref_idx_l1 = [-1, 2, -1, -1];
        up.ref_idx_l1 = [-1, -1, 1, -1];
        let nb = nbs(Some(&left), Some(&up));
        let cur = mb(MbKind::Inter);
        assert_eq!(ref_idx_inc(nb, &cur, (0, 0), 1), 3);
        assert_eq!(ref_idx_inc(nb, &cur, (0, 0), 0), 0);
        // mvd_l1 contexts read mvd_l1 only.
        left.mvd[5] = [40, 40];
        left.mvd_l1[5] = [2, 40];
        up.mvd_l1[10] = [1, 0];
        let nb = nbs(Some(&left), Some(&up));
        assert_eq!(mvd_inc(nb, &cur, (0, 0), 0, 1), 1);
        assert_eq!(mvd_inc(nb, &cur, (0, 0), 1, 1), 2);
        assert_eq!(mvd_inc(nb, &cur, (0, 0), 0, 0), 2);
    }
}
