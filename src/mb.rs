//! slice_data() (7.3.4) and macroblock_layer() (7.3.5) of CAVLC I slices: mb_type (Table
//! 7-11), I_PCM samples, mb_pred() intra modes (7.3.5.1) with the Intra4x4PredMode prediction
//! of 8.3.1.1, intra_chroma_pred_mode, coded_block_pattern me(v) (9.1.2, Table 9-4, intra
//! column), mb_qp_delta (7.4.5, 7-37), residual() (7.3.5.3) with nC of 9.2.1, and the
//! reconstruction of each macroblock into the frame.
//!
//! Reconstruction order inside a macroblock: luma, then Cb, then Cr. Intra_4x4 goes block by
//! block in luma4x4BlkIdx order: predict ([`intra::pred_4x4`]) then add the residual of that
//! block, because the next block predicts from it. Intra_16x16 predicts the whole 16x16 first,
//! then adds the 16 residual blocks; chroma likewise per component (8x8 prediction, then 4
//! blocks). The deblocking filter runs later on the whole picture, so prediction always reads
//! unfiltered samples.
//!
//! [`intra::pred_4x4`]: crate::intra::pred_4x4

use crate::bits::BitReader;
use crate::cavlc;
use crate::error::{Error, Result};
use crate::frame::{BLK_XY, Frame, MbInfo, MbKind, blk_at};
use crate::intra::{self, Neighbours};
use crate::ps::Pps;
use crate::slice::SliceHeader;
use crate::transform::{self, LevelScale, ListScale};

/// What the macroblock layer needs from its slice and picture.
pub(crate) struct SliceCtx<'a> {
    /// The slice header: `first_mb_in_slice`, `slice_qp` (QPY,PRED of the first macroblock),
    /// `disable_deblocking_filter_idc` and the two offsets (copied into every
    /// [`MbInfo`](crate::frame::MbInfo) of the slice, the offsets doubled).
    pub header: &'a SliceHeader,
    /// `chroma_qp_index_offset` (Cb), `second_chroma_qp_index_offset` (Cr) and
    /// `constrained_intra_pred`.
    pub pps: &'a Pps,
    /// The number of this slice in its picture, for `MbInfo::slice`.
    pub slice_num: u32,
    /// LevelScale4x4 of the picture's scaling matrix: list 0 for Y, 1 for Cb, 2 for Cr (intra).
    pub scale: &'a LevelScale,
}

/// Decodes slice_data() of one CAVLC I slice into `f`, starting at `r` (just after the slice
/// header), and writes each macroblock's [`MbInfo`](crate::frame::MbInfo).
///
/// Starts at CurrMbAddr = `first_mb_in_slice` and stops when `more_rbsp_data()` is false after
/// a macroblock (7.3.4). Errors: [`Error::InvalidData`] for a macroblock address past the
/// picture, a macroblock that is already decoded (overlapping slices), any syntax value out of
/// range (mb_type > 25, coded_block_pattern > 47, mb_qp_delta outside -26..=25, intra mode
/// needing unavailable samples), truncated data; whatever [`crate::cavlc`] and
/// [`crate::intra`] return.
pub(crate) fn decode_slice(
    r: &mut BitReader<'_>,
    s: &SliceCtx<'_>,
    f: &mut Frame<'_>,
) -> Result<()> {
    let mut qp = u8::try_from(s.header.slice_qp)
        .ok()
        .filter(|&q| q <= 51)
        .ok_or(Error::InvalidData("slice QP"))?;
    let mut addr = s.header.first_mb_in_slice as usize;
    let stop = r.stop_bit().unwrap_or(0);
    loop {
        macroblock(r, s, f, addr, &mut qp)?;
        // `macroblock` checked addr < the number of macroblocks.
        addr += 1;
        if r.pos() >= stop {
            return Ok(());
        }
    }
}

/// Table 9-4 (a), Intra_4x4 column: coded_block_pattern by codeNum.
const CBP_INTRA: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

/// The luma prediction of a macroblock.
enum Luma {
    /// Intra_4x4 with Intra4x4PredMode by luma4x4BlkIdx.
    Nxn([u8; 16]),
    /// Intra_16x16 with its prediction mode.
    I16(u8),
}

/// What reconstruction needs to know about one macroblock.
struct Mb {
    x: usize,
    y: usize,
    qp: u8,
    qp_c: [u8; 2],
    nb: Neighbours,
    luma: Luma,
    chroma_mode: u8,
    cbp_c: u8,
}

/// The levels of one macroblock, in scan order, and the TotalCoeff of each block.
#[derive(Default)]
struct Residual {
    luma_dc: [i32; 16],
    /// By luma4x4BlkIdx; for Intra_16x16 the AC levels sit at 1..16.
    luma: [[i32; 16]; 16],
    chroma_dc: [[i32; 4]; 2],
    /// By component then chroma4x4BlkIdx, AC levels at 1..16.
    chroma_ac: [[[i32; 16]; 4]; 2],
    /// `MbInfo::total_coeff`.
    tc: [u8; 24],
}

/// One macroblock_layer() (7.3.5) at `addr`: parse, reconstruct, record.
fn macroblock(
    r: &mut BitReader<'_>,
    s: &SliceCtx<'_>,
    f: &mut Frame<'_>,
    addr: usize,
    qp: &mut u8,
) -> Result<()> {
    let state = f.mbs.get(addr).map(|m| m.kind);
    if state != Some(MbKind::NotDecoded) {
        return Err(Error::InvalidData("macroblock address"));
    }
    let mb_x = addr.checked_rem(f.width_mbs).unwrap_or(0);
    let mb_y = addr.checked_div(f.width_mbs).unwrap_or(0);
    let mb_type = r.ue_max(25, "mb_type")?;
    if mb_type == 25 {
        return pcm(r, s, f, addr, (mb_x, mb_y));
    }
    let slice = s.slice_num;
    let a = f.avail(mb_x, mb_y, -1, 0, slice).copied();
    let b = f.avail(mb_x, mb_y, 0, -1, slice).copied();
    let nb = Neighbours {
        a: a.is_some(),
        b: b.is_some(),
        c: f.avail(mb_x, mb_y, 1, -1, slice).is_some(),
        d: f.avail(mb_x, mb_y, -1, -1, slice).is_some(),
    };
    let i16 = mb_type != 0;
    let mut modes = [0u8; 16];
    if !i16 {
        for (blk, &(bx, by)) in BLK_XY.iter().enumerate() {
            let left = match bx.checked_sub(1) {
                Some(x) => modes.get(blk_at(x, by)).copied(),
                None => neighbour_mode(a.as_ref(), 15, by),
            };
            let above = match by.checked_sub(1) {
                Some(y) => modes.get(blk_at(bx, y)).copied(),
                None => neighbour_mode(b.as_ref(), bx, 15),
            };
            // 8.3.1.1: dcPredModePredictedFlag when a neighbour is unavailable.
            let pred = left.zip(above).map_or(2, |(l, u)| l.min(u));
            let mode = if r.flag()? {
                pred
            } else {
                let rem = r.u(3)? as u8;
                if rem < pred { rem } else { rem + 1 }
            };
            if let Some(m) = modes.get_mut(blk) {
                *m = mode;
            }
        }
    }
    let chroma_mode = r.ue_u8(3, "intra_chroma_pred_mode")?;
    let t = mb_type.saturating_sub(1);
    let (cbp_l, cbp_c) = if i16 {
        (if mb_type >= 13 { 15 } else { 0 }, ((t / 4) % 3) as u8)
    } else {
        let code = r.ue_max(47, "coded_block_pattern")?;
        let cbp = CBP_INTRA.get(code as usize).copied().unwrap_or(0);
        (cbp & 15, cbp >> 4)
    };
    if i16 || cbp_l != 0 || cbp_c != 0 {
        let delta = r.se_range(-26, 25, "mb_qp_delta")?;
        // 7-37.
        let v = (i32::from(*qp) + delta + 52) % 52;
        *qp = u8::try_from(v).unwrap_or(0);
    }
    let res = read_residual(r, i16, (cbp_l, cbp_c), a.as_ref(), b.as_ref())?;
    let qp_c = [
        transform::chroma_qp(*qp, s.pps.chroma_qp_index_offset),
        transform::chroma_qp(*qp, s.pps.second_chroma_qp_index_offset),
    ];
    let m = Mb {
        x: mb_x,
        y: mb_y,
        qp: *qp,
        qp_c,
        nb,
        luma: if i16 {
            Luma::I16((t % 4) as u8)
        } else {
            Luma::Nxn(modes)
        },
        chroma_mode,
        cbp_c,
    };
    reconstruct(f, s.scale, &m, &res)?;
    let kind = if i16 { MbKind::I16x16 } else { MbKind::I4x4 };
    let info = MbInfo {
        intra4x4_modes: modes,
        total_coeff: res.tc,
        ..mb_info(s, kind, *qp, qp_c)
    };
    if let Some(slot) = f.mbs.get_mut(addr) {
        *slot = info;
    }
    Ok(())
}

/// The fields of an [`MbInfo`] that every macroblock kind sets.
fn mb_info(s: &SliceCtx<'_>, kind: MbKind, qp_y: u8, qp_c: [u8; 2]) -> MbInfo {
    let offset = |div2: i32| i8::try_from(div2.saturating_mul(2)).unwrap_or(0);
    MbInfo {
        kind,
        slice: s.slice_num,
        qp_y,
        qp_c,
        filter_idc: s.header.disable_deblocking_filter_idc,
        filter_offset_a: offset(s.header.slice_alpha_c0_offset_div2),
        filter_offset_b: offset(s.header.slice_beta_offset_div2),
        ..MbInfo::default()
    }
}

/// Intra4x4PredMode of the neighbouring block at (x, y) of the macroblock `m` (8.3.1.1), or
/// None when that macroblock is unavailable. A macroblock that is not Intra_4x4 counts as 2.
fn neighbour_mode(m: Option<&MbInfo>, x: usize, y: usize) -> Option<u8> {
    m.map(|m| match m.kind {
        MbKind::I4x4 => m.intra4x4_modes.get(blk_at(x, y)).copied().unwrap_or(2),
        _ => 2,
    })
}

/// An I_PCM macroblock (7.3.5, 8.3.5): alignment, then the samples as coded.
fn pcm(
    r: &mut BitReader<'_>,
    s: &SliceCtx<'_>,
    f: &mut Frame<'_>,
    addr: usize,
    (mb_x, mb_y): (usize, usize),
) -> Result<()> {
    while !r.pos().is_multiple_of(8) {
        if r.flag()? {
            return Err(Error::InvalidData("pcm_alignment_zero_bit"));
        }
    }
    for (c, (plane, &stride)) in f.planes.iter_mut().zip(&f.stride).enumerate() {
        let n = if c == 0 { 16 } else { 8 };
        for y in 0..n {
            let start = (n * mb_y + y) * stride + n * mb_x;
            let row = plane
                .get_mut(start..start + n)
                .ok_or(Error::InvalidData("pcm samples"))?;
            for sample in row {
                *sample = r.byte()?;
            }
        }
    }
    let qp_c = [
        transform::chroma_qp(0, s.pps.chroma_qp_index_offset),
        transform::chroma_qp(0, s.pps.second_chroma_qp_index_offset),
    ];
    let info = MbInfo {
        total_coeff: [16; 24],
        ..mb_info(s, MbKind::Pcm, 0, qp_c)
    };
    if let Some(slot) = f.mbs.get_mut(addr) {
        *slot = info;
    }
    Ok(())
}

/// residual() (7.3.5.3) of an Intra macroblock with the coded_block_pattern `(luma, chroma)`;
/// `a` and `b` are the left and upper macroblocks when available (for nC).
fn read_residual(
    r: &mut BitReader<'_>,
    i16: bool,
    (cbp_l, cbp_c): (u8, u8),
    a: Option<&MbInfo>,
    b: Option<&MbInfo>,
) -> Result<Residual> {
    let mut res = Residual::default();
    if i16 {
        let n = nc(&res.tc, a, b, 0, (0, 0));
        cavlc::residual_block(r, n, &mut res.luma_dc)?;
    }
    for (blk, (lv, &(x, y))) in res.luma.iter_mut().zip(&BLK_XY).enumerate() {
        if (cbp_l >> (blk / 4)) & 1 == 0 {
            continue;
        }
        let n = nc(&res.tc, a, b, 0, (x / 4, y / 4));
        let t = if i16 {
            read_ac(r, n, lv)?
        } else {
            cavlc::residual_block(r, n, lv)?
        };
        if let Some(c) = res.tc.get_mut(blk) {
            *c = t;
        }
    }
    if cbp_c != 0 {
        for dc in &mut res.chroma_dc {
            cavlc::residual_block(r, -1, dc)?;
        }
    }
    if cbp_c == 2 {
        for (comp, blocks) in res.chroma_ac.iter_mut().enumerate() {
            for (blk, lv) in blocks.iter_mut().enumerate() {
                let n = nc(&res.tc, a, b, comp + 1, (blk % 2, blk / 2));
                let t = read_ac(r, n, lv)?;
                if let Some(c) = res.tc.get_mut(16 + 4 * comp + blk) {
                    *c = t;
                }
            }
        }
    }
    Ok(res)
}

/// A 15-level AC block into `lv[1..16]`; returns its TotalCoeff.
fn read_ac(r: &mut BitReader<'_>, nc: i32, lv: &mut [i32; 16]) -> Result<u8> {
    let mut ac = [0i32; 15];
    let t = cavlc::residual_block(r, nc, &mut ac)?;
    for (d, v) in lv.iter_mut().skip(1).zip(ac) {
        *d = v;
    }
    Ok(t)
}

/// nC (9.2.1) of the block at `(bx, by)`, in units of 4 samples, of component `comp` (0 luma,
/// 1 Cb, 2 Cr) from the running counts `tc` of this macroblock and the neighbours' records.
fn nc(
    tc: &[u8; 24],
    a: Option<&MbInfo>,
    b: Option<&MbInfo>,
    comp: usize,
    (bx, by): (usize, usize),
) -> i32 {
    let n = if comp == 0 { 4 } else { 2 };
    let idx = |x: usize, y: usize| {
        if comp == 0 {
            blk_at(4 * x, 4 * y)
        } else {
            12 + 4 * comp + 2 * y + x
        }
    };
    let left = match bx.checked_sub(1) {
        Some(x) => tc.get(idx(x, by)).copied(),
        None => a.and_then(|m| m.total_coeff.get(idx(n - 1, by)).copied()),
    };
    let above = match by.checked_sub(1) {
        Some(y) => tc.get(idx(bx, y)).copied(),
        None => b.and_then(|m| m.total_coeff.get(idx(bx, n - 1)).copied()),
    };
    match (left, above) {
        (Some(l), Some(u)) => (i32::from(l) + i32::from(u) + 1) >> 1,
        (Some(v), None) | (None, Some(v)) => i32::from(v),
        (None, None) => 0,
    }
}

/// Dequantises the block `lv` and adds it to the prediction at `(x, y)`.
fn add_block(
    plane: &mut [u8],
    stride: usize,
    (x, y): (usize, usize),
    lv: &[i32; 16],
    dc: Option<i32>,
    qp: u8,
    ls: &ListScale,
) {
    let d = transform::dequant_4x4(lv, dc, qp, ls);
    transform::idct_add(plane, stride, x, y, &d);
}

/// Predicts and reconstructs the macroblock into the frame (8.3, 8.5).
fn reconstruct(f: &mut Frame<'_>, scale: &LevelScale, m: &Mb, res: &Residual) -> Result<()> {
    let [sy, sc, _] = f.stride;
    let [py, pcb, pcr] = &mut f.planes;
    let tc = |i: usize| res.tc.get(i).copied().unwrap_or(0);
    let (lx, ly) = (16 * m.x, 16 * m.y);
    match &m.luma {
        Luma::Nxn(modes) => {
            for (blk, (&mode, &(bx, by))) in modes.iter().zip(&BLK_XY).enumerate() {
                intra::pred_4x4(py, sy, m.x, m.y, blk, mode, m.nb)?;
                if let (Some(lv), true) = (res.luma.get(blk), tc(blk) != 0) {
                    add_block(py, sy, (lx + bx, ly + by), lv, None, m.qp, &scale[0]);
                }
            }
        }
        Luma::I16(mode) => {
            intra::pred_16x16(py, sy, m.x, m.y, *mode, m.nb)?;
            let dc = transform::luma_dc(&res.luma_dc, m.qp, &scale[0]);
            for (blk, (lv, &(bx, by))) in res.luma.iter().zip(&BLK_XY).enumerate() {
                let d = dc.get(blk).copied().unwrap_or(0);
                if d != 0 || tc(blk) != 0 {
                    add_block(py, sy, (lx + bx, ly + by), lv, Some(d), m.qp, &scale[0]);
                }
            }
        }
    }
    for (comp, plane) in [pcb, pcr].into_iter().enumerate() {
        intra::pred_chroma(plane, sc, m.x, m.y, m.chroma_mode, m.nb)?;
        if m.cbp_c == 0 {
            continue;
        }
        let (Some(dcl), Some(acs), Some(&qp), Some(ls)) = (
            res.chroma_dc.get(comp),
            res.chroma_ac.get(comp),
            m.qp_c.get(comp),
            scale.get(1 + comp),
        ) else {
            continue;
        };
        let dc = transform::chroma_dc(dcl, qp, ls);
        for (blk, (lv, d)) in acs.iter().zip(dc).enumerate() {
            if d != 0 || tc(16 + 4 * comp + blk) != 0 {
                let pos = (8 * m.x + 4 * (blk % 2), 8 * m.y + 4 * (blk / 2));
                add_block(plane, sc, pos, lv, Some(d), qp, ls);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitWriter;
    use crate::ps::tests::{pps_rbsp, sps_rbsp};
    use crate::{Limits, Options, Picture, decode, decode_into};
    use std::sync::atomic::AtomicBool;

    fn nal_unit(header: u8, rbsp: &[u8]) -> Vec<u8> {
        let mut v = vec![0, 0, 0, 1, header];
        v.extend(crate::nal::escape(rbsp));
        v
    }

    /// SPS (profile 66, `w` x `h` macroblocks) and PPS (pic_init_qp 23, chroma offset 2).
    fn sets(w: u32, h: u32) -> Vec<u8> {
        let mut s = nal_unit(0x67, &sps_rbsp(66, 0, (w, h), true, None, |_| {}));
        s.extend(nal_unit(0x68, &pps_rbsp((0, 3), false, 0, false, |_| {})));
        s
    }

    /// Bits of ue(v) for `v`.
    fn ue_len(v: u32) -> usize {
        2 * (31 - (v + 1).leading_zeros() as usize) + 1
    }

    /// An IDR I slice: header with slice_qp_delta 0 and the given
    /// disable_deblocking_filter_idc, then the slice data written by `data`, which is told
    /// the length of the header in bits (for pcm_alignment_zero_bit).
    fn idr_slice(first_mb: u32, idc: u32, data: impl FnOnce(&mut BitWriter, usize)) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(first_mb);
        w.ue(7);
        w.ue(0);
        w.u(4, 0);
        w.ue(1);
        w.u(6, 0);
        w.flag(false);
        w.flag(true);
        w.se(0);
        w.ue(idc);
        let mut bits = ue_len(first_mb) + 7 + 1 + 4 + 3 + 6 + 2 + 1 + ue_len(idc);
        if idc != 1 {
            w.se(0);
            w.se(0);
            bits += 2;
        }
        data(&mut w, bits);
        nal_unit(0x65, &w.finish())
    }

    fn run(stream: &[u8]) -> Result<Vec<Picture>> {
        let none = AtomicBool::new(false);
        decode(stream, &Options::default(), &Limits::default(), &none)
    }

    /// An I_PCM macroblock starting `bit` bits into the RBSP: mb_type, alignment, then
    /// `val(plane, x, y)` for each sample.
    fn pcm_mb(w: &mut BitWriter, bit: usize, val: impl Fn(usize, usize, usize) -> u8) {
        w.ue(25);
        for _ in 0..(8 - (bit + 9) % 8) % 8 {
            w.flag(false);
        }
        for (c, n) in [(0, 16), (1, 8), (2, 8)] {
            for y in 0..n {
                for x in 0..n {
                    w.u(8, u32::from(val(c, x, y)));
                }
            }
        }
    }

    fn all(p: &Picture, c: usize, v: u8) -> bool {
        p.planes
            .get(c)
            .is_some_and(|p| p.data.iter().all(|&s| s == v))
    }

    #[test]
    fn cbp_table_is_a_permutation() {
        let mut t = CBP_INTRA;
        t.sort_unstable();
        assert!(t.iter().copied().eq(0..48));
        // Table 9-4 (a), Intra_4x4 column.
        assert_eq!(CBP_INTRA.get(..4), Some(&[47, 31, 15, 0][..]));
        assert_eq!(CBP_INTRA.get(47), Some(&41));
    }

    #[test]
    fn nc_from_neighbours() {
        let mut a = MbInfo::default();
        let mut b = MbInfo::default();
        // The left macroblock's block at (12, 0) is blkIdx 5; the upper one's at (0, 12) is 10.
        a.total_coeff[5] = 4;
        b.total_coeff[10] = 2;
        let tc = [0u8; 24];
        assert_eq!(nc(&tc, Some(&a), Some(&b), 0, (0, 0)), 3);
        assert_eq!(nc(&tc, Some(&a), None, 0, (0, 0)), 4);
        assert_eq!(nc(&tc, None, Some(&b), 0, (0, 0)), 2);
        assert_eq!(nc(&tc, None, None, 0, (0, 0)), 0);
        // Inside the macroblock: block 3 at (1, 1) sees blocks 2 (left) and 1 (above).
        let mut tc = [0u8; 24];
        tc[2] = 5;
        tc[1] = 2;
        assert_eq!(nc(&tc, None, None, 0, (1, 1)), 4);
        // Cb block 0: the left neighbour is the left macroblock's Cb block 1 (index 17).
        a.total_coeff[17] = 7;
        assert_eq!(nc(&tc, Some(&a), None, 1, (0, 0)), 7);
        // Cr block 3 at (1, 1): left is Cr block 2 (index 22), above is block 1 (index 21).
        tc[22] = 1;
        tc[21] = 2;
        assert_eq!(nc(&tc, None, None, 2, (1, 1)), 2);
    }

    #[test]
    fn pcm_macroblocks_come_out_exactly() {
        let val = |mb: usize, c: usize, x: usize, y: usize| {
            ((mb * 131 + c * 37 + y * 16 + x * 3) % 251) as u8
        };
        let mut s = sets(2, 1);
        s.extend(idr_slice(0, 0, |w, bits| {
            pcm_mb(w, bits, |c, x, y| val(0, c, x, y));
            pcm_mb(w, 0, |c, x, y| val(1, c, x, y));
        }));
        let pics = run(&s).unwrap();
        assert_eq!(pics.len(), 1);
        for (c, (plane, n)) in pics[0].planes.iter().zip([16, 8, 8]).enumerate() {
            assert_eq!(plane.width as usize, 2 * n);
            for y in 0..n {
                for x in 0..2 * n {
                    let want = val(x / n, c, x % n, y);
                    assert_eq!(plane.data[y * 2 * n + x], want, "plane {c} ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn i16x16_dc_without_residual_is_flat() {
        let mut s = sets(1, 1);
        s.extend(idr_slice(0, 1, |w, _| {
            w.ue(3); // I_16x16_2_0_0: DC prediction, no coded residual
            w.ue(0); // intra_chroma_pred_mode: DC
            w.se(0); // mb_qp_delta
            w.flag(true); // Intra16x16DCLevel: coeff_token '1', TotalCoeff 0
        }));
        let pics = run(&s).unwrap();
        assert!((0..3).all(|c| all(&pics[0], c, 128)));
    }

    #[test]
    fn i16x16_dc_level_one_adds_one() {
        let mut s = sets(1, 1);
        s.extend(idr_slice(0, 1, |w, _| {
            w.ue(3);
            w.ue(0);
            w.se(0);
            // Intra16x16DCLevel with one coefficient of +1 at scan position 0: coeff_token
            // '01' (T1 1, TC 1), trailing_ones_sign_flag 0, total_zeros '1' (0).
            w.u(2, 0b01);
            w.flag(false);
            w.flag(true);
        }));
        let pics = run(&s).unwrap();
        // QP 23: dcY = (16 * 18 + 4) >> 3 = 36 in every block; (36 + 32) >> 6 = 1.
        assert!(all(&pics[0], 0, 129));
        assert!(all(&pics[0], 1, 128) && all(&pics[0], 2, 128));
    }

    #[test]
    fn i4x4_dc_without_residual_is_flat() {
        let mut s = sets(1, 1);
        s.extend(idr_slice(0, 1, |w, _| {
            w.ue(0); // I_NxN
            for _ in 0..16 {
                w.flag(true); // prev_intra4x4_pred_mode_flag: predicted mode (DC)
            }
            w.ue(0); // intra_chroma_pred_mode
            w.ue(3); // coded_block_pattern codeNum 3: 0
        }));
        let pics = run(&s).unwrap();
        assert!((0..3).all(|c| all(&pics[0], c, 128)));
    }

    #[test]
    fn bad_mb_type_is_an_error() {
        let mut s = sets(1, 1);
        s.extend(idr_slice(0, 1, |w, _| w.ue(26)));
        assert_eq!(run(&s).unwrap_err(), Error::InvalidData("mb_type"));
    }

    #[test]
    fn a_truncated_slice_drops_only_its_picture() {
        let mut s = sets(1, 1);
        s.extend(idr_slice(0, 1, |w, bits| pcm_mb(w, bits, |_, _, _| 9)));
        // The second picture stops 10 samples into the PCM data.
        s.extend(idr_slice(0, 1, |w, bits| {
            w.ue(25);
            for _ in 0..(8 - (bits + 9) % 8) % 8 {
                w.flag(false);
            }
            for _ in 0..10 {
                w.u(8, 1);
            }
        }));
        let mut out = Vec::new();
        let none = AtomicBool::new(false);
        let r = decode_into(&s, &Options::default(), &Limits::default(), &none, &mut out);
        assert!(r.is_err());
        assert_eq!(out.len(), 1);
        assert!(all(&out[0], 0, 9));
    }

    #[test]
    fn overlapping_slices_are_an_error() {
        let mut s = sets(2, 1);
        s.extend(idr_slice(0, 1, |w, bits| {
            pcm_mb(w, bits, |_, _, _| 1);
            pcm_mb(w, 0, |_, _, _| 2);
        }));
        s.extend(idr_slice(1, 1, |w, bits| pcm_mb(w, bits, |_, _, _| 3)));
        let mut out = Vec::new();
        let none = AtomicBool::new(false);
        let r = decode_into(&s, &Options::default(), &Limits::default(), &none, &mut out);
        assert_eq!(r.unwrap_err(), Error::InvalidData("macroblock address"));
        assert!(out.is_empty());
    }
}
