//! slice_data() (7.3.4) and macroblock_layer() (7.3.5) of CAVLC and CABAC I and P slices
//! (the two entropy decoders sit behind [`Ent`]; the macroblock flow exists once): mb_skip_run
//! or mb_skip_flag and P_Skip (8.4.1.1), mb_type (Tables 7-11 and 7-13), I_PCM samples,
//! mb_pred() intra modes (7.3.5.1) with the Intra4x4PredMode prediction of 8.3.1.1, mb_pred() /
//! sub_mb_pred() motion of P macroblocks (ref_idx_l0 te(v), mvd_l0, mv = mvp + mvd with
//! [`mvpred`], then [`mc::predict`]), intra_chroma_pred_mode, coded_block_pattern me(v) (9.1.2,
//! Table 9-4),
//! mb_qp_delta (7.4.5, 7-37), residual() (7.3.5.3) with nC of 9.2.1, and the reconstruction of
//! each macroblock into the frame.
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
use crate::cabac::Cabac;
use crate::cabac_mb::{self, Block, Nb};
use crate::cavlc;
use crate::error::{Error, Result};
use crate::frame::{BLK_XY, Frame, MbInfo, MbKind, RefPic, blk_at};
use crate::intra::{self, Neighbours};
use crate::mc;
use crate::mvpred;
use crate::ps::Pps;
use crate::slice::{SliceHeader, SliceType};
use crate::transform::{self, LevelScale, ListScale};

/// What the macroblock layer needs from its slice and picture.
pub(crate) struct SliceCtx<'a> {
    /// The slice header: `slice_type`, `first_mb_in_slice`, `slice_qp` (QPY,PRED of the first
    /// macroblock), `num_ref_idx_active[0]` (the te(v) range of ref_idx_l0),
    /// `disable_deblocking_filter_idc` and the two offsets (copied into every
    /// [`MbInfo`](crate::frame::MbInfo) of the slice, the offsets doubled).
    pub header: &'a SliceHeader,
    /// `chroma_qp_index_offset` (Cb), `second_chroma_qp_index_offset` (Cr) and
    /// `constrained_intra_pred`.
    pub pps: &'a Pps,
    /// The number of this slice in its picture, for `MbInfo::slice`.
    pub slice_num: u32,
    /// LevelScale4x4 of the picture's scaling matrix: lists 0, 1, 2 (Y, Cb, Cr) for intra
    /// macroblocks, 3, 4, 5 for inter macroblocks.
    pub scale: &'a LevelScale,
    /// RefPicList0 of a P slice after modification (8.2.4), exactly `num_ref_idx_active[0]`
    /// entries; empty for an I slice. None is "no reference picture" or a "non-existing" frame
    /// (8.2.5.2): a macroblock that uses it is [`Error::InvalidData`].
    pub refs: &'a [Option<RefPic<'a>>],
}

/// Decodes slice_data() of one I or P slice into `f`, starting at `r` (just after the slice
/// header), and writes each macroblock's [`MbInfo`](crate::frame::MbInfo).
///
/// Starts at CurrMbAddr = `first_mb_in_slice` and stops when `more_rbsp_data()` is false after
/// a macroblock or after a non-zero mb_skip_run (7.3.4); a CABAC slice (`pps.cabac`) stops
/// after end_of_slice_flag 1 and needs cabac_alignment_one_bits first. Errors:
/// [`Error::InvalidData`] for a macroblock address past the picture (including an mb_skip_run
/// running past it), a macroblock that is already decoded (overlapping slices), any syntax
/// value out of range (mb_type > 25 in I or > 30 in P slices, sub_mb_type > 3, ref_idx_l0 above
/// num_ref_idx_active - 1 or naming no picture, coded_block_pattern > 47, mb_qp_delta out of
/// the range -26..=25, intra mode needing unavailable samples), truncated data; whatever
/// [`crate::cavlc`] and [`crate::intra`] return.
pub(crate) fn decode_slice(r: &mut BitReader<'_>, s: &SliceCtx<'_>, f: &mut Frame) -> Result<()> {
    let mut qp = u8::try_from(s.header.slice_qp)
        .ok()
        .filter(|&q| q <= 51)
        .ok_or(Error::InvalidData("slice QP"))?;
    if s.pps.cabac {
        return decode_slice_cabac(r, s, f, qp);
    }
    let mut addr = s.header.first_mb_in_slice as usize;
    let stop = r.stop_bit().unwrap_or(0);
    let p = s.header.slice_type == SliceType::P;
    loop {
        if p {
            // mb_skip_run (7.3.4): that many P_Skip macroblocks, then more data or the end.
            let run = r.ue()? as usize;
            let end = addr
                .checked_add(run)
                .filter(|&e| e <= f.mbs.len())
                .ok_or(Error::InvalidData("mb_skip_run"))?;
            while addr < end {
                p_skip_mb(s, f, addr, qp)?;
                addr += 1;
            }
            if run > 0 && r.pos() >= stop {
                return Ok(());
            }
        }
        macroblock(&mut Ent::Vlc(&mut *r), s, f, addr, &mut qp)?;
        // `macroblock` checked addr < the number of macroblocks.
        addr += 1;
        if r.pos() >= stop {
            return Ok(());
        }
    }
}

/// slice_data() (7.3.4) of a CABAC slice: cabac_alignment_one_bits, then per macroblock
/// mb_skip_flag (P) or macroblock_layer(), then end_of_slice_flag.
fn decode_slice_cabac(
    r: &mut BitReader<'_>,
    s: &SliceCtx<'_>,
    f: &mut Frame,
    mut qp: u8,
) -> Result<()> {
    while !r.pos().is_multiple_of(8) {
        if !r.flag()? {
            return Err(Error::InvalidData("cabac_alignment_one_bit"));
        }
    }
    let p = s.header.slice_type == SliceType::P;
    let init_idc = p.then_some(s.header.cabac_init_idc);
    let mut c = Cabac::new(r.clone(), s.header.slice_qp, init_idc)?;
    let mut prev_dqp = false;
    let mut addr = s.header.first_mb_in_slice as usize;
    loop {
        let (mb_x, mb_y) = mb_pos(f, addr)?;
        let skipped = p && {
            let a = f.avail(mb_x, mb_y, -1, 0, s.slice_num).copied();
            let b = f.avail(mb_x, mb_y, 0, -1, s.slice_num).copied();
            let nb = Nb {
                a: a.as_ref(),
                b: b.as_ref(),
            };
            cabac_mb::mb_skip_flag(&mut c, nb)?
        };
        if skipped {
            p_skip_mb(s, f, addr, qp)?;
            prev_dqp = false;
        } else {
            let mut e = Ent::Cabac(&mut c, &mut prev_dqp);
            macroblock(&mut e, s, f, addr, &mut qp)?;
        }
        if cabac_mb::end_of_slice_flag(&mut c)? {
            return Ok(());
        }
        addr += 1;
    }
}

/// The entropy decoder of a slice. Cabac also carries "the previous macroblock's mb_qp_delta
/// was not 0" (9.3.3.1.1.5).
enum Ent<'r, 'a> {
    Vlc(&'r mut BitReader<'a>),
    Cabac(&'r mut Cabac<'a>, &'r mut bool),
}

impl Ent<'_, '_> {
    /// mb_type in the numbering of Tables 7-11 and 7-13 (P: 5.. is intra).
    fn mb_type(&mut self, p: bool, nb: Nb<'_>) -> Result<u32> {
        match self {
            Self::Vlc(r) => r.ue_max(if p { 30 } else { 25 }, "mb_type"),
            Self::Cabac(c, _) if p => cabac_mb::mb_type_p(c),
            Self::Cabac(c, _) => cabac_mb::mb_type_i(c, nb),
        }
    }

    fn sub_mb_type(&mut self) -> Result<u32> {
        match self {
            Self::Vlc(r) => r.ue_max(3, "sub_mb_type"),
            Self::Cabac(c, _) => cabac_mb::sub_mb_type_p(c),
        }
    }

    /// Intra4x4PredMode from prev_intra4x4_pred_mode_flag / rem_intra4x4_pred_mode given the
    /// predicted mode `pred` (8.3.1.1).
    fn intra_mode(&mut self, pred: u8) -> Result<u8> {
        let rem = match self {
            Self::Vlc(r) => {
                if r.flag()? {
                    return Ok(pred);
                }
                r.u(3)? as u8
            }
            Self::Cabac(c, _) => {
                if cabac_mb::prev_intra4x4_pred_mode_flag(c)? {
                    return Ok(pred);
                }
                cabac_mb::rem_intra4x4_pred_mode(c)?
            }
        };
        Ok(if rem < pred { rem } else { rem + 1 })
    }

    fn chroma_pred_mode(&mut self, nb: Nb<'_>) -> Result<u8> {
        match self {
            Self::Vlc(r) => r.ue_u8(3, "intra_chroma_pred_mode"),
            Self::Cabac(c, _) => cabac_mb::intra_chroma_pred_mode(c, nb),
        }
    }

    /// coded_block_pattern (CodedBlockPatternLuma | Chroma << 4) of a non-Intra_16x16
    /// macroblock; `intra` picks the me(v) column.
    fn cbp(&mut self, intra: bool, nb: Nb<'_>) -> Result<u8> {
        match self {
            Self::Vlc(r) => {
                let code = r.ue_max(47, "coded_block_pattern")?;
                let table = if intra { &CBP_INTRA } else { &CBP_INTER };
                Ok(table.get(code as usize).copied().unwrap_or(0))
            }
            Self::Cabac(c, _) => cabac_mb::coded_block_pattern(c, nb),
        }
    }

    /// mb_qp_delta when `present`, else 0.
    fn qp_delta(&mut self, present: bool) -> Result<i32> {
        match self {
            Self::Vlc(r) if present => r.se_range(-26, 25, "mb_qp_delta"),
            Self::Vlc(_) => Ok(0),
            Self::Cabac(c, prev) => {
                let d = if present {
                    cabac_mb::mb_qp_delta(c, **prev)?
                } else {
                    0
                };
                **prev = d != 0;
                Ok(d)
            }
        }
    }

    /// ref_idx_l0 (te(v) / CABAC) when `num_ref_idx_active[0] > 1`, else 0, of the partition
    /// at `at` inside the macroblock whose record so far is `cur`; the picture must exist.
    fn ref_idx(
        &mut self,
        s: &SliceCtx<'_>,
        nb: Nb<'_>,
        cur: &MbInfo,
        at: (usize, usize),
    ) -> Result<i8> {
        let n = s.header.num_ref_idx_active[0];
        let idx = match self {
            Self::Vlc(r) => match n {
                0 | 1 => 0,
                2 => u32::from(!r.flag()?),
                _ => r.ue_max(n - 1, "ref_idx_l0")?,
            },
            Self::Cabac(c, _) if n > 1 => cabac_mb::ref_idx_l0(c, nb, cur, at, n - 1)?,
            Self::Cabac(..) => 0,
        };
        let idx = i8::try_from(idx).map_err(|_| Error::InvalidData("ref_idx_l0"))?;
        ref_pic(s, idx)?;
        Ok(idx)
    }

    /// mvd_l0 component `comp` of the partition at `at`.
    fn mvd(&mut self, nb: Nb<'_>, cur: &MbInfo, at: (usize, usize), comp: usize) -> Result<i32> {
        match self {
            Self::Vlc(r) => r.se_range(-32768, 32767, "mvd_l0"),
            Self::Cabac(c, _) => cabac_mb::mvd_l0(c, nb, cur, at, comp),
        }
    }

    /// residual() of a macroblock of `kind`; `a` and `b` are the left and upper macroblocks
    /// when available.
    fn residual(
        &mut self,
        i16: bool,
        kind: MbKind,
        cbp: (u8, u8),
        a: Option<&MbInfo>,
        b: Option<&MbInfo>,
    ) -> Result<Residual> {
        match self {
            Self::Vlc(r) => read_residual(r, i16, cbp, a, b),
            Self::Cabac(c, _) => read_residual_cabac(c, i16, kind, cbp, Nb { a, b }),
        }
    }
}

/// Table 9-4 (a), Intra_4x4 column: coded_block_pattern by codeNum.
const CBP_INTRA: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

/// Table 9-4 (a), Inter column: coded_block_pattern by codeNum.
const CBP_INTER: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// The luma prediction of a macroblock.
enum Luma {
    /// Inter: the prediction is already in the frame; the residual uses the inter lists.
    Inter,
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
    /// `MbInfo::cbf` (CABAC only).
    cbf: u32,
}

/// One macroblock_layer() (7.3.5) at `addr`: parse, reconstruct, record.
fn macroblock(
    e: &mut Ent<'_, '_>,
    s: &SliceCtx<'_>,
    f: &mut Frame,
    addr: usize,
    qp: &mut u8,
) -> Result<()> {
    let (mb_x, mb_y) = mb_pos(f, addr)?;
    let p = s.header.slice_type == SliceType::P;
    let slice = s.slice_num;
    let a = f.avail(mb_x, mb_y, -1, 0, slice).copied();
    let b = f.avail(mb_x, mb_y, 0, -1, slice).copied();
    let cnb = Nb {
        a: a.as_ref(),
        b: b.as_ref(),
    };
    let raw = e.mb_type(p, cnb)?;
    // Table 7-13: 0..=4 are the inter types, 5..=30 the intra types of Table 7-11.
    let mb_type = match (p, raw.checked_sub(5)) {
        (true, None) => return inter_mb(e, s, f, addr, (mb_x, mb_y), raw, qp),
        (true, Some(t)) => t,
        (false, _) => raw,
    };
    if mb_type == 25 {
        return pcm(e, s, f, addr, (mb_x, mb_y));
    }
    // 8.3.1.2, 8.3.3, 8.3.4: with constrained_intra_pred an Inter neighbour is not available
    // for intra prediction, and (8.3.1.1) sets dcPredModePredictedFlag. nC (a, b) is not
    // affected.
    let cip = s.pps.constrained_intra_pred;
    let ia = a.filter(|m| usable(cip, m));
    let ib = b.filter(|m| usable(cip, m));
    let nb = Neighbours {
        a: ia.is_some(),
        b: ib.is_some(),
        c: f.avail(mb_x, mb_y, 1, -1, slice)
            .is_some_and(|m| usable(cip, m)),
        d: f.avail(mb_x, mb_y, -1, -1, slice)
            .is_some_and(|m| usable(cip, m)),
    };
    let i16 = mb_type != 0;
    let mut modes = [0u8; 16];
    if !i16 {
        for (blk, &(bx, by)) in BLK_XY.iter().enumerate() {
            let left = match bx.checked_sub(1) {
                Some(x) => modes.get(blk_at(x, by)).copied(),
                None => neighbour_mode(ia.as_ref(), 15, by),
            };
            let above = match by.checked_sub(1) {
                Some(y) => modes.get(blk_at(bx, y)).copied(),
                None => neighbour_mode(ib.as_ref(), bx, 15),
            };
            // 8.3.1.1: dcPredModePredictedFlag when a neighbour is unavailable.
            let pred = left.zip(above).map_or(2, |(l, u)| l.min(u));
            let mode = e.intra_mode(pred)?;
            if let Some(m) = modes.get_mut(blk) {
                *m = mode;
            }
        }
    }
    let chroma_mode = e.chroma_pred_mode(cnb)?;
    let t = mb_type.saturating_sub(1);
    let (cbp_l, cbp_c) = if i16 {
        (if mb_type >= 13 { 15 } else { 0 }, ((t / 4) % 3) as u8)
    } else {
        let cbp = e.cbp(true, cnb)?;
        (cbp & 15, cbp >> 4)
    };
    qp_delta(e, qp, i16 || cbp_l != 0 || cbp_c != 0)?;
    let kind = if i16 { MbKind::I16x16 } else { MbKind::I4x4 };
    let res = e.residual(i16, kind, (cbp_l, cbp_c), a.as_ref(), b.as_ref())?;
    let qp_c = chroma_qps(s, *qp);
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
    let info = MbInfo {
        intra4x4_modes: modes,
        total_coeff: res.tc,
        cbp: cbp_l | (cbp_c << 4),
        chroma_pred_mode: chroma_mode,
        cbf: res.cbf,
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

/// The column and row of the macroblock at `addr`, which must exist and not be decoded yet.
fn mb_pos(f: &Frame, addr: usize) -> Result<(usize, usize)> {
    if f.mbs.get(addr).map(|m| m.kind) != Some(MbKind::NotDecoded) {
        return Err(Error::InvalidData("macroblock address"));
    }
    Ok((
        addr.checked_rem(f.width_mbs).unwrap_or(0),
        addr.checked_div(f.width_mbs).unwrap_or(0),
    ))
}

/// Whether the neighbour `m` may be used for intra prediction: any decoded macroblock, or with
/// constrained_intra_pred_flag only an intra one.
fn usable(constrained_intra_pred: bool, m: &MbInfo) -> bool {
    !constrained_intra_pred || m.kind.is_intra()
}

/// mb_qp_delta (7.4.5), read when `present`, applied to `qp` (7-37).
fn qp_delta(e: &mut Ent<'_, '_>, qp: &mut u8, present: bool) -> Result<()> {
    let delta = e.qp_delta(present)?;
    let v = (i32::from(*qp) + delta + 52) % 52;
    *qp = u8::try_from(v).unwrap_or(0);
    Ok(())
}

/// QPC of Cb and Cr for the luma QP `qp`.
fn chroma_qps(s: &SliceCtx<'_>, qp: u8) -> [u8; 2] {
    [
        transform::chroma_qp(qp, s.pps.chroma_qp_index_offset),
        transform::chroma_qp(qp, s.pps.second_chroma_qp_index_offset),
    ]
}

/// RefPicList0[`idx`], or [`Error::InvalidData`] when there is no such entry or it is "no
/// reference picture" / a "non-existing" frame.
fn ref_pic<'a>(s: &SliceCtx<'a>, idx: i8) -> Result<RefPic<'a>> {
    usize::try_from(idx)
        .ok()
        .and_then(|i| s.refs.get(i))
        .copied()
        .flatten()
        .ok_or(Error::InvalidData("ref_idx_l0"))
}

/// A P_Skip macroblock (8.4.1.1) at `addr`: refIdxL0 0, the predicted vector, no residual,
/// QPY = QPY,PRED.
fn p_skip_mb(s: &SliceCtx<'_>, f: &mut Frame, addr: usize, qp: u8) -> Result<()> {
    let (mb_x, mb_y) = mb_pos(f, addr)?;
    let rp = ref_pic(s, 0)?;
    let mv = mvpred::p_skip(f, (mb_x, mb_y), s.slice_num);
    mc::predict(f, rp.frame, (16 * mb_x, 16 * mb_y), (16, 16), mv);
    let info = MbInfo {
        mv: [mv; 16],
        ref_id: [rp.id; 4],
        skip: true,
        ..mb_info(s, MbKind::Inter, qp, chroma_qps(s, qp))
    };
    if let Some(slot) = f.mbs.get_mut(addr) {
        *slot = info;
    }
    Ok(())
}

/// The motion of the current inter macroblock derived so far, for [`mvpred::predict`].
struct Motion {
    cur: MbInfo,
    /// Bit luma4x4BlkIdx set for each 4x4 block whose motion is in `cur`.
    done: u16,
    /// Macroblock column and row.
    pos: (usize, usize),
}

/// Stores `ref_idx` in `cur` for the 8x8 quadrants of the partition `(x, y, w, h)`, so the
/// CABAC ref_idx context of the next partition sees it (the motion itself is derived later).
fn set_ref(cur: &mut MbInfo, (x, y, w, h): (usize, usize, usize, usize), ref_idx: i8) {
    for (q, slot) in cur.ref_idx.iter_mut().enumerate() {
        if (x..x + w).contains(&(8 * (q % 2))) && (y..y + h).contains(&(8 * (q / 2))) {
            *slot = ref_idx;
        }
    }
}

/// One partition `(x, y, w, h)` of an inter macroblock: reads mvd_l0, derives mvL0 = mvpL0 +
/// mvd (8.4.1, wrapping), records it in `m` and predicts the samples into `f` (8.4.2).
fn motion(
    e: &mut Ent<'_, '_>,
    s: &SliceCtx<'_>,
    f: &mut Frame,
    m: &mut Motion,
    nb: Nb<'_>,
    (x, y, w, h): (usize, usize, usize, usize),
    ref_idx: i8,
) -> Result<()> {
    let rp = ref_pic(s, ref_idx)?;
    let dx = e.mvd(nb, &m.cur, (x, y), 0)?;
    let dy = e.mvd(nb, &m.cur, (x, y), 1)?;
    let abs = |d: i32| u8::try_from(d.unsigned_abs().min(255)).unwrap_or(255);
    let part = (x, y, w, h);
    let [px, py] = mvpred::predict(f, &m.cur, m.done, m.pos, s.slice_num, part, ref_idx);
    let mv = [px.wrapping_add(dx as i16), py.wrapping_add(dy as i16)];
    for (blk, &(bx, by)) in BLK_XY.iter().enumerate() {
        if !(x..x + w).contains(&bx) || !(y..y + h).contains(&by) {
            continue;
        }
        if let Some(v) = m.cur.mv.get_mut(blk) {
            *v = mv;
        }
        if let Some(v) = m.cur.mvd.get_mut(blk) {
            *v = [abs(dx), abs(dy)];
        }
        m.done |= 1u16 << blk;
        let q = blk / 4;
        if let (Some(i), Some(id)) = (m.cur.ref_idx.get_mut(q), m.cur.ref_id.get_mut(q)) {
            *i = ref_idx;
            *id = rp.id;
        }
    }
    let at = (16 * m.pos.0 + x, 16 * m.pos.1 + y);
    mc::predict(f, rp.frame, at, (w, h), mv);
    Ok(())
}

/// A P macroblock of mb_type `mb_type` 0..=4 (Table 7-13): mb_pred() / sub_mb_pred() with the
/// motion and prediction of each partition, coded_block_pattern (Inter column), mb_qp_delta,
/// residual and reconstruction.
fn inter_mb(
    e: &mut Ent<'_, '_>,
    s: &SliceCtx<'_>,
    f: &mut Frame,
    addr: usize,
    pos: (usize, usize),
    mb_type: u32,
    qp: &mut u8,
) -> Result<()> {
    let a = f.avail(pos.0, pos.1, -1, 0, s.slice_num).copied();
    let b = f.avail(pos.0, pos.1, 0, -1, s.slice_num).copied();
    let nb = Nb {
        a: a.as_ref(),
        b: b.as_ref(),
    };
    let mut m = Motion {
        cur: MbInfo {
            kind: MbKind::Inter,
            ..MbInfo::default()
        },
        done: 0,
        pos,
    };
    if mb_type < 3 {
        let parts: &[(usize, usize, usize, usize)] = match mb_type {
            0 => &[(0, 0, 16, 16)],
            1 => &[(0, 0, 16, 8), (0, 8, 16, 8)],
            _ => &[(0, 0, 8, 16), (8, 0, 8, 16)],
        };
        let mut refs = [0i8; 2];
        for (&part, slot) in parts.iter().zip(&mut refs) {
            *slot = e.ref_idx(s, nb, &m.cur, (part.0, part.1))?;
            set_ref(&mut m.cur, part, *slot);
        }
        for (&part, &ref_idx) in parts.iter().zip(&refs) {
            motion(e, s, f, &mut m, nb, part, ref_idx)?;
        }
    } else {
        let mut sub = [0u32; 4];
        for t in &mut sub {
            *t = e.sub_mb_type()?;
        }
        let mut refs = [0i8; 4];
        if mb_type == 4 {
            // P_8x8ref0: ref_idx_l0 is not coded and 0.
            ref_pic(s, 0)?;
        } else {
            for (q, slot) in refs.iter_mut().enumerate() {
                let (x, y) = (8 * (q % 2), 8 * (q / 2));
                *slot = e.ref_idx(s, nb, &m.cur, (x, y))?;
                set_ref(&mut m.cur, (x, y, 8, 8), *slot);
            }
        }
        for (q, (&t, &ref_idx)) in sub.iter().zip(&refs).enumerate() {
            // Table 7-17: SubMbPartWidth x SubMbPartHeight.
            let (w, h) = match t {
                0 => (8, 8),
                1 => (8, 4),
                2 => (4, 8),
                _ => (4, 4),
            };
            for i in 0..64 / (w * h) {
                // 6.4.2.2: InverseRasterScan(subMbPartIdx, w, h, 8, ..).
                let x = 8 * (q % 2) + (i * w) % 8;
                let y = 8 * (q / 2) + (i * w / 8) * h;
                motion(e, s, f, &mut m, nb, (x, y, w, h), ref_idx)?;
            }
        }
    }
    let cbp = e.cbp(false, nb)?;
    qp_delta(e, qp, cbp != 0)?;
    let kind = MbKind::Inter;
    let res = e.residual(false, kind, (cbp & 15, cbp >> 4), a.as_ref(), b.as_ref())?;
    let qp_c = chroma_qps(s, *qp);
    let mb = Mb {
        x: pos.0,
        y: pos.1,
        qp: *qp,
        qp_c,
        nb: Neighbours::default(),
        luma: Luma::Inter,
        chroma_mode: 0,
        cbp_c: cbp >> 4,
    };
    reconstruct(f, s.scale, &mb, &res)?;
    let info = MbInfo {
        mv: m.cur.mv,
        ref_idx: m.cur.ref_idx,
        ref_id: m.cur.ref_id,
        total_coeff: res.tc,
        cbp,
        cbf: res.cbf,
        mvd: m.cur.mvd,
        ..mb_info(s, kind, *qp, qp_c)
    };
    if let Some(slot) = f.mbs.get_mut(addr) {
        *slot = info;
    }
    Ok(())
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
    e: &mut Ent<'_, '_>,
    s: &SliceCtx<'_>,
    f: &mut Frame,
    addr: usize,
    (mb_x, mb_y): (usize, usize),
) -> Result<()> {
    let r = match e {
        Ent::Vlc(r) => &mut **r,
        Ent::Cabac(c, _) => c.reader(),
    };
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
    if let Ent::Cabac(c, prev_dqp) = e {
        // 9.3.1.2: the engine restarts after the samples; contexts are kept.
        c.reinit()?;
        **prev_dqp = false;
    }
    let qp_c = [
        transform::chroma_qp(0, s.pps.chroma_qp_index_offset),
        transform::chroma_qp(0, s.pps.second_chroma_qp_index_offset),
    ];
    let info = MbInfo {
        total_coeff: [16; 24],
        cbp: 47,
        cbf: 0x07FF_FFFF,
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

/// residual() of a CABAC macroblock of `kind` (I4x4, I16x16 or Inter) with the
/// coded_block_pattern `(luma, chroma)`. `cur` is the record cabac_mb reads for the blocks of
/// this macroblock decoded so far (kind, cbp, cbf).
fn read_residual_cabac(
    c: &mut Cabac<'_>,
    i16: bool,
    kind: MbKind,
    (cbp_l, cbp_c): (u8, u8),
    nb: Nb<'_>,
) -> Result<Residual> {
    let mut res = Residual::default();
    let mut cur = MbInfo {
        kind,
        cbp: cbp_l | (cbp_c << 4),
        ..MbInfo::default()
    };
    if i16 {
        cabac_block(c, nb, &mut cur, Block::LumaDc, &mut res.luma_dc)?;
    }
    for (blk, lv) in res.luma.iter_mut().enumerate() {
        if (cbp_l >> (blk / 4)) & 1 == 0 {
            continue;
        }
        let t = if i16 {
            cabac_ac(c, nb, &mut cur, Block::LumaAc(blk), lv)?
        } else {
            cabac_block(c, nb, &mut cur, Block::Luma4x4(blk), lv)?
        };
        if let Some(n) = res.tc.get_mut(blk) {
            *n = t;
        }
    }
    if cbp_c != 0 {
        for (comp, dc) in res.chroma_dc.iter_mut().enumerate() {
            cabac_block(c, nb, &mut cur, Block::ChromaDc(comp), dc)?;
        }
    }
    if cbp_c == 2 {
        for (comp, blocks) in res.chroma_ac.iter_mut().enumerate() {
            for (blk, lv) in blocks.iter_mut().enumerate() {
                let t = cabac_ac(c, nb, &mut cur, Block::ChromaAc(comp, blk), lv)?;
                if let Some(n) = res.tc.get_mut(16 + 4 * comp + blk) {
                    *n = t;
                }
            }
        }
    }
    res.cbf = cur.cbf;
    Ok(res)
}

/// One CABAC residual block; a non-zero count sets its coded_block_flag bit in `cur.cbf`
/// before the next block, which may be its neighbour.
fn cabac_block(
    c: &mut Cabac<'_>,
    nb: Nb<'_>,
    cur: &mut MbInfo,
    blk: Block,
    lv: &mut [i32],
) -> Result<u8> {
    let n = cabac_mb::residual_block(c, nb, cur, blk, lv)?;
    if n > 0 {
        cur.cbf |= blk.cbf_bit();
    }
    Ok(n)
}

/// A 15-level CABAC AC block into `lv[1..16]`; returns its number of non-zero levels.
fn cabac_ac(
    c: &mut Cabac<'_>,
    nb: Nb<'_>,
    cur: &mut MbInfo,
    blk: Block,
    lv: &mut [i32; 16],
) -> Result<u8> {
    let mut ac = [0i32; 15];
    let t = cabac_block(c, nb, cur, blk, &mut ac)?;
    for (d, v) in lv.iter_mut().skip(1).zip(ac) {
        *d = v;
    }
    Ok(t)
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
fn reconstruct(f: &mut Frame, scale: &LevelScale, m: &Mb, res: &Residual) -> Result<()> {
    let [sy, sc, _] = f.stride;
    let [py, pcb, pcr] = &mut f.planes;
    let tc = |i: usize| res.tc.get(i).copied().unwrap_or(0);
    let (lx, ly) = (16 * m.x, 16 * m.y);
    let inter = matches!(m.luma, Luma::Inter);
    match &m.luma {
        Luma::Inter => {
            // The prediction is in the frame already (8.4.2); only the residual is added.
            for (blk, (lv, &(bx, by))) in res.luma.iter().zip(&BLK_XY).enumerate() {
                if tc(blk) != 0 {
                    add_block(py, sy, (lx + bx, ly + by), lv, None, m.qp, &scale[3]);
                }
            }
        }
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
        if !inter {
            intra::pred_chroma(plane, sc, m.x, m.y, m.chroma_mode, m.nb)?;
        }
        if m.cbp_c == 0 {
            continue;
        }
        let (Some(dcl), Some(acs), Some(&qp), Some(ls)) = (
            res.chroma_dc.get(comp),
            res.chroma_ac.get(comp),
            m.qp_c.get(comp),
            scale.get(comp + if inter { 4 } else { 1 }),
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
    use crate::cabac::Encoder;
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

    fn frame(w: u32, h: u32) -> Frame {
        let l = std::sync::Arc::new(crate::ledger::Ledger::default());
        l.reset(1 << 24).unwrap();
        Frame::new(w, h, &l).unwrap()
    }

    /// A frame with luma `(10 * x + y) % 256` at (x, y) and a chroma ramp.
    fn ramp(w: u32, h: u32) -> Frame {
        let mut f = frame(w, h);
        let stride = f.stride[0];
        for (i, s) in f.planes[0].iter_mut().enumerate() {
            *s = ((10 * (i % stride) + i / stride) % 256) as u8;
        }
        for plane in &mut f.planes[1..] {
            for (i, s) in plane.iter_mut().enumerate() {
                *s = (i % 200) as u8;
            }
        }
        f
    }

    fn rp(id: u8, f: &Frame) -> Option<RefPic<'_>> {
        Some(RefPic { id, frame: f })
    }

    fn p_header(nref: u32) -> SliceHeader {
        SliceHeader {
            first_mb_in_slice: 0,
            slice_type: SliceType::P,
            pps_id: 0,
            idr: false,
            frame_num: 1,
            idr_pic_id: 0,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0, 0],
            redundant_pic_cnt: 0,
            direct_spatial_mv_pred: false,
            num_ref_idx_active: [nref, 0],
            ref_pic_list_modification: [Vec::new(), Vec::new()],
            pred_weights: None,
            marking: None,
            cabac_init_idc: 0,
            slice_qp: 26,
            disable_deblocking_filter_idc: 1,
            slice_alpha_c0_offset_div2: 0,
            slice_beta_offset_div2: 0,
            header_bits: 0,
        }
    }

    /// Decodes the P slice data written by `data` into `f` with the list `refs`.
    fn run_p(
        f: &mut Frame,
        refs: &[Option<RefPic<'_>>],
        constrained_intra_pred: bool,
        data: impl FnOnce(&mut BitWriter),
    ) -> Result<()> {
        let mut pps = crate::ps::parse_pps(&pps_rbsp((0, 3), false, 0, false, |_| {})).unwrap();
        pps.constrained_intra_pred = constrained_intra_pred;
        let header = p_header(refs.len() as u32);
        let scale = transform::level_scale(&crate::ps::ScalingMatrix {
            l4: [[16; 16]; 6],
            l8: [[16; 64]; 2],
        });
        let mut w = BitWriter::default();
        data(&mut w);
        let bytes = w.finish();
        let s = SliceCtx {
            header: &header,
            pps: &pps,
            slice_num: 0,
            scale: &scale,
            refs,
        };
        decode_slice(&mut BitReader::new(&bytes), &s, f)
    }

    #[test]
    fn cbp_inter_table_is_a_permutation() {
        let mut t = CBP_INTER;
        t.sort_unstable();
        assert!(t.iter().copied().eq(0..48));
        // Table 9-4 (a), Inter column.
        assert_eq!(CBP_INTER.get(..4), Some(&[0, 16, 1, 2][..]));
        assert_eq!(CBP_INTER.get(12), Some(&47));
        assert_eq!(CBP_INTER.get(47), Some(&41));
    }

    #[test]
    fn p_skip_copies_the_reference() {
        let r0 = ramp(2, 1);
        let mut cur = frame(2, 1);
        run_p(&mut cur, &[rp(0, &r0)], false, |w| w.ue(2)).unwrap();
        assert_eq!(cur.planes, r0.planes);
        assert!(cur.mbs.iter().all(|m| m.kind == MbKind::Inter));
        assert!(cur.mbs.iter().all(|m| m.mv == [[0, 0]; 16]));
        assert!(cur.mbs.iter().all(|m| m.ref_id == [0; 4]));
    }

    #[test]
    fn p_l0_16x16_shifts_by_one_sample() {
        let r0 = ramp(1, 1);
        let mut cur = frame(1, 1);
        run_p(&mut cur, &[rp(0, &r0)], false, |w| {
            w.ue(0); // mb_skip_run
            w.ue(0); // P_L0_16x16
            w.se(4); // mvd_l0: one luma sample right
            w.se(0);
            w.ue(0); // coded_block_pattern 0
        })
        .unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let want = r0.planes[0][y * 16 + (x + 1).min(15)];
                assert_eq!(cur.planes[0][y * 16 + x], want, "({x}, {y})");
            }
        }
        assert_eq!(cur.mbs[0].mv, [[4, 0]; 16]);
    }

    #[test]
    fn ref_idx_is_te_coded() {
        let (r0, r1, r2) = (ramp(1, 1), ramp(1, 1), ramp(1, 1));
        // Two entries: one bit, inverted (9.1).
        let refs2 = [rp(0, &r0), rp(1, &r1)];
        let mut cur = frame(1, 1);
        run_p(&mut cur, &refs2, false, |w| {
            w.ue(0);
            w.ue(0);
            w.flag(false);
            w.se(0);
            w.se(0);
            w.ue(0);
        })
        .unwrap();
        assert_eq!(cur.mbs[0].ref_idx, [1; 4]);
        assert_eq!(cur.mbs[0].ref_id, [1; 4]);
        // Three entries: ue(v).
        let refs3 = [rp(0, &r0), rp(1, &r1), rp(2, &r2)];
        let mut cur = frame(1, 1);
        run_p(&mut cur, &refs3, false, |w| {
            w.ue(0);
            w.ue(0);
            w.ue(2);
            w.se(0);
            w.se(0);
            w.ue(0);
        })
        .unwrap();
        assert_eq!(cur.mbs[0].ref_idx, [2; 4]);
        assert_eq!(cur.mbs[0].ref_id, [2; 4]);
        // Above num_ref_idx_active - 1.
        let mut cur = frame(1, 1);
        let r = run_p(&mut cur, &refs3, false, |w| {
            w.ue(0);
            w.ue(0);
            w.ue(3);
        });
        assert_eq!(r.unwrap_err(), Error::InvalidData("ref_idx_l0"));
        // An entry that is no reference picture.
        let holes = [rp(0, &r0), None];
        let mut cur = frame(1, 1);
        let r = run_p(&mut cur, &holes, false, |w| {
            w.ue(0);
            w.ue(0);
            w.flag(false);
        });
        assert_eq!(r.unwrap_err(), Error::InvalidData("ref_idx_l0"));
    }

    #[test]
    fn mb_skip_run_past_the_picture_is_an_error() {
        let r0 = ramp(1, 1);
        let mut cur = frame(1, 1);
        let r = run_p(&mut cur, &[rp(0, &r0)], false, |w| w.ue(2));
        assert_eq!(r.unwrap_err(), Error::InvalidData("mb_skip_run"));
    }

    #[test]
    fn p_8x8ref0_has_no_ref_idx_and_sub_partitions_predict() {
        let (r0, r1, r2) = (ramp(1, 1), ramp(1, 1), ramp(1, 1));
        let refs = [rp(0, &r0), rp(1, &r1), rp(2, &r2)];
        let mut cur = frame(1, 1);
        run_p(&mut cur, &refs, false, |w| {
            w.ue(0); // mb_skip_run
            w.ue(4); // P_8x8ref0
            for t in [0, 1, 2, 3] {
                w.ue(t); // sub_mb_type: 8x8, 8x4, 4x8, 4x4
            }
            // 1 + 2 + 2 + 4 partitions; only the first two have a non-zero mvd.
            w.se(2);
            w.se(0);
            w.se(1);
            w.se(1);
            for _ in 0..14 {
                w.se(0);
            }
            w.ue(0); // coded_block_pattern 0
        })
        .unwrap();
        let m = &cur.mbs[0];
        assert_eq!(m.ref_idx, [0; 4]);
        assert_eq!(m.ref_id, [0; 4]);
        assert_eq!(m.mv[..4], [[2, 0]; 4]);
        // Quadrant 1, 8x4 top: A is quadrant 0 only (B and C unavailable): mv (2, 0) + (1, 1).
        assert_eq!(m.mv[4..6], [[3, 1]; 2]);
        // Bottom: A = block 3 (2, 0), B = block 4 (3, 1), C (right of the MB) -> D = block 1
        // (2, 0): median (2, 0).
        assert_eq!(m.mv[6..8], [[2, 0]; 2]);
    }

    #[test]
    fn constrained_intra_pred_hides_inter_neighbours() {
        let r0 = ramp(2, 1);
        let data = |w: &mut BitWriter| {
            // Macroblock 0: P_L0_16x16, zero mvd, no residual.
            w.ue(0);
            w.ue(0);
            w.se(0);
            w.se(0);
            w.ue(0);
            // Macroblock 1: I_16x16_1_0_0 (horizontal: needs A), then chroma mode DC,
            // mb_qp_delta 0 and an empty Intra16x16DCLevel.
            w.ue(0);
            w.ue(5 + 2);
            w.ue(0);
            w.se(0);
            w.flag(true);
        };
        let mut cur = frame(2, 1);
        run_p(&mut cur, &[rp(0, &r0)], false, data).unwrap();
        assert_eq!(cur.mbs[1].kind, MbKind::I16x16);
        let mut cur = frame(2, 1);
        assert!(run_p(&mut cur, &[rp(0, &r0)], true, data).is_err());
    }

    /// Decodes the CABAC slice data at `r` into `f` (slice QP 26, cabac_init_idc 0).
    fn run_cabac(
        f: &mut Frame,
        ty: SliceType,
        refs: &[Option<RefPic<'_>>],
        mut r: BitReader<'_>,
    ) -> Result<()> {
        let pps = crate::ps::parse_pps(&pps_rbsp((0, 3), true, 0, false, |_| {})).unwrap();
        let mut header = p_header(refs.len() as u32);
        header.slice_type = ty;
        let scale = transform::level_scale(&crate::ps::ScalingMatrix {
            l4: [[16; 16]; 6],
            l8: [[16; 64]; 2],
        });
        let s = SliceCtx {
            header: &header,
            pps: &pps,
            slice_num: 0,
            scale: &scale,
            refs,
        };
        decode_slice(&mut r, &s, f)
    }

    fn bins(e: &mut Encoder, v: &[(usize, bool)]) {
        for &(ctx, bin) in v {
            e.decision(ctx, bin);
        }
    }

    /// mb_type I_16x16_2_0_0 (Table 9-36: 1 0 0 0 1 0, bin 0 at ctxIdx `ctx0`), chroma mode
    /// DC, mb_qp_delta 0 and an empty Intra16x16DCLevel (coded_block_flag at ctxIdx `cbf`).
    fn i16_dc_mb(e: &mut Encoder, ctx0: usize, cbf: usize) {
        e.decision(ctx0, true);
        e.terminate(false);
        bins(e, &[(6, false), (7, false), (9, true), (10, false)]);
        bins(e, &[(64, false), (60, false), (cbf, false)]);
    }

    #[test]
    fn cabac_i16x16_dc_without_residual_is_flat() {
        let mut e = Encoder::new(26, None);
        i16_dc_mb(&mut e, 3, 88);
        e.terminate(true);
        let bytes = e.finish();
        let mut cur = frame(1, 1);
        run_cabac(&mut cur, SliceType::I, &[], BitReader::new(&bytes)).unwrap();
        assert!(cur.planes.iter().all(|p| p.iter().all(|&v| v == 128)));
        assert_eq!(cur.mbs[0].kind, MbKind::I16x16);
        assert_eq!(cur.mbs[0].cbp, 0);
    }

    #[test]
    fn cabac_pcm_then_i16x16_restarts_the_engine() {
        let mut e = Encoder::new(26, None);
        e.decision(3, true);
        e.terminate(true);
        e.pcm(&[77; 384]);
        e.terminate(false);
        // The I_PCM neighbour on the left: mb_type inc 1, coded_block_flag inc 3.
        i16_dc_mb(&mut e, 4, 88);
        e.terminate(true);
        let bytes = e.finish();
        let mut cur = frame(2, 1);
        run_cabac(&mut cur, SliceType::I, &[], BitReader::new(&bytes)).unwrap();
        assert_eq!(cur.mbs[0].kind, MbKind::Pcm);
        assert_eq!((cur.mbs[0].cbp, cur.mbs[0].cbf), (47, 0x07FF_FFFF));
        assert_eq!(cur.mbs[1].kind, MbKind::I16x16);
        assert!(cur.planes[0].iter().all(|&v| v == 77));
        assert!(cur.planes[1].iter().all(|&v| v == 77));
    }

    #[test]
    fn cabac_p_skip_then_p_l0_16x16() {
        let r0 = ramp(2, 1);
        let mut e = Encoder::new(26, Some(0));
        e.decision(11, true); // mb_skip_flag
        e.terminate(false);
        e.decision(11, false);
        bins(&mut e, &[(14, false), (15, false), (16, false)]); // P_L0_16x16
        // mvd_l0 x = 4: TU prefix 1111 0, then the sign; y = 0.
        bins(
            &mut e,
            &[(40, true), (43, true), (44, true), (45, true), (46, false)],
        );
        e.bypass(false);
        e.decision(47, false);
        // coded_block_pattern 0: luma bins (inc 1, 1, 3, 3 next to a skipped left macroblock),
        // chroma bin 0.
        bins(
            &mut e,
            &[
                (74, false),
                (74, false),
                (76, false),
                (76, false),
                (77, false),
            ],
        );
        e.terminate(true);
        let bytes = e.finish();
        let mut cur = frame(2, 1);
        let refs = [rp(0, &r0)];
        run_cabac(&mut cur, SliceType::P, &refs, BitReader::new(&bytes)).unwrap();
        assert!(cur.mbs[0].skip && !cur.mbs[1].skip);
        assert_eq!(cur.mbs[1].mv, [[4, 0]; 16]);
        assert_eq!(cur.mbs[1].mvd, [[4, 0]; 16]);
        assert_eq!(cur.mbs[1].cbp, 0);
        let st = cur.stride[0];
        assert_eq!(cur.planes[0][5 * st + 19], r0.planes[0][5 * st + 20]);
        assert_eq!(cur.planes[0][5 * st + 3], r0.planes[0][5 * st + 3]);
    }

    #[test]
    fn cabac_alignment_bits_must_be_one() {
        let bytes = [0u8; 8];
        let mut r = BitReader::new(&bytes);
        r.u(3).unwrap();
        let mut cur = frame(1, 1);
        let err = run_cabac(&mut cur, SliceType::I, &[], r).unwrap_err();
        assert_eq!(err, Error::InvalidData("cabac_alignment_one_bit"));
    }

    #[test]
    fn cabac_end_of_slice_zero_at_the_last_macroblock_is_an_error() {
        let mut e = Encoder::new(26, None);
        i16_dc_mb(&mut e, 3, 88);
        e.terminate(false);
        e.terminate(true);
        let bytes = e.finish();
        let mut cur = frame(1, 1);
        let err = run_cabac(&mut cur, SliceType::I, &[], BitReader::new(&bytes)).unwrap_err();
        assert_eq!(err, Error::InvalidData("macroblock address"));
    }

    #[test]
    fn cabac_truncated_and_garbage_data_is_an_error() {
        let mut e = Encoder::new(26, None);
        e.decision(3, true);
        e.terminate(true);
        e.pcm(&[9; 384]);
        e.terminate(true);
        let bytes = e.finish();
        let mut cur = frame(1, 1);
        run_cabac(&mut cur, SliceType::I, &[], BitReader::new(&bytes)).unwrap();
        let mut cur = frame(1, 1);
        let cut = bytes.get(..bytes.len() / 2).unwrap();
        assert!(run_cabac(&mut cur, SliceType::I, &[], BitReader::new(cut)).is_err());
        let r0 = ramp(1, 1);
        for ty in [SliceType::I, SliceType::P] {
            let mut cur = frame(1, 1);
            let _ = run_cabac(&mut cur, ty, &[rp(0, &r0)], BitReader::new(&[0xFF; 64]));
        }
    }
}
