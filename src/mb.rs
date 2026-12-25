//! slice_data() (7.3.4) and macroblock_layer() (7.3.5) of CAVLC and CABAC I, P and B slices
//! (the two entropy decoders sit behind [`Ent`]; the macroblock flow exists once): mb_skip_run
//! or mb_skip_flag with P_Skip and B_Skip (8.4.1.1, 8.4.1.2), mb_type (Tables 7-11, 7-13, 7-14),
//! I_PCM samples, mb_pred() intra modes (7.3.5.1) with the Intra4x4PredMode prediction of 8.3.1.1
//! and Intra8x8PredMode of 8.3.2.1, transform_size_8x8_flag (7.3.5),
//! mb_pred() / sub_mb_pred() motion of P and B macroblocks (ref_idx_lX te(v), mvd_lX, mv = mvp +
//! mvd with [`mvpred`], direct prediction, then [`mc::predict_bi`]), intra_chroma_pred_mode,
//! coded_block_pattern me(v) (9.1.2, Table 9-4),
//! mb_qp_delta (7.4.5, 7-37), residual() (7.3.5.3) with nC of 9.2.1, and the reconstruction of
//! each macroblock into the frame.
//!
//! Reconstruction order inside a macroblock: luma, then Cb, then Cr. Intra_4x4 goes block by
//! block in luma4x4BlkIdx order: predict ([`intra::pred_4x4`]) then add the residual of that
//! block, because the next block predicts from it; Intra_8x8 does the same per 8x8 block
//! ([`intra::pred_8x8`]). Intra_16x16 predicts the whole 16x16 first,
//! then adds the 16 residual blocks; chroma likewise per component (8x8 prediction, then 4
//! blocks). The deblocking filter runs later on the whole picture, so prediction always reads
//! unfiltered samples.
//!
//! [`intra::pred_4x4`]: crate::intra::pred_4x4
//! [`intra::pred_8x8`]: crate::intra::pred_8x8

use crate::bits::BitReader;
use crate::cabac::Cabac;
use crate::cabac_mb::{self, Block, Nb};
use crate::cavlc;
use crate::error::{Error, Result};
use crate::frame::{BLK_XY, Frame, MbInfo, MbKind, RefPic, blk_at};
use crate::intra::{self, Neighbours};
use crate::mbaff::{self, FieldSlice};
use crate::mc;
use crate::mvpred;
use crate::ps::Pps;
use crate::slice::{SliceHeader, SliceType};
use crate::transform::{self, LevelScale, LevelScale8, ListScale, ListScale8};
use crate::weight;
use std::sync::atomic::{AtomicBool, Ordering};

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
    /// LevelScale8x8 of the picture's scaling matrix (8.5.9): `[0]` for Intra_8x8, `[1]` for
    /// inter macroblocks with transform_size_8x8_flag.
    pub scale8: &'a LevelScale8,
    /// RefPicList0 of a P or B slice after modification (8.2.4), exactly
    /// `num_ref_idx_active[0]` entries; empty for an I slice. None is "no reference picture" or
    /// a "non-existing" frame (8.2.5.2): a macroblock that uses it is [`Error::InvalidData`].
    pub refs: &'a [Option<RefPic<'a>>],
    /// RefPicList1 of a B slice after modification, exactly `num_ref_idx_active[1]` entries
    /// (None as in `refs`); empty for I and P slices. `refs_l1[0]` is colPic of direct
    /// prediction (8.4.1.2.1).
    pub refs_l1: &'a [Option<RefPic<'a>>],
    /// PicOrderCnt(CurrPic) as decoded (before an mmco5 reset of the current picture): the
    /// currPicOrField of DiffPicOrderCnt in temporal direct (8-201) and implicit weights (8.4.3).
    pub poc: i32,
    /// direct_8x8_inference_flag of the SPS (8.4.1.2.1).
    pub direct_8x8_inference: bool,
}

/// Decodes slice_data() of one I, P or B slice into `f`, starting at `r` (just after the slice
/// header), and writes each macroblock's [`MbInfo`](crate::frame::MbInfo).
///
/// Starts at CurrMbAddr = `first_mb_in_slice` and stops when `more_rbsp_data()` is false after
/// a macroblock or after a non-zero mb_skip_run (7.3.4); a CABAC slice (`pps.cabac`) stops
/// after end_of_slice_flag 1 and needs cabac_alignment_one_bits first. Errors:
/// [`Error::InvalidData`] for a macroblock address past the picture (including an mb_skip_run
/// running past it), a macroblock that is already decoded (overlapping slices), any syntax
/// value out of range (mb_type > 25 in I, > 30 in P or > 48 in B slices, sub_mb_type > 3 (B: 12),
/// ref_idx_lX above num_ref_idx_active - 1 or naming no picture, coded_block_pattern > 47,
/// mb_qp_delta out of the range -26..=25, intra mode needing unavailable samples), truncated
/// data; whatever [`crate::cavlc`] and [`crate::intra`] return. `cancel` is read before every
/// macroblock ([`Error::Cancelled`]).
pub(crate) fn decode_slice<const MBAFF: bool>(
    r: &mut BitReader<'_>,
    s: &SliceCtx<'_>,
    f: &mut Frame,
    cancel: &AtomicBool,
) -> Result<()> {
    let mut qp = slice_qp(s)?;
    if s.pps.cabac {
        return decode_slice_cabac::<MBAFF>(r, s, f, qp, cancel);
    }
    let mut addr = s.header.first_mb_in_slice as usize;
    let stop = r.stop_bit().unwrap_or(0);
    let inter = s.header.slice_type != SliceType::I;
    let mut res = Residual::default();
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        if inter {
            // mb_skip_run (7.3.4): that many P_Skip or B_Skip macroblocks, then more data or
            // the end.
            let run = r.ue()? as usize;
            let end = addr
                .checked_add(run)
                .filter(|&e| e <= f.mbs.len())
                .ok_or(Error::InvalidData("mb_skip_run"))?;
            while addr < end {
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error::Cancelled);
                }
                skip_mb::<MBAFF>(s, f, addr, qp)?;
                addr += 1;
            }
            if run > 0 && r.pos() >= stop {
                return Ok(());
            }
        }
        macroblock::<MBAFF>(&mut Ent::Vlc(&mut *r), s, f, addr, &mut qp, &mut res)?;
        // `macroblock` checked addr < the number of macroblocks.
        addr += 1;
        if r.pos() >= stop {
            return Ok(());
        }
    }
}

/// SliceQPY of the slice.
fn slice_qp(s: &SliceCtx<'_>) -> Result<u8> {
    u8::try_from(s.header.slice_qp)
        .ok()
        .filter(|&q| q <= 51)
        .ok_or(Error::InvalidData("slice QP"))
}

/// slice_data() (7.3.4) of a slice of an MBAFF frame (`f.mbaff`): macroblock pairs, the
/// top macroblock first. CurrMbAddr is twice the pair, plus 1 for the bottom macroblock, while
/// `f.mbs` keeps the raster of the frame. `s` is the slice as a frame macroblock sees it, and
/// `field_poc` holds the order counts of the two fields of the frame. Errors as
/// [`decode_slice`].
pub(crate) fn decode_slice_mbaff(
    r: &mut BitReader<'_>,
    s: &SliceCtx<'_>,
    field_poc: [i32; 2],
    f: &mut Frame,
    cancel: &AtomicBool,
) -> Result<()> {
    let mut qp = slice_qp(s)?;
    let views = [false, true].map(|bottom| FieldSlice::new(s, field_poc, bottom));
    let [top, bottom] = &views;
    let fields = [top.ctx(s), bottom.ctx(s)];
    if s.pps.cabac {
        return decode_slice_mbaff_cabac(r, s, &fields, f, qp, cancel);
    }
    let width = f.width_mbs.max(1);
    // The column and row of the macroblock at CurrMbAddr `addr`, and its place in `f.mbs`.
    let pos = |addr: usize| pair_pos(width, addr);
    let raster = |addr: usize| {
        let (x, y) = pos(addr);
        y * width + x
    };
    let mut addr = (s.header.first_mb_in_slice as usize).saturating_mul(2);
    let stop = r.stop_bit().unwrap_or(0);
    let inter = s.header.slice_type != SliceType::I;
    let mut res = Residual::default();
    // mb_field_decoding_flag of the current pair.
    let mut field = false;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        if inter {
            let run = r.ue()? as usize;
            let end = addr
                .checked_add(run)
                .filter(|&e| e <= f.mbs.len())
                .ok_or(Error::InvalidData("mb_skip_run"))?;
            while addr < end {
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error::Cancelled);
                }
                if addr.is_multiple_of(2) {
                    // 7.4.4: a skipped top macroblock before a coded one takes the flag that
                    // comes before the latter; a skipped pair infers it from its neighbours.
                    field = if addr + 1 == end && r.pos() < stop {
                        r.clone().flag()?
                    } else {
                        mbaff::inferred_field(f, pos(addr), s.slice_num)
                    };
                }
                let c = view(s, &fields, field, addr);
                skip_mb::<true>(c, f, raster(addr), qp)?;
                addr += 1;
            }
            if run > 0 && r.pos() >= stop {
                break;
            }
            // mb_field_decoding_flag of a coded bottom macroblock after a skipped top one.
            if run > 0 && addr % 2 == 1 {
                field = r.flag()?;
            }
        }
        if addr.is_multiple_of(2) {
            field = r.flag()?;
        }
        let c = view(s, &fields, field, addr);
        macroblock::<true>(
            &mut Ent::Vlc(&mut *r),
            c,
            f,
            raster(addr),
            &mut qp,
            &mut res,
        )?;
        addr += 1;
        if r.pos() >= stop {
            break;
        }
    }
    // A slice is a whole number of pairs (3.153).
    if !addr.is_multiple_of(2) {
        return Err(Error::InvalidData("slice ends inside a macroblock pair"));
    }
    Ok(())
}

/// The column and row of the macroblock at CurrMbAddr `addr` of an MBAFF frame of `width`
/// macroblocks.
fn pair_pos(width: usize, addr: usize) -> (usize, usize) {
    let (pair, b) = (addr / 2, addr % 2);
    (pair % width, 2 * (pair / width) + b)
}

/// [`decode_slice_mbaff`] of a CABAC slice. A skipped top macroblock is decoded after the
/// mb_skip_flag of the bottom one and the field flag that may follow it (7.3.4, 7.4.4).
fn decode_slice_mbaff_cabac<'a>(
    r: &mut BitReader<'_>,
    s: &SliceCtx<'a>,
    fields: &[SliceCtx<'a>; 2],
    f: &mut Frame,
    mut qp: u8,
    cancel: &AtomicBool,
) -> Result<()> {
    let mut c = cabac_start(r, s)?;
    let ty = s.header.slice_type;
    let slice = s.slice_num;
    let width = f.width_mbs.max(1);
    let raster = |addr: usize| {
        let (x, y) = pair_pos(width, addr);
        y * width + x
    };
    let mut addr = (s.header.first_mb_in_slice as usize).saturating_mul(2);
    let mut prev_dqp = false;
    let mut res = Residual::default();
    // mb_field_decoding_flag of the current pair, and whether its top macroblock was skipped.
    let (mut field, mut top_skipped) = (false, false);
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let top = addr.is_multiple_of(2);
        let (x, y) = pair_pos(width, addr);
        if top {
            // Until the flag is read, the contexts take the inferred one (9.3.3.1.1.1).
            field = mbaff::inferred_field(f, (x, y), slice);
        }
        let skipped = ty != SliceType::I && {
            let at = |xn, yn| {
                mbaff::locate(f, (x, y), field, slice, (xn, yn), (16, 16)).map(|(m, ..)| m)
            };
            let nb = Nb {
                a: at(-1, 0),
                b: at(0, -1),
            };
            if ty == SliceType::B {
                cabac_mb::mb_skip_flag_b(&mut c, nb)?
            } else {
                cabac_mb::mb_skip_flag(&mut c, nb)?
            }
        };
        if !skipped && (top || top_skipped) {
            let inc = mbaff::field_flag_inc(f, (x, y - y % 2), slice);
            field = cabac_mb::mb_field_decoding_flag(&mut c, inc)?;
        }
        if skipped {
            prev_dqp = false;
        }
        if top {
            top_skipped = skipped;
        } else if top_skipped {
            let top_addr = addr - 1;
            let v = view(s, fields, field, top_addr);
            skip_mb::<true>(v, f, raster(top_addr), qp)?;
        }
        if !skipped {
            c.field = field;
            let v = view(s, fields, field, addr);
            let mut e = Ent::Cabac(&mut c, &mut prev_dqp);
            macroblock::<true>(&mut e, v, f, raster(addr), &mut qp, &mut res)?;
        } else if !top {
            skip_mb::<true>(view(s, fields, field, addr), f, raster(addr), qp)?;
        }
        // end_of_slice_flag follows the bottom macroblock only.
        if !top && cabac_mb::end_of_slice_flag(&mut c)? {
            return Ok(());
        }
        addr += 1;
    }
}

/// The slice as the macroblock at CurrMbAddr `addr` sees it: `frame`, or in a field pair the
/// context of its parity.
fn view<'c, 'a>(
    frame: &'c SliceCtx<'a>,
    [top, bottom]: &'c [SliceCtx<'a>; 2],
    field: bool,
    addr: usize,
) -> &'c SliceCtx<'a> {
    match (field, addr % 2) {
        (false, _) => frame,
        (true, 0) => top,
        (true, _) => bottom,
    }
}

/// slice_data() (7.3.4) of a CABAC slice: cabac_alignment_one_bits, then per macroblock
/// mb_skip_flag (P) or macroblock_layer(), then end_of_slice_flag.
fn decode_slice_cabac<const MBAFF: bool>(
    r: &mut BitReader<'_>,
    s: &SliceCtx<'_>,
    f: &mut Frame,
    mut qp: u8,
    cancel: &AtomicBool,
) -> Result<()> {
    let mut c = cabac_start(r, s)?;
    let ty = s.header.slice_type;
    c.field = s.header.field_pic;
    let mut prev_dqp = false;
    let mut addr = s.header.first_mb_in_slice as usize;
    let mut res = Residual::default();
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let pos = mb_pos(f, addr)?;
        let skipped = ty != SliceType::I && {
            let nb = left_up::<MBAFF>(f, pos, s.slice_num);
            if ty == SliceType::B {
                cabac_mb::mb_skip_flag_b(&mut c, nb)?
            } else {
                cabac_mb::mb_skip_flag(&mut c, nb)?
            }
        };
        if skipped {
            skip_mb::<MBAFF>(s, f, addr, qp)?;
            prev_dqp = false;
        } else {
            let mut e = Ent::Cabac(&mut c, &mut prev_dqp);
            macroblock::<MBAFF>(&mut e, s, f, addr, &mut qp, &mut res)?;
        }
        if cabac_mb::end_of_slice_flag(&mut c)? {
            return Ok(());
        }
        addr += 1;
    }
}

/// cabac_alignment_one_bits, then the engine of the slice (9.3.1).
fn cabac_start<'a>(r: &mut BitReader<'a>, s: &SliceCtx<'_>) -> Result<Cabac<'a>> {
    while !r.pos().is_multiple_of(8) {
        if !r.flag()? {
            return Err(Error::InvalidData("cabac_alignment_one_bit"));
        }
    }
    let init_idc = (s.header.slice_type != SliceType::I).then_some(s.header.cabac_init_idc);
    Cabac::new(r.clone(), s.header.slice_qp, init_idc)
}

/// The entropy decoder of a slice. Cabac also carries "the previous macroblock's mb_qp_delta
/// was not 0" (9.3.3.1.1.5).
enum Ent<'r, 'a> {
    Vlc(&'r mut BitReader<'a>),
    Cabac(&'r mut Cabac<'a>, &'r mut bool),
}

impl Ent<'_, '_> {
    /// mb_type in the numbering of Tables 7-11, 7-13 and 7-14 (P: 5.. is intra, B: 23..).
    fn mb_type(&mut self, ty: SliceType, nb: Nb<'_>) -> Result<u32> {
        match (self, ty) {
            (Self::Vlc(r), SliceType::I) => r.ue_max(25, "mb_type"),
            (Self::Vlc(r), SliceType::P) => r.ue_max(30, "mb_type"),
            (Self::Vlc(r), SliceType::B) => r.ue_max(48, "mb_type"),
            (Self::Cabac(c, _), SliceType::I) => cabac_mb::mb_type_i(c, nb),
            (Self::Cabac(c, _), SliceType::P) => cabac_mb::mb_type_p(c),
            (Self::Cabac(c, _), SliceType::B) => cabac_mb::mb_type_b(c, nb),
        }
    }

    /// sub_mb_type of a P (Table 7-17) or, with `b`, B (Table 7-18) macroblock.
    fn sub_mb_type(&mut self, b: bool) -> Result<u32> {
        match self {
            Self::Vlc(r) => r.ue_max(if b { 12 } else { 3 }, "sub_mb_type"),
            Self::Cabac(c, _) if b => cabac_mb::sub_mb_type_b(c),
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

    /// ref_idx_lX (te(v) / CABAC) of list `list` when `num_ref_idx_active[list] > 1`, else 0,
    /// of the partition at `at` inside the macroblock whose record so far is `cur`; the
    /// picture must exist.
    fn ref_idx(
        &mut self,
        s: &SliceCtx<'_>,
        nb: Nb<'_>,
        cur: &MbInfo,
        at: (usize, usize),
        list: usize,
    ) -> Result<i8> {
        let n = s.header.num_ref_idx_active.get(list).copied().unwrap_or(0);
        let what = ref_idx_name(list);
        let idx = match self {
            Self::Vlc(r) => match n {
                0 | 1 => 0,
                2 => u32::from(!r.flag()?),
                _ => r.ue_max(n - 1, what)?,
            },
            Self::Cabac(c, _) if n > 1 => {
                let read = if list == 0 {
                    cabac_mb::ref_idx_l0
                } else {
                    cabac_mb::ref_idx_l1
                };
                read(c, nb, cur, at, n - 1)?
            }
            Self::Cabac(..) => 0,
        };
        let idx = i8::try_from(idx).map_err(|_| Error::InvalidData(what))?;
        ref_pic(s, list, idx)?;
        Ok(idx)
    }

    /// mvd_lX component `comp` of the partition at `at`.
    fn mvd(
        &mut self,
        nb: Nb<'_>,
        cur: &MbInfo,
        at: (usize, usize),
        comp: usize,
        list: usize,
    ) -> Result<i32> {
        let what = if list == 0 { "mvd_l0" } else { "mvd_l1" };
        match self {
            Self::Vlc(r) => r.se_range(-32768, 32767, what),
            Self::Cabac(c, _) => {
                let read = if list == 0 {
                    cabac_mb::mvd_l0
                } else {
                    cabac_mb::mvd_l1
                };
                read(c, nb, cur, at, comp)
            }
        }
    }

    /// transform_size_8x8_flag (7.4.5).
    fn transform_8x8(&mut self, nb: Nb<'_>) -> Result<bool> {
        match self {
            Self::Vlc(r) => r.flag(),
            Self::Cabac(c, _) => cabac_mb::transform_size_8x8_flag(c, nb),
        }
    }

    /// residual() of a macroblock of `kind` into `res`; `nb` holds the left and upper
    /// macroblocks when available, `t8` is transform_size_8x8_flag.
    fn residual<const MBAFF: bool>(
        &mut self,
        i16: bool,
        kind: MbKind,
        cbp: (u8, u8),
        nb: Nb<'_>,
        t8: bool,
        res: &mut Residual,
    ) -> Result<()> {
        match self {
            Self::Vlc(r) => read_residual::<MBAFF>(r, i16, cbp, nb, t8, res),
            Self::Cabac(c, _) => read_residual_cabac(c, i16, kind, cbp, nb, t8, res),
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
    /// I_NxN with Intra4x4PredMode by luma4x4BlkIdx; with transform_size_8x8_flag (Intra_8x8)
    /// every entry holds Intra8x8PredMode[luma4x4BlkIdx / 4].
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
    /// In an MBAFF frame `nb.a` is the upper half of the left column and this the lower half.
    left_lower: bool,
    /// [`mbaff::Intra::corner`].
    corner: bool,
    luma: Luma,
    /// transform_size_8x8_flag.
    t8: bool,
    chroma_mode: u8,
    cbp_c: u8,
    /// A field macroblock: its coefficient levels are in field scan order (Tables 8-13, 8-14).
    field: bool,
}

/// The levels of one macroblock, in scan order, and the TotalCoeff of each block. One per
/// slice: only `tc` and `cbf` are reset per macroblock, so the levels of a block that was not
/// parsed are those of an earlier macroblock and must not be read (its `tc` is 0).
struct Residual {
    luma_dc: [i32; 16],
    /// By luma4x4BlkIdx; for Intra_16x16 the AC levels sit at 1..16.
    luma: [[i32; 16]; 16],
    /// By luma8x8BlkIdx, in 8x8 scan order; used with transform_size_8x8_flag.
    luma8: [[i32; 64]; 4],
    chroma_dc: [[i32; 4]; 2],
    /// By component then chroma4x4BlkIdx, AC levels at 1..16.
    chroma_ac: [[[i32; 16]; 4]; 2],
    /// `MbInfo::total_coeff`.
    tc: [u8; 24],
    /// `MbInfo::cbf` (CABAC only).
    cbf: u32,
}

// Not derived: arrays of 64 have no Default.
impl Default for Residual {
    fn default() -> Self {
        Self {
            luma_dc: [0; 16],
            luma: [[0; 16]; 16],
            luma8: [[0; 64]; 4],
            chroma_dc: [[0; 4]; 2],
            chroma_ac: [[[0; 16]; 4]; 2],
            tc: [0; 24],
            cbf: 0,
        }
    }
}

/// One macroblock_layer() (7.3.5) at `addr`: parse, reconstruct, record.
fn macroblock<const MBAFF: bool>(
    e: &mut Ent<'_, '_>,
    s: &SliceCtx<'_>,
    f: &mut Frame,
    addr: usize,
    qp: &mut u8,
    res: &mut Residual,
) -> Result<()> {
    let (mb_x, mb_y) = mb_pos(f, addr)?;
    let ty = s.header.slice_type;
    let slice = s.slice_num;
    let field = s.header.field_pic;
    let left = MBAFF.then(|| mbaff::left_column(f, (mb_x, mb_y), field, slice));
    let cnb = neighbours::<MBAFF>(f, left.as_ref(), (mb_x, mb_y), field, slice);
    let raw = e.mb_type(ty, cnb)?;
    // Tables 7-13 and 7-14: the inter types come first (P 0..=4, B 0..=22), then the intra
    // types of Table 7-11.
    let intra_base = match ty {
        SliceType::I => 0,
        SliceType::P => 5,
        SliceType::B => 23,
    };
    let Some(mb_type) = raw.checked_sub(intra_base) else {
        return inter_mb::<MBAFF>(e, s, f, (addr, (mb_x, mb_y)), raw, qp, res);
    };
    if mb_type == 25 {
        return pcm(e, s, f, addr, (mb_x, mb_y));
    }
    // 8.3.1.2, 8.3.3, 8.3.4: with constrained_intra_pred an Inter neighbour is not available
    // for intra prediction, and (8.3.1.1) sets dcPredModePredictedFlag. nC (a, b) is not
    // affected.
    let cip = s.pps.constrained_intra_pred;
    let i16 = mb_type != 0;
    // 7.3.5: for I_NxN the flag comes before mb_pred().
    let t8 = !i16 && s.pps.transform_8x8_mode && e.transform_8x8(cnb)?;
    // In an MBAFF frame the left column has a mode per row of blocks and a flag per half.
    let (ia, ib, nb, left_lower, corner, rows) = if MBAFF {
        let n = mbaff::intra(f, (mb_x, mb_y), field, slice, cip);
        let rows = std::array::from_fn(|i| {
            let l = n.left.get(i).copied().flatten();
            l.and_then(|l| mbaff_left_mode(l, i, field, t8))
        });
        (None, n.above, n.nb, n.left_lower, n.corner, rows)
    } else {
        let ia = cnb.a.filter(|m| usable(cip, m));
        let ib = cnb.b.filter(|m| usable(cip, m));
        let nb = Neighbours {
            a: ia.is_some(),
            b: ib.is_some(),
            c: f.avail::<MBAFF>(mb_x, mb_y, 1, -1, slice)
                .is_some_and(|m| usable(cip, m)),
            d: f.avail::<MBAFF>(mb_x, mb_y, -1, -1, slice)
                .is_some_and(|m| usable(cip, m)),
        };
        (ia, ib, nb, nb.a, nb.a, [None; 4])
    };
    let mut modes = [0u8; 16];
    if !i16 {
        // One mode per 4x4 block, or per 8x8 block (8.3.2.1), stored in all four of its
        // entries. The neighbour reads below then serve both: at x = -1 and y = -1 they land on
        // 4x4 blocks 4 * luma8x8BlkIdxN + 1 and + 2 (8-72).
        let n = if t8 { 4 } else { 1 };
        for (blk, &(bx, by)) in BLK_XY.iter().enumerate().step_by(n) {
            let left = match bx.checked_sub(1) {
                Some(x) => modes.get(blk_at(x, by)).copied(),
                None if MBAFF => rows.get(by / 4).copied().flatten(),
                None => neighbour_mode(ia, 15, by),
            };
            let above = match by.checked_sub(1) {
                Some(y) => modes.get(blk_at(bx, y)).copied(),
                None => neighbour_mode(ib, bx, 15),
            };
            // 8.3.1.1: dcPredModePredictedFlag when a neighbour is unavailable.
            let pred = left.zip(above).map_or(2, |(l, u)| l.min(u));
            let mode = e.intra_mode(pred)?;
            if let Some(m) = modes.get_mut(blk..blk + n) {
                m.fill(mode);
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
    e.residual::<MBAFF>(i16, kind, (cbp_l, cbp_c), cnb, t8, res)?;
    let qp_c = chroma_qps(s, *qp);
    let m = Mb {
        x: mb_x,
        y: mb_y,
        qp: *qp,
        qp_c,
        nb,
        left_lower,
        corner,
        luma: if i16 {
            Luma::I16((t % 4) as u8)
        } else {
            Luma::Nxn(modes)
        },
        t8,
        chroma_mode,
        cbp_c,
        field: s.header.field_pic,
    };
    reconstruct::<MBAFF>(f, s.scale, s.scale8, &m, res)?;
    let info = MbInfo {
        transform_8x8: t8,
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

/// The macroblocks nC and the CABAC contexts read: [`left_up`], or in an MBAFF frame the
/// stand-in `left` of [`mbaff::left_column`] and mbAddrB of Table 6-4.
fn neighbours<'a, const MBAFF: bool>(
    f: &'a Frame,
    left: Option<&'a Option<MbInfo>>,
    pos: (usize, usize),
    field: bool,
    slice: u32,
) -> Nb<'a> {
    if !MBAFF {
        return left_up::<MBAFF>(f, pos, slice);
    }
    Nb {
        a: left.and_then(Option::as_ref),
        b: mbaff::locate(f, pos, field, slice, (0, -1), (16, 16)).map(|(m, ..)| m),
    }
}

/// The fields of an [`MbInfo`] that every macroblock kind sets.
fn mb_info(s: &SliceCtx<'_>, kind: MbKind, qp_y: u8, qp_c: [u8; 2]) -> MbInfo {
    let rest = MbInfo {
        kind,
        ..MbInfo::default()
    };
    with_slice(s, rest, qp_y, qp_c)
}

/// `rest` with the slice, QP and deblocking fields of [`mb_info`] filled in.
fn with_slice(s: &SliceCtx<'_>, rest: MbInfo, qp_y: u8, qp_c: [u8; 2]) -> MbInfo {
    let offset = |div2: i32| i8::try_from(div2.saturating_mul(2)).unwrap_or(0);
    MbInfo {
        slice: s.slice_num,
        qp_y,
        qp_c,
        filter_idc: s.header.disable_deblocking_filter_idc,
        filter_offset_a: offset(s.header.slice_alpha_c0_offset_div2),
        filter_offset_b: offset(s.header.slice_beta_offset_div2),
        field: s.header.field_pic,
        ..rest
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

/// mbAddrA and mbAddrB of the macroblock at `(x, y)` of slice `slice`, borrowed from `f`.
fn left_up<const MBAFF: bool>(f: &Frame, (x, y): (usize, usize), slice: u32) -> Nb<'_> {
    Nb {
        a: f.avail::<MBAFF>(x, y, -1, 0, slice),
        b: f.avail::<MBAFF>(x, y, 0, -1, slice),
    }
}

/// Whether the neighbour `m` may be used for intra prediction: any decoded macroblock, or with
/// constrained_intra_pred_flag only an intra one.
pub(crate) fn usable(constrained_intra_pred: bool, m: &MbInfo) -> bool {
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

/// The name of the ref_idx syntax element of list `list`, for errors.
fn ref_idx_name(list: usize) -> &'static str {
    if list == 0 {
        "ref_idx_l0"
    } else {
        "ref_idx_l1"
    }
}

/// RefPicList`list`[`idx`], or [`Error::InvalidData`] when there is no such entry or it is "no
/// reference picture" / a "non-existing" frame.
fn ref_pic<'a>(s: &SliceCtx<'a>, list: usize, idx: i8) -> Result<RefPic<'a>> {
    let refs = if list == 0 { s.refs } else { s.refs_l1 };
    usize::try_from(idx)
        .ok()
        .and_then(|i| refs.get(i))
        .copied()
        .flatten()
        .ok_or(Error::InvalidData(ref_idx_name(list)))
}

/// A skipped macroblock of a P or B slice.
fn skip_mb<const MBAFF: bool>(s: &SliceCtx<'_>, f: &mut Frame, addr: usize, qp: u8) -> Result<()> {
    if s.header.slice_type == SliceType::B {
        b_skip_mb::<MBAFF>(s, f, addr, qp)
    } else {
        p_skip_mb::<MBAFF>(s, f, addr, qp)
    }
}

/// A P_Skip macroblock (8.4.1.1) at `addr`: refIdxL0 0, the predicted vector, no residual,
/// QPY = QPY,PRED.
fn p_skip_mb<const MBAFF: bool>(
    s: &SliceCtx<'_>,
    f: &mut Frame,
    addr: usize,
    qp: u8,
) -> Result<()> {
    let (mb_x, mb_y) = mb_pos(f, addr)?;
    let rp = ref_pic(s, 0, 0)?;
    let mv = mvpred::p_skip::<MBAFF>(f, (mb_x, mb_y), s.header.field_pic, s.slice_num);
    let at = (16 * mb_x, 16 * sample_row(s, f, mb_y));
    let src = [Some((rp.frame, mv)), None];
    let wt = weight::weights(s, [0, -1]);
    let parity = (s.header.parity(), [rp.id & 3, 0]);
    mc::predict_bi(f, at, (16, 16), src, wt.as_ref(), parity);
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

/// A B_Skip macroblock (8.4.1.2) at `addr`: the four quadrants in direct mode, no residual,
/// QPY = QPY,PRED.
fn b_skip_mb<const MBAFF: bool>(
    s: &SliceCtx<'_>,
    f: &mut Frame,
    addr: usize,
    qp: u8,
) -> Result<()> {
    let pos = mb_pos(f, addr)?;
    // The four B_Direct_8x8 quadrants of `sub_parts(.., true, [0; 4])`, without zeroing the 16
    // slots of a `Parts`.
    let parts = [(0, 0), (8, 0), (0, 8), (8, 8)].map(|(x, y)| Part {
        rect: (x, y, 8, 8),
        mb: (x, y, 8, 8),
        first: true,
        ..Part::default()
    });
    let mut cur = MbInfo {
        kind: MbKind::Inter,
        ref_idx: [-1; 4],
        skip: true,
        direct: 0xF,
        direct_mb: true,
        field: s.header.field_pic,
        ..MbInfo::default()
    };
    derive::<MBAFF>(s, f, &mut cur, pos, &parts)?;
    let info = with_slice(s, cur, qp, chroma_qps(s, qp));
    if let Some(slot) = f.mbs.get_mut(addr) {
        *slot = info;
    }
    Ok(())
}

/// A rectangle `(x, y, w, h)` of luma samples inside a macroblock.
type Rect = (usize, usize, usize, usize);

/// One motion partition of an inter macroblock: a macroblock partition, a sub-macroblock
/// partition, or (in direct mode) a whole 8x8 sub-macroblock.
#[derive(Clone, Copy, Default)]
struct Part {
    rect: Rect,
    /// The macroblock partition `rect` belongs to (the 8x8 quadrant for sub-macroblocks).
    mb: Rect,
    /// Table 7-14 / 7-18 prediction mode as a list mask: bit X is set when list X is used; 0 is
    /// direct (8.4.1.2).
    mode: u8,
    /// The first partition of its macroblock partition: the one that carries ref_idx_lX.
    first: bool,
    /// mvd_l0 and mvd_l1 as read.
    mvd: [[i32; 2]; 2],
}

/// The partitions of a macroblock in mbPartIdx, then subMbPartIdx order (at most 16).
#[derive(Default)]
struct Parts {
    all: [Part; 16],
    n: usize,
}

impl Parts {
    fn push(&mut self, p: Part) {
        if let Some(slot) = self.all.get_mut(self.n) {
            *slot = p;
            self.n += 1;
        }
    }

    fn as_slice(&self) -> &[Part] {
        self.all.get(..self.n).unwrap_or_default()
    }

    fn as_mut_slice(&mut self) -> &mut [Part] {
        let n = self.n;
        self.all.get_mut(..n).unwrap_or_default()
    }
}

/// predMode masks of the two partitions of mb_type 4..=21 of Table 7-14 by `(mb_type - 4) / 2`.
const B_MODES: [(u8, u8); 9] = [
    (1, 1),
    (2, 2),
    (1, 2),
    (2, 1),
    (1, 3),
    (2, 3),
    (3, 1),
    (3, 2),
    (3, 3),
];

/// predMode mask and SubMbPartWidth x SubMbPartHeight of sub_mb_type `t` of a P (Table 7-17)
/// or, with `b`, B (Table 7-18) macroblock; B_Direct_8x8 is mask 0 and reported as 8x8.
fn sub_shape(b: bool, t: u32) -> (u8, usize, usize) {
    if !b {
        return match t {
            0 => (1, 8, 8),
            1 => (1, 8, 4),
            2 => (1, 4, 8),
            _ => (1, 4, 4),
        };
    }
    match t {
        0 => (0, 8, 8),
        1 => (1, 8, 8),
        2 => (2, 8, 8),
        3 => (3, 8, 8),
        4 => (1, 8, 4),
        5 => (1, 4, 8),
        6 => (2, 8, 4),
        7 => (2, 4, 8),
        8 => (3, 8, 4),
        9 => (3, 4, 8),
        10 => (1, 4, 4),
        11 => (2, 4, 4),
        _ => (3, 4, 4),
    }
}

/// Appends the partitions of the four sub-macroblocks of types `sub` (6.4.2.2).
fn sub_parts(parts: &mut Parts, b: bool, sub: [u32; 4]) {
    for (q, &t) in sub.iter().enumerate() {
        let (mode, w, h) = sub_shape(b, t);
        let mb = (8 * (q % 2), 8 * (q / 2), 8, 8);
        for i in 0..64 / (w * h) {
            // InverseRasterScan(subMbPartIdx, w, h, 8, ..).
            let x = mb.0 + (i * w) % 8;
            let y = mb.1 + (i * w / 8) * h;
            parts.push(Part {
                rect: (x, y, w, h),
                mb,
                mode,
                first: i == 0,
                ..Part::default()
            });
        }
    }
}

/// The 8x8 quadrant (luma4x4BlkIdx / 4) holding the upper-left sample of `rect`.
fn quad((x, y, ..): Rect) -> usize {
    2 * (y / 8) + x / 8
}

/// Whether the 4x4 block at `(bx, by)` lies inside `rect`.
fn in_rect((x, y, w, h): Rect, (bx, by): (usize, usize)) -> bool {
    (x..x + w).contains(&bx) && (y..y + h).contains(&by)
}

/// Bit b is set when the 4x4 block b (luma4x4BlkIdx) lies inside `rect`, whose sides are on
/// multiples of 4: [`in_rect`] for all 16 blocks at once.
fn rect_blocks((x, y, w, h): Rect) -> u16 {
    // The blocks of the first n columns, and of the first n rows, of 4x4 blocks.
    const COLS: [u16; 5] = [0, 0x0505, 0x0F0F, 0x5F5F, 0xFFFF];
    const ROWS: [u16; 5] = [0, 0x0033, 0x00FF, 0x33FF, 0xFFFF];
    let first = |of: &[u16; 5], end: usize| of.get(end / 4).copied().unwrap_or(0);
    first(&COLS, x + w) & !first(&COLS, x) & first(&ROWS, y + h) & !first(&ROWS, y)
}

/// The per-list fields of an [`MbInfo`]: list 0 is the old fields, list 1 the `_l1` ones.
struct Lx<'a> {
    ref_idx: &'a mut [i8; 4],
    ref_id: &'a mut [u8; 4],
    mv: &'a mut [[i16; 2]; 16],
    mvd: &'a mut [[u8; 2]; 16],
}

fn lx(m: &mut MbInfo, list: usize) -> Lx<'_> {
    if list == 0 {
        Lx {
            ref_idx: &mut m.ref_idx,
            ref_id: &mut m.ref_id,
            mv: &mut m.mv,
            mvd: &mut m.mvd,
        }
    } else {
        Lx {
            ref_idx: &mut m.ref_idx_l1,
            ref_id: &mut m.ref_id_l1,
            mv: &mut m.mv_l1,
            mvd: &mut m.mvd_l1,
        }
    }
}

/// Stores `ref_idx` in `cur` for the 8x8 quadrants of the macroblock partition `rect`, so the
/// CABAC ref_idx context of the next partition sees it (the motion itself is derived later).
fn set_ref(cur: &mut MbInfo, rect: Rect, list: usize, ref_idx: i8) {
    for (q, slot) in lx(cur, list).ref_idx.iter_mut().enumerate() {
        if in_rect(rect, (8 * (q % 2), 8 * (q / 2))) {
            *slot = ref_idx;
        }
    }
}

/// Predicts the `rect` block of the macroblock at `pos` from the motion stored for it in `cur`
/// (8.4.2): one or two lists, default or weighted.
fn mc_block(
    s: &SliceCtx<'_>,
    f: &mut Frame,
    cur: &MbInfo,
    pos: (usize, usize),
    rect: Rect,
) -> Result<()> {
    let (x, y, w, h) = rect;
    let blk = blk_at(x, y);
    let mut src = [None, None];
    let mut idx = [-1i8; 2];
    let mut fields = [0; 2];
    for (list, ((slot, i), field)) in src.iter_mut().zip(&mut idx).zip(&mut fields).enumerate() {
        let r = cur.ref_idx_lx(list).get(blk / 4).copied().unwrap_or(-1);
        if r < 0 {
            continue;
        }
        let mv = cur.mv_lx(list).get(blk).copied().unwrap_or_default();
        let rp = ref_pic(s, list, r)?;
        *slot = Some((rp.frame, mv));
        *i = r;
        *field = rp.id & 3;
    }
    let wt = weight::weights(s, idx);
    let at = (16 * pos.0 + x, 16 * sample_row(s, f, pos.1) + y);
    let parity = (s.header.parity(), fields);
    mc::predict_bi(f, at, (w, h), src, wt.as_ref(), parity);
    Ok(())
}

/// The row, in macroblocks, of the samples that a macroblock at row `mb_y` of the slice writes:
/// a field macroblock of an MBAFF frame writes the rows of its field.
fn sample_row(s: &SliceCtx<'_>, f: &Frame, mb_y: usize) -> usize {
    if f.mbaff && s.header.field_pic {
        mb_y / 2
    } else {
        mb_y
    }
}

/// Whether the four vectors of a direct quadrant are equal.
fn uniform(mvs: &[[i16; 2]; 4]) -> bool {
    mvs.iter().all(|v| Some(v) == mvs.first())
}

/// The motion (8.4.1) and prediction (8.4.2) of every partition, in order, once all syntax of
/// the macroblock is known: direct quadrants by [`mvpred::direct`], the others as mvLX = mvpLX +
/// mvd_lX (wrapping). Writes the motion into `cur`; `parts` must have its `mvd` filled in.
fn derive<const MBAFF: bool>(
    s: &SliceCtx<'_>,
    f: &mut Frame,
    cur: &mut MbInfo,
    pos: (usize, usize),
    parts: &[Part],
) -> Result<()> {
    let mut done = 0u16;
    for part in parts {
        let (x, y, ..) = part.rect;
        let q = quad(part.rect);
        if part.mode == 0 {
            let d = mvpred::direct::<MBAFF>(s, f, pos, q)?;
            for (list, (&r, mvs)) in d.ref_idx.iter().zip(&d.mv).enumerate() {
                if r < 0 {
                    continue;
                }
                let id = ref_pic(s, list, r)?.id;
                let l = lx(cur, list);
                if let (Some(i), Some(n)) = (l.ref_idx.get_mut(q), l.ref_id.get_mut(q)) {
                    *i = r;
                    *n = id;
                }
                for (v, &mv) in l.mv.iter_mut().skip(4 * q).zip(mvs) {
                    *v = mv;
                }
            }
            done |= 0xF << (4 * q);
            // One prediction per 8x8 when the four blocks agree, else one per 4x4 block.
            let same = d.mv.iter().all(uniform);
            if same {
                mc_block(s, f, cur, pos, (x, y, 8, 8))?;
            } else {
                for i in 0..4 {
                    mc_block(s, f, cur, pos, (x + 4 * (i % 2), y + 4 * (i / 2), 4, 4))?;
                }
            }
            continue;
        }
        let inside = rect_blocks(part.rect);
        for list in 0..2 {
            if (part.mode >> list) & 1 == 0 {
                continue;
            }
            let r = cur.ref_idx_lx(list).get(q).copied().unwrap_or(-1);
            let id = ref_pic(s, list, r)?.id;
            let [px, py] =
                mvpred::predict::<MBAFF>(f, cur, done, pos, s.slice_num, part.rect, (list, r));
            let [dx, dy] = part.mvd.get(list).copied().unwrap_or_default();
            let mv = [px.wrapping_add(dx as i16), py.wrapping_add(dy as i16)];
            let l = lx(cur, list);
            for (blk, v) in l.mv.iter_mut().enumerate() {
                if (inside >> blk) & 1 == 0 {
                    continue;
                }
                *v = mv;
                if let Some(n) = l.ref_id.get_mut(blk / 4) {
                    *n = id;
                }
            }
        }
        done |= inside;
        mc_block(s, f, cur, pos, part.rect)?;
    }
    Ok(())
}

/// An inter macroblock of mb_type `mb_type`, Table 7-13 0..=4 (P) or Table 7-14 0..=22 (B):
/// mb_pred() / sub_mb_pred() syntax (7.3.5.1, 7.3.5.2), the motion and prediction of each
/// partition, coded_block_pattern (Inter column), mb_qp_delta, residual and reconstruction.
fn inter_mb<const MBAFF: bool>(
    e: &mut Ent<'_, '_>,
    s: &SliceCtx<'_>,
    f: &mut Frame,
    (addr, pos): (usize, (usize, usize)),
    mb_type: u32,
    qp: &mut u8,
    res: &mut Residual,
) -> Result<()> {
    let field = s.header.field_pic;
    let left = MBAFF.then(|| mbaff::left_column(f, pos, field, s.slice_num));
    let nb = neighbours::<MBAFF>(f, left.as_ref(), pos, field, s.slice_num);
    let is_b = s.header.slice_type == SliceType::B;
    // The shape (0: 16x16, 1: 16x8, 2: 8x16, 3: four 8x8) and the prediction mode masks of the
    // first and second partition.
    let (shape, m0, m1) = match (is_b, mb_type) {
        (false, 0) => (0, 1, 1),
        (false, 1) => (1, 1, 1),
        (false, 2) => (2, 1, 1),
        (true, 1..=3) => (0, mb_type as u8, 0),
        (true, 4..=21) => {
            let modes = B_MODES.get(((mb_type - 4) / 2) as usize);
            let (m0, m1) = modes.copied().unwrap_or_default();
            (1 + mb_type % 2, m0, m1)
        }
        _ => (3, 0, 0),
    };
    let mut parts = Parts::default();
    // noSubMbPartSizeLessThan8x8Flag (7.3.5).
    let mut no_sub_8x8 = true;
    if shape == 3 {
        // P_8x8, P_8x8ref0, B_8x8; B_Direct_16x16 (mb_type 0) is four B_Direct_8x8 sub-blocks
        // without a sub_mb_type.
        let mut sub = [0u32; 4];
        if mb_type != 0 {
            for t in &mut sub {
                *t = e.sub_mb_type(is_b)?;
            }
        }
        // B_Direct_8x8 (B sub_mb_type 0) splits below 8x8 without direct_8x8_inference; B
        // 1..=3 and P 0 are whole 8x8 blocks. B_Direct_16x16 has `sub` 0, which gives its rule.
        no_sub_8x8 = sub.iter().all(|&t| match (is_b, t) {
            (true, 0) => s.direct_8x8_inference,
            (true, t) => t <= 3,
            (false, t) => t == 0,
        });
        sub_parts(&mut parts, is_b, sub);
    } else {
        let rects: &[Rect] = match shape {
            0 => &[(0, 0, 16, 16)],
            1 => &[(0, 0, 16, 8), (0, 8, 16, 8)],
            _ => &[(0, 0, 8, 16), (8, 0, 8, 16)],
        };
        for (&rect, mode) in rects.iter().zip([m0, m1]) {
            parts.push(Part {
                rect,
                mb: rect,
                mode,
                first: true,
                ..Part::default()
            });
        }
    }
    let direct = parts
        .as_slice()
        .iter()
        .filter(|p| p.mode == 0)
        .fold(0u8, |d, p| d | (1 << quad(p.rect)));
    let mut cur = MbInfo {
        kind: MbKind::Inter,
        ref_idx: [-1; 4],
        direct,
        direct_mb: is_b && mb_type == 0,
        field,
        ..MbInfo::default()
    };
    // ref_idx_l0 of every partition, then ref_idx_l1; then mvd_l0, then mvd_l1.
    let ref0 = !is_b && mb_type == 4; // P_8x8ref0: ref_idx_l0 is not coded and 0.
    // In an MBAFF frame the CABAC contexts of ref_idx and mvd read their neighbours through
    // records of their own: a neighbour may be of the other kind.
    let motion = (MBAFF && matches!(e, Ent::Cabac(..)))
        .then(|| mbaff::motion_neighbours(f, pos, field, s.slice_num));
    let mnb = match &motion {
        Some([a, b]) => Nb {
            a: a.as_ref(),
            b: b.as_ref(),
        },
        None => nb,
    };
    for list in 0..2 {
        for part in parts.as_slice() {
            if !part.first || (part.mode >> list) & 1 == 0 {
                continue;
            }
            let idx = if ref0 {
                ref_pic(s, 0, 0)?;
                0
            } else {
                e.ref_idx(s, mnb, &cur, (part.mb.0, part.mb.1), list)?
            };
            set_ref(&mut cur, part.mb, list, idx);
        }
    }
    let abs = |d: i32| u8::try_from(d.unsigned_abs().min(255)).unwrap_or(255);
    for list in 0..2 {
        for part in parts.as_mut_slice() {
            if (part.mode >> list) & 1 == 0 {
                continue;
            }
            let (x, y, ..) = part.rect;
            let dx = e.mvd(mnb, &cur, (x, y), 0, list)?;
            let dy = e.mvd(mnb, &cur, (x, y), 1, list)?;
            let l = lx(&mut cur, list);
            let inside = rect_blocks(part.rect);
            for (blk, v) in l.mvd.iter_mut().enumerate() {
                if (inside >> blk) & 1 != 0 {
                    *v = [abs(dx), abs(dy)];
                }
            }
            if let Some(v) = part.mvd.get_mut(list) {
                *v = [dx, dy];
            }
        }
    }
    derive::<MBAFF>(s, f, &mut cur, pos, parts.as_slice())?;
    // `derive` wrote samples, not records: the same neighbours, borrowed again.
    let nb = neighbours::<MBAFF>(f, left.as_ref(), pos, field, s.slice_num);
    let cbp = e.cbp(false, nb)?;
    let t8 = cbp & 15 != 0 && s.pps.transform_8x8_mode && no_sub_8x8 && e.transform_8x8(nb)?;
    cur.transform_8x8 = t8;
    qp_delta(e, qp, cbp != 0)?;
    let qp_c = chroma_qps(s, *qp);
    // With cbp 0 there is no residual() to read and nothing to add to the prediction.
    let (total_coeff, cbf) = if cbp == 0 {
        ([0; 24], 0)
    } else {
        e.residual::<MBAFF>(false, MbKind::Inter, (cbp & 15, cbp >> 4), nb, t8, res)?;
        let mb = Mb {
            x: pos.0,
            y: pos.1,
            qp: *qp,
            qp_c,
            nb: Neighbours::default(),
            left_lower: false,
            corner: false,
            luma: Luma::Inter,
            t8,
            chroma_mode: 0,
            cbp_c: cbp >> 4,
            field: s.header.field_pic,
        };
        reconstruct::<MBAFF>(f, s.scale, s.scale8, &mb, res)?;
        (res.tc, res.cbf)
    };
    let info = MbInfo {
        total_coeff,
        cbp,
        cbf,
        ..with_slice(s, cur, *qp, qp_c)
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

/// intraMxMPredModeA left of row `i` of 4x4 blocks of a macroblock of an MBAFF frame, a field
/// macroblock with `field`, from the neighbour there and yW ([`mbaff::Intra::left`]). With `t8`
/// (Intra_8x8) it is that of the upper right 4x4 block of the 8x8 block holding yW, but of the
/// lower right one for luma8x8BlkIdx 2 of a frame macroblock beside a field one (8-72).
fn mbaff_left_mode((m, yw): (&MbInfo, usize), i: usize, field: bool, t8: bool) -> Option<u8> {
    let lower = i == 2 && !field && m.field;
    let y = if t8 && !lower { yw & !7 } else { yw };
    neighbour_mode(Some(m), 15, y)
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
        // The first row of the macroblock and the step to the next one: a field macroblock of an
        // MBAFF frame has every other row of its pair.
        let (first, step) = if f.mbaff && s.header.field_pic {
            (n * (mb_y - mb_y % 2) + mb_y % 2, 2)
        } else {
            (n * mb_y, 1)
        };
        for y in 0..n {
            let start = (first + step * y) * stride + n * mb_x;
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

/// residual() (7.3.5.3) of a CAVLC macroblock with the coded_block_pattern `(luma, chroma)`
/// into `res`; `nb` holds the left and upper macroblocks when available (for nC). With `t8`
/// (transform_size_8x8_flag) the four 4x4 blocks of each 8x8 block are also interleaved into
/// `luma8` (7.3.5.3.1); nC and `tc` stay per 4x4 block.
fn read_residual<const MBAFF: bool>(
    r: &mut BitReader<'_>,
    i16: bool,
    (cbp_l, cbp_c): (u8, u8),
    Nb { a, b }: Nb<'_>,
    t8: bool,
    res: &mut Residual,
) -> Result<()> {
    res.tc = [0; 24];
    if i16 {
        let n = nc::<MBAFF>(&res.tc, a, b, 0, (0, 0));
        cavlc::residual_block(r, n, &mut res.luma_dc)?;
    }
    for (blk, (lv, &(x, y))) in res.luma.iter_mut().zip(&BLK_XY).enumerate() {
        if (cbp_l >> (blk / 4)) & 1 == 0 {
            continue;
        }
        let n = nc::<MBAFF>(&res.tc, a, b, 0, (x / 4, y / 4));
        let t = if i16 {
            read_ac(r, n, lv)?
        } else {
            cavlc::residual_block(r, n, lv)?
        };
        if let Some(c) = res.tc.get_mut(blk) {
            *c = t;
        }
    }
    if t8 {
        // level8x8[i8x8][4 * i + i4x4] = level4x4[4 * i8x8 + i4x4][i].
        for (lv8, four) in res.luma8.iter_mut().zip(res.luma.chunks(4)) {
            for (i, v) in lv8.iter_mut().enumerate() {
                let lv4 = four.get(i % 4).and_then(|l| l.get(i / 4));
                *v = lv4.copied().unwrap_or(0);
            }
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
                let n = nc::<MBAFF>(&res.tc, a, b, comp + 1, (blk % 2, blk / 2));
                let t = read_ac(r, n, lv)?;
                if let Some(c) = res.tc.get_mut(16 + 4 * comp + blk) {
                    *c = t;
                }
            }
        }
    }
    Ok(())
}

/// residual() of a CABAC macroblock of `kind` (I4x4, I16x16 or Inter) with the
/// coded_block_pattern `(luma, chroma)` into `res`. `cur` is the record cabac_mb reads for the
/// blocks of this macroblock decoded so far (kind, cbp, cbf). With `t8`
/// (transform_size_8x8_flag) luma is one Luma8x8 block per set cbp bit, and its count goes to all
/// four of its `tc` entries.
fn read_residual_cabac(
    c: &mut Cabac<'_>,
    i16: bool,
    kind: MbKind,
    (cbp_l, cbp_c): (u8, u8),
    nb: Nb<'_>,
    t8: bool,
    res: &mut Residual,
) -> Result<()> {
    res.tc = [0; 24];
    let mut cur = MbInfo {
        kind,
        cbp: cbp_l | (cbp_c << 4),
        ..MbInfo::default()
    };
    if i16 {
        cabac_block(c, nb, &mut cur, Block::LumaDc, &mut res.luma_dc)?;
    }
    // Only one of the two loops runs.
    for (b8, lv) in res.luma8.iter_mut().enumerate() {
        if !t8 || (cbp_l >> b8) & 1 == 0 {
            continue;
        }
        let t = cabac_block(c, nb, &mut cur, Block::Luma8x8(b8), lv)?;
        if let Some(n) = res.tc.get_mut(4 * b8..4 * b8 + 4) {
            n.fill(t);
        }
    }
    for (blk, lv) in res.luma.iter_mut().enumerate() {
        if t8 || (cbp_l >> (blk / 4)) & 1 == 0 {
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
    Ok(())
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
fn nc<const MBAFF: bool>(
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
    (lv, field): (&[i32; 16], bool),
    dc: Option<i32>,
    qp: u8,
    ls: &ListScale,
) {
    let d = transform::dequant_4x4(lv, dc, qp, ls, field);
    transform::idct_add(plane, stride, x, y, &d);
}

/// Dequantises the 8x8 block `lv` and adds it to the prediction at `(x, y)`.
fn add_block8(
    plane: &mut [u8],
    stride: usize,
    (x, y): (usize, usize),
    (lv, field): (&[i32; 64], bool),
    qp: u8,
    ls: &ListScale8,
) {
    let d = transform::dequant_8x8(lv, qp, ls, field);
    transform::idct8_add(plane, stride, x, y, &d);
}

/// Predicts and reconstructs the macroblock into the frame (8.3, 8.5).
fn reconstruct<const MBAFF: bool>(
    f: &mut Frame,
    scale: &LevelScale,
    scale8: &LevelScale8,
    m: &Mb,
    res: &Residual,
) -> Result<()> {
    let [mut sy, mut sc, _] = f.stride;
    let [py, pcb, pcr] = &mut f.planes;
    let [mut py, mut pcb, mut pcr] = [py, pcb, pcr].map(Vec::as_mut_slice);
    // The row of the macroblock in the planes it is decoded into. A field macroblock of an MBAFF
    // frame sees the planes of its field: every other row, from that of its parity.
    let mut my = m.y;
    if MBAFF && m.field {
        let odd = m.y % 2;
        py = py.get_mut(odd * sy..).unwrap_or_default();
        pcb = pcb.get_mut(odd * sc..).unwrap_or_default();
        pcr = pcr.get_mut(odd * sc..).unwrap_or_default();
        (sy, sc, my) = (2 * sy, 2 * sc, m.y / 2);
    }
    // Whether only one half of the left column may be used.
    let halves = MBAFF && m.nb.a != m.left_lower;
    let both = Neighbours {
        a: m.nb.a && (!MBAFF || m.left_lower),
        ..m.nb
    };
    let tc = |i: usize| res.tc.get(i).copied().unwrap_or(0);
    // Whether the 8x8 block `b8` has a non-zero level.
    let coded8 = |b8: usize| (4 * b8..4 * b8 + 4).any(|i| tc(i) != 0);
    let (lx, ly) = (16 * m.x, 16 * my);
    // The upper-left sample of the 8x8 block `b8` (luma8x8BlkIdx) in the frame.
    let at8 = |b8: usize| (lx + 8 * (b8 % 2), ly + 8 * (b8 / 2));
    let inter = matches!(m.luma, Luma::Inter);
    match &m.luma {
        Luma::Inter if m.t8 => {
            for (b8, lv) in res.luma8.iter().enumerate() {
                if coded8(b8) {
                    add_block8(py, sy, at8(b8), (lv, m.field), m.qp, &scale8[1]);
                }
            }
        }
        Luma::Nxn(modes) if m.t8 => {
            // Block by block: the next one predicts from this one's reconstruction.
            for (b8, lv) in res.luma8.iter().enumerate() {
                let mode = modes.get(4 * b8).copied().unwrap_or(2);
                if MBAFF && b8 == 2 {
                    // The lower half of the left column, and the corner in its row 7.
                    let nb = Neighbours {
                        a: m.left_lower,
                        ..m.nb
                    };
                    intra::pred_8x8_corner(py, sy, m.x, my, b8, mode, (nb, m.corner))?;
                } else {
                    intra::pred_8x8(py, sy, m.x, my, b8, mode, m.nb)?;
                }
                if coded8(b8) {
                    add_block8(py, sy, at8(b8), (lv, m.field), m.qp, &scale8[0]);
                }
            }
        }
        Luma::Inter => {
            // The prediction is in the frame already (8.4.2); only the residual is added.
            for (blk, (lv, &(bx, by))) in res.luma.iter().zip(&BLK_XY).enumerate() {
                if tc(blk) != 0 {
                    add_block(
                        py,
                        sy,
                        (lx + bx, ly + by),
                        (lv, m.field),
                        None,
                        m.qp,
                        &scale[3],
                    );
                }
            }
        }
        Luma::Nxn(modes) => {
            for (blk, (&mode, &(bx, by))) in modes.iter().zip(&BLK_XY).enumerate() {
                let nb = if halves && bx == 0 {
                    half_left(m, by, mode)
                } else {
                    m.nb
                };
                intra::pred_4x4(py, sy, m.x, my, blk, mode, nb)?;
                if let (Some(lv), true) = (res.luma.get(blk), tc(blk) != 0) {
                    add_block(
                        py,
                        sy,
                        (lx + bx, ly + by),
                        (lv, m.field),
                        None,
                        m.qp,
                        &scale[0],
                    );
                }
            }
        }
        Luma::I16(mode) => {
            intra::pred_16x16(py, sy, m.x, my, *mode, both)?;
            let dc = transform::luma_dc(&res.luma_dc, m.qp, &scale[0], m.field);
            for (blk, (lv, &(bx, by))) in res.luma.iter().zip(&BLK_XY).enumerate() {
                let d = dc.get(blk).copied().unwrap_or(0);
                if d != 0 || tc(blk) != 0 {
                    // No AC levels: `lv` may be an earlier macroblock's.
                    let lv = if tc(blk) != 0 { lv } else { &[0; 16] };
                    add_block(
                        py,
                        sy,
                        (lx + bx, ly + by),
                        (lv, m.field),
                        Some(d),
                        m.qp,
                        &scale[0],
                    );
                }
            }
        }
    }
    for (comp, plane) in [pcb, pcr].into_iter().enumerate() {
        if !inter {
            if halves && m.chroma_mode == 0 {
                let left = [m.nb.a, m.left_lower];
                intra::pred_chroma_dc(plane, sc, m.x, my, left, m.nb.b);
            } else {
                intra::pred_chroma(plane, sc, m.x, my, m.chroma_mode, both)?;
            }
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
                let pos = (8 * m.x + 4 * (blk % 2), 8 * my + 4 * (blk / 2));
                // As in Intra_16x16 above.
                let lv = if tc(16 + 4 * comp + blk) != 0 {
                    lv
                } else {
                    &[0; 16]
                };
                add_block(plane, sc, pos, (lv, m.field), Some(d), qp, ls);
            }
        }
    }
    Ok(())
}

/// `m.nb` for the 4x4 block in row `by` of the left column, where only one half of that column
/// may be used (a field macroblock of an MBAFF frame beside a frame pair): modes 4 to 6 of the
/// block at row 8 also read p[-1, -1], which lies in the upper half.
fn half_left(m: &Mb, by: usize, mode: u8) -> Neighbours {
    let mut a = if by < 8 { m.nb.a } else { m.left_lower };
    if by == 8 && (4..=6).contains(&mode) {
        a &= m.nb.a;
    }
    Neighbours { a, ..m.nb }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitWriter;
    use crate::cabac::Encoder;
    use crate::ps::tests::{pps_rbsp, sps_rbsp};
    use crate::slice::{PredWeights, WeightEntry};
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
    fn mbaff_left_mode_of_an_8x8_block_is_that_of_one_4x4_block_of_the_neighbour() {
        let m = MbInfo {
            kind: MbKind::I4x4,
            intra4x4_modes: std::array::from_fn(|i| i as u8),
            field: true,
            ..MbInfo::default()
        };
        // A frame macroblock beside a field one: blocks 5, 13, but 7 and 15 for block 2.
        assert_eq!(mbaff_left_mode((&m, 0), 0, false, true), Some(5));
        assert_eq!(mbaff_left_mode((&m, 8), 0, false, true), Some(13));
        assert_eq!(mbaff_left_mode((&m, 4), 2, false, true), Some(7));
        assert_eq!(mbaff_left_mode((&m, 12), 2, false, true), Some(15));
        // A field macroblock, and Intra_4x4 in the current one.
        assert_eq!(mbaff_left_mode((&m, 4), 2, true, true), Some(5));
        assert_eq!(mbaff_left_mode((&m, 4), 1, false, false), Some(7));
    }

    #[test]
    fn nc_from_neighbours() {
        let mut a = MbInfo::default();
        let mut b = MbInfo::default();
        // The left macroblock's block at (12, 0) is blkIdx 5; the upper one's at (0, 12) is 10.
        a.total_coeff[5] = 4;
        b.total_coeff[10] = 2;
        let tc = [0u8; 24];
        assert_eq!(nc::<false>(&tc, Some(&a), Some(&b), 0, (0, 0)), 3);
        assert_eq!(nc::<false>(&tc, Some(&a), None, 0, (0, 0)), 4);
        assert_eq!(nc::<false>(&tc, None, Some(&b), 0, (0, 0)), 2);
        assert_eq!(nc::<false>(&tc, None, None, 0, (0, 0)), 0);
        // Inside the macroblock: block 3 at (1, 1) sees blocks 2 (left) and 1 (above).
        let mut tc = [0u8; 24];
        tc[2] = 5;
        tc[1] = 2;
        assert_eq!(nc::<false>(&tc, None, None, 0, (1, 1)), 4);
        // Cb block 0: the left neighbour is the left macroblock's Cb block 1 (index 17).
        a.total_coeff[17] = 7;
        assert_eq!(nc::<false>(&tc, Some(&a), None, 1, (0, 0)), 7);
        // Cr block 3 at (1, 1): left is Cr block 2 (index 22), above is block 1 (index 21).
        tc[22] = 1;
        tc[21] = 2;
        assert_eq!(nc::<false>(&tc, None, None, 2, (1, 1)), 2);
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

    /// The third picture reuses the first one's frame and decodes only its first macroblock:
    /// the second comes out as 0, not as the old samples.
    #[test]
    fn undecoded_macroblocks_do_not_show_an_earlier_picture() {
        let mut s = sets(2, 1);
        for _ in 0..2 {
            s.extend(idr_slice(0, 1, |w, bits| {
                pcm_mb(w, bits, |_, _, _| 9);
                pcm_mb(w, 0, |_, _, _| 9);
            }));
        }
        s.extend(idr_slice(0, 1, |w, bits| pcm_mb(w, bits, |_, _, _| 5)));
        let pics = run(&s).unwrap();
        assert_eq!(pics.len(), 3);
        for plane in &pics[2].planes {
            let w = plane.width as usize;
            for row in plane.data.chunks(w) {
                assert!(row[..w / 2].iter().all(|&v| v == 5));
                assert!(row[w / 2..].iter().all(|&v| v == 0));
            }
        }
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
        Some(RefPic {
            id,
            frame: f,
            field_poc: [0; 2],
            long_term: false,
        })
    }

    fn p_header(nref: u32) -> SliceHeader {
        SliceHeader {
            first_mb_in_slice: 0,
            slice_type: SliceType::P,
            pps_id: 0,
            idr: false,
            frame_num: 1,
            field_pic: false,
            bottom_field: false,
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
            scale8: &[[[0; 64]; 6]; 2],
            refs,
            refs_l1: &[],
            poc: 0,
            direct_8x8_inference: true,
        };
        decode_slice::<false>(&mut BitReader::new(&bytes), &s, f, &AtomicBool::new(false))
    }

    #[test]
    fn a_set_cancel_flag_stops_the_slice() {
        let pps = crate::ps::parse_pps(&pps_rbsp((0, 3), false, 0, false, |_| {})).unwrap();
        let header = p_header(0);
        let scale = transform::level_scale(&crate::ps::ScalingMatrix {
            l4: [[16; 16]; 6],
            l8: [[16; 64]; 2],
        });
        let s = SliceCtx {
            header: &header,
            pps: &pps,
            slice_num: 0,
            scale: &scale,
            scale8: &[[[0; 64]; 6]; 2],
            refs: &[],
            refs_l1: &[],
            poc: 0,
            direct_8x8_inference: true,
        };
        let mut cur = frame(1, 1);
        let mut r = BitReader::new(&[0x80]);
        let got = decode_slice::<false>(&mut r, &s, &mut cur, &AtomicBool::new(true));
        assert_eq!(got, Err(Error::Cancelled));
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
            scale8: &[[[0; 64]; 6]; 2],
            refs,
            refs_l1: &[],
            poc: 0,
            direct_8x8_inference: true,
        };
        decode_slice::<false>(&mut r, &s, f, &AtomicBool::new(false))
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

    /// A `w` x `h` macroblock frame with flat luma `y` and flat chroma `c`.
    fn flat(w: u32, h: u32, y: u8, c: u8) -> Frame {
        let mut f = frame(w, h);
        f.planes[0].fill(y);
        f.planes[1].fill(c);
        f.planes[2].fill(c);
        f
    }

    fn rp_at(id: u8, f: &Frame, poc: i32) -> Option<RefPic<'_>> {
        Some(RefPic {
            id,
            frame: f,
            field_poc: [poc; 2],
            long_term: false,
        })
    }

    /// Decodes the CAVLC slice data written by `data` into `f` as a slice of type `ty` with
    /// RefPicList0 / RefPicList1 `lists` (spatial direct, current POC 0). `tweak` may change
    /// the PPS and the slice header first.
    fn run_inter(
        f: &mut Frame,
        ty: SliceType,
        lists: [&[Option<RefPic<'_>>]; 2],
        tweak: impl FnOnce(&mut Pps, &mut SliceHeader),
        data: impl FnOnce(&mut BitWriter),
    ) -> Result<()> {
        run_inter_inference(f, ty, true, lists, tweak, data)
    }

    /// [`run_inter`] with the given direct_8x8_inference_flag.
    fn run_inter_inference(
        f: &mut Frame,
        ty: SliceType,
        direct_8x8_inference: bool,
        lists: [&[Option<RefPic<'_>>]; 2],
        tweak: impl FnOnce(&mut Pps, &mut SliceHeader),
        data: impl FnOnce(&mut BitWriter),
    ) -> Result<()> {
        let mut pps = crate::ps::parse_pps(&pps_rbsp((0, 3), false, 0, false, |_| {})).unwrap();
        let mut header = p_header(lists[0].len() as u32);
        header.slice_type = ty;
        header.num_ref_idx_active = [lists[0].len() as u32, lists[1].len() as u32];
        header.direct_spatial_mv_pred = true;
        tweak(&mut pps, &mut header);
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
            scale8: &[[[0; 64]; 6]; 2],
            refs: lists[0],
            refs_l1: lists[1],
            poc: 0,
            direct_8x8_inference,
        };
        decode_slice::<false>(&mut BitReader::new(&bytes), &s, f, &AtomicBool::new(false))
    }

    fn untouched(_: &mut Pps, _: &mut SliceHeader) {}

    #[test]
    fn b_16x16_types_use_their_lists() {
        let (r0, r1) = (flat(1, 1, 40, 20), flat(1, 1, 80, 40));
        let (l0, l1) = ([rp(0, &r0)], [rp(1, &r1)]);
        for (mb_type, luma, chroma) in [(1, 40, 20), (2, 80, 40), (3, 60, 30)] {
            let mut cur = frame(1, 1);
            let data = |w: &mut BitWriter| {
                w.ue(0); // mb_skip_run
                w.ue(mb_type);
                if mb_type != 2 {
                    w.se(0); // mvd_l0
                    w.se(0);
                }
                if mb_type != 1 {
                    w.se(0); // mvd_l1
                    w.se(0);
                }
                w.ue(0); // coded_block_pattern 0
            };
            run_inter(&mut cur, SliceType::B, [&l0, &l1], untouched, data).unwrap();
            assert!(
                cur.planes[0].iter().all(|&v| v == luma),
                "mb_type {mb_type}"
            );
            assert!(cur.planes[1].iter().all(|&v| v == chroma));
            assert!(cur.planes[2].iter().all(|&v| v == chroma));
            let m = &cur.mbs[0];
            assert_eq!(m.kind, MbKind::Inter);
            assert_eq!(m.ref_idx, if mb_type == 2 { [-1; 4] } else { [0; 4] });
            assert_eq!(m.ref_idx_l1, if mb_type == 1 { [-1; 4] } else { [0; 4] });
            assert_eq!(m.ref_id_l1, [if mb_type == 1 { 0 } else { 1 }; 4]);
            assert_eq!((m.direct, m.direct_mb, m.skip), (0, false, false));
        }
    }

    #[test]
    fn b_l0_bi_16x8_halves() {
        let (r0, r1) = (flat(1, 1, 40, 20), flat(1, 1, 80, 40));
        let mut cur = frame(1, 1);
        run_inter(
            &mut cur,
            SliceType::B,
            [&[rp(0, &r0)], &[rp(1, &r1)]],
            untouched,
            |w| {
                w.ue(0);
                w.ue(12); // B_L0_Bi_16x8
                for _ in 0..4 {
                    w.se(0); // mvd_l0 of both partitions
                }
                w.se(0); // mvd_l1 of the second
                w.se(0);
                w.ue(0);
            },
        )
        .unwrap();
        for y in 0..16 {
            let want = if y < 8 { 40 } else { 60 };
            let row = &cur.planes[0][16 * y..16 * y + 16];
            assert!(row.iter().all(|&v| v == want));
        }
        assert_eq!(cur.mbs[0].ref_idx, [0; 4]);
        assert_eq!(cur.mbs[0].ref_idx_l1, [-1, -1, 0, 0]);
    }

    #[test]
    fn b_8x8_with_direct_and_sub_partitions() {
        let (r0, r1) = (flat(1, 1, 40, 20), flat(1, 1, 80, 40));
        let mut cur = frame(1, 1);
        run_inter(
            &mut cur,
            SliceType::B,
            [&[rp(0, &r0)], &[rp(1, &r1)]],
            untouched,
            |w| {
                w.ue(0);
                w.ue(22); // B_8x8
                for t in [0, 10, 2, 3] {
                    w.ue(t); // B_Direct_8x8, B_L0_4x4, B_L1_8x8, B_Bi_8x8
                }
                for _ in 0..5 * 2 {
                    w.se(0); // mvd_l0: four 4x4 blocks of quadrant 1, then quadrant 3
                }
                for _ in 0..2 * 2 {
                    w.se(0); // mvd_l1: quadrants 2 and 3
                }
                w.ue(0);
            },
        )
        .unwrap();
        let luma = |x: usize, y: usize| cur.planes[0][16 * y + x];
        assert_eq!(
            [luma(0, 0), luma(8, 0), luma(0, 8), luma(8, 8)],
            [60, 40, 80, 60]
        );
        assert_eq!(
            [luma(7, 7), luma(15, 7), luma(7, 15), luma(15, 15)],
            [60, 40, 80, 60]
        );
        let m = &cur.mbs[0];
        assert_eq!(m.direct, 0b0001);
        assert!(!m.direct_mb && !m.skip);
        assert_eq!(m.ref_idx, [0, 0, -1, 0]);
        assert_eq!(m.ref_idx_l1, [0, -1, 0, 0]);
        // The direct quadrant carries no mvd; the others read zeros.
        assert_eq!(m.mvd, [[0; 2]; 16]);
        assert_eq!(m.mvd_l1, [[0; 2]; 16]);
    }

    #[test]
    fn b_skip_and_direct_16x16() {
        let (r0, r1) = (flat(1, 1, 40, 20), flat(1, 1, 80, 40));
        let lists: [&[Option<RefPic<'_>>]; 2] = [&[rp(0, &r0)], &[rp(1, &r1)]];
        let mut cur = frame(1, 1);
        run_inter(&mut cur, SliceType::B, lists, untouched, |w| w.ue(1)).unwrap();
        // Spatial direct with no neighbours: refIdx 0 / 0, zero vectors, bi-predicted.
        assert!(cur.planes[0].iter().all(|&v| v == 60));
        let m = &cur.mbs[0];
        assert!(m.skip && m.direct_mb);
        assert_eq!((m.direct, m.cbp, m.cbf), (0xF, 0, 0));
        assert_eq!((m.ref_idx, m.ref_idx_l1), ([0; 4], [0; 4]));
        assert_eq!((m.ref_id, m.ref_id_l1), ([0; 4], [1; 4]));
        assert_eq!(m.mvd, [[0; 2]; 16]);
        // B_Direct_16x16 then a coded_block_pattern of 0.
        let mut cur = frame(1, 1);
        run_inter(&mut cur, SliceType::B, lists, untouched, |w| {
            w.ue(0);
            w.ue(0);
            w.ue(0);
        })
        .unwrap();
        assert!(cur.planes[0].iter().all(|&v| v == 60));
        let m = &cur.mbs[0];
        assert!(!m.skip && m.direct_mb);
        assert_eq!(m.direct, 0xF);
    }

    #[test]
    fn ref_idx_l1_is_te_coded() {
        let r0 = flat(1, 1, 40, 20);
        let (ra, rb, rc) = (flat(1, 1, 10, 5), flat(1, 1, 80, 40), flat(1, 1, 90, 45));
        let l0 = [rp(0, &r0)];
        // A B_L1_16x16 macroblock whose ref_idx_l1 is written by `idx`.
        let go = |l1: &[Option<RefPic<'_>>], idx: &dyn Fn(&mut BitWriter)| {
            let mut cur = frame(1, 1);
            let data = |w: &mut BitWriter| {
                w.ue(0);
                w.ue(2);
                idx(w);
                w.se(0); // mvd_l1
                w.se(0);
                w.ue(0);
            };
            let r = run_inter(&mut cur, SliceType::B, [&l0, l1], untouched, data);
            (cur, r)
        };
        // Two entries: one inverted bit.
        let (cur, r) = go(&[rp(1, &ra), rp(2, &rb)], &|w| w.flag(false));
        r.unwrap();
        assert_eq!(cur.mbs[0].ref_idx_l1, [1; 4]);
        assert_eq!(cur.mbs[0].ref_id_l1, [2; 4]);
        assert!(cur.planes[0].iter().all(|&v| v == 80));
        // Three entries: ue(v).
        let l1 = [rp(1, &ra), rp(2, &rb), rp(3, &rc)];
        let (cur, r) = go(&l1, &|w| w.ue(2));
        r.unwrap();
        assert_eq!(cur.mbs[0].ref_idx_l1, [2; 4]);
        assert_eq!(cur.mbs[0].ref_id_l1, [3; 4]);
        // Past the list, and an entry that is no picture.
        let (_, r) = go(&l1, &|w| w.ue(3));
        assert_eq!(r.unwrap_err(), Error::InvalidData("ref_idx_l1"));
        let (_, r) = go(&[rp(1, &ra), None], &|w| w.flag(false));
        assert_eq!(r.unwrap_err(), Error::InvalidData("ref_idx_l1"));
    }

    #[test]
    fn b_slice_intra_and_bad_types() {
        let (r0, r1) = (flat(1, 1, 40, 20), flat(1, 1, 80, 40));
        let lists: [&[Option<RefPic<'_>>]; 2] = [&[rp(0, &r0)], &[rp(1, &r1)]];
        // mb_type 23 is I_NxN: DC prediction without neighbours.
        let mut cur = frame(1, 1);
        run_inter(&mut cur, SliceType::B, lists, untouched, |w| {
            w.ue(0);
            w.ue(23);
            for _ in 0..16 {
                w.flag(true); // prev_intra4x4_pred_mode_flag
            }
            w.ue(0); // intra_chroma_pred_mode
            w.ue(3); // coded_block_pattern 0
        })
        .unwrap();
        assert_eq!(cur.mbs[0].kind, MbKind::I4x4);
        assert!((0..3).all(|c| cur.planes[c].iter().all(|&v| v == 128)));
        // mb_type 48 is I_PCM: 1 + 11 bits, 4 alignment bits, then the samples.
        let mut cur = frame(1, 1);
        run_inter(&mut cur, SliceType::B, lists, untouched, |w| {
            w.ue(0);
            w.ue(48);
            w.u(4, 0);
            for _ in 0..384 {
                w.u(8, 77);
            }
        })
        .unwrap();
        assert_eq!(cur.mbs[0].kind, MbKind::Pcm);
        assert!((0..3).all(|c| cur.planes[c].iter().all(|&v| v == 77)));
        // mb_type 49 and sub_mb_type 13 are out of range.
        let mut cur = frame(1, 1);
        let r = run_inter(&mut cur, SliceType::B, lists, untouched, |w| {
            w.ue(0);
            w.ue(49);
        });
        assert_eq!(r.unwrap_err(), Error::InvalidData("mb_type"));
        let mut cur = frame(1, 1);
        let r = run_inter(&mut cur, SliceType::B, lists, untouched, |w| {
            w.ue(0);
            w.ue(22);
            w.ue(13);
        });
        assert_eq!(r.unwrap_err(), Error::InvalidData("sub_mb_type"));
    }

    #[test]
    fn implicit_weights_shift_the_bi_average() {
        let (r0, r1) = (flat(1, 1, 40, 20), flat(1, 1, 80, 40));
        // Current POC 0, pic0 -2, pic1 6: tb 2, td 8, DistScaleFactor 64: w0 48, w1 16, logWD 5:
        // (40 * 48 + 80 * 16 + 32) >> 6 = 50.
        let (l0, l1) = ([rp_at(0, &r0, -2)], [rp_at(1, &r1, 6)]);
        let mut cur = frame(1, 1);
        let tweak = |pps: &mut Pps, _: &mut SliceHeader| pps.weighted_bipred_idc = 2;
        let data = |w: &mut BitWriter| {
            w.ue(0);
            w.ue(3); // B_Bi_16x16
            for _ in 0..4 {
                w.se(0);
            }
            w.ue(0);
        };
        run_inter(&mut cur, SliceType::B, [&l0, &l1], tweak, data).unwrap();
        assert!(cur.planes[0].iter().all(|&v| v == 50));
    }

    #[test]
    fn explicit_weights_change_a_p_slice() {
        let r0 = flat(1, 1, 100, 60);
        let tweak = |pps: &mut Pps, h: &mut SliceHeader| {
            pps.weighted_pred = true;
            h.pred_weights = Some(PredWeights {
                luma_log2_denom: 1,
                chroma_log2_denom: 0,
                lists: [
                    vec![WeightEntry {
                        luma_weight: 3,
                        luma_offset: 5,
                        chroma_weight: [2, 2],
                        chroma_offset: [0, 0],
                    }],
                    Vec::new(),
                ],
            });
        };
        let mut cur = frame(1, 1);
        // P_Skip: 8-274 with logWD 1: ((100 * 3 + 1) >> 1) + 5; chroma logWD 0: 60 * 2.
        let lists: [&[Option<RefPic<'_>>]; 2] = [&[rp(0, &r0)], &[]];
        run_inter(&mut cur, SliceType::P, lists, tweak, |w| w.ue(1)).unwrap();
        assert!(cur.planes[0].iter().all(|&v| v == 155));
        assert!(cur.planes[1].iter().all(|&v| v == 120));
        assert!(cur.planes[2].iter().all(|&v| v == 120));
    }

    /// Decodes the CABAC B slice data at `r` into `f` (slice QP 26, cabac_init_idc 0, spatial
    /// direct).
    fn run_cabac_b(
        f: &mut Frame,
        lists: [&[Option<RefPic<'_>>]; 2],
        mut r: BitReader<'_>,
    ) -> Result<()> {
        let pps = crate::ps::parse_pps(&pps_rbsp((0, 3), true, 0, false, |_| {})).unwrap();
        let mut header = p_header(lists[0].len() as u32);
        header.slice_type = SliceType::B;
        header.num_ref_idx_active = [lists[0].len() as u32, lists[1].len() as u32];
        header.direct_spatial_mv_pred = true;
        let scale = transform::level_scale(&crate::ps::ScalingMatrix {
            l4: [[16; 16]; 6],
            l8: [[16; 64]; 2],
        });
        let s = SliceCtx {
            header: &header,
            pps: &pps,
            slice_num: 0,
            scale: &scale,
            scale8: &[[[0; 64]; 6]; 2],
            refs: lists[0],
            refs_l1: lists[1],
            poc: 0,
            direct_8x8_inference: true,
        };
        decode_slice::<false>(&mut r, &s, f, &AtomicBool::new(false))
    }

    #[test]
    fn cabac_b_skip_then_b_l1_16x16() {
        let (r0, r1) = (flat(2, 1, 40, 20), flat(2, 1, 80, 40));
        let mut e = Encoder::new(26, Some(0));
        e.decision(24, true); // mb_skip_flag of macroblock 0: B_Skip
        e.terminate(false);
        e.decision(24, false); // mb_skip_flag: the left neighbour is skipped, inc 0
        // mb_type B_L1_16x16 = 1 0 1: bin 0 inc 0 (a B_Skip neighbour), bin 1 ctx 30, bin 2
        // ctx 32 (b1 is 0).
        bins(&mut e, &[(27, true), (30, false), (32, true)]);
        bins(&mut e, &[(40, false), (47, false)]); // mvd_l1 (0, 0)
        // coded_block_pattern 0 next to a skipped left macroblock, as in the P test.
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
        let lists: [&[Option<RefPic<'_>>]; 2] = [&[rp(0, &r0)], &[rp(1, &r1)]];
        run_cabac_b(&mut cur, lists, BitReader::new(&bytes)).unwrap();
        assert!(cur.mbs[0].skip && cur.mbs[0].direct_mb && !cur.mbs[1].skip);
        assert_eq!(cur.mbs[1].ref_idx, [-1; 4]);
        assert_eq!(cur.mbs[1].ref_idx_l1, [0; 4]);
        let st = cur.stride[0];
        assert_eq!((cur.planes[0][3], cur.planes[0][st - 1]), (60, 80));
    }

    fn with_8x8(pps: &mut Pps, _: &mut SliceHeader) {
        pps.transform_8x8_mode = true;
    }

    /// Decodes the CAVLC I slice data written by `data` into `f` with transform_8x8_mode_flag
    /// 1, starting at macroblock `first_mb`.
    fn run_i8(f: &mut Frame, first_mb: u32, data: impl FnOnce(&mut BitWriter)) -> Result<()> {
        let tweak = |pps: &mut Pps, h: &mut SliceHeader| {
            pps.transform_8x8_mode = true;
            h.first_mb_in_slice = first_mb;
        };
        run_inter(f, SliceType::I, [&[], &[]], tweak, data)
    }

    /// A decoded macroblock of slice 0 with the given intra modes.
    fn intra_mb(kind: MbKind, transform_8x8: bool, intra4x4_modes: [u8; 16]) -> MbInfo {
        MbInfo {
            kind,
            transform_8x8,
            intra4x4_modes,
            ..MbInfo::default()
        }
    }

    #[test]
    fn i8x8_dc_without_residual_is_flat() {
        let mut cur = frame(1, 1);
        run_i8(&mut cur, 0, |w| {
            w.ue(0); // I_NxN
            w.flag(true); // transform_size_8x8_flag
            for _ in 0..4 {
                w.flag(true); // prev_intra8x8_pred_mode_flag
            }
            w.ue(0); // intra_chroma_pred_mode
            w.ue(3); // coded_block_pattern 0
        })
        .unwrap();
        assert!(cur.planes.iter().all(|p| p.iter().all(|&v| v == 128)));
        let m = &cur.mbs[0];
        assert_eq!((m.kind, m.transform_8x8), (MbKind::I4x4, true));
        assert_eq!(m.intra4x4_modes, [2; 16]);
        assert_eq!(m.total_coeff, [0; 24]);
    }

    #[test]
    fn i8x8_mode_prediction_from_4x4_and_8x8_neighbours() {
        // The left macroblock is Intra_4x4: A of 8x8 blocks 0 and 2 is its 4x4 blocks 5, 13.
        let mut left = [7; 16];
        left[5] = 1;
        left[13] = 1;
        // The upper one is Intra_8x8 with modes 5 and 3 in its 8x8 blocks 2 and 3.
        let mut up = [7; 16];
        up[8..12].fill(5);
        up[12..].fill(3);
        let mut cur = frame(2, 2);
        cur.mbs[2] = intra_mb(MbKind::I4x4, false, left);
        cur.mbs[1] = intra_mb(MbKind::I4x4, true, up);
        run_i8(&mut cur, 3, |w| {
            w.ue(0);
            w.flag(true);
            w.flag(false); // block 0: predicted min(1, 5) = 1, rem 2 -> 3
            w.u(3, 2);
            w.flag(true); // block 1: min(3, 3)
            w.flag(true); // block 2: min(1, 3)
            w.flag(false); // block 3: min(1, 3) = 1, rem 1 -> 2
            w.u(3, 1);
            w.ue(0);
            w.ue(3);
        })
        .unwrap();
        let want = [3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2];
        assert_eq!(cur.mbs[3].intra4x4_modes, want);
    }

    #[test]
    fn i4x4_below_i8x8_reads_the_8x8_modes() {
        let mut up = [7; 16];
        up[8..12].fill(1);
        up[12..].fill(0);
        let mut cur = frame(2, 2);
        cur.mbs[2] = intra_mb(MbKind::I16x16, false, [0; 16]);
        cur.mbs[1] = intra_mb(MbKind::I4x4, true, up);
        run_i8(&mut cur, 3, |w| {
            w.ue(0);
            w.flag(false); // transform_size_8x8_flag
            for _ in 0..16 {
                w.flag(true);
            }
            w.ue(0);
            w.ue(3);
        })
        .unwrap();
        let m = &cur.mbs[3];
        assert!(!m.transform_8x8);
        assert_eq!(m.intra4x4_modes[..6], [1, 1, 1, 1, 0, 0]);
    }

    #[test]
    fn cavlc_8x8_blocks_are_interleaved() {
        // 8x8 block 1: only level4x4[4 * 1 + 1][0] = 1, the other three 4x4 blocks empty.
        let mut w = BitWriter::default();
        w.flag(true);
        w.u(2, 0b01);
        w.flag(false);
        w.flag(true);
        w.flag(true);
        w.flag(true);
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        let mut res = Residual::default();
        read_residual::<false>(&mut r, false, (0b0010, 0), Nb::default(), true, &mut res).unwrap();
        let mut want = [0i32; 64];
        want[1] = 1;
        assert_eq!(res.luma8[1], want);
        assert_eq!(res.luma8[0], [0; 64]);
        assert_eq!(res.tc[4..8], [0, 1, 0, 0]);
        // nC of the right neighbour reads the 4x4 count of block 5.
        let a = MbInfo {
            total_coeff: res.tc,
            ..MbInfo::default()
        };
        assert_eq!(nc::<false>(&[0; 24], Some(&a), None, 0, (0, 0)), 1);
    }

    #[test]
    fn cabac_8x8_block_count_fills_four_entries() {
        let mut e = Encoder::new(26, None);
        // levelListIdx 0 is the only and last coefficient, level 1.
        bins(&mut e, &[(402, true), (417, true), (427, false)]);
        e.bypass(false);
        e.terminate(true);
        let bytes = e.finish();
        let mut c = Cabac::new(BitReader::new(&bytes), 26, None).unwrap();
        let kind = MbKind::I4x4;
        let mut res = Residual::default();
        let nb = Nb::default();
        read_residual_cabac(&mut c, false, kind, (1, 0), nb, true, &mut res).unwrap();
        assert_eq!(res.luma8[0][..2], [1, 0]);
        assert_eq!(res.tc[..5], [1, 1, 1, 1, 0]);
        assert_eq!(res.cbf, 0xF);
    }

    #[test]
    fn inter_transform_flag_presence() {
        let (r0, r1) = (flat(1, 1, 40, 20), flat(1, 1, 80, 40));
        let lists: [&[Option<RefPic<'_>>]; 2] = [&[rp(0, &r0)], &[rp(1, &r1)]];
        let (p, b) = (SliceType::P, SliceType::B);
        // Slice type, direct_8x8_inference_flag, the ue(v) of mb_type and sub_mb_type, the
        // number of mvd components, and whether transform_size_8x8_flag is present.
        let cases: [(SliceType, bool, &[u32], usize, bool); 8] = [
            (p, true, &[0], 2, true),
            (p, true, &[3, 0, 0, 0, 0], 8, true),
            (p, true, &[3, 1, 0, 0, 0], 10, false),
            (b, true, &[22, 0, 0, 0, 0], 0, true),
            (b, false, &[22, 0, 0, 0, 0], 0, false),
            (b, false, &[22, 1, 1, 1, 1], 8, true),
            (b, true, &[0], 0, true),
            (b, false, &[0], 0, false),
        ];
        for (ty, inference, types, mvds, present) in cases {
            let mut cur = frame(1, 1);
            let l1: &[Option<RefPic<'_>>] = if ty == b { lists[1] } else { &[] };
            let data = |w: &mut BitWriter| {
                w.ue(0); // mb_skip_run
                for &t in types {
                    w.ue(t);
                }
                for _ in 0..mvds {
                    w.se(0);
                }
                w.ue(2); // coded_block_pattern 1
                if present {
                    w.flag(true);
                }
                w.se(0); // mb_qp_delta
                for _ in 0..4 {
                    w.flag(true); // TotalCoeff 0
                }
            };
            run_inter_inference(&mut cur, ty, inference, [lists[0], l1], with_8x8, data).unwrap();
            assert_eq!(cur.mbs[0].transform_8x8, present, "{types:?} {inference}");
        }
    }

    #[test]
    fn transform_flag_absent() {
        let r0 = flat(1, 1, 40, 20);
        let lists: [&[Option<RefPic<'_>>]; 2] = [&[rp(0, &r0)], &[]];
        // CodedBlockPatternLuma 0.
        let mut cur = frame(1, 1);
        run_inter(&mut cur, SliceType::P, lists, with_8x8, |w| {
            for v in [0, 0, 0, 0, 0] {
                w.ue(v); // mb_skip_run, mb_type, mvd (0, 0) as se(0), coded_block_pattern 0
            }
        })
        .unwrap();
        assert!(!cur.mbs[0].transform_8x8);
        // transform_8x8_mode_flag 0.
        let mut cur = frame(1, 1);
        run_inter(&mut cur, SliceType::P, lists, untouched, |w| {
            for v in [0, 0, 0, 0, 2, 0] {
                w.ue(v); // ..., coded_block_pattern 1, mb_qp_delta 0
            }
            for _ in 0..4 {
                w.flag(true);
            }
        })
        .unwrap();
        assert!(!cur.mbs[0].transform_8x8);
        // Intra_16x16.
        let mut cur = frame(1, 1);
        run_i8(&mut cur, 0, |w| {
            w.ue(3); // I_16x16_2_0_0
            w.ue(0);
            w.se(0);
            w.flag(true);
        })
        .unwrap();
        assert!(!cur.mbs[0].transform_8x8);
    }

    #[test]
    fn rect_blocks_equals_in_rect_for_every_partition() {
        let steps = [0, 4, 8, 12, 16];
        for (x, y, w, h) in steps.into_iter().flat_map(|x| {
            steps.into_iter().flat_map(move |y| {
                steps
                    .into_iter()
                    .flat_map(move |w| steps.into_iter().map(move |h| (x, y, w, h)))
            })
        }) {
            if x + w > 16 || y + h > 16 {
                continue;
            }
            let want = BLK_XY.iter().enumerate().fold(0u16, |m, (b, &p)| {
                m | (u16::from(in_rect((x, y, w, h), p)) << b)
            });
            assert_eq!(rect_blocks((x, y, w, h)), want, "{x} {y} {w} {h}");
        }
    }
}
