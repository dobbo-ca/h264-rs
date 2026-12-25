//! The picture under construction (coded size, before cropping) and the per-macroblock data
//! that slice decoding writes and the deblocking filter reads. A decoded frame stays in the
//! frame pool of the DPB (dpb.rs) while it is a reference or waits for output.
//!
//! Layout: three 8-bit planes, row-major with `stride[c]` samples per row. Y is
//! `16 * width_mbs` by `16 * height_mbs` samples; Cb and Cr are `8 * width_mbs` by
//! `8 * height_mbs` (4:2:0). `mbs` holds one [`MbInfo`] per macroblock in raster order: the
//! record at index `i` is for column `i % width_mbs`, row `i / width_mbs`, and `i` is CurrMbAddr
//! (6.4.1) except in MBAFF frames; a frame woven from fields is different ([`Frame::weave`]).
//! Every buffer is charged to the ledger in [`Frame::new`] and released when the frame drops.

use crate::error::{Error, Result};
use crate::ledger::{Held, Ledger};
use crate::sei::Sei;
use crate::{Info, Picture, Plane};
use std::sync::Arc;

/// 6.4.3 (Figure 6-10): the upper-left luma sample `(x, y)` of the 4x4 block luma4x4BlkIdx
/// inside its macroblock. The first four entries are also the chroma 4x4 blocks
/// chroma4x4BlkIdx 0..=3 of an 8x8 chroma block (6.4.7, 4:2:0).
pub(crate) const BLK_XY: [(usize, usize); 16] = [
    (0, 0),
    (4, 0),
    (0, 4),
    (4, 4),
    (8, 0),
    (12, 0),
    (8, 4),
    (12, 4),
    (0, 8),
    (4, 8),
    (0, 12),
    (4, 12),
    (8, 8),
    (12, 8),
    (8, 12),
    (12, 12),
];

/// 6.4.13.1: luma4x4BlkIdx of the 4x4 block holding luma sample `(x, y)` of a macroblock,
/// `x` and `y` in 0..16. The inverse of [`BLK_XY`].
pub(crate) fn blk_at(x: usize, y: usize) -> usize {
    8 * (y / 8) + 4 * (x / 8) + 2 * ((y % 8) / 4) + (x % 8) / 4
}

/// How a macroblock was coded, as far as prediction, nC and deblocking need to know.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum MbKind {
    /// Not decoded (yet): not available for prediction or nC, and left alone by the
    /// deblocking filter.
    #[default]
    NotDecoded,
    /// I_NxN (Table 7-11): Intra_4x4, or Intra_8x8 when [`MbInfo::transform_8x8`] is set. Every
    /// rule that says "I_NxN" (CABAC mb_type and intra_chroma_pred_mode contexts) reads this.
    I4x4,
    /// I_16x16_* (Intra_16x16).
    I16x16,
    /// I_PCM.
    Pcm,
    /// An Inter macroblock: P_L0_16x16, P_L0_L0_16x8, P_L0_L0_8x16, P_8x8, P_8x8ref0, P_Skip,
    /// or a B macroblock type 0..=22 of Table 7-14 or B_Skip. Its motion is in [`MbInfo::mv`],
    /// [`MbInfo::ref_idx`], [`MbInfo::ref_id`] and the `_l1` fields.
    Inter,
}

impl MbKind {
    /// Coded in an intra prediction mode.
    pub(crate) fn is_intra(self) -> bool {
        matches!(self, Self::I4x4 | Self::I16x16 | Self::Pcm)
    }
}

/// What later macroblocks and the deblocking filter need from a decoded macroblock. mb.rs
/// writes the whole record once the macroblock is decoded; until then `kind` is NotDecoded and
/// the other fields may be left from an earlier picture, so every reader checks `kind` first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MbInfo {
    pub kind: MbKind,
    /// Number of the slice in its picture, 0, 1, ... in decoding order. Two macroblocks are in
    /// the same slice when this is equal.
    pub slice: u32,
    /// qPp / qPq of the luma deblocking filter (8.7.2): QPY of the macroblock, 0 for I_PCM.
    /// This is not QPY,PRED for the next macroblock: after an I_PCM macroblock that stays the
    /// QPY before it (mb_qp_delta is inferred 0, 7.4.5); mb.rs keeps it in a local. A P_Skip
    /// macroblock has QPY = QPY,PRED.
    pub qp_y: u8,
    /// qPp / qPq of the chroma deblocking filter: QPC of Cb and Cr (8.5.8, Table 8-15)
    /// derived from `qp_y` (so from 0 for I_PCM) with chroma_qp_index_offset and
    /// second_chroma_qp_index_offset.
    pub qp_c: [u8; 2],
    /// Intra4x4PredMode (0..=8) by luma4x4BlkIdx. Meaningful only when `kind` is I4x4; 8.3.1.1
    /// uses 2 (DC) for a neighbour of any other kind. For Intra_8x8 (I4x4 with `transform_8x8`)
    /// every entry holds Intra8x8PredMode[luma4x4BlkIdx / 4], so 8.3.1.1
    /// (Intra8x8PredMode[luma4x4BlkIdxN >> 2]) and 8.3.2.1 (8-72: Intra4x4PredMode[
    /// luma8x8BlkIdxN * 4 + n] of an Intra_4x4 neighbour, the same entry of an Intra_8x8 one)
    /// are plain reads.
    pub intra4x4_modes: [u8; 16],
    /// TotalCoeff(coeff_token) of each 4x4 block, for nC (9.2.1) and the bS of inter edges
    /// (8.7.2.1: non-zero coefficients <=> TotalCoeff > 0): luma by luma4x4BlkIdx at 0..16 (the
    /// Intra16x16ACLevel block for I16x16; the DC block is not counted), Cb by chroma4x4BlkIdx
    /// at 16..20, Cr at 20..24 (the AC blocks). 0 for a block that was not coded (all of
    /// P_Skip); 16 in every entry for I_PCM. With `transform_8x8`: CAVLC stores the TotalCoeff of
    /// each of the four interleaved 4x4 blocks (level4x4[4 * i8x8 + i4x4], 7.3.5.3.1) at its
    /// luma4x4BlkIdx; CABAC stores the number of non-zero levels of the 8x8 block (0..=64) in
    /// all four entries of that block. Either way the 8x8 block has non-zero coefficients
    /// (bS 2) when any of its four entries is > 0.
    pub total_coeff: [u8; 24],
    /// disable_deblocking_filter_idc of the slice (0, 1 or 2).
    pub filter_idc: u8,
    /// FilterOffsetA = slice_alpha_c0_offset_div2 << 1 of the slice (7.4.3), -12..=12.
    pub filter_offset_a: i8,
    /// FilterOffsetB = slice_beta_offset_div2 << 1 of the slice, -12..=12.
    pub filter_offset_b: i8,
    /// mvL0 of each 4x4 luma block by luma4x4BlkIdx, `[horizontal, vertical]` in quarter luma
    /// samples (8.4.1; the chroma vector of 8.4.1.4 is the same value in eighth chroma
    /// samples). Meaningful only when `kind` is Inter (all zero otherwise); 0 where `ref_idx`
    /// is -1.
    pub mv: [[i16; 2]; 16],
    /// refIdxL0 of each 8x8 quadrant (mbPartIdx of P_8x8 = luma4x4BlkIdx / 4), 0..=15
    /// (0..=31 in field units), or -1 in a B macroblock quadrant that does not use list 0.
    /// Meaningful only when `kind` is Inter: 8.4.1.3.2 treats an intra or unavailable neighbour
    /// as refIdxL0 -1 itself, without reading this.
    pub ref_idx: [i8; 4],
    /// [`RefPic::id`] of the reference picture of each 8x8 quadrant, for the "different
    /// reference pictures" rule of the bS (8.7.2.1), which `ref_idx` cannot answer across
    /// slices whose lists differ, and for MapColToList0 when this frame is a later picture's
    /// colPic (8.4.1.2.3: RefPicList0 shall contain refPicCol, so that picture stayed in the
    /// DPB and its slot was not reused). Meaningful only where `ref_idx[q] >= 0`.
    pub ref_id: [u8; 4],
    /// The rest is the CABAC neighbour state (9.3.3.1.1), written by mb.rs for every macroblock
    /// of a CABAC slice (a CAVLC slice may leave it at the Default: its neighbours in other
    /// slices are never available). The storage conventions below make the I_PCM and P_Skip
    /// special cases of the ctxIdxInc rules fall out of plain reads; cabac_mb.rs relies on them.
    ///
    /// mb_skip_flag: the macroblock is P_Skip or B_Skip (kind Inter).
    pub skip: bool,
    /// coded_block_pattern: CodedBlockPatternLuma | CodedBlockPatternChroma << 4 (7-38). For
    /// I_16x16 derived from mb_type (Table 7-11): luma 0 or 15, chroma 0..=2. I_PCM: 47 (all
    /// luma bits, chroma 2). P_Skip: 0.
    pub cbp: u8,
    /// intra_chroma_pred_mode (0..=3) of an I_NxN or I_16x16 macroblock; 0 for every other kind.
    pub chroma_pred_mode: u8,
    /// coded_block_flag of each transform block that was decoded with coded_block_flag 1: bit
    /// luma4x4BlkIdx (0..16) for the 4x4 luma blocks (the Intra16x16ACLevel block for I_16x16),
    /// 16 + chroma4x4BlkIdx for the Cb AC blocks, 20 + chroma4x4BlkIdx for Cr AC, 24 luma DC
    /// (Intra16x16DCLevel), 25 Cb DC, 26 Cr DC (`cabac_mb::Block::cbf_bit`). A block that was
    /// not parsed (cbp bit clear, not I_16x16, ...) has 0. I_PCM: all 27 bits set. P_Skip: 0.
    /// With `transform_8x8` an 8x8 luma block whose CodedBlockPatternLuma bit is set has an
    /// inferred coded_block_flag 1 (4:2:0: 7.3.5.3.3, 7.4.5.3.3) and sets the bits of its four 4x4
    /// blocks: a 4x4 block of a later neighbour then reads the 8x8 block it lies in
    /// (9.3.3.1.1.9, ctxBlockCat 1 and 2).
    pub cbf: u32,
    /// Abs(mvd_l0) by luma4x4BlkIdx, `[horizontal, vertical]`, saturated to 255 (9.3.3.1.1.7
    /// compares only with 2 and 32). Every 4x4 block of a partition holds that partition's mvd;
    /// 0 for intra macroblocks, P_Skip, B_Skip, direct quadrants and partitions without list 0
    /// (so predModeEqualFlagN 0 of 9.3.3.1.1.7 is a plain read).
    pub mvd: [[u8; 2]; 16],
    /// mvL1 by luma4x4BlkIdx, as `mv` for list 1: 0 where `ref_idx_l1` is -1.
    pub mv_l1: [[i16; 2]; 16],
    /// refIdxL1 of each 8x8 quadrant, -1 when the quadrant does not use list 1 (predFlagL1 0).
    /// -1 is the Default, so P and intra macroblocks never write it. predFlagLX of quadrant q
    /// (8.4.1, Table 8-9) is `kind == Inter && ref_idx_lX[q] >= 0`; a B macroblock stores -1
    /// in `ref_idx` too for a quadrant without list 0.
    pub ref_idx_l1: [i8; 4],
    /// [`RefPic::id`] of the list 1 reference of each quadrant; meaningful where
    /// `ref_idx_l1[q] >= 0`.
    pub ref_id_l1: [u8; 4],
    /// Abs(mvd_l1) by luma4x4BlkIdx, as `mvd` for list 1.
    pub mvd_l1: [[u8; 2]; 16],
    /// Bit q set when 8x8 quadrant q was predicted in direct mode (8.4.1.2): all four for B_Skip
    /// and B_Direct_16x16, the B_Direct_8x8 sub-macroblocks of B_8x8. The quadrant's
    /// `ref_idx*`, `ref_id*` and `mv*` hold the derived motion; for the CABAC ref_idx context
    /// (9.3.3.1.1.6) a set bit is predModeEqualFlagN 0.
    pub direct: u8,
    /// mb_type is B_Skip or B_Direct_16x16 (condTermFlagN 0 of the B slice mb_type context,
    /// 9.3.3.1.1.3, ctxIdxOffset 27). B_Skip also sets `skip`.
    pub direct_mb: bool,
    /// transform_size_8x8_flag (7.4.5): luma residual in four 8x8 blocks (8.5.3). Set only for
    /// I_NxN (Intra_8x8) and inter macroblocks that carry the flag as 1; false for every other
    /// macroblock (Intra_16x16, I_PCM, P_Skip, B_Skip, the flag absent or 0). Read by the
    /// deblocking filter (no internal 4x4 edges, bS 2 per 8x8 block, 8.7, 8.7.2.1) and by the
    /// CABAC ctxIdxInc of transform_size_8x8_flag (9.3.3.1.1.10).
    pub transform_8x8: bool,
    /// mb_field_decoding_flag, or field_pic_flag where that is absent (7.4.4): in an MBAFF frame
    /// a field macroblock, whose vectors and reference indices count in field units.
    pub field: bool,
}

impl Default for MbInfo {
    fn default() -> Self {
        Self {
            kind: MbKind::NotDecoded,
            slice: 0,
            qp_y: 0,
            qp_c: [0; 2],
            intra4x4_modes: [0; 16],
            total_coeff: [0; 24],
            filter_idc: 0,
            filter_offset_a: 0,
            filter_offset_b: 0,
            mv: [[0; 2]; 16],
            ref_idx: [0; 4],
            ref_id: [0; 4],
            skip: false,
            cbp: 0,
            chroma_pred_mode: 0,
            cbf: 0,
            mvd: [[0; 2]; 16],
            mv_l1: [[0; 2]; 16],
            ref_idx_l1: [-1; 4],
            ref_id_l1: [0; 4],
            mvd_l1: [[0; 2]; 16],
            direct: 0,
            direct_mb: false,
            transform_8x8: false,
            field: false,
        }
    }
}

impl MbInfo {
    /// mvLX by luma4x4BlkIdx: `mv` for `list` 0, `mv_l1` otherwise.
    pub(crate) fn mv_lx(&self, list: usize) -> &[[i16; 2]; 16] {
        match list {
            0 => &self.mv,
            _ => &self.mv_l1,
        }
    }

    /// refIdxLX by 8x8 quadrant: `ref_idx` for `list` 0, `ref_idx_l1` otherwise.
    pub(crate) fn ref_idx_lx(&self, list: usize) -> &[i8; 4] {
        match list {
            0 => &self.ref_idx,
            _ => &self.ref_idx_l1,
        }
    }

    /// [`RefPic::id`] of list `list` by 8x8 quadrant.
    pub(crate) fn ref_id_lx(&self, list: usize) -> &[u8; 4] {
        match list {
            0 => &self.ref_id,
            _ => &self.ref_id_l1,
        }
    }

    /// Abs(mvd_lX) by luma4x4BlkIdx.
    pub(crate) fn mvd_lx(&self, list: usize) -> &[[u8; 2]; 16] {
        match list {
            0 => &self.mvd,
            _ => &self.mvd_l1,
        }
    }
}

/// One entry of RefPicList0 or RefPicList1 as the macroblock layer sees it (8.4.2.1).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RefPic<'a> {
    /// `slot << 2 | parity`: the pool slot of the frame in the DPB, and 0 for the whole frame,
    /// 1 for its top field or 2 for its bottom field. Equal ids are the same picture, unique
    /// among the pictures in the DPB while the current picture is decoded. A second field may
    /// refer to the first field of its own frame.
    pub id: u8,
    /// The decoded and deblocked frame. Its size equals the current frame's (reflist.rs
    /// checks this when it builds the list).
    pub frame: &'a Frame,
    /// TopFieldOrderCnt and BottomFieldOrderCnt of the frame as the DPB holds them now
    /// (`dpb::Entry::poc`: relative to itself after its own mmco5). [`RefPic::poc`] is the one of
    /// the picture referred to.
    pub field_poc: [i32; 2],
    /// Marked "used for long-term reference" now (colZeroFlag of 8.4.1.2.2, the long-term
    /// rules of 8.4.1.2.3 and 8.4.3).
    pub long_term: bool,
}

impl RefPic<'_> {
    /// PicOrderCnt of the frame or field (8-1), for DiffPicOrderCnt in temporal direct (8-201,
    /// 8-202) and implicit weights (8.4.3).
    pub(crate) fn poc(&self) -> i32 {
        let [top, bottom] = self.field_poc;
        match self.id & 3 {
            1 => top,
            2 => bottom,
            _ => top.min(bottom),
        }
    }
}

/// A decoded picture or the picture under construction, before cropping.
#[derive(Debug)]
pub(crate) struct Frame {
    /// PicWidthInMbs.
    pub width_mbs: usize,
    /// FrameHeightInMbs.
    pub height_mbs: usize,
    /// Y, Cb and Cr samples (all 0 in a new frame; a reused one keeps the old samples until
    /// they are decoded over or [`Frame::zero_undecoded`] clears them).
    pub planes: [Vec<u8>; 3],
    /// Samples per row: `16 * width_mbs`, then `8 * width_mbs` for Cb and Cr.
    pub stride: [usize; 3],
    /// One record per macroblock, in raster order (see the module docs).
    pub mbs: Vec<MbInfo>,
    /// [`Frame::weave`] made this frame from fields: `mbs` holds the records of each field in one
    /// half, not by CurrMbAddr of a frame.
    pub woven: bool,
    /// The picture was decoded as an MBAFF frame: `mbs` holds each macroblock pair in two rows
    /// of the raster, with [`MbInfo::field`] per pair.
    pub mbaff: bool,
    /// The caller's tag of the access unit that decoded the picture ([`crate::Decoder::push`]),
    /// 0 for NAL units pushed one by one.
    pub tag: u64,
    /// The SEI messages of the picture, until [`Frame::output`] takes them.
    pub sei: Option<Sei>,
    _held: Held,
}

/// A vector of `len` copies of `v`, or [`Error::OutOfMemory`].
fn filled<T: Clone>(len: usize, v: T) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
    out.resize(len, v);
    Ok(out)
}

impl Frame {
    /// A frame of `width_mbs` x `height_mbs` macroblocks (from the SPS, already checked against
    /// the limits), charged to `ledger` until it drops.
    pub(crate) fn new(width_mbs: u32, height_mbs: u32, ledger: &Arc<Ledger>) -> Result<Self> {
        let (w, h) = (width_mbs as usize, height_mbs as usize);
        let n = w.checked_mul(h).ok_or(Error::PixelLimit)?;
        // 256 luma and 2 x 64 chroma samples and one record per macroblock.
        let per_mb = 384 + size_of::<MbInfo>();
        let bytes = n.checked_mul(per_mb).ok_or(Error::PixelLimit)?;
        let held = ledger.charge(bytes)?;
        let (luma, chroma) = (n * 256, n * 64);
        Ok(Self {
            width_mbs: w,
            height_mbs: h,
            planes: [filled(luma, 0)?, filled(chroma, 0)?, filled(chroma, 0)?],
            stride: [16 * w, 8 * w, 8 * w],
            mbs: filled(n, MbInfo::default())?,
            woven: false,
            mbaff: false,
            tag: 0,
            sei: None,
            _held: held,
        })
    }

    /// `old` with every macroblock NotDecoded when it has the size `width_mbs` x `height_mbs`
    /// (its samples and the other `MbInfo` fields stay), else a new frame, `old` freed first.
    pub(crate) fn recycle(
        old: Option<Self>,
        width_mbs: u32,
        height_mbs: u32,
        ledger: &Arc<Ledger>,
    ) -> Result<Self> {
        let (w, h) = (width_mbs as usize, height_mbs as usize);
        match old {
            Some(mut f) if f.width_mbs == w && f.height_mbs == h => {
                for m in &mut f.mbs {
                    m.kind = MbKind::NotDecoded;
                }
                f.woven = false;
                f.mbaff = false;
                Ok(f)
            }
            other => {
                drop(other);
                Self::new(width_mbs, height_mbs, ledger)
            }
        }
    }

    /// Weaves `field`, the half-height frame of the field `parity` (1 top, 2 bottom), into this
    /// frame: its rows into every other row, its records into the first (top) or second half of
    /// `mbs`, its SEI messages after those here. With `first` (the first field) the rows of the
    /// other field get a copy of the row beside them, which stays when the frame keeps one field
    /// (docs/decisions/0004), and its SEI messages replace those here.
    pub(crate) fn weave(&mut self, field: &mut Self, parity: u8, first: bool) -> Result<()> {
        if self.stride != field.stride {
            return Err(Error::InvalidData("field size"));
        }
        let bottom = parity == 2;
        for ((dst, src), &stride) in self.planes.iter_mut().zip(&field.planes).zip(&field.stride) {
            for (pair, row) in dst
                .chunks_exact_mut(2 * stride)
                .zip(src.chunks_exact(stride))
            {
                let (upper, lower) = pair.split_at_mut(stride);
                if first || !bottom {
                    upper.copy_from_slice(row);
                }
                if first || bottom {
                    lower.copy_from_slice(row);
                }
            }
        }
        self.woven = true;
        let n = field.mbs.len();
        let at = if bottom { n } else { 0 };
        if let Some(mbs) = self.mbs.get_mut(at..at + n) {
            mbs.copy_from_slice(&field.mbs);
        }
        let more = field.sei.take();
        if first || self.sei.is_none() {
            self.sei = more;
        } else if let (Some(have), Some(more)) = (&mut self.sei, more) {
            have.msgs
                .try_reserve(more.msgs.len())
                .map_err(|_| Error::OutOfMemory)?;
            have.held.absorb(more.held);
            have.msgs.extend(more.msgs);
        }
        Ok(())
    }

    /// The macroblock at column `x`, row `y`, or None outside the picture.
    pub(crate) fn mb(&self, x: usize, y: usize) -> Option<&MbInfo> {
        if x >= self.width_mbs {
            return None;
        }
        let i = y.checked_mul(self.width_mbs)?.checked_add(x)?;
        self.mbs.get(i)
    }

    /// The neighbour at offset `(dx, dy)` of the macroblock at `(x, y)` when it is available in
    /// the sense of 6.4.8 for a macroblock of slice `slice`: inside the picture, decoded, and in
    /// the same slice. mbAddrA is `(-1, 0)`, B `(0, -1)`, C `(1, -1)`, D `(-1, -1)` (6.4.9).
    pub(crate) fn avail<const MBAFF: bool>(
        &self,
        x: usize,
        y: usize,
        dx: isize,
        dy: isize,
        slice: u32,
    ) -> Option<&MbInfo> {
        let nx = x.checked_add_signed(dx)?;
        let ny = y.checked_add_signed(dy)?;
        let m = self.mb(nx, ny)?;
        if m.kind == MbKind::NotDecoded || m.slice != slice {
            return None;
        }
        Some(m)
    }

    /// Zeroes the samples of every macroblock still NotDecoded, at the end of a picture: a
    /// reused frame holds the samples of an earlier picture there.
    pub(crate) fn zero_undecoded(&mut self) {
        let width = self.width_mbs.max(1);
        for (addr, m) in self.mbs.iter().enumerate() {
            if m.kind != MbKind::NotDecoded {
                continue;
            }
            let (x, y) = (addr % width, addr / width);
            for (c, (plane, stride)) in self.planes.iter_mut().zip(self.stride).enumerate() {
                let n = if c == 0 { 16 } else { 8 };
                for row in n * y..n * (y + 1) {
                    let start = row * stride + n * x;
                    if let Some(line) = plane.get_mut(start..start + n) {
                        line.fill(0);
                    }
                }
            }
        }
    }

    /// Copies the frame cropped to the conformance window (after deblocking) into an output
    /// picture. `info` is the SPS's [`Info`] (its `width` and `height` are the cropped size),
    /// `crop` the SPS's left, right, top and bottom crop in luma samples. The copy is charged
    /// to `ledger` until the returned guard drops (or is kept with [`Held::keep`]). The SEI
    /// messages move to the picture, their charge to the guard.
    pub(crate) fn output(
        &mut self,
        info: &Info,
        crop: [u32; 4],
        poc: i32,
        ledger: &Arc<Ledger>,
    ) -> Result<(Picture, Held, u64)> {
        let [left, _, top, _] = crop;
        let luma = info.width as usize * info.height as usize;
        // The samples, the three plane records and the entry in the output queue.
        let records = size_of::<(Picture, Held, u64)>() + 3 * size_of::<Plane>();
        let mut held = ledger.charge(luma + luma / 2 + records)?;
        let mut planes = Vec::with_capacity(3);
        for (c, (src, stride)) in self.planes.iter().zip(self.stride).enumerate() {
            let sub = if c == 0 { 1 } else { 2 };
            let w = (info.width / sub) as usize;
            let h = (info.height / sub) as usize;
            let x0 = (left / sub) as usize;
            let y0 = (top / sub) as usize;
            let mut data = Vec::new();
            data.try_reserve_exact(w * h)
                .map_err(|_| Error::OutOfMemory)?;
            for row in 0..h {
                let start = (y0 + row) * stride + x0;
                let Some(line) = src.get(start..start + w) else {
                    return Err(Error::InvalidData("cropping window"));
                };
                data.extend_from_slice(line);
            }
            planes.push(Plane {
                width: w as u32,
                height: h as u32,
                data,
            });
        }
        let sei = self.sei.take().map_or_else(Vec::new, |s| {
            held.absorb(s.held);
            s.msgs
        });
        let pic = Picture {
            info: info.clone(),
            planes,
            poc,
            sei,
        };
        Ok((pic, held, self.tag))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::SMALL;

    #[test]
    fn block_index_round_trips() {
        for (i, &(x, y)) in BLK_XY.iter().enumerate() {
            assert_eq!(blk_at(x, y), i);
            assert_eq!(blk_at(x + 3, y + 3), i);
        }
    }

    #[test]
    fn frame_is_charged_and_cropped() {
        let l = Arc::new(Ledger::default());
        // 2 x 1 macroblocks: 512 + 256 samples and two records.
        let need = 768 + 2 * size_of::<MbInfo>();
        l.reset(SMALL + need - 1).unwrap();
        assert_eq!(Frame::new(2, 1, &l).unwrap_err(), Error::AllocLimit);
        l.reset(SMALL + need + 4096).unwrap();
        let mut f = Frame::new(2, 1, &l).unwrap();
        assert_eq!(f.stride, [32, 16, 16]);
        for (i, s) in f.planes[0].iter_mut().enumerate() {
            *s = (i % 251) as u8;
        }
        f.mbs[0].kind = MbKind::I16x16;
        assert!(f.avail::<false>(1, 0, -1, 0, 0).is_some());
        assert!(f.avail::<false>(1, 0, -1, 0, 1).is_none());
        assert!(f.avail::<false>(0, 0, -1, 0, 0).is_none());
        assert!(f.avail::<false>(0, 0, 1, 0, 0).is_none());
        // Crop 2 left, 4 right, 2 top, 0 bottom: 26 x 14 luma, 13 x 7 chroma.
        let info = Info {
            width: 26,
            height: 14,
            coded_width: 32,
            coded_height: 16,
            profile_idc: 66,
            level_idc: 10,
            chroma_format_idc: 1,
            bit_depth: 8,
            frame_mbs_only: true,
            vui: None,
        };
        let (p, ..) = f.output(&info, [2, 4, 2, 0], 7, &l).unwrap();
        assert_eq!(p.poc, 7);
        assert_eq!((p.planes[0].width, p.planes[0].height), (26, 14));
        assert_eq!(p.planes[0].data.len(), 26 * 14);
        assert_eq!(p.planes[0].data[0], (2 * 32 + 2) as u8);
        assert_eq!((p.planes[1].width, p.planes[2].height), (13, 7));
        assert_eq!(p.planes[2].data.len(), 13 * 7);
    }
}
