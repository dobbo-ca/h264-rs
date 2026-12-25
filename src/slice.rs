//! The slice header (7.3.3) of frames and fields, with ref_pic_list_modification (7.3.3.1),
//! pred_weight_table (7.3.3.2) and dec_ref_pic_marking (7.3.3.3), and the range checks of 7.4.3.
//!
//! The decoder rejects field and MBAFF pictures after their first header is parsed. SP and SI
//! slices are `Error::Unsupported`. The lists in a header are bounded by the syntax (at most 32
//! entries each), so they are covered by `ledger::SMALL`.

#![allow(dead_code, reason = "read by the decoding stages of later milestones")]

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::ps::{ParamSets, PocType, Sps};

/// The most memory_management_control_operation values accepted in one header.
const MAX_MMCO: usize = 66;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SliceType {
    P,
    B,
    I,
}

/// One modification_of_pic_nums_idc operation (Table 7-7), with its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefMod {
    /// idc 0: subtract abs_diff_pic_num_minus1 + 1.
    Sub(u32),
    /// idc 1: add abs_diff_pic_num_minus1 + 1.
    Add(u32),
    /// idc 2: long_term_pic_num.
    Long(u32),
}

/// The weights of one reference index. A flag of 0 in the bitstream gives the default weight
/// 2^denominator and offset 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WeightEntry {
    pub luma_weight: i32,
    pub luma_offset: i32,
    pub chroma_weight: [i32; 2],
    pub chroma_offset: [i32; 2],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PredWeights {
    pub luma_log2_denom: u32,
    pub chroma_log2_denom: u32,
    /// One entry per active reference index of list 0 and list 1.
    pub lists: [Vec<WeightEntry>; 2],
}

/// One memory_management_control_operation (Table 7-9) with its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mmco {
    /// 1: mark a short-term picture unused.
    ShortUnused { diff_minus1: u32 },
    /// 2: mark a long-term picture unused.
    LongUnused { long_term_pic_num: u32 },
    /// 3: give a short-term picture a long-term index.
    ShortToLong {
        diff_minus1: u32,
        long_term_frame_idx: u32,
    },
    /// 4: set the largest long-term index (plus 1).
    MaxLongIdx { plus1: u32 },
    /// 5: mark every picture unused.
    ClearAll,
    /// 6: give the current picture a long-term index.
    CurToLong { long_term_frame_idx: u32 },
}

/// dec_ref_pic_marking() (7.3.3.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RefMarking {
    Idr {
        no_output_of_prior_pics: bool,
        long_term_reference: bool,
    },
    SlidingWindow,
    Adaptive(Vec<Mmco>),
}

/// A parsed slice header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SliceHeader {
    pub first_mb_in_slice: u32,
    pub slice_type: SliceType,
    pub pps_id: u8,
    pub idr: bool,
    pub frame_num: u32,
    /// field_pic_flag.
    pub field_pic: bool,
    /// bottom_field_flag, false in a frame.
    pub bottom_field: bool,
    pub idr_pic_id: u32,
    pub pic_order_cnt_lsb: u32,
    pub delta_pic_order_cnt_bottom: i32,
    pub delta_pic_order_cnt: [i32; 2],
    pub redundant_pic_cnt: u32,
    pub direct_spatial_mv_pred: bool,
    /// num_ref_idx_active for list 0 and list 1 (0 when the list is not used).
    pub num_ref_idx_active: [u32; 2],
    pub ref_pic_list_modification: [Vec<RefMod>; 2],
    pub pred_weights: Option<PredWeights>,
    /// None when nal_ref_idc is 0.
    pub marking: Option<RefMarking>,
    pub cabac_init_idc: u8,
    /// SliceQPY = 26 + pic_init_qp_minus26 + slice_qp_delta.
    pub slice_qp: i32,
    pub disable_deblocking_filter_idc: u8,
    pub slice_alpha_c0_offset_div2: i32,
    pub slice_beta_offset_div2: i32,
    /// Length of the header in bits: slice_data() starts at this bit position of the RBSP.
    pub header_bits: usize,
}

impl SliceHeader {
    /// The parity of the picture: 0 a frame, 1 a top field, 2 a bottom field.
    pub(crate) fn parity(&self) -> u8 {
        match (self.field_pic, self.bottom_field) {
            (false, _) => 0,
            (true, false) => 1,
            (true, true) => 2,
        }
    }
}

/// Parses the slice header in the RBSP of a slice NAL unit (nal_unit_type 1 or 5) against the
/// parameter sets in `sets`.
pub(crate) fn parse(
    rbsp: &[u8],
    nal_ref_idc: u8,
    nal_kind: u8,
    sets: &ParamSets,
) -> Result<SliceHeader> {
    let mut r = BitReader::new(rbsp);
    let idr = nal_kind == 5;
    if idr && nal_ref_idc == 0 {
        return Err(Error::InvalidData("IDR picture with nal_ref_idc 0"));
    }
    let first_mb_in_slice = r.ue()?;
    let slice_type = match r.ue_max(9, "slice_type")? % 5 {
        0 => SliceType::P,
        1 => SliceType::B,
        2 => SliceType::I,
        _ => return Err(Error::Unsupported("SP/SI slice")),
    };
    if idr && slice_type != SliceType::I {
        return Err(Error::InvalidData("IDR picture with a P or B slice"));
    }
    let pps_id = r.ue_u8(255, "pic_parameter_set_id")?;
    let pps = sets
        .pps(pps_id)
        .ok_or(Error::InvalidData("slice of a missing PPS"))?;
    let sps = sets
        .sps(pps.sps_id)
        .ok_or(Error::InvalidData("PPS of a missing SPS"))?;
    let is_b = slice_type == SliceType::B;

    let frame_num = r.u(sps.log2_max_frame_num)?;
    let field_pic = !sps.frame_mbs_only && r.flag()?;
    let bottom_field = field_pic && r.flag()?;
    // PicSizeInMbs (7-31). A field has half the frame; in an MBAFF frame first_mb_in_slice
    // counts macroblock pairs, half as many too.
    let mut addrs = u64::from(sps.width_mbs) * u64::from(sps.height_mbs);
    if field_pic || sps.mb_adaptive_frame_field {
        addrs /= 2;
    }
    if u64::from(first_mb_in_slice) >= addrs {
        return Err(Error::InvalidData("first_mb_in_slice"));
    }
    // A field doubles MaxPicNum, the LongTermPicNum range and the reference indices (7.4.3).
    let fields = 1 + u32::from(field_pic);
    let idr_pic_id = if idr {
        r.ue_max(65535, "idr_pic_id")?
    } else {
        0
    };
    let mut pic_order_cnt_lsb = 0;
    let mut delta_pic_order_cnt_bottom = 0;
    let (mut delta_pic_order_cnt0, mut delta_pic_order_cnt1) = (0, 0);
    match sps.poc {
        PocType::Lsb { log2_max_lsb } => {
            pic_order_cnt_lsb = r.u(log2_max_lsb)?;
            if pps.bottom_field_pic_order_in_frame_present && !field_pic {
                delta_pic_order_cnt_bottom = r.se()?;
            }
        }
        PocType::Cycle {
            delta_pic_order_always_zero: false,
            ..
        } => {
            delta_pic_order_cnt0 = r.se()?;
            if pps.bottom_field_pic_order_in_frame_present && !field_pic {
                delta_pic_order_cnt1 = r.se()?;
            }
        }
        _ => {}
    }
    let redundant_pic_cnt = if pps.redundant_pic_cnt_present {
        r.ue_max(127, "redundant_pic_cnt")?
    } else {
        0
    };
    let direct_spatial_mv_pred = is_b && r.flag()?;

    let (mut n0, mut n1) = (0, 0);
    if slice_type != SliceType::I {
        let [default0, default1] = pps.num_ref_idx_default;
        (n0, n1) = (default0, if is_b { default1 } else { 0 });
        let max_refs = 16 * fields;
        if r.flag()? {
            n0 = r.ue_max(max_refs - 1, "num_ref_idx_l0_active_minus1")? + 1;
            if is_b {
                n1 = r.ue_max(max_refs - 1, "num_ref_idx_l1_active_minus1")? + 1;
            }
        }
        if n0 > max_refs || n1 > max_refs {
            return Err(Error::InvalidData("num_ref_idx_active"));
        }
    }
    let mods0 = if slice_type != SliceType::I {
        ref_mods(&mut r, n0, sps, fields)?
    } else {
        Vec::new()
    };
    let mods1 = if is_b {
        ref_mods(&mut r, n1, sps, fields)?
    } else {
        Vec::new()
    };
    let explicit =
        (pps.weighted_pred && slice_type == SliceType::P) || (pps.weighted_bipred_idc == 1 && is_b);
    let pred_weights = if explicit {
        Some(pred_weight_table(&mut r, [n0, n1])?)
    } else {
        None
    };
    let marking = if nal_ref_idc != 0 {
        Some(dec_ref_pic_marking(&mut r, idr, sps, fields)?)
    } else {
        None
    };
    let cabac_init_idc = if pps.cabac && slice_type != SliceType::I {
        r.ue_u8(2, "cabac_init_idc")?
    } else {
        0
    };
    // SliceQPY is 0 to 51 for 8-bit video (7.4.3).
    let slice_qp = pps.pic_init_qp.saturating_add(r.se()?);
    if !(0..=51).contains(&slice_qp) {
        return Err(Error::InvalidData("slice_qp_delta"));
    }
    let mut disable_deblocking_filter_idc = 0;
    let (mut slice_alpha_c0_offset_div2, mut slice_beta_offset_div2) = (0, 0);
    if pps.deblocking_filter_control_present {
        disable_deblocking_filter_idc = r.ue_u8(2, "disable_deblocking_filter_idc")?;
        if disable_deblocking_filter_idc != 1 {
            slice_alpha_c0_offset_div2 = r.se_range(-6, 6, "slice_alpha_c0_offset_div2")?;
            slice_beta_offset_div2 = r.se_range(-6, 6, "slice_beta_offset_div2")?;
        }
    }
    Ok(SliceHeader {
        first_mb_in_slice,
        slice_type,
        pps_id,
        idr,
        frame_num,
        field_pic,
        bottom_field,
        idr_pic_id,
        pic_order_cnt_lsb,
        delta_pic_order_cnt_bottom,
        delta_pic_order_cnt: [delta_pic_order_cnt0, delta_pic_order_cnt1],
        redundant_pic_cnt,
        direct_spatial_mv_pred,
        num_ref_idx_active: [n0, n1],
        ref_pic_list_modification: [mods0, mods1],
        pred_weights,
        marking,
        cabac_init_idc,
        slice_qp,
        disable_deblocking_filter_idc,
        slice_alpha_c0_offset_div2,
        slice_beta_offset_div2,
        header_bits: r.pos(),
    })
}

/// ref_pic_list_modification() for one list (7.3.3.1). At most `max_ops` operations
/// (num_ref_idx_active). `fields` is 2 in a field, else 1.
fn ref_mods(r: &mut BitReader, max_ops: u32, sps: &Sps, fields: u32) -> Result<Vec<RefMod>> {
    let mut ops = Vec::new();
    if !r.flag()? {
        return Ok(ops);
    }
    let max_pic_num = fields << sps.log2_max_frame_num;
    let max_long = (fields * sps.max_num_ref_frames).saturating_sub(1);
    loop {
        let idc = r.ue_max(3, "modification_of_pic_nums_idc")?;
        let op = match idc {
            0 => RefMod::Sub(r.ue_max(max_pic_num - 1, "abs_diff_pic_num_minus1")?),
            1 => RefMod::Add(r.ue_max(max_pic_num - 1, "abs_diff_pic_num_minus1")?),
            2 => RefMod::Long(r.ue_max(max_long, "long_term_pic_num")?),
            _ => return Ok(ops),
        };
        if ops.len() >= max_ops as usize {
            return Err(Error::InvalidData("too many list modifications"));
        }
        ops.push(op);
    }
}

/// pred_weight_table() (7.3.3.2) of a 4:2:0 picture; `n` is the active size of each list.
fn pred_weight_table(r: &mut BitReader, n: [u32; 2]) -> Result<PredWeights> {
    let luma_log2_denom = r.ue_max(7, "luma_log2_weight_denom")?;
    let chroma_log2_denom = r.ue_max(7, "chroma_log2_weight_denom")?;
    let mut lists = [Vec::new(), Vec::new()];
    for (list, count) in lists.iter_mut().zip(n) {
        for _ in 0..count {
            list.push(weight_entry(r, luma_log2_denom, chroma_log2_denom)?);
        }
    }
    Ok(PredWeights {
        luma_log2_denom,
        chroma_log2_denom,
        lists,
    })
}

fn weight_entry(r: &mut BitReader, luma_denom: u32, chroma_denom: u32) -> Result<WeightEntry> {
    let mut e = WeightEntry {
        luma_weight: 1 << luma_denom,
        luma_offset: 0,
        chroma_weight: [1 << chroma_denom; 2],
        chroma_offset: [0; 2],
    };
    if r.flag()? {
        e.luma_weight = r.se_range(-128, 127, "luma_weight")?;
        e.luma_offset = r.se_range(-128, 127, "luma_offset")?;
    }
    if r.flag()? {
        for (w, o) in e.chroma_weight.iter_mut().zip(&mut e.chroma_offset) {
            *w = r.se_range(-128, 127, "chroma_weight")?;
            *o = r.se_range(-128, 127, "chroma_offset")?;
        }
    }
    Ok(e)
}

/// dec_ref_pic_marking() (7.3.3.3). `fields` is 2 in a field, else 1.
fn dec_ref_pic_marking(r: &mut BitReader, idr: bool, sps: &Sps, fields: u32) -> Result<RefMarking> {
    if idr {
        return Ok(RefMarking::Idr {
            no_output_of_prior_pics: r.flag()?,
            long_term_reference: r.flag()?,
        });
    }
    if !r.flag()? {
        return Ok(RefMarking::SlidingWindow);
    }
    let max_pic_num = fields << sps.log2_max_frame_num;
    // LongTermFrameIdx does not double in a field, LongTermPicNum does.
    let max_long = sps.max_num_ref_frames.saturating_sub(1);
    let max_long_num = (fields * sps.max_num_ref_frames).saturating_sub(1);
    let mut ops = Vec::new();
    loop {
        let op = match r.ue_max(6, "memory_management_control_operation")? {
            0 => return Ok(RefMarking::Adaptive(ops)),
            1 => Mmco::ShortUnused {
                diff_minus1: r.ue_max(max_pic_num - 1, "difference_of_pic_nums_minus1")?,
            },
            2 => Mmco::LongUnused {
                long_term_pic_num: r.ue_max(max_long_num, "long_term_pic_num")?,
            },
            3 => Mmco::ShortToLong {
                diff_minus1: r.ue_max(max_pic_num - 1, "difference_of_pic_nums_minus1")?,
                long_term_frame_idx: r.ue_max(max_long, "long_term_frame_idx")?,
            },
            4 => Mmco::MaxLongIdx {
                plus1: r.ue_max(sps.max_num_ref_frames, "max_long_term_frame_idx_plus1")?,
            },
            5 => Mmco::ClearAll,
            _ => Mmco::CurToLong {
                long_term_frame_idx: r.ue_max(max_long, "long_term_frame_idx")?,
            },
        };
        if ops.len() >= MAX_MMCO {
            return Err(Error::InvalidData("too many memory management operations"));
        }
        ops.push(op);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::bits::BitWriter;
    use crate::ledger::{Ledger, SMALL};
    use crate::ps::tests::{pps_rbsp, sps_coding_bits, sps_rbsp};
    use crate::ps::{parse_pps, parse_sps};

    /// SPS id 3 (11 x 9 macroblocks, 4-bit frame_num, 6-bit POC lsb, 2 reference frames) and
    /// PPS id 0 with the given weighted_pred_flag and entropy mode.
    pub(crate) fn test_sets(profile: u32, cabac: bool, weighted_pred: bool) -> ParamSets {
        let ledger = Ledger::default();
        ledger.reset(SMALL + (1 << 20)).unwrap();
        let sps = sps_rbsp(profile, 0, (11, 9), true, None, |w| w.flag(false));
        let pps = pps_rbsp((0, 3), cabac, 0, weighted_pred, |_| {});
        let mut sets = ParamSets::default();
        let limits = crate::Limits::default();
        sets.set_sps(parse_sps(&sps, &limits).unwrap(), &ledger)
            .unwrap();
        sets.set_pps(parse_pps(&pps).unwrap(), &ledger).unwrap();
        sets
    }

    /// The header of an IDR I slice for `test_sets`: frame_num 0, idr_pic_id 1, POC lsb 0,
    /// long_term_reference_flag set, slice_qp_delta 0, disable_deblocking_filter_idc 1.
    pub(crate) fn idr_rbsp() -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(7);
        w.ue(0);
        w.u(4, 0);
        w.ue(1);
        w.u(6, 0);
        w.flag(false);
        w.flag(true);
        w.se(0);
        w.ue(1);
        w.finish()
    }

    /// A P slice header for `test_sets(77, false, true)` exercising every optional part.
    fn p_rbsp() -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(7); // first_mb_in_slice
        w.ue(5); // slice_type: P, all slices of the picture
        w.ue(0); // pic_parameter_set_id
        w.u(4, 5); // frame_num
        w.u(6, 10); // pic_order_cnt_lsb
        w.flag(true); // num_ref_idx_active_override_flag
        w.ue(1); // num_ref_idx_l0_active_minus1
        w.flag(true); // ref_pic_list_modification_flag_l0
        w.ue(0);
        w.ue(2); // subtract 3
        w.ue(2);
        w.ue(0); // long_term_pic_num 0
        w.ue(3);
        w.ue(5); // luma_log2_weight_denom
        w.ue(4); // chroma_log2_weight_denom
        w.flag(true); // entry 0: luma weight and offset, no chroma
        w.se(10);
        w.se(-3);
        w.flag(false);
        w.flag(false); // entry 1: no luma, chroma weights and offsets
        w.flag(true);
        for v in [7, 1, -2, 4] {
            w.se(v);
        }
        w.flag(true); // adaptive_ref_pic_marking_mode_flag
        w.ue(1);
        w.ue(3);
        w.ue(3);
        w.ue(0);
        w.ue(1);
        w.ue(0);
        w.se(4); // slice_qp_delta
        w.ue(0); // disable_deblocking_filter_idc
        w.se(-2);
        w.se(3);
        w.finish()
    }

    #[test]
    fn idr_slice() {
        let sets = test_sets(66, false, false);
        let h = parse(&idr_rbsp(), 3, 5, &sets).unwrap();
        assert_eq!(h.slice_type, SliceType::I);
        assert!(h.idr);
        assert_eq!((h.first_mb_in_slice, h.pps_id, h.frame_num), (0, 0, 0));
        assert_eq!((h.idr_pic_id, h.pic_order_cnt_lsb), (1, 0));
        assert_eq!(h.num_ref_idx_active, [0, 0]);
        assert!(h.pred_weights.is_none());
        let want = RefMarking::Idr {
            no_output_of_prior_pics: false,
            long_term_reference: true,
        };
        assert_eq!(h.marking, Some(want));
        assert_eq!(h.slice_qp, 23);
        assert_eq!(h.disable_deblocking_filter_idc, 1);
        assert_eq!(h.slice_alpha_c0_offset_div2, 0);
        // 1 + 7 + 1 + 4 + 3 + 6 + 2 + 1 + 3 bits, then slice_data().
        assert_eq!(h.header_bits, 28);
    }

    #[test]
    fn p_slice_with_every_optional_part() {
        let sets = test_sets(77, false, true);
        let h = parse(&p_rbsp(), 2, 1, &sets).unwrap();
        assert_eq!(h.slice_type, SliceType::P);
        assert!(!h.idr);
        assert_eq!((h.first_mb_in_slice, h.frame_num), (7, 5));
        assert_eq!(h.pic_order_cnt_lsb, 10);
        assert_eq!(h.num_ref_idx_active, [2, 0]);
        let mods = [RefMod::Sub(2), RefMod::Long(0)];
        assert_eq!(h.ref_pic_list_modification[0], mods);
        assert!(h.ref_pic_list_modification[1].is_empty());
        let pw = h.pred_weights.unwrap();
        assert_eq!((pw.luma_log2_denom, pw.chroma_log2_denom), (5, 4));
        let e0 = WeightEntry {
            luma_weight: 10,
            luma_offset: -3,
            chroma_weight: [16, 16],
            chroma_offset: [0, 0],
        };
        let e1 = WeightEntry {
            luma_weight: 32,
            luma_offset: 0,
            chroma_weight: [7, -2],
            chroma_offset: [1, 4],
        };
        assert_eq!(pw.lists[0], [e0, e1]);
        assert!(pw.lists[1].is_empty());
        let ops = vec![
            Mmco::ShortUnused { diff_minus1: 3 },
            Mmco::ShortToLong {
                diff_minus1: 0,
                long_term_frame_idx: 1,
            },
        ];
        assert_eq!(h.marking, Some(RefMarking::Adaptive(ops)));
        assert_eq!(h.slice_qp, 27);
        assert_eq!(h.disable_deblocking_filter_idc, 0);
        assert_eq!(h.slice_alpha_c0_offset_div2, -2);
        assert_eq!(h.slice_beta_offset_div2, 3);
    }

    #[test]
    fn header_rejections() {
        let sets = test_sets(77, false, false);
        let idr = idr_rbsp();
        // SP slice: slice_type 3.
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(3);
        let err = parse(&w.finish(), 1, 1, &sets).unwrap_err();
        assert_eq!(err, Error::Unsupported("SP/SI slice"));
        // IDR NAL unit with nal_ref_idc 0.
        assert!(parse(&idr, 0, 5, &sets).is_err());
        // A P slice in an IDR NAL unit.
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(5);
        assert!(parse(&w.finish(), 1, 5, &sets).is_err());
        // Missing PPS 1.
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(7);
        w.ue(1);
        let err = parse(&w.finish(), 1, 1, &sets).unwrap_err();
        assert_eq!(err, Error::InvalidData("slice of a missing PPS"));
        // first_mb_in_slice 99 is outside the 99-macroblock picture.
        let mut w = BitWriter::default();
        w.ue(99);
        w.ue(7);
        w.ue(0);
        w.u(4, 0); // frame_num
        let err = parse(&w.finish(), 1, 1, &sets).unwrap_err();
        assert_eq!(err, Error::InvalidData("first_mb_in_slice"));
        // Every cut-off of the header fails.
        for n in 0..idr.len() {
            assert!(parse(idr.get(..n).unwrap(), 1, 5, &sets).is_err());
        }
    }

    /// Like `test_sets(77, false, false)` with frame_mbs_only_flag 0 (a frame of 11 x 18
    /// macroblocks) and bottom_field_pic_order_in_frame_present_flag set.
    fn field_sets(poc_type: u32, mbaff: bool) -> ParamSets {
        let ledger = Ledger::default();
        ledger.reset(SMALL + (1 << 20)).unwrap();
        let mut sps = sps_coding_bits(77, poc_type, (11, 9), Some(mbaff), true, None, |_| {});
        sps.flag(false); // vui_parameters_present_flag
        let mut pps = parse_pps(&pps_rbsp((0, 3), false, 0, false, |_| {})).unwrap();
        pps.bottom_field_pic_order_in_frame_present = true;
        let mut sets = ParamSets::default();
        let limits = crate::Limits::default();
        sets.set_sps(parse_sps(&sps.finish(), &limits).unwrap(), &ledger)
            .unwrap();
        sets.set_pps(pps, &ledger).unwrap();
        sets
    }

    /// A non-reference I slice header for `field_sets`. `bottom` None is a frame; `deltas`
    /// are the se(v) values of the picture order count after its lsb, if any.
    fn i_rbsp(first_mb: u32, bottom: Option<bool>, lsb: Option<u32>, deltas: &[i32]) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(first_mb);
        w.ue(7);
        w.ue(0);
        w.u(4, 0);
        w.flag(bottom.is_some()); // field_pic_flag
        if let Some(bottom) = bottom {
            w.flag(bottom);
        }
        if let Some(lsb) = lsb {
            w.u(6, lsb);
        }
        for &d in deltas {
            w.se(d);
        }
        w.se(0); // slice_qp_delta
        w.ue(1); // disable_deblocking_filter_idc
        w.finish()
    }

    /// A reference P slice header for `field_sets(0, _)`, of a bottom field or a frame, with
    /// one short-term and one long-term operation in the list modification and in the marking.
    fn p_ref_rbsp(field: bool, refs_minus1: u32, diff_minus1: u32, long_num: u32) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(5);
        w.ue(0);
        w.u(4, 5);
        w.flag(field); // field_pic_flag
        if field {
            w.flag(true); // bottom_field_flag
        }
        w.u(6, 10);
        if !field {
            w.se(0); // delta_pic_order_cnt_bottom
        }
        w.flag(true); // num_ref_idx_active_override_flag
        w.ue(refs_minus1);
        w.flag(true); // ref_pic_list_modification_flag_l0
        for v in [0, diff_minus1, 2, long_num, 3] {
            w.ue(v);
        }
        w.flag(true); // adaptive_ref_pic_marking_mode_flag
        for v in [1, diff_minus1, 2, long_num, 3, 0, 1, 0] {
            w.ue(v);
        }
        w.se(0);
        w.ue(1);
        w.finish()
    }

    #[test]
    fn field_slices_double_the_index_and_picture_number_ranges() {
        let sets = field_sets(0, false);
        // 2 reference frames and a 4-bit frame_num: the largest values of a frame, then of a
        // field.
        for (field, refs, diff, long) in [(false, 15, 15, 1), (true, 31, 31, 3)] {
            let h = parse(&p_ref_rbsp(field, refs, diff, long), 2, 1, &sets).unwrap();
            assert_eq!((h.field_pic, h.bottom_field), (field, field));
            assert_eq!(h.frame_num, 5);
            assert_eq!((h.pic_order_cnt_lsb, h.delta_pic_order_cnt_bottom), (10, 0));
            assert_eq!(h.num_ref_idx_active, [refs + 1, 0]);
            let mods = [RefMod::Sub(diff), RefMod::Long(long)];
            assert_eq!(h.ref_pic_list_modification[0], mods);
            let ops = vec![
                Mmco::ShortUnused { diff_minus1: diff },
                Mmco::LongUnused {
                    long_term_pic_num: long,
                },
                Mmco::ShortToLong {
                    diff_minus1: 0,
                    long_term_frame_idx: 1,
                },
            ];
            assert_eq!(h.marking, Some(RefMarking::Adaptive(ops)));
        }
        for (field, refs, diff, long, what) in [
            (false, 16, 0, 0, "num_ref_idx_l0_active_minus1"),
            (false, 15, 16, 0, "abs_diff_pic_num_minus1"),
            (false, 15, 0, 2, "long_term_pic_num"),
            (true, 32, 0, 0, "num_ref_idx_l0_active_minus1"),
            (true, 31, 32, 0, "abs_diff_pic_num_minus1"),
            (true, 31, 0, 4, "long_term_pic_num"),
        ] {
            let err = parse(&p_ref_rbsp(field, refs, diff, long), 2, 1, &sets).unwrap_err();
            assert_eq!(err, Error::InvalidData(what));
        }
    }

    /// The start of a P or B slice header for `field_sets(0, _)`, up to the picture order
    /// count, of a top field or a frame.
    fn inter_start(slice_type: u32, field: bool) -> BitWriter {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(slice_type);
        w.ue(0);
        w.u(4, 5);
        w.flag(field); // field_pic_flag
        if field {
            w.flag(false); // bottom_field_flag
        }
        w.u(6, 10);
        if !field {
            w.se(0); // delta_pic_order_cnt_bottom
        }
        w
    }

    #[test]
    fn field_b_slices_double_the_list_1_ranges() {
        let sets = field_sets(0, false);
        // A non-reference B slice with one short-term operation in the list 1 modification.
        let b = |field, l0_minus1, l1_minus1, diff_minus1| {
            let mut w = inter_start(6, field);
            w.flag(true); // direct_spatial_mv_pred_flag
            w.flag(true); // num_ref_idx_active_override_flag
            w.ue(l0_minus1);
            w.ue(l1_minus1);
            w.flag(false); // ref_pic_list_modification_flag_l0
            w.flag(true); // ref_pic_list_modification_flag_l1
            for v in [0, diff_minus1, 3] {
                w.ue(v);
            }
            w.se(0);
            w.ue(1);
            parse(&w.finish(), 0, 1, &sets)
        };
        let h = b(true, 31, 31, 31).unwrap();
        assert_eq!(h.num_ref_idx_active, [32, 32]);
        assert_eq!(h.ref_pic_list_modification[1], [RefMod::Sub(31)]);
        let err = Error::InvalidData("num_ref_idx_l1_active_minus1");
        assert_eq!(b(true, 31, 32, 0).unwrap_err(), err);
        assert_eq!(b(false, 15, 16, 0).unwrap_err(), err);
    }

    #[test]
    fn long_term_frame_idx_does_not_double_in_a_field() {
        let sets = field_sets(0, false);
        // 2 reference frames: index 2 is out of range in mmco 3 and mmco 6.
        for op in [&[3, 0, 2][..], &[6, 2]] {
            let mut w = inter_start(5, true);
            w.flag(false); // num_ref_idx_active_override_flag
            w.flag(false); // ref_pic_list_modification_flag_l0
            w.flag(true); // adaptive_ref_pic_marking_mode_flag
            for &v in op {
                w.ue(v);
            }
            w.ue(0);
            w.se(0);
            w.ue(1);
            let err = parse(&w.finish(), 1, 1, &sets).unwrap_err();
            assert_eq!(err, Error::InvalidData("long_term_frame_idx"));
        }
    }

    #[test]
    fn pps_default_above_16_references_needs_a_field() {
        let mut sets = field_sets(0, false);
        let mut pps = parse_pps(&pps_rbsp((0, 3), false, 0, false, |_| {})).unwrap();
        pps.bottom_field_pic_order_in_frame_present = true;
        pps.num_ref_idx_default = [17, 1];
        // A replacement is not charged to the ledger.
        sets.set_pps(pps, &Ledger::default()).unwrap();
        let p = |field| {
            let mut w = inter_start(5, field);
            w.flag(false); // num_ref_idx_active_override_flag
            w.flag(false); // ref_pic_list_modification_flag_l0
            w.se(0);
            w.ue(1);
            parse(&w.finish(), 0, 1, &sets)
        };
        assert_eq!(p(true).unwrap().num_ref_idx_active, [17, 0]);
        let err = Error::InvalidData("num_ref_idx_active");
        assert_eq!(p(false).unwrap_err(), err);
    }

    #[test]
    fn field_slices_have_no_bottom_field_order_count() {
        let sets = field_sets(0, false);
        for bottom in [false, true] {
            let h = parse(&i_rbsp(0, Some(bottom), Some(4), &[]), 0, 1, &sets).unwrap();
            assert_eq!((h.field_pic, h.bottom_field), (true, bottom));
            assert_eq!((h.pic_order_cnt_lsb, h.delta_pic_order_cnt_bottom), (4, 0));
            assert_eq!(h.slice_qp, 23);
        }
        let h = parse(&i_rbsp(0, None, Some(4), &[-2]), 0, 1, &sets).unwrap();
        assert!(!h.field_pic);
        assert_eq!(h.delta_pic_order_cnt_bottom, -2);
        // POC type 1: delta_pic_order_cnt[1] is only in a frame.
        let sets = field_sets(1, false);
        let h = parse(&i_rbsp(0, Some(true), None, &[3]), 0, 1, &sets).unwrap();
        assert_eq!(h.delta_pic_order_cnt, [3, 0]);
        let h = parse(&i_rbsp(0, None, None, &[3, -4]), 0, 1, &sets).unwrap();
        assert_eq!(h.delta_pic_order_cnt, [3, -4]);
    }

    #[test]
    fn first_mb_in_slice_counts_field_macroblocks_or_pairs() {
        let parses = |mbaff, first_mb, bottom: Option<bool>| {
            let deltas: &[i32] = if bottom.is_some() { &[] } else { &[0] };
            let rbsp = i_rbsp(first_mb, bottom, Some(0), deltas);
            parse(&rbsp, 0, 1, &field_sets(0, mbaff)).map(|h| h.first_mb_in_slice)
        };
        let err = Err(Error::InvalidData("first_mb_in_slice"));
        // A field has 99 macroblocks, the frame 198, an MBAFF frame 99 pairs.
        for (mbaff, bottom) in [(false, Some(false)), (true, Some(false)), (true, None)] {
            assert_eq!(parses(mbaff, 98, bottom), Ok(98));
            assert_eq!(parses(mbaff, 99, bottom), err);
        }
        assert_eq!(parses(false, 197, None), Ok(197));
        assert_eq!(parses(false, 198, None), err);
    }

    #[test]
    fn modification_and_marking_lists_are_bounded() {
        let sets = test_sets(77, false, false);
        // P slice, 1 active reference: a second modification operation is one too many.
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(0);
        w.ue(0);
        w.u(4, 0);
        w.u(6, 0);
        w.flag(true);
        w.ue(0);
        w.flag(true);
        for _ in 0..2 {
            w.ue(0);
            w.ue(0);
        }
        w.ue(3);
        let err = parse(&w.finish(), 0, 1, &sets).unwrap_err();
        assert_eq!(err, Error::InvalidData("too many list modifications"));
        // 67 operations of type 5 (clear all) are one too many.
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(2);
        w.ue(0);
        w.u(4, 0);
        w.u(6, 0);
        w.flag(true);
        for _ in 0..=MAX_MMCO {
            w.ue(5);
        }
        w.ue(0);
        let err = parse(&w.finish(), 1, 1, &sets).unwrap_err();
        assert_eq!(
            err,
            Error::InvalidData("too many memory management operations")
        );
    }
}
