//! Parameter sets: the sequence parameter set (7.3.2.1.1) with its scaling lists (7.3.2.1.1.1)
//! and the picture parameter set (7.3.2.2).
//!
//! Only profile_idc 66, 77, 88 or 100, 4:2:0, 8 bits and one slice group are accepted.
//! Everything else is `Error::Unsupported`. Field and MBAFF coding are accepted and need
//! `direct_8x8_inference_flag` 1 (7.4.2.1.1). The VUI (E.1.1) is parsed and range checked; its colour
//! values, pic_struct_present_flag, the delay lengths of its HRD parameters and its
//! bitstream_restriction are kept.

#![allow(dead_code, reason = "read by the decoding stages of later milestones")]

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::ledger::Ledger;
use crate::limits::Limits;
use crate::{Info, Vui};

/// Table 7-3, Default_4x4_Intra, in scan (zig-zag) order as coded in the bitstream.
#[rustfmt::skip]
const DEF4_INTRA: [u8; 16] = [6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42];
/// Table 7-3, Default_4x4_Inter, in scan order.
#[rustfmt::skip]
const DEF4_INTER: [u8; 16] = [10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34];
/// Table 7-4, Default_8x8_Intra, in scan order.
#[rustfmt::skip]
const DEF8_INTRA: [u8; 64] = [
    6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25, 25,
    25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31,
    31, 31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
];
/// Table 7-4, Default_8x8_Inter, in scan order.
#[rustfmt::skip]
const DEF8_INTER: [u8; 64] = [
    9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22, 22,
    22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27,
    27, 27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
];

/// The scaling lists in force: six 4x4 lists (Y, Cb, Cr intra, then Y, Cb, Cr inter) and two 8x8
/// lists (Y intra, Y inter), each in scan order. Flat_4x4_16 and Flat_8x8_16 when no matrix is
/// sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScalingMatrix {
    pub l4: [[u8; 16]; 6],
    pub l8: [[u8; 64]; 2],
}

impl ScalingMatrix {
    const FLAT: Self = Self {
        l4: [[16; 16]; 6],
        l8: [[16; 64]; 2],
    };
}

/// A scaling list as coded: its present flag, and then either the list or the
/// useDefaultScalingMatrixFlag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Coded<const N: usize> {
    /// scaling_list_present_flag is 0: the fall-back rule applies.
    Absent,
    /// useDefaultScalingMatrixFlag: the default list of Tables 7-3 and 7-4.
    Default,
    List([u8; N]),
}

/// The coded 4x4 and 8x8 lists of a parameter set.
type Lists = ([Coded<16>; 6], [Coded<64>; 2]);

/// scaling_list() (7.3.2.1.1.1). `None` is useDefaultScalingMatrixFlag.
fn scaling_list<const N: usize>(r: &mut BitReader) -> Result<Option<[u8; N]>> {
    let mut list = [0u8; N];
    let (mut last, mut next) = (8i32, 8i32);
    for (j, slot) in list.iter_mut().enumerate() {
        if next != 0 {
            let delta = r.se_range(-128, 127, "delta_scale")?;
            next = (last + delta + 256) % 256;
            if j == 0 && next == 0 {
                return Ok(None);
            }
        }
        let v = if next == 0 { last } else { next };
        *slot = u8::try_from(v).unwrap_or(u8::MAX);
        last = v;
    }
    Ok(Some(list))
}

fn coded_list<const N: usize>(r: &mut BitReader) -> Result<Coded<N>> {
    if !r.flag()? {
        return Ok(Coded::Absent);
    }
    Ok(match scaling_list::<N>(r)? {
        None => Coded::Default,
        Some(list) => Coded::List(list),
    })
}

/// Reads the six 4x4 present flags and lists, then `n8` 8x8 ones (2 in an SPS; 2 or 0 in a PPS,
/// by transform_8x8_mode_flag). 8x8 lists that are not read stay `Absent`.
fn read_lists(r: &mut BitReader, n8: usize) -> Result<Lists> {
    let mut l4 = [Coded::Absent; 6];
    let mut l8 = [Coded::Absent; 2];
    for slot in &mut l4 {
        *slot = coded_list(r)?;
    }
    for slot in l8.iter_mut().take(n8) {
        *slot = coded_list(r)?;
    }
    Ok((l4, l8))
}

/// Resolves coded lists with the fall-back rules of Table 7-2. `seq` is the sequence-level
/// matrix for rule set B (a PPS under an SPS that sends a matrix); `None` is rule set A. `group`
/// is the number of lists that share one default and one fall-back start: 3 for the 4x4 lists
/// (intra Y, Cb, Cr), 1 for the 8x8 lists.
fn resolve<const N: usize, const M: usize>(
    coded: &[Coded<N>; M],
    seq: Option<&[[u8; N]; M]>,
    group: usize,
    intra: [u8; N],
    inter: [u8; N],
) -> [[u8; N]; M] {
    let mut out = [[0u8; N]; M];
    let mut prev = [16u8; N];
    for (i, (slot, c)) in out.iter_mut().zip(coded).enumerate() {
        let default = if i < group { intra } else { inter };
        *slot = match c {
            Coded::List(list) => *list,
            Coded::Default => default,
            Coded::Absent if i.is_multiple_of(group) => {
                seq.and_then(|s| s.get(i)).copied().unwrap_or(default)
            }
            Coded::Absent => prev,
        };
        prev = *slot;
    }
    out
}

/// pic_order_cnt_type and its fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PocType {
    /// Type 0.
    Lsb { log2_max_lsb: u32 },
    /// Type 1. `offset_for_ref_frame` holds at most 255 entries.
    Cycle {
        delta_pic_order_always_zero: bool,
        offset_for_non_ref_pic: i32,
        offset_for_top_to_bottom_field: i32,
        offset_for_ref_frame: Vec<i32>,
    },
    /// Type 2.
    Frame,
}

/// A sequence parameter set, for the supported subset (4:2:0, 8 bits).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Sps {
    pub id: u8,
    pub profile_idc: u8,
    pub level_idc: u8,
    /// seq_scaling_matrix_present_flag.
    pub scaling_present: bool,
    /// The lists in force (rule set A resolved), flat when none is sent.
    pub scaling: ScalingMatrix,
    /// log2_max_frame_num_minus4 + 4, at most 16.
    pub log2_max_frame_num: u32,
    pub poc: PocType,
    pub max_num_ref_frames: u32,
    pub gaps_in_frame_num_allowed: bool,
    pub width_mbs: u32,
    /// FrameHeightInMbs (7-18): the height of the frame, also with field coding.
    pub height_mbs: u32,
    /// frame_mbs_only_flag: false allows field pictures.
    pub frame_mbs_only: bool,
    /// mb_adaptive_frame_field_flag: the frames are MBAFF. False with `frame_mbs_only`.
    pub mb_adaptive_frame_field: bool,
    pub direct_8x8_inference: bool,
    /// Frame cropping in luma samples: left, right, top, bottom.
    pub crop: [u32; 4],
    /// The byte after profile_idc: constraint_set0_flag (bit 7) to constraint_set5_flag (bit 2).
    /// constraint_set3_flag (0x10) with level_idc 11 is level 1b for profiles 66, 77 and 88.
    pub constraint_flags: u8,
    /// max_num_reorder_frames of the VUI bitstream_restriction (E.2.1), None when not sent.
    /// Output follows C.4 bumping with [`Sps::dpb_frames`]; this is informative only.
    pub max_num_reorder_frames: Option<u32>,
    /// max_dec_frame_buffering of the VUI bitstream_restriction (E.2.1), None when not sent.
    pub max_dec_frame_buffering: Option<u32>,
    /// The colour values of the VUI, None without one.
    pub vui: Option<Vui>,
    /// Some when the VUI sets pic_struct_present_flag: the bits of cpb_removal_delay and
    /// dpb_output_delay before pic_struct in a picture timing SEI (0 without HRD parameters).
    pub pic_struct_after: Option<u32>,
}

/// What is kept of vui_parameters().
#[derive(Default)]
struct VuiKept {
    vui: Option<Vui>,
    max_num_reorder_frames: Option<u32>,
    max_dec_frame_buffering: Option<u32>,
    pic_struct_after: Option<u32>,
}

impl Sps {
    /// The DPB size in frames (C.4.1, A.3.1 h, E.2.1), 1..=16: `max_dec_frame_buffering` when
    /// sent (inferred 0 for profiles 44, 86, 100, 110, 122, 244 with constraint_set3_flag,
    /// E.2.1), else MaxDpbFrames = Min(MaxDpbMbs / (PicWidthInMbs * FrameHeightInMbs), 16) with
    /// MaxDpbMbs of Table A-1 for the level (1b: level_idc 9, or 11 with constraint_set3_flag
    /// in profiles 66, 77 and 88; an unknown level gives 16), and never below
    /// Max(1, max_num_ref_frames), so that the references always fit.
    pub(crate) fn dpb_frames(&self) -> usize {
        let level_1b = self.level_idc == 9
            || (self.level_idc == 11
                && self.constraint_flags & 0x10 != 0
                && matches!(self.profile_idc, 66 | 77 | 88));
        // Table A-1, MaxDpbMbs.
        let max_dpb_mbs: Option<u64> = match self.level_idc {
            9 | 10 => Some(396),
            11 if level_1b => Some(396),
            11 => Some(900),
            12 | 13 | 20 => Some(2376),
            21 => Some(4752),
            22 | 30 => Some(8100),
            31 => Some(18000),
            32 => Some(20480),
            40 | 41 => Some(32768),
            42 => Some(34816),
            50 => Some(110_400),
            51 | 52 => Some(184_320),
            60..=62 => Some(696_320),
            _ => None,
        };
        let frames = match self.max_dec_frame_buffering {
            Some(n) => n as usize,
            // E.2.1: inferred to be 0 for the intra profiles with constraint_set3_flag.
            None if matches!(self.profile_idc, 44 | 86 | 100 | 110 | 122 | 244)
                && self.constraint_flags & 0x10 != 0 =>
            {
                0
            }
            None => max_dpb_mbs.map_or(16, |m| {
                let mbs = u64::from(self.width_mbs) * u64::from(self.height_mbs);
                usize::try_from(m / mbs.max(1)).map_or(16, |f| f.min(16))
            }),
        };
        let floor = (self.max_num_ref_frames as usize).clamp(1, 16);
        frames.min(16).max(floor)
    }

    pub(crate) fn info(&self) -> Info {
        let coded_width = self.width_mbs.saturating_mul(16);
        let coded_height = self.height_mbs.saturating_mul(16);
        let [left, right, top, bottom] = self.crop;
        Info {
            width: coded_width.saturating_sub(left).saturating_sub(right),
            height: coded_height.saturating_sub(top).saturating_sub(bottom),
            coded_width,
            coded_height,
            profile_idc: self.profile_idc,
            level_idc: self.level_idc,
            // Nothing else is accepted.
            chroma_format_idc: 1,
            bit_depth: 8,
            frame_mbs_only: self.frame_mbs_only,
            vui: self.vui,
        }
    }
}

/// hrd_parameters() (E.1.2): read and discarded, but for the bits of cpb_removal_delay plus
/// dpb_output_delay, which it returns.
fn hrd_parameters(r: &mut BitReader) -> Result<u32> {
    let cpb_cnt = r.ue_max(31, "cpb_cnt_minus1")? + 1;
    r.skip(8)?; // bit_rate_scale, cpb_size_scale
    for _ in 0..cpb_cnt {
        r.ue()?; // bit_rate_value_minus1
        r.ue()?; // cpb_size_value_minus1
        r.flag()?; // cbr_flag
    }
    r.skip(5)?; // initial_cpb_removal_delay_length_minus1
    let cpb = r.u(5)? + 1; // cpb_removal_delay_length_minus1
    let dpb = r.u(5)? + 1; // dpb_output_delay_length_minus1
    r.skip(5)?; // time_offset_length
    Ok(cpb + dpb)
}

/// vui_parameters() (E.1.1), of which the colour values, what a picture timing SEI needs and
/// the bitstream_restriction values are kept.
fn vui_parameters(r: &mut BitReader) -> Result<VuiKept> {
    // E.2.1: what an absent field is inferred to be.
    let mut vui = Vui {
        aspect_ratio_idc: 0,
        aspect_ratio: None,
        video_full_range: false,
        colour_primaries: 2,
        transfer_characteristics: 2,
        matrix_coeffs: 2,
        chroma_sample_loc_type_top: 0,
    };
    if r.flag()? {
        vui.aspect_ratio_idc = r.byte()?;
        if vui.aspect_ratio_idc == 255 {
            // Extended_SAR: sar_width, sar_height.
            vui.aspect_ratio = Some((r.u(16)? as u16, r.u(16)? as u16));
        }
    }
    if r.flag()? {
        r.flag()?; // overscan_appropriate_flag
    }
    if r.flag()? {
        r.skip(3)?; // video_format
        vui.video_full_range = r.flag()?;
        if r.flag()? {
            vui.colour_primaries = r.byte()?;
            vui.transfer_characteristics = r.byte()?;
            vui.matrix_coeffs = r.byte()?;
        }
    }
    if r.flag()? {
        vui.chroma_sample_loc_type_top = r.ue_u8(5, "chroma_sample_loc_type_top_field")?;
        r.ue_max(5, "chroma_sample_loc_type_bottom_field")?;
    }
    if r.flag()? {
        r.skip(64)?; // num_units_in_tick, time_scale
        r.flag()?; // fixed_frame_rate_flag
    }
    // E.2.2: the delay lengths are the same in both.
    let mut delays = 0;
    let nal_hrd = r.flag()?;
    if nal_hrd {
        delays = hrd_parameters(r)?;
    }
    let vcl_hrd = r.flag()?;
    if vcl_hrd {
        delays = hrd_parameters(r)?;
    }
    if nal_hrd || vcl_hrd {
        r.flag()?; // low_delay_hrd_flag
    }
    let mut kept = VuiKept {
        vui: Some(vui),
        pic_struct_after: r.flag()?.then_some(delays), // pic_struct_present_flag
        ..VuiKept::default()
    };
    if !r.flag()? {
        return Ok(kept);
    }
    r.flag()?; // motion_vectors_over_pic_boundaries_flag
    r.ue_max(16, "max_bytes_per_pic_denom")?;
    r.ue_max(16, "max_bits_per_mb_denom")?;
    r.ue_max(15, "log2_max_mv_length_horizontal")?;
    r.ue_max(15, "log2_max_mv_length_vertical")?;
    let reorder = r.ue()?;
    let buffering = r.ue_max(16, "max_dec_frame_buffering")?;
    if reorder > buffering {
        return Err(Error::InvalidData("max_num_reorder_frames"));
    }
    kept.max_num_reorder_frames = Some(reorder);
    kept.max_dec_frame_buffering = Some(buffering);
    Ok(kept)
}

/// A crop offset in crop units of `unit` luma samples as luma samples.
fn crop_samples(units: u64, unit: u64) -> Result<u32> {
    u32::try_from(units * unit).map_err(|_| Error::InvalidData("frame cropping"))
}

/// Parses seq_parameter_set_data() (7.3.2.1.1) from the RBSP of an SPS NAL unit and checks the
/// ranges of 7.4.2.1.1 and the picture size against `limits`.
pub(crate) fn parse_sps(rbsp: &[u8], limits: &Limits) -> Result<Sps> {
    let mut r = BitReader::new(rbsp);
    let profile_idc = r.byte()?;
    if !matches!(profile_idc, 66 | 77 | 88 | 100) {
        return Err(Error::Unsupported("profile_idc"));
    }
    let constraint_flags = r.byte()?; // constraint_set0..5_flag, reserved_zero_2bits
    let level_idc = r.byte()?;
    let id = r.ue_u8(31, "seq_parameter_set_id")?;

    let mut scaling_present = false;
    let mut scaling = ScalingMatrix::FLAT;
    if profile_idc == 100 {
        if r.ue_max(3, "chroma_format_idc")? != 1 {
            return Err(Error::Unsupported("chroma_format_idc"));
        }
        let luma = r.ue_max(6, "bit_depth_luma_minus8")?;
        let chroma = r.ue_max(6, "bit_depth_chroma_minus8")?;
        if luma != 0 || chroma != 0 {
            return Err(Error::Unsupported("bit depth"));
        }
        if r.flag()? {
            return Err(Error::InvalidData("qpprime_y_zero_transform_bypass_flag"));
        }
        scaling_present = r.flag()?;
        if scaling_present {
            let (l4, l8) = read_lists(&mut r, 2)?;
            scaling = ScalingMatrix {
                l4: resolve(&l4, None, 3, DEF4_INTRA, DEF4_INTER),
                l8: resolve(&l8, None, 1, DEF8_INTRA, DEF8_INTER),
            };
        }
    }

    let log2_max_frame_num = r.ue_max(12, "log2_max_frame_num_minus4")? + 4;
    let poc = match r.ue_max(2, "pic_order_cnt_type")? {
        0 => PocType::Lsb {
            log2_max_lsb: r.ue_max(12, "log2_max_pic_order_cnt_lsb_minus4")? + 4,
        },
        1 => {
            let delta_pic_order_always_zero = r.flag()?;
            let offset_for_non_ref_pic = r.se()?;
            let offset_for_top_to_bottom_field = r.se()?;
            let n = r.ue_max(255, "num_ref_frames_in_pic_order_cnt_cycle")?;
            // At most 255 entries: bounded by the syntax, covered by `ledger::SMALL`.
            let mut offset_for_ref_frame = Vec::with_capacity(n as usize);
            for _ in 0..n {
                offset_for_ref_frame.push(r.se()?);
            }
            PocType::Cycle {
                delta_pic_order_always_zero,
                offset_for_non_ref_pic,
                offset_for_top_to_bottom_field,
                offset_for_ref_frame,
            }
        }
        _ => PocType::Frame,
    };
    let max_num_ref_frames = r.ue_max(16, "max_num_ref_frames")?;
    let gaps_in_frame_num_allowed = r.flag()?;
    let width_mbs = u64::from(r.ue()?) + 1;
    let map_units = u64::from(r.ue()?) + 1; // pic_height_in_map_units_minus1
    let frame_mbs_only = r.flag()?;
    let mb_adaptive_frame_field = !frame_mbs_only && r.flag()?;
    // 7-18.
    let height_mbs = map_units * if frame_mbs_only { 1 } else { 2 };
    let direct_8x8_inference = r.flag()?;
    // 7.4.2.1.1.
    if !frame_mbs_only && !direct_8x8_inference {
        return Err(Error::InvalidData("direct_8x8_inference_flag"));
    }

    let (width, height) = (width_mbs * 16, height_mbs * 16);
    if width > u64::from(limits.max_width) {
        return Err(Error::WidthLimit);
    }
    if height > u64::from(limits.max_height) {
        return Err(Error::HeightLimit);
    }
    let pixels = width.checked_mul(height);
    if pixels.is_none_or(|p| p > limits.max_pixels) {
        return Err(Error::PixelLimit);
    }

    let mut crop = [0u32; 4];
    if r.flag()? {
        // 7.4.2.1.1: for 4:2:0, CropUnitX is 2 and CropUnitY 2, or 4 with field coding
        // (7-22). At least one sample must be left.
        let unit_y = if frame_mbs_only { 2 } else { 4 };
        let left = u64::from(r.ue()?);
        let right = u64::from(r.ue()?);
        let top = u64::from(r.ue()?);
        let bottom = u64::from(r.ue()?);
        if left + right + 1 > width / 2 || top + bottom + 1 > height / unit_y {
            return Err(Error::InvalidData("frame cropping"));
        }
        crop = [
            crop_samples(left, 2)?,
            crop_samples(right, 2)?,
            crop_samples(top, unit_y)?,
            crop_samples(bottom, unit_y)?,
        ];
    }
    let kept = if r.flag()? {
        vui_parameters(&mut r)?
    } else {
        VuiKept::default()
    };

    Ok(Sps {
        id,
        profile_idc,
        level_idc,
        scaling_present,
        scaling,
        log2_max_frame_num,
        poc,
        max_num_ref_frames,
        gaps_in_frame_num_allowed,
        width_mbs: u32::try_from(width_mbs).map_err(|_| Error::WidthLimit)?,
        height_mbs: u32::try_from(height_mbs).map_err(|_| Error::HeightLimit)?,
        frame_mbs_only,
        mb_adaptive_frame_field,
        direct_8x8_inference,
        crop,
        constraint_flags,
        max_num_reorder_frames: kept.max_num_reorder_frames,
        max_dec_frame_buffering: kept.max_dec_frame_buffering,
        vui: kept.vui,
        pic_struct_after: kept.pic_struct_after,
    })
}

/// A picture parameter set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Pps {
    pub id: u8,
    pub sps_id: u8,
    /// entropy_coding_mode_flag: true is CABAC.
    pub cabac: bool,
    pub bottom_field_pic_order_in_frame_present: bool,
    /// num_ref_idx_l0_default_active_minus1 + 1 and the same for list 1.
    pub num_ref_idx_default: [u32; 2],
    pub weighted_pred: bool,
    pub weighted_bipred_idc: u8,
    /// 26 + pic_init_qp_minus26.
    pub pic_init_qp: i32,
    /// 26 + pic_init_qs_minus26.
    pub pic_init_qs: i32,
    pub chroma_qp_index_offset: i32,
    /// Equal to `chroma_qp_index_offset` when the PPS does not carry it.
    pub second_chroma_qp_index_offset: i32,
    pub deblocking_filter_control_present: bool,
    pub constrained_intra_pred: bool,
    pub redundant_pic_cnt_present: bool,
    pub transform_8x8_mode: bool,
    /// The lists of pic_scaling_matrix_present_flag = 1, to be resolved against the SPS.
    scaling: Option<Lists>,
}

impl Pps {
    /// The scaling lists in force for this PPS under `sps` (7.4.2.2): the SPS lists when the PPS
    /// sends none, otherwise the PPS lists with fall-back rule set B when the SPS sends a
    /// matrix, set A when it does not.
    pub(crate) fn scaling_matrix(&self, sps: &Sps) -> ScalingMatrix {
        let Some((c4, c8)) = &self.scaling else {
            return sps.scaling;
        };
        let seq = sps.scaling_present.then_some(&sps.scaling);
        ScalingMatrix {
            l4: resolve(c4, seq.map(|s| &s.l4), 3, DEF4_INTRA, DEF4_INTER),
            l8: resolve(c8, seq.map(|s| &s.l8), 1, DEF8_INTRA, DEF8_INTER),
        }
    }
}

/// Parses pic_parameter_set_rbsp() (7.3.2.2) from the RBSP of a PPS NAL unit and checks the
/// ranges of 7.4.2.2. A PPS that does not carry the High profile fields (transform_8x8_mode_flag,
/// pic_scaling_matrix, second_chroma_qp_index_offset) gets their inferred values.
pub(crate) fn parse_pps(rbsp: &[u8]) -> Result<Pps> {
    let mut r = BitReader::new(rbsp);
    let id = r.ue_u8(255, "pic_parameter_set_id")?;
    let sps_id = r.ue_u8(31, "seq_parameter_set_id")?;
    let cabac = r.flag()?;
    let bottom_field_pic_order_in_frame_present = r.flag()?;
    if r.ue_max(7, "num_slice_groups_minus1")? > 0 {
        return Err(Error::Unsupported("FMO"));
    }
    let num_ref_idx_default = [
        r.ue_max(31, "num_ref_idx_l0_default_active_minus1")? + 1,
        r.ue_max(31, "num_ref_idx_l1_default_active_minus1")? + 1,
    ];
    let weighted_pred = r.flag()?;
    let weighted_bipred_idc = r.u(2)? as u8;
    if weighted_bipred_idc == 3 {
        return Err(Error::InvalidData("weighted_bipred_idc"));
    }
    let pic_init_qp = 26 + r.se_range(-26, 25, "pic_init_qp_minus26")?;
    let pic_init_qs = 26 + r.se_range(-26, 25, "pic_init_qs_minus26")?;
    let chroma_qp_index_offset = r.se_range(-12, 12, "chroma_qp_index_offset")?;
    let deblocking_filter_control_present = r.flag()?;
    let constrained_intra_pred = r.flag()?;
    let redundant_pic_cnt_present = r.flag()?;
    let mut transform_8x8_mode = false;
    let mut scaling = None;
    let mut second_chroma_qp_index_offset = chroma_qp_index_offset;
    if r.more_rbsp_data() {
        transform_8x8_mode = r.flag()?;
        if r.flag()? {
            let n8 = if transform_8x8_mode { 2 } else { 0 };
            scaling = Some(read_lists(&mut r, n8)?);
        }
        second_chroma_qp_index_offset = r.se_range(-12, 12, "second_chroma_qp_index_offset")?;
    }
    Ok(Pps {
        id,
        sps_id,
        cabac,
        bottom_field_pic_order_in_frame_present,
        num_ref_idx_default,
        weighted_pred,
        weighted_bipred_idc,
        pic_init_qp,
        pic_init_qs,
        chroma_qp_index_offset,
        second_chroma_qp_index_offset,
        deblocking_filter_control_present,
        constrained_intra_pred,
        redundant_pic_cnt_present,
        transform_8x8_mode,
        scaling,
    })
}

/// The parameter sets received so far, by id. Each stored set is charged to the ledger.
pub(crate) struct ParamSets {
    sps: [Option<Box<Sps>>; 32],
    pps: [Option<Box<Pps>>; 256],
}

impl Default for ParamSets {
    fn default() -> Self {
        Self {
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
        }
    }
}

/// Stores `v` in `slot`, charging one `T` for an empty slot (a replacement has the same size).
fn put<T>(slot: &mut Option<Box<T>>, v: T, ledger: &Ledger) -> Result<()> {
    if slot.is_none() {
        ledger.reserve(size_of::<T>())?;
    }
    *slot = Some(Box::new(v));
    Ok(())
}

impl ParamSets {
    pub(crate) fn set_sps(&mut self, sps: Sps, ledger: &Ledger) -> Result<()> {
        let slot = self
            .sps
            .get_mut(usize::from(sps.id))
            .ok_or(Error::InvalidData("seq_parameter_set_id"))?;
        put(slot, sps, ledger)
    }

    pub(crate) fn set_pps(&mut self, pps: Pps, ledger: &Ledger) -> Result<()> {
        let slot = self
            .pps
            .get_mut(usize::from(pps.id))
            .ok_or(Error::InvalidData("pic_parameter_set_id"))?;
        put(slot, pps, ledger)
    }

    pub(crate) fn sps(&self, id: u8) -> Option<&Sps> {
        self.sps.get(usize::from(id))?.as_deref()
    }

    pub(crate) fn pps(&self, id: u8) -> Option<&Pps> {
        self.pps.get(usize::from(id))?.as_deref()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::bits::BitWriter;
    use crate::ledger::SMALL;

    /// An SPS RBSP, id 3, level 40, frame_num of 4 bits, 2 reference frames. `poc_type` 0 has
    /// a 6-bit lsb; type 1 has the cycle [1, -2, 5]. `scaling` writes what follows the
    /// qpprime_y_zero_transform_bypass_flag (profile 100 only), starting with
    /// seq_scaling_matrix_present_flag.
    pub(crate) fn sps_rbsp(
        profile: u32,
        poc_type: u32,
        size_mbs: (u32, u32),
        frame_mbs_only: bool,
        crop: Option<[u32; 4]>,
        scaling: impl FnOnce(&mut BitWriter),
    ) -> Vec<u8> {
        let mut w = sps_bits(profile, poc_type, size_mbs, frame_mbs_only, crop, scaling);
        w.flag(false); // vui_parameters_present_flag
        w.finish()
    }

    /// [`sps_rbsp`] up to vui_parameters_present_flag.
    pub(crate) fn sps_bits(
        profile: u32,
        poc_type: u32,
        size_mbs: (u32, u32),
        frame_mbs_only: bool,
        crop: Option<[u32; 4]>,
        scaling: impl FnOnce(&mut BitWriter),
    ) -> BitWriter {
        let mbaff = (!frame_mbs_only).then_some(false);
        sps_coding_bits(profile, poc_type, size_mbs, mbaff, true, crop, scaling)
    }

    /// [`sps_bits`] with every coding flag: `mbaff` None is frame_mbs_only_flag 1, else it is
    /// mb_adaptive_frame_field_flag and the height of `size_mbs` is that of a field.
    pub(crate) fn sps_coding_bits(
        profile: u32,
        poc_type: u32,
        size_mbs: (u32, u32),
        mbaff: Option<bool>,
        direct_8x8: bool,
        crop: Option<[u32; 4]>,
        scaling: impl FnOnce(&mut BitWriter),
    ) -> BitWriter {
        let mut w = BitWriter::default();
        w.u(8, profile);
        w.u(8, 0);
        w.u(8, 40);
        w.ue(3);
        if profile == 100 {
            w.ue(1); // chroma_format_idc
            w.ue(0);
            w.ue(0);
            w.flag(false);
            scaling(&mut w);
        }
        w.ue(0); // log2_max_frame_num_minus4
        w.ue(poc_type);
        match poc_type {
            0 => w.ue(2),
            1 => {
                w.flag(false);
                w.se(-3);
                w.se(4);
                w.ue(3);
                for v in [1, -2, 5] {
                    w.se(v);
                }
            }
            _ => {}
        }
        w.ue(2); // max_num_ref_frames
        w.flag(false);
        w.ue(size_mbs.0 - 1);
        w.ue(size_mbs.1 - 1);
        w.flag(mbaff.is_none()); // frame_mbs_only_flag
        if let Some(mbaff) = mbaff {
            w.flag(mbaff);
        }
        w.flag(direct_8x8); // direct_8x8_inference_flag
        match crop {
            Some(c) => {
                w.flag(true);
                for v in c {
                    w.ue(v);
                }
            }
            None => w.flag(false),
        }
        w
    }

    /// A PPS RBSP: 3 reference indices by default for list 0, pic_init_qp 23, chroma offset 2,
    /// deblocking control present. `tail` writes what follows redundant_pic_cnt_present_flag.
    pub(crate) fn pps_rbsp(
        ids: (u32, u32),
        cabac: bool,
        slice_groups_minus1: u32,
        weighted_pred: bool,
        tail: impl FnOnce(&mut BitWriter),
    ) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(ids.0);
        w.ue(ids.1);
        w.flag(cabac);
        w.flag(false);
        w.ue(slice_groups_minus1);
        w.ue(2);
        w.ue(0);
        w.flag(weighted_pred);
        w.u(2, 0);
        w.se(-3);
        w.se(0);
        w.se(2);
        w.flag(true);
        w.flag(false);
        w.flag(false);
        tail(&mut w);
        w.finish()
    }

    /// Writes the delta_scale values of a list that starts with `vals`.
    fn put_list(w: &mut BitWriter, vals: &[u8]) {
        let mut last = 8i32;
        for &v in vals {
            w.se((i32::from(v) - last + 128).rem_euclid(256) - 128);
            last = i32::from(v);
        }
    }

    /// seq_scaling_matrix_present_flag and its lists: 0 is [20, 24, 24, ...], 1 absent, 2 uses
    /// the default, 3 to 5 absent, 6 is 1..=64, 7 absent.
    fn seq_matrix(w: &mut BitWriter) {
        w.flag(true);
        w.flag(true);
        put_list(w, &[20, 24]);
        w.se(-24);
        w.flag(false);
        w.flag(true);
        w.se(-8);
        for _ in 0..3 {
            w.flag(false);
        }
        w.flag(true);
        put_list(w, &ramp());
        w.flag(false);
    }

    fn ramp() -> [u8; 64] {
        let mut a = [0u8; 64];
        for (v, slot) in (1u8..).zip(a.iter_mut()) {
            *slot = v;
        }
        a
    }

    fn no_matrix(w: &mut BitWriter) {
        w.flag(false);
    }

    fn parse(rbsp: &[u8]) -> Result<Sps> {
        parse_sps(rbsp, &Limits::default())
    }

    /// A baseline SPS of the given size in macroblocks.
    fn baseline(size_mbs: (u32, u32), crop: Option<[u32; 4]>) -> Vec<u8> {
        sps_rbsp(66, 0, size_mbs, true, crop, no_matrix)
    }

    #[test]
    fn baseline_sps() {
        let sps = parse(&baseline((11, 9), None)).unwrap();
        assert_eq!((sps.id, sps.profile_idc, sps.level_idc), (3, 66, 40));
        assert_eq!(sps.log2_max_frame_num, 4);
        assert_eq!(sps.poc, PocType::Lsb { log2_max_lsb: 6 });
        assert_eq!(sps.max_num_ref_frames, 2);
        assert!(sps.direct_8x8_inference);
        assert!(!sps.gaps_in_frame_num_allowed);
        assert!(!sps.scaling_present);
        assert_eq!(sps.scaling, ScalingMatrix::FLAT);
        assert_eq!(sps.crop, [0; 4]);
        let want = Info {
            width: 176,
            height: 144,
            coded_width: 176,
            coded_height: 144,
            profile_idc: 66,
            level_idc: 40,
            chroma_format_idc: 1,
            bit_depth: 8,
            frame_mbs_only: true,
            vui: None,
        };
        assert_eq!(sps.info(), want);
    }

    #[test]
    fn poc_types() {
        let sps = parse(&sps_rbsp(77, 1, (11, 9), true, None, no_matrix)).unwrap();
        let want = PocType::Cycle {
            delta_pic_order_always_zero: false,
            offset_for_non_ref_pic: -3,
            offset_for_top_to_bottom_field: 4,
            offset_for_ref_frame: vec![1, -2, 5],
        };
        assert_eq!(sps.poc, want);
        let sps = parse(&sps_rbsp(88, 2, (11, 9), true, None, no_matrix)).unwrap();
        assert_eq!(sps.poc, PocType::Frame);
    }

    #[test]
    fn cropping() {
        let rbsp = sps_rbsp(100, 0, (120, 68), true, Some([0, 0, 0, 4]), no_matrix);
        let sps = parse(&rbsp).unwrap();
        assert_eq!(sps.crop, [0, 0, 0, 8]);
        let info = sps.info();
        assert_eq!((info.coded_width, info.coded_height), (1920, 1088));
        assert_eq!((info.width, info.height), (1920, 1080));
        // Two columns are left: 176 - 2 * 43 - 2 * 44.
        let sps = parse(&baseline((11, 9), Some([43, 44, 0, 0]))).unwrap();
        assert_eq!(sps.info().width, 2);
        // No column is left.
        let bad = baseline((11, 9), Some([44, 44, 0, 0]));
        let err = parse(&bad).unwrap_err();
        assert_eq!(err, Error::InvalidData("frame cropping"));
    }

    #[test]
    fn field_coding_sps() {
        // A Main profile SPS with frame_mbs_only_flag 0 and fields of 11 x 9 macroblocks.
        let field_coding = |mbaff, direct_8x8, crop| {
            let mut w = sps_coding_bits(77, 0, (11, 9), Some(mbaff), direct_8x8, crop, no_matrix);
            w.flag(false); // vui_parameters_present_flag
            w.finish()
        };
        for mbaff in [false, true] {
            let sps = parse(&field_coding(mbaff, true, None)).unwrap();
            assert!(!sps.frame_mbs_only);
            assert!(!sps.info().frame_mbs_only);
            assert_eq!(sps.mb_adaptive_frame_field, mbaff);
            assert_eq!((sps.width_mbs, sps.height_mbs), (11, 18));
            assert_eq!(sps.info().coded_height, 288);
        }
        // CropUnitY is 4, CropUnitX stays 2.
        let sps = parse(&field_coding(false, true, Some([1, 2, 3, 4]))).unwrap();
        assert_eq!(sps.crop, [2, 4, 12, 16]);
        // 72 crop units high: 71 may go, not 72.
        assert!(parse(&field_coding(false, true, Some([0, 0, 35, 36]))).is_ok());
        let err = parse(&field_coding(false, true, Some([0, 0, 36, 36]))).unwrap_err();
        assert_eq!(err, Error::InvalidData("frame cropping"));
        let err = parse(&field_coding(false, false, None)).unwrap_err();
        assert_eq!(err, Error::InvalidData("direct_8x8_inference_flag"));
        // The limits are on the frame, not on the field.
        let short = Limits {
            max_height: 287,
            ..Limits::default()
        };
        let err = parse_sps(&field_coding(false, true, None), &short).unwrap_err();
        assert_eq!(err, Error::HeightLimit);
    }

    #[test]
    fn scaling_lists_with_fall_back_rule_a() {
        let sps = parse(&sps_rbsp(100, 0, (11, 9), true, None, seq_matrix)).unwrap();
        assert!(sps.scaling_present);
        let mut list0 = [24u8; 16];
        list0[0] = 20;
        let l4 = sps.scaling.l4;
        assert_eq!(l4[0], list0);
        // Absent and not the first of its group: the previous list.
        assert_eq!(l4[1], list0);
        // useDefaultScalingMatrixFlag.
        assert_eq!(l4[2], DEF4_INTRA);
        // Absent, first of the inter group: the rule set A default.
        assert_eq!(l4[3], DEF4_INTER);
        assert_eq!(l4[4], DEF4_INTER);
        assert_eq!(l4[5], DEF4_INTER);
        assert_eq!(sps.scaling.l8[0], ramp());
        assert_eq!(sps.scaling.l8[1], DEF8_INTER);
    }

    #[test]
    fn default_tables_have_the_spec_ends() {
        assert_eq!((DEF4_INTRA[0], DEF4_INTRA[15]), (6, 42));
        assert_eq!((DEF4_INTER[0], DEF4_INTER[15]), (10, 34));
        assert_eq!((DEF8_INTRA[0], DEF8_INTRA[63]), (6, 42));
        assert_eq!((DEF8_INTER[0], DEF8_INTER[63]), (9, 35));
    }

    #[test]
    fn sps_rejections() {
        let high = sps_rbsp(110, 0, (11, 9), true, None, no_matrix);
        let err = parse(&high).unwrap_err();
        assert_eq!(err, Error::Unsupported("profile_idc"));
        let good = baseline((11, 9), None);
        assert!(parse(good.get(..4).unwrap()).is_err());
    }

    #[test]
    fn sps_limits() {
        let good = baseline((11, 9), None);
        let lim = Limits::default();
        let narrow = Limits {
            max_width: 175,
            ..lim
        };
        assert_eq!(parse_sps(&good, &narrow).unwrap_err(), Error::WidthLimit);
        let short = Limits {
            max_height: 143,
            ..lim
        };
        assert_eq!(parse_sps(&good, &short).unwrap_err(), Error::HeightLimit);
        let few = Limits {
            max_pixels: 176 * 144 - 1,
            ..lim
        };
        assert_eq!(parse_sps(&good, &few).unwrap_err(), Error::PixelLimit);
        // Exactly at the limits is accepted.
        let exact = Limits {
            max_width: 176,
            max_height: 144,
            max_pixels: 176 * 144,
            ..lim
        };
        assert!(parse_sps(&good, &exact).is_ok());
    }

    #[test]
    fn pps_fields() {
        let sps = parse(&baseline((11, 9), None)).unwrap();
        let pps = parse_pps(&pps_rbsp((7, 3), true, 0, true, |_| {})).unwrap();
        assert_eq!((pps.id, pps.sps_id), (7, 3));
        assert!(pps.cabac && pps.weighted_pred);
        assert!(pps.deblocking_filter_control_present);
        assert!(!pps.constrained_intra_pred);
        assert!(!pps.redundant_pic_cnt_present);
        assert_eq!(pps.num_ref_idx_default, [3, 1]);
        assert_eq!(pps.weighted_bipred_idc, 0);
        assert_eq!((pps.pic_init_qp, pps.pic_init_qs), (23, 26));
        assert_eq!(pps.chroma_qp_index_offset, 2);
        assert_eq!(pps.second_chroma_qp_index_offset, 2);
        assert!(!pps.transform_8x8_mode);
        assert_eq!(pps.scaling_matrix(&sps), sps.scaling);

        let high = |w: &mut BitWriter| {
            w.flag(true); // transform_8x8_mode_flag
            w.flag(false); // pic_scaling_matrix_present_flag
            w.se(-5);
        };
        let pps = parse_pps(&pps_rbsp((0, 3), false, 0, false, high)).unwrap();
        assert!(pps.transform_8x8_mode && !pps.cabac);
        assert_eq!(pps.second_chroma_qp_index_offset, -5);
    }

    #[test]
    fn pps_rejections() {
        let fmo = pps_rbsp((0, 3), false, 1, false, |_| {});
        assert_eq!(parse_pps(&fmo).unwrap_err(), Error::Unsupported("FMO"));
        let bad_sps = pps_rbsp((0, 32), false, 0, false, |_| {});
        let err = parse_pps(&bad_sps).unwrap_err();
        assert_eq!(err, Error::InvalidData("seq_parameter_set_id"));
        let good = pps_rbsp((0, 3), false, 0, false, |_| {});
        assert!(parse_pps(good.get(..3).unwrap()).is_err());
    }

    #[test]
    fn pps_scaling_lists_use_rule_a_or_b() {
        let pic = |w: &mut BitWriter| {
            w.flag(true); // transform_8x8_mode_flag
            w.flag(true); // pic_scaling_matrix_present_flag
            w.flag(true);
            put_list(w, &[30]);
            w.se(-30); // list 0 is [30, 30, ...]
            for _ in 0..7 {
                w.flag(false);
            }
            w.se(1);
        };
        let pps = parse_pps(&pps_rbsp((0, 3), false, 0, false, pic)).unwrap();
        assert_eq!(pps.second_chroma_qp_index_offset, 1);

        // The SPS sends a matrix: rule set B, absent first lists come from the SPS.
        let seq = sps_rbsp(100, 0, (11, 9), true, None, seq_matrix);
        let seq = parse(&seq).unwrap();
        let m = pps.scaling_matrix(&seq);
        assert_eq!(m.l4[0], [30; 16]);
        assert_eq!(m.l4[1], [30; 16]);
        assert_eq!(m.l4[2], [30; 16]);
        assert_eq!(m.l4[3], DEF4_INTER);
        assert_eq!(m.l8, seq.scaling.l8);

        // The SPS sends none: rule set A, absent first lists are the defaults.
        let base = parse(&baseline((11, 9), None)).unwrap();
        let m = pps.scaling_matrix(&base);
        assert_eq!(m.l4[0], [30; 16]);
        assert_eq!(m.l4[3], DEF4_INTER);
        assert_eq!(m.l8, [DEF8_INTRA, DEF8_INTER]);
    }

    #[test]
    fn param_sets_are_charged_once_per_slot() {
        let sps = parse(&baseline((11, 9), None)).unwrap();
        let pps = parse_pps(&pps_rbsp((0, 3), false, 0, false, |_| {})).unwrap();
        let ledger = Ledger::default();
        let budget = SMALL + size_of::<Sps>() + size_of::<Pps>();
        ledger.reset(budget).unwrap();
        let mut sets = ParamSets::default();
        assert!(sets.sps(3).is_none() && sets.pps(0).is_none());
        sets.set_sps(sps.clone(), &ledger).unwrap();
        sets.set_pps(pps.clone(), &ledger).unwrap();
        // Replacing a set costs nothing more.
        sets.set_sps(sps.clone(), &ledger).unwrap();
        assert_eq!(sets.sps(3), Some(&sps));
        assert_eq!(sets.pps(0), Some(&pps));
        // Another id does not fit the budget.
        let mut other = sps.clone();
        other.id = 4;
        let err = sets.set_sps(other, &ledger).unwrap_err();
        assert_eq!(err, Error::AllocLimit);
        assert!(sets.sps(4).is_none());
        assert!(sets.sps(200).is_none());
    }

    /// A baseline CIF SPS (level 3.0, poc type 2, 2 reference frames) whose VUI is `vui`.
    fn sps_with_vui(vui: impl FnOnce(&mut BitWriter)) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.u(8, 66);
        w.u(8, 0);
        w.u(8, 30);
        w.ue(0); // seq_parameter_set_id
        w.ue(0); // log2_max_frame_num_minus4
        w.ue(2); // pic_order_cnt_type
        w.ue(2); // max_num_ref_frames
        w.flag(false);
        w.ue(21);
        w.ue(17);
        w.flag(true); // frame_mbs_only_flag
        w.flag(true); // direct_8x8_inference_flag
        w.flag(false); // frame_cropping_flag
        w.flag(true); // vui_parameters_present_flag
        vui(&mut w);
        w.finish()
    }

    /// hrd_parameters() with `cpb_cnt_minus1`.
    fn hrd(w: &mut BitWriter, cpb_cnt_minus1: u32) {
        w.ue(cpb_cnt_minus1);
        w.u(4, 1);
        w.u(4, 2);
        for _ in 0..=cpb_cnt_minus1.min(31) {
            w.ue(1000);
            w.ue(2000);
            w.flag(true);
        }
        for _ in 0..4 {
            w.u(5, 23);
        }
    }

    #[test]
    fn vui_with_hrd_and_bitstream_restriction() {
        let rbsp = sps_with_vui(|w| {
            w.flag(true); // aspect_ratio_info_present_flag
            w.u(8, 255);
            w.u(16, 4);
            w.u(16, 3);
            w.flag(true); // overscan_info_present_flag
            w.flag(true);
            w.flag(true); // video_signal_type_present_flag
            w.u(3, 5);
            w.flag(false);
            w.flag(true); // colour_description_present_flag
            w.u(8, 1);
            w.u(8, 1);
            w.u(8, 1);
            w.flag(true); // chroma_loc_info_present_flag
            w.ue(1);
            w.ue(5);
            w.flag(true); // timing_info_present_flag
            w.u(32, 1001);
            w.u(32, 60_000);
            w.flag(true);
            w.flag(true); // nal_hrd_parameters_present_flag
            hrd(w, 1);
            w.flag(false); // vcl_hrd_parameters_present_flag
            w.flag(false); // low_delay_hrd_flag
            w.flag(false); // pic_struct_present_flag
            w.flag(true); // bitstream_restriction_flag
            w.flag(true);
            w.ue(2);
            w.ue(1);
            w.ue(15);
            w.ue(15);
            w.ue(1); // max_num_reorder_frames
            w.ue(4); // max_dec_frame_buffering
        });
        let sps = parse(&rbsp).unwrap();
        assert_eq!(sps.max_num_reorder_frames, Some(1));
        assert_eq!(sps.max_dec_frame_buffering, Some(4));
        assert_eq!(sps.dpb_frames(), 4);
        let vui = Vui {
            aspect_ratio_idc: 255,
            aspect_ratio: Some((4, 3)),
            video_full_range: false,
            colour_primaries: 1,
            transfer_characteristics: 1,
            matrix_coeffs: 1,
            chroma_sample_loc_type_top: 1,
        };
        assert_eq!(sps.info().vui, Some(vui));
        assert_eq!(sps.pic_struct_after, None);
    }

    #[test]
    fn vui_colour_values_and_picture_timing_lengths() {
        let rbsp = sps_with_vui(|w| {
            w.flag(false); // aspect
            w.flag(false); // overscan
            w.flag(true); // video_signal_type_present_flag
            w.u(3, 5);
            w.flag(true); // video_full_range_flag
            w.flag(true); // colour_description_present_flag
            w.u(8, 9);
            w.u(8, 16);
            w.u(8, 10);
            w.flag(false); // chroma loc
            w.flag(false); // timing
            w.flag(false); // nal hrd
            w.flag(true); // vcl_hrd_parameters_present_flag
            w.ue(0);
            w.u(8, 0);
            w.ue(0);
            w.ue(0);
            w.flag(false);
            for length_minus1 in [23, 7, 3, 24] {
                w.u(5, length_minus1);
            }
            w.flag(false); // low_delay_hrd_flag
            w.flag(true); // pic_struct_present_flag
            w.flag(false); // bitstream_restriction_flag
        });
        let sps = parse(&rbsp).unwrap();
        let vui = Vui {
            aspect_ratio_idc: 0,
            aspect_ratio: None,
            video_full_range: true,
            colour_primaries: 9,
            transfer_characteristics: 16,
            matrix_coeffs: 10,
            chroma_sample_loc_type_top: 0,
        };
        assert_eq!(sps.vui, Some(vui));
        // cpb_removal_delay of 8 bits and dpb_output_delay of 4.
        assert_eq!(sps.pic_struct_after, Some(12));
        // A VUI with nothing in it: the inferred values.
        let sps = parse(&sps_with_vui(|w| (0..9).for_each(|_| w.flag(false)))).unwrap();
        let vui = sps.vui.unwrap();
        assert!(!vui.video_full_range);
        assert_eq!(
            (
                vui.colour_primaries,
                vui.transfer_characteristics,
                vui.matrix_coeffs
            ),
            (2, 2, 2)
        );
        assert_eq!(sps.pic_struct_after, None);
    }

    #[test]
    fn vui_without_bitstream_restriction_keeps_the_level_size() {
        let rbsp = sps_with_vui(|w| {
            for _ in 0..4 {
                w.flag(false); // aspect, overscan, video signal, chroma loc
            }
            w.flag(false); // timing
            w.flag(false); // nal hrd
            w.flag(false); // vcl hrd
            w.flag(false); // pic_struct_present_flag
            w.flag(false); // bitstream_restriction_flag
        });
        let sps = parse(&rbsp).unwrap();
        let restriction = (sps.max_num_reorder_frames, sps.max_dec_frame_buffering);
        assert_eq!(restriction, (None, None));
        // Level 3.0, CIF: 8100 / 396 = 20 frames, at most 16.
        assert_eq!(sps.dpb_frames(), 16);
    }

    #[test]
    fn vui_out_of_range_or_truncated_is_invalid() {
        let cases = [
            // cpb_cnt_minus1 32.
            sps_with_vui(|w| {
                for _ in 0..5 {
                    w.flag(false);
                }
                w.flag(true); // nal_hrd_parameters_present_flag
                hrd(w, 32);
            }),
            // max_num_reorder_frames above max_dec_frame_buffering.
            sps_with_vui(|w| {
                for _ in 0..8 {
                    w.flag(false);
                }
                w.flag(true); // bitstream_restriction_flag
                w.flag(true);
                for v in [2, 1, 15, 15, 5, 4] {
                    w.ue(v);
                }
            }),
            // chroma_sample_loc_type 6.
            sps_with_vui(|w| {
                for _ in 0..3 {
                    w.flag(false);
                }
                w.flag(true);
                w.ue(6);
                w.ue(0);
            }),
            // Cut off inside the VUI.
            sps_with_vui(|w| w.flag(true)),
        ];
        for rbsp in &cases {
            assert!(matches!(parse(rbsp), Err(Error::InvalidData(_))));
        }
    }

    #[test]
    fn dpb_frames_follows_table_a1() {
        let mut sps = parse(&baseline((1, 1), None)).unwrap();
        let mut frames = |profile: u8, flags: u8, level: u8, mbs: (u32, u32), refs: u32| {
            (sps.profile_idc, sps.constraint_flags) = (profile, flags);
            (sps.level_idc, sps.max_num_ref_frames) = (level, refs);
            (sps.width_mbs, sps.height_mbs) = mbs;
            sps.dpb_frames()
        };
        // 1080p at level 4: 32768 / 8160 = 4.
        assert_eq!(frames(100, 0, 40, (120, 68), 4), 4);
        // Level 1b by level_idc 9, or by level 11 with constraint_set3_flag in the baseline.
        assert_eq!(frames(66, 0, 9, (11, 9), 1), 4);
        assert_eq!(frames(66, 0x10, 11, (11, 9), 1), 4);
        assert_eq!(frames(66, 0, 11, (11, 9), 1), 9);
        // High with constraint_set3_flag: max_dec_frame_buffering is inferred 0 (E.2.1), so the
        // floor of 1 applies.
        assert_eq!(frames(100, 0x10, 11, (11, 9), 1), 1);
        assert_eq!(frames(118, 0x10, 11, (11, 9), 1), 9);
        // An unknown level allows the most frames.
        assert_eq!(frames(66, 0, 99, (11, 9), 1), 16);
        // Never below the reference frames, and at least 1.
        assert_eq!(frames(66, 0, 10, (22, 18), 5), 5);
        assert_eq!(frames(66, 0, 10, (22, 18), 0), 1);
    }
}
