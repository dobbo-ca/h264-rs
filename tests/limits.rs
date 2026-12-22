//! Every `Limits` field and the cancel flag, on small synthetic streams.

use h264::{Decoder, Error, Limits, Options, Picture};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    nbits: usize,
}

impl BitWriter {
    fn flag(&mut self, b: bool) {
        if self.nbits.is_multiple_of(8) {
            self.bytes.push(0);
        }
        if let Some(last) = self.bytes.last_mut() {
            *last |= (u8::from(b) << 7) >> (self.nbits % 8);
        }
        self.nbits += 1;
    }

    fn u(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            self.flag((v >> i) & 1 == 1);
        }
    }

    fn ue(&mut self, v: u32) {
        let x = v + 1;
        let len = 32 - x.leading_zeros();
        self.u(len - 1, 0);
        self.u(len, x);
    }

    fn se(&mut self, v: i32) {
        self.ue(if v > 0 {
            2 * v.unsigned_abs() - 1
        } else {
            2 * v.unsigned_abs()
        });
    }

    /// The NAL unit with a 4-byte start code: `header`, then the written bits with
    /// rbsp_trailing_bits() and emulation prevention.
    fn nal(mut self, header: u8) -> Vec<u8> {
        self.flag(true);
        let mut out = vec![0, 0, 0, 1, header];
        let mut zeros = 0;
        for b in self.bytes {
            if zeros >= 2 && b <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        out
    }
}

/// The coded size of the test streams in macroblocks: 64 x 48 luma samples.
const W: u32 = 4;
const H: u32 = 3;

/// Baseline SPS: 4-bit frame_num, POC type 0 with a 6-bit lsb, 2 reference frames.
fn sps() -> Vec<u8> {
    let mut w = BitWriter::default();
    w.u(8, 66); // profile_idc
    w.u(8, 0);
    w.u(8, 40); // level_idc
    w.ue(0); // seq_parameter_set_id
    w.ue(0); // log2_max_frame_num_minus4
    w.ue(0); // pic_order_cnt_type
    w.ue(2); // log2_max_pic_order_cnt_lsb_minus4
    w.ue(2); // max_num_ref_frames
    w.flag(false); // gaps_in_frame_num_value_allowed_flag
    w.ue(W - 1);
    w.ue(H - 1);
    w.flag(true); // frame_mbs_only_flag
    w.flag(true); // direct_8x8_inference_flag
    w.flag(false); // frame_cropping_flag
    w.flag(false); // vui_parameters_present_flag
    w.nal(0x67)
}

fn pps() -> Vec<u8> {
    let mut w = BitWriter::default();
    w.ue(0); // pic_parameter_set_id
    w.ue(0); // seq_parameter_set_id
    w.flag(false); // entropy_coding_mode_flag
    w.flag(false); // bottom_field_pic_order_in_frame_present_flag
    w.ue(0); // num_slice_groups_minus1
    w.ue(0); // num_ref_idx_l0_default_active_minus1
    w.ue(0);
    w.flag(false); // weighted_pred_flag
    w.u(2, 0); // weighted_bipred_idc
    w.se(0); // pic_init_qp_minus26
    w.se(0);
    w.se(0); // chroma_qp_index_offset
    w.flag(true); // deblocking_filter_control_present_flag
    w.flag(false); // constrained_intra_pred_flag
    w.flag(false); // redundant_pic_cnt_present_flag
    w.nal(0x68)
}

/// An IDR picture of I_16x16 DC macroblocks without coefficients.
fn idr() -> Vec<u8> {
    let mut w = BitWriter::default();
    w.ue(0); // first_mb_in_slice
    w.ue(7); // slice_type: I
    w.ue(0); // pic_parameter_set_id
    w.u(4, 0); // frame_num
    w.ue(0); // idr_pic_id
    w.u(6, 0); // pic_order_cnt_lsb
    w.flag(false); // no_output_of_prior_pics_flag
    w.flag(false); // long_term_reference_flag
    w.se(0); // slice_qp_delta
    w.ue(1); // disable_deblocking_filter_idc
    for _ in 0..W * H {
        w.ue(3); // mb_type I_16x16_2_0_0
        w.ue(0); // intra_chroma_pred_mode
        w.se(0); // mb_qp_delta
        w.flag(true); // coeff_token of the DC levels: no coefficients
    }
    w.nal(0x65)
}

/// The `i`th picture after the IDR picture: a P picture of P_Skip macroblocks.
fn p(i: u32) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.ue(0);
    w.ue(5); // slice_type: P
    w.ue(0);
    w.u(4, i % 16); // frame_num
    w.u(6, (2 * i) % 64); // pic_order_cnt_lsb
    w.flag(false); // num_ref_idx_active_override_flag
    w.flag(false); // ref_pic_list_modification_flag_l0
    w.flag(false); // adaptive_ref_pic_marking_mode_flag
    w.se(0);
    w.ue(1);
    w.ue(W * H); // mb_skip_run
    w.nal(0x41)
}

/// SPS, PPS, the IDR picture and `n - 1` P pictures.
fn stream(n: u32) -> Vec<u8> {
    let mut s = [sps(), pps(), idr()].concat();
    (1..n).for_each(|i| s.extend(p(i)));
    s
}

fn decode(stream: &[u8], limits: &Limits) -> Result<Vec<Picture>, Error> {
    h264::decode(stream, &Options::default(), limits, &AtomicBool::new(false))
}

/// Decodes `stream` with the streaming decoder, taking pictures as they come. Returns the NAL
/// units accepted, the pictures taken and the peak, or the first error with the NAL units
/// accepted before it.
fn streaming(stream: &[u8], limits: Limits) -> Result<(usize, usize, usize), (usize, Error)> {
    let cancel = AtomicBool::new(false);
    let mut dec = Decoder::new(Options::default(), limits).map_err(|e| (0, e))?;
    let (mut nals, mut pictures) = (0, 0);
    for nal in h264::nal_units(stream) {
        dec.push_nal(nal, &cancel).map_err(|e| (nals, e))?;
        nals += 1;
        pictures += std::iter::from_fn(|| dec.next_picture()).count();
    }
    dec.flush().map_err(|e| (nals, e))?;
    pictures += std::iter::from_fn(|| dec.next_picture()).count();
    Ok((nals, pictures, dec.peak_alloc()))
}

#[test]
fn the_test_stream_decodes() {
    let pictures = decode(&stream(3), &Limits::default()).unwrap();
    assert_eq!(pictures.len(), 3);
    assert_eq!((pictures[0].info.width, pictures[0].info.height), (64, 48));
}

#[test]
fn max_alloc_zero_fails_at_once() {
    let limits = Limits {
        max_alloc: 0,
        ..Limits::default()
    };
    let r = Decoder::new(Options::default(), limits);
    assert_eq!(r.err(), Some(Error::AllocLimit));
    assert_eq!(decode(&stream(1), &limits), Err(Error::AllocLimit));
}

#[test]
fn max_alloc_too_small_fails_mid_decode() {
    let (_, _, one) = streaming(&stream(1), Limits::default()).unwrap();
    let (nals, pictures, all) = streaming(&stream(20), Limits::default()).unwrap();
    assert_eq!((nals, pictures), (22, 20));
    assert!(all > one);
    // The reported peak is exactly what is needed.
    let exact = Limits {
        max_alloc: all,
        ..Limits::default()
    };
    assert_eq!(streaming(&stream(20), exact), Ok((22, 20, all)));
    let short = Limits {
        max_alloc: all - 1,
        ..Limits::default()
    };
    let (_, e) = streaming(&stream(20), short).unwrap_err();
    assert_eq!(e, Error::AllocLimit);
    // What one picture needs: SPS, PPS and the IDR picture are taken, a later one is not.
    let tight = Limits {
        max_alloc: one,
        ..Limits::default()
    };
    let (nals, e) = streaming(&stream(20), tight).unwrap_err();
    assert_eq!(e, Error::AllocLimit);
    assert!((3..22).contains(&nals));
}

#[test]
fn max_width() {
    let mut limits = Limits {
        max_width: W * 16,
        ..Limits::default()
    };
    assert!(decode(&stream(1), &limits).is_ok());
    limits.max_width -= 1;
    assert_eq!(decode(&stream(1), &limits), Err(Error::WidthLimit));
}

#[test]
fn max_height() {
    let mut limits = Limits {
        max_height: H * 16,
        ..Limits::default()
    };
    assert!(decode(&stream(1), &limits).is_ok());
    limits.max_height -= 1;
    assert_eq!(decode(&stream(1), &limits), Err(Error::HeightLimit));
}

#[test]
fn max_pixels() {
    let mut limits = Limits {
        max_pixels: u64::from(W * 16 * H * 16),
        ..Limits::default()
    };
    assert!(decode(&stream(1), &limits).is_ok());
    limits.max_pixels -= 1;
    assert_eq!(decode(&stream(1), &limits), Err(Error::PixelLimit));
}

#[test]
fn max_pictures() {
    let limits = Limits {
        max_pictures: 2,
        ..Limits::default()
    };
    assert!(decode(&stream(2), &limits).is_ok());
    let mut out = Vec::new();
    let cancel = AtomicBool::new(false);
    let r = h264::decode_into(&stream(3), &Options::default(), &limits, &cancel, &mut out);
    assert_eq!(r, Err(Error::PictureLimit));
    assert_eq!(out.len(), 2);
}

#[test]
fn the_default_limits_take_a_long_stream() {
    let (_, pictures, _) = streaming(&stream(5000), Limits::default()).unwrap();
    assert_eq!(pictures, 5000);
}

#[test]
fn cancel() {
    let cancel = AtomicBool::new(true);
    let r = h264::decode(&stream(1), &Options::default(), &Limits::default(), &cancel);
    assert_eq!(r, Err(Error::Cancelled));
    // Set between two NAL units of a streaming decode.
    cancel.store(false, Ordering::Relaxed);
    let mut dec = Decoder::new(Options::default(), Limits::default()).unwrap();
    dec.push_nal(h264::nal_units(&sps()).next().unwrap(), &cancel)
        .unwrap();
    cancel.store(true, Ordering::Relaxed);
    let r = dec.push_nal(h264::nal_units(&pps()).next().unwrap(), &cancel);
    assert_eq!(r, Err(Error::Cancelled));
}
