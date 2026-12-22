//! H.264 (ITU-T H.264, AVC) decoding under strict resource limits, written from the
//! Recommendation. The build plan is `docs/design.md`.
//!
//! Status: milestone M1e: CABAC and CAVLC I, P and B slices (Intra_4x4, Intra_8x8, Intra_16x16,
//! I_PCM, P_Skip and the P macroblock types, the B macroblock types with direct spatial and
//! temporal prediction and bi-prediction, explicit and implicit weighted prediction,
//! quarter-sample motion compensation, the 4x4 and 8x8 transforms, 4x4 and 8x8 scaling lists),
//! multi-slice pictures, deblocking, cropping, reference picture marking, frame_num gaps and
//! output in C.4 bumping order through the decoded picture buffer. Milestone 1 covers
//! progressive frames, 8-bit 4:2:0 and profile_idc 66, 77, 88 and 100. Interlace, FMO/ASO, other
//! chroma formats, other bit depths, SP/SI slices and data partitioning are rejected with
//! [`Error::Unsupported`].
//!
//! # Resource limits
//!
//! There is no unlimited entry point: every call takes a [`Limits`].
//!
//! | Field | Default | Unit | Over it |
//! |---|---|---|---|
//! | `max_alloc` | 1 GiB | bytes, peak over a decoder's life | [`Error::AllocLimit`] ([`Error::OutOfMemory`] if the allocator fails) |
//! | `max_width` | 16384 | luma samples | [`Error::WidthLimit`] |
//! | `max_height` | 16384 | luma rows | [`Error::HeightLimit`] |
//! | `max_pixels` | 268 435 456 (`1 << 28`) | coded width x height | [`Error::PixelLimit`] |
//! | `max_pictures` | 1 048 576 (`1 << 20`) | decoded pictures per decoder | [`Error::PictureLimit`] |
//!
//! `max_alloc` is charged before each allocation and released on drop (a picture taken from a
//! [`Decoder`] with [`Decoder::next_picture`] is released then; pictures of [`decode_into`]
//! count until it returns). The decode entry points read the cancel flag before every NAL
//! unit and every macroblock; when it is set the call returns [`Error::Cancelled`].
//!
//! ```
//! use h264::{Error, Limits, Options};
//! use std::sync::atomic::AtomicBool;
//!
//! let limits = Limits {
//!     max_alloc: 64 << 20,
//!     ..Limits::default()
//! };
//! let cancel = AtomicBool::new(false);
//! // An empty stream has no picture.
//! let r = h264::decode(&[], &Options::default(), &limits, &cancel);
//! assert_eq!(r.unwrap_err(), Error::NoPicture);
//! // A NAL header with the forbidden bit set is not a stream.
//! assert!(h264::probe(&[0, 0, 1, 0xff, 0xff], &limits).is_err());
//! // A zero memory budget fails at once.
//! let none = Limits {
//!     max_alloc: 0,
//!     ..limits
//! };
//! let r = h264::decode(&[], &Options::default(), &none, &cancel);
//! assert_eq!(r.unwrap_err(), Error::AllocLimit);
//! ```

#![deny(
    unsafe_code,
    unsafe_op_in_unsafe_fn,
    clippy::undocumented_unsafe_blocks
)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::indexing_slicing
    )
)]

mod bits;
mod cabac;
mod cabac_mb;
mod cabac_tables;
mod cavlc;
mod deblock;
mod decoder;
mod dpb;
mod error;
mod frame;
mod intra;
mod ledger;
mod limits;
mod mb;
mod mc;
mod mvpred;
mod nal;
mod poc;
mod ps;
mod reflist;
#[allow(unsafe_code)]
mod simd;
mod slice;
mod transform;
mod weight;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub use error::Error;
pub use limits::Limits;

/// For the `tiers` fuzz target: true makes every decode in this process use the scalar code.
#[cfg(fuzzing)]
#[doc(hidden)]
pub fn fuzz_force_scalar(on: bool) {
    simd::FORCE_SCALAR.store(on, Ordering::Relaxed);
}

use error::Result;
use ledger::Ledger;

/// Decode switches. Default: the deblocking filter on (conforming output).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Run the deblocking filter (default true). false is for diagnosis only: the output then
    /// does not conform.
    pub deblocking: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { deblocking: true }
    }
}

/// Stream facts from the first SPS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    /// Width after frame cropping.
    pub width: u32,
    /// Height after frame cropping.
    pub height: u32,
    /// Width of the coded picture, `PicWidthInMbs * 16`.
    pub coded_width: u32,
    /// Height of the coded picture, `FrameHeightInMbs * 16`.
    pub coded_height: u32,
    /// `profile_idc`.
    pub profile_idc: u8,
    /// `level_idc`.
    pub level_idc: u8,
    /// `chroma_format_idc`: always 1 (4:2:0) in milestone 1.
    pub chroma_format_idc: u8,
    /// Bit depth of luma and chroma: always 8 in milestone 1.
    pub bit_depth: u8,
}

/// One plane of a picture, 8-bit samples in tightly packed rows (stride = `width`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// The samples, `width * height` of them.
    pub data: Vec<u8>,
}

/// One output picture, cropped, in output order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// Stream facts of the SPS this picture used.
    pub info: Info,
    /// Y, Cb and Cr planes.
    pub planes: Vec<Plane>,
    /// `PicOrderCnt` of the frame.
    pub poc: i32,
}

/// Reads the first sequence parameter set of an Annex B byte stream.
///
/// Limits enforced: `max_alloc`, `max_width`, `max_height` and `max_pixels`.
///
/// # Errors
///
/// [`Error::NoPicture`] when the stream has no SPS; [`Error::InvalidData`],
/// [`Error::Unsupported`], the limit errors and [`Error::OutOfMemory`].
pub fn probe(stream: &[u8], limits: &Limits) -> Result<Info> {
    let ledger = Arc::new(Ledger::default());
    ledger.reset(limits.max_alloc)?;
    for nal in nal::annexb(stream) {
        let nal = nal?;
        if nal.kind == 7 {
            let (_held, rbsp) = nal::unescape(nal.payload, &ledger)?;
            return Ok(ps::parse_sps(&rbsp, limits)?.info());
        }
    }
    Err(Error::NoPicture)
}

/// The NAL units of an Annex B byte stream, as [`Decoder::push_nal`] takes them: without start
/// code and trailing zeros, empty ones skipped. Bytes before the first start code are ignored.
pub fn nal_units(stream: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut units = nal::annexb(stream);
    std::iter::from_fn(move || units.next_unit())
}

/// A streaming decoder: NAL units in decoding order in, pictures in output order out, so a
/// long video can be decoded one picture at a time. [`decode_into`] is this decoder run over a
/// whole Annex B stream.
///
/// Limits apply to the decoder's whole life: `max_alloc` caps its working memory (parameter
/// sets, the frames of the decoded picture buffer, pictures waiting to be taken), and
/// `max_pictures` the pictures it decodes. A picture returned by [`Decoder::next_picture`]
/// no longer counts against `max_alloc`.
pub struct Decoder {
    inner: decoder::Decoder,
}

impl Decoder {
    /// A decoder with the given switches and limits.
    ///
    /// # Errors
    ///
    /// [`Error::AllocLimit`] when `limits.max_alloc` is below the fixed reserve of a call.
    pub fn new(options: Options, limits: Limits) -> Result<Self> {
        Ok(Self {
            inner: decoder::Decoder::new(&options, &limits)?,
        })
    }

    /// Decodes one NAL unit: the bytes from the NAL header on, without a start code or length
    /// prefix, still escaped (emulation prevention bytes in place). The cancel flag is read
    /// first and before every macroblock.
    ///
    /// # Errors
    ///
    /// Those of [`decode_into`]. After an error the picture being decoded is dropped, the
    /// pictures finished before it stay available, and the decoder can take more NAL units
    /// (decoding is clean again from the next IDR picture).
    pub fn push_nal(&mut self, nal: &[u8], cancel: &AtomicBool) -> Result<()> {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let nal = nal::header(nal)?;
        self.inner.push_nal(&nal, cancel)
    }

    /// Drops the picture being decoded, if any, for a caller that gives up on it after an
    /// error instead of having [`Decoder::flush`] finish it.
    pub fn drop_picture(&mut self) {
        self.inner.drop_picture();
    }

    /// The most bytes booked against `max_alloc` at once since [`Decoder::new`], the fixed
    /// reserve included.
    pub fn peak_alloc(&self) -> usize {
        self.inner.peak_alloc()
    }

    /// The next picture in output order, when one is ready.
    pub fn next_picture(&mut self) -> Option<Picture> {
        self.inner.pop_output().map(|(pic, _held)| pic)
    }

    /// Ends the stream: finishes the last picture and makes every picture still held for
    /// reordering available to [`Decoder::next_picture`].
    ///
    /// # Errors
    ///
    /// Those of [`decode_into`] for the last picture (which is then dropped).
    pub fn flush(&mut self) -> Result<()> {
        self.inner.flush()
    }
}

/// Decodes an Annex B byte stream and appends the pictures to `out` in output order. After an
/// error, the pictures completed before it are still appended (in output order) and the
/// picture being decoded is dropped.
///
/// Limits enforced: `max_alloc`, `max_width`, `max_height`, `max_pixels` and `max_pictures`.
/// The cancel flag is read before every NAL unit and every macroblock.
///
/// # Errors
///
/// [`Error::NoPicture`] when the stream has no picture; [`Error::Unsupported`] for the features
/// outside milestone 1; [`Error::InvalidData`], the limit errors, [`Error::OutOfMemory`] and
/// [`Error::Cancelled`].
pub fn decode_into(
    stream: &[u8],
    options: &Options,
    limits: &Limits,
    cancel: &AtomicBool,
    out: &mut Vec<Picture>,
) -> Result<()> {
    let before = out.len();
    let mut dec = decoder::Decoder::new(options, limits)?;
    let fed = feed(&mut dec, stream, cancel);
    if fed.is_err() {
        dec.drop_picture();
    }
    let flushed = dec.flush();
    while let Some((pic, held)) = dec.pop_output() {
        // The output counts against max_alloc until the call returns, as before M1b.
        held.keep();
        out.push(pic);
    }
    fed?;
    flushed?;
    if out.len() == before {
        return Err(Error::NoPicture);
    }
    Ok(())
}

/// Passes every NAL unit of `stream` to `dec`.
fn feed(dec: &mut decoder::Decoder, stream: &[u8], cancel: &AtomicBool) -> Result<()> {
    for nal in nal::annexb(stream) {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        dec.push_nal(&nal?, cancel)?;
    }
    Ok(())
}

/// Decodes an Annex B byte stream into pictures in output order: [`decode_into`] with a new
/// vector, without the pictures before an error.
///
/// # Errors
///
/// Those of [`decode_into`].
pub fn decode(
    stream: &[u8],
    options: &Options,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Vec<Picture>> {
    let mut out = Vec::new();
    decode_into(stream, options, limits, cancel, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ps::tests::{pps_rbsp, sps_rbsp};

    /// A NAL unit with a 4-byte start code and the payload escaped.
    fn nal_unit(header: u8, rbsp: &[u8]) -> Vec<u8> {
        let mut v = vec![0, 0, 0, 1, header];
        v.extend(nal::escape(rbsp));
        v
    }

    fn sps_nal() -> Vec<u8> {
        nal_unit(0x67, &sps_rbsp(66, 0, (11, 9), true, None, |_| {}))
    }

    fn pps_nal() -> Vec<u8> {
        nal_unit(0x68, &pps_rbsp((0, 3), false, 0, false, |_| {}))
    }

    fn idr_nal() -> Vec<u8> {
        nal_unit(0x65, &slice::tests::idr_rbsp())
    }

    fn run_with(stream: &[u8], limits: &Limits, cancel: &AtomicBool) -> Result<Vec<Picture>> {
        decode(stream, &Options::default(), limits, cancel)
    }

    fn run(stream: &[u8]) -> Result<Vec<Picture>> {
        run_with(stream, &Limits::default(), &AtomicBool::new(false))
    }

    #[test]
    fn probe_reads_the_first_sps() {
        let mut s = vec![9, 9];
        s.extend(sps_nal());
        s.extend(pps_nal());
        let info = probe(&s, &Limits::default()).unwrap();
        assert_eq!((info.width, info.height), (176, 144));
        assert_eq!((info.profile_idc, info.level_idc), (66, 40));
        assert_eq!((info.chroma_format_idc, info.bit_depth), (1, 8));
        let err = probe(&pps_nal(), &Limits::default()).unwrap_err();
        assert_eq!(err, Error::NoPicture);
    }

    #[test]
    fn a_slice_without_data_is_an_error() {
        let mut s = sps_nal();
        s.extend(pps_nal());
        assert_eq!(run(&s).unwrap_err(), Error::NoPicture);
        // The IDR slice header is followed by no slice_data(): the picture is dropped and the
        // error is not NoPicture.
        s.extend(idr_nal());
        let limits = Limits::default();
        let none = AtomicBool::new(false);
        let mut out = Vec::new();
        let r = decode_into(&s, &Options::default(), &limits, &none, &mut out);
        assert_ne!(r.unwrap_err(), Error::NoPicture);
        assert!(out.is_empty());
    }

    #[test]
    fn decode_reports_errors() {
        // A slice without parameter sets.
        let err = run(&idr_nal()).unwrap_err();
        assert_eq!(err, Error::InvalidData("slice of a missing PPS"));
        // Data partitioning.
        let err = run(&nal_unit(0x62, &[0x80])).unwrap_err();
        assert_eq!(err, Error::Unsupported("data partitioning"));
        // Cancelled before the first NAL unit.
        let cancel = AtomicBool::new(true);
        let r = run_with(&sps_nal(), &Limits::default(), &cancel);
        assert_eq!(r.unwrap_err(), Error::Cancelled);
    }

    #[test]
    fn stored_parameter_sets_are_charged() {
        // The SPS fits; with a PPS added the budget is gone.
        let tight = Limits {
            max_alloc: ledger::SMALL + size_of::<ps::Sps>() + 100,
            ..Limits::default()
        };
        let none = AtomicBool::new(false);
        let r = run_with(&sps_nal(), &tight, &none);
        assert_eq!(r.unwrap_err(), Error::NoPicture);
        let mut s = sps_nal();
        s.extend(pps_nal());
        let r = run_with(&s, &tight, &none);
        assert_eq!(r.unwrap_err(), Error::AllocLimit);
    }
}
