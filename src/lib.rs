//! H.264 (ITU-T H.264, AVC) decoding under strict resource limits, written from the
//! Recommendation. The build plan is `docs/design.md`.
//!
//! Status: milestone M1a is in progress. NAL units, sequence and picture parameter sets and
//! slice headers are parsed; slice decoding is not implemented, so [`decode`] returns
//! [`Error::Unsupported`] once it has parsed the first slice header. Milestone 1 covers
//! progressive frames, 8-bit 4:2:0 and profile_idc 66, 77, 88 and 100. Interlace, FMO/ASO,
//! other chroma formats, other bit depths, SP/SI slices and data partitioning are rejected
//! with [`Error::Unsupported`].
//!
//! # Resource limits
//!
//! There is no unlimited entry point: every call takes a [`Limits`].
//!
//! | Field | Default | Unit | Over it |
//! |---|---|---|---|
//! | `max_alloc` | 1 GiB | bytes, peak of one call | [`Error::AllocLimit`] ([`Error::OutOfMemory`] if the allocator fails) |
//! | `max_width` | 16384 | luma samples | [`Error::WidthLimit`] |
//! | `max_height` | 16384 | luma rows | [`Error::HeightLimit`] |
//! | `max_pixels` | 268 435 456 (`1 << 28`) | coded width x height | [`Error::PixelLimit`] |
//! | `max_pictures` | 4096 | decoded pictures per call | [`Error::PictureLimit`] |
//!
//! `max_alloc` is charged before each allocation and released on drop. The decode entry point
//! reads the cancel flag before every NAL unit; when it is set the call returns
//! [`Error::Cancelled`].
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

#![forbid(unsafe_code)]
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
mod error;
mod ledger;
mod limits;
mod nal;
mod ps;
mod slice;

use std::sync::atomic::{AtomicBool, Ordering};

pub use error::Error;
pub use limits::Limits;

use error::Result;
use ledger::Ledger;
use ps::ParamSets;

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
    let ledger = Ledger::default();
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

/// Decodes an Annex B byte stream into pictures in output order.
///
/// Slice decoding is not implemented yet: the parameter sets and the first slice header are
/// parsed, and then the call returns [`Error::Unsupported`].
///
/// Limits enforced: `max_alloc`, `max_width`, `max_height` and `max_pixels`.
///
/// # Errors
///
/// [`Error::NoPicture`] when the stream has no slice; [`Error::Unsupported`] with
/// `"slice decoding"` at the first slice; [`Error::InvalidData`], the limit errors,
/// [`Error::OutOfMemory`] and [`Error::Cancelled`].
pub fn decode(
    stream: &[u8],
    _options: &Options,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Vec<Picture>> {
    let ledger = Ledger::default();
    ledger.reset(limits.max_alloc)?;
    let mut sets = ParamSets::default();
    for nal in nal::annexb(stream) {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let nal = nal?;
        match nal.kind {
            7 => {
                let (_held, rbsp) = nal::unescape(nal.payload, &ledger)?;
                sets.set_sps(ps::parse_sps(&rbsp, limits)?, &ledger)?;
            }
            8 => {
                let (_held, rbsp) = nal::unescape(nal.payload, &ledger)?;
                sets.set_pps(ps::parse_pps(&rbsp)?, &ledger)?;
            }
            2..=4 => return Err(Error::Unsupported("data partitioning")),
            1 | 5 => {
                let (_held, rbsp) = nal::unescape(nal.payload, &ledger)?;
                slice::parse(&rbsp, nal.ref_idc, nal.kind, &sets)?;
                return Err(Error::Unsupported("slice decoding"));
            }
            _ => {}
        }
    }
    Err(Error::NoPicture)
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
    fn decode_stops_at_the_first_slice() {
        let mut s = sps_nal();
        s.extend(pps_nal());
        assert_eq!(run(&s).unwrap_err(), Error::NoPicture);
        s.extend(idr_nal());
        assert_eq!(run(&s).unwrap_err(), Error::Unsupported("slice decoding"));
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
