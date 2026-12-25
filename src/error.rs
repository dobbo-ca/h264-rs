//! The one error enum.

use std::fmt;

/// Why a call failed. The limit variants are distinct so a caller can match on them.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The bitstream breaks a syntax or semantic rule of H.264; the text says which.
    InvalidData(&'static str),
    /// Valid H.264 that this decoder does not handle (profile, chroma format, bit depth, FMO,
    /// SP/SI slices, data partitioning and others); the text says which.
    Unsupported(&'static str),
    /// With `Options::metadata`, an SEI NAL unit that breaks the SEI syntax, or a picture timing
    /// message that is too short or has a reserved pic_struct.
    MalformedSei,
    /// The stream holds no decodable picture.
    NoPicture,
    /// The picture width is over `Limits::max_width`.
    WidthLimit,
    /// The picture height is over `Limits::max_height`.
    HeightLimit,
    /// Coded width x height is over `Limits::max_pixels`.
    PixelLimit,
    /// More pictures than `Limits::max_pictures`.
    PictureLimit,
    /// The working memory would pass `Limits::max_alloc`.
    AllocLimit,
    /// The allocator refused a size that is within the limits.
    OutOfMemory,
    /// The cancel flag was set.
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidData(s) => write!(f, "h264: invalid data: {s}"),
            Self::Unsupported(s) => write!(f, "h264: unsupported: {s}"),
            Self::MalformedSei => f.write_str("h264: malformed SEI"),
            Self::NoPicture => f.write_str("h264: no picture in the stream"),
            Self::WidthLimit => f.write_str("h264: picture width over the limit"),
            Self::HeightLimit => f.write_str("h264: picture height over the limit"),
            Self::PixelLimit => f.write_str("h264: picture pixel count over the limit"),
            Self::PictureLimit => f.write_str("h264: picture count over the limit"),
            Self::AllocLimit => f.write_str("h264: memory limit exceeded"),
            Self::OutOfMemory => f.write_str("h264: out of memory"),
            Self::Cancelled => f.write_str("h264: cancelled"),
        }
    }
}

impl std::error::Error for Error {}

/// Result of every fallible internal function.
pub(crate) type Result<T> = std::result::Result<T, Error>;
