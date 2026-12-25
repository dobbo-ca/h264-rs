//! Caps on one call.

/// Caps on one call. Every entry point takes `&Limits`; the decode entry point also takes a
/// cancel flag. The defaults are finite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Peak working memory of one call, in bytes (default 1 GiB). Every buffer that scales with
    /// the input is charged before it is allocated and released when it is dropped. More is
    /// [`Error::AllocLimit`](crate::Error::AllocLimit).
    pub max_alloc: usize,
    /// Most luma samples per row of the coded picture (default 16384). More is
    /// [`Error::WidthLimit`](crate::Error::WidthLimit).
    pub max_width: u32,
    /// Most luma rows of the coded picture (default 16384). More is
    /// [`Error::HeightLimit`](crate::Error::HeightLimit).
    pub max_height: u32,
    /// Most `width * height` luma samples of the coded picture (default `1 << 28`). More is
    /// [`Error::PixelLimit`](crate::Error::PixelLimit).
    pub max_pixels: u64,
    /// Most pictures decoded in one call or by one [`Decoder`](crate::Decoder) (default
    /// `1 << 20`, over nine hours at 30 pictures per second; a field pair counts once). More is
    /// [`Error::PictureLimit`](crate::Error::PictureLimit). It does not bound memory;
    /// `max_alloc` does.
    pub max_pictures: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_alloc: 1 << 30,
            max_width: 16384,
            max_height: 16384,
            max_pixels: 1 << 28,
            max_pictures: 1 << 20,
        }
    }
}
