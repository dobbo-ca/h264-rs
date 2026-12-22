//! `decode_into` on arbitrary bytes with the detected SIMD tier and again with the scalar code:
//! same frames, same result.
#![no_main]

use h264::{Limits, Options};
use libfuzzer_sys::fuzz_target;
use std::sync::atomic::AtomicBool;

fuzz_target!(|data: &[u8]| {
    let limits = Limits {
        max_alloc: 64 << 20,
        max_width: 1024,
        max_height: 1024,
        max_pictures: 64,
        ..Limits::default()
    };
    let cancel = AtomicBool::new(false);
    let run = |scalar| {
        h264::fuzz_force_scalar(scalar);
        let mut frames = Vec::new();
        let result = h264::decode_into(data, &Options::default(), &limits, &cancel, &mut frames);
        (result, frames)
    };
    let (simd_result, simd_frames) = run(false);
    let (scalar_result, scalar_frames) = run(true);
    assert_eq!(simd_result, scalar_result);
    assert!(simd_frames == scalar_frames, "the tiers decode different frames");
});
