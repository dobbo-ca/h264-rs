//! `probe` and `decode` on arbitrary bytes.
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
    let _ = h264::probe(data, &limits);
    let _ = h264::decode(data, &Options::default(), &limits, &cancel);
});
