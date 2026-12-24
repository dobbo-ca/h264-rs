//! One `Decoder` fed NAL units, each preceded by a 2-byte big-endian length (a length past the
//! end takes the rest). Errors do not stop the feeding.
#![no_main]

use h264::{Decoder, Limits, Options};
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
    // With metadata, so the SEI and picture timing parsers run too.
    let options = Options {
        metadata: true,
        ..Options::default()
    };
    let Ok(mut dec) = Decoder::new(options, limits) else {
        return;
    };
    let mut rest = data;
    while let [hi, lo, tail @ ..] = rest {
        let len = usize::from(u16::from_be_bytes([*hi, *lo])).min(tail.len());
        let (nal, next) = tail.split_at(len);
        rest = next;
        let _ = dec.push_nal(nal, &cancel);
        while dec.next_picture().is_some() {}
    }
    let _ = dec.flush();
    while dec.next_picture().is_some() {}
});
