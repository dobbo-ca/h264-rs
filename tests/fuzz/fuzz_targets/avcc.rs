//! `probe_avcc`, then `Decoder::with_avcc` and `push` on arbitrary bytes: chunks behind 2-byte
//! big-endian lengths (a length past the end takes the rest), the first the `avcC` record, each
//! other one a sample. Errors do not stop the feeding.
#![no_main]

use h264::{Decoder, Limits, Options};
use libfuzzer_sys::fuzz_target;
use std::sync::atomic::AtomicBool;

fn chunk<'a>(rest: &mut &'a [u8]) -> Option<&'a [u8]> {
    let [hi, lo, tail @ ..] = *rest else {
        return None;
    };
    let len = usize::from(u16::from_be_bytes([*hi, *lo])).min(tail.len());
    let (data, next) = tail.split_at(len);
    *rest = next;
    Some(data)
}

fuzz_target!(|data: &[u8]| {
    let limits = Limits {
        max_alloc: 64 << 20,
        max_width: 1024,
        max_height: 1024,
        max_pictures: 64,
        ..Limits::default()
    };
    let cancel = AtomicBool::new(false);
    let mut rest = data;
    let Some(config) = chunk(&mut rest) else {
        return;
    };
    let _ = h264::probe_avcc(config, &limits);
    // With metadata, so the SEI and picture timing parsers run too.
    let options = Options {
        metadata: true,
        ..Options::default()
    };
    let Ok(mut dec) = Decoder::with_avcc(config, &options, &limits) else {
        return;
    };
    let mut tag = 0;
    while let Some(sample) = chunk(&mut rest) {
        let _ = dec.push(sample, tag, &cancel);
        tag += 1;
        while dec.pull().is_some() {}
    }
    let _ = dec.flush();
    while dec.pull().is_some() {}
});
