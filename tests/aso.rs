//! Arbitrary slice order (ASO) is refused on every entry point, on an encoded stream.
//!
//! `data/three-slices.264` is a Baseline IDR and P picture of 3x3 macroblocks, one slice per
//! macroblock row:
//! `ffmpeg -f lavfi -i testsrc=size=48x48:rate=1 -frames:v 2 -pix_fmt yuv420p -c:v libx264
//! -profile:v baseline -x264-params slices=3:threads=1 -bsf:v filter_units=remove_types=6`

use h264::{Decoder, Error, Limits, Options, Picture};
use std::sync::atomic::AtomicBool;

const STREAM: &[u8] = include_bytes!("data/three-slices.264");

const UNCOVERED: Error = Error::InvalidData("picture not covered by its slices");

/// SPS, PPS, the three slices of the IDR picture and the three of the P picture, with the
/// slices of picture `n` in `order`.
fn reordered(n: usize, order: [usize; 3]) -> Vec<&'static [u8]> {
    let mut nals: Vec<_> = h264::nal_units(STREAM).collect();
    assert_eq!(nals.len(), 8);
    let at = 2 + 3 * n;
    let slices = order.map(|i| nals[at + i]);
    nals[at..at + 3].copy_from_slice(&slices);
    nals
}

fn annexb(nals: &[&[u8]]) -> Vec<u8> {
    nals.iter()
        .flat_map(|n| [&[0, 0, 0, 1], *n].concat())
        .collect()
}

fn decode(nals: &[&[u8]]) -> Result<Vec<Picture>, Error> {
    let cancel = AtomicBool::new(false);
    h264::decode(
        &annexb(nals),
        &Options::default(),
        &Limits::default(),
        &cancel,
    )
}

/// `push_nal` over every NAL unit, then `flush`: the errors, and the pictures that came out.
fn push_nals(nals: &[&[u8]]) -> (Vec<Error>, Vec<Picture>) {
    let cancel = AtomicBool::new(false);
    let mut dec = Decoder::new(Options::default(), Limits::default()).unwrap();
    let mut errors: Vec<_> = nals
        .iter()
        .filter_map(|n| dec.push_nal(n, &cancel).err())
        .collect();
    errors.extend(dec.flush().err());
    (errors, std::iter::from_fn(|| dec.next_picture()).collect())
}

#[test]
fn slices_out_of_order_are_refused_not_decoded_wrong() {
    let good = decode(&reordered(0, [0, 1, 2])).unwrap();
    assert_eq!(good.len(), 2);
    assert_ne!(good[0].planes, good[1].planes);

    // The first slice is not sent first: each part of the picture is refused.
    for order in [[1, 0, 2], [2, 0, 1], [1, 2, 0]] {
        for n in 0..2 {
            let nals = reordered(n, order);
            assert_eq!(decode(&nals), Err(UNCOVERED), "picture {n} {order:?}");
            let (errors, pictures) = push_nals(&nals);
            assert_eq!(errors.first(), Some(&UNCOVERED), "picture {n} {order:?}");
            // Nothing wrong comes out: a P picture without its IDR picture has no reference.
            assert_eq!(pictures, good[..n], "picture {n} {order:?}");
            let cancel = AtomicBool::new(false);
            let mut dec = Decoder::new(Options::default(), Limits::default()).unwrap();
            assert_eq!(dec.push(&annexb(&nals), 0, &cancel), Err(UNCOVERED));
        }
    }

    // With the first slice first, the order of the others does not change the picture.
    for n in 0..2 {
        assert_eq!(decode(&reordered(n, [0, 2, 1])).unwrap(), good);
    }
}
