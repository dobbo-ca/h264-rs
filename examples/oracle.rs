//! Parity oracle (docs/parity.md), built and run in CI.
//!
//! `oracle <stream>` decodes an Annex B stream and prints one ffmpeg framemd5-style line per
//! output picture, `0, <n>, <n>, 1, <size>, <md5>`, where the md5 is over the cropped Y, then
//! Cb, then Cr plane, tightly packed. `oracle --raw <stream>` writes those bytes to stdout
//! instead. `--frames` only decodes and prints the number of pictures (for speed measurement).
//! `--peak` also prints `peak_alloc <bytes>` to stderr at the end. Pictures are taken from the
//! streaming decoder and written as they come out. After a decode error the pictures decoded
//! before it are still written and the exit status is 1; bad usage or an unreadable file is 2.
//! `--avcc` first rewraps the stream as an `avcC` record and MP4 samples and decodes those
//! (`Decoder::with_avcc` and `push`); the output is the same.

use std::io::{self, Write};
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

/// What to write for each picture.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Md5,
    Raw,
    Frames,
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.pop();
    let (mut mode, mut peak, mut bad) = (Mode::Md5, false, false);
    let mut avcc = false;
    for flag in &args {
        match flag.as_str() {
            "--raw" if mode == Mode::Md5 => mode = Mode::Raw,
            "--frames" if mode == Mode::Md5 => mode = Mode::Frames,
            "--peak" => peak = true,
            "--avcc" => avcc = true,
            _ => bad = true,
        }
    }
    let Some(path) = path.filter(|_| !bad) else {
        eprintln!("usage: oracle [--raw | --frames] [--peak] [--avcc] <stream>");
        return ExitCode::from(2);
    };
    let data = match std::fs::read(&path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("oracle: {path}: {e}");
            return ExitCode::from(2);
        }
    };
    let (opts, limits) = (h264::Options::default(), h264::Limits::default());
    let mp4 = avcc.then(|| rewrap(&data));
    let made = match &mp4 {
        Some((record, _)) => h264::Decoder::with_avcc(record, &opts, &limits),
        None => h264::Decoder::new(opts, limits),
    };
    let mut dec = match made {
        Ok(d) => d,
        Err(e) => {
            eprintln!("oracle: {e}");
            return ExitCode::FAILURE;
        }
    };
    // What to push: the samples of `rewrap`, else the NAL units of the stream.
    let units: Box<dyn Iterator<Item = &[u8]> + '_> = match &mp4 {
        Some((_, samples)) => Box::new(samples.iter().map(Vec::as_slice)),
        None => Box::new(h264::nal_units(&data)),
    };
    let r = run(&mut dec, units, avcc, mode);
    let code = match r {
        Ok(Ok(())) => ExitCode::SUCCESS,
        Ok(Err(e)) => {
            eprintln!("oracle: {e}");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("oracle: {e}");
            ExitCode::FAILURE
        }
    };
    if peak {
        eprintln!("peak_alloc {}", dec.peak_alloc());
    }
    code
}

/// Rewraps an Annex B stream as an `avcC` record and samples with 4-byte NAL lengths. The
/// parameter sets before the first slice go into the record (up to the 31 SPS and 255 PPS it
/// holds); everything else stays in the samples. A sample starts at each slice with
/// first_mb_in_slice 0, together with the NAL units between it and the slice before.
fn rewrap(stream: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let (mut sps, mut pps) = (Vec::new(), Vec::new());
    let (mut samples, mut sample, mut waiting) = (Vec::new(), Vec::new(), Vec::new());
    let mut sliced = false;
    for nal in h264::nal_units(stream) {
        let kind = nal.first().map_or(0, |b| b & 0x1F);
        if !sliced {
            match kind {
                7 if sps.len() < 31 => {
                    sps.push(nal);
                    continue;
                }
                8 if pps.len() < 255 => {
                    pps.push(nal);
                    continue;
                }
                _ => {}
            }
        }
        let slice = matches!(kind, 1 | 5);
        // first_mb_in_slice is the first ue(v) of the slice header: 0 is a single 1 bit.
        if slice && sliced && nal.get(1).is_some_and(|b| b & 0x80 != 0) {
            samples.push(std::mem::take(&mut sample));
        }
        waiting.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        waiting.extend_from_slice(nal);
        if slice {
            sample.append(&mut waiting);
            sliced = true;
        }
    }
    sample.append(&mut waiting);
    samples.push(sample);
    // Version 1; profile, compatibility and level of the first SPS; 4-byte lengths.
    let mut record = vec![1];
    record.extend_from_slice(sps.first().and_then(|s| s.get(1..4)).unwrap_or(&[0; 3]));
    record.push(0xFF);
    for (reserved, sets) in [(0xE0, sps), (0, pps)] {
        record.push(reserved | sets.len() as u8);
        for set in sets {
            record.extend_from_slice(&(set.len() as u16).to_be_bytes());
            record.extend_from_slice(set);
        }
    }
    (record, samples)
}

/// Decodes `units` (samples when `avcc`, tagged with their index, else NAL units) and writes
/// each picture as it comes out. The outer error is a failed write, the inner one the decode
/// result, with the same precedence as [`h264::decode_into`].
fn run<'a>(
    dec: &mut h264::Decoder,
    units: impl Iterator<Item = &'a [u8]>,
    avcc: bool,
    mode: Mode,
) -> io::Result<Result<(), h264::Error>> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let cancel = AtomicBool::new(false);
    let mut n = 0;
    let mut fed = Ok(());
    for (tag, unit) in (0..).zip(units) {
        fed = if avcc {
            dec.push(unit, tag, &cancel)
        } else {
            dec.push_nal(unit, &cancel)
        };
        if fed.is_err() {
            dec.drop_picture();
        }
        drain(dec, &mut out, mode, &mut n)?;
        if fed.is_err() {
            break;
        }
    }
    let flushed = dec.flush();
    drain(dec, &mut out, mode, &mut n)?;
    if mode == Mode::Frames {
        writeln!(out, "{n}")?;
    }
    out.flush()?;
    let any = if n == 0 {
        Err(h264::Error::NoPicture)
    } else {
        Ok(())
    };
    Ok(fed.and(flushed).and(any))
}

/// Writes the pictures that are ready, numbering them from `n`.
fn drain(dec: &mut h264::Decoder, out: &mut impl Write, mode: Mode, n: &mut u64) -> io::Result<()> {
    while let Some(p) = dec.next_picture() {
        match mode {
            Mode::Frames => {}
            Mode::Raw => {
                for plane in &p.planes {
                    out.write_all(&plane.data)?;
                }
            }
            Mode::Md5 => {
                let mut md5 = Md5::new();
                let mut size = 0;
                for plane in &p.planes {
                    for &b in &plane.data {
                        md5.update(b);
                    }
                    size += plane.data.len();
                }
                write!(out, "0, {n}, {n}, 1, {size}, ")?;
                for b in md5.finish() {
                    write!(out, "{b:02x}")?;
                }
                writeln!(out)?;
            }
        }
        *n += 1;
    }
    Ok(())
}

/// MD5 (RFC 1321), byte at a time: each picture is hashed once, speed is not the point.
struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    fill: usize,
    total: u64,
}

impl Md5 {
    fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buf: [0; 64],
            fill: 0,
            total: 0,
        }
    }

    fn update(&mut self, byte: u8) {
        if let Some(slot) = self.buf.get_mut(self.fill) {
            *slot = byte;
        }
        self.fill += 1;
        self.total = self.total.wrapping_add(1);
        if self.fill == 64 {
            self.block();
            self.fill = 0;
        }
    }

    fn finish(mut self) -> [u8; 16] {
        let bits = self.total.wrapping_mul(8);
        self.update(0x80);
        while self.fill != 56 {
            self.update(0);
        }
        for b in bits.to_le_bytes() {
            self.update(b);
        }
        let mut out = [0u8; 16];
        for (dst, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            for (d, b) in dst.iter_mut().zip(w.to_le_bytes()) {
                *d = b;
            }
        }
        out
    }

    fn block(&mut self) {
        let mut m = [0u32; 16];
        for (w, c) in m.iter_mut().zip(self.buf.as_chunks::<4>().0) {
            *w = c.iter().rev().fold(0, |a, &b| (a << 8) | u32::from(b));
        }
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64usize {
            let (f, g) = match i >> 4 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) & 15),
                2 => (b ^ c ^ d, (3 * i + 5) & 15),
                _ => (c ^ (b | !d), (7 * i) & 15),
            };
            let k = MD5_K.get(i).copied().unwrap_or(0);
            let s = match i >> 4 {
                0 => [7, 12, 17, 22],
                1 => [5, 9, 14, 20],
                2 => [4, 11, 16, 23],
                _ => [6, 10, 15, 21],
            }
            .get(i & 3)
            .copied()
            .unwrap_or(0);
            let word = m.get(g).copied().unwrap_or(0);
            let t = f.wrapping_add(a).wrapping_add(k).wrapping_add(word);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(t.rotate_left(s));
        }
        for (s, v) in self.state.iter_mut().zip([a, b, c, d]) {
            *s = s.wrapping_add(v);
        }
    }
}

/// MD5 sine table, K[i] = floor(2^32 * abs(sin(i + 1))), RFC 1321 section 3.4.
const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];
