//! seeds [--avcc] <annexb-dir> <out-dir>: rewrites each Annex B stream in the input format of
//! the `nal` target (2-byte big-endian length before each NAL unit; longer units are left out),
//! or with `--avcc` in that of the `avcc` target (the same framing around an `avcC` record and
//! then one sample per picture).

use std::io::{Error, Result};
use std::path::Path;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).peekable();
    let avcc = args.next_if(|a| a == "--avcc").is_some();
    let (Some(from), Some(to)) = (args.next(), args.next()) else {
        return Err(Error::other("usage: seeds [--avcc] <annexb-dir> <out-dir>"));
    };
    std::fs::create_dir_all(&to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let data = std::fs::read(entry.path())?;
        let out = if avcc {
            mp4(&data)
        } else {
            let mut out = Vec::new();
            h264::nal_units(&data).for_each(|nal| chunk(&mut out, nal));
            out
        };
        std::fs::write(Path::new(&to).join(entry.file_name()), out)?;
    }
    Ok(())
}

fn chunk(out: &mut Vec<u8>, data: &[u8]) {
    if let Ok(len) = u16::try_from(data.len()) {
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(data);
    }
}

/// An `avcC` record of the first SPS and PPS, then the NAL units behind 4-byte lengths, a new
/// sample at each slice with first_mb_in_slice 0.
fn mp4(stream: &[u8]) -> Vec<u8> {
    let find = |kind| h264::nal_units(stream).find(|n| n.first().is_some_and(|b| b & 0x1F == kind));
    let (Some(sps), Some(pps)) = (find(7), find(8)) else {
        return Vec::new();
    };
    // Version 1, profile and level bytes (not read), 4-byte lengths, one SPS, one PPS.
    let mut record = vec![1, 0, 0, 0, 0xFF, 0xE1];
    record.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    record.extend_from_slice(sps);
    record.push(1);
    record.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    record.extend_from_slice(pps);
    let mut out = Vec::new();
    chunk(&mut out, &record);
    let mut sample = Vec::new();
    for nal in h264::nal_units(stream) {
        let slice = nal.first().is_some_and(|b| matches!(b & 0x1F, 1 | 5));
        if slice && nal.get(1).is_some_and(|b| b & 0x80 != 0) && !sample.is_empty() {
            chunk(&mut out, &sample);
            sample.clear();
        }
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(nal);
    }
    chunk(&mut out, &sample);
    out
}
