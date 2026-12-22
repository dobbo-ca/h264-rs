//! seeds <annexb-dir> <out-dir>: rewrites each Annex B stream in the input format of the `nal`
//! target (2-byte big-endian length before each NAL unit; longer units are left out).

use std::io::{Error, Result};
use std::path::Path;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let (Some(from), Some(to)) = (args.next(), args.next()) else {
        return Err(Error::other("usage: seeds <annexb-dir> <out-dir>"));
    };
    std::fs::create_dir_all(&to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let data = std::fs::read(entry.path())?;
        let starts: Vec<usize> = data
            .windows(3)
            .enumerate()
            .filter(|(_, w)| *w == [0, 0, 1])
            .map(|(i, _)| i)
            .collect();
        let ends = starts.iter().skip(1).copied().chain([data.len()]);
        let mut out = Vec::new();
        for (&start, end) in starts.iter().zip(ends) {
            let mut nal = data.get(start + 3..end).unwrap_or_default();
            while let [head @ .., 0] = nal {
                nal = head;
            }
            if let Ok(len) = u16::try_from(nal.len()) {
                out.extend_from_slice(&len.to_be_bytes());
                out.extend_from_slice(nal);
            }
        }
        std::fs::write(Path::new(&to).join(entry.file_name()), out)?;
    }
    Ok(())
}
