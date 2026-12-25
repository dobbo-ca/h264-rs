//! SEI messages: the sei_rbsp() walk (7.3.2.3) and the clock timestamp flags of pic_timing
//! (D.1.3).

use crate::SeiMessage;
use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::ledger::{Held, Ledger};
use std::sync::Arc;

/// The messages waiting for, or attached to, a picture, with their ledger charge.
#[derive(Debug)]
pub(crate) struct Sei {
    pub msgs: Vec<SeiMessage>,
    pub held: Held,
}

/// One ff-extended number of sei_message() (payloadType or payloadSize) and what follows it.
/// None when the data ends first.
fn ext_number(data: &[u8]) -> Option<(usize, &[u8])> {
    let ff = data.iter().position(|&b| b != 0xFF)?;
    let (&last, rest) = data.get(ff..)?.split_first()?;
    Some((ff.checked_mul(255)?.checked_add(usize::from(last))?, rest))
}

/// One sei_message() of `data` and what follows it: payloadType and the payload bytes.
fn message(data: &[u8]) -> Option<(u32, &[u8], &[u8])> {
    let (ty, data) = ext_number(data)?;
    let (size, data) = ext_number(data)?;
    let (payload, rest) = data.split_at_checked(size)?;
    Some((u32::try_from(ty).ok()?, payload, rest))
}

/// Appends the messages of one SEI RBSP (emulation prevention removed) to `pending`, charging
/// each to `ledger`. The RBSP must be one or more sei_message()s followed by exactly
/// rbsp_trailing_bits, so its last byte is 0x80; anything else is [`Error::MalformedSei`].
pub(crate) fn parse(rbsp: &[u8], pending: &mut Option<Sei>, ledger: &Arc<Ledger>) -> Result<()> {
    let Some((&0x80, mut body)) = rbsp.split_last() else {
        return Err(Error::MalformedSei);
    };
    let sei = match pending {
        Some(s) => s,
        None => pending.insert(Sei {
            msgs: Vec::new(),
            held: ledger.charge(0)?,
        }),
    };
    loop {
        let (payload_type, payload, rest) = message(body).ok_or(Error::MalformedSei)?;
        // Two records: the vector of messages grows by doubling.
        let cost = payload.len().saturating_add(2 * size_of::<SeiMessage>());
        sei.held.absorb(ledger.charge(cost)?);
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(payload.len())
            .and_then(|()| sei.msgs.try_reserve(1))
            .map_err(|_| Error::OutOfMemory)?;
        bytes.extend_from_slice(payload);
        sei.msgs.push(SeiMessage {
            payload_type,
            payload: bytes,
        });
        if rest.is_empty() {
            return Ok(());
        }
        body = rest;
    }
}

/// Refuses a pic_timing payload (D.1.3) with any clock_timestamp_flag set. The SPS has
/// pic_struct_present_flag 1; `delays` is the bits of cpb_removal_delay and dpb_output_delay
/// before pic_struct.
pub(crate) fn check_pic_timing(payload: &[u8], delays: u32) -> Result<()> {
    let mut r = BitReader::new(payload);
    let short = |_| Error::MalformedSei;
    r.skip(delays as usize).map_err(short)?;
    // NumClockTS of Table D-1.
    let clocks = match r.u(4).map_err(short)? {
        0..=2 => 1,
        3 | 4 | 7 => 2,
        5 | 6 | 8 => 3,
        _ => return Err(Error::MalformedSei),
    };
    // While no flag is set, the flags follow each other.
    for _ in 0..clocks {
        if r.flag().map_err(short)? {
            return Err(Error::Unsupported("pic_timing clock timestamp"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::SMALL;

    fn run(rbsp: &[u8]) -> Result<Vec<(u32, Vec<u8>)>> {
        let ledger = Arc::new(Ledger::default());
        ledger.reset(SMALL + (1 << 16))?;
        let mut pending = None;
        parse(rbsp, &mut pending, &ledger)?;
        let msgs = pending.map_or(Vec::new(), |s| s.msgs);
        Ok(msgs
            .into_iter()
            .map(|m| (m.payload_type, m.payload))
            .collect())
    }

    #[test]
    fn messages_with_ff_extended_type_and_size() {
        // payloadType 255 + 1, payloadSize 255 + 2, then an empty message of type 5.
        let mut rbsp = vec![0xFF, 1, 0xFF, 2];
        rbsp.extend([7u8; 257]);
        rbsp.extend([5, 0, 0x80]);
        assert_eq!(run(&rbsp).unwrap(), [(256, vec![7; 257]), (5, Vec::new())]);
    }

    #[test]
    fn a_malformed_sei_rbsp_is_an_error() {
        let cases: [&[u8]; 8] = [
            &[],
            &[0x80],
            &[5, 0],                // no trailing bits
            &[5, 0, 0x80, 0],       // a byte after them
            &[5, 2, 1, 0x80],       // payload into the trailing byte
            &[5, 0, 9, 0x80],       // a byte between message and trailing bits
            &[0xFF, 0x80],          // the type runs past the end
            &[5, 0xFF, 0xFF, 0x80], // the size runs past the end
        ];
        for rbsp in cases {
            assert_eq!(run(rbsp), Err(Error::MalformedSei), "{rbsp:?}");
        }
    }

    #[test]
    fn clock_timestamp_flags_of_pic_timing() {
        let unsupported = Err(Error::Unsupported("pic_timing clock timestamp"));
        // pic_struct 0 (one flag): clear, then set.
        assert_eq!(check_pic_timing(&[0b0000_0100], 0), Ok(()));
        assert_eq!(check_pic_timing(&[0b0000_1100], 0), unsupported);
        // pic_struct 5 (three flags) after 8 bits of delays: the third one set.
        assert_eq!(check_pic_timing(&[0xFF, 0b0101_0011], 8), unsupported);
        // Too short, and a reserved pic_struct.
        assert_eq!(check_pic_timing(&[0xFF], 8), Err(Error::MalformedSei));
        assert_eq!(check_pic_timing(&[0x90], 0), Err(Error::MalformedSei));
    }
}
