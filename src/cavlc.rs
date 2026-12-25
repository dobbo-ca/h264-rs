//! CAVLC residual blocks: residual_block_cavlc() (7.3.5.3.2) with coeff_token (9.2.1,
//! Table 9-5), level_prefix and level_suffix (9.2.2, 9.2.2.1, Table 9-6), total_zeros
//! (9.2.3, Tables 9-7, 9-8 and 9-9 (a) for the 4:2:0 chroma DC) and run_before (Table 9-10),
//! combined into coefficient levels as in 9.2.4.

use crate::bits::BitReader;
use crate::error::{Error, Result};

/// A VLC table: `(code length, code value, decoded value)` per codeword.
type Vlc = &'static [(u8, u16, u8)];

const BAD: Error = Error::InvalidData("bad CAVLC table index");

// Codewords copied from the Recommendation by script, one entry per table row. For coeff_token
// the value is `32 * TrailingOnes + TotalCoeff`; for the other tables it is the table's row
// key (total_zeros or run_before).

/// Table 9-5, columns 0 <= nC < 2, 2 <= nC < 4, 4 <= nC < 8, 8 <= nC and nC == -1.
#[rustfmt::skip]
const COEFF_TOKEN: [Vlc; 5] = [
        &[(1, 1, 0), (6, 5, 1), (2, 1, 33), (8, 7, 2), (6, 4, 34), (3, 1, 66), (9, 7, 3),
            (8, 6, 35), (7, 5, 67), (5, 3, 99), (10, 7, 4), (9, 6, 36), (8, 5, 68), (6, 3, 100),
            (11, 7, 5), (10, 6, 37), (9, 5, 69), (7, 4, 101), (13, 15, 6), (11, 6, 38),
            (10, 5, 70), (8, 4, 102), (13, 11, 7), (13, 14, 39), (11, 5, 71), (9, 4, 103),
            (13, 8, 8), (13, 10, 40), (13, 13, 72), (10, 4, 104), (14, 15, 9), (14, 14, 41),
            (13, 9, 73), (11, 4, 105), (14, 11, 10), (14, 10, 42), (14, 13, 74), (13, 12, 106),
            (15, 15, 11), (15, 14, 43), (14, 9, 75), (14, 12, 107), (15, 11, 12), (15, 10, 44),
            (15, 13, 76), (14, 8, 108), (16, 15, 13), (15, 1, 45), (15, 9, 77), (15, 12, 109),
            (16, 11, 14), (16, 14, 46), (16, 13, 78), (15, 8, 110), (16, 7, 15), (16, 10, 47),
            (16, 9, 79), (16, 12, 111), (16, 4, 16), (16, 6, 48), (16, 5, 80), (16, 8, 112),],
        &[(2, 3, 0), (6, 11, 1), (2, 2, 33), (6, 7, 2), (5, 7, 34), (3, 3, 66), (7, 7, 3),
            (6, 10, 35), (6, 9, 67), (4, 5, 99), (8, 7, 4), (6, 6, 36), (6, 5, 68), (4, 4, 100),
            (8, 4, 5), (7, 6, 37), (7, 5, 69), (5, 6, 101), (9, 7, 6), (8, 6, 38), (8, 5, 70),
            (6, 8, 102), (11, 15, 7), (9, 6, 39), (9, 5, 71), (6, 4, 103), (11, 11, 8),
            (11, 14, 40), (11, 13, 72), (7, 4, 104), (12, 15, 9), (11, 10, 41), (11, 9, 73),
            (9, 4, 105), (12, 11, 10), (12, 14, 42), (12, 13, 74), (11, 12, 106), (12, 8, 11),
            (12, 10, 43), (12, 9, 75), (11, 8, 107), (13, 15, 12), (13, 14, 44), (13, 13, 76),
            (12, 12, 108), (13, 11, 13), (13, 10, 45), (13, 9, 77), (13, 12, 109), (13, 7, 14),
            (14, 11, 46), (13, 6, 78), (13, 8, 110), (14, 9, 15), (14, 8, 47), (14, 10, 79),
            (13, 1, 111), (14, 7, 16), (14, 6, 48), (14, 5, 80), (14, 4, 112),],
        &[(4, 15, 0), (6, 15, 1), (4, 14, 33), (6, 11, 2), (5, 15, 34), (4, 13, 66), (6, 8, 3),
            (5, 12, 35), (5, 14, 67), (4, 12, 99), (7, 15, 4), (5, 10, 36), (5, 11, 68),
            (4, 11, 100), (7, 11, 5), (5, 8, 37), (5, 9, 69), (4, 10, 101), (7, 9, 6),
            (6, 14, 38), (6, 13, 70), (4, 9, 102), (7, 8, 7), (6, 10, 39), (6, 9, 71),
            (4, 8, 103), (8, 15, 8), (7, 14, 40), (7, 13, 72), (5, 13, 104), (8, 11, 9),
            (8, 14, 41), (7, 10, 73), (6, 12, 105), (9, 15, 10), (8, 10, 42), (8, 13, 74),
            (7, 12, 106), (9, 11, 11), (9, 14, 43), (8, 9, 75), (8, 12, 107), (9, 8, 12),
            (9, 10, 44), (9, 13, 76), (8, 8, 108), (10, 13, 13), (9, 7, 45), (9, 9, 77),
            (9, 12, 109), (10, 9, 14), (10, 12, 46), (10, 11, 78), (10, 10, 110), (10, 5, 15),
            (10, 8, 47), (10, 7, 79), (10, 6, 111), (10, 1, 16), (10, 4, 48), (10, 3, 80),
            (10, 2, 112),],
        &[(6, 3, 0), (6, 0, 1), (6, 1, 33), (6, 4, 2), (6, 5, 34), (6, 6, 66), (6, 8, 3),
            (6, 9, 35), (6, 10, 67), (6, 11, 99), (6, 12, 4), (6, 13, 36), (6, 14, 68),
            (6, 15, 100), (6, 16, 5), (6, 17, 37), (6, 18, 69), (6, 19, 101), (6, 20, 6),
            (6, 21, 38), (6, 22, 70), (6, 23, 102), (6, 24, 7), (6, 25, 39), (6, 26, 71),
            (6, 27, 103), (6, 28, 8), (6, 29, 40), (6, 30, 72), (6, 31, 104), (6, 32, 9),
            (6, 33, 41), (6, 34, 73), (6, 35, 105), (6, 36, 10), (6, 37, 42), (6, 38, 74),
            (6, 39, 106), (6, 40, 11), (6, 41, 43), (6, 42, 75), (6, 43, 107), (6, 44, 12),
            (6, 45, 44), (6, 46, 76), (6, 47, 108), (6, 48, 13), (6, 49, 45), (6, 50, 77),
            (6, 51, 109), (6, 52, 14), (6, 53, 46), (6, 54, 78), (6, 55, 110), (6, 56, 15),
            (6, 57, 47), (6, 58, 79), (6, 59, 111), (6, 60, 16), (6, 61, 48), (6, 62, 80),
            (6, 63, 112),],
        &[(2, 1, 0), (6, 7, 1), (1, 1, 33), (6, 4, 2), (6, 6, 34), (3, 1, 66), (6, 3, 3),
            (7, 3, 35), (7, 2, 67), (6, 5, 99), (6, 2, 4), (8, 3, 36), (8, 2, 68), (7, 0, 100),],
];

/// Tables 9-7 and 9-8: total_zeros for 4x4 blocks, tzVlcIndex 1 to 15.
#[rustfmt::skip]
const TZ: [Vlc; 15] = [
        &[(1, 1, 0), (3, 3, 1), (3, 2, 2), (4, 3, 3), (4, 2, 4), (5, 3, 5), (5, 2, 6), (6, 3, 7),
            (6, 2, 8), (7, 3, 9), (7, 2, 10), (8, 3, 11), (8, 2, 12), (9, 3, 13), (9, 2, 14),
            (9, 1, 15),],
        &[(3, 7, 0), (3, 6, 1), (3, 5, 2), (3, 4, 3), (3, 3, 4), (4, 5, 5), (4, 4, 6), (4, 3, 7),
            (4, 2, 8), (5, 3, 9), (5, 2, 10), (6, 3, 11), (6, 2, 12), (6, 1, 13), (6, 0, 14),],
        &[(4, 5, 0), (3, 7, 1), (3, 6, 2), (3, 5, 3), (4, 4, 4), (4, 3, 5), (3, 4, 6), (3, 3, 7),
            (4, 2, 8), (5, 3, 9), (5, 2, 10), (6, 1, 11), (5, 1, 12), (6, 0, 13),],
        &[(5, 3, 0), (3, 7, 1), (4, 5, 2), (4, 4, 3), (3, 6, 4), (3, 5, 5), (3, 4, 6), (4, 3, 7),
            (3, 3, 8), (4, 2, 9), (5, 2, 10), (5, 1, 11), (5, 0, 12),],
        &[(4, 5, 0), (4, 4, 1), (4, 3, 2), (3, 7, 3), (3, 6, 4), (3, 5, 5), (3, 4, 6), (3, 3, 7),
            (4, 2, 8), (5, 1, 9), (4, 1, 10), (5, 0, 11),],
        &[(6, 1, 0), (5, 1, 1), (3, 7, 2), (3, 6, 3), (3, 5, 4), (3, 4, 5), (3, 3, 6), (3, 2, 7),
            (4, 1, 8), (3, 1, 9), (6, 0, 10),],
        &[(6, 1, 0), (5, 1, 1), (3, 5, 2), (3, 4, 3), (3, 3, 4), (2, 3, 5), (3, 2, 6), (4, 1, 7),
            (3, 1, 8), (6, 0, 9),],
        &[(6, 1, 0), (4, 1, 1), (5, 1, 2), (3, 3, 3), (2, 3, 4), (2, 2, 5), (3, 2, 6), (3, 1, 7),
            (6, 0, 8),],
        &[(6, 1, 0), (6, 0, 1), (4, 1, 2), (2, 3, 3), (2, 2, 4), (3, 1, 5), (2, 1, 6), (5, 1, 7),],
        &[(5, 1, 0), (5, 0, 1), (3, 1, 2), (2, 3, 3), (2, 2, 4), (2, 1, 5), (4, 1, 6),],
        &[(4, 0, 0), (4, 1, 1), (3, 1, 2), (3, 2, 3), (1, 1, 4), (3, 3, 5),],
        &[(4, 0, 0), (4, 1, 1), (2, 1, 2), (1, 1, 3), (3, 1, 4),],
        &[(3, 0, 0), (3, 1, 1), (1, 1, 2), (2, 1, 3),],
        &[(2, 0, 0), (2, 1, 1), (1, 1, 2),],
        &[(1, 0, 0), (1, 1, 1),],
];

/// Table 9-9 (a): total_zeros for the 2x2 chroma DC block, tzVlcIndex 1 to 3.
#[rustfmt::skip]
const TZ_DC: [Vlc; 3] = [
        &[(1, 1, 0), (2, 1, 1), (3, 1, 2), (3, 0, 3),],
        &[(1, 1, 0), (2, 1, 1), (2, 0, 2),],
        &[(1, 1, 0), (1, 0, 1),],
];

/// Table 9-10: run_before for zerosLeft 1 to 6 and above 6.
#[rustfmt::skip]
const RUN_BEFORE: [Vlc; 7] = [
        &[(1, 1, 0), (1, 0, 1),],
        &[(1, 1, 0), (2, 1, 1), (2, 0, 2),],
        &[(2, 3, 0), (2, 2, 1), (2, 1, 2), (2, 0, 3),],
        &[(2, 3, 0), (2, 2, 1), (2, 1, 2), (3, 1, 3), (3, 0, 4),],
        &[(2, 3, 0), (2, 2, 1), (3, 3, 2), (3, 2, 3), (3, 1, 4), (3, 0, 5),],
        &[(2, 3, 0), (3, 0, 1), (3, 1, 2), (3, 3, 3), (3, 2, 4), (3, 5, 5), (3, 4, 6),],
        &[(3, 7, 0), (3, 6, 1), (3, 5, 2), (3, 4, 3), (3, 3, 4), (3, 2, 5), (3, 1, 6), (4, 1, 7),
            (5, 1, 8), (6, 1, 9), (7, 1, 10), (8, 1, 11), (9, 1, 12), (10, 1, 13), (11, 1, 14),],
];

/// A table with its lookup by the next 8 bits: `(code length, decoded value)` of the codeword of
/// at most 8 bits that starts them, length 0 when there is none (a longer code, or no code).
type Lut = ([(u8, u8); 256], Vlc);

const fn luts<const N: usize>(tables: [Vlc; N]) -> [Lut; N] {
    let empty: Vlc = &[];
    let mut out: [Lut; N] = [([(0, 0); 256], empty); N];
    let mut todo: &[Vlc] = &tables;
    let mut rest: &mut [Lut] = &mut out;
    // Slice patterns, because a const fn has no iterators and indexing is denied.
    while let ([table, more @ ..], [(short, codes), tail @ ..]) = (todo, rest) {
        *codes = *table;
        let mut entries: Vlc = table;
        while let [(len, code, val), others @ ..] = entries {
            if *len <= 8 {
                let free = 8 - *len;
                let (_, from) = short.split_at_mut((*code as usize) << free);
                let (mut fill, _) = from.split_at_mut(1 << free);
                while let [slot, next @ ..] = fill {
                    *slot = (*len, *val);
                    fill = next;
                }
            }
            entries = others;
        }
        todo = more;
        rest = tail;
    }
    out
}

static COEFF_TOKEN_LUT: [Lut; 5] = luts(COEFF_TOKEN);
static TZ_LUT: [Lut; 15] = luts(TZ);
static TZ_DC_LUT: [Lut; 3] = luts(TZ_DC);
static RUN_BEFORE_LUT: [Lut; 7] = luts(RUN_BEFORE);

/// Decodes one codeword of the table and returns its value.
fn read_vlc(r: &mut BitReader<'_>, (short, codes): &Lut) -> Result<u8> {
    let bits = r.peek(16);
    let (len, val) = short.get((bits >> 8) as usize).copied().unwrap_or_default();
    if len != 0 {
        r.skip(usize::from(len))?;
        return Ok(val);
    }
    // The codes above 8 bits are rare: scan for them.
    for &(len, code, val) in *codes {
        if bits >> (16 - u32::from(len)) == u32::from(code) {
            r.skip(usize::from(len))?;
            return Ok(val);
        }
    }
    Err(Error::InvalidData("no matching CAVLC code"))
}

/// Parses one residual_block_cavlc(coeffLevel, 0, maxNumCoeff - 1, maxNumCoeff) with
/// maxNumCoeff = `coeff.len()` (16 for Intra16x16DCLevel and LumaLevel4x4, 15 for
/// Intra16x16ACLevel and ChromaACLevel, 4 for the 4:2:0 ChromaDCLevel), and returns
/// TotalCoeff(coeff_token).
///
/// `nc` is nC of 9.2.1, computed by the caller: -1 for chroma DC (4:2:0), otherwise 0 or more
/// (it selects the column of Table 9-5: 0..2, 2..4, 4..8, 8 or more). `coeff` is set to 0
/// first, then receives the levels in coding (scan) order: `coeff[i]` is coeffLevel[i], the
/// i-th coefficient of the zig-zag scan of the block (for an AC block, `coeff[0]` is scan
/// position 1). No inverse scan and no scaling here.
///
/// Errors: [`Error::InvalidData`] when no code of a table matches, TotalCoeff is above
/// maxNumCoeff, total_zeros or run_before is above the zeros left, or a level does not fit
/// (checked arithmetic on levelCode); truncated data.
pub(crate) fn residual_block(r: &mut BitReader<'_>, nc: i32, coeff: &mut [i32]) -> Result<u8> {
    coeff.fill(0);
    let col = match nc {
        0..=1 => 0,
        2..=3 => 1,
        4..=7 => 2,
        8.. => 3,
        -1 => 4,
        _ => return Err(BAD),
    };
    let token = read_vlc(r, COEFF_TOKEN_LUT.get(col).ok_or(BAD)?)?;
    let total = usize::from(token & 31);
    let ones = usize::from(token >> 5);
    if total > coeff.len() {
        return Err(Error::InvalidData("TotalCoeff above maxNumCoeff"));
    }
    if total == 0 {
        return Ok(0);
    }
    // 9.2.2: levelVal[0..total], highest frequency first.
    let mut suffix_len = u32::from(total > 10 && ones < 3);
    let mut levels = [0i32; 16];
    for (i, level) in levels.iter_mut().enumerate().take(total) {
        if i < ones {
            *level = 1 - 2 * i32::from(r.flag()?);
        } else {
            let prefix = r.peek(32).leading_zeros();
            if prefix > 30 {
                return Err(Error::InvalidData("level_prefix too long"));
            }
            r.skip(prefix as usize + 1)?;
            let size = if prefix == 14 && suffix_len == 0 {
                4
            } else if prefix >= 15 {
                prefix - 3
            } else {
                suffix_len
            };
            let suffix = if size > 0 { r.u(size)? } else { 0 };
            let mut code = (i64::from(prefix.min(15)) << suffix_len) + i64::from(suffix);
            if prefix >= 15 && suffix_len == 0 {
                code += 15;
            }
            if prefix >= 16 {
                code += (1i64 << (prefix - 3)) - 4096;
            }
            if i == ones && ones < 3 {
                code += 2;
            }
            let v = if code & 1 == 0 {
                (code + 2) >> 1
            } else {
                (-code - 1) >> 1
            };
            *level = i32::try_from(v).map_err(|_| Error::InvalidData("level out of range"))?;
            suffix_len = suffix_len.max(1);
            if v.abs() > (3i64 << (suffix_len - 1)) && suffix_len < 6 {
                suffix_len += 1;
            }
        }
    }
    // 9.2.3: total_zeros, then run_before while placing the levels (9.2.4).
    let max = coeff.len();
    let mut zeros_left = 0;
    if total < max {
        let tables: &[Lut] = if max == 4 { &TZ_DC_LUT } else { &TZ_LUT };
        let table = tables.get(total - 1).ok_or(BAD)?;
        zeros_left = usize::from(read_vlc(r, table)?);
        if zeros_left > max - total {
            return Err(Error::InvalidData("total_zeros above the block size"));
        }
    }
    let mut pos = total + zeros_left - 1;
    for (i, &level) in levels.iter().enumerate().take(total) {
        *coeff.get_mut(pos).ok_or(BAD)? = level;
        if i + 1 < total {
            let run = if zeros_left > 0 {
                let table = RUN_BEFORE_LUT.get(zeros_left.min(7) - 1).ok_or(BAD)?;
                usize::from(read_vlc(r, table)?)
            } else {
                0
            };
            if run > zeros_left {
                return Err(Error::InvalidData("run_before above zerosLeft"));
            }
            zeros_left -= run;
            pos = pos.checked_sub(run + 1).ok_or(BAD)?;
        }
    }
    Ok(token & 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitWriter;

    fn all_tables() -> Vec<Vlc> {
        let mut v: Vec<Vlc> = COEFF_TOKEN.to_vec();
        v.extend_from_slice(&TZ);
        v.extend_from_slice(&TZ_DC);
        v.extend_from_slice(&RUN_BEFORE);
        v
    }

    /// Design risk 1: the transcribed tables are pinned by a hash and must be prefix free.
    #[test]
    fn tables_pinned() {
        let mut h = 0u32;
        for t in all_tables() {
            for (i, &(la, ca, _)) in t.iter().enumerate() {
                for (j, &(lb, cb, _)) in t.iter().enumerate() {
                    let prefix = la <= lb && (cb >> (lb - la)) == ca;
                    assert!(i == j || !prefix, "{la} {ca} prefixes {lb} {cb}");
                }
            }
            for &(len, code, val) in t {
                let x = (u32::from(len) << 24) | (u32::from(code) << 8) | u32::from(val);
                h = h.wrapping_mul(31).wrapping_add(x);
            }
        }
        assert_eq!(h, 551_762_289);
        let sizes: Vec<usize> = COEFF_TOKEN.iter().map(|t| t.len()).collect();
        assert_eq!(sizes, [62, 62, 62, 62, 14]);
    }

    /// Bit string (spaces ignored) to bytes, and its length in bits.
    fn bits_to_bytes(s: &str) -> (Vec<u8>, usize) {
        let mut w = BitWriter::default();
        let mut n = 0;
        for c in s.chars().filter(|c| *c == '0' || *c == '1') {
            w.flag(c == '1');
            n += 1;
        }
        (w.finish(), n)
    }

    /// Decodes `bits`; the block must hold `want` (index, value) pairs and zeros elsewhere,
    /// consume every bit, and error for each truncation to whole bytes.
    fn check(bits: &str, nc: i32, len: usize, total: u8, want: &[(usize, i32)]) {
        let (bytes, n) = bits_to_bytes(bits);
        let mut r = BitReader::new(&bytes);
        let mut coeff = vec![7; len];
        assert_eq!(residual_block(&mut r, nc, &mut coeff), Ok(total));
        let mut expect = vec![0; len];
        for &(i, v) in want {
            expect[i] = v;
        }
        assert_eq!(coeff, expect);
        assert_eq!(r.pos(), n);
        for k in 0..=(n - 1) / 8 {
            let mut r = BitReader::new(&bytes[..k]);
            let mut c = vec![0; len];
            assert!(residual_block(&mut r, nc, &mut c).is_err());
        }
    }

    fn fails(bits: &str, nc: i32, len: usize) {
        let (bytes, _) = bits_to_bytes(bits);
        let mut c = vec![0; len];
        let mut r = BitReader::new(&bytes);
        assert!(residual_block(&mut r, nc, &mut c).is_err());
    }

    /// The lookup must give what a scan of the whole table gives, for every 16 bit prefix, also
    /// when the data ends inside the code.
    #[test]
    fn lookup_matches_scan() {
        let all = [&COEFF_TOKEN_LUT[..], &TZ_LUT, &TZ_DC_LUT, &RUN_BEFORE_LUT];
        for table in all.into_iter().flatten() {
            for bits in 0..=u16::MAX {
                let bytes = bits.to_be_bytes();
                for n in 0..=2 {
                    // The bits past the end read as 0.
                    let seen = u32::from(bits) & (0xFFFF_0000 >> (8 * n));
                    let hit = table
                        .1
                        .iter()
                        .find(|&&(len, code, _)| seen >> (16 - len) == u32::from(code));
                    let (want, pos) = match hit {
                        Some(&(len, _, val)) if usize::from(len) <= 8 * n => {
                            (Ok(val), usize::from(len))
                        }
                        Some(_) => (Err(Error::InvalidData("truncated")), 0),
                        None => (Err(Error::InvalidData("no matching CAVLC code")), 0),
                    };
                    let mut r = BitReader::new(&bytes[..n]);
                    assert_eq!(read_vlc(&mut r, table), want, "{bits:#06x}, {n} bytes");
                    assert_eq!(r.pos(), pos);
                }
            }
        }
    }

    #[test]
    fn empty_blocks_in_every_column() {
        check("1", 0, 16, 0, &[]);
        check("1", 1, 16, 0, &[]);
        check("11", 2, 16, 0, &[]);
        check("11", 3, 16, 0, &[]);
        check("1111", 4, 16, 0, &[]);
        check("1111", 7, 16, 0, &[]);
        check("0000 11", 8, 16, 0, &[]);
        check("0000 11", 40, 15, 0, &[]);
        check("01", -1, 4, 0, &[]);
    }

    #[test]
    fn three_trailing_ones_in_every_column() {
        let want = [(0, 1), (1, 1), (2, 1)];
        check("0001 1 000 0101", 0, 16, 3, &want);
        check("0101 000 0101", 2, 16, 3, &want);
        check("0101 000 0101", 3, 16, 3, &want);
        check("1100 000 0101", 4, 16, 3, &want);
        check("1100 000 0101", 7, 16, 3, &want);
        check("0010 11 000 0101", 8, 16, 3, &want);
        check("0010 11 000 0101", 100, 16, 3, &want);
        check("0001 01 000 1", -1, 4, 3, &want);
    }

    #[test]
    fn mixed_levels_and_runs() {
        // coeff_token (3, 5), signs 0 0 1, levels -1 and 3, total_zeros 4, runs 1 0 2 0.
        let bits = "0000 100 001 01 001 0 110 10 11 01 1";
        let want = [(1, 3), (2, -1), (5, -1), (6, 1), (8, 1)];
        check(bits, 0, 16, 5, &want);
        // Chroma DC: coeff_token (1, 2), sign 1, level 2, total_zeros 2, run_before 2.
        check("0001 10 1 1 00 00", -1, 4, 2, &[(0, 2), (3, -1)]);
    }

    #[test]
    fn suffix_length_escalation() {
        // Levels 4 (prefix 4, suffixLength 0 -> 1 -> 2), then -9 (prefix 4, suffix 01).
        let bits = "0000 0111 0000 1 0000 1 01 111";
        check(bits, 0, 16, 2, &[(0, -9), (1, 4)]);
    }

    #[test]
    fn long_level_prefixes() {
        // TotalCoeff 1, then level_prefix 14 with a 4 bit suffix 5: levelCode 14 + 5 + 2.
        let p14 = "0001 01 0000 0000 0000 001 0101 1";
        check(p14, 0, 16, 1, &[(0, -11)]);
        // level_prefix 15, suffixLength 0: 12 bit suffix 2, levelCode 15 + 2 + 15 + 2.
        let p15 = "0001 01 0000 0000 0000 0001 0000 0000 0010 1";
        check(p15, 0, 16, 1, &[(0, 18)]);
        // level_prefix 16 (High profiles): 13 bit suffix 0, levelCode 4128.
        let p16 = "0001 01 0000 0000 0000 0000 1 0000 0000 0000 0 1";
        check(p16, 0, 16, 1, &[(0, 2065)]);
    }

    #[test]
    fn full_block_and_max_run() {
        // TotalCoeff 16, 3 trailing ones, then twelve levels of 1 with suffixLength 1.
        let full = "0000 0000 0000 1000 000 1 10 10 10 10 10 10 10 10 10 10 10 10";
        let want: Vec<(usize, i32)> = (0..16).map(|i| (i, 1)).collect();
        check(full, 0, 16, 16, &want);
        fails(full, 0, 15);
        // One coefficient at the last position (total_zeros 15), and in a 15 entry AC block.
        check("01 0 0000 0000 1", 0, 16, 1, &[(15, 1)]);
        check("01 1 0000 0001 0", 0, 15, 1, &[(14, -1)]);
    }

    #[test]
    fn bad_streams() {
        // total_zeros 15 does not fit a 15 entry block.
        fails("01 0 0000 0000 1", 0, 15);
        // zerosLeft 7, run_before 8.
        fails("0000 0111 1 10 0011 00001", 0, 16);
        // nC below -1, no coeff_token code (sixteen zeros), level_prefix of 31.
        fails("1", -2, 16);
        fails("0000 0000 0000 0000", 0, 16);
        let long = "0001 01 0000 0000 0000 0000 0000 0000 0000 0001";
        fails(long, 0, 16);
    }
}
