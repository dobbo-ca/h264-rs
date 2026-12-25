//! Neighbouring locations in MBAFF frames (6.4.12.2, Table 6-4). Only the tests compile this
//! module until MBAFF decoding calls it (docs/interlace.md, pull request 11).

/// mbAddrX of Table 6-4: the current macroblock pair, or the pair to its left (A), above (B),
/// above right (C) or above left (D) (6.4.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pair {
    Cur,
    A,
    B,
    C,
    D,
}

/// mbAddrN and yM for the luma or chroma location `(xn, yn)` relative to the upper-left sample
/// of the current macroblock, for macroblocks of `max_w` x `max_h` samples (6-31 to 6-33).
/// `frame` is currMbFrameFlag and `top` mbIsTopMbFlag. `x_frame` gives mbAddrXFrameFlag of a
/// neighbouring pair, or None when that pair is not available; it is not asked about
/// [`Pair::Cur`].
///
/// Returns the pair of mbAddrN, whether mbAddrN is its bottom macroblock, and yM; None when
/// mbAddrN is not available. (xW, yW) then follows from (6-36) and (6-37).
pub(crate) fn neighbour_location(
    (xn, yn): (isize, isize),
    (max_w, max_h): (isize, isize),
    frame: bool,
    top: bool,
    x_frame: impl Fn(Pair) -> Option<bool>,
) -> Option<(Pair, bool, isize)> {
    if yn >= max_h || (xn >= max_w && yn >= 0) {
        return None;
    }
    if xn >= 0 && yn >= 0 {
        return Some((Pair::Cur, !top, yn));
    }
    let pair = if yn >= 0 || (xn < 0 && frame && !top) {
        Pair::A
    } else if xn < 0 {
        Pair::D
    } else if frame && !top {
        // Above a bottom frame macroblock is the top one of its pair; above right is nothing.
        return (xn < max_w).then_some((Pair::Cur, false, yn));
    } else if xn < max_w {
        Pair::B
    } else {
        Pair::C
    };
    let x_is_frame = x_frame(pair)?;
    let (bottom, ym) = if yn >= 0 {
        match (frame == x_is_frame, frame) {
            // Both pairs of one kind: the same macroblock of the pair, the same row.
            (true, _) => (!top, yn),
            // A frame macroblock beside a field pair: the rows alternate between the fields.
            (false, true) => (yn % 2 != 0, (yn + if top { 0 } else { max_h }) >> 1),
            // A field macroblock beside a frame pair: every other row of the two macroblocks.
            (false, false) => {
                let row = (yn << 1) + isize::from(!top);
                if yn < max_h / 2 {
                    (false, row)
                } else {
                    (true, row - max_h)
                }
            }
        }
    } else if pair == Pair::A {
        // The bottom frame macroblock, above and left of it.
        if x_is_frame {
            (false, yn)
        } else {
            (true, (yn + max_h) >> 1)
        }
    } else {
        // The pair above (B, C or D).
        match (frame, top, x_is_frame) {
            (false, true, true) => (true, yn.saturating_mul(2)),
            (false, true, false) => (false, yn),
            _ => (true, yn),
        }
    };
    Some((pair, bottom, ym))
}

#[cfg(test)]
mod tests {
    use super::Pair::{A, B, C, Cur, D};
    use super::*;

    const T: bool = true;
    const F: bool = false;

    /// `(xN, yN)`, currMbFrameFlag, mbIsTopMbFlag, mbAddrXFrameFlag (None: not relevant), and
    /// mbAddrX, whether mbAddrN is mbAddrX + 1, yM (None: not available).
    type Row = (
        (isize, isize),
        bool,
        bool,
        Option<bool>,
        Option<(Pair, bool, isize)>,
    );

    fn check(max: (isize, isize), rows: &[Row]) {
        for &(n, frame, top, x_frame, want) in rows {
            let case = (n, max, frame, top, x_frame);
            for x in x_frame.map_or(vec![T, F], |x| vec![x]) {
                // Only mbAddrX answers, so asking about another pair fails the row.
                let pairs = |p: Pair| want.is_none_or(|(w, ..)| w == p && w != Cur).then_some(x);
                let got = neighbour_location(n, max, frame, top, pairs);
                assert_eq!(got, want, "{case:?}");
            }
            if want.is_some_and(|(w, ..)| w != Cur) {
                let got = neighbour_location(n, max, frame, top, |_| None);
                assert_eq!(got, None, "unavailable {case:?}");
            }
        }
    }

    /// Every row of Table 6-4, in its order, for luma.
    #[test]
    fn table_6_4() {
        check(
            (16, 16),
            &[
                // xN < 0, yN < 0
                ((-1, -1), T, T, None, Some((D, T, -1))),
                ((-1, -1), T, F, Some(T), Some((A, F, -1))),
                ((-1, -1), T, F, Some(F), Some((A, T, 7))),
                ((-1, -1), F, T, Some(T), Some((D, T, -2))),
                ((-1, -1), F, T, Some(F), Some((D, F, -1))),
                ((-1, -1), F, F, None, Some((D, T, -1))),
                // xN < 0, 0 <= yN < maxH
                ((-1, 5), T, T, Some(T), Some((A, F, 5))),
                ((-1, 4), T, T, Some(F), Some((A, F, 2))),
                ((-1, 5), T, T, Some(F), Some((A, T, 2))),
                ((-1, 5), T, F, Some(T), Some((A, T, 5))),
                ((-1, 4), T, F, Some(F), Some((A, F, 10))),
                ((-1, 5), T, F, Some(F), Some((A, T, 10))),
                ((-1, 7), F, T, Some(T), Some((A, F, 14))),
                ((-1, 8), F, T, Some(T), Some((A, T, 0))),
                ((-1, 5), F, T, Some(F), Some((A, F, 5))),
                ((-1, 7), F, F, Some(T), Some((A, F, 15))),
                ((-1, 8), F, F, Some(T), Some((A, T, 1))),
                ((-1, 5), F, F, Some(F), Some((A, T, 5))),
                // 0 <= xN < maxW, yN < 0
                ((0, -1), T, T, None, Some((B, T, -1))),
                ((15, -1), T, F, None, Some((Cur, F, -1))),
                ((0, -1), F, T, Some(T), Some((B, T, -2))),
                ((15, -1), F, T, Some(F), Some((B, F, -1))),
                ((0, -1), F, F, None, Some((B, T, -1))),
                // inside: CurrMbAddr
                ((0, 0), T, T, None, Some((Cur, F, 0))),
                ((15, 15), F, F, None, Some((Cur, T, 15))),
                // xN > maxW - 1, yN < 0
                ((16, -1), T, T, None, Some((C, T, -1))),
                ((16, -1), T, F, None, None),
                ((16, -1), F, T, Some(T), Some((C, T, -2))),
                ((16, -1), F, T, Some(F), Some((C, F, -1))),
                ((16, -1), F, F, None, Some((C, T, -1))),
                // xN > maxW - 1, 0 <= yN < maxH, and yN > maxH - 1
                ((16, 0), T, T, None, None),
                ((-1, 16), T, T, None, None),
                ((0, 16), F, F, None, None),
            ],
        );
    }

    /// The rows that depend on maxW or maxH, for 4:2:0 chroma.
    #[test]
    fn table_6_4_chroma() {
        check(
            (8, 8),
            &[
                ((-1, -1), T, F, Some(F), Some((A, T, 3))),
                ((-1, 3), T, F, Some(F), Some((A, T, 5))),
                ((-1, 3), F, T, Some(T), Some((A, F, 6))),
                ((-1, 4), F, T, Some(T), Some((A, T, 0))),
                ((-1, 3), F, F, Some(T), Some((A, F, 7))),
                ((-1, 4), F, F, Some(T), Some((A, T, 1))),
                ((8, -1), T, T, None, Some((C, T, -1))),
                ((8, 0), T, T, None, None),
                ((0, 8), T, T, None, None),
            ],
        );
    }
}
