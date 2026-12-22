//! Reference picture lists of P and B slices in a frame (8.2.4): picture numbers (8.2.4.1),
//! initialisation (8.2.4.2.1 for P: short-term frames by descending PicNum, then long-term frames
//! by ascending LongTermPicNum; 8.2.4.2.3 for B: by POC) and modification (8.2.4.3.1
//! short-term, 8.2.4.3.2 long-term).

use crate::dpb::{Dpb, Entry, Marking};
use crate::error::{Error, Result};
use crate::frame::RefPic;
use crate::ps::{PocType, Sps};
use crate::slice::{RefMod, SliceHeader};
use std::cmp::Reverse;

/// PicNum (8.2.4.1) of a short-term entry for CurrPicNum `cur`, None for any other entry.
fn pic_num(e: Option<&Entry>, cur: i64, max: i64) -> Option<i64> {
    let e = e.filter(|e| e.marking == Marking::Short)?;
    let n = i64::from(e.frame_num);
    Some(if n > cur { n - max } else { n })
}

/// LongTermPicNum of a long-term entry, None for any other entry.
fn long_term_pic_num(e: Option<&Entry>) -> Option<u32> {
    match e?.marking {
        Marking::Long(idx) => Some(idx),
        _ => None,
    }
}

/// The picture a modification operation names: a PicNum (8-36) or a LongTermPicNum.
#[derive(Clone, Copy)]
enum Key {
    Short(i64),
    Long(u32),
}

impl Key {
    /// Whether `e` is that picture (PicNumF / LongTermPicNumF of 8-37 and 8-38 equal to it).
    fn is(self, e: Option<&Entry>, cur: i64, max: i64) -> bool {
        match self {
            Self::Short(num) => pic_num(e, cur, max) == Some(num),
            Self::Long(num) => long_term_pic_num(e) == Some(num),
        }
    }
}

/// RefPicList0 of the P slice with header `h` under `sps`, from the frames of `dpb` marked
/// short-term or long-term: exactly `h.num_ref_idx_active[0]` entries (init list truncated, or
/// padded with None, "no reference picture"), then the `h.ref_pic_list_modification[0]`
/// operations (at most num_ref_idx_active of them, checked by the slice parser).
///
/// CurrPicNum = frame_num; MaxPicNum = MaxFrameNum = 1 << log2_max_frame_num; FrameNumWrap =
/// FrameNum - MaxFrameNum when FrameNum > frame_num (i64 arithmetic). A "non-existing" frame
/// takes its place in the list as None. Errors ([`Error::InvalidData`]): a modification naming
/// a PicNum or LongTermPicNum that no reference frame has; a frame whose size differs from the
/// SPS's (`width_mbs`, `height_mbs`).
pub(crate) fn p_list<'a>(
    dpb: &'a Dpb,
    h: &SliceHeader,
    sps: &Sps,
) -> Result<Vec<Option<RefPic<'a>>>> {
    let cur = i64::from(h.frame_num);
    let max = 1i64 << sps.log2_max_frame_num.min(16);
    let entries = dpb.entries();

    // 8.2.4.2.1.
    let mut shorts: Vec<(i64, &Entry)> = entries
        .iter()
        .filter_map(|e| Some((pic_num(Some(e), cur, max)?, e)))
        .collect();
    shorts.sort_by_key(|&(num, _)| Reverse(num));
    let mut longs: Vec<(u32, &Entry)> = entries
        .iter()
        .filter_map(|e| Some((long_term_pic_num(Some(e))?, e)))
        .collect();
    longs.sort_by_key(|&(num, _)| num);
    let init = shorts
        .iter()
        .map(|&(_, e)| e)
        .chain(longs.iter().map(|&(_, e)| e));
    finish(dpb, h, sps, init.collect(), 0)
}

/// Truncates or pads the initial list `init` of list `x` to `h.num_ref_idx_active[x]` entries
/// (8.2.4.2), applies `h.ref_pic_list_modification[x]` (8.2.4.3, picNumPred starting at
/// CurrPicNum) and resolves the entries to frames.
fn finish<'a>(
    dpb: &'a Dpb,
    h: &SliceHeader,
    sps: &Sps,
    init: Vec<&'a Entry>,
    x: usize,
) -> Result<Vec<Option<RefPic<'a>>>> {
    let (Some(&n), Some(mods)) = (
        h.num_ref_idx_active.get(x),
        h.ref_pic_list_modification.get(x),
    ) else {
        return Ok(Vec::new());
    };
    let n = n as usize;
    let cur = i64::from(h.frame_num);
    let max = 1i64 << sps.log2_max_frame_num.min(16);
    let entries = dpb.entries();
    let mut list: Vec<Option<&Entry>> = Vec::with_capacity(n + 1);
    list.extend(init.into_iter().map(Some));
    list.truncate(n);
    list.resize(n, None);

    // 8.2.4.3.
    let mut pred = cur;
    for (ref_idx, op) in mods.iter().enumerate() {
        let key = match *op {
            RefMod::Sub(d) | RefMod::Add(d) => {
                // 8-34 and 8-35.
                let abs = i64::from(d) + 1;
                let mut no_wrap = if matches!(op, RefMod::Sub(_)) {
                    pred - abs
                } else {
                    pred + abs
                };
                if no_wrap < 0 {
                    no_wrap += max;
                } else if no_wrap >= max {
                    no_wrap -= max;
                }
                pred = no_wrap;
                // 8-36.
                Key::Short(no_wrap - if no_wrap > cur { max } else { 0 })
            }
            RefMod::Long(num) => Key::Long(num),
        };
        let target = entries
            .iter()
            .find(|&e| key.is(Some(e), cur, max))
            .ok_or(Error::InvalidData("ref_pic_list_modification"))?;
        // 8-37 and 8-38: insert at refIdxLX, then drop the later copy of the same picture.
        list.insert(ref_idx.min(list.len()), Some(target));
        let mut kept = ref_idx + 1;
        for c in ref_idx + 1..list.len() {
            let Some(&e) = list.get(c) else { break };
            if !key.is(e, cur, max) {
                if let Some(slot) = list.get_mut(kept) {
                    *slot = e;
                }
                kept += 1;
            }
        }
        list.truncate(n);
    }

    list.into_iter()
        .map(|e| {
            let Some((id, e)) = e.and_then(|e| e.slot.map(|id| (id, e))) else {
                return Ok(None);
            };
            let frame = dpb
                .frame(id)
                .ok_or(Error::InvalidData("reference picture"))?;
            if frame.width_mbs != sps.width_mbs as usize
                || frame.height_mbs != sps.height_mbs as usize
            {
                return Err(Error::InvalidData("reference picture size"));
            }
            Ok(Some(RefPic {
                id,
                frame,
                poc: e.poc,
                long_term: matches!(e.marking, Marking::Long(_)),
            }))
        })
        .collect()
}

/// RefPicList0 and RefPicList1 of the B slice with header `h` under `sps`, in the frame whose
/// PicOrderCnt is `poc` (the current picture's, before any mmco5 reset): exactly
/// `h.num_ref_idx_active[0]` and `[1]` entries.
///
/// - Init (8.2.4.2.3): short-term frames by POC, list 0 those below `poc` descending then the
///   rest ascending, list 1 those above `poc` ascending then the rest descending; then the
///   long-term frames by ascending LongTermPicNum in both. "Non-existing" frames are left out for
///   pic_order_cnt_type 0; for types 1 and 2 (their POC is not inferred here) a B slice with one is
///   `Error::Unsupported`.
///   When the full list 1 has more than one entry and equals list 0, its first two entries are
///   swapped. Then truncate / pad with None (8.2.4.2).
/// - Modification (8.2.4.3): `h.ref_pic_list_modification[X]` on list X exactly as for P, with
///   picNumPred starting at CurrPicNum for each list.
/// - [`RefPic`] carries the entry's POC and whether it is long-term. Errors as [`p_list`].
pub(crate) fn b_lists<'a>(
    dpb: &'a Dpb,
    h: &SliceHeader,
    sps: &Sps,
    poc: i32,
) -> Result<[Vec<Option<RefPic<'a>>>; 2]> {
    let entries = dpb.entries();
    let gap = entries
        .iter()
        .any(|e| e.marking == Marking::Short && e.slot.is_none());
    if gap && !matches!(sps.poc, PocType::Lsb { .. }) {
        return Err(Error::Unsupported(
            "B slice after a frame_num gap with pic_order_cnt_type 1 or 2",
        ));
    }
    let mut shorts: Vec<&Entry> = entries
        .iter()
        .filter(|e| e.marking == Marking::Short && e.slot.is_some())
        .collect();
    shorts.sort_by_key(|e| e.poc);
    let mut longs: Vec<(u32, &Entry)> = entries
        .iter()
        .filter(|e| e.slot.is_some())
        .filter_map(|e| Some((long_term_pic_num(Some(e))?, e)))
        .collect();
    longs.sort_by_key(|&(num, _)| num);
    let longs = longs.into_iter().map(|(_, e)| e);

    // List 0: POC < poc descending, then the rest ascending.
    let below = shorts.partition_point(|e| e.poc < poc);
    let (lo, hi) = shorts.split_at(below);
    let l0: Vec<&Entry> = lo
        .iter()
        .rev()
        .chain(hi)
        .copied()
        .chain(longs.clone())
        .collect();
    // List 1: POC > poc ascending, then the rest descending.
    let above = shorts.partition_point(|e| e.poc <= poc);
    let (lo, hi) = shorts.split_at(above);
    let mut l1: Vec<&Entry> = hi
        .iter()
        .chain(lo.iter().rev())
        .copied()
        .chain(longs)
        .collect();
    if l1.len() > 1 && l1.iter().map(|e| e.slot).eq(l0.iter().map(|e| e.slot)) {
        l1.swap(0, 1);
    }
    Ok([finish(dpb, h, sps, l0, 0)?, finish(dpb, h, sps, l1, 1)?])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Limits;
    use crate::dpb::OutQueue;
    use crate::dpb::tests::{idr, new_dpb, put};
    use crate::poc::tests::header;
    use crate::ps::{self, tests::sps_rbsp};
    use crate::slice::{Mmco, RefMarking, SliceType};

    fn sps() -> Sps {
        let rbsp = sps_rbsp(66, 2, (1, 1), true, None, |_| {});
        ps::parse_sps(&rbsp, &Limits::default()).unwrap()
    }

    /// A P slice header for `frame_num` with `n` active references and modification `mods`.
    fn p_header(frame_num: u32, n: u32, mods: Vec<RefMod>) -> SliceHeader {
        let mut h = header(false, frame_num, 0);
        h.slice_type = SliceType::P;
        h.num_ref_idx_active = [n, 0];
        h.ref_pic_list_modification = [mods, Vec::new()];
        h
    }

    /// The frame_num of each list entry (the first luma sample of `put` is the frame_num), None
    /// for "no reference picture".
    fn nums(list: &[Option<RefPic<'_>>]) -> Vec<Option<u8>> {
        list.iter()
            .map(|r| r.as_ref().map(|r| r.frame.planes[0][0]))
            .collect()
    }

    /// [`nums`] of the list `p_list` builds for `h`.
    fn listed(d: &Dpb, h: &SliceHeader) -> Vec<Option<u8>> {
        nums(&p_list(d, h, &sps()).unwrap())
    }

    /// IDR frame_num 0, then P pictures of the given frame_nums, all kept (4 references).
    fn dpb_with(frame_nums: &[u32]) -> (Dpb, OutQueue) {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        put(&mut d, &mut out, 0, 0, idr(false), (8, 8)).unwrap();
        for (i, &f) in frame_nums.iter().enumerate() {
            let marking = Some(RefMarking::SlidingWindow);
            put(&mut d, &mut out, 2 * (i as i32 + 1), f, marking, (8, 8)).unwrap();
        }
        (d, out)
    }

    #[test]
    fn short_term_frames_by_descending_pic_num_then_padding() {
        let (d, _out) = dpb_with(&[1, 2]);
        let list = p_list(&d, &p_header(3, 2, vec![]), &sps()).unwrap();
        assert_eq!(nums(&list), [Some(2), Some(1)]);
        let list = p_list(&d, &p_header(3, 4, vec![]), &sps()).unwrap();
        assert_eq!(nums(&list), [Some(2), Some(1), Some(0), None]);
    }

    #[test]
    fn long_term_frames_follow_the_short_term_ones() {
        let (mut d, mut out) = dpb_with(&[1, 2]);
        // picNumX = 3 - (2 + 1) = 0: the IDR frame becomes long-term index 0.
        let ops = vec![
            Mmco::MaxLongIdx { plus1: 1 },
            Mmco::ShortToLong {
                diff_minus1: 2,
                long_term_frame_idx: 0,
            },
        ];
        let marking = Some(RefMarking::Adaptive(ops));
        put(&mut d, &mut out, 8, 3, marking, (8, 8)).unwrap();
        let list = p_list(&d, &p_header(4, 4, vec![]), &sps()).unwrap();
        assert_eq!(nums(&list), [Some(3), Some(2), Some(1), Some(0)]);
        // Long-term picture 0 first: its later copy is dropped.
        let mods = vec![RefMod::Long(0)];
        let list = p_list(&d, &p_header(4, 4, mods), &sps()).unwrap();
        assert_eq!(nums(&list), [Some(0), Some(3), Some(2), Some(1)]);
    }

    #[test]
    fn short_term_modification_wraps_and_removes_the_duplicate() {
        // frame_num 0 (IDR), 14, 15; decoding frame_num 1: PicNums 0, -2, -1.
        let (d, _out) = dpb_with(&[14, 15]);
        let h = p_header(1, 3, vec![]);
        assert_eq!(listed(&d, &h), [Some(0), Some(15), Some(14)]);
        // 1 - 2 < 0: picNumLXNoWrap 15, picNumLX = 15 - 16 = -1, the frame_num 15 frame.
        let h = p_header(1, 3, vec![RefMod::Sub(1)]);
        assert_eq!(listed(&d, &h), [Some(15), Some(0), Some(14)]);
        // Then Add(0): pred 15 + 1 >= 16 gives 0, the IDR frame, already at index 1.
        let h = p_header(1, 3, vec![RefMod::Sub(1), RefMod::Add(0)]);
        assert_eq!(listed(&d, &h), [Some(15), Some(0), Some(14)]);
        // Add(5) names PicNum 5, which no frame has.
        let h = p_header(1, 3, vec![RefMod::Sub(1), RefMod::Add(5)]);
        let err = p_list(&d, &h, &sps()).unwrap_err();
        assert_eq!(err, Error::InvalidData("ref_pic_list_modification"));
        // Sub(1) then Sub(0): pred 15 - 1 = 14, the frame_num 14 frame.
        let h = p_header(1, 3, vec![RefMod::Sub(1), RefMod::Sub(0)]);
        assert_eq!(listed(&d, &h), [Some(15), Some(14), Some(0)]);
    }

    #[test]
    fn modification_naming_no_picture_is_an_error() {
        let (d, _out) = dpb_with(&[1]);
        let h = p_header(2, 2, vec![RefMod::Long(0)]);
        let err = p_list(&d, &h, &sps()).unwrap_err();
        assert_eq!(err, Error::InvalidData("ref_pic_list_modification"));
    }

    #[test]
    fn non_existing_frames_take_a_position_as_none() {
        let (mut d, mut out) = dpb_with(&[1]);
        // IDR 0 and frame 1, then a gap of two: frame_nums 2 and 3 do not exist.
        d.frame_num_gap(4, 4, 8, &mut out).unwrap();
        let list = p_list(&d, &p_header(4, 4, vec![]), &sps()).unwrap();
        assert_eq!(nums(&list), [None, None, Some(1), Some(0)]);
    }

    #[test]
    fn a_reference_of_another_size_is_rejected() {
        let (d, _out) = dpb_with(&[1]);
        let rbsp = sps_rbsp(66, 2, (2, 1), true, None, |_| {});
        let other = ps::parse_sps(&rbsp, &Limits::default()).unwrap();
        let err = p_list(&d, &p_header(2, 1, vec![]), &other).unwrap_err();
        assert_eq!(err, Error::InvalidData("reference picture size"));
    }

    /// A B slice header for `frame_num` with `n` active references per list and modifications.
    fn b_header(frame_num: u32, n: [u32; 2], mods: [Vec<RefMod>; 2]) -> SliceHeader {
        let mut h = header(false, frame_num, 0);
        h.slice_type = SliceType::B;
        h.num_ref_idx_active = n;
        h.ref_pic_list_modification = mods;
        h
    }

    /// The POC of each list entry, None for "no reference picture".
    fn pocs(list: &[Option<RefPic<'_>>]) -> Vec<Option<i32>> {
        list.iter().map(|r| r.as_ref().map(|r| r.poc)).collect()
    }

    /// IDR (POC 0, frame_num 0), then one reference picture per POC of `pocs`, frame_num 1...
    fn dpb_pocs(pocs: &[i32]) -> (Dpb, OutQueue) {
        let mut d = new_dpb();
        let mut out = OutQueue::new();
        put(&mut d, &mut out, 0, 0, idr(false), (8, 8)).unwrap();
        for (i, &p) in pocs.iter().enumerate() {
            let marking = Some(RefMarking::SlidingWindow);
            put(&mut d, &mut out, p, i as u32 + 1, marking, (8, 8)).unwrap();
        }
        (d, out)
    }

    fn b_pocs(d: &Dpb, h: &SliceHeader, poc: i32) -> [Vec<Option<i32>>; 2] {
        let [l0, l1] = b_lists(d, h, &sps(), poc).unwrap();
        [pocs(&l0), pocs(&l1)]
    }

    #[test]
    fn b_lists_order_short_term_frames_by_poc() {
        let (d, _out) = dpb_pocs(&[8, 16]);
        let h = b_header(3, [3, 3], [vec![], vec![]]);
        let [l0, l1] = b_pocs(&d, &h, 4);
        assert_eq!(l0, [Some(0), Some(8), Some(16)]);
        assert_eq!(l1, [Some(8), Some(16), Some(0)]);
        // POCs 0 and 8 below 10 descending, then 16.
        let [l0, l1] = b_pocs(&d, &h, 10);
        assert_eq!(l0, [Some(8), Some(0), Some(16)]);
        assert_eq!(l1, [Some(16), Some(8), Some(0)]);
    }

    #[test]
    fn b_lists_put_long_term_frames_last_in_both() {
        let (mut d, mut out) = dpb_pocs(&[8, 16]);
        // picNumX = 3 - (2 + 1) = 0: the IDR frame becomes long-term index 0.
        let ops = vec![
            Mmco::MaxLongIdx { plus1: 1 },
            Mmco::ShortToLong {
                diff_minus1: 2,
                long_term_frame_idx: 0,
            },
        ];
        let marking = Some(RefMarking::Adaptive(ops));
        put(&mut d, &mut out, 12, 3, marking, (8, 8)).unwrap();
        let h = b_header(4, [4, 4], [vec![], vec![]]);
        let [l0, l1] = b_lists(&d, &h, &sps(), 10).unwrap();
        assert_eq!(pocs(&l0), [Some(8), Some(12), Some(16), Some(0)]);
        assert_eq!(pocs(&l1), [Some(12), Some(16), Some(8), Some(0)]);
        let flags: Vec<bool> = l0.iter().flatten().map(|r| r.long_term).collect();
        assert_eq!(flags, [false, false, false, true]);
    }

    #[test]
    fn b_list_1_swaps_its_first_two_entries_when_equal_to_list_0() {
        // Both references before the current picture: both initial lists are [2, 0].
        let (d, _out) = dpb_pocs(&[2]);
        let h = b_header(2, [2, 2], [vec![], vec![]]);
        let [l0, l1] = b_pocs(&d, &h, 4);
        assert_eq!(l0, [Some(2), Some(0)]);
        assert_eq!(l1, [Some(0), Some(2)]);
        // The swap precedes the truncation.
        let h = b_header(2, [1, 1], [vec![], vec![]]);
        let [l0, l1] = b_pocs(&d, &h, 4);
        assert_eq!((l0, l1), (vec![Some(2)], vec![Some(0)]));
        // One entry: no swap; padded with None.
        let (d, _out) = dpb_pocs(&[]);
        let h = b_header(1, [2, 2], [vec![], vec![]]);
        let [l0, l1] = b_pocs(&d, &h, 4);
        assert_eq!(l0, [Some(0), None]);
        assert_eq!(l1, [Some(0), None]);
    }

    #[test]
    fn b_list_modification_restarts_pic_num_pred_for_each_list() {
        let (d, _out) = dpb_pocs(&[8, 16]);
        // CurrPicNum 3: Sub(1) names PicNum 1 (POC 8) in list 0, Sub(0) PicNum 2 (POC 16) in
        // list 1.
        let mods = [vec![RefMod::Sub(1)], vec![RefMod::Sub(0)]];
        let h = b_header(3, [3, 3], mods);
        let [l0, l1] = b_pocs(&d, &h, 4);
        assert_eq!(l0, [Some(8), Some(0), Some(16)]);
        assert_eq!(l1, [Some(16), Some(8), Some(0)]);
        let mods = [vec![], vec![RefMod::Long(0)]];
        let h = b_header(3, [3, 3], mods);
        let err = b_lists(&d, &h, &sps(), 4).unwrap_err();
        assert_eq!(err, Error::InvalidData("ref_pic_list_modification"));
    }

    #[test]
    fn b_lists_leave_out_non_existing_frames() {
        let (mut d, mut out) = dpb_pocs(&[2]);
        d.frame_num_gap(4, 4, 8, &mut out).unwrap();
        let h = b_header(4, [4, 4], [vec![], vec![]]);
        let rbsp = sps_rbsp(66, 0, (1, 1), true, None, |_| {});
        let lsb = ps::parse_sps(&rbsp, &Limits::default()).unwrap();
        let [l0, l1] = b_lists(&d, &h, &lsb, 4).unwrap();
        assert_eq!(pocs(&l0), [Some(2), Some(0), None, None]);
        assert_eq!(pocs(&l1), [Some(0), Some(2), None, None]);
        // pic_order_cnt_type 2: the gap frames have no inferred POC.
        let err = b_lists(&d, &h, &sps(), 4).unwrap_err();
        assert_eq!(
            err,
            Error::Unsupported("B slice after a frame_num gap with pic_order_cnt_type 1 or 2")
        );
    }
}
