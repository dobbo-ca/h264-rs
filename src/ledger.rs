//! The working memory of one call: every buffer that scales with the input is charged before it
//! is allocated and released when its guard drops.

use crate::error::Error;
use std::sync::atomic::{AtomicU64, Ordering};

/// Booked at the start of every call for the small allocations that are bounded by the syntax
/// and do not scale with the input, so they are not charged one by one: the NAL iterator state,
/// the lists inside a parsed slice header (at most 32 entries each) and the offset list of a
/// sequence parameter set (at most 255 entries, 32 sets). The parameter sets themselves, the
/// unescaped NAL payloads and the pictures are charged one by one. A `max_alloc` below this is
/// `Error::AllocLimit` at once.
pub(crate) const SMALL: usize = 64 << 10;

/// Bytes booked against `Limits::max_alloc`.
#[derive(Debug, Default)]
pub(crate) struct Ledger {
    max: AtomicU64,
    used: AtomicU64,
    peak: AtomicU64,
}

impl Ledger {
    /// Starts a call: `max` bytes allowed, [`SMALL`] of them already taken.
    pub(crate) fn reset(&self, max: usize) -> Result<(), Error> {
        self.max.store(max as u64, Ordering::Relaxed);
        self.used.store(0, Ordering::Relaxed);
        self.peak.store(0, Ordering::Relaxed);
        self.reserve(SMALL)
    }

    /// The most bytes booked at once in this call.
    #[cfg(test)]
    pub(crate) fn peak(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }

    /// Books `n` bytes for the rest of the call.
    pub(crate) fn reserve(&self, n: usize) -> Result<(), Error> {
        let n = n as u64;
        let max = self.max.load(Ordering::Relaxed);
        let r = self
            .used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |u| {
                u.checked_add(n).filter(|&t| t <= max)
            });
        match r {
            Ok(u) => {
                self.peak.fetch_max(u + n, Ordering::Relaxed);
                Ok(())
            }
            Err(_) => Err(Error::AllocLimit),
        }
    }

    /// Books `n` bytes until the returned guard drops.
    pub(crate) fn charge(&self, n: usize) -> Result<Held<'_>, Error> {
        self.reserve(n)?;
        Ok(Held { l: self, n })
    }

    /// Gives back `n` bytes booked with [`Ledger::reserve`], for a buffer that was freed.
    pub(crate) fn release(&self, n: usize) {
        self.used.fetch_sub(n as u64, Ordering::AcqRel);
    }
}

/// Bytes booked in a [`Ledger`], released on drop.
#[derive(Debug)]
pub(crate) struct Held<'a> {
    l: &'a Ledger,
    n: usize,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.l.release(self.n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charges_release_and_peak() {
        let l = Ledger::default();
        l.reset(SMALL + 100).unwrap();
        let a = l.charge(60).unwrap();
        assert_eq!(l.charge(50).unwrap_err(), Error::AllocLimit);
        drop(a);
        let _b = l.charge(100).unwrap();
        assert_eq!(l.peak(), SMALL as u64 + 100);
        assert_eq!(l.reserve(1).unwrap_err(), Error::AllocLimit);
    }

    #[test]
    fn reset_takes_the_small_allocation() {
        let l = Ledger::default();
        assert_eq!(l.reset(SMALL - 1).unwrap_err(), Error::AllocLimit);
        assert_eq!(l.reset(0).unwrap_err(), Error::AllocLimit);
        l.reset(SMALL).unwrap();
        assert_eq!(l.reserve(1).unwrap_err(), Error::AllocLimit);
        // A new call starts from zero again.
        l.reset(SMALL + 5).unwrap();
        l.reserve(5).unwrap();
    }
}
