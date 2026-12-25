//! SIMD tier selection (docs/performance.md, section 4) and the kernels. This module is the only
//! place where `unsafe` code is allowed.
//!
//! `H264_SIMD=scalar|avx2|neon` (read once) forces a tier. A tier this CPU does not have, or an
//! unknown value, selects the best detected tier: a forced tier can never execute instructions the
//! CPU lacks. CI sets `H264_EXPECT_SIMD` so that its tests fail if a host misses the expected tier.

pub(crate) mod deblock;
pub(crate) mod mc;
pub(crate) mod transform;

use std::sync::OnceLock;
#[cfg(fuzzing)]
use std::sync::atomic::{AtomicBool, Ordering};

/// Set by the `tiers` fuzz target to decode with the scalar code in the same process.
#[cfg(fuzzing)]
pub(crate) static FORCE_SCALAR: AtomicBool = AtomicBool::new(false);

/// A SIMD tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code, reason = "each target constructs only its own tiers")]
pub(crate) enum Tier {
    Scalar,
    Avx2,
    Neon,
}

/// The best tier this CPU can run.
fn best() -> Tier {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return Tier::Avx2;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return Tier::Neon;
    }
    Tier::Scalar
}

/// With one SIMD tier per target, `scalar` is the only value that changes the choice.
fn select(forced: Option<&str>) -> Tier {
    match forced {
        Some("scalar") => Tier::Scalar,
        _ => best(),
    }
}

/// The tier of this process, detected once.
pub(crate) fn tier() -> Tier {
    #[cfg(fuzzing)]
    if FORCE_SCALAR.load(Ordering::Relaxed) {
        return Tier::Scalar;
    }
    static TIER: OnceLock<Tier> = OnceLock::new();
    *TIER.get_or_init(|| select(std::env::var("H264_SIMD").ok().as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Also logs the tier in use (`--nocapture`), so a CI log shows what the run tested.
    #[test]
    fn tier_is_detected_or_forced() {
        let got = format!("{:?}", tier()).to_lowercase();
        eprintln!("SIMD tier: {got}");
        if let Ok(want) = std::env::var("H264_EXPECT_SIMD") {
            assert_eq!(got, want, "H264_EXPECT_SIMD");
        }
    }

    #[test]
    fn selection() {
        assert_eq!(select(None), best());
        assert_eq!(select(Some("scalar")), Tier::Scalar);
        for name in ["avx2", "neon", "no-such-tier", ""] {
            assert_eq!(select(Some(name)), best());
        }
    }
}
