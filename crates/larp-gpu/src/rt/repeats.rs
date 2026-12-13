//! Estimate how many recorded BLAS builds even share a candidate signature.
//! Matching GPU addresses do not establish content identity. Never reuse a result.
use std::{
    collections::HashSet,
    hash::{Hash, Hasher},
    sync::{Mutex, OnceLock},
};

#[derive(Default)]
struct Samples {
    seen: HashSet<u64>,
    builds: u64,
    candidates: u64,
    repeats: u64,
    windows: u64,
}

fn candidate(top: bool, flags: u32, rehydrate: bool, post: bool) -> bool {
    !top && !rehydrate && !post && flags & (1 | 0x20) == 0
}

impl Samples {
    fn observe(&mut self, key: Option<u64>) {
        self.builds += 1;
        if let Some(key) = key {
            self.candidates += 1;
            if !self.seen.insert(key) {
                self.repeats += 1;
            }
            if self.seen.len() >= 32768 {
                self.seen.clear();
                self.windows += 1;
            }
        }
    }
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_BLAS_PROBE").as_deref() == Ok("1"))
}

pub(super) fn record(job: &super::Job, flags: u32, rehydrate: bool) {
    if job.top {
        return;
    }
    let key = candidate(job.top, flags, rehydrate, !job.posts.is_empty()).then(|| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (flags, job.count).hash(&mut h);
        for g in &job.geometries {
            // SAFETY: as in triangles_of, geometry builds triangles exclusively.
            let t = unsafe { g.Anonymous.Triangles };
            (
                g.Flags.0,
                t.IndexFormat.0,
                t.VertexFormat.0,
                t.IndexCount,
                t.VertexCount,
                t.IndexBuffer,
                t.VertexBuffer.StartAddress,
                t.VertexBuffer.StrideInBytes,
                t.Transform3x4 != 0,
            )
                .hash(&mut h);
        }
        for (i, _, transform) in &job.transforms {
            (i, transform).hash(&mut h);
        }
        h.finish()
    });
    static TOTAL: OnceLock<Mutex<Samples>> = OnceLock::new();
    let mut s = TOTAL
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    s.observe(key);
    if s.builds.is_power_of_two() || s.builds % 8192 == 0 {
        tracing::info!(
            builds = s.builds,
            candidates = s.candidates,
            repeated_signatures = s.repeats,
            windows = s.windows,
            "DXR: BLAS candidate signatures"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exclude_dynamic_restored_and_postbuild_work() {
        assert!(candidate(false, 4, false, false));
        for flags in [1, 0x20, 0x21] {
            assert!(!candidate(false, flags, false, false));
        }
        assert!(!candidate(true, 0, false, false));
        assert!(!candidate(false, 0, true, false));
        assert!(!candidate(false, 0, false, true));
        let mut s = Samples::default();
        for key in [None, Some(1), Some(2), Some(2)] {
            s.observe(key);
        }
        assert_eq!((s.builds, s.candidates, s.repeats), (4, 3, 1));
    }
}
