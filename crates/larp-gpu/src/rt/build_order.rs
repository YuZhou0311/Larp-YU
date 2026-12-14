//! Dependencies within one DXR batch. The caller already has a UAV
//! barrier on either side of the batch. Preserve the original order and
//! cut only where the current wave cannot safely continue.

use std::collections::BTreeMap;

/// GPU VA intervals are inclusive to represent the last address. Extend an
/// unrepresentable span to the whole domain, never wrap it to a small one.
fn interval((start, size): (u64, u64)) -> (u64, u64) {
    match start.checked_add(size.saturating_sub(1)) {
        Some(last) => (start, last),
        None => (0, u64::MAX),
    }
}

#[derive(Default)]
pub(super) struct Batch {
    top: Option<bool>,
    // Disjoint after every insertion, so only the predecessor of the
    // interval's end can intersect it. A long load can have 4096 builds.
    writes: BTreeMap<u64, u64>,
}

impl Batch {
    fn intersects(&self, (start, end): (u64, u64)) -> bool {
        self.writes
            .range(..=end)
            .next_back()
            .is_some_and(|(_, &last)| start <= last)
    }

    /// Return whether a UAV barrier is needed immediately before this
    /// build. Both scratch and result are actual host addresses. The result
    /// of an in-place update also covers its source. TLAS instance references
    /// can come from the GPU, so a change of level ends the independent set.
    pub(super) fn before(&mut self, top: bool, scratch: (u64, u64), result: (u64, u64)) -> bool {
        let a = interval(scratch);
        let b = interval(result);
        let ambiguous = a.0 <= b.1 && b.0 <= a.1;
        let cut = self.top.is_some_and(|level| {
            level != top || ambiguous || self.intersects(a) || self.intersects(b)
        });
        if cut {
            self.writes.clear();
        }
        self.top = Some(top);
        if ambiguous {
            // Treat inconsistent ranges as opaque for the following build.
            // Ordering between commands cannot validate an invalid single build.
            self.writes.insert(0, u64::MAX);
        } else {
            self.writes.insert(a.0, a.1);
            self.writes.insert(b.0, b.1);
        }
        cut
    }
}

/// A copy reuses a destination and may also move data within the position
/// pool. Emit at most one resource-specific barrier per distinct resource.
pub(super) fn copy_targets<T: Copy + Eq>(source: T, dest: T, pool: Option<T>) -> ([T; 3], usize) {
    let mut targets = [source; 3];
    let mut used = 1;
    for resource in [Some(dest), pool].into_iter().flatten() {
        if !targets[..used].contains(&resource) {
            targets[used] = resource;
            used += 1;
        }
    }
    (targets, used)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_builds_overlap_in_time_but_reused_bytes_require_a_cut() {
        let mut plan = Batch::default();
        assert!(!plan.before(false, (100, 10), (400, 10)));
        assert!(!plan.before(false, (110, 10), (410, 10)));
        assert!(plan.before(false, (109, 1), (600, 32)));
        assert!(!plan.before(false, (110, 10), (410, 10)));
        assert!(plan.before(false, (200, 10), (631, 4)));
        assert!(plan.before(false, (630, 12), (100, 10)));
        assert!(plan.before(true, (300, 10), (200, 10)));
        assert!(!plan.before(true, (340, 10), (250, 10)));
        assert!(plan.before(false, (500, 10), (700, 10)));
    }

    #[test]
    fn overflow_and_ambiguous_ranges_isolate_the_current_build() {
        for bad in [(u64::MAX - 1, 8), (125, 1)] {
            let mut plan = Batch::default();
            assert!(!plan.before(false, (10, 9), (1000, 2)));
            assert!(plan.before(false, bad, (124, 4)));
            assert!(plan.before(false, (43, 11), (455, 12)));
        }
        assert_eq!(interval((u64::MAX, 1)), (u64::MAX, u64::MAX));
    }

    #[test]
    fn ordered_index_matches_exhaustive_overlap_checks() {
        let mut plan = Batch::default();
        let mut active = Vec::<(u64, u64)>::new();
        let mut state = 1u64;
        let mut rand = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state >> 32
        };
        for _ in 0..4096 {
            let pair = [
                (rand() % 5000, rand() % 30 + 1),
                (10000 + rand() % 5000, rand() % 10 + 1),
            ];
            let conflict = pair
                .iter()
                .any(|&(a, len)| active.iter().any(|&(b, n)| a < b + n && b < a + len));
            assert_eq!(plan.before(false, pair[0], pair[1]), conflict);
            if conflict {
                active.clear();
            }
            active.extend(pair);
        }
    }

    #[test]
    fn copy_orders_both_buffers_and_only_a_used_position_pool() {
        for (src, dst, pool, expected) in [
            (1, 1, None, &[1][..]),
            (1, 2, None, &[1, 2]),
            (1, 1, Some(3), &[1, 3]),
            (1, 2, Some(2), &[1, 2]),
            (1, 2, Some(3), &[1, 2, 3]),
        ] {
            let (targets, used) = copy_targets(src, dst, pool);
            assert_eq!(&targets[..used], expected);
        }
    }
}
