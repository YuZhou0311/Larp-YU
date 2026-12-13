//! Only immutable shader metadata is shared. Keep the dynamic selector and all
//! generation, ownership, residency and null checks at their original bind sites.
use crate::draw::LIST_MOST;

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_STATIC_SLOTS").as_deref() == Ok("1"))
}

pub(super) fn make(named: &[u64], halves: &[u32], slots: &[u64], all: bool) -> Vec<u64> {
    let mut bits = named.to_vec();
    for &k in halves.iter().filter(|&&k| k < LIST_MOST) {
        let at = k as usize / 64;
        if at >= bits.len() {
            bits.resize(at + 1, 0);
        }
        bits[at] |= 1 << (k % 64);
    }
    if !all {
        bits.truncate(slots.len());
        for (read, slot) in bits.iter_mut().zip(slots) {
            *read &= slot;
        }
    }
    while bits.last() == Some(&0) {
        bits.pop();
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slot_intersection_matches_scalar_checks_at_word_and_list_edges() {
        let named = [1, 0, 128];
        let halves = [0, 1, 63, 64, 128, LIST_MOST - 1, LIST_MOST, u32::MAX];
        let slots = [1u64 << 63, 1, 129];
        let has = |bits: &[u64], k: u32| {
            bits.get(k as usize / 64)
                .is_some_and(|w| w & 1 << (k % 64) != 0)
        };
        for all in [false, true] {
            let plan = make(&named, &halves, &slots, all);
            for k in 0..=LIST_MOST {
                let reads = has(&named, k) || (k < LIST_MOST && halves.contains(&k));
                assert_eq!(has(&plan, k), reads && (all || has(&slots, k)));
            }
        }
    }
}
