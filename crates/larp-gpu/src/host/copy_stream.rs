//! Stream a single run directly when the input already proves its order and disjointness.

/// Destination and source identity, byte offsets, length and accounting class.
pub(super) type Info = (usize, usize, u64, u64, u64, usize);

pub(super) enum Runs {
    Direct(usize),
    Indexed(Vec<Vec<usize>>),
}

// If already in emission order and disjoint, the input itself is the sole run.
// The destination offset must still increase across source changes.
fn linear(n: usize, info: &impl Fn(usize) -> Info) -> bool {
    let mut prev = None;
    for i in 0..n {
        let (dst, src, at, _, len, _) = info(i);
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        if len == 0 || prev.is_some_and(|(d, s, e)| dst < d || (dst == d && (src < s || at < e))) {
            return false;
        }
        prev = Some((dst, src, end));
    }
    n != 0
}

pub(super) fn prepare(
    n: usize,
    info: impl Fn(usize) -> Info,
    fallback: impl FnOnce() -> Vec<Vec<usize>>,
) -> Runs {
    if linear(n, &info) {
        Runs::Direct(n)
    } else {
        Runs::Indexed(fallback())
    }
}

impl Runs {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Direct(_) => 1,
            Self::Indexed(r) => r.len(),
        }
    }
    pub(super) fn emit(
        &mut self,
        k: usize,
        info: impl Fn(usize) -> Info,
        batch: bool,
        copy: impl FnMut(usize, u64),
    ) {
        match self {
            Self::Direct(n) => send(0..*n, info, batch, copy),
            Self::Indexed(r) => emit(&mut r[k], info, batch, copy),
        }
    }
}

fn emit(
    run: &mut [usize],
    info: impl Fn(usize) -> Info,
    batch: bool,
    copy: impl FnMut(usize, u64),
) {
    if batch && run.len() > 2 {
        run.sort_unstable_by_key(|&i| {
            let c = info(i);
            (c.0, c.1, c.2)
        });
    }
    send(run.iter().copied(), info, batch, copy);
}

// Fold adjacent source and destination spans only within the same barrier
// interval and accounting class. Never read the next descriptor twice.
fn send(
    indices: impl Iterator<Item = usize>,
    info: impl Fn(usize) -> Info,
    batch: bool,
    mut copy: impl FnMut(usize, u64),
) {
    if !batch {
        for i in indices {
            copy(i, info(i).4)
        }
        return;
    }
    let mut it = indices;
    let Some(mut first) = it.next() else { return };
    let mut current = info(first);
    for i in it {
        let next = info(i);
        let (dst, src, at, off, len, class) = current;
        if (dst, src, class) == (next.0, next.1, next.5)
            && at.checked_add(len) == Some(next.2)
            && off.checked_add(len) == Some(next.3)
            && let Some(total) = len.checked_add(next.4)
        {
            current.4 = total;
        } else {
            copy(first, len);
            first = i;
            current = next;
        }
    }
    copy(first, current.4);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sequence(v: &[Info], fast: bool, batch: bool) -> Vec<Vec<(usize, u64)>> {
        let fallback = || super::super::copy_runs_core(v.len(), |i| (v[i].0, v[i].2, v[i].4));
        let mut p = if fast {
            prepare(v.len(), |i| v[i], fallback)
        } else {
            Runs::Indexed(fallback())
        };
        (0..p.len())
            .map(|k| {
                let mut ops = vec![];
                p.emit(k, |i| v[i], batch, |i, n| ops.push((i, n)));
                ops
            })
            .collect()
    }

    #[test]
    fn direct_only_for_disjoint_writes_in_emission_order() {
        let mut v = vec![
            (1, 1, 0, 0, 4, 0),
            (1, 1, 4, 4, 4, 0),
            (1, 1, 8, 8, 4, 1),
            (2, 1, 0, 0, 4, 0),
        ];
        assert!(linear(v.len(), &|i| v[i]));
        assert_eq!(sequence(&v, true, true), [vec![(0, 8), (2, 4), (3, 4)]]);
        assert_eq!(sequence(&v, true, false), sequence(&v, false, false));
        for bad in [
            (1, 1, 3, 4, 4, 0),
            (1, 0, 4, 4, 4, 0),
            (0, 1, 4, 4, 4, 0),
            (1, 1, 4, 4, 0, 0),
            (1, 1, u64::MAX, 4, 4, 0),
        ] {
            v[1] = bad;
            assert!(!linear(v.len(), &|i| v[i]));
        }
        assert_eq!(prepare(0, |_| unreachable!(), Vec::new).len(), 0);
    }

    #[test]
    fn direct_and_indexed_emission_agree() {
        let mut seed = 391u64;
        for trial in 0..1200 {
            let mut v = vec![];
            for i in 0..trial % 97 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let d = (seed >> 60) as usize % 3;
                let pos = match trial % 4 {
                    0 => i * 8,
                    1 => ((seed >> 30) % 4) * 7,
                    2 => 0,
                    _ => (seed >> 31) % 48,
                };
                let len = if trial % 4 == 3 { 1 + seed % 20 } else { 7 };
                v.push((d, 2, pos, i * 32, len, i as usize % 2));
            }
            for batch in [false, true] {
                assert_eq!(sequence(&v, true, batch), sequence(&v, false, batch));
            }
        }
    }

    #[test]
    fn direct_emission_preserves_order_and_source_gaps() {
        let mut v = Vec::new();
        for i in 0..512u64 {
            v.push((
                (i / 128) as usize,
                (i / 32) as usize,
                i * 4,
                i * 4 + i / 7,
                4,
                (i / 9) as usize % 2,
            ));
        }
        assert!(linear(v.len(), &|i| v[i]));
        for batch in [false, true] {
            assert_eq!(sequence(&v, true, batch), sequence(&v, false, batch));
        }
        // A source change does not allow overlap in the same destination.
        v[32].2 = v[31].2;
        assert!(!linear(v.len(), &|i| v[i]));
    }
}


// A CopyRef batch contains immutable upload sources, non-aliased buffer
// destinations and no intervening readers. Treat each later write as a
// version of its exact byte interval. The only consumer is the export at
// the end of this batch. Split older versions at the boundaries of newer
// ones; emitted writes are then disjoint, so a single COPY run suffices.
// Never carry byte liveness across a submission or a signal.
#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    pub index: usize,
    pub skip: u64,
    pub bytes: u64,
}

pub(super) fn versions(n: usize, info: impl Fn(usize) -> Info) -> Option<Vec<Span>> {
    use std::collections::{BinaryHeap, BTreeSet};
    if !(2..=8192).contains(&n) { return None; }
    let mut edges = Vec::with_capacity(n * 2);
    let mut dests = BTreeSet::new();
    for i in 0..n {
        let (d, s, at, off, len, _) = info(i);
        if len == 0 || d == 0 || s == 0 { return None; }
        off.checked_add(len)?;
        let end = at.checked_add(len)?;
        dests.insert(d);
        edges.push((d, at, Some((i, end))));
        edges.push((d, end, None));
    }
    if (0..n).any(|i| dests.contains(&info(i).1)) { return None; }
    edges.sort_unstable();
    let mut out: Vec<Span> = Vec::with_capacity(n);
    let mut live = BinaryHeap::<(usize, u64)>::new();
    let mut last = (0, 0);
    for (d, at, start) in edges {
        if d != last.0 {
            live.clear();
        } else if at > last.1 && let Some(&(index, _)) = live.peek() {
            let skip = last.1 - info(index).2;
            let bytes = at - last.1;
            if let Some(tail) = out.last_mut()
                && tail.index == index && tail.skip + tail.bytes == skip
            {
                tail.bytes += bytes;
            } else {
                out.push(Span { index, skip, bytes });
            }
        }
        if let Some(entry) = start { live.push(entry); }
        while live.peek().is_some_and(|x| x.1 <= at) { live.pop(); }
        last = (d, at);
    }
    // A pathological pattern of small holes may cost more commands than
    // the eliminated sync. Keep the original path for fragmented exports.
    (out.len() <= n + 8).then_some(out)
}

#[cfg(test)]
mod version_tests {
    use super::*;

    #[test]
    fn upload_sweep_matches_bytewise_last_writer_and_has_no_overlap() {
        let mut seed = 37u64;
        let mut ran = 0;
        for count in (2..42).cycle().take(1600) {
            let mut v = Vec::new();
            let mut expected = [[None; 96]; 3];
            for i in 0..count {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let (d, s) = (1 + (seed % 3) as usize, 8 + i);
                let (at, off, len) = ((seed >> 20) % 64, seed >> 37, 1 + (seed >> 13) % 32);
                v.push((d, s, at, off, len, i % 3));
                for j in 0..len { expected[d - 1][(at + j) as usize] = Some((s, off + j)); }
            }
            let Some(spans) = versions(count, |i| v[i]) else { continue };
            ran += 1;
            let mut actual = [[None; 96]; 3];
            for a in spans {
                let (d, s, at, off, len, _) = v[a.index];
                assert!(a.skip + a.bytes <= len);
                for j in a.skip..a.skip + a.bytes {
                    assert!(actual[d - 1][(at + j) as usize].replace((s, off + j)).is_none());
                }
            }
            assert_eq!(actual, expected);
        }
        assert!(ran > 1500);
    }

    #[test]
    fn rejects_source_alias_and_overflow() {
        let a = (1, 3, 0, 5, 6, 0);
        for b in [(2, 1, 0, 0, 4, 0), (3, 4, 0, 0, 4, 0), (2, 4, u64::MAX, 0, 2, 0), (2, 4, 0, u64::MAX, 2, 0)] {
            assert!(versions(2, |i| [a, b][i]).is_none());
        }
    }
}
