//! Observation only. Compare one ordered producer flight with one consumer.
//! Never issue waits, alter the flight's retirement fence or infer missing signals.
//! Use immutable, bounded snapshots off the submission lock. No frame-local history
//! is assumed here: the caller supplies each still relevant flight separately.

/// One access to a physical allocation. Use a common coordinate system for all
/// views of the allocation. Zero identity or generation means unresolved.
/// Model a whole texture as [0, 1) only if its layout and ownership are known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    pub resource: usize,
    pub generation: u64,
    pub start: usize,
    pub end: usize,
    pub write: bool,
    /// Producer's groups_of entry. The consumer waits before all its groups.
    pub group: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Incomplete,
    Budget,
    InvalidAccess,
    InvalidSignals,
    UnexplainedWait,
    IndexMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Retained,
    Shortened,
    Covered,
    Unknown(Reason),
}

/// Last producer group for each hazard, before other waits are applied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Groups {
    pub raw: Option<usize>,
    pub war: Option<usize>,
    pub waw: Option<usize>,
}

impl Groups {
    pub fn last(self) -> Option<usize> {
        self.raw.max(self.war).max(self.waw)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    /// Effective targets on the same host fence, including protected waits.
    pub original: u64,
    pub candidate: u64,
    pub outcome: Outcome,
    pub groups: Groups,
    /// Actual signal behind the last conflicting group, before other waits.
    pub signal: Option<u64>,
}

// Bound both the single scratch allocation and the independent pair scan.
// Reject an oversized sample as a unit, never analyze a truncated prefix.
const MAX_ACCESSES: usize = 4096;
const MAX_PAIRS: usize = 65_536;

/// Call for a pair already ordered by meet. marks excludes the final fence.
/// protected is the maximum of all remaining constraints on this same host
/// timeline (title, setup, sends, untold, bracketed, other flights, prior
/// waits and completed progress). Never pass raw title values or COPY fences.
///
/// complete requires both full snapshots, stable bindings and generations,
/// known aliases and group mapping, and a successfully signalled flight.
/// Pass false for e.g. deferred Touch, overflow, unresolved layout changes,
/// implicit accesses, compares, readback, remapping or external side effects.
/// The pair check cannot detect omissions shared by both input snapshots.
pub fn compare(
    producer: &[Access],
    consumer: &[Access],
    marks: &[u64],
    fence: u64,
    protected: u64,
    complete: bool,
) -> Report {
    // GetCompletedValue returns UINT64_MAX on device removal, not progress.
    let original = if protected == u64::MAX {
        fence
    } else {
        fence.max(protected)
    };
    let unknown = |reason| Report {
        original,
        candidate: original,
        outcome: Outcome::Unknown(reason),
        groups: Groups::default(),
        signal: None,
    };
    if !complete {
        return unknown(Reason::Incomplete);
    }
    if producer.len() > MAX_ACCESSES
        || consumer.len() > MAX_ACCESSES
        || marks.len() > MAX_ACCESSES
        || producer.len() * consumer.len() > MAX_PAIRS
    {
        return unknown(Reason::Budget);
    }
    // send_groups uses a single monotonically signalled queue. A value in
    // the middle of this flight must be one of its actual marks.
    if fence == 0
        || fence == u64::MAX
        || protected == u64::MAX
        || marks.first() == Some(&0)
        || marks.last().is_some_and(|&m| m >= fence)
        || marks.windows(2).any(|pair| pair[0] >= pair[1])
        || (protected < fence
            && marks.first().is_some_and(|&first| protected > first)
            && !marks.contains(&protected))
        || producer.iter().any(|p| p.group > marks.len())
    {
        return unknown(Reason::InvalidSignals);
    }
    if producer
        .iter()
        .chain(consumer)
        .any(|a| a.resource == 0 || a.generation == 0 || a.start >= a.end)
    {
        return unknown(Reason::InvalidAccess);
    }

    let Ok(groups) = checked_groups(producer, consumer, &index(consumer)) else {
        return unknown(Reason::IndexMismatch);
    };
    let Some(last) = groups.last() else {
        // No evidence for an existing wait is not evidence for deleting it.
        return unknown(Reason::UnexplainedWait);
    };
    let signal = if last == marks.len() {
        fence
    } else {
        marks[last]
    };
    let candidate = signal.max(protected);
    let outcome = if signal == fence {
        Outcome::Retained
    } else if candidate == original {
        Outcome::Covered
    } else {
        Outcome::Shortened
    };
    Report {
        original,
        candidate,
        outcome,
        groups,
        signal: Some(signal),
    }
}

// Index the consumer since all its accesses share one wait. Never merge
// producer ranges: a later partial write must not hide an earlier writer.
fn index(consumer: &[Access]) -> Vec<Access> {
    let mut ranges = consumer.to_vec();
    ranges.sort_unstable_by_key(|a| (a.resource, a.generation, a.write, a.start));
    ranges.dedup_by(|next, prev| {
        if (next.resource, next.generation, next.write)
            == (prev.resource, prev.generation, prev.write)
            && next.start <= prev.end
        {
            prev.end = prev.end.max(next.end);
            true
        } else {
            false
        }
    });
    ranges
}

fn intersects(ranges: &[Access], p: &Access, write: bool) -> bool {
    let key = (p.resource, p.generation, write);
    // Enhanced Barriers, Single-Queue Simultaneous Access: even disjoint
    // writes to a buffer need ordering. Look up any writer in that case.
    let whole = p.write && write;
    let i = ranges.partition_point(|a| {
        let k = (a.resource, a.generation, a.write);
        k < key || (k == key && !whole && a.end <= p.start)
    });
    ranges
        .get(i)
        .is_some_and(|a| (a.resource, a.generation, a.write) == key && (whole || a.start < p.end))
}

#[derive(Default, PartialEq, Eq)]
struct Hits {
    raw: bool,
    war: bool,
    waw: bool,
}

// Independent oracle over the raw events. No sorted keys, interval merging,
// binary search or shared conflict predicate. Check even non-winning events.
fn naive(p: &Access, consumer: &[Access]) -> Hits {
    let mut hits = Hits::default();
    for c in consumer {
        if p.generation != c.generation || p.resource != c.resource {
            continue;
        }
        let overlap = p.start.max(c.start) < p.end.min(c.end);
        match (p.write, c.write) {
            (true, true) => hits.waw = true,
            (true, false) => hits.raw |= overlap,
            (false, true) => hits.war |= overlap,
            (false, false) => {}
        }
    }
    hits
}

fn checked_groups(
    producer: &[Access],
    consumer: &[Access],
    ranges: &[Access],
) -> Result<Groups, ()> {
    let mut groups = Groups::default();
    for p in producer {
        let hits = Hits {
            raw: p.write && intersects(ranges, p, false),
            war: !p.write && intersects(ranges, p, true),
            waw: p.write && intersects(ranges, p, true),
        };
        if hits != naive(p, consumer) {
            return Err(());
        }
        if hits.raw {
            groups.raw = groups.raw.max(Some(p.group));
        }
        if hits.war {
            groups.war = groups.war.max(Some(p.group));
        }
        if hits.waw {
            groups.waw = groups.waw.max(Some(p.group));
        }
    }
    Ok(groups)
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_GROUP_AUDIT").as_deref() == Ok("1") && super::timeline::on()
    })
}

/// Only the explicit textures. Never interpret a projection as proof of
/// visibility for the whole flight. There may be untracked bindless access.
#[derive(Default)]
pub(super) struct TextureGroups {
    accesses: Vec<Access>,
    marks: Option<Vec<u64>>,
    overflow: bool,
}

impl TextureGroups {
    pub(super) fn record(&mut self, resource: usize, generation: u64, write: bool, group: usize) {
        if self.accesses.len() >= MAX_ACCESSES {
            self.overflow = true;
            return;
        }
        self.accesses.push(Access {
            resource,
            generation,
            start: 0,
            end: 1,
            write,
            group,
        });
    }
    pub(super) fn finish(&mut self, marks: &[u64]) {
        if marks.len() <= MAX_ACCESSES {
            self.marks = Some(marks.to_vec());
        }
    }
}

/// Observe the last relevant producer. No candidate escapes into the scheduler.
pub(super) fn observe(
    queue: usize,
    producer: &super::Touch,
    consumer: &super::Touch,
    fence: u64,
    floor: u64,
) {
    let Some((p, c)) = producer.groups.as_ref().zip(consumer.groups.as_ref()) else {
        super::timeline::push("untracked", queue, [fence, floor, 0, 0]);
        return;
    };
    let Some(marks) = &p.marks else { return };
    let report = compare(
        &p.accesses,
        &c.accesses,
        marks,
        fence,
        floor,
        !p.overflow && !c.overflow,
    );
    let mut risks = 0;
    for t in [producer, consumer] {
        if t.textures.values().any(|u| u.bracket) {
            risks |= 1;
        }
        if !t.card.is_empty() || !t.fills.is_empty() || !t.steps.is_empty() {
            risks |= 2;
        }
        if !t.held.is_empty() || !t.writes.is_empty() || !t.reads.is_empty() {
            risks |= 4;
        }
    }
    let name = match report.outcome {
        Outcome::Shortened => "earlier",
        Outcome::Retained => "last_group",
        Outcome::Covered => "covered",
        Outcome::Unknown(Reason::IndexMismatch) => "index_mismatch",
        Outcome::Unknown(_) => "unknown_group",
    };
    super::timeline::push(
        name,
        queue,
        [fence, floor, report.signal.unwrap_or(0), risks],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn access(group: usize, write: bool, start: usize, end: usize) -> Access {
        Access {
            resource: 1,
            generation: 1,
            start,
            end,
            write,
            group,
        }
    }

    #[test]
    fn real_marks_and_other_waits() {
        let p = [access(0, true, 0, 8), access(1, true, 8, 16)];
        let c = [access(0, false, 0, 8)];
        let report = compare(&p, &c, &[70], 71, 70, true);
        println!("early {report:?}");
        assert_eq!(report.outcome, Outcome::Shortened);
        assert_eq!(
            (report.original, report.candidate, report.signal),
            (71, 70, Some(70))
        );
        assert_eq!(report.groups.raw, Some(0));
        for floor in [71, 92] {
            let covered = compare(&p, &c, &[70], 71, floor, true);
            assert_eq!(covered.outcome, Outcome::Covered);
            assert_eq!(
                (covered.original, covered.candidate, covered.signal),
                (floor, floor, Some(70))
            );
        }
        let partial = compare(&p, &c, &[70, 83], 91, 83, true);
        assert_eq!((partial.signal, partial.candidate), (Some(70), 83));
        assert_eq!(partial.outcome, Outcome::Shortened);
        let tail = compare(&p, &[access(0, false, 7, 9)], &[70], 71, 0, true);
        assert_eq!((tail.outcome, tail.candidate), (Outcome::Retained, 71));
        assert_eq!(
            compare(&p[..1], &c, &[], 71, 0, true).outcome,
            Outcome::Retained
        );
    }

    #[test]
    fn readers_partial_writes_holes_and_disjoint_writers() {
        let mut p = [
            access(2, false, 9, 11),
            access(0, true, 0, 5),
            access(1, false, 8, 10),
            access(3, true, 40, 50),
            access(3, false, 11, 12),
        ];
        let c = [
            access(0, true, 12, 15),
            access(0, false, 1, 4),
            access(0, true, 8, 11),
            access(0, true, 8, 9),
            access(0, false, 11, 12),
        ];
        let report = compare(&p, &c, &[6, 12, 19], 24, 0, true);
        println!("disjoint {report:?}");
        assert_eq!(
            report.groups,
            Groups {
                raw: Some(0),
                war: Some(2),
                waw: Some(3)
            }
        );
        assert_eq!(report.outcome, Outcome::Retained);
        p[3].generation += 1;
        let report = compare(&p, &c, &[6, 12, 19], 24, 0, true);
        assert_eq!(report.groups.waw, Some(0));
        assert_eq!(report.candidate, 19);
        p[3].generation = 1;
        p[3].resource += 1;
        assert_eq!(compare(&p, &c, &[6, 12, 19], 24, 0, true), report);
    }

    #[test]
    fn incomplete_or_invalid_never_shortens() {
        use Outcome::Unknown;
        let p = access(0, true, 1, 2);
        let c = access(0, false, 1, 2);
        let check = |r: Report, why| {
            assert_eq!(r.outcome, Unknown(why));
            assert_eq!(r.original, r.candidate);
            assert_eq!(r.signal, None);
        };
        check(compare(&[p], &[c], &[10], 20, 0, false), Reason::Incomplete);
        check(
            compare(&[], &[c], &[10], 20, 0, true),
            Reason::UnexplainedWait,
        );
        check(
            compare(&[p], &[], &[10], 20, 0, true),
            Reason::UnexplainedWait,
        );
        for bad in [
            Access { resource: 0, ..p },
            Access { generation: 0, ..p },
            Access { start: 2, ..p },
            Access { start: 3, ..p },
        ] {
            check(
                compare(&[p, bad], &[c], &[10], 20, 0, true),
                Reason::InvalidAccess,
            );
            check(
                compare(&[p], &[c, bad], &[10], 20, 0, true),
                Reason::InvalidAccess,
            );
        }
        for marks in [&[0][..], &[9, 9], &[10, 9], &[20], &[21]] {
            check(
                compare(&[p], &[c], marks, 20, 0, true),
                Reason::InvalidSignals,
            );
        }
        for (fence, floor) in [(0, 0), (u64::MAX, 0), (20, u64::MAX), (20, 15)] {
            check(
                compare(&[p], &[c], &[10], fence, floor, true),
                Reason::InvalidSignals,
            );
        }
        let missing = Access { group: 2, ..p };
        check(
            compare(&[p, missing], &[c], &[10], 20, 0, true),
            Reason::InvalidSignals,
        );
        check(
            compare(&[p; 257], &[c; 256], &[10], 20, 0, true),
            Reason::Budget,
        );
    }

    #[test]
    fn oracle_rejects_a_missing_earlier_dependency_even_with_the_same_tail() {
        let p = [access(0, true, 0, 1), access(1, true, 2, 3)];
        let c = [access(0, false, 0, 1), access(0, false, 2, 3)];
        assert!(checked_groups(&p, &c, &index(&c[1..])).is_err());
        assert!(checked_groups(&p, &c, &index(&c)).is_ok());
    }

    #[test]
    fn exhaustive_two_group_replay() {
        let mut events = Vec::new();
        for resource in 1..=2 {
            for generation in 1..=2 {
                for write in [false, true] {
                    for start in 0..3 {
                        for end in start + 1..=3 {
                            events.push(Access {
                                resource,
                                generation,
                                ..access(0, write, start, end)
                            });
                        }
                    }
                }
            }
        }
        let mut counts = [0usize; 3];
        for &a in &events {
            for &b in &events {
                let p = [a, Access { group: 1, ..b }];
                for &c in &events {
                    // Brute force discrete bytes and scan backwards by execution order.
                    let expected = p.iter().rposition(|e| {
                        e.resource == c.resource
                            && e.generation == c.generation
                            && ((e.write && c.write)
                                || (e.write != c.write
                                    && (e.start..e.end)
                                        .any(|byte| (c.start..c.end).contains(&byte))))
                    });
                    let r = compare(&p, &[c], &[70], 71, 0, true);
                    assert_eq!(r.groups.last(), expected);
                    let (outcome, signal) = match expected {
                        Some(0) => (Outcome::Shortened, Some(70)),
                        Some(1) => (Outcome::Retained, Some(71)),
                        _ => (Outcome::Unknown(Reason::UnexplainedWait), None),
                    };
                    assert_eq!((r.outcome, r.signal), (outcome, signal));
                    counts[expected.unwrap_or(2)] += 1;
                }
            }
        }
        println!(
            "shortened={} retained={} unexplained={}",
            counts[0], counts[1], counts[2]
        );
        assert_eq!(counts.iter().sum::<usize>(), 110_592);
    }
}
