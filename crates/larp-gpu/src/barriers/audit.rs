//! Recording-time evidence only. Never resolve a missing copy with shadow::find:
//! it can allocate, upload or change which copy a later binding will see.
use super::{ACCESS_UNORDERED_ACCESS, BufferRecord, Global, Read, SYNC_ALL_SHADING};
use std::cell::RefCell;
use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::D3D12_HEAP_PROPERTIES;
use windows::core::Interface;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_BARRIER_AUDIT").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

// Only called for GROUP_BUFFER. Check original cardinality, including groups
// that contributed no surviving entries, before looking at the translated call.
pub(super) fn single(groups: u32, records: &[BufferRecord]) -> Option<&BufferRecord> {
    match records {
        [r] if groups == 1 => Some(r),
        _ => None,
    }
}

const UAV: Global = Global {
    sync: [SYNC_ALL_SHADING; 2],
    access: [ACCESS_UNORDERED_ACCESS; 2],
};

fn matches(r: &BufferRecord, read: &Read) -> bool {
    r.sync == UAV.sync
        && r.access == UAV.access
        && !read.orders_indirect
        && read.kept.as_slice() == [UAV]
        && read.dropped == [0; 2]
        && read.textures.is_empty()
        && read.refused == 0
        && read.widened == 0
        && read.any_access == 0
}

// A whole title buffer need not occupy a whole host buffer.
fn whole(r: &BufferRecord, at: u64, len: u64) -> bool {
    r.offset == 0
        && len != 0
        && (r.size == u64::MAX || r.size == len)
        && !crate::shadow::in_null_page(at)
        && at.checked_add(len).is_some()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Reason {
    InvalidObject,
    InvalidRange,
    Pieces,
    Heapfeed,
    Pager,
    AliasPool,
    Readback,
    Taken,
    BufferObject,
    MixedOwnership,
    CpuVisible,
    UnknownMemory,
    OwnedUnresolved,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Host {
    shadow_id: u64,
    resource: usize,
    width: u64,
    flags: i32,
    heap_type: Option<i32>,
}

// The published fed copy never changes (heapfeed::FED). Query the real
// resource once. Even a DEFAULT heap cannot make this shared buffer exclusive.
fn fed_host(copy: &crate::shadow::Shadow) -> Host {
    static FED: OnceLock<Host> = OnceLock::new();
    *FED.get_or_init(|| {
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        // SAFETY: the published shadow owns the resource throughout the query.
        let result = unsafe { copy.buffer.GetHeapProperties(Some(&mut heap), None) };
        let (width, flags) = copy.host_shape();
        Host {
            shadow_id: copy.id(),
            resource: copy.buffer.as_raw() as usize,
            width,
            flags: flags.0,
            heap_type: result.ok().map(|_| heap.Type.0),
        }
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Sample {
    object: usize,
    start: u64,
    bytes: u64,
    host: Option<Host>,
    reason: Reason,
}

fn inspect(r: &BufferRecord) -> Sample {
    let mut sample = Sample {
        object: r.resource,
        start: 0,
        bytes: 0,
        host: None,
        reason: Reason::InvalidObject,
    };
    // Only borrow the title's live object during this call. Nothing in a
    // report is ever converted back into a pointer.
    let object = r.resource as crate::object::This;
    if crate::shadow::in_null_page(r.resource as u64)
        || !object.is_aligned()
        || !crate::resource::is_resource(object)
    {
        return sample;
    }
    let Some((data, len)) = crate::resource::buffer_bytes(object) else {
        return sample;
    };
    let at = data as u64;
    sample.start = at;
    sample.bytes = len;
    if !whole(r, at, len) {
        sample.reason = Reason::InvalidRange;
        return sample;
    }
    let last = at + len - 1;
    let (start, size) = (at as usize, len as usize);
    // First known exclusion. Endpoint checks can only disqualify, never
    // establish the absence of intervening mappings. pieces::answer would
    // mark a piece bound in diagnostics, so only ask about its address range.
    sample.reason = if crate::pieces::holds(at, 1) || crate::pieces::holds(last, 1) {
        Reason::Pieces
    } else if let Some(copy) =
        crate::heapfeed::copy_holding(at, 1).or_else(|| crate::heapfeed::copy_holding(last, 1))
    {
        sample.host = Some(fed_host(copy));
        Reason::Heapfeed
    } else if crate::pager::meets_window(at, len) {
        Reason::Pager
    } else if crate::regions::pool_range_of(start).is_some()
        || crate::regions::pool_range_of(last as usize).is_some()
    {
        Reason::AliasPool
    } else if crate::copyback::readbacks::at(start).is_some() {
        Reason::Readback
    } else if crate::regions::touches_taken(start, size) {
        Reason::Taken
    } else if crate::bufobj::meets(start, size) {
        Reason::BufferObject
    } else if crate::regions::owned(start, size) {
        // Ownership of title bytes does not imply a unique DEFAULT resource.
        Reason::OwnedUnresolved
    } else if crate::regions::touches_owned(start, size) {
        Reason::MixedOwnership
    } else if crate::regions::meets_wc_heap(start, size) || crate::regions::in_coherent(start, size)
    {
        Reason::CpuVisible
    } else {
        Reason::UnknownMemory
    };
    sample
}

const WINDOW: u32 = 8192;

// Fixed storage per recording thread. The object leaderboard is a hint,
// never an identity proof. Even after overflow, reason totals remain exact.
#[derive(Default)]
struct Counts {
    calls: u32,
    signature: u32,
    reasons: [u32; Reason::OwnedUnresolved as usize + 1],
    samples: [Option<(Sample, u32)>; 32],
    overflow: u32,
    probe_ns: u64,
}

impl Counts {
    fn add(&mut self, sample: Sample) {
        self.signature += 1;
        self.reasons[sample.reason as usize] += 1;
        for slot in &mut self.samples {
            match slot {
                Some((key, hits)) if *key == sample => {
                    *hits += 1;
                    return;
                }
                None => {
                    *slot = Some((sample, 1));
                    return;
                }
                _ => {}
            }
        }
        self.overflow += 1;
    }

    fn whole(&self) -> u32 {
        self.signature
            - self.reasons[Reason::InvalidObject as usize]
            - self.reasons[Reason::InvalidRange as usize]
    }

    #[cold]
    fn log(&self, preview: bool) {
        use Reason::*;
        let n = |reason: Reason| self.reasons[reason as usize];
        let top = self.samples.iter().flatten().max_by_key(|(_, hits)| *hits);
        tracing::info!(
            thread = ?std::thread::current().id(), frame = crate::frame::current(), preview,
            calls = self.calls, signature = self.signature, whole = self.whole(),
            invalid_object = n(InvalidObject), invalid_range = n(InvalidRange),
            pieces = n(Pieces), heapfeed = n(Heapfeed), pager = n(Pager), alias_pool = n(AliasPool),
            readback = n(Readback), taken = n(Taken), buffer_object = n(BufferObject),
            mixed = n(MixedOwnership), cpu_visible = n(CpuVisible), unknown = n(UnknownMemory),
            owned_unresolved = n(OwnedUnresolved), probe_ns = self.probe_ns,
            overflow = self.overflow, top = ?top,
            "LARP_BARRIER_AUDIT single UAV (observation only)"
        );
    }
}

pub(super) fn observe(single: Option<&BufferRecord>, read: &Read) {
    thread_local! {
        static COUNTS: RefCell<(Counts, bool)> = RefCell::new((Counts::default(), false));
    }
    COUNTS.with_borrow_mut(|(counts, previewed)| {
        counts.calls += 1;
        if let Some(r) = single.filter(|r| matches(r, read)) {
            let start = std::time::Instant::now();
            counts.add(inspect(r));
            counts.probe_ns += start.elapsed().as_nanos() as u64;
            if !*previewed {
                *previewed = true;
                counts.log(true);
            }
        }
        if counts.calls == WINDOW {
            counts.log(false);
            *counts = Counts::default();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> BufferRecord {
        BufferRecord {
            sync: UAV.sync,
            access: UAV.access,
            resource: 1,
            offset: 0,
            size: u64::MAX,
        }
    }

    #[test]
    fn coalesced_duplicates_and_extra_groups_are_not_single() {
        let mut read = Read::default();
        read.take(UAV);
        read.take(UAV);
        read.host_access();
        read.coalesce_globals();
        assert_eq!(read.kept, [UAV]);
        assert!(single(1, &[record(), record()]).is_none());
        assert!(single(2, &[record()]).is_none());
        assert!(single(1, &[]).is_none());
        assert!(single(1, &[record()]).is_some());
    }

    #[test]
    fn masks_are_exact_on_both_sides_and_indirect_never_passes() {
        let mut read = Read::default();
        read.take(UAV);
        assert!(matches(&record(), &read));
        for side in 0..2 {
            for bit in 0..32 {
                let mut r = record();
                r.sync[side] ^= 1 << bit;
                assert!(!matches(&r, &read));
                let mut r = record();
                r.access[side] ^= 1 << bit;
                assert!(!matches(&r, &read));
            }
        }
        read.orders_indirect = true;
        assert!(!matches(&record(), &read));
        read.orders_indirect = false;
        read.take(super::super::FULL);
        assert!(!matches(&record(), &read));
    }

    #[test]
    fn require_full_checked_extent_and_live_object() {
        let mut r = record();
        assert_eq!(inspect(&r).reason, Reason::InvalidObject);
        assert!(whole(&r, 0x10000, 256));
        assert!(!whole(&r, 0, 256));
        assert!(!whole(&r, 0x10000, 0));
        assert!(!whole(&r, u64::MAX - 1, 2));
        r.size = 256;
        assert!(whole(&r, 0x10000, 256));
        assert!(!whole(&r, 0x10000, 257));
        r.offset = 1;
        assert!(!whole(&r, 0x10000, 256));
    }

    #[test]
    fn saturation_only_limits_object_detail() {
        let mut counts = Counts::default();
        let mut s = inspect(&record());
        for object in 1..=33 {
            s.object = object;
            counts.add(s);
        }
        s.object = 1;
        s.reason = Reason::OwnedUnresolved;
        counts.add(s);
        assert_eq!(
            (counts.signature, counts.whole(), counts.overflow),
            (34, 1, 2)
        );
        assert_eq!(counts.reasons[Reason::OwnedUnresolved as usize], 1);
    }
}
