//! Optional per-class invocation counts, independent of the title's query heaps.
//! A recording owns the results until the same fence used for its time stamps.
//! Never record statistics on the COMPUTE alternative.
use crate::host::timeline;
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering::Relaxed},
};
use windows::Win32::Graphics::Direct3D12::*;

type List = ID3D12GraphicsCommandList;
type Data = D3D12_QUERY_DATA_PIPELINE_STATISTICS1;
const KIND: D3D12_QUERY_TYPE = D3D12_QUERY_TYPE_PIPELINE_STATISTICS1;
const LIMIT: u32 = 256;
const MAX_HEAPS: usize = 512;

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if !larp_core::switch::on("LARP_PIPELINE_COUNTS") || !timeline::on() {
            return false;
        }
        let Some(host) = crate::host::host() else {
            return false;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
        // SAFETY: the feature and the size match the destination.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS9,
                std::ptr::from_mut(&mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.MeshShaderPipelineStatsSupported.as_bool();
        tracing::info!(enabled = ok, "direct pipeline statistics");
        ok
    })
}

static HEAPS: AtomicUsize = AtomicUsize::new(0);

struct Permit;
impl Permit {
    fn new() -> Option<Self> {
        HEAPS
            .fetch_update(Relaxed, Relaxed, |n| (n < MAX_HEAPS).then_some(n + 1))
            .ok()?;
        Some(Self)
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        HEAPS.fetch_sub(1, Relaxed);
    }
}

struct Storage {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    mapped: *const Data,
    _permit: Permit,
    ranges: Ranges,
}

impl Storage {
    fn new(list: &List) -> Option<Box<Self>> {
        // SAFETY: the caller owns the recording.
        if unsafe { list.GetType() } != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return None;
        }
        let host = crate::host::host()?;
        let permit = Permit::new()?;
        let mut heap = None;
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1,
            Count: LIMIT,
            NodeMask: 0,
        };
        // SAFETY: checked OPTIONS9, one result per slot, same device as the list.
        unsafe { host.device.CreateQueryHeap(&desc, &mut heap) }.ok()?;
        let bytes = u64::from(LIMIT) * size_of::<Data>() as u64;
        let back = host.read_back_buffer(crate::hostmem::Pool::Diagnostics, bytes)?;
        let mut at = std::ptr::null_mut();
        // SAFETY: a persistent map of a readback buffer, held through retirement.
        unsafe { back.Map(0, None, Some(&mut at)) }.ok()?;
        if at.is_null() || !at.cast::<Data>().is_aligned() {
            return None;
        }
        Some(Box::new(Self {
            heap: heap?,
            back,
            mapped: at.cast(),
            _permit: permit,
            ranges: Ranges::default(),
        }))
    }
}

#[derive(Default)]
struct Ranges {
    keys: Vec<(u32, u64)>,
    open: bool,
}

impl Ranges {
    fn begin(&mut self, mark: u32, label: u64) -> Option<u32> {
        let at = self.keys.len() as u32;
        if at == LIMIT || self.open {
            return None;
        }
        self.keys.push((mark, label));
        self.open = true;
        Some(at)
    }

    fn end(&mut self) -> Option<u32> {
        if !std::mem::take(&mut self.open) {
            return None;
        }
        Some(self.keys.len() as u32 - 1)
    }
}

#[derive(Default)]
pub(super) struct Capture {
    storage: Option<Box<Storage>>,
    missed: u32,
    resolved: bool,
}

impl Capture {
    pub(super) fn reset(&mut self) {
        if let Some(s) = self.storage.as_mut() {
            s.ranges.keys.clear();
            s.ranges.open = false;
        }
        self.missed = 0;
        self.resolved = false;
    }

    pub(super) fn begin(&mut self, list: &List, mark: u32, label: u64) {
        if self.storage.is_none() && self.missed == 0 {
            self.storage = Storage::new(list);
        }
        if let Some(s) = self.storage.as_mut()
            && let Some(index) = s.ranges.begin(mark, label)
        {
            // SAFETY: a fresh slot below LIMIT, with no other active range.
            unsafe { list.BeginQuery(&s.heap, KIND, index) };
        } else {
            self.missed += 1;
        }
    }

    pub(super) fn end(&mut self, list: &List) {
        if let Some(s) = self.storage.as_mut()
            && let Some(index) = s.ranges.end()
        {
            // SAFETY: exactly one BeginQuery on this list at this index.
            unsafe { list.EndQuery(&s.heap, KIND, index) };
        }
    }

    pub(super) fn close(&mut self, list: &List, direct_only: bool) {
        self.end(list);
        let Some(s) = self.storage.as_ref() else {
            return;
        };
        let len = s.ranges.keys.len() as u32;
        if len != 0 && direct_only {
            // SAFETY: contiguous complete ranges and a matching, aligned destination.
            unsafe { list.ResolveQueryData(&s.heap, KIND, 0, len, &s.back, 0) };
            self.resolved = true;
        }
    }

    pub(super) fn landed(&self, queue: usize, ticks: &[u64]) {
        if self.missed != 0 {
            timeline::push("gpu_miss", queue, [ticks[0], u64::from(self.missed), 0, 0]);
        }
        let Some(s) = self.storage.as_ref().filter(|_| self.resolved) else {
            return;
        };
        for (slot, &(mark, label)) in s.ranges.keys.iter().enumerate() {
            let start = ticks[mark as usize];
            // SAFETY: landed_on runs after this list's fence. Only resolved slots
            // are read, under the list's marks lock, before reuse.
            let data = unsafe { &*s.mapped.add(slot) };
            timeline::push(
                "gpu_work",
                queue,
                [start, label, data.CSInvocations, data.PSInvocations],
            );
            if label & 1 == 0 {
                timeline::push(
                    "gpu_draw",
                    queue,
                    [
                        start,
                        data.MSInvocations,
                        data.MSPrimitives,
                        data.CPrimitives,
                    ],
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_are_packed_even_if_layer_marks_intervene_and_never_wrap() {
        let mut r = Ranges::default();
        assert_eq!(r.end(), None);
        for i in 0..LIMIT {
            assert_eq!(r.begin(i * 2 + 1, 129), Some(i));
            assert_eq!(r.begin(i * 2 + 2, 130), None);
            assert_eq!(r.end(), Some(i));
            assert_eq!(r.end(), None);
            assert_eq!(r.keys[i as usize], (i * 2 + 1, 129));
        }
        assert_eq!(r.begin(LIMIT * 2 + 1, 129), None);
        assert_eq!(r.end(), None);
        assert_eq!(r.keys.len(), LIMIT as usize);
    }
}
