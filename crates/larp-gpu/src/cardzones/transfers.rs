//! Optional COPY-queue timestamps. This queue needs a separate query heap,
//! frequency and calibration. Nothing on either consumer queue is added.
use super::{Mutex, Stamps};
use crate::host::timeline::{self, COPY};
use std::collections::VecDeque;
use std::sync::MutexGuard;
use windows::Win32::Graphics::Direct3D12::*;

const SLOTS: usize = 128;

#[derive(Clone, Copy)]
struct Pending {
    fence: u64,
    submission: u64,
    first: u32,
}

#[derive(Default)]
struct Ring {
    next: u32,
    pending: VecDeque<Pending>,
}

impl Ring {
    fn reserve(&mut self, submission: u64, fence: u64) -> Option<Pending> {
        if self.pending.len() >= SLOTS || fence == 0 {
            return None;
        }
        let first = self.next;
        self.next = (first + 2) % (2 * SLOTS as u32);
        let sample = Pending {
            fence,
            submission,
            first,
        };
        self.pending.push_back(sample);
        Some(sample)
    }

    fn completed(&mut self, done: u64) -> Option<Pending> {
        // A removed device uses u64::MAX. Never read the mapped
        // destination on the strength of that value.
        if done != u64::MAX && self.pending.front().is_some_and(|s| s.fence <= done) {
            self.pending.pop_front()
        } else {
            None
        }
    }
}

struct State {
    data: Stamps,
    ring: Ring,
    calls: u64,
}

// SAFETY: the sole raw pointer is the persistent readback mapping. The
// resource lives inside this object. The mutex protects every CPU access.
unsafe impl Send for State {}

pub(crate) struct Copies(Mutex<State>);

pub(crate) struct Recording<'a> {
    state: MutexGuard<'a, State>,
    first: u32,
}

impl Copies {
    pub(crate) fn new(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Option<Self> {
        if !larp_core::switch::on("LARP_COPY_TIMES") || crate::host::on_wine() || !timeline::on() {
            return None;
        }
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        // SAFETY: the query size and feature select this exact structure.
        unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS3,
                    (&raw mut options).cast(),
                    std::mem::size_of_val(&options) as u32,
                )
                .ok()?;
            if !options.CopyQueueTimestampQueriesSupported.as_bool()
                || queue.GetTimestampFrequency().ok()? == 0
            {
                return None;
            }
        }
        let data = super::stamps_of(
            device,
            2 * SLOTS as u32,
            D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
        )?;
        tracing::info!("COPY queue timing enabled");
        Some(Self(Mutex::new(State {
            data,
            ring: Ring::default(),
            calls: 0,
        })))
    }

    /// Called under the submission lock. A sequence of copy lists may share
    /// one upcoming fence value if the producer delays its signal.
    pub(crate) fn begin(
        &self,
        queue: &ID3D12CommandQueue,
        fence: &ID3D12Fence,
        sent: u64,
        submission: u64,
        list: &ID3D12GraphicsCommandList,
    ) -> Option<Recording<'_>> {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: this fence belongs to this queue.
        let done = unsafe { fence.GetCompletedValue() };
        if done == u64::MAX {
            return None;
        }
        while let Some(p) = state.ring.completed(done) {
            // SAFETY: the fence covers the resolve of both slots. Each slot
            // stays reserved until the sample has been consumed here.
            let (begin, end) = unsafe {
                let at = state.data.at.add(p.first as usize);
                (at.read_volatile(), at.add(1).read_volatile())
            };
            timeline::push("copy_gpu", COPY, [p.submission, p.fence, begin, end]);
        }
        if state.calls % 32 == 0 {
            super::phase::calibrated(COPY, || {
                let (mut tick, mut cpu) = (0, 0);
                // SAFETY: both outputs live for the query.
                unsafe {
                    queue.GetClockCalibration(&mut tick, &mut cpu).ok()?;
                    Some((tick, queue.GetTimestampFrequency().ok()?))
                }
            });
        }
        state.calls += 1;
        let value = sent.checked_add(1)?;
        let Some(slot) = state.ring.reserve(submission, value) else {
            timeline::push("copy_full", COPY, [submission, value, done, 0]);
            return None;
        };
        // SAFETY: an open COPY command list, a reserved query in a
        // COPY_QUEUE_TIMESTAMP heap, and a single timestamp query.
        unsafe { list.EndQuery(&state.data.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot.first) };
        timeline::push(
            "copy_issue",
            COPY,
            [submission, value, done, u64::from(slot.first)],
        );
        Some(Recording {
            state,
            first: slot.first,
        })
    }
}

impl Recording<'_> {
    pub(crate) fn finish(self, list: &ID3D12GraphicsCommandList) {
        let data = &self.state.data;
        // SAFETY: the pair is adjacent, in bounds, and exclusive until
        // the copy fence passes. The readback is permanently COPY_DEST.
        unsafe {
            list.EndQuery(&data.heap, D3D12_QUERY_TYPE_TIMESTAMP, self.first + 1);
            list.ResolveQueryData(
                &data.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                self.first,
                2,
                &data.back,
                u64::from(self.first) * 8,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_queries_reuse_only_complete_pairs_even_when_signals_are_batched() {
        let mut ring = Ring::default();
        for i in 0..SLOTS {
            let p = ring.reserve(i as u64, 1 + i as u64 / 2).unwrap();
            assert_eq!(p.first, 2 * i as u32);
        }
        assert!(ring.reserve(200, 65).is_none());
        assert!(ring.completed(u64::MAX).is_none());
        assert!(ring.completed(0).is_none());
        assert_eq!(ring.completed(1).unwrap().submission, 0);
        assert_eq!(ring.reserve(200, 65).unwrap().first, 0);
        assert_eq!(ring.completed(1).unwrap().submission, 1);
        assert!(ring.completed(1).is_none());
        let mut n = 0;
        while ring.completed(64).is_some() {
            n += 1;
        }
        assert_eq!(n, SLOTS - 2);
        assert_eq!(ring.completed(65).unwrap().submission, 200);
        assert!(ring.completed(65).is_none());
    }
}
