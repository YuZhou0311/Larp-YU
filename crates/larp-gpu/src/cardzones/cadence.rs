//! One queue timestamp just before the normal present copy list closes.
//! Read back through the same completed submission watermark as the list.
//! Missing data is explicit. A full ring must never stall the renderer.
use super::*;
use crate::host::timeline::{self, CPU};
use windows::Win32::Graphics::Dxgi::{DXGI_FRAME_STATISTICS, IDXGISwapChain3};

pub(crate) fn requested() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| larp_core::switch::on("LARP_FRAME_CADENCE")
        && !crate::host::on_wine() && timeline::on())
}

const SLOTS: usize = 16;
#[derive(Clone, Copy, PartialEq, Debug)]
struct Pending {
    frame: u64,
    submission: u64,
}

#[derive(Default)]
struct Slots([Option<Pending>; SLOTS]);

impl Slots {
    fn free(&self) -> Option<usize> {
        self.0.iter().position(Option::is_none)
    }

    fn read(&mut self, done: u64, mut completed: impl FnMut(usize, Pending)) {
        for (index, slot) in self.0.iter_mut().enumerate() {
            if let Some(value) = *slot && value.submission <= done {
                completed(index, value);
                *slot = None;
            }
        }
    }
}

pub(crate) struct Cadence {
    data: Stamps,
    hz: u64,
    slots: Slots,
}

impl Cadence {
    pub(crate) fn new(host: &crate::host::Host) -> Option<Self> {
        if !requested() { return None; }
        let (_, hz) = host.queue_clock(crate::queues::GRAPHICS)?;
        if hz == 0 { return None; }
        Some(Self { data: stamps(SLOTS as u32)?, hz, slots: Slots::default() })
    }

    pub(crate) fn record(
        &mut self,
        host: &crate::host::Host,
        list: &HostList,
        frame: u64,
        done: u64,
    ) -> Option<usize> {
        // Phase traces already calibrate both queues as lists are sent.
        // Keep this available for a light trace without per-pass timestamps.
        if !phase::timeline() && frame % 32 == 1 {
            phase::calibrate(host, crate::queues::GRAPHICS);
        }
        let data = &self.data;
        self.slots.read(done, |index, value| {
            // SAFETY: the buffer remains mapped and owned, and this slot's
            // resolve completed with its graphics submission before this read.
            let tick = unsafe { data.at.add(index).read_volatile() };
            timeline::push("present_gpu", crate::queues::GRAPHICS, [value.frame, tick, self.hz, value.submission]);
        });
        let Some(index) = self.slots.free() else {
            timeline::push("cadence_full", CPU, [frame, done, 0, 0]);
            return None;
        };
        list.keep(&data.heap);
        list.keep(&data.back);
        // SAFETY: this list is open on the direct queue. Resolve only the
        // single timestamp just written. Slot reuse follows completion.
        unsafe {
            list.list.EndQuery(&data.heap, D3D12_QUERY_TYPE_TIMESTAMP, index as u32);
            list.list.ResolveQueryData(&data.heap, D3D12_QUERY_TYPE_TIMESTAMP, index as u32, 1,
                &data.back, index as u64 * 8);
        }
        Some(index)
    }

    pub(crate) fn sent(&mut self, index: usize, frame: u64, submission: u64) {
        debug_assert!(self.slots.0[index].is_none() && submission != 0);
        self.slots.0[index] = Some(Pending { frame, submission });
    }
}

/// A sampled DXGI statistic can repeat or miss refreshes. Preserve the
/// counters verbatim so incomplete stretches cannot resemble smooth flips.
pub(crate) fn display(chain: &IDXGISwapChain3, frame: u64) {
    if !requested() { return; }
    let mut s = DXGI_FRAME_STATISTICS::default();
    // SAFETY: live swap chain after Present, writable local output.
    let (last, stats) = unsafe { (chain.GetLastPresentCount(), chain.GetFrameStatistics(&mut s)) };
    match (last, stats) {
        (Ok(count), Ok(())) => {
            timeline::push("display", CPU,
                [frame, u64::from(count), u64::from(s.PresentCount), u64::from(s.PresentRefreshCount)]);
            timeline::push("refresh", CPU,
                [frame, u64::from(s.SyncRefreshCount), s.SyncQPCTime as u64, 0]);
        }
        (a, b) => {
            let code = |e: windows::core::Error| u64::from(e.code().0 as u32);
            timeline::push("display_error", CPU, [frame, a.err().map_or(0, code), b.err().map_or(0, code), 0]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_sample_can_reuse_an_in_flight_slot() {
        let mut s = Slots::default();
        for i in 0..SLOTS {
            assert_eq!(s.free(), Some(i));
            s.0[i] = Some(Pending { frame: i as u64, submission: (2*i + 1) as u64 });
        }
        s.read(0, |_, _| panic!("early readback"));
        assert!(s.free().is_none());
        let mut seen = Vec::new();
        s.read(3, |i, p| seen.push((i, p.frame)));
        assert_eq!(seen, [(0, 0), (1, 1)]);
        s.0[0] = Some(Pending { frame: 91, submission: 55 });
        s.read(3, |_, _| panic!("duplicate"));
        assert_eq!(s.free(), Some(1));
        s.read(54, |i, p| seen.push((i, p.frame)));
        assert_eq!(seen.len(), SLOTS);
        assert_eq!(s.0[0].unwrap().submission, 55);
        s.read(55, |i, p| seen.push((i, p.frame)));
        assert_eq!(seen.last(), Some(&(0, 91)));
    }
}
