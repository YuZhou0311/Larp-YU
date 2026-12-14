//! Optional NVAPI latency report for a full or summary frame trace.
//! The driver reports completed frames asynchronously in a 64-entry window.
//! No waits, no marker changes and no extra device created to sample it.
use super::{c_void, version};
use crate::host::timeline;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// NV_LATENCY_RESULT_PARAMS_V1 from NVIDIA's nvapi.h. The tail also
/// covers newer fields that NVAPI added in previously reserved space.
#[repr(C)]
#[derive(Copy, Clone)]
struct Frame {
    id: u64,
    input: u64,
    simulation: [u64; 2],
    submit: [u64; 2],
    present: [u64; 2],
    driver: [u64; 2],
    os_queue: [u64; 2],
    gpu: [u64; 2],
    active_us: u32,
    frame_us: u32,
    reserved: [u8; 120],
}

#[repr(C)]
struct Report {
    version: u32,
    frames: [Frame; 64],
    reserved: [u8; 32],
}

const _: () = {
    assert!(size_of::<Frame>() == 240 && size_of::<Report>() == 15400);
    assert!(std::mem::offset_of!(Report, frames) == 8);
    assert!(std::mem::offset_of!(Frame, active_us) == 112);
};

type GetLatency = unsafe extern "C" fn(*mut c_void, *mut Report) -> i32;

pub(super) struct Reader {
    get: GetLatency,
    sampled: AtomicU64,
    latest_end: AtomicU64,
}

impl Reader {
    pub(super) fn load(query: unsafe extern "C" fn(u32) -> *mut c_void) -> Option<Self> {
        if crate::host::on_wine() || !larp_core::switch::on("LARP_REFLEX_REPORT") || !timeline::on()
        {
            return None;
        }
        // SAFETY: nvapi_QueryInterface and NvAPI_D3D_GetLatency from
        // nvapi_interface.h and nvapi.h. The parent keeps the module loaded.
        let raw = unsafe { query(0x1a58_7f9c) };
        if raw.is_null() {
            tracing::warn!("Reflex: NvAPI_D3D_GetLatency unavailable");
            return None;
        }
        let get = unsafe { std::mem::transmute::<*mut c_void, GetLatency>(raw) };
        Some(Self {
            get,
            sampled: AtomicU64::new(0),
            latest_end: AtomicU64::new(0),
        })
    }

    pub(super) fn present(&self, device: usize, frame: u64, title: u64) {
        timeline::push("rx_link", timeline::CPU, [frame, title, 0, 0]);
        // Count actual presents. Marker IDs can have holes if a title
        // simulation update is not followed by presentation.
        let count = self.sampled.fetch_add(1, Relaxed) + 1;
        if count < 96 || count % 16 != 0 {
            return;
        }
        // SAFETY: output containing only integers and byte arrays. All
        // reserved bytes are zero as required by the driver.
        let mut report: Report = unsafe { std::mem::zeroed() };
        report.version = version::<Report>();
        let begin = std::time::Instant::now();
        // SAFETY: the same live D3D12 device as SetLatencyMarker.
        let status = unsafe { (self.get)(device as *mut c_void, &mut report) };
        let us = begin.elapsed().as_micros() as u64;
        let mut returned = 0;
        if status == 0 {
            // Reports are for completed presentations, oldest first.
            // Marker IDs can be absent, have holes or arrive out of order.
            // Use completion time for deduplication and joining the rows.
            for f in &report.frames {
                let end = f.gpu[1];
                if !f.completed() || self.latest_end.fetch_max(end, Relaxed) >= end {
                    continue;
                }
                returned += 1;
                timeline::push(
                    "rx_gpu",
                    timeline::CPU,
                    [end, f.id, f.gpu[0], u64::from(f.active_us)],
                );
                timeline::push(
                    "rx_os",
                    timeline::CPU,
                    [end, f.os_queue[0], f.os_queue[1], u64::from(f.frame_us)],
                );
                timeline::push(
                    "rx_driver",
                    timeline::CPU,
                    [end, f.driver[0], f.driver[1], f.present[0]],
                );
                timeline::push(
                    "rx_cpu",
                    timeline::CPU,
                    [end, f.simulation[0], f.submit[0], f.submit[1]],
                );
            }
        }
        timeline::push(
            "rx_poll",
            timeline::CPU,
            [frame, us, u64::from(status as u32), returned],
        );
    }
}

impl Frame {
    fn completed(&self) -> bool {
        self.gpu[1] > 0 && self.gpu[1] >= self.gpu[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unfilled_or_unfinished_reports_never_advance_the_watermark() {
        // SAFETY: all-zero is the unfilled driver report.
        let mut f: Frame = unsafe { std::mem::zeroed() };
        assert!(!f.completed());
        f.id = 17;
        f.gpu = [9, 0];
        assert!(!f.completed());
        f.gpu = [9, 10];
        assert!(f.completed());
        f.id = 0;
        assert!(f.completed());
        f.gpu = [9, 8];
        assert!(!f.completed());
        assert_eq!(version::<Report>(), 0x1_3c28);
    }
}
