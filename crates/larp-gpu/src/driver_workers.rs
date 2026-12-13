//! Optional contention control for post-load D3D background compilation.
//! At the menu these workers can keep all six physical cores busy even
//! after the runtime reports all listed pipelines made. Scope the change
//! to existing low priority compiler threads in this process. The render,
//! foreground driver and application thread affinities are left alone.

use windows_sys::Win32::{
    Foundation::{CloseHandle, INVALID_HANDLE_VALUE},
    System::{
        Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
        },
        SystemInformation::GROUP_AFFINITY,
        Threading::{
            GetActiveProcessorGroupCount, GetCurrentProcess, GetCurrentProcessId,
            GetProcessAffinityMask, GetProcessIdOfThread, GetThreadGroupAffinity,
            GetThreadPriority, OpenThread, SetThreadAffinityMask, THREAD_QUERY_INFORMATION,
            THREAD_SET_INFORMATION,
        },
    },
};

fn target(process: usize) -> Option<usize> {
    // A small mask can signal intentional host placement. No cross-group
    // assumptions or changes to the process-wide mask.
    (process.count_ones() >= 8).then(|| 1usize << (usize::BITS - 1 - process.leading_zeros()))
}

fn background(description: &str) -> bool {
    description
        .strip_prefix("D3D Background Thread ")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
}

pub(crate) fn limit_after_preload() {
    if !larp_core::switch::on("LARP_LIMIT_DRIVER_WORKERS")
        || crate::host::on_wine()
        || !crate::host::host().is_some_and(|host| host.is_discrete_nvidia())
    {
        return;
    }
    // SAFETY: all outputs are local values. Each opened handle is closed
    // here. Check process ownership again on the live handle before any
    // change, since a thread ID from the snapshot can be reused.
    unsafe {
        let pid = GetCurrentProcessId();
        let (mut available, mut system) = (0usize, 0usize);
        if GetActiveProcessorGroupCount() != 1
            || GetProcessAffinityMask(GetCurrentProcess(), &mut available, &mut system) == 0
        {
            return;
        }
        let Some(cpu) = target(available) else { return };
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return;
        }
        let size = size_of::<THREADENTRY32>() as u32;
        let mut info = THREADENTRY32 {
            dwSize: size,
            ..Default::default()
        };
        let mut more = Thread32First(snap, &mut info);
        let mut changed = 0;
        while more != 0 {
            if info.dwSize >= size && info.th32OwnerProcessID == pid && info.tpBasePri <= 4 {
                let thread = OpenThread(
                    THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION,
                    0,
                    info.th32ThreadID,
                );
                if !thread.is_null() {
                    let mut placement = GROUP_AFFINITY::default();
                    if GetProcessIdOfThread(thread) == pid
                        && GetThreadPriority(thread) < 0
                        && GetThreadGroupAffinity(thread, &mut placement) != 0
                        && placement.Group == 0
                        && placement.Mask == available
                        && background(&crate::stall::thread_description(thread))
                        && SetThreadAffinityMask(thread, cpu) != 0
                    {
                        changed += 1;
                    }
                    CloseHandle(thread);
                }
            }
            info.dwSize = size;
            more = Thread32Next(snap, &mut info);
        }
        CloseHandle(snap);
        tracing::info!(
            changed,
            logical_processor = cpu.trailing_zeros(),
            "driver: background workers limited after preload"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn respects_small_sparse_and_full_process_masks() {
        assert_eq!(target(0), None);
        assert_eq!(target(0x7f), None);
        assert_eq!(target(0xfff), Some(0x800));
        assert_eq!(target(0x5555), Some(0x4000));
        assert_eq!(target(usize::MAX), Some(1usize << (usize::BITS - 1)));
    }

    #[test]
    fn only_named_d3d_background_threads() {
        for name in [
            "",
            "D3D Background Thread ",
            "D3D Background Thread #1",
            "D3D Background Thread 1 main",
            "larp-flip",
            "D3D Worker 1",
        ] {
            assert!(!background(name));
        }
        assert!(background("D3D Background Thread 0"));
        assert!(background("D3D Background Thread 15"));
    }
}
