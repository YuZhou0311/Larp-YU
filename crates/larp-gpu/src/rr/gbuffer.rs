//! Watches `OMSetRenderTargets` bindings to track the title's G-buffer pass at render
//! size (or any pass named by `LARP_RR_GBUFFER`), plus optional `LARP_RR_PROBE=<n>`
//! binding dump to inspect target formats on unknown scenes/builds.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::Map;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
    resource: usize,
    view_format: u32,
    format: u32,
    width: u64,
    height: u32,
}

impl Slot {
    const EMPTY: Self = Self { resource: 0, view_format: 0, format: 0, width: 0, height: 0 };
}

pub(crate) const MAX_SLOTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bound {
    pub frame: u64,
    pub dispatch_epoch: u64,
    pub slots: [usize; MAX_SLOTS],
    pub slot_count: usize,
    pub size: [u32; 2],
    // Title DSV identity, compared to the title depth input before translation.
    // Never dereference a cached depth address.
    depth_resource: usize,
}

impl Bound {
    pub(crate) fn slot(&self, index: usize) -> Option<usize> {
        self.slots.get(index).copied().filter(|_| index < self.slot_count)
    }
}

const MAX_CACHED_BINDINGS: usize = 8;

struct BindingCache {
    entries: [Option<Bound>; MAX_CACHED_BINDINGS],
}

impl Default for BindingCache {
    fn default() -> Self {
        Self::new()
    }
}

impl BindingCache {
    const fn new() -> Self {
        Self { entries: [None; MAX_CACHED_BINDINGS] }
    }

    fn record(&mut self, bound: Bound) {
        // The auxiliary pass has the same size and RTV formats as the scene.
        // Its targets return to UNDEFINED before upscaling. Keep the two
        // sets distinct even when workers finish recording in reverse order.
        if let Some(existing) = self.entries.iter_mut().flatten().find(|e| {
            e.size == bound.size && e.depth_resource == bound.depth_resource
        }) {
            if (bound.dispatch_epoch, bound.frame) >= (existing.dispatch_epoch, existing.frame) {
                *existing = bound;
            }
            return;
        }
        if let Some(empty) = self.entries.iter_mut().find(|e| e.is_none()) {
            *empty = Some(bound);
            return;
        }
        if let Some((oldest, _)) = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.map(|b| (i, (b.dispatch_epoch, b.frame))))
            .min_by_key(|&(_, key)| key)
        {
            self.entries[oldest] = Some(bound);
        }
    }

    fn for_dispatch(&self, render: [u32; 2], title_render: [u32; 2], depth: usize, epoch: u64) -> Option<Bound> {
        // Both the cropped and padded grids must match the current view.
        // A recent binding is still usable when recording straddles an epoch.
        self.entries
            .iter()
            .flatten()
            .filter(|b| b.depth_resource == depth && (b.size == render || b.size == title_render))
            .max_by_key(|b| (b.dispatch_epoch == epoch, b.frame, b.dispatch_epoch, b.size == render))
            .copied()
    }

    fn latest(&self) -> Option<Bound> {
        self.entries
            .iter()
            .flatten()
            .copied()
            .max_by_key(|b| (b.dispatch_epoch, b.frame))
    }
}

static LATEST: Mutex<BindingCache> = Mutex::new(BindingCache::new());
static DISPATCH_EPOCH: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatch_epoch() -> u64 {
    DISPATCH_EPOCH.load(Relaxed)
}

pub(crate) fn advance_dispatch_epoch() -> u64 {
    DISPATCH_EPOCH.fetch_add(1, Relaxed).wrapping_add(1)
}

pub(crate) fn latest() -> Option<Bound> {
    LATEST.lock().unwrap_or_else(|e| e.into_inner()).latest()
}

pub(crate) fn for_dispatch(render: [u32; 2], title_render: [u32; 2], depth: usize) -> Option<Bound> {
    LATEST.lock().unwrap_or_else(|e| e.into_inner()).for_dispatch(render, title_render, depth, dispatch_epoch())
}

pub(crate) fn pass_key(formats: &[u32]) -> String {
    let formats: Vec<String> = formats.iter().map(|&f| if f == 0 { "_".to_owned() } else { f.to_string() }).collect();
    format!("pass:{}", formats.join("/"))
}

pub(crate) fn watches(count: usize, has_depth: bool) -> bool {
    probe_frames().is_some()
        || (has_depth && super::asked() && matches!(super::map(), Some(Ok(map)) if map.pass.len() == count))
}

fn probe_frames() -> Option<u64> {
    static FRAMES: OnceLock<Option<u64>> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        let val = std::env::var("LARP_RR_PROBE").or_else(|_| std::env::var("DARNER_RR_PROBE")).ok()?;
        match val.trim().parse::<u64>().ok()? {
            0 => None,
            1 => Some(120),
            n => Some(n.min(10_000)),
        }
    })
}

fn probe_dir() -> PathBuf {
    std::env::var_os("LARP_RR_PROBE_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

#[derive(Default)]
struct Entry {
    count: u64,
    first_order: usize,
    last_frame: u64,
    depth_format: u32,
    depth_resource: usize,
    example: Vec<Slot>,
}

struct Probe {
    frames: u64,
    first_frame: Option<u64>,
    finished: bool,
    bindings: u64,
    entries: BTreeMap<String, Entry>,
}

static PROBE: Mutex<Option<Probe>> = Mutex::new(None);
const G_BUFFER_LIKE: (usize, u64, u32) = (3, 640, 360);

fn looks_like_gbuffer(slots: &[Slot]) -> bool {
    let live = slots.iter().filter(|s| s.resource != 0).collect::<Vec<_>>();
    live.len() >= G_BUFFER_LIKE.0
        && live.iter().all(|s| s.width >= G_BUFFER_LIKE.1 && s.height >= G_BUFFER_LIKE.2)
}

fn fits(slots: &[Slot], map: &Map, has_depth: bool) -> Option<[u32; 2]> {
    if !has_depth || slots.len() != map.pass.len() {
        return None;
    }
    if !slots.iter().zip(&map.pass).all(|(s, &f)| (s.resource == 0 && f == 0) || (s.resource != 0 && s.view_format == f)) {
        return None;
    }
    let mut size: Option<[u32; 2]> = None;
    for (_, slot) in map.slots() {
        let s = slots.get(slot)?;
        if s.resource == 0 {
            return None;
        }
        let target = [u32::try_from(s.width).ok()?, s.height];
        if *size.get_or_insert(target) != target {
            return None;
        }
    }
    size
}

fn record_probe(frame: u64, slots: &[Slot], depth_resource: usize, depth_format: u32, key: &str, frames: u64) {
    let report;
    {
        let mut guard = PROBE.lock().unwrap_or_else(|e| e.into_inner());
        let probe = guard.get_or_insert_with(|| Probe {
            frames,
            first_frame: None,
            finished: false,
            bindings: 0,
            entries: BTreeMap::new(),
        });
        if probe.finished {
            return;
        }
        if probe.first_frame.is_none() {
            if !looks_like_gbuffer(slots) {
                return;
            }
            probe.first_frame = Some(frame);
        }
        let first = probe.first_frame.unwrap_or(frame);
        if frame < first + probe.frames {
            probe.bindings += 1;
            let order = probe.entries.len() + 1;
            let entry = probe.entries.entry(key.to_owned()).or_insert_with(|| Entry {
                first_order: order,
                ..Default::default()
            });
            entry.count += 1;
            entry.last_frame = frame;
            entry.depth_format = depth_format;
            entry.depth_resource = depth_resource;
            entry.example = slots.to_vec();
            return;
        }
        probe.finished = true;
        let mut rows: Vec<_> = probe.entries.iter().collect();
        rows.sort_by_key(|(_, e)| (std::cmp::Reverse(e.count), e.first_order));
        let mut out = String::new();
        let _ = writeln!(out, "# Ray Reconstruction G-buffer probe: {} bindings across frames {first}..{}", probe.bindings, first + probe.frames);
        for (k, e) in rows {
            let _ = writeln!(out, "{}  (count={}, order={}, last_frame={}, depth={:#x} f{})", k, e.count, e.first_order, e.last_frame, e.depth_resource, e.depth_format);
            for (i, s) in e.example.iter().enumerate() {
                let _ = writeln!(out, "  slot {i}: res={:#x} view=f{} tex=f{} {}x{}", s.resource, s.view_format, s.format, s.width, s.height);
            }
        }
        report = Some((first, first + probe.frames - 1, out));
    }
    if let Some((start, end, body)) = report {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let path = probe_dir().join(format!("rr-gbuffer-{secs}.txt"));
        match std::fs::write(&path, body) {
            Ok(()) => tracing::info!(path = %path.display(), frames = format_args!("{start}..={end}"), "LARP_RR_PROBE: wrote G-buffer bindings"),
            Err(e) => tracing::warn!(path = %path.display(), "LARP_RR_PROBE: write failed: {e}"),
        }
    }
}

/// A missing RTV still occupies its position. Zero format on a live
/// target is determined from its underlying resource, so defer that test.
fn possible<T>(pass: &[u32], slots: &[Option<(usize, u32, T)>], depth: usize) -> bool {
    depth != 0
        && slots.len() == pass.len()
        && slots.iter().zip(pass).all(|(slot, &expected)| match slot {
            None => expected == 0,
            Some((_, fmt, _)) => *fmt == 0 || *fmt == expected,
        })
}

/// Borrow the host RTVs already resolved by the caller. Only title addresses
/// survive this call. The consumer still pins and validates them at dispatch.
pub(crate) fn bound(slots: &[Option<(usize, u32, &ID3D12Resource)>], depth_resource: usize, depth_format: u32) {
    let map = if super::asked() { super::map().and_then(Result::ok) } else { None };
    let want_probe = probe_frames();
    if want_probe.is_none() && !map.is_some_and(|m| possible(&m.pass, slots, depth_resource)) {
        return;
    }
    let count = slots.len().min(MAX_SLOTS);
    let mut resolved = [Slot::EMPTY; MAX_SLOTS];
    for (dst, &slot) in resolved[..count].iter_mut().zip(&slots[..count]) {
        let Some((resource, view_format, texture)) = slot else { continue };
        // SAFETY: same live texture as the RTV on this command list.
        let desc = unsafe { texture.GetDesc() };
        *dst = Slot {
            resource,
            view_format: if view_format != 0 { view_format } else { desc.Format.0 as u32 },
            format: desc.Format.0 as u32,
            width: desc.Width,
            height: desc.Height,
        };
    }
    let frame = crate::queue::presented() + 1;
    let resolved_slice = &resolved[..count];
    if let Some(map) = map && let Some(size) = fits(resolved_slice, map, depth_resource != 0) {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Relaxed) {
            let mut formats = [0u32; MAX_SLOTS];
            for (i, s) in resolved_slice.iter().enumerate() {
                formats[i] = if s.resource == 0 { 0 } else { s.view_format };
            }
            let key = pass_key(&formats[..count]);
            let slot_desc: Vec<(usize, u32, u32)> = resolved_slice
                .iter()
                .enumerate()
                .map(|(i, s)| (i, s.view_format, s.format))
                .collect();
            tracing::info!(pass = %key, ?size, slots = ?slot_desc, "Ray Reconstruction: G-buffer pass matched");
        }
        let mut slot_addrs = [0usize; MAX_SLOTS];
        for (i, s) in resolved_slice.iter().enumerate() {
            slot_addrs[i] = s.resource;
        }
        LATEST.lock().unwrap_or_else(|e| e.into_inner()).record(Bound {
            frame,
            dispatch_epoch: dispatch_epoch(),
            slots: slot_addrs,
            slot_count: count,
            size,
            depth_resource,
        });
    }
    if let Some(frames) = want_probe && crate::dlss::evaluated_count() > 0 {
        let mut formats = [0u32; MAX_SLOTS];
        for (i, s) in resolved_slice.iter().enumerate() {
            formats[i] = if s.resource == 0 { 0 } else { s.view_format };
        }
        let key = pass_key(&formats[..count]);
        record_probe(frame, resolved_slice, depth_resource, depth_format, &key, frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bound_with(frame: u64, dispatch_epoch: u64, addrs: &[usize], size: [u32; 2]) -> Bound {
        let mut slots = [0usize; MAX_SLOTS];
        let slot_count = addrs.len().min(MAX_SLOTS);
        slots[..slot_count].copy_from_slice(&addrs[..slot_count]);
        Bound { frame, dispatch_epoch, slots, slot_count, size, depth_resource: 42 }
    }

    #[test]
    fn gbuffer_prefilter_preserves_holes_and_defers_implicit_formats() {
        let slots = [Some((1, 29, ())), None, Some((2, 0, ()))];
        assert!(possible(&[29, 0, 28], &slots, 1));
        assert!(!possible(&[29, 28, 28], &slots, 1));
        assert!(!possible(&[28, 0, 28], &slots, 1));
        assert!(!possible(&[29, 0, 28], &slots, 0));
        assert!(!possible(&[29, 0], &slots, 1));
        let cached = bound_with(1, 1, &[1, 2], [2560, 1440]);
        assert_eq!(cached.slot(1), Some(2));
        assert_eq!(cached.slot(2), None);
        assert_eq!(cached.slot(MAX_SLOTS), None);
    }

    #[test]
    fn equal_size_auxiliary_pass_never_supplies_scene_guides() {
        let padded = [1920, 1088];
        let render = [1920, 1080];
        let main = bound_with(100, 5, &[1, 2, 3], padded);
        let other = Bound { depth_resource: 77, ..bound_with(100, 5, &[7, 8, 9], padded) };
        for order in [[main, other], [other, main]] {
            let mut cache = BindingCache::new();
            for b in order {
                cache.record(b);
            }
            assert_eq!(cache.for_dispatch(render, padded, 42, 5), Some(main));
            assert_eq!(cache.for_dispatch(render, padded, 77, 5), Some(other));
            assert_eq!(cache.for_dispatch(render, padded, 99, 5), None);
            // Even an exact grid match in the new epoch belongs to a different view.
            cache.record(Bound { size: render, dispatch_epoch: 6, ..other });
            assert_eq!(cache.for_dispatch(render, padded, 42, 6), Some(main));
        }
    }

    #[test]
    fn late_worker_cannot_republish_an_older_set() {
        let size = [1920, 1088];
        let mut cache = BindingCache::new();
        let newer = bound_with(11, 2, &[7, 8, 9], size);
        cache.record(newer);
        cache.record(bound_with(10, 1, &[1, 2, 3], size));
        cache.record(bound_with(10, 2, &[4, 5, 6], size));
        assert_eq!(cache.for_dispatch(size, size, 42, 2), Some(newer));
    }

    #[test]
    fn auxiliary_pass_does_not_overwrite_main_render_size() {
        let mut cache = BindingCache::new();
        cache.record(bound_with(100, 1, &[1, 2, 3], [2560, 1440]));
        cache.record(bound_with(100, 1, &[9, 8, 7], [1024, 1024]));
        let main = cache.for_dispatch([2560, 1440], [2560, 1440], 42, 1).expect("main render size must stay cached");
        assert_eq!(&main.slots[..main.slot_count], &[1, 2, 3]);
        assert_eq!(main.frame, 100);
    }

    #[test]
    fn other_size_is_not_a_match() {
        let mut cache = BindingCache::new();
        cache.record(bound_with(100, 1, &[9, 8, 7], [1024, 1024]));
        assert!(cache.for_dispatch([2560, 1440], [2560, 1440], 42, 1).is_none());
        assert_eq!(cache.latest().map(|b| b.size), Some([1024, 1024]));
    }

    #[test]
    fn same_size_new_frame_overwrites_old_frame_and_evicts_oldest_over_cap() {
        let mut cache = BindingCache::new();
        cache.record(bound_with(10, 1, &[1], [2560, 1440]));
        cache.record(bound_with(11, 2, &[2], [2560, 1440]));
        let updated = cache.for_dispatch([2560, 1440], [2560, 1440], 42, 1).unwrap();
        assert_eq!(updated.frame, 11);
        assert_eq!(updated.dispatch_epoch, 2);
        assert_eq!(&updated.slots[..updated.slot_count], &[2]);

        for i in 1..=MAX_CACHED_BINDINGS {
            cache.record(bound_with(20 + i as u64, 10 + i as u64, &[i], [640 + i as u32, 480]));
        }
        assert!(cache.for_dispatch([2560, 1440], [2560, 1440], 42, 1).is_none(), "oldest size must be evicted when cap is exceeded");
    }

    #[test]
    fn current_dispatch_epoch_wins_over_a_previous_grid() {
        let mut cache = BindingCache::new();
        let cropped = [1920, 1080];
        let padded = [1920, 1088];
        cache.record(bound_with(100, 5, &[1, 2], cropped));
        cache.record(bound_with(100, 6, &[3, 4], padded));
        let matched = cache.for_dispatch(cropped, padded, 42, 6).unwrap();
        assert_eq!(&matched.slots[..matched.slot_count], &[3, 4]);
    }
}
