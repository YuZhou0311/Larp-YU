//! The colour of a presented frame without the title's interface, for
//! frame generation's UI exclusion (DLSS-G's `DLSSG.HUDLess`, FSR's
//! `hudless`): where the interface is drawn into the texture the title
//! presents by one triangle of the interface composite, the texture as it
//! is before that draw is copied into one of our textures in front of it,
//! and the present after the list's submission tags the frame with the
//! copy. Mirrors `victory-gpu`'s `streamline.rs` hudless capture.
//!
//! A copy is recorded by [`before_target_draw`], called from
//! `crate::draw` before a draw into a single colour target with no
//! depth, while frame generation is on ([`wanted`]): the target is one
//! the title presents ([`SHOWN`]) and the draw is the title's interface
//! composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle, one
//! instance). One copy a list ([`crate::host::HostList::hudless`]); a
//! list that recorded one has it taken at its submission
//! ([`submitted`], from `crate::host`), and the present of its target
//! ([`presented`], from `crate::dlssfg`) takes the first copy submitted
//! for it since the target's last present.
//!
//! The hero composite's scissor ([`HERO_COMPOSITE`]) leaves a cinematic's
//! bars unwritten on the texture the title presents; the scissor is kept
//! for the present ([`take_bars`]), which repaints the bars on the frames
//! generated from the texture.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// The title's interface composite where the interface is no plane of the
/// present: one triangle that blends the interface target over the
/// frame's colour, the frame's last draw into the texture it presents.
/// The hashes are the shaders' content hashes (`pipeline.rs` `Shader::hash`,
/// blake3's first 16 hex digits), as `victory-gpu` names the same draw.
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

/// The title's hero composite where the interface is no plane of the
/// present: the draw that puts the scene into the texture the title
/// presents, before the interface composite. Its scissor leaves the bars
/// of a cinematic's aspect unwritten — they stay the target's clear
/// colour on the title's picture — and the scissor of each such draw
/// into a presented texture is kept for the present ([`take_bars`]),
/// which repaints them on the frames generated from it.
pub(crate) const HERO_COMPOSITE: [&str; 2] = ["7affbd5bbaa830f3", "7c649c422f6208e4"];

/// Whether draws are looked at for the colour without the interface:
/// frame generation is on (`crate::dlssfg`), and the capture has not been
/// switched off with `LARP_FG_HUDLESS=0` (the escape hatch if the composite
/// detection ever misbehaves on a machine: frame generation then works
/// exactly as it did before this capture existed).
fn is_wanted(off: bool, generated_each: u32, slfg_live: bool, asked_count: u32) -> bool {
    !off && (generated_each != 0 || (slfg_live && asked_count != 0))
}

#[inline]
pub(crate) fn wanted() -> bool {
    static OFF: AtomicBool = AtomicBool::new(false);
    static CHECKED: AtomicBool = AtomicBool::new(false);
    if !CHECKED.load(Ordering::Relaxed) {
        let off = std::env::var("LARP_FG_HUDLESS")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        OFF.store(off, Ordering::Relaxed);
        CHECKED.store(true, Ordering::Relaxed);
        if off {
            tracing::info!("hudless: LARP_FG_HUDLESS=0, interface capture off");
        }
    }
    is_wanted(
        OFF.load(Ordering::Relaxed),
        crate::dlssfg::generated_each(),
        crate::slfg::live(),
        crate::dlssfg::asked_count(),
    )
}

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

/// A copy of a presented texture taken in front of the interface composite.
struct Copied<T> {
    id: u64,
    /// The host texture copied (its address).
    target: usize,
    key: usize,
    texture: T,
}

static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

const HUD_RING: usize = 6;

/// A copy handed to frame generation, holding an `Arc` lease until the
/// generator's GPU work retires so its ring slot cannot be overwritten early.
#[derive(Clone)]
pub(crate) struct CopyLease<T = ID3D12Resource> {
    pub(crate) texture: T,
    _reading: Arc<()>,
}

pub(crate) type HudlessCopy = CopyLease<ID3D12Resource>;

struct HudlessSlot<T> {
    key: usize,
    texture: T,
    submitted_fence: u64,
    reading: Arc<()>,
}

/// The textures the copies go to in turn (a present reads one while later
/// lists may already be recorded), with their size and format.
struct HudlessTextures<T> {
    size: [u32; 2],
    format: i32,
    slots: [HudlessSlot<T>; HUD_RING],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcquireError {
    AllocFailed,
    RingBusy,
}

/// Ring and queue state for HUDless captures, kept generic over the texture
/// handle so ring exhaustion, lease retirement, resize, and fallback paths can
/// be exercised directly without a hardware D3D12 device.
struct HudlessRing<T> {
    pending: Vec<Copied<T>>,
    submitted: Vec<Copied<T>>,
    textures: Option<HudlessTextures<T>>,
}

impl<T> HudlessRing<T> {
    const fn new() -> Self {
        Self {
            pending: Vec::new(),
            submitted: Vec::new(),
            textures: None,
        }
    }
}

impl<T: Clone> HudlessRing<T> {
    fn acquire(
        &mut self,
        id: u64,
        target: usize,
        size: [u32; 2],
        format: i32,
        finished: u64,
        mut make_slot: impl FnMut() -> Option<(T, usize)>,
    ) -> Result<T, AcquireError> {
        if self
            .textures
            .as_ref()
            .is_none_or(|t| t.size != size || t.format != format)
        {
            let mut slots = Vec::with_capacity(HUD_RING);
            for _ in 0..HUD_RING {
                let Some((texture, key)) = make_slot() else {
                    return Err(AcquireError::AllocFailed);
                };
                slots.push(HudlessSlot {
                    key,
                    texture,
                    submitted_fence: 0,
                    reading: Arc::new(()),
                });
            }
            let slots: [HudlessSlot<T>; HUD_RING] =
                slots.try_into().map_err(|_| AcquireError::AllocFailed)?;
            self.textures = Some(HudlessTextures { size, format, slots });
        }
        self.pending.retain(|c| id.saturating_sub(c.id) < 16);
        let slots = &self
            .textures
            .as_ref()
            .ok_or(AcquireError::AllocFailed)?
            .slots;
        let busy = |s: &HudlessSlot<T>| {
            let in_queue = self
                .pending
                .iter()
                .chain(self.submitted.iter())
                .any(|c| c.key == s.key);
            slot_busy(finished, s.submitted_fence, &s.reading, in_queue)
        };
        for i in 0..HUD_RING {
            let pick = (id as usize + i) % HUD_RING;
            if !busy(&slots[pick]) {
                let texture = slots[pick].texture.clone();
                self.pending.push(Copied {
                    id,
                    target,
                    key: slots[pick].key,
                    texture: texture.clone(),
                });
                return Ok(texture);
            }
        }
        Err(AcquireError::RingBusy)
    }

    fn submitted(&mut self, id: u64, started_fence: u64) {
        if id == 0 {
            return;
        }
        let Some(at) = self.pending.iter().position(|c| c.id == id) else {
            return;
        };
        let copied = self.pending.swap_remove(at);
        let key = copied.key;
        if self.submitted.len() >= 8 {
            self.submitted.remove(0);
        }
        self.submitted.push(copied);
        if let Some(textures) = self.textures.as_mut() {
            for slot in &mut textures.slots {
                if slot.key == key {
                    slot.submitted_fence = slot.submitted_fence.max(started_fence);
                    break;
                }
            }
        }
    }

    fn presented(&mut self, shown: usize, started_fence: u64) -> Option<CopyLease<T>> {
        let first = self
            .submitted
            .iter()
            .position(|c| c.target == shown)
            .map(|i| self.submitted.remove(i));
        self.submitted.retain(|c| c.target != shown);
        first.map(|copy| {
            let mut reading = None;
            if let Some(textures) = self.textures.as_mut() {
                for slot in &mut textures.slots {
                    if slot.key == copy.key {
                        slot.submitted_fence = slot.submitted_fence.max(started_fence);
                        reading = Some(slot.reading.clone());
                        break;
                    }
                }
            }
            CopyLease {
                texture: copy.texture,
                _reading: reading.unwrap_or_else(|| Arc::new(())),
            }
        })
    }
}

static HUD_RING_STATE: Mutex<HudlessRing<ID3D12Resource>> = Mutex::new(HudlessRing::new());

/// The scissor rects of the hero composite's draws into each presented
/// texture ([`hero_scissor`]), drained by [`take_bars`] at its present.
static BARS: Mutex<Vec<(usize, RECT)>> = Mutex::new(Vec::new());

// Since the last line about it (every ten seconds): copies recorded,
// presents tagged with one, presents with frame generation on that had
// none, composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture; the
// hero composite's draws whose scissor was kept, and the presents that
// repaint bars on generated frames.
static HUD_COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;
const HUD_BUSY: usize = 6;
const HUD_BAR_DRAWS: usize = 7;
const HUD_BAR_FRAMES: usize = 8;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the card's time in the copy [`before_target_draw`] records goes
/// under (`crate::cardzones`): the draw behind it takes a mark of its own.
pub(crate) const CARD_COPY: &str =
    "layer: frame generation's copy of the colour without the interface";

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents ([`SHOWN`]) and
/// the draw is the title's hero composite ([`HERO_COMPOSITE`]), its
/// scissor is kept for the present ([`take_bars`]); if it is the title's
/// interface composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle,
/// one instance), the target as it is now, the frame without the
/// interface, is copied into a texture of ours, recorded into `list` in
/// front of the draw; the present after the list's submission takes it as
/// the colour without the interface. One copy a list. Other pipelines
/// that draw into a presented texture are named in the log once each with
/// their shader hashes: the interface is in the copy if one of them draws
/// it before the composite, and the hashes say whether the composite's are
/// [`INTERFACE_COMPOSITE`]'s.
pub(crate) fn before_target_draw(
    list: &HostList,
    target: This,
    pipeline: &HostPipeline,
    triangle: bool,
    scissors: &[RECT],
) {
    let Some(texture) = crate::resource::host_resource(target) else {
        return;
    };
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        return;
    }
    if HERO_COMPOSITE
        .iter()
        .all(|hash| pipeline.stages.iter().any(|s| s.shader.hash == *hash))
    {
        hero_scissor(shown, scissors);
    }
    let composite =
        triangle && INTERFACE_COMPOSITE.iter().all(|hash| pipeline.stages.iter().any(|s| s.shader.hash == *hash));
    if !composite {
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Ordering::Relaxed);
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let key = std::ptr::from_ref(pipeline) as usize;
        let mut seen = lock(&SEEN);
        if !seen.contains(&key) && seen.len() < 24 {
            seen.push(key);
            let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
            tracing::info!(
                pipeline = %pipeline.name,
                state = %pipeline.state,
                triangle,
                hashes = ?hashes,
                after_the_copy_in_its_list = list.hudless() != 0,
                "frame generation: this pipeline draws into the texture the title presents (the scene's \
                 composite does; an interface drawn here before the interface composite would be in the \
                 colour without the interface)"
            );
        }
        return;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    // The target's host copy and the layout it is in at this point of the
    // list's recording: the copy's barriers bracket from and back to it.
    let Some(host_texture) = crate::resource::host_copy(target) else { return };
    let Some(layout) = list.layout_now(&host_texture) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource; no colour without \
                 the interface is copied for it (said once)"
            );
        }
        return;
    };
    let Some(copy) = hudless_texture(texture, shown, id) else { return };
    crate::cardzones::own(list, CARD_COPY);
    // To a layout that holds the copy's read, the copy, back to the layout
    // the draw's own preparation finds it in.
    let [to, back] = crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    // SAFETY: an open list; the source is in a copy-source layout in it,
    // ours is a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(&copy, texture) };
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
    list.keep(&copy);
    // The host copy outlives the title's release of its resource until the
    // list has run.
    list.hold(Box::new(host_texture));
    list.mark_hudless(id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "frame generation: the colour without the interface is copied in front of the title's \
             interface composite (first time)"
        );
    }
}

/// Before a draw of the hero composite ([`HERO_COMPOSITE`]) into presented
/// texture `shown` (its address): its scissor, under which a cinematic's
/// aspect leaves the bars unwritten, is kept for the present
/// ([`take_bars`]).
pub(crate) fn hero_scissor(shown: usize, scissors: &[RECT]) {
    if scissors.is_empty() {
        return;
    }
    let mut bars = lock(&BARS);
    let mut added = false;
    for sc in scissors {
        let r = RECT {
            left: sc.left.max(0),
            top: sc.top.max(0),
            right: sc.right,
            bottom: sc.bottom,
        };
        if r.left >= r.right || r.top >= r.bottom {
            continue;
        }
        if bars.iter().any(|(t, s)| *t == shown && *s == r) {
            continue;
        }
        bars.push((shown, r));
        added = true;
    }
    if added {
        HUD_COUNTS[HUD_BAR_DRAWS].fetch_add(1, Ordering::Relaxed);
        // A frame's worth of draws; entries of textures never presented
        // again are let go with the oldest.
        if bars.len() > 128 {
            let n = bars.len() - 128;
            bars.drain(..n);
        }
    }
}

/// The rectangles of presented texture `shown` (its address; `size` its
/// width and height) the hero composite's scissor left unwritten since
/// its last present — a cinematic's bars, which stay the clear colour on
/// the title's picture — for the frames generated from it to repaint.
/// The recorded scissors are drained; empty where they covered the whole
/// texture (no bars).
pub(crate) fn take_bars(shown: usize, size: [u32; 2]) -> Vec<RECT> {
    let scissors = {
        let mut bars = lock(&BARS);
        let mut out = Vec::new();
        bars.retain(|(t, r)| {
            if *t == shown {
                out.push(*r);
                false
            } else {
                true
            }
        });
        out
    };
    if scissors.is_empty() {
        return Vec::new();
    }
    let bars = complement(&scissors, size);
    if !bars.is_empty() {
        HUD_COUNTS[HUD_BAR_FRAMES].fetch_add(1, Ordering::Relaxed);
    }
    bars
}

/// What of `size` ([width, height]) the `scissors` do not cover, as
/// rectangles: the bars. The scissors' union is taken out of the whole
/// texture, rectangle by rectangle; past a bound the answer is none (a
/// scissor set that is not a few rectangles is not a cinematic's).
fn complement(scissors: &[RECT], size: [u32; 2]) -> Vec<RECT> {
    let whole = RECT {
        left: 0,
        top: 0,
        right: size[0] as i32,
        bottom: size[1] as i32,
    };
    let mut free = vec![whole];
    for sc in scissors {
        let cut = RECT {
            left: sc.left.clamp(whole.left, whole.right),
            top: sc.top.clamp(whole.top, whole.bottom),
            right: sc.right.clamp(whole.left, whole.right),
            bottom: sc.bottom.clamp(whole.top, whole.bottom),
        };
        if cut.left >= cut.right || cut.top >= cut.bottom {
            continue;
        }
        let mut next: Vec<RECT> = Vec::with_capacity(free.len() + 3);
        for r in free.drain(..) {
            if cut.right <= r.left
                || cut.left >= r.right
                || cut.bottom <= r.top
                || cut.top >= r.bottom
            {
                next.push(r);
                continue;
            }
            let xl = r.left.max(cut.left);
            let xr = r.right.min(cut.right);
            let yt = r.top.max(cut.top);
            let yb = r.bottom.min(cut.bottom);
            if cut.left > r.left {
                next.push(RECT { left: r.left, top: r.top, right: xl, bottom: r.bottom });
            }
            if cut.right < r.right {
                next.push(RECT { left: xr, top: r.top, right: r.right, bottom: r.bottom });
            }
            if yt > r.top {
                next.push(RECT { left: xl, top: r.top, right: xr, bottom: yt });
            }
            if yb < r.bottom {
                next.push(RECT { left: xl, top: yb, right: xr, bottom: r.bottom });
            }
        }
        if next.len() > 256 {
            return Vec::new();
        }
        free = next;
    }
    free.retain(|r| r.left < r.right && r.top < r.bottom);
    free
}

fn slot_busy(finished: u64, submitted_fence: u64, reading: &Arc<()>, in_queue: bool) -> bool {
    finished < submitted_fence || Arc::strong_count(reading) > 1 || in_queue
}

/// Validates that a presented target is a plain single-mip single-sample 2D
/// texture of a swap-chain-copyable format, returning its size and copy format.
fn copy_spec(desc: &D3D12_RESOURCE_DESC) -> Option<([u32; 2], DXGI_FORMAT)> {
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain)?;
    Some(([desc.Width as u32, desc.Height], format))
}

/// One of the six textures the colour without the interface is copied to
/// (the first of them, from `id` on, that no pending or submitted copy
/// still names, whose copy submission has finished, and whose previous
/// FG read lease has retired), made like `target` in the swap chain's
/// format; `None` if `target` is no plain 2D texture of a format that is
/// shown, allocation fails, or all six are in use.
fn hudless_texture(target: &ID3D12Resource, shown: usize, id: u64) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let Some((size, format)) = copy_spec(&desc) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the colour without the \
                 interface; none is tagged (said once)"
            );
        }
        return None;
    };
    let mut ours = desc;
    ours.Format = format;
    ours.Flags = D3D12_RESOURCE_FLAG_NONE;
    ours.Alignment = 0;
    let finished = crate::host::finished();
    let res = lock(&HUD_RING_STATE).acquire(id, shown, size, format.0, finished, || {
        let texture = crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let key = texture.as_raw() as usize;
        Some((texture, key))
    });
    match res {
        Ok(tex) => Some(tex),
        Err(AcquireError::AllocFailed) => None,
        Err(AcquireError::RingBusy) => {
            HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    if id == 0 {
        return;
    }
    let fence = crate::host::started();
    lock(&HUD_RING_STATE).submitted(id, fence);
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface. Called for every
/// present, frame generation or not: a copy is never left for a later
/// frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource) -> Option<HudlessCopy> {
    let shown_addr = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let fence = crate::host::started();
    let copy = lock(&HUD_RING_STATE).presented(shown_addr, fence);
    if copy.is_some() {
        HUD_COUNTS[HUD_TAGGED].fetch_add(1, Ordering::Relaxed);
    } else if wanted() {
        HUD_COUNTS[HUD_MISSING].fetch_add(1, Ordering::Relaxed);
    }
    // Every ten seconds: where the copies stand.
    static REPORT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut report = lock(&REPORT);
    let now = std::time::Instant::now();
    if report.is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_secs(10)) {
        *report = Some(now);
        drop(report);
        let take = |n: usize| HUD_COUNTS[n].swap(0, Ordering::Relaxed);
        tracing::debug!(
            copies = take(HUD_COPIES),
            tagged = take(HUD_TAGGED),
            missing = take(HUD_MISSING),
            composites = take(HUD_COMPOSITES),
            again = take(HUD_AGAIN),
            others = take(HUD_OTHERS),
            busy = take(HUD_BUSY),
            bar_draws = take(HUD_BAR_DRAWS),
            bar_frames = take(HUD_BAR_FRAMES),
            "frame generation: hudless copies, last ten seconds"
        );
    }
    copy
}

#[cfg(test)]
mod tests {
    use std::sync::Weak;
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_BUFFER;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_SAMPLE_DESC,
    };

    use super::*;

    #[derive(Clone, Debug)]
    struct FakeTexture {
        key: usize,
        size: [u32; 2],
        _live: Arc<()>,
    }

    struct FakeAllocator {
        next_key: usize,
        allocated: Vec<(usize, [u32; 2], Weak<()>)>,
    }

    impl FakeAllocator {
        fn new() -> Self {
            Self {
                next_key: 1,
                allocated: Vec::new(),
            }
        }

        fn alloc(&mut self, size: [u32; 2]) -> (FakeTexture, usize) {
            let key = self.next_key;
            self.next_key += 1;
            let live = Arc::new(());
            self.allocated.push((key, size, Arc::downgrade(&live)));
            (FakeTexture { key, size, _live: live }, key)
        }

        fn is_alive(&self, key: usize) -> bool {
            self.allocated
                .iter()
                .find(|(k, _, _)| *k == key)
                .is_some_and(|(_, _, weak)| weak.upgrade().is_some())
        }
    }

    fn capture_submit_present(
        ring: &mut HudlessRing<FakeTexture>,
        alloc: &mut FakeAllocator,
        id: u64,
        target: usize,
        size: [u32; 2],
        fence: u64,
        finished: u64,
    ) -> Result<CopyLease<FakeTexture>, AcquireError> {
        let tex = ring.acquire(id, target, size, 28, finished, || Some(alloc.alloc(size)))?;
        let key = tex.key;
        drop(tex);
        ring.submitted(id, fence);
        let lease = ring.presented(target, fence).expect("submitted copy presented");
        assert_eq!(lease.texture.key, key);
        Ok(lease)
    }

    fn assert_complement_matches_grid(scissors: &[RECT], size: [u32; 2]) {
        let out = complement(scissors, size);
        let (w, h) = (size[0] as usize, size[1] as usize);
        for r in &out {
            assert!(
                r.left >= 0 && r.top >= 0 && r.right <= size[0] as i32 && r.bottom <= size[1] as i32,
                "out-of-bounds rect {r:?} for size {size:?}"
            );
            assert!(r.left < r.right && r.top < r.bottom, "empty rect {r:?}");
        }
        for i in 0..out.len() {
            for j in (i + 1)..out.len() {
                let (a, b) = (&out[i], &out[j]);
                let disjoint = a.right <= b.left
                    || b.right <= a.left
                    || a.bottom <= b.top
                    || b.bottom <= a.top;
                assert!(disjoint, "overlapping output rects: {a:?} and {b:?}");
            }
        }
        let mut expected_covered = vec![false; w * h];
        for sc in scissors {
            let x0 = sc.left.clamp(0, size[0] as i32) as usize;
            let x1 = sc.right.clamp(0, size[0] as i32) as usize;
            let y0 = sc.top.clamp(0, size[1] as i32) as usize;
            let y1 = sc.bottom.clamp(0, size[1] as i32) as usize;
            if x0 < x1 && y0 < y1 {
                for y in y0..y1 {
                    expected_covered[y * w + x0..y * w + x1].fill(true);
                }
            }
        }
        let mut actual_uncovered = vec![0u8; w * h];
        for r in &out {
            for y in r.top as usize..r.bottom as usize {
                for x in r.left as usize..r.right as usize {
                    actual_uncovered[y * w + x] += 1;
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let want = u8::from(!expected_covered[idx]);
                assert_eq!(
                    actual_uncovered[idx], want,
                    "pixel ({x}, {y}) mismatch for scissors {scissors:?} size {size:?}"
                );
            }
        }
    }

    #[test]
    fn complement_finds_cinematic_bars_and_ignores_full_scissor() {
        let full = [RECT { left: 0, top: 0, right: 3840, bottom: 2160 }];
        assert!(complement(&full, [3840, 2160]).is_empty());

        let letterbox = [RECT { left: 0, top: 104, right: 3840, bottom: 2056 }];
        assert_eq!(
            complement(&letterbox, [3840, 2160]),
            vec![
                RECT { left: 0, top: 0, right: 3840, bottom: 104 },
                RECT { left: 0, top: 2056, right: 3840, bottom: 2160 },
            ]
        );
    }

    #[test]
    fn complement_matches_reference_grid_across_overlapping_adjacent_clipped_and_cap() {
        // Overlapping scissors.
        assert_complement_matches_grid(
            &[
                RECT { left: 2, top: 3, right: 12, bottom: 11 },
                RECT { left: 7, top: 6, right: 17, bottom: 14 },
                RECT { left: 9, top: 1, right: 14, bottom: 15 },
            ],
            [20, 16],
        );

        // Adjacent scissors (horizontally, vertically, and full-cover quadrant tiling).
        assert_complement_matches_grid(
            &[
                RECT { left: 0, top: 2, right: 10, bottom: 10 },
                RECT { left: 10, top: 2, right: 20, bottom: 10 },
            ],
            [20, 12],
        );
        assert_complement_matches_grid(
            &[
                RECT { left: 3, top: 0, right: 17, bottom: 6 },
                RECT { left: 3, top: 6, right: 17, bottom: 12 },
            ],
            [20, 12],
        );
        let tiled = complement(
            &[
                RECT { left: 0, top: 0, right: 10, bottom: 6 },
                RECT { left: 10, top: 0, right: 20, bottom: 6 },
                RECT { left: 0, top: 6, right: 10, bottom: 12 },
                RECT { left: 10, top: 6, right: 20, bottom: 12 },
            ],
            [20, 12],
        );
        assert!(tiled.is_empty());

        // Full-target and oversized full-target scissors leave empty complement.
        assert!(complement(&[RECT { left: 0, top: 0, right: 20, bottom: 12 }], [20, 12]).is_empty());
        assert!(complement(&[RECT { left: -5, top: -3, right: 25, bottom: 15 }], [20, 12]).is_empty());

        // Clipped, out-of-bounds, and degenerate scissors.
        assert_complement_matches_grid(
            &[
                RECT { left: -4, top: -2, right: 8, bottom: 6 },
                RECT { left: 14, top: 8, right: 28, bottom: 20 },
                RECT { left: -10, top: 0, right: -1, bottom: 12 },
                RECT { left: 20, top: 0, right: 30, bottom: 12 },
                RECT { left: 9, top: 4, right: 4, bottom: 10 },
                RECT { left: 5, top: 7, right: 5, bottom: 11 },
            ],
            [20, 12],
        );
        assert!(complement(&[RECT { left: 0, top: 0, right: 16, bottom: 16 }], [0, 16]).is_empty());
        assert!(complement(&[RECT { left: 0, top: 0, right: 16, bottom: 16 }], [16, 0]).is_empty());

        // Deterministic property sweep over small 24x16 grids.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_i32 = |lo: i32, hi: i32| -> i32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let span = (hi - lo + 1) as u64;
            lo + (seed % span) as i32
        };
        for _ in 0..120 {
            let count = next_i32(0, 7) as usize;
            let scissors: Vec<RECT> = (0..count)
                .map(|_| RECT {
                    left: next_i32(-4, 26),
                    top: next_i32(-4, 18),
                    right: next_i32(-2, 28),
                    bottom: next_i32(-2, 20),
                })
                .collect();
            assert_complement_matches_grid(&scissors, [24, 16]);
        }

        // >256 rectangles cap: 85 diagonal 1x1 holes yield 1 + 3*85 = 256 rects (uncapped),
        // while 86 holes reach 259 > 256 and return empty.
        let mut holes = Vec::with_capacity(86);
        for k in 0..85 {
            let p = 2 * k + 1;
            holes.push(RECT { left: p, top: p, right: p + 1, bottom: p + 1 });
        }
        let at_cap = complement(&holes, [256, 256]);
        assert_eq!(at_cap.len(), 256);
        assert_complement_matches_grid(&holes, [256, 256]);

        holes.push(RECT { left: 171, top: 171, right: 172, bottom: 172 });
        assert!(complement(&holes, [256, 256]).is_empty());
        // Cap triggers mid-loop even if a trailing scissor covers the whole target.
        holes.push(RECT { left: 0, top: 0, right: 256, bottom: 256 });
        assert!(complement(&holes, [256, 256]).is_empty());
    }

    #[test]
    fn hero_scissor_and_take_bars_drain_per_target() {
        let target_a = 0x1111_0001usize;
        let target_b = 0x2222_0002usize;
        hero_scissor(target_a, &[RECT { left: 0, top: 24, right: 1280, bottom: 696 }]);
        hero_scissor(target_b, &[RECT { left: 0, top: 0, right: 1280, bottom: 720 }]);

        assert_eq!(
            take_bars(target_a, [1280, 720]),
            vec![
                RECT { left: 0, top: 0, right: 1280, bottom: 24 },
                RECT { left: 0, top: 696, right: 1280, bottom: 720 },
            ]
        );
        // Drained on first take_bars.
        assert!(take_bars(target_a, [1280, 720]).is_empty());
        assert!(take_bars(target_b, [1280, 720]).is_empty());
    }

    #[test]
    fn take_bars_drains_stored_scissors_on_first_call_and_returns_empty_on_second() {
        let target_a = 0x3333_0001usize;
        let target_b = 0x3333_0002usize;

        hero_scissor(
            target_a,
            &[
                RECT { left: -10, top: 100, right: 960, bottom: 980 },
                RECT { left: 960, top: 100, right: 2000, bottom: 980 },
                RECT { left: 50, top: 50, right: 50, bottom: 100 },
            ],
        );
        hero_scissor(target_b, &[RECT { left: 100, top: 0, right: 1820, bottom: 1080 }]);

        let first = take_bars(target_a, [1920, 1080]);
        assert_eq!(
            first,
            vec![
                RECT { left: 960, top: 0, right: 1920, bottom: 100 },
                RECT { left: 960, top: 980, right: 1920, bottom: 1080 },
                RECT { left: 0, top: 0, right: 960, bottom: 100 },
                RECT { left: 0, top: 980, right: 960, bottom: 1080 },
            ]
        );
        assert!(take_bars(target_a, [1920, 1080]).is_empty());

        // Sibling target remains intact until its own first take_bars call, then drains.
        assert_eq!(
            take_bars(target_b, [1920, 1080]),
            vec![
                RECT { left: 0, top: 0, right: 100, bottom: 1080 },
                RECT { left: 1820, top: 0, right: 1920, bottom: 1080 },
            ]
        );
        assert!(take_bars(target_b, [1920, 1080]).is_empty());
    }

    #[test]
    fn ring_slot_busy_respects_copy_fence_and_fg_read_lease() {
        assert_eq!(HUD_RING, 6);
        let reading = Arc::new(());
        // Idle slot is reusable once copy fence finished and no lease/queue ref exists.
        assert!(!slot_busy(10, 10, &reading, false));
        // Unfinished host copy list keeps slot busy.
        assert!(slot_busy(9, 10, &reading, false));
        // Pending/submitted queue membership keeps slot busy.
        assert!(slot_busy(10, 10, &reading, true));
        // Cloned FG read lease keeps slot busy even after host copy fence finishes.
        let fg_lease = Arc::clone(&reading);
        assert!(slot_busy(100, 10, &reading, false));
        drop(fg_lease);
        assert!(!slot_busy(100, 10, &reading, false));
    }

    #[test]
    fn ring_exhaustion_returns_none_without_overwriting_active_slots() {
        let mut ring = HudlessRing::new();
        let mut alloc = FakeAllocator::new();
        let target = 0xA000_0001usize;
        let size = [1920, 1080];

        let mut leases = Vec::new();
        for id in 1..=HUD_RING as u64 {
            let lease = capture_submit_present(&mut ring, &mut alloc, id, target, size, id, id)
                .expect("slot available");
            leases.push(lease);
        }
        assert_eq!(alloc.allocated.len(), HUD_RING);
        let keys: Vec<usize> = leases.iter().map(|l| l.texture.key).collect();
        for (i, k) in keys.iter().enumerate() {
            assert!(!keys[i + 1..].contains(k), "all 6 leases must occupy distinct slots");
        }

        // Advancing finished far beyond submitted fences must not overwrite leased slots.
        let err = ring.acquire(7, target, size, 28, 1000, || Some(alloc.alloc(size)));
        assert_eq!(err.unwrap_err(), AcquireError::RingBusy);
        assert_eq!(alloc.allocated.len(), HUD_RING);
        assert!(ring.pending.is_empty());
        assert!(ring.submitted.is_empty());
        assert!(ring.presented(target, 1000).is_none());

        // Active slots and their leases remain intact.
        for (slot, lease) in ring.textures.as_ref().unwrap().slots.iter().zip(&leases) {
            assert!(keys.contains(&slot.key));
            assert!(alloc.is_alive(lease.texture.key));
            assert_eq!(Arc::strong_count(&slot.reading), 2);
        }

        // Also check mixed 6-slot occupancy (4 leased, 1 submitted, 1 pending).
        drop(leases.pop());
        drop(leases.pop());
        let sub_tex = ring
            .acquire(8, target, size, 28, 1000, || Some(alloc.alloc(size)))
            .unwrap();
        let sub_key = sub_tex.key;
        drop(sub_tex);
        ring.submitted(8, 1001);
        let pend_tex = ring
            .acquire(9, target, size, 28, 1001, || Some(alloc.alloc(size)))
            .unwrap();
        let pend_key = pend_tex.key;
        drop(pend_tex);
        assert_ne!(sub_key, pend_key);

        let full = ring.acquire(10, target, size, 28, 1001, || Some(alloc.alloc(size)));
        assert_eq!(full.unwrap_err(), AcquireError::RingBusy);
        assert_eq!(ring.pending.len(), 1);
        assert_eq!(ring.submitted.len(), 1);
    }

    #[test]
    fn dropping_lease_on_generator_failure_before_fence_releases_slot() {
        let mut ring = HudlessRing::new();
        let mut alloc = FakeAllocator::new();
        let target = 0xB000_0001usize;
        let size = [1920, 1080];

        let mut leases = Vec::new();
        for id in 1..=HUD_RING as u64 {
            let lease = capture_submit_present(&mut ring, &mut alloc, id, target, size, id, id)
                .expect("slot available");
            leases.push(lease);
        }
        assert_eq!(
            ring.acquire(7, target, size, 28, 6, || Some(alloc.alloc(size)))
                .unwrap_err(),
            AcquireError::RingBusy
        );

        // Host copy completed (finished == 6), but generator fails before signaling FG fence:
        // dropping the lease immediately releases that exact slot without any fence advance.
        let failed_lease = leases.pop().unwrap();
        let freed_key = failed_lease.texture.key;
        drop(failed_lease);
        let reused = ring
            .acquire(7, target, size, 28, 6, || Some(alloc.alloc(size)))
            .expect("released slot reusable immediately");
        assert_eq!(reused.key, freed_key);
        drop(reused);
        ring.submitted(7, 10);

        // If generator fails and drops the lease BEFORE the host copy fence finishes,
        // the slot stays protected while finished < 10 and frees once finished reaches 10.
        let early_fail_lease = ring.presented(target, 10).unwrap();
        assert_eq!(early_fail_lease.texture.key, freed_key);
        drop(early_fail_lease);
        assert_eq!(
            ring.acquire(8, target, size, 28, 9, || Some(alloc.alloc(size)))
                .unwrap_err(),
            AcquireError::RingBusy
        );
        let after_host_fence = ring
            .acquire(8, target, size, 28, 10, || Some(alloc.alloc(size)))
            .expect("slot free once host copy fence finishes");
        assert_eq!(after_host_fence.key, freed_key);
        drop(after_host_fence);

        // Abandoned unsubmitted pending entries do not wedge the ring once id passes the window.
        ring.submitted(8, 10);
        let _ = ring.presented(target, 10).unwrap();
        leases.clear();
        for id in 9..15 {
            assert!(
                ring.acquire(id, target, size, 28, 10, || Some(alloc.alloc(size)))
                    .is_ok()
            );
        }
        assert_eq!(
            ring.acquire(15, target, size, 28, 10, || Some(alloc.alloc(size)))
                .unwrap_err(),
            AcquireError::RingBusy
        );
        let recovered = ring
            .acquire(30, target, size, 28, 10, || Some(alloc.alloc(size)))
            .expect("stale pending captures pruned past 16-draw window");
        assert!(ring.pending.iter().all(|c| c.id == 30));
        drop(recovered);
    }

    #[test]
    fn resize_with_outstanding_leases_keeps_old_copies_alive_and_allocates_fresh_ring() {
        let mut ring = HudlessRing::new();
        let mut alloc = FakeAllocator::new();
        let target_old = 0xC000_0001usize;
        let target_queued = 0xC000_0002usize;
        let small = [1280, 720];
        let large = [1920, 1080];

        let mut old_leases = Vec::new();
        for id in 1..=HUD_RING as u64 {
            old_leases.push(
                capture_submit_present(&mut ring, &mut alloc, id, target_old, small, id, id)
                    .unwrap(),
            );
        }
        let held_a = old_leases.remove(0);
        let held_b = old_leases.remove(2);
        let held_a_key = held_a.texture.key;
        let held_b_key = held_b.texture.key;
        let dropped_keys: Vec<usize> = old_leases.iter().map(|l| l.texture.key).collect();
        drop(old_leases);

        // Leave one old-size copy submitted for target_queued across the resize.
        let queued_tex = ring
            .acquire(7, target_queued, small, 28, 6, || Some(alloc.alloc(small)))
            .unwrap();
        let queued_key = queued_tex.key;
        drop(queued_tex);
        ring.submitted(7, 7);

        // Resize to 1920x1080 while held_a, held_b, and queued_key are still outstanding.
        let alloc_before = alloc.allocated.len();
        let new_tex = ring
            .acquire(8, 0xC000_0003, large, 28, 7, || Some(alloc.alloc(large)))
            .expect("resize allocates fresh ring immediately");
        assert_eq!(alloc.allocated.len() - alloc_before, HUD_RING);
        assert_eq!(new_tex.size, large);
        for &(_, sz, _) in &alloc.allocated[alloc_before..] {
            assert_eq!(sz, large);
        }
        drop(new_tex);
        ring.submitted(8, 8);
        let new_lease = ring.presented(0xC000_0003, 8).unwrap();
        assert_eq!(new_lease.texture.size, large);

        // Unleased/unqueued old slots were released, while leased & queued ones stayed alive.
        for k in dropped_keys {
            if k != queued_key {
                assert!(!alloc.is_alive(k), "unleased old slot {k} should drop on resize");
            }
        }
        assert!(alloc.is_alive(held_a_key));
        assert!(alloc.is_alive(held_b_key));
        assert!(alloc.is_alive(queued_key));

        // Presenting the pre-resize queued frame still yields its old-size copy until dropped.
        let queued_lease = ring.presented(target_queued, 8).unwrap();
        assert_eq!(queued_lease.texture.size, small);
        assert_eq!(queued_lease.texture.key, queued_key);

        drop(held_a);
        assert!(!alloc.is_alive(held_a_key));
        assert!(alloc.is_alive(held_b_key));
        drop(held_b);
        assert!(!alloc.is_alive(held_b_key));
        drop(queued_lease);
        assert!(!alloc.is_alive(queued_key));

        // New ring remains healthy.
        assert!(alloc.is_alive(new_lease.texture.key));
    }

    #[test]
    fn copy_acquisition_fallback_when_copy_cannot_be_acquired() {
        // Unsupported target descriptors are rejected cleanly before allocation.
        let plain_srgb = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1080,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert_eq!(copy_spec(&plain_srgb), Some(([1920, 1080], DXGI_FORMAT_R8G8B8A8_UNORM)));
        let hdr = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R16G16B16A16_FLOAT, ..plain_srgb };
        assert_eq!(copy_spec(&hdr), Some(([1920, 1080], DXGI_FORMAT_R16G16B16A16_FLOAT)));
        assert_eq!(copy_spec(&D3D12_RESOURCE_DESC { MipLevels: 2, ..plain_srgb }), None);
        assert_eq!(copy_spec(&D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..plain_srgb }), None);
        assert_eq!(
            copy_spec(&D3D12_RESOURCE_DESC {
                SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 },
                ..plain_srgb
            }),
            None
        );
        assert_eq!(
            copy_spec(&D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, ..plain_srgb }),
            None
        );
        assert_eq!(copy_spec(&D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R32_FLOAT, ..plain_srgb }), None);

        // Mid-ring allocation failure drops partial slots and returns AllocFailed without wedging.
        let mut ring = HudlessRing::new();
        let mut alloc = FakeAllocator::new();
        let target = 0xD000_0001usize;
        let mut calls = 0usize;
        let init_fail = ring.acquire(1, target, [1920, 1080], 28, 0, || {
            calls += 1;
            (calls <= 3).then(|| alloc.alloc([1920, 1080]))
        });
        assert_eq!(init_fail.unwrap_err(), AcquireError::AllocFailed);
        assert!(ring.textures.is_none());
        assert!(ring.pending.is_empty());
        assert_eq!(alloc.allocated.len(), 3);
        for &(key, _, _) in &alloc.allocated {
            assert!(!alloc.is_alive(key), "partial allocation {key} must drop");
        }
        ring.submitted(0, 1);
        assert!(ring.presented(target, 1).is_none());

        // Succeed at 1280x720, present frame 1, then fail resize allocation at 1920x1080:
        // existing 1280x720 ring stays usable and frame 2 falls back cleanly to None.
        let frame1 = capture_submit_present(&mut ring, &mut alloc, 2, target, [1280, 720], 2, 2).unwrap();
        assert_eq!(frame1.texture.size, [1280, 720]);

        let before_resize = alloc.allocated.len();
        let mut resize_calls = 0usize;
        let resize_fail = ring.acquire(3, target, [1920, 1080], 28, 2, || {
            resize_calls += 1;
            (resize_calls <= 2).then(|| alloc.alloc([1920, 1080]))
        });
        assert_eq!(resize_fail.unwrap_err(), AcquireError::AllocFailed);
        for &(key, _, _) in &alloc.allocated[before_resize..] {
            assert!(!alloc.is_alive(key), "partial resize allocation {key} must drop");
        }
        assert_eq!(ring.textures.as_ref().unwrap().size, [1280, 720]);
        assert!(ring.pending.is_empty());
        // No copy acquired on frame 2 -> presented returns None (no stale frame 1 fallback).
        ring.submitted(0, 3);
        assert!(ring.presented(target, 3).is_none());
        // Old ring remains intact for 1280x720 captures.
        let frame3 = capture_submit_present(&mut ring, &mut alloc, 4, target, [1280, 720], 4, 4).unwrap();
        assert_ne!(frame3.texture.key, frame1.texture.key);
    }

    #[test]
    fn wanted_activates_for_active_ngx_or_live_streamline_fg() {
        assert!(!is_wanted(true, 1, true, 1));
        assert!(!is_wanted(false, 0, false, 1));
        assert!(!is_wanted(false, 0, true, 0));
        assert!(is_wanted(false, 1, false, 0));
        assert!(is_wanted(false, 0, true, 1));
    }
}
