//! Opt-in, reversible recording of title compute lists.
//!
//! Every list still records the original DIRECT stream. Only a complete
//! equivalent stream can run on COMPUTE. Unclassified uses of a command
//! list invalidate that alternative before exposing the raw interface.
use super::{Host, HostList, timeline};
use crate::{allocators, barriers, queues};
use std::ops::Deref;
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{
        AtomicBool, AtomicU32, AtomicU64,
        Ordering::{Acquire, Relaxed, Release},
    },
};
use windows::{
    Win32::Graphics::Direct3D12::*,
    core::{Interface, Result},
};

// Numeric values are also reported by the optional frame trace.
#[repr(u32)]
#[derive(Clone, Copy)]
enum Reject {
    Disabled = 1,
    RawAccess = 2,
    CloseFailed = 3,
    EnhancedBarrier = 4,
    LegacyBarrier = 5,
    GraphicsPipeline = 6,
    GraphicsCommand = 7,
    Prefix = 8,
    NoMirror = 9,
    Readback = 10,
    Incomplete = 11,
    NoList = 12,
    Count = 13,
    MissingDirect = 14,
    GraphicsBinding = 15,
    Immediate = 16,
    Clamp = 17,
}

pub(super) struct Native {
    immediate: bool,
    queue: ID3D12CommandQueue,
    bridge: ID3D12Fence,
    value: AtomicU64,
    selected: AtomicBool,
}

impl Native {
    pub(super) fn create(device: &ID3D12Device) -> Option<Self> {
        if cfg!(feature = "diagnostics")
            || super::on_wine()
            || !super::late()
            || larp_tracy::ON
            || !larp_core::switch::on("LARP_NATIVE_COMPUTE")
            || queues::for_kind(2) != queues::COMPUTE
        {
            return None;
        }
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            Priority: if larp_core::switch::on("LARP_NATIVE_COMPUTE_HIGH") {
                D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0
            } else {
                0
            },
            ..Default::default()
        };
        // SAFETY: standard compute queue, private monotonically increasing fence.
        let queue = unsafe { device.CreateCommandQueue(&desc) }.ok()?;
        let bridge = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        let mut opt = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        // SAFETY: the size and output type match OPTIONS3.
        let immediate = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS3,
                (&raw mut opt).cast(),
                size_of_val(&opt) as u32,
            )
        }
        .is_ok()
            && opt.WriteBufferImmediateSupportFlags.0 & D3D12_COMMAND_LIST_SUPPORT_FLAG_COMPUTE.0
                != 0;
        tracing::info!(
            immediate,
            priority = desc.Priority,
            "native compute: recording on compatible lists"
        );
        Some(Self {
            immediate,
            queue,
            bridge,
            value: AtomicU64::new(0),
            selected: AtomicBool::new(false),
        })
    }
}

impl Host {
    #[inline]
    pub(super) fn physical(&self, queue: usize) -> &ID3D12CommandQueue {
        if queue == queues::COMPUTE
            && let Some(n) = &self.native
            && n.selected.load(Acquire)
        {
            return &n.queue;
        }
        &self.queues[queue]
    }

    /// Called under both submission and relay locks immediately ahead of an
    /// ExecuteCommandLists. All waits already issued on the logical lane
    /// (including any wait without a subsequent signal) precede the handoff.
    pub(super) fn select_native(&self, use_native: bool) -> Result<bool> {
        let Some(n) = &self.native else {
            return Ok(false);
        };
        if n.selected.load(Acquire) == use_native {
            return Ok(false);
        }
        let from = self.physical(queues::COMPUTE);
        let to = if use_native {
            &n.queue
        } else {
            &self.queues[queues::COMPUTE]
        };
        let v = n.value.fetch_add(1, Relaxed) + 1;
        // SAFETY: both queues belong to this device. The queue giving up
        // this ordered lane signals before the next queue waits. Nothing
        // can issue work to this lane between this signal and the switch.
        unsafe {
            from.Signal(&n.bridge, v)?;
            to.Wait(&n.bridge, v)?;
        }
        n.selected.store(use_native, Release);
        Ok(true)
    }
}

#[derive(Default)]
struct Stream {
    raw: OnceLock<Option<ID3D12GraphicsCommandList7>>,
    lease: Mutex<Option<allocators::Lease>>,
}
impl Stream {
    fn start(&self, device: &ID3D12Device) -> Option<&ID3D12GraphicsCommandList7> {
        let list = self
            .raw
            .get_or_init(|| {
                allocators::closed_list(allocators::COMPUTE, device)
                    .ok()?
                    .cast()
                    .ok()
            })
            .as_ref()?;
        let mut lease = self.lease.lock().unwrap_or_else(|e| e.into_inner());
        if lease.is_some() {
            return None;
        }
        *lease = Some(allocators::open(allocators::COMPUTE, list).ok()?);
        Some(list)
    }
    fn end(&self) -> bool {
        let Some(Some(list)) = self.raw.get() else {
            return false;
        };
        let lease = self.lease.lock().unwrap_or_else(|e| e.into_inner());
        let Some(lease) = lease.as_ref() else {
            return false;
        };
        // SAFETY: a corresponding successful start precedes each end.
        let closed = unsafe { list.Close() }.is_ok();
        lease.closed();
        closed
    }
    fn release(&self) {
        *self.lease.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    fn closed(&self) -> Option<ID3D12CommandList> {
        self.raw.get()?.as_ref()?.cast().ok()
    }
}

#[derive(Default)]
struct Mirror {
    main: Stream,
    behind: Stream,
    open: AtomicBool,
    valid: AtomicBool,
    tail: AtomicBool,
    reason: AtomicU32,
}

impl Mirror {
    #[inline]
    fn other(&self) -> Option<&ID3D12GraphicsCommandList7> {
        if self.open.load(Relaxed) && self.valid.load(Relaxed) {
            return self.main.raw.get()?.as_ref();
        }
        None
    }
    #[inline]
    fn reject(&self, reason: Reject) {
        if self.open.load(Relaxed) && self.valid.swap(false, Relaxed) {
            self.reason.store(reason as u32, Relaxed);
        }
    }
    fn release(&self) {
        self.open.store(false, Relaxed);
        self.valid.store(false, Relaxed);
        self.tail.store(false, Relaxed);
        self.reason.store(0, Relaxed);
        self.main.release();
        self.behind.release();
    }
}

pub(crate) struct Command<T> {
    direct: T,
    mirror: Option<Arc<Mirror>>,
}
type List = ID3D12GraphicsCommandList;
type List7 = ID3D12GraphicsCommandList7;

pub(super) fn wrap(host: &Host, list: List, extended: List7) -> (Command<List>, Command<List7>) {
    let mirror = host.native.as_ref().map(|_| Arc::<Mirror>::default());
    (
        Command {
            direct: list,
            mirror: mirror.clone(),
        },
        Command {
            direct: extended,
            mirror,
        },
    )
}

impl<T> Deref for Command<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        self.reject(Reject::RawAccess);
        &self.direct
    }
}
impl<T> Command<T> {
    #[inline]
    fn other(&self) -> Option<&List7> {
        self.mirror.as_ref()?.other()
    }
}
impl HostList {
    pub(crate) fn begin_native(&self, kind: u32) {
        if kind != 2 {
            return;
        }
        let Some(m) = &self.list.mirror else { return };
        let Some(host) = super::host() else { return };
        if m.main.start(&host.device).is_some() {
            m.valid.store(true, Relaxed);
            m.open.store(true, Relaxed);
        }
    }
    pub(super) fn end_native(&self) {
        if let Some(m) = &self.list.mirror
            && m.open.swap(false, Relaxed)
            && !m.main.end()
        {
            m.reason.store(Reject::CloseFailed as u32, Relaxed);
            m.valid.store(false, Relaxed);
        }
    }
    pub(super) fn clear_native(&self) {
        if let Some(m) = &self.list.mirror {
            m.release();
        }
    }
    pub(super) fn compute_readbacks(
        &self,
        safe: impl FnOnce() -> bool,
        record: impl FnOnce(Option<&List>),
    ) {
        let Some(m) = &self.list.mirror else {
            return record(None);
        };
        m.tail.store(false, Relaxed);
        let alt = if m.valid.load(Relaxed) && !m.open.load(Relaxed) && safe() {
            super::host().and_then(|h| m.behind.start(&h.device))
        } else {
            None
        };
        record(alt.map(|l| l as &List));
        if alt.is_some() {
            m.tail.store(m.behind.end(), Relaxed);
        }
    }
}

unsafe fn legacy(barriers: &[D3D12_RESOURCE_BARRIER]) -> bool {
    const ALLOWED: i32 = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0
        | D3D12_RESOURCE_STATE_COPY_SOURCE.0
        | D3D12_RESOURCE_STATE_COPY_DEST.0
        | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0
        | D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE.0;
    barriers.iter().all(|b| {
        if b.Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE {
            return false;
        }
        if b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV {
            return true;
        }
        if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            return false;
        }
        // SAFETY: the caller passes initialized barriers, discriminant checked above.
        let t = unsafe { &b.Anonymous.Transition };
        (t.StateBefore.0 | t.StateAfter.0) & !ALLOWED == 0
    })
}

impl Command<List7> {
    pub(crate) unsafe fn clear_budget(&self, zeros: &[D3D12_WRITEBUFFERIMMEDIATE_PARAMETER]) {
        // SAFETY: the surrounding transitions put the buffer in COPY_DEST.
        unsafe {
            self.direct
                .WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            if let Some(c) = self.other() {
                if super::host()
                    .and_then(|h| h.native.as_ref())
                    .is_some_and(|n| n.immediate)
                {
                    c.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
                } else {
                    self.reject(Reject::Immediate);
                }
            }
        }
    }
    pub(crate) fn typed_barriers(
        &self,
        globals: &[crate::barriers::Global],
        textures: &[crate::barriers::Texture],
        record: impl Fn(&List7),
    ) {
        record(&self.direct);
        if let Some(c) = self.other() {
            if barriers::compute_scope(globals, textures) {
                record(c)
            } else {
                self.reject(Reject::EnhancedBarrier)
            }
        }
    }
}
impl<T> Command<T> {
    #[inline]
    fn reject(&self, reason: Reject) {
        if let Some(m) = &self.mirror {
            m.reject(reason)
        }
    }
}

macro_rules! mirror {
    ($name:ident ($($arg:ident: $ty:ty),*)) => {
        #[allow(non_snake_case)]
        #[inline]
        pub(crate) unsafe fn $name(&self, $($arg: $ty),*) {
            // SAFETY: same arguments and lifetimes as the direct call. The
            // alternative is open, on the same device, and not submitted
            // unless the entire batch uses compatible operations.
            unsafe {
                self.direct.$name($($arg),*);
                if let Some(c) = self.other() {
                    c.$name($($arg),*);
                }
            }
        }
    }
}
macro_rules! resource_barrier {
    () => {
        #[allow(non_snake_case)]
        #[inline]
        pub(crate) unsafe fn ResourceBarrier(&self, b: &[D3D12_RESOURCE_BARRIER]) {
            // SAFETY: caller supplies a valid DIRECT barrier array.
            unsafe {
                self.direct.ResourceBarrier(b);
                if let Some(c) = self.other() {
                    if legacy(b) {
                        c.ResourceBarrier(b)
                    } else {
                        self.reject(Reject::LegacyBarrier)
                    }
                }
            }
        }
    };
}

impl Command<List> {
    /// Only for timestamp helpers: one set of query slots, recorded into
    /// both candidates. Exactly one stream will resolve these slots.
    pub(crate) fn timestamps(&self) -> (&List, Option<&List>) {
        (&self.direct, self.other().map(|c| c as &List))
    }

    pub(crate) fn graphics_binding(&self) {
        self.reject(Reject::GraphicsBinding);
    }

    pub(crate) fn clamp(&self, record: impl Fn(&List) -> bool) -> bool {
        let sent = record(&self.direct);
        if let Some(c) = self.other()
            && record(c) != sent
        {
            self.reject(Reject::Clamp);
        }
        sent
    }
    pub(crate) fn dxr(&self) -> Result<Command<ID3D12GraphicsCommandList4>> {
        Ok(Command {
            direct: self.direct.cast()?,
            mirror: self.mirror.clone(),
        })
    }
    pub(crate) fn reset_targets(&self) {
        // SAFETY: the new DIRECT recording has no outputs. COMPUTE has
        // no OM bindings by construction, including across list cuts.
        unsafe {
            self.direct.OMSetRenderTargets(0, None, false, None);
        }
    }
    pub(crate) unsafe fn bind_pso(&self, pso: &ID3D12PipelineState, compute: bool) {
        if !compute {
            self.reject(Reject::GraphicsPipeline);
        }
        // SAFETY: caller identifies the PSO class from the binding path.
        unsafe {
            self.direct.SetPipelineState(pso);
            if let Some(c) = self.other() {
                c.SetPipelineState(pso);
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn indirect(
        &self,
        dispatch: bool,
        sig: &ID3D12CommandSignature,
        max: u32,
        args: &ID3D12Resource,
        at: u64,
        count: Option<&ID3D12Resource>,
        offset: u64,
    ) {
        if !dispatch {
            self.reject(Reject::GraphicsCommand);
        }
        // SAFETY: only dispatch signatures are mirrored, no graphics roots.
        unsafe {
            self.direct
                .ExecuteIndirect(sig, max, args, at, count, offset);
            if let Some(c) = self.other() {
                c.ExecuteIndirect(sig, max, args, at, count, offset);
            }
        }
    }
    resource_barrier!();
    mirror!(SetComputeRootSignature(root: &ID3D12RootSignature));
    mirror!(SetDescriptorHeaps(heaps: &[Option<ID3D12DescriptorHeap>]));
    mirror!(SetComputeRoot32BitConstants(param: u32, num: u32, src: *const core::ffi::c_void, at: u32));
    mirror!(SetComputeRoot32BitConstant(param: u32, value: u32, at: u32));
    mirror!(SetComputeRootShaderResourceView(param: u32, addr: u64));
    mirror!(SetComputeRootConstantBufferView(param: u32, addr: u64));
    mirror!(SetComputeRootUnorderedAccessView(param: u32, addr: u64));
    mirror!(SetComputeRootDescriptorTable(param: u32, t: D3D12_GPU_DESCRIPTOR_HANDLE));
    mirror!(Dispatch(x: u32, y: u32, z: u32));
    mirror!(SetMarker(metadata: u32, data: Option<*const core::ffi::c_void>, size: u32));
    mirror!(CopyBufferRegion(to: &ID3D12Resource, into: u64, from: &ID3D12Resource, at: u64, size: u64));
}
impl Command<ID3D12GraphicsCommandList4> {
    resource_barrier!();
    mirror!(BuildRaytracingAccelerationStructure(
        desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
        post: Option<&[D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC]>
    ));
    mirror!(CopyRaytracingAccelerationStructure(
        to: u64, from: u64, mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE
    ));
}

/// A one-to-one replacement for the actual submitted stream. Additional
/// command lists (sync, prelude, compare) force the original path.
pub(super) struct Alternative {
    lists: Vec<Option<ID3D12CommandList>>,
    rejected: u32,
}
impl Alternative {
    pub(super) fn new(host: &Host, q: usize) -> Self {
        Self {
            lists: Vec::new(),
            rejected: if q != queues::COMPUTE || host.native.is_none() {
                Reject::Disabled as u32
            } else {
                0
            },
        }
    }
    pub(super) fn consider(&mut self, list: &HostList, index: usize, tail: bool) {
        if self.rejected != 0 {
            return;
        }
        if index != self.lists.len() {
            self.rejected = Reject::Prefix as u32;
            return;
        }
        let Some(m) = &list.list.mirror else {
            self.rejected = Reject::NoMirror as u32;
            return;
        };
        let cmd = if tail {
            if !m.tail.load(Relaxed) {
                self.rejected = Reject::Readback as u32;
                return;
            }
            m.behind.closed()
        } else {
            if !m.valid.load(Relaxed) || m.open.load(Relaxed) {
                self.rejected = Reject::Incomplete as u32;
                if m.reason.load(Relaxed) != 0 {
                    self.rejected = m.reason.load(Relaxed);
                }
                return;
            }
            m.main.closed()
        };
        if cmd.is_none() {
            self.rejected = Reject::NoList as u32;
            return;
        }
        self.lists.push(cmd);
    }
    pub(super) fn choose(
        &mut self,
        host: &Host,
        queue: usize,
        sub: u64,
        direct: &mut Vec<Option<ID3D12CommandList>>,
    ) -> Result<()> {
        if queue != queues::COMPUTE || host.native.is_none() {
            return Ok(());
        }
        if self.rejected == 0 && self.lists.len() != direct.len() {
            self.rejected = Reject::Count as u32;
        }
        if self.rejected == 0 && direct.iter().any(Option::is_none) {
            self.rejected = Reject::MissingDirect as u32;
        }
        let enabled = self.rejected == 0 && !direct.is_empty();
        let switched = host.select_native(enabled)?;
        if enabled {
            std::mem::swap(&mut self.lists, direct);
        }
        timeline::push(
            "native",
            queue,
            [
                sub,
                direct.len() as u64,
                u64::from(self.rejected),
                u64::from(enabled) + u64::from(switched) * 2,
            ],
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barriers::Global;

    /// Exercise both handoff directions, with a wait on the old queue that
    /// is *not* covered by a previous submission's completion fence.
    #[test]
    #[ignore = "requires a D3D12 adapter, LARP_NATIVE_COMPUTE=1 and LARP_CARD_TIMES=0"]
    fn handoff_keeps_unfenced_waits_and_all_copies() {
        use crate::host::wait_test_support::QueueGate;
        use crate::hostmem::Pool;
        use std::time::Duration;
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        const BYTES: u64 = 4096;
        const Q: usize = queues::COMPUTE;
        let host = crate::host::host().expect("D3D12 host");
        let native = host
            .native
            .as_ref()
            .expect("enable native compute in an isolated test process");
        let expected: Vec<u32> = (0..BYTES as u32 / 4)
            .map(|i| i.wrapping_mul(0x9e37_79b9) ^ 0x75ba_230a)
            .collect();
        let (upload, ptr) = host.upload_buffer(Pool::Upload, BYTES).unwrap();
        // SAFETY: mapped upload buffer has room for BYTES bytes.
        unsafe {
            ptr.copy_from_nonoverlapping(expected.as_ptr().cast(), BYTES as usize);
            upload.Unmap(0, None);
        }
        let mut buffers = vec![upload];
        for _ in 0..5 {
            buffers.push(host.uav_buffer(Pool::Diagnostics, BYTES).unwrap());
        }
        let readback = host.read_back_buffer(Pool::Diagnostics, BYTES).unwrap();
        buffers.push(readback.clone());
        let mut list = host.new_list().unwrap();
        list.mark_title();
        let extra = host.new_list().unwrap();
        extra.close();
        let _submission = host.submitted.lock().unwrap();
        let _order = super::super::QUEUE_ORDER.lock().unwrap();
        assert!(!native.selected.load(Acquire));
        // SAFETY: the gate is released before the CPU completion wait.
        // Buffer promotion and decay apply across separate executions.
        // The lists are only reset after completion and every referenced
        // resource outlives the final signal.
        unsafe {
            let proof: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            for (i, pair) in buffers.windows(2).enumerate() {
                if i != 0 {
                    list.reset();
                }
                list.begin_native(2);
                if i == 1 {
                    // A raw escape invalidates the complete alternative.
                    let raw = list.list.deref();
                    raw.CopyBufferRegion(&pair[1], 0, &pair[0], 0, BYTES);
                } else {
                    list.list.CopyBufferRegion(&pair[1], 0, &pair[0], 0, BYTES);
                }
                list.close();
                let mut direct = Vec::new();
                if i == 3 {
                    direct.push(Some(extra.list.cast().unwrap()));
                }
                let mut alt = Alternative::new(host, Q);
                alt.consider(&list, direct.len(), false);
                direct.push(Some(list.list.cast().unwrap()));
                if i == 5 {
                    direct.push(Some(extra.list.cast().unwrap()));
                }
                let gate = QueueGate::new(host, Q, Duration::from_secs(10));
                let point = i as u64 + 1;
                alt.choose(host, Q, point, &mut direct).unwrap();
                let compute = i % 2 == 0;
                let kind = if compute {
                    D3D12_COMMAND_LIST_TYPE_COMPUTE
                } else {
                    D3D12_COMMAND_LIST_TYPE_DIRECT
                };
                assert_eq!(native.selected.load(Acquire), compute);
                assert!(direct.iter().all(|l| l.as_ref().unwrap().GetType() == kind));
                host.physical(Q).ExecuteCommandLists(&direct);
                host.physical(Q).Signal(&proof, point).unwrap();
                proof.SetEventOnCompletion(point, event).unwrap();
                assert_eq!(
                    WaitForSingleObject(event, 25),
                    WAIT_TIMEOUT,
                    "handoff {i} bypassed a wait"
                );
                assert!(gate.is_closed());
                drop(gate);
                assert_eq!(WaitForSingleObject(event, 10_000), WAIT_OBJECT_0);
                host.device.GetDeviceRemovedReason().unwrap();
            }
            CloseHandle(event).unwrap();
            let mut ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut ptr)).unwrap();
            let observed = std::slice::from_raw_parts(ptr.cast::<u32>(), expected.len());
            assert_eq!(observed, expected);
            readback.Unmap(0, None);
        }
    }

    #[test]
    fn legacy_checks_both_sides_and_rejects_incomplete_transitions() {
        let transition = |before, after, flags| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: flags,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    StateBefore: before,
                    StateAfter: after,
                    ..Default::default()
                }),
            },
        };
        let raw = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let pixel = raw | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let both = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        // SAFETY: tagged and initialized transition payloads. The checks
        // read the state flags alone and do not record the barriers.
        unsafe {
            assert!(legacy(&[transition(raw, uav, both)]));
            assert!(!legacy(&[transition(pixel, uav, both)]));
            assert!(!legacy(&[transition(uav, pixel, both)]));
            assert!(!legacy(&[transition(
                raw,
                uav,
                D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY
            )]));
            assert!(!legacy(&[transition(
                raw,
                uav,
                D3D12_RESOURCE_BARRIER_FLAG_END_ONLY
            )]));
        }
    }

    #[test]
    fn compute_scope_rejects_graphics_and_unshared_layouts() {
        let both = Global {
            sync: [0x1000, 0x1880],
            access: [0x10, 0x290],
        };
        assert!(barriers::compute_scope(&[both], &[]));
        assert!(!barriers::compute_scope(
            &[Global {
                sync: [0x1000, 0x10],
                ..both
            }],
            &[]
        ));
        assert!(!barriers::compute_scope(
            &[Global {
                access: [0x8, 0x10],
                ..both
            }],
            &[]
        ));
        assert!(barriers::shared_layout(1));
        assert!(barriers::shared_layout(3));
        for k in [2, 4, 5, 19, 20, 31] {
            assert!(!barriers::shared_layout(k));
        }
    }
}
