//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Default heap size and maximum placed buffer size on >= 10 GB cards
/// (larger buffers are committed). On small cards (<= 8 GB VRAM) `Kind::Card`
/// is split into lifetime- and chunk-size-segregated buckets with 4-16 MiB
/// heaps so permanent 64 KiB buffers and long-lived RT chunks cannot pin or
/// Swiss-cheese 32 MiB streaming geometry heaps.
const HEAP: u64 = 128 << 20;
const HEAP_SMALL_CHUNKED: u64 = 8 << 20;
const HEAP_SMALL_TRANSIENT: u64 = 16 << 20;
const HEAP_SMALL_PERSISTENT: u64 = 4 << 20;
const HEAP_LARGE_PERSISTENT: u64 = 16 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Internal sub-pools separating `Kind::Card` allocations by lifetime and
/// granularity so small long-lived/permanent pieces never fragment or pin
/// heaps used by larger streaming or per-frame transient buffers.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum Bucket {
    /// 4 MiB streaming geometry tile chunks (`Pool::Geometry`).
    CardGeometry = 0,
    /// 1 MiB RT triangle position pool tile chunks (`Pool::RayTracing`).
    CardRtPositions = 1,
    /// 64 KiB RT acceleration structure tile chunks (`Pool::RayTracing`).
    CardRtStructures = 2,
    /// 4 MiB RT prebuilt BLAS slabs (`Pool::RayTracing`, AS state, >= 1 MiB).
    CardRtSlabs = 3,
    /// Per-frame transient RT scratch, decoded inputs, and instance buffers.
    CardRtTransient = 4,
    /// Permanent small card buffers (`indirect_scratch`, empty RT TLAS).
    CardPersistent = 5,
    Upload = 6,
    ReadBack = 7,
    Shared = 8,
}

const BUCKETS: usize = 9;

impl Bucket {
    fn place(self) -> crate::hostmem::Place {
        match self {
            Bucket::Upload | Bucket::ReadBack | Bucket::Shared => crate::hostmem::Place::Pc,
            _ => crate::hostmem::Place::Card,
        }
    }

    fn heap_size(self) -> u64 {
        let small = crate::cardmem::is_small_card();
        match self {
            Bucket::CardGeometry | Bucket::CardRtPositions | Bucket::CardRtStructures | Bucket::CardRtSlabs => {
                if small { HEAP_SMALL_CHUNKED } else { HEAP }
            }
            Bucket::CardRtTransient => {
                if small { HEAP_SMALL_TRANSIENT } else { HEAP }
            }
            Bucket::CardPersistent => {
                if small { HEAP_SMALL_PERSISTENT } else { HEAP_LARGE_PERSISTENT }
            }
            // Placed buffers in Upload/ReadBack/Shared are capped at `MOST`
            // (32 MiB), so 32 MiB heaps avoid 128 MiB synchronous CreateHeap
            // and shared-memory churn spikes on the submit thread.
            Bucket::Upload | Bucket::ReadBack | Bucket::Shared => MOST,
        }
    }

    fn most_size(self) -> u64 {
        let small = crate::cardmem::is_small_card();
        match self {
            Bucket::CardGeometry | Bucket::CardRtPositions | Bucket::CardRtStructures | Bucket::CardRtSlabs => {
                if small { HEAP_SMALL_CHUNKED } else { MOST }
            }
            Bucket::CardRtTransient => {
                if small { HEAP_SMALL_TRANSIENT } else { MOST }
            }
            Bucket::CardPersistent => {
                if small { HEAP_SMALL_PERSISTENT } else { HEAP_LARGE_PERSISTENT }
            }
            Bucket::Upload | Bucket::ReadBack | Bucket::Shared => MOST,
        }
    }

    /// Whether one empty spare heap is kept to absorb frame-boundary churn.
    /// Buckets backed by `sparse::IDLE_US` hysteresis, slab pooling, or
    /// permanent buffers do not churn per frame and release empty heaps at once.
    fn keep_spare(self) -> bool {
        matches!(
            self,
            Bucket::CardGeometry | Bucket::CardRtTransient | Bucket::Upload | Bucket::ReadBack | Bucket::Shared
        )
    }

    fn properties(self) -> D3D12_HEAP_PROPERTIES {
        match self {
            Bucket::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Bucket::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Bucket::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
            _ => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        }
    }

    fn for_buffer(kind: Kind, pool: crate::hostmem::Pool, state: D3D12_RESOURCE_STATES, len: u64) -> Self {
        match kind {
            Kind::Upload => Bucket::Upload,
            Kind::ReadBack => Bucket::ReadBack,
            Kind::Shared => Bucket::Shared,
            Kind::Card => match pool {
                crate::hostmem::Pool::Bind => Bucket::CardPersistent,
                crate::hostmem::Pool::Geometry => Bucket::CardGeometry,
                crate::hostmem::Pool::RayTracing
                    if state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE =>
                {
                    if len >= (1 << 20) { Bucket::CardRtSlabs } else { Bucket::CardPersistent }
                }
                _ => Bucket::CardRtTransient,
            },
        }
    }

    fn for_tiles(kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Self {
        match kind {
            Kind::Upload => Bucket::Upload,
            Kind::ReadBack => Bucket::ReadBack,
            Kind::Shared => Bucket::Shared,
            Kind::Card => match pool {
                crate::hostmem::Pool::Geometry => Bucket::CardGeometry,
                crate::hostmem::Pool::RayTracing => {
                    if len >= (1 << 20) { Bucket::CardRtPositions } else { Bucket::CardRtStructures }
                }
                crate::hostmem::Pool::Bind => Bucket::CardPersistent,
                _ => Bucket::CardRtTransient,
            },
        }
    }
}

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

struct Heap {
    heap: ID3D12Heap,
    /// Total heap size in bytes.
    size: u64,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free_bytes == self.size
    }
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Said once: no more heaps of this bucket can be made.
    refused: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

/// Cache-line-aligned wrapper so the per-bucket pool mutexes never false-share.
#[repr(align(64))]
struct PoolSlot(Mutex<Pool>);

const _: () = {
    assert!(std::mem::align_of::<PoolSlot>() == 64);
};

static POOLS: [PoolSlot; BUCKETS] = [const {
    PoolSlot(Mutex::new(Pool { heaps: Vec::new(), refused: false }))
}; BUCKETS];

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pool(bucket: Bucket) -> std::sync::MutexGuard<'static, Pool> {
    POOLS[bucket as usize].0.lock().unwrap_or_else(|e| e.into_inner())
}

/// Computes the 64 KiB-aligned placed-buffer length for `size`, or `None` if
/// `size` exceeds `most`. Checks `size > most` before `next_multiple_of` so
/// near-`u64::MAX` sizes cannot panic on arithmetic overflow.
#[inline]
fn placed_len_within(size: u64, most: u64) -> Option<u64> {
    if size > most {
        return None;
    }
    Some(size.max(1).next_multiple_of(STEP))
}

#[cfg(test)]
#[inline]
fn placed_len(size: u64) -> Option<u64> {
    placed_len_within(size, MOST)
}

/// Picks `(heap_index, offset, free_run_len)` from the fullest heap that has a
/// contiguous free run of at least `len` bytes, skipping any heap whose total
/// `free_bytes` cannot hold `len` or cannot beat the best heap found so far.
fn pick_fullest(heaps: &[Option<Heap>], len: u64) -> Option<(usize, u64, u64)> {
    let mut best: Option<(u64, usize, u64, u64)> = None;
    for (i, slot) in heaps.iter().enumerate() {
        let Some(h) = slot.as_ref() else { continue };
        if h.free_bytes < len {
            continue;
        }
        if let Some((best_free, ..)) = best
            && h.free_bytes >= best_free
        {
            continue;
        }
        if let Some((&at, &n)) = h.free.iter().find(|&(_, &n)| n >= len) {
            best = Some((h.free_bytes, i, at, n));
        }
    }
    best.map(|(_, i, at, n)| (i, at, n))
}

/// A piece of `len` bytes of a heap of `bucket`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// Each bucket has its own lock, and the heap is made with no lock held, so
/// that a creation never holds up the buffers the host gives back
/// ([`put_back`]) or another take that finds room. The made heap is then
/// installed under the lock, in a free number looked for again (one may have
/// been released meanwhile), with its first piece cut from it.
#[track_caller]
fn take(device: &ID3D12Device, bucket: Bucket, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    {
        let mut pool = pool(bucket);
        if let Some((i, at, n)) = pick_fullest(&pool.heaps, len)
            && let Some(h) = pool.heaps[i].as_mut()
        {
            h.free.remove(&at);
            if n > len {
                h.free.insert(at + len, n - len);
            }
            h.free_bytes -= len;
            return Some((h.heap.clone(), i, at));
        }
        if pool.refused {
            return None;
        }
    }
    let heap_bytes = bucket.heap_size();
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_bytes,
        Properties: bucket.properties(),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.ok().and(heap) else {
        let mut pool = pool(bucket);
        if !pool.refused {
            pool.refused = true;
            tracing::warn!(bucket = bucket as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
        return None;
    };
    crate::made::at("heap of placed buffers", heap_bytes);
    crate::hostmem::heap_of_pieces(bucket.place(), heap_bytes);
    crate::residency::set_heap(
        device,
        &heap,
        if bucket.place() == crate::hostmem::Place::Card {
            crate::residency::Priority::Critical
        } else {
            crate::residency::Priority::Low
        },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let mut free = BTreeMap::new();
    if heap_bytes > len {
        free.insert(len, heap_bytes - len);
    }
    let made = Heap { heap: heap.clone(), size: heap_bytes, free, free_bytes: heap_bytes - len };
    let mut pool = pool(bucket);
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    Some((heap, number, 0))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(bucket: Bucket, heap: usize, at: u64, len: u64) {
    put_back(bucket, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its bucket's spare (module comment,
/// "Heaps go back").
fn put_back(bucket: Bucket, heap: usize, mut at: u64, mut len: u64) {
    let released = {
        let mut pool = pool(bucket);
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free_bytes += len;
        if let Some((&before, &n)) = h.free.range(..at).next_back()
            && before + n == at
        {
            h.free.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = h.free.get(&(at + len)) {
            h.free.remove(&(at + len));
            len += n;
        }
        h.free.insert(at, len);
        let empty = pool.heaps[heap].as_ref().is_some_and(Heap::empty);
        let should_release = empty
            && (!bucket.keep_spare()
                || pool.heaps.iter().enumerate().any(|(i, h)| i != heap && h.as_ref().is_some_and(Heap::empty)));
        if should_release {
            pool.heaps[heap].take()
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    if let Some(h) = released {
        crate::hostmem::heap_of_pieces_gone(bucket.place(), h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    bucket: Bucket,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.bucket.place(), piece.len);
            give(piece.bucket, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    if size > MOST {
        return None;
    }
    let len = size.max(1).next_multiple_of(STEP);
    let bucket = Bucket::for_buffer(kind, pool, state, len);
    let len = placed_len_within(size, bucket.most_size())?;
    let (heap, number, at) = take(device, bucket, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(bucket, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        bucket,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, bucket.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    bucket: Bucket,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.bucket.place(), self.len);
        put_back(self.bucket, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    let bucket = Bucket::for_tiles(kind, pool, len);
    if len == 0 || !len.is_multiple_of(STEP) || len > bucket.most_size() {
        return None;
    }
    let (heap, number, at) = take(device, bucket, len)?;
    crate::hostmem::piece(pool, bucket.place(), len);
    Some(Tiles { heap, number, at, len, bucket, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps: u64 = POOLS
        .iter()
        .map(|slot| slot.0.lock().unwrap_or_else(|e| e.into_inner()).heaps.iter().flatten().count() as u64)
        .sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placed_len_handles_bounds_and_u64_max_without_overflow() {
        assert_eq!(placed_len(0), Some(STEP));
        assert_eq!(placed_len(1), Some(STEP));
        assert_eq!(placed_len(STEP), Some(STEP));
        assert_eq!(placed_len(STEP + 1), Some(2 * STEP));
        assert_eq!(placed_len(MOST), Some(MOST));
        assert_eq!(placed_len(MOST + 1), None);
        assert_eq!(placed_len(u64::MAX - 1), None);
        assert_eq!(placed_len(u64::MAX), None);
    }

    #[test]
    fn pool_slots_occupy_distinct_cache_lines() {
        for i in 0..POOLS.len() {
            let addr = std::ptr::from_ref(&POOLS[i]) as usize;
            assert_eq!(addr % 64, 0);
            if i > 0 {
                let prev = std::ptr::from_ref(&POOLS[i - 1]) as usize;
                assert!(addr - prev >= 64);
            }
        }
    }
}
