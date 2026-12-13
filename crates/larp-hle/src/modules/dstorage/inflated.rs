//! Short-lived, byte-bounded reuse of zlib-only reads from open archives.
//! A title file is opened with FILE_SHARE_READ only. The key is unique to
//! that open, not its path, timestamp, pointer or Windows handle number.
//! All title destinations, staging claims and status entries still run
//! through the usual scheduler. This has no disk format.

use super::{Request, ZLIB};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

const MAX_ENTRIES: usize = 32768;
const MAX_READ: usize = 32 << 20;
const MAX_INPUT_SCRATCH: usize = 1 << 20;

// A worker usually reads a long run of small compressed chunks. Keep an
// initialized prefix between exact reads instead of faulting new pages
// into the process for each chunk. No cache lock or TLS borrow spans I/O.
thread_local! {
    static INPUT: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}

fn compressed(size: usize) -> Option<Vec<u8>> {
    let mut bytes = if size <= MAX_INPUT_SCRATCH { INPUT.take() } else { Vec::new() };
    if bytes.len() < size {
        bytes.try_reserve_exact(size - bytes.len()).ok()?;
        bytes.resize(size, 0);
    }
    Some(bytes)
}

fn release_input(bytes: Vec<u8>) {
    if bytes.capacity() <= MAX_INPUT_SCRATCH {
        INPUT.set(bytes);
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Key {
    opened: u64,
    offset: u64,
    source: u32,
    destination: u32,
}

impl Key {
    fn new(opened: u64, options: u64, offset: u64, source: u32, destination: u32) -> Option<Self> {
        if options != ZLIB || opened == 0 || source == 0 || destination == 0 || destination as usize > MAX_READ {
            return None;
        }
        offset.checked_add(u64::from(source))?;
        Some(Self { opened, offset, source, destination })
    }
}

pub(super) fn next_open() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_update(Relaxed, Relaxed, |n| n.checked_add(1)).unwrap_or(0)
}

type Bytes = Arc<Vec<u8>>;

#[derive(Default)]
struct Data {
    fifo: VecDeque<Key>,
    blobs: HashMap<Key, Bytes>,
    bytes: usize,
    hits: u64,
    requests: u64,
    saved: u64,
}

struct Cache {
    budget: usize,
    data: Mutex<Data>,
}

// Count only adjacent, eligible reads. Even a match is just an upper bound:
// cancellation and destination overlap checks can still split a pair.
fn adjacent(keys: impl Iterator<Item = Option<Key>>) -> (u64, u64) {
    let (mut prev, mut reads, mut pairs) = (None, 0, 0);
    for key in keys {
        reads += u64::from(key.is_some());
        pairs += u64::from(key.is_some() && key == prev);
        prev = key;
    }
    (reads, pairs)
}

pub(super) fn observe_batch(commands: &[super::Command]) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("LARP_ZLIB_BATCH_PROBE").as_deref() == Ok("1")) {
        return;
    }
    let (reads, pairs) = adjacent(commands.iter().map(|command| {
        let super::Command::Read(r, _) = command else { return None };
        if r.options != ZLIB || r.source.is_null() {
            return None;
        }
        Key::new(super::file_id(r)?.opened, r.options, r.offset, r.source_size, r.destination_size)
    }));
    static READS: AtomicU64 = AtomicU64::new(0);
    static PAIRS: AtomicU64 = AtomicU64::new(0);
    let before = READS.fetch_add(reads, Relaxed);
    let total = PAIRS.fetch_add(pairs, Relaxed) + pairs;
    if before / 8192 != (before + reads) / 8192 || pairs > 0 {
        tracing::info!(reads = before + reads, pairs = total, "dstorage: adjacent zlib candidates");
    }
}

fn budget_mb(text: Option<&str>) -> Option<usize> {
    let n: usize = text?.trim().parse().ok()?;
    (16..=1024).contains(&n).then_some(n)
}

/// Files only. `None` means to take the normal decode path (for example
/// when a staging allocation would be too large). A failed read or write
/// is reported to the caller and never published as a cache entry.
pub(super) fn read(request: &Request, into: Option<&super::Destination>) -> Option<Result<(), super::HRESULT>> {
    if request.options != ZLIB {
        return None;
    }
    static CACHE: OnceLock<Option<Cache>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let mib = budget_mb(std::env::var("LARP_DSTORAGE_REUSE_MB").ok().as_deref())?;
            tracing::info!(mib, "dstorage: reuse inflated reads for live files");
            Some(Cache::new(mib << 20))
        })
        .as_ref()?
        .read(request, into)
}

impl Cache {
    fn new(budget: usize) -> Self {
        Self { budget, data: Mutex::new(Data::default()) }
    }

    fn read(&self, request: &Request, into: Option<&super::Destination>) -> Option<Result<(), super::HRESULT>> {
        use super::{Phase, fail, into_destination, read_into, stats, unpack};

        let size = request.destination_size as usize;
        if request.options != ZLIB || size > self.budget / 4 || request.source.is_null() {
            return None;
        }
        let opened = super::file_id(request)?.opened;
        let key = Key::new(opened, request.options, request.offset, request.source_size, request.destination_size)?;
        let land = |bytes: &[u8]| {
            stats::timed(Phase::Write, || {
                into_destination(request, into, size, |out| {
                    // A shorter stream leaves the remainder of this particular destination intact.
                    out[..bytes.len()].copy_from_slice(bytes);
                    Ok(bytes.len())
                })
            })
        };
        let mut bytes = Vec::new();
        if let Some(bytes) = self.lookup(key, &mut bytes) {
            return Some(land(&bytes));
        }
        bytes.try_reserve_exact(size.saturating_sub(bytes.len())).ok()?;
        let len = request.source_size as usize;
        let mut source = compressed(len)?;
        Some((|| {
            let input = &mut source[..len];
            read_into(request, input).map_err(|hr| fail(request, hr, "reading the source"))?;
            bytes.resize(size, 0);
            let n = unpack(request, 0, None, input, &mut bytes)?;
            release_input(source);
            bytes.truncate(n);
            land(&bytes)?;
            self.put(key, bytes);
            Ok(())
        })())
    }

    #[cfg(test)]
    fn get(&self, key: Key) -> Option<Bytes> {
        self.lookup(key, &mut Vec::new())
    }

    fn lookup(&self, key: Key, scratch: &mut Vec<u8>) -> Option<Bytes> {
        let mut data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        data.requests += 1;
        let value = data.blobs.get(&key).cloned();
        if let Some(bytes) = &value {
            data.hits += 1;
            data.saved += bytes.len() as u64;
        } else {
            // Under pressure the next FIFO eviction can sometimes back
            // this decode. An active reader must retain its own allocation.
            // Only exact capacity matches qualify, so no extra space is
            // charged. A failed decode never publishes partial output.
            let size = key.destination as usize;
            if (data.bytes.saturating_add(size) > self.budget || data.fifo.len() >= MAX_ENTRIES)
                && let Some(&old) = data.fifo.front()
                && let Some(old_bytes) = data.blobs.get(&old)
                && old_bytes.capacity() == size
                && Arc::strong_count(old_bytes) == 1
                && let Some(entry) = data.blobs.remove(&old)
            {
                data.bytes -= size;
                data.fifo.pop_front();
                if let Ok(reused) = Arc::try_unwrap(entry) {
                    *scratch = reused;
                }
            }
        }
        if data.requests.is_multiple_of(32768) {
            let (requests, hits, bytes, saved) = (data.requests, data.hits, data.bytes, data.saved);
            drop(data);
            tracing::info!(requests, hits, bytes, saved, "dstorage: inflated reuse");
        }
        value
    }

    fn put(&self, key: Key, bytes: Vec<u8>) {
        let size = bytes.capacity();
        if bytes.is_empty() || bytes.len() > key.destination as usize || size > self.budget {
            return;
        }
        let value = Arc::new(bytes);
        let mut retired = Vec::new();
        let mut data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        // Concurrent misses can both decode. Only publish one, and never
        // move a reader's allocation while it is copying into its destination.
        if data.blobs.contains_key(&key) {
            return;
        }
        while data.bytes > self.budget - size || data.fifo.len() >= MAX_ENTRIES {
            let Some(old) = data.fifo.pop_front() else { return };
            if let Some(entry) = data.blobs.remove(&old) {
                data.bytes -= entry.capacity();
                retired.push(entry);
            }
        }
        data.bytes += size;
        data.fifo.push_back(key);
        data.blobs.insert(key, value);
        drop(data);
        drop(retired);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_only_in_the_same_run_of_eligible_reads() {
        let a = Key::new(1, ZLIB, 0, 64, 128);
        let b = Key::new(2, ZLIB, 0, 64, 128);
        assert_eq!(adjacent([a, None, a, b, b, None, None, b].into_iter()), (5, 1));
        assert_eq!(adjacent([a].into_iter()), (1, 0));
    }

    #[test]
    fn exact_eviction_recycles_storage_only_after_readers_leave() {
        let a = Key::new(next_open(), ZLIB, 0, 1, 8).unwrap();
        let b = Key { offset: 2, ..a };
        let cache = Cache::new(8);
        cache.put(a, vec![17; 8]);
        let mut spare = Vec::new();
        let held = cache.get(a).unwrap();
        let ptr = held.as_ptr();
        assert!(cache.lookup(b, &mut spare).is_none());
        assert_eq!(spare.capacity(), 0);
        assert_eq!(&**held, &[17; 8]);
        drop(held);
        assert!(cache.lookup(b, &mut spare).is_none());
        assert_eq!(spare.as_ptr(), ptr);
        assert_eq!(cache.data.lock().unwrap().bytes, 0);
        spare[..3].fill(4);
        spare.truncate(3);
        cache.put(b, spare);
        assert_eq!(&**cache.get(b).unwrap(), &[4; 3]);
    }

    #[test]
    fn compressed_scratch_is_bounded_and_can_serve_shorter_reads() {
        let mut src = compressed(500).unwrap();
        src[..500].fill(9);
        let old = src.as_ptr();
        release_input(src);
        let mut again = compressed(200).unwrap();
        assert_eq!(again.as_ptr(), old);
        again[..200].fill(1);
        assert_eq!(again[200], 9);
        release_input(again);
        release_input(compressed(MAX_INPUT_SCRATCH + 1).unwrap());
        let retained = INPUT.take();
        assert_eq!(retained.as_ptr(), old);
    }

    #[test]
    fn only_immutable_zlib_ranges_from_the_same_open_can_hit() {
        let file = next_open();
        let k = Key::new(file, ZLIB, 17, 4, 16).unwrap();
        for unsupported in [0, ZLIB | super::super::MEMORY_SOURCE, ZLIB | 2] {
            assert!(Key::new(file, unsupported, 17, 4, 16).is_none());
        }
        assert!(Key::new(file, ZLIB, u64::MAX, 4, 16).is_none());
        assert!(Key::new(0, ZLIB, 0, 1, 1).is_none());
        assert!(Key::new(file, ZLIB, 0, 4, MAX_READ as u32 + 1).is_none());
        let c = Cache::new(128);
        c.put(k, vec![1, 2, 3]);
        assert_eq!(c.get(k).unwrap().as_slice(), [1, 2, 3]);
        for other in [
            Key { opened: next_open(), ..k },
            Key { offset: 18, ..k },
            Key { source: 5, ..k },
            Key { destination: 17, ..k },
        ] {
            assert!(c.get(other).is_none());
        }
    }

    #[test]
    fn eviction_preserves_active_readers_and_does_not_double_charge() {
        let a = Key::new(next_open(), ZLIB, 0, 2, 8).unwrap();
        let b = Key { offset: 3, ..a };
        let c = Cache::new(8);
        c.put(a, vec![9; 8]);
        c.put(a, vec![8; 8]);
        let old = c.get(a).unwrap();
        c.put(b, vec![5; 7]);
        assert!(c.get(a).is_none());
        assert_eq!(old.as_slice(), [9; 8]);
        assert_eq!(c.get(b).unwrap().as_slice(), [5; 7]);
        let data = c.data.lock().unwrap();
        assert_eq!(data.bytes, 7);
        assert_eq!(data.fifo.len(), 1);
    }

    /// The published value is the actual inflated prefix. Repeated reads
    /// still honour destination refusal. Replacing a file at the same path
    /// and opening it again can never hit the previous open's entry.
    #[test]
    fn repeat_decode_preserves_the_destination_and_reopen_contract() {
        use super::super::{Destination, FILE_VTABLE, File, Instance, Object, release, store};
        use std::os::windows::fs::OpenOptionsExt;
        let path = std::env::temp_dir().join(format!("larp-zlib-reuse-{}", std::process::id()));
        let cache = Cache::new(512);
        let hello = [120u8, 156, 203, 72, 205, 201, 201, 7, 0, 6, 44, 2, 21];
        let world = [120u8, 156, 43, 207, 47, 202, 73, 1, 0, 6, 166, 2, 41];
        for (data, expected) in [(hello, b"hello"), (world, b"world")] {
            std::fs::write(&path, data).unwrap();
            let f = std::fs::File::options().read(true).share_mode(1).open(&path).unwrap();
            let id = store::FileId::of(&path.to_string_lossy(), &f).unwrap();
            let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File::new(f, None, Some(id)));
            let mut out = [0x55u8; 9];
            let request = Request {
                options: ZLIB, destination: out.as_mut_ptr().cast(), _page_offset: 0, destination_size: 9,
                source: file.cast_const(), offset: 0, source_size: data.len() as u32, intermediate_size: 0,
                tag: 0, name: std::ptr::null(),
            };
            let refused = Some(&Destination::Refused);
            let title = Some(&Destination::Title);
            assert!(cache.read(&request, refused).unwrap().is_err());
            assert!(cache.read(&Request { source_size: 2, ..request }, title).unwrap().is_err());
            assert!(cache.read(&Request { offset: data.len() as u64, ..request }, title).unwrap().is_err());
            assert_eq!(out, [0x55; 9]);
            cache.read(&request, title).unwrap().unwrap();
            assert_eq!(&out[..5], expected);
            assert_eq!(&out[5..], &[0x55; 4]);
            out.fill(0xc0);
            let mut second = request;
            second.destination = out.as_mut_ptr().cast();
            assert!(cache.read(&second, refused).unwrap().is_err());
            assert_eq!(out, [0xc0; 9]);
            cache.read(&second, title).unwrap().unwrap();
            assert_eq!(&out[..5], expected);
            assert_eq!(&out[5..], &[0xc0; 4]);
            release::<File>(file.cast());
        }
        std::fs::remove_file(&path).unwrap();
        let data = cache.data.lock().unwrap();
        assert_eq!(data.hits, 4);
        assert_eq!(data.blobs.len(), 2);
    }

    #[test]
    fn simultaneous_misses_publish_one_complete_value() {
        let cache = Cache::new(256);
        let key = Key::new(next_open(), ZLIB, 2, 3, 64).unwrap();
        let rendezvous = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    assert!(cache.get(key).is_none());
                    rendezvous.wait();
                    cache.put(key, vec![42; 64]);
                    assert_eq!(cache.get(key).unwrap().as_slice(), &[42; 64]);
                });
            }
        });
        let state = cache.data.lock().unwrap();
        assert_eq!((state.bytes, state.blobs.len(), state.fifo.len()), (64, 1, 1));
    }

    #[test]
    fn cache_budget_is_opt_in_and_bounded() {
        for s in [None, Some(""), Some("0"), Some("15"), Some("1025"), Some("99999999999999")] {
            assert_eq!(budget_mb(s), None);
        }
        assert_eq!(budget_mb(Some("512 ")), Some(512));
    }
}
