//! Experimental, per-process single-slice upload cache. Cached bytes are immutable.
//! Preserve the format, pitch and placement returned by GetCopyableFootprints.
use crate::texture::Part;
use larp_formats::texture::Layout;
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, OnceLock},
    time::Instant,
};

const MAX: usize = 4 << 20;
const BUDGET: usize = 32 << 20;
const COUNT: usize = 512;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_LINEAR_MIPS").as_deref() == Ok("1"))
}

#[derive(PartialEq, Eq)]
struct Signature {
    layout: Layout,
    // Title mip, slice, format, extent, pitch, rows, offset, D3D subresource and unpadded width.
    parts: Vec<[u64; 11]>,
}

struct Entry {
    sig: Signature,
    bytes: Arc<[u8]>,
}

#[derive(Default)]
struct Cache {
    entries: HashMap<blake3::Hash, Entry>,
    fifo: VecDeque<blake3::Hash>,
    used: usize,
    calls: u64,
    hits: u64,
    copied: u64,
    micros: u64,
}

impl Cache {
    fn find(&self, key: &blake3::Hash, sig: &Signature, n: usize) -> Option<Arc<[u8]>> {
        let entry = self.entries.get(key)?;
        (entry.sig == *sig && entry.bytes.len() == n).then(|| entry.bytes.clone())
    }
    fn insert(&mut self, key: blake3::Hash, sig: Signature, bytes: Arc<[u8]>) {
        if bytes.len() > MAX || self.entries.contains_key(&key) {
            return;
        }
        while self.used + bytes.len() > BUDGET || self.entries.len() >= COUNT {
            let Some(old) = self.fifo.pop_front() else {
                return;
            };
            if let Some(entry) = self.entries.remove(&old) {
                self.used -= entry.bytes.len();
            }
        }
        self.used += bytes.len();
        self.fifo.push_back(key);
        self.entries.insert(key, Entry { sig, bytes });
    }
}

// Only called for a complete upload allocation owned by this one slice.
// Return None to use the normal direct detiler. Never read back write-combined memory.
pub(super) fn try_upload(
    layout: &Layout,
    src: &[u8],
    dst: *mut u8,
    parts: &[Part],
    total: u64,
    meta: impl Iterator<Item = (u32, u64)>,
) -> Option<bool> {
    if !(16384..=MAX).contains(&src.len())
        || !(16384..=MAX as u64).contains(&total)
        || parts.len() > 16
    {
        return None;
    }
    let start = Instant::now();
    let mut size = total;
    let mut signature = Vec::with_capacity(parts.len());
    for (p, (sub, row)) in parts.iter().zip(meta) {
        let f = p.footprint.Footprint;
        let at = p.footprint.Offset;
        let pitch = u64::from(f.RowPitch);
        let lines = u64::from(f.Depth) * u64::from(p.rows);
        let last = at.checked_add(lines.checked_sub(1)?.checked_mul(pitch)?)?;
        if row > pitch || last.checked_add(row)? > total {
            return None;
        }
        size = size.max(last.checked_add(pitch)?);
        signature.push([
            p.mip.into(),
            p.slice.into(),
            f.Format.0 as u64,
            f.Width.into(),
            f.Height.into(),
            f.Depth.into(),
            pitch,
            p.rows.into(),
            at,
            sub.into(),
            row,
        ]);
    }
    if size > MAX as u64 || signature.len() != parts.len() {
        return None;
    }
    let sig = Signature {
        layout: layout.clone(),
        parts: signature,
    };
    let key = blake3::hash(src);
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let lock = || cache.lock().unwrap_or_else(|e| e.into_inner());
    let hit = lock().find(&key, &sig, total as usize);
    let reused = hit.is_some();
    let data = match hit {
        Some(data) => data,
        None => {
            let mut linear = vec![0u8; size as usize];
            if !crate::texture::detile_into(layout, src, linear.as_mut_ptr(), parts) {
                return Some(false);
            }
            linear.truncate(total as usize);
            let data: Arc<[u8]> = linear.into();
            lock().insert(key, sig, data.clone());
            data
        }
    };
    // SAFETY: upload_memory(total) allocated this full span. The source is CPU-owned.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
    }
    let mut c = lock();
    c.calls += 1;
    c.micros += start.elapsed().as_micros() as u64;
    if reused {
        c.hits += 1;
        c.copied += total;
    }
    if c.calls.is_power_of_two() || c.calls % 4096 == 0 {
        tracing::info!(
            calls = c.calls,
            hits = c.hits,
            hit_bytes = c.copied,
            used = c.used,
            total_us = c.micros,
            "textures: linear mip cache"
        );
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sig() -> Signature {
        use larp_formats::texture::*;
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        Signature {
            layout,
            parts: vec![[0; 11]],
        }
    }
    #[test]
    fn changed_layout_or_extent_falls_back_and_eviction_keeps_readers_alive() {
        let mut c = Cache::default();
        let key = blake3::hash(b"a");
        c.insert(key, sig(), Arc::from([42]));
        let held = c.find(&key, &sig(), 1).unwrap();
        let mut other = sig();
        other.parts[0][6] = 512;
        assert!(c.find(&key, &other, 1).is_none());
        assert!(c.find(&key, &sig(), 2).is_none());
        assert!(c.find(&blake3::hash(b"b"), &sig(), 1).is_none());
        for n in 0..COUNT {
            c.insert(blake3::hash(&n.to_le_bytes()), sig(), Arc::from([1]));
        }
        assert!(c.find(&key, &sig(), 1).is_none());
        assert_eq!(held[0], 42);
        assert_eq!(c.used, COUNT);
    }
}
