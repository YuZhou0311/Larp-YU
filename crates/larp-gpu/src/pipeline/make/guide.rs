//! Optional scheduling hints only. Never a source of shaders, PSO validity or residency.
use super::{AtomicU64, HashMap, Instant, OnceLock, Ordering};
use std::{cmp::Reverse, io, path::Path};

const NAME: &str = "draw-priority-v1.txt";
const LIMIT: usize = 32768;
static ORDER: OnceLock<HashMap<String, Rank>> = OnceLock::new();

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_PSO_GUIDE").as_deref(),
            Ok("record" | "priority")
        )
    })
}

// Window the first-use frame so short startup jitter cannot outweigh measured blocking.
#[derive(Eq, PartialEq, Ord, PartialOrd, Clone, Copy, Debug)]
pub(super) struct Rank(bool, u64, Reverse<u64>, Reverse<u64>, Reverse<u64>);

impl Rank {
    fn of(first: u64, hits: u64, make_us: u64, wait_us: u64) -> Self {
        Self(
            wait_us < 1000,
            first / 120,
            Reverse(wait_us),
            Reverse(hits),
            Reverse(make_us),
        )
    }
}

fn decode(text: &str) -> Option<HashMap<String, Rank>> {
    let (digest, body) = text.split_once('\n')?;
    if blake3::hash(body.as_bytes()).to_hex().as_str() != digest {
        return None;
    }
    let mut rows = HashMap::new();
    for line in body.lines() {
        let mut cols = line.split_ascii_whitespace();
        let key = cols.next()?;
        if rows.len() >= LIMIT || key.len() != 32 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let mut number = || cols.next()?.parse::<u64>().ok();
        let rank = Rank::of(number()?, number()?, number()?, number()?);
        if cols.next().is_some() || rows.insert(key.to_owned(), rank).is_some() {
            return None;
        }
    }
    Some(rows)
}

pub(super) fn load() {
    if std::env::var("LARP_PSO_GUIDE").as_deref() != Ok("priority") {
        return;
    }
    let Some(dir) = super::super::blobs::entries_dir() else {
        return;
    };
    use io::Read;
    let mut text = String::new();
    let Ok(f) = std::fs::File::open(dir.join(NAME)) else {
        return;
    };
    if f.take(4 * 1024 * 1024 + 1)
        .read_to_string(&mut text)
        .is_err()
        || text.len() > 4 * 1024 * 1024
    {
        return;
    }
    if let Some(rows) = decode(&text) {
        tracing::info!(
            entries = rows.len(),
            "pipelines: loaded first-use priorities"
        );
        let _ = ORDER.set(rows);
    }
}

#[derive(Default)]
pub(super) struct Usage {
    hits: AtomicU64,
    make_us: AtomicU64,
    wait_us: AtomicU64,
}

impl Usage {
    pub(super) fn made(&self, t: Instant) {
        self.make_us
            .store(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    pub(super) fn ask(&self, pending: bool) -> Option<Wait<'_>> {
        self.hits.fetch_add(1, Ordering::Relaxed);
        pending.then(|| Wait(self, Instant::now()))
    }
}

pub(super) struct Wait<'a>(&'a Usage, Instant);
impl Drop for Wait<'_> {
    fn drop(&mut self) {
        self.0
            .wait_us
            .fetch_add(self.1.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

pub(super) fn rank(key: &str) -> Option<Rank> {
    ORDER.get()?.get(key).copied()
}

fn publish(dir: &Path, body: &str) -> io::Result<()> {
    use io::Write;
    let tmp = dir.join(format!("{NAME}.{}.tmp", std::process::id()));
    let mut file = std::fs::File::create_new(&tmp)?;
    let result = (|| {
        writeln!(file, "{}", blake3::hash(body.as_bytes()).to_hex())?;
        file.write_all(body.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, dir.join(NAME))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
}

// Called at suspension only. Do not save an empty profile over the last trip during warm-up.
pub(in crate::pipeline) fn save() {
    if !enabled() {
        return;
    }
    let Some(dir) = super::super::blobs::entries_dir() else {
        return;
    };
    let mut rows = Vec::new();
    {
        let shared = super::SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let Some(shared) = shared.as_ref() else {
            return;
        };
        for (key, p) in shared {
            let Some(s) = p.usage.as_ref() else {
                continue;
            };
            let first = p.asked.load(Ordering::Relaxed);
            let hits = s.hits.load(Ordering::Relaxed);
            if hits == 0 || first == u64::MAX || !matches!(p.made.get(), Some(Some(_))) {
                continue;
            }
            let make = s.make_us.load(Ordering::Relaxed);
            let wait = s.wait_us.load(Ordering::Relaxed);
            rows.push((
                Rank::of(first, hits, make, wait),
                key.clone(),
                first,
                hits,
                make,
                wait,
            ));
        }
    }
    if rows.is_empty() || !super::world_loaded() {
        return;
    }
    rows.sort_unstable();
    rows.truncate(LIMIT);
    let mut body = String::new();
    let mut blocked = 0;
    let mut total = 0u64;
    for (_, key, first, hits, make, wait) in &rows {
        use std::fmt::Write;
        let _ = writeln!(body, "{key} {first} {hits} {make} {wait}");
        blocked += u64::from(*wait >= 1000);
        total = total.saturating_add(*wait);
    }
    match publish(dir, &body) {
        Ok(()) => tracing::info!(
            entries = rows.len(),
            blocked,
            total_us = total,
            "pipelines: saved first-use priorities"
        ),
        Err(e) => tracing::warn!(error=%e,"pipelines: priority hints not saved"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rank_keeps_waits_and_early_demand_first() {
        let rank = Rank::of;
        assert!(rank(180, 1, 11, 1200) < rank(0, 200, 5011, 0));
        assert!(rank(119, 1, 1, 0) < rank(120, 2, 2, 0));
        assert!(rank(0, 8, 100, 0) < rank(0, 1, 110, 0));
    }
    #[test]
    fn truncated_or_ambiguous_hints_are_ignored() {
        let key = "1234567890abcdef".repeat(2);
        let line = format!("{key} 3 12 20 5000\n");
        let encode = |s: &str| format!("{}\n{s}", blake3::hash(s.as_bytes()).to_hex());
        let good = encode(&line);
        assert_eq!(decode(&good).unwrap()[&key], Rank::of(3, 12, 20, 5000));
        assert!(decode(good.trim_end()).is_none());
        assert!(decode(&encode(&line.repeat(2))).is_none());
        assert!(decode(&encode("bad 1 2 3 4")).is_none());
    }
}
