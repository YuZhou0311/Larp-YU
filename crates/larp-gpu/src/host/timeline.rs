//! Optional, bounded, non-blocking handoff to a trace writer. CPU times
//! share one monotonic origin. Queue ticks require the matching clock rows.
//! Do not flush from the renderer, even on a slow frame.
use std::io::{BufWriter, Write};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::{Duration, Instant};

struct Event {
    us: u64,
    name: &'static str,
    queue: usize,
    data: [u64; 4],
}

struct Trace {
    origin: Instant,
    sender: SyncSender<Event>,
}

static TRACE: OnceLock<Option<Trace>> = OnceLock::new();
static DROPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) const CPU: usize = 3;
pub(crate) const COPY: usize = 2;

fn open() -> Option<Trace> {
    let path = std::env::var_os("LARP_FRAME_TRACE").filter(|s| !s.is_empty())?;
    let file = std::fs::File::create_new(&path)
        .map_err(|e| tracing::warn!(?path, %e, "frame trace disabled"))
        .ok()?;
    let (sender, receiver) = sync_channel(16384);
    let origin = Instant::now();
    std::thread::Builder::new()
        .name("larp-frame-trace".into())
        .spawn(move || {
            if let Err(e) = write_stream(origin, receiver, BufWriter::with_capacity(262144, file)) {
                tracing::warn!(%e, "frame trace stopped");
            }
        })
        .map_err(|e| tracing::warn!(%e, "frame trace unavailable"))
        .ok()?;
    tracing::info!(?path, "frame trace enabled");
    Some(Trace { origin, sender })
}

#[inline]
pub(crate) fn on() -> bool {
    TRACE.get_or_init(open).is_some()
}

#[inline]
pub(crate) fn push(name: &'static str, queue: usize, data: [u64; 4]) {
    if let Some(trace) = TRACE.get_or_init(open) {
        let us = trace.origin.elapsed().as_micros() as u64;
        if trace
            .sender
            .try_send(Event {
                us,
                name,
                queue,
                data,
            })
            .is_err()
        {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn write_stream(origin: Instant, rx: Receiver<Event>, mut file: impl Write) -> std::io::Result<()> {
    writeln!(file, "cpu_us,event,queue,a,b,c,d,dropped")?;
    let mut pending = None;
    let mut flush = Instant::now();
    loop {
        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(Event {
                us,
                name,
                queue,
                data: [a, b, c, d],
            }) => {
                if name == "queued" {
                    pending = Some((us, a, "pending"));
                } else if name == "flip" {
                    // Watch the other side of present too. A blocked producer may
                    // never enqueue another job. Record the last completed frame.
                    pending = Some((us, a, "no_job"));
                }
                writeln!(
                    file,
                    "{us},{name},{queue},{a},{b},{c},{d},{}",
                    DROPPED.load(Ordering::Relaxed)
                )?;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return file.flush(),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
        }
        let now = origin.elapsed().as_micros() as u64;
        if let Some((queued, frame, kind)) = pending
            && now.saturating_sub(queued) >= 100_000
        {
            writeln!(
                file,
                "{now},{kind},{CPU},{frame},{queued},0,0,{}",
                DROPPED.load(Ordering::Relaxed)
            )?;
            pending = None;
            file.flush()?;
        }
        if flush.elapsed() >= Duration::from_millis(100) {
            file.flush()?;
            flush = Instant::now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stalled_ack_has_an_independent_marker_and_ordered_reply_does_not() {
        let (tx, rx) = sync_channel(6);
        for (name, frame, us) in [
            ("queued", 6, 1), ("flip", 6, 100010), ("queued", 7, 299990), ("flip", 7, 299998),
        ] {
            tx.send(Event {
                us,
                name,
                queue: CPU,
                data: [frame, 0, 0, 0],
            })
            .unwrap();
        }
        drop(tx);
        let mut out = Vec::new();
        write_stream(Instant::now() - Duration::from_millis(300), rx, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text.matches(",pending,").count(), 1);
        assert!(text.contains(",pending,3,6,1,"));
        assert_eq!(text.matches(",no_job,").count(), 1);
        assert!(text.contains(",no_job,3,6,100010,"));
    }
}
