//! Coarse GPU diagnostics. The phase number comes from the title marker and
//! is a label only. It never decides which commands are recorded or sent.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Off,
    Programs,
    Phases,
}

fn parse(s: Option<&str>) -> Mode {
    match s {
        None | Some("" | "0") => Mode::Off,
        Some("phases") => Mode::Phases,
        _ => Mode::Programs,
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("LARP_CARD_TIMES").ok().as_deref()))
}

pub(super) const WORK: &str = "draws and dispatches";

fn label(scope: Option<&str>, name: &str) -> u64 {
    let id = scope.and_then(|s| s.strip_prefix("phase "))
        .and_then(|s| s.split(':').next()?.parse::<u32>().ok())
        .map_or(0, |n| u64::from(n) + 1);
    let kind = match name {
        WORK => 0,
        START => 1,
        "layer: DLSS upscaling" => 2,
        "layer: NIS sharpening of DLSS's picture" => 3,
        AFTER_UPSCALER => 4,
        "layer: ray-tracing structure builds" => 5,
        "layer: position copies for the builds" => 6,
        "layer: depth textures and their twins" => 7,
        _ => 8,
    };
    (id << 8) | kind
}

pub(super) fn spans(queue: usize, submission: u64, marks: &[Mark], ticks: &[u64]) {
    for (m, t) in marks.iter().zip(ticks.windows(2)) {
        if t[0] < t[1] {
            crate::host::timeline::push("gpu_phase", queue,
                [submission, t[0], t[1], label(m.scope, m.name.as_ref())]);
        }
    }
}

/// Reuse the queue calibration already sampled for 'sent', without an
/// extra queue call. Emit both ends of the wall clock bracket so that
/// long CPU stalls are detectable during alignment with external samples.
pub(super) fn clock(host: &crate::host::Host, queue: usize) -> u64 {
    let query = || host.queue_clock(queue);
    // Sampling a global submission number can starve one queue when the
    // title alternates queues. Sample the first send on each and then 1/16.
    static CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    if mode() != Mode::Phases || !crate::host::timeline::on()
        || CALLS[queue].fetch_add(1, Ordering::Relaxed) % 16 != 0
    {
        return query().map_or(0, |(clock, _)| clock);
    }
    let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .ok().and_then(|d| u64::try_from(d.as_nanos()).ok());
    let before = now();
    let Some((clock, hz)) = query() else { return 0 };
    if let (Some(lo), Some(hi)) = (before, now()) && lo <= hi && hz != 0 {
        crate::host::timeline::push("gpu_cal", queue, [clock, hz, lo, hi]);
    }
    clock
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_mode_requires_an_explicit_value_and_preserves_legacy_switches() {
        for v in [None, Some("0"), Some("")] { assert_eq!(parse(v), Mode::Off); }
        for v in ["1", "yes", "zones", "on"] { assert_eq!(parse(Some(v)), Mode::Programs); }
        assert_eq!(parse(Some("phases")), Mode::Phases);
    }

    #[test]
    fn unscoped_marks_and_phase_zero_are_distinct_and_do_not_truncate_ids() {
        assert_eq!(label(None, WORK), 0);
        assert_eq!(label(Some("phase 0"), WORK), 256);
        assert_eq!(label(Some("phase 123: pass"), START), (124 << 8) | 1);
        assert_eq!(label(Some("phase 4294967295"), AFTER_UPSCALER), (1 << 40) | 4);
        assert_eq!(label(Some("not a phase"), "layer: DLSS upscaling"), 2);
        assert_eq!(label(None, "other"), 8);
    }
}
