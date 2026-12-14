//! Coarse GPU diagnostics. The phase number comes from the title marker and
//! is a label only. It never decides which commands are recorded or sent.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Off,
    Programs,
    Phases,
    Classes,
}

fn parse(s: Option<&str>) -> Mode {
    match s {
        None | Some("" | "0") => Mode::Off,
        Some("phases") => Mode::Phases,
        Some("classes") => Mode::Classes,
        _ => Mode::Programs,
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("LARP_CARD_TIMES").ok().as_deref()))
}

pub(super) const WORK: &str = "draws and dispatches";

pub(super) fn timeline() -> bool {
    matches!(mode(), Mode::Phases | Mode::Classes)
}

/// Classify each pipeline by binding requirements, not shader identity.
/// A structure binding does not prove every invocation traversed it.
pub(super) fn class(p: &crate::pipeline::host::HostPipeline) -> u8 {
    let mut flags = u8::from(p.compute) | (u8::from(p.mesh) << 1);
    for s in &p.stages {
        flags |= u8::from(s.plan.structures || s.heap_structures) << 2;
        flags |= u8::from(s.walks_listed) << 3;
        flags |= u8::from(s.plan.memory) << 4;
        flags |= u8::from(s.quad) << 5;
        flags |= u8::from(s.plan.lists) << 6;
    }
    flags
}

fn class_name_id(name: &str) -> Option<u64> {
    let n = name.strip_prefix("pipeline class ")?.parse::<u8>().ok()?;
    (n < 128).then_some(u64::from(n | 0x80))
}

pub(super) fn class_name(flags: u8) -> &'static str {
    static NAMES: OnceLock<[String; 128]> = OnceLock::new();
    &NAMES.get_or_init(|| std::array::from_fn(|i| format!("pipeline class {i}")))[usize::from(flags)]
}

pub(super) fn label(scope: Option<&str>, name: &str) -> u64 {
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
        // 8 remains the catch-all. Keep auxiliary lists distinguishable
        // from title work, including their independent sends on GRAPHICS.
        "layer: the present's copy" => 9,
        "layer: readback objects' bytes up" => 10,
        "layer: texture uploads" => 11,
        "layer: mip handles' copies" => 12,
        "layer: uploads into texture objects" => 13,
        "layer: card copies brought up to date" => 14,
        "layer: copies between card copies" => 15,
        "layer: compare of card copies" => 16,
        "layer: preludes" => 17,
        "layer: copies back behind the lists" => 18,
        "layer: title's waits for earlier work, recorded again" => 19,
        _ => class_name_id(name).unwrap_or(8),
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
    if !timeline() || !crate::host::timeline::on()
        || CALLS[queue].fetch_add(1, Ordering::Relaxed) % 16 != 0
    {
        return query().map_or(0, |(clock, _)| clock);
    }
    calibrate(host, queue)
}

/// GPU timestamp epochs are adapter-specific. To join with external
/// telemetry, bound the wall time of this queue reading on both sides.
pub(super) fn calibrate(host: &crate::host::Host, queue: usize) -> u64 {
    calibrated(queue, || host.queue_clock(queue))
}

pub(super) fn calibrated(queue: usize, sample: impl FnOnce() -> Option<(u64, u64)>) -> u64 {
    let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .ok().and_then(|d| u64::try_from(d.as_nanos()).ok());
    let before = now();
    let Some((clock, hz)) = sample() else { return 0 };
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
        assert_eq!(parse(Some("classes")), Mode::Classes);
    }

    #[test]
    fn binding_classes_have_distinct_codes_without_overwriting_phase_or_layer() {
        for flags in 0..128 {
            let name = class_name(flags);
            assert_eq!(label(Some("phase 9"), name), (10 << 8) | 128 | u64::from(flags));
        }
        assert_eq!(label(None, "pipeline class 128"), 8);
        assert_eq!(label(None, "pipeline class x"), 8);
    }

    #[test]
    fn auxiliary_lists_are_identifiable_in_and_out_of_phases() {
        assert_eq!(label(None, "layer: the present's copy"), 9);
        assert_eq!(label(None, "layer: card copies brought up to date"), 14);
        assert_eq!(label(None, "layer: copies between card copies"), 15);
        assert_eq!(label(Some("phase 7"), "layer: preludes"), (8 << 8) | 17);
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
