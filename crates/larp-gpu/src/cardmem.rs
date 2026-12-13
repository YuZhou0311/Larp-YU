//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::atomic::Ordering::{Acquire, AcqRel, Release};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`] (or [`MARGIN_SMALL_CARD`] on cards
    /// under [`SHARE_UNDER`] to stay below the WDDM eviction cliff), plus
    /// a reserve while DLSS frame generation is active.
    pub(crate) fn target(&self) -> u64 {
        let min_margin = if self.budget < SHARE_UNDER { MARGIN_SMALL_CARD } else { MARGIN_LEAST };
        let base = (self.budget / 16).max(min_margin);
        let fg = if self.budget < SHARE_UNDER && crate::dlssfg::asked_count() > 0 {
            MARGIN_DLSS_FG
        } else {
            0
        };
        self.budget.saturating_sub(base + fg)
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] (or 128 MB on < 10 GB cards)
    /// and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        if self.budget < SHARE_UNDER {
            (self.budget / 32).clamp(128 << 20, RESERVE_LEAST)
        } else {
            (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
        }
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// Larger margin on <= 8 GB cards so `mips::Store::trim` sheds cold textures
/// gently before Windows WDDM triggers 250-500 ms PCIe eviction stalls (~6.5 GB).
const MARGIN_SMALL_CARD: u64 = 768 << 20;
/// Extra headroom kept under the target on cards below [`SHARE_UNDER`] when
/// DLSS frame generation is active, so Streamline does not hit error 39.
const MARGIN_DLSS_FG: u64 = 1024 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0 });

/// A per-thread copy of the last look. The revision invalidates it when any
/// thread refreshes the shared snapshot; the frame and timestamp preserve
/// the shared cache's existing lifetime rules.
#[derive(Clone, Copy)]
struct LocalLook {
    frame: u64,
    at: Instant,
    revision: u64,
    figures: Option<Figures>,
    heaps: u64,
}

impl LocalLook {
    fn valid(self, frame: u64, revision: u64, now: Instant) -> bool {
        revision & 1 == 0
            && self.revision == revision
            && self.frame == frame
            && now.saturating_duration_since(self.at) < HELD
    }
}

static LOOK_REVISION: AtomicU64 = AtomicU64::new(0);

/// Closes a snapshot refresh's odd revision even if the refresh unwinds.
struct RevisionWrite<'a>(&'a AtomicU64);

impl<'a> RevisionWrite<'a> {
    fn begin(revision: &'a AtomicU64) -> Self {
        revision.fetch_add(1, AcqRel);
        Self(revision)
    }
}

impl Drop for RevisionWrite<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Release);
    }
}

/// Runs a snapshot write with an odd revision, closing it on success or unwind.
fn write_revision<T>(revision: &AtomicU64, write: impl FnOnce() -> T) -> T {
    let _revision_write = RevisionWrite::begin(revision);
    write()
}

/// Invalidates the shared timestamp if a refresh unwinds before publication.
struct LookTimestamp<'a> {
    at: &'a mut Option<Instant>,
    published: bool,
}

impl<'a> LookTimestamp<'a> {
    fn new(at: &'a mut Option<Instant>) -> Self {
        Self { at, published: false }
    }

    fn publish(mut self, at: Instant) {
        *self.at = Some(at);
        self.published = true;
    }
}

impl Drop for LookTimestamp<'_> {
    fn drop(&mut self) {
        if !self.published {
            *self.at = None;
        }
    }
}

/// Publishes both figures and heap bytes together; an unwind invalidates the old timestamp.
fn refresh_look(
    look: &mut Look,
    frame: u64,
    revision: &AtomicU64,
    refresh: impl FnOnce() -> (Option<Figures>, u64),
) {
    write_revision(revision, || {
        let timestamp = LookTimestamp::new(&mut look.at);
        let (figures, heaps) = refresh();
        look.figures = figures;
        look.heaps = heaps;
        look.frame = frame;
        timestamp.publish(Instant::now());
    });
}

fn look_is_held(look: &Look, frame: u64) -> bool {
    look.at.is_some_and(|at| look.frame == frame && at.elapsed() < HELD)
}

thread_local! {
    static LOCAL_LOOK: Cell<Option<LocalLook>> = const { Cell::new(None) };
}

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none.
fn look() -> (Option<Figures>, u64) {
    let frame = crate::frame::current();
    let now = Instant::now();

    // Most texture allocations on a worker happen in the same frame. Keep
    // the common cache hit thread-local so they do not contend on LOOK.
    if let Ok(Some(local)) = LOCAL_LOOK.try_with(Cell::get) {
        let revision = LOOK_REVISION.load(Acquire);
        if local.valid(frame, revision, now) && LOOK_REVISION.load(Acquire) == revision {
            return (local.figures, local.heaps);
        }
    }

    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if look_is_held(&l, frame) {
        let snapshot = LocalLook {
            frame: l.frame,
            at: l.at.expect("checked above"),
            revision: LOOK_REVISION.load(Acquire),
            figures: l.figures,
            heaps: l.heaps,
        };
        LOCAL_LOOK.with(|cache| cache.set(Some(snapshot)));
        return (l.figures, l.heaps);
    }

    // The mutex hides the old timestamp while reads run. The guard invalidates
    // it on unwind; both values are published together after successful reads.
    refresh_look(&mut l, frame, &LOOK_REVISION, || {
        let asked = ASKED.load(Relaxed);
        let figures = crate::host::host()
            .and_then(|h| h.video_memory())
            .map(|[system, used, ..]| Figures {
                budget: if asked == 0 { system } else { system.min(asked) },
                system,
                used,
            });
        let heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
        PLACED_SINCE.store(0, Relaxed);
        (figures, heaps)
    });
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    let snapshot = LocalLook {
        frame: l.frame,
        at: l.at.expect("just set above"),
        revision: LOOK_REVISION.load(Acquire),
        figures: l.figures,
        heaps: l.heaps,
    };
    LOCAL_LOOK.with(|cache| cache.set(Some(snapshot)));
    (l.figures, l.heaps)
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Whether the card's budget is below [`SHARE_UNDER`] (e.g. an 8 GB GPU).
pub(crate) fn is_small_card() -> bool {
    figures().is_some_and(|f| f.budget < SHARE_UNDER)
}

/// Pool sharing and buffer placement have different break-even points.
/// On a 12 GB card use the room from sharing for buffers read by shaders
/// only when requested. A constrained budget or FG retains the old cap.
fn placement_limit(f: Figures, extra: bool, generation: bool) -> u64 {
    let pct = if f.budget >= SHARE_UNDER {
        80
    } else if generation {
        45
    } else if extra && f.budget >= 9 << 30 {
        return (f.budget / 100 * 80).min(f.target().saturating_sub(f.reserve()));
    } else {
        55
    };
    f.budget / 100 * pct
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`, `Pool::Bind`).
/// With no figures, it may. What was allowed since the frame's look is
/// counted atomically with the use.
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    static EXTRA: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        larp_core::switch::on("LARP_CARD_BUFFER_HEADROOM")
            && !crate::host::on_wine()
            && crate::host::host().is_some_and(|h| h.is_discrete_nvidia())
    });
    let extra = *EXTRA && share_pool();
    let limit = placement_limit(f, extra, f.budget < SHARE_UNDER && crate::dlssfg::asked_count() > 0);
    PLACED_SINCE
        .fetch_update(Relaxed, Relaxed, |placed| {
            let next = placed.saturating_add(bytes);
            (f.used.saturating_add(next) <= limit).then_some(next)
        })
        .is_ok()
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): 12 GB cards (OS budget ~10.3-11.0 GiB) running Series X
/// mode spill ~1 GB to shared system RAM without alias-pool sharing; sharing
/// saves 1.0-1.3 GiB VRAM with zero performance cost.
const SHARE_UNDER: u64 = 14 << 30;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} of {} MB, {} MB in heaps of one texture",
            mb(crate::texheap::block_bytes()),
            mb(all.saturating_sub(pooled))
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_keeps_reserves_and_obeys_effective_budget() {
        let fig = |budget| Figures { budget, system: 16 << 30, used: 0 };
        for gib in [8u64, 9, 10, 11, 13, 14, 16] {
            let f = fig(gib << 30);
            let limit = |pct| f.budget / 100 * pct;
            assert_eq!(placement_limit(f, true, true), limit(if gib < 14 { 45 } else { 80 }));
            assert_eq!(placement_limit(f, false, false), limit(if gib < 14 { 55 } else { 80 }));
            assert_eq!(placement_limit(f, true, false), limit(if gib < 9 { 55 } else { 80 }));
            assert!(placement_limit(f, true, false) + f.reserve() <= f.target());
        }
    }

    #[test]
    fn local_look_snapshot_requires_same_frame_revision_and_fresh_timestamp() {
        let at = Instant::now();
        let snapshot = LocalLook {
            frame: 17,
            at,
            revision: 8,
            figures: None,
            heaps: 4096,
        };

        assert!(snapshot.valid(17, 8, at + HELD - Duration::from_nanos(1)));
        assert!(!snapshot.valid(18, 8, at));
        assert!(!snapshot.valid(17, 10, at));
        assert!(!snapshot.valid(17, 9, at));
        assert!(!snapshot.valid(17, 8, at + HELD));
    }

    #[test]
    fn revision_write_restores_even_parity_after_unwind_and_allows_refresh() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let revision = AtomicU64::new(0);
        let at = Instant::now();
        let old = LocalLook {
            frame: 17,
            at,
            revision: 0,
            figures: None,
            heaps: 0,
        };

        let mut values = (None, 0);
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            write_revision(&revision, || {
                values = (None, 2048);
                panic!("injected snapshot refresh failure");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(
            values.1, 2048,
            "the injected refresh reached its partial-write point"
        );

        let after_unwind = revision.load(Acquire);
        assert_eq!(
            after_unwind & 1,
            0,
            "an unwound writer must close its revision"
        );
        assert!(
            !old.valid(17, after_unwind, at),
            "the pre-panic snapshot must be invalidated"
        );

        // A subsequent refresh must publish a new, usable local snapshot.
        let (figures, heaps) = write_revision(&revision, || {
            values = (None, 4096);
            values
        });
        assert_eq!(values.1, 4096);
        let refreshed = LocalLook {
            frame: 18,
            at: Instant::now(),
            revision: revision.load(Acquire),
            figures,
            heaps,
        };
        assert!(refreshed.valid(18, revision.load(Acquire), Instant::now()));
        LOCAL_LOOK.with(|cache| cache.set(Some(refreshed)));
        assert!(LOCAL_LOOK.try_with(Cell::get).unwrap().is_some_and(|look| {
            look.valid(18, revision.load(Acquire), Instant::now()) && look.heaps == 4096
        }));
    }

    #[test]
    fn failed_shared_refresh_invalidates_held_timestamp_and_retries_before_reuse() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let revision = AtomicU64::new(0);
        let old_figures = Figures {
            budget: 8192,
            system: 8192,
            used: 1024,
        };
        let mut look = Look {
            frame: 7,
            at: Some(Instant::now()),
            figures: Some(old_figures),
            heaps: 512,
        };
        assert!(look_is_held(&look, 7), "the old same-frame snapshot starts reusable");

        let mut computed_figures = false;
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            refresh_look(&mut look, 7, &revision, || {
                let figures = Some(Figures {
                    budget: 4096,
                    system: 4096,
                    used: 2048,
                });
                computed_figures = figures.is_some_and(|f| f.used == 2048);
                panic!("injected heap snapshot failure");
            });
        }));
        assert!(panicked.is_err());
        assert!(computed_figures, "the first read completed before the injected panic");
        assert_eq!(revision.load(Acquire) & 1, 0, "unwind must close the revision");
        assert!(
            look.at.is_none(),
            "a failed refresh must invalidate the old held timestamp"
        );
        assert_eq!(
            look.figures.unwrap().used,
            1024,
            "computed figures must not be partially published"
        );
        assert_eq!(
            look.heaps,
            512,
            "the old heap count must remain until a complete refresh"
        );
        assert!(!look_is_held(&look, 7), "the next lookup must not reuse the old snapshot");

        let mut reads = 0;
        if !look_is_held(&look, 7) {
            refresh_look(&mut look, 7, &revision, || {
                reads += 1;
                let figures = Some(Figures {
                    budget: 4096,
                    system: 4096,
                    used: 2048,
                });
                reads += 1;
                let heaps = 4096;
                (figures, heaps)
            });
        }
        assert_eq!(reads, 2, "the retry must repeat both fallible reads");
        assert!(look_is_held(&look, 7));
        assert_eq!(look.figures.unwrap().used, 2048);
        assert_eq!(look.heaps, 4096);
    }
}
