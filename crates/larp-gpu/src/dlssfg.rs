//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, or AMD's FSR frame
//! generation ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one to five: 2x to 6x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to five, FSR one); off until
//! asked. Unless one is named, DLSS generates where NGX offers frame
//! generation, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! DittoSR's generator ([`Generator::Ditto`]) is the FSR path
//! ([`crate::fsrfg`]) on DittoSR's runtime ([`crate::ffx::Library::Ditto`]),
//! one frame to each of the title's. It is named, never the default.
//!
//! DLSS's feature is NGX's frame generation, made and evaluated through the
//! same core the upscaler uses ([`crate::dlss`]); nothing of NVIDIA's is
//! linked. FSR's context is made and driven through AMD's runtime
//! ([`crate::ffx`]). Both write into the same pictures of ours, and need
//! the same three things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! At a present the frames between the last picture and this one are
//! generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! The title's present call never waits for any of it.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - on: the presenting side ([`Presenting`]) is made there and the pacer
//!   started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the feature is
//!   made at the first frame with inputs;
//! - off: what waits of the last frame is caught up with, our lists are
//!   waited for, and the presenting side, the feature, our pictures and
//!   input copies are released; the title's presents go the plain way, as
//!   in a run that never had frame generation;
//! - from one count to another: the feature stays, since the count is
//!   given to it with each evaluation (`DLSSG.MultiFrameCount`), not at its
//!   making; our pictures are made again for the new count and its next
//!   evaluation starts anew;
//! - from one generator to the other: the other's feature is made at the
//!   next frame with inputs, and the one before goes once the lists that
//!   named it have run; the generation starts anew.
//!
//! A generator given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why; unless one is named, the other generates if it
//! can. A feature a generator refuses to make is not asked of it again
//! for the same picture, render size and flags; it steps aside meanwhile,
//! and the other does not take over.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_QUEUE_DESC, D3D12_COMMAND_QUEUE_FLAG_NONE, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_FENCE_FLAG_NONE, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, D3D12_TEX2D_UAV,
    D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12CommandAllocator, ID3D12CommandQueue,
    ID3D12DescriptorHeap, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

use crate::dlss::{Map, Params, init_result_text, result_text, succeeded};
use crate::host::{Host, HostList, transition};
use crate::object::This;

/// `NVSDK_NGX_Feature_FrameGeneration`.
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;

/// The most frames generated to one of the title's (a 6x rate).
const MOST_GENERATED: u32 = 5;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the kept frame and the generated ones) are in
/// between the lists that use them: the two they are shown from, a copy
/// where a picture has the window's size and nothing lies over it, a draw
/// where not.
const PICTURE_REST: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through NGX.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
    /// The layer's own, from the title's motion vectors ([`crate::mvfg`]).
    Mvfg,
    /// DittoSR's, through its runtime, on the same path as AMD's.
    Ditto,
    /// XeSS-FG CUDA (`dlssg_for_sm86` / `xess-cuda`) through Streamline.
    Xess,
}

impl Generator {
    const ALL: [Generator; 5] = [
        Generator::Dlss,
        Generator::Fsr,
        Generator::Mvfg,
        Generator::Ditto,
        Generator::Xess,
    ];

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
            Generator::Mvfg => "MVFG",
            Generator::Ditto => "DittoSR",
            Generator::Xess => "xess-cuda",
        }
    }

    /// What the card's time in its generation goes under
    /// (`crate::cardzones`).
    fn card_name(self) -> &'static str {
        match self {
            Generator::Dlss => "layer: DLSS frame generation",
            Generator::Fsr => "layer: FSR frame generation",
            Generator::Mvfg => "layer: MVFG frame generation",
            Generator::Ditto => "layer: DittoSR frame generation",
            Generator::Xess => "layer: xess-cuda frame generation",
        }
    }

    /// The FidelityFX runtime of a generator on the FSR path.
    fn library(self) -> crate::ffx::Library {
        match self {
            Generator::Ditto => crate::ffx::Library::Ditto,
            _ => crate::ffx::Library::Amd,
        }
    }
}

/// The count last given to [`ask`].
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 3 MVFG,
/// 4 DittoSR, 5 xess-cuda, 0 the default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// [`prepare`]'s findings by generator: the raw hardware/driver most frames
/// each generates to one of the title's, or why it is not there.
/// (`crate::mfg::effective_max_generated` is applied dynamically so late
/// `nvngx_dlssg.dll` loads on Ada/Blackwell are never frozen at 2x.)
static OFFERED: [OnceLock<Result<u32, String>>; 5] = [const { OnceLock::new() }; 5];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; 5] = [const { OnceLock::new() }; 5];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// Why `generator` has no answer of [`prepare`]'s: the layer does not answer
/// the title's upscaler. Where that is because the generator's own runtime
/// is not there (no `fsr\` or `dlss\` folder, as with an UPDATE package
/// extracted alone), that is what is said: it is what the user can mend.
fn not_prepared(generator: Generator) -> String {
    if generator == Generator::Xess {
        return crate::xefg::cuda::status_reason()
            .map_or_else(
                || "restart after selecting xess-cuda to load xess-cuda".to_owned(),
                str::to_owned,
            );
    }
    let upscaler = match generator {
        Generator::Dlss => Some(crate::dlss::DLSS),
        Generator::Fsr => Some(crate::dlss::FSR),
        Generator::Ditto => Some(crate::dlss::DITTO),
        Generator::Mvfg | Generator::Xess => None,
    };
    no_upscaler(upscaler.and_then(crate::dlss::why_missing))
}

/// [`not_prepared`]'s words, by why the generator's runtime is not there.
fn no_upscaler(runtime: Option<&str>) -> String {
    match runtime {
        Some(why) => format!("its runtime is not there ({why}), so the layer does not answer the title's upscaler"),
        None => NO_UPSCALER.to_owned(),
    }
}

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none() && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    let raw = OFFERED[generator.index()].get().cloned().unwrap_or_else(|| Err(not_prepared(generator)))?;
    Ok(match generator {
        Generator::Dlss => crate::mfg::effective_max_generated(raw).clamp(1, MOST_GENERATED),
        _ => raw,
    })
}

/// The generator explicitly selected by `ask_generator`, or `None` when left at `default`.
pub(crate) fn selected_generator() -> Option<Generator> {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Some(Generator::Dlss),
        2 => Some(Generator::Fsr),
        3 => Some(Generator::Mvfg),
        4 => Some(Generator::Ditto),
        5 => Some(Generator::Xess),
        _ => None,
    }
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    selected_generator().unwrap_or_else(|| {
        if !can(Generator::Dlss) && can(Generator::Fsr) {
            Generator::Fsr
        } else {
            Generator::Dlss
        }
    })
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, an old driver, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
pub fn ask(count: u32) -> u32 {
    ASKED.store(count.min(MOST_GENERATED), Relaxed);
    wanted().1
}

/// Asks for a generator (1 DLSS, 2 FSR, 3 MVFG, 4 DittoSR, 5 xess-cuda; `None`: the
/// default, DLSS where it can generate, else FSR), from any thread at any
/// time; taken at the title's next present.
pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1..=5)) => n,
            _ => 0,
        },
        Relaxed,
    );
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    let asked = asked();
    if asked == 0 {
        if selected_generator() == Some(Generator::Xess) {
            return if crate::xefg::cuda::active() {
                "xess-cuda ready (turn on Frame generation to enable).".to_owned()
            } else {
                crate::xefg::cuda::status_reason().map_or_else(
                    || "xess-cuda: restart after selecting xess-cuda (and turn on Frame generation).".to_owned(),
                    |why| format!("xess-cuda unavailable: {why}."),
                )
            };
        }
        return String::new();
    }
    if let Some(said) = crate::slfg::status() {
        return said;
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return larp_core::i18n::format("status.not_there", &[&why]),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return larp_core::i18n::text("status.fg_needs_upscaler").to_owned();
    }
    let count = asked.min(most);
    let mut said = if (running(), generated_each()) != (Some(generator), count) {
        larp_core::i18n::format("status.fg_next_present", &[&generator.name()])
    } else {
        match generator {
            Generator::Dlss => larp_core::i18n::format("status.fg_dlss_active", &[&count, &(count + 1)]),
            Generator::Fsr => larp_core::i18n::format("status.fg_fsr_active", &[&count, &(count + 1), &fsr_version()]),
            Generator::Mvfg => larp_core::i18n::format("status.fg_mvfg_active", &[&count, &(count + 1)]),
            Generator::Ditto => larp_core::i18n::format("status.fg_ditto_active", &[&count, &(count + 1)]),
            Generator::Xess => format!("xess-cuda generates {count} to each frame ({}x).", count + 1),
        }
    };
    if asked > most {
        said.push(' ');
        said.push_str(&larp_core::i18n::format("status.fg_most", &[&(most + 1)]));
    }
    if generator == Generator::Dlss
        && let Some(note) = crate::mfg::status_note()
    {
        said.push(' ');
        said.push_str(&note);
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// What was asked for.
fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
fn wanted() -> (Generator, u32) {
    let generator = chosen();
    match offered_by(generator) {
        Ok(most) if can(generator) => (generator, asked().min(most)),
        _ => (generator, 0),
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off), and the generator (its index and one; 0: off); changed only by
/// [`switch`], under the lock of [`PRESENTING`], which holds a presenting
/// side exactly while they are not 0.
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off).
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::ALL.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// Reads the title's current camera from the viewport hook, if installed.
pub(crate) fn current_camera() -> Option<Camera> {
    CAMERA_SOURCE.get().and_then(|read| read())
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: NGX, once [`crate::dlss::prepare`] made it ready, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::ALL {
        let _ = OFFERED[generator.index()].get_or_init(|| match generator {
            Generator::Dlss => available_dlss(),
            Generator::Fsr => available_fsr(),
            Generator::Mvfg => available_mvfg(),
            Generator::Ditto => available_ditto(),
            Generator::Xess => available_xess(),
        });
        let found = offered_by(generator);
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss | Generator::Mvfg | Generator::Ditto | Generator::Xess => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(why) => format!("frame generation by {name} not there: {why}"),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames NGX's feature generates to one of the title's, or why
/// it is not there.
fn available_dlss() -> Result<u32, String> {
    let ngx = crate::dlss::ngx().ok_or("NGX is not ready (DLSS's line says why)")?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let _held = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    let result = unsafe { (ngx.capability)(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!(
            "NGX gave no capability parameters ({})",
            result_text(result)
        ));
    }
    let map = Map { params: caps, layout: ngx.layout };
    let available = map.get_i32(c"FrameGeneration.Available");
    let old_driver = map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let driver = (map.get_u32(c"FrameGeneration.MinDriverVersionMajor"), map.get_u32(c"FrameGeneration.MinDriverVersionMinor"));
    let most = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: a map from the capability call, which the caller destroys.
    unsafe { (ngx.destroy)(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err(format!("frame generation needs a newer driver (at least {:?}.{:?})", driver.0, driver.1));
    }
    if available != Some(1) {
        return Err(format!(
            "frame generation is not available (FrameGeneration.Available {available:?}, FeatureInitResult \
             {}; the model nvngx_dlssg.dll is looked for in {})",
            init_result_text(init_result),
            models_place(crate::dlss::model_folder().is_some())
        ));
    }
    if let Some(note) = count_note(most, crate::dlss::model_folder().is_some(), dlssg_version) {
        tracing::info!("{note}");
    }
    crate::mfg::try_unlock_loaded_providers();
    Ok(most.unwrap_or(1).clamp(1, MOST_GENERATED))
}

/// Where NGX looks for the model `nvngx_dlssg.dll`, as a message says it:
/// `folder_named` is whether `LARP_DLSS_PATH` names a model folder
/// (`crate::dlss::model_folder`); without one NGX has the program's own.
fn models_place(folder_named: bool) -> &'static str {
    let named = folder_named;
    if named {
        "the model folder LARP_DLSS_PATH"
    } else {
        "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
    }
}

/// What is said where NGX reports no maximum of generated frames and 1 is
/// taken: `most` is its `DLSSG.MultiFrameCountMax`, none where it has none.
/// Nothing where it reports one. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for a note.
fn count_note(
    most: Option<u32>,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    most.is_none().then(|| {
        format!(
            "frame generation by DLSS: NGX reports no maximum number of generated frames \
             (DLSSG.MultiFrameCountMax), so at most 1 is generated to each frame of the title (2x)\n  3x and 4x may \
             need a newer nvngx_dlssg.dll in {}; {}",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

/// The file version of a program file (a DLL), as its version resource
/// holds it: major, minor, build and revision. Read from the resource's
/// `VS_FIXEDFILEINFO`, found by its signature with the structure version
/// 1.0 behind it (`verrsrc.h`); the signature alone is also in the code of
/// a file that reads version resources itself.
fn file_version(file: &[u8]) -> Option<[u16; 4]> {
    // The signature, then the structure's version where the whole is sought.
    let start = [0xFEEF_04BD_u32.to_le_bytes(), 0x0001_0000_u32.to_le_bytes()].concat();
    let at = file.windows(start.len()).position(|w| w == start)?;
    let u32_at = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (most, least) = (u32_at(at + 8)?, u32_at(at + 12)?);
    Some([
        (most >> 16) as u16,
        most as u16,
        (least >> 16) as u16,
        least as u16,
    ])
}

/// What a message says of the version of DLSS frame generation's model,
/// `nvngx_dlssg.dll`: `loaded` is the version of the file the process has
/// loaded by that name, `in_folder` that of the file in the model folder.
/// NGX may load a model from elsewhere (one it downloaded, under a name of
/// its own), so only a loaded file's version is said to be the one in use.
fn dlssg_version_said(loaded: Option<[u16; 4]>, in_folder: Option<[u16; 4]>) -> String {
    let dotted = |v: [u16; 4]| format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]);
    match (loaded, in_folder) {
        (Some(version), _) => format!("the nvngx_dlssg.dll loaded is version {}", dotted(version)),
        (None, Some(version)) => format!(
            "the nvngx_dlssg.dll in the model folder is version {}; NGX may have loaded another",
            dotted(version)
        ),
        (None, None) => {
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known".to_owned()
        }
    }
}

/// [`dlssg_version_said`] of this process and its model folder; the
/// folder's file is read only where none is loaded.
fn dlssg_version() -> String {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const FILE: &str = "nvngx_dlssg.dll";
    let loaded = || {
        let name: Vec<u16> = FILE.encode_utf16().chain(Some(0)).collect();
        // SAFETY: a terminated name.
        let module = unsafe { GetModuleHandleW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        let mut path = [0u16; 1024];
        // SAFETY: a module's handle and a buffer of the length given.
        let length =
            unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
        // The whole buffer: a path cut short.
        let path = path
            .get(..length)
            .filter(|p| !p.is_empty() && p.len() < 1024)?;
        file_version(&std::fs::read(std::ffi::OsString::from_wide(path)).ok()?)
    };
    let in_folder = || {
        let folder = crate::dlss::model_folder()?;
        file_version(&std::fs::read(std::path::Path::new(&folder).join(FILE)).ok()?)
    };
    let loaded = loaded();
    let in_folder = if loaded.is_none() { in_folder() } else { None };
    dlssg_version_said(loaded, in_folder)
}

#[cfg(test)]
mod dlssg_version_tests {
    use super::{NO_UPSCALER, count_note, dlssg_version, dlssg_version_said, file_version, models_place, no_upscaler};

    /// A `VS_FIXEDFILEINFO` up to its file version.
    fn fixed(structure: u32, version: [u16; 4]) -> Vec<u8> {
        let [major, minor, build, revision] = version.map(u32::from);
        [
            0xFEEF_04BD,
            structure,
            (major << 16) | minor,
            (build << 16) | revision,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    /// #4191: with no `fsr\` folder the menu said only that the layer does
    /// not answer the title's upscaler, not that the runtime is missing.
    #[test]
    fn a_generator_not_prepared_says_why_its_runtime_is_not_there() {
        let said = no_upscaler(Some("no fsr/amd_fidelityfx_loader_dx12.dll"));
        assert!(said.starts_with("its runtime is not there (no fsr/amd_fidelityfx_loader_dx12.dll)"), "{said}");
        assert_eq!(no_upscaler(None), NO_UPSCALER);
    }

    #[test]
    fn a_file_version_is_read_from_the_version_resource() {
        let mut file = vec![0x4D, 0x5A, 0x90, 0x00, 0x03];
        file.extend(fixed(0x0001_0000, [310, 2, 1, 0]));
        file.extend([0u8; 16]);
        assert_eq!(file_version(&file), Some([310, 2, 1, 0]));
    }

    /// The driver's `nvngx_dlssg.dll` 310.2.1 has the signature three times
    /// in its code before its resource, each with other bytes behind it.
    #[test]
    fn the_signature_in_code_before_the_resource_is_passed_over() {
        let mut file = fixed(0x00D8_850F, [442, 0, 18432, 0]);
        file.extend([0xCC; 3]);
        file.extend(fixed(0x0001_0000, [310, 9, 16, 0]));
        assert_eq!(file_version(&file), Some([310, 9, 16, 0]));
    }

    #[test]
    fn a_file_without_a_version_resource_has_no_version() {
        assert_eq!(file_version(b"MZ, and nothing of a version"), None);
        assert_eq!(file_version(&fixed(0x00D8_850F, [442, 0, 18432, 0])), None);
        // The resource cut short of its version.
        assert_eq!(
            file_version(&fixed(0x0001_0000, [310, 2, 1, 0])[..12]),
            None
        );
        assert_eq!(file_version(&[]), None);
    }

    #[test]
    fn the_loaded_file_is_the_one_whose_version_is_said_to_be_in_use() {
        let said = dlssg_version_said(Some([310, 2, 1, 0]), Some([310, 9, 16, 0]));
        assert_eq!(said, "the nvngx_dlssg.dll loaded is version 310.2.1.0");
    }

    #[test]
    fn the_folders_file_is_not_said_to_be_the_one_in_use() {
        let said = dlssg_version_said(None, Some([310, 9, 16, 0]));
        assert_eq!(
            said,
            "the nvngx_dlssg.dll in the model folder is version 310.9.16.0; NGX may have loaded another"
        );
    }

    #[test]
    fn no_file_found_is_said_so() {
        let said = dlssg_version_said(None, None);
        assert_eq!(
            said,
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known"
        );
    }

    /// Whatever this process and its environment have, one of the three is said.
    #[test]
    fn something_is_said_of_this_process() {
        let said = dlssg_version();
        assert!(said.contains("nvngx_dlssg.dll"), "{said}");
    }

    #[test]
    fn a_missing_most_count_is_noted_with_the_models_version() {
        let note = count_note(None, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("a note");
        assert!(
            note.contains("at most 1 is generated to each frame of the title (2x)"),
            "{note}"
        );
        assert!(note.starts_with("frame generation by DLSS: "), "{note}");
        assert!(note.contains("DLSSG.MultiFrameCountMax"), "{note}");
        assert!(
            note.contains("3x and 4x may need a newer nvngx_dlssg.dll"),
            "{note}"
        );
        assert!(
            note.ends_with(
                "in the model folder LARP_DLSS_PATH; the nvngx_dlssg.dll loaded is version 310.2.1.0"
            ),
            "{note}"
        );
    }

    #[test]
    fn without_a_model_folder_the_note_names_the_programs_own() {
        let note =
            count_note(None, false, || "its version is not known".to_owned()).expect("a note");
        assert!(
            note.ends_with(
                "nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder; its version is not known"
            ),
            "{note}"
        );
        assert!(!note.contains("the model folder LARP_DLSS_PATH"), "{note}");
    }

    #[test]
    fn the_models_place_is_the_folder_named_or_the_programs_own() {
        assert_eq!(models_place(true), "the model folder LARP_DLSS_PATH");
        assert_eq!(
            models_place(false),
            "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
        );
    }

    #[test]
    fn a_most_count_ngx_reports_is_not_noted_and_no_file_is_read() {
        for most in [1, 3] {
            assert_eq!(
                count_note(Some(most), true, || panic!("the version was asked for")),
                None
            );
            assert_eq!(
                count_note(Some(most), false, || panic!("the version was asked for")),
                None
            );
        }
    }
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
/// The layer's own generator needs only the frame's inputs, which come with the title's upscaler dispatch.
fn available_mvfg() -> Result<u32, String> {
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(crate::mvfg::MOST)
}

fn available_fsr() -> Result<u32, String> {
    let amd = crate::ffx::Library::Amd;
    crate::ffx::prepare(amd).map_err(|why| format!("AMD's FidelityFX runtime is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let versions: Vec<String> =
        crate::ffx::versions(amd, crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err("AMD's FidelityFX runtime offers no frame generation on this card".to_owned());
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// The most frames DittoSR generates to one of the title's, or why it is
/// not there: its runtime. It lists no frame generation versions; whether
/// it makes a context (its ini's `frame_gen=1`) is found when one is made.
fn available_ditto() -> Result<u32, String> {
    crate::ffx::prepare(crate::ffx::Library::Ditto).map_err(|why| format!("DittoSR is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(FSR_MOST)
}

/// The most frames `xess-cuda` generates through Streamline,
/// or why it is not active in this run.
fn available_xess() -> Result<u32, String> {
    if !crate::xefg::cuda::active() {
        return Err(
            crate::xefg::cuda::status_reason().map_or_else(
                || "restart after selecting xess-cuda to load xess-cuda".to_owned(),
                str::to_owned,
            ),
        );
    }
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    if !crate::slfg::live() {
        return Err(
            crate::slfg::status().unwrap_or_else(|| "Streamline did not start for xess-cuda".to_owned()),
        );
    }
    Ok(3)
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    made_for: [(u64, u32, i32); 2],
}

/// A frame's inputs, from its dispatch to its present.
pub(crate) struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
}

/// Ring pool of input copies so pipelined frames (async `late()` and Streamline's
/// 4-frame ring) never overwrite depth/motion vectors while an earlier FG evaluation
/// is still reading them on the GPU.
const COPY_RING: usize = 4;

struct CopyPool {
    slots: Vec<Arc<InputCopies>>,
    next: usize,
}

static COPIES: Mutex<CopyPool> = Mutex::new(CopyPool { slots: Vec::new(), next: 0 });

/// Inputs by the title list their dispatch was recorded into, until that
/// list is submitted; and whether there are any.
static PENDING: Mutex<Vec<(usize, Inputs)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

/// The inputs of the dispatch last submitted, until a present takes them.
static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
static FEATURES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| {
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t);
            crate::residency::set_resource(&host.device, t, crate::residency::Priority::Critical);
        }),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title: picks an idle
/// slot from the ring pool (`strong_count == 1`), allocating up to [`COPY_RING`]
/// slots so in-flight frames never race on the same depth/motion-vector textures.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let key = [depth_key, vectors_key];
    let mut pool = held(&COPIES);
    pool.slots.retain(|c| c.made_for == key);
    let len = pool.slots.len();
    if len > 0 {
        // Prefer a slot held only by the pool (no command list, pending/submitted
        // frame, or Streamline ring references it).
        let start = pool.next % len;
        for step in 0..len {
            let idx = (start + step) % len;
            if Arc::strong_count(&pool.slots[idx]) == 1 {
                pool.next = (idx + 1) % len;
                return Some(pool.slots[idx].clone());
            }
        }
        if len >= COPY_RING {
            let idx = pool.next % len;
            pool.next = (idx + 1) % len;
            return Some(pool.slots[idx].clone());
        }
    }
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = Arc::new(InputCopies {
        depth: texture(&like(depth_desc), INPUT_REST)?,
        vectors: texture(&like(vectors_desc), INPUT_REST)?,
        made_for: key,
    });
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        slot = pool.slots.len(),
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    pool.slots.push(made.clone());
    pool.next = pool.slots.len() % COPY_RING;
    Some(made)
}

/// What the card's time in [`dispatched`]'s copies goes under
/// (`crate::cardzones`).
pub(crate) const CARD_INPUTS: &str = "layer: frame generation's copies of depth and motion vectors";

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    // Streamline's frame generation (`crate::slfg`) tags the same copies.
    if generated_each() == 0 && !(crate::slfg::live() && asked() != 0) {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth), Some(vectors)) = (crate::resource::host_resource(d.depth), crate::resource::host_resource(d.vectors)) else {
        return;
    };
    let Some(copies) = input_copies(depth, vectors) else { return };
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    crate::list::uses(list, d.vectors, COPY_SOURCE);
    crate::cardzones::own(list, CARD_INPUTS);
    // SAFETY: an open host list; the title's two textures in the layouts
    // it hands them to its upscaler in, which shaders read and so a copy
    // may (`crate::barriers`); our two, which every list leaves in their
    // state of rest.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, depth);
        list.list.CopyResource(&copies.vectors, vectors);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
    };
    let key = title_list as usize;
    let mut pending = held(&PENDING);
    // A list may record another upscaler dispatch before it is submitted.
    pending.retain(|(k, _)| *k != key);
    if pending.len() >= 8 {
        pending.remove(0);
        UNSUBMITTED.fetch_add(1, Relaxed);
    }
    pending.push((key, inputs));
    PENDING_ANY.store(true, Relaxed);
}

fn take_pending<T>(pending: &mut Vec<(usize, T)>, list: usize) -> Option<T> {
    let index = pending.iter().position(|(key, _)| *key == list)?;
    Some(pending.remove(index).1)
}

/// The title discards this recording on list reset or destruction. Inputs
/// already moved to SUBMITTED still belong to the upcoming present.
pub(crate) fn discard_recording(list: This) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    let _ = take_pending(&mut pending, list as usize);
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

/// Removes any pending inputs recorded into `lists` (in order) without
/// publishing them into `SUBMITTED`, merging `reset` flags across multiple
/// dispatches in the same submission. Used by the async submission queue so
/// `title: submits` can hand inputs to `larp-queue` in strict FIFO order
/// without blocking behind an in-flight `QueueOp::Present`.
pub(crate) fn take_pending_inputs(lists: &[This]) -> Option<Inputs> {
    if !PENDING_ANY.load(Relaxed) {
        return None;
    }
    let mut pending = held(&PENDING);
    let mut taken: Option<Inputs> = None;
    for &list in lists {
        if let Some(mut inputs) = take_pending(&mut pending, list as usize) {
            inputs.reset |= taken.as_ref().is_some_and(|earlier| earlier.reset);
            taken = Some(inputs);
        }
    }
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
    taken
}

/// Publishes `inputs` into `SUBMITTED` (preserving any earlier unconsumed
/// `reset` flag). Runs on `larp-queue` (or the sync submit thread) in strict
/// submission-vs-present FIFO order.
pub(crate) fn publish_submitted(mut inputs: Inputs) {
    let mut submitted = held(&SUBMITTED);
    // A dispatch no present took: its reset still counts.
    inputs.reset |= submitted.as_ref().is_some_and(|earlier| earlier.reset);
    *submitted = Some(inputs);
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue and run by the next
/// present at the latest (`crate::queue::release_held`).
pub(crate) fn submitted(lists: &[This]) {
    if let Some(inputs) = take_pending_inputs(lists) {
        publish_submitted(inputs);
    }
}

#[cfg(test)]
#[test]
fn a_discarded_recording_has_no_inputs_when_its_list_is_reused() {
    let mut pending = vec![(1, "discarded recording"), (2, "another list")];
    assert_eq!(take_pending(&mut pending, 1), Some("discarded recording"));
    assert_eq!(take_pending(&mut pending, 1), None);
    assert_eq!(take_pending(&mut pending, 2), Some("another list"));
}

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
struct View {
    /// Camera space to the world, and back.
    to_world: M4,
    from_world: M4,
    /// Camera space to clip space without jitter, and back.
    to_clip: M4,
    from_clip: M4,
    near: f32,
    far: f32,
    /// Radians.
    fov: f32,
    aspect: f32,
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        View::of_dispatch(camera, inputs.planes, inputs.fov, inputs.depth_inverted)
    }

    /// [`View::of`], from what it reads of the dispatch: its two planes, its
    /// field of view in radians and whether its depth is inverted.
    fn of_dispatch(camera: &Camera, planes: [f32; 2], dispatch_fov: f32, depth_inverted: bool) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (f64::from(planes[0].min(planes[1])), f64::from(planes[0].max(planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(dispatch_fov))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// A list of ours and its allocator, our fence's value behind its last
/// run, and that run's marks for the card's time.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
    zones: crate::cardzones::OwnerLanded,
}

/// What the card's time goes under (`crate::cardzones`) in the list that
/// generates, before the generation; and in a list that shows a picture.
const CARD_KEPT: &str = "layer: frame generation's copies of the title's picture";
const CARD_SHOWN: &str = "layer: frame generation's pictures into the window";

/// Of lists whose last runs our fence was signalled `sent` behind (0: never
/// run), the places of those that have run by the fence's value `finished`,
/// in the order they ran.
fn ran_in_order(sent: impl Iterator<Item = u64>, finished: u64) -> Vec<usize> {
    let mut ran: Vec<(u64, usize)> = sent
        .enumerate()
        .filter(|&(_, sent)| sent != 0 && sent <= finished)
        .map(|(place, sent)| (sent, place))
        .collect();
    ran.sort_unstable();
    ran.into_iter().map(|(_, place)| place).collect()
}

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    made_for: (u32, u32, i32),
    /// Width, height and format of each of the title's planes over it.
    over_for: Vec<(u64, u32, i32)>,
}

/// What a generator's feature is made for: one is made again when any of
/// it changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    generator: Generator,
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]); 0 for DLSS.
    flags: u32,
}

/// A generator's feature: NGX's, or AMD's context.
struct Feature {
    of: Of,
    made_for: Made,
}

enum Of {
    Ngx(NgxFeature),
    Fsr(crate::fsrfg::Context),
    Mvfg(crate::mvfg::Context),
}

/// NGX's feature and the map it is evaluated with.
struct NgxFeature {
    handle: usize,
    params: usize,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run ([`Presenting::retire`], or waited
        // for when frame generation goes off: [`switch`]).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = %result_text(result), "DLSS frame generation: the feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Generated(usize),
    Kept,
}

/// A late pacer cannot display pictures at deadlines already passed.
/// Keep the newest one due, but never skip the title's own picture.
fn take_due(waiting: &mut VecDeque<(Instant, Shown)>, now: Instant) -> Option<(Shown, u64)> {
    let mut skipped = 0;
    while let Some(&(at, shown)) = waiting.front() {
        if at > now { break; }
        waiting.pop_front();
        if shown == Shown::Kept || waiting.front().is_none_or(|&(next, _)| next > now) {
            return Some((shown, skipped));
        }
        skipped += 1;
    }
    None
}

#[cfg(test)]
#[test]
fn late_pacer_skips_only_superseded_generated_pictures() {
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let batch = || VecDeque::from([(at(8), Shown::Generated(1)), (at(16), Shown::Generated(2)), (at(24), Shown::Kept)]);
    let mut q = batch();
    assert!(take_due(&mut q, at(7)).is_none());
    for (ms, want) in [(8, Shown::Generated(1)), (16, Shown::Generated(2)), (24, Shown::Kept)] {
        assert!(take_due(&mut q, at(ms)) == Some((want, 0)));
    }
    let mut q = batch();
    assert!(take_due(&mut q, at(17)) == Some((Shown::Generated(2), 1)));
    assert!(take_due(&mut q, at(24)) == Some((Shown::Kept, 0)));
    let mut q = batch();
    assert!(take_due(&mut q, at(40)) == Some((Shown::Kept, 2)));
    assert!(q.is_empty());
}

/// One generated title frame waiting to be shown by [`pacer`] on the present
/// queue. Holding `Arc<Pictures>` keeps its textures alive and prevents
/// [`Presenting::pictures_for`] from reusing the slot until both generation on
/// `GRAPHICS` and all `show()` copies on `present_queue` have finished.
struct PendingFrame {
    pictures: Arc<Pictures>,
    window: ([u32; 2], DXGI_FORMAT),
    /// `gen_fence` value signalled on `queues[GRAPHICS]` behind FG evaluation.
    gen_value: u64,
    /// Number of generated pictures in `pictures.generated` (1 for 2x, etc.).
    each: u32,
    /// False until `gen_fence >= gen_value` and `Generated(0)` has been shown.
    started: bool,
    /// Remaining pictures (`Generated(1..each)` then `Kept`) with target times.
    waiting: VecDeque<(Instant, Shown)>,
}

/// Dedicated async command queue mode for FG evaluation (`LARP_FG_ASYNC_GEN`).
/// Decouples frame-generation compute/OFA/Tensor evaluation from `queues[GRAPHICS]`
/// so the GPU can overlap Frame N's FG evaluation with Frame N+1's rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncGenMode {
    Off,
    Direct,
    Compute,
}

fn parse_async_gen(value: Option<&str>) -> AsyncGenMode {
    match value.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => AsyncGenMode::Off,
        Some("direct") => AsyncGenMode::Direct,
        Some("compute" | "1" | "on" | "true" | "yes") | None => AsyncGenMode::Compute,
        Some(_) => AsyncGenMode::Compute,
    }
}

fn async_gen_mode() -> AsyncGenMode {
    static MODE: OnceLock<AsyncGenMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_async_gen(std::env::var("LARP_FG_ASYNC_GEN").ok().as_deref()))
}

/// Free-threaded D3D12 fence + value pair published for lock-free title-thread
/// pacing. When async FG evaluation (`LARP_FG_ASYNC_GEN`) runs on its dedicated
/// compute/direct queue, this targets `ag.copy_fence` (signalled right when
/// `queues[GRAPHICS]` finishes copying Frame N-1) instead of `gen_fence`
/// (signalled ~4.5 ms later after FG finishes), waking the title CPU thread
/// ~4.5 ms earlier while keeping the exact same 1-frame-in-flight depth on
/// `queues[GRAPHICS]`.
#[derive(Clone)]
pub(crate) struct PaceTarget {
    fence: ID3D12Fence,
    value: u64,
}
// SAFETY: `ID3D12Fence` methods (`GetCompletedValue`, `SetEventOnCompletion`)
// are free-threaded per the D3D12 specification.
unsafe impl Send for PaceTarget {}
unsafe impl Sync for PaceTarget {}

/// Most recently submitted FG pacing target, published so the title's `Present`
/// thread can pace itself cleanly without blocking `larp-queue`.
static LAST_PACE_TARGET: Mutex<Option<PaceTarget>> = Mutex::new(None);

/// Returns the most recently submitted FG pacing target (`None` when FG is off).
pub(crate) fn last_pace_target() -> Option<PaceTarget> {
    held(&LAST_PACE_TARGET).clone()
}

/// Lock-free title-thread GPU pacing (`LARP_FG_LOW_LATENCY`, default depth `2`):
/// called on the title's `Present` thread right after enqueueing Frame N's
/// `Present` onto `larp-queue`. Waits cleanly without holding any locks until
/// `target.fence >= target.value`, keeping `larp-queue` 100% awake to feed
/// `queues[GRAPHICS]` while preventing the title from bursting 3+ frames ahead
/// into `p.frames` overflow stalls.
///
/// Default depth `2` (waiting on Frame N-2's `gen_fence`) allows 2 frames in
/// flight on `queues[GRAPHICS]`, matching RAGE's update+render CPU pipeline and
/// avoiding double-stalling alongside NVIDIA Reflex on heavy 10k+ draw scenes,
/// while still bounding `p.frames` to <= 2 pending frames. Set
/// `LARP_FG_LOW_LATENCY=1` for strict 1-frame-in-flight pacing on `copy_fence`,
/// or `LARP_FG_LOW_LATENCY=0` to disable pacing entirely.
pub(crate) fn wait_for_gen_pace(target: Option<PaceTarget>) {
    if fg_pace_depth() == 0 || generated_each() == 0 {
        return;
    }
    if let Some(PaceTarget { fence, value }) = target
        && value != 0
    {
        wait_gen_fence_event(&fence, value);
    }
}

/// Parses `LARP_FG_LOW_LATENCY` into an in-flight frame depth cap:
/// - `0` / `off` / `false` / `no`: disabled (0)
/// - `1` / `strict`: strict 1-frame-in-flight pacing on `copy_fence` / `gen_fence`
/// - `2` / `on` / `true` / `yes` / `auto` / unset: 2-frame-in-flight pacing (default)
fn parse_fg_pace_depth(value: Option<&str>) -> u64 {
    match value.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => 0,
        Some("1" | "strict") => 1,
        Some("2" | "on" | "true" | "yes" | "auto") | None => 2,
        Some(other) => other.parse::<u64>().ok().map(|d| d.min(2)).unwrap_or(2),
    }
}

/// Configured in-flight frame depth cap for FG pacing (`LARP_FG_LOW_LATENCY`).
fn fg_pace_depth() -> u64 {
    static DEPTH: OnceLock<u64> = OnceLock::new();
    *DEPTH.get_or_init(|| parse_fg_pace_depth(std::env::var("LARP_FG_LOW_LATENCY").ok().as_deref()))
}

/// Computes the target fence value published by Frame `N-1` (with `gen_value`)
/// so Frame `N`'s `Present` keeps at most `depth` frames in flight on GPU.
fn pace_target_for_depth(gen_value: u64, depth: u64) -> u64 {
    match depth {
        0 => 0,
        1 => gen_value,
        d => gen_value.saturating_sub(d - 1),
    }
}

/// Waits on `fence` to reach `target` using a thread-local auto-reset Win32 event
/// with zero locks held and a bounded 2 s safety timeout.
fn wait_gen_fence_event(fence: &ID3D12Fence, target: u64) {
    if target == 0 {
        return;
    }
    struct EventHandle(windows::Win32::Foundation::HANDLE);
    impl Drop for EventHandle {
        fn drop(&mut self) {
            if !self.0.is_invalid() {
                // SAFETY: valid event handle owned by this thread-local.
                unsafe {
                    let _ = windows::Win32::Foundation::CloseHandle(self.0);
                }
            }
        }
    }
    thread_local! {
        static PACE_EVENT: Option<EventHandle> = unsafe { CreateEventW(None, false, false, None) }.ok().map(EventHandle);
    }
    // SAFETY: reading fence completion value.
    let done = unsafe { fence.GetCompletedValue() };
    if done == u64::MAX || fence_reached(done, target) {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: low-latency GPU pace wait");
    let until = Instant::now() + Duration::from_secs(2);
    PACE_EVENT.with(|ev| {
        if let Some(EventHandle(handle)) = ev {
            // SAFETY: `fence` and `handle` are valid for the duration of the wait.
            let registered = unsafe { fence.SetEventOnCompletion(target, *handle) }.is_ok();
            if registered {
                loop {
                    let left = until.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return;
                    }
                    let ms = (left.as_millis() as u32).clamp(1, 200);
                    // SAFETY: valid event handle.
                    let _ = unsafe { WaitForSingleObject(*handle, ms) };
                    let now_done = unsafe { fence.GetCompletedValue() };
                    if now_done == u64::MAX || fence_reached(now_done, target) {
                        return;
                    }
                }
            }
        }
        while Instant::now() < until {
            let now_done = unsafe { fence.GetCompletedValue() };
            if now_done == u64::MAX || fence_reached(now_done, target) {
                return;
            }
            std::thread::sleep(Duration::from_micros(250));
        }
    });
}

/// Ring depth for per-frame UAV bar-clear descriptor slots (far exceeds max in-flight FG frames).
const BAR_CLEAR_RING: u32 = 8;

/// Descriptor heaps for clearing letterbox bars via `ClearUnorderedAccessViewFloat`
/// directly on an async `COMPUTE` command list without falling back to `queues[GRAPHICS]`.
#[derive(Clone)]
struct UavBarClear {
    cpu_heap: ID3D12DescriptorHeap,
    gpu_heap: ID3D12DescriptorHeap,
    stride: usize,
}

impl UavBarClear {
    fn new(host: &Host) -> Option<Self> {
        let count = BAR_CLEAR_RING * MOST_GENERATED;
        let cpu_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: count,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        let gpu_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..cpu_desc
        };
        // SAFETY: valid device and CBV_SRV_UAV heap descriptors.
        unsafe {
            let cpu_heap = host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&cpu_desc).ok()?;
            let gpu_heap = host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&gpu_desc).ok()?;
            let stride = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            Some(Self { cpu_heap, gpu_heap, stride })
        }
    }
}

struct AsyncGenQueue {
    queue: ID3D12CommandQueue,
    list_type: D3D12_COMMAND_LIST_TYPE,
    copy_fence: ID3D12Fence,
    copy_sent: u64,
    copy_lists: Vec<OwnList>,
    copy_retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    async_lists: Vec<OwnList>,
    uav_clear: Option<UavBarClear>,
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
struct Presenting {
    swap_chain: Option<IDXGISwapChain3>,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    /// Optional dedicated queue for overlapping FG evaluation with next-frame rendering.
    async_gen: Option<AsyncGenQueue>,
    /// True when the last generation submission ran on `async_gen.queue`.
    last_gen_async: bool,
    /// Signalled behind each FG generation list (on `async_gen.queue` or `queues[GRAPHICS]`).
    gen_fence: ID3D12Fence,
    gen_sent: u64,
    gen_lists: Vec<OwnList>,
    /// Resources referenced by FG generation lists until `gen_fence` passes.
    gen_retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// Signalled on `present_queue` (or `GRAPHICS` fallback) behind each `show()`.
    present_fence: ID3D12Fence,
    present_sent: u64,
    present_lists: Vec<OwnList>,
    /// Resources referenced by `show()` lists until `present_fence` passes.
    present_retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// Ring pool of `Pictures` slots. A slot is idle and reusable iff
    /// `Arc::strong_count == 1` after reclaiming completed fence entries.
    pictures_pool: Vec<Arc<Pictures>>,
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    /// Generated title frames awaiting presentation on `present_queue`.
    frames: VecDeque<PendingFrame>,
    /// The title's last CPU present instant (used for FSR `frame_ms`).
    last: Option<Instant>,
    /// Smoothed GPU-to-GPU title frame completion interval measured when
    /// `gen_fence` finishes each frame.
    gpu_interval: Duration,
    last_gpu_ready: Option<Instant>,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    /// The time between the title's last two presents (for FSR `frame_ms`).
    step: Duration,
    failures: u32,
}

// SAFETY: host objects that are free-threaded (a swap chain, fences, lists
// used by whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}
// SAFETY: two integers that name NGX objects, used under `crate::dlss::lock`.
unsafe impl Send for NgxFeature {}
// SAFETY: as above.
unsafe impl Sync for NgxFeature {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// Told when [`Presenting::frames`] gains or drains a frame.
static WAITING: Condvar = Condvar::new();

impl Presenting {
    fn new(host: &Host, swap_chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) -> Option<Presenting> {
        // SAFETY: plain object creation.
        let gen_fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        // SAFETY: plain object creation.
        let present_fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        let async_gen = match async_gen_mode() {
            AsyncGenMode::Off => None,
            mode => {
                let list_type = match mode {
                    AsyncGenMode::Compute => D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    AsyncGenMode::Direct => D3D12_COMMAND_LIST_TYPE_DIRECT,
                    AsyncGenMode::Off => unreachable!(),
                };
                let desc = D3D12_COMMAND_QUEUE_DESC {
                    Type: list_type,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                };
                // SAFETY: valid D3D12 device and queue/fence creation parameters.
                let made = unsafe {
                    host.device
                        .CreateCommandQueue::<ID3D12CommandQueue>(&desc)
                        .and_then(|queue| {
                            let copy_fence = host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)?;
                            let uav_clear = (list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE)
                                .then(|| UavBarClear::new(host))
                                .flatten();
                            Ok(AsyncGenQueue {
                                queue,
                                list_type,
                                copy_fence,
                                copy_sent: 0,
                                copy_lists: Vec::new(),
                                copy_retiring: Vec::new(),
                                async_lists: Vec::new(),
                                uav_clear,
                            })
                        })
                };
                match made {
                    Ok(ag) => {
                        tracing::info!(
                            mode = ?mode,
                            "frame generation: dedicated async evaluation queue ready (LARP_FG_ASYNC_GEN=0 disables)"
                        );
                        Some(ag)
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, mode = ?mode, "frame generation: async evaluation queue unavailable; using graphics queue");
                        None
                    }
                }
            }
        };
        *held(&LAST_PACE_TARGET) = None;
        Some(Presenting {
            swap_chain: Some(swap_chain.clone()),
            window,
            async_gen,
            last_gen_async: false,
            gen_fence,
            gen_sent: 0,
            gen_lists: Vec::new(),
            gen_retiring: Vec::new(),
            present_fence,
            present_sent: 0,
            present_lists: Vec::new(),
            present_retiring: Vec::new(),
            pictures_pool: Vec::new(),
            feature: None,
            refused: None,
            frames: VecDeque::new(),
            last: None,
            gpu_interval: Duration::from_micros(33_333),
            last_gpu_ready: None,
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            failures: 0,
        })
    }

    fn picture_rest(&self) -> D3D12_RESOURCE_STATES {
        if self.async_gen.is_some() {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            PICTURE_REST
        }
    }

    /// With the card's time summed (`crate::cardzones::times`): every list
    /// of ours that has run lands its marks, in the order the lists ran.
    /// (A list landed already lands nothing.)
    fn land(&mut self) {
        if !crate::cardzones::times() {
            return;
        }
        // SAFETY: our fences.
        let gen_finished = unsafe { self.gen_fence.GetCompletedValue() };
        for place in ran_in_order(self.gen_lists.iter().map(|l| l.sent), gen_finished) {
            self.gen_lists[place].zones.landed();
        }
        if let Some(ag) = &mut self.async_gen {
            // SAFETY: our fence.
            let copy_finished = unsafe { ag.copy_fence.GetCompletedValue() };
            for place in ran_in_order(ag.copy_lists.iter().map(|l| l.sent), copy_finished) {
                ag.copy_lists[place].zones.landed();
            }
            for place in ran_in_order(ag.async_lists.iter().map(|l| l.sent), gen_finished) {
                ag.async_lists[place].zones.landed();
            }
        }
        // SAFETY: our fences.
        let pres_finished = unsafe { self.present_fence.GetCompletedValue() };
        for place in ran_in_order(self.present_lists.iter().map(|l| l.sent), pres_finished) {
            self.present_lists[place].zones.landed();
        }
    }

    /// Drops retired objects whose GPU fences have already completed.
    fn reclaim(&mut self) {
        // SAFETY: reading fence completion values.
        let gen_done = unsafe { self.gen_fence.GetCompletedValue() };
        self.gen_retiring.retain(|(value, _)| *value > gen_done);
        if let Some(ag) = &mut self.async_gen {
            // SAFETY: reading fence completion value.
            let copy_done = unsafe { ag.copy_fence.GetCompletedValue() };
            ag.copy_retiring.retain(|(value, _)| *value > copy_done);
        }
        // SAFETY: reading fence completion value.
        let pres_done = unsafe { self.present_fence.GetCompletedValue() };
        self.present_retiring.retain(|(value, _)| *value > pres_done);
    }

    /// Acquires a recycled or newly created command list of `list_type` from
    /// `lists` whose last submission is `<= finished`.
    fn acquire_list(
        host: &Host,
        lists: &mut Vec<OwnList>,
        finished: u64,
        list_type: D3D12_COMMAND_LIST_TYPE,
    ) -> Option<usize> {
        if let Some(i) = lists.iter().position(|l| l.sent <= finished) {
            return Some(i);
        }
        // SAFETY: plain object creation.
        let made = unsafe {
            (|| -> windows::core::Result<OwnList> {
                let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(list_type)?;
                let list: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, list_type, &allocator, None)?;
                list.Close()?;
                Ok(OwnList {
                    allocator,
                    list,
                    sent: 0,
                    zones: Default::default(),
                })
            })()
        };
        match made {
            Ok(list) => {
                lists.push(list);
                Some(lists.len() - 1)
            }
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: no host list");
                None
            }
        }
    }

    /// Waits briefly for `gen_fence` to reach `gen_sent` when switching between
    /// the async FG queue and `queues[GRAPHICS]` so `gen_fence` signals remain monotonic.
    fn wait_gen_switch(&self) {
        let until = Instant::now() + Duration::from_secs(2);
        loop {
            // SAFETY: our fence.
            let done = unsafe { self.gen_fence.GetCompletedValue() };
            if done == u64::MAX || fence_reached(done, self.gen_sent) || Instant::now() >= until {
                break;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// Records with `record` into a recycled copy list, runs it on
    /// `queues[GRAPHICS]`, and signals `async_gen.copy_fence`.
    fn run_copy_async(
        &mut self,
        host: &Host,
        name: &'static str,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &crate::cardzones::OwnerLanded),
    ) -> Option<u64> {
        let finished = {
            let ag = self.async_gen.as_mut()?;
            // SAFETY: our fence.
            let done = unsafe { ag.copy_fence.GetCompletedValue() };
            if done == u64::MAX {
                return None;
            }
            ag.copy_retiring.retain(|(value, _)| *value > done);
            done
        };
        self.land();
        let ag = self.async_gen.as_mut()?;
        let index = Self::acquire_list(host, &mut ag.copy_lists, finished, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let own = &mut ag.copy_lists[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                own.zones.begin(&own.list, name);
                record(&own.list, &own.zones);
                own.zones.close(host, &own.list);
                own.list.Close()?;
                host.run_own(&own.list, &ag.copy_fence, ag.copy_sent + 1)
            })()
        };
        match ran {
            Ok(()) => {
                ag.copy_sent += 1;
                own.sent = ag.copy_sent;
                Some(ag.copy_sent)
            }
            Err(e) => {
                own.zones.not_sent();
                tracing::warn!(error = %e, "frame generation: copy list did not run");
                None
            }
        }
    }

    /// Records with `record` into a recycled async generation list, waits on
    /// `async_gen.copy_fence >= wait_copy` on `async_gen.queue`, runs it there,
    /// and signals `gen_fence`.
    fn run_gen_async(
        &mut self,
        host: &Host,
        name: &'static str,
        wait_copy: u64,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &crate::cardzones::OwnerLanded),
    ) -> bool {
        if !self.last_gen_async && self.gen_sent > 0 {
            self.wait_gen_switch();
        }
        // SAFETY: our fence.
        let finished = unsafe { self.gen_fence.GetCompletedValue() };
        if finished == u64::MAX {
            return false;
        }
        self.gen_retiring.retain(|(value, _)| *value > finished);
        self.land();
        let Some(ag) = self.async_gen.as_mut() else {
            return false;
        };
        let Some(index) = Self::acquire_list(host, &mut ag.async_lists, finished, ag.list_type) else {
            return false;
        };
        let own = &mut ag.async_lists[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; `ag.queue` waits on `copy_fence` before executing.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                own.zones.begin(&own.list, name);
                record(&own.list, &own.zones);
                own.zones.close(host, &own.list);
                own.list.Close()?;
                ag.queue.Wait(&ag.copy_fence, wait_copy)?;
                ag.queue.ExecuteCommandLists(&[Some(own.list.cast()?)]);
                ag.queue.Signal(&self.gen_fence, self.gen_sent + 1)
            })()
        };
        match ran {
            Ok(()) => {
                self.gen_sent += 1;
                own.sent = self.gen_sent;
                self.last_gen_async = true;
                true
            }
            Err(e) => {
                own.zones.not_sent();
                tracing::warn!(error = %e, "frame generation: async generation list did not run");
                false
            }
        }
    }

    /// Records with `record` into a recycled generation list, runs it on
    /// `queues[GRAPHICS]`, and signals `gen_fence`.
    fn run_gen(
        &mut self,
        host: &Host,
        name: &'static str,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &crate::cardzones::OwnerLanded),
    ) -> bool {
        if self.last_gen_async && self.gen_sent > 0 {
            self.wait_gen_switch();
        }
        // SAFETY: our fence.
        let finished = unsafe { self.gen_fence.GetCompletedValue() };
        if finished == u64::MAX {
            return false;
        }
        self.gen_retiring.retain(|(value, _)| *value > finished);
        // (Behind the fence's reading: the list taken below has landed.)
        self.land();
        let Some(index) = Self::acquire_list(host, &mut self.gen_lists, finished, D3D12_COMMAND_LIST_TYPE_DIRECT) else {
            return false;
        };
        let own = &mut self.gen_lists[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                own.zones.begin(&own.list, name);
                record(&own.list, &own.zones);
                own.zones.close(host, &own.list);
                own.list.Close()?;
                host.run_own(&own.list, &self.gen_fence, self.gen_sent + 1)
            })()
        };
        match ran {
            Ok(()) => {
                self.gen_sent += 1;
                own.sent = self.gen_sent;
                self.last_gen_async = false;
                true
            }
            Err(e) => {
                own.zones.not_sent();
                tracing::warn!(error = %e, "frame generation: a generation list did not run");
                false
            }
        }
    }

    /// Records with `record` into a recycled present list, runs it on
    /// `present_queue` (waiting for `wait_gen` on GPU if given), and signals
    /// `present_fence`.
    fn run_show(
        &mut self,
        host: &Host,
        name: &'static str,
        wait_gen: Option<u64>,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &crate::cardzones::OwnerLanded),
    ) -> bool {
        // SAFETY: our fence.
        let finished = unsafe { self.present_fence.GetCompletedValue() };
        if finished == u64::MAX {
            return false;
        }
        self.present_retiring.retain(|(value, _)| *value > finished);
        self.land();
        let Some(index) = Self::acquire_list(host, &mut self.present_lists, finished, D3D12_COMMAND_LIST_TYPE_DIRECT) else {
            return false;
        };
        let own = &mut self.present_lists[index];
        let wait = wait_gen.map(|v| (&self.gen_fence, v));
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                own.zones.begin(&own.list, name);
                record(&own.list, &own.zones);
                own.zones.close(host, &own.list);
                own.list.Close()?;
                host.run_on_present_queue(&own.list, wait, &self.present_fence, self.present_sent + 1)
            })()
        };
        match ran {
            Ok(()) => {
                self.present_sent += 1;
                own.sent = self.present_sent;
                true
            }
            Err(e) => {
                own.zones.not_sent();
                tracing::warn!(error = %e, "frame generation: a present list did not run");
                false
            }
        }
    }

    /// Keeps `thing` alive until the last copy list finishes on `GRAPHICS`.
    fn retire_copy(&mut self, thing: Box<dyn std::any::Any + Send>) {
        if let Some(ag) = &mut self.async_gen {
            ag.copy_retiring.push((ag.copy_sent, thing));
        }
    }

    /// Keeps `thing` alive until the last generation list finishes.
    fn retire_gen(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.gen_retiring.push((self.gen_sent, thing));
    }

    /// Keeps `thing` alive until the last present list finishes on `present_queue`.
    fn retire_present(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.present_retiring.push((self.present_sent, thing));
    }

    /// Shows one picture from `pictures`: copies/composites into the swap
    /// chain's current back buffer on `present_queue`, then calls `Present`.
    /// Runs under `PRESENTING` so `reclaim()` / `NGX` / `before_resize()`
    /// never race `nvwgf2umx.dll` during `swap_chain.Present()`.
    fn show_pictures(
        &mut self,
        host: &Host,
        pictures: &Arc<Pictures>,
        window: ([u32; 2], DXGI_FORMAT),
        shown: Shown,
        wait_gen: Option<u64>,
    ) {
        let Some(swap_chain) = self.swap_chain.clone() else { return };
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => &pictures.generated[i],
        };
        // SAFETY: our swap chain, serialized under `PRESENTING`.
        let back = unsafe {
            let index = swap_chain.GetCurrentBackBufferIndex();
            swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return };
        let (size, format) = window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        let ran = self.run_show(host, CARD_SHOWN, wait_gen, |list, _| {
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's
                    // current buffer, in the state the list left it in.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest.
            unsafe {
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false);
                    }
                    for (plane, viewed) in &pictures.over {
                        crate::planes::record(host, list, &back, size, format, plane, *viewed, true);
                    }
                }
                if crate::overlay::shown() {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        });
        if ran {
            // Keep `pictures` (and any overlay upload buffer) alive until `present_queue` finishes reading them.
            self.retire_present(Box::new((pictures.clone(), panel)));
            let _zone = larp_tracy::zone!("frame generation: swap chain Present");
            // SAFETY: our swap chain, whose current buffer a list on the queue writes.
            crate::host::presented(unsafe { swap_chain.Present(0, crate::host::present_flags()) });
            PRESENTED.fetch_add(1, Relaxed);
        }
    }

    /// Finishes a pending frame immediately: drops any remaining generated
    /// pictures and presents its title picture (`Kept`).
    fn finish_frame(&mut self, host: &Host, frame: PendingFrame) {
        let skipped = if frame.started {
            frame.waiting.iter().filter(|(_, s)| matches!(s, Shown::Generated(_))).count() as u64
        } else {
            u64::from(frame.each)
        };
        if skipped != 0 {
            DROPPED.fetch_add(skipped, Relaxed);
        }
        let needs_kept = !frame.started || frame.waiting.iter().any(|(_, s)| *s == Shown::Kept);
        if needs_kept {
            LATE.fetch_add(1, Relaxed);
            self.show_pictures(host, &frame.pictures, frame.window, Shown::Kept, Some(frame.gen_value));
        }
    }

    /// Drains every pending frame in order (used when switching off FG or
    /// falling back to a plain present).
    fn flush_all(&mut self, host: &Host) {
        let frames = std::mem::take(&mut self.frames);
        for frame in frames {
            self.finish_frame(host, frame);
        }
        WAITING.notify_all();
    }

    /// Waits until both `gen_fence` and `present_fence` have finished all
    /// submitted lists (bounded to 2 s). Returns `true` only when both fences
    /// actually reached their sent values (`false` on timeout or `u64::MAX`
    /// device removal).
    fn wait(&self) -> bool {
        let until = Instant::now() + Duration::from_secs(2);
        loop {
            // SAFETY: our fences.
            let gen_done = unsafe { self.gen_fence.GetCompletedValue() };
            let pres_done = unsafe { self.present_fence.GetCompletedValue() };
            let copy_ok = match &self.async_gen {
                Some(ag) => {
                    // SAFETY: our fence.
                    let copy_done = unsafe { ag.copy_fence.GetCompletedValue() };
                    if copy_done == u64::MAX {
                        return false;
                    }
                    fence_reached(copy_done, ag.copy_sent)
                }
                None => true,
            };
            if gen_done == u64::MAX || pres_done == u64::MAX {
                return false;
            }
            if copy_ok && fence_reached(gen_done, self.gen_sent) && fence_reached(pres_done, self.present_sent) {
                return true;
            }
            if Instant::now() >= until {
                return false;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// True if any FG fence reports D3D12 device removal (`u64::MAX`).
    fn device_removed(&self) -> bool {
        let copy_removed = self
            .async_gen
            .as_ref()
            .is_some_and(|ag| unsafe { ag.copy_fence.GetCompletedValue() == u64::MAX });
        // SAFETY: reading fence completion values.
        copy_removed
            || unsafe { self.gen_fence.GetCompletedValue() == u64::MAX || self.present_fence.GetCompletedValue() == u64::MAX }
    }

    /// Returns an idle `Pictures` slot matching `(size, format, count, over)`
    /// from the ring pool, or allocates a new slot if all existing ones are
    /// still in flight on `GRAPHICS`, in `frames`, or on `present_queue`.
    ///
    /// Concurrency invariant: every `Arc<Pictures>` clone (`pictures_pool`,
    /// `frames`, `gen_retiring`, `present_retiring`, and local clones inside
    /// `present()` / `pacer()`) is created, held, and dropped strictly while
    /// holding the `PRESENTING` mutex (no clone crosses a lock release), so
    /// `Arc::strong_count(p) == 1` cannot change outside `PRESENTING`.
    fn pictures_for(&mut self, size: [u32; 2], format: DXGI_FORMAT, count: usize, over: &[Over]) -> Option<Arc<Pictures>> {
        self.reclaim();
        let key = (size[0], size[1], format.0);
        let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
        self.pictures_pool.retain(|p| {
            Arc::strong_count(p) > 1
                || (p.made_for == key && p.generated.len() == count && p.over_for == over_for)
        });
        if let Some(p) = self.pictures_pool.iter().find(|p| {
            Arc::strong_count(p) == 1
                && p.made_for == key
                && p.generated.len() == count
                && p.over_for == over_for
        }) {
            return Some(p.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let rest = self.picture_rest();
        let kept = texture(&desc, rest)?;
        let gen_desc = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..desc
        };
        let generated = (0..count).map(|_| texture(&gen_desc, rest)).collect::<Option<Vec<_>>>()?;
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the draw.
        let over = over_descs
            .into_iter()
            .zip(over)
            .map(|(mut desc, plane)| {
                desc.Alignment = 0;
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                Some((texture(&desc, OVER_REST)?, plane.1))
            })
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        self.pictures_pool.push(made.clone());
        Some(made)
    }
}

/// Makes the feature `made` names (NGX's on `list`).
fn make_feature(list: &ID3D12GraphicsCommandList, made: Made) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let of = match made.generator {
        Generator::Dlss => make_ngx(list, picture, render).map(Of::Ngx),
        generator @ (Generator::Fsr | Generator::Ditto) => match crate::fsrfg::Context::make(
            generator.library(),
            [picture.0, picture.1],
            DXGI_FORMAT(picture.2),
            render,
            made.flags,
        ) {
            Ok(context) => Some(Of::Fsr(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    flags = format_args!("{:#x}", made.flags),
                    "{} frame generation: {why}; the title's frames are presented as they are",
                    generator.name()
                );
                None
            }
        },
        Generator::Mvfg => match crate::mvfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render) {
            Ok(context) => Some(Of::Mvfg(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    "MVFG frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        },
        Generator::Xess => None,
    };
    memory("right after the frame generation feature is made");
    let of = of?;
    FEATURES[made.generator.index()].fetch_add(1, Relaxed);
    match &of {
        Of::Ngx(_) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            generated_each = generated_each(),
            "DLSS frame generation: feature made"
        ),
        Of::Fsr(context) => {
            if made.generator == Generator::Fsr {
                *held(&FSR_RUNS) = Some(context.provider.clone());
            }
            tracing::info!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                version = %context.provider,
                card_memory_mb = context.memory / (1 << 20),
                "{} frame generation: context made",
                made.generator.name()
            );
        }
        Of::Mvfg(context) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            card_memory_mb = context.memory / (1 << 20),
            generated_each = generated_each(),
            "MVFG frame generation: context made"
        ),
    }
    Some(Feature { of, made_for: made })
}

/// Makes NGX's feature on `list` for pictures of `picture` and inputs of
/// `render`.
fn make_ngx(list: &ID3D12GraphicsCommandList, picture: (u32, u32, i32), render: [u32; 2]) -> Option<NgxFeature> {
    let ngx = crate::dlss::ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!(result = %result_text(result), "DLSS frame generation: no parameter map");
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", picture.0);
    map.set_u32(c"Height", picture.1);
    map.set_u32(c"DLSSG.BackbufferFormat", picture.2 as u32);
    map.set_u32(c"DLSSG.InternalWidth", render[0]);
    map.set_u32(c"DLSSG.InternalHeight", render[1]);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    crate::mfg::try_unlock_loaded_providers();
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
    crate::mfg::try_unlock_loaded_providers();
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        tracing::error!(
            result = %result_text(result),
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            "DLSS frame generation: the feature could not be made; the title's frames are presented as they are"
        );
        return None;
    }
    Some(NgxFeature { handle: handle as usize, params: params as usize })
}

/// What one of NGX's evaluations is told, besides its index.
struct Evaluation<'a> {
    feature: &'a NgxFeature,
    backbuffer: &'a ID3D12Resource,
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    clip_to_earlier: [[f32; 4]; 4],
    earlier_to_clip: [[f32; 4]; 4],
    reset: bool,
    count: u32,
    /// The colour without the interface (`crate::hudless`), read as
    /// `DLSSG.HUDLess`; none: the input stays empty.
    hudless: Option<&'a ID3D12Resource>,
}

/// Whether NGX frame generation generates from the HUD-free picture (`bare`)
/// and recomposites the untouched HUD on top via [`crate::mvfg::interface`]
/// (`LARP_FG_HUD_RECOMPOSITE=1`, off by default so NGX uses native `DLSSG.HUDLess`
/// cleanly without overwriting semi-transparent HUD regions).
fn hud_recomposite() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_FG_HUD_RECOMPOSITE")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

/// Evaluates NGX's generated frame `index` (from 1) on `list`; the result
/// code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation, index: u32) -> u32 {
    let Some(ngx) = crate::dlss::ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params, layout: ngx.layout };
    let (inputs, view) = (e.inputs, e.view);
    let to_clip = single(&view.to_clip);
    let from_clip = single(&view.from_clip);
    let identity = single(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let [right, up, forward, at] = view.axes();
    let (width, height) = (inputs.render[0].max(1) as f32, inputs.render[1].max(1) as f32);
    let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
    let pic_size = [e.pictures.made_for.0, e.pictures.made_for.1];
    let _held = crate::dlss::lock();
    map.set_resource(c"DLSSG.Backbuffer", e.backbuffer.as_raw());
    map.set_resource(c"DLSSG.MVecs", inputs.copies.vectors.as_raw());
    map.set_resource(c"DLSSG.Depth", inputs.copies.depth.as_raw());
    map.set_resource(
        c"DLSSG.HUDLess",
        e.hudless.map_or(std::ptr::null_mut(), |t| t.as_raw() as *mut c_void),
    );
    map.set_resource(c"DLSSG.UI", std::ptr::null_mut());
    map.set_resource(c"DLSSG.UIAlpha", std::ptr::null_mut());
    map.set_resource(c"DLSSG.BidirectionalDistortionField", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputInterpolated", e.pictures.generated[index as usize - 1].as_raw());
    map.set_resource(c"DLSSG.OutputReal", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputDisableInterpolation", std::ptr::null_mut());
    map.set_u32(c"DLSSG.MultiFrameCount", e.count);
    map.set_u32(c"DLSSG.MultiFrameIndex", index);
    map.set_pointer(c"DLSSG.CameraViewToClip", to_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToCameraView", from_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToLensClip", identity.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToPrevClip", e.clip_to_earlier.as_ptr().cast());
    map.set_pointer(c"DLSSG.PrevClipToClip", e.earlier_to_clip.as_ptr().cast());
    // The upscaler's jitter is in render pixels; in clip space as the title
    // gives it to its shaders: twice it, with y down, over the size.
    map.set_f32(c"DLSSG.JitterOffsetX", 2.0 * inputs.jitter[0] / width);
    map.set_f32(c"DLSSG.JitterOffsetY", -2.0 * inputs.jitter[1] / height);
    map.set_f32(c"DLSSG.MvecScaleX", scale(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSG.MvecScaleY", scale(inputs.vectors_scale[1]));
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, v) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], at),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], forward),
    ] {
        for (name, value) in names.into_iter().zip(v) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", view.near);
    map.set_f32(c"DLSSG.CameraFar", view.far);
    map.set_f32(c"DLSSG.CameraFOV", view.fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", view.aspect);
    let is_hdr = e.pictures.made_for.2 == DXGI_FORMAT_R16G16B16A16_FLOAT.0
        || (crate::hdr::hdr_active() && e.pictures.made_for.2 == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R10G10B10A2_UNORM.0);
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(is_hdr));
    map.set_u32(c"DLSSG.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    map.set_u32(c"DLSSG.Reset", u32::from(e.reset && index == 1));
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(inputs.vectors_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
    map.set_u32(c"DLSSG.UserInterfaceRecompositionEnabled", u32::from(e.hudless.is_some()));
    // The title's textures may be larger than the part a frame uses.
    for (base, size, used) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY"], [c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], inputs.vectors_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY"], [c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], inputs.render),
        ([c"DLSSG.BackbufferSubrectBaseX", c"DLSSG.BackbufferSubrectBaseY"], [c"DLSSG.BackbufferSubrectWidth", c"DLSSG.BackbufferSubrectHeight"], pic_size),
        ([c"DLSSG.OutputInterpolatedSubrectBaseX", c"DLSSG.OutputInterpolatedSubrectBaseY"], [c"DLSSG.OutputInterpolatedSubrectWidth", c"DLSSG.OutputInterpolatedSubrectHeight"], pic_size),
    ] {
        map.set_u32(base[0], 0);
        map.set_u32(base[1], 0);
        map.set_u32(size[0], used[0]);
        map.set_u32(size[1], used[1]);
    }
    if e.hudless.is_some() {
        map.set_u32(c"DLSSG.HUDLessSubrectBaseX", 0);
        map.set_u32(c"DLSSG.HUDLessSubrectBaseY", 0);
        map.set_u32(c"DLSSG.HUDLessSubrectWidth", pic_size[0]);
        map.set_u32(c"DLSSG.HUDLessSubrectHeight", pic_size[1]);
    }
    // SAFETY: an open list of ours, a live feature and its map; the
    // matrices the map points to live until the call returns.
    unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) }
}

/// Why a generation failed where NGX's evaluation returned the failure
/// `result`.
fn evaluation_failure(result: u32) -> String {
    format!("an evaluation returned {}", result_text(result))
}

#[cfg(test)]
#[test]
fn a_failed_evaluation_names_its_result() {
    assert!(
        evaluation_failure(0xBAD0_0005)
            .starts_with("an evaluation returned 0xbad00005 (InvalidParameter: ")
    );
}

/// A plane the title lays over its picture (a title texture's host copy)
/// and the format it is read in.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, DXGI_FORMAT);

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
///
/// `to_try` gives what the player can do about it, if anything; it is asked
/// only where this is the call that gives the generator up.
fn give_up(
    generator: Generator,
    why: std::fmt::Arguments,
    to_try: impl FnOnce() -> Option<String>,
) {
    let why = why.to_string();
    if GAVE_UP[generator.index()].set(why.clone()).is_ok() {
        let named = ASKED_GENERATOR.load(Relaxed) != 0;
        tracing::error!(
            "{}",
            give_up_line(generator, &why, named, to_try().as_deref())
        );
    }
}

/// The line that says `generator` is given up for the run: why, what
/// follows (`named`: a generator was asked for by name, so no other takes
/// over) and, on a line of its own, what to try.
fn give_up_line(generator: Generator, why: &str, named: bool, to_try: Option<&str>) -> String {
    let after = if named {
        "the title's frames are presented as they are"
    } else {
        "the other generator takes over where it can"
    };
    let to_try = to_try.map_or(String::new(), |what| format!("\n  to try: {what}"));
    format!(
        "{} frame generation is off for the rest of the run: {why}; {after}{to_try}",
        generator.name()
    )
}

/// Whether a generator is given up for the run, now that `failures` of its
/// generations failed in a row.
fn gives_up(failures: u32) -> bool {
    failures >= FAILURES_TO_GIVE_UP
}

/// Why a generator is given up after failures in a row, the last of them
/// for `why`.
fn failures_in_a_row(why: &str) -> String {
    format!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}")
}

/// What a player can try once `generator` is given up after failed
/// generations: for DLSS, whose failures are NGX's refusals, another model
/// or another generator. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for DLSS.
fn to_try(
    generator: Generator,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    (generator == Generator::Dlss).then(|| {
        format!(
            "another version of nvngx_dlssg.dll in {} ({}), or another generator: \
             LARP_FRAME_GENERATOR=fsr, mvfg or ditto, or the layer's menu (with none named, FSR takes over where it \
             can)",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

#[cfg(test)]
mod give_up_tests {
    use super::{
        FAILURES_TO_GIVE_UP, Generator, failures_in_a_row, give_up_line, gives_up, to_try,
    };

    #[test]
    fn a_generator_is_given_up_at_the_eighth_failure_in_a_row() {
        assert_eq!(FAILURES_TO_GIVE_UP, 8);
        assert!((0..8).all(|failures| !gives_up(failures)));
        assert!(gives_up(8) && gives_up(9));
    }

    #[test]
    fn the_reason_names_the_count_and_the_last_failure() {
        let why =
            failures_in_a_row("an evaluation returned 0xbad00005 (InvalidParameter: a parameter)");
        assert_eq!(
            why,
            "8 generations failed in a row, the last: an evaluation returned 0xbad00005 (InvalidParameter: a parameter)"
        );
    }

    #[test]
    fn what_to_try_is_said_for_dlss_with_the_models_version_and_the_other_generators() {
        let said = to_try(Generator::Dlss, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in the model folder LARP_DLSS_PATH (the nvngx_dlssg.dll loaded \
                 is version 310.2.1.0), or another generator"
            ),
            "{said}"
        );
        assert!(
            said.contains("with none named, FSR takes over where it can"),
            "{said}"
        );
        assert!(
            said.contains("LARP_FRAME_GENERATOR=fsr, mvfg or ditto"),
            "{said}"
        );
    }

    #[test]
    fn without_a_model_folder_what_to_try_names_the_programs_own() {
        let said = to_try(Generator::Dlss, false, || {
            "its version is not known".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder (its \
                 version is not known), or another generator"
            ),
            "{said}"
        );
    }

    #[test]
    fn nothing_to_try_is_said_for_the_other_generators_and_no_file_is_read() {
        for generator in [Generator::Fsr, Generator::Mvfg, Generator::Ditto, Generator::Xess] {
            assert_eq!(
                to_try(generator, true, || panic!("the version was asked for")),
                None,
                "{generator:?}"
            );
        }
    }

    #[test]
    fn the_line_says_the_generator_why_and_what_follows() {
        assert_eq!(
            give_up_line(Generator::Fsr, "no fence", false, None),
            "FSR frame generation is off for the rest of the run: no fence; the other generator takes over where it can"
        );
        assert_eq!(
            give_up_line(Generator::Dlss, "no fence", true, None),
            "DLSS frame generation is off for the rest of the run: no fence; the title's frames are presented as they are"
        );
    }

    #[test]
    fn what_to_try_is_on_a_second_indented_line() {
        let line = give_up_line(
            Generator::Dlss,
            "8 failed, the last: 0xbad00005",
            true,
            Some("another model"),
        );
        let lines: Vec<&str> = line.lines().collect();
        assert_eq!(lines.len(), 2, "{line}");
        assert!(
            lines[0].contains("0xbad00005") && lines[0].ends_with("presented as they are"),
            "{line}"
        );
        assert_eq!(lines[1], "  to try: another model");
    }
}

/// Inputs gathered so far are let go: no present takes them.
fn forget_inputs() {
    {
        let mut pending = held(&PENDING);
        pending.clear();
        PENDING_ANY.store(false, Relaxed);
    }
    *held(&SUBMITTED) = None;
    let mut pool = held(&COPIES);
    pool.slots.clear();
    pool.next = 0;
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's where they are not the ones in use (the module's comment
/// says what each change does); the count in use after.
fn switch(
    presenting: &mut Option<Presenting>,
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> u32 {
    let current = generated_each();
    if wanted == current && (wanted == 0 || running() == Some(generator)) {
        return current;
    }
    if wanted == 0 {
        if let Some(mut p) = presenting.take() {
            // The last frame's own picture before the caller presents this
            // one; then nothing of ours runs when all of it is released.
            p.flush_all(host);
            p.wait();
            p.land();
        }
        *held(&LAST_PACE_TARGET) = None;
        forget_inputs();
        GENERATED_EACH.store(0, Relaxed);
        RUNNING.store(0, Relaxed);
        tracing::info!("frame generation: off; the title's frames are presented as they are");
        return 0;
    }
    match presenting {
        Some(p) => {
            p.anew = true;
            p.earlier = None;
            p.failures = 0;
        }
        None => {
            // Of frames before it was on, and maybe of one long before.
            forget_inputs();
            let Some(made) = Presenting::new(host, swap_chain, window) else {
                give_up(generator, format_args!("no fence"), || None);
                return 0;
            };
            *presenting = Some(made);
            static PACER: Once = Once::new();
            PACER.call_once(|| {
                let _ = std::thread::Builder::new().name("larp-frame-pacer".into()).spawn(pacer);
            });
        }
    }
    GENERATED_EACH.store(wanted, Relaxed);
    RUNNING.store(generator.index() as u32 + 1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        present_queue = host.has_present_queue(),
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    wanted
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it, in a window of `window`; `format` is the
/// swap chain's, which fits `shown`. True: its picture is shown by us,
/// after the frames generated before it. False: the caller presents it as
/// it always did (`plain`: it has to, the frame is read back at once), and
/// nothing of ours waits to be shown.
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
) -> bool {
    // The frame's colour without the interface: this present's texture joins the
    // ring of textures the title presents, and the first copy submitted for it
    // since its last present, if any, is it (`crate::hudless`). Consumed
    // here whether or not this frame is generated: a copy of an earlier
    // frame's composite is never taken for a later one's.
    let hudless = crate::hudless::presented(&shown.texture);
    // The rectangles the hero composite's scissor left unwritten (a
    // cinematic's bars), for the frames generated from it.
    let bars = crate::hudless::take_bars(shown.texture.as_raw() as usize, size);
    let target = wanted();
    if target.1 == 0 && generated_each() == 0 {
        // Off, and nothing of ours is left.
        return false;
    }
    let mut presenting = held(&PRESENTING);
    let _zone = larp_tracy::zone!("frame generation: present");
    let each = switch(&mut presenting, host, swap_chain, (window, format), target);
    if each == 0 {
        return false;
    }
    let generator = target.0;
    let Some(p) = presenting.as_mut() else { return false };
    if p.swap_chain.as_ref() != Some(swap_chain) {
        p.swap_chain = Some(swap_chain.clone());
    }
    // (A frame that steps aside below records no list of ours.)
    p.land();
    if p.device_removed() {
        p.frames.clear();
        p.last_gpu_ready = None;
        p.anew = true;
        p.earlier = None;
        *held(&LAST_PACE_TARGET) = None;
        WAITING.notify_all();
        return false;
    }
    // Cap queued title frames at 3 as a safety backstop (low-latency title
    // pacing normally keeps `frames.len() <= 2` before push).
    while p.frames.len() >= 3 {
        if let Some(oldest) = p.frames.pop_front() {
            p.finish_frame(host, oldest);
            WAITING.notify_all();
        }
    }
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let now = Instant::now();
    if let Some(last) = p.last.replace(now) {
        p.step = now.duration_since(last);
    }
    let inputs = held(&SUBMITTED).take();
    // Why this frame is presented as it is, if it is.
    let aside = |p: &mut Presenting, counter: &AtomicU64| {
        p.flush_all(host);
        p.wait();
        *held(&LAST_PACE_TARGET) = None;
        counter.fetch_add(1, Relaxed);
        p.anew = true;
        p.earlier = None;
        false
    };
    if plain {
        return aside(p, &STEPPED_ASIDE);
    }
    let Some(inputs) = inputs else { return aside(p, &NO_INPUTS) };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        return aside(p, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        generator,
        picture,
        render: match generator {
            Generator::Mvfg => inputs.vectors_size,
            _ => inputs.render,
        },
        flags: match generator {
            Generator::Dlss | Generator::Mvfg | Generator::Xess => 0,
            Generator::Fsr | Generator::Ditto => {
                crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format)
            }
        },
    };
    if p.refused == Some(wanted) {
        return aside(p, failed);
    }
    let Some(pictures) = p.pictures_for(size, format, each as usize, over) else {
        give_up(
            generator,
            format_args!("no textures for the generated frames"),
            || None,
        );
        return aside(p, failed);
    };
    let reset = p.anew || inputs.reset || p.earlier.is_none();
    let earlier = p.earlier.unwrap_or(view);
    let mut feature = p.feature.clone().filter(|f| feature_fits(&f.made_for, &wanted));
    let mut made = None;
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    let swap_chain = p.swap_chain.as_ref().map_or(std::ptr::null_mut(), |sc| sc.as_raw());
    let frame_ms = p.step.as_secs_f32() * 1000.0;
    // The colour without the interface is only wanted where the interface is no
    // plane of the present ([`crate::hudless`]).
    let hudless = if over.is_empty() { hudless } else { None };
    let rest = p.picture_rest();
    let bar_clear = p.async_gen.as_ref().and_then(|ag| ag.uav_clear.clone());
    let bar_clear_slot = (p.gen_sent % u64::from(BAR_CLEAR_RING)) as usize;
    let use_async = p.async_gen.as_ref().is_some_and(|ag| {
        ag.list_type == D3D12_COMMAND_LIST_TYPE_DIRECT || bars.is_empty() || bar_clear.is_some()
    });
    let async_uav_bars = use_async && !bars.is_empty() && bar_clear.is_some();
    let record_copy = |list: &ID3D12GraphicsCommandList| {
        // SAFETY: an open DIRECT list of ours; the title's textures bracketed
        // to COPY_SOURCE; `pictures.kept` in `rest` and `pictures.over` in `OVER_REST`.
        unsafe {
            let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
            for plane in over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            list.ResourceBarrier(&[transition(&pictures.kept, rest, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyResource(&pictures.kept, &shown.texture);
            for ((ours, _), plane) in pictures.over.iter().zip(over) {
                list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.CopyResource(ours, &plane.0.texture);
                list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
            }
            crate::barriers::record_textures(list, &unread);
            list.ResourceBarrier(&[transition(
                &pictures.kept,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
    };
    let mut record_eval = |list: &ID3D12GraphicsCommandList, zones: &crate::cardzones::OwnerLanded| {
        if feature.is_none() {
            made = Some(make_feature(list, wanted).map(Arc::new));
            feature = made.clone().flatten();
        }
        // SAFETY: an open list of ours; `pictures.kept` in NON_PIXEL_SHADER_RESOURCE,
        // `pictures.generated` in `rest`, `hudless` in COPY_DEST; all returned to rest.
        unsafe {
            if let Some(feature) = &feature {
                let to_write: Vec<_> = pictures
                    .generated
                    .iter()
                    .map(|g| transition(g, rest, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                    .collect();
                list.ResourceBarrier(&to_write);
                // The colour without the interface, read by the evaluation
                // (ours, a copy's destination at rest).
                let hudless_tex = hudless.as_ref().map(|h| &h.texture);
                if let Some(tex) = hudless_tex {
                    list.ResourceBarrier(&[transition(
                        tex,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                }
                let mut recomposite: Option<(&ID3D12Resource, &[ID3D12Resource])> = None;
                zones.mark(list, feature.made_for.generator.card_name());
                match &feature.of {
                    Of::Ngx(ngx) => {
                        let bare = hud_recomposite()
                            .then_some(hudless_tex)
                            .flatten()
                            .filter(|h| hudless_bare_fits(h, &pictures.kept));
                        let evaluation = Evaluation {
                            feature: ngx,
                            backbuffer: bare.unwrap_or(&pictures.kept),
                            pictures: &pictures,
                            inputs: &inputs,
                            view: &view,
                            clip_to_earlier: single(&view.clip_to_clip_of(&earlier)),
                            earlier_to_clip: single(&earlier.clip_to_clip_of(&view)),
                            reset,
                            count: each,
                            hudless: if bare.is_some() { None } else { hudless_tex },
                        };
                        for index in 1..=each {
                            let result = evaluate(list, &evaluation, index);
                            if !succeeded(result) {
                                failure = Some(evaluation_failure(result));
                                break;
                            }
                        }
                        if failure.is_none() {
                            recomposite = bare.map(|b| (b, pictures.generated.as_slice()));
                        }
                    }
                    Of::Fsr(context) => {
                        // DittoSR's generation ignores the picture without the
                        // interface its configuration names, and moves all it is
                        // given: it is given that picture, and the interface is
                        // put back over its frame, unmoved ([`crate::mvfg::interface`]).
                        let bare = (context.library() == crate::ffx::Library::Ditto)
                            .then_some(hudless_tex)
                            .flatten()
                            .filter(|h| hudless_bare_fits(h, &pictures.kept));
                        let [right, up, forward, position] = view.axes();
                        let frame = crate::fsrfg::Frame {
                            swap_chain,
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: bare.unwrap_or(&pictures.kept),
                            output: &pictures.generated[0],
                            size,
                            format,
                            render: inputs.render,
                            jitter: inputs.jitter,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            fov: inputs.fov,
                            frame_ms,
                            reset,
                            position,
                            up,
                            right,
                            forward,
                            hudless: hudless_tex,
                        };
                        failure = context.generate(list, &frame).err();
                        if failure.is_none() {
                            recomposite = bare.map(|b| (b, &pictures.generated[..1]));
                        }
                    }
                    Of::Mvfg(context) => {
                        // Its generation is given the picture without the
                        // interface too, and what differs is put back over
                        // its frames, unmoved ([`crate::mvfg::interface`]).
                        let bare = hudless_tex.filter(|h| hudless_bare_fits(h, &pictures.kept));
                        let frame = crate::mvfg::Frame {
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: bare.unwrap_or(&pictures.kept),
                            outputs: &pictures.generated,
                            size,
                            format,
                            render: inputs.vectors_size,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            depth_inverted: inputs.depth_inverted,
                            reset,
                        };
                        failure = context.generate(list, &frame).err();
                        if failure.is_none() {
                            recomposite = bare.map(|b| (b, pictures.generated.as_slice()));
                        }
                    }
                }
                let mut generated_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                if failure.is_none() {
                    let paint_bars = !bars.is_empty();
                    if let Some((bare, outputs)) = recomposite {
                        // Paint unwritten letterbox bars BEFORE `mvfg::interface` so any
                        // subtitles or HUD elements inside the bars (`kept != bare`) are
                        // preserved cleanly on top instead of overwritten with black.
                        if paint_bars {
                            if async_uav_bars {
                                if let Some(clear) = bar_clear.as_ref() {
                                    repaint_bars_uav(host, list, clear, bar_clear_slot, &pictures.generated, format, &bars, true);
                                }
                            } else {
                                repaint_bars(
                                    host,
                                    list,
                                    &pictures.generated,
                                    &bars,
                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                );
                            }
                        }
                        if let Err(why) = crate::mvfg::interface(list, &pictures.kept, bare, outputs, size, format) {
                            static SAID: AtomicBool = AtomicBool::new(false);
                            if !SAID.swap(true, Relaxed) {
                                tracing::warn!("{} frame generation: the interface not put back ({why})", generator.name());
                            }
                        }
                    } else if paint_bars {
                        if async_uav_bars {
                            if let Some(clear) = bar_clear.as_ref() {
                                repaint_bars_uav(host, list, clear, bar_clear_slot, &pictures.generated, format, &bars, false);
                            }
                        } else {
                            repaint_bars(
                                host,
                                list,
                                &pictures.generated,
                                &bars,
                                D3D12_RESOURCE_STATE_RENDER_TARGET,
                            );
                            generated_state = D3D12_RESOURCE_STATE_RENDER_TARGET;
                        }
                    }
                }
                let to_show: Vec<_> = pictures
                    .generated
                    .iter()
                    .map(|g| transition(g, generated_state, rest))
                    .collect();
                list.ResourceBarrier(&to_show);
                if let Some(tex) = hudless_tex {
                    list.ResourceBarrier(&[transition(
                        tex,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
            }
            list.ResourceBarrier(&[transition(&pictures.kept, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, rest)]);
        }
    };
    let mut async_copy_seq: Option<u64> = None;
    let ran = if use_async {
        if let Some(copy_seq) = p.run_copy_async(host, CARD_KEPT, |list, _| record_copy(list)) {
            p.retire_copy(Box::new(pictures.clone()));
            let ok = p.run_gen_async(host, generator.card_name(), copy_seq, |list, zones| {
                record_eval(list, zones);
            });
            if ok {
                async_copy_seq = Some(copy_seq);
            }
            ok
        } else {
            false
        }
    } else {
        p.run_gen(host, CARD_KEPT, |list, zones| {
            record_copy(list);
            record_eval(list, zones);
        })
    };
    // What the generation list names, until `gen_fence` passes.
    let gen_value = p.gen_sent;
    p.retire_gen(Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless.clone())));
    match made {
        Some(Some(new)) => {
            if let Some(old) = p.feature.replace(new) {
                p.retire_gen(Box::new(old));
            }
        }
        Some(None) => p.refused = Some(wanted),
        None => {}
    }
    if !ran {
        // Nothing of ours ran: the caller's copy shows the frame.
        drop(pictures);
        give_up(
            generator,
            format_args!("a list of ours did not run"),
            || None,
        );
        return aside(p, failed);
    }
    if feature.is_none() || failure.is_some() {
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            static SAID: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
            if !SAID[generator.index()].swap(true, Relaxed) {
                tracing::error!(
                    "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                    generator.name()
                );
            }
            p.failures += 1;
            if gives_up(p.failures) {
                give_up(
                    generator,
                    format_args!("{}", failures_in_a_row(&why)),
                    || {
                        to_try(
                            generator,
                            crate::dlss::model_folder().is_some(),
                            dlssg_version,
                        )
                    },
                );
            }
        }
        // Flush earlier frames, then show this frame's own picture on present_queue.
        p.flush_all(host);
        p.anew = true;
        p.earlier = None;
        p.show_pictures(host, &pictures, p.window, Shown::Kept, Some(gen_value));
        drop(pictures);
        return true;
    }
    p.failures = 0;
    p.anew = false;
    p.earlier = Some(view);
    RESETS.fetch_add(u64::from(reset), Relaxed);
    GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
    crate::host::frames_generated();
    // Hand the generated frame to `pacer`: as soon as `gen_fence` reaches
    // `gen_value`, `pacer` immediately shows `Generated(0)` on `present_queue`,
    // then spaces `Generated(1..each)` and `Kept` evenly across the measured
    // GPU-to-GPU frame interval. Publish the pacing fence target according to
    // `LARP_FG_LOW_LATENCY` (default depth 2: `gen_fence @ gen_value - 1` keeps
    // 2 frames in flight so 10k+ draw scenes never starve the GPU alongside Reflex
    // while bounding `p.frames` <= 2; depth 1 targets `ag.copy_fence` on async FG).
    let pace_target = match fg_pace_depth() {
        0 => None,
        1 => match (async_copy_seq, p.async_gen.as_ref()) {
            (Some(copy_seq), Some(ag)) => Some(PaceTarget {
                fence: ag.copy_fence.clone(),
                value: copy_seq,
            }),
            _ => Some(PaceTarget {
                fence: p.gen_fence.clone(),
                value: gen_value,
            }),
        },
        depth => {
            let value = pace_target_for_depth(gen_value, depth);
            (value != 0).then(|| PaceTarget {
                fence: p.gen_fence.clone(),
                value,
            })
        }
    };
    *held(&LAST_PACE_TARGET) = pace_target;
    p.frames.push_back(PendingFrame {
        pictures,
        window: p.window,
        gen_value,
        each,
        started: false,
        waiting: VecDeque::new(),
    });
    drop(presenting);
    WAITING.notify_all();
    true
}

/// The swap chain's buffers are about to be made again: nothing of ours
/// waits to be shown, and no list of ours that names a buffer still runs.
/// Returns `true` only if both FG fences actually drained.
pub(crate) fn before_resize() -> bool {
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else { return true };
    for frame in p.frames.drain(..) {
        let skipped = if frame.started {
            frame.waiting.iter().filter(|(_, s)| matches!(s, Shown::Generated(_))).count() as u64
        } else {
            u64::from(frame.each)
        };
        if skipped != 0 {
            DROPPED.fetch_add(skipped, Relaxed);
        }
    }
    p.last_gpu_ready = None;
    p.anew = true;
    p.earlier = None;
    let drained = p.wait();
    if drained {
        p.swap_chain = None;
    }
    WAITING.notify_all();
    drained
}

/// True iff `completed` has reached `target` and is not D3D12's device-removed
/// sentinel (`u64::MAX`).
fn fence_reached(completed: u64, target: u64) -> bool {
    completed != u64::MAX && completed >= target
}

/// Smooths a newly measured GPU-to-GPU frame step into `current` (75/25 EMA),
/// slew-limiting single-frame outliers to `[current/2, current*3/2]` so one
/// transient hitch cannot distort pacing and cascade into dropped frames.
fn smooth_gpu_interval(current: Duration, last_ready: Option<Instant>, now: Instant) -> Duration {
    match last_ready {
        None => current,
        Some(prev) => {
            let min_step = (current / 2).max(Duration::from_millis(4));
            let max_step = (current * 3 / 2).max(Duration::from_millis(8));
            let step = clamp_step(now.saturating_duration_since(prev)).clamp(min_step, max_step);
            (current * 3 + step) / 4
        }
    }
}

/// Builds the evenly spaced schedule for the pictures following `Generated(0)`:
/// `Generated(1..each)` and finally `Kept`, spaced by `gpu_interval / (each + 1)`.
fn build_frame_schedule(shown_at: Instant, gpu_interval: Duration, each: u32) -> VecDeque<(Instant, Shown)> {
    let step = gpu_interval / (each.max(1) + 1);
    let mut waiting = VecDeque::with_capacity(each as usize);
    for k in 1..each {
        waiting.push_back((shown_at + step * k, Shown::Generated(k as usize)));
    }
    waiting.push_back((shown_at + step * each, Shown::Kept));
    waiting
}

/// Clamps a measured title frame step before smoothing into `Presenting::gpu_interval`.
fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), Duration::from_millis(160))
}

#[cfg(test)]
fn anchor_wait_cap(interval: Duration, each: u32) -> Duration {
    let slot = interval / (each.max(1) + 1);
    let margin = Duration::from_millis(1).min(slot / 4);
    slot.saturating_sub(margin)
}

/// The thread that shows generated frames on `present_queue` anchored to true
/// GPU completion (`gen_fence`), spacing `Generated(0)`, `Generated(1..each)`,
/// and `Kept` evenly across the measured GPU-to-GPU frame interval.
fn pacer() {
    crate::host::frame_thread();
    // SAFETY: elevating this event-driven display-pacing thread avoids OS
    // scheduling delays behind background/streaming work, tightening 1% low pacing.
    unsafe {
        let _ = windows::Win32::System::Threading::SetThreadPriority(
            windows::Win32::System::Threading::GetCurrentThread(),
            windows::Win32::System::Threading::THREAD_PRIORITY_ABOVE_NORMAL,
        );
    }
    let Some(host) = crate::host::host() else { return };
    // Auto-reset Win32 event for low-latency wake when `gen_fence` completes.
    // SAFETY: plain Win32 event creation.
    let wake_event = unsafe { CreateEventW(None, false, false, None) }.ok();
    let mut presenting = held(&PRESENTING);
    loop {
        let Some(p) = presenting.as_mut() else {
            presenting = WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        p.land();
        let Some(front) = p.frames.front() else {
            presenting = WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        // Case 1: front frame is waiting for `GRAPHICS` (`gen_fence`) to finish
        // rendering the title frame and running FG evaluation.
        if !front.started {
            let gen_value = front.gen_value;
            // SAFETY: reading fence completion value.
            let completed = unsafe { p.gen_fence.GetCompletedValue() };
            if completed == u64::MAX {
                p.frames.clear();
                p.last_gpu_ready = None;
                WAITING.notify_all();
                continue;
            }
            if completed < gen_value {
                let fence = p.gen_fence.clone();
                drop(presenting);
                if let Some(ev) = wake_event {
                    // SAFETY: `fence` and `ev` are valid; bounded 2 ms wait so
                    // resize/shutdown wakes promptly.
                    unsafe {
                        if fence.SetEventOnCompletion(gen_value, ev).is_ok() {
                            let _ = WaitForSingleObject(ev, 2);
                        } else {
                            std::thread::sleep(Duration::from_micros(500));
                        }
                    }
                } else {
                    std::thread::sleep(Duration::from_micros(500));
                }
                presenting = held(&PRESENTING);
                continue;
            }
            // GPU just finished generating `front`: update true GPU-to-GPU interval,
            // anchor remaining pictures to `gpu_now` (before `show_pictures` CPU time
            // so `into_gen` and `into_kept` stay symmetric), and show `Generated(0)`
            // immediately on `present_queue` with explicit `Some(gen_value)` visibility.
            let gpu_now = Instant::now();
            p.gpu_interval = smooth_gpu_interval(p.gpu_interval, p.last_gpu_ready.replace(gpu_now), gpu_now);
            let pictures = front.pictures.clone();
            let window = front.window;
            let each = front.each;
            p.show_pictures(host, &pictures, window, Shown::Generated(0), Some(gen_value));
            let schedule = build_frame_schedule(gpu_now, p.gpu_interval, each);
            if let Some(front_mut) = p.frames.front_mut() {
                front_mut.started = true;
                front_mut.waiting = schedule;
            }
            continue;
        }

        // Case 2: `Generated(0)` of `front` has been shown; pace remaining
        // `Generated(1..each)` and `Kept`.
        if front.waiting.is_empty() {
            p.frames.pop_front();
            WAITING.notify_all();
            continue;
        }
        // If the NEXT queued frame already finished on GPU, flush `front`'s
        // `Kept` immediately so Frame N+1 is never delayed behind a slow timer.
        if let Some(next) = p.frames.get(1) {
            let next_gen = next.gen_value;
            // SAFETY: reading fence completion value.
            let gen_done = unsafe { p.gen_fence.GetCompletedValue() };
            if gen_done == u64::MAX {
                p.frames.clear();
                p.last_gpu_ready = None;
                WAITING.notify_all();
                continue;
            }
            if fence_reached(gen_done, next_gen) {
                if let Some(done) = p.frames.pop_front() {
                    p.finish_frame(host, done);
                    WAITING.notify_all();
                }
                continue;
            }
        }
        let due = front.waiting.front().unwrap().0;
        let now = Instant::now();
        if due > now {
            let remaining = due - now;
            if remaining > Duration::from_micros(900) {
                let wait = (remaining - Duration::from_micros(800)).min(Duration::from_millis(2));
                presenting = WAITING.wait_timeout(presenting, wait).unwrap_or_else(|e| e.into_inner()).0;
            } else {
                // High-precision final wait (strictly bounded <= 900 us) without holding PRESENTING lock.
                let deadline = due.min(now + Duration::from_micros(900));
                drop(presenting);
                while Instant::now() < deadline {
                    std::thread::yield_now();
                }
                presenting = held(&PRESENTING);
            }
            continue;
        }
        let pictures = front.pictures.clone();
        let window = front.window;
        let gen_value = front.gen_value;
        let due_pick = p.frames.front_mut().and_then(|f| take_due(&mut f.waiting, now));
        if let Some((shown, skipped)) = due_pick {
            if skipped != 0 {
                DROPPED.fetch_add(skipped, Relaxed);
            }
            let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
            p.show_pictures(host, &pictures, window, shown, Some(gen_value));
            if p.frames.front().is_some_and(|f| f.waiting.is_empty()) {
                p.frames.pop_front();
                WAITING.notify_all();
            }
        }
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr, mvfg, ditto, _xess] = Generator::ALL.map(|g| g.index());
    for (name, index) in [("MVFG", mvfg), ("DittoSR", ditto)] {
        tracing::debug!(
            "  frame generation by {name}: per second {:.1} frames generated; per frame of the title {:.2} failed; \
             since the start {} contexts made",
            per_second(take(&GENERATED[index])),
            take(&FAILED[index]) / frames,
            FEATURES[index].load(Relaxed),
        );
    }
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted; since the \
         start {} DLSS features and {} FSR contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES[dlss].load(Relaxed),
        FEATURES[fsr].load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}


/// The frames asked to be generated to each of the title's (0 off, up to
/// five), for Streamline's frame generation (`crate::slfg`), which says
/// itself what the card gives.
pub(crate) fn asked_count() -> u32 {
    asked()
}

/// A frame's inputs for Streamline's frame generation: the copies of its
/// depth and motion vectors and what its constants are made of.
pub(crate) struct ForStreamline {
    pub depth: ID3D12Resource,
    pub vectors: ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    projection: StreamlineProjection,
    /// The title's camera of the frame and of the frame before it, when the
    /// viewport record is the camera of the dispatch (#3838).
    camera: Option<StreamlineCamera>,
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    reset: bool,
    depth_inverted: bool,
    vectors_jittered: bool,
    /// Held until a later present (the copies the tags name).
    pub keep: Box<dyn std::any::Any + Send>,
}

/// The title's camera of a frame given to Streamline, and of the frame given
/// before it (`None`: none was, or that one had no camera).
#[derive(Clone, Copy)]
struct StreamlineCamera {
    view: View,
    earlier: Option<View>,
}

/// The camera of the last frame given to Streamline: `None` when the present
/// before had no usable frame, `Some(None)` when its frame had no camera.
static SL_EARLIER: Mutex<Option<Option<View>>> = Mutex::new(None);

/// `LARP_SLFG_NO_CAMERA=1`: Streamline's frame generation is given identity
/// clip-to-clip transforms and a camera at the origin, as from #590 to
/// v1.3.0-rc.1, whatever the title's camera is.
fn streamline_without_camera() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_SLFG_NO_CAMERA");
        if on {
            tracing::info!("Streamline: the title's camera is not given to frame generation (LARP_SLFG_NO_CAMERA)");
        }
        on
    })
}

/// The camera to give Streamline for a frame whose view is `now`, after a
/// frame whose camera was `previous` (see [`SL_EARLIER`]); and whether the
/// history must start anew: the first frame, or a change between the title's
/// camera and none.
fn streamline_camera(previous: Option<Option<View>>, now: Option<View>) -> (Option<StreamlineCamera>, bool) {
    let anew = previous.map(|earlier| earlier.is_some()) != Some(now.is_some());
    (now.map(|view| StreamlineCamera { view, earlier: previous.flatten() }), anew)
}

/// The camera part of Streamline's constants: the projection and its
/// inverse, the two clip-to-clip transforms, the camera in the world, and
/// near, far, field of view and aspect.
struct StreamlineCameraConstants {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    clip_to_prev_clip: [[f32; 4]; 4],
    prev_clip_to_clip: [[f32; 4]; 4],
    /// Right, up, forward and position.
    axes: [[f32; 3]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

impl StreamlineCameraConstants {
    /// With the title's camera: its projection and place in the world, and
    /// the transforms between its clip space and the earlier frame's, as
    /// larp's own DLSS frame generation gives NGX (`evaluate`). The title's
    /// vectors include the camera's motion; DLSS-G still reprojects depth
    /// with these, and with identities here every moving camera made what
    /// stands still on screen (a driven car) flicker (#3838). Without a
    /// camera, or without an earlier one: the dispatch's projection and
    /// identities.
    fn of(camera: Option<&StreamlineCamera>, projection: &StreamlineProjection) -> Self {
        let fallback = Self {
            to_clip: projection.to_clip,
            from_clip: projection.from_clip,
            clip_to_prev_clip: IDENTITY,
            prev_clip_to_clip: IDENTITY,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
            near: projection.near,
            far: projection.far,
            fov: projection.fov,
            aspect: projection.aspect,
        };
        let Some(camera) = camera else { return fallback };
        let view = &camera.view;
        let earlier = camera.earlier.as_ref().unwrap_or(view);
        let with_camera = Self {
            to_clip: single(&view.to_clip),
            from_clip: single(&view.from_clip),
            clip_to_prev_clip: single(&view.clip_to_clip_of(earlier)),
            prev_clip_to_clip: single(&earlier.clip_to_clip_of(view)),
            axes: view.axes(),
            near: view.near,
            far: view.far,
            fov: view.fov,
            aspect: view.aspect,
        };
        let finite = [with_camera.to_clip, with_camera.from_clip, with_camera.clip_to_prev_clip, with_camera.prev_clip_to_clip]
            .iter()
            .flatten()
            .flatten()
            .chain(with_camera.axes.iter().flatten())
            .all(|v| v.is_finite());
        if finite { with_camera } else { fallback }
    }
}

struct StreamlineProjection {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

impl StreamlineProjection {
    fn new(planes: [f32; 2], fov: f32, render: [u32; 2], depth_inverted: bool) -> Option<Self> {
        const FAR_LIMIT: f32 = 1e30;
        // The title can list the two planes in reverse order. Keep the
        // far-plane constant finite when the projection extends to infinity.
        let near = planes[0].min(planes[1]);
        let far = planes[0].max(planes[1]);
        if planes.iter().any(|plane| plane.is_nan())
            || !(0.0 < near && near < far.min(FAR_LIMIT) && 0.01 < fov && fov < 3.1)
            || render.contains(&0)
        {
            return None;
        }
        // Left-handed perspective in Streamline's row-vector layout.
        // Keep intermediate calculations in f64 for close or large planes.
        let aspect = f64::from(render[0]) / f64::from(render[1]);
        let y = 1.0 / (f64::from(fov) * 0.5).tan();
        let x = y / aspect;
        let (n, f) = (f64::from(near), f64::from(far));
        let (a, b) = match (far >= FAR_LIMIT, depth_inverted) {
            (false, false) => (f / (f - n), -n * f / (f - n)),
            (false, true) => (-n / (f - n), n * f / (f - n)),
            (true, false) => (1.0, -n),
            (true, true) => (0.0, n),
        };
        let to_clip = single(&[[x, 0.0, 0.0, 0.0], [0.0, y, 0.0, 0.0], [0.0, 0.0, a, 1.0], [0.0, 0.0, b, 0.0]]);
        let from_clip = single(&[[1.0 / x, 0.0, 0.0, 0.0], [0.0, 1.0 / y, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, 1.0, -a / b]]);
        if !to_clip.iter().chain(&from_clip).flatten().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self { to_clip, from_clip, near, far: far.min(FAR_LIMIT), fov, aspect: aspect as f32 })
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_maps_depth_and_inverts_clip_space() {
    let near = 0.2;
    for far in [900.0, f32::INFINITY, f32::MAX] {
        for inverted in [false, true] {
            let planes = if inverted { [far, near] } else { [near, far] };
            let projection = StreamlineProjection::new(planes, 1.0, [2560, 1080], inverted).unwrap();
            let m = projection.to_clip;
            let depth = |z: f32| m[2][2] + m[3][2] / z;
            let near_depth = if inverted { 1.0 } else { 0.0 };
            assert!((depth(near) - near_depth).abs() < 1e-6);
            assert!((depth(far) - (1.0 - near_depth)).abs() < 1e-6);
            assert!((m[1][1] / m[0][0] - 2560.0 / 1080.0).abs() < 1e-6);
            assert!(projection.far.is_finite());

            let to_double = |m: [[f32; 4]; 4]| m.map(|row| row.map(f64::from));
            let round_trip = mul(&to_double(m), &to_double(projection.from_clip));
            for (i, row) in round_trip.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    assert!((value - f64::from(i == j)).abs() < 1e-6);
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_rejects_invalid_inputs() {
    for planes in [[f32::NAN, 20.0], [1.0, f32::NAN], [1.0, 1.0], [0.0, 20.0], [f32::INFINITY; 2]] {
        assert!(StreamlineProjection::new(planes, 1.0, [1280, 720], true).is_none());
    }
    assert!(StreamlineProjection::new([1.0, 20.0], f32::INFINITY, [1280, 720], true).is_none());
    assert!(StreamlineProjection::new([1.0, 20.0], 1.0, [0, 720], true).is_none());
}

/// The inputs of the frame last submitted, taken (each frame's once), for
/// Streamline's frame generation. Consume the frame even with generation off.
pub(crate) fn for_streamline(enabled: bool) -> Option<ForStreamline> {
    let frame = streamline_frame(enabled);
    if frame.is_none() {
        // No frame given: the next one has no earlier camera.
        *held(&SL_EARLIER) = None;
    }
    frame
}

fn streamline_frame(enabled: bool) -> Option<ForStreamline> {
    let inputs = held(&SUBMITTED).take()?;
    if !enabled {
        return None;
    }
    for (size, (width, height, _)) in [inputs.render, inputs.vectors_size].into_iter().zip(inputs.copies.made_for) {
        if size.contains(&0) || u64::from(size[0]) > width || size[1] > height {
            return None;
        }
    }
    if !inputs.jitter.iter().chain(&inputs.vectors_scale).all(|v| v.is_finite()) {
        return None;
    }
    let Some(projection) = StreamlineProjection::new(inputs.planes, inputs.fov, inputs.render, inputs.depth_inverted) else {
        NO_CAMERA.fetch_add(1, Relaxed);
        return None;
    };
    let view = if streamline_without_camera() { None } else { inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) };
    let (camera, anew) = streamline_camera(held(&SL_EARLIER).replace(view), view);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    Some(ForStreamline {
        depth: inputs.copies.depth.clone(),
        vectors: inputs.copies.vectors.clone(),
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        projection,
        camera,
        jitter: inputs.jitter,
        vectors_scale: inputs.vectors_scale,
        reset: inputs.reset || anew,
        depth_inverted: inputs.depth_inverted,
        vectors_jittered: inputs.vectors_jittered,
        keep: Box::new(inputs.copies.clone()),
    })
}

impl ForStreamline {
    /// Whether the frame's constants are of the title's camera (else of the
    /// dispatch's projection alone, with identity clip-to-clip transforms).
    pub(crate) fn has_camera(&self) -> bool {
        self.camera.is_some()
    }

    /// Streamline's common constants of the frame. The title's vectors
    /// include the camera's motion (`camera_motion_included`); the camera
    /// itself is the title's when there is one ([`StreamlineCameraConstants::of`]).
    pub(crate) fn constants(&self, reset_history: bool) -> crate::slfg::abi::Constants {
        use crate::slfg::abi;
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        let camera = StreamlineCameraConstants::of(self.camera.as_ref(), &self.projection);
        let [right, up, forward, at] = camera.axes;
        abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: camera.to_clip,
            clip_to_camera_view: camera.from_clip,
            clip_to_lens_clip: IDENTITY,
            clip_to_prev_clip: camera.clip_to_prev_clip,
            prev_clip_to_clip: camera.prev_clip_to_clip,
            jitter_offset: self.jitter,
            mvec_scale: [0, 1].map(|i| scale(self.vectors_scale[i]) / self.vectors_size[i] as f32),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: at,
            camera_up: up,
            camera_right: right,
            camera_fwd: forward,
            camera_near: camera.near,
            camera_far: camera.far,
            camera_fov: camera.fov,
            camera_aspect_ratio: camera.aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(self.depth_inverted),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset || reset_history),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(self.vectors_jittered),
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}

#[cfg(test)]
mod streamline_camera_tests {
    use super::{Camera, IDENTITY, StreamlineCameraConstants, StreamlineProjection, View, streamline_camera};

    const NEAR: f32 = 0.2;
    const FAR: f32 = 900.0;
    const FOV_DEGREES: f32 = 60.0;

    /// A camera at `at`, turned by `yaw` radians about its up axis; the
    /// dispatch's depth inverted (its two planes swapped), as the title's.
    fn view(at: [f32; 3], yaw: f32) -> View {
        let (s, c) = yaw.sin_cos();
        let camera = Camera {
            matrix: [[c, 0.0, -s, 0.0], [0.0, 1.0, 0.0, 0.0], [s, 0.0, c, 0.0], [at[0], at[1], at[2], 1.0]],
            near: NEAR,
            far: FAR,
            fov_degrees: FOV_DEGREES,
            aspect: 16.0 / 9.0,
        };
        View::of_dispatch(&camera, [FAR, NEAR], FOV_DEGREES.to_radians(), true).expect("a camera")
    }

    fn projection() -> StreamlineProjection {
        StreamlineProjection::new([FAR, NEAR], FOV_DEGREES.to_radians(), [1280, 720], true).unwrap()
    }

    /// A point of the world in a view's clip space, divided.
    fn seen(view: &View, point: [f64; 3]) -> [f64; 3] {
        let p = [point[0], point[1], point[2], 1.0];
        let through = |m: &[[f64; 4]; 4], v: [f64; 4]| [0, 1, 2, 3].map(|j| (0..4).map(|k| v[k] * m[k][j]).sum::<f64>());
        let clip = through(&view.to_clip, through(&view.from_world, p));
        [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]]
    }

    fn through(m: &[[f32; 4]; 4], v: [f64; 3]) -> [f64; 3] {
        let p = [v[0], v[1], v[2], 1.0];
        let out = [0, 1, 2, 3].map(|j| (0..4).map(|k| p[k] * f64::from(m[k][j])).sum::<f64>());
        [out[0] / out[3], out[1] / out[3], out[2] / out[3]]
    }

    #[test]
    fn a_moving_camera_gives_streamline_the_transform_between_its_two_frames() {
        // #3838: a point at rest in the world, seen by a camera that moved
        // and turned between two frames.
        let (earlier, now) = (view([10.0, 2.0, 5.0], 0.10), view([10.6, 2.0, 4.1], 0.14));
        let (camera, anew) = streamline_camera(Some(Some(earlier)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_ne!(constants.clip_to_prev_clip, IDENTITY);
        let point = [12.0, 3.0, -20.0];
        let (was, is) = (seen(&earlier, point), seen(&now, point));
        assert!(is[0].abs() < 1.0 && is[1].abs() < 1.0 && (0.0..1.0).contains(&is[2]), "the point is in view: {is:?}");
        assert!((was[0] - is[0]).abs() > 0.01, "the point moved on screen");
        for (got, want) in through(&constants.clip_to_prev_clip, is).into_iter().zip(was) {
            assert!((got - want).abs() < 1e-3, "clip to earlier clip: {got} for {want}");
        }
        for (got, want) in through(&constants.prev_clip_to_clip, was).into_iter().zip(is) {
            assert!((got - want).abs() < 1e-3, "earlier clip to clip: {got} for {want}");
        }
        // The camera in the world, looking down its negative third axis.
        let [right, up, forward, at] = constants.axes;
        assert_eq!(at, [10.6, 2.0, 4.1]);
        assert_eq!(up, [0.0, 1.0, 0.0]);
        assert!((right[0] - 0.14f32.cos()).abs() < 1e-6 && (forward[2] + 0.14f32.cos()).abs() < 1e-6);
        assert_eq!(constants.to_clip[2][3], -1.0);
        assert_eq!((constants.near, constants.far), (NEAR, FAR));
    }

    #[test]
    fn a_camera_at_rest_gives_streamline_identities() {
        let now = view([1.0, 2.0, 3.0], 0.5);
        let (camera, anew) = streamline_camera(Some(Some(now)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        for (row, identity) in constants.clip_to_prev_clip.iter().zip(IDENTITY) {
            for (got, want) in row.iter().zip(identity) {
                assert!((got - want).abs() < 1e-4, "{:?}", constants.clip_to_prev_clip);
            }
        }
    }

    #[test]
    fn streamline_history_starts_anew_when_the_camera_comes_or_goes() {
        let now = view([0.0, 0.0, 0.0], 0.0);
        // The first frame after none: no earlier camera, identities, anew.
        let (camera, anew) = streamline_camera(None, Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        // The camera comes, and goes.
        let (camera, anew) = streamline_camera(Some(None), Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let (camera, anew) = streamline_camera(Some(Some(now)), None);
        assert!(anew && camera.is_none());
        // No camera on either frame: as before, nothing anew.
        let (camera, anew) = streamline_camera(Some(None), None);
        assert!(!anew && camera.is_none());
    }

    #[test]
    fn streamline_without_a_camera_gets_the_dispatch_projection_and_identities() {
        let projection = projection();
        let constants = StreamlineCameraConstants::of(None, &projection);
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        assert_eq!(constants.to_clip, projection.to_clip);
        assert_eq!(constants.from_clip, projection.from_clip);
        assert_eq!(constants.axes, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]);
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::{
        Duration, Instant, Shown, anchor_wait_cap, build_frame_schedule, clamp_step, fence_reached,
        pace_target_for_depth, parse_fg_pace_depth, smooth_gpu_interval,
    };

    #[test]
    fn pace_target_depth_and_env_parsing() {
        assert_eq!(parse_fg_pace_depth(None), 2);
        assert_eq!(parse_fg_pace_depth(Some("auto")), 2);
        assert_eq!(parse_fg_pace_depth(Some("2")), 2);
        assert_eq!(parse_fg_pace_depth(Some("1")), 1);
        assert_eq!(parse_fg_pace_depth(Some("strict")), 1);
        assert_eq!(parse_fg_pace_depth(Some("0")), 0);
        assert_eq!(parse_fg_pace_depth(Some("off")), 0);

        // Depth 2: Frame N-1 publishes gen_value - 1 so Frame N waits on Frame N-2.
        assert_eq!(pace_target_for_depth(0, 2), 0);
        assert_eq!(pace_target_for_depth(1, 2), 0);
        assert_eq!(pace_target_for_depth(2, 2), 1);
        assert_eq!(pace_target_for_depth(100, 2), 99);
        // Depth 1: Frame N-1 publishes gen_value so Frame N waits on Frame N-1.
        assert_eq!(pace_target_for_depth(1, 1), 1);
        assert_eq!(pace_target_for_depth(100, 1), 100);
        // Depth 0: disabled.
        assert_eq!(pace_target_for_depth(100, 0), 0);
    }

    #[test]
    fn fence_reached_rejects_device_removed_sentinel() {
        assert!(fence_reached(0, 0));
        assert!(fence_reached(5, 5));
        assert!(fence_reached(6, 5));
        assert!(!fence_reached(4, 5));
        assert!(!fence_reached(u64::MAX, 5));
        assert!(!fence_reached(u64::MAX, 0));
    }

    #[test]
    fn gpu_interval_ema_and_even_frame_schedule() {
        let t0 = Instant::now();
        assert_eq!(smooth_gpu_interval(Duration::from_millis(33), None, t0), Duration::from_millis(33));
        let mut interval = Duration::from_millis(33);
        let mut last = t0;
        for _ in 0..20 {
            let now = last + Duration::from_millis(20);
            interval = smooth_gpu_interval(interval, Some(last), now);
            last = now;
        }
        assert!(
            interval >= Duration::from_millis(19) && interval <= Duration::from_millis(21),
            "expected ~20 ms after convergence, got {interval:?}"
        );
        let sched_2x = build_frame_schedule(t0, Duration::from_millis(20), 1);
        assert_eq!(sched_2x.len(), 1);
        assert!(sched_2x[0].1 == Shown::Kept);
        assert_eq!(sched_2x[0].0.duration_since(t0), Duration::from_millis(10));
        let sched_4x = build_frame_schedule(t0, Duration::from_millis(40), 3);
        assert_eq!(sched_4x.len(), 3);
        assert!(sched_4x[0].1 == Shown::Generated(1));
        assert_eq!(sched_4x[0].0.duration_since(t0), Duration::from_millis(10));
        assert!(sched_4x[1].1 == Shown::Generated(2));
        assert_eq!(sched_4x[1].0.duration_since(t0), Duration::from_millis(20));
        assert!(sched_4x[2].1 == Shown::Kept);
        assert_eq!(sched_4x[2].0.duration_since(t0), Duration::from_millis(30));
    }

    #[test]
    fn clamp_step_bounds_low_fps_and_spikes() {
        assert_eq!(clamp_step(Duration::from_millis(1)), Duration::from_millis(4));
        assert_eq!(clamp_step(Duration::from_micros(33_333)), Duration::from_micros(33_333));
        assert_eq!(clamp_step(Duration::from_micros(66_667)), Duration::from_micros(66_667));
        assert_eq!(clamp_step(Duration::from_millis(120)), Duration::from_millis(120));
        assert_eq!(clamp_step(Duration::from_millis(250)), Duration::from_millis(160));
    }

    #[test]
    fn smooth_gpu_interval_dampens_single_frame_spikes() {
        let t0 = Instant::now();
        let base = Duration::from_millis(33);
        // A single 120 ms streaming hitch is slew-limited to 1.5x (49.5 ms), so
        // EMA only nudges ~37 ms instead of jumping to 55+ ms and cascading drops.
        let after_spike = smooth_gpu_interval(base, Some(t0), t0 + Duration::from_millis(120));
        assert!(
            after_spike <= Duration::from_millis(38),
            "single spike distorted EMA too far: {after_spike:?}"
        );
        // Sustained genuine step change (50 ms) still converges smoothly in ~6 frames.
        let mut interval = base;
        let mut last = t0;
        for _ in 0..10 {
            let now = last + Duration::from_millis(50);
            interval = smooth_gpu_interval(interval, Some(last), now);
            last = now;
        }
        assert!(
            interval >= Duration::from_millis(47) && interval <= Duration::from_millis(51),
            "expected convergence to ~50 ms, got {interval:?}"
        );
    }

    #[test]
    fn anchor_wait_cap_keeps_kept_before_next_present() {
        // 15 FPS (~66.7 ms), 30 FPS (~33.3 ms), 60 FPS (~16.7 ms), and clamped 160 ms.
        for interval in [
            Duration::from_micros(16_667),
            Duration::from_micros(33_333),
            Duration::from_micros(66_667),
            Duration::from_millis(160),
        ] {
            for each in 1..=3 {
                let step = interval / (each + 1);
                let cap = anchor_wait_cap(interval, each);
                let kept_at = step * each + cap;
                assert!(
                    kept_at < interval,
                    "each={each} interval={interval:?}: kept_at={kept_at:?} must stay < interval"
                );
                assert!(cap > Duration::ZERO, "each={each} interval={interval:?}: cap must be positive");
            }
        }
        // Verify concrete 2x caps at 15 FPS and 30 FPS (slot - 1 ms margin).
        assert_eq!(anchor_wait_cap(Duration::from_millis(66), 1), Duration::from_millis(32));
        assert_eq!(anchor_wait_cap(Duration::from_millis(34), 1), Duration::from_millis(16));
        // At 4x (each=3), cap stays below 1/4 interval so 4x never overflows the next present.
        assert_eq!(anchor_wait_cap(Duration::from_millis(64), 3), Duration::from_millis(15));
    }
}

fn feature_fits(existing: &Made, wanted: &Made) -> bool {
    if wanted.generator == Generator::Mvfg {
        existing.generator == wanted.generator
            && existing.picture == wanted.picture
            && existing.flags == wanted.flags
            && wanted.render[0] <= existing.render[0]
            && wanted.render[1] <= existing.render[1]
    } else {
        existing == wanted
    }
}

fn hudless_bare_fits(hudless: &ID3D12Resource, kept: &ID3D12Resource) -> bool {
    if !crate::mvfg::interface_ready() {
        return false;
    }
    // SAFETY: live D3D12 resources from the active frame.
    let (a, b) = unsafe { (hudless.GetDesc(), kept.GetDesc()) };
    (a.Width, a.Height, a.Format) == (b.Width, b.Height, b.Format)
}

/// Maps an sRGB backbuffer format to its matching UAV-compatible non-sRGB view format.
fn uav_clear_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

/// Paints unwritten letterbox `bars` onto every generated UAV texture directly on a
/// `COMPUTE` command list via `ClearUnorderedAccessViewFloat`, keeping `outputs` in
/// `UNORDERED_ACCESS` with zero graphics-queue fallback.
unsafe fn repaint_bars_uav(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    clear: &UavBarClear,
    ring_slot: usize,
    outputs: &[ID3D12Resource],
    format: DXGI_FORMAT,
    bars: &[windows::Win32::Foundation::RECT],
    barrier_after: bool,
) {
    debug_assert!(outputs.len() <= MOST_GENERATED as usize);
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: uav_clear_format(format),
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    let uav_barrier = [D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    }];
    let base = ring_slot * MOST_GENERATED as usize;
    // SAFETY: live compute/direct list, outputs already in UNORDERED_ACCESS, dedicated ring-indexed heaps.
    unsafe {
        list.ResourceBarrier(&uav_barrier);
        list.SetDescriptorHeaps(&[Some(clear.gpu_heap.clone())]);
        let cpu_start = clear.cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let gpu_cpu_start = clear.gpu_heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let gpu_start = clear.gpu_heap.GetGPUDescriptorHandleForHeapStart().ptr;
        for (i, g) in outputs.iter().enumerate() {
            let offset = (base + i) * clear.stride;
            let cpu_h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start + offset };
            let gpu_cpu_h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: gpu_cpu_start + offset };
            let gpu_h = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_start + offset as u64 };
            host.device.CreateUnorderedAccessView(g, None, Some(&uav_desc), cpu_h);
            host.device.CreateUnorderedAccessView(g, None, Some(&uav_desc), gpu_cpu_h);
            list.ClearUnorderedAccessViewFloat(gpu_h, cpu_h, g, &[0.0, 0.0, 0.0, 1.0], bars);
        }
        if barrier_after {
            list.ResourceBarrier(&uav_barrier);
        }
    }
}

/// Paints unwritten letterbox `bars` onto every generated texture via `ClearRenderTargetView`,
/// leaving each resource in `end_state` (`UNORDERED_ACCESS` before `mvfg::interface`, or
/// `RENDER_TARGET` when transitioning directly to `PICTURE_REST`).
unsafe fn repaint_bars(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    outputs: &[ID3D12Resource],
    bars: &[windows::Win32::Foundation::RECT],
    end_state: D3D12_RESOURCE_STATES,
) {
    debug_assert!(outputs.len() <= MOST_GENERATED as usize);
    for (i, g) in outputs.iter().enumerate() {
        // SAFETY: live command list, output texture in UAV state, and dedicated host RTV slot.
        unsafe {
            list.ResourceBarrier(&[transition(
                g,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            let rtv = host.rtv(i as u32, Some(g), None);
            list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 1.0], Some(bars));
            if end_state != D3D12_RESOURCE_STATE_RENDER_TARGET {
                list.ResourceBarrier(&[transition(g, D3D12_RESOURCE_STATE_RENDER_TARGET, end_state)]);
            }
        }
    }
}

#[cfg(test)]
mod mvfg_reuse_tests {
    use super::{Generator, Made, feature_fits};

    #[test]
    fn mvfg_reuses_context_when_vectors_size_shrinks_and_rebuilds_on_growth() {
        let base = Made {
            generator: Generator::Mvfg,
            picture: (3840, 2160, 28),
            render: [2560, 1440],
            flags: 0,
        };
        // Shrinking or equal vector dimensions fit existing pyramid context.
        assert!(feature_fits(&base, &base));
        assert!(feature_fits(&base, &Made { render: [1920, 1080], ..base }));
        // Expanding either axis requires rebuilding the MVFG context.
        assert!(!feature_fits(&base, &Made { render: [2561, 1440], ..base }));
        assert!(!feature_fits(&base, &Made { render: [2560, 1441], ..base }));
        // Output resolution or format changes still force rebuild.
        assert!(!feature_fits(&base, &Made { picture: (2560, 1440, 28), ..base }));
        // Non-MVFG generators require exact match.
        let dlss = Made { generator: Generator::Dlss, ..base };
        assert!(!feature_fits(&dlss, &Made { render: [1920, 1080], ..dlss }));
    }
}

#[cfg(test)]
mod card_time_tests {
    use super::{CARD_KEPT, CARD_SHOWN, Generator, ran_in_order};

    /// The card's time is summed by a mark's name: two kinds of work under
    /// one name are one row, and a name changed changes the rows a report
    /// is read by.
    #[test]
    fn each_generator_and_each_list_of_ours_has_a_card_name_of_its_own() {
        let mut names: Vec<&str> = Generator::ALL.iter().map(|g| g.card_name()).collect();
        names.extend([CARD_KEPT, CARD_SHOWN]);
        let wanted = [
            "layer: DLSS frame generation",
            "layer: FSR frame generation",
            "layer: MVFG frame generation",
            "layer: DittoSR frame generation",
            "layer: xess-cuda frame generation",
            "layer: frame generation's copies of the title's picture",
            "layer: frame generation's pictures into the window",
        ];
        assert_eq!(names, wanted);
    }

    /// The profiler's row takes zones in the order the card ran them.
    #[test]
    fn lists_that_have_run_land_in_the_order_they_ran() {
        // By place: run fifth, never run, run third, still to run, run fourth.
        let sent = [5, 0, 3, 7, 4];
        assert_eq!(ran_in_order(sent.into_iter(), 6), [2, 4, 0]);
        assert_eq!(ran_in_order(sent.into_iter(), 7), [2, 4, 0, 3]);
        assert_eq!(ran_in_order(sent.into_iter(), 2), [0usize; 0]);
    }

    #[test]
    fn async_gen_env_parses_compute_direct_and_off() {
        use super::{AsyncGenMode, parse_async_gen};
        assert_eq!(parse_async_gen(None), AsyncGenMode::Compute);
        assert_eq!(parse_async_gen(Some("compute")), AsyncGenMode::Compute);
        assert_eq!(parse_async_gen(Some("1")), AsyncGenMode::Compute);
        assert_eq!(parse_async_gen(Some("direct")), AsyncGenMode::Direct);
        for off in ["0", "off", "false", "no", " OFF "] {
            assert_eq!(parse_async_gen(Some(off)), AsyncGenMode::Off, "{off:?}");
        }
    }

    #[test]
    fn uav_clear_format_strips_srgb_and_preserves_linear() {
        use super::uav_clear_format;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        };
        assert_eq!(uav_clear_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(uav_clear_format(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB), DXGI_FORMAT_B8G8R8A8_UNORM);
        assert_eq!(uav_clear_format(DXGI_FORMAT_R8G8B8A8_UNORM), DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(uav_clear_format(DXGI_FORMAT_R16G16B16A16_FLOAT), DXGI_FORMAT_R16G16B16A16_FLOAT);
    }
}
