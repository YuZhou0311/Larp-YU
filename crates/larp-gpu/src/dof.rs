//! The title's depth of field, as its programs name it ([`PROGRAMS`]), and the
//! live bypass switch (`LARP_DOF` / F10 `depth_of_field`, issue #446).
//!
//! Two forms of the effect exist in build 1.0.2.1:
//! - compute: lens ([`Role::Focus`], [`Role::Lens`]), 8x8 tile CoC classification
//!   ([`Role::Classify`]: `CS_TileClassificationDownsample8x8` /
//!   `CS_DOF2TileClassificationDownsample8x8`), neighborhood 3x3 / boundary
//!   classification into tile lists (`u9`..`u11`), prefilter, bokeh blur, and
//!   composite (`CS_Composite` / `CS_SkipComposite`) writing `u7`;
//! - pixel: downsample, tile classify, prefilter, blur, and `PS_Composite` /
//!   `PS_CompositeIndirectDrawBlend`.
//!
//! When depth of field is disabled (`LARP_DOF=0` or F10 `depth_of_field = off`):
//! - `CS_TileClassificationDownsample8x8` (`317f9d22d946ff2e`) and
//!   `CS_DOF2TileClassificationDownsample8x8` (`291822a279c07067`) run an
//!   alternate PSO that writes `(0, 0, 0, 0)` CoC per tile. Downstream
//!   neighborhood classification sees `maxAbsCoC = 0 <= threshold`, routing 100%
//!   of tiles to the title's own `CS_SkipComposite` (unblurred `t80` -> `u7`)
//!   while prefilter/blur/composite dispatch 0 threadgroups.
//! - `CS_Composite` (`8bdf68156179f2a0`) and `PS_Composite` (`fc1d3a0b71275bae`)
//!   also carry unblurred `t80` passthrough PSOs as a safety net (including the
//!   frame on which the player toggles the switch live in F10).
//! - `PS_CompositeIndirectDrawBlend` (`456f02b52910aabc`) is skipped cleanly.
//!
//! The temporal resolve variants ([`Role::AwareResolve`]) are never dropped or
//! altered.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Override from `settings.rs`: 0 = unset (use `LARP_DOF`), 1 = off, 2 = on.
static ASKED_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// Bitmask of overridden DoF passes that have actually executed while disabled.
static APPLIED_MASK: AtomicU8 = AtomicU8::new(0);

fn parse_flag(value: &str) -> Option<bool> {
    let t = value.trim();
    if t.eq_ignore_ascii_case("1")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("yes")
    {
        Some(true)
    } else if t.eq_ignore_ascii_case("0")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("no")
    {
        Some(false)
    } else {
        None
    }
}

/// Sets the layer's depth-of-field preference from `settings.ini` / F10 menu
/// (`None` falls back to `LARP_DOF` or enabled by default). Takes effect on the
/// next frame without restarting.
pub fn ask(on: Option<bool>) {
    let code = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    ASKED_OVERRIDE.store(code, Relaxed);
}

/// Whether the title's depth of field is enabled (default `true`).
pub fn enabled() -> bool {
    match ASKED_OVERRIDE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("LARP_DOF").ok().and_then(|v| parse_flag(&v)).unwrap_or(true),
    }
}

/// Whether the title's depth of field should be bypassed.
#[inline]
pub fn disabled() -> bool {
    !enabled()
}

/// One-line status for the F10 settings menu.
pub fn status() -> String {
    if enabled() {
        "On (title's depth of field active).".to_owned()
    } else if APPLIED_MASK.load(Relaxed) != 0 {
        "Off (depth of field bypassed).".to_owned()
    } else {
        "Off (waiting for depth-of-field pass).".to_owned()
    }
}

/// How a DoF program is bypassed when [`disabled`] is true.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Override {
    /// Writes `(0, 0, 0, 0)` tile CoC so downstream classification routes all
    /// tiles to `CS_SkipComposite` and skips blur work.
    ZeroTileCoC,
    /// Passthrough `CS_Composite` copying unblurred `t80` to `u7`.
    CsCompositePassthrough,
    /// Passthrough `PS_Composite` copying unblurred `t80` to `SV_Target0`.
    PsCompositePassthrough,
    /// Drops the blended indirect overlay (`PS_CompositeIndirectDrawBlend`).
    SkipDraw,
}

/// The DoF bypass rule for `hash` (16 lower-case hex digits), if any.
pub(crate) fn override_for(hash: &str) -> Option<(&'static str, Override)> {
    match hash {
        "317f9d22d946ff2e" => Some(("317f9d22d946ff2e", Override::ZeroTileCoC)),
        "291822a279c07067" => Some(("291822a279c07067", Override::ZeroTileCoC)),
        "8bdf68156179f2a0" => Some(("8bdf68156179f2a0", Override::CsCompositePassthrough)),
        "fc1d3a0b71275bae" => Some(("fc1d3a0b71275bae", Override::PsCompositePassthrough)),
        "456f02b52910aabc" => Some(("456f02b52910aabc", Override::SkipDraw)),
        _ => None,
    }
}

fn applied_bit(hash: &str) -> u8 {
    match hash {
        "317f9d22d946ff2e" => 1 << 0,
        "291822a279c07067" => 1 << 1,
        "8bdf68156179f2a0" => 1 << 2,
        "fc1d3a0b71275bae" => 1 << 3,
        "456f02b52910aabc" => 1 << 4,
        _ => 1 << 5,
    }
}

/// Notes that a DoF-off bypass executed for `hash`, logging once per pass.
#[inline]
pub(crate) fn note_applied(hash: &'static str, kind: Override) {
    let bit = applied_bit(hash);
    if (APPLIED_MASK.load(Relaxed) & bit) != 0 {
        return;
    }
    if (APPLIED_MASK.fetch_or(bit, Relaxed) & bit) == 0 {
        let name = program(hash).map_or(hash, |p| p.name);
        tracing::info!(hash, name, ?kind, "dof: disabled, bypassing depth-of-field pass");
    }
}

/// Compiled SM 6.6 DXIL container for `kind` matching the active view heap size
/// (1M or 2M slots). `None` for [`Override::SkipDraw`].
#[cfg(windows)]
pub(crate) fn dxil(kind: Override) -> Option<&'static [u8]> {
    let wide = larp_shader::emit::view_heap_limit() == (1 << 21) - 1;
    dxil_for_heap(kind, wide)
}

#[cfg(windows)]
fn dxil_for_heap(kind: Override, wide: bool) -> Option<&'static [u8]> {
    match (kind, wide) {
        (Override::ZeroTileCoC, false) => Some(include_bytes!(concat!(env!("OUT_DIR"), "/dof_zero_tile.1m.dxil"))),
        (Override::ZeroTileCoC, true) => Some(include_bytes!(concat!(env!("OUT_DIR"), "/dof_zero_tile.2m.dxil"))),
        (Override::CsCompositePassthrough, false) => {
            Some(include_bytes!(concat!(env!("OUT_DIR"), "/dof_cs_composite.1m.dxil")))
        }
        (Override::CsCompositePassthrough, true) => {
            Some(include_bytes!(concat!(env!("OUT_DIR"), "/dof_cs_composite.2m.dxil")))
        }
        (Override::PsCompositePassthrough, false) => {
            Some(include_bytes!(concat!(env!("OUT_DIR"), "/dof_ps_composite.1m.dxil")))
        }
        (Override::PsCompositePassthrough, true) => {
            Some(include_bytes!(concat!(env!("OUT_DIR"), "/dof_ps_composite.2m.dxil")))
        }
        (Override::SkipDraw, _) => None,
    }
}

/// What a program of the effect does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// The autofocus: the scene's depth reduced to a focus distance.
    Focus,
    /// The lens parameters the other passes read.
    Lens,
    /// Depth, or colour with the circle of confusion, at the blur's size.
    Downsample,
    /// Tiles classed for the passes after it.
    Classify,
    /// The reset of the buffers the classing fills.
    Args,
    Prefilter,
    /// By its name, what runs where the prefilter is skipped.
    SkipPrefilter,
    Blur,
    /// The blur put over the scene's colour.
    Composite,
    /// By its name, what runs where the composite is skipped.
    SkipComposite,
    /// The temporal resolve of a frame with the effect: not a pass of it.
    AwareResolve,
}

/// A program of the effect: the first 16 digits of its container's hash
/// (as the layer prints it), its stage as the layer names it, and the
/// title's name for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Program {
    pub hash: &'static str,
    pub stage: &'static str,
    pub name: &'static str,
    pub role: Role,
}

const fn p(hash: &'static str, name: &'static str, role: Role) -> Program {
    let stage = match name.as_bytes()[0] {
        b'C' => "compute",
        _ => "pixel",
    };
    Program { hash, stage, name, role }
}

/// The programs of build 1.0.2.1, in the order the title creates them.
pub const PROGRAMS: &[Program] = &[
    p("4996d173208d83eb", "CS_AutofocusSceneDepthScanInitialReduction_cac01a67", Role::Focus),
    p("c3ed1564a33b2649", "CS_AutofocusSceneDepthScanFinalReduction_a00a21f4", Role::Focus),
    p("2bfdc19dc1f25b3a", "CS_ComputeLensParameters_42442947", Role::Lens),
    p("317f9d22d946ff2e", "CS_TileClassificationDownsample8x8_3a39267b", Role::Classify),
    p("291822a279c07067", "CS_DOF2TileClassificationDownsample8x8_3a39267b", Role::Classify),
    p("6aa0d2e1c65940f3", "CS_TileClassificationDownsample3x3_202d41a7", Role::Classify),
    p("2b17036bf3a1d615", "CS_TileClassificationNeighborhood3x3_f310e022", Role::Classify),
    p(
        "f83f0ca30c60c3ac",
        "CS_TileClassificationNeighborhood3x3WithLookingGlassMask_f310e022",
        Role::Classify,
    ),
    p("f8a6133bfedc5759", "CS_TileClassificationNeighborhoodBoundary_38d976c4", Role::Classify),
    p("625d0224090f4914", "CS_PrefilterColor_ff3b9f16", Role::Prefilter),
    p(
        "445c61b3089eb8f0",
        "CS_TileClassificationNeighborhoodBoundaryWithLookingGlassMask_38d976c4",
        Role::Classify,
    ),
    p("44fdeb707f882b7d", "CS_PrefilterBoundaryColor_2f0c1193", Role::Prefilter),
    p("eeed5064d5ad1c77", "CS_PrefilterColorFullRes_ff3b9f16", Role::Prefilter),
    p("2d6aa72e59ad512f", "CS_PrefilterBoundaryColorFullRes_2f0c1193", Role::Prefilter),
    p("3e899614f7e93280", "CS_SkipPrefilterColor_396b0e7d", Role::SkipPrefilter),
    p("71a05a51672e23a0", "CS_SimpleMainBlur_84889d4c", Role::Blur),
    p("03c01507703d7449", "CS_MainBlur_446b3af2", Role::Blur),
    p("0e0a8a266fe79a4a", "CS_SkipComposite_a818a0ae", Role::SkipComposite),
    p("e080e6a7cfb63a5b", "CS_ResetIndirectArgsBuffer_6615455a", Role::Args),
    p("8bdf68156179f2a0", "CS_Composite_19260497", Role::Composite),
    p("83d6b67393c1aa6d", "CS_SceneColorTemporalResolveDOFAware_ecd3fb1f", Role::AwareResolve),
    p(
        "857144d087e8dbcb",
        "CS_SceneColorTemporalResolveWithLumaDOFAware_ecd3fb1f",
        Role::AwareResolve,
    ),
    p(
        "c89f7bd38af4f529",
        "CS_SceneColorTemporalResolveDualOutputDOFAware_ecd3fb1f",
        Role::AwareResolve,
    ),
    p(
        "b2b1ea29bc3987db",
        "CS_SceneColorTemporalResolveDualOutputWithLumaDOFAware_ecd3fb1f",
        Role::AwareResolve,
    ),
    p("2d4c9dc7640457e3", "PS_DownsampleDepth_03f5dec9", Role::Downsample),
    p("121bc9395ebef4c4", "PS_CopyDepth_03f5dec9", Role::Downsample),
    p("f987c56098b9faff", "PS_DownsampleColorAndCoC_2b2010b8", Role::Downsample),
    p("4786c6423491f17d", "PS_CopyColorAndCoC_c03c8b08", Role::Downsample),
    p("1dca253e4b0cc674", "PS_ClassificationTileDownsampleHorizontal_1ee0b30c", Role::Classify),
    p("6fb761d66618176d", "PS_ClassificationTileDownsampleVertical_48d51892", Role::Classify),
    p("d3a69677311a5eae", "PS_ClassificationTileNeighborhood_48d51892", Role::Classify),
    p("517d613c209f134e", "PS_PrefilterColor_dc42531a", Role::Prefilter),
    p("fa656998b7943391", "PS_PrefilterColorFullRes_dc42531a", Role::Prefilter),
    p("b8f550455b003db7", "PS_MainBlur_63780026", Role::Blur),
    p("fc1d3a0b71275bae", "PS_Composite_1c84c9be", Role::Composite),
    p("456f02b52910aabc", "PS_CompositeIndirectDrawBlend_b2bfd10d", Role::Composite),
];

/// The effect's program with this hash (16 lower-case hex digits), if it
/// is one.
pub fn program(hash: &str) -> Option<&'static Program> {
    PROGRAMS.iter().find(|p| p.hash == hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_program_is_listed_once_by_a_hash_the_layer_prints() {
        for (i, p) in PROGRAMS.iter().enumerate() {
            let hex = p.hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
            assert!(p.hash.len() == 16 && hex, "{}", p.name);
            let twice = PROGRAMS[..i].iter().any(|q| q.hash == p.hash || q.name == p.name);
            assert!(!twice, "{}", p.name);
            assert_eq!(program(p.hash), Some(p));
        }
    }

    #[test]
    fn the_stage_is_the_one_the_titles_name_begins_with() {
        for p in PROGRAMS {
            let stage = if p.name.starts_with("CS_") {
                "compute"
            } else if p.name.starts_with("PS_") {
                "pixel"
            } else {
                panic!("{}: neither a compute nor a pixel program", p.name)
            };
            assert_eq!(p.stage, stage, "{}", p.name);
        }
    }

    /// The stand-ins exist for the compute form alone, one each, beside one
    /// composite: what a switch would put in whose place.
    #[test]
    fn the_compute_form_has_one_composite_and_the_titles_two_stand_ins() {
        let of = |role: Role| -> Vec<&'static str> {
            let compute = PROGRAMS.iter().filter(|p| p.role == role && p.stage == "compute");
            compute.map(|p| p.hash).collect()
        };
        assert_eq!(of(Role::Composite), ["8bdf68156179f2a0"]);
        assert_eq!(of(Role::SkipComposite), ["0e0a8a266fe79a4a"]);
        assert_eq!(of(Role::SkipPrefilter), ["3e899614f7e93280"]);
        for p in PROGRAMS {
            if matches!(p.role, Role::SkipComposite | Role::SkipPrefilter) {
                assert_eq!(p.stage, "compute", "{}", p.name);
            }
        }
    }

    /// The picture's own composite (`PS_Composite_97148495`, which the layer
    /// replaces) shares a name with the effect's and is not one of its
    /// passes; nor is any program the layer replaces.
    #[test]
    fn other_programs_are_not_the_effects() {
        assert_eq!(program("7c649c422f6208e4"), None);
        assert_eq!(program("a1bf269d5b19f025"), None);
        assert_eq!(program("8BDF68156179F2A0"), None);
        assert_eq!(program(""), None);
    }

    #[test]
    fn overrides_match_known_dof_programs_and_skip_temporal_resolve() {
        assert_eq!(override_for("317f9d22d946ff2e"), Some(("317f9d22d946ff2e", Override::ZeroTileCoC)));
        assert_eq!(override_for("291822a279c07067"), Some(("291822a279c07067", Override::ZeroTileCoC)));
        assert_eq!(
            override_for("8bdf68156179f2a0"),
            Some(("8bdf68156179f2a0", Override::CsCompositePassthrough))
        );
        assert_eq!(
            override_for("fc1d3a0b71275bae"),
            Some(("fc1d3a0b71275bae", Override::PsCompositePassthrough))
        );
        assert_eq!(override_for("456f02b52910aabc"), Some(("456f02b52910aabc", Override::SkipDraw)));
        // Every overridden hash must belong to PROGRAMS and never to AwareResolve.
        for hash in [
            "317f9d22d946ff2e",
            "291822a279c07067",
            "8bdf68156179f2a0",
            "fc1d3a0b71275bae",
            "456f02b52910aabc",
        ] {
            let p = program(hash).expect("overridden hash listed in PROGRAMS");
            assert_ne!(p.role, Role::AwareResolve);
        }
        for p in PROGRAMS.iter().filter(|p| p.role == Role::AwareResolve) {
            assert_eq!(override_for(p.hash), None, "temporal resolve must never be overridden: {}", p.name);
        }
    }

    #[test]
    fn ask_override_toggles_enabled_and_disabled() {
        let _guard = ASKED_OVERRIDE.load(Relaxed);
        ask(Some(false));
        assert!(!enabled());
        assert!(disabled());
        ask(Some(true));
        assert!(enabled());
        assert!(!disabled());
        ask(None);
        ASKED_OVERRIDE.store(_guard, Relaxed);
    }

    #[cfg(windows)]
    #[test]
    fn embedded_dxil_containers_are_valid_signed_and_match_stage() {
        use larp_shader::{Container, DxilProgram, FourCC, ShaderKind};
        let cases = [
            (Override::ZeroTileCoC, ShaderKind::Compute),
            (Override::CsCompositePassthrough, ShaderKind::Compute),
            (Override::PsCompositePassthrough, ShaderKind::Pixel),
        ];
        for (kind, expected_stage) in cases {
            for wide in [false, true] {
                let bytes = dxil_for_heap(kind, wide).expect("DXIL bytes");
                let c = Container::parse(bytes).expect("valid DXBC container");
                assert_eq!(c.size, bytes.len());
                assert!(c.part(FourCC::RTS0).is_none(), "must share host root signature");
                let part = c.part(FourCC::DXIL).expect("DXIL part");
                let prog = DxilProgram::parse(part.data).expect("valid DXIL bitcode");
                assert_eq!(prog.kind, expected_stage);
                assert_eq!(
                    bytes[4..20],
                    larp_shader::emit::container_digest(bytes),
                    "DXBC container digest must be valid for {kind:?} wide={wide}"
                );
            }
        }
        assert!(dxil_for_heap(Override::SkipDraw, false).is_none());
    }
}
