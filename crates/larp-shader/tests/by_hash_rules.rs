//! The rules by hash of single programs, read from their data files as
//! `emit::by_hash` reads them (`include!`).
//!
//! Here, not in `src/emit/by_hash.rs`: that file is among the translator's
//! sources (`larp_shader::sources`), and a test added to it would change the
//! key of every kept translation. The data files are not.

/// The names the entries of `WHOLE` give their rule by (`by_hash::Rule`,
/// which is the crate's own).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rule {
    WaveWide,
    LanePairs,
    ConsoleBranches,
    WaveWideMade,
    LocalWaves,
}

const WHOLE: &[(u64, Rule)] = include!("../src/emit/by_hash/whole.rs");
const STRIPPED_GONE: &[u64] = include!("../src/emit/by_hash/stripped_gone.rs");

/// The tiled shadow programs of see-through casters: on a host of 32-lane
/// waves, in lane pairs before any other form (their stripped form, the two
/// host waves exchanging, stands as 16 x 16-pixel stair steps on NVIDIA), and
/// never in their stripped form. `by_hash::rule_of` is `WHOLE`'s first entry
/// for the hash.
#[test]
fn see_through_tiled_shadows_are_lane_pairs() {
    let programs: [(u64, &str); 3] = [
        (0xab54_55fc_6abb_804f, "CS_ShadowRenderTiledCascadesAlpha"),
        (0x31d7_0320_7b51_549a, "CS_ShadowRenderTiledMiscAlpha"),
        (0x1d44_a723_bdeb_bf27, "CS_ShadowRenderTiledMiscHairAlpha"),
    ];
    for (hash, name) in programs {
        let rule = WHOLE.iter().find(|e| e.0 == hash).map(|e| e.1);
        assert_eq!(rule, Some(Rule::LanePairs), "{name} ({hash:016x})");
        assert!(
            STRIPPED_GONE.contains(&hash),
            "{name} ({hash:016x}): its stripped form is not gone"
        );
    }
}

// As in emit::by_hash, use the spans that actually reach the translator. Avoid
// shipping a copy of the title's program as a test fixture.
#[cfg(windows)]
mod reflection_sites {
    struct Code {
        len: usize,
        fnv: u64,
        from: usize,
        to: usize,
        every_host: bool,
        words: &'static [u32],
    }

    const DEFRAG_SCAN: &[u32] = include!("../src/emit/by_hash/defrag_scan.rs");
    const CODE: &[Code] = include!("../src/emit/by_hash/code.rs");

    #[test]
    fn phase_override_returns_to_the_original_rate_tests() {
        let spans: Vec<_> = CODE.iter().filter(|r| r.fnv == 0xeb2a_d04b_8505_73f6).collect();
        assert_eq!(spans.len(), 2);
        let (entry, body) = (spans[0], spans[1]);
        for span in &spans {
            assert_eq!(span.len, 3456);
            assert!(span.every_host);
            assert_eq!(span.to - span.from, span.words.len() * 4);
            assert!(span.to <= span.len);
        }
        let destination = |pc: usize, w: u32| {
            assert_eq!(w >> 16, 0xbf82);
            (pc as i32 + 4 + 4 * i32::from(w as i16)) as usize
        };
        assert_eq!((entry.from, entry.to), (0x9b4, 0x9b8));
        assert_eq!(destination(entry.from, entry.words[0]), body.from);
        assert_eq!(body.from, 0xcc4);
        assert_eq!(destination(body.to - 4, *body.words.last().unwrap()), 0x9c4);
        assert_eq!((body.words[12], body.words[15]), (1920f32.to_bits(), 1088f32.to_bits()));
    }

    #[test]
    fn phase_changes_preserve_local_budget_and_coverage() {
        // Uniform-rate interiors must retain the original counts. Boundary
        // cells may contain different rates and cannot make that guarantee.
        for y in (0..4u32).step_by(2) {
            for x in (0..8u32).step_by(2) {
                let mut visits = [0; 4];
                for frame in 0..16 {
                    let mut count = [0; 4];
                    for (lane, visits) in visits.iter_mut().enumerate() {
                        let i = x + (lane as u32 & 1);
                        let j = y + (lane as u32 >> 1);
                        let k = (frame + (((i >> 1) ^ (j & 2)) & 3)) >> 2;
                        let u = (i ^ k ^ (k >> 1)) & 1;
                        let v = (j ^ (k >> 1)) & 1;
                        let selected = [u | v == 0, u == v, u | v != 0, true];
                        for (n, yes) in count.iter_mut().zip(selected) {
                            *n += u32::from(yes);
                        }
                        *visits += u32::from(selected[0]);
                    }
                    assert_eq!(count, [1, 2, 3, 4]);
                }
                assert_eq!(visits, [4; 4]);
            }
        }
    }
}
