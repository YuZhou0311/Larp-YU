//! Opt-in, offline-linked MS/PS variants for the NVIDIA 1M heap profile.
//! Both original translations still supply their binding plans. The packer only
//! rewrites the interpolator interface. Pin the *entire* input and output pairs
//! to that verification, including the PS replacement and the MS compiler build.
//! Never replace a shared single-stage translation: it can have other consumers.
use std::collections::HashSet;
use std::io::Read;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use super::Shader;
use larp_shader::emit;

struct Link {
    source: [&'static str; 2],
    baseline: [&'static str; 2],
    packed: [&'static str; 2],
    loaded: OnceLock<Option<Variant>>,
}

static LINKS: [Link; 2] = [
    Link {
        source: [
            "adc5c689b0552cc2e68bbcb196db73b24cfdeed06ecdaa221c975f785c7d5356",
            "64ea0f3428db6a24bd5312e2985ad11d88f93f1832dbad2449e817f64912aa7f",
        ],
        baseline: [
            "475176d6b494ca94057e488d992505e11013c7260374172dc84fcc1293753fb0",
            "0682a72500b5fdfaa9c3225ca4ee59a4c13394f4f8cd8f86f55369b8bea7bb45",
        ],
        packed: [
            "b399f475d9e96991fa73e8155d0fa213378322939004a291c7e902640b9c7919",
            "56b0c09524d504ba1b96dcac0d4e14bcf8622afd6ca64d365cadf15c64890df4",
        ],
        loaded: OnceLock::new(),
    },
    Link {
        source: [
            "89a622617919c92a6ae19bdc9f706ab1776b62fd02c769fbc73af0c494059da8",
            "6539386abadf88c74a45301bd1fb373f520d049d9bff1942884a75668d4db955",
        ],
        baseline: [
            "cc2b2e5611c05818c42406e26d5c64c61e99dce711e8ea30a1cb178ae43b8634",
            "032b670a33839388cb732d37405152a6bb9d931913d523c4a6bae7ce49ba5846",
        ],
        packed: [
            "80e4d0980ee68cec6eb1639f1bc484a2d21f1dc35e11b07443c46a55c13cbf4d",
            "5f987b76570450b1dc100d458391bfee0a0a56ce48fcad1ead973a7ccef36b63",
        ],
        loaded: OnceLock::new(),
    },
];

pub(super) struct Variant {
    baseline: [&'static str; 2],
    code: [Vec<u8>; 2],
}

fn matches_pair(expected: [&str; 2], bytes: [&[u8]; 2]) -> bool {
    expected
        .into_iter()
        .zip(bytes)
        .all(|(key, data)| blake3::hash(data).to_hex().as_str() == key)
}

fn load(link: &Link) -> Option<Variant> {
    let dir = std::env::current_exe()
        .ok()?
        .parent()?
        .join("shader-pairs")
        .join("v1");
    let read = |i: usize| -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        let path = dir.join(format!("{}.dxil", &link.source[i][..16]));
        std::fs::File::open(path)
            .ok()?
            .take(128 * 1024)
            .read_to_end(&mut bytes)
            .ok()?;
        Some(bytes)
    };
    let code = [read(0)?, read(1)?];
    matches_pair(link.packed, [&code[0], &code[1]]).then_some(Variant {
        baseline: link.baseline,
        code,
    })
}

/// Called during preload only, before the manifest lookup. The two files are
/// read at most once per link, including a missing or damaged installation.
pub(super) fn prepare(shaders: &[Arc<Shader>]) -> Option<&'static Variant> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if shaders.len() != 2 || !*ENABLED.get_or_init(|| larp_core::switch::on("LARP_FOLIAGE_PAIR")) {
        return None;
    }
    let ms = shaders.iter().find(|s| s.stage == "mesh")?;
    let ps = shaders.iter().find(|s| s.stage == "pixel")?;
    let link = LINKS
        .iter()
        .find(|k| ms.hash == k.source[0][..16] && ps.hash == k.source[1][..16])?;
    if !emit::host_nvidia()
        || !emit::host_uses_wave32()
        || emit::view_heap_limit() != 999_999
        || emit::view_title_limit() != 606_782
        || !matches_pair(link.source, [&ms.container, &ps.container])
    {
        return None;
    }
    link.loaded
        .get_or_init(|| {
            let result = load(link);
            if result.is_none() {
                tracing::warn!(
                    ?shaders,
                    "linked foliage: missing or mismatched files, keeping both original stages"
                );
            }
            result
        })
        .as_ref()
}

impl Variant {
    /// Never let an old file take effect with a different replacement or
    /// translation. The exact same slices go to the blob name and to D3D12.
    pub(super) fn select(&self, original: [&[u8]; 2]) -> Option<[&[u8]; 2]> {
        matches_pair(self.baseline, original).then_some([&self.code[0], &self.code[1]])
    }
}

/// Suppress retries for a refused host description, not for the entire
/// material. No lock is held during a driver call.
pub(super) fn attempt<T, E: std::fmt::Display>(
    name: &str,
    make: impl FnOnce() -> Result<T, E>,
) -> Option<Result<T, E>> {
    static REJECTED: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);
    if REJECTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(name)
    {
        return None;
    }
    match make() {
        Ok(pso) => Some(Ok(pso)),
        Err(e) if super::blobs::passed_over() => Some(Err(e)),
        Err(e) => {
            REJECTED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(name.to_owned());
            tracing::warn!(name, error = %e, "linked foliage: refused, retrying both original stages");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neither_a_changed_stage_nor_reversed_order_can_select_one_half() {
        let ms: &[u8] = b"base MS";
        let ps: &[u8] = b"base PS";
        let variant = Variant {
            baseline: [
                "22ffcebd40acb0e038485749a372de1ec0d44763c5e230190295c1283b26b85a",
                "d109c2c385a03d13dadc71fd6ab37b3fafa6f06eb185061b4e88fe4562cb3e05",
            ],
            code: [vec![1], vec![2]],
        };
        assert_eq!(variant.select([ms, ps]), Some([&[1][..], &[2][..]]));
        for wrong in [[ps, ms], [b"edit MS", ps], [ms, b"edit PS"]] {
            assert!(variant.select(wrong).is_none());
        }
    }

    #[test]
    fn refusal_falls_back_once_for_that_pso_only() {
        assert_eq!(attempt::<(), _>("test-reject", || Err("refused")), None);
        assert_eq!(
            attempt::<(), &str>("test-reject", || panic!("retried")),
            None
        );
        assert_eq!(attempt::<(), &str>("test-accept", || Ok(())), Some(Ok(())));
    }
}
