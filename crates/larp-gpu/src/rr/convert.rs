//! Compute pass that converts the title's G-buffer targets into the linear guides
//! expected by DLSS Ray Reconstruction (`NVSDK_NGX_Feature_SuperSamplingDenoising`):
//! - Diffuse albedo (`RGBA16F`, linearized via sRGB SRV when the backing is typeless)
//! - Specular albedo (`RGBA16F`, integrated with `EnvBRDFApprox2` from F0 and N·V)
//! - Normals + packed roughness (`RGBA16F`, `oct24` decoded + normalized, `1 - gloss`)
//! - Optional hit distance (`R16F`, resampled from half-res reflection hit distance)

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{Map, Normals, Roughness, Specular};
use crate::barriers::{record_textures, srv_to_uav_around};
use crate::host::HostList;

pub(super) const NOV: f32 = 0.5;
pub(super) const UNWRITTEN: f32 = 0.5;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const HIT_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16_FLOAT;
const REACTIVE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8_UNORM;
const GROUP: u32 = 8;

pub(super) fn reactive_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        super::env_flag("LARP_RR_REACTIVE")
            .or_else(|| super::env_flag("DARNER_RR_REACTIVE"))
            .unwrap_or(false)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kinds {
    pub oct24: bool,
    pub rough_in_normals: bool,
    pub rough_channel: u32,
    pub gloss: bool,
    pub specular: u32,
}

impl Kinds {
    pub(super) fn of(map: &Map) -> Kinds {
        Kinds {
            oct24: map.normals_kind == Normals::Oct24,
            rough_in_normals: map.roughness_slot() == map.normals,
            rough_channel: if map.roughness == Roughness::Packed { 3 } else { 0 },
            gloss: matches!(map.roughness, Roughness::Gloss(_)),
            specular: match map.specular_kind {
                Specular::Albedo => 0,
                Specular::F0 => 1,
                Specular::F0Squared => 2,
            },
        }
    }

    fn defines(&self) -> String {
        format!(
            "#define OCT24 {}\n#define ROUGH_IN_NORMALS {}\n#define ROUGH_CHANNEL {}\n#define GLOSS {}\n#define SPECULAR {}\n#define UNWRITTEN {:?}\n",
            u32::from(self.oct24),
            u32::from(self.rough_in_normals),
            self.rough_channel,
            u32::from(self.gloss),
            self.specular,
            UNWRITTEN
        )
    }
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=18, b0), DescriptorTable(SRV(t0, numDescriptors=6), UAV(u0, numDescriptors=5))"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float nov;
    uint camera;
    float3 right;
    float scale_x;
    float3 up;
    float scale_y;
    float3 back;
    uint flags;
    uint title_width;
    uint title_height;
};
Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_in : register(t1);
Texture2D<float4> rough_in : register(t2);
Texture2D<float4> specular_in : register(t3);
Texture2D<float4> hit_in : register(t4);
Texture2D<float4> color_in : register(t5);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);
RWTexture2D<float> hit_out : register(u3);
RWTexture2D<unorm float> reactive_out : register(u4);

float3 oct24(float3 gba) {
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff)) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return n;
}

float3 EnvBRDFApprox2(float3 SpecularColor, float alpha, float NoV) {
    NoV = abs(NoV);
    float4 X;
    X.x = 1.f;
    X.y = NoV;
    X.z = NoV * NoV;
    X.w = NoV * X.z;
    float4 Y;
    Y.x = 1.f;
    Y.y = alpha;
    Y.z = alpha * alpha;
    Y.w = alpha * Y.z;
    float2x2 M1 = float2x2(0.99044f, -1.28514f, 1.29678f, -0.755907f);
    float3x3 M2 = float3x3(1.f, 2.92338f, 59.4188f, 20.3225f, -27.0302f, 222.592f, 121.563f, 626.13f, 316.627f);
    float2x2 M3 = float2x2(0.0365463f, 3.32707f, 9.0632f, -9.04756f);
    float3x3 M4 = float3x3(1.f, 3.59685f, -1.36772f, 9.04401f, -16.3174f, 9.22949f, 5.56589f, 19.7886f, -20.2123f);
    float bias = dot(mul(M1, X.xy), Y.xy) * rcp(dot(mul(M2, X.xyw), Y.xyw));
    float scale = dot(mul(M3, X.xy), Y.xy) * rcp(dot(mul(M4, X.xzw), Y.xyw));
    bias *= saturate(SpecularColor.g * 50);
    return mad(SpecularColor, max(0, scale), max(0, bias));
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    if ((flags & 1u) != 0u) {
        // The common mappings are uniform for the dispatch. Only unusual
        // sizes need a texture query and integer division per pixel.
        uint2 hc = id.xy;
        [branch] if ((flags & 8u) != 0u) {
            hc >>= 1;
        } else if ((flags & 16u) != 0u) {
            uint2 hit_size;
            hit_in.GetDimensions(hit_size.x, hit_size.y);
            hc = min(id.xy * hit_size / uint2(title_width, title_height), hit_size - 1);
        }
        float raw_hit = hit_in[hc].x;
        float hit_distance;
        if ((flags & 4u) != 0u) {
            float d = abs(raw_hit);
            // Title encodes sky / ray-miss reflections as +-10000.0; DLSS-RR expects HALF_MAX
            // (65504.0) for infinite/sky hits rather than 0.0 (which means contact reflection).
            hit_distance = isfinite(d) ? (d >= 9999.0 ? 65504.0 : min(d, 65504.0)) : 0.0;
        } else {
            hit_distance = (isfinite(raw_hit) && raw_hit > 0.0)
                ? (raw_hit >= 9999.0 ? 65504.0 : min(raw_hit, 65504.0))
                : 0.0;
        }
        hit_out[id.xy] = hit_distance;
    }
    if ((flags & 2u) != 0u) {
        float3 c = color_in[id.xy].rgb;
        float3 safe = all(isfinite(c)) ? max(c, 0.0) : float3(0.0, 0.0, 0.0);
        float luma = dot(safe, float3(0.2126, 0.7152, 0.0722));
        reactive_out[id.xy] = saturate((luma - 4.0) / 12.0) * 0.85;
    }
    float4 normal_texel = normals_in[id.xy];
    float3 albedo = albedo_in[id.xy].rgb;
    float3 specular = specular_in[id.xy].rgb;
    if (!any(normal_texel.rgb) && !any(albedo) && !any(specular)) {
        albedo_out[id.xy] = float4(UNWRITTEN, UNWRITTEN, UNWRITTEN, 1.0);
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        // Unwritten/sky pixels must have roughness 1.0 (never 0.0 mirror).
        normals_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
#if OCT24
    float3 n = oct24(normal_texel.gba);
#else
    float3 n = normal_texel.rgb;
#endif
    float length_squared = dot(n, n);
    n = length_squared > 1e-12 ? n * rsqrt(length_squared) : float3(0.0, 0.0, 1.0);
#if ROUGH_IN_NORMALS
    float roughness = saturate(normal_texel[ROUGH_CHANNEL]);
#else
    float roughness = saturate(rough_in[id.xy][ROUGH_CHANNEL]);
#endif
#if GLOSS
    roughness = 1.0 - roughness;
#endif
#if SPECULAR == 2
    float3 x2 = specular * specular;
    specular = x2 * (2.0 - x2);
#endif
    float n_dot_v = nov;
    if (camera != 0) {
        float2 ndc = float2(((float)id.x + 0.5) / width * 2.0 - 1.0, 1.0 - ((float)id.y + 0.5) / height * 2.0);
        float3 ray = normalize(ndc.x / scale_x * right + ndc.y / scale_y * up - back);
        n_dot_v = saturate(dot(n, -ray));
    }
#if SPECULAR != 0
    specular = EnvBRDFApprox2(specular, roughness * roughness, n_dot_v);
#endif
    albedo_out[id.xy] = float4(albedo, 1.0);
    specular_out[id.xy] = float4(specular, 1.0);
    normals_out[id.xy] = float4(n, roughness);
}
"#;

struct Made {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

unsafe impl Send for Made {}
unsafe impl Sync for Made {}

impl Made {
    fn new(device: &ID3D12Device, kinds: Kinds) -> Result<Made, String> {
        let source = format!("{}{SOURCE}", kinds.defines());
        let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| format!("HLSL compile: {e}"))?;
        // SAFETY: valid compiled DXBC blob containing `[RootSignature(RS)]`.
        unsafe {
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, &code)
                .map_err(|e| format!("CreateRootSignature: {e}"))?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .map_err(|e| format!("CreateComputePipelineState: {e}"))?;
            Ok(Made { root, pso })
        }
    }
}

fn made(device: &ID3D12Device, kinds: Kinds) -> Result<&'static Made, String> {
    static MADE: OnceLock<Result<(Kinds, Made), String>> = OnceLock::new();
    let entry = MADE.get_or_init(|| {
        let res = Made::new(device, kinds).map(|m| (kinds, m));
        let reactive_mask = reactive_enabled();
        match &res {
            Ok(_) => tracing::info!(?kinds, reactive_mask, "Ray Reconstruction: G-buffer conversion pass ready"),
            Err(why) => tracing::warn!(reactive_mask, "Ray Reconstruction: conversion pass failed: {why}"),
        }
        res
    });
    match entry {
        Ok((k, m)) if *k == kinds => Ok(m),
        Ok((k, _)) => Err(format!("compiled for {k:?}, asked for {kinds:?}")),
        Err(why) => Err(why.clone()),
    }
}

pub(super) struct Input<'a> {
    pub texture: &'a ID3D12Resource,
    pub view_format: u32,
}

pub(super) fn view_format(input: &Input<'_>) -> DXGI_FORMAT {
    // SAFETY: live D3D12 resource.
    let own = unsafe { input.texture.GetDesc() }.Format;
    if super::typeless(own.0 as u32) { DXGI_FORMAT(input.view_format as i32) } else { own }
}

struct Targets {
    size: [u32; 2],
    textures: Outputs,
}

pub(super) struct Outputs {
    pub main: [ID3D12Resource; 3],
    pub hit: Option<ID3D12Resource>,
    pub reactive: Option<ID3D12Resource>,
}

impl Outputs {
    // UAV slots are fixed even when one of the two optional guides is absent.
    fn slots(&self) -> [Option<&ID3D12Resource>; 5] {
        let [a, s, n] = &self.main;
        [Some(a), Some(s), Some(n), self.hit.as_ref(), self.reactive.as_ref()]
    }
}

unsafe impl Send for Targets {}
static TARGETS: Mutex<Option<Targets>> = Mutex::new(None);

fn create_texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> windows::core::Result<ID3D12Resource> {
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: committed texture created in `D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE` (`LAYOUT_SHADER_RESOURCE`).
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
            None,
            &mut texture,
        )?;
    }
    let texture = texture.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
    crate::residency::set_resource(device, &texture, crate::residency::Priority::Critical);
    Ok(texture)
}

/// Number of descriptors written per RR conversion dispatch (6 SRVs + 5 UAVs).
const VIEWS_PER_DISPATCH: u32 = 11;
/// Ring depth of persistent shader-visible descriptor slots for RR conversion
/// (far exceeds maximum in-flight frames, eliminating per-frame kernel heap allocs).
const VIEW_RING_FRAMES: u32 = 16;

struct ViewRing {
    heap: ID3D12DescriptorHeap,
    cpu_start: usize,
    gpu_start: u64,
    step: usize,
    next: AtomicU32,
}

// SAFETY: `ID3D12DescriptorHeap` is free-threaded and disjoint ring slots are
// claimed atomically via `next`.
unsafe impl Send for ViewRing {}
unsafe impl Sync for ViewRing {}

impl ViewRing {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain shader-visible CBV/SRV/UAV descriptor heap creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS_PER_DISPATCH * VIEW_RING_FRAMES,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })?;
            let step = device.GetDescriptorHandleIncrementSize(kind) as usize;
            let cpu_start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu_start = heap.GetGPUDescriptorHandleForHeapStart().ptr;
            Ok(Self { heap, cpu_start, gpu_start, step, next: AtomicU32::new(0) })
        }
    }

    fn write(
        &self,
        device: &ID3D12Device,
        inputs: &[Input<'_>; 4],
        hit: Option<&ID3D12Resource>,
        color: Option<&ID3D12Resource>,
        outputs: &Outputs,
    ) -> (D3D12_GPU_DESCRIPTOR_HANDLE, Option<[u32; 2]>) {
        let slot = (self.next.fetch_add(1, Ordering::Relaxed) % VIEW_RING_FRAMES) as usize;
        let base_idx = slot * VIEWS_PER_DISPATCH as usize;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu_start + (base_idx + i) * self.step };
        let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        // SAFETY: the live Texture2D is bound at mip zero.
        let hit_desc = hit.map(|h| unsafe { h.GetDesc() });
        // SAFETY: writes into a freshly claimed disjoint slot of the live ring heap.
        unsafe {
            for (i, input) in inputs.iter().enumerate() {
                device.CreateShaderResourceView(input.texture, Some(&srv(view_format(input))), at(i));
            }
            let hit_format = hit_desc.map_or(FORMAT, |h| match h.Format {
                DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
                DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
                format => format,
            });
            device.CreateShaderResourceView(hit, Some(&srv(hit_format)), at(4));
            let color_format = color.map_or(FORMAT, |c| c.GetDesc().Format);
            device.CreateShaderResourceView(color, Some(&srv(color_format)), at(5));
            // Always overwrite unused slots with typed null UAVs. An older
            // dispatch may have used this slot for a different resolution.
            for (i, output) in outputs.slots().into_iter().enumerate() {
                let format = match i {
                    3 => HIT_FORMAT,
                    4 => REACTIVE_FORMAT,
                    _ => FORMAT,
                };
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
                };
                device.CreateUnorderedAccessView(output, None, Some(&desc), at(6 + i));
            }
        }
        let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu_start + (base_idx * self.step) as u64 };
        (table, hit_desc.map(|d| [d.Width as u32, d.Height]))
    }
}

fn view_ring(device: &ID3D12Device) -> Result<&'static ViewRing, String> {
    static RING: OnceLock<Result<ViewRing, String>> = OnceLock::new();
    RING.get_or_init(|| ViewRing::new(device).map_err(|e| format!("failed creating RR guide descriptor ring: {e}")))
        .as_ref()
        .map_err(Clone::clone)
}

fn targets(device: &ID3D12Device, size: [u32; 2], hit: bool, reactive: bool) -> windows::core::Result<Outputs> {
    let mut guard = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    let cached = match guard.as_mut() {
        Some(t) if t.size == size => &mut t.textures,
        _ => {
            let main = [
                create_texture(device, size, FORMAT)?,
                create_texture(device, size, FORMAT)?,
                create_texture(device, size, FORMAT)?,
            ];
            tracing::info!(?size, hit, reactive, "Ray Reconstruction: created guide targets");
            &mut guard.insert(Targets { size, textures: Outputs { main, hit: None, reactive: None } }).textures
        }
    };
    // A missing hit input for a single frame must neither discard a cached
    // texture nor bind its stale contents in that frame.
    let optional = |slot: &mut Option<ID3D12Resource>, needed: bool, format| {
        if !needed {
            return Ok(None);
        }
        if slot.is_none() {
            *slot = Some(create_texture(device, size, format)?);
        }
        Ok::<_, windows::core::Error>(slot.clone())
    };
    Ok(Outputs {
        main: cached.main.clone(),
        hit: optional(&mut cached.hit, hit, HIT_FORMAT)?,
        reactive: optional(&mut cached.reactive, reactive, REACTIVE_FORMAT)?,
    })
}

fn constants(
    render: [u32; 2],
    title_render: [u32; 2],
    view: Option<super::View>,
    hit: Option<[u32; 2]>,
    hit_signed: bool,
    reactive: bool,
) -> [u32; 18] {
    let camera = view.filter(|v| v.scale[0] > 0.0 && v.scale[1] > 0.0);
    let src = [title_render[0].max(render[0]), title_render[1].max(render[1])];
    // Map against the padded source, never the cropped viewport. For an
    // exact half grid, floor(id * hit / src) == id >> 1 on both axes.
    let mapping = match hit {
        None => 0,
        Some(size) if size == render || size == src => 1,
        Some(size) if size.map(|n| n.saturating_mul(2)) == src => 1 | 8,
        Some(_) => 1 | 16,
    };
    let flags = mapping | (u32::from(reactive) << 1) | (u32::from(hit_signed) << 2);
    let mut words = [
        render[0],
        render[1],
        NOV.to_bits(),
        u32::from(camera.is_some()),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        flags,
        src[0],
        src[1],
    ];
    if let Some(v) = camera {
        for (row, axis) in v.view_to_world.iter().take(3).enumerate() {
            words[4 + row * 4..7 + row * 4].copy_from_slice(&[axis[0], axis[1], axis[2]].map(f32::to_bits));
        }
        (words[7], words[11]) = (v.scale[0].to_bits(), v.scale[1].to_bits());
    }
    words
}

pub(super) fn record(
    list: &HostList,
    render: [u32; 2],
    title_render: [u32; 2],
    kinds: Kinds,
    inputs: &[Input<'_>; 4],
    hit: Option<&ID3D12Resource>,
    hit_signed: bool,
    color: Option<&ID3D12Resource>,
    view: Option<super::View>,
) -> Result<Outputs, String> {
    let Some(host) = crate::host::host() else {
        return Err("host device unavailable".to_owned());
    };
    let made = made(&host.device, kinds)?;
    let outputs = targets(&host.device, render, hit.is_some(), color.is_some())
        .map_err(|e| format!("failed creating {}x{} RR guide textures: {e}", render[0], render[1]))?;
    let ring = view_ring(&host.device)?;
    let (gpu_table, hit_size) = ring.write(&host.device, inputs, hit, color, &outputs);
    let words = constants(render, title_render, view, hit_size, hit_signed, color.is_some());
    let [first, back] = srv_to_uav_around(&outputs.main[0]);
    let (mut to_uav, mut to_srv) = ([first; 5], [back; 5]);
    let mut count = 0;
    for tex in outputs.slots().into_iter().flatten() {
        list.keep(tex);
        [to_uav[count], to_srv[count]] = srv_to_uav_around(tex);
        count += 1;
    }

    record_textures(&list.list, &to_uav[..count]);
    // SAFETY: open command list, persistent shader-visible ring heap & compiled root signature/PSO.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(ring.heap.clone())]);
        list.list.SetComputeRootSignature(&made.root);
        list.list.SetPipelineState(&made.pso);
        list.list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, gpu_table);
        list.list.Dispatch(render[0].div_ceil(GROUP), render[1].div_ceil(GROUP), 1);
    }
    record_textures(&list.list, &to_srv[..count]);
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_hlsl_compiles_for_default_kinds() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        let source = format!("{}{SOURCE}", Kinds::of(&map).defines());
        let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("RR convert HLSL must compile under FXC cs_5_1");
        assert!(!code.is_empty());
    }

    #[test]
    fn roughness_reuses_normal_texel_only_for_the_same_slot() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        let kinds = Kinds::of(&map);
        assert!(kinds.rough_in_normals && kinds.gloss && kinds.rough_channel == 0);
        let mut separate = map;
        separate.roughness = Roughness::Gloss(3);
        let kinds = Kinds::of(&separate);
        assert!(!kinds.rough_in_normals);
        let source = format!("{}{SOURCE}", kinds.defines());
        crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
    }

    #[test]
    fn only_exact_half_grids_use_a_shift_and_mask_flags_are_independent() {
        for (hit, expected) in [
            (None, 0),
            (Some([1920, 1080]), 1),
            (Some([1920, 1088]), 1),
            (Some([960, 544]), 9),
            (Some([960, 540]), 17),
            (Some([959, 544]), 17),
            (Some([1, 1]), 17),
        ] {
            for reactive in [false, true] {
                let words = constants([1920, 1080], [1920, 1088], None, hit, false, reactive);
                assert_eq!(words[15], expected | (u32::from(reactive) << 1));
            }
        }
    }

    #[test]
    fn oct24_extracts_x_from_low_12_bits_and_y_from_high_12_bits() {
        assert!(SOURCE.contains("float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff))"));
        let decode = |gba: [u8; 3]| -> [f32; 3] {
            let p = u32::from(gba[0]) | (u32::from(gba[1]) << 8) | (u32::from(gba[2]) << 16);
            let ex = (p & 0xfff) as f32 / 2047.5 - 1.0;
            let ey = ((p >> 12) & 0xfff) as f32 / 2047.5 - 1.0;
            let mut n = [ex, ey, 1.0 - ex.abs() - ey.abs()];
            let t = (-n[2]).clamp(0.0, 1.0);
            n[0] -= if n[0] >= 0.0 { t } else { -t };
            n[1] -= if n[1] >= 0.0 { t } else { -t };
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            [n[0] / len, n[1] / len, n[2] / len]
        };
        let xq = 3071u32; // ~+0.5 in [0, 4095]
        let yq = 1024u32; // ~-0.5 in [0, 4095]
        let p = xq | (yq << 12);
        let gba = [(p & 0xff) as u8, ((p >> 8) & 0xff) as u8, ((p >> 16) & 0xff) as u8];
        let n = decode(gba);
        assert!(n[0] > 0.4 && n[1] < -0.4 && n[2] < 0.1);
    }

    #[test]
    fn hit_distance_coord_preserves_1to1_and_halfres_under_grid_padding() {
        let hit_coord = |id: [u32; 2], render: [u32; 2], title_render: [u32; 2], hit_size: [u32; 2]| -> [u32; 2] {
            let src = [title_render[0].max(render[0]), title_render[1].max(render[1])];
            if hit_size == render || hit_size == src {
                id
            } else {
                [
                    (id[0] * hit_size[0] / src[0]).min(hit_size[0] - 1),
                    (id[1] * hit_size[1] / src[1]).min(hit_size[1] - 1),
                ]
            }
        };
        // 4K Performance: title renders 1920x1088 padded, DLSS crops active viewport to 1920x1080.
        assert_eq!(hit_coord([960, 1079], [1920, 1080], [1920, 1088], [1920, 1088]), [960, 1079]);
        assert_eq!(hit_coord([960, 1079], [1920, 1080], [1920, 1088], [960, 544]), [480, 539]);
        // 2K Quality: unpadded 1712x960.
        assert_eq!(hit_coord([855, 959], [1712, 960], [1712, 960], [1712, 960]), [855, 959]);
        assert_eq!(hit_coord([855, 959], [1712, 960], [1712, 960], [856, 480]), [427, 479]);
        // Constants pack the uncropped title render size in words 16..18.
        let words = constants([1920, 1080], [1920, 1088], None, Some([1920, 1088]), true, false);
        assert_eq!((words[0], words[1], words[16], words[17]), (1920, 1080, 1920, 1088));
        // Ray-miss sentinel maps to FP16 max (65504.0), and sky/unwritten pixels get roughness 1.0.
        assert!(SOURCE.contains("d >= 9999.0 ? 65504.0"));
        assert!(SOURCE.contains("normals_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);"));
    }
}
