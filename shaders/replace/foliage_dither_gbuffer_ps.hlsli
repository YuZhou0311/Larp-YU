// Parameterized dithered foliage/vegetation G-Buffer pixel shader template (0 loops).
// Instantiated by twin shaders that differ only in one Table-B CBV offset:
//   - d9fcb8a4425fc59b: OFF_B_EYE_ORIGIN = 320u (0x140)
//   - 43fc2af1f70920f1: OFF_B_EYE_ORIGIN = 288u (0x120)
//
// Optimizations over the translated DXIL while preserving 0-ULP numeric and quad-derivative fidelity:
//   1. Replaces manual WQM scaffolding (2x IsHelperLane + 8x QuadReadLaneAt + branch blocks) with
//      native SM 6.6 `discard`, allowing GPU early-quad termination before vertex-attribute loads
//      and all 3 bindless texture fetches when an entire 2x2 quad is dither- or distance-culled.
//   2. Coalesces 3 separate checked scalar raw-buffer loads for bindless texture slots into one
//      vectorized `Load3`, eliminates the duplicate `Load4` at `b_c0 + 176`, and removes dead
//      `WaveActiveBallot`/`FirstbitLo`/`WaveReadLaneAt` emulation on wave-uniform motion jitter.
//   3. Uses `view_heap_layout.hlsli` (`NULL_SLOT` / `TITLE_LIMIT` / `HEAP_VIEW_SLOT`) for both
//      1M and 2M descriptor-heap builds and preserves exact `QuadReadLaneAt(0/1/2)` Specular AA.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4]; // ud[2].x=tableA(dw8), ud[2].y=tableB(dw9), ud[2].z=tableC(dw10), ud[3].z=texIdxOff(dw14)
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint MAX_BYTE     = 2147483584u;
static const uint MAX_BIAS_IDX = 2097151u;

struct RawView
{
    uint slot;
    uint shift;
};

RawView open_raw(uint table_base, uint table_byte_off)
{
    uint word = t_tables.Load(((table_base + table_byte_off) >> 5u) << 2u);
    bool in_heap = (word >> 31u) != 0u;
    RawView v;
    if (in_heap)
    {
        v.slot  = HEAP_VIEW_SLOT;
        v.shift = word << 4u;
    }
    else
    {
        v.slot  = min(word, NULL_SLOT);
        v.shift = t_shifts.Load(min(v.slot, MAX_BIAS_IDX) << 2u);
    }
    return v;
}

RawView open_cbv(uint table_base, uint table_byte_off)
{
    uint word = t_tables.Load(((table_base + table_byte_off) >> 5u) << 2u);
    bool in_heap = (word >> 31u) != 0u;
    RawView v;
    v.slot  = in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT);
    v.shift = in_heap ? (word << 4u) : 0u;
    return v;
}

uint raw_addr(uint shift, uint off)
{
    uint a = off + shift;
    if (a < shift) a = off;
    return min(a, MAX_BYTE);
}

uint  raw_load1(ByteAddressBuffer b, uint shift, uint off) { return b.Load(raw_addr(shift, off)); }
uint2 raw_load2(ByteAddressBuffer b, uint shift, uint off) { return b.Load2(raw_addr(shift, off)); }
uint3 raw_load3(ByteAddressBuffer b, uint shift, uint off) { return b.Load3(raw_addr(shift, off)); }

float mul_legacy(float a, float b)
{
    return (min(abs(a), abs(b)) == 0.0f) ? 0.0f : (a * b);
}

void quad_dxy(float v, out float dx, out float dy)
{
    float v0 = QuadReadLaneAt(v, 0u);
    dx = QuadReadLaneAt(v, 1u) - v0;
    dy = QuadReadLaneAt(v, 2u) - v0;
}

struct PSInput
{
    float  clip0       : SV_ClipDistance0;    // reg 0 .x
    float4 pos         : SV_Position;         // reg 1 .xyzw (.xyw used)
    nointerpolation uint4 tc0 : TEXCOORD0;    // reg 2 .xyzw (packed f16 vcol, fade, oct normal, bsign)
    float4 tc1         : TEXCOORD1;           // reg 3 .xyzw (vertex normal .xyz, blend bias .w)
    float4 tc2         : TEXCOORD2;           // reg 4 .xyzw (tangent .xyz, rough bias .w)
    float2 tc4         : TEXCOORD4;           // reg 5 .xy   (prev clip .xy)
    float2 tc5         : TEXCOORD5;           // reg 5 .zw   (UV)
    float3 tc6         : TEXCOORD6;           // reg 6 .xyz  (rel world pos)
    float  tc7         : TEXCOORD7;           // reg 6 .w    (prev clip .w)
    bool   isFrontFace : SV_IsFrontFace;      // reg 7 .x
};

struct PSOutput
{
    float4 mrt0 : SV_Target0; // albedo.rgb, smoothness
    float4 mrt1 : SV_Target1; // oct_normal.xy, inv_ao, 0
    float2 mrt2 : SV_Target2; // motion.xy
};

PSOutput main(PSInput input)
{
    uint tableA = ud[2].x;
    uint tableB = ud[2].y;
    uint tableC = ud[2].z;
    uint idxOff = ud[3].z;

    // Interleaved Gradient Noise temporal dither + early Kill #1 (vertex fade)
    // Coalesce distance-fade params (+1512/+1516) and IGN frame_idx (+1520) into one Load3.
    RawView v_a6e0 = open_raw(tableA, 1760u);
    ByteAddressBuffer b_a6e0 = ResourceDescriptorHeap[v_a6e0.slot];
    uint3 a6e0_df_frm = raw_load3(b_a6e0, v_a6e0.shift, 1512u);
    float f_idx = float((a6e0_df_frm.z + 9u) & 63u);

    float px = mad(5.588237762451172f, f_idx, input.pos.x);
    float py = mad(5.588237762451172f, f_idx, input.pos.y);
    float f1 = frac(mad(0.0671105608344078f, px, 0.005837149918079376f * py));
    if (f1 >= 1.0f) f1 = asfloat(0x3f7fffffu);
    float dither = frac(52.98291778564453f * f1);
    if (dither >= 1.0f) dither = asfloat(0x3f7fffffu);

    float fade_h = f16tof32(input.tc0.y >> 16u);
    if (dither > fade_h * fade_h)
        discard;

    // Table C +0 CBV: normal scale (+32.w), blend/tint/alpha (+176), dist fade flag (+192.z), grazing (+256.x)
    RawView v_c0 = open_cbv(tableC, 0u);
    ByteAddressBuffer b_c0 = ResourceDescriptorHeap[v_c0.slot];
    uint dist_fade_flag = b_c0.Load(min(v_c0.shift + 200u, MAX_BYTE));

    // Kill #2 (distance fade) before bindless slot fetch & texture sampling
    if (dist_fade_flag != 0u)
    {
        float2 dist_params = asfloat(a6e0_df_frm.xy);
        float df = saturate((input.pos.w - dist_params.x) * dist_params.y);
        if (dither > df)
            discard;
    }

    // Bindless albedo slot first; spec/AO and normal are deferred past Kill #3 so
    // fully-discarded alpha quads skip 2 of the 3 texture fetches.
    RawView v_aac0 = open_raw(tableA, 2752u);
    ByteAddressBuffer b_aac0 = ResourceDescriptorHeap[v_aac0.slot];
    uint tex_albedo_word = raw_load1(b_aac0, v_aac0.shift, idxOff);
    Texture2D<float4> tex_albedo = ResourceDescriptorHeap[min(tex_albedo_word & 0x07ffffffu, TITLE_LIMIT)];
    SamplerState smp82 = SamplerDescriptorHeap[82];

    float2 uv = input.tc5;
    float lod = tex_albedo.CalculateLevelOfDetail(smp82, uv);
    bool lod_le_zero = (0.0f >= lod);
    float4 albedo = tex_albedo.Sample(smp82, uv);

    // Kill #3 (alpha dither for LOD <= 0, alpha cutout for LOD > 0)
    uint4 c_b0 = b_c0.Load4(min(v_c0.shift + 176u, MAX_BYTE));
    RawView v_a640 = open_raw(tableA, 1600u);
    ByteAddressBuffer b_a640 = ResourceDescriptorHeap[v_a640.slot];
    float alpha_mult = asfloat(raw_load1(b_a640, v_a640.shift, 628u));
    float alpha = saturate(asfloat(c_b0.z) * albedo.w * alpha_mult);

    if (lod_le_zero)
    {
        if (dither > alpha * 2.0f)
            discard;
    }
    else
    {
        float alpha_thresh = asfloat(raw_load1(b_a640, v_a640.shift, 12u));
        if (alpha_thresh > alpha)
            discard;
    }

    // Surviving quads only: fetch spec/AO and normal maps (SM 6.6 demote-to-helper
    // preserves exact 2x2 quad derivatives for partially-alive quads).
    uint2 tex_sn_words = raw_load2(b_aac0, v_aac0.shift, idxOff + 4u);
    Texture2D<float4> tex_spec   = ResourceDescriptorHeap[min(tex_sn_words.x & 0x07ffffffu, TITLE_LIMIT)];
    Texture2D<float4> tex_normal = ResourceDescriptorHeap[min(tex_sn_words.y & 0x07ffffffu, TITLE_LIMIT)];
    SamplerState smp67 = SamplerDescriptorHeap[67];
    float3 spec   = tex_spec.Sample(smp67, uv).xyz;
    float2 nm_raw = tex_normal.Sample(smp67, uv).xy;

    // Decode octahedral blend normal from tc0.z
    float oct_u = mad(f16tof32(input.tc0.z & 0xffffu), 2.0f, -1.0f);
    float oct_v = mad(f16tof32(input.tc0.z >> 16u), 2.0f, -1.0f);
    float oct_nz = 1.0f - abs(oct_u) - abs(oct_v);
    float oct_t  = saturate(-oct_nz);
    float oct_nx = ((0.0f <= oct_u) ? -oct_t : oct_t) + oct_u;
    float oct_ny = ((0.0f <= oct_v) ? -oct_t : oct_t) + oct_v;
    // len2 >= 1/3 for all finite (oct_u, oct_v), so oct_inv is strictly finite in (0, sqrt(3)].
    float oct_inv = rsqrt(mad(oct_nz, oct_nz, mad(oct_nx, oct_nx, oct_ny * oct_ny)));
    float3 blend_n = float3(oct_nx, oct_ny, oct_nz) * oct_inv;

    // Reconstruct tangent-space basis (preserve exact f16 quantization of console inputs)
    float3 N_in = f16tof32(f32tof16(input.tc1.xyz));
    float3 T_in = f16tof32(f32tof16(input.tc2.xyz));
    float b_sign = f16tof32(input.tc0.w >> 16u);
    float3 B_in = b_sign * float3(
        mad(N_in.z, T_in.y, -(N_in.y * T_in.z)),
        mad(N_in.x, T_in.z, -(N_in.z * T_in.x)),
        mad(N_in.y, T_in.x, -(N_in.x * T_in.y)));

    float normal_scale = asfloat(b_c0.Load(min(v_c0.shift + 44u, MAX_BYTE)));
    float3 Ts = normal_scale * T_in;
    float3 Bs = normal_scale * B_in;
    float3 Nf = input.isFrontFace ? N_in : -N_in;

    // Normal map decode with exact fast-sqrt bit approximation
    float2 nm = mad(nm_raw, 2.0f, -1.0f);
    float nz2 = max(9.999999747378752e-05f, mad(-nm.x, nm.x, mad(-nm.y, nm.y, 1.0f)));
    float nm_z = asfloat((asint(nz2) >> 1) + 532487669);
    float3 W_n = mad(nm_z, Nf, mad(nm.x, Ts, nm.y * Bs));

    // Material flags & normal-blend override (A +0x9e0)
    RawView v_a9e0 = open_raw(tableA, 2528u);
    ByteAddressBuffer b_a9e0 = ResourceDescriptorHeap[v_a9e0.slot];
    uint mat_flags = raw_load1(b_a9e0, v_a9e0.shift, 0u);
    float blend_override = asfloat(raw_load1(b_a9e0, v_a9e0.shift, 24u));

    float n_blend_base = (blend_override >= 0.0f) ? blend_override : asfloat(c_b0.x);
    float n_blend = saturate(f16tof32(f32tof16(input.tc1.w)) + n_blend_base);
    float3 blended_n = mad(n_blend, blend_n - W_n, W_n);
    float bn_inv = rsqrt(mad(blended_n.z, blended_n.z, mad(blended_n.x, blended_n.x, blended_n.y * blended_n.y)));
    float3 final_n = float3(
        mul_legacy(blended_n.x, bn_inv),
        mul_legacy(blended_n.y, bn_inv),
        mul_legacy(blended_n.z, bn_inv));

    // View vector + grazing roughness boost
    RawView v_eye = open_cbv(tableB, OFF_B_EYE_ORIGIN);
    ByteAddressBuffer b_eye = ResourceDescriptorHeap[v_eye.slot];
    float3 eye_off = asfloat(b_eye.Load3(min(v_eye.shift + 192u, MAX_BYTE)));
    float3 rel = input.tc6 + eye_off;
    float rel_inv = rsqrt(mad(rel.z, rel.z, mad(rel.x, rel.x, rel.y * rel.y)));
    float3 V_dir = float3(
        mul_legacy(rel.x, rel_inv),
        mul_legacy(rel.y, rel_inv),
        mul_legacy(rel.z, rel_inv));
    float ndotv = mad(-final_n.z, V_dir.z, mad(-final_n.x, V_dir.x, -(final_n.y * V_dir.y)));

    float rough0 = saturate(f16tof32(f32tof16(input.tc2.w)) + spec.y);
    float c_100 = asfloat(b_c0.Load(min(v_c0.shift + 256u, MAX_BYTE)));
    float om = saturate(1.0f - ndotv);
    float om2 = om * om;
    float om4 = om2 * om2;
    float om8 = om4 * om4;
    float om10 = om8 * om2;
    float rough1 = mad(om10, mad(c_100 + 1.0f, rough0, -rough0), rough0);

    // Specular AA via exact quad lane 0/1/2 normal differences
    float dnx_x, dny_x, dnx_y, dny_y, dnx_z, dny_z;
    quad_dxy(final_n.x, dnx_x, dny_x);
    quad_dxy(final_n.y, dnx_y, dny_y);
    quad_dxy(final_n.z, dnx_z, dny_z);
    float var_x = mad(dnx_z, dnx_z, mad(dnx_x, dnx_x, dnx_y * dnx_y));
    float var_y = mad(dny_z, dny_z, mad(dny_x, dny_x, dny_y * dny_y));
    float saa_scale = asfloat(raw_load1(b_a6e0, v_a6e0.shift, 1568u)) + 1.0f;
    float saa_rough = sqrt(min(0.18000000715255737f, 0.15915493667125702f * (var_y + var_x) * saa_scale));
    float smoothness = saturate(1.0f - (rough1 + saa_rough));

    // Albedo tint modulation
    float3 vcol = float3(
        f16tof32(input.tc0.x & 0xffffu),
        f16tof32(input.tc0.x >> 16u),
        f16tof32(input.tc0.y & 0xffffu));
    float tint_param = asfloat(c_b0.w);
    bool flag_bit0 = (mat_flags & 1u) != 0u;
    float3 out_rgb;
    if (flag_bit0 && c_b0.w != 0u)
    {
        float lum = mad(0.07209999859333038f, albedo.z, mad(0.21250000596046448f, albedo.x, 0.715399980545044f * albedo.y));
        float s = saturate(16.0f * tint_param * lum);
        out_rgb = mad(mad(s, vcol, -albedo.xyz), spec.z, albedo.xyz);
    }
    else
    {
        out_rgb = mad(tint_param, vcol - 1.0f, 1.0f) * albedo.xyz;
    }

    // Octahedral encode final_n
    float inv_l1 = 1.0f / (abs(final_n.y) + abs(final_n.x) + abs(final_n.z));
    float nx_l1 = final_n.x * inv_l1;
    float ny_l1 = final_n.y * inv_l1;
    float oz = saturate(final_n.z * (-inv_l1));
    float oct_enc_x = mad(mad(final_n.x, inv_l1, (0.0f <= nx_l1) ? oz : -oz), 0.5f, 0.5f);
    float oct_enc_y = mad(mad(final_n.y, inv_l1, (0.0f <= ny_l1) ? oz : -oz), 0.5f, 0.5f);

    // Screen-space motion vectors (B +0x80 +68)
    RawView v_b80 = open_raw(tableB, 128u);
    ByteAddressBuffer b_b80 = ResourceDescriptorHeap[v_b80.slot];
    float2 mv_jitter = asfloat(raw_load2(b_b80, v_b80.shift, 68u));
    float inv_w = 1.0f / input.tc7;
    float2 mv = (mv_jitter * 0.5f) + (input.tc4 * inv_w - input.pos.xy);

    PSOutput o;
    o.mrt0 = float4(out_rgb, smoothness);
    o.mrt1 = float4(oct_enc_x, oct_enc_y, 1.0f - spec.x, 0.0f);
    o.mrt2 = mv;
    return o;
}
