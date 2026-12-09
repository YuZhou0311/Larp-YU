// Lossless G-Buffer + Detail + Wetness/Rain-Shadow pixel shader replacement for 43e24028d4a1faef.
//
// Optimizations over the translated DXIL while preserving 0-ULP numeric and quad-derivative fidelity:
//   1. Uniform & surface-normal gating for rain shadow & puddle textures:
//      - Skips both `tex_rain_esm` / `tex_rain_pcf` and `tex_puddle` whenever `b20_0 > 0.0f` or
//        `wet_cap == 0.0f` (draw-uniform, preserving implicit derivatives for ESM `Sample`).
//      - Skips non-derivative `SampleCmpLevelZero` (PCF rain) and `SampleLevel` (puddle) when
//        `wet_up == 0.0f` (vertical/downward surfaces), and skips `tex_puddle` when `rain_vis == 0.0f`
//        (roofed/shadowed pixels even in rain).
//   2. Coalesced vectorized Load4/Load3/Load2 reads for bindless texture table, view basis,
//      frame constants, and material CBV; skips `t_shifts` loads when `in_heap` is true.
//   3. Replaces 4x 25-instruction software IEEE FP-class `lshr 516` checks with `rcp_pos_inf`,
//      2x 11-instruction software NaN-guarded `med3` blocks with `med3_f`/`clamp`, and the dead
//      `QuadOp(0)` branch with direct quad-sum (`QuadReadAcrossX` + `QuadReadAcrossY`).
//   4. Uses `view_heap_layout.hlsli` for both 1M and 2M descriptor-heap builds.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4]; // ud[2].x=tableA(dw8), ud[2].y=tableB(dw9), ud[2].z=tableC(dw10), ud[3].z=idxOff(dw14)
};

ByteAddressBuffer      t_tables : register(t252, space1);
ByteAddressBuffer      t_shifts : register(t253, space1);
SamplerComparisonState s_cmp0   : register(s0, space0);
SamplerState           s_lin1   : register(s1, space0);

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

uint2 raw_load2(ByteAddressBuffer b, uint shift, uint off) { return b.Load2(raw_addr(shift, off)); }
uint3 raw_load3(ByteAddressBuffer b, uint shift, uint off) { return b.Load3(raw_addr(shift, off)); }

float mul_legacy(float a, float b)
{
    return (min(abs(a), abs(b)) == 0.0f) ? 0.0f : (a * b);
}

float rcp_pos_inf(float d)
{
    float r = rcp(d);
    uint  b = asuint(r);
    return asfloat(isinf(r) ? (b & 0x7fffffffu) : b);
}

float frac_rdna(float x)
{
    float f = frac(x);
    return (f >= 1.0f) ? asfloat(0x3f7fffffu) : f;
}

float med3_f(float a, float b, float c)
{
    return max(min(a, b), min(max(a, b), c));
}

float rdna_sin_turns(float x)
{
    float t = asfloat(0x3ef47644u) * x;
    float f = mad(asfloat(0x3ef47644u), x, -trunc(t));
    float a = (f == 0.0f) ? f : (f - round(f));
    float s = sin(a * asfloat(0x40c90fdbu));
    return (abs(a) == 0.5f) ? 0.0f : s;
}

float srgb_to_lin(float c)
{
    if (c > asfloat(0x3d25aee6u))
    {
        float lg = log2(asfloat(0x3f72a76fu) * (c + asfloat(0x3d6147aeu)));
        return exp2(mul_legacy(asfloat(0x4019999au), lg));
    }
    return asfloat(0x3d9e8391u) * c;
}

void quad_dxy(float v, out float dx, out float dy)
{
    float v0 = QuadReadLaneAt(v, 0u);
    dx = QuadReadLaneAt(v, 1u) - v0;
    dy = QuadReadLaneAt(v, 2u) - v0;
}

struct PSInput
{
    float4 pos  : SV_Position; // reg 0 .xyzw (.xy, .w used)
    float4 col1 : COLOR1;      // reg 1 .xyzw (.xyz used)
    float2 tc0  : TEXCOORD0;   // reg 2 .xy
    float  tc9  : TEXCOORD9;   // reg 2 .z
    float3 tc1  : TEXCOORD1;   // reg 3 .xyz  (vertex normal)
    float4 tc4  : TEXCOORD4;   // reg 4 .xyzw (vertex tangent + sign)
    float3 tc3  : TEXCOORD3;   // reg 5 .xyz  (world pos)
    float4 tc10 : TEXCOORD10;  // reg 6 .xyzw (prev clip .xy, .w)
};

struct PSOutput
{
    float4 mrt0 : SV_Target0;
    float4 mrt1 : SV_Target1;
    float4 mrt2 : SV_Target2;
    float4 mrt3 : SV_Target3;
    float2 mrt4 : SV_Target4;
};

PSOutput main(PSInput input)
{
    uint tableA = ud[2].x;
    uint tableB = ud[2].y;
    uint tableC = ud[2].z;
    uint idxOff = ud[3].z;

    // A +0xac0 (2752 B): bindless texture index array (+0 albedo, +4 mask, +12 detail, +16 orm, +20 normal)
    RawView v_aac0 = open_raw(tableA, 2752u);
    ByteAddressBuffer b_aac0 = ResourceDescriptorHeap[v_aac0.slot];
    uint2 tw01  = raw_load2(b_aac0, v_aac0.shift, idxOff);
    uint3 tw345 = raw_load3(b_aac0, v_aac0.shift, idxOff + 12u);

    // Camera eye origin (Table B + 160, +192)
    RawView v_beye = open_cbv(tableB, 160u);
    ByteAddressBuffer b_beye = ResourceDescriptorHeap[v_beye.slot];
    float3 eye_origin = asfloat(b_beye.Load3(v_beye.shift + 192u));
    float3 rel_pos = input.tc3 - eye_origin;

    // View basis & motion jitter (Table B + 96)
    RawView v_bview = open_raw(tableB, 96u);
    ByteAddressBuffer b_bview = ResourceDescriptorHeap[v_bview.slot];
    float3 bv_16 = asfloat(b_bview.Load3(v_bview.shift + 16u));
    float3 bv_28 = asfloat(b_bview.Load3(v_bview.shift + 28u));
    float3 bv_40 = asfloat(b_bview.Load3(v_bview.shift + 40u));
    float4 bv_68 = asfloat(b_bview.Load4(v_bview.shift + 68u));

    float ndc_y  = mad(-(input.pos.y + input.pos.y), bv_68.w, 1.0f);
    float ndc_x  = mad((input.pos.x + input.pos.x), bv_68.z, -1.0f);
    float vpos_x = mad(bv_16.x, ndc_x, mad(ndc_y, bv_16.y, bv_16.z)) * input.pos.w;
    float vpos_y = mad(bv_28.x, ndc_x, mad(ndc_y, bv_28.y, bv_28.z)) * input.pos.w;
    float vpos_z = mad(bv_40.x, ndc_x, mad(ndc_y, bv_40.y, bv_40.z)) * input.pos.w;

    // Material CBV (Table C + 0)
    RawView v_c0 = open_cbv(tableC, 0u);
    ByteAddressBuffer b_c0 = ResourceDescriptorHeap[v_c0.slot];
    float  c_0w    = asfloat(b_c0.Load(v_c0.shift + 12u));
    float4 c_10    = asfloat(b_c0.Load4(v_c0.shift + 16u));  // x=m_base_bias, y=dry_floor, w=fres_rough
    float3 c_20    = asfloat(b_c0.Load3(v_c0.shift + 32u));  // x=mat_id, y=f0_k_raw, z=sss_bias
    float  c_60w   = asfloat(b_c0.Load(v_c0.shift + 108u));  // normal XY scale
    float  c_80y   = asfloat(b_c0.Load(v_c0.shift + 132u));  // specular AA strength
    float2 c_90zw  = asfloat(b_c0.Load2(v_c0.shift + 152u)); // x=mask_w_bias, y=tint_w
    float3 c_a0    = asfloat(b_c0.Load3(v_c0.shift + 160u)); // sRGB tint color
    float3 c_b0yzw = asfloat(b_c0.Load3(v_c0.shift + 180u)); // x=det_n_scale, y=det_u_scale, z=det_v_scale
    uint4  c_c0u   = b_c0.Load4(v_c0.shift + 192u);
    float4 c_c0    = asfloat(c_c0u);                         // x=det_w_ovr, y=det_slice, z=det_stoch, w=det_rot
    float3 c_d0    = asfloat(b_c0.Load3(v_c0.shift + 208u)); // x=det_alb_mul, y=det_r_lo, z=det_r_hi
    float  c_e0w   = asfloat(b_c0.Load(v_c0.shift + 236u));  // overlay scale

    // Base texture samples
    float2 uv = input.tc0;
    SamplerState smp66 = SamplerDescriptorHeap[66];
    SamplerState smp67 = SamplerDescriptorHeap[67];
    SamplerState smp75 = SamplerDescriptorHeap[75];
    SamplerState smp82 = SamplerDescriptorHeap[82];

    Texture2D<float4> tex_albedo = ResourceDescriptorHeap[min(tw01.x & 0x07ffffffu, TITLE_LIMIT)];
    Texture2D<float4> tex_mask   = ResourceDescriptorHeap[min(tw01.y & 0x07ffffffu, TITLE_LIMIT)];
    Texture2D<float4> tex_orm    = ResourceDescriptorHeap[min(tw345.y & 0x07ffffffu, TITLE_LIMIT)];
    Texture2D<float4> tex_normal = ResourceDescriptorHeap[min(tw345.z & 0x07ffffffu, TITLE_LIMIT)];

    float4 mask_rgba  = tex_mask.Sample(smp67, uv);
    float2 orm_rg     = tex_orm.Sample(smp67, uv).xy;
    float3 albedo_rgb = tex_albedo.Sample(smp82, uv).xyz;
    float2 norm_rg    = tex_normal.Sample(smp75, uv).xy;

    // Vertex TBN rounded through f16 (matching console packed interpolators)
    float t_x = f16tof32(f32tof16(input.tc4.x));
    float t_y = f16tof32(f32tof16(input.tc4.y));
    float t_z = f16tof32(f32tof16(input.tc4.z));
    float t_w = f16tof32(f32tof16(input.tc4.w));
    float n_x = f16tof32(f32tof16(input.tc1.x));
    float n_y = f16tof32(f32tof16(input.tc1.y));
    float n_z = f16tof32(f32tof16(input.tc1.z));

    float b_x = mad(n_z, t_y, -(n_y * t_z)) * t_w;
    float b_y = mad(n_x, t_z, -(n_z * t_x)) * t_w;
    float b_z = mad(n_y, t_x, -(n_x * t_y)) * t_w;

    float rsqrt_t = rsqrt(mad(t_z, t_z, mad(t_x, t_x, t_y * t_y)));
    float rsqrt_b = rsqrt(mad(b_z, b_z, mad(b_x, b_x, b_y * b_y)));
    float rsqrt_n = rsqrt(mad(n_z, n_z, mad(n_x, n_x, n_y * n_y)));

    float3 T_norm = float3(rsqrt_t * t_x, rsqrt_t * t_y, rsqrt_t * t_z);
    float3 B_norm = float3(
        mul_legacy(rsqrt_b, b_x),
        mul_legacy(rsqrt_b, b_y),
        mul_legacy(rsqrt_b, b_z));
    float3 N_norm = float3(rsqrt_n * n_x, rsqrt_n * n_y, rsqrt_n * n_z);

    // Mask-alpha derived SSS / tint weights
    float inv_mask_w = 1.0f - mask_rgba.w;
    float mw_prod    = c_90zw.x * inv_mask_w;
    float mw_inv     = mad(-inv_mask_w, c_90zw.x, 1.0f);
    float s_val      = saturate(c_20.z + saturate(inv_mask_w - c_90zw.x));

    // Optional detail UV rotation
    float rot_u = uv.x;
    float rot_v = uv.y;
    if (c_c0u.w != 0u)
    {
        float t = asfloat(0x3b360b60u) * c_c0.w;
        float f = mad(asfloat(0x3b360b60u), c_c0.w, -trunc(t));
        float a = (f == 0.0f) ? f : (f - round(f));
        float rad = a * asfloat(0x40c90fdbu);
        float s_r, c_r_a;
        sincos(rad, s_r, c_r_a);
        float abs_a = abs(a);
        float sin_a = (abs_a == 0.5f)  ? 0.0f : s_r;
        float cos_a = (abs_a == 0.25f) ? 0.0f : c_r_a;
        rot_u = mad(cos_a, uv.x, -(sin_a * uv.y));
        rot_v = mad(cos_a, uv.y,  (sin_a * uv.x));
    }

    // Detail map (normal + albedo/roughness overlay)
    float det_nx     = 0.0f;
    float det_ny     = 0.0f;
    float det_albedo = 0.5f;
    if (!(c_b0yzw.y == 24.0f && c_b0yzw.z == 24.0f))
    {
        float det_w = mad((c_c0.x < 0.0f) ? 0.0f : 1.0f, c_c0.x - mask_rgba.x, mask_rgba.x);

        float det_slice_f;
        if (c_c0.y >= 0.0f)
        {
            det_slice_f = c_c0.y;
        }
        else
        {
            uint3 c_f0   = b_c0.Load3(v_c0.shift + 240u);
            uint  shift2 = (uint(16.0f * mask_rgba.y) << 1u) & 31u;
            uint  idx    = ((c_f0.x >> shift2) & 3u)
                         | (((c_f0.y >> shift2) & 3u) << 2u)
                         | (((c_f0.z >> shift2) & 3u) << 4u);
            det_slice_f = float(idx);
        }

        float det_slice = round(trunc(det_slice_f));
        float det_u     = (c_b0yzw.y * input.tc9) * rot_u;
        float det_v     = (c_b0yzw.z * input.tc9) * rot_v;

        Texture2DArray<float4> tex_detail = ResourceDescriptorHeap[min(tw345.x & 0x07ffffffu, TITLE_LIMIT)];
        float3 det_s;
        if (c_c0.z != 0.0f)
        {
            uint t5056_slot = min(t_tables.Load(((tableA + 5056u) >> 5u) << 2u), NULL_SLOT);
            Texture2DArray<float4> tex_noise = ResourceDescriptorHeap[t5056_slot];
            float n0 = tex_noise.SampleLevel(
                smp66,
                float3(asfloat(0x3ca3d70au) * det_u, asfloat(0x3ca3d70au) * det_v, 0.0f),
                0.0f).x;

            float du_dx, du_dy, dv_dx, dv_dy;
            quad_dxy(det_u, du_dx, du_dy);
            quad_dxy(det_v, dv_dx, dv_dy);

            float n8   = 8.0f * n0;
            float nf   = frac_rdna(n8);
            float ni   = floor(n8);
            float off0 = rdna_sin_turns(ni);
            float off1 = rdna_sin_turns(ni + 1.0f);

            float2 ddx_uv = float2(du_dx, dv_dx);
            float2 ddy_uv = float2(du_dy, dv_dy);
            float3 s0 = tex_detail.SampleGrad(smp75, float3(det_u + off0, det_v + off0, det_slice), ddx_uv, ddy_uv).xyz;
            float3 s1 = tex_detail.SampleGrad(smp75, float3(det_u + off1, det_v + off1, det_slice), ddx_uv, ddy_uv).xyz;

            float diff_sum = (((s0.x + s0.z) + s0.y) - s1.z) - s1.x - s1.y;
            float blend_t  = saturate(mad(asfloat(0xbdcccccdu), diff_sum, nf));
            det_s = float3(
                mad(s1.x - s0.x, blend_t, s0.x),
                mad(s1.y - s0.y, blend_t, s0.y),
                mad(s1.z - s0.z, blend_t, s0.z));
        }
        else
        {
            det_s = tex_detail.Sample(smp75, float3(det_u, det_v, det_slice)).xyz;
        }

        det_nx     = det_w * (c_b0yzw.x * mad(det_s.x, 2.0f, -1.0f));
        det_ny     = det_w * (c_b0yzw.x * mad(det_s.y, 2.0f, -1.0f));
        det_albedo = mad(det_s.z - 0.5f, det_w, 0.5f);
    }

    // Detail albedo / roughness / mask overlay modulation
    float det_a_mul  = mad(mad(saturate(det_albedo), 2.0f, -1.0f), c_d0.x, 1.0f);
    float alb_r      = det_a_mul * albedo_rgb.x;
    float alb_g      = det_a_mul * albedo_rgb.y;
    float alb_b      = det_a_mul * albedo_rgb.z;

    float r_low      = saturate(mad(det_albedo, -2.0f, 1.0f));
    float r_high     = 0.5f * saturate(mad(det_albedo, 2.0f, -1.0f));
    float base_rough = saturate(mad(r_high, c_d0.z, mad(c_d0.y, r_low, orm_rg.y)));

    float m2z    = mask_rgba.z + mask_rgba.z;
    float ov_a   = mad(-((1.0f - mask_rgba.z) * 2.0f), 1.0f - det_albedo, mad(-m2z, det_albedo, 1.0f));
    float ov_b   = mad(m2z, det_albedo, -mask_rgba.z);
    float ov_res = c_e0w * mad(ov_a, (0.5f > mask_rgba.z) ? 0.0f : 1.0f, ov_b);

    // Base + detail normal blend and tangent->world transform
    float bn_x = mad(norm_rg.x, 2.0f, -1.0f);
    float bn_y = mad(norm_rg.y, 2.0f, -1.0f);
    float rn_k = mad(bn_x, -det_nx, mad(bn_y, -det_ny, 2.0f)) * 0.5f;
    float tn_y = mad(rn_k, bn_y, det_ny);
    float tn_x = mad(rn_k, bn_x, det_nx);
    float tn_z = sqrt(max(asfloat(0x38d1b717u), mad(-tn_x, tn_x, mad(-tn_y, tn_y, 1.0f))));

    float nz_x = mul_legacy(N_norm.x, tn_z);
    float nz_y = mul_legacy(N_norm.y, tn_z);
    float nz_z = mul_legacy(N_norm.z, tn_z);

    if (c_60w != 1.0f)
    {
        tn_x *= c_60w;
        tn_y *= c_60w;
    }

    float wn_y   = mad(T_norm.y, tn_x, mad(B_norm.y, tn_y, nz_y));
    float wn_x   = mad(T_norm.x, tn_x, mad(B_norm.x, tn_y, nz_x));
    float wn_z   = mad(T_norm.z, tn_x, mad(B_norm.z, tn_y, nz_z));
    float wn_inv = rsqrt(mad(wn_z, wn_z, mad(wn_x, wn_x, wn_y * wn_y)));
    float N_x    = mul_legacy(wn_x, wn_inv);
    float N_y    = mul_legacy(wn_y, wn_inv);
    float N_z    = mul_legacy(wn_z, wn_inv);

    // sRGB -> Linear on CBV tint color + smoothstep color blend
    float3 lin_a0 = float3(srgb_to_lin(c_a0.x), srgb_to_lin(c_a0.y), srgb_to_lin(c_a0.z));

    float s_a   = saturate(mw_inv + mw_inv);
    float s_b   = saturate((0.5f - mw_prod) * 2.0f);
    float w_vtx = mad(c_90zw.y, mad(s_a * s_a, mad(s_a, -2.0f, 3.0f), -mw_inv), mw_inv);
    float w_cbv = c_90zw.y * ((s_b * s_b) * mad(s_b, -2.0f, 3.0f));

    float v_r   = mad(w_vtx, input.col1.x - 1.0f, 1.0f);
    float v_g   = mad(w_vtx, input.col1.y - 1.0f, 1.0f);
    float v_b   = mad(w_vtx, input.col1.z - 1.0f, 1.0f);
    float col_r = alb_r * mad(lin_a0.x - v_r, w_cbv, v_r);
    float col_g = alb_g * mad(lin_a0.y - v_g, w_cbv, v_g);
    float col_b = alb_b * mad(lin_a0.z - v_b, w_cbv, v_b);

    // Frame/global constants (Table A + 1760)
    RawView v_a6e0 = open_raw(tableA, 1760u);
    ByteAddressBuffer b_a6e0 = ResourceDescriptorHeap[v_a6e0.slot];
    float4 a6e0_304_316 = asfloat(b_a6e0.Load4(v_a6e0.shift + 304u)); // +304, +308, +312, +316
    float2 a6e0_320_324 = asfloat(b_a6e0.Load2(v_a6e0.shift + 320u)); // +320, +324
    uint   frame_idx    = b_a6e0.Load(v_a6e0.shift + 1520u);
    float2 a6e0_1728    = asfloat(b_a6e0.Load2(v_a6e0.shift + 1728u));

    // Per-object wetness flags & ID (Table B + 32)
    RawView v_b20 = open_raw(tableB, 32u);
    ByteAddressBuffer b_b20 = ResourceDescriptorHeap[v_b20.slot];
    float b20_0   = asfloat(b_b20.Load(v_b20.shift));
    uint  b20_12  = b_b20.Load(v_b20.shift + 12u);
    uint  obj_idx = b_b20.Load(v_b20.shift + 20u);

    float b20_wet_byte = asfloat(0x3b808081u) * float(b20_12 & 255u);
    bool  is_flag_11   = ((b20_12 >> 11u) & 1u) == 1u;

    // Rain shadow & puddle / wetness calculation (Table A + 1600)
    RawView v_a640 = open_raw(tableA, 1600u);
    ByteAddressBuffer b_a640 = ResourceDescriptorHeap[v_a640.slot];
    uint  a640_504 = b_a640.Load(v_a640.shift + 504u);
    float wet_cap  = mad(asfloat(0x3f010101u), 1.0f, -f16tof32(a640_504 >> 16u));

    float rain_wet = 0.0f;
    if (b20_0 <= 0.0f && wet_cap != 0.0f)
    {
        uint2 a640_532   = b_a640.Load2(v_a640.shift + 532u);
        uint  rain_flags = a640_532.x;
        float puddle_sc  = asfloat(a640_532.y);
        float a640_232   = asfloat(b_a640.Load(v_a640.shift + 232u));
        float wet_up     = saturate(asfloat(0x3fc4ec4fu) * mad(-a640_232, 1.0f, n_z));

        if ((rain_flags & 1u) != 0u)
        {
            float3 sc   = asfloat(b_a640.Load3(v_a640.shift + 172u));
            float3 sb   = asfloat(b_a640.Load3(v_a640.shift + 184u));
            uint2  p468 = b_a640.Load2(v_a640.shift + 468u);

            float su = mad(sc.x, rel_pos.x, sb.x);
            float sv = mad(sc.y, rel_pos.y, sb.y);
            float sz = saturate(mad(sc.z, rel_pos.z, sb.z));

            uint t5184_slot = min(t_tables.Load(((tableA + 5184u) >> 5u) << 2u), NULL_SLOT);
            Texture2D<float4> tex_rain_esm = ResourceDescriptorHeap[t5184_slot];
            float esm_d = tex_rain_esm.Sample(s_lin1, float2(su, sv)).x;

            if (wet_up != 0.0f)
            {
                float h1_lo  = f16tof32(p468.y);
                float h1_hi  = f16tof32(p468.y >> 16u);
                float inv_d1 = rcp_pos_inf(mad(h1_lo, 1.0f, -h1_hi));

                float h0_lo  = f16tof32(p468.x);
                float h2_lo  = f16tof32(a640_504);
                float inv_d2 = rcp_pos_inf(mad(h0_lo, 1.0f, -h2_lo));

                float t_esm    = saturate(inv_d1 * mad(sz - esm_d, 1.0f, -h1_hi));
                float h0_hi    = f16tof32(p468.x >> 16u);
                float e_val    = exp2((asfloat(0xbfb8aa3bu) * t_esm) * h0_hi);
                float rain_vis = saturate(mul_legacy(inv_d2, mad(e_val, 1.0f, -h2_lo)));

                if (rain_vis != 0.0f)
                {
                    uint  a640_548   = b_a640.Load(v_a640.shift + 548u);
                    float puddle_u   = mad(puddle_sc, vpos_x - eye_origin.x, 0.5f);
                    float puddle_v   = mad(puddle_sc, vpos_y - eye_origin.y, 0.5f);
                    uint  t3136_slot = min(t_tables.Load(((tableA + 3136u) >> 5u) << 2u), NULL_SLOT);
                    Texture2D<float4> tex_puddle = ResourceDescriptorHeap[t3136_slot];
                    float puddle_s   = tex_puddle.SampleLevel(smp66, float2(puddle_u, puddle_v), 0.0f).x;
                    float wet_lo     = f16tof32(a640_548 & 0xffffu);
                    float wet_hi     = f16tof32(a640_548 >> 16u);
                    float wet_puddle = med3_f(puddle_s, wet_lo, wet_hi);
                    rain_wet = ((wet_puddle * rain_vis) * wet_up) * wet_cap;
                }
            }
        }
        else if (wet_up != 0.0f)
        {
            float3 sb = asfloat(b_a640.Load3(v_a640.shift + 160u));
            float3 sc = asfloat(b_a640.Load3(v_a640.shift + 148u));
            float  su = mad(sc.x, rel_pos.x, sb.x);
            float  sv = mad(sc.y, rel_pos.y, sb.y);
            float  sz = saturate(mad(sc.z, rel_pos.z, sb.z));

            uint t5216_slot = min(t_tables.Load(((tableA + 5216u) >> 5u) << 2u), NULL_SLOT);
            Texture2D<float4> tex_rain_pcf = ResourceDescriptorHeap[t5216_slot];
            float rain_vis = tex_rain_pcf.SampleCmpLevelZero(s_cmp0, float2(su, sv), sz);

            if (rain_vis != 0.0f)
            {
                uint  a640_548   = b_a640.Load(v_a640.shift + 548u);
                float puddle_u   = mad(puddle_sc, vpos_x - eye_origin.x, 0.5f);
                float puddle_v   = mad(puddle_sc, vpos_y - eye_origin.y, 0.5f);
                uint  t3136_slot = min(t_tables.Load(((tableA + 3136u) >> 5u) << 2u), NULL_SLOT);
                Texture2D<float4> tex_puddle = ResourceDescriptorHeap[t3136_slot];
                float puddle_s   = tex_puddle.SampleLevel(smp66, float2(puddle_u, puddle_v), 0.0f).x;
                float wet_lo     = f16tof32(a640_548 & 0xffffu);
                float wet_hi     = f16tof32(a640_548 >> 16u);
                float wet_puddle = med3_f(puddle_s, wet_lo, wet_hi);
                rain_wet = ((wet_puddle * rain_vis) * wet_up) * wet_cap;
            }
        }
    }

    float wet_alt     = is_flag_11 ? 0.0f : (b20_wet_byte * wet_cap);
    float wetness     = max(rain_wet, wet_alt);
    float dry_floor   = max(c_10.y, is_flag_11 ? b20_wet_byte : 0.0f);
    float wet_dry     = saturate(mad(10.0f, -wetness, 1.0f));
    float wet_clamped = clamp(mad(-wet_dry, dry_floor, wetness), -1.0f, 1.0f);

    // View vector & grazing Fresnel^10 roughness
    float v_inv    = rsqrt(mad(vpos_z, vpos_z, mad(vpos_x, vpos_x, vpos_y * vpos_y)));
    float neg_vinv = -v_inv;
    float V_y      = mul_legacy(vpos_y, neg_vinv);
    float V_x      = mul_legacy(vpos_x, neg_vinv);
    float V_z      = mul_legacy(vpos_z, neg_vinv);

    float ndotv = mad(-N_z, -V_z, mad(N_x, V_x, -mul_legacy(N_y, -V_y)));
    float fres  = saturate(1.0f - ndotv);
    float f2    = fres * fres;
    float f4    = f2 * f2;
    float f8    = f4 * f4;
    float f10   = f8 * f2;
    float rough_pre_aa = (f10 * mad(c_10.w + 1.0f, base_rough, -base_rough)) + base_rough;

    // Specular AA via exact quad-swizzle lane0/lane1/lane2 differences
    float rough_final = rough_pre_aa;
    if (c_80y > 0.0f)
    {
        float dny_x, dny_y, dnx_x, dnx_y, dnz_x, dnz_y;
        quad_dxy(N_y, dny_x, dny_y);
        quad_dxy(N_x, dnx_x, dnx_y);
        quad_dxy(N_z, dnz_x, dnz_y);
        float sum_x = mad(dnz_x, dnz_x, mad(dnx_x, dnx_x, dny_x * dny_x));
        float sum_y = mad(dnz_y, dnz_y, mad(dnx_y, dnx_y, dny_y * dny_y));
        float spec_aa_s = asfloat(b_a6e0.Load(v_a6e0.shift + 1568u)) + 1.0f;
        float aa = sqrt(min(asfloat(0x3e3851ecu), ((c_80y * asfloat(0x3e22f983u)) * (sum_y + sum_x)) * spec_aa_s));
        rough_final = saturate(aa + rough_pre_aa);
    }

    // Distance rational curve for backscatter/roughness-scale channel
    float inv_dspan = rcp_pos_inf(a6e0_304_316.w - a6e0_304_316.z);
    float d_x       = saturate(inv_dspan * (input.pos.w - a6e0_304_316.z));
    float k_sqrt    = 1.0f - sqrt(abs(a6e0_320_324.x));
    float k_val     = (a6e0_320_324.x > 0.0f) ? rcp(k_sqrt) : k_sqrt;
    float p_val     = a6e0_320_324.y;
    float curve_raw;
    if (p_val > d_x)
    {
        curve_raw = (p_val * d_x) * rcp(((p_val - d_x) * k_val) + d_x);
    }
    else
    {
        float denom = (asfloat(0x3f800008u) - d_x) - ((p_val - d_x) * k_val);
        curve_raw   = mad((1.0f - p_val) * (d_x - 1.0f), rcp(denom), 1.0f);
    }
    float curve = saturate(curve_raw);

    // IGN dither (frame_idx + 19)
    float f_ign1 = float((frame_idx + 19u) & 63u);
    float ix1    = mad(asfloat(0x40b2d2d8u), f_ign1, input.pos.x);
    float iy1    = mad(asfloat(0x40b2d2d8u), f_ign1, input.pos.y);
    float ign1   = frac_rdna(asfloat(0x4253ee82u) * frac_rdna(mad(asfloat(0x3d897143u), ix1, asfloat(0x3bbf4590u) * iy1)));
    float dither = mad(ign1, asfloat(0x3c008081u), asfloat(0xbb808081u));

    // Quad-wide SSS & material-ID packing (replaces dead QuadOp(0) branch)
    uint  mat_id       = (mask_rgba.w > 0.5f) ? uint(c_20.x) : 0u;
    float s_pair       = QuadReadAcrossX(s_val) + s_val;
    bool  quad_has_sss = (s_pair + QuadReadAcrossY(s_pair)) > 0.0f;
    uint  m_pair       = QuadReadAcrossX(mat_id) + mat_id;
    bool  quad_has_mat = (m_pair + QuadReadAcrossY(m_pair)) != 0u;

    uint mrt0_w_id   = quad_has_sss ? 5u : 0u;
    uint mrt2_w_bits = quad_has_sss ? asuint(s_val) : 0u;
    if (quad_has_mat)
    {
        float s_dith    = saturate(mad(asfloat(0x3e088889u), ign1, s_val + asfloat(0xbd888889u)));
        uint  packed_sm = ((uint(15.0f * s_dith) << 4u) | mat_id) & 255u;
        mrt0_w_id       = quad_has_sss ? 27u : 26u;
        float m_val     = quad_has_sss ? (asfloat(0x3b808081u) * float(packed_sm))
                                       : (asfloat(0x3b808081u) * float(mat_id));
        mrt2_w_bits     = asuint(m_val);
    }
    float mrt0_w = asfloat(0x3b808081u) * float(mrt0_w_id & 255u);
    float mrt2_w = (mrt0_w_id != 0u) ? asfloat(mrt2_w_bits) : 0.5f;

    // Backscatter / signed-sqrt channel (mrt3.x)
    float vn_dot    = mad(n_z, V_z, mad(n_x, V_x, n_y * V_y));
    float denom_t   = mul_legacy(asfloat(0x40384a12u) * max(asfloat(0x3e31ceafu), vn_dot), a6e0_304_316.y);
    float t_coef    = mad(a6e0_304_316.y - a6e0_304_316.x, curve, a6e0_304_316.x);
    float m_base    = c_10.x + (c_0w * ((mask_rgba.z + asfloat(0xbefcfcfdu)) + ov_res));
    float signed_v  = (t_coef * m_base) * rcp(denom_t);
    float signed_sq = asfloat((asuint(signed_v) & 0x80000000u) | (asuint(sqrt(abs(signed_v))) & 0x7fffffffu));

    // Motion vector (mrt4.xy)
    float inv_w = rcp(input.tc10.w);
    float mv_x  = ((input.tc10.x * inv_w) - input.pos.x) + (bv_68.x * 0.5f);
    float mv_y  = ((input.tc10.y * inv_w) - input.pos.y) + (bv_68.y * 0.5f);

    // 24-bit Octahedral normal packing (mrt1.yzw)
    float inv_l1 = rcp((abs(N_y) + abs(N_x)) + abs(N_z));
    float pn_x   = mul_legacy(N_x, inv_l1);
    float pn_y   = mul_legacy(N_y, inv_l1);
    float n_fold = saturate(mul_legacy(N_z, -inv_l1));
    float oct_x  = mad(N_x, inv_l1, (pn_x >= 0.0f) ? n_fold : -n_fold);
    float oct_y  = mad(N_y, inv_l1, (pn_y >= 0.0f) ? n_fold : -n_fold);
    uint  u12_x  = uint(mad(2047.5f, oct_x, 2047.5f));
    uint  u12_y  = uint(mad(2047.5f, oct_y, 2047.5f));
    uint  pack24 = (u12_y << 12u) | u12_x;

    // Diffuse & perceptual F0 encoding (mrt0.rgb, mrt2.rgb)
    float max_c     = max(max(col_r, col_g), col_b);
    float inv_f0s   = rcp_pos_inf(a6e0_1728.y - a6e0_1728.x);
    float f0_t      = saturate(inv_f0s * (max_c - a6e0_1728.x));
    float f0_k      = saturate(mad(c_20.y, asfloat(0x3d23d70au), asfloat(0x3d23d70au)));
    float metal     = orm_rg.x;
    float one_m_met = saturate(1.0f - metal);
    float base_f0   = mad(-f0_t, f0_k, 1.0f);
    float spec_r    = mad(metal, -mad(-f0_t, f0_k, col_r), base_f0);
    float spec_g    = mad(metal, -mad(-f0_t, f0_k, col_g), base_f0);
    float spec_b    = mad(-mad(-f0_t, f0_k, col_b), metal, base_f0);

    PSOutput o;
    o.mrt0 = float4(
        one_m_met * col_r,
        one_m_met * col_g,
        one_m_met * col_b,
        mrt0_w);
    o.mrt1 = float4(
        1.0f - rough_final,
        asfloat(0x3b808081u) * float(u12_x & 255u),
        asfloat(0x3b808081u) * float((pack24 >> 8u) & 255u),
        asfloat(0x3b808081u) * float((pack24 >> 16u) & 255u));
    o.mrt2 = float4(
        sqrt(1.0f - sqrt(spec_r)),
        sqrt(1.0f - sqrt(spec_g)),
        sqrt(1.0f - sqrt(spec_b)),
        mrt2_w);
    o.mrt3 = float4(
        saturate(saturate(mad(signed_sq, 0.5f, 0.5f)) + dither),
        saturate(dither + wet_clamped),
        asfloat(0x3b808081u) * float(obj_idx & 255u),
        asfloat(0x3b808081u) * float((obj_idx >> 8u) & 255u));
    o.mrt4 = float2(mv_x, mv_y);
    return o;
}
