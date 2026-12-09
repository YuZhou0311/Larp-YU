// 6318f669e4f17d65, pixel: final full-screen post-processing / tonemapping / LUT / dithering pass
// (1 triangle from vertex 7affbd5bbaa830f3 across the 4K output, no depth test, no blend).
//
// Sibling of 7c649c422f6208e4.pixel with one extra premultiplied-alpha composite of table B +0x140
// (SampleLevel with s2 at LOD 0) onto the scene color from table B +0x4c0. Every other table offset,
// constant row, texture/buffer read, branch, and output channel matches 6318f669e4f17d65's translated
// DXIL (verified instruction-for-instruction against the console translation).
//
// Key lossless optimizations over the raw translated DXIL:
// - Eliminates all 12 wave-uniform WaveReadLaneFirst shuffles (proven lane-invariant in the console ISA).
// - Hoists and deduplicates table list lookups, heap handles, CBV rows (B +0x540, B +0x500),
//   typed buffer element B +0, and raw buffer reads (A +0xc0, B +0x60 vectorized Load4/Load2).
// - Reuses the (x & 63, y & 63, frame & 31) blue-noise texel of A +0x2a0 between bloom dithering and
//   final output dithering on the ACES path (same integer coordinates for all screen pixels >= 0).
// - Computes the radial vignette falloff (CB rows 0x250..0x280) once instead of twice, branching
//   between its two exp2 arms instead of evaluating both unconditionally.
// - Collapses the 15-branch translated 1D shoulder/toe curve (B +0x2c0) into a clean 3-branch helper.
// - Uses clean vector float3 math with safe_log2 / isfinite guards before 3D LUT lookups.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[3]; }; // ud[2].x = table A, ud[2].y = table B

ByteAddressBuffer _9  : register(t252, space1); // table lists of view slots
ByteAddressBuffer _10 : register(t253, space1); // per-slot raw view byte shift

SamplerState _12 : register(s0, space0);
SamplerState _13 : register(s1, space0);
SamplerState _14 : register(s2, space0);

ByteAddressBuffer heap_bab(uint i)       { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_tex2d(uint i)     { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Buffer<float4> heap_buf(uint i)          { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture1D<float4> heap_tex1d(uint i)     { Texture1D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture3D<float4> heap_tex3d(uint i)     { Texture3D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_tex2darr(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }

uint table_word(uint base, uint off)
{
    return _9.Load(((base + off) >> 5u) << 2u);
}

uint table_slot(uint base, uint off)
{
    return min(table_word(base, off), NULL_SLOT);
}

ByteAddressBuffer load_cb_view(uint word, out uint base_off)
{
    bool hi = (word >> 31u) != 0u;
    base_off = hi ? (word << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : word, NULL_SLOT);
    return heap_bab(slot);
}

ByteAddressBuffer load_raw_view(uint word, out uint base_off)
{
    bool hi = (word >> 31u) != 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : word, NULL_SLOT);
    base_off = hi ? (word << 4u) : _10.Load(min(slot, 2097151u) << 2u);
    return heap_bab(slot);
}

#define CB4(off) asfloat(cb.Load4(cb_base + (off##u)))
#define CB1(off) asfloat(cb.Load(cb_base + (off##u)))

float max_zero(float x) { return x > 0.0f ? x : 0.0f; }
float3 max_zero3(float3 v) { return float3(max_zero(v.x), max_zero(v.y), max_zero(v.z)); }
float med3f(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }
float signf(float x) { return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); }
float safe_log2(float x) { float r = (x > 0.0f && isfinite(x)) ? log2(x) : -126.0f; return isfinite(r) ? r : -126.0f; }

float apply_tone_curve(float v, float4 r530, float2 r540, float2 r500_yz, Texture1D<float4> lut)
{
    if (v < r530.x)
        return mad(r540.x, v - r530.x, r530.z);
    if (v > r530.y)
        return mad(r540.y, v - r530.y, r530.w);
    return lut.SampleLevel(_13, mad(r500_yz.x, v, r500_yz.y), 0.0f).x;
}

struct PSInput
{
    float4 pos : SV_Position;
    float4 tc0 : TEXCOORD0;
    float  tc1 : TEXCOORD1;
};

struct PSOutput
{
    float4 color : SV_Target0;
};

PSOutput main(PSInput input)
{
    const uint tableA = ud[2].x;
    const uint tableB = ud[2].y;
    const float2 uv = input.tc0.xy;

    // Table B +0x540: main post-processing constant buffer.
    uint cb_base;
    ByteAddressBuffer cb = load_cb_view(table_word(tableB, 1344u), cb_base);

    // Table B +0x500: transfer / output mode constants (used in SDR path and output dither/clamp).
    uint cb500_base;
    ByteAddressBuffer cb500 = load_cb_view(table_word(tableB, 1280u), cb500_base);

    // Table A +0xc0 and +0x2a0: blue-noise frame index & 64x64x32 texture array (used in ACES bloom & final dither).
    uint a_c0_base;
    ByteAddressBuffer a_c0 = load_raw_view(table_word(tableA, 192u), a_c0_base);
    Texture2DArray<float4> tex_noise = heap_tex2darr(table_slot(tableA, 672u));

    // Row 0x510 (.y = ACES/filmic enable, .w = gamma exponent) & optional row 0x500 (1D curve enable + scale/bias).
    const float4 r510 = CB4(1296);
    const bool use_aces = asuint(r510.y) != 0u;
    float4 r500 = 0.0f;
    bool use_1d_curve = false;
    if (use_aces)
    {
        r500 = CB4(1280);
        use_1d_curve = asuint(r500.x) != 0u;
    }

    const float4 r310 = CB4(784);

    // Scene color (B +0x4c0) and overlay premultiplied-alpha composite (B +0x140).
    // Depth (B +0x400) & CB row 0x000 are deferred to the depth-stratified secondary LUT branch
    // inside `use_aces` (only reader of `linear_depth`), saving 8.29M full-4K depth samples/frame
    // whenever secondary depth LUTs are disabled or on the non-ACES path.
    const float3 scene_rgb = heap_tex2d(table_slot(tableB, 1216u)).Sample(_13, uv).xyz;
    const float4 over_rgba = heap_tex2d(table_slot(tableB, 320u)).SampleLevel(_14, uv, 0.0f);
    const float3 base_rgb = mad(1.0f - over_rgba.w, scene_rgb, over_rgba.xyz);

    // Vertical & horizontal screen-space color grading gradients driven by B +0x80 texels (2,0) & (3,0).
    const float4 r290 = CB4(656);
    const float4 r2a0 = CB4(672);
    const float4 r2b0 = CB4(688);
    const float4 r2c0 = CB4(704);
    const float4 r2d0 = CB4(720);
    const float4 r2e0 = CB4(736);
    const float4 r2f0 = CB4(752);
    const float4 r300 = CB4(768);
    const float  r320 = CB1(800);

    Texture2D<float4> tex_b80 = heap_tex2d(table_slot(tableB, 128u));
    const float3 g_v = tex_b80.Load(int3(2, 0, 0)).xyz;
    const float3 g_h = tex_b80.Load(int3(3, 0, 0)).xyz;

    const float vy_lo = saturate(r290.w + saturate(r2c0.y * uv.y));
    const float vy_hi = saturate(saturate(r2c0.x * saturate(uv.y - r2a0.w)) - r2b0.w);

    const float3 v0 = max(r320, mad(r2c0.z, g_v.x, r290.xyz));
    const float3 v1 = max(r320, mad(r2c0.w, g_v.y, r2a0.xyz));
    const float3 v2 = max(r320, mad(r2d0.x, g_v.z, r2b0.xyz));
    const float3 vm = mad(r310.z, mad(v2 + v0, 0.5f, -v1), v1);
    const float3 v_lo = mad(vm - v0, vy_lo, v0);
    const float3 v_hi = mad(v2 - vm, vy_hi, vm);
    const float3 v_grade = mad(v_hi - v_lo, uv.y, v_lo);

    const float hx_lo = saturate(r2e0.x + saturate(r300.z * uv.x));
    const float hx_hi = saturate(saturate(r300.y * saturate(uv.x - r2f0.x)) - r300.x);

    const float3 h0 = max(r320, mad(r300.w, g_h.x, r2d0.yzw));
    const float3 h1 = max(r320, mad(r310.x, g_h.y, r2e0.yzw));
    const float3 h2 = max(r320, mad(r310.y, g_h.z, r2f0.yzw));
    const float3 hm = mad(r310.w, mad(h2 + h0, 0.5f, -h1), h1);
    const float3 h_lo = mad(hm - h0, hx_lo, h0);
    const float3 h_hi = mad(h2 - hm, hx_hi, hm);
    const float3 h_grade = mad(h_hi - h_lo, uv.x, h_lo);

    float3 rgb = (base_rgb * v_grade) * h_grade;

    // Radial vignette falloff (rows 0x250..0x280), computed once and shared by both B +0x480 blend and color tint.
    const float2 r050 = CB4(80).xy;
    const float4 r260 = CB4(608);
    float vignette_w = 0.0f;
    if (asuint(r260.w) != 0u)
    {
        const float4 r250 = CB4(592);
        const float4 r270 = CB4(624);
        const float4 r280 = CB4(640);
        const float2 d = uv - r250.xy;
        const float dx = r250.z * mad(r270.y, d.y, r270.x * d.x);
        const float dy = r250.w * mad(r270.w, d.y, r270.z * d.x);
        const float dist = max_zero(r280.w * mad(dx, dx, mad(dy, dy, -r280.x)));
        float curve;
        if (dist < 1.0f)
        {
            curve = 1.0f - exp2(-10.0f * dist);
        }
        else
        {
            curve = 0.9980499744415283203125f + ((dist > 1.0f) ? exp2(10.0f * (dist - 2.0f)) : 0.0f);
        }
        vignette_w = r260.w * curve;
    }

    // Optional secondary frame blend (B +0x480).
    if (asuint(r050.x) != 0u)
    {
        const float blend_t = saturate(mad(saturate(vignette_w), r050.y, r050.x));
        const float3 alt_rgb = heap_tex2d(table_slot(tableB, 1152u)).Sample(_13, uv).xyz;
        rgb = mad(alt_rgb - rgb, blend_t, rgb);
    }

    // Exposure scale from raw view A +0x80.
    uint a_80_base;
    ByteAddressBuffer a_80 = load_raw_view(table_word(tableA, 128u), a_80_base);
    const float exposure_mul = asfloat(a_80.Load(a_80_base));
    rgb *= exposure_mul;

    const float luma_exp = mad(0.07209999859333038330078125f, rgb.z,
                           mad(0.2125000059604644775390625f,  rgb.x,
                               0.7153999805450439453125f *    rgb.y));
    const float luma_inv = 0.039999999105930328369140625f / (0.039999999105930328369140625f + luma_exp);

    // Apply radial vignette tint (row 0x260.xyz).
    if (asuint(r260.w) != 0u)
    {
        rgb = mad(mad(r260.xyz, rgb, -rgb), vignette_w, rgb);
    }

    // Blue-noise pixel coordinates and frame slice (shared between bloom dithering and output dithering).
    const uint noise_layer = a_c0.Load(a_c0_base + 1520u) & 31u;
    const uint px = uint(input.pos.x) & 63u;
    const uint py = uint(input.pos.y) & 63u;
    float cached_noise_xy = 0.0f;

    float3 graded;
    if (use_aces)
    {
        // Local tone-mapping gain (optional, row 0x3c0).
        const float4 r3c0 = CB4(960);
        float ltm_gain = 1.0f;
        if (asuint(r3c0.x) != 0u)
        {
            const float2 hist_yz = tex_b80.Load(int3(4, 0, 0)).yz;
            const float log_exp  = log2(input.tc0.z);
            const float log_lum  = log2(9.9999999392252902907785028219223e-09f + luma_exp);
            const float log_min  = log2(9.9999999392252902907785028219223e-09f + hist_yz.x);
            const float log_span = log2(9.9999999392252902907785028219223e-09f + hist_yz.y) - log_min;
            const float z_coord  = mad(0.96875f * (log_lum - log_min), 1.0f / max(9.9999999392252902907785028219223e-09f, log_span), 0.015625f);
            const float2 grid_xy = heap_tex3d(table_slot(tableB, 1184u)).Sample(_13, float3(uv, z_coord)).xy;
            const float  base_l  = heap_tex2d(table_slot(tableB, 928u)).Sample(_13, uv).x;
            const float  local_l = (grid_xy.y < 0.001000000047497451305389404296875f) ? base_l : (grid_xy.x / grid_xy.y);
            const float  ev_tot  = log_exp + log_lum;
            const float  ev_base = mad(CB1(976), base_l - local_l, local_l + log_exp);
            const float  ev_off  = 2.4739310741424560546875f + ev_base;
            const float  slope   = (ev_off > 0.0f) ? r3c0.z : r3c0.y;
            ltm_gain = exp2(mad(slope, ev_off, mad(r3c0.w, ev_tot - ev_base, -2.4739310741424560546875f - ev_tot)));
        }

        // Dithered bloom composite (B +0x4e0 sampled with s2, jittered by A +0x2a0 & B +0x520 row 0x40).
        const float2 r040 = CB4(64).xy;
        const float4 r520 = CB4(1312);
        uint cb520_base;
        ByteAddressBuffer cb520 = load_cb_view(table_word(tableB, 1312u), cb520_base);
        const float2 jitter_scale = asfloat(cb520.Load4(cb520_base + 64u).xy) * r040.y;

        cached_noise_xy = tex_noise.Load(int4(px, py, noise_layer, 0)).x;
        const float noise_yx = tex_noise.Load(int4(py, px, noise_layer, 0)).x;
        const float2 bloom_uv = mad(jitter_scale, mad(float2(cached_noise_xy, noise_yx), 2.0f, -1.0f), uv);
        const float3 bloom_rgb = heap_tex2d(table_slot(tableB, 1248u)).Sample(_14, bloom_uv).xyz * exposure_mul;

        float3 c = max_zero3(mad(r040.x, bloom_rgb, rgb * ltm_gain) * input.tc0.z);

        // Optional pivot gamma adjustment (row 0x520.xy, row 0x510.w).
        if (asuint(r520.y) != 0u)
        {
            const float inv_pivot = 1.0f / r520.x;
            c = r520.x * exp2(r510.w * log2(c * inv_pivot));
        }

        // Optional 1D per-channel tone curve (B +0x2c0, rows 0x530/0x540/0x500).
        if (use_1d_curve)
        {
            const float4 r530 = CB4(1328);
            const float2 r540 = CB4(1344).xy;
            Texture1D<float4> lut1d = heap_tex1d(table_slot(tableB, 704u));
            c.x = apply_tone_curve(c.x, r530, r540, r500.yz, lut1d);
            c.y = apply_tone_curve(c.y, r530, r540, r500.yz, lut1d);
            c.z = apply_tone_curve(c.z, r530, r540, r500.yz, lut1d);
        }

        // Log-domain 3D color grading LUT (B +0x240) with NaN/Inf safety.
        const float3 c_safe = float3(
            isfinite(c.x) ? c.x : 0.0f,
            isfinite(c.y) ? c.y : 0.0f,
            isfinite(c.z) ? c.z : 0.0f) + 0.00310505204834043979644775390625f;
        const float3 lut_uv0 = mad(
            0.069264076650142669677734375f,
            float3(safe_log2(c_safe.x), safe_log2(c_safe.y), safe_log2(c_safe.z)),
            0.5922052860260009765625f);
        float3 lut_col = heap_tex3d(table_slot(tableB, 576u)).SampleLevel(_13, lut_uv0, 0.0f).xyz;

        // Optional depth-stratified secondary & tertiary 3D LUTs (B +0x60 control raw buffer).
        uint b60_base;
        ByteAddressBuffer b60 = load_raw_view(table_word(tableB, 96u), b60_base);
        if (int(b60.Load(b60_base)) >= 1)
        {
            const float4 r000 = CB4(0);
            const float depth_raw = heap_tex2d(table_slot(tableB, 1024u)).SampleLevel(_12, uv, 0.0f).x;
            const float linear_depth = r000.z / ((r000.w + 1.0f) - depth_raw);

            const float3 lut_uv1 = mad(0.96969699859619140625f, lut_col, 0.01515151560306549072265625f);
            const float3 lut1 = heap_tex3d(table_slot(tableB, 768u)).SampleLevel(_13, lut_uv1, 0.0f).xyz;
            const float4 p0 = asfloat(b60.Load4(b60_base + 16u));
            const float4 p1 = asfloat(b60.Load4(b60_base + 32u));
            const float2 p2 = asfloat(b60.Load2(b60_base + 48u));
            const float3 mask_rgb = heap_tex2d(table_slot(tableB, 1120u)).Sample(_13, uv).xyz;

            const float w1_a = (p0.z > linear_depth)
                ? saturate((linear_depth - p0.x) * p0.y)
                : saturate(1.0f - p0.w * (linear_depth - p0.z));
            const float w1 = saturate(w1_a + p1.x);
            lut_col = mad(lut1 - lut_col, w1, lut_col);

            const float3 lut_uv2 = mad(0.96969699859619140625f, lut_col, 0.01515151560306549072265625f);
            const float3 lut2 = heap_tex3d(table_slot(tableB, 192u)).SampleLevel(_13, lut_uv2, 0.0f).xyz;
            const float w2_a = (p1.w > linear_depth)
                ? saturate((linear_depth - p1.y) * p1.z)
                : saturate(1.0f - p2.x * (linear_depth - p1.w));
            const float w2 = saturate(w2_a + p2.y);
            const float mask_luma = mad(0.072200000286102294921875f, mask_rgb.z,
                                    mad(0.2125999927520751953125f,   mask_rgb.x,
                                        0.715200006961822509765625f * mask_rgb.y));
            lut_col = mad((lut2 - lut_col) * w2, mask_luma, lut_col);
        }

        // Final 3D ODT / display LUT (B +0x3e0).
        const float inv_dim = 1.0f / r520.z;
        const float lut_scale = (r520.z - 1.0f) * inv_dim;
        const float lut_bias  = 0.5f * inv_dim;
        const float3 lin = mad(0.180000007152557373046875f,
                               exp2(14.0f * (lut_col - 0.4183773100376129150390625f)),
                               1.0000000116860974230803549289703e-07f);
        const float3 odt_uv = mad(lut_scale, mad(0.071428574621677398681640625f, log2(lin), 0.59508669376373291015625f), lut_bias);
        graded = heap_tex3d(table_slot(tableB, 992u)).SampleLevel(_13, odt_uv, 0.0f).xyz;
    }
    else
    {
        // Local exposure weights (B +0 typed buffer or row 0x3e0.zw): sunk into `!use_aces` (draw-uniform)
        // since `local_exp` is read exclusively by the legacy rational filmic tonemapper below.
        const bool flag_410 = cb.Load(cb_base + 1040u) != 0u;
        float2 local_w;
        if (flag_410)
        {
            local_w = heap_buf(table_slot(tableB, 0u)).Load(0u).xy;
        }
        else
        {
            local_w = CB4(992).zw;
        }
        local_w = saturate(local_w);

        float local_exp = input.tc0.z;
        if ((asuint(local_w.x) | asuint(local_w.y)) != 0u)
        {
            float4 r400 = 0.0f;
            float4 r380 = 0.0f;
            float  r390 = 0.0f;
            uint   slot_1c0 = 0u;
            if (flag_410)
            {
                r400 = CB4(1024);
                if (asuint(r400.w) == 0u)
                    slot_1c0 = table_slot(tableB, 448u);
            }
            else
            {
                r380 = CB4(896);
                r390 = CB1(912);
            }

            const float3 blur_rgb = heap_tex2d(table_slot(tableB, 256u)).Sample(_13, uv).xyz * exposure_mul;
            const float3 r430 = CB4(1072).xyz;
            const float blur_luma = mad(0.07209999859333038330078125f, blur_rgb.z,
                                    mad(0.2125000059604644775390625f,  blur_rgb.x,
                                        0.7153999805450439453125f *    blur_rgb.y));
            const float blur_clamped = med3f(blur_luma, r430.y, r430.z);

            const float4 r3f0 = CB4(1008);
            const float4 r420 = CB4(1056);

            float ev_blur;
            if (flag_410)
            {
                ev_blur = log2(r400.x / max(9.9999999747524270787835121154785e-07f, blur_clamped));
                float adj;
                if (asuint(r400.w) == 0u)
                {
                    const float u = (med3f(ev_blur, r3f0.x, r3f0.y) - r3f0.x) / (r3f0.y - r3f0.x);
                    adj = med3f(heap_tex1d(slot_1c0).SampleLevel(_13, u, 0.0f).x, r3f0.z, r3f0.w);
                }
                else
                {
                    adj = r400.z;
                }
                ev_blur = mad(r400.y, adj, ev_blur);
            }
            else
            {
                ev_blur = mad(r380.y, 0.693147182464599609375f * log2(r380.w + blur_clamped),
                              r380.z + mad(r390, blur_clamped, -10.0f));
            }
            const float b0 = med3f(ev_blur, r420.x, r420.y);
            const float b1 = med3f(r420.z + mad(r420.w * abs(b0), signf(b0), b0), r420.x, r420.y);
            const float ev_mid = mad(local_w.x, b1 - input.tc1, input.tc1);

            float ev_pix;
            if (flag_410)
            {
                ev_pix = log2(r400.x / max(9.9999999747524270787835121154785e-07f, luma_exp));
                float adj;
                if (asuint(r400.w) == 0u)
                {
                    const float u = (med3f(ev_pix, r3f0.x, r3f0.y) - r3f0.x) / (r3f0.y - r3f0.x);
                    adj = med3f(heap_tex1d(slot_1c0).SampleLevel(_13, u, 0.0f).x, r3f0.z, r3f0.w);
                }
                else
                {
                    adj = r400.z;
                }
                ev_pix = mad(r400.y, adj, ev_pix);
            }
            else
            {
                ev_pix = mad(r380.y, 0.693147182464599609375f * log2(r380.w + luma_exp),
                             r380.z + mad(r390, luma_exp, -10.0f));
            }
            const float p0 = med3f(ev_pix, r420.x, r420.y);
            const float p1 = med3f(r420.z + mad(r420.w * abs(p0), signf(p0), p0), r420.x, r420.y);
            local_exp = exp2(mad(local_w.y, p1 - ev_mid, ev_mid));
        }

        // Legacy rational filmic tonemapper (B +0x20 typed buffer elements 0 & 1).
        Buffer<float4> tm_buf = heap_buf(table_slot(tableB, 32u));
        const float4 tm0 = tm_buf.Load(0u);
        const float4 tm1 = tm_buf.Load(1u);
        const float3 x = max_zero3(rgb * local_exp);
        const float3 num = mad(mad(x, tm0.x, tm1.x), x, tm1.y);
        const float3 den = mad(mad(x, tm0.x, tm0.y), x, tm1.z);
        graded = saturate(mad(num, 1.0f / den, -tm1.w) * tm0.z);
    }

    // Optional vignette color tint with 1D falloff LUT (B +0xa0, rows 0x210..0x240).
    const float4 r220 = CB4(544);
    if (asuint(r220.w) != 0u)
    {
        const float4 r210 = CB4(528);
        const float4 r230 = CB4(560);
        const float4 r240 = CB4(576);
        const float2 d = uv - r210.xy;
        const float dx = r210.z * mad(r230.y, d.y, r230.x * d.x);
        const float dy = r210.w * mad(r230.w, d.y, r230.z * d.x);
        const float dist = saturate(mad(dx, dx, mad(dy, dy, -r240.x)) * r240.w);
        const float tint_w = r220.w * heap_tex1d(table_slot(tableB, 160u)).Sample(_13, dist).w;

        const bool hdr_blend = r240.z > 1.0f;
        float3 base_c = hdr_blend ? (graded / (r240.z + graded)) : graded;
        float3 target_c = hdr_blend ? clamp(r220.xyz, 0.0f, 0.5f) : r220.xyz;
        float3 blended = mad(target_c - base_c, tint_w, base_c);
        graded = hdr_blend ? ((r240.z * blended) / max(9.9999999747524270787835121154785e-07f, 1.0f - blended)) : blended;
    }

    // Optional OETF encoding when not using ACES 3D ODT LUT (B +0x500 rows 0x20/0x30).
    if (!use_aces)
    {
        const float  lin_scale = asfloat(cb500.Load4(cb500_base + 32u).w);
        const float3 pow_p     = asfloat(cb500.Load4(cb500_base + 48u).xyz);
        const float3 lin_part  = lin_scale * graded;
        const float3 pow_part  = mad(exp2(pow_p.x * log2(graded)), pow_p.y, -pow_p.z);
        graded = float3(
            (graded.x < 0.003130800090730190277099609375f) ? lin_part.x : pow_part.x,
            (graded.y < 0.003130800090730190277099609375f) ? lin_part.y : pow_part.y,
            (graded.z < 0.003130800090730190277099609375f) ? lin_part.z : pow_part.z);
    }

    // Night / scotopic tint (rows 0x450, 0x460). Guarded by `scot_w > 0` so daylight pixels skip CB4(1104) + LMS math.
    const float2 r460 = CB4(1120).xy;
    const float4 r480 = CB4(1152);
    const float scot_w = saturate(mad(luma_inv, r460.x, r460.y));
    if (scot_w > 0.0f)
    {
        const float4 r450 = CB4(1104);
        const float scot_r = mad(0.1606999933719635009765625f, graded.z, mad(0.324400007724761962890625f, graded.y, 0.514900028705596923828125f * graded.x));
        const float scot_g = max_zero(mad(0.06419999897480010986328125f, graded.z, mad(0.67040002346038818359375f, graded.y, 0.265399992465972900390625f * graded.x)));
        const float scot_b = max_zero(mad(0.85039997100830078125f, graded.z, mad(0.1247999966144561767578125f, graded.y, 0.02480000071227550506591796875f * graded.x)));
        const float scot_s = r450.w * (mad(mad(scot_b + scot_g, 1.0f / max(0.00999999977648258209228515625f, scot_r), 1.0f), 1.33000004291534423828125f, -1.67999994754791259765625f) * scot_g);
        graded = mad(mad(scot_s, r450.xyz, -graded), scot_w, graded);
    }

    // Optional warped lens / screen overlay (B +0x420, rows 0x480/0x490).
    if (asuint(r480.w) != 0u)
    {
        const float4 r490 = CB4(1168);
        const float2 centered = uv - 0.5f;
        const float2 denom = float2(
            mad(r490.z - r490.w, uv.y, r490.w),
            mad(r490.y - r490.x, uv.x, r490.x));
        const float2 ov_uv = mad(r480.z * centered, 1.0f / denom, 0.5f - r480.xy);
        const float3 ov_rgb = heap_tex2d(table_slot(tableB, 1056u)).Sample(_13, ov_uv).xyz;
        graded = mad(r480.w, ov_rgb - graded, graded);
    }

    // Output luma (stored in alpha) and blue-noise dithering (triangular when cb500[0].w != 0).
    const float out_luma = mad(0.07209999859333038330078125f, graded.z,
                           mad(0.2125000059604644775390625f,  graded.x,
                               0.7153999805450439453125f *    graded.y));
    const bool clamp_out = asuint(asfloat(cb500.Load4(cb500_base).w)) == 0u;
    const float3 dither_amp = CB4(384).xyz;
    const float noise_raw = use_aces ? cached_noise_xy : tex_noise.Load(int4(px, py, noise_layer, 0)).x;
    float dither = mad(noise_raw, 2.0f, -1.0f);
    if (!clamp_out)
    {
        dither = (1.0f - sqrt(1.0f - abs(dither))) * signf(dither);
    }

    float3 final_rgb = mad(dither_amp, dither, graded);
    float  final_a   = out_luma;
    if (clamp_out)
    {
        final_rgb = saturate(final_rgb);
        final_a   = saturate(final_a);
    }

    PSOutput output;
    output.color = float4(final_rgb, final_a);
    return output;
}
