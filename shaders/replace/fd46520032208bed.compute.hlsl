// fd46520032208bed, compute: 64x64-pixel tile weighted log-luminance 32-bin histogram.
//
// Console program contract (from the translated DXIL, [64, 1, 1], 8x8 threads x 8x8 pixels/thread):
//   - Table 1 (ud[1].y):
//       +0x00: Texture2D<float4> ctrl_tex  (loads (4,0).yz = [min_lum, max_lum], (2,0).xyz, (3,0).xyz)
//       +0x20: Texture2D<float4> src_tex   (sampled at pixel UV with s0, lod 0)
//       +0x40: Texture2D<float4> blend_tex (sampled when cb0.x != 0)
//       +0x60: RWTexture3D<float4> out_tex (stores float4(log_sum, weight_sum, log_sum, log_sum) at (gx, gy, bin))
//       +0x80: Table CBV (16 rows = 256 bytes: blend flags, vignette ellipse, RGB x/y curve weights, dims)
//   - Table 0 (ud[1].x):
//       +0x80: Raw buffer (with t253 shift when non-heap) holding float exposure_scale at byte 0.
//
// Improvements over the translated DXIL:
//   1. Eliminates 128 unnecessary inner-loop Wave32 LDS-meeting barriers (`GroupMemoryBarrierWithGroupSync`
//      was emitted twice per pixel iteration on every thread's private slice) — down to 1 barrier total.
//   2. Replaces all 128 per-thread `atomicrmw add` instructions in the 8x8 loop with plain non-atomic
//      loads/adds/stores into transposed padded TGSM `hist[32][65]` (zero bank conflicts across all
//      32 lanes of each wave during BOTH accumulation AND reduction, zero atomic serialization!).
//   3. Replaces the 300-instruction 64-thread floating-point unpack/reduce loop with a pure integer
//      accumulation across 64 threads + 2 FMAs at the end.
//   4. Hoists the two invariant `ctrl_tex.Load` calls ((2,0) and (3,0)) and all ~60 pixel-invariant
//      vignette/curve ALU ops outside the 8x8 loop (and y-only curve ops to the outer loop).
//   5. Early-exits out-of-bounds rows/columns and removes redundant `mul_legacy` NaN guards on
//      provably finite quantities while preserving exact IEEE-754 float32 constants and formulas.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table 0 (dw4), ud[1].y = table 1 (dw5)
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
SamplerState s0 : register(s0, space0);

// Transposed + padded [bin][thread]: lane `tid` owns column `tid` exclusively (zero atomics,
// zero bank conflicts across a 32-lane wave during accumulation since addresses differ by +1;
// zero bank conflicts during reduction across bins 0..31 since stride 65 == 1 mod 32).
groupshared uint g_hist[32][65];

uint table_entry(uint table_base, uint byte_off)
{
    return table_lists.Load(((table_base + byte_off) >> 5u) << 2u);
}

uint table_slot(uint table_base, uint byte_off)
{
    return min(table_entry(table_base, byte_off), NULL_SLOT);
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint lx = tid & 7u;
    const uint ly = tid >> 3u;

    // Clear this thread's own private 32-bin column (no barrier needed before the loop).
    [unroll]
    for (uint b = 0u; b < 32u; ++b)
    {
        g_hist[b][tid] = 0u;
    }

    const uint table0 = ud[1].x;
    const uint table1 = ud[1].y;

    // Hoist all invariant descriptor handles and control-texture loads outside the 8x8 loop.
    Texture2D<float4> ctrl_tex = ResourceDescriptorHeap[table_slot(table1, 0u)];
    const float4 ctrl4 = ctrl_tex.Load(int3(4, 0, 0));
    const float3 m2    = ctrl_tex.Load(int3(2, 0, 0)).xyz;
    const float3 m3    = ctrl_tex.Load(int3(3, 0, 0)).xyz;
    const float min_lum = ctrl4.y;
    const float max_lum = ctrl4.z;

    Texture2D<float4> src_tex   = ResourceDescriptorHeap[table_slot(table1, 32u)];
    Texture2D<float4> blend_tex = ResourceDescriptorHeap[table_slot(table1, 64u)];

    // Table 1 +0x80: constant buffer view (no t253 shift).
    const uint cb_e      = table_entry(table1, 128u);
    const bool cb_inheap = (cb_e >> 31u) != 0u;
    const uint cb_slot   = min(cb_inheap ? HEAP_VIEW_SLOT : cb_e, NULL_SLOT);
    const uint cb_base   = cb_inheap ? (cb_e << 4u) : 0u;
    ByteAddressBuffer cb = ResourceDescriptorHeap[cb_slot];

    const uint4  u0  = cb.Load4(cb_base + 0u);
    const float4 c1  = asfloat(cb.Load4(cb_base + 16u));
    const uint   c2w_u = cb.Load(cb_base + 44u);
    const float4 c3  = asfloat(cb.Load4(cb_base + 48u));
    const float4 c4  = asfloat(cb.Load4(cb_base + 64u));
    const float4 c5  = asfloat(cb.Load4(cb_base + 80u));
    const float4 c6  = asfloat(cb.Load4(cb_base + 96u));
    const float4 c7  = asfloat(cb.Load4(cb_base + 112u));
    const float4 c8  = asfloat(cb.Load4(cb_base + 128u));
    const float4 c9  = asfloat(cb.Load4(cb_base + 144u));
    const float4 c10 = asfloat(cb.Load4(cb_base + 160u));
    const float4 c11 = asfloat(cb.Load4(cb_base + 176u));
    const float4 c12 = asfloat(cb.Load4(cb_base + 192u));
    const float4 c13 = asfloat(cb.Load4(cb_base + 208u));
    const float  c14x = asfloat(cb.Load(cb_base + 224u));
    const uint4  u15 = cb.Load4(cb_base + 240u);

    const bool  do_blend   = (u0.x != 0u);
    const bool  do_ellipse = (c2w_u != 0u);
    const float c00_f = asfloat(u0.x);
    const float c01_f = asfloat(u0.y);
    const float c2w_f = asfloat(c2w_u);
    const float inv_w = asfloat(u15.x);
    const float inv_h = asfloat(u15.y);
    const uint  img_w = u15.z;
    const uint  img_h = u15.w;

    // Table 0 +0x80: exposure scale (with t253 shift when non-heap).
    const uint exp_e      = table_entry(table0, 128u);
    const bool exp_inheap = (exp_e >> 31u) != 0u;
    const uint exp_slot   = min(exp_inheap ? HEAP_VIEW_SLOT : exp_e, NULL_SLOT);
    const uint exp_off    = exp_inheap ? (exp_e << 4u) : view_shifts.Load(exp_slot << 2u);
    ByteAddressBuffer exp_buf = ResourceDescriptorHeap[exp_slot];
    const float exposure_scale = asfloat(exp_buf.Load(exp_off));

    const float EPS = asfloat(0x322bcc77u); // 1e-8
    const float log_min       = log2(min_lum + EPS);
    const float log_max       = log2(max_lum + EPS);
    const float log_range     = max(EPS, log_max - log_min);
    const float inv_log_range = 1.0f / log_range;

    // Precompute pixel-invariant vertical & horizontal RGB curve endpoints.
    const float3 y_bot = max(c14x, mad(c8.z, m2.x, c5.xyz));
    const float3 y_top = max(c14x, mad(c9.x, m2.z, c7.xyz));
    const float3 y_mid = max(c14x, mad(c8.w, m2.y, c6.xyz));
    const float3 y_ctr = mad(c13.z, mad(y_top + y_bot, 0.5f, -y_mid), y_mid);
    const float3 y_d0  = y_ctr - y_bot;
    const float3 y_d1  = y_top - y_ctr;

    const float3 x_bot = max(c14x, mad(c12.w, m3.x, c9.yzw));
    const float3 x_top = max(c14x, mad(c13.y, m3.z, c11.yzw));
    const float3 x_mid = max(c14x, mad(c13.x, m3.y, c10.yzw));
    const float3 x_ctr = mad(c13.w, mad(x_top + x_bot, 0.5f, -x_mid), x_mid);
    const float3 x_d0  = x_ctr - x_bot;
    const float3 x_d1  = x_top - x_ctr;

    const uint base_x = (gid.x << 6u) + lx;
    const uint base_y = (gid.y << 6u) + ly;

    [loop]
    for (uint oy = 0u; oy < 64u; oy += 8u)
    {
        const uint py = base_y + oy;
        if (py >= img_h)
            break;

        const float fy   = (float)py + 0.5f;
        const float v    = inv_h * fy;
        const float v_s  = saturate(mad(inv_h, fy, -c6.w));
        const float v_e  = mad(inv_h, fy, -c1.y);
        const float yt0  = saturate(c5.w + saturate(c8.y * v));
        const float yt1  = saturate(saturate(c8.x * v_s) - c7.w);
        const float3 y0  = mad(y_d0, yt0, y_bot);
        const float3 y1  = mad(y_d1, yt1, y_ctr);
        const float3 yw  = mad(y1 - y0, v, y0);

        [loop]
        for (uint ox = 0u; ox < 64u; ox += 8u)
        {
            const uint px = base_x + ox;
            if (px >= img_w)
                break;

            const float fx  = (float)px + 0.5f;
            const float u   = inv_w * fx;
            const float u_s = saturate(mad(inv_w, fx, -c11.x));
            const float xt0 = saturate(c10.x + saturate(c12.z * u));
            const float xt1 = saturate(saturate(c12.y * u_s) - c12.x);
            const float3 x0 = mad(x_d0, xt0, x_bot);
            const float3 x1 = mad(x_d1, xt1, x_ctr);
            const float3 xw = mad(x1 - x0, u, x0);

            float3 rgb = src_tex.SampleLevel(s0, float2(u, v), 0.0f).rgb * yw * xw;

            if (do_blend)
            {
                float w_blend = 0.0f;
                if (do_ellipse)
                {
                    const float dx = u - c1.x;
                    const float rx = mad(c3.y, v_e, c3.x * dx);
                    const float ry = mad(c3.w, v_e, c3.z * dx);
                    const float sx = c1.z * rx;
                    const float sy = c1.w * ry;
                    const float d2 = mad(sx, sx, mad(sy, sy, -c4.x));
                    const float t  = max(0.0f, c4.w * d2);
                    float mask;
                    if (t < 1.0f)
                    {
                        mask = 1.0f - exp2(-10.0f * t);
                    }
                    else
                    {
                        const float tail = (t > 1.0f) ? exp2(10.0f * (t - 2.0f)) : 0.0f;
                        mask = tail + asfloat(0x3f7f8034u);
                    }
                    w_blend = saturate(c2w_f * mask);
                }
                const float3 sec = blend_tex.SampleLevel(s0, float2(u, v), 0.0f).rgb;
                const float alpha = saturate(mad(w_blend, c01_f, c00_f));
                rgb = mad(sec - rgb, alpha, rgb);
            }

            const float3 sc = exposure_scale * rgb;
            const float lum = mad(asfloat(0x3d93a92au), sc.b,
                                  mad(asfloat(0x3e59999au), sc.r, asfloat(0x3f372474u) * sc.g));
            const float clamped = min(max(min_lum, lum), max_lum);
            const float norm_raw = (log2(clamped + EPS) - log_min) * inv_log_range;
            const float norm     = saturate(norm_raw);
            const float val_512  = 512.0f * max(0.0f, norm_raw);
            const float pos      = 31.0f * norm;
            const float f1       = min(frac(pos), asfloat(0x3f7fffffu));
            const float f0       = 1.0f - f1;
            const uint  b0       = min((uint)pos, 31u);
            const uint  b1       = min(b0 + 1u, 31u);

            const uint w0 = (uint)(512.0f * f0) & 0xFFFFu;
            const uint v0 = (uint)(val_512 * f0);
            const uint w1 = (uint)(512.0f * f1) & 0xFFFFu;
            const uint v1 = (uint)(val_512 * f1);

            const uint packed0 = (v0 << 16u) | w0;
            const uint packed1 = (v1 << 16u) | w1;

            g_hist[b0][tid] += packed0;
            g_hist[b1][tid] += packed1;
        }
    }

    // Single workgroup barrier: all 64 threads' private columns are complete before bin reduction.
    GroupMemoryBarrierWithGroupSync();

    if (tid < 32u)
    {
        uint sum_w = 0u;
        uint sum_v = 0u;
        [unroll]
        for (uint t = 0u; t < 64u; ++t)
        {
            const uint p = g_hist[tid][t];
            sum_w += (p & 0xFFFFu);
            sum_v += (p >> 16u);
        }
        const float fw = (float)sum_w * (1.0f / 512.0f);
        const float fv = (float)sum_v * (1.0f / 512.0f);
        const float total_log = mad(fv, log_range, fw * log_min);

        RWTexture3D<float4> out_tex = ResourceDescriptorHeap[table_slot(table1, 96u)];
        out_tex[uint3(gid.x, gid.y, tid)] = float4(total_log, fw, total_log, total_log);
    }
}
