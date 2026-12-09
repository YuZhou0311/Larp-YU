// 34fb51b8a0312e82, compute: GI / reflection temporal reprojection, disocclusion rejection,
// multi-buffer history blending, and RGB9E5 packing pass ([numthreads(8, 4, 1)], 0 loops).
//
// Lossless optimizations over the translated DXIL (verified instruction-for-instruction):
// - Eliminates ~18 redundant table-list lookups, view-heap handle creations, and raw-view shift
//   loads (table B +0, +512..+736; table A +1216, +2560, +3840).
// - Hoists CB B +896[256].w (depth bias) and `rcp(max(1e-5, lin_z))` out of all 4 bilinear
//   disocclusion taps (computed once instead of 4x).
// - Replaces the 25-instruction software IEEE FP-class `lshr 516` sequence with `isinf(r) ? abs(r) : r`.
// - Replaces the 22-instruction runtime RGB9E5 packing of (0,0,0) with compile-time constant 0.0f,
//   and uses clean `clamp` / `pack_rgb9e5` helpers across all three RGB9E5 output paths.
// - Merges the duplicated sky-depth (`depth == 0`) and tile-skip (`tile_mask != 0`) empty-output
//   epilogues into a single helper and removes redundant `max(x, x)` before `saturate(x)`.
// - Uses `view_heap_layout.hlsli` for both 1M and 2M descriptor-heap builds.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table A, ud[1].y = table B
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

static const uint MAX_BIAS_IDX = 2097151u;

uint table_word(uint base, uint off)
{
    return t_tables.Load(((base + off) >> 5u) << 2u);
}

uint table_slot(uint base, uint off)
{
    return min(table_word(base, off), NULL_SLOT);
}

struct ViewRef
{
    uint slot;
    uint off;
};

ViewRef open_cbv(uint base, uint off)
{
    uint w = table_word(base, off);
    bool hi = (w >> 31u) != 0u;
    ViewRef v;
    v.slot = hi ? HEAP_VIEW_SLOT : min(w, NULL_SLOT);
    v.off  = hi ? (w << 4u) : 0u;
    return v;
}

ViewRef open_raw(uint base, uint off)
{
    uint w = table_word(base, off);
    bool hi = (w >> 31u) != 0u;
    ViewRef v;
    if (hi)
    {
        v.slot = HEAP_VIEW_SLOT;
        v.off  = w << 4u;
    }
    else
    {
        v.slot = min(w, NULL_SLOT);
        v.off  = t_shifts.Load(min(v.slot, MAX_BIAS_IDX) << 2u);
    }
    return v;
}

float mul_legacy(float a, float b)
{
    return (min(abs(a), abs(b)) == 0.0f) ? 0.0f : (a * b);
}

float frac_rdna(float x)
{
    float f = frac(x);
    return (f >= 1.0f) ? asfloat(0x3f7fffffu) : f;
}

float rcp_pos_inf(float d)
{
    float r = rcp(d);
    uint  b = asuint(r);
    return asfloat(isinf(r) ? (b & 0x7fffffffu) : b);
}

uint pack_rgb9e5(float3 c)
{
    float r = clamp(isnan(c.x) ? 0.0f : c.x, 0.0f, 65408.0f);
    float g = clamp(isnan(c.y) ? 0.0f : c.y, 0.0f, 65408.0f);
    float b = clamp(isnan(c.z) ? 0.0f : c.z, 0.0f, 65408.0f);
    float mx = max(asfloat(0x37800000u), max(max(r, g), b));
    uint  exp_bits = (asuint(mx) + 125845504u) & 0x7f800000u;
    float scale = asfloat(exp_bits);
    uint  ur = asuint(scale + r) & 511u;
    uint  ug = asuint(scale + g);
    uint  ub = asuint(scale + b);
    return ((exp_bits << 4u) + 268435456u) | (ub << 18u) | (ug << 9u) | ur;
}

float3 decode_oct_norm(float ox_raw, float oy_raw)
{
    float ox = mad(ox_raw, 2.0f, -1.0f);
    float oy = mad(oy_raw, 2.0f, -1.0f);
    float oz = (1.0f - abs(ox)) - abs(oy);
    float t  = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    float inv_l = rsqrt(mad(oz, oz, mad(nx, nx, ny * ny)));
    return float3(mul_legacy(nx, inv_l), mul_legacy(ny, inv_l), mul_legacy(inv_l, oz));
}

void write_empty_outputs(uint tableB, uint px, uint py, bool pack_9e5_out)
{
    if (pack_9e5_out)
    {
        RWTexture2D<float4> u_736 = ResourceDescriptorHeap[table_slot(tableB, 736u)];
        RWTexture2D<float4> u_640 = ResourceDescriptorHeap[table_slot(tableB, 640u)];
        u_736[uint2(px, py)] = 0.0f;
        u_640[uint2(px, py)] = 0.0f;
    }
    else
    {
        RWTexture2D<float4> u_704 = ResourceDescriptorHeap[table_slot(tableB, 704u)];
        RWTexture2D<float4> u_672 = ResourceDescriptorHeap[table_slot(tableB, 672u)];
        u_704[uint2(px, py)] = 0.0f;
        u_672[uint2(px, py)] = 0.0f;
    }

    ViewRef v_b0 = open_raw(tableB, 0u);
    ByteAddressBuffer b_b0 = ResourceDescriptorHeap[v_b0.slot];
    float sky_z = asfloat(b_b0.Load(v_b0.off + 56u));

    RWTexture2D<float4> u_512 = ResourceDescriptorHeap[table_slot(tableB, 512u)];
    RWTexture2D<float4> u_576 = ResourceDescriptorHeap[table_slot(tableB, 576u)];
    u_512[uint2(px, py)] = float4(sky_z, sky_z, sky_z, sky_z);
    u_576[uint2(px, py)] = 0.0f;
}

void eval_bilinear_tap(
    bool   valid,
    float  prev_z,
    uint   prev_flags,
    float  prev_nx_raw,
    float  prev_ny_raw,
    float  bilin_w,
    float  lin_z,
    float  inv_z_1e5,
    float  depth_bias,
    float  depth_scale,
    float  move_k,
    float  norm_w_param,
    float  norm_tol,
    uint   cur_mat_id,
    float3 cur_n,
    inout float total_w,
    inout float norm_acc,
    inout float cnt_acc,
    inout float conf_acc,
    out   float tap_w,
    out   float tap_rough)
{
    tap_w     = 0.0f;
    tap_rough = 0.0f;
    if (!valid)
        return;

    float dz  = prev_z - lin_z;
    float d0  = abs(dz) * inv_z_1e5;
    float d1  = abs(dz + depth_bias) * inv_z_1e5;
    float d_min = min(d0, d1);

    uint  p_mat   = prev_flags >> 6u;
    uint  p_rough = (prev_flags >> 4u) & 3u;
    uint  p_cnt   = prev_flags & 15u;
    bool  same_mat = (p_mat == cur_mat_id);

    float rej = same_mat ? saturate(d_min * depth_scale) : 1.0f;
    tap_rough = asfloat(0x3eaaaaabu) * float(p_rough);

    if (norm_w_param > 0.0f)
    {
        float3 pn = decode_oct_norm(prev_nx_raw, prev_ny_raw);
        float  ndotp = mad(pn.z, cur_n.z, mad(pn.x, cur_n.x, pn.y * cur_n.y));
        if ((cur_mat_id - 1u) < 2u)
        {
            float n_ok = saturate(100.0f * (ndotp + (asfloat(0x3c23d70au) - norm_tol)));
            norm_acc = max(norm_acc, n_ok);
        }
        else
        {
            norm_acc = 1.0f;
        }
        rej = max(rej, (ndotp < 0.75f) ? 1.0f : 0.0f);
    }

    float w = bilin_w * (1.0f - rej);
    float d_pen = saturate(64.0f * d_min);
    float c_fac = mad(-0.5f * d_pen, move_k, 1.0f);

    tap_w    = w;
    total_w  = mad(bilin_w, 1.0f - rej, total_w);
    cnt_acc  = mad(w, float(p_cnt), cnt_acc);
    conf_acc = mad(c_fac, w, conf_acc);
}

[numthreads(8, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tableA = ud[1].x;
    uint tableB = ud[1].y;

    uint  px  = (gid.x << 3u) + gtid.x;
    uint  py  = (gid.y << 2u) + gtid.y;
    float fpx = float(px);
    float fpy = float(py);

    ViewRef v_cb = open_cbv(tableB, 896u);
    ByteAddressBuffer cb = ResourceDescriptorHeap[v_cb.slot];

    float4 dims = asfloat(cb.Load4(v_cb.off + 16u)); // (width, height, inv_w, inv_h)
    float  max_x = dims.x - 1.0f;
    float  max_y = dims.y - 1.0f;
    if (max_x < fpx || max_y < fpy)
        return;

    Texture2D<float4> tex_depth = ResourceDescriptorHeap[table_slot(tableA, 2752u)];
    float raw_depth = tex_depth.Load(int3(px, py, 0)).x;

    uint4 cb_r20 = cb.Load4(v_cb.off + 32u);
    bool  history_en   = (cb_r20.x != 0u);
    bool  pack_9e5_out = (cb_r20.w != 0u);

    if (raw_depth == 0.0f)
    {
        write_empty_outputs(tableB, px, py, pack_9e5_out);
        return;
    }

    // Tile skip mask (CB A +3936 row +2512.zw, mask texture A +1792)
    ViewRef v_a3936 = open_cbv(tableA, 3936u);
    ByteAddressBuffer cb_a3936 = ResourceDescriptorHeap[v_a3936.slot];
    uint2 tile_cfg = cb_a3936.Load4(v_a3936.off + 2512u).zw;
    if (tile_cfg.x != 0u && tile_cfg.y != 0u)
    {
        Texture2D<uint4> tex_tile = ResourceDescriptorHeap[table_slot(tableA, 1792u)];
        if (tex_tile.Load(int3(px >> 4u, py >> 4u, 0)).x != 0u)
        {
            write_empty_outputs(tableB, px, py, pack_9e5_out);
            return;
        }
    }

    float2 uv = float2(saturate(dims.z * (fpx + 0.5f)), saturate(dims.w * (fpy + 0.5f)));
    float  ndc_y = mad(uv.y, -2.0f, 1.0f);
    float  ndc_x = mad(uv.x,  2.0f, -1.0f);

    // G-Buffer normal (B +64), flags/rough (B +192), mat (A +1856), current GI (B +480)
    Texture2D<float4> tex_gbuf_n = ResourceDescriptorHeap[table_slot(tableB, 64u)];
    float3 gn_raw = tex_gbuf_n.Load(int3(px, py, 0)).xyz;

    Texture2D<uint4> tex_gbuf_f = ResourceDescriptorHeap[table_slot(tableB, 192u)];
    uint gbuf_f = tex_gbuf_f.Load(int3(px, py, 0)).x;

    ViewRef v_a736 = open_raw(tableA, 736u);
    ByteAddressBuffer b_a736 = ResourceDescriptorHeap[v_a736.slot];
    float2 exp_pair = asfloat(b_a736.Load2(v_a736.off)); // .x = pre_exp, .y = inv_exp

    Texture2D<uint4> tex_mat = ResourceDescriptorHeap[table_slot(tableA, 1856u)];
    uint mat_raw = tex_mat.Load(int3(px, py, 0)).y;

    Texture2D<float4> tex_cur_gi = ResourceDescriptorHeap[table_slot(tableB, 480u)];
    float3 cur_gi = tex_cur_gi.Load(int3(px, py, 0)).xyz * exp_pair.x;

    // Camera / linear depth / view-space position (B +0)
    ViewRef v_b0 = open_raw(tableB, 0u);
    ByteAddressBuffer b_b0 = ResourceDescriptorHeap[v_b0.slot];
    float4 b0_08 = asfloat(b_b0.Load4(v_b0.off + 8u));
    float4 b0_24 = asfloat(b_b0.Load4(v_b0.off + 24u));
    float3 b0_40 = asfloat(b_b0.Load3(v_b0.off + 40u));
    float2 mv_sc = asfloat(b_b0.Load2(v_b0.off + 76u));

    float lin_z = b0_08.x * rcp((b0_08.y + 1.0f) - raw_depth);

    float3 view_pos = float3(
        mad(b0_08.z, ndc_x, mad(b0_08.w, ndc_y, b0_24.x)) * lin_z,
        mad(b0_24.y, ndc_x, mad(b0_24.z, ndc_y, b0_24.w)) * lin_z,
        mad(b0_40.x, ndc_x, mad(ndc_y, b0_40.y, b0_40.z)) * lin_z);

    // Unpack 24-bit octahedral G-Buffer normal (3x 8-bit -> 2x 12-bit)
    uint n_pack = uint(255.0f * gn_raw.x) | (uint(255.0f * gn_raw.y) << 8u) | (uint(255.0f * gn_raw.z) << 16u);
    float oct_nx = mad(asfloat(0x3a000801u), float(n_pack & 4095u), -1.0f);
    float oct_ny = mad(asfloat(0x3a000801u), float((n_pack >> 12u) & 4095u), -1.0f);
    float oct_nz = (1.0f - abs(oct_nx)) - abs(oct_ny);
    float oct_t  = saturate(-oct_nz);
    float nx_u   = oct_nx + ((oct_nx >= 0.0f) ? -oct_t : oct_t);
    float ny_u   = oct_ny + ((oct_ny >= 0.0f) ? -oct_t : oct_t);
    float n_inv  = rsqrt(mad(oct_nz, oct_nz, mad(nx_u, nx_u, ny_u * ny_u)));
    float3 cur_n = float3(mul_legacy(nx_u, n_inv), mul_legacy(ny_u, n_inv), mul_legacy(n_inv, oct_nz));

    uint  rough_bits = (gbuf_f >> 4u) & 7u;
    float cur_rough  = asfloat(0x3e124925u) * float(rough_bits);
    bool  flag_bit7  = (((gbuf_f >> 7u) & 1u) == 1u);
    float cur_ao_f   = asfloat(0x3d888889u) * float(gbuf_f & 15u);

    uint  mat_low3   = mat_raw & 7u;
    uint  mat_low2   = mat_raw & 3u;
    bool  mat_is_1   = (mat_low2 == 1u);
    uint  cur_mat_id = (mat_low2 == 1u) ? 1u
                     : ((mat_low3 == 2u) ? 2u
                     : ((mat_low3 == 3u || ((mat_raw >> 6u) & 1u) == 1u) ? 3u : 0u));

    // Motion vector & previous-frame UV
    Texture2D<float4> tex_mv = ResourceDescriptorHeap[table_slot(tableA, 2080u)];
    float2 mv = tex_mv.SampleLevel(s0, uv, 0.0f).xy;

    float2 prev_uv = mad(mv_sc, mv, uv);
    float2 prev_px_f = mad(dims.xy, prev_uv, -0.5f);
    float2 prev_gather_uv = (floor(prev_px_f) + 1.0f) * dims.zw;

    // Shared previous-exposure buffer (A +1216) — opened once lazily when needed
    bool  prev_exp_loaded = false;
    float prev_exp_val = 0.0f;

    float4 tap_weights = 0.0f; // .x=w0(0,0), .y=w1(1,0), .z=w2(0,1), .w=w3(1,1)
    float3 out_gi      = cur_gi;
    float  blend_a     = 0.0f;
    float  hist_scale  = 1.0f;
    int    out_samples = 1;
    float  neg_max_prev_d = -0.0f;

    if (history_en)
    {
        float2 prev_ndc = float2(mad(prev_uv.x, 2.0f, -1.0f), mad(prev_uv.y, -2.0f, 1.0f));
        if (abs(prev_ndc.x) < 1.0f && abs(prev_ndc.y) < 1.0f)
        {
            Texture2D<float4> tex_prev_z = ResourceDescriptorHeap[table_slot(tableB, 32u)];
            float4 pz_raw = tex_prev_z.GatherRed(s0, prev_gather_uv);
            // Bitwise abs matches console `and 0x7fffffff`
            float4 pz = float4(
                asfloat(asuint(pz_raw.x) & 0x7fffffffu),
                asfloat(asuint(pz_raw.y) & 0x7fffffffu),
                asfloat(asuint(pz_raw.z) & 0x7fffffffu),
                asfloat(asuint(pz_raw.w) & 0x7fffffffu));

            Texture2D<float4> tex_prev_n = ResourceDescriptorHeap[table_slot(tableB, 448u)];
            float4 pnx = tex_prev_n.GatherRed(s0, prev_gather_uv);
            float4 pny = tex_prev_n.GatherGreen(s0, prev_gather_uv);

            Texture2D<float4> tex_prev_f = ResourceDescriptorHeap[table_slot(tableB, 128u)];
            uint4 pf = asuint(tex_prev_f.GatherRed(s0, prev_gather_uv));

            // Reproject view_pos via previous view-proj matrix (CB B +864 rows +416..+464)
            ViewRef v_b864 = open_cbv(tableB, 864u);
            ByteAddressBuffer cb_b864 = ResourceDescriptorHeap[v_b864.slot];
            float4 m0 = asfloat(cb_b864.Load4(v_b864.off + 416u));
            float4 m1 = asfloat(cb_b864.Load4(v_b864.off + 432u));
            float4 m2 = asfloat(cb_b864.Load4(v_b864.off + 448u));
            float4 m3 = asfloat(cb_b864.Load4(v_b864.off + 464u));

            float3 rp = float3(
                mad(m2.x, view_pos.z, mad(m1.x, view_pos.y, m0.x * view_pos.x)) + m3.x,
                mad(m2.y, view_pos.z, mad(m1.y, view_pos.y, m0.y * view_pos.x)) + m3.y,
                mad(m2.w, view_pos.z, mad(m1.w, view_pos.y, m0.w * view_pos.x)) + m3.w);
            float  inv_rpw = rcp(rp.z);
            float  du = mad(-0.5f, rp.x * inv_rpw, prev_uv.x - 0.5f);
            float  dv = prev_uv.y - mad(rp.y * inv_rpw, -0.5f, 0.5f);
            float  move_dist = sqrt(mad(dv, dv, du * du));
            float  move_k    = saturate(asfloat(0x4479ffffu) * move_dist);

            float max_prev_z = max(max(max(pz.w, pz.z), pz.x), abs(pz_raw.y));

            float4 cb_r256 = asfloat(cb.Load4(v_cb.off + 256u));
            float  depth_scale = (move_k > 0.5f) ? cb_r256.z : asfloat(cb.Load4(v_cb.off + 112u).w);
            float  depth_bias  = cb_r256.w;

            uint4  cb_r80u = cb.Load4(v_cb.off + 128u);
            int    max_s_def = int(cb_r80u.y);
            int    max_s_alt = int(cb_r80u.z);
            float  norm_w_param = asfloat(cb_r80u.w);
            float  norm_tol     = norm_w_param * saturate(250.0f * move_dist);

            float fx = frac_rdna(prev_px_f.x);
            float fy = frac_rdna(prev_px_f.y);
            float omx = 1.0f - fx;
            float omy = 1.0f - fy;

            int ix = int(prev_px_f.x);
            int iy = int(prev_px_f.y);
            int max_ix = int(max_x);
            int max_iy = int(max_y);

            float inv_z_1e5 = rcp(max(asfloat(0x3727c5acu), lin_z));

            float total_w = 0.0f, norm_acc = 0.0f, cnt_acc = 0.0f, conf_acc = 0.0f;
            float w0, r0, w1, r1, w2, r2, w3, r3;

            bool v0 = (pz.w != 0.0f) && ((ix | iy) >= 0) && (ix < max_ix) && (iy < max_iy);
            eval_bilinear_tap(v0, pz.w, pf.w, pnx.w, pny.w, omy * omx, lin_z, inv_z_1e5, depth_bias, depth_scale,
                              move_k, norm_w_param, norm_tol, cur_mat_id, cur_n,
                              total_w, norm_acc, cnt_acc, conf_acc, w0, r0);

            int ix1 = ix + 1;
            bool v1 = (pz.z != 0.0f) && ((ix1 | iy) >= 0) && (ix1 < max_ix) && (iy < max_iy);
            eval_bilinear_tap(v1, pz.z, pf.z, pnx.z, pny.z, omy * fx, lin_z, inv_z_1e5, depth_bias, depth_scale,
                              move_k, norm_w_param, norm_tol, cur_mat_id, cur_n,
                              total_w, norm_acc, cnt_acc, conf_acc, w1, r1);

            int iy1 = iy + 1;
            bool v2 = (pz.x != 0.0f) && ((ix | iy1) >= 0) && (ix < max_ix) && (iy1 < max_iy);
            eval_bilinear_tap(v2, pz.x, pf.x, pnx.x, pny.x, omx * fy, lin_z, inv_z_1e5, depth_bias, depth_scale,
                              move_k, norm_w_param, norm_tol, cur_mat_id, cur_n,
                              total_w, norm_acc, cnt_acc, conf_acc, w2, r2);

            bool v3 = (pz.y != 0.0f) && ((ix1 | iy1) >= 0) && (ix1 < max_ix) && (iy1 < max_iy);
            eval_bilinear_tap(v3, pz.y, pf.y, pnx.y, pny.y, fy * fx, lin_z, inv_z_1e5, depth_bias, depth_scale,
                              move_k, norm_w_param, norm_tol, cur_mat_id, cur_n,
                              total_w, norm_acc, cnt_acc, conf_acc, w3, r3);

            bool  has_w = (total_w > 0.0f);
            float inv_tw = rcp(total_w);
            float nw0 = has_w ? (w0 * inv_tw) : w0;
            float nw1 = has_w ? (w1 * inv_tw) : w1;
            float nw2 = has_w ? (w2 * inv_tw) : w2;
            float nw3 = has_w ? (w3 * inv_tw) : w3;
            float conf_out = has_w ? ((conf_acc * inv_tw) * norm_acc) : 1.0f;
            int   est_cnt  = has_w ? (int(mad(cnt_acc, inv_tw, 0.5f)) + 1) : 1;

            // Load previous exposure once and cache for secondary/specular paths below
            ViewRef v_a1216 = open_raw(tableA, 1216u);
            ByteAddressBuffer b_a1216 = ResourceDescriptorHeap[v_a1216.slot];
            prev_exp_val = asfloat(b_a1216.Load(v_a1216.off));
            prev_exp_loaded = true;

            Texture2D<float4> tex_prev_gi = ResourceDescriptorHeap[table_slot(tableB, 288u)];
            float4 gr = tex_prev_gi.GatherRed(s1, prev_gather_uv);
            float4 gg = tex_prev_gi.GatherGreen(s1, prev_gather_uv);
            float4 gb = tex_prev_gi.GatherBlue(s1, prev_gather_uv);

            float3 prev_gi;
            prev_gi.x = mad((nw2 > 0.0f) ? gr.x : 0.0f, nw2,
                        mad((nw3 > 0.0f) ? gr.y : 0.0f, nw3,
                        mad((nw0 > 0.0f) ? gr.w : 0.0f, nw0, ((nw1 > 0.0f) ? gr.z : 0.0f) * nw1))) * prev_exp_val;
            prev_gi.y = mad((nw2 > 0.0f) ? gg.x : 0.0f, nw2,
                        mad((nw3 > 0.0f) ? gg.y : 0.0f, nw3,
                        mad((nw0 > 0.0f) ? gg.w : 0.0f, nw0, ((nw1 > 0.0f) ? gg.z : 0.0f) * nw1))) * prev_exp_val;
            prev_gi.z = mad((nw2 > 0.0f) ? gb.x : 0.0f, nw2,
                        mad((nw3 > 0.0f) ? gb.y : 0.0f, nw3,
                        mad((nw0 > 0.0f) ? gb.w : 0.0f, nw0, ((nw1 > 0.0f) ? gb.z : 0.0f) * nw1))) * prev_exp_val;

            // Depth-weighted confidence texture (B +224)
            Texture2D<float4> tex_b224 = ResourceDescriptorHeap[table_slot(tableB, 224u)];
            float4 dg = tex_b224.GatherGreen(s1, uv);
            float3 r200 = asfloat(cb.Load4(v_cb.off + 512u).xyz);
            float  cfx = frac_rdna(mad(r200.x, uv.x, -0.5f));
            float  cfy = frac_rdna(mad(r200.y, uv.y, -0.5f));
            float  inv_z_1e3 = rcp(max(asfloat(0x3a83126fu), lin_z));

            float cw0 = ((abs(dg.x - lin_z) * inv_z_1e3) < asfloat(0x3d4ccccdu)) ? (cfy * (1.0f - cfx)) : 0.0f;
            float cw1 = ((abs(dg.y - lin_z) * inv_z_1e3) < asfloat(0x3d4ccccdu)) ? (cfx * cfy) : 0.0f;
            float cw2 = ((abs(dg.z - lin_z) * inv_z_1e3) < asfloat(0x3d4ccccdu)) ? (cfx * (1.0f - cfy)) : 0.0f;
            float cw3 = ((abs(dg.w - lin_z) * inv_z_1e3) < asfloat(0x3d4ccccdu)) ? ((1.0f - cfx) * (1.0f - cfy)) : 0.0f;

            float aux_conf = 1.0f;
            if (cw0 > 0.0f || cw1 > 0.0f || cw2 > 0.0f || cw3 > 0.0f)
            {
                float4 dr = tex_b224.GatherRed(s1, uv);
                float  cw_sum = (cw0 + cw1) + (cw2 + cw3);
                aux_conf = mad(dr.z, cw2, mad(dr.w, cw3, mad(dr.x, cw0, dr.y * cw1))) * rcp(cw_sum);
            }

            float2 r176_zw = asfloat(cb.Load4(v_cb.off + 176u).zw);
            float  r208_w  = asfloat(cb.Load4(v_cb.off + 208u).w);
            float  aux_sat = saturate(aux_conf);
            float  aux_p4  = (aux_sat * aux_sat) * (aux_sat * aux_sat);
            float  prev_rough_avg = mad(r2, nw2, mad(r3, nw3, mad(r0, nw0, r1 * nw1)));
            float  rough_k = saturate(rcp_pos_inf(r176_zw.x - r176_zw.y) * (abs(cur_rough - prev_rough_avg) - r176_zw.y));
            float  rough_m = mad(r200.z, cur_rough - 1.0f, 1.0f);
            float  conf_mod = (aux_p4 * conf_out) * rough_k * rough_m;

            bool use_mod = (r208_w > 0.0f) && ((mat_raw & 23u) != 3u) && (!flag_bit7) && (mat_low3 != 5u);
            float eff_conf = use_mod ? conf_mod : conf_out;

            float ao_val = cur_ao_f;
            if (mat_is_1 || mat_low3 == 2u)
            {
                float2 r400 = asfloat(cb.Load4(v_cb.off + 400u).xy);
                if (r400.x > 0.0f)
                    ao_val = mad(r400.y, 1.0f - cur_ao_f, cur_ao_f);
            }

            float r480_z = asfloat(cb.Load4(v_cb.off + 480u).z);
            hist_scale = r480_z * ao_val;
            int cap_samples = int(max(1.0f, ((16.0f * eff_conf) * ao_val) * r480_z));
            out_samples = has_w ? min(cap_samples, est_cnt) : 1;

            int max_cap = (mat_is_1 || mat_low3 == 2u) ? max_s_alt : max_s_def;
            int clamped_s = min(max_cap, out_samples);
            blend_a = 1.0f - rcp(float(clamped_s));

            // Perceptual sqrt-space temporal blend for values > 1.0
            float3 pg_c = float3(
                (prev_gi.x > 1.0f) ? sqrt(prev_gi.x) : prev_gi.x,
                (prev_gi.y > 1.0f) ? sqrt(prev_gi.y) : prev_gi.y,
                (prev_gi.z > 1.0f) ? sqrt(prev_gi.z) : prev_gi.z);
            float3 cg_c = float3(
                (cur_gi.x > 1.0f) ? sqrt(cur_gi.x) : cur_gi.x,
                (cur_gi.y > 1.0f) ? sqrt(cur_gi.y) : cur_gi.y,
                (cur_gi.z > 1.0f) ? sqrt(cur_gi.z) : cur_gi.z);
            float3 bl = mad(pg_c - cg_c, blend_a, cg_c);
            out_gi = float3(
                (bl.x > 1.0f) ? (bl.x * bl.x) : bl.x,
                (bl.y > 1.0f) ? (bl.y * bl.y) : bl.y,
                (bl.z > 1.0f) ? (bl.z * bl.z) : bl.z);

            tap_weights    = float4(nw0, nw1, nw2, nw3);
            neg_max_prev_d = 0.0f - max_prev_z;
        }
    }

    float3 out_gi_scaled = out_gi * exp_pair.y;

    Texture2D<uint4> tex_b256 = ResourceDescriptorHeap[table_slot(tableB, 256u)];
    uint b256_y = tex_b256.Load(int3(px, py, 0)).y;
    bool has_spec_hist = (((b256_y >> 2u) & 1u) == 1u);

    // Output primary blended GI (B +736 packed RGB9E5 or B +704 float4)
    if (pack_9e5_out)
    {
        float p9e5 = asfloat(pack_rgb9e5(out_gi_scaled));
        RWTexture2D<float4> u_736 = ResourceDescriptorHeap[table_slot(tableB, 736u)];
        u_736[uint2(px, py)] = float4(p9e5, p9e5, p9e5, p9e5);
    }
    else
    {
        RWTexture2D<float4> u_704 = ResourceDescriptorHeap[table_slot(tableB, 704u)];
        u_704[uint2(px, py)] = float4(out_gi_scaled.x, out_gi_scaled.y, out_gi_scaled.z, 0.0f);
    }

    // Output signed linear depth (B +512), octahedral normal (B +576), and packed flags (B +544)
    float3 r150 = asfloat(cb.Load4(v_cb.off + 336u).xyz);
    float3 r160 = asfloat(cb.Load4(v_cb.off + 352u).xyz);
    float3 r170 = asfloat(cb.Load4(v_cb.off + 368u).xyz);
    float2 p_ndc = float2(mad(prev_uv.x, 2.0f, -1.0f), mad(prev_uv.y, -2.0f, 1.0f));
    float3 p_ray = float3(
        mad(r150.x, p_ndc.x, mad(r150.y, p_ndc.y, r150.z)) * neg_max_prev_d,
        mad(r160.x, p_ndc.x, mad(r160.y, p_ndc.y, r160.z)) * neg_max_prev_d,
        mad(r170.x, p_ndc.x, mad(r170.y, p_ndc.y, r170.z)) * neg_max_prev_d);

    float  vp_inv = rsqrt(mad(view_pos.z, view_pos.z, mad(view_pos.y, view_pos.y, view_pos.x * view_pos.x)));
    float3 vp_dir = float3(mul_legacy(vp_inv, -view_pos.x), mul_legacy(vp_inv, view_pos.y), mul_legacy(vp_inv, view_pos.z));
    float  pr_inv = rsqrt(mad(p_ray.z, p_ray.z, mad(p_ray.x, p_ray.x, p_ray.y * p_ray.y)));
    float3 pr_dir = float3(mul_legacy(pr_inv, p_ray.x), mul_legacy(pr_inv, p_ray.y), mul_legacy(pr_inv, p_ray.z));
    float  ray_dot = mad(-vp_dir.z, pr_dir.z, mad(vp_dir.x, pr_dir.x, -(vp_dir.y * pr_dir.y)));
    float  dir_conf = saturate(asfloat(0x4348000du) * (ray_dot + asfloat(0xbf7eb852u)));

    float inv_l1 = rcp((abs(cur_n.y) + abs(cur_n.x)) + abs(cur_n.z));
    float n_fold = saturate(cur_n.z * (-inv_l1));
    float enc_x  = mad(mad(cur_n.x, inv_l1, ((cur_n.x * inv_l1) >= 0.0f) ? n_fold : -n_fold), 0.5f, 0.5f);
    float enc_y  = mad(mad(cur_n.y, inv_l1, ((cur_n.y * inv_l1) >= 0.0f) ? n_fold : -n_fold), 0.5f, 0.5f);

    float signed_z = has_spec_hist ? (-lin_z) : lin_z;
    uint  packed_f = (cur_mat_id << 6u) | (uint(asfloat(0x3edb6db8u) * float(rough_bits)) << 4u) | uint(min(out_samples, 15));

    RWTexture2D<float4> u_512 = ResourceDescriptorHeap[table_slot(tableB, 512u)];
    RWTexture2D<float4> u_576 = ResourceDescriptorHeap[table_slot(tableB, 576u)];
    RWTexture2D<uint4>  u_544 = ResourceDescriptorHeap[table_slot(tableB, 544u)];
    u_512[uint2(px, py)] = float4(signed_z, signed_z, signed_z, signed_z);
    u_576[uint2(px, py)] = float4(enc_x, enc_y, 0.0f, 0.0f);
    u_544[uint2(px, py)] = uint4(packed_f, packed_f, packed_f, packed_f);

    // Lazily opened shared views for secondary/specular paths (A +3840 CBV and A +2560 1x1 exposure)
    ViewRef v_a3840 = open_cbv(tableA, 3840u);
    ByteAddressBuffer cb_a3840 = ResourceDescriptorHeap[v_a3840.slot];
    bool pack_aux_9e5 = (cb_a3840.Load4(v_a3840.off + 672u).x != 0u);

    bool  tonemap_k_loaded = false;
    float tonemap_k = 0.0f;

    // Secondary specular history path (b256_y bit 2)
    if (has_spec_hist)
    {
        Texture2D<float4> tex_b352 = ResourceDescriptorHeap[table_slot(tableB, 352u)];
        float3 cur_s = tex_b352.Load(int3(px, py, 0)).xyz * exp_pair.x;

        Texture2D<float4> tex_a2560 = ResourceDescriptorHeap[table_slot(tableA, 2560u)];
        float a2560_0 = tex_a2560.Load(int3(0, 0, 0)).x;
        tonemap_k = asfloat(cb_a3840.Load4(v_a3840.off + 144u).x) * a2560_0;
        tonemap_k_loaded = true;

        float luma_c = mad(asfloat(0x3d93a92au), cur_s.z, mad(asfloat(0x3e59999au), cur_s.x, asfloat(0x3f372474u) * cur_s.y));
        float3 tm_c = cur_s * rcp(mad(tonemap_k, luma_c, 1.0f));

        if (blend_a > 0.0f)
        {
            if (!prev_exp_loaded)
            {
                ViewRef v_a1216 = open_raw(tableA, 1216u);
                ByteAddressBuffer b_a1216 = ResourceDescriptorHeap[v_a1216.slot];
                prev_exp_val = asfloat(b_a1216.Load(v_a1216.off));
                prev_exp_loaded = true;
            }
            Texture2D<float4> tex_b160 = ResourceDescriptorHeap[table_slot(tableB, 160u)];
            float4 sr = tex_b160.GatherRed(s1, prev_gather_uv);
            float4 sg = tex_b160.GatherGreen(s1, prev_gather_uv);
            float4 sb = tex_b160.GatherBlue(s1, prev_gather_uv);

            float3 ps;
            ps.x = mad((tap_weights.z > 0.0f) ? sr.x : 0.0f, tap_weights.z,
                   mad((tap_weights.w > 0.0f) ? sr.y : 0.0f, tap_weights.w,
                   mad((tap_weights.x > 0.0f) ? sr.w : 0.0f, tap_weights.x, ((tap_weights.y > 0.0f) ? sr.z : 0.0f) * tap_weights.y))) * prev_exp_val;
            ps.y = mad((tap_weights.z > 0.0f) ? sg.x : 0.0f, tap_weights.z,
                   mad((tap_weights.w > 0.0f) ? sg.y : 0.0f, tap_weights.w,
                   mad((tap_weights.x > 0.0f) ? sg.w : 0.0f, tap_weights.x, ((tap_weights.y > 0.0f) ? sg.z : 0.0f) * tap_weights.y))) * prev_exp_val;
            ps.z = mad((tap_weights.z > 0.0f) ? sb.x : 0.0f, tap_weights.z,
                   mad((tap_weights.w > 0.0f) ? sb.y : 0.0f, tap_weights.w,
                   mad((tap_weights.x > 0.0f) ? sb.w : 0.0f, tap_weights.x, ((tap_weights.y > 0.0f) ? sb.z : 0.0f) * tap_weights.y))) * prev_exp_val;

            float luma_p = mad(asfloat(0x3d93a92au), ps.z, mad(asfloat(0x3e59999au), ps.x, asfloat(0x3f372474u) * ps.y));
            float inv_p  = rcp(mad(luma_p, tonemap_k, 1.0f));
            float eff_a  = (blend_a * hist_scale) * dir_conf;
            tm_c = mad(mad(ps, inv_p, -tm_c), eff_a, tm_c);
        }

        float luma_o = mad(asfloat(0x3d93a92au), tm_c.z, mad(asfloat(0x3e59999au), tm_c.x, asfloat(0x3f372474u) * tm_c.y));
        float3 out_s = (tm_c * rcp(mad(-luma_o, tonemap_k, 1.0f))) * exp_pair.y;

        if (pack_aux_9e5)
        {
            uint p9 = pack_rgb9e5(out_s);
            RWTexture2D<uint4> u_608 = ResourceDescriptorHeap[table_slot(tableB, 608u)];
            u_608[uint2(px, py)] = uint4(p9, p9, p9, p9);
        }
        else
        {
            RWTexture2D<float4> u_800 = ResourceDescriptorHeap[table_slot(tableB, 800u)];
            u_800[uint2(px, py)] = float4(out_s.x, out_s.y, out_s.z, 0.0f);
        }
        RWTexture2D<float4> u_768 = ResourceDescriptorHeap[table_slot(tableB, 768u)];
        u_768[uint2(px, py)] = float4(out_s.x, out_s.y, out_s.z, 0.0f);
    }

    // Tertiary / indirect history path (b256_y bit 3)
    if ((b256_y & 8u) == 0u)
    {
        if (pack_aux_9e5)
        {
            RWTexture2D<float4> u_640 = ResourceDescriptorHeap[table_slot(tableB, 640u)];
            u_640[uint2(px, py)] = 0.0f;
        }
        else
        {
            RWTexture2D<float4> u_672 = ResourceDescriptorHeap[table_slot(tableB, 672u)];
            u_672[uint2(px, py)] = 0.0f;
        }
    }
    else
    {
        Texture2D<float4> tex_b96 = ResourceDescriptorHeap[table_slot(tableB, 96u)];
        float3 cur_t = tex_b96.Load(int3(px, py, 0)).xyz * exp_pair.x;
        float3 out_t = cur_t;

        if (blend_a > 0.0f)
        {
            Texture2D<float4> tex_b416 = ResourceDescriptorHeap[table_slot(tableB, 416u)];
            float4 tg = tex_b416.GatherGreen(s1, prev_gather_uv);
            float4 tr = tex_b416.GatherRed(s1, prev_gather_uv);
            float4 tb = tex_b416.GatherBlue(s1, prev_gather_uv);

            if (!tonemap_k_loaded)
            {
                Texture2D<float4> tex_a2560 = ResourceDescriptorHeap[table_slot(tableA, 2560u)];
                float a2560_0 = tex_a2560.Load(int3(0, 0, 0)).x;
                tonemap_k = asfloat(cb_a3840.Load4(v_a3840.off + 144u).x) * a2560_0;
                tonemap_k_loaded = true;
            }

            float tw_z = ((tg.z + tr.z + tb.z) > 0.0f) ? tap_weights.y : 0.0f;
            float tw_w = ((tg.w + tr.w + tb.w) > 0.0f) ? tap_weights.x : 0.0f;
            float tw_y = ((tg.y + tr.y + tb.y) > 0.0f) ? tap_weights.w : 0.0f;
            float tw_x = ((tg.x + tr.x + tb.x) > 0.0f) ? tap_weights.z : 0.0f;

            float inv_twt = rcp((tw_w + tw_z) + (tw_x + tw_y));
            float3 pt;
            pt.x = mad((tw_x > 0.0f) ? tr.x : 0.0f, tw_x,
                   mad((tw_y > 0.0f) ? tr.y : 0.0f, tw_y,
                   mad((tw_w > 0.0f) ? tr.w : 0.0f, tw_w, ((tw_z > 0.0f) ? tr.z : 0.0f) * tw_z))) * inv_twt;
            pt.y = mad((tw_x > 0.0f) ? tg.x : 0.0f, tw_x,
                   mad((tw_y > 0.0f) ? tg.y : 0.0f, tw_y,
                   mad((tw_w > 0.0f) ? tg.w : 0.0f, tw_w, ((tw_z > 0.0f) ? tg.z : 0.0f) * tw_z))) * inv_twt;
            pt.z = mad((tw_x > 0.0f) ? tb.x : 0.0f, tw_x,
                   mad((tw_y > 0.0f) ? tb.y : 0.0f, tw_y,
                   mad((tw_w > 0.0f) ? tb.w : 0.0f, tw_w, ((tw_z > 0.0f) ? tb.z : 0.0f) * tw_z))) * inv_twt;

            float luma_ct = mad(asfloat(0x3d93a92au), cur_t.z, mad(asfloat(0x3e59999au), cur_t.x, asfloat(0x3f372474u) * cur_t.y));
            float3 tm_t = cur_t * rcp(mad(tonemap_k, luma_ct, 1.0f));

            if (pt.x > 0.0f || pt.y > 0.0f || pt.z > 0.0f)
            {
                if (!prev_exp_loaded)
                {
                    ViewRef v_a1216 = open_raw(tableA, 1216u);
                    ByteAddressBuffer b_a1216 = ResourceDescriptorHeap[v_a1216.slot];
                    prev_exp_val = asfloat(b_a1216.Load(v_a1216.off));
                    prev_exp_loaded = true;
                }
                float3 pts = pt * prev_exp_val;
                float  luma_pt = mad(asfloat(0x3d93a92au), pts.z, mad(asfloat(0x3e59999au), pts.x, asfloat(0x3f372474u) * pts.y));
                float  inv_pt  = rcp(mad(luma_pt, tonemap_k, 1.0f));
                float  eff_a   = (blend_a * hist_scale) * dir_conf;
                tm_t = mad(mad(pts, inv_pt, -tm_t), eff_a, tm_t);
            }

            float luma_ot = mad(asfloat(0x3d93a92au), tm_t.z, mad(asfloat(0x3e59999au), tm_t.x, asfloat(0x3f372474u) * tm_t.y));
            out_t = tm_t * rcp(mad(-luma_ot, tonemap_k, 1.0f));
        }

        float3 out_t_s = out_t * exp_pair.y;
        if (pack_aux_9e5)
        {
            float p9 = asfloat(pack_rgb9e5(out_t_s));
            RWTexture2D<float4> u_640 = ResourceDescriptorHeap[table_slot(tableB, 640u)];
            u_640[uint2(px, py)] = float4(p9, p9, p9, p9);
        }
        else
        {
            RWTexture2D<float4> u_672 = ResourceDescriptorHeap[table_slot(tableB, 672u)];
            u_672[uint2(px, py)] = float4(out_t_s.x, out_t_s.y, out_t_s.z, 0.0f);
        }
    }

    // Half-resolution 5/5/6-bit packed history update on even (2x2) pixels
    if (((px | py) & 1u) == 0u)
    {
        uint hx = px >> 1u;
        uint hy = py >> 1u;
        Texture2D<uint4> tex_b384 = ResourceDescriptorHeap[table_slot(tableB, 384u)];
        uint cur_p = tex_b384.Load(int3(hx, hy, 0)).x;
        float c0 = saturate(asfloat(0x3c820821u) * float(cur_p & 63u));
        float c1 = saturate(asfloat(0x3d042108u) * float((cur_p >> 6u) & 31u));
        float c2 = saturate(asfloat(0x3d042108u) * float((cur_p >> 11u) & 31u));

        if (saturate(prev_uv.x) == prev_uv.x && saturate(prev_uv.y) == prev_uv.y)
        {
            uint phx = uint(round(0.5f * prev_px_f.x));
            uint phy = uint(round(0.5f * prev_px_f.y));
            Texture2D<uint4> tex_b320 = ResourceDescriptorHeap[table_slot(tableB, 320u)];
            uint pre_p = tex_b320.Load(int3(phx, phy, 0)).x;
            float p0 = saturate(asfloat(0x3c820821u) * float(pre_p & 63u));
            float p1 = saturate(asfloat(0x3d042108u) * float((pre_p >> 6u) & 31u));
            float p2 = saturate(asfloat(0x3d042108u) * float((pre_p >> 11u) & 31u));

            c0 = mad(p0 - c0, blend_a, c0);
            c1 = mad(p1 - c1, blend_a, c1);
            c2 = mad(p2 - c2, blend_a, c2);
        }

        uint out_p = uint(63.0f * saturate(c0))
                   | (uint(31.0f * saturate(c1)) << 6u)
                   | (uint(31.0f * saturate(c2)) << 11u);
        RWTexture2D<uint4> u_832 = ResourceDescriptorHeap[table_slot(tableB, 832u)];
        u_832[uint2((px + 1u) >> 1u, (py + 1u) >> 1u)] = uint4(out_p, out_p, out_p, out_p);
    }
}
