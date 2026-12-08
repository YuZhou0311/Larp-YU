// Parameterized G-Buffer + Detail + Wetness + 3D Voxel-Bitfield AO pixel shader template.
// Instantiated by twin shaders that differ only in two Table-B descriptor offsets:
//   - b0e293b1b8fa5a77: OFF_B_EYE = 416u (0x1a0), OFF_B_VIEW = 224u (0x0e0)
//   - 47ec43235084505f: OFF_B_EYE = 352u (0x160), OFF_B_VIEW = 192u (0x0c0)
//
// Optimizations over the translated DXIL while preserving 0-ULP numeric and quad-derivative fidelity:
//   1. Two-phase 3x3x3 voxel bitfield AO filter:
//      - Phase 1 fetches the 3x3x3 occupancy bits into a scalar 27-bit mask (`uint occ_mask`,
//        zero `alloca`), iterating `(iz, iy)` rows so 3 consecutive X bits share one 32-bit
//        dword 93.75% of the time (~9.3 loads vs 27), with full 6-face boundary handling.
//      - Uniform/empty fast-paths skip Phase 2 completely when `occ_mask == 0u` (0-ULP exact `1.0f`)
//        or `occ_mask == 0x07ffffffu` (`0.0f`), and skip zero-weight corners (`d2 >= 2.25f` when
//        `gamma > 0.0f`, 0-ULP exact) saving ~40% of Phase 2 transcendentals even on mixed tiles.
//      - Skips the entire voxel AO volume search whenever the IGN dither discard result is already
//        provably independent of `voxel_ao` (e.g. `tc17.x == 0`, or guaranteed keep/discard).
//   2. Coalesced vectorized Load4/Load3/Load2 reads for bindless texture table, CBVs, view data,
//      and 84-byte volume descriptors; skips `t_shifts` loads when `in_heap` is true.
//   3. Replaces 4x 25-instruction software IEEE FP-class `lshr 516` checks with `isinf(r) ? abs(r) : r`,
//      4x 11-instruction software NaN-guarded `med3` blocks with `clamp` / `med3_f`, dead `QuadOp(0)`
//      scaffolding with direct uniform check, and 5x redundant `discard` + WQM boilerplate with a
//      single final `discard`.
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

uint  raw_load1(ByteAddressBuffer b, uint shift, uint off) { return b.Load(raw_addr(shift, off)); }
uint2 raw_load2(ByteAddressBuffer b, uint shift, uint off) { return b.Load2(raw_addr(shift, off)); }
uint3 raw_load3(ByteAddressBuffer b, uint shift, uint off) { return b.Load3(raw_addr(shift, off)); }
uint4 raw_load4(ByteAddressBuffer b, uint shift, uint off) { return b.Load4(raw_addr(shift, off)); }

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
    float4 pos  : SV_Position;                // reg 0 .xyzw (.xy, .w used)
    float4 col1 : COLOR1;                     // reg 1 .xyzw (.xyz used)
    float2 tc0  : TEXCOORD0;                  // reg 2 .xy
    float  tc9  : TEXCOORD9;                  // reg 2 .z
    float3 tc1  : TEXCOORD1;                  // reg 3 .xyz  (vertex normal)
    float4 tc4  : TEXCOORD4;                  // reg 4 .xyzw (vertex tangent + sign)
    float3 tc3  : TEXCOORD3;                  // reg 5 .xyz  (world pos)
    float4 col2 : COLOR2;                     // reg 6 .xyzw (tint RGB + mask)
    float4 tc10 : TEXCOORD10;                 // reg 7 .xyzw (prev clip .xy, .w)
    nointerpolation float4 tc17 : TEXCOORD17; // reg 8 .xyzw (.x = fade/dither weight)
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

    // A +0xac0 (2752 B): bindless texture index array + global 3D voxel bitfield pool
    RawView v_aac0 = open_raw(tableA, 2752u);
    ByteAddressBuffer b_aac0 = ResourceDescriptorHeap[v_aac0.slot];

    // Camera eye origin (Table B + OFF_B_EYE)
    RawView v_beye = open_cbv(tableB, OFF_B_EYE);
    ByteAddressBuffer b_beye = ResourceDescriptorHeap[v_beye.slot];
    float3 eye_origin = asfloat(b_beye.Load3(v_beye.shift + 192u));
    float3 rel_pos = input.tc3 - eye_origin;

    // Object index & wetness gate (Table B + 96)
    RawView v_b60 = open_raw(tableB, 96u);
    ByteAddressBuffer b_b60 = ResourceDescriptorHeap[v_b60.slot];
    uint  obj_idx = b_b60.Load(v_b60.shift + 20u);
    float b60_0   = asfloat(b_b60.Load(v_b60.shift));

    // Frame/global constants (Table A + 1760): load frame_idx early for hoisted IGN dither #2
    RawView v_a6e0 = open_raw(tableA, 1760u);
    ByteAddressBuffer b_a6e0 = ResourceDescriptorHeap[v_a6e0.slot];
    uint frame_idx = b_a6e0.Load(v_a6e0.shift + 1520u);

    // Hoisted IGN dither #2 + 3D Voxel-Bitfield AO + discard BEFORE all texture fetches and PBR
    // shading. Eliminates all 8 texture samples & shading for discarded quads and decouples
    // voxel-AO VGPR lifetime from the PBR/detail/wetness pipeline for higher wave occupancy.
    RawView v_b20 = open_raw(tableB, 32u);
    ByteAddressBuffer b_b20 = ResourceDescriptorHeap[v_b20.slot];
    uint inv_flag = b_b20.Load(v_b20.shift + 32u);

    float f_ign2 = float((frame_idx + 9u) & 63u);
    float ix2    = mad(asfloat(0x40b2d2d8u), f_ign2, input.pos.x);
    float iy2    = mad(asfloat(0x40b2d2d8u), f_ign2, input.pos.y);
    float ign2   = frac_rdna(asfloat(0x4253ee82u) * frac_rdna(mad(asfloat(0x3d897143u), ix2, asfloat(0x3bbf4590u) * iy2)));

    float fade_w = input.tc17.x;
    bool  need_voxel_ao = true;
    if (fade_w == 0.0f)
    {
        need_voxel_ao = false;
    }
    else if (fade_w > 0.0f)
    {
        // voxel_ao is strictly in [0, 1]:
        //   inv_flag == 0 => ao_thresh = voxel_ao * fade_w <= fade_w (if fade_w < ign2, always discard)
        //   inv_flag != 0 => ao_thresh = 1 - voxel_ao * fade_w >= 1 - fade_w (if 1 - fade_w >= ign2, always keep)
        if ((inv_flag == 0u && fade_w < ign2) || (inv_flag != 0u && (1.0f - fade_w) >= ign2))
            need_voxel_ao = false;
    }

    float voxel_ao = 1.0f;
    if (need_voxel_ao)
    {
        RawView v_a120 = open_raw(tableA, 288u);
        ByteAddressBuffer b_a120 = ResourceDescriptorHeap[v_a120.slot];
        uint voxel_ao_cfg = b_a120.Load(v_a120.shift + 40u);

        if ((voxel_ao_cfg & 1u) != 0u)
        {
            RawView v_ab20 = open_raw(tableA, 2848u);
            ByteAddressBuffer b_ab20 = ResourceDescriptorHeap[v_ab20.slot];
            uint vol_list_id  = raw_load1(b_ab20, v_ab20.shift, obj_idx * 48u + 36u) & 0xffffu;
            uint vol_list_off = vol_list_id * 76u;

            RawView v_a320 = open_raw(tableA, 800u);
            ByteAddressBuffer b_a320 = ResourceDescriptorHeap[v_a320.slot];
            uint vol_list_flags = raw_load1(b_a320, v_a320.shift, vol_list_off + 72u);

            if ((vol_list_flags & 16u) == 0u)
            {
                uint vol_count = min(raw_load1(b_a320, v_a320.shift, vol_list_off), 128u);
                if (vol_count > 0u)
                {
                    RawView v_a8e0 = open_raw(tableA, 2272u);
                    ByteAddressBuffer b_a8e0 = ResourceDescriptorHeap[v_a8e0.slot];
                    float max_dist = max(asfloat(b_a120.Load(v_a120.shift + 32u)), 0.0f);

                    bool   found = false;
                    float  hit_sdf = 0.0f;
                    float3 hit_gpos = 0.0f;
                    uint3  hit_dims = 0u;
                    uint   hit_bit_base = 0u;

                    for (uint vi = 0u; vi < vol_count; ++vi)
                    {
                        uint vol_id = raw_load1(b_a320, v_a320.shift, vol_list_off + 4u + (vi << 2u));
                        uint vbase  = vol_id * 84u;

                        // Coalesced loads of 84-byte volume descriptor
                        uint   bit_base = raw_load1(b_a8e0, v_a8e0.shift, vbase);
                        float4 r0 = asfloat(raw_load4(b_a8e0, v_a8e0.shift, vbase + 4u));
                        float4 r1 = asfloat(raw_load4(b_a8e0, v_a8e0.shift, vbase + 20u));
                        float4 r2 = asfloat(raw_load4(b_a8e0, v_a8e0.shift, vbase + 36u));
                        uint4  r3 = raw_load4(b_a8e0, v_a8e0.shift, vbase + 52u);
                        float3 aabb_max = asfloat(raw_load3(b_a8e0, v_a8e0.shift, vbase + 68u));

                        uint3  dims     = uint3(r3.x & 1023u, (r3.x >> 10u) & 1023u, (r3.x >> 20u) & 1023u);
                        float3 fdims    = float3(dims);
                        float3 aabb_min = asfloat(r3.yzw);
                        float3 cell     = (aabb_max - aabb_min) * rcp(fdims);

                        float3 dp = rel_pos - float3(r0.w, r1.w, r2.w);
                        float3 local_p = float3(
                            mad(r2.x, dp.z, mad(r1.x, dp.y, r0.x * dp.x)),
                            mad(r2.y, dp.z, mad(r1.y, dp.y, r0.y * dp.x)),
                            mad(r2.z, dp.z, mad(r1.z, dp.y, r0.z * dp.x)));

                        float3 gpos = (local_p - aabb_min) * rcp(cell);

                        bool inside = all(gpos >= 0.0f) && all(gpos < fdims);
                        float sdf;
                        if (inside)
                        {
                            float3 edge_d = min(fdims - gpos, gpos) * cell;
                            sdf = -min(edge_d.x, min(edge_d.y, edge_d.z));
                        }
                        else
                        {
                            float3 out_d = (gpos - clamp(gpos, 0.0f, fdims)) * cell;
                            sdf = sqrt(mad(out_d.z, out_d.z, mad(out_d.y, out_d.y, out_d.x * out_d.x)));
                        }

                        if (bit_base != 0xffffffffu && sdf <= max_dist)
                        {
                            found = true;
                            hit_sdf = sdf;
                            hit_gpos = gpos;
                            hit_dims = dims;
                            hit_bit_base = bit_base;
                            break;
                        }
                    }

                    if (found && hit_sdf <= 0.0f)
                    {
                        int3 cpos = int3(floor(hit_gpos));
                        uint dimX = hit_dims.x;
                        uint dimY = hit_dims.y;
                        uint dimZ = hit_dims.z;

                        // Phase 1: Cache all 27 occupancy bits into scalar `occ_mask` (bit = ix*9 + iy*3 + iz).
                        uint occ_mask = 0u;
                        [loop]
                        for (uint iz = 0u; iz < 3u; ++iz)
                        {
                            int vz = cpos.z + (int)iz - 1;
                            if ((uint)vz >= dimZ)
                                continue;
                            uint z_row = (uint)vz * dimY;

                            [loop]
                            for (uint iy = 0u; iy < 3u; ++iy)
                            {
                                int vy = cpos.y + (int)iy - 1;
                                if ((uint)vy >= dimY)
                                    continue;

                                uint row_bit_base = (z_row + (uint)vy) * dimX;
                                uint yz_bit = iy * 3u + iz;

                                if ((uint)cpos.x < dimX)
                                {
                                    uint bit_c    = row_bit_base + (uint)cpos.x;
                                    uint lane_bit = bit_c & 31u;
                                    uint word_off = ((bit_c >> 3u) & 0x1ffffffcu) + hit_bit_base;
                                    uint word_c   = raw_load1(b_aac0, v_aac0.shift, word_off);

                                    // ix = 1 (dx = 0)
                                    occ_mask |= ((word_c >> lane_bit) & 1u) << (9u + yz_bit);

                                    // ix = 0 (dx = -1)
                                    if (cpos.x > 0)
                                    {
                                        uint b_prev;
                                        if (lane_bit != 0u)
                                        {
                                            b_prev = (word_c >> (lane_bit - 1u)) & 1u;
                                        }
                                        else
                                        {
                                            uint prev_bit = bit_c - 1u;
                                            uint prev_off = ((prev_bit >> 3u) & 0x1ffffffcu) + hit_bit_base;
                                            b_prev = raw_load1(b_aac0, v_aac0.shift, prev_off) >> 31u;
                                        }
                                        occ_mask |= b_prev << yz_bit;
                                    }

                                    // ix = 2 (dx = +1)
                                    if ((uint)(cpos.x + 1) < dimX)
                                    {
                                        uint b_next;
                                        if (lane_bit != 31u)
                                        {
                                            b_next = (word_c >> (lane_bit + 1u)) & 1u;
                                        }
                                        else
                                        {
                                            uint next_bit = bit_c + 1u;
                                            uint next_off = ((next_bit >> 3u) & 0x1ffffffcu) + hit_bit_base;
                                            b_next = raw_load1(b_aac0, v_aac0.shift, next_off) & 1u;
                                        }
                                        occ_mask |= b_next << (18u + yz_bit);
                                    }
                                }
                                else if (cpos.x == (int)dimX && dimX > 0u)
                                {
                                    uint prev_bit = row_bit_base + (dimX - 1u);
                                    uint prev_off = ((prev_bit >> 3u) & 0x1ffffffcu) + hit_bit_base;
                                    uint b_prev   = (raw_load1(b_aac0, v_aac0.shift, prev_off) >> (prev_bit & 31u)) & 1u;
                                    occ_mask |= b_prev << yz_bit;
                                }
                                else if (cpos.x == -1 && dimX > 0u)
                                {
                                    uint next_bit = row_bit_base;
                                    uint next_off = ((next_bit >> 3u) & 0x1ffffffcu) + hit_bit_base;
                                    uint b_next   = (raw_load1(b_aac0, v_aac0.shift, next_off) >> (next_bit & 31u)) & 1u;
                                    occ_mask |= b_next << (18u + yz_bit);
                                }
                            }
                        }

                        // Phase 2: Fast-path empty/full 3x3x3 neighborhoods; otherwise accumulate
                        // in exact console (dx, dy, dz) order skipping zero-weight corners (d2 >= 2.25).
                        if (occ_mask == 0u)
                        {
                            voxel_ao = 1.0f;
                        }
                        else if (occ_mask == 0x07ffffffu)
                        {
                            voxel_ao = 0.0f;
                        }
                        else
                        {
                            float  gamma   = asfloat(b_a120.Load(v_a120.shift + 12u));
                            float3 off     = 0.5f - hit_gpos;
                            float  occ     = 0.0f;
                            float  total_w = 0.0f;
                            uint   mask_bit = 1u;

                            [loop]
                            for (int dx = -1; dx <= 1; ++dx)
                            {
                                float fx  = float(cpos.x + dx) + off.x;
                                float fx2 = fx * fx;

                                [loop]
                                for (int dy = -1; dy <= 1; ++dy)
                                {
                                    float fy   = float(cpos.y + dy) + off.y;
                                    float fxy2 = mad(fy, fy, fx2);

                                    [loop]
                                    for (int dz = -1; dz <= 1; ++dz)
                                    {
                                        float fz = float(cpos.z + dz) + off.z;
                                        float d2 = mad(fz, fz, fxy2);
                                        if (d2 < 2.25f || gamma <= 0.0f)
                                        {
                                            float t = saturate(asfloat(0xbf2aaaabu) * (sqrt(d2) - 1.5f));
                                            float w = exp2(mul_legacy(gamma, log2(t)));
                                            if ((occ_mask & mask_bit) != 0u)
                                                occ += w;
                                            total_w += w;
                                        }
                                        mask_bit <<= 1u;
                                    }
                                }
                            }

                            voxel_ao = mad(-occ, rcp(total_w), 1.0f);
                        }
                    }
                }
            }
        }
    }

    float ao_thresh = (inv_flag != 0u) ? mad(-voxel_ao, fade_w, 1.0f) : (voxel_ao * fade_w);
    if (ign2 > ao_thresh)
        discard;

    // Surviving quads only: load bindless texture slots and run PBR/detail/wetness shading
    uint4 tw03 = raw_load4(b_aac0, v_aac0.shift, idxOff);
    uint2 tw45 = raw_load2(b_aac0, v_aac0.shift, idxOff + 16u);
    uint  tw0  = tw03.x; // albedo
    uint  tw1  = tw03.y; // mask
    uint  tw3  = tw03.w; // detail 2DArray
    uint  tw4  = tw45.x; // orm
    uint  tw5  = tw45.y; // normal

    // Vertex TBN rounded through f16 (matching console packed interpolators)
    float t_x = f16tof32(f32tof16(input.tc4.x));
    float t_y = f16tof32(f32tof16(input.tc4.y));
    float t_z = f16tof32(f32tof16(input.tc4.z));
    float t_w = f16tof32(f32tof16(input.tc4.w));
    float n_x = f16tof32(f32tof16(input.tc1.x));
    float n_y = f16tof32(f32tof16(input.tc1.y));
    float n_z = f16tof32(f32tof16(input.tc1.z));

    float b_y = mad(n_x, t_z, -(n_z * t_x)) * t_w;
    float b_z = mad(n_y, t_x, -(n_x * t_y)) * t_w;
    float b_x = mad(n_z, t_y, -(n_y * t_z)) * t_w;

    // View basis & motion jitter (Table B + OFF_B_VIEW)
    RawView v_bview = open_raw(tableB, OFF_B_VIEW);
    ByteAddressBuffer b_bview = ResourceDescriptorHeap[v_bview.slot];
    float3 bv_16 = asfloat(b_bview.Load3(v_bview.shift + 16u));
    float3 bv_28 = asfloat(b_bview.Load3(v_bview.shift + 28u));
    float3 bv_40 = asfloat(b_bview.Load3(v_bview.shift + 40u));
    float4 bv_68 = asfloat(b_bview.Load4(v_bview.shift + 68u));

    float ndc_y  = mad(-(input.pos.y + input.pos.y), bv_68.w, 1.0f);
    float ndc_x  = mad((input.pos.x + input.pos.x), bv_68.z, -1.0f);
    float vpos_z = mad(bv_40.x, ndc_x, mad(ndc_y, bv_40.y, bv_40.z)) * input.pos.w;
    float vpos_x = mad(bv_16.x, ndc_x, mad(ndc_y, bv_16.y, bv_16.z)) * input.pos.w;
    float vpos_y = mad(bv_28.x, ndc_x, mad(ndc_y, bv_28.y, bv_28.z)) * input.pos.w;

    // Material CBV (Table C + 0)
    RawView v_c0 = open_cbv(tableC, 0u);
    ByteAddressBuffer b_c0 = ResourceDescriptorHeap[v_c0.slot];
    float2 c_20  = asfloat(b_c0.Load2(v_c0.shift + 32u));
    float  c_40w = asfloat(b_c0.Load(v_c0.shift + 76u));
    float4 c_50  = asfloat(b_c0.Load4(v_c0.shift + 80u));
    float  c_60x = asfloat(b_c0.Load(v_c0.shift + 96u));
    float  c_70y = asfloat(b_c0.Load(v_c0.shift + 116u));
    float  c_80y = asfloat(b_c0.Load(v_c0.shift + 132u));
    float2 c_90zw = asfloat(b_c0.Load2(v_c0.shift + 152u));
    float3 c_a0  = asfloat(b_c0.Load3(v_c0.shift + 160u));
    float3 c_d0yzw = asfloat(b_c0.Load3(v_c0.shift + 212u));
    uint4  c_e0u = b_c0.Load4(v_c0.shift + 224u);
    float4 c_e0  = asfloat(c_e0u);
    float3 c_f0  = asfloat(b_c0.Load3(v_c0.shift + 240u));
    float  c_100z = asfloat(b_c0.Load(v_c0.shift + 264u));

    // Base texture samples
    float2 uv = input.tc0;
    SamplerState smp66 = SamplerDescriptorHeap[66];
    SamplerState smp67 = SamplerDescriptorHeap[67];
    SamplerState smp75 = SamplerDescriptorHeap[75];
    SamplerState smp82 = SamplerDescriptorHeap[82];

    Texture2D<float4> tex_albedo = ResourceDescriptorHeap[min(tw0 & 0x07ffffffu, TITLE_LIMIT)];
    Texture2D<float4> tex_mask   = ResourceDescriptorHeap[min(tw1 & 0x07ffffffu, TITLE_LIMIT)];
    Texture2D<float4> tex_orm    = ResourceDescriptorHeap[min(tw4 & 0x07ffffffu, TITLE_LIMIT)];
    Texture2D<float4> tex_normal = ResourceDescriptorHeap[min(tw5 & 0x07ffffffu, TITLE_LIMIT)];

    float3 mask_rgb   = tex_mask.Sample(smp67, uv).xyz;
    float2 orm_rg     = tex_orm.Sample(smp67, uv).xy;
    float3 albedo_rgb = tex_albedo.Sample(smp82, uv).xyz;
    float2 norm_rg    = tex_normal.Sample(smp75, uv).xy;

    // Normalize TBN
    float rsqrt_t = rsqrt(mad(t_z, t_z, mad(t_x, t_x, t_y * t_y)));
    float rsqrt_n = rsqrt(mad(n_z, n_z, mad(n_x, n_x, n_y * n_y)));
    float rsqrt_b = rsqrt(mad(b_z, b_z, mad(b_x, b_x, b_y * b_y)));

    float3 T_norm = float3(rsqrt_t * t_x, rsqrt_t * t_y, rsqrt_t * t_z);
    float3 N_norm = float3(rsqrt_n * n_x, rsqrt_n * n_y, rsqrt_n * n_z);
    float3 B_norm = float3(
        mul_legacy(rsqrt_b, b_x),
        mul_legacy(rsqrt_b, b_y),
        mul_legacy(rsqrt_b, b_z));

    float s_val   = saturate(c_60x + saturate(-c_90zw.x));
    bool  has_sss = (s_val > 0.0f);

    // Optional detail UV rotation
    float rot_u = uv.x;
    float rot_v = uv.y;
    if (c_e0u.w != 0u)
    {
        float t = asfloat(0x3b360b60u) * c_e0.w;
        float f = mad(asfloat(0x3b360b60u), c_e0.w, -trunc(t));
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
    if (!(c_d0yzw.y == 24.0f && c_d0yzw.z == 24.0f))
    {
        float det_w = mad((c_e0.x < 0.0f) ? 0.0f : 1.0f, c_e0.x - mask_rgb.x, mask_rgb.x);

        float det_slice_f;
        if (c_e0.y >= 0.0f)
        {
            det_slice_f = c_e0.y;
        }
        else
        {
            uint3 c110   = b_c0.Load3(v_c0.shift + 272u);
            uint  shift2 = (uint(16.0f * mask_rgb.y) << 1u) & 31u;
            uint  idx    = ((c110.x >> shift2) & 3u)
                         | (((c110.y >> shift2) & 3u) << 2u)
                         | (((c110.z >> shift2) & 3u) << 4u);
            det_slice_f = float(idx);
        }

        float det_slice = round(trunc(det_slice_f));
        float det_u     = (c_d0yzw.y * input.tc9) * rot_u;
        float det_v     = (c_d0yzw.z * input.tc9) * rot_v;

        Texture2DArray<float4> tex_detail = ResourceDescriptorHeap[min(tw3 & 0x07ffffffu, TITLE_LIMIT)];
        float3 det_s;
        if (c_e0.z != 0.0f)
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
            float blend_t  = saturate(mad(asfloat(0xbdcccccd), diff_sum, nf));
            det_s = float3(
                mad(s1.x - s0.x, blend_t, s0.x),
                mad(s1.y - s0.y, blend_t, s0.y),
                mad(s1.z - s0.z, blend_t, s0.z));
        }
        else
        {
            det_s = tex_detail.Sample(smp75, float3(det_u, det_v, det_slice)).xyz;
        }

        float det_n_scale = c_d0yzw.x * det_w;
        det_nx     = det_n_scale * mad(det_s.x, 2.0f, -1.0f);
        det_ny     = det_n_scale * mad(det_s.y, 2.0f, -1.0f);
        det_albedo = mad(det_s.z - 0.5f, det_w, 0.5f);
    }

    // Detail albedo / roughness / mask overlay modulation
    float det_a_mul  = mad(mad(saturate(det_albedo), 2.0f, -1.0f), c_f0.x, 1.0f);
    float alb_r      = det_a_mul * albedo_rgb.x;
    float alb_g      = det_a_mul * albedo_rgb.y;
    float alb_b      = det_a_mul * albedo_rgb.z;

    float r_low      = saturate(mad(det_albedo, -2.0f, 1.0f));
    float r_high     = 0.5f * saturate(mad(det_albedo, 2.0f, -1.0f));
    float base_rough = saturate(mad(r_high, c_f0.z, mad(c_f0.y, r_low, orm_rg.y)));

    float m2z    = mask_rgb.z + mask_rgb.z;
    float ov_a   = mad(-((1.0f - mask_rgb.z) * 2.0f), 1.0f - det_albedo, mad(-m2z, det_albedo, 1.0f));
    float ov_b   = mad(m2z, det_albedo, -mask_rgb.z);
    float ov_res = c_100z * mad(ov_a, (0.5f > mask_rgb.z) ? 0.0f : 1.0f, ov_b);

    // Base + detail normal blend and tangent->world transform
    float bn_x = mad(norm_rg.x, 2.0f, -1.0f);
    float bn_y = mad(norm_rg.y, 2.0f, -1.0f);
    float rn_k = (mad(bn_x, -det_nx, -(bn_y * det_ny)) + 2.0f) * 0.5f;
    float tn_y = mad(rn_k, bn_y, det_ny);
    float tn_x = mad(rn_k, bn_x, det_nx);
    float tn_z = sqrt(max(asfloat(0x38d1b717u), mad(-tn_x, tn_x, mad(-tn_y, tn_y, 1.0f))));

    float nz_x = mul_legacy(N_norm.x, tn_z);
    float nz_y = mul_legacy(N_norm.y, tn_z);
    float nz_z = mul_legacy(N_norm.z, tn_z);

    if (c_70y != 1.0f)
    {
        tn_x *= c_70y;
        tn_y *= c_70y;
    }

    float wn_y   = mad(T_norm.y, tn_x, mad(B_norm.y, tn_y, nz_y));
    float wn_x   = mad(T_norm.x, tn_x, mad(B_norm.x, tn_y, nz_x));
    float wn_z   = mad(T_norm.z, tn_x, mad(B_norm.z, tn_y, nz_z));
    float wn_inv = rsqrt(mad(wn_z, wn_z, mad(wn_x, wn_x, wn_y * wn_y)));
    float N_y    = mul_legacy(wn_y, wn_inv);
    float N_x    = mul_legacy(wn_x, wn_inv);
    float N_z    = mul_legacy(wn_z, wn_inv);

    // sRGB -> Linear on CBV tint color
    float3 lin_a0 = float3(srgb_to_lin(c_a0.x), srgb_to_lin(c_a0.y), srgb_to_lin(c_a0.z));

    // Frame/global constants (Table A + 1760; b_a6e0 and frame_idx already loaded above)
    float4 a6e0_304_316 = asfloat(b_a6e0.Load4(v_a6e0.shift + 304u)); // +304, +308, +312, +316
    float2 a6e0_320_324 = asfloat(b_a6e0.Load2(v_a6e0.shift + 320u)); // +320, +324
    float2 a6e0_1728    = asfloat(b_a6e0.Load2(v_a6e0.shift + 1728u));

    // Rain shadow & puddle / wetness calculation (Table A + 1600).
    // Uniform gate `b60_0 <= 0 && wet_cap != 0` skips both rain-shadow and puddle texture fetches
    // on dry objects and in sunny weather (safe for ESM Sample implicit derivatives); `wet_up != 0`
    // further skips non-derivative SampleLevel/SampleCmpLevelZero on vertical/downward surfaces.
    float wetness = 0.0f;
    if (b60_0 <= 0.0f)
    {
        RawView v_a640 = open_raw(tableA, 1600u);
        ByteAddressBuffer b_a640 = ResourceDescriptorHeap[v_a640.slot];
        uint  a640_504 = b_a640.Load(v_a640.shift + 504u);
        float wet_cap  = mad(asfloat(0x3f010101u), 1.0f, -f16tof32(a640_504 >> 16u));

        if (wet_cap != 0.0f)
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

                    uint  a640_548   = b_a640.Load(v_a640.shift + 548u);
                    float puddle_u   = mad(puddle_sc, vpos_x - eye_origin.x, 0.5f);
                    float puddle_v   = mad(puddle_sc, vpos_y - eye_origin.y, 0.5f);
                    uint  t3136_slot = min(t_tables.Load(((tableA + 3136u) >> 5u) << 2u), NULL_SLOT);
                    Texture2D<float4> tex_puddle = ResourceDescriptorHeap[t3136_slot];
                    float puddle_s   = tex_puddle.SampleLevel(smp66, float2(puddle_u, puddle_v), 0.0f).x;
                    float wet_lo     = f16tof32(a640_548 & 0xffffu);
                    float wet_hi     = f16tof32(a640_548 >> 16u);
                    float wet_puddle = med3_f(puddle_s, wet_lo, wet_hi);
                    wetness = ((wet_puddle * rain_vis) * wet_up) * wet_cap;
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

                uint  a640_548   = b_a640.Load(v_a640.shift + 548u);
                float puddle_u   = mad(puddle_sc, vpos_x - eye_origin.x, 0.5f);
                float puddle_v   = mad(puddle_sc, vpos_y - eye_origin.y, 0.5f);
                uint  t3136_slot = min(t_tables.Load(((tableA + 3136u) >> 5u) << 2u), NULL_SLOT);
                Texture2D<float4> tex_puddle = ResourceDescriptorHeap[t3136_slot];
                float puddle_s   = tex_puddle.SampleLevel(smp66, float2(puddle_u, puddle_v), 0.0f).x;
                float wet_lo     = f16tof32(a640_548 & 0xffffu);
                float wet_hi     = f16tof32(a640_548 >> 16u);
                float wet_puddle = med3_f(puddle_s, wet_lo, wet_hi);
                wetness = ((wet_puddle * rain_vis) * wet_up) * wet_cap;
            }
        }
    }
    float wet_dry     = saturate(mad(10.0f, -wetness, 1.0f));
    float wet_clamped = clamp(mad(-wet_dry, c_50.y, wetness), -1.0f, 1.0f);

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
    float rough_pre_aa = (f10 * mad(c_50.z + 1.0f, base_rough, -base_rough)) + base_rough;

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

    // Albedo color tinting
    float tint_r = mad(c_90zw.y, lin_a0.x - input.col1.x, input.col1.x);
    float tint_g = mad(c_90zw.y, lin_a0.y - input.col1.y, input.col1.y);
    float tint_b = mad(c_90zw.y, lin_a0.z - input.col1.z, input.col1.z);
    float c_r    = alb_r * tint_r;
    float c_g    = alb_g * tint_g;
    float c_b    = alb_b * tint_b;
    float luma   = mad(asfloat(0x3d93a92au), c_b, mad(asfloat(0x3e59999au), c_r, asfloat(0x3f372474u) * c_g));
    float luma_s = c_20.y * luma;
    float tint_w = c_20.x * input.col2.w;
    float col_r  = mad(mad(luma_s, input.col2.x, -c_r), tint_w, c_r);
    float col_g  = mad(mad(luma_s, input.col2.y, -c_g), tint_w, c_g);
    float col_b  = mad(mad(luma_s, input.col2.z, -c_b), tint_w, c_b);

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

    // IGN dither #1 (for mrt3.xy)
    float f_ign1 = float((frame_idx + 19u) & 63u);
    float ix1    = mad(asfloat(0x40b2d2d8u), f_ign1, input.pos.x);
    float iy1    = mad(asfloat(0x40b2d2d8u), f_ign1, input.pos.y);
    float ign1   = frac_rdna(asfloat(0x4253ee82u) * frac_rdna(mad(asfloat(0x3d897143u), ix1, asfloat(0x3bbf4590u) * iy1)));
    float dither = mad(ign1, asfloat(0x3c008081u), asfloat(0xbb808081u));

    // Backscatter / signed-sqrt channel (mrt3.x)
    float vn_dot    = mad(n_z, V_z, mad(n_x, V_x, n_y * V_y));
    float denom_t   = mul_legacy(asfloat(0x40384a12u) * max(asfloat(0x3e31ceafu), vn_dot), a6e0_304_316.y);
    float t_coef    = mad(a6e0_304_316.y - a6e0_304_316.x, curve, a6e0_304_316.x);
    float m_base    = c_50.x + (c_40w * ((mask_rgb.z + asfloat(0xbefcfcfdu)) + ov_res));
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
    float f0_k      = saturate(mad(c_50.w, asfloat(0x3d23d70au), asfloat(0x3d23d70au)));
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
        has_sss ? asfloat(1017159841u) : 0.0f);
    o.mrt1 = float4(
        1.0f - rough_final,
        asfloat(0x3b808081u) * float(u12_x & 255u),
        asfloat(0x3b808081u) * float((pack24 >> 8u) & 255u),
        asfloat(0x3b808081u) * float((pack24 >> 16u) & 255u));
    o.mrt2 = float4(
        sqrt(1.0f - sqrt(spec_r)),
        sqrt(1.0f - sqrt(spec_g)),
        sqrt(1.0f - sqrt(spec_b)),
        has_sss ? s_val : 0.5f);
    o.mrt3 = float4(
        saturate(saturate(mad(signed_sq, 0.5f, 0.5f)) + dither),
        saturate(dither + wet_clamped),
        asfloat(0x3b808081u) * float(obj_idx & 255u),
        asfloat(0x3b808081u) * float((obj_idx >> 8u) & 255u));
    o.mrt4 = float2(mv_x, mv_y);
    return o;
}
