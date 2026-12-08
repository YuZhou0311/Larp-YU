// Shared alpha-test depth-only cutout pixel shader (49 RDNA2 instructions, 0 loops).
// Instantiated by byte-identical twin shaders:
//   - 3084ebdc38f9b9ec
//   - 41a3abc010f0e04d
//
// Samples one bindless 2D alpha texture via SamplerDescriptorHeap[67], computes
//   alpha = mul_legacy(mul_legacy(color.a, alpha_scale) * 2.0, tex.a),
// and discards when threshold > alpha.
//
// Improvements over the translated DXIL:
//   1. Eliminates dead WQM liveness scaffolding (`IsHelperLane` + 4x `QuadReadLaneAt` + branch
//      to duplicated discard blocks) in favor of a single clean `if (threshold > alpha) discard;`.
//   2. Streamlines raw-view descriptor/shift loading while preserving exact `TITLE_LIMIT` /
//      `HEAP_VIEW_SLOT` / `NULL_SLOT` bounds via `view_heap_layout.hlsli` (1M and 2M compatible)
//      and exact 0-ULP `mul_legacy` arithmetic.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4]; // ud[2].x = table A (dw8), ud[2].y = table B (dw9), ud[3].z = index offset (dw14)
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint MAX_BYTE     = 2147483584u;
static const uint MAX_BIAS_IDX = 2097151u;

uint load_raw_dword(uint table_base, uint table_byte_off, uint elem_byte_off)
{
    uint word = t_tables.Load(((table_base + table_byte_off) >> 5u) << 2u);
    bool in_heap = (word >> 31u) != 0u;
    uint slot;
    uint shift;
    if (in_heap)
    {
        slot  = HEAP_VIEW_SLOT;
        shift = word << 4u;
    }
    else
    {
        slot  = min(word, NULL_SLOT);
        shift = t_shifts.Load(min(slot, MAX_BIAS_IDX) << 2u);
    }
    uint addr = elem_byte_off + shift;
    if (addr < shift) addr = elem_byte_off;
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf.Load(min(addr, MAX_BYTE));
}

float mul_legacy(float a, float b)
{
    return (min(abs(a), abs(b)) == 0.0f) ? 0.0f : (a * b);
}

struct PSInput
{
    float4 pos   : SV_Position; // reg 0 .xyzw
    float2 uv    : TEXCOORD0;   // reg 1 .xy
    float4 color : COLOR0;      // reg 2 .xyzw (.w = vertex alpha)
};

void main(PSInput input)
{
    uint tableA  = ud[2].x;
    uint tableB  = ud[2].y;
    uint raw_idx = ud[3].z;

    // B +0x20 (32 B): alpha scale at byte 0; A +0x400 (1024 B): alpha threshold at byte 16
    float alpha_scale = asfloat(load_raw_dword(tableB, 32u, 0u));
    float threshold   = asfloat(load_raw_dword(tableA, 1024u, 16u));

    precise float prod   = mul_legacy(input.color.w, alpha_scale);
    precise float scaled = prod * 2.0f;
    // mul_legacy(0, tex_a) == 0 for any tex_a, so quads with scaled == 0 and threshold > 0
    // can discard before fetching the bindless texture slot or sampling the alpha texture.
    if (scaled == 0.0f && threshold > 0.0f)
        discard;

    // A +0x740 (1856 B): bindless texture slot at byte offset raw_idx
    uint tex_word = load_raw_dword(tableA, 1856u, raw_idx);
    uint tex_slot = min(tex_word & 0x07ffffffu, TITLE_LIMIT);

    Texture2D<float4> tex = ResourceDescriptorHeap[tex_slot];
    SamplerState smp = SamplerDescriptorHeap[67];
    float tex_a = tex.Sample(smp, input.uv).w;

    float alpha = mul_legacy(scaled, tex_a);
    if (threshold > alpha)
        discard;
}
