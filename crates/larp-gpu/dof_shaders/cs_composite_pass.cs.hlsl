// DoF-off passthrough safety net for CS_Composite (8bdf68156179f2a0).
// Copies unblurred scene color (t80, table +96) directly to output (u7, table +192)
// for each packed 16x16 tile in u11 (table +160).

#ifndef LARP_VIEW_HEAP_SIZE
#define LARP_VIEW_HEAP_SIZE 1000000u
#endif
static const uint NULL_SLOT = LARP_VIEW_HEAP_SIZE - 1u;
static const uint TITLE_LIMIT = NULL_SLOT - 1u - (1u << 17u) - (1u << 18u);
static const uint HEAP_VIEW_SLOT = TITLE_LIMIT + 1u;

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};
ByteAddressBuffer g_tables : register(t252, space1);
SamplerState s0 : register(s0, space0);

uint table_entry(uint table_base, uint off)
{
    uint byte_off = ((table_base + off) >> 5u) << 2u;
    return g_tables.Load(min(byte_off, 2147483584u));
}

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint table_base = ud[1].y;
    uint group_idx = gid.x + ud[1].z;

    uint tiles_slot = min(table_entry(table_base, 160u), NULL_SLOT);
    RWBuffer<float4> tiles = ResourceDescriptorHeap[tiles_slot];
    uint tile = WaveReadLaneFirst(asuint(tiles[min(group_idx, 134217727u)].x));

    uint cb9_raw = table_entry(table_base, 256u);
    bool cb9_heap = (cb9_raw >> 31u) != 0u;
    uint cb9_slot = min(cb9_heap ? HEAP_VIEW_SLOT : cb9_raw, NULL_SLOT);
    uint cb9_off = min(cb9_heap ? (cb9_raw << 4u) : 0u, 2147418112u);
    ByteAddressBuffer cb9 = ResourceDescriptorHeap[cb9_slot];
    float2 inv_size = asfloat(cb9.Load4(cb9_off + 16u)).zw;

    uint2 px = uint2(((tile & 0xFFFFu) << 1u) + gtid.x, ((tile >> 16u) << 1u) + gtid.y);
    float2 uv = (float2(px) + 0.5) * inv_size;

    uint color_slot = min(table_entry(table_base, 96u), NULL_SLOT);
    Texture2D<float4> scene_color = ResourceDescriptorHeap[color_slot];
    float3 rgb = scene_color.SampleLevel(s0, uv, 0.0).rgb;

    uint out_slot = min(table_entry(table_base, 192u), NULL_SLOT);
    RWTexture2D<float4> out_tex = ResourceDescriptorHeap[out_slot];
    out_tex[px] = float4(rgb, 1.0);
}
