// DoF-off bypass for CS_TileClassificationDownsample8x8 (317f9d22d946ff2e) and
// CS_DOF2TileClassificationDownsample8x8 (291822a279c07067).
// Writes zero Circle-of-Confusion per 8x8 tile so downstream tile classification
// routes 100% of tiles to the title's own CS_SkipComposite and skips blur passes.

#ifndef LARP_VIEW_HEAP_SIZE
#define LARP_VIEW_HEAP_SIZE 1000000u
#endif
static const uint NULL_SLOT = LARP_VIEW_HEAP_SIZE - 1u;

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};
ByteAddressBuffer g_tables : register(t252, space1);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex)
{
    if (gtid != 0u)
    {
        return;
    }
    uint table_base = ud[1].y;
    uint byte_off = ((table_base + 128u) >> 5u) << 2u;
    uint slot = min(g_tables.Load(min(byte_off, 2147483584u)), NULL_SLOT);
    RWTexture2D<float4> tile_coc = ResourceDescriptorHeap[slot];
    tile_coc[gid.xy] = float4(0.0, 0.0, 0.0, 0.0);
}
