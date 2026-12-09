// DoF-off passthrough for PS_Composite (fc1d3a0b71275bae).
// Outputs unblurred scene color (t80, table +96) directly to SV_Target0.

#ifndef LARP_VIEW_HEAP_SIZE
#define LARP_VIEW_HEAP_SIZE 1000000u
#endif
static const uint NULL_SLOT = LARP_VIEW_HEAP_SIZE - 1u;

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};
ByteAddressBuffer g_tables : register(t252, space1);
SamplerState s0 : register(s0, space0);

float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0
{
    uint table_base = ud[2].y;
    uint byte_off = ((table_base + 96u) >> 5u) << 2u;
    uint color_slot = min(g_tables.Load(min(byte_off, 2147483584u)), NULL_SLOT);
    Texture2D<float4> scene_color = ResourceDescriptorHeap[color_slot];
    float3 rgb = scene_color.SampleLevel(s0, uv, 0.0).rgb;
    return float4(rgb, 1.0);
}
