// Sparse reflection fill, after ray tracing and before lighting.
// b0 and the two tables are the ordinary translated bindings. Layer 0 is
// opaque, 1 is alpha and 2 is water. The list contains only active tiles.
#include "view_heap_layout.hlsli"
cbuffer UserData : register(b0,space0) { uint4 ud[3]; }
ByteAddressBuffer tables : register(t252,space1);

uint entry(uint base, uint offset) {
    return tables.Load(min(((base + offset) >> 5) * 4u, 0x7fffffc0u));
}
uint slot(uint offset) {
    return min(entry(ud[1].y, offset), NULL_SLOT);
}
uint4 params(uint row) {
    uint e = entry(ud[1].x, 4128);
    bool packed = (e & 0x80000000u) != 0;
    ByteAddressBuffer cb = ResourceDescriptorHeap[packed ? HEAP_VIEW_SLOT : min(e, NULL_SLOT)];
    uint base = packed ? e << 4 : 0;
    return cb.Load4(min(base, 0x7fff0000u) + row * 16);
}

float yOf(float3 c) { return dot(c,float3(.2126,.7152,.0722)); }

[numthreads(8,8,1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID) {
    uint layer = min(ud[1].z, 2u);
    uint2 extent = uint2(asfloat(params(layer).xy));
    float2 reference = asfloat(params(layer+3).xy);
    bool full = extent.x >= reference.x;
    uint g = group.x + ud[2].z;
    // Full ray grids cover 16x16 per listed tile. Half grids cover 8x8.
    uint tile = full ? g >> 2 : g;
    Buffer<float4> tiles = ResourceDescriptorHeap[slot(0)];
    uint origin = asuint(tiles[min(tile,134217727u)].x);
    uint2 p = uint2(origin & 65535, origin >> 16) + lane.xy;
    if (full) p += uint2(g & 1, (g >> 1) & 1) * 8u;
    if (any(p >= extent)) return;

    RWTexture2D<uint> info = ResourceDescriptorHeap[slot(160)];
    uint r = info[p];
    if (r == 0xffffffffu || (r & 0xa0000000u) != 0xa0000000u) return;
    Texture2D<float4> depth = ResourceDescriptorHeap[slot(64)];
    RWTexture2D<float4> light = ResourceDescriptorHeap[slot(96)];
    RWTexture2D<float4> hit = ResourceDescriptorHeap[slot(128)];
    bool dark = params(11).z != 0;
    float z = depth[p].x;
    uint2 best = p;
    float nearest = asfloat(0x7f7fffffu);
    uint donors = 0;
    // Keep the original x-major order and strict depth tie break. No
    // indirect cell is a donor, even after the donor search failed.
    [unroll] for (int i=0; i<9; ++i) {
        if (i==4) continue;
        int2 offset = int2(i/3-1, i%3-1);
        uint2 q = uint2(int2(p)+offset);
        if (any(q>=extent)) continue;
        uint m = info[q];
        if ((m & 0x20000000u) != 0) continue;
        donors |= 1u << i;
        float dz = abs(depth[q].x - z);
        if (dz < nearest) {
            best = q;
            nearest = dz;
        }
    }
    if (all(best == p)) {
        info[p] = 0xffffffffu;
        return;
    }

    float t = hit[best].x;
    float4 c = dark ? 0 : light[best];
    // Bits 0..23 are the octahedral normal. On a reduced grid, 24..25
    // specify the actual site within the 2x2 cell. Bit 29 disqualifies
    // both a copied site and the invalid sentinel as potential donors.
    // Fit a local luminance plane in the footprint of the actual launch
    // sites. A plain mean displaces features as the sampling phase changes.
    bool target = ud[1].z <= 2 && all(reference == float2(1920,1088))
               && all(extent == (full ? uint2(1920,1088) : uint2(960,544)));
    [branch] if (target && layer != 0 && countbits(donors) >= 2 && !dark && z > 0 && isfinite(z) && isfinite(t) && t != 0) {
        int2 oct = int2(r & 4095u, (r >> 12) & 4095u);
        int2 site = int2((r >> 24) & 1u, (r >> 25) & 1u);
        // Compress HDR before averaging. For mixed sky and finite hits,
        // interpolate square-root radiance without fitting a gradient.
        float3 sum = 0, rootSum = 0;
        float sky = 0, solid = 0;
        float weight = 0;
        float2 center = 0, moment = 0;
        float3 tensor = 0;
        float lo = 1, hi = 0;
        uint count = 0;
        // Revisit only direct sites. At the quarter rate there are usually
        // two or four, with no second divergent 3x3 search.
        [loop] while (donors != 0) {
            int j = firstbitlow(donors);
            donors &= donors - 1;
            int2 step = int2(j/3-1,j%3-1);
            uint2 q = uint2(int2(p)+step);
            uint m = info[q];
            [branch] if ((m & 0xa0000000u) == 0x80000000u) {
                float d = depth[q].x;
                float tq = hit[q].x;
                if (!(d>0) || !isfinite(tq) || tq==0) continue;
                int2 diff = abs(int2(m & 4095u, (m >> 12) & 4095u) - oct);
                float quality = saturate(1-abs(z-d)*28/z) * saturate(1-max(diff.x,diff.y)/128.0);
                // Only mix across a reflected silhouette if its receiver is continuous.
                // Count the support independently of which hit won the depth test.
                bool miss = tq < 0 || tq >= 9999;
                if (quality < .18) continue;
                float2 pos = float2(step);
                if (!full) pos += .5*(int2((m >> 24) & 1u, (m >> 25) & 1u)-site);
                float w = quality / max(dot(pos,pos),.5);
                float3 src = light[q].rgb;
                if (!all(isfinite(src))) continue;
                rootSum += w * sqrt(max(src,0));
                sky   += miss ? w : 0;
                solid += miss ? 0 : w;
                float y = yOf(src);
                float l = y/(1+y);
                lo = min(lo,l);
                hi = max(hi,l);
                weight += w;
                center += w*pos;
                sum += src*(w/(1+y));
                moment += w*l*pos;
                tensor += w*float3(pos*pos,pos.x*pos.y);
                count++;
            }
        }
        if (count >= 2 && weight>.4 && all(isfinite(c.rgb))) {
            float inv = rcp(weight);
            float3 base = sum*inv;
            float mean = yOf(base);
            float2 mu = center*inv;
            float2 crossTerm = moment*inv - mu*mean;
            float3 cov = tensor*inv - float3(mu*mu,mu.x*mu.y);
            cov.xy += .08;
            float2 slope = float2(cov.y*crossTerm.x - cov.z*crossTerm.y,
                                  cov.x*crossTerm.y - cov.z*crossTerm.x)
                         / max(cov.x*cov.y - cov.z*cov.z,.0064);
            // Bound the estimate and retain the original at silhouettes,
            // isolated glints and strongly one-sided supports.
            float prediction = clamp(mean-dot(slope,mu),lo,hi);
            float confidence = saturate(1.35 - dot(mu,mu)) * saturate(1.40-2.6*(hi-lo));
            float y = yOf(c.rgb);
            confidence *= saturate(1.4 - abs(y/(1+y) - prediction)*3.5);
            float3 approx = base * (prediction / max(mean*(1-prediction),1e-6));
            if (mean < 1e-5 || prediction >= .9999) confidence = 0;
            float both = min(sky,solid) * inv;
            if (both > 0) {
                float3 root = rootSum * inv;
                float support = saturate(1.25 - dot(mu,mu)) * saturate(3.8 * both);
                // We have samples from both sides. Estimate fractional
                // coverage in perceptual space, protecting single sparks.
                float localY = yOf(root * root);
                float glint = saturate((y - localY*4) / max(y, 1));
                c.rgb = lerp(c.rgb,root*root,.92*support*(1-glint));
            } else {
                c.rgb = lerp(c.rgb,approx,confidence*.84);
            }
        }
    }
    light[p] = c;
    // Distance is a geometric attribute. Do not interpolate across hits.
    float4 details = hit[p];
    details.x = t;
    hit[p] = details;
}
