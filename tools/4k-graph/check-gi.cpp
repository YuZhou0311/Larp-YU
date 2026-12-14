// Synthetic D3D12 regression for the GI reprojection shader. Compare the two DXIL paths on the same device. No game
// assets required.
#include <d3d12.h>
#include <windows.h>

#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <wrl/client.h>

using namespace Microsoft::WRL;
using R = ComPtr<ID3D12Resource>;
using U = unsigned;
#define ok(x)                                                                                                          \
    do {                                                                                                               \
        HRESULT hres_ = (x);                                                                                           \
        if (FAILED(hres_)) {                                                                                           \
            std::cerr << "Failure line " << __LINE__ << " HRESULT " << std::hex << hres_ << std::endl;                 \
            exit(2);                                                                                                   \
        }                                                                                                              \
    } while (0)
ComPtr<ID3D12Device> dev;
ComPtr<ID3D12CommandQueue> queue;
ComPtr<ID3D12Fence> fence;
U seq = 0;

R resource(DXGI_FORMAT fmt, U w, U h, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES st, bool uav = false) {
    D3D12_RESOURCE_DESC desc = {};
    desc.Width = w;
    desc.Height = h;
    desc.MipLevels = 1;
    desc.DepthOrArraySize = 1;
    desc.SampleDesc.Count = 1;
    desc.Format = fmt;
    desc.Dimension = fmt ? D3D12_RESOURCE_DIMENSION_TEXTURE2D : D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Layout = fmt ? D3D12_TEXTURE_LAYOUT_UNKNOWN : D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (uav)
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    D3D12_HEAP_PROPERTIES p = {};
    p.Type = heap;
    p.CreationNodeMask = p.VisibleNodeMask = 1;
    R r;
    ok(dev->CreateCommittedResource(&p, D3D12_HEAP_FLAG_NONE, &desc, st, nullptr, IID_PPV_ARGS(&r)));
    return r;
}
constexpr U N = 128, M = 64, B = 4096, S = N * M * 16;
ComPtr<ID3D12RootSignature> root;
ComPtr<ID3D12PipelineState> pipeline(char *f) {
    std::ifstream in(f, std::ios::binary);
    std::vector<char> body((std::istreambuf_iterator<char>(in)), {});
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = root.Get();
    d.CS = {body.data(), body.size()};
    ComPtr<ID3D12PipelineState> v;
    ok(dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&v)));
    return v;
}
std::vector<U> run(ID3D12PipelineState *p, U cfg) {
    std::mt19937 rng(77293);
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> l;
    ok(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)));
    ok(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), p, IID_PPV_ARGS(&l)));
    ComPtr<ID3D12DescriptorHeap> heap;
    D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 64,
                                     D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    ok(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)));
    auto h = heap->GetCPUDescriptorHandleForHeapStart();
    U slot = 0, inc = dev->GetDescriptorHandleIncrementSize(hd.Type);
    std::vector<R> alive, outputs;
    std::array<U, 512> table = {}, shifts = {};
    auto upload = [&](void *x, U n) {
        R a = resource(DXGI_FORMAT_UNKNOWN, n, 1, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void *y;
        ok(a->Map(0, nullptr, &y));
        memcpy(y, x, n);
        a->Unmap(0, nullptr);
        alive.push_back(a);
        return a;
    };
    auto view = [&](U idx, std::vector<U> &arr) {
        auto buf = upload(arr.data(), arr.size() * 4);
        D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
        d.Format = DXGI_FORMAT_R32_TYPELESS;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = arr.size();
        d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        dev->CreateShaderResourceView(buf.Get(), &d, h);
        table[idx / 32] = slot++;
        h.ptr += inc;
    };
    auto bits = [](float f) {
        U u;
        memcpy(&u, &f, 4);
        return u;
    };
    auto f = bits(1.f);
    for (U t : {B + 896, B + 864, B, 736u, 1216u, 3840u, 3936u}) {
        std::vector<U> a(1024, 0);
        if (t == B + 896) {
            a[4] = bits(N);
            a[5] = bits(M);
            a[6] = bits(1.f / N);
            a[7] = bits(1.f / M);
            a[8] = !(cfg & 1);
            a[11] = (cfg >> 1) & 1;
            a[31] = bits(0.02f);
            a[33] = 16;
            a[34] = 14;
            a[35] = (cfg & 4) ? bits(0.1f) : 0;
            a[46] = bits(.33f);
            a[47] = bits(.15f);
            a[55] = (cfg & 8) ? f : 0;
            a[66] = bits(.03f);
            a[120 + 2] = f;
            a[128] = bits(N);
            a[129] = bits(M);
            a[130] = bits(.2f);
        }
        if (t == B) {
            a[2] = f;
            a[3] = bits(.5f);
            a[4] = f;
            a[8] = f;
            a[12] = f;
            a[19] = bits(.01f);
            a[20] = bits(.01f);
        }
        if (t == B + 864) {
            a[104] = f;
            a[109] = f;
            a[119] = f;
        }
        if (t == 736 || t == 1216) {
            a[0] = bits(.83f);
            a[1] = bits(1.2f);
        }
        if (t == 3840) {
            a[168] = (cfg >> 1) & 1;
            a[36] = bits(.6f);
        }
        if (t == 3936 && cfg & 16) {
            a[630] = 1;
            a[631] = 1;
        }
        view(t, a);
    }
    auto transit = [&](R a, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER b = {};
        b.Transition = {a.Get(), 0, before, after};
        l->ResourceBarrier(1, &b);
    };
    auto loc = [](R a, DXGI_FORMAT fmt, U offset = 0) {
        D3D12_TEXTURE_COPY_LOCATION c = {};
        c.pResource = a.Get();
        c.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        c.PlacedFootprint = {offset, {fmt, N, M, 1, N * 16}};
        return c;
    };

    for (U t : {2752u,   1792u,   1856u,   2080u,   2560u,   B + 32,  B + 64,  B + 96,  B + 128, B + 160, B + 192,
                B + 224, B + 256, B + 288, B + 320, B + 352, B + 384, B + 416, B + 448, B + 480, B + 512, B + 544,
                B + 576, B + 608, B + 640, B + 672, B + 704, B + 736, B + 768, B + 800, B + 832}) {
        bool out = t >= B + 512;
        bool integer = t == 1792 || t == 1856 || t == B + 192 || t == B + 256 || t == B + 320 || t == B + 384 ||
                       t == B + 544 || t == B + 608 || t == B + 832;
        DXGI_FORMAT fmt = integer ? DXGI_FORMAT_R32G32B32A32_UINT : DXGI_FORMAT_R32G32B32A32_FLOAT;
        R tex = resource(fmt, N, M, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, out);
        alive.push_back(tex);
        std::vector<U> pixels(S / 4, 0);
        if (!out)
            for (U i = 0; i < S / 4; i++) {
                U r = rng();
                pixels[i] = integer ? (r & 255) : bits((r % 8192) / 4096.f);
                if (t == 1792)
                    pixels[i] = (r % 6 == 0);
                if (t == 2752)
                    pixels[i] = r % 29 ? bits(.5f) : 0;
                if (t == B + 64 || t == B + 448)
                    pixels[i] = bits((r % 256) / 255.f);
                if (t == B + 128)
                    pixels[i] = (r & 255);
                if (t == B + 32)
                    pixels[i] = (r % 7 == 0 ? 0 : f);
                if (t == B + 224 && i % 4 == 1)
                    pixels[i] = r % 2 ? f : 0;
            }
        auto u = upload(pixels.data(), S);
        auto src = loc(u, fmt);
        D3D12_TEXTURE_COPY_LOCATION dst = {};
        dst.pResource = tex.Get();
        l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        transit(tex, D3D12_RESOURCE_STATE_COPY_DEST,
                out ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (out) {
            outputs.push_back(tex);
            dev->CreateUnorderedAccessView(tex.Get(), nullptr, nullptr, h);
        } else
            dev->CreateShaderResourceView(tex.Get(), nullptr, h);
        table[t / 32] = slot++;
        h.ptr += inc;
    }
    auto tb = upload(table.data(), sizeof(table)), sh = upload(shifts.data(), sizeof(shifts));
    ID3D12DescriptorHeap *hs[] = {heap.Get()};
    l->SetDescriptorHeaps(1, hs);
    l->SetComputeRootSignature(root.Get());
    U c[8] = {0, 0, 0, 0, 0, B, 0, 0};
    l->SetComputeRoot32BitConstants(0, 8, c, 0);
    l->SetComputeRootShaderResourceView(1, tb->GetGPUVirtualAddress());
    l->SetComputeRootShaderResourceView(2, sh->GetGPUVirtualAddress());
    l->Dispatch(N / 8, M / 4, 1);
    auto read =
        resource(DXGI_FORMAT_UNKNOWN, outputs.size() * S, 1, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    for (U i = 0; i < outputs.size(); i++) {
        auto a = outputs[i];
        transit(a, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION src = {};
        src.pResource = a.Get();
        auto dst = loc(read, a->GetDesc().Format, i * S);
        l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    ok(l->Close());
    ID3D12CommandList *cmds[] = {l.Get()};
    queue->ExecuteCommandLists(1, cmds);
    ok(queue->Signal(fence.Get(), ++seq));
    ok(fence->SetEventOnCompletion(seq, nullptr));
    ok(dev->GetDeviceRemovedReason());
    U *out;
    ok(read->Map(0, nullptr, (void **)&out));
    std::vector<U> result(out, out + outputs.size() * S / 4);
    read->Unmap(0, nullptr);
    return result;
}
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    ok(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    D3D12_COMMAND_QUEUE_DESC q = {};
    ok(dev->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
    ok(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    D3D12_ROOT_PARAMETER p[3] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[0].Constants = {0, 0, 8};
    for (int i = 1; i < 3; i++) {
        p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[i].Descriptor = {251u + (U)i, 1};
    }
    D3D12_STATIC_SAMPLER_DESC samp[2] = {};
    for (int i = 0; i < 2; i++) {
        auto &s = samp[i];
        s.ShaderRegister = i;
        s.Filter = i ? D3D12_FILTER_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_POINT;
        s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        s.MaxLOD = 1000;
        s.MaxAnisotropy = 1;
    }
    D3D12_ROOT_SIGNATURE_DESC d = {3, p, 2, samp, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED};
    ComPtr<ID3DBlob> blob, err;
    ok(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err));
    ok(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)));
    auto a = pipeline(argv[1]), b = pipeline(argv[2]);
    U diff = 0, words = 0, live = 0;
    for (U i = 0; i < 32; i++) {
        auto x = run(a.Get(), i), y = run(b.Get(), i);
        for (U j = 0; j < x.size(); j++) {
            live += (x[j] != 0);
            words++;
            if (x[j] != y[j]) {
                if (diff < 6)
                    std::cout << "cfg " << i << " output " << j / (S / 4) << " word " << j % (S / 4) << " " << x[j]
                              << " vs " << y[j] << "\n";
                diff++;
            }
        }
    }
    std::cout << words << " words, " << live << " nonzero, " << diff << " mismatches\n";
    return (diff || !live) ? 1 : 0;
}
