// ncx_cpu_exact_check.hpp - compares the exact mode of the CPU experts with this card, bit for bit. Used by the engine's startup (NCX_CPU_EXACT=1) and by
// ncx_cpu_expert_test --exact. The bits depend on the device library and may depend on the card, so they are compared instead of trusting a list of cards.
#pragma once
#include "ncx_cpu_expert.hpp"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <random>
#include <utility>
#include <vector>

namespace ncx {

// out[i] = the device's activation of the float with the bits first_bits + i; false on a device error (no VRAM)
inline bool read_device_activation(uint32_t first_bits, float* out, size_t n, cudaStream_t st) {
    constexpr size_t STEP = (size_t)4 << 20;
    float* d = nullptr;
    bool ok = cudaMalloc(&d, STEP * sizeof(float)) == cudaSuccess;
    for (size_t o = 0; ok && o < n; o += STEP) {
        const size_t m = std::min(STEP, n - o);
        launch_act_table(d, first_bits + (uint32_t)o, (int)m, st);
        ok = cudaMemcpyAsync(out + o, d, m * sizeof(float), cudaMemcpyDeviceToHost, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (d) (void)cudaFree(d);
    if (!ok) (void)cudaGetLastError();
    return ok;
}

// Below the table the CPU evaluates a polynomial. All floats from 2^-9 are compared (smaller ones: tanh(x) = x), because the int8 rounding hides most
// differences of the last bit in the experts' outputs.
inline bool exact_activation_matches(const NcxCpuExpertPool& pool, cudaStream_t st) {
    constexpr uint32_t STEP = 4u << 20;
    std::vector<float> gpu(STEP), cpu(STEP);
    const uint32_t end = NcxCpuExpertPool::exact_table_first();
    for (uint32_t b0 = 0x3B000000u; b0 < end; b0 += STEP) {
        const uint32_t n = std::min(STEP, end - b0);
        if (!read_device_activation(b0, gpu.data(), n, st)) return false;
        for (uint32_t i = 0; i < n; ++i) { const uint32_t u = b0 + i; std::memcpy(&cpu[i], &u, 4); }
        pool.exact_activation(cpu.data(), (int)n);
        if (std::memcmp(gpu.data(), cpu.data(), n * sizeof(float)) != 0) return false;
    }
    return true;
}

struct ExactCount { size_t floats = 0, differ = 0; };

// Real experts of the pack on both sides, 8 tokens x 10 experts per step, in windows that overlap by half; every expert of a window meets every token.
// Returns the counts per codec pair; empty: fewer than 10 experts, a read error or a device error.
inline std::map<std::pair<int, int>, ExactCount> compare_exact_experts(const Pack& pack, const std::vector<const Expert*>& ex, NcxCpuExpertPool& pool, cudaStream_t st) {
    constexpr int LAT = 768, TK = 8, K = 10, P = TK * K;
    std::map<std::pair<int, int>, ExactCount> res;
    const int n = (int)ex.size();
    if (n < K) return res;
    std::vector<size_t> at;
    size_t total = 0;
    for (const Expert* x : ex) { at.push_back(total); total += (x->bytes + 255) & ~255ull; }
    std::vector<uint8_t> ram(total + 64);
    for (int k = 0; k < n; ++k) if (!pack.pread_all(ram.data() + at[(size_t)k], ex[(size_t)k]->off, ex[(size_t)k]->bytes)) return res;

    // token sizes from "all below the activation table" to "clamped", cut to bf16 like the latents; one token has a zero block
    const float amp[TK] = {0.05f, 0.3f, 1.f, 1.f, 3.f, 8.f, 20.f, 60.f};
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    std::vector<uint16_t> zb((size_t)TK * LAT);
    std::vector<float> zf(zb.size()), yg((size_t)P * LAT), yc(yg.size());
    for (size_t i = 0; i < zf.size(); ++i) {
        const float v = (i / LAT == 3 && i % LAT < 128) ? 0.f : amp[i / LAT] * nd(rng);
        uint32_t u;
        std::memcpy(&u, &v, 4);
        zb[i] = (uint16_t)(u >> 16);
        u &= 0xFFFF0000u;
        std::memcpy(&zf[i], &u, 4);
    }

    size_t vram = 0;  // one allocation, cut into 256-byte aligned parts
    auto part = [&vram](size_t bytes) { const size_t o = vram; vram += (bytes + 255) & ~255ull; return o; };
    const size_t y_bytes = yg.size() * sizeof(float), n_h = (size_t)P * 4096;
    const size_t o_slab = part(total), o_tab = part((size_t)n * sizeof(ExpDesc)), o_ids = part(P * sizeof(int)), o_pairs = part(P * sizeof(int));
    const size_t o_z = part(zb.size() * 2), o_e8p = part(2048), o_y = part(y_bytes);
    const size_t o_aq = part(n_h * 2), o_as = part((size_t)P * 32 * sizeof(float)), o_h = part(n_h * sizeof(float)), o_a = part(n_h * sizeof(float));
    uint8_t* d = nullptr;
    if (cudaMalloc(&d, vram) != cudaSuccess) { (void)cudaGetLastError(); return res; }
    std::vector<ExpDesc> tab;
    for (int k = 0; k < n; ++k) {
        const Expert& x = *ex[(size_t)k];
        uint16_t fl = x.flags;
        if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
        tab.push_back({d + o_slab + at[(size_t)k], x.w2off, x.c1, x.c2, fl});
    }
    std::vector<int> ids((size_t)P), pairs((size_t)P);
    for (int p = 0; p < P; ++p) pairs[(size_t)p] = p;
    bool ok = true;
    auto put = [&](size_t o, const void* src, size_t bytes) { ok = ok && cudaMemcpy(d + o, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess; };
    put(o_slab, ram.data(), total);
    put(o_tab, tab.data(), tab.size() * sizeof(ExpDesc));
    put(o_pairs, pairs.data(), pairs.size() * sizeof(int));
    put(o_z, zb.data(), zb.size() * 2);
    put(o_e8p, pack.e8p, 2048);
    ExpertScratch sc;
    sc.y = (float*)(d + o_y);
    sc.aq = (int8_t*)(d + o_aq);
    sc.as = (float*)(d + o_as);
    sc.h = (float*)(d + o_h);
    sc.a = (float*)(d + o_a);

    const int saved = g_expert_i8;
    g_expert_i8 = 1;
    set_expert_rows(TK);
    for (int e0 = 0, last = n - K; ok; e0 = std::min(e0 + K / 2, last)) {
        std::vector<NcxCpuExpertJob> jobs;
        for (int p = 0; p < P; ++p) {
            const int t = p / K, k = e0 + (p % K + t) % K;
            const ExpDesc& e = tab[(size_t)k];
            ids[(size_t)p] = k;
            jobs.push_back({ram.data() + at[(size_t)k], (uint32_t)e.w2off, (uint8_t)e.c1, (uint8_t)e.c2, (uint16_t)e.flags, zf.data() + (size_t)t * LAT, nullptr,
                            yc.data() + (size_t)p * LAT});
        }
        pool.run(jobs.data(), P);
        put(o_ids, ids.data(), ids.size() * sizeof(int));
        for (const int* d_pairs : {(const int*)(d + o_pairs), (const int*)nullptr}) {  // a step with misses / all experts in VRAM
            launch_expert_prep((const __nv_bfloat16*)(d + o_z), TK, sc, st);
            launch_expert_pairs((const ExpDesc*)(d + o_tab), (const int*)(d + o_ids), d_pairs, P, K, 16.0f, d + o_e8p, sc, st);
            ok = ok && cudaMemcpyAsync(yg.data(), sc.y, y_bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
            for (size_t i = 0; ok && i < yg.size(); ++i) {
                ExactCount& c = res[{jobs[i / LAT].c1, jobs[i / LAT].c2}];
                ++c.floats;
                c.differ += std::memcmp(&yg[i], &yc[i], 4) != 0;
            }
        }
        if (e0 == last) break;
    }
    g_expert_i8 = saved;
    (void)cudaFree(d);
    if (!ok) { (void)cudaGetLastError(); res.clear(); }
    return res;
}

}  // namespace ncx
