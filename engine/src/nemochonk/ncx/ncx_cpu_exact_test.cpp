// ncx_cpu_exact_test.cpp - are the CPU experts of the exact mode bit for bit the GPU's int8 decode kernels? Real slabs of a .strata pack.
//   ncx_cpu_exact_test <pack.strata> [experts per codec pair = 40] [threads = 8]
#include "ncx_cpu_expert.hpp"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "GPU error %s line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

template <class T>
static T* dev(size_t n, const T* src = nullptr) {  // device array of n values, filled from src
    T* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(T)));
    if (src) CK(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char** argv) {
    constexpr int L = 768, TK = 8, K = 10, P = TK * K;  // latent size, tokens, experts per token
    const int per = argc > 2 ? std::atoi(argv[2]) : 40, thr = argc > 3 ? std::atoi(argv[3]) : 8;
    ncx::Pack pk;
    std::string err;
    if (argc < 2 || !pk.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }

    // up to `per` random experts of every codec pair
    std::mt19937_64 rng(5);
    std::map<std::pair<int, int>, std::vector<const ncx::Expert*>> by;
    for (const ncx::Expert& x : pk.experts) if (x.bytes) by[{x.c1, x.c2}].push_back(&x);
    std::vector<const ncx::Expert*> ex;
    size_t total = 0;
    for (auto& [codecs, v] : by) {
        std::printf("codec pair %d/%d: %zu experts\n", codecs.first, codecs.second, v.size());
        if (!ncx::NcxCpuExpertPool::exact_codec(codecs.first) || !ncx::NcxCpuExpertPool::exact_codec(codecs.second)) { std::fprintf(stderr, "no exact kernel for this format\n"); return 1; }
        std::shuffle(v.begin(), v.end(), rng);
        for (int k = 0; k < per && k < (int)v.size(); ++k) { ex.push_back(v[(size_t)k]); total += (v[(size_t)k]->bytes + 255) & ~255ull; }
    }
    const int n = (int)ex.size();
    if (n < K) { std::fprintf(stderr, "%d experts, at least %d needed\n", n, K); return 1; }

    std::vector<uint8_t> ram(total + 64);
    uint8_t* d_slab = dev<uint8_t>(total);
    std::vector<ncx::ExpDesc> tab;
    std::vector<const uint8_t*> slab;
    size_t at = 0;
    for (const ncx::Expert* x : ex) {
        if (!pk.pread_all(ram.data() + at, x->off, x->bytes)) { std::fprintf(stderr, "read error\n"); return 1; }
        uint16_t fl = x->flags;
        if (x->c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
        if (x->c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
        tab.push_back({d_slab + at, x->w2off, x->c1, x->c2, fl});
        slab.push_back(ram.data() + at);
        at += (x->bytes + 255) & ~255ull;
    }
    CK(cudaMemcpy(d_slab, ram.data(), total, cudaMemcpyHostToDevice));

    // token latents: gaussians of several sizes (the last ones drive the activation past h = 10), rounded to bf16; one row has a zero block
    std::vector<uint16_t> zb((size_t)TK * L);
    std::vector<float> zf((size_t)TK * L);
    std::normal_distribution<float> nd;
    const float amp[TK] = {0.05f, 0.3f, 1.f, 1.f, 3.f, 8.f, 20.f, 60.f};
    for (int t = 0; t < TK; ++t) for (int i = 0; i < L; ++i) {
        const float v = (t == 3 && i < 128) ? 0.f : amp[t] * nd(rng);
        uint32_t u;
        std::memcpy(&u, &v, 4);
        zb[(size_t)t * L + i] = (uint16_t)(u >> 16);
        u &= 0xFFFF0000u;
        std::memcpy(&zf[(size_t)t * L + i], &u, 4);
    }

    const ncx::ExpDesc* d_tab = dev(tab.size(), tab.data());
    const uint16_t* d_z = dev(zb.size(), zb.data());
    const uint8_t* d_e8p = dev<uint8_t>(2048, pk.e8p);
    int* d_ids = dev<int>(P);
    ncx::ExpertScratch sc;
    sc.y = dev<float>((size_t)P * L);
    sc.aq = dev<int8_t>((size_t)P * 8192);
    sc.as = dev<float>((size_t)P * 32);
    sc.h = dev<float>((size_t)P * 4096);
    sc.a = dev<float>((size_t)P * 4096);

    std::vector<float> act(ncx::NcxCpuExpertPool::exact_table_size());
    float* d_act = dev<float>(act.size());
    ncx::launch_act_table(d_act, ncx::NcxCpuExpertPool::exact_table_first(), (int)act.size(), 0);
    CK(cudaMemcpy(act.data(), d_act, act.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaFree(d_act));
    ncx::g_expert_i8 = 1;
    ncx::NcxCpuExpertPool pool(thr, pk.e8p);
    if (!pool.set_exact(std::move(act))) { std::fprintf(stderr, "exact mode not available\n"); return 1; }

    struct Count { long pairs = 0, differ = 0; };
    std::map<std::pair<int, int>, Count> res;
    std::vector<int> ids((size_t)P);
    std::vector<float> yg((size_t)P * L), yc((size_t)P * L);
    // windows of K experts, half overlapping (the last one ends at the last expert); every expert of a window meets every token
    for (int e0 = 0, last = n - K;; e0 = std::min(e0 + K / 2, last)) {
        std::vector<ncx::NcxCpuExpertJob> jobs;
        for (int p = 0; p < P; ++p) {
            const int t = p / K, k = e0 + (p % K + t) % K;
            const ncx::ExpDesc& d = tab[(size_t)k];
            ids[(size_t)p] = k;
            jobs.push_back({slab[(size_t)k], (uint32_t)d.w2off, (uint8_t)d.c1, (uint8_t)d.c2, (uint16_t)d.flags, zf.data() + (size_t)t * L, nullptr, yc.data() + (size_t)p * L});
        }
        CK(cudaMemcpy(d_ids, ids.data(), P * sizeof(int), cudaMemcpyHostToDevice));
        ncx::set_expert_rows(TK);
        ncx::launch_expert_prep((const __nv_bfloat16*)d_z, TK, sc, 0);
        ncx::launch_expert_pairs(d_tab, d_ids, nullptr, P, K, 16.0f, d_e8p, sc, 0);
        CK(cudaMemcpy(yg.data(), sc.y, yg.size() * 4, cudaMemcpyDeviceToHost));
        pool.run(jobs.data(), P);
        for (int p = 0; p < P; ++p) {
            Count& r = res[{jobs[(size_t)p].c1, jobs[(size_t)p].c2}];
            ++r.pairs;
            for (size_t i = (size_t)p * L; i < (size_t)(p + 1) * L; ++i) r.differ += std::memcmp(&yg[i], &yc[i], 4) != 0;
        }
        if (e0 == last) break;
    }
    long bad = 0;
    for (const auto& [codecs, r] : res) {
        std::printf("codecs %d/%d: %ld pairs, %ld of %ld floats differ from the GPU\n", codecs.first, codecs.second, r.pairs, r.differ, r.pairs * L);
        bad += r.differ;
    }
    std::printf("RESULT: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
