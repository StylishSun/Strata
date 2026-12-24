// ncx_cpu_exact_test.cpp - are the CPU experts of the exact mode bit for bit the GPU's int8 decode kernels? Real slabs of a .strata pack.
//   ncx_cpu_exact_test <pack.strata> [experts per codec pair = 40] [threads = 8]
#include "ncx_cpu_expert.hpp"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "GPU error %s line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    constexpr int L = 768, TK = 8;
    const int per = argc > 2 ? std::atoi(argv[2]) : 40, thr = argc > 3 ? std::atoi(argv[3]) : 8;
    ncx::Pack pk;
    std::string err;
    if (argc < 2 || !pk.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    std::mt19937_64 rng(5);
    std::map<std::pair<int, int>, std::vector<size_t>> by;
    for (size_t i = 0; i < pk.experts.size(); ++i) if (pk.experts[i].bytes) by[{pk.experts[i].c1, pk.experts[i].c2}].push_back(i);
    std::vector<size_t> ids;
    size_t total = 0;
    for (auto& kv : by) {
        std::printf("codec pair %d/%d: %zu experts\n", kv.first.first, kv.first.second, kv.second.size());
        std::shuffle(kv.second.begin(), kv.second.end(), rng);
        for (int k = 0; k < per && k < (int)kv.second.size(); ++k) { ids.push_back(kv.second[(size_t)k]); total += (pk.experts[ids.back()].bytes + 255) & ~255ull; }
    }
    if (ids.size() > 512) ids.resize(512);
    std::vector<uint8_t> ram(total + 64);
    uint8_t* d_slab = nullptr;
    CK(cudaMalloc(&d_slab, total));
    std::vector<ncx::ExpDesc> tab(512, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
    std::vector<const uint8_t*> slab;
    size_t o = 0;
    for (size_t k = 0; k < ids.size(); ++k) {
        const ncx::Expert& x = pk.experts[ids[k]];
        if (!pk.pread_all(ram.data() + o, x.off, x.bytes)) return 1;
        uint16_t fl = x.flags;
        if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
        tab[k] = {d_slab + o, x.w2off, x.c1, x.c2, fl};
        slab.push_back(ram.data() + o);
        o += (x.bytes + 255) & ~255ull;
    }
    CK(cudaMemcpy(d_slab, ram.data(), total, cudaMemcpyHostToDevice));
    // token latents: gaussians of several sizes (the last ones drive the activation past h = 10), rounded to bf16; one row has a zero block
    std::vector<uint16_t> zb((size_t)TK * L);
    std::vector<float> zf((size_t)TK * L);
    std::normal_distribution<float> nd;
    const float amp[TK] = {0.05f, 0.3f, 1.f, 1.f, 3.f, 8.f, 20.f, 60.f};
    for (int t = 0; t < TK; ++t) for (int i = 0; i < L; ++i) {
        const float v = (t == 3 && i < 128) ? 0.f : amp[t] * nd(rng);
        uint32_t u; std::memcpy(&u, &v, 4);
        zb[(size_t)t * L + i] = (uint16_t)(u >> 16);
        u &= 0xFFFF0000u; std::memcpy(&zf[(size_t)t * L + i], &u, 4);
    }
    const int P = TK * 10;
    ncx::ExpDesc* d_tab; int* d_ids; __nv_bfloat16* d_z; uint8_t* d_e8p; float* d_act;
    ncx::ExpertScratch sc;
    CK(cudaMalloc(&d_tab, 512 * sizeof(ncx::ExpDesc))); CK(cudaMalloc(&d_ids, P * 4)); CK(cudaMalloc(&d_z, zb.size() * 2)); CK(cudaMalloc(&d_e8p, 2048));
    CK(cudaMalloc(&sc.y, (size_t)P * L * 4)); CK(cudaMalloc(&sc.aq, (size_t)P * 8192)); CK(cudaMalloc(&sc.as, (size_t)P * 32 * 4)); CK(cudaMalloc(&sc.h, (size_t)P * 4096 * 4)); CK(cudaMalloc(&sc.a, (size_t)P * 4096 * 4));
    CK(cudaMemcpy(d_tab, tab.data(), 512 * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_z, zb.data(), zb.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_e8p, pk.e8p, 2048, cudaMemcpyHostToDevice));
    std::vector<float> act(ncx::NcxCpuExpertPool::exact_table_size());
    CK(cudaMalloc(&d_act, act.size() * 4));
    ncx::launch_act_table(d_act, ncx::NcxCpuExpertPool::exact_table_first(), (int)act.size(), 0);
    CK(cudaMemcpy(act.data(), d_act, act.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(d_act);
    ncx::g_expert_i8 = 1;
    ncx::NcxCpuExpertPool pool(thr, pk.e8p), fl(thr, pk.e8p), q8(thr, pk.e8p);
    if (!pool.set_exact(act)) { std::fprintf(stderr, "exact mode not available\n"); return 1; }
    const bool have_q = q8.set_int8(true);  // NCX_CPU_INT8=1, one scale per 64 values: for comparison
    std::map<std::pair<int, int>, std::array<long, 3>> res;  // floats, different, experts
    double tx = 0, tf = 0, num = 0, den = 0, numq = 0;
    size_t bytes = 0; long runs = 0;
    std::vector<int> pid((size_t)P);
    std::vector<float> yg((size_t)P * L), yc((size_t)P * L), yf((size_t)P * L);
    for (size_t e0 = 0; e0 + 10 <= ids.size(); e0 += 5) {  // each expert appears with every token, and twice (two windows)
        for (int t = 0; t < TK; ++t) for (int k = 0; k < 10; ++k) pid[(size_t)t * 10 + k] = (int)e0 + (k + t) % 10;
        CK(cudaMemcpy(d_ids, pid.data(), P * 4, cudaMemcpyHostToDevice));
        ncx::set_expert_rows(TK);
        ncx::launch_expert_prep(d_z, TK, sc, 0);
        ncx::launch_expert_pairs(d_tab, d_ids, nullptr, P, 10, 16.0f, d_e8p, sc, 0);
        CK(cudaMemcpy(yg.data(), sc.y, yg.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<ncx::NcxCpuExpertJob> jobs;
        for (int p = 0; p < P; ++p) {
            const int k = pid[(size_t)p];
            const ncx::ExpDesc& d = tab[(size_t)k];
            jobs.push_back({slab[(size_t)k], (uint32_t)d.w2off, (uint8_t)d.c1, (uint8_t)d.c2, (uint16_t)d.flags, zf.data() + (size_t)(p / 10) * L, nullptr, yc.data() + (size_t)p * L});
        }
        pool.run(jobs.data(), P);
        for (int p = 0; p < P; ++p) {
            auto& r = res[{jobs[(size_t)p].c1, jobs[(size_t)p].c2}];
            r[0] += L; ++r[2];
            for (int i = 0; i < L; ++i) if (std::memcmp(&yg[(size_t)p * L + i], &yc[(size_t)p * L + i], 4)) ++r[1];
        }
        // decode-like timing: 4 experts, one token each (memory cold: another window's experts every time)
        for (int k = 0; k < 4; ++k) bytes += pk.experts[ids[e0 + (size_t)k]].bytes;
        std::vector<ncx::NcxCpuExpertJob> j4;
        for (int k = 0; k < 4; ++k) { ncx::NcxCpuExpertJob j = jobs[20]; const ncx::ExpDesc& d = tab[e0 + (size_t)k]; j.slab = slab[e0 + (size_t)k]; j.w2off = d.w2off; j.c1 = (uint8_t)d.c1; j.c2 = (uint8_t)d.c2; j.flags = d.flags; j.y = yf.data() + k * L; j4.push_back(j); }
        for (int w = 0; w < 2; ++w) {
            ncx::NcxCpuExpertPool& pl = w ? fl : pool;
            double best = 1e9;
            for (int it = 0; it < 5; ++it) { const double a = now_s(); pl.run(j4.data(), 4); best = std::min(best, now_s() - a); }
            (w ? tf : tx) += best;
        }
        ++runs;
        std::vector<ncx::NcxCpuExpertJob> jf = jobs;
        for (int p = 0; p < P; ++p) jf[(size_t)p].y = yf.data() + (size_t)p * L;
        fl.run(jf.data(), P);
        std::vector<float> yq(yf.size());
        for (int p = 0; p < P; ++p) jf[(size_t)p].y = yq.data() + (size_t)p * L;
        q8.run(jf.data(), P);
        for (size_t i = 0; i < yq.size() / 2; ++i) numq += (double)(yq[i] - yg[i]) * (yq[i] - yg[i]);
        for (size_t i = 0; i < yf.size() / 2; ++i) { num += (double)(yf[i] - yg[i]) * (yf[i] - yg[i]); den += (double)yg[i] * yg[i]; }
    }
    long bad = 0;
    for (auto& kv : res) { std::printf("codecs %d/%d: %ld pairs, %ld of %ld floats differ from the GPU\n", kv.first.first, kv.first.second, kv.second[2], kv.second[1], kv.second[0]); bad += kv.second[1]; }
    std::printf("float CPU path against the GPU (tokens 0..3): relative difference %.3g; %s: %.3g\n", std::sqrt(num / den), have_q ? q8.isa() : "no int8 path", std::sqrt(numq / den));
    std::printf("4 experts, %d threads (%.2f MiB): exact %.0f us, float (%s) %.0f us\n", thr, bytes / 1048576.0 / runs, 1e6 * tx / runs, fl.isa(), 1e6 * tf / runs);
    // memory-cold: windows of 4 / 8 experts walking over the whole set (far larger than the L3), one token each
    for (int nj : {1, 4, 8}) for (int w = 0; w < 3; ++w) {
        ncx::NcxCpuExpertPool& pl = w == 2 ? q8 : w ? fl : pool;
        double best = 1e9; size_t by = 0;
        for (int it = 0; it < 4; ++it) {
            double t = 0; by = 0; int c = 0;
            for (size_t e0 = 0; e0 + (size_t)nj <= ids.size(); e0 += (size_t)nj, ++c) {
                std::vector<ncx::NcxCpuExpertJob> j;
                for (int k = 0; k < nj; ++k) { const ncx::ExpDesc& d = tab[e0 + (size_t)k]; j.push_back({slab[e0 + (size_t)k], (uint32_t)d.w2off, (uint8_t)d.c1, (uint8_t)d.c2, (uint16_t)d.flags, zf.data() + 2 * L, nullptr, yf.data() + k * L}); by += pk.experts[ids[e0 + (size_t)k]].bytes; }
                const double a = now_s(); pl.run(j.data(), nj); t += now_s() - a;
            }
            best = std::min(best, t / c);
            if (it == 3) std::printf("cold, %d experts per run, %d threads: %s %.0f us (%.1f GB/s)\n", nj, thr, w == 2 ? "int8/64" : w ? "float" : "exact", 1e6 * best, (double)by / c / best / 1e9);
        }
    }
    std::printf("RESULT: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
