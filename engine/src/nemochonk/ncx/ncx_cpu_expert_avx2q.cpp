// ncx_cpu_expert_avx2q.cpp - optional int8-activation row kernels for AVX2 / AVX-VNNI CPUs (no AVX-512), runtime-selected.
// Compiled with AVX2 only; the AVX-VNNI copy (VEX vpdpbusd, bit-identical sums) is compiled under its own
// target("avxvnni") attribute and reached only after a runtime CPUID check.
//   S2_E8P: 8 group indices -> 8 u64 table rows (magnitudes 0..4, unsigned); sign applied to activation bytes
//   S3_K:   16 low bytes -> four 2-bit planes, 64 high bits as nibbles -> q in 0..7 (bias 3.5), AVX2 S3 act order
//   MXFP4:  pshufb with 2x E2M1 int8 LUT, even/odd halves, skips all-zero 32-element blocks (ReLU^2 sparsity in W2)
// The exact mode (rows_dot_exact_avx2) uses the same weight decode and integer dots, but one activation scale per 128 values and the GPU's order of sums.
#include "ncx_cpu_expert_impl.hpp"

#include <bit>
#include <immintrin.h>

namespace ncx::cpux {

namespace {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float sb_eff(const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

// ---- weight decode of 64 values (E8P, S3) / 32 values (MXFP4), shared by the int8 and the exact kernels ----
// magnitudes and sign masks (0 / -1), element order
inline void e8p_dec(const Tables& T, const uint8_t* q, __m256i& mA, __m256i& mB, __m256i& sA, __m256i& sB) {
    const uint64_t* t64 = reinterpret_cast<const uint64_t*>(T.e8p_raw);
    const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    // sign byte of group g sits at byte 2g+1 of the 16 pair bytes; spread it over the 8 bytes of that group
    const __m256i shA = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3,
                                         5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i shB = _mm256_setr_epi8(9, 9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11,
                                         13, 13, 13, 13, 13, 13, 13, 13, 15, 15, 15, 15, 15, 15, 15, 15);
    uint64_t w0, w1;
    std::memcpy(&w0, q, 8);
    std::memcpy(&w1, q + 8, 8);
    mA = _mm256_setr_epi64x((long long)t64[w0 & 0xFF], (long long)t64[(w0 >> 16) & 0xFF],
                            (long long)t64[(w0 >> 32) & 0xFF], (long long)t64[(w0 >> 48) & 0xFF]);
    mB = _mm256_setr_epi64x((long long)t64[w1 & 0xFF], (long long)t64[(w1 >> 16) & 0xFF],
                            (long long)t64[(w1 >> 32) & 0xFF], (long long)t64[(w1 >> 48) & 0xFF]);
    const __m256i p = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)q));
    sA = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shA), bits), bits);
    sB = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shB), bits), bits);
}

// q in 0..7, in the order of QAct::qs3 (s3_perm_elem_avx2)
inline void s3_dec(const uint8_t* sb, int j, __m256i& qA, __m256i& qB) {
    const __m128i m3 = _mm_set1_epi8(3), m4 = _mm_set1_epi8(4), m15 = _mm_set1_epi8(15);
    const __m128i L = _mm_loadu_si128((const __m128i*)(sb + 6 + 16 * j));
    const __m128i H = _mm_loadl_epi64((const __m128i*)(sb + 70 + 8 * j));
    const __m128i N = _mm_unpacklo_epi8(_mm_and_si128(H, m15), _mm_and_si128(_mm_srli_epi16(H, 4), m15));
    const __m128i q0 = _mm_or_si128(_mm_and_si128(L, m3), _mm_and_si128(_mm_slli_epi16(N, 2), m4));
    const __m128i q1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 2), m3), _mm_and_si128(_mm_slli_epi16(N, 1), m4));
    const __m128i q2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 4), m3), _mm_and_si128(N, m4));
    const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 6), m3), _mm_and_si128(_mm_srli_epi16(N, 1), m4));
    qA = _mm256_set_m128i(q1, q0);
    qB = _mm256_set_m128i(q3, q2);
}

// signed 2x E2M1 values, in the order of QAct::qmx (16 even elements, 16 odd ones)
inline __m256i mx_dec(const uint8_t* p) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m128i raw = _mm_loadu_si128((const __m128i*)p);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m15));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m15));
    return _mm256_set_m128i(hi, lo);
}

namespace plain {
#define NCX_Q_VNNI 0
#define NCX_Q_FN
#include "ncx_cpu_expert_avx2q_rows.inc"
#undef NCX_Q_VNNI
#undef NCX_Q_FN
}  // namespace plain

#if defined(NCX_CPUX_HAVE_AVXVNNI)
namespace vnni {
#define NCX_Q_VNNI 1
#if defined(__GNUC__) || defined(__clang__)
#define NCX_Q_FN __attribute__((target("avxvnni")))
#else
#define NCX_Q_FN
#endif
#include "ncx_cpu_expert_avx2q_rows.inc"
#undef NCX_Q_VNNI
#undef NCX_Q_FN
}  // namespace vnni
#endif

}  // namespace

void rows_dot_q_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     const QAct& q, float* out) {
    plain::rows_dot_q_impl(T, code, base, rows, K, r0, nrows, x, q, out);
}

#if defined(NCX_CPUX_HAVE_AVXVNNI)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
void rows_dot_q_avxvnni(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                        const float* x, const QAct& q, float* out) {
    vnni::rows_dot_q_impl(T, code, base, rows, K, r0, nrows, x, q, out);
}
#endif

// ---- exact mode: the same bits as the GPU's int8 decode kernels (sm86q::k_w1q<false> / k_w2q<.., false> in ncx_sm86_experts.cuh) ----
// What has to match: one int8 scale per 128 activations, an exact integer dot of 8 consecutive weights per "lane", per lane the fma chain over the
// 256-weight superblocks in order, then the reduction of the 32 lanes in the order 16, 8, 4, 2, 1. There is no a * b + c outside the fma intrinsics,
// so the result does not depend on the compiler's -ffp-contract setting.
namespace {

struct Ftz {  // the device kernels flush denormals
    unsigned old = _mm_getcsr();
    Ftz() { _mm_setcsr(old | 0x8040u); }
    ~Ftz() { _mm_setcsr(old); }
    Ftz(const Ftz&) = delete;
    Ftz& operator=(const Ftz&) = delete;
};

template <int C, int M>
void rows_exact(const Tables& T, const uint8_t* base, int rows, int K, int r0, int nrows, const QAct* q, float* const* outs) {
    const __m256i zero = _mm256_setzero_si256();
    const int nsb = K >> 8;
    const size_t sbb = C == DC_MX ? 128 : (size_t)sb_bytes(C);  // MXFP4: 256 x 4 bits, the scales follow the rows
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + (size_t)(r0 + i) * (size_t)nsb * sbb;
        const uint8_t* mxs = base + (size_t)rows * (size_t)(K >> 1) + (size_t)(r0 + i) * (size_t)(K >> 5);
        __m256 acc[M][4];
        for (int m = 0; m < M; ++m) for (int j = 0; j < 4; ++j) acc[m][j] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            const uint8_t* sb = rowp + (size_t)s * sbb;
            _mm_prefetch((const char*)(sb + 1024), _MM_HINT_T0);
            _mm_prefetch((const char*)(sb + 1088), _MM_HINT_T0);
            for (int j = 0; j < 4; ++j) {
                const int sub = 4 * s + j;
                __m256i mA, mB, sA, sB;  // magnitudes; values with the sign of the weight (0 where the weight is 0), for vpsignb
                __m256 sc;
                if constexpr (C == DC_E8P) {
                    e8p_dec(T, sb + 6 + 16 * j, mA, mB, sA, sB);
                    sA = _mm256_or_si256(sA, _mm256_set1_epi8(1));
                    sB = _mm256_or_si256(sB, _mm256_set1_epi8(1));
                    sc = _mm256_set1_ps(sb_eff(sb, j));
                } else {
                    if constexpr (C == DC_S3) {  // 2q - 7, half the scale
                        s3_dec(sb, j, sA, sB);
                        sA = _mm256_sub_epi8(_mm256_add_epi8(sA, sA), _mm256_set1_epi8(7));
                        sB = _mm256_sub_epi8(_mm256_add_epi8(sB, sB), _mm256_set1_epi8(7));
                        sc = _mm256_set1_ps(0.5f * sb_eff(sb, j));
                    } else {
                        sA = mx_dec(sb + 32 * j);
                        sB = mx_dec(sb + 32 * j + 16);
                        sc = _mm256_set_m128(_mm_set1_ps(T.mx_half[mxs[2 * sub + 1]]), _mm_set1_ps(T.mx_half[mxs[2 * sub]]));
                    }
                    mA = _mm256_abs_epi8(sA);
                    mB = _mm256_abs_epi8(sB);
                }
                for (int m = 0; m < M; ++m) {
                    const int8_t* x = (C == DC_E8P ? q[m].qn : C == DC_S3 ? q[m].qs3 : q[m].qmx) + 64 * sub;
                    const __m256i xA = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)x), sA);
                    const __m256i xB = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(x + 32)), sB);
                    __m256i lanes;  // 8 sums of 8 consecutive elements
                    if constexpr (C == DC_S3) {  // int16 pair a of every 16 bytes belongs to lane a; at most 4 * 2 * 7 * 127
                        const __m256i w = _mm256_add_epi16(_mm256_maddubs_epi16(mA, xA), _mm256_maddubs_epi16(mB, xB));
                        lanes = _mm256_cvtepi16_epi32(_mm_add_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1)));
                    } else {
                        const __m256i a = plain::q_dpbusd(zero, mA, xA), b = plain::q_dpbusd(zero, mB, xB);
                        if constexpr (C == DC_E8P) lanes = _mm256_permute4x64_epi64(_mm256_hadd_epi32(a, b), 0xD8);
                        else lanes = _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));  // even + odd elements
                    }
                    acc[m][j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(lanes), sc), _mm256_set1_ps(q[m].d[sub]), acc[m][j]);
                }
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8(_mm256_add_ps(_mm256_add_ps(acc[m][0], acc[m][2]), _mm256_add_ps(acc[m][1], acc[m][3])));
    }
}

template <int C>
void rows_exact_m(const Tables& T, const uint8_t* base, int rows, int K, int r0, int nrows, const QAct* q, int M, float* const* outs) {
    for (; M >= 4; q += 4, outs += 4, M -= 4) rows_exact<C, 4>(T, base, rows, K, r0, nrows, q, outs);
    if (M == 3) rows_exact<C, 3>(T, base, rows, K, r0, nrows, q, outs);
    else if (M == 2) rows_exact<C, 2>(T, base, rows, K, r0, nrows, q, outs);
    else if (M == 1) rows_exact<C, 1>(T, base, rows, K, r0, nrows, q, outs);
}

}  // namespace

void rows_dot_exact_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const QAct* q, int M, float* const* outs) {
    const Ftz f;
    if (code == DC_MX) rows_exact_m<DC_MX>(T, base, rows, K, r0, nrows, q, M, outs);
    else if (code == DC_E8P) rows_exact_m<DC_E8P>(T, base, rows, K, r0, nrows, q, M, outs);
    else rows_exact_m<DC_S3>(T, base, rows, K, r0, nrows, q, M, outs);
}

// h[i] = (16 tanh(h[i] / 16))^2, 0 for h <= 0. n: multiple of 8. A polynomial below h = 10 (same coefficients and fma order as the device library);
// above it the device uses its approximate exp / rcp instructions, so the values come from act_tab, which the GPU filled.
void act_exact_avx2(float* h, int n, const float* act_tab) {
    const Ftz f;
    const __m256 z = _mm256_setzero_ps(), k16 = _mm256_set1_ps(16.0f), inv = _mm256_set1_ps(0.0625f), ten = _mm256_set1_ps(10.0f);
    for (int i = 0; i < n; i += 8) {
        const __m256 v = _mm256_loadu_ps(h + i);
        const __m256 x = _mm256_max_ps(_mm256_mul_ps(v, inv), z);
        const __m256 t = _mm256_mul_ps(x, x);
        __m256 p = _mm256_fmadd_ps(t, _mm256_set1_ps(-0x1.758e7ap-8f), _mm256_set1_ps(0x1.521192p-6f));
        p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(-0x1.b8389cp-5f));
        p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(0x1.110704p-3f));
        p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(-0x1.555532p-2f));
        const __m256 c = _mm256_mul_ps(_mm256_fmadd_ps(t, _mm256_mul_ps(x, p), x), k16);
        _mm256_storeu_ps(h + i, _mm256_mul_ps(c, c));
        const int big = _mm256_movemask_ps(_mm256_cmp_ps(v, ten, _CMP_GE_OQ));
        if (!big) continue;
        alignas(32) uint32_t u[8];
        _mm256_store_si256((__m256i*)u, _mm256_castps_si256(v));
        for (int b = big; b; b &= b - 1) {
            const int k = std::countr_zero((unsigned)b);
            h[i + k] = u[k] >= EXACT_ACT_HI ? 256.0f : act_tab[u[k] - EXACT_ACT_LO];
        }
    }
}

void post128_exact_avx2(float* h, int mode, const float* act_tab) {
    const Ftz f;
    if (mode & 1) act_exact_avx2(h, 128, act_tab);
    if (mode & 2) post128_avx2(h, 2);
}

// as quant_act, with the GPU's rounding and one scale per 128 values (written to both of its 64-blocks); qsum is not used by the exact kernels
void quant_act_exact_avx2(const float* x, int n, const uint8_t* s3perm, int8_t* qn, int8_t* qs3, int8_t* qmx, float* d, float*) {
    const Ftz f;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), lim = _mm256_set1_epi8(-127);
    for (int b = 0; b < n; b += 128) {
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(x + b + i), absm));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float m = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
        const __m256 iv = _mm256_set1_ps(m > 0.f ? 127.0f / m : 0.f);
        auto q8 = [&](int i) { return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + b + i), iv)); };
        for (int i = 0; i < 128; i += 32) {
            const __m256i r = _mm256_packs_epi16(_mm256_packs_epi32(q8(i), q8(i + 8)), _mm256_packs_epi32(q8(i + 16), q8(i + 24)));
            _mm256_storeu_si256((__m256i*)(qn + b + i), _mm256_max_epi8(_mm256_permutevar8x32_epi32(r, order), lim));
        }
        for (int i = b; i < b + 128; i += 64) {
            order_act(qn + i, s3perm, qs3 + i, qmx + i);
            d[i >> 6] = m > 0.f ? m * (1.0f / 127.0f) : 1.0f;
        }
    }
}

}  // namespace ncx::cpux
