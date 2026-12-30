// ncx_cpu_expert_exact.cpp - AVX2 routed-expert kernels that give the same bits as the GPU's int8 decode kernels (sm86q::k_w1q<false> / k_w2q<.., false>
// in ncx_sm86_experts.cuh), so an expert may be computed on either side without changing the text. Compiled with -mavx2 -mfma -mf16c -ffp-contract=off.
// What has to match: one int8 scale per 128 activations, an exact integer dot of 8 weights per "lane", per lane the fma chain over the 256-weight
// superblocks in order, then the reduction of the 32 lanes in the order 16, 8, 4, 2, 1. The activation 16 tanh(h / 16) is a polynomial below h = 10
// (same coefficients and fma order as the device library); above it the device uses its approximate exp / rcp instructions, taken from a table the GPU filled.
#include "ncx_cpu_expert_impl.hpp"

#include <bit>
#include <immintrin.h>

namespace ncx::cpux {

namespace {

inline __m256i lanes8(__m256i ma, __m256i xa, __m256i mb, __m256i xb) {  // 64 products -> 8 sums of 8 (element order); m unsigned magnitudes, x signed
    const __m256i one = _mm256_set1_epi16(1);
    const __m256i a = _mm256_madd_epi16(_mm256_maddubs_epi16(ma, xa), one), b = _mm256_madd_epi16(_mm256_maddubs_epi16(mb, xb), one);
    return _mm256_permute4x64_epi64(_mm256_hadd_epi32(a, b), 0xD8);
}

inline float reduce32(const __m256* a) {
    const __m256 v = _mm256_add_ps(_mm256_add_ps(a[0], a[2]), _mm256_add_ps(a[1], a[3]));
    const __m128 t = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 u = _mm_add_ps(t, _mm_movehl_ps(t, t));
    return _mm_cvtss_f32(_mm_add_ss(u, _mm_movehdup_ps(u)));
}

inline float eff64(const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

struct Dec { __m256i mA, sA, mB, sB; };  // magnitudes and signed weights of 64 weights (the sign of x is flipped with vpsignb by the weight)

template <int C>
inline void dec64(const Tables& T, const uint8_t* w, const uint8_t* hi, Dec& d) {
    if constexpr (C == DC_MX) {
        const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
        const __m128i m15 = _mm_set1_epi8(15);
        const __m128i r0 = _mm_loadu_si128((const __m128i*)w), r1 = _mm_loadu_si128((const __m128i*)(w + 16));
        const __m128i l0 = _mm_and_si128(r0, m15), h0 = _mm_and_si128(_mm_srli_epi16(r0, 4), m15);
        const __m128i l1 = _mm_and_si128(r1, m15), h1 = _mm_and_si128(_mm_srli_epi16(r1, 4), m15);
        d.sA = _mm256_shuffle_epi8(lut, _mm256_set_m128i(_mm_unpackhi_epi8(l0, h0), _mm_unpacklo_epi8(l0, h0)));
        d.sB = _mm256_shuffle_epi8(lut, _mm256_set_m128i(_mm_unpackhi_epi8(l1, h1), _mm_unpacklo_epi8(l1, h1)));
        d.mA = _mm256_abs_epi8(d.sA);
        d.mB = _mm256_abs_epi8(d.sB);
    } else if constexpr (C == DC_E8P) {
        const uint64_t* t64 = reinterpret_cast<const uint64_t*>(T.e8p_raw);
        const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ull), one = _mm256_set1_epi8(1);
        const __m256i shA = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);
        const __m256i shB = _mm256_setr_epi8(9, 9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 13, 13, 13, 13, 13, 13, 13, 13, 15, 15, 15, 15, 15, 15, 15, 15);
        uint64_t w0, w1;
        std::memcpy(&w0, w, 8);
        std::memcpy(&w1, w + 8, 8);
        d.mA = _mm256_setr_epi64x((long long)t64[w0 & 0xFF], (long long)t64[(w0 >> 16) & 0xFF], (long long)t64[(w0 >> 32) & 0xFF], (long long)t64[(w0 >> 48) & 0xFF]);
        d.mB = _mm256_setr_epi64x((long long)t64[w1 & 0xFF], (long long)t64[(w1 >> 16) & 0xFF], (long long)t64[(w1 >> 32) & 0xFF], (long long)t64[(w1 >> 48) & 0xFF]);
        const __m256i p = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)w));
        d.sA = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shA), bits), bits), one);  // -1 or +1
        d.sB = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shB), bits), bits), one);
    } else {  // DC_S3: 2q - 7, q = 2-bit field + 4 * high bit
        const __m128i m3 = _mm_set1_epi8(3);
        const __m128i L = _mm_loadu_si128((const __m128i*)w);
        const __m128i f0 = _mm_and_si128(L, m3), f1 = _mm_and_si128(_mm_srli_epi16(L, 2), m3), f2 = _mm_and_si128(_mm_srli_epi16(L, 4), m3), f3 = _mm_and_si128(_mm_srli_epi16(L, 6), m3);
        const __m128i a0 = _mm_unpacklo_epi8(f0, f1), b0 = _mm_unpacklo_epi8(f2, f3), a1 = _mm_unpackhi_epi8(f0, f1), b1 = _mm_unpackhi_epi8(f2, f3);
        const __m256i qA = _mm256_set_m128i(_mm_unpackhi_epi16(a0, b0), _mm_unpacklo_epi16(a0, b0)), qB = _mm256_set_m128i(_mm_unpackhi_epi16(a1, b1), _mm_unpacklo_epi16(a1, b1));
        const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ull), four = _mm256_set1_epi8(4), seven = _mm256_set1_epi8(7);
        const __m256i sh0 = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i H = _mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i*)hi));
        const __m256i hA = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(H, sh0), bits), bits);
        const __m256i hB = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(H, _mm256_add_epi8(sh0, four)), bits), bits);
        const __m256i q0 = _mm256_or_si256(qA, _mm256_and_si256(hA, four)), q1 = _mm256_or_si256(qB, _mm256_and_si256(hB, four));
        d.sA = _mm256_sub_epi8(_mm256_add_epi8(q0, q0), seven);
        d.sB = _mm256_sub_epi8(_mm256_add_epi8(q1, q1), seven);
        d.mA = _mm256_abs_epi8(d.sA);
        d.mB = _mm256_abs_epi8(d.sB);
    }
}

template <int C, int M>
void rows_x(const Tables& T, const uint8_t* base, int rows, int K, int r0, int nrows, const int8_t* const* xq, const float* const* xsc, float* const* outs) {
    const int nsb = K >> 8;
    const size_t sbb = C == DC_MX ? 128 : (size_t)sb_bytes(C);  // MXFP4: 256 x 4 bits, the scales follow the rows
    const size_t rowb = (size_t)nsb * sbb;
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
        const uint8_t* mxs = base + (size_t)rows * (size_t)(K >> 1) + (size_t)(r0 + i) * (size_t)(K >> 5);
        __m256 acc[M][4];
        for (int m = 0; m < M; ++m) for (int j = 0; j < 4; ++j) acc[m][j] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            const uint8_t* sb = rowp + (size_t)s * sbb;
            _mm_prefetch((const char*)(sb + 1024), _MM_HINT_T0);
            _mm_prefetch((const char*)(sb + 1088), _MM_HINT_T0);
            for (int j = 0; j < 4; ++j) {
                Dec d;
                __m256 sc;
                if constexpr (C == DC_MX) {
                    dec64<C>(T, sb + 32 * j, nullptr, d);
                    const uint8_t* e = mxs + 8 * s + 2 * j;
                    sc = _mm256_set_m128(_mm_set1_ps(T.mx_half[e[1]]), _mm_set1_ps(T.mx_half[e[0]]));
                } else {
                    dec64<C>(T, sb + 6 + 16 * j, sb + 70 + 8 * j, d);
                    sc = _mm256_set1_ps(C == DC_S3 ? 0.5f * eff64(sb, j) : eff64(sb, j));
                }
                for (int m = 0; m < M; ++m) {
                    const int8_t* x = xq[m] + s * 256 + j * 64;
                    const __m256i xa = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)x), d.sA), xb = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(x + 32)), d.sB);
                    const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(lanes8(d.mA, xa, d.mB, xb)), sc);
                    acc[m][j] = _mm256_fmadd_ps(v, _mm256_set1_ps(xsc[m][s * 2 + (j >> 1)]), acc[m][j]);
                }
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = reduce32(acc[m]);
    }
}

template <int C>
void rows_m(const Tables& T, const uint8_t* base, int rows, int K, int r0, int nrows, const int8_t* const* xq, const float* const* xsc, int M, float* const* outs) {
    while (M > 0) {
        const int k = M >= 4 ? 4 : M;
        switch (k) {
            case 4: rows_x<C, 4>(T, base, rows, K, r0, nrows, xq, xsc, outs); break;
            case 3: rows_x<C, 3>(T, base, rows, K, r0, nrows, xq, xsc, outs); break;
            case 2: rows_x<C, 2>(T, base, rows, K, r0, nrows, xq, xsc, outs); break;
            default: rows_x<C, 1>(T, base, rows, K, r0, nrows, xq, xsc, outs); break;
        }
        xq += k; xsc += k; outs += k; M -= k;
    }
}

struct Ftz {  // the device kernels flush denormals
    unsigned old = _mm_getcsr();
    Ftz() { _mm_setcsr(old | 0x8040u); }
    ~Ftz() { _mm_setcsr(old); }
};

}  // namespace

void exact_rows(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const int8_t* const* xq, const float* const* xsc, int M, float* const* outs) {
    Ftz f;
    if (code == DC_MX) rows_m<DC_MX>(T, base, rows, K, r0, nrows, xq, xsc, M, outs);
    else if (code == DC_E8P) rows_m<DC_E8P>(T, base, rows, K, r0, nrows, xq, xsc, M, outs);
    else rows_m<DC_S3>(T, base, rows, K, r0, nrows, xq, xsc, M, outs);
}

// h[i] = (16 tanh(h[i] / 16))^2, 0 for h <= 0. n is a multiple of 8; act_tab is only read for h >= 10.
void exact_act(float* h, int n, const float* act_tab) {
    Ftz f;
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
        const int big = _mm256_movemask_ps(_mm256_cmp_ps(v, ten, _CMP_GE_OQ));
        alignas(32) float vv[8];
        if (big) _mm256_store_ps(vv, v);
        _mm256_storeu_ps(h + i, _mm256_mul_ps(c, c));
        for (int b = big; b; b &= b - 1) {
            const int k = std::countr_zero((unsigned)b);
            uint32_t u;
            std::memcpy(&u, &vv[k], 4);
            h[i + k] = u >= EXACT_ACT_HI ? 256.0f : act_tab[u - EXACT_ACT_LO];
        }
    }
}

// one 128-block: [act] [FWHT128] quantise -> q[128], *scale. mode as post128: bit 0 activation, bit 1 transform. h is overwritten.
void exact_post128(float* h, int mode, const float* act_tab, int8_t* q, float* scale) {
    Ftz f;
    if (mode & 1) exact_act(h, 128, act_tab);
    if (mode & 2) post128_avx2(h, 2);
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 mx = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(h + i), absm));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    const float m = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
    *scale = m > 0.f ? m * (1.0f / 127.0f) : 1.0f;
    const __m256 iv = _mm256_set1_ps(m > 0.f ? 127.0f / m : 0.f);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), lim = _mm256_set1_epi8(-127);
    for (int i = 0; i < 128; i += 32) {
        const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(h + i), iv)), b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(h + i + 8), iv));
        const __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(h + i + 16), iv)), d = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(h + i + 24), iv));
        const __m256i r = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d)), order);
        _mm256_storeu_si256((__m256i*)(q + i), _mm256_max_epi8(r, lim));
    }
}

}  // namespace ncx::cpux
