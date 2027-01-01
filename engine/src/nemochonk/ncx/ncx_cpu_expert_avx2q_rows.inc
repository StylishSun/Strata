// ncx_cpu_expert_avx2q_rows.inc - parameterized int8-activation row kernels included twice by
// ncx_cpu_expert_avx2q.cpp: once for plain AVX2 (NCX_Q_VNNI=0, vpmaddubsw+vpmaddwd) and once
// under target("avxvnni") (NCX_Q_VNNI=1, VEX vpdpbusd). Both produce bit-identical sums because
// the max per-pair magnitude is <= 2 * 12 * 127 = 3048 (no int16 saturation in vpmaddubsw).
// Expects: NCX_Q_VNNI (0 or 1), NCX_Q_FN (target attribute or empty), hsum8(), sb_eff(), e8p_dec(), s3_dec(), mx_dec().

NCX_Q_FN inline __m256i q_dpbusd(__m256i acc, __m256i u, __m256i s) {
#if NCX_Q_VNNI
    return _mm256_dpbusd_avx_epi32(acc, u, s);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
#endif
}

template <int R>
NCX_Q_FN inline void rows_e8p_q_r(const Tables& T, const uint8_t* rowp0, size_t rowb, int nsb,
                                  const int8_t* xq, const float* d, float* out) {
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sbp[R];
        for (int r = 0; r < R; ++r) sbp[r] = rowp0 + (size_t)r * rowb + (size_t)s * 70;
        for (int j = 0; j < 4; ++j) {
            const int sub = 4 * s + j;
            const __m256i xA = _mm256_loadu_si256((const __m256i*)(xq + 64 * sub));
            const __m256i xB = _mm256_loadu_si256((const __m256i*)(xq + 64 * sub + 32));
            const float dsub = d[sub];
            for (int r = 0; r < R; ++r) {
                __m256i mA, mB, sA, sB;
                e8p_dec(T, sbp[r] + 6 + 16 * j, mA, mB, sA, sB);
                __m256i dp = q_dpbusd(_mm256_setzero_si256(), mA, _mm256_sub_epi8(_mm256_xor_si256(xA, sA), sA));
                dp = q_dpbusd(dp, mB, _mm256_sub_epi8(_mm256_xor_si256(xB, sB), sB));
                const __m256 sc = _mm256_set1_ps(sb_eff(sbp[r], j) * dsub);
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sc, acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

NCX_Q_FN inline float row_s3_q(const uint8_t* rowp, int nsb, const int8_t* xq, const float* d, const float* qs) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float bias = 0.f;
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        for (int j = 0; j < 4; ++j) {
            __m256i qA, qB;
            s3_dec(sb, j, qA, qB);
            const int sub = 4 * s + j;
            const __m256i xA = _mm256_loadu_si256((const __m256i*)(xq + 64 * sub));
            const __m256i xB = _mm256_loadu_si256((const __m256i*)(xq + 64 * sub + 32));
            __m256i dp = q_dpbusd(_mm256_setzero_si256(), qA, xA);
            dp = q_dpbusd(dp, qB, xB);
            const float sc = sb_eff(sb, j) * d[sub];
            bias += sc * qs[sub];
            if (j & 1) acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(sc), acc1);
            else acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(sc), acc0);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1)) - 3.5f * bias;
}

// ReLU^2-sparse row-major MXFP4 int8 kernel: skips all-zero 32-element blocks (nz[c] == 0) with zero extra RAM.
template <int R>
NCX_Q_FN inline void rows_mx_q_r(const Tables& T, const uint8_t* base, const uint8_t* scb, size_t rb, size_t sbn,
                                 int r0, int nb, const int8_t* xq, const float* d, const uint8_t* nz, float* out) {
    __m256 acc[R];
    const uint8_t* wr[R];
    const uint8_t* sc[R];
    for (int r = 0; r < R; ++r) {
        acc[r] = _mm256_setzero_ps();
        wr[r] = base + (size_t)(r0 + r) * rb;
        sc[r] = scb + (size_t)(r0 + r) * sbn;
    }
    for (int c = 0; c < nb; ++c) {
        if (!nz[c]) continue;
        const __m256i x = _mm256_loadu_si256((const __m256i*)(xq + 32 * c));
        const float dc = d[c >> 1];
        for (int r = 0; r < R; ++r) {
            const __m256i W = mx_dec(wr[r] + 16 * c);
            const __m256i dp = q_dpbusd(_mm256_setzero_si256(), _mm256_abs_epi8(W), _mm256_sign_epi8(x, W));
            const __m256 s = _mm256_set1_ps(T.mx_half[sc[r][c]] * dc);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), s, acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

NCX_Q_FN inline void rows_dot_q_impl(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                                     const float* x, const QAct& q, float* out) {
    if (code == DC_MX && (K & 63) == 0 && K <= 8192) {
        const size_t rb = (size_t)(K >> 1), sbn = (size_t)(K >> 5);
        const int nb = K >> 5;
        const uint8_t* scb = base + (size_t)rows * rb;
        uint8_t nz[256];
        for (int c = 0; c < nb; ++c) {
            const __m256i xv = _mm256_loadu_si256((const __m256i*)(q.qmx + 32 * c));
            nz[c] = _mm256_testz_si256(xv, xv) ? 0u : 1u;
        }
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_mx_q_r<2>(T, base, scb, rb, sbn, r0 + i, nb, q.qmx, q.d, nz, out + i);
        if (i < nrows) rows_mx_q_r<1>(T, base, scb, rb, sbn, r0 + i, nb, q.qmx, q.d, nz, out + i);
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        if (code == DC_E8P) {
            int i = 0;
            for (; i + 2 <= nrows; i += 2)
                rows_e8p_q_r<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, q.qn, q.d, out + i);
            if (i < nrows)
                rows_e8p_q_r<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, q.qn, q.d, out + i);
            return;
        }
        for (int i = 0; i < nrows; ++i)
            out[i] = row_s3_q(base + (size_t)(r0 + i) * rowb, nsb, q.qs3, q.d, q.qsum);
        return;
    }
    rows_dot_avx2(T, code, base, rows, K, r0, nrows, x, out);
}
