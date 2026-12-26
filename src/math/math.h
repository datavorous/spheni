#pragma once

#include <cmath>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace spheni::math {

namespace kernels {

namespace detail {

#if defined(__SSE2__)
inline float hsum128_ps(__m128 v) {
        __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
        __m128 sums = _mm_add_ps(v, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
}
#endif

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        return hsum128_ps(_mm_add_ps(lo, hi));
}
#endif

} // namespace detail

inline float dot(const float *a, const float *b, int d) {
        int i = 0;
        float sum = 0.0f;
#if defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        for (; i + 64 <= d; i += 64) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),
                                       _mm512_loadu_ps(b + i), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16),
                                       _mm512_loadu_ps(b + i + 16), acc1);
                acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32),
                                       _mm512_loadu_ps(b + i + 32), acc2);
                acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48),
                                       _mm512_loadu_ps(b + i + 48), acc3);
        }
        __m512 acc =
            _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        for (; i + 16 <= d; i += 16) {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),
                                      _mm512_loadu_ps(b + i), acc);
        }
        sum = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (; i + 32 <= d; i += 32) {
                __m256 a0 = _mm256_loadu_ps(a + i);
                __m256 b0 = _mm256_loadu_ps(b + i);
                __m256 a1 = _mm256_loadu_ps(a + i + 8);
                __m256 b1 = _mm256_loadu_ps(b + i + 8);
                __m256 a2 = _mm256_loadu_ps(a + i + 16);
                __m256 b2 = _mm256_loadu_ps(b + i + 16);
                __m256 a3 = _mm256_loadu_ps(a + i + 24);
                __m256 b3 = _mm256_loadu_ps(b + i + 24);
#if defined(__FMA__)
                acc0 = _mm256_fmadd_ps(a0, b0, acc0);
                acc1 = _mm256_fmadd_ps(a1, b1, acc1);
                acc2 = _mm256_fmadd_ps(a2, b2, acc2);
                acc3 = _mm256_fmadd_ps(a3, b3, acc3);
#else
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a0, b0));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(a1, b1));
                acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(a2, b2));
                acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(a3, b3));
#endif
        }
        __m256 acc =
            _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        for (; i + 8 <= d; i += 8) {
                __m256 va = _mm256_loadu_ps(a + i);
                __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
                acc = _mm256_fmadd_ps(va, vb, acc);
#else
                acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
#endif
        }
        sum = detail::hsum256_ps(acc);
#elif defined(__SSE2__)
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        __m128 acc2 = _mm_setzero_ps();
        __m128 acc3 = _mm_setzero_ps();
        for (; i + 16 <= d; i += 16) {
                acc0 = _mm_add_ps(
                    acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
                acc1 = _mm_add_ps(acc1,
                                  _mm_mul_ps(_mm_loadu_ps(a + i + 4),
                                             _mm_loadu_ps(b + i + 4)));
                acc2 = _mm_add_ps(acc2,
                                  _mm_mul_ps(_mm_loadu_ps(a + i + 8),
                                             _mm_loadu_ps(b + i + 8)));
                acc3 = _mm_add_ps(acc3,
                                  _mm_mul_ps(_mm_loadu_ps(a + i + 12),
                                             _mm_loadu_ps(b + i + 12)));
        }
        __m128 acc =
            _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
        for (; i + 4 <= d; i += 4) {
                acc = _mm_add_ps(
                    acc, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        }
        sum = detail::hsum128_ps(acc);
#else
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (; i + 4 <= d; i += 4) {
                s0 += a[i] * b[i];
                s1 += a[i + 1] * b[i + 1];
                s2 += a[i + 2] * b[i + 2];
                s3 += a[i + 3] * b[i + 3];
        }
        sum = (s0 + s1) + (s2 + s3);
#endif
        for (; i < d; ++i) {
                sum += a[i] * b[i];
        }
        return sum;
}

inline float l2_squared(const float *a, const float *b, int d) {
        int i = 0;
        float sum = 0.0f;
#if defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        for (; i + 64 <= d; i += 64) {
                __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                                          _mm512_loadu_ps(b + i));
                __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                                          _mm512_loadu_ps(b + i + 16));
                __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                                          _mm512_loadu_ps(b + i + 32));
                __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                                          _mm512_loadu_ps(b + i + 48));
                acc0 = _mm512_fmadd_ps(d0, d0, acc0);
                acc1 = _mm512_fmadd_ps(d1, d1, acc1);
                acc2 = _mm512_fmadd_ps(d2, d2, acc2);
                acc3 = _mm512_fmadd_ps(d3, d3, acc3);
        }
        __m512 acc =
            _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        for (; i + 16 <= d; i += 16) {
                __m512 vd = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                                          _mm512_loadu_ps(b + i));
                acc = _mm512_fmadd_ps(vd, vd, acc);
        }
        sum = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (; i + 32 <= d; i += 32) {
                __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                                          _mm256_loadu_ps(b + i));
                __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),
                                          _mm256_loadu_ps(b + i + 8));
                __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16),
                                          _mm256_loadu_ps(b + i + 16));
                __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24),
                                          _mm256_loadu_ps(b + i + 24));
#if defined(__FMA__)
                acc0 = _mm256_fmadd_ps(d0, d0, acc0);
                acc1 = _mm256_fmadd_ps(d1, d1, acc1);
                acc2 = _mm256_fmadd_ps(d2, d2, acc2);
                acc3 = _mm256_fmadd_ps(d3, d3, acc3);
#else
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, d1));
                acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(d2, d2));
                acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(d3, d3));
#endif
        }
        __m256 acc =
            _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        for (; i + 8 <= d; i += 8) {
                __m256 vd = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                                          _mm256_loadu_ps(b + i));
#if defined(__FMA__)
                acc = _mm256_fmadd_ps(vd, vd, acc);
#else
                acc = _mm256_add_ps(acc, _mm256_mul_ps(vd, vd));
#endif
        }
        sum = detail::hsum256_ps(acc);
#elif defined(__SSE2__)
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        __m128 acc2 = _mm_setzero_ps();
        __m128 acc3 = _mm_setzero_ps();
        for (; i + 16 <= d; i += 16) {
                __m128 d0 =
                    _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
                __m128 d1 = _mm_sub_ps(_mm_loadu_ps(a + i + 4),
                                       _mm_loadu_ps(b + i + 4));
                __m128 d2 = _mm_sub_ps(_mm_loadu_ps(a + i + 8),
                                       _mm_loadu_ps(b + i + 8));
                __m128 d3 = _mm_sub_ps(_mm_loadu_ps(a + i + 12),
                                       _mm_loadu_ps(b + i + 12));
                acc0 = _mm_add_ps(acc0, _mm_mul_ps(d0, d0));
                acc1 = _mm_add_ps(acc1, _mm_mul_ps(d1, d1));
                acc2 = _mm_add_ps(acc2, _mm_mul_ps(d2, d2));
                acc3 = _mm_add_ps(acc3, _mm_mul_ps(d3, d3));
        }
        __m128 acc =
            _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
        for (; i + 4 <= d; i += 4) {
                __m128 vd =
                    _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
                acc = _mm_add_ps(acc, _mm_mul_ps(vd, vd));
        }
        sum = detail::hsum128_ps(acc);
#else
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (; i + 4 <= d; i += 4) {
                const float d0 = a[i] - b[i];
                const float d1 = a[i + 1] - b[i + 1];
                const float d2 = a[i + 2] - b[i + 2];
                const float d3 = a[i + 3] - b[i + 3];
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
        }
        sum = (s0 + s1) + (s2 + s3);
#endif
        for (; i < d; ++i) {
                const float diff = a[i] - b[i];
                sum += diff * diff;
        }
        return sum;
}

inline void normalize(float *v, int d) {
        const float sum = dot(v, v, d);
        const float inv_norm = 1.0f / std::sqrt(sum);
        int i = 0;
#if defined(__AVX512F__)
        const __m512 scale = _mm512_set1_ps(inv_norm);
        for (; i + 16 <= d; i += 16) {
                _mm512_storeu_ps(v + i,
                                 _mm512_mul_ps(_mm512_loadu_ps(v + i), scale));
        }
#elif defined(__AVX2__)
        const __m256 scale = _mm256_set1_ps(inv_norm);
        for (; i + 8 <= d; i += 8) {
                _mm256_storeu_ps(v + i,
                                 _mm256_mul_ps(_mm256_loadu_ps(v + i), scale));
        }
#elif defined(__SSE2__)
        const __m128 scale = _mm_set1_ps(inv_norm);
        for (; i + 4 <= d; i += 4) {
                _mm_storeu_ps(v + i, _mm_mul_ps(_mm_loadu_ps(v + i), scale));
        }
#endif
        for (; i < d; ++i) {
                v[i] *= inv_norm;
        }
}

} // namespace kernels
} // namespace spheni::math
