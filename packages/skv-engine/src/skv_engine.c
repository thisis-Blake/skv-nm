/* skv_engine.c: skv-engine, the exact c6 sparse KV memory engine (C99 + POSIX). See skv_engine.h.
 *
 * Lineage: skv27a -> skv28h (int8 x int4 kernels, unit 4-bit packing, query quantiser) -> skv29d
 * (mmap shards) -> skv30g (c6 rows, balanced two-level entity IVF, top-1 routing, open-set relation
 * veto) -> Job 31f (1.0: per-session workspaces (concurrent sessions on one engine), atomic
 * tombstones, a lock-free-read append tier, top-k entity routing with turn resets, probe presets,
 * checksummed v2 shards, finiteness guards on every input) -> this file (Job 32p, 2.0): live-only
 * routing, the top-1 / top-2 entity margin gate, allowed-entity filters, decoy + per-relation
 * (Mondrian) relation vetoes with a shadow mode, turn carry-over, session rebind, v3 shards,
 * online compaction and the live engine handle. The scoring kernels and every fixed summation
 * order are 30g's, unchanged. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE /* MAP_POPULATE, madvise flags */
#endif

#include "skv_engine.h"
#include "skv_shard_format.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "skv-engine shards are little-endian; big-endian hosts are not supported"
#endif

#if !defined(SKV_FORCE_SCALAR) && (defined(__AVX512F__) || defined(__AVX2__))
#include <immintrin.h>
#endif

#if !defined(SKV_FORCE_SCALAR) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && \
    defined(__AVX512VL__) && defined(__AVX512F__)
#define SKV_PATH 2
#elif !defined(SKV_FORCE_SCALAR) && defined(__AVX2__) && defined(__FMA__)
#define SKV_PATH 1
#else
#define SKV_PATH 0
#endif

#if defined(__GNUC__)
#define SKV_PF(p) __builtin_prefetch((const void *)(p), 0, 3)
#define SKV_POPC(x) __builtin_popcountll(x)
#define SKV_CTZ(x) __builtin_ctzll(x)
#else
#define SKV_PF(p) ((void)(p))
static int SKV_CTZ(uint64_t x) {
    int c = 0;
    while (!(x & 1u)) {
        x >>= 1;
        ++c;
    }
    return c;
}
static int SKV_POPC(uint64_t x) {
    int c = 0;
    while (x) {
        x &= x - 1;
        ++c;
    }
    return c;
}
#endif

/* certified bounds: unit 4-bit rows (skv28h) and c6 rows (float32 group accumulation) */
#define U4_REL 1e-5
#define U4_ABS 1e-6
#define C6_REL 1e-3
#define C6_ABS 1e-6
#define BF_REL 5e-4
#define BF_ABS 1e-6
#define SMALL_ROWS 4096
#define MAX_THREADS 256
#define MAX_G 1024 /* groups per row (d <= 65536) */

int skv_simd_path(void) { return SKV_PATH; }

#define SKV_STR2(x) #x
#define SKV_STR(x) SKV_STR2(x)
#define SKV_VERSION_STRING                                                                         \
    SKV_STR(SKV_ENGINE_VERSION_MAJOR) "." SKV_STR(SKV_ENGINE_VERSION_MINOR) "." SKV_STR(SKV_ENGINE_VERSION_PATCH)
#if SKV_PATH == 2
#define SKV_SIMD_NAME "avx512-vnni"
#elif SKV_PATH == 1
#define SKV_SIMD_NAME "avx2"
#else
#define SKV_SIMD_NAME "scalar"
#endif
#ifdef _OPENMP
#define SKV_OMP_NAME "1"
#else
#define SKV_OMP_NAME "0"
#endif
#ifdef __VERSION__
#define SKV_CC_NAME __VERSION__
#else
#define SKV_CC_NAME "unknown"
#endif

const char *skv_version(void) { return SKV_VERSION_STRING; }

const char *skv_build_info(void) {
    return "skv-engine " SKV_VERSION_STRING " simd=" SKV_SIMD_NAME " openmp=" SKV_OMP_NAME
           " shard=v3 cc=" SKV_CC_NAME;
}

size_t skv_sizeof(int which) {
    switch (which) {
    case 0: return sizeof(skv_geom);
    case 1: return sizeof(skv_arrays);
    case 2: return sizeof(skv_params);
    case 3: return sizeof(skv_stats);
    case 4: return sizeof(skv_open_opts);
    case 5: return sizeof(skv_info);
    case 6: return sizeof(skv_preset);
    case 7: return sizeof(skv_compact_opts);
    case 8: return sizeof(skv_compact_info);
    default: return 0;
    }
}

const char *skv_strerror(int code) {
    switch (code) {
    case SKV_OK: return "ok";
    case SKV_EINVAL: return "invalid argument";
    case SKV_ENOMEM: return "out of memory";
    case SKV_ERANGE: return "id out of range";
    case SKV_EFULL: return "append capacity exhausted";
    case SKV_EIO: return "i/o error";
    case SKV_EFORMAT: return "malformed shard";
    case SKV_ECHECKSUM: return "checksum mismatch";
    case SKV_EVERSION: return "unsupported shard version";
    case SKV_ESTATE: return "invalid state for this call";
    default: return "unknown error";
    }
}

/* ================================================================== XXH64 (shard checksums) */
#define XP1 0x9E3779B185EBCA87ULL
#define XP2 0xC2B2AE3D27D4EB4FULL
#define XP3 0x165667B19E3779F9ULL
#define XP4 0x85EBCA77C2B2AE63ULL
#define XP5 0x27D4EB2F165667C5ULL

static uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
static uint64_t rd64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}
static uint32_t rd32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static uint64_t xround(uint64_t acc, uint64_t in) {
    acc += in * XP2;
    acc = rotl64(acc, 31);
    return acc * XP1;
}
static uint64_t xmerge(uint64_t acc, uint64_t v) {
    acc ^= xround(0, v);
    return acc * XP1 + XP4;
}

uint64_t skv_xxh64(const void *in, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)in;
    size_t i = 0;
    uint64_t h;
    if (len > 0 && !p) return 0;
    if (len >= 32) {
        uint64_t v1 = seed + XP1 + XP2, v2 = seed + XP2, v3 = seed, v4 = seed - XP1;
        for (; i + 32 <= len; i += 32) {
            v1 = xround(v1, rd64(p + i));
            v2 = xround(v2, rd64(p + i + 8));
            v3 = xround(v3, rd64(p + i + 16));
            v4 = xround(v4, rd64(p + i + 24));
        }
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = xmerge(h, v1);
        h = xmerge(h, v2);
        h = xmerge(h, v3);
        h = xmerge(h, v4);
    } else {
        h = seed + XP5;
    }
    h += (uint64_t)len;
    for (; i + 8 <= len; i += 8) {
        h ^= xround(0, rd64(p + i));
        h = rotl64(h, 27) * XP1 + XP4;
    }
    if (i + 4 <= len) {
        h ^= (uint64_t)rd32(p + i) * XP1;
        h = rotl64(h, 23) * XP2 + XP3;
        i += 4;
    }
    for (; i < len; ++i) {
        h ^= (uint64_t)p[i] * XP5;
        h = rotl64(h, 11) * XP1;
    }
    h ^= h >> 33;
    h *= XP2;
    h ^= h >> 29;
    h *= XP3;
    h ^= h >> 32;
    return h;
}

/* ================================================================== input guards */
/* 1 iff every float is finite (exponent != all ones); branch-free so the compiler vectorises it */
static int all_finite_f32(const float *x, int64_t n) {
    uint32_t bad = 0;
    int64_t i;
    for (i = 0; i < n; ++i) {
        uint32_t b;
        memcpy(&b, x + i, 4);
        bad |= (uint32_t)((b & 0x7F800000u) == 0x7F800000u);
    }
    return bad == 0;
}

/* packer inputs: finite and small enough that max|x|/7 is a finite fp16 (|x| <= 458,000) */
#define PACK_MAX_ABS 458000.0f
static int packable_f32(const float *x, int64_t n) {
    uint32_t bad = 0;
    int64_t i;
    for (i = 0; i < n; ++i) bad |= (uint32_t)!(fabsf(x[i]) <= PACK_MAX_ABS);
    return bad == 0;
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static void *amalloc(size_t n) {
    void *p = NULL;
    if (n == 0) n = 64;
    n = (n + 63) & ~(size_t)63;
    if (posix_memalign(&p, 64, n) != 0) return NULL;
    return p;
}

static int clamp_threads(int nt) {
    if (nt < 1) return 1;
    if (nt > MAX_THREADS) return MAX_THREADS;
    return nt;
}

static int bad_dim(int32_t d) { return d <= 0 || d % 128 != 0 || d > 65536; }

/* ================================================================== fp16 / bf16 */

float skv_h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) & 1u, ex = (uint32_t)(h >> 10) & 31u, m = (uint32_t)h & 1023u;
    float v;
    if (ex == 0)
        v = ldexpf((float)m, -24); /* subnormal (exact) */
    else if (ex == 31)
        v = m ? NAN : INFINITY;
    else
        v = ldexpf((float)(m | 1024u), (int)ex - 25);
    return s ? -v : v;
}

uint16_t skv_f2h(float f) {
    uint32_t x, s, ex, m;
    memcpy(&x, &f, 4);
    s = (x >> 16) & 0x8000u;
    ex = (x >> 23) & 0xFFu;
    m = x & 0x7FFFFFu;
    if (ex == 0xFF) return (uint16_t)(s | 0x7C00u | (m ? 0x200u : 0u));
    {
        int e = (int)ex - 127 + 15;
        if (e >= 31) return (uint16_t)(s | 0x7C00u);
        if (e <= 0) {
            /* subnormal half: value = m' * 2^-24, m' = round(f * 2^24) (RNE) */
            uint32_t mm, shift, r, half, out;
            if (e < -10) return (uint16_t)s;
            mm = m | 0x800000u;
            shift = (uint32_t)(14 - e); /* 24-bit mantissa -> (11 + e - 1) bits */
            r = mm >> shift;
            half = 1u << (shift - 1);
            if ((mm & ((1u << shift) - 1u)) > half || ((mm & ((1u << shift) - 1u)) == half && (r & 1u)))
                ++r;
            out = s | r; /* r may carry into the exponent field: still correct */
            return (uint16_t)out;
        }
        {
            uint32_t r = m >> 13, rem = m & 0x1FFFu, out;
            if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
            out = ((uint32_t)e << 10) + r; /* carry into the exponent is correct rounding */
            if (out >= 0x7C00u) return (uint16_t)(s | 0x7C00u);
            return (uint16_t)(s | out);
        }
    }
}

static double bf2d(uint16_t b) {
    uint32_t x = (uint32_t)b << 16;
    float f;
    memcpy(&f, &x, 4);
    return (double)f;
}

/* ================================================================== unit 4-bit rows (skv28h) */

static float quant_row_u4(const float *row, int32_t d, uint8_t *out, int64_t *sq_out, int64_t *sa_out) {
    float mx = 0.0f, s;
    int64_t sq = 0, sa = 0;
    int32_t j;
    for (j = 0; j < d; ++j) {
        float a = fabsf(row[j]);
        if (a > mx) mx = a;
    }
    s = (mx > 1e-12f ? mx : 1e-12f) / 7.0f;
    memset(out, 0, (size_t)(uint32_t)d / 2);
    for (j = 0; j < d; ++j) {
        float v = nearbyintf(row[j] / s);
        int32_t c, blk = j / 128, off = j % 128;
        if (v > 7.0f) v = 7.0f;
        if (v < -7.0f) v = -7.0f;
        c = (int32_t)v;
        sq += (int64_t)c * c;
        sa += c < 0 ? -c : c;
        if (off < 64)
            out[64 * blk + off] |= (uint8_t)(c + 8);
        else
            out[64 * blk + off - 64] |= (uint8_t)((c + 8) << 4);
    }
    *sq_out = sq;
    *sa_out = sa;
    return s;
}

int skv_quant_u4(const float *x, int64_t m, int32_t d, uint8_t *codes, float *scale, float *l1,
                   int nthreads) {
    int64_t i;
    int nt = clamp_threads(nthreads);
    if (!x || !codes || !scale || !l1 || m < 0 || bad_dim(d)) return SKV_EINVAL;
    if (!packable_f32(x, m * (int64_t)d)) return SKV_EINVAL;
    if (m < 4 * (int64_t)nt) nt = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#endif
    for (i = 0; i < m; ++i) {
        int64_t sq, sa;
        quant_row_u4(x + i * (int64_t)d, d, codes + i * (int64_t)(d / 2), &sq, &sa);
        if (sq > 0) {
            double sc = 1.0 / sqrt((double)sq);
            scale[i] = (float)sc;
            l1[i] = (float)((double)scale[i] * (double)sa);
        } else {
            scale[i] = 0.0f;
            l1[i] = 0.0f;
        }
    }
    return SKV_OK;
}

int skv_quantize_query(const double *q, int32_t d, int8_t *q8, double *sq, int32_t *qsum) {
    double mx = 0.0, s;
    int32_t j, sum = 0, bad = 0;
    if (!q || !q8 || !sq || !qsum || d <= 0) return SKV_EINVAL;
    for (j = 0; j < d; ++j) {
        double a = fabs(q[j]);
        bad |= !(a <= DBL_MAX); /* NaN or +-inf */
        if (a > mx) mx = a;
    }
    if (bad) return SKV_EINVAL;
    s = mx > 0.0 ? mx / 127.0 : 1.0;
    for (j = 0; j < d; ++j) {
        double v = nearbyint(q[j] / s);
        if (v > 127.0) v = 127.0;
        if (v < -127.0) v = -127.0;
        q8[j] = (int8_t)v;
        sum += (int32_t)v;
    }
    *sq = s;
    *qsum = sum;
    return SKV_OK;
}

/* ================================================================== c6 packing */

static void put_code(uint8_t *out, int32_t j, int32_t c) {
    int32_t blk = j / 128, off = j % 128;
    if (off < 64)
        out[64 * blk + off] = (uint8_t)((out[64 * blk + off] & 0xF0) | (uint8_t)(c + 8));
    else
        out[64 * blk + off - 64] = (uint8_t)((out[64 * blk + off - 64] & 0x0F) | (uint8_t)((c + 8) << 4));
}

static int32_t get_code(const uint8_t *c, int32_t j) { /* c_j - 8 */
    int32_t blk = j / 128, off = j % 128;
    return off < 64 ? (int32_t)(c[64 * blk + off] & 0x0F) - 8 : (int32_t)(c[64 * blk + off - 64] >> 4) - 8;
}

/* one group with step s (float32): codes into out, returns the double squared error */
static double quant_group(const float *x, int32_t j0, float s, uint8_t *out, int write) {
    double err = 0.0;
    int32_t t;
    for (t = 0; t < 64; ++t) {
        int32_t c = 0;
        if (s > 0.0f) {
            float v = nearbyintf(x[j0 + t] / s);
            if (v > 7.0f) v = 7.0f;
            if (v < -7.0f) v = -7.0f;
            c = (int32_t)v;
        }
        if (write) put_code(out, j0 + t, c);
        {
            double y = (double)((float)c * s), e = y - (double)x[j0 + t];
            err += e * e;
        }
    }
    return err;
}

static float group_step(float amax, float r) {
    float s = (amax * r) / 7.0f;
    return skv_h2f(skv_f2h(s));
}

int skv_quant_c6_keys(const float *x, int64_t m, int32_t d, uint8_t *codes, uint16_t *hs,
                        float *u, float *l1, int nthreads) {
    int64_t i;
    int nt = clamp_threads(nthreads);
    const int32_t G = d / 64;
    if (!x || !codes || !hs || !u || !l1 || m < 0 || bad_dim(d)) return SKV_EINVAL;
    if (!packable_f32(x, m * (int64_t)d)) return SKV_EINVAL;
    if (m < 4 * (int64_t)nt) nt = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#endif
    for (i = 0; i < m; ++i) {
        const float *xr = x + i * (int64_t)d;
        uint8_t *cr = codes + i * (int64_t)(d / 2);
        uint16_t *hr = hs + i * (int64_t)G;
        int32_t g, t;
        double num = 0.0, den = 0.0, a1 = 0.0, uu;
        memset(cr, 0x88, (size_t)(d / 2));
        for (g = 0; g < G; ++g) {
            float amax = 0.0f, s;
            for (t = 0; t < 64; ++t) {
                float a = fabsf(xr[64 * g + t]);
                if (a > amax) amax = a;
            }
            s = group_step(amax, 1.0f);
            hr[g] = skv_f2h(s);
            (void)quant_group(xr, 64 * g, s, cr, 1);
        }
        for (g = 0; g < G; ++g) {
            const double s = (double)skv_h2f(hr[g]);
            double sa = 0.0;
            for (t = 0; t < 64; ++t) {
                const int32_t c = get_code(cr, 64 * g + t);
                const double xv = (double)xr[64 * g + t];
                num += xv * xv;
                den += (s * (double)c) * xv;
                sa += (double)(c < 0 ? -c : c);
            }
            a1 += s * sa;
        }
        uu = den != 0.0 ? num / den : 1.0;
        u[i] = (float)uu;
        l1[i] = (float)(fabs((double)u[i]) * a1 * (1.0 + 1e-6));
    }
    return SKV_OK;
}

static const float MSE_GRID[13] = {1.0f, 0.95f, 0.9f, 0.85f, 0.8f, 0.75f, 0.7f,
                                    0.65f, 0.6f, 0.55f, 0.5f, 0.45f, 0.4f};

int skv_quant_c6_vals(const float *x, int64_t m, int32_t d, uint8_t *codes, uint16_t *hs,
                        uint8_t *nz, int nthreads) {
    int64_t i;
    int nt = clamp_threads(nthreads);
    const int32_t G = d / 64;
    if (!x || !codes || !hs || !nz || m < 0 || bad_dim(d)) return SKV_EINVAL;
    if (!packable_f32(x, m * (int64_t)d)) return SKV_EINVAL;
    if (m < 4 * (int64_t)nt) nt = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#endif
    for (i = 0; i < m; ++i) {
        const float *xr = x + i * (int64_t)d;
        uint8_t *cr = codes + i * (int64_t)(d / 2);
        uint16_t *hr = hs + i * (int64_t)G;
        int32_t g, t, r, any = 0;
        memset(cr, 0x88, (size_t)(d / 2));
        for (g = 0; g < G; ++g) {
            float amax = 0.0f, best_s = 0.0f;
            double best_e = 0.0;
            for (t = 0; t < 64; ++t) {
                float a = fabsf(xr[64 * g + t]);
                if (a > amax) amax = a;
            }
            for (r = 0; r < 13; ++r) {
                float s = group_step(amax, MSE_GRID[r]);
                double e = quant_group(xr, 64 * g, s, cr, 0);
                if (r == 0 || e < best_e) {
                    best_e = e;
                    best_s = s;
                }
            }
            hr[g] = skv_f2h(best_s);
            (void)quant_group(xr, 64 * g, best_s, cr, 1);
        }
        for (t = 0; t < d / 2; ++t)
            if (cr[t] != 0x88) any = 1;
        nz[i] = (uint8_t)any;
    }
    return SKV_OK;
}

/* ================================================================== exact scores (fixed order)
 * c6: for each group g in order: a[0..3] += q_j (c_j - 8) over j = 64g + 4t + v (v = 0..3, t =
 * 0..15 in order); p_g = (a0 + a1) + (a2 + a3); acc += s_g * p_g; score = acc * u.
 * u4 (skv28h): 8 partial sums over the row, scale at the end.
 * bf16: 8 partial sums c[j mod 8] += q_j x_j, ((c0+c1)+(c2+c3))+((c4+c5)+(c6+c7)). */

static double c6_exact_g(const uint8_t *c, const float *sc, double u, const double *q, int32_t G) {
    double acc = 0.0;
    int32_t g, t;
#if !defined(SKV_FORCE_SCALAR) && defined(__AVX2__)
    const __m128i m4 = _mm_set1_epi32(15);
    const __m128i eig = _mm_set1_epi32(8);
    for (g = 0; g < G; ++g) {
        const uint8_t *cb = c + 64 * (g >> 1);
        const int sh = (g & 1) ? 4 : 0;
        const double *qg = q + 64 * g;
        __m256d va = _mm256_setzero_pd();
        double tmp[4];
        for (t = 0; t < 64; t += 4) {
            uint32_t w;
            __m128i vi;
            memcpy(&w, cb + t, 4);
            vi = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)w));
            if (sh) vi = _mm_srli_epi32(vi, 4);
            vi = _mm_sub_epi32(_mm_and_si128(vi, m4), eig);
            va = _mm256_add_pd(va, _mm256_mul_pd(_mm256_loadu_pd(qg + t), _mm256_cvtepi32_pd(vi)));
        }
        _mm256_storeu_pd(tmp, va);
        acc += (double)sc[g] * ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3]));
    }
    return acc * u;
#else
    for (g = 0; g < G; ++g) {
        const uint8_t *cb = c + 64 * (g >> 1);
        const int sh = (g & 1) ? 4 : 0;
        const double *qg = q + 64 * g;
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        for (t = 0; t < 64; t += 4) {
            a0 += qg[t] * (double)((int32_t)((cb[t] >> sh) & 15) - 8);
            a1 += qg[t + 1] * (double)((int32_t)((cb[t + 1] >> sh) & 15) - 8);
            a2 += qg[t + 2] * (double)((int32_t)((cb[t + 2] >> sh) & 15) - 8);
            a3 += qg[t + 3] * (double)((int32_t)((cb[t + 3] >> sh) & 15) - 8);
        }
        acc += (double)sc[g] * ((a0 + a1) + (a2 + a3));
    }
    return acc * u;
#endif
}

static void hs_to_f(const uint16_t *hs, int32_t G, float *out) {
    int32_t g = 0;
#if !defined(SKV_FORCE_SCALAR) && defined(__AVX512F__)
    for (; g + 16 <= G; g += 16)
        _mm512_storeu_ps(out + g, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(const void *)(hs + g))));
#endif
#if !defined(SKV_FORCE_SCALAR) && defined(__AVX2__) && defined(__F16C__)
    for (; g + 8 <= G; g += 8)
        _mm256_storeu_ps(out + g, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(hs + g))));
#endif
    for (; g < G; ++g) out[g] = skv_h2f(hs[g]);
}

double skv_c6_exact(const uint8_t *codes, const uint16_t *hs, float u, const double *q, int32_t d) {
    float sc[MAX_G];
    if (!codes || !hs || !q || bad_dim(d)) return NAN;
    hs_to_f(hs, d / 64, sc);
    return c6_exact_g(codes, sc, (double)u, q, d / 64);
}

static double u4_exact(const uint8_t *c, const double *qd, int32_t nb, double scale) {
    double a[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int32_t b, j, v;
    for (b = 0; b < nb; ++b) {
        const uint8_t *cb = c + 64 * b;
        const double *qb = qd + 128 * b;
        for (j = 0; j < 64; j += 4) {
            for (v = 0; v < 4; ++v) {
                a[v] += qb[j + v] * (double)((int32_t)(cb[j + v] & 0x0F) - 8);
                a[4 + v] += qb[64 + j + v] * (double)((int32_t)(cb[j + v] >> 4) - 8);
            }
        }
    }
    return (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))) * scale;
}

double skv_u4_exact(const uint8_t *codes, float scale, const double *q, int32_t d) {
    if (!codes || !q || bad_dim(d)) return NAN;
    return u4_exact(codes, q, d / 128, (double)scale);
}

static double odot8(const double *a, const double *b, int32_t d) {
    double c[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int32_t j, v;
    for (j = 0; j + 8 <= d; j += 8)
        for (v = 0; v < 8; ++v) c[v] += a[j + v] * b[j + v];
    for (; j < d; ++j) c[j % 8] += a[j] * b[j];
    return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]));
}

static double bf16_exact(const uint16_t *row, const double *q, int32_t d) {
    double c[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int32_t j, v;
    for (j = 0; j + 8 <= d; j += 8)
        for (v = 0; v < 8; ++v) c[v] += q[j + v] * bf2d(row[j + v]);
    return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]));
}

double skv_bf16_exact(const uint16_t *row, const double *q, int32_t d) {
    if (!row || !q || bad_dim(d)) return NAN;
    return bf16_exact(row, q, d);
}

static double f32_exact(const float *row, const double *q, int32_t d) {
    double c[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int32_t j, v;
    for (j = 0; j + 8 <= d; j += 8)
        for (v = 0; v < 8; ++v) c[v] += q[j + v] * (double)row[j + v];
    for (; j < d; ++j) c[j % 8] += q[j] * (double)row[j];
    return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]));
}

/* ================================================================== integer kernels */

/* per-query lane offsets of the c6 kernel: off[g][lane] = -8 * (sum of q8 over the lane's
 * elements of group g); lanes: AVX-512 16 x 4 elements, AVX2 8 x (4 + 4 at +32), scalar 1 x 64 */
#if SKV_PATH == 2
#define C6_LANES 16
#elif SKV_PATH == 1
#define C6_LANES 8
#else
#define C6_LANES 1
#endif

static void c6_offsets(const int8_t *q8, int32_t G, int32_t *off) {
    int32_t g, l, i;
    for (g = 0; g < G; ++g) {
        const int8_t *qg = q8 + 64 * g;
        for (l = 0; l < C6_LANES; ++l) {
            int32_t s = 0;
#if SKV_PATH == 2
            for (i = 0; i < 4; ++i) s += qg[4 * l + i];
#elif SKV_PATH == 1
            for (i = 0; i < 4; ++i) s += qg[4 * l + i] + qg[32 + 4 * l + i];
#else
            (void)l;
            for (i = 0; i < 64; ++i) s += qg[i];
#endif
            off[g * C6_LANES + l] = -8 * s;
        }
    }
}

/* approximate dot sum_g s_g sum_j (c_j - 8) q8_j (float32), sc = row scales as float */
static float c6_dot(const uint8_t *c, const float *sc, const int8_t *q8, const int32_t *off, int32_t nb) {
#if SKV_PATH == 2
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
    int32_t b;
    for (b = 0; b < nb; ++b) {
        const __m512i x = _mm512_loadu_si512((const void *)(c + 64 * b));
        const __m512i lo = _mm512_and_si512(x, m4);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m4);
        const __m512i dl = _mm512_dpbusd_epi32(_mm512_loadu_si512((const void *)(off + 32 * b)), lo,
                                               _mm512_loadu_si512((const void *)(q8 + 128 * b)));
        const __m512i dh = _mm512_dpbusd_epi32(_mm512_loadu_si512((const void *)(off + 32 * b + 16)), hi,
                                               _mm512_loadu_si512((const void *)(q8 + 128 * b + 64)));
        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dl), _mm512_set1_ps(sc[2 * b]), f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dh), _mm512_set1_ps(sc[2 * b + 1]), f1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(f0, f1));
#elif SKV_PATH == 1
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
    int32_t b;
    for (b = 0; b < nb; ++b) {
        const __m256i x0 = _mm256_loadu_si256((const __m256i *)(const void *)(c + 64 * b));
        const __m256i x1 = _mm256_loadu_si256((const __m256i *)(const void *)(c + 64 * b + 32));
        const int8_t *qb = q8 + 128 * b;
        __m256i dl = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(x0, m4),
                                                   _mm256_loadu_si256((const __m256i *)(const void *)qb)), ones),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(x1, m4),
                                                   _mm256_loadu_si256((const __m256i *)(const void *)(qb + 32))), ones));
        __m256i dh = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x0, 4), m4),
                                                   _mm256_loadu_si256((const __m256i *)(const void *)(qb + 64))), ones),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x1, 4), m4),
                                                   _mm256_loadu_si256((const __m256i *)(const void *)(qb + 96))), ones));
        dl = _mm256_add_epi32(dl, _mm256_loadu_si256((const __m256i *)(const void *)(off + 16 * b)));
        dh = _mm256_add_epi32(dh, _mm256_loadu_si256((const __m256i *)(const void *)(off + 16 * b + 8)));
        f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dl), _mm256_set1_ps(sc[2 * b]), f0);
        f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dh), _mm256_set1_ps(sc[2 * b + 1]), f1);
    }
    {
        __m256 f = _mm256_add_ps(f0, f1);
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(f), _mm256_extractf128_ps(f, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
        return _mm_cvtss_f32(h);
    }
#else
    float f = 0.0f;
    int32_t g, j;
    for (g = 0; g < 2 * nb; ++g) {
        const uint8_t *cb = c + 64 * (g >> 1);
        const int sh = (g & 1) ? 4 : 0;
        const int8_t *qg = q8 + 64 * g;
        int32_t dot = off[g];
        for (j = 0; j < 64; ++j) dot += (int32_t)((cb[j] >> sh) & 15) * (int32_t)qg[j];
        f += sc[g] * (float)dot;
    }
    return f;
#endif
}

/* skv28h's int8 x u4 dot (no offset) */
static int32_t dot1_u4s8(const uint8_t *c, const int8_t *q8, int32_t nb) {
#if SKV_PATH == 2
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    int32_t b;
    for (b = 0; b < nb; ++b) {
        __m512i x = _mm512_loadu_si512((const void *)(c + 64 * b));
        a0 = _mm512_dpbusd_epi32(a0, _mm512_and_si512(x, m4), _mm512_loadu_si512((const void *)(q8 + 128 * b)));
        a1 = _mm512_dpbusd_epi32(a1, _mm512_and_si512(_mm512_srli_epi16(x, 4), m4),
                                 _mm512_loadu_si512((const void *)(q8 + 128 * b + 64)));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
#elif SKV_PATH == 1
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    int32_t b, h;
    for (b = 0; b < nb; ++b) {
        for (h = 0; h < 2; ++h) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(c + 64 * b + 32 * h));
            __m256i ql = _mm256_loadu_si256((const __m256i *)(const void *)(q8 + 128 * b + 32 * h));
            __m256i qh = _mm256_loadu_si256((const __m256i *)(const void *)(q8 + 128 * b + 64 + 32 * h));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(x, m4), ql), ones));
            acc = _mm256_add_epi32(
                acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), m4), qh), ones));
        }
    }
    {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return _mm_cvtsi128_si32(s);
    }
#else
    int32_t b, j, acc = 0;
    for (b = 0; b < nb; ++b) {
        const uint8_t *cb = c + 64 * b;
        const int8_t *qb = q8 + 128 * b;
        for (j = 0; j < 64; ++j) {
            acc += (int32_t)(cb[j] & 0x0F) * (int32_t)qb[j];
            acc += (int32_t)(cb[j] >> 4) * (int32_t)qb[64 + j];
        }
    }
    return acc;
#endif
}

/* bf16 row x float32 query (approximate, float32 accumulation) */
static float bf16_dot(const uint16_t *row, const float *qf, int32_t d) {
#if SKV_PATH == 2
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    int32_t j;
    for (j = 0; j < d; j += 32) {
        __m512i r0 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(const void *)(row + j))), 16);
        __m512i r1 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(const void *)(row + j + 16))), 16);
        a0 = _mm512_fmadd_ps(_mm512_castsi512_ps(r0), _mm512_loadu_ps(qf + j), a0);
        a1 = _mm512_fmadd_ps(_mm512_castsi512_ps(r1), _mm512_loadu_ps(qf + j + 16), a1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
#elif SKV_PATH == 1
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int32_t j;
    for (j = 0; j < d; j += 16) {
        __m256i r0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(row + j))), 16);
        __m256i r1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(row + j + 8))), 16);
        a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(r0), _mm256_loadu_ps(qf + j), a0);
        a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(r1), _mm256_loadu_ps(qf + j + 8), a1);
    }
    {
        __m256 f = _mm256_add_ps(a0, a1);
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(f), _mm256_extractf128_ps(f, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
        return _mm_cvtss_f32(h);
    }
#else
    float a = 0.0f;
    int32_t j;
    for (j = 0; j < d; ++j) a += (float)bf2d(row[j]) * qf[j];
    return a;
#endif
}

int skv_c6_approx(const uint8_t *codes, const uint16_t *hs, float u, float l1, const double *q,
                    int32_t d, double *approx, double *bound) {
    float sc[MAX_G];
    int8_t *q8;
    int32_t *off, qsum;
    double sq;
    if (!codes || !hs || !q || !approx || !bound || bad_dim(d)) return SKV_EINVAL;
    q8 = (int8_t *)amalloc((size_t)d + 64);
    off = (int32_t *)amalloc((size_t)(d / 64) * C6_LANES * sizeof(int32_t));
    if (!q8 || !off) {
        free(q8);
        free(off);
        return SKV_ENOMEM;
    }
    if (skv_quantize_query(q, d, q8, &sq, &qsum) != SKV_OK) {
        free(q8);
        free(off);
        return SKV_EINVAL;
    }
    c6_offsets(q8, d / 64, off);
    hs_to_f(hs, d / 64, sc);
    *approx = sq * (double)u * (double)c6_dot(codes, sc, q8, off, d / 128);
    *bound = sq * (double)l1 * (0.5 + C6_REL) + C6_ABS;
    free(q8);
    free(off);
    return SKV_OK;
}

/* ================================================================== selection helpers */

static int better(double ea, int64_t ra, double eb, int64_t rb) { return ea > eb || (ea == eb && ra < rb); }

static float kth_largest(const float *x, int64_t n, int32_t k, float *heap) {
    int64_t i;
    int32_t h = 0;
    for (i = 0; i < n; ++i) {
        float v = x[i];
        if (h < k) {
            int32_t c = h++;
            heap[c] = v;
            while (c > 0) {
                int32_t pa = (c - 1) / 2;
                float tmp;
                if (heap[pa] <= heap[c]) break;
                tmp = heap[pa];
                heap[pa] = heap[c];
                heap[c] = tmp;
                c = pa;
            }
        } else if (v > heap[0]) {
            int32_t c = 0;
            heap[0] = v;
            for (;;) {
                int32_t l = 2 * c + 1, r = l + 1, s = c;
                float tmp;
                if (l < h && heap[l] < heap[s]) s = l;
                if (r < h && heap[r] < heap[s]) s = r;
                if (s == c) break;
                tmp = heap[s];
                heap[s] = heap[c];
                heap[c] = tmp;
                c = s;
            }
        }
    }
    return heap[0];
}

/* the n best of score[idx[0..m)] (higher score, ties to the lower idx) -> sel (sorted by idx) */
static int32_t select_best(const float *score, const int32_t *idx, int32_t m, int32_t n, int32_t *sel) {
    int32_t h = 0, l, i;
#define SKV_WORSE(a, b) (score[a] < score[b] || (score[a] == score[b] && (a) > (b)))
    for (l = 0; l < m; ++l) {
        const int32_t v = idx ? idx[l] : l;
        if (h < n) {
            int32_t c = h++;
            sel[c] = v;
            while (c > 0) {
                int32_t pa = (c - 1) / 2, tmp;
                if (!SKV_WORSE(sel[c], sel[pa])) break;
                tmp = sel[pa];
                sel[pa] = sel[c];
                sel[c] = tmp;
                c = pa;
            }
        } else if (SKV_WORSE(sel[0], v)) {
            int32_t c = 0;
            sel[0] = v;
            for (;;) {
                int32_t lc = 2 * c + 1, rc = lc + 1, sm = c, tmp;
                if (lc < h && SKV_WORSE(sel[lc], sel[sm])) sm = lc;
                if (rc < h && SKV_WORSE(sel[rc], sel[sm])) sm = rc;
                if (sm == c) break;
                tmp = sel[sm];
                sel[sm] = sel[c];
                sel[c] = tmp;
                c = sm;
            }
        }
    }
#undef SKV_WORSE
    for (i = 1; i < h; ++i) {
        int32_t v = sel[i], j = i - 1;
        while (j >= 0 && sel[j] > v) {
            sel[j + 1] = sel[j];
            --j;
        }
        sel[j + 1] = v;
    }
    return h;
}

static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}


/* ================================================================== atomics */
#define LOAD_ACQ(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define LOAD_RLX(p) __atomic_load_n((p), __ATOMIC_RELAXED)
#define STORE_REL(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)

#define TOPK_MAX SKV_MAX_ROUTE
#define TOPK_LIST (SKV_MAX_ROUTE + 1) /* per-thread exact top-(k + 1): routes + the margin runner-up */
#define NSEC SKV_SHARD_NSEC
#define NEXT SKV_SHARD_NEXT
#define NSEC_ALL (SKV_SHARD_NSEC + SKV_SHARD_NEXT) /* base sections 0..30, extension 31..34 */

/* ================================================================== engine and session state */

typedef struct {
    int64_t cap;
    int32_t scw_stride, scw_slots;
    double *qd, *acc;
    int8_t *q8;
    int32_t *off;
    const uint8_t **ptr;
    const uint16_t **hsp;
    int64_t *row;
    float *u, *l1;
    int64_t *cidx;
    float *clb, *cub;
    double *cex;
    float *scw; /* [scw_slots][scw_stride] per-thread row-scale scratch */
    int64_t thr_cnt[MAX_THREADS];
} lwork;

/* append tier: fixed capacity, written by one writer at a time (engine mutex), read lock-free.
 * Publication: a fact / entity is fully written, then its chain head and count are release-stored;
 * readers acquire the counts once per step (a snapshot) and the chain heads when they walk them. */
typedef struct {
    int64_t cap_f, cap_e;
    int64_t n_f, n_e; /* published counts (atomic) */
    uint8_t *ent_codes;
    uint16_t *ent_hs;
    float *ent_u, *ent_l1;
    int64_t *ent_head;  /* [cap_e] newest fact of an appended entity (atomic), -1 */
    int64_t *base_head; /* [n_ent] newest appended fact of a base entity (atomic), -1 */
    int64_t *fact_ent;
    int32_t *fact_rel;
    int64_t *fact_next;
    uint8_t *key_codes; /* [cap_f][L][kpf][d/2] */
    uint16_t *key_hs;   /* [cap_f][L][kpf][Gd] */
    float *key_u, *key_l1;
    uint8_t *val_codes; /* [cap_f][L][vpf][d/2] */
    uint16_t *val_hs;   /* [cap_f][L][vpf][Gd] */
    uint8_t *val_nz;    /* [cap_f][L][vpf] */
} app_tier;

struct skv_engine {
    skv_geom g;
    skv_arrays a;
    int64_t KR, VR, W;
    int32_t Gd, Gg;
    int64_t dead_words;
    uint64_t *dead; /* tombstones (atomic bit ops), n_facts + cap_f bits */
    int64_t n_dead; /* atomic */
    int32_t *ent_live; /* live facts per entity (atomic), n_ent + cap_e */
    skv_preset presets[SKV_N_PRESETS];
    app_tier app;
    pthread_mutex_t mu;
    int mu_ok;
    /* shard */
    void *map;
    size_t map_len;
    int fd;
    int64_t gate_off, gate_len, kv_off, kv_len;
    int64_t sec_off[NSEC_ALL], sec_len[NSEC_ALL];
    uint64_t sec_hash[NSEC_ALL];
    int32_t shard_version;
};

struct skv_session {
    const skv_engine *eng;
    int32_t n_layers; /* of the engine the workspaces were built for (free never touches eng) */
    int32_t top_k, n_route;
    int64_t route[TOPK_MAX];
    double route_s[TOPK_MAX];
    int64_t turn, tokens;
    /* v2: carry-over (begin_turn) and the allowed-entity filter */
    int32_t n_carry, turn_named;
    int64_t carry[TOPK_MAX];
    double carry_s[TOPK_MAX];
    int32_t allow_mode;   /* SKV_ALLOW_* */
    int64_t allow_n, allow_cap_bits;
    int64_t *allow_ids;   /* sorted unique */
    uint64_t *allow_bits; /* [allow_cap_bits / 64] */
    /* THRESH state (allocated on first use) */
    int64_t ent_cap;
    uint64_t *open;
    int64_t *list;
    int64_t n;
    int64_t *found;
    /* stage-1 workspace */
    int32_t maxlists;
    double *gq;
    int8_t *gq8;
    int32_t *goff;
    float *gqf;
    double gqn;
    float *cs1, *cs2;
    int32_t *sel1, *sel2, *cand2;
    int64_t *seg_a, *seg_b, *seg_pref;
    int64_t seg_cap; /* seg_a / seg_b entries (seg_pref: + 1) */
    float *scw;
    int32_t scw_stride;
    int64_t thr_cnt[MAX_THREADS];
    int32_t thr_n[MAX_THREADS];
    double thr_s[MAX_THREADS][TOPK_LIST];
    int64_t thr_id[MAX_THREADS][TOPK_LIST];
    double mg_s[MAX_THREADS * TOPK_LIST + TOPK_LIST];
    int64_t mg_id[MAX_THREADS * TOPK_LIST + TOPK_LIST];
    /* stage-2 workspace ([n_rel + n_dec]) */
    double *rq;
    int8_t *rq8;
    double *rex;
    uint8_t *rdone;
    float *rlb, *rub;
    uint8_t *ropen;
    /* stage-3 workspace */
    int64_t *cand;
    int64_t cand_cap;
    lwork *lw;  /* [n_layers], SMALL_ROWS rows each */
    lwork *big; /* every row, allocated on first use */
};

static void lwork_free(lwork *w) {
    if (!w) return;
    free(w->qd);
    free(w->acc);
    free(w->q8);
    free(w->off);
    free((void *)w->ptr);
    free((void *)w->hsp);
    free(w->row);
    free(w->u);
    free(w->l1);
    free(w->cidx);
    free(w->clb);
    free(w->cub);
    free(w->cex);
    free(w->scw);
}

static int lwork_init(lwork *w, int64_t cap, int32_t d, int32_t slots) {
    memset(w, 0, sizeof(*w));
    if (cap < 1) cap = 1;
    w->cap = cap;
    w->scw_stride = ((d / 64) + 15) & ~15;
    w->scw_slots = slots;
    w->qd = (double *)amalloc((size_t)d * sizeof(double));
    w->acc = (double *)amalloc((size_t)d * sizeof(double));
    w->q8 = (int8_t *)amalloc((size_t)d + 64);
    w->off = (int32_t *)amalloc((size_t)(d / 64) * C6_LANES * sizeof(int32_t) + 64);
    w->ptr = (const uint8_t **)amalloc((size_t)cap * sizeof(uint8_t *));
    w->hsp = (const uint16_t **)amalloc((size_t)cap * sizeof(uint16_t *));
    w->row = (int64_t *)amalloc((size_t)cap * sizeof(int64_t));
    w->u = (float *)amalloc((size_t)cap * sizeof(float));
    w->l1 = (float *)amalloc((size_t)cap * sizeof(float));
    w->cidx = (int64_t *)amalloc((size_t)cap * sizeof(int64_t));
    w->clb = (float *)amalloc((size_t)cap * sizeof(float));
    w->cub = (float *)amalloc((size_t)cap * sizeof(float));
    w->cex = (double *)amalloc((size_t)cap * sizeof(double));
    w->scw = (float *)amalloc((size_t)slots * (size_t)w->scw_stride * sizeof(float));
    if (!w->qd || !w->acc || !w->q8 || !w->off || !w->ptr || !w->hsp || !w->row || !w->u || !w->l1 ||
        !w->cidx || !w->clb || !w->cub || !w->cex || !w->scw) {
        lwork_free(w);
        memset(w, 0, sizeof(*w));
        return SKV_ENOMEM;
    }
    return SKV_OK;
}

static void app_free(app_tier *t) {
    free(t->ent_codes);
    free(t->ent_hs);
    free(t->ent_u);
    free(t->ent_l1);
    free(t->ent_head);
    free(t->base_head);
    free(t->fact_ent);
    free(t->fact_rel);
    free(t->fact_next);
    free(t->key_codes);
    free(t->key_hs);
    free(t->key_u);
    free(t->key_l1);
    free(t->val_codes);
    free(t->val_hs);
    free(t->val_nz);
    memset(t, 0, sizeof(*t));
}

void skv_free(skv_engine *e) {
    if (!e) return;
    app_free(&e->app);
    free(e->dead);
    free(e->ent_live);
    if (e->mu_ok) pthread_mutex_destroy(&e->mu);
    if (e->map) munmap(e->map, e->map_len);
    if (e->fd >= 0) close(e->fd);
    free(e);
}

static int geom_ok(const skv_geom *g) {
    if (bad_dim(g->d) || bad_dim(g->d_gate) || bad_dim(g->d_rel)) return 0;
    if (g->d / 64 > MAX_G || g->d_gate / 64 > MAX_G) return 0;
    if (g->n_layers < 1 || g->n_layers > 64 || g->n_arena < 1 || g->n_arena > g->n_layers) return 0;
    if (g->kpf < 1 || g->kpf > 16 || !(g->vpf == g->kpf || g->vpf == 1)) return 0;
    if (g->ent_fmt != SKV_ENT_C6 && g->ent_fmt != SKV_ENT_BF16) return 0;
    if (g->n_facts < 1 || g->n_facts > ((int64_t)1 << 31) / 16) return 0;
    if (g->n_ent < 1 || g->n_ent > g->n_facts) return 0;
    if (g->n_rel < 1 || g->n_rel > (1 << 20)) return 0;
    if (g->n_coarse < 0 || g->n_fine < 0 || (g->n_coarse == 0) != (g->n_fine == 0)) return 0;
    if (g->n_fine < g->n_coarse || g->n_fine > (1 << 22)) return 0; /* v2: lists may be empty, n_fine > n_ent ok */
    if (g->w_rank < 0 || g->w_rank > 64 || (g->has_wdiag != 0 && g->has_wdiag != 1)) return 0;
    if (g->view_shift < 0 || g->view_shift >= g->n_facts) return 0;
    if (g->n_dec < 0 || g->n_dec > SKV_MAX_DEC || (g->has_rel_veto != 0 && g->has_rel_veto != 1)) return 0;
    return 1;
}

/* validates every index array against the geometry; returns the tombstone count (>= 0) or -1 */
static int64_t arrays_ok(const skv_geom *g, const skv_arrays *a) {
    const int64_t E = g->n_ent, F = g->n_facts, VR = F * g->vpf, W = (VR + 63) / 64;
    int64_t i, ar, nd = 0;
    if (g->ent_fmt == SKV_ENT_C6 && (!a->ent_codes || !a->ent_u)) return -1;
    if (!a->ent_hs || !a->ent_l1 || !a->ent_fact_off || !a->rel_codes || !a->rel_scale || !a->rel_l1 ||
        !a->rel_gram || !a->fact_rel || !a->fact_ent || !a->key_codes || !a->key_hs || !a->key_u ||
        !a->key_l1 || !a->val_nz || !a->val_rank || !a->val_base)
        return -1;
    if (g->has_wdiag && !a->w_diag) return -1;
    if (g->w_rank > 0 && !a->w_u) return -1;
    if (g->n_dec > 0 && (!a->dec_codes || !a->dec_scale || !a->dec_l1)) return -1;
    if (g->has_rel_veto) {
        if (!a->rel_veto) return -1;
        for (i = 0; i < (int64_t)g->n_rel * SKV_VT_COLS; ++i)
            if (a->rel_veto[i] != a->rel_veto[i]) return -1; /* NaN */
    }
    if (g->n_coarse > 0 && (!a->c1_codes || !a->c1_scale || !a->c1_l1 || !a->c1_off || !a->c2_codes ||
                            !a->c2_scale || !a->c2_l1 || !a->c2_off))
        return -1;
    if (a->ent_fact_off[0] != 0 || a->ent_fact_off[E] != F) return -1;
    for (i = 0; i < E; ++i)
        if (a->ent_fact_off[i + 1] <= a->ent_fact_off[i]) return -1; /* every entity owns >= 1 fact */
    for (i = 0; i < F; ++i) {
        const int32_t r = a->fact_rel[i], en = a->fact_ent[i];
        if (r < 0 || r >= g->n_rel || en < 0 || en >= E) return -1;
        if (i < a->ent_fact_off[en] || i >= a->ent_fact_off[en + 1]) return -1;
    }
    if (g->n_coarse > 0) {
        if (a->c1_off[0] != 0 || a->c1_off[g->n_coarse] != g->n_fine) return -1;
        for (i = 0; i < g->n_coarse; ++i)
            if (a->c1_off[i + 1] <= a->c1_off[i]) return -1;
        if (a->c2_off[0] != 0 || a->c2_off[g->n_fine] != E) return -1;
        for (i = 0; i < g->n_fine; ++i) /* v2: fine lists may be empty (compacted banks) */
            if (a->c2_off[i + 1] < a->c2_off[i]) return -1;
    }
    if (a->val_base[0] != 0) return -1;
    for (ar = 0; ar < g->n_arena; ++ar) {
        int64_t cnt = 0;
        const uint64_t *nz = a->val_nz + ar * W;
        const int64_t *rk = a->val_rank + ar * W;
        for (i = 0; i < W; ++i) {
            if (rk[i] != cnt) return -1;
            if (i == W - 1 && (VR & 63) != 0 && (nz[i] >> (VR & 63)) != 0) return -1;
            cnt += SKV_POPC(nz[i]);
        }
        if (a->val_base[ar + 1] != a->val_base[ar] + cnt) return -1;
    }
    if (a->val_base[g->n_arena] > 0 && (!a->val_codes || !a->val_hs)) return -1;
    if (a->dead) {
        const int64_t DW = (F + 63) / 64;
        for (i = 0; i < DW; ++i) nd += SKV_POPC(a->dead[i]);
        if ((F & 63) != 0 && (a->dead[DW - 1] >> (F & 63)) != 0) return -1;
    }
    return nd;
}

static void presets_default(skv_engine *e) {
    int i;
    for (i = 0; i < SKV_N_PRESETS; ++i) {
        e->presets[i].nprobe1 = 0;
        e->presets[i].nprobe2 = 0;
        e->presets[i].target = i == SKV_PRESET_EXACT ? 1.0f : 0.0f;
        e->presets[i].recall = i == SKV_PRESET_EXACT ? 1.0f : -1.0f;
    }
}

skv_engine *skv_new(const skv_geom *g, const skv_arrays *a, int *err) {
    skv_engine *e;
    int64_t nd;
    if (err) *err = SKV_EINVAL;
    if (!g || !a || !geom_ok(g)) return NULL;
    nd = arrays_ok(g, a);
    if (nd < 0) return NULL;
    if (err) *err = SKV_ENOMEM;
    e = (skv_engine *)calloc(1, sizeof(skv_engine));
    if (!e) return NULL;
    e->fd = -1;
    e->g = *g;
    e->a = *a;
    e->a.dead = NULL; /* copied below */
    e->KR = g->n_facts * g->kpf;
    e->VR = g->n_facts * g->vpf;
    e->W = (e->VR + 63) / 64;
    e->Gd = g->d / 64;
    e->Gg = g->d_gate / 64;
    e->dead_words = (g->n_facts + 63) / 64;
    e->dead = (uint64_t *)calloc((size_t)e->dead_words, sizeof(uint64_t));
    if (!e->dead) {
        skv_free(e);
        return NULL;
    }
    if (a->dead) memcpy(e->dead, a->dead, (size_t)e->dead_words * sizeof(uint64_t));
    e->n_dead = nd;
    if (!g->has_rel_veto) e->a.rel_veto = NULL;
    if (g->n_dec == 0) {
        e->a.dec_codes = NULL;
        e->a.dec_scale = NULL;
        e->a.dec_l1 = NULL;
    }
    e->ent_live = (int32_t *)calloc((size_t)g->n_ent, sizeof(int32_t));
    if (!e->ent_live) {
        skv_free(e);
        return NULL;
    }
    {
        int64_t en, f;
        for (en = 0; en < g->n_ent; ++en) {
            int32_t c = 0;
            for (f = a->ent_fact_off[en]; f < a->ent_fact_off[en + 1]; ++f)
                c += (int32_t)(1u - (uint32_t)((e->dead[f >> 6] >> (f & 63)) & 1u));
            e->ent_live[en] = c;
        }
    }
    if (pthread_mutex_init(&e->mu, NULL) != 0) {
        skv_free(e);
        return NULL;
    }
    e->mu_ok = 1;
    presets_default(e);
    if (err) *err = SKV_OK;
    return e;
}

int skv_geometry(const skv_engine *e, skv_geom *g) {
    if (!e || !g) return SKV_EINVAL;
    *g = e->g;
    return SKV_OK;
}

int64_t skv_view_fact(const skv_engine *e, int32_t layer, int64_t f) {
    int64_t rot;
    if (!e || layer < 0 || layer >= e->g.n_layers || f < 0 || f >= e->g.n_facts) return -1;
    rot = ((int64_t)(layer / e->g.n_arena) * e->g.view_shift) % e->g.n_facts;
    return (f + rot) % e->g.n_facts;
}

static int64_t app_nf(const skv_engine *e) { return e->app.cap_f > 0 ? LOAD_ACQ(&e->app.n_f) : 0; }
static int64_t app_ne(const skv_engine *e) { return e->app.cap_e > 0 ? LOAD_ACQ(&e->app.n_e) : 0; }

int skv_counts(const skv_engine *e, int64_t *n_facts, int64_t *n_ent, int64_t *n_dead) {
    if (!e) return SKV_EINVAL;
    if (n_facts) *n_facts = e->g.n_facts + app_nf(e);
    if (n_ent) *n_ent = e->g.n_ent + app_ne(e);
    if (n_dead) *n_dead = LOAD_ACQ(&e->n_dead);
    return SKV_OK;
}

int skv_fact_info(const skv_engine *e, int64_t f, int64_t *ent, int32_t *rel) {
    int64_t nf;
    if (!e) return SKV_EINVAL;
    nf = app_nf(e);
    if (f < 0 || f >= e->g.n_facts + nf) return SKV_ERANGE;
    if (f < e->g.n_facts) {
        if (ent) *ent = e->a.fact_ent[f];
        if (rel) *rel = e->a.fact_rel[f];
    } else {
        if (ent) *ent = e->app.fact_ent[f - e->g.n_facts];
        if (rel) *rel = e->app.fact_rel[f - e->g.n_facts];
    }
    return SKV_OK;
}

static int fact_dead(const skv_engine *e, int64_t f) {
    return (int)((LOAD_ACQ(&e->dead[f >> 6]) >> (f & 63)) & 1u);
}

/* entity of any published fact id */
static int64_t fact_entity(const skv_engine *e, int64_t f) {
    return f < e->g.n_facts ? (int64_t)e->a.fact_ent[f] : e->app.fact_ent[f - e->g.n_facts];
}

static int ent_is_live(const skv_engine *e, int64_t en) { return LOAD_RLX(&e->ent_live[en]) > 0; }

int64_t skv_entity_live(const skv_engine *e, int64_t en) {
    if (!e) return SKV_EINVAL;
    if (en < 0 || en >= e->g.n_ent + app_ne(e)) return SKV_ERANGE;
    return (int64_t)LOAD_ACQ(&e->ent_live[en]);
}

int skv_tombstone_fact(skv_engine *e, int64_t f) {
    uint64_t bit, old;
    if (!e) return SKV_EINVAL;
    if (f < 0 || f >= e->g.n_facts + app_nf(e)) return SKV_ERANGE;
    bit = (uint64_t)1 << (f & 63);
    old = __atomic_fetch_or(&e->dead[f >> 6], bit, __ATOMIC_ACQ_REL);
    if (!(old & bit)) {
        __atomic_fetch_add(&e->n_dead, 1, __ATOMIC_RELAXED);
        __atomic_fetch_sub(&e->ent_live[fact_entity(e, f)], 1, __ATOMIC_ACQ_REL);
    }
    return SKV_OK;
}

int skv_restore_fact(skv_engine *e, int64_t f) {
    uint64_t bit, old;
    if (!e) return SKV_EINVAL;
    if (f < 0 || f >= e->g.n_facts + app_nf(e)) return SKV_ERANGE;
    bit = (uint64_t)1 << (f & 63);
    old = __atomic_fetch_and(&e->dead[f >> 6], ~bit, __ATOMIC_ACQ_REL);
    if (old & bit) {
        __atomic_fetch_sub(&e->n_dead, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&e->ent_live[fact_entity(e, f)], 1, __ATOMIC_ACQ_REL);
    }
    return SKV_OK;
}

int skv_is_dead(const skv_engine *e, int64_t f) {
    if (!e) return SKV_EINVAL;
    if (f < 0 || f >= e->g.n_facts + app_nf(e)) return SKV_ERANGE;
    return fact_dead(e, f);
}

/* ------------------------------------------------------------------ append tier */
int skv_reserve_append(skv_engine *e, int64_t max_facts, int64_t max_entities) {
    app_tier *t;
    int64_t i, L, kpf, vpf, d, Gd, dw;
    uint64_t *nd;
    if (!e || max_facts < 0 || max_entities < 0) return SKV_EINVAL;
    if (e->app.cap_f > 0 || e->app.cap_e > 0) return SKV_ESTATE;
    if (max_facts == 0 && max_entities == 0) return SKV_OK;
    if (max_entities > 0 && e->g.ent_fmt != SKV_ENT_C6) return SKV_EINVAL;
    if (max_facts > ((int64_t)1 << 31) / 16 - e->g.n_facts || max_entities > ((int64_t)1 << 30)) return SKV_EINVAL;
    if (max_entities > 0) {
        int32_t *nl = (int32_t *)calloc((size_t)(e->g.n_ent + max_entities), sizeof(int32_t));
        if (!nl) return SKV_ENOMEM;
        memcpy(nl, e->ent_live, (size_t)e->g.n_ent * sizeof(int32_t));
        free(e->ent_live);
        e->ent_live = nl;
    }
    t = &e->app;
    L = e->g.n_layers;
    kpf = e->g.kpf;
    vpf = e->g.vpf;
    d = e->g.d;
    Gd = e->Gd;
    if (max_entities > 0) {
        const int64_t dg = e->g.d_gate;
        t->ent_codes = (uint8_t *)amalloc((size_t)(max_entities * (dg / 2)));
        t->ent_hs = (uint16_t *)amalloc((size_t)(max_entities * e->Gg) * 2);
        t->ent_u = (float *)amalloc((size_t)max_entities * 4);
        t->ent_l1 = (float *)amalloc((size_t)max_entities * 4);
        t->ent_head = (int64_t *)amalloc((size_t)max_entities * 8);
        if (!t->ent_codes || !t->ent_hs || !t->ent_u || !t->ent_l1 || !t->ent_head) goto oom;
        for (i = 0; i < max_entities; ++i) t->ent_head[i] = -1;
    }
    if (max_facts > 0) {
        t->base_head = (int64_t *)amalloc((size_t)e->g.n_ent * 8);
        t->fact_ent = (int64_t *)amalloc((size_t)max_facts * 8);
        t->fact_rel = (int32_t *)amalloc((size_t)max_facts * 4);
        t->fact_next = (int64_t *)amalloc((size_t)max_facts * 8);
        t->key_codes = (uint8_t *)amalloc((size_t)(max_facts * L * kpf * (d / 2)));
        t->key_hs = (uint16_t *)amalloc((size_t)(max_facts * L * kpf * Gd) * 2);
        t->key_u = (float *)amalloc((size_t)(max_facts * L * kpf) * 4);
        t->key_l1 = (float *)amalloc((size_t)(max_facts * L * kpf) * 4);
        t->val_codes = (uint8_t *)amalloc((size_t)(max_facts * L * vpf * (d / 2)));
        t->val_hs = (uint16_t *)amalloc((size_t)(max_facts * L * vpf * Gd) * 2);
        t->val_nz = (uint8_t *)amalloc((size_t)(max_facts * L * vpf));
        if (!t->base_head || !t->fact_ent || !t->fact_rel || !t->fact_next || !t->key_codes || !t->key_hs ||
            !t->key_u || !t->key_l1 || !t->val_codes || !t->val_hs || !t->val_nz)
            goto oom;
        for (i = 0; i < e->g.n_ent; ++i) t->base_head[i] = -1;
        dw = (e->g.n_facts + max_facts + 63) / 64;
        nd = (uint64_t *)calloc((size_t)dw, sizeof(uint64_t));
        if (!nd) goto oom;
        memcpy(nd, e->dead, (size_t)e->dead_words * sizeof(uint64_t));
        free(e->dead);
        e->dead = nd;
        e->dead_words = dw;
    }
    t->n_f = 0;
    t->n_e = 0;
    t->cap_f = max_facts;
    t->cap_e = max_entities;
    return SKV_OK;
oom:
    app_free(t);
    return SKV_ENOMEM;
}

int64_t skv_append_entity(skv_engine *e, const float *key) {
    app_tier *t;
    int64_t j;
    int rc;
    if (!e || !key) return SKV_EINVAL;
    t = &e->app;
    if (t->cap_e == 0) return SKV_ESTATE;
    if (!packable_f32(key, e->g.d_gate)) return SKV_EINVAL;
    pthread_mutex_lock(&e->mu);
    j = LOAD_RLX(&t->n_e);
    if (j >= t->cap_e) {
        pthread_mutex_unlock(&e->mu);
        return SKV_EFULL;
    }
    rc = skv_quant_c6_keys(key, 1, e->g.d_gate, t->ent_codes + j * (int64_t)(e->g.d_gate / 2),
                           t->ent_hs + j * (int64_t)e->Gg, t->ent_u + j, t->ent_l1 + j, 1);
    if (rc != SKV_OK) {
        pthread_mutex_unlock(&e->mu);
        return rc;
    }
    STORE_REL(&t->ent_head[j], (int64_t)-1);
    STORE_REL(&t->n_e, j + 1);
    pthread_mutex_unlock(&e->mu);
    return e->g.n_ent + j;
}

int64_t skv_append_fact(skv_engine *e, int64_t entity, int32_t rel, const float *keys, const float *vals) {
    app_tier *t;
    int64_t f, nk, nv, ne;
    int64_t *head;
    int rc;
    if (!e || !keys || !vals) return SKV_EINVAL;
    t = &e->app;
    if (t->cap_f == 0) return SKV_ESTATE;
    if (rel < 0 || rel >= e->g.n_rel) return SKV_ERANGE;
    nk = (int64_t)e->g.n_layers * e->g.kpf;
    nv = (int64_t)e->g.n_layers * e->g.vpf;
    if (!packable_f32(keys, nk * e->g.d) || !packable_f32(vals, nv * e->g.d)) return SKV_EINVAL;
    pthread_mutex_lock(&e->mu);
    ne = LOAD_RLX(&t->n_e);
    if (entity < 0 || entity >= e->g.n_ent + ne) {
        pthread_mutex_unlock(&e->mu);
        return SKV_ERANGE;
    }
    f = LOAD_RLX(&t->n_f);
    if (f >= t->cap_f) {
        pthread_mutex_unlock(&e->mu);
        return SKV_EFULL;
    }
    rc = skv_quant_c6_keys(keys, nk, e->g.d, t->key_codes + f * nk * (e->g.d / 2), t->key_hs + f * nk * e->Gd,
                           t->key_u + f * nk, t->key_l1 + f * nk, 1);
    if (rc == SKV_OK)
        rc = skv_quant_c6_vals(vals, nv, e->g.d, t->val_codes + f * nv * (e->g.d / 2), t->val_hs + f * nv * e->Gd,
                               t->val_nz + f * nv, 1);
    if (rc != SKV_OK) {
        pthread_mutex_unlock(&e->mu);
        return rc;
    }
    t->fact_ent[f] = entity;
    t->fact_rel[f] = rel;
    __atomic_fetch_add(&e->ent_live[entity], 1, __ATOMIC_ACQ_REL); /* before the fact is published */
    head = entity < e->g.n_ent ? &t->base_head[entity] : &t->ent_head[entity - e->g.n_ent];
    t->fact_next[f] = LOAD_RLX(head);
    STORE_REL(head, f);
    STORE_REL(&t->n_f, f + 1);
    pthread_mutex_unlock(&e->mu);
    return e->g.n_facts + f;
}

/* ------------------------------------------------------------------ presets and params */
int skv_set_preset(skv_engine *e, int32_t which, const skv_preset *p) {
    if (!e || !p || which < 0 || which >= SKV_N_PRESETS) return SKV_EINVAL;
    if (p->nprobe1 < 0 || p->nprobe1 > e->g.n_coarse || p->nprobe2 < 0 || p->nprobe2 > e->g.n_fine)
        return SKV_ERANGE;
    if (!(p->target >= 0.0f && p->target <= 1.0f) || !(p->recall >= -1.0f && p->recall <= 1.0f)) return SKV_EINVAL;
    if (which == SKV_PRESET_EXACT && (p->nprobe1 != 0 || p->nprobe2 != 0)) return SKV_EINVAL;
    e->presets[which] = *p;
    return SKV_OK;
}

int skv_get_preset(const skv_engine *e, int32_t which, skv_preset *p) {
    if (!e || !p || which < 0 || which >= SKV_N_PRESETS) return SKV_EINVAL;
    *p = e->presets[which];
    return SKV_OK;
}

int skv_params_use_preset(const skv_engine *e, int32_t which, skv_params *p) {
    skv_preset pr;
    if (!p || skv_get_preset(e, which, &pr) != SKV_OK) return SKV_EINVAL;
    if (pr.recall < 0.0f) { /* uncalibrated: exhaustive (safe) */
        p->nprobe1 = 0;
        p->nprobe2 = 0;
    } else {
        p->nprobe1 = pr.nprobe1;
        p->nprobe2 = pr.nprobe2;
    }
    return SKV_OK;
}

void skv_params_init(skv_params *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->mode = SKV_SIC;
    p->k = 3;
    p->tau = 0.40f;
    p->tau_e = 0.53f;
    p->route = SKV_ROUTE_TOPK;
    p->route_latest = 1;
    p->tau_c1 = -3.0f;
    p->rel_mode = SKV_REL_ARGMAX;
    p->tau_r = 0.50f;
    p->tau_ood = 0.50f;
    p->rel_margin = 0.0f;
    p->res_max = 1.0f;
    p->res_m = 4;
    p->gated = 1;
    p->accumulate = 0;
    p->ent_margin = 0.0f;
    p->veto_flags = 0;
    p->dec_margin = 0.0f;
}

int skv_u4_gram(const uint8_t *codes, const float *scale, int32_t n, int32_t d, double *gram) {
    int32_t i, j, t;
    if (!codes || !scale || !gram || n < 1 || bad_dim(d)) return SKV_EINVAL;
    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            const uint8_t *a = codes + (int64_t)i * (d / 2), *b = codes + (int64_t)j * (d / 2);
            int64_t acc = 0;
            for (t = 0; t < d / 2; ++t) {
                acc += (int64_t)(((int32_t)(a[t] & 15) - 8) * ((int32_t)(b[t] & 15) - 8));
                acc += (int64_t)(((int32_t)(a[t] >> 4) - 8) * ((int32_t)(b[t] >> 4) - 8));
            }
            gram[(int64_t)i * n + j] = ((double)scale[i] * (double)scale[j]) * (double)acc;
        }
    }
    return SKV_OK;
}

static void whiten_d(const skv_engine *e, double *w) {
    const int32_t d = e->g.d_rel;
    int32_t i, j;
    if (e->g.has_wdiag)
        for (j = 0; j < d; ++j) w[j] = e->a.w_diag[j] * w[j];
    if (e->g.w_rank > 0) {
        double c[64];
        for (i = 0; i < e->g.w_rank; ++i) c[i] = odot8(e->a.w_u + (int64_t)i * d, w, d);
        for (i = 0; i < e->g.w_rank; ++i) {
            const double *u = e->a.w_u + (int64_t)i * d;
            for (j = 0; j < d; ++j) w[j] = w[j] - c[i] * u[j];
        }
    }
    {
        double n2 = odot8(w, w, d);
        if (n2 > 0.0) {
            double n = sqrt(n2);
            for (j = 0; j < d; ++j) w[j] = w[j] / n;
        }
    }
}

int skv_whiten(const skv_engine *e, const float *q, double *w) {
    int32_t j;
    if (!e || !q || !w) return SKV_EINVAL;
    if (!all_finite_f32(q, e->g.d_rel)) return SKV_EINVAL;
    for (j = 0; j < e->g.d_rel; ++j) w[j] = (double)q[j];
    whiten_d(e, w);
    return SKV_OK;
}

/* ================================================================== sessions */

static void session_free_buffers(skv_session *s) {
    int32_t l;
    free(s->allow_ids);
    free(s->allow_bits);
    free(s->open);
    free(s->list);
    free(s->found);
    free(s->gq);
    free(s->gq8);
    free(s->goff);
    free(s->gqf);
    free(s->cs1);
    free(s->cs2);
    free(s->sel1);
    free(s->sel2);
    free(s->cand2);
    free(s->seg_a);
    free(s->seg_b);
    free(s->seg_pref);
    free(s->scw);
    free(s->rq);
    free(s->rq8);
    free(s->rex);
    free(s->rdone);
    free(s->rlb);
    free(s->rub);
    free(s->ropen);
    free(s->cand);
    if (s->lw) {
        for (l = 0; l < s->n_layers; ++l) lwork_free(&s->lw[l]);
        free(s->lw);
    }
    if (s->big) {
        lwork_free(s->big);
        free(s->big);
    }
}

void skv_session_free(skv_session *s) {
    if (!s) return;
    session_free_buffers(s);
    free(s);
}

static void routes_clear(skv_session *s) {
    int32_t i;
    s->n_route = 0;
    for (i = 0; i < TOPK_MAX; ++i) {
        s->route[i] = -1;
        s->route_s[i] = -INFINITY;
    }
}

skv_session *skv_session_new(const skv_engine *e) {
    skv_session *s;
    const skv_geom *g;
    int32_t l, gm;
    size_t ml;
    if (!e) return NULL;
    g = &e->g;
    s = (skv_session *)calloc(1, sizeof(skv_session));
    if (!s) return NULL;
    s->eng = e;
    s->n_layers = g->n_layers;
    s->top_k = 1;
    s->allow_mode = SKV_ALLOW_ALL;
    routes_clear(s);
    s->maxlists = g->n_fine > g->n_coarse ? g->n_fine : g->n_coarse;
    if (s->maxlists < 1) s->maxlists = 1;
    ml = (size_t)s->maxlists;
    gm = e->Gg > e->Gd ? e->Gg : e->Gd;
    s->scw_stride = (gm + 15) & ~15;
    s->gq = (double *)amalloc((size_t)g->d_gate * sizeof(double));
    s->gq8 = (int8_t *)amalloc((size_t)g->d_gate + 64);
    s->goff = (int32_t *)amalloc((size_t)e->Gg * C6_LANES * sizeof(int32_t) + 64);
    s->gqf = (float *)amalloc((size_t)g->d_gate * sizeof(float));
    s->cs1 = (float *)amalloc(ml * sizeof(float));
    s->cs2 = (float *)amalloc(ml * sizeof(float));
    s->sel1 = (int32_t *)amalloc(ml * sizeof(int32_t));
    s->sel2 = (int32_t *)amalloc(ml * sizeof(int32_t));
    s->cand2 = (int32_t *)amalloc(ml * sizeof(int32_t));
    s->seg_a = (int64_t *)amalloc((ml + 2) * sizeof(int64_t));
    s->seg_b = (int64_t *)amalloc((ml + 2) * sizeof(int64_t));
    s->seg_pref = (int64_t *)amalloc((ml + 3) * sizeof(int64_t));
    s->seg_cap = (int64_t)ml + 2;
    s->scw = (float *)amalloc((size_t)MAX_THREADS * (size_t)s->scw_stride * sizeof(float));
    s->rq = (double *)amalloc((size_t)g->d_rel * sizeof(double));
    s->rq8 = (int8_t *)amalloc((size_t)g->d_rel + 64);
    s->rex = (double *)amalloc((size_t)(g->n_rel + g->n_dec) * sizeof(double));
    s->rdone = (uint8_t *)calloc((size_t)(g->n_rel + g->n_dec), 1);
    s->rlb = (float *)amalloc((size_t)(g->n_rel + g->n_dec) * sizeof(float));
    s->rub = (float *)amalloc((size_t)(g->n_rel + g->n_dec) * sizeof(float));
    s->ropen = (uint8_t *)calloc((size_t)g->n_rel, 1);
    s->lw = (lwork *)calloc((size_t)g->n_layers, sizeof(lwork));
    if (!s->gq || !s->gq8 || !s->goff || !s->gqf || !s->cs1 || !s->cs2 || !s->sel1 || !s->sel2 || !s->cand2 ||
        !s->seg_a || !s->seg_b || !s->seg_pref || !s->scw || !s->rq || !s->rq8 || !s->rex || !s->rdone ||
        !s->rlb || !s->rub || !s->ropen || !s->lw) {
        skv_session_free(s);
        return NULL;
    }
    for (l = 0; l < g->n_layers; ++l) {
        if (lwork_init(&s->lw[l], SMALL_ROWS, g->d, 1) != SKV_OK) {
            skv_session_free(s);
            return NULL;
        }
    }
    return s;
}

static void thresh_clear(skv_session *s) {
    int64_t i;
    if (s->open)
        for (i = 0; i < s->n; ++i) s->open[s->list[i] >> 6] = 0;
    s->n = 0;
}

static void allow_clear(skv_session *s) {
    int64_t i;
    if (s->allow_bits)
        for (i = 0; i < s->allow_n; ++i) s->allow_bits[s->allow_ids[i] >> 6] = 0;
    s->allow_n = 0;
    s->allow_mode = SKV_ALLOW_ALL;
}

void skv_session_reset(skv_session *s) {
    if (!s) return;
    thresh_clear(s);
    routes_clear(s);
    allow_clear(s);
    s->n_carry = 0;
    s->turn_named = 0;
    s->turn = 0;
    s->tokens = 0;
}

int skv_session_begin_turn(skv_session *s, int32_t carry_if_empty) {
    int32_t i;
    if (!s) return SKV_EINVAL;
    if (!carry_if_empty) {
        s->n_carry = 0;
    } else if (s->n_route > 0) { /* else: keep what this turn was carrying (pronoun chains) */
        for (i = 0; i < s->n_route; ++i) {
            s->carry[i] = s->route[i];
            s->carry_s[i] = s->route_s[i];
        }
        s->n_carry = s->n_route;
    }
    thresh_clear(s);
    routes_clear(s);
    s->turn_named = 0;
    s->turn += 1;
    return SKV_OK;
}

void skv_session_reset_turn(skv_session *s) { (void)skv_session_begin_turn(s, 0); }

int32_t skv_session_top_entities(const skv_session *s, int64_t *ids, double *scores, int32_t k, int32_t *carried) {
    int32_t i, n;
    int use;
    if (!s || k < 0) return SKV_EINVAL;
    use = s->n_route == 0 && s->n_carry > 0;
    n = use ? s->n_carry : s->n_route;
    if (n > k) n = k;
    for (i = 0; i < n; ++i) {
        if (ids) ids[i] = use ? s->carry[i] : s->route[i];
        if (scores) scores[i] = use ? s->carry_s[i] : s->route_s[i];
    }
    if (carried) *carried = use;
    return n;
}

int32_t skv_session_get_top_entities(const skv_session *s, int64_t *out_ids, int32_t k) {
    return skv_session_top_entities(s, out_ids, NULL, k, NULL);
}

/* installs a sorted, unique id list (taken over) with every id < cap */
static int allow_install(skv_session *s, int64_t *ids, int64_t n, int32_t mode, int64_t cap) {
    if (mode == SKV_ALLOW_ONLY && n + 2 > s->seg_cap) { /* ONLY scans the set as runs of ids */
        int64_t *a = (int64_t *)amalloc((size_t)(n + 2) * sizeof(int64_t));
        int64_t *b = (int64_t *)amalloc((size_t)(n + 2) * sizeof(int64_t));
        int64_t *pf = (int64_t *)amalloc((size_t)(n + 3) * sizeof(int64_t));
        if (!a || !b || !pf) {
            free(a);
            free(b);
            free(pf);
            free(ids);
            return SKV_ENOMEM;
        }
        free(s->seg_a);
        free(s->seg_b);
        free(s->seg_pref);
        s->seg_a = a;
        s->seg_b = b;
        s->seg_pref = pf;
        s->seg_cap = n + 2;
    }
    if (s->allow_cap_bits < cap || !s->allow_bits) {
        uint64_t *nb = (uint64_t *)calloc((size_t)((cap + 63) / 64), sizeof(uint64_t));
        if (!nb) {
            free(ids);
            return SKV_ENOMEM;
        }
        free(s->allow_bits);
        s->allow_bits = nb;
        s->allow_cap_bits = (cap + 63) / 64 * 64;
        s->allow_n = 0;
    } else {
        allow_clear(s);
    }
    {
        int64_t i;
        for (i = 0; i < n; ++i) s->allow_bits[ids[i] >> 6] |= (uint64_t)1 << (ids[i] & 63);
    }
    free(s->allow_ids);
    s->allow_ids = ids;
    s->allow_n = n;
    s->allow_mode = mode;
    return SKV_OK;
}

int skv_session_allow(skv_session *s, const int64_t *ids, int64_t n, int32_t mode) {
    int64_t cap, i, m = 0, *cp;
    if (!s) return SKV_EINVAL;
    if (mode == SKV_ALLOW_ALL || (!ids && n < 0)) {
        allow_clear(s);
        return SKV_OK;
    }
    if (mode != SKV_ALLOW_FILTER && mode != SKV_ALLOW_ONLY) return SKV_EINVAL;
    if (n < 0 || (n > 0 && !ids)) return SKV_EINVAL;
    cap = s->eng->g.n_ent + s->eng->app.cap_e;
    for (i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= cap) return SKV_ERANGE;
    cp = (int64_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
    if (!cp) return SKV_ENOMEM;
    if (n > 0) memcpy(cp, ids, (size_t)n * sizeof(int64_t));
    qsort(cp, (size_t)n, sizeof(int64_t), cmp_i64);
    for (i = 0; i < n; ++i)
        if (m == 0 || cp[m - 1] != cp[i]) cp[m++] = cp[i];
    return allow_install(s, cp, m, mode, cap);
}

int skv_session_allow_bitmap(skv_session *s, const uint64_t *bits, int64_t nbits, int32_t mode) {
    int64_t cap, w, nw, n = 0, *ids;
    if (!s) return SKV_EINVAL;
    if (mode == SKV_ALLOW_ALL) {
        allow_clear(s);
        return SKV_OK;
    }
    if (mode != SKV_ALLOW_FILTER && mode != SKV_ALLOW_ONLY) return SKV_EINVAL;
    if (nbits < 0 || (nbits > 0 && !bits)) return SKV_EINVAL;
    cap = s->eng->g.n_ent + s->eng->app.cap_e;
    if (nbits > cap) return SKV_ERANGE;
    nw = (nbits + 63) / 64;
    for (w = 0; w < nw; ++w) {
        uint64_t x = bits[w];
        if (w == nw - 1 && (nbits & 63)) x &= ((uint64_t)1 << (nbits & 63)) - 1;
        n += SKV_POPC(x);
    }
    ids = (int64_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
    if (!ids) return SKV_ENOMEM;
    n = 0;
    for (w = 0; w < nw; ++w) {
        uint64_t x = bits[w];
        if (w == nw - 1 && (nbits & 63)) x &= ((uint64_t)1 << (nbits & 63)) - 1;
        while (x) {
            ids[n++] = w * 64 + SKV_CTZ(x);
            x &= x - 1;
        }
    }
    return allow_install(s, ids, n, mode, cap);
}

int64_t skv_session_allowed(const skv_session *s, int64_t *ids, int64_t cap) {
    int64_t i;
    if (!s) return SKV_EINVAL;
    if (s->allow_mode == SKV_ALLOW_ALL) return -1;
    for (i = 0; ids && i < s->allow_n && i < cap; ++i) ids[i] = s->allow_ids[i];
    return s->allow_n;
}

static int ensure_thresh(skv_session *s, const skv_engine *e);

int skv_session_rebind(skv_session *s, const skv_engine *ne, const int64_t *ent_map, int64_t n_map) {
    skv_session *ns;
    int64_t cap, i;
    int32_t j;
    int rc = SKV_OK;
    if (!s || !ne) return SKV_EINVAL;
    if (ent_map && n_map < 0) return SKV_EINVAL;
    cap = ne->g.n_ent + ne->app.cap_e;
#define SKV_MAPID(id) ((ent_map && (id) >= 0 && (id) < n_map) ? ent_map[(id)] : (int64_t)-1)
    /* validate every mapped id first: on error the session is unchanged */
    for (j = 0; j < s->n_route; ++j)
        if (SKV_MAPID(s->route[j]) >= cap) return SKV_ERANGE;
    for (j = 0; j < s->n_carry; ++j)
        if (SKV_MAPID(s->carry[j]) >= cap) return SKV_ERANGE;
    for (i = 0; i < s->n; ++i)
        if (SKV_MAPID(s->list[i]) >= cap) return SKV_ERANGE;
    for (i = 0; i < s->allow_n; ++i)
        if (SKV_MAPID(s->allow_ids[i]) >= cap) return SKV_ERANGE;
    ns = skv_session_new(ne);
    if (!ns) return SKV_ENOMEM;
    ns->top_k = s->top_k;
    ns->turn = s->turn;
    ns->tokens = s->tokens;
    ns->turn_named = s->turn_named;
    for (j = 0; j < s->n_route; ++j) {
        const int64_t m = SKV_MAPID(s->route[j]);
        if (m < 0) continue;
        ns->route[ns->n_route] = m;
        ns->route_s[ns->n_route] = s->route_s[j];
        ++ns->n_route;
    }
    for (j = 0; j < s->n_carry; ++j) {
        const int64_t m = SKV_MAPID(s->carry[j]);
        if (m < 0) continue;
        ns->carry[ns->n_carry] = m;
        ns->carry_s[ns->n_carry] = s->carry_s[j];
        ++ns->n_carry;
    }
    if (s->n > 0) {
        rc = ensure_thresh(ns, ne);
        for (i = 0; rc == SKV_OK && i < s->n; ++i) {
            const int64_t m = SKV_MAPID(s->list[i]);
            if (m < 0) continue;
            ns->open[m >> 6] |= (uint64_t)1 << (m & 63);
            ns->list[ns->n++] = m;
        }
    }
    if (rc == SKV_OK && s->allow_mode != SKV_ALLOW_ALL) {
        int64_t *ids = (int64_t *)malloc((size_t)(s->allow_n > 0 ? s->allow_n : 1) * sizeof(int64_t)), n = 0;
        if (!ids) {
            rc = SKV_ENOMEM;
        } else {
            for (i = 0; i < s->allow_n; ++i) {
                const int64_t m = SKV_MAPID(s->allow_ids[i]);
                if (m >= 0) ids[n++] = m;
            }
            qsort(ids, (size_t)n, sizeof(int64_t), cmp_i64); /* a monotone map keeps the order */
            rc = allow_install(ns, ids, n, s->allow_mode, cap);
        }
    }
#undef SKV_MAPID
    if (rc != SKV_OK) {
        skv_session_free(ns);
        return rc;
    }
    session_free_buffers(s);
    *s = *ns;
    free(ns);
    return SKV_OK;
}

int skv_session_set_top_k_entities(skv_session *s, int32_t k) {
    int32_t i;
    if (!s || k < 1 || k > TOPK_MAX) return SKV_EINVAL;
    s->top_k = k;
    if (s->n_route > k) {
        for (i = k; i < s->n_route; ++i) {
            s->route[i] = -1;
            s->route_s[i] = -INFINITY;
        }
        s->n_route = k;
    }
    return SKV_OK;
}

int32_t skv_session_get_top_k_entities(const skv_session *s) { return s ? s->top_k : SKV_EINVAL; }

int64_t skv_session_route(const skv_session *s, double *score) {
    if (!s) return -1;
    if (score) *score = s->n_route > 0 ? s->route_s[0] : -INFINITY;
    return s->n_route > 0 ? s->route[0] : -1;
}

int32_t skv_session_routes(const skv_session *s, int64_t *ents, double *scores, int32_t cap) {
    int32_t i;
    if (!s) return SKV_EINVAL;
    for (i = 0; i < s->n_route && i < cap; ++i) {
        if (ents) ents[i] = s->route[i];
        if (scores) scores[i] = s->route_s[i];
    }
    return s->n_route;
}

int64_t skv_session_open(const skv_session *s, int64_t *ids, int64_t cap) {
    int64_t i;
    if (!s) return SKV_EINVAL;
    for (i = 0; ids && i < s->n && i < cap; ++i) ids[i] = s->list[i];
    return s->n;
}

int64_t skv_session_turn(const skv_session *s) { return s ? s->turn : SKV_EINVAL; }
int64_t skv_session_tokens(const skv_session *s) { return s ? s->tokens : SKV_EINVAL; }

static int sess_open(const skv_session *s, int64_t en) { return (int)((s->open[en >> 6] >> (en & 63)) & 1u); }

/* THRESH state sized for every base + appended entity the engine can hold */
static int ensure_thresh(skv_session *s, const skv_engine *e) {
    const int64_t need = e->g.n_ent + e->app.cap_e;
    if (s->ent_cap >= need && s->open) return SKV_OK;
    {
        uint64_t *op = (uint64_t *)calloc((size_t)((need + 63) / 64), sizeof(uint64_t));
        int64_t *li = (int64_t *)amalloc((size_t)need * sizeof(int64_t));
        int64_t *fo = (int64_t *)amalloc((size_t)need * sizeof(int64_t));
        int64_t i;
        if (!op || !li || !fo) {
            free(op);
            free(li);
            free(fo);
            return SKV_ENOMEM;
        }
        for (i = 0; i < s->n; ++i) {
            li[i] = s->list[i];
            op[li[i] >> 6] |= (uint64_t)1 << (li[i] & 63);
        }
        free(s->open);
        free(s->list);
        free(s->found);
        s->open = op;
        s->list = li;
        s->found = fo;
        s->ent_cap = need;
    }
    return SKV_OK;
}

static int ensure_cand(skv_session *s, int64_t need) {
    int64_t *c;
    int64_t cap;
    if (need <= s->cand_cap) return SKV_OK;
    cap = s->cand_cap > 0 ? s->cand_cap : 1024;
    while (cap < need) cap *= 2;
    c = (int64_t *)amalloc((size_t)cap * sizeof(int64_t));
    if (!c) return SKV_ENOMEM;
    free(s->cand);
    s->cand = c;
    s->cand_cap = cap;
    return SKV_OK;
}

/* ================================================================== stage 1: entity routing */

static void ent_rows_ptr(const skv_engine *e, int64_t en, const uint8_t **c, const uint16_t **h, double *u,
                         double *l1) {
    if (en < e->g.n_ent) {
        if (e->g.ent_fmt == SKV_ENT_C6) {
            *c = e->a.ent_codes + en * (int64_t)(e->g.d_gate / 2);
            *h = e->a.ent_hs + en * (int64_t)e->Gg;
            *u = (double)e->a.ent_u[en];
        } else {
            *c = NULL;
            *h = e->a.ent_hs + en * (int64_t)e->g.d_gate;
            *u = 1.0;
        }
        *l1 = (double)e->a.ent_l1[en];
    } else { /* appended entities (c6 banks only: skv_reserve_append refuses bf16 entity keys) */
        const int64_t j = en - e->g.n_ent;
        *c = e->app.ent_codes + j * (int64_t)(e->g.d_gate / 2);
        *h = e->app.ent_hs + j * (int64_t)e->Gg;
        *u = (double)e->app.ent_u[j];
        *l1 = (double)e->app.ent_l1[j];
    }
}

/* approximate score and certified half-width of entity en */
static void ent_approx(const skv_engine *e, const skv_session *s, int64_t en, double sq, float *scw, double *a,
                       double *bd) {
    const uint8_t *c;
    const uint16_t *h;
    double u, l1;
    ent_rows_ptr(e, en, &c, &h, &u, &l1);
    if (c) {
        hs_to_f(h, e->Gg, scw);
        *a = sq * u * (double)c6_dot(c, scw, s->gq8, s->goff, e->g.d_gate / 128);
        *bd = sq * l1 * (0.5 + C6_REL) + C6_ABS;
    } else {
        *a = (double)bf16_dot(h, s->gqf, e->g.d_gate);
        /* |q.k - qf.k| <= 2^-24 ||q|| ||k||; float32 accumulation <= ~d/16 * 2^-24 ||q|| ||k|| */
        *bd = s->gqn * l1 * BF_REL + BF_ABS;
    }
}

static double ent_exact(const skv_engine *e, const skv_session *s, int64_t en, float *scw) {
    const uint8_t *c;
    const uint16_t *h;
    double u, l1;
    ent_rows_ptr(e, en, &c, &h, &u, &l1);
    if (c) {
        hs_to_f(h, e->Gg, scw);
        return c6_exact_g(c, scw, u, s->gq, e->Gg);
    }
    return bf16_exact(h, s->gq, e->g.d_gate);
}

/* base-entity scan plan (entity ranges) into seg_a/seg_b; *gated = 1 if the coarse gate closed */
static int32_t stage1_plan(const skv_engine *e, skv_session *s, const skv_params *p, int32_t qsum, double sq,
                           int nt, skv_stats *st, int *gated) {
    const int32_t nc = e->g.n_coarse, nbg = e->g.d_gate / 128;
    const int64_t rb = e->g.d_gate / 2;
    int32_t i, j, n1, ncand = 0, n2, nseg = 0;
    *gated = 0;
    if (st) st->c1_best = -INFINITY;
    if (nc == 0) {
        s->seg_a[0] = 0;
        s->seg_b[0] = e->g.n_ent;
        return 1;
    }
    if ((p->nprobe1 > 0 && p->nprobe1 < nc) || p->tau_c1 > -2.0f) {
        float best = -INFINITY;
        for (i = 0; i < nc; ++i) {
            s->cs1[i] = e->a.c1_scale[i] * (float)(dot1_u4s8(e->a.c1_codes + i * rb, s->gq8, nbg) - 8 * qsum);
            if (s->cs1[i] > best) best = s->cs1[i];
        }
        /* the gate compares the approximate cosine (ranking scores times the query step) */
        if (st) {
            st->cent_scored += nc;
            st->c1_best = sq * (double)best;
        }
        if (p->tau_c1 > -2.0f && !(sq * (double)best >= (double)p->tau_c1)) {
            if (st) st->c1_gated = 1;
            *gated = 1;
            return 0;
        }
    }
    if (p->nprobe1 > 0 && p->nprobe1 < nc) {
        n1 = select_best(s->cs1, NULL, nc, p->nprobe1, s->sel1);
    } else {
        n1 = nc;
        for (i = 0; i < nc; ++i) s->sel1[i] = i;
    }
    if (st) st->lists1 += n1;
    for (i = 0; i < n1; ++i)
        for (j = e->a.c1_off[s->sel1[i]]; j < e->a.c1_off[s->sel1[i] + 1]; ++j) s->cand2[ncand++] = j;
    if (p->nprobe2 > 0 && p->nprobe2 < ncand) {
        /* fine centroids: independent rows, parallel when there are enough of them */
        const int ntc = ncand >= 128 ? nt : 1;
        (void)ntc;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(ntc) if (ntc > 1)
#endif
        for (i = 0; i < ncand; ++i) {
            const int32_t l = s->cand2[i];
            s->cs2[l] = e->a.c2_scale[l] * (float)(dot1_u4s8(e->a.c2_codes + l * rb, s->gq8, nbg) - 8 * qsum);
        }
        n2 = select_best(s->cs2, s->cand2, ncand, p->nprobe2, s->sel2);
        if (st) st->cent_scored += ncand;
    } else {
        n2 = ncand;
        for (i = 0; i < ncand; ++i) s->sel2[i] = s->cand2[i];
        /* cand2 is ascending within a coarse list and sel1 is ascending: already sorted */
    }
    if (st) st->lists2 += n2;
    for (i = 0; i < n2; ++i) {
        const int64_t a0 = e->a.c2_off[s->sel2[i]], b0 = e->a.c2_off[s->sel2[i] + 1];
        if (nseg > 0 && s->seg_b[nseg - 1] == a0)
            s->seg_b[nseg - 1] = b0; /* merge adjacent lists */
        else {
            s->seg_a[nseg] = a0;
            s->seg_b[nseg] = b0;
            ++nseg;
        }
    }
    return nseg;
}

/* routing order: higher score first, ties to the lower entity id */
static int rank_better(double sa, int64_t ea, double sb, int64_t eb) { return sa > sb || (sa == sb && ea < eb); }

/* insert (sc, id) into a sorted list of at most k entries (dropping the worst when full) */
static void topk_insert(double *ls, int64_t *li, int32_t *n, int32_t k, double sc, int64_t id) {
    int32_t pos;
    if (*n == k && !rank_better(sc, id, ls[k - 1], li[k - 1])) return;
    pos = *n < k ? (*n)++ : k - 1;
    while (pos > 0 && rank_better(sc, id, ls[pos - 1], li[pos - 1])) {
        ls[pos] = ls[pos - 1];
        li[pos] = li[pos - 1];
        --pos;
    }
    ls[pos] = sc;
    li[pos] = id;
}

static void sort_ranked(double *ls, int64_t *li, int32_t n) {
    int32_t i;
    for (i = 1; i < n; ++i) {
        const double sv = ls[i];
        const int64_t iv = li[i];
        int32_t j = i - 1;
        while (j >= 0 && rank_better(sv, iv, ls[j], li[j])) {
            ls[j + 1] = ls[j];
            li[j + 1] = li[j];
            --j;
        }
        ls[j + 1] = sv;
        li[j + 1] = iv;
    }
}

/* One token of entity routing. Candidates: the probe plan's entities (SKV_ALLOW_ONLY: exactly the
 * allowed published entities, no IVF and no coarse gate), skipping entities without a live fact and
 * (SKV_ALLOW_FILTER) entities outside the allowed set.
 * TOPK (k = s->top_k): the token's exact top-(k + 1) among the candidates with score >= floor_c =
 * tau_e - max(ent_margin, 0) is found by certified pruning against max(floor_c, the thread's own
 * (k + 1)-th best), so the result is independent of the thread split. Its first two entries give
 * the margin. The token qualifies if its best score is >= tau_e; with ent_margin > 0 a qualifying
 * token with top-1 - top-2 < ent_margin is vetoed: the routes stay unchanged (shadow: reported
 * only). Otherwise, among the token's entities with score >= tau_e:
 *   latest  (route_latest = 1): the routes become the token's top-k such entities.
 *   running (route_latest = 0): routes keep each entity's max score since the last reset / turn;
 *           with k routes held, a new entity enters only with a score strictly above the worst
 *           held route; routes = top-k of held (max-updated) and entering entities.
 * k = 1 without the margin gate reproduces 30g's g7t1 exactly. THRESH: 30g's running-max threshold
 * gate (live / allowed filters apply; no margin). */
static int stage1(const skv_engine *e, skv_session *s, const skv_params *p, const float *q_ent, int64_t n_app_e,
                  int nthreads, skv_stats *st) {
    const int32_t dg = e->g.d_gate;
    int32_t j, nseg, si;
    int gated = 0;
    int64_t total, scanned = 0, rescored = 0, nnew = 0;
    int nt = clamp_threads(nthreads);
    double sq;
    int32_t qsum;
    const int topk = p->route == SKV_ROUTE_TOPK;
    const int latest = p->route_latest != 0;
    const int32_t k = s->top_k, kk = s->top_k + 1;
    const double tau = (double)p->tau_e;
    const double mgn = p->ent_margin > 0.0f ? (double)p->ent_margin : 0.0;
    const double floor_c = tau - mgn;
    const int shadow = (p->veto_flags & SKV_VETO_SHADOW) != 0;
    const int amode = s->allow_mode;
    const uint64_t *abits = s->allow_bits;
    for (j = 0; j < dg; ++j) s->gq[j] = (double)q_ent[j];
    if (skv_quantize_query(s->gq, dg, s->gq8, &sq, &qsum) != SKV_OK) return SKV_EINVAL;
    if (e->g.ent_fmt == SKV_ENT_C6) {
        c6_offsets(s->gq8, e->Gg, s->goff);
    } else {
        for (j = 0; j < dg; ++j) s->gqf[j] = (float)s->gq[j];
        s->gqn = sqrt(odot8(s->gq, s->gq, dg));
    }
    if (!topk && ensure_thresh(s, e) != SKV_OK) return SKV_ENOMEM;
    if (amode == SKV_ALLOW_ONLY) {
        const int64_t lim = e->g.n_ent + n_app_e;
        int64_t i;
        nseg = 0;
        for (i = 0; i < s->allow_n; ++i) {
            const int64_t en = s->allow_ids[i];
            if (en >= lim) break; /* sorted: the rest are unpublished appended ids */
            if (nseg > 0 && s->seg_b[nseg - 1] == en) {
                s->seg_b[nseg - 1] = en + 1;
            } else {
                s->seg_a[nseg] = en;
                s->seg_b[nseg] = en + 1;
                ++nseg;
            }
        }
    } else {
        nseg = stage1_plan(e, s, p, qsum, sq, nt, st, &gated);
        if (!gated && n_app_e > 0) { /* appended entities: one extra segment, always scanned */
            s->seg_a[nseg] = e->g.n_ent;
            s->seg_b[nseg] = e->g.n_ent + n_app_e;
            ++nseg;
        }
    }
    s->seg_pref[0] = 0;
    for (si = 0; si < nseg; ++si) s->seg_pref[si + 1] = s->seg_pref[si] + (s->seg_b[si] - s->seg_a[si]);
    total = s->seg_pref[nseg];
    if (total == 0) nt = 1; /* nothing to scan: no thread team (full team or none: no regrow) */
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) if (nt > 1) reduction(+ : scanned, rescored)
#endif
    {
        int tid = 0, ntt = 1, tt;
        int64_t p0, p1, pp, cnt = 0;
        int32_t nloc = 0;
        double *ls;
        int64_t *li;
        float *scw;
        int32_t sg = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        ntt = omp_get_num_threads();
#endif
        ls = s->thr_s[tid];
        li = s->thr_id[tid];
        scw = s->scw + (int64_t)tid * s->scw_stride;
        p0 = total * tid / ntt;
        p1 = total * (tid + 1) / ntt;
        while (sg < nseg && s->seg_pref[sg + 1] <= p0) ++sg;
        pp = p0;
        while (pp < p1 && sg < nseg) {
            int64_t en = s->seg_a[sg] + (pp - s->seg_pref[sg]);
            const int64_t seg_end = s->seg_pref[sg + 1] < p1 ? s->seg_pref[sg + 1] : p1;
            for (; pp < seg_end; ++pp, ++en) {
                double a, bd;
                if (pp + 2 < seg_end && en + 2 < e->g.n_ent && e->g.ent_fmt == SKV_ENT_C6) {
                    SKV_PF(e->a.ent_codes + (en + 2) * (int64_t)(dg / 2));
                    SKV_PF(e->a.ent_hs + (en + 2) * (int64_t)e->Gg);
                }
                if (!ent_is_live(e, en)) continue;
                if (amode == SKV_ALLOW_FILTER && !((abits[en >> 6] >> (en & 63)) & 1u)) continue;
                if (!topk && sess_open(s, en)) continue;
                ++scanned;
                ent_approx(e, s, en, sq, scw, &a, &bd);
                if (topk) {
                    double thr = floor_c, ex;
                    if (nloc == kk && ls[kk - 1] > thr) thr = ls[kk - 1];
                    if (a + bd < thr) continue;
                    ++rescored;
                    ex = ent_exact(e, s, en, scw);
                    if (!(ex >= floor_c)) continue;
                    topk_insert(ls, li, &nloc, kk, ex, en);
                } else {
                    int open;
                    if (a + bd < tau) continue;
                    if (a - bd >= tau) {
                        open = 1;
                    } else {
                        ++rescored;
                        open = ent_exact(e, s, en, scw) >= tau;
                    }
                    if (open) s->found[p0 + cnt++] = en;
                }
            }
            ++sg;
        }
        s->thr_cnt[tid] = cnt;
        s->thr_n[tid] = nloc;
#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
        {
            if (topk) {
                int32_t nm = 0, nq = 0, i, q;
                int veto;
                for (tt = 0; tt < ntt; ++tt)
                    for (i = 0; i < s->thr_n[tt]; ++i) {
                        s->mg_s[nm] = s->thr_s[tt][i];
                        s->mg_id[nm] = s->thr_id[tt][i];
                        ++nm;
                    }
                sort_ranked(s->mg_s, s->mg_id, nm);
                if (nm > kk) nm = kk; /* the token's exact top-(k + 1) */
                while (nq < nm && s->mg_s[nq] >= tau) ++nq;
                veto = nq > 0 && mgn > 0.0 && nm > 1 && !(s->mg_s[0] - s->mg_s[1] >= mgn);
                if (st) {
                    st->ent_top1 = nm > 0 ? s->mg_id[0] : -1;
                    st->ent_top2 = nm > 1 ? s->mg_id[1] : -1;
                    st->ent_s1 = nm > 0 ? s->mg_s[0] : -INFINITY;
                    st->ent_s2 = nm > 1 ? s->mg_s[1] : -INFINITY;
                    st->ent_margin = nm == 0 ? -INFINITY : (nm == 1 ? INFINITY : s->mg_s[0] - s->mg_s[1]);
                    st->ent_veto = veto;
                }
                if (veto && !shadow) nq = 0; /* ambiguous look-alike: no routing update */
                if (latest) {
                    if (nq > 0) {
                        const int32_t nr = nq < k ? nq : k;
                        for (i = 0; i < nr; ++i) {
                            int32_t was = 0;
                            for (q = 0; q < s->n_route; ++q)
                                if (s->route[q] == s->mg_id[i]) was = 1;
                            nnew += !was;
                        }
                        for (i = 0; i < TOPK_MAX; ++i) {
                            s->route[i] = i < nr ? s->mg_id[i] : -1;
                            s->route_s[i] = i < nr ? s->mg_s[i] : -INFINITY;
                        }
                        s->n_route = nr;
                    }
                } else if (nq > 0) {
                    /* U = held routes (max-updated) + entering entities, then the top k */
                    const int full = s->n_route >= k;
                    const double worst = full ? s->route_s[k - 1] : -INFINITY;
                    double us[TOPK_MAX + TOPK_LIST];
                    int64_t ui[TOPK_MAX + TOPK_LIST];
                    int32_t nu = 0, nr;
                    for (q = 0; q < s->n_route; ++q) {
                        us[nu] = s->route_s[q];
                        ui[nu] = s->route[q];
                        ++nu;
                    }
                    for (i = 0; i < nq; ++i) {
                        int32_t hit = -1;
                        for (q = 0; q < s->n_route; ++q)
                            if (ui[q] == s->mg_id[i]) hit = q;
                        if (hit >= 0) {
                            if (s->mg_s[i] > us[hit]) us[hit] = s->mg_s[i];
                        } else if (!full || s->mg_s[i] > worst) {
                            us[nu] = s->mg_s[i];
                            ui[nu] = s->mg_id[i];
                            ++nu;
                        }
                    }
                    sort_ranked(us, ui, nu);
                    nr = nu < k ? nu : k;
                    for (i = 0; i < nr; ++i) {
                        int32_t was = 0;
                        for (q = 0; q < s->n_route; ++q)
                            if (s->route[q] == ui[i]) was = 1;
                        nnew += !was;
                    }
                    for (i = 0; i < TOPK_MAX; ++i) {
                        s->route[i] = i < nr ? ui[i] : -1;
                        s->route_s[i] = i < nr ? us[i] : -INFINITY;
                    }
                    s->n_route = nr;
                }
            } else {
                int64_t dst = 0;
                for (tt = 0; tt < ntt; ++tt) {
                    int64_t src = total * tt / ntt, c = s->thr_cnt[tt];
                    if (src != dst && c > 0) memmove(s->found + dst, s->found + src, (size_t)c * sizeof(int64_t));
                    dst += c;
                }
                nnew = dst;
            }
        }
    }
    if (!topk) {
        int64_t i;
        for (i = 0; i < nnew; ++i) {
            const int64_t en = s->found[i];
            s->open[en >> 6] |= (uint64_t)1 << (en & 63);
            s->list[s->n++] = en;
        }
    }
    if (topk ? s->n_route > 0 : s->n > 0) { /* this turn has routed an entity: drop any carry */
        s->turn_named = 1;
        s->n_carry = 0;
    }
    if (st) {
        st->ent_scanned += scanned;
        st->ent_rescored += rescored;
        st->ent_new_open += nnew;
    }
    return SKV_OK;
}

/* ================================================================== stage 2: relations */

/* exact residual energy of unit w outside span(top-m prototypes): 1 - s^T G_m^-1 s (Cholesky,
 * fixed order); returns 1 if G_m is not positive definite */
static double resid_energy(const skv_engine *e, const int32_t *top, int32_t m, const double *s) {
    double Lm[SKV_MAX_RESM][SKV_MAX_RESM], y[SKV_MAX_RESM], en = 0.0;
    const int32_t R = e->g.n_rel;
    int32_t i, j, k;
    for (i = 0; i < m; ++i) {
        for (j = 0; j <= i; ++j) {
            double v = e->a.rel_gram[(int64_t)top[i] * R + top[j]];
            for (k = 0; k < j; ++k) v -= Lm[i][k] * Lm[j][k];
            if (i == j) {
                if (!(v > 1e-12)) return 1.0;
                Lm[i][i] = sqrt(v);
            } else {
                Lm[i][j] = v / Lm[j][j];
            }
        }
    }
    for (i = 0; i < m; ++i) {
        double v = s[i];
        for (k = 0; k < i; ++k) v -= Lm[i][k] * y[k];
        y[i] = v / Lm[i][i];
        en += y[i] * y[i];
    }
    return 1.0 - en;
}

/* fills ropen; returns the number of open relations, or -1 (gate off: all open). ARGMAX v2: one
 * integer pass scores the stored prototypes and (SKV_VETO_DECOY) the decoys; the exact best decoy
 * is found by certified pruning; the decoy margin s1 - best decoy and the per-relation (Mondrian)
 * table entries of the best relation add veto bits (shadow: reported, never acted on). */
static int32_t stage2(const skv_engine *e, skv_session *s, const skv_params *p, const float *q_rel, skv_stats *st) {
    const int32_t d = e->g.d_rel, nb = d / 128, R = e->g.n_rel;
    const int64_t rb = d / 2;
    const int argmax = p->rel_mode == SKV_REL_ARGMAX;
    const int use_dec = argmax && (p->veto_flags & SKV_VETO_DECOY) && e->g.n_dec > 0;
    const int mond = argmax && (p->veto_flags & SKV_VETO_MONDRIAN) && e->a.rel_veto != NULL;
    const int shadow = (p->veto_flags & SKV_VETO_SHADOW) != 0;
    const int32_t RD = R + (use_dec ? e->g.n_dec : 0);
    int32_t j, r, nopen = 0, rescored = 0;
    double sq;
    int32_t qsum;
    if (p->rel_mode == SKV_REL_OFF || !q_rel) return -1;
    for (j = 0; j < d; ++j) s->rq[j] = (double)q_rel[j];
    whiten_d(e, s->rq);
    if (skv_quantize_query(s->rq, d, s->rq8, &sq, &qsum) != SKV_OK) {
        /* non-finite whitened query (only possible with a corrupted whitener): everything closed */
        if (st) {
            st->rel_veto = SKV_RV_NONFINITE;
            st->rel_open = 0;
        }
        return 0;
    }
    {
        const double half = 0.5 * sq * (1.0 + U4_REL);
        for (r = 0; r < RD; ++r) { /* one pass: stored prototypes, then decoys */
            const int dec = r >= R;
            const uint8_t *c = dec ? e->a.dec_codes + (int64_t)(r - R) * rb : e->a.rel_codes + (int64_t)r * rb;
            const float sc = dec ? e->a.dec_scale[r - R] : e->a.rel_scale[r];
            const float l1 = dec ? e->a.dec_l1[r - R] : e->a.rel_l1[r];
            const double a = sq * (double)sc * (double)(dot1_u4s8(c, s->rq8, nb) - 8 * qsum);
            const double bd = half * (double)l1 + U4_ABS;
            s->rlb[r] = (float)(a - bd) - 1e-6f;
            s->rub[r] = (float)(a + bd) + 1e-6f;
            s->rdone[r] = 0;
            if (!dec) s->ropen[r] = 0;
        }
    }
    if (p->rel_mode == SKV_REL_INSTANT) {
        const double tau = (double)p->tau_r;
        for (r = 0; r < R; ++r) {
            if ((double)s->rub[r] < tau) continue;
            ++rescored;
            s->rex[r] = u4_exact(e->a.rel_codes + r * rb, s->rq, nb, (double)e->a.rel_scale[r]);
            if (s->rex[r] >= tau) {
                s->ropen[r] = 1;
                ++nopen;
            }
        }
    } else {
        /* ARGMAX: exact top-m (m = max(2, res_m)) by certified pruning, then the veto */
        int32_t m = p->res_m < 1 ? 1 : (p->res_m > SKV_MAX_RESM ? SKV_MAX_RESM : p->res_m);
        int32_t mm = m < 2 ? 2 : m, top[SKV_MAX_RESM + 1], nt = 0, i, veto = 0, block;
        float heap[SKV_MAX_RESM + 1], lk;
        double s1, s2, resid = 0.0, stop[SKV_MAX_RESM], dbest = -INFINITY;
        int64_t dbi = -1;
        const float *T = NULL;
        if (mm > R) mm = R;
        lk = kth_largest(s->rlb, R, mm, heap);
        for (r = 0; r < R; ++r) {
            if (s->rub[r] < lk) continue;
            ++rescored;
            s->rex[r] = u4_exact(e->a.rel_codes + r * rb, s->rq, nb, (double)e->a.rel_scale[r]);
            s->rdone[r] = 1;
        }
        /* exact top-mm among rescored (ties to the lower id) */
        for (i = 0; i < mm; ++i) {
            int32_t bi = -1;
            for (r = 0; r < R; ++r) {
                int32_t used = 0, k;
                if (!s->rdone[r]) continue;
                for (k = 0; k < nt; ++k)
                    if (top[k] == r) used = 1;
                if (used) continue;
                if (bi < 0 || s->rex[r] > s->rex[bi]) bi = r;
            }
            if (bi < 0) break;
            top[nt++] = bi;
        }
        if (use_dec) { /* exact best decoy (ties to the lower id) */
            const int32_t D = e->g.n_dec;
            float dl = -INFINITY;
            for (j = 0; j < D; ++j)
                if (s->rlb[R + j] > dl) dl = s->rlb[R + j];
            for (j = 0; j < D; ++j) {
                double ex;
                if (s->rub[R + j] < dl) continue;
                ++rescored;
                ex = u4_exact(e->a.dec_codes + (int64_t)j * rb, s->rq, nb, (double)e->a.dec_scale[j]);
                if (dbi < 0 || ex > dbest) {
                    dbest = ex;
                    dbi = j;
                }
            }
        }
        s1 = nt > 0 ? s->rex[top[0]] : -INFINITY;
        s2 = nt > 1 ? s->rex[top[1]] : -INFINITY;
        if (mond && nt > 0) T = e->a.rel_veto + (int64_t)top[0] * SKV_VT_COLS;
        if (!(s1 >= (double)p->tau_r)) veto |= SKV_RV_FLOOR;
        if (!(s1 >= (double)p->tau_ood)) veto |= SKV_RV_FLOOR;
        if (p->rel_margin > 0.0f && !(s1 - s2 >= (double)p->rel_margin)) veto |= SKV_RV_MARGIN;
        if ((p->res_max < 1.0f || (T && T[SKV_VT_RES_MAX] < 1.0f)) && nt > 0) {
            int32_t mres = m < nt ? m : nt;
            for (i = 0; i < mres; ++i) stop[i] = s->rex[top[i]];
            resid = resid_energy(e, top, mres, stop);
        }
        if (p->res_max < 1.0f && nt > 0 && !(resid <= (double)p->res_max)) veto |= SKV_RV_RESID;
        if (T) {
            if (!(s1 >= (double)T[SKV_VT_FLOOR])) veto |= SKV_RV_M_FLOOR;
            if (!(s1 - s2 >= (double)T[SKV_VT_CB_MARGIN])) veto |= SKV_RV_M_MARGIN;
            if (T[SKV_VT_RES_MAX] < 1.0f && !(resid <= (double)T[SKV_VT_RES_MAX])) veto |= SKV_RV_M_RESID;
        }
        if (use_dec) {
            const double thr = T ? (double)T[SKV_VT_DEC_MARGIN] : (double)p->dec_margin;
            if (!(s1 - dbest >= thr)) veto |= SKV_RV_DECOY;
        }
        block = (veto & 15) != 0 || (!shadow && veto != 0);
        if (!block && nt > 0) {
            s->ropen[top[0]] = 1;
            nopen = 1;
        }
        if (st) {
            st->rel_best = nt > 0 ? top[0] : -1;
            st->rel_s1 = s1;
            st->rel_s2 = s2;
            st->rel_resid = resid;
            st->rel_veto = veto;
            st->dec_best = use_dec ? dbi : -1;
            st->dec_s = dbest;
            st->dec_margin = use_dec ? s1 - dbest : INFINITY;
        }
    }
    if (st) {
        st->rel_rescored += rescored;
        st->rel_open = nopen;
    }
    return nopen;
}

/* ================================================================== stage 3 */

static int64_t scan_table(lwork *w, int64_t n, int32_t G, double sq, double thr, const int64_t *excl,
                          int32_t nexcl, int nthreads) {
    int64_t cnt_all = 0;
    int nt = clamp_threads(nthreads), tt;
    if (nt > w->scw_slots) nt = w->scw_slots;
    if (n < 64 * (int64_t)nt) nt = 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) if (nt > 1)
#endif
    {
        int tid = 0, ntt = 1;
        int64_t p0, p1, i, cnt = 0;
        float *scw;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        ntt = omp_get_num_threads();
#endif
        scw = w->scw + (int64_t)tid * w->scw_stride;
        p0 = n * tid / ntt;
        p1 = n * (tid + 1) / ntt;
        for (i = p0; i < p1; ++i) {
            double a, bd;
            if (i + 2 < p1) {
                SKV_PF(w->ptr[i + 2]);
                SKV_PF(w->hsp[i + 2]);
            }
            hs_to_f(w->hsp[i], G, scw);
            a = sq * (double)w->u[i] * (double)c6_dot(w->ptr[i], scw, w->q8, w->off, G / 2);
            bd = sq * (double)w->l1[i] * (0.5 + C6_REL) + C6_ABS;
            if (a + bd > thr) {
                int32_t x, skip = 0;
                for (x = 0; x < nexcl; ++x)
                    if (excl[x] == i) skip = 1;
                if (!skip) {
                    w->cidx[p0 + cnt] = i;
                    w->clb[p0 + cnt] = (float)(a - bd) - 1e-6f;
                    w->cub[p0 + cnt] = (float)(a + bd) + 1e-6f;
                    ++cnt;
                }
            }
        }
        w->thr_cnt[tid] = cnt;
#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
        {
            int64_t dst = 0;
            for (tt = 0; tt < ntt; ++tt) {
                int64_t src = n * tt / ntt, c = w->thr_cnt[tt];
                if (src != dst && c > 0) {
                    memmove(w->cidx + dst, w->cidx + src, (size_t)c * sizeof(int64_t));
                    memmove(w->clb + dst, w->clb + src, (size_t)c * sizeof(float));
                    memmove(w->cub + dst, w->cub + src, (size_t)c * sizeof(float));
                }
                dst += c;
            }
            cnt_all = dst;
        }
    }
    return cnt_all;
}

static int64_t prune_rescore(lwork *w, int64_t n, int32_t k, int32_t G) {
    int64_t i, j = 0;
    if (n > k && k <= 64) {
        float heap[64];
        float lk = kth_largest(w->clb, n, k, heap);
        for (i = 0; i < n; ++i) {
            if (w->cub[i] >= lk) {
                w->cidx[j] = w->cidx[i];
                w->clb[j] = w->clb[i];
                w->cub[j] = w->cub[i];
                ++j;
            }
        }
        n = j;
    }
    for (i = 0; i < n; ++i) {
        const int64_t idx = w->cidx[i];
        hs_to_f(w->hsp[idx], G, w->scw);
        w->cex[i] = c6_exact_g(w->ptr[idx], w->scw, (double)w->u[idx], w->qd, G);
    }
    return n;
}

static int64_t val_slot(const skv_engine *e, int32_t arena, int64_t vrow) {
    const uint64_t word = e->a.val_nz[(int64_t)arena * e->W + (vrow >> 6)];
    const uint64_t bit = (uint64_t)1 << (vrow & 63);
    if (!(word & bit)) return -1;
    return e->a.val_base[arena] + e->a.val_rank[(int64_t)arena * e->W + (vrow >> 6)] + SKV_POPC(word & (bit - 1));
}

static int32_t read_layer(const skv_engine *e, int32_t l, const float *q, lwork *w, int64_t n, const skv_params *p,
                          int nthreads, float *dout, int64_t *orow, double *ow, int64_t *n_scan, int64_t *n_resc) {
    const int32_t d = e->g.d, G = d / 64, k = p->k;
    int32_t j, nfire = 0;
    int64_t frow[64], fidx[64];
    double fw[64], sq;
    int32_t qsum;
    for (j = 0; j < d; ++j) w->qd[j] = (double)q[j];
    if (skv_quantize_query(w->qd, d, w->q8, &sq, &qsum) == SKV_OK) {
        c6_offsets(w->q8, G, w->off);
        if (p->mode == SKV_TOPK_TAU) {
            int64_t c, i;
            c = scan_table(w, n, G, sq, (double)p->tau, NULL, 0, nthreads);
            *n_scan += n;
            c = prune_rescore(w, c, k, G);
            *n_resc += c;
            for (i = 0; i < c; ++i) {
                const double ex = w->cex[i];
                const int64_t idx = w->cidx[i], r = w->row[idx];
                int32_t pos;
                if (!(ex > (double)p->tau)) continue;
                if (nfire == k && !better(ex, r, fw[k - 1], frow[k - 1])) continue;
                pos = nfire < k ? nfire++ : k - 1;
                while (pos > 0 && better(ex, r, fw[pos - 1], frow[pos - 1])) {
                    fw[pos] = fw[pos - 1];
                    frow[pos] = frow[pos - 1];
                    fidx[pos] = fidx[pos - 1];
                    --pos;
                }
                fw[pos] = ex;
                frow[pos] = r;
                fidx[pos] = idx;
            }
        } else {
            int32_t t;
            for (t = 0; t < k; ++t) {
                int64_t c, i, bi = -1, brow = -1;
                double be = 0.0;
                if (t > 0) {
                    if (skv_quantize_query(w->qd, d, w->q8, &sq, &qsum) != SKV_OK) break;
                    c6_offsets(w->q8, G, w->off);
                }
                c = scan_table(w, n, G, sq, (double)p->tau, fidx, nfire, nthreads);
                *n_scan += n;
                c = prune_rescore(w, c, 1, G);
                *n_resc += c;
                for (i = 0; i < c; ++i) {
                    const int64_t idx = w->cidx[i];
                    if (bi < 0 || better(w->cex[i], w->row[idx], be, brow)) {
                        bi = idx;
                        brow = w->row[idx];
                        be = w->cex[i];
                    }
                }
                if (bi < 0 || !(be > (double)p->tau)) break;
                frow[nfire] = brow;
                fidx[nfire] = bi;
                fw[nfire] = be;
                ++nfire;
                {
                    const uint8_t *cc = w->ptr[bi];
                    const double bu = be * (double)w->u[bi];
                    int32_t g, tt;
                    hs_to_f(w->hsp[bi], G, w->scw);
                    for (g = 0; g < G; ++g) {
                        const uint8_t *cb = cc + 64 * (g >> 1);
                        const int sh = (g & 1) ? 4 : 0;
                        const double amp = bu * (double)w->scw[g];
                        double *qg = w->qd + 64 * g;
                        for (tt = 0; tt < 64; ++tt) qg[tt] -= amp * (double)((int32_t)((cb[tt] >> sh) & 15) - 8);
                    }
                }
            }
        }
    }
    /* values: delta = sum over fired rows (firing order) of (w * s_g) * (c - 8), zero rows skipped */
    if (nfire > 0) {
        int32_t t, g, tt;
        const int32_t arena = l % e->g.n_arena;
        const int64_t L = e->g.n_layers, vpf = e->g.vpf, kpf = e->g.kpf;
        for (j = 0; j < d; ++j) w->acc[j] = 0.0;
        for (t = 0; t < nfire; ++t) {
            const int64_t f = frow[t] / kpf, kj = frow[t] % kpf;
            const uint8_t *vc;
            const uint16_t *vh;
            if (f < e->g.n_facts) {
                const int64_t gfact = skv_view_fact(e, l, f);
                const int64_t vr = gfact * vpf + (vpf == kpf ? kj : 0);
                const int64_t slot = val_slot(e, arena, vr);
                if (slot < 0) continue;
                vc = e->a.val_codes + slot * (int64_t)(d / 2);
                vh = e->a.val_hs + slot * (int64_t)G;
            } else {
                const int64_t vrow = ((f - e->g.n_facts) * L + l) * vpf + (vpf == kpf ? kj : 0);
                if (!e->app.val_nz[vrow]) continue;
                vc = e->app.val_codes + vrow * (int64_t)(d / 2);
                vh = e->app.val_hs + vrow * (int64_t)G;
            }
            hs_to_f(vh, G, w->scw);
            for (g = 0; g < G; ++g) {
                const uint8_t *cb = vc + 64 * (g >> 1);
                const int sh = (g & 1) ? 4 : 0;
                const double coef = fw[t] * (double)w->scw[g];
                double *ag = w->acc + 64 * g;
                for (tt = 0; tt < 64; ++tt) ag[tt] += coef * (double)((int32_t)((cb[tt] >> sh) & 15) - 8);
            }
        }
        if (p->accumulate)
            for (j = 0; j < d; ++j) dout[j] = dout[j] + (float)w->acc[j];
        else
            for (j = 0; j < d; ++j) dout[j] = (float)w->acc[j];
    } else if (!p->accumulate) {
        memset(dout, 0, (size_t)d * sizeof(float));
    }
    if (orow)
        for (j = 0; j < nfire; ++j) {
            orow[j] = frow[j];
            ow[j] = fw[j];
        }
    return nfire;
}

static void gather_rows(const skv_engine *e, int32_t l, const int64_t *cf, int64_t nc, lwork *w) {
    const int64_t kpf = e->g.kpf, rb = e->g.d / 2, G = e->Gd, L = e->g.n_layers;
    const int32_t arena = l % e->g.n_arena;
    const int64_t abase = (int64_t)arena * e->KR;
    int64_t i, j;
    for (i = 0; i < nc; ++i) {
        const int64_t f = cf[i];
        if (f < e->g.n_facts) {
            const int64_t gf = skv_view_fact(e, l, f);
            for (j = 0; j < kpf; ++j) {
                const int64_t kr = abase + gf * kpf + j;
                w->ptr[i * kpf + j] = e->a.key_codes + kr * rb;
                w->hsp[i * kpf + j] = e->a.key_hs + kr * G;
                w->row[i * kpf + j] = f * kpf + j;
                w->u[i * kpf + j] = e->a.key_u[kr];
                w->l1[i * kpf + j] = e->a.key_l1[kr];
            }
        } else {
            const int64_t fa = f - e->g.n_facts;
            for (j = 0; j < kpf; ++j) {
                const int64_t kr = (fa * L + l) * kpf + j;
                w->ptr[i * kpf + j] = e->app.key_codes + kr * rb;
                w->hsp[i * kpf + j] = e->app.key_hs + kr * G;
                w->row[i * kpf + j] = f * kpf + j;
                w->u[i * kpf + j] = e->app.key_u[kr];
                w->l1[i * kpf + j] = e->app.key_l1[kr];
            }
        }
    }
}

static int ensure_big(skv_session *s, int64_t rows) {
    if (s->big && s->big->cap >= rows) return SKV_OK;
    if (s->big) {
        lwork_free(s->big);
        free(s->big);
        s->big = NULL;
    }
    s->big = (lwork *)calloc(1, sizeof(lwork));
    if (!s->big) return SKV_ENOMEM;
    if (lwork_init(s->big, rows, s->eng->g.d, MAX_THREADS) != SKV_OK) {
        free(s->big);
        s->big = NULL;
        return SKV_ENOMEM;
    }
    return SKV_OK;
}

/* facts of entity en that are live, of an open relation, and (appended) published before the
 * step's snapshot n_app_f; appended facts come newest first */
static int64_t collect_entity(const skv_engine *e, const skv_session *s, int64_t en, int32_t nrel_open,
                              int64_t n_app_f, int64_t *out) {
    int64_t i, nc = 0;
    if (en < e->g.n_ent) {
        for (i = e->a.ent_fact_off[en]; i < e->a.ent_fact_off[en + 1]; ++i) {
            if (fact_dead(e, i)) continue;
            if (nrel_open >= 0 && !s->ropen[e->a.fact_rel[i]]) continue;
            out[nc++] = i;
        }
    }
    if (n_app_f > 0) {
        const int64_t *head = en < e->g.n_ent ? &e->app.base_head[en] : &e->app.ent_head[en - e->g.n_ent];
        int64_t f = LOAD_ACQ(head);
        while (f >= 0) {
            const int64_t gid = e->g.n_facts + f;
            if (f < n_app_f && !fact_dead(e, gid) && (nrel_open < 0 || s->ropen[e->app.fact_rel[f]]))
                out[nc++] = gid;
            f = e->app.fact_next[f];
        }
    }
    return nc;
}

/* 1 if a params struct is malformed (modes, k, NaN thresholds, unknown veto flags) */
static int params_bad(const skv_params *p) {
    if (p->k < 1 || p->k > 64 || (p->mode != SKV_TOPK_TAU && p->mode != SKV_SIC)) return 1;
    if (p->rel_mode < SKV_REL_OFF || p->rel_mode > SKV_REL_ARGMAX) return 1;
    if (p->route != SKV_ROUTE_THRESH && p->route != SKV_ROUTE_TOPK) return 1;
    if ((p->veto_flags & ~(SKV_VETO_DECOY | SKV_VETO_MONDRIAN | SKV_VETO_SHADOW)) != 0) return 1;
    return !(p->tau == p->tau) || !(p->tau_e == p->tau_e) || !(p->tau_r == p->tau_r) || !(p->tau_ood == p->tau_ood) ||
           !(p->rel_margin == p->rel_margin) || !(p->res_max == p->res_max) || !(p->tau_c1 == p->tau_c1) ||
           !(p->ent_margin == p->ent_margin) || !(p->dec_margin == p->dec_margin);
}

static void stats_init(skv_stats *st) {
    memset(st, 0, sizeof(*st));
    st->route_ent = -1;
    st->rel_best = -1;
    st->rel_open = -1;
    st->c1_best = -INFINITY;
    st->route_score = -INFINITY;
    st->ent_top1 = -1;
    st->ent_top2 = -1;
    st->ent_s1 = -INFINITY;
    st->ent_s2 = -INFINITY;
    st->ent_margin = -INFINITY;
    st->dec_best = -1;
    st->dec_s = -INFINITY;
    st->dec_margin = INFINITY;
}

int skv_relation_check(const skv_engine *e, skv_session *s, const skv_params *p, const float *q_rel,
                       skv_stats *st) {
    int32_t n;
    if (!e || !s || !p || !st || s->eng != e) return SKV_EINVAL;
    if (params_bad(p)) return SKV_EINVAL;
    if (q_rel && !all_finite_f32(q_rel, e->g.d_rel)) return SKV_EINVAL;
    stats_init(st);
    n = stage2(e, s, p, q_rel, st);
    st->rel_open = n;
    return SKV_OK;
}

int skv_step(const skv_engine *e, skv_session *s, const skv_params *p, const float *q_ent, const float *q_rel,
             const float *q_mid, int32_t layer0, int32_t nl, float *delta, int64_t *fired_rows, double *fired_w,
             int32_t *n_fired, skv_stats *st, int nthreads) {
    int64_t t0, t1, t2, t3, nc = 0, i, nscan = 0, nresc = 0, nfired = 0, n_app_f, n_app_e;
    int32_t nrel_open = -1, l;
    int nt = clamp_threads(nthreads), rc;
    int32_t d;
    if (!e || !s || !p || !q_mid || !delta || s->eng != e) return SKV_EINVAL;
    d = e->g.d;
    if (layer0 < 0 || nl < 1 || layer0 > e->g.n_layers - nl) return SKV_EINVAL;
    if (params_bad(p)) return SKV_EINVAL;
    if (p->gated && q_ent && !all_finite_f32(q_ent, e->g.d_gate)) return SKV_EINVAL;
    if (p->gated && q_rel && !all_finite_f32(q_rel, e->g.d_rel)) return SKV_EINVAL;
    if (!all_finite_f32(q_mid, (int64_t)nl * d)) return SKV_EINVAL;
    if (st) stats_init(st);
    /* one snapshot of the append tier for the whole step */
    n_app_e = app_ne(e);
    n_app_f = app_nf(e);
    t0 = now_ns();
    if (p->gated && q_ent) {
        rc = stage1(e, s, p, q_ent, n_app_e, nt, st);
        if (rc != SKV_OK) return rc;
    }
    t1 = now_ns();
    if (p->gated) {
        const int topk = p->route == SKV_ROUTE_TOPK;
        /* carry-over (begin_turn): this turn has routed nothing yet -> read the carried routes */
        const int use_carry = topk && s->n_route == 0 && s->n_carry > 0;
        const int32_t nroute = use_carry ? s->n_carry : s->n_route;
        const int64_t *routes = use_carry ? s->carry : s->route;
        const int routed = topk ? nroute > 0 : s->n > 0;
        if (st) st->ent_carried = use_carry;
        nrel_open = routed ? stage2(e, s, p, q_rel, st) : 0;
        if (routed && nrel_open != 0) {
            int64_t bound = n_app_f;
            int32_t r;
            if (topk) {
                for (r = 0; r < nroute; ++r)
                    if (routes[r] < e->g.n_ent)
                        bound += e->a.ent_fact_off[routes[r] + 1] - e->a.ent_fact_off[routes[r]];
            } else {
                bound += e->g.n_facts;
            }
            if (ensure_cand(s, bound) != SKV_OK) return SKV_ENOMEM;
            if (topk) {
                for (r = 0; r < nroute; ++r) nc += collect_entity(e, s, routes[r], nrel_open, n_app_f, s->cand + nc);
                if (nc > 1 && (nroute > 1 || n_app_f > 0)) qsort(s->cand, (size_t)nc, sizeof(int64_t), cmp_i64);
            } else {
                int64_t q;
                for (q = 0; q < s->n; ++q) nc += collect_entity(e, s, s->list[q], nrel_open, n_app_f, s->cand + nc);
                if (nc > 1) qsort(s->cand, (size_t)nc, sizeof(int64_t), cmp_i64);
            }
        }
    } else {
        if (ensure_cand(s, e->g.n_facts + n_app_f) != SKV_OK) return SKV_ENOMEM;
        for (i = 0; i < e->g.n_facts + n_app_f; ++i)
            if (!fact_dead(e, i)) s->cand[nc++] = i;
    }
    t2 = now_ns();
    if (nc == 0) {
        if (!p->accumulate) memset(delta, 0, (size_t)nl * (size_t)d * sizeof(float));
        if (n_fired)
            for (l = 0; l < nl; ++l) n_fired[l] = 0;
    } else if (nc * e->g.kpf <= SMALL_ROWS) {
        /* one thread per layer; the team keeps all nt threads (constant team size) */
        int ntl = nl > 1 ? nt : 1;
        (void)ntl;
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(ntl) if (ntl > 1) reduction(+ : nscan, nresc, nfired)
#endif
        for (l = 0; l < nl; ++l) {
            lwork *w = &s->lw[layer0 + l];
            int32_t nf_l;
            gather_rows(e, layer0 + l, s->cand, nc, w);
            nf_l = read_layer(e, layer0 + l, q_mid + (int64_t)l * d, w, nc * e->g.kpf, p, 1, delta + (int64_t)l * d,
                              fired_rows ? fired_rows + (int64_t)l * p->k : NULL,
                              fired_w ? fired_w + (int64_t)l * p->k : NULL, &nscan, &nresc);
            if (n_fired) n_fired[l] = nf_l;
            nfired += nf_l;
        }
    } else {
        rc = ensure_big(s, nc * e->g.kpf);
        if (rc != SKV_OK) return rc;
        for (l = 0; l < nl; ++l) {
            int32_t nf_l;
            gather_rows(e, layer0 + l, s->cand, nc, s->big);
            nf_l = read_layer(e, layer0 + l, q_mid + (int64_t)l * d, s->big, nc * e->g.kpf, p, nt,
                              delta + (int64_t)l * d, fired_rows ? fired_rows + (int64_t)l * p->k : NULL,
                              fired_w ? fired_w + (int64_t)l * p->k : NULL, &nscan, &nresc);
            if (n_fired) n_fired[l] = nf_l;
            nfired += nf_l;
        }
    }
    t3 = now_ns();
    s->tokens += 1;
    if (st) {
        const int topk = p->route == SKV_ROUTE_TOPK;
        st->n_open = topk ? s->n_route : s->n;
        st->route_ent = topk && s->n_route > 0 ? s->route[0] : -1;
        st->route_score = topk && s->n_route > 0 ? s->route_s[0] : -INFINITY;
        if (nrel_open < 0) st->rel_open = -1;
        st->n_cand = nc;
        st->rows_scanned = nscan;
        st->rows_rescored = nresc;
        st->n_fired = nfired;
        st->ns_stage1 = t1 - t0;
        st->ns_stage2 = t2 - t1;
        st->ns_stage3 = t3 - t2;
    }
    return SKV_OK;
}

int skv_route_batch(const skv_engine *e, const skv_params *p, int64_t n, const float *q_ent, int32_t k,
                    int64_t *ents, double *scores, int64_t *scanned, int nthreads) {
    skv_session *ss[MAX_THREADS];
    skv_params q;
    int nt = clamp_threads(nthreads), i, bad = 0, oom = 0;
    int64_t qi;
    if (!e || !p || !q_ent || !ents || !scores || n < 0 || k < 1 || k > TOPK_MAX) return SKV_EINVAL;
    if (params_bad(p)) return SKV_EINVAL;
    if (n < nt) nt = n > 0 ? (int)n : 1;
    for (i = 0; i < nt; ++i) ss[i] = NULL;
    for (i = 0; i < nt; ++i) {
        ss[i] = skv_session_new(e);
        if (!ss[i]) oom = 1;
        else
            ss[i]->top_k = k;
    }
    if (oom) {
        for (i = 0; i < nt; ++i) skv_session_free(ss[i]);
        return SKV_ENOMEM;
    }
    q = *p;
    q.route = SKV_ROUTE_TOPK;
    q.route_latest = 1;
    q.gated = 1;
    {
        const int64_t n_app_e = app_ne(e);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt) if (nt > 1) reduction(+ : bad)
#endif
        for (qi = 0; qi < n; ++qi) {
            int tid = 0, r;
            skv_session *s;
            skv_stats st;
            const float *qe = q_ent + qi * (int64_t)e->g.d_gate;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            s = ss[tid];
            routes_clear(s);
            memset(&st, 0, sizeof(st));
            if (!all_finite_f32(qe, e->g.d_gate) || stage1(e, s, &q, qe, n_app_e, 1, &st) != SKV_OK) {
                ++bad;
                routes_clear(s);
            }
            for (r = 0; r < k; ++r) {
                ents[qi * k + r] = r < s->n_route ? s->route[r] : -1;
                scores[qi * k + r] = r < s->n_route ? s->route_s[r] : -INFINITY;
            }
            if (scanned) scanned[qi] = st.ent_scanned;
        }
    }
    for (i = 0; i < nt; ++i) skv_session_free(ss[i]);
    return bad ? SKV_EINVAL : SKV_OK;
}

/* ================================================================== bench */

static void flush_cache(volatile uint8_t *fb, int64_t bytes) {
    int64_t q;
    for (q = 0; q < bytes; q += 64) fb[q] = (uint8_t)(fb[q] + 1);
}

int skv_bench_tokens(const skv_engine *e, const skv_params *p, int64_t ntok, const float *q_ent, const float *q_rel,
                     const float *q_mid, int32_t layer0, int32_t nl, const int32_t *reset, const int32_t *timed,
                     int64_t flush_bytes, int32_t n_warm, int32_t top_k, int nthreads, int64_t *ns_out,
                     int32_t *n_fired, int64_t *fired_rows, double *fired_w, float *delta, skv_stats *st) {
    skv_session *s, *scratch;
    volatile uint8_t *fb = NULL;
    float *dtmp;
    int64_t i;
    int rc = SKV_OK;
    const int32_t dg = e ? e->g.d_gate : 0, dr = e ? e->g.d_rel : 0, d = e ? e->g.d : 0;
    if (!e || !p || ntok < 0 || !q_mid || !reset || !timed || !ns_out || nl < 1 || top_k < 1 || top_k > TOPK_MAX)
        return SKV_EINVAL;
    s = skv_session_new(e);
    scratch = skv_session_new(e);
    dtmp = (float *)amalloc((size_t)nl * (size_t)d * sizeof(float));
    if (flush_bytes > 0) fb = (volatile uint8_t *)calloc((size_t)flush_bytes, 1);
    if (!s || !scratch || !dtmp || (flush_bytes > 0 && !fb)) {
        skv_session_free(s);
        skv_session_free(scratch);
        free(dtmp);
        free((void *)fb);
        return SKV_ENOMEM;
    }
    s->top_k = top_k;
    scratch->top_k = top_k;
    for (i = 0; i < ntok && i < n_warm; ++i) {
        rc = skv_step(e, scratch, p, q_ent ? q_ent + i * dg : NULL, q_rel ? q_rel + i * dr : NULL,
                      q_mid + i * (int64_t)nl * d, layer0, nl, dtmp, NULL, NULL, NULL, NULL, nthreads);
        if (rc != SKV_OK) break;
    }
    for (i = 0; i < ntok && rc == SKV_OK; ++i) {
        float *dout = delta ? delta + i * (int64_t)nl * d : dtmp;
        int64_t t0, t1;
        if (reset[i] == 1) skv_session_reset(s);
        if (reset[i] == 2) skv_session_reset_turn(s);
        if (reset[i] == 3) (void)skv_session_begin_turn(s, 1);
        if (timed[i] && fb) flush_cache(fb, flush_bytes);
        t0 = now_ns();
        rc = skv_step(e, s, p, q_ent ? q_ent + i * dg : NULL, q_rel ? q_rel + i * dr : NULL,
                      q_mid + i * (int64_t)nl * d, layer0, nl, dout,
                      fired_rows ? fired_rows + i * (int64_t)nl * p->k : NULL,
                      fired_w ? fired_w + i * (int64_t)nl * p->k : NULL, n_fired ? n_fired + i * nl : NULL,
                      st ? st + i : NULL, nthreads);
        t1 = now_ns();
        ns_out[i] = timed[i] ? t1 - t0 : -1;
    }
    free((void *)fb);
    free(dtmp);
    skv_session_free(s);
    skv_session_free(scratch);
    return rc;
}

/* ================================================================== shards (format v2) */

static void geo_pack(const skv_geom *g, int64_t nz_rows, int64_t *o) {
    o[0] = g->d;
    o[1] = g->d_gate;
    o[2] = g->d_rel;
    o[3] = g->n_layers;
    o[4] = g->n_arena;
    o[5] = g->kpf;
    o[6] = g->vpf;
    o[7] = g->ent_fmt;
    o[8] = g->n_facts;
    o[9] = g->n_ent;
    o[10] = g->n_rel;
    o[11] = g->n_coarse;
    o[12] = g->n_fine;
    o[13] = g->w_rank;
    o[14] = g->has_wdiag;
    o[15] = g->view_shift;
    o[16] = nz_rows;
    o[17] = 0;
}

static int geo_unpack(const int64_t *o, const int64_t *xg, skv_geom *g, int64_t *nz_rows) {
    int i;
    memset(g, 0, sizeof(*g));
    for (i = 0; i < SKV_SHARD_NGEO; ++i)
        if (o[i] < 0) return 0;
    if (xg[0] < 0 || xg[0] > SKV_MAX_DEC || xg[1] < 0 || xg[1] > 1) return 0;
    for (i = 2; i < SKV_SHARD_NEXT_SLOTS; ++i)
        if (xg[i] != 0) return 0;
    g->n_dec = (int32_t)xg[0];
    g->has_rel_veto = (int32_t)xg[1];
    if (o[0] > 65536 || o[1] > 65536 || o[2] > 65536 || o[3] > 64 || o[4] > 64 || o[5] > 16 || o[6] > 16 ||
        o[7] > 1 || o[8] > ((int64_t)1 << 31) || o[9] > ((int64_t)1 << 31) || o[10] > (1 << 20) ||
        o[11] > ((int64_t)1 << 30) || o[12] > ((int64_t)1 << 30) || o[13] > 64 || o[14] > 1 ||
        o[15] > ((int64_t)1 << 31) || o[17] != 0)
        return 0;
    g->d = (int32_t)o[0];
    g->d_gate = (int32_t)o[1];
    g->d_rel = (int32_t)o[2];
    g->n_layers = (int32_t)o[3];
    g->n_arena = (int32_t)o[4];
    g->kpf = (int32_t)o[5];
    g->vpf = (int32_t)o[6];
    g->ent_fmt = (int32_t)o[7];
    g->n_facts = o[8];
    g->n_ent = o[9];
    g->n_rel = (int32_t)o[10];
    g->n_coarse = (int32_t)o[11];
    g->n_fine = (int32_t)o[12];
    g->w_rank = (int32_t)o[13];
    g->has_wdiag = (int32_t)o[14];
    g->view_shift = o[15];
    if (!geom_ok(g)) return 0;
    if (o[16] > g->n_facts * g->vpf * g->n_arena) return 0;
    *nz_rows = o[16];
    return 1;
}

/* section sizes for a geometry */
static void sec_sizes(const skv_geom *g, int64_t nz_rows, int64_t *len) {
    const int64_t E = g->n_ent, F = g->n_facts, A = g->n_arena, KR = F * g->kpf, VR = F * g->vpf;
    const int64_t W = (VR + 63) / 64, Gd = g->d / 64, Gg = g->d_gate / 64;
    const int c6 = g->ent_fmt == SKV_ENT_C6;
    len[SKV_S_ENT_CODES] = c6 ? E * (g->d_gate / 2) : 0;
    len[SKV_S_ENT_HS] = c6 ? E * Gg * 2 : E * g->d_gate * 2;
    len[SKV_S_ENT_U] = c6 ? E * 4 : 0;
    len[SKV_S_ENT_L1] = E * 4;
    len[SKV_S_ENT_OFF] = (E + 1) * 8;
    len[SKV_S_C1_CODES] = (int64_t)g->n_coarse * (g->d_gate / 2);
    len[SKV_S_C1_SCALE] = (int64_t)g->n_coarse * 4;
    len[SKV_S_C1_L1] = (int64_t)g->n_coarse * 4;
    len[SKV_S_C1_OFF] = g->n_coarse > 0 ? ((int64_t)g->n_coarse + 1) * 4 : 0;
    len[SKV_S_C2_CODES] = (int64_t)g->n_fine * (g->d_gate / 2);
    len[SKV_S_C2_SCALE] = (int64_t)g->n_fine * 4;
    len[SKV_S_C2_L1] = (int64_t)g->n_fine * 4;
    len[SKV_S_C2_OFF] = g->n_fine > 0 ? ((int64_t)g->n_fine + 1) * 8 : 0;
    len[SKV_S_REL_CODES] = (int64_t)g->n_rel * (g->d_rel / 2);
    len[SKV_S_REL_SCALE] = (int64_t)g->n_rel * 4;
    len[SKV_S_REL_L1] = (int64_t)g->n_rel * 4;
    len[SKV_S_REL_GRAM] = (int64_t)g->n_rel * g->n_rel * 8;
    len[SKV_S_W_DIAG] = g->has_wdiag ? (int64_t)g->d_rel * 8 : 0;
    len[SKV_S_W_U] = (int64_t)g->w_rank * g->d_rel * 8;
    len[SKV_S_FACT_REL] = F * 4;
    len[SKV_S_FACT_ENT] = F * 4;
    len[SKV_S_DEAD] = ((F + 63) / 64) * 8;
    len[SKV_S_KEY_CODES] = A * KR * (g->d / 2);
    len[SKV_S_KEY_HS] = A * KR * Gd * 2;
    len[SKV_S_KEY_U] = A * KR * 4;
    len[SKV_S_KEY_L1] = A * KR * 4;
    len[SKV_S_VAL_CODES] = nz_rows * (g->d / 2);
    len[SKV_S_VAL_HS] = nz_rows * Gd * 2;
    len[SKV_S_VAL_NZ] = A * W * 8;
    len[SKV_S_VAL_RANK] = A * W * 8;
    len[SKV_S_VAL_BASE] = (A + 1) * 8;
    /* v3 extension (zero-length when absent) */
    len[NSEC + SKV_X_DEC_CODES] = (int64_t)g->n_dec * (g->d_rel / 2);
    len[NSEC + SKV_X_DEC_SCALE] = (int64_t)g->n_dec * 4;
    len[NSEC + SKV_X_DEC_L1] = (int64_t)g->n_dec * 4;
    len[NSEC + SKV_X_REL_VETO] = g->has_rel_veto ? (int64_t)g->n_rel * SKV_VT_COLS * 4 : 0;
}

/* file order of the sections: the gate group, the v3 extension, then the kv group */
static const int FILE_ORDER[NSEC_ALL] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                                         12, 13, 14, 15, 16, 17, 18, 19, 20, 21, NSEC + 0,
                                         NSEC + 1, NSEC + 2, NSEC + 3, 22, 23, 24, 25, 26, 27, 28, 29, 30};

static uint64_t sec_seed(int i) { return i < NSEC ? (uint64_t)i : (uint64_t)(SKV_SHARD_EXT_SEED + (i - NSEC)); }

/* canonical layout: offsets of every section and the file size (zero-length extension sections
 * add nothing, so a v2 geometry gives exactly the v2 layout) */
static int64_t layout(const int64_t *len, int64_t *off) {
    int64_t pos = SKV_SHARD_HDR_BYTES;
    int t;
    for (t = 0; t < NSEC_ALL; ++t) {
        const int i = FILE_ORDER[t];
        if (i == SKV_S_FIRST_KV) pos = (pos + SKV_SHARD_GROUP_ALIGN - 1) / SKV_SHARD_GROUP_ALIGN * SKV_SHARD_GROUP_ALIGN;
        pos = (pos + SKV_SHARD_PAGE - 1) / SKV_SHARD_PAGE * SKV_SHARD_PAGE;
        off[i] = pos;
        pos += len[i];
    }
    return (pos + SKV_SHARD_GROUP_ALIGN - 1) / SKV_SHARD_GROUP_ALIGN * SKV_SHARD_GROUP_ALIGN;
}

static const void *sec_ptr(const skv_arrays *a, const uint64_t *dead, int i) {
    switch (i) {
    case SKV_S_ENT_CODES: return a->ent_codes;
    case SKV_S_ENT_HS: return a->ent_hs;
    case SKV_S_ENT_U: return a->ent_u;
    case SKV_S_ENT_L1: return a->ent_l1;
    case SKV_S_ENT_OFF: return a->ent_fact_off;
    case SKV_S_C1_CODES: return a->c1_codes;
    case SKV_S_C1_SCALE: return a->c1_scale;
    case SKV_S_C1_L1: return a->c1_l1;
    case SKV_S_C1_OFF: return a->c1_off;
    case SKV_S_C2_CODES: return a->c2_codes;
    case SKV_S_C2_SCALE: return a->c2_scale;
    case SKV_S_C2_L1: return a->c2_l1;
    case SKV_S_C2_OFF: return a->c2_off;
    case SKV_S_REL_CODES: return a->rel_codes;
    case SKV_S_REL_SCALE: return a->rel_scale;
    case SKV_S_REL_L1: return a->rel_l1;
    case SKV_S_REL_GRAM: return a->rel_gram;
    case SKV_S_W_DIAG: return a->w_diag;
    case SKV_S_W_U: return a->w_u;
    case SKV_S_FACT_REL: return a->fact_rel;
    case SKV_S_FACT_ENT: return a->fact_ent;
    case SKV_S_DEAD: return dead;
    case SKV_S_KEY_CODES: return a->key_codes;
    case SKV_S_KEY_HS: return a->key_hs;
    case SKV_S_KEY_U: return a->key_u;
    case SKV_S_KEY_L1: return a->key_l1;
    case SKV_S_VAL_CODES: return a->val_codes;
    case SKV_S_VAL_HS: return a->val_hs;
    case SKV_S_VAL_NZ: return a->val_nz;
    case SKV_S_VAL_RANK: return a->val_rank;
    case SKV_S_VAL_BASE: return a->val_base;
    case NSEC + SKV_X_DEC_CODES: return a->dec_codes;
    case NSEC + SKV_X_DEC_SCALE: return a->dec_scale;
    case NSEC + SKV_X_DEC_L1: return a->dec_l1;
    default: return a->rel_veto;
    }
}

static void sec_set(skv_arrays *a, int i, const void *p) {
    switch (i) {
    case SKV_S_ENT_CODES: a->ent_codes = (const uint8_t *)p; break;
    case SKV_S_ENT_HS: a->ent_hs = (const uint16_t *)p; break;
    case SKV_S_ENT_U: a->ent_u = (const float *)p; break;
    case SKV_S_ENT_L1: a->ent_l1 = (const float *)p; break;
    case SKV_S_ENT_OFF: a->ent_fact_off = (const int64_t *)p; break;
    case SKV_S_C1_CODES: a->c1_codes = (const uint8_t *)p; break;
    case SKV_S_C1_SCALE: a->c1_scale = (const float *)p; break;
    case SKV_S_C1_L1: a->c1_l1 = (const float *)p; break;
    case SKV_S_C1_OFF: a->c1_off = (const int32_t *)p; break;
    case SKV_S_C2_CODES: a->c2_codes = (const uint8_t *)p; break;
    case SKV_S_C2_SCALE: a->c2_scale = (const float *)p; break;
    case SKV_S_C2_L1: a->c2_l1 = (const float *)p; break;
    case SKV_S_C2_OFF: a->c2_off = (const int64_t *)p; break;
    case SKV_S_REL_CODES: a->rel_codes = (const uint8_t *)p; break;
    case SKV_S_REL_SCALE: a->rel_scale = (const float *)p; break;
    case SKV_S_REL_L1: a->rel_l1 = (const float *)p; break;
    case SKV_S_REL_GRAM: a->rel_gram = (const double *)p; break;
    case SKV_S_W_DIAG: a->w_diag = (const double *)p; break;
    case SKV_S_W_U: a->w_u = (const double *)p; break;
    case SKV_S_FACT_REL: a->fact_rel = (const int32_t *)p; break;
    case SKV_S_FACT_ENT: a->fact_ent = (const int32_t *)p; break;
    case SKV_S_DEAD: a->dead = (const uint64_t *)p; break;
    case SKV_S_KEY_CODES: a->key_codes = (const uint8_t *)p; break;
    case SKV_S_KEY_HS: a->key_hs = (const uint16_t *)p; break;
    case SKV_S_KEY_U: a->key_u = (const float *)p; break;
    case SKV_S_KEY_L1: a->key_l1 = (const float *)p; break;
    case SKV_S_VAL_CODES: a->val_codes = (const uint8_t *)p; break;
    case SKV_S_VAL_HS: a->val_hs = (const uint16_t *)p; break;
    case SKV_S_VAL_NZ: a->val_nz = (const uint64_t *)p; break;
    case SKV_S_VAL_RANK: a->val_rank = (const int64_t *)p; break;
    case SKV_S_VAL_BASE: a->val_base = (const int64_t *)p; break;
    case NSEC + SKV_X_DEC_CODES: a->dec_codes = (const uint8_t *)p; break;
    case NSEC + SKV_X_DEC_SCALE: a->dec_scale = (const float *)p; break;
    case NSEC + SKV_X_DEC_L1: a->dec_l1 = (const float *)p; break;
    default: a->rel_veto = (const float *)p; break;
    }
}

static uint64_t header_hash(const uint8_t *hdr4096) {
    uint8_t buf[SKV_SHARD_HDR_BYTES];
    memcpy(buf, hdr4096, SKV_SHARD_HDR_BYTES);
    memset(buf + offsetof(skv_shard_hdr, check), 0, sizeof(uint64_t));
    return skv_xxh64(buf, SKV_SHARD_HDR_BYTES, SKV_SHARD_HASH_SEED);
}

static int write_all(int fd, const void *p, int64_t n, int64_t off) {
    const uint8_t *b = (const uint8_t *)p;
    while (n > 0) {
        ssize_t w = pwrite(fd, b, (size_t)(n > ((int64_t)1 << 30) ? ((int64_t)1 << 30) : n), (off_t)off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return SKV_EIO;
        }
        b += w;
        n -= w;
        off += w;
    }
    return SKV_OK;
}

static int presets_ok(const skv_preset *ps, const skv_geom *g) {
    int i;
    for (i = 0; i < SKV_N_PRESETS; ++i) {
        const skv_preset *p = ps + i;
        if (p->nprobe1 < 0 || p->nprobe1 > g->n_coarse || p->nprobe2 < 0 || p->nprobe2 > g->n_fine) return 0;
        if (!(p->target >= 0.0f && p->target <= 1.0f) || !(p->recall >= -1.0f && p->recall <= 1.0f)) return 0;
    }
    return ps[SKV_PRESET_EXACT].nprobe1 == 0 && ps[SKV_PRESET_EXACT].nprobe2 == 0;
}

static unsigned long save_counter = 0;

/* header of a v3 shard for geometry g with nz_rows stored value rows; fills len / off */
static void hdr_v3(const skv_geom *g, int64_t nz_rows, const skv_preset *presets, skv_shard_hdr *h, int64_t *len,
                   int64_t *off) {
    int si;
    memset(h, 0, sizeof(*h));
    memcpy(h->magic, SKV_SHARD_MAGIC, 8);
    h->version = SKV_SHARD_VERSION;
    h->header_bytes = SKV_SHARD_HDR_BYTES;
    h->n_sections = NSEC;
    h->flags = 0;
    geo_pack(g, nz_rows, h->geo);
    sec_sizes(g, nz_rows, len);
    h->file_bytes = layout(len, off);
    for (si = 0; si < NSEC; ++si) {
        h->off[si] = off[si];
        h->len[si] = len[si];
    }
    h->n_ext = NEXT;
    h->ext_geo[0] = g->n_dec;
    h->ext_geo[1] = g->has_rel_veto;
    for (si = 0; si < NEXT; ++si) {
        h->ext_off[si] = off[NSEC + si];
        h->ext_len[si] = len[NSEC + si];
    }
    memcpy(h->presets, presets, sizeof(h->presets));
    snprintf(h->writer, sizeof(h->writer), "skv-engine %s", SKV_VERSION_STRING);
}

static void hdr_set_hash(skv_shard_hdr *h, int i, uint64_t v) {
    if (i < NSEC)
        h->sec_hash[i] = v;
    else
        h->ext_hash[i - NSEC] = v;
}

/* serialises h into the 4096-byte block and signs it */
static void hdr_sign(skv_shard_hdr *h, uint8_t *hdr) {
    memset(hdr, 0, SKV_SHARD_HDR_BYTES);
    memcpy(hdr, h, sizeof(*h));
    h->check = header_hash(hdr);
    memcpy(hdr + offsetof(skv_shard_hdr, check), &h->check, sizeof(h->check));
}

/* fsync the directory holding path (makes a rename durable; best effort) */
static void sync_dir_of(const char *path) {
    const size_t pl = strlen(path);
    char *dir = (char *)malloc(pl + 2), *sl;
    int dfd;
    if (!dir) return;
    memcpy(dir, path, pl + 1);
    sl = strrchr(dir, '/');
    if (!sl)
        strcpy(dir, ".");
    else if (sl == dir)
        dir[1] = 0;
    else
        *sl = 0;
    dfd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
    free(dir);
}

int skv_save(const skv_engine *e, const char *path) {
    skv_shard_hdr h;
    uint8_t hdr[SKV_SHARD_HDR_BYTES];
    int64_t len[NSEC_ALL], off[NSEC_ALL], nz_rows, i;
    uint64_t *dead = NULL;
    char *tmp = NULL;
    int fd = -1, rc = SKV_OK, si;
    size_t pl;
    if (!e || !path || !*path) return SKV_EINVAL;
    if (app_nf(e) > 0 || app_ne(e) > 0) return SKV_ESTATE;
    nz_rows = e->a.val_base[e->g.n_arena];
    hdr_v3(&e->g, nz_rows, e->presets, &h, len, off);
    {
        const int64_t dw = (e->g.n_facts + 63) / 64;
        dead = (uint64_t *)calloc((size_t)dw, sizeof(uint64_t));
        if (!dead) return SKV_ENOMEM;
        for (i = 0; i < dw; ++i) {
            dead[i] = LOAD_RLX(&e->dead[i]);
            h.n_dead += SKV_POPC(dead[i]);
        }
    }
    for (si = 0; si < NSEC_ALL; ++si)
        hdr_set_hash(&h, si, skv_xxh64(len[si] > 0 ? sec_ptr(&e->a, dead, si) : NULL, (size_t)len[si], sec_seed(si)));
    hdr_sign(&h, hdr);
    pl = strlen(path);
    tmp = (char *)malloc(pl + 64);
    if (!tmp) {
        rc = SKV_ENOMEM;
        goto done;
    }
    snprintf(tmp, pl + 64, "%s.tmp.%ld.%lu", path, (long)getpid(),
             __atomic_add_fetch(&save_counter, 1UL, __ATOMIC_RELAXED));
    fd = open(tmp, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0644);
    if (fd < 0) {
        rc = SKV_EIO;
        goto done;
    }
    if (ftruncate(fd, (off_t)h.file_bytes) != 0) rc = SKV_EIO;
    if (rc == SKV_OK) rc = write_all(fd, hdr, SKV_SHARD_HDR_BYTES, 0);
    for (si = 0; si < NSEC_ALL && rc == SKV_OK; ++si)
        if (len[si] > 0) rc = write_all(fd, sec_ptr(&e->a, dead, si), len[si], off[si]);
    if (rc == SKV_OK && fsync(fd) != 0) rc = SKV_EIO;
    if (close(fd) != 0 && rc == SKV_OK) rc = SKV_EIO;
    fd = -1;
    if (rc == SKV_OK && rename(tmp, path) != 0) rc = SKV_EIO;
    if (rc == SKV_OK) sync_dir_of(path); /* make the rename durable (best effort) */
done:
    if (rc != SKV_OK && tmp) unlink(tmp);
    free(tmp);
    free(dead);
    return rc;
}

/* every section checksum + zero gaps; SKV_OK or SKV_ECHECKSUM */
static int verify_map(const uint8_t *map, int64_t file_bytes, const int64_t *off, const int64_t *len,
                      const uint64_t *hash, int nthreads) {
    int bad = 0, i;
    int nt = clamp_threads(nthreads);
    if (nt > NSEC_ALL + 1) nt = NSEC_ALL + 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1) reduction(+ : bad)
#endif
    for (i = 0; i <= NSEC_ALL; ++i) {
        if (i < NSEC_ALL) {
            if (skv_xxh64(len[i] > 0 ? map + off[i] : NULL, (size_t)len[i], sec_seed(i)) != hash[i]) ++bad;
        } else { /* gaps between sections (file order) and after the last one must be zero */
            int t;
            int64_t pos = SKV_SHARD_HDR_BYTES, q;
            for (t = 0; t <= NSEC_ALL; ++t) {
                const int si = t < NSEC_ALL ? FILE_ORDER[t] : -1;
                const int64_t end = t < NSEC_ALL ? off[si] : file_bytes;
                uint8_t acc = 0;
                for (q = pos; q < end; ++q) acc |= map[q];
                if (acc) ++bad;
                if (t < NSEC_ALL) pos = off[si] + len[si];
            }
        }
    }
    return bad ? SKV_ECHECKSUM : SKV_OK;
}

skv_engine *skv_open(const char *path, const skv_open_opts *o, skv_info *info, int *err) {
    int64_t t0 = now_ns(), tv = 0;
    int fd, i, e_ = SKV_EFORMAT, code = SKV_EFORMAT;
    struct stat stt;
    void *map;
    skv_shard_hdr h;
    skv_geom g;
    skv_arrays a;
    int64_t len[NSEC_ALL], off[NSEC_ALL], nz_rows = 0, fb, last;
    uint64_t hash[NSEC_ALL];
    skv_engine *e;
    if (err) *err = SKV_EIO;
    if (!path) {
        if (err) *err = SKV_EINVAL;
        return NULL;
    }
    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    if (fstat(fd, &stt) != 0 || !S_ISREG(stt.st_mode)) {
        close(fd);
        return NULL;
    }
    if (stt.st_size < SKV_SHARD_HDR_BYTES) {
        close(fd);
        if (err) *err = SKV_EFORMAT;
        return NULL;
    }
    map = mmap(NULL, (size_t)stt.st_size, PROT_READ, MAP_PRIVATE | (o && o->populate ? MAP_POPULATE : 0), fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return NULL;
    }
    memcpy(&h, map, sizeof(h));
    if (memcmp(h.magic, SKV_SHARD_MAGIC_V1, 8) == 0) {
        code = SKV_EVERSION;
        goto fail;
    }
    if (memcmp(h.magic, SKV_SHARD_MAGIC, 8) != 0) goto fail;
    if (header_hash((const uint8_t *)map) != h.check) {
        code = SKV_ECHECKSUM;
        goto fail;
    }
    if (h.version < SKV_SHARD_VERSION_MIN || h.version > SKV_SHARD_VERSION) {
        code = SKV_EVERSION;
        goto fail;
    }
    if (h.header_bytes != SKV_SHARD_HDR_BYTES || h.n_sections != NSEC || h.flags != 0) goto fail;
    if (h.ext_flags != 0) goto fail;
    if (h.version == 2) { /* skv-engine 1.x: the extension must be all zero */
        if (h.n_ext != 0) goto fail;
        for (i = 0; i < SKV_SHARD_NEXT_SLOTS; ++i)
            if (h.ext_geo[i] != 0 || h.ext_off[i] != 0 || h.ext_len[i] != 0 || h.ext_hash[i] != 0) goto fail;
    } else {
        if (h.n_ext != NEXT) goto fail;
        for (i = NEXT; i < SKV_SHARD_NEXT_SLOTS; ++i)
            if (h.ext_off[i] != 0 || h.ext_len[i] != 0 || h.ext_hash[i] != 0) goto fail;
    }
    if (!geo_unpack(h.geo, h.ext_geo, &g, &nz_rows)) goto fail;
    sec_sizes(&g, nz_rows, len);
    fb = layout(len, off);
    if (h.file_bytes != fb || fb != (int64_t)stt.st_size) goto fail; /* truncated / extended */
    for (i = 0; i < NSEC; ++i)
        if (h.off[i] != off[i] || h.len[i] != len[i]) goto fail; /* canonical layout only */
    for (i = 0; i < NEXT && h.version >= 3; ++i)
        if (h.ext_off[i] != off[NSEC + i] || h.ext_len[i] != len[NSEC + i]) goto fail;
    for (i = 0; i < NSEC_ALL; ++i) /* v2: the absent extension sections are empty */
        hash[i] = i < NSEC ? h.sec_hash[i] : (h.version >= 3 ? h.ext_hash[i - NSEC] : skv_xxh64(NULL, 0, sec_seed(i)));
    if (!presets_ok(h.presets, &g)) goto fail;
    if (h.n_dead < 0 || h.n_dead > g.n_facts) goto fail;
    memcpy(&last, (const uint8_t *)map + off[SKV_S_VAL_BASE] + (int64_t)g.n_arena * 8, 8);
    if (last != nz_rows) goto fail; /* stored value rows must match the value sections */
    if (o && o->verify) {
        tv = now_ns();
        if (verify_map((const uint8_t *)map, fb, off, len, hash, o->nthreads) != SKV_OK) {
            code = SKV_ECHECKSUM;
            goto fail;
        }
        tv = now_ns() - tv;
    }
    memset(&a, 0, sizeof(a));
    for (i = 0; i < NSEC_ALL; ++i) sec_set(&a, i, len[i] > 0 ? (const void *)((const uint8_t *)map + off[i]) : NULL);
    if (o && o->willneed) madvise(map, (size_t)stt.st_size, MADV_WILLNEED);
    if (o && o->kv_random)
        madvise((uint8_t *)map + off[SKV_S_FIRST_KV], (size_t)(stt.st_size - off[SKV_S_FIRST_KV]), MADV_RANDOM);
    e = skv_new(&g, &a, &e_);
    if (!e) {
        code = e_ == SKV_ENOMEM ? SKV_ENOMEM : SKV_EFORMAT;
        goto fail;
    }
    if (e->n_dead != h.n_dead) {
        skv_free(e);
        goto fail;
    }
    memcpy(e->presets, h.presets, sizeof(e->presets));
    e->map = map;
    e->map_len = (size_t)stt.st_size;
    e->fd = fd;
    e->gate_off = 0;
    e->gate_len = off[SKV_S_FIRST_KV];
    e->kv_off = off[SKV_S_FIRST_KV];
    e->kv_len = (int64_t)stt.st_size - off[SKV_S_FIRST_KV];
    for (i = 0; i < NSEC_ALL; ++i) {
        e->sec_off[i] = off[i];
        e->sec_len[i] = len[i];
        e->sec_hash[i] = hash[i];
    }
    e->shard_version = (int32_t)h.version;
    if (info) {
        memset(info, 0, sizeof(*info));
        info->file_bytes = (int64_t)stt.st_size;
        info->gate_off = 0;
        info->gate_bytes = e->gate_len;
        info->kv_off = e->kv_off;
        info->kv_bytes = e->kv_len;
        info->version = h.version;
        info->verified = o && o->verify ? 1 : 0;
        info->verify_ns = tv;
        info->n_dead = h.n_dead;
        info->open_ns = now_ns() - t0;
    }
    if (err) *err = SKV_OK;
    return e;
fail:
    munmap(map, (size_t)stt.st_size);
    close(fd);
    if (err) *err = code;
    return NULL;
}

int skv_verify(const skv_engine *e, int nthreads) {
    if (!e) return SKV_EINVAL;
    if (!e->map) return SKV_ESTATE;
    return verify_map((const uint8_t *)e->map, (int64_t)e->map_len, e->sec_off, e->sec_len, e->sec_hash, nthreads);
}

int skv_is_shard(const skv_engine *e) { return e && e->map ? 1 : 0; }

static int group_span(const skv_engine *e, int which, int64_t *off, int64_t *len) {
    if (which == SKV_GATE) {
        *off = e->gate_off;
        *len = e->gate_len;
    } else {
        *off = e->kv_off;
        *len = e->kv_len;
    }
    return *len > 0;
}

int64_t skv_prefault(skv_engine *e, int32_t which, int nthreads) {
    int64_t total = 0;
    int k;
    if (!e) return SKV_EINVAL;
    if (!e->map) return SKV_ESTATE;
    for (k = 1; k <= 2; ++k) {
        int64_t off, len, pg;
        if (!(which & k) || !group_span(e, k, &off, &len)) continue;
        madvise((uint8_t *)e->map + off, (size_t)len, MADV_WILLNEED);
        {
            const int64_t np = (len + 4095) / 4096;
            volatile const uint8_t *base = (volatile const uint8_t *)e->map + off;
            int64_t acc = 0;
            int nt = clamp_threads(nthreads);
            (void)nt;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) reduction(+ : acc) if (nt > 1)
#endif
            for (pg = 0; pg < np; ++pg) acc += base[pg * 4096];
            (void)acc;
            total += np;
        }
    }
    return total;
}

int skv_evict(skv_engine *e, int32_t which, int32_t mode) {
    int k;
    if (!e) return SKV_EINVAL;
    if (!e->map) return SKV_ESTATE;
    for (k = 1; k <= 2; ++k) {
        int64_t off, len, a0, a1;
        if (!(which & k) || !group_span(e, k, &off, &len)) continue;
        a0 = off / SKV_SHARD_GROUP_ALIGN * SKV_SHARD_GROUP_ALIGN;
        a1 = (off + len + SKV_SHARD_GROUP_ALIGN - 1) / SKV_SHARD_GROUP_ALIGN * SKV_SHARD_GROUP_ALIGN;
        if (a1 > (int64_t)e->map_len) a1 = (int64_t)e->map_len;
        madvise((uint8_t *)e->map + a0, (size_t)(a1 - a0), MADV_DONTNEED);
        if (mode == 1) posix_fadvise(e->fd, (off_t)a0, (off_t)(a1 - a0), POSIX_FADV_DONTNEED);
    }
    return SKV_OK;
}

int64_t skv_resident(const skv_engine *e, int32_t which) {
    int64_t total = 0;
    int k;
    if (!e) return SKV_EINVAL;
    if (!e->map) return SKV_ESTATE;
    for (k = 1; k <= 2; ++k) {
        int64_t off, len, a0, a1, np, i;
        unsigned char *vec;
        if (!(which & k) || !group_span(e, k, &off, &len)) continue;
        a0 = off / 4096 * 4096;
        a1 = off + len;
        np = (a1 - a0 + 4095) / 4096;
        vec = (unsigned char *)malloc((size_t)np);
        if (!vec) return SKV_ENOMEM;
        if (mincore((uint8_t *)e->map + a0, (size_t)(a1 - a0), vec) == 0)
            for (i = 0; i < np; ++i) total += (vec[i] & 1) ? 4096 : 0;
        free(vec);
    }
    return total;
}

/* ================================================================== real-bank decoder (29c) */

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double lower_median(double *x, int32_t m) {
    qsort(x, (size_t)m, sizeof(double), cmp_d);
    return x[(m - 1) / 2];
}

int skv_sic_mad(int64_t nq, int32_t d, int32_t m, const float *q, const uint8_t *mask,
                  const uint8_t *kind, const int64_t *idx, const uint8_t *kcodes, const uint16_t *khs,
                  const float *ku, const float *frow, int32_t vkind, const uint8_t *vcodes,
                  const uint16_t *vhs, const uint8_t *vnz, const float *vf, double tau, double kappa,
                  int32_t n_steps, int nthreads, int64_t *rows, double *wts, double *s1, float *delta) {
    const int32_t G = d / 64;
    int64_t qi;
    int nt = clamp_threads(nthreads), bad = 0;
    double ulog;
    (void)nt;
    if (nq < 0 || bad_dim(d) || m < 1 || !q || !kind || !idx || !rows || !wts || !s1 || !delta || n_steps < 1 ||
        n_steps > 64)
        return SKV_EINVAL;
    if (vkind == 0 && (!vcodes || !vhs || !vnz)) return SKV_EINVAL;
    if (vkind == 1 && !vf) return SKV_EINVAL;
    if (vkind != 0 && vkind != 1) return SKV_EINVAL;
    if (!all_finite_f32(q, nq * (int64_t)d)) return SKV_EINVAL;
    ulog = sqrt(2.0 * log((double)(m > 2 ? m : 2)));
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) if (nt > 1) reduction(+ : bad)
#endif
    {
        double *r = (double *)amalloc((size_t)d * sizeof(double));
        double *c = (double *)amalloc((size_t)m * sizeof(double));
        double *tmp = (double *)amalloc((size_t)m * sizeof(double));
        double *acc = (double *)amalloc((size_t)d * sizeof(double));
        uint8_t *sel = (uint8_t *)amalloc((size_t)m);
        float sc[MAX_G];
        const int ok = r && c && tmp && acc && sel;
        if (!ok) bad += 1;
        {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (qi = 0; qi < nq; ++qi) {
                int32_t step, j, nf = 0;
                if (!ok) continue;
                int64_t frow_[64];
                double fw_[64];
                for (j = 0; j < d; ++j) r[j] = (double)q[qi * (int64_t)d + j];
                for (j = 0; j < m; ++j) sel[j] = mask ? (uint8_t)(mask[qi * (int64_t)m + j] == 0) : 0;
                s1[qi] = -INFINITY;
                for (step = 0; step < n_steps; ++step) {
                    double thr = tau, med, mad, best = -INFINITY;
                    int32_t bj = -1;
                    for (j = 0; j < m; ++j) {
                        if (kind[j] == 0) {
                            hs_to_f(khs + idx[j] * (int64_t)G, G, sc);
                            c[j] = c6_exact_g(kcodes + idx[j] * (int64_t)(d / 2), sc, (double)ku[idx[j]], r, G);
                        } else {
                            c[j] = f32_exact(frow + idx[j] * (int64_t)d, r, d);
                        }
                    }
                    if (kappa > 0.0) {
                        memcpy(tmp, c, (size_t)m * sizeof(double));
                        med = lower_median(tmp, m);
                        for (j = 0; j < m; ++j) tmp[j] = fabs(c[j] - med);
                        mad = lower_median(tmp, m);
                        {
                            double t2 = (kappa * (1.4826 * mad)) * ulog;
                            if (t2 > thr) thr = t2;
                        }
                    }
                    for (j = 0; j < m; ++j)
                        if (!sel[j] && (bj < 0 || c[j] > best)) {
                            best = c[j];
                            bj = j;
                        }
                    if (step == 0) s1[qi] = bj >= 0 ? best : -INFINITY;
                    if (bj < 0 || !(best > thr)) break;
                    frow_[nf] = bj;
                    fw_[nf] = best;
                    ++nf;
                    sel[bj] = 1;
                    if (kind[bj] == 0) {
                        const uint8_t *cc = kcodes + idx[bj] * (int64_t)(d / 2);
                        const double bu = best * (double)ku[idx[bj]];
                        int32_t g, tt;
                        hs_to_f(khs + idx[bj] * (int64_t)G, G, sc);
                        for (g = 0; g < G; ++g) {
                            const uint8_t *cb = cc + 64 * (g >> 1);
                            const int sh = (g & 1) ? 4 : 0;
                            const double amp = bu * (double)sc[g];
                            for (tt = 0; tt < 64; ++tt)
                                r[64 * g + tt] -= amp * (double)((int32_t)((cb[tt] >> sh) & 15) - 8);
                        }
                    } else {
                        const float *kr = frow + idx[bj] * (int64_t)d;
                        for (j = 0; j < d; ++j) r[j] -= best * (double)kr[j];
                    }
                }
                for (j = 0; j < n_steps; ++j) {
                    rows[qi * n_steps + j] = j < nf ? frow_[j] : -1;
                    wts[qi * n_steps + j] = j < nf ? fw_[j] : 0.0;
                }
                for (j = 0; j < d; ++j) acc[j] = 0.0;
                for (step = 0; step < nf; ++step) {
                    const int64_t vr = frow_[step];
                    if (vkind == 0) {
                        int32_t g, tt;
                        const uint8_t *vc = vcodes + vr * (int64_t)(d / 2);
                        if (!vnz[vr]) continue;
                        hs_to_f(vhs + vr * (int64_t)G, G, sc);
                        for (g = 0; g < G; ++g) {
                            const uint8_t *cb = vc + 64 * (g >> 1);
                            const int sh = (g & 1) ? 4 : 0;
                            const double coef = fw_[step] * (double)sc[g];
                            for (tt = 0; tt < 64; ++tt)
                                acc[64 * g + tt] += coef * (double)((int32_t)((cb[tt] >> sh) & 15) - 8);
                        }
                    } else {
                        const float *vv = vf + vr * (int64_t)d;
                        for (j = 0; j < d; ++j) acc[j] += fw_[step] * (double)vv[j];
                    }
                }
                for (j = 0; j < d; ++j) delta[qi * (int64_t)d + j] = (float)acc[j];
            }
        }
        free(r);
        free(c);
        free(tmp);
        free(acc);
        free(sel);
    }
    return bad ? SKV_ENOMEM : SKV_OK;
}

/* ================================================================== v2: compaction
 * A snapshot of the tombstone bitmap decides what survives; ids stay in source order (monotone), so
 * every tie-break (lower id first) and every fixed-order float64 sum is the same on the output. The
 * shard is filled through a shared mapping of a preallocated temporary file, checksummed, synced,
 * optionally re-opened and byte-compared against the source, and only then renamed over dst. */

typedef struct {
    int64_t F, E, F2, E2;
    int64_t *fmap;  /* [F] new fact id or -1 */
    int64_t *emap;  /* [E] new entity id or -1 */
    int64_t *epref; /* [E + 1] surviving entities below an id */
    int64_t *fkeep; /* [F2] source fact of an output fact */
    int64_t *ekeep; /* [E2] source entity of an output entity */
    int64_t *flive; /* [E2] surviving facts of an output entity */
} cplan;

static void cplan_free(cplan *c) {
    free(c->fmap);
    free(c->emap);
    free(c->epref);
    free(c->fkeep);
    free(c->ekeep);
    free(c->flive);
    memset(c, 0, sizeof(*c));
}

static int compact_plan(const skv_engine *e, cplan *c) {
    const int64_t F = e->g.n_facts, E = e->g.n_ent, dw = (F + 63) / 64;
    int64_t f, en, w;
    uint64_t *snap;
    memset(c, 0, sizeof(*c));
    c->F = F;
    c->E = E;
    snap = (uint64_t *)malloc((size_t)dw * sizeof(uint64_t));
    c->fmap = (int64_t *)malloc((size_t)F * sizeof(int64_t));
    c->emap = (int64_t *)malloc((size_t)E * sizeof(int64_t));
    c->epref = (int64_t *)malloc((size_t)(E + 1) * sizeof(int64_t));
    c->fkeep = (int64_t *)malloc((size_t)F * sizeof(int64_t));
    c->ekeep = (int64_t *)malloc((size_t)E * sizeof(int64_t));
    c->flive = (int64_t *)malloc((size_t)E * sizeof(int64_t));
    if (!snap || !c->fmap || !c->emap || !c->epref || !c->fkeep || !c->ekeep || !c->flive) {
        free(snap);
        cplan_free(c);
        return SKV_ENOMEM;
    }
    for (w = 0; w < dw; ++w) snap[w] = LOAD_ACQ(&e->dead[w]); /* one load per word: a consistent snapshot */
    for (en = 0; en < E; ++en) {
        int64_t live = 0;
        c->epref[en] = c->E2;
        for (f = e->a.ent_fact_off[en]; f < e->a.ent_fact_off[en + 1]; ++f) {
            if ((snap[f >> 6] >> (f & 63)) & 1u) {
                c->fmap[f] = -1;
            } else {
                c->fmap[f] = c->F2;
                c->fkeep[c->F2++] = f;
                ++live;
            }
        }
        if (live > 0) {
            c->emap[en] = c->E2;
            c->ekeep[c->E2] = en;
            c->flive[c->E2] = live;
            ++c->E2;
        } else {
            c->emap[en] = -1;
        }
    }
    c->epref[E] = c->E2;
    free(snap);
    if (c->F2 == 0) {
        cplan_free(c);
        return SKV_ESTATE; /* nothing would survive */
    }
    return SKV_OK;
}

/* fills every section of the output (the mapping starts zeroed: tombstones and gaps stay zero) */
static void compact_fill(const skv_engine *e, const cplan *c, const skv_geom *g2, uint8_t *map, const int64_t *off,
                         const int64_t *len, int nt) {
    const skv_geom *g = &e->g;
    const int64_t A = g->n_arena, kpf = g->kpf, vpf = g->vpf;
    const int64_t KR = g->n_facts * kpf, KR2 = g2->n_facts * kpf;
    const int64_t W = (g->n_facts * vpf + 63) / 64, W2 = (g2->n_facts * vpf + 63) / 64;
    const int64_t rbd = g->d / 2, Gd = g->d / 64, rbg = g->d_gate / 2, Gg = g->d_gate / 64, dg = g->d_gate;
    const int c6 = g->ent_fmt == SKV_ENT_C6;
    static const int verbatim[] = {SKV_S_C1_CODES, SKV_S_C1_SCALE, SKV_S_C1_L1,    SKV_S_C1_OFF,  SKV_S_C2_CODES,
                                   SKV_S_C2_SCALE, SKV_S_C2_L1,    SKV_S_REL_CODES, SKV_S_REL_SCALE, SKV_S_REL_L1,
                                   SKV_S_REL_GRAM, SKV_S_W_DIAG,   SKV_S_W_U,      NSEC + SKV_X_DEC_CODES,
                                   NSEC + SKV_X_DEC_SCALE, NSEC + SKV_X_DEC_L1, NSEC + SKV_X_REL_VETO};
    uint8_t *ent_codes = map + off[SKV_S_ENT_CODES];
    uint16_t *ent_hs = (uint16_t *)(void *)(map + off[SKV_S_ENT_HS]);
    float *ent_u = (float *)(void *)(map + off[SKV_S_ENT_U]);
    float *ent_l1 = (float *)(void *)(map + off[SKV_S_ENT_L1]);
    int64_t *ent_off = (int64_t *)(void *)(map + off[SKV_S_ENT_OFF]);
    int64_t *c2_off = (int64_t *)(void *)(map + off[SKV_S_C2_OFF]);
    int32_t *fact_rel = (int32_t *)(void *)(map + off[SKV_S_FACT_REL]);
    int32_t *fact_ent = (int32_t *)(void *)(map + off[SKV_S_FACT_ENT]);
    uint8_t *key_codes = map + off[SKV_S_KEY_CODES];
    uint16_t *key_hs = (uint16_t *)(void *)(map + off[SKV_S_KEY_HS]);
    float *key_u = (float *)(void *)(map + off[SKV_S_KEY_U]);
    float *key_l1 = (float *)(void *)(map + off[SKV_S_KEY_L1]);
    uint8_t *val_codes = map + off[SKV_S_VAL_CODES];
    uint16_t *val_hs = (uint16_t *)(void *)(map + off[SKV_S_VAL_HS]);
    uint64_t *val_nz = (uint64_t *)(void *)(map + off[SKV_S_VAL_NZ]);
    int64_t *val_rank = (int64_t *)(void *)(map + off[SKV_S_VAL_RANK]);
    int64_t *val_base = (int64_t *)(void *)(map + off[SKV_S_VAL_BASE]);
    int64_t i, j, ar;
    size_t vi;
    (void)nt;
    for (vi = 0; vi < sizeof(verbatim) / sizeof(verbatim[0]); ++vi) {
        const int si = verbatim[vi];
        if (len[si] > 0) memcpy(map + off[si], sec_ptr(&e->a, NULL, si), (size_t)len[si]);
    }
    /* entity rows, fact table, IVF list ranges */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#endif
    for (i = 0; i < c->E2; ++i) {
        const int64_t en = c->ekeep[i];
        if (c6) {
            memcpy(ent_codes + i * rbg, e->a.ent_codes + en * rbg, (size_t)rbg);
            memcpy(ent_hs + i * Gg, e->a.ent_hs + en * Gg, (size_t)Gg * 2);
            ent_u[i] = e->a.ent_u[en];
        } else {
            memcpy(ent_hs + i * dg, e->a.ent_hs + en * dg, (size_t)dg * 2);
        }
        ent_l1[i] = e->a.ent_l1[en];
    }
    ent_off[0] = 0;
    for (i = 0; i < c->E2; ++i) ent_off[i + 1] = ent_off[i] + c->flive[i];
    for (i = 0; i < c->F2; ++i) {
        const int64_t f = c->fkeep[i];
        fact_rel[i] = e->a.fact_rel[f];
        fact_ent[i] = (int32_t)c->emap[e->a.fact_ent[f]];
    }
    for (j = 0; j <= g->n_fine && g->n_fine > 0; ++j) c2_off[j] = c->epref[e->a.c2_off[j]];
    /* value bitmaps, ranks and arena bases (serial: tiny next to the rows) */
    val_base[0] = 0;
    for (ar = 0; ar < A; ++ar) {
        const uint64_t *nz = e->a.val_nz + ar * W;
        uint64_t *nz2 = val_nz + ar * W2;
        int64_t cnt = 0;
        for (i = 0; i < c->F2; ++i) {
            const int64_t f = c->fkeep[i];
            for (j = 0; j < vpf; ++j) {
                const int64_t vr = f * vpf + j, v2 = i * vpf + j;
                if ((nz[vr >> 6] >> (vr & 63)) & 1u) nz2[v2 >> 6] |= (uint64_t)1 << (v2 & 63);
            }
        }
        for (i = 0; i < W2; ++i) {
            val_rank[ar * W2 + i] = cnt;
            cnt += SKV_POPC(nz2[i]);
        }
        val_base[ar + 1] = val_base[ar] + cnt;
    }
    /* key and value rows */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1) private(j, ar)
#endif
    for (i = 0; i < c->F2; ++i) {
        const int64_t f = c->fkeep[i];
        for (ar = 0; ar < A; ++ar) {
            const int64_t s0 = ar * KR + f * kpf, d0 = ar * KR2 + i * kpf;
            memcpy(key_codes + d0 * rbd, e->a.key_codes + s0 * rbd, (size_t)(kpf * rbd));
            memcpy(key_hs + d0 * Gd, e->a.key_hs + s0 * Gd, (size_t)(kpf * Gd) * 2);
            memcpy(key_u + d0, e->a.key_u + s0, (size_t)kpf * 4);
            memcpy(key_l1 + d0, e->a.key_l1 + s0, (size_t)kpf * 4);
            for (j = 0; j < vpf; ++j) {
                const int64_t s = val_slot(e, (int32_t)ar, f * vpf + j), v2 = i * vpf + j;
                if (s >= 0) {
                    const uint64_t word = val_nz[ar * W2 + (v2 >> 6)];
                    const uint64_t bit = (uint64_t)1 << (v2 & 63);
                    const int64_t s2 = val_base[ar] + val_rank[ar * W2 + (v2 >> 6)] + SKV_POPC(word & (bit - 1));
                    memcpy(val_codes + s2 * rbd, e->a.val_codes + s * rbd, (size_t)rbd);
                    memcpy(val_hs + s2 * Gd, e->a.val_hs + s * Gd, (size_t)Gd * 2);
                }
            }
        }
    }
}

/* byte-compares every surviving row (and every table kept verbatim) of e against the output e2 */
static void compact_compare(const skv_engine *e, const skv_engine *e2, const cplan *c, int nt, int64_t *rows_out,
                            int64_t *bad_out) {
    const skv_geom *g = &e->g;
    const int64_t A = g->n_arena, kpf = g->kpf, vpf = g->vpf;
    const int64_t KR = g->n_facts * kpf, KR2 = e2->g.n_facts * kpf;
    const int64_t rbd = g->d / 2, Gd = g->d / 64, rbg = g->d_gate / 2, Gg = g->d_gate / 64, dg = g->d_gate;
    const int c6 = g->ent_fmt == SKV_ENT_C6;
    static const int verbatim[] = {SKV_S_C1_CODES, SKV_S_C1_SCALE, SKV_S_C1_L1,    SKV_S_C1_OFF,  SKV_S_C2_CODES,
                                   SKV_S_C2_SCALE, SKV_S_C2_L1,    SKV_S_REL_CODES, SKV_S_REL_SCALE, SKV_S_REL_L1,
                                   SKV_S_REL_GRAM, SKV_S_W_DIAG,   SKV_S_W_U,      NSEC + SKV_X_DEC_CODES,
                                   NSEC + SKV_X_DEC_SCALE, NSEC + SKV_X_DEC_L1, NSEC + SKV_X_REL_VETO};
    int64_t rows = 0, bad = 0, i, j, ar, len_s[NSEC_ALL], len_d[NSEC_ALL];
    size_t vi;
    (void)nt;
    if (e2->g.n_facts != c->F2 || e2->g.n_ent != c->E2 || e2->g.n_rel != g->n_rel || e2->g.n_dec != g->n_dec ||
        e2->g.n_coarse != g->n_coarse || e2->g.n_fine != g->n_fine || e2->n_dead != 0) {
        *rows_out = 0;
        *bad_out = 1;
        return;
    }
    sec_sizes(g, e->a.val_base[g->n_arena], len_s);
    sec_sizes(&e2->g, e2->a.val_base[e2->g.n_arena], len_d);
    for (vi = 0; vi < sizeof(verbatim) / sizeof(verbatim[0]); ++vi) {
        const int si = verbatim[vi];
        ++rows;
        if (len_s[si] != len_d[si] ||
            (len_s[si] > 0 && memcmp(sec_ptr(&e->a, NULL, si), sec_ptr(&e2->a, NULL, si), (size_t)len_s[si]) != 0))
            ++bad;
    }
    for (j = 0; j <= g->n_fine && g->n_fine > 0; ++j) {
        ++rows;
        if (e2->a.c2_off[j] != c->epref[e->a.c2_off[j]]) ++bad;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1) reduction(+ : rows, bad)
#endif
    for (i = 0; i < c->E2; ++i) {
        const int64_t en = c->ekeep[i];
        int b = 0;
        if (c6) {
            b |= memcmp(e->a.ent_codes + en * rbg, e2->a.ent_codes + i * rbg, (size_t)rbg) != 0;
            b |= memcmp(e->a.ent_hs + en * Gg, e2->a.ent_hs + i * Gg, (size_t)Gg * 2) != 0;
            b |= memcmp(e->a.ent_u + en, e2->a.ent_u + i, 4) != 0;
        } else {
            b |= memcmp(e->a.ent_hs + en * dg, e2->a.ent_hs + i * dg, (size_t)dg * 2) != 0;
        }
        b |= memcmp(e->a.ent_l1 + en, e2->a.ent_l1 + i, 4) != 0;
        b |= e2->a.ent_fact_off[i + 1] - e2->a.ent_fact_off[i] != c->flive[i];
        rows += 1;
        bad += b;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1) reduction(+ : rows, bad) private(j, ar)
#endif
    for (i = 0; i < c->F2; ++i) {
        const int64_t f = c->fkeep[i];
        rows += 1;
        bad += (e2->a.fact_rel[i] != e->a.fact_rel[f] || (int64_t)e2->a.fact_ent[i] != c->emap[e->a.fact_ent[f]]);
        for (ar = 0; ar < A; ++ar) {
            for (j = 0; j < kpf; ++j) {
                const int64_t s0 = ar * KR + f * kpf + j, d0 = ar * KR2 + i * kpf + j;
                int b = memcmp(e->a.key_codes + s0 * rbd, e2->a.key_codes + d0 * rbd, (size_t)rbd) != 0;
                b |= memcmp(e->a.key_hs + s0 * Gd, e2->a.key_hs + d0 * Gd, (size_t)Gd * 2) != 0;
                b |= memcmp(e->a.key_u + s0, e2->a.key_u + d0, 4) != 0;
                b |= memcmp(e->a.key_l1 + s0, e2->a.key_l1 + d0, 4) != 0;
                rows += 1;
                bad += b;
            }
            for (j = 0; j < vpf; ++j) {
                const int64_t s = val_slot(e, (int32_t)ar, f * vpf + j), s2 = val_slot(e2, (int32_t)ar, i * vpf + j);
                int b = (s < 0) != (s2 < 0);
                if (!b && s >= 0) {
                    b |= memcmp(e->a.val_codes + s * rbd, e2->a.val_codes + s2 * rbd, (size_t)rbd) != 0;
                    b |= memcmp(e->a.val_hs + s * Gd, e2->a.val_hs + s2 * Gd, (size_t)Gd * 2) != 0;
                }
                rows += 1;
                bad += b;
            }
        }
    }
    *rows_out = rows;
    *bad_out = bad;
}

static int compact_threads(const skv_compact_opts *o) {
    if (o) return clamp_threads(o->nthreads);
#ifdef _OPENMP
    return clamp_threads(omp_get_max_threads());
#else
    return 1;
#endif
}

int skv_compact(const skv_engine *e, const char *dst_path, const skv_compact_opts *o, skv_compact_info *info,
                int64_t *fact_map, int64_t *ent_map) {
    const int64_t t0 = now_ns();
    int64_t t1, len[NSEC_ALL], off[NSEC_ALL], nz2 = 0, ar, si_, hash[NSEC_ALL];
    skv_compact_info inf;
    skv_shard_hdr h;
    skv_geom g2;
    cplan c;
    uint8_t hdr[SKV_SHARD_HDR_BYTES];
    uint8_t *map = NULL;
    char *tmp = NULL;
    int fd = -1, rc, nt = compact_threads(o), verify_dst = o ? o->verify_dst : 1, cmp = o ? o->compare_rows : 1;
    size_t pl;
    if (!e || !dst_path || !*dst_path) return SKV_EINVAL;
    if (app_nf(e) > 0 || app_ne(e) > 0) return SKV_ESTATE;
    if (e->g.n_layers > e->g.n_arena && e->g.view_shift != 0) return SKV_ESTATE; /* layer views */
    memset(&inf, 0, sizeof(inf));
    rc = compact_plan(e, &c);
    if (rc != SKV_OK) return rc;
    g2 = e->g;
    g2.n_facts = c.F2;
    g2.n_ent = c.E2;
    g2.view_shift = 0; /* no rotation is ever applied (n_layers <= n_arena or view_shift == 0) */
    {
        const int64_t W = (e->g.n_facts * e->g.vpf + 63) / 64;
        for (ar = 0; ar < e->g.n_arena; ++ar) {
            int64_t i, j;
            const uint64_t *nz = e->a.val_nz + ar * W;
            for (i = 0; i < c.F2; ++i)
                for (j = 0; j < e->g.vpf; ++j) {
                    const int64_t vr = c.fkeep[i] * e->g.vpf + j;
                    nz2 += (int64_t)((nz[vr >> 6] >> (vr & 63)) & 1u);
                }
        }
    }
    if (!geom_ok(&g2)) {
        cplan_free(&c);
        return SKV_ESTATE;
    }
    hdr_v3(&g2, nz2, e->presets, &h, len, off);
    inf.src_facts = c.F;
    inf.src_ent = c.E;
    inf.dst_facts = c.F2;
    inf.dst_ent = c.E2;
    inf.removed_facts = c.F - c.F2;
    inf.removed_ent = c.E - c.E2;
    inf.dst_bytes = h.file_bytes;
    if (e->map) {
        inf.src_bytes = (int64_t)e->map_len;
    } else {
        skv_shard_hdr hs;
        int64_t ls[NSEC_ALL], os[NSEC_ALL];
        hdr_v3(&e->g, e->a.val_base[e->g.n_arena], e->presets, &hs, ls, os);
        inf.src_bytes = hs.file_bytes;
    }
    t1 = now_ns();
    inf.ns_plan = t1 - t0;
    pl = strlen(dst_path);
    tmp = (char *)malloc(pl + 64);
    if (!tmp) {
        rc = SKV_ENOMEM;
        goto done;
    }
    snprintf(tmp, pl + 64, "%s.tmp.%ld.%lu", dst_path, (long)getpid(),
             __atomic_add_fetch(&save_counter, 1UL, __ATOMIC_RELAXED));
    fd = open(tmp, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0) {
        rc = SKV_EIO;
        goto done;
    }
    { /* reserve the blocks first: a full disk must fail here, not as SIGBUS inside the mapping */
        const int fa = posix_fallocate(fd, 0, (off_t)h.file_bytes);
        if (fa != 0 && (fa != EINVAL && fa != EOPNOTSUPP)) {
            rc = SKV_EIO;
            goto done;
        }
        if (fa != 0 && ftruncate(fd, (off_t)h.file_bytes) != 0) {
            rc = SKV_EIO;
            goto done;
        }
    }
    map = (uint8_t *)mmap(NULL, (size_t)h.file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        map = NULL;
        rc = SKV_EIO;
        goto done;
    }
    compact_fill(e, &c, &g2, map, off, len, nt);
    inf.ns_copy = now_ns() - t1;
    t1 = now_ns();
    {
        int si, ntt = nt > NSEC_ALL ? NSEC_ALL : nt;
        (void)ntt;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(ntt) if (ntt > 1)
#endif
        for (si = 0; si < NSEC_ALL; ++si)
            hash[si] = (int64_t)skv_xxh64(len[si] > 0 ? map + off[si] : NULL, (size_t)len[si], sec_seed(si));
        for (si = 0; si < NSEC_ALL; ++si) hdr_set_hash(&h, si, (uint64_t)hash[si]);
    }
    h.n_dead = 0;
    hdr_sign(&h, hdr);
    memcpy(map, hdr, SKV_SHARD_HDR_BYTES);
    inf.ns_hash = now_ns() - t1;
    t1 = now_ns();
    if (msync(map, (size_t)h.file_bytes, MS_SYNC) != 0) rc = SKV_EIO;
    munmap(map, (size_t)h.file_bytes);
    map = NULL;
    if (rc == SKV_OK && fsync(fd) != 0) rc = SKV_EIO;
    if (close(fd) != 0 && rc == SKV_OK) rc = SKV_EIO;
    fd = -1;
    inf.ns_sync = now_ns() - t1;
    if (rc != SKV_OK) goto done;
    if (verify_dst || cmp) { /* check the temporary file before it replaces anything */
        skv_open_opts oo;
        skv_engine *e2;
        int err = SKV_OK;
        t1 = now_ns();
        memset(&oo, 0, sizeof(oo));
        oo.verify = verify_dst ? 1 : 0;
        oo.nthreads = nt;
        e2 = skv_open(tmp, &oo, NULL, &err);
        if (!e2) {
            rc = err == SKV_ENOMEM ? SKV_ENOMEM : SKV_ECHECKSUM;
        } else {
            if (cmp) {
                compact_compare(e, e2, &c, nt, &inf.rows_compared, &inf.row_mismatches);
                if (inf.row_mismatches != 0) rc = SKV_ECHECKSUM;
            }
            skv_free(e2);
        }
        inf.ns_verify = now_ns() - t1;
        if (rc != SKV_OK) goto done;
    }
    t1 = now_ns();
    if (rename(tmp, dst_path) != 0) {
        rc = SKV_EIO;
        goto done;
    }
    sync_dir_of(dst_path);
    inf.ns_sync += now_ns() - t1;
    if (fact_map)
        for (si_ = 0; si_ < c.F; ++si_) fact_map[si_] = c.fmap[si_];
    if (ent_map)
        for (si_ = 0; si_ < c.E; ++si_) ent_map[si_] = c.emap[si_];
done:
    if (map) munmap(map, (size_t)h.file_bytes);
    if (fd >= 0) close(fd);
    if (rc != SKV_OK && tmp) unlink(tmp);
    free(tmp);
    cplan_free(&c);
    inf.ns_total = now_ns() - t0;
    if (info) *info = inf;
    return rc;
}

int skv_compact_shard_ex(const char *src_path, const char *dst_path, const skv_compact_opts *o,
                         skv_compact_info *info, int64_t *fact_map, int64_t *ent_map) {
    skv_open_opts oo;
    skv_engine *e;
    int err = SKV_OK, rc;
    const int64_t t0 = now_ns();
    int64_t tv;
    if (!src_path || !dst_path || !*dst_path) return SKV_EINVAL;
    memset(&oo, 0, sizeof(oo));
    oo.verify = o ? (o->verify_src ? 1 : 0) : 1;
    oo.nthreads = compact_threads(o);
    e = skv_open(src_path, &oo, NULL, &err);
    if (!e) return err;
    tv = now_ns() - t0;
    rc = skv_compact(e, dst_path, o, info, fact_map, ent_map);
    if (info) {
        info->ns_verify += tv;
        info->ns_total += tv;
    }
    skv_free(e);
    return rc;
}

int skv_compact_shard(const char *src_path, const char *dst_path) {
    return skv_compact_shard_ex(src_path, dst_path, NULL, NULL, NULL, NULL);
}

/* ================================================================== v2: live engine handle
 * Hazard-pointer slots. The published object is a version {engine, generation}; a reader stores the
 * version it saw in its slot and re-checks the current pointer (sequentially consistent), so a swap
 * that replaced it in between is retried. The swapper exchanges the pointer and frees the old version
 * only once no slot holds it; the release store in skv_live_release orders the reader's last access
 * to the engine before that free. */

typedef struct {
    skv_engine *e;
    int64_t gen;
} live_ver;

struct skv_live {
    live_ver *cur; /* atomic */
    int64_t gen;   /* atomic: generation of cur (for skv_live_gen without pinning) */
    int32_t max_readers;
    int32_t *used;  /* [max_readers] slot claimed (atomic) */
    live_ver **hp;  /* [max_readers] pinned version or NULL (atomic) */
    pthread_mutex_t mu; /* serialises swaps */
    int mu_ok;
};

skv_live *skv_live_new(skv_engine *e, int32_t max_readers, int *err) {
    skv_live *lv;
    live_ver *v;
    if (err) *err = SKV_EINVAL;
    if (!e || max_readers < 1 || max_readers > 65536) return NULL;
    if (err) *err = SKV_ENOMEM;
    lv = (skv_live *)calloc(1, sizeof(skv_live));
    v = (live_ver *)malloc(sizeof(live_ver));
    if (!lv || !v) {
        free(lv);
        free(v);
        return NULL;
    }
    lv->used = (int32_t *)calloc((size_t)max_readers, sizeof(int32_t));
    lv->hp = (live_ver **)calloc((size_t)max_readers, sizeof(live_ver *));
    if (!lv->used || !lv->hp || pthread_mutex_init(&lv->mu, NULL) != 0) {
        free(lv->used);
        free(lv->hp);
        free(lv);
        free(v);
        return NULL;
    }
    lv->mu_ok = 1;
    v->e = e;
    v->gen = 0;
    lv->max_readers = max_readers;
    __atomic_store_n(&lv->gen, (int64_t)0, __ATOMIC_RELEASE);
    __atomic_store_n(&lv->cur, v, __ATOMIC_SEQ_CST);
    if (err) *err = SKV_OK;
    return lv;
}

void skv_live_free(skv_live *lv) {
    live_ver *v;
    if (!lv) return;
    v = __atomic_load_n(&lv->cur, __ATOMIC_ACQUIRE);
    if (v) {
        skv_free(v->e);
        free(v);
    }
    if (lv->mu_ok) pthread_mutex_destroy(&lv->mu);
    free(lv->used);
    free(lv->hp);
    free(lv);
}

int32_t skv_live_slot(skv_live *lv) {
    int32_t i;
    if (!lv) return SKV_EINVAL;
    for (i = 0; i < lv->max_readers; ++i) {
        int32_t z = 0;
        if (__atomic_compare_exchange_n(&lv->used[i], &z, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) return i;
    }
    return SKV_EFULL;
}

void skv_live_unslot(skv_live *lv, int32_t slot) {
    if (!lv || slot < 0 || slot >= lv->max_readers) return;
    __atomic_store_n(&lv->hp[slot], (live_ver *)NULL, __ATOMIC_RELEASE);
    __atomic_store_n(&lv->used[slot], 0, __ATOMIC_RELEASE);
}

skv_engine *skv_live_acquire(skv_live *lv, int32_t slot, int64_t *gen) {
    live_ver *v, *w;
    if (!lv || slot < 0 || slot >= lv->max_readers || !__atomic_load_n(&lv->used[slot], __ATOMIC_ACQUIRE))
        return NULL;
    v = __atomic_load_n(&lv->cur, __ATOMIC_SEQ_CST);
    for (;;) {
        __atomic_store_n(&lv->hp[slot], v, __ATOMIC_SEQ_CST);
        w = __atomic_load_n(&lv->cur, __ATOMIC_SEQ_CST);
        if (w == v) break;
        v = w;
    }
    if (gen) *gen = v->gen;
    return v->e;
}

void skv_live_release(skv_live *lv, int32_t slot) {
    if (!lv || slot < 0 || slot >= lv->max_readers) return;
    __atomic_store_n(&lv->hp[slot], (live_ver *)NULL, __ATOMIC_RELEASE);
}

int skv_live_swap(skv_live *lv, skv_engine *ne, int64_t *gen) {
    live_ver *nv, *old;
    int32_t i;
    int64_t g;
    if (!lv || !ne) return SKV_EINVAL;
    nv = (live_ver *)malloc(sizeof(live_ver));
    if (!nv) return SKV_ENOMEM;
    pthread_mutex_lock(&lv->mu);
    old = __atomic_load_n(&lv->cur, __ATOMIC_ACQUIRE);
    if (old->e == ne) {
        pthread_mutex_unlock(&lv->mu);
        free(nv);
        return SKV_EINVAL;
    }
    nv->e = ne;
    nv->gen = old->gen + 1;
    g = nv->gen;
    (void)__atomic_exchange_n(&lv->cur, nv, __ATOMIC_SEQ_CST);
    __atomic_store_n(&lv->gen, g, __ATOMIC_RELEASE);
    for (i = 0; i < lv->max_readers; ++i)
        while (__atomic_load_n(&lv->hp[i], __ATOMIC_SEQ_CST) == old) sched_yield();
    skv_free(old->e);
    free(old);
    pthread_mutex_unlock(&lv->mu);
    if (gen) *gen = g;
    return SKV_OK;
}

int64_t skv_live_gen(const skv_live *lv) { return lv ? __atomic_load_n(&lv->gen, __ATOMIC_ACQUIRE) : SKV_EINVAL; }

/* ================================================================== fused c6 float32 SIMD
 * Fused 4-bit unpack + fp16 scale + FMA float32 dot product over c6 rows.
 * Scalar reference accumulates in double and casts to float; AVX2+FMA and AVX-512F unpack 4-bit
 * nibbles directly into float32 vectors and fuse group scale * partial sum via hardware FMA. */

int skv_c6_dot_isa(void) {
#if !defined(SKV_FORCE_SCALAR) && defined(__AVX512F__)
    return 2;
#elif !defined(SKV_FORCE_SCALAR) && defined(__AVX2__) && defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

float skv_c6_dot_scalar(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d) {
    int32_t g, t, G;
    double acc = 0.0;
    if (!codes || !hs || !q || bad_dim(d)) return NAN;
    G = d / 64;
    for (g = 0; g < G; ++g) {
        const uint8_t *cb = codes + 64 * (g >> 1);
        const int sh = (g & 1) ? 4 : 0;
        const float *qg = q + 64 * g;
        const double sg = (double)skv_h2f(hs[g]);
        double s = 0.0;
        for (t = 0; t < 64; ++t) s += (double)((int32_t)((cb[t] >> sh) & 15) - 8) * (double)qg[t];
        acc += sg * s;
    }
    return (float)(acc * (double)u);
}

#if !defined(SKV_FORCE_SCALAR) && defined(__AVX2__) && defined(__FMA__)
static float c6_dot_avx2_core(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d) {
    const int32_t nb = d / 128;
    const int32_t G = d / 64;
    const __m256i m0f = _mm256_set1_epi32(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float sc[MAX_G];
    int32_t b;
    hs_to_f(hs, G, sc);
    for (b = 0; b < nb; ++b) {
        const uint8_t *cb = codes + 64 * b;
        const float *qb = q + 128 * b;
        __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
        int32_t k;
        for (k = 0; k < 8; ++k) {
            const __m128i raw = _mm_loadl_epi64((const __m128i *)(const void *)(cb + 8 * k));
            const __m256i v = _mm256_cvtepu8_epi32(raw);
            const __m256 lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(v, m0f), eight));
            const __m256 hi = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(v, 4), eight));
            g0 = _mm256_fmadd_ps(lo, _mm256_loadu_ps(qb + 8 * k), g0);
            g1 = _mm256_fmadd_ps(hi, _mm256_loadu_ps(qb + 64 + 8 * k), g1);
        }
        acc0 = _mm256_fmadd_ps(g0, _mm256_set1_ps(sc[2 * b]), acc0);
        acc1 = _mm256_fmadd_ps(g1, _mm256_set1_ps(sc[2 * b + 1]), acc1);
    }
    {
        __m256 f = _mm256_add_ps(acc0, acc1);
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(f), _mm256_extractf128_ps(f, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
        return u * _mm_cvtss_f32(h);
    }
}
#endif

float skv_c6_dot_avx2(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d) {
    if (!codes || !hs || !q || bad_dim(d)) return NAN;
#if !defined(SKV_FORCE_SCALAR) && defined(__AVX2__) && defined(__FMA__)
    return c6_dot_avx2_core(codes, hs, u, q, d);
#else
    return skv_c6_dot_scalar(codes, hs, u, q, d);
#endif
}

#if !defined(SKV_FORCE_SCALAR) && defined(__AVX512F__)
static float c6_dot_avx512_core(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d) {
    const int32_t nb = d / 128;
    const int32_t G = d / 64;
    const __m512 lut = _mm512_setr_ps(-8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f,
                                      2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    float sc[MAX_G];
    int32_t b;
    hs_to_f(hs, G, sc);
    for (b = 0; b < nb; ++b) {
        const uint8_t *cb = codes + 64 * b;
        const float *qb = q + 128 * b;
        __m512 g0 = _mm512_setzero_ps(), g1 = _mm512_setzero_ps();
        int32_t k;
        for (k = 0; k < 4; ++k) {
            const __m128i raw = _mm_loadu_si128((const __m128i *)(const void *)(cb + 16 * k));
            const __m512i v = _mm512_cvtepu8_epi32(raw);
            /* vpermps uses only bits [3:0] of each 32-bit index lane */
            const __m512 lo = _mm512_permutexvar_ps(v, lut);
            const __m512 hi = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
            g0 = _mm512_fmadd_ps(lo, _mm512_loadu_ps(qb + 16 * k), g0);
            g1 = _mm512_fmadd_ps(hi, _mm512_loadu_ps(qb + 64 + 16 * k), g1);
        }
        acc0 = _mm512_fmadd_ps(g0, _mm512_set1_ps(sc[2 * b]), acc0);
        acc1 = _mm512_fmadd_ps(g1, _mm512_set1_ps(sc[2 * b + 1]), acc1);
    }
    return u * _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

/* 2-row fused AVX-512F kernel: loads each query vector once for 2 rows, bit-identical to 2x 1-row */
static void c6_dot2_avx512_core(const uint8_t *c0, const uint16_t *h0, float u0, const uint8_t *c1,
                                const uint16_t *h1, float u1, const float *q, int32_t d, float *o0,
                                float *o1) {
    const int32_t nb = d / 128;
    const int32_t G = d / 64;
    const __m512 lut = _mm512_setr_ps(-8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f,
                                      2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    float s0[MAX_G], s1[MAX_G];
    int32_t b;
    hs_to_f(h0, G, s0);
    hs_to_f(h1, G, s1);
    for (b = 0; b < nb; ++b) {
        const uint8_t *cb0 = c0 + 64 * b, *cb1 = c1 + 64 * b;
        const float *qb = q + 128 * b;
        __m512 g00 = _mm512_setzero_ps(), g01 = _mm512_setzero_ps();
        __m512 g10 = _mm512_setzero_ps(), g11 = _mm512_setzero_ps();
        int32_t k;
        for (k = 0; k < 4; ++k) {
            const __m512 ql = _mm512_loadu_ps(qb + 16 * k);
            const __m512 qh = _mm512_loadu_ps(qb + 64 + 16 * k);
            const __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(const void *)(cb0 + 16 * k)));
            const __m512i v1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(const void *)(cb1 + 16 * k)));
            g00 = _mm512_fmadd_ps(_mm512_permutexvar_ps(v0, lut), ql, g00);
            g01 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut), qh, g01);
            g10 = _mm512_fmadd_ps(_mm512_permutexvar_ps(v1, lut), ql, g10);
            g11 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v1, 4), lut), qh, g11);
        }
        a00 = _mm512_fmadd_ps(g00, _mm512_set1_ps(s0[2 * b]), a00);
        a01 = _mm512_fmadd_ps(g01, _mm512_set1_ps(s0[2 * b + 1]), a01);
        a10 = _mm512_fmadd_ps(g10, _mm512_set1_ps(s1[2 * b]), a10);
        a11 = _mm512_fmadd_ps(g11, _mm512_set1_ps(s1[2 * b + 1]), a11);
    }
    *o0 = u0 * _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
    *o1 = u1 * _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
}
#endif

float skv_c6_dot_avx512(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d) {
    if (!codes || !hs || !q || bad_dim(d)) return NAN;
#if !defined(SKV_FORCE_SCALAR) && defined(__AVX512F__)
    return c6_dot_avx512_core(codes, hs, u, q, d);
#elif !defined(SKV_FORCE_SCALAR) && defined(__AVX2__) && defined(__FMA__)
    return c6_dot_avx2_core(codes, hs, u, q, d);
#else
    return skv_c6_dot_scalar(codes, hs, u, q, d);
#endif
}

float skv_c6_dot(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d) {
    return skv_c6_dot_avx512(codes, hs, u, q, d);
}

static float c6_dot_fast(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d) {
#if !defined(SKV_FORCE_SCALAR) && defined(__AVX512F__)
    return c6_dot_avx512_core(codes, hs, u, q, d);
#elif !defined(SKV_FORCE_SCALAR) && defined(__AVX2__) && defined(__FMA__)
    return c6_dot_avx2_core(codes, hs, u, q, d);
#else
    return skv_c6_dot_scalar(codes, hs, u, q, d);
#endif
}

static void c6_dot2_fast(const uint8_t *c0, const uint16_t *h0, float u0, const uint8_t *c1, const uint16_t *h1,
                         float u1, const float *q, int32_t d, float *o0, float *o1) {
#if !defined(SKV_FORCE_SCALAR) && defined(__AVX512F__)
    c6_dot2_avx512_core(c0, h0, u0, c1, h1, u1, q, d, o0, o1);
#else
    *o0 = c6_dot_fast(c0, h0, u0, q, d);
    *o1 = c6_dot_fast(c1, h1, u1, q, d);
#endif
}

int skv_c6_dot_batch(const uint8_t *codes, const uint16_t *hs, const float *u, int64_t n, int32_t d, const float *q,
                     float *out, int nthreads) {
    const int64_t rb = (int64_t)(d / 2), G = (int64_t)(d / 64);
    int nt = clamp_threads(nthreads);
    (void)nt;
    if (!codes || !hs || !u || !q || !out || n < 0 || bad_dim(d)) return SKV_EINVAL;
    if (!all_finite_f32(q, d)) return SKV_EINVAL;
    if (n == 0) return SKV_OK;
    if (n < 64 * (int64_t)nt) nt = 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) if (nt > 1)
#endif
    {
        int tid = 0, ntt = 1;
        int64_t p0, p1, i;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        ntt = omp_get_num_threads();
#endif
        p0 = n * tid / ntt;
        p1 = n * (tid + 1) / ntt;
        for (i = p0; i + 1 < p1; i += 2) {
            if (i + 3 < p1) {
                SKV_PF(codes + (i + 2) * rb);
                SKV_PF(codes + (i + 3) * rb);
                SKV_PF(hs + (i + 2) * G);
                SKV_PF(hs + (i + 3) * G);
            }
            c6_dot2_fast(codes + i * rb, hs + i * G, u[i], codes + (i + 1) * rb, hs + (i + 1) * G, u[i + 1], q, d,
                         out + i, out + i + 1);
        }
        if (i < p1) out[i] = c6_dot_fast(codes + i * rb, hs + i * G, u[i], q, d);
    }
    return SKV_OK;
}

/* ================================================================== packed c6 rows & 2-level IVF */

int64_t skv_c6_row_stride(int32_t d) {
    int64_t raw;
    if (bad_dim(d)) return 0;
    raw = (int64_t)(d / 2) + (int64_t)(d / 64) * 2 + 4;
    return (raw + 63) & ~(int64_t)63;
}

static float c6_dot_packed(const uint8_t *row, int32_t d, const float *q) {
    const uint16_t *hs = (const uint16_t *)(const void *)(row + d / 2);
    float u;
    memcpy(&u, row + d / 2 + (d / 64) * 2, 4);
    return c6_dot_fast(row, hs, u, q, d);
}

static void c6_dot2_packed(const uint8_t *r0, const uint8_t *r1, int32_t d, const float *q, float *o0, float *o1) {
    const int32_t h_off = d / 2;
    const int32_t u_off = h_off + (d / 64) * 2;
    const uint16_t *hs0 = (const uint16_t *)(const void *)(r0 + h_off);
    const uint16_t *hs1 = (const uint16_t *)(const void *)(r1 + h_off);
    float u0, u1;
    memcpy(&u0, r0 + u_off, 4);
    memcpy(&u1, r1 + u_off, 4);
    c6_dot2_fast(r0, hs0, u0, r1, hs1, u1, q, d, o0, o1);
}

int skv_c6_pack_rows(const float *x, int64_t m, int32_t d, uint8_t *packed, int nthreads) {
    int64_t i;
    const int64_t stride = skv_c6_row_stride(d);
    const int32_t G = d / 64, h_off = d / 2, u_off = h_off + G * 2;
    int nt = clamp_threads(nthreads);
    (void)nt;
    if (!x || !packed || m < 0 || stride == 0) return SKV_EINVAL;
    if (m == 0) return SKV_OK;
    if (!packable_f32(x, m * (int64_t)d)) return SKV_EINVAL;
    if (m < 4 * (int64_t)nt) nt = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#endif
    for (i = 0; i < m; ++i) {
        const float *xr = x + i * (int64_t)d;
        uint8_t *row = packed + i * stride;
        uint16_t *hr = (uint16_t *)(void *)(row + h_off);
        int32_t g, t;
        double num = 0.0, den = 0.0;
        float uu;
        memset(row, 0, (size_t)stride);
        memset(row, 0x88, (size_t)h_off);
        for (g = 0; g < G; ++g) {
            float amax = 0.0f, s;
            for (t = 0; t < 64; ++t) {
                float a = fabsf(xr[64 * g + t]);
                if (a > amax) amax = a;
            }
            s = group_step(amax, 1.0f);
            hr[g] = skv_f2h(s);
            (void)quant_group(xr, 64 * g, s, row, 1);
        }
        for (g = 0; g < G; ++g) {
            const double s = (double)skv_h2f(hr[g]);
            for (t = 0; t < 64; ++t) {
                const int32_t c = get_code(row, 64 * g + t);
                const double xv = (double)xr[64 * g + t];
                num += xv * xv;
                den += (s * (double)c) * xv;
            }
        }
        uu = (float)(den != 0.0 ? num / den : 1.0);
        memcpy(row + u_off, &uu, 4);
    }
    return SKV_OK;
}

int skv_c6_assign(const float *x, int64_t m, int32_t d, const uint8_t *cent_packed, int32_t n_cent, int nthreads,
                  int32_t *out_idx, float *out_score) {
    const int64_t stride = skv_c6_row_stride(d);
    int64_t i;
    int nt = clamp_threads(nthreads);
    (void)nt;
    if (!x || !cent_packed || !out_idx || m < 0 || n_cent < 1 || stride == 0) return SKV_EINVAL;
    if (m == 0) return SKV_OK;
    if (!all_finite_f32(x, m * (int64_t)d)) return SKV_EINVAL;
    if (m < 4 * (int64_t)nt) nt = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#endif
    for (i = 0; i < m; ++i) {
        const float *q = x + i * (int64_t)d;
        int32_t c, best_c = 0;
        float best_s = -INFINITY;
        for (c = 0; c + 1 < n_cent; c += 2) {
            float s0, s1;
            if (c + 3 < n_cent) {
                SKV_PF(cent_packed + (int64_t)(c + 2) * stride);
                SKV_PF(cent_packed + (int64_t)(c + 3) * stride);
            }
            c6_dot2_packed(cent_packed + (int64_t)c * stride, cent_packed + (int64_t)(c + 1) * stride, d, q, &s0, &s1);
            if (s0 > best_s) {
                best_s = s0;
                best_c = c;
            }
            if (s1 > best_s) {
                best_s = s1;
                best_c = c + 1;
            }
        }
        if (c < n_cent) {
            float s0 = c6_dot_packed(cent_packed + (int64_t)c * stride, d, q);
            if (s0 > best_s) {
                best_s = s0;
                best_c = c;
            }
        }
        out_idx[i] = best_c;
        if (out_score) out_score[i] = best_s;
    }
    return SKV_OK;
}

static int ivf_geom_ok(int64_t n_keys, int32_t d, int32_t n_coarse, int32_t n_fine, int32_t np1, int32_t np2) {
    if (n_keys < 1 || bad_dim(d)) return 0;
    if (n_coarse < 0 || n_fine < 0 || n_coarse > (1 << 24) || n_fine > (1 << 24)) return 0;
    if (n_coarse == 0 && n_fine != 0) return 0;
    if (n_fine > 0 && n_fine < n_coarse) return 0;
    if (np1 < 0 || np1 > n_coarse) return 0;
    if (np2 < 0 || (n_fine > 0 && np2 > n_fine) || (n_fine == 0 && np2 != 0)) return 0;
    return 1;
}

static int ivf_offsets_ok(int64_t n_keys, int32_t n_coarse, int32_t n_fine, const int64_t *c1_off,
                          const int64_t *c2_off) {
    int64_t i;
    if (n_coarse == 0) return 1;
    if (!c1_off) return 0;
    if (n_fine == 0) {
        if (c1_off[0] != 0 || c1_off[n_coarse] != n_keys) return 0;
        for (i = 0; i < n_coarse; ++i)
            if (c1_off[i + 1] < c1_off[i]) return 0;
    } else {
        if (!c2_off) return 0;
        if (c1_off[0] != 0 || c1_off[n_coarse] != (int64_t)n_fine) return 0;
        for (i = 0; i < n_coarse; ++i)
            if (c1_off[i + 1] < c1_off[i]) return 0;
        if (c2_off[0] != 0 || c2_off[n_fine] != n_keys) return 0;
        for (i = 0; i < n_fine; ++i)
            if (c2_off[i + 1] < c2_off[i]) return 0;
    }
    return 1;
}

static void ivf_sec_sizes(int64_t n_keys, int64_t stride, int32_t n_coarse, int32_t n_fine, int64_t *len) {
    len[SKV_IVF_S_C1] = (int64_t)n_coarse * stride;
    len[SKV_IVF_S_C1_OFF] = n_coarse > 0 ? ((int64_t)n_coarse + 1) * 8 : 0;
    len[SKV_IVF_S_C2] = (int64_t)n_fine * stride;
    len[SKV_IVF_S_C2_OFF] = n_fine > 0 ? ((int64_t)n_fine + 1) * 8 : 0;
    len[SKV_IVF_S_KEYS] = n_keys * stride;
    len[SKV_IVF_S_IDS] = n_keys * 8;
}

static int64_t ivf_layout(const int64_t *len, int64_t *off) {
    int64_t pos = SKV_SHARD_HDR_BYTES;
    int i;
    for (i = 0; i < SKV_IVF_NSEC; ++i) {
        if (i == SKV_IVF_FIRST_KEYS)
            pos = (pos + SKV_SHARD_GROUP_ALIGN - 1) / SKV_SHARD_GROUP_ALIGN * SKV_SHARD_GROUP_ALIGN;
        pos = (pos + SKV_SHARD_PAGE - 1) / SKV_SHARD_PAGE * SKV_SHARD_PAGE;
        off[i] = pos;
        pos += len[i];
    }
    return (pos + SKV_SHARD_GROUP_ALIGN - 1) / SKV_SHARD_GROUP_ALIGN * SKV_SHARD_GROUP_ALIGN;
}

static uint64_t ivf_header_hash(const uint8_t *hdr4096) {
    uint8_t buf[SKV_SHARD_HDR_BYTES];
    memcpy(buf, hdr4096, SKV_SHARD_HDR_BYTES);
    memset(buf + offsetof(skv_ivf_hdr, check), 0, sizeof(uint64_t));
    return skv_xxh64(buf, SKV_SHARD_HDR_BYTES, SKV_IVF_HASH_SEED);
}

static void ivf_hdr_sign(skv_ivf_hdr *h, uint8_t *hdr4096) {
    memset(hdr4096, 0, SKV_SHARD_HDR_BYTES);
    memcpy(hdr4096, h, sizeof(*h));
    h->check = ivf_header_hash(hdr4096);
    memcpy(hdr4096 + offsetof(skv_ivf_hdr, check), &h->check, sizeof(h->check));
}

static int ivf_verify_map(const uint8_t *map, int64_t file_bytes, const int64_t *off, const int64_t *len,
                          const uint64_t *hash, int nthreads) {
    int bad = 0, i;
    int nt = clamp_threads(nthreads);
    (void)nt;
    if (nt > SKV_IVF_NSEC + 1) nt = SKV_IVF_NSEC + 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1) reduction(+ : bad)
#endif
    for (i = 0; i <= SKV_IVF_NSEC; ++i) {
        if (i < SKV_IVF_NSEC) {
            if (skv_xxh64(len[i] > 0 ? map + off[i] : NULL, (size_t)len[i], (uint64_t)(100 + i)) != hash[i]) ++bad;
        } else {
            int si;
            int64_t pos = SKV_SHARD_HDR_BYTES, q;
            for (si = 0; si <= SKV_IVF_NSEC; ++si) {
                const int64_t end = si < SKV_IVF_NSEC ? off[si] : file_bytes;
                uint8_t acc = 0;
                for (q = pos; q < end; ++q) acc |= map[q];
                if (acc) ++bad;
                if (si < SKV_IVF_NSEC) pos = off[si] + len[si];
            }
        }
    }
    return bad ? SKV_ECHECKSUM : SKV_OK;
}

struct skv_c6_ivf_writer {
    int fd;
    char *path;
    char *tmp;
    skv_ivf_hdr h;
    int64_t off[SKV_IVF_NSEC], len[SKV_IVF_NSEC];
};

skv_c6_ivf_writer *skv_c6_ivf_writer_open(const char *path, int64_t n_keys, int32_t d, int32_t n_coarse,
                                          int32_t n_fine, int32_t default_nprobe1, int32_t default_nprobe2,
                                          const uint8_t *c1_packed, const int64_t *c1_off,
                                          const uint8_t *c2_packed, const int64_t *c2_off, int *err) {
    skv_c6_ivf_writer *w;
    int64_t stride;
    size_t pl;
    int rc = SKV_OK, i;
    if (err) *err = SKV_EINVAL;
    if (!path || !*path || !ivf_geom_ok(n_keys, d, n_coarse, n_fine, default_nprobe1, default_nprobe2)) return NULL;
    if (n_coarse > 0 && (!c1_packed || !c1_off)) return NULL;
    if (n_fine > 0 && (!c2_packed || !c2_off)) return NULL;
    if (!ivf_offsets_ok(n_keys, n_coarse, n_fine, c1_off, c2_off)) return NULL;
    stride = skv_c6_row_stride(d);
    if (err) *err = SKV_ENOMEM;
    w = (skv_c6_ivf_writer *)calloc(1, sizeof(skv_c6_ivf_writer));
    if (!w) return NULL;
    w->fd = -1;
    pl = strlen(path);
    w->path = (char *)malloc(pl + 1);
    w->tmp = (char *)malloc(pl + 64);
    if (!w->path || !w->tmp) {
        skv_c6_ivf_writer_abort(w);
        return NULL;
    }
    memcpy(w->path, path, pl + 1);
    snprintf(w->tmp, pl + 64, "%s.tmp.%ld.%lu", path, (long)getpid(),
             __atomic_add_fetch(&save_counter, 1UL, __ATOMIC_RELAXED));
    memcpy(w->h.magic, SKV_IVF_MAGIC, 8);
    w->h.version = SKV_IVF_VERSION;
    w->h.header_bytes = SKV_SHARD_HDR_BYTES;
    w->h.n_sections = SKV_IVF_NSEC;
    w->h.flags = 0;
    w->h.n_keys = n_keys;
    w->h.row_stride = stride;
    w->h.d = d;
    w->h.n_coarse = n_coarse;
    w->h.n_fine = n_fine;
    w->h.default_nprobe1 = default_nprobe1;
    w->h.default_nprobe2 = default_nprobe2;
    ivf_sec_sizes(n_keys, stride, n_coarse, n_fine, w->len);
    w->h.file_bytes = ivf_layout(w->len, w->off);
    for (i = 0; i < SKV_IVF_NSEC; ++i) {
        w->h.off[i] = w->off[i];
        w->h.len[i] = w->len[i];
    }
    snprintf(w->h.writer, sizeof(w->h.writer), "skv-engine %s", SKV_VERSION_STRING);
    w->fd = open(w->tmp, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0644);
    if (w->fd < 0) {
        if (err) *err = SKV_EIO;
        skv_c6_ivf_writer_abort(w);
        return NULL;
    }
    if (ftruncate(w->fd, (off_t)w->h.file_bytes) != 0) rc = SKV_EIO;
    if (rc == SKV_OK && w->len[SKV_IVF_S_C1] > 0)
        rc = write_all(w->fd, c1_packed, w->len[SKV_IVF_S_C1], w->off[SKV_IVF_S_C1]);
    if (rc == SKV_OK && w->len[SKV_IVF_S_C1_OFF] > 0)
        rc = write_all(w->fd, c1_off, w->len[SKV_IVF_S_C1_OFF], w->off[SKV_IVF_S_C1_OFF]);
    if (rc == SKV_OK && w->len[SKV_IVF_S_C2] > 0)
        rc = write_all(w->fd, c2_packed, w->len[SKV_IVF_S_C2], w->off[SKV_IVF_S_C2]);
    if (rc == SKV_OK && w->len[SKV_IVF_S_C2_OFF] > 0)
        rc = write_all(w->fd, c2_off, w->len[SKV_IVF_S_C2_OFF], w->off[SKV_IVF_S_C2_OFF]);
    if (rc != SKV_OK) {
        if (err) *err = rc;
        skv_c6_ivf_writer_abort(w);
        return NULL;
    }
    if (err) *err = SKV_OK;
    return w;
}

int skv_c6_ivf_writer_write_slots(skv_c6_ivf_writer *w, int64_t slot_start, int64_t count, const uint8_t *packed_rows,
                                  const int64_t *key_ids) {
    int rc;
    if (!w || slot_start < 0 || count < 0 || slot_start > w->h.n_keys - count) return SKV_EINVAL;
    if (count == 0) return SKV_OK;
    if (!packed_rows) return SKV_EINVAL;
    rc = write_all(w->fd, packed_rows, count * w->h.row_stride,
                   w->off[SKV_IVF_S_KEYS] + slot_start * w->h.row_stride);
    if (rc != SKV_OK) return rc;
    if (key_ids) {
        rc = write_all(w->fd, key_ids, count * 8, w->off[SKV_IVF_S_IDS] + slot_start * 8);
    } else {
        int64_t buf[1024], pos = 0;
        while (pos < count && rc == SKV_OK) {
            int64_t n = count - pos > 1024 ? 1024 : count - pos, j;
            for (j = 0; j < n; ++j) buf[j] = slot_start + pos + j;
            rc = write_all(w->fd, buf, n * 8, w->off[SKV_IVF_S_IDS] + (slot_start + pos) * 8);
            pos += n;
        }
    }
    return rc;
}

void skv_c6_ivf_writer_abort(skv_c6_ivf_writer *w) {
    if (!w) return;
    if (w->fd >= 0) close(w->fd);
    if (w->tmp) unlink(w->tmp);
    free(w->tmp);
    free(w->path);
    free(w);
}

int skv_c6_ivf_writer_finish(skv_c6_ivf_writer *w, int nthreads) {
    void *map = MAP_FAILED;
    uint8_t hdr4096[SKV_SHARD_HDR_BYTES];
    int nt = clamp_threads(nthreads), i, rc = SKV_OK;
    (void)nt;
    if (!w) return SKV_EINVAL;
    if (nt > SKV_IVF_NSEC) nt = SKV_IVF_NSEC;
    map = mmap(NULL, (size_t)w->h.file_bytes, PROT_READ, MAP_PRIVATE, w->fd, 0);
    if (map == MAP_FAILED) {
        rc = SKV_EIO;
        goto fail;
    }
    madvise(map, (size_t)w->h.file_bytes, MADV_SEQUENTIAL);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
#endif
    for (i = 0; i < SKV_IVF_NSEC; ++i) {
        w->h.sec_hash[i] =
            skv_xxh64(w->len[i] > 0 ? (const uint8_t *)map + w->off[i] : NULL, (size_t)w->len[i], (uint64_t)(100 + i));
    }
    madvise(map, (size_t)w->h.file_bytes, MADV_DONTNEED);
    munmap(map, (size_t)w->h.file_bytes);
    map = MAP_FAILED;
    ivf_hdr_sign(&w->h, hdr4096);
    rc = write_all(w->fd, hdr4096, SKV_SHARD_HDR_BYTES, 0);
    if (rc == SKV_OK && fsync(w->fd) != 0) rc = SKV_EIO;
    if (close(w->fd) != 0 && rc == SKV_OK) rc = SKV_EIO;
    w->fd = -1;
    if (rc == SKV_OK && rename(w->tmp, w->path) != 0) rc = SKV_EIO;
    if (rc == SKV_OK) {
        sync_dir_of(w->path);
        free(w->tmp);
        free(w->path);
        free(w);
        return SKV_OK;
    }
fail:
    if (map != MAP_FAILED) munmap(map, (size_t)w->h.file_bytes);
    skv_c6_ivf_writer_abort(w);
    return rc;
}

int skv_c6_ivf_save(const char *path, int64_t n_keys, int32_t d, int32_t n_coarse, int32_t n_fine,
                    int32_t default_nprobe1, int32_t default_nprobe2, const uint8_t *c1_packed,
                    const int64_t *c1_off, const uint8_t *c2_packed, const int64_t *c2_off,
                    const uint8_t *packed_keys, const int64_t *key_ids) {
    int err = SKV_OK, rc;
    skv_c6_ivf_writer *w;
    if (!packed_keys) return SKV_EINVAL;
    w = skv_c6_ivf_writer_open(path, n_keys, d, n_coarse, n_fine, default_nprobe1, default_nprobe2, c1_packed, c1_off,
                               c2_packed, c2_off, &err);
    if (!w) return err;
    rc = skv_c6_ivf_writer_write_slots(w, 0, n_keys, packed_keys, key_ids);
    if (rc != SKV_OK) {
        skv_c6_ivf_writer_abort(w);
        return rc;
    }
    return skv_c6_ivf_writer_finish(w, 4);
}

struct skv_c6_ivf {
    void *map;
    size_t map_len;
    int fd;
    int64_t n_keys, row_stride;
    int32_t d, n_coarse, n_fine, default_nprobe1, default_nprobe2;
    int64_t meta_off, meta_len, keys_off, keys_len;
    int64_t off[SKV_IVF_NSEC], len[SKV_IVF_NSEC];
    uint64_t sec_hash[SKV_IVF_NSEC];
    int64_t open_ns, verify_ns;
    int32_t verified;
    const uint8_t *c1;
    const int64_t *c1_off;
    const uint8_t *c2;
    const int64_t *c2_off;
    const uint8_t *keys;
    const int64_t *ids;
};

void skv_c6_ivf_free(skv_c6_ivf *idx) {
    if (!idx) return;
    if (idx->map) munmap(idx->map, idx->map_len);
    if (idx->fd >= 0) close(idx->fd);
    free(idx);
}

skv_c6_ivf *skv_c6_ivf_open(const char *path, const skv_open_opts *o, skv_c6_ivf_info *info, int *err) {
    int64_t t0 = now_ns(), tv = 0, len[SKV_IVF_NSEC], off[SKV_IVF_NSEC], fb, stride;
    int fd, i, code = SKV_EFORMAT;
    struct stat stt;
    void *map;
    skv_ivf_hdr h;
    skv_c6_ivf *idx;
    if (err) *err = SKV_EIO;
    if (!path) {
        if (err) *err = SKV_EINVAL;
        return NULL;
    }
    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    if (fstat(fd, &stt) != 0 || !S_ISREG(stt.st_mode)) {
        close(fd);
        return NULL;
    }
    if (stt.st_size < SKV_SHARD_HDR_BYTES) {
        close(fd);
        if (err) *err = SKV_EFORMAT;
        return NULL;
    }
    map = mmap(NULL, (size_t)stt.st_size, PROT_READ, MAP_PRIVATE | (o && o->populate ? MAP_POPULATE : 0), fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return NULL;
    }
    memcpy(&h, map, sizeof(h));
    if (memcmp(h.magic, SKV_IVF_MAGIC, 8) != 0) goto fail;
    if (ivf_header_hash((const uint8_t *)map) != h.check) {
        code = SKV_ECHECKSUM;
        goto fail;
    }
    if (h.version != SKV_IVF_VERSION) {
        code = SKV_EVERSION;
        goto fail;
    }
    if (h.header_bytes != SKV_SHARD_HDR_BYTES || h.n_sections != SKV_IVF_NSEC || h.flags != 0 || h.reserved0 != 0)
        goto fail;
    if (!ivf_geom_ok(h.n_keys, h.d, h.n_coarse, h.n_fine, h.default_nprobe1, h.default_nprobe2)) goto fail;
    stride = skv_c6_row_stride(h.d);
    if (h.row_stride != stride) goto fail;
    ivf_sec_sizes(h.n_keys, stride, h.n_coarse, h.n_fine, len);
    fb = ivf_layout(len, off);
    if (h.file_bytes != fb || fb != (int64_t)stt.st_size) goto fail;
    for (i = 0; i < SKV_IVF_NSEC; ++i)
        if (h.off[i] != off[i] || h.len[i] != len[i]) goto fail;
    if (o && o->verify) {
        tv = now_ns();
        if (ivf_verify_map((const uint8_t *)map, fb, off, len, h.sec_hash, o->nthreads) != SKV_OK) {
            code = SKV_ECHECKSUM;
            goto fail;
        }
        tv = now_ns() - tv;
    }
    {
        const int64_t *c1o = len[SKV_IVF_S_C1_OFF] > 0 ? (const int64_t *)(const void *)((const uint8_t *)map + off[SKV_IVF_S_C1_OFF]) : NULL;
        const int64_t *c2o = len[SKV_IVF_S_C2_OFF] > 0 ? (const int64_t *)(const void *)((const uint8_t *)map + off[SKV_IVF_S_C2_OFF]) : NULL;
        if (!ivf_offsets_ok(h.n_keys, h.n_coarse, h.n_fine, c1o, c2o)) goto fail;
    }
    if (o && o->willneed) madvise(map, (size_t)stt.st_size, MADV_WILLNEED);
    if (!o || o->kv_random)
        madvise((uint8_t *)map + off[SKV_IVF_FIRST_KEYS], (size_t)(stt.st_size - off[SKV_IVF_FIRST_KEYS]),
                MADV_RANDOM);
    idx = (skv_c6_ivf *)calloc(1, sizeof(skv_c6_ivf));
    if (!idx) {
        code = SKV_ENOMEM;
        goto fail;
    }
    idx->map = map;
    idx->map_len = (size_t)stt.st_size;
    idx->fd = fd;
    idx->n_keys = h.n_keys;
    idx->row_stride = stride;
    idx->d = h.d;
    idx->n_coarse = h.n_coarse;
    idx->n_fine = h.n_fine;
    idx->default_nprobe1 = h.default_nprobe1;
    idx->default_nprobe2 = h.default_nprobe2;
    idx->meta_off = 0;
    idx->meta_len = off[SKV_IVF_FIRST_KEYS];
    idx->keys_off = off[SKV_IVF_FIRST_KEYS];
    idx->keys_len = (int64_t)stt.st_size - off[SKV_IVF_FIRST_KEYS];
    for (i = 0; i < SKV_IVF_NSEC; ++i) {
        idx->off[i] = off[i];
        idx->len[i] = len[i];
        idx->sec_hash[i] = h.sec_hash[i];
    }
    idx->c1 = len[SKV_IVF_S_C1] > 0 ? (const uint8_t *)map + off[SKV_IVF_S_C1] : NULL;
    idx->c1_off = len[SKV_IVF_S_C1_OFF] > 0 ? (const int64_t *)(const void *)((const uint8_t *)map + off[SKV_IVF_S_C1_OFF]) : NULL;
    idx->c2 = len[SKV_IVF_S_C2] > 0 ? (const uint8_t *)map + off[SKV_IVF_S_C2] : NULL;
    idx->c2_off = len[SKV_IVF_S_C2_OFF] > 0 ? (const int64_t *)(const void *)((const uint8_t *)map + off[SKV_IVF_S_C2_OFF]) : NULL;
    idx->keys = (const uint8_t *)map + off[SKV_IVF_S_KEYS];
    idx->ids = (const int64_t *)(const void *)((const uint8_t *)map + off[SKV_IVF_S_IDS]);
    idx->open_ns = now_ns() - t0;
    idx->verify_ns = tv;
    idx->verified = o && o->verify ? 1 : 0;
    if (info) (void)skv_c6_ivf_get_info(idx, info);
    if (err) *err = SKV_OK;
    return idx;
fail:
    munmap(map, (size_t)stt.st_size);
    close(fd);
    if (err) *err = code;
    return NULL;
}

int skv_c6_ivf_get_info(const skv_c6_ivf *idx, skv_c6_ivf_info *info) {
    if (!idx || !info) return SKV_EINVAL;
    memset(info, 0, sizeof(*info));
    info->n_keys = idx->n_keys;
    info->d = idx->d;
    info->n_coarse = idx->n_coarse;
    info->n_fine = idx->n_fine;
    info->default_nprobe1 = idx->default_nprobe1;
    info->default_nprobe2 = idx->default_nprobe2;
    info->row_stride = idx->row_stride;
    info->file_bytes = (int64_t)idx->map_len;
    info->meta_bytes = idx->meta_len;
    info->keys_bytes = idx->keys_len;
    info->open_ns = idx->open_ns;
    info->verify_ns = idx->verify_ns;
    info->verified = idx->verified;
    info->isa = skv_c6_dot_isa();
    return SKV_OK;
}

int skv_c6_ivf_verify(const skv_c6_ivf *idx, int nthreads) {
    if (!idx) return SKV_EINVAL;
    return ivf_verify_map((const uint8_t *)idx->map, (int64_t)idx->map_len, idx->off, idx->len, idx->sec_hash,
                          nthreads);
}

int64_t skv_c6_ivf_resident(const skv_c6_ivf *idx, int32_t which) {
    int64_t total = 0;
    int k;
    if (!idx) return SKV_EINVAL;
    for (k = 1; k <= 2; ++k) {
        int64_t off, len, a0, a1, np, i;
        unsigned char *vec;
        if (!(which & k)) continue;
        off = k == 1 ? idx->meta_off : idx->keys_off;
        len = k == 1 ? idx->meta_len : idx->keys_len;
        if (len <= 0) continue;
        a0 = off / 4096 * 4096;
        a1 = off + len;
        np = (a1 - a0 + 4095) / 4096;
        vec = (unsigned char *)malloc((size_t)np);
        if (!vec) return SKV_ENOMEM;
        if (mincore((uint8_t *)idx->map + a0, (size_t)(a1 - a0), vec) == 0)
            for (i = 0; i < np; ++i) total += (vec[i] & 1) ? 4096 : 0;
        free(vec);
    }
    return total;
}

int skv_c6_ivf_evict(skv_c6_ivf *idx, int32_t which, int32_t mode) {
    int k;
    if (!idx) return SKV_EINVAL;
    for (k = 1; k <= 2; ++k) {
        int64_t off, len, a0, a1;
        if (!(which & k)) continue;
        off = k == 1 ? idx->meta_off : idx->keys_off;
        len = k == 1 ? idx->meta_len : idx->keys_len;
        if (len <= 0) continue;
        a0 = off / SKV_SHARD_GROUP_ALIGN * SKV_SHARD_GROUP_ALIGN;
        a1 = (off + len + SKV_SHARD_GROUP_ALIGN - 1) / SKV_SHARD_GROUP_ALIGN * SKV_SHARD_GROUP_ALIGN;
        if (a1 > (int64_t)idx->map_len) a1 = (int64_t)idx->map_len;
        madvise((uint8_t *)idx->map + a0, (size_t)(a1 - a0), MADV_DONTNEED);
        if (mode == 1) posix_fadvise(idx->fd, (off_t)a0, (off_t)(a1 - a0), POSIX_FADV_DONTNEED);
    }
    return SKV_OK;
}

/* top-n selection from scores[0..m) with ids (NULL => 0..m-1); returns selected ids sorted asc */
static int32_t ivf_select_top(const float *scores, const int32_t *ids, int32_t m, int32_t n, int32_t *sel) {
    int32_t h = 0, l, i;
    int32_t *h_pos = sel; /* store index l in 0..m-1 inside heap first */
#define IVF_WORSE(a, b)                                                                            \
    (scores[(a)] < scores[(b)] ||                                                                  \
     (scores[(a)] == scores[(b)] && ((ids ? ids[(a)] : (a)) > (ids ? ids[(b)] : (b)))))
    for (l = 0; l < m; ++l) {
        if (h < n) {
            int32_t c = h++;
            h_pos[c] = l;
            while (c > 0) {
                int32_t pa = (c - 1) / 2, tmp;
                if (!IVF_WORSE(h_pos[c], h_pos[pa])) break;
                tmp = h_pos[pa];
                h_pos[pa] = h_pos[c];
                h_pos[c] = tmp;
                c = pa;
            }
        } else if (IVF_WORSE(h_pos[0], l)) {
            int32_t c = 0;
            h_pos[0] = l;
            for (;;) {
                int32_t lc = 2 * c + 1, rc = lc + 1, sm = c, tmp;
                if (lc < h && IVF_WORSE(h_pos[lc], h_pos[sm])) sm = lc;
                if (rc < h && IVF_WORSE(h_pos[rc], h_pos[sm])) sm = rc;
                if (sm == c) break;
                tmp = h_pos[sm];
                h_pos[sm] = h_pos[c];
                h_pos[c] = tmp;
                c = sm;
            }
        }
    }
#undef IVF_WORSE
    if (ids)
        for (i = 0; i < h; ++i) sel[i] = ids[h_pos[i]];
    for (i = 1; i < h; ++i) {
        int32_t v = sel[i], j = i - 1;
        while (j >= 0 && sel[j] > v) {
            sel[j + 1] = sel[j];
            --j;
        }
        sel[j + 1] = v;
    }
    return h;
}

static int ivf_better_f32(float sa, int64_t ia, float sb, int64_t ib) { return sa > sb || (sa == sb && ia < ib); }

static void ivf_topk_push(float *ls, int64_t *li, int32_t *n, int32_t k, float sc, int64_t id) {
    int32_t pos;
    if (*n == k && !ivf_better_f32(sc, id, ls[k - 1], li[k - 1])) return;
    pos = *n < k ? (*n)++ : k - 1;
    while (pos > 0 && ivf_better_f32(sc, id, ls[pos - 1], li[pos - 1])) {
        ls[pos] = ls[pos - 1];
        li[pos] = li[pos - 1];
        --pos;
    }
    ls[pos] = sc;
    li[pos] = id;
}

static void ivf_score_rows(const uint8_t *base, int64_t stride, const int32_t *ids, int32_t m, int32_t d,
                           const float *q, float *out, int nt) {
    int ntc = (nt > 1 && m >= 64) ? nt : 1;
    (void)ntc;
#ifdef _OPENMP
#pragma omp parallel num_threads(ntc) if (ntc > 1)
#endif
    {
        int tid = 0, ntt = 1;
        int32_t p0, p1, i;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        ntt = omp_get_num_threads();
#endif
        p0 = (int32_t)(((int64_t)m * tid) / ntt);
        p1 = (int32_t)(((int64_t)m * (tid + 1)) / ntt);
        if (!ids) {
            for (i = p0; i + 1 < p1; i += 2) {
                if (i + 3 < p1) {
                    SKV_PF(base + (int64_t)(i + 2) * stride);
                    SKV_PF(base + (int64_t)(i + 3) * stride);
                }
                c6_dot2_packed(base + (int64_t)i * stride, base + (int64_t)(i + 1) * stride, d, q, out + i,
                               out + i + 1);
            }
            if (i < p1) out[i] = c6_dot_packed(base + (int64_t)i * stride, d, q);
        } else {
            for (i = p0; i + 1 < p1; i += 2) {
                if (i + 3 < p1) {
                    SKV_PF(base + (int64_t)ids[i + 2] * stride);
                    SKV_PF(base + (int64_t)ids[i + 3] * stride);
                }
                c6_dot2_packed(base + (int64_t)ids[i] * stride, base + (int64_t)ids[i + 1] * stride, d, q, out + i,
                               out + i + 1);
            }
            if (i < p1) out[i] = c6_dot_packed(base + (int64_t)ids[i] * stride, d, q);
        }
    }
}

#define IVF_STACK_N 4096
#define IVF_STACK_SEG 512

int skv_c6_ivf_query(const skv_c6_ivf *idx, const float *q, int32_t k, int32_t nprobe1, int32_t nprobe2,
                     int nthreads, int64_t *out_ids, float *out_scores, skv_c6_ivf_stats *st) {
    const int64_t t0 = now_ns();
    int64_t t1 = t0, t2 = t0, t3;
    const int32_t d = idx ? idx->d : 0;
    const int64_t stride = idx ? idx->row_stride : 0;
    int32_t np1, np2, nseg = 0, i;
    int64_t total = 0, coarse_scored = 0, fine_scored = 0;
    int nt = clamp_threads(nthreads), used_exact = 0, rc = SKV_OK;
    float cs1_stk[IVF_STACK_N], cs2_stk[IVF_STACK_N];
    int32_t sel1_stk[IVF_STACK_SEG], cand2_stk[IVF_STACK_N], sel2_stk[IVF_STACK_SEG];
    int64_t sega_stk[IVF_STACK_SEG], segb_stk[IVF_STACK_SEG], segp_stk[IVF_STACK_SEG + 1];
    float *cs1 = NULL, *cs2 = NULL;
    int32_t *sel1 = NULL, *cand2 = NULL, *sel2 = NULL;
    int64_t *seg_a = NULL, *seg_b = NULL, *seg_pref = NULL;
    int64_t thr_id[MAX_THREADS][SKV_IVF_MAX_K];
    float thr_s[MAX_THREADS][SKV_IVF_MAX_K];
    int32_t thr_n[MAX_THREADS];
    if (!idx || !q || !out_ids || !out_scores || k < 1 || k > SKV_IVF_MAX_K) return SKV_EINVAL;
    if (!all_finite_f32(q, d)) return SKV_EINVAL;
    np1 = nprobe1 < 0 ? idx->default_nprobe1 : nprobe1;
    np2 = nprobe2 < 0 ? idx->default_nprobe2 : nprobe2;
    if (idx->n_coarse == 0 || np1 == 0) {
        used_exact = 1;
        seg_a = sega_stk;
        seg_b = segb_stk;
        seg_pref = segp_stk;
        seg_a[0] = 0;
        seg_b[0] = idx->n_keys;
        nseg = 1;
        t1 = t2 = now_ns();
    } else {
        const int32_t nc = idx->n_coarse;
        int32_t n1 = (np1 > 0 && np1 < nc) ? np1 : nc;
        cs1 = nc <= IVF_STACK_N ? cs1_stk : (float *)malloc((size_t)nc * sizeof(float));
        sel1 = n1 <= IVF_STACK_SEG ? sel1_stk : (int32_t *)malloc((size_t)n1 * sizeof(int32_t));
        if (!cs1 || !sel1) {
            rc = SKV_ENOMEM;
            goto cleanup;
        }
        if (n1 < nc) {
            ivf_score_rows(idx->c1, stride, NULL, nc, d, q, cs1, nt);
            coarse_scored = nc;
            n1 = ivf_select_top(cs1, NULL, nc, n1, sel1);
        } else {
            for (i = 0; i < nc; ++i) sel1[i] = i;
        }
        t1 = now_ns();
        if (idx->n_fine == 0) {
            seg_a = n1 <= IVF_STACK_SEG ? sega_stk : (int64_t *)malloc((size_t)n1 * sizeof(int64_t));
            seg_b = n1 <= IVF_STACK_SEG ? segb_stk : (int64_t *)malloc((size_t)n1 * sizeof(int64_t));
            seg_pref = n1 <= IVF_STACK_SEG ? segp_stk : (int64_t *)malloc((size_t)(n1 + 1) * sizeof(int64_t));
            if (!seg_a || !seg_b || !seg_pref) {
                rc = SKV_ENOMEM;
                goto cleanup;
            }
            for (i = 0; i < n1; ++i) {
                const int64_t a0 = idx->c1_off[sel1[i]], b0 = idx->c1_off[sel1[i] + 1];
                if (b0 <= a0) continue;
                if (nseg > 0 && seg_b[nseg - 1] == a0)
                    seg_b[nseg - 1] = b0;
                else {
                    seg_a[nseg] = a0;
                    seg_b[nseg] = b0;
                    ++nseg;
                }
            }
            t2 = t1;
        } else {
            int64_t ncand64 = 0;
            int32_t ncand = 0, n2;
            for (i = 0; i < n1; ++i) ncand64 += idx->c1_off[sel1[i] + 1] - idx->c1_off[sel1[i]];
            ncand = (int32_t)ncand64;
            if (ncand > 0) {
                int32_t c, pos = 0;
                cand2 = ncand <= IVF_STACK_N ? cand2_stk : (int32_t *)malloc((size_t)ncand * sizeof(int32_t));
                if (!cand2) {
                    rc = SKV_ENOMEM;
                    goto cleanup;
                }
                for (i = 0; i < n1; ++i)
                    for (c = (int32_t)idx->c1_off[sel1[i]]; c < (int32_t)idx->c1_off[sel1[i] + 1]; ++c)
                        cand2[pos++] = c;
                if (np2 > 0 && np2 < ncand) {
                    n2 = np2;
                    cs2 = ncand <= IVF_STACK_N ? cs2_stk : (float *)malloc((size_t)ncand * sizeof(float));
                    sel2 = n2 <= IVF_STACK_SEG ? sel2_stk : (int32_t *)malloc((size_t)n2 * sizeof(int32_t));
                    if (!cs2 || !sel2) {
                        rc = SKV_ENOMEM;
                        goto cleanup;
                    }
                    ivf_score_rows(idx->c2, stride, cand2, ncand, d, q, cs2, nt);
                    fine_scored = ncand;
                    n2 = ivf_select_top(cs2, cand2, ncand, n2, sel2);
                } else {
                    n2 = ncand;
                    sel2 = cand2;
                }
                seg_a = n2 <= IVF_STACK_SEG ? sega_stk : (int64_t *)malloc((size_t)n2 * sizeof(int64_t));
                seg_b = n2 <= IVF_STACK_SEG ? segb_stk : (int64_t *)malloc((size_t)n2 * sizeof(int64_t));
                seg_pref = n2 <= IVF_STACK_SEG ? segp_stk : (int64_t *)malloc((size_t)(n2 + 1) * sizeof(int64_t));
                if (!seg_a || !seg_b || !seg_pref) {
                    rc = SKV_ENOMEM;
                    goto cleanup;
                }
                for (i = 0; i < n2; ++i) {
                    const int64_t a0 = idx->c2_off[sel2[i]], b0 = idx->c2_off[sel2[i] + 1];
                    if (b0 <= a0) continue;
                    if (nseg > 0 && seg_b[nseg - 1] == a0)
                        seg_b[nseg - 1] = b0;
                    else {
                        seg_a[nseg] = a0;
                        seg_b[nseg] = b0;
                        ++nseg;
                    }
                }
            }
            t2 = now_ns();
        }
    }
    if (nseg > 0) {
        seg_pref[0] = 0;
        for (i = 0; i < nseg; ++i) seg_pref[i + 1] = seg_pref[i] + (seg_b[i] - seg_a[i]);
        total = seg_pref[nseg];
    }
    {
        int nts = (nt > 1 && total >= 64) ? nt : 1;
        int tt;
        for (tt = 0; tt < nts; ++tt) thr_n[tt] = 0;
        if (total > 0) {
#ifdef _OPENMP
#pragma omp parallel num_threads(nts) if (nts > 1)
#endif
            {
                int tid = 0, ntt = 1;
                int64_t p0, p1, pp;
                int32_t sg = 0, nloc = 0;
                float *ls;
                int64_t *li;
#ifdef _OPENMP
                tid = omp_get_thread_num();
                ntt = omp_get_num_threads();
#endif
                ls = thr_s[tid];
                li = thr_id[tid];
                p0 = total * tid / ntt;
                p1 = total * (tid + 1) / ntt;
                while (sg < nseg && seg_pref[sg + 1] <= p0) ++sg;
                pp = p0;
                while (pp < p1 && sg < nseg) {
                    int64_t pos = seg_a[sg] + (pp - seg_pref[sg]);
                    const int64_t seg_end = seg_pref[sg + 1] < p1 ? seg_pref[sg + 1] : p1;
                    for (; pp + 1 < seg_end; pp += 2, pos += 2) {
                        float s0, s1;
                        if (pp + 3 < seg_end) {
                            SKV_PF(idx->keys + (pos + 2) * stride);
                            SKV_PF(idx->keys + (pos + 3) * stride);
                        }
                        c6_dot2_packed(idx->keys + pos * stride, idx->keys + (pos + 1) * stride, d, q, &s0, &s1);
                        if (nloc < k || s0 >= ls[k - 1]) ivf_topk_push(ls, li, &nloc, k, s0, idx->ids[pos]);
                        if (nloc < k || s1 >= ls[k - 1]) ivf_topk_push(ls, li, &nloc, k, s1, idx->ids[pos + 1]);
                    }
                    if (pp < seg_end) {
                        float s0 = c6_dot_packed(idx->keys + pos * stride, d, q);
                        if (nloc < k || s0 >= ls[k - 1]) ivf_topk_push(ls, li, &nloc, k, s0, idx->ids[pos]);
                        ++pp;
                    }
                    ++sg;
                }
                thr_n[tid] = nloc;
            }
        }
        {
            int32_t nout = 0;
            for (tt = 0; tt < nts; ++tt) {
                for (i = 0; i < thr_n[tt]; ++i)
                    ivf_topk_push(out_scores, out_ids, &nout, k, thr_s[tt][i], thr_id[tt][i]);
            }
            for (i = nout; i < k; ++i) {
                out_ids[i] = -1;
                out_scores[i] = -INFINITY;
            }
        }
    }
    t3 = now_ns();
    if (st) {
        st->coarse_scored = coarse_scored;
        st->fine_scored = fine_scored;
        st->keys_scored = total;
        st->ns_coarse = t1 - t0;
        st->ns_fine = t2 - t1;
        st->ns_scan = t3 - t2;
        st->ns_total = t3 - t0;
        st->used_exact = used_exact;
    }
cleanup:
    if (cs1 && cs1 != cs1_stk) free(cs1);
    if (sel1 && sel1 != sel1_stk) free(sel1);
    if (cs2 && cs2 != cs2_stk) free(cs2);
    if (sel2 && sel2 != sel2_stk && sel2 != cand2) free(sel2);
    if (cand2 && cand2 != cand2_stk) free(cand2);
    if (seg_a && seg_a != sega_stk) free(seg_a);
    if (seg_b && seg_b != segb_stk) free(seg_b);
    if (seg_pref && seg_pref != segp_stk) free(seg_pref);
    return rc;
}

int skv_c6_ivf_bench(const skv_c6_ivf *idx, const float *queries, int64_t nq, int32_t k, int32_t nprobe1,
                     int32_t nprobe2, int64_t flush_bytes, int32_t n_warm, int nthreads, int64_t *ns_out,
                     int64_t *out_ids, float *out_scores, skv_c6_ivf_stats *st) {
    volatile uint8_t *fb = NULL;
    int64_t i, tid_buf[SKV_IVF_MAX_K];
    float tsc_buf[SKV_IVF_MAX_K];
    int rc = SKV_OK;
    if (!idx || !queries || !ns_out || nq < 0 || k < 1 || k > SKV_IVF_MAX_K) return SKV_EINVAL;
    if (flush_bytes > 0) {
        fb = (volatile uint8_t *)calloc((size_t)flush_bytes, 1);
        if (!fb) return SKV_ENOMEM;
    }
    for (i = 0; i < nq && i < (int64_t)n_warm && rc == SKV_OK; ++i)
        rc = skv_c6_ivf_query(idx, queries + i * (int64_t)idx->d, k, nprobe1, nprobe2, nthreads, tid_buf, tsc_buf,
                              NULL);
    for (i = 0; i < nq && rc == SKV_OK; ++i) {
        int64_t t0, t1;
        if (fb) flush_cache(fb, flush_bytes);
        t0 = now_ns();
        rc = skv_c6_ivf_query(idx, queries + i * (int64_t)idx->d, k, nprobe1, nprobe2, nthreads,
                              out_ids ? out_ids + i * k : tid_buf, out_scores ? out_scores + i * k : tsc_buf,
                              st ? st + i : NULL);
        t1 = now_ns();
        ns_out[i] = t1 - t0;
    }
    free((void *)fb);
    return rc;
}
