/* test_world.h: shared helpers of the skv-engine C tests (unit tests, concurrency stress test,
 * shard fuzzer). Header-only (static functions): a deterministic RNG, a small random world built
 * entirely with the engine's packers (entities in T types, two-level IVF, relations with a
 * whitener, c6 arenas with zero value rows), and a brute-force reference of one step that is
 * written independently of the engine's pruning, IVF, routing-merge and append code (it uses only
 * the engine's exact score functions, which test_engine.c checks separately). */
#ifndef SKV_TEST_WORLD_H
#define SKV_TEST_WORLD_H
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "skv_engine.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__GNUC__)
#define TW_UNUSED __attribute__((unused))
#else
#define TW_UNUSED
#endif

static TW_UNUSED int64_t n_checks = 0, n_fail = 0;
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        ++n_checks;                                                                                \
        if (!(c)) {                                                                                \
            ++n_fail;                                                                              \
            if (n_fail < 40) {                                                                     \
                fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                              \
                fprintf(stderr, __VA_ARGS__);                                                      \
                fprintf(stderr, "\n");                                                             \
            }                                                                                      \
        }                                                                                          \
    } while (0)

static TW_UNUSED uint64_t rs = 88172645463325252ULL;
static TW_UNUSED uint64_t rnd(void) {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return rs;
}
static TW_UNUSED double unif(void) { return (double)(rnd() >> 11) / 9007199254740992.0; }
static TW_UNUSED double gauss(void) {
    double u1 = unif(), u2 = unif();
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
static TW_UNUSED void unit_row(float *x, int32_t d) {
    double n = 0.0;
    int32_t j;
    for (j = 0; j < d; ++j) n += (double)x[j] * x[j];
    n = sqrt(n);
    for (j = 0; j < d; ++j) x[j] = (float)(x[j] / (n > 0 ? n : 1.0));
}
static TW_UNUSED void rand_unit(float *x, int32_t d) {
    int32_t j;
    for (j = 0; j < d; ++j) x[j] = (float)gauss();
    unit_row(x, d);
}

/* ------------------------------------------------------------------ fp16 */

static TW_UNUSED int32_t code_at(const uint8_t *c, int32_t j) {
    int32_t b = j / 128, o = j % 128;
    return o < 64 ? (int32_t)(c[64 * b + o] & 15) - 8 : (int32_t)(c[64 * b + o - 64] >> 4) - 8;
}
static TW_UNUSED double ref_c6(const uint8_t *c, const uint16_t *hs, float u, const double *q, int32_t d) {
    double acc = 0.0;
    int32_t g, t, v;
    for (g = 0; g < d / 64; ++g) {
        double a[4] = {0, 0, 0, 0};
        for (t = 0; t < 16; ++t)
            for (v = 0; v < 4; ++v) a[v] += q[64 * g + 4 * t + v] * (double)code_at(c, 64 * g + 4 * t + v);
        acc += (double)skv_h2f(hs[g]) * ((a[0] + a[1]) + (a[2] + a[3]));
    }
    return acc * (double)u;
}



/* ------------------------------------------------------------------ a small world */
typedef struct {
    skv_geom g;
    skv_arrays a;
    /* owned */
    uint8_t *ec, *c1c, *c2c, *rc, *kc, *vc;
    uint16_t *ehs, *khs, *vhs;
    float *eu, *el1, *c1s, *c1l, *c2s, *c2l, *rsc, *rl1, *ku, *kl1;
    int64_t *eoff, *c2off, *vrank, *vbase;
    int32_t *c1off, *frel, *fent;
    double *gram, *wdiag, *wu;
    uint64_t *vnz;
    float *ent_f, *proto_f;
    /* v2 (world_add_v2): decoy prototypes (unit 4-bit rows of whitened vectors), veto table */
    uint8_t *dc;
    float *dsc, *dl1, *vt, *dec_f;
} world;

static TW_UNUSED void world_free(world *w) {
    free(w->ec); free(w->c1c); free(w->c2c); free(w->rc); free(w->kc); free(w->vc);
    free(w->ehs); free(w->khs); free(w->vhs);
    free(w->eu); free(w->el1); free(w->c1s); free(w->c1l); free(w->c2s); free(w->c2l);
    free(w->rsc); free(w->rl1); free(w->ku); free(w->kl1);
    free(w->eoff); free(w->c2off); free(w->vrank); free(w->vbase);
    free(w->c1off); free(w->frel); free(w->fent);
    free(w->gram); free(w->wdiag); free(w->wu); free(w->vnz);
    free(w->ent_f); free(w->proto_f);
    free(w->dc); free(w->dsc); free(w->dl1); free(w->vt); free(w->dec_f);
}

/* threads for make_world's packers (TSan builds set 1: TSan cannot see libgomp's barriers) */
static TW_UNUSED int tw_threads = 2;
/* v2 tests: every tw_twins-th entity is a near copy (look-alike) of the previous one (0: off) */
static TW_UNUSED int tw_twins = 0;

/* E entities in T types (type direction + own direction), 1-4 facts each, R relations */
static TW_UNUSED void make_world(world *w, int32_t d, int32_t dg, int32_t dr, int64_t E, int32_t R, int32_t L,
                       int32_t A, int32_t ent_fmt, int32_t ivf, int32_t wrank) {
    const int32_t T = 4, kpf = 4, Gd = d / 64, Gg = dg / 64;
    float *td = (float *)malloc((size_t)T * dg * 4), *tmp = (float *)malloc((size_t)dg * 4);
    int64_t e, f, F = 0, i, j, ar;
    float *keys, *vals;
    uint8_t *nzr;
    memset(w, 0, sizeof(*w));
    for (i = 0; i < T; ++i) rand_unit(td + i * dg, dg);
    w->eoff = (int64_t *)malloc((size_t)(E + 1) * 8);
    w->eoff[0] = 0;
    for (e = 0; e < E; ++e) w->eoff[e + 1] = w->eoff[e] + 1 + (int64_t)(rnd() % 4);
    F = w->eoff[E];
    w->frel = (int32_t *)malloc((size_t)F * 4);
    w->fent = (int32_t *)malloc((size_t)F * 4);
    for (e = 0; e < E; ++e)
        for (f = w->eoff[e]; f < w->eoff[e + 1]; ++f) {
            w->fent[f] = (int32_t)e;
            w->frel[f] = (int32_t)((e * 7 + (f - w->eoff[e]) * 3) % R);
        }
    /* entity keys: type + own (entities sorted by type: IVF-major for the coarse level) */
    w->ent_f = (float *)malloc((size_t)E * dg * 4);
    for (e = 0; e < E; ++e) {
        const int64_t ty = e * T / E;
        rand_unit(tmp, dg);
        if (tw_twins > 0 && e % tw_twins == tw_twins - 1 && e > 0 && (e - 1) * T / E == ty) {
            for (j = 0; j < dg; ++j) w->ent_f[e * dg + j] = w->ent_f[(e - 1) * dg + j] + 0.12f * tmp[j];
        } else {
            for (j = 0; j < dg; ++j) w->ent_f[e * dg + j] = tmp[j] + 0.6f * td[ty * dg + j];
        }
        unit_row(w->ent_f + e * dg, dg);
    }
    w->g.d = d;
    w->g.d_gate = dg;
    w->g.d_rel = dr;
    w->g.n_layers = L;
    w->g.n_arena = A;
    w->g.kpf = kpf;
    w->g.vpf = kpf;
    w->g.ent_fmt = ent_fmt;
    w->g.n_facts = F;
    w->g.n_ent = E;
    w->g.n_rel = R;
    w->g.w_rank = wrank;
    w->g.has_wdiag = wrank > 0;
    w->g.view_shift = L > A ? F / 3 : 0;
    w->el1 = (float *)malloc((size_t)E * 4);
    if (ent_fmt == SKV_ENT_C6) {
        w->ec = (uint8_t *)malloc((size_t)E * dg / 2);
        w->ehs = (uint16_t *)malloc((size_t)E * Gg * 2);
        w->eu = (float *)malloc((size_t)E * 4);
        skv_quant_c6_keys(w->ent_f, E, dg, w->ec, w->ehs, w->eu, w->el1, tw_threads);
    } else {
        w->ehs = (uint16_t *)malloc((size_t)E * dg * 2);
        for (e = 0; e < E; ++e) {
            double n2 = 0.0;
            for (j = 0; j < dg; ++j) {
                float v = w->ent_f[e * dg + j];
                uint32_t b;
                memcpy(&b, &v, 4);
                b = (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16; /* RNE to bf16 */
                w->ehs[e * dg + j] = (uint16_t)b;
                {
                    uint32_t bb = b << 16;
                    float fv;
                    memcpy(&fv, &bb, 4);
                    n2 += (double)fv * fv;
                }
            }
            w->el1[e] = (float)(sqrt(n2) * (1.0 + 1e-6));
        }
    }
    /* IVF: coarse = type, fine = runs of <= 8 entities */
    if (ivf) {
        int32_t nf = 0, a;
        w->c1off = (int32_t *)malloc((size_t)(T + 1) * 4);
        w->c2off = (int64_t *)malloc((size_t)(E + 1) * 8);
        w->c1off[0] = 0;
        w->c2off[0] = 0;
        for (a = 0; a < T; ++a) {
            int64_t e0 = (int64_t)a * E / T, e1 = (int64_t)(a + 1) * E / T;
            for (e = e0; e < e1; e += 8) {
                w->c2off[nf + 1] = e + 8 < e1 ? e + 8 : e1;
                ++nf;
            }
            w->c1off[a + 1] = nf;
        }
        w->g.n_coarse = T;
        w->g.n_fine = nf;
        {
            float *cf = (float *)calloc((size_t)nf * dg, 4), *cc = (float *)calloc((size_t)T * dg, 4);
            int32_t l;
            for (l = 0; l < nf; ++l)
                for (e = w->c2off[l]; e < w->c2off[l + 1]; ++e)
                    for (j = 0; j < dg; ++j) cf[(int64_t)l * dg + j] += w->ent_f[e * dg + j];
            for (a = 0; a < T; ++a)
                for (l = w->c1off[a]; l < w->c1off[a + 1]; ++l)
                    for (j = 0; j < dg; ++j) cc[(int64_t)a * dg + j] += cf[(int64_t)l * dg + j];
            for (l = 0; l < nf; ++l) unit_row(cf + (int64_t)l * dg, dg);
            for (a = 0; a < T; ++a) unit_row(cc + (int64_t)a * dg, dg);
            w->c1c = (uint8_t *)malloc((size_t)T * dg / 2);
            w->c1s = (float *)malloc((size_t)T * 4);
            w->c1l = (float *)malloc((size_t)T * 4);
            w->c2c = (uint8_t *)malloc((size_t)nf * dg / 2);
            w->c2s = (float *)malloc((size_t)nf * 4);
            w->c2l = (float *)malloc((size_t)nf * 4);
            skv_quant_u4(cc, T, dg, w->c1c, w->c1s, w->c1l, 1);
            skv_quant_u4(cf, nf, dg, w->c2c, w->c2s, w->c2l, 1);
            free(cf);
            free(cc);
        }
    }
    /* relations + whitener */
    w->proto_f = (float *)malloc((size_t)R * dr * 4);
    for (i = 0; i < R; ++i) rand_unit(w->proto_f + i * dr, dr);
    if (wrank > 0) {
        w->wdiag = (double *)malloc((size_t)dr * 8);
        w->wu = (double *)calloc((size_t)wrank * dr, 8);
        for (j = 0; j < dr; ++j) w->wdiag[j] = 0.5 + unif();
        for (i = 0; i < wrank; ++i) w->wu[i * dr + (i * 5) % dr] = 1.0; /* orthonormal axis rows */
    }
    w->rc = (uint8_t *)malloc((size_t)R * dr / 2);
    w->rsc = (float *)malloc((size_t)R * 4);
    w->rl1 = (float *)malloc((size_t)R * 4);
    w->gram = (double *)malloc((size_t)R * R * 8);
    {
        /* prototypes are stored whitened: apply D then P (no renormalisation) like skv28h */
        float *pw = (float *)malloc((size_t)R * dr * 4);
        for (i = 0; i < R; ++i) {
            double *t2 = (double *)malloc((size_t)dr * 8);
            for (j = 0; j < dr; ++j) t2[j] = (double)w->proto_f[i * dr + j] * (wrank > 0 ? w->wdiag[j] : 1.0);
            if (wrank > 0) {
                int32_t r2;
                for (r2 = 0; r2 < wrank; ++r2) {
                    double cdot = 0.0;
                    for (j = 0; j < dr; ++j) cdot += w->wu[r2 * dr + j] * t2[j];
                    for (j = 0; j < dr; ++j) t2[j] -= cdot * w->wu[r2 * dr + j];
                }
            }
            for (j = 0; j < dr; ++j) pw[i * dr + j] = (float)t2[j];
            free(t2);
        }
        skv_quant_u4(pw, R, dr, w->rc, w->rsc, w->rl1, 1);
        skv_u4_gram(w->rc, w->rsc, R, dr, w->gram);
        free(pw);
    }
    /* arenas */
    keys = (float *)malloc((size_t)F * kpf * d * 4);
    vals = (float *)malloc((size_t)F * kpf * d * 4);
    w->kc = (uint8_t *)malloc((size_t)A * F * kpf * d / 2);
    w->khs = (uint16_t *)malloc((size_t)A * F * kpf * Gd * 2);
    w->ku = (float *)malloc((size_t)A * F * kpf * 4);
    w->kl1 = (float *)malloc((size_t)A * F * kpf * 4);
    w->vc = (uint8_t *)malloc((size_t)A * F * kpf * d / 2);
    w->vhs = (uint16_t *)malloc((size_t)A * F * kpf * Gd * 2);
    nzr = (uint8_t *)malloc((size_t)F * kpf);
    {
        const int64_t VR = F * kpf, W = (VR + 63) / 64;
        uint8_t *tc = (uint8_t *)malloc((size_t)VR * d / 2);
        uint16_t *th = (uint16_t *)malloc((size_t)VR * Gd * 2);
        int64_t slot = 0;
        w->vnz = (uint64_t *)calloc((size_t)(A * W), 8);
        w->vrank = (int64_t *)malloc((size_t)(A * W) * 8);
        w->vbase = (int64_t *)malloc((size_t)(A + 1) * 8);
        for (ar = 0; ar < A; ++ar) {
            for (i = 0; i < F * kpf; ++i) {
                rand_unit(keys + i * d, d);
                for (j = 0; j < d; ++j) vals[i * d + j] = (rnd() % 7 == 0) ? 0.0f : (float)(0.05 * gauss());
                if (rnd() % 5 == 0)
                    for (j = 0; j < d; ++j) vals[i * d + j] = 0.0f;
            }
            skv_quant_c6_keys(keys, F * kpf, d, w->kc + ar * F * kpf * d / 2, w->khs + ar * F * kpf * Gd,
                                w->ku + ar * F * kpf, w->kl1 + ar * F * kpf, tw_threads);
            skv_quant_c6_vals(vals, VR, d, tc, th, nzr, tw_threads);
            w->vbase[ar] = slot;
            for (i = 0; i < W; ++i) w->vrank[ar * W + i] = 0;
            {
                int64_t cnt = 0;
                for (i = 0; i < VR; ++i) {
                    if (i % 64 == 0) w->vrank[ar * W + i / 64] = cnt;
                    if (nzr[i]) {
                        w->vnz[ar * W + i / 64] |= (uint64_t)1 << (i % 64);
                        memcpy(w->vc + (slot + cnt) * d / 2, tc + i * d / 2, (size_t)d / 2);
                        memcpy(w->vhs + (slot + cnt) * Gd, th + i * Gd, (size_t)Gd * 2);
                        ++cnt;
                    }
                }
                slot += cnt;
            }
        }
        w->vbase[A] = slot;
        free(tc);
        free(th);
    }
    free(keys);
    free(vals);
    free(nzr);
    free(td);
    free(tmp);
    w->a.ent_codes = w->ec;
    w->a.ent_hs = w->ehs;
    w->a.ent_u = w->eu;
    w->a.ent_l1 = w->el1;
    w->a.ent_fact_off = w->eoff;
    w->a.c1_codes = w->c1c;
    w->a.c1_scale = w->c1s;
    w->a.c1_l1 = w->c1l;
    w->a.c1_off = w->c1off;
    w->a.c2_codes = w->c2c;
    w->a.c2_scale = w->c2s;
    w->a.c2_l1 = w->c2l;
    w->a.c2_off = w->c2off;
    w->a.rel_codes = w->rc;
    w->a.rel_scale = w->rsc;
    w->a.rel_l1 = w->rl1;
    w->a.rel_gram = w->gram;
    w->a.w_diag = w->wdiag;
    w->a.w_u = w->wu;
    w->a.fact_rel = w->frel;
    w->a.fact_ent = w->fent;
    w->a.key_codes = w->kc;
    w->a.key_hs = w->khs;
    w->a.key_u = w->ku;
    w->a.key_l1 = w->kl1;
    w->a.val_codes = w->vc;
    w->a.val_hs = w->vhs;
    w->a.val_nz = w->vnz;
    w->a.val_rank = w->vrank;
    w->a.val_base = w->vbase;
}

/* whitening of a stored prototype exactly as make_world does it (D then P, no renormalisation) */
static TW_UNUSED void tw_whiten_proto(const world *w, const float *x, float *out) {
    const int32_t dr = w->g.d_rel, wrank = w->g.w_rank;
    double *t2 = (double *)malloc((size_t)dr * 8);
    int32_t j, r2;
    for (j = 0; j < dr; ++j) t2[j] = (double)x[j] * (wrank > 0 ? w->wdiag[j] : 1.0);
    for (r2 = 0; r2 < wrank; ++r2) {
        double cdot = 0.0;
        for (j = 0; j < dr; ++j) cdot += w->wu[r2 * dr + j] * t2[j];
        for (j = 0; j < dr; ++j) t2[j] -= cdot * w->wu[r2 * dr + j];
    }
    for (j = 0; j < dr; ++j) out[j] = (float)t2[j];
    free(t2);
}

/* v2 extension of a world: n_dec decoy relation prototypes (near stored relations, every 4th a
 * random direction), whitened and packed like the relation prototypes; veto: a per-relation
 * (Mondrian) table with some entries switched off (-inf floors / margins, res_max >= 1) */
static TW_UNUSED void world_add_v2(world *w, int32_t n_dec, int veto) {
    const int32_t dr = w->g.d_rel, R = w->g.n_rel;
    int32_t i, j;
    free(w->dc); free(w->dsc); free(w->dl1); free(w->vt); free(w->dec_f);
    w->dc = NULL; w->dsc = NULL; w->dl1 = NULL; w->vt = NULL; w->dec_f = NULL;
    if (n_dec > 0) {
        float *pw = (float *)malloc((size_t)n_dec * dr * 4), *nz = (float *)malloc((size_t)dr * 4);
        w->dec_f = (float *)malloc((size_t)n_dec * dr * 4);
        for (i = 0; i < n_dec; ++i) {
            const float *pr = w->proto_f + (int64_t)(i % R) * dr;
            rand_unit(nz, dr);
            for (j = 0; j < dr; ++j) w->dec_f[(int64_t)i * dr + j] = (i % 4 == 3) ? nz[j] : pr[j] + 0.75f * nz[j];
            unit_row(w->dec_f + (int64_t)i * dr, dr);
            tw_whiten_proto(w, w->dec_f + (int64_t)i * dr, pw + (int64_t)i * dr);
        }
        w->dc = (uint8_t *)malloc((size_t)n_dec * dr / 2);
        w->dsc = (float *)malloc((size_t)n_dec * 4);
        w->dl1 = (float *)malloc((size_t)n_dec * 4);
        skv_quant_u4(pw, n_dec, dr, w->dc, w->dsc, w->dl1, 1);
        free(pw);
        free(nz);
    }
    if (veto) {
        w->vt = (float *)malloc((size_t)R * SKV_VT_COLS * 4);
        for (i = 0; i < R; ++i) {
            float *t = w->vt + (int64_t)i * SKV_VT_COLS;
            t[SKV_VT_FLOOR] = (i % 5 == 0) ? -INFINITY : (float)(0.30 + 0.45 * unif());
            t[SKV_VT_CB_MARGIN] = (i % 4 == 1) ? -INFINITY : (float)(0.12 * unif());
            t[SKV_VT_DEC_MARGIN] = (i % 3 == 2) ? -INFINITY : (float)(-0.05 + 0.35 * unif());
            t[SKV_VT_RES_MAX] = (i % 4 == 3) ? 1.0f : ((i % 7 == 0) ? 5.0f : (float)(0.45 + 0.5 * unif()));
        }
    }
    w->g.n_dec = n_dec;
    w->g.has_rel_veto = veto ? 1 : 0;
    w->a.dec_codes = w->dc;
    w->a.dec_scale = w->dsc;
    w->a.dec_l1 = w->dl1;
    w->a.rel_veto = w->vt;
}

/* ------------------------------------------------------------------ appended facts (test-side copy) */
typedef struct {
    int64_t n_e, n_f, cap_e, cap_f;
    float *ent_f;   /* [cap_e][dg] float keys */
    uint8_t *ec;    /* c6 rows exactly as the engine quantises them (same packer, 1 thread) */
    uint16_t *ehs;
    float *eu, *el1;
    int64_t *fent;
    int32_t *frel;
    uint8_t *kc; /* [cap_f][L][kpf] key rows */
    uint16_t *khs;
    float *ku, *kl1;
    uint8_t *vc; /* [cap_f][L][vpf] value rows */
    uint16_t *vhs;
    uint8_t *vnz;
} appx;

static TW_UNUSED void appx_init(appx *ax, const world *w, int64_t cap_e, int64_t cap_f) {
    const int64_t dg = w->g.d_gate, d = w->g.d, L = w->g.n_layers, kpf = w->g.kpf, vpf = w->g.vpf;
    memset(ax, 0, sizeof(*ax));
    ax->cap_e = cap_e;
    ax->cap_f = cap_f;
    ax->ent_f = (float *)malloc((size_t)(cap_e * dg + 1) * 4);
    ax->ec = (uint8_t *)malloc((size_t)(cap_e * dg / 2 + 1));
    ax->ehs = (uint16_t *)malloc((size_t)(cap_e * dg / 64 + 1) * 2);
    ax->eu = (float *)malloc((size_t)(cap_e + 1) * 4);
    ax->el1 = (float *)malloc((size_t)(cap_e + 1) * 4);
    ax->fent = (int64_t *)malloc((size_t)(cap_f + 1) * 8);
    ax->frel = (int32_t *)malloc((size_t)(cap_f + 1) * 4);
    ax->kc = (uint8_t *)malloc((size_t)(cap_f * L * kpf * d / 2 + 1));
    ax->khs = (uint16_t *)malloc((size_t)(cap_f * L * kpf * d / 64 + 1) * 2);
    ax->ku = (float *)malloc((size_t)(cap_f * L * kpf + 1) * 4);
    ax->kl1 = (float *)malloc((size_t)(cap_f * L * kpf + 1) * 4);
    ax->vc = (uint8_t *)malloc((size_t)(cap_f * L * vpf * d / 2 + 1));
    ax->vhs = (uint16_t *)malloc((size_t)(cap_f * L * vpf * d / 64 + 1) * 2);
    ax->vnz = (uint8_t *)malloc((size_t)(cap_f * L * vpf + 1));
}

static TW_UNUSED void appx_free(appx *ax) {
    free(ax->ent_f); free(ax->ec); free(ax->ehs); free(ax->eu); free(ax->el1); free(ax->fent);
    free(ax->frel); free(ax->kc); free(ax->khs); free(ax->ku); free(ax->kl1); free(ax->vc);
    free(ax->vhs); free(ax->vnz);
    memset(ax, 0, sizeof(*ax));
}

/* appends to the engine AND records the test-side copy; returns the engine's id */
static TW_UNUSED int64_t appx_entity(appx *ax, const world *w, skv_engine *eng, const float *key) {
    const int64_t dg = w->g.d_gate;
    int64_t id = skv_append_entity(eng, key);
    if (id >= 0) {
        const int64_t j = ax->n_e++;
        memcpy(ax->ent_f + j * dg, key, (size_t)dg * 4);
        skv_quant_c6_keys(key, 1, (int32_t)dg, ax->ec + j * dg / 2, ax->ehs + j * dg / 64, ax->eu + j, ax->el1 + j, 1);
    }
    return id;
}

static TW_UNUSED int64_t appx_fact(appx *ax, const world *w, skv_engine *eng, int64_t ent, int32_t rel,
                                   const float *keys, const float *vals) {
    const int64_t d = w->g.d, L = w->g.n_layers, kpf = w->g.kpf, vpf = w->g.vpf;
    int64_t id = skv_append_fact(eng, ent, rel, keys, vals);
    if (id >= 0) {
        const int64_t f = ax->n_f++, nk = L * kpf, nv = L * vpf;
        ax->fent[f] = ent;
        ax->frel[f] = rel;
        skv_quant_c6_keys(keys, nk, (int32_t)d, ax->kc + f * nk * d / 2, ax->khs + f * nk * d / 64, ax->ku + f * nk,
                          ax->kl1 + f * nk, 1);
        skv_quant_c6_vals(vals, nv, (int32_t)d, ax->vc + f * nv * d / 2, ax->vhs + f * nv * d / 64, ax->vnz + f * nv, 1);
    }
    return id;
}

/* ------------------------------------------------------------------ brute-force reference */
typedef struct {
    int32_t k, n_route;
    int64_t route[SKV_MAX_ROUTE];
    double route_s[SKV_MAX_ROUTE];
    uint8_t *open; /* THRESH, [n_ent + cap_e] */
    int32_t n_carry; /* v2: routes carried over by begin_turn(s, 1) */
    int64_t carry[SKV_MAX_ROUTE];
    double carry_s[SKV_MAX_ROUTE];
} refsess;

static TW_UNUSED void refsess_init(refsess *r, int64_t n_ent_total, int32_t k) {
    memset(r, 0, sizeof(*r));
    r->k = k;
    r->open = (uint8_t *)calloc((size_t)n_ent_total + 1, 1);
}
/* skv_session_reset (and begin_turn(s, 0) = reset_turn: also drops the carry) */
static TW_UNUSED void refsess_reset(refsess *r, int64_t n_ent_total) {
    memset(r->open, 0, (size_t)n_ent_total + 1);
    r->n_route = 0;
    r->n_carry = 0;
}
/* the documented begin_turn semantics */
static TW_UNUSED void refsess_begin_turn(refsess *r, int64_t n_ent_total, int carry) {
    int32_t i;
    if (!carry) {
        r->n_carry = 0;
    } else if (r->n_route > 0) {
        for (i = 0; i < r->n_route; ++i) {
            r->carry[i] = r->route[i];
            r->carry_s[i] = r->route_s[i];
        }
        r->n_carry = r->n_route;
    }
    memset(r->open, 0, (size_t)n_ent_total + 1);
    r->n_route = 0;
}

/* the reference's expectation of the v2 skv_stats fields (init values = the engine's stats_init) */
typedef struct {
    int64_t top1, top2;
    double s1, s2, margin;
    int64_t veto, carried, nnew, scanned;
    int64_t rel_best, rel_veto, dec_best, rel_open;
    double rel_s1, rel_s2, rel_resid, dec_s, dec_margin;
} refstats;

static TW_UNUSED void refstats_init(refstats *x) {
    memset(x, 0, sizeof(*x));
    x->top1 = x->top2 = -1;
    x->s1 = x->s2 = x->margin = -INFINITY;
    x->rel_best = -1;
    x->rel_open = -1;
    x->dec_best = -1;
    x->dec_s = -INFINITY;
    x->dec_margin = INFINITY;
}

/* entity live mask (an entity with no live fact, incl. an appended entity without facts, is
 * never routed); dead [n_facts + appended] or NULL */
static TW_UNUSED void ref_live_mask(const world *w, const appx *ax, const uint8_t *dead, uint8_t *live) {
    const int64_t E = w->g.n_ent + (ax ? ax->n_e : 0), F = w->g.n_facts;
    int64_t e, f;
    memset(live, 0, (size_t)E + 1);
    for (e = 0; e < w->g.n_ent; ++e)
        for (f = w->eoff[e]; f < w->eoff[e + 1]; ++f)
            if (!(dead && dead[f])) live[e] = 1;
    for (f = 0; ax && f < ax->n_f; ++f)
        if (!(dead && dead[F + f])) live[ax->fent[f]] = 1;
}

static TW_UNUSED double ref_ent_score(const world *w, const appx *ax, int64_t e, const double *q) {
    const int64_t dg = w->g.d_gate;
    if (e >= w->g.n_ent) {
        const int64_t j = e - w->g.n_ent;
        return skv_c6_exact(ax->ec + j * dg / 2, ax->ehs + j * dg / 64, ax->eu[j], q, (int32_t)dg);
    }
    if (w->g.ent_fmt == SKV_ENT_C6)
        return skv_c6_exact(w->ec + e * dg / 2, w->ehs + e * (dg / 64), w->eu[e], q, (int32_t)dg);
    return skv_bf16_exact(w->ehs + e * dg, q, (int32_t)dg);
}

static int tw_rank_better(double sa, int64_t ea, double sb, int64_t eb) { return sa > sb || (sa == sb && ea < eb); }

static TW_UNUSED void tw_sort(double *s, int64_t *id, int64_t n) {
    int64_t i, j;
    for (i = 1; i < n; ++i)
        for (j = i; j > 0 && tw_rank_better(s[j], id[j], s[j - 1], id[j - 1]); --j) {
            double ts = s[j];
            int64_t ti = id[j];
            s[j] = s[j - 1];
            id[j] = id[j - 1];
            s[j - 1] = ts;
            id[j - 1] = ti;
        }
}

/* every live (allowed) entity scored exactly (no IVF); the documented TOPK / THRESH semantics incl.
 * v2: live-only routing, the allowed set (allow[e] != 0; NULL = no filter) and the TOPK top-1 vs
 * top-2 margin gate (competitors down to tau_e - max(ent_margin, 0); SKV_VETO_SHADOW only reports).
 * rst (optional) receives top1/top2/s1/s2/margin/veto, nnew and scanned. */
static TW_UNUSED void ref_route_x(const world *w, const appx *ax, refsess *r, const skv_params *p, const float *qe,
                                  const uint8_t *dead, const uint8_t *allow, refstats *rst) {
    const int64_t dg = w->g.d_gate, E = w->g.n_ent + (ax ? ax->n_e : 0);
    double *q = (double *)malloc((size_t)dg * 8), *cs = (double *)malloc((size_t)(E + 2 * SKV_MAX_ROUTE) * 8);
    int64_t *ci = (int64_t *)malloc((size_t)(E + 2 * SKV_MAX_ROUTE) * 8), e, nc = 0, j, scanned = 0, nnew = 0;
    uint8_t *live = (uint8_t *)malloc((size_t)E + 1);
    refstats dummy;
    if (!rst) rst = &dummy;
    ref_live_mask(w, ax, dead, live);
    for (j = 0; j < dg; ++j) q[j] = qe[j];
    if (p->route == SKV_ROUTE_THRESH) {
        for (e = 0; e < E; ++e) {
            if (!live[e] || (allow && !allow[e]) || r->open[e]) continue;
            ++scanned;
            if (ref_ent_score(w, ax, e, q) >= p->tau_e) {
                r->open[e] = 1;
                ++nnew;
            }
        }
    } else {
        const double tau = (double)p->tau_e, mgn = p->ent_margin > 0.0f ? (double)p->ent_margin : 0.0;
        const double floor_c = tau - mgn;
        int64_t nq = 0;
        int veto;
        for (e = 0; e < E; ++e) {
            double s;
            if (!live[e] || (allow && !allow[e])) continue;
            ++scanned;
            s = ref_ent_score(w, ax, e, q);
            if (!(s >= floor_c)) continue;
            cs[nc] = s;
            ci[nc] = e;
            ++nc;
        }
        tw_sort(cs, ci, nc);
        while (nq < nc && cs[nq] >= tau) ++nq;
        veto = nq > 0 && mgn > 0.0 && nc > 1 && !(cs[0] - cs[1] >= mgn);
        rst->top1 = nc > 0 ? ci[0] : -1;
        rst->top2 = nc > 1 ? ci[1] : -1;
        rst->s1 = nc > 0 ? cs[0] : -INFINITY;
        rst->s2 = nc > 1 ? cs[1] : -INFINITY;
        rst->margin = nc == 0 ? -INFINITY : (nc == 1 ? INFINITY : cs[0] - cs[1]);
        rst->veto = veto;
        if (veto && !(p->veto_flags & SKV_VETO_SHADOW)) nq = 0;
        if (nq > 0) {
            /* U = (running: held routes, max-updated) + entering qualifying entities; routes = top k */
            double *us = (double *)malloc((size_t)(nq + SKV_MAX_ROUTE) * 8);
            int64_t *ui = (int64_t *)malloc((size_t)(nq + SKV_MAX_ROUTE) * 8), nu = 0, i, h;
            const int full = r->n_route >= r->k;
            const double worst = full ? r->route_s[r->k - 1] : -INFINITY;
            int32_t nr, a, b;
            if (!p->route_latest)
                for (j = 0; j < r->n_route; ++j) {
                    us[nu] = r->route_s[j];
                    ui[nu] = r->route[j];
                    ++nu;
                }
            for (i = 0; i < nq; ++i) {
                h = -1;
                if (!p->route_latest)
                    for (j = 0; j < r->n_route; ++j)
                        if (ui[j] == ci[i]) h = j;
                if (h >= 0) {
                    if (cs[i] > us[h]) us[h] = cs[i];
                } else if (p->route_latest || !full || cs[i] > worst) {
                    us[nu] = cs[i];
                    ui[nu] = ci[i];
                    ++nu;
                }
            }
            tw_sort(us, ui, nu);
            nr = (int32_t)(nu < r->k ? nu : r->k);
            for (a = 0; a < nr; ++a) {
                int was = 0;
                for (b = 0; b < r->n_route; ++b) was |= r->route[b] == ui[a];
                nnew += !was;
            }
            r->n_route = nr;
            for (a = 0; a < nr; ++a) {
                r->route[a] = ui[a];
                r->route_s[a] = us[a];
            }
            free(us);
            free(ui);
        }
    }
    rst->nnew = nnew;
    rst->scanned = scanned;
    free(q);
    free(cs);
    free(ci);
    free(live);
}

static TW_UNUSED void ref_route(const world *w, const appx *ax, refsess *r, const skv_params *p, const float *qe) {
    ref_route_x(w, ax, r, p, qe, NULL, NULL, NULL);
}

/* relation gate (v2 incl. decoys, the Mondrian table and SHADOW): 1 = every relation open, else
 * ropen[] filled; rst (optional) receives the stage-2 stats exactly as the engine reports them */
static TW_UNUSED int ref_rel_x(const world *w, const skv_engine *eng, const skv_params *p, const float *qr,
                               uint8_t *ropen, refstats *rst) {
    const int32_t dr = w->g.d_rel, R = w->g.n_rel;
    double *rq = (double *)malloc((size_t)dr * 8), *sr = (double *)calloc((size_t)R, 8);
    int32_t r;
    refstats dummy;
    if (!rst) rst = &dummy;
    memset(ropen, 0, (size_t)R);
    if (p->rel_mode == SKV_REL_OFF || !qr) {
        free(rq);
        free(sr);
        rst->rel_open = -1;
        return 1;
    }
    skv_whiten(eng, qr, rq);
    for (r = 0; r < R; ++r) sr[r] = skv_u4_exact(w->rc + (int64_t)r * dr / 2, w->rsc[r], rq, dr);
    if (p->rel_mode == SKV_REL_INSTANT) {
        int64_t no = 0;
        for (r = 0; r < R; ++r) {
            ropen[r] = sr[r] >= p->tau_r;
            no += ropen[r];
        }
        rst->rel_open = no;
    } else {
        int32_t top[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nt = 0, k, m = p->res_m < 1 ? 1 : (p->res_m > 8 ? 8 : p->res_m), mm,
                veto = 0;
        const int use_dec = (p->veto_flags & SKV_VETO_DECOY) && w->g.n_dec > 0;
        const int mond = (p->veto_flags & SKV_VETO_MONDRIAN) && w->g.has_rel_veto;
        const int shadow = (p->veto_flags & SKV_VETO_SHADOW) != 0;
        double dbest = -INFINITY, resid = 0.0;
        int64_t dbi = -1;
        const float *T = NULL;
        mm = m < 2 ? 2 : m;
        if (mm > R) mm = R;
        for (k = 0; k < mm; ++k) {
            int32_t bi = -1, u2;
            for (r = 0; r < R; ++r) {
                int used = 0;
                for (u2 = 0; u2 < nt; ++u2) used |= top[u2] == r;
                if (!used && (bi < 0 || sr[r] > sr[bi])) bi = r;
            }
            top[nt++] = bi;
        }
        if (use_dec) {
            int32_t j;
            for (j = 0; j < w->g.n_dec; ++j) {
                const double ex = skv_u4_exact(w->dc + (int64_t)j * dr / 2, w->dsc[j], rq, dr);
                if (dbi < 0 || ex > dbest) {
                    dbest = ex;
                    dbi = j;
                }
            }
        }
        {
            double s1 = sr[top[0]], s2 = nt > 1 ? sr[top[1]] : -INFINITY;
            if (mond) T = w->vt + (int64_t)top[0] * SKV_VT_COLS;
            if (!(s1 >= p->tau_r) || !(s1 >= p->tau_ood)) veto |= SKV_RV_FLOOR;
            if (p->rel_margin > 0 && !(s1 - s2 >= p->rel_margin)) veto |= SKV_RV_MARGIN;
            if (p->res_max < 1.0f || (T && T[SKV_VT_RES_MAX] < 1.0f)) {
                double Lm[8][8], y[8], en = 0.0;
                int32_t mres = m < nt ? m : nt, a, b, c2, pd = 1;
                for (a = 0; a < mres && pd; ++a)
                    for (b = 0; b <= a; ++b) {
                        double v = w->gram[(int64_t)top[a] * R + top[b]];
                        for (c2 = 0; c2 < b; ++c2) v -= Lm[a][c2] * Lm[b][c2];
                        if (a == b) {
                            if (!(v > 1e-12)) {
                                pd = 0;
                                break;
                            }
                            Lm[a][a] = sqrt(v);
                        } else {
                            Lm[a][b] = v / Lm[b][b];
                        }
                    }
                if (pd)
                    for (a = 0; a < mres; ++a) {
                        double v = sr[top[a]];
                        for (c2 = 0; c2 < a; ++c2) v -= Lm[a][c2] * y[c2];
                        y[a] = v / Lm[a][a];
                        en += y[a] * y[a];
                    }
                resid = pd ? 1.0 - en : 1.0;
            }
            if (p->res_max < 1.0f && !(resid <= p->res_max)) veto |= SKV_RV_RESID;
            if (T) {
                if (!(s1 >= (double)T[SKV_VT_FLOOR])) veto |= SKV_RV_M_FLOOR;
                if (!(s1 - s2 >= (double)T[SKV_VT_CB_MARGIN])) veto |= SKV_RV_M_MARGIN;
                if (T[SKV_VT_RES_MAX] < 1.0f && !(resid <= (double)T[SKV_VT_RES_MAX])) veto |= SKV_RV_M_RESID;
            }
            if (use_dec) {
                const double thr = T ? (double)T[SKV_VT_DEC_MARGIN] : (double)p->dec_margin;
                if (!(s1 - dbest >= thr)) veto |= SKV_RV_DECOY;
            }
            rst->rel_open = 0;
            if (!((veto & 15) != 0 || (!shadow && veto != 0))) {
                ropen[top[0]] = 1;
                rst->rel_open = 1;
            }
            rst->rel_best = top[0];
            rst->rel_s1 = s1;
            rst->rel_s2 = s2;
            rst->rel_resid = resid;
            rst->rel_veto = veto;
            rst->dec_best = use_dec ? dbi : -1;
            rst->dec_s = dbest;
            rst->dec_margin = use_dec ? s1 - dbest : INFINITY;
        }
    }
    free(rq);
    free(sr);
    return 0;
}

static TW_UNUSED int ref_rel(const world *w, const skv_engine *eng, const skv_params *p, const float *qr,
                             uint8_t *ropen) {
    return ref_rel_x(w, eng, p, qr, ropen, NULL);
}

/* key / value row of global fact f (base: arena view; appended: own row per layer) */
static TW_UNUSED void ref_key(const world *w, const appx *ax, const skv_engine *eng, int32_t l, int64_t f, int64_t j,
                              const uint8_t **c, const uint16_t **h, float *u) {
    const int64_t d = w->g.d, kpf = w->g.kpf, G = d / 64;
    if (f < w->g.n_facts) {
        const int64_t KR = w->g.n_facts * kpf, g = skv_view_fact(eng, l, f);
        const int64_t kr = (int64_t)(l % w->g.n_arena) * KR + g * kpf + j;
        *c = w->kc + kr * d / 2;
        *h = w->khs + kr * G;
        *u = w->ku[kr];
    } else {
        const int64_t kr = ((f - w->g.n_facts) * w->g.n_layers + l) * kpf + j;
        *c = ax->kc + kr * d / 2;
        *h = ax->khs + kr * G;
        *u = ax->ku[kr];
    }
}

static TW_UNUSED int ref_val(const world *w, const appx *ax, const skv_engine *eng, int32_t l, int64_t f, int64_t j,
                             const uint8_t **c, const uint16_t **h) {
    const int64_t d = w->g.d, kpf = w->g.kpf, vpf = w->g.vpf, G = d / 64;
    if (f < w->g.n_facts) {
        const int32_t arena = l % w->g.n_arena;
        const int64_t VR = w->g.n_facts * vpf, W = (VR + 63) / 64, g = skv_view_fact(eng, l, f);
        const int64_t vr = g * vpf + (vpf == kpf ? j : 0);
        const uint64_t word = w->vnz[(int64_t)arena * W + vr / 64];
        int64_t slot, i;
        if (!((word >> (vr % 64)) & 1u)) return 0;
        slot = w->vbase[arena] + w->vrank[(int64_t)arena * W + vr / 64];
        for (i = 0; i < vr % 64; ++i) slot += (word >> i) & 1u;
        *c = w->vc + slot * d / 2;
        *h = w->vhs + slot * G;
        return 1;
    } else {
        const int64_t vr = ((f - w->g.n_facts) * w->g.n_layers + l) * vpf + (vpf == kpf ? j : 0);
        if (!ax->vnz[vr]) return 0;
        *c = ax->vc + vr * d / 2;
        *h = ax->vhs + vr * G;
        return 1;
    }
}

/* one step: routing (ref_route_x), carry-over, relation gate, candidates = live facts (dead[f] == 0)
 * of the routed / open (or carried) entities, then exhaustive SIC / top-k over their rows in every
 * layer. allow / rst optional (see ref_route_x / ref_rel_x). */
static TW_UNUSED void ref_step_x(const world *w, const appx *ax, const skv_engine *eng, refsess *rs_,
                                 const skv_params *p, const float *qe, const float *qr, const float *qm, int32_t nl,
                                 const uint8_t *dead, const uint8_t *allow, float *delta, int64_t *rows, double *wts,
                                 int32_t *nf, refstats *rst) {
    const int32_t d = w->g.d, R = w->g.n_rel, G = d / 64, kpf = w->g.kpf;
    const int64_t F = w->g.n_facts, FT = F + (ax ? ax->n_f : 0), E = w->g.n_ent + (ax ? ax->n_e : 0);
    uint8_t *ropen = (uint8_t *)calloc((size_t)R, 1);
    int64_t f, i, *cand = (int64_t *)malloc((size_t)(FT + 1) * 8), nc = 0;
    int32_t j, l, all_rel = 0;
    refstats dummy;
    if (!rst) rst = &dummy;
    refstats_init(rst);
    if (qe && p->gated) {
        int any = 0;
        int64_t e;
        ref_route_x(w, ax, rs_, p, qe, dead, allow, rst);
        if (p->route == SKV_ROUTE_TOPK)
            any = rs_->n_route > 0;
        else
            for (e = 0; e < E; ++e) any |= rs_->open[e];
        if (any) rs_->n_carry = 0; /* this turn has routed an entity: the carry is dropped */
    }
    if (p->gated) {
        int routed = 0;
        int64_t e;
        const int use_carry = p->route == SKV_ROUTE_TOPK && rs_->n_route == 0 && rs_->n_carry > 0;
        const int32_t nroute = use_carry ? rs_->n_carry : rs_->n_route;
        const int64_t *routes = use_carry ? rs_->carry : rs_->route;
        rst->carried = use_carry;
        if (p->route == SKV_ROUTE_TOPK)
            routed = nroute > 0;
        else
            for (e = 0; e < E; ++e) routed |= rs_->open[e];
        if (routed) {
            all_rel = ref_rel_x(w, eng, p, qr, ropen, rst);
            for (f = 0; f < FT; ++f) {
                const int64_t en = f < F ? w->fent[f] : ax->fent[f - F];
                const int32_t rl = f < F ? w->frel[f] : ax->frel[f - F];
                int ok = 0, q2;
                if (p->route == SKV_ROUTE_TOPK) {
                    for (q2 = 0; q2 < nroute; ++q2) ok |= routes[q2] == en;
                } else {
                    ok = rs_->open[en];
                }
                if (!ok || (dead && dead[f])) continue;
                if (!all_rel && !ropen[rl]) continue;
                cand[nc++] = f;
            }
        }
    } else {
        for (f = 0; f < FT; ++f)
            if (!(dead && dead[f])) cand[nc++] = f;
    }
    for (l = 0; l < nl; ++l) {
        double *res = (double *)malloc((size_t)d * 8), *acc = (double *)calloc((size_t)d, 8);
        int64_t fr[64];
        double fw[64];
        int32_t n = 0, t;
        uint8_t *used = (uint8_t *)calloc((size_t)(nc * kpf + 1), 1);
        for (j = 0; j < d; ++j) res[j] = qm[(int64_t)l * d + j];
        for (t = 0; t < (p->mode == SKV_SIC ? p->k : 1); ++t) {
            int64_t bi = -1;
            double be = 0.0;
            for (i = 0; i < nc * kpf; ++i) {
                const uint8_t *c;
                const uint16_t *h;
                float u;
                const int64_t row = cand[i / kpf] * kpf + i % kpf;
                double s;
                ref_key(w, ax, eng, l, cand[i / kpf], i % kpf, &c, &h, &u);
                s = skv_c6_exact(c, h, u, res, d);
                if (p->mode == SKV_TOPK_TAU) {
                    int32_t pos;
                    if (!(s > p->tau)) continue;
                    if (n == p->k && !(s > fw[n - 1] || (s == fw[n - 1] && row < fr[n - 1]))) continue;
                    pos = n < p->k ? n++ : p->k - 1;
                    while (pos > 0 && (s > fw[pos - 1] || (s == fw[pos - 1] && row < fr[pos - 1]))) {
                        fw[pos] = fw[pos - 1];
                        fr[pos] = fr[pos - 1];
                        --pos;
                    }
                    fw[pos] = s;
                    fr[pos] = row;
                } else {
                    if (used[i]) continue;
                    if (bi < 0 || s > be || (s == be && row < (cand[bi / kpf] * kpf + bi % kpf))) {
                        bi = i;
                        be = s;
                    }
                }
            }
            if (p->mode == SKV_SIC) {
                const uint8_t *c;
                const uint16_t *h;
                float u;
                int32_t gg, tt;
                if (bi < 0 || !(be > p->tau)) break;
                used[bi] = 1;
                ref_key(w, ax, eng, l, cand[bi / kpf], bi % kpf, &c, &h, &u);
                fr[n] = cand[bi / kpf] * kpf + bi % kpf;
                fw[n] = be;
                ++n;
                for (gg = 0; gg < G; ++gg) {
                    const double amp = (be * (double)u) * (double)skv_h2f(h[gg]);
                    for (tt = 0; tt < 64; ++tt) res[64 * gg + tt] -= amp * (double)code_at(c, 64 * gg + tt);
                }
            }
        }
        for (t = 0; t < n; ++t) {
            const uint8_t *c;
            const uint16_t *h;
            int32_t gg, tt;
            if (!ref_val(w, ax, eng, l, fr[t] / kpf, fr[t] % kpf, &c, &h)) continue;
            for (gg = 0; gg < G; ++gg) {
                const double coef = fw[t] * (double)skv_h2f(h[gg]);
                for (tt = 0; tt < 64; ++tt) acc[64 * gg + tt] += coef * (double)code_at(c, 64 * gg + tt);
            }
        }
        for (j = 0; j < d; ++j) delta[(int64_t)l * d + j] = (float)acc[j];
        for (t = 0; t < n; ++t) {
            rows[(int64_t)l * p->k + t] = fr[t];
            wts[(int64_t)l * p->k + t] = fw[t];
        }
        nf[l] = n;
        free(res);
        free(acc);
        free(used);
    }
    free(ropen);
    free(cand);
}

static TW_UNUSED void ref_step(const world *w, const appx *ax, const skv_engine *eng, refsess *rs_,
                               const skv_params *p, const float *qe, const float *qr, const float *qm, int32_t nl,
                               const uint8_t *dead, float *delta, int64_t *rows, double *wts, int32_t *nf) {
    ref_step_x(w, ax, eng, rs_, p, qe, qr, qm, nl, dead, NULL, delta, rows, wts, nf, NULL);
}

/* queries: a mention of entity e (its key + noise; every 5th token pure noise), a relation query
 * near one of e's relations (every 7th pure noise), random mid queries. ent_src(e) gives the key
 * of entity e (base or appended); tent[i] = the mentioned entity. */
static TW_UNUSED void make_tokens_ex(const world *w, const appx *ax, int64_t ntok, float *qe, float *qr, float *qm,
                                     int32_t L, int64_t *tent, int64_t e_lo, int64_t e_hi) {
    const int32_t d = w->g.d, dg = w->g.d_gate, dr = w->g.d_rel;
    int64_t i;
    int32_t j, l;
    float *noise = (float *)malloc((size_t)(dg > dr ? dg : dr) * 4);
    for (i = 0; i < ntok; ++i) {
        const int64_t e = e_lo + (int64_t)(rnd() % (uint64_t)(e_hi - e_lo));
        const float *key = e < w->g.n_ent ? w->ent_f + e * dg : ax->ent_f + (e - w->g.n_ent) * dg;
        int32_t r;
        if (e < w->g.n_ent)
            r = w->frel[w->eoff[e]];
        else
            r = (int32_t)(e % w->g.n_rel);
        tent[i] = e;
        rand_unit(noise, dg);
        for (j = 0; j < dg; ++j) qe[i * dg + j] = (i % 5 == 4) ? noise[j] : key[j] + 0.35f * noise[j];
        unit_row(qe + i * dg, dg);
        rand_unit(noise, dr);
        for (j = 0; j < dr; ++j)
            qr[i * dr + j] = (i % 7 == 6) ? noise[j] : w->proto_f[(int64_t)r * dr + j] + 0.5f * noise[j];
        unit_row(qr + i * dr, dr);
        for (l = 0; l < L; ++l) rand_unit(qm + (i * L + l) * d, d);
    }
    free(noise);
}

static TW_UNUSED void make_tokens(const world *w, int64_t ntok, float *qe, float *qr, float *qm, int32_t L,
                                  int64_t *tent) {
    make_tokens_ex(w, NULL, ntok, qe, qr, qm, L, tent, 0, w->g.n_ent);
}

#endif /* SKV_TEST_WORLD_H */
