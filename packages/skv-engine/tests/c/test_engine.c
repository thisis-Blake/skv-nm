/* test_engine.c: unit tests of the skv-engine C ABI. The same file runs under every SIMD build
 * (AVX-512 VNNI / AVX2 / scalar), the no-OpenMP build and the ASan+UBSan / TSan builds.
 * Exit status 0 iff every check passes. Temporary shards go to $SKV_TEST_TMP (default /tmp) and
 * are removed. SKV_TEST_VERBOSE=1 prints per-configuration coverage. */
#include "test_world.h"

#include <dirent.h>
#include <fcntl.h>
#include <stddef.h>
#include <sys/stat.h>

#include "skv_shard_format.h" /* white-box: header layout for the corruption tests */

static const char *tmpdir(void) {
    const char *t = getenv("SKV_TEST_TMP");
    return t && *t ? t : "/tmp";
}

/* coverage of the comparisons (a test that never fires or never routes proves nothing) */
static int64_t cov_fired = 0, cov_routed = 0, cov_veto = 0, cov_multi = 0, cov_runs = 0;
/* v2 coverage: margin-gate vetoes (acted / shadow), carried tokens, decoy / Mondrian veto bits */
static int64_t cov_ent_veto = 0, cov_ent_shadow = 0, cov_carried = 0, cov_rv_bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};

/* ------------------------------------------------------------------ basics */
static void test_basics(void) {
    char buf[160];
    size_t n = 0;
    int c, i;
    CHECK(strcmp(skv_version(), "2.0.0") == 0, "version %s", skv_version());
    CHECK(strstr(skv_build_info(), "shard=v3") != NULL, "build info %s", skv_build_info());
    CHECK(skv_sizeof(0) == sizeof(skv_geom) && skv_sizeof(1) == sizeof(skv_arrays) && skv_sizeof(2) == sizeof(skv_params) &&
              skv_sizeof(3) == sizeof(skv_stats) && skv_sizeof(4) == sizeof(skv_open_opts) &&
              skv_sizeof(5) == sizeof(skv_info) && skv_sizeof(6) == sizeof(skv_preset) &&
              skv_sizeof(7) == sizeof(skv_compact_opts) && skv_sizeof(8) == sizeof(skv_compact_info) &&
              skv_sizeof(9) == 0 && skv_sizeof(-1) == 0,
          "skv_sizeof");
    CHECK(SKV_SHARD_VERSION == 3 && SKV_SHARD_VERSION_MIN == 2 && SKV_ENGINE_VERSION_MAJOR == 2, "version macros");
    CHECK(skv_simd_path() >= 0 && skv_simd_path() <= 2, "simd path %d", skv_simd_path());
    for (c = SKV_ESTATE; c <= SKV_OK; ++c) CHECK(strcmp(skv_strerror(c), "unknown error") != 0, "strerror %d", c);
    CHECK(strcmp(skv_strerror(-77), "unknown error") == 0, "strerror unknown");
    /* XXH64 vectors computed with python-xxhash */
    CHECK(skv_xxh64("", 0, 0) == 0xef46db3751d8e999ULL, "xxh64 empty");
    CHECK(skv_xxh64(NULL, 0, 0) == 0xef46db3751d8e999ULL, "xxh64 NULL");
    CHECK(skv_xxh64("a", 1, 0) == 0xd24ec4f1a98c6e5bULL, "xxh64 a");
    CHECK(skv_xxh64("abc", 3, 0) == 0x44bc2cf5ad770999ULL, "xxh64 abc");
    CHECK(skv_xxh64("abc", 3, SKV_SHARD_HASH_SEED) == 0x78b1c20414eba117ULL, "xxh64 abc seeded");
    for (i = 0; i < 7; ++i) {
        memcpy(buf + n, "skv-engine shard v2", 19);
        n += 19;
    }
    CHECK(skv_xxh64(buf, n, 0) == 0x2d0bcf88be86a9fULL, "xxh64 133 bytes");
    CHECK(skv_xxh64(buf, n, SKV_SHARD_HASH_SEED) == 0x8d60f348a7c42db3ULL, "xxh64 133 bytes seeded");
    CHECK(sizeof(skv_shard_hdr) <= SKV_SHARD_HDR_BYTES, "header struct fits in 4 KiB");
}

/* ------------------------------------------------------------------ fp16 */
static void test_fp16(void) {
    uint32_t h;
    int bad = 0;
    for (h = 0; h < 65536; ++h) {
        float f = skv_h2f((uint16_t)h);
        if (isnan(f)) continue;
        if (skv_f2h(f) != (uint16_t)h) ++bad;
    }
    CHECK(bad == 0, "fp16 round trip: %d bad", bad);
    bad = 0;
    for (h = 0; h < 200000; ++h) {
        float f = (float)(gauss() * pow(2.0, (double)((int)(rnd() % 40) - 30)));
        uint16_t got = skv_f2h(f), best = 0;
        double bd = INFINITY;
        uint32_t c;
        for (c = (got > 2 ? got - 2u : 0u); c <= (uint32_t)got + 2u && c < 65536; ++c) {
            float v = skv_h2f((uint16_t)c);
            double dd;
            if (isnan(v) || isinf(v)) continue;
            if ((c & 0x8000u) != (got & 0x8000u)) continue;
            dd = fabs((double)v - (double)f);
            if (dd < bd || (dd == bd && (c & 1u) == 0)) {
                bd = dd;
                best = (uint16_t)c;
            }
        }
        if (fabs((double)f) < 65504.0 && best != got && !(skv_h2f(best) == 0.0f && skv_h2f(got) == 0.0f)) ++bad;
    }
    CHECK(bad == 0, "fp16 rounding: %d bad", bad);
    CHECK(skv_f2h(1.0f) == 0x3C00 && skv_f2h(-2.0f) == 0xC000 && skv_f2h(65520.0f) == 0x7C00, "fp16 consts");
    CHECK(skv_f2h(5.960464477539063e-08f) == 1 && skv_f2h(2.98e-08f) == 0, "fp16 subnormal");
}

/* ------------------------------------------------------------------ c6 rows */
static void test_c6_rows(int32_t d) {
    const int32_t m = 64, G = d / 64;
    float *x = (float *)malloc((size_t)m * d * sizeof(float));
    uint8_t *c = (uint8_t *)malloc((size_t)m * d / 2), *nz = (uint8_t *)malloc((size_t)m);
    uint16_t *hs = (uint16_t *)malloc((size_t)m * G * 2);
    float *u = (float *)malloc((size_t)m * 4), *l1 = (float *)malloc((size_t)m * 4);
    double *q = (double *)malloc((size_t)d * 8);
    int8_t *q8 = (int8_t *)malloc((size_t)d + 64);
    int32_t i, j, t, bad_err = 0, bad_bound = 0, bad_exact = 0;
    double worst = 0.0;
    for (i = 0; i < m; ++i) {
        int kind = i % 4;
        for (j = 0; j < d; ++j) {
            double v = gauss();
            if (kind == 1) v *= (j % 64 < 8) ? 10.0 : 0.01;
            if (kind == 2) v = (rnd() % 10 == 0) ? v : 0.0;
            if (kind == 3 && j >= 64 && j < 192) v = 0.0;
            x[(int64_t)i * d + j] = (float)v;
        }
        if (i != 5) unit_row(x + (int64_t)i * d, d);
    }
    for (j = 0; j < d; ++j) x[(int64_t)7 * d + j] = 0.0f;
    CHECK(skv_quant_c6_keys(x, m, d, c, hs, u, l1, 3) == SKV_OK, "quant keys");
    for (i = 0; i < m; ++i) {
        double num = 0, den = 0;
        for (j = 0; j < d; ++j) {
            const int32_t g = j / 64, cj = code_at(c + (int64_t)i * d / 2, j);
            const float s = skv_h2f(hs[(int64_t)i * G + g]);
            const double xh = (double)s * cj, xv = x[(int64_t)i * d + j];
            if (s > 0.0f && fabs(xh - xv) > 0.5 * s * 1.0001 + 1e-30 && fabs(xv) <= 7.0 * s) ++bad_err;
            if (cj < -7 || cj > 7) ++bad_err;
            num += xv * xv;
            den += xh * xv;
        }
        if (i != 7) CHECK(fabs((double)u[i] - num / den) <= 1e-5 * fabs(num / den), "unbiased u row %d", i);
    }
    CHECK(bad_err == 0, "c6 key reconstruction errors: %d", bad_err);
    CHECK(u[7] == 1.0f && l1[7] == 0.0f, "zero row key");
    for (t = 0; t < 400; ++t) {
        double nrm = 0.0;
        int qk = t % 4;
        for (j = 0; j < d; ++j) {
            q[j] = gauss();
            if (qk == 1) q[j] *= (j % 128 < 4) ? 50.0 : 1.0;
            if (qk == 2) q[j] = (j == t % d) ? 1.0 : 1e-3 * q[j];
            nrm += q[j] * q[j];
        }
        for (j = 0; j < d; ++j) q[j] /= sqrt(nrm);
        for (i = 0; i < m; ++i) {
            double a, bd, ex, rx;
            const uint8_t *cr = c + (int64_t)i * d / 2;
            const uint16_t *hr = hs + (int64_t)i * G;
            CHECK(skv_c6_approx(cr, hr, u[i], l1[i], q, d, &a, &bd) == SKV_OK, "approx");
            ex = skv_c6_exact(cr, hr, u[i], q, d);
            rx = ref_c6(cr, hr, u[i], q, d);
            if (ex != rx) ++bad_exact;
            if (fabs(ex - a) > bd) ++bad_bound;
            if (fabs(ex - a) / bd > worst) worst = fabs(ex - a) / bd;
        }
    }
    CHECK(bad_exact == 0, "c6 exact != reference: %d", bad_exact);
    CHECK(bad_bound == 0, "c6 certified bound violated: %d (worst ratio %.3f)", bad_bound, worst);
    CHECK(skv_quant_c6_vals(x, m, d, c, hs, nz, 2) == SKV_OK, "quant vals");
    CHECK(nz[7] == 0 && nz[0] == 1, "value zero flags");
    for (i = 0; i < m; ++i) {
        int any = 0;
        for (j = 0; j < d; ++j) any |= x[(int64_t)i * d + j] != 0.0f;
        CHECK(nz[i] == any, "value nz row %d", i);
    }
    /* non-finite or unpackable inputs are refused (EINVAL), never silently packed */
    {
        const float keep = x[(int64_t)3 * d + 5];
        float badv[4];
        int b;
        double sq, a, bd;
        int32_t qs;
        badv[0] = NAN;
        badv[1] = INFINITY;
        badv[2] = -INFINITY;
        badv[3] = 1e30f;
        for (b = 0; b < 4; ++b) {
            x[(int64_t)3 * d + 5] = badv[b];
            CHECK(skv_quant_c6_keys(x, m, d, c, hs, u, l1, 2) == SKV_EINVAL, "keys refuse %g", (double)badv[b]);
            CHECK(skv_quant_c6_vals(x, m, d, c, hs, nz, 2) == SKV_EINVAL, "vals refuse %g", (double)badv[b]);
            CHECK(skv_quant_u4(x, m, d, c, u, l1, 2) == SKV_EINVAL, "u4 refuse %g", (double)badv[b]);
        }
        x[(int64_t)3 * d + 5] = 458000.0f; /* the largest packable magnitude: finite fp16 scales */
        CHECK(skv_quant_c6_keys(x, m, d, c, hs, u, l1, 2) == SKV_OK, "max packable keys");
        CHECK(isfinite(skv_h2f(hs[(int64_t)3 * G])), "finite scale at the packing limit");
        CHECK(skv_quant_c6_vals(x, m, d, c, hs, nz, 2) == SKV_OK, "max packable vals");
        x[(int64_t)3 * d + 5] = keep;
        q[1] = NAN;
        CHECK(skv_quantize_query(q, d, q8, &sq, &qs) == SKV_EINVAL, "query NaN refused");
        CHECK(skv_c6_approx(c, hs, u[0], l1[0], q, d, &a, &bd) == SKV_EINVAL, "approx NaN refused");
        q[1] = INFINITY;
        CHECK(skv_quantize_query(q, d, q8, &sq, &qs) == SKV_EINVAL, "query inf refused");
        CHECK(skv_quantize_query(q, 100, q8, &sq, &qs) == SKV_EINVAL, "query bad d refused");
        CHECK(skv_quant_c6_keys(x, m, 100, c, hs, u, l1, 1) == SKV_EINVAL, "keys bad d refused");
    }
    free(x);
    free(c);
    free(nz);
    free(hs);
    free(u);
    free(l1);
    free(q);
    free(q8);
}

/* ------------------------------------------------------------------ engine test context */
#define NTOK 60
typedef struct {
    world w;
    appx ax; /* appended facts (all zero when none) */
    skv_engine *eng;
    int32_t L;
    int64_t ntok;
    float *qe, *qr, *qm;
    int64_t *tent;
    int32_t *reset; /* 0 continue, 1 reset the session, 2 new turn */
    uint8_t *dead;  /* tombstone mirror [n_facts + 64] */
} tctx;

/* tokens over entities [0, e_hi); memory queries aimed at a key of a fact of the mentioned entity */
static void ctx_tokens(tctx *c, int64_t ntok, int64_t e_hi) {
    const int32_t d = c->w.g.d, dg = c->w.g.d_gate, dr = c->w.g.d_rel, L = c->L, kpf = c->w.g.kpf;
    const int64_t F = c->w.g.n_facts;
    int64_t i;
    free(c->qe);
    free(c->qr);
    free(c->qm);
    free(c->tent);
    free(c->reset);
    c->ntok = ntok;
    c->qe = (float *)malloc((size_t)ntok * dg * 4);
    c->qr = (float *)malloc((size_t)ntok * dr * 4);
    c->qm = (float *)malloc((size_t)ntok * L * d * 4);
    c->tent = (int64_t *)malloc((size_t)ntok * 8);
    c->reset = (int32_t *)malloc((size_t)ntok * 4);
    make_tokens_ex(&c->w, &c->ax, ntok, c->qe, c->qr, c->qm, L, c->tent, 0, e_hi);
    for (i = 0; i < ntok; ++i) {
        const int64_t e = c->tent[i];
        int64_t cand[64], nc = 0, f;
        int32_t l, j;
        c->reset[i] = i % 11 == 0 ? 1 : (i % 4 == 0 ? 2 : 0);
        if (e < c->w.g.n_ent)
            for (f = c->w.eoff[e]; f < c->w.eoff[e + 1] && nc < 64; ++f) cand[nc++] = f;
        for (f = 0; f < c->ax.n_f && nc < 64; ++f)
            if (c->ax.fent[f] == e) cand[nc++] = F + f;
        if (nc == 0) continue;
        f = cand[i % nc];
        for (l = 0; l < L; ++l) {
            const uint8_t *kc;
            const uint16_t *kh;
            float u;
            float *qq = c->qm + (i * L + l) * d;
            ref_key(&c->w, &c->ax, c->eng, l, f, (int64_t)(i % kpf), &kc, &kh, &u);
            for (j = 0; j < d; ++j) qq[j] = 0.6f * qq[j] + skv_h2f(kh[j / 64]) * (float)code_at(kc, j);
            unit_row(qq, d);
        }
    }
}

static int ctx_init(tctx *c, int32_t ent_fmt, int64_t E, int64_t ntok) {
    int err = 0;
    memset(c, 0, sizeof(*c));
    c->L = 4;
    make_world(&c->w, 256, 256, 128, E, 12, c->L, 2, ent_fmt, 1, 2);
    c->eng = skv_new(&c->w.g, &c->w.a, &err);
    CHECK(c->eng != NULL && err == SKV_OK, "engine new (%d)", err);
    if (!c->eng) {
        world_free(&c->w);
        return 0;
    }
    c->dead = (uint8_t *)calloc((size_t)c->w.g.n_facts + 64, 1);
    ctx_tokens(c, ntok, c->w.g.n_ent);
    return 1;
}

static void ctx_free(tctx *c) {
    skv_free(c->eng);
    free(c->qe);
    free(c->qr);
    free(c->qm);
    free(c->tent);
    free(c->reset);
    free(c->dead);
    appx_free(&c->ax);
    world_free(&c->w);
}

static skv_params mk_params(int32_t route, int32_t latest, int32_t rel, int32_t mode) {
    skv_params p;
    skv_params_init(&p);
    p.tau_c1 = -3.0f;
    p.route_latest = latest;
    p.mode = mode;
    p.k = 3;
    p.tau = 0.25f;
    p.tau_e = 0.55f;
    p.route = route;
    p.nprobe1 = 0;
    p.nprobe2 = 0;
    p.rel_mode = rel;
    p.tau_r = 0.3f;
    p.tau_ood = 0.35f;
    p.rel_margin = rel == SKV_REL_ARGMAX ? 0.05f : 0.0f;
    p.res_max = rel == SKV_REL_ARGMAX ? 0.8f : 1.0f;
    p.res_m = 3;
    p.gated = 1;
    p.accumulate = 0;
    return p;
}

/* options of run_compare_x (all optional) */
typedef struct {
    const uint8_t *allow;  /* [n_ent + cap_e] allowed mask for the reference; NULL = no filter */
    int32_t allow_mode;    /* SKV_ALLOW_FILTER / SKV_ALLOW_ONLY (with allow) */
    int bitmap;            /* install the set with skv_session_allow_bitmap instead of the id list */
    const int32_t *reset;  /* per-token codes (0, 1 reset, 2 begin_turn(0), 3 begin_turn(1)); NULL: c->reset */
    const uint8_t *noent;  /* per token: q_ent = NULL (pronoun tokens) */
} cmpopt;

/* installs the reference mask on an engine session (ids list or bitmap form) */
static int install_allow(skv_session *s, const uint8_t *allow, int64_t Etot, int32_t mode, int bitmap) {
    int64_t e, n = 0, *ids = (int64_t *)malloc((size_t)(2 * Etot + 1) * 8);
    uint64_t *bits = (uint64_t *)calloc((size_t)(Etot + 63) / 64 + 1, 8);
    int rc;
    for (e = 0; e < Etot; ++e)
        if (allow[e]) {
            ids[n++] = e;
            if (e % 3 == 0) ids[n++] = e; /* duplicates are ignored */
            bits[e >> 6] |= (uint64_t)1 << (e & 63);
        }
    rc = bitmap ? skv_session_allow_bitmap(s, bits, Etot, mode) : skv_session_allow(s, ids, n, mode);
    free(ids);
    free(bits);
    return rc;
}

/* engine vs brute force over the context's token stream: fired rows, weights, delta, routes / open
 * set, and every v2 stats field (margin gate, carry, decoy / Mondrian veto, live-only scan counts) */
static int run_compare_x(tctx *c, const skv_params *p, int32_t top_k, int nthreads, const char *tag, const cmpopt *o) {
    const world *w = &c->w;
    const int32_t d = w->g.d, L = c->L, dg = w->g.d_gate, dr = w->g.d_rel;
    const int64_t Etot = w->g.n_ent + c->ax.cap_e;
    const int32_t *codes = o && o->reset ? o->reset : c->reset;
    const uint8_t *allow = o ? o->allow : NULL;
    const int full_probe = (p->nprobe1 <= 0 || p->nprobe1 >= w->g.n_coarse) && p->nprobe2 <= 0 && p->tau_c1 <= -2.0f;
    const int check_scan = full_probe || (allow && o->allow_mode == SKV_ALLOW_ONLY);
    skv_session *s = skv_session_new(c->eng);
    refsess r;
    float *de = (float *)malloc((size_t)L * d * 4), *dref = (float *)malloc((size_t)L * d * 4);
    int64_t re[64 * 8], rr[64 * 8], i, turns = 0, toks = 0;
    int64_t *ids = (int64_t *)malloc((size_t)(Etot + 1) * 8);
    double we[64 * 8], wr[64 * 8];
    int32_t ne[8], nr[8], l, t, bad = 0, bad_route = 0, bad_stats = 0;
    int64_t fired = 0, routed = 0, veto = 0, multi = 0;
    uint8_t *mark = (uint8_t *)calloc((size_t)Etot + 1, 1);
    refsess_init(&r, Etot, top_k);
    CHECK(s != NULL && skv_session_set_top_k_entities(s, top_k) == SKV_OK, "%s session", tag);
    if (!s) return 1;
    if (allow) CHECK(install_allow(s, allow, Etot, o->allow_mode, o->bitmap) == SKV_OK, "%s allow", tag);
    for (i = 0; i < c->ntok; ++i) {
        skv_stats st;
        refstats rst;
        int rc;
        const float *qe = (o && o->noent && o->noent[i]) ? NULL : c->qe + i * dg;
        if (codes[i] == 1) {
            skv_session_reset(s);
            refsess_reset(&r, Etot);
            if (allow) install_allow(s, allow, Etot, o->allow_mode, o->bitmap); /* a reset drops the filter */
            turns = 0;
            toks = 0;
        } else if (codes[i] == 2) {
            skv_session_reset_turn(s);
            refsess_begin_turn(&r, Etot, 0);
            ++turns;
        } else if (codes[i] == 3) {
            CHECK(skv_session_begin_turn(s, 1) == SKV_OK, "%s begin_turn", tag);
            refsess_begin_turn(&r, Etot, 1);
            ++turns;
        }
        rc = skv_step(c->eng, s, p, qe, c->qr + i * dr, c->qm + i * L * d, 0, L, de, re, we, ne, &st, nthreads);
        CHECK(rc == SKV_OK, "%s step %ld: %d", tag, (long)i, rc);
        ++toks;
        ref_step_x(w, &c->ax, c->eng, &r, p, qe, c->qr + i * dr, c->qm + i * L * d, L, c->dead, allow, dref, rr, wr, nr,
                   &rst);
        for (l = 0; l < L; ++l) {
            if (ne[l] != nr[l]) {
                ++bad;
                continue;
            }
            for (t = 0; t < ne[l]; ++t)
                if (re[l * p->k + t] != rr[l * p->k + t] || we[l * p->k + t] != wr[l * p->k + t]) ++bad;
        }
        if (memcmp(de, dref, (size_t)L * d * 4) != 0) ++bad;
        if (p->gated && p->route == SKV_ROUTE_TOPK) {
            int64_t ri[SKV_MAX_ROUTE];
            double rsc[SKV_MAX_ROUTE];
            const int32_t n = skv_session_routes(s, ri, rsc, SKV_MAX_ROUTE);
            int32_t q, cr = -1;
            if (n != r.n_route) {
                ++bad_route;
            } else {
                for (q = 0; q < n; ++q)
                    if (ri[q] != r.route[q] || rsc[q] != r.route_s[q]) ++bad_route;
            }
            if (st.route_ent != (r.n_route > 0 ? r.route[0] : -1) || st.n_open != r.n_route) ++bad_route;
            { /* effective routes (this turn's, else the carried ones) */
                const int use = r.n_route == 0 && r.n_carry > 0;
                const int32_t ner = use ? r.n_carry : r.n_route;
                const int32_t nt2 = skv_session_top_entities(s, ri, rsc, SKV_MAX_ROUTE, &cr);
                if (nt2 != ner || cr != use) {
                    ++bad_route;
                } else {
                    for (q = 0; q < nt2; ++q)
                        if (ri[q] != (use ? r.carry[q] : r.route[q]) || rsc[q] != (use ? r.carry_s[q] : r.route_s[q]))
                            ++bad_route;
                }
            }
            multi += r.n_route > 1;
        } else if (p->gated) {
            const int64_t n = skv_session_open(s, ids, Etot);
            int64_t q, nref = 0;
            for (q = 0; q < n && q < Etot; ++q)
                if (ids[q] >= 0 && ids[q] < Etot) mark[ids[q]] = 1;
            for (q = 0; q < Etot; ++q) {
                nref += r.open[q];
                if (mark[q] != r.open[q]) ++bad_route;
                mark[q] = 0;
            }
            if (n != nref || st.n_open != n) ++bad_route;
        }
        /* v2 stats */
        if (st.ent_top1 != rst.top1 || st.ent_top2 != rst.top2 || st.ent_s1 != rst.s1 || st.ent_s2 != rst.s2 ||
            st.ent_margin != rst.margin || st.ent_veto != rst.veto || st.ent_carried != rst.carried ||
            st.ent_new_open != rst.nnew)
            ++bad_stats;
        if (st.rel_best != rst.rel_best || st.rel_s1 != rst.rel_s1 || st.rel_s2 != rst.rel_s2 ||
            st.rel_resid != rst.rel_resid || st.rel_veto != rst.rel_veto || st.dec_best != rst.dec_best ||
            st.dec_s != rst.dec_s || st.dec_margin != rst.dec_margin || st.rel_open != rst.rel_open)
            ++bad_stats;
        if (check_scan && st.ent_scanned != rst.scanned) ++bad_stats;
        if (allow && o->allow_mode == SKV_ALLOW_ONLY && (st.lists1 != 0 || st.lists2 != 0 || st.cent_scored != 0))
            ++bad_stats;
        if (bad_stats && getenv("SKV_TEST_VERBOSE") && bad_stats == 1)
            fprintf(stderr, "  %s token %ld: top %ld/%ld vs %ld/%ld s %.17g/%.17g vs %.17g/%.17g veto %ld/%ld carried %ld/%ld "
                            "new %ld/%ld rel %ld/%ld rv %ld/%ld dec %ld/%ld open %ld/%ld scanned %ld/%ld\n",
                    tag, (long)i, (long)st.ent_top1, (long)st.ent_top2, (long)rst.top1, (long)rst.top2, st.ent_s1,
                    st.ent_s2, rst.s1, rst.s2, (long)st.ent_veto, (long)rst.veto, (long)st.ent_carried,
                    (long)rst.carried, (long)st.ent_new_open, (long)rst.nnew, (long)st.rel_best, (long)rst.rel_best,
                    (long)st.rel_veto, (long)rst.rel_veto, (long)st.dec_best, (long)rst.dec_best, (long)st.rel_open,
                    (long)rst.rel_open, (long)st.ent_scanned, (long)rst.scanned);
        fired += st.n_fired;
        routed += st.n_open > 0;
        veto += st.rel_veto != 0;
        if (rst.veto) {
            if (p->veto_flags & SKV_VETO_SHADOW)
                ++cov_ent_shadow;
            else
                ++cov_ent_veto;
        }
        cov_carried += rst.carried && st.n_fired > 0;
        for (t = 0; t < 8; ++t) cov_rv_bits[t] += (rst.rel_veto >> t) & 1;
    }
    CHECK(bad == 0, "%s: %d mismatches vs brute force", tag, bad);
    CHECK(bad_route == 0, "%s: %d routing mismatches vs brute force", tag, bad_route);
    CHECK(bad_stats == 0, "%s: %d stats mismatches vs brute force", tag, bad_stats);
    CHECK(skv_session_turn(s) == turns && skv_session_tokens(s) == toks, "%s turn/token counters", tag);
    if (getenv("SKV_TEST_VERBOSE") && nthreads == 1)
        printf("  %-40s fired %5ld routed %3ld vetoed %3ld multi-route %3ld\n", tag, (long)fired, (long)routed,
               (long)veto, (long)multi);
    cov_fired += fired;
    cov_routed += routed;
    cov_veto += veto;
    cov_multi += multi;
    ++cov_runs;
    free(de);
    free(dref);
    free(ids);
    free(mark);
    free(r.open);
    skv_session_free(s);
    return bad + bad_route + bad_stats;
}

static int run_compare(tctx *c, const skv_params *p, int32_t top_k, int nthreads, const char *tag) {
    return run_compare_x(c, p, top_k, nthreads, tag, NULL);
}

/* every routing / relation / stage-3 mode, top-k 1 and 3, 1 and 4 threads */
static void compare_all(tctx *c, const char *pre, int rel_all) {
    int32_t route, rel, mode, ki, nti;
    for (route = 0; route <= 2; ++route)
        for (ki = 0; ki < 2; ++ki)
            for (rel = 0; rel <= 2; ++rel)
                for (mode = 0; mode <= 1; ++mode)
                    for (nti = 0; nti < 2; ++nti) {
                        const int32_t k = ki ? 3 : 1;
                        const int nt = nti ? 4 : 1;
                        skv_params p = mk_params(route == 0 ? SKV_ROUTE_THRESH : SKV_ROUTE_TOPK, route == 2, rel, mode);
                        char tag[128];
                        if (route == 0 && ki) continue; /* THRESH ignores top-k */
                        if (!rel_all && rel == SKV_REL_INSTANT) continue;
                        snprintf(tag, sizeof(tag), "%s %s%s k%d rel%d %s nt%d", pre,
                                 route == 0 ? "thresh" : "topk", route == 1 ? "-running" : (route == 2 ? "-latest" : ""),
                                 k, rel, mode ? "sic" : "topk_tau", nt);
                        run_compare(c, &p, k, nt, tag);
                    }
    {
        int32_t m;
        for (m = 0; m <= 1; ++m) {
            skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, m);
            char tag[128];
            p.gated = 0;
            snprintf(tag, sizeof(tag), "%s ungated %s nt3", pre, m ? "sic" : "topk_tau");
            run_compare(c, &p, 1, 3, tag);
        }
    }
}

/* partial probing (IVF): thread invariance of routes and outputs; probe counts honoured */
static void test_partial(tctx *c) {
    const world *w = &c->w;
    const int32_t d = w->g.d, L = c->L, dg = w->g.d_gate, dr = w->g.d_rel;
    int cfg;
    for (cfg = 0; cfg < 4; ++cfg) {
        skv_params p = mk_params(SKV_ROUTE_TOPK, cfg & 1, SKV_REL_ARGMAX, SKV_SIC);
        const int32_t k = (cfg & 2) ? 3 : 1;
        skv_session *s1 = skv_session_new(c->eng), *s2 = skv_session_new(c->eng);
        float *d1 = (float *)malloc((size_t)L * d * 4), *d2 = (float *)malloc((size_t)L * d * 4);
        int64_t r1[64 * 4], r2[64 * 4], i;
        double w1[64 * 4], w2[64 * 4];
        int32_t n1[4], n2[4], bad = 0, badp = 0;
        p.tau_c1 = 0.2f;
        p.nprobe1 = 2;
        p.nprobe2 = 3;
        p.tau_ood = 0.3f;
        p.rel_margin = 0.0f;
        p.res_max = 1.0f;
        p.res_m = 2;
        skv_session_set_top_k_entities(s1, k);
        skv_session_set_top_k_entities(s2, k);
        for (i = 0; i < c->ntok; ++i) {
            skv_stats a, b;
            int64_t ra[8], rb[8];
            double sa[8], sb[8];
            int32_t na, nb, t, l;
            if (c->reset[i] == 1) {
                skv_session_reset(s1);
                skv_session_reset(s2);
            } else if (c->reset[i] == 2) {
                skv_session_reset_turn(s1);
                skv_session_reset_turn(s2);
            }
            skv_step(c->eng, s1, &p, c->qe + i * dg, c->qr + i * dr, c->qm + i * L * d, 0, L, d1, r1, w1, n1, &a, 1);
            skv_step(c->eng, s2, &p, c->qe + i * dg, c->qr + i * dr, c->qm + i * L * d, 0, L, d2, r2, w2, n2, &b, 5);
            if (memcmp(d1, d2, (size_t)L * d * 4) || memcmp(n1, n2, sizeof(n1)) || a.route_ent != b.route_ent) ++bad;
            for (l = 0; l < L; ++l)
                for (t = 0; t < n1[l] && t < n2[l]; ++t)
                    if (r1[l * 3 + t] != r2[l * 3 + t] || w1[l * 3 + t] != w2[l * 3 + t]) ++bad;
            na = skv_session_routes(s1, ra, sa, 8);
            nb = skv_session_routes(s2, rb, sb, 8);
            if (na != nb || memcmp(ra, rb, (size_t)na * 8) || memcmp(sa, sb, (size_t)na * 8)) ++bad;
            if (a.lists2 > 3 || a.lists1 > 2 || a.ent_scanned != b.ent_scanned) ++badp;
        }
        CHECK(bad == 0, "thread invariance with partial probing (cfg %d): %d", cfg, bad);
        CHECK(badp == 0, "probe counts (cfg %d): %d", cfg, badp);
        skv_session_free(s1);
        skv_session_free(s2);
        free(d1);
        free(d2);
    }
}

/* tombstones: dead facts never fire, restore is bit-identical, mirrored brute-force comparisons */
static void test_tombstones(tctx *c) {
    const world *w = &c->w;
    const int32_t d = w->g.d, L = c->L, dg = w->g.d_gate;
    const int64_t F = w->g.n_facts;
    skv_params p = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_OFF, SKV_SIC);
    skv_session *s = skv_session_new(c->eng);
    float *d0 = (float *)malloc((size_t)L * d * 4), *d1 = (float *)malloc((size_t)L * d * 4);
    int64_t r0[64 * 4], i, nd = -1, f;
    double w0[64 * 4];
    int32_t n0[4], l, t, fired_dead = 0, nset = 0;
    for (i = 0; i < 12; ++i) {
        f = w->eoff[c->tent[i]];
        skv_session_reset(s);
        skv_step(c->eng, s, &p, c->qe + i * dg, NULL, c->qm + i * L * d, 0, L, d0, NULL, NULL, NULL, NULL, 2);
        CHECK(skv_tombstone_fact(c->eng, f) == SKV_OK && skv_is_dead(c->eng, f) == 1, "tombstone");
        CHECK(skv_tombstone_fact(c->eng, f) == SKV_OK, "tombstone twice");
        skv_counts(c->eng, NULL, NULL, &nd);
        CHECK(nd == 1, "n_dead after double tombstone: %ld", (long)nd);
        skv_session_reset(s);
        skv_step(c->eng, s, &p, c->qe + i * dg, NULL, c->qm + i * L * d, 0, L, d1, r0, w0, n0, NULL, 2);
        for (l = 0; l < L; ++l)
            for (t = 0; t < n0[l]; ++t) fired_dead += r0[l * 3 + t] / 4 == f;
        CHECK(skv_restore_fact(c->eng, f) == SKV_OK && skv_is_dead(c->eng, f) == 0, "restore");
        CHECK(skv_restore_fact(c->eng, f) == SKV_OK, "restore twice");
        skv_counts(c->eng, NULL, NULL, &nd);
        CHECK(nd == 0, "n_dead after restore: %ld", (long)nd);
        skv_session_reset(s);
        skv_step(c->eng, s, &p, c->qe + i * dg, NULL, c->qm + i * L * d, 0, L, d1, NULL, NULL, NULL, NULL, 2);
        CHECK(memcmp(d0, d1, (size_t)L * d * 4) == 0, "restore bit-identical");
    }
    CHECK(fired_dead == 0, "tombstoned fact fired %d times", fired_dead);
    /* ~15 % of the facts dead (incl. some mentioned entities' first facts), brute-force mirrored */
    for (f = 0; f < F; ++f)
        if (rnd() % 7 == 0 || (f % 97) == 3) {
            c->dead[f] = 1;
            skv_tombstone_fact(c->eng, f);
            ++nset;
        }
    skv_counts(c->eng, NULL, NULL, &nd);
    CHECK(nd == nset, "n_dead %ld vs %d", (long)nd, nset);
    {
        skv_params q1 = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_ARGMAX, SKV_SIC);
        skv_params q2 = mk_params(SKV_ROUTE_TOPK, 0, SKV_REL_INSTANT, SKV_TOPK_TAU);
        skv_params q3 = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_SIC);
        skv_params q4 = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_TOPK_TAU);
        q4.gated = 0;
        run_compare(c, &q1, 1, 1, "dead thresh argmax sic");
        run_compare(c, &q2, 3, 4, "dead topk-running k3 instant topk_tau nt4");
        run_compare(c, &q3, 2, 2, "dead topk-latest k2 sic nt2");
        run_compare(c, &q4, 1, 3, "dead ungated topk_tau nt3");
    }
    for (f = 0; f < F; ++f)
        if (c->dead[f]) {
            c->dead[f] = 0;
            skv_restore_fact(c->eng, f);
        }
    skv_counts(c->eng, NULL, NULL, &nd);
    CHECK(nd == 0, "n_dead after restoring all: %ld", (long)nd);
    skv_session_free(s);
    free(d0);
    free(d1);
}

/* skv_route_batch: per-query top-k (fresh state, latest) = brute force; thread invariance */
static void test_route_batch(tctx *c) {
    const world *w = &c->w;
    const int32_t dg = w->g.d_gate, k = 3;
    const int64_t n = c->ntok, Etot = w->g.n_ent + c->ax.n_e;
    skv_params p = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_OFF, SKV_SIC); /* route_batch forces TOPK latest */
    skv_params pl = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_SIC);
    int64_t *e1 = (int64_t *)malloc((size_t)n * k * 8), *e4 = (int64_t *)malloc((size_t)n * k * 8);
    double *s1 = (double *)malloc((size_t)n * k * 8), *s4 = (double *)malloc((size_t)n * k * 8);
    int64_t *sc1 = (int64_t *)malloc((size_t)n * 8), *sc4 = (int64_t *)malloc((size_t)n * 8), i;
    float *qbad = (float *)malloc((size_t)n * dg * 4);
    int32_t bad = 0, j, any = 0;
    p.tau_e = 0.25f; /* low enough that same-type entities qualify too: 2+ routes per query */
    pl.tau_e = 0.25f;
    CHECK(skv_route_batch(c->eng, &p, n, c->qe, k, e1, s1, sc1, 1) == SKV_OK, "route_batch");
    CHECK(skv_route_batch(c->eng, &p, n, c->qe, k, e4, s4, sc4, 4) == SKV_OK, "route_batch nt4");
    CHECK(memcmp(e1, e4, (size_t)n * k * 8) == 0 && memcmp(s1, s4, (size_t)n * k * 8) == 0 &&
              memcmp(sc1, sc4, (size_t)n * 8) == 0,
          "route_batch thread invariance");
    for (i = 0; i < n; ++i) {
        refsess r;
        refstats rst;
        refsess_init(&r, Etot, k);
        ref_route_x(w, &c->ax, &r, &pl, c->qe + i * dg, c->dead, NULL, &rst);
        for (j = 0; j < k; ++j) {
            const int64_t re = j < r.n_route ? r.route[j] : -1;
            const double rsv = j < r.n_route ? r.route_s[j] : -INFINITY;
            if (e1[i * k + j] != re || s1[i * k + j] != rsv) ++bad;
        }
        any += r.n_route > 1;
        if (sc1[i] != rst.scanned) ++bad; /* every live entity (v2: entities without a live fact are skipped) */
        free(r.open);
    }
    CHECK(bad == 0, "route_batch vs brute force: %d", bad);
    CHECK(any > 0, "route_batch: no query with 2+ routes (weak test)");
    memcpy(qbad, c->qe, (size_t)n * dg * 4);
    qbad[5 * (int64_t)dg + 7] = NAN;
    CHECK(skv_route_batch(c->eng, &p, n, qbad, k, e4, s4, NULL, 2) == SKV_EINVAL, "route_batch NaN query");
    CHECK(e4[5 * k] == -1, "route_batch NaN query unrouted");
    bad = 0;
    for (i = 0; i < n; ++i)
        if (i != 5)
            for (j = 0; j < k; ++j) bad += e4[i * k + j] != e1[i * k + j];
    CHECK(bad == 0, "route_batch other queries unaffected by a NaN query");
    CHECK(skv_route_batch(c->eng, &p, n, c->qe, 0, e4, s4, NULL, 1) == SKV_EINVAL, "route_batch k=0");
    CHECK(skv_route_batch(c->eng, &p, n, c->qe, SKV_MAX_ROUTE + 1, e4, s4, NULL, 1) == SKV_EINVAL, "route_batch k=9");
    CHECK(skv_route_batch(c->eng, &p, 0, c->qe, 1, e4, s4, NULL, 1) == SKV_OK, "route_batch n=0");
    free(e1);
    free(e4);
    free(s1);
    free(s4);
    free(sc1);
    free(sc4);
    free(qbad);
}

/* skv_bench_tokens (C timer, resets, turns, top-k) == the same loop of skv_step */
static void test_bench(tctx *c) {
    const world *w = &c->w;
    const int32_t d = w->g.d, L = c->L, dg = w->g.d_gate, dr = w->g.d_rel;
    const int64_t n = c->ntok;
    skv_params p = mk_params(SKV_ROUTE_TOPK, 0, SKV_REL_ARGMAX, SKV_SIC);
    int64_t *ns = (int64_t *)malloc((size_t)n * 8), *rows = (int64_t *)malloc((size_t)n * L * 3 * 8), i;
    int32_t *nf = (int32_t *)malloc((size_t)n * L * 4), *timed = (int32_t *)malloc((size_t)n * 4);
    double *wt = (double *)malloc((size_t)n * L * 3 * 8);
    float *dl = (float *)malloc((size_t)n * L * d * 4), *dm = (float *)malloc((size_t)L * d * 4);
    skv_stats *st = (skv_stats *)malloc((size_t)n * sizeof(skv_stats));
    skv_session *s = skv_session_new(c->eng);
    int32_t bad = 0, badt = 0, l, t;
    for (i = 0; i < n; ++i) timed[i] = (int32_t)(i % 2);
    CHECK(skv_bench_tokens(c->eng, &p, n, c->qe, c->qr, c->qm, 0, L, c->reset, timed, 1 << 20, 5, 2, 2, ns, nf, rows,
                           wt, dl, st) == SKV_OK,
          "bench_tokens");
    skv_session_set_top_k_entities(s, 2);
    for (i = 0; i < n; ++i) {
        int64_t rr[64 * 4];
        double ww[64 * 4];
        int32_t nn[4];
        if (c->reset[i] == 1) skv_session_reset(s);
        if (c->reset[i] == 2) skv_session_reset_turn(s);
        skv_step(c->eng, s, &p, c->qe + i * dg, c->qr + i * dr, c->qm + i * L * d, 0, L, dm, rr, ww, nn, NULL, 1);
        if (memcmp(dm, dl + i * L * d, (size_t)L * d * 4) != 0) ++bad;
        for (l = 0; l < L; ++l) {
            if (nn[l] != nf[i * L + l]) {
                ++bad;
                continue;
            }
            for (t = 0; t < nn[l]; ++t)
                if (rr[l * 3 + t] != rows[(i * L + l) * 3 + t] || ww[l * 3 + t] != wt[(i * L + l) * 3 + t]) ++bad;
        }
        if (timed[i] ? ns[i] < 0 : ns[i] != -1) ++badt;
    }
    CHECK(bad == 0, "bench_tokens == step loop: %d", bad);
    CHECK(badt == 0, "bench_tokens timing flags: %d", badt);
    CHECK(skv_bench_tokens(c->eng, &p, n, c->qe, c->qr, c->qm, 0, L, c->reset, timed, 0, 0, 0, 1, ns, NULL, NULL,
                           NULL, NULL, NULL) == SKV_EINVAL,
          "bench_tokens top_k 0");
    skv_session_free(s);
    free(ns);
    free(rows);
    free(nf);
    free(timed);
    free(wt);
    free(dl);
    free(dm);
    free(st);
}

/* argument validation: every bad input returns a clean code and leaves the session unchanged */
static void test_api(tctx *c) {
    world *w = &c->w;
    const int32_t d = w->g.d, L = c->L, dg = w->g.d_gate, dr = w->g.d_rel;
    const int64_t F = w->g.n_facts;
    skv_params p = mk_params(SKV_ROUTE_TOPK, 0, SKV_REL_ARGMAX, SKV_SIC), q;
    skv_session *s = skv_session_new(c->eng), *sf;
    skv_engine *e2;
    float *de = (float *)malloc((size_t)L * d * 4), *qm = (float *)malloc((size_t)L * d * 4);
    float *qe = (float *)malloc((size_t)dg * 4), *qr = (float *)malloc((size_t)dr * 4), *ones;
    double *wq = (double *)malloc((size_t)dr * 8);
    int64_t r0[8], r1[8], ent = -2;
    double s0[8], s1[8];
    int32_t n0, n1, rel = -2, i;
    int err = 0;
    int64_t tok0;
    memcpy(qe, c->qe, (size_t)dg * 4);
    memcpy(qr, c->qr, (size_t)dr * 4);
    memcpy(qm, c->qm, (size_t)L * d * 4);
    skv_session_set_top_k_entities(s, 3);
    CHECK(skv_step(c->eng, s, &p, qe, qr, qm, 0, L, de, NULL, NULL, NULL, NULL, 1) == SKV_OK, "valid step");
    n0 = skv_session_routes(s, r0, s0, 8);
    tok0 = skv_session_tokens(s);
    CHECK(skv_step(NULL, s, &p, qe, qr, qm, 0, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "NULL engine");
    CHECK(skv_step(c->eng, NULL, &p, qe, qr, qm, 0, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "NULL session");
    CHECK(skv_step(c->eng, s, NULL, qe, qr, qm, 0, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "NULL params");
    CHECK(skv_step(c->eng, s, &p, qe, qr, NULL, 0, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "NULL q_mid");
    CHECK(skv_step(c->eng, s, &p, qe, qr, qm, 0, L, NULL, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "NULL delta");
    CHECK(skv_step(c->eng, s, &p, qe, qr, qm, -1, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "layer0 -1");
    CHECK(skv_step(c->eng, s, &p, qe, qr, qm, 0, 0, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "nl 0");
    CHECK(skv_step(c->eng, s, &p, qe, qr, qm, 1, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "layers > L");
    e2 = skv_new(&w->g, &w->a, &err);
    CHECK(e2 != NULL, "second engine");
    sf = skv_session_new(e2);
    CHECK(skv_step(c->eng, sf, &p, qe, qr, qm, 0, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "foreign session");
    skv_session_free(sf);
    skv_free(e2);
    for (i = 0; i < 12; ++i) {
        q = p;
        switch (i) {
        case 0: q.k = 0; break;
        case 1: q.k = 65; break;
        case 2: q.mode = 2; break;
        case 3: q.rel_mode = 3; break;
        case 4: q.rel_mode = -1; break;
        case 5: q.route = 2; break;
        case 6: q.tau = NAN; break;
        case 7: q.tau_e = NAN; break;
        case 8: q.tau_r = NAN; break;
        case 9: q.res_max = NAN; break;
        case 10: q.tau_c1 = NAN; break;
        default: q.rel_margin = NAN; break;
        }
        CHECK(skv_step(c->eng, s, &q, qe, qr, qm, 0, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "bad params %d",
              i);
    }
    qm[3 * d + 17] = NAN;
    CHECK(skv_step(c->eng, s, &p, qe, qr, qm, 0, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "NaN q_mid");
    qm[3 * d + 17] = 0.0f;
    qe[9] = INFINITY;
    CHECK(skv_step(c->eng, s, &p, qe, qr, qm, 0, L, de, NULL, NULL, NULL, NULL, 2) == SKV_EINVAL, "inf q_ent");
    qe[9] = c->qe[9];
    qr[2] = NAN;
    CHECK(skv_step(c->eng, s, &p, qe, qr, qm, 0, L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "NaN q_rel");
    CHECK(skv_whiten(c->eng, qr, wq) == SKV_EINVAL, "whiten NaN");
    qr[2] = c->qr[2];
    n1 = skv_session_routes(s, r1, s1, 8);
    CHECK(n1 == n0 && memcmp(r0, r1, (size_t)n0 * 8) == 0 && memcmp(s0, s1, (size_t)n0 * 8) == 0 &&
              skv_session_tokens(s) == tok0,
          "session unchanged by rejected steps");
    /* accumulate: delta += */
    {
        skv_params pa = p;
        float *d0 = (float *)malloc((size_t)L * d * 4);
        int32_t bad = 0, j;
        ones = (float *)malloc((size_t)L * d * 4);
        skv_session_reset(s);
        skv_step(c->eng, s, &p, c->qe, c->qr, c->qm, 0, L, d0, NULL, NULL, NULL, NULL, 1);
        skv_session_reset(s);
        for (j = 0; j < L * d; ++j) ones[j] = 1.0f;
        pa.accumulate = 1;
        skv_step(c->eng, s, &pa, c->qe, c->qr, c->qm, 0, L, ones, NULL, NULL, NULL, NULL, 1);
        for (j = 0; j < L * d; ++j) bad += ones[j] != 1.0f + d0[j];
        CHECK(bad == 0, "accumulate adds: %d", bad);
        free(d0);
        free(ones);
    }
    CHECK(skv_session_set_top_k_entities(s, 0) == SKV_EINVAL && skv_session_set_top_k_entities(s, 9) == SKV_EINVAL,
          "top_k range");
    CHECK(skv_session_set_top_k_entities(s, 8) == SKV_OK && skv_session_get_top_k_entities(s) == 8, "top_k 8");
    CHECK(skv_session_set_top_k_entities(NULL, 1) == SKV_EINVAL && skv_session_get_top_k_entities(NULL) == SKV_EINVAL,
          "top_k NULL");
    CHECK(skv_session_routes(NULL, r1, s1, 8) == SKV_EINVAL && skv_session_open(NULL, NULL, 0) == SKV_EINVAL &&
              skv_session_turn(NULL) == SKV_EINVAL && skv_session_tokens(NULL) == SKV_EINVAL &&
              skv_session_route(NULL, NULL) == -1,
          "session NULL getters");
    skv_session_reset(NULL);
    skv_session_reset_turn(NULL);
    skv_session_free(NULL);
    CHECK(skv_session_new(NULL) == NULL, "session of NULL engine");
    /* set_top_k truncates held routes */
    {
        skv_params pr = mk_params(SKV_ROUTE_TOPK, 0, SKV_REL_OFF, SKV_SIC);
        int64_t k8, k2;
        int32_t j;
        skv_session_reset(s);
        skv_session_set_top_k_entities(s, 8);
        pr.tau_e = 0.2f;
        for (j = 0; j < 6; ++j)
            skv_step(c->eng, s, &pr, c->qe + (int64_t)j * dg, NULL, c->qm, 0, 1, de, NULL, NULL, NULL, NULL, 1);
        k8 = skv_session_routes(s, r0, s0, 8);
        skv_session_set_top_k_entities(s, 2);
        k2 = skv_session_routes(s, r1, s1, 8);
        CHECK(k8 > 2 && k2 == 2 && r1[0] == r0[0] && r1[1] == r0[1], "top_k truncation (%ld -> %ld)", (long)k8,
              (long)k2);
    }
    /* ids */
    CHECK(skv_tombstone_fact(c->eng, -1) == SKV_ERANGE && skv_tombstone_fact(c->eng, F) == SKV_ERANGE &&
              skv_restore_fact(c->eng, F) == SKV_ERANGE && skv_is_dead(c->eng, F) == SKV_ERANGE &&
              skv_tombstone_fact(NULL, 0) == SKV_EINVAL,
          "tombstone ranges");
    CHECK(skv_fact_info(c->eng, F, &ent, &rel) == SKV_ERANGE && skv_fact_info(c->eng, -1, &ent, &rel) == SKV_ERANGE,
          "fact_info ranges");
    CHECK(skv_fact_info(c->eng, 5, &ent, &rel) == SKV_OK && ent == w->fent[5] && rel == w->frel[5], "fact_info");
    CHECK(skv_view_fact(c->eng, L, 0) == -1 && skv_view_fact(c->eng, 0, F) == -1, "view_fact ranges");
    CHECK(skv_append_entity(c->eng, qe) == SKV_ESTATE && skv_append_fact(c->eng, 0, 0, qm, qm) == SKV_ESTATE,
          "append without reserve");
    CHECK(skv_prefault(c->eng, SKV_GATE, 1) == SKV_ESTATE && skv_resident(c->eng, SKV_GATE) == SKV_ESTATE &&
              skv_evict(c->eng, SKV_KV, 0) == SKV_ESTATE && skv_verify(c->eng, 1) == SKV_ESTATE &&
              skv_is_shard(c->eng) == 0,
          "shard calls on a RAM engine");
    /* presets */
    {
        skv_preset pr, ok = {2, 3, 0.99f, 0.995f};
        skv_params pp = p;
        int32_t j;
        for (j = 0; j < SKV_N_PRESETS; ++j) {
            CHECK(skv_get_preset(c->eng, j, &pr) == SKV_OK && pr.nprobe1 == 0 && pr.nprobe2 == 0, "default preset %d",
                  j);
            CHECK(j == SKV_PRESET_EXACT ? (pr.recall == 1.0f) : (pr.recall == -1.0f), "default preset recall %d", j);
            pp.nprobe1 = 7;
            CHECK(skv_params_use_preset(c->eng, j, &pp) == SKV_OK && pp.nprobe1 == 0 && pp.nprobe2 == 0,
                  "uncalibrated preset -> exhaustive");
        }
        CHECK(skv_get_preset(c->eng, 4, &pr) == SKV_EINVAL && skv_get_preset(c->eng, -1, &pr) == SKV_EINVAL,
              "preset index");
        pr = ok;
        pr.nprobe1 = w->g.n_coarse + 1;
        CHECK(skv_set_preset(c->eng, SKV_PRESET_FAST, &pr) == SKV_ERANGE, "preset nprobe1 range");
        pr = ok;
        pr.nprobe2 = w->g.n_fine + 1;
        CHECK(skv_set_preset(c->eng, SKV_PRESET_FAST, &pr) == SKV_ERANGE, "preset nprobe2 range");
        pr = ok;
        pr.target = NAN;
        CHECK(skv_set_preset(c->eng, SKV_PRESET_FAST, &pr) == SKV_EINVAL, "preset NaN target");
        pr = ok;
        pr.recall = 1.5f;
        CHECK(skv_set_preset(c->eng, SKV_PRESET_FAST, &pr) == SKV_EINVAL, "preset recall range");
        CHECK(skv_set_preset(c->eng, SKV_PRESET_EXACT, &ok) == SKV_EINVAL, "exact preset must probe all");
        CHECK(skv_set_preset(c->eng, SKV_PRESET_BALANCED, &ok) == SKV_OK, "set preset");
        CHECK(skv_get_preset(c->eng, SKV_PRESET_BALANCED, &pr) == SKV_OK && memcmp(&pr, &ok, sizeof(pr)) == 0,
              "get preset");
        CHECK(skv_params_use_preset(c->eng, SKV_PRESET_BALANCED, &pp) == SKV_OK && pp.nprobe1 == 2 && pp.nprobe2 == 3,
              "params from preset");
        pr.nprobe1 = 0;
        pr.nprobe2 = 0;
        pr.target = 0.0f;
        pr.recall = -1.0f;
        CHECK(skv_set_preset(c->eng, SKV_PRESET_BALANCED, &pr) == SKV_OK, "reset preset");
    }
    /* bad arrays / geometry are refused by skv_new */
    {
        skv_geom g = w->g;
        const int32_t keep_rel = w->frel[3];
        const int64_t keep_off = w->eoff[5], keep_c2 = w->c2off[2], keep_rank = w->vrank[1];
        const int64_t DW = (F + 63) / 64;
        uint64_t *dead = (uint64_t *)calloc((size_t)DW, 8);
        skv_engine *eb;
        int32_t j;
        for (j = 0; j < 7; ++j) {
            g = w->g;
            switch (j) {
            case 0: g.d = 100; break;
            case 1: g.n_arena = g.n_layers + 1; break;
            case 2: g.vpf = 3; break;
            case 3: g.ent_fmt = 2; break;
            case 4: g.view_shift = g.n_facts; break;
            case 5: g.n_fine = 0; break;
            default: g.n_ent = g.n_facts + 1; break;
            }
            err = 0;
            CHECK(skv_new(&g, &w->a, &err) == NULL && err == SKV_EINVAL, "bad geometry %d refused", j);
        }
        w->frel[3] = 9999;
        CHECK(skv_new(&w->g, &w->a, &err) == NULL && err == SKV_EINVAL, "bad relation index refused");
        w->frel[3] = keep_rel;
        w->eoff[5] = w->eoff[4];
        CHECK(skv_new(&w->g, &w->a, &err) == NULL && err == SKV_EINVAL, "entity without facts refused");
        w->eoff[5] = keep_off;
        w->c2off[2] = w->c2off[1];
        eb = skv_new(&w->g, &w->a, &err);
        CHECK(eb != NULL && err == SKV_OK, "v2: empty fine list accepted (compacted banks)");
        if (eb) { /* full probing over the shifted lists = exhaustive: same as the brute force */
            skv_engine *keep = c->eng;
            skv_params pe = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC);
            c->eng = eb;
            run_compare(c, &pe, 2, 2, "empty fine list topk-latest k2");
            pe.nprobe1 = 2;
            pe.nprobe2 = 3;
            pe.tau_c1 = 0.1f;
            {
                skv_session *se = skv_session_new(eb);
                float *dd = (float *)malloc((size_t)L * d * 4);
                int32_t q2, okp = 1;
                for (q2 = 0; q2 < 20; ++q2)
                    okp &= skv_step(eb, se, &pe, c->qe + (int64_t)q2 * dg, c->qr + (int64_t)q2 * dr,
                                    c->qm + (int64_t)q2 * L * d, 0, L, dd, NULL, NULL, NULL, NULL, 2) == SKV_OK;
                CHECK(okp, "empty fine list: partial probing steps");
                skv_session_free(se);
                free(dd);
            }
            c->eng = keep;
            skv_free(eb);
        }
        w->c2off[2] = keep_c2;
        {
            const int32_t k1 = w->c1off[1];
            w->c1off[1] = w->c1off[0];
            CHECK(skv_new(&w->g, &w->a, &err) == NULL && err == SKV_EINVAL, "empty coarse list refused");
            w->c1off[1] = k1;
        }
        w->vrank[1] = keep_rank + 1;
        CHECK(skv_new(&w->g, &w->a, &err) == NULL && err == SKV_EINVAL, "bad value rank refused");
        w->vrank[1] = keep_rank;
        CHECK(skv_new(&w->g, NULL, &err) == NULL && err == SKV_EINVAL, "NULL arrays refused");
        dead[0] = 0x5;
        dead[DW - 1] |= (uint64_t)1 << ((F - 1) & 63);
        w->a.dead = dead;
        eb = skv_new(&w->g, &w->a, &err);
        CHECK(eb != NULL && err == SKV_OK, "dead bitmap accepted");
        if (eb) {
            int64_t nd = -1;
            skv_counts(eb, NULL, NULL, &nd);
            CHECK(nd == 3 && skv_is_dead(eb, 0) == 1 && skv_is_dead(eb, 2) == 1 && skv_is_dead(eb, F - 1) == 1,
                  "dead bitmap copied (%ld)", (long)nd);
            skv_free(eb);
        }
        if ((F & 63) != 0) {
            dead[DW - 1] |= (uint64_t)1 << (F & 63);
            CHECK(skv_new(&w->g, &w->a, &err) == NULL && err == SKV_EINVAL, "dead padding bit refused");
        }
        w->a.dead = NULL;
        free(dead);
    }
    skv_session_free(s);
    free(de);
    free(qm);
    free(qe);
    free(qr);
    free(wq);
}

/* ------------------------------------------------------------------ shards */
static int64_t fsize(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 ? (int64_t)st.st_size : -1;
}
static int peek(const char *path, int64_t off, void *b, size_t n) {
    int fd = open(path, O_RDONLY);
    ssize_t r;
    if (fd < 0) return -1;
    r = pread(fd, b, n, (off_t)off);
    close(fd);
    return r == (ssize_t)n ? 0 : -1;
}
static int poke(const char *path, int64_t off, const void *b, size_t n) {
    int fd = open(path, O_WRONLY);
    ssize_t r;
    if (fd < 0) return -1;
    r = pwrite(fd, b, n, (off_t)off);
    close(fd);
    return r == (ssize_t)n ? 0 : -1;
}
static void resign_header(const char *path) {
    uint8_t h[SKV_SHARD_HDR_BYTES];
    uint64_t z = 0, chk;
    if (peek(path, 0, h, sizeof(h)) != 0) return;
    memcpy(h + offsetof(skv_shard_hdr, check), &z, 8);
    chk = skv_xxh64(h, sizeof(h), SKV_SHARD_HASH_SEED);
    poke(path, (int64_t)offsetof(skv_shard_hdr, check), &chk, 8);
}
static void resign_section(const char *path, int sec) {
    skv_shard_hdr h;
    uint8_t *b;
    uint64_t hv;
    if (peek(path, 0, &h, sizeof(h)) != 0) return;
    b = (uint8_t *)malloc((size_t)h.len[sec] + 1);
    if (peek(path, h.off[sec], b, (size_t)h.len[sec]) == 0) {
        hv = skv_xxh64(b, (size_t)h.len[sec], (uint64_t)sec);
        poke(path, (int64_t)(offsetof(skv_shard_hdr, sec_hash) + (size_t)sec * 8), &hv, 8);
    }
    free(b);
    resign_header(path);
}
static int open_code(const char *path, int verify) {
    skv_open_opts o;
    skv_engine *e;
    int err = 12345;
    memset(&o, 0, sizeof(o));
    o.verify = verify;
    o.nthreads = 2;
    e = skv_open(path, &o, NULL, &err);
    if (e) {
        skv_free(e);
        return err == SKV_OK ? SKV_OK : 999;
    }
    return err;
}
static int count_tmp(const char *dir, const char *prefix) {
    DIR *dd = opendir(dir);
    struct dirent *de;
    int n = 0;
    if (!dd) return -1;
    while ((de = readdir(dd)) != NULL)
        if (strncmp(de->d_name, prefix, strlen(prefix)) == 0 && strstr(de->d_name, ".tmp.") != NULL) ++n;
    closedir(dd);
    return n;
}

static void compare_engines(tctx *c, skv_engine *a, skv_engine *b, const skv_params *p, int32_t k, const char *tag) {
    const world *w = &c->w;
    const int32_t d = w->g.d, L = c->L, dg = w->g.d_gate, dr = w->g.d_rel;
    skv_session *s1 = skv_session_new(a), *s2 = skv_session_new(b);
    float *d1 = (float *)malloc((size_t)L * d * 4), *d2 = (float *)malloc((size_t)L * d * 4);
    int64_t i, r1[8], r2[8];
    double sc1[8], sc2[8];
    int32_t bad = 0, n1, n2;
    skv_session_set_top_k_entities(s1, k);
    skv_session_set_top_k_entities(s2, k);
    for (i = 0; i < c->ntok; ++i) {
        if (c->reset[i]) {
            skv_session_reset(s1);
            skv_session_reset(s2);
        }
        skv_step(a, s1, p, c->qe + i * dg, c->qr + i * dr, c->qm + i * L * d, 0, L, d1, NULL, NULL, NULL, NULL, 3);
        skv_step(b, s2, p, c->qe + i * dg, c->qr + i * dr, c->qm + i * L * d, 0, L, d2, NULL, NULL, NULL, NULL, 3);
        bad += memcmp(d1, d2, (size_t)L * d * 4) != 0;
        n1 = skv_session_routes(s1, r1, sc1, 8);
        n2 = skv_session_routes(s2, r2, sc2, 8);
        bad += n1 != n2 || memcmp(r1, r2, (size_t)(n1 > 0 ? n1 : 0) * 8) != 0;
    }
    CHECK(bad == 0, "%s: shard != RAM engine: %d", tag, bad);
    skv_session_free(s1);
    skv_session_free(s2);
    free(d1);
    free(d2);
}

static void test_shards(tctx *c, int32_t ent_fmt) {
    const world *w = &c->w;
    const int64_t F = w->g.n_facts;
    char path[512], base[128];
    skv_preset pf = {2, 3, 0.99f, 0.995f}, pb = {3, 5, 0.993f, 0.997f}, pst = {4, 8, 0.995f, 0.999f}, got;
    skv_engine *sh;
    skv_info info;
    skv_open_opts oo;
    skv_shard_hdr h;
    int err = 0, i;
    const int64_t dead_ids[3] = {1, 7, F - 1};
    int64_t size, nd = -1, f;
    snprintf(base, sizeof(base), "skv_test_%d_%d.shard", (int)getpid(), ent_fmt);
    snprintf(path, sizeof(path), "%s/%s", tmpdir(), base);
    CHECK(skv_set_preset(c->eng, SKV_PRESET_FAST, &pf) == SKV_OK && skv_set_preset(c->eng, SKV_PRESET_BALANCED, &pb) ==
                                                                        SKV_OK &&
              skv_set_preset(c->eng, SKV_PRESET_STRICT, &pst) == SKV_OK,
          "set presets");
    for (i = 0; i < 3; ++i) {
        skv_tombstone_fact(c->eng, dead_ids[i]);
        c->dead[dead_ids[i]] = 1;
    }
    CHECK(skv_save(c->eng, path) == SKV_OK, "save");
    CHECK(count_tmp(tmpdir(), base) == 0, "atomic save leaves no temporary file");
    size = fsize(path);
    CHECK(size > 0 && size % ((int64_t)2 << 20) == 0, "shard size %ld is 2 MiB aligned", (long)size);
    memset(&oo, 0, sizeof(oo));
    oo.willneed = 1;
    oo.verify = 1;
    oo.nthreads = 2;
    sh = skv_open(path, &oo, &info, &err);
    CHECK(sh != NULL && err == SKV_OK && skv_is_shard(sh), "open (%d)", err);
    if (sh) {
        skv_params p1 = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_INSTANT, SKV_SIC);
        skv_params p2 = mk_params(SKV_ROUTE_TOPK, 0, SKV_REL_ARGMAX, SKV_TOPK_TAU);
        skv_params p3 = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC);
        int64_t pages;
        int32_t bad = 0;
        CHECK(info.version == 3 && info.verified == 1 && info.n_dead == 3 && info.file_bytes == size,
              "info (v%ld verified %ld dead %ld)", (long)info.version, (long)info.verified, (long)info.n_dead);
        CHECK(info.kv_off % ((int64_t)2 << 20) == 0 && info.gate_bytes > 0 && info.kv_bytes > 0, "group alignment");
        CHECK(skv_verify(sh, 2) == SKV_OK, "verify");
        CHECK(skv_get_preset(sh, SKV_PRESET_FAST, &got) == SKV_OK && memcmp(&got, &pf, sizeof(got)) == 0 &&
                  skv_get_preset(sh, SKV_PRESET_STRICT, &got) == SKV_OK && memcmp(&got, &pst, sizeof(got)) == 0,
              "presets persisted");
        skv_counts(sh, NULL, NULL, &nd);
        CHECK(nd == 3, "tombstones persisted (%ld)", (long)nd);
        for (f = 0; f < F; ++f) bad += skv_is_dead(sh, f) != (int)c->dead[f];
        CHECK(bad == 0, "dead bits persisted");
        pages = skv_prefault(sh, SKV_GATE | SKV_KV, 2);
        CHECK(pages > 0, "prefault");
        CHECK(skv_resident(sh, SKV_GATE) > 0, "resident");
        compare_engines(c, c->eng, sh, &p1, 1, "thresh instant sic nprobe(3,5)");
        p1.nprobe1 = 3;
        p1.nprobe2 = 5;
        compare_engines(c, c->eng, sh, &p1, 1, "thresh instant sic");
        compare_engines(c, c->eng, sh, &p2, 3, "topk-running k3 argmax topk_tau");
        CHECK(skv_params_use_preset(sh, SKV_PRESET_FAST, &p3) == SKV_OK && p3.nprobe1 == 2 && p3.nprobe2 == 3,
              "fast preset params");
        compare_engines(c, c->eng, sh, &p3, 2, "topk-latest k2 fast preset");
        /* tombstones on a mapped shard live in memory: the file is unchanged */
        CHECK(skv_tombstone_fact(sh, 2) == SKV_OK && skv_is_dead(sh, 2) == 1, "tombstone on shard");
        CHECK(skv_evict(sh, SKV_KV, 1) == SKV_OK, "evict");
        skv_free(sh);
        CHECK(open_code(path, 1) == SKV_OK, "file unchanged by in-memory tombstones");
    }
    /* ---- corruption: every case gives a clean error code */
#define FRESH() CHECK(skv_save(c->eng, path) == SKV_OK, "re-save")
    {
        uint8_t b;
        uint32_t u32;
        int64_t v64;
        FRESH();
        peek(path, 100, &b, 1);
        b ^= 0x5A;
        poke(path, 100, &b, 1);
        CHECK(open_code(path, 0) == SKV_ECHECKSUM, "header byte flip");
        FRESH();
        b = 0x11;
        poke(path, 3000, &b, 1);
        CHECK(open_code(path, 0) == SKV_ECHECKSUM, "header padding byte");
        FRESH();
        poke(path, 0, SKV_SHARD_MAGIC_V1, 8);
        CHECK(open_code(path, 0) == SKV_EVERSION, "v1 magic");
        FRESH();
        poke(path, 0, "NOTASKV!", 8);
        CHECK(open_code(path, 0) == SKV_EFORMAT, "foreign magic");
        FRESH();
        u32 = 4;
        poke(path, (int64_t)offsetof(skv_shard_hdr, version), &u32, 4);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EVERSION, "version 4");
        FRESH();
        u32 = 1;
        poke(path, (int64_t)offsetof(skv_shard_hdr, version), &u32, 4);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EVERSION, "version 1");
        FRESH();
        u32 = 2; /* version 2 but a v3 extension table: refused */
        poke(path, (int64_t)offsetof(skv_shard_hdr, version), &u32, 4);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EFORMAT, "version 2 with a v3 extension");
        /* a hand-written v2 shard (skv-engine 1.x: version 2, all-zero extension) still opens */
        FRESH();
        {
            uint8_t zero[SKV_SHARD_HDR_BYTES - offsetof(skv_shard_hdr, n_ext)];
            skv_engine *v2e;
            skv_info i2;
            memset(zero, 0, sizeof(zero));
            u32 = 2;
            poke(path, (int64_t)offsetof(skv_shard_hdr, version), &u32, 4);
            poke(path, (int64_t)offsetof(skv_shard_hdr, n_ext), zero, sizeof(skv_shard_hdr) - offsetof(skv_shard_hdr, n_ext));
            resign_header(path);
            memset(&oo, 0, sizeof(oo));
            oo.verify = 1;
            v2e = skv_open(path, &oo, &i2, &err);
            CHECK(v2e != NULL && err == SKV_OK && i2.version == 2 && i2.verified == 1, "v2 shard opens (%d)", err);
            if (v2e) {
                skv_params pv = mk_params(SKV_ROUTE_TOPK, 0, SKV_REL_ARGMAX, SKV_TOPK_TAU);
                skv_geom g2;
                skv_geometry(v2e, &g2);
                CHECK(g2.n_dec == 0 && g2.has_rel_veto == 0, "v2 shard: no decoys / veto table");
                compare_engines(c, c->eng, v2e, &pv, 3, "v2 shard topk-running k3");
                CHECK(skv_verify(v2e, 2) == SKV_OK, "v2 shard verify");
                skv_free(v2e);
            }
        }
        {
            /* v3 extension slots that v3 does not use must be zero; n_ext / ext_flags exact */
            static const size_t xo[6] = {offsetof(skv_shard_hdr, ext_off) + 8 * 5, offsetof(skv_shard_hdr, ext_len) + 8 * 4,
                                         offsetof(skv_shard_hdr, ext_hash) + 8 * 7, offsetof(skv_shard_hdr, ext_geo) + 8 * 2,
                                         offsetof(skv_shard_hdr, ext_geo) + 8 * 7, offsetof(skv_shard_hdr, ext_off) + 8 * 7};
            int q;
            for (q = 0; q < 6; ++q) {
                FRESH();
                v64 = 1;
                poke(path, (int64_t)xo[q], &v64, 8);
                resign_header(path);
                CHECK(open_code(path, 0) == SKV_EFORMAT, "nonzero unused v3 extension slot %d", q);
            }
            FRESH();
            u32 = 5;
            poke(path, (int64_t)offsetof(skv_shard_hdr, n_ext), &u32, 4);
            resign_header(path);
            CHECK(open_code(path, 0) == SKV_EFORMAT, "n_ext 5");
            FRESH();
            u32 = 0;
            poke(path, (int64_t)offsetof(skv_shard_hdr, n_ext), &u32, 4);
            resign_header(path);
            CHECK(open_code(path, 0) == SKV_EFORMAT, "v3 with n_ext 0");
            FRESH();
            u32 = 1;
            poke(path, (int64_t)offsetof(skv_shard_hdr, ext_flags), &u32, 4);
            resign_header(path);
            CHECK(open_code(path, 0) == SKV_EFORMAT, "ext_flags");
            FRESH();
            v64 = 1;
            poke(path, (int64_t)offsetof(skv_shard_hdr, ext_geo), &v64, 8);
            resign_header(path);
            CHECK(open_code(path, 0) == SKV_EFORMAT, "ext_geo n_dec without decoy sections");
            FRESH();
            peek(path, (int64_t)offsetof(skv_shard_hdr, ext_hash), &v64, 8);
            v64 ^= 1;
            poke(path, (int64_t)offsetof(skv_shard_hdr, ext_hash), &v64, 8);
            resign_header(path);
            CHECK(open_code(path, 0) == SKV_OK && open_code(path, 1) == SKV_ECHECKSUM, "ext hash (empty section)");
        }
        FRESH();
        u32 = 1;
        poke(path, (int64_t)offsetof(skv_shard_hdr, flags), &u32, 4);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EFORMAT, "flags");
        FRESH();
        v64 = F + 1;
        poke(path, (int64_t)(offsetof(skv_shard_hdr, geo) + 8 * 8), &v64, 8);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EFORMAT, "geometry n_facts");
        FRESH();
        peek(path, 0, &h, sizeof(h));
        v64 = h.off[3] + 4096;
        poke(path, (int64_t)(offsetof(skv_shard_hdr, off) + 3 * 8), &v64, 8);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EFORMAT, "section offset");
        FRESH();
        v64 = 99;
        poke(path, (int64_t)offsetof(skv_shard_hdr, n_dead), &v64, 8);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EFORMAT, "n_dead mismatch");
        FRESH();
        u32 = 99;
        poke(path, (int64_t)offsetof(skv_shard_hdr, presets), &u32, 4);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EFORMAT, "preset nprobe1 out of range");
        FRESH();
        u32 = 1;
        poke(path, (int64_t)(offsetof(skv_shard_hdr, presets) + SKV_PRESET_EXACT * sizeof(skv_preset)), &u32, 4);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EFORMAT, "exact preset probing");
        FRESH();
        CHECK(truncate(path, size / 2) == 0 && open_code(path, 0) == SKV_EFORMAT, "truncated to half");
        CHECK(truncate(path, 100) == 0 && open_code(path, 0) == SKV_EFORMAT, "truncated to 100 bytes");
        CHECK(truncate(path, 0) == 0 && open_code(path, 0) == SKV_EFORMAT, "empty file");
        FRESH();
        CHECK(truncate(path, size + 4096) == 0 && open_code(path, 0) == SKV_EFORMAT, "extended");
        /* payload corruption: found by verify (at open or later), invisible without it */
        FRESH();
        peek(path, 0, &h, sizeof(h));
        peek(path, h.off[SKV_S_KEY_CODES] + 10, &b, 1);
        b ^= 0x81;
        poke(path, h.off[SKV_S_KEY_CODES] + 10, &b, 1);
        CHECK(open_code(path, 1) == SKV_ECHECKSUM, "payload flip, verify at open");
        sh = skv_open(path, NULL, NULL, &err);
        CHECK(sh != NULL && err == SKV_OK, "payload flip opens without verify");
        if (sh) {
            CHECK(skv_verify(sh, 3) == SKV_ECHECKSUM, "payload flip found by skv_verify");
            skv_free(sh);
        }
        FRESH();
        peek(path, 0, &h, sizeof(h));
        {
            int s2, found = 0;
            for (s2 = 0; s2 < SKV_SHARD_NSEC && !found; ++s2) {
                const int64_t end = h.off[s2] + h.len[s2], next = s2 + 1 < SKV_SHARD_NSEC ? h.off[s2 + 1] : h.file_bytes;
                if (end < next) {
                    b = 1;
                    poke(path, end, &b, 1);
                    found = 1;
                }
            }
            CHECK(found, "a gap exists");
            CHECK(open_code(path, 0) == SKV_OK && open_code(path, 1) == SKV_ECHECKSUM, "non-zero gap byte");
        }
        /* index corruption with valid checksums: refused by validation, never read out of bounds */
        FRESH();
        peek(path, 0, &h, sizeof(h));
        u32 = 9999;
        poke(path, h.off[SKV_S_FACT_REL] + 3 * 4, &u32, 4);
        resign_section(path, SKV_S_FACT_REL);
        CHECK(open_code(path, 1) == SKV_EFORMAT && open_code(path, 0) == SKV_EFORMAT, "bad relation index");
        FRESH();
        peek(path, 0, &h, sizeof(h));
        v64 = 1;
        poke(path, h.off[SKV_S_ENT_OFF] + 8, &v64, 8);
        v64 = 0;
        poke(path, h.off[SKV_S_ENT_OFF] + 16, &v64, 8);
        resign_section(path, SKV_S_ENT_OFF);
        CHECK(open_code(path, 1) == SKV_EFORMAT, "bad entity offsets");
        FRESH();
        peek(path, 0, &h, sizeof(h));
        v64 = 12345;
        poke(path, h.off[SKV_S_VAL_BASE] + (int64_t)w->g.n_arena * 8, &v64, 8);
        resign_section(path, SKV_S_VAL_BASE);
        CHECK(open_code(path, 1) == SKV_EFORMAT, "value base vs stored rows");
        FRESH();
        peek(path, 0, &h, sizeof(h));
        v64 = 7;
        poke(path, h.off[SKV_S_VAL_RANK] + 8, &v64, 8);
        resign_section(path, SKV_S_VAL_RANK);
        CHECK(open_code(path, 1) == SKV_EFORMAT, "value rank");
        FRESH();
        peek(path, 0, &h, sizeof(h));
        v64 = 5;
        poke(path, h.off[SKV_S_C2_OFF] + 8, &v64, 8);
        v64 = 2;
        poke(path, h.off[SKV_S_C2_OFF] + 16, &v64, 8);
        resign_section(path, SKV_S_C2_OFF);
        CHECK(open_code(path, 1) == SKV_EFORMAT, "IVF list offsets");
        if ((F & 63) != 0) {
            uint64_t word;
            FRESH();
            peek(path, 0, &h, sizeof(h));
            peek(path, h.off[SKV_S_DEAD] + h.len[SKV_S_DEAD] - 8, &word, 8);
            word |= (uint64_t)1 << 63;
            poke(path, h.off[SKV_S_DEAD] + h.len[SKV_S_DEAD] - 8, &word, 8);
            resign_section(path, SKV_S_DEAD);
            CHECK(open_code(path, 1) == SKV_EFORMAT, "dead padding bit");
        }
        CHECK(open_code("/nonexistent-dir-skv/x.shard", 0) == SKV_EIO, "missing file");
        CHECK(open_code(tmpdir(), 0) == SKV_EIO, "directory");
        err = 0;
        CHECK(skv_open(NULL, NULL, NULL, &err) == NULL && err == SKV_EINVAL, "NULL path");
        CHECK(skv_save(c->eng, NULL) == SKV_EINVAL && skv_save(c->eng, "") == SKV_EINVAL, "save bad path");
        CHECK(skv_save(c->eng, "/nonexistent-dir-skv/x.shard") == SKV_EIO, "save into a missing directory");
    }
#undef FRESH
    unlink(path);
    CHECK(count_tmp(tmpdir(), base) == 0, "no temporary files left");
    for (i = 0; i < 3; ++i) {
        skv_restore_fact(c->eng, dead_ids[i]);
        c->dead[dead_ids[i]] = 0;
    }
    {
        skv_preset z = {0, 0, 0.0f, -1.0f};
        skv_set_preset(c->eng, SKV_PRESET_FAST, &z);
        skv_set_preset(c->eng, SKV_PRESET_BALANCED, &z);
        skv_set_preset(c->eng, SKV_PRESET_STRICT, &z);
    }
}

/* ------------------------------------------------------------------ append tier */
static void test_append(tctx *c, int32_t ent_fmt) {
    world *w = &c->w;
    const int32_t d = w->g.d, dg = w->g.d_gate, L = c->L, kpf = w->g.kpf, R = w->g.n_rel;
    const int64_t E = w->g.n_ent, F = w->g.n_facts, capf = 40, cape = ent_fmt == SKV_ENT_C6 ? 6 : 0;
    const int64_t nk = (int64_t)L * kpf;
    float *keys = (float *)malloc((size_t)nk * d * 4), *vals = (float *)malloc((size_t)nk * d * 4);
    float *key = (float *)malloc((size_t)dg * 4);
    int64_t f, j, id, nf = -1, ne = -1, ent = -1;
    int32_t rel = -1, t;
    for (j = 0; j < nk; ++j) rand_unit(keys + j * d, d);
    for (j = 0; j < nk * d; ++j) vals[j] = (float)(0.05 * gauss());
    rand_unit(key, dg);
    if (ent_fmt != SKV_ENT_C6)
        CHECK(skv_reserve_append(c->eng, capf, 6) == SKV_EINVAL, "bf16 bank refuses appended entities");
    CHECK(skv_reserve_append(c->eng, -1, 0) == SKV_EINVAL && skv_reserve_append(NULL, 1, 0) == SKV_EINVAL,
          "reserve args");
    CHECK(skv_reserve_append(c->eng, capf, cape) == SKV_OK, "reserve");
    CHECK(skv_reserve_append(c->eng, capf, cape) == SKV_ESTATE, "reserve twice");
    appx_init(&c->ax, w, cape, capf);
    for (j = 0; j < cape; ++j) {
        const int64_t src = (j * 37) % E;
        rand_unit(key, dg);
        for (t = 0; t < dg; ++t) key[t] = 0.5f * key[t] + w->ent_f[src * dg + t];
        unit_row(key, dg);
        id = appx_entity(&c->ax, w, c->eng, key);
        CHECK(id == E + j, "append entity id %ld", (long)id);
    }
    CHECK(skv_append_entity(c->eng, key) == (cape > 0 ? SKV_EFULL : SKV_ESTATE), "entity capacity");
    key[3] = NAN;
    CHECK(skv_append_entity(c->eng, key) == (cape > 0 ? SKV_EINVAL : SKV_ESTATE), "NaN entity key");
    CHECK(skv_append_fact(c->eng, -1, 0, keys, vals) == SKV_ERANGE, "fact entity -1");
    CHECK(skv_append_fact(c->eng, E + cape, 0, keys, vals) == SKV_ERANGE, "fact entity out of range");
    CHECK(skv_append_fact(c->eng, 0, -1, keys, vals) == SKV_ERANGE && skv_append_fact(c->eng, 0, R, keys, vals) ==
                                                                          SKV_ERANGE,
          "fact relation out of range");
    keys[5] = NAN;
    CHECK(skv_append_fact(c->eng, 0, 0, keys, vals) == SKV_EINVAL, "NaN fact key");
    keys[5] = 0.0f;
    vals[7] = INFINITY;
    CHECK(skv_append_fact(c->eng, 0, 0, keys, vals) == SKV_EINVAL, "inf fact value");
    vals[7] = 1e9f;
    CHECK(skv_append_fact(c->eng, 0, 0, keys, vals) == SKV_EINVAL, "unpackable fact value");
    vals[7] = 0.0f;
    CHECK(skv_append_fact(c->eng, 0, 0, NULL, vals) == SKV_EINVAL, "NULL keys");
    skv_counts(c->eng, &nf, &ne, NULL);
    CHECK(nf == F && ne == E + cape, "counts after refused appends");
    for (f = 0; f < capf; ++f) {
        const int64_t en = (cape > 0 && f % 3 == 0) ? E + f % cape : (f * 13) % E;
        const int32_t rl = (int32_t)((f * 5) % R);
        for (j = 0; j < nk; ++j) rand_unit(keys + j * d, d);
        for (j = 0; j < nk * d; ++j) vals[j] = rnd() % 7 == 0 ? 0.0f : (float)(0.05 * gauss());
        if (f % 4 == 1)
            for (j = 0; j < (int64_t)kpf * d; ++j) vals[j] = 0.0f; /* zero value rows in layer 0 */
        id = appx_fact(&c->ax, w, c->eng, en, rl, keys, vals);
        CHECK(id == F + f, "append fact id %ld", (long)id);
    }
    CHECK(skv_append_fact(c->eng, 0, 0, keys, vals) == SKV_EFULL, "fact capacity");
    skv_counts(c->eng, &nf, &ne, NULL);
    CHECK(nf == F + capf && ne == E + cape, "counts after appends");
    CHECK(skv_fact_info(c->eng, F + 3, &ent, &rel) == SKV_OK && ent == c->ax.fent[3] && rel == c->ax.frel[3],
          "fact_info appended");
    CHECK(skv_save(c->eng, "/nonexistent-dir-skv/never.shard") == SKV_ESTATE, "save refuses appended facts");
    /* tombstones on appended and base facts */
    {
        const int64_t kill[4] = {F + 2, F + 5, F + capf - 1, 4};
        int32_t q;
        for (q = 0; q < 4; ++q) {
            CHECK(skv_tombstone_fact(c->eng, kill[q]) == SKV_OK, "tombstone %ld", (long)kill[q]);
            c->dead[kill[q]] = 1;
        }
        CHECK(skv_is_dead(c->eng, F + 2) == 1 && skv_is_dead(c->eng, F + 3) == 0, "is_dead appended");
        CHECK(skv_tombstone_fact(c->eng, F + capf) == SKV_ERANGE, "tombstone beyond appended");
    }
    ctx_tokens(c, NTOK, E + cape);
    compare_all(c, ent_fmt == SKV_ENT_C6 ? "c6+append" : "bf16+append", 0);
    test_route_batch(c);
    free(keys);
    free(vals);
    free(key);
}

/* big candidate sets: multi-threaded stage-3 path (> 4,096 rows) vs brute force */
static void test_big(void) {
    tctx c;
    skv_params p;
    if (!ctx_init(&c, SKV_ENT_C6, 1200, 10)) return;
    p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_TOPK_TAU);
    p.gated = 0;
    run_compare(&c, &p, 1, 4, "big ungated topk_tau nt4");
    p.mode = SKV_SIC;
    run_compare(&c, &p, 1, 1, "big ungated sic nt1");
    p = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_OFF, SKV_SIC);
    p.tau_e = 0.3f;
    run_compare(&c, &p, 1, 4, "big thresh(0.3) sic nt4");
    p.mode = SKV_TOPK_TAU;
    p.k = 8;
    run_compare(&c, &p, 1, 1, "big thresh(0.3) topk_tau k8 nt1");
    ctx_free(&c);
}

static void test_engine(int32_t ent_fmt) {
    tctx c;
    if (!ctx_init(&c, ent_fmt, 240, NTOK)) return;
    compare_all(&c, ent_fmt == SKV_ENT_C6 ? "c6" : "bf16", 1);
    test_partial(&c);
    test_tombstones(&c);
    test_route_batch(&c);
    test_bench(&c);
    test_api(&c);
    test_shards(&c, ent_fmt);
    test_append(&c, ent_fmt);
    ctx_free(&c);
}

/* ------------------------------------------------------------------ the real-bank decoder (29c) */
static void test_sic_mad(void) {
    const int32_t d = 256, m = 40, nq = 30, G = d / 64, ns = 3;
    float *kf = (float *)malloc((size_t)m * d * 4), *vf = (float *)malloc((size_t)m * d * 4);
    float *q = (float *)malloc((size_t)nq * d * 4), *dl = (float *)malloc((size_t)nq * d * 4);
    float *dl2 = (float *)malloc((size_t)nq * d * 4);
    uint8_t *kc = (uint8_t *)malloc((size_t)m * d / 2), *vc = (uint8_t *)malloc((size_t)m * d / 2);
    uint16_t *kh = (uint16_t *)malloc((size_t)m * G * 2), *vh = (uint16_t *)malloc((size_t)m * G * 2);
    float *ku = (float *)malloc((size_t)m * 4), *kl = (float *)malloc((size_t)m * 4);
    uint8_t *vnz = (uint8_t *)malloc((size_t)m), *kind = (uint8_t *)malloc((size_t)m);
    uint8_t *mask = (uint8_t *)malloc((size_t)nq * m);
    int64_t *idx = (int64_t *)malloc((size_t)m * 8), *rows = (int64_t *)malloc((size_t)nq * ns * 8);
    int64_t *rows2 = (int64_t *)malloc((size_t)nq * ns * 8);
    double *wts = (double *)malloc((size_t)nq * ns * 8), *wts2 = (double *)malloc((size_t)nq * ns * 8);
    double *s1 = (double *)malloc((size_t)nq * 8), *s1b = (double *)malloc((size_t)nq * 8);
    int32_t i, j, fired = 0;
    for (i = 0; i < m; ++i) {
        rand_unit(kf + (int64_t)i * d, d);
        for (j = 0; j < d; ++j) vf[(int64_t)i * d + j] = (i % 9 == 0) ? 0.0f : (float)gauss();
        kind[i] = (uint8_t)(i % 6 == 5);
        idx[i] = i;
    }
    skv_quant_c6_keys(kf, m, d, kc, kh, ku, kl, 1);
    skv_quant_c6_vals(vf, m, d, vc, vh, vnz, 1);
    for (i = 0; i < nq; ++i) {
        for (j = 0; j < d; ++j) q[(int64_t)i * d + j] = kf[(int64_t)(i % m) * d + j] + 0.3f * (float)gauss() / 16.0f;
        unit_row(q + (int64_t)i * d, d);
        for (j = 0; j < m; ++j) mask[(int64_t)i * m + j] = (uint8_t)((i + j) % 4 != 0);
    }
    CHECK(skv_sic_mad(nq, d, m, q, mask, kind, idx, kc, kh, ku, kf, 0, vc, vh, vnz, NULL, 0.3, 2.0, ns, 1, rows, wts,
                      s1, dl) == SKV_OK,
          "sic_mad");
    CHECK(skv_sic_mad(nq, d, m, q, mask, kind, idx, kc, kh, ku, kf, 0, vc, vh, vnz, NULL, 0.3, 2.0, ns, 4, rows2, wts2,
                      s1b, dl2) == SKV_OK,
          "sic_mad nt4");
    CHECK(memcmp(rows, rows2, (size_t)nq * ns * 8) == 0 && memcmp(dl, dl2, (size_t)nq * d * 4) == 0 &&
              memcmp(wts, wts2, (size_t)nq * ns * 8) == 0,
          "sic_mad thread invariance");
    for (i = 0; i < nq; ++i) {
        fired += rows[(int64_t)i * ns] >= 0;
        if (rows[(int64_t)i * ns] >= 0) CHECK(mask[(int64_t)i * m + rows[(int64_t)i * ns]], "masked row fired");
    }
    CHECK(fired > nq / 3, "sic_mad fires (%d)", fired);
    CHECK(skv_sic_mad(nq, d, m, q, NULL, kind, idx, kc, kh, ku, kf, 1, NULL, NULL, NULL, vf, 0.3, 0.0, ns, 2, rows2,
                      wts2, s1b, dl2) == SKV_OK,
          "sic_mad float values");
    q[3] = NAN;
    CHECK(skv_sic_mad(nq, d, m, q, NULL, kind, idx, kc, kh, ku, kf, 1, NULL, NULL, NULL, vf, 0.3, 0.0, ns, 2, rows2,
                      wts2, s1b, dl2) == SKV_EINVAL,
          "sic_mad NaN query");
    free(kf); free(vf); free(q); free(dl); free(dl2); free(kc); free(vc); free(kh); free(vh);
    free(ku); free(kl); free(vnz); free(kind); free(mask); free(idx); free(rows); free(rows2);
    free(wts); free(wts2); free(s1); free(s1b);
}

#include "test_v2.h"
#include "test_simd_ivf.h"

int main(void) {
    printf("skv-engine C tests: %s\n", skv_build_info());
    test_basics();
    test_fp16();
    test_c6_rows(256);
    test_c6_rows(3584);
    test_engine(SKV_ENT_C6);
    test_engine(SKV_ENT_BF16);
    test_big();
    test_sic_mad();
    test_v2_all();
    test_simd_ivf_all();
    printf("coverage: %ld compared runs, %ld fired rows, %ld routed tokens, %ld vetoed, %ld multi-route tokens\n",
           (long)cov_runs, (long)cov_fired, (long)cov_routed, (long)cov_veto, (long)cov_multi);
    CHECK(cov_fired > 1000 && cov_routed > 500 && cov_veto > 50 && cov_multi > 100, "comparisons are not vacuous");
    printf("%lld checks, %lld failures\n", (long long)n_checks, (long long)n_fail);
    return n_fail ? 1 : 0;
}
