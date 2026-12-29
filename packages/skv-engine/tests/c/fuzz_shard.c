/* fuzz_shard.c: corrupt-shard and malformed-input fuzzer (Jobs 31f / 32p).
 *
 * N mutated shards (default 1,000) from four valid base shards (v3 c6 + IVF + whitener + layer
 * views + decoys + veto table; v3 bf16 + IVF + decoys; v3 c6 without IVF + veto table; legacy v2
 * c6 + IVF), twelve mutation classes:
 *   0 header byte flips            1 header field + re-signed header   2 truncation
 *   3 extension                    4 index sections + re-signed        5 float sections + re-signed
 *   6 code / fp16 sections + re-signed  7 payload flips, not re-signed  8 havoc (2-5 of the above)
 *   9 layout (swapped offsets, zero lengths, shifted groups, foreign / v1 magic) + re-signed
 *  10 v3-ext-hdr (v3 extension header / version / reserved slots) + re-signed
 *  11 v3-dec-veto (v3 decoy / Mondrian veto payload sections) + re-signed
 * Each case runs in a forked child (alarm 60 s): skv_open with and without verify; if the shard
 * opens, every routing / relation / stage-3 / v2 mode runs on it, then the same sections are copied
 * into separate heap blocks and opened with skv_new (so ASan sees any read outside a section) and
 * the outputs must match the mmap engine bit for bit; finally skv_save -> skv_open(verify) must
 * round-trip with identical outputs. The parent tallies codes per class and flags crashes,
 * sanitizer exits, hangs, unexpected codes and undetected corruption.
 * Options: --n N --seed S --dir DIR (default $SKV_TEST_TMP/fuzz) --json PATH --keep-crashes.
 * Exit status 0 iff no failure. */
#include "test_world.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stddef.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>

#include "skv_shard_format.h"

#define NCLASS 12
#define NBASE 4
#define NSEC_ALL (SKV_SHARD_NSEC + SKV_SHARD_NEXT)
static const char *CLASS_NAME[NCLASS] = {"header-flip", "header-field", "truncate",   "extend",
                                         "index-sec",   "float-sec",    "code-sec",   "payload",
                                         "havoc",       "layout",       "v3-ext-hdr", "v3-dec-veto"};

typedef struct {
    int32_t done;
    int32_t open0, open1; /* skv_open codes without / with verify */
    int32_t steps, step_err, aux_err;
    int32_t heap_ok, heap_mismatch, rt_ok, rt_mismatch;
    int64_t fired;
} result;

/* ------------------------------------------------------------------ white-box section map */
static void sec_set_local(skv_arrays *a, int i, const void *p) {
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
    case SKV_SHARD_NSEC + SKV_X_DEC_CODES: a->dec_codes = (const uint8_t *)p; break;
    case SKV_SHARD_NSEC + SKV_X_DEC_SCALE: a->dec_scale = (const float *)p; break;
    case SKV_SHARD_NSEC + SKV_X_DEC_L1: a->dec_l1 = (const float *)p; break;
    default: a->rel_veto = (const float *)p; break;
    }
}

/* ------------------------------------------------------------------ child: exercise an engine */
typedef struct {
    uint64_t s;
} crng;
static uint64_t cr_next(crng *r) {
    r->s ^= r->s << 13;
    r->s ^= r->s >> 7;
    r->s ^= r->s << 17;
    return r->s;
}
static void cr_unit(crng *r, float *x, int32_t d) {
    double n = 0.0;
    int32_t j;
    for (j = 0; j < d; ++j) {
        x[j] = (float)((double)(cr_next(r) >> 11) / 9007199254740992.0 - 0.5);
        n += (double)x[j] * x[j];
    }
    n = sqrt(n) + 1e-30;
    for (j = 0; j < d; ++j) x[j] = (float)(x[j] / n);
}

/* every mode on a few tokens; returns a hash of all outputs (identical engines -> identical hash) */
static uint64_t exercise(skv_engine *e, uint64_t seed, result *res, int aux) {
    skv_geom g;
    crng r;
    uint64_t h = 1469598103934665603ULL;
    int v, t;
    float *qe, *qr, *qm, *delta;
    int64_t rows[64 * 8], routes[8], nf_tot = 0, ne_tot = 0, nd = 0;
    double w[64 * 8], rs[8];
    int32_t nf[8];
    if (skv_geometry(e, &g) != SKV_OK) {
        ++res->aux_err;
        return 0;
    }
    r.s = seed | 1u;
    qe = (float *)malloc((size_t)g.d_gate * 4);
    qr = (float *)malloc((size_t)g.d_rel * 4);
    qm = (float *)malloc((size_t)g.n_layers * g.d * 4);
    delta = (float *)malloc((size_t)g.n_layers * g.d * 4);
    for (v = 0; v < 8; ++v) {
        skv_session *s = skv_session_new(e);
        skv_params p;
        int64_t allow_ids[4];
        int64_t na = 0;
        if (!s) {
            ++res->aux_err;
            continue;
        }
        skv_params_init(&p);
        p.tau = 0.0f;
        p.tau_e = 0.02f;
        p.tau_r = 0.0f;
        p.tau_ood = 0.0f;
        p.res_m = 3;
        switch (v) {
        case 0: p.res_max = 0.9f; p.rel_margin = 0.01f; break; /* TOPK latest, SIC, ARGMAX + veto */
        case 1: p.route_latest = 0; p.mode = SKV_TOPK_TAU; p.k = 4; p.rel_mode = SKV_REL_INSTANT; break;
        case 2: p.route = SKV_ROUTE_THRESH; p.rel_mode = SKV_REL_OFF; break;
        case 3: p.nprobe1 = 1; p.nprobe2 = 2; p.tau_c1 = 0.0f; break;
        case 4: p.gated = 0; p.mode = SKV_TOPK_TAU; p.k = 5; break;
        case 5: p.tau_e = -1.0f; p.tau = -1.0f; p.k = 8; p.rel_mode = SKV_REL_OFF; break; /* everything fires */
        case 6: /* v2: margin gate + decoy/Mondrian veto + FILTER allow + carry-over turn */
            p.ent_margin = 0.01f;
            p.veto_flags = SKV_VETO_DECOY | SKV_VETO_MONDRIAN;
            p.dec_margin = 0.05f;
            p.res_max = 0.95f;
            for (na = 0; na < 4 && na < g.n_ent; ++na) allow_ids[na] = (na * 7) % g.n_ent;
            if (skv_session_allow(s, allow_ids, na, SKV_ALLOW_FILTER) != SKV_OK) ++res->aux_err;
            break;
        default: /* v2: shadow gates + running top-3 + ONLY allow */
            p.route_latest = 0;
            p.ent_margin = 0.02f;
            p.veto_flags = SKV_VETO_DECOY | SKV_VETO_MONDRIAN | SKV_VETO_SHADOW;
            p.dec_margin = 0.05f;
            for (na = 0; na < 4 && na < g.n_ent; ++na) allow_ids[na] = (na * 5 + 1) % g.n_ent;
            if (skv_session_allow(s, allow_ids, na, SKV_ALLOW_ONLY) != SKV_OK) ++res->aux_err;
            break;
        }
        skv_session_set_top_k_entities(s, 1 + v % 3);
        for (t = 0; t < 5; ++t) {
            int rc, l, j, nr;
            skv_stats st;
            cr_unit(&r, qe, g.d_gate);
            cr_unit(&r, qr, g.d_rel);
            for (l = 0; l < g.n_layers; ++l) cr_unit(&r, qm + (int64_t)l * g.d, g.d);
            if (t == 3) {
                if (v == 6) {
                    if (skv_session_begin_turn(s, 1) != SKV_OK) ++res->aux_err;
                } else {
                    skv_session_reset_turn(s);
                }
            }
            rc = skv_step(e, s, &p, t == 2 ? NULL : qe, qr, qm, 0, g.n_layers, delta, rows, w, nf, &st, 1 + t % 2);
            ++res->steps;
            if (rc != SKV_OK) {
                ++res->step_err;
                continue;
            }
            h = (h ^ skv_xxh64(delta, (size_t)g.n_layers * g.d * 4, 7)) * 1099511628211ULL;
            for (l = 0; l < g.n_layers; ++l) {
                res->fired += nf[l];
                h = (h ^ skv_xxh64(rows + (int64_t)l * p.k, (size_t)nf[l] * 8, 8)) * 1099511628211ULL;
                h = (h ^ skv_xxh64(w + (int64_t)l * p.k, (size_t)nf[l] * 8, 9)) * 1099511628211ULL;
            }
            {
                int64_t v2s[6] = {st.ent_top1, st.ent_top2, st.ent_veto, st.ent_carried, st.dec_best, st.rel_veto};
                h = (h ^ skv_xxh64(v2s, sizeof(v2s), 11)) * 1099511628211ULL;
            }
            nr = skv_session_get_top_entities(s, routes, 8);
            for (j = 0; j < nr; ++j)
                if (routes[j] < 0 || routes[j] >= g.n_ent) ++res->aux_err;
            h = (h ^ skv_xxh64(routes, (size_t)(nr > 0 ? nr : 0) * 8, 10)) * 1099511628211ULL;
            (void)rs;
        }
        if (v == 6) {
            skv_stats st;
            if (skv_relation_check(e, s, &p, qr, &st) != SKV_OK) ++res->aux_err;
            h = (h ^ skv_xxh64(&st.rel_veto, 8, 12)) * 1099511628211ULL;
            h = (h ^ skv_xxh64(&st.dec_best, 8, 13)) * 1099511628211ULL;
        }
        skv_session_free(s);
    }
    if (aux) { /* the rest of the API on the (possibly corrupt but validated) engine */
        int64_t ents[8 * 3], sc[8];
        double scs[8 * 3];
        float *qb = (float *)malloc((size_t)8 * g.d_gate * 4);
        int i, rc;
        int64_t ent;
        int32_t rel;
        skv_params p;
        skv_params_init(&p);
        p.tau_e = 0.0f;
        for (i = 0; i < 8; ++i) cr_unit(&r, qb + (int64_t)i * g.d_gate, g.d_gate);
        rc = skv_route_batch(e, &p, 8, qb, 3, ents, scs, sc, 2);
        if (rc != SKV_OK) ++res->aux_err;
        for (i = 0; i < 8 * 3; ++i)
            if (ents[i] < -1 || ents[i] >= g.n_ent) ++res->aux_err;
        free(qb);
        if (skv_counts(e, &nf_tot, &ne_tot, &nd) != SKV_OK || nf_tot != g.n_facts || ne_tot != g.n_ent || nd < 0 ||
            nd > g.n_facts)
            ++res->aux_err;
        for (i = 0; i < 4; ++i) {
            const int64_t f = (int64_t)(cr_next(&r) % (uint64_t)g.n_facts);
            if (skv_fact_info(e, f, &ent, &rel) != SKV_OK || ent < 0 || ent >= g.n_ent || rel < 0 || rel >= g.n_rel)
                ++res->aux_err;
            if (skv_tombstone_fact(e, f) != SKV_OK || skv_is_dead(e, f) != 1) ++res->aux_err;
        }
        if (skv_is_shard(e)) {
            if (skv_prefault(e, SKV_GATE | SKV_KV, 2) < 0 || skv_resident(e, SKV_GATE) < 0 ||
                skv_evict(e, SKV_KV, 0) != SKV_OK)
                ++res->aux_err;
            rc = skv_verify(e, 2);
            if (rc != SKV_OK && rc != SKV_ECHECKSUM) ++res->aux_err;
        }
    }
    free(qe);
    free(qr);
    free(qm);
    free(delta);
    return h;
}

/* the shard's sections copied into separate heap blocks -> skv_new (ASan-visible bounds) */
static skv_engine *heap_engine(const char *path, const skv_engine *mm, void **blocks) {
    skv_shard_hdr hd;
    skv_arrays a;
    skv_geom g;
    int fd = open(path, O_RDONLY), i, err = 0;
    skv_engine *e = NULL;
    memset(&a, 0, sizeof(a));
    for (i = 0; i < NSEC_ALL; ++i) blocks[i] = NULL;
    if (fd < 0) return NULL;
    if (pread(fd, &hd, sizeof(hd), 0) != (ssize_t)sizeof(hd) || skv_geometry(mm, &g) != SKV_OK) {
        close(fd);
        return NULL;
    }
    for (i = 0; i < SKV_SHARD_NSEC; ++i) {
        if (hd.len[i] <= 0) continue;
        blocks[i] = malloc((size_t)hd.len[i]);
        if (!blocks[i] || pread(fd, blocks[i], (size_t)hd.len[i], (off_t)hd.off[i]) != (ssize_t)hd.len[i]) {
            close(fd);
            return NULL;
        }
        sec_set_local(&a, i, blocks[i]);
    }
    if (hd.version >= 3) {
        for (i = 0; i < SKV_SHARD_NEXT; ++i) {
            const int si = SKV_SHARD_NSEC + i;
            if (hd.ext_len[i] <= 0) continue;
            blocks[si] = malloc((size_t)hd.ext_len[i]);
            if (!blocks[si] ||
                pread(fd, blocks[si], (size_t)hd.ext_len[i], (off_t)hd.ext_off[i]) != (ssize_t)hd.ext_len[i]) {
                close(fd);
                return NULL;
            }
            sec_set_local(&a, si, blocks[si]);
        }
    }
    close(fd);
    e = skv_new(&g, &a, &err);
    return e;
}

static void child_run(const char *path, const char *path2, uint64_t seed, result *res) {
    skv_open_opts o;
    skv_engine *e;
    int err = 12345;
    memset(&o, 0, sizeof(o));
    o.nthreads = 2;
    e = skv_open(path, &o, NULL, &err);
    res->open0 = e ? SKV_OK : err;
    skv_free(e);
    o.verify = 1;
    err = 12345;
    e = skv_open(path, &o, NULL, &err);
    res->open1 = e ? SKV_OK : err;
    skv_free(e);
    if (res->open0 != SKV_OK) return;
    o.verify = 0;
    o.willneed = 1;
    e = skv_open(path, &o, NULL, &err);
    if (!e) {
        ++res->aux_err;
        return;
    }
    {
        void *blocks[NSEC_ALL];
        const uint64_t h0 = exercise(e, seed, res, 0);
        skv_engine *he = heap_engine(path, e, blocks), *re;
        int i;
        if (he) {
            res->heap_ok = 1;
            res->heap_mismatch = exercise(he, seed, res, 0) != h0;
            skv_free(he);
        }
        for (i = 0; i < NSEC_ALL; ++i) free(blocks[i]);
        if (skv_save(e, path2) == SKV_OK) {
            o.verify = 1;
            re = skv_open(path2, &o, NULL, &err);
            if (re) {
                res->rt_ok = 1;
                res->rt_mismatch = exercise(re, seed, res, 0) != h0;
                skv_free(re);
            }
            unlink(path2);
        }
        exercise(e, seed ^ 0xABCDEFULL, res, 1);
    }
    skv_free(e);
}

/* ------------------------------------------------------------------ mutations (parent) */
typedef struct {
    uint8_t *b;
    int64_t n;
} fbuf;

static int64_t rint_(int64_t lo, int64_t hi) { return lo + (int64_t)(rnd() % (uint64_t)(hi - lo + 1)); }

static void resign_hdr(fbuf *f) {
    uint64_t z = 0, c;
    if (f->n < SKV_SHARD_HDR_BYTES) return;
    memcpy(f->b + offsetof(skv_shard_hdr, check), &z, 8);
    c = skv_xxh64(f->b, SKV_SHARD_HDR_BYTES, SKV_SHARD_HASH_SEED);
    memcpy(f->b + offsetof(skv_shard_hdr, check), &c, 8);
}
static void resign_sec(fbuf *f, int s) {
    int64_t off, len;
    uint64_t hv;
    if (f->n < SKV_SHARD_HDR_BYTES) return;
    memcpy(&off, f->b + offsetof(skv_shard_hdr, off) + 8 * (size_t)s, 8);
    memcpy(&len, f->b + offsetof(skv_shard_hdr, len) + 8 * (size_t)s, 8);
    if (off < 0 || len < 0 || off > f->n || len > f->n - off) return;
    hv = skv_xxh64(f->b + off, (size_t)len, (uint64_t)s);
    memcpy(f->b + offsetof(skv_shard_hdr, sec_hash) + 8 * (size_t)s, &hv, 8);
}
static void resign_ext(fbuf *f, int x) {
    int64_t off, len;
    uint64_t hv;
    if (f->n < SKV_SHARD_HDR_BYTES) return;
    memcpy(&off, f->b + offsetof(skv_shard_hdr, ext_off) + 8 * (size_t)x, 8);
    memcpy(&len, f->b + offsetof(skv_shard_hdr, ext_len) + 8 * (size_t)x, 8);
    if (off < 0 || len < 0 || off > f->n || len > f->n - off) return;
    hv = skv_xxh64(len > 0 ? f->b + off : NULL, (size_t)len, (uint64_t)(SKV_SHARD_EXT_SEED + x));
    memcpy(f->b + offsetof(skv_shard_hdr, ext_hash) + 8 * (size_t)x, &hv, 8);
}
static void resign_all(fbuf *f) {
    int s;
    uint32_t ver = 0;
    for (s = 0; s < SKV_SHARD_NSEC; ++s) resign_sec(f, s);
    if (f->n >= SKV_SHARD_HDR_BYTES) {
        memcpy(&ver, f->b + offsetof(skv_shard_hdr, version), 4);
        if (ver >= 3)
            for (s = 0; s < SKV_SHARD_NEXT; ++s) resign_ext(f, s);
    }
    resign_hdr(f);
}
static int ext_span(const fbuf *f, int x, int64_t *off, int64_t *len) {
    memcpy(off, f->b + offsetof(skv_shard_hdr, ext_off) + 8 * (size_t)x, 8);
    memcpy(len, f->b + offsetof(skv_shard_hdr, ext_len) + 8 * (size_t)x, 8);
    return *len > 0 && *off >= 0 && *off <= f->n && *len <= f->n - *off;
}
static int sec_span(const fbuf *f, int s, int64_t *off, int64_t *len) {
    memcpy(off, f->b + offsetof(skv_shard_hdr, off) + 8 * (size_t)s, 8);
    memcpy(len, f->b + offsetof(skv_shard_hdr, len) + 8 * (size_t)s, 8);
    return *len > 0 && *off >= 0 && *off <= f->n && *len <= f->n - *off;
}

static int64_t interesting_i64(int64_t v) {
    switch (rnd() % 12) {
    case 0: return 0;
    case 1: return 1;
    case 2: return -1;
    /* wrap-around arithmetic (two's complement) so the fuzzer itself never overflows */
    case 3: return (int64_t)((uint64_t)v + 1u);
    case 4: return (int64_t)((uint64_t)v - 1u);
    case 5: return (int64_t)((uint64_t)v << 1);
    case 6: return v / 2;
    case 7: return INT64_MAX;
    case 8: return INT64_MIN;
    case 9: return (int64_t)1 << 31;
    case 10: return (int64_t)1 << 62;
    default: return (int64_t)rnd();
    }
}

static void mut_header_flip(fbuf *f) {
    int k = (int)rint_(1, 8), i;
    for (i = 0; i < k; ++i) {
        const int64_t pos = rint_(0, SKV_SHARD_HDR_BYTES - 1);
        f->b[pos] ^= (uint8_t)rint_(1, 255);
    }
}

static void mut_header_field(fbuf *f) {
    const int which = (int)(rnd() % 8);
    if (which == 0) { /* u32 fields */
        static const size_t offs[4] = {offsetof(skv_shard_hdr, version), offsetof(skv_shard_hdr, header_bytes),
                                       offsetof(skv_shard_hdr, n_sections), offsetof(skv_shard_hdr, flags)};
        const size_t o = offs[rnd() % 4];
        uint32_t v;
        memcpy(&v, f->b + o, 4);
        v = (uint32_t)interesting_i64((int64_t)v);
        memcpy(f->b + o, &v, 4);
    } else if (which <= 6) { /* int64 fields */
        size_t o;
        int64_t v;
        switch (which) {
        case 1: o = offsetof(skv_shard_hdr, file_bytes); break;
        case 2: case 3: o = offsetof(skv_shard_hdr, geo) + 8 * (size_t)(rnd() % SKV_SHARD_NGEO); break;
        case 4: o = offsetof(skv_shard_hdr, off) + 8 * (size_t)(rnd() % SKV_SHARD_NSEC); break;
        case 5: o = offsetof(skv_shard_hdr, len) + 8 * (size_t)(rnd() % SKV_SHARD_NSEC); break;
        default: o = offsetof(skv_shard_hdr, n_dead); break;
        }
        memcpy(&v, f->b + o, 8);
        v = interesting_i64(v);
        memcpy(f->b + o, &v, 8);
    } else { /* presets */
        const size_t o = offsetof(skv_shard_hdr, presets) + sizeof(skv_preset) * (size_t)(rnd() % SKV_N_PRESETS);
        skv_preset p;
        memcpy(&p, f->b + o, sizeof(p));
        switch (rnd() % 4) {
        case 0: p.nprobe1 = (int32_t)interesting_i64(p.nprobe1); break;
        case 1: p.nprobe2 = (int32_t)interesting_i64(p.nprobe2); break;
        case 2: p.target = (rnd() & 1) ? NAN : 2.0f; break;
        default: p.recall = (rnd() & 1) ? -INFINITY : 0.5f; break;
        }
        memcpy(f->b + o, &p, sizeof(p));
    }
    resign_hdr(f);
}

static void mut_index(fbuf *f) {
    static const int secs[9] = {SKV_S_ENT_OFF, SKV_S_C1_OFF,   SKV_S_C2_OFF, SKV_S_FACT_REL, SKV_S_FACT_ENT,
                                SKV_S_VAL_RANK, SKV_S_VAL_BASE, SKV_S_DEAD,   SKV_S_VAL_NZ};
    static const int esz[9] = {8, 4, 8, 4, 4, 8, 8, 8, 8};
    int tries, i;
    for (tries = 0; tries < 20; ++tries) {
        const int k = (int)(rnd() % 9), s = secs[k], es = esz[k];
        int64_t off, len;
        if (!sec_span(f, s, &off, &len) || len < es) continue;
        for (i = 0; i < (int)rint_(1, 3); ++i) {
            const int64_t pos = off + es * rint_(0, len / es - 1);
            if (es == 8) {
                int64_t v;
                memcpy(&v, f->b + pos, 8);
                v = (s == SKV_S_DEAD || s == SKV_S_VAL_NZ) ? (int64_t)((uint64_t)v ^ ((uint64_t)1 << (rnd() % 64)))
                                                           : interesting_i64(v);
                memcpy(f->b + pos, &v, 8);
            } else {
                int32_t v;
                memcpy(&v, f->b + pos, 4);
                v = (int32_t)interesting_i64(v);
                memcpy(f->b + pos, &v, 4);
            }
        }
        resign_sec(f, s);
        resign_hdr(f);
        return;
    }
}

static void mut_float(fbuf *f) {
    static const int s32[11] = {SKV_S_ENT_U,     SKV_S_ENT_L1,    SKV_S_C1_SCALE, SKV_S_C1_L1,
                                SKV_S_C2_SCALE,  SKV_S_C2_L1,     SKV_S_REL_SCALE, SKV_S_REL_L1,
                                SKV_S_KEY_U,     SKV_S_KEY_L1,    SKV_S_REL_GRAM};
    int tries, i;
    for (tries = 0; tries < 20; ++tries) {
        int s = s32[rnd() % 11];
        int64_t off, len;
        int es;
        if (rnd() % 4 == 0) s = (rnd() & 1) ? SKV_S_W_DIAG : SKV_S_W_U;
        es = (s == SKV_S_REL_GRAM || s == SKV_S_W_DIAG || s == SKV_S_W_U) ? 8 : 4;
        if (!sec_span(f, s, &off, &len) || len < es) continue;
        for (i = 0; i < (int)rint_(1, 8); ++i) {
            const int64_t pos = off + es * rint_(0, len / es - 1);
            double v;
            switch (rnd() % 8) {
            case 0: v = NAN; break;
            case 1: v = INFINITY; break;
            case 2: v = -INFINITY; break;
            case 3: v = -1.0; break;
            case 4: v = 0.0; break;
            case 5: v = 1e30; break;
            case 6: v = 1e-40; break;
            default: v = -0.0; break;
            }
            if (es == 8) {
                memcpy(f->b + pos, &v, 8);
            } else {
                const float fv = (float)v;
                memcpy(f->b + pos, &fv, 4);
            }
        }
        resign_sec(f, s);
        resign_hdr(f);
        return;
    }
}

static void mut_codes(fbuf *f) {
    static const int secs[9] = {SKV_S_ENT_CODES, SKV_S_ENT_HS,   SKV_S_C1_CODES,  SKV_S_C2_CODES, SKV_S_REL_CODES,
                                SKV_S_KEY_CODES, SKV_S_KEY_HS,   SKV_S_VAL_CODES, SKV_S_VAL_HS};
    int tries, i;
    for (tries = 0; tries < 20; ++tries) {
        const int s = secs[rnd() % 9];
        const int hs = s == SKV_S_ENT_HS || s == SKV_S_KEY_HS || s == SKV_S_VAL_HS;
        int64_t off, len;
        if (!sec_span(f, s, &off, &len) || len < 2) continue;
        for (i = 0; i < (int)rint_(1, 64); ++i) {
            if (hs) {
                static const uint16_t special[6] = {0x7C00, 0xFC00, 0x7E00, 0xFFFF, 0x7BFF, 0x0001};
                const int64_t pos = off + 2 * rint_(0, len / 2 - 1);
                const uint16_t v = (rnd() & 1) ? special[rnd() % 6] : (uint16_t)rnd();
                memcpy(f->b + pos, &v, 2);
            } else {
                f->b[off + rint_(0, len - 1)] = (uint8_t)rnd();
            }
        }
        resign_sec(f, s);
        resign_hdr(f);
        return;
    }
}

static void mut_payload(fbuf *f) {
    int i;
    for (i = 0; i < (int)rint_(1, 4); ++i) {
        const int64_t pos = rint_(SKV_SHARD_HDR_BYTES, f->n - 1);
        f->b[pos] ^= (uint8_t)rint_(1, 255);
    }
}

static void resize(fbuf *f, int64_t n) {
    uint8_t *nb = (uint8_t *)calloc((size_t)n + 1, 1);
    memcpy(nb, f->b, (size_t)(n < f->n ? n : f->n));
    free(f->b);
    f->b = nb;
    f->n = n;
}

/* v3 extension header mutations (always produces a strictly illegal header; must be rejected) */
static void mut_v3_ext_hdr(fbuf *f) {
    const int sub = (int)(rnd() % 7);
    uint32_t ver = 0;
    memcpy(&ver, f->b + offsetof(skv_shard_hdr, version), 4);
    if (sub == 0) { /* bad n_ext */
        uint32_t v;
        memcpy(&v, f->b + offsetof(skv_shard_hdr, n_ext), 4);
        do {
            v = (uint32_t)interesting_i64((int64_t)v);
        } while ((ver == 2 && v == 0) || (ver >= 3 && v == SKV_SHARD_NEXT));
        memcpy(f->b + offsetof(skv_shard_hdr, n_ext), &v, 4);
    } else if (sub == 1) { /* non-zero ext_flags */
        uint32_t v = (uint32_t)rint_(1, 0x7FFFFFFF);
        memcpy(f->b + offsetof(skv_shard_hdr, ext_flags), &v, 4);
    } else if (sub == 2) { /* corrupt ext_geo (n_dec, has_rel_veto, or reserved slot 2..7) */
        const int idx = (int)(rnd() % SKV_SHARD_NEXT_SLOTS);
        const size_t o = offsetof(skv_shard_hdr, ext_geo) + 8 * (size_t)idx;
        int64_t cur, nv;
        memcpy(&cur, f->b + o, 8);
        do {
            nv = interesting_i64(cur);
        } while (nv == cur);
        memcpy(f->b + o, &nv, 8);
    } else if (sub == 3) { /* corrupt ext_off (active or reserved slot) */
        const int idx = (int)(rnd() % SKV_SHARD_NEXT_SLOTS);
        const size_t o = offsetof(skv_shard_hdr, ext_off) + 8 * (size_t)idx;
        int64_t cur, nv;
        memcpy(&cur, f->b + o, 8);
        do {
            nv = interesting_i64(cur);
        } while (nv == cur);
        memcpy(f->b + o, &nv, 8);
    } else if (sub == 4) { /* corrupt ext_len (active or reserved slot) */
        const int idx = (int)(rnd() % SKV_SHARD_NEXT_SLOTS);
        const size_t o = offsetof(skv_shard_hdr, ext_len) + 8 * (size_t)idx;
        int64_t cur, nv;
        memcpy(&cur, f->b + o, 8);
        do {
            nv = interesting_i64(cur);
        } while (nv == cur);
        memcpy(f->b + o, &nv, 8);
    } else if (sub == 5) { /* non-zero reserved ext_hash[4..7] */
        const int idx = SKV_SHARD_NEXT + (int)(rnd() % (SKV_SHARD_NEXT_SLOTS - SKV_SHARD_NEXT));
        const uint64_t nv = rnd() | 1u;
        memcpy(f->b + offsetof(skv_shard_hdr, ext_hash) + 8 * (size_t)idx, &nv, 8);
    } else { /* version mismatch: v3 -> v2 keeping n_ext=4, or v2 -> v3 keeping n_ext=0 */
        const uint32_t nv = (ver == 2) ? 3u : 2u;
        memcpy(f->b + offsetof(skv_shard_hdr, version), &nv, 4);
    }
    resign_hdr(f);
}

/* v3 extension payload mutations (decoy codes / scales / l1 and per-relation veto table) + re-sign */
static void mut_v3_dec_veto(fbuf *f) {
    int tries, i;
    for (tries = 0; tries < 20; ++tries) {
        const int x = (int)(rnd() % SKV_SHARD_NEXT);
        int64_t off, len;
        if (!ext_span(f, x, &off, &len)) continue;
        if (x == SKV_X_DEC_CODES) {
            for (i = 0; i < (int)rint_(1, 64); ++i) f->b[off + rint_(0, len - 1)] = (uint8_t)rnd();
        } else {
            if (len < 4) continue;
            for (i = 0; i < (int)rint_(1, 8); ++i) {
                const int64_t pos = off + 4 * rint_(0, len / 4 - 1);
                float fv;
                switch (rnd() % 8) {
                case 0: fv = NAN; break;
                case 1: fv = INFINITY; break;
                case 2: fv = -INFINITY; break;
                case 3: fv = -1.0f; break;
                case 4: fv = 0.0f; break;
                case 5: fv = 1e30f; break;
                case 6: fv = 1e-35f; break;
                default: fv = -0.0f; break;
                }
                memcpy(f->b + pos, &fv, 4);
            }
        }
        resign_ext(f, x);
        resign_hdr(f);
        return;
    }
    /* fallback if base shard had no extension payload (e.g. legacy v2): corrupt ext_flags */
    mut_v3_ext_hdr(f);
}

/* returns the layout sub-case (for expectations) */
static int mut_layout(fbuf *f) {
    const int sub = (int)(rnd() % 4);
    if (sub == 0) { /* swap two different section offsets */
        int a = 0, b = 1, k;
        int64_t oa = 0, ob = 0;
        for (k = 0; k < 100; ++k) {
            a = (int)(rnd() % SKV_SHARD_NSEC);
            b = (a + 1 + (int)(rnd() % (SKV_SHARD_NSEC - 1))) % SKV_SHARD_NSEC;
            memcpy(&oa, f->b + offsetof(skv_shard_hdr, off) + 8 * (size_t)a, 8);
            memcpy(&ob, f->b + offsetof(skv_shard_hdr, off) + 8 * (size_t)b, 8);
            if (oa != ob) break;
        }
        memcpy(f->b + offsetof(skv_shard_hdr, off) + 8 * (size_t)a, &ob, 8);
        memcpy(f->b + offsetof(skv_shard_hdr, off) + 8 * (size_t)b, &oa, 8);
        resign_hdr(f);
    } else if (sub == 1) { /* a non-empty section declared empty */
        int s, k;
        for (k = 0; k < 40; ++k) {
            int64_t len;
            s = (int)(rnd() % SKV_SHARD_NSEC);
            memcpy(&len, f->b + offsetof(skv_shard_hdr, len) + 8 * (size_t)s, 8);
            if (len > 0) {
                len = 0;
                memcpy(f->b + offsetof(skv_shard_hdr, len) + 8 * (size_t)s, &len, 8);
                break;
            }
        }
        resign_hdr(f);
    } else if (sub == 2) { /* every section shifted by one page (file grows, offsets non-canonical) */
        const int64_t n0 = f->n;
        int s;
        int64_t fb;
        uint32_t ver = 0;
        resize(f, n0 + 4096);
        memmove(f->b + 2 * SKV_SHARD_HDR_BYTES, f->b + SKV_SHARD_HDR_BYTES, (size_t)(n0 - SKV_SHARD_HDR_BYTES));
        memset(f->b + SKV_SHARD_HDR_BYTES, 0, 4096);
        for (s = 0; s < SKV_SHARD_NSEC; ++s) {
            int64_t o;
            memcpy(&o, f->b + offsetof(skv_shard_hdr, off) + 8 * (size_t)s, 8);
            o += 4096;
            memcpy(f->b + offsetof(skv_shard_hdr, off) + 8 * (size_t)s, &o, 8);
        }
        memcpy(&ver, f->b + offsetof(skv_shard_hdr, version), 4);
        if (ver >= 3) {
            for (s = 0; s < SKV_SHARD_NEXT; ++s) {
                int64_t o;
                memcpy(&o, f->b + offsetof(skv_shard_hdr, ext_off) + 8 * (size_t)s, 8);
                o += 4096;
                memcpy(f->b + offsetof(skv_shard_hdr, ext_off) + 8 * (size_t)s, &o, 8);
            }
        }
        fb = f->n;
        memcpy(f->b + offsetof(skv_shard_hdr, file_bytes), &fb, 8);
        resign_all(f);
    } else { /* foreign or v1 magic */
        memcpy(f->b, (rnd() & 1) ? SKV_SHARD_MAGIC_V1 : "GGUF\0\0\0\3", 8);
        resign_hdr(f);
    }
    return sub;
}

/* ------------------------------------------------------------------ main */
typedef struct {
    int64_t n, opened0, opened1, crashes, san_exits, hangs, unexpected, undetected, step_err, aux_err;
    int64_t heap_fail, rt_fail, steps, fired;
    int64_t code0[10], code1[10]; /* index -code (0 OK .. 9 ESTATE) */
} tally;

static int code_ok(int c) { return c == SKV_OK || c == SKV_EFORMAT || c == SKV_ECHECKSUM || c == SKV_EVERSION; }

int main(int argc, char **argv) {
    int64_t N = 1000, i, v2_cases = 0;
    uint64_t seed = 31031;
    const char *json = NULL;
    char dir[400], base_path[NBASE][512];
    int keep = 0, b, c, fails = 0;
    fbuf base[NBASE];
    tally T[NCLASS];
    const char *tmp = getenv("SKV_TEST_TMP");
    int64_t t_start;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    t_start = (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
    snprintf(dir, sizeof(dir), "%s/fuzz", tmp && *tmp ? tmp : "/tmp");
    for (i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--n") && i + 1 < argc) N = atol(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint64_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "--dir") && i + 1 < argc) snprintf(dir, sizeof(dir), "%s", argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
        else if (!strcmp(argv[i], "--keep-crashes")) keep = 1;
        else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    mkdir(dir, 0755);
    printf("skv-engine shard fuzzer: %s, %ld cases, dir %s\n", skv_build_info(), (long)N, dir);
    /* four valid base shards, built in a child process: the parent must never start an OpenMP
     * team (libgomp's thread pool does not survive fork, children would hang) */
    rs = seed * 0x9E3779B97F4A7C15ULL | 1u;
    for (b = 0; b < NBASE; ++b)
        snprintf(base_path[b], sizeof(base_path[b]), "%s/base_%d_%d.shard", dir, (int)getpid(), b);
    {
        int status = 0;
        pid_t pid;
        fflush(stdout);
        pid = fork();
        if (pid == 0) {
            for (b = 0; b < NBASE; ++b) {
                world w;
                skv_engine *e;
                int err = 0;
                skv_preset pf = {1, 2, 0.99f, 0.995f};
                if (b == 0) {
                    make_world(&w, 128, 128, 128, 120, 8, 3, 2, SKV_ENT_C6, 1, 2);
                    world_add_v2(&w, 24, 1);
                } else if (b == 1) {
                    make_world(&w, 128, 128, 128, 100, 6, 2, 2, SKV_ENT_BF16, 1, 0);
                    world_add_v2(&w, 16, 0);
                } else if (b == 2) {
                    make_world(&w, 256, 128, 128, 80, 5, 2, 1, SKV_ENT_C6, 0, 1);
                    world_add_v2(&w, 0, 1);
                } else {
                    make_world(&w, 128, 128, 128, 90, 6, 2, 2, SKV_ENT_C6, 1, 1);
                }
                e = skv_new(&w.g, &w.a, &err);
                if (!e) _exit(10 + b);
                if (w.g.n_coarse > 0) skv_set_preset(e, SKV_PRESET_FAST, &pf);
                skv_tombstone_fact(e, 1);
                skv_tombstone_fact(e, w.g.n_facts - 1);
                if (skv_save(e, base_path[b]) != SKV_OK) _exit(20 + b);
                skv_free(e);
                world_free(&w);
            }
            _exit(0);
        }
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "building the base shards failed (status %d)\n", status);
            return 1;
        }
    }
    for (b = 0; b < NBASE; ++b) {
        FILE *fp = fopen(base_path[b], "rb");
        if (!fp) return 1;
        fseek(fp, 0, SEEK_END);
        base[b].n = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        base[b].b = (uint8_t *)malloc((size_t)base[b].n);
        if (fread(base[b].b, 1, (size_t)base[b].n, fp) != (size_t)base[b].n) return 1;
        fclose(fp);
        unlink(base_path[b]);
    }
    /* convert base 3 into a valid legacy v2 shard (version 2, zero extension) to fuzz v2 compat */
    {
        uint32_t ver2 = 2u;
        const size_t ext_start = offsetof(skv_shard_hdr, n_ext);
        memcpy(base[3].b + offsetof(skv_shard_hdr, version), &ver2, 4);
        memset(base[3].b + ext_start, 0, SKV_SHARD_HDR_BYTES - ext_start);
        resign_hdr(&base[3]);
    }
    memset(T, 0, sizeof(T));
    for (i = 0; i < N; ++i) {
        const int cls = (int)(i % NCLASS);
        const int bi = (cls == 11) ? (int)((i / NCLASS) % 3) : (int)((i / NCLASS) % NBASE);
        char path[512], path2[512];
        fbuf f;
        int fd[2], status = 0, sub = -1, k, hit_v2 = (cls == 10 || cls == 11);
        pid_t pid;
        result res;
        tally *t = &T[cls];
        FILE *fp;
        f.n = base[bi].n;
        f.b = (uint8_t *)malloc((size_t)f.n + 1);
        memcpy(f.b, base[bi].b, (size_t)f.n);
        switch (cls) {
        case 0: mut_header_flip(&f); break;
        case 1: mut_header_field(&f); break;
        case 2: resize(&f, rint_(0, f.n - 1)); break;
        case 3: resize(&f, f.n + rint_(1, 3 * 4096)); break;
        case 4: mut_index(&f); break;
        case 5: mut_float(&f); break;
        case 6: mut_codes(&f); break;
        case 7: mut_payload(&f); break;
        case 8:
            for (k = 0; k < (int)rint_(2, 5); ++k) switch (rnd() % 8) {
                case 0: mut_header_flip(&f); break;
                case 1: mut_header_field(&f); break;
                case 2: mut_index(&f); break;
                case 3: mut_float(&f); break;
                case 4: mut_codes(&f); break;
                case 5: mut_payload(&f); break;
                case 6: mut_v3_ext_hdr(&f); hit_v2 = 1; break;
                default: mut_v3_dec_veto(&f); hit_v2 = 1; break;
                }
            if (rnd() & 1) resign_all(&f);
            break;
        case 9: sub = mut_layout(&f); break;
        case 10: mut_v3_ext_hdr(&f); break;
        default: mut_v3_dec_veto(&f); break;
        }
        if (hit_v2) ++v2_cases;
        snprintf(path, sizeof(path), "%s/case_%d_%ld.shard", dir, (int)getpid(), (long)i);
        snprintf(path2, sizeof(path2), "%s/case_%d_%ld.rt.shard", dir, (int)getpid(), (long)i);
        fp = fopen(path, "wb");
        if (!fp || (f.n > 0 && fwrite(f.b, 1, (size_t)f.n, fp) != (size_t)f.n)) {
            fprintf(stderr, "cannot write %s\n", path);
            return 1;
        }
        fclose(fp);
        memset(&res, 0, sizeof(res));
        if (pipe(fd) != 0) return 1;
        fflush(stdout);
        fflush(stderr);
        pid = fork();
        if (pid == 0) {
            close(fd[0]);
            alarm(60);
            child_run(path, path2, seed ^ (uint64_t)i * 0x9E3779B97F4A7C15ULL, &res);
            res.done = 1;
            if (write(fd[1], &res, sizeof(res)) != (ssize_t)sizeof(res)) _exit(3);
            _exit(0);
        }
        close(fd[1]);
        {
            ssize_t got = 0, r;
            uint8_t *rp = (uint8_t *)&res;
            while (got < (ssize_t)sizeof(res) && (r = read(fd[0], rp + got, sizeof(res) - (size_t)got)) > 0) got += r;
            if (got != (ssize_t)sizeof(res)) memset(&res, 0, sizeof(res));
        }
        close(fd[0]);
        waitpid(pid, &status, 0);
        ++t->n;
        {
            int bad = 0;
            if (WIFSIGNALED(status)) {
                if (WTERMSIG(status) == SIGALRM) ++t->hangs;
                else ++t->crashes;
                bad = 1;
                fprintf(stderr, "case %ld (%s, base %d): child killed by signal %d\n", (long)i, CLASS_NAME[cls], bi,
                        WTERMSIG(status));
            } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || !res.done) {
                ++t->san_exits;
                bad = 1;
                fprintf(stderr, "case %ld (%s, base %d): child exit status %d (sanitizer report?)\n", (long)i,
                        CLASS_NAME[cls], bi, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            } else {
                const int c0 = -res.open0, c1 = -res.open1;
                if (c0 >= 0 && c0 < 10) ++t->code0[c0];
                if (c1 >= 0 && c1 < 10) ++t->code1[c1];
                t->opened0 += res.open0 == SKV_OK;
                t->opened1 += res.open1 == SKV_OK;
                if (!code_ok(res.open0) || !code_ok(res.open1)) {
                    ++t->unexpected;
                    bad = 1;
                    fprintf(stderr, "case %ld (%s): unexpected codes %d / %d\n", (long)i, CLASS_NAME[cls], res.open0,
                            res.open1);
                }
                /* corruption that must be detected */
                if ((cls == 0 && (res.open0 == SKV_OK || res.open1 == SKV_OK)) ||
                    ((cls == 2 || cls == 3) && (res.open0 != SKV_EFORMAT || res.open1 != SKV_EFORMAT)) ||
                    (cls == 7 && res.open1 != SKV_ECHECKSUM) ||
                    ((cls == 9 || cls == 10) && (res.open0 == SKV_OK || res.open1 == SKV_OK)) ||
                    (res.open1 == SKV_OK && res.open0 != SKV_OK)) {
                    ++t->undetected;
                    bad = 1;
                    fprintf(stderr, "case %ld (%s, sub %d): corruption not detected (%d / %d)\n", (long)i,
                            CLASS_NAME[cls], sub, res.open0, res.open1);
                }
                if (res.open0 == SKV_OK) {
                    if (!res.heap_ok || res.heap_mismatch) {
                        ++t->heap_fail;
                        bad = 1;
                        fprintf(stderr, "case %ld (%s): heap engine %s\n", (long)i, CLASS_NAME[cls],
                                res.heap_ok ? "outputs differ" : "refused a shard skv_open accepted");
                    }
                    if (!res.rt_ok || res.rt_mismatch) {
                        ++t->rt_fail;
                        bad = 1;
                        fprintf(stderr, "case %ld (%s): save/open round trip %s\n", (long)i, CLASS_NAME[cls],
                                res.rt_ok ? "outputs differ" : "failed");
                    }
                }
                if (res.step_err || res.aux_err) {
                    bad = 1;
                    fprintf(stderr, "case %ld (%s): %d step errors, %d API errors on an opened shard\n", (long)i,
                            CLASS_NAME[cls], res.step_err, res.aux_err);
                }
                t->step_err += res.step_err;
                t->aux_err += res.aux_err;
                t->steps += res.steps;
                t->fired += res.fired;
            }
            if (bad) {
                ++fails;
                if (keep) {
                    char kp[600];
                    snprintf(kp, sizeof(kp), "%s/fail_%ld_%s.shard", dir, (long)i, CLASS_NAME[cls]);
                    rename(path, kp);
                }
            }
        }
        unlink(path);
        unlink(path2);
        free(f.b);
    }
    {
        tally S;
        double wall;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        wall = (double)((int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec - t_start) * 1e-9;
        memset(&S, 0, sizeof(S));
        printf("%-12s %5s %7s %7s %6s %6s %6s %6s %6s %6s %7s %8s | codes without verify (ok/fmt/cksum/ver) | with verify\n",
               "class", "n", "open", "open+v", "crash", "san", "hang", "unexp", "undet", "heap", "rt", "steps");
        for (c = 0; c < NCLASS; ++c) {
            const tally *t = &T[c];
            printf("%-12s %5ld %7ld %7ld %6ld %6ld %6ld %6ld %6ld %6ld %7ld %8ld | %4ld/%4ld/%4ld/%4ld | %4ld/%4ld/%4ld/%4ld\n",
                   CLASS_NAME[c], (long)t->n, (long)t->opened0, (long)t->opened1, (long)t->crashes,
                   (long)t->san_exits, (long)t->hangs, (long)t->unexpected, (long)t->undetected, (long)t->heap_fail,
                   (long)t->rt_fail, (long)t->steps, (long)t->code0[0], (long)t->code0[6], (long)t->code0[7],
                   (long)t->code0[8], (long)t->code1[0], (long)t->code1[6], (long)t->code1[7], (long)t->code1[8]);
            S.n += t->n;
            S.opened0 += t->opened0;
            S.opened1 += t->opened1;
            S.crashes += t->crashes;
            S.san_exits += t->san_exits;
            S.hangs += t->hangs;
            S.unexpected += t->unexpected;
            S.undetected += t->undetected;
            S.heap_fail += t->heap_fail;
            S.rt_fail += t->rt_fail;
            S.steps += t->steps;
            S.fired += t->fired;
            S.step_err += t->step_err;
            S.aux_err += t->aux_err;
        }
        printf("total: %ld cases, %ld opened without verify (%ld with), %ld steps on opened shards (%ld fired rows), "
               "crashes %ld, sanitizer exits %ld, hangs %ld, unexpected codes %ld, undetected corruption %ld, "
               "heap-copy failures %ld, round-trip failures %ld, step errors %ld, API errors %ld; %.1f s\n",
               (long)S.n, (long)S.opened0, (long)S.opened1, (long)S.steps, (long)S.fired, (long)S.crashes,
               (long)S.san_exits, (long)S.hangs, (long)S.unexpected, (long)S.undetected, (long)S.heap_fail,
               (long)S.rt_fail, (long)S.step_err, (long)S.aux_err, wall);
        if (json) {
            FILE *fp = fopen(json, "w");
            if (fp) {
                fprintf(fp,
                        "{\"build\": \"%s\", \"cases\": %ld, \"v2_cases\": %ld, \"seed\": %lu, \"wall_s\": %.2f, "
                        "\"failures\": %d,\n",
                        skv_build_info(), (long)S.n, (long)v2_cases, (unsigned long)seed, wall, fails);
                fprintf(fp,
                        " \"total\": {\"opened\": %ld, \"opened_verify\": %ld, \"crashes\": %ld, \"sanitizer_exits\": "
                        "%ld, \"hangs\": %ld, \"unexpected_codes\": %ld, \"undetected\": %ld, \"heap_fail\": %ld, "
                        "\"roundtrip_fail\": %ld, \"steps\": %ld, \"fired\": %ld, \"step_errors\": %ld, "
                        "\"api_errors\": %ld},\n \"classes\": {",
                        (long)S.opened0, (long)S.opened1, (long)S.crashes, (long)S.san_exits, (long)S.hangs,
                        (long)S.unexpected, (long)S.undetected, (long)S.heap_fail, (long)S.rt_fail, (long)S.steps,
                        (long)S.fired, (long)S.step_err, (long)S.aux_err);
                for (c = 0; c < NCLASS; ++c) {
                    const tally *t = &T[c];
                    fprintf(fp,
                            "%s\"%s\": {\"n\": %ld, \"opened\": %ld, \"opened_verify\": %ld, \"crashes\": %ld, "
                            "\"undetected\": %ld, \"codes\": {\"ok\": %ld, \"eformat\": %ld, \"echecksum\": %ld, "
                            "\"eversion\": %ld}, \"codes_verify\": {\"ok\": %ld, \"eformat\": %ld, \"echecksum\": %ld, "
                            "\"eversion\": %ld}}",
                            c ? ", " : "", CLASS_NAME[c], (long)t->n, (long)t->opened0, (long)t->opened1,
                            (long)t->crashes, (long)t->undetected, (long)t->code0[0], (long)t->code0[6],
                            (long)t->code0[7], (long)t->code0[8], (long)t->code1[0], (long)t->code1[6],
                            (long)t->code1[7], (long)t->code1[8]);
                }
                fprintf(fp, "}}\n");
                fclose(fp);
            }
        }
    }
    for (b = 0; b < NBASE; ++b) free(base[b].b);
    printf("%d failing cases\n", fails);
    return fails ? 1 : 0;
}
