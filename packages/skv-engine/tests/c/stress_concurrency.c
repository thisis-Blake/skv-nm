/* stress_concurrency.c: concurrent sessions on one shared mmap engine (Job 31f).
 *
 *   Phase S (stable)   N reader threads, each with its own session (own top-k, own routing mode),
 *                      replay token streams on ONE shared engine opened from a v2 shard (mmap).
 *                      Per-token output hashes (delta, fired rows + weights, routes) must equal a
 *                      sequential single-session reference computed on the same engine.
 *   Phase V (volatile) the readers run again while a tombstone/restore writer and an append writer
 *                      (new entities + new facts, lock-free publication) mutate the engine.
 *                      Invariants: every step succeeds; permanently dead facts never fire; every
 *                      fired fact / routed entity is a published id; outputs are finite.
 *   Phase F (final)    writers stopped: phase S again against the final state (bit-exact).
 *   Phase L (live)     (Job 32p) N readers on an skv_live handle while one writer publishes
 *                      compacted generations (tombstone batch -> skv_compact -> skv_open(verify) ->
 *                      skv_live_swap); readers rebind through the entity maps; invariants per token
 *                      and single-threaded replays of whole conversations on the same generation.
 *
 * Default world: a generated bank saved as a v2 shard under $SKV_TEST_TMP (removed at exit).
 * --shard PATH --queries PATH runs on an existing shard (e.g. the 1M-key bank) with a query file
 * written by scripts/skv31f/bench31f.py (format: read_queries below).
 * Options: --sessions N (16) --step-threads T (1) --tokens N (400) --append-facts N --append-ents N
 *          --no-volatile --seed S --json PATH (summary) --live-gens N (phase L generations; default 8
 *          on the generated bank, 0 = off; with --shard only when given). Exit status 0 iff no failure. */
#include "test_world.h"

#include <pthread.h>
#include <time.h>

#if defined(__SANITIZE_THREAD__)
#define SETUP_THREADS 1 /* TSan cannot see libgomp's internal barriers: no OpenMP teams anywhere */
#else
#define SETUP_THREADS 8
#endif

/* ------------------------------------------------------------------ query sets */
typedef struct {
    int64_t ntok;
    int32_t dg, dr, nl, d;
    float *qe, *qr, *qm;
    int32_t *reset;
    skv_params p; /* file mode: the bank's operating point */
    int have_params;
} qset;

static void qset_free(qset *q) {
    free(q->qe);
    free(q->qr);
    free(q->qm);
    free(q->reset);
    memset(q, 0, sizeof(*q));
}

/* "SKVQRY01", int64 ntok, int32 dg, dr, nl, d, int32 params_bytes, int32 0, skv_params,
 * float32 qe[ntok][dg], qr[ntok][dr], qm[ntok][nl][d], int32 reset[ntok] (little-endian) */
static int read_queries(const char *path, qset *q) {
    FILE *fp = fopen(path, "rb");
    char magic[8];
    int32_t hdr[6];
    int ok = 0;
    memset(q, 0, sizeof(*q));
    if (!fp) return 0;
    if (fread(magic, 1, 8, fp) == 8 && memcmp(magic, "SKVQRY01", 8) == 0 && fread(&q->ntok, 8, 1, fp) == 1 &&
        fread(hdr, 4, 6, fp) == 6 && hdr[4] == (int32_t)sizeof(skv_params) && q->ntok > 0 && q->ntok < (1 << 24)) {
        q->dg = hdr[0];
        q->dr = hdr[1];
        q->nl = hdr[2];
        q->d = hdr[3];
        if (q->dg > 0 && q->dr > 0 && q->nl > 0 && q->d > 0 && q->dg <= 65536 && q->dr <= 65536 && q->d <= 65536 &&
            q->nl <= 64 && fread(&q->p, sizeof(skv_params), 1, fp) == 1) {
            q->qe = (float *)malloc((size_t)q->ntok * q->dg * 4);
            q->qr = (float *)malloc((size_t)q->ntok * q->dr * 4);
            q->qm = (float *)malloc((size_t)q->ntok * q->nl * q->d * 4);
            q->reset = (int32_t *)malloc((size_t)q->ntok * 4);
            ok = q->qe && q->qr && q->qm && q->reset &&
                 fread(q->qe, 4, (size_t)q->ntok * q->dg, fp) == (size_t)q->ntok * q->dg &&
                 fread(q->qr, 4, (size_t)q->ntok * q->dr, fp) == (size_t)q->ntok * q->dr &&
                 fread(q->qm, 4, (size_t)q->ntok * q->nl * q->d, fp) == (size_t)q->ntok * q->nl * q->d &&
                 fread(q->reset, 4, (size_t)q->ntok, fp) == (size_t)q->ntok;
            q->have_params = 1;
        }
    }
    fclose(fp);
    if (!ok) qset_free(q);
    return ok;
}

/* per-fact generator (shared by the append writer and the query generator): the writer appends
 * exactly the keys the readers' memory queries were aimed at */
typedef struct {
    uint64_t s;
} lrng;
static uint64_t lr_next(lrng *r) {
    r->s ^= r->s << 13;
    r->s ^= r->s >> 7;
    r->s ^= r->s << 17;
    return r->s;
}
static double lr_gauss(lrng *r) {
    double u1 = (double)(lr_next(r) >> 11) / 9007199254740992.0, u2 = (double)(lr_next(r) >> 11) / 9007199254740992.0;
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
static void lr_unit(lrng *r, float *x, int32_t d) {
    double n = 0.0;
    int32_t j;
    for (j = 0; j < d; ++j) {
        x[j] = (float)lr_gauss(r);
        n += (double)x[j] * x[j];
    }
    n = sqrt(n);
    for (j = 0; j < d; ++j) x[j] = (float)(x[j] / n);
}
static void gen_fact(uint64_t seed, int64_t f, int32_t nk, int32_t nv, int32_t d, float *keys, float *vals) {
    lrng r;
    int64_t j;
    r.s = (seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(f + 1))) | 1u;
    lr_next(&r);
    for (j = 0; j < nk; ++j) lr_unit(&r, keys + j * d, d);
    for (j = 0; j < (int64_t)nv * d; ++j) vals[j] = (lr_next(&r) % 7 == 0) ? 0.0f : (float)(0.05 * lr_gauss(&r));
}

/* ------------------------------------------------------------------ readers */
typedef struct {
    int id;
    const skv_engine *e;
    const qset *qs;
    skv_params p;
    int32_t top_k, step_threads;
    int64_t start, ntok;
    int check_inv;            /* phase V invariants instead of hashes */
    const uint8_t *perm_dead; /* [n_facts] facts dead for the whole phase */
    pthread_barrier_t *bar;
    uint64_t *hash; /* [ntok] */
    int64_t *ns;    /* [ntok] step wall clock */
    int64_t fails, steps, fired, fired_app, routed_app, inv_fail;
    char err[160];
} reader;

static int64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static void *reader_run(void *arg) {
    reader *r = (reader *)arg;
    const qset *q = r->qs;
    skv_geom g;
    skv_session *s = skv_session_new(r->e);
    const int32_t nl = q->nl, d = q->d, k = r->p.k;
    float *delta = (float *)malloc((size_t)nl * d * 4);
    int64_t *rows = (int64_t *)malloc((size_t)nl * k * 8), t, routes[SKV_MAX_ROUTE];
    double *w = (double *)malloc((size_t)nl * k * 8), rs[SKV_MAX_ROUTE];
    int32_t *nf = (int32_t *)malloc((size_t)nl * 4);
    skv_geometry(r->e, &g);
    if (!s || !delta || !rows || !w || !nf || skv_session_set_top_k_entities(s, r->top_k) != SKV_OK) {
        ++r->fails;
        snprintf(r->err, sizeof(r->err), "reader %d: setup failed", r->id);
        if (r->bar) pthread_barrier_wait(r->bar);
        goto done;
    }
    if (r->bar) pthread_barrier_wait(r->bar);
    for (t = 0; t < r->ntok; ++t) {
        const int64_t i = (r->start + t) % q->ntok;
        int64_t t0, t1, nfa = 0, nea = 0;
        int32_t l, j, nr, rc;
        if (q->reset[i] == 1) skv_session_reset(s);
        if (q->reset[i] == 2) skv_session_reset_turn(s);
        t0 = mono_ns();
        rc = skv_step(r->e, s, &r->p, q->qe + i * q->dg, q->qr + i * q->dr, q->qm + i * (int64_t)nl * d, 0, nl, delta,
                      rows, w, nf, NULL, r->step_threads);
        t1 = mono_ns();
        if (r->ns) r->ns[t] = t1 - t0;
        ++r->steps;
        if (rc != SKV_OK) {
            ++r->fails;
            if (!r->err[0]) snprintf(r->err, sizeof(r->err), "reader %d token %ld: step %d", r->id, (long)t, rc);
            continue;
        }
        nr = skv_session_routes(s, routes, rs, SKV_MAX_ROUTE);
        for (l = 0; l < nl; ++l) {
            r->fired += nf[l];
            if (!r->check_inv)
                for (j = 0; j < nf[l]; ++j) r->fired_app += rows[(int64_t)l * k + j] / g.kpf >= g.n_facts;
        }
        if (r->check_inv) {
            skv_counts(r->e, &nfa, &nea, NULL);
            for (l = 0; l < nl; ++l)
                for (j = 0; j < nf[l]; ++j) {
                    const int64_t f = rows[(int64_t)l * k + j] / g.kpf;
                    if (f < 0 || f >= nfa || (f < g.n_facts && r->perm_dead[f])) {
                        ++r->inv_fail;
                        if (!r->err[0])
                            snprintf(r->err, sizeof(r->err), "reader %d token %ld: fired fact %ld (published %ld)",
                                     r->id, (long)t, (long)f, (long)nfa);
                    }
                    r->fired_app += f >= g.n_facts;
                }
            for (j = 0; j < nr && j < SKV_MAX_ROUTE; ++j) {
                if (routes[j] < 0 || routes[j] >= nea) ++r->inv_fail;
                r->routed_app += routes[j] >= g.n_ent;
            }
            for (j = 0; j < nl * d; ++j)
                if (!(delta[j] == delta[j]) || delta[j] > 1e30f || delta[j] < -1e30f) {
                    ++r->inv_fail;
                    break;
                }
        } else {
            uint64_t h = skv_xxh64(delta, (size_t)nl * d * 4, 1);
            h = h * 0x100000001B3ULL ^ skv_xxh64(nf, (size_t)nl * 4, 2);
            for (l = 0; l < nl; ++l) {
                h = h * 0x100000001B3ULL ^ skv_xxh64(rows + (int64_t)l * k, (size_t)nf[l] * 8, 3);
                h = h * 0x100000001B3ULL ^ skv_xxh64(w + (int64_t)l * k, (size_t)nf[l] * 8, 4);
            }
            h = h * 0x100000001B3ULL ^ skv_xxh64(routes, (size_t)(nr > 0 ? nr : 0) * 8, 5);
            h = h * 0x100000001B3ULL ^ skv_xxh64(rs, (size_t)(nr > 0 ? nr : 0) * 8, 6);
            r->hash[t] = h;
        }
    }
done:
    skv_session_free(s);
    free(delta);
    free(rows);
    free(w);
    free(nf);
    return NULL;
}

/* ------------------------------------------------------------------ writers */
typedef struct {
    skv_engine *e;
    int kind; /* 0 tombstone/restore churn, 1 appends */
    int *stop;
    uint64_t seed;
    const uint8_t *perm_dead;
    int64_t n_facts, n_ent, cap_f, cap_e;
    int32_t n_rel, nk, nv, d, dg;
    const float *akeys; /* [cap_e][dg] */
    int64_t ops, fails, app_f, app_e;
    char err[160];
} writer;

static void *writer_run(void *arg) {
    writer *w = (writer *)arg;
    lrng r;
    r.s = w->seed | 1u;
    if (w->kind == 0) {
        while (!__atomic_load_n(w->stop, __ATOMIC_ACQUIRE)) {
            int64_t nf = 0, nd = 0, f;
            int rc;
            skv_counts(w->e, &nf, NULL, &nd);
            f = (int64_t)(lr_next(&r) % (uint64_t)nf);
            if (f < w->n_facts && w->perm_dead[f]) continue;
            rc = (lr_next(&r) % 4 == 0) ? skv_tombstone_fact(w->e, f) : skv_restore_fact(w->e, f);
            if (rc != SKV_OK || skv_is_dead(w->e, f) < 0) {
                ++w->fails;
                if (!w->err[0]) snprintf(w->err, sizeof(w->err), "tombstone writer: fact %ld rc %d", (long)f, rc);
            }
            ++w->ops;
        }
    } else {
        float *keys = (float *)malloc((size_t)w->nk * w->d * 4), *vals = (float *)malloc((size_t)w->nv * w->d * 4);
        struct timespec nap = {0, 40000};
        int64_t j, f;
        for (j = 0; j < w->cap_e && !__atomic_load_n(w->stop, __ATOMIC_ACQUIRE); ++j) {
            const int64_t id = skv_append_entity(w->e, w->akeys + j * w->dg);
            if (id != w->n_ent + j) {
                ++w->fails;
                if (!w->err[0]) snprintf(w->err, sizeof(w->err), "append entity %ld -> %ld", (long)j, (long)id);
            } else {
                ++w->app_e;
            }
            ++w->ops;
            nanosleep(&nap, NULL);
        }
        for (f = 0; f < w->cap_f && !__atomic_load_n(w->stop, __ATOMIC_ACQUIRE); ++f) {
            const int64_t ent = (w->app_e > 0 && f % 3 == 0) ? w->n_ent + f % w->app_e : (f * 13) % w->n_ent;
            int64_t id, fe = -1;
            int32_t fr = -1;
            gen_fact(w->seed, f, w->nk, w->nv, w->d, keys, vals);
            id = skv_append_fact(w->e, ent, (int32_t)(f % w->n_rel), keys, vals);
            if (id != w->n_facts + f || skv_fact_info(w->e, id, &fe, &fr) != SKV_OK || fe != ent) {
                ++w->fails;
                if (!w->err[0]) snprintf(w->err, sizeof(w->err), "append fact %ld -> %ld", (long)f, (long)id);
            } else {
                ++w->app_f;
            }
            ++w->ops;
            nanosleep(&nap, NULL);
        }
        free(keys);
        free(vals);
    }
    return NULL;
}

/* ------------------------------------------------------------------ phases */
typedef struct {
    double wall_s, tok_per_s, p50_us, p90_us, p99_us, max_us;
    int64_t steps, mismatches, fails, inv_fail, fired, fired_app, routed_app;
} phase_stats;

static int cmp_i64(const void *a, const void *b) {
    const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static void setup_readers(reader *rd, int n, const skv_engine *e, const qset *q, const skv_params *pv, int npv,
                          int64_t ntok, int step_threads) {
    int j;
    for (j = 0; j < n; ++j) {
        memset(&rd[j], 0, sizeof(reader));
        rd[j].id = j;
        rd[j].e = e;
        rd[j].qs = q;
        rd[j].p = pv[j % npv];
        rd[j].top_k = 1 + j % 3;
        rd[j].step_threads = step_threads;
        rd[j].start = (int64_t)j * 7919 % q->ntok;
        rd[j].ntok = ntok;
        rd[j].hash = (uint64_t *)calloc((size_t)ntok, 8);
        rd[j].ns = (int64_t *)calloc((size_t)ntok, 8);
    }
}

static void free_readers(reader *rd, int n) {
    int j;
    for (j = 0; j < n; ++j) {
        free(rd[j].hash);
        free(rd[j].ns);
    }
}

/* sequential reference (one session at a time), then all sessions concurrently; compare hashes */
static phase_stats run_exact_phase(const skv_engine *e, const qset *q, const skv_params *pv, int npv, int n,
                                   int64_t ntok, int step_threads, const char *name) {
    reader *ref = (reader *)calloc((size_t)n, sizeof(reader)), *rd = (reader *)calloc((size_t)n, sizeof(reader));
    pthread_t *th = (pthread_t *)calloc((size_t)n, sizeof(pthread_t));
    pthread_barrier_t bar;
    phase_stats ps;
    int64_t *all, t0, i, m = 0;
    int j;
    memset(&ps, 0, sizeof(ps));
    setup_readers(ref, n, e, q, pv, npv, ntok, step_threads);
    setup_readers(rd, n, e, q, pv, npv, ntok, step_threads);
    for (j = 0; j < n; ++j) reader_run(&ref[j]);
    pthread_barrier_init(&bar, NULL, (unsigned)n + 1);
    for (j = 0; j < n; ++j) {
        rd[j].bar = &bar;
        pthread_create(&th[j], NULL, reader_run, &rd[j]);
    }
    pthread_barrier_wait(&bar);
    t0 = mono_ns();
    for (j = 0; j < n; ++j) pthread_join(th[j], NULL);
    ps.wall_s = (double)(mono_ns() - t0) * 1e-9;
    pthread_barrier_destroy(&bar);
    all = (int64_t *)malloc((size_t)n * ntok * 8);
    for (j = 0; j < n; ++j) {
        for (i = 0; i < ntok; ++i) {
            if (rd[j].hash[i] != ref[j].hash[i]) ++ps.mismatches;
            all[m++] = rd[j].ns[i];
        }
        ps.fails += rd[j].fails + ref[j].fails;
        ps.steps += rd[j].steps;
        ps.fired += rd[j].fired;
        ps.fired_app += rd[j].fired_app;
        if (rd[j].err[0]) fprintf(stderr, "  %s: %s\n", name, rd[j].err);
        if (ref[j].err[0]) fprintf(stderr, "  %s (reference): %s\n", name, ref[j].err);
    }
    qsort(all, (size_t)m, 8, cmp_i64);
    ps.p50_us = all[m / 2] * 1e-3;
    ps.p90_us = all[(m * 9) / 10] * 1e-3;
    ps.p99_us = all[(m * 99) / 100] * 1e-3;
    ps.max_us = all[m - 1] * 1e-3;
    ps.tok_per_s = (double)ps.steps / ps.wall_s;
    printf("  %-34s %2d sessions x %ld tokens, %d thr/step: %8.0f tok/s, step p50 %7.1f us p99 %7.1f us, "
           "fired %ld (appended %ld), mismatches %ld, failures %ld\n",
           name, n, (long)ntok, step_threads, ps.tok_per_s, ps.p50_us, ps.p99_us, (long)ps.fired, (long)ps.fired_app,
           (long)ps.mismatches, (long)ps.fails);
    free(all);
    free_readers(ref, n);
    free_readers(rd, n);
    free(ref);
    free(rd);
    free(th);
    return ps;
}

static phase_stats run_volatile_phase(skv_engine *e, const qset *q, const skv_params *pv, int npv, int n,
                                      int64_t ntok, int step_threads, writer *wr, int nw, const uint8_t *perm_dead) {
    reader *rd = (reader *)calloc((size_t)n, sizeof(reader));
    pthread_t *th = (pthread_t *)calloc((size_t)n + (size_t)nw, sizeof(pthread_t));
    pthread_barrier_t bar;
    phase_stats ps;
    int stop = 0, j;
    int64_t t0;
    memset(&ps, 0, sizeof(ps));
    setup_readers(rd, n, e, q, pv, npv, ntok, step_threads);
    pthread_barrier_init(&bar, NULL, (unsigned)n + 1);
    for (j = 0; j < nw; ++j) {
        wr[j].stop = &stop;
        pthread_create(&th[n + j], NULL, writer_run, &wr[j]);
    }
    for (j = 0; j < n; ++j) {
        rd[j].bar = &bar;
        rd[j].check_inv = 1;
        rd[j].perm_dead = perm_dead;
        pthread_create(&th[j], NULL, reader_run, &rd[j]);
    }
    pthread_barrier_wait(&bar);
    t0 = mono_ns();
    for (j = 0; j < n; ++j) pthread_join(th[j], NULL);
    ps.wall_s = (double)(mono_ns() - t0) * 1e-9;
    __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
    for (j = 0; j < nw; ++j) pthread_join(th[n + j], NULL);
    pthread_barrier_destroy(&bar);
    for (j = 0; j < n; ++j) {
        ps.fails += rd[j].fails;
        ps.inv_fail += rd[j].inv_fail;
        ps.steps += rd[j].steps;
        ps.fired += rd[j].fired;
        ps.fired_app += rd[j].fired_app;
        ps.routed_app += rd[j].routed_app;
        if (rd[j].err[0]) fprintf(stderr, "  volatile: %s\n", rd[j].err);
    }
    for (j = 0; j < nw; ++j) {
        ps.fails += wr[j].fails;
        if (wr[j].err[0]) fprintf(stderr, "  volatile: %s\n", wr[j].err);
    }
    ps.tok_per_s = (double)ps.steps / ps.wall_s;
    printf("  %-34s %2d sessions x %ld tokens + %d writers: %8.0f tok/s, fired %ld (appended facts %ld), "
           "routes to appended entities %ld, writer ops %ld/%ld (appended %ld facts, %ld entities), "
           "invariant failures %ld, failures %ld\n",
           "phase V (volatile)", n, (long)ntok, nw, ps.tok_per_s, (long)ps.fired, (long)ps.fired_app,
           (long)ps.routed_app, (long)wr[0].ops, (long)(nw > 1 ? wr[1].ops : 0), (long)(nw > 1 ? wr[1].app_f : 0),
           (long)(nw > 1 ? wr[1].app_e : 0), (long)ps.inv_fail, (long)ps.fails);
    free_readers(rd, n);
    free(rd);
    free(th);
    return ps;
}

/* ------------------------------------------------------------------ main */

/* ------------------------------------------------------------------ phase L (live compaction swap)
 * N readers (own session, one skv_live slot each) step through tokens on the engine published by an
 * skv_live handle. One writer builds generation g+1 from generation g: a private engine of g's shard,
 * a random tombstone batch (sometimes whole entities), skv_compact (verify + row compare) to a new
 * shard, skv_open(verify), skv_live_swap. Readers that see a new generation rebind their session
 * through the composed entity maps. Per token: step OK, outputs finite, every fired fact exists in
 * that generation and was not tombstoned before it (original ids), routes in range. Every other
 * conversation (reset to reset) that ran entirely on one generation is replayed single-threaded in a
 * fresh session on that generation (while pinned) and must give the same per-token hashes. */
typedef struct {
    int max_gens;
    int64_t *n_ent, *n_fact; /* [gens + 1] */
    int64_t **emap;          /* [gens] generation g -> g + 1 entity map */
    int64_t **orig_fact;     /* [gens + 1] original fact id of every fact of a generation */
    int32_t *killed_at;      /* [F0] generation in which a fact disappeared (INT32_MAX: alive), atomic */
    char (*paths)[512];      /* [gens + 1] */
    int done;                /* writer finished (atomic) */
    int64_t gens_done, removed_facts, removed_ent, swap_ns_max, build_ns_total, fails;
    char err[200];
} lgen;

#define LCONV 64
typedef struct {
    int id;
    skv_live *lv;
    lgen *G;
    const qset *qs;
    skv_params p;
    int32_t top_k, carry, allow_mode, step_threads;
    int64_t start, min_tokens;
    pthread_barrier_t *bar;
    int64_t steps, fails, inv_fail, rebinds, fired, conv_verified, tok_verified, mismatches, conv_skipped, gens_seen;
    int64_t conv_sampled_out;
    int64_t *ns;
    int64_t ns_cap;
    char err[200];
} lreader;

static uint64_t out_hash(const float *delta, const int32_t *nf, const int64_t *rows, const double *w, const int64_t *routes,
                         const double *rs, int32_t nr, int32_t nl, int32_t d, int32_t k) {
    uint64_t h = skv_xxh64(delta, (size_t)nl * d * 4, 1);
    int32_t l;
    h = h * 0x100000001B3ULL ^ skv_xxh64(nf, (size_t)nl * 4, 2);
    for (l = 0; l < nl; ++l) {
        h = h * 0x100000001B3ULL ^ skv_xxh64(rows + (int64_t)l * k, (size_t)nf[l] * 8, 3);
        h = h * 0x100000001B3ULL ^ skv_xxh64(w + (int64_t)l * k, (size_t)nf[l] * 8, 4);
    }
    h = h * 0x100000001B3ULL ^ skv_xxh64(routes, (size_t)(nr > 0 ? nr : 0) * 8, 5);
    h = h * 0x100000001B3ULL ^ skv_xxh64(rs, (size_t)(nr > 0 ? nr : 0) * 8, 6);
    return h;
}

/* allowed set of a reader in generation-0 ids: every entity with e % 3 != 1 */
static int lr_install_allow(skv_session *s, int32_t mode, const int64_t *map0, int64_t n0, int64_t *buf) {
    int64_t e, m = 0;
    if (mode == SKV_ALLOW_ALL) return SKV_OK;
    for (e = 0; e < n0; ++e)
        if (e % 3 != 1 && map0[e] >= 0) buf[m++] = map0[e];
    return skv_session_allow(s, buf, m, mode);
}

static void *lreader_run(void *arg) {
    lreader *r = (lreader *)arg;
    const qset *q = r->qs;
    lgen *G = r->G;
    const int32_t nl = q->nl, d = q->d, k = r->p.k;
    const int64_t n0 = G->n_ent[0];
    float *delta = (float *)malloc((size_t)nl * d * 4);
    int64_t *rows = (int64_t *)malloc((size_t)nl * k * 8), routes[SKV_MAX_ROUTE], t, my_gen = -1, gen = -1;
    double *w = (double *)malloc((size_t)nl * k * 8), rs[SKV_MAX_ROUTE];
    int32_t *nf = (int32_t *)malloc((size_t)nl * 4);
    int64_t *map0 = (int64_t *)malloc((size_t)n0 * 8), *cmap = (int64_t *)malloc((size_t)n0 * 8);
    int64_t *abuf = (int64_t *)malloc((size_t)n0 * 8), *conv_allow = (int64_t *)malloc((size_t)n0 * 8);
    int64_t conv_tok[LCONV], conv_n = 0, conv_gen = -1, conv_count = 0, conv_nallow = -1, e;
    int32_t conv_code[LCONV];
    uint8_t conv_noent[LCONV];
    uint64_t conv_hash[LCONV];
    int conv_dirty = 1;
    skv_session *s = NULL;
    skv_engine *eng;
    const int32_t slot = skv_live_slot(r->lv);
    for (e = 0; e < n0; ++e) map0[e] = e;
    if (slot < 0 || !delta || !rows || !w || !nf || !map0 || !cmap || !abuf || !conv_allow) {
        ++r->fails;
        snprintf(r->err, sizeof(r->err), "reader %d: setup failed (slot %d)", r->id, slot);
        if (r->bar) pthread_barrier_wait(r->bar);
        goto done;
    }
    if (r->bar) pthread_barrier_wait(r->bar);
    for (t = 0; t < r->min_tokens || !__atomic_load_n(&G->done, __ATOMIC_ACQUIRE); ++t) {
        const int64_t i = (r->start + t) % q->ntok;
        const int newconv = t == 0 || q->reset[i] == 1;
        const int noent = r->carry && t % 9 == 4;
        int32_t code = 0, l, j, nr, rc;
        int64_t t0, t1;
        eng = skv_live_acquire(r->lv, slot, &gen);
        if (!eng) {
            ++r->fails;
            break;
        }
        if (!s) {
            s = skv_session_new(eng);
            if (!s || skv_session_set_top_k_entities(s, r->top_k) != SKV_OK) {
                ++r->fails;
                skv_live_release(r->lv, slot);
                break;
            }
            my_gen = gen;
            for (e = 0; e < n0; ++e) map0[e] = e;
            { /* the session may start on a later generation: map the allowed set from gen 0 */
                int64_t g2;
                for (g2 = 0; g2 < gen; ++g2)
                    for (e = 0; e < n0; ++e) map0[e] = map0[e] >= 0 ? G->emap[g2][map0[e]] : -1;
            }
            r->gens_seen = 1;
        } else if (gen != my_gen) { /* a new generation: rebind through the composed entity maps */
            int64_t g2;
            const int64_t nm = G->n_ent[my_gen];
            for (e = 0; e < nm; ++e) cmap[e] = e;
            for (g2 = my_gen; g2 < gen; ++g2) {
                for (e = 0; e < nm; ++e) cmap[e] = cmap[e] >= 0 ? G->emap[g2][cmap[e]] : -1;
                for (e = 0; e < n0; ++e) map0[e] = map0[e] >= 0 ? G->emap[g2][map0[e]] : -1;
            }
            rc = skv_session_rebind(s, eng, cmap, nm);
            if (rc != SKV_OK) {
                ++r->fails;
                if (!r->err[0]) snprintf(r->err, sizeof(r->err), "reader %d: rebind %ld -> %ld: %d", r->id, (long)my_gen, (long)gen, rc);
            }
            ++r->rebinds;
            ++r->gens_seen;
            my_gen = gen;
            conv_dirty = 1;
        }
        if (newconv) {
            /* replay the finished conversation (every other one) if it ran on this generation only */
            if (conv_n > 0 && !conv_dirty && conv_gen == gen && conv_count % 2 == 1) {
                ++r->conv_sampled_out;
            } else if (conv_n > 0 && !conv_dirty && conv_gen == gen) {
                skv_session *rsn = skv_session_new(eng);
                int64_t m;
                int32_t nr2;
                if (!rsn || skv_session_set_top_k_entities(rsn, r->top_k) != SKV_OK ||
                    (conv_nallow >= 0 && skv_session_allow(rsn, conv_allow, conv_nallow, r->allow_mode) != SKV_OK)) {
                    ++r->fails;
                } else {
                    for (m = 0; m < conv_n; ++m) {
                        const int64_t ti = conv_tok[m];
                        if (conv_code[m] == 2) skv_session_reset_turn(rsn);
                        if (conv_code[m] == 3) skv_session_begin_turn(rsn, 1);
                        rc = skv_step(eng, rsn, &r->p, conv_noent[m] ? NULL : q->qe + ti * q->dg, q->qr + ti * q->dr,
                                      q->qm + ti * (int64_t)nl * d, 0, nl, delta, rows, w, nf, NULL, 1);
                        nr2 = skv_session_routes(rsn, routes, rs, SKV_MAX_ROUTE);
                        if (rc != SKV_OK || out_hash(delta, nf, rows, w, routes, rs, nr2, nl, d, k) != conv_hash[m]) {
                            ++r->mismatches;
                            if (!r->err[0])
                                snprintf(r->err, sizeof(r->err), "reader %d: replay mismatch gen %ld conv token %ld", r->id,
                                         (long)gen, (long)m);
                        }
                        ++r->tok_verified;
                    }
                    ++r->conv_verified;
                }
                skv_session_free(rsn);
            } else if (conv_n > 0) {
                ++r->conv_skipped;
            }
            ++conv_count;
            conv_n = 0;
            conv_gen = gen;
            conv_dirty = 0;
            skv_session_reset(s); /* a full reset drops the allowed set: install it again */
            if (lr_install_allow(s, r->allow_mode, map0, n0, abuf) != SKV_OK) ++r->fails;
            conv_nallow = skv_session_allowed(s, conv_allow, n0);
        } else if (q->reset[i] == 2) {
            code = r->carry ? 3 : 2;
            if (code == 3)
                skv_session_begin_turn(s, 1);
            else
                skv_session_reset_turn(s);
        }
        t0 = mono_ns();
        rc = skv_step(eng, s, &r->p, noent ? NULL : q->qe + i * q->dg, q->qr + i * q->dr, q->qm + i * (int64_t)nl * d, 0,
                      nl, delta, rows, w, nf, NULL, r->step_threads);
        t1 = mono_ns();
        if (r->ns && r->steps < r->ns_cap) r->ns[r->steps] = t1 - t0;
        ++r->steps;
        if (rc != SKV_OK) {
            ++r->fails;
            if (!r->err[0]) snprintf(r->err, sizeof(r->err), "reader %d token %ld: step %d", r->id, (long)t, rc);
            skv_live_release(r->lv, slot);
            conv_dirty = 1;
            continue;
        }
        nr = skv_session_routes(s, routes, rs, SKV_MAX_ROUTE);
        { /* invariants in generation gen */
            const int64_t nfg = G->n_fact[gen], neg = G->n_ent[gen];
            for (l = 0; l < nl; ++l)
                for (j = 0; j < nf[l]; ++j) {
                    const int64_t f = rows[(int64_t)l * k + j] / 4;
                    ++r->fired;
                    if (f < 0 || f >= nfg || __atomic_load_n(&G->killed_at[G->orig_fact[gen][f]], __ATOMIC_RELAXED) <= gen) {
                        ++r->inv_fail;
                        if (!r->err[0])
                            snprintf(r->err, sizeof(r->err), "reader %d gen %ld: fired fact %ld not live", r->id, (long)gen, (long)f);
                    }
                }
            for (j = 0; j < nr; ++j)
                if (routes[j] < 0 || routes[j] >= neg) ++r->inv_fail;
            for (j = 0; j < nl * d; ++j)
                if (!(delta[j] == delta[j]) || delta[j] > 1e30f || delta[j] < -1e30f) {
                    ++r->inv_fail;
                    break;
                }
        }
        if (conv_n < LCONV) {
            conv_tok[conv_n] = i;
            conv_code[conv_n] = code;
            conv_noent[conv_n] = (uint8_t)noent;
            conv_hash[conv_n] = out_hash(delta, nf, rows, w, routes, rs, nr, nl, d, k);
            ++conv_n;
        } else {
            conv_dirty = 1;
        }
        skv_live_release(r->lv, slot);
    }
done:
    skv_session_free(s);
    if (slot >= 0) skv_live_unslot(r->lv, slot);
    free(delta);
    free(rows);
    free(w);
    free(nf);
    free(map0);
    free(cmap);
    free(abuf);
    free(conv_allow);
    return NULL;
}

typedef struct {
    skv_live *lv;
    lgen *G;
    uint64_t seed;
    int cthreads; /* compaction / verify threads */
} lwriter;

static void *lwriter_run(void *arg) {
    lwriter *wr = (lwriter *)arg;
    lgen *G = wr->G;
    lrng r;
    int64_t g, f, F0 = G->n_fact[0];
    int64_t *cur = (int64_t *)malloc((size_t)F0 * 8); /* original fact -> id in the current generation (-1) */
    int64_t *fmap = (int64_t *)malloc((size_t)F0 * 8);
    struct timespec nap = {0, 15000000};
    r.s = wr->seed | 1u;
    for (f = 0; f < F0; ++f) cur[f] = f;
    for (g = 0; g < G->max_gens; ++g) {
        skv_open_opts oo;
        skv_compact_opts co;
        skv_compact_info inf;
        skv_engine *pe, *ne;
        int err = 0, rc;
        int64_t nf_g = G->n_fact[g], ng = 0, t0 = mono_ns(), t1, gen = -1, nkill = 0;
        nanosleep(&nap, NULL); /* let the readers run on generation g */
        memset(&oo, 0, sizeof(oo));
        oo.nthreads = wr->cthreads;
        pe = skv_open(G->paths[g], &oo, NULL, &err); /* a private engine of generation g */
        if (!pe) {
            ++G->fails;
            snprintf(G->err, sizeof(G->err), "writer: open gen %ld: %d", (long)g, err);
            break;
        }
        /* the batch: ~2.5 % of the live facts; every third generation also every fact of 4 entities */
        for (f = 0; f < nf_g; ++f)
            if (lr_next(&r) % 1000 < 25 && nkill < nf_g - 1) {
                skv_tombstone_fact(pe, f);
                ++nkill;
            }
        if (g % 3 == 1) {
            int q;
            for (q = 0; q < 4; ++q) {
                skv_geom gg;
                int64_t en, ent;
                int32_t rel;
                skv_geometry(pe, &gg);
                en = (int64_t)(lr_next(&r) % (uint64_t)gg.n_ent);
                for (f = 0; f < nf_g; ++f)
                    if (skv_fact_info(pe, f, &ent, &rel) == SKV_OK && ent == en && !skv_is_dead(pe, f) && nkill < nf_g - 1) {
                        skv_tombstone_fact(pe, f);
                        ++nkill;
                    }
            }
        }
        memset(&co, 0, sizeof(co));
        co.verify_dst = 1;
        co.compare_rows = 1;
        co.nthreads = wr->cthreads;
        rc = skv_compact(pe, G->paths[g + 1], &co, &inf, fmap, G->emap[g]);
        skv_free(pe);
        if (rc != SKV_OK || inf.row_mismatches != 0 || inf.removed_facts != nkill) {
            ++G->fails;
            snprintf(G->err, sizeof(G->err), "writer: compact gen %ld: %d (mismatches %ld, removed %ld of %ld)", (long)g, rc,
                     (long)inf.row_mismatches, (long)inf.removed_facts, (long)nkill);
            break;
        }
        oo.verify = 1;
        ne = skv_open(G->paths[g + 1], &oo, NULL, &err);
        if (!ne) {
            ++G->fails;
            snprintf(G->err, sizeof(G->err), "writer: open gen %ld: %d", (long)(g + 1), err);
            break;
        }
        /* publish generation g + 1's maps before the swap */
        G->n_fact[g + 1] = inf.dst_facts;
        G->n_ent[g + 1] = inf.dst_ent;
        G->orig_fact[g + 1] = (int64_t *)malloc((size_t)(inf.dst_facts > 0 ? inf.dst_facts : 1) * 8);
        for (f = 0; f < F0; ++f) {
            if (cur[f] < 0) continue;
            if (fmap[cur[f]] < 0) {
                __atomic_store_n(&G->killed_at[f], (int32_t)(g + 1), __ATOMIC_RELAXED);
                cur[f] = -1;
            } else {
                cur[f] = fmap[cur[f]];
                G->orig_fact[g + 1][cur[f]] = f;
                ++ng;
            }
        }
        if (ng != inf.dst_facts) {
            ++G->fails;
            snprintf(G->err, sizeof(G->err), "writer: gen %ld: %ld facts mapped, %ld in the shard", (long)(g + 1), (long)ng,
                     (long)inf.dst_facts);
        }
        G->removed_facts += inf.removed_facts;
        G->removed_ent += inf.removed_ent;
        t1 = mono_ns();
        G->build_ns_total += t1 - t0;
        rc = skv_live_swap(wr->lv, ne, &gen); /* waits for the readers pinning generation g, frees it */
        if (mono_ns() - t1 > G->swap_ns_max) G->swap_ns_max = mono_ns() - t1;
        if (rc != SKV_OK || gen != g + 1) {
            ++G->fails;
            snprintf(G->err, sizeof(G->err), "writer: swap to gen %ld: %d (gen %ld)", (long)(g + 1), rc, (long)gen);
            break;
        }
        if (g > 0) unlink(G->paths[g]); /* never the phase's input shard */
        G->gens_done = g + 1;
    }
    __atomic_store_n(&G->done, 1, __ATOMIC_RELEASE);
    free(cur);
    free(fmap);
    return NULL;
}

typedef struct {
    double wall_s, tok_per_s, p50_us, p99_us;
    int64_t gens, steps, fails, inv_fail, mismatches, rebinds, fired, conv_verified, tok_verified, conv_skipped;
    int64_t facts0, facts_final, ent0, ent_final, removed_facts, removed_ent;
    double build_ms_avg, swap_ms_max;
} lstats;

static lstats run_live_phase(const char *shard0, const qset *q, const skv_params *pv, int npv, int n, int64_t ntok,
                             int step_threads, int gens, uint64_t seed, int cthreads, const char *tmpd) {
    lstats ls;
    lgen G;
    lreader *rd = (lreader *)calloc((size_t)n, sizeof(lreader));
    pthread_t *th = (pthread_t *)calloc((size_t)n + 1, sizeof(pthread_t));
    pthread_barrier_t bar;
    skv_open_opts oo;
    skv_engine *e0;
    skv_live *lv;
    skv_geom g0;
    lwriter wr;
    int err = 0, j, i;
    int64_t t0, f, *all, m = 0;
    memset(&ls, 0, sizeof(ls));
    memset(&G, 0, sizeof(G));
    memset(&oo, 0, sizeof(oo));
    oo.verify = 1;
    oo.nthreads = cthreads;
    G.max_gens = gens;
    G.paths = (char (*)[512])calloc((size_t)gens + 1, 512);
    snprintf(G.paths[0], 512, "%s", shard0);
    for (i = 1; i <= gens; ++i) snprintf(G.paths[i], 512, "%s/skv_live_%d_gen%d.shard", tmpd, (int)getpid(), i);
    e0 = skv_open(G.paths[0], &oo, NULL, &err);
    if (!e0) {
        ++ls.fails;
        fprintf(stderr, "  phase L: open %s: %d\n", shard0, err);
        free(rd);
        free(th);
        free(G.paths);
        return ls;
    }
    skv_geometry(e0, &g0);
    G.n_ent = (int64_t *)calloc((size_t)gens + 1, 8);
    G.n_fact = (int64_t *)calloc((size_t)gens + 1, 8);
    G.emap = (int64_t **)calloc((size_t)gens + 1, sizeof(int64_t *));
    G.orig_fact = (int64_t **)calloc((size_t)gens + 1, sizeof(int64_t *));
    G.killed_at = (int32_t *)malloc((size_t)g0.n_facts * 4);
    G.n_ent[0] = g0.n_ent;
    G.n_fact[0] = g0.n_facts;
    G.orig_fact[0] = (int64_t *)malloc((size_t)g0.n_facts * 8);
    for (f = 0; f < g0.n_facts; ++f) {
        G.orig_fact[0][f] = f;
        G.killed_at[f] = INT32_MAX;
    }
    for (i = 0; i < gens; ++i) G.emap[i] = (int64_t *)malloc((size_t)g0.n_ent * 8); /* entity counts only shrink */
    lv = skv_live_new(e0, n + 1, &err);
    if (!lv) {
        ++ls.fails;
        skv_free(e0);
        return ls;
    }
    pthread_barrier_init(&bar, NULL, (unsigned)n + 1);
    for (j = 0; j < n; ++j) {
        lreader *r = &rd[j];
        r->id = j;
        r->lv = lv;
        r->G = &G;
        r->qs = q;
        r->p = pv[j % npv];
        r->top_k = 1 + j % 3;
        r->carry = j % 2;
        r->allow_mode = (j % 4 == 3) ? ((j % 8 == 3) ? SKV_ALLOW_FILTER : SKV_ALLOW_ONLY) : SKV_ALLOW_ALL;
        if (j % 4 == 1) r->p.ent_margin = 0.05f;
        if (j % 4 == 2 && r->p.rel_mode == SKV_REL_ARGMAX) {
            r->p.veto_flags = SKV_VETO_DECOY | SKV_VETO_MONDRIAN | ((j % 8 == 6) ? SKV_VETO_SHADOW : 0);
            r->p.dec_margin = 0.05f;
        }
        r->step_threads = step_threads;
        r->start = (int64_t)j * 7919 % q->ntok;
        r->min_tokens = ntok;
        r->ns_cap = 4 * ntok;
        r->ns = (int64_t *)calloc((size_t)r->ns_cap, 8);
        r->bar = &bar;
        pthread_create(&th[j], NULL, lreader_run, r);
    }
    wr.lv = lv;
    wr.G = &G;
    wr.seed = seed * 31 + 7;
    wr.cthreads = cthreads;
    pthread_barrier_wait(&bar);
    t0 = mono_ns();
    pthread_create(&th[n], NULL, lwriter_run, &wr);
    pthread_join(th[n], NULL);
    for (j = 0; j < n; ++j) pthread_join(th[j], NULL);
    ls.wall_s = (double)(mono_ns() - t0) * 1e-9;
    pthread_barrier_destroy(&bar);
    all = (int64_t *)malloc((size_t)n * (4 * ntok + 1) * 8);
    for (j = 0; j < n; ++j) {
        lreader *r = &rd[j];
        int64_t z;
        ls.steps += r->steps;
        ls.fails += r->fails;
        ls.inv_fail += r->inv_fail;
        ls.mismatches += r->mismatches;
        ls.rebinds += r->rebinds;
        ls.fired += r->fired;
        ls.conv_verified += r->conv_verified;
        ls.tok_verified += r->tok_verified;
        ls.conv_skipped += r->conv_skipped;
        for (z = 0; z < r->steps && z < r->ns_cap; ++z) all[m++] = r->ns[z];
        if (r->err[0]) fprintf(stderr, "  phase L: %s\n", r->err);
        free(r->ns);
    }
    if (G.err[0]) fprintf(stderr, "  phase L: %s\n", G.err);
    ls.fails += G.fails;
    ls.gens = G.gens_done;
    if (skv_live_gen(lv) != G.gens_done) ++ls.fails;
    if (m > 0) {
        qsort(all, (size_t)m, 8, cmp_i64);
        ls.p50_us = all[m / 2] * 1e-3;
        ls.p99_us = all[(m * 99) / 100] * 1e-3;
    }
    free(all);
    ls.tok_per_s = (double)ls.steps / ls.wall_s;
    ls.facts0 = G.n_fact[0];
    ls.ent0 = G.n_ent[0];
    ls.facts_final = G.n_fact[G.gens_done];
    ls.ent_final = G.n_ent[G.gens_done];
    ls.removed_facts = G.removed_facts;
    ls.removed_ent = G.removed_ent;
    ls.build_ms_avg = G.gens_done > 0 ? (double)G.build_ns_total * 1e-6 / (double)G.gens_done : 0.0;
    ls.swap_ms_max = (double)G.swap_ns_max * 1e-6;
    { /* the final generation is intact */
        int32_t sl = skv_live_slot(lv);
        skv_engine *fe = skv_live_acquire(lv, sl, NULL);
        if (!fe || skv_verify(fe, cthreads) != SKV_OK) ++ls.fails;
        skv_live_release(lv, sl);
        skv_live_unslot(lv, sl);
    }
    skv_live_free(lv);
    if (G.gens_done > 0) unlink(G.paths[G.gens_done]);
    printf("  %-34s %2d sessions + 1 compaction writer: %ld generations swapped, %ld tokens, %8.0f tok/s, step p50 %.1f us "
           "p99 %.1f us, rebinds %ld, replay-verified %ld tokens / %ld conversations (%ld crossed a swap), mismatches %ld, "
           "invariant failures %ld, failures %ld; facts %ld -> %ld, entities %ld -> %ld, build %.1f ms/gen, swap wait max %.1f ms\n",
           "phase L (live compaction swap)", n, (long)ls.gens, (long)ls.steps, ls.tok_per_s, ls.p50_us, ls.p99_us,
           (long)ls.rebinds, (long)ls.tok_verified, (long)ls.conv_verified, (long)ls.conv_skipped, (long)ls.mismatches,
           (long)ls.inv_fail, (long)ls.fails, (long)ls.facts0, (long)ls.facts_final, (long)ls.ent0, (long)ls.ent_final,
           ls.build_ms_avg, ls.swap_ms_max);
    for (i = 0; i <= gens; ++i) {
        free(G.emap[i]);
        free(G.orig_fact[i]);
    }
    free(G.emap);
    free(G.orig_fact);
    free(G.n_ent);
    free(G.n_fact);
    free(G.killed_at);
    free(G.paths);
    free(rd);
    free(th);
    return ls;
}

/* ------------------------------------------------------------------ main */
static void params_variants(const qset *q, skv_params *pv, int *npv) {
    int i;
    if (q->have_params) { /* the bank's operating point, latest and running routing */
        pv[0] = q->p;
        pv[1] = q->p;
        pv[1].route_latest = !q->p.route_latest;
        *npv = 2;
        return;
    }
    for (i = 0; i < 4; ++i) {
        skv_params_init(&pv[i]);
        pv[i].tau = 0.25f;
        pv[i].tau_e = 0.55f;
        pv[i].tau_r = 0.3f;
        pv[i].tau_ood = 0.35f;
        pv[i].res_m = 3;
    }
    pv[0].route_latest = 1; /* TOPK latest, SIC, ARGMAX */
    pv[1].route_latest = 0; /* TOPK running, TOPK_TAU, INSTANT */
    pv[1].mode = SKV_TOPK_TAU;
    pv[1].rel_mode = SKV_REL_INSTANT;
    pv[2].route = SKV_ROUTE_THRESH; /* THRESH, SIC, relations off */
    pv[2].rel_mode = SKV_REL_OFF;
    pv[3].nprobe1 = 2; /* TOPK latest, partial IVF probing, coarse gate */
    pv[3].nprobe2 = 6;
    pv[3].tau_c1 = 0.1f;
    *npv = 4;
}

int main(int argc, char **argv) {
    const char *shard = NULL, *qpath = NULL, *json = NULL;
    int sessions = 16, step_threads = 1, do_volatile = 1, i, npv = 0, rc = 0, live_gens = -1;
    int64_t ntok = 400, app_f = -1, app_e = -1, f;
    uint64_t seed = 3131;
    char path[512] = "", lpath[512] = "";
    skv_engine *e;
    skv_geom g;
    skv_open_opts oo;
    skv_info info;
    skv_params pv[4];
    qset q;
    world w;
    float *akeys = NULL;
    uint8_t *perm_dead;
    phase_stats s1, sv, s3;
    lstats sl;
    int err = 0, built = 0;
    int64_t t_start = mono_ns();
    for (i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--shard") && i + 1 < argc) shard = argv[++i];
        else if (!strcmp(argv[i], "--queries") && i + 1 < argc) qpath = argv[++i];
        else if (!strcmp(argv[i], "--sessions") && i + 1 < argc) sessions = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--step-threads") && i + 1 < argc) step_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) ntok = atol(argv[++i]);
        else if (!strcmp(argv[i], "--append-facts") && i + 1 < argc) app_f = atol(argv[++i]);
        else if (!strcmp(argv[i], "--append-ents") && i + 1 < argc) app_e = atol(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint64_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
        else if (!strcmp(argv[i], "--no-volatile")) do_volatile = 0;
        else if (!strcmp(argv[i], "--live-gens") && i + 1 < argc) live_gens = atoi(argv[++i]);
        else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (sessions < 1 || sessions > 256 || step_threads < 1 || ntok < 1 || live_gens > 1000) return 2;
    if (live_gens < 0) live_gens = shard ? 0 : 8;
    printf("skv-engine concurrency stress: %s\n", skv_build_info());
    memset(&w, 0, sizeof(w));
    memset(&oo, 0, sizeof(oo));
    oo.verify = 1;
    oo.nthreads = SETUP_THREADS;
    tw_threads = SETUP_THREADS > 1 ? 2 : 1;
    if (shard) {
        if (!qpath || !read_queries(qpath, &q)) {
            fprintf(stderr, "need a valid --queries file with --shard\n");
            return 2;
        }
        e = skv_open(shard, &oo, &info, &err);
        if (!e) {
            fprintf(stderr, "open %s: %s\n", shard, skv_strerror(err));
            return 1;
        }
        if (app_f < 0) app_f = 1000;
        if (app_e < 0) app_e = 100;
    } else {
        const int32_t L = 4;
        int64_t ii;
        rs = seed * 0x9E3779B97F4A7C15ULL | 1u;
        make_world(&w, 256, 256, 128, 3000, 16, L, 2, SKV_ENT_C6, 1, 2);
        world_add_v2(&w, 32, 1); /* v3 shard: decoys + per-relation veto table (phase L's DECOY | MONDRIAN readers) */
        built = 1;
        e = skv_new(&w.g, &w.a, &err);
        snprintf(path, sizeof(path), "%s/skv_stress_%d.shard", getenv("SKV_TEST_TMP") ? getenv("SKV_TEST_TMP") : "/tmp",
                 (int)getpid());
        CHECK(e && skv_save(e, path) == SKV_OK, "save stress shard");
        skv_free(e);
        { /* phase L's bank: the same arrays without layer views (compaction refuses views) */
            skv_geom gl = w.g;
            skv_engine *el;
            gl.view_shift = 0;
            el = skv_new(&gl, &w.a, &err);
            snprintf(lpath, sizeof(lpath), "%s/skv_stress_%d.live0.shard",
                     getenv("SKV_TEST_TMP") ? getenv("SKV_TEST_TMP") : "/tmp", (int)getpid());
            CHECK(el && skv_save(el, lpath) == SKV_OK, "save phase L shard");
            skv_free(el);
        }
        e = skv_open(path, &oo, &info, &err);
        CHECK(e != NULL, "open stress shard (%d)", err);
        if (!e) return 1;
        if (app_f < 0) app_f = 300;
        if (app_e < 0) app_e = 60;
        /* tokens: 85 % mention base entities, 15 % future appended entities; memory queries aimed
         * at a key of a base fact or of a future appended fact */
        memset(&q, 0, sizeof(q));
        q.ntok = 4096;
        q.dg = w.g.d_gate;
        q.dr = w.g.d_rel;
        q.nl = L;
        q.d = w.g.d;
        q.qe = (float *)malloc((size_t)q.ntok * q.dg * 4);
        q.qr = (float *)malloc((size_t)q.ntok * q.dr * 4);
        q.qm = (float *)malloc((size_t)q.ntok * L * q.d * 4);
        q.reset = (int32_t *)malloc((size_t)q.ntok * 4);
        {
            int64_t *tent = (int64_t *)malloc((size_t)q.ntok * 8);
            const int32_t nk = L * w.g.kpf, nv = L * w.g.vpf, d = w.g.d, dg = w.g.d_gate;
            float *keys = (float *)malloc((size_t)nk * d * 4), *vals = (float *)malloc((size_t)nv * d * 4);
            float *noise = (float *)malloc((size_t)dg * 4);
            akeys = (float *)malloc((size_t)(app_e > 0 ? app_e : 1) * dg * 4);
            for (ii = 0; ii < app_e; ++ii) {
                int32_t j;
                rand_unit(akeys + ii * dg, dg);
                for (j = 0; j < dg; ++j) akeys[ii * dg + j] = 0.5f * akeys[ii * dg + j] + w.ent_f[((ii * 37) % w.g.n_ent) * dg + j];
                unit_row(akeys + ii * dg, dg);
            }
            make_tokens(&w, q.ntok, q.qe, q.qr, q.qm, L, tent);
            for (ii = 0; ii < q.ntok; ++ii) {
                int32_t l, j;
                q.reset[ii] = ii % 11 == 0 ? 1 : (ii % 4 == 0 ? 2 : 0);
                if (app_e > 0 && ii % 7 == 3 && !(app_f > 0 && ii % 5 == 2)) { /* a future appended entity */
                    const int64_t ae = (ii / 7) % app_e;
                    rand_unit(noise, dg);
                    for (j = 0; j < dg; ++j) q.qe[ii * dg + j] = akeys[ae * dg + j] + 0.35f * noise[j];
                    unit_row(q.qe + ii * dg, dg);
                }
                if (app_f > 0 && ii % 5 == 2) { /* a future appended fact: its entity, relation and keys */
                    const int64_t af = (ii / 5) % app_f;
                    const int64_t ent = (app_e > 0 && af % 3 == 0) ? w.g.n_ent + af % app_e : (af * 13) % w.g.n_ent;
                    const float *ek = ent < w.g.n_ent ? w.ent_f + ent * dg : akeys + (ent - w.g.n_ent) * dg;
                    const int32_t rel = (int32_t)(af % w.g.n_rel), dr = w.g.d_rel;
                    float *nr2 = (float *)malloc((size_t)dr * 4);
                    rand_unit(noise, dg);
                    for (j = 0; j < dg; ++j) q.qe[ii * dg + j] = ek[j] + 0.35f * noise[j];
                    unit_row(q.qe + ii * dg, dg);
                    rand_unit(nr2, dr);
                    for (j = 0; j < dr; ++j) q.qr[ii * dr + j] = w.proto_f[(int64_t)rel * dr + j] + 0.5f * nr2[j];
                    unit_row(q.qr + ii * dr, dr);
                    free(nr2);
                    gen_fact(seed, af, nk, nv, d, keys, vals);
                    for (l = 0; l < L; ++l) {
                        float *qq = q.qm + (ii * L + l) * d;
                        for (j = 0; j < d; ++j) qq[j] = 0.6f * qq[j] + keys[((int64_t)l * w.g.kpf + ii % w.g.kpf) * d + j];
                        unit_row(qq, d);
                    }
                } else {
                    const int64_t fb = w.eoff[tent[ii]];
                    for (l = 0; l < L; ++l) {
                        const int64_t gf = skv_view_fact(e, l, fb);
                        const int64_t kr = (int64_t)(l % w.g.n_arena) * w.g.n_facts * w.g.kpf + gf * w.g.kpf + ii % w.g.kpf;
                        float *qq = q.qm + (ii * L + l) * d;
                        for (j = 0; j < d; ++j)
                            qq[j] = 0.6f * qq[j] + skv_h2f(w.khs[kr * (d / 64) + j / 64]) * (float)code_at(w.kc + kr * d / 2, j);
                        unit_row(qq, d);
                    }
                }
            }
            free(tent);
            free(keys);
            free(vals);
            free(noise);
        }
    }
    skv_geometry(e, &g);
    printf("  engine: %s, %ld facts, %ld entities, %d layers, d=%d, file %.1f MB, verified open %.1f ms\n",
           shard ? shard : "generated v2 shard", (long)g.n_facts, (long)g.n_ent, g.n_layers, g.d,
           (double)info.file_bytes / 1e6, (double)info.open_ns * 1e-6);
    if (q.nl != g.n_layers || q.d != g.d || q.dg != g.d_gate || q.dr != g.d_rel) {
        fprintf(stderr, "query file does not match the shard geometry\n");
        return 2;
    }
    if (!akeys) { /* file mode: appended entity keys near existing directions = random unit rows */
        int64_t ii;
        akeys = (float *)malloc((size_t)(app_e > 0 ? app_e : 1) * g.d_gate * 4);
        for (ii = 0; ii < app_e; ++ii) rand_unit(akeys + ii * g.d_gate, g.d_gate);
    }
    if (g.ent_fmt != SKV_ENT_C6) app_e = 0;
    CHECK(skv_reserve_append(e, app_f, app_e) == SKV_OK, "reserve append tier");
    params_variants(&q, pv, &npv);

    s1 = run_exact_phase(e, &q, pv, npv, sessions, ntok, step_threads, "phase S (stable, bit-exact)");
    CHECK(s1.mismatches == 0 && s1.fails == 0, "phase S: %ld mismatches, %ld failures", (long)s1.mismatches,
          (long)s1.fails);
    CHECK(s1.fired > 0, "phase S fires");

    perm_dead = (uint8_t *)calloc((size_t)g.n_facts, 1);
    memset(&sv, 0, sizeof(sv));
    if (do_volatile) {
        writer wr[2];
        int64_t nd = 0, npd = 0;
        for (f = 0; f < g.n_facts; f += 50) {
            perm_dead[f] = 1;
            skv_tombstone_fact(e, f);
            ++npd;
        }
        memset(wr, 0, sizeof(wr));
        for (i = 0; i < 2; ++i) {
            wr[i].e = e;
            wr[i].kind = i;
            wr[i].seed = i == 0 ? seed * 7 + 1 : seed;
            wr[i].perm_dead = perm_dead;
            wr[i].n_facts = g.n_facts;
            wr[i].n_ent = g.n_ent;
            wr[i].cap_f = app_f;
            wr[i].cap_e = app_e;
            wr[i].n_rel = g.n_rel;
            wr[i].nk = g.n_layers * g.kpf;
            wr[i].nv = g.n_layers * g.vpf;
            wr[i].d = g.d;
            wr[i].dg = g.d_gate;
            wr[i].akeys = akeys;
        }
        sv = run_volatile_phase(e, &q, pv, npv, sessions, 2 * ntok, step_threads, wr, 2, perm_dead);
        CHECK(sv.fails == 0 && sv.inv_fail == 0, "phase V: %ld failures, %ld invariant failures", (long)sv.fails,
              (long)sv.inv_fail);
        skv_counts(e, NULL, NULL, &nd);
        CHECK(nd >= npd, "permanent tombstones kept (%ld >= %ld)", (long)nd, (long)npd);
        for (f = 0; f < g.n_facts; f += 50) CHECK(skv_is_dead(e, f) == 1, "permanent tombstone %ld", (long)f);
    }
    s3 = run_exact_phase(e, &q, pv, npv, sessions, ntok, step_threads, "phase F (final state, bit-exact)");
    CHECK(s3.mismatches == 0 && s3.fails == 0, "phase F: %ld mismatches, %ld failures", (long)s3.mismatches,
          (long)s3.fails);
    CHECK(skv_verify(e, SETUP_THREADS) == SKV_OK, "shard checksums intact after the run");
    memset(&sl, 0, sizeof(sl));
    if (live_gens > 0) {
        const char *td = getenv("SKV_TEST_TMP") && *getenv("SKV_TEST_TMP") ? getenv("SKV_TEST_TMP") : "/tmp";
        if (g.n_layers > g.n_arena && g.view_shift != 0 && shard) {
            printf("  phase L skipped: the shard uses layer views (compaction refuses them)\n");
            live_gens = 0;
        } else {
            sl = run_live_phase(shard ? shard : lpath, &q, pv, npv, sessions, ntok, step_threads, live_gens, seed,
                                SETUP_THREADS > 1 ? 2 : 1, td);
        }
    }
    if (live_gens > 0) {
        CHECK(sl.fails == 0 && sl.inv_fail == 0 && sl.mismatches == 0, "phase L: %ld failures, %ld invariant failures, %ld mismatches",
              (long)sl.fails, (long)sl.inv_fail, (long)sl.mismatches);
        CHECK(sl.gens == live_gens, "phase L: %ld of %d generations swapped", (long)sl.gens, live_gens);
        CHECK(sl.tok_verified > 0 && sl.rebinds > 0 && sl.fired > 0, "phase L is not vacuous (%ld verified, %ld rebinds)",
              (long)sl.tok_verified, (long)sl.rebinds);
    }
    {
        int64_t nf = 0, ne = 0, nd = 0;
        skv_counts(e, &nf, &ne, &nd);
        printf("  final: %ld facts (%ld appended), %ld entities (%ld appended), %ld tombstones; wall %.1f s\n",
               (long)nf, (long)(nf - g.n_facts), (long)ne, (long)(ne - g.n_ent), (long)nd,
               (double)(mono_ns() - t_start) * 1e-9);
        if (json) {
            FILE *fp = fopen(json, "w");
            if (fp) {
                fprintf(fp,
                        "{\"build\": \"%s\", \"engine\": \"%s\", \"n_facts\": %ld, \"n_ent\": %ld, \"sessions\": %d, "
                        "\"step_threads\": %d, \"tokens\": %ld,\n"
                        " \"phase_S\": {\"tok_per_s\": %.1f, \"p50_us\": %.2f, \"p90_us\": %.2f, \"p99_us\": %.2f, "
                        "\"max_us\": %.2f, \"steps\": %ld, \"mismatches\": %ld, \"failures\": %ld, \"fired\": %ld},\n"
                        " \"phase_V\": {\"tok_per_s\": %.1f, \"steps\": %ld, \"fired\": %ld, \"fired_appended\": %ld, "
                        "\"routed_appended\": %ld, \"invariant_failures\": %ld, \"failures\": %ld},\n"
                        " \"phase_F\": {\"tok_per_s\": %.1f, \"p50_us\": %.2f, \"p99_us\": %.2f, \"steps\": %ld, "
                        "\"mismatches\": %ld, \"failures\": %ld, \"fired\": %ld},\n"
                        " \"phase_L\": {\"generations\": %ld, \"tokens\": %ld, \"tok_per_s\": %.1f, \"p50_us\": %.2f, "
                        "\"p99_us\": %.2f, \"rebinds\": %ld, \"verified_tokens\": %ld, \"verified_conversations\": %ld, "
                        "\"conversations_crossing_a_swap\": %ld, \"mismatches\": %ld, \"invariant_failures\": %ld, "
                        "\"failures\": %ld, \"fired\": %ld, \"facts\": [%ld, %ld], \"entities\": [%ld, %ld], "
                        "\"build_ms_per_gen\": %.2f, \"swap_wait_ms_max\": %.2f},\n"
                        " \"final\": {\"n_facts\": %ld, \"n_ent\": %ld, \"n_dead\": %ld}, \"checks\": %lld, "
                        "\"check_failures\": %lld}\n",
                        skv_build_info(), shard ? shard : "generated", (long)g.n_facts, (long)g.n_ent, sessions,
                        step_threads, (long)ntok, s1.tok_per_s, s1.p50_us, s1.p90_us, s1.p99_us, s1.max_us,
                        (long)s1.steps, (long)s1.mismatches, (long)s1.fails, (long)s1.fired, sv.tok_per_s,
                        (long)sv.steps, (long)sv.fired, (long)sv.fired_app, (long)sv.routed_app, (long)sv.inv_fail,
                        (long)sv.fails, s3.tok_per_s, s3.p50_us, s3.p99_us, (long)s3.steps, (long)s3.mismatches,
                        (long)s3.fails, (long)s3.fired, (long)sl.gens, (long)sl.steps, sl.tok_per_s, sl.p50_us, sl.p99_us,
                        (long)sl.rebinds, (long)sl.tok_verified, (long)sl.conv_verified, (long)sl.conv_skipped,
                        (long)sl.mismatches, (long)sl.inv_fail, (long)sl.fails, (long)sl.fired, (long)sl.facts0,
                        (long)sl.facts_final, (long)sl.ent0, (long)sl.ent_final, sl.build_ms_avg, sl.swap_ms_max,
                        (long)nf, (long)ne, (long)nd, (long long)n_checks,
                        (long long)n_fail);
                fclose(fp);
            }
        }
    }
    skv_free(e);
    if (path[0]) unlink(path);
    if (lpath[0]) unlink(lpath);
    if (built) world_free(&w);
    free(akeys);
    free(perm_dead);
    qset_free(&q);
    printf("%lld checks, %lld failures\n", (long long)n_checks, (long long)n_fail);
    rc = n_fail ? 1 : 0;
    return rc;
}
