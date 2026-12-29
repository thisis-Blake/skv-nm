/* test_v2.h: unit tests of the skv-engine v2 features (Job 32p), included by test_engine.c after its
 * helpers (tctx, mk_params, run_compare_x, install_allow, shard helpers). Every comparison is exact:
 * against the float64 brute-force reference of test_world.h (ref_step_x / ref_route_x / ref_rel_x),
 * or engine vs engine (bit-identical outputs, ids mapped through compaction maps).
 *   margin gate        stats + veto behaviour (latest / running, k 1..3, threads 1/2/4), SHADOW,
 *                      ent_margin <= 0 == v1, route_batch
 *   allowed filters    FILTER / ONLY, ids / bitmap, duplicates, ranges, THRESH and TOPK
 *   relation veto      decoys + Mondrian table (relation_check and steps), SHADOW, switched-off
 *                      entries, refusals, v3 persistence and corruption
 *   sessions           begin_turn carry-over, chained empty turns, THRESH never carries, bench code 3
 *   compaction         tombstone patterns x RAM / mmap x c6 / bf16 x IVF / flat x decoys, maps,
 *                      bit-identical streams, idempotence, compact_shard(_ex), refusals, own path
 *   rebind             a session moved to the compacted engine continues bit-identically
 *   live handle        acquire / release / swap / gen, slots, swap waits for pinned readers */
#include <pthread.h>
#include <time.h>

/* ------------------------------------------------------------------ helpers */
static int ctx_init_v2(tctx *c, int32_t ent_fmt, int64_t E, int64_t ntok, int32_t d, int32_t ivf, int32_t L, int32_t A,
                       int32_t n_dec, int veto, int twins, int noviews) {
    int err = 0;
    memset(c, 0, sizeof(*c));
    c->L = L;
    tw_twins = twins;
    make_world(&c->w, d, d, 128, E, 12, L, A, ent_fmt, ivf, 2);
    tw_twins = 0;
    if (noviews) c->w.g.view_shift = 0;
    if (n_dec > 0 || veto) world_add_v2(&c->w, n_dec, veto);
    c->eng = skv_new(&c->w.g, &c->w.a, &err);
    CHECK(c->eng != NULL && err == SKV_OK, "v2 engine new (%d)", err);
    if (!c->eng) {
        world_free(&c->w);
        return 0;
    }
    c->dead = (uint8_t *)calloc((size_t)c->w.g.n_facts + 64, 1);
    ctx_tokens(c, ntok, c->w.g.n_ent);
    return 1;
}

static void kill_fact(tctx *c, skv_engine *e, int64_t f) {
    CHECK(skv_tombstone_fact(e, f) == SKV_OK, "tombstone %ld", (long)f);
    c->dead[f] = 1;
}

/* ~frac of the facts dead, plus every fact of entities e % every == off (every > 0) */
static void kill_pattern(tctx *c, skv_engine *e, int pct, int64_t every, int64_t off) {
    int64_t f, en;
    for (f = 0; f < c->w.g.n_facts; ++f)
        if ((int)(rnd() % 100) < pct) kill_fact(c, e, f);
    if (every > 0)
        for (en = off; en < c->w.g.n_ent; en += every)
            for (f = c->w.eoff[en]; f < c->w.eoff[en + 1]; ++f)
                if (!c->dead[f]) kill_fact(c, e, f);
}

static int32_t nf_sum(const int32_t *nf, int32_t L) {
    int32_t l, t = 0;
    for (l = 0; l < L; ++l) t += nf[l];
    return t;
}

static int64_t map_id(const int64_t *m, int64_t x) { return (m && x >= 0) ? m[x] : x; }

static int cmp_i64_t(const void *a, const void *b) {
    const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static int install_mapped(skv_session *s, const uint8_t *allow, int64_t n, int32_t mode, const int64_t *emap) {
    int64_t e, m = 0, *ids = (int64_t *)malloc((size_t)(n + 1) * 8);
    int rc;
    for (e = 0; e < n; ++e)
        if (allow[e] && map_id(emap, e) >= 0) ids[m++] = map_id(emap, e);
    rc = skv_session_allow(s, ids, m, mode);
    free(ids);
    return rc;
}

/* the deterministic stats fields of two steps that must agree (entity ids mapped) */
static int stats_same(const skv_stats *a, const skv_stats *b, const int64_t *em) {
    return a->ent_scanned == b->ent_scanned && a->lists1 == b->lists1 && a->lists2 == b->lists2 &&
           a->cent_scored == b->cent_scored && a->c1_gated == b->c1_gated && a->c1_best == b->c1_best &&
           a->ent_new_open == b->ent_new_open && a->n_open == b->n_open && map_id(em, a->route_ent) == b->route_ent &&
           a->route_score == b->route_score && a->rel_open == b->rel_open && a->rel_rescored == b->rel_rescored &&
           a->rel_best == b->rel_best && a->rel_s1 == b->rel_s1 && a->rel_s2 == b->rel_s2 &&
           a->rel_resid == b->rel_resid && a->rel_veto == b->rel_veto && a->n_cand == b->n_cand &&
           a->rows_scanned == b->rows_scanned && a->rows_rescored == b->rows_rescored && a->n_fired == b->n_fired &&
           map_id(em, a->ent_top1) == b->ent_top1 && map_id(em, a->ent_top2) == b->ent_top2 && a->ent_s1 == b->ent_s1 &&
           a->ent_s2 == b->ent_s2 && a->ent_margin == b->ent_margin && a->ent_veto == b->ent_veto &&
           a->ent_carried == b->ent_carried && a->dec_best == b->dec_best && a->dec_s == b->dec_s &&
           a->dec_margin == b->dec_margin;
}

typedef struct {
    const int64_t *fmap, *emap; /* engine B ids = map[engine A id] (NULL: identity) */
    int64_t n_emap;             /* A entity count (rebind) */
    const int32_t *reset;       /* codes as in cmpopt (NULL: c->reset) */
    const uint8_t *noent;
    int stats;                  /* compare every deterministic stats field */
    int64_t rebind_at;          /* > 0: B starts on A's engine and is rebound to eb before this token */
    const uint8_t *allow;       /* A-id mask installed on both sessions (B: mapped) */
    int32_t allow_mode;
    int64_t n_allow;
} cmp2opt;

/* the same token stream through (ea, pa) and (eb, pb): bit-identical outputs, ids mapped */
static int64_t compare_two(tctx *c, skv_engine *ea, const skv_params *pa, skv_engine *eb, const skv_params *pb,
                           int32_t top_k, int nthreads, const char *tag, const cmp2opt *o) {
    const int32_t d = c->w.g.d, L = c->L, dg = c->w.g.d_gate, dr = c->w.g.d_rel, kpf = c->w.g.kpf;
    const int32_t *codes = o && o->reset ? o->reset : c->reset;
    const int64_t rbat = o && o->rebind_at > 0 ? o->rebind_at : -1;
    skv_session *sa = skv_session_new(ea), *sb = skv_session_new(rbat >= 0 ? ea : eb);
    float *da = (float *)malloc((size_t)L * d * 4), *db = (float *)malloc((size_t)L * d * 4);
    int64_t ra[64 * 8], rbw[64 * 8], i, bad = 0, bads = 0, badr = 0, fired = 0, routed = 0;
    int64_t *la = (int64_t *)malloc((size_t)(c->w.g.n_ent + 8) * 8), *lb = (int64_t *)malloc((size_t)(c->w.g.n_ent + 8) * 8);
    double wa[64 * 8], wb[64 * 8];
    int32_t na[8], nb[8], l, t;
    int onb = rbat < 0;
    if (!sa || !sb) {
        CHECK(0, "%s sessions", tag);
        return 1;
    }
    skv_session_set_top_k_entities(sa, top_k);
    skv_session_set_top_k_entities(sb, top_k);
    if (o && o->allow) {
        install_mapped(sa, o->allow, o->n_allow, o->allow_mode, NULL);
        install_mapped(sb, o->allow, o->n_allow, o->allow_mode, onb ? o->emap : NULL);
    }
    for (i = 0; i < c->ntok; ++i) {
        skv_stats sta, stb;
        const int64_t *fm = onb && o ? o->fmap : NULL, *em = onb && o ? o->emap : NULL;
        const float *qe = (o && o->noent && o->noent[i]) ? NULL : c->qe + i * dg;
        int rca, rcb;
        if (i == rbat) {
            CHECK(skv_session_rebind(sb, eb, o->emap, o->n_emap) == SKV_OK, "%s rebind", tag);
            onb = 1;
            fm = o->fmap;
            em = o->emap;
        }
        if (codes[i] == 1) {
            skv_session_reset(sa);
            skv_session_reset(sb);
            if (o && o->allow) {
                install_mapped(sa, o->allow, o->n_allow, o->allow_mode, NULL);
                install_mapped(sb, o->allow, o->n_allow, o->allow_mode, em);
            }
        } else if (codes[i] == 2) {
            skv_session_reset_turn(sa);
            skv_session_begin_turn(sb, 0);
        } else if (codes[i] == 3) {
            skv_session_begin_turn(sa, 1);
            skv_session_begin_turn(sb, 1);
        }
        rca = skv_step(ea, sa, pa, qe, c->qr + i * dr, c->qm + i * L * d, 0, L, da, ra, wa, na, &sta, nthreads);
        rcb = skv_step(onb ? eb : ea, sb, pb, qe, c->qr + i * dr, c->qm + i * L * d, 0, L, db, rbw, wb, nb, &stb,
                       nthreads);
        if (rca != SKV_OK || rcb != SKV_OK) {
            ++bad;
            continue;
        }
        if (memcmp(da, db, (size_t)L * d * 4) != 0) ++bad;
        for (l = 0; l < L; ++l) {
            if (na[l] != nb[l]) {
                ++bad;
                continue;
            }
            fired += na[l];
            for (t = 0; t < na[l]; ++t) {
                const int64_t row = ra[l * pa->k + t], f = row / kpf;
                const int64_t mrow = fm ? (fm[f] >= 0 ? fm[f] * kpf + row % kpf : -7) : row;
                if (mrow != rbw[l * pb->k + t] || wa[l * pa->k + t] != wb[l * pb->k + t]) ++bad;
            }
        }
        {
            int64_t ia[SKV_MAX_ROUTE], ib[SKV_MAX_ROUTE];
            double sa_[SKV_MAX_ROUTE], sb_[SKV_MAX_ROUTE];
            int32_t ca = -1, cb = -1, q;
            int32_t n1 = skv_session_routes(sa, ia, sa_, SKV_MAX_ROUTE), n2 = skv_session_routes(sb, ib, sb_, SKV_MAX_ROUTE);
            if (n1 != n2) ++badr;
            for (q = 0; q < n1 && q < n2; ++q)
                if (map_id(em, ia[q]) != ib[q] || sa_[q] != sb_[q]) ++badr;
            routed += n1 > 0;
            n1 = skv_session_top_entities(sa, ia, sa_, SKV_MAX_ROUTE, &ca);
            n2 = skv_session_top_entities(sb, ib, sb_, SKV_MAX_ROUTE, &cb);
            if (n1 != n2 || ca != cb) ++badr;
            for (q = 0; q < n1 && q < n2; ++q)
                if (map_id(em, ia[q]) != ib[q] || sa_[q] != sb_[q]) ++badr;
        }
        if (pa->route == SKV_ROUTE_THRESH) {
            const int64_t n1 = skv_session_open(sa, la, c->w.g.n_ent + 8), n2 = skv_session_open(sb, lb, c->w.g.n_ent + 8);
            int64_t q;
            if (n1 != n2) {
                ++badr;
            } else {
                for (q = 0; q < n1; ++q) la[q] = map_id(em, la[q]);
                qsort(la, (size_t)n1, 8, cmp_i64_t);
                qsort(lb, (size_t)n2, 8, cmp_i64_t);
                if (n1 > 0 && memcmp(la, lb, (size_t)n1 * 8) != 0) ++badr;
            }
        }
        if (o && o->stats && !stats_same(&sta, &stb, em)) ++bads;
    }
    CHECK(bad == 0, "%s: %ld output mismatches", tag, (long)bad);
    CHECK(badr == 0, "%s: %ld route mismatches", tag, (long)badr);
    CHECK(bads == 0, "%s: %ld stats mismatches", tag, (long)bads);
    CHECK(skv_session_turn(sa) == skv_session_turn(sb) && skv_session_tokens(sa) == skv_session_tokens(sb),
          "%s: turn / token counters", tag);
    if (getenv("SKV_TEST_VERBOSE"))
        printf("  %-48s fired %5ld routed %3ld\n", tag, (long)fired, (long)routed);
    skv_session_free(sa);
    skv_session_free(sb);
    free(da);
    free(db);
    free(la);
    free(lb);
    return bad + badr + bads;
}

/* ------------------------------------------------------------------ margin gate */
static void route_batch_margin(tctx *c, const skv_params *pin) {
    const int32_t dg = c->w.g.d_gate, k = 3;
    const int64_t n = c->ntok, Etot = c->w.g.n_ent + c->ax.cap_e;
    int64_t *e1 = (int64_t *)malloc((size_t)n * k * 8), *e4 = (int64_t *)malloc((size_t)n * k * 8), i;
    double *s1 = (double *)malloc((size_t)n * k * 8), *s4 = (double *)malloc((size_t)n * k * 8);
    int64_t *sc = (int64_t *)malloc((size_t)n * 8);
    skv_params pl = *pin;
    int32_t j, bad = 0;
    pl.route = SKV_ROUTE_TOPK;
    pl.route_latest = 1;
    CHECK(skv_route_batch(c->eng, pin, n, c->qe, k, e1, s1, sc, 1) == SKV_OK, "route_batch margin");
    CHECK(skv_route_batch(c->eng, pin, n, c->qe, k, e4, s4, NULL, 4) == SKV_OK, "route_batch margin nt4");
    CHECK(memcmp(e1, e4, (size_t)n * k * 8) == 0 && memcmp(s1, s4, (size_t)n * k * 8) == 0,
          "route_batch margin thread invariance");
    for (i = 0; i < n; ++i) {
        refsess r;
        refstats rst;
        refsess_init(&r, Etot, k);
        ref_route_x(&c->w, &c->ax, &r, &pl, c->qe + i * dg, c->dead, NULL, &rst);
        for (j = 0; j < k; ++j)
            if (e1[i * k + j] != (j < r.n_route ? r.route[j] : -1) ||
                s1[i * k + j] != (j < r.n_route ? r.route_s[j] : -INFINITY))
                ++bad;
        if (sc[i] != rst.scanned) ++bad;
        free(r.open);
    }
    CHECK(bad == 0, "route_batch with the margin gate vs brute force: %d", bad);
    free(e1);
    free(e4);
    free(s1);
    free(s4);
    free(sc);
}

/* the gate in isolation: a vetoed token leaves the routes unchanged; ent_veto <=> the documented
 * condition (s1 >= tau_e, a competitor >= tau_e - margin, s1 - s2 < margin) */
static void margin_semantics(tctx *c, const skv_params *p, int32_t k) {
    const int32_t d = c->w.g.d, L = c->L, dg = c->w.g.d_gate, dr = c->w.g.d_rel;
    skv_session *s = skv_session_new(c->eng);
    float *de = (float *)malloc((size_t)L * d * 4);
    int64_t i, bad = 0, vetoes = 0;
    skv_session_set_top_k_entities(s, k);
    for (i = 0; i < c->ntok; ++i) {
        int64_t r0[8], r1[8];
        double s0[8], s1[8];
        skv_stats st;
        int32_t n0, n1;
        int cond;
        if (c->reset[i] == 1) skv_session_reset(s);
        n0 = skv_session_routes(s, r0, s0, 8);
        skv_step(c->eng, s, p, c->qe + i * dg, c->qr + i * dr, c->qm + i * L * d, 0, L, de, NULL, NULL, NULL, &st, 1);
        n1 = skv_session_routes(s, r1, s1, 8);
        cond = st.ent_s1 >= (double)p->tau_e && st.ent_top2 >= 0 && st.ent_s1 - st.ent_s2 < (double)p->ent_margin;
        if (cond != (st.ent_veto != 0)) ++bad;
        if (st.ent_top2 >= 0 && !(st.ent_s2 >= (double)p->tau_e - (double)p->ent_margin)) ++bad;
        if (st.ent_veto && !(p->veto_flags & SKV_VETO_SHADOW)) {
            ++vetoes;
            if (n0 != n1 || memcmp(r0, r1, (size_t)n0 * 8) != 0 || memcmp(s0, s1, (size_t)n0 * 8) != 0) ++bad;
            if (st.ent_new_open != 0) ++bad;
        }
    }
    CHECK(bad == 0, "margin gate semantics (latest %d k %d margin %.2f): %ld", p->route_latest, k, (double)p->ent_margin,
          (long)bad);
    skv_session_free(s);
    free(de);
}

static void test_v2_margin(void) {
    int wi;
    for (wi = 0; wi < 3; ++wi) {
        tctx c;
        int32_t latest, ki, mi, rel, run = 0;
        static const float margins[3] = {0.03f, 0.1f, 0.25f};
        if (wi == 0 && !ctx_init_v2(&c, SKV_ENT_C6, 200, 60, 128, 1, 2, 2, 0, 0, 5, 0)) return;
        if (wi == 1 && !ctx_init_v2(&c, SKV_ENT_BF16, 160, 60, 128, 1, 2, 1, 0, 0, 4, 0)) return;
        if (wi == 2 && !ctx_init_v2(&c, SKV_ENT_C6, 120, 60, 256, 0, 3, 3, 0, 0, 3, 0)) return;
        kill_pattern(&c, c.eng, 8, 23, 5); /* live-only routing: some entities fully dead */
        for (latest = 0; latest <= 1; ++latest)
            for (ki = 1; ki <= 3; ++ki)
                for (mi = 0; mi < 3; ++mi)
                    for (rel = 0; rel <= 1; ++rel) {
                        static const int nts[3] = {1, 2, 4};
                        skv_params p = mk_params(SKV_ROUTE_TOPK, latest, rel ? SKV_REL_ARGMAX : SKV_REL_OFF,
                                                 (run & 1) ? SKV_SIC : SKV_TOPK_TAU);
                        char tag[160];
                        p.ent_margin = margins[mi];
                        if (wi == 1) p.tau_e = 0.5f;
                        snprintf(tag, sizeof(tag), "w%d margin %.2f %s k%d rel%d nt%d", wi, (double)p.ent_margin,
                                 latest ? "latest" : "running", ki, rel, nts[run % 3]);
                        run_compare(&c, &p, ki, nts[run % 3], tag);
                        if (run % 4 == 0) margin_semantics(&c, &p, ki);
                        if (run % 3 == 1) { /* SHADOW: reported vs the reference, routes as without the gate */
                            skv_params ps = p, p0 = p;
                            ps.veto_flags = SKV_VETO_SHADOW;
                            p0.ent_margin = 0.0f;
                            snprintf(tag, sizeof(tag), "w%d shadow margin %.2f %s k%d", wi, (double)p.ent_margin,
                                     latest ? "latest" : "running", ki);
                            run_compare(&c, &ps, ki, nts[(run + 1) % 3], tag);
                            compare_two(&c, c.eng, &ps, c.eng, &p0, ki, 2, tag, NULL);
                            margin_semantics(&c, &ps, ki);
                        }
                        ++run;
                    }
        { /* ent_margin <= 0: bit-identical to v1 (params without the field), stats included */
            static const float offm[4] = {0.0f, -0.0f, -0.2f, -INFINITY};
            cmp2opt o;
            int q;
            memset(&o, 0, sizeof(o));
            o.stats = 1;
            for (q = 0; q < 4; ++q) {
                skv_params p0 = mk_params(SKV_ROUTE_TOPK, q & 1, SKV_REL_ARGMAX, SKV_SIC), pm = p0;
                char tag[96];
                pm.ent_margin = offm[q];
                snprintf(tag, sizeof(tag), "w%d ent_margin %g == v1", wi, (double)offm[q]);
                compare_two(&c, c.eng, &p0, c.eng, &pm, 1 + q % 3, 1 + q % 2, tag, &o);
                pm.veto_flags = SKV_VETO_SHADOW; /* nothing to shadow either */
                compare_two(&c, c.eng, &p0, c.eng, &pm, 2, 1, tag, &o);
            }
        }
        {
            skv_params pb = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_OFF, SKV_SIC);
            pb.tau_e = 0.3f;
            pb.ent_margin = 0.1f;
            route_batch_margin(&c, &pb);
            pb.veto_flags = SKV_VETO_SHADOW;
            route_batch_margin(&c, &pb);
            pb.veto_flags = 0;
            pb.ent_margin = 0.02f;
            route_batch_margin(&c, &pb);
        }
        { /* THRESH ignores the margin (every entity over tau_e opens), stats stay at their init values */
            skv_params pt = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_ARGMAX, SKV_SIC);
            pt.ent_margin = 0.2f;
            run_compare(&c, &pt, 1, 2, "thresh with ent_margin");
        }
        ctx_free(&c);
    }
}

/* ------------------------------------------------------------------ allowed filters */
static void test_v2_allow(void) {
    tctx c;
    const int64_t E = 200;
    uint8_t *masks[5];
    int mi, mode, bm, rt, run = 0;
    int64_t e;
    if (!ctx_init_v2(&c, SKV_ENT_C6, E, 60, 128, 1, 2, 2, 0, 0, 5, 0)) return;
    kill_pattern(&c, c.eng, 10, 17, 3);
    for (mi = 0; mi < 5; ++mi) masks[mi] = (uint8_t *)calloc((size_t)E + 8, 1);
    for (e = 0; e < E; ++e) {
        masks[0][e] = rnd() % 10 < 3;
        masks[1][e] = e >= E / 4 && e < E / 2;
        masks[2][e] = e == c.tent[3];
        masks[4][e] = (e % 17 == 3) || e == c.tent[5]; /* dead entities (17k + 3) + one live */
    }
    /* masks[3]: the empty set */
    for (mi = 0; mi < 5; ++mi)
        for (mode = SKV_ALLOW_FILTER; mode <= SKV_ALLOW_ONLY; ++mode)
            for (bm = 0; bm <= 1; ++bm)
                for (rt = 0; rt < 3; ++rt) {
                    static const int nts[3] = {1, 2, 4};
                    skv_params p = mk_params(rt == 0 ? SKV_ROUTE_THRESH : SKV_ROUTE_TOPK, rt == 1,
                                             (run & 1) ? SKV_REL_ARGMAX : SKV_REL_OFF, (run & 2) ? SKV_SIC : SKV_TOPK_TAU);
                    cmpopt o;
                    char tag[128];
                    memset(&o, 0, sizeof(o));
                    o.allow = masks[mi];
                    o.allow_mode = mode;
                    o.bitmap = bm;
                    if (run % 5 == 2 && rt) p.ent_margin = 0.08f;
                    snprintf(tag, sizeof(tag), "allow mask%d %s %s route%d", mi, mode == SKV_ALLOW_ONLY ? "only" : "filter",
                             bm ? "bitmap" : "ids", rt);
                    run_compare_x(&c, &p, 1 + rt, nts[run % 3], tag, &o);
                    if (mode == SKV_ALLOW_ONLY && mi < 2) { /* ONLY: no IVF, probes / coarse gate ignored */
                        p.nprobe1 = 1;
                        p.nprobe2 = 1;
                        p.tau_c1 = 0.9f;
                        snprintf(tag, sizeof(tag), "allow-only mask%d partial probes route%d", mi, rt);
                        run_compare_x(&c, &p, 1 + rt, nts[(run + 1) % 3], tag, &o);
                    }
                    ++run;
                }
    { /* FILTER with partial probing: routes stay inside the set */
        skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_SIC);
        skv_session *s = skv_session_new(c.eng);
        float *de = (float *)malloc((size_t)c.L * c.w.g.d * 4);
        int64_t i, bad = 0, routed = 0;
        p.nprobe1 = 2;
        p.nprobe2 = 3;
        p.tau_c1 = 0.1f;
        skv_session_set_top_k_entities(s, 3);
        install_allow(s, masks[0], E, SKV_ALLOW_FILTER, 0);
        for (i = 0; i < c.ntok; ++i) {
            int64_t r[8];
            int32_t n, q;
            skv_step(c.eng, s, &p, c.qe + i * c.w.g.d_gate, NULL, c.qm + i * c.L * c.w.g.d, 0, c.L, de, NULL, NULL, NULL,
                     NULL, 2);
            n = skv_session_routes(s, r, NULL, 8);
            routed += n > 0;
            for (q = 0; q < n; ++q) bad += !masks[0][r[q]];
        }
        CHECK(bad == 0 && routed > 0, "filter + partial probes: routes inside the set (%ld bad, %ld routed)", (long)bad,
              (long)routed);
        skv_session_free(s);
        free(de);
    }
    { /* API */
        skv_session *s = skv_session_new(c.eng);
        int64_t ids[8] = {5, 3, 5, 9, 3, 3, 0, 9}, got[16], bad[2] = {-1, E};
        uint64_t bits[8];
        int64_t n;
        CHECK(skv_session_allowed(s, got, 16) == -1, "no filter: allowed -1");
        CHECK(skv_session_allow(s, ids, 8, SKV_ALLOW_FILTER) == SKV_OK, "allow with duplicates");
        n = skv_session_allowed(s, got, 16);
        CHECK(n == 4 && got[0] == 0 && got[1] == 3 && got[2] == 5 && got[3] == 9, "allowed sorted unique (%ld)", (long)n);
        CHECK(skv_session_allow(s, bad, 1, SKV_ALLOW_ONLY) == SKV_ERANGE && skv_session_allow(s, bad + 1, 1, SKV_ALLOW_ONLY) == SKV_ERANGE,
              "allow out of range");
        CHECK(skv_session_allowed(s, got, 16) == 4 && got[2] == 5, "allowed unchanged after a refused call");
        CHECK(skv_session_allow(s, ids, 8, 7) == SKV_EINVAL && skv_session_allow(s, NULL, 3, SKV_ALLOW_FILTER) == SKV_EINVAL &&
                  skv_session_allow(NULL, ids, 1, SKV_ALLOW_FILTER) == SKV_EINVAL &&
                  skv_session_allow(s, ids, -2, SKV_ALLOW_FILTER) == SKV_EINVAL,
              "allow bad arguments");
        CHECK(skv_session_allow(s, NULL, 0, SKV_ALLOW_ONLY) == SKV_OK && skv_session_allowed(s, got, 16) == 0, "empty set");
        CHECK(skv_session_allow(s, NULL, -1, SKV_ALLOW_FILTER) == SKV_OK && skv_session_allowed(s, got, 16) == -1,
              "NULL ids, n < 0 removes the filter");
        skv_session_allow(s, ids, 8, SKV_ALLOW_FILTER);
        CHECK(skv_session_allow(s, ids, 8, SKV_ALLOW_ALL) == SKV_OK && skv_session_allowed(s, got, 16) == -1, "ALLOW_ALL removes");
        memset(bits, 0, sizeof(bits));
        bits[0] = (1u << 3) | (1u << 9);
        bits[1] = 1; /* id 64 */
        bits[3] = ~(uint64_t)0;
        CHECK(skv_session_allow_bitmap(s, bits, 65, SKV_ALLOW_ONLY) == SKV_OK, "bitmap");
        n = skv_session_allowed(s, got, 16);
        CHECK(n == 3 && got[0] == 3 && got[1] == 9 && got[2] == 64, "bitmap ids (bits beyond nbits ignored) %ld", (long)n);
        CHECK(skv_session_allow_bitmap(s, bits, E + 1, SKV_ALLOW_ONLY) == SKV_ERANGE, "bitmap nbits > capacity");
        CHECK(skv_session_allow_bitmap(s, bits, 10, 9) == SKV_EINVAL && skv_session_allow_bitmap(s, NULL, 10, SKV_ALLOW_ONLY) == SKV_EINVAL &&
                  skv_session_allow_bitmap(s, bits, -1, SKV_ALLOW_ONLY) == SKV_EINVAL,
              "bitmap bad arguments");
        CHECK(skv_session_allow_bitmap(s, NULL, 0, SKV_ALLOW_ALL) == SKV_OK && skv_session_allowed(s, got, 16) == -1,
              "bitmap ALLOW_ALL removes");
        skv_session_allow(s, ids, 8, SKV_ALLOW_FILTER);
        skv_session_reset_turn(s);
        CHECK(skv_session_allowed(s, got, 16) == 4, "a new turn keeps the filter");
        skv_session_begin_turn(s, 1);
        CHECK(skv_session_allowed(s, got, 16) == 4, "begin_turn keeps the filter");
        skv_session_reset(s);
        CHECK(skv_session_allowed(s, got, 16) == -1, "a full reset drops the filter");
        CHECK(skv_session_allowed(NULL, got, 4) == SKV_EINVAL, "allowed NULL session");
        /* capacity includes the append tier */
        CHECK(skv_reserve_append(c.eng, 0, 3) == SKV_OK, "reserve 3 entities");
        {
            int64_t a2[2] = {E + 2, E + 3};
            CHECK(skv_session_allow(s, a2, 1, SKV_ALLOW_ONLY) == SKV_OK, "allow an appended id (unpublished)");
            CHECK(skv_session_allow(s, a2 + 1, 1, SKV_ALLOW_ONLY) == SKV_ERANGE, "allow beyond the append capacity");
            skv_session_free(s);
            s = skv_session_new(c.eng);
            skv_session_set_top_k_entities(s, 2);
            CHECK(skv_session_allow(s, a2, 1, SKV_ALLOW_ONLY) == SKV_OK, "allow unpublished appended id");
            {
                skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_SIC);
                float *de = (float *)malloc((size_t)c.L * c.w.g.d * 4);
                skv_stats st;
                p.tau_e = -1.0f;
                CHECK(skv_step(c.eng, s, &p, c.qe, NULL, c.qm, 0, c.L, de, NULL, NULL, NULL, &st, 1) == SKV_OK &&
                          st.n_open == 0 && st.ent_scanned == 0,
                      "only an unpublished id: nothing scanned");
                free(de);
            }
        }
        skv_session_free(s);
    }
    for (mi = 0; mi < 5; ++mi) free(masks[mi]);
    ctx_free(&c);
}

/* ------------------------------------------------------------------ relation veto (decoys + Mondrian) */
static void resign_ext(const char *path, int xi) {
    skv_shard_hdr h;
    uint8_t *b;
    uint64_t hv;
    if (peek(path, 0, &h, sizeof(h)) != 0) return;
    b = (uint8_t *)malloc((size_t)h.ext_len[xi] + 1);
    if (peek(path, h.ext_off[xi], b, (size_t)h.ext_len[xi]) == 0) {
        hv = skv_xxh64(b, (size_t)h.ext_len[xi], (uint64_t)(SKV_SHARD_EXT_SEED + xi));
        poke(path, (int64_t)(offsetof(skv_shard_hdr, ext_hash) + (size_t)xi * 8), &hv, 8);
    }
    free(b);
    resign_header(path);
}

static int rel_stats_same(const skv_stats *a, const refstats *r) {
    return a->rel_best == r->rel_best && a->rel_s1 == r->rel_s1 && a->rel_s2 == r->rel_s2 && a->rel_resid == r->rel_resid &&
           a->rel_veto == r->rel_veto && a->dec_best == r->dec_best && a->dec_s == r->dec_s &&
           a->dec_margin == r->dec_margin && a->rel_open == r->rel_open;
}

static void relcheck_sweep(tctx *c, skv_engine *e, const float *qs, int64_t nq, int64_t *bits_seen, int64_t *opened,
                           const char *tag) {
    skv_session *s = skv_session_new(e);
    int fl, ps, nt;
    int64_t i, bad = 0, badsh = 0;
    uint8_t *ropen = (uint8_t *)malloc((size_t)c->w.g.n_rel);
    for (ps = 0; ps < 4; ++ps)
        for (fl = 0; fl < 8; ++fl) {
            skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC);
            p.veto_flags = fl;
            switch (ps) {
            case 0: p.dec_margin = 0.1f; break;
            case 1: p.tau_r = 0.0f; p.tau_ood = 0.0f; p.rel_margin = 0.0f; p.res_max = 1.0f; p.res_m = 2; p.dec_margin = 0.25f; break;
            case 2: p.dec_margin = -1.0f; p.res_max = 0.95f; p.res_m = 1; p.rel_margin = 0.12f; break;
            default: p.rel_mode = SKV_REL_INSTANT; break;
            }
            for (i = 0; i < nq; ++i) {
                skv_stats st;
                refstats r;
                refstats_init(&r);
                nt = skv_relation_check(e, s, &p, qs + i * c->w.g.d_rel, &st);
                ref_rel_x(&c->w, e, &p, qs + i * c->w.g.d_rel, ropen, &r);
                if (nt != SKV_OK || !rel_stats_same(&st, &r)) ++bad;
                if (p.rel_mode == SKV_REL_ARGMAX) {
                    int b;
                    for (b = 0; b < 8; ++b) bits_seen[b] += (r.rel_veto >> b) & 1;
                    *opened += r.rel_open > 0;
                    if ((fl & SKV_VETO_SHADOW) && st.rel_open != ((st.rel_veto & 15) == 0)) ++badsh;
                    if (!(fl & SKV_VETO_SHADOW) && st.rel_open != (st.rel_veto == 0)) ++badsh;
                }
            }
        }
    CHECK(bad == 0, "%s: relation_check vs brute force: %ld", tag, (long)bad);
    CHECK(badsh == 0, "%s: open/closed vs veto bits (SHADOW never blocks on v2 bits): %ld", tag, (long)badsh);
    {
        skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_SIC);
        skv_stats st;
        CHECK(skv_relation_check(e, s, &p, qs, &st) == SKV_OK && st.rel_open == -1 && st.rel_best == -1, "%s: OFF", tag);
        p.rel_mode = SKV_REL_ARGMAX;
        p.veto_flags = SKV_VETO_DECOY | SKV_VETO_MONDRIAN;
        CHECK(skv_relation_check(e, s, &p, NULL, &st) == SKV_OK && st.rel_open == -1, "%s: NULL q_rel", tag);
        CHECK(skv_relation_check(e, s, &p, qs, NULL) == SKV_EINVAL && skv_relation_check(NULL, s, &p, qs, &st) == SKV_EINVAL &&
                  skv_relation_check(e, s, NULL, qs, &st) == SKV_EINVAL,
              "%s: relation_check NULL arguments", tag);
    }
    free(ropen);
    skv_session_free(s);
}

static void test_v2_relveto(void) {
    tctx c;
    const int64_t nq = 160;
    const int32_t dr = 128, R = 12;
    float *qs = (float *)malloc((size_t)nq * dr * 4), *nz = (float *)malloc((size_t)dr * 4);
    int64_t i, bits[8] = {0, 0, 0, 0, 0, 0, 0, 0}, opened = 0;
    int32_t j, b;
    if (!ctx_init_v2(&c, SKV_ENT_C6, 120, 60, 128, 1, 2, 2, 24, 1, 0, 0)) return;
    for (i = 0; i < nq; ++i) { /* near stored prototypes, near decoys, or random */
        const int kind = (int)(i % 4);
        rand_unit(nz, dr);
        for (j = 0; j < dr; ++j) {
            const float base = kind == 0 ? c.w.proto_f[(i % R) * dr + j]
                                         : (kind == 1 ? c.w.dec_f[(i % 24) * dr + j] : 0.0f);
            qs[i * dr + j] = kind == 3 ? nz[j] : base + (kind == 2 ? 1.0f : 0.45f) * nz[j] +
                                                     (kind == 2 ? 0.7f * c.w.proto_f[(i % R) * dr + j] : 0.0f);
        }
        unit_row(qs + i * dr, dr);
    }
    relcheck_sweep(&c, c.eng, qs, nq, bits, &opened, "decoys+table");
    for (b = 0; b < 8; ++b)
        if (b != 3) CHECK(bits[b] > 0, "veto bit %d never seen (weak test)", 1 << b); /* 8: corrupt whitener only */
    { /* a whitener that overflows (corrupt shard): every relation closed with SKV_RV_NONFINITE */
        double *wd = (double *)malloc((size_t)dr * 8);
        skv_arrays a2 = c.w.a;
        skv_engine *e2;
        int err = 0;
        memcpy(wd, c.w.wdiag, (size_t)dr * 8);
        wd[3] = INFINITY;
        a2.w_diag = wd;
        e2 = skv_new(&c.w.g, &a2, &err);
        CHECK(e2 != NULL, "engine with a non-finite whitener");
        if (e2) {
            skv_session *s2 = skv_session_new(e2);
            skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC);
            float *de = (float *)malloc((size_t)c.L * c.w.g.d * 4);
            skv_stats st;
            int32_t nf[8], l, tot = 0, fl;
            for (fl = 0; fl < 8; ++fl) {
                p.veto_flags = fl;
                CHECK(skv_relation_check(e2, s2, &p, qs, &st) == SKV_OK && st.rel_veto == SKV_RV_NONFINITE && st.rel_open == 0,
                      "non-finite whitened query: closed (flags %d, veto %ld)", fl, (long)st.rel_veto);
            }
            p.tau_e = 0.2f;
            for (i = 0; i < 10; ++i) {
                skv_step(e2, s2, &p, c.qe + i * c.w.g.d_gate, c.qr + i * dr, c.qm + i * c.L * c.w.g.d, 0, c.L, de, NULL, NULL,
                         nf, &st, 1);
                for (l = 0; l < c.L; ++l) tot += nf[l];
            }
            CHECK(tot == 0, "non-finite whitener: nothing fires");
            skv_session_free(s2);
            free(de);
            skv_free(e2);
        }
        free(wd);
    }
    CHECK(opened > nq, "relation gate never opens (weak test): %ld", (long)opened);
    /* steps: stage 3 reads the open relation; stats vs brute force */
    {
        static const int flags[6] = {SKV_VETO_DECOY, SKV_VETO_MONDRIAN, SKV_VETO_DECOY | SKV_VETO_MONDRIAN,
                                     SKV_VETO_DECOY | SKV_VETO_SHADOW, SKV_VETO_DECOY | SKV_VETO_MONDRIAN | SKV_VETO_SHADOW,
                                     SKV_VETO_MONDRIAN | SKV_VETO_SHADOW};
        int q;
        for (q = 0; q < 12; ++q) {
            skv_params p = mk_params(q % 3 == 2 ? SKV_ROUTE_THRESH : SKV_ROUTE_TOPK, q & 1, SKV_REL_ARGMAX,
                                     (q & 2) ? SKV_SIC : SKV_TOPK_TAU);
            char tag[96];
            p.veto_flags = flags[q % 6];
            p.dec_margin = 0.05f + 0.05f * (float)(q % 3);
            if (q % 4 == 3) p.ent_margin = 0.05f;
            snprintf(tag, sizeof(tag), "rel veto flags %d step q%d", p.veto_flags, q);
            run_compare(&c, &p, 1 + q % 3, 1 << (q % 3), tag);
        }
    }
    /* switched-off table entries: MONDRIAN on an all-off table == no MONDRIAN */
    {
        float *off = (float *)malloc((size_t)R * SKV_VT_COLS * 4);
        skv_arrays a2 = c.w.a;
        skv_engine *e2;
        skv_session *s1, *s2;
        int err = 0, bad = 0, fl;
        for (j = 0; j < R; ++j) {
            off[j * 4 + SKV_VT_FLOOR] = -INFINITY;
            off[j * 4 + SKV_VT_CB_MARGIN] = -INFINITY;
            off[j * 4 + SKV_VT_DEC_MARGIN] = -INFINITY;
            off[j * 4 + SKV_VT_RES_MAX] = (j & 1) ? 1.0f : 7.0f;
        }
        a2.rel_veto = off;
        e2 = skv_new(&c.w.g, &a2, &err);
        CHECK(e2 != NULL, "all-off table accepted");
        s1 = skv_session_new(c.eng);
        s2 = skv_session_new(e2);
        for (fl = 0; fl < 2; ++fl)
            for (i = 0; i < nq; ++i) {
                skv_params p0 = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC), pm = p0;
                skv_stats sa, sb;
                p0.veto_flags = fl ? SKV_VETO_DECOY : 0;
                p0.dec_margin = -INFINITY;
                pm.veto_flags = SKV_VETO_MONDRIAN | (fl ? SKV_VETO_DECOY : 0);
                pm.dec_margin = 0.5f; /* the table entry (-inf) replaces dec_margin */
                skv_relation_check(c.eng, s1, &p0, qs + i * dr, &sa);
                skv_relation_check(e2, s2, &pm, qs + i * dr, &sb);
                if (sa.rel_veto != sb.rel_veto || sa.rel_open != sb.rel_open || sa.rel_resid != sb.rel_resid ||
                    sa.rel_best != sb.rel_best || sa.dec_best != sb.dec_best || sa.dec_margin != sb.dec_margin)
                    ++bad;
            }
        CHECK(bad == 0, "-inf / res_max >= 1 table entries switch the Mondrian checks off: %d", bad);
        skv_session_free(s1);
        skv_session_free(s2);
        skv_free(e2);
        /* +inf floor: always vetoed; NaN anywhere: refused */
        for (j = 0; j < R * SKV_VT_COLS; ++j) off[j] = c.w.vt[j];
        for (j = 0; j < R; ++j) off[j * 4 + SKV_VT_FLOOR] = INFINITY;
        e2 = skv_new(&c.w.g, &a2, &err);
        CHECK(e2 != NULL, "+inf floors accepted");
        if (e2) {
            skv_session *s3 = skv_session_new(e2);
            skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC);
            int nb = 0;
            p.veto_flags = SKV_VETO_MONDRIAN;
            for (i = 0; i < nq; ++i) {
                skv_stats st;
                skv_relation_check(e2, s3, &p, qs + i * dr, &st);
                nb += !(st.rel_veto & SKV_RV_M_FLOOR) || st.rel_open != 0;
            }
            CHECK(nb == 0, "+inf floor always vetoes: %d", nb);
            skv_session_free(s3);
            skv_free(e2);
        }
        for (j = 0; j < SKV_VT_COLS; ++j) {
            off[7 * 4 + j] = NAN;
            err = 0;
            CHECK(skv_new(&c.w.g, &a2, &err) == NULL && err == SKV_EINVAL, "NaN in the veto table (col %d) refused", j);
            off[7 * 4 + j] = c.w.vt[7 * 4 + j];
        }
        free(off);
    }
    /* parameter / geometry refusals */
    {
        skv_session *s = skv_session_new(c.eng);
        skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC);
        float *de = (float *)malloc((size_t)c.L * c.w.g.d * 4);
        int64_t e8[8];
        double s8[8];
        skv_stats st;
        skv_geom g;
        skv_arrays a2;
        int err = 0, q;
        static const int badf[4] = {8, 16, 1 << 20, -1};
        for (q = 0; q < 4; ++q) {
            p.veto_flags = badf[q];
            CHECK(skv_step(c.eng, s, &p, c.qe, c.qr, c.qm, 0, c.L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL &&
                      skv_relation_check(c.eng, s, &p, c.qr, &st) == SKV_EINVAL &&
                      skv_route_batch(c.eng, &p, 1, c.qe, 1, e8, s8, NULL, 1) == SKV_EINVAL,
                  "unknown veto flag bits %d refused", badf[q]);
        }
        p.veto_flags = 0;
        p.dec_margin = NAN;
        CHECK(skv_step(c.eng, s, &p, c.qe, c.qr, c.qm, 0, c.L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL, "NaN dec_margin");
        p.dec_margin = 0.0f;
        p.ent_margin = NAN;
        CHECK(skv_step(c.eng, s, &p, c.qe, c.qr, c.qm, 0, c.L, de, NULL, NULL, NULL, NULL, 1) == SKV_EINVAL &&
                  skv_route_batch(c.eng, &p, 1, c.qe, 1, e8, s8, NULL, 1) == SKV_EINVAL,
              "NaN ent_margin");
        CHECK(skv_session_tokens(s) == 0, "refused steps leave the session unchanged");
        g = c.w.g;
        g.n_dec = SKV_MAX_DEC + 1;
        CHECK(skv_new(&g, &c.w.a, &err) == NULL && err == SKV_EINVAL, "n_dec > SKV_MAX_DEC");
        g = c.w.g;
        g.n_dec = -1;
        CHECK(skv_new(&g, &c.w.a, &err) == NULL && err == SKV_EINVAL, "n_dec < 0");
        g = c.w.g;
        g.has_rel_veto = 2;
        CHECK(skv_new(&g, &c.w.a, &err) == NULL && err == SKV_EINVAL, "has_rel_veto 2");
        a2 = c.w.a;
        a2.dec_scale = NULL;
        CHECK(skv_new(&c.w.g, &a2, &err) == NULL && err == SKV_EINVAL, "decoys without scales");
        a2 = c.w.a;
        a2.rel_veto = NULL;
        CHECK(skv_new(&c.w.g, &a2, &err) == NULL && err == SKV_EINVAL, "has_rel_veto without a table");
        { /* geometry without decoys / table: the pointers are ignored, the flags do nothing */
            skv_engine *e0;
            g = c.w.g;
            g.n_dec = 0;
            g.has_rel_veto = 0;
            e0 = skv_new(&g, &c.w.a, &err);
            CHECK(e0 != NULL, "n_dec 0 / no table with pointers set");
            if (e0) {
                skv_session *s0 = skv_session_new(e0);
                skv_params pf = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC), pn = pf;
                int nb = 0;
                pf.veto_flags = SKV_VETO_DECOY | SKV_VETO_MONDRIAN;
                pf.dec_margin = 5.0f;
                for (i = 0; i < nq; ++i) {
                    skv_stats sa, sb;
                    skv_relation_check(e0, s0, &pf, qs + i * dr, &sa);
                    skv_relation_check(e0, s0, &pn, qs + i * dr, &sb);
                    nb += sa.dec_best != -1 || sa.dec_margin != INFINITY || sa.rel_veto != sb.rel_veto ||
                          sa.rel_open != sb.rel_open || (sa.rel_veto & ~15) != 0;
                }
                CHECK(nb == 0, "DECOY | MONDRIAN without decoys / table: no effect (%d)", nb);
                skv_session_free(s0);
                skv_free(e0);
            }
        }
        skv_session_free(s);
        free(de);
    }
    /* v3 persistence: decoys and the table round-trip; corruption of the extension is caught */
    {
        char path[512];
        skv_open_opts oo;
        skv_info info;
        skv_engine *sh;
        skv_shard_hdr h;
        int err = 0;
        uint8_t byte;
        float fv;
        uint32_t u32;
        snprintf(path, sizeof(path), "%s/skv_v2rel_%d.shard", tmpdir(), (int)getpid());
        CHECK(skv_save(c.eng, path) == SKV_OK, "save v3 with decoys + table");
        memset(&oo, 0, sizeof(oo));
        oo.verify = 1;
        oo.nthreads = 2;
        sh = skv_open(path, &oo, &info, &err);
        CHECK(sh != NULL && info.version == 3, "open v3 with decoys + table (%d)", err);
        if (sh) {
            skv_geom g;
            skv_geometry(sh, &g);
            CHECK(g.n_dec == 24 && g.has_rel_veto == 1, "v3 geometry n_dec %d veto %d", g.n_dec, g.has_rel_veto);
            for (b = 0; b < 8; ++b) bits[b] = 0;
            opened = 0;
            relcheck_sweep(&c, sh, qs, nq, bits, &opened, "v3 shard decoys+table");
            {
                skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC);
                p.veto_flags = SKV_VETO_DECOY | SKV_VETO_MONDRIAN;
                compare_engines(&c, c.eng, sh, &p, 2, "v3 shard decoys+table vs RAM");
            }
            skv_free(sh);
        }
        peek(path, 0, &h, sizeof(h));
        CHECK(h.n_ext == SKV_SHARD_NEXT && h.ext_geo[0] == 24 && h.ext_geo[1] == 1 && h.ext_len[SKV_X_REL_VETO] == R * 16,
              "v3 extension header");
        peek(path, h.ext_off[SKV_X_DEC_CODES] + 7, &byte, 1);
        byte ^= 0x40;
        poke(path, h.ext_off[SKV_X_DEC_CODES] + 7, &byte, 1);
        CHECK(open_code(path, 0) == SKV_OK && open_code(path, 1) == SKV_ECHECKSUM, "decoy code flip: found by verify");
        resign_ext(path, SKV_X_DEC_CODES);
        CHECK(open_code(path, 1) == SKV_OK, "decoy code flip re-signed: opens");
        CHECK(skv_save(c.eng, path) == SKV_OK, "re-save");
        fv = NAN;
        poke(path, h.ext_off[SKV_X_REL_VETO] + 4 * 5, &fv, 4);
        resign_ext(path, SKV_X_REL_VETO);
        CHECK(open_code(path, 0) == SKV_EFORMAT && open_code(path, 1) == SKV_EFORMAT, "NaN veto entry re-signed: refused");
        CHECK(skv_save(c.eng, path) == SKV_OK, "re-save");
        u32 = 2;
        poke(path, (int64_t)offsetof(skv_shard_hdr, version), &u32, 4);
        resign_header(path);
        CHECK(open_code(path, 0) == SKV_EFORMAT, "v3 with decoys relabelled version 2: refused");
        CHECK(skv_save(c.eng, path) == SKV_OK, "re-save");
        {
            int64_t v64 = h.ext_off[SKV_X_DEC_SCALE] + 4096;
            poke(path, (int64_t)(offsetof(skv_shard_hdr, ext_off) + 8 * SKV_X_DEC_SCALE), &v64, 8);
            resign_header(path);
            CHECK(open_code(path, 0) == SKV_EFORMAT, "shifted extension section");
            CHECK(skv_save(c.eng, path) == SKV_OK, "re-save");
            v64 = 23;
            poke(path, (int64_t)offsetof(skv_shard_hdr, ext_geo), &v64, 8);
            resign_header(path);
            CHECK(open_code(path, 0) == SKV_EFORMAT, "ext_geo n_dec mismatch");
        }
        unlink(path);
    }
    free(qs);
    free(nz);
    ctx_free(&c);
}

/* ------------------------------------------------------------------ sessions: turns and carry-over */
static void carry_codes(int64_t n, int32_t *codes, uint8_t *noent) {
    int64_t i;
    static const int32_t cp[12] = {1, 0, 3, 0, 3, 0, 2, 0, 3, 0, 3, 0};
    static const uint8_t np[12] = {0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1};
    for (i = 0; i < n; ++i) {
        codes[i] = cp[i % 12];
        noent[i] = np[i % 12];
    }
}

static void test_v2_sessions(void) {
    tctx c;
    int32_t *codes;
    uint8_t *noent;
    int q;
    if (!ctx_init_v2(&c, SKV_ENT_C6, 160, 72, 128, 1, 2, 2, 0, 0, 0, 0)) return;
    codes = (int32_t *)malloc((size_t)c.ntok * 4);
    noent = (uint8_t *)malloc((size_t)c.ntok);
    carry_codes(c.ntok, codes, noent);
    kill_pattern(&c, c.eng, 5, 0, 0);
    for (q = 0; q < 16; ++q) { /* carry streams vs the brute force (THRESH included: never carries) */
        const int rt = q % 4; /* 0 thresh, 1 latest, 2 running, 3 latest + margin */
        skv_params p = mk_params(rt == 0 ? SKV_ROUTE_THRESH : SKV_ROUTE_TOPK, rt != 2, (q & 4) ? SKV_REL_ARGMAX : SKV_REL_OFF,
                                 (q & 8) ? SKV_SIC : SKV_TOPK_TAU);
        cmpopt o;
        char tag[96];
        memset(&o, 0, sizeof(o));
        o.reset = codes;
        o.noent = noent;
        if (rt == 3) p.ent_margin = 0.1f;
        snprintf(tag, sizeof(tag), "carry q%d route%d", q, rt);
        run_compare_x(&c, &p, 1 + q % 3, 1 << (q % 3), tag, &o);
        if (q == 5) { /* + an allowed filter */
            uint8_t *m = (uint8_t *)calloc((size_t)c.w.g.n_ent + 8, 1);
            int64_t e;
            for (e = 0; e < c.w.g.n_ent; ++e) m[e] = (e % 3) != 1;
            o.allow = m;
            o.allow_mode = SKV_ALLOW_FILTER;
            run_compare_x(&c, &p, 2, 2, "carry + filter", &o);
            free(m);
        }
    }
    CHECK(cov_carried > 20, "carried tokens that fire: %ld (weak test)", (long)cov_carried);
    { /* begin_turn(s, 0) == reset_turn, bit for bit (outputs, routes, stats, counters) */
        cmp2opt o;
        int32_t *c2 = (int32_t *)malloc((size_t)c.ntok * 4);
        int64_t i;
        skv_params p = mk_params(SKV_ROUTE_TOPK, 0, SKV_REL_ARGMAX, SKV_SIC);
        for (i = 0; i < c.ntok; ++i) c2[i] = i % 11 == 0 ? 1 : (i % 3 == 0 ? 2 : 0);
        memset(&o, 0, sizeof(o));
        o.stats = 1;
        o.reset = c2;
        compare_two(&c, c.eng, &p, c.eng, &p, 3, 2, "begin_turn(0) == reset_turn", &o);
        free(c2);
    }
    { /* explicit carry semantics */
        const int32_t d = c.w.g.d, L = c.L, dg = c.w.g.d_gate, dr = c.w.g.d_rel;
        skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_SIC);
        skv_session *a = skv_session_new(c.eng), *b = skv_session_new(c.eng);
        p.tau_e = 0.3f;
        float *da = (float *)malloc((size_t)L * d * 4), *db = (float *)malloc((size_t)L * d * 4);
        int64_t ra[64 * 4], rb[64 * 4], ids[8], ids2[8], i, done = 0, t0 = -1;
        double wa[64 * 4], wb[64 * 4], sc[8];
        int32_t na[4], nb[4], cr = -1, n, n2;
        skv_stats st;
        skv_session_set_top_k_entities(a, 2);
        skv_session_set_top_k_entities(b, 2);
        for (i = 0; i < c.ntok && t0 < 0; ++i) { /* a token that routes two entities */
            skv_session_reset(a);
            skv_step(c.eng, a, &p, c.qe + i * dg, NULL, c.qm, 0, L, da, NULL, NULL, NULL, NULL, 1);
            if (skv_session_routes(a, NULL, NULL, 0) == 2) t0 = i;
        }
        CHECK(t0 >= 0, "a two-route token exists");
        if (t0 >= 0) {
            skv_session_reset(a);
            skv_step(c.eng, a, &p, c.qe + t0 * dg, NULL, c.qm, 0, L, da, NULL, NULL, NULL, NULL, 1);
            skv_step(c.eng, b, &p, c.qe + t0 * dg, NULL, c.qm, 0, L, db, NULL, NULL, NULL, NULL, 1);
            n = skv_session_routes(b, ids, sc, 8);
            CHECK(skv_session_begin_turn(a, 1) == SKV_OK && skv_session_turn(a) == 1, "begin_turn(1)");
            CHECK(skv_session_routes(a, NULL, NULL, 0) == 0, "the new turn has no routes of its own");
            n2 = skv_session_top_entities(a, ids2, NULL, 8, &cr);
            CHECK(n2 == n && cr == 1 && memcmp(ids, ids2, (size_t)n * 8) == 0, "top_entities: carried routes");
            CHECK(skv_session_get_top_entities(a, ids2, 1) == 1 && ids2[0] == ids[0], "get_top_entities k=1");
            CHECK(skv_session_top_entities(a, NULL, NULL, 0, NULL) == 0 && skv_session_top_entities(a, ids2, NULL, -1, NULL) == SKV_EINVAL &&
                      skv_session_top_entities(NULL, ids2, NULL, 1, NULL) == SKV_EINVAL && skv_session_begin_turn(NULL, 1) == SKV_EINVAL,
                  "top_entities / begin_turn arguments");
            for (i = 0; i < 4; ++i) { /* pronoun tokens read the carried routes = a session still holding them */
                const int64_t tk = (t0 + 1 + i) % c.ntok;
                skv_step(c.eng, a, &p, NULL, c.qr + tk * dr, c.qm + tk * L * d, 0, L, da, ra, wa, na, &st, 1 + (int)i % 2);
                skv_step(c.eng, b, &p, NULL, c.qr + tk * dr, c.qm + tk * L * d, 0, L, db, rb, wb, nb, NULL, 1);
                CHECK(st.ent_carried == 1 && st.n_open == 0 && st.route_ent == -1, "carried stats");
                {
                    int32_t l2, t2, same = memcmp(da, db, (size_t)L * d * 4) == 0 && memcmp(na, nb, (size_t)L * 4) == 0;
                    for (l2 = 0; same && l2 < L; ++l2)
                        for (t2 = 0; t2 < na[l2]; ++t2)
                            same &= ra[l2 * 3 + t2] == rb[l2 * 3 + t2] && wa[l2 * 3 + t2] == wb[l2 * 3 + t2];
                    CHECK(same, "carried outputs == a session holding the routes");
                }
                done += nf_sum(na, L);
                if (i == 1) { /* chained empty turns keep carrying */
                    skv_session_begin_turn(a, 1);
                    n2 = skv_session_top_entities(a, ids2, NULL, 8, &cr);
                    CHECK(n2 == n && cr == 1 && memcmp(ids, ids2, (size_t)n * 8) == 0, "chained empty turn keeps the carry");
                }
            }
            CHECK(done > 0, "carried pronoun tokens fire");
            /* a token that routes drops the carry */
            skv_step(c.eng, a, &p, c.qe + t0 * dg, NULL, c.qm, 0, L, da, NULL, NULL, NULL, &st, 1);
            n2 = skv_session_top_entities(a, ids2, NULL, 8, &cr);
            CHECK(st.ent_carried == 0 && cr == 0 && n2 == skv_session_routes(a, NULL, NULL, 0) && n2 > 0, "routing drops the carry");
            skv_session_begin_turn(a, 1);
            skv_session_begin_turn(a, 0);
            CHECK(skv_session_top_entities(a, ids2, NULL, 8, &cr) == 0 && cr == 0, "begin_turn(0) drops the carry");
            skv_step(c.eng, a, &p, NULL, c.qr, c.qm, 0, L, da, NULL, NULL, na, &st, 1);
            CHECK(st.ent_carried == 0 && nf_sum(na, L) == 0, "nothing read without routes or carry");
            skv_session_begin_turn(a, 1);
            skv_session_reset(a);
            CHECK(skv_session_top_entities(a, ids2, NULL, 8, &cr) == 0 && skv_session_turn(a) == 0, "reset drops the carry");
        }
        { /* THRESH never carries */
            skv_params pt = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_OFF, SKV_SIC);
            skv_session_reset(a);
            pt.tau_e = 0.3f;
            skv_step(c.eng, a, &pt, c.qe, NULL, c.qm, 0, L, da, NULL, NULL, NULL, &st, 1);
            CHECK(st.n_open > 0, "thresh opens");
            skv_session_begin_turn(a, 1);
            skv_step(c.eng, a, &pt, NULL, c.qr, c.qm, 0, L, da, NULL, NULL, na, &st, 1);
            CHECK(st.ent_carried == 0 && st.n_open == 0 && nf_sum(na, L) == 0 &&
                      skv_session_top_entities(a, ids2, NULL, 8, &cr) == 0,
                  "THRESH never carries");
        }
        skv_session_free(a);
        skv_session_free(b);
        free(da);
        free(db);
    }
    { /* bench_tokens reset code 3 == begin_turn(1) */
        const int32_t d = c.w.g.d, L = c.L, dg = c.w.g.d_gate, dr = c.w.g.d_rel;
        const int64_t n = c.ntok;
        skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC);
        int64_t *ns = (int64_t *)malloc((size_t)n * 8), *rows = (int64_t *)malloc((size_t)n * L * 3 * 8), i;
        int32_t *nf = (int32_t *)malloc((size_t)n * L * 4), *timed = (int32_t *)calloc((size_t)n, 4), bad = 0;
        double *wt = (double *)malloc((size_t)n * L * 3 * 8);
        float *dl = (float *)malloc((size_t)n * L * d * 4), *dm = (float *)malloc((size_t)L * d * 4);
        skv_session *s = skv_session_new(c.eng);
        CHECK(skv_bench_tokens(c.eng, &p, n, c.qe, c.qr, c.qm, 0, L, codes, timed, 0, 0, 2, 1, ns, nf, rows, wt, dl, NULL) ==
                  SKV_OK,
              "bench_tokens with carry codes");
        skv_session_set_top_k_entities(s, 2);
        for (i = 0; i < n; ++i) {
            int64_t rr[64 * 4];
            double ww[64 * 4];
            int32_t nn[4];
            if (codes[i] == 1) skv_session_reset(s);
            if (codes[i] == 2) skv_session_reset_turn(s);
            if (codes[i] == 3) skv_session_begin_turn(s, 1);
            skv_step(c.eng, s, &p, c.qe + i * dg, c.qr + i * dr, c.qm + i * L * d, 0, L, dm, rr, ww, nn, NULL, 1);
            bad += memcmp(dm, dl + i * L * d, (size_t)L * d * 4) != 0 || memcmp(nn, nf + i * L, (size_t)L * 4) != 0;
        }
        CHECK(bad == 0, "bench_tokens code 3 == step loop with begin_turn(1): %d", bad);
        skv_session_free(s);
        free(ns); free(rows); free(nf); free(timed); free(wt); free(dl); free(dm);
    }
    free(codes);
    free(noent);
    ctx_free(&c);
}

/* ------------------------------------------------------------------ compaction + rebind */
static int file_equal(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int eq = fa && fb;
    while (eq) {
        uint8_t ba[65536], bb[65536];
        const size_t na = fread(ba, 1, sizeof(ba), fa), nb = fread(bb, 1, sizeof(bb), fb);
        if (na != nb || memcmp(ba, bb, na) != 0) eq = 0;
        if (na == 0) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return eq;
}

static skv_params cparams(int v, skv_engine *e) {
    skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_ARGMAX, SKV_SIC);
    switch (v) {
    case 0: break;
    case 1: p = mk_params(SKV_ROUTE_TOPK, 0, SKV_REL_INSTANT, SKV_TOPK_TAU); break;
    case 2: p = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_OFF, SKV_SIC); break;
    case 3: p.nprobe1 = 2; p.nprobe2 = 3; p.tau_c1 = 0.1f; p.veto_flags = SKV_VETO_DECOY | SKV_VETO_MONDRIAN; break;
    case 4: p.ent_margin = 0.08f; p.veto_flags = SKV_VETO_DECOY; p.dec_margin = 0.1f; break;
    case 5: p = mk_params(SKV_ROUTE_TOPK, 0, SKV_REL_ARGMAX, SKV_SIC); p.ent_margin = 0.05f; p.veto_flags = SKV_VETO_SHADOW; break;
    case 6: p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_TOPK_TAU); p.gated = 0; break;
    case 7: skv_params_use_preset(e, SKV_PRESET_FAST, &p); p.veto_flags = SKV_VETO_MONDRIAN; break;
    case 8: p = mk_params(SKV_ROUTE_THRESH, 0, SKV_REL_ARGMAX, SKV_TOPK_TAU); p.k = 5; p.veto_flags = SKV_VETO_MONDRIAN; break;
    default:
        p.veto_flags = SKV_VETO_DECOY | SKV_VETO_MONDRIAN | SKV_VETO_SHADOW;
        p.rel_margin = 0.03f;
        p.res_max = 0.85f;
        p.tau_e = 0.45f;
        break;
    }
    return p;
}
#define N_CPARAMS 10

/* one compaction configuration: cfg bits pick the entity format, IVF, source, tombstone pattern */
static void compaction_case(int cfg) {
    const int fmt = (cfg & 1) ? SKV_ENT_BF16 : SKV_ENT_C6, ivf = !(cfg & 2), pat = (cfg >> 2) % 5;
    const int mm = (cfg / 20) & 1, v2x = cfg % 3 != 0, L = (cfg % 4 == 3) ? 3 : 2;
    tctx c;
    char src_path[512], dst[512], dst2[512], dst3[512], tag[160];
    skv_engine *src, *ce = NULL;
    skv_compact_opts co;
    skv_compact_info inf;
    skv_open_opts oo;
    skv_info info;
    int64_t *fmap, *emap, *fmap2, *emap2, F, E, f, en, nlive = 0, elive = 0, prev;
    int err = 0, rc, v, bad;
    uint8_t *dm;
    if (!ctx_init_v2(&c, fmt, 140, 48, 128, ivf, L, 2, v2x ? 20 : 0, v2x, (cfg % 5 == 1) ? 4 : 0, 1)) return;
    F = c.w.g.n_facts;
    E = c.w.g.n_ent;
    snprintf(src_path, sizeof(src_path), "%s/skv_cmp_%d_%d.src.shard", tmpdir(), (int)getpid(), cfg);
    snprintf(dst, sizeof(dst), "%s/skv_cmp_%d_%d.dst.shard", tmpdir(), (int)getpid(), cfg);
    snprintf(dst2, sizeof(dst2), "%s/skv_cmp_%d_%d.dst2.shard", tmpdir(), (int)getpid(), cfg);
    snprintf(dst3, sizeof(dst3), "%s/skv_cmp_%d_%d.dst3.shard", tmpdir(), (int)getpid(), cfg);
    if (ivf) {
        skv_preset pf = {1, 2, 0.99f, 0.995f};
        skv_set_preset(c.eng, SKV_PRESET_FAST, &pf);
    }
    dm = (uint8_t *)calloc((size_t)F, 1);
    for (f = 0; f < F; ++f) {
        switch (pat) {
        case 0: break;
        case 1: dm[f] = rnd() % 5 == 0; break;
        case 2: dm[f] = rnd() % 5 < 3; break;
        case 3: dm[f] = f != F / 2; break;
        default: dm[f] = rnd() % 10 == 0 || c.w.fent[f] % 9 == 4; break;
        }
    }
    src = c.eng;
    if (mm) { /* mmap source: tombstones stored in the shard (odd cfg) or applied in memory */
        if (cfg & 4)
            for (f = 0; f < F; ++f)
                if (dm[f]) skv_tombstone_fact(c.eng, f);
        CHECK(skv_save(c.eng, src_path) == SKV_OK, "cmp%d save source", cfg);
        memset(&oo, 0, sizeof(oo));
        oo.verify = 1;
        src = skv_open(src_path, &oo, &info, &err);
        CHECK(src != NULL, "cmp%d open source (%d)", cfg, err);
        if (!src) {
            free(dm);
            ctx_free(&c);
            return;
        }
        if (!(cfg & 4))
            for (f = 0; f < F; ++f)
                if (dm[f]) skv_tombstone_fact(src, f);
    } else {
        for (f = 0; f < F; ++f)
            if (dm[f]) skv_tombstone_fact(src, f);
    }
    for (f = 0; f < F; ++f) {
        c.dead[f] = dm[f];
        nlive += !dm[f];
    }
    for (en = 0; en < E; ++en) {
        int live = 0;
        for (f = c.w.eoff[en]; f < c.w.eoff[en + 1]; ++f) live |= !dm[f];
        elive += live;
    }
    { /* live-only routing on the source vs the brute force (one mode) */
        skv_engine *keep = c.eng;
        skv_params p = mk_params(SKV_ROUTE_TOPK, cfg & 1, SKV_REL_ARGMAX, SKV_SIC);
        p.veto_flags = v2x ? SKV_VETO_DECOY | SKV_VETO_MONDRIAN : 0;
        snprintf(tag, sizeof(tag), "cmp%d source vs brute force", cfg);
        c.eng = src;
        run_compare(&c, &p, 2, 1 + cfg % 3, tag);
        c.eng = keep;
    }
    fmap = (int64_t *)malloc((size_t)F * 8);
    emap = (int64_t *)malloc((size_t)E * 8);
    fmap2 = (int64_t *)malloc((size_t)F * 8);
    emap2 = (int64_t *)malloc((size_t)E * 8);
    memset(&co, 0, sizeof(co));
    co.verify_dst = 1;
    co.compare_rows = 1;
    co.nthreads = 1 + cfg % 3;
    rc = skv_compact(src, dst, &co, &inf, fmap, emap);
    CHECK(rc == SKV_OK, "cmp%d compact: %d", cfg, rc);
    if (rc == SKV_OK) {
        CHECK(inf.src_facts == F && inf.src_ent == E && inf.dst_facts == nlive && inf.dst_ent == elive &&
                  inf.removed_facts == F - nlive && inf.removed_ent == E - elive && inf.rows_compared > 0 &&
                  inf.row_mismatches == 0 && inf.dst_bytes == fsize(dst) && inf.src_bytes > 0,
              "cmp%d info (facts %ld->%ld ent %ld->%ld rows %ld bad %ld)", cfg, (long)inf.src_facts, (long)inf.dst_facts,
              (long)inf.src_ent, (long)inf.dst_ent, (long)inf.rows_compared, (long)inf.row_mismatches);
        memset(&oo, 0, sizeof(oo));
        oo.verify = 1;
        oo.nthreads = 2;
        ce = skv_open(dst, &oo, &info, &err);
        CHECK(ce != NULL && info.version == 3 && info.n_dead == 0 && info.verified == 1, "cmp%d open compacted (%d)", cfg,
              err);
    }
    if (ce) {
        skv_geom g0, g1;
        skv_preset p0, p1;
        int64_t nf = -1, ne = -1, nd = -1;
        skv_geometry(src, &g0);
        skv_geometry(ce, &g1);
        CHECK(g1.n_facts == nlive && g1.n_ent == elive && g1.view_shift == 0 && g1.d == g0.d && g1.d_gate == g0.d_gate &&
                  g1.n_layers == g0.n_layers && g1.n_arena == g0.n_arena && g1.ent_fmt == g0.ent_fmt &&
                  g1.n_rel == g0.n_rel && g1.n_coarse == g0.n_coarse && g1.n_fine == g0.n_fine && g1.n_dec == g0.n_dec &&
                  g1.has_rel_veto == g0.has_rel_veto && g1.w_rank == g0.w_rank,
              "cmp%d compacted geometry", cfg);
        skv_counts(ce, &nf, &ne, &nd);
        CHECK(nf == nlive && ne == elive && nd == 0, "cmp%d counts", cfg);
        bad = 0;
        for (v = 0; v < SKV_N_PRESETS; ++v) {
            skv_get_preset(src, v, &p0);
            skv_get_preset(ce, v, &p1);
            bad += memcmp(&p0, &p1, sizeof(p0)) != 0;
        }
        CHECK(bad == 0, "cmp%d presets kept", cfg);
        /* maps: monotone, dense, consistent with the fact table and the live counts */
        bad = 0;
        prev = -1;
        for (f = 0; f < F; ++f) {
            if (dm[f]) {
                bad += fmap[f] != -1;
            } else {
                int64_t ent = -1;
                int32_t rel = -1;
                bad += fmap[f] != prev + 1;
                prev = fmap[f];
                if (skv_fact_info(ce, fmap[f], &ent, &rel) != SKV_OK || ent != emap[c.w.fent[f]] || rel != c.w.frel[f]) ++bad;
            }
        }
        bad += prev != nlive - 1;
        prev = -1;
        for (en = 0; en < E; ++en) {
            int64_t live = 0;
            for (f = c.w.eoff[en]; f < c.w.eoff[en + 1]; ++f) live += !dm[f];
            if (live == 0) {
                bad += emap[en] != -1;
            } else {
                bad += emap[en] != prev + 1 || skv_entity_live(ce, emap[en]) != live || skv_entity_live(src, en) != live;
                prev = emap[en];
            }
        }
        CHECK(bad == 0, "cmp%d fact / entity maps: %d", cfg, bad);
        /* token streams: bit-identical, ids mapped */
        for (v = 0; v < N_CPARAMS; ++v) {
            cmp2opt o;
            skv_params pa = cparams(v, src), pb = cparams(v, ce);
            memset(&o, 0, sizeof(o));
            o.fmap = fmap;
            o.emap = emap;
            o.stats = 1;
            snprintf(tag, sizeof(tag), "cmp%d (fmt %d ivf %d pat %d mmap %d v2 %d L%d) params %d", cfg, fmt, ivf, pat, mm,
                     v2x, L, v);
            compare_two(&c, src, &pa, ce, &pb, 1 + v % 3, 1 + (v + cfg) % 3, tag, &o);
        }
        /* rebind: a session moved mid-stream to the compacted engine continues bit-identically */
        if (cfg % 2 == 0 || pat == 4) {
            int32_t *codes = (int32_t *)malloc((size_t)c.ntok * 4);
            uint8_t *noent = (uint8_t *)malloc((size_t)c.ntok), *am = (uint8_t *)calloc((size_t)E + 8, 1);
            int q;
            carry_codes(c.ntok, codes, noent);
            for (en = 0; en < E; ++en) am[en] = (en % 4) != 2;
            for (q = 0; q < 4; ++q) {
                cmp2opt o;
                skv_params p = cparams(q == 3 ? 2 : (q == 2 ? 4 : q), src);
                memset(&o, 0, sizeof(o));
                o.fmap = fmap;
                o.emap = emap;
                o.n_emap = E;
                o.stats = 1;
                o.rebind_at = 5 + q * 7;
                if (q >= 1) {
                    o.reset = codes;
                    o.noent = noent;
                }
                if (q == 2 || q == 3) {
                    o.allow = am;
                    o.n_allow = E;
                    o.allow_mode = q == 2 ? SKV_ALLOW_FILTER : SKV_ALLOW_ONLY;
                }
                snprintf(tag, sizeof(tag), "cmp%d rebind q%d at %ld", cfg, q, (long)o.rebind_at);
                compare_two(&c, src, &p, ce, &p, 1 + q % 3, 1 + q % 2, tag, &o);
            }
            free(codes);
            free(noent);
            free(am);
        }
        /* compacting the compacted shard: identity maps, byte-identical file */
        rc = skv_compact(ce, dst2, NULL, &inf, fmap2, emap2);
        CHECK(rc == SKV_OK && inf.removed_facts == 0 && inf.removed_ent == 0 && inf.row_mismatches == 0, "cmp%d recompact %d",
              cfg, rc);
        if (rc == SKV_OK) {
            bad = 0;
            for (f = 0; f < nlive; ++f) bad += fmap2[f] != f;
            for (en = 0; en < elive; ++en) bad += emap2[en] != en;
            CHECK(bad == 0 && file_equal(dst, dst2), "cmp%d recompact: identity maps, identical bytes", cfg);
        }
        /* skv_compact_shard(_ex) from a shard with stored tombstones == skv_compact of the engine */
        if (mm && (cfg & 4)) {
            skv_compact_opts o2;
            memset(&o2, 0, sizeof(o2));
            o2.verify_src = 1;
            o2.verify_dst = 1;
            o2.compare_rows = 1;
            o2.nthreads = 2;
            rc = skv_compact_shard_ex(src_path, dst3, &o2, &inf, fmap2, emap2);
            CHECK(rc == SKV_OK && inf.row_mismatches == 0 && file_equal(dst, dst3) &&
                      memcmp(fmap, fmap2, (size_t)F * 8) == 0 && memcmp(emap, emap2, (size_t)E * 8) == 0,
                  "cmp%d compact_shard_ex == compact (%d)", cfg, rc);
            unlink(dst3);
            CHECK(skv_compact_shard(src_path, dst3) == SKV_OK && file_equal(dst, dst3), "cmp%d compact_shard", cfg);
            unlink(dst3);
        }
        skv_free(ce);
    }
    unlink(dst);
    unlink(dst2);
    if (mm) {
        skv_free(src);
        unlink(src_path);
    }
    CHECK(count_tmp(tmpdir(), "skv_cmp_") == 0, "cmp%d: no temporary files left", cfg);
    free(dm);
    free(fmap);
    free(emap);
    free(fmap2);
    free(emap2);
    ctx_free(&c);
}

static void compaction_refusals(void) {
    tctx c;
    char path[512], p2[512];
    int64_t f, F;
    int err = 0;
    snprintf(path, sizeof(path), "%s/skv_cmpref_%d.shard", tmpdir(), (int)getpid());
    snprintf(p2, sizeof(p2), "%s/skv_cmpref_%d.b.shard", tmpdir(), (int)getpid());
    /* layer views */
    if (ctx_init_v2(&c, SKV_ENT_C6, 60, 8, 128, 1, 3, 1, 0, 0, 0, 0)) {
        CHECK(c.w.g.view_shift != 0 && skv_compact(c.eng, path, NULL, NULL, NULL, NULL) == SKV_ESTATE,
              "compaction refuses layer views");
        ctx_free(&c);
    }
    if (!ctx_init_v2(&c, SKV_ENT_C6, 80, 40, 128, 1, 2, 2, 8, 1, 0, 0)) return;
    F = c.w.g.n_facts;
    CHECK(skv_compact(NULL, path, NULL, NULL, NULL, NULL) == SKV_EINVAL && skv_compact(c.eng, NULL, NULL, NULL, NULL, NULL) == SKV_EINVAL &&
              skv_compact(c.eng, "", NULL, NULL, NULL, NULL) == SKV_EINVAL &&
              skv_compact_shard(NULL, path) == SKV_EINVAL && skv_compact_shard(path, NULL) == SKV_EINVAL,
          "compact NULL arguments");
    CHECK(skv_compact(c.eng, "/nonexistent-dir-skv/x.shard", NULL, NULL, NULL, NULL) == SKV_EIO, "compact into a missing dir");
    CHECK(skv_compact_shard("/nonexistent-dir-skv/x.shard", path) == SKV_EIO, "compact_shard missing source");
    /* every fact dead */
    for (f = 0; f < F; ++f) skv_tombstone_fact(c.eng, f);
    CHECK(skv_compact(c.eng, path, NULL, NULL, NULL, NULL) == SKV_ESTATE, "compaction refuses an all-dead bank");
    for (f = 0; f < F; ++f) skv_restore_fact(c.eng, f);
    /* compact onto its own (mapped) source path: the old mapping keeps working */
    CHECK(skv_save(c.eng, path) == SKV_OK, "save own-path source");
    {
        skv_open_opts oo;
        skv_engine *s;
        memset(&oo, 0, sizeof(oo));
        oo.verify = 1;
        s = skv_open(path, &oo, NULL, &err);
        CHECK(s != NULL, "open own-path source");
        if (s) {
            const int32_t d = c.w.g.d, L = c.L, dg = c.w.g.d_gate, dr = c.w.g.d_rel;
            skv_params p = cparams(4, s);
            uint64_t h1 = 0, h2 = 0;
            int64_t *fm = (int64_t *)malloc((size_t)F * 8), *em = (int64_t *)malloc((size_t)c.w.g.n_ent * 8), i;
            float *de = (float *)malloc((size_t)L * d * 4);
            int pass;
            skv_compact_info inf;
            for (f = 0; f < F; f += 3) {
                skv_tombstone_fact(s, f);
                c.dead[f] = 1;
            }
            for (pass = 0; pass < 2; ++pass) {
                skv_session *ss = skv_session_new(s);
                uint64_t h = 1;
                skv_session_set_top_k_entities(ss, 2);
                for (i = 0; i < c.ntok; ++i) {
                    skv_step(s, ss, &p, c.qe + i * dg, c.qr + i * dr, c.qm + i * L * d, 0, L, de, NULL, NULL, NULL, NULL, 1);
                    h = h * 1099511628211ULL ^ skv_xxh64(de, (size_t)L * d * 4, 0);
                }
                skv_session_free(ss);
                if (pass == 0) {
                    h1 = h;
                    CHECK(skv_compact(s, path, NULL, &inf, fm, em) == SKV_OK && inf.row_mismatches == 0,
                          "compact onto the source's own path");
                } else {
                    h2 = h;
                }
            }
            CHECK(h1 == h2 && skv_verify(s, 2) == SKV_OK, "the old mapping keeps working after the rename");
            {
                skv_engine *n = skv_open(path, &oo, NULL, &err);
                CHECK(n != NULL, "open the compacted own-path shard");
                if (n) {
                    cmp2opt o;
                    memset(&o, 0, sizeof(o));
                    o.fmap = fm;
                    o.emap = em;
                    o.stats = 1;
                    compare_two(&c, s, &p, n, &p, 2, 1, "own-path compaction", &o);
                    skv_free(n);
                }
            }
            free(fm);
            free(em);
            free(de);
            skv_free(s);
        }
    }
    unlink(path);
    /* appended facts / entities */
    CHECK(skv_reserve_append(c.eng, 4, 2) == SKV_OK, "reserve");
    CHECK(skv_compact(c.eng, p2, NULL, NULL, NULL, NULL) == SKV_OK, "reserved but nothing appended: compacts");
    unlink(p2);
    {
        float *key = (float *)malloc((size_t)c.w.g.d_gate * 4);
        rand_unit(key, c.w.g.d_gate);
        CHECK(skv_append_entity(c.eng, key) == c.w.g.n_ent, "append entity");
        CHECK(skv_compact(c.eng, p2, NULL, NULL, NULL, NULL) == SKV_ESTATE, "compaction refuses appended entities");
        free(key);
    }
    ctx_free(&c);
    if (ctx_init_v2(&c, SKV_ENT_C6, 40, 8, 128, 1, 2, 2, 0, 0, 0, 0)) {
        const int64_t nk = (int64_t)c.L * c.w.g.kpf * c.w.g.d;
        float *kv = (float *)calloc((size_t)nk, 4);
        int64_t j;
        for (j = 0; j < c.L * c.w.g.kpf; ++j) rand_unit(kv + j * c.w.g.d, c.w.g.d);
        skv_reserve_append(c.eng, 2, 0);
        CHECK(skv_append_fact(c.eng, 1, 0, kv, kv) == c.w.g.n_facts, "append fact");
        CHECK(skv_compact(c.eng, p2, NULL, NULL, NULL, NULL) == SKV_ESTATE, "compaction refuses appended facts");
        free(kv);
        ctx_free(&c);
    }
    CHECK(count_tmp(tmpdir(), "skv_cmpref_") == 0, "refusals: no temporary files left");
}

static void test_v2_compaction(void) {
    int cfg;
    for (cfg = 0; cfg < 40; ++cfg) compaction_case(cfg);
    compaction_refusals();
    { /* rebind arguments */
        tctx c;
        if (ctx_init_v2(&c, SKV_ENT_C6, 60, 8, 128, 1, 2, 2, 0, 0, 0, 0)) {
            skv_session *s = skv_session_new(c.eng);
            skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_SIC);
            float *de = (float *)malloc((size_t)c.L * c.w.g.d * 4);
            int64_t *bigmap = (int64_t *)malloc((size_t)c.w.g.n_ent * 8), e, r0[8];
            int32_t n0;
            skv_session_set_top_k_entities(s, 2);
            p.tau_e = 0.3f;
            skv_step(c.eng, s, &p, c.qe, NULL, c.qm, 0, c.L, de, NULL, NULL, NULL, NULL, 1);
            n0 = skv_session_routes(s, r0, NULL, 8);
            CHECK(n0 > 0, "rebind: routes exist");
            for (e = 0; e < c.w.g.n_ent; ++e) bigmap[e] = c.w.g.n_ent + 5;
            CHECK(skv_session_rebind(s, c.eng, bigmap, c.w.g.n_ent) == SKV_ERANGE && skv_session_routes(s, NULL, NULL, 0) == n0,
                  "rebind with an out-of-range map refused, session unchanged");
            CHECK(skv_session_rebind(NULL, c.eng, NULL, 0) == SKV_EINVAL && skv_session_rebind(s, NULL, NULL, 0) == SKV_EINVAL &&
                      skv_session_rebind(s, c.eng, bigmap, -1) == SKV_EINVAL,
                  "rebind bad arguments");
            for (e = 0; e < c.w.g.n_ent; ++e) bigmap[e] = e;
            CHECK(skv_session_rebind(s, c.eng, bigmap, c.w.g.n_ent) == SKV_OK && skv_session_routes(s, NULL, NULL, 0) == n0,
                  "rebind with the identity map keeps the routes");
            CHECK(skv_session_rebind(s, c.eng, NULL, 0) == SKV_OK && skv_session_routes(s, NULL, NULL, 0) == 0 &&
                      skv_session_get_top_k_entities(s) == 2 && skv_session_tokens(s) == 1,
                  "rebind without a map clears the routes, keeps settings / counters");
            skv_session_free(s);
            free(de);
            free(bigmap);
            ctx_free(&c);
        }
    }
}

/* ------------------------------------------------------------------ live handle */
typedef struct {
    skv_live *lv;
    skv_engine *ne;
    int rc, done;
    int64_t gen;
} swap_arg;

static void *swap_thread(void *arg) {
    swap_arg *a = (swap_arg *)arg;
    a->rc = skv_live_swap(a->lv, a->ne, &a->gen);
    __atomic_store_n(&a->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static void test_v2_live(void) {
    tctx c;
    skv_engine *e1, *e2, *e3, *got;
    skv_live *lv;
    int err = 0;
    int32_t s0, s1, s2;
    int64_t gen = -1;
    if (!ctx_init_v2(&c, SKV_ENT_C6, 60, 8, 128, 1, 2, 2, 0, 0, 0, 0)) return;
    e1 = skv_new(&c.w.g, &c.w.a, &err);
    e2 = skv_new(&c.w.g, &c.w.a, &err);
    e3 = skv_new(&c.w.g, &c.w.a, &err);
    CHECK(skv_live_new(NULL, 2, &err) == NULL && err == SKV_EINVAL, "live_new NULL engine");
    CHECK(skv_live_new(e1, 0, &err) == NULL && err == SKV_EINVAL, "live_new 0 readers");
    lv = skv_live_new(e1, 2, &err);
    CHECK(lv != NULL && err == SKV_OK && skv_live_gen(lv) == 0, "live_new");
    if (!lv) return;
    s0 = skv_live_slot(lv);
    s1 = skv_live_slot(lv);
    s2 = skv_live_slot(lv);
    CHECK(s0 == 0 && s1 == 1 && s2 == SKV_EFULL, "slots %d %d %d (exhaustion -> SKV_EFULL)", s0, s1, s2);
    got = skv_live_acquire(lv, s0, &gen);
    CHECK(got == e1 && gen == 0, "acquire gen 0");
    skv_live_release(lv, s0);
    CHECK(skv_live_acquire(lv, 5, &gen) == NULL && skv_live_acquire(lv, -1, &gen) == NULL && skv_live_acquire(NULL, 0, &gen) == NULL,
          "acquire bad slot");
    CHECK(skv_live_swap(lv, e1, &gen) == SKV_EINVAL && skv_live_gen(lv) == 0, "swap with the same engine refused");
    CHECK(skv_live_swap(lv, NULL, &gen) == SKV_EINVAL && skv_live_swap(NULL, e2, &gen) == SKV_EINVAL, "swap NULL");
    CHECK(skv_live_swap(lv, e2, &gen) == SKV_OK && gen == 1 && skv_live_gen(lv) == 1, "swap -> gen 1 (old engine freed)");
    got = skv_live_acquire(lv, s1, &gen);
    CHECK(got == e2 && gen == 1, "acquire after swap");
    { /* a pinned reader holds the swapper back until it releases */
        swap_arg a;
        pthread_t th;
        struct timespec nap = {0, 30000000};
        skv_session *s = skv_session_new(got);
        skv_params p = mk_params(SKV_ROUTE_TOPK, 1, SKV_REL_OFF, SKV_SIC);
        float *de = (float *)malloc((size_t)c.L * c.w.g.d * 4);
        memset(&a, 0, sizeof(a));
        a.lv = lv;
        a.ne = e3;
        pthread_create(&th, NULL, swap_thread, &a);
        nanosleep(&nap, NULL);
        CHECK(__atomic_load_n(&a.done, __ATOMIC_ACQUIRE) == 0, "swap waits for the pinned reader");
        CHECK(skv_step(got, s, &p, c.qe, NULL, c.qm, 0, c.L, de, NULL, NULL, NULL, NULL, 1) == SKV_OK,
              "the pinned engine still serves");
        skv_session_free(s);
        free(de);
        skv_live_release(lv, s1);
        pthread_join(th, NULL);
        CHECK(a.rc == SKV_OK && a.gen == 2 && skv_live_gen(lv) == 2, "swap completes after release");
    }
    got = skv_live_acquire(lv, s0, &gen);
    CHECK(got == e3 && gen == 2, "acquire gen 2");
    skv_live_release(lv, s0);
    skv_live_unslot(lv, s1);
    CHECK(skv_live_slot(lv) == 1, "unslot frees the slot");
    CHECK(skv_live_gen(NULL) == SKV_EINVAL && skv_live_slot(NULL) == SKV_EINVAL, "live NULL");
    skv_live_release(NULL, 0);
    skv_live_unslot(NULL, 0);
    skv_live_free(lv); /* frees e3 */
    skv_live_free(NULL);
    ctx_free(&c);
}

static void test_v2_all(void) {
    test_v2_margin();
    test_v2_allow();
    test_v2_relveto();
    test_v2_sessions();
    test_v2_compaction();
    test_v2_live();
    printf("v2 coverage: %ld margin vetoes (+%ld shadow), %ld carried firing tokens, veto bits", (long)cov_ent_veto,
           (long)cov_ent_shadow, (long)cov_carried);
    {
        int b;
        for (b = 0; b < 8; ++b) printf(" %ld", (long)cov_rv_bits[b]);
    }
    printf("\n");
    CHECK(cov_ent_veto > 50 && cov_ent_shadow > 20, "margin gate comparisons are not vacuous");
    CHECK(cov_rv_bits[4] > 10 && cov_rv_bits[5] > 10 && cov_rv_bits[6] > 10 && cov_rv_bits[7] > 0,
          "decoy / Mondrian step comparisons are not vacuous");
}
