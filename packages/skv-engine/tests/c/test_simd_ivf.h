/* test_simd_ivf.h: C unit tests for fused c6 SIMD dot products (scalar / AVX2 / AVX-512)
 * and the standalone zero-copy mmap 2-level coarse-centroid c6 IVF index (SKVIVF01).
 * Included by test_engine.c. */
#ifndef TEST_SIMD_IVF_H
#define TEST_SIMD_IVF_H

static void test_c6_fused_simd_dim(int32_t d, int32_t n) {
    const int32_t G = d / 64;
    float *x = (float *)malloc((size_t)n * (size_t)d * sizeof(float));
    float *qf = (float *)malloc((size_t)d * sizeof(float));
    double *qd = (double *)malloc((size_t)d * sizeof(double));
    uint8_t *codes = (uint8_t *)malloc((size_t)n * (size_t)(d / 2));
    uint16_t *hs = (uint16_t *)malloc((size_t)n * (size_t)G * sizeof(uint16_t));
    float *u = (float *)malloc((size_t)n * sizeof(float));
    float *l1 = (float *)malloc((size_t)n * sizeof(float));
    float *out1 = (float *)malloc((size_t)n * sizeof(float));
    float *out4 = (float *)malloc((size_t)n * sizeof(float));
    double max_avx2 = 0.0, max_avx512 = 0.0, max_exact = 0.0, max_batch = 0.0;
    int32_t i, j;
    CHECK(x && qf && qd && codes && hs && u && l1 && out1 && out4, "alloc simd test");
    for (i = 0; i < n; ++i) {
        if (i == 0) {
            for (j = 0; j < d; ++j) x[(int64_t)i * d + j] = 0.0f;
        } else {
            rand_unit(x + (int64_t)i * d, d);
            if (i % 7 == 0) {
                for (j = 0; j < d; ++j)
                    if (j % 16 < 12) x[(int64_t)i * d + j] = 0.0f;
                unit_row(x + (int64_t)i * d, d);
            }
        }
    }
    CHECK(skv_quant_c6_keys(x, n, d, codes, hs, u, l1, 4) == SKV_OK, "quant c6 keys d=%d", d);
    rand_unit(qf, d);
    for (j = 0; j < d; ++j) qd[j] = (double)qf[j];
    CHECK(skv_c6_dot_batch(codes, hs, u, n, d, qf, out1, 1) == SKV_OK, "dot_batch 1T d=%d", d);
    CHECK(skv_c6_dot_batch(codes, hs, u, n, d, qf, out4, 4) == SKV_OK, "dot_batch 4T d=%d", d);
    CHECK(memcmp(out1, out4, (size_t)n * sizeof(float)) == 0, "dot_batch 1T == 4T d=%d", d);
    for (i = 0; i < n; ++i) {
        const uint8_t *cr = codes + (int64_t)i * (d / 2);
        const uint16_t *hr = hs + (int64_t)i * G;
        const float s_sc = skv_c6_dot_scalar(cr, hr, u[i], qf, d);
        const float s_a2 = skv_c6_dot_avx2(cr, hr, u[i], qf, d);
        const float s_a5 = skv_c6_dot_avx512(cr, hr, u[i], qf, d);
        const float s_au = skv_c6_dot(cr, hr, u[i], qf, d);
        const double ex = skv_c6_exact(cr, hr, u[i], qd, d);
        double d2 = fabs((double)s_a2 - (double)s_sc);
        double d5 = fabs((double)s_a5 - (double)s_sc);
        double dex = fabs((double)s_a5 - ex);
        double db = fabs((double)out1[i] - (double)s_au);
        if (d2 > max_avx2) max_avx2 = d2;
        if (d5 > max_avx512) max_avx512 = d5;
        if (dex > max_exact) max_exact = dex;
        if (db > max_batch) max_batch = db;
    }
    CHECK(max_avx2 <= 1e-5, "d=%d avx2 vs scalar max diff %.3e", d, max_avx2);
    CHECK(max_avx512 <= 1e-5, "d=%d avx512 vs scalar max diff %.3e", d, max_avx512);
    CHECK(max_exact <= 1e-5, "d=%d avx512 vs exact f64 max diff %.3e", d, max_exact);
    CHECK(max_batch == 0.0, "d=%d batch == single dot (diff %.3e)", d, max_batch);
    CHECK(isnan(skv_c6_dot_scalar(NULL, hs, 1.0f, qf, d)), "dot_scalar NULL");
    CHECK(isnan(skv_c6_dot_avx2(codes, hs, 1.0f, qf, 100)), "dot_avx2 bad dim");
    CHECK(isnan(skv_c6_dot_avx512(codes, hs, 1.0f, NULL, d)), "dot_avx512 NULL q");
    qf[0] = NAN;
    CHECK(skv_c6_dot_batch(codes, hs, u, n, d, qf, out1, 1) == SKV_EINVAL, "dot_batch NaN q");
    free(x);
    free(qf);
    free(qd);
    free(codes);
    free(hs);
    free(u);
    free(l1);
    free(out1);
    free(out4);
}

static void test_c6_ivf_all(void) {
    const int32_t d = 256;
    const int64_t n_keys = 512;
    const int32_t n_coarse = 4, fpc = 4, n_fine = n_coarse * fpc;
    const int64_t stride = skv_c6_row_stride(d);
    float *c1f = (float *)malloc((size_t)n_coarse * d * sizeof(float));
    float *c2f = (float *)malloc((size_t)n_fine * d * sizeof(float));
    float *kf = (float *)malloc((size_t)n_keys * d * sizeof(float));
    uint8_t *c1p = (uint8_t *)malloc((size_t)n_coarse * (size_t)stride);
    uint8_t *c2p = (uint8_t *)malloc((size_t)n_fine * (size_t)stride);
    uint8_t *kp = (uint8_t *)malloc((size_t)n_keys * (size_t)stride);
    int64_t *c1_off = (int64_t *)malloc((size_t)(n_coarse + 1) * sizeof(int64_t));
    int64_t *c2_off = (int64_t *)malloc((size_t)(n_fine + 1) * sizeof(int64_t));
    int64_t *key_ids = (int64_t *)malloc((size_t)n_keys * sizeof(int64_t));
    int32_t *asgn = (int32_t *)malloc((size_t)n_keys * sizeof(int32_t));
    float *asgn_s = (float *)malloc((size_t)n_keys * sizeof(float));
    char p_flat[256], p_ivf2[256], p_stream[256];
    int32_t c, f, i, j;
    int err = 0;
    CHECK(stride == 192, "c6_row_stride(256) == 192 (got %lld)", (long long)stride);
    CHECK(skv_c6_row_stride(3584) == 1920, "c6_row_stride(3584) == 1920");
    CHECK(skv_c6_row_stride(4096) == 2240, "c6_row_stride(4096) == 2240");
    CHECK(skv_c6_row_stride(100) == 0, "c6_row_stride bad dim");
    /* generate well-separated 2-level clustered keys */
    for (c = 0; c < n_coarse; ++c) {
        rand_unit(c1f + (int64_t)c * d, d);
        c1_off[c] = (int64_t)c * fpc;
        for (f = 0; f < fpc; ++f) {
            const int32_t fi = c * fpc + f;
            for (j = 0; j < d; ++j) c2f[(int64_t)fi * d + j] = c1f[(int64_t)c * d + j] + 0.35f * (float)gauss() / 16.0f;
            unit_row(c2f + (int64_t)fi * d, d);
        }
    }
    c1_off[n_coarse] = n_fine;
    for (f = 0; f < n_fine; ++f) {
        const int64_t per = n_keys / n_fine;
        c2_off[f] = (int64_t)f * per;
        for (i = 0; i < per; ++i) {
            const int64_t slot = c2_off[f] + i;
            for (j = 0; j < d; ++j)
                kf[slot * d + j] = c2f[(int64_t)f * d + j] + 0.12f * (float)gauss() / 16.0f;
            unit_row(kf + slot * d, d);
            key_ids[slot] = 10000 + (n_keys - 1 - slot);
        }
    }
    c2_off[n_fine] = n_keys;
    CHECK(skv_c6_pack_rows(c1f, n_coarse, d, c1p, 2) == SKV_OK, "pack c1");
    CHECK(skv_c6_pack_rows(c2f, n_fine, d, c2p, 2) == SKV_OK, "pack c2");
    CHECK(skv_c6_pack_rows(kf, n_keys, d, kp, 4) == SKV_OK, "pack keys");
    CHECK(skv_c6_assign(kf, n_keys, d, c2p, n_fine, 4, asgn, asgn_s) == SKV_OK, "c6_assign");
    {
        int32_t hits = 0;
        for (i = 0; i < n_keys; ++i) hits += (asgn[i] == (int32_t)(i / (n_keys / n_fine)));
        CHECK(hits == n_keys, "c6_assign clustered accuracy %d/%lld", hits, (long long)n_keys);
    }
    snprintf(p_flat, sizeof(p_flat), "%s/skv_test_flat_%ld.ivf", tmpdir(), (long)getpid());
    snprintf(p_ivf2, sizeof(p_ivf2), "%s/skv_test_ivf2_%ld.ivf", tmpdir(), (long)getpid());
    snprintf(p_stream, sizeof(p_stream), "%s/skv_test_stream_%ld.ivf", tmpdir(), (long)getpid());
    /* 0-level exact shard */
    CHECK(skv_c6_ivf_save(p_flat, n_keys, d, 0, 0, 0, 0, NULL, NULL, NULL, NULL, kp, key_ids) == SKV_OK,
          "save flat ivf");
    /* 2-level coarse-to-fine shard */
    CHECK(skv_c6_ivf_save(p_ivf2, n_keys, d, n_coarse, n_fine, 2, 4, c1p, c1_off, c2p, c2_off, kp, key_ids) == SKV_OK,
          "save 2-level ivf");
    /* streaming writer shard (identical content to p_ivf2, written in 2 chunks) */
    {
        skv_c6_ivf_writer *w = skv_c6_ivf_writer_open(p_stream, n_keys, d, n_coarse, n_fine, 2, 4, c1p, c1_off, c2p,
                                                      c2_off, &err);
        CHECK(w != NULL && err == SKV_OK, "writer_open");
        CHECK(skv_c6_ivf_writer_write_slots(w, 0, 200, kp, key_ids) == SKV_OK, "writer chunk 1");
        CHECK(skv_c6_ivf_writer_write_slots(w, 200, n_keys - 200, kp + 200 * stride, key_ids + 200) == SKV_OK,
              "writer chunk 2");
        CHECK(skv_c6_ivf_writer_finish(w, 2) == SKV_OK, "writer finish");
    }
    {
        skv_open_opts oo;
        skv_c6_ivf_info inf_f, inf_2, inf_s;
        skv_c6_ivf *idx_f, *idx_2, *idx_s;
        int64_t ids_ex[8], ids_ivf1[8], ids_ivf4[8], ids_st[8];
        float sc_ex[8], sc_ivf1[8], sc_ivf4[8], sc_st[8];
        skv_c6_ivf_stats st_ex, st_2;
        int32_t r1_hits = 0, nq = 32;
        memset(&oo, 0, sizeof(oo));
        oo.verify = 1;
        oo.kv_random = 1;
        oo.nthreads = 2;
        idx_f = skv_c6_ivf_open(p_flat, &oo, &inf_f, &err);
        CHECK(idx_f != NULL && err == SKV_OK && inf_f.verified == 1 && inf_f.n_coarse == 0, "open flat");
        idx_2 = skv_c6_ivf_open(p_ivf2, &oo, &inf_2, &err);
        CHECK(idx_2 != NULL && err == SKV_OK && inf_2.verified == 1 && inf_2.n_coarse == n_coarse &&
                  inf_2.n_fine == n_fine,
              "open ivf2");
        idx_s = skv_c6_ivf_open(p_stream, &oo, &inf_s, &err);
        CHECK(idx_s != NULL && err == SKV_OK && inf_s.file_bytes == inf_2.file_bytes, "open stream");
        CHECK(skv_c6_ivf_verify(idx_2, 2) == SKV_OK, "re-verify ivf2");
        CHECK(skv_c6_ivf_resident(idx_2, 3) >= 0, "resident ivf2");
        CHECK(skv_c6_ivf_evict(idx_2, 2, 0) == SKV_OK, "evict ivf2");
        for (i = 0; i < nq; ++i) {
            const float *q = kf + (int64_t)(i * 13 % n_keys) * d;
            CHECK(skv_c6_ivf_query(idx_f, q, 8, -1, -1, 1, ids_ex, sc_ex, &st_ex) == SKV_OK, "query flat");
            CHECK(st_ex.used_exact == 1 && st_ex.keys_scored == n_keys, "flat exact stats");
            CHECK(skv_c6_ivf_query(idx_2, q, 8, -1, -1, 1, ids_ivf1, sc_ivf1, &st_2) == SKV_OK, "query ivf2 1T");
            CHECK(skv_c6_ivf_query(idx_2, q, 8, -1, -1, 4, ids_ivf4, sc_ivf4, NULL) == SKV_OK, "query ivf2 4T");
            CHECK(skv_c6_ivf_query(idx_s, q, 8, -1, -1, 2, ids_st, sc_st, NULL) == SKV_OK, "query stream");
            CHECK(st_2.used_exact == 0 && st_2.coarse_scored == n_coarse && st_2.fine_scored > 0, "ivf2 stats");
            CHECK(memcmp(ids_ivf1, ids_ivf4, sizeof(ids_ivf1)) == 0 &&
                      memcmp(sc_ivf1, sc_ivf4, sizeof(sc_ivf1)) == 0,
                  "ivf2 1T == 4T");
            CHECK(memcmp(ids_ivf1, ids_st, sizeof(ids_ivf1)) == 0 && memcmp(sc_ivf1, sc_st, sizeof(sc_ivf1)) == 0,
                  "stream == save");
            /* nprobe1 == 0 forces exact match to flat */
            CHECK(skv_c6_ivf_query(idx_2, q, 8, 0, 0, 4, ids_st, sc_st, &st_ex) == SKV_OK, "ivf2 exact mode");
            CHECK(st_ex.used_exact == 1 && memcmp(ids_ex, ids_st, sizeof(ids_ex)) == 0, "ivf2 exact == flat");
            r1_hits += (ids_ivf1[0] == ids_ex[0]);
        }
        CHECK(r1_hits == nq, "ivf2 recall@1 %d/%d", r1_hits, nq);
        /* bench helper */
        {
            int64_t ns[8], bids[8 * 4];
            float bsc[8 * 4];
            CHECK(skv_c6_ivf_bench(idx_2, kf, 8, 4, -1, -1, 0, 2, 2, ns, bids, bsc, NULL) == SKV_OK, "ivf bench");
            CHECK(ns[0] >= 0 && bids[0] == key_ids[0], "ivf bench outputs");
        }
        skv_c6_ivf_free(idx_f);
        skv_c6_ivf_free(idx_2);
        skv_c6_ivf_free(idx_s);
        /* corrupt header checksum rejection */
        {
            int fd = open(p_ivf2, O_RDWR);
            uint8_t byte = 0;
            CHECK(fd >= 0 && pread(fd, &byte, 1, 16) == 1, "read hdr byte");
            byte ^= 0xFF;
            CHECK(pwrite(fd, &byte, 1, 16) == 1, "flip hdr byte");
            close(fd);
            CHECK(skv_c6_ivf_open(p_ivf2, &oo, NULL, &err) == NULL && err == SKV_ECHECKSUM,
                  "corrupt ivf hdr rejected (%d)", err);
        }
    }
    unlink(p_flat);
    unlink(p_ivf2);
    unlink(p_stream);
    free(c1f);
    free(c2f);
    free(kf);
    free(c1p);
    free(c2p);
    free(kp);
    free(c1_off);
    free(c2_off);
    free(key_ids);
    free(asgn);
    free(asgn_s);
}

static void test_simd_ivf_all(void) {
    CHECK(skv_c6_dot_isa() >= 0 && skv_c6_dot_isa() <= 2, "c6_dot_isa");
    test_c6_fused_simd_dim(128, 64);
    test_c6_fused_simd_dim(3584, 128);
    test_c6_fused_simd_dim(4096, 128);
    test_c6_ivf_all();
}

#endif /* TEST_SIMD_IVF_H */
