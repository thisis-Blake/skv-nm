/* skv-engine C quick start: map a shard, use its "fast" preset, run one 2-turn conversation.
 *
 *   make -C packages/skv-engine lib
 *   gcc -std=c99 -O2 -Ipackages/skv-engine/include packages/skv-engine/examples/quickstart.c \
 *       -Lpackages/skv-engine/build -lskv_engine -Wl,-rpath,$PWD/packages/skv-engine/build -lm -o quickstart
 *   ./quickstart bank.skv
 *
 * Queries here are random unit vectors (nothing will route); real callers pass the model's entity,
 * relation and memory-layer query vectors. */
#define _POSIX_C_SOURCE 200809L /* rand_r */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "skv_engine.h"

static void rand_unit(float *x, int32_t n, unsigned *seed) {
    double s = 0.0;
    int32_t i;
    for (i = 0; i < n; ++i) {
        x[i] = (float)(rand_r(seed) / (double)RAND_MAX - 0.5);
        s += (double)x[i] * x[i];
    }
    for (i = 0; i < n; ++i) x[i] = (float)(x[i] / sqrt(s));
}

int main(int argc, char **argv) {
    skv_open_opts oo = {0, 0, 0, 1 /* verify checksums */, 8 /* threads for verify */};
    skv_info info;
    skv_geom g;
    skv_params p;
    skv_stats st;
    skv_preset fast;
    int err = 0, turn, rc;
    unsigned seed = 31;
    skv_engine *e;
    skv_session *s;
    float *qe, *qr, *qm, *delta;
    if (argc < 2) {
        fprintf(stderr, "usage: %s bank.skv\n", argv[0]);
        return 2;
    }
    e = skv_open(argv[1], &oo, &info, &err);
    if (!e) {
        fprintf(stderr, "open %s: %s (%d)\n", argv[1], skv_strerror(err), err);
        return 1;
    }
    skv_geometry(e, &g);
    skv_get_preset(e, SKV_PRESET_FAST, &fast);
    printf("%s\n%lld entities, %lld facts, %d layers; opened in %.3f ms (verified %.1f ms)\n", skv_build_info(),
           (long long)g.n_ent, (long long)g.n_facts, g.n_layers, info.open_ns / 1e6, info.verify_ns / 1e6);
    printf("fast preset: nprobe1 %d nprobe2 %d (calibration recall %.4f)\n", fast.nprobe1, fast.nprobe2, fast.recall);

    skv_params_init(&p);                         /* SIC k=3, top-k routing (latest), ARGMAX relation gate */
    skv_params_use_preset(e, SKV_PRESET_FAST, &p); /* probe counts from the shard */
    s = skv_session_new(e);
    skv_session_set_top_k_entities(s, 2);

    qe = malloc((size_t)g.d_gate * 4);
    qr = malloc((size_t)g.d_rel * 4);
    qm = malloc((size_t)g.n_layers * g.d * 4);
    delta = malloc((size_t)g.n_layers * g.d * 4);
    for (turn = 0; turn < 2; ++turn) {
        int32_t l;
        if (turn) skv_session_reset_turn(s); /* new user turn: routes dropped */
        rand_unit(qe, g.d_gate, &seed);
        rand_unit(qr, g.d_rel, &seed);
        for (l = 0; l < g.n_layers; ++l) rand_unit(qm + (size_t)l * g.d, g.d, &seed);
        rc = skv_step(e, s, &p, qe, qr, qm, 0, g.n_layers, delta, NULL, NULL, NULL, &st, 1);
        if (rc != SKV_OK) {
            fprintf(stderr, "step: %s\n", skv_strerror(rc));
            break;
        }
        printf("turn %lld: %lld routed entities, %lld candidate facts, %lld rows fired, %lld entity rows scanned\n",
               (long long)skv_session_turn(s), (long long)st.n_open, (long long)st.n_cand, (long long)st.n_fired,
               (long long)st.ent_scanned);
    }
    /* errors are return codes, never crashes: a NaN query is refused and the session is unchanged */
    qe[0] = NAN;
    rc = skv_step(e, s, &p, qe, qr, qm, 0, g.n_layers, delta, NULL, NULL, NULL, NULL, 1);
    printf("NaN query -> %s\n", skv_strerror(rc));
    free(qe);
    free(qr);
    free(qm);
    free(delta);
    skv_session_free(s);
    skv_free(e);
    return 0;
}
