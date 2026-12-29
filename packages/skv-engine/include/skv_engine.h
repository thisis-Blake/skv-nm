/*
 * skv_engine.h -- public C ABI of skv-engine: an exact, read-mostly 4-bit sparse key-value memory
 * engine (C99 + POSIX). Packaged and hardened from the lab's skv30g engine (Job 31f); v2 (Job 32p)
 * adds the U1 look-alike margin gate and allowed-entity filters, the AutoDecoy / per-relation
 * (Mondrian) relation veto, turn-scoped sessions with anaphora carry-over, online tombstone
 * compaction and a lock-free live engine handle for atomic shard swaps.
 *
 * WHAT IT DOES
 *   A bank stores FACTS. Each fact belongs to one ENTITY and one RELATION and owns kpf key rows and
 *   kpf (or 1) value rows in every memory layer. One lookup ("step", one token) runs three stages:
 *     1. entity routing: the token's entity query is scored against one 4-bit key per entity through
 *        a balanced two-level IVF index (coarse lists -> fine lists -> entity rows). The session
 *        routes to its top-k entities (k = 1 by default, see skv_session_set_top_k_entities) or, in
 *        THRESH mode, opens every entity whose exact score reaches tau_e. Only entities with at
 *        least one live (not tombstoned) fact are scored (v2). Optional: an allowed-entity set per
 *        session (skv_session_allow) and the top-1 vs top-2 margin gate (skv_params.ent_margin).
 *     2. relation gate: the whitened relation query picks the best stored relation and an open-set
 *        veto refuses relations the bank has never seen (or every relation over tau_r opens).
 *        Optional (ARGMAX): decoy prototypes (the best stored relation must beat every decoy by a
 *        margin) and a per-relation (Mondrian) threshold table, both stored in the shard.
 *     3. read: the routed entities' facts of the open relation(s) are scored in every requested
 *        memory layer (top-k with threshold, or SIC: greedy residual pursuit) and the fired value
 *        rows are summed into delta.
 *
 * EXACTNESS
 *   Rows are stored in the "c6" layout (4-bit codes, one fp16 scale per 64 elements, an unbiased
 *   factor for keys). A fast integer pass (AVX-512 VNNI, AVX2 or plain C) only discards rows whose
 *   certified score interval cannot matter; every decision is taken on exact float64 scores
 *   computed in a fixed order. Every build (VNNI / AVX2 / scalar), thread count, RAM or mmap engine
 *   therefore gives bit-identical outputs, equal to the float64 NumPy reference shipped with the
 *   Python package.
 *
 * THREADING CONTRACT
 *   - An engine is shared, read-mostly state. skv_step / skv_route_batch / skv_bench_tokens may run
 *     concurrently from any number of threads, as long as every concurrent call uses its OWN
 *     session (a session is single-threaded state: one thread at a time).
 *   - skv_tombstone_fact / skv_restore_fact / skv_append_entity / skv_append_fact are safe to call
 *     concurrently with steps and with each other (writers serialise on an internal mutex; readers
 *     never block). A step sees every mutation that completed before the step started; a mutation
 *     that runs during a step is seen either entirely or not at all for each fact.
 *   - skv_reserve_append, skv_set_preset and skv_free must not run concurrently with anything else
 *     on the same engine. skv_save and skv_compact must not run concurrently with mutations (a
 *     tombstone that races with them is either in the output or not).
 *   - To replace an engine under live readers (e.g. by its compacted shard), publish it through an
 *     skv_live handle: readers pin the current engine per step (lock-free), skv_live_swap publishes
 *     the new one and frees the old one once no reader pins it. Sessions follow with
 *     skv_session_rebind (entity ids are remapped by the compaction's entity map).
 *   - Inside one step, OpenMP threads (nthreads > 1) split the work deterministically. With many
 *     concurrent sessions, use nthreads = 1 per step.
 *
 * SHARDS
 *   skv_save writes one file (format v3; v2 files from skv-engine 1.x still open): a 4 KiB header
 *   (XXH64-checksummed; geometry, section table, per-section XXH64 checksums, probe presets,
 *   tombstone count; v3 adds a 4-section extension table for decoys and the per-relation veto
 *   table) and page-aligned sections; the memory-layer ("kv") group starts on a 2 MiB boundary.
 *   skv-engine 1.x refuses v3 files with SKV_EVERSION. skv_open maps it read-only and
 *   validates the header, the section table, the exact file size and every index array before any
 *   pointer is used; opts.verify = 1 also checks every section checksum. Shards are immutable once
 *   published (skv_save writes a temporary file and renames it). Truncating or rewriting a shard
 *   while it is mapped is NOT supported (the kernel raises SIGBUS on access past a shrunk end).
 *   Appended facts live in RAM only: skv_save refuses an engine with appended facts (SKV_ESTATE);
 *   rebuild the bank to fold them in. skv_compact writes a new shard without tombstoned facts and
 *   without entities left with no live fact; every surviving row is copied byte for byte, so every
 *   lookup gives bit-identical results (ids mapped) on the compacted shard.
 */
#ifndef SKV_ENGINE_H
#define SKV_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SKV_ENGINE_VERSION_MAJOR 2
#define SKV_ENGINE_VERSION_MINOR 0
#define SKV_ENGINE_VERSION_PATCH 0
#define SKV_SHARD_VERSION 3     /* written; 2 (skv-engine 1.x) is still read */
#define SKV_SHARD_VERSION_MIN 2

/* ------------------------------------------------------------------------------- error codes */
#define SKV_OK 0
#define SKV_EINVAL (-1)    /* invalid argument (NULL, bad size, non-finite query, bad params) */
#define SKV_ENOMEM (-2)    /* allocation failed */
#define SKV_ERANGE (-3)    /* id out of range (fact, entity, relation, layer) */
#define SKV_EFULL (-4)     /* append capacity exhausted */
#define SKV_EIO (-5)       /* open / read / write / rename failed */
#define SKV_EFORMAT (-6)   /* malformed shard (header, section table, size, index arrays) */
#define SKV_ECHECKSUM (-7) /* header or section checksum mismatch */
#define SKV_EVERSION (-8)  /* not a v2 shard (e.g. a 30g v1 file) */
#define SKV_ESTATE (-9)    /* call not valid in this state (see the function) */

/* ------------------------------------------------------------------------------- modes */
#define SKV_TOPK_TAU 0 /* stage 3: the k best rows with exact score > tau */
#define SKV_SIC 1      /* stage 3: k rounds of greedy residual pursuit, stop at score <= tau */

#define SKV_ROUTE_THRESH 0 /* every entity with exact score >= tau_e opens (for the session) */
#define SKV_ROUTE_TOPK 1   /* the session routes to its top-k entities (k = 1: 30g's g7t1) */
#define SKV_ROUTE_TOP1 SKV_ROUTE_TOPK

#define SKV_REL_OFF 0     /* every relation open */
#define SKV_REL_INSTANT 1 /* relation r opens if its exact whitened score >= tau_r */
#define SKV_REL_ARGMAX 2  /* only the best relation, and only if it passes the open-set veto */

#define SKV_ENT_C6 0
#define SKV_ENT_BF16 1

#define SKV_GATE 1 /* shard groups for prefault / evict / resident */
#define SKV_KV 2

#define SKV_MAX_RESM 8
#define SKV_MAX_ROUTE 8 /* top-k entities per session: 1 .. SKV_MAX_ROUTE */

/* probe presets (stored in the shard; calibrated by skv_engine.calibrate_presets in Python) */
#define SKV_PRESET_FAST 0     /* cheapest probes with >= 99.0 % calibration recall vs exhaustive */
#define SKV_PRESET_BALANCED 1 /* >= 99.3 % */
#define SKV_PRESET_STRICT 2   /* >= 99.5 % */
#define SKV_PRESET_EXACT 3    /* every list: identical to an exhaustive scan (100 %) */
#define SKV_N_PRESETS 4

/* relation-veto flags (skv_params.veto_flags; ARGMAX relation mode only) */
#define SKV_VETO_DECOY 1    /* s1 - best decoy >= dec_margin (or the relation's table entry) */
#define SKV_VETO_MONDRIAN 2 /* per-relation thresholds from the bank's veto table (if present) */
#define SKV_VETO_SHADOW 4   /* compute and report the v2 gates (entity margin, decoy, Mondrian) in
                               the stats, but never act on them (A/B logging) */
/* skv_stats.rel_veto bits */
#define SKV_RV_FLOOR 1      /* s1 < tau_r or s1 < tau_ood */
#define SKV_RV_MARGIN 2     /* s1 - s2 < rel_margin */
#define SKV_RV_RESID 4      /* residual energy > res_max */
#define SKV_RV_NONFINITE 8  /* whitened query not finite (corrupt whitener): every relation closed */
#define SKV_RV_DECOY 16     /* s1 - best decoy < threshold */
#define SKV_RV_M_FLOOR 32   /* Mondrian: s1 < table[r1].floor */
#define SKV_RV_M_MARGIN 64  /* Mondrian: s1 - s2 < table[r1].cb_margin */
#define SKV_RV_M_RESID 128  /* Mondrian: residual energy > table[r1].res_max */
/* per-relation veto table: SKV_VT_COLS float32 per stored relation, in this order. NaN is refused;
 * -inf (floor / margins) or >= 1 (res_max) switch an entry off. */
#define SKV_VT_FLOOR 0
#define SKV_VT_CB_MARGIN 1
#define SKV_VT_DEC_MARGIN 2
#define SKV_VT_RES_MAX 3
#define SKV_VT_COLS 4
#define SKV_MAX_DEC 65536

/* allowed-entity filter modes (skv_session_allow) */
#define SKV_ALLOW_ALL 0    /* no filter */
#define SKV_ALLOW_FILTER 1 /* the IVF scan runs as usual; entities outside the set are skipped */
#define SKV_ALLOW_ONLY 2   /* no IVF: exactly the allowed (live) entities are scored */

/* ------------------------------------------------------------------------------- types */
typedef struct {
    int32_t d, d_gate, d_rel; /* multiples of 128 (<= 65536) */
    int32_t n_layers;         /* memory layers served (1..64) */
    int32_t n_arena;          /* stored arenas (1..n_layers) */
    int32_t kpf;              /* keys per fact (1..16) */
    int32_t vpf;              /* value rows per fact: kpf or 1 */
    int32_t ent_fmt;          /* SKV_ENT_C6 or SKV_ENT_BF16 */
    int64_t n_facts;          /* >= 1 */
    int64_t n_ent;            /* >= 1 */
    int32_t n_rel;            /* >= 1 */
    int32_t n_coarse;         /* coarse entity lists (0: no IVF, every entity scanned) */
    int32_t n_fine;           /* fine entity lists (>= n_coarse; 0 iff n_coarse == 0) */
    int32_t w_rank;           /* relation whitener rank (0..64) */
    int32_t has_wdiag;        /* relation whitener diagonal present */
    int64_t view_shift;       /* layer-view rotation in facts (0 when n_layers == n_arena) */
    int32_t n_dec;            /* decoy relation prototypes (0..SKV_MAX_DEC) */
    int32_t has_rel_veto;     /* per-relation veto table present (0/1) */
} skv_geom;

/* Every pointer is caller-owned (or points into a shard mapping); the engine never copies them
 * and the caller must keep them alive and unchanged for the engine's lifetime.
 * E = n_ent, F = n_facts, A = n_arena, KR = F*kpf, VR = F*vpf, W = ceil(VR/64), Gd = d/64,
 * Gg = d_gate/64. Layer l reads arena (l mod A) at arena fact (f + (l / A) * view_shift) mod F. */
typedef struct {
    /* entities (IVF-major): c6 -> codes [E][d_gate/2], hs [E][Gg] fp16, u [E], l1 [E];
     * bf16 -> codes NULL, hs [E][d_gate] bf16, u NULL, l1 [E] = row L2 norm */
    const uint8_t *ent_codes;
    const uint16_t *ent_hs;
    const float *ent_u;
    const float *ent_l1;
    const int64_t *ent_fact_off; /* [E + 1]: entity e owns facts ent_fact_off[e] .. [e+1]-1 */
    /* entity IVF (unit 4-bit rows): coarse [n_coarse], fine [n_fine] */
    const uint8_t *c1_codes;
    const float *c1_scale, *c1_l1;
    const int32_t *c1_off; /* [n_coarse + 1] fine-list ranges */
    const uint8_t *c2_codes;
    const float *c2_scale, *c2_l1;
    const int64_t *c2_off; /* [n_fine + 1] entity ranges */
    /* relations: whitened prototypes as unit 4-bit rows [R][d_rel/2], their exact Gram [R][R] */
    const uint8_t *rel_codes;
    const float *rel_scale, *rel_l1;
    const double *rel_gram;
    const double *w_diag; /* [d_rel] or NULL */
    const double *w_u;    /* [w_rank][d_rel] (orthonormal rows) or NULL */
    /* facts */
    const int32_t *fact_rel; /* [F] */
    const int32_t *fact_ent; /* [F] */
    /* memory-layer arenas */
    const uint8_t *key_codes; /* [A][KR][d/2] */
    const uint16_t *key_hs;   /* [A][KR][Gd] */
    const float *key_u;       /* [A][KR] */
    const float *key_l1;      /* [A][KR] */
    const uint8_t *val_codes; /* [NZ][d/2], NZ = val_base[A] (only non-zero rows are stored) */
    const uint16_t *val_hs;   /* [NZ][Gd] */
    const uint64_t *val_nz;   /* [A][W] bit r%64 of word r/64: value row r is stored */
    const int64_t *val_rank;  /* [A][W] stored rows of the arena before word w */
    const int64_t *val_base;  /* [A + 1] first compact slot of each arena */
    /* optional: initial tombstones, bit f%64 of word f/64 (ceil(F/64) words; copied) */
    const uint64_t *dead;
    /* v2: decoy relation prototypes (whitened like the relation prototypes) as unit 4-bit rows
     * [n_dec][d_rel/2] + scale / l1 [n_dec]; the per-relation veto table [n_rel][SKV_VT_COLS] */
    const uint8_t *dec_codes;
    const float *dec_scale, *dec_l1;
    const float *rel_veto;
} skv_arrays;

typedef struct {
    int32_t mode;         /* SKV_TOPK_TAU or SKV_SIC */
    int32_t k;            /* top-k size or SIC rounds (1..64) */
    float tau;            /* stage 3: a row fires if its exact score > tau */
    float tau_e;          /* entity gate: exact score >= tau_e */
    int32_t route;        /* SKV_ROUTE_THRESH or SKV_ROUTE_TOPK */
    int32_t route_latest; /* TOPK: 1 = each token with a qualifying entity replaces the routes by
                             its own top-k; 0 = running max (scores only grow; an entity enters
                             only with a strictly higher score than the worst held route) */
    float tau_c1;         /* coarse gate: skip the entity scan if the best approximate coarse
                             cosine < tau_c1 (<= -2: off) */
    int32_t nprobe1;      /* coarse lists probed (<= 0 or >= n_coarse: all) */
    int32_t nprobe2;      /* fine lists scanned among the probed coarse lists' (<= 0: all) */
    int32_t rel_mode;     /* SKV_REL_* */
    float tau_r;          /* relation threshold (>=) */
    float tau_ood;        /* ARGMAX: absolute floor on the best score s1 (>=) */
    float rel_margin;     /* ARGMAX: s1 - s2 >= rel_margin (<= 0: off) */
    float res_max;        /* ARGMAX: residual energy outside the best prototypes' span (>= 1: off) */
    int32_t res_m;        /* ARGMAX: prototypes spanning the residual check (1..8) */
    int32_t gated;        /* 1: stages 1-3; 0: stage 3 over every live fact (tests / ungated) */
    int32_t accumulate;   /* 1: delta += ; 0: delta = */
    /* v2 */
    float ent_margin;     /* TOPK U1 gate: a token whose best entity qualifies (>= tau_e) but beats
                             the second by less (exact top-1 - top-2 < ent_margin) leaves the routes
                             unchanged (<= 0: off). Competitors count down to tau_e - ent_margin. */
    int32_t veto_flags;   /* SKV_VETO_* (ARGMAX) */
    float dec_margin;     /* SKV_VETO_DECOY without MONDRIAN (or without a table): s1 - best decoy
                             must be >= dec_margin */
} skv_params;

typedef struct {
    int64_t ent_scanned, ent_rescored, lists1, lists2, cent_scored;
    int64_t c1_gated;     /* 1 if the coarse gate skipped the entity scan */
    double c1_best;       /* best approximate coarse-centroid cosine (-inf if not scored) */
    int64_t ent_new_open; /* THRESH: entities opened by this token; TOPK: routes new this token */
    int64_t n_open;       /* THRESH: open entities; TOPK: routed entities (0..k) */
    int64_t route_ent;    /* TOPK: best routed entity (-1 none) */
    double route_score;   /* TOPK: its exact score */
    int64_t rel_open;     /* relations open this token (-1: gate off) */
    int64_t rel_rescored;
    int64_t rel_best; /* ARGMAX: r1 (-1 none) */
    double rel_s1, rel_s2, rel_resid;
    int64_t rel_veto; /* ARGMAX: bit0 floor, bit1 margin, bit2 residual */
    int64_t n_cand, rows_scanned, rows_rescored, n_fired;
    int64_t ns_stage1, ns_stage2, ns_stage3;
    /* v2 (TOPK routing): this token's best and second-best scanned live (allowed) entities with
     * exact score >= tau_e - max(ent_margin, 0); -1 / -inf when absent. ent_margin = s1 - s2
     * (+inf without a second, -inf without a first). */
    int64_t ent_top1, ent_top2;
    double ent_s1, ent_s2, ent_margin;
    int64_t ent_veto;    /* 1: the margin gate blocked (shadow: would have blocked) this token */
    int64_t ent_carried; /* 1: stage 3 read the routes carried over from the previous turn */
    int64_t dec_best;    /* best decoy (-1: decoys not scored this token) */
    double dec_s;        /* its exact score (-inf) */
    double dec_margin;   /* rel_s1 - dec_s (+inf without decoys) */
} skv_stats;

typedef struct {
    int32_t willneed;  /* madvise(MADV_WILLNEED) on the whole map at open */
    int32_t kv_random; /* madvise(MADV_RANDOM) on the kv group */
    int32_t populate;  /* MAP_POPULATE */
    int32_t verify;    /* check every section checksum at open (reads the whole file) */
    int32_t nthreads;  /* threads for verify (<= 1: one) */
} skv_open_opts;

typedef struct {
    int64_t file_bytes, gate_bytes, kv_bytes, open_ns;
    int64_t gate_off, kv_off;
    int64_t version;   /* shard format version */
    int64_t verified;  /* 1 if every section checksum was checked */
    int64_t verify_ns; /* time spent verifying */
    int64_t n_dead;    /* tombstones stored in the shard */
} skv_info;

typedef struct {
    int32_t nprobe1, nprobe2; /* probe counts (0 = all) */
    float target;             /* calibration recall target (0 = uncalibrated) */
    float recall;             /* calibration recall measured (-1 = uncalibrated) */
} skv_preset;

typedef struct {
    int32_t verify_src;   /* skv_compact_shard_ex: check every section checksum of the source */
    int32_t verify_dst;   /* re-open the output with every checksum checked */
    int32_t compare_rows; /* byte-compare every surviving row (entity, keys, values, relations) of
                             the output against the source */
    int32_t nthreads;     /* copy / hash / verify threads (<= 1: one) */
} skv_compact_opts;

typedef struct {
    int64_t src_facts, src_ent, dst_facts, dst_ent; /* counts before / after */
    int64_t removed_facts, removed_ent;             /* tombstoned facts; entities left without facts */
    int64_t src_bytes, dst_bytes;                   /* shard sizes (src: file, or bank bytes) */
    int64_t rows_compared, row_mismatches;          /* compare_rows: rows checked / different */
    int64_t ns_total, ns_plan, ns_copy, ns_hash, ns_sync, ns_verify;
} skv_compact_info;

typedef struct skv_engine skv_engine;
typedef struct skv_session skv_session;
typedef struct skv_live skv_live;

/* ------------------------------------------------------------------------------- library info */
const char *skv_version(void);      /* "2.0.0" */
const char *skv_build_info(void);   /* e.g. "simd=avx512-vnni openmp=1" */
int skv_simd_path(void);            /* 2 = AVX-512 VNNI, 1 = AVX2, 0 = scalar */
const char *skv_strerror(int code); /* message for an SKV_E* code */
/* sizeof of the public structs (ABI check for bindings): 0 skv_geom, 1 skv_arrays, 2 skv_params,
 * 3 skv_stats, 4 skv_open_opts, 5 skv_info, 6 skv_preset, 7 skv_compact_opts, 8 skv_compact_info;
 * 0 for an unknown index */
size_t skv_sizeof(int which);
uint64_t skv_xxh64(const void *p, size_t n, uint64_t seed); /* XXH64 (shard checksums) */

/* ------------------------------------------------------------------------------- fp16 / bf16 */
float skv_h2f(uint16_t h);
uint16_t skv_f2h(float f); /* round to nearest even, subnormals, +-inf on overflow */

/* ------------------------------------------------------------------------------- packing
 * Inputs must be finite (SKV_EINVAL otherwise). d is a multiple of 128.
 * c6 keys: per group g of 64: s = fp16(max|x_g| / 7); codes rint(x / s) clipped to [-7, 7] (+8);
 * u = sum x^2 / sum x_hat0 x (unbiased); l1 = u * sum_g s_g sum_j |c_j - 8| (rounded up). */
int skv_quant_c6_keys(const float *x, int64_t m, int32_t d, uint8_t *codes, uint16_t *hs, float *u,
                      float *l1, int nthreads);
/* c6 values: per group the best of 13 clipping ratios (1.0 .. 0.4) by squared error; nz[i] = 1 iff
 * some code != 8 (zero rows are not stored in a bank). */
int skv_quant_c6_vals(const float *x, int64_t m, int32_t d, uint8_t *codes, uint16_t *hs, uint8_t *nz,
                      int nthreads);
/* unit 4-bit rows (centroids, relation prototypes): s = max|x|/7, scale = 1/||c-8||. */
int skv_quant_u4(const float *x, int64_t m, int32_t d, uint8_t *codes, float *scale, float *l1,
                 int nthreads);
/* int8 query: step max|q|/127, q8 = rint(q/step); SKV_EINVAL if q is not finite. */
int skv_quantize_query(const double *q, int32_t d, int8_t *q8, double *sq, int32_t *qsum);
/* exact Gram matrix of unit 4-bit rows (fixed order; for rel_gram) */
int skv_u4_gram(const uint8_t *codes, const float *scale, int32_t n, int32_t d, double *gram);

/* exact fixed-order scores (NAN on bad arguments) */
double skv_c6_exact(const uint8_t *codes, const uint16_t *hs, float u, const double *q, int32_t d);
double skv_u4_exact(const uint8_t *codes, float scale, const double *q, int32_t d);
double skv_bf16_exact(const uint16_t *row, const double *q, int32_t d);
/* the integer pass on one c6 row: approximate score and its certified half-width */
int skv_c6_approx(const uint8_t *codes, const uint16_t *hs, float u, float l1, const double *q, int32_t d,
                  double *approx, double *bound);

/* ------------------------------------------------------------------------------- engine */
/* Zero-copy engine over caller arrays. Validates the geometry and every index array; NULL and
 * *err (SKV_EINVAL / SKV_ENOMEM) on failure. Presets start uncalibrated (every preset = exact). */
skv_engine *skv_new(const skv_geom *g, const skv_arrays *a, int *err);
void skv_free(skv_engine *e); /* also unmaps shards; sessions must be freed first */
int skv_geometry(const skv_engine *e, skv_geom *g);
int64_t skv_view_fact(const skv_engine *e, int32_t layer, int64_t f); /* arena fact read, -1 bad */
/* totals including appended facts / entities */
int skv_counts(const skv_engine *e, int64_t *n_facts, int64_t *n_ent, int64_t *n_dead);
int skv_fact_info(const skv_engine *e, int64_t f, int64_t *ent, int32_t *rel); /* any fact id */
/* live (not tombstoned) facts of an entity (>= 0), or < 0 on error. Entities with 0 are never routed. */
int64_t skv_entity_live(const skv_engine *e, int64_t en);

/* tombstones (thread-safe; see the threading contract). Fact ids include appended facts. */
int skv_tombstone_fact(skv_engine *e, int64_t f);
int skv_restore_fact(skv_engine *e, int64_t f);
int skv_is_dead(const skv_engine *e, int64_t f); /* 1 / 0, or < 0 on error */

/* append tier (RAM). Reserve once, before sharing the engine across threads (SKV_ESTATE if called
 * twice). Requires c6 entity keys. Entity keys: [d_gate]; fact keys [n_layers][kpf][d] and values
 * [n_layers][vpf][d] (float32, quantised to c6 here; layer views do not apply to appended facts).
 * Return the new id (entities >= n_ent, facts >= n_facts) or a negative error code. */
int skv_reserve_append(skv_engine *e, int64_t max_facts, int64_t max_entities);
int64_t skv_append_entity(skv_engine *e, const float *key);
int64_t skv_append_fact(skv_engine *e, int64_t entity, int32_t rel, const float *keys, const float *vals);

/* presets (SKV_PRESET_*). set: before sharing the engine; persisted by skv_save. */
int skv_set_preset(skv_engine *e, int32_t which, const skv_preset *p);
int skv_get_preset(const skv_engine *e, int32_t which, skv_preset *p);
int skv_params_use_preset(const skv_engine *e, int32_t which, skv_params *p); /* sets nprobe1/2 */
void skv_params_init(skv_params *p); /* neutral defaults (TOPK k=1 latest, SIC k=3, ARGMAX) */

/* relation query whitening exactly as the engine does it: w = unit(P (D q)) */
int skv_whiten(const skv_engine *e, const float *q, double *w);
/* stage 2 alone (calibration of veto thresholds): the relation gate of p for q_rel, with s's
 * workspace (s must belong to e); fills the rel_* / dec_* stats (st->rel_open = open relations,
 * -1: gate off). Returns SKV_OK or an error code. */
int skv_relation_check(const skv_engine *e, skv_session *s, const skv_params *p, const float *q_rel,
                       skv_stats *st);

/* ------------------------------------------------------------------------------- shards */
int skv_save(const skv_engine *e, const char *path); /* atomic; SKV_ESTATE if facts were appended */
skv_engine *skv_open(const char *path, const skv_open_opts *o, skv_info *info, int *err);
int skv_verify(const skv_engine *e, int nthreads); /* shards: re-check every checksum */
int skv_is_shard(const skv_engine *e);
int64_t skv_prefault(skv_engine *e, int32_t which, int nthreads);
int skv_evict(skv_engine *e, int32_t which, int32_t mode);
int64_t skv_resident(const skv_engine *e, int32_t which);

/* ------------------------------------------------------------------------------- sessions */
skv_session *skv_session_new(const skv_engine *e);
void skv_session_free(skv_session *s);
/* new conversation: drops routes / open entities, carried routes and the allowed-entity filter, and
 * zeroes the turn and token counters (begin_turn / reset_turn keep the filter) */
void skv_session_reset(skv_session *s);
/* new user turn (31c's turn-scoped policies P1/P3): drops routes / open entities so the running max
 * restarts at the turn boundary; counts the turn. Session settings are kept. = begin_turn(s, 0). */
void skv_session_reset_turn(skv_session *s);
/* new user turn with optional anaphora carry-over (31c's next step): routes restart at the turn
 * boundary as in reset_turn; with carry_if_empty = 1 the session's effective routes (this turn's,
 * else the ones it was carrying) are kept aside and read by stage 3 while the new turn has not
 * routed any entity yet (pronoun follow-ups). The first token that routes an entity drops them.
 * TOPK routing only (THRESH open sets are never carried). */
int skv_session_begin_turn(skv_session *s, int32_t carry_if_empty);
/* the effective routes (this turn's, else the carried ones), best first; returns the count (<= k) */
int32_t skv_session_get_top_entities(const skv_session *s, int64_t *out_ids, int32_t k);
/* same with scores and whether they are carried (1) or this turn's (0); any pointer may be NULL */
int32_t skv_session_top_entities(const skv_session *s, int64_t *ids, double *scores, int32_t k, int32_t *carried);
/* allowed-entity set (32a's lexical root-token guard): ids (any order, duplicates ignored) in
 * [0, n_ent + append capacity), mode SKV_ALLOW_FILTER / SKV_ALLOW_ONLY; SKV_ALLOW_ALL (or ids NULL
 * with n < 0) removes the filter. Applies from the next token, to every routing mode. */
int skv_session_allow(skv_session *s, const int64_t *ids, int64_t n, int32_t mode);
/* the same from a bitmap (bit e%64 of word e/64 set = allowed), nbits <= n_ent + append capacity */
int skv_session_allow_bitmap(skv_session *s, const uint64_t *bits, int64_t nbits, int32_t mode);
int64_t skv_session_allowed(const skv_session *s, int64_t *ids, int64_t cap); /* -1: no filter */
/* move a session to another engine (e.g. the compacted shard published by skv_live_swap): the
 * workspaces are rebuilt for ne; routes, carried routes, THRESH open set and the allowed set are
 * remapped through ent_map[old id] = new id or -1 (n_map = old entity count incl. appended), or
 * cleared when ent_map is NULL. Never touches the old engine (it may already be freed). On error
 * the session is unchanged. */
int skv_session_rebind(skv_session *s, const skv_engine *ne, const int64_t *ent_map, int64_t n_map);
/* top-k entity routing (SKV_ROUTE_TOPK): 1 .. SKV_MAX_ROUTE. Routes beyond k are dropped at once;
 * the new k applies from the next token. k = 1 is 30g's top-1 routing bit for bit. */
int skv_session_set_top_k_entities(skv_session *s, int32_t k);
int32_t skv_session_get_top_k_entities(const skv_session *s);
int64_t skv_session_route(const skv_session *s, double *score); /* best routed entity or -1 */
/* routed entities, best first (score desc, ties lower id); returns the count (<= k) */
int32_t skv_session_routes(const skv_session *s, int64_t *ents, double *scores, int32_t cap);
int64_t skv_session_open(const skv_session *s, int64_t *ids, int64_t cap); /* THRESH open set */
int64_t skv_session_turn(const skv_session *s);   /* turns started since the last reset */
int64_t skv_session_tokens(const skv_session *s); /* steps since the last reset */

/* ------------------------------------------------------------------------------- lookups
 * One token: q_ent [d_gate] (NULL: no stage-1 update), q_rel [d_rel] (NULL: every relation open),
 * q_mid [nl][d] for layers layer0 .. layer0+nl-1, delta [nl][d]. Optional (NULL): fired_rows /
 * fired_w [nl][k] (rows f*kpf+j in firing order), n_fired [nl], st. Queries must be finite. */
int skv_step(const skv_engine *e, skv_session *s, const skv_params *p, const float *q_ent,
             const float *q_rel, const float *q_mid, int32_t layer0, int32_t nl, float *delta,
             int64_t *fired_rows, double *fired_w, int32_t *n_fired, skv_stats *st, int nthreads);

/* Entity routing only, one independent query each (fresh routing state per query, latest mode):
 * ents/scores [n][k] (best first, -1 / -inf padded); scanned [n] entity rows scanned (or NULL).
 * Parallel over queries. Used by preset calibration. The margin gate of p applies per query (a
 * vetoed query comes back unrouted; with SKV_VETO_SHADOW it is routed). */
int skv_route_batch(const skv_engine *e, const skv_params *p, int64_t n, const float *q_ent, int32_t k,
                    int64_t *ents, double *scores, int64_t *scanned, int nthreads);

/* Token-stream bench (timer in C): for token i, reset[i] = 1 resets the session, 2 starts a new turn,
 * 3 a new turn with carry-over (untimed); if timed[i] and flush_bytes > 0, a private buffer is read and written first (untimed);
 * ns_out[i] = wall clock of skv_step (-1 if untimed). n_warm leading tokens first run in a scratch
 * session. top_k = entities per session (1 .. SKV_MAX_ROUTE). Outputs as skv_step, per token. */
int skv_bench_tokens(const skv_engine *e, const skv_params *p, int64_t ntok, const float *q_ent,
                     const float *q_rel, const float *q_mid, int32_t layer0, int32_t nl, const int32_t *reset,
                     const int32_t *timed, int64_t flush_bytes, int32_t n_warm, int32_t top_k, int nthreads,
                     int64_t *ns_out, int32_t *n_fired, int64_t *fired_rows, double *fired_w, float *delta,
                     skv_stats *st);

/* ------------------------------------------------------------------------------- compaction
 * Writes a compact shard of e at dst_path (atomic: temporary file + fsync + rename, so dst_path may
 * be the engine's own shard path: mapped readers keep the old file until they unmap it). Dropped:
 * tombstoned facts and entities without a live fact. Kept byte for byte: every surviving entity /
 * key / value row, the IVF centroids and lists (lists may become empty), relations, whitener,
 * decoys, veto table and presets. The output has no tombstones. Every lookup routed to surviving
 * entities gives bit-identical results on the output (ids mapped). Refused (SKV_ESTATE): appended
 * facts / entities, or layer views (n_layers > n_arena with view_shift != 0). Optional outputs:
 * fact_map [n_facts] / ent_map [n_ent] = new id or -1. */
int skv_compact(const skv_engine *e, const char *dst_path, const skv_compact_opts *o, skv_compact_info *info,
                int64_t *fact_map, int64_t *ent_map);
int skv_compact_shard(const char *src_path, const char *dst_path); /* verify everything, compare rows */
int skv_compact_shard_ex(const char *src_path, const char *dst_path, const skv_compact_opts *o,
                         skv_compact_info *info, int64_t *fact_map, int64_t *ent_map);

/* ------------------------------------------------------------------------------- live engine handle
 * Lock-free publication of an engine to concurrent readers (hazard-pointer slots). Each reader
 * thread claims a slot once; per step it pins the current engine (skv_live_acquire) and unpins it
 * after (skv_live_release). skv_live_swap publishes a new engine (generation + 1), waits until no
 * slot pins the old one and frees it. Readers never wait; the swapper waits only for steps that
 * already started. Only one swap at a time (callers serialise swaps). */
skv_live *skv_live_new(skv_engine *e, int32_t max_readers, int *err); /* owns e from now on */
void skv_live_free(skv_live *lv); /* frees the current engine; no slot may be pinned */
int32_t skv_live_slot(skv_live *lv); /* claim a reader slot (>= 0) or SKV_EFULL */
void skv_live_unslot(skv_live *lv, int32_t slot);
skv_engine *skv_live_acquire(skv_live *lv, int32_t slot, int64_t *gen); /* pin (NULL on bad slot) */
void skv_live_release(skv_live *lv, int32_t slot);
int skv_live_swap(skv_live *lv, skv_engine *ne, int64_t *gen); /* owns ne; frees the old engine */
int64_t skv_live_gen(const skv_live *lv);

/* ------------------------------------------------------------------------------- 29c decoder
 * 27b/21c's trained SIC read with the MAD threshold, over M key rows of one memory layer: row i is
 * a c6 row (kind[i] = 0: codes/hs/u of c6 row idx[i]) or a float32 row (kind[i] = 1: frow + idx[i]
 * * d). Values: vkind 0 = c6 rows (vcodes/vhs, vnz flags), 1 = float32 rows vf [M][d]. See the
 * package README for the exact rule. Outputs: rows [nq][n_steps] (-1 padded), wts, s1 [nq], delta. */
int skv_sic_mad(int64_t nq, int32_t d, int32_t m, const float *q, const uint8_t *mask, const uint8_t *kind,
                const int64_t *idx, const uint8_t *kcodes, const uint16_t *khs, const float *ku,
                const float *frow, int32_t vkind, const uint8_t *vcodes, const uint16_t *vhs,
                const uint8_t *vnz, const float *vf, double tau, double kappa, int32_t n_steps, int nthreads,
                int64_t *rows, double *wts, double *s1, float *delta);

/* ------------------------------------------------------------------------------- fused c6 SIMD
 * Fused 4-bit unpack + FMA float32 dot products on c6 rows (d a multiple of 128, <= 65536).
 * Computes u * sum_{g=0}^{d/64 - 1} fp16(hs[g]) * sum_{t=0}^{63} (code(g,t) - 8) * q[64*g + t].
 * Zero external deps; each ISA entry point cleanly falls back when compiled without that ISA
 * (or under -DSKV_FORCE_SCALAR). Returns NAN on invalid arguments. */
float skv_c6_dot_scalar(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d);
float skv_c6_dot_avx2(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d);
float skv_c6_dot_avx512(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d);
float skv_c6_dot(const uint8_t *codes, const uint16_t *hs, float u, const float *q, int32_t d);
/* Active ISA for skv_c6_dot: 2 = AVX-512F, 1 = AVX2+FMA, 0 = scalar. */
int skv_c6_dot_isa(void);
/* Batch fused c6 dot product over n contiguous c6 rows (codes [n][d/2], hs [n][d/64], u [n])
 * against float32 query q [d] -> out [n]. Uses 2-row fused SIMD unrolling + prefetch + OpenMP. */
int skv_c6_dot_batch(const uint8_t *codes, const uint16_t *hs, const float *u, int64_t n, int32_t d,
                     const float *q, float *out, int nthreads);

/* ------------------------------------------------------------------------------- 2-level c6 IVF
 * Standalone, zero-copy mmap-able 2-level coarse-centroid IVF index over N c6 4-bit key rows.
 *   - Exact brute-force SIMD when n_coarse == 0 (recommended for N <= 50,000) or nprobe1 == 0.
 *   - 1-level coarse IVF when n_coarse > 0, n_fine == 0 (e.g. K_c = sqrt(N), top-nprobe1).
 *   - 2-level coarse-to-fine IVF when n_coarse > 0, n_fine > 0 (c1 -> c2 -> packed c6 rows).
 * Rows use 64-byte-aligned packed c6 records (codes | hs | u) so each probed cluster is a single
 * sequential SIMD stream with minimal mmap page faults and resident RSS. */
#define SKV_IVF_EXACT_THRESHOLD 50000
#define SKV_IVF_MAX_K 64

typedef struct skv_c6_ivf skv_c6_ivf;
typedef struct skv_c6_ivf_writer skv_c6_ivf_writer;

typedef struct {
    int64_t n_keys;
    int32_t d;
    int32_t n_coarse;
    int32_t n_fine;
    int32_t default_nprobe1;
    int32_t default_nprobe2;
    int64_t row_stride;
    int64_t file_bytes;
    int64_t meta_bytes;
    int64_t keys_bytes;
    int64_t open_ns;
    int64_t verify_ns;
    int32_t verified;
    int32_t isa;
} skv_c6_ivf_info;

typedef struct {
    int64_t coarse_scored;
    int64_t fine_scored;
    int64_t keys_scored;
    int64_t ns_coarse;
    int64_t ns_fine;
    int64_t ns_scan;
    int64_t ns_total;
    int32_t used_exact;
} skv_c6_ivf_stats;

int64_t skv_c6_row_stride(int32_t d);
int skv_c6_pack_rows(const float *x, int64_t m, int32_t d, uint8_t *packed, int nthreads);
int skv_c6_assign(const float *x, int64_t m, int32_t d, const uint8_t *cent_packed, int32_t n_cent,
                  int nthreads, int32_t *out_idx, float *out_score);

int skv_c6_ivf_save(const char *path, int64_t n_keys, int32_t d, int32_t n_coarse, int32_t n_fine,
                    int32_t default_nprobe1, int32_t default_nprobe2, const uint8_t *c1_packed,
                    const int64_t *c1_off, const uint8_t *c2_packed, const int64_t *c2_off,
                    const uint8_t *packed_keys, const int64_t *key_ids);

skv_c6_ivf_writer *skv_c6_ivf_writer_open(const char *path, int64_t n_keys, int32_t d, int32_t n_coarse,
                                          int32_t n_fine, int32_t default_nprobe1, int32_t default_nprobe2,
                                          const uint8_t *c1_packed, const int64_t *c1_off,
                                          const uint8_t *c2_packed, const int64_t *c2_off, int *err);
int skv_c6_ivf_writer_write_slots(skv_c6_ivf_writer *w, int64_t slot_start, int64_t count,
                                  const uint8_t *packed_rows, const int64_t *key_ids);
int skv_c6_ivf_writer_finish(skv_c6_ivf_writer *w, int nthreads);
void skv_c6_ivf_writer_abort(skv_c6_ivf_writer *w);

skv_c6_ivf *skv_c6_ivf_open(const char *path, const skv_open_opts *opts, skv_c6_ivf_info *info, int *err);
void skv_c6_ivf_free(skv_c6_ivf *idx);
int skv_c6_ivf_get_info(const skv_c6_ivf *idx, skv_c6_ivf_info *info);
int skv_c6_ivf_verify(const skv_c6_ivf *idx, int nthreads);
int64_t skv_c6_ivf_resident(const skv_c6_ivf *idx, int32_t which); /* 1=meta, 2=keys, 3=all */
int skv_c6_ivf_evict(skv_c6_ivf *idx, int32_t which, int32_t mode);

int skv_c6_ivf_query(const skv_c6_ivf *idx, const float *q, int32_t k, int32_t nprobe1, int32_t nprobe2,
                     int nthreads, int64_t *out_ids, float *out_scores, skv_c6_ivf_stats *st);
int skv_c6_ivf_bench(const skv_c6_ivf *idx, const float *queries, int64_t nq, int32_t k, int32_t nprobe1,
                     int32_t nprobe2, int64_t flush_bytes, int32_t n_warm, int nthreads, int64_t *ns_out,
                     int64_t *out_ids, float *out_scores, skv_c6_ivf_stats *st);

#ifdef __cplusplus
}
#endif
#endif /* SKV_ENGINE_H */
