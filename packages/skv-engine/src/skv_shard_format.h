/* skv_shard_format.h: on-disk layout of skv-engine shards, formats v2 and v3 (little-endian).
 * Internal header: included by skv_engine.c and by the shard fuzzer (tests/c/fuzz_shard.c).
 *
 *   [0, 4096)            header (skv_shard_hdr, zero padded). check = XXH64 of the full 4096 bytes
 *                        with the check field zeroed (seed SKV_SHARD_HASH_SEED): any header byte
 *                        change is detected.
 *   sections             in enum order, each at a 4096-aligned offset; the kv group (FIRST_KV ..)
 *                        starts on a 2 MiB boundary. Offsets, lengths and file_bytes must equal the
 *                        canonical layout computed from the geometry (no slack, no reordering);
 *                        file_bytes = end of the last section rounded up to 2 MiB = the file size.
 *   sec_hash[i]          XXH64(section bytes, seed = i). Gaps between sections are zero; verify
 *                        checks both, so with verify every byte of the file is covered.
 *   geo[16]              number of stored (non-zero) value rows; geo[17] reserved (0).
 *
 * v3 (skv-engine 2.x) keeps the v2 header prefix byte for byte (so 1.x readers verify the header
 * checksum and then refuse version 3 with SKV_EVERSION) and adds an extension table after `check`
 * (still inside the 4096 checksummed bytes): n_ext = 4 sections (decoy codes / scales / l1, the
 * per-relation veto table) with their own offsets, lengths and XXH64 checksums (seed 64 + i), and
 * ext_geo = {n_dec, has_rel_veto, 0...}. In the file the extension sections sit between the last
 * gate section (DEAD) and the kv group, in the same canonical page-aligned layout. A v2 file has
 * version 2 and an all-zero extension; it is read as a v3 file without decoys or veto table.
 */
#ifndef SKV_SHARD_FORMAT_H
#define SKV_SHARD_FORMAT_H

#include <stdint.h>

#include "skv_engine.h"

#define SKV_SHARD_MAGIC "SKVENGv2" /* format family (versions 2 and 3) */
#define SKV_SHARD_MAGIC_V1 "SKV30Gv1"
#define SKV_SHARD_HDR_BYTES 4096
#define SKV_SHARD_PAGE 4096
#define SKV_SHARD_GROUP_ALIGN ((int64_t)2 << 20)
#define SKV_SHARD_HASH_SEED 0x534B5645ULL /* "SKVE" */
#define SKV_SHARD_NSEC 31
#define SKV_SHARD_NGEO 18
#define SKV_SHARD_NEXT_SLOTS 8 /* extension table slots */
#define SKV_SHARD_NEXT 4       /* extension sections used by v3 */
#define SKV_SHARD_EXT_SEED 64  /* checksum seed of extension section i: 64 + i */

enum {
    SKV_S_ENT_CODES,
    SKV_S_ENT_HS,
    SKV_S_ENT_U,
    SKV_S_ENT_L1,
    SKV_S_ENT_OFF,
    SKV_S_C1_CODES,
    SKV_S_C1_SCALE,
    SKV_S_C1_L1,
    SKV_S_C1_OFF,
    SKV_S_C2_CODES,
    SKV_S_C2_SCALE,
    SKV_S_C2_L1,
    SKV_S_C2_OFF,
    SKV_S_REL_CODES,
    SKV_S_REL_SCALE,
    SKV_S_REL_L1,
    SKV_S_REL_GRAM,
    SKV_S_W_DIAG,
    SKV_S_W_U,
    SKV_S_FACT_REL,
    SKV_S_FACT_ENT,
    SKV_S_DEAD,
    SKV_S_KEY_CODES, /* first section of the kv group */
    SKV_S_KEY_HS,
    SKV_S_KEY_U,
    SKV_S_KEY_L1,
    SKV_S_VAL_CODES,
    SKV_S_VAL_HS,
    SKV_S_VAL_NZ,
    SKV_S_VAL_RANK,
    SKV_S_VAL_BASE
};
#define SKV_S_FIRST_KV SKV_S_KEY_CODES

/* v3 extension sections (index into ext_off / ext_len / ext_hash) */
enum { SKV_X_DEC_CODES, SKV_X_DEC_SCALE, SKV_X_DEC_L1, SKV_X_REL_VETO };

typedef struct {
    char magic[8];         /* SKV_SHARD_MAGIC */
    uint32_t version;      /* 2 */
    uint32_t header_bytes; /* 4096 */
    uint32_t n_sections;   /* SKV_SHARD_NSEC */
    uint32_t flags;        /* 0 (reserved) */
    int64_t file_bytes;    /* exact file size */
    int64_t geo[SKV_SHARD_NGEO];
    int64_t off[SKV_SHARD_NSEC];
    int64_t len[SKV_SHARD_NSEC];
    uint64_t sec_hash[SKV_SHARD_NSEC];
    skv_preset presets[SKV_N_PRESETS];
    int64_t n_dead;   /* tombstones in the dead section */
    char writer[32];  /* "skv-engine x.y.z" (informational, covered by check) */
    uint64_t check;   /* XXH64 of the 4096-byte header with this field zeroed */
    /* v3 extension (all zero in v2 files) */
    uint32_t n_ext;     /* SKV_SHARD_NEXT (v3) or 0 (v2) */
    uint32_t ext_flags; /* 0 (reserved) */
    int64_t ext_geo[SKV_SHARD_NEXT_SLOTS]; /* [0] n_dec, [1] has_rel_veto, rest 0 */
    int64_t ext_off[SKV_SHARD_NEXT_SLOTS];
    int64_t ext_len[SKV_SHARD_NEXT_SLOTS];
    uint64_t ext_hash[SKV_SHARD_NEXT_SLOTS];
} skv_shard_hdr;

/* Standalone 2-level coarse-centroid c6 IVF mmap shard format (SKVIVF01) */
#define SKV_IVF_MAGIC "SKVIVF01"
#define SKV_IVF_VERSION 1u
#define SKV_IVF_HASH_SEED 0x534B5649ULL /* "SKVI" */
#define SKV_IVF_NSEC 6

enum {
    SKV_IVF_S_C1,
    SKV_IVF_S_C1_OFF,
    SKV_IVF_S_C2,
    SKV_IVF_S_C2_OFF,
    SKV_IVF_S_KEYS, /* starts on a 2 MiB boundary */
    SKV_IVF_S_IDS
};
#define SKV_IVF_FIRST_KEYS SKV_IVF_S_KEYS

typedef struct {
    char magic[8];         /* SKV_IVF_MAGIC */
    uint32_t version;      /* SKV_IVF_VERSION */
    uint32_t header_bytes; /* 4096 */
    uint32_t n_sections;   /* SKV_IVF_NSEC */
    uint32_t flags;        /* 0 */
    int64_t file_bytes;    /* exact file size */
    int64_t n_keys;
    int64_t row_stride;
    int32_t d;
    int32_t n_coarse;
    int32_t n_fine;
    int32_t default_nprobe1;
    int32_t default_nprobe2;
    int32_t reserved0;
    int64_t off[SKV_IVF_NSEC];
    int64_t len[SKV_IVF_NSEC];
    uint64_t sec_hash[SKV_IVF_NSEC];
    char writer[32];
    uint64_t check; /* XXH64 of 4096-byte header with check zeroed */
} skv_ivf_hdr;

#endif /* SKV_SHARD_FORMAT_H */
