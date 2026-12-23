/* drsp1.h: freestanding iso c11 kernel of the drsp1 universal scene protocol.
 *
 * mirrors proofs/lean/drsp1_spec.lean: the lattice maps on z_m x z_m (m = 22500 * 2^16),
 * the 80-byte wire primitive, stream validation and the 224-byte imp-9 scene seal.
 * both gpu engines link this kernel; the gpu kernels run the same 32-bit maps.
 */
#ifndef DENSERENDER_DRSP1_H
#define DENSERENDER_DRSP1_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DRSP1_LATTICE_MODULUS 1474560000u /* 22500 * 2^16 = 2^18 * 3^2 * 5^4 */
#define DRSP1_MAGIC 0x50535244u           /* bytes 'D' 'R' 'S' 'P' */
#define DRSP1_VERSION 1u
#define DRSP1_HEADER_BYTES 80u
#define DRSP1_RECORD_BYTES 80u
#define DRSP1_SEAL_BYTES 224u
#define DRSP1_SEAL_DOMAIN 0x44525031u     /* 'DRP1' */
#define DRSP1_KINDS 4u
#define DRSP1_SAMPLES_MIN 2u
#define DRSP1_SAMPLES_MAX 64u

/* primitive kinds, stored in bits 0-7 of the tag word */
enum {
    DRSP1_POINT_SPLAT = 0,
    DRSP1_PHASE_RIBBON = 1,
    DRSP1_FILAMENT_ARC = 2,
    DRSP1_ANALYTIC_ORB = 3
};

/* seal status */
enum {
    DRSP1_VERIFIED = 0,
    DRSP1_ALTERED = 1,
    DRSP1_NONCONFORMING_PEER = 2,
    DRSP1_STATE_MISMATCH = 3
};

/* stream validation results */
enum {
    DRSP1_CONFORMING = 0,
    DRSP1_NC_SHORT_STREAM = 1,
    DRSP1_NC_MAGIC = 2,
    DRSP1_NC_VERSION = 3,
    DRSP1_NC_LAYOUT = 4,
    DRSP1_NC_MODULUS = 5,
    DRSP1_NC_COUNT = 6,
    DRSP1_NC_SAMPLES = 7,
    DRSP1_NC_KIND_ORDER = 8,
    DRSP1_NC_LATTICE_WORD = 9,
    DRSP1_NC_FLOAT_WORD = 10,
    DRSP1_NC_RANGE = 11
};

/* 80-byte stream header: one record-sized row ahead of the records */
typedef struct {
    uint32_t magic;           /*  0 DRSP1_MAGIC */
    uint32_t version;         /*  4 DRSP1_VERSION */
    uint32_t header_bytes;    /*  8 80 */
    uint32_t record_bytes;    /* 12 80 */
    uint32_t lattice_modulus; /* 16 1474560000 */
    uint32_t flags;           /* 20 zero */
    uint64_t count;           /* 24 records in the stream */
    uint64_t kind_count[4];   /* 32 records of each kind; records are grouped by kind, ascending */
    uint32_t trail_samples;   /* 64 samples of one phase_ribbon trail */
    uint32_t arc_samples;     /* 68 samples of one filament_arc */
    uint32_t reserved[2];     /* 72 zero */
} drsp1_header_t;

/* 80-byte wire primitive: five 16-byte rows, little-endian */
typedef struct {
    float    pos[3];    /*  0 world-space anchor */
    float    radius;    /* 12 physical radius, world units */
    float    vec_a[3];  /* 16 orbit semi-axis a, or the arc tangent at the anchor */
    float    intensity; /* 28 emission intensity */
    float    vec_b[3];  /* 32 orbit semi-axis b, or the arc end node */
    float    opacity;   /* 44 extinction opacity in [0, 1] */
    float    color[3];  /* 48 linear scene rgb */
    uint32_t tag;       /* 60 kind (bits 0-7), shape (bits 8-15), cluster (bits 16-31) */
    uint32_t p0;        /* 64 primary phase on z_m */
    uint32_t l0;        /* 68 secondary phase on z_m */
    uint32_t dp;        /* 72 primary increment per frame */
    uint32_t dl;        /* 76 secondary increment per frame */
} drsp1_primitive_t;

_Static_assert(sizeof(drsp1_header_t) == DRSP1_HEADER_BYTES, "drsp1 header is 80 bytes");
_Static_assert(sizeof(drsp1_primitive_t) == DRSP1_RECORD_BYTES, "drsp1 primitive is 80 bytes");

/* one blob of the canonical sealed payload; the payload is, for each span, le64(len) then the bytes */
typedef struct {
    const uint8_t *data;
    uint64_t len;
} drsp1_span_t;

typedef struct {
    uint64_t k[4];
    uint32_t carrier_key;
    uint32_t domain;
    uint8_t key16[16];
} drsp1_seal_keys_t;

/* ---- lattice maps on z_m (operands below m) ---- */
uint32_t drsp1_addmod(uint32_t a, uint32_t b);
uint32_t drsp1_negmod(uint32_t d);
uint32_t drsp1_mulmod(uint32_t f, uint32_t d);
uint32_t drsp1_phase_at(uint32_t p0, uint32_t dp, uint64_t frame);

/* one frame forward (reverse = 0) or backward (reverse = 1) on the 2n state words (p, l per primitive) */
void drsp1_lattice_step(uint32_t *state, const drsp1_primitive_t *prims, uint64_t n, int reverse);
/* direct o(1) map of every primitive to `frame`: state[2i] = p0 + frame * dp, state[2i+1] = l0 + frame * dl */
void drsp1_lattice_compose(uint32_t *state, const drsp1_primitive_t *prims, uint64_t n, uint64_t frame);

/* ---- stream validation ---- */
int drsp1_pack_validate(const uint8_t *stream, uint64_t stream_bytes, drsp1_header_t *header_out,
                        uint64_t *record_index_out);
const char *drsp1_reason(int validate_code);
const char *drsp1_status_name(int seal_status);
uint32_t drsp1_kind_of(uint32_t tag);

/* ---- 224-byte imp-9 scene seal ---- */
void drsp1_seal_keys(const uint8_t key16[16], uint32_t domain, drsp1_seal_keys_t *keys);
uint64_t drsp1_seal_payload_bytes(const drsp1_span_t *parts, uint32_t n_parts);
uint64_t drsp1_seal_carrier_count(uint64_t payload_bytes);
/* adds the terms of carriers [idx_lo, idx_hi) into sum; ranges add in any order */
void drsp1_seal_terms(const drsp1_seal_keys_t *keys, const drsp1_span_t *parts, uint32_t n_parts,
                      uint64_t idx_lo, uint64_t idx_hi, uint64_t sum[2]);
void drsp1_seal_finish(const drsp1_seal_keys_t *keys, uint32_t epoch, uint64_t payload_bytes,
                       const uint64_t sum[2], uint8_t out224[DRSP1_SEAL_BYTES]);
void drsp1_seal_pack_224(const drsp1_span_t *parts, uint32_t n_parts, uint32_t domain, uint32_t epoch,
                         const uint8_t key16[16], uint8_t out224[DRSP1_SEAL_BYTES]);
int drsp1_seal_compare_224(const uint8_t *seal, uint64_t seal_bytes, const uint8_t expected224[DRSP1_SEAL_BYTES]);
int drsp1_seal_verify_224(const uint8_t *seal, uint64_t seal_bytes, const drsp1_span_t *parts,
                          uint32_t n_parts, uint32_t domain, uint32_t epoch, const uint8_t key16[16]);

void drsp1_sha256(const uint8_t *data, uint64_t len, uint8_t out32[32]);
void drsp1_siphash24_128(const uint8_t key16[16], const uint8_t *msg, uint64_t len, uint8_t out16[16]);

extern const uint8_t drsp1_default_seal_key[16];

typedef struct {
    uint32_t checks;
    uint32_t failures;
    uint32_t negative_controls_refused;
    uint32_t reserved;
    uint64_t parity_digest;
    uint8_t seal_sha256[32];
} drsp1_selftest_report_t;

/* returns the number of failed checks; zero is a pass */
int drsp1_selftest(drsp1_selftest_report_t *report);

#ifdef __cplusplus
}
#endif

#endif
