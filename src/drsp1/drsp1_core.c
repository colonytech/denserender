/* drsp1_core.c: freestanding iso c11 kernel of the drsp1 universal scene protocol.
 *
 * lattice maps, stream validation and the 224-byte imp-9 scene seal. every map here has its
 * statement in proofs/lean/drsp1_spec.lean; the metal and wgsl kernels run the same 32-bit maps.
 * build with -DDENSERENDER_DRSP1_LIBRARY for the engine library, without it for the self-test.
 */
#include "drsp1.h"

#define M DRSP1_LATTICE_MODULUS

const uint8_t drsp1_default_seal_key[16] = {'D', 'E', 'N', 'S', 'E', 'R', 'E', 'N',
                                            'D', 'E', 'R', '2', '2', '4', 'S', '9'};

/* ------------------------------------------------------------------ lattice maps */

/* gpu_addmod of the lean spec: operands below m, sum below 2^32 */
uint32_t drsp1_addmod(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return s >= M ? s - M : s;
}

uint32_t drsp1_negmod(uint32_t d) { return d == 0u ? 0u : M - d; }

/* gpu_mulmod of the lean spec: 32 halvings of the frame index, shift-add on 32-bit words */
uint32_t drsp1_mulmod(uint32_t f, uint32_t d) {
    uint32_t acc = 0u, base = d;
    for (int i = 0; i < 32; ++i) {
        if (f & 1u) acc = drsp1_addmod(acc, base);
        base = drsp1_addmod(base, base);
        f >>= 1;
    }
    return acc;
}

/* drsp1_gpu_frame_jump_exact: the frame index reduces modulo m, then one multiply and one add */
uint32_t drsp1_phase_at(uint32_t p0, uint32_t dp, uint64_t frame) {
    return drsp1_addmod(p0, drsp1_mulmod((uint32_t)(frame % (uint64_t)M), dp));
}

void drsp1_lattice_step(uint32_t *state, const drsp1_primitive_t *prims, uint64_t n, int reverse) {
    for (uint64_t i = 0; i < n; ++i) {
        uint32_t ip = reverse ? drsp1_negmod(prims[i].dp) : prims[i].dp;
        uint32_t il = reverse ? drsp1_negmod(prims[i].dl) : prims[i].dl;
        state[2u * i] = drsp1_addmod(state[2u * i], ip);
        state[2u * i + 1u] = drsp1_addmod(state[2u * i + 1u], il);
    }
}

void drsp1_lattice_compose(uint32_t *state, const drsp1_primitive_t *prims, uint64_t n, uint64_t frame) {
    uint32_t f = (uint32_t)(frame % (uint64_t)M);
    for (uint64_t i = 0; i < n; ++i) {
        state[2u * i] = drsp1_addmod(prims[i].p0, drsp1_mulmod(f, prims[i].dp));
        state[2u * i + 1u] = drsp1_addmod(prims[i].l0, drsp1_mulmod(f, prims[i].dl));
    }
}

/* ------------------------------------------------------------------ little-endian loads */

static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t le64(const uint8_t *p) { return (uint64_t)le32(p) | ((uint64_t)le32(p + 4) << 32); }

static void put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void put64(uint8_t *p, uint64_t v) {
    put32(p, (uint32_t)v);
    put32(p + 4, (uint32_t)(v >> 32));
}

/* ------------------------------------------------------------------ stream validation */

uint32_t drsp1_kind_of(uint32_t tag) { return tag & 0xffu; }

const char *drsp1_reason(int code) {
    switch (code) {
    case DRSP1_CONFORMING: return "conforming";
    case DRSP1_NC_SHORT_STREAM: return "nonconforming_peer: stream length differs from its header";
    case DRSP1_NC_MAGIC: return "nonconforming_peer: magic";
    case DRSP1_NC_VERSION: return "nonconforming_peer: version";
    case DRSP1_NC_LAYOUT: return "nonconforming_peer: header or record size";
    case DRSP1_NC_MODULUS: return "nonconforming_peer: lattice modulus";
    case DRSP1_NC_COUNT: return "nonconforming_peer: record count";
    case DRSP1_NC_SAMPLES: return "nonconforming_peer: trail or arc sample count";
    case DRSP1_NC_KIND_ORDER: return "nonconforming_peer: record kind outside its segment";
    case DRSP1_NC_LATTICE_WORD: return "state_mismatch: lattice word at or above the modulus";
    case DRSP1_NC_FLOAT_WORD: return "state_mismatch: float word is infinite or nan";
    case DRSP1_NC_RANGE: return "state_mismatch: radius, intensity, opacity or colour outside its range";
    default: return "nonconforming_peer";
    }
}

const char *drsp1_status_name(int status) {
    switch (status) {
    case DRSP1_VERIFIED: return "verified";
    case DRSP1_ALTERED: return "altered";
    case DRSP1_NONCONFORMING_PEER: return "nonconforming_peer";
    default: return "state_mismatch";
    }
}

static int float_finite(uint32_t w) { return (w & 0x7f800000u) != 0x7f800000u; }
/* non-negative float: sign clear, or negative zero */
static int float_nonneg(uint32_t w) { return (w >> 31) == 0u || w == 0x80000000u; }
/* float in [0, 1] */
static int float_unit(uint32_t w) { return float_nonneg(w) && (w & 0x7fffffffu) <= 0x3f800000u; }

int drsp1_pack_validate(const uint8_t *stream, uint64_t stream_bytes, drsp1_header_t *header_out,
                        uint64_t *record_index_out) {
    if (record_index_out) *record_index_out = UINT64_MAX;
    if (!stream || stream_bytes < DRSP1_HEADER_BYTES) return DRSP1_NC_SHORT_STREAM;
    drsp1_header_t h;
    h.magic = le32(stream + 0);
    h.version = le32(stream + 4);
    h.header_bytes = le32(stream + 8);
    h.record_bytes = le32(stream + 12);
    h.lattice_modulus = le32(stream + 16);
    h.flags = le32(stream + 20);
    h.count = le64(stream + 24);
    for (int k = 0; k < 4; ++k) h.kind_count[k] = le64(stream + 32 + 8 * k);
    h.trail_samples = le32(stream + 64);
    h.arc_samples = le32(stream + 68);
    h.reserved[0] = le32(stream + 72);
    h.reserved[1] = le32(stream + 76);
    if (header_out) *header_out = h;
    if (h.magic != DRSP1_MAGIC) return DRSP1_NC_MAGIC;
    if (h.version != DRSP1_VERSION) return DRSP1_NC_VERSION;
    if (h.header_bytes != DRSP1_HEADER_BYTES || h.record_bytes != DRSP1_RECORD_BYTES) return DRSP1_NC_LAYOUT;
    if (h.flags != 0u || h.reserved[0] != 0u || h.reserved[1] != 0u) return DRSP1_NC_LAYOUT;
    if (h.lattice_modulus != M) return DRSP1_NC_MODULUS;
    uint64_t total = 0;
    for (int k = 0; k < 4; ++k) {
        if (h.kind_count[k] > h.count || total > h.count - h.kind_count[k]) return DRSP1_NC_COUNT;
        total += h.kind_count[k];
    }
    if (total != h.count) return DRSP1_NC_COUNT;
    if (h.count > (UINT64_MAX - DRSP1_HEADER_BYTES) / DRSP1_RECORD_BYTES) return DRSP1_NC_COUNT;
    if (h.trail_samples < DRSP1_SAMPLES_MIN || h.trail_samples > DRSP1_SAMPLES_MAX) return DRSP1_NC_SAMPLES;
    if (h.arc_samples < DRSP1_SAMPLES_MIN || h.arc_samples > DRSP1_SAMPLES_MAX) return DRSP1_NC_SAMPLES;
    if (stream_bytes != DRSP1_HEADER_BYTES + h.count * DRSP1_RECORD_BYTES) return DRSP1_NC_SHORT_STREAM;

    uint64_t seg_end = 0, idx = 0;
    for (uint32_t kind = 0; kind < DRSP1_KINDS; ++kind) {
        seg_end += h.kind_count[kind];
        for (; idx < seg_end; ++idx) {
            const uint8_t *r = stream + DRSP1_HEADER_BYTES + idx * DRSP1_RECORD_BYTES;
            if (record_index_out) *record_index_out = idx;
            if (drsp1_kind_of(le32(r + 60)) != kind) return DRSP1_NC_KIND_ORDER;
            for (int w = 0; w < 4; ++w)
                if (le32(r + 64 + 4 * w) >= M) return DRSP1_NC_LATTICE_WORD;
            for (int w = 0; w < 15; ++w)
                if (!float_finite(le32(r + 4 * w))) return DRSP1_NC_FLOAT_WORD;
            if (!float_nonneg(le32(r + 12)) || !float_nonneg(le32(r + 28)) || !float_unit(le32(r + 44)) ||
                !float_nonneg(le32(r + 48)) || !float_nonneg(le32(r + 52)) || !float_nonneg(le32(r + 56)))
                return DRSP1_NC_RANGE;
        }
    }
    if (record_index_out) *record_index_out = UINT64_MAX;
    return DRSP1_CONFORMING;
}

/* ------------------------------------------------------------------ sha-256 */

static const uint32_t sha_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

static uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha_block(uint32_t s[8], const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) |
               (uint32_t)p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = ror32(w[i - 15], 7) ^ ror32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ror32(w[i - 2], 17) ^ ror32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + (ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25)) + ((e & f) ^ (~e & g)) + sha_k[i] + w[i];
        uint32_t t2 = (ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    s[0] += a;
    s[1] += b;
    s[2] += c;
    s[3] += d;
    s[4] += e;
    s[5] += f;
    s[6] += g;
    s[7] += h;
}

void drsp1_sha256(const uint8_t *data, uint64_t len, uint8_t out32[32]) {
    uint32_t s[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t off = 0;
    for (; off + 64 <= len; off += 64) sha_block(s, data + off);
    uint8_t tail[128];
    uint64_t rem = len - off;
    for (uint64_t i = 0; i < rem; ++i) tail[i] = data[off + i];
    tail[rem] = 0x80u;
    uint64_t padded = rem + 1 <= 56 ? 64 : 128;
    for (uint64_t i = rem + 1; i < padded; ++i) tail[i] = 0;
    uint64_t bits = len * 8u;
    for (int i = 0; i < 8; ++i) tail[padded - 1 - (uint64_t)i] = (uint8_t)(bits >> (8 * i));
    sha_block(s, tail);
    if (padded == 128) sha_block(s, tail + 64);
    for (int i = 0; i < 8; ++i) {
        out32[4 * i] = (uint8_t)(s[i] >> 24);
        out32[4 * i + 1] = (uint8_t)(s[i] >> 16);
        out32[4 * i + 2] = (uint8_t)(s[i] >> 8);
        out32[4 * i + 3] = (uint8_t)s[i];
    }
}

/* ------------------------------------------------------------------ siphash-2-4-128 */

static uint64_t rol64(uint64_t x, int n) { return (x << n) | (x >> (64 - n)); }

#define SIPROUND(v0, v1, v2, v3)                                                                             \
    do {                                                                                                     \
        v0 += v1;                                                                                            \
        v1 = rol64(v1, 13) ^ v0;                                                                             \
        v0 = rol64(v0, 32);                                                                                  \
        v2 += v3;                                                                                            \
        v3 = rol64(v3, 16) ^ v2;                                                                             \
        v0 += v3;                                                                                            \
        v3 = rol64(v3, 21) ^ v0;                                                                             \
        v2 += v1;                                                                                            \
        v1 = rol64(v1, 17) ^ v2;                                                                             \
        v2 = rol64(v2, 32);                                                                                  \
    } while (0)

static void sip_finish(uint64_t v0, uint64_t v1, uint64_t v2, uint64_t v3, uint64_t b, uint64_t out[2]) {
    v3 ^= b;
    SIPROUND(v0, v1, v2, v3);
    SIPROUND(v0, v1, v2, v3);
    v0 ^= b;
    v2 ^= 0xeeu;
    for (int i = 0; i < 4; ++i) SIPROUND(v0, v1, v2, v3);
    out[0] = v0 ^ v1 ^ v2 ^ v3;
    v1 ^= 0xddu;
    for (int i = 0; i < 4; ++i) SIPROUND(v0, v1, v2, v3);
    out[1] = v0 ^ v1 ^ v2 ^ v3;
}

static void sip128_words(uint64_t k0, uint64_t k1, const uint8_t *msg, uint64_t len, uint64_t out[2]) {
    uint64_t v0 = 0x736f6d6570736575ull ^ k0;
    uint64_t v1 = 0x646f72616e646f6dull ^ k1 ^ 0xeeu;
    uint64_t v2 = 0x6c7967656e657261ull ^ k0;
    uint64_t v3 = 0x7465646279746573ull ^ k1;
    uint64_t full = len & ~(uint64_t)7;
    for (uint64_t off = 0; off < full; off += 8) {
        uint64_t m = le64(msg + off);
        v3 ^= m;
        SIPROUND(v0, v1, v2, v3);
        SIPROUND(v0, v1, v2, v3);
        v0 ^= m;
    }
    uint64_t b = (len & 0xffu) << 56;
    for (uint64_t i = full; i < len; ++i) b |= (uint64_t)msg[i] << (8 * (i - full));
    sip_finish(v0, v1, v2, v3, b, out);
}

void drsp1_siphash24_128(const uint8_t key16[16], const uint8_t *msg, uint64_t len, uint8_t out16[16]) {
    uint64_t o[2];
    sip128_words(le64(key16), le64(key16 + 8), msg, len, o);
    put64(out16, o[0]);
    put64(out16 + 8, o[1]);
}

/* the 24-byte term message le64(idx) || w0 w1 w2 w3 as three whole blocks */
static void sip128_term(uint64_t k0, uint64_t k1, uint64_t idx, const uint32_t w[4], uint64_t out[2]) {
    uint64_t v0 = 0x736f6d6570736575ull ^ k0;
    uint64_t v1 = 0x646f72616e646f6dull ^ k1 ^ 0xeeu;
    uint64_t v2 = 0x6c7967656e657261ull ^ k0;
    uint64_t v3 = 0x7465646279746573ull ^ k1;
    uint64_t m[3] = {idx, (uint64_t)w[0] | ((uint64_t)w[1] << 32), (uint64_t)w[2] | ((uint64_t)w[3] << 32)};
    for (int i = 0; i < 3; ++i) {
        v3 ^= m[i];
        SIPROUND(v0, v1, v2, v3);
        SIPROUND(v0, v1, v2, v3);
        v0 ^= m[i];
    }
    sip_finish(v0, v1, v2, v3, (uint64_t)24 << 56, out);
}

/* ------------------------------------------------------------------ pass-h carriers */

#define PASS_H_PREFIX 0x3f000000u
#define PASS_H_MANTISSA 0x007fffffu

static uint32_t pass_h_mac32(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t idx, uint32_t key) {
    uint32_t a = m0 ^ (key + 0x9e3779b9u);
    uint32_t b = m1 ^ (idx * 2654435761u + 0x85ebca6bu);
    uint32_t c = m2 ^ ((key ^ idx) * 2246822519u + 0xc2b2ae35u);
    a += b;
    c = ror32(c ^ a, 13);
    b += c;
    a = ror32(a ^ b, 7);
    c += a;
    b = ror32(b ^ c, 17);
    a += b;
    c = ror32(c ^ a, 11);
    return (a ^ b ^ c) * 0x27d4eb2fu;
}

static void pack_carrier(uint64_t bits56, uint32_t trit, uint32_t idx, uint32_t key, uint32_t w[4]) {
    uint32_t lo = (uint32_t)bits56 ^ (idx * 2654435761u + 0x9e3779b9u);
    uint32_t hi = ((uint32_t)(bits56 >> 32) ^ (idx * 2246822519u + 0x85ebca6bu)) & 0x00ffffffu;
    uint32_t parity = (lo ^ hi ^ (trit * 0x5a5u)) & 0x7ffu;
    uint32_t a = lo & PASS_H_MANTISSA;
    uint32_t b = (lo >> 23) | ((hi & 0x3fffu) << 9);
    uint32_t c = (hi >> 14) | ((trit & 3u) << 10) | (parity << 12);
    w[0] = PASS_H_PREFIX | a;
    w[1] = PASS_H_PREFIX | b;
    w[2] = PASS_H_PREFIX | c;
    w[3] = pass_h_mac32(a, b, c, idx, key);
}

/* ------------------------------------------------------------------ canonical payload cursor */

typedef struct {
    const drsp1_span_t *parts;
    uint32_t n_parts;
    uint32_t part; /* current span */
    uint64_t at;   /* offset inside the framed span: 8 length bytes, then the data */
} cursor_t;

uint64_t drsp1_seal_payload_bytes(const drsp1_span_t *parts, uint32_t n_parts) {
    uint64_t total = 0;
    for (uint32_t i = 0; i < n_parts; ++i) total += 8u + parts[i].len;
    return total;
}

uint64_t drsp1_seal_carrier_count(uint64_t payload_bytes) {
    return payload_bytes == 0u ? 1u : (payload_bytes + 6u) / 7u;
}

static void cursor_seek(cursor_t *c, const drsp1_span_t *parts, uint32_t n_parts, uint64_t offset) {
    c->parts = parts;
    c->n_parts = n_parts;
    c->part = 0;
    c->at = offset;
    while (c->part < n_parts && c->at >= 8u + parts[c->part].len) {
        c->at -= 8u + parts[c->part].len;
        c->part += 1u;
    }
}

/* the next seven payload bytes as a 56-bit little-endian word; bytes past the end read as absent */
static uint64_t cursor_take7(cursor_t *c) {
    if (c->part < c->n_parts) {
        const drsp1_span_t *s = &c->parts[c->part];
        if (c->at >= 8u && s->len - (c->at - 8u) >= 8u) {
            uint64_t v = le64(s->data + (c->at - 8u)) & 0x00ffffffffffffffull;
            c->at += 7u;
            return v;
        }
    }
    uint64_t v = 0;
    for (int i = 0; i < 7; ++i) {
        while (c->part < c->n_parts && c->at >= 8u + c->parts[c->part].len) {
            c->at -= 8u + c->parts[c->part].len;
            c->part += 1u;
        }
        if (c->part >= c->n_parts) break;
        const drsp1_span_t *s = &c->parts[c->part];
        uint8_t byte = c->at < 8u ? (uint8_t)(s->len >> (8u * c->at)) : s->data[c->at - 8u];
        v |= (uint64_t)byte << (8 * i);
        c->at += 1u;
    }
    return v;
}

/* ------------------------------------------------------------------ 224-byte imp-9 scene seal */

void drsp1_seal_keys(const uint8_t key16[16], uint32_t domain, drsp1_seal_keys_t *keys) {
    uint8_t msg[16], d[16];
    put32(msg, domain);
    put64(msg + 8, 0x5345414c32323439ull);
    msg[4] = 'L';
    msg[5] = 'A';
    msg[6] = 'N';
    msg[7] = 'E';
    drsp1_siphash24_128(key16, msg, 16, d);
    keys->k[0] = le64(d);
    keys->k[1] = le64(d + 8);
    msg[7] = '2';
    drsp1_siphash24_128(key16, msg, 16, d);
    keys->k[2] = le64(d);
    keys->k[3] = le64(d + 8);
    msg[4] = 'C';
    msg[5] = 'A';
    msg[6] = 'R';
    msg[7] = 'R';
    drsp1_siphash24_128(key16, msg, 16, d);
    keys->carrier_key = le32(d);
    keys->domain = domain;
    for (int i = 0; i < 16; ++i) keys->key16[i] = key16[i];
}

void drsp1_seal_terms(const drsp1_seal_keys_t *keys, const drsp1_span_t *parts, uint32_t n_parts,
                      uint64_t idx_lo, uint64_t idx_hi, uint64_t sum[2]) {
    cursor_t c;
    cursor_seek(&c, parts, n_parts, idx_lo * 7u);
    uint64_t tk0 = keys->k[0] ^ keys->k[2], tk1 = keys->k[1] ^ keys->k[3];
    uint64_t lo = 0, hi = 0;
    for (uint64_t idx = idx_lo; idx < idx_hi; ++idx) {
        uint32_t w[4];
        uint64_t t[2];
        pack_carrier(cursor_take7(&c), 0u, (uint32_t)idx, keys->carrier_key, w);
        sip128_term(tk0, tk1, idx, w, t);
        lo += t[0];
        hi += t[1];
    }
    sum[0] += lo;
    sum[1] += hi;
}

void drsp1_seal_finish(const drsp1_seal_keys_t *keys, uint32_t epoch, uint64_t payload_bytes,
                       const uint64_t sum[2], uint8_t out224[DRSP1_SEAL_BYTES]) {
    uint32_t domain = keys->domain;
    uint8_t hk[16], msg[32], tag[16];
    put64(hk, keys->k[0] ^ 0x4845414445523031ull);
    put64(hk + 8, keys->k[3] ^ 0x4845414445523032ull);
    put64(msg, sum[0]);
    put64(msg + 8, sum[1]);
    put64(msg + 16, payload_bytes);
    put64(msg + 24, (uint64_t)domain | ((uint64_t)epoch << 32));
    drsp1_siphash24_128(hk, msg, 32, tag);
    uint64_t t0 = le64(tag), t1 = le64(tag + 8);
    uint32_t hkey = keys->carrier_key ^ 0x5345414cu;
    const uint64_t m56 = ((uint64_t)1 << 56) - 1u;
    uint64_t bits[4] = {
        (payload_bytes & 0xffffffffull) | ((uint64_t)(domain & 0x00ffffffu) << 32),
        (uint64_t)(domain >> 24) | ((uint64_t)epoch << 8) | ((t0 & 0xffffull) << 40),
        ((t0 >> 16) | (t1 << 48)) & m56,
        t1 >> 8,
    };
    uint8_t *hdr64 = out224;
    for (uint32_t j = 0; j < 4; ++j) {
        uint32_t w[4];
        pack_carrier(bits[j], 2u, j, hkey, w);
        for (uint32_t i = 0; i < 4; ++i) put32(hdr64 + 16u * j + 4u * i, w[i]);
    }
    /* 160-byte hwm1-oracle envelope: magic, domain, epoch, key chain, previous hash, world root,
     * merkle root of the header, and the keyed tag over those 144 bytes */
    uint8_t wr_in[88], world_root[32], dk_in[36], dk_chain[32], prev_hash[32], dom4[4];
    for (int i = 0; i < 64; ++i) wr_in[i] = hdr64[i];
    put64(wr_in + 64, sum[0]);
    put64(wr_in + 72, sum[1]);
    put64(wr_in + 80, payload_bytes);
    drsp1_sha256(wr_in, 88, world_root);
    dk_in[0] = 'D';
    dk_in[1] = 'K';
    dk_in[2] = 'C';
    dk_in[3] = 'H';
    for (int i = 0; i < 32; ++i) dk_in[4 + i] = world_root[i];
    drsp1_sha256(dk_in, 36, dk_chain);
    put32(dom4, domain);
    drsp1_sha256(dom4, 4, prev_hash);
    uint8_t lv[16][32], pair[64];
    for (int i = 0; i < 16; ++i) drsp1_sha256(hdr64 + 4 * i, 4, lv[i]);
    for (int n = 16; n > 1; n /= 2)
        for (int i = 0; i < n / 2; ++i) {
            for (int b = 0; b < 32; ++b) {
                pair[b] = lv[2 * i][b];
                pair[32 + b] = lv[2 * i + 1][b];
            }
            drsp1_sha256(pair, 64, lv[i]);
        }
    uint8_t *o = out224 + 64;
    put32(o, 0x4f4d5748u);
    put32(o + 4, domain);
    put64(o + 8, (uint64_t)epoch);
    for (int i = 0; i < 32; ++i) {
        o[16 + i] = dk_chain[i];
        o[48 + i] = prev_hash[i];
        o[80 + i] = world_root[i];
        o[112 + i] = lv[0][i];
    }
    drsp1_siphash24_128(keys->key16, o, 144, o + 144);
}

void drsp1_seal_pack_224(const drsp1_span_t *parts, uint32_t n_parts, uint32_t domain, uint32_t epoch,
                         const uint8_t key16[16], uint8_t out224[DRSP1_SEAL_BYTES]) {
    drsp1_seal_keys_t keys;
    drsp1_seal_keys(key16, domain, &keys);
    uint64_t nbytes = drsp1_seal_payload_bytes(parts, n_parts);
    uint64_t sum[2] = {0, 0};
    drsp1_seal_terms(&keys, parts, n_parts, 0, drsp1_seal_carrier_count(nbytes), sum);
    drsp1_seal_finish(&keys, epoch, nbytes, sum, out224);
}

/* seal_check of the lean spec: an absent seal is a state_mismatch, any other length a
 * nonconforming_peer, and a 224-byte seal is verified exactly when every byte equals the
 * recomputed seal */
int drsp1_seal_compare_224(const uint8_t *seal, uint64_t seal_bytes,
                           const uint8_t expected224[DRSP1_SEAL_BYTES]) {
    if (!seal || seal_bytes == 0u) return DRSP1_STATE_MISMATCH;
    if (seal_bytes != DRSP1_SEAL_BYTES) return DRSP1_NONCONFORMING_PEER;
    uint32_t diff = 0;
    for (uint32_t i = 0; i < DRSP1_SEAL_BYTES; ++i) diff |= (uint32_t)(seal[i] ^ expected224[i]);
    return diff == 0u ? DRSP1_VERIFIED : DRSP1_ALTERED;
}

int drsp1_seal_verify_224(const uint8_t *seal, uint64_t seal_bytes, const drsp1_span_t *parts,
                          uint32_t n_parts, uint32_t domain, uint32_t epoch, const uint8_t key16[16]) {
    if (!seal || seal_bytes == 0u) return DRSP1_STATE_MISMATCH;
    if (seal_bytes != DRSP1_SEAL_BYTES) return DRSP1_NONCONFORMING_PEER;
    uint8_t expected[DRSP1_SEAL_BYTES];
    drsp1_seal_pack_224(parts, n_parts, domain, epoch, key16, expected);
    return drsp1_seal_compare_224(seal, seal_bytes, expected);
}

/* ------------------------------------------------------------------ self-test */

static uint64_t mix64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ull;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void put_float(uint8_t *p, float v) {
    union {
        float f;
        uint32_t u;
    } x;
    x.f = v;
    put32(p, x.u);
}

#define SELFTEST_RECORDS 5u
#define SELFTEST_BYTES (DRSP1_HEADER_BYTES + SELFTEST_RECORDS * DRSP1_RECORD_BYTES)

/* a deterministic five-record stream: two splats, one ribbon, one arc, one orb */
static void selftest_stream(uint8_t *s) {
    for (uint32_t i = 0; i < SELFTEST_BYTES; ++i) s[i] = 0;
    put32(s + 0, DRSP1_MAGIC);
    put32(s + 4, DRSP1_VERSION);
    put32(s + 8, DRSP1_HEADER_BYTES);
    put32(s + 12, DRSP1_RECORD_BYTES);
    put32(s + 16, M);
    put64(s + 24, SELFTEST_RECORDS);
    put64(s + 32, 2);
    put64(s + 40, 1);
    put64(s + 48, 1);
    put64(s + 56, 1);
    put32(s + 64, 16);
    put32(s + 68, 24);
    static const uint32_t kinds[SELFTEST_RECORDS] = {0, 0, 1, 2, 3};
    for (uint32_t i = 0; i < SELFTEST_RECORDS; ++i) {
        uint8_t *r = s + DRSP1_HEADER_BYTES + i * DRSP1_RECORD_BYTES;
        float fi = (float)i;
        put_float(r + 0, 1.0f + fi);
        put_float(r + 4, -2.0f + 0.5f * fi);
        put_float(r + 8, 0.25f * fi);
        put_float(r + 12, 0.125f + 0.0625f * fi);
        put_float(r + 16, 3.0f);
        put_float(r + 20, 0.0f);
        put_float(r + 24, 0.5f * fi);
        put_float(r + 28, 1.5f + fi);
        put_float(r + 32, 0.0f);
        put_float(r + 36, 2.0f);
        put_float(r + 40, -0.25f * fi);
        put_float(r + 44, 0.125f * fi);
        put_float(r + 48, 1.0f);
        put_float(r + 52, 0.5f);
        put_float(r + 56, 0.25f);
        put32(r + 60, kinds[i] | ((17u * i) << 8) | ((i + 1u) << 16));
        put32(r + 64, 1000003u * (i + 1u));
        put32(r + 68, 777u * (i + 3u));
        put32(r + 72, 65536u * (i + 1u));
        put32(r + 76, M - 1u - i);
    }
}

int drsp1_selftest(drsp1_selftest_report_t *report) {
    uint32_t checks = 0, failures = 0, negatives = 0;
    uint64_t parity = 0x6a09e667f3bcc908ull;
#define CHECK(cond)                                                                                          \
    do {                                                                                                     \
        checks += 1u;                                                                                        \
        if (!(cond)) failures += 1u;                                                                         \
    } while (0)

    /* lattice: the 32-bit maps against 64-bit arithmetic */
    uint64_t rs = 0x243f6a8885a308d3ull;
    uint32_t bad_add = 0, bad_mul = 0, bad_inv = 0, bad_jump = 0;
    for (int i = 0; i < 200000; ++i) {
        uint32_t a = (uint32_t)(mix64(&rs) % M), b = (uint32_t)(mix64(&rs) % M);
        uint32_t f = (uint32_t)mix64(&rs);
        uint64_t frame = mix64(&rs) >> 1;
        if (i < 8) {
            a = (i & 1) ? M - 1u : 0u;
            b = (i & 2) ? M - 1u : 0u;
            f = (i & 4) ? 0xffffffffu : 0u;
        }
        bad_add += drsp1_addmod(a, b) != (uint32_t)(((uint64_t)a + b) % M);
        bad_mul += drsp1_mulmod(f, b) != (uint32_t)(((uint64_t)f * b) % M);
        bad_inv += drsp1_addmod(drsp1_addmod(a, b), drsp1_negmod(b)) != a;
        uint32_t direct = (uint32_t)(((uint64_t)a + (frame % M) * (uint64_t)b) % M);
        bad_jump += drsp1_phase_at(a, b, frame) != direct;
        bad_jump += drsp1_phase_at(a, b, frame + M) != direct;
        parity ^= mix64(&rs) ^ ((uint64_t)drsp1_mulmod(f, b) << 17) ^ drsp1_phase_at(a, b, frame);
    }
    CHECK(bad_add == 0u);
    CHECK(bad_mul == 0u);
    CHECK(bad_inv == 0u);
    CHECK(bad_jump == 0u);

    /* stream: stepping, direct composition, reverse uncompute, period closure */
    uint8_t stream[SELFTEST_BYTES];
    selftest_stream(stream);
    drsp1_header_t hdr;
    uint64_t at = 0;
    CHECK(drsp1_pack_validate(stream, SELFTEST_BYTES, &hdr, &at) == DRSP1_CONFORMING);
    CHECK(hdr.count == SELFTEST_RECORDS && hdr.kind_count[0] == 2u && hdr.trail_samples == 16u &&
          hdr.arc_samples == 24u);
    drsp1_primitive_t prims[SELFTEST_RECORDS];
    for (uint32_t i = 0; i < SELFTEST_RECORDS; ++i) {
        const uint8_t *r = stream + DRSP1_HEADER_BYTES + i * DRSP1_RECORD_BYTES;
        for (int q = 0; q < 3; ++q) prims[i].pos[q] = prims[i].vec_a[q] = prims[i].vec_b[q] = prims[i].color[q] = 0.0f;
        prims[i].radius = prims[i].intensity = prims[i].opacity = 0.0f;
        prims[i].tag = le32(r + 60);
        prims[i].p0 = le32(r + 64);
        prims[i].l0 = le32(r + 68);
        prims[i].dp = le32(r + 72);
        prims[i].dl = le32(r + 76);
    }
    uint32_t st[2 * SELFTEST_RECORDS], init[2 * SELFTEST_RECORDS], jump[2 * SELFTEST_RECORDS];
    for (uint32_t i = 0; i < SELFTEST_RECORDS; ++i) {
        init[2 * i] = prims[i].p0;
        init[2 * i + 1] = prims[i].l0;
    }
    for (uint32_t i = 0; i < 2 * SELFTEST_RECORDS; ++i) st[i] = init[i];
    uint32_t bad_comp = 0, bad_unc = 0, bad_period = 0;
    for (uint64_t f = 1; f <= 1800; ++f) {
        drsp1_lattice_step(st, prims, SELFTEST_RECORDS, 0);
        if (f == 1 || f == 37 || f == 450 || f == 899 || f == 900 || f == 1800) {
            drsp1_lattice_compose(jump, prims, SELFTEST_RECORDS, f);
            for (uint32_t i = 0; i < 2 * SELFTEST_RECORDS; ++i) bad_comp += st[i] != jump[i];
        }
    }
    for (uint32_t i = 0; i < 2 * SELFTEST_RECORDS; ++i) parity = (parity * 0x100000001b3ull) ^ st[i];
    for (uint64_t f = 0; f < 1800; ++f) drsp1_lattice_step(st, prims, SELFTEST_RECORDS, 1);
    for (uint32_t i = 0; i < 2 * SELFTEST_RECORDS; ++i) bad_unc += st[i] != init[i];
    drsp1_lattice_compose(jump, prims, SELFTEST_RECORDS, (uint64_t)M);
    for (uint32_t i = 0; i < 2 * SELFTEST_RECORDS; ++i) bad_period += jump[i] != init[i];
    CHECK(bad_comp == 0u);
    CHECK(bad_unc == 0u);
    CHECK(bad_period == 0u);

    /* hashes: published vectors */
    static const uint8_t sha_abc[32] = {0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40,
                                        0xde, 0x5d, 0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17,
                                        0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad};
    static const uint8_t sip_empty[16] = {0xa3, 0x81, 0x7f, 0x04, 0xba, 0x25, 0xa8, 0xe6,
                                          0x6d, 0xf6, 0x72, 0x14, 0xc7, 0x55, 0x02, 0x93};
    static const uint8_t abc[3] = {'a', 'b', 'c'};
    uint8_t dig[32], key[16], sip[16];
    uint32_t d = 0;
    drsp1_sha256(abc, 3, dig);
    for (int i = 0; i < 32; ++i) d |= (uint32_t)(dig[i] ^ sha_abc[i]);
    CHECK(d == 0u);
    for (int i = 0; i < 16; ++i) key[i] = (uint8_t)i;
    drsp1_siphash24_128(key, key, 0, sip);
    d = 0;
    for (int i = 0; i < 16; ++i) d |= (uint32_t)(sip[i] ^ sip_empty[i]);
    CHECK(d == 0u);

    /* seal: one whole pass against three ranges added out of order */
    static const uint8_t consts[22] = {'{', '"', 'p', 'r', 'o', 't', 'o', 'c', 'o', 'l', '"',
                                       ':', ' ', '"', 'd', 'r', 's', 'p', '1', '"', '}', '\n'};
    drsp1_span_t parts[2] = {{consts, sizeof(consts)}, {stream, SELFTEST_BYTES}};
    uint8_t seal[DRSP1_SEAL_BYTES], seal2[DRSP1_SEAL_BYTES];
    const uint8_t *sk = drsp1_default_seal_key;
    drsp1_seal_pack_224(parts, 2, DRSP1_SEAL_DOMAIN, 1, sk, seal);
    drsp1_seal_keys_t keys;
    drsp1_seal_keys(sk, DRSP1_SEAL_DOMAIN, &keys);
    uint64_t nbytes = drsp1_seal_payload_bytes(parts, 2), count = drsp1_seal_carrier_count(nbytes);
    uint64_t sum[2] = {0, 0};
    drsp1_seal_terms(&keys, parts, 2, count / 3u, count, sum);
    drsp1_seal_terms(&keys, parts, 2, 0, 1, sum);
    drsp1_seal_terms(&keys, parts, 2, 1, count / 3u, sum);
    drsp1_seal_finish(&keys, 1, nbytes, sum, seal2);
    d = 0;
    for (uint32_t i = 0; i < DRSP1_SEAL_BYTES; ++i) d |= (uint32_t)(seal[i] ^ seal2[i]);
    CHECK(d == 0u);
    CHECK(nbytes == 8u + sizeof(consts) + 8u + SELFTEST_BYTES);
    CHECK(drsp1_seal_verify_224(seal, DRSP1_SEAL_BYTES, parts, 2, DRSP1_SEAL_DOMAIN, 1, sk) == DRSP1_VERIFIED);
    drsp1_sha256(seal, DRSP1_SEAL_BYTES, dig);
    if (report)
        for (int i = 0; i < 32; ++i) report->seal_sha256[i] = dig[i];
    for (int i = 0; i < 8; ++i) parity = (parity * 0x100000001b3ull) ^ dig[i];

    /* fail-closed controls: every single-bit flip of the seal, one flip in every payload carrier,
     * a short seal, an absent seal, another epoch, another domain, a dropped span */
    uint32_t caught = 0, caught_payload = 0;
    for (uint32_t byte = 0; byte < DRSP1_SEAL_BYTES; ++byte)
        for (int bit = 0; bit < 8; ++bit) {
            seal[byte] ^= (uint8_t)(1u << bit);
            caught += drsp1_seal_verify_224(seal, DRSP1_SEAL_BYTES, parts, 2, DRSP1_SEAL_DOMAIN, 1, sk) == DRSP1_ALTERED;
            seal[byte] ^= (uint8_t)(1u << bit);
        }
    CHECK(caught == DRSP1_SEAL_BYTES * 8u);
    negatives += caught == DRSP1_SEAL_BYTES * 8u;
    for (uint32_t byte = 0; byte < SELFTEST_BYTES; byte += 7u) {
        stream[byte] ^= 0x10u;
        caught_payload += drsp1_seal_verify_224(seal, DRSP1_SEAL_BYTES, parts, 2, DRSP1_SEAL_DOMAIN, 1, sk) == DRSP1_ALTERED;
        stream[byte] ^= 0x10u;
    }
    CHECK(caught_payload == (SELFTEST_BYTES + 6u) / 7u);
    negatives += caught_payload == (SELFTEST_BYTES + 6u) / 7u;
    int r;
    r = drsp1_seal_verify_224(seal, DRSP1_SEAL_BYTES - 1u, parts, 2, DRSP1_SEAL_DOMAIN, 1, sk);
    CHECK(r == DRSP1_NONCONFORMING_PEER);
    negatives += r == DRSP1_NONCONFORMING_PEER;
    r = drsp1_seal_verify_224(seal, 0, parts, 2, DRSP1_SEAL_DOMAIN, 1, sk);
    CHECK(r == DRSP1_STATE_MISMATCH);
    negatives += r == DRSP1_STATE_MISMATCH;
    r = drsp1_seal_verify_224(seal, DRSP1_SEAL_BYTES, parts, 2, DRSP1_SEAL_DOMAIN, 2, sk);
    CHECK(r == DRSP1_ALTERED);
    negatives += r == DRSP1_ALTERED;
    r = drsp1_seal_verify_224(seal, DRSP1_SEAL_BYTES, parts, 2, 0x44525343u, 1, sk);
    CHECK(r == DRSP1_ALTERED);
    negatives += r == DRSP1_ALTERED;
    r = drsp1_seal_verify_224(seal, DRSP1_SEAL_BYTES, parts, 1, DRSP1_SEAL_DOMAIN, 1, sk);
    CHECK(r == DRSP1_ALTERED);
    negatives += r == DRSP1_ALTERED;

    /* validation: each nonconforming stream is refused with its own reason */
    uint8_t alt[SELFTEST_BYTES];
#define ALTERED_STREAM(offset, value, expect)                                                                \
    do {                                                                                                     \
        for (uint32_t q = 0; q < SELFTEST_BYTES; ++q) alt[q] = stream[q];                                    \
        put32(alt + (offset), (value));                                                                      \
        r = drsp1_pack_validate(alt, SELFTEST_BYTES, 0, &at);                                                \
        CHECK(r == (expect));                                                                                \
        negatives += r == (expect);                                                                          \
    } while (0)
    ALTERED_STREAM(0, 0x12345678u, DRSP1_NC_MAGIC);
    ALTERED_STREAM(4, 2u, DRSP1_NC_VERSION);
    ALTERED_STREAM(12, 64u, DRSP1_NC_LAYOUT);
    ALTERED_STREAM(16, M + 1u, DRSP1_NC_MODULUS);
    ALTERED_STREAM(24, 6u, DRSP1_NC_COUNT);
    ALTERED_STREAM(64, 1u, DRSP1_NC_SAMPLES);
    ALTERED_STREAM(DRSP1_HEADER_BYTES + 60u, 1u, DRSP1_NC_KIND_ORDER);
    ALTERED_STREAM(DRSP1_HEADER_BYTES + DRSP1_RECORD_BYTES + 64u, M, DRSP1_NC_LATTICE_WORD);
    ALTERED_STREAM(DRSP1_HEADER_BYTES + 2u * DRSP1_RECORD_BYTES + 0u, 0x7fc00000u, DRSP1_NC_FLOAT_WORD);
    ALTERED_STREAM(DRSP1_HEADER_BYTES + 3u * DRSP1_RECORD_BYTES + 12u, 0xbf800000u, DRSP1_NC_RANGE);
    ALTERED_STREAM(DRSP1_HEADER_BYTES + 4u * DRSP1_RECORD_BYTES + 44u, 0x40000000u, DRSP1_NC_RANGE);
    r = drsp1_pack_validate(stream, SELFTEST_BYTES - 1u, 0, &at);
    CHECK(r == DRSP1_NC_SHORT_STREAM);
    negatives += r == DRSP1_NC_SHORT_STREAM;
#undef ALTERED_STREAM
#undef CHECK
    if (report) {
        report->checks = checks;
        report->failures = failures;
        report->negative_controls_refused = negatives;
        report->reserved = 0;
        report->parity_digest = parity;
    }
    return (int)failures;
}

#ifndef DENSERENDER_DRSP1_LIBRARY
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *read_all(const char *path, uint64_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 0;
    }
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return 0;
    }
    uint8_t *d = (uint8_t *)malloc((size_t)n + 1u);
    if (d && n && fread(d, 1, (size_t)n, f) != (size_t)n) {
        free(d);
        d = 0;
    }
    fclose(f);
    if (d) *len = (uint64_t)n;
    return d;
}

static void print_hex(const uint8_t *d, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) printf("%02x", d[i]);
}

/* drsp1_core                              self-test
 * drsp1_core validate STREAM              validate one primitive stream
 * drsp1_core seal CONSTS STREAM OUT       write the 224-byte scene seal of (consts, stream)
 * drsp1_core verify CONSTS STREAM SEAL    check a stored seal; exit 0 only when verified */
int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "validate") == 0) {
        uint64_t n = 0, at = 0;
        uint8_t *s = read_all(argv[2], &n);
        if (!s) {
            printf("{\"status\": \"state_mismatch\", \"reason\": \"stream unreadable\"}\n");
            return 1;
        }
        drsp1_header_t h;
        int rc = drsp1_pack_validate(s, n, &h, &at);
        printf("{\"status\": \"%s\", \"reason\": \"%s\", \"record\": %lld, \"count\": %llu, "
               "\"kind_count\": [%llu, %llu, %llu, %llu], \"trail_samples\": %u, \"arc_samples\": %u}\n",
               rc == DRSP1_CONFORMING ? "conforming" : "nonconforming_peer", drsp1_reason(rc),
               at == UINT64_MAX ? -1ll : (long long)at, (unsigned long long)h.count,
               (unsigned long long)h.kind_count[0], (unsigned long long)h.kind_count[1],
               (unsigned long long)h.kind_count[2], (unsigned long long)h.kind_count[3], h.trail_samples,
               h.arc_samples);
        free(s);
        return rc == DRSP1_CONFORMING ? 0 : 1;
    }
    if (argc >= 5 && (strcmp(argv[1], "seal") == 0 || strcmp(argv[1], "verify") == 0)) {
        uint64_t nc = 0, ns = 0, at = 0;
        uint8_t *c = read_all(argv[2], &nc), *s = read_all(argv[3], &ns);
        if (!c || !s) {
            printf("{\"status\": \"state_mismatch\", \"reason\": \"consts or stream unreadable\"}\n");
            return 1;
        }
        int vrc = drsp1_pack_validate(s, ns, 0, &at);
        if (vrc != DRSP1_CONFORMING) {
            printf("{\"status\": \"nonconforming_peer\", \"reason\": \"%s\", \"record\": %lld}\n", drsp1_reason(vrc),
                   at == UINT64_MAX ? -1ll : (long long)at);
            return 1;
        }
        drsp1_span_t parts[2] = {{c, nc}, {s, ns}};
        uint8_t seal[DRSP1_SEAL_BYTES], dig[32];
        drsp1_seal_pack_224(parts, 2, DRSP1_SEAL_DOMAIN, 1, drsp1_default_seal_key, seal);
        drsp1_sha256(seal, DRSP1_SEAL_BYTES, dig);
        int status = DRSP1_VERIFIED;
        if (strcmp(argv[1], "seal") == 0) {
            FILE *f = fopen(argv[4], "wb");
            if (!f || fwrite(seal, 1, DRSP1_SEAL_BYTES, f) != DRSP1_SEAL_BYTES) {
                printf("{\"status\": \"state_mismatch\", \"reason\": \"seal file unwritable\"}\n");
                return 1;
            }
            fclose(f);
        } else {
            uint64_t nk = 0;
            uint8_t *k = read_all(argv[4], &nk);
            status = drsp1_seal_compare_224(k, k ? nk : 0u, seal);
            free(k);
        }
        printf("{\"status\": \"%s\", \"seal_bytes\": %u, \"payload_bytes\": %llu, \"epoch\": 1, \"seal224_sha256\": \"",
               drsp1_status_name(status), DRSP1_SEAL_BYTES,
               (unsigned long long)drsp1_seal_payload_bytes(parts, 2));
        print_hex(dig, 32);
        printf("\"}\n");
        free(c);
        free(s);
        return status == DRSP1_VERIFIED ? 0 : 1;
    }
    drsp1_selftest_report_t rep;
    int failures = drsp1_selftest(&rep);
    printf("KERNEL=drsp1_core LATTICE_MODULUS=%u RECORD_BYTES=%u SEAL_BYTES=%u\n", M, DRSP1_RECORD_BYTES,
           DRSP1_SEAL_BYTES);
    printf("CHECKS_PASSED=%u FAILURES=%u NEGATIVE_CONTROLS_REFUSED=%u\n", rep.checks - rep.failures, rep.failures,
           rep.negative_controls_refused);
    printf("SEAL224_SHA256=");
    print_hex(rep.seal_sha256, 32);
    printf("\nPARITY_DIGEST=0x%016llx\n", (unsigned long long)rep.parity_digest);
    printf("STATUS=%s\n", failures == 0 ? "PASS" : "STATE_MISMATCH");
    return failures == 0 ? 0 : 1;
}
#endif
