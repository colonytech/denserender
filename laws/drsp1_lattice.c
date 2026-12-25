#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#define DENSERENDER_DRSP1_LIBRARY
#include "drsp1_lattice.inc"
#include "../src/drsp1/drsp1_core.c"

static uint64_t fnv64(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        h ^= (v >> (i * 8)) & 0xFFu;
        h *= 1099511628211ULL;
    }
    return h;
}

int main(void) {
    drsp1_primitive_t prims[64];
    uint32_t state[128];
    drsp1_lattice w;
    memset(&prims, 0, sizeof(prims));
    memset(&w, 0, sizeof(w));

    uint64_t rng = 0x4452535031303031ULL;
    for (uint32_t i = 0; i < 64u; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        prims[i].p0 = (uint32_t)(rng % DRSP1_LATTICE_MODULUS);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        prims[i].dp = (uint32_t)(rng % DRSP1_LATTICE_MODULUS);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        prims[i].l0 = (uint32_t)(rng % DRSP1_LATTICE_MODULUS);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        prims[i].dl = (uint32_t)(rng % DRSP1_LATTICE_MODULUS);
        state[2u * i] = prims[i].p0;
        state[2u * i + 1u] = prims[i].l0;
        w.phase[i] = prims[i].p0;
        w.lum[i] = prims[i].l0;
        w.dp[i] = prims[i].dp;
        w.dl[i] = prims[i].dl;
    }
    const drsp1_lattice orig = w;

    /* 1. 128 forward single steps matching drsp1_lattice_step(..., 0) */
    uint64_t digest = 1469598103934665603ULL;
    for (int f = 0; f < 128; f++) {
        drsp1_lattice_step(state, prims, 64u, 0);
        drsp1_step(&w, 64);
    }
    for (uint32_t i = 0; i < 64u; i++) {
        if ((uint32_t)w.phase[i] != state[2u * i] || (uint32_t)w.lum[i] != state[2u * i + 1u]) return 1;
        digest = fnv64(digest, ((uint64_t)w.phase[i] << 32) | (uint64_t)w.lum[i]);
    }
    /* Rewind 128 steps matching drsp1_lattice_step(..., 1) */
    for (int f = 0; f < 128; f++) {
        drsp1_lattice_step(state, prims, 64u, 1);
        drsp1_step_back(&w, 64);
    }
    if (memcmp(&w, &orig, sizeof(w)) != 0) return 2;

    /* 2. O(1) frame jump to frame 10^12 matching drsp1_lattice_compose */
    const uint64_t target_frame = UINT64_C(1000000000000);
    drsp1_lattice_compose(state, prims, 64u, target_frame);
    drsp1_jump(&w, 64, (int64_t)target_frame);
    for (uint32_t i = 0; i < 64u; i++) {
        if ((uint32_t)w.phase[i] != state[2u * i] || (uint32_t)w.lum[i] != state[2u * i + 1u]) return 3;
        digest = fnv64(digest, ((uint64_t)w.phase[i] << 32) | (uint64_t)w.lum[i]);
    }
    drsp1_jump_back(&w, 64, (int64_t)target_frame);
    if (memcmp(&w, &orig, sizeof(w)) != 0) return 4;

    printf("%zu bytes, 64 drsp1 primitives 128-step and 10^12 jump, %016" PRIx64 ", returned\n",
           sizeof(drsp1_lattice), digest);
    return 0;
}
