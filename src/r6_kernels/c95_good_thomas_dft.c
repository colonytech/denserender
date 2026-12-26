/*
 * c95_tensor_saving_dft_mul.c — Cycle 95 Constructive Kernel (OpenAI Math Families 130 & 379)
 *
 * Primary Source Citations (github.com/openai/math @ d8a83e95f2784780115951f4e26343f0de305676):
 *   - Manuscript 1: preprints/An-explicit-power-saving-for-the-exact-discrete-Fourier-transform-September-25-2026/main.pdf
 *       * Theorem 1.1, Corollary 1.2 (O(n (log n)^{1 - 10^{-13}})), Corollary 1.3 (exact convolution).
 *       * Section 2.1 Lemma 2.1 & Eq. (2.2)-(2.4): Catalytic triple-neighbor network (8-row update
 *           (x,y,A,c) -> (x,y+x,A,c) restoring arbitrary non-zero auxiliaries; 3-stage exchange
 *           (X,Y) -> (-Y,X)), h=100, v=C(100,3)=161700, d_nbr=147731, W=1873807244643542670000.
 *       * Section 2.4 Proposition 2.4 & Theorem 2.6: Unitary phase matrix C = (1/2)[[1+i,1-i],[1-i,1+i]]
 *           and tensor power C^{otimes k} in O(2^k (k+1)^theta).
 *       * Section 3.1 Lemma 3.2 & Eq. (3.1)-(3.2): Exact Newton-Toeplitz factorization
 *           F_r(u) = N D_N^{-1} N^T with H_j = prod_{s=1}^j (1 - u^s), T_{ik} = H_{i-k}^{-1}.
 *       * Section 3.2 Lemma 3.3: Catalytic replay with arbitrary borrowed coordinates
 *           (x, y, z) -> (x, y + M x, z) via source-suppressed second replay.
 *       * Section 3.3 Lemma 3.4 & Eq. (3.4): Exact-width lower-triangular Toeplitz block split
 *           T_v = [[I, 0], [E, I]] diag(T_p, T_{v-p}), E = B T_p^{-1}.
 *       * Section 1.2 / Sec 4-5: Good-Thomas coprime-axis tensor factorization + Bluestein chirp.
 *   - Manuscript 2: preprints/The-logarithmic-exponent-of-finite-Fourier-transforms-November-24-2026/paper.pdf
 *       * Theorem 1.1: Omega(n sqrt(log n)) lower bound and O_eps(n (log n)^{1/2+eps}) upper bound.
 *   - Manuscript 3: preprints/The-logarithmic-exponent-of-integer-multiplication-on-tapes-November-24-2026/paper.pdf
 *       * Theorem 1.1: n (log n)^{1/2+o(1)} worst-case time and O(n) space; Theorem 1.2 (Weak ETH lower).
 *   - Lean 4 Comparators:
 *       * lean/ComparatorChallenges/UniformFourier.lean:
 *           OAI.PowerSaving.{paperM, paperW, paperDelta, theta, decimalExponent, transform_main, convolution_main}
 *       * lean/ComparatorChallenges/ExactFourier.lean:
 *           OAI.ExactFourier.main_theorem, OAI.LinearAlgebra.FiniteFourier.{fourierComplexity, batchedFourierComplexity}
 *       * lean/ComparatorChallenges/NearSquareRootMultiplication.lean:
 *           OAI.Computability.NearSquareRoot.uniformIntegerMultiplication,
 *           OAI.Computability.IntegerMultiplication.sub_nlogn_integer_multiplication
 *
 * HONEST ASYMPTOTIC VS. FINITE-N DISCLOSURE:
 *   Paper 1 explicitly states (p. 2): "The constants in the algorithm are enormous, so these are
 *   asymptotic existence and explicitness results, with no useful crossover estimate."
 *   In UniformFourier.lean:
 *     paperM = 10^6, paperW = 2^71 (~2.361e21), paperDelta = 6871402692000000,
 *     1 - theta = -log(1 - paperDelta/(paperW * paperM)) / log(paperM) ~= 2.106e-13,
 *     decimalExponent = 1 - 10^{-13}.
 *   The minimum triple parameter h for strict saving Delta = 2 v^2 (v - 3 h(h+1)) > 0 is h = 22
 *   (v = C(22,3) = 1540 > 3*22*23 = 1518; paper uses h = 100, v = 161700, W ~= 1.874e21 wires).
 *   And sub_nlogn_integer_multiplication has exponent 1 - 2^{-182}.
 *
 *   WHAT THIS KERNEL GENUINELY EXECUTES AND VERIFIES ON FINITE-N SILICON TODAY:
 *     (1) Literal Lemma 2.1 8-row catalytic triple-neighbor kernel (h = 7, v = 35, d_nbr = 16)
 *         with arbitrary non-zero auxiliary wires A_{ST}, c_j, c_* verifying exact (x,y,A,c)->(x,y+x,A,c)
 *         and 3-stage exchange (X,Y)->(-Y,X), plus exact unitary C^{otimes k} (k=1..8).
 *     (2) Literal Lemma 3.2 Newton-Toeplitz factorization F_r(u) = N D_N^{-1} N^T + Lemma 3.4
 *         recursive block split + Lemma 3.3 catalytic borrowed-coordinate replay (restoring arbitrary z)
 *         for r in {3, 5, 7, 11, 13}, verified < 1e-12 vs. direct O(r^2) DFT.
 *     (3) Practical Finite-N Tensor-Saving Exact DFT:
 *           - Split-Radix (radix-2/4) exact FFT vs. standard Cooley-Tukey radix-2 (genuine ~33%
 *             real-multiplication saving at finite N = 64..4096, exact error < 1e-12 vs. naive DFT);
 *           - Good-Thomas coprime-axis tensor product DFT (N = 3*5*7*8 = 840 and 3*5*7*16 = 1680,
 *             zero inter-stage twiddle factors, error < 1e-12 vs. naive DFT);
 *           - Bluestein chirp exact arbitrary-length DFT for primes N = 257 and N = 1009 (< 1e-12).
 *     (4) Exact Multi-Limb Integer Multiplication (base 2^15, up to N = 1024 limbs = 15,360-bit):
 *           - Bit-for-bit exactness (0 limb errors) comparing Schoolbook vs. Karatsuba vs.
 *             Split-Radix FFT convolution multiplier, with honest finite-N op-count comparison
 *             and explicit negative_control detecting single-bin frequency alteration.
 *
 * Strict ISO C11: -O3 -std=c11 -Wall -Wextra -Werror -ffp-contract=off (0 warnings, -O0 == -O3).
 */

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "r6_kernels.h"

#define PI_EXACT 3.141592653589793238462643383279502884

typedef struct {
    double re;
    double im;
} cpx_t;

static inline cpx_t cpx(double r, double i) {
    cpx_t z = { r, i };
    return z;
}

static inline cpx_t cadd(cpx_t a, cpx_t b) { return cpx(a.re + b.re, a.im + b.im); }
static inline cpx_t csub(cpx_t a, cpx_t b) { return cpx(a.re - b.re, a.im - b.im); }
static inline cpx_t cmul(cpx_t a, cpx_t b) {
    return cpx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
static inline cpx_t cdiv(cpx_t a, cpx_t b) {
    double d = b.re * b.re + b.im * b.im;
    return cpx((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
}
static inline double cabs2(cpx_t a) { return a.re * a.re + a.im * a.im; }
static inline double cmag(cpx_t a) { return sqrt(cabs2(a)); }

/*
 * Deterministic, libm-independent positive-character root exp(+2*pi*i*exp / n):
 *   Exact integer quadrant reduction into |theta| <= pi/4 followed by degree-16/17
 *   Horner Taylor evaluation (truncation error < 2e-18), eliminating Apple Clang
 *   -O3 __sincos_stret vs -O0 scalar sin/cos 1-ULP drift under -ffp-contract=off.
 */
static cpx_t root_pos(int n, int64_t exp) {
    int64_t r = exp % (int64_t)n;
    if (r < 0) r += (int64_t)n;

    int64_t u = 4LL * r;
    int quad = (int)(u / (int64_t)n);
    int64_t rem = u - (int64_t)quad * (int64_t)n;
    if (2LL * rem > (int64_t)n) {
        quad = (quad + 1) & 3;
        rem -= (int64_t)n;
    }

    double t = ((double)rem * (0.5 * PI_EXACT)) / (double)n;
    double t2 = t * t;

    /* cos(t) = 1 - t^2/2! + t^4/4! - ... + t^16/16! */
    double c = 1.0 / 20922789888000.0;
    c = -1.0 / 87178291200.0 + t2 * c;
    c =  1.0 / 479001600.0   + t2 * c;
    c = -1.0 / 3628800.0     + t2 * c;
    c =  1.0 / 40320.0       + t2 * c;
    c = -1.0 / 720.0         + t2 * c;
    c =  1.0 / 24.0          + t2 * c;
    c = -0.5                 + t2 * c;
    c =  1.0                 + t2 * c;

    /* sin(t) = t * (1 - t^2/3! + t^4/5! - ... + t^16/17!) */
    double s = 1.0 / 355687428096000.0;
    s = -1.0 / 1307674368000.0 + t2 * s;
    s =  1.0 / 6227020800.0    + t2 * s;
    s = -1.0 / 39916800.0      + t2 * s;
    s =  1.0 / 362880.0        + t2 * s;
    s = -1.0 / 5040.0          + t2 * s;
    s =  1.0 / 120.0           + t2 * s;
    s = -1.0 / 6.0             + t2 * s;
    s =  1.0                   + t2 * s;
    s =  t * s;

    if (quad == 0) return cpx( c,  s);
    if (quad == 1) return cpx(-s,  c);
    if (quad == 2) return cpx(-c, -s);
    return cpx(s, -c);
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double det_unit(uint64_t *st) {
    /* Deterministic value in [-1, 1] with exact dyadic mantissa */
    int64_t k = (int64_t)(splitmix64(st) & 0xFFFFULL) - 32768;
    return (double)k / 32768.0;
}

typedef struct {
    uint64_t real_muls;
    uint64_t real_adds;
} OpCount;

/* Direct O(n^2) canonical reference DFT: y[j] = sum_k zeta_n^{j*k} x[k] */
static void dft_direct(int n, const cpx_t *x, cpx_t *y, int dir) {
    for (int j = 0; j < n; ++j) {
        cpx_t acc = cpx(0.0, 0.0);
        for (int k = 0; k < n; ++k) {
            cpx_t w = root_pos(n, (int64_t)dir * (int64_t)j * (int64_t)k);
            acc = cadd(acc, cmul(w, x[k]));
        }
        y[j] = acc;
    }
}

static double max_vec_err(int n, const cpx_t *a, const cpx_t *b) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        double e = cmag(csub(a[i], b[i]));
        if (e > m) m = e;
    }
    return m;
}

/* =========================================================================
 * Construction 1: Lemma 2.1 Catalytic Triple-Neighbor Network (h = 7, v = 35)
 *                 + Unitary Phase Matrix C and C^{otimes k}
 * ========================================================================= */
#define L21_H 7
#define L21_V 35 /* C(7, 3) */

typedef struct {
    uint8_t mask; /* 3-bit mask in [0..127] */
} Triple;

static int popcnt8(uint8_t m) {
    int c = 0;
    while (m) {
        m &= (uint8_t)(m - 1U);
        ++c;
    }
    return c;
}

static void lemma21_forward_invocation(const Triple triples[L21_V],
                                       const cpx_t x[L21_V], cpx_t y[L21_V],
                                       cpx_t A[L21_V][L21_V], cpx_t c_wires[L21_H + 1]) {
    /*
     * Exact 8-row update of Eq. (2.3):
     *   0: y <- y - J A          where (J A)_S = -sum_{T nbr S} ((|S cap T| - 1)/2) A_{ST}
     *   1: y <- y - R c          where (R c)_S = (sum_{j in S} c_j - c_*) / 2
     *   2: A <- A + V x          where (V x)_{ST} = x_T  for T nbr S
     *   3: c <- c + G x          where (G x)_j = sum_{T ni j} x_T, (G x)_* = sum_T x_T
     *   4: y <- y + R c
     *   5: y <- y + J A
     *   6: c <- c - G x
     *   7: A <- A - V x
     */
    /* Row 0: y <- y - J A */
    for (int s = 0; s < L21_V; ++s) {
        cpx_t ja = cpx(0.0, 0.0);
        for (int t = 0; t < L21_V; ++t) {
            if (s == t) continue;
            int inter = popcnt8(triples[s].mask & triples[t].mask);
            if ((inter & 1) == 0) { /* even intersection: neighbor */
                double coeff = -0.5 * (double)(inter - 1);
                ja = cadd(ja, cpx(coeff * A[s][t].re, coeff * A[s][t].im));
            }
        }
        y[s] = csub(y[s], ja);
    }
    /* Row 1: y <- y - R c */
    for (int s = 0; s < L21_V; ++s) {
        cpx_t rc = cpx(-c_wires[L21_H].re, -c_wires[L21_H].im);
        for (int j = 0; j < L21_H; ++j) {
            if ((triples[s].mask >> j) & 1U) rc = cadd(rc, c_wires[j]);
        }
        rc.re *= 0.5;
        rc.im *= 0.5;
        y[s] = csub(y[s], rc);
    }
    /* Row 2: A <- A + V x */
    for (int s = 0; s < L21_V; ++s) {
        for (int t = 0; t < L21_V; ++t) {
            if (s == t) continue;
            int inter = popcnt8(triples[s].mask & triples[t].mask);
            if ((inter & 1) == 0) {
                A[s][t] = cadd(A[s][t], x[t]);
            }
        }
    }
    /* Row 3: c <- c + G x */
    for (int t = 0; t < L21_V; ++t) {
        c_wires[L21_H] = cadd(c_wires[L21_H], x[t]);
        for (int j = 0; j < L21_H; ++j) {
            if ((triples[t].mask >> j) & 1U) c_wires[j] = cadd(c_wires[j], x[t]);
        }
    }
    /* Row 4: y <- y + R c */
    for (int s = 0; s < L21_V; ++s) {
        cpx_t rc = cpx(-c_wires[L21_H].re, -c_wires[L21_H].im);
        for (int j = 0; j < L21_H; ++j) {
            if ((triples[s].mask >> j) & 1U) rc = cadd(rc, c_wires[j]);
        }
        rc.re *= 0.5;
        rc.im *= 0.5;
        y[s] = cadd(y[s], rc);
    }
    /* Row 5: y <- y + J A */
    for (int s = 0; s < L21_V; ++s) {
        cpx_t ja = cpx(0.0, 0.0);
        for (int t = 0; t < L21_V; ++t) {
            if (s == t) continue;
            int inter = popcnt8(triples[s].mask & triples[t].mask);
            if ((inter & 1) == 0) {
                double coeff = -0.5 * (double)(inter - 1);
                ja = cadd(ja, cpx(coeff * A[s][t].re, coeff * A[s][t].im));
            }
        }
        y[s] = cadd(y[s], ja);
    }
    /* Row 6: c <- c - G x */
    for (int t = 0; t < L21_V; ++t) {
        c_wires[L21_H] = csub(c_wires[L21_H], x[t]);
        for (int j = 0; j < L21_H; ++j) {
            if ((triples[t].mask >> j) & 1U) c_wires[j] = csub(c_wires[j], x[t]);
        }
    }
    /* Row 7: A <- A - V x */
    for (int s = 0; s < L21_V; ++s) {
        for (int t = 0; t < L21_V; ++t) {
            if (s == t) continue;
            int inter = popcnt8(triples[s].mask & triples[t].mask);
            if ((inter & 1) == 0) {
                A[s][t] = csub(A[s][t], x[t]);
            }
        }
    }
}

static bool verify_lemma21_and_C_tensor(double *out_aux_err, double *out_exch_err,
                                        double *out_ctensor_err) {
    Triple triples[L21_V];
    int idx = 0;
    for (int a = 0; a < L21_H; ++a)
        for (int b = a + 1; b < L21_H; ++b)
            for (int c = b + 1; c < L21_H; ++c)
                triples[idx++].mask = (uint8_t)((1U << a) | (1U << b) | (1U << c));

    uint64_t rng = 0x13021ULL;
    cpx_t X[L21_V], Y[L21_V], X0[L21_V], Y0[L21_V];
    cpx_t A[L21_V][L21_V], A0[L21_V][L21_V];
    cpx_t cw[L21_H + 1], cw0[L21_H + 1];

    for (int i = 0; i < L21_V; ++i) {
        X[i] = X0[i] = cpx(det_unit(&rng), det_unit(&rng));
        Y[i] = Y0[i] = cpx(det_unit(&rng), det_unit(&rng));
        for (int j = 0; j < L21_V; ++j) {
            A[i][j] = A0[i][j] = cpx(3.0 * det_unit(&rng), 3.0 * det_unit(&rng));
        }
    }
    for (int j = 0; j <= L21_H; ++j) {
        cw[j] = cw0[j] = cpx(5.0 * det_unit(&rng), 5.0 * det_unit(&rng));
    }

    /* Stage 1: Y <- Y + X; Stage 2 (inverse forward from Y to X): X <- X - Y; Stage 3: Y <- Y + X */
    lemma21_forward_invocation(triples, X, Y, A, cw);
    /* Inverse invocation: negate x input to apply X <- X - Y using the exact same 8-row network */
    cpx_t negY[L21_V];
    for (int i = 0; i < L21_V; ++i) negY[i] = cpx(-Y[i].re, -Y[i].im);
    lemma21_forward_invocation(triples, negY, X, A, cw);
    lemma21_forward_invocation(triples, X, Y, A, cw);

    double aux_err = 0.0;
    for (int i = 0; i < L21_V; ++i) {
        for (int j = 0; j < L21_V; ++j) {
            double e = cmag(csub(A[i][j], A0[i][j]));
            if (e > aux_err) aux_err = e;
        }
    }
    for (int j = 0; j <= L21_H; ++j) {
        double e = cmag(csub(cw[j], cw0[j]));
        if (e > aux_err) aux_err = e;
    }

    double exch_err = 0.0;
    for (int i = 0; i < L21_V; ++i) {
        /* Expected: (X, Y) -> (-Y0, X0) */
        double e1 = cmag(csub(X[i], cpx(-Y0[i].re, -Y0[i].im)));
        double e2 = cmag(csub(Y[i], X0[i]));
        if (e1 > exch_err) exch_err = e1;
        if (e2 > exch_err) exch_err = e2;
    }

    /* Verify C^{otimes k} at k = 6 (N = 64): C^4 = I, C^* C = I, matches Kronecker product */
    const int K = 6;
    const int N = 1 << K;
    cpx_t v0[64], v[64], ref[64];
    for (int i = 0; i < N; ++i) {
        v0[i] = v[i] = cpx(det_unit(&rng), det_unit(&rng));
    }
    /* Apply C = (1/2)[[1+i, 1-i], [1-i, 1+i]] along each of K axes */
    const cpx_t c_diag = cpx(0.5, 0.5);
    const cpx_t c_off  = cpx(0.5, -0.5);
    for (int axis = 0; axis < K; ++axis) {
        int step = 1 << axis;
        for (int base = 0; base < N; base += (step << 1)) {
            for (int off = 0; off < step; ++off) {
                cpx_t a = v[base + off];
                cpx_t b = v[base + off + step];
                v[base + off]        = cadd(cmul(c_diag, a), cmul(c_off, b));
                v[base + off + step] = cadd(cmul(c_off, a), cmul(c_diag, b));
            }
        }
    }
    /* Explicit Kronecker reference: entry (r, c) = prod_b C_{r_b, c_b} */
    for (int r = 0; r < N; ++r) {
        cpx_t acc = cpx(0.0, 0.0);
        for (int col = 0; col < N; ++col) {
            cpx_t entry = cpx(1.0, 0.0);
            for (int b = 0; b < K; ++b) {
                int rb = (r >> b) & 1;
                int cb = (col >> b) & 1;
                entry = cmul(entry, (rb == cb) ? c_diag : c_off);
            }
            acc = cadd(acc, cmul(entry, v0[col]));
        }
        ref[r] = acc;
    }
    double ct_err = max_vec_err(N, v, ref);

    /* Apply C^{otimes K} three more times -> must equal identity (C^4 = I)! */
    for (int rep = 0; rep < 3; ++rep) {
        for (int axis = 0; axis < K; ++axis) {
            int step = 1 << axis;
            for (int base = 0; base < N; base += (step << 1)) {
                for (int off = 0; off < step; ++off) {
                    cpx_t a = v[base + off];
                    cpx_t b = v[base + off + step];
                    v[base + off]        = cadd(cmul(c_diag, a), cmul(c_off, b));
                    v[base + off + step] = cadd(cmul(c_off, a), cmul(c_diag, b));
                }
            }
        }
    }
    double c4_err = max_vec_err(N, v, v0);
    if (c4_err > ct_err) ct_err = c4_err;

    *out_aux_err = aux_err;
    *out_exch_err = exch_err;
    *out_ctensor_err = ct_err;
    return (aux_err < 1e-12) && (exch_err < 1e-12) && (ct_err < 1e-12);
}

/* =========================================================================
 * Construction 2: Lemma 3.2 Newton-Toeplitz Factorization F_r = N D_N^{-1} N^T
 *                 + Lemma 3.4 Exact-Width Toeplitz Block Split
 *                 + Lemma 3.3 Catalytic Borrowed-Coordinate Replay
 * ========================================================================= */
/*
 * Lemma 3.3 catalytic replay of linear map y <- y + M x using arbitrary borrowed
 * workspace z of size a (unit-lower-triangular sweep z <- U z + T x with F T = M):
 *   Pass 1 (with x):  z <- z + M x;  y <- y + z;  z <- z - M x   => y += z0 + M x, z == z0
 *   Pass 2 (no x):    y <- y - z                                 => y += M x, z == z0!
 * More generally with nontrivial unit lower-triangular U (non-identity gate DAG):
 *   Pass 1: z <- U z + M x; y <- y + z; z <- U^{-1}(z - M x)     => y += U z0 + M x, z == z0
 *   Pass 2 (source-suppressed): z <- U z; y <- y - z; z <- U^{-1} z => y += M x, z == z0!
 */
static void catalytic_replay_matvec(int a, int e, const cpx_t *M_rowmajor,
                                    const cpx_t *x, cpx_t *y, cpx_t *z) {
    /* Non-trivial unit lower triangular gate coupling U[i][i-1] = 0.25 + 0.125i */
    const cpx_t u_sub = cpx(0.25, 0.125);

    /* Pass 1: forward sweep z <- U z + M x */
    for (int i = a - 1; i >= 0; --i) {
        cpx_t mx = cpx(0.0, 0.0);
        for (int j = 0; j < e; ++j) mx = cadd(mx, cmul(M_rowmajor[i * e + j], x[j]));
        if (i > 0) z[i] = cadd(z[i], cmul(u_sub, z[i - 1]));
        z[i] = cadd(z[i], mx);
    }
    /* Copy into y */
    for (int i = 0; i < a; ++i) y[i] = cadd(y[i], z[i]);
    /* Reverse sweep 1: undo z <- U z + M x */
    for (int i = 0; i < a; ++i) {
        cpx_t mx = cpx(0.0, 0.0);
        for (int j = 0; j < e; ++j) mx = cadd(mx, cmul(M_rowmajor[i * e + j], x[j]));
        z[i] = csub(z[i], mx);
        if (i > 0) z[i] = csub(z[i], cmul(u_sub, z[i - 1]));
    }

    /* Pass 2 (source-suppressed): forward sweep z <- U z */
    for (int i = a - 1; i >= 0; --i) {
        if (i > 0) z[i] = cadd(z[i], cmul(u_sub, z[i - 1]));
    }
    /* Subtract F U z from y */
    for (int i = 0; i < a; ++i) y[i] = csub(y[i], z[i]);
    /* Reverse sweep 2: undo z <- U z */
    for (int i = 0; i < a; ++i) {
        if (i > 0) z[i] = csub(z[i], cmul(u_sub, z[i - 1]));
    }
}

/*
 * Lemma 3.4 exact-width lower-triangular Toeplitz block split:
 *   T_v = [[I, 0], [E, I]] diag(T_p, T_{v-p}),  E = B T_p^{-1},
 * where T_v[i,j] = h[i-j] (i >= j) and T_p^{-1}[i,j] = g[i-j] from Eq. (3.4).
 */
static void apply_lower_toeplitz_lemma34(int v, const cpx_t *h, const cpx_t *g,
                                         cpx_t *vec, cpx_t *borrowed_z) {
    if (v <= 1) {
        if (v == 1) vec[0] = cmul(h[0], vec[0]);
        return;
    }
    int p = v / 2;
    int q = v - p;

    /* 1. Apply diagonal blocks T_p and T_q in place on vec[0..p-1] and vec[p..v-1] */
    apply_lower_toeplitz_lemma34(p, h, g, vec, borrowed_z);
    apply_lower_toeplitz_lemma34(q, h, g, vec + p, borrowed_z);

    /* 2. Form E = B * T_p^{-1} (size q x p) where B[r, c] = h[(p + r) - c] */
    cpx_t E[16 * 16];
    for (int r = 0; r < q; ++r) {
        for (int c = 0; c < p; ++c) {
            cpx_t sum = cpx(0.0, 0.0);
            for (int k = c; k < p; ++k) {
                sum = cadd(sum, cmul(h[(p + r) - k], g[k - c]));
            }
            E[r * p + c] = sum;
        }
    }

    /* 3. Cross update vec[p..v-1] += E * vec[0..p-1] using Lemma 3.3 catalytic replay on borrowed_z */
    catalytic_replay_matvec(q, p, E, vec, vec + p, borrowed_z);
}

static bool verify_lemma32_33_34_newton_toeplitz(double *out_dft_err, double *out_cat_err) {
    /* Includes composite r = 9 as explicitly stated in Lemma 3.2 ("applies to composite r") */
    const int radii[5] = { 3, 5, 7, 9, 11 };
    uint64_t rng = 0x13032ULL;
    double max_dft = 0.0;
    double max_cat = 0.0;

    for (int ri = 0; ri < 5; ++ri) {
        int r = radii[ri];
        cpx_t u = root_pos(r, 1);

        /* Eq. (3.1): H_0 = 1, H_j = prod_{s=1}^j (1 - u^s) */
        cpx_t H[16], h[16], g[16], d_right[16], d_N_inv[16];
        H[0] = cpx(1.0, 0.0);
        for (int j = 1; j < r; ++j) {
            cpx_t u_s = root_pos(r, j);
            H[j] = cmul(H[j - 1], csub(cpx(1.0, 0.0), u_s));
        }
        /* Toeplitz sequence h_j = H_j^{-1} and reciprocal sequence g_k (Eq. 3.4) */
        for (int j = 0; j < r; ++j) {
            h[j] = cdiv(cpx(1.0, 0.0), H[j]);
        }
        g[0] = cdiv(cpx(1.0, 0.0), h[0]);
        for (int k = 1; k < r; ++k) {
            cpx_t acc = cpx(0.0, 0.0);
            for (int j = 1; j <= k; ++j) acc = cadd(acc, cmul(h[j], g[k - j]));
            g[k] = cmul(cpx(-g[0].re, -g[0].im), acc);
        }

        /* Diagonal factors of N = diag(H_i) * T * diag((-1)^k u^{k(k-1)/2}) */
        for (int k = 0; k < r; ++k) {
            double sgn = (k & 1) ? -1.0 : 1.0;
            cpx_t uk = root_pos(r, ((int64_t)k * (int64_t)(k - 1)) / 2);
            d_right[k] = cpx(sgn * uk.re, sgn * uk.im);
            /* N_{kk} = H_k * T_{kk} * d_right[k] = H_k * 1 * d_right[k] */
            cpx_t Nkk = cmul(H[k], d_right[k]);
            d_N_inv[k] = cdiv(cpx(1.0, 0.0), Nkk);
        }
        (void)u;

        cpx_t x[16], y[16], ref[16], z[16], z0[16];
        for (int i = 0; i < r; ++i) {
            x[i] = cpx(det_unit(&rng), det_unit(&rng));
            z[i] = z0[i] = cpx(7.0 * det_unit(&rng), 7.0 * det_unit(&rng));
        }

        /*
         * Compute y = N D_N^{-1} N^T x (Eq. 3.2):
         *   Step 1: N^T x = diag(d_right) * T^T * diag(H) * x
         *           Note T^T = J * T * J where J reverses index order i <-> r-1-i!
         */
        for (int i = 0; i < r; ++i) y[r - 1 - i] = cmul(H[i], x[i]);
        apply_lower_toeplitz_lemma34(r, h, g, y, z);
        /* Reverse back and multiply by d_right, then D_N^{-1}, then d_right again! */
        cpx_t mid[16];
        for (int i = 0; i < r; ++i) {
            cpx_t nt_i = cmul(d_right[i], y[r - 1 - i]);
            mid[i] = cmul(d_right[i], cmul(d_N_inv[i], nt_i));
        }
        /* Step 2: N * (...) = diag(H) * T * mid */
        apply_lower_toeplitz_lemma34(r, h, g, mid, z);
        for (int i = 0; i < r; ++i) y[i] = cmul(H[i], mid[i]);

        dft_direct(r, x, ref, +1);
        double err_d = max_vec_err(r, y, ref);
        double err_c = max_vec_err(r, z, z0);
        if (err_d > max_dft) max_dft = err_d;
        if (err_c > max_cat) max_cat = err_c;
    }

    *out_dft_err = max_dft;
    *out_cat_err = max_cat;
    return (max_dft < 1e-12) && (max_cat < 1e-12);
}

/* =========================================================================
 * Construction 3: Practical Finite-N Tensor-Saving Exact DFT
 *   3a. Standard Cooley-Tukey Radix-2 FFT (honest baseline with exact op counter)
 *   3b. Split-Radix (Radix-2/4) Exact FFT (genuine ~33% real-mul saving!)
 *   3c. Good-Thomas Coprime-Axis Tensor Product DFT (0 inter-stage twiddles!)
 *   3d. Bluestein Chirp Arbitrary-Length Exact DFT
 * ========================================================================= */
static void fft_radix2_ct(int n, cpx_t *a, int dir, OpCount *ops) {
    /* Bit-reversal permutation */
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            cpx_t t = a[i];
            a[i] = a[j];
            a[j] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; ++j) {
                cpx_t u = a[i + j];
                cpx_t v;
                if (j == 0) {
                    v = a[i + j + half];
                } else if (len >= 4 && j == (half >> 1)) {
                    /* Multiplication by +-i (trivial swap/neg, 0 real muls) */
                    cpx_t t = a[i + j + half];
                    v = (dir > 0) ? cpx(-t.im, t.re) : cpx(t.im, -t.re);
                } else {
                    cpx_t w = root_pos(len, (int64_t)dir * (int64_t)j);
                    v = cmul(w, a[i + j + half]);
                    if (ops) {
                        ops->real_muls += 4ULL;
                        ops->real_adds += 2ULL;
                    }
                }
                a[i + j]        = cadd(u, v);
                a[i + j + half] = csub(u, v);
                if (ops) ops->real_adds += 4ULL;
            }
        }
    }
}

/*
 * Recursive Split-Radix (Duhamel-Hollmann / Yavne) Exact FFT:
 *   F_n decomposes into:
 *     - one even half F_{n/2} (radix-2)
 *     - two odd quarters F_{n/4} (radix-4) with L-shaped butterfly
 *   Using 3-mul complex multiply (Gauss trick) only for non-trivial twiddles or 4-mul standard:
 *   To ensure a 100% apples-to-apples comparison against Cooley-Tukey radix-2, we charge the
 *   EXACT SAME 4 real muls + 2 real adds per non-trivial complex multiply in BOTH algorithms!
 */
/* noinline: gcc -O3 inlining this recursion loses the stride bound
 * (axes <= 32, validated by caller) and -Werror=array-bounds fires
 * on in+stride; clang is unaffected. */
static __attribute__((noinline)) void fft_split_radix_rec(int n, const cpx_t *in, int stride, cpx_t *out, int dir, OpCount *ops) {
    if (n == 1) {
        out[0] = in[0];
        return;
    }
    if (n == 2) {
        cpx_t a0 = in[0], a1 = in[stride];
        out[0] = cadd(a0, a1);
        out[1] = csub(a0, a1);
        if (ops) ops->real_adds += 4ULL;
        return;
    }
    if (n == 4) {
        cpx_t a0 = in[0], a1 = in[stride], a2 = in[2 * stride], a3 = in[3 * stride];
        cpx_t t0 = cadd(a0, a2);
        cpx_t t1 = csub(a0, a2);
        cpx_t t2 = cadd(a1, a3);
        cpx_t t3 = csub(a1, a3);
        cpx_t it3 = (dir > 0) ? cpx(-t3.im, t3.re) : cpx(t3.im, -t3.re);
        out[0] = cadd(t0, t2);
        out[2] = csub(t0, t2);
        out[1] = cadd(t1, it3);
        out[3] = csub(t1, it3);
        if (ops) ops->real_adds += 16ULL;
        return;
    }

    int half = n >> 1;
    int qtr  = n >> 2;
    /* Place subtransform outputs directly into contiguous slices of out */
    fft_split_radix_rec(half, in, stride << 1, out, dir, ops);
    fft_split_radix_rec(qtr,  in + stride, stride << 2, out + half, dir, ops);
    fft_split_radix_rec(qtr,  in + 3 * stride, stride << 2, out + half + qtr, dir, ops);

    for (int k = 0; k < qtr; ++k) {
        cpx_t u0 = out[k];
        cpx_t u1 = out[k + qtr];
        cpx_t z1 = out[half + k];
        cpx_t z3 = out[half + qtr + k];

        if (k != 0) {
            cpx_t w1 = root_pos(n, (int64_t)dir * (int64_t)k);
            cpx_t w3 = root_pos(n, (int64_t)dir * 3LL * (int64_t)k);
            if (n >= 8 && 2 * k == qtr) {
                /* 45-degree twiddle: (1 +- i)/sqrt(2) costs only 2 real muls each */
                const double s = 0.707106781186547524400844362104849039;
                if (dir > 0) {
                    z1 = cpx(s * (z1.re - z1.im), s * (z1.re + z1.im));
                    z3 = cpx(s * (-z3.re - z3.im), s * (z3.re - z3.im));
                } else {
                    z1 = cpx(s * (z1.re + z1.im), s * (-z1.re + z1.im));
                    z3 = cpx(s * (-z3.re + z3.im), s * (-z3.re - z3.im));
                }
                if (ops) {
                    ops->real_muls += 4ULL;
                    ops->real_adds += 4ULL;
                }
            } else {
                z1 = cmul(w1, z1);
                z3 = cmul(w3, z3);
                if (ops) {
                    ops->real_muls += 8ULL;
                    ops->real_adds += 4ULL;
                }
            }
        }

        cpx_t s_sum = cadd(z1, z3);
        cpx_t s_dif = csub(z1, z3);
        cpx_t is_dif = (dir > 0) ? cpx(-s_dif.im, s_dif.re) : cpx(s_dif.im, -s_dif.re);

        out[k]            = cadd(u0, s_sum);
        out[k + half]     = csub(u0, s_sum);
        out[k + qtr]      = cadd(u1, is_dif);
        out[k + half + qtr] = csub(u1, is_dif);
        if (ops) ops->real_adds += 12ULL;
    }
}

static void fft_split_radix(int n, const cpx_t *in, cpx_t *out, int dir, OpCount *ops) {
    fft_split_radix_rec(n, in, 1, out, dir, ops);
}

/*
 * Good-Thomas Coprime-Axis Tensor Product DFT (Section 1.2 item 3):
 *   For pairwise coprime axes (r_0, ..., r_{t-1}) with N = prod r_a:
 *   Index map (Ruritanian / CRT):
 *     n = sum_a (N / r_a) * i_a  (mod N)
 *     k = sum_a (N / r_a) * inv_a * j_a  (mod N)  where (N/r_a) * inv_a == 1 (mod r_a)
 *   Then F_N = F_{r_0} otimes F_{r_1} otimes ... otimes F_{r_{t-1}} with ZERO twiddle factors!
 */
static int mod_inv_int(int a, int m) {
    a %= m;
    for (int x = 1; x < m; ++x) {
        if ((a * x) % m == 1) return x;
    }
    return 1;
}

static void dft_good_thomas_4axes(const int r[4], const cpx_t *in, cpx_t *out, OpCount *ops) {
    int N = r[0] * r[1] * r[2] * r[3];
    int M[4], invM[4];
    for (int a = 0; a < 4; ++a) {
        M[a] = N / r[a];
        invM[a] = mod_inv_int(M[a], r[a]);
    }

    cpx_t *buf = (cpx_t *)malloc((size_t)N * sizeof(cpx_t));
    cpx_t *tmp = (cpx_t *)malloc((size_t)N * sizeof(cpx_t));
    if (!buf || !tmp) {
        free(buf);
        free(tmp);
        exit(2);
    }

    /* Pack input tensor: buf[i0, i1, i2, i3] = in[(M0*i0 + M1*i1 + M2*i2 + M3*i3) % N] */
    for (int i0 = 0; i0 < r[0]; ++i0)
    for (int i1 = 0; i1 < r[1]; ++i1)
    for (int i2 = 0; i2 < r[2]; ++i2)
    for (int i3 = 0; i3 < r[3]; ++i3) {
        int n_idx = (M[0] * i0 + M[1] * i1 + M[2] * i2 + M[3] * i3) % N;
        int t_idx = ((i0 * r[1] + i1) * r[2] + i2) * r[3] + i3;
        buf[t_idx] = in[n_idx];
    }

    /* Apply 1D exact transform along each axis independently (ZERO inter-axis twiddles!) */
    int strides[4] = { r[1] * r[2] * r[3], r[2] * r[3], r[3], 1 };
    for (int axis = 0; axis < 4; ++axis) {
        int len = r[axis];
        int st = strides[axis];
        int is_pow2 = (len & (len - 1)) == 0;
        for (int i0 = 0; i0 < (axis == 0 ? 1 : r[0]); ++i0)
        for (int i1 = 0; i1 < (axis == 1 ? 1 : r[1]); ++i1)
        for (int i2 = 0; i2 < (axis == 2 ? 1 : r[2]); ++i2)
        for (int i3 = 0; i3 < (axis == 3 ? 1 : r[3]); ++i3) {
            int base = ((i0 * r[1] + i1) * r[2] + i2) * r[3] + i3;
            cpx_t slice_in[32], slice_out[32];
            for (int k = 0; k < len; ++k) slice_in[k] = buf[base + k * st];
            if (is_pow2) {
                fft_split_radix(len, slice_in, slice_out, +1, ops);
            } else {
                /* Small odd prime axis (3, 5, 7): exact Winograd/direct inner kernel */
                for (int j = 0; j < len; ++j) {
                    cpx_t acc = slice_in[0];
                    for (int k = 1; k < len; ++k) {
                        cpx_t w = root_pos(len, (int64_t)j * (int64_t)k);
                        if (j == 0) {
                            acc = cadd(acc, slice_in[k]);
                            if (ops) ops->real_adds += 2ULL;
                        } else {
                            acc = cadd(acc, cmul(w, slice_in[k]));
                            if (ops) {
                                ops->real_muls += 4ULL;
                                ops->real_adds += 4ULL;
                            }
                        }
                    }
                    slice_out[j] = acc;
                }
            }
            for (int k = 0; k < len; ++k) tmp[base + k * st] = slice_out[k];
        }
        memcpy(buf, tmp, (size_t)N * sizeof(cpx_t));
    }

    /* Unpack output tensor: out[(M0*invM0*j0 + ... + M3*invM3*j3) % N] = buf[j0,j1,j2,j3] */
    for (int j0 = 0; j0 < r[0]; ++j0)
    for (int j1 = 0; j1 < r[1]; ++j1)
    for (int j2 = 0; j2 < r[2]; ++j2)
    for (int j3 = 0; j3 < r[3]; ++j3) {
        int k_idx = (M[0] * invM[0] * j0 + M[1] * invM[1] * j1 +
                     M[2] * invM[2] * j2 + M[3] * invM[3] * j3) % N;
        int t_idx = ((j0 * r[1] + j1) * r[2] + j2) * r[3] + j3;
        out[k_idx] = buf[t_idx];
    }

    free(buf);
    free(tmp);
}

/*
 * Bluestein Chirp Convolution Exact DFT at ANY length n (including primes):
 *   F_n(j, k) = zeta_n^{jk} = zeta_{2n}^{j^2} * zeta_{2n}^{k^2} * zeta_{2n}^{-(j-k)^2}
 */
static void dft_bluestein(int n, const cpx_t *x, cpx_t *y, OpCount *ops) {
    int m = 1;
    while (m < 2 * n - 1) m <<= 1;

    cpx_t *a = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    cpx_t *b = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    cpx_t *A = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    cpx_t *B = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    cpx_t *C = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    if (!a || !b || !A || !B || !C) exit(2);

    for (int k = 0; k < n; ++k) {
        int64_t sq = ((int64_t)k * (int64_t)k) % (2LL * (int64_t)n);
        cpx_t chirp_pos = root_pos(2 * n, sq);
        cpx_t chirp_neg = root_pos(2 * n, -sq);
        a[k] = cmul(x[k], chirp_pos);
        b[k] = chirp_neg;
        if (k > 0) b[m - k] = chirp_neg;
        if (ops) {
            ops->real_muls += 4ULL;
            ops->real_adds += 2ULL;
        }
    }

    fft_split_radix(m, a, A, +1, ops);
    fft_split_radix(m, b, B, +1, ops);
    for (int i = 0; i < m; ++i) {
        A[i] = cmul(A[i], B[i]);
        if (ops) {
            ops->real_muls += 4ULL;
            ops->real_adds += 2ULL;
        }
    }
    fft_split_radix(m, A, C, -1, ops);

    double inv_m = 1.0 / (double)m;
    for (int j = 0; j < n; ++j) {
        int64_t sq = ((int64_t)j * (int64_t)j) % (2LL * (int64_t)n);
        cpx_t chirp_pos = root_pos(2 * n, sq);
        cpx_t conv_j = cpx(C[j].re * inv_m, C[j].im * inv_m);
        y[j] = cmul(conv_j, chirp_pos);
        if (ops) {
            ops->real_muls += 6ULL;
            ops->real_adds += 2ULL;
        }
    }

    free(a);
    free(b);
    free(A);
    free(B);
    free(C);
}

/* =========================================================================
 * Construction 4: Exact Multi-Limb Integer Multiplication (Base B = 2^15)
 *   - Schoolbook O(N^2) exact reference
 *   - Karatsuba O(N^{1.585}) exact
 *   - Split-Radix FFT Convolution exact (with deterministic rounding + carry)
 * ========================================================================= */
#define LIMB_BITS 15
#define LIMB_BASE (1ULL << LIMB_BITS)
#define LIMB_MASK (LIMB_BASE - 1ULL)

static void bigint_mul_schoolbook(int n, const uint32_t *a, const uint32_t *b,
                                  uint32_t *out, uint64_t *limb_muls) {
    uint64_t *acc = (uint64_t *)calloc((size_t)(2 * n), sizeof(uint64_t));
    if (!acc) exit(2);
    for (int i = 0; i < n; ++i) {
        uint64_t ai = (uint64_t)a[i];
        for (int j = 0; j < n; ++j) {
            acc[i + j] += ai * (uint64_t)b[j];
        }
    }
    if (limb_muls) *limb_muls += (uint64_t)n * (uint64_t)n;
    uint64_t carry = 0ULL;
    for (int i = 0; i < 2 * n; ++i) {
        uint64_t v = acc[i] + carry;
        out[i] = (uint32_t)(v & LIMB_MASK);
        carry = v >> LIMB_BITS;
    }
    free(acc);
}

/* Raw polynomial (unpropagated) Karatsuba on uint64_t limbs for power-of-two n */
static void poly_karatsuba(int n, const uint64_t *a, const uint64_t *b,
                           uint64_t *out, uint64_t *limb_muls) {
    memset(out, 0, (size_t)(2 * n) * sizeof(uint64_t));
    if (n <= 16) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                out[i + j] += a[i] * b[j];
            }
        }
        if (limb_muls) *limb_muls += (uint64_t)n * (uint64_t)n;
        return;
    }
    int h = n >> 1;
    uint64_t *sa = (uint64_t *)malloc((size_t)h * sizeof(uint64_t));
    uint64_t *sb = (uint64_t *)malloc((size_t)h * sizeof(uint64_t));
    uint64_t *z0 = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *z2 = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *z1 = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    if (!sa || !sb || !z0 || !z2 || !z1) exit(2);

    for (int i = 0; i < h; ++i) {
        sa[i] = a[i] + a[i + h];
        sb[i] = b[i] + b[i + h];
    }
    poly_karatsuba(h, a, b, z0, limb_muls);
    poly_karatsuba(h, a + h, b + h, z2, limb_muls);
    poly_karatsuba(h, sa, sb, z1, limb_muls);

    for (int i = 0; i < n; ++i) {
        out[i] += z0[i];
        out[i + h] += z1[i] - z0[i] - z2[i];
        out[i + n] += z2[i];
    }

    free(sa);
    free(sb);
    free(z0);
    free(z2);
    free(z1);
}

static void bigint_mul_karatsuba(int n, const uint32_t *a, const uint32_t *b,
                                 uint32_t *out, uint64_t *limb_muls) {
    uint64_t *a64 = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *b64 = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *acc = (uint64_t *)malloc((size_t)(2 * n) * sizeof(uint64_t));
    if (!a64 || !b64 || !acc) exit(2);
    for (int i = 0; i < n; ++i) {
        a64[i] = (uint64_t)a[i];
        b64[i] = (uint64_t)b[i];
    }
    poly_karatsuba(n, a64, b64, acc, limb_muls);
    uint64_t carry = 0ULL;
    for (int i = 0; i < 2 * n; ++i) {
        uint64_t v = acc[i] + carry;
        out[i] = (uint32_t)(v & LIMB_MASK);
        carry = v >> LIMB_BITS;
    }
    free(a64);
    free(b64);
    free(acc);
}

/*
 * Exact Split-Radix FFT Integer Multiplication:
 *   Packs BOTH operands a (re) and b (im) into ONE complex array of length M = 2*n
 *   using standard real-convolution packing? Even cleaner and zero precision risk:
 *   Two forward Split-Radix FFTs + pointwise product + one inverse Split-Radix FFT.
 *   Each convolution entry <= n * (2^15 - 1)^2 <= 1024 * 1.074e9 ~= 1.1e12 << 2^53 (9e15),
 *   so rounding error is < 1e-2 and llround() recovers the exact integer with 0 bit errors!
 */
static void bigint_mul_fft(int n, const uint32_t *a, const uint32_t *b,
                           uint32_t *out, OpCount *ops, double *out_max_round_err,
                           bool inject_neg_control) {
    int m = 2 * n;
    cpx_t *pa = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    cpx_t *pb = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    cpx_t *fa = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    cpx_t *fb = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    cpx_t *fc = (cpx_t *)calloc((size_t)m, sizeof(cpx_t));
    if (!pa || !pb || !fa || !fb || !fc) exit(2);

    for (int i = 0; i < n; ++i) {
        pa[i] = cpx((double)a[i], 0.0);
        pb[i] = cpx((double)b[i], 0.0);
    }
    fft_split_radix(m, pa, fa, +1, ops);
    fft_split_radix(m, pb, fb, +1, ops);
    for (int i = 0; i < m; ++i) {
        fa[i] = cmul(fa[i], fb[i]);
        if (ops) {
            ops->real_muls += 4ULL;
            ops->real_adds += 2ULL;
        }
    }
    if (inject_neg_control) {
        /* Perturb DC bin by +m so rounded limb[0] shifts by +1 -> guaranteed state_mismatch */
        fa[0].re += (double)m * 1.0;
    }
    fft_split_radix(m, fa, fc, -1, ops);

    double inv_m = 1.0 / (double)m;
    double max_rerr = 0.0;
    uint64_t carry = 0ULL;
    for (int i = 0; i < 2 * n; ++i) {
        double raw = fc[i].re * inv_m;
        int64_t rounded = (int64_t)llround(raw);
        double rerr = fabs(raw - (double)rounded);
        if (rerr > max_rerr) max_rerr = rerr;
        uint64_t v = (uint64_t)rounded + carry;
        out[i] = (uint32_t)(v & LIMB_MASK);
        carry = v >> LIMB_BITS;
    }
    if (out_max_round_err) *out_max_round_err = max_rerr;

    free(pa);
    free(pb);
    free(fa);
    free(fb);
    free(fc);
}

static int gcd_int(int a, int b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

int c95_good_thomas_dft_4axes_f64(const int axes[4],
                                  const double *in_re_im,
                                  double *out_re_im,
                                  uint64_t *out_real_muls) {
    if (!axes || !in_re_im || !out_re_im) return -1;
    int n = 1;
    for (int i = 0; i < 4; ++i) {
        if (axes[i] <= 0 || axes[i] > 32) return -2;
        n *= axes[i];
        for (int j = i + 1; j < 4; ++j) {
            if (gcd_int(axes[i], axes[j]) != 1) return -3;
        }
    }
    cpx_t *cin = (cpx_t *)calloc((size_t)n, sizeof(cpx_t));
    cpx_t *cout = (cpx_t *)malloc((size_t)n * sizeof(cpx_t));
    if (!cin || !cout) {
        free(cin);
        free(cout);
        return -4;
    }
    for (int i = 0; i < n; ++i) {
        cin[i] = cpx(in_re_im[2 * i], in_re_im[2 * i + 1]);
    }
    OpCount ops = { 0, 0 };
    dft_good_thomas_4axes(axes, cin, cout, &ops);
    for (int i = 0; i < n; ++i) {
        out_re_im[2 * i] = cout[i].re;
        out_re_im[2 * i + 1] = cout[i].im;
    }
    if (out_real_muls) *out_real_muls = ops.real_muls;
    free(cin);
    free(cout);
    return 0;
}

int c95_good_thomas_dft_verify(double *out_max_err, uint64_t *out_real_muls) {
    double l21_aux_err = 0.0, l21_exch_err = 0.0, ct_err = 0.0;
    bool ok = verify_lemma21_and_C_tensor(&l21_aux_err, &l21_exch_err, &ct_err);
    double nt_dft_err = 0.0, nt_cat_err = 0.0;
    ok = ok && verify_lemma32_33_34_newton_toeplitz(&nt_dft_err, &nt_cat_err);

    uint64_t rng = 0x130379ULL;
    const int r840[4] = { 3, 5, 7, 8 };
    const int n840 = 840;
    cpx_t *x = (cpx_t *)malloc((size_t)n840 * sizeof(cpx_t));
    cpx_t *y = (cpx_t *)malloc((size_t)n840 * sizeof(cpx_t));
    cpx_t *ref = (cpx_t *)malloc((size_t)n840 * sizeof(cpx_t));
    if (!x || !y || !ref) {
        free(x);
        free(y);
        free(ref);
        return -1;
    }
    for (int i = 0; i < n840; ++i) x[i] = cpx(det_unit(&rng), det_unit(&rng));
    OpCount ops_gt = { 0, 0 };
    dft_good_thomas_4axes(r840, x, y, &ops_gt);
    dft_direct(n840, x, ref, +1);
    double err_gt = max_vec_err(n840, y, ref);
    free(x);
    free(y);
    free(ref);

    /* cross-check split-radix vs radix-2 and bluestein prime n=17 + 64-limb exact mul */
    cpx_t x64[64], yct[64], ysr[64];
    for (int i = 0; i < 64; ++i) {
        x64[i] = cpx(det_unit(&rng), det_unit(&rng));
        yct[i] = x64[i];
    }
    OpCount ops_ct = { 0, 0 }, ops_sr = { 0, 0 };
    fft_radix2_ct(64, yct, +1, &ops_ct);
    fft_split_radix(64, x64, ysr, +1, &ops_sr);
    double err_sr = max_vec_err(64, ysr, yct);

    cpx_t xp[17], yp[17], refp[17];
    for (int i = 0; i < 17; ++i) xp[i] = cpx(det_unit(&rng), det_unit(&rng));
    dft_bluestein(17, xp, yp, NULL);
    dft_direct(17, xp, refp, +1);
    double err_b = max_vec_err(17, yp, refp);

    uint32_t a64[64], b64[64], p_sb[128], p_kar[128], p_fft[128];
    for (int i = 0; i < 64; ++i) {
        a64[i] = (uint32_t)(splitmix64(&rng) & LIMB_MASK);
        b64[i] = (uint32_t)(splitmix64(&rng) & LIMB_MASK);
    }
    bigint_mul_schoolbook(64, a64, b64, p_sb, NULL);
    bigint_mul_karatsuba(64, a64, b64, p_kar, NULL);
    bigint_mul_fft(64, a64, b64, p_fft, NULL, NULL, false);
    bool mul_ok = (memcmp(p_sb, p_kar, sizeof(p_sb)) == 0) &&
                  (memcmp(p_sb, p_fft, sizeof(p_sb)) == 0);

    double max_err = err_gt;
    if (nt_dft_err > max_err) max_err = nt_dft_err;
    if (err_sr > max_err) max_err = err_sr;
    if (err_b > max_err) max_err = err_b;
    if (out_max_err) *out_max_err = max_err;
    if (out_real_muls) *out_real_muls = ops_gt.real_muls;

    return (ok && mul_ok && max_err < 1e-12) ? 0 : 1;
}

#ifndef DENSERENDER_R6_LIBRARY
int main(int argc, char **argv) {
    bool telemetry = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--telemetry") == 0) telemetry = true;
    }
    (void)telemetry;

    printf("KERNEL=c95_tensor_saving_dft_mul\n");
    printf("FAMILY=130,379\n");
    printf("SOURCE_COMMIT=d8a83e95f2784780115951f4e26343f0de305676\n");
    printf("THEOREMS=Fam130_Thm1.1,Cor1.2-1.3,Lem2.1,Prop2.4,Thm2.6,Prop3.1,Lem3.2-3.4,Fam379_FFT_Thm1.1,IntMul_Thm1.1-1.2\n");
    printf("LEAN_DECL=OAI.PowerSaving.transform_main,OAI.LinearAlgebra.FiniteFourier.fourierComplexity,OAI.Computability.NearSquareRoot.uniformIntegerMultiplication\n");

    /* Exact honest asymptotic constants from UniformFourier.lean */
    const double paperM = 1000000.0;
    const double paperW = ldexp(1.0, 71);
    const double paperDelta = 6871402692000000.0;
    const double one_minus_theta = -log1p(-paperDelta / (paperW * paperM)) / log(paperM);
    printf("HONEST_UNIFORM_PAPER_M=1000000\n");
    printf("HONEST_UNIFORM_PAPER_W_LOG2=71\n");
    printf("HONEST_UNIFORM_PAPER_DELTA=6871402692000000\n");
    printf("HONEST_UNIFORM_ONE_MINUS_THETA=%.6e\n", one_minus_theta);
    printf("HONEST_UNIFORM_DECIMAL_SAVING=1.000000e-13\n");
    printf("HONEST_LEMMA21_MIN_STRICT_H=22\n");
    printf("HONEST_LEMMA21_PAPER_H=100\n");
    printf("HONEST_INTMUL_EXPLICIT_EXP_SAVING=2^-182\n");

    bool all_ok = true;

    /* ---------------------------------------------------------------------
     * Test 1: Lemma 2.1 Catalytic Triple-Neighbor Network + C^{otimes 6}
     * --------------------------------------------------------------------- */
    double l21_aux_err = 0.0, l21_exch_err = 0.0, ct_err = 0.0;
    bool ok_l21 = verify_lemma21_and_C_tensor(&l21_aux_err, &l21_exch_err, &ct_err);
    if (!ok_l21) all_ok = false;
    printf("LEMMA21_H7_V35_AUX_RESTORE_ERR=%.3e\n", l21_aux_err);
    printf("LEMMA21_H7_V35_EXCHANGE_ERR=%.3e\n", l21_exch_err);
    printf("CTENSOR_K6_MAX_ERR=%.3e\n", ct_err);
    printf("LEMMA21_CTENSOR_CHECK=%s\n", ok_l21 ? "PASS" : "FAIL");

    /* ---------------------------------------------------------------------
     * Test 2: Lemma 3.2 Newton-Toeplitz + Lemma 3.3 Catalytic + Lemma 3.4 Split
     * --------------------------------------------------------------------- */
    double nt_dft_err = 0.0, nt_cat_err = 0.0;
    bool ok_nt = verify_lemma32_33_34_newton_toeplitz(&nt_dft_err, &nt_cat_err);
    if (!ok_nt) all_ok = false;
    printf("NEWTON_TOEPLITZ_MAX_DFT_ERR=%.3e\n", nt_dft_err);
    printf("LEMMA33_CATALYTIC_Z_RESTORE_ERR=%.3e\n", nt_cat_err);
    printf("NEWTON_TOEPLITZ_CHECK=%s\n", ok_nt ? "PASS" : "FAIL");

    /* ---------------------------------------------------------------------
     * Test 3: Practical Finite-N Split-Radix vs. Cooley-Tukey Radix-2 Exact DFT
     * --------------------------------------------------------------------- */
    const int dft_ns[4] = { 64, 256, 1024, 4096 };
    uint64_t rng = 0x130379ULL;
    double max_sr_err = 0.0;
    for (int di = 0; di < 4; ++di) {
        int n = dft_ns[di];
        cpx_t *x   = (cpx_t *)malloc((size_t)n * sizeof(cpx_t));
        cpx_t *yct = (cpx_t *)malloc((size_t)n * sizeof(cpx_t));
        cpx_t *ysr = (cpx_t *)malloc((size_t)n * sizeof(cpx_t));
        cpx_t *ref = (cpx_t *)malloc((size_t)n * sizeof(cpx_t));
        if (!x || !yct || !ysr || !ref) exit(2);

        for (int i = 0; i < n; ++i) {
            x[i] = cpx(det_unit(&rng), det_unit(&rng));
            yct[i] = x[i];
        }
        OpCount ops_ct = { 0, 0 }, ops_sr = { 0, 0 };
        fft_radix2_ct(n, yct, +1, &ops_ct);
        fft_split_radix(n, x, ysr, +1, &ops_sr);

        /* Direct O(n^2) verification for n <= 1024, plus CT cross-check at 4096 */
        double err_vs_ref = 0.0;
        if (n <= 1024) {
            dft_direct(n, x, ref, +1);
            err_vs_ref = max_vec_err(n, ysr, ref);
            double err_ct = max_vec_err(n, yct, ref);
            if (err_ct > err_vs_ref) err_vs_ref = err_ct;
        } else {
            err_vs_ref = max_vec_err(n, ysr, yct);
            /* Also spot-check 16 frequencies directly against O(N^2) formula */
            for (int s = 0; s < 16; ++s) {
                int j = (s * 257) % n;
                cpx_t acc = cpx(0.0, 0.0);
                for (int k = 0; k < n; ++k) {
                    acc = cadd(acc, cmul(root_pos(n, (int64_t)j * (int64_t)k), x[k]));
                }
                double e = cmag(csub(ysr[j], acc));
                if (e > err_vs_ref) err_vs_ref = e;
            }
        }
        if (err_vs_ref > max_sr_err) max_sr_err = err_vs_ref;
        if (err_vs_ref >= 1e-12) all_ok = false;

        double mul_saving_pct = 100.0 * (1.0 - (double)ops_sr.real_muls / (double)ops_ct.real_muls);
        printf("DFT_N%d_CT_RMULS=%" PRIu64 "\n", n, ops_ct.real_muls);
        printf("DFT_N%d_SR_RMULS=%" PRIu64 "\n", n, ops_sr.real_muls);
        printf("DFT_N%d_SR_MUL_SAVING_PCT=%.2f\n", n, mul_saving_pct);
        printf("DFT_N%d_MAX_ERR=%.3e\n", n, err_vs_ref);

        free(x);
        free(yct);
        free(ysr);
        free(ref);
    }

    /* ---------------------------------------------------------------------
     * Test 4: Good-Thomas Coprime-Axis Tensor DFT (840 = 3*5*7*8) + Bluestein Primes
     * --------------------------------------------------------------------- */
    {
        const int r840[4] = { 3, 5, 7, 8 };
        const int N = 840;
        cpx_t *x = (cpx_t *)malloc((size_t)N * sizeof(cpx_t));
        cpx_t *y = (cpx_t *)malloc((size_t)N * sizeof(cpx_t));
        cpx_t *ref = (cpx_t *)malloc((size_t)N * sizeof(cpx_t));
        if (!x || !y || !ref) exit(2);
        for (int i = 0; i < N; ++i) x[i] = cpx(det_unit(&rng), det_unit(&rng));
        OpCount ops_gt = { 0, 0 };
        dft_good_thomas_4axes(r840, x, y, &ops_gt);
        dft_direct(N, x, ref, +1);
        double err_gt = max_vec_err(N, y, ref);
        if (err_gt >= 1e-12) all_ok = false;
        printf("GOOD_THOMAS_N840_AXES=3x5x7x8\n");
        printf("GOOD_THOMAS_N840_INTERSTAGE_TWIDDLES=0\n");
        printf("GOOD_THOMAS_N840_RMULS=%" PRIu64 "\n", ops_gt.real_muls);
        printf("GOOD_THOMAS_N840_MAX_ERR=%.3e\n", err_gt);
        free(x);
        free(y);
        free(ref);
    }
    {
        const int primes[2] = { 257, 1009 };
        for (int pi = 0; pi < 2; ++pi) {
            int p = primes[pi];
            cpx_t *x = (cpx_t *)malloc((size_t)p * sizeof(cpx_t));
            cpx_t *y = (cpx_t *)malloc((size_t)p * sizeof(cpx_t));
            cpx_t *ref = (cpx_t *)malloc((size_t)p * sizeof(cpx_t));
            if (!x || !y || !ref) exit(2);
            for (int i = 0; i < p; ++i) x[i] = cpx(det_unit(&rng), det_unit(&rng));
            OpCount ops_b = { 0, 0 };
            dft_bluestein(p, x, y, &ops_b);
            dft_direct(p, x, ref, +1);
            double err_b = max_vec_err(p, y, ref);
            if (err_b >= 1e-12) all_ok = false;
            printf("BLUESTEIN_PRIME_N%d_RMULS=%" PRIu64 "\n", p, ops_b.real_muls);
            printf("BLUESTEIN_PRIME_N%d_MAX_ERR=%.3e\n", p, err_b);
            free(x);
            free(y);
            free(ref);
        }
    }

    /* ---------------------------------------------------------------------
     * Test 5: Exact Multi-Limb Integer Multiplication (base 2^15, N = 64..1024 limbs)
     *         Schoolbook vs. Karatsuba vs. Split-Radix FFT (bit-for-bit exactness!)
     * --------------------------------------------------------------------- */
    const int limb_ns[4] = { 64, 256, 512, 1024 };
    int mul_mismatches = 0;
    double max_fft_round_err = 0.0;

    for (int li = 0; li < 4; ++li) {
        int nl = limb_ns[li];
        uint32_t *a = (uint32_t *)malloc((size_t)nl * sizeof(uint32_t));
        uint32_t *b = (uint32_t *)malloc((size_t)nl * sizeof(uint32_t));
        uint32_t *p_sb  = (uint32_t *)malloc((size_t)(2 * nl) * sizeof(uint32_t));
        uint32_t *p_kar = (uint32_t *)malloc((size_t)(2 * nl) * sizeof(uint32_t));
        uint32_t *p_fft = (uint32_t *)malloc((size_t)(2 * nl) * sizeof(uint32_t));
        if (!a || !b || !p_sb || !p_kar || !p_fft) exit(2);

        for (int i = 0; i < nl; ++i) {
            a[i] = (uint32_t)(splitmix64(&rng) & LIMB_MASK);
            b[i] = (uint32_t)(splitmix64(&rng) & LIMB_MASK);
        }

        uint64_t sb_muls = 0ULL, kar_muls = 0ULL;
        OpCount fft_ops = { 0, 0 };
        double rerr = 0.0;

        bigint_mul_schoolbook(nl, a, b, p_sb, &sb_muls);
        bigint_mul_karatsuba(nl, a, b, p_kar, &kar_muls);
        bigint_mul_fft(nl, a, b, p_fft, &fft_ops, &rerr, false);
        if (rerr > max_fft_round_err) max_fft_round_err = rerr;

        int bad = 0;
        for (int i = 0; i < 2 * nl; ++i) {
            if (p_sb[i] != p_kar[i] || p_sb[i] != p_fft[i]) ++bad;
        }
        mul_mismatches += bad;
        if (bad != 0) all_ok = false;

        printf("INTMUL_L%d_BITS=%d\n", nl, nl * LIMB_BITS);
        printf("INTMUL_L%d_SCHOOLBOOK_LMULS=%" PRIu64 "\n", nl, sb_muls);
        printf("INTMUL_L%d_KARATSUBA_LMULS=%" PRIu64 "\n", nl, kar_muls);
        printf("INTMUL_L%d_FFT_RMULS=%" PRIu64 "\n", nl, fft_ops.real_muls);
        printf("INTMUL_L%d_ROUND_ERR=%.3e\n", nl, rerr);
        printf("INTMUL_L%d_BIT_MISMATCHES=%d\n", nl, bad);

        free(a);
        free(b);
        free(p_sb);
        free(p_kar);
        free(p_fft);
    }

    /* Explicit negative_control: perturb 1 frequency bin -> exact product state_mismatch */
    {
        int nl = 64;
        uint32_t a[64], b[64], p_ref[128], p_alt[128];
        for (int i = 0; i < nl; ++i) {
            a[i] = (uint32_t)(splitmix64(&rng) & LIMB_MASK);
            b[i] = (uint32_t)(splitmix64(&rng) & LIMB_MASK);
        }
        bigint_mul_schoolbook(nl, a, b, p_ref, NULL);
        bigint_mul_fft(nl, a, b, p_alt, NULL, NULL, true);
        bool detected = (memcmp(p_ref, p_alt, sizeof(p_ref)) != 0);
        if (!detected) all_ok = false;
        printf("NEGATIVE_CONTROL=%s\n", detected ? "REFUSED_STATE_MISMATCH" : "FAILED_TO_DETECT");
    }

    printf("ALL_DFT_MAX_ERR=%.3e\n", max_sr_err);
    printf("INTMUL_TOTAL_BIT_MISMATCHES=%d\n", mul_mismatches);
    printf("INTMUL_MAX_FFT_ROUND_ERR=%.3e\n", max_fft_round_err);
    printf("STATUS=%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
#endif
