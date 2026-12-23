// denserender_metal: native Apple Silicon Metal softspace particle & analytic boundary render engine.
//
// Two scene protocols share one lattice.  A pack whose consts.json names "protocol": "drsp1" runs the universal
// scene protocol (see the drsp1 sections below): a stream of 80-byte primitives of any count.  A pack without the
// key, or with "aquarius-legacy", runs the twelve-vessel loop described next.
//
// Interior state: one point of Z_M x Z_M per particle (meridional phase, swirl phase),
// M = 22500 * 2^16, with resident invariants (vessel, shell, colour channel, radius, shimmer).
// Interior map: one time unit (1/750 s) adds n * 2^16 to the meridional phase and 6 * 2^16
// to the swirl phase, modulo M.  It is a bijection of the state set and erases nothing.
// Boundary: one pass per frame.  A compute kernel materializes the 11 trail points of every
// particle straight from the integer state (the trail is the same particle at ten earlier
// steps), a draw pass composites the ribbons in index order, and a post pass writes pixels.
//
// Build: see Makefile.   Usage: softspace_film MODE [options]; run without arguments for help.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <CommonCrypto/CommonDigest.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>
#import <simd/simd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <set>
#include <cstring>
#include <algorithm>
#include <mach/mach_time.h>
#include <unistd.h>
#include "r6_kernels.h"
#include "drsp1.h"

// ------------------------------------------------------------------ lattice and layout
static const uint32_t UNITS = 22500;            // time units in one flow period (30 s)
static const uint32_t MSHIFT = 16;
static const uint32_t MMOD = UNITS << MSHIFT;   // 1,474,560,000
static const int UNITS_PER_FRAME = 25;
static const int UNITS_PER_TRAIL_STEP = 30;
static const int UNITS_PER_CH_STEP = 21;
static const int TR_UNITS = 3300;               // rest instant t_r = 4.4 s
static const int K = 11;                        // trail points
static const int NV = 12;                       // vessels

enum {
    U_BSWIRL = 0,                 // [v*11+k]
    U_BBRIGHT = U_BSWIRL + 132,   // [v*11+k]
    U_STAB = U_BBRIGHT + 132,     // [v*7+c]
    U_SLABEXT = U_STAB + 84,      // [v]
    U_CAMDIRX = U_SLABEXT + 12,
    U_CAMDIRY = U_CAMDIRX + 12,
    U_CN = U_CAMDIRY + 12,
    U_SN = U_CN + 12,
    U_CHFN = U_SN + 12,           // [c*11+k]
    U_CHDISP = U_CHFN + 132,      // [c*11+k]
    U_CHTX = U_CHDISP + 132,      // channel tangent x [c]
    U_CHTY = U_CHTX + 12,
    U_RADT = U_CHTY + 12,         // [k]
    U_LUMT = U_RADT + 11,
    U_CHRADT = U_LUMT + 11,
    U_CHLUMT = U_CHRADT + 11,
    U_SHELLA = U_CHLUMT + 11,     // [5]
    U_HUE = U_SHELLA + 5,         // [7]
    U_OK = U_HUE + 7,             // 4 matrices of 9, row-major: M1, M2, M1inv, M2inv
    U_SCAL = U_OK + 36,
    U_COUNT = U_SCAL + 24
};
enum { S_LOOP2 = 0, S_DETAILW, S_RRING, S_TINTK, S_GLINT, S_CAPPX, S_TWINA, S_TWINSC, S_CAMX, S_CAMY, S_CAMZ,
       S_GIN, S_HEROCX, S_HEROCY, S_CHLSPAN, S_CHSSTART };
enum { T_MSTEP = 0 /* [s*11+k], 5 shells */, T_LSTEP = 55 /* [k] */, T_COUNT = 66 };

struct Particle { uint32_t p0, l0, meta; float rad, a, b, c, d; };
struct TrailPoint { float pos[3]; float opac; float side[3]; float col[3]; };   // 40 bytes

struct RenderU {
    simd_float4 camPos;     // xyz
    simd_float4 right;      // xyz, w = 1/tanHalfX
    simd_float4 up;         // xyz, w = 1/tanHalfY
    simd_float4 fwd;        // xyz, w = px per radian (W / (2 tanHalfX))
    simd_float4 p0;         // x = emissive gain, y = exposure, z = near, w = far
    simd_float4 p1;         // x = bloom intensity, y = bloom threshold, z = saturation, w = vignette
    simd_float4 p2;         // x = film slope, y = W, z = H, w = grain
    simd_float4 lens;       // x unused, y = focus distance (m), z = pixel kernel sigma (px), w = kernel cap (px)
    simd_float4 aPos, aRight, aUp, aFwd;   // camera at shutter open
    simd_float4 bPos, bRight, bUp, bFwd;   // camera at shutter close
    simd_float4 ring;       // rgb = scene-linear colour of the core ring, w = 1 resolves it after the film curve
    simd_float4 ringp;      // x = shutter samples per frame, y = core half-width / sleeve half-width, z = bit j set: draw vessel j's ring, w = trails per ring
    simd_float4 dof;        // the layer before the lens: x = circle of confusion at infinity (px), y = ground z (m),
                            // z = the layer's scale m (2 or 4), w = what the disc gives up, in c^2 (px^2)
};

// ------------------------------------------------------------------ Metal source
static const char *kMetalBody = R"METAL(
#include <metal_stdlib>
using namespace metal;

#define TWO_PI 6.283185307179586f
#define PI_F 3.141592653589793f
constant uint MMOD = 1474560000u;
constant uint TAB_DIV = 90000u;      // MMOD / 16384
constant uint TAB_N = 16384u;
constant float RV = 1.60f;
constant float HV = 0.96f;
constant float TPS = 2.4f;
constant float OSW = 0.5235987755982988f;   // pi / 6

struct Particle { uint p0; uint l0; uint meta; float rad; float a; float b; float c; float d; };
struct Point { packed_float3 pos; float opac; packed_float3 side; packed_float3 col; };

struct RenderU {
    float4 camPos; float4 right; float4 up; float4 fwd; float4 p0; float4 p1; float4 p2;
    float4 lens; float4 aPos; float4 aRight; float4 aUp; float4 aFwd; float4 bPos; float4 bRight; float4 bUp; float4 bFwd;
    float4 ring;
    float4 ringp;
    float4 dof;
};

static inline uint addmod(uint a, uint b) { uint s = a + b; return s >= MMOD ? s - MMOD : s; }
static inline float sstep(float e0, float e1, float x) { float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t); }

// angle = psi + g(psi) for the lattice phase P, returned as (cos, sin)
static inline float2 phase_cs(uint P, const device float *tab, uint row)
{
    uint idx = P / TAB_DIV;
    uint rem = P - idx * TAB_DIV;
    float fr = float(rem) * (1.0f / 90000.0f);
    float g0 = tab[row * TAB_N + idx];
    float g1 = tab[row * TAB_N + ((idx + 1u) & (TAB_N - 1u))];
    float g = g0 + (g1 - g0) * fr;
    // signed turn in [-0.5, 0.5) keeps the float argument small
    float turn = (float(idx) + fr) * (1.0f / 16384.0f);
    turn = turn >= 0.5f ? turn - 1.0f : turn;
    float th = turn * TWO_PI + g;
    return float2(cos(th), sin(th));
}

static inline float lattice_angle(uint L)
{
    int s = L >= (MMOD >> 1) ? int(L) - int(MMOD) : int(L);
    return float(s) * (TWO_PI / 1474560000.0f);
}

static inline float3 mul3(const device float *m, float3 v)
{
    return float3(m[0] * v.x + m[1] * v.y + m[2] * v.z,
                  m[3] * v.x + m[4] * v.y + m[5] * v.z,
                  m[6] * v.x + m[7] * v.y + m[8] * v.z);
}

kernel void materialize(const device Particle *parts [[buffer(0)]],
                        const device float *tab [[buffer(1)]],
                        const device float *U [[buffer(2)]],
                        const device uint *T [[buffer(3)]],
                        device Point *out [[buffer(4)]],
                        uint tid [[thread_position_in_grid]])
{
    Particle p = parts[tid];
    uint kind = p.meta & 3u;
    uint vessel = (p.meta >> 2) & 15u;
    uint sidx = (p.meta >> 6) & 7u;
    uint chan = (p.meta >> 9) & 7u;

    const device float *S = U + U_SCAL;
    float rr = S[S_RRING];
    float3 cam = float3(S[S_CAMX], S[S_CAMY], S[S_CAMZ]);
    float detailW = S[S_DETAILW];

    float3 pos[11];
    float3 col[11];
    float rad[11];
    float opac[11];

    if (kind == 3u && detailW <= 0.0f) {
        for (int k = 0; k < 11; ++k) {
            Point q;
            q.pos = packed_float3(float3(rr, 0.0f, 0.0f));
            q.opac = 0.0f;
            q.side = packed_float3(float3(0.0f));
            q.col = packed_float3(float3(0.0f));
            out[tid * 11u + uint(k)] = q;
        }
        return;
    }

    if (kind == 0u || kind == 3u) {
        float a = U[U_SHELLA + sidx];
        float cn = U[U_CN + vessel], sn = U[U_SN + vessel];
        float cdx = U[U_CAMDIRX + vessel], cdy = U[U_CAMDIRY + vessel];
        float se = U[U_SLABEXT + vessel];
        float tintw = S[S_TINTK] * U[U_STAB + vessel * 7u + chan];
        float htarget = U[U_HUE + chan];
        float shimmer = p.a * (0.85f + 0.15f * sin(S[S_LOOP2] + p.b));
        float mult = (kind == 3u) ? detailW : 1.0f;
        for (int k = 0; k < 11; ++k) {
            uint P = addmod(p.p0, T[T_MSTEP + sidx * 11u + uint(k)]);
            float2 cs = phase_cs(P, tab, sidx);
            float u = 0.5f - a * cs.x;
            float su = sqrt(u);
            float w = a * cs.y / su;
            uint L = addmod(p.l0, T[T_LSTEP + uint(k)]);
            float lam = lattice_angle(L) + U[U_BSWIRL + vessel * 11u + uint(k)];
            float sl = sin(lam), cl = cos(lam);
            float X = su * sl, Y = su * cl;
            float xl = RV * X, yl = RV * Y, zl = HV * w;
            float vzh = 1.0f - 2.0f * u - w * w;
            float vx = (RV * TPS) * (X * w + OSW * Y);
            float vy = (RV * TPS) * (Y * w - OSW * X);
            float vz = (HV * TPS) * vzh;
            float speed = sqrt(vx * vx + vy * vy + vz * vz);
            float relx = xl * cn - yl * sn;
            float rely = xl * sn + yl * cn;
            pos[k] = float3(rr * cn + relx, rr * sn + rely, zl);

            float svz = tanh(6.2f * vzh);
            float pw = max(0.0f, svz), nw = max(0.0f, -svz), neu = 1.0f - fabs(svz);
            float3 base = pw * float3(1.00f, 0.29f, 0.014f) * 2.15f
                        + neu * float3(0.74f, 0.80f, 0.88f) * 0.14f
                        + nw * float3(0.012f, 0.21f, 1.00f) * 1.12f;
            // Oklab hue rotation toward the channel hue, L and C kept
            float3 lms = mul3(U + U_OK, base);
            lms = pow(max(lms, float3(0.0f)), float3(1.0f / 3.0f));
            float3 lab = mul3(U + U_OK + 9, lms);
            float C0 = length(lab.yz);
            float h0 = atan2(lab.z, lab.y);
            float dh = htarget - h0 + PI_F;
            dh = dh - TWO_PI * floor(dh / TWO_PI) - PI_F;
            float drot = clamp(tintw * dh, -0.6981317007977318f, 0.6981317007977318f);
            float h1 = h0 + drot;
            float3 lab1 = float3(lab.x, C0 * cos(h1), C0 * sin(h1));
            float3 lc = mul3(U + U_OK + 27, lab1);
            float3 rgb = max(mul3(U + U_OK + 18, lc * lc * lc), float3(0.0f));

            float speedn = clamp(speed / 2.2f, 0.22f, 2.3f);
            float vzc = 0.12f + 0.88f * pow(fabs(svz), 1.15f);
            float dp = fabs(relx * cdx + rely * cdy) / RV;
            float inslab = exp(-(dp / 0.24f) * (dp / 0.24f));
            float sgain = se * (0.50f + 1.05f * inslab) + (1.0f - se) * 1.05f;
            float sopac = se * (0.42f + 0.72f * inslab) + (1.0f - se) * 0.85f;
            float inten = pow(speedn, 1.45f) * vzc * shimmer * U[U_LUMT + uint(k)] * U[U_BBRIGHT + vessel * 11u + uint(k)] * sgain;
            col[k] = rgb * (inten * mult);
            opac[k] = clamp((0.48f * pw + 0.14f * nw + 0.16f * neu) * sopac, 0.05f, 0.65f) * mult;
            rad[k] = p.rad * U[U_RADT + uint(k)] * (1.12f * pw + 0.64f * nw + 0.78f * neu);
        }
    } else if (kind == 1u) {
        float a = S[S_TWINA];
        float sc = S[S_TWINSC];
        float cn = U[U_CN + vessel], sn = U[U_SN + vessel];
        for (int k = 0; k < 11; ++k) {
            uint P = addmod(p.p0, T[T_MSTEP + 1u * 11u + uint(k)]);
            float2 cs = phase_cs(P, tab, 5u);
            float da = sqrt(0.25f - (a * cs.x) * (a * cs.x));
            float u = sc * (1.0f - 2.0f * a * cs.x) / (2.0f * da);
            float w = a * cs.y / sqrt(da * (da + sc));
            float su = sqrt(u);
            uint L = addmod(p.l0, T[T_LSTEP + uint(k)]);
            float lam = lattice_angle(L) + U[U_BSWIRL + vessel * 11u + uint(k)];
            float xl = RV * su * sin(lam), yl = RV * su * cos(lam), zl = HV * w;
            pos[k] = float3(rr * cn + xl * cn - yl * sn, rr * sn + xl * sn + yl * cn, zl);
            float vzh = 1.0f - 2.0f * u - w * w;
            float st = tanh(3.2f * vzh);
            float3 base = max(0.0f, st) * float3(1.00f, 0.78f, 0.45f)
                        + (1.0f - fabs(st)) * float3(0.88f, 0.94f, 1.00f)
                        + max(0.0f, -st) * float3(0.48f, 0.76f, 1.00f);
            float pulse = 0.60f + 2.00f * exp(-(cs.x / 0.16f) * (cs.x / 0.16f));
            col[k] = base * (1.25f * pulse * U[U_LUMT + uint(k)] * U[U_BBRIGHT + vessel * 11u + uint(k)]);
            rad[k] = p.rad * U[U_RADT + uint(k)];
            opac[k] = 0.42f;
        }
    } else {
        // glass channel filament of channel c = vessel, carried by the ring-mode flux
        uint c = vessel;
        uint c1 = (c + 1u) % 12u;
        float2 p0 = rr * float2(U[U_CN + c], U[U_SN + c]);
        float2 tg = float2(U[U_CHTX + c], U[U_CHTY + c]);
        float2 ro = float2(tg.y, -tg.x);
        float lspan = S[S_CHLSPAN], sstart = S[S_CHSSTART];
        float pois = 0.45f + 0.55f * (1.0f - p.c * p.c);
        float glint = S[S_GLINT];
        float upos[11];
        for (int k = 0; k < 11; ++k) {
            float v = p.d + U[U_CHDISP + c * 11u + uint(k)] * pois / lspan;
            upos[k] = v - floor(v);
        }
        float uhead = upos[10];
        for (int k = 0; k < 11; ++k) {
            float du = upos[k] - uhead + 0.5f;
            du = du - floor(du) - 0.5f;
            float uu = clamp(uhead + du, 0.0f, 1.0f);
            float salong = sstart + uu * lspan;
            float ang = p.b + 1.4f * uu;
            float rrad = p.c * 0.105f;
            float2 xy = p0 + tg * salong + ro * (rrad * cos(ang));
            pos[k] = float3(xy.x, xy.y, rrad * sin(ang));
            float fn = U[U_CHFN + c * 11u + uint(k)];
            float mag = fabs(fn);
            float wp = 0.5f * (1.0f + tanh(12.0f * fn));
            float3 base = wp * float3(1.00f, 0.44f, 0.045f) * 1.85f + (1.0f - wp) * float3(0.07f, 0.50f, 1.00f) * 2.05f;
            float edge = pow(max(sin(PI_F * uu), 0.0f), 0.72f);
            float inten = (0.14f + 7.60f * pow(mag, 1.32f)) * edge * U[U_CHLUMT + uint(k)] * p.a * glint;
            col[k] = base * inten;
            rad[k] = p.rad * U[U_CHRADT + uint(k)] * (0.42f + 1.25f * mag);
            opac[k] = clamp((0.26f + 0.62f * pow(mag, 0.85f)) * edge * (1.0f + 0.12f * (glint - 1.0f) / 0.25f), 0.12f, 0.90f);
        }
        (void)c1;
    }

    // soft limb of the hero vessel's shells while the camera is near or inside it
    float gin = S[S_GIN];
    if (gin > 0.0f && ((kind == 0u && vessel == 10u) || kind == 3u)) {
        float3 hc = float3(S[S_HEROCX], S[S_HEROCY], 0.0f);
        for (int k = 0; k < 11; ++k) {
            float3 q = pos[k] - hc;
            float uu = (q.x * q.x + q.y * q.y) / (RV * RV);
            float ww = q.z / HV;
            float du = 1.0f - 2.0f * uu - ww * ww;
            float dw = -2.0f * uu * ww;
            float3 n = float3(du * 2.0f * q.x / (RV * RV), du * 2.0f * q.y / (RV * RV), dw / HV);
            n = n / (length(n) + 1e-12f);
            float3 v = pos[k] - cam;
            v = v / (length(v) + 1e-12f);
            float t = clamp(fabs(dot(n, v)) / 0.5f, 0.0f, 1.0f);
            float soft = t * t * (3.0f - 2.0f * t);
            opac[k] *= 1.0f - gin * (1.0f - soft);
        }
    }

    // camera-facing ribbon: half-width vector per point, whole trail capped at cap_px reference angular width
    float3 side[11];
    float hw[11];
    float maxratio = 1.0f;
    float cappx = S[S_CAPPX];
    for (int k = 0; k < 11; ++k) {
        float3 tg = (k == 0) ? pos[1] - pos[0] : ((k == 10) ? pos[10] - pos[9] : pos[k + 1] - pos[k - 1]);
        tg = tg / (length(tg) + 1e-9f);
        float3 tocam = cam - pos[k];
        float3 sd = cross(tg, tocam);
        side[k] = sd / (length(sd) + 1e-9f);
        hw[k] = rad[k] * 1.85f;
        if (cappx > 0.0f) {
            float lim = 0.5f * cappx * 1.875e-4f * length(tocam);
            maxratio = max(maxratio, hw[k] / max(lim, 1e-12f));
        }
    }
    for (int k = 0; k < 11; ++k) {
        Point q;
        q.pos = packed_float3(pos[k]);
        q.opac = opac[k];
        q.side = packed_float3(side[k] * (hw[k] / maxratio));
        q.col = packed_float3(col[k]);
        out[tid * 11u + uint(k)] = q;
    }
}

// ------------------------------------------------------------------ ribbons
// Each ribbon is read out through the pixel and the shutter in closed form.  Across the ribbon the picture is its
// box profile (half-width w) convolved with one parabolic kernel whose variance is the sum of two terms:
// the pixel (sigma^2) and the open shutter (camera motion across the ribbon, L^2 / 12).  The kernel integrates to
// one, so every ribbon keeps its light.
//
// The lens follows Unreal's rule (r.Translucency.AutoBeforeDOF, default 0.5): a translucent mesh whose bounds centre
// lies deeper along the view than twice the focus distance is drawn before depth of field, and is then blurred by the
// circle of confusion of the opaque depth behind each pixel, which in this scene is the ground.  Every other mesh is
// drawn after depth of field and stays sharp.  Trails, sleeves and glass that are drawn before the lens go into a
// layer of 1/m the size (the pixel kernel grows by the layer pixel's box, (m^2 - 1) / 12) and get one disc gather
// there (gather_fs).  A core before the lens is 76 times white and keeps its full size: it passes the disc in
// closed form (ring_lens_fs) and joins the sharp cores in the cover target.
struct RibbonV {
    float4 position [[position]];
    float3 rel;
    float4 col;
    float d [[center_no_perspective]];
    float w [[center_no_perspective]];
    float a [[center_no_perspective]];
};

static inline float2 screen_px(float3 pw, float4 camPos, float4 right, float4 up, float4 fwd, float2 halfSize)
{
    float3 r = pw - camPos.xyz;
    float z = max(dot(r, fwd.xyz), 0.02f);
    return float2(dot(r, right.xyz) * right.w, dot(r, up.xyz) * up.w) / z * halfSize;
}

static inline float ribbon_cov(float d, float w, float a)
{
    return smoothstep(-a, a, d + w) - smoothstep(-a, a, d - w);
}

// circle of confusion, in pixels, of the ground behind the screen point s (pixels from the centre, y up)
static inline float ground_coc(float2 s, constant RenderU &ru)
{
    float2 q = s / (float2(ru.p2.y, ru.p2.z) * 0.5f);
    float dz = ru.fwd.z + ru.right.z * (q.x / ru.right.w) + ru.up.z * (q.y / ru.up.w);
    float h = ru.dof.y - ru.camPos.z;
    float zg = (dz < -1e-6f && h < 0.0f) ? h / dz : 1e9f;
    return ru.dof.x * fabs(zg - ru.lens.y) / zg;
}

vertex RibbonV ribbon_vs(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device Point *pts [[buffer(0)]],
                         constant RenderU &ru [[buffer(1)]])
{
    uint k = vid >> 1;
    float sgn = (vid & 1u) ? 1.0f : -1.0f;
    Point p = pts[iid * 11u + k];
    float3 c = float3(p.pos);
    float3 sd = float3(p.side);
    float hwm = length(sd);
    float3 relc = c - ru.camPos.xyz;
    float zv = dot(relc, ru.fwd.xyz);
    float pxPerM = ru.fwd.w / max(fabs(zv), 0.02f);
    float wpx = hwm * pxPerM;
    float3 dir = hwm > 0.0f ? sd / hwm : float3(0.0f);
    float2 hs = float2(ru.p2.y, ru.p2.z) * 0.5f;
    float2 s0 = screen_px(c, ru.camPos, ru.right, ru.up, ru.fwd, hs);
    float2 s1 = screen_px(c + dir * (4.0f / pxPerM), ru.camPos, ru.right, ru.up, ru.fwd, hs);
    float2 nrm = s1 - s0;
    float nl = length(nrm);
    nrm = nl > 1e-5f ? nrm / nl : float2(0.0f);
    float2 mv = screen_px(c, ru.bPos, ru.bRight, ru.bUp, ru.bFwd, hs) - screen_px(c, ru.aPos, ru.aRight, ru.aUp, ru.aFwd, hs);
    float lperp = dot(mv, nrm);
    float sig2 = ru.lens.z * ru.lens.z + lperp * lperp * (1.0f / 12.0f);
    float ka = min(sqrt(5.0f * sig2), ru.lens.w);
    float we = wpx + ka;
    float3 rel = relc + dir * (sgn * we / pxPerM);
    float xv = dot(rel, ru.right.xyz), yv = dot(rel, ru.up.xyz), z2 = dot(rel, ru.fwd.xyz);
    float n = ru.p0.z, f = ru.p0.w;
    RibbonV o;
    o.position = float4(xv * ru.right.w, yv * ru.up.w, (z2 - n) * f / (f - n), z2);
    if (hwm <= 0.0f) o.position = float4(0.0f, 0.0f, -1.0f, 1.0f);
    o.rel = rel;
    o.col = float4(float3(p.col), p.opac);
    o.d = sgn * we;
    o.w = wpx;
    o.a = ka;
    return o;
}

fragment float4 ribbon_fs(RibbonV in [[stage_in]], constant RenderU &ru [[buffer(1)]])
{
    float cov = ribbon_cov(in.d, in.w, in.a);
    float fade = smoothstep(0.10f, 0.45f, length(in.rel));
    float a = in.col.a * fade * cov;
    return float4(in.col.rgb * (ru.p0.x * fade), a);
}

// ------------------------------------------------------------------ core ring and its sleeve
// The core ring is 76 times white and, from outside a vessel, about one pixel wide.  Unreal renders a frame as a few
// shutter samples: each sample is blurred along the motion over its own share of the open shutter, passed through the
// film curve, and the curved samples are averaged.  For most of the picture that equals the curve of the mean closely
// enough.  For the ring it does not: a sample the ring covers is white whatever else is there, so a pixel shows the
// fraction of its samples that the blurred ring covers.  The ring and its sleeve are therefore resolved per sample here.
//
// Across the ring, in pixels: the core has half-width w, the travel during one sample is l, and the samples sit at
// offsets (k - (n - 1) / 2) l.  In one sample the blurred core covers the half-width F = w + l / 2.
struct RingV {
    float4 position [[position]];
    float3 rel;
    float4 col;
    float d [[center_no_perspective]];
    float w [[center_no_perspective]];      // half-width of the feature, px
    float a [[center_no_perspective]];      // half-width of the pixel kernel, px
    float l [[center_no_perspective]];      // travel across the feature during one shutter sample, px
    float rc [[center_no_perspective]];     // a core before the lens: radius of its circle of confusion, px (else zero)
};

vertex RingV ring_vs(uint vid [[vertex_id]], uint iid [[instance_id]],
                     const device Point *pts [[buffer(0)]],
                     constant RenderU &ru [[buffer(1)]])
{
    uint k = vid >> 1;
    float sgn = (vid & 1u) ? 1.0f : -1.0f;
    Point p = pts[iid * 11u + k];
    float3 c = float3(p.pos);
    float3 sd = float3(p.side);
    float hwm = length(sd);
    float3 relc = c - ru.camPos.xyz;
    float zv = dot(relc, ru.fwd.xyz);
    float pxPerM = ru.fwd.w / max(fabs(zv), 0.02f);
    float wpx = hwm * pxPerM;
    float3 dir = hwm > 0.0f ? sd / hwm : float3(0.0f);
    float2 hs = float2(ru.p2.y, ru.p2.z) * 0.5f;
    float2 s0 = screen_px(c, ru.camPos, ru.right, ru.up, ru.fwd, hs);
    float2 s1 = screen_px(c + dir * (4.0f / pxPerM), ru.camPos, ru.right, ru.up, ru.fwd, hs);
    float2 nrm = s1 - s0;
    float nl = length(nrm);
    nrm = nl > 1e-5f ? nrm / nl : float2(0.0f);
    float2 mv = screen_px(c, ru.bPos, ru.bRight, ru.bUp, ru.bFwd, hs) - screen_px(c, ru.aPos, ru.aRight, ru.aUp, ru.aFwd, hs);
    float lperp = fabs(dot(mv, nrm));
    float ka = min(sqrt(5.0f * (ru.lens.z * ru.lens.z)), ru.lens.w);
    float rc = ru.dof.x > 0.0f ? 0.5f * ground_coc(s0, ru) : 0.0f;       // a core before the lens widens by its circle of confusion
    float we = wpx + 0.5f * lperp + ka + rc;
    float3 rel = relc + dir * (sgn * we / pxPerM);
    float xv = dot(rel, ru.right.xyz), yv = dot(rel, ru.up.xyz), z2 = dot(rel, ru.fwd.xyz);
    float n = ru.p0.z, f = ru.p0.w;
    uint per = uint(max(ru.ringp.w, 1.0f));
    bool drawn = ((uint(ru.ringp.z) >> (iid / per)) & 1u) != 0u;     // this draw's vessels
    RingV o;
    o.position = float4(xv * ru.right.w, yv * ru.up.w, (z2 - n) * f / (f - n), z2);
    if (hwm <= 0.0f || !drawn) o.position = float4(0.0f, 0.0f, -1.0f, 1.0f);
    o.rel = rel;
    o.col = float4(float3(p.col), p.opac);
    o.d = sgn * we;
    o.w = wpx;
    o.a = ka;
    o.l = lperp / max(ru.ringp.x, 1.0f);
    o.rc = rc;
    return o;
}

// The core writes two numbers into its own target: red is the fraction of the pixel's samples its blurred footprint
// covers, green is the fraction of the pixel the unblurred core covers (its light).  The scene target holds the picture
// without the core, and in its alpha channel the transmittance T of everything Unreal draws over the core (the trails
// and the glass).  The bloom source and the tone pass resolve the two classes of samples each through its own curve.
fragment float4 ring_fs(RingV in [[stage_in]], constant RenderU &ru [[buffer(1)]])
{
    int n = int(clamp(ru.ringp.x, 1.0f, 8.0f));
    float F = in.w + 0.5f * in.l;
    float acc = 0.0f;
    for (int k = 0; k < n; ++k) acc += ribbon_cov(in.d - (float(k) - 0.5f * float(n - 1)) * in.l, F, in.a);
    float fade = smoothstep(0.10f, 0.45f, length(in.rel));
    float w2 = in.col.a * fade * acc / float(n);
    return float4(w2, w2 * in.w / F, 0.0f, 1.0f);
}

// A core ring that Unreal draws before the lens.  Unreal blurs its bare line: across the ring, the box of one shutter
// sample (half-width F) meets the disc of confusion (radius rc), whose spread across a line is a semicircle.  The pixel
// then covers the widened band (half-width F + rc) and the film curve follows, as for a sharp core.  Red is the
// fraction of the pixel's shutter samples the band covers.  Green is its light, less what the layer before the lens
// holds back in front of it (that layer's transmittance, gathered with it).
static inline float semi_cdf(float t)
{
    t = clamp(t, -1.0f, 1.0f);
    return 0.5f + (t * sqrt(1.0f - t * t) + asin(t)) * 0.31830989f;
}

fragment float4 ring_lens_fs(RingV in [[stage_in]], constant RenderU &ru [[buffer(1)]], texture2d<float> layer [[texture(0)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    int n = int(clamp(ru.ringp.x, 1.0f, 8.0f));
    float F = in.w + 0.5f * in.l;
    float rc = max(in.rc, 1e-3f);
    float cov = 0.0f, light = 0.0f;
    for (int k = 0; k < n; ++k) {
        float u = in.d - (float(k) - 0.5f * float(n - 1)) * in.l;
        float f = ribbon_cov(u, F + rc, in.a);
        cov += f;
        light += f * (semi_cdf((u + F) / rc) - semi_cdf((u - F) / rc));
    }
    float fade = smoothstep(0.10f, 0.45f, length(in.rel));
    float k0 = in.col.a * fade / float(n);
    float T = layer.sample(s, in.position.xy / float2(ru.p2.y, ru.p2.z)).a;
    return float4(k0 * cov, k0 * light * (in.w / F) * T, 0.0f, 1.0f);
}

// Amber sleeve around the core: both faces of a tube, brightest on its centre line.  In a sample where the blurred core
// covers the pixel the sleeve does not show, so the sleeve's light is the mean over the other samples.
fragment float4 halo_fs(RingV in [[stage_in]], constant RenderU &ru [[buffer(1)]])
{
    int n = int(clamp(ru.ringp.x, 1.0f, 8.0f));
    float Fc = ru.ringp.y * in.w + 0.5f * in.l;
    float Rh = in.w + 0.5f * in.a;                  // the tube's half-width with the pixel's softness
    float g = 0.5f * in.l * 0.7745967f;             // three-point Gauss rule over the travel of one sample
    float sn = 0.0f, sh = 0.0f;
    for (int k = 0; k < n; ++k) {
        float u = in.d - (float(k) - 0.5f * float(n - 1)) * in.l;
        float A = ru.ring.w > 0.5f ? ribbon_cov(u, Fc, in.a) : 0.0f;
        float3 x = clamp(float3(u - g, u, u + g) / Rh, -1.0f, 1.0f);
        float3 P = pow(max(1.0f - x * x, float3(0.0f)), float3(1.4f));
        float Pk = (5.0f * P.x + 8.0f * P.y + 5.0f * P.z) * (1.0f / 18.0f);
        sn += 1.0f - A;
        sh += (1.0f - A) * Pk;
    }
    float h = (in.w / Rh) * sh / max(sn, 1e-3f);
    float fade = smoothstep(0.10f, 0.45f, length(in.rel));
    return float4(in.col.rgb * (h * fade), 0.0f);
}

// ------------------------------------------------------------------ stage
struct FsV { float4 position [[position]]; float2 uv; };

struct StageU {
    float4 camPos;      // xyz
    float4 right;       // xyz, w = tanHalfX
    float4 up;          // xyz, w = tanHalfY
    float4 fwd;         // xyz
    float4 vessel[12];  // xyz centre, w = floor glow candela
    float4 chanA[12];   // xy = channel midpoint, z = candela, w = colour code
    float4 chanB[12];   // xy = unit tangent of channel c, zw unused
    float4 order[3];    // vessel indices, far to near
    float4 params;      // x = ground z, y = glass lit gain, z = ground gain, w = glass on
};

static inline float3 pixel_ray(float2 uv, constant StageU &su)
{
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    return normalize(su.fwd.xyz + su.right.xyz * (ndc.x * su.right.w) + su.up.xyz * (ndc.y * su.up.w));
}

// one soft point light on the obsidian ground: Lambert plus a GGX lobe widened by the light's soft radius.
// Unreal's lights in this scene were given their colours in B, G, R order; the constants below are the colours it rendered.
static inline float3 ground_light(float3 p, float3 v, float3 lpos, float3 lcol, float cd, float softR, float specScale, float attR)
{
    float3 L = lpos - p;
    float d2 = dot(L, L);
    float d = sqrt(d2);
    float3 l = L / d;
    float nol = max(l.z, 0.0f);
    float win = clamp(1.0f - (d2 * d2) / (attR * attR * attR * attR), 0.0f, 1.0f);
    float E = cd / d2 * win * win * nol;
    float3 h = normalize(l + v);
    float noh = max(h.z, 0.0f), nov = max(v.z, 1e-4f), voh = max(dot(v, h), 0.0f);
    float a2 = 0.00332f;                                   // roughness 0.24
    float ss = clamp(softR / d, 0.0f, 1.0f);
    a2 = clamp(a2 + ss * ss / (voh * 3.6f + 0.4f), 0.0f, 1.0f);
    float dn = noh * noh * (a2 - 1.0f) + 1.0f;
    float D = a2 / (PI_F * dn * dn);
    float al = sqrt(a2);
    float vis = 0.5f / (nol * (nov * (1.0f - al) + al) + nov * (nol * (1.0f - al) + al) + 1e-5f);
    float fc = pow(1.0f - voh, 5.0f);
    float F = fc + (1.0f - fc) * 0.040f;
    const float3 base = float3(0.011f, 0.013f, 0.018f) * 0.95f;
    return lcol * E * (base * (1.0f / PI_F) + D * vis * F * specScale);
}

// obsidian ground under the twelve floor glows and the channel glows
fragment float4 ground_fs(FsV in [[stage_in]], constant StageU &su [[buffer(0)]])
{
    float3 dir = pixel_ray(in.uv, su);
    float3 o = su.camPos.xyz;
    float zg = su.params.x;
    if (dir.z >= -1e-5f || o.z <= zg) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    float t = (zg - o.z) / dir.z;
    float3 p = o + dir * t;
    float3 v = -dir;
    float3 acc = float3(0.0f);
    for (int j = 0; j < 12; ++j) {
        acc += ground_light(p, v, float3(su.vessel[j].xy, 0.15f), float3(0.503f, 0.617f, 0.752f), su.vessel[j].w, 2.4f, 0.52f, 18.0f);
        float ic = su.chanA[j].z;
        if (ic > 0.0f) {
            float code = su.chanA[j].w;
            float3 cc = code < 0.5f ? float3(0.565f, 0.659f, 0.716f)
                      : (code < 1.5f ? float3(0.122f, 0.445f, 0.871f) : float3(0.855f, 0.445f, 0.093f));
            acc += ground_light(p, v, float3(su.chanA[j].xy, 0.10f), cc, ic, 1.8f, 0.65f, 14.0f);
        }
    }
    return float4(acc * su.params.z, 1.0f);
}

static inline void glass_layer(float3 N, float3 V, float3 wp, float depth, float litGain, thread float3 &acc, thread float &T)
{
    float nov = max(dot(N, V), 0.0f);
    float om = 1.0f - nov;
    float om2 = om * om;
    float f4 = 0.01f + 0.99f * om2 * om2;
    float f5 = om2 * om2 * om;
    float nz = clamp(N.z, 0.0f, 1.0f);
    float3 em = f5 * float3(0.24f, 0.31f, 0.42f)
              + nz * nz * (0.02f + 0.98f * pow(om, 2.8f)) * float3(0.032f, 0.042f, 0.056f);
    float3 R = 2.0f * dot(N, V) * N - V;
    float3 sbd = normalize(float3(0.0f, 0.0f, 13.5f) - wp);
    float sb = pow(clamp(dot(R, sbd), 0.0f, 1.0f), 84.0f) * nz * clamp((wp.z * 100.0f - 10.0f) / 30.0f, 0.0f, 1.0f);
    em += sb * float3(0.76f, 0.82f, 0.90f);
    float fade = smoothstep(0.15f, 1.0f, depth);
    float op = clamp(mix(0.025f, 0.48f, f4) + 0.38f * sb, 0.0f, 1.0f) * fade;
    float3 lit = litGain * float3(0.92f, 0.96f, 1.0f) * float3(1.0f, 0.855f, 0.752f) * nz;
    float3 c = em * fade + lit;
    acc = c * op + acc * (1.0f - op);
    T *= 1.0f - op;
}

// blown-glass shells and channels: one screen quad per object, far to near; returns (colour, transmittance)
struct GlassV { float4 position [[position]]; float2 uv; uint j [[flat]]; uint kind [[flat]]; };

vertex GlassV glass_vs(uint vid [[vertex_id]], uint iid [[instance_id]], constant StageU &su [[buffer(0)]],
                       constant float4 &pick [[buffer(2)]])
{
    uint kind = iid / 12u;
    uint i = iid % 12u;
    uint j = uint(su.order[i >> 2][i & 3]);
    float3 centre = su.vessel[j].xyz;
    float rad = 1.62f;
    if (kind == 0u) { centre += float3(su.chanB[j].xy, 0.0f) * 2.174f; rad = 0.62f; }
    float3 rel = centre - su.camPos.xyz;
    float zv = dot(rel, su.fwd.xyz), xv = dot(rel, su.right.xyz), yv = dot(rel, su.up.xyz);
    float2 lo = float2(-1.0f), hi = float2(1.0f);
    if (zv > rad * 1.05f) {
        float2 cn = float2(xv / su.right.w, yv / su.up.w);
        float2 ext = float2(rad / su.right.w, rad / su.up.w) * 1.05f;
        float zn = zv - rad, zf = zv + rad;
        float2 a0 = (cn - ext) / zn, a1 = (cn - ext) / zf;
        float2 b0 = (cn + ext) / zn, b1 = (cn + ext) / zf;
        lo = max(min(a0, a1), float2(-1.0f));
        hi = min(max(b0, b1), float2(1.0f));
    } else if (zv < -rad) {
        lo = float2(2.0f); hi = float2(2.0f);
    }
    float bin = kind == 0u ? su.chanB[j].w : su.chanB[j].z;     // 1: Unreal draws this object before the lens
    if (bin != pick.x) { lo = float2(2.0f); hi = float2(2.0f); }
    float2 corner = float2((vid & 1u) ? hi.x : lo.x, (vid & 2u) ? hi.y : lo.y);
    GlassV o;
    o.position = float4(corner, 0.0f, 1.0f);
    o.uv = float2(corner.x * 0.5f + 0.5f, 0.5f - corner.y * 0.5f);
    o.j = j;
    o.kind = kind;
    return o;
}

// the glass of object (j, kind) along the ray through uv: light added (rgb) and what it lets through (a)
static inline float4 glass_eval(float2 uv, uint j, uint kind, constant StageU &su)
{
    float3 dir = pixel_ray(uv, su);
    float3 o = su.camPos.xyz;
    float3 V = -dir;
    float3 acc = float3(0.0f);
    float T = 1.0f;
    float lit = su.params.y;
    float3 c = su.vessel[j].xyz;
    float3 oc = o - c;
    if (kind == 1u) {
        const float3 ro = float3(1.60f, 1.60f, 0.96f);
        const float3 ri = float3(1.60f - 0.024f, 1.60f - 0.024f, 0.96f - 0.024f);
        {   // inner wall, far side
            float3 os = oc / ri, ds = dir / ri;
            float A = dot(ds, ds), B = dot(os, ds), C = dot(os, os) - 1.0f;
            float disc = B * B - A * C;
            if (disc > 0.0f) {
                float t = (-B + sqrt(disc)) / A;
                if (t > 0.0f) {
                    float3 p = o + dir * t;
                    float3 N = -normalize((p - c) / (ri * ri));
                    glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, acc, T);
                }
            }
        }
        {   // outer wall, near side
            float3 os = oc / ro, ds = dir / ro;
            float A = dot(ds, ds), B = dot(os, ds), C = dot(os, os) - 1.0f;
            float disc = B * B - A * C;
            if (disc > 0.0f && C > 0.0f) {
                float t = (-B - sqrt(disc)) / A;
                if (t > 0.0f) {
                    float3 p = o + dir * t;
                    float3 N = normalize((p - c) / (ro * ro));
                    glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, acc, T);
                }
            }
        }
    } else {
        // channel tube from vessel j toward its neighbour
        float2 tg = su.chanB[j].xy;
        float3 ax = float3(tg.x, tg.y, 0.0f);
        float da = dot(dir, ax), oa = dot(oc, ax);
        float3 dp = dir - ax * da, op = oc - ax * oa;
        float A = dot(dp, dp), B = dot(op, dp);
        if (A > 1e-9f) {
            float Ci = dot(op, op) - 0.123f * 0.123f;
            float di = B * B - A * Ci;
            if (di > 0.0f) {
                float t = (-B + sqrt(di)) / A;
                float sa = oa + da * t;
                if (t > 0.0f && sa > 1.588f && sa < 2.760f) {
                    float3 p = o + dir * t;
                    float3 N = -normalize(op + dp * t);
                    glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, acc, T);
                }
            }
            float Co = dot(op, op) - 0.138f * 0.138f;
            float dd = B * B - A * Co;
            if (dd > 0.0f && Co > 0.0f) {
                float t = (-B - sqrt(dd)) / A;
                float sa = oa + da * t;
                if (t > 0.0f && sa > 1.588f && sa < 2.760f) {
                    float3 p = o + dir * t;
                    float3 N = normalize(op + dp * t);
                    glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, acc, T);
                }
            }
        }
    }
    return float4(acc, T);
}

fragment float4 glass_fs(GlassV in [[stage_in]], constant StageU &su [[buffer(0)]])
{
    float4 g = glass_eval(in.uv, in.j, in.kind, su);
    if (g.a >= 1.0f) discard_fragment();
    return g;
}

// Glass in the layer before the lens: four rays through each of the layer's pixels (lay.xy = one layer pixel in uv).
fragment float4 glass_layer_fs(GlassV in [[stage_in]], constant StageU &su [[buffer(0)]], constant float4 &lay [[buffer(2)]])
{
    float4 g = glass_eval(in.uv + float2(0.125f, 0.375f) * lay.xy, in.j, in.kind, su)
             + glass_eval(in.uv + float2(-0.375f, 0.125f) * lay.xy, in.j, in.kind, su)
             + glass_eval(in.uv + float2(-0.125f, -0.375f) * lay.xy, in.j, in.kind, su)
             + glass_eval(in.uv + float2(0.375f, -0.125f) * lay.xy, in.j, in.kind, su);
    g *= 0.25f;
    if (g.a >= 1.0f) discard_fragment();
    return g;
}

fragment float4 blit_fs(FsV in [[stage_in]], texture2d<float> src [[texture(0)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return float4(src.sample(s, in.uv).rgb, 1.0f);
}

// Unreal's depth of field on the layer it draws before the lens: one disc gather, at the layer's own size.
// Unreal blurs the composited picture with a disc whose diameter c is the circle of confusion of the opaque depth
// behind the pixel, and it gathers at half size, which adds 1 px^2 of variance (1/4 from the half-size pixel, 3/4 from
// reading it back linearly).  A layer of 1/m the size, read back linearly, has already added (m^2 - 1) / 12 + u
// (u = 3/4 at m = 2, 11/4 at m = 4): the same 1 px^2 at m = 2, and 4 px^2 at m = 4, where the disc gives up the
// difference (dof.w = 16 x 3 = 48 in c^2).
// Taps are whole pixels of the layer with a soft edge one pixel wide; the radius Rk is set so that the kernel's
// variance equals the disc's (R^2 / 4), down to no blur at all.  Alpha is the layer's transmittance and is gathered too.
fragment float4 gather_fs(FsV in [[stage_in]], constant RenderU &ru [[buffer(1)]], texture2d<float> src [[texture(0)]])
{
    float2 s = float2(in.uv.x - 0.5f, 0.5f - in.uv.y) * float2(ru.p2.y, ru.p2.z);      // pixels from the centre, y up
    float c = ground_coc(s, ru);
    float R = sqrt(max(c * c - ru.dof.w, 0.0f)) / (2.0f * ru.dof.z);                    // the disc's radius in layer pixels
    float R2 = R * R;
    float Rk = R2 < 1.2f ? 0.5f + R2 / (4.0f * (2.0f - R2)) : sqrt(R2 - 0.412f);
    int n = clamp(int(ceil(Rk - 0.5f)), 0, 6);
    int2 p = int2(in.position.xy);
    int2 hi = int2(int(src.get_width()) - 1, int(src.get_height()) - 1);
    float4 acc = float4(0.0f);
    float wsum = 0.0f;
    for (int y = -n; y <= n; ++y) {
        for (int x = -n; x <= n; ++x) {
            float w = clamp(Rk + 0.5f - length(float2(float(x), float(y))), 0.0f, 1.0f);
            if (w > 0.0f) {
                acc += w * src.read(uint2(clamp(p + int2(x, y), int2(0), hi)));
                wsum += w;
            }
        }
    }
    return acc / wsum;
}

// ------------------------------------------------------------------ post

vertex FsV fs_vs(uint vid [[vertex_id]])
{
    float2 p = float2((vid << 1) & 2, vid & 2);
    FsV o;
    o.position = float4(p * 2.0f - 1.0f, 0.0f, 1.0f);
    o.uv = float2(p.x, 1.0f - p.y);
    return o;
}

static inline float3 bright_part(float3 c, constant RenderU &ru)
{
    float lum = dot(c, float3(0.2126f, 0.7152f, 0.0722f)) * ru.p0.y;
    float amt = ru.p1.y < 0.0f ? 1.0f : clamp((lum - ru.p1.y) * 0.5f, 0.0f, 1.0f);
    return c * amt;
}

// bloom source: the part of the exposed picture above the threshold, for each class of samples
fragment float4 bright_fs(FsV in [[stage_in]], texture2d<float> hdr [[texture(0)]], texture2d<float> cover [[texture(1)]],
                          constant RenderU &ru [[buffer(1)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float4 h = hdr.sample(s, in.uv);
    float2 cv = cover.sample(s, in.uv).rg;
    float w2 = clamp(cv.r, 0.0f, 1.0f), w = min(cv.g, w2);
    float3 c = (1.0f - w2) * bright_part(h.rgb, ru);
    if (w2 > 0.0f) c += w2 * bright_part(h.rgb + (h.a * w / w2) * ru.ring.rgb, ru);
    return float4(c, 1.0f);
}

fragment float4 down_fs(FsV in [[stage_in]], texture2d<float> src [[texture(0)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 px = 1.0f / float2(src.get_width(), src.get_height());
    float3 c = src.sample(s, in.uv).rgb * 4.0f;
    c += src.sample(s, in.uv + px * float2(-1.0f, -1.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(1.0f, -1.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(-1.0f, 1.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(1.0f, 1.0f)).rgb;
    return float4(c / 8.0f, 1.0f);
}

fragment float4 up_fs(FsV in [[stage_in]], texture2d<float> src [[texture(0)]], constant float4 &k [[buffer(2)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 px = 0.5f / float2(src.get_width(), src.get_height());
    float3 c = src.sample(s, in.uv + px * float2(-2.0f, 0.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(2.0f, 0.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(0.0f, -2.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(0.0f, 2.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(-1.0f, 1.0f)).rgb * 2.0f;
    c += src.sample(s, in.uv + px * float2(1.0f, 1.0f)).rgb * 2.0f;
    c += src.sample(s, in.uv + px * float2(-1.0f, -1.0f)).rgb * 2.0f;
    c += src.sample(s, in.uv + px * float2(1.0f, -1.0f)).rgb * 2.0f;
    return float4(c * (k.x / 12.0f), 1.0f);
}

// integer state step: add the per-shell increment to the meridional phase and the swirl increment to the swirl phase
kernel void advance(device uint *state [[buffer(0)]],
                    const device Particle *parts [[buffer(1)]],
                    const device uint *inc [[buffer(2)]],
                    uint tid [[thread_position_in_grid]])
{
    uint kind = parts[tid].meta & 3u;
    uint sidx = (parts[tid].meta >> 6) & 7u;
    if (kind == 2u) return;
    uint mi = (kind == 1u) ? inc[1] : inc[sidx];
    state[2u * tid] = addmod(state[2u * tid], mi);
    state[2u * tid + 1u] = addmod(state[2u * tid + 1u], inc[5]);
}

// Unreal's filmic tone curve (ACES fit) with its default toe, shoulder and clips; slope from the scene.
static inline float3 film_curve(float3 ap1, float slope)
{
    const float3x3 AP1_2_AP0 = float3x3(float3(0.6954522414f, 0.0447945634f, -0.0055258826f),
                                        float3(0.1406786965f, 0.8596711185f, 0.0040252103f),
                                        float3(0.1638690622f, 0.0955343182f, 1.0015006723f));
    const float3x3 AP0_2_AP1 = float3x3(float3(1.4514393161f, -0.0765537734f, 0.0083161484f),
                                        float3(-0.2365107469f, 1.1762296998f, -0.0060324498f),
                                        float3(-0.2149285693f, -0.0996759264f, 0.9977163014f));
    const float3 AP1_Y = float3(0.2722287168f, 0.6740817658f, 0.0536895174f);
    float3 ap0 = AP1_2_AP0 * ap1;
    // glow module
    float mn = min(ap0.r, min(ap0.g, ap0.b)), mx = max(ap0.r, max(ap0.g, ap0.b));
    float sat = (max(mx, 1e-10f) - max(mn, 1e-10f)) / max(mx, 1e-2f);
    float r = ap0.r, g = ap0.g, b = ap0.b;
    float chroma = sqrt(b * (b - g) + g * (g - r) + r * (r - b));
    float yc = (b + g + r + 1.75f * chroma) / 3.0f;
    float sx = (sat - 0.4f) / 0.2f;
    float sg = sx < 0.0f ? -1.0f : 1.0f;
    float tt = max(1.0f - fabs(0.5f * sx), 0.0f);
    float sig = (1.0f + sg * (1.0f - tt * tt)) * 0.5f;
    float glowGain = 0.05f * sig, glowMid = 0.08f;
    float glow = yc <= (2.0f / 3.0f) * glowMid ? glowGain : (yc >= 2.0f * glowMid ? 0.0f : glowGain * (glowMid / yc - 0.5f));
    ap0 *= 1.0f + glow;
    // red modifier
    float hue = (ap0.r == ap0.g && ap0.g == ap0.b) ? 0.0f
              : (180.0f / PI_F) * atan2(sqrt(3.0f) * (ap0.g - ap0.b), 2.0f * ap0.r - ap0.g - ap0.b);
    if (hue < 0.0f) hue += 360.0f;
    float ch = hue;
    if (ch < -180.0f) ch += 360.0f; else if (ch > 180.0f) ch -= 360.0f;
    float hw = smoothstep(0.0f, 1.0f, 1.0f - fabs(2.0f * ch / 135.0f));
    hw *= hw;
    ap0.r += hw * sat * (0.03f - ap0.r) * (1.0f - 0.82f);
    float3 wc = max(AP0_2_AP1 * ap0, float3(0.0f));
    wc = mix(float3(dot(wc, AP1_Y)), wc, 0.96f);

    const float toe = 0.55f, shoulder = 0.26f, blackClip = 0.0f, whiteClip = 0.04f;
    float toeScale = 1.0f + blackClip - toe;
    float shoulderScale = 1.0f + whiteClip - shoulder;
    const float inMatch = 0.18f, outMatch = 0.18f;
    float bt = (outMatch + blackClip) / toeScale - 1.0f;
    float toeMatch = log10(inMatch) - 0.5f * log((1.0f + bt) / (1.0f - bt)) * (toeScale / slope);
    float straightMatch = (1.0f - toe) / slope - toeMatch;
    float shoulderMatch = shoulder / slope - straightMatch;
    float3 lc = log10(max(wc, float3(1e-10f)));
    float3 straight = slope * (lc + straightMatch);
    float3 toeC = (-blackClip) + (2.0f * toeScale) / (1.0f + exp((-2.0f * slope / toeScale) * (lc - toeMatch)));
    float3 shC = (1.0f + whiteClip) - (2.0f * shoulderScale) / (1.0f + exp((2.0f * slope / shoulderScale) * (lc - shoulderMatch)));
    toeC = select(straight, toeC, lc < float3(toeMatch));
    shC = select(straight, shC, lc > float3(shoulderMatch));
    float3 t = clamp((lc - toeMatch) / (shoulderMatch - toeMatch), 0.0f, 1.0f);
    t = shoulderMatch < toeMatch ? 1.0f - t : t;
    t = (3.0f - 2.0f * t) * t * t;
    float3 tone = mix(toeC, shC, t);
    tone = mix(float3(dot(tone, AP1_Y)), tone, 0.93f);
    return max(tone, float3(0.0f));
}

static inline float hash12(float2 p)
{
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

// exposure, vignette, saturation and the film curve: scene-linear to display-linear
static inline float3 display_linear(float3 c, float vig2, constant RenderU &ru)
{
    const float3x3 sRGB_2_AP1 = float3x3(float3(0.61319f, 0.07021f, 0.02062f),
                                         float3(0.33951f, 0.91634f, 0.10957f),
                                         float3(0.04737f, 0.01345f, 0.86961f));
    const float3x3 AP1_2_sRGB = float3x3(float3(1.70505f, -0.13026f, -0.02400f),
                                         float3(-0.62179f, 1.14080f, -0.12897f),
                                         float3(-0.08326f, -0.01055f, 1.15297f));
    const float3 AP1_Y = float3(0.2722287168f, 0.6740817658f, 0.0536895174f);
    float3 ap1 = sRGB_2_AP1 * (c * (ru.p0.y * vig2));
    ap1 = max(mix(float3(dot(ap1, AP1_Y)), ap1, ru.p1.z), float3(0.0f));
    return clamp(AP1_2_sRGB * film_curve(ap1, ru.p2.x), 0.0f, 1.0f);
}

// vignette as Unreal computes it: the position is scaled so that a corner is at radius sqrt(2) for any aspect ratio,
// the intensity scales the position, and the mask is cos^4 of the angle
static inline float vignette2(float2 uv, constant RenderU &ru)
{
    float asp = ru.p2.z / ru.p2.y;
    float2 q = (uv - 0.5f) * float2(1.0f, asp) * (2.0f * 1.41421356f / sqrt(1.0f + asp * asp)) * ru.p1.w;
    float vig = 1.0f / (1.0f + dot(q, q));
    return vig * vig;
}

static inline float4 display_encode(float3 lin, float2 fragPos, constant RenderU &ru)
{
    float3 lo = lin * 12.92f;
    float3 hi = 1.055f * pow(lin, float3(1.0f / 2.4f)) - 0.055f;
    float3 srgb = select(hi, lo, lin <= float3(0.0031308f));
    float gr = (hash12(fragPos + ru.p2.w * 97.0f) - 0.5f) * ru.p2.w;
    return float4(clamp(srgb + gr, 0.0f, 1.0f), 1.0f);
}

// The tone pass, first draw, every pixel: the picture without the core ring through the film curve.
fragment float4 tone_fs(FsV in [[stage_in]], texture2d<float> hdr [[texture(0)]], texture2d<float> bloom [[texture(1)]],
                        constant RenderU &ru [[buffer(1)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float3 c = hdr.sample(s, in.uv).rgb + bloom.sample(s, in.uv).rgb * ru.p1.x;
    return display_encode(display_linear(c, vignette2(in.uv, ru), ru), in.position.xy, ru);
}

// The tone pass, second draw, the pixels of the core ring only (the same quads that wrote the cover target).
// The scene target holds the picture without the ring in rgb and the transmittance T over the ring in alpha; the cover
// target holds the fraction w2 of the pixel's samples the blurred core covers and the core's own coverage w.
// picture = w2 * curve(ring samples) + (1 - w2) * curve(the other samples), as Unreal's average of curved samples gives.
fragment float4 ring_tone_fs(RingV in [[stage_in]], texture2d<float> hdr [[texture(0)]], texture2d<float> bloom [[texture(1)]],
                             texture2d<float> cover [[texture(2)]], constant RenderU &ru [[buffer(1)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 uv = in.position.xy / float2(ru.p2.y, ru.p2.z);
    float2 cv = cover.sample(s, uv).rg;
    float w2 = clamp(cv.r, 0.0f, 1.0f), w = min(cv.g, w2);
    if (w2 <= 0.0f) discard_fragment();
    float4 h = hdr.sample(s, uv);
    float3 c = h.rgb + bloom.sample(s, uv).rgb * ru.p1.x;
    float vig2 = vignette2(uv, ru);
    float3 lin;
    if (ru.ring.w > 0.5f) {
        lin = w2 * display_linear(c + (h.a * w / w2) * ru.ring.rgb, vig2, ru) + (1.0f - w2) * display_linear(c, vig2, ru);
    } else {                    // --resolve 0: the ring's light joins the mean before the curve, as a camera integrates it
        lin = display_linear(c + (h.a * w) * ru.ring.rgb, vig2, ru);
    }
    return display_encode(lin, in.position.xy, ru);
}
)METAL";

// ------------------------------------------------------------------ drsp1: universal scene protocol
// One 80-byte primitive per record (src/drsp1/drsp1.h, proofs/lean/drsp1_spec.lean).  Interior state: one point of
// Z_M x Z_M per primitive; one frame adds (dp, dl) modulo M.  Boundary: every vertex reads its primitive's lattice
// point at the frame through the closed-form jump (one shift-add multiply, one modular add on 32-bit words) and
// evaluates the primitive analytically; nothing about the scene is compiled into this source.
static const char *kDrsp1Body = R"METAL(
#include <metal_stdlib>
using namespace metal;

#define TWO_PI 6.283185307179586f
#define PI_F 3.141592653589793f
constant uint MMOD = 1474560000u;

struct Prim {
    packed_float3 pos; float radius;
    packed_float3 a; float intensity;
    packed_float3 b; float opacity;
    packed_float3 col; uint tag;
    uint p0; uint l0; uint dp; uint dl;
};

struct D1U {
    float4 camPos;      // xyz
    float4 right;       // xyz, w = 1 / tanHalfX
    float4 up;          // xyz, w = 1 / tanHalfY
    float4 fwd;         // xyz, w = pixels per world unit at unit depth
    float4 aPos, aRight, aUp, aFwd;     // camera at shutter open
    float4 bPos, bRight, bUp, bFwd;     // camera at shutter close
    float4 size;        // x = W, y = H, z = near, w = far
    float4 lens;        // x = circle of confusion at infinity (px), y = focus distance, z = pixel sigma (px), w = kernel cap (px)
    float4 emit;        // x = emission gain, y = halo scale, z = halo gain, w = scintillation depth
    float4 ext;         // x = extinction gain, y = 1 / depth scale, z = depth sigma floor, w = 0 without absorbers, 1 emission pass over the moments, 2 the extinction pass
    float4 arc;         // x = arc turns, y = arc floor, z = arc pulse width, w = shutter fraction
    float4 tone;        // x = exposure, y = film slope, z = saturation, w = vignette
    float4 post;        // x = bloom intensity, y = bloom threshold, z = 0 for the aces film curve, else the agx contrast power, w = dither amplitude
    float4 bg;          // rgb = background radiance, w = radius scale
    uint frame;         // frame index modulo M
    uint trailStride;   // frames between two trail samples
    uint trailSamples;  // samples of one phase_ribbon
    uint arcSamples;    // samples of one filament_arc
};

// ---- lattice maps on 32-bit words (gpu_addmod, gpu_mulmod of the lean spec)
static inline uint d1_addmod(uint a, uint b) { uint s = a + b; return s >= MMOD ? s - MMOD : s; }
static inline uint d1_negmod(uint d) { return d == 0u ? 0u : MMOD - d; }
static inline uint d1_mulmod(uint f, uint d)
{
    uint acc = 0u, base = d;
    for (; f != 0u; f >>= 1) {
        if ((f & 1u) != 0u) acc = d1_addmod(acc, base);
        base = d1_addmod(base, base);
    }
    return acc;
}
// lattice word as a signed angle in (-pi, pi]
static inline float d1_angle(uint P)
{
    int s = P >= (MMOD >> 1) ? int(P) - int(MMOD) : int(P);
    return float(s) * (TWO_PI / 1474560000.0f);
}

kernel void d1_advance(device uint *state [[buffer(0)]],
                       const device Prim *prims [[buffer(1)]],
                       constant uint &reverse [[buffer(2)]],
                       uint tid [[thread_position_in_grid]])
{
    uint ip = prims[tid].dp, il = prims[tid].dl;
    if (reverse != 0u) { ip = d1_negmod(ip); il = d1_negmod(il); }
    state[2u * tid] = d1_addmod(state[2u * tid], ip);
    state[2u * tid + 1u] = d1_addmod(state[2u * tid + 1u], il);
}

// the direct O(1) jump of every primitive to one frame
kernel void d1_compose(device uint *state [[buffer(0)]],
                       const device Prim *prims [[buffer(1)]],
                       constant uint &frame [[buffer(2)]],
                       uint tid [[thread_position_in_grid]])
{
    state[2u * tid] = d1_addmod(prims[tid].p0, d1_mulmod(frame, prims[tid].dp));
    state[2u * tid + 1u] = d1_addmod(prims[tid].l0, d1_mulmod(frame, prims[tid].dl));
}

// ---- boundary evaluation
static inline float2 d1_screen(float3 pw, float4 camPos, float4 right, float4 up, float4 fwd, float2 halfSize, float nearZ)
{
    float3 r = pw - camPos.xyz;
    float z = max(dot(r, fwd.xyz), nearZ);
    return float2(dot(r, right.xyz) * right.w, dot(r, up.xyz) * up.w) / z * halfSize;
}

// orbit of a point_splat or analytic_orb: centre and velocity per frame
static inline void d1_orbit(Prim p, uint P, thread float3 &c, thread float3 &vel)
{
    float th = d1_angle(P);
    float ct = cos(th), st = sin(th);
    float3 a = float3(p.a), b = float3(p.b);
    c = float3(p.pos) + a * ct + b * st;
    vel = (b * ct - a * st) * d1_angle(p.dp);
}

// one sample of a phase_ribbon: the harmonic torus curve at the lattice point (P, L), and its direction of travel
static inline void d1_ribbon(Prim p, uint P, uint L, thread float3 &c, thread float3 &tang)
{
    float th = d1_angle(P), la = d1_angle(L);
    float ct = cos(th), st = sin(th), cl = cos(la), sl = sin(la);
    float3 a = float3(p.a), b = float3(p.b);
    float rho = float((p.tag >> 8) & 255u) * (1.0f / 255.0f);
    float3 e = a * ct + b * st;
    float3 de = b * ct - a * st;
    float3 nx = cross(a, b);
    float nl = length(nx);
    float3 n = nl > 1e-20f ? nx / nl : float3(0.0f);
    float tube = rho * sqrt(length(a) * length(b));
    c = float3(p.pos) + (1.0f + rho * cl) * e + (tube * sl) * n;
    tang = d1_angle(p.dp) * (1.0f + rho * cl) * de + d1_angle(p.dl) * ((tube * cl) * n - (rho * sl) * e);
}

// one sample of a filament_arc at u in [0, 1]: a mirror-symmetric cubic from the anchor to the end node, leaving
// the anchor along the tangent, with a helical ripple whose phase is the secondary lattice angle
static inline void d1_arc(Prim p, float u, float la, float turns, thread float3 &c, thread float3 &tang)
{
    float3 A = float3(p.pos), B = float3(p.b), T = float3(p.a);
    float3 chord = B - A;
    float cl = length(chord);
    float3 ch = cl > 1e-20f ? chord / cl : float3(0.0f, 0.0f, 1.0f);
    float3 T2 = 2.0f * dot(T, ch) * ch - T;
    float3 P1 = A + T * (1.0f / 3.0f), P2 = B - T2 * (1.0f / 3.0f);
    float v = 1.0f - u;
    c = v * v * v * A + 3.0f * v * v * u * P1 + 3.0f * v * u * u * P2 + u * u * u * B;
    tang = 3.0f * (v * v * (P1 - A) + 2.0f * v * u * (P2 - P1) + u * u * (B - P2));
    float rho = float((p.tag >> 8) & 255u) * (1.0f / 255.0f);
    if (rho > 0.0f && turns != 0.0f) {
        float tl = length(tang);
        float3 t = tl > 1e-20f ? tang / tl : ch;
        float3 side = cross(ch, T);
        float sl = length(side);
        float3 ref = sl > 1e-12f ? side / sl : (fabs(ch.z) < 0.9f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f));
        float3 n1 = cross(t, ref);
        n1 = n1 / (length(n1) + 1e-20f);
        float3 n2 = cross(t, n1);
        float amp = rho * 0.08f * cl;
        float env = sin(PI_F * u), ph = TWO_PI * turns * u + la;
        float3 spin = n1 * cos(ph) + n2 * sin(ph);
        c += (amp * env) * spin;
        tang += amp * (PI_F * cos(PI_F * u)) * spin + (amp * env * TWO_PI * turns) * (n2 * cos(ph) - n1 * sin(ph));
    }
}

// fraction of light that survives the absorbers in front of depth z along the pixel through s (pixels from the
// centre): the extinction pass leaves, per pixel, the total optical depth and its first two depth moments
static inline float d1_transmit(float2 s, float z, constant D1U &u, texture2d<float> mom)
{
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    if (u.ext.w < 0.5f || u.ext.w > 1.5f) return 1.0f;
    float2 uv = float2(0.5f + s.x / u.size.x, 0.5f - s.y / u.size.y);
    float4 m = mom.sample(smp, uv, level(0.0f));
    if (m.x < 1e-5f) return 1.0f;
    float mu = m.y / m.x;
    float var = max(m.z / m.x - mu * mu, u.ext.z * u.ext.z);
    float t = (z * u.ext.y - mu) / sqrt(var);
    return exp(-m.x / (1.0f + exp(-1.702f * t)));
}

static inline float d1_optical_depth(float opacity) { return -log(max(1.0f - opacity, 1e-4f)); }

// ---- point_splat and analytic_orb: one camera-facing quad per primitive
struct PointV {
    float4 position [[position]];
    float2 q;                          // splat: offset in sigmas along and across the motion; orb: offset in orb radii
    float3 col [[flat]];               // emission at the profile's unit value
    float4 par [[flat]];               // splat: x = core weight, y = halo weight, z = 1 / halo scale^2; orb: x = shell ratio, y = glow, z = edge softness; w = kind
    float2 dep [[flat]];               // x = optical depth at the profile's unit value, y = normalized depth
};

vertex PointV d1_point_vs(uint vid [[vertex_id]], uint iid [[instance_id]],
                          const device Prim *prims [[buffer(0)]],
                          constant D1U &u [[buffer(1)]],
                          texture2d<float> mom [[texture(0)]])
{
    Prim p = prims[iid];
    PointV o;
    o.position = float4(0.0f, 0.0f, -1.0f, 1.0f);
    o.q = float2(0.0f);
    o.col = float3(0.0f);
    o.par = float4(0.0f);
    o.dep = float2(0.0f);
    // each pass draws the primitives that act in it: absorbers in the extinction pass, emitters in the emission pass
    bool absorbing = u.ext.w > 1.5f;
    if (p.radius <= 0.0f || (absorbing ? p.opacity <= 0.0f : p.intensity <= 0.0f)) return o;
    uint kind = p.tag & 255u;
    float shape = float((p.tag >> 8) & 255u) * (1.0f / 255.0f);
    uint P = d1_addmod(p.p0, d1_mulmod(u.frame, p.dp));
    uint L = d1_addmod(p.l0, d1_mulmod(u.frame, p.dl));
    float3 c, vel;
    d1_orbit(p, P, c, vel);
    float3 rel = c - u.camPos.xyz;
    float z = dot(rel, u.fwd.xyz);
    if (z <= u.size.z) return o;
    float2 hs = u.size.xy * 0.5f;
    float pxPerUnit = u.fwd.w / z;
    float2 s0 = float2(dot(rel, u.right.xyz) * u.right.w, dot(rel, u.up.xyz) * u.up.w) / z * hs;
    // open shutter: screen travel of the centre between shutter open and close, object and camera together
    float h = 0.5f * u.arc.w;
    float2 mv = d1_screen(c + vel * h, u.bPos, u.bRight, u.bUp, u.bFwd, hs, u.size.z)
              - d1_screen(c - vel * h, u.aPos, u.aRight, u.aUp, u.aFwd, hs, u.size.z);
    float ml = length(mv);
    float2 along = ml > 1e-4f ? mv / ml : float2(1.0f, 0.0f);
    float2 across = float2(-along.y, along.x);
    float coc = u.lens.x * fabs(z - u.lens.y) / z;
    float blur2 = u.lens.z * u.lens.z + coc * coc * (1.0f / 16.0f);
    float cap = u.lens.w;
    float scint = 1.0f - u.emit.w * 0.5f * (1.0f - cos(d1_angle(L)));
    float gain = p.intensity * u.emit.x * scint * d1_transmit(s0, z, u, mom);
    float tau = u.ext.x * d1_optical_depth(p.opacity);
    float rpx = p.radius * u.bg.w * pxPerUnit;
    float2 corner = float2((vid & 1u) ? 1.0f : -1.0f, (vid & 2u) ? 1.0f : -1.0f);
    float2 ex;      // quad half extent in pixels along and across the motion
    if (kind == 3u) {
        // analytic_orb: the line integral through a ball (or a shell) of emitting gas, softened by the pixel and the lens
        float b2 = blur2 + ml * ml * (1.0f / 24.0f);
        float re = min(sqrt(rpx * rpx + 2.0f * b2), cap);
        float keep = (rpx * rpx) / (re * re);
        o.q = corner * 1.75f;
        ex = float2(re * 1.75f);
        along = float2(1.0f, 0.0f);
        across = float2(0.0f, 1.0f);
        o.par = float4(min(shape, 0.94f), 0.22f, clamp(sqrt(b2) / re, 0.02f, 0.5f), 3.0f);
        o.col = float3(p.col) * (gain * keep);
        o.dep = float2(tau * keep, z * u.ext.y);
    } else {
        // point_splat: a gaussian core of sigma radius / 2 convolved with the pixel, the lens and the shutter, plus a halo
        float sc = 0.5f * rpx;
        float sig = min(sqrt(sc * sc + blur2), cap);
        float sal = min(sqrt(sc * sc + blur2 + ml * ml * (1.0f / 12.0f)), 2.0f * cap);
        float keep = (sc * sc) / (sig * sal);
        float hw = clamp(shape * u.emit.z, 0.0f, 0.95f);
        float hsc = max(u.emit.y, 1.0f);
        float reach = hw > 0.0f ? 3.0f * hsc : 3.3f;
        o.q = corner * reach;
        ex = float2(sal, sig) * reach;
        o.par = float4(1.0f - hw, hw / (hsc * hsc), 1.0f / (hsc * hsc), 0.0f);
        o.col = float3(p.col) * (gain * keep);
        o.dep = float2(tau * keep, z * u.ext.y);
    }
    float2 s = s0 + along * (corner.x * ex.x) + across * (corner.y * ex.y);
    o.position = float4(s / hs, 0.5f, 1.0f);
    return o;
}

static inline float d1_point_profile(PointV in)
{
    float r2 = dot(in.q, in.q);
    if (in.par.w > 2.5f) {
        float s = in.par.x;
        float solid = sqrt(max(1.0f - r2, 0.0f));
        float hollow = s > 0.0f ? s * sqrt(max(1.0f - r2 / (s * s), 0.0f)) : 0.0f;
        // a full ball is denser toward its centre (the chord times a core-weighted density); a shell is the chord alone
        float body = s > 0.0f ? (solid - hollow) / (1.0f - s) : solid * solid * solid;
        float edge = 1.0f - smoothstep(1.0f - in.par.z, 1.0f + in.par.z, sqrt(r2));
        return body * mix(1.0f, edge, 0.35f) + in.par.y * exp(-2.2f * r2);
    }
    return in.par.x * exp(-0.5f * r2) + in.par.y * exp(-0.5f * r2 * in.par.z);
}

fragment float4 d1_point_fs(PointV in [[stage_in]])
{
    return float4(in.col * d1_point_profile(in), 0.0f);
}

// extinction pass: optical depth and its first two depth moments, added per pixel
fragment float4 d1_point_ext_fs(PointV in [[stage_in]])
{
    float t = in.dep.x * d1_point_profile(in);
    return float4(t, t * in.dep.y, t * in.dep.y * in.dep.y, 0.0f);
}

// ---- phase_ribbon and filament_arc: one camera-facing strip per primitive
// Across the strip the picture is the box of the physical half-width convolved with one kernel whose variance is
// the pixel, the lens and the open shutter (camera travel across the strip, L^2 / 12).  The kernel integrates to
// one, so a strip thinner than a pixel keeps its light.
struct CurveV {
    float4 position [[position]];
    float3 col;
    float2 dep;                                  // x = optical depth, y = normalized depth
    float d [[center_no_perspective]];
    float w [[center_no_perspective]];
    float a [[center_no_perspective]];
};

vertex CurveV d1_curve_vs(uint vid [[vertex_id]], uint iid [[instance_id]],
                          const device Prim *prims [[buffer(0)]],
                          constant D1U &u [[buffer(1)]],
                          texture2d<float> mom [[texture(0)]])
{
    Prim p = prims[iid];
    CurveV o;
    o.position = float4(0.0f, 0.0f, -1.0f, 1.0f);
    o.col = float3(0.0f);
    o.dep = float2(0.0f);
    o.d = 0.0f; o.w = 0.0f; o.a = 1.0f;
    bool absorbing = u.ext.w > 1.5f;
    if (p.radius <= 0.0f || (absorbing ? p.opacity <= 0.0f : p.intensity <= 0.0f)) return o;
    uint kind = p.tag & 255u;
    uint k = vid >> 1;
    float sgn = (vid & 1u) ? 1.0f : -1.0f;
    float3 c, tang;
    float half_w, lum;
    if (kind == 1u) {
        // the trail is the same primitive at earlier frames: sample k sits (n - 1 - k) strides back on the lattice
        uint n = max(u.trailSamples, 2u);
        k = min(k, n - 1u);
        uint back = ((n - 1u - k) * u.trailStride) % MMOD;
        uint fk = u.frame >= back ? u.frame - back : u.frame + (MMOD - back);
        uint P = d1_addmod(p.p0, d1_mulmod(fk, p.dp));
        uint L = d1_addmod(p.l0, d1_mulmod(fk, p.dl));
        d1_ribbon(p, P, L, c, tang);
        float sf = float(k) / float(n - 1u);
        half_w = p.radius * (0.22f + 0.78f * pow(sf, 1.25f));
        lum = 0.03f + 0.97f * pow(sf, 1.85f);
    } else {
        uint n = max(u.arcSamples, 2u);
        k = min(k, n - 1u);
        float uu = float(k) / float(n - 1u);
        uint P = d1_addmod(p.p0, d1_mulmod(u.frame, p.dp));
        uint L = d1_addmod(p.l0, d1_mulmod(u.frame, p.dl));
        d1_arc(p, uu, d1_angle(L), u.arc.x, c, tang);
        // a pulse of light travels the arc at the primary lattice phase
        float du = uu - float(P) * (1.0f / 1474560000.0f);
        du = du - floor(du + 0.5f);
        float pulse = exp(-(du * du) / max(u.arc.z * u.arc.z, 1e-6f));
        lum = u.arc.y + (1.0f - u.arc.y) * pulse;
        half_w = p.radius * (0.30f + 0.70f * sin(PI_F * uu));
    }
    float tl = length(tang);
    half_w *= u.bg.w;
    if (tl <= 1e-20f || half_w <= 0.0f) return o;
    float3 relc = c - u.camPos.xyz;
    float zv = dot(relc, u.fwd.xyz);
    float3 sd = cross(tang / tl, -relc);
    float sl = length(sd);
    if (sl <= 1e-12f) return o;
    float3 dir = sd / sl;
    float zc = max(fabs(zv), u.size.z);
    float pxPerUnit = u.fwd.w / zc;
    float wpx = half_w * pxPerUnit;
    float2 hs = u.size.xy * 0.5f;
    float2 s0 = d1_screen(c, u.camPos, u.right, u.up, u.fwd, hs, u.size.z);
    float2 s1 = d1_screen(c + dir * (4.0f / pxPerUnit), u.camPos, u.right, u.up, u.fwd, hs, u.size.z);
    float2 nrm = s1 - s0;
    float nl = length(nrm);
    nrm = nl > 1e-5f ? nrm / nl : float2(0.0f);
    float2 mv = d1_screen(c, u.bPos, u.bRight, u.bUp, u.bFwd, hs, u.size.z) - d1_screen(c, u.aPos, u.aRight, u.aUp, u.aFwd, hs, u.size.z);
    float lperp = dot(mv, nrm);
    float coc = u.lens.x * fabs(zc - u.lens.y) / zc;
    float sig2 = u.lens.z * u.lens.z + coc * coc * (1.0f / 16.0f) + lperp * lperp * (1.0f / 12.0f);
    float ka = min(sqrt(5.0f * sig2), u.lens.w);
    float we = wpx + ka;
    float3 rel = relc + dir * (sgn * we / pxPerUnit);
    float xv = dot(rel, u.right.xyz), yv = dot(rel, u.up.xyz), z2 = dot(rel, u.fwd.xyz);
    float nz = u.size.z, fz = u.size.w;
    o.position = float4(xv * u.right.w, yv * u.up.w, (z2 - nz) * fz / (fz - nz), z2);
    float fade = smoothstep(nz, 4.0f * nz, zv);
    o.col = float3(p.col) * (p.intensity * u.emit.x * lum * fade * d1_transmit(s0, zc, u, mom));
    o.dep = float2(u.ext.x * d1_optical_depth(p.opacity) * fade, zc * u.ext.y);
    o.d = sgn * we;
    o.w = wpx;
    o.a = ka;
    return o;
}

static inline float d1_curve_cov(CurveV in)
{
    return smoothstep(-in.a, in.a, in.d + in.w) - smoothstep(-in.a, in.a, in.d - in.w);
}

fragment float4 d1_curve_fs(CurveV in [[stage_in]])
{
    return float4(in.col * d1_curve_cov(in), 0.0f);
}

fragment float4 d1_curve_ext_fs(CurveV in [[stage_in]])
{
    float t = in.dep.x * d1_curve_cov(in);
    return float4(t, t * in.dep.y, t * in.dep.y * in.dep.y, 0.0f);
}

// ---- boundary read-out for the points mode: the head sample of every primitive with its lattice point
struct BoundaryPoint { packed_float3 pos; uint p; packed_float3 tang; uint l; };

kernel void d1_boundary(const device Prim *prims [[buffer(0)]],
                        constant D1U &u [[buffer(1)]],
                        device BoundaryPoint *out [[buffer(2)]],
                        uint tid [[thread_position_in_grid]])
{
    Prim p = prims[tid];
    uint kind = p.tag & 255u;
    uint P = d1_addmod(p.p0, d1_mulmod(u.frame, p.dp));
    uint L = d1_addmod(p.l0, d1_mulmod(u.frame, p.dl));
    float3 c, t;
    if (kind == 1u) d1_ribbon(p, P, L, c, t);
    else if (kind == 2u) d1_arc(p, 0.5f, d1_angle(L), u.arc.x, c, t);
    else d1_orbit(p, P, c, t);
    BoundaryPoint q;
    q.pos = packed_float3(c);
    q.p = P;
    q.tang = packed_float3(t);
    q.l = L;
    out[tid] = q;
}

// ---- post: multi-scale bloom, film curve, display encoding
struct FsV { float4 position [[position]]; float2 uv; };

vertex FsV d1_fs_vs(uint vid [[vertex_id]])
{
    float2 p = float2((vid << 1) & 2, vid & 2);
    FsV o;
    o.position = float4(p * 2.0f - 1.0f, 0.0f, 1.0f);
    o.uv = float2(p.x, 1.0f - p.y);
    return o;
}

static inline float3 d1_finite(float3 c) { return clamp(c, float3(0.0f), float3(60000.0f)); }

// bloom source at half size: the 2 x 2 box of the accumulation buffer, above the threshold
fragment float4 d1_bright_fs(FsV in [[stage_in]], texture2d<float> hdr [[texture(0)]], constant D1U &u [[buffer(1)]])
{
    uint2 hi = uint2(hdr.get_width() - 1, hdr.get_height() - 1);
    uint2 p = uint2(in.position.xy) * 2u;
    float3 c = d1_finite(hdr.read(min(p, hi)).rgb) + d1_finite(hdr.read(min(p + uint2(1u, 0u), hi)).rgb)
             + d1_finite(hdr.read(min(p + uint2(0u, 1u), hi)).rgb) + d1_finite(hdr.read(min(p + uint2(1u, 1u), hi)).rgb);
    c *= 0.25f;
    if (u.post.y >= 0.0f) {
        float lum = dot(c, float3(0.2126f, 0.7152f, 0.0722f)) * u.tone.x;
        c *= clamp((lum - u.post.y) * 0.5f, 0.0f, 1.0f);
    }
    return float4(c, 1.0f);
}

fragment float4 d1_down_fs(FsV in [[stage_in]], texture2d<float> src [[texture(0)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 px = 1.0f / float2(src.get_width(), src.get_height());
    float3 c = src.sample(s, in.uv).rgb * 4.0f;
    c += src.sample(s, in.uv + px * float2(-1.0f, -1.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(1.0f, -1.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(-1.0f, 1.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(1.0f, 1.0f)).rgb;
    return float4(c / 8.0f, 1.0f);
}

fragment float4 d1_up_fs(FsV in [[stage_in]], texture2d<float> src [[texture(0)]], constant float4 &k [[buffer(2)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 px = 0.5f / float2(src.get_width(), src.get_height());
    float3 c = src.sample(s, in.uv + px * float2(-2.0f, 0.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(2.0f, 0.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(0.0f, -2.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(0.0f, 2.0f)).rgb;
    c += src.sample(s, in.uv + px * float2(-1.0f, 1.0f)).rgb * 2.0f;
    c += src.sample(s, in.uv + px * float2(1.0f, 1.0f)).rgb * 2.0f;
    c += src.sample(s, in.uv + px * float2(-1.0f, -1.0f)).rgb * 2.0f;
    c += src.sample(s, in.uv + px * float2(1.0f, -1.0f)).rgb * 2.0f;
    return float4(c * (k.x / 12.0f), 1.0f);
}

// the filmic tone curve of the legacy pipeline (aces fit with toe 0.55, shoulder 0.26), slope from the scene
static inline float3 d1_film_curve(float3 ap1, float slope)
{
    const float3x3 AP1_2_AP0 = float3x3(float3(0.6954522414f, 0.0447945634f, -0.0055258826f),
                                        float3(0.1406786965f, 0.8596711185f, 0.0040252103f),
                                        float3(0.1638690622f, 0.0955343182f, 1.0015006723f));
    const float3x3 AP0_2_AP1 = float3x3(float3(1.4514393161f, -0.0765537734f, 0.0083161484f),
                                        float3(-0.2365107469f, 1.1762296998f, -0.0060324498f),
                                        float3(-0.2149285693f, -0.0996759264f, 0.9977163014f));
    const float3 AP1_Y = float3(0.2722287168f, 0.6740817658f, 0.0536895174f);
    float3 ap0 = AP1_2_AP0 * ap1;
    float mn = min(ap0.r, min(ap0.g, ap0.b)), mx = max(ap0.r, max(ap0.g, ap0.b));
    float sat = (max(mx, 1e-10f) - max(mn, 1e-10f)) / max(mx, 1e-2f);
    float r = ap0.r, g = ap0.g, b = ap0.b;
    float chroma = sqrt(max(b * (b - g) + g * (g - r) + r * (r - b), 0.0f));
    float yc = (b + g + r + 1.75f * chroma) / 3.0f;
    float sx = (sat - 0.4f) / 0.2f;
    float sg = sx < 0.0f ? -1.0f : 1.0f;
    float tt = max(1.0f - fabs(0.5f * sx), 0.0f);
    float sig = (1.0f + sg * (1.0f - tt * tt)) * 0.5f;
    float glowGain = 0.05f * sig, glowMid = 0.08f;
    float glow = yc <= (2.0f / 3.0f) * glowMid ? glowGain : (yc >= 2.0f * glowMid ? 0.0f : glowGain * (glowMid / yc - 0.5f));
    ap0 *= 1.0f + glow;
    float hue = (ap0.r == ap0.g && ap0.g == ap0.b) ? 0.0f
              : (180.0f / PI_F) * atan2(sqrt(3.0f) * (ap0.g - ap0.b), 2.0f * ap0.r - ap0.g - ap0.b);
    if (hue < 0.0f) hue += 360.0f;
    float ch = hue;
    if (ch > 180.0f) ch -= 360.0f;
    float hw = smoothstep(0.0f, 1.0f, 1.0f - fabs(2.0f * ch / 135.0f));
    hw *= hw;
    ap0.r += hw * sat * (0.03f - ap0.r) * (1.0f - 0.82f);
    float3 wc = max(AP0_2_AP1 * ap0, float3(0.0f));
    wc = mix(float3(dot(wc, AP1_Y)), wc, 0.96f);

    const float toe = 0.55f, shoulder = 0.26f, blackClip = 0.0f, whiteClip = 0.04f;
    float toeScale = 1.0f + blackClip - toe;
    float shoulderScale = 1.0f + whiteClip - shoulder;
    const float inMatch = 0.18f, outMatch = 0.18f;
    float bt = (outMatch + blackClip) / toeScale - 1.0f;
    float toeMatch = log10(inMatch) - 0.5f * log((1.0f + bt) / (1.0f - bt)) * (toeScale / slope);
    float straightMatch = (1.0f - toe) / slope - toeMatch;
    float shoulderMatch = shoulder / slope - straightMatch;
    float3 lc = log10(max(wc, float3(1e-10f)));
    float3 straight = slope * (lc + straightMatch);
    float3 toeC = (-blackClip) + (2.0f * toeScale) / (1.0f + exp((-2.0f * slope / toeScale) * (lc - toeMatch)));
    float3 shC = (1.0f + whiteClip) - (2.0f * shoulderScale) / (1.0f + exp((2.0f * slope / shoulderScale) * (lc - shoulderMatch)));
    toeC = select(straight, toeC, lc < float3(toeMatch));
    shC = select(straight, shC, lc > float3(shoulderMatch));
    float3 t = clamp((lc - toeMatch) / (shoulderMatch - toeMatch), 0.0f, 1.0f);
    t = shoulderMatch < toeMatch ? 1.0f - t : t;
    t = (3.0f - 2.0f * t) * t * t;
    float3 tone = mix(toeC, shC, t);
    tone = mix(float3(dot(tone, AP1_Y)), tone, 0.93f);
    return max(tone, float3(0.0f));
}

// agx: log2 encoding over 16.5 stops inside the agx primaries, a sigmoid, the look (contrast power and saturation
// on the encoded value), and the outset back to display linear
static inline float3 d1_agx(float3 c, float power, float sat)
{
    const float3x3 inset = float3x3(float3(0.842479062253094f, 0.0423282422610123f, 0.0423756549057051f),
                                    float3(0.0784335999999992f, 0.878468636469772f, 0.0784336f),
                                    float3(0.0792237451477643f, 0.0791661274605434f, 0.879142973793104f));
    const float3x3 outset = float3x3(float3(1.19687900512017f, -0.0528968517574562f, -0.0529716355144438f),
                                     float3(-0.0980208811401368f, 1.15190312990417f, -0.0980434501171241f),
                                     float3(-0.0990297440797205f, -0.0989611768448433f, 1.15107367264116f));
    const float minEv = -12.47393f, maxEv = 4.026069f;
    float3 v = inset * max(c, float3(0.0f));
    v = clamp(log2(max(v, float3(1e-10f))), minEv, maxEv);
    v = (v - minEv) / (maxEv - minEv);
    float3 v2 = v * v, v4 = v2 * v2;
    v = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v + 0.4298f * v2 + 0.1191f * v - 0.00232f;
    v = pow(max(v, float3(0.0f)), float3(power));
    float l = dot(v, float3(0.2126f, 0.7152f, 0.0722f));
    v = l + sat * (v - l);
    v = outset * v;
    return pow(clamp(v, float3(0.0f), float3(1.0f)), float3(2.2f));
}

static inline float d1_hash12(float2 p)
{
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

fragment float4 d1_tone_fs(FsV in [[stage_in]], texture2d<float> hdr [[texture(0)]], texture2d<float> bloom [[texture(1)]],
                           texture2d<float> mom [[texture(2)]], constant D1U &u [[buffer(1)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    uint2 hi = uint2(hdr.get_width() - 1, hdr.get_height() - 1);
    float3 c = d1_finite(hdr.read(min(uint2(in.position.xy), hi)).rgb) + bloom.sample(s, in.uv).rgb * u.post.x;
    float3 bg = u.bg.rgb;
    if (u.ext.w > 0.5f) bg *= exp(-mom.sample(s, in.uv).x);
    c += bg;
    // vignette: cos^4 of the angle to a corner at radius sqrt(2) for any aspect ratio
    float asp = u.size.y / u.size.x;
    float2 q = (in.uv - 0.5f) * float2(1.0f, asp) * (2.0f * 1.41421356f / sqrt(1.0f + asp * asp)) * u.tone.w;
    float vig = 1.0f / (1.0f + dot(q, q));
    c *= u.tone.x * vig * vig;
    float3 lin;
    if (u.post.z > 0.0f) {
        lin = d1_agx(c, u.post.z, u.tone.z);
    } else {
        const float3x3 sRGB_2_AP1 = float3x3(float3(0.61319f, 0.07021f, 0.02062f),
                                             float3(0.33951f, 0.91634f, 0.10957f),
                                             float3(0.04737f, 0.01345f, 0.86961f));
        const float3x3 AP1_2_sRGB = float3x3(float3(1.70505f, -0.13026f, -0.02400f),
                                             float3(-0.62179f, 1.14080f, -0.12897f),
                                             float3(-0.08326f, -0.01055f, 1.15297f));
        const float3 AP1_Y = float3(0.2722287168f, 0.6740817658f, 0.0536895174f);
        float3 ap1 = sRGB_2_AP1 * c;
        ap1 = max(mix(float3(dot(ap1, AP1_Y)), ap1, u.tone.z), float3(0.0f));
        lin = clamp(AP1_2_sRGB * d1_film_curve(ap1, u.tone.y), 0.0f, 1.0f);
    }
    float3 lo = lin * 12.92f;
    float3 hi3 = 1.055f * pow(lin, float3(1.0f / 2.4f)) - 0.055f;
    float3 srgb = select(hi3, lo, lin <= float3(0.0031308f));
    float dither = (d1_hash12(in.position.xy) - 0.5f) * u.post.w;
    return float4(clamp(srgb + dither, 0.0f, 1.0f), 1.0f);
}
)METAL";

// ------------------------------------------------------------------ host helpers
static double now_s() {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

static std::vector<uint8_t> read_file(const std::string &path) {
    std::vector<uint8_t> d;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    d.resize(n);
    if (n && fread(d.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path.c_str()); exit(2); }
    fclose(f);
    return d;
}

static std::string sha256_hex(const void *p, size_t n) {
    unsigned char h[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(p, (CC_LONG)n, h);
    char s[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) snprintf(s + 2 * i, 3, "%02x", h[i]);
    return std::string(s);
}

struct Consts {
    double normN, jmax, g1, tintK, twinA, twinC, rRing;
    double shellA[5], phi[12], hue[7], ok[36];
    int nTotal, nFlow, nTw, nCh, nDet;
    int nTurns[5];
};

static Consts load_consts(const std::string &dir) {
    Consts c{};
    NSData *d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir + "/consts.json").c_str()]];
    if (!d) { fprintf(stderr, "no consts.json in %s\n", dir.c_str()); exit(2); }
    NSDictionary *j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
    c.normN = [j[@"a17_norm_N"] doubleValue];
    c.jmax = [j[@"a17_j_max_flux"] doubleValue];
    c.g1 = [j[@"a17_g1"] doubleValue];
    c.tintK = [j[@"tint_k"] doubleValue];
    c.twinA = [j[@"twin_a"] doubleValue];
    c.twinC = [j[@"twin_c"] doubleValue];
    c.rRing = [j[@"r_ring"] doubleValue];
    c.nTotal = [j[@"n_total"] intValue]; c.nFlow = [j[@"n_flow"] intValue]; c.nTw = [j[@"n_twins"] intValue];
    c.nCh = [j[@"n_channels"] intValue]; c.nDet = [j[@"n_detail"] intValue];
    for (int i = 0; i < 5; ++i) { c.shellA[i] = [j[@"shell_a"][i] doubleValue]; c.nTurns[i] = [j[@"shell_n_turns"][i] intValue]; }
    for (int i = 0; i < 12; ++i) c.phi[i] = [j[@"phi_table"][i] doubleValue];
    for (int i = 0; i < 7; ++i) c.hue[i] = [j[@"harmonic_hue_rad"][i] doubleValue];
    NSArray *names = @[@"oklab_m1", @"oklab_m2", @"oklab_m1_inv", @"oklab_m2_inv"];
    for (int m = 0; m < 4; ++m)
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) c.ok[m * 9 + r * 3 + k] = [j[names[m]][r][k] doubleValue];
    if ([j[@"lattice_modulus"] unsignedIntValue] != MMOD) { fprintf(stderr, "lattice modulus mismatch\n"); exit(2); }
    return c;
}

static inline double smooth01(double e0, double e1, double x) {
    double t = (x - e0) / (e1 - e0);
    t = std::max(0.0, std::min(1.0, t));
    return t * t * (3.0 - 2.0 * t);
}

static inline int posmod(long long a, int m) { long long r = a % m; return (int)(r < 0 ? r + m : r); }

// sin and cos of 2 pi * h * (u - t_r) / 22500 from exact integer time
static inline double sin_h(int h, long long u) { return sin(2.0 * M_PI * posmod((long long)h * (u - TR_UNITS), UNITS) / (double)UNITS); }
static inline double cos_h(int h, long long u) { return cos(2.0 * M_PI * posmod((long long)h * (u - TR_UNITS), UNITS) / (double)UNITS); }

struct RingModes {
    double cosjm[12][7], dcos[12][7], wm[7];
    int h[7];
    double normN, jmax, g1;
    void init(const Consts &c) {
        normN = c.normN; jmax = c.jmax; g1 = c.g1;
        for (int m = 0; m < 7; ++m) { h[m] = 2 * m + 1; wm[m] = 1.0 / ((double)h[m] * h[m]); }
        for (int j = 0; j < 12; ++j)
            for (int m = 0; m < 7; ++m) cosjm[j][m] = cos(2.0 * M_PI * (double)((j - 10) * m) / 12.0);
        for (int j = 0; j < 12; ++j)
            for (int m = 0; m < 7; ++m) dcos[j][m] = cosjm[j][m] - cosjm[(j + 1) % 12][m];
    }
    void q(long long u, double *out) const {
        double sm[7];
        for (int m = 0; m < 7; ++m) sm[m] = wm[m] * sin_h(h[m], u);
        for (int j = 0; j < 12; ++j) { double s = 0; for (int m = 0; m < 7; ++m) s += cosjm[j][m] * sm[m]; out[j] = s / normN; }
    }
    void flux(long long u, double *out) const {
        double qv[12]; q(u, qv);
        for (int j = 0; j < 12; ++j) out[j] = g1 * (qv[j] - qv[(j + 1) % 12]);
    }
    void flux_integral(long long u, double *out) const {
        const double w0 = 2.0 * M_PI / 30.0;
        double cm[7];
        for (int m = 0; m < 7; ++m) cm[m] = (wm[m] / (h[m] * w0)) * cos_h(h[m], u);
        for (int j = 0; j < 12; ++j) { double s = 0; for (int m = 0; m < 7; ++m) s += dcos[j][m] * cm[m]; out[j] = -(g1 / normN) * s; }
    }
};

struct Camera { double frame, t, pos[3], fwd[3], right[3], up[3], lens, fbw, fbh, fstop, focus, heroDist; };

// fill the per-frame tables that the kernel reads
static float gCapPx = -1.0f;     // --cap PX forces one ribbon cap for every frame; negative keeps Unreal's schedule
static void fill_frame(const Consts &c, const RingModes &rm, const Camera &cam, int frame, float *U, uint32_t *T) {
    long long u = (long long)UNITS_PER_FRAME * frame;
    // integer phase steps for the 11 trail samples
    for (int k = 0; k < K; ++k) {
        long long uk = u - (long long)UNITS_PER_TRAIL_STEP * (10 - k);
        int tk = posmod(uk, UNITS);
        for (int s = 0; s < 5; ++s) T[T_MSTEP + s * 11 + k] = (uint32_t)(((long long)c.nTurns[s] * tk) % UNITS) << MSHIFT;
        T[T_LSTEP + k] = (uint32_t)((6LL * tk) % UNITS) << MSHIFT;
        double qv[12]; rm.q(uk, qv);
        for (int j = 0; j < 12; ++j) {
            U[U_BSWIRL + j * 11 + k] = (float)(0.15 * qv[j]);
            U[U_BBRIGHT + j * 11 + k] = (float)(1.0 + 0.16 * qv[j]);
        }
        double sf = (double)k / 10.0;
        U[U_RADT + k] = (float)(0.18 + 0.82 * pow(sf, 1.25) * (1.0 - 0.16 * pow(sf, 6.0)));
        U[U_LUMT + k] = (float)(0.04 + 0.96 * pow(sf, 1.85));
        U[U_CHRADT + k] = (float)(0.20 + 0.80 * pow(sf, 1.25));
        U[U_CHLUMT + k] = (float)(0.08 + 0.92 * sf * sf);
        long long uc = u - (long long)UNITS_PER_CH_STEP * (10 - k);
        double fl[12], fi[12]; rm.flux(uc, fl); rm.flux_integral(uc, fi);
        for (int j = 0; j < 12; ++j) {
            U[U_CHFN + j * 11 + k] = (float)(fl[j] / std::max(rm.jmax, 1e-12));
            U[U_CHDISP + j * 11 + k] = (float)((1.85 / std::max(rm.jmax, 1e-12)) * fi[j]);
        }
    }
    for (int j = 0; j < 12; ++j)
        for (int m = 0; m < 7; ++m) U[U_STAB + j * 7 + m] = (float)fabs(rm.cosjm[j][m] * sin_h(rm.h[m], u));
    double cx[12], cy[12];
    for (int j = 0; j < 12; ++j) {
        double cn = cos(c.phi[j]), sn = sin(c.phi[j]);
        cx[j] = c.rRing * cn; cy[j] = c.rRing * sn;
        U[U_CN + j] = (float)cn; U[U_SN + j] = (float)sn;
        double vx = cam.pos[0] - cx[j], vy = cam.pos[1] - cy[j];
        double d = sqrt(vx * vx + vy * vy);
        U[U_CAMDIRX + j] = (float)(vx / (d + 1e-12));
        U[U_CAMDIRY + j] = (float)(vy / (d + 1e-12));
        U[U_SLABEXT + j] = (float)smooth01(0.8, 2.5, d);
    }
    double lcc = 0;
    for (int j = 0; j < 12; ++j) {
        int j1 = (j + 1) % 12;
        double dx = cx[j1] - cx[j], dy = cy[j1] - cy[j];
        double l = sqrt(dx * dx + dy * dy);
        if (j == 0) lcc = l;
        U[U_CHTX + j] = (float)(dx / l); U[U_CHTY + j] = (float)(dy / l);
    }
    for (int s = 0; s < 5; ++s) U[U_SHELLA + s] = (float)c.shellA[s];
    for (int m = 0; m < 7; ++m) U[U_HUE + m] = (float)c.hue[m];
    for (int i = 0; i < 36; ++i) U[U_OK + i] = (float)c.ok[i];
    float *S = U + U_SCAL;
    double loop2 = 2.0 * (2.0 * M_PI * (double)posmod(u, UNITS) / (double)UNITS);
    S[S_LOOP2] = (float)fmod(loop2, 2.0 * M_PI);
    double dw = smooth01(1.80, 1.00, cam.heroDist);
    S[S_DETAILW] = (float)dw;
    S[S_GIN] = (float)dw;
    S[S_RRING] = (float)c.rRing;
    S[S_TINTK] = (float)c.tintK;
    double tsec = (double)frame / 30.0;
    double dt = fmod(fmod(tsec - 4.4 + 7.5, 15.0) + 15.0, 15.0) - 7.5;
    S[S_GLINT] = (float)(1.0 + 0.25 * exp(-0.5 * (dt / 0.35) * (dt / 0.35)));
    S[S_CAPPX] = gCapPx >= 0.0f ? gCapPx : ((frame >= 857 && frame <= 1755) ? 5.0f : 0.0f);   // the cap Unreal rendered each frame with
    S[S_TWINA] = (float)c.twinA;
    S[S_TWINSC] = (float)sqrt(c.twinC);
    S[S_CAMX] = (float)cam.pos[0]; S[S_CAMY] = (float)cam.pos[1]; S[S_CAMZ] = (float)cam.pos[2];
    S[S_HEROCX] = (float)cx[10]; S[S_HEROCY] = (float)cy[10];
    double sstart = 1.60 + 0.03, send = lcc - (1.60 + 0.03);
    S[S_CHSSTART] = (float)sstart;
    S[S_CHLSPAN] = (float)(send - sstart);
}

static bool write_png(const std::string &path, const uint8_t *bgra, int w, int h) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate((void *)bgra, w, h, 8, (size_t)w * 4, cs,
                                             kCGImageAlphaNoneSkipFirst | kCGBitmapByteOrder32Little);
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path.c_str(), path.size(), false);
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, NULL);
    bool ok = false;
    if (dst) { CGImageDestinationAddImage(dst, img, NULL); ok = CGImageDestinationFinalize(dst); CFRelease(dst); }
    CFRelease(url); CGImageRelease(img); CGContextRelease(ctx); CGColorSpaceRelease(cs);
    return ok;
}

struct StageU {
    simd_float4 camPos, right, up, fwd;
    simd_float4 vessel[12];
    simd_float4 chanA[12];
    simd_float4 chanB[12];
    simd_float4 order[3];
    simd_float4 params;
};

struct Args {
    std::string mode, state = "state", cut = "landscape", out = "out", movie, codec = "hevc", receipt;
    int width = 3840, height = 2160;
    std::vector<int> frames;
    int repeat = 1, bitrateMbps = 80, digest = 1, stage = 1, png = 1;
    float exposure = 0.9013f, gain = 1.72f, bloom = 0.06f, bloomThr = 2.6f, sat = 0.84f, vignette = 0.28f, slope = 0.82f, grain = 0.0f;
    float glassLit = 0.0f, groundGain = 1.0f;     // glassLit: extra diffuse light on the glass; Unreal shows none
    float shutter = 0.45f, soft = 0.58f, lensOn = 1.0f, kernelCap = 96.0f, resolve = 1.0f, shutterSamples = 4.0f;   // lensOn: Unreal's lens rule
    float lensScale = 1.0f, lensQuarter = 11.0f;    // for tests: a factor on the circle of confusion; least circle of confusion (px) for the 1/4 layer
    float lensKernel = 1.0f;                        // for tests: a factor on what the layer's pixel adds to the pixel kernel
    float lensRound = 1.0f;                         // for tests: the variance (px^2) Unreal's own half-size gather is taken to add
    float bloomW[9] = {0.0f, 0.0f, 0.3465f, 0.069f, 0.069f, 0.1176f, 0.0f, 0.066f, 0.127f};
    // drsp1: the options given on the command line take the place of the pack's sealed look
    std::set<std::string> given;
    std::string tonemap = "aces";
    float halo = 1.0f, haloScale = 4.5f, extinction = 1.0f, scint = 0.0f, splatScale = 1.0f, contrast = 1.0f;
    int accum = 32, bgra = 0;
};

static const int RING_SEG = 400;                 // segments per core ring
static const int RING_TRAILS = RING_SEG / 10;    // 11-point trails per ring
static const double R_CORE = 1.60 / 1.4142135623730951;
static const double CORE_TUBE = 0.0044, SLEEVE_TUBE = 0.0155;    // tube radii of the core ring and its sleeve, m

// camera-facing ribbons for the twelve core rings (filament or halo sleeve)
static void fill_rings(const Consts &c, const Camera &cam, TrailPoint *out, double halfWidth, const float col[3]) {
    for (int j = 0; j < NV; ++j) {
        double cx = c.rRing * cos(c.phi[j]), cy = c.rRing * sin(c.phi[j]);
        for (int m = 0; m < RING_TRAILS; ++m) {
            for (int k = 0; k < K; ++k) {
                double sAng = 2.0 * M_PI * (double)((m * 10 + k) % RING_SEG) / RING_SEG;
                double px = cx + R_CORE * cos(sAng), py = cy + R_CORE * sin(sAng), pz = 0.0;
                double tx = -sin(sAng), ty = cos(sAng), tz = 0.0;
                double vx = cam.pos[0] - px, vy = cam.pos[1] - py, vz = cam.pos[2] - pz;
                double sx = ty * vz - tz * vy, sy = tz * vx - tx * vz, sz = tx * vy - ty * vx;
                double sl = sqrt(sx * sx + sy * sy + sz * sz) + 1e-12;
                TrailPoint &q = out[(j * RING_TRAILS + m) * K + k];
                q.pos[0] = (float)px; q.pos[1] = (float)py; q.pos[2] = (float)pz;
                q.opac = 1.0f;
                q.side[0] = (float)(sx / sl * halfWidth); q.side[1] = (float)(sy / sl * halfWidth); q.side[2] = (float)(sz / sl * halfWidth);
                q.col[0] = col[0]; q.col[1] = col[1]; q.col[2] = col[2];
            }
        }
    }
}

static void fill_stage(const Consts &c, const RingModes &rm, const Camera &cam, int frame, const Args &a, StageU *su) {
    long long u = (long long)UNITS_PER_FRAME * frame;
    double thx = (cam.fbw * 0.5) / cam.lens, thy = (cam.fbh * 0.5) / cam.lens;
    su->camPos = simd_make_float4((float)cam.pos[0], (float)cam.pos[1], (float)cam.pos[2], 0);
    su->right = simd_make_float4((float)cam.right[0], (float)cam.right[1], (float)cam.right[2], (float)thx);
    su->up = simd_make_float4((float)cam.up[0], (float)cam.up[1], (float)cam.up[2], (float)thy);
    su->fwd = simd_make_float4((float)cam.fwd[0], (float)cam.fwd[1], (float)cam.fwd[2], 0);
    double qv[12], fl[12]; rm.q(u, qv); rm.flux(u, fl);
    double tsec = (double)frame / 30.0;
    double dt = fmod(fmod(tsec - 4.4 + 7.5, 15.0) + 15.0, 15.0) - 7.5;
    double glint = 1.0 + 0.25 * exp(-0.5 * (dt / 0.35) * (dt / 0.35));
    double cx[12], cy[12], dist[12];
    for (int j = 0; j < 12; ++j) {
        cx[j] = c.rRing * cos(c.phi[j]); cy[j] = c.rRing * sin(c.phi[j]);
        su->vessel[j] = simd_make_float4((float)cx[j], (float)cy[j], 0.0f, (float)(26.0 * (1.0 + 0.16 * qv[j])));
        double dx = cam.pos[0] - cx[j], dy = cam.pos[1] - cy[j], dz = cam.pos[2];
        dist[j] = sqrt(dx * dx + dy * dy + dz * dz);
    }
    for (int j = 0; j < 12; ++j) {
        int j1 = (j + 1) % 12;
        double jn = fl[j] / std::max(rm.jmax, 1e-12), jm = fabs(jn);
        double inten = 0.0, code = 0.0;
        if (jm > 0.10 || glint > 1.02) {
            inten = (2.0 + 24.0 * pow(jm, 1.35)) * glint;
            code = jm <= 0.10 ? 0.0 : (jn >= 0 ? 1.0 : 2.0);
        }
        su->chanA[j] = simd_make_float4((float)(0.5 * (cx[j] + cx[j1])), (float)(0.5 * (cy[j] + cy[j1])), (float)inten, (float)code);
        double dx = cx[j1] - cx[j], dy = cy[j1] - cy[j], l = sqrt(dx * dx + dy * dy);
        su->chanB[j] = simd_make_float4((float)(dx / l), (float)(dy / l), 0, 0);
    }
    int idx[12];
    for (int j = 0; j < 12; ++j) idx[j] = j;
    std::sort(idx, idx + 12, [&](int x, int y) { return dist[x] > dist[y]; });
    for (int i = 0; i < 12; ++i) su->order[i >> 2][i & 3] = (float)idx[i];
    su->params = simd_make_float4(-1.30f, a.glassLit, a.groundGain, 1.0f);
}


// ------------------------------------------------------------------ drsp1 host
struct D1Prim { float pos[3], radius, a[3], intensity, b[3], opacity, col[3]; uint32_t tag, p0, l0, dp, dl; };
static_assert(sizeof(D1Prim) == DRSP1_RECORD_BYTES, "drsp1 primitive is 80 bytes");

struct D1U {
    simd_float4 camPos, right, up, fwd;
    simd_float4 aPos, aRight, aUp, aFwd, bPos, bRight, bUp, bFwd;
    simd_float4 size, lens, emit, ext, arc, tone, post, bg;
    uint32_t frame, trailStride, trailSamples, arcSamples;
};
static_assert(sizeof(D1U) == 336, "drsp1 uniform block is 336 bytes");

struct D1BoundaryPoint { float pos[3]; uint32_t p; float tang[3]; uint32_t l; };

struct D1Look {
    double exposure = 1.0, slope = 0.88, saturation = 1.0, vignette = 0.22, bloom = 0.10, bloomThr = -1.0;
    double pixelSigma = 0.5, kernelCap = 96.0, haloScale = 4.5, haloGain = 1.0, extinction = 1.0, scint = 0.0;
    double arcTurns = 3.0, arcFloor = 0.35, arcPulse = 0.07, shutter = 0.25, lens = 1.0, agxContrast = 1.0;
    double bg[3] = {0.0, 0.0, 0.0};
    int agx = 0;
    std::vector<std::pair<double, double>> lobes;
};

struct D1Pack {
    std::vector<uint8_t> consts, stream, seal, cam;
    drsp1_header_t hdr{};
    uint64_t n = 0, first[4] = {0, 0, 0, 0};
    const D1Prim *prims = nullptr;
    const Camera *cams = nullptr;
    int nCam = 0, trailStride = 1;
    double clipNear = 0.02, clipFar = 400.0;
    D1Look look;
    bool sealPresent = false, anyOpacity = false;
    int sealStatus = DRSP1_STATE_MISMATCH;
    double sealMs = 0.0;
    std::string sealSha, streamSha;
};

static bool file_exists(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (f) fclose(f);
    return f != nullptr;
}

// scene protocol named by consts.json; a pack without the key is the legacy loop
static std::string scene_protocol(const std::string &dir) {
    NSData *d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir + "/consts.json").c_str()]];
    if (!d) { fprintf(stderr, "no consts.json in %s\n", dir.c_str()); exit(2); }
    id j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
    if (![j isKindOfClass:[NSDictionary class]]) { fprintf(stderr, "consts.json is not an object\n"); exit(2); }
    id p = ((NSDictionary *)j)[@"protocol"];
    if (!p) return "aquarius-legacy";
    return [p isKindOfClass:[NSString class]] ? std::string([(NSString *)p UTF8String]) : std::string("nonconforming");
}

static int d1_refuse(const char *status, const char *reason) {
    printf("{\"protocol\": \"drsp1\", \"status\": \"%s\", \"reason\": \"%s\"}\n", status, reason);
    fprintf(stderr, "drsp1 pack refused (%s): %s\n", status, reason);
    return 3;
}

// 224-byte imp-9 seal of (consts.json, drsp1_primitives.bin): the c11 kernel's carrier terms add in any order, so
// the ranges run across the cores
static int d1_seal_status(const std::vector<uint8_t> &consts, const std::vector<uint8_t> &stream,
                          const std::vector<uint8_t> &seal, bool present, uint8_t expected[DRSP1_SEAL_BYTES]) {
    drsp1_span_t parts[2] = {{consts.data(), consts.size()}, {stream.data(), stream.size()}};
    drsp1_seal_keys_t keys;
    drsp1_seal_keys(drsp1_default_seal_key, DRSP1_SEAL_DOMAIN, &keys);
    uint64_t nbytes = drsp1_seal_payload_bytes(parts, 2), count = drsp1_seal_carrier_count(nbytes);
    const size_t chunks = 96;
    std::vector<uint64_t> lo(chunks, 0), hi(chunks, 0);
    uint64_t *plo = lo.data(), *phi = hi.data();
    const drsp1_span_t *pp = parts;
    const drsp1_seal_keys_t *pk = &keys;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        uint64_t s[2] = {0, 0};
        drsp1_seal_terms(pk, pp, 2, count * i / chunks, count * (i + 1) / chunks, s);
        plo[i] = s[0];
        phi[i] = s[1];
    });
    uint64_t sum[2] = {0, 0};
    for (size_t i = 0; i < chunks; ++i) { sum[0] += lo[i]; sum[1] += hi[i]; }
    drsp1_seal_finish(&keys, 1, nbytes, sum, expected);
    return drsp1_seal_compare_224(present ? seal.data() : nullptr, present ? seal.size() : 0, expected);
}

static double d1_num(NSDictionary *j, NSString *key, double dflt) {
    id v = j[key];
    return [v isKindOfClass:[NSNumber class]] ? [v doubleValue] : dflt;
}

// loads and admits a drsp1 pack: stream validation, then the seal; zero is returned only for a verified pack
static int d1_load(const std::string &dir, const std::string &cut, D1Pack &pk) {
    pk.consts = read_file(dir + "/consts.json");
    std::string sp = dir + "/drsp1_primitives.bin";
    if (!file_exists(sp)) return d1_refuse("state_mismatch", "drsp1_primitives.bin is absent");
    pk.stream = read_file(sp);
    uint64_t at = 0;
    int vrc = drsp1_pack_validate(pk.stream.data(), pk.stream.size(), &pk.hdr, &at);
    if (vrc != DRSP1_CONFORMING) return d1_refuse("nonconforming_peer", drsp1_reason(vrc));
    pk.n = pk.hdr.count;
    uint64_t run = 0;
    for (int k = 0; k < 4; ++k) { pk.first[k] = run; run += pk.hdr.kind_count[k]; }
    pk.prims = (const D1Prim *)(pk.stream.data() + DRSP1_HEADER_BYTES);
    pk.sealPresent = file_exists(dir + "/seal224.bin");
    if (pk.sealPresent) pk.seal = read_file(dir + "/seal224.bin");
    uint8_t expected[DRSP1_SEAL_BYTES];
    double t0 = now_s();
    pk.sealStatus = d1_seal_status(pk.consts, pk.stream, pk.seal, pk.sealPresent, expected);
    pk.sealMs = (now_s() - t0) * 1e3;
    if (pk.sealStatus != DRSP1_VERIFIED)
        return d1_refuse(drsp1_status_name(pk.sealStatus), "224-byte imp-9 scene seal");
    pk.sealSha = sha256_hex(pk.seal.data(), pk.seal.size());
    pk.streamSha = sha256_hex(pk.stream.data(), pk.stream.size());
    for (uint64_t i = 0; i < pk.n && !pk.anyOpacity; ++i) pk.anyOpacity = pk.prims[i].opacity > 0.0f;

    NSData *d = [NSData dataWithBytes:pk.consts.data() length:pk.consts.size()];
    NSDictionary *j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
    if (![j isKindOfClass:[NSDictionary class]]) return d1_refuse("nonconforming_peer", "consts.json");
    if ((uint32_t)d1_num(j, @"lattice_modulus", 0) != DRSP1_LATTICE_MODULUS) return d1_refuse("nonconforming_peer", "lattice modulus in consts.json");
    if ((uint64_t)d1_num(j, @"n_primitives", -1) != pk.n) return d1_refuse("state_mismatch", "n_primitives differs from the stream header");
    pk.trailStride = std::max(1, (int)d1_num(j, @"trail_stride", 1));
    NSArray *clip = j[@"clip"];
    if ([clip isKindOfClass:[NSArray class]] && clip.count == 2) { pk.clipNear = [clip[0] doubleValue]; pk.clipFar = [clip[1] doubleValue]; }
    NSDictionary *lk = j[@"look"];
    if ([lk isKindOfClass:[NSDictionary class]]) {
        D1Look &l = pk.look;
        l.exposure = d1_num(lk, @"exposure", l.exposure); l.slope = d1_num(lk, @"slope", l.slope);
        l.saturation = d1_num(lk, @"saturation", l.saturation); l.vignette = d1_num(lk, @"vignette", l.vignette);
        l.bloom = d1_num(lk, @"bloom", l.bloom); l.bloomThr = d1_num(lk, @"bloom_threshold", l.bloomThr);
        l.pixelSigma = d1_num(lk, @"pixel_sigma", l.pixelSigma); l.kernelCap = d1_num(lk, @"kernel_cap", l.kernelCap);
        l.haloScale = d1_num(lk, @"halo_scale", l.haloScale); l.haloGain = d1_num(lk, @"halo_gain", l.haloGain);
        l.extinction = d1_num(lk, @"extinction", l.extinction); l.scint = d1_num(lk, @"scintillation", l.scint);
        l.arcTurns = d1_num(lk, @"arc_turns", l.arcTurns); l.arcFloor = d1_num(lk, @"arc_floor", l.arcFloor);
        l.shutter = d1_num(lk, @"shutter", l.shutter); l.lens = d1_num(lk, @"lens", l.lens);
        l.arcPulse = d1_num(lk, @"arc_pulse", l.arcPulse); l.agxContrast = d1_num(lk, @"agx_contrast", l.agxContrast);
        id tm = lk[@"tonemap"];
        l.agx = [tm isKindOfClass:[NSString class]] && [(NSString *)tm isEqualToString:@"agx"];
        NSArray *bg = lk[@"background"];
        if ([bg isKindOfClass:[NSArray class]] && bg.count == 3) for (int i = 0; i < 3; ++i) l.bg[i] = [bg[i] doubleValue];
        NSArray *lobes = lk[@"bloom_lobes"];
        if ([lobes isKindOfClass:[NSArray class]])
            for (NSArray *lb in lobes)
                if ([lb isKindOfClass:[NSArray class]] && lb.count == 2) l.lobes.push_back({[lb[0] doubleValue], [lb[1] doubleValue]});
    }
    if (pk.look.lobes.empty()) pk.look.lobes = {{0.002, 0.34}, {0.006, 0.26}, {0.018, 0.20}, {0.055, 0.13}, {0.16, 0.07}};
    std::string cp = dir + "/camera_" + cut + ".bin";
    if (!file_exists(cp)) return d1_refuse("state_mismatch", "camera track of the requested cut is absent");
    pk.cam = read_file(cp);
    pk.cams = (const Camera *)pk.cam.data();
    pk.nCam = (int)(pk.cam.size() / sizeof(Camera));
    if (pk.nCam < 1) return d1_refuse("nonconforming_peer", "camera track holds zero records");
    return 0;
}

// look of the frame: the sealed look of the pack, with every flag given on the command line taking its place
static D1Look d1_look(const D1Pack &pk, const Args &a) {
    D1Look l = pk.look;
    auto has = [&](const char *k) { return a.given.count(k) != 0; };
    if (has("--exposure")) l.exposure = a.exposure;
    if (has("--slope")) l.slope = a.slope;
    if (has("--sat")) l.saturation = a.sat;
    if (has("--vignette")) l.vignette = a.vignette;
    if (has("--bloom")) l.bloom = a.bloom;
    if (has("--bloom-thr")) l.bloomThr = a.bloomThr;
    if (has("--soft")) l.pixelSigma = a.soft;
    if (has("--kernel-cap")) l.kernelCap = a.kernelCap;
    if (has("--shutter")) l.shutter = a.shutter;
    if (has("--lens")) l.lens = a.lensOn;
    if (has("--halo")) l.haloGain = a.halo;
    if (has("--halo-scale")) l.haloScale = a.haloScale;
    if (has("--extinction")) l.extinction = a.extinction;
    if (has("--scintillation")) l.scint = a.scint;
    if (has("--tonemap")) l.agx = a.tonemap == "agx";
    if (has("--contrast")) l.agxContrast = a.contrast;
    return l;
}

// one uniform block: the camera of frame f (and its shutter neighbours) at a target of W x H pixels
static void d1_fill(const D1Pack &pk, const D1Look &l, const Args &a, int f, int W, int H, float extMode, D1U *u) {
    auto camAt = [&](int i) -> const Camera & { return pk.cams[std::max(0, std::min(pk.nCam - 1, i))]; };
    const Camera &cam = camAt(f);
    double thx = (cam.fbw * 0.5) / cam.lens, thy = thx * (double)H / (double)W;
    auto set = [&](const Camera &c, simd_float4 *P, simd_float4 *R, simd_float4 *U, simd_float4 *F, double fw) {
        *P = simd_make_float4((float)c.pos[0], (float)c.pos[1], (float)c.pos[2], 0);
        *R = simd_make_float4((float)c.right[0], (float)c.right[1], (float)c.right[2], (float)(1.0 / thx));
        *U = simd_make_float4((float)c.up[0], (float)c.up[1], (float)c.up[2], (float)(1.0 / thy));
        *F = simd_make_float4((float)c.fwd[0], (float)c.fwd[1], (float)c.fwd[2], (float)fw);
    };
    auto mix = [&](const Camera &o, double h) {
        Camera m = cam;
        double lf = 0, lr = 0, lu = 0;
        for (int i = 0; i < 3; ++i) {
            m.pos[i] = cam.pos[i] + h * (o.pos[i] - cam.pos[i]);
            m.fwd[i] = cam.fwd[i] + h * (o.fwd[i] - cam.fwd[i]); lf += m.fwd[i] * m.fwd[i];
            m.right[i] = cam.right[i] + h * (o.right[i] - cam.right[i]); lr += m.right[i] * m.right[i];
            m.up[i] = cam.up[i] + h * (o.up[i] - cam.up[i]); lu += m.up[i] * m.up[i];
        }
        for (int i = 0; i < 3; ++i) { m.fwd[i] /= sqrt(lf); m.right[i] /= sqrt(lr); m.up[i] /= sqrt(lu); }
        return m;
    };
    double pxUnit = W / (2.0 * thx);
    set(cam, &u->camPos, &u->right, &u->up, &u->fwd, pxUnit);
    Camera ca = mix(camAt(f - 1), 0.5 * l.shutter), cb = mix(camAt(f + 1), 0.5 * l.shutter);
    set(ca, &u->aPos, &u->aRight, &u->aUp, &u->aFwd, pxUnit);
    set(cb, &u->bPos, &u->bRight, &u->bUp, &u->bFwd, pxUnit);
    u->size = simd_make_float4((float)W, (float)H, (float)pk.clipNear, (float)pk.clipFar);
    double fm = cam.lens / 1000.0, coc = 0.0;
    if (l.lens > 0.0 && cam.fstop > 0.0 && cam.focus > fm)
        coc = l.lens * a.lensScale * fm * fm / (cam.fstop * (cam.focus - fm)) / (cam.fbw / 1000.0) * W;
    u->lens = simd_make_float4((float)coc, (float)cam.focus, (float)l.pixelSigma, (float)l.kernelCap);
    u->emit = simd_make_float4(a.given.count("--gain") ? a.gain : 1.0f, (float)l.haloScale, (float)l.haloGain, (float)l.scint);
    u->ext = simd_make_float4((float)l.extinction, (float)(1.0 / (2.5 * std::max(cam.focus, 1e-6))), 0.03f, extMode);
    u->arc = simd_make_float4((float)l.arcTurns, (float)l.arcFloor, (float)l.arcPulse, (float)l.shutter);
    u->tone = simd_make_float4((float)l.exposure, (float)l.slope, (float)l.saturation, (float)l.vignette);
    u->post = simd_make_float4((float)l.bloom, (float)l.bloomThr, l.agx ? (float)std::max(l.agxContrast, 1e-3) : 0.0f,
                               a.given.count("--grain") ? a.grain : (1.0f / 255.0f));
    u->bg = simd_make_float4((float)l.bg[0], (float)l.bg[1], (float)l.bg[2], a.splatScale);
    u->frame = (uint32_t)(((long long)f % (long long)DRSP1_LATTICE_MODULUS + DRSP1_LATTICE_MODULUS) % DRSP1_LATTICE_MODULUS);
    u->trailStride = (uint32_t)pk.trailStride;
    u->trailSamples = pk.hdr.trail_samples;
    u->arcSamples = pk.hdr.arc_samples;
}

struct D1Stats { double black, white, saturated, meanLuma, p50, p99; };

// picture statistics of the 8-bit frame: share of near-black pixels, of blown-out pixels, and the luma spread
static D1Stats d1_stats(const uint8_t *bgra, size_t pixels) {
    size_t black = 0, white = 0, sat = 0, hist[256] = {0};
    double sum = 0.0;
    for (size_t i = 0; i < pixels; ++i) {
        unsigned b = bgra[4 * i], g = bgra[4 * i + 1], r = bgra[4 * i + 2];
        unsigned mx = std::max(r, std::max(g, b)), mn = std::min(r, std::min(g, b));
        unsigned y = (54u * r + 183u * g + 19u * b + 128u) >> 8;
        black += mx <= 3u;
        white += mn >= 250u;
        sat += mx == 255u;
        hist[y] += 1;
        sum += y;
    }
    auto pct = [&](double q) { size_t acc = 0, lim = (size_t)(q * pixels); for (int v = 0; v < 256; ++v) { acc += hist[v]; if (acc > lim) return (double)v / 255.0; } return 1.0; };
    double n = (double)std::max<size_t>(pixels, 1);
    return {black / n, white / n, sat / n, sum / n / 255.0, pct(0.50), pct(0.99)};
}

static int d1_main(Args &a) {
    D1Pack pk;
    int rc = d1_load(a.state, a.cut, pk);
    if (rc) return rc;
    if (a.mode != "gates" && a.mode != "frames" && a.mode != "film" && a.mode != "points") {
        fprintf(stderr, "mode %s belongs to the aquarius-legacy protocol; drsp1 packs run gates, frames, film and points\n", a.mode.c_str());
        return 2;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) { fprintf(stderr, "no Metal device\n"); return 2; }
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;
    std::string specSha = sha256_hex(kDrsp1Body, strlen(kDrsp1Body));
    double tc0 = now_s();
    id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kDrsp1Body] options:opt error:&err];
    if (!lib) { fprintf(stderr, "metal compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
    auto computePipe = [&](NSString *name) {
        NSError *e = nil;
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
        if (!p) { fprintf(stderr, "compute pipeline %s: %s\n", name.UTF8String, e.localizedDescription.UTF8String); exit(1); }
        return p;
    };
    id<MTLComputePipelineState> advPipe = computePipe(@"d1_advance"), cmpPipe = computePipe(@"d1_compose"), bndPipe = computePipe(@"d1_boundary");
    double compileS = now_s() - tc0;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    const size_t nRec = (size_t)pk.n;
    id<MTLBuffer> primBuf = [device newBufferWithBytes:pk.prims length:std::max<size_t>(nRec, 1) * sizeof(D1Prim) options:MTLResourceStorageModeShared];
    const uint32_t M = DRSP1_LATTICE_MODULUS;
    [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:a.out.c_str()] withIntermediateDirectories:YES attributes:nil error:nil];
    char kinds[160];
    snprintf(kinds, sizeof(kinds), "{\"point_splat\": %llu, \"phase_ribbon\": %llu, \"filament_arc\": %llu, \"analytic_orb\": %llu}",
             (unsigned long long)pk.hdr.kind_count[0], (unsigned long long)pk.hdr.kind_count[1],
             (unsigned long long)pk.hdr.kind_count[2], (unsigned long long)pk.hdr.kind_count[3]);

    if (a.mode == "gates") {
        // The interior maps on the integer state, on the GPU: one frame adds (dp, dl) to every primitive.
        std::vector<uint32_t> init(nRec * 2);
        size_t movers = 0;
        for (size_t i = 0; i < nRec; ++i) {
            init[2 * i] = pk.prims[i].p0;
            init[2 * i + 1] = pk.prims[i].l0;
            movers += (pk.prims[i].dp | pk.prims[i].dl) != 0u;
        }
        size_t stBytes = std::max<size_t>(init.size(), 2) * 4;
        id<MTLBuffer> stBuf = [device newBufferWithBytes:init.data() length:stBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> jmpBuf = [device newBufferWithLength:stBytes options:MTLResourceStorageModeShared];
        auto run = [&](id<MTLComputePipelineState> pipe, id<MTLBuffer> target, uint32_t word, int count) {
            double g = 0;
            for (int done = 0; done < count;) {
                int batch = std::min(100, count - done);
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cmd computeCommandEncoder];
                [ce setComputePipelineState:pipe];
                [ce setBuffer:target offset:0 atIndex:0];
                [ce setBuffer:primBuf offset:0 atIndex:1];
                [ce setBytes:&word length:sizeof(word) atIndex:2];
                for (int b = 0; b < batch; ++b)
                    [ce dispatchThreads:MTLSizeMake(nRec, 1, 1) threadsPerThreadgroup:MTLSizeMake(pipe.threadExecutionWidth, 1, 1)];
                [ce endEncoding];
                [cmd commit]; [cmd waitUntilCompleted];
                g += (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
                done += batch;
            }
            return g;
        };
        auto differ = [&](id<MTLBuffer> buf, const std::vector<uint32_t> &ref) {
            const uint32_t *st = (const uint32_t *)buf.contents;
            size_t bad = 0;
            for (size_t i = 0; i < ref.size(); ++i) bad += st[i] != ref[i];
            return bad;
        };
        std::vector<uint32_t> direct(init.size());
        std::string s0 = sha256_hex(init.data(), init.size() * 4), midSha, endSha;
        // composition: f single steps on the gpu equal the c11 kernel's direct map and the gpu's own o(1) jump
        size_t compBad = 0, jumpBad = 0;
        int at = 0;
        double fwdMs = 0;
        const int marks[] = {1, 37, 450, 899, 900, 1800};
        for (int m : marks) {
            fwdMs += run(advPipe, stBuf, 0u, m - at);
            at = m;
            drsp1_lattice_compose(direct.data(), (const drsp1_primitive_t *)pk.prims, nRec, (uint64_t)m);
            compBad += differ(stBuf, direct);
            run(cmpPipe, jmpBuf, (uint32_t)m, 1);
            jumpBad += differ(jmpBuf, direct);
            if (m == 450) midSha = sha256_hex(stBuf.contents, init.size() * 4);
            if (m == 1800) endSha = sha256_hex(stBuf.contents, init.size() * 4);
        }
        double revMs = run(advPipe, stBuf, 1u, 1800);                 // uncompute all 1800 steps
        size_t uncBad = differ(stBuf, init);
        // period closure through the o(1) jump: frame m is the start, and frame m + 37 is frame 37
        run(cmpPipe, jmpBuf, 0u, 1);                                  // the host reduces the frame index m to zero
        size_t periodBad = differ(jmpBuf, init);
        drsp1_lattice_compose(direct.data(), (const drsp1_primitive_t *)pk.prims, nRec, (uint64_t)M + 37u);
        run(cmpPipe, jmpBuf, 37u, 1);
        periodBad += differ(jmpBuf, direct);
        // negative control: one flipped payload bit is refused by the seal
        std::vector<uint8_t> flipped = pk.stream;
        uint8_t expected[DRSP1_SEAL_BYTES];
        flipped[flipped.size() / 2] ^= 0x04;
        int ncStatus = d1_seal_status(pk.consts, flipped, pk.seal, true, expected);
        // release 6 kernels on the scene's own lattice phases
        double r6DftErr = 0.0, r6ScaleGain = 0.0, r6VarGain = 0.0;
        uint64_t r6DftRmuls = 0, sceneDftRmuls = 0;
        int r6DftRc = c95_good_thomas_dft_verify(&r6DftErr, &r6DftRmuls);
        int r6EntRc = c95_entropy_stratification_verify(&r6ScaleGain, &r6VarGain);
        const int axes840[4] = {3, 5, 7, 8};
        std::vector<double> phaseIn(840 * 2, 0.0), phaseOut(840 * 2, 0.0), samplePts(840, 0.0), sampleMass(840, 1.0 / 840.0);
        for (size_t i = 0; i < 840 && i < nRec; ++i) {
            phaseIn[2 * i] = (double)pk.prims[i].p0 / (double)M;
            phaseIn[2 * i + 1] = (double)pk.prims[i].l0 / (double)M;
            samplePts[i] = phaseIn[2 * i];
        }
        int sceneDftRc = c95_good_thomas_dft_4axes_f64(axes840, phaseIn.data(), phaseOut.data(), &sceneDftRmuls);
        double sceneScaleGain = c95_entropy_stratification_scale_gain(samplePts.data(), sampleMass.data(), 840u, 1.0 / 64.0);
        bool r6Ok = r6DftRc == 0 && r6EntRc == 0 && sceneDftRc == 0 && sceneScaleGain >= -1e-12 && sceneScaleGain <= 1.0 + 1e-12;
        bool ok = !compBad && !jumpBad && !uncBad && !periodBad && ncStatus == DRSP1_ALTERED && r6Ok;
        printf("{\"gate\": \"interior maps on the integer state\", \"protocol\": \"drsp1\", \"device\": \"%s\", \"lattice_modulus\": %u,\n"
               " \"primitives\": %zu, \"kind_counts\": %s, \"primitives_with_phase_motion\": %zu, \"state_words\": %zu,\n"
               " \"seal224\": \"%s\", \"seal224_sha256\": \"%s\", \"seal_verify_ms\": %.3f, \"negative_control_flipped_bit\": \"%s\",\n"
               " \"stream_sha256\": \"%s\",\n"
               " \"state_sha256_frame_0\": \"%s\",\n \"state_sha256_frame_450\": \"%s\",\n \"state_sha256_frame_1800\": \"%s\",\n"
               " \"composition_mismatches_at_frames_1_37_450_899_900_1800\": %zu,\n \"gpu_jump_mismatches_at_those_frames\": %zu,\n"
               " \"period_closure_mismatches_at_frames_m_and_m_plus_37\": %zu,\n \"uncompute_residual_after_1800_reverse_steps\": %zu,\n"
               " \"forward_steps\": 1800, \"forward_gpu_ms\": %.3f, \"reverse_steps\": 1800, \"reverse_gpu_ms\": %.3f,\n"
               " \"r6_good_thomas_dft_max_err\": %.3e, \"r6_good_thomas_dft_rmuls\": %llu, \"r6_scene_dft_rmuls\": %llu,\n"
               " \"r6_entropy_scale_gain\": %.6f, \"r6_scene_scale_gain\": %.6f, \"r6_var_gain\": %.4f, \"r6_kernels_ok\": %s,\n"
               " \"erased_bits_in_interior\": 0, \"status\": \"%s\"}\n",
               device.name.UTF8String, M, nRec, kinds, movers, init.size(), drsp1_status_name(pk.sealStatus), pk.sealSha.c_str(), pk.sealMs,
               drsp1_status_name(ncStatus), pk.streamSha.c_str(), s0.c_str(), midSha.c_str(), endSha.c_str(), compBad, jumpBad, periodBad, uncBad,
               fwdMs, revMs, r6DftErr, (unsigned long long)r6DftRmuls, (unsigned long long)sceneDftRmuls, r6ScaleGain, sceneScaleGain, r6VarGain,
               r6Ok ? "true" : "false", ok ? "verified" : "state_mismatch");
        return ok ? 0 : 1;
    }

    D1Look look = d1_look(pk, a);
    int W = a.width, H = a.height;

    if (a.mode == "points") {
        id<MTLBuffer> outBuf = [device newBufferWithLength:std::max<size_t>(nRec, 1) * sizeof(D1BoundaryPoint) options:MTLResourceStorageModeShared];
        id<MTLBuffer> uBuf = [device newBufferWithLength:sizeof(D1U) options:MTLResourceStorageModeShared];
        for (int f : a.frames) {
            if (f < 0) continue;
            d1_fill(pk, look, a, f, W, H, 0.0f, (D1U *)uBuf.contents);
            std::vector<double> gpu;
            for (int r = 0; r < std::max(1, a.repeat); ++r) {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cmd computeCommandEncoder];
                [ce setComputePipelineState:bndPipe];
                [ce setBuffer:primBuf offset:0 atIndex:0];
                [ce setBuffer:uBuf offset:0 atIndex:1];
                [ce setBuffer:outBuf offset:0 atIndex:2];
                [ce dispatchThreads:MTLSizeMake(nRec, 1, 1) threadsPerThreadgroup:MTLSizeMake(bndPipe.threadExecutionWidth, 1, 1)];
                [ce endEncoding];
                [cmd commit]; [cmd waitUntilCompleted];
                gpu.push_back((cmd.GPUEndTime - cmd.GPUStartTime) * 1e3);
            }
            std::sort(gpu.begin(), gpu.end());
            const D1BoundaryPoint *bp = (const D1BoundaryPoint *)outBuf.contents;
            std::vector<uint32_t> lattice(nRec * 2);
            for (size_t i = 0; i < nRec; ++i) { lattice[2 * i] = bp[i].p; lattice[2 * i + 1] = bp[i].l; }
            char name[512]; snprintf(name, sizeof(name), "%s/points_%04d.bin", a.out.c_str(), f);
            FILE *fo = fopen(name, "wb");
            if (fo) { fwrite(outBuf.contents, sizeof(D1BoundaryPoint), nRec, fo); fclose(fo); }
            printf("{\"protocol\": \"drsp1\", \"frame\": %d, \"points\": %zu, \"boundary_gpu_ms_median\": %.4f, \"boundary_gpu_ms_min\": %.4f, \"runs\": %zu, "
                   "\"lattice_sha256\": \"%s\", \"sha256\": \"%s\"}\n",
                   f, nRec, gpu[gpu.size() / 2], gpu[0], gpu.size(), sha256_hex(lattice.data(), lattice.size() * 4).c_str(),
                   sha256_hex(outBuf.contents, nRec * sizeof(D1BoundaryPoint)).c_str());
        }
        return 0;
    }

    // ---------------------------------------------------------- render pipelines
    MTLPixelFormat hdrFmt = MTLPixelFormatRGBA16Float;
    MTLPixelFormat accFmt = a.accum == 16 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA32Float;
    auto makeTex = [&](int w, int h, MTLPixelFormat fmt, bool shared) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:std::max(1, w) height:std::max(1, h) mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = shared ? MTLStorageModeShared : MTLStorageModePrivate;
        return [device newTextureWithDescriptor:td];
    };
    auto makePipe = [&](NSString *vs, NSString *fs, MTLPixelFormat fmt, int blend) {
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:vs];
        pd.fragmentFunction = [lib newFunctionWithName:fs];
        pd.colorAttachments[0].pixelFormat = fmt;
        MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
        if (blend) { ca.blendingEnabled = YES; ca.rgbBlendOperation = MTLBlendOperationAdd; ca.alphaBlendOperation = MTLBlendOperationAdd; }
        if (blend == 1) {           // additive: light adds, in any order
            ca.sourceRGBBlendFactor = MTLBlendFactorOne; ca.destinationRGBBlendFactor = MTLBlendFactorOne;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne; ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
        } else if (blend == 2) {    // weighted accumulate: dst * constant + src
            ca.sourceRGBBlendFactor = MTLBlendFactorOne; ca.destinationRGBBlendFactor = MTLBlendFactorBlendColor;
            ca.sourceAlphaBlendFactor = MTLBlendFactorZero; ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
        }
        NSError *e = nil;
        id<MTLRenderPipelineState> pp = [device newRenderPipelineStateWithDescriptor:pd error:&e];
        if (!pp) { fprintf(stderr, "render pipeline %s: %s\n", fs.UTF8String, e.localizedDescription.UTF8String); exit(1); }
        return pp;
    };
    const int MW = std::max(1, W / 4), MH = std::max(1, H / 4);       // extinction moments at a quarter of the size
    id<MTLTexture> accTex = makeTex(W, H, accFmt, false);
    id<MTLTexture> momTex = makeTex(MW, MH, hdrFmt, false);
    id<MTLTexture> restTex = makeTex(1, 1, hdrFmt, false);            // bound where the extinction pass reads nothing
    id<MTLTexture> ldrTex = makeTex(W, H, MTLPixelFormatBGRA8Unorm, true);
    int NB = (int)floor(log2((double)std::min(W, H))) - 2;
    NB = std::max(3, std::min(12, NB));
    std::vector<id<MTLTexture>> bl(NB);
    for (int i = 0; i < NB; ++i) bl[i] = makeTex(W >> (i + 1), H >> (i + 1), hdrFmt, false);
    // bloom lobes are radii in units of the picture height, so the same look holds at every size: each lobe's
    // weight is shared between the two pyramid levels whose footprints bracket its radius
    std::vector<float> bloomW(NB, 0.0f);
    for (auto &lb : look.lobes) {
        double li = log2(std::max(lb.first * H / 1.2, 1e-6)) - 1.0;
        li = std::max(0.0, std::min((double)(NB - 1), li));
        int i0 = (int)floor(li);
        double fr = li - i0;
        bloomW[i0] += (float)(lb.second * (1.0 - fr));
        if (i0 + 1 < NB) bloomW[i0 + 1] += (float)(lb.second * fr); else bloomW[i0] += (float)(lb.second * fr);
    }
    id<MTLRenderPipelineState> pointPipe = makePipe(@"d1_point_vs", @"d1_point_fs", accFmt, 1);
    id<MTLRenderPipelineState> curvePipe = makePipe(@"d1_curve_vs", @"d1_curve_fs", accFmt, 1);
    id<MTLRenderPipelineState> pointExtPipe = makePipe(@"d1_point_vs", @"d1_point_ext_fs", hdrFmt, 1);
    id<MTLRenderPipelineState> curveExtPipe = makePipe(@"d1_curve_vs", @"d1_curve_ext_fs", hdrFmt, 1);
    id<MTLRenderPipelineState> brightPipe = makePipe(@"d1_fs_vs", @"d1_bright_fs", hdrFmt, 0);
    id<MTLRenderPipelineState> downPipe = makePipe(@"d1_fs_vs", @"d1_down_fs", hdrFmt, 0);
    id<MTLRenderPipelineState> upPipe = makePipe(@"d1_fs_vs", @"d1_up_fs", hdrFmt, 2);
    id<MTLRenderPipelineState> tonePipe = makePipe(@"d1_fs_vs", @"d1_tone_fs", MTLPixelFormatBGRA8Unorm, 0);
    id<MTLBuffer> uBuf = [device newBufferWithLength:sizeof(D1U) options:MTLResourceStorageModeShared];
    id<MTLBuffer> uExtBuf = [device newBufferWithLength:sizeof(D1U) options:MTLResourceStorageModeShared];
    const bool extOn = pk.anyOpacity && look.extinction > 0.0;
    const NSUInteger trailVerts = 2 * pk.hdr.trail_samples, arcVerts = 2 * pk.hdr.arc_samples;

    auto pass = [&](id<MTLCommandBuffer> cmd, id<MTLTexture> target, bool clear) {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = target;
        rp.colorAttachments[0].loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        return [cmd renderCommandEncoderWithDescriptor:rp];
    };
    // the four kind segments of the stream, each one instanced draw; the instance id is the record index
    auto drawScene = [&](id<MTLRenderCommandEncoder> e, id<MTLRenderPipelineState> pp, id<MTLRenderPipelineState> cp, id<MTLBuffer> ub, id<MTLTexture> mom) {
        [e setCullMode:MTLCullModeNone];
        [e setVertexBuffer:primBuf offset:0 atIndex:0];
        [e setVertexBuffer:ub offset:0 atIndex:1];
        [e setVertexTexture:mom atIndex:0];
        [e setRenderPipelineState:pp];
        if (pk.hdr.kind_count[0])
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:pk.hdr.kind_count[0] baseInstance:pk.first[0]];
        if (pk.hdr.kind_count[3])
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:pk.hdr.kind_count[3] baseInstance:pk.first[3]];
        [e setRenderPipelineState:cp];
        if (pk.hdr.kind_count[1])
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:trailVerts instanceCount:pk.hdr.kind_count[1] baseInstance:pk.first[1]];
        if (pk.hdr.kind_count[2])
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:arcVerts instanceCount:pk.hdr.kind_count[2] baseInstance:pk.first[2]];
    };
    // one frame: extinction moments, emission, bloom pyramid, film curve into `target`
    auto renderFrame = [&](int f, id<MTLTexture> target) -> id<MTLCommandBuffer> {
        d1_fill(pk, look, a, f, W, H, extOn ? 1.0f : 0.0f, (D1U *)uBuf.contents);
        d1_fill(pk, look, a, f, MW, MH, 2.0f, (D1U *)uExtBuf.contents);
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        if (extOn) {
            id<MTLRenderCommandEncoder> xe = pass(cmd, momTex, true);
            drawScene(xe, pointExtPipe, curveExtPipe, uExtBuf, restTex);
            [xe endEncoding];
        }
        id<MTLRenderCommandEncoder> re = pass(cmd, accTex, true);
        drawScene(re, pointPipe, curvePipe, uBuf, extOn ? momTex : restTex);
        [re endEncoding];
        auto fs = [&](id<MTLRenderPipelineState> pp, id<MTLTexture> tgt, id<MTLTexture> s0, bool clear, float dstW, float srcW) {
            id<MTLRenderCommandEncoder> e2 = pass(cmd, tgt, clear);
            [e2 setRenderPipelineState:pp];
            [e2 setFragmentTexture:s0 atIndex:0];
            [e2 setFragmentBuffer:uBuf offset:0 atIndex:1];
            simd_float4 kk = simd_make_float4(srcW, 0, 0, 0);
            [e2 setFragmentBytes:&kk length:sizeof(kk) atIndex:2];
            [e2 setBlendColorRed:dstW green:dstW blue:dstW alpha:1.0f];
            [e2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [e2 endEncoding];
        };
        fs(brightPipe, bl[0], accTex, true, 0, 1);
        for (int i = 1; i < NB; ++i) fs(downPipe, bl[i], bl[i - 1], true, 0, 1);
        for (int i = NB - 1; i >= 1; --i) fs(upPipe, bl[i - 1], bl[i], false, bloomW[i - 1], i == NB - 1 ? bloomW[NB - 1] : 1.0f);
        id<MTLRenderCommandEncoder> te = pass(cmd, target, true);
        [te setRenderPipelineState:tonePipe];
        [te setFragmentTexture:accTex atIndex:0];
        [te setFragmentTexture:bl[0] atIndex:1];
        [te setFragmentTexture:(extOn ? momTex : restTex) atIndex:2];
        [te setFragmentBuffer:uBuf offset:0 atIndex:1];
        [te drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [te endEncoding];
        return cmd;
    };

    if (a.mode == "frames") {
        std::vector<uint8_t> pix((size_t)W * H * 4);
        printf("{\"protocol\": \"drsp1\", \"device\": \"%s\", \"metal_compile_s\": %.3f, \"size\": [%d, %d], \"cut\": \"%s\", \"primitives\": %zu, \"kind_counts\": %s,\n"
               " \"seal224\": \"%s\", \"seal224_sha256\": \"%s\", \"seal_verify_ms\": %.3f, \"shader_spec_sha256\": \"%s\",\n"
               " \"accumulation\": \"%s\", \"bloom_levels\": %d, \"extinction_pass\": %s, \"tone_curve\": \"%s\", \"frames\": [\n",
               device.name.UTF8String, compileS, W, H, a.cut.c_str(), nRec, kinds, drsp1_status_name(pk.sealStatus), pk.sealSha.c_str(), pk.sealMs,
               specSha.c_str(), a.accum == 16 ? "rgba16float" : "rgba32float", NB, extOn ? "true" : "false", look.agx ? "agx" : "aces");
        bool first = true;
        for (int f : a.frames) {
            if (f < 0 || f >= pk.nCam) continue;
            std::vector<double> gpu, wall;
            for (int r = 0; r < std::max(1, a.repeat); ++r) {
                double w0 = now_s();
                id<MTLCommandBuffer> cmd = renderFrame(f, ldrTex);
                [cmd commit]; [cmd waitUntilCompleted];
                wall.push_back((now_s() - w0) * 1e3);
                gpu.push_back((cmd.GPUEndTime - cmd.GPUStartTime) * 1e3);
            }
            [ldrTex getBytes:pix.data() bytesPerRow:(NSUInteger)W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            char name[512]; snprintf(name, sizeof(name), "%s/engine_%s_%04d.png", a.out.c_str(), a.cut.c_str(), f);
            if (a.png) write_png(name, pix.data(), W, H);
            if (a.bgra) {
                char raw[512]; snprintf(raw, sizeof(raw), "%s/engine_%s_%04d.bgra", a.out.c_str(), a.cut.c_str(), f);
                FILE *fo = fopen(raw, "wb");
                if (fo) { fwrite(pix.data(), 1, pix.size(), fo); fclose(fo); }
            }
            D1Stats st = d1_stats(pix.data(), (size_t)W * H);
            std::sort(gpu.begin(), gpu.end()); std::sort(wall.begin(), wall.end());
            printf("%s  {\"frame\": %d, \"gpu_ms_median\": %.3f, \"gpu_ms_min\": %.3f, \"wall_ms_median\": %.3f, \"runs\": %zu, \"pixels_sha256\": \"%s\",\n"
                   "   \"picture\": {\"black_fraction\": %.5f, \"white_fraction\": %.5f, \"saturated_fraction\": %.5f, \"mean_luma\": %.4f, \"luma_p50\": %.4f, \"luma_p99\": %.4f}}",
                   first ? "" : ",\n", f, gpu[gpu.size() / 2], gpu[0], wall[wall.size() / 2], gpu.size(), sha256_hex(pix.data(), pix.size()).c_str(),
                   st.black, st.white, st.saturated, st.meanLuma, st.p50, st.p99);
            first = false;
            fflush(stdout);
        }
        printf("\n]}\n");
        return 0;
    }

    // film: every frame rendered into a pixel buffer of the hardware encoder
    if (a.movie.empty()) { fprintf(stderr, "film mode needs --movie FILE\n"); return 2; }
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:a.movie.c_str()]];
    [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
    AVAssetWriter *writer = [[AVAssetWriter alloc] initWithURL:url fileType:AVFileTypeMPEG4 error:&err];
    if (!writer) { fprintf(stderr, "asset writer: %s\n", err.localizedDescription.UTF8String); return 1; }
    bool hevc = a.codec != "h264";
    NSDictionary *comp = hevc
        ? @{AVVideoAverageBitRateKey: @(a.bitrateMbps * 1000000), AVVideoExpectedSourceFrameRateKey: @30, AVVideoMaxKeyFrameIntervalKey: @30}
        : @{AVVideoAverageBitRateKey: @(a.bitrateMbps * 1000000), AVVideoExpectedSourceFrameRateKey: @30, AVVideoMaxKeyFrameIntervalKey: @30,
            AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel};
    NSDictionary *vs = @{AVVideoCodecKey: hevc ? AVVideoCodecTypeHEVC : AVVideoCodecTypeH264,
                         AVVideoWidthKey: @(W), AVVideoHeightKey: @(H),
                         AVVideoColorPropertiesKey: @{AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                                      AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                                      AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2},
                         AVVideoCompressionPropertiesKey: comp};
    AVAssetWriterInput *input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:vs];
    input.expectsMediaDataInRealTime = NO;
    NSDictionary *pba = @{(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
                          (id)kCVPixelBufferWidthKey: @(W), (id)kCVPixelBufferHeightKey: @(H),
                          (id)kCVPixelBufferMetalCompatibilityKey: @YES, (id)kCVPixelBufferIOSurfacePropertiesKey: @{}};
    AVAssetWriterInputPixelBufferAdaptor *adaptor = [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input sourcePixelBufferAttributes:pba];
    [writer addInput:input];
    if (![writer startWriting]) { fprintf(stderr, "startWriting: %s\n", writer.error.localizedDescription.UTF8String); return 1; }
    [writer startSessionAtSourceTime:kCMTimeZero];
    CVMetalTextureCacheRef cache = NULL;
    CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, device, NULL, &cache);
    std::vector<double> gpuMs;
    std::string firstSha, lastSha;
    CC_SHA256_CTX all; CC_SHA256_Init(&all);
    double t0 = now_s();
    int outIndex = 0;
    for (int f : a.frames) {
        if (f < 0 || f >= pk.nCam) continue;
        CVPixelBufferRef pb = NULL;
        while (!adaptor.pixelBufferPool) usleep(1000);
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, adaptor.pixelBufferPool, &pb);
        if (!pb) { fprintf(stderr, "no pixel buffer\n"); return 1; }
        CVMetalTextureRef mt = NULL;
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, NULL, MTLPixelFormatBGRA8Unorm, W, H, 0, &mt);
        id<MTLCommandBuffer> cmd = renderFrame(f, CVMetalTextureGetTexture(mt));
        [cmd commit]; [cmd waitUntilCompleted];
        gpuMs.push_back((cmd.GPUEndTime - cmd.GPUStartTime) * 1e3);
        if (a.digest) {
            CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
            const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(pb);
            size_t bpr = CVPixelBufferGetBytesPerRow(pb);
            CC_SHA256_CTX ctx; CC_SHA256_Init(&ctx);
            for (int y = 0; y < H; ++y) CC_SHA256_Update(&ctx, base + (size_t)y * bpr, (CC_LONG)((size_t)W * 4));
            unsigned char hh[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(hh, &ctx);
            CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
            char hs[65]; for (int i = 0; i < 32; ++i) snprintf(hs + 2 * i, 3, "%02x", hh[i]);
            if (firstSha.empty()) firstSha = hs;
            lastSha = hs;
            CC_SHA256_Update(&all, hh, 32);
        }
        while (!input.readyForMoreMediaData) usleep(500);
        if (![adaptor appendPixelBuffer:pb withPresentationTime:CMTimeMake(outIndex, 30)]) {
            fprintf(stderr, "append failed at frame %d: %s\n", f, writer.error.localizedDescription.UTF8String); return 1;
        }
        CFRelease(mt); CVPixelBufferRelease(pb);
        ++outIndex;
    }
    double tRender = now_s() - t0;
    [input markAsFinished];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    double tTotal = now_s() - t0;
    if (writer.status != AVAssetWriterStatusCompleted) { fprintf(stderr, "writer failed: %s\n", writer.error.localizedDescription.UTF8String); return 1; }
    unsigned char ch[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(ch, &all);
    char chain[65]; for (int i = 0; i < 32; ++i) snprintf(chain + 2 * i, 3, "%02x", ch[i]);
    std::vector<double> g = gpuMs; std::sort(g.begin(), g.end());
    double gsum = 0; for (double v : g) gsum += v;
    NSDictionary *attr = [[NSFileManager defaultManager] attributesOfItemAtPath:url.path error:nil];
    NSMutableString *js = [NSMutableString string];
    [js appendFormat:@"{\n \"result\": \"drsp1 film read-out\",\n \"protocol\": \"drsp1\",\n \"device\": \"%s\",\n \"cut\": \"%s\",\n \"size\": [%d, %d],\n \"frames\": %d,\n",
        device.name.UTF8String, a.cut.c_str(), W, H, outIndex];
    [js appendFormat:@" \"primitives\": %zu,\n \"kind_counts\": %s,\n \"lattice_modulus\": %u,\n \"seal224_sha256\": \"%s\",\n \"shader_spec_sha256\": \"%s\",\n",
        nRec, kinds, M, pk.sealSha.c_str(), specSha.c_str()];
    [js appendFormat:@" \"render_and_encode_wall_s\": %.3f,\n \"wall_s_including_file_finish\": %.3f,\n \"frames_per_second\": %.3f,\n",
        tRender, tTotal, outIndex / std::max(tTotal, 1e-9)];
    if (!g.empty())
        [js appendFormat:@" \"gpu_ms_per_frame\": {\"sum\": %.1f, \"median\": %.3f, \"min\": %.3f, \"p95\": %.3f, \"max\": %.3f},\n",
            gsum, g[g.size() / 2], g.front(), g[(size_t)(g.size() * 0.95)], g.back()];
    [js appendFormat:@" \"encode\": {\"codec\": \"%s\", \"hardware\": \"VideoToolbox\", \"target_mbps\": %d, \"file\": \"%s\", \"bytes\": %llu},\n",
        hevc ? "hevc" : "h264", a.bitrateMbps, a.movie.c_str(), [attr fileSize]];
    [js appendFormat:@" \"frame_digest\": \"sha256 of the BGRA8 pixels of each frame before encoding\",\n \"frame_digest_chain_sha256\": \"%s\",\n \"first_frame_sha256\": \"%s\",\n \"last_frame_sha256\": \"%s\"\n}\n",
        chain, firstSha.c_str(), lastSha.c_str()];
    printf("%s", js.UTF8String);
    if (!a.receipt.empty()) [js writeToFile:[NSString stringWithUTF8String:a.receipt.c_str()] atomically:YES encoding:NSUTF8StringEncoding error:nil];
    return 0;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        Args a;
        if (argc < 2) {
            fprintf(stderr, "usage: denserender_metal points|frames|film|gates [--state DIR] [--cut landscape|portrait] [--size WxH]\n"
                            "       [--frames A,B,C | A-B] [--out DIR] [--repeat N] [--movie FILE] [--codec hevc|h264] [--bitrate MBPS]\n"
                            "       [--receipt FILE] [--digest 0|1] [--stage 0|1] [--png 0|1] [--exposure X] [--bloom X] [--bloom-thr X]\n"
                            "       drsp1 packs: [--tonemap aces|agx] [--halo X] [--halo-scale X] [--extinction X] [--scintillation X]\n"
                            "       [--contrast X] [--splat-scale X] [--accum 16|32] [--bgra 0|1]\n");
            return 2;
        }
        a.mode = argv[1];
        for (int i = 2; i < argc; ++i) {
            std::string k = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(2); } return argv[++i]; };
            a.given.insert(k);
            if (k == "--state") a.state = next();
            else if (k == "--tonemap") a.tonemap = next();
            else if (k == "--halo") a.halo = (float)atof(next().c_str());
            else if (k == "--halo-scale") a.haloScale = (float)atof(next().c_str());
            else if (k == "--extinction") a.extinction = (float)atof(next().c_str());
            else if (k == "--scintillation") a.scint = (float)atof(next().c_str());
            else if (k == "--splat-scale") a.splatScale = (float)atof(next().c_str());
            else if (k == "--contrast") a.contrast = (float)atof(next().c_str());
            else if (k == "--accum") a.accum = atoi(next().c_str());
            else if (k == "--bgra") a.bgra = atoi(next().c_str());
            else if (k == "--cut") a.cut = next();
            else if (k == "--out") a.out = next();
            else if (k == "--movie") a.movie = next();
            else if (k == "--codec") a.codec = next();
            else if (k == "--receipt") a.receipt = next();
            else if (k == "--bitrate") a.bitrateMbps = atoi(next().c_str());
            else if (k == "--digest") a.digest = atoi(next().c_str());
            else if (k == "--stage") a.stage = atoi(next().c_str());
            else if (k == "--png") a.png = atoi(next().c_str());
            else if (k == "--size") { std::string v = next(); sscanf(v.c_str(), "%dx%d", &a.width, &a.height); }
            else if (k == "--repeat") a.repeat = atoi(next().c_str());
            else if (k == "--exposure") a.exposure = (float)atof(next().c_str());
            else if (k == "--gain") a.gain = (float)atof(next().c_str());
            else if (k == "--bloom") a.bloom = (float)atof(next().c_str());
            else if (k == "--bloom-thr") a.bloomThr = (float)atof(next().c_str());
            else if (k == "--sat") a.sat = (float)atof(next().c_str());
            else if (k == "--vignette") a.vignette = (float)atof(next().c_str());
            else if (k == "--slope") a.slope = (float)atof(next().c_str());
            else if (k == "--grain") a.grain = (float)atof(next().c_str());
            else if (k == "--glass-lit") a.glassLit = (float)atof(next().c_str());
            else if (k == "--bloom-w") { std::string v = next(); int bi = 0; size_t q0 = 0; while (q0 < v.size() && bi < 9) { size_t q = v.find(',', q0); if (q == std::string::npos) q = v.size(); a.bloomW[bi++] = (float)atof(v.substr(q0, q - q0).c_str()); q0 = q + 1; } }
            else if (k == "--shutter") a.shutter = (float)atof(next().c_str());
            else if (k == "--soft") a.soft = (float)atof(next().c_str());
            else if (k == "--lens") a.lensOn = (float)atof(next().c_str());
            else if (k == "--lens-scale") a.lensScale = (float)atof(next().c_str());
            else if (k == "--lens-quarter") a.lensQuarter = (float)atof(next().c_str());
            else if (k == "--lens-kernel") a.lensKernel = (float)atof(next().c_str());
            else if (k == "--lens-round") a.lensRound = (float)atof(next().c_str());
            else if (k == "--resolve") a.resolve = (float)atof(next().c_str());
            else if (k == "--cap") gCapPx = (float)atof(next().c_str());
            else if (k == "--shutter-samples") a.shutterSamples = (float)atof(next().c_str());
            else if (k == "--kernel-cap") a.kernelCap = (float)atof(next().c_str());
            else if (k == "--ground") a.groundGain = (float)atof(next().c_str());
            else if (k == "--frames") {
                std::string v = next();
                size_t dash = v.find('-');
                if (dash != std::string::npos && v.find(',') == std::string::npos) {
                    int lo = atoi(v.substr(0, dash).c_str()), hi = atoi(v.substr(dash + 1).c_str());
                    for (int f = lo; f <= hi; ++f) a.frames.push_back(f);
                } else {
                    size_t q0 = 0;
                    while (q0 < v.size()) { size_t q = v.find(',', q0); if (q == std::string::npos) q = v.size(); a.frames.push_back(atoi(v.substr(q0, q - q0).c_str())); q0 = q + 1; }
                }
            } else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
        }
        if (a.frames.empty()) a.frames.push_back(0);
        if (a.cut == "portrait" && a.width > a.height) std::swap(a.width, a.height);

        // the pack names its protocol; every other name is refused
        std::string protocol = scene_protocol(a.state);
        if (protocol == "drsp1") return d1_main(a);
        if (protocol != "aquarius-legacy") {
            fprintf(stderr, "nonconforming_peer: scene protocol '%s' (this engine runs drsp1 and aquarius-legacy)\n", protocol.c_str());
            return 3;
        }

        Consts c = load_consts(a.state);
        RingModes rm; rm.init(c);
        std::vector<uint8_t> partBytes = read_file(a.state + "/particles.bin");
        std::vector<uint8_t> tabBytes = read_file(a.state + "/tables.bin");
        std::vector<uint8_t> camBytes = read_file(a.state + "/camera_" + a.cut + ".bin");
        if (partBytes.size() != (size_t)c.nTotal * sizeof(Particle)) { fprintf(stderr, "particles.bin size mismatch\n"); return 2; }
        const Camera *cams = (const Camera *)camBytes.data();
        int nCam = (int)(camBytes.size() / sizeof(Camera));

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "no Metal device\n"); return 2; }
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        std::string src;
        {
            char buf[4096]; int n = 0;
#define DEF(x) n += snprintf(buf + n, sizeof(buf) - n, "#define " #x " %d\n", (int)x)
            DEF(U_BSWIRL); DEF(U_BBRIGHT); DEF(U_STAB); DEF(U_SLABEXT); DEF(U_CAMDIRX); DEF(U_CAMDIRY); DEF(U_CN); DEF(U_SN);
            DEF(U_CHFN); DEF(U_CHDISP); DEF(U_CHTX); DEF(U_CHTY); DEF(U_RADT); DEF(U_LUMT); DEF(U_CHRADT); DEF(U_CHLUMT);
            DEF(U_SHELLA); DEF(U_HUE); DEF(U_OK); DEF(U_SCAL);
            DEF(S_LOOP2); DEF(S_DETAILW); DEF(S_RRING); DEF(S_TINTK); DEF(S_GLINT); DEF(S_CAPPX); DEF(S_TWINA); DEF(S_TWINSC);
            DEF(S_CAMX); DEF(S_CAMY); DEF(S_CAMZ); DEF(S_GIN); DEF(S_HEROCX); DEF(S_HEROCY); DEF(S_CHLSPAN); DEF(S_CHSSTART);
            DEF(T_MSTEP); DEF(T_LSTEP);
#undef DEF
            src = std::string(buf) + kMetalBody;
        }
        std::string specSha = sha256_hex(src.data(), src.size());
        double tc0 = now_s();
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];
        if (!lib) { fprintf(stderr, "metal compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> matPipe = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"materialize"] error:&err];
        if (!matPipe) { fprintf(stderr, "compute pipeline: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> advPipe = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"advance"] error:&err];
        if (!advPipe) { fprintf(stderr, "advance pipeline: %s\n", err.localizedDescription.UTF8String); return 1; }
        double compileS = now_s() - tc0;

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> partBuf = [device newBufferWithBytes:partBytes.data() length:partBytes.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> tabBuf = [device newBufferWithBytes:tabBytes.data() length:tabBytes.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> uBuf = [device newBufferWithLength:sizeof(float) * U_COUNT options:MTLResourceStorageModeShared];
        id<MTLBuffer> tBuf = [device newBufferWithLength:sizeof(uint32_t) * T_COUNT options:MTLResourceStorageModeShared];
        size_t nPts = (size_t)c.nTotal * K;
        id<MTLBuffer> ptBuf = [device newBufferWithLength:nPts * sizeof(TrailPoint) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ruBuf = [device newBufferWithLength:sizeof(RenderU) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ruRingBuf = [device newBufferWithLength:sizeof(RenderU) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ruLensBuf = [device newBufferWithLength:sizeof(RenderU) options:MTLResourceStorageModeShared];    // sleeves in the layer before the lens
        id<MTLBuffer> ruLayerBuf = [device newBufferWithLength:sizeof(RenderU) options:MTLResourceStorageModeShared];   // trails in that layer, and its gather
        id<MTLBuffer> ruCoreBuf = [device newBufferWithLength:sizeof(RenderU) options:MTLResourceStorageModeShared];    // the cores before the lens
        id<MTLBuffer> suBuf = [device newBufferWithLength:sizeof(StageU) options:MTLResourceStorageModeShared];
        const int nRingTrails = NV * RING_TRAILS;
        id<MTLBuffer> ringBuf = [device newBufferWithLength:(size_t)nRingTrails * K * sizeof(TrailPoint) options:MTLResourceStorageModeShared];
        id<MTLBuffer> haloBuf = [device newBufferWithLength:(size_t)nRingTrails * K * sizeof(TrailPoint) options:MTLResourceStorageModeShared];

        [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:a.out.c_str()] withIntermediateDirectories:YES attributes:nil error:nil];

        auto encodeMaterialize = [&](id<MTLCommandBuffer> cmd) {
            id<MTLComputeCommandEncoder> ce = [cmd computeCommandEncoder];
            [ce setComputePipelineState:matPipe];
            [ce setBuffer:partBuf offset:0 atIndex:0];
            [ce setBuffer:tabBuf offset:0 atIndex:1];
            [ce setBuffer:uBuf offset:0 atIndex:2];
            [ce setBuffer:tBuf offset:0 atIndex:3];
            [ce setBuffer:ptBuf offset:0 atIndex:4];
            NSUInteger tw = matPipe.threadExecutionWidth;
            [ce dispatchThreads:MTLSizeMake(c.nTotal, 1, 1) threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
            [ce endEncoding];
        };

        if (a.mode == "stage") {
            // print the stage uniforms (camera, floor glows, channel glows) of each frame as JSON lines
            StageU su;
            for (int f : a.frames) {
                fill_stage(c, rm, cams[f], f, a, &su);
                printf("{\"frame\": %d, \"camPos\": [%.9g, %.9g, %.9g], \"right\": [%.9g, %.9g, %.9g, %.9g], \"up\": [%.9g, %.9g, %.9g, %.9g], \"fwd\": [%.9g, %.9g, %.9g], \"ground_z\": %.9g, \"vessel\": [",
                       f, su.camPos[0], su.camPos[1], su.camPos[2], su.right[0], su.right[1], su.right[2], su.right[3],
                       su.up[0], su.up[1], su.up[2], su.up[3], su.fwd[0], su.fwd[1], su.fwd[2], su.params[0]);
                for (int j = 0; j < 12; ++j) printf("%s[%.9g, %.9g, %.9g, %.9g]", j ? ", " : "", su.vessel[j][0], su.vessel[j][1], su.vessel[j][2], su.vessel[j][3]);
                printf("], \"chanA\": [");
                for (int j = 0; j < 12; ++j) printf("%s[%.9g, %.9g, %.9g, %.9g]", j ? ", " : "", su.chanA[j][0], su.chanA[j][1], su.chanA[j][2], su.chanA[j][3]);
                printf("]}\n");
            }
            return 0;
        }
        if (a.mode == "points") {
            for (int f : a.frames) {
                if (f < 0 || f >= nCam) continue;
                fill_frame(c, rm, cams[f], f, (float *)uBuf.contents, (uint32_t *)tBuf.contents);
                std::vector<double> gpu;
                for (int r = 0; r < std::max(1, a.repeat); ++r) {
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    encodeMaterialize(cmd);
                    [cmd commit]; [cmd waitUntilCompleted];
                    gpu.push_back((cmd.GPUEndTime - cmd.GPUStartTime) * 1e3);
                }
                std::sort(gpu.begin(), gpu.end());
                char name[512]; snprintf(name, sizeof(name), "%s/points_%04d.bin", a.out.c_str(), f);
                FILE *fo = fopen(name, "wb"); fwrite(ptBuf.contents, sizeof(TrailPoint), nPts, fo); fclose(fo);
                printf("{\"frame\": %d, \"points\": %zu, \"materialize_gpu_ms_median\": %.4f, \"materialize_gpu_ms_min\": %.4f, \"runs\": %zu, \"sha256\": \"%s\"}\n",
                       f, nPts, gpu[gpu.size() / 2], gpu[0], gpu.size(), sha256_hex(ptBuf.contents, nPts * sizeof(TrailPoint)).c_str());
            }
            return 0;
        }

        if (a.mode == "gates") {
            // The interior maps on the integer state, on the GPU.  Channel filaments carry no phase state.
            const Particle *parts = (const Particle *)partBytes.data();
            std::vector<uint32_t> init((size_t)c.nTotal * 2);
            for (int i = 0; i < c.nTotal; ++i) { init[2 * i] = parts[i].p0; init[2 * i + 1] = parts[i].l0; }
            id<MTLBuffer> stBuf = [device newBufferWithBytes:init.data() length:init.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> incF = [device newBufferWithLength:6 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> incB = [device newBufferWithLength:6 * 4 options:MTLResourceStorageModeShared];
            uint32_t *fi = (uint32_t *)incF.contents, *bi = (uint32_t *)incB.contents;
            for (int s2 = 0; s2 < 5; ++s2) { fi[s2] = (uint32_t)((c.nTurns[s2] * UNITS_PER_FRAME) % UNITS) << MSHIFT; bi[s2] = (MMOD - fi[s2]) % MMOD; }
            fi[5] = (uint32_t)((6 * UNITS_PER_FRAME) % UNITS) << MSHIFT; bi[5] = (MMOD - fi[5]) % MMOD;
            auto step = [&](id<MTLBuffer> inc, int count) {
                double g = 0;
                int done = 0;
                while (done < count) {
                    int batch = std::min(100, count - done);
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> ce = [cmd computeCommandEncoder];
                    [ce setComputePipelineState:advPipe];
                    [ce setBuffer:stBuf offset:0 atIndex:0];
                    [ce setBuffer:partBuf offset:0 atIndex:1];
                    [ce setBuffer:inc offset:0 atIndex:2];
                    for (int b = 0; b < batch; ++b)
                        [ce dispatchThreads:MTLSizeMake(c.nTotal, 1, 1) threadsPerThreadgroup:MTLSizeMake(advPipe.threadExecutionWidth, 1, 1)];
                    [ce endEncoding];
                    [cmd commit]; [cmd waitUntilCompleted];
                    g += (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
                    done += batch;
                }
                return g;
            };
            auto mismatches = [&](const std::vector<uint32_t> &ref) {
                const uint32_t *st = (const uint32_t *)stBuf.contents;
                size_t bad = 0;
                for (size_t i = 0; i < ref.size(); ++i) bad += (st[i] != ref[i]);
                return bad;
            };
            auto direct = [&](int f) {
                std::vector<uint32_t> d(init.size());
                long long tk = posmod((long long)UNITS_PER_FRAME * f, UNITS);
                for (int i = 0; i < c.nTotal; ++i) {
                    uint32_t kind = parts[i].meta & 3u, sidx = (parts[i].meta >> 6) & 7u;
                    if (kind == 2u) { d[2 * i] = init[2 * i]; d[2 * i + 1] = init[2 * i + 1]; continue; }
                    int n = kind == 1u ? c.nTurns[1] : c.nTurns[sidx];
                    uint32_t mi = (uint32_t)(((long long)n * tk) % UNITS) << MSHIFT, li = (uint32_t)((6LL * tk) % UNITS) << MSHIFT;
                    d[2 * i] = (uint32_t)(((uint64_t)init[2 * i] + mi) % MMOD);
                    d[2 * i + 1] = (uint32_t)(((uint64_t)init[2 * i + 1] + li) % MMOD);
                }
                return d;
            };
            std::string s0 = sha256_hex(init.data(), init.size() * 4);
            // composition: stepping f frames equals the direct map, at several f
            size_t compBad = 0; int at = 0; double gms = 0;
            int marks[] = {1, 37, 450, 899, 900};
            std::string midSha;
            for (int m : marks) {
                gms += step(incF, m - at); at = m;
                compBad += mismatches(direct(m));
                if (m == 450) midSha = sha256_hex(stBuf.contents, init.size() * 4);
            }
            size_t closureBad = mismatches(init);                // 900 frames = one flow period
            std::string s900 = sha256_hex(stBuf.contents, init.size() * 4);
            gms += step(incF, 900);                               // second period: frame 1800
            size_t loopBad = mismatches(init);
            double gback = step(incB, 1800);                      // uncompute all 1800 steps
            size_t uncBad = mismatches(init);
            size_t movers = 0;
            for (int i = 0; i < c.nTotal; ++i) movers += ((parts[i].meta & 3u) != 2u);
            double r6DftErr = 0.0;
            uint64_t r6DftRmuls = 0;
            int r6DftRc = c95_good_thomas_dft_verify(&r6DftErr, &r6DftRmuls);
            double r6ScaleGain = 0.0, r6VarGain = 0.0;
            int r6EntRc = c95_entropy_stratification_verify(&r6ScaleGain, &r6VarGain);

            const int axes840[4] = {3, 5, 7, 8};
            std::vector<double> phaseIn(840 * 2, 0.0), phaseOut(840 * 2, 0.0);
            std::vector<double> samplePts(840, 0.0), sampleMass(840, 1.0 / 840.0);
            for (size_t i = 0; i < 840 && i < (size_t)c.nTotal; ++i) {
                double ph = (double)parts[i].p0 / (double)MMOD;
                double sw = (double)parts[i].l0 / (double)MMOD;
                phaseIn[2 * i] = ph;
                phaseIn[2 * i + 1] = sw;
                samplePts[i] = ph;
            }
            uint64_t sceneDftRmuls = 0;
            int sceneDftRc = c95_good_thomas_dft_4axes_f64(axes840, phaseIn.data(), phaseOut.data(), &sceneDftRmuls);
            double sceneScaleGain = c95_entropy_stratification_scale_gain(samplePts.data(), sampleMass.data(), 840u, 1.0 / 64.0);
            bool r6Ok = (r6DftRc == 0) && (r6EntRc == 0) && (sceneDftRc == 0) &&
                        (sceneScaleGain >= -1e-12) && (sceneScaleGain <= 1.0 + 1e-12);

            printf("{\"gate\": \"interior maps on the integer state\", \"device\": \"%s\", \"lattice_modulus\": %u, \"particles_with_phase_state\": %zu, \"state_words\": %zu,\n"
                   " \"state_sha256_frame_0\": \"%s\",\n \"state_sha256_frame_450\": \"%s\",\n \"state_sha256_frame_900\": \"%s\",\n"
                   " \"composition_mismatches_at_frames_1_37_450_899_900\": %zu,\n \"closure_mismatches_after_900_frames\": %zu,\n"
                   " \"loop_mismatches_after_1800_frames\": %zu,\n \"uncompute_residual_after_1800_reverse_steps\": %zu,\n"
                   " \"forward_steps\": 1800, \"forward_gpu_ms\": %.3f, \"reverse_steps\": 1800, \"reverse_gpu_ms\": %.3f,\n"
                   " \"r6_good_thomas_dft_max_err\": %.3e, \"r6_good_thomas_dft_rmuls\": %llu, \"r6_scene_dft_rmuls\": %llu,\n"
                   " \"r6_entropy_scale_gain\": %.6f, \"r6_scene_scale_gain\": %.6f, \"r6_var_gain\": %.4f, \"r6_kernels_ok\": %s,\n"
                   " \"erased_bits_in_interior\": 0}\n",
                   device.name.UTF8String, MMOD, movers, init.size(), s0.c_str(), midSha.c_str(), s900.c_str(),
                   compBad, closureBad, loopBad, uncBad, gms, gback,
                   r6DftErr, (unsigned long long)r6DftRmuls, (unsigned long long)sceneDftRmuls,
                   r6ScaleGain, sceneScaleGain, r6VarGain, r6Ok ? "true" : "false");
            return (compBad || closureBad || loopBad || uncBad || !r6Ok) ? 1 : 0;
        }

        // ---------------------------------------------------------- render pipelines
        int W = a.width, H = a.height;
        MTLPixelFormat hdrFmt = MTLPixelFormatRGBA16Float;
        auto makeTex = [&](int w, int h, MTLPixelFormat fmt, bool shared) {
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            td.storageMode = shared ? MTLStorageModeShared : MTLStorageModePrivate;
            return [device newTextureWithDescriptor:td];
        };
        id<MTLTexture> hdrTex = makeTex(W, H, hdrFmt, false);
        id<MTLTexture> ldrTex = makeTex(W, H, MTLPixelFormatBGRA8Unorm, true);
        const int NB = 9;
        // Unreal's six bloom lobes (tints 0.3465, 0.138, 0.1176, 0.066, 0.066, 0.061) mapped on the pyramid levels
        const float *bloomW = a.bloomW;
        std::vector<id<MTLTexture>> bl(NB);
        for (int i = 0; i < NB; ++i) bl[i] = makeTex(std::max(1, W >> (i + 1)), std::max(1, H >> (i + 1)), hdrFmt, false);

        auto makePipe = [&](NSString *vs, NSString *fs, MTLPixelFormat fmt, int blend) {
            MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:vs];
            pd.fragmentFunction = [lib newFunctionWithName:fs];
            pd.colorAttachments[0].pixelFormat = fmt;
            MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
            if (blend) { ca.blendingEnabled = YES; ca.rgbBlendOperation = MTLBlendOperationAdd; ca.alphaBlendOperation = MTLBlendOperationAdd; }
            if (blend == 1) {           // alpha over, emissive weighted by its opacity; the target's alpha is the transmittance so far
                ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha; ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                ca.sourceAlphaBlendFactor = MTLBlendFactorZero; ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            } else if (blend == 2) {    // additive
                ca.sourceRGBBlendFactor = MTLBlendFactorOne; ca.destinationRGBBlendFactor = MTLBlendFactorOne;
                ca.sourceAlphaBlendFactor = MTLBlendFactorZero; ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
            } else if (blend == 3) {    // premultiplied layer with transmittance in alpha
                ca.sourceRGBBlendFactor = MTLBlendFactorOne; ca.destinationRGBBlendFactor = MTLBlendFactorSourceAlpha;
                ca.sourceAlphaBlendFactor = MTLBlendFactorZero; ca.destinationAlphaBlendFactor = MTLBlendFactorSourceAlpha;
            } else if (blend == 4) {    // weighted accumulate: dst * constant + src
                ca.sourceRGBBlendFactor = MTLBlendFactorOne; ca.destinationRGBBlendFactor = MTLBlendFactorBlendColor;
                ca.sourceAlphaBlendFactor = MTLBlendFactorZero; ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
            } else if (blend == 5) {    // fractions of a pixel, channel by channel: w <- a + w (1 - a)
                ca.sourceRGBBlendFactor = MTLBlendFactorOne; ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceColor;
                ca.sourceAlphaBlendFactor = MTLBlendFactorOne; ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            }
            NSError *e = nil;
            id<MTLRenderPipelineState> pp = [device newRenderPipelineStateWithDescriptor:pd error:&e];
            if (!pp) { fprintf(stderr, "render pipeline %s: %s\n", fs.UTF8String, e.localizedDescription.UTF8String); exit(1); }
            return pp;
        };
        id<MTLRenderPipelineState> groundPipe = makePipe(@"fs_vs", @"ground_fs", hdrFmt, 0);
        id<MTLRenderPipelineState> ribbonPipe = makePipe(@"ribbon_vs", @"ribbon_fs", hdrFmt, 1);
        MTLPixelFormat covFmt = MTLPixelFormatRG16Float;
        id<MTLTexture> covTex = makeTex(W, H, covFmt, false);     // the core ring: fraction of samples covered, and its own coverage
        id<MTLRenderPipelineState> ringPipe = makePipe(@"ring_vs", @"ring_fs", covFmt, 5);
        id<MTLRenderPipelineState> haloPipe = makePipe(@"ring_vs", @"halo_fs", hdrFmt, 2);
        id<MTLRenderPipelineState> glassPipe = makePipe(@"glass_vs", @"glass_fs", hdrFmt, 3);
        id<MTLRenderPipelineState> blitPipe = makePipe(@"fs_vs", @"blit_fs", hdrFmt, 0);
        id<MTLTexture> groundTex = makeTex(std::max(1, W / 4), std::max(1, H / 4), hdrFmt, false);
        id<MTLRenderPipelineState> brightPipe = makePipe(@"fs_vs", @"bright_fs", hdrFmt, 0);
        id<MTLRenderPipelineState> downPipe = makePipe(@"fs_vs", @"down_fs", hdrFmt, 0);
        id<MTLRenderPipelineState> upPipe = makePipe(@"fs_vs", @"up_fs", hdrFmt, 4);
        id<MTLRenderPipelineState> tonePipe = makePipe(@"fs_vs", @"tone_fs", MTLPixelFormatBGRA8Unorm, 0);
        id<MTLRenderPipelineState> ringTonePipe = makePipe(@"ring_vs", @"ring_tone_fs", MTLPixelFormatBGRA8Unorm, 0);
        // what Unreal draws before the lens: glass with four rays per layer pixel, the disc gather, and the cores through the disc
        id<MTLRenderPipelineState> ringLensPipe = makePipe(@"ring_vs", @"ring_lens_fs", covFmt, 5);
        id<MTLRenderPipelineState> glassLayerPipe = makePipe(@"glass_vs", @"glass_layer_fs", hdrFmt, 3);
        id<MTLRenderPipelineState> gatherPipe = makePipe(@"fs_vs", @"gather_fs", hdrFmt, 0);
        id<MTLTexture> lensTex[2] = {makeTex(std::max(1, W / 2), std::max(1, H / 2), hdrFmt, false),      // the layer before the lens, at 1/2 and 1/4
                                     makeTex(std::max(1, W / 4), std::max(1, H / 4), hdrFmt, false)};
        id<MTLTexture> lensOut[2] = {makeTex(std::max(1, W / 2), std::max(1, H / 2), hdrFmt, false),      // the same layer after the gather
                                     makeTex(std::max(1, W / 4), std::max(1, H / 4), hdrFmt, false)};

        auto pass = [&](id<MTLCommandBuffer> cmd, id<MTLTexture> target, bool clear, double clearAlpha = 1.0) {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = target;
            rp.colorAttachments[0].loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, clearAlpha);
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            return [cmd renderCommandEncoderWithDescriptor:rp];
        };

        // one frame: tables, materialize, ground, rings, ribbons, halos, glass, bloom, tone curve into `target`
        struct LensState { int trails, vessels, glass, layer; } lastLens = {0, 0, 0, 0};    // what the last frame drew before the lens
        auto renderFrame = [&](int f, id<MTLTexture> target) -> id<MTLCommandBuffer> {
            const Camera &cam = cams[f];
            fill_frame(c, rm, cam, f, (float *)uBuf.contents, (uint32_t *)tBuf.contents);
            RenderU *ru = (RenderU *)ruBuf.contents;
            double thx = (cam.fbw * 0.5) / cam.lens, thy = (cam.fbh * 0.5) / cam.lens;
            ru->camPos = simd_make_float4((float)cam.pos[0], (float)cam.pos[1], (float)cam.pos[2], 0);
            ru->right = simd_make_float4((float)cam.right[0], (float)cam.right[1], (float)cam.right[2], (float)(1.0 / thx));
            ru->up = simd_make_float4((float)cam.up[0], (float)cam.up[1], (float)cam.up[2], (float)(1.0 / thy));
            ru->fwd = simd_make_float4((float)cam.fwd[0], (float)cam.fwd[1], (float)cam.fwd[2], (float)(W / (2.0 * thx)));
            ru->p0 = simd_make_float4(a.gain, a.exposure, 0.02f, 400.0f);
            ru->p1 = simd_make_float4(a.bloom, a.bloomThr, a.sat, a.vignette);
            ru->p2 = simd_make_float4(a.slope, (float)W, (float)H, a.grain);
            {   // lens: thin-lens circle of confusion in pixels; shutter: camera at open and close
                ru->lens = simd_make_float4(0.0f, (float)cam.focus, a.soft, a.kernelCap);
                const Camera &cp = cams[f > 0 ? f - 1 : std::min(nCam - 1, 1799)];
                const Camera &cn = cams[f + 1 < nCam ? f + 1 : 1];
                double h = 0.5 * a.shutter;
                auto mix = [&](const Camera &o, simd_float4 *P, simd_float4 *R, simd_float4 *Uv, simd_float4 *F) {
                    double pp[3], ff[3], rr2[3], uu[3], lf = 0, lr = 0, lu = 0;
                    for (int i = 0; i < 3; ++i) {
                        pp[i] = cam.pos[i] + h * (o.pos[i] - cam.pos[i]);
                        ff[i] = cam.fwd[i] + h * (o.fwd[i] - cam.fwd[i]); lf += ff[i] * ff[i];
                        rr2[i] = cam.right[i] + h * (o.right[i] - cam.right[i]); lr += rr2[i] * rr2[i];
                        uu[i] = cam.up[i] + h * (o.up[i] - cam.up[i]); lu += uu[i] * uu[i];
                    }
                    lf = sqrt(lf); lr = sqrt(lr); lu = sqrt(lu);
                    *P = simd_make_float4((float)pp[0], (float)pp[1], (float)pp[2], 0);
                    *F = simd_make_float4((float)(ff[0] / lf), (float)(ff[1] / lf), (float)(ff[2] / lf), 0);
                    *R = simd_make_float4((float)(rr2[0] / lr), (float)(rr2[1] / lr), (float)(rr2[2] / lr), (float)(1.0 / thx));
                    *Uv = simd_make_float4((float)(uu[0] / lu), (float)(uu[1] / lu), (float)(uu[2] / lu), (float)(1.0 / thy));
                };
                mix(cp, &ru->aPos, &ru->aRight, &ru->aUp, &ru->aFwd);
                mix(cn, &ru->bPos, &ru->bRight, &ru->bUp, &ru->bFwd);
            }
            const float coreCol[3] = {76.0f * 1.0f, 76.0f * 0.93f, 76.0f * 0.78f};
            ru->ring = simd_make_float4(coreCol[0], coreCol[1], coreCol[2], a.resolve);
            ru->ringp = simd_make_float4(a.shutterSamples, (float)(CORE_TUBE / SLEEVE_TUBE), 4095.0f, (float)RING_TRAILS);

            // Unreal's lens rule (r.Translucency.AutoBeforeDOF, default 0.5): a translucent mesh whose bounds centre lies deeper
            // along the view than twice the focus distance is drawn before depth of field.  The trails are one mesh centred on
            // the ring; a vessel's core, sleeve and shell centre on the vessel; a channel's glass centres on its chord.
            const double zGround = -1.30;
            double cocK;
            {
                double fm = cam.lens / 1000.0;
                cocK = a.lensScale * fm * fm / (cam.fstop * (cam.focus - fm)) / (cam.fbw / 1000.0) * W;    // circle of confusion at infinity, px
            }
            auto groundCoc = [&](double qx, double qy) {        // of the ground behind the screen point (qx, qy) in [-1, 1], px
                double dz = cam.fwd[2] + cam.right[2] * qx * thx + cam.up[2] * qy * thy;
                double h = zGround - cam.pos[2];
                double zg = (dz < -1e-6 && h < 0.0) ? h / dz : 1e9;
                return cocK * fabs(zg - cam.focus) / zg;
            };
            bool trailsB = false, shellB[12] = {false}, chanBf[12] = {false};
            int maskB = 0, nGlassB = 0, mB = 2;
            if (a.lensOn > 0.5f) {
                const double lim = 2.0 * cam.focus;
                auto depth = [&](double x, double y, double z) {
                    return (x - cam.pos[0]) * cam.fwd[0] + (y - cam.pos[1]) * cam.fwd[1] + (z - cam.pos[2]) * cam.fwd[2];
                };
                trailsB = depth(0.00334, 0.00032, 0.0) > lim;
                for (int j = 0; a.stage && j < NV; ++j) {
                    int j1 = (j + 1) % NV;
                    double x0 = c.rRing * cos(c.phi[j]), y0 = c.rRing * sin(c.phi[j]);
                    double x1 = c.rRing * cos(c.phi[j1]), y1 = c.rRing * sin(c.phi[j1]);
                    if (depth(x0, y0, 0.0) > lim) { shellB[j] = true; maskB |= 1 << j; ++nGlassB; }                 // vessel j: core, sleeve, shell
                    if (depth(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0) > lim) { chanBf[j] = true; ++nGlassB; }        // the channel from j to its neighbour
                }
                // the layer at 1/4 the size where the least circle of confusion on the screen leaves the disc something to do
                double cocMin = 1e9;
                for (int iy = 0; iy <= 32; ++iy)
                    for (int ix = -1; ix <= 1; ++ix) cocMin = std::min(cocMin, groundCoc((double)ix, -1.0 + iy / 16.0));
                mB = cocMin >= a.lensQuarter ? 4 : 2;
            }
            const bool anyB = trailsB || maskB != 0 || nGlassB != 0;
            const int li = mB == 4 ? 1 : 0;
            lastLens = {trailsB ? 1 : 0, maskB, nGlassB, anyB ? mB : 0};
            // A layer pixel is m wide: its box adds (m^2 - 1) / 12 px^2 to the pixel kernel, and reading the layer back linearly
            // adds u (3/4 at m = 2, 11/4 at m = 4).  Unreal's own half-size gather adds 1/4 + 3/4.  The disc gives up the rest.
            const double layerUp = mB == 4 ? 2.75 : 0.75;
            const double layerVar = a.lensKernel * (mB * mB - 1) / 12.0;
            const float layerSig = (float)sqrt((double)a.soft * a.soft + layerVar);
            ru->dof = simd_make_float4((float)cocK, (float)zGround, (float)mB, (float)(16.0 * (layerVar + layerUp - a.lensRound)));
            RenderU *rr = (RenderU *)ruRingBuf.contents;        // rings and sleeves after the lens
            *rr = *ru;
            rr->p0.x = 1.0f;
            rr->ringp.z = (float)(4095 & ~maskB);
            rr->dof.x = 0.0f;
            RenderU *rl = (RenderU *)ruLensBuf.contents;        // sleeves before the lens, at the layer's pixel
            *rl = *ru;
            rl->p0.x = 1.0f;
            rl->ringp.z = (float)maskB;
            rl->lens.z = layerSig;
            rl->dof.x = 0.0f;
            RenderU *ry = (RenderU *)ruLayerBuf.contents;       // trails before the lens, at the layer's pixel
            *ry = *ru;
            ry->lens.z = layerSig;
            RenderU *rc = (RenderU *)ruCoreBuf.contents;        // cores before the lens: full size, through the disc (dof.x > 0)
            *rc = *ru;
            rc->p0.x = 1.0f;
            rc->ringp.z = (float)maskB;
            if (a.stage) {
                const float haloCol[3] = {2.0f * 2.2f * 1.0f, 2.0f * 2.2f * 0.34f, 2.0f * 2.2f * 0.02f};
                fill_rings(c, cam, (TrailPoint *)ringBuf.contents, CORE_TUBE, coreCol);
                fill_rings(c, cam, (TrailPoint *)haloBuf.contents, SLEEVE_TUBE, haloCol);
                StageU *su = (StageU *)suBuf.contents;
                fill_stage(c, rm, cam, f, a, su);
                for (int j = 0; j < NV; ++j) { su->chanB[j].z = shellB[j] ? 1.0f : 0.0f; su->chanB[j].w = chanBf[j] ? 1.0f : 0.0f; }
            }
            const float pickAfter[4] = {0.0f, 0.0f, 0.0f, 0.0f}, pickBefore[4] = {1.0f, 0.0f, 0.0f, 0.0f};

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            encodeMaterialize(cmd);
            if (a.stage) {      // the ground is smooth: shade it at quarter resolution
                id<MTLRenderCommandEncoder> ge = pass(cmd, groundTex, true);
                [ge setRenderPipelineState:groundPipe];
                [ge setFragmentBuffer:suBuf offset:0 atIndex:0];
                [ge drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [ge endEncoding];
            }
            {   // the core ring's sample fraction, in its own target
                id<MTLRenderCommandEncoder> ce = pass(cmd, covTex, true, 0.0);
                [ce setCullMode:MTLCullModeNone];
                if (a.stage) {
                    [ce setRenderPipelineState:ringPipe];
                    [ce setVertexBuffer:ringBuf offset:0 atIndex:0];
                    [ce setVertexBuffer:ruRingBuf offset:0 atIndex:1];
                    [ce setFragmentBuffer:ruRingBuf offset:0 atIndex:1];
                    [ce drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:22 instanceCount:nRingTrails];
                }
                [ce endEncoding];
            }
            if (anyB) {
                // the layer before the lens at 1/mB the size: the ground, then what Unreal draws there in its order
                // (trails, sleeves, glass); its alpha ends as what it lets through
                id<MTLRenderCommandEncoder> be = pass(cmd, lensTex[li], true);
                [be setCullMode:MTLCullModeNone];
                if (a.stage) {
                    [be setRenderPipelineState:blitPipe];
                    [be setFragmentTexture:groundTex atIndex:0];
                    [be drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                if (trailsB) {
                    [be setRenderPipelineState:ribbonPipe];
                    [be setVertexBuffer:ptBuf offset:0 atIndex:0];
                    [be setVertexBuffer:ruLayerBuf offset:0 atIndex:1];
                    [be setFragmentBuffer:ruLayerBuf offset:0 atIndex:1];
                    [be drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:22 instanceCount:c.nTotal];
                }
                if (a.stage && maskB) {
                    [be setRenderPipelineState:haloPipe];
                    [be setVertexBuffer:haloBuf offset:0 atIndex:0];
                    [be setVertexBuffer:ruLensBuf offset:0 atIndex:1];
                    [be setFragmentBuffer:ruLensBuf offset:0 atIndex:1];
                    [be drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:22 instanceCount:nRingTrails];
                }
                if (a.stage && nGlassB) {
                    const float lay[4] = {1.0f / (float)lensTex[li].width, 1.0f / (float)lensTex[li].height, 0.0f, 0.0f};
                    [be setRenderPipelineState:glassLayerPipe];
                    [be setVertexBuffer:suBuf offset:0 atIndex:0];
                    [be setVertexBytes:pickBefore length:sizeof(pickBefore) atIndex:2];
                    [be setFragmentBuffer:suBuf offset:0 atIndex:0];
                    [be setFragmentBytes:lay length:sizeof(lay) atIndex:2];
                    [be drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:24];
                }
                [be endEncoding];
                // Unreal's depth of field on that layer
                id<MTLRenderCommandEncoder> ge = pass(cmd, lensOut[li], true);
                [ge setCullMode:MTLCullModeNone];
                [ge setRenderPipelineState:gatherPipe];
                [ge setFragmentBuffer:ruLayerBuf offset:0 atIndex:1];
                [ge setFragmentTexture:lensTex[li] atIndex:0];
                [ge drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [ge endEncoding];
                if (a.stage && maskB) {     // the cores before the lens join the cover target, behind what the gathered layer lets through
                    id<MTLRenderCommandEncoder> ke = pass(cmd, covTex, false);
                    [ke setCullMode:MTLCullModeNone];
                    [ke setRenderPipelineState:ringLensPipe];
                    [ke setVertexBuffer:ringBuf offset:0 atIndex:0];
                    [ke setVertexBuffer:ruCoreBuf offset:0 atIndex:1];
                    [ke setFragmentBuffer:ruCoreBuf offset:0 atIndex:1];
                    [ke setFragmentTexture:lensOut[li] atIndex:0];
                    [ke drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:22 instanceCount:nRingTrails];
                    [ke endEncoding];
                }
            }
            id<MTLRenderCommandEncoder> re = pass(cmd, hdrTex, true);          // alpha starts at one: nothing over the ring yet
            [re setCullMode:MTLCullModeNone];
            if (anyB || a.stage) {      // under everything drawn after the lens: the gathered layer, or the ground alone
                [re setRenderPipelineState:blitPipe];
                [re setFragmentTexture:(anyB ? lensOut[li] : groundTex) atIndex:0];
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            if (!trailsB) {
                [re setRenderPipelineState:ribbonPipe];
                [re setVertexBuffer:ptBuf offset:0 atIndex:0];
                [re setVertexBuffer:ruBuf offset:0 atIndex:1];
                [re setFragmentBuffer:ruBuf offset:0 atIndex:1];
                [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:22 instanceCount:c.nTotal];
            }
            if (a.stage) {
                [re setRenderPipelineState:haloPipe];
                [re setVertexBuffer:haloBuf offset:0 atIndex:0];
                [re setVertexBuffer:ruRingBuf offset:0 atIndex:1];
                [re setFragmentBuffer:ruRingBuf offset:0 atIndex:1];
                [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:22 instanceCount:nRingTrails];
                [re setRenderPipelineState:glassPipe];
                [re setVertexBuffer:suBuf offset:0 atIndex:0];
                [re setVertexBytes:pickAfter length:sizeof(pickAfter) atIndex:2];
                [re setFragmentBuffer:suBuf offset:0 atIndex:0];
                [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:24];
            }
            [re endEncoding];

            // bloom: thresholded source, pyramid down, weighted pyramid up
            auto fs = [&](id<MTLRenderPipelineState> pp, id<MTLTexture> tgt, id<MTLTexture> s0, id<MTLTexture> s1, bool clear, float dstW, float srcW) {
                id<MTLRenderCommandEncoder> e2 = pass(cmd, tgt, clear);
                [e2 setRenderPipelineState:pp];
                [e2 setFragmentTexture:s0 atIndex:0];
                if (s1) [e2 setFragmentTexture:s1 atIndex:1];
                [e2 setFragmentBuffer:ruBuf offset:0 atIndex:1];
                simd_float4 kk = simd_make_float4(srcW, 0, 0, 0);
                [e2 setFragmentBytes:&kk length:sizeof(kk) atIndex:2];
                [e2 setBlendColorRed:dstW green:dstW blue:dstW alpha:1.0f];
                [e2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e2 endEncoding];
            };
            fs(brightPipe, bl[0], hdrTex, covTex, true, 0, 1);
            for (int i = 1; i < NB; ++i) fs(downPipe, bl[i], bl[i - 1], nil, true, 0, 1);
            for (int i = NB - 1; i >= 1; --i) fs(upPipe, bl[i - 1], bl[i], nil, false, bloomW[i - 1], i == NB - 1 ? bloomW[NB - 1] : 1.0f);
            {   // tone pass: every pixel through the film curve, then the ring's pixels again with their two classes of samples
                id<MTLRenderCommandEncoder> te = pass(cmd, target, true);
                [te setCullMode:MTLCullModeNone];
                [te setRenderPipelineState:tonePipe];
                [te setFragmentTexture:hdrTex atIndex:0];
                [te setFragmentTexture:bl[0] atIndex:1];
                [te setFragmentBuffer:ruBuf offset:0 atIndex:1];
                [te drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (a.stage) {
                    [te setRenderPipelineState:ringTonePipe];
                    [te setFragmentTexture:covTex atIndex:2];
                    [te setVertexBuffer:ringBuf offset:0 atIndex:0];
                    [te setVertexBuffer:ruRingBuf offset:0 atIndex:1];
                    [te setFragmentBuffer:ruRingBuf offset:0 atIndex:1];
                    [te drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:22 instanceCount:nRingTrails];
                    if (maskB) {    // the cores before the lens, on their wider quads
                        [te setVertexBuffer:ruCoreBuf offset:0 atIndex:1];
                        [te setFragmentBuffer:ruCoreBuf offset:0 atIndex:1];
                        [te drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:22 instanceCount:nRingTrails];
                    }
                }
                [te endEncoding];
            }
            return cmd;
        };

        if (a.mode == "frames") {
            std::vector<uint8_t> pix((size_t)W * H * 4);
            printf("{\"device\": \"%s\", \"metal_compile_s\": %.3f, \"size\": [%d, %d], \"cut\": \"%s\", \"trails\": %d, \"points\": %zu, \"stage\": %d, \"frames\": [\n",
                   device.name.UTF8String, compileS, W, H, a.cut.c_str(), c.nTotal, nPts, a.stage);
            bool first = true;
            for (int f : a.frames) {
                if (f < 0 || f >= nCam) continue;
                std::vector<double> gpu, wall;
                for (int r = 0; r < std::max(1, a.repeat); ++r) {
                    double w0 = now_s();
                    id<MTLCommandBuffer> cmd = renderFrame(f, ldrTex);
                    [cmd commit]; [cmd waitUntilCompleted];
                    wall.push_back((now_s() - w0) * 1e3);
                    gpu.push_back((cmd.GPUEndTime - cmd.GPUStartTime) * 1e3);
                }
                [ldrTex getBytes:pix.data() bytesPerRow:(NSUInteger)W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
                char name[512]; snprintf(name, sizeof(name), "%s/engine_%s_%04d.png", a.out.c_str(), a.cut.c_str(), f);
                if (a.png) write_png(name, pix.data(), W, H);
                std::sort(gpu.begin(), gpu.end()); std::sort(wall.begin(), wall.end());
                printf("%s  {\"frame\": %d, \"gpu_ms_median\": %.3f, \"gpu_ms_min\": %.3f, \"wall_ms_median\": %.3f, \"runs\": %zu, \"pixels_sha256\": \"%s\", "
                       "\"before_lens\": {\"trails\": %d, \"vessel_mask\": %d, \"glass_objects\": %d, \"layer_scale\": %d}}",
                       first ? "" : ",\n", f, gpu[gpu.size() / 2], gpu[0], wall[wall.size() / 2], gpu.size(), sha256_hex(pix.data(), pix.size()).c_str(),
                       lastLens.trails, lastLens.vessels, lastLens.glass, lastLens.layer);
                first = false;
                fflush(stdout);
            }
            printf("\n]}\n");
            return 0;
        }

        if (a.mode == "film") {
            if (a.movie.empty()) { fprintf(stderr, "film mode needs --movie FILE\n"); return 2; }
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:a.movie.c_str()]];
            [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
            AVAssetWriter *writer = [[AVAssetWriter alloc] initWithURL:url fileType:AVFileTypeMPEG4 error:&err];
            if (!writer) { fprintf(stderr, "asset writer: %s\n", err.localizedDescription.UTF8String); return 1; }
            bool hevc = a.codec != "h264";
            NSDictionary *comp = hevc
                ? @{AVVideoAverageBitRateKey: @(a.bitrateMbps * 1000000), AVVideoExpectedSourceFrameRateKey: @30, AVVideoMaxKeyFrameIntervalKey: @30}
                : @{AVVideoAverageBitRateKey: @(a.bitrateMbps * 1000000), AVVideoExpectedSourceFrameRateKey: @30, AVVideoMaxKeyFrameIntervalKey: @30,
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel};
            NSDictionary *vs = @{AVVideoCodecKey: hevc ? AVVideoCodecTypeHEVC : AVVideoCodecTypeH264,
                                 AVVideoWidthKey: @(W), AVVideoHeightKey: @(H),
                                 AVVideoColorPropertiesKey: @{AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                                              AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                                              AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2},
                                 AVVideoCompressionPropertiesKey: comp};
            AVAssetWriterInput *input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:vs];
            input.expectsMediaDataInRealTime = NO;
            NSDictionary *pba = @{(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
                                  (id)kCVPixelBufferWidthKey: @(W), (id)kCVPixelBufferHeightKey: @(H),
                                  (id)kCVPixelBufferMetalCompatibilityKey: @YES, (id)kCVPixelBufferIOSurfacePropertiesKey: @{}};
            AVAssetWriterInputPixelBufferAdaptor *adaptor = [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input sourcePixelBufferAttributes:pba];
            [writer addInput:input];
            if (![writer startWriting]) { fprintf(stderr, "startWriting: %s\n", writer.error.localizedDescription.UTF8String); return 1; }
            [writer startSessionAtSourceTime:kCMTimeZero];
            CVMetalTextureCacheRef cache = NULL;
            CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, device, NULL, &cache);

            std::vector<std::string> digests;
            std::vector<double> gpuMs;
            std::vector<LensState> lensLog;
            double renderWait = 0, appendWait = 0, hashS = 0;
            double t0 = now_s();
            int outIndex = 0;
            for (int f : a.frames) {
                if (f < 0 || f >= nCam) continue;
                CVPixelBufferRef pb = NULL;
                while (!adaptor.pixelBufferPool) usleep(1000);
                CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, adaptor.pixelBufferPool, &pb);
                if (!pb) { fprintf(stderr, "no pixel buffer\n"); return 1; }
                CVMetalTextureRef mt = NULL;
                CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, NULL, MTLPixelFormatBGRA8Unorm, W, H, 0, &mt);
                id<MTLTexture> target = CVMetalTextureGetTexture(mt);
                double r0 = now_s();
                id<MTLCommandBuffer> cmd = renderFrame(f, target);
                lensLog.push_back(lastLens);
                [cmd commit]; [cmd waitUntilCompleted];
                renderWait += now_s() - r0;
                gpuMs.push_back((cmd.GPUEndTime - cmd.GPUStartTime) * 1e3);
                if (a.digest) {
                    double h0 = now_s();
                    CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
                    const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(pb);
                    size_t bpr = CVPixelBufferGetBytesPerRow(pb);
                    CC_SHA256_CTX ctx; CC_SHA256_Init(&ctx);
                    if (bpr == (size_t)W * 4) CC_SHA256_Update(&ctx, base, (CC_LONG)((size_t)W * 4 * H));
                    else for (int y = 0; y < H; ++y) CC_SHA256_Update(&ctx, base + (size_t)y * bpr, (CC_LONG)((size_t)W * 4));
                    unsigned char hh[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(hh, &ctx);
                    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
                    char hs[65]; for (int i = 0; i < 32; ++i) snprintf(hs + 2 * i, 3, "%02x", hh[i]);
                    digests.push_back(hs);
                    hashS += now_s() - h0;
                }
                double a0 = now_s();
                while (!input.readyForMoreMediaData) usleep(500);
                if (![adaptor appendPixelBuffer:pb withPresentationTime:CMTimeMake(outIndex, 30)]) {
                    fprintf(stderr, "append failed at frame %d: %s\n", f, writer.error.localizedDescription.UTF8String); return 1;
                }
                appendWait += now_s() - a0;
                CFRelease(mt); CVPixelBufferRelease(pb);
                ++outIndex;
                if (outIndex % 300 == 0) { fprintf(stderr, "frame %d of %zu, %.1f s\n", outIndex, a.frames.size(), now_s() - t0); }
            }
            double tRender = now_s() - t0;
            [input markAsFinished];
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            double tTotal = now_s() - t0;
            if (writer.status != AVAssetWriterStatusCompleted) { fprintf(stderr, "writer failed: %s\n", writer.error.localizedDescription.UTF8String); return 1; }

            // Merkle root over the frame digests (SHA-256 of concatenated pairs, odd leaf carried up)
            std::string root;
            if (!digests.empty()) {
                std::vector<std::vector<unsigned char>> lvl;
                for (auto &d : digests) {
                    std::vector<unsigned char> b(32);
                    for (int i = 0; i < 32; ++i) { unsigned int v; sscanf(d.c_str() + 2 * i, "%2x", &v); b[i] = (unsigned char)v; }
                    lvl.push_back(b);
                }
                while (lvl.size() > 1) {
                    std::vector<std::vector<unsigned char>> nx;
                    for (size_t i = 0; i < lvl.size(); i += 2) {
                        if (i + 1 == lvl.size()) { nx.push_back(lvl[i]); break; }
                        unsigned char cat[64]; memcpy(cat, lvl[i].data(), 32); memcpy(cat + 32, lvl[i + 1].data(), 32);
                        std::vector<unsigned char> h(32); CC_SHA256(cat, 64, h.data());
                        nx.push_back(h);
                    }
                    lvl.swap(nx);
                }
                char hs[65]; for (int i = 0; i < 32; ++i) snprintf(hs + 2 * i, 3, "%02x", lvl[0][i]);
                root = hs;
            }
            std::vector<double> g = gpuMs; std::sort(g.begin(), g.end());
            double gsum = 0; for (double v : g) gsum += v;
            NSDictionary *attr = [[NSFileManager defaultManager] attributesOfItemAtPath:url.path error:nil];
            NSMutableString *js = [NSMutableString string];
            [js appendFormat:@"{\n \"result\": \"softspace film read-out\",\n \"device\": \"%s\",\n \"cut\": \"%s\",\n \"size\": [%d, %d],\n \"frames\": %d,\n \"first_frame\": %d,\n \"last_frame\": %d,\n",
                device.name.UTF8String, a.cut.c_str(), W, H, outIndex, a.frames.front(), a.frames.back()];
            [js appendFormat:@" \"trails\": %d,\n \"points_per_frame\": %zu,\n \"stage\": %d,\n \"lattice_modulus\": %u,\n \"shader_spec_sha256\": \"%s\",\n", c.nTotal, nPts, a.stage, MMOD, specSha.c_str()];
            [js appendFormat:@" \"render_and_encode_wall_s\": %.3f,\n \"wall_s_including_file_finish\": %.3f,\n \"frames_per_second\": %.3f,\n \"film_seconds\": %.3f,\n",
                tRender, tTotal, outIndex / tTotal, outIndex / 30.0];
            [js appendFormat:@" \"gpu_ms_per_frame\": {\"sum\": %.1f, \"median\": %.3f, \"min\": %.3f, \"p95\": %.3f, \"max\": %.3f},\n",
                gsum, g[g.size() / 2], g.front(), g[(size_t)(g.size() * 0.95)], g.back()];
            [js appendFormat:@" \"wall_split_s\": {\"render_submit_and_wait\": %.3f, \"frame_digests\": %.3f, \"encoder_append_wait\": %.3f},\n", renderWait, hashS, appendWait];
            {
                int nTrails = 0, nAny = 0, nHalf = 0, nQuarter = 0;
                for (auto &l : lensLog) { nTrails += l.trails; nAny += l.layer ? 1 : 0; nHalf += l.layer == 2; nQuarter += l.layer == 4; }
                [js appendFormat:@" \"before_lens\": {\"rule\": \"bounds centre deeper than twice the focus distance\", \"frames_with_trails\": %d, \"frames_with_anything\": %d, \"frames_half_layer\": %d, \"frames_quarter_layer\": %d},\n",
                    nTrails, nAny, nHalf, nQuarter];
            }
            [js appendFormat:@" \"encode\": {\"codec\": \"%s\", \"hardware\": \"VideoToolbox\", \"target_mbps\": %d, \"file\": \"%s\", \"bytes\": %llu},\n",
                hevc ? "hevc" : "h264", a.bitrateMbps, a.movie.c_str(), [attr fileSize]];
            [js appendFormat:@" \"frame_digest\": \"sha256 of the BGRA8 pixels of each frame before encoding\",\n \"frame_digest_merkle_root\": \"%s\",\n \"first_frame_sha256\": \"%s\",\n \"last_frame_sha256\": \"%s\"\n}\n",
                root.c_str(), digests.empty() ? "" : digests.front().c_str(), digests.empty() ? "" : digests.back().c_str()];
            printf("%s", js.UTF8String);
            if (!a.receipt.empty()) {
                [js writeToFile:[NSString stringWithUTF8String:a.receipt.c_str()] atomically:YES encoding:NSUTF8StringEncoding error:nil];
                if (!digests.empty()) {
                    std::string dp = a.receipt + ".frames.txt";
                    FILE *fo = fopen(dp.c_str(), "w");
                    for (size_t i = 0; i < digests.size(); ++i) fprintf(fo, "%04d %s\n", a.frames[i], digests[i].c_str());
                    fclose(fo);
                }
                {   // per frame: trails before the lens, vessel bit mask, glass objects before the lens, layer scale
                    std::string lp = a.receipt + ".lens.txt";
                    FILE *fo = fopen(lp.c_str(), "w");
                    for (size_t i = 0; i < lensLog.size(); ++i)
                        fprintf(fo, "%04d %d %d %d %d\n", a.frames[i], lensLog[i].trails, lensLog[i].vessels, lensLog[i].glass, lensLog[i].layer);
                    fclose(fo);
                }
            }
            return 0;
        }
        fprintf(stderr, "unknown mode %s\n", a.mode.c_str());
        return 2;
    }
}
