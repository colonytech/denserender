// WGSL port of softspace_film.mm (kMetalBody) — line-by-line specification match.

const TWO_PI: f32 = 6.283185307179586;
const PI_F: f32 = 3.141592653589793;
const INV_LN10: f32 = 0.4342944819032518;
const MMOD: u32 = 1474560000u;
const TAB_DIV: u32 = 90000u;
const TAB_N: u32 = 16384u;
const RV: f32 = 1.60;
const HV: f32 = 0.96;
const TPS: f32 = 2.4;
const OSW: f32 = 0.5235987755982988;

const U_BSWIRL: u32 = 0u;
const U_BBRIGHT: u32 = 132u;
const U_STAB: u32 = 264u;
const U_SLABEXT: u32 = 348u;
const U_CAMDIRX: u32 = 360u;
const U_CAMDIRY: u32 = 372u;
const U_CN: u32 = 384u;
const U_SN: u32 = 396u;
const U_CHFN: u32 = 408u;
const U_CHDISP: u32 = 540u;
const U_CHTX: u32 = 672u;
const U_CHTY: u32 = 684u;
const U_RADT: u32 = 696u;
const U_LUMT: u32 = 707u;
const U_CHRADT: u32 = 718u;
const U_CHLUMT: u32 = 729u;
const U_SHELLA: u32 = 740u;
const U_HUE: u32 = 745u;
const U_OK: u32 = 752u;
const U_SCAL: u32 = 788u;

const S_LOOP2: u32 = 0u;
const S_DETAILW: u32 = 1u;
const S_RRING: u32 = 2u;
const S_TINTK: u32 = 3u;
const S_GLINT: u32 = 4u;
const S_CAPPX: u32 = 5u;
const S_TWINA: u32 = 6u;
const S_TWINSC: u32 = 7u;
const S_CAMX: u32 = 8u;
const S_CAMY: u32 = 9u;
const S_CAMZ: u32 = 10u;
const S_GIN: u32 = 11u;
const S_HEROCX: u32 = 12u;
const S_HEROCY: u32 = 13u;
const S_CHLSPAN: u32 = 14u;
const S_CHSSTART: u32 = 15u;

const T_MSTEP: u32 = 0u;
const T_LSTEP: u32 = 55u;

struct Particle {
    p0: u32,
    l0: u32,
    pmeta: u32,
    rad: f32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
};

// Exact 40-byte packed layout matching Metal's packed_float3 TrailPoint
struct Point {
    px: f32,
    py: f32,
    pz: f32,
    opac: f32,
    sx: f32,
    sy: f32,
    sz: f32,
    cr: f32,
    cg: f32,
    cb: f32,
};

struct RenderU {
    camPos: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    lens: vec4<f32>,
    aPos: vec4<f32>,
    aRight: vec4<f32>,
    aUp: vec4<f32>,
    aFwd: vec4<f32>,
    bPos: vec4<f32>,
    bRight: vec4<f32>,
    bUp: vec4<f32>,
    bFwd: vec4<f32>,
    ring: vec4<f32>,
    ringp: vec4<f32>,
    dof: vec4<f32>,
};

struct StageU {
    camPos: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    vessel: array<vec4<f32>, 12>,
    chanA: array<vec4<f32>, 12>,
    chanB: array<vec4<f32>, 12>,
    order: array<vec4<f32>, 3>,
    params: vec4<f32>,
};

fn addmod(a: u32, b: u32) -> u32 {
    let s = a + b;
    return select(s, s - MMOD, s >= MMOD);
}

fn safe_pow(x: f32, y: f32) -> f32 {
    return select(pow(x, y), 0.0, x <= 0.0);
}

fn safe_pow3(v: vec3<f32>, y: f32) -> vec3<f32> {
    return vec3<f32>(safe_pow(v.x, y), safe_pow(v.y, y), safe_pow(v.z, y));
}

fn log10_f32(x: f32) -> f32 {
    return log(x) * INV_LN10;
}

fn log10_vec3(v: vec3<f32>) -> vec3<f32> {
    return log(v) * INV_LN10;
}

// ------------------------------------------------------------------ advance compute (G1 state gate)
@group(0) @binding(0) var<storage, read_write> adv_state: array<u32>;
@group(0) @binding(1) var<storage, read> adv_parts: array<Particle>;
@group(0) @binding(2) var<storage, read> adv_inc: array<u32>;

@compute @workgroup_size(64)
fn advance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= arrayLength(&adv_parts)) {
        return;
    }
    let pmeta = adv_parts[tid].pmeta;
    let kind = pmeta & 3u;
    let sidx = (pmeta >> 6u) & 7u;
    if (kind == 2u) {
        return;
    }
    let mi = select(adv_inc[sidx], adv_inc[1u], kind == 1u);
    adv_state[2u * tid] = addmod(adv_state[2u * tid], mi);
    adv_state[2u * tid + 1u] = addmod(adv_state[2u * tid + 1u], adv_inc[5u]);
}

// ------------------------------------------------------------------ materialize compute
@group(0) @binding(0) var<storage, read> mat_parts: array<Particle>;
@group(0) @binding(1) var<storage, read> mat_tab: array<f32>;
@group(0) @binding(2) var<storage, read> mat_U: array<f32>;
@group(0) @binding(3) var<storage, read> mat_T: array<u32>;
@group(0) @binding(4) var<storage, read_write> mat_out: array<Point>;

fn phase_cs(P: u32, row: u32) -> vec2<f32> {
    let idx = P / TAB_DIV;
    let rem = P - idx * TAB_DIV;
    let fr = f32(rem) * (1.0 / 90000.0);
    let g0 = mat_tab[row * TAB_N + idx];
    let g1 = mat_tab[row * TAB_N + ((idx + 1u) & (TAB_N - 1u))];
    let g = g0 + (g1 - g0) * fr;
    var turn = (f32(idx) + fr) * (1.0 / 16384.0);
    turn = select(turn, turn - 1.0, turn >= 0.5);
    let th = turn * TWO_PI + g;
    return vec2<f32>(cos(th), sin(th));
}

fn lattice_angle(L: u32) -> f32 {
    let s = select(i32(L), i32(L) - i32(MMOD), L >= (MMOD >> 1u));
    return f32(s) * (TWO_PI / 1474560000.0);
}

fn mul3_u(off: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        mat_U[off + 0u] * v.x + mat_U[off + 1u] * v.y + mat_U[off + 2u] * v.z,
        mat_U[off + 3u] * v.x + mat_U[off + 4u] * v.y + mat_U[off + 5u] * v.z,
        mat_U[off + 6u] * v.x + mat_U[off + 7u] * v.y + mat_U[off + 8u] * v.z
    );
}

fn pack_point(pos: vec3<f32>, opac: f32, side: vec3<f32>, col: vec3<f32>) -> Point {
    return Point(pos.x, pos.y, pos.z, opac, side.x, side.y, side.z, col.x, col.y, col.z);
}

@compute @workgroup_size(64)
fn materialize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= arrayLength(&mat_parts)) {
        return;
    }
    let p = mat_parts[tid];
    let kind = p.pmeta & 3u;
    let vessel = (p.pmeta >> 2u) & 15u;
    let sidx = (p.pmeta >> 6u) & 7u;
    let chan = (p.pmeta >> 9u) & 7u;

    let rr = mat_U[U_SCAL + S_RRING];
    let cam = vec3<f32>(mat_U[U_SCAL + S_CAMX], mat_U[U_SCAL + S_CAMY], mat_U[U_SCAL + S_CAMZ]);
    let detailW = mat_U[U_SCAL + S_DETAILW];

    if (kind == 3u && detailW <= 0.0) {
        let zero_pt = pack_point(vec3<f32>(rr, 0.0, 0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0));
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            mat_out[tid * 11u + k] = zero_pt;
        }
        return;
    }

    var pos: array<vec3<f32>, 11>;
    var col: array<vec3<f32>, 11>;
    var rad: array<f32, 11>;
    var opac: array<f32, 11>;

    if (kind == 0u || kind == 3u) {
        let a = mat_U[U_SHELLA + sidx];
        let cn = mat_U[U_CN + vessel];
        let sn = mat_U[U_SN + vessel];
        let cdx = mat_U[U_CAMDIRX + vessel];
        let cdy = mat_U[U_CAMDIRY + vessel];
        let se = mat_U[U_SLABEXT + vessel];
        let tintw = mat_U[U_SCAL + S_TINTK] * mat_U[U_STAB + vessel * 7u + chan];
        let htarget = mat_U[U_HUE + chan];
        let shimmer = p.a * (0.85 + 0.15 * sin(mat_U[U_SCAL + S_LOOP2] + p.b));
        let mult = select(1.0, detailW, kind == 3u);

        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let P = addmod(p.p0, mat_T[T_MSTEP + sidx * 11u + k]);
            let cs = phase_cs(P, sidx);
            let u = 0.5 - a * cs.x;
            let su = sqrt(u);
            let w = a * cs.y / su;
            let L = addmod(p.l0, mat_T[T_LSTEP + k]);
            let lam = lattice_angle(L) + mat_U[U_BSWIRL + vessel * 11u + k];
            let sl = sin(lam);
            let cl = cos(lam);
            let X = su * sl;
            let Y = su * cl;
            let xl = RV * X;
            let yl = RV * Y;
            let zl = HV * w;
            let vzh = 1.0 - 2.0 * u - w * w;
            let vx = (RV * TPS) * (X * w + OSW * Y);
            let vy = (RV * TPS) * (Y * w - OSW * X);
            let vz = (HV * TPS) * vzh;
            let speed = sqrt(vx * vx + vy * vy + vz * vz);
            let relx = xl * cn - yl * sn;
            let rely = xl * sn + yl * cn;
            pos[k] = vec3<f32>(rr * cn + relx, rr * sn + rely, zl);

            let svz = tanh(6.2 * vzh);
            let pw = max(0.0, svz);
            let nw = max(0.0, -svz);
            let neu = 1.0 - abs(svz);
            let base = pw * vec3<f32>(1.00, 0.29, 0.014) * 2.15
                     + neu * vec3<f32>(0.74, 0.80, 0.88) * 0.14
                     + nw * vec3<f32>(0.012, 0.21, 1.00) * 1.12;

            var lms = mul3_u(U_OK, base);
            lms = safe_pow3(max(lms, vec3<f32>(0.0)), 1.0 / 3.0);
            let lab = mul3_u(U_OK + 9u, lms);
            let C0 = length(lab.yz);
            let h0 = atan2(lab.z, lab.y);
            var dh = htarget - h0 + PI_F;
            dh = dh - TWO_PI * floor(dh / TWO_PI) - PI_F;
            let drot = clamp(tintw * dh, -0.6981317007977318, 0.6981317007977318);
            let h1 = h0 + drot;
            let lab1 = vec3<f32>(lab.x, C0 * cos(h1), C0 * sin(h1));
            let lc = mul3_u(U_OK + 27u, lab1);
            let rgb = max(mul3_u(U_OK + 18u, lc * lc * lc), vec3<f32>(0.0));

            let speedn = clamp(speed / 2.2, 0.22, 2.3);
            let vzc = 0.12 + 0.88 * safe_pow(abs(svz), 1.15);
            let dp = abs(relx * cdx + rely * cdy) / RV;
            let inslab = exp(-(dp / 0.24) * (dp / 0.24));
            let sgain = se * (0.50 + 1.05 * inslab) + (1.0 - se) * 1.05;
            let sopac = se * (0.42 + 0.72 * inslab) + (1.0 - se) * 0.85;
            let inten = safe_pow(speedn, 1.45) * vzc * shimmer * mat_U[U_LUMT + k] * mat_U[U_BBRIGHT + vessel * 11u + k] * sgain;
            col[k] = rgb * (inten * mult);
            opac[k] = clamp((0.48 * pw + 0.14 * nw + 0.16 * neu) * sopac, 0.05, 0.65) * mult;
            rad[k] = p.rad * mat_U[U_RADT + k] * (1.12 * pw + 0.64 * nw + 0.78 * neu);
        }
    } else if (kind == 1u) {
        let a = mat_U[U_SCAL + S_TWINA];
        let sc = mat_U[U_SCAL + S_TWINSC];
        let cn = mat_U[U_CN + vessel];
        let sn = mat_U[U_SN + vessel];
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let P = addmod(p.p0, mat_T[T_MSTEP + 11u + k]);
            let cs = phase_cs(P, 5u);
            let da = sqrt(0.25 - (a * cs.x) * (a * cs.x));
            let u = sc * (1.0 - 2.0 * a * cs.x) / (2.0 * da);
            let w = a * cs.y / sqrt(da * (da + sc));
            let su = sqrt(u);
            let L = addmod(p.l0, mat_T[T_LSTEP + k]);
            let lam = lattice_angle(L) + mat_U[U_BSWIRL + vessel * 11u + k];
            let xl = RV * su * sin(lam);
            let yl = RV * su * cos(lam);
            let zl = HV * w;
            pos[k] = vec3<f32>(rr * cn + xl * cn - yl * sn, rr * sn + xl * sn + yl * cn, zl);
            let vzh = 1.0 - 2.0 * u - w * w;
            let st = tanh(3.2 * vzh);
            let base = max(0.0, st) * vec3<f32>(1.00, 0.78, 0.45)
                     + (1.0 - abs(st)) * vec3<f32>(0.88, 0.94, 1.00)
                     + max(0.0, -st) * vec3<f32>(0.48, 0.76, 1.00);
            let pulse = 0.60 + 2.00 * exp(-(cs.x / 0.16) * (cs.x / 0.16));
            col[k] = base * (1.25 * pulse * mat_U[U_LUMT + k] * mat_U[U_BBRIGHT + vessel * 11u + k]);
            rad[k] = p.rad * mat_U[U_RADT + k];
            opac[k] = 0.42;
        }
    } else {
        let c = vessel;
        let p0 = rr * vec2<f32>(mat_U[U_CN + c], mat_U[U_SN + c]);
        let tg = vec2<f32>(mat_U[U_CHTX + c], mat_U[U_CHTY + c]);
        let ro = vec2<f32>(tg.y, -tg.x);
        let lspan = mat_U[U_SCAL + S_CHLSPAN];
        let sstart = mat_U[U_SCAL + S_CHSSTART];
        let pois = 0.45 + 0.55 * (1.0 - p.c * p.c);
        let glint = mat_U[U_SCAL + S_GLINT];
        var upos: array<f32, 11>;
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let v = p.d + mat_U[U_CHDISP + c * 11u + k] * pois / lspan;
            upos[k] = v - floor(v);
        }
        let uhead = upos[10];
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            var du = upos[k] - uhead + 0.5;
            du = du - floor(du) - 0.5;
            let uu = clamp(uhead + du, 0.0, 1.0);
            let salong = sstart + uu * lspan;
            let ang = p.b + 1.4 * uu;
            let rrad = p.c * 0.105;
            let xy = p0 + tg * salong + ro * (rrad * cos(ang));
            pos[k] = vec3<f32>(xy.x, xy.y, rrad * sin(ang));
            let fn_v = mat_U[U_CHFN + c * 11u + k];
            let mag = abs(fn_v);
            let wp = 0.5 * (1.0 + tanh(12.0 * fn_v));
            let base = wp * vec3<f32>(1.00, 0.44, 0.045) * 1.85 + (1.0 - wp) * vec3<f32>(0.07, 0.50, 1.00) * 2.05;
            let edge = safe_pow(max(sin(PI_F * uu), 0.0), 0.72);
            let inten = (0.14 + 7.60 * safe_pow(mag, 1.32)) * edge * mat_U[U_CHLUMT + k] * p.a * glint;
            col[k] = base * inten;
            rad[k] = p.rad * mat_U[U_CHRADT + k] * (0.42 + 1.25 * mag);
            opac[k] = clamp((0.26 + 0.62 * safe_pow(mag, 0.85)) * edge * (1.0 + 0.12 * (glint - 1.0) / 0.25), 0.12, 0.90);
        }
    }

    let gin = mat_U[U_SCAL + S_GIN];
    if (gin > 0.0 && ((kind == 0u && vessel == 10u) || kind == 3u)) {
        let hc = vec3<f32>(mat_U[U_SCAL + S_HEROCX], mat_U[U_SCAL + S_HEROCY], 0.0);
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let q = pos[k] - hc;
            let uu = (q.x * q.x + q.y * q.y) / (RV * RV);
            let ww = q.z / HV;
            let du = 1.0 - 2.0 * uu - ww * ww;
            let dw = -2.0 * uu * ww;
            var n = vec3<f32>(du * 2.0 * q.x / (RV * RV), du * 2.0 * q.y / (RV * RV), dw / HV);
            n = n / (length(n) + 1e-12);
            var v = pos[k] - cam;
            v = v / (length(v) + 1e-12);
            let t = clamp(abs(dot(n, v)) / 0.5, 0.0, 1.0);
            let soft = t * t * (3.0 - 2.0 * t);
            opac[k] = opac[k] * (1.0 - gin * (1.0 - soft));
        }
    }

    var side: array<vec3<f32>, 11>;
    var hw: array<f32, 11>;
    var maxratio: f32 = 1.0;
    let cappx = mat_U[U_SCAL + S_CAPPX];
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        var tg: vec3<f32>;
        if (k == 0u) {
            tg = pos[1] - pos[0];
        } else if (k == 10u) {
            tg = pos[10] - pos[9];
        } else {
            tg = pos[k + 1u] - pos[k - 1u];
        }
        tg = tg / (length(tg) + 1e-9);
        let tocam = cam - pos[k];
        let sd = cross(tg, tocam);
        side[k] = sd / (length(sd) + 1e-9);
        hw[k] = rad[k] * 1.85;
        if (cappx > 0.0) {
            let lim = 0.5 * cappx * 1.875e-4 * length(tocam);
            maxratio = max(maxratio, hw[k] / max(lim, 1e-12));
        }
    }
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        mat_out[tid * 11u + k] = pack_point(pos[k], opac[k], side[k] * (hw[k] / maxratio), col[k]);
    }
}

// ------------------------------------------------------------------ ribbons & halos
@group(0) @binding(0) var<storage, read> rib_pts: array<Point>;
@group(0) @binding(1) var<uniform> rib_ru: RenderU;

struct RibbonV {
    @builtin(position) position: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) col: vec4<f32>,
    @location(2) @interpolate(linear, center) d: f32,
    @location(3) @interpolate(linear, center) w: f32,
    @location(4) @interpolate(linear, center) a: f32,
};

fn screen_px(pw: vec3<f32>, camPos: vec4<f32>, right: vec4<f32>, up: vec4<f32>, fwd: vec4<f32>, halfSize: vec2<f32>) -> vec2<f32> {
    let r = pw - camPos.xyz;
    let z = max(dot(r, fwd.xyz), 0.02);
    return vec2<f32>(dot(r, right.xyz) * right.w, dot(r, up.xyz) * up.w) / z * halfSize;
}

fn ribbon_cov(d: f32, w: f32, a: f32) -> f32 {
    return smoothstep(-a, a, d + w) - smoothstep(-a, a, d - w);
}

fn ground_coc(s: vec2<f32>, ru: RenderU) -> f32 {
    let q = s / (vec2<f32>(ru.p2.y, ru.p2.z) * 0.5);
    let dz = ru.fwd.z + ru.right.z * (q.x / ru.right.w) + ru.up.z * (q.y / ru.up.w);
    let h = ru.dof.y - ru.camPos.z;
    let zg = select(1e9, h / dz, dz < -1e-6 && h < 0.0);
    return ru.dof.x * abs(zg - ru.lens.y) / zg;
}

@vertex
fn ribbon_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> RibbonV {
    let k = vid >> 1u;
    let sgn = select(-1.0, 1.0, (vid & 1u) != 0u);
    let p = rib_pts[iid * 11u + k];
    let c = vec3<f32>(p.px, p.py, p.pz);
    let sd = vec3<f32>(p.sx, p.sy, p.sz);
    let hwm = length(sd);
    let relc = c - rib_ru.camPos.xyz;
    let zv = dot(relc, rib_ru.fwd.xyz);
    let pxPerM = rib_ru.fwd.w / max(abs(zv), 0.02);
    let wpx = hwm * pxPerM;
    let dir = select(vec3<f32>(0.0), sd / hwm, hwm > 0.0);
    let hs = vec2<f32>(rib_ru.p2.y, rib_ru.p2.z) * 0.5;
    let s0 = screen_px(c, rib_ru.camPos, rib_ru.right, rib_ru.up, rib_ru.fwd, hs);
    let s1 = screen_px(c + dir * (4.0 / pxPerM), rib_ru.camPos, rib_ru.right, rib_ru.up, rib_ru.fwd, hs);
    var nrm = s1 - s0;
    let nl = length(nrm);
    nrm = select(vec2<f32>(0.0), nrm / nl, nl > 1e-5);
    let mv = screen_px(c, rib_ru.bPos, rib_ru.bRight, rib_ru.bUp, rib_ru.bFwd, hs)
           - screen_px(c, rib_ru.aPos, rib_ru.aRight, rib_ru.aUp, rib_ru.aFwd, hs);
    let lperp = dot(mv, nrm);
    let sig2 = rib_ru.lens.z * rib_ru.lens.z + lperp * lperp * (1.0 / 12.0);
    let ka = min(sqrt(5.0 * sig2), rib_ru.lens.w);
    let we = wpx + ka;
    let rel = relc + dir * (sgn * we / pxPerM);
    let xv = dot(rel, rib_ru.right.xyz);
    let yv = dot(rel, rib_ru.up.xyz);
    let z2 = dot(rel, rib_ru.fwd.xyz);
    let n = rib_ru.p0.z;
    let f = rib_ru.p0.w;
    var o: RibbonV;
    var pos4 = vec4<f32>(xv * rib_ru.right.w, yv * rib_ru.up.w, (z2 - n) * f / (f - n), z2);
    if (hwm <= 0.0) {
        pos4 = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    }
    o.position = pos4;
    o.rel = rel;
    o.col = vec4<f32>(p.cr, p.cg, p.cb, p.opac);
    o.d = sgn * we;
    o.w = wpx;
    o.a = ka;
    return o;
}

@fragment
fn ribbon_fs(in: RibbonV) -> @location(0) vec4<f32> {
    let cov = ribbon_cov(in.d, in.w, in.a);
    let fade = smoothstep(0.10, 0.45, length(in.rel));
    let a = in.col.a * fade * cov;
    return vec4<f32>(in.col.rgb * (rib_ru.p0.x * fade), a);
}

// ------------------------------------------------------------------ core ring and its sleeve
struct RingV {
    @builtin(position) position: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) col: vec4<f32>,
    @location(2) @interpolate(linear, center) d: f32,
    @location(3) @interpolate(linear, center) w: f32,
    @location(4) @interpolate(linear, center) a: f32,
    @location(5) @interpolate(linear, center) l: f32,
    @location(6) @interpolate(linear, center) rc: f32,
};

@vertex
fn ring_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> RingV {
    let k = vid >> 1u;
    let sgn = select(-1.0, 1.0, (vid & 1u) != 0u);
    let p = rib_pts[iid * 11u + k];
    let c = vec3<f32>(p.px, p.py, p.pz);
    let sd = vec3<f32>(p.sx, p.sy, p.sz);
    let hwm = length(sd);
    let relc = c - rib_ru.camPos.xyz;
    let zv = dot(relc, rib_ru.fwd.xyz);
    let pxPerM = rib_ru.fwd.w / max(abs(zv), 0.02);
    let wpx = hwm * pxPerM;
    let dir = select(vec3<f32>(0.0), sd / hwm, hwm > 0.0);
    let hs = vec2<f32>(rib_ru.p2.y, rib_ru.p2.z) * 0.5;
    let s0 = screen_px(c, rib_ru.camPos, rib_ru.right, rib_ru.up, rib_ru.fwd, hs);
    let s1 = screen_px(c + dir * (4.0 / pxPerM), rib_ru.camPos, rib_ru.right, rib_ru.up, rib_ru.fwd, hs);
    var nrm = s1 - s0;
    let nl = length(nrm);
    nrm = select(vec2<f32>(0.0), nrm / nl, nl > 1e-5);
    let mv = screen_px(c, rib_ru.bPos, rib_ru.bRight, rib_ru.bUp, rib_ru.bFwd, hs)
           - screen_px(c, rib_ru.aPos, rib_ru.aRight, rib_ru.aUp, rib_ru.aFwd, hs);
    let lperp = abs(dot(mv, nrm));
    let ka = min(sqrt(5.0 * (rib_ru.lens.z * rib_ru.lens.z)), rib_ru.lens.w);
    let rc = select(0.0, 0.5 * ground_coc(s0, rib_ru), rib_ru.dof.x > 0.0);
    let we = wpx + 0.5 * lperp + ka + rc;
    let rel = relc + dir * (sgn * we / pxPerM);
    let xv = dot(rel, rib_ru.right.xyz);
    let yv = dot(rel, rib_ru.up.xyz);
    let z2 = dot(rel, rib_ru.fwd.xyz);
    let n = rib_ru.p0.z;
    let f = rib_ru.p0.w;
    let per = u32(max(rib_ru.ringp.w, 1.0));
    let drawn = ((u32(rib_ru.ringp.z) >> (iid / per)) & 1u) != 0u;
    var o: RingV;
    var pos4 = vec4<f32>(xv * rib_ru.right.w, yv * rib_ru.up.w, (z2 - n) * f / (f - n), z2);
    if (hwm <= 0.0 || !drawn) {
        pos4 = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    }
    o.position = pos4;
    o.rel = rel;
    o.col = vec4<f32>(p.cr, p.cg, p.cb, p.opac);
    o.d = sgn * we;
    o.w = wpx;
    o.a = ka;
    o.l = lperp / max(rib_ru.ringp.x, 1.0);
    o.rc = rc;
    return o;
}

@fragment
fn ring_fs(in: RingV) -> @location(0) vec4<f32> {
    let n = i32(clamp(rib_ru.ringp.x, 1.0, 8.0));
    let F = in.w + 0.5 * in.l;
    var acc: f32 = 0.0;
    for (var k: i32 = 0; k < n; k = k + 1) {
        acc = acc + ribbon_cov(in.d - (f32(k) - 0.5 * f32(n - 1)) * in.l, F, in.a);
    }
    let fade = smoothstep(0.10, 0.45, length(in.rel));
    let w2 = in.col.a * fade * acc / f32(n);
    return vec4<f32>(w2, w2 * in.w / F, 0.0, 1.0);
}

fn semi_cdf(t_in: f32) -> f32 {
    let t = clamp(t_in, -1.0, 1.0);
    return 0.5 + (t * sqrt(max(1.0 - t * t, 0.0)) + asin(t)) * 0.31830989;
}

@fragment
fn ring_lens_fs(in: RingV) -> @location(0) vec4<f32> {
    let n = i32(clamp(rib_ru.ringp.x, 1.0, 8.0));
    let F = in.w + 0.5 * in.l;
    let rc = max(in.rc, 1e-3);
    var cov: f32 = 0.0;
    var light: f32 = 0.0;
    for (var k: i32 = 0; k < n; k = k + 1) {
        let u = in.d - (f32(k) - 0.5 * f32(n - 1)) * in.l;
        let f = ribbon_cov(u, F + rc, in.a);
        cov = cov + f;
        light = light + f * (semi_cdf((u + F) / rc) - semi_cdf((u - F) / rc));
    }
    let fade = smoothstep(0.10, 0.45, length(in.rel));
    let k0 = in.col.a * fade / f32(n);
    let T = textureSampleLevel(rt_hdr, rt_samp, in.position.xy / vec2<f32>(rib_ru.p2.y, rib_ru.p2.z), 0.0).a;
    return vec4<f32>(k0 * cov, k0 * light * (in.w / F) * T, 0.0, 1.0);
}

@fragment
fn halo_fs(in: RingV) -> @location(0) vec4<f32> {
    let n = i32(clamp(rib_ru.ringp.x, 1.0, 8.0));
    let Fc = rib_ru.ringp.y * in.w + 0.5 * in.l;
    let Rh = in.w + 0.5 * in.a;
    let g = 0.5 * in.l * 0.7745967;
    var sn: f32 = 0.0;
    var sh: f32 = 0.0;
    for (var k: i32 = 0; k < n; k = k + 1) {
        let u = in.d - (f32(k) - 0.5 * f32(n - 1)) * in.l;
        let A = select(0.0, ribbon_cov(u, Fc, in.a), rib_ru.ring.w > 0.5);
        let x = clamp(vec3<f32>(u - g, u, u + g) / Rh, vec3<f32>(-1.0), vec3<f32>(1.0));
        let P = safe_pow3(max(vec3<f32>(1.0) - x * x, vec3<f32>(0.0)), 1.4);
        let Pk = (5.0 * P.x + 8.0 * P.y + 5.0 * P.z) * (1.0 / 18.0);
        sn = sn + (1.0 - A);
        sh = sh + (1.0 - A) * Pk;
    }
    let h = (in.w / Rh) * sh / max(sn, 1e-3);
    let fade = smoothstep(0.10, 0.45, length(in.rel));
    return vec4<f32>(in.col.rgb * (h * fade), 0.0);
}

// ------------------------------------------------------------------ fullscreen vertex & stage
struct FsV {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn fs_vs(@builtin(vertex_index) vid: u32) -> FsV {
    let p = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    var o: FsV;
    o.position = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}

@group(0) @binding(0) var<uniform> su: StageU;
@group(0) @binding(1) var<uniform> glass_pick: vec4<f32>;
@group(0) @binding(2) var<uniform> glass_lay: vec4<f32>;

fn pixel_ray(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return normalize(su.fwd.xyz + su.right.xyz * (ndc.x * su.right.w) + su.up.xyz * (ndc.y * su.up.w));
}

fn ground_light(p: vec3<f32>, v: vec3<f32>, lpos: vec3<f32>, lcol: vec3<f32>, cd: f32, softR: f32, specScale: f32, attR: f32) -> vec3<f32> {
    let L = lpos - p;
    let d2 = dot(L, L);
    let d = sqrt(d2);
    let l = L / d;
    let nol = max(l.z, 0.0);
    let att4 = attR * attR * attR * attR;
    let win = clamp(1.0 - (d2 * d2) / att4, 0.0, 1.0);
    let E = cd / d2 * win * win * nol;
    let h = normalize(l + v);
    let noh = max(h.z, 0.0);
    let nov = max(v.z, 1e-4);
    let voh = max(dot(v, h), 0.0);
    var a2: f32 = 0.00332;
    let ss = clamp(softR / d, 0.0, 1.0);
    a2 = clamp(a2 + ss * ss / (voh * 3.6 + 0.4), 0.0, 1.0);
    let dn = noh * noh * (a2 - 1.0) + 1.0;
    let D = a2 / (PI_F * dn * dn);
    let al = sqrt(a2);
    let vis = 0.5 / (nol * (nov * (1.0 - al) + al) + nov * (nol * (1.0 - al) + al) + 1e-5);
    let fc = safe_pow(1.0 - voh, 5.0);
    let F = fc + (1.0 - fc) * 0.040;
    let base = vec3<f32>(0.011, 0.013, 0.018) * 0.95;
    return lcol * E * (base * (1.0 / PI_F) + D * vis * F * specScale);
}

@fragment
fn ground_fs(in: FsV) -> @location(0) vec4<f32> {
    let dir = pixel_ray(in.uv);
    let o = su.camPos.xyz;
    let zg = su.params.x;
    if (dir.z >= -1e-5 || o.z <= zg) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let t = (zg - o.z) / dir.z;
    let p = o + dir * t;
    let v = -dir;
    var acc = vec3<f32>(0.0);
    for (var j: u32 = 0u; j < 12u; j = j + 1u) {
        acc = acc + ground_light(p, v, vec3<f32>(su.vessel[j].xy, 0.15), vec3<f32>(0.503, 0.617, 0.752), su.vessel[j].w, 2.4, 0.52, 18.0);
        let ic = su.chanA[j].z;
        if (ic > 0.0) {
            let code = su.chanA[j].w;
            var cc: vec3<f32>;
            if (code < 0.5) {
                cc = vec3<f32>(0.565, 0.659, 0.716);
            } else if (code < 1.5) {
                cc = vec3<f32>(0.122, 0.445, 0.871);
            } else {
                cc = vec3<f32>(0.855, 0.445, 0.093);
            }
            acc = acc + ground_light(p, v, vec3<f32>(su.chanA[j].xy, 0.10), cc, ic, 1.8, 0.65, 14.0);
        }
    }
    return vec4<f32>(acc * su.params.z, 1.0);
}

struct GlassAcc {
    acc: vec3<f32>,
    T: f32,
};

fn glass_layer(N: vec3<f32>, V: vec3<f32>, wp: vec3<f32>, depth: f32, litGain: f32, st: GlassAcc) -> GlassAcc {
    let nov = max(dot(N, V), 0.0);
    let om = 1.0 - nov;
    let om2 = om * om;
    let f4 = 0.01 + 0.99 * om2 * om2;
    let f5 = om2 * om2 * om;
    let nz = clamp(N.z, 0.0, 1.0);
    var em = f5 * vec3<f32>(0.24, 0.31, 0.42)
           + nz * nz * (0.02 + 0.98 * safe_pow(om, 2.8)) * vec3<f32>(0.032, 0.042, 0.056);
    let R = 2.0 * dot(N, V) * N - V;
    let sbd = normalize(vec3<f32>(0.0, 0.0, 13.5) - wp);
    let sb = safe_pow(clamp(dot(R, sbd), 0.0, 1.0), 84.0) * nz * clamp((wp.z * 100.0 - 10.0) / 30.0, 0.0, 1.0);
    em = em + sb * vec3<f32>(0.76, 0.82, 0.90);
    let fade = smoothstep(0.15, 1.0, depth);
    let op = clamp(mix(0.025, 0.48, f4) + 0.38 * sb, 0.0, 1.0) * fade;
    let lit = litGain * vec3<f32>(0.92, 0.96, 1.0) * vec3<f32>(1.0, 0.855, 0.752) * nz;
    let c = em * fade + lit;
    return GlassAcc(c * op + st.acc * (1.0 - op), st.T * (1.0 - op));
}

struct GlassV {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) j: u32,
    @location(2) @interpolate(flat) kind: u32,
};

@vertex
fn glass_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> GlassV {
    let kind = iid / 12u;
    let i = iid % 12u;
    let ord_vec = su.order[i >> 2u];
    var ord_f: f32 = ord_vec.x;
    let lane = i & 3u;
    if (lane == 1u) { ord_f = ord_vec.y; }
    else if (lane == 2u) { ord_f = ord_vec.z; }
    else if (lane == 3u) { ord_f = ord_vec.w; }
    let j = u32(ord_f);

    var centre = su.vessel[j].xyz;
    var rad: f32 = 1.62;
    if (kind == 0u) {
        centre = centre + vec3<f32>(su.chanB[j].xy, 0.0) * 2.174;
        rad = 0.62;
    }
    let rel = centre - su.camPos.xyz;
    let zv = dot(rel, su.fwd.xyz);
    let xv = dot(rel, su.right.xyz);
    let yv = dot(rel, su.up.xyz);
    var lo = vec2<f32>(-1.0);
    var hi = vec2<f32>(1.0);
    if (zv > rad * 1.05) {
        let cn = vec2<f32>(xv / su.right.w, yv / su.up.w);
        let ext = vec2<f32>(rad / su.right.w, rad / su.up.w) * 1.05;
        let zn = zv - rad;
        let zf = zv + rad;
        let a0 = (cn - ext) / zn;
        let a1 = (cn - ext) / zf;
        let b0 = (cn + ext) / zn;
        let b1 = (cn + ext) / zf;
        lo = max(min(a0, a1), vec2<f32>(-1.0));
        hi = min(max(b0, b1), vec2<f32>(1.0));
    } else if (zv < -rad) {
        lo = vec2<f32>(2.0);
        hi = vec2<f32>(2.0);
    }
    let bin = select(su.chanB[j].z, su.chanB[j].w, kind == 0u);
    if (bin != glass_pick.x) {
        lo = vec2<f32>(2.0);
        hi = vec2<f32>(2.0);
    }
    let corner = vec2<f32>(select(lo.x, hi.x, (vid & 1u) != 0u), select(lo.y, hi.y, (vid & 2u) != 0u));
    var o: GlassV;
    o.position = vec4<f32>(corner, 0.0, 1.0);
    o.uv = vec2<f32>(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);
    o.j = j;
    o.kind = kind;
    return o;
}

fn glass_eval(uv: vec2<f32>, j: u32, kind: u32) -> vec4<f32> {
    let dir = pixel_ray(uv);
    let o = su.camPos.xyz;
    let V = -dir;
    var st = GlassAcc(vec3<f32>(0.0), 1.0);
    let lit = su.params.y;
    let c = su.vessel[j].xyz;
    let oc = o - c;
    if (kind == 1u) {
        let ro = vec3<f32>(1.60, 1.60, 0.96);
        let ri = vec3<f32>(1.60 - 0.024, 1.60 - 0.024, 0.96 - 0.024);
        {
            let os = oc / ri;
            let ds = dir / ri;
            let A = dot(ds, ds);
            let B = dot(os, ds);
            let C = dot(os, os) - 1.0;
            let disc = B * B - A * C;
            if (disc > 0.0) {
                let t = (-B + sqrt(disc)) / A;
                if (t > 0.0) {
                    let p = o + dir * t;
                    let N = -normalize((p - c) / (ri * ri));
                    st = glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, st);
                }
            }
        }
        {
            let os = oc / ro;
            let ds = dir / ro;
            let A = dot(ds, ds);
            let B = dot(os, ds);
            let C = dot(os, os) - 1.0;
            let disc = B * B - A * C;
            if (disc > 0.0 && C > 0.0) {
                let t = (-B - sqrt(disc)) / A;
                if (t > 0.0) {
                    let p = o + dir * t;
                    let N = normalize((p - c) / (ro * ro));
                    st = glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, st);
                }
            }
        }
    } else {
        let tg = su.chanB[j].xy;
        let ax = vec3<f32>(tg.x, tg.y, 0.0);
        let da = dot(dir, ax);
        let oa = dot(oc, ax);
        let dp = dir - ax * da;
        let op = oc - ax * oa;
        let A = dot(dp, dp);
        let B = dot(op, dp);
        if (A > 1e-9) {
            let Ci = dot(op, op) - 0.123 * 0.123;
            let di = B * B - A * Ci;
            if (di > 0.0) {
                let t = (-B + sqrt(di)) / A;
                let sa = oa + da * t;
                if (t > 0.0 && sa > 1.588 && sa < 2.760) {
                    let p = o + dir * t;
                    let N = -normalize(op + dp * t);
                    st = glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, st);
                }
            }
            let Co = dot(op, op) - 0.138 * 0.138;
            let dd = B * B - A * Co;
            if (dd > 0.0 && Co > 0.0) {
                let t = (-B - sqrt(dd)) / A;
                let sa = oa + da * t;
                if (t > 0.0 && sa > 1.588 && sa < 2.760) {
                    let p = o + dir * t;
                    let N = normalize(op + dp * t);
                    st = glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, st);
                }
            }
        }
    }
    return vec4<f32>(st.acc, st.T);
}

@fragment
fn glass_fs(in: GlassV) -> @location(0) vec4<f32> {
    let g = glass_eval(in.uv, in.j, in.kind);
    if (g.a >= 1.0) {
        discard;
    }
    return g;
}

@fragment
fn glass_layer_fs(in: GlassV) -> @location(0) vec4<f32> {
    var g = glass_eval(in.uv + vec2<f32>( 0.125,  0.375) * glass_lay.xy, in.j, in.kind)
          + glass_eval(in.uv + vec2<f32>(-0.375,  0.125) * glass_lay.xy, in.j, in.kind)
          + glass_eval(in.uv + vec2<f32>(-0.125, -0.375) * glass_lay.xy, in.j, in.kind)
          + glass_eval(in.uv + vec2<f32>( 0.375, -0.125) * glass_lay.xy, in.j, in.kind);
    g = g * 0.25;
    if (g.a >= 1.0) {
        discard;
    }
    return g;
}

// ------------------------------------------------------------------ blit & bloom & tone
@group(0) @binding(0) var post_samp: sampler;
@group(0) @binding(1) var post_tex0: texture_2d<f32>;
@group(0) @binding(2) var post_tex1: texture_2d<f32>;
@group(0) @binding(3) var<uniform> post_ru: RenderU;
@group(0) @binding(4) var<uniform> post_k: vec4<f32>;

@fragment
fn blit_fs(in: FsV) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSample(post_tex0, post_samp, in.uv).rgb, 1.0);
}

@fragment
fn gather_fs(in: FsV) -> @location(0) vec4<f32> {
    let s = vec2<f32>(in.uv.x - 0.5, 0.5 - in.uv.y) * vec2<f32>(post_ru.p2.y, post_ru.p2.z);
    let c = ground_coc(s, post_ru);
    let R = sqrt(max(c * c - post_ru.dof.w, 0.0)) / (2.0 * post_ru.dof.z);
    let R2 = R * R;
    var Rk: f32;
    if (R2 < 1.2) {
        Rk = 0.5 + R2 / (4.0 * (2.0 - R2));
    } else {
        Rk = sqrt(R2 - 0.412);
    }
    let n = clamp(i32(ceil(Rk - 0.5)), 0, 6);
    let p = vec2<i32>(in.position.xy);
    let hi = vec2<i32>(textureDimensions(post_tex0)) - vec2<i32>(1, 1);
    var acc = vec4<f32>(0.0);
    var wsum: f32 = 0.0;
    for (var y: i32 = -n; y <= n; y = y + 1) {
        for (var x: i32 = -n; x <= n; x = x + 1) {
            let w = clamp(Rk + 0.5 - length(vec2<f32>(f32(x), f32(y))), 0.0, 1.0);
            if (w > 0.0) {
                let coord = clamp(p + vec2<i32>(x, y), vec2<i32>(0, 0), hi);
                acc = acc + w * textureLoad(post_tex0, coord, 0);
                wsum = wsum + w;
            }
        }
    }
    return acc / wsum;
}

fn bright_part(c: vec3<f32>, p0_y: f32, p1_y: f32) -> vec3<f32> {
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)) * p0_y;
    let amt = select(clamp((lum - p1_y) * 0.5, 0.0, 1.0), 1.0, p1_y < 0.0);
    return c * amt;
}

@fragment
fn bright_fs(in: FsV) -> @location(0) vec4<f32> {
    let h = textureSample(post_tex0, post_samp, in.uv);
    let cv = textureSample(post_tex1, post_samp, in.uv).rg;
    let w2 = clamp(cv.r, 0.0, 1.0);
    let w = min(cv.g, w2);
    var c = (1.0 - w2) * bright_part(h.rgb, post_ru.p0.y, post_ru.p1.y);
    if (w2 > 0.0) {
        c = c + w2 * bright_part(h.rgb + (h.a * w / w2) * post_ru.ring.rgb, post_ru.p0.y, post_ru.p1.y);
    }
    return vec4<f32>(c, 1.0);
}

@fragment
fn down_fs(in: FsV) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(post_tex0));
    let px = 1.0 / dims;
    var c = textureSample(post_tex0, post_samp, in.uv).rgb * 4.0;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-1.0, -1.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 1.0, -1.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-1.0,  1.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 1.0,  1.0)).rgb;
    return vec4<f32>(c / 8.0, 1.0);
}

@fragment
fn up_fs(in: FsV) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(post_tex0));
    let px = 0.5 / dims;
    var c = textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-2.0, 0.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 2.0, 0.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 0.0, -2.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 0.0,  2.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-1.0,  1.0)).rgb * 2.0;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 1.0,  1.0)).rgb * 2.0;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-1.0, -1.0)).rgb * 2.0;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 1.0, -1.0)).rgb * 2.0;
    return vec4<f32>(c * (post_k.x / 12.0), 1.0);
}

fn film_curve(ap1: vec3<f32>, slope: f32) -> vec3<f32> {
    let AP1_2_AP0 = mat3x3<f32>(
        vec3<f32>(0.6954522414, 0.0447945634, -0.0055258826),
        vec3<f32>(0.1406786965, 0.8596711185, 0.0040252103),
        vec3<f32>(0.1638690622, 0.0955343182, 1.0015006723)
    );
    let AP0_2_AP1 = mat3x3<f32>(
        vec3<f32>(1.4514393161, -0.0765537734, 0.0083161484),
        vec3<f32>(-0.2365107469, 1.1762296998, -0.0060324498),
        vec3<f32>(-0.2149285693, -0.0996759264, 0.9977163014)
    );
    let AP1_Y = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
    var ap0 = AP1_2_AP0 * ap1;
    let mn = min(ap0.r, min(ap0.g, ap0.b));
    let mx = max(ap0.r, max(ap0.g, ap0.b));
    let sat = (max(mx, 1e-10) - max(mn, 1e-10)) / max(mx, 1e-2);
    let r = ap0.r;
    let g = ap0.g;
    let b = ap0.b;
    let chroma = sqrt(max(b * (b - g) + g * (g - r) + r * (r - b), 0.0));
    let yc = (b + g + r + 1.75 * chroma) / 3.0;
    let sx = (sat - 0.4) / 0.2;
    let sg = select(1.0, -1.0, sx < 0.0);
    let tt = max(1.0 - abs(0.5 * sx), 0.0);
    let sig = (1.0 + sg * (1.0 - tt * tt)) * 0.5;
    let glowGain = 0.05 * sig;
    let glowMid: f32 = 0.08;
    var glow: f32;
    if (yc <= (2.0 / 3.0) * glowMid) {
        glow = glowGain;
    } else if (yc >= 2.0 * glowMid) {
        glow = 0.0;
    } else {
        glow = glowGain * (glowMid / yc - 0.5);
    }
    ap0 = ap0 * (1.0 + glow);

    var hue: f32 = 0.0;
    if (!(ap0.r == ap0.g && ap0.g == ap0.b)) {
        hue = (180.0 / PI_F) * atan2(sqrt(3.0) * (ap0.g - ap0.b), 2.0 * ap0.r - ap0.g - ap0.b);
    }
    if (hue < 0.0) { hue = hue + 360.0; }
    var ch = hue;
    if (ch < -180.0) { ch = ch + 360.0; }
    else if (ch > 180.0) { ch = ch - 360.0; }
    var hw = smoothstep(0.0, 1.0, 1.0 - abs(2.0 * ch / 135.0));
    hw = hw * hw;
    ap0.r = ap0.r + hw * sat * (0.03 - ap0.r) * (1.0 - 0.82);

    var wc = max(AP0_2_AP1 * ap0, vec3<f32>(0.0));
    wc = mix(vec3<f32>(dot(wc, AP1_Y)), wc, 0.96);

    let toe: f32 = 0.55;
    let shoulder: f32 = 0.26;
    let blackClip: f32 = 0.0;
    let whiteClip: f32 = 0.04;
    let toeScale = 1.0 + blackClip - toe;
    let shoulderScale = 1.0 + whiteClip - shoulder;
    let inMatch: f32 = 0.18;
    let outMatch: f32 = 0.18;
    let bt = (outMatch + blackClip) / toeScale - 1.0;
    let toeMatch = log10_f32(inMatch) - 0.5 * log((1.0 + bt) / (1.0 - bt)) * (toeScale / slope);
    let straightMatch = (1.0 - toe) / slope - toeMatch;
    let shoulderMatch = shoulder / slope - straightMatch;
    let lc = log10_vec3(max(wc, vec3<f32>(1e-10)));
    let straight = slope * (lc + straightMatch);
    var toeC = (-blackClip) + (2.0 * toeScale) / (1.0 + exp((-2.0 * slope / toeScale) * (lc - toeMatch)));
    var shC = (1.0 + whiteClip) - (2.0 * shoulderScale) / (1.0 + exp((2.0 * slope / shoulderScale) * (lc - shoulderMatch)));
    toeC = select(straight, toeC, lc < vec3<f32>(toeMatch));
    shC = select(straight, shC, lc > vec3<f32>(shoulderMatch));
    var t = clamp((lc - toeMatch) / (shoulderMatch - toeMatch), vec3<f32>(0.0), vec3<f32>(1.0));
    if (shoulderMatch < toeMatch) {
        t = vec3<f32>(1.0) - t;
    }
    t = (vec3<f32>(3.0) - 2.0 * t) * t * t;
    var tone = mix(toeC, shC, t);
    tone = mix(vec3<f32>(dot(tone, AP1_Y)), tone, 0.93);
    return max(tone, vec3<f32>(0.0));
}

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn display_linear(c: vec3<f32>, vig2: f32, ru: RenderU) -> vec3<f32> {
    let sRGB_2_AP1 = mat3x3<f32>(
        vec3<f32>(0.61319, 0.07021, 0.02062),
        vec3<f32>(0.33951, 0.91634, 0.10957),
        vec3<f32>(0.04737, 0.01345, 0.86961)
    );
    let AP1_2_sRGB = mat3x3<f32>(
        vec3<f32>(1.70505, -0.13026, -0.02400),
        vec3<f32>(-0.62179, 1.14080, -0.12897),
        vec3<f32>(-0.08326, -0.01055, 1.15297)
    );
    let AP1_Y = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
    var ap1 = sRGB_2_AP1 * (c * (ru.p0.y * vig2));
    ap1 = max(mix(vec3<f32>(dot(ap1, AP1_Y)), ap1, ru.p1.z), vec3<f32>(0.0));
    return clamp(AP1_2_sRGB * film_curve(ap1, ru.p2.x), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn vignette2(uv: vec2<f32>, ru: RenderU) -> f32 {
    let asp = ru.p2.z / ru.p2.y;
    let q = (uv - vec2<f32>(0.5)) * vec2<f32>(1.0, asp) * (2.0 * 1.41421356 / sqrt(1.0 + asp * asp)) * ru.p1.w;
    let vig = 1.0 / (1.0 + dot(q, q));
    return vig * vig;
}

fn display_encode(lin: vec3<f32>, fragPos: vec2<f32>, ru: RenderU) -> vec4<f32> {
    let lo = lin * 12.92;
    let hi = 1.055 * safe_pow3(lin, 1.0 / 2.4) - vec3<f32>(0.055);
    let srgb = select(hi, lo, lin <= vec3<f32>(0.0031308));
    let gr = (hash12(fragPos + vec2<f32>(ru.p2.w * 97.0)) - 0.5) * ru.p2.w;
    return vec4<f32>(clamp(srgb + vec3<f32>(gr), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn tone_fs(in: FsV) -> @location(0) vec4<f32> {
    let c = textureSample(post_tex0, post_samp, in.uv).rgb + textureSample(post_tex1, post_samp, in.uv).rgb * post_ru.p1.x;
    return display_encode(display_linear(c, vignette2(in.uv, post_ru), post_ru), in.position.xy, post_ru);
}

@group(1) @binding(0) var rt_samp: sampler;
@group(1) @binding(1) var rt_hdr: texture_2d<f32>;
@group(1) @binding(2) var rt_bloom: texture_2d<f32>;
@group(1) @binding(3) var rt_cover: texture_2d<f32>;

@fragment
fn ring_tone_fs(in: RingV) -> @location(0) vec4<f32> {
    let uv = in.position.xy / vec2<f32>(rib_ru.p2.y, rib_ru.p2.z);
    let cv = textureSampleLevel(rt_cover, rt_samp, uv, 0.0).rg;
    let w2 = clamp(cv.r, 0.0, 1.0);
    let w = min(cv.g, w2);
    if (w2 <= 0.0) {
        discard;
    }
    let h = textureSampleLevel(rt_hdr, rt_samp, uv, 0.0);
    let c = h.rgb + textureSampleLevel(rt_bloom, rt_samp, uv, 0.0).rgb * rib_ru.p1.x;
    let vig2 = vignette2(uv, rib_ru);
    var lin: vec3<f32>;
    if (rib_ru.ring.w > 0.5) {
        lin = w2 * display_linear(c + (h.a * w / w2) * rib_ru.ring.rgb, vig2, rib_ru)
            + (1.0 - w2) * display_linear(c, vig2, rib_ru);
    } else {
        lin = display_linear(c + (h.a * w) * rib_ru.ring.rgb, vig2, rib_ru);
    }
    return display_encode(lin, in.position.xy, rib_ru);
}

// ------------------------------------------------------------------ GPU BT.709 NV12 packer (for fast G4/G5 encode pipe)
@group(0) @binding(0) var nv12_src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> nv12_out: array<u32>;

fn rgb_to_y(rgb: vec3<f32>) -> u32 {
    // BT.709 limited-range Y in [16, 235]
    let y = 16.0 + 219.0 * (0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b);
    return u32(clamp(round(y), 16.0, 235.0));
}

fn rgb_to_uv(rgb: vec3<f32>) -> vec2<u32> {
    // BT.709 limited-range Cb, Cr in [16, 240]
    let u = 128.0 + 224.0 * (-0.114572106 * rgb.r - 0.385427894 * rgb.g + 0.5 * rgb.b);
    let v = 128.0 + 224.0 * ( 0.5 * rgb.r - 0.454152908 * rgb.g - 0.045847092 * rgb.b);
    return vec2<u32>(u32(clamp(round(u), 16.0, 240.0)), u32(clamp(round(v), 16.0, 240.0)));
}

// Each thread handles a 4x2 pixel tile -> writes 2 u32s to Y plane (4 px each row) and 1 u32 to UV plane (2x2 chroma x 2)
@compute @workgroup_size(16, 8)
fn bgra_to_nv12(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(nv12_src);
    let x0 = gid.x * 4u;
    let y0 = gid.y * 2u;
    if (x0 >= dims.x || y0 >= dims.y) {
        return;
    }
    let c00 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 0u), i32(y0 + 0u)), 0).rgb;
    let c10 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 1u), i32(y0 + 0u)), 0).rgb;
    let c20 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 2u), i32(y0 + 0u)), 0).rgb;
    let c30 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 3u), i32(y0 + 0u)), 0).rgb;
    let c01 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 0u), i32(y0 + 1u)), 0).rgb;
    let c11 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 1u), i32(y0 + 1u)), 0).rgb;
    let c21 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 2u), i32(y0 + 1u)), 0).rgb;
    let c31 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 3u), i32(y0 + 1u)), 0).rgb;

    let y_row0 = rgb_to_y(c00) | (rgb_to_y(c10) << 8u) | (rgb_to_y(c20) << 16u) | (rgb_to_y(c30) << 24u);
    let y_row1 = rgb_to_y(c01) | (rgb_to_y(c11) << 8u) | (rgb_to_y(c21) << 16u) | (rgb_to_y(c31) << 24u);

    let stride_u32 = dims.x >> 2u;
    nv12_out[y0 * stride_u32 + gid.x] = y_row0;
    nv12_out[(y0 + 1u) * stride_u32 + gid.x] = y_row1;

    let uv0 = rgb_to_uv((c00 + c10 + c01 + c11) * 0.25);
    let uv1 = rgb_to_uv((c20 + c30 + c21 + c31) * 0.25);
    let uv_base_u32 = (dims.x * dims.y) >> 2u;
    nv12_out[uv_base_u32 + gid.y * stride_u32 + gid.x] = uv0.x | (uv0.y << 8u) | (uv1.x << 16u) | (uv1.y << 24u);
}
// ==== drsp1 module ====
// drsp1: universal scene protocol.  This text is its own shader module; the engine compiles it apart from the
// aquarius-legacy module above.  One 80-byte primitive per record (src/drsp1/drsp1.h, proofs/lean/drsp1_spec.lean).
// Interior state: one point of Z_M x Z_M per primitive; one frame adds (dp, dl) modulo M.  Boundary: every vertex
// reads its primitive's lattice point at the frame through the closed-form jump (one shift-add multiply, one modular
// add on 32-bit words) and evaluates the primitive analytically; nothing about the scene is compiled into this source.

const D1_TWO_PI: f32 = 6.283185307179586;
const D1_PI: f32 = 3.141592653589793;
const D1_INV_LN10: f32 = 0.4342944819032518;
const D1_M: u32 = 1474560000u;

struct D1Prim {
    pos: vec3<f32>,
    radius: f32,
    a: vec3<f32>,
    intensity: f32,
    b: vec3<f32>,
    opacity: f32,
    col: vec3<f32>,
    tag: u32,
    p0: u32,
    l0: u32,
    dp: u32,
    dl: u32,
}

struct D1U {
    camPos: vec4<f32>,      // xyz
    right: vec4<f32>,       // xyz, w = 1 / tanHalfX
    up: vec4<f32>,          // xyz, w = 1 / tanHalfY
    fwd: vec4<f32>,         // xyz, w = pixels per world unit at unit depth
    aPos: vec4<f32>,        // camera at shutter open
    aRight: vec4<f32>,
    aUp: vec4<f32>,
    aFwd: vec4<f32>,
    bPos: vec4<f32>,        // camera at shutter close
    bRight: vec4<f32>,
    bUp: vec4<f32>,
    bFwd: vec4<f32>,
    size: vec4<f32>,        // x = W, y = H, z = near, w = far
    lens: vec4<f32>,        // x = circle of confusion at infinity (px), y = focus distance, z = pixel sigma (px), w = kernel cap (px)
    emit: vec4<f32>,        // x = emission gain, y = halo scale, z = halo gain, w = scintillation depth
    ext: vec4<f32>,         // x = extinction gain, y = 1 / depth scale, z = depth sigma floor, w = 0 without absorbers, 1 emission pass over the moments, 2 the extinction pass
    arc: vec4<f32>,         // x = arc turns, y = arc floor, z = arc pulse width, w = shutter fraction
    tone: vec4<f32>,        // x = exposure, y = film slope, z = saturation, w = vignette
    post: vec4<f32>,        // x = bloom intensity, y = bloom threshold, z = 0 for the aces film curve, else the agx contrast power, w = dither amplitude
    bg: vec4<f32>,          // rgb = background radiance, w = radius scale
    frame: u32,             // frame index modulo M
    trailStride: u32,       // frames between two trail samples
    trailSamples: u32,      // samples of one phase_ribbon
    arcSamples: u32,        // samples of one filament_arc
}

// ---- lattice maps on 32-bit words (gpu_addmod, gpu_mulmod of the lean spec)
fn d1_addmod(a: u32, b: u32) -> u32 {
    let s = a + b;
    if (s >= D1_M) { return s - D1_M; }
    return s;
}

fn d1_negmod(d: u32) -> u32 {
    if (d == 0u) { return 0u; }
    return D1_M - d;
}

fn d1_mulmod(f_in: u32, d: u32) -> u32 {
    var f = f_in;
    var acc = 0u;
    var base = d;
    while (f != 0u) {
        if ((f & 1u) != 0u) { acc = d1_addmod(acc, base); }
        base = d1_addmod(base, base);
        f = f >> 1u;
    }
    return acc;
}

// lattice word as a signed angle in (-pi, pi]
fn d1_angle(P: u32) -> f32 {
    var s: i32 = i32(P);
    if (P >= (D1_M >> 1u)) { s = i32(P) - i32(D1_M); }
    return f32(s) * (D1_TWO_PI / 1474560000.0);
}

// ---- interior maps on the integer state
@group(0) @binding(0) var<storage, read_write> d1_state: array<u32>;
@group(0) @binding(1) var<storage, read> d1_cprims: array<D1Prim>;
@group(0) @binding(2) var<uniform> d1_word: vec4<u32>;      // x = reverse flag or frame, y = primitive count

@compute @workgroup_size(64)
fn d1_advance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= d1_word.y) { return; }
    var ip = d1_cprims[tid].dp;
    var il = d1_cprims[tid].dl;
    if (d1_word.x != 0u) {
        ip = d1_negmod(ip);
        il = d1_negmod(il);
    }
    d1_state[2u * tid] = d1_addmod(d1_state[2u * tid], ip);
    d1_state[2u * tid + 1u] = d1_addmod(d1_state[2u * tid + 1u], il);
}

// the direct O(1) jump of every primitive to one frame
@compute @workgroup_size(64)
fn d1_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= d1_word.y) { return; }
    d1_state[2u * tid] = d1_addmod(d1_cprims[tid].p0, d1_mulmod(d1_word.x, d1_cprims[tid].dp));
    d1_state[2u * tid + 1u] = d1_addmod(d1_cprims[tid].l0, d1_mulmod(d1_word.x, d1_cprims[tid].dl));
}

// ---- boundary evaluation
@group(0) @binding(0) var<storage, read> d1_prims: array<D1Prim>;
@group(0) @binding(1) var<uniform> d1_u: D1U;
@group(0) @binding(2) var d1_mom: texture_2d<f32>;
@group(0) @binding(3) var d1_samp: sampler;

struct D1Pt {
    c: vec3<f32>,
    t: vec3<f32>,
}

fn d1_screen(pw: vec3<f32>, camPos: vec4<f32>, right: vec4<f32>, up: vec4<f32>, fwd: vec4<f32>, halfSize: vec2<f32>, nearZ: f32) -> vec2<f32> {
    let r = pw - camPos.xyz;
    let z = max(dot(r, fwd.xyz), nearZ);
    return vec2<f32>(dot(r, right.xyz) * right.w, dot(r, up.xyz) * up.w) / z * halfSize;
}

// orbit of a point_splat or analytic_orb: centre and velocity per frame
fn d1_orbit(p: D1Prim, P: u32) -> D1Pt {
    let th = d1_angle(P);
    let ct = cos(th);
    let st = sin(th);
    var o: D1Pt;
    o.c = p.pos + p.a * ct + p.b * st;
    o.t = (p.b * ct - p.a * st) * d1_angle(p.dp);
    return o;
}

// one sample of a phase_ribbon: the harmonic torus curve at the lattice point (P, L), and its direction of travel
fn d1_ribbon(p: D1Prim, P: u32, L: u32) -> D1Pt {
    let th = d1_angle(P);
    let la = d1_angle(L);
    let ct = cos(th);
    let st = sin(th);
    let cl = cos(la);
    let sl = sin(la);
    let rho = f32((p.tag >> 8u) & 255u) * (1.0 / 255.0);
    let e = p.a * ct + p.b * st;
    let de = p.b * ct - p.a * st;
    let nx = cross(p.a, p.b);
    let nl = length(nx);
    var n = vec3<f32>(0.0);
    if (nl > 1e-20) { n = nx / nl; }
    let tube = rho * sqrt(length(p.a) * length(p.b));
    var o: D1Pt;
    o.c = p.pos + (1.0 + rho * cl) * e + (tube * sl) * n;
    o.t = d1_angle(p.dp) * (1.0 + rho * cl) * de + d1_angle(p.dl) * ((tube * cl) * n - (rho * sl) * e);
    return o;
}

// one sample of a filament_arc at u in [0, 1]: a mirror-symmetric cubic from the anchor to the end node, leaving
// the anchor along the tangent, with a helical ripple whose phase is the secondary lattice angle
fn d1_arc(p: D1Prim, u: f32, la: f32, turns: f32) -> D1Pt {
    let A = p.pos;
    let B = p.b;
    let T = p.a;
    let chord = B - A;
    let cl = length(chord);
    var ch = vec3<f32>(0.0, 0.0, 1.0);
    if (cl > 1e-20) { ch = chord / cl; }
    let T2 = 2.0 * dot(T, ch) * ch - T;
    let P1 = A + T * (1.0 / 3.0);
    let P2 = B - T2 * (1.0 / 3.0);
    let v = 1.0 - u;
    var o: D1Pt;
    o.c = v * v * v * A + 3.0 * v * v * u * P1 + 3.0 * v * u * u * P2 + u * u * u * B;
    o.t = 3.0 * (v * v * (P1 - A) + 2.0 * v * u * (P2 - P1) + u * u * (B - P2));
    let rho = f32((p.tag >> 8u) & 255u) * (1.0 / 255.0);
    if (rho > 0.0 && turns != 0.0) {
        let tl = length(o.t);
        var t = ch;
        if (tl > 1e-20) { t = o.t / tl; }
        let side = cross(ch, T);
        let sl = length(side);
        var ref_v = vec3<f32>(1.0, 0.0, 0.0);
        if (sl > 1e-12) {
            ref_v = side / sl;
        } else if (abs(ch.z) < 0.9) {
            ref_v = vec3<f32>(0.0, 0.0, 1.0);
        }
        var n1 = cross(t, ref_v);
        n1 = n1 / (length(n1) + 1e-20);
        let n2 = cross(t, n1);
        let amp = rho * 0.08 * cl;
        let env = sin(D1_PI * u);
        let ph = D1_TWO_PI * turns * u + la;
        let spin = n1 * cos(ph) + n2 * sin(ph);
        o.c = o.c + (amp * env) * spin;
        o.t = o.t + amp * (D1_PI * cos(D1_PI * u)) * spin + (amp * env * D1_TWO_PI * turns) * (n2 * cos(ph) - n1 * sin(ph));
    }
    return o;
}

// fraction of light that survives the absorbers in front of depth z along the pixel through s (pixels from the
// centre): the extinction pass leaves, per pixel, the total optical depth and its first two depth moments
fn d1_transmit(s: vec2<f32>, z: f32) -> f32 {
    if (d1_u.ext.w < 0.5 || d1_u.ext.w > 1.5) { return 1.0; }
    let uv = vec2<f32>(0.5 + s.x / d1_u.size.x, 0.5 - s.y / d1_u.size.y);
    let m = textureSampleLevel(d1_mom, d1_samp, uv, 0.0);
    if (m.x < 1e-5) { return 1.0; }
    let mu = m.y / m.x;
    let variance = max(m.z / m.x - mu * mu, d1_u.ext.z * d1_u.ext.z);
    let t = (z * d1_u.ext.y - mu) / sqrt(variance);
    return exp(-m.x / (1.0 + exp(-1.702 * t)));
}

fn d1_optical_depth(opacity: f32) -> f32 {
    return -log(max(1.0 - opacity, 1e-4));
}

// ---- point_splat and analytic_orb: one camera-facing quad per primitive
struct D1PointV {
    @builtin(position) position: vec4<f32>,
    @location(0) q: vec2<f32>,                          // splat: offset in sigmas along and across the motion; orb: offset in orb radii
    @location(1) @interpolate(flat) col: vec3<f32>,     // emission at the profile's unit value
    @location(2) @interpolate(flat) par: vec4<f32>,     // splat: core weight, halo weight, 1 / halo scale^2; orb: shell ratio, glow, edge softness; w = kind
    @location(3) @interpolate(flat) dep: vec2<f32>,     // x = optical depth at the profile's unit value, y = normalized depth
}

@vertex
fn d1_point_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> D1PointV {
    let p = d1_prims[iid];
    var o: D1PointV;
    o.position = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    o.q = vec2<f32>(0.0);
    o.col = vec3<f32>(0.0);
    o.par = vec4<f32>(0.0);
    o.dep = vec2<f32>(0.0);
    // each pass draws the primitives that act in it: absorbers in the extinction pass, emitters in the emission pass
    let absorbing = d1_u.ext.w > 1.5;
    if (p.radius <= 0.0 || (absorbing && p.opacity <= 0.0) || (!absorbing && p.intensity <= 0.0)) { return o; }
    let kind = p.tag & 255u;
    let shape = f32((p.tag >> 8u) & 255u) * (1.0 / 255.0);
    let P = d1_addmod(p.p0, d1_mulmod(d1_u.frame, p.dp));
    let L = d1_addmod(p.l0, d1_mulmod(d1_u.frame, p.dl));
    let orb = d1_orbit(p, P);
    let c = orb.c;
    let vel = orb.t;
    let rel = c - d1_u.camPos.xyz;
    let z = dot(rel, d1_u.fwd.xyz);
    if (z <= d1_u.size.z) { return o; }
    let hs = d1_u.size.xy * 0.5;
    let pxPerUnit = d1_u.fwd.w / z;
    let s0 = vec2<f32>(dot(rel, d1_u.right.xyz) * d1_u.right.w, dot(rel, d1_u.up.xyz) * d1_u.up.w) / z * hs;
    // open shutter: screen travel of the centre between shutter open and close, object and camera together
    let h = 0.5 * d1_u.arc.w;
    let mv = d1_screen(c + vel * h, d1_u.bPos, d1_u.bRight, d1_u.bUp, d1_u.bFwd, hs, d1_u.size.z)
           - d1_screen(c - vel * h, d1_u.aPos, d1_u.aRight, d1_u.aUp, d1_u.aFwd, hs, d1_u.size.z);
    let ml = length(mv);
    var along = vec2<f32>(1.0, 0.0);
    if (ml > 1e-4) { along = mv / ml; }
    var across = vec2<f32>(-along.y, along.x);
    let coc = d1_u.lens.x * abs(z - d1_u.lens.y) / z;
    let blur2 = d1_u.lens.z * d1_u.lens.z + coc * coc * (1.0 / 16.0);
    let cap = d1_u.lens.w;
    let scint = 1.0 - d1_u.emit.w * 0.5 * (1.0 - cos(d1_angle(L)));
    let gain = p.intensity * d1_u.emit.x * scint * d1_transmit(s0, z);
    let tau = d1_u.ext.x * d1_optical_depth(p.opacity);
    let rpx = p.radius * d1_u.bg.w * pxPerUnit;
    var corner = vec2<f32>(-1.0, -1.0);
    if ((vid & 1u) != 0u) { corner.x = 1.0; }
    if ((vid & 2u) != 0u) { corner.y = 1.0; }
    var ex: vec2<f32>;      // quad half extent in pixels along and across the motion
    if (kind == 3u) {
        // analytic_orb: the line integral through a ball (or a shell) of emitting gas, softened by the pixel and the lens
        let b2 = blur2 + ml * ml * (1.0 / 24.0);
        let re = min(sqrt(rpx * rpx + 2.0 * b2), cap);
        let keep = (rpx * rpx) / (re * re);
        o.q = corner * 1.75;
        ex = vec2<f32>(re * 1.75);
        along = vec2<f32>(1.0, 0.0);
        across = vec2<f32>(0.0, 1.0);
        o.par = vec4<f32>(min(shape, 0.94), 0.22, clamp(sqrt(b2) / re, 0.02, 0.5), 3.0);
        o.col = p.col * (gain * keep);
        o.dep = vec2<f32>(tau * keep, z * d1_u.ext.y);
    } else {
        // point_splat: a gaussian core of sigma radius / 2 convolved with the pixel, the lens and the shutter, plus a halo
        let sc = 0.5 * rpx;
        let sig = min(sqrt(sc * sc + blur2), cap);
        let sal = min(sqrt(sc * sc + blur2 + ml * ml * (1.0 / 12.0)), 2.0 * cap);
        let keep = (sc * sc) / (sig * sal);
        let hw = clamp(shape * d1_u.emit.z, 0.0, 0.95);
        let hsc = max(d1_u.emit.y, 1.0);
        var reach = 3.3;
        if (hw > 0.0) { reach = 3.0 * hsc; }
        o.q = corner * reach;
        ex = vec2<f32>(sal, sig) * reach;
        o.par = vec4<f32>(1.0 - hw, hw / (hsc * hsc), 1.0 / (hsc * hsc), 0.0);
        o.col = p.col * (gain * keep);
        o.dep = vec2<f32>(tau * keep, z * d1_u.ext.y);
    }
    let s = s0 + along * (corner.x * ex.x) + across * (corner.y * ex.y);
    o.position = vec4<f32>(s / hs, 0.5, 1.0);
    return o;
}

fn d1_point_profile(q: vec2<f32>, par: vec4<f32>) -> f32 {
    let r2 = dot(q, q);
    if (par.w > 2.5) {
        let s = par.x;
        let solid = sqrt(max(1.0 - r2, 0.0));
        var hollow = 0.0;
        if (s > 0.0) { hollow = s * sqrt(max(1.0 - r2 / (s * s), 0.0)); }
        // a full ball is denser toward its centre (the chord times a core-weighted density); a shell is the chord alone
        var body = solid * solid * solid;
        if (s > 0.0) { body = (solid - hollow) / (1.0 - s); }
        let edge = 1.0 - smoothstep(1.0 - par.z, 1.0 + par.z, sqrt(r2));
        return body * mix(1.0, edge, 0.35) + par.y * exp(-2.2 * r2);
    }
    return par.x * exp(-0.5 * r2) + par.y * exp(-0.5 * r2 * par.z);
}

@fragment
fn d1_point_fs(in: D1PointV) -> @location(0) vec4<f32> {
    return vec4<f32>(in.col * d1_point_profile(in.q, in.par), 0.0);
}

// extinction pass: optical depth and its first two depth moments, added per pixel
@fragment
fn d1_point_ext_fs(in: D1PointV) -> @location(0) vec4<f32> {
    let t = in.dep.x * d1_point_profile(in.q, in.par);
    return vec4<f32>(t, t * in.dep.y, t * in.dep.y * in.dep.y, 0.0);
}

// ---- phase_ribbon and filament_arc: one camera-facing strip per primitive
// Across the strip the picture is the box of the physical half-width convolved with one kernel whose variance is
// the pixel, the lens and the open shutter (camera travel across the strip, L^2 / 12).  The kernel integrates to
// one, so a strip thinner than a pixel keeps its light.
struct D1CurveV {
    @builtin(position) position: vec4<f32>,
    @location(0) col: vec3<f32>,
    @location(1) dep: vec2<f32>,                         // x = optical depth, y = normalized depth
    @location(2) @interpolate(linear, center) d: f32,
    @location(3) @interpolate(linear, center) w: f32,
    @location(4) @interpolate(linear, center) a: f32,
}

@vertex
fn d1_curve_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> D1CurveV {
    let p = d1_prims[iid];
    var o: D1CurveV;
    o.position = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    o.col = vec3<f32>(0.0);
    o.dep = vec2<f32>(0.0);
    o.d = 0.0;
    o.w = 0.0;
    o.a = 1.0;
    let absorbing = d1_u.ext.w > 1.5;
    if (p.radius <= 0.0 || (absorbing && p.opacity <= 0.0) || (!absorbing && p.intensity <= 0.0)) { return o; }
    let kind = p.tag & 255u;
    var k = vid >> 1u;
    var sgn = -1.0;
    if ((vid & 1u) != 0u) { sgn = 1.0; }
    var pt: D1Pt;
    var half_w: f32;
    var lum: f32;
    if (kind == 1u) {
        // the trail is the same primitive at earlier frames: sample k sits (n - 1 - k) strides back on the lattice
        let n = max(d1_u.trailSamples, 2u);
        k = min(k, n - 1u);
        let back = ((n - 1u - k) * d1_u.trailStride) % D1_M;
        var fk = d1_u.frame + (D1_M - back);
        if (d1_u.frame >= back) { fk = d1_u.frame - back; }
        let P = d1_addmod(p.p0, d1_mulmod(fk, p.dp));
        let L = d1_addmod(p.l0, d1_mulmod(fk, p.dl));
        pt = d1_ribbon(p, P, L);
        let sf = f32(k) / f32(n - 1u);
        half_w = p.radius * (0.22 + 0.78 * pow(sf, 1.25));
        lum = 0.03 + 0.97 * pow(sf, 1.85);
    } else {
        let n = max(d1_u.arcSamples, 2u);
        k = min(k, n - 1u);
        let uu = f32(k) / f32(n - 1u);
        let P = d1_addmod(p.p0, d1_mulmod(d1_u.frame, p.dp));
        let L = d1_addmod(p.l0, d1_mulmod(d1_u.frame, p.dl));
        pt = d1_arc(p, uu, d1_angle(L), d1_u.arc.x);
        // a pulse of light travels the arc at the primary lattice phase
        var du = uu - f32(P) * (1.0 / 1474560000.0);
        du = du - floor(du + 0.5);
        let pulse = exp(-(du * du) / max(d1_u.arc.z * d1_u.arc.z, 1e-6));
        lum = d1_u.arc.y + (1.0 - d1_u.arc.y) * pulse;
        half_w = p.radius * (0.30 + 0.70 * sin(D1_PI * uu));
    }
    let c = pt.c;
    let tang = pt.t;
    let tl = length(tang);
    half_w = half_w * d1_u.bg.w;
    if (tl <= 1e-20 || half_w <= 0.0) { return o; }
    let relc = c - d1_u.camPos.xyz;
    let zv = dot(relc, d1_u.fwd.xyz);
    let sd = cross(tang / tl, -relc);
    let sl = length(sd);
    if (sl <= 1e-12) { return o; }
    let dir = sd / sl;
    let zc = max(abs(zv), d1_u.size.z);
    let pxPerUnit = d1_u.fwd.w / zc;
    let wpx = half_w * pxPerUnit;
    let hs = d1_u.size.xy * 0.5;
    let s0 = d1_screen(c, d1_u.camPos, d1_u.right, d1_u.up, d1_u.fwd, hs, d1_u.size.z);
    let s1 = d1_screen(c + dir * (4.0 / pxPerUnit), d1_u.camPos, d1_u.right, d1_u.up, d1_u.fwd, hs, d1_u.size.z);
    var nrm = s1 - s0;
    let nl = length(nrm);
    if (nl > 1e-5) { nrm = nrm / nl; } else { nrm = vec2<f32>(0.0); }
    let mv = d1_screen(c, d1_u.bPos, d1_u.bRight, d1_u.bUp, d1_u.bFwd, hs, d1_u.size.z)
           - d1_screen(c, d1_u.aPos, d1_u.aRight, d1_u.aUp, d1_u.aFwd, hs, d1_u.size.z);
    let lperp = dot(mv, nrm);
    let coc = d1_u.lens.x * abs(zc - d1_u.lens.y) / zc;
    let sig2 = d1_u.lens.z * d1_u.lens.z + coc * coc * (1.0 / 16.0) + lperp * lperp * (1.0 / 12.0);
    let ka = min(sqrt(5.0 * sig2), d1_u.lens.w);
    let we = wpx + ka;
    let rel = relc + dir * (sgn * we / pxPerUnit);
    let xv = dot(rel, d1_u.right.xyz);
    let yv = dot(rel, d1_u.up.xyz);
    let z2 = dot(rel, d1_u.fwd.xyz);
    let nz = d1_u.size.z;
    let fz = d1_u.size.w;
    o.position = vec4<f32>(xv * d1_u.right.w, yv * d1_u.up.w, (z2 - nz) * fz / (fz - nz), z2);
    let fade = smoothstep(nz, 4.0 * nz, zv);
    o.col = p.col * (p.intensity * d1_u.emit.x * lum * fade * d1_transmit(s0, zc));
    o.dep = vec2<f32>(d1_u.ext.x * d1_optical_depth(p.opacity) * fade, zc * d1_u.ext.y);
    o.d = sgn * we;
    o.w = wpx;
    o.a = ka;
    return o;
}

fn d1_curve_cov(d: f32, w: f32, a: f32) -> f32 {
    return smoothstep(-a, a, d + w) - smoothstep(-a, a, d - w);
}

@fragment
fn d1_curve_fs(in: D1CurveV) -> @location(0) vec4<f32> {
    return vec4<f32>(in.col * d1_curve_cov(in.d, in.w, in.a), 0.0);
}

@fragment
fn d1_curve_ext_fs(in: D1CurveV) -> @location(0) vec4<f32> {
    let t = in.dep.x * d1_curve_cov(in.d, in.w, in.a);
    return vec4<f32>(t, t * in.dep.y, t * in.dep.y * in.dep.y, 0.0);
}

// ---- boundary read-out for the points mode: the head sample of every primitive with its lattice point
struct D1BoundaryPoint {
    pos: vec3<f32>,
    p: u32,
    tang: vec3<f32>,
    l: u32,
}

@group(0) @binding(4) var<storage, read_write> d1_bound: array<D1BoundaryPoint>;

@compute @workgroup_size(64)
fn d1_boundary(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= arrayLength(&d1_bound)) { return; }
    let p = d1_prims[tid];
    let kind = p.tag & 255u;
    let P = d1_addmod(p.p0, d1_mulmod(d1_u.frame, p.dp));
    let L = d1_addmod(p.l0, d1_mulmod(d1_u.frame, p.dl));
    var pt: D1Pt;
    if (kind == 1u) {
        pt = d1_ribbon(p, P, L);
    } else if (kind == 2u) {
        pt = d1_arc(p, 0.5, d1_angle(L), d1_u.arc.x);
    } else {
        pt = d1_orbit(p, P);
    }
    var q: D1BoundaryPoint;
    q.pos = pt.c;
    q.p = P;
    q.tang = pt.t;
    q.l = L;
    d1_bound[tid] = q;
}

// ---- post: multi-scale bloom, film curve, display encoding
struct D1FsV {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn d1_fs_vs(@builtin(vertex_index) vid: u32) -> D1FsV {
    let p = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    var o: D1FsV;
    o.position = vec4<f32>(p * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}

@group(0) @binding(0) var d1_psamp: sampler;
@group(0) @binding(1) var d1_tex0: texture_2d<f32>;
@group(0) @binding(2) var d1_tex1: texture_2d<f32>;
@group(0) @binding(3) var d1_tex2: texture_2d<f32>;
@group(0) @binding(4) var<uniform> d1_pu: D1U;
@group(0) @binding(5) var<uniform> d1_k: vec4<f32>;

fn d1_finite(c: vec3<f32>) -> vec3<f32> {
    return clamp(c, vec3<f32>(0.0), vec3<f32>(60000.0));
}

// bloom source at half size: the 2 x 2 box of the accumulation buffer, above the threshold
@fragment
fn d1_bright_fs(in: D1FsV) -> @location(0) vec4<f32> {
    let dim = vec2<i32>(textureDimensions(d1_tex0));
    let hi = dim - vec2<i32>(1);
    let p = vec2<i32>(in.position.xy) * 2;
    var c = d1_finite(textureLoad(d1_tex0, min(p, hi), 0).rgb)
          + d1_finite(textureLoad(d1_tex0, min(p + vec2<i32>(1, 0), hi), 0).rgb)
          + d1_finite(textureLoad(d1_tex0, min(p + vec2<i32>(0, 1), hi), 0).rgb)
          + d1_finite(textureLoad(d1_tex0, min(p + vec2<i32>(1, 1), hi), 0).rgb);
    c = c * 0.25;
    if (d1_pu.post.y >= 0.0) {
        let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)) * d1_pu.tone.x;
        c = c * clamp((lum - d1_pu.post.y) * 0.5, 0.0, 1.0);
    }
    return vec4<f32>(c, 1.0);
}

@fragment
fn d1_down_fs(in: D1FsV) -> @location(0) vec4<f32> {
    let px = vec2<f32>(1.0) / vec2<f32>(textureDimensions(d1_tex0));
    var c = textureSample(d1_tex0, d1_psamp, in.uv).rgb * 4.0;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(-1.0, -1.0)).rgb;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(1.0, -1.0)).rgb;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(-1.0, 1.0)).rgb;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(1.0, 1.0)).rgb;
    return vec4<f32>(c / 8.0, 1.0);
}

@fragment
fn d1_up_fs(in: D1FsV) -> @location(0) vec4<f32> {
    let px = vec2<f32>(0.5) / vec2<f32>(textureDimensions(d1_tex0));
    var c = textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(-2.0, 0.0)).rgb;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(2.0, 0.0)).rgb;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(0.0, -2.0)).rgb;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(0.0, 2.0)).rgb;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(-1.0, 1.0)).rgb * 2.0;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(1.0, 1.0)).rgb * 2.0;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(-1.0, -1.0)).rgb * 2.0;
    c = c + textureSample(d1_tex0, d1_psamp, in.uv + px * vec2<f32>(1.0, -1.0)).rgb * 2.0;
    return vec4<f32>(c * (d1_k.x / 12.0), 1.0);
}

fn d1_log10(v: vec3<f32>) -> vec3<f32> {
    return log(v) * D1_INV_LN10;
}

// the filmic tone curve of the legacy pipeline (aces fit with toe 0.55, shoulder 0.26), slope from the scene
fn d1_film_curve(ap1: vec3<f32>, slope: f32) -> vec3<f32> {
    let AP1_2_AP0 = mat3x3<f32>(
        vec3<f32>(0.6954522414, 0.0447945634, -0.0055258826),
        vec3<f32>(0.1406786965, 0.8596711185, 0.0040252103),
        vec3<f32>(0.1638690622, 0.0955343182, 1.0015006723)
    );
    let AP0_2_AP1 = mat3x3<f32>(
        vec3<f32>(1.4514393161, -0.0765537734, 0.0083161484),
        vec3<f32>(-0.2365107469, 1.1762296998, -0.0060324498),
        vec3<f32>(-0.2149285693, -0.0996759264, 0.9977163014)
    );
    let AP1_Y = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
    var ap0 = AP1_2_AP0 * ap1;
    let mn = min(ap0.r, min(ap0.g, ap0.b));
    let mx = max(ap0.r, max(ap0.g, ap0.b));
    let sat = (max(mx, 1e-10) - max(mn, 1e-10)) / max(mx, 1e-2);
    let r = ap0.r;
    let g = ap0.g;
    let b = ap0.b;
    let chroma = sqrt(max(b * (b - g) + g * (g - r) + r * (r - b), 0.0));
    let yc = (b + g + r + 1.75 * chroma) / 3.0;
    let sx = (sat - 0.4) / 0.2;
    let sg = select(1.0, -1.0, sx < 0.0);
    let tt = max(1.0 - abs(0.5 * sx), 0.0);
    let sig = (1.0 + sg * (1.0 - tt * tt)) * 0.5;
    let glowGain = 0.05 * sig;
    let glowMid: f32 = 0.08;
    var glow: f32;
    if (yc <= (2.0 / 3.0) * glowMid) {
        glow = glowGain;
    } else if (yc >= 2.0 * glowMid) {
        glow = 0.0;
    } else {
        glow = glowGain * (glowMid / yc - 0.5);
    }
    ap0 = ap0 * (1.0 + glow);
    var hue: f32 = 0.0;
    if (!(ap0.r == ap0.g && ap0.g == ap0.b)) {
        hue = (180.0 / D1_PI) * atan2(sqrt(3.0) * (ap0.g - ap0.b), 2.0 * ap0.r - ap0.g - ap0.b);
    }
    if (hue < 0.0) { hue = hue + 360.0; }
    var ch = hue;
    if (ch > 180.0) { ch = ch - 360.0; }
    var hw = smoothstep(0.0, 1.0, 1.0 - abs(2.0 * ch / 135.0));
    hw = hw * hw;
    ap0.r = ap0.r + hw * sat * (0.03 - ap0.r) * (1.0 - 0.82);
    var wc = max(AP0_2_AP1 * ap0, vec3<f32>(0.0));
    wc = mix(vec3<f32>(dot(wc, AP1_Y)), wc, 0.96);

    let toe: f32 = 0.55;
    let shoulder: f32 = 0.26;
    let blackClip: f32 = 0.0;
    let whiteClip: f32 = 0.04;
    let toeScale = 1.0 + blackClip - toe;
    let shoulderScale = 1.0 + whiteClip - shoulder;
    let inMatch: f32 = 0.18;
    let outMatch: f32 = 0.18;
    let bt = (outMatch + blackClip) / toeScale - 1.0;
    let toeMatch = log(inMatch) * D1_INV_LN10 - 0.5 * log((1.0 + bt) / (1.0 - bt)) * (toeScale / slope);
    let straightMatch = (1.0 - toe) / slope - toeMatch;
    let shoulderMatch = shoulder / slope - straightMatch;
    let lc = d1_log10(max(wc, vec3<f32>(1e-10)));
    let straight = slope * (lc + straightMatch);
    var toeC = (-blackClip) + (2.0 * toeScale) / (1.0 + exp((-2.0 * slope / toeScale) * (lc - toeMatch)));
    var shC = (1.0 + whiteClip) - (2.0 * shoulderScale) / (1.0 + exp((2.0 * slope / shoulderScale) * (lc - shoulderMatch)));
    toeC = select(straight, toeC, lc < vec3<f32>(toeMatch));
    shC = select(straight, shC, lc > vec3<f32>(shoulderMatch));
    var t = clamp((lc - toeMatch) / (shoulderMatch - toeMatch), vec3<f32>(0.0), vec3<f32>(1.0));
    if (shoulderMatch < toeMatch) {
        t = vec3<f32>(1.0) - t;
    }
    t = (vec3<f32>(3.0) - 2.0 * t) * t * t;
    var tone = mix(toeC, shC, t);
    tone = mix(vec3<f32>(dot(tone, AP1_Y)), tone, 0.93);
    return max(tone, vec3<f32>(0.0));
}

// agx: log2 encoding over 16.5 stops inside the agx primaries, a sigmoid, the look (contrast power and saturation
// on the encoded value), and the outset back to display linear
fn d1_agx(c: vec3<f32>, power: f32, sat: f32) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116)
    );
    let minEv: f32 = -12.47393;
    let maxEv: f32 = 4.026069;
    var v = inset * max(c, vec3<f32>(0.0));
    v = clamp(log2(max(v, vec3<f32>(1e-10))), vec3<f32>(minEv), vec3<f32>(maxEv));
    v = (v - vec3<f32>(minEv)) / (maxEv - minEv);
    let v2 = v * v;
    let v4 = v2 * v2;
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - vec3<f32>(0.00232);
    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(power));
    let l = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    v = vec3<f32>(l) + sat * (v - vec3<f32>(l));
    v = outset * v;
    return pow(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}

fn d1_hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn d1_tone_fs(in: D1FsV) -> @location(0) vec4<f32> {
    let hi = vec2<i32>(textureDimensions(d1_tex0)) - vec2<i32>(1);
    var c = d1_finite(textureLoad(d1_tex0, min(vec2<i32>(in.position.xy), hi), 0).rgb)
          + textureSample(d1_tex1, d1_psamp, in.uv).rgb * d1_pu.post.x;
    var bg = d1_pu.bg.rgb;
    let m = textureSample(d1_tex2, d1_psamp, in.uv).x;
    if (d1_pu.ext.w > 0.5) { bg = bg * exp(-m); }
    c = c + bg;
    // vignette: cos^4 of the angle to a corner at radius sqrt(2) for any aspect ratio
    let asp = d1_pu.size.y / d1_pu.size.x;
    let q = (in.uv - vec2<f32>(0.5)) * vec2<f32>(1.0, asp) * (2.0 * 1.41421356 / sqrt(1.0 + asp * asp)) * d1_pu.tone.w;
    let vig = 1.0 / (1.0 + dot(q, q));
    c = c * (d1_pu.tone.x * vig * vig);
    var lin: vec3<f32>;
    if (d1_pu.post.z > 0.0) {
        lin = d1_agx(c, d1_pu.post.z, d1_pu.tone.z);
    } else {
        let sRGB_2_AP1 = mat3x3<f32>(
            vec3<f32>(0.61319, 0.07021, 0.02062),
            vec3<f32>(0.33951, 0.91634, 0.10957),
            vec3<f32>(0.04737, 0.01345, 0.86961)
        );
        let AP1_2_sRGB = mat3x3<f32>(
            vec3<f32>(1.70505, -0.13026, -0.02400),
            vec3<f32>(-0.62179, 1.14080, -0.12897),
            vec3<f32>(-0.08326, -0.01055, 1.15297)
        );
        let AP1_Y = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
        var ap1 = sRGB_2_AP1 * c;
        ap1 = max(mix(vec3<f32>(dot(ap1, AP1_Y)), ap1, d1_pu.tone.z), vec3<f32>(0.0));
        lin = clamp(AP1_2_sRGB * d1_film_curve(ap1, d1_pu.tone.y), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let lo = lin * 12.92;
    let hi3 = 1.055 * pow(max(lin, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    let srgb = select(hi3, lo, lin <= vec3<f32>(0.0031308));
    let dither = (d1_hash12(in.position.xy) - 0.5) * d1_pu.post.w;
    return vec4<f32>(clamp(srgb + vec3<f32>(dither), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
