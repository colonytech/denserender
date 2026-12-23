#!/usr/bin/env python3
"""scene_builder.py — Universal Softspace Scene Pack Compiler for denserender.

Compiles declarative JSON scene specifications, built-in procedural presets and
external point-cloud or filament files into binary Softspace state packs directly
executable by both the native Apple Silicon Metal engine (`denserender_metal`) and
the cross-platform Rust/wgpu Vulkan/Metal/DX12 engine (`denserender_wgpu`).

Two protocols share one lattice. `drsp1` is the universal scene protocol: a stream
of 80-byte primitives (`point_splat`, `phase_ribbon`, `filament_arc`,
`analytic_orb`) in `drsp1_primitives.bin`. `aquarius-legacy` is the twelve-vessel
loop pack (`particles.bin`, `tables.bin`).

Every particle state lives on the exact integer modular lattice Z_M x Z_M
(M = 22,500 * 2^16 = 1,474,560,000 = 2^18 * 3^2 * 5^4), guaranteeing bijective
zero-erasure stepping, algebraic O(1) frame composition, and exact uncompute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

UNITS_PER_PERIOD = 22500
LATTICE_SHIFT = 16
MMOD = UNITS_PER_PERIOD << LATTICE_SHIFT  # 1,474,560,000
TABLE_N = 16384

SS_SEAL_DOMAIN_SCENE = 0x44525343  # 'DRSC'
DEFAULT_SCENE_SEAL_KEY = b"DENSERENDER224S9"
_SS_PREFIX = 0x3F000000
_SS_MANTISSA = 0x007FFFFF
_MAGIC_HWMO = 0x4F4D5748  # "HWMO" LE


def _rol64(x: int, n: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return ((x << n) | (x >> (64 - n))) & 0xFFFFFFFFFFFFFFFF


def _ror32(x: int, n: int) -> int:
    x &= 0xFFFFFFFF
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def _sipround(v0: int, v1: int, v2: int, v3: int) -> Tuple[int, int, int, int]:
    v0 = (v0 + v1) & 0xFFFFFFFFFFFFFFFF
    v1 = _rol64(v1, 13) ^ v0
    v0 = _rol64(v0, 32)
    v2 = (v2 + v3) & 0xFFFFFFFFFFFFFFFF
    v3 = _rol64(v3, 16) ^ v2
    v0 = (v0 + v3) & 0xFFFFFFFFFFFFFFFF
    v3 = _rol64(v3, 21) ^ v0
    v2 = (v2 + v1) & 0xFFFFFFFFFFFFFFFF
    v1 = _rol64(v1, 17) ^ v2
    v2 = _rol64(v2, 32)
    return v0, v1, v2, v3


def siphash24_128(key16: bytes, msg: bytes) -> bytes:
    """Canonical SipHash-2-4-128 byte-exact with Rust hwm1_oracle::siphash24_128."""
    k0, k1 = struct.unpack("<2Q", key16)
    v0 = 0x736F6D6570736575 ^ k0
    v1 = 0x646F72616E646F6D ^ k1 ^ 0xEE
    v2 = 0x6C7967656E657261 ^ k0
    v3 = 0x7465646279746573 ^ k1
    full = (len(msg) // 8) * 8
    for off in range(0, full, 8):
        (m,) = struct.unpack_from("<Q", msg, off)
        v3 ^= m
        v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
        v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
        v0 ^= m
    b = (len(msg) & 0xFF) << 56
    for i, byte in enumerate(msg[full:]):
        b |= byte << (8 * i)
    v3 ^= b
    v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    v0 ^= b
    v2 ^= 0xEE
    for _ in range(4):
        v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    h0 = (v0 ^ v1 ^ v2 ^ v3) & 0xFFFFFFFFFFFFFFFF
    v1 ^= 0xDD
    for _ in range(4):
        v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    h1 = (v0 ^ v1 ^ v2 ^ v3) & 0xFFFFFFFFFFFFFFFF
    return struct.pack("<2Q", h0, h1)


def _merkle16_sha256(payload: bytes) -> bytes:
    n = len(payload)
    chunk = (n + 15) // 16 if n else 0
    lv = []
    for i in range(16):
        off = i * chunk
        part = payload[off : min(off + chunk, n)] if off < n else b""
        lv.append(hashlib.sha256(part).digest())
    while len(lv) > 1:
        lv = [hashlib.sha256(lv[2 * i] + lv[2 * i + 1]).digest() for i in range(len(lv) // 2)]
    return lv[0]


def _ss_pass_h_mac32(m0: int, m1: int, m2: int, idx: int, key: int) -> int:
    a = (m0 ^ ((key + 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
    b = (m1 ^ (((idx * 2654435761) + 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
    c = (m2 ^ ((((key ^ idx) * 2246822519) + 0xC2B2AE35) & 0xFFFFFFFF)) & 0xFFFFFFFF
    a = (a + b) & 0xFFFFFFFF
    c = _ror32(c ^ a, 13)
    b = (b + c) & 0xFFFFFFFF
    a = _ror32(a ^ b, 7)
    c = (c + a) & 0xFFFFFFFF
    b = _ror32(b ^ c, 17)
    a = (a + b) & 0xFFFFFFFF
    c = _ror32(c ^ a, 11)
    return ((a ^ b ^ c) * 0x27D4EB2F) & 0xFFFFFFFF


def _ss_pack_carrier(bits56: int, trit: int, idx: int, key: int) -> Tuple[int, int, int, int]:
    lo = ((bits56 & 0xFFFFFFFF) ^ ((idx * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
    hi = (((bits56 >> 32) & 0xFFFFFFFF) ^ ((idx * 2246822519 + 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFF
    parity = (lo ^ hi ^ ((trit * 0x5A5) & 0xFFFFFFFF)) & 0x7FF
    a = lo & _SS_MANTISSA
    b = ((lo >> 23) | ((hi & 0x3FFF) << 9)) & _SS_MANTISSA
    c = ((hi >> 14) | ((trit & 3) << 10) | (parity << 12)) & _SS_MANTISSA
    return (_SS_PREFIX | a, _SS_PREFIX | b, _SS_PREFIX | c, _ss_pass_h_mac32(a, b, c, idx, key))


def _ss_derive_subkeys(key16: bytes, domain: int) -> Tuple[Tuple[int, int, int, int], int]:
    d01 = siphash24_128(key16, struct.pack("<I4sQ", domain, b"LANE", 0x5345414C32323439))
    d23 = siphash24_128(key16, struct.pack("<I4sQ", domain, b"LAN2", 0x5345414C32323439))
    dc = siphash24_128(key16, struct.pack("<I4sQ", domain, b"CARR", 0x5345414C32323439))
    k0, k1 = struct.unpack("<2Q", d01)
    k2, k3 = struct.unpack("<2Q", d23)
    (ckey,) = struct.unpack_from("<I", dc, 0)
    return (k0, k1, k2, k3), ckey


def canonical_scene_pack_payload(scene_dir: Path) -> bytes:
    """Canonical framing matching Rust state::canonical_scene_pack_payload."""
    parts = [
        (scene_dir / "consts.json").read_bytes(),
        (scene_dir / "particles.bin").read_bytes(),
        (scene_dir / "tables.bin").read_bytes(),
    ]
    out = bytearray()
    for blob in parts:
        out.extend(struct.pack("<Q", len(blob)))
        out.extend(blob)
    return bytes(out)


def ss_seal_pack_224(
    payload: bytes,
    domain: int = SS_SEAL_DOMAIN_SCENE,
    epoch: int = 1,
    key16: bytes = DEFAULT_SCENE_SEAL_KEY,
) -> bytes:
    """Byte-exact 224 B IMP-9 seal (64 B Pass-H header + 160 B HWM1-ORACLE)."""
    (k0, k1, k2, k3), ckey = _ss_derive_subkeys(key16, domain)
    term_key = struct.pack("<2Q", k0 ^ k2, k1 ^ k3)
    nbytes = len(payload)
    count = (nbytes + 6) // 7 if nbytes else 1
    sum_lo = 0
    sum_hi = 0
    for idx in range(count):
        off = idx * 7
        chunk = payload[off : min(off + 7, nbytes)] if off < nbytes else b""
        bits56 = int.from_bytes(chunk, "little")
        w0, w1, w2, w3 = _ss_pack_carrier(bits56, 0, idx, ckey)
        td = siphash24_128(term_key, struct.pack("<Q4I", idx, w0, w1, w2, w3))
        tlo, thi = struct.unpack("<2Q", td)
        sum_lo = (sum_lo + tlo) & 0xFFFFFFFFFFFFFFFF
        sum_hi = (sum_hi + thi) & 0xFFFFFFFFFFFFFFFF

    hk = struct.pack("<2Q", k0 ^ 0x4845414445523031, k3 ^ 0x4845414445523032)
    meta = (domain & 0xFFFFFFFF) | ((epoch & 0xFFFFFFFF) << 32)
    tag = siphash24_128(hk, struct.pack("<4Q", sum_lo, sum_hi, nbytes, meta))
    t0, t1 = struct.unpack("<2Q", tag)
    hkey = ckey ^ 0x5345414C
    m56 = (1 << 56) - 1
    hbits = (
        (nbytes & 0xFFFFFFFF) | ((domain & 0xFFFFFF) << 32),
        ((domain >> 24) & 0xFF) | ((epoch & 0xFFFFFFFF) << 8) | ((t0 & 0xFFFF) << 40),
        ((t0 >> 16) | (t1 << 48)) & m56,
        t1 >> 8,
    )
    hdr64 = bytearray()
    for j, hb in enumerate(hbits):
        hdr64.extend(struct.pack("<4I", *_ss_pack_carrier(hb, 2, j, hkey)))
    hdr64_bytes = bytes(hdr64)

    world_root = hashlib.sha256(hdr64_bytes + struct.pack("<3Q", sum_lo, sum_hi, nbytes)).digest()
    dk_chain = hashlib.sha256(b"DKCH" + world_root).digest()
    prev_hash = hashlib.sha256(struct.pack("<I", domain)).digest()
    m16 = _merkle16_sha256(hdr64_bytes)
    prefix144 = struct.pack("<IIQ", _MAGIC_HWMO, domain, epoch) + dk_chain + prev_hash + world_root + m16
    sip16 = siphash24_128(key16, prefix144)
    return hdr64_bytes + prefix144 + sip16


def ss_seal_verify_224(
    seal224: bytes,
    payload: bytes,
    domain: int = SS_SEAL_DOMAIN_SCENE,
    epoch: int = 1,
    key16: bytes = DEFAULT_SCENE_SEAL_KEY,
) -> Dict[str, Any]:
    if len(seal224) != 224:
        return {"ok": False, "status": "nonconforming_peer", "seal_bytes": len(seal224)}
    expected = ss_seal_pack_224(payload, domain=domain, epoch=epoch, key16=key16)
    ok = hashlib.sha256(seal224).digest() == hashlib.sha256(expected).digest() and seal224 == expected
    return {
        "ok": ok,
        "status": "verified" if ok else "altered",
        "seal_bytes": len(seal224),
        "epoch": epoch,
        "payload_bytes": len(payload),
        "seal224_sha256": hashlib.sha256(seal224).hexdigest(),
    }


# Standard Oklab conversion matrices (Bjorn Ottosson)
OKLAB_M1 = [
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
]
OKLAB_M2 = [
    [0.2104542553, 0.793617785, -0.0040720468],
    [1.9779984951, -2.428592205, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.808675766],
]
OKLAB_M1_INV = [
    [4.076741661347994, -3.3077115904081933, 0.23096992872942793],
    [-1.2684380040921763, 2.6097574006633715, -0.3413193963102196],
    [-0.004196086541837074, -0.7034186144594495, 1.7076147009309446],
]
OKLAB_M2_INV = [
    [0.9999999984505196, 0.3963377921737678, 0.21580375806075877],
    [1.0000000088817607, -0.10556134232365633, -0.0638541747717059],
    [1.0000000546724108, -0.08948418209496574, -1.2914855378640917],
]

PRESETS: Dict[str, Dict[str, Any]] = {
    "torus-lattice": {
        "description": "Balanced 12-vessel toroidal vortex lattice with orbital camera",
        "n_flow": 36000,
        "n_twins": 1440,
        "n_channels": 1440,
        "n_detail": 4800,
        "r_ring": 8.4,
        "r_vessel": 1.6,
        "h_vessel": 0.96,
        "shell_n_turns": [16, 15, 14, 13, 12],
        "shell_a": [0.13, 0.29, 0.37, 0.42, 0.455],
        "shell_warp": [0.22, 0.16, 0.11, 0.07, 0.04],
        "frames": 300,
        "camera_mode": "orbit",
        "orbit_radius": 21.0,
        "orbit_elevation_deg": [14.0, 56.0],
        "lens_mm": 38.0,
        "fstop": 4.0,
        "seed": 4201,
    },
    "ribbon-halo": {
        "description": "High-density fast-swirl halo lattice with low sweeping camera",
        "n_flow": 96000,
        "n_twins": 2160,
        "n_channels": 2400,
        "n_detail": 12000,
        "r_ring": 9.2,
        "r_vessel": 1.75,
        "h_vessel": 1.05,
        "shell_n_turns": [20, 18, 16, 14, 12],
        "shell_a": [0.15, 0.31, 0.39, 0.43, 0.46],
        "shell_warp": [0.26, 0.19, 0.13, 0.08, 0.05],
        "frames": 600,
        "camera_mode": "sweep",
        "orbit_radius": 18.5,
        "orbit_elevation_deg": [8.0, 34.0],
        "lens_mm": 32.0,
        "fstop": 5.6,
        "seed": 7711,
    },
    "smoke-fast": {
        "description": "Compact 6,000-particle scene for rapid shader and pipeline checks",
        "n_flow": 4800,
        "n_twins": 240,
        "n_channels": 480,
        "n_detail": 480,
        "r_ring": 8.4,
        "r_vessel": 1.6,
        "h_vessel": 0.96,
        "shell_n_turns": [16, 15, 14, 13, 12],
        "shell_a": [0.13, 0.29, 0.37, 0.42, 0.455],
        "shell_warp": [0.20, 0.15, 0.10, 0.06, 0.04],
        "frames": 90,
        "camera_mode": "orbit",
        "orbit_radius": 22.0,
        "orbit_elevation_deg": [18.0, 42.0],
        "lens_mm": 40.0,
        "fstop": 4.0,
        "seed": 1337,
    },
}


class SplitMix64:
    """Deterministic cross-platform PRNG for reproducible scene state compilation."""

    def __init__(self, seed: int) -> None:
        self.s = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def f01(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))


def angle_to_lattice(rad: float) -> int:
    turns = (rad / math.tau) % 1.0
    return int(round(turns * MMOD)) % MMOD


def invert_vortex_phase_table(warp: float) -> List[float]:
    """Invert psi(theta) = theta + warp * sin(theta) onto the 16,384-sample uniform psi grid."""
    out: List[float] = []
    w = max(-0.85, min(0.85, float(warp)))
    for i in range(TABLE_N):
        psi = (i / float(TABLE_N)) * math.tau
        th = psi
        for _ in range(7):
            f = th + w * math.sin(th) - psi
            df = 1.0 + w * math.cos(th)
            th -= f / df
        g = ((th - psi + math.pi) % math.tau) - math.pi
        out.append(g)
    return out


def _norm3(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-12:
        return (0.0, 1.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def build_camera_track(
    n_frames: int,
    r_ring: float,
    orbit_radius: float,
    elev_range_deg: List[float],
    lens_mm: float,
    fstop: float,
    mode: str,
    portrait: bool,
) -> bytes:
    """Generate smooth closed-loop C-infinity camera records (20 float64 per frame)."""
    buf = bytearray()
    el_lo = math.radians(float(elev_range_deg[0]))
    el_hi = math.radians(float(elev_range_deg[1]))
    fbw, fbh = (20.25, 36.0) if portrait else (36.0, 20.25)
    hero_x, hero_y = r_ring, 0.0

    for f in range(n_frames + 1):
        u = f / float(max(1, n_frames))
        az = math.tau * u
        if mode == "sweep":
            el = el_lo + (el_hi - el_lo) * (0.5 - 0.5 * math.cos(math.tau * u))
            rad = orbit_radius * (1.0 - 0.28 * math.sin(math.tau * u) ** 2)
        else:
            el = el_lo + (el_hi - el_lo) * (0.5 - 0.5 * math.cos(2.0 * math.tau * u))
            rad = orbit_radius * (1.0 + 0.12 * math.cos(math.tau * u))

        px = rad * math.cos(el) * math.cos(az)
        py = rad * math.cos(el) * math.sin(az)
        pz = rad * math.sin(el) + 0.35

        tx = 0.25 * r_ring * math.cos(az + 0.4)
        ty = 0.25 * r_ring * math.sin(az + 0.4)
        tz = 0.0

        fwd = _norm3((tx - px, ty - py, tz - pz))
        right = _norm3(_cross3(fwd, (0.0, 0.0, 1.0)))
        up = _norm3(_cross3(right, fwd))

        focus_dist = math.sqrt((tx - px) ** 2 + (ty - py) ** 2 + (tz - pz) ** 2)
        hero_dist = math.sqrt((hero_x - px) ** 2 + (hero_y - py) ** 2 + pz ** 2)

        buf.extend(
            struct.pack(
                "<20d",
                float(f),
                f / 30.0,
                px, py, pz,
                fwd[0], fwd[1], fwd[2],
                right[0], right[1], right[2],
                up[0], up[1], up[2],
                float(lens_mm),
                fbw,
                fbh,
                float(fstop),
                focus_dist,
                hero_dist,
            )
        )
    return bytes(buf)


def build_scene_pack(spec: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = SplitMix64(int(spec.get("seed", 4201)))

    n_flow = int(spec.get("n_flow", 36000))
    n_twins = int(spec.get("n_twins", 1440))
    n_channels = int(spec.get("n_channels", 1440))
    n_detail = int(spec.get("n_detail", 4800))
    n_total = n_flow + n_twins + n_channels + n_detail

    r_ring = float(spec.get("r_ring", 8.4))
    r_vessel = float(spec.get("r_vessel", 1.6))
    h_vessel = float(spec.get("h_vessel", 0.96))
    shell_n_turns = [int(x) for x in spec.get("shell_n_turns", [16, 15, 14, 13, 12])]
    shell_a = [float(x) for x in spec.get("shell_a", [0.13, 0.29, 0.37, 0.42, 0.455])]
    shell_warp = [float(x) for x in spec.get("shell_warp", [0.22, 0.16, 0.11, 0.07, 0.04])]
    frames = int(spec.get("frames", 300))

    # 1. Build 32-byte particle records: <3I5f -> (p0, l0, meta, rad, a, b, c, d)
    pbuf = bytearray(n_total * 32)
    off = 0

    def put(p0: int, l0: int, kind: int, vessel: int, sidx: int, chan: int, rad: float, a: float, b: float, c: float, d: float) -> None:
        nonlocal off
        meta = (kind & 3) | ((vessel & 15) << 2) | ((sidx & 7) << 6) | ((chan & 7) << 9)
        struct.pack_into("<3I5f", pbuf, off, p0 % MMOD, l0 % MMOD, meta, rad, a, b, c, d)
        off += 32

    for i in range(n_flow):
        v = i % 12
        sidx = i % 5
        chan = (i // 12) % 7
        p0 = angle_to_lattice(rng.f01() * math.tau)
        l0 = angle_to_lattice(rng.f01() * math.tau)
        rad = 0.0042 + 0.0048 * rng.f01()
        put(p0, l0, 0, v, sidx, chan, rad, 0.12 + 0.14 * rng.f01(), rng.f01() * math.tau, 0.0, 0.0)

    for i in range(n_twins):
        v = i % 12
        chan = (i // 12) % 7
        p0 = angle_to_lattice(rng.f01() * math.tau)
        l0 = angle_to_lattice(rng.f01() * math.tau)
        rad = 0.0055 + 0.0030 * rng.f01()
        put(p0, l0, 1, v, 1, chan, rad, 0.15 + 0.10 * rng.f01(), rng.f01() * math.tau, 0.0, 0.0)

    for i in range(n_channels):
        v = i % 12
        chan = (i // 12) % 7
        u0 = rng.f01()
        theta = rng.f01() * math.tau
        rr = 0.025 + 0.055 * math.sqrt(rng.f01())
        rad = 0.0036 + 0.0028 * rng.f01()
        put(0, 0, 2, v, 0, chan, rad, u0, rr * math.cos(theta), rr * math.sin(theta), 0.12 * rng.f01())

    for i in range(n_detail):
        v = 10  # hero vessel detail cluster
        sidx = i % 5
        chan = i % 7
        p0 = angle_to_lattice(rng.f01() * math.tau)
        l0 = angle_to_lattice(rng.f01() * math.tau)
        rad = 0.0032 + 0.0035 * rng.f01()
        put(p0, l0, 3, v, sidx, chan, rad, 0.14 + 0.12 * rng.f01(), rng.f01() * math.tau, 0.0, 0.0)

    (out_dir / "particles.bin").write_bytes(pbuf)

    # 2. Build 6 x 16,384 float32 inverse vortex phase tables
    tbuf = bytearray()
    for w in shell_warp[:5]:
        tab = invert_vortex_phase_table(w)
        tbuf.extend(struct.pack(f"<{TABLE_N}f", *tab))
    twin_tab = invert_vortex_phase_table(shell_warp[1])
    tbuf.extend(struct.pack(f"<{TABLE_N}f", *twin_tab))
    (out_dir / "tables.bin").write_bytes(tbuf)

    # 3. Write consts.json
    phi_table = [((i + 2) % 12) * (math.tau / 12.0) for i in range(12)]
    hue_rad = [float(x) for x in spec.get("harmonic_hue_rad", [0.4363323, 0.9599311, 1.7453293, 2.5307274, 3.4033920, 4.4505896, 5.2359878])]
    consts = {
        "protocol": "aquarius-legacy",
        "units_per_period": UNITS_PER_PERIOD,
        "lattice_shift": LATTICE_SHIFT,
        "lattice_modulus": MMOD,
        "unit_seconds": "1/750",
        "units_per_frame": 25,
        "units_per_trail_step": 30,
        "units_per_channel_trail_step": 21,
        "table_n": TABLE_N,
        "n_flow": n_flow,
        "n_twins": n_twins,
        "n_channels": n_channels,
        "n_detail": n_detail,
        "n_total": n_total,
        "trail_points": 11,
        "shell_n_turns": shell_n_turns,
        "swirl_turns": 6,
        "shell_a": shell_a,
        "shell_c": shell_warp,
        "twin_a": shell_a[1],
        "twin_c": shell_warp[1],
        "twin_shell_idx": 1,
        "a17_norm_N": 1.198046575961994,
        "a17_j_max_flux": 0.22179155315900076,
        "a17_g1": 2.488033871712585,
        "a17_t_r_units": 3300,
        "tint_k": float(spec.get("tint_k", 0.35)),
        "interior_detail_scale": float(spec.get("interior_detail_scale", 1.5)),
        "r_ring": r_ring,
        "r_vessel": r_vessel,
        "h_vessel": h_vessel,
        "phi_table": phi_table,
        "hero_vessel": 10,
        "harmonic_hue_rad": hue_rad,
        "oklab_m1": OKLAB_M1,
        "oklab_m2": OKLAB_M2,
        "oklab_m1_inv": OKLAB_M1_INV,
        "oklab_m2_inv": OKLAB_M2_INV,
    }
    (out_dir / "consts.json").write_text(json.dumps(consts, indent=2) + "\n", encoding="utf-8")

    # 4. Write landscape & portrait camera tracks
    cam_mode = str(spec.get("camera_mode", "orbit"))
    orbit_r = float(spec.get("orbit_radius", 21.0))
    elev = list(spec.get("orbit_elevation_deg", [14.0, 56.0]))
    lens_mm = float(spec.get("lens_mm", 38.0))
    fstop = float(spec.get("fstop", 4.0))

    cam_l = build_camera_track(frames, r_ring, orbit_r, elev, lens_mm, fstop, cam_mode, portrait=False)
    cam_p = build_camera_track(frames, r_ring, orbit_r, elev, lens_mm, fstop, cam_mode, portrait=True)
    (out_dir / "camera_landscape.bin").write_bytes(cam_l)
    (out_dir / "camera_portrait.bin").write_bytes(cam_p)

    # 5. Write canonical 224 B IMP-9 incremental scene-pack seal (seal224.bin)
    pack_payload = canonical_scene_pack_payload(out_dir)
    seal224 = ss_seal_pack_224(pack_payload, domain=SS_SEAL_DOMAIN_SCENE, epoch=1)
    (out_dir / "seal224.bin").write_bytes(seal224)

    return {
        "ok": True,
        "scene_dir": str(out_dir),
        "n_total": n_total,
        "points_per_frame": n_total * 11,
        "frames": frames,
        "particles_bytes": len(pbuf),
        "tables_bytes": len(tbuf),
        "camera_landscape_bytes": len(cam_l),
        "particles_sha256": hashlib.sha256(pbuf).hexdigest(),
        "seal224_bytes": len(seal224),
        "seal224_sha256": hashlib.sha256(seal224).hexdigest(),
    }


# ============================================================================
# drsp1: universal resolution-unbounded scene protocol
#
# a drsp1 pack is consts.json ("protocol": "drsp1"), drsp1_primitives.bin (one 80-byte
# header and n 80-byte records grouped by kind), camera_<cut>.bin and seal224.bin.
# the wire layout matches src/drsp1/drsp1.h and proofs/lean/drsp1_spec.lean.
# ============================================================================

DRSP1_MAGIC = 0x50535244  # bytes "DRSP"
DRSP1_VERSION = 1
DRSP1_HEADER_BYTES = 80
DRSP1_RECORD_BYTES = 80
DRSP1_SEAL_DOMAIN = 0x44525031  # 'DRP1'
DRSP1_STREAM_FILE = "drsp1_primitives.bin"
DRSP1_KINDS = ("point_splat", "phase_ribbon", "filament_arc", "analytic_orb")
POINT_SPLAT, PHASE_RIBBON, FILAMENT_ARC, ANALYTIC_ORB = 0, 1, 2, 3
_DRSP1_REC = struct.Struct("<3ff3ff3ff3fI4I")
_DRSP1_HDR = struct.Struct("<6IQ4Q2I2I")
assert _DRSP1_REC.size == DRSP1_RECORD_BYTES and _DRSP1_HDR.size == DRSP1_HEADER_BYTES

ROOT = Path(__file__).resolve().parent.parent
DRSP1_KERNEL = ROOT / "build" / "drsp1" / "drsp1_core"

DRSP1_LOOK: Dict[str, Any] = {
    "exposure": 1.0,
    "tonemap": "aces",
    "slope": 0.88,
    "saturation": 1.0,
    "vignette": 0.22,
    "bloom": 0.10,
    "bloom_threshold": -1.0,
    "bloom_lobes": [[0.0020, 0.34], [0.0060, 0.26], [0.0180, 0.20], [0.0550, 0.13], [0.1600, 0.07]],
    "pixel_sigma": 0.50,
    "kernel_cap": 96.0,
    "halo_scale": 4.5,
    "halo_gain": 1.0,
    "extinction": 1.0,
    "scintillation": 0.0,
    "arc_turns": 3.0,
    "arc_floor": 0.35,
    "arc_pulse": 0.07,
    "agx_contrast": 1.0,
    "shutter": 0.25,
    "lens": 1.0,
    "background": [0.0, 0.0, 0.0],
}

DRSP1_PRESETS: Dict[str, Dict[str, Any]] = {
    "galaxy-cloud": {
        "protocol": "drsp1",
        "description": "density-wave spiral galaxy point cloud with bulge, dust lanes, orbital trails and polar jets",
        "primitives": 160000,
        "frames": 240,
        "seed": 9001,
    },
    "harmonic-knot": {
        "protocol": "drsp1",
        "description": "torus-knot phase ribbons on z_m x z_m with flowing sparks, node orbs and axial filaments",
        "primitives": 60000,
        "frames": 240,
        "seed": 2203,
        "knot": [2, 3],
    },
    "lattice-crystal": {
        "protocol": "drsp1",
        "description": "body-centred lattice of analytic orbs joined by filament bonds with a travelling phase wave",
        "primitives": 80000,
        "frames": 240,
        "seed": 7307,
    },
}


def lattice_turns(turns: float) -> int:
    """a phase given in turns as a lattice word of z_m."""
    return int(round((turns % 1.0) * MMOD)) % MMOD


def lattice_rate(turns_per_frame: float) -> int:
    """a signed rate in turns per frame as a lattice increment; negative rates run retrograde."""
    return int(round(turns_per_frame * MMOD)) % MMOD


def blackbody_rgb(kelvin: float) -> Tuple[float, float, float]:
    """linear rgb of a black body, peak channel one, from 2,500 k to 30,000 k."""
    table = (
        (2500.0, (1.000, 0.340, 0.080)),
        (3000.0, (1.000, 0.456, 0.147)),
        (4000.0, (1.000, 0.638, 0.366)),
        (5000.0, (1.000, 0.775, 0.617)),
        (6000.0, (1.000, 0.896, 0.863)),
        (6600.0, (1.000, 0.950, 0.980)),
        (8000.0, (0.768, 0.815, 1.000)),
        (10000.0, (0.604, 0.708, 1.000)),
        (15000.0, (0.462, 0.610, 1.000)),
        (30000.0, (0.347, 0.521, 1.000)),
    )
    t = max(table[0][0], min(table[-1][0], kelvin))
    for (t0, c0), (t1, c1) in zip(table, table[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0)
            return tuple(c0[i] + (c1[i] - c0[i]) * u for i in range(3))  # type: ignore[return-value]
    return table[-1][1]


def hue_rgb(h: float, sat: float = 1.0) -> Tuple[float, float, float]:
    """linear rgb of a hue in turns, peak channel one."""
    h6 = (h % 1.0) * 6.0
    k = int(h6)
    f = h6 - k
    ramps = ((1.0, f, 0.0), (1.0 - f, 1.0, 0.0), (0.0, 1.0, f), (0.0, 1.0 - f, 1.0), (f, 0.0, 1.0), (1.0, 0.0, 1.0 - f))
    r, g, b = ramps[k % 6]
    return (1.0 - sat + sat * r * r, 1.0 - sat + sat * g * g, 1.0 - sat + sat * b * b)


def _gauss(rng: "SplitMix64") -> float:
    u1 = max(rng.f01(), 1e-300)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(math.tau * rng.f01())


def _unit3(rng: "SplitMix64") -> Tuple[float, float, float]:
    z = 2.0 * rng.f01() - 1.0
    t = math.tau * rng.f01()
    s = math.sqrt(max(0.0, 1.0 - z * z))
    return (s * math.cos(t), s * math.sin(t), z)


def _frame3(n: Tuple[float, float, float]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """two unit vectors spanning the plane normal to n."""
    ref = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
    u = _norm3(_cross3(ref, n))
    return u, _norm3(_cross3(n, u))


class Drsp1Stream:
    """accumulates wire primitives grouped by kind, with the world bounds they sweep."""

    def __init__(self) -> None:
        self.seg = [bytearray(), bytearray(), bytearray(), bytearray()]
        self.lo = [math.inf, math.inf, math.inf]
        self.hi = [-math.inf, -math.inf, -math.inf]

    def count(self, kind: int = -1) -> int:
        if kind >= 0:
            return len(self.seg[kind]) // DRSP1_RECORD_BYTES
        return sum(len(s) for s in self.seg) // DRSP1_RECORD_BYTES

    def _grow(self, p: Any, ext: Any) -> None:
        for i in range(3):
            if p[i] - ext[i] < self.lo[i]:
                self.lo[i] = p[i] - ext[i]
            if p[i] + ext[i] > self.hi[i]:
                self.hi[i] = p[i] + ext[i]

    def add(
        self,
        kind: int,
        pos: Any,
        radius: float,
        color: Any,
        intensity: float = 1.0,
        opacity: float = 0.0,
        a: Any = (0.0, 0.0, 0.0),
        b: Any = (0.0, 0.0, 0.0),
        shape: float = 0.0,
        cluster: int = 0,
        p0: int = 0,
        l0: int = 0,
        dp: int = 0,
        dl: int = 0,
    ) -> None:
        q = int(round(max(0.0, min(1.0, shape)) * 255.0))
        tag = (kind & 0xFF) | (q << 8) | ((cluster & 0xFFFF) << 16)
        self.seg[kind] += _DRSP1_REC.pack(
            pos[0], pos[1], pos[2], max(0.0, radius),
            a[0], a[1], a[2], max(0.0, intensity),
            b[0], b[1], b[2], max(0.0, min(1.0, opacity)),
            max(0.0, color[0]), max(0.0, color[1]), max(0.0, color[2]), tag,
            p0 % MMOD, l0 % MMOD, dp % MMOD, dl % MMOD,
        )
        if kind == FILAMENT_ARC:
            self._grow(pos, (radius, radius, radius))
            self._grow(b, (radius, radius, radius))
            mid = [0.5 * (pos[i] + b[i]) + 0.25 * a[i] for i in range(3)]
            self._grow(mid, (radius, radius, radius))
        else:
            grow = 1.0 + (q / 255.0 if kind == PHASE_RIBBON else 0.0)
            ext = [grow * (abs(a[i]) + abs(b[i])) + radius for i in range(3)]
            if kind == PHASE_RIBBON and q:
                tube = (q / 255.0) * math.sqrt(math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b)))
                ext = [e + tube for e in ext]
            self._grow(pos, ext)

    def extend_raw(self, records: bytes) -> None:
        """appends raw 80-byte wire records of any kinds."""
        if len(records) % DRSP1_RECORD_BYTES:
            raise SystemExit("drsp1 records: length is not a multiple of 80 bytes")
        for off in range(0, len(records), DRSP1_RECORD_BYTES):
            f = _DRSP1_REC.unpack_from(records, off)
            kind = f[15] & 0xFF
            if kind > 3:
                raise SystemExit(f"drsp1 records: record {off // 80} holds kind {kind}")
            self.seg[kind] += records[off : off + DRSP1_RECORD_BYTES]
            r = f[3]
            if kind == FILAMENT_ARC:
                self._grow(f[0:3], (r, r, r))
                self._grow(f[8:11], (r, r, r))
            else:
                self._grow(f[0:3], [2.0 * (abs(f[4 + i]) + abs(f[8 + i])) + r for i in range(3)])

    def stream(self, trail_samples: int, arc_samples: int) -> bytes:
        # records keep their order of arrival inside each kind: neighbours in the stream are neighbours on screen,
        # which is the order a tile renderer draws fastest
        counts = [len(s) // DRSP1_RECORD_BYTES for s in self.seg]
        hdr = _DRSP1_HDR.pack(
            DRSP1_MAGIC, DRSP1_VERSION, DRSP1_HEADER_BYTES, DRSP1_RECORD_BYTES, MMOD, 0,
            sum(counts), counts[0], counts[1], counts[2], counts[3], trail_samples, arc_samples, 0, 0,
        )
        return hdr + bytes(self.seg[0]) + bytes(self.seg[1]) + bytes(self.seg[2]) + bytes(self.seg[3])

    def bounds(self) -> Tuple[List[float], List[float]]:
        if self.count() == 0:
            return [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]
        return list(self.lo), list(self.hi)


def drsp1_header(stream: bytes) -> Dict[str, Any]:
    if len(stream) < DRSP1_HEADER_BYTES:
        raise SystemExit("drsp1 stream: shorter than its 80-byte header")
    f = _DRSP1_HDR.unpack_from(stream, 0)
    return {
        "magic": f[0], "version": f[1], "header_bytes": f[2], "record_bytes": f[3], "lattice_modulus": f[4],
        "count": f[6], "kind_count": list(f[7:11]), "trail_samples": f[11], "arc_samples": f[12],
    }


def drsp1_validate(stream: bytes) -> Dict[str, Any]:
    """python mirror of drsp1_pack_validate: header, kind segments, lattice words below m."""
    h = drsp1_header(stream)
    reason = ""
    if h["magic"] != DRSP1_MAGIC:
        reason = "nonconforming_peer: magic"
    elif h["version"] != DRSP1_VERSION:
        reason = "nonconforming_peer: version"
    elif h["header_bytes"] != DRSP1_HEADER_BYTES or h["record_bytes"] != DRSP1_RECORD_BYTES:
        reason = "nonconforming_peer: header or record size"
    elif h["lattice_modulus"] != MMOD:
        reason = "nonconforming_peer: lattice modulus"
    elif sum(h["kind_count"]) != h["count"]:
        reason = "nonconforming_peer: record count"
    elif not (2 <= h["trail_samples"] <= 64 and 2 <= h["arc_samples"] <= 64):
        reason = "nonconforming_peer: trail or arc sample count"
    elif len(stream) != DRSP1_HEADER_BYTES + h["count"] * DRSP1_RECORD_BYTES:
        reason = "nonconforming_peer: stream length differs from its header"
    record = -1
    if not reason:
        idx = 0
        for kind, n in enumerate(h["kind_count"]):
            for _ in range(n):
                off = DRSP1_HEADER_BYTES + idx * DRSP1_RECORD_BYTES
                tag, p0, l0, dp, dl = struct.unpack_from("<5I", stream, off + 60)
                if (tag & 0xFF) != kind:
                    reason, record = "nonconforming_peer: record kind outside its segment", idx
                elif max(p0, l0, dp, dl) >= MMOD:
                    reason, record = "state_mismatch: lattice word at or above the modulus", idx
                if reason:
                    break
                idx += 1
            if reason:
                break
    return {"ok": not reason, "status": "conforming" if not reason else reason.split(":")[0], "reason": reason or "conforming", "record": record, **h}


def drsp1_canonical_payload(consts: bytes, stream: bytes) -> bytes:
    return struct.pack("<Q", len(consts)) + consts + struct.pack("<Q", len(stream)) + stream


def drsp1_seal_pack(scene_dir: Path) -> Tuple[bytes, str]:
    """224-byte imp-9 seal of (consts.json, drsp1_primitives.bin).

    the c11 kernel seals in one streaming pass when it is built; packs of up to 2 mib are sealed by
    the python reference as well and the two seals must agree byte for byte.
    """
    consts_p = scene_dir / "consts.json"
    stream_p = scene_dir / DRSP1_STREAM_FILE
    nbytes = consts_p.stat().st_size + stream_p.stat().st_size + 16
    native = b""
    if DRSP1_KERNEL.is_file():
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory(dir=str(scene_dir)) as td:
            out = Path(td) / "seal224.bin"
            proc = subprocess.run([str(DRSP1_KERNEL), "seal", str(consts_p), str(stream_p), str(out)], capture_output=True, text=True)
            if proc.returncode != 0:
                raise SystemExit(f"drsp1 kernel refused the pack: {proc.stdout.strip()}")
            native = out.read_bytes()
    if native and nbytes > (2 << 20):
        return native, "c11 kernel"
    ref = ss_seal_pack_224(drsp1_canonical_payload(consts_p.read_bytes(), stream_p.read_bytes()), domain=DRSP1_SEAL_DOMAIN, epoch=1)
    if native and native != ref:
        raise SystemExit("state_mismatch: c11 kernel seal differs from the python reference seal")
    return ref, "c11 kernel and python reference agree" if native else "python reference"


def drsp1_seal_verify(scene_dir: Path) -> Dict[str, Any]:
    seal_p = scene_dir / "seal224.bin"
    if not seal_p.is_file():
        return {"ok": False, "status": "state_mismatch", "reason": "seal224_missing"}
    seal = seal_p.read_bytes()
    if len(seal) != 224:
        return {"ok": False, "status": "nonconforming_peer", "seal_bytes": len(seal)}
    expected, method = drsp1_seal_pack(scene_dir)
    ok = seal == expected
    return {
        "ok": ok,
        "status": "verified" if ok else "altered",
        "seal_bytes": len(seal),
        "epoch": 1,
        "domain": "DRP1",
        "method": method,
        "seal224_sha256": hashlib.sha256(seal).hexdigest(),
    }


# ---------------------------------------------------------------------------- drsp1 cameras

def _camera_record(frame: int, fps: float, pos: Any, target: Any, roll_deg: float, lens_mm: float, fstop: float,
                   focus: float, portrait: bool) -> bytes:
    fwd = _norm3((target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]))
    ref = (0.0, 0.0, 1.0) if abs(fwd[2]) < 0.999 else (0.0, 1.0, 0.0)
    right = _norm3(_cross3(fwd, ref))
    up = _norm3(_cross3(right, fwd))
    if roll_deg:
        c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        right, up = (
            tuple(c * right[i] + s * up[i] for i in range(3)),
            tuple(-s * right[i] + c * up[i] for i in range(3)),
        )
    dist = math.sqrt(sum((target[i] - pos[i]) ** 2 for i in range(3)))
    fbw, fbh = (20.25, 36.0) if portrait else (36.0, 20.25)
    return struct.pack(
        "<20d", float(frame), frame / fps, pos[0], pos[1], pos[2], fwd[0], fwd[1], fwd[2],
        right[0], right[1], right[2], up[0], up[1], up[2], float(lens_mm), fbw, fbh, float(fstop),
        float(focus) if focus > 0.0 else dist, dist,
    )


def drsp1_camera_track(cam: Dict[str, Any], frames: int, fps: float, lo: List[float], hi: List[float],
                       portrait: bool) -> bytes:
    """frames + 1 camera records of 20 float64: an orbit, or keyframes eased between their frames.

    the portrait cut stands where the landscape cut stands and widens its lens until both share one horizontal
    field, so a scene framed for one cut is framed for the other and one pair of clip planes serves both."""
    lens_cut = (20.25 / 36.0) if portrait else 1.0
    centre = [0.5 * (lo[i] + hi[i]) for i in range(3)]
    span = math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(3)))
    lens = float(cam.get("lens_mm", 35.0))
    fstop = float(cam.get("fstop", 5.6))
    focus = float(cam.get("focus", 0.0))
    roll = float(cam.get("roll_deg", 0.0))
    buf = bytearray()
    keys = cam.get("keyframes")
    if keys:
        keys = sorted(keys, key=lambda k: float(k["frame"]))
        for f in range(frames + 1):
            j = 0
            while j + 1 < len(keys) and float(keys[j + 1]["frame"]) <= f:
                j += 1
            k0 = keys[j]
            k1 = keys[min(j + 1, len(keys) - 1)]
            f0, f1 = float(k0["frame"]), float(k1["frame"])
            u = 0.0 if f1 <= f0 else max(0.0, min(1.0, (f - f0) / (f1 - f0)))
            u = u * u * (3.0 - 2.0 * u)

            def mix(name: str, default: Any) -> Any:
                v0, v1 = k0.get(name, default), k1.get(name, default)
                if isinstance(v0, (list, tuple)):
                    return [v0[i] + (v1[i] - v0[i]) * u for i in range(3)]
                return v0 + (v1 - v0) * u

            buf += _camera_record(f, fps, mix("pos", [centre[0] + span, centre[1], centre[2]]), mix("target", centre),
                                  mix("roll_deg", roll), mix("lens_mm", lens) * lens_cut, mix("fstop", fstop), mix("focus", focus), portrait)
        return bytes(buf)
    target = [float(x) for x in cam.get("target", centre)]
    half_fov = math.atan(18.0 / lens)
    radius = float(cam.get("radius", 0.56 * span / math.tan(half_fov)))
    az0, az1 = [float(x) for x in cam.get("azimuth_deg", [0.0, 360.0])]
    el0, el1 = [float(x) for x in cam.get("elevation_deg", [22.0, 34.0])]
    breathe = float(cam.get("breathe", 0.0))
    for f in range(frames + 1):
        u = f / float(max(1, frames))
        az = math.radians(az0 + (az1 - az0) * u)
        el = math.radians(el0 + (el1 - el0) * (0.5 - 0.5 * math.cos(math.tau * u)))
        r = radius * (1.0 + breathe * math.cos(math.tau * u))
        pos = (target[0] + r * math.cos(el) * math.cos(az), target[1] + r * math.cos(el) * math.sin(az), target[2] + r * math.sin(el))
        buf += _camera_record(f, fps, pos, target, roll, lens * lens_cut, fstop, focus, portrait)
    return bytes(buf)


# ---------------------------------------------------------------------------- drsp1 presets

def _preset_galaxy_cloud(st: Drsp1Stream, spec: Dict[str, Any], rng: "SplitMix64") -> Dict[str, Any]:
    n = int(spec.get("primitives", 160000))
    frames = int(spec.get("frames", 240))
    h = float(spec.get("disc_scale", 2.1))
    r_max = float(spec.get("disc_radius", 9.5))
    twist = float(spec.get("arm_twist", 2.35))
    ecc = float(spec.get("orbit_eccentricity", 0.34))
    tilt = math.radians(float(spec.get("disc_tilt_deg", 0.0)))
    turn = float(spec.get("turns_per_loop", 0.16))  # disc rotation at one scale length over the whole track
    ct, s_t = math.cos(tilt), math.sin(tilt)

    def disc(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return (v[0], v[1] * ct - v[2] * s_t, v[1] * s_t + v[2] * ct)

    def orbit(r: float, wobble: float) -> Tuple[Any, Any, float]:
        phi = twist * math.log(max(r, 0.05) / h) + 0.35 * _gauss(rng) * wobble
        e = ecc * (1.0 - math.exp(-r / (0.55 * h)))
        inc = 0.035 * _gauss(rng) * wobble
        cp, sp = math.cos(phi), math.sin(phi)
        a = disc((r * cp, r * sp, r * inc))
        b = disc((-r * (1.0 - e) * sp, r * (1.0 - e) * cp, r * 0.6 * inc * _gauss(rng)))
        omega = turn * h / max(r, 0.35 * h) / max(frames, 1)
        return a, b, omega

    n_bulge = int(0.16 * n)
    n_dust = int(0.035 * n)
    n_rib = int(0.004 * n)
    n_halo = int(0.02 * n)
    n_sky = int(0.045 * n)
    n_disc = max(0, n - n_bulge - n_dust - n_rib - n_halo - n_sky - 1 - 64)
    for _ in range(n_disc):
        r = r_max + 1.0
        while r > r_max:
            r = -h * math.log(max(rng.f01() * rng.f01(), 1e-300))
        a, b, omega = orbit(r, 1.0)
        u = rng.f01()
        zoff = 0.045 * _gauss(rng) * (1.0 + 0.6 * r / h)
        if u < 0.055:  # blue giants
            col, rad, inten, shape = blackbody_rgb(14000.0 + 14000.0 * rng.f01()), 0.016, 3.2 + 5.0 * rng.f01(), 0.55
        elif u < 0.085:  # emission regions
            col, rad, inten, shape = (1.0, 0.22, 0.42), 0.018 + 0.014 * rng.f01(), 1.2 + 1.2 * rng.f01(), 0.6
        else:
            warm = math.exp(-r / (1.3 * h))
            col = blackbody_rgb(3600.0 + 3800.0 * rng.f01() * (1.0 - 0.6 * warm) + 2600.0 * (1.0 - warm) * rng.f01())
            rad, inten, shape = 0.009 + 0.006 * rng.f01(), 0.35 * math.exp(0.9 * _gauss(rng)), 0.0
        st.add(POINT_SPLAT, disc((0.0, 0.0, zoff)), rad, col, inten, 0.0, a, b, shape, 1,
               lattice_turns(rng.f01()), lattice_turns(rng.f01()), lattice_rate(omega), lattice_rate(0.013 * rng.f01()))
    for _ in range(n_dust):  # dust crowds on the same density wave and dims what lies behind it
        r = r_max + 1.0
        while r > 0.8 * r_max or r < 0.5 * h:
            r = -h * math.log(max(rng.f01() * rng.f01(), 1e-300))
        a, b, omega = orbit(r, 0.35)
        st.add(POINT_SPLAT, disc((0.0, 0.0, 0.012 * _gauss(rng))), 0.10 + 0.16 * rng.f01(), (0.012, 0.006, 0.003), 0.0,
               0.10 + 0.22 * rng.f01(), [0.985 * x for x in a], [0.985 * x for x in b], 0.0, 2,
               lattice_turns(rng.f01()), 0, lattice_rate(omega), 0)
    for _ in range(n_bulge):
        r = 0.62 * h * abs(_gauss(rng)) ** 1.25 + 0.02
        nrm = _unit3(rng)
        nrm = _norm3((nrm[0], nrm[1], nrm[2] * 2.2))
        u3, w3 = _frame3(nrm)
        col = blackbody_rgb(3300.0 + 2300.0 * rng.f01())
        st.add(POINT_SPLAT, (0.0, 0.0, 0.0), 0.009 + 0.005 * rng.f01(), col, 0.5 * math.exp(0.7 * _gauss(rng)), 0.0,
               disc(tuple(r * x for x in u3)), disc(tuple(0.82 * r * x for x in w3)), 0.0, 3,
               lattice_turns(rng.f01()), lattice_turns(rng.f01()),
               lattice_rate(2.2 * turn * h / max(r, 0.25) / max(frames, 1)), lattice_rate(0.02 * rng.f01()))
    for _ in range(n_rib):  # orbital trails of bright young stars
        r = 0.6 * h + (r_max - 0.6 * h) * rng.f01() ** 1.4
        a, b, omega = orbit(r, 0.5)
        col = blackbody_rgb(9000.0 + 16000.0 * rng.f01())
        st.add(PHASE_RIBBON, disc((0.0, 0.0, 0.03 * _gauss(rng))), 0.007 + 0.005 * rng.f01(), col, 0.5 + 0.6 * rng.f01(),
               0.0, a, b, 0.0, 4, lattice_turns(rng.f01()), 0, lattice_rate(3.0 * omega), 0)
    for _ in range(n_halo):
        r = 0.9 * r_max * rng.f01() ** 0.6
        nrm = _unit3(rng)
        u3, w3 = _frame3(nrm)
        st.add(POINT_SPLAT, (0.0, 0.0, 0.0), 0.012, blackbody_rgb(4200.0 + 1500.0 * rng.f01()), 0.45 + 0.5 * rng.f01(), 0.0,
               tuple(r * x for x in u3), tuple(r * x for x in w3), 0.25, 5,
               lattice_turns(rng.f01()), 0, lattice_rate(0.25 * turn * h / max(r, h) / max(frames, 1)), 0)
    sky = 6.5 * r_max
    for _ in range(n_sky):  # the deep field
        d = _unit3(rng)
        rr = sky * (0.75 + 0.5 * rng.f01())
        st.add(POINT_SPLAT, tuple(rr * x for x in d), 0.035 + 0.05 * rng.f01() ** 3,
               blackbody_rgb(3500.0 + 9000.0 * rng.f01() ** 2), 0.5 * math.exp(1.1 * _gauss(rng)), 0.0,
               shape=0.3 if rng.f01() < 0.04 else 0.0, cluster=6, l0=lattice_turns(rng.f01()), dl=lattice_rate(0.011 * rng.f01()))
    st.add(ANALYTIC_ORB, (0.0, 0.0, 0.0), 0.30, (1.0, 0.86, 0.62), 5.5, 0.0, shape=0.0, cluster=7,
           l0=0, dl=lattice_rate(1.0 / 48.0))
    for j in range(64):  # two polar jets, each a sheaf of arcs carrying travelling pulses
        sgn = 1.0 if j % 2 == 0 else -1.0
        t = math.tau * (j // 2) / 32.0
        tip = disc((0.55 * math.cos(t), 0.55 * math.sin(t), sgn * (4.2 + 1.4 * rng.f01())))
        tang = disc((1.5 * math.cos(t + 1.4), 1.5 * math.sin(t + 1.4), sgn * 2.2))
        st.add(FILAMENT_ARC, (0.0, 0.0, sgn * 0.12), 0.014, (0.45, 0.72, 1.0), 1.4, 0.0, tang, tip, 0.22, 8,
               lattice_turns(j / 64.0), lattice_turns(rng.f01()), lattice_rate(1.0 / 60.0), lattice_rate(1.0 / 180.0))
    return {
        "frames": frames,
        "trail_samples": 18,
        "arc_samples": 28,
        "trail_stride": 2,
        "camera": {"mode": "orbit", "target": [0.0, 0.0, 0.0], "radius": 2.9 * r_max, "elevation_deg": [26.0, 40.0],
                   "lens_mm": 35.0, "fstop": 8.0},
        "look": {"exposure": 2.6, "bloom": 0.13, "scintillation": 0.35, "extinction": 1.3, "tonemap": "agx", "agx_contrast": 1.2,
                 "saturation": 1.2, "background": [0.002, 0.003, 0.006]},
        "clusters": {"1": "disc", "2": "dust", "3": "bulge", "4": "trails", "5": "halo", "6": "deep field", "7": "core", "8": "jets"},
    }


def _drsp1_deep_field(st: Drsp1Stream, rng: "SplitMix64", radius: float, count: int, cluster: int) -> None:
    """a sparse shell of distant stars around a scene, so the frame holds light out to its corners."""
    for _ in range(count):
        d = _unit3(rng)
        rr = radius * (0.75 + 0.5 * rng.f01())
        st.add(POINT_SPLAT, tuple(rr * x for x in d), radius * (0.0011 + 0.0016 * rng.f01() ** 3),
               blackbody_rgb(3500.0 + 9000.0 * rng.f01() ** 2), 0.5 * math.exp(1.1 * _gauss(rng)), 0.0,
               shape=0.3 if rng.f01() < 0.04 else 0.0, cluster=cluster, l0=lattice_turns(rng.f01()),
               dl=lattice_rate(0.011 * rng.f01()))


def _preset_harmonic_knot(st: Drsp1Stream, spec: Dict[str, Any], rng: "SplitMix64") -> Dict[str, Any]:
    n = int(spec.get("primitives", 60000))
    frames = int(spec.get("frames", 240))
    kp, kq = [int(x) for x in spec.get("knot", [2, 3])]
    big = float(spec.get("major_radius", 4.0))
    rho = float(spec.get("tube_ratio", 0.42))
    loops = float(spec.get("flow_loops", 0.25))  # trips around the knot over the whole track
    delta = loops / max(frames, 1)
    n_rib = max(kp * kq * 8, int(0.045 * n))
    n_orb = 6 * max(kp, kq)
    n_arc = 12 * kq
    n_sky = int(0.05 * n)
    n_spark = max(0, n - n_rib - n_orb - n_arc - n_sky - 1)
    for i in range(n_rib):  # strands of the knot, coloured by their place along it
        t = i / float(n_rib)
        lane = (i % 5 - 2) * 0.012
        scale = 1.0 + lane
        col = hue_rgb(t * kq + 0.08 * math.sin(math.tau * t * kp), 0.86)
        st.add(PHASE_RIBBON, (0.0, 0.0, 0.0), 0.014 + 0.012 * (i % 3 == 0), col, 0.20 + 0.22 * (i % 7 == 0), 0.0,
               (big * scale, 0.0, 0.0), (0.0, big * scale, 0.0), rho, 1,
               lattice_turns(kp * t), lattice_turns(kq * t + lane), lattice_rate(kp * delta), lattice_rate(kq * delta))
    for i in range(n_spark):  # sparks riding the tube around the strands
        t = rng.f01()
        jit = 0.05 * _gauss(rng)
        scale = 1.0 + 0.035 * _gauss(rng)
        fast = 1.0 + 2.0 * rng.f01()
        col = hue_rgb(t * kq + 0.5 + 0.04 * _gauss(rng), 0.55)
        # a spark is a splat on the major circle plus a tube offset folded into its orbit vectors
        th = math.tau * kp * t
        la = math.tau * (kq * t + jit)
        rr = big * scale * (1.0 + rho * math.cos(la))
        zz = big * scale * rho * math.sin(la)
        st.add(POINT_SPLAT, (0.0, 0.0, zz), 0.010 + 0.008 * rng.f01(), col, 0.60 * math.exp(0.8 * _gauss(rng)), 0.0,
               (rr * math.cos(th), rr * math.sin(th), 0.0), (-rr * math.sin(th), rr * math.cos(th), 0.0),
               0.45 if rng.f01() < 0.03 else 0.0, 2, 0, lattice_turns(rng.f01()),
               lattice_rate(fast * kp * delta), lattice_rate(0.01 + 0.03 * rng.f01()))
    for i in range(n_orb):  # node orbs travelling the knot
        t = i / float(n_orb)
        th = math.tau * kp * t
        la = math.tau * kq * t
        rr = big * (1.0 + rho * math.cos(la))
        st.add(ANALYTIC_ORB, (0.0, 0.0, big * rho * math.sin(la)), 0.16, hue_rgb(t * kq, 0.55), 0.75, 0.0,
               (rr * math.cos(th), rr * math.sin(th), 0.0), (-rr * math.sin(th), rr * math.cos(th), 0.0), 0.62, 3,
               0, lattice_turns(t), lattice_rate(kp * delta), lattice_rate(1.0 / 40.0))
    for i in range(n_arc):  # filaments through the hole of the torus, pulsing toward the axis
        t = i / float(n_arc)
        th = math.tau * t
        a0 = (big * (1.0 - rho) * math.cos(th), big * (1.0 - rho) * math.sin(th), 0.0)
        b0 = (-a0[0] * 0.2, -a0[1] * 0.2, (1.6 if i % 2 else -1.6) * big * rho)
        st.add(FILAMENT_ARC, a0, 0.012, hue_rgb(t + 0.5, 0.6), 0.45, 0.0,
               (-1.8 * math.sin(th), 1.8 * math.cos(th), 0.0), b0, 0.3, 4,
               lattice_turns(t), lattice_turns(2.0 * t), lattice_rate(1.0 / 45.0), lattice_rate(1.0 / 120.0))
    st.add(ANALYTIC_ORB, (0.0, 0.0, 0.0), 0.42, (1.0, 0.80, 0.52), 1.15, 0.0, shape=0.0, cluster=5, dl=lattice_rate(1.0 / 60.0))
    _drsp1_deep_field(st, rng, 12.0 * big, n_sky, 6)
    return {
        "frames": frames,
        "trail_samples": 32,
        "arc_samples": 32,
        "trail_stride": max(1, int(round(0.012 / max(delta * max(kp, kq), 1e-9)))),
        "camera": {"mode": "orbit", "target": [0.0, 0.0, 0.0], "radius": 4.4 * big, "elevation_deg": [30.0, 48.0],
                   "lens_mm": 40.0, "fstop": 11.0},
        "look": {"exposure": 1.0, "bloom": 0.14, "scintillation": 0.25, "tonemap": "agx", "agx_contrast": 1.15, "saturation": 1.2,
                 "background": [0.0050, 0.0040, 0.0100]},
        "clusters": {"1": "strands", "2": "sparks", "3": "node orbs", "4": "axial filaments", "5": "core", "6": "deep field"},
    }


def _preset_lattice_crystal(st: Drsp1Stream, spec: Dict[str, Any], rng: "SplitMix64") -> Dict[str, Any]:
    n = int(spec.get("primitives", 80000))
    frames = int(spec.get("frames", 240))
    cells = int(spec.get("cells", 6))
    a0 = float(spec.get("cell", 1.0))
    wave = [float(x) for x in spec.get("wave_vector", [1.0, 2.0, 1.0])]
    half = 0.5 * (cells - 1)
    rate = 1.0 / float(spec.get("wave_period_frames", 80))

    def site(i: int, j: int, k: int, off: float = 0.0) -> Tuple[float, float, float]:
        return ((i - half + off) * a0, (j - half + off) * a0, (k - half + off) * a0)

    def wave_phase(p: Tuple[float, float, float]) -> float:
        return (wave[0] * p[0] + wave[1] * p[1] + wave[2] * p[2]) / (a0 * cells)

    nodes = [site(i, j, k) for i in range(cells) for j in range(cells) for k in range(cells)]
    bodies = [site(i, j, k, 0.5) for i in range(cells - 1) for j in range(cells - 1) for k in range(cells - 1)]
    for p in nodes:  # corner sites: hollow cyan shells breathing with the wave
        st.add(ANALYTIC_ORB, p, 0.105 * a0, (0.30, 0.82, 1.0), 0.85, 0.0, shape=0.72, cluster=1,
               l0=lattice_turns(wave_phase(p)), dl=lattice_rate(rate))
    for p in bodies:  # body centres: solid gold cores
        st.add(ANALYTIC_ORB, p, 0.070 * a0, (1.0, 0.70, 0.24), 1.6, 0.0, shape=0.0, cluster=2,
               l0=lattice_turns(wave_phase(p) + 0.5), dl=lattice_rate(rate))
    axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for i in range(cells):  # nearest-neighbour bonds: bowed arcs carrying the wave as travelling pulses
        for j in range(cells):
            for k in range(cells):
                p = site(i, j, k)
                for ax in axes:
                    if (i + ax[0] >= cells) or (j + ax[1] >= cells) or (k + ax[2] >= cells):
                        continue
                    q = site(i + ax[0], j + ax[1], k + ax[2])
                    bow = (0.10 * a0 * ax[1] + 0.92 * a0 * ax[0], 0.10 * a0 * ax[2] + 0.92 * a0 * ax[1], 0.10 * a0 * ax[0] + 0.92 * a0 * ax[2])
                    st.add(FILAMENT_ARC, p, 0.011 * a0, (0.42, 0.66, 1.0), 0.8, 0.0, bow, q, 0.0, 3,
                           lattice_turns(wave_phase(p)), 0, lattice_rate(rate), 0)
    for p in bodies:  # diagonal bonds from each body centre to its eight corners
        for sx in (-0.5, 0.5):
            for sy in (-0.5, 0.5):
                q = (p[0] + sx * a0, p[1] + sy * a0, p[2] + 0.5 * a0)
                st.add(FILAMENT_ARC, p, 0.006 * a0, (1.0, 0.62, 0.30), 0.42, 0.0, (0.0, 0.0, 0.0), q, 0.0, 4,
                       lattice_turns(wave_phase(p) + 0.25), 0, lattice_rate(2.0 * rate), 0)
    n_ring = min(len(bodies) * 3, max(0, n // 40))
    for r in range(n_ring):  # plaquette rings: ribbon arcs circling the faces around a body centre
        p = bodies[r % len(bodies)]
        ax = r % 3
        u3 = [(0.0, 0.5 * a0, 0.0), (0.0, 0.0, 0.5 * a0), (0.5 * a0, 0.0, 0.0)][ax]
        w3 = [(0.0, 0.0, 0.5 * a0), (0.5 * a0, 0.0, 0.0), (0.0, 0.5 * a0, 0.0)][ax]
        st.add(PHASE_RIBBON, p, 0.008 * a0, (0.62, 1.0, 0.86), 1.2, 0.0, u3, w3, 0.0, 5,
               lattice_turns(wave_phase(p)), 0, lattice_rate((1.0 if r % 2 else -1.0) / 96.0), 0)
    _drsp1_deep_field(st, rng, 11.0 * cells * a0, int(0.04 * n), 7)
    n_cloud = max(0, n - st.count())
    for c in range(n_cloud):  # electron clouds: splats on small inclined orbits around every site
        p = nodes[c % len(nodes)] if c % 3 else bodies[c % len(bodies)]
        u3, w3 = _frame3(_unit3(rng))
        rr = a0 * (0.13 + 0.10 * rng.f01())
        gold = (c % 3) == 0
        st.add(POINT_SPLAT, p, 0.006 * a0 * (1.0 + rng.f01()), (1.0, 0.78, 0.42) if gold else (0.55, 0.88, 1.0),
               0.55 * math.exp(0.6 * _gauss(rng)), 0.0, tuple(rr * x for x in u3), tuple(rr * x for x in w3),
               0.4 if rng.f01() < 0.02 else 0.0, 6, lattice_turns(wave_phase(p) + 0.15 * _gauss(rng)), lattice_turns(wave_phase(p)),
               lattice_rate((1.0 if c % 2 else -1.0) / (36.0 + 48.0 * rng.f01())), lattice_rate(rate))
    return {
        "frames": frames,
        "trail_samples": 24,
        "arc_samples": 16,
        "trail_stride": 2,
        "camera": {"mode": "orbit", "target": [0.0, 0.0, 0.0], "radius": 3.5 * cells * a0, "elevation_deg": [18.0, 30.0],
                   "azimuth_deg": [24.0, 384.0], "lens_mm": 50.0, "fstop": 5.6},
        "look": {"exposure": 1.0, "bloom": 0.12, "scintillation": 0.55, "arc_turns": 0.0, "arc_floor": 0.22, "tonemap": "agx",
                 "agx_contrast": 1.15, "saturation": 1.15, "background": [0.0036, 0.0056, 0.0096]},
        "clusters": {"1": "corner shells", "2": "body cores", "3": "axis bonds", "4": "diagonal bonds", "5": "plaquette rings", "6": "clouds",
                     "7": "deep field"},
    }


_DRSP1_GENERATORS = {
    "galaxy-cloud": _preset_galaxy_cloud,
    "harmonic-knot": _preset_harmonic_knot,
    "lattice-crystal": _preset_lattice_crystal,
}


# ---------------------------------------------------------------------------- drsp1 ingestion

def _vec3(v: Any, default: Any = (0.0, 0.0, 0.0)) -> Tuple[float, float, float]:
    if v is None:
        return (float(default[0]), float(default[1]), float(default[2]))
    return (float(v[0]), float(v[1]), float(v[2]))


def _phase_word(obj: Dict[str, Any], word: str, turns: str, rate: bool) -> int:
    if word in obj:
        return int(obj[word]) % MMOD
    if turns in obj:
        return lattice_rate(float(obj[turns])) if rate else lattice_turns(float(obj[turns]))
    return 0


def drsp1_add_object(st: Drsp1Stream, obj: Dict[str, Any], defaults: Dict[str, Any]) -> None:
    """one declarative primitive: {"kind": "point_splat", "pos": [...], "color": [...], ...}."""
    kind = obj.get("kind", "point_splat")
    kind = DRSP1_KINDS.index(kind) if isinstance(kind, str) else int(kind)
    if kind == FILAMENT_ARC:
        a = _vec3(obj.get("tangent", obj.get("a")))
        b = _vec3(obj.get("end", obj.get("b")))
    else:
        a = _vec3(obj.get("a"))
        b = _vec3(obj.get("b"))
    st.add(
        kind, _vec3(obj.get("pos")), float(obj.get("radius", defaults["radius"])), _vec3(obj.get("color"), defaults["color"]),
        float(obj.get("intensity", defaults["intensity"])), float(obj.get("opacity", 0.0)), a, b,
        float(obj.get("shape", 0.0)), int(obj.get("cluster", defaults["cluster"])),
        _phase_word(obj, "p0", "phase", False), _phase_word(obj, "l0", "phase2", False),
        _phase_word(obj, "dp", "rate", True), _phase_word(obj, "dl", "rate2", True),
    )


def drsp1_ingest_points(st: Drsp1Stream, path: Path, fmt: str, defaults: Dict[str, Any]) -> Dict[str, int]:
    """ingests an external point cloud or filament file.

    json: a list of points, or an object with "points", "filaments" and "primitives" lists. a point is
    [x, y, z], [x, y, z, r, g, b], [x, y, z, r, g, b, radius, intensity] or a declarative object.
    binary: little-endian float32 records, xyz (12 b), xyzrgb (24 b) or xyzsrgbi (32 b: x, y, z, size,
    r, g, b, intensity), or drsp1 (raw 80-byte wire records).
    """
    before = [st.count(k) for k in range(4)]
    rad, inten, col, cluster = defaults["radius"], defaults["intensity"], defaults["color"], defaults["cluster"]
    if fmt == "auto":
        fmt = "json" if path.suffix.lower() == ".json" else "xyzsrgbi"
    if fmt == "json":
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, list):
            doc = {"points": doc}
        for p in doc.get("points", []):
            if isinstance(p, dict):
                drsp1_add_object(st, {"kind": "point_splat", **p}, defaults)
            elif len(p) >= 8:
                st.add(POINT_SPLAT, p[0:3], float(p[6]), p[3:6], float(p[7]), cluster=cluster)
            elif len(p) >= 6:
                st.add(POINT_SPLAT, p[0:3], rad, p[3:6], inten, cluster=cluster)
            else:
                st.add(POINT_SPLAT, p[0:3], rad, col, inten, cluster=cluster)
        for f in doc.get("filaments", []):
            if isinstance(f, dict):
                drsp1_add_object(st, {"kind": "filament_arc", **f}, defaults)
            else:  # [ax, ay, az, bx, by, bz] with an optional tangent and colour
                tang = f[6:9] if len(f) >= 9 else (0.0, 0.0, 0.0)
                st.add(FILAMENT_ARC, f[0:3], rad, f[9:12] if len(f) >= 12 else col, inten, 0.0, tang, f[3:6], cluster=cluster)
        for o in doc.get("primitives", []):
            drsp1_add_object(st, o, defaults)
    elif fmt == "drsp1":
        st.extend_raw(path.read_bytes())
    else:
        width = {"xyz": 3, "xyzrgb": 6, "xyzsrgbi": 8}.get(fmt)
        if width is None:
            raise SystemExit(f"unknown points format '{fmt}'")
        data = path.read_bytes()
        if len(data) % (4 * width):
            raise SystemExit(f"{path.name}: length is not a multiple of {4 * width} bytes for format {fmt}")
        seg = st.seg[POINT_SPLAT]
        tag = POINT_SPLAT | ((cluster & 0xFFFF) << 16)
        pack = _DRSP1_REC.pack
        lo, hi = st.lo, st.hi
        for rec in struct.iter_unpack(f"<{width}f", data):
            x, y, z = rec[0], rec[1], rec[2]
            if width == 8:
                seg += pack(x, y, z, max(0.0, rec[3]) * rad, 0.0, 0.0, 0.0, max(0.0, rec[7]) * inten, 0.0, 0.0, 0.0, 0.0,
                            max(0.0, rec[4]), max(0.0, rec[5]), max(0.0, rec[6]), tag, 0, 0, 0, 0)
            elif width == 6:
                seg += pack(x, y, z, rad, 0.0, 0.0, 0.0, inten, 0.0, 0.0, 0.0, 0.0,
                            max(0.0, rec[3]), max(0.0, rec[4]), max(0.0, rec[5]), tag, 0, 0, 0, 0)
            else:
                seg += pack(x, y, z, rad, 0.0, 0.0, 0.0, inten, 0.0, 0.0, 0.0, 0.0, col[0], col[1], col[2], tag, 0, 0, 0, 0)
            if x < lo[0]:
                lo[0] = x
            if x > hi[0]:
                hi[0] = x
            if y < lo[1]:
                lo[1] = y
            if y > hi[1]:
                hi[1] = y
            if z < lo[2]:
                lo[2] = z
            if z > hi[2]:
                hi[2] = z
    return {DRSP1_KINDS[k]: st.count(k) - before[k] for k in range(4)}


# ---------------------------------------------------------------------------- drsp1 pack compiler

def build_drsp1_pack(spec: Dict[str, Any], out_dir: Path, points: List[Tuple[Path, str]]) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = SplitMix64(int(spec.get("seed", 9001)))
    st = Drsp1Stream()
    plan: Dict[str, Any] = {}
    preset = spec.get("preset")
    if preset:
        if preset not in _DRSP1_GENERATORS:
            raise SystemExit(f"'{preset}' is not a drsp1 preset; drsp1 presets: {', '.join(sorted(_DRSP1_GENERATORS))}")
        plan = _DRSP1_GENERATORS[preset](st, spec, rng)
    defaults = {
        "radius": float(spec.get("point_radius", 0.01)),
        "intensity": float(spec.get("point_intensity", 1.0)),
        "color": _vec3(spec.get("point_color"), (1.0, 1.0, 1.0)),
        "cluster": int(spec.get("point_cluster", 0)),
    }
    for obj in spec.get("primitives_list", []):
        drsp1_add_object(st, obj, defaults)
    ingested: List[Dict[str, Any]] = []
    spec_points = spec.get("points_file")
    if spec_points:
        points = [(Path(spec_points), str(spec.get("points_format", "auto")))] + list(points)
    for path, fmt in points:
        got = drsp1_ingest_points(st, path, fmt, defaults)
        ingested.append({"file": path.name, "format": fmt, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **got})
    if st.count() == 0:
        raise SystemExit("drsp1 pack holds zero primitives: give a preset, a spec with primitives, or --points")

    frames = int(spec.get("frames", plan.get("frames", 240)))
    fps = float(spec.get("fps", 30.0))
    trail_samples = int(spec.get("trail_samples", plan.get("trail_samples", 16)))
    arc_samples = int(spec.get("arc_samples", plan.get("arc_samples", 24)))
    trail_stride = max(1, int(spec.get("trail_stride", plan.get("trail_stride", 1))))
    stream = st.stream(trail_samples, arc_samples)
    check = drsp1_validate(stream)
    if not check["ok"]:
        raise SystemExit(f"drsp1 stream refused: {check['reason']} (record {check['record']})")
    lo, hi = st.bounds()
    if "bounds" in spec:
        lo, hi = [float(x) for x in spec["bounds"]["min"]], [float(x) for x in spec["bounds"]["max"]]

    cam = dict(plan.get("camera", {}))
    cam.update(spec.get("camera", {}))
    cam_l = drsp1_camera_track(cam, frames, fps, lo, hi, portrait=False)
    cam_p = drsp1_camera_track(cam, frames, fps, lo, hi, portrait=True)
    far = 0.0
    for off in range(0, len(cam_l), 160):
        px, py, pz = struct.unpack_from("<3d", cam_l, off + 16)
        for cx in (lo[0], hi[0]):
            for cy in (lo[1], hi[1]):
                for cz in (lo[2], hi[2]):
                    far = max(far, math.sqrt((cx - px) ** 2 + (cy - py) ** 2 + (cz - pz) ** 2))
    clip = spec.get("clip", [max(1e-3, 2e-4 * far), 1.05 * far])

    look = dict(DRSP1_LOOK)
    look.update(plan.get("look", {}))
    look.update(spec.get("look", {}))
    counts = [st.count(k) for k in range(4)]
    consts = {
        "protocol": "drsp1",
        "version": DRSP1_VERSION,
        "lattice_modulus": MMOD,
        "primitive_stream": DRSP1_STREAM_FILE,
        "header_bytes": DRSP1_HEADER_BYTES,
        "record_bytes": DRSP1_RECORD_BYTES,
        "n_primitives": st.count(),
        "kind_counts": {DRSP1_KINDS[k]: counts[k] for k in range(4)},
        "trail_samples": trail_samples,
        "arc_samples": arc_samples,
        "trail_stride": trail_stride,
        "frames": frames,
        "fps": fps,
        "bounds": {"min": lo, "max": hi},
        "clip": [float(clip[0]), float(clip[1])],
        "look": look,
        "clusters": spec.get("clusters", plan.get("clusters", {})),
        "preset": preset or "",
        "seed": int(spec.get("seed", 9001)),
        "sources": ingested,
        "provenance": spec.get("provenance", {}),
    }
    (out_dir / "consts.json").write_text(json.dumps(consts, indent=2) + "\n", encoding="utf-8")
    (out_dir / DRSP1_STREAM_FILE).write_bytes(stream)
    (out_dir / "camera_landscape.bin").write_bytes(cam_l)
    (out_dir / "camera_portrait.bin").write_bytes(cam_p)
    seal, method = drsp1_seal_pack(out_dir)
    (out_dir / "seal224.bin").write_bytes(seal)
    return {
        "ok": True,
        "protocol": "drsp1",
        "scene_dir": str(out_dir),
        "n_primitives": st.count(),
        "kind_counts": consts["kind_counts"],
        "frames": frames,
        "stream_bytes": len(stream),
        "stream_sha256": hashlib.sha256(stream).hexdigest(),
        "bounds": consts["bounds"],
        "seal224_bytes": len(seal),
        "seal224_sha256": hashlib.sha256(seal).hexdigest(),
        "seal_method": method,
    }


def inspect_drsp1_pack(scene_dir: Path) -> Dict[str, Any]:
    consts = json.loads((scene_dir / "consts.json").read_text(encoding="utf-8"))
    stream = (scene_dir / DRSP1_STREAM_FILE).read_bytes()
    check = drsp1_validate(stream)
    cuts = sorted(p.stem.replace("camera_", "") for p in scene_dir.glob("camera_*.bin"))
    return {
        "scene_dir": str(scene_dir),
        "protocol": "drsp1",
        "lattice_modulus": consts["lattice_modulus"],
        "n_primitives": check["count"],
        "kind_counts": {DRSP1_KINDS[k]: check["kind_count"][k] for k in range(4)},
        "trail_samples": check["trail_samples"],
        "arc_samples": check["arc_samples"],
        "stream": {"status": check["status"], "reason": check["reason"], "bytes": len(stream),
                   "sha256": hashlib.sha256(stream).hexdigest()},
        "cuts": {c: (scene_dir / f"camera_{c}.bin").stat().st_size // 160 for c in cuts},
        "seal224": drsp1_seal_verify(scene_dir),
    }


def scene_protocol(scene_dir: Path) -> str:
    consts = json.loads((scene_dir / "consts.json").read_text(encoding="utf-8"))
    return str(consts.get("protocol", "aquarius-legacy"))


def inspect_scene_pack(scene_dir: Path) -> Dict[str, Any]:
    if scene_protocol(scene_dir) == "drsp1":
        return inspect_drsp1_pack(scene_dir)
    consts = json.loads((scene_dir / "consts.json").read_text(encoding="utf-8"))
    pb = (scene_dir / "particles.bin").stat().st_size
    tb = (scene_dir / "tables.bin").stat().st_size
    cuts = sorted(p.stem.replace("camera_", "") for p in scene_dir.glob("camera_*.bin"))
    cam_counts = {c: (scene_dir / f"camera_{c}.bin").stat().st_size // 160 for c in cuts}
    seal_path = scene_dir / "seal224.bin"
    seal_info: Dict[str, Any] = {"present": False}
    if seal_path.is_file():
        res = ss_seal_verify_224(seal_path.read_bytes(), canonical_scene_pack_payload(scene_dir))
        seal_info = {"present": True, **res}
    return {
        "scene_dir": str(scene_dir),
        "lattice_modulus": consts["lattice_modulus"],
        "n_total": consts["n_total"],
        "points_per_frame": consts["n_total"] * consts.get("trail_points", 11),
        "particles_bytes": pb,
        "tables_bytes": tb,
        "total_pack_bytes": pb + tb + sum((scene_dir / f"camera_{c}.bin").stat().st_size for c in cuts),
        "cuts": cam_counts,
        "seal224": seal_info,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="denserender universal Softspace scene pack compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("presets", help="List built-in procedural scene presets of both protocols")

    b = sub.add_parser("build", help="Compile a preset, a declarative JSON spec or external point clouds into a scene pack")
    b.add_argument("--protocol", default="", choices=["", "drsp1", "aquarius-legacy"],
                   help="Scene protocol; inferred from the preset, the spec or --points when omitted")
    b.add_argument("--preset", default="", choices=sorted(list(PRESETS.keys()) + list(DRSP1_PRESETS.keys())))
    b.add_argument("--spec", default="", help="Optional path to custom JSON scene specification")
    b.add_argument("--out", required=True, help="Output scene pack directory")
    b.add_argument("--points", action="append", default=[],
                   help="drsp1: external point-cloud or filament file, FILE or FILE:FORMAT (.json or little-endian float32 .bin); repeatable")
    b.add_argument("--points-format", default="auto", choices=["auto", "json", "xyz", "xyzrgb", "xyzsrgbi", "drsp1"],
                   help="drsp1: record layout of --points files (auto: .json as json, other files as xyzsrgbi)")
    b.add_argument("--primitives", type=int, default=0, help="drsp1: override the preset primitive count")
    b.add_argument("--particles", type=int, default=0, help="Override total flow particle count")
    b.add_argument("--frames", type=int, default=0, help="Override camera track frame count")
    b.add_argument("--seed", type=int, default=-1, help="Override deterministic PRNG seed")

    ins = sub.add_parser("inspect", help="Inspect an existing softspace scene pack")
    ins.add_argument("scene_dir")

    vs = sub.add_parser("verify-seal", help="Verify a scene pack's 224 B incremental seal")
    vs.add_argument("scene_dir")

    args = ap.parse_args()
    if args.cmd == "presets":
        legacy = {k: {"protocol": "aquarius-legacy", **v} for k, v in PRESETS.items()}
        print(json.dumps({**DRSP1_PRESETS, **legacy}, indent=2))
        return 0
    if args.cmd == "inspect":
        print(json.dumps(inspect_scene_pack(Path(args.scene_dir)), indent=2))
        return 0
    if args.cmd == "verify-seal":
        sdir = Path(args.scene_dir)
        if scene_protocol(sdir) == "drsp1":
            res = drsp1_seal_verify(sdir)
            print(json.dumps(res, indent=2))
            return 0 if res["ok"] else 1
        seal_file = sdir / "seal224.bin"
        if not seal_file.is_file():
            print(json.dumps({"ok": False, "status": "state_mismatch", "reason": "seal224_missing"}, indent=2))
            return 1
        res = ss_seal_verify_224(seal_file.read_bytes(), canonical_scene_pack_payload(sdir))
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.cmd == "build":
        custom = json.loads(Path(args.spec).read_text(encoding="utf-8")) if args.spec else {}
        protocol = args.protocol or str(custom.get("protocol", ""))
        if not protocol:
            protocol = "drsp1" if (args.points or args.preset in DRSP1_PRESETS or custom.get("preset") in DRSP1_PRESETS) else "aquarius-legacy"
        if protocol == "drsp1":
            if isinstance(custom.get("primitives"), list):
                custom["primitives_list"] = custom.pop("primitives")
            external = bool(args.points or custom.get("primitives_list") or custom.get("points_file"))
            preset = args.preset or str(custom.get("preset", "")) or ("" if external else "galaxy-cloud")
            if preset in PRESETS:
                raise SystemExit(f"'{preset}' is an aquarius-legacy preset; drsp1 presets: {', '.join(sorted(DRSP1_PRESETS))}")
            spec = dict(DRSP1_PRESETS.get(preset, {}))
            spec.update(custom)
            spec["preset"] = preset
            count = args.primitives or args.particles
            if count > 0:
                spec["primitives"] = count
            if args.frames > 0:
                spec["frames"] = args.frames
            if args.seed >= 0:
                spec["seed"] = args.seed
            points = []
            for item in args.points:      # FILE, or FILE:FORMAT to mix layouts in one pack
                path, _, fmt = item.rpartition(":")
                if path and fmt in ("json", "xyz", "xyzrgb", "xyzsrgbi", "drsp1"):
                    points.append((Path(path), fmt))
                else:
                    points.append((Path(item), args.points_format))
            print(json.dumps(build_drsp1_pack(spec, Path(args.out), points), indent=2))
            return 0
        preset = args.preset or "torus-lattice"
        if preset in DRSP1_PRESETS:
            raise SystemExit(f"'{preset}' is a drsp1 preset; aquarius-legacy presets: {', '.join(sorted(PRESETS))}")
        spec = dict(PRESETS[preset])
        spec.update(custom)
        if args.particles > 0:
            spec["n_flow"] = args.particles
        if args.frames > 0:
            spec["frames"] = args.frames
        if args.seed >= 0:
            spec["seed"] = args.seed
        print(json.dumps(build_scene_pack(spec, Path(args.out)), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
