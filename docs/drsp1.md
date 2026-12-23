# drsp1: universal resolution-unbounded scene protocol

`drsp1` is the scene protocol of `denserender`. a scene is a stream of 80-byte primitives of any count. every primitive holds one point of the integer lattice `z_m x z_m` (`m = 22,500 x 2^16 = 1,474,560,000`) and one increment per frame. the gpu reads each primitive's lattice point at the requested frame through a closed-form jump and evaluates the primitive analytically at the output size. the engines compile zero scene geometry into their kernels: the picture is a function of the stream.

a pack whose `consts.json` names `"protocol": "drsp1"` runs this protocol on both engines. a pack without the key, or with `"aquarius-legacy"`, runs the twelve-vessel loop.

## pack layout

```text
scene_dir/
├── consts.json            # "protocol": "drsp1", counts, clip planes, the sealed look
├── drsp1_primitives.bin   # one 80-byte header, then n 80-byte records grouped by kind
├── camera_<cut>.bin       # (f + 1) x 20 float64 camera records, one cut per file
└── seal224.bin            # 224-byte imp-9 seal of consts.json and drsp1_primitives.bin
```

all words are little-endian. `src/drsp1/drsp1.h` declares both structures and asserts their sizes.

## stream header (80 bytes)

| offset | type | field | value |
| ---: | --- | --- | --- |
| 0 | `u32` | `magic` | `0x50535244`, ascii `DRSP` |
| 4 | `u32` | `version` | `1` |
| 8 | `u32` | `header_bytes` | `80` |
| 12 | `u32` | `record_bytes` | `80` |
| 16 | `u32` | `lattice_modulus` | `1474560000` |
| 20 | `u32` | `flags` | `0` |
| 24 | `u64` | `count` | records in the stream |
| 32 | `u64 x 4` | `kind_count` | records of each kind, in kind order |
| 64 | `u32` | `trail_samples` | samples of one `phase_ribbon`, `2` to `64` |
| 68 | `u32` | `arc_samples` | samples of one `filament_arc`, `2` to `64` |
| 72 | `u32 x 2` | `reserved` | `0` |

records are grouped by kind in ascending order, so the four counts place every kind segment in the stream.

## primitive record (80 bytes)

five rows of 16 bytes. the layout is identical in c11, c++, rust, the metal shading language and wgsl.

| offset | type | field | meaning |
| ---: | --- | --- | --- |
| 0 | `f32 x 3` | `pos` | world-space anchor `(x, y, z)` |
| 12 | `f32` | `radius` | physical radius in world units |
| 16 | `f32 x 3` | `vec_a` | orbit semi-axis `a`, or the arc tangent at the anchor |
| 28 | `f32` | `intensity` | emission intensity |
| 32 | `f32 x 3` | `vec_b` | orbit semi-axis `b`, or the arc end node |
| 44 | `f32` | `opacity` | extinction opacity in `[0, 1]` |
| 48 | `f32 x 3` | `color` | linear scene rgb |
| 60 | `u32` | `tag` | kind in bits `0-7`, shape in bits `8-15`, cluster in bits `16-31` |
| 64 | `u32` | `p0` | primary phase on `z_m` |
| 68 | `u32` | `l0` | secondary phase on `z_m` |
| 72 | `u32` | `dp` | primary increment per frame |
| 76 | `u32` | `dl` | secondary increment per frame |

the four lattice words lie below `m`. the shape byte `q` gives the kind its one shape parameter `s = q / 255`. the cluster tag groups primitives for the compiler and the receipts; the renderer treats every cluster alike.

## the four kinds

write `theta = 2 pi p / m` and `lambda = 2 pi l / m` for the lattice point `(p, l)` of a primitive at a frame.

- **`0` `point_splat`.** centre `c = pos + a cos(theta) + b sin(theta)`, a point on its own ellipse, at rest when `a = b = 0`. the profile is a gaussian core of sigma `radius / 2` and a halo of weight `s`. `lambda` drives scintillation.
- **`1` `phase_ribbon`.** the harmonic torus curve `c = pos + (1 + s cos(lambda)) (a cos(theta) + b sin(theta)) + s sqrt(|a| |b|) sin(lambda) n`, with `n` the unit normal of `a x b`. the ribbon is the same primitive at `trail_samples` earlier frames, `trail_stride` frames apart, each sample an exact lattice state. `(dp, dl) = (p, q) d` winds a `(p, q)` torus knot.
- **`2` `filament_arc`.** a mirror-symmetric cubic from `pos` to `vec_b` that leaves `pos` along `vec_a`. `s` scales a helical ripple whose phase is `lambda`, and a pulse of light travels the arc at position `p / m`.
- **`3` `analytic_orb`.** centre as for the splat. the profile is the line integral through a ball of emitting gas, or through a shell of inner ratio `s`. `lambda` drives pulsation.

## lattice maps

one frame adds `(dp, dl)` to `(p, l)` modulo `m`. the map is a bijection of the state of a stream of any length and erases nothing. `f` frames equal one closed-form translation, `p0 + f dp mod m`, which the kernels compute with one shift-add multiply and one modular add on 32-bit words. the frame index reduces modulo `m` first, so the jump covers every frame. `m` frames return every primitive to its start.

`denserender gates --state <pack>` checks these maps on the gpu for the pack at hand:

- single steps to frames `1`, `37`, `450`, `899`, `900` and `1800` equal the direct map of the c11 kernel and the gpu's own jump
- the jump at frame `m` returns the start, and the jump at `m + 37` equals frame `37`
- `1,800` reverse steps restore every state word, with `0` residual and `0` erased interior bits
- the 224-byte seal verifies, and one flipped payload bit turns it to `altered`

## boundary evaluation

every primitive is drawn by one instanced quad or strip whose instance index is its record index. light adds into a 32-bit floating-point target, so the result is independent of draw order and a pixel that receives hundreds of small additions keeps every one of them. the metal engine always takes that target; the wgpu engine takes it on every adapter that blends and filters the format and a half-float target on the others, and reports its choice as `accumulation`. `--accum 16` selects the half-float target, which halves the memory of the accumulation pass.

- **resolution.** radii are world units. the vertex stage convolves each profile with the pixel kernel, the circle of confusion of the lens and the open shutter, and rescales the amplitude so the flux stays constant. a splat smaller than a pixel keeps its light, and the mean luma of one pack holds within `0.02` across 1920 x 1080, 7680 x 4320 and 15360 x 8640.
- **depth.** a primitive with `opacity > 0` absorbs. an extinction pass at a quarter of the size sums optical depth and its first two depth moments per pixel, and every emitter reads the share of absorbers in front of it. the pass is order-independent.
- **bloom.** lobes are radii in units of the picture height, shared between the two pyramid levels that bracket them, so the look holds at every size.
- **tone.** the film curve is `aces` or `agx` (with a contrast power and saturation), then srgb encoding with a one-code dither.

## sealed admission

the seal covers the canonical payload `le64(len(consts)) || consts || le64(len(stream)) || stream` in seal domain `0x44525031`. both engines validate the stream and verify the seal before any gpu work:

| status | cause | engine exit |
| --- | --- | ---: |
| `verified` | the stored 224 bytes equal the recomputed seal | `0` |
| `altered` | a 224-byte seal that differs in any bit, or a payload that changed | `3` |
| `nonconforming_peer` | a seal of another length, or a stream that breaks the layout | `3` |
| `state_mismatch` | the seal or the stream is absent, or a lattice word is at or above `m` | `3` |

three implementations produce the seal byte for byte: the c11 kernel (`src/drsp1/drsp1_core.c`), the python reference in the compiler, and the rust oracle. `cargo test` checks all three against one pack.

## consts.json

| key | meaning |
| --- | --- |
| `protocol` | `"drsp1"` |
| `n_primitives`, `kind_counts` | counts, equal to the stream header |
| `trail_samples`, `arc_samples`, `trail_stride` | curve sampling |
| `clip` | near and far planes |
| `bounds`, `clusters`, `sources`, `provenance` | compiler records |
| `look` | `exposure`, `tonemap`, `agx_contrast`, `slope`, `saturation`, `vignette`, `bloom`, `bloom_threshold`, `bloom_lobes`, `pixel_sigma`, `kernel_cap`, `halo_scale`, `halo_gain`, `extinction`, `scintillation`, `arc_turns`, `arc_floor`, `arc_pulse`, `shutter`, `lens`, `background` |

a look flag on the command line (`--exposure`, `--bloom`, `--tonemap`, `--contrast`, `--sat`, `--halo`, `--extinction`, `--shutter`, `--soft`) takes the place of the sealed value for that run and leaves the seal in place.

## compiling packs

```sh
denserender scene presets
denserender scene build --protocol drsp1 --preset galaxy-cloud --out out/galaxy
denserender scene build --protocol drsp1 --preset harmonic-knot --primitives 60000 --out out/knot
denserender scene build --protocol drsp1 --preset lattice-crystal --out out/crystal
denserender scene build --protocol drsp1 --spec spec.json --out out/custom
denserender scene build --protocol drsp1 --points cloud.bin --points-format xyzsrgbi --out out/cloud
denserender scene build --protocol drsp1 --spec spec.json --points cloud.bin:xyz --points stars.bin:xyzsrgbi --points shapes.json --out out/mixed
denserender scene inspect out/knot
denserender scene verify-seal out/knot
```

`--points` ingests external data and repeats for several files. `--points-format` names the layout of every file, and `FILE:FORMAT` names the layout of one file, so one pack takes several layouts:

| format | record |
| --- | --- |
| `json` | a list of points, or an object with `points`, `filaments` and `primitives` lists |
| `xyz` | `float32 x 3` |
| `xyzrgb` | `float32 x 6` |
| `xyzsrgbi` | `float32 x 8`: `x, y, z, size, r, g, b, intensity` |
| `drsp1` | raw 80-byte wire records of any kinds |

a json point is `[x, y, z]`, `[x, y, z, r, g, b]`, `[x, y, z, r, g, b, radius, intensity]` or an object such as `{"kind": "phase_ribbon", "pos": [0, 0, 0], "a": [4, 0, 0], "b": [0, 4, 0], "shape": 0.4, "color": [1, 0.6, 0.2], "radius": 0.02, "phase": 0.25, "rate": 0.001, "rate2": 0.0015}`. phases are turns and rates are turns per frame; `p0`, `l0`, `dp` and `dl` give lattice words directly. a spec sets `camera` (an orbit, or `keyframes`), `look`, `frames`, `trail_samples`, `arc_samples`, `trail_stride`, and `primitives`. the compiler writes one camera file per cut: the portrait cut stands where the landscape cut stands and widens its lens until both share one horizontal field.

## rendering

```sh
denserender --backend metal frames --state out/knot --frames 0,36 --size 7680x4320 --out out/frames
denserender --backend wgpu frames --state out/knot --frames 0 --size 1920x1080 --out out/frames
denserender --backend metal film --state out/knot --frames 0-239 --size 3840x2160 --movie out/knot.mp4
denserender --backend wgpu film --state out/knot --frames 0-239 --size 3840x2160 --movie out/knot.mp4 --digest 1
denserender points --state out/knot --frames 0 --out out/points
denserender gates --state out/knot
```

`frames` writes srgb png files and prints, per frame, gpu time, the sha-256 of the bgra pixels and picture statistics (shares of near-black and blown-out pixels, mean luma). `film` encodes hevc through videotoolbox on both backends, the metal engine through the framework and the wgpu engine through ffmpeg, and tags the stream bt.709. `points` writes the boundary read-out: the head position, tangent and lattice point of every primitive.

## measured on apple m6

one pack of `2,271,836` primitives (`2,268,921` splats, `2,188` ribbons, `683` arcs, `44` orbs; `181,746,960` stream bytes), compiled from `105` c11 capsule ports and two fourier-ring echo files. frame times are medians of five runs, over frames `0` and `36`:

| measurement | metal | wgpu over metal |
| --- | ---: | ---: |
| gpu time per frame at 7680 x 4320, 32-bit accumulation | `28.3-28.5 ms` | `28.1-28.7 ms` |
| gpu time per frame at 7680 x 4320, `--accum 16` | `26.5-26.7 ms` | `26.3-26.5 ms` |
| gpu time per frame at 15360 x 8640, 32-bit accumulation | `64.7 ms` | |
| gpu time per frame at 15360 x 8640, `--accum 16` | `57.1 ms` | `54.2 ms` |
| seal verification of the pack | `54.4 ms` | `55.8 ms` |
| `1,800` forward steps on `4,543,672` state words | `2,863.7 ms` of gpu time | `3,010.2 ms` of wall time |
| `1,800` reverse steps | `2,802.6 ms` of gpu time | `2,963.4 ms` of wall time |
| uncompute residual after `1,800` reverse steps | `0` | `0` |

both backends reach the same state digest at frame `1800`. at 1920 x 1080 with 32-bit accumulation `98.45 %` of the `2,073,600` pixels of the two backends are identical, all but `1` agree within `2 / 255`, the largest difference is `3 / 255` and the mean difference is `0.0054 / 255`. with `--accum 16` on both, every sampled pixel agrees within `2 / 255`. the half-float picture stays within `2 / 255` of the 32-bit picture on `99.7 %` of the pixels and reaches `11 / 255` where hundreds of stars share one pixel.

## formal specification

`proofs/lean/drsp1_spec.lean` (lean 4.35.0, zero `sorry`, axioms `propext`, `Classical.choice` and `Quot.sound`) binds every frame to `cavity_transition` and proves:

- `drsp1_lattice_step_reversible`, `drsp1_frame_composition`, `drsp1_stream_uncompute_exact`, `drsp1_stream_period_closure`: the step is a two-sided bijection, `k` frames equal the direct map, and reverse stepping restores the stream, for every stream length
- `drsp1_gpu_mulmod_exact`, `drsp1_gpu_frame_jump_exact`: the 32-bit shift-add kernel equals the jump for every frame
- `drsp1_boundary_injective`, `drsp1_pack_boundary_injective`: distinct conforming scenes reach distinct boundary states at every frame
- `drsp1_fixed_geometry_collapses_distinct_scenes`, `drsp1_fixed_geometry_violates_faithfulness`: every renderer with one fixed geometry identifies distinct scenes
- `drsp1_resident_cavity_bounded`, `drsp1_cavity_tick_confined`: every resident word stays below `m < 2^31` with zero exterior history bytes
- `drsp1_seal_alteration_fails_closed`, `drsp1_seal_byte_flip_fails_closed`, `drsp1_seal_strip_ablation_sound`: the gate opens for the recomputed 224-byte seal alone

`make lean` checks all four specification files and prints the axioms of every theorem.
