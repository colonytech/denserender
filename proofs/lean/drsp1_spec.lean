import cavity_core
import reverse_uno

/-!
# drsp1_spec — universal resolution-unbounded scene protocol (`drsp1`)

lean-first specification of the `drsp1` scene protocol that the native metal and
wgpu engines execute. a scene is a stream of `n` primitives for any `n : Nat`.
every primitive carries one point of `z_m x z_m` (`m = 22500 * 2^16`) and one
integer increment per frame. this file proves three groups of statements.

1. **reversible lattice.** the integer step is an exact bijection of the state of
   every stream length, `k` frames compose into one closed-form translation, the
   32-bit shift-add kernel that the gpu runs computes that translation, and reverse
   stepping uncomputes every frame with zero residual.
2. **universality.** the boundary read-out of a conforming scene at any frame is
   injective, so distinct scenes reach distinct boundary states, while every
   fixed-geometry renderer identifies distinct scenes.
3. **bounded cavity and sealed admission.** every resident lattice word stays below
   `m < 2^31` at every frame with zero exterior history bytes, and the 224-byte
   imp-9 scene seal passes a pack to the gpu exactly when the stored seal equals the
   recomputed seal.

every frame transition binds to `leanonme.cavity_core.cavity_transition`.
-/

namespace leanonme.drsp1_spec

open leanonme.jolt_spec
open leanonme.cavity_core
open leanonme.reverse_uno

/-! ## 1. integer phase lattice `z_m x z_m` -/

/-- lattice modulus `m = 22500 * 2^16 = 2^18 * 3^2 * 5^4`. -/
def lattice_modulus : Nat := 1474560000

theorem lattice_modulus_factored : lattice_modulus = 22500 * 2 ^ 16 := by decide

/-- `m < 2^31`: a lattice word fits a 32-bit register with one spare bit. -/
theorem lattice_modulus_fits_u32 : lattice_modulus < 2 ^ 31 := by decide

/-- addition on `z_m`. -/
def phase_add (a b : Nat) : Nat := (a + b) % lattice_modulus

/-- additive inverse on `z_m`. -/
def phase_neg (d : Nat) : Nat := (lattice_modulus - d % lattice_modulus) % lattice_modulus

/-- the branch form of modular addition that the metal and wgsl kernels execute on 32-bit words. -/
def gpu_addmod (a b : Nat) : Nat :=
  if lattice_modulus ≤ a + b then a + b - lattice_modulus else a + b

theorem phase_add_lt (a b : Nat) : phase_add a b < lattice_modulus := by
  unfold phase_add lattice_modulus
  omega

/-- for operands below `m` the kernel's branch form equals addition on `z_m`, and the 32-bit sum
    stays below `2^32`. -/
theorem gpu_addmod_exact (a b : Nat) (ha : a < lattice_modulus) (hb : b < lattice_modulus) :
    gpu_addmod a b = phase_add a b ∧ a + b < 2 ^ 32 := by
  unfold gpu_addmod phase_add lattice_modulus at *
  constructor
  · split <;> omega
  · omega

/-- one frame forward on one lattice word with increment `d`. -/
def step_fwd (d p : Nat) : Nat := phase_add p d

/-- one frame backward on one lattice word with increment `d`. -/
def step_rev (d p : Nat) : Nat := phase_add p (phase_neg d)

theorem step_rev_fwd (d p : Nat) (hp : p < lattice_modulus) : step_rev d (step_fwd d p) = p := by
  unfold step_rev step_fwd phase_add phase_neg lattice_modulus at *
  omega

theorem step_fwd_rev (d p : Nat) (hp : p < lattice_modulus) : step_fwd d (step_rev d p) = p := by
  unfold step_rev step_fwd phase_add phase_neg lattice_modulus at *
  omega

/-- `k`-fold application of one map. -/
def iterate {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | k + 1, x => f (iterate f k x)

theorem iterate_shift {α : Type} (f : α → α) (k : Nat) (x : α) :
    iterate f (k + 1) x = iterate f k (f x) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    show f (iterate f (k + 1) x) = f (iterate f k (f x))
    rw [ih]

/-- `k` forward frames of one lattice word equal one closed-form translation, for every `k`. -/
theorem frame_composition_word (d p k : Nat) (hp : p < lattice_modulus) :
    iterate (step_fwd d) k p = (p + k * d) % lattice_modulus := by
  induction k with
  | zero =>
    show p = (p + 0 * d) % lattice_modulus
    unfold lattice_modulus at *
    omega
  | succ k ih =>
    show step_fwd d (iterate (step_fwd d) k p) = (p + (k + 1) * d) % lattice_modulus
    rw [ih, Nat.add_one_mul]
    unfold step_fwd phase_add lattice_modulus
    omega

/-- the frame index reduces modulo `m`, so the closed-form map covers every `f : Nat`. -/
theorem frame_index_reduction (f p d : Nat) :
    (p + f * d) % lattice_modulus = (p + (f % lattice_modulus) * d) % lattice_modulus := by
  have h : f * d = lattice_modulus * ((f / lattice_modulus) * d) + (f % lattice_modulus) * d := by
    rw [← Nat.mul_assoc, ← Nat.add_mul, Nat.div_add_mod]
  rw [h]
  unfold lattice_modulus
  omega

/-- period closure: `m` frames return every lattice word to its start. -/
theorem period_closure_word (d p : Nat) (hp : p < lattice_modulus) :
    iterate (step_fwd d) lattice_modulus p = p := by
  rw [frame_composition_word d p lattice_modulus hp]
  unfold lattice_modulus at *
  omega

/-! ### the 32-bit shift-add kernel -/

/-- the shift-add multiply that both kernels run on 32-bit words: `fuel` halvings of the frame index. -/
def gpu_mulmod_loop : Nat → Nat → Nat → Nat → Nat
  | 0, _, acc, _ => acc
  | fuel + 1, f, acc, base =>
    gpu_mulmod_loop fuel (f / 2) (if f % 2 = 1 then gpu_addmod acc base else acc) (gpu_addmod base base)

/-- `(f * d) mod m` on 32-bit words for a frame index below `2^32`. -/
def gpu_mulmod (f d : Nat) : Nat := gpu_mulmod_loop 32 f 0 d

private theorem mul_double_mod (q b : Nat) (hb : b < lattice_modulus) :
    ∃ t : Nat, q * ((b + b) % lattice_modulus) + t * lattice_modulus = 2 * (q * b) := by
  rcases Nat.lt_or_ge (b + b) lattice_modulus with hlt | hge
  · refine ⟨0, ?_⟩
    rw [Nat.mod_eq_of_lt hlt, Nat.mul_add]
    omega
  · refine ⟨q, ?_⟩
    have hmod : (b + b) % lattice_modulus = b + b - lattice_modulus := by
      unfold lattice_modulus at *
      omega
    have hle : q * lattice_modulus ≤ q * (b + b) := Nat.mul_le_mul_left q hge
    rw [hmod, Nat.mul_sub, Nat.mul_add]
    rw [Nat.mul_add] at hle
    omega

theorem gpu_mulmod_loop_exact (fuel f acc base : Nat)
    (ha : acc < lattice_modulus) (hb : base < lattice_modulus) :
    gpu_mulmod_loop fuel f acc base = (acc + (f % 2 ^ fuel) * base) % lattice_modulus := by
  induction fuel generalizing f acc base with
  | zero =>
    show acc = (acc + (f % 2 ^ 0) * base) % lattice_modulus
    rw [Nat.pow_zero, Nat.mod_one, Nat.zero_mul, Nat.add_zero, Nat.mod_eq_of_lt ha]
  | succ n ih =>
    have hdecomp : f % 2 ^ (n + 1) = f % 2 + 2 * (f / 2 % 2 ^ n) := by
      rw [Nat.pow_succ, Nat.mul_comm (2 ^ n) 2, Nat.mod_mul]
    have hbase : gpu_addmod base base = (base + base) % lattice_modulus :=
      (gpu_addmod_exact base base hb hb).1
    have hbase_lt : gpu_addmod base base < lattice_modulus := by
      rw [hbase]
      exact phase_add_lt base base
    obtain ⟨t, ht⟩ := mul_double_mod (f / 2 % 2 ^ n) base hb
    show gpu_mulmod_loop n (f / 2) (if f % 2 = 1 then gpu_addmod acc base else acc)
        (gpu_addmod base base) = (acc + (f % 2 ^ (n + 1)) * base) % lattice_modulus
    rw [hdecomp]
    rcases Nat.mod_two_eq_zero_or_one f with h0 | h1
    · have hprod : (0 + 2 * (f / 2 % 2 ^ n)) * base = 2 * ((f / 2 % 2 ^ n) * base) := by
        rw [Nat.zero_add, Nat.mul_assoc]
      have hbit : (if f % 2 = 1 then gpu_addmod acc base else acc) = acc := by
        rw [h0]
        rfl
      rw [hbit, h0, ih (f / 2) acc (gpu_addmod base base) ha hbase_lt, hbase, hprod]
      unfold lattice_modulus at *
      omega
    · have hacc : gpu_addmod acc base = (acc + base) % lattice_modulus :=
        (gpu_addmod_exact acc base ha hb).1
      have hacc_lt : gpu_addmod acc base < lattice_modulus := by
        rw [hacc]
        exact phase_add_lt acc base
      have hprod : (1 + 2 * (f / 2 % 2 ^ n)) * base = base + 2 * ((f / 2 % 2 ^ n) * base) := by
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
      have hbit : (if f % 2 = 1 then gpu_addmod acc base else acc) = gpu_addmod acc base := by
        rw [h1]
        rfl
      rw [hbit, h1, ih (f / 2) (gpu_addmod acc base) (gpu_addmod base base) hacc_lt hbase_lt,
        hbase, hacc, hprod]
      unfold lattice_modulus at *
      omega

/-- the kernel's shift-add multiply equals `(f * d) mod m` for every 32-bit frame index. -/
theorem drsp1_gpu_mulmod_exact (f d : Nat) (hf : f < 2 ^ 32) (hd : d < lattice_modulus) :
    gpu_mulmod f d = (f * d) % lattice_modulus := by
  unfold gpu_mulmod
  rw [gpu_mulmod_loop_exact 32 f 0 d (by decide) hd, Nat.mod_eq_of_lt hf, Nat.zero_add]

/-- o(1) frame jump: for every frame `f : Nat`, one shift-add multiply and one modular add on
    32-bit words reach the state that `f` single steps reach. -/
theorem drsp1_gpu_frame_jump_exact (f p d : Nat)
    (hp : p < lattice_modulus) (hd : d < lattice_modulus) :
    gpu_addmod p (gpu_mulmod (f % lattice_modulus) d) = iterate (step_fwd d) f p := by
  have hf32 : f % lattice_modulus < 2 ^ 32 := by
    unfold lattice_modulus
    omega
  have hmul := drsp1_gpu_mulmod_exact (f % lattice_modulus) d hf32 hd
  have hmul_lt : gpu_mulmod (f % lattice_modulus) d < lattice_modulus := by
    rw [hmul]
    exact Nat.mod_lt _ (by decide)
  rw [(gpu_addmod_exact p _ hp hmul_lt).1, hmul, frame_composition_word d p f hp,
    frame_index_reduction f p d]
  unfold phase_add lattice_modulus
  omega

/-! ### streams of any length `n` -/

/-- lattice state of an `n`-primitive stream: one point of `z_m x z_m` per primitive. -/
abbrev stream_state (n : Nat) := Fin n → Nat × Nat

/-- every lattice word of the stream lies below `m`. -/
def stream_valid {n : Nat} (st : stream_state n) : Prop :=
  ∀ i, (st i).1 < lattice_modulus ∧ (st i).2 < lattice_modulus

/-- one frame forward on the whole stream, each primitive under its own increment. -/
def stream_fwd {n : Nat} (inc st : stream_state n) : stream_state n :=
  fun i => (step_fwd (inc i).1 (st i).1, step_fwd (inc i).2 (st i).2)

/-- one frame backward on the whole stream. -/
def stream_rev {n : Nat} (inc st : stream_state n) : stream_state n :=
  fun i => (step_rev (inc i).1 (st i).1, step_rev (inc i).2 (st i).2)

/-- the direct closed-form map of the whole stream to frame `k`. -/
def stream_compose {n : Nat} (k : Nat) (inc st : stream_state n) : stream_state n :=
  fun i => (((st i).1 + k * (inc i).1) % lattice_modulus,
    ((st i).2 + k * (inc i).2) % lattice_modulus)

theorem stream_fwd_valid {n : Nat} (inc st : stream_state n) : stream_valid (stream_fwd inc st) :=
  fun _ => ⟨phase_add_lt _ _, phase_add_lt _ _⟩

theorem stream_iterate_valid {n : Nat} (k : Nat) (inc st : stream_state n) (h : stream_valid st) :
    stream_valid (iterate (stream_fwd inc) k st) := by
  cases k with
  | zero => exact h
  | succ k => exact stream_fwd_valid inc _

/-- theorem d1: the stream step is an exact two-sided bijection for every stream length `n`. -/
theorem drsp1_lattice_step_reversible {n : Nat} (inc st : stream_state n) (h : stream_valid st) :
    stream_rev inc (stream_fwd inc st) = st ∧ stream_fwd inc (stream_rev inc st) = st := by
  constructor
  · funext i
    exact Prod.ext (step_rev_fwd _ _ (h i).1) (step_rev_fwd _ _ (h i).2)
  · funext i
    exact Prod.ext (step_fwd_rev _ _ (h i).1) (step_fwd_rev _ _ (h i).2)

theorem stream_iterate_apply {n : Nat} (k : Nat) (inc st : stream_state n) (i : Fin n) :
    iterate (stream_fwd inc) k st i =
      (iterate (step_fwd (inc i).1) k (st i).1, iterate (step_fwd (inc i).2) k (st i).2) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    show (step_fwd (inc i).1 (iterate (stream_fwd inc) k st i).1,
        step_fwd (inc i).2 (iterate (stream_fwd inc) k st i).2) = _
    rw [ih]
    rfl

/-- theorem d2: o(1) frame composition. `k` frames of an `n`-primitive stream equal the direct
    closed-form map, for every `k` and every `n`. -/
theorem drsp1_frame_composition {n : Nat} (k : Nat) (inc st : stream_state n)
    (h : stream_valid st) :
    iterate (stream_fwd inc) k st = stream_compose k inc st := by
  funext i
  rw [stream_iterate_apply, frame_composition_word _ _ _ (h i).1,
    frame_composition_word _ _ _ (h i).2]
  rfl

/-- theorem d3: exact reverse uncompute. `k` reverse frames after `k` forward frames restore the
    stream with zero residual, for every `k` and every `n`. -/
theorem drsp1_stream_uncompute_exact {n : Nat} (k : Nat) (inc st : stream_state n)
    (h : stream_valid st) :
    iterate (stream_rev inc) k (iterate (stream_fwd inc) k st) = st := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hv := stream_iterate_valid k inc st h
    have hstep := (drsp1_lattice_step_reversible inc (iterate (stream_fwd inc) k st) hv).1
    calc iterate (stream_rev inc) (k + 1) (iterate (stream_fwd inc) (k + 1) st)
        = iterate (stream_rev inc) k
            (stream_rev inc (iterate (stream_fwd inc) (k + 1) st)) := iterate_shift _ _ _
      _ = iterate (stream_rev inc) k
            (stream_rev inc (stream_fwd inc (iterate (stream_fwd inc) k st))) := rfl
      _ = iterate (stream_rev inc) k (iterate (stream_fwd inc) k st) := by rw [hstep]
      _ = st := ih

/-- period closure of the whole stream after `m` frames. -/
theorem drsp1_stream_period_closure {n : Nat} (inc st : stream_state n) (h : stream_valid st) :
    iterate (stream_fwd inc) lattice_modulus st = st := by
  funext i
  rw [stream_iterate_apply, period_closure_word _ _ (h i).1, period_closure_word _ _ (h i).2]

/-! ### binding to the unified reversible cavity -/

/-- the resting pass-h delta: the xor that leaves every carrier word in place. -/
def carrier_rest : pass_h_carrier := ⟨0, 0, 0, 0⟩

/-- one drsp1 frame of one primitive as a lawful cavity transition: the signed phase advances by
    the primary increment `dp`, the liquidlight accumulator by the secondary increment `dl`, and
    the cavity, light and shell generations advance together by one. -/
def drsp1_frame_transition (dp dl : Nat) : cavity_transition :=
  coupled_cavity_transition carrier_rest carrier_rest (dl : Int) (dp : Int) 1

/-- lattice read-out of the primary phase held in the cavity. -/
def cavity_phase (s : unified_cavity) : Nat := (s.signed_phase % (lattice_modulus : Int)).toNat

/-- lattice read-out of the secondary phase held in the liquidlight accumulator. -/
def cavity_swirl (s : unified_cavity) : Nat := (s.light_accum % (lattice_modulus : Int)).toNat

/-- theorem d4: the lattice step is the read-out of the cavity transition. one cavity frame moves
    both read-outs by exactly one lattice step. -/
theorem drsp1_cavity_frame_observes_lattice_step (dp dl : Nat) (s : unified_cavity) :
    cavity_phase ((drsp1_frame_transition dp dl).fwd s) = step_fwd dp (cavity_phase s) ∧
    cavity_swirl ((drsp1_frame_transition dp dl).fwd s) = step_fwd dl (cavity_swirl s) := by
  simp only [drsp1_frame_transition, coupled_cavity_transition, coupled_step_fwd, cavity_phase,
    cavity_swirl, step_fwd, phase_add, lattice_modulus]
  constructor <;> omega

/-- theorem d5: every frame keeps the cavity confined (one shared generation, zero exterior
    history bytes) and is undone exactly by the reverse transition. -/
theorem drsp1_cavity_tick_confined (dp dl k : Nat) (s : unified_cavity) (h : cavity_confined s) :
    cavity_confined (iterate (drsp1_frame_transition dp dl).fwd k s) ∧
    (drsp1_frame_transition dp dl).rev ((drsp1_frame_transition dp dl).fwd s) = s := by
  constructor
  · induction k with
    | zero => exact h
    | succ k ih => exact (drsp1_frame_transition dp dl).h_preserves_confinement _ ih
  · exact (drsp1_frame_transition dp dl).h_left_inv s

/-- an `n`-primitive stream of cavities is undone exactly, primitive by primitive. -/
theorem drsp1_stream_cavity_reversible {n : Nat} (inc : stream_state n)
    (cav : Fin n → unified_cavity) :
    (fun i => (drsp1_frame_transition (inc i).1 (inc i).2).rev
      ((drsp1_frame_transition (inc i).1 (inc i).2).fwd (cav i))) = cav :=
  funext fun i => (drsp1_frame_transition (inc i).1 (inc i).2).h_left_inv (cav i)

/-! ## 2. universality: scenes and boundary states -/

/-- the four primitive kinds of the wire protocol. -/
inductive primitive_kind where
  | point_splat
  | phase_ribbon
  | filament_arc
  | analytic_orb
  deriving DecidableEq, Repr

def primitive_kind.to_fin : primitive_kind → Fin 4
  | .point_splat  => ⟨0, by decide⟩
  | .phase_ribbon => ⟨1, by decide⟩
  | .filament_arc => ⟨2, by decide⟩
  | .analytic_orb => ⟨3, by decide⟩

def primitive_kind.of_fin : Fin 4 → primitive_kind
  | ⟨0, _⟩ => .point_splat
  | ⟨1, _⟩ => .phase_ribbon
  | ⟨2, _⟩ => .filament_arc
  | ⟨3, _⟩ => .analytic_orb

theorem kind_of_fin_to_fin (k : primitive_kind) : primitive_kind.of_fin k.to_fin = k := by
  cases k <;> rfl

theorem kind_to_fin_of_fin (k : Fin 4) : (primitive_kind.of_fin k).to_fin = k := by
  match k with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl
  | ⟨2, _⟩ => rfl
  | ⟨3, _⟩ => rfl

/-- one 80-byte wire primitive: sixteen 32-bit words (position, radius, two vectors, intensity,
    opacity, colour and the kind and cluster tag) and four lattice words `(p0, l0, dp, dl)`. -/
structure primitive where
  words : Fin 16 → UInt32
  p0 : Nat
  l0 : Nat
  dp : Nat
  dl : Nat

/-- a conforming primitive holds four lattice words below `m`. -/
def primitive_conforming (x : primitive) : Prop :=
  x.p0 < lattice_modulus ∧ x.l0 < lattice_modulus ∧
  x.dp < lattice_modulus ∧ x.dl < lattice_modulus

/-- boundary read-out of one primitive at frame `f`: the record the gpu evaluates, with its
    lattice point advanced by the closed-form map. -/
def primitive_boundary (f : Nat) (x : primitive) : primitive :=
  { x with
    p0 := (x.p0 + f * x.dp) % lattice_modulus
    l0 := (x.l0 + f * x.dl) % lattice_modulus }

/-- the boundary lattice point is the interior state after `f` single steps. -/
theorem primitive_boundary_matches_stepping (f : Nat) (x : primitive)
    (hx : primitive_conforming x) :
    (primitive_boundary f x).p0 = iterate (step_fwd x.dp) f x.p0 ∧
    (primitive_boundary f x).l0 = iterate (step_fwd x.dl) f x.l0 :=
  ⟨(frame_composition_word x.dp x.p0 f hx.1).symm,
   (frame_composition_word x.dl x.l0 f hx.2.1).symm⟩

theorem primitive_boundary_injective (f : Nat) (x y : primitive)
    (hx : primitive_conforming x) (hy : primitive_conforming y)
    (h : primitive_boundary f x = primitive_boundary f y) : x = y := by
  cases x with
  | mk xw xp xl xdp xdl =>
  cases y with
  | mk yw yp yl ydp ydl =>
  simp only [primitive_boundary, primitive.mk.injEq] at h
  obtain ⟨hw, hp, hl, hdp, hdl⟩ := h
  subst hw hdp hdl
  simp only [primitive_conforming] at hx hy
  have e1 : xp = yp := by
    unfold lattice_modulus at *
    omega
  have e2 : xl = yl := by
    unfold lattice_modulus at *
    omega
  subst e1 e2
  rfl

/-- a drsp1 scene: a stream of `n` primitives, for any `n`. -/
abbrev scene (n : Nat) := Fin n → primitive

def scene_conforming {n : Nat} (s : scene n) : Prop := ∀ i, primitive_conforming (s i)

/-- boundary state of a scene at frame `f`. -/
def scene_boundary {n : Nat} (f : Nat) (s : scene n) : scene n :=
  fun i => primitive_boundary f (s i)

/-- theorem d6: protocol injectivity. at every frame and for every stream length, two conforming
    scenes with one boundary state are one scene. -/
theorem drsp1_boundary_injective {n : Nat} (f : Nat) (s t : scene n)
    (hs : scene_conforming s) (ht : scene_conforming t)
    (h : scene_boundary f s = scene_boundary f t) : s = t :=
  funext fun i => primitive_boundary_injective f (s i) (t i) (hs i) (ht i) (congrFun h i)

/-- distinct conforming scenes reach distinct boundary states at every frame. -/
theorem drsp1_distinct_scenes_distinct_boundaries {n : Nat} (f : Nat) (s t : scene n)
    (hs : scene_conforming s) (ht : scene_conforming t) (hne : s ≠ t) :
    scene_boundary f s ≠ scene_boundary f t :=
  fun h => hne (drsp1_boundary_injective f s t hs ht h)

/-- the stream length belongs to the boundary state: packs of any two lengths with one boundary
    state are one pack. -/
theorem drsp1_pack_boundary_injective (f : Nat) (x y : (n : Nat) × scene n)
    (hx : scene_conforming x.2) (hy : scene_conforming y.2)
    (h : (⟨x.1, scene_boundary f x.2⟩ : (n : Nat) × scene n) = ⟨y.1, scene_boundary f y.2⟩) :
    x = y := by
  obtain ⟨n, s⟩ := x
  obtain ⟨m, t⟩ := y
  simp only [Sigma.mk.injEq] at h
  obtain ⟨hn, hst⟩ := h
  subst hn
  rw [drsp1_boundary_injective f s t hx hy (eq_of_heq hst)]

/-- the drsp1 boundary is observationally faithful in the sense of `reverse_uno`. -/
theorem drsp1_boundary_observationally_faithful {n : Nat} :
    observational_faithful (fun s : { s : scene n // scene_conforming s } => s.1)
      (fun s (f : Nat) => scene_boundary f s.1) := by
  intro s1 s2 f hne
  exact drsp1_distinct_scenes_distinct_boundaries f s1.1 s2.1 s1.2 s2.2 hne

/-- a fixed-geometry renderer reads every primitive stream out as one geometry. -/
def fixed_geometry {n : Nat} {geometry : Type} (g : geometry) : scene n → geometry := fun _ => g

/-- a conforming probe scene whose every word holds `w`. -/
def probe_scene (n : Nat) (w : UInt32) : scene n := fun _ => ⟨fun _ => w, 0, 0, 0, 0⟩

theorem probe_scene_conforming (n : Nat) (w : UInt32) : scene_conforming (probe_scene n w) := by
  intro _
  have hpos : (0 : Nat) < lattice_modulus := by decide
  exact ⟨hpos, hpos, hpos, hpos⟩

theorem probe_scenes_distinct (n : Nat) (hn : 0 < n) : probe_scene n 0 ≠ probe_scene n 1 := by
  intro h
  have h0 := congrFun h ⟨0, hn⟩
  simp only [probe_scene, primitive.mk.injEq] at h0
  exact absurd (congrFun h0.1 (0 : Fin 16)) (by decide)

/-- theorem d7: every fixed-geometry renderer identifies two distinct conforming scenes that the
    drsp1 boundary separates, for every stream length `n > 0` and every frame. -/
theorem drsp1_fixed_geometry_collapses_distinct_scenes {n : Nat} {geometry : Type}
    (g : geometry) (hn : 0 < n) (f : Nat) :
    ∃ s t : scene n, scene_conforming s ∧ scene_conforming t ∧ s ≠ t ∧
      fixed_geometry g s = fixed_geometry g t ∧ scene_boundary f s ≠ scene_boundary f t :=
  ⟨probe_scene n 0, probe_scene n 1, probe_scene_conforming n 0, probe_scene_conforming n 1,
    probe_scenes_distinct n hn, rfl,
    drsp1_distinct_scenes_distinct_boundaries f _ _ (probe_scene_conforming n 0)
      (probe_scene_conforming n 1) (probe_scenes_distinct n hn)⟩

/-- a renderer that draws its boundary state from host state alone, ignoring the scene, breaks
    the observational faithfulness contract of `reverse_uno` for every stream length `n > 0`. -/
theorem drsp1_fixed_geometry_violates_faithfulness {n : Nat}
    (host_render : Nat → scene n) (hn : 0 < n) :
    ¬ observational_faithful (fun s : scene n => s) (fun _ (f : Nat) => host_render f) :=
  host_only_renderer_violates_faithfulness (fun s : scene n => s) host_render
    (probe_scene n 0) (probe_scene n 1) 0 (probe_scenes_distinct n hn)

/-! ## 3. bounded resident cavity and sealed admission -/

/-- bytes of the stream header, of one primitive record and of the imp-9 scene seal. -/
def header_bytes : Nat := 80
def primitive_bytes : Nat := 80
def seal_bytes : Nat := 224

/-- resident bytes of an `n`-primitive pack: header, stream and seal. the frame index is absent
    from this count. -/
def resident_bytes (n : Nat) : Nat := header_bytes + primitive_bytes * n + seal_bytes

/-- theorem d8: bounded resident cavity. after any number `k` of frames each of the `2 n` resident
    lattice words of an `n`-primitive stream lies below `m`, hence below `2^31`. -/
theorem drsp1_resident_cavity_bounded {n : Nat} (k : Nat) (inc st : stream_state n)
    (h : stream_valid st) (i : Fin n) :
    (iterate (stream_fwd inc) k st i).1 < lattice_modulus ∧
    (iterate (stream_fwd inc) k st i).2 < lattice_modulus ∧
    (iterate (stream_fwd inc) k st i).1 < 2 ^ 31 ∧
    (iterate (stream_fwd inc) k st i).2 < 2 ^ 31 := by
  have hv := stream_iterate_valid k inc st h i
  have hm := lattice_modulus_fits_u32
  exact ⟨hv.1, hv.2, Nat.lt_trans hv.1 hm, Nat.lt_trans hv.2 hm⟩

/-- the cavity holds zero exterior history bytes after any number of frames. -/
theorem drsp1_cavity_zero_exterior_history (dp dl k : Nat) (s : unified_cavity)
    (h : cavity_confined s) :
    (iterate (drsp1_frame_transition dp dl).fwd k s).exterior_history_bytes = 0 :=
  (drsp1_cavity_tick_confined dp dl k s h).1.2.2

/-- outcome of the imp-9 scene-seal check. -/
inductive seal_status where
  | verified
  | altered
  | nonconforming_peer
  | state_mismatch
  deriving DecidableEq, Repr

/-- the seal check both engines run before any gpu work. an absent seal is a `state_mismatch`, a
    seal of any length other than 224 bytes is a `nonconforming_peer`, and a 224-byte seal is
    `verified` exactly when it equals the seal recomputed from the payload. -/
def seal_check (pack_seal : Array UInt8 → Array UInt8) (stored : Option (Array UInt8))
    (payload : Array UInt8) : seal_status :=
  match stored with
  | none => .state_mismatch
  | some s =>
    if s.size ≠ seal_bytes then .nonconforming_peer
    else if s = pack_seal payload then .verified
    else .altered

/-- fail-closed gate: a payload reaches the gpu only under a verified seal. -/
def seal_gate (pack_seal : Array UInt8 → Array UInt8) (stored : Option (Array UInt8))
    (payload : Array UInt8) : Option (Array UInt8) :=
  if seal_check pack_seal stored payload = .verified then some payload else none

/-- the check returns `verified` exactly for a 224-byte seal equal to the recomputed seal. -/
theorem seal_check_verified_iff (pack_seal : Array UInt8 → Array UInt8)
    (s payload : Array UInt8) :
    seal_check pack_seal (some s) payload = .verified ↔
      s.size = seal_bytes ∧ s = pack_seal payload := by
  show (if s.size ≠ seal_bytes then seal_status.nonconforming_peer
      else if s = pack_seal payload then seal_status.verified
      else seal_status.altered) = seal_status.verified ↔ _
  split
  · next hne => exact ⟨fun h => (by cases h), fun h => absurd h.1 hne⟩
  · next hsz =>
    split
    · next heq => exact ⟨fun _ => ⟨Decidable.of_not_not hsz, heq⟩, fun _ => rfl⟩
    · next hneq => exact ⟨fun h => (by cases h), fun h => absurd h.2 hneq⟩

/-- the gate opens exactly for the 224-byte seal recomputed from the payload. -/
theorem seal_gate_opens_iff (pack_seal : Array UInt8 → Array UInt8)
    (stored : Option (Array UInt8)) (payload : Array UInt8) :
    seal_gate pack_seal stored payload = some payload ↔
      ∃ s, stored = some s ∧ s.size = seal_bytes ∧ s = pack_seal payload := by
  unfold seal_gate
  split
  · next hv =>
    cases stored with
    | none => cases hv
    | some s =>
      exact ⟨fun _ => ⟨s, rfl, (seal_check_verified_iff pack_seal s payload).1 hv⟩, fun _ => rfl⟩
  · next hnv =>
    constructor
    · intro h
      cases h
    · rintro ⟨s, rfl, hs⟩
      exact absurd ((seal_check_verified_iff pack_seal s payload).2 hs) hnv

/-- an absent seal closes the gate. -/
theorem drsp1_seal_absent_fails_closed (pack_seal : Array UInt8 → Array UInt8)
    (payload : Array UInt8) : seal_gate pack_seal none payload = none := rfl

/-- a seal of any length other than 224 bytes closes the gate. -/
theorem drsp1_seal_length_fails_closed (pack_seal : Array UInt8 → Array UInt8)
    (s payload : Array UInt8) (h : s.size ≠ seal_bytes) :
    seal_gate pack_seal (some s) payload = none := by
  unfold seal_gate
  split
  · next hv => exact absurd ((seal_check_verified_iff pack_seal s payload).1 hv).1 h
  · rfl

/-- theorem d9: every seal other than the recomputed one closes the gate. -/
theorem drsp1_seal_alteration_fails_closed (pack_seal : Array UInt8 → Array UInt8)
    (s payload : Array UInt8) (h : s ≠ pack_seal payload) :
    seal_gate pack_seal (some s) payload = none := by
  unfold seal_gate
  split
  · next hv => exact absurd ((seal_check_verified_iff pack_seal s payload).1 hv).2 h
  · rfl

/-- replacing any one byte of the true seal by any other value closes the gate: all 1,792
    single-bit flips of the 224 bytes and every multi-bit change of one byte. -/
theorem drsp1_seal_byte_flip_fails_closed (pack_seal : Array UInt8 → Array UInt8)
    (payload : Array UInt8) (i : Nat) (hi : i < (pack_seal payload).size) (v : UInt8)
    (hv : v ≠ (pack_seal payload)[i]) :
    seal_gate pack_seal (some ((pack_seal payload).set i v hi)) payload = none := by
  apply drsp1_seal_alteration_fails_closed
  intro heq
  have hget := congrArg (fun a : Array UInt8 => a[i]?) heq
  simp [hi] at hget
  exact hv hget

/-- under a collision-free seal function, the seal of one payload closes the gate for every
    other payload. -/
theorem drsp1_payload_alteration_fails_closed (pack_seal : Array UInt8 → Array UInt8)
    (h_inj : ∀ a b, pack_seal a = pack_seal b → a = b) (x y : Array UInt8) (hxy : x ≠ y) :
    seal_gate pack_seal (some (pack_seal x)) y = none :=
  drsp1_seal_alteration_fails_closed pack_seal (pack_seal x) y (fun h => hxy (h_inj x y h))

/-- theorem d10: strip ablation of the seal. with the seal mounted every payload passes the gate
    unchanged, and with the seal stripped every payload is refused. -/
theorem drsp1_seal_strip_ablation_sound (pack_seal : Array UInt8 → Array UInt8)
    (h_size : ∀ x, (pack_seal x).size = seal_bytes) :
    strip_ablation_sound (fun x : Array UInt8 => x)
      (fun mounted x => seal_gate pack_seal (if mounted then some (pack_seal x) else none) x) := by
  constructor
  · intro x
    show seal_gate pack_seal (some (pack_seal x)) x = some x
    unfold seal_gate
    split
    · rfl
    · next hnv =>
      exact absurd ((seal_check_verified_iff pack_seal (pack_seal x) x).2 ⟨h_size x, rfl⟩) hnv
  · intro x
    rfl

#print axioms lattice_modulus_factored
#print axioms lattice_modulus_fits_u32
#print axioms gpu_addmod_exact
#print axioms frame_composition_word
#print axioms frame_index_reduction
#print axioms gpu_mulmod_loop_exact
#print axioms drsp1_gpu_mulmod_exact
#print axioms drsp1_gpu_frame_jump_exact
#print axioms drsp1_lattice_step_reversible
#print axioms drsp1_frame_composition
#print axioms drsp1_stream_uncompute_exact
#print axioms drsp1_stream_period_closure
#print axioms drsp1_cavity_frame_observes_lattice_step
#print axioms drsp1_cavity_tick_confined
#print axioms drsp1_stream_cavity_reversible
#print axioms kind_of_fin_to_fin
#print axioms kind_to_fin_of_fin
#print axioms primitive_boundary_matches_stepping
#print axioms drsp1_boundary_injective
#print axioms drsp1_distinct_scenes_distinct_boundaries
#print axioms drsp1_pack_boundary_injective
#print axioms drsp1_boundary_observationally_faithful
#print axioms drsp1_fixed_geometry_collapses_distinct_scenes
#print axioms drsp1_fixed_geometry_violates_faithfulness
#print axioms drsp1_resident_cavity_bounded
#print axioms drsp1_cavity_zero_exterior_history
#print axioms seal_check_verified_iff
#print axioms seal_gate_opens_iff
#print axioms drsp1_seal_absent_fails_closed
#print axioms drsp1_seal_length_fails_closed
#print axioms drsp1_seal_alteration_fails_closed
#print axioms drsp1_seal_byte_flip_fails_closed
#print axioms drsp1_payload_alteration_fails_closed
#print axioms drsp1_seal_strip_ablation_sound

end leanonme.drsp1_spec
