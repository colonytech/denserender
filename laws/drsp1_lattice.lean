import glean.speak
open glean

/-! closed-world DRSP1 reversible lattice step and frame-jump law for denserender.
    written once and forward over Z / 1474560000 Z: drsp1_step matches drsp1_lattice_step(fwd),
    drsp1_step_back matches drsp1_lattice_step(rev), and drsp1_jump matches drsp1_lattice_compose. -/

world drsp1_lattice closed where
  registers
    phase[i < 64] : i64
    lum[i < 64]   : i64
    dp[i < 64]    : i64
    dl[i < 64]    : i64
    c[k]          : u64 lent
  fns
    drsp1_mul(f, d) = ((f % 1474560000) * d) % 1474560000

/-- exact reversible single-frame advance over n primitives (matching drsp1_lattice_step) -/
law drsp1_step(n) of drsp1_lattice {
  each i < n {
    borrow c[1] {
      c[0] ^= (phase[i] + dp[i] >= 1474560000) ? 1 : 0
      phase[i] += dp[i]
      when c[0] == 1 { phase[i] -= 1474560000 }
      c[0] ^= (phase[i] < dp[i]) ? 1 : 0
    }
    borrow c[1] {
      c[0] ^= (lum[i] + dl[i] >= 1474560000) ? 1 : 0
      lum[i] += dl[i]
      when c[0] == 1 { lum[i] -= 1474560000 }
      c[0] ^= (lum[i] < dl[i]) ? 1 : 0
    }
  }
}

/-- exact O(1) modular frame jump by `frames` (matching drsp1_lattice_compose) -/
law drsp1_jump(n, frames) of drsp1_lattice {
  each i < n {
    let jp = drsp1_mul(frames, dp[i])
    let jl = drsp1_mul(frames, dl[i])
    borrow c[1] {
      c[0] ^= (phase[i] + jp >= 1474560000) ? 1 : 0
      phase[i] += jp
      when c[0] == 1 { phase[i] -= 1474560000 }
      c[0] ^= (phase[i] < jp) ? 1 : 0
    }
    borrow c[1] {
      c[0] ^= (lum[i] + jl >= 1474560000) ? 1 : 0
      lum[i] += jl
      when c[0] == 1 { lum[i] -= 1474560000 }
      c[0] ^= (lum[i] < jl) ? 1 : 0
    }
  }
}

def main : IO Unit := speak "" drsp1_lattice [drsp1_step.c, drsp1_jump.c]
