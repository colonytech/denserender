//! drsp1 universal scene protocol: c11 kernel parity, three-way seal parity, fail-closed admission and gpu gates.

use denserender_wgpu::hwm1_oracle::{ss_seal_verify_224, VerifyStatus, DEFAULT_SCENE_SEAL_KEY};
use denserender_wgpu::state::{
    d1_addmod, d1_compose_host, d1_load, d1_mulmod, d1_phase_at, d1_seal_expected, d1_selftest, d1_step_host, d1_validate,
    scene_protocol, D1_M, D1_SEAL_DOMAIN, D1_STREAM_FILE,
};
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn build_pack(preset: &str, primitives: &str, tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("denserender_drsp1_test_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = Command::new("python3")
        .arg(repo_root().join("src").join("scene_builder.py"))
        .args(["build", "--protocol", "drsp1", "--preset", preset, "--primitives", primitives, "--frames", "8", "--out"])
        .arg(&dir)
        .output()
        .expect("run scene_builder.py");
    assert!(out.status.success(), "scene_builder failed: {}", String::from_utf8_lossy(&out.stderr));
    dir
}

fn canonical_payload(dir: &Path) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let consts = std::fs::read(dir.join("consts.json")).unwrap();
    let stream = std::fs::read(dir.join(D1_STREAM_FILE)).unwrap();
    let mut payload = Vec::with_capacity(consts.len() + stream.len() + 16);
    payload.extend_from_slice(&(consts.len() as u64).to_le_bytes());
    payload.extend_from_slice(&consts);
    payload.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    payload.extend_from_slice(&stream);
    (consts, stream, payload)
}

fn refusal(dir: &Path) -> String {
    match d1_load(dir.to_str().unwrap(), "landscape") {
        Ok(_) => "admitted".to_string(),
        Err((status, _)) => status,
    }
}

#[test]
fn test_drsp1_c11_kernel_selftest_and_lattice_maps() {
    let (failures, rep) = d1_selftest();
    assert_eq!(failures, 0, "c11 kernel self-test: {:?}", rep);
    assert!(rep.checks >= 30 && rep.negative_controls_refused >= 19);
    // the 32-bit maps against 64-bit arithmetic, over a deterministic sweep with the edge words
    let mut s = 0x243f_6a88_85a3_08d3u64;
    let mut next = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    for i in 0..50_000u32 {
        let (mut a, mut b, mut f) = ((next() % D1_M as u64) as u32, (next() % D1_M as u64) as u32, next() as u32);
        let frame = next() >> 1;
        if i < 8 {
            a = if i & 1 != 0 { D1_M - 1 } else { 0 };
            b = if i & 2 != 0 { D1_M - 1 } else { 0 };
            f = if i & 4 != 0 { u32::MAX } else { 0 };
        }
        assert_eq!(d1_addmod(a, b) as u64, (a as u64 + b as u64) % D1_M as u64);
        assert_eq!(d1_mulmod(f, b) as u64, (f as u64 * b as u64) % D1_M as u64);
        let direct = ((a as u64 + (frame % D1_M as u64) * b as u64) % D1_M as u64) as u32;
        assert_eq!(d1_phase_at(a, b, frame), direct);
        assert_eq!(d1_phase_at(a, b, frame + D1_M as u64), direct, "period closure");
    }
}

#[test]
fn test_drsp1_three_way_seal_parity_stepping_and_fail_closed_admission() {
    let dir = build_pack("harmonic-knot", "1500", "seal");
    assert_eq!(scene_protocol(dir.to_str().unwrap()), "drsp1");
    let pack = d1_load(dir.to_str().unwrap(), "landscape").expect("verified pack loads");
    assert_eq!(pack.prims.len(), 1500);
    let (consts, stream, payload) = canonical_payload(&dir);
    let seal = std::fs::read(dir.join("seal224.bin")).unwrap();
    // python builder == c11 kernel == rust oracle, byte for byte
    assert_eq!(seal.len(), 224);
    assert_eq!(d1_seal_expected(&consts, &stream).to_vec(), seal, "c11 kernel seal differs from the python seal");
    let oracle = ss_seal_verify_224(&seal, &payload, D1_SEAL_DOMAIN, 1, &DEFAULT_SCENE_SEAL_KEY);
    assert!(oracle.ok && oracle.status == VerifyStatus::Verified, "rust oracle: {:?}", oracle);
    // a legacy-domain check of the same bytes is refused: the two protocols never share a seal
    let cross = ss_seal_verify_224(&seal, &payload, 0x4452_5343, 1, &DEFAULT_SCENE_SEAL_KEY);
    assert!(!cross.ok);

    // stepping on the c11 kernel: f single steps equal the direct map, and the reverse steps uncompute them
    let init: Vec<u32> = pack.prims.iter().flat_map(|p| [p.p0, p.l0]).collect();
    let mut st = init.clone();
    for f in 1..=120u64 {
        d1_step_host(&mut st, &pack.prims, false);
        if f == 1 || f == 37 || f == 120 {
            assert_eq!(st, d1_compose_host(&pack.prims, f), "composition at frame {}", f);
        }
    }
    for _ in 0..120 {
        d1_step_host(&mut st, &pack.prims, true);
    }
    assert_eq!(st, init, "uncompute residual");

    // fail-closed admission: every altered, absent or malformed pack is refused with its own status
    let stream_path = dir.join(D1_STREAM_FILE);
    let seal_path = dir.join("seal224.bin");
    let mut altered = stream.clone();
    altered[80 + 12] ^= 0x01;
    std::fs::write(&stream_path, &altered).unwrap();
    assert_eq!(refusal(&dir), "altered");
    let mut bad_kind = stream.clone();
    bad_kind[80 + 60] = 3;
    std::fs::write(&stream_path, &bad_kind).unwrap();
    assert_eq!(refusal(&dir), "nonconforming_peer");
    assert!(d1_validate(&bad_kind).is_err());
    let mut bad_word = stream.clone();
    bad_word[80 + 64..80 + 68].copy_from_slice(&D1_M.to_le_bytes());
    assert!(d1_validate(&bad_word).unwrap_err().contains("lattice word"));
    std::fs::write(&stream_path, &stream).unwrap();
    assert_eq!(refusal(&dir), "admitted");
    for bit in [0usize, 777, 1791] {
        let mut s2 = seal.clone();
        s2[bit / 8] ^= 1u8 << (bit % 8);
        std::fs::write(&seal_path, &s2).unwrap();
        assert_eq!(refusal(&dir), "altered");
    }
    std::fs::write(&seal_path, &seal[..223]).unwrap();
    assert_eq!(refusal(&dir), "nonconforming_peer");
    std::fs::remove_file(&seal_path).unwrap();
    assert_eq!(refusal(&dir), "state_mismatch");
    let _ = std::fs::remove_dir_all(&dir);
}

fn json_field(text: &str, key: &str) -> String {
    let needle = format!("\"{}\": \"", key);
    let at = text.find(&needle).unwrap_or_else(|| panic!("{} missing in {}", key, text)) + needle.len();
    text[at..].split('"').next().unwrap().to_string()
}

#[test]
fn test_drsp1_gpu_gates_distinct_scenes_and_refusal_exit_code() {
    let engine = env!("CARGO_BIN_EXE_denserender_wgpu");
    let knot = build_pack("harmonic-knot", "2400", "gates_knot");
    let crystal = build_pack("lattice-crystal", "2400", "gates_crystal");
    let run = |dir: &Path, mode: &str| {
        let out = Command::new(engine).args([mode, "--state", dir.to_str().unwrap(), "--size", "320x180", "--png", "0"]).output().expect("run engine");
        (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let (rc_a, gates_a) = run(&knot, "gates");
    let (rc_b, gates_b) = run(&crystal, "gates");
    assert_eq!(rc_a, 0, "{}", gates_a);
    assert_eq!(rc_b, 0, "{}", gates_b);
    for g in [&gates_a, &gates_b] {
        assert_eq!(json_field(g, "status"), "verified");
        assert_eq!(json_field(g, "negative_control_flipped_bit"), "altered");
        assert!(g.contains("\"uncompute_residual_after_1800_reverse_steps\": 0"));
        assert!(g.contains("\"composition_mismatches_at_frames_1_37_450_899_900_1800\": 0"));
        assert!(g.contains("\"gpu_jump_mismatches_at_those_frames\": 0"));
    }
    // two scenes are two states and two pictures: the engine draws the stream it is given
    assert_ne!(json_field(&gates_a, "state_sha256_frame_0"), json_field(&gates_b, "state_sha256_frame_0"));
    let (rc_fa, frames_a) = run(&knot, "frames");
    let (rc_fb, frames_b) = run(&crystal, "frames");
    assert_eq!((rc_fa, rc_fb), (0, 0));
    assert_ne!(json_field(&frames_a, "pixels_sha256"), json_field(&frames_b, "pixels_sha256"));
    // one flipped stream bit: the engine refuses the pack before any gpu work, with exit code 3
    let stream_path = knot.join(D1_STREAM_FILE);
    let mut bytes = std::fs::read(&stream_path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x20;
    std::fs::write(&stream_path, &bytes).unwrap();
    let (rc_bad, out_bad) = run(&knot, "frames");
    assert_eq!(rc_bad, 3, "{}", out_bad);
    assert!(out_bad.contains("\"status\": \"altered\"") || out_bad.contains("nonconforming_peer"));
    let _ = std::fs::remove_dir_all(&knot);
    let _ = std::fs::remove_dir_all(&crystal);
}
