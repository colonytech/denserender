use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let r6_dir = manifest_dir.join("../../src/r6_kernels");

    let dft_src = r6_dir.join("c95_good_thomas_dft.c");
    let ent_src = r6_dir.join("c95_entropy_stratification.c");
    let hdr = r6_dir.join("r6_kernels.h");
    let d1_dir = manifest_dir.join("../../src/drsp1");
    let d1_src = d1_dir.join("drsp1_core.c");
    let d1_hdr = d1_dir.join("drsp1.h");

    println!("cargo:rerun-if-changed={}", dft_src.display());
    println!("cargo:rerun-if-changed={}", ent_src.display());
    println!("cargo:rerun-if-changed={}", hdr.display());
    println!("cargo:rerun-if-changed={}", d1_src.display());
    println!("cargo:rerun-if-changed={}", d1_hdr.display());

    let cc = env::var("CC").unwrap_or_else(|_| "clang".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());

    let dft_obj = out_dir.join("c95_good_thomas_dft.o");
    let ent_obj = out_dir.join("c95_entropy_stratification.o");
    let d1_obj = out_dir.join("drsp1_core.o");
    let lib_path = out_dir.join("libr6_kernels.a");

    for (src, obj) in [(&dft_src, &dft_obj), (&ent_src, &ent_obj), (&d1_src, &d1_obj)] {
        let status = Command::new(&cc)
            .args([
                "-O3",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-DDENSERENDER_R6_LIBRARY",
                "-DDENSERENDER_DRSP1_LIBRARY",
                "-I",
            ])
            .arg(&r6_dir)
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(obj)
            .status()
            .expect("failed to invoke c11 compiler for r6 kernels");
        assert!(status.success(), "c11 compile failed for {}", src.display());
    }

    let ar_status = Command::new(&ar)
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&dft_obj)
        .arg(&ent_obj)
        .arg(&d1_obj)
        .status()
        .expect("failed to invoke ar for libr6_kernels.a");
    assert!(ar_status.success(), "ar failed for libr6_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=r6_kernels");
    if cfg!(not(target_os = "macos")) && cfg!(not(target_os = "windows")) {
        println!("cargo:rustc-link-lib=m");
    }
}
