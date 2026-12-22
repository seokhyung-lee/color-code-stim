use sha2::{Digest, Sha256};
use std::{env, fs, path::Path, process::Command};

const SHA256: &str = "89f7fba9b4a3d75b90144046bb094648b31613f9a24bb2cf75c1f17207ac9c55";

pub fn build() {
    let dir = Path::new("native/matching");
    for name in ["solver.tar.gz", "solver.cc", "stim.h", "bridge.cc"] {
        println!("cargo:rerun-if-changed={}", dir.join(name).display());
    }

    let archive = dir.join("solver.tar.gz");
    let bytes = fs::read(&archive).expect("missing vendored PyMatching and Stim sources");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        SHA256,
        "unexpected solver archive"
    );
    let src = Path::new(&env::var_os("OUT_DIR").unwrap()).join("matching");
    fs::create_dir_all(&src).unwrap();
    let status = Command::new("tar")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(&src)
        .status()
        .expect("tar is required to extract PyMatching and Stim sources");
    assert!(status.success(), "failed to unpack solver sources");

    cc::Build::new()
        .cpp(true)
        .extra_warnings(false)
        .std("c++20")
        .flag_if_supported("-fno-strict-aliasing")
        .flag_if_supported("-fvisibility=hidden")
        .flag_if_supported("/EHsc")
        .include(dir)
        .include(&src)
        .file(dir.join("solver.cc"))
        .file(src.join("pymatching/sparse_blossom/search/search_graph.cc"))
        .file(dir.join("bridge.cc"))
        .compile("color_code_matching");
}
