// Called by the crate's build script from the repository root.
pub fn build() {
    println!("cargo:rerun-if-changed=native/bp");
    let mut build = cc::Build::new();
    build.cpp(true).std("c++17");
    if build.get_compiler().is_like_msvc() {
        build.flag("/EHsc").include("native/bp/ldpc");
    } else {
        // Keep warnings enabled in the bridge while treating upstream as external.
        build
            .flag("-isystemnative/bp/ldpc")
            .flag_if_supported("-fvisibility=hidden");
    }
    build.file("native/bp/bridge.cpp").compile("color_code_bp");
}
