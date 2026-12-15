fn main() {
    println!("cargo:rerun-if-env-changed=VESPERFORGE_PORTABLE_RELEASE");
    if std::env::var_os("VESPERFORGE_PORTABLE_RELEASE").is_none_or(|value| value != "1") {
        let lib = std::env::var("DEP_VESPERFORGE_NATIVE_MLX_LIB").expect("engine MLX library directory");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../lib");
}
