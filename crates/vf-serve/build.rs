fn main() {
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
    if let Some(root) = std::env::var_os("MLX_ROOT") {
        let lib = std::path::PathBuf::from(root).join("lib");
        if let Ok(path) = lib.canonicalize() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", path.display());
        }
    }
}
