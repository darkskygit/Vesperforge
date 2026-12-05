use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
    println!("cargo:rerun-if-env-changed=VESPERFORGE_PORTABLE_RELEASE");
    // Release archives ship the bundled MLX in `../lib` next to `bin/`;
    // portable builds record only that relative path.
    let portable = env::var_os("VESPERFORGE_PORTABLE_RELEASE").is_some_and(|value| value == "1");
    if let Some(root) = env::var_os("MLX_ROOT").filter(|_| !portable) {
        if let Ok(path) = PathBuf::from(root).join("lib").canonicalize() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", path.display());
        }
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../lib");
}
