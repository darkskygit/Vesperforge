use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn main() {
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
    println!("cargo:rerun-if-env-changed=VESPERFORGE_PORTABLE_RELEASE");
    println!("cargo:rerun-if-env-changed=HOME");
    // Portable archives find their bundled MLX in `../lib` next to `bin/`.
    let portable = env::var_os("VESPERFORGE_PORTABLE_RELEASE").is_some_and(|value| value == "1");
    if !portable
        && let Some(root) = env::var_os("MLX_ROOT")
            .map(PathBuf::from)
            .or_else(installed_mlx)
        && let Ok(path) = root.join("lib").canonicalize()
    {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", path.display());
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../lib");
}

fn usable(path: &Path) -> bool {
    path.join("include/mlx/mlx.h").is_file() && path.join("lib/libmlx.dylib").is_file()
}

// Match the search order in the engine build script so both binaries use the same MLX.
fn installed_mlx() -> Option<PathBuf> {
    const BUNDLE: &str = "oMLX.app/Contents/Resources/Python/framework-mlx-base/lib";
    let home = env::var_os("HOME").map(PathBuf::from);
    let apps = [
        home.as_ref()
            .map(|home| home.join("Source/oMLX").join(BUNDLE)),
        Some(PathBuf::from("/Applications").join(BUNDLE)),
        home.map(|home| home.join("Applications").join(BUNDLE)),
    ];
    apps.into_iter().flatten().find_map(|lib| {
        let mut pythons: Vec<_> = fs::read_dir(lib).ok()?.filter_map(Result::ok).collect();
        pythons.sort_by_key(|entry| entry.file_name());
        pythons
            .into_iter()
            .map(|entry| entry.path().join("site-packages/mlx"))
            .find(|path| usable(path))
    })
}
