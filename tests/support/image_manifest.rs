use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        let root = std::env::temp_dir();
        loop {
            let id = NEXT_ID.fetch_add(1, Relaxed);
            let path = root.join(format!("vf-manifest-{tag}-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("failed to create temp dir: {err}"),
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn write_fake_safetensors(path: &Path, keys: &[&str]) {
    write_fake_safetensors_with_dtype(path, keys, "BF16");
}

pub fn create_anima_diffusers(root: &Path) {
    for dir in [
        "transformer",
        "text_encoder",
        "text_conditioner",
        "vae",
        "tokenizer",
        "t5_tokenizer",
    ] {
        fs::create_dir_all(root.join(dir)).unwrap();
    }
    fs::write(
        root.join("modular_model_index.json"),
        r#"{"_class_name":"AnimaModularPipeline"}"#,
    )
    .unwrap();
    fs::write(root.join("tokenizer/tokenizer.json"), "{}").unwrap();
    fs::write(root.join("t5_tokenizer/tokenizer.json"), "{}").unwrap();
}

#[cfg_attr(test, allow(dead_code))]
pub fn write_typed_safetensors(path: &Path, entries: &[(&str, &str, &[u64])]) {
    write_safetensors(path, entries.iter().copied(), 4);
}

fn write_safetensors<'a>(
    path: &Path,
    entries: impl Iterator<Item = (&'a str, &'a str, &'a [u64])>,
    payload_bytes: usize,
) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut json = String::from("{");
    for (idx, (key, dtype, shape)) in entries.enumerate() {
        if idx > 0 {
            json.push(',');
        }
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        json.push_str(&format!(
            "\"{key}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[0,{payload_bytes}]}}"
        ));
    }
    json.push('}');
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(json.as_bytes());
    bytes.extend_from_slice(&[0u8; 4][..payload_bytes]);
    fs::write(path, bytes).unwrap();
}

pub fn write_fake_safetensors_with_dtype(path: &Path, keys: &[&str], dtype: &str) {
    write_safetensors(path, keys.iter().map(|&key| (key, dtype, &[1u64][..])), 2);
}
