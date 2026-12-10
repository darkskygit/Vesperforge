use std::{
    io::{BufRead, BufReader},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    time::Duration,
};

use vesperforge::upscale::{Arch, pth, synthetic_checkpoint};

fn command(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_vesperforge-serve"));
    command
        .current_dir(dir)
        .env("VESPERFORGE_STATE_DIR", dir.join("state"))
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .env_remove("VF_QUICKSTART_MISSING_TOKEN");
    command
}

#[test]
fn startup_errors_report_usage_config_and_token_failures() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("invalid.toml"), "unknown = true").unwrap();
    for (args, status, message) in [
        (&["--model=x", "--config=x"][..], 2, "mutually exclusive"),
        (
            &["--model", "--host", "localhost"][..],
            2,
            "--model requires a value",
        ),
        (&["--config=missing.toml"][..], 1, "missing.toml"),
        (&["--config=invalid.toml"][..], 1, "invalid.toml"),
        (
            &["--model=x", "--bearer-token-env=VF_QUICKSTART_MISSING_TOKEN"][..],
            1,
            "VF_QUICKSTART_MISSING_TOKEN",
        ),
        (
            &["--model=x", "--api-key-env=VF_QUICKSTART_MISSING_TOKEN"][..],
            2,
            "Unknown option --api-key-env",
        ),
        (
            &["--model=x", "--context-store-dir=cache"][..],
            2,
            "Unknown option --context-store-dir",
        ),
        (
            &["-m=x", "--host", "0.0.0.0"][..],
            1,
            "non-loopback listener",
        ),
    ] {
        let output = command(dir.path()).args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(status), "{args:?}");
        let stderr = std::str::from_utf8(&output.stderr).unwrap();
        assert!(stderr.starts_with("vesperforge-serve: "), "{stderr}");
        assert!(stderr.contains(message), "{stderr}");
        assert!(!stderr.contains("Error: Custom"), "{stderr}");
    }
    assert!(!dir.path().join("state").exists());
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn models(command: &mut Command) -> serde_json::Value {
    let mut server = Server(command.stderr(Stdio::piped()).spawn().unwrap());
    let stderr = server.0.stderr.take().unwrap();
    let (tx, rx) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Some(address) = line.strip_prefix("Listening on ") {
                let _ = tx.send(Ok(address.to_owned()));
            } else {
                let _ = tx.send(Err(line));
            }
        }
    });
    let mut errors = Vec::new();
    let addr = loop {
        match rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(addr)) => break addr,
            Ok(Err(line)) => errors.push(line),
            Err(err) => panic!("server did not listen: {err}. Output: {errors:?}"),
        }
    };
    assert!(addr.starts_with("127.0.0.1:"), "{addr}");
    let catalog = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    drop(server);
    reader.join().unwrap();
    catalog
}

#[tokio::test]
async fn quickstart_detects_weights_and_creates_the_isolated_default_database() {
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic_checkpoint(
        Arch::Compact {
            convs: 2,
            features: 8,
            scale: 2,
        },
        7,
        pth::DType::F32,
    );
    std::fs::write(
        dir.path().join("mini.upscale.safetensors"),
        pth::write_safetensors(&weights, &Default::default()),
    )
    .unwrap();
    let catalog =
        models(command(dir.path()).args(["--model=mini.upscale.safetensors", "--port=0"])).await;
    assert_eq!(catalog["data"][0]["id"], "mini.upscale");
    assert_eq!(catalog["data"][0]["kind"], "upscale");
    assert!(dir.path().join("state/serve.sqlite").is_file());
    assert!(!dir.path().join("vesperforge.sqlite").exists());
}

#[tokio::test]
async fn toml_listen_overrides_preserve_the_relative_database_default() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("server.toml"), "listen = '0.0.0.0:8080'").unwrap();
    let catalog = models(command(dir.path()).args([
        "--config=server.toml",
        "--listen=0.0.0.0:8080",
        "--host=localhost",
        "--port=0",
    ]))
    .await;
    assert_eq!(catalog["data"], serde_json::json!([]));
    assert!(dir.path().join("vesperforge.sqlite").is_file());
    assert!(!dir.path().join("state").exists());
}
