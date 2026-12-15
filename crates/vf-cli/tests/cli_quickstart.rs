use std::{
    io::{BufRead, BufReader},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    time::Duration,
};

use vesperforge::upscale::{Arch, pth, synthetic_checkpoint};

fn command(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_vesperforge"));
    command
        .arg("serve")
        .current_dir(dir)
        .env("VESPERFORGE_HOME", dir.join("home"))
        .env_remove("VESPERFORGE_STATE_DIR")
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
        assert!(stderr.starts_with("vesperforge serve: "), "{stderr}");
        assert!(stderr.contains(message), "{stderr}");
        assert!(!stderr.contains("Error: Custom"), "{stderr}");
    }
    assert!(!dir.path().join("home").exists());
    assert!(!dir.path().join("missing.toml").exists());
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
    assert!(dir.path().join("home/state/serve.sqlite").is_file());
    assert!(!dir.path().join("vesperforge.sqlite").exists());
    assert!(!dir.path().join("home/vesperforge.toml").exists());
}

#[tokio::test]
async fn toml_listen_overrides_and_relative_paths_follow_the_config_directory() {
    let dir = tempfile::tempdir().unwrap();
    let etc = dir.path().join("etc");
    let cwd = dir.path().join("cwd");
    std::fs::create_dir_all(&etc).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::write(etc.join("server.toml"), "listen = '0.0.0.0:8080'\ndatabase = 'serve.sqlite'").unwrap();
    let mut command = command(dir.path());
    command.current_dir(&cwd).args([
        "--config=../etc/server.toml",
        "--listen=0.0.0.0:8080",
        "--host=localhost",
        "--port=0",
    ]);
    let catalog = models(&mut command).await;
    assert_eq!(catalog["data"], serde_json::json!([]));
    assert!(etc.join("serve.sqlite").is_file());
    assert_eq!(std::fs::read_dir(&cwd).unwrap().count(), 0);
    assert!(!dir.path().join("home").exists());
}

#[tokio::test]
async fn config_and_database_flags_start_without_home() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("server.toml"), "").unwrap();
    let mut command = command(dir.path());
    command
        .env_remove("HOME")
        .env_remove("VESPERFORGE_HOME")
        .args(["--config=server.toml", "--database=db.sqlite", "--port=0"]);
    let catalog = models(&mut command).await;
    assert_eq!(catalog["data"], serde_json::json!([]));
    assert!(dir.path().join("db.sqlite").is_file());
    assert!(!dir.path().join("home").exists());
}

#[tokio::test]
async fn first_start_without_flags_creates_the_home_and_serves_no_models() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let catalog = models(command(dir.path()).arg("--port=0")).await;
    assert_eq!(catalog["data"], serde_json::json!([]));
    let home = dir.path().join("home");
    assert!(home.join("vesperforge.toml").is_file());
    for name in ["models", "workspace", "cache", "state"] {
        assert!(home.join(name).is_dir(), "{name}");
    }
    assert!(home.join("state/serve.sqlite").is_file());
    let mode = std::fs::metadata(home.join("state")).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
    assert!(!dir.path().join("vesperforge.sqlite").exists());

    // A second start reads the same file.
    let config = std::fs::read(home.join("vesperforge.toml")).unwrap();
    let catalog = models(command(dir.path()).arg("--port=0")).await;
    assert_eq!(catalog["data"], serde_json::json!([]));
    assert_eq!(std::fs::read(home.join("vesperforge.toml")).unwrap(), config);
}

#[test]
fn serve_version_flags_exit_without_configuration() {
    let dir = tempfile::tempdir().unwrap();
    for flag in ["-V", "--version"] {
        let output = command(dir.path()).arg(flag).output().unwrap();
        assert!(output.status.success());
        assert_eq!(
            output.stdout,
            concat!("vesperforge serve ", env!("CARGO_PKG_VERSION"), "\n").as_bytes()
        );
        assert!(!dir.path().join("home").exists());
    }
}
