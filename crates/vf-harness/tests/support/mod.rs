//! Helpers shared by the integration tests.

#![allow(dead_code)]

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use serde::Serialize;
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};

/// Writes an executable file through a child process. A file that the test process itself opens
/// for writing stays open in every child that another test thread forks before it execs, and
/// running the file meanwhile fails with `ETXTBSY`. The handle of the child never reaches such a
/// fork.
pub fn write_executable(path: &Path, text: &str, mode: u32) {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "cat > \"$1\" && chmod \"$2\" \"$1\"", "sh"])
        .arg(path)
        .arg(format!("{mode:o}"))
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(text.as_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success(), "write {}", path.display());
}

pub async fn post_json(
    client: &reqwest::Client,
    url: impl reqwest::IntoUrl,
    body: impl Serialize,
) -> reqwest::Response {
    client
        .post(url)
        .header("content-type", "application/json")
        .body(serde_json::to_string(&body).unwrap())
        .send()
        .await
        .unwrap()
}

enum IdleBehavior {
    Pending,
    EmptyTurn,
    Panic(&'static str),
}

pub struct IdleModel {
    family: &'static str,
    behavior: IdleBehavior,
}

impl IdleModel {
    pub fn pending() -> Self {
        Self { family: "idle", behavior: IdleBehavior::Pending }
    }

    pub fn ok() -> Self {
        Self { family: "idle", behavior: IdleBehavior::EmptyTurn }
    }

    pub fn unused(message: &'static str) -> Self {
        Self { family: "test", behavior: IdleBehavior::Panic(message) }
    }

    pub fn with_family(mut self, family: &'static str) -> Self {
        self.family = family;
        self
    }
}

impl Model for IdleModel {
    fn family(&self) -> &str {
        self.family
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        match self.behavior {
            IdleBehavior::Pending => Box::pin(std::future::pending()),
            IdleBehavior::EmptyTurn => Box::pin(async { Ok(ModelTurn::default()) }),
            IdleBehavior::Panic(message) => panic!("{message}"),
        }
    }
}
