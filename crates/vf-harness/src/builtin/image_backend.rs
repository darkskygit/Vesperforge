use reqwest::{Client, Method, Response, Url};
use serde_json::Value;

use crate::ext::BoxFuture;
use crate::kernel::{
    Secret,
    jobs::{BackendError, BackendImage, BackendJob, ImageAction, ImageBackend},
};
use vf_harness_proto::jobs::{IMAGE_JOBS_PATH, MAX_IMAGE_RESULT_BYTES};

pub(super) struct LocalImageBackend<'a> {
    root: Url,
    key: &'a Secret,
}

impl<'a> LocalImageBackend<'a> {
    pub(super) fn new(base_url: &str, key: &'a Secret) -> Option<Self> {
        let mut root = Url::parse(base_url).ok()?;
        if !matches!(root.scheme(), "http" | "https") || root.host().is_none() {
            return None;
        }
        root.set_path("/");
        root.set_query(None);
        root.set_fragment(None);
        root.set_username("").ok()?;
        root.set_password(None).ok()?;
        Some(Self { root, key })
    }

    async fn send(&self, method: Method, path: &str, id: Option<&str>, body: Option<&Value>) -> Result<Response, BackendError> {
        self.send_query(method, path, id, body, None).await
    }

    async fn send_query(&self, method: Method, path: &str, id: Option<&str>, body: Option<&Value>, model: Option<&str>)
        -> Result<Response, BackendError>
    {
        static CLIENT: std::sync::OnceLock<Result<Client, reqwest::Error>> = std::sync::OnceLock::new();
        let client = CLIENT
            .get_or_init(|| {
                Client::builder()
                    .no_proxy()
                    .redirect(reqwest::redirect::Policy::none())
                    .timeout(std::time::Duration::from_secs(10))
                    .build()
            })
            .as_ref()
            .map_err(|_| BackendError::Failed("image client unavailable".into()))?;
        let mut url = self.root.clone();
        url.set_path(path);
        if let Some(id) = id {
            url.path_segments_mut().expect("HTTP URL").push(id);
        }
        let mut request = client.request(method, url);
        if let Some(model) = model { request = request.query(&[("model", model)]); }
        if !self.key.expose().is_empty() {
            request = request.bearer_auth(self.key.expose());
        }
        if let Some(body) = body {
            request = request.header("content-type", "application/json").body(body.to_string());
        }
        let response = request.send().await.map_err(|_| BackendError::Retry)?;
        match response.status() {
            status if status.is_success() => Ok(response),
            status if status.is_server_error() => Err(BackendError::Retry),
            status => {
                let reason = if status.is_client_error() {
                    let body: Value = serde_json::from_slice(&bytes(response, 16 * 1024).await?).unwrap_or_default();
                    let error = &body["error"];
                    error["message"].as_str().map(|message| match error["code"].as_str() {
                        Some(code) => format!("{message} ({code})"),
                        None => message.to_owned(),
                    })
                } else {
                    None
                };
                Err(BackendError::Failed(reason.unwrap_or_else(|| format!("image service returned {status}"))))
            }
        }
    }
}

async fn bytes(mut response: Response, max: usize) -> Result<Vec<u8>, BackendError> {
    let mut data = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| BackendError::Retry)? {
        if data.len().saturating_add(chunk.len()) > max {
            return Err(BackendError::Failed("image service response exceeds its size limit".into()));
        }
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

#[derive(serde::Deserialize)]
struct Catalog {
    data: Vec<Value>,
    /// A service that predates the field lists every adapter it has.
    #[serde(default = "listed_in_full")]
    complete: bool,
}

fn listed_in_full() -> bool { true }

async fn catalog(response: Response) -> Result<Catalog, BackendError> {
    serde_json::from_slice(&bytes(response, 2 * 1024 * 1024).await?)
        .map_err(|_| BackendError::Failed("invalid image catalog response".into()))
}

impl ImageBackend for LocalImageBackend<'_> {
    fn endpoint(&self) -> &str {
        self.root.as_str()
    }

    fn job<'a>(&'a self, action: ImageAction<'a>) -> BoxFuture<'a, Result<BackendJob, BackendError>> {
        Box::pin(async move {
            let response = match action {
                ImageAction::Submit(request) => self.send(Method::POST, IMAGE_JOBS_PATH, None, Some(request)).await?,
                ImageAction::Check(id) => self.send(Method::GET, IMAGE_JOBS_PATH, Some(id), None).await?,
                ImageAction::Cancel(id) => self.send(Method::DELETE, IMAGE_JOBS_PATH, Some(id), None).await?,
            };
            // The body can escape or indent a result that fits its limit.
            serde_json::from_slice(&bytes(response, 4 * MAX_IMAGE_RESULT_BYTES).await?)
                .map_err(|_| BackendError::Failed("invalid image job response".into()))
        })
    }

    fn models(&self) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            let response = self.send(Method::GET, "/v1/models", None, None).await?;
            let mut data = catalog(response).await?.data;
            data.retain(|model| matches!(model["kind"].as_str(), Some("image" | "upscale")));
            Ok(Value::Array(data))
        })
    }

    /// Returns `{"data", "complete"}`. `complete` is false when the service could not read every adapter.
    fn loras<'a>(&'a self, model: Option<&'a str>) -> BoxFuture<'a, Result<Value, BackendError>> {
        Box::pin(async move {
            let response = self.send_query(Method::GET, "/vf/v1/loras", None, None, model).await?;
            let Catalog { data, complete } = catalog(response).await?;
            Ok(serde_json::json!({"data": data, "complete": complete}))
        })
    }

    fn plan<'a>(&'a self, request: &'a Value) -> BoxFuture<'a, Result<Value, BackendError>> {
        Box::pin(async move {
            let response = self.send(Method::POST, "/vf/v1/image-jobs/plan", None, Some(request)).await?;
            serde_json::from_slice(&bytes(response, 1024 * 1024).await?)
                .map_err(|_| BackendError::Failed("invalid image plan response".into()))
        })
    }

    fn asset<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<BackendImage, BackendError>> {
        Box::pin(async move {
            let response = self.send(Method::GET, "/vf/v1/assets", Some(id), None).await?;
            let mime = response
                .headers()
                .get("content-type")
                .and_then(|mime| mime.to_str().ok())
                .filter(|mime| mime.starts_with("image/"))
                .ok_or_else(|| BackendError::Failed("image asset has invalid media type".into()))?
                .to_owned();
            Ok(BackendImage { mime, bytes: bytes(response, 64 * 1024 * 1024).await? })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::Query, routing::{get, post}};
    use serde_json::json;

    #[tokio::test]
    async fn image_catalog_and_plan_use_the_image_service_without_chat_filtering() {
        let app = Router::new()
            .route("/v1/models", get(|| async { Json(json!({"data":[
                {"id":"chat","kind":"text"}, {"id":"image","kind":"image","image_capabilities":{"steps":21}},
                {"id":"upscale","kind":"upscale"}
            ]})) }))
            .route("/vf/v1/loras", get(|Query(query): Query<std::collections::BTreeMap<String, String>>| async move {
                Json(json!({"data":[{"model":query.get("model")}]}))
            }))
            .route("/vf/v1/image-jobs/plan", post(|Json(request): Json<Value>| async move {
                Json(json!({"observed":request}))
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let root = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let key = Secret::new("".into());
        let backend = LocalImageBackend::new(&root, &key).unwrap();
        let models = backend.models().await.unwrap();
        assert_eq!(models.as_array().unwrap().len(), 2);
        assert_eq!(models[0]["image_capabilities"]["steps"], 21);
        assert_eq!(models[1]["id"], "upscale");
        let loras = backend.loras(Some("fixture/a&b")).await.unwrap();
        assert_eq!((&loras["data"][0]["model"], &loras["complete"]), (&json!("fixture/a&b"), &json!(true)));
        assert_eq!(backend.plan(&json!({"prompt":"fixture"})).await.unwrap()["observed"]["prompt"], "fixture");
        server.abort();
        assert!(server.await.unwrap_err().is_cancelled());
    }

    #[tokio::test]
    async fn adapter_listing_keeps_the_service_completeness() {
        for (body, complete) in [
            (json!({"data":[{"name":"a.safetensors"}],"complete":false}), false),
            (json!({"data":[{"name":"a.safetensors"}],"complete":true}), true),
            (json!({"data":[{"name":"a.safetensors"}]}), true),
        ] {
            let reply = body.clone();
            let app = Router::new().route("/vf/v1/loras", get(move || async move { Json(reply) }));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let root = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let key = Secret::new("".into());
            let loras = LocalImageBackend::new(&root, &key).unwrap().loras(None).await.unwrap();
            assert_eq!(loras, json!({"data": body["data"], "complete": complete}), "{body}");
            server.abort();
            assert!(server.await.unwrap_err().is_cancelled());
        }
    }
}
