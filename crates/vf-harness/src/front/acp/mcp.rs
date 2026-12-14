use serde_json::{Value, json};
use tokio::{sync::watch, time::Duration};
use vf_harness_proto::ext::RpcError;

use super::{
    protocol::invalid,
    transport::{INVALID_PARAMS, SERVER_ERROR, rpc_error},
};
use crate::{
    builtin::mcp::{DiscoveryError, discover_session},
    ext::Contribution,
};

pub(super) async fn discover(
    raw: Vec<Value>,
    owner: watch::Receiver<()>,
    mut input_closed: watch::Receiver<()>,
) -> Result<Vec<Contribution>, RpcError> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    tokio::select! {
        biased;
        _ = input_closed.changed() => Err(rpc_error(SERVER_ERROR, "the client disconnected", None)),
        result = tokio::time::timeout(Duration::from_secs(60), discover_session(raw, owner)) => {
            match result {
                Ok(Ok(tools)) => Ok(tools),
                Ok(Err(DiscoveryError::Invalid(reason))) => Err(invalid(reason)),
                Ok(Err(DiscoveryError::Unsupported(transport))) => Err(rpc_error(
                    INVALID_PARAMS, format!("unsupported MCP transport type {transport}"),
                    Some(json!({ "transport": transport, "reason": "unsupported" })),
                )),
                Ok(Err(DiscoveryError::Failed(reason))) => Err(rpc_error(SERVER_ERROR, reason, None)),
                Err(_) => Err(rpc_error(SERVER_ERROR, "MCP discovery timed out", None)),
            }
        }
    }
}
