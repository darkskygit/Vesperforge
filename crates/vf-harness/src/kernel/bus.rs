use std::path::{Path, PathBuf};
use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex};

use tokio::sync::broadcast;
use vf_harness_proto::{events::Envelope, team::TeamMemberActivityUpdate, tree::SessionAddr};

use super::lock;

#[derive(Clone)]
pub(super) enum BusEvent {
    PluginView(Arc<vf_harness_proto::events::PluginViewPatch>),
    Envelope {
        envelope: Envelope,
        step_base_seq: Option<u64>,
    },
    Draft {
        addr: SessionAddr,
        run_id: i64,
        step_base_seq: u64,
    },
}

#[derive(Clone)]
pub(super) enum TeamSignal {
    JournalCommitted,
    Pulse(TeamMemberActivityUpdate),
}

#[derive(Default)]
pub(super) struct ShardedBus {
    pub sessions: Shards<String, BusEvent, 512>,
    pub teams: Shards<i64, TeamSignal, 256>,
}

pub(super) struct Shards<K, T, const N: usize>(Arc<Mutex<HashMap<K, (PathBuf, broadcast::WeakSender<T>)>>>);

impl<K, T, const N: usize> Default for Shards<K, T, N> {
    fn default() -> Self {
        Self(Arc::default())
    }
}

impl<K: Clone + Eq + Hash, T: Clone, const N: usize> Shards<K, T, N> {
    pub(super) fn subscribe(&self, key: K, workspace: PathBuf) -> Subscription<K, T> {
        let mut shards = lock(&self.0);
        let sender = shards
            .get(&key)
            .and_then(|(_, sender)| sender.upgrade())
            .unwrap_or_else(|| broadcast::channel(N).0);
        let receiver = sender.subscribe();
        shards.insert(key.clone(), (workspace, sender.downgrade()));
        Subscription {
            shards: self.0.clone(),
            key,
            sender,
            receiver: Some(receiver),
        }
    }

    pub(super) fn send<Q: ?Sized + Eq + Hash>(&self, key: &Q, event: impl FnOnce() -> T)
    where
        K: Borrow<Q>,
    {
        let sender = lock(&self.0)
            .get(key)
            .and_then(|(_, sender)| sender.upgrade());
        if let Some(sender) = sender {
            let _ = sender.send(event());
        }
    }
}

impl ShardedBus {
    pub(super) fn has_plugin_subscribers(&self, workspace: Option<&Path>) -> bool {
        lock(&self.sessions.0).values().any(|(root, _)| workspace.is_none_or(|path| root == path))
    }

    pub(super) fn plugin_view(&self, workspace: &Path, patch: vf_harness_proto::events::PluginViewPatch) {
        self.send_plugin_view(Some(workspace), patch);
    }

    pub(super) fn plugin_view_global(&self, patch: vf_harness_proto::events::PluginViewPatch) {
        self.send_plugin_view(None, patch);
    }

    fn send_plugin_view(&self, workspace: Option<&Path>, patch: vf_harness_proto::events::PluginViewPatch) {
        let event = BusEvent::PluginView(Arc::new(patch));
        for (_, sender) in lock(&self.sessions.0).values().filter(|(root, _)| workspace.is_none_or(|path| root == path)) {
            if let Some(sender) = sender.upgrade() { let _ = sender.send(event.clone()); }
        }
    }
}

pub(super) struct Subscription<K: Eq + Hash, T: Clone> {
    shards: Arc<Mutex<HashMap<K, (PathBuf, broadcast::WeakSender<T>)>>>,
    key: K,
    sender: broadcast::Sender<T>,
    receiver: Option<broadcast::Receiver<T>>,
}

impl<K: Eq + Hash, T: Clone> Subscription<K, T> {
    pub(super) async fn recv(&mut self) -> Result<T, broadcast::error::RecvError> {
        self.receiver
            .as_mut()
            .expect("active subscription")
            .recv()
            .await
    }
}

impl<K: Eq + Hash, T: Clone> Drop for Subscription<K, T> {
    fn drop(&mut self) {
        let mut shards = lock(&self.shards);
        drop(self.receiver.take());
        if self.sender.receiver_count() == 0 {
            shards.remove(&self.key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_burst_cannot_lag_another_shard_and_disconnect_reclaims_the_key() {
        let bus = Shards::<String, usize, 512>::default();
        let mut busy = bus.subscribe("busy".into(), PathBuf::new());
        let mut quiet = bus.subscribe("quiet".into(), PathBuf::new());
        for index in 0..768 {
            bus.send("busy", || index);
        }
        bus.send("quiet", || 1);
        assert_eq!(quiet.receiver.as_mut().unwrap().try_recv().unwrap(), 1);
        assert!(matches!(
            busy.receiver.as_mut().unwrap().try_recv(),
            Err(broadcast::error::TryRecvError::Lagged(_))
        ));
        drop(busy);
        bus.send("busy", || panic!("no observer to construct an event for"));
        assert_eq!(lock(&bus.0).len(), 1);
        drop(quiet);
        assert!(lock(&bus.0).is_empty());
    }
}
