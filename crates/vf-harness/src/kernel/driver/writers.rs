//! Shared workspace writes. One run at a time runs writable tool calls in a set of overlapping
//! workspace roots, across processes, and the calls of one batch write one at a time.
//!
//! A call takes the lease after approval and before it runs. The batch keeps the lease while its
//! writable calls follow one another, and lets it go whenever none of them runs and the next one in
//! call order is not already waiting to run. A call also lets it go before it waits for a person.
//! So a run never holds the lease while it waits for an approval, a sandbox exception, a subtask,
//! the model or the next batch. A lease covers only harness tools. Other processes and full access
//! commands can still write the same roots.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tokio::sync::watch;
use vf_harness_proto::tree::ExecClass;

use crate::kernel::{KernelError, SessionKernel, layout, lock};

/// Whether a call of `class` takes the writer lease. Only built-in reads stay out. A shell command
/// counts as a write because the harness does not guess what it does.
pub(in crate::kernel) fn writes(class: ExecClass) -> bool {
    class != ExecClass::Read
}

/// OS locks that keep every overlapping root out. The root itself is locked exclusively and each
/// ancestor shared, so a nested root and an enclosing root always meet on one lock file while
/// siblings do not. Every holder takes its locks from the top down, so no two holders wait on
/// each other.
pub(in crate::kernel) struct WriterLease {
    locks: Vec<File>,
}

impl Drop for WriterLease {
    /// Releases the root before its ancestors, so an enclosing root never gets in while this one
    /// is still held. Each lock is released explicitly, since a child forked meanwhile holds a
    /// copy of the open file until it execs.
    fn drop(&mut self) {
        while let Some(file) = self.locks.pop() {
            let _ = file.unlock();
        }
    }
}

impl SessionKernel {
    /// Waits until no other run holds a lease on `workspace`, an enclosing root or a nested root.
    pub(in crate::kernel) async fn writer_lease(
        &self,
        workspace: &Path,
    ) -> Result<WriterLease, KernelError> {
        let chain = self.lease_chain(workspace)?;
        let mut lease = WriterLease {
            locks: Vec::with_capacity(chain.len()),
        };
        for (path, shared) in chain {
            lease.locks.push(lock::wait_for_lock(path, shared).await?);
        }
        Ok(lease)
    }

    /// The lock files of a lease on `workspace`, from the top down, and whether each is shared.
    fn lease_chain(&self, workspace: &Path) -> Result<Vec<(PathBuf, bool)>, KernelError> {
        let root = layout::normalized_workspace(workspace)?;
        let dir = self.inner.file_locks_dir.with_file_name("writer-locks");
        let mut chain: Vec<&Path> = root.ancestors().collect();
        chain.reverse();
        let last = chain.len() - 1;
        Ok(chain
            .iter()
            .enumerate()
            .map(|(depth, path)| {
                let key = assetpack::Hash32::sha3_256(path.as_os_str().as_encoded_bytes()).to_hex();
                (dir.join(format!("{key}.lock")), depth < last)
            })
            .collect())
    }

    /// Takes the lease on `workspace` only when no other run holds an overlapping one now.
    pub(in crate::kernel) fn try_writer_lease(
        &self,
        workspace: &Path,
    ) -> Result<Option<WriterLease>, KernelError> {
        let chain = self.lease_chain(workspace)?;
        let mut lease = WriterLease {
            locks: Vec::with_capacity(chain.len()),
        };
        for (path, shared) in chain {
            match lock::try_lock_file(&path, shared)? {
                Some(file) => lease.locks.push(file),
                None => return Ok(None),
            }
        }
        Ok(Some(lease))
    }
}

struct BatchState {
    /// Calls that have written or will not write.
    passed: Vec<bool>,
    /// Approved calls that wait for their turn.
    ready: Vec<bool>,
    /// The call that is writing now.
    active: Option<usize>,
    lease: Option<WriterLease>,
}

impl BatchState {
    /// Drops the lease unless a call writes now or the next call in order already waits.
    fn settle(&mut self) {
        let next = self.passed.iter().position(|done| !done);
        if self.active.is_none() && next.is_none_or(|next| !self.ready[next]) {
            self.lease = None;
        }
    }
}

/// The calls of one tool batch. Writable calls run in call order and share the lease of the run.
pub(in crate::kernel) struct WriterBatch {
    workspace: PathBuf,
    state: Mutex<BatchState>,
    changed: watch::Sender<()>,
}

impl WriterBatch {
    pub(in crate::kernel) fn new(workspace: PathBuf, calls: usize) -> Arc<Self> {
        Arc::new(Self {
            workspace,
            state: Mutex::new(BatchState {
                passed: vec![false; calls],
                ready: vec![false; calls],
                active: None,
                lease: None,
            }),
            changed: watch::Sender::new(()),
        })
    }

    /// The place of call `index` in the write order. Dropping it lets later calls write.
    pub(in crate::kernel) fn turn(self: &Arc<Self>, index: usize) -> WriterTurn {
        WriterTurn {
            batch: self.clone(),
            index,
        }
    }

    /// Whether the batch holds the lease of its run.
    #[cfg(test)]
    fn leased(&self) -> bool {
        lock(&self.state).lease.is_some()
    }
}

pub(in crate::kernel) struct WriterTurn {
    batch: Arc<WriterBatch>,
    index: usize,
}

/// Clears the ready mark of a call that stops waiting for its turn.
struct Waiting<'a>(&'a WriterTurn);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        lock(&self.0.batch.state).ready[self.0.index] = false;
    }
}

impl WriterTurn {
    /// Waits until every earlier call of the batch has written or will not write, then makes this
    /// call the writer and takes the lease when the batch does not hold it.
    pub(in crate::kernel) async fn write(&self, kernel: &SessionKernel) -> Result<(), KernelError> {
        let batch = &self.batch;
        let mut changed = batch.changed.subscribe();
        lock(&batch.state).ready[self.index] = true;
        let waiting = Waiting(self);
        loop {
            changed.borrow_and_update();
            {
                let mut state = lock(&batch.state);
                if state.passed[..self.index].iter().all(|done| *done) {
                    state.active = Some(self.index);
                    break;
                }
            }
            changed
                .changed()
                .await
                .map_err(|_| KernelError::Invalid("tool batch ended".into()))?;
        }
        drop(waiting);
        if lock(&batch.state).lease.is_none() {
            let lease = kernel.writer_lease(&batch.workspace).await?;
            lock(&batch.state).lease = Some(lease);
        }
        Ok(())
    }

    /// Gives the lease up before this call waits for a person. It keeps its place in the batch,
    /// and calls `write` again before it writes once more.
    pub(in crate::kernel) fn pause(&self) {
        let mut state = lock(&self.batch.state);
        if state.active == Some(self.index) {
            state.active = None;
            state.settle();
        }
    }
}

impl Drop for WriterTurn {
    fn drop(&mut self) {
        {
            let mut state = lock(&self.batch.state);
            state.passed[self.index] = true;
            state.ready[self.index] = false;
            if state.active == Some(self.index) {
                state.active = None;
            }
            state.settle();
        }
        self.batch.changed.send_replace(());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use futures_util::FutureExt;

    use super::*;
    use crate::ext::{BoxFuture, Registry};
    use crate::kernel::KernelConfig;
    use crate::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};

    struct NoModel;

    impl Model for NoModel {
        fn family(&self) -> &str {
            "none"
        }

        fn complete<'a>(
            &'a self,
            _: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(std::future::pending())
        }
    }

    fn start(data: &Path) -> SessionKernel {
        SessionKernel::start(KernelConfig {
            data_dir: data.to_owned(),
            model: Arc::new(NoModel),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        })
        .unwrap()
    }

    /// Whether a lease on `root` is granted now.
    fn granted(kernel: &SessionKernel, root: &Path) -> Option<WriterLease> {
        kernel.try_writer_lease(root).unwrap()
    }

    async fn take(kernel: &SessionKernel, root: &Path) -> WriterLease {
        tokio::time::timeout(Duration::from_secs(5), kernel.writer_lease(root))
            .await
            .expect("a free root is granted")
            .unwrap()
    }

    #[tokio::test]
    async fn overlapping_roots_share_one_lease_and_a_dead_holder_frees_it() {
        let data = tempfile::tempdir().unwrap();
        let base = data.path().canonicalize().unwrap();
        let outer = base.join("outer");
        let inner = outer.join("inner");
        let sibling = base.join("sibling");
        for dir in [&inner, &sibling] {
            std::fs::create_dir_all(dir).unwrap();
        }
        // Two kernels on one data directory stand in for two processes.
        let a = start(data.path());
        let b = start(data.path());
        let held = take(&a, &outer).await;
        for root in [&outer, &inner] {
            assert!(granted(&b, root).is_none(), "{root:?} overlaps");
        }
        drop(take(&b, &sibling).await);
        assert!(granted(&b, &base).is_none(), "an enclosing root waits");
        let waiting = tokio::spawn({
            let b = b.clone();
            let inner = inner.clone();
            async move { b.writer_lease(&inner).await.unwrap() }
        });
        // The OS drops the locks of a process that exits. Dropping the files does the same here.
        drop(held);
        let nested = tokio::time::timeout(Duration::from_secs(5), waiting)
            .await
            .unwrap()
            .unwrap();
        assert!(granted(&a, &outer).is_none());
        drop(nested);
        drop(take(&a, &outer).await);
    }

    #[tokio::test]
    async fn batch_keeps_the_lease_only_while_its_writes_follow_each_other() {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap();
        let kernel = start(data.path());
        let batch = WriterBatch::new(root.clone(), 3);
        let (first, second, third) = (batch.turn(0), batch.turn(1), batch.turn(2));
        let late = tokio::spawn({
            let kernel = kernel.clone();
            async move {
                third.write(&kernel).await.unwrap();
                third
            }
        });
        tokio::task::yield_now().await;
        assert!(
            !late.is_finished(),
            "the third call waits for both earlier calls"
        );
        first.write(&kernel).await.unwrap();
        assert!(batch.leased());
        assert!(granted(&kernel, &root).is_none());

        // The second call still waits for a person, so the lease goes when the first call ends.
        drop(first);
        assert!(!batch.leased());
        drop(take(&kernel, &root).await);

        // The third call already waits, so the lease passes to it without a gap.
        second.write(&kernel).await.unwrap();
        drop(second);
        let third = tokio::time::timeout(Duration::from_secs(5), late)
            .await
            .unwrap()
            .unwrap();
        assert!(batch.leased());

        // A call gives the lease up before it waits for a person and queues again afterwards.
        third.pause();
        assert!(!batch.leased());
        let other = take(&kernel, &root).await;
        let mut again = Box::pin({
            let kernel = kernel.clone();
            async move {
                third.write(&kernel).await.unwrap();
                third
            }
        });
        assert!(
            (&mut again).now_or_never().is_none(),
            "the call waits while another run holds the root"
        );
        drop(other);
        let third = tokio::time::timeout(Duration::from_secs(5), again)
            .await
            .unwrap();
        assert!(batch.leased());
        drop(third);
        assert!(!batch.leased());
        drop(take(&kernel, &root).await);
    }
}
