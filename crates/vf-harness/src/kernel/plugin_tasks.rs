//! Image tasks that a page of a global plugin runs without a session. The database holds the queue,
//! so a task writes no session, node or run, and a restart resumes it at its first unfinished image.

use rusqlite::{Connection, OptionalExtension, params};
use serde::Deserialize;
use serde_json::{Value, json};
use vf_harness_proto::events::{ActivePluginTask, PluginTaskOrigin};
use vf_harness_proto::jobs::VfImageItem;
use vf_harness_proto::tree::ToolAttachment;

use crate::ext::ToolCtx;
use crate::sandbox::RunPolicy;

use super::jobs::{self, ActiveTaskGuard, ActiveTaskProgress, IMAGE_CANCELLED, ImageJob, ImageSource, TaskKey};
use super::lock::wait_for_lock;
use super::plugin_receipts::{TaskReceiptSummary, json};
use super::{KernelError, SessionKernel, blob, db, lock, op_fingerprint};

/// One running task and eight that wait, per plugin.
const QUEUE_LIMIT: i64 = 9;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubmitTask {
    pub op_id: String,
    pub tool: String,
    #[serde(default)]
    pub args: Value,
}

/// Cancels one image with `slot_id`, or every unfinished image without it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CancelTask {
    pub slot_id: Option<String>,
}

/// `{task_id, status, slots: [{slot_id, status}]}`, the reply of both routes.
fn task_state(conn: &Connection, seq: i64) -> Result<Value, KernelError> {
    Ok(conn.query_row("SELECT json_object('task_id', task_id, 'status', status, 'slots', (SELECT
            json_group_array(json_object('slot_id', slot_id, 'status', status) ORDER BY slot_id) FROM plugin_task_slot WHERE task=seq))
         FROM plugin_task WHERE seq=?1", [seq], |row| json(row, 0))?.unwrap_or_default())
}

/// The task that `op_id` already names, or `None` when a new one has a place in the queue.
fn admit_task(conn: &Connection, plugin: &str, op_id: &str, fingerprint: &str) -> Result<Option<i64>, KernelError> {
    let found = conn.query_row("SELECT seq, fingerprint=?3 FROM plugin_task WHERE plugin_id=?1 AND op_id=?2",
        params![plugin, op_id, fingerprint], |row| Ok((row.get(0)?, row.get(1)?))).optional()?;
    match found {
        Some((seq, true)) => return Ok(Some(seq)),
        Some(_) => return Err(KernelError::Conflict(format!("op_id {op_id} was used for another task"))),
        None => {}
    }
    let open: i64 = conn.query_row("SELECT count(*) FROM plugin_task WHERE plugin_id=?1 AND finished_ms IS NULL", [plugin], |row| row.get(0))?;
    if open < QUEUE_LIMIT { return Ok(None); }
    Err(KernelError::Rejected { code: "queue_full", message: "the plugin already has eight waiting tasks" })
}

/// Closes a task whose images all ended. Finished images decide the outcome of a cancelled batch.
fn finish_task(conn: &Connection, seq: i64) -> Result<(), KernelError> {
    let slots = task_state(conn, seq)?["slots"].take();
    let count = |status: &str| slots.as_array().into_iter().flatten().filter(|slot| slot["status"] == status).count() as u32;
    if count("queued") + count("running") > 0 { return Ok(()); }
    let error = conn.query_row("SELECT error FROM plugin_task_slot WHERE task=?1 AND status='failed' ORDER BY slot_id LIMIT 1",
        [seq], |row| row.get(0)).optional()?;
    let task = TaskReceiptSummary { total: slots.as_array().map_or(0, Vec::len) as u32, done: count("done"), cancelled: count("cancelled") > 0, error };
    let status = if count("failed") > 0 { "failed" } else if task.done > 0 { "done" } else { "cancelled" };
    conn.execute("UPDATE plugin_task SET status=?2, finished_ms=?3, summary_json=?4 WHERE seq=?1 AND finished_ms IS NULL",
        params![seq, status, db::now_ms(), json!({"task": task, "slots": slots}).to_string()])?;
    Ok(())
}

impl SessionKernel {
    /// Queues the image task that a costly tool returns. The tool checks its arguments first, so a
    /// bad request fails here and takes no place in the queue.
    pub async fn submit_plugin_task(&self, plugin: &str, call: SubmitTask) -> Result<Value, KernelError> {
        let SubmitTask { op_id, tool: name, args } = call;
        let doc = self.global_view_plugin(plugin).await?;
        if !doc.manifest.capabilities.tools.iter().any(|entry| entry.name() == name && entry.costly() && !entry.confirm()) {
            return Err(KernelError::NotFound(format!("costly tool {name} of plugin {plugin}")));
        }
        if !(1..=128).contains(&op_id.len()) { return Err(KernelError::Invalid("op_id must be 1 to 128 bytes".into())); }
        let fingerprint = op_fingerprint("plugin_task", json!([plugin, name, args]));
        // One submit at a time across processes, so a full queue or a concurrent retry never calls the tool.
        let gate = self.inner.file_locks_dir.join("plugin-tasks").join(format!("{plugin}.lock"));
        let _gate = wait_for_lock(gate, false).await?;
        if let Some(seq) = self.with_db(|conn| admit_task(conn, plugin, &op_id, &fingerprint))? {
            return self.follow_task(plugin, seq);
        }
        let (tool, _) = self.inner.registry.scoped_plugin_tool(None, plugin, &doc.content_hash, &name)
            .ok_or_else(|| KernelError::NotFound(format!("tool {name} of plugin {plugin} is not available")))?;
        let args = tool.freeze_args(args).map_err(KernelError::Invalid)?;
        let ctx = ToolCtx { caller_env: None, workspace: self.inner.vesperforge_home.clone().unwrap_or_default(),
            run: RunPolicy::HOST, session_uid: None };
        let (out, _, extras) = tool.call_from_plugin_ui(args.clone(), &ctx, None).await;
        if out.is_error { return Err(KernelError::Invalid(out.content)); }
        let spec = extras.backend_task.ok_or_else(|| KernelError::Invalid(format!("tool {name} returned no image task")))?;
        let (items, _) = Self::prepare_image_items(plugin, &None, spec).map_err(|error| KernelError::Invalid(error.into()))?;
        for hash in items.iter().filter_map(|item| item.input_blob.as_deref()) {
            self.with_db(|conn| Self::require_plugin_blob(conn, plugin, None, hash))?;
        }
        let backend = self.inner.model.image_backend()
            .ok_or_else(|| KernelError::HostActionFailed("image service unavailable".into()))?;
        let seq = self.write(|tx| {
            self.admit_run()?;
            if let Some(seq) = admit_task(tx, plugin, &op_id, &fingerprint)? { return Ok(seq); }
            tx.execute("INSERT INTO plugin_task(task_id,plugin_id,tool_name,op_id,fingerprint,status,owner,endpoint,created_ms,args_json)
                 VALUES (?1,?2,?3,?4,?5,'queued',?6,?7,?8,?9)",
                params![uuid::Uuid::now_v7().to_string(), plugin, name, op_id, fingerprint, self.owner(), backend.endpoint(),
                    db::now_ms(), args.to_string()])?;
            let seq = tx.last_insert_rowid();
            for (index, item) in items.iter().enumerate() {
                tx.execute("INSERT INTO plugin_task_slot(task,slot_id,status,preview_json,item_json) VALUES (?1,?2,'queued',?3,?4)",
                    params![seq, format!("slot-{index:02}"), jobs::pending_item(item).to_string(), json!(item).to_string()])?;
            }
            Ok(seq)
        })?;
        self.follow_task(plugin, seq)
    }

    /// Finished images stay. An image on the service stops at the next poll.
    pub fn cancel_plugin_task(&self, plugin: &str, task_id: &str, slot: Option<&str>) -> Result<Value, KernelError> {
        let seq = self.write(|tx| {
            let seq: i64 = tx.query_row("SELECT seq FROM plugin_task WHERE task_id=?1 AND plugin_id=?2", [task_id, plugin],
                |row| row.get(0)).optional()?.ok_or_else(|| KernelError::NotFound(format!("task {task_id}")))?;
            if let Some(slot) = slot && !tx.query_row(
                "SELECT EXISTS (SELECT 1 FROM plugin_task_slot WHERE task=?1 AND slot_id=?2)", params![seq, slot], |row| row.get(0))? {
                return Err(KernelError::NotFound(format!("slot {slot} of task {task_id}")));
            }
            tx.execute("UPDATE plugin_task_slot SET cancel=1, status=iif(status='running' OR job_id IS NOT NULL, status, 'cancelled')
                 WHERE task=?1 AND status IN ('queued','running') AND (?2 IS NULL OR slot_id=?2)", params![seq, slot])?;
            finish_task(tx, seq)?;
            Ok(seq)
        })?;
        self.follow_task(plugin, seq)
    }

    /// Publishes the stored state of a task. The table lock covers the read, so views never go back to
    /// an older state, and a finished task leaves the table in the patch that brings its receipt. The
    /// table lists only the tasks of this process, which sees all of their changes.
    fn sync_plugin_task(&self, seq: i64) -> Result<(), KernelError> {
        let key = TaskKey::Global(seq);
        let mut tasks = lock(&self.inner.active_tasks.0);
        let (plugin, task_id, started_ms, finished, own, op_id) = self.with_db(|conn| Ok(conn.query_row(
            "SELECT plugin_id, task_id, created_ms, finished_ms IS NOT NULL, owner=?2, op_id FROM plugin_task WHERE seq=?1", params![seq, self.owner()],
            |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get(2)?, row.get::<_, bool>(3)?, row.get::<_, bool>(4)?, row.get::<_, String>(5)?)))?))?;
        if finished {
            let listed = tasks.contains_key(&key);
            drop(tasks);
            self.patch_media_receipts(None, &plugin, [key], listed.then_some(ActiveTaskGuard { kernel: self, key }));
            return Ok(());
        }
        if !own { return Ok(()); }
        // The summary of a finished image replaces its preview.
        let items = self.with_db(|conn| Ok(conn.prepare_cached(
            "SELECT json_patch(json_set(s.preview_json, '$.task_id', ?2, '$.slot_id', s.slot_id, '$.status', s.status,
                '$.pending', json(iif(s.status IN ('queued','running'), 'true', 'false'))),
                iif(b.task IS NULL, '{}', json_object('blob_hash', lower(hex(b.content_hash)), 'mime', b.mime, 'meta', json(b.summary_json))))
             FROM plugin_task_slot s LEFT JOIN plugin_task_blob b ON b.task=s.task AND b.slot_id=s.slot_id
             WHERE s.task=?1 ORDER BY s.slot_id",
        )?.query_map(params![seq, task_id], |row| Ok(json(row, 0)?.unwrap_or_default()))?.collect::<rusqlite::Result<Vec<_>>>()?))?;
        let entry = tasks.entry(key).or_insert_with(|| ActiveTaskProgress {
            plugin: plugin.clone(), workspace: None,
            task: ActivePluginTask {
                origin: PluginTaskOrigin::GlobalTask { task_id, op_id: (!op_id.is_empty()).then_some(op_id) }, started_ms, stage: Some("queued".into()),
                completed: None, total: None, item_index: None, item_count: Some(items.len() as u32), queue_position: None, items: Vec::new(),
            },
        });
        if entry.task.items != items {
            entry.task.items = items;
            self.publish_tasks(&tasks, None, &plugin);
        }
        Ok(())
    }

    /// Publishes a changed task, runs the queue of `plugin` unless this process already does, and returns
    /// the state of the task.
    fn follow_task(&self, plugin: &str, seq: i64) -> Result<Value, KernelError> {
        self.sync_plugin_task(seq)?;
        if lock(&self.inner.task_lanes).insert(plugin.to_owned()) {
            let (kernel, plugin) = (self.clone(), plugin.to_owned());
            self.inner.backend_work.spawn(async move {
                if let Err(error) = kernel.run_task_lane(&plugin).await {
                    lock(&kernel.inner.task_lanes).remove(&plugin);
                    if error.code() != "shutting_down" { eprintln!("vf-harness: image task of {plugin}: {error}"); }
                }
            });
        }
        self.with_db(|conn| task_state(conn, seq))
    }

    async fn run_task_lane(&self, plugin: &str) -> Result<(), KernelError> {
        let mut interval = jobs::poll_interval();
        while let Some((seq, owner)) = self.next_task(plugin)? {
            self.admit_run()?;
            if owner == self.owner() {
                self.run_plugin_task(plugin, seq).await?;
            } else {
                self.reap_owner(&owner)?;
                interval.tick().await;
            }
        }
        Ok(())
    }

    /// The oldest open task of the plugin and its process, or `None` when this process has no open task.
    fn next_task(&self, plugin: &str) -> Result<Option<(i64, String)>, KernelError> {
        // A submit starts a lane after its commit, so an empty queue under this lock ends the lane.
        let mut lanes = lock(&self.inner.task_lanes);
        let head = self.with_db(|conn| Ok(conn.query_row("SELECT seq, owner FROM plugin_task WHERE plugin_id=?1 AND finished_ms IS NULL
             AND EXISTS (SELECT 1 FROM plugin_task WHERE plugin_id=?1 AND finished_ms IS NULL AND owner=?2) ORDER BY seq LIMIT 1",
            [plugin, self.owner()], |row| Ok((row.get(0)?, row.get(1)?))).optional()?))?;
        if head.is_none() { lanes.remove(plugin); }
        drop(lanes);
        self.sync_listed_tasks(plugin)?;
        Ok(head)
    }

    /// Another process can cancel an image or a whole task that this process lists.
    pub(super) fn sync_listed_tasks(&self, plugin: &str) -> Result<(), KernelError> {
        let listed: Vec<_> = lock(&self.inner.active_tasks.0).iter().filter(|(_, entry)| entry.plugin == plugin)
            .filter_map(|(key, _)| if let TaskKey::Global(seq) = key { Some(*seq) } else { None }).collect();
        listed.into_iter().try_for_each(|seq| self.sync_plugin_task(seq))
    }

    async fn run_plugin_task(&self, plugin: &str, seq: i64) -> Result<(), KernelError> {
        let backend = self.inner.model.image_backend()
            .ok_or_else(|| KernelError::HostActionFailed("image service unavailable".into()))?;
        let mut drain = std::pin::pin!(self.shutdown_drain());
        let mut interval = jobs::poll_interval();
        // The database holds the cancel flag of each image, so this channel never fires.
        let (_open, mut cancel) = tokio::sync::watch::channel(false);
        self.write(|tx| Ok(tx.execute("UPDATE plugin_task SET status='running' WHERE seq=?1 AND finished_ms IS NULL", [seq])?))?;
        loop {
            let slot = self.write(|tx| Ok(tx.query_row(
                "UPDATE plugin_task_slot SET status='running' WHERE task=?1 AND slot_id=(SELECT slot_id FROM plugin_task_slot
                    WHERE task=?1 AND status IN ('queued','running') ORDER BY slot_id LIMIT 1)
                 RETURNING slot_id, item_json, job_id, (SELECT count(*) FROM plugin_task_slot WHERE task=?1)",
                [seq], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get(2)?, row.get::<_, u32>(3)? as usize)),
            ).optional()?))?;
            let Some((slot, item, job_id, count)) = slot else { break };
            self.sync_plugin_task(seq)?;
            let item: VfImageItem = serde_json::from_str(&item).map_err(|error| KernelError::Invalid(error.to_string()))?;
            let job = ImageJob {
                source: ImageSource::Global { task: seq, slot: &slot }, plugin, workspace: None,
                index: slot.trim_start_matches("slot-").parse().unwrap_or_default(), count, job_id,
            };
            let outcome = match self.drive_image_item(backend.as_ref(), job, item, false, &mut cancel, drain.as_mut(), &mut interval).await {
                Ok(outcome) => outcome,
                Err(error) if error.code() == "shutting_down" => return Err(error),
                Err(error) => Err(error.to_string()),
            };
            self.write(|tx| {
                let (status, error) = match &outcome {
                    Ok((_, image)) => { bind_image(tx, seq, &slot, image)?; ("done", None) }
                    Err(error) if error == IMAGE_CANCELLED => ("cancelled", None),
                    Err(error) => ("failed", Some(error)),
                };
                tx.execute("UPDATE plugin_task_slot SET status=?3, error=?4, job_id=NULL WHERE task=?1 AND slot_id=?2",
                    params![seq, slot, status, error])?;
                Ok(())
            })?;
            self.sync_plugin_task(seq)?;
        }
        self.write(|tx| finish_task(tx, seq))?;
        self.sync_plugin_task(seq)
    }

    /// Claims the open tasks of a dead process. Finished images stay, and an image on the same
    /// service continues its remote job.
    pub(super) fn recover_plugin_tasks_of(&self, owner: &str, endpoint: &str) -> Result<(), KernelError> {
        let tasks = self.write(|tx| {
            tx.execute("UPDATE plugin_task_slot SET status='queued',
                    job_id=CASE WHEN (SELECT endpoint FROM plugin_task WHERE seq=task)=?2 THEN job_id END
                 WHERE status IN ('queued','running') AND task IN (SELECT seq FROM plugin_task WHERE owner=?1 AND finished_ms IS NULL)", [owner, endpoint])?;
            Ok(tx.prepare("UPDATE plugin_task SET status='queued', owner=?2, endpoint=?3
                 WHERE owner=?1 AND finished_ms IS NULL RETURNING seq, plugin_id")?
                .query_map([owner, self.owner(), endpoint], |row| Ok((row.get(0)?, row.get::<_, String>(1)?)))?
                .collect::<rusqlite::Result<Vec<_>>>()?)
        })?;
        tasks.into_iter().try_for_each(|(seq, plugin)| self.follow_task(&plugin, seq).map(drop))
    }
}

fn bind_image(conn: &Connection, seq: i64, slot: &str, image: &ToolAttachment) -> Result<(), KernelError> {
    let hash = blob::parse_hash(&image.blob_hash)?;
    let facts = blob::require(conn, &hash)?;
    let meta = image.meta.as_ref().unwrap_or(&Value::Null);
    let (summary, body) = blob::encode_meta(meta, image.summary.as_ref())?;
    conn.execute("INSERT INTO plugin_task_blob(task,slot_id,ordinal,recipe_hash,content_hash,mime,byte_len,summary_json,meta_json)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
        params![seq, slot, meta["ordinal"].as_i64(), facts.recipe_hash.as_bytes().as_slice(), hash.as_bytes().as_slice(),
            image.mime, i64::try_from(facts.byte_len).unwrap_or(i64::MAX), summary, body])?;
    Ok(())
}
