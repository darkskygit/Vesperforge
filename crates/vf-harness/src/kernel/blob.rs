//! Content addressed blobs in the shared database through `assetpack`.
//!
//! The public handle of a blob is the SHA3-256 of its bytes. `assetpack` maps it to the recipe
//! that lists the stored chunks. Chunking, hashing and reading an image header run before the
//! write transaction. `blob_image_size` keeps the display size of each stored image by content
//! hash, so a client lays an image out before it loads it.

mod archive;
mod image;

use assetpack::{
    Codec, FastCdcSplitter, FileReadLimits, FileReader, Hash32, ObjectSource, RusqliteStore,
    SqliteStoreOptions, TRANSFORM_ID_NONE, TRANSFORM_VERSION_NONE, TransformDecoderRegistry,
    build_recipe, parse_recipe,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use vf_harness_proto::events::ContentPart;
use vf_harness_proto::jobs::{MAX_IMAGE_PROVENANCE_BYTES, MAX_IMAGE_RESULT_BYTES};
use vf_harness_proto::tree::{BlobRef, ToolAttachment};

use super::{KernelError, db};

/// How long an uploaded blob stays pinned before a node must reference it.
const UPLOAD_PIN_MS: i64 = 60 * 60 * 1000;

/// Limits the full metadata of one attachment.
const META_LIMIT: usize = 1024 * 1024;
// A finished image never fails on its metadata: the wrapper adds an ordinal and three keys.
const _: () = assert!(MAX_IMAGE_RESULT_BYTES + MAX_IMAGE_PROVENANCE_BYTES + 1024 <= META_LIMIT);

pub(crate) fn store_options() -> SqliteStoreOptions {
    SqliteStoreOptions {
        namespace: Some("ap".to_owned()),
        ..Default::default()
    }
}

fn store(conn: &Connection) -> Result<RusqliteStore<'_>, KernelError> {
    RusqliteStore::from_existing_connection_with_options(conn, store_options()).map_err(blob_err)
}

fn blob_err(err: assetpack::Error) -> KernelError {
    KernelError::Blob(err.to_string())
}

pub(crate) fn parse_hash(hex: &str) -> Result<Hash32, KernelError> {
    Hash32::from_hex(hex).map_err(|_| KernelError::Invalid(format!("invalid blob hash {hex:?}")))
}

/// Chunks, hashes, the recipe and the image size of one upload, computed without any lock held.
pub(crate) struct Prepared<'a> {
    content_hash: Hash32,
    chunks: Vec<(Hash32, &'a [u8])>,
    recipe: Vec<u8>,
    recipe_hash: Hash32,
    image_size: Option<[u32; 2]>,
}

/// FastCDC chunking, SHA3-256 hashing, recipe construction and a bounded read of an image
/// header. Pure CPU work.
pub(crate) fn prepare(bytes: &[u8]) -> Result<Prepared<'_>, KernelError> {
    let content_hash = Hash32::sha3_256(bytes);
    let mut chunks = Vec::new();
    let mut list = Vec::new();
    for chunk in FastCdcSplitter::v1_defaults().split_bytes(bytes) {
        let slice = bytes
            .get(chunk.offset..chunk.offset + chunk.length)
            .ok_or_else(|| KernelError::Blob("chunk out of range".to_owned()))?;
        let len = u32::try_from(chunk.length)
            .map_err(|_| KernelError::Blob("chunk too large".to_owned()))?;
        let hash = Hash32::sha3_256(slice);
        chunks.push((hash, slice));
        list.push((hash, len));
    }
    let recipe = build_recipe(
        bytes.len() as u64,
        &list,
        content_hash,
        TRANSFORM_ID_NONE,
        TRANSFORM_VERSION_NONE,
    );
    let recipe_hash = Hash32::sha3_256(&recipe);
    Ok(Prepared {
        content_hash,
        chunks,
        recipe,
        recipe_hash,
        image_size: image::display_size(bytes),
    })
}

/// Stores a prepared upload in one short write transaction and pins it for a later node.
/// Returns the content hash in hex.
pub(crate) fn put(
    conn: &mut Connection,
    prepared: &Prepared<'_>,
    mime: &str,
) -> Result<String, KernelError> {
    db::write_tx(conn, |tx| {
        save(tx, prepared)?;
        tx.execute(
            "INSERT INTO upload_pin (pin_id, recipe_hash, mime, expires_ms) VALUES (?1, ?2, ?3, ?4)",
            params![
                uuid::Uuid::new_v4().simple().to_string(),
                prepared.recipe_hash.as_bytes().as_slice(),
                mime,
                db::now_ms() + UPLOAD_PIN_MS
            ],
        )?;
        Ok(())
    })?;
    Ok(prepared.content_hash.to_hex())
}

/// Stores content under the caller's transaction. A durable binding needs no upload pin.
fn save(conn: &Connection, prepared: &Prepared<'_>) -> Result<(), KernelError> {
    // Content stored before sizes were kept gains its size when it is stored again.
    if let Some([width, height]) = prepared.image_size {
        conn.execute(
            "INSERT OR IGNORE INTO blob_image_size (content_hash, width, height)
             VALUES (?1, ?2, ?3)",
            params![prepared.content_hash.as_bytes().as_slice(), width, height],
        )?;
    }
    let store = store(conn)?;
    if let Some(existing) = store
        .recipe_for_file_hash(&prepared.content_hash)
        .map_err(blob_err)?
    {
        if existing != prepared.recipe_hash {
            return Err(KernelError::Blob(
                "conflicting recipe for stored content".into(),
            ));
        }
        return Ok(());
    }
    for (hash, slice) in &prepared.chunks {
        store
            .put_chunk(*hash, slice, Codec::Raw)
            .map_err(blob_err)?;
    }
    store
        .put_recipe(prepared.recipe_hash, &prepared.recipe, Codec::Raw)
        .map_err(blob_err)?;
    store
        .put_file_recipe_cache_batch(&[(prepared.content_hash, prepared.recipe_hash)])
        .map_err(blob_err)?;
    Ok(())
}

/// Facts about a stored blob, used to bind it to a node.
pub(crate) struct BlobFacts {
    pub recipe_hash: Hash32,
    pub byte_len: u64,
}

pub(crate) fn facts(
    conn: &Connection,
    content_hash: &Hash32,
) -> Result<Option<BlobFacts>, KernelError> {
    let store = store(conn)?;
    let Some(recipe_hash) = store.recipe_for_file_hash(content_hash).map_err(blob_err)? else {
        return Ok(None);
    };
    let recipe = store
        .read_object(&recipe_hash)
        .map_err(blob_err)?
        .ok_or_else(|| KernelError::Blob("recipe missing".to_owned()))?;
    let data = parse_recipe(&recipe.bytes).map_err(blob_err)?;
    Ok(Some(BlobFacts {
        recipe_hash,
        byte_len: data.original_file_size,
    }))
}

/// Reads a blob by content hash with the MIME type it was stored under.
pub(crate) fn get(conn: &Connection, hex: &str) -> Result<Option<(Vec<u8>, String)>, KernelError> {
    let content_hash = parse_hash(hex)?;
    let store = store(conn)?;
    let Some(recipe_hash) = store
        .recipe_for_file_hash(&content_hash)
        .map_err(blob_err)?
    else {
        return Ok(None);
    };
    let bytes = read_recipe(&store, recipe_hash)?;
    Ok(Some((bytes, mime(conn, &content_hash, &recipe_hash)?)))
}

pub(super) fn mime(conn: &Connection, content_hash: &Hash32, recipe_hash: &Hash32) -> Result<String, KernelError> {
    let mime: Option<String> = conn.query_row(
        "SELECT mime FROM plugin_task_input WHERE content_hash = lower(hex(?1))
         UNION ALL SELECT mime FROM node_blob WHERE content_hash = ?1
         UNION ALL SELECT mime FROM message_blob WHERE content_hash = ?1
         UNION ALL SELECT mime FROM plugin_task_blob WHERE content_hash = ?1
         UNION ALL SELECT mime FROM upload_pin WHERE recipe_hash = ?2
         UNION ALL SELECT mime FROM blob_pin WHERE content_hash = ?1 LIMIT 1",
        params![content_hash.as_bytes().as_slice(), recipe_hash.as_bytes().as_slice()],
        |row| row.get(0),
    ).optional()?;
    Ok(mime.unwrap_or_else(|| "application/octet-stream".to_owned()))
}

fn read_recipe(store: &RusqliteStore<'_>, hash: Hash32) -> Result<Vec<u8>, KernelError> {
    FileReader::new(store, &TransformDecoderRegistry::default(), FileReadLimits::default())
        .read_file(hash).map_err(blob_err)
}

/// The stored summary and full metadata of one attachment.
pub(super) fn encode_meta(meta: &Value, summary: Option<&Value>) -> Result<(String, String), KernelError> {
    let body = meta.to_string();
    if body.len() > META_LIMIT {
        return Err(KernelError::Invalid("blob metadata exceeds 1 MiB".into()));
    }
    Ok((super::plugin_receipts::outline(summary.unwrap_or(meta)).to_string(), body))
}

/// Writes the metadata of one bound slot. The same content in another slot keeps its own row.
pub(super) fn save_meta(conn: &Connection, node: i64, slot: &str, meta: &Value, summary: Option<&Value>) -> Result<(), KernelError> {
    let (summary, body) = encode_meta(meta, summary)?;
    conn.execute("INSERT INTO node_blob_meta(node_id,slot,summary_json,meta_json) VALUES (?1,?2,?3,?4)",
        params![node, slot, summary, body])?;
    Ok(())
}

pub(super) fn require(conn: &Connection, hash: &Hash32) -> Result<BlobFacts, KernelError> {
    facts(conn, hash)?.ok_or_else(|| KernelError::NotFound("attachment blob".into()))
}

pub(super) fn check_tools(conn: &Connection, attachments: &[ToolAttachment]) -> Result<(), KernelError> {
    for attachment in attachments {
        require(conn, &parse_hash(&attachment.blob_hash)?)?;
        if attachment.meta.as_ref().is_some_and(|meta| meta.to_string().len() > META_LIMIT) {
            return Err(KernelError::Invalid("blob metadata exceeds 1 MiB".into()));
        }
    }
    Ok(())
}

pub(super) fn bind_tools(conn: &Connection, node: i64, attachments: &[ToolAttachment]) -> Result<(), KernelError> {
    for (slot, attachment) in attachments.iter().enumerate() {
        let hash = parse_hash(&attachment.blob_hash)?;
        let facts = require(conn, &hash)?;
        let slot = format!("attachment:{slot:03}");
        conn.execute(
            "INSERT INTO node_blob(node_id,slot,recipe_hash,content_hash,mime,byte_len,audience)
             VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![node, slot, facts.recipe_hash.as_bytes().as_slice(), hash.as_bytes().as_slice(),
                attachment.mime, i64::try_from(facts.byte_len).unwrap_or(i64::MAX), attachment.audience.as_str()],
        )?;
        // An attachment without metadata stores null, so its slot never reads the metadata of an older build.
        save_meta(conn, node, &slot, attachment.meta.as_ref().unwrap_or(&Value::Null), attachment.summary.as_ref())?;
    }
    Ok(())
}

pub(super) fn variant(conn: &Connection, source: &str, max_edge: u32) -> Result<Option<(Vec<u8>, String)>, KernelError> {
    let hash = parse_hash(source)?;
    let row: Option<(Vec<u8>, String)> = conn.query_row(
        "SELECT variant_recipe_hash, mime FROM blob_variant WHERE source_hash=?1 AND max_edge=?2",
        params![hash.as_bytes().as_slice(), max_edge], |row| Ok((row.get(0)?, row.get(1)?)),
    ).optional()?;
    let Some((recipe, mime)) = row else { return Ok(None); };
    let bytes = read_recipe(&store(conn)?, Hash32::from_bytes(&recipe).map_err(blob_err)?)?;
    Ok(Some((bytes, mime)))
}

/// Collects expired, unreferenced objects while holding the same writer lock as blob binding.
pub(crate) fn collect_garbage(conn: &mut Connection) -> Result<assetpack::GcReport, KernelError> {
    db::write_tx(conn, |tx| {
        let store = store(tx)?;
        let now = db::now_ms();
        let mut live = Vec::new();
        {
            let mut stmt = tx.prepare(
                "SELECT recipe_hash FROM node_blob
                 UNION SELECT recipe_hash FROM message_blob
                 UNION SELECT recipe_hash FROM plugin_task_blob
                 UNION SELECT before_recipe FROM exec WHERE before_recipe IS NOT NULL
                 UNION SELECT after_recipe FROM exec WHERE after_recipe IS NOT NULL
                 UNION SELECT receipt_recipe FROM exec WHERE receipt_recipe IS NOT NULL
                 UNION SELECT recipe_hash FROM upload_pin WHERE expires_ms > ?1",
            )?;
            let rows = stmt.query_map([now], |row| row.get::<_, Vec<u8>>(0))?;
            for row in rows {
                live.push(Hash32::from_bytes(&row?).map_err(blob_err)?);
            }
        }
        {
            let mut stmt = tx.prepare(
                "SELECT before_blob_hash FROM fs_write_file WHERE before_blob_hash IS NOT NULL
                 UNION SELECT after_blob_hash FROM fs_write_file WHERE after_blob_hash IS NOT NULL
                 UNION SELECT saved_blob_hash FROM file_rollback_file WHERE saved_blob_hash IS NOT NULL
                 UNION SELECT json_extract(image.value, '$.hash')
                 FROM file_rollback_file, json_each(preserved_json) image
                 UNION SELECT content_hash FROM plugin_task_input",
            )?;
            let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
            for row in rows {
                let content = row?;
                let hash = parse_hash(&content)?;
                let recipe = store
                    .recipe_for_file_hash(&hash)
                    .map_err(blob_err)?
                    .ok_or_else(|| {
                        KernelError::Blob(format!("referenced file image {content} is missing"))
                    })?;
                live.push(recipe);
            }
        }
        let pins = tx.prepare("SELECT DISTINCT content_hash FROM blob_pin")?
            .query_map([], |row| row.get::<_, Vec<u8>>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for hash in pins {
            let hash = Hash32::from_bytes(&hash).map_err(blob_err)?;
            live.push(require(tx, &hash)?.recipe_hash);
        }
        let variants = tx.prepare("SELECT source_hash, max_edge, variant_recipe_hash FROM blob_variant")?
            .query_map([], |row| Ok((row.get::<_, Vec<u8>>(0)?, row.get::<_, u32>(1)?, row.get::<_, Vec<u8>>(2)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let roots = live.iter().copied().collect::<std::collections::HashSet<_>>();
        for (source, edge, recipe) in variants {
            let hash = Hash32::from_bytes(&source).map_err(blob_err)?;
            if store.recipe_for_file_hash(&hash).map_err(blob_err)?.is_some_and(|recipe| roots.contains(&recipe)) {
                live.push(Hash32::from_bytes(&recipe).map_err(blob_err)?);
            } else {
                tx.execute("DELETE FROM blob_variant WHERE source_hash=?1 AND max_edge=?2", params![source, edge])?;
            }
        }
        tx.execute("DELETE FROM upload_pin WHERE expires_ms <= ?1", [now])?;
        let report = store.collect_garbage(&live).map_err(blob_err)?;
        // A size goes with the content it describes.
        let sized: Vec<Vec<u8>> = tx
            .prepare("SELECT content_hash FROM blob_image_size")?
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        for hash in sized {
            let content = Hash32::from_bytes(&hash).map_err(blob_err)?;
            if store
                .recipe_for_file_hash(&content)
                .map_err(blob_err)?
                .is_none()
            {
                tx.execute(
                    "DELETE FROM blob_image_size WHERE content_hash = ?1",
                    [hash],
                )?;
            }
        }
        let metadata = tx.prepare("SELECT content_hash FROM blob_meta")?
            .query_map([], |row| row.get::<_, Vec<u8>>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for hash in metadata {
            let content = Hash32::from_bytes(&hash).map_err(blob_err)?;
            if store.recipe_for_file_hash(&content).map_err(blob_err)?.is_none() {
                tx.execute("DELETE FROM blob_meta WHERE content_hash=?1", [hash])?;
            }
        }
        Ok(report)
    })
}

/// One blob of a message content as a binding row writes it: its slot, recipe hash, content hash,
/// MIME type and length. The i-th blob takes the slot `attachment:{i}` and text parts take none.
pub(super) struct Binding {
    pub slot: String,
    pub recipe_hash: Hash32,
    pub content_hash: Hash32,
    pub mime: String,
    pub byte_len: i64,
}

/// The binding rows of the blobs in `content`. Fails on a blob this database does not hold.
pub(super) fn bindings(
    conn: &Connection,
    content: &[ContentPart],
) -> Result<Vec<Binding>, KernelError> {
    let mut rows = Vec::new();
    for part in content {
        let ContentPart::Blob { hash, mime } = part else {
            continue;
        };
        let content_hash = parse_hash(hash)?;
        let facts = facts(conn, &content_hash)?
            .ok_or_else(|| KernelError::Invalid(format!("unknown blob {hash}")))?;
        rows.push(Binding {
            slot: format!("attachment:{}", rows.len()),
            recipe_hash: facts.recipe_hash,
            content_hash,
            mime: mime.clone(),
            byte_len: i64::try_from(facts.byte_len).unwrap_or(i64::MAX),
        });
    }
    Ok(rows)
}

/// The blobs a person attaches to a post, each named by its lowercase content hash. A part that
/// is not a blob or names a blob this database does not hold makes the post invalid.
pub(super) fn attachments(
    conn: &Connection,
    parts: &[ContentPart],
) -> Result<Vec<ContentPart>, KernelError> {
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let ContentPart::Blob { hash, mime } = part else {
            return Err(KernelError::Invalid(
                "a post attachment must be a blob".to_owned(),
            ));
        };
        // The archive check refuses such a type, so a post never stores one.
        if mime.is_empty() || mime.chars().any(char::is_control) {
            return Err(KernelError::Invalid(
                "attachment mime is invalid".to_owned(),
            ));
        }
        let hash = parse_hash(hash)?.to_hex();
        out.push(ContentPart::Blob {
            hash,
            mime: mime.clone(),
        });
    }
    bindings(conn, &out)?;
    Ok(out)
}

/// Binds the blobs of `content` to the post `message`. The binding keeps them alive and serves
/// their MIME type until a recipient adopts the post into its own path, and after.
pub(super) fn bind_message(
    conn: &Connection,
    message: i64,
    content: &[ContentPart],
) -> Result<(), KernelError> {
    for row in bindings(conn, content)? {
        conn.execute(
            "INSERT INTO message_blob (message_id, slot, recipe_hash, content_hash, mime, byte_len)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                message,
                row.slot,
                row.recipe_hash.as_bytes().as_slice(),
                row.content_hash.as_bytes().as_slice(),
                row.mime,
                row.byte_len
            ],
        )?;
    }
    Ok(())
}

/// The blobs bound to the post `message` in slot order.
pub(super) fn message_refs(conn: &Connection, message: i64) -> Result<Vec<BlobRef>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT b.slot, lower(hex(b.recipe_hash)), lower(hex(b.content_hash)), b.mime, b.byte_len,
                s.width, s.height
         FROM message_blob b LEFT JOIN blob_image_size s ON s.content_hash = b.content_hash
         WHERE b.message_id = ?1 ORDER BY length(b.slot), b.slot",
    )?;
    let rows = stmt.query_map([message], |row| {
        let size = |index| -> rusqlite::Result<Option<u32>> {
            Ok(row
                .get::<_, Option<i64>>(index)?
                .and_then(|value| u32::try_from(value).ok()))
        };
        Ok(BlobRef {
            slot: row.get(0)?,
            recipe_hash: row.get(1)?,
            content_hash: row.get(2)?,
            mime: row.get(3)?,
            byte_len: row.get::<_, i64>(4)?.max(0) as u64,
            audience: None,
            image_size: size(5)?
                .zip(size(6)?)
                .map(|(width, height)| [width, height]),
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

/// The blobs bound to the post `message` as the content parts a person sent.
pub(super) fn message_parts(
    conn: &Connection,
    message: i64,
) -> Result<Vec<ContentPart>, KernelError> {
    Ok(message_refs(conn, message)?
        .into_iter()
        .map(|blob| ContentPart::Blob {
            hash: blob.content_hash,
            mime: blob.mime,
        })
        .collect())
}
