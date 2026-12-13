# Context store

The metadata database stores authoritative response history, image job states
and assets. The cache stores rebuildable model state. A response has a parent
ID, input, committed output, server-issued replay segments and an optional
tip block key. A missing cache tip permits reconstruction from history.

## Cache identities and persistence

A block key covers the parent identity and committed model state. Execution
cohort boundaries do not participate in the key. When `context_store_dir` is
configured (unset by default in `vesperforge-serve`), cache rows and recurrent
anchors use self-describing append-only 256 MiB segments. The segment
commits with a tail marker. Startup rebuilds the index from committed
directories and tails. The store removes segments from older format versions
and reconstructs their state from request history when needed.

Each version 2 record occupies a 16 KiB directory, a page-aligned payload
and a 16 KiB commit page. An unpaged record uses one digest for its payload.
A paged record begins with a nonempty hot region padded to 16 KiB, followed
by contiguous 64 KiB cells. The directory stores the payload length, hot
digest, cell count and one 32-byte digest per cell. The commit page covers
the directory. Each cell digest covers the block key, cell index and a
SHA-256 hash of the cell bytes. Encrypted segments use HMAC-SHA256 for the
binding and decrypt from the cell's file offset with AES-256-CTR.

A lease reads the hot region without loading cold cells. Cell reads use one
uncached positional read per request, and batches return results in request
order with up to eight readers per batch. Full reads verify the hot region
and every cell. Startup verifies the hot region of the last committed record
and defers its cold reads until requested. A durable lease protects the
segment from collection. Disconnect revokes ephemeral leases and removes
their segment keys.

At a device fence, the owner may copy committed rows into a 512 MiB
page-aligned write-behind ring. The writer coalesces up to 4 MiB of data (with
at most a 2 ms coalesce wait, flushing earlier at 128 records or when the
target store changes) for uncached vectored writes and computes SHA-256
checksums (or HMAC-SHA256 for encrypted ephemeral segments). A block becomes
durable after its write completes, and each batch frees its ring space when
it is written. A writer lock serializes the disk writes of a store and its
collection. The writer holds the segment index only to plan and publish a
batch, never while it hashes, encrypts, writes or syncs, so lanes keep
capturing and reading during a disk write. A new segment joins the index
after its first batch is durable, and the writer removes it if that batch
fails. A connection that disconnects during a write does not wait for it,
and the batch then fails. The owner skips a capture while collection runs,
and the next boundary exports the blocks it missed. If the ring is full, the
server skips the capture and continues inference. An offline run with
`--context-cache` waits for the writer to free ring space instead of skipping
a record. A failed disk write still fails its records in both cases.

## Residency and acquisition

Active state is exclusively mutable. Warm state is parked in unified
memory and cold state lives on disk. Acquisition selects the cheapest
valid route for the longest matching prefix.

| Route | Condition |
| --- | --- |
| Move | An unshared warm tip matches exactly. |
| Rewind | A deeper warm state can restore the earlier recurrent anchor. |
| Copy | A shared warm tip requires independently mutable device storage. |
| Restore | An indexed cold segment is available. |

Temporary requests use a separate context scope. A backend can keep the
scope memory-only or spill encrypted segments with a process-memory key.
Scope release evicts temporary state. Process exit destroys the key.

## Text session snapshots

A text session snapshot at `L` tokens is a key chain of 256-token attention
records and one anchor record. An attention record holds the rows its tokens
added to every append-only buffer: K/V, the pooled index bank, latent rows,
pools and the MTP head caches. The anchor holds the rest of the state at `L`:
recurrent states, convolution tails, unfinished blocks, PLE token history,
logical lengths, buffer capacities and the MTP head inputs. An anchor larger
than one payload splits into parts keyed by part index. The first part names
the part count. The owner queues it after the metadata and the other parts,
and the writer drops it unwritten when any of them failed, so a stored first
part implies its parts and the owner checks it without reading a payload.
The key domain covers the source checkpoint fingerprint, the effective
post-load weight and conversion layout fingerprint, the host snapshot dialect
epoch (`v3-nax` on NAX GPUs with TF32 enabled, `v3-nax-fp32` on NAX GPUs with
`MLX_ENABLE_TF32=0`, and `v3-non-nax` on non-NAX GPUs), the prefill precision plan, the prefill chunk
schedule, whether the MTP head runs and whether a multi-lane cohort shaped the
state (`ragged`). DeepSeek-V4.1 keys also cover a prefill version, so snapshots
from releases that shared `exact` prefill chunks between lanes are never read.

For Flash-Next and Qwen4, each attention record stores the hot region before
16 KiB-aligned, 64 KiB trunk K/V cells. Restore chooses between resident
and paged K/V based on the cold region size and available memory. Paged restore
reads the hot region and holds leases for the cold cells. Attention fetches
and verifies the selected cells. Each reader processes nearby cells in
segment order and can read directly into the aligned fault buffer. Decode
evaluates new K/V rows and selected indices together before admitting the
cold pages. Both `--prompt` and `--requests` accept `--context-cache`.

The loader opens every checkpoint file once and reads the configuration, the
backbone, the conversion input and the streamed tables through those
descriptors. Resident tensors materialize during load before the post-load
check, so no lazy weight read happens after fingerprinting. The source
checkpoint fingerprint hashes the same descriptors, so it names the bytes the
model loaded even when a path is replaced during load. A file whose metadata
changed before the fingerprint read it fails the load or the fingerprint, and
a SafeTensors unlink check verifies both the header and the payload.

A model that streams tables from disk checks those files before it probes,
reads, restores, exports or publishes a snapshot. A file that changed after load
fails the request. It is never treated as a snapshot miss, and no anchor is
published from then on.

A prefill captures a snapshot at the start of its last canonical chunk. An
`exact` lane reads and writes canonical snapshots only, so a restored session
evaluates the same chunks and matches a prefill from zero bit for bit. An
`auto` lane probes both domains by metadata, reserves admission before reading
the deeper winner from disk and writes ragged snapshots after joining a cohort.
Ragged snapshots reuse already-stored canonical prefix blocks instead of
re-exporting them and record the shared prefix length beside the anchor.
Decoded rows never enter a snapshot, because a decode step uses other kernels
than the prefill chunk that a later prompt runs over the same tokens. A
response's tip block key is the anchor key of its prompt. `cached_tokens`
counts only restored tokens.

## Metadata and retention

A dedicated thread owns the bundled SQLite connection in WAL mode with
`synchronous=NORMAL`. The daemon holds an exclusive process-owner `flock` lock
in the `<database>.owner` sidecar file beside the database. A second thread
opens the same canonical database path read-only and checks that it found the
writer's file in WAL mode. Cache probes read history there, so they never
wait behind a write. The reader closes before the writer, which closes last
and checkpoints the log. A completed child
extends retention for the ancestors it needs. An expired or missing parent
causes a continuation error.
Temporary response history lives in memory for the WebSocket lifetime and
has no SQLite row. KV blocks and recurrent anchors never use SQLite.

Job completion and its asset commit in one transaction. Assets expire
with their job. Active jobs are excluded from TTL collection. Startup marks
jobs interrupted by a previous process exit as failed. Cache eviction can
remove rebuildable segments independently of metadata retention.
