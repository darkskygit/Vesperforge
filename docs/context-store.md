# Context store

The metadata database stores authoritative response history, image job states
and assets. The cache stores rebuildable model state. A response has a parent
ID, input, committed output, server-issued replay segments and an optional
tip block key. A missing cache tip permits reconstruction from history.

## Cache identities and persistence

A block key covers the parent identity and committed model state. Execution
cohort boundaries do not participate in the key. When `context_store_dir` is
configured (unset by default in `vesperforge serve`), cache rows and recurrent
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

## Memory store

Without `context_store_dir`, `vesperforge serve` keeps snapshot records in a
bounded memory store. `context_memory_max_bytes` sets its limit
(`--context-cache-memory-gib N` in the CLI). Unset, the limit is one eighth of
host memory, at most 16 GiB, and zero on hosts below 24 GiB. Zero turns the
store off, which behaves exactly like a server without any snapshots. With
`context_store_dir`, the server keeps only the disk segments.

The memory store uses the same keys, block chains, anchor parts, ragged prefix
records and restore paths as the disk store, so a restore matches a prefill
from zero bit for bit. Each record is its own allocation. A capture writes the
record directly, without a ring or a writer thread, and nothing is allocated
before the first capture. When a record does not fit, the store evicts whole
records in least recently used order by bytes, but never a record of the chain
that the capture extends. A capture stores an anchor with its metadata and
parts at once, and only while every block of its chain is still stored. Reads
leave the order alone. A probe hit, a restore or a capture refreshes its chain.
Older anchors go first when the chain has a newer snapshot and a fallback.
Early shared prefix anchors and the deepest canonical anchor used by a ragged
chain stay with their blocks. Eviction then works from the deepest remaining
record toward the root, with each anchor just before the block it ends on. A lease
keeps an evicted record readable until the lease ends, and its bytes count as
freed only then. A prefill
exports each record at most once. When the store evicts one of its records or a
record does not fit, the lane stops capturing until its prefill restarts, so a
prompt longer than the limit never copies its chain again and again. A record larger than the limit, or any failed
allocation, skips the capture and inference continues. The limit is never part
of the startup memory budget.

Snapshot records are the cheapest memory in the process after the MLX
allocator cache. When only host memory blocks admission, the engine first
releases any retired batch state, synchronizes current-thread device streams
and clears idle MLX allocator buffers when no external lanes or model loads are
in flight, then samples the host again. A 1 s cooldown bounds repeated cache
clears and resets when a lane grant, L1 eviction, L2 eviction or failed load
frees device memory. If the new sample still lacks headroom, the engine pauses
new snapshot captures, reclaims records by the remaining shortfall and prefers
a live OS resample over logical byte addition. Captures resume only after host
memory is at or above the reserve, no queued waiter is blocked on host memory
and XNU pressure is normal. A pressure warning with the reserve still free
keeps the records and only stops new captures. Critical pressure clears them
all, then the device cache, before it evicts a model. The low watermark and a
device table eviction also clear them. A model load clears the store, and a
model unload drops the records that model wrote. `/metrics` reports
`vf_context_memory_bytes`, `vf_context_memory_limit_bytes`,
`vf_context_memory_records`, `vf_context_memory_hits_total` and
`vf_context_memory_evictions_total`.

A temporary scope (`store: false`) writes only its own records, reads both its
own and the shared records, and drops all of its records when its connection
closes. Nothing reaches disk. The store is empty after a restart, and a missing
tip rebuilds its state from the response history.

## Residency and acquisition

Active state is exclusively mutable. Warm state is parked in unified
memory and cold state lives on disk. Acquisition selects the cheapest
valid route for the longest matching prefix. The serving path uses only the
Restore route today, from disk segments or the memory store. The warm routes
are not yet wired into it.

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

A prefill captures a snapshot at the start of its last canonical chunk. In
the first 4,096 tokens, the text engine also keeps anchors where the model's
canonical chunk grid lands on a multiple of 2,048 tokens. Prompts with a
shared prefix can restore from one of those anchors before they diverge.
An `exact` lane reads and writes canonical snapshots only, so a restored
session matches a prefill from zero bit for bit. A DeepSeek-V4.1 chunk can span
several grid steps, and its width does not change the result. An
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
