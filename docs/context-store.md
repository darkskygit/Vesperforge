# Context store

The metadata database stores authoritative response history, image job states
and assets. The cache stores rebuildable model state. A response has a parent
ID, input, committed output, server-issued replay segments and an optional
tip block key. A missing cache tip permits reconstruction from history.

## Cache identities and persistence

A block key covers the parent identity and committed model state. Execution
cohort boundaries do not participate in the key. Cache rows and recurrent
anchors use self-describing append-only 256 MiB segments. The segment
commits with a tail marker. Startup rebuilds the index from committed
headers and tails.

At a device fence, the owner may copy committed rows into a 512 MiB
page-aligned write-behind ring. The writer coalesces at least 4 MiB of
data for uncached vectored writes and computes SHA-256 checksums (or
HMAC-SHA256 for encrypted ephemeral segments). A block
becomes durable after its write completes. If the ring is full, the owner
skips capture and continues inference.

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
than one payload splits into parts keyed by part index. The key domain covers
a weights fingerprint, the prefill precision plan, the prefill chunk schedule
and whether the MTP head runs.

A prefill captures a snapshot at the start of its last chunk. A later prompt
restores the deepest snapshot that ends at one of its own chunk boundaries and
prefills the rest. Both runs then evaluate the same chunks, so the restored
output equals a prefill from zero bit for bit. Decoded rows never enter a
snapshot, because a decode step uses other kernels than the prefill chunk
that a later prompt runs over the same tokens. A response's tip block key is
the anchor key of its prompt. `cached_tokens` counts only restored tokens.

## Metadata and retention

A dedicated thread owns the bundled SQLite connection in WAL mode with
`synchronous=NORMAL`. The daemon holds an exclusive process-owner lock in
a sidecar file beside the database. A completed child extends retention for the ancestors
it needs. An expired or missing parent causes a continuation error.
Temporary response history lives in memory for the WebSocket lifetime and
has no SQLite row. KV blocks and recurrent anchors never use SQLite.

Job completion and its asset commit in one transaction. Assets expire
with their job. Active jobs are excluded from TTL collection. Startup marks
jobs interrupted by a previous process exit as failed. Cache eviction can
remove rebuildable segments independently of metadata retention.
