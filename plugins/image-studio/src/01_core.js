const EMPTY_PROMPT_MESSAGE = "Enter a prompt or choose a slot with words"

const MAX_SLOT_DEPTH = 4
const MAX_IMAGES = 16
const NONE = ""
const COLLECTIONS = ["slots", "adapters", "blocks", "recipes", "subjects", "workbench"]
const EMPTY_RECIPE = { id: null, name: "Untitled", slots: [], defaults: {}, params: {} }
function fail(message) { throw new Error(message) }
function clone(value) { return JSON.parse(JSON.stringify(value)) }
function owns(value, key) { return Object.prototype.hasOwnProperty.call(value, key) }
function same(a, b) {
  if (a === b) return true
  if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b)) return false
  const keys = Object.keys(a)
  return keys.length === Object.keys(b).length && keys.every(key => owns(b, key) && same(a[key], b[key]))
}
function dict(value) { return Object.assign(Object.create(null), value) }
function utf8Size(value) {
  let size = value.length
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i)
    if (c < 0x80) continue
    size += c < 0x800 ? 1 : 2
    if (c >= 0xd800 && c <= 0xdbff && (value.charCodeAt(i + 1) & 0xfc00) === 0xdc00) i++
  }
  return size
}
function draftKey(id) { return `draft-${id ?? "-untitled"}` }
function activeRecipe(data) {
  const id = data.workbench?.stage ? data.workbench.stage.value?.active_recipe_id : data.workbench?.active?.value?.recipe_id
  return (id == null ? null : data.recipes[id]?.value) ?? EMPTY_RECIPE
}
function idOf(value) {
  if (typeof value !== "string" || !/^[a-z0-9][a-z0-9_-]{0,57}$/.test(value)) fail(`Invalid id '${value}'`)
  return value
}
function slug(value) {
  if (typeof value !== "string" || !value.trim()) fail("Enter a name")
  return value.normalize("NFKD").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 58) || "item"
}
function freshId(base, occupied) {
  if (!occupied(base)) return base
  for (let number = 2; ; number++) {
    const suffix = `-${number}`
    const id = base.slice(0, 58 - suffix.length) + suffix
    if (!occupied(id)) return id
  }
}
function text(value, label) {
  if (typeof value !== "string" || !value.trim()) fail(`${label} is required`)
  return value.trim()
}
function normalizedPath(path) {
  return text(path, "Path").split("/").map(segment => segment.trim()).join(" / ").toLowerCase()
}
function choose(path, candidates, kind) {
  const name = normalizedPath(path)
  const exact = candidates.filter(candidate => candidate.key === path)
  const full = candidates.filter(candidate => normalizedPath(candidate.path) === name)
  const short = candidates.filter(candidate => [candidate.id, candidate.label, ...(candidate.aliases ?? [])]
    .some(alias => alias && normalizedPath(alias) === name))
  const hits = exact.length ? exact : full.length ? full : short
  if (hits.length === 1) return hits[0]
  const options = (hits.length ? hits : candidates).map(candidate => `'${candidate.path}'`)
  fail(`${hits.length ? "Ambiguous" : "Unknown"} ${kind} '${path}'${options.length ? `: choose ${options.join(" or ")}` : ""}`)
}
function documents(data, collection) {
  return Object.entries(data[collection] ?? {}).map(([id, doc]) => {
    const label = doc.value.name ?? doc.value.label ?? id
    const path = collection === "subjects" ? subjectDisplay(doc.value) : label
    const aliases = [doc.value.file, ...(doc.value.aliases ?? [])].filter(Boolean)
    if (collection === "subjects" && doc.value.series) aliases.push(path)
    return { id, key: id, label, path, doc, aliases }
  })
}
function recipeByName(data, name) {
  return name == null || name === "-untitled" ? EMPTY_RECIPE : choose(name, documents(data, "recipes"), "recipe").doc.value
}
function mountId(mount) { return mount.mount_id ?? mount.slot_id }
function mountLabel(data, mount) { return mount.label ?? data.slots[mount.slot_id]?.value.label ?? mount.slot_id }
function childPath(path, item, mount) { return `${path}=${item.id}/${mountId(mount)}` }
function selection(slot, mount, raw, title, data = null) {
  return selectSlotEntries(slot, mount, raw, title, data).map(entry => entry.item)
}
function defaultsFor(recipe, slot, mount, path) {
  return (!mount.pinned ? recipe.defaults?.[path] : null) ?? mount.default ?? slot.default ?? []
}
function fileName(file) {
  file = text(file, "Adapter file").replace(/\\/g, "/")
  if (file.startsWith("/") || file.includes(":") || file.split("/").includes("..")) fail(`Invalid adapter file '${file}'`)
  const normalized = file.split("/").filter(part => part && part !== ".").join("/")
  if (!normalized) fail("Adapter file is required")
  return normalized
}
function models(catalog, kind = "image") {
  return catalog.models.filter(model => (model.kind ?? model.type ?? "image") === kind)
}
function modelById(catalog, id) { return models(catalog).find(row => row.id === id) }
function addTo(map, key, item) {
  if (map.has(key)) map.get(key).push(item)
  else map.set(key, [item])
}
function indexLoras(catalog) {
  const byModelFile = new Map()
  const byFile = new Map()
  for (const item of catalog.loras ?? []) {
    const file = fileName(item.name ?? item.file)
    const key = `${item.model ?? ""}\0${file}`
    if (!byModelFile.has(key)) byModelFile.set(key, item)
    addTo(byFile, file, item)
  }
  return { byModelFile, byFile }
}
function findCatalogLora(catalog, file, model) {
  const { byModelFile, byFile } = indexLoras(catalog)
  const exact = model && byModelFile.get(`${model}\0${file}`) || byModelFile.get(`\0${file}`)
  if (exact) return exact
  const first = byFile.get(file)?.[0]
  return !model || !first?.model ? first : undefined
}
function profileFor(data, catalog, file, model) {
  const entry = resolveAdapterEntry(data, file, model)
  const resolvedFile = entry ? (entry.file || entry.id) : file
  const adapter = resolvedFile ? findCatalogLora(catalog, resolvedFile, model) : undefined
  return profileOf(resolvedFile, entry, adapter)
}
// A file without a profile reads as one with its own name, scale 1 and the file's trigger words.
function profileOf(file, entry, adapter) {
  if (entry) return { entry, adapter }
  const words = adapter?.trigger_words ?? []
  return {
    adapter,
    entry: {
      file, label: file, default_scale: 1, recommended_scale: null, aliases: [], subject_ids: [],
      default_sets: words.length ? ["default"] : [],
      prompt_sets: words.length ? [{ id: "default", label: "File triggers", positive: words.join(", ") }] : [],
    },
  }
}
function payloadOf(value) {
  return {
    positive: value.positive ?? "", negative: value.negative ?? "", loras: value.loras ?? [],
    blocks: value.blocks ?? [], after_positive: value.after_positive ?? "",
  }
}
// The fields that differ between an item and its words in an image. An older image stores no bindings and no tail.
function payloadChanges(live, stored) {
  const [now, was] = [payloadOf(live), payloadOf(stored ?? {})]
  return Object.keys(now).filter(key => (stored?.[key] != null || !["blocks", "after_positive"].includes(key)) && !same(now[key], was[key]))
}
function splitClauses(source) {
  const close = { "(": ")", "[": "]", "{": "}", '"': '"' }
  const stack = []
  const clauses = []
  let start = 0
  let escaped = false
  for (let index = 0; index < source.length; index++) {
    const char = source[index]
    if (escaped) { escaped = false; continue }
    if (char === "\\") { escaped = true; continue }
    const end = stack[stack.length - 1]
    if (end === char) stack.pop()
    else if (end !== '"' && owns(close, char)) stack.push(close[char])
    else if (!stack.length && (char === "," || char === "\n")) {
      const clause = source.slice(start, index).trim()
      if (clause) clauses.push(clause)
      start = index + 1
    }
  }
  const last = source.slice(start).trim()
  if (last) clauses.push(last)
  return clauses
}
function issue(message, pointer = "", severity = "warning", action = null) {
  return { severity, pointer, message, action }
}
function slotMatchesModel(slot, model) {
  return !slot.model_families?.length || !model || slot.model_families.includes(model.family ?? model.id)
}
function optionalText(value, label) {
  return value == null ? "" : typeof value === "string" ? value : fail(`${label} must be text`)
}
function integer(value, min, max, label) {
  if (!Number.isSafeInteger(value) || value < min || value > max) fail(`${label} must be an integer from ${min} to ${max}`)
  return value
}
function seed(value) { return integer(value, 0, Number.MAX_SAFE_INTEGER, "Seed") }
function count(value) { return integer(value ?? 1, 1, MAX_IMAGES, "Images") }
function usesPixels({ size_mode, width, height }) {
  return size_mode == null ? width != null || height != null : ["pixels", "custom"].includes(size_mode)
}
function imageSize(params, model) {
  if (usesPixels(params)) {
    return {
      mode: "exact",
      width: integer(params.width ?? model?.defaults?.width ?? 1024, 1, 0xffffffff, "Width"),
      height: integer(params.height ?? model?.defaults?.height ?? 1024, 1, 0xffffffff, "Height"),
    }
  }
  if (params.aspect != null) {
    const match = /^(\d+):(\d+)$/.exec(params.aspect)
    if (!match) fail("Use an aspect such as 3:4")
    return {
      mode: "aspect_preset", num: integer(Number(match[1]), 1, 65535, "Aspect width"),
      den: integer(Number(match[2]), 1, 65535, "Aspect height"),
      max_side: integer(params.max_side ?? 1024, 1, 0xffffffff, "Maximum side"),
    }
  }
  return undefined
}
function assignFields(current, patch, fields) {
  for (const key of fields) if (owns(patch, key)) current[key] = patch[key]
  return current
}
function normalizeBindings(bindings = []) {
  if (!Array.isArray(bindings)) fail("Adapters must be a list")
  return bindings.map(binding => {
    if (typeof binding === "object") rejectUnknownKeys(binding, NESTED_FIELDS["adapter binding"], "adapter binding")
    if (binding.scale != null && !Number.isFinite(binding.scale)) fail("Adapter scale must be a number")
    if (binding.use_sets != null && (!Array.isArray(binding.use_sets) || binding.use_sets.some(id => typeof id !== "string"))) {
      fail("Adapter word groups must be a list of names")
    }
    const out = { file: fileName(binding.file), scale: binding.scale ?? null, use_sets: binding.use_sets ?? null }
    if (binding.weights != null) out.weights = Boolean(binding.weights)
    else if (binding.enabled != null) out.enabled = Boolean(binding.enabled)
    return out
  })
}
function normalizedPayload(current, patch) {
  const value = assignFields({ ...current }, patch, ["positive", "negative"])
  for (const key of ["positive", "negative"]) {
    if (value[key] != null && typeof value[key] !== "string") fail(`${key} must be text`)
  }
  if (owns(patch, "loras")) value.loras = normalizeBindings(patch.loras)
  return value
}
function mountFrom(input) {
  return assignFields({ slot_id: idOf(input.slot_id) }, input,
    ["mount_id", "label", "allow_none", "none_label", "default", "after_prompt", "pinned"])
}
function itemPaths(data, recipe) {
  const paths = []
  function walk(mount, key, names, ancestors) {
    const doc = data.slots[mount.slot_id]
    if (!doc || ancestors.has(mount.slot_id) || ancestors.size >= MAX_SLOT_DEPTH) return
    const slot = doc.value
    const label = mount.label ?? slot.label
    const path = [...names, label].join(" / ")
    const branch = new Set(ancestors).add(slot.id)
    paths.push({ type: "slot", id: slot.id, key, label, path, doc, mount })
    for (const entry of effectiveSlotItems(data, slot)) {
      const item = entry.item
      const itemPath = `${path} / ${item.label}`
      if (!entry.is_included) {
        paths.push({ type: "item", id: item.id, key: `${key}=${item.id}`, label: item.label, path: itemPath, doc, item })
      }
      for (const child of item.slots ?? []) walk(child, childPath(key, item, child), [...names, label, item.label], branch)
    }
  }
  function walkBlock(blockId, scopePrefix, names, seenBlocks) {
    const block = data.blocks?.[blockId]?.value
    if (!block || seenBlocks.has(blockId) || seenBlocks.size >= MAX_SLOT_DEPTH) return
    const nextSeen = new Set(seenBlocks).add(blockId)
    const nextPrefix = scopePrefix ? `${scopePrefix}${block.id}/` : `@${block.id}/`
    const nextNames = [...names, block.name]
    for (const node of blockSequence(block)) {
      if (node.kind === "slot") walk(node, `${nextPrefix}${mountId(node)}`, nextNames, new Set())
      else if (node.kind === "block") walkBlock(node.block_id, nextPrefix, nextNames, nextSeen)
    }
  }
  if (recipe) {
    for (const node of recipeSequence(recipe)) {
      if (node.kind === "slot") walk(node, mountId(node), [], new Set())
      else if (node.kind === "block") walkBlock(node.block_id, "", [], new Set())
    }
    for (const autoMount of autoAttachMounts(data, recipe, null)) {
      walk(autoMount, mountId(autoMount), [], new Set())
    }
  } else {
    for (const doc of Object.values(data.slots)) {
      if (doc.value.shared) walk({ slot_id: doc.value.id }, doc.value.id, [], new Set())
    }
  }
  return paths
}
function targetPaths(data, recipe, kind) {
  const all = itemPaths(data)
  const contextual = recipe ? itemPaths(data, recipe) : []
  const entries = [...contextual, ...all].filter(row => row.type === kind)
  const unique = new Map()
  for (const row of entries) {
    const key = `${row.key}\0${row.doc.value.id}`
    if (!unique.has(key)) unique.set(key, row)
  }
  return [...unique.values()]
}
function assetPath(data, path, target, recipe) {
  if (target === "recipe") return choose(path, documents(data, "recipes"), "recipe")
  if (target === "adapter") return choose(path, documents(data, "adapters"), "adapter")
  if (target === "block") return choose(path, documents(data, "blocks"), "part")
  if (target === "subject") return choose(path, documents(data, "subjects"), "subject")
  if (target === "slot" && data.slots[path]) {
    const doc = data.slots[path]
    return { id: path, key: path, label: doc.value.label, path: doc.value.label, doc }
  }
  if (target === "item" && typeof path === "string") {
    const [slotId, itemId] = path.split("=")
    const doc = data.slots[slotId]
    const item = path.split("=").length === 2 && doc?.value.items.find(item => item.id === itemId)
    if (item) return { id: item.id, key: path, label: item.label, path: `${doc.value.label} / ${item.label}`, doc, item }
  }
  return choose(path, targetPaths(data, recipe, target), target)
}
// An asset by its path, or null when no asset has it. A path that fits several assets fails.
function findAsset(data, path, target, recipe) {
  try { return assetPath(data, path, target, recipe) } catch (error) {
    if (error.message.startsWith("Ambiguous")) throw error
    return null
  }
}
function findOrCreate(data, input, collection, name) {
  const candidates = documents(data, collection)
  const path = input ?? name
  const normalized = normalizedPath(path)
  const matches = candidates.filter(row => row.key === path || normalizedPath(row.label) === normalized
    || row.aliases.some(alias => alias && normalizedPath(alias) === normalized))
  if (matches.length) return choose(path, matches, collection.slice(0, -1))
  if (!name) return choose(path, candidates, collection.slice(0, -1))
  const id = freshId(/^[a-z0-9][a-z0-9_-]{0,57}$/.test(path) ? path : slug(name), id => owns(data[collection], id))
  return { id, path: name, doc: null }
}
function checkMounts(data, mounts, recipe, owner = null, ancestors = [], parent = "") {
  if (!Array.isArray(mounts)) fail("Slots must be a list")
  const ids = new Set()
  for (const mount of mounts) {
    const id = idOf(mountId(mount))
    if (ids.has(id)) fail(`Duplicate mount '${id}'`)
    ids.add(id)
    const path = parent ? `${parent}/${id}` : id
    const child = data.slots[mount.slot_id]?.value
    if (!child) fail(`Slot '${mount.slot_id}' does not exist`)
    if (!child.shared && !same(owner, child.owner)) fail(`Private slot '${child.label}' belongs to another item`)
    if (ancestors.includes(child.id)) fail(`Slot cycle at '${path}'`)
    if (ancestors.length >= MAX_SLOT_DEPTH) fail(`Slot '${path}' exceeds ${MAX_SLOT_DEPTH} levels`)
    if (owner && mount.after_prompt) fail("Only recipe slots can appear after the prompt")
    const defaults = selection(child, mount, defaultsFor(recipe, child, mount, path), path, data)
    if (mount.pinned && !defaults.length) fail(`Pinned slot '${path}' needs a default`)
    for (const item of child.items) {
      checkMounts(data, item.slots ?? [], recipe, { slot_id: child.id, item_id: item.id },
        [...ancestors, child.id], `${path}=${item.id}`)
    }
  }
}
function checkGraph(data) {
  for (const [id, { value: slot }] of Object.entries(data.slots)) {
    if (!["single", "multi"].includes(slot.selection)) fail(`Invalid selection mode for '${id}'`)
    if (!slot.shared && !data.slots[slot.owner?.slot_id]?.value.items.some(item =>
      item.id === slot.owner?.item_id && item.slots?.some(mount => mount.slot_id === id))) fail(`Private slot '${id}' needs an owner`)
    const keys = new Set(slot.items.map(item => idOf(item.id)))
    if (keys.size !== slot.items.length) fail(`Duplicate items in '${id}'`)
    checkIncludeSlots(data, slot)
    checkAutoAttach(slot)
    selection(slot, {}, slot.default, slot.label, data)
    for (const item of slot.items) {
      checkItemBlocks(data, item)
      checkMounts(data, item.slots ?? [], EMPTY_RECIPE, { slot_id: id, item_id: item.id }, [id], `${id}=${item.id}`)
    }
  }
  for (const id of Object.keys(data.blocks ?? {})) checkBlockGraph(data, id, [])
  for (const { value: recipe } of Object.values(data.recipes)) {
    const mounts = []
    const blockIds = new Set()
    let runPrompts = 0
    let overlayAnchors = 0
    for (const node of recipeSequence(recipe)) {
      if (node.kind === "run_prompt" && ++runPrompts > 1) fail("Recipe order can contain at most one 'This run' node")
      if (node.kind === "overlays" && ++overlayAnchors > 1) fail("Recipe order can contain at most one 'Parts from Create' node")
      if (node.kind === "block") {
        if (blockIds.has(node.block_id)) fail(`Duplicate part '${node.block_id}' in recipe order`)
        blockIds.add(node.block_id)
        checkBlockGraph(data, node.block_id, [])
      } else if (node.kind === "slot") mounts.push(node)
    }
    checkMounts(data, mounts, recipe)
    const paths = new Map(itemPaths(data, recipe).filter(entry => entry.type === "slot").map(entry => [entry.key, entry]))
    for (const [path, selected] of Object.entries(recipe.defaults ?? {})) {
      const entry = paths.get(path)
      if (!entry) fail(`Unknown default path '${path}'`)
      if (entry.mount.pinned) fail(`Slot '${path}' is pinned`)
      selection(entry.doc.value, entry.mount, selected, path, data)
    }
  }
  checkSubjectGraph(data)
}

const MAX_BATCH_BYTES = 1024 * 1024
const MAX_RECORD_BYTES = 60 * 1024
const UNDO_TOO_LARGE = "Too large to store undo snapshot. This change cannot be undone."
function checkDocBatch(ops, action = "Change") {
  if (ops.length > 64) fail(`${action} affects ${ops.length} documents. The atomic limit is 64.`)
  let size = 0
  for (const op of ops) {
    const bytes = utf8Size(JSON.stringify(op.value ?? null))
    if (bytes > 256 * 1024) fail(`Document '${op.collection}/${op.key}' exceeds 256 KiB`)
    size += bytes
  }
  if (size > MAX_BATCH_BYTES) fail(`${action} requires ${size} bytes. The atomic limit is 1 MiB.`)
}
function changeRecords(batchId, path, lines, caller, undoOps, now) {
  const record = payload => ({ stream: "changes", entity_id: batchId, ts_ms: now, payload })
  const header = { type: "change", batch_id: batchId, path, diff_lines: lines, caller }
  if (utf8Size(JSON.stringify({ ...header, undo_ops: undoOps })) <= MAX_RECORD_BYTES) {
    return [record({ ...header, undo_ops: undoOps })]
  }
  // The encoded snapshot can contain a single document larger than a record.
  const serialized = JSON.stringify(undoOps)
  const chunks = []
  let start = 0
  while (start < serialized.length && chunks.length < 63) {
    let end = Math.min(start + 10000, serialized.length)
    const last = serialized.charCodeAt(end - 1)
    if (end < serialized.length && last >= 0xd800 && last <= 0xdbff) end--
    const payload = { type: "undo_chunk", batch_id: batchId, index: chunks.length, data: serialized.slice(start, end) }
    if (utf8Size(JSON.stringify(payload)) > MAX_RECORD_BYTES) break
    chunks.push(record(payload))
    start = end
  }
  const frameBytes = utf8Size(JSON.stringify(chunks)) + utf8Size(JSON.stringify(header))
  if (start < serialized.length || utf8Size(JSON.stringify(header)) > MAX_RECORD_BYTES || frameBytes > 1900000) {
    return null
  }
  return [...chunks, record({ ...header, chunk_count: chunks.length })]
}
function checkUndoSnapshot(mutation, change) {
  const reservedId = "0".repeat(48)
  const records = changeRecords(reservedId, change.path, change.lines, "agent", mutation.undoOps(), Number.MAX_SAFE_INTEGER)
  if (!records) fail(UNDO_TOO_LARGE)
}
function randomSeed(random = Math.random) {
  return Math.floor(random() * 0x200000) * 0x100000000 + Math.floor(random() * 0x100000000)
}

const RPC = { next: 0, pending: new Map() }
function emit(frame) { host.send(JSON.stringify({ jsonrpc: "2.0", ...frame })) }
function rpc(method, params) { return { method, params } }
function publish(entity_id, state = {}) { return rpc("state.publish", { entity_id, state }) }
function drive(iterator, done, value, error) {
  try {
    const step = error ? iterator.throw(new Error(error.message)) : iterator.next(value)
    if (step.done) return done(step.value)
    const id = `studio-${nextSerial()}`
    RPC.pending.set(id, (reply, failure) => drive(iterator, done, reply, failure))
    emit({ id, ...step.value })
  } catch (error) {
    done({ content: error.message, is_error: true })
  }
}
function nextSerial() { return ++RPC.next }

function acceptReply(id, result, error) {
  const callback = RPC.pending.get(id)
  RPC.pending.delete(id)
  callback?.(result, error)
}

// Tools and view projections use the domain values and host RPCs above.
const documentRpc = (method, args) => rpc(`docs.${method}`, { scope: "user", ...args })

function checkBatchedOps(ops, action = "Change", chunked = false) {
  if (chunked && ops.length > 64) {
    for (let i = 0; i < ops.length; i += 64) checkDocBatch(ops.slice(i, i + 64), action)
    return
  }
  checkDocBatch(ops, action)
}
function* writeBatch(ops, chunked) {
  if (!chunked || ops.length <= 64) return yield documentRpc("batch", { ops })
  let result = []
  for (let i = 0; i < ops.length; i += 64) result = result.concat(yield documentRpc("batch", { ops: ops.slice(i, i + 64) }))
  return result
}
function* commit(mutation, change, caller, log = true) {
  const ops = mutation.operations()
  if (!ops.length) return { content: "No changes" }
  checkBatchedOps(ops, change.relink ? "Relink" : "Change", Boolean(change.chunked))
  const now = Date.now()
  const batchId = `${now}-${nextSerial()}-${Math.floor(Math.random() * 0x100000000)}`
  const makeRecords = result => changeRecords(batchId, change.path, change.lines, caller, mutation.undoOps(result), now)
  // Prepare with the longest safe revision before writing. A recreated document
  // may have a tombstone revision that the read interface does not return.
  if (log) checkUndoSnapshot(mutation, change)
  const result = yield* executeDocBatch(ops, Boolean(change.chunked), mutation)
  const lines = [...change.lines]
  if (log) {
    try {
      const records = makeRecords(result)
      yield rpc("records.append", { records })
    } catch {
      lines.push("Saved, but undo entry could not be recorded.")
    }
  }
  return { content: lines.join("\n") }
}
function* readRecords(query = {}) {
  return yield rpc("records.query", { stream: "changes", limit: 64, ...query })
}
function* findChange(changeId) {
  let beforeId
  for (;;) {
    const page = yield* readRecords({ before_id: beforeId })
    const entry = page.find(row => row.id === changeId)
    if (entry) return entry
    if (!page.length || page[page.length - 1].id < changeId) fail(`Change ${changeId} is unavailable`)
    beforeId = page[page.length - 1].id
  }
}
function* undoChange(data, changeId, caller) {
  integer(changeId, 1, Number.MAX_SAFE_INTEGER, "Change id")
  const record = yield* findChange(changeId)
  const entry = record.payload
  if (entry.type !== "change" || entry.undo_unavailable) fail(entry.undo_unavailable ?? "Choose a change to undo")
  const history = yield* readRecords({ entity_id: entry.batch_id, limit: 128 })
  if (history.some(row => row.payload.undone_of === changeId)) fail("This change was already undone")
  let inverse = entry.undo_ops
  if (!inverse) {
    const chunks = history.filter(row => row.payload.type === "undo_chunk").sort((a, b) => a.payload.index - b.payload.index)
    if (chunks.length !== entry.chunk_count || chunks.some((row, index) => row.payload.index !== index)) fail("Undo snapshot has expired")
    inverse = JSON.parse(chunks.map(row => row.payload.data).join(""))
  }
  const ops = inverse.map(inverse => {
    const { collection, key } = inverse.doc_ref
    const doc = data[collection][key]
    const stale = () => fail("Changed again since then. Inspect its page.")
    if (doc && doc.rev !== inverse.expected_after_rev) stale()
    let value
    if (inverse.kind === "put_doc") value = inverse.prev_value
    else {
      if (!doc) stale()
      const slot = doc.value
      const items = slot.items.filter(item => item.id !== inverse.item_id)
      if (inverse.kind === "put_item") items.splice(inverse.prev_index, 0, inverse.prev_item)
      value = { ...slot, items, default: inverse.reset_defaults ?? slot.default }
    }
    if (value == null) delete data[collection][key]
    else data[collection][key] = { rev: inverse.expected_after_rev + 1, value }
    return { collection, key, expected_rev: inverse.expected_after_rev,
      ...(value == null ? { op: "delete" } : { op: "put", value }),
    }
  })
  checkGraph(data)
  const ordered = ops.length > 64
    ? [...ops.filter(op => op.collection === "subjects" && op.op === "put"),
      ...ops.filter(op => !(op.collection === "subjects" && op.op === "put"))]
    : ops
  checkBatchedOps(ordered, "Undo", true)
  try {
    yield* writeBatch(ordered, true)
  } catch (error) {
    invalidateStudioIndex()
    if (isRevisionConflict(error)) fail("Changed again since then. Inspect its page.")
    throw error
  }
  invalidateStudioIndex()
  try {
    yield rpc("records.append", { records: [{
      stream: "changes", entity_id: entry.batch_id, ts_ms: Date.now(),
      payload: { type: "undone", undone_of: changeId, path: entry.path, caller },
    }] })
  } catch {
    return { content: `Undo ${entry.path}\nSaved, but undo entry could not be recorded.` }
  }
  return { content: `Undo ${entry.path}` }
}

function isRevisionConflict(error) {
  return typeof error?.message === "string" && error.message.includes("revision changed")
}
function* withCasRetry(run) {
  for (let attempt = 0; ; attempt++) {
    const data = yield* assets()
    try {
      return yield* run(data)
    } catch (error) {
      if (isRevisionConflict(error)) {
        invalidateStudioIndex()
        if (attempt < 2) continue
        fail("Another edit just saved. Try again.")
      }
      throw error
    }
  }
}
