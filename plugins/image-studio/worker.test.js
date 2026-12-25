// Run the classic scripts in one realm, with a host and exports supplied by the runner.
if (typeof host === "undefined" && typeof require === "function") {
  const { readFileSync } = require("node:fs")
  const { join } = require("node:path")
  const { runInThisContext } = require("node:vm")
  Object.assign(globalThis, { host: {}, exports, print: console.log })
  let seed = 97
  Math.random = () => (seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296
  const manifest = readFileSync(join(__dirname, "plugin.toml"), "utf8")
  const match = manifest.match(/^entries\s*=\s*\[([\s\S]*?)\]/m)
  const entries = match ? [...match[1].matchAll(/"([^"]+)"/g)].map(entry => entry[1]) : ["worker.js"]
  for (const rel of entries) {
    const filename = join(__dirname, rel)
    runInThisContext(readFileSync(filename, "utf8"), { filename })
  }
}

const mockDocBytes = new WeakMap()
const fixture = {
  collections: {},
  sortedKeys: {},
  records: [],
  media: [],
  frames: [],
  calls: [],
  state: {},
  pins: {},
  conflict: false,
  rejectRecords: false,
  countBatches: 0,
  catalog: {},
}
// Every image this suite generates must read back exactly. A key that an older image lacks reads as null.
const storeProvenance = compactProvenance
compactProvenance = provenance => {
  const stored = storeProvenance(provenance)
  const present = value => JSON.parse(JSON.stringify(value, (_, field) => field === null ? undefined : field))
  eq(present(hydrateProvenance(clone(stored))), present(provenance))
  return stored
}
const reports = []
const failures = []
let testCallId = 0
function assert(condition, message = "Assertion failed") {
  if (!condition) throw new Error(message)
}
function eq(actual, expected) {
  assert(same(actual, expected), `Expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}
function raises(fn, pattern) {
  try { fn() } catch (error) {
    assert(pattern.test(error.message), error.message)
    return
  }
  assert(false, `Expected ${pattern}`)
}
function test(name, action) {
  reports.push(name)
  try {
    action()
    print(`ok ${reports.length} - ${name}`)
  } catch (error) {
    failures.push(name)
    print(`not ok ${reports.length} - ${name}\n${error.stack}`)
  }
}
function reset() {
  fixture.collections = Object.fromEntries(COLLECTIONS.map(collection => [collection, {}]))
  fixture.sortedKeys = {}
  fixture.records = []
  fixture.media = []
  fixture.frames = []
  fixture.calls = []
  fixture.state = {}
  fixture.pins = {}
  fixture.conflict = false
  fixture.conflictsRemaining = 0
  fixture.beforeBatch = null
  fixture.rejectRecords = false
  fixture.planIssues = null
  fixture.httpHandler = null
  fixture.catalogError = false
  fixture.pagedDocs = false
  fixture.countBatches = 0
  shownDetail = null
  adapterLookup = null
  shownImage = []
  shownImageState = null
  focusedImage = null
  detailErrors = null
  selectedChange = false
  autoSelect = true
  invalidateStudioIndex()
  STAGE_UNDO_RING.length = 0
  fixture.catalog = { models: [
    { id: "image-a", family: "full", kind: "image", default: true, image_capabilities: {
      steps: { default: 24, min: 1, max: 50 }, cfg: { default: 4, min: 0, max: 15 }, samplers: ["euler", "er_sde"],
      supports_negative_prompt: true, supports_loras: true, weights_digest: "weights-1",
    } },
    { id: "image-b", family: "fixed", kind: "image", image_capabilities: {
      steps: { default: 8, min: 8, max: 8, fixed: 8 }, cfg: null, samplers: ["pdd"], supports_negative_prompt: false,
      supports_loras: false, weights_digest: "weights-2",
    } },
    { id: "upscale-a", kind: "upscale" },
  ], loras: [
    { model: "image-a", name: "mix.safetensors", sha256: "lora-1", trigger_words: ["file triggers"] },
    { model: "image-a", name: "raw.safetensors", sha256: "lora-2", trigger_words: ["raw triggers"] },
  ] }
}
function put(collection, key, value, rev = 1) {
  fixture.collections[collection][key] = { value: clone(value), rev }
  delete fixture.sortedKeys[collection]
}
function liveData() {
  return Object.fromEntries(COLLECTIONS.map(collection => [collection,
    dict(Object.fromEntries(Object.entries(fixture.collections[collection]).filter(([,doc]) => doc.value !== null)))]))
}
// The host lists an image by the display fields of its task. An image without them keeps its short fields.
function summaryOf({ ordinal, result, provenance }, display) {
  const { seed, width, height, effective } = result ?? {}
  const short = row => Object.fromEntries(Object.entries(row ?? {}).filter(([, value]) => typeof value !== "object"))
  return { ordinal, result: { seed, width, height, effective },
    provenance: display ?? { ...short(provenance), frozen_request: short(provenance?.frozen_request) } }
}
// The service rejects sampling values that do not belong to the precision, and any precision a model does not declare.
function precisionPlan(request) {
  const caps = fixture.catalog.models.find(model => model.id === request.model)?.image_capabilities
  if (request.operation !== "generate" || caps?.precision === undefined) return {}
  const refuse = field => ({ pointer: `/${field}`, message: `Unsupported ${field}` })
  if (caps.precision == null && owns(request, "precision")) return refuse("precision")
  const mode = caps.precision?.modes.find(mode => mode.name === (request.precision ?? caps.precision.default))
  if (caps.precision && !mode) return refuse("precision")
  const { steps, sampler } = mode ?? { steps: caps.steps.fixed, sampler: caps.samplers[0] }
  if (request.steps != null && request.steps !== steps) return refuse("steps")
  if (request.sampler != null && request.sampler !== sampler) return refuse("sampler")
  return { model: request.model, steps, sampler, cfg: caps.cfg.default, ...(mode ? { precision: mode.name } : {}) }
}
function mock(method, params) {
  if (method === "docs.list") {
    const col = fixture.collections[params.collection]
    if (!fixture.pagedDocs || !params.max_bytes) {
      return Object.fromEntries(Object.entries(col).filter(([, doc]) => doc.value !== null))
    }
    let keys = fixture.sortedKeys[params.collection]
    if (!keys) {
      keys = Object.keys(col).sort(byText)
      fixture.sortedKeys[params.collection] = keys
    }
    let start = 0
    if (params.after_key) {
      let lo = 0, hi = keys.length
      while (lo < hi) {
        const mid = (lo + hi) >> 1
        if (byText(keys[mid], params.after_key) > 0) hi = mid
        else lo = mid + 1
      }
      start = lo
    }
    const items = []
    let bytes = 0, i = start, hasMore = false
    for (; i < keys.length; i++) {
      const key = keys[i], doc = col[key]
      if (!doc || doc.value == null) continue
      let cached = mockDocBytes.get(doc)
      if (!cached || cached[0] !== doc.rev) {
        cached = [doc.rev, utf8Size(JSON.stringify(doc))]
        mockDocBytes.set(doc, cached)
      }
      const size = cached[1] + key.length + 32
      if (items.length && bytes + size > params.max_bytes) { hasMore = true; break }
      items.push({ key, rev: doc.rev, value: doc.value }); bytes += size
    }
    return { items, next_key: hasMore ? items[items.length - 1].key : null }
  }
  if (method === "docs.get") {
    const doc = fixture.collections[params.collection][params.key]
    return doc?.value == null ? null : doc
  }
  if (method === "docs.batch") {
    fixture.countBatches++
    const beforeBatch = fixture.beforeBatch
    fixture.beforeBatch = null
    beforeBatch?.()
    const ops = params.ops
    assert(params.scope === "user")
    assert(ops.length > 0 && ops.length <= 64)
    if (fixture.conflict) throw new Error("plugin document revision changed")
    if (fixture.conflictsRemaining > 0) {
      fixture.conflictsRemaining--
      throw new Error("plugin document revision changed")
    }
    for (const op of ops) {
      const doc = fixture.collections[op.collection][op.key]
      const possible = doc?.value == null && op.op === "put" ? [doc?.rev ?? 0, 0, undefined] : [doc?.rev]
      if (!possible.includes(op.expected_rev)) throw new Error("plugin document revision changed")
    }
    return ops.map(op => {
      const rev = (fixture.collections[op.collection][op.key]?.rev ?? 0) + 1
      const doc = { rev, value: op.op === "put" ? clone(op.value) : null }
      fixture.collections[op.collection][op.key] = doc
      delete fixture.sortedKeys[op.collection]
      return doc
    })
  }
  if (method === "records.append") {
    if (fixture.rejectRecords) throw new Error("record quota")
    for (const record of params.records) {
      assert(utf8Size(JSON.stringify(record.payload)) < 64 * 1024)
      fixture.records.push({ ...record, id: fixture.records.length + 1 })
    }
    return null
  }
  if (method === "records.query") {
    return fixture.records.filter(record => record.id < (params.before_id ?? Infinity) &&
      (!params.entity_id || record.entity_id === params.entity_id)).reverse().slice(0, params.limit)
  }
  if (method === "vf.image.catalog") {
    if (fixture.catalogError) throw new Error("image backend offline")
    return fixture.catalog
  }
  if (method === "vf.image.plan") {
    if (fixture.planIssues?.some(row => row.severity === "error")) return { valid: false, issues: fixture.planIssues }
    const request = params.request
    if (request.steps === 99) return { valid: false, issues: [{ severity: "error", pointer: "/steps", message: "Steps out of range" }] }
    if (request.model === "image-b" && request.loras?.length) {
      return { valid: false, issues: [{ severity: "error", pointer: "/loras", message: "Adapters unsupported" }] }
    }
    const sampling = precisionPlan(request)
    if (sampling.pointer) return { valid: false, issues: [{ severity: "error", ...sampling }] }
    const exact = request.size?.mode === "exact" ? request.size : { width: 1024, height: 1024 }
    return { valid: true, effective: { width: exact.width, height: exact.height, steps: 24, prompt_tokens: 3, ...sampling },
      estimated_memory: { peak_bytes: 1200000000 }, issues: fixture.planIssues ?? [] }
  }
  if (method === "receipts.lookup") {
    const receipt = fixture.media.find(row => (!params.session_uid || row.session_uid === params.session_uid)
      && (!row.task_id || params.include_global && !params.session_uid)
      && row.attachments.some(item => item.meta.ordinal === params.ordinal || item.blob_hash === params.blob_hash))
    const attachment = receipt?.attachments.find(item => item.meta.ordinal === params.ordinal || item.blob_hash === params.blob_hash)
    return { found: Boolean(attachment), receipt, attachment, meta: attachment?.meta }
  }
  if (method === "receipts.list") {
    const splitAt = fixture.receiptSplitAt ?? null
    const afterSlot = params.after_slot != null && params.after_slot !== "" ? Number(String(params.after_slot).replace(/^att-/, "")) : -1
    const beforeTask = params.before_task_id != null
      ? params.before_task_id + (params.after_slot != null ? "\x01" : "")
      : null
    const eligible = fixture.media.filter(row => {
      if (row.task_id) {
        if (!params.include_global || params.session_uid) return false
        if (params.before_ms != null && row.created_ms > params.before_ms) return false
        if (params.before_ms != null && row.created_ms === params.before_ms && beforeTask != null && !(row.task_id < beforeTask)) return false
        return true
      }
      if (params.before_ms != null && row.created_ms > params.before_ms) return false
      if (params.before_ms != null && row.created_ms === params.before_ms && params.before_node_id != null && !(row.call_node_id < params.before_node_id)) return false
      if (params.before_ms == null && params.before_node_id != null && !(row.call_node_id < params.before_node_id)) return false
      return !params.session_uid || row.session_uid === params.session_uid
    })
    const receipts = []
    let next = null
    for (let i = 0; i < eligible.length && receipts.length < (params.limit ?? 64); i++) {
      const row = eligible[i]
      const filtered = row.attachments.filter(item => !params.pinned_only || item.pinned)
        .map(({ display, ...item }) => params.summary ? { ...item, meta: summaryOf(item.meta, display) } : item)
      if (!filtered.length) continue
      const isResume = i === 0 && params.after_slot != null
      const start = isResume ? afterSlot + 1 : 0
      const slice = splitAt && filtered.length - start > splitAt ? filtered.slice(start, start + splitAt) : filtered.slice(start)
      if (!slice.length) continue
      receipts.push({ ...row, attachments: slice })
      if (splitAt && start + slice.length < filtered.length) {
        next = row.task_id
          ? { before_ms: row.created_ms, before_task_id: row.task_id, after_slot: `att-${start + slice.length - 1}` }
          : { before_ms: row.created_ms, before_node_id: row.call_node_id + 1, after_slot: `att-${start + slice.length - 1}` }
        break
      }
    }
    return next ? { receipts, next } : { receipts }
  }
  if (method === "receipts.delete_attachments") {
    const found = params.selectors.map(id => mock("receipts.lookup", id).attachment)
    if (found.some(item => !item || item.pinned)) throw new Error("Kept images cannot be deleted")
    const ordinals = new Set(params.selectors.map(id => id.ordinal))
    for (const row of fixture.media) row.attachments = row.attachments.filter(item => !ordinals.has(item.meta.ordinal))
    return { deleted: found.length }
  }
  if (method === "blobs.pin") {
    fixture.pins[params.blob_hash] = params.pinned
    for (const row of fixture.media) for (const item of row.attachments) {
      if (item.blob_hash === params.blob_hash) item.pinned = params.pinned
    }
    return null
  }
  if (method === "state.publish") {
    const bytes = utf8Size(JSON.stringify(params.state))
    if (bytes > 512 * 1024) throw new Error(`state.${params.entity_id} is ${bytes} bytes`)
    fixture.state[params.entity_id] = params.state
    return null
  }
  if (method === "net.http") {
    if (!fixture.httpHandler) throw new Error("Unexpected net.http call")
    return fixture.httpHandler(params)
  }
  throw new Error(`Unexpected RPC ${method}`)
}
host.send = message => fixture.frames.push(JSON.parse(message))
function drain(pauseBefore = () => false) {
  const responses = {}
  let iterations = 0
  while (fixture.frames.length && !pauseBefore(fixture.frames[0])) {
    assert(++iterations < 1000, "Host requests did not settle")
    const frame = fixture.frames.shift()
    if (!frame.method) {
      responses[frame.id] = frame.result
      continue
    }
    fixture.calls.push(frame)
    let result
    try { result = { result: mock(frame.method, frame.params) } } catch (error) {
      result = { error: { message: error.message } }
    }
    exports.service(clone({ id: frame.id, ...result }))
  }
  return responses
}
function start(tool, args = {}, caller = "agent", sessionUid = null) {
  const id = ++testCallId
  exports.service({ id, method: "tool.call", params: { name: `studio.${tool}`, args, caller, session_uid: sessionUid } })
  return id
}
function call(tool, args = {}, caller = "agent", sessionUid = null) {
  const id = start(tool, args, caller, sessionUid)
  const result = drain()[id]
  assert(result, `Missing result from ${tool}`)
  return result
}
function ok(tool, args, caller, sessionUid = null) {
  const result = call(tool, args, caller, sessionUid)
  assert(!result.is_error, result.content)
  return result
}
function bad(tool, args, pattern, caller, sessionUid = null) {
  const result = call(tool, args, caller, sessionUid)
  assert(result.is_error, `Expected error, got ${JSON.stringify(result)}`)
  assert(pattern.test(result.content), result.content)
}
const gallery = args => ok("query", { op: "gallery", ...args }, "ui")
const collection = (category, args) => ok("query", { op: "collection", category, ...args }, "ui")
const wb = (op, args = {}) => ok("workbench", { op, ...args }, "ui")
const item = (id, label, positive, extra = {}) => ({ id, label, positive, ...extra })
const mount = (slot_id, extra = {}) => ({ slot_id, ...extra })
const testMount = (id, owner, items, extra = {}) => ({
  schema: 1, id, label: id, items, owner, shared: owner == null, default: [items[0].id],
  selection: "single", allow_none: false, ...extra,
})
function composition() {
  reset()
  put("slots", "character", testMount("character", null, [
    item("mira", "Mira", "silver hair", { slots: [mount("mira-outfit")],
      loras: [{ file: "mix.safetensors", scale: 0.7 }] }),
    item("pip", "Pip", "orange ears", { slots: [mount("pip-outfit")] }),
  ], { label: "Character" }))
  put("slots", "mira-outfit", testMount("mira-outfit", { slot_id: "character", item_id: "mira" }, [
    item("coat", "Winter coat", "Wool coat", { slots: [mount("hat")],
      loras: [{ file: "./mix.safetensors", scale: null, use_sets: ["coat","base"] }] }),
    item("cape", "Cape", "velvet cape", { slots: [mount("pin")],
      loras: [{ file: "mix.safetensors", scale: 0.85, use_sets: [] }] }),
    item("shirt", "Shirt", "cotton shirt"),
  ], { label: "Outfit", selection: "multi" }))
  put("slots", "pip-outfit", testMount("pip-outfit", { slot_id: "character", item_id: "pip" }, [
    item("jacket", "Jacket", "rain jacket"),
  ], { label: "Outfit" }))
  put("slots", "hat", testMount("hat", { slot_id: "mira-outfit", item_id: "coat" }, [
    item("on", "On", 'beret, (gold, blue), "scene, long"', { slots: [mount("emblem")] }),
    item("off", "Off", "", { negative: "BERET, frost" }),
  ], { label: "Hat" }))
  put("slots", "emblem", testMount("emblem", { slot_id: "hat", item_id: "on" }, [
    item("star", "Star", "silver star"),
  ], { label: "Emblem" }))
  put("slots", "pin", testMount("pin", { slot_id: "mira-outfit", item_id: "cape" }, [
    item("rose", "Rose", "rose pin"),
  ], { label: "Pin" }))
  put("slots", "scene", testMount("scene", null, [
    item("cafe", "Café", "Rainy café"), item("market", "Night market", "night market"),
  ], { label: "Scene", allow_none: true }))
  put("adapters", "mix", { schema: 1, id: "mix", file: "mix.safetensors", label: "Mix", default_scale: 0.8,
    last_seen_sha256: "lora-1", default_sets: ["base"], prompt_sets: [
      { id: "base", label: "Base", positive: "mira_v2", negative: "short hair" },
      { id: "coat", label: "Coat", positive: "knit texture, SILVER   HAIR" },
    ],
  })
  put("recipes", "portraits", { schema: 1, id: "portraits", name: "Portraits", model: "image-a",
    prefix: { positive: "photo" }, slots: [mount("character"), mount("scene", { after_prompt: true })],
    defaults: {}, suffix_positive: "film grain", params: { aspect: "3:4" },
  })
}
function resolve(picks = {}, extra = {}) {
  const data = liveData()
  const recipe = data.recipes.portraits.value
  const draft = draftWithPicks(data, fixture.catalog, recipe, { ...emptyStage(recipe.id), ...extra }, picks)
  return resolveGeneration(data, fixture.catalog, recipe, draft, { allowEmpty: true })
}
function receiptFrom(item, ordinal = 1284, extra = {}) {
  const hash = ordinal.toString(16).padStart(64, "0")
  const request = item.request
  const row = { call_node_id: ordinal, created_ms: ordinal, session_uid: `session-${ordinal}`, attachments: [{
    blob_hash: hash, mime: "image/png", pinned: false, display: item.display, meta: {
      ordinal, provenance: item.provenance, result: {
        width: 896, height: 1152, seed: request.seed, weights_digest: "weights-1",
        loras: request.loras?.map(layer => ({ name: layer.path, sha256: findCatalogLora(fixture.catalog, layer.path, request.model)?.sha256, scale: layer.scale })) ?? [],
        effective: { model: "image-a", steps: 24, cfg: 4, sampler: "euler" },
        ...extra,
      },
    },
  }] }
  fixture.media.unshift(row)
  return hash
}

test("zero-config generation uses the host request and an exact 53-bit seed", () => {
  reset()
  const out = ok("generate", { prompt: "An empty coast", params: { seed: 9007199254740991 } })
  const items = out.backend_task.items
  eq(items.length, 1)
  eq(items[0].request.seed, Number.MAX_SAFE_INTEGER)
  eq(items[0].request.prompt, "An empty coast")
  eq(out.backend_task.endpoint_path, "/vf/v1/image-jobs")
  bad("generate", { prompt: "Coast", params: { seed: Number.MAX_SAFE_INTEGER + 1 } }, /Seed/)
  bad("generate", {}, /Enter a prompt/)
  bad("generate", { prompt: "Coast", params: { count: 17 } }, /Images/)
})
test("classic service initializes without seeding fixed asset kinds", () => {
  reset()
  exports.service({ id: 0, method: "service.init" })
  eq(drain()[0], { ok: true })
  eq(fixture.state.workbench.recipe_name, "Untitled")
  eq(fixture.state.workbench.summary, "Enter a prompt or choose a slot with words")
  eq(fixture.state.workbench.ready, false)
  eq(fixture.state.workbench.rows, [])
  eq(collection("slots").items, [])
  assert(fixture.calls.every(frame => frame.method !== "docs.batch"))
})
test("the footer shows the only blocker verbatim and counts multiple blockers", () => {
  reset()
  wb("prompt", { value: "Wet pavement" })
  const blockers = [
    { severity: "error", pointer: "/steps", message: "Steps out of range" },
    { severity: "error", pointer: "/cfg", message: "CFG out of range" },
  ]
  for (const [size, summary] of [[1, "Steps out of range"], [2, "2 problems"]]) {
    fixture.planIssues = blockers.slice(0, size)
    wb("refresh")
    eq(fixture.state.workbench.summary, summary)
    eq(fixture.state.workbench.ready, false)
  }
})
test("sampling summary fills omitted planner values from the active model", () => {
  composition()
  wb("refresh")
  fixture.planIssues = [{ severity: "error", pointer: "/steps", message: "Invalid options" }]
  wb("refresh")
})
test("four layers, placement, verbatim segments and multi selection follow definition order", () => {
  composition()
  const result = resolve({ Outfit: ["Cape","Winter coat"] }, { run_positive: "Silver hair\nA long sentence stays intact", run_negative: "BERET" })
  eq(result.request.prompt,
    'photo, silver hair, mira_v2, Wool coat, knit texture, SILVER   HAIR, beret, (gold, blue), "scene, long", silver star, velvet cape, rose pin, Silver hair\nA long sentence stays intact, Rainy café, film grain')
  eq(result.picks.map(row => row.depth), [0,1,2,3,2,0])
  eq(result.rows.filter(row => row.row_kind === "caption" && row.label === "Outfit").map(row => row.value), ["Winter coat","Cape"])
  eq(result.build.filter(row => row.deduped).map(row => row.text), [])
  eq(splitClauses('one [a, b], two {c, d}\nthree "x\\", y", four'), ["one [a, b]","two {c, d}",'three "x\\", y"',"four"])
  eq(result.request.size, { mode: "aspect_preset", num: 3, den: 4, max_side: 1024 })
})
test("pinned slots keep build and summary rows but remove one indentation step", () => {
  composition()
  fixture.collections.recipes.portraits.value.slots[0].pinned = true
  const result = resolve()
  eq(result.rows[0].row_kind, "caption")
  eq(result.rows[1].depth, 0)
  assert(result.build.some(row => row.caption && row.pinned))
  bad("generate", { recipe: "portraits", picks: { Character: "Mira" } }, /pinned/)
  bad("plan", { recipe: "portraits", vary: { target: "Character", values: ["mira","pip"] } }, /pinned/)
  bad("save", { target: "recipe", path: "portraits", recipe: { slots: [mount("character", { pinned: true, default: [] })] } }, /selection|default/)
})
test("duplicate shared mounts resolve by path and report every ambiguous candidate", () => {
  composition()
  fixture.collections.recipes.portraits.value.slots = [
    mount("character", { mount_id: "lead", label: "Lead", pinned: true }),
    mount("character", { mount_id: "companion", label: "Companion", pinned: true, default: ["pip"] }),
  ]
  bad("plan", { recipe: "Portraits", picks: { Outfit: "Cape" } }, /Lead \/ Mira \/ Outfit.*Companion \/ Pip \/ Outfit/)
  const output = ok("generate", { recipe: "Portraits", picks: { "lead=mira/mira-outfit": ["Cape"] }, params: { seed: 5 } })
  assert(output.backend_task.summary_header.includes("Lead · Mira · pinned"))
  assert(output.backend_task.summary_header.includes("Companion · Pip · pinned"))
  assert(output.backend_task.summary_header.includes("Outfit · Cape"))
})
test("A mount exposes its own None option and resolves its custom name", () => {
  composition()
  fixture.collections.recipes.portraits.value.slots[1].none_label = "Not added"
  fixture.collections.recipes.portraits.value.slots[1].default = []
  const result = resolve({ Scene: "not added" })
  const row = result.rows.find(row => row.label === "Scene")
  eq(row.options[0], { value: "", label: "Not added", badge: "default" })
  eq(row.value, "")
  assert(!result.request.prompt.includes("Rainy café"))
})
test("asset writes reject cycles and depth five while read traversal truncates bad data", () => {
  composition()
  const cloneSlot = fixture.collections.slots.scene.value
  bad("save", { target: "item", path: "Scene / Night market", item: { slots: [mount("scene")] } }, /cycle/)
  eq(fixture.collections.slots.scene.value, cloneSlot)
  bad("save", { target: "item", path: "emblem=star", item: { slots: [mount("scene")] } }, /4 levels/)
  fixture.collections.slots.emblem.value.items[0].slots = [mount("scene")]
  assert(resolve().issues.some(row => row.message.includes("cycle or depth")))
  fixture.collections.slots.hat.value.items[0].slots = [mount("character")]
  assert(resolve().issues.some(row => row.message.includes("cycle or depth")))
})
test("picks follow canonical parent paths, sticky stage and save defaults", () => {
  composition()
  put("recipes", "other", { ...fixture.collections.recipes.portraits.value, id: "other", name: "Other" })
  wb("switch", {value:"portraits"})
  wb("set_pick", {path:"Hat",value:"off"})
  wb("set_pick", {path:"Character",value:"pip"})
  wb("switch", {value:"other"})
  wb("prompt", {value:"Only in other"})
  wb("switch", {value:"portraits"})
  eq(fixture.state.workbench.run_positive, "Only in other")
  wb("set_pick", {path:"Character",value:"mira"})
  wb("set_pick", {path:"Hat",value:"off"})
  wb("set_pick", {path:"Character",value:"pip"})
  wb("save")
  eq(fixture.collections.recipes.portraits.value.defaults["character=mira/mira-outfit=coat/hat"], ["off"])
  eq(fixture.collections.workbench.stage.value.picks, {})
  wb("set_pick", {path:"Character",value:"mira"})
  eq(fixture.state.workbench.rows.find(row => row.label === "Hat").value, "off")
  const before = fixture.countBatches
  bad("workbench", {op:"set_pick",path:"Outfit",value:[]}, /Keep at least one.+Outfit/, "ui")
  eq(fixture.countBatches, before)
  eq(fixture.state.workbench.rows.find(row => row.label === "Outfit").value, ["coat"])
  wb("switch", {value:"other"})
  eq(fixture.state.workbench.run_positive, "Only in other")
  wb("switch", {value:"-untitled"})
  wb("prompt", {value:"Untitled prompt"})
  assert(fixture.collections.workbench.stage.value.run_positive === "Untitled prompt")
})
test("adapter vocabulary and strength are independent with three use_sets states", () => {
  composition()
  const base = resolve({ Outfit: ["coat","cape"] })
  eq(base.request.loras, [{ path: "mix.safetensors", scale: 0.85 }])
  assert(base.request.prompt.includes("mira_v2, Wool coat, knit texture"))
  eq(base.adapters[0].active_sets, ["base","coat"])
  eq(base.adapters[0].sources.length, 3)
  const manual = resolve({}, { adapter_overrides: { "mix.safetensors": { scale: 0.2, use_sets: ["coat"] } } })
  eq(manual.request.loras[0].scale, 0.2)
  eq(manual.adapters[0].sources.length, 2)
  assert(!manual.request.prompt.includes("mira_v2") && manual.request.prompt.includes("knit texture"))
  const disabled = resolve({}, { adapter_overrides: { "mix.safetensors": { enabled: false }, "raw.safetensors": {} } })
  eq(disabled.request.loras, [{ path: "raw.safetensors", scale: 1 }])
  assert(disabled.request.prompt.endsWith("raw triggers") && !disabled.request.prompt.includes("mira_v2"))
  const weightsOnly = resolve({}, { adapter_overrides: { "mix.safetensors": { use_sets: [] }, "raw.safetensors": { scale: 0 } } })
  eq(weightsOnly.request.loras, [{ path: "mix.safetensors", scale: 0.7 }])
  eq(weightsOnly.adapters[0].active_sets, [])
})
test("Compare sweeps 2–16 cells, replaces multi selections, shares one seed and checks every unique plan", () => {
  composition()
  const out = ok("generate", { recipe: "portraits", vary: { target: "Outfit", values: [["coat","cape"],["shirt"]] } })
  const rows = out.backend_task.items
  eq(rows.map(row => row.label), ["Winter coat, Cape", "Shirt"])
  eq(rows[0].request.seed, rows[1].request.seed)
  assert(Number.isSafeInteger(rows[0].request.seed))
  eq(rows[0].provenance.group, "Outfit")
  eq(rows[0].provenance.group_meta, ["2 values", `seed ${rows[0].request.seed}`])
  assert(rows[0].request.prompt.includes("rose pin") && !rows[1].request.prompt.includes("rose pin"))
  const sixteen = ok("generate", { recipe: "portraits", vary: { target: "seed", values: Array.from({ length: 16 }, (_, i) => i) } })
  eq(sixteen.backend_task.items.map(item => item.request.seed), Array.from({ length: 16 }, (_, i) => i))
  bad("generate", { recipe: "portraits", vary: { target: "seed", values: [1] } }, /2 to 16/)
  bad("generate", { recipe: "portraits", vary: { target: "seed", values: Array.from({ length: 17 }, (_, i) => i) } }, /2 to 16/)
  bad("generate", { recipe: "portraits", vary: { target: "steps", values: [25,99] } }, /Steps out of range/)
  eq(ok("generate", { recipe:"portraits", vary:{ target:"adapter:mix.safetensors", values:[0,0.6] } }).backend_task.items[0].request.loras, [])
  const alternatives = [
    { target: "cfg", values: [1,2] }, { target: "sampler", values: ["euler","er_sde"] },
    { target: "model", values: ["image-a","image-b"] },
  ]
  for (const vary of alternatives) {
    const result = ok("generate", { prompt:"Compare", vary })
    eq(result.backend_task.items.length, 2)
    eq(result.backend_task.items[0].request.seed, result.backend_task.items[1].request.seed)
  }
})
test("Selection marks compare effective ordered and multi defaults", () => {
  composition()
  fixture.collections.slots["mira-outfit"].value.default = ["coat", "cape"]
  const equal = resolve({ Outfit:["cape", "coat"], Character:"mira" })
  assert(!equal.rows.find(row => row.label === "Outfit").modified)
  assert(choiceTree({name:"Portraits"}, equal.picks).includes("Outfit · Winter coat, Cape · default"))
  const edited = resolve({ Outfit:["cape"] })
  assert(edited.rows.find(row => row.label === "Outfit").modified)
  assert(!choiceTree({name:"Portraits"}, edited.picks).includes("Outfit · Cape · default"))
  wb("switch", {value:"portraits"})
  wb("set_pick", {path:"Outfit",value:["cape"]})
  wb("set_pick", {path:"Outfit",value:["cape","coat"]})
  assert(!fixture.state.workbench.rows.find(row => row.label === "Outfit").modified)
})
test("History reports display paths, human field names and both original words", () => {
  composition()
  const result = ok("save", {target:"item",path:"scene=market",item:{positive:"warm paper lanterns",negative:"flat light"}})
  assert(result.content.includes("Scene / Night market"))
  assert(result.content.includes("- Positive words · night market"))
  assert(result.content.includes("+ Positive words · warm paper lanterns"))
  assert(result.content.includes("+ Negative words · flat light"))
  assert(!result.content.includes('scene=market') && !result.content.includes('"warm'))
  eq(fixture.state.changes[0].caller, "Agent")
  wb("open_change", {value:fixture.state.changes[0].id})
  assert(fixture.state.change.content.split("\n").includes("- Positive words: night market"))
  wb("edit_field", {target:"recipe",id:"portraits",field:"name",value:"Portrait set"})
  eq(fixture.state.changes[0].caller, "You")
  eq(fixture.collections.recipes.portraits.value.name, "Portrait set")
})
test("plan does not mutate data and a fixed model omits unsupported controls", () => {
  reset()
  const plan = ok("plan", {prompt:"Hills",params:{model:"image-b",steps:99}})
  assert(plan.content.includes("Blocked") && plan.content.includes("Steps out of range"))
  assert(fixture.calls.every(frame => !["docs.batch","records.append"].includes(frame.method)))
  wb("set_param",{field:"model",value:"image-b"})
  wb("prompt",{value:"Hills"})
  eq(fixture.state.workbench.fixed_message, "Fixed at 8 steps")
  assert(!fixture.state.workbench.controls.has_cfg && !fixture.state.workbench.controls.supports_negative)
  assert(fixture.state.workbench.ready)
})
test("inline child, item reordering, Make shared and CAS failure preserve document consistency", () => {
  composition()
  const args = { target:"item",path:"Character / Mira / Outfit / Raincoat",item:{
    positive:"raincoat", slots:[{label:"Hood",default:["up"],allow_none:false,items:[{label:"Up",positive:"hood up"},{label:"Down"}]}],
  } }
  fixture.conflict = true
  bad("save", args,/Another edit just saved/)
  assert(!fixture.collections.slots["raincoat-hood"])
  fixture.conflict = false
  const before = fixture.countBatches
  const result = ok("save", args)
  eq(fixture.countBatches, before + 1)
  eq(fixture.collections.slots["raincoat-hood"].value.owner,{slot_id:"mira-outfit",item_id:"raincoat"})
  const receipt = fixture.records[0].payload
  eq(result.content, receipt.diff_lines.join("\n"))
  assert(receipt.undo_ops.some(op => op.kind === "delete_item" && op.item_id === "raincoat"))
  ok("save",{target:"slot",path:"mira-outfit",slot:{move_item:{item:"raincoat",index:0}}})
  eq(fixture.collections.slots["mira-outfit"].value.items[0].id,"raincoat")
  ok("save",{target:"slot",path:"raincoat-hood",slot:{shared:true}})
  eq(fixture.collections.slots["raincoat-hood"].value.owner,null)
})
test("One save creates missing descendant slots and items in a single reversible change", () => {
  composition()
  const before = fixture.countBatches
  ok("save", { target: "item", path: "Character / Rowan / Outfit / Parka / Hood / Up",
    item: { positive: "hood up" } })
  eq(fixture.countBatches, before + 1)
  const rowan = fixture.collections.slots.character.value.items.find(item => item.id === "rowan")
  eq(rowan.slots, [mount("rowan-outfit")])
  const parka = fixture.collections.slots["rowan-outfit"].value.items[0]
  eq(parka.slots, [mount("parka-hood")])
  eq(fixture.collections.slots["parka-hood"].value.items[0].positive, "hood up")
  const change = fixture.records[fixture.records.length - 1]
  ok("save", { target: "undo", change_id: change.id })
  assert(!fixture.collections.slots.character.value.items.some(item => item.id === "rowan"))
  eq(fixture.collections.slots["rowan-outfit"].value, null)
  eq(fixture.collections.slots["parka-hood"].value, null)
})
test("deletion previews history, resets defaults, cascades private slots and undoes with CAS", () => {
  composition()
  fixture.collections.recipes.portraits.value.defaults.scene = ["market"]
  const snapshot = ok("generate",{recipe:"portraits",params:{seed:21}}).backend_task.items[0]
  receiptFrom(snapshot)
  const preview = ok("read",{section:"delete_preview",path:"Character / Mira"})
  assert(preview.content.includes("Private slot") && preview.content.includes("1 historical images") && preview.content.includes("Undo available"))
  wb("delete_preview", { target: "item", path: "scene=market" })
  eq(fixture.state.delete_preview.target, "item")
  bad("delete",{target:"slot",path:"scene"},/still mounted/)
  eq(fixture.state.delete_preview.target, "item")
  const out = ok("delete",{target:"item",path:"scene=market"})
  eq(fixture.state.delete_preview, {})
  eq(fixture.collections.recipes.portraits.value.defaults.scene,[])
  const last = fixture.records[fixture.records.length-1]
  eq(out.content,last.payload.diff_lines.join("\n"))
  ok("save",{target:"undo",change_id:last.id})
  eq(fixture.collections.recipes.portraits.value.defaults.scene,["market"])
  bad("save",{target:"undo",change_id:last.id},/already undone/)
  ok("delete",{target:"item",path:"character=mira"})
  eq(fixture.collections.slots["mira-outfit"].value,null)
  const deleted = fixture.records[fixture.records.length-1]
  ok("save",{target:"undo",change_id:deleted.id})
  eq(fixture.collections.slots["mira-outfit"].rev,3)
  eq(fixture.collections.slots.character.value.items[0].id,"mira")
  eq(fixture.collections.slots.character.value.default,["mira"])
  ok("save",{target:"item",path:"character=mira",item:{positive:"updated"}})
  const stale = fixture.records[fixture.records.length-1]
  ok("save",{target:"item",path:"character=pip",item:{positive:"updated again"}})
  bad("save",{target:"undo",change_id:stale.id},/Changed again/)
})
test("editing long recipe words bounds the change preview and undoes without losing text", () => {
  reset()
  const positive = '海"湾\n'.repeat(15500)
  eq(utf8Size(positive), 124000)
  const save = recipe => ok("save", { target: "recipe", path: "harbor", recipe })
  const words = () => fixture.collections.recipes.harbor.value.prefix.positive
  save({ name: "Harbor", prefix: { positive } })
  assert(words() === positive, "Initial save changed the prompt")

  save({ prefix: { positive: "short harbor" } })
  eq(words(), "short harbor")
  const change = fixture.records.at(-1)
  assert(change.payload.chunk_count > 1, "Expected a chunked undo snapshot")
  const lines = change.payload.diff_lines
  const removed = lines.find(line => line.startsWith("- Prefix · Positive words · "))
  assert(removed?.endsWith("…") && utf8Size(removed) <= 256 + utf8Size("- Prefix · Positive words · "))
  assert(lines.includes("+ Prefix · Positive words · short harbor"))
  const recent = ok("read", { section: "changes" }).content
  assert(recent.includes(removed) && utf8Size(recent) < 1024, "Expected a bounded Recent changes preview")

  ok("save", { target: "undo", change_id: change.id })
  assert(words() === positive, "Undo did not restore the original prompt byte for byte")
})
test("large inverse documents fragment and a failed journal append does not roll back data", () => {
  composition()
  fixture.collections.slots["mira-outfit"].value.items[0].positive = "🍂".repeat(18000)
  ok("delete",{target:"item",path:"character=mira"})
  const rows = fixture.records
  assert(rows.some(row => row.payload.type === "undo_chunk"))
  assert(rows[rows.length-1].payload.chunk_count > 1)
  ok("save",{target:"undo",change_id:rows[rows.length-1].id})
  assert(fixture.collections.slots["mira-outfit"].value.items[0].positive.length === 36000)
  fixture.rejectRecords = true
  const saved = ok("save",{target:"item",path:"scene=cafe",item:{positive:"still saved"}})
  assert(saved.content.includes("undo entry could not be recorded"))
  eq(fixture.collections.slots.scene.value.items[0].positive,"still saved")
})
test("Relink acknowledges checksums, atomically rewrites references and rejects an over-limit batch", () => {
  composition()
  fixture.catalog.loras[0].sha256 = "lora-retrained"
  assert(resolve().issues.some(note => note.message.includes("Checksum updated")))
  ok("save",{target:"adapter",path:"mix",adapter:{acknowledge_sha256:true}})
  eq(fixture.collections.adapters.mix.value.last_seen_sha256,"lora-retrained")
  fixture.catalog.loras[0].name = "renamed.safetensors"
  const relink = {target:"adapter",path:"mix",adapter:{relink_to:"renamed.safetensors"}}
  assert(resolve().issues.some(note => note.message.includes("is not on disk.")))
  fixture.conflict = true
  bad("save",relink,/Another edit just saved/)
  eq(fixture.collections.slots.character.value.items[0].loras[0].file,"mix.safetensors")
  fixture.conflict = false
  const before = fixture.countBatches
  ok("save",relink)
  eq(fixture.countBatches,before+1)
  eq(fixture.collections.slots.character.value.items[0].loras[0].file,"renamed.safetensors")
  const change = fixture.records[fixture.records.length-1]
  ok("save",{target:"undo",change_id:change.id})
  eq(fixture.collections.slots.character.value.items[0].loras[0].file,"mix.safetensors")
  for (let i=0;i<66;i++) put("workbench",`draft-copy-${i}`,{adapter_overrides:{"mix.safetensors":{scale:.9}}})
  const saturated = fixture.countBatches
  const snapshot = clone(fixture.collections)
  bad("save", relink, /affects 69 documents.*atomic limit is 64/)
  eq(fixture.countBatches, saturated)
  eq(fixture.collections, snapshot)
  for (let i=0;i<66;i++) delete fixture.collections.workbench[`draft-copy-${i}`]
  for (let i=0;i<6;i++) put("workbench",`draft-large-${i}`,{
    adapter_overrides:{"mix.safetensors":{scale:.9}}, run_positive:"a".repeat(190 * 1024),
  })
  const oversized = clone(fixture.collections)
  bad("save", relink, /atomic limit is 1 MiB/)
  eq(fixture.countBatches, saturated)
  eq(fixture.collections, oversized)
})
test("Oversized undo previews and rejects the deletion before either write", () => {
  composition()
  const owner = fixture.collections.slots.character.value.items[0]
  for (let i=0;i<5;i++) {
    const id = `extra-${i}`
    owner.slots.push(mount(id))
    put("slots", id, testMount(id, { slot_id: "character", item_id: "mira" },
      [item("default", "Default", '"'.repeat(110 * 1024))]))
  }
  const before = clone(fixture.collections)
  const preview = ok("read", { section: "delete_preview", path: "Character / Mira" })
  assert(preview.content.includes("Deletion blocked") && preview.content.includes("cannot be undone"))
  bad("delete", { target: "item", path: "character=mira" }, /cannot be undone/)
  eq(fixture.countBatches, 0)
  eq(fixture.records, [])
  eq(fixture.collections, before)
})
test("historical seek by ordinal and hash supports replay, vary, upscale and keep", () => {
  composition()
  const generated = ok("generate",{recipe:"portraits",prompt:"fresh rain",params:{seed:503}}).backend_task.items[0]
  const hash = receiptFrom(generated)
  const replay = ok("generate",{replay_of:"#1284"}).backend_task.items[0]
  eq(replay.request.seed,503)
  eq(replay.request.prompt,generated.request.prompt)
  eq(replay.request.size,{mode:"exact",width:896,height:1152})
  eq(ok("generate",{vary_of:hash}).backend_task.items.length,4)
  const up = ok("upscale",{image:"#1284",model:"upscale-a",scale:2},"agent","session-1284").backend_task.items[0]
  eq(up.input_blob,hash)
  eq(up.request,{operation:"upscale",model:"upscale-a",scale:2})
  const before = fixture.records.length
  ok("save",{target:"keep",images:["#1284"],keep:true},"agent","session-1284")
  eq(fixture.pins[hash],true)
  eq(fixture.records.length,before)
  fixture.catalog.loras[0].sha256 = "changed"
  bad("generate",{replay_of:hash},/changed since/)
  bad("upscale",{image:"#1284",scale:3},/2× or 4×/,"agent","session-1284")
  bad("generate",{replay_of:"#8888"},/unavailable/)
})
test("Use settings preserves changed and orphaned choices and only recreates one item", () => {
  composition()
  const historical = ok("generate",{recipe:"portraits",params:{seed:700}}).backend_task.items[0]
  receiptFrom(historical)
  ok("save",{target:"item",path:"character=mira",item:{positive:"new hair"}})
  ok("delete",{target:"item",path:"mira-outfit=coat"})
  wb("use_settings",{image:"#1284"})
  const draft = fixture.collections.workbench.stage.value
  eq(draft.param_overrides.seed,700)
  eq(draft.orphaned_picks.length,1)
  eq(draft.orphaned_picks[0].entries.length,3)
  const removed = fixture.state.workbench.rows.find(row => row.note?.action?.path === draft.orphaned_picks[0].key)
  eq(removed.label, "Outfit")
  eq(removed.depth, 1)
  const orphanNote = fixture.state.workbench.rows.find(row => row.note?.action?.op === "dismiss_orphan").note
  eq([orphanNote.action.path, orphanNote.recreate], [draft.orphaned_picks[0].key, draft.orphaned_picks[0].key])
  assert(fixture.state.workbench.positive.includes("Wool coat"))
  assert(fixture.state.workbench.rows.some(row => row.note?.text === "Changed since #1284"))
  wb("use_old_words",{path:"character"})
  assert(fixture.state.workbench.positive.includes("silver hair"))
  wb("set_pick",{path:"character",value:"mira"})
  assert(fixture.state.workbench.positive.includes("new hair"))
  wb("use_old_words",{path:"character"})
  wb("reset_pick",{path:"character"})
  assert(fixture.state.workbench.positive.includes("new hair"))
  wb("recreate_item",{path:draft.orphaned_picks[0].key})
  const item = fixture.collections.slots["mira-outfit"].value.items.find(item => item.id === "coat")
  eq(item.slots,[])
  eq(fixture.collections.workbench.stage.value.orphaned_picks,[])
  wb("save")
  assert(!owns(fixture.collections.recipes.portraits.value,"orphaned_picks"))
  assert(!owns(fixture.collections.recipes.portraits.value,"frozen_word_overrides"))
})
test("queued writes serialize and workbench is never available to agents", () => {
  reset()
  bad("workbench",{op:"prompt",value:"No"},/available from Image Studio/)
  const first = start("workbench",{op:"prompt",value:"First"},"ui")
  const second = start("workbench",{op:"prompt",value:"Second"},"ui")
  const results = drain()
  assert(!results[first].is_error && !results[second].is_error)
  eq(fixture.collections.workbench.stage.value.run_positive,"Second")
})
test("Generate refreshes the workbench only when it consumes run flags", () => {
  reset()
  wb("prompt", { value: "Harbor at dawn" })
  const args = { base: "workbench" }
  const plans = () => fixture.calls.filter(frame => frame.method === "vf.image.plan").length
  const publishesWorkbench = frame => frame.method === "state.publish" && frame.params.entity_id === "workbench"
  const checkCleanRun = () => {
    fixture.calls = []
    const result = ok("generate", args, "ui")
    assert(!owns(result, "stage_changed"))
    eq(plans(), 1)
    eq(fixture.calls.filter(publishesWorkbench).length, 0)
  }
  checkCleanRun()

  wb("skip_upscale_once", { value: true })
  fixture.calls = []
  const id = start("generate", args, "ui")
  eq(drain(publishesWorkbench)[id], undefined)
  assert(publishesWorkbench(fixture.frames[0]))
  eq(fixture.collections.workbench.stage.value.skip_upscale_once, false)
  eq(fixture.frames[0].params.state.skip_upscale_once, false)
  eq(plans(), 2)
  const result = drain()[id]
  assert(result?.backend_task && !result.is_error && !owns(result, "stage_changed"))
  eq(fixture.calls.filter(publishesWorkbench).length, 1)
  checkCleanRun()
})
test("UI writes publish the refreshed workbench before replying while agent writes reply first", () => {
  reset()
  wb("prompt", { value: "Harbor at dawn" })
  const isPlan = frame => frame.method === "vf.image.plan"
  const publishes = entity => frame => frame.method === "state.publish" && frame.params.entity_id === entity
  const add = start("workbench", { op: "set_adapter", file: "mix.safetensors", value: { enabled: true } }, "ui")
  const duringPlan = drain(isPlan)
  const plan = fixture.frames[0]
  const beforeWorkbench = drain(publishes("workbench"))
  const workbench = fixture.frames[0]
  const beforeDetail = drain(publishes("detail"))
  const afterRefresh = drain()
  assert(isPlan(plan), "Expected a deferred image plan")
  assert(workbench.params.state.adapter_rows.some(row => row.file === "mix.safetensors" && row.enabled))
  assert(!duringPlan[add] && !beforeWorkbench[add] && !beforeDetail[add], "UI write replied before publishing its views")
  eq(afterRefresh[add], { is_error: false, content: "Updated workbench" })

  const edit = start("workbench", { op: "prompt", value: "Harbor under rain" }, "ui")
  eq(drain(isPlan)[edit], undefined)
  const failedPlan = fixture.frames.shift()
  assert(isPlan(failedPlan))
  const queuedRead = start("read", { section: "recipes" })
  exports.service({ id: failedPlan.id, error: { message: "Image planning unavailable" } })
  eq(drain(publishes("counts"))[edit], undefined)
  assert(fixture.state.workbench.issues.some(row => row.message === "Image planning unavailable"))
  const failedPublish = fixture.frames.shift()
  assert(publishes("counts")(failedPublish))
  exports.service({ id: failedPublish.id, error: { message: "View publication unavailable" } })
  const recovered = drain()
  eq(recovered[edit], { is_error: false, content: "Updated workbench" })
  eq(recovered[queuedRead].is_error, false)

  const agent = start("save", { target: "recipe", recipe: { name: "Harbor study" } }, "agent")
  const beforePlan = drain(isPlan)
  const agentPlan = fixture.frames[0]
  drain()
  assert(isPlan(agentPlan))
  eq(beforePlan[agent].is_error, false)
})
test("Gallery pages older image receipts without mutating the live first page", () => {
  reset()
  for (let id = 1; id <= 82; id++) receiptFrom({ request: { seed: id }, provenance: {} }, id)
  const first = gallery({ limit: 64 })
  eq(first.items.map(image => image.ordinal), Array.from({ length: 64 }, (_, i) => 82 - i))
  const older = gallery({ cursor: first.next_cursor })
  eq(older.items.map(image => image.ordinal), Array.from({ length: 18 }, (_, i) => 18 - i))
  eq(older.total, 82)
  eq(older.next_cursor, null)
  eq(fixture.media[0].call_node_id, 82)
})
test("Gallery keeps attachment filters and protects the whole selection from deletion", () => {
  reset()
  const item = { request: { seed: 4 }, provenance: { recipe_id: "landscapes" } }
  const kept = receiptFrom(item, 1)
  const other = receiptFrom(item, 2)
  const batch = fixture.media[0]
  batch.attachments.unshift(...fixture.media.pop().attachments)
  wb("keep_image", { image: "#1", value: true })
  eq(gallery({ kept: true }).items.map(image => image.hash), [kept])
  assert(fixture.calls.some(frame => frame.method === "receipts.list" && frame.params.pinned_only))
  eq(gallery({ recipe: "landscapes" }).items.map(image => [image.key, image.hash]), [["#1", kept], ["#2", other]])
  bad("delete", { target: "images", ordinals: [1, 2] }, /Kept images cannot be deleted/, "ui")
  eq(batch.attachments.length, 2)
  assert(!fixture.calls.some(frame => frame.method === "receipts.delete_attachments"))
  wb("keep_image", { image: "#1", value: false })
  ok("delete", { target: "images", ordinals: [1, 2] }, "ui")
  const deletions = fixture.calls.filter(frame => frame.method === "receipts.delete_attachments")
  eq(deletions.map(frame => frame.params.selectors), [[{ ordinal: 1, include_global: true }, { ordinal: 2, include_global: true }]])
  eq(batch.attachments.length, 0)
  eq(gallery({}).items, [])
})
test("Create projects distinct footer details and restores fixed seed and custom size controls", () => {
  composition()
  wb("switch", { value: "portraits" })
  wb("prompt", { value: "A portrait" })
  wb("set_size", { value: "Custom" })
  wb("set_param", { field: "width", value: 896 })
  eq(fixture.state.workbench.controls.size_choice, "Custom")
  wb("set_size", { value: "3:4" })
  eq(fixture.state.workbench.controls.size_choice, "3:4")
  wb("set_seed_mode", { value: "fixed" })
  wb("set_param", { field: "seed", value: 8208 })
  eq(fixture.state.workbench.controls.params.seed_policy, "fixed")
  eq(ok("generate", { base: "workbench" }).backend_task.items[0].request.seed, 8208)
  wb("set_seed_mode", { value: "random" })
  eq(fixture.state.workbench.controls.params.seed_policy, "random")
  assert(ok("generate", { base: "workbench" }).backend_task.items[0].request.seed !== 8208)
  wb("mode", { value: "compare" })
  wb("vary_target", { value: "steps" })
  wb("vary_values", { value: [10, 20] })
  const compared = ok("generate", { base: "workbench" }).backend_task.items
  assert(Number.isSafeInteger(compared[0].request.seed))
  eq(compared[1].request.seed, compared[0].request.seed)
})

test("Library edits and removes bindings on items and recipe prefixes", () => {
  composition()
  wb("open", {value:{target:"item",path:"character=mira"}})
  const file = "mix.safetensors"
  const mira = {target:"item",id:"character=mira"}
  eq(fixture.state.detail.adapter_rows.find(row => row.row_kind === "mode").words_mode, "default")
  bad("workbench", {op:"edit_attached_adapter",file,field:"scale",value:null}, /Specify target and path/, "ui")
  wb("edit_attached_adapter", {...mira,file,field:"scale",value:null})
  eq(fixture.state.detail.adapter_rows.find(row => row.row_kind === "controls").scale, null)
  wb("attach_adapter", {...mira,value:file})
  eq(fixture.state.detail.adapter_rows.find(row => row.row_kind === "controls").scale, null)
  wb("edit_attached_adapter", {...mira,file,field:"words_mode",value:"weights"})
  eq(fixture.state.detail.adapter_rows.find(row => row.row_kind === "mode").words_mode, "weights")
  wb("edit_attached_adapter", {...mira,file,field:"words_mode",value:"custom"})
  wb("edit_attached_adapter", {...mira,file,field:"sets",value:["coat"]})
  eq(fixture.state.detail.adapter_rows.find(row => row.row_kind === "words").active_sets, ["coat"])
  wb("detach_adapter", {...mira,file})
  eq(fixture.state.detail.adapter_rows, [])
  wb("open", {value:{target:"recipe",path:"portraits"}})
  wb("attach_adapter", {target:"recipe",id:"portraits",value:file})
  eq(fixture.collections.recipes.portraits.value.prefix.loras[0], {file,scale:null,use_sets:null})
  // Editing mira by explicit target and id does not touch the open recipe.
  wb("attach_adapter", {...mira,value:file})
  eq(fixture.collections.slots.character.value.items[0].loras[0], {file,scale:null,use_sets:null})
  wb("open", {value:{target:"item",path:"character=mira"}})
  eq(fixture.state.detail.asset.positive, "silver hair")
})
test("Unmount prunes dormant choices and deletes only private subtrees", () => {
  composition()
  wb("switch", {value:"portraits"})
  wb("set_pick", {path:"Hat",value:"off"})
  ok("save", {target:"recipe",path:"portraits",recipe:{defaults:{"character=mira/mira-outfit=coat/hat":["on"],scene:["market"]}}})
  ok("delete", {target:"unmount_slot",path:"Character / Mira / mira-outfit"})
  eq(fixture.collections.slots["mira-outfit"].value, null)
  eq(fixture.collections.recipes.portraits.value.defaults, {scene:["market"]})
  eq(fixture.collections.workbench.stage.value.picks, {})
  ok("save", {target:"undo",change_id:fixture.records.at(-1).id})
  assert(fixture.collections.slots["mira-outfit"].value)
  ok("delete", {target:"unmount_slot",path:"portraits / scene"})
  assert(fixture.collections.slots.scene.value)
  eq(fixture.collections.recipes.portraits.value.defaults, {"character=mira/mira-outfit=coat/hat":["on"]})
  ok("delete", {target:"unmount_slot",path:"Character"})
  eq(fixture.collections.recipes.portraits.value.slots, [])
})
test("Recreating a deleted single pick replaces a chosen fallback", () => {
  composition()
  const image = ok("generate", {recipe:"portraits",picks:{scene:"market"},params:{seed:7}}).backend_task.items[0]
  receiptFrom(image)
  ok("delete", {target:"item",path:"scene=market"})
  wb("use_settings", {image:"#1284"})
  wb("set_pick", {path:"scene",value:"cafe"})
  const orphan = fixture.collections.workbench.stage.value.orphaned_picks[0]
  wb("recreate_item", {path:orphan.key})
  eq(fixture.collections.workbench.stage.value.picks.scene, ["market"])
  assert(fixture.state.workbench.positive.includes("night market"))
})
test("Older image details retain frozen multi-picks and Keep state", () => {
  composition()
  const item = ok("generate", {recipe:"portraits",picks:{Outfit:["coat","cape"],Scene:[]}}).backend_task.items[0]
  item.provenance = hydrateProvenance(item.provenance)
  for (const pick of item.provenance.picks) delete pick.selection_label
  const hash = receiptFrom(item, 1)
  const older = gallery({}).items[0]
  eq(older.width, 896)
  eq(older.provenance.recipe_name, "Portraits")
  wb("open", {value:{target:"image",path:hash}})
  eq(fixture.state.image.rows.filter(row => ["Outfit","Scene"].includes(row.label)).map(row => row.value), ["Winter coat, Cape", "None"])
  wb("keep_image", {image:hash,value:true})
  eq(gallery({}).items[0].starred, true)
})
function realScaleLibrary() {
  reset()
  fixture.catalog.loras = [
    ...Array.from({ length: 256 }, (_, index) => ({ name: `catalog-${String(index).padStart(3, "0")}.safetensors`, model: "image-a" })),
    { name: "r12-style.safetensors", model: "image-a", sha256: "r12" },
  ]
  put("recipes", "r12-harbor", { schema: 1, id: "r12-harbor", name: "R12 Harbor", model: "image-a",
    prefix: { positive: "harbor", loras: [{ file: "r12-style.safetensors", scale: 0.7 }] }, slots: [], defaults: {},
    suffix_positive: "", params: {},
  })
}
test("257 adapter files search top 50 on backend without bloating workbench or detail", () => {
  realScaleLibrary()
  wb("refresh")
  eq(fixture.state.workbench.adapter_options, undefined)
  eq(fixture.state.detail.key, "r12-harbor")
  eq(fixture.state.detail.adapter_options, undefined)
  const picker = { op: "picker", scope: "adapter", model: "image-a", limit: 50, sort: "uses" }
  const search = ok("query", picker)
  eq(search.total, 257)
  eq(search.items.length, 50)
  assert(search.next_cursor)
  eq(search.items[0].file, "r12-style.safetensors")
  eq(search.items[0].uses, 1)
  eq(ok("query", { ...picker, q: "catalog-255" }).items.map(item => item.file), ["catalog-255.safetensors"])
  eq(ok("query", { ...picker, model: "image-b" }).items, [])
  assert(utf8Size(JSON.stringify(fixture.state.workbench)) < 24 * 1024)
  for (const entity of ["workbench", "counts", "detail"]) {
    assert(utf8Size(JSON.stringify(fixture.state[entity])) <= 60_000, `${entity} exceeds 60 KB`)
  }
})
test("Library queries every adapter file and reports usage and registered routes", () => {
  realScaleLibrary()
  put("adapters", "soft", { schema: 1, id: "soft", file: "catalog-007.safetensors", label: "Soft light", default_scale: 1,
    default_sets: [], prompt_sets: [] })
  wb("refresh")
  eq(collection("adapters").total, 257)
  eq(collection("adapters").items.length, 50)
  const matching = collection("adapters", { q: "r12" }).items[0]
  eq([matching.file, matching.uses], ["r12-style.safetensors", 1])
  ok("save", { target: "recipe", path: "r12-harbor", recipe: { slots: [], prefix: { positive: "harbor", loras: [
    { file: "r12-style.safetensors", scale: 0.7 }, { file: "catalog-007.safetensors" } ] } } })
  ok("save", { target: "recipe", path: "second", recipe: { name: "Second", prefix: { loras: [{ file: "catalog-007.safetensors" }] } } })
  eq(collection("adapters", { sort: "uses" }).items.slice(0, 2).map(row => [row.label, row.uses]), [["Soft light", 2], ["r12-style.safetensors", 1]])
  wb("open", { value: { target: "adapter", path: "catalog-031.safetensors" } })
  eq(fixture.state.detail.file, "catalog-031.safetensors")
  eq(fixture.state.detail.auto, false)
  const route = "adapter:catalog-031.safetensors"
  eq(collection("adapters", { q: "catalog-031" }).items[0].route, route)
  ok("save", { target: "adapter", adapter: { file: "catalog-031.safetensors", default_scale: 0.6 } })
  eq(collection("adapters", { q: "catalog-031" }).items[0].route, "adapter:catalog-031-safetensors")
  eq(collection("adapters", { q: "Soft light" }).items[0].route, "adapter:soft")
  reset()
  fixture.catalog.loras = fixture.catalog.loras.slice(0, 1)
  wb("refresh")
  eq(collection("adapters").total, 1)
  eq(fixture.state.counts.adapters, 1)
})
test("two-column Library selects the Create recipe, then the first recipe, then Recent changes", () => {
  reset()
  wb("refresh")
  eq(fixture.state.detail, {})
  eq(fixture.state.change, {})
  ok("save", { target: "slot", path: "scene", slot: { label: "Scene", items: [{ label: "Café" }] } })
  eq(fixture.state.change, { recent: true, auto: true })
  ok("save", { target: "recipe", path: "first", recipe: { name: "First" } })
  eq([fixture.state.detail.key, fixture.state.detail.auto, fixture.state.change], ["first", true, {}])
  composition()
  ok("save", { target: "recipe", path: "second", recipe: { name: "Second" } })
  eq([fixture.state.detail.key, fixture.state.detail.auto], ["portraits", true])
  eq(fixture.state.change, undefined)
  wb("switch", { value: "second" })
  eq(fixture.state.detail.key, "second")
  wb("show_changes")
  wb("switch", { value: "portraits" })
  eq(fixture.state.change, { recent: true })
  eq(fixture.state.detail, {})
  wb("open", { value: { target: "recipe", path: "second" } })
  wb("switch", { value: "second" })
  wb("switch", { value: "portraits" })
  eq([fixture.state.detail.key, fixture.state.detail.auto], ["second", false])
  ok("delete", { target: "recipe", path: "second" })
  eq([fixture.state.detail.key, fixture.state.detail.auto], ["portraits", true])
})
test("Size names the preset that matches stored pixels and keeps Custom for other sizes", () => {
  composition()
  wb("switch", { value: "portraits" })
  const controls = () => fixture.state.workbench.controls
  eq(controls().aspect_options.map(row => row.label),
    ["1:1 · 1024 × 1024", "4:3 · 1024 × 768", "3:4 · 768 × 1024", "16:9 · 1024 × 576", "9:16 · 576 × 1024", "Custom"])
  eq(controls().size_choice, "3:4")
  wb("set_size", { value: "Custom" })
  eq(controls().size_choice, "Custom")
  eq([controls().params.width, controls().params.height], [768, 1024])
  wb("set_param", { field: "width", value: 1024 })
  eq(controls().size_choice, "Custom")
  eq(ok("generate", { base: "workbench", prompt: "Pier" }).backend_task.items[0].request.size, { mode: "exact", width: 1024, height: 1024 })
  wb("save")
  eq(fixture.collections.recipes.portraits.value.params.size_mode, "pixels")
  eq(controls().size_choice, "1:1")
  ok("save", { target: "recipe", path: "portraits", recipe: { params: { width: 1000, height: 1400 } } })
  eq(controls().size_choice, "Custom")
  ok("save", { target: "recipe", path: "portraits", recipe: { params: { width: 768, height: 1024 } } })
  eq(controls().size_choice, "3:4")
  wb("set_size", { value: "1:1" })
  eq(controls().size_choice, "1:1")
  eq(ok("generate", { base: "workbench", prompt: "Pier" }).backend_task.items[0].request.size.mode, "aspect_preset")
  fixture.catalog.models[0].image_capabilities.size_multiple = 64
  wb("refresh")
  eq(controls().aspect_options[3].label, "16:9 · 1024 × 576")
  eq(controls().aspect_options[1].label, "4:3 · 1024 × 768")
})
test("Size resets in one step and planned pixels reach each item's provenance", () => {
  composition()
  wb("switch", { value: "portraits" })
  const overrides = () => fixture.collections.workbench.stage.value.param_overrides
  wb("set_size", { value: "Custom" })
  wb("set_param", { field: "width", value: 896 })
  const item = ok("generate", { base: "workbench", prompt: "Pier" }).backend_task.items[0]
  eq([item.provenance.width, item.provenance.height], [896, 1024])
  eq([overrides().size_mode, overrides().width, overrides().height], ["custom", 896, 1024])
  wb("set_size", { value: "3:4" })
  eq([overrides().size_mode, overrides().width, overrides().height], ["aspect", undefined, undefined])
  eq(fixture.state.workbench.controls.size_choice, "3:4")
})
test("Model, Upscale and CFG show one settled value", () => {
  composition()
  wb("refresh")
  eq(fixture.state.workbench.controls.single_model, null)
  eq(fixture.state.workbench.controls.options[0], { value: "", label: "Default · image-a" })
  eq(fixture.state.workbench.controls.upscale_options[0], { value: "", label: "Off" })
  eq(fixture.state.workbench.controls.params.upscale, "")
  eq(fixture.state.workbench.controls.cfg_default, "4.0")
  wb("set_param", { field: "upscale", value: "upscale-a" })
  eq(fixture.state.workbench.controls.params.upscale, "upscale-a")
  for (const [cfg, text] of [[1, "CFG 1.0"], [4.5, "CFG 4.5"]]) {
    wb("set_param", { field: "cfg", value: cfg })
  }
  wb("set_param", { field: "cfg", value: 4 })
  fixture.catalog.models = fixture.catalog.models.filter(model => model.id !== "image-b")
  wb("refresh")
  eq(fixture.state.workbench.controls.single_model, "image-a")
  eq(fixture.state.counts.recipes, 1)
  assert(collection("slots").items.some(row => row.id === "scene"))
})
test("single images are named by changed selections and the host counts their group", () => {
  composition()
  const generate = picks => ok("generate", { recipe: "portraits", picks, params: { seed: 5 } }).backend_task.items[0]
  const plain = generate({})
  eq(plain.provenance.cell_label, null)
  eq(plain.provenance.group_meta, ["", "seed 5"])
  eq(generate({ Outfit: ["cape"] }).provenance.cell_label, "Cape")
  const busy = generate({ Outfit: ["coat", "cape"], Hat: "off", Scene: "market" })
  eq(busy.provenance.cell_label, "Winter coat, Cape · Off +1")
  const two = ok("generate", { recipe: "portraits", picks: { Outfit: ["cape"] }, params: { count: 2 } }).backend_task.items
  eq(two.map(item => item.provenance.group_meta[0]), ["", ""])
  receiptFrom(generate({ Outfit: ["cape"] }), 1)
  receiptFrom(plain, 2)
  eq(ok("generate", { vary_of: "#1", params: { count: 1 } }).backend_task.items[0].provenance.cell_label, "Cape")
  eq(gallery({}).items.map(row => [row.id, row.label]), [["#2", "#2"], ["#1", "Cape"]])
})
test("older gallery images carry the session title for the Conversation row", () => {
  reset()
  receiptFrom({ request: { seed: 1 }, provenance: { recipe_id: "r" } }, 1)
  fixture.media[0].summary = { session_title: "Harbor run" }
  receiptFrom({ request: { seed: 2 }, provenance: { recipe_id: "r" } }, 2)
  wb("open", { value: { target: "image", path: "#1" } })
  eq(fixture.state.image.session_title, "Harbor run")
})
test("Upscales record scale, parent and origin request and label their tiles", () => {
  composition()
  const generated = ok("generate", { recipe: "portraits", picks: { Outfit: ["cape"] }, params: { seed: 503 } }).backend_task.items[0]
  const origin = receiptFrom(generated, 1)
  const plain = ok("upscale", { image: "#1", model: "upscale-a" }, "ui").backend_task.items[0]
  eq(plain.request, { operation: "upscale", model: "upscale-a" })
  const { provenance } = plain
  eq([provenance.upscale_scale, provenance.cell_label, provenance.group, provenance.group_meta, provenance.parent_ordinal, provenance.parent_blob_hash],
    [2, "2× of #1 / Cape", "Upscale #1", ["", "2×"], 1, origin])
  eq([provenance.origin_request.prompt, provenance.origin_request.seed], [generated.request.prompt, 503])
  receiptFrom(plain, 2)
  const twice = ok("upscale", { image: "#2", model: "upscale-a", scale: 4 }, "ui").backend_task.items[0].provenance
  eq([twice.upscale_scale, twice.cell_label, twice.group, twice.group_meta, twice.parent_ordinal, twice.origin_request],
    [4, "4× of #1 / Cape", "Upscale #2", ["", "4×"], 2, provenance.origin_request])
  eq([provenance.origin_blob_hash, twice.origin_blob_hash], [origin, origin])
  receiptFrom({ request: { seed: 1 }, provenance: { frozen_request: { operation: "upscale" }, derivation: "upscale",
    parent_blob_hash: "f".repeat(64) } }, 3)
  wb("open", { value: { target: "image", path: "#3" } })
  const legacy = fixture.state.image
  eq([legacy.parent_available, legacy.parent_label, legacy.upscale_scale, legacy.settings_available, legacy.replay_available],
    [false, "Unavailable", 2, false, false])
  eq(legacy.replay_note, "Original image is unavailable")
  receiptFrom({ request: { operation: "upscale", model: "upscale-a" }, provenance: { frozen_request: { operation: "upscale" },
    derivation: "upscale", parent_blob_hash: origin } }, 4)
  const replayed = ok("generate", { replay_of: "#4" }).backend_task.items[0]
  eq([replayed.input_blob, replayed.provenance.parent_ordinal], [origin, 1])
})
test("Upscale details follow a 2× chain back to the original for settings, recipes and replay", () => {
  composition()
  const generated = ok("generate", { recipe: "portraits", params: { seed: 700 } }).backend_task.items[0]
  const origin = receiptFrom(generated, 1)
  const first = receiptFrom(ok("upscale", { image: "#1", model: "upscale-a" }, "ui").backend_task.items[0], 2)
  const second = receiptFrom(ok("upscale", { image: "#2", model: "upscale-a" }, "ui").backend_task.items[0], 3)
  wb("open", { value: { target: "image", path: second } })
  const shown = fixture.state.image
  eq([shown.parent_available, shown.parent_hash, shown.parent_label, shown.upscale_scale],
    [true, first, "#2", 2])
  eq([shown.settings_available, shown.replay_available, shown.replay_note], [true, true, ""])
  wb("use_settings", { image: "#3" })
  const draft = fixture.collections.workbench.stage.value
  eq([draft.locked_from_image, draft.source_blob, draft.param_overrides.seed], ["#1", origin, 700])
  wb("save_as_recipe", { image: second, value: "From upscale" })
  const recipe = Object.values(fixture.collections.recipes).find(doc => doc.value?.name === "From upscale").value
  eq([recipe.model, recipe.prefix.positive], ["image-a", generated.request.prompt])
  const again = ok("generate", { replay_of: "#3" }).backend_task.items[0]
  eq([again.input_blob, again.provenance.derivation, again.provenance.parent_ordinal, again.provenance.group_meta],
    [first, "upscale", 2, ["", "2×"]])
})
test("Deleting an original clears its shown detail and turns off settings and replay", () => {
  composition()
  receiptFrom(ok("generate", { recipe: "portraits", params: { seed: 700 } }).backend_task.items[0], 1)
  receiptFrom(ok("upscale", { image: "#1", model: "upscale-a" }, "ui").backend_task.items[0], 2)
  receiptFrom(ok("upscale", { image: "#2", model: "upscale-a" }, "ui").backend_task.items[0], 3)
  wb("open", { value: { target: "image", path: "#3" } })
  ok("delete", { target: "images", ordinals: [1] }, "ui")
  eq(fixture.state.image, {})
  wb("open", { value: { target: "image", path: "#3" } })
  eq([fixture.state.image.parent_available, fixture.state.image.settings_available, fixture.state.image.replay_available],
    [true, false, true])
  bad("workbench", { op: "use_settings", image: "#3" }, /Original image is unavailable/, "ui")
  bad("workbench", { op: "save_as_recipe", image: "#3", value: "Lost" }, /Original image is unavailable/, "ui")
  ok("delete", { target: "images", ordinals: [2] }, "ui")
  eq(fixture.state.image, {})
  wb("open", { value: { target: "image", path: "#3" } })
  const shown = fixture.state.image
  eq([shown.parent_available, shown.parent_hash, shown.parent_label, shown.settings_available, shown.replay_available],
    [false, null, "#2 unavailable", false, false])
  eq(shown.replay_note, "Original image is unavailable")
  bad("generate", { replay_of: "#3" }, /Original image is unavailable/)
  receiptFrom({ request: { seed: 9 }, provenance: { recipe_id: "r" } }, 4)
  ok("delete", { target: "images", ordinals: [4] }, "ui")
  eq(fixture.state.image, shown)
})
test("replay_of and vary_of reject conflicting parameters and enforce digest blockers", () => {
  composition()
  const generated = ok("generate", { recipe: "portraits", params: { seed: 503 } }).backend_task.items[0]
  receiptFrom(generated, 10)
  for (const extra of [
    { prompt: "override" }, { negative_prompt: "bad" }, { picks: { Scene: "market" } },
    { recipe: "portraits" }, { adapters: [{ file: "mix.safetensors" }] },
    { vary: { target: "seed", values: [1, 2] } }, { base: "workbench" },
  ]) {
    bad("generate", { replay_of: "#10", ...extra }, /replay_of keeps the image's settings.*generate without replay_of/)
    bad("generate", { vary_of: "#10", ...extra }, /vary_of keeps the image's settings.*generate without vary_of/)
  }
  for (const field of ["seed", "steps", "cfg", "width", "height", "aspect", "model", "sampler", "count", "upscale"]) {
    const value = field === "aspect" ? "1:1" : field === "model" ? "image-a" : field === "sampler" ? "euler" : field === "upscale" ? "upscale-a" : 2
    bad("generate", { replay_of: "#10", params: { [field]: value } }, /replay_of keeps the image's settings.*cannot override/)
  }
  for (const field of ["seed", "steps", "cfg", "width", "height", "aspect", "model", "sampler"]) {
    const value = field === "aspect" ? "1:1" : field === "model" ? "image-a" : field === "sampler" ? "euler" : 2
    bad("generate", { vary_of: "#10", params: { [field]: value } }, /vary_of keeps the image's settings.*cannot override/)
  }
  const varied = ok("generate", { vary_of: "#10", params: { count: 2, upscale: "upscale-a" } }).backend_task.items
  eq(varied.length, 2)
  eq(varied[0].request.post_processors, [{ type: "upscale", weights: "upscale-a" }])
  fixture.catalog.loras[0].sha256 = "changed"
  bad("generate", { vary_of: "#10" }, /changed since/)
  fixture.catalog.loras[0].sha256 = "lora-1"
  fixture.catalog.models = fixture.catalog.models.filter(model => model.id !== "image-a")
  bad("generate", { vary_of: "#10" }, /Model 'image-a' is unavailable/)
  bad("generate", { replay_of: "#10" }, /Model 'image-a' is unavailable/)
})
test("plan prints honest random seeds and deduplicates vf.image.plan across sweeps", () => {
  composition()
  const singleRandom = ok("plan", { prompt: "Mist" })
  assert(singleRandom.content.includes("Seed: random"), singleRandom.content)
  const singleFixed = ok("plan", { prompt: "Mist", params: { seed: 42 } })
  assert(singleFixed.content.includes("Seed: 42"), singleFixed.content)
  const compareRandom = ok("plan", { recipe: "portraits", vary: { target: "cfg", values: [3, 5] } })
  assert(compareRandom.content.includes("(seed random)") && !compareRandom.content.includes("Seed: random"), compareRandom.content)
  fixture.calls = []
  ok("plan", { recipe: "portraits", vary: { target: "seed", values: Array.from({ length: 16 }, (_, i) => i + 1) } })
  eq(fixture.calls.filter(frame => frame.method === "vf.image.plan").length, 1)
  fixture.calls = []
  ok("plan", { prompt: "Mist", params: { count: 16 } })
  eq(fixture.calls.filter(frame => frame.method === "vf.image.plan").length, 1)
  const generated = ok("generate", { recipe: "portraits", params: { seed: 77 } }).backend_task.items[0]
  receiptFrom(generated, 20)
  const replayPlan = ok("plan", { replay_of: "#20" })
  assert(replayPlan.content.includes("Seed: 77"), replayPlan.content)
  fixture.calls = []
  const varyPlan = ok("plan", { vary_of: "#20", params: { count: 4 } })
  assert(varyPlan.content.includes("Seed: random"), varyPlan.content)
  eq(fixture.calls.filter(frame => frame.method === "vf.image.plan").length, 1)
})
test("ordinal routing separates identical blob hashes on open and delete", () => {
  composition()
  const first = ok("generate", { recipe: "portraits", params: { seed: 503 } }).backend_task.items[0]
  const sharedHash = "ab".repeat(32)
  fixture.media.unshift({ call_node_id: 1, created_ms: 1, session_uid: "s1", attachments: [{
    blob_hash: sharedHash, mime: "image/png", pinned: false, meta: {
      ordinal: 1, provenance: first.provenance, result: { width: 896, height: 1152, seed: 503, weights_digest: "weights-1",
        loras: [{ name: "mix.safetensors", sha256: "lora-1", scale: 0.7 }], effective: { model: "image-a", steps: 24, cfg: 4, sampler: "euler" } },
    },
  }] })
  fixture.media.unshift({ call_node_id: 2, created_ms: 2, session_uid: "s2", attachments: [{
    blob_hash: sharedHash, mime: "image/png", pinned: false, meta: {
      ordinal: 2, provenance: { ...first.provenance, cell_label: "Second" }, result: { width: 896, height: 1152, seed: 503, weights_digest: "weights-1",
        loras: [{ name: "mix.safetensors", sha256: "lora-1", scale: 0.7 }], effective: { model: "image-a", steps: 24, cfg: 4, sampler: "euler" } },
    },
  }] })
  wb("open", { value: { target: "image", path: "#1" } })
  eq([fixture.state.image.ordinal, fixture.state.image.ref], [1, "#1"])
  ok("delete", { target: "images", ordinals: [2] }, "ui")
  eq(fixture.state.image.ordinal, 1)
  ok("delete", { target: "images", ordinals: [1] }, "ui")
  eq(fixture.state.image, {})
})
test("parallel incremental saves preserve sibling items, word groups and recipe fields with CAS retry", () => {
  composition()
  const ids = [
    start("save", { target: "slot", path: "scene", slot: { items: [{ id: "dock", label: "Dock", positive: "foggy dock" }] } }),
    start("save", { target: "slot", path: "scene", slot: { items: [{ id: "pier", label: "Pier", positive: "wooden pier" }] } }),
    start("save", { target: "slot", path: "scene", slot: { items: [{ id: "cliff", label: "Cliff", positive: "sea cliff" }] } }),
    start("save", { target: "adapter", path: "mix", adapter: { prompt_sets: [{ label: "Dusk", positive: "warm dusk" }], default_sets: ["dusk"] } }),
    start("save", { target: "adapter", path: "mix", adapter: { prompt_sets: [{ label: "Dawn", positive: "cool dawn" }], default_sets: ["dawn"] } }),
    start("save", { target: "recipe", path: "portraits", recipe: { params: { cfg: 6.5 } } }),
    start("save", { target: "recipe", path: "portraits", recipe: { params: { steps: 30 } } }),
  ]
  const results = drain()
  for (const id of ids) assert(!results[id].is_error, results[id].content)
  eq(fixture.collections.slots.scene.value.items.map(row => row.id), ["cafe", "market", "dock", "pier", "cliff"])
  eq(fixture.collections.adapters.mix.value.prompt_sets.map(row => row.id), ["base", "coat", "dusk", "dawn"])
  eq(fixture.collections.adapters.mix.value.default_sets, ["dawn"])
  eq(fixture.collections.recipes.portraits.value.params, { aspect: "3:4", cfg: 6.5, steps: 30 })
  // Null clears one key while preserving sibling params.
  ok("save", { target: "recipe", path: "portraits", recipe: { params: { cfg: null } } })
  eq(fixture.collections.recipes.portraits.value.params, { aspect: "3:4", steps: 30 })
  // Adapter default_sets can be reduced or cleared when updating defaults directly.
  ok("save", { target: "adapter", path: "mix", adapter: { default_sets: ["dawn"] } })
  eq(fixture.collections.adapters.mix.value.default_sets, ["dawn"])
  ok("save", { target: "adapter", path: "mix", adapter: { default_sets: [] } })
  eq(fixture.collections.adapters.mix.value.default_sets, [])
  // Repeated inline private child slot updates reuse the existing private slot without duplicates.
  ok("save", { target: "item", path: "character=mira", item: { slots: [{ label: "Outfit", items: [{ id: "vest", label: "Vest", positive: "wool vest" }] }] } })
  ok("save", { target: "item", path: "character=mira", item: { slots: [{ label: "Outfit", items: [{ id: "scarf", label: "Scarf", positive: "knit scarf" }] }] } })
  eq(fixture.collections.slots.character.value.items[0].slots.map(row => row.slot_id), ["mira-outfit"])
  eq(fixture.collections.slots["mira-outfit"].value.items.map(row => row.id), ["coat", "cape", "shirt", "vest", "scarf"])
  assert(!fixture.collections.slots["mira-outfit-2"])
  // Parallel item child slot merge preserves existing child mounts.
  ok("save", { target: "item", path: "character=mira", item: { slots: [mount("scene")] } })
  eq(fixture.collections.slots.character.value.items[0].slots.map(row => row.slot_id), ["mira-outfit", "scene"])
  // Transient revision conflict is transparently retried internally.
  fixture.conflictsRemaining = 1
  const before = fixture.countBatches
  ok("save", { target: "recipe", path: "portraits", recipe: { params: { cfg: 5 } } })
  eq(fixture.countBatches, before + 2)
  eq(fixture.collections.recipes.portraits.value.params.cfg, 5)
})
test("shownDetail refreshes in place for agent edits and sub-item deletes while writes require explicit target", () => {
  composition()
  wb("open", { value: { target: "adapter", path: "mix" } })
  ok("delete", { target: "adapter_set", path: "mix / coat" })
  eq(fixture.state.detail.key, "mix")
  eq(fixture.state.detail.asset.prompt_sets.map(set => set.id), ["base"])
  wb("open", { value: { target: "slot", path: "scene" } })
  ok("save", { target: "item", path: "Scene / Pier", item: { positive: "wooden pier" } })
  eq(fixture.state.detail.key, "scene")
  eq(fixture.state.detail.items.map(row => row.id), ["cafe", "market", "pier"])
  ok("delete", { target: "item", path: "scene=pier" })
  eq(fixture.state.detail.key, "scene")
  eq(fixture.state.detail.items.map(row => row.id), ["cafe", "market"])
  wb("open", { value: { target: "recipe", path: "portraits" } })
  ok("delete", { target: "unmount_slot", path: "portraits / scene" })
  eq(fixture.state.detail.key, "portraits")
  eq(fixture.state.detail.mounts.map(row => row.slot_id), ["character"])
  // Write path never reads shownDetail even when a detail page is open.
  bad("workbench", { op: "attach_adapter", value: "renamed.safetensors" }, /Specify target and path/, "ui")
})
test("Gallery dismiss persists in workbench docs across restarts", () => {
  reset()
  const item = { request: { seed: 4 }, provenance: { recipe_id: "r1" } }
  receiptFrom(item, 1)
  wb("gallery_dismiss", { value: 99 })
  eq(fixture.collections.workbench.gallery_dismissed.value, { schema: 1, ids: [99] })
  eq(fixture.state.dismissed.keys, "|99|")
  // Simulate worker restart: clear in-memory state and refresh from persisted docs.
  fixture.state.dismissed = {}
  wb("refresh")
  eq(fixture.state.dismissed.keys, "|99|")
})
test("studio.look enforces same-session fence, dedupes up to 4 images and omits meta", () => {
  reset()
  const gen1 = ok("generate", { prompt: "harbor" })
  const gen2 = ok("generate", { prompt: "lighthouse" })
  const genOther = ok("generate", { prompt: "secret forest" })
  const h1 = receiptFrom(gen1.backend_task.items[0], 11)
  fixture.media[0].session_uid = "sess-a"
  const h2 = receiptFrom(gen2.backend_task.items[0], 12)
  fixture.media[0].session_uid = "sess-a"
  receiptFrom(genOther.backend_task.items[0], 13)
  fixture.media[0].session_uid = "sess-b"
  bad("look", { images: ["#11"] }, /active chat session/)
  bad("look", { images: ["#13"] }, /unavailable in this chat/, "agent", "sess-a")
  bad("look", { images: ["#11", "#12", "#11", "#12", "#11"] }, /1 to 4/, "agent", "sess-a")
  const looked = ok("look", { images: ["#11", "#12", "#11"] }, "agent", "sess-a")
  eq(looked.attachments, [
    { blob_hash: h1, mime: "image/png", audience: "model_only" },
    { blob_hash: h2, mime: "image/png", audience: "model_only" },
  ])
  assert(!owns(looked.attachments[0], "meta"))
  assert(looked.content.includes("#11") && looked.content.includes("#12"))
})
test("studio.read images supports cross-session lookup, 2 to 4 image diff and session-scoped search", () => {
  reset()
  const g1 = ok("generate", { prompt: "harbor dawn", params: { steps: 20, cfg: 4, seed: 101 } })
  const g2 = ok("generate", { prompt: "harbor dusk", params: { steps: 28, cfg: 4, seed: 202 } })
  const g3 = ok("generate", { prompt: "mountain snow", params: { steps: 20, cfg: 4, seed: 303 } })
  receiptFrom(g1.backend_task.items[0], 21, { effective: { model: "image-a", steps: 20, cfg: 4, sampler: "euler" } })
  fixture.media[0].session_uid = "sess-a"
  receiptFrom(g2.backend_task.items[0], 22, { effective: { model: "image-a", steps: 28, cfg: 4, sampler: "euler" } })
  fixture.media[0].session_uid = "sess-b"
  receiptFrom(g3.backend_task.items[0], 23, { effective: { model: "image-a", steps: 20, cfg: 4, sampler: "euler" } })
  fixture.media[0].session_uid = "sess-a"
  // Single image lookup works cross-session by explicit ordinal.
  const single = ok("read", { section: "images", path: "#22" }, "agent", "sess-a")
  assert(single.content.includes("#22") && single.content.includes("harbor dusk") && single.content.includes("steps 28"))
  // Parameter diff shows only differing fields and collapses shared fields into Same.
  const diff = ok("read", { section: "images", images: ["#21", "#22"] }, "agent", "sess-a")
  assert(diff.content.includes("steps: #21=20 | #22=28"))
  assert(diff.content.includes("prompt: #21=harbor dawn | #22=harbor dusk"))
  assert(diff.content.includes("Same:") && diff.content.includes("cfg=4"))
  assert(!diff.content.includes("cfg: #21"))
  // Listing and keyword search require session_uid and stay within the active session.
  bad("read", { section: "images" }, /active chat session/)
  const listed = ok("read", { section: "images" }, "agent", "sess-a")
  assert(listed.content.includes("#21") && listed.content.includes("#23") && !listed.content.includes("#22"))
  const searched = ok("read", { section: "images", query: "mountain" }, "agent", "sess-a")
  assert(searched.content.includes("#23") && !searched.content.includes("#21"))
})
test("modify_of inherits frozen request with overrides, new seed, conflict checks and digest checks", () => {
  reset()
  const g1 = ok("generate", { prompt: "harbor dawn", params: { steps: 20, cfg: 4, seed: 777 }, adapters: [{ file: "mix.safetensors", scale: 0.7 }] })
  receiptFrom(g1.backend_task.items[0], 31)
  bad("generate", { modify_of: "#31", replay_of: "#31" }, /only one of/)
  bad("generate", { modify_of: "#31", recipe: "portraits" }, /cannot take recipe/)
  const planned = ok("plan", { modify_of: "#31", prompt: "harbor dusk", params: { steps: 30 } })
  assert(planned.content.includes("Ready") && planned.content.includes("Seed: random"))
  const gen = ok("generate", { modify_of: "#31", prompt: "harbor dusk", params: { steps: 30 } })
  const item = gen.backend_task.items[0]
  eq(item.request.prompt, "harbor dusk")
  eq(item.request.steps, 30)
  eq(item.request.cfg, 4)
  assert(item.request.seed !== 777)
  eq(item.provenance.derivation, "modify")
  eq(item.provenance.source_ordinal, 31)
  // Pending display metadata is attached and bounded.
  assert(item.display && typeof item.display === "object" && !Array.isArray(item.display))
  assert(utf8Size(JSON.stringify(item.display)) <= 1024)
  eq(item.display.derivation, "modify")
  // Sweep with modify_of.
  const sweep = ok("generate", { modify_of: "#31", vary: { target: "cfg", values: [3, 5, 7] } })
  eq(sweep.backend_task.items.length, 3)
  eq(sweep.backend_task.items.map(row => row.request.cfg), [3, 5, 7])
  // Digest blocker enforced like vary_of.
  fixture.catalog.loras[0].sha256 = "lora-changed"
  bad("generate", { modify_of: "#31", prompt: "harbor dusk" }, /has changed since #31/)
})
test("Gallery searches prompts and adapter names and projects image references", () => {
  reset()
  const g1 = ok("generate", { prompt: "red lantern", adapters: [{ file: "mix.safetensors", scale: 0.8 }] })
  const g2 = ok("generate", { prompt: "blue ocean" })
  const h1 = receiptFrom(g1.backend_task.items[0], 41)
  const h2 = receiptFrom(g2.backend_task.items[0], 42)
  eq(gallery({ q: "lantern" }).items.map(row => row.ordinal), [41])
  eq(gallery({ adapter: "mix.safetensors" }).items.map(row => row.ordinal), [41])
  eq(gallery({}).items.map(row => [row.ref, row.hash]), [["#42", h2], ["#41", h1]])
})
test("compare_adapter prepares strength sweep and Save as creates a new recipe", () => {
  composition()
  wb("compare_adapter", { id: "mix.safetensors" })
  eq(fixture.state.workbench.draft.mode, "compare")
  eq(fixture.state.workbench.draft.vary.target, "adapter:mix.safetensors")
  eq(fixture.state.workbench.draft.vary.values, [0, 0.4, 0.8, 1])
  // Save as on a named recipe creates a separate recipe instead of overwriting.
  ok("workbench", { op: "switch", value: "portraits" }, "ui")
  ok("workbench", { op: "save", value: "Portraits Copy" }, "ui")
  assert(owns(fixture.collections.recipes, "portraits"))
  assert(owns(fixture.collections.recipes, "portraits-copy"))
  eq(fixture.state.workbench.recipe_id, "portraits-copy")
})
test("Create focus follows Keep and clears only for a new UI image run or its own deletion", () => {
  composition()
  wb("switch", { value: "portraits" })
  const task = ok("generate", { base: "workbench" }, "ui").backend_task
  const hash = receiptFrom(task.items[0], 41)
  receiptFrom(task.items[0], 42)
  wb("focus_image", { image: "#41" })
  eq(fixture.state.focus.images[0].hash, hash)
  wb("keep_image", { image: "#41", value: true })
  eq(fixture.state.focus.images[0].kept, true)
  ok("generate", { prompt: "A chat image" }, "agent", "session-1")
  eq(fixture.state.focus.images[0].id, "#41")
  ok("generate", { base: "workbench" }, "ui")
  eq(fixture.state.focus, {})
  wb("focus_image", { image: "#41" })
  ok("upscale", { image: "#41", scale: 2 }, "ui")
  eq(fixture.state.focus, {})
  wb("focus_image", { image: "#41" })
  wb("keep_image", { image: "#41", value: false })
  ok("delete", { target: "images", ordinals: [42] }, "ui")
  eq(fixture.state.focus.images[0].id, "#41")
  ok("delete", { target: "images", ordinals: [41] }, "ui")
  eq(fixture.state.focus, {})
})

test("Create Compare exposes discrete candidates by query and preserves selected labels", () => {
  composition()
  wb("switch", { value: "portraits" })
  wb("compare_row", { value: "scene" })
  eq(fixture.state.workbench.draft.mode, "compare")
  eq(fixture.state.workbench.compare_picker, { category: "slot_items", slot_id: "scene" })
  const { items } = ok("query", { op: "picker", ...fixture.state.workbench.compare_picker })
  eq(items.map(row => row.id), ["cafe", "market"])
  wb("toggle_vary_value", { value: "market" })
  wb("toggle_vary_value", { value: "cafe" })
  eq(fixture.state.workbench.compare_chips, [
    { value: "market", label: "Night market" }, { value: "cafe", label: "Café" },
  ])
  const run = ok("generate", { base: "workbench" }, "ui").backend_task
  eq(run.items.map(row => row.provenance.cell_label), ["Night market", "Café"])
  wb("toggle_vary_value", { value: "market" })
  eq(fixture.state.workbench.vary_values, ["cafe"])
  wb("compare_row", { value: "model" })
  eq(fixture.state.workbench.compare_picker, { category: "models" })
  put("blocks", "rain", { schema: 1, id: "rain", kind: "scene", overlayable: true, name: "Rain", positive: "blue rain" })
  wb("add_part", { value: "rain" })
  wb("compare_row", { value: "added_part:part:0" })
  eq(fixture.state.workbench.compare_picker, { category: "parts", kind: "scene" })
})

test("Save defaults clears only writable changes and Save as keeps the copied part and independent adapter", () => {
  composition()
  put("blocks", "rain", { schema: 1, id: "rain", kind: "scene", overlayable: true, name: "Rain", positive: "blue rain" })
  wb("switch", { value: "portraits" })
  wb("add_part", { value: "rain" })
  wb("set_adapter", { file: "raw.safetensors", value: { weights: true, scale: 0.7 } })
  eq(fixture.state.workbench.can_save_defaults, false)
  eq(fixture.state.workbench.modified, true)
  eq(fixture.state.workbench.adapter_summary_parts, [{ text: "2 on", modified: true }])
  assert(fixture.state.workbench.prompt_summary.every(segment => typeof segment.text === "string"))
  wb("set_param", { field: "seed", value: 42 })
  eq(fixture.state.workbench.can_save_defaults, true)
  wb("save")
  eq(fixture.state.workbench.can_save_defaults, false)
  eq(fixture.state.workbench.modified, true)
  wb("save", { value: "Rain Portrait" })
  eq(fixture.state.workbench.modified, false)
  eq(fixture.state.workbench.part_rows, [])
  eq(fixture.collections.recipes["rain-portrait"].value.saved_parts, ["rain"])
  eq(fixture.collections.recipes.portraits.value.saved_parts, undefined)
  wb("reset_stage")
  assert(fixture.state.workbench.positive.includes("blue rain"))
  eq(fixture.state.workbench.adapter_rows.find(row => row.file === "raw.safetensors").scale, 0.7)
})

test("multi-model same-filename adapters stay distinct and loras_complete false pauses missing checks", () => {
  reset()
  fixture.catalog.models[1].image_capabilities.supports_loras = true
  fixture.catalog.loras = [
    { model: "image-a", name: "shared.safetensors", sha256: "sha-a", trigger_words: ["alpha"] },
    { model: "image-b", name: "shared.safetensors", sha256: "sha-b", trigger_words: ["beta"] },
  ]
  const files = collection("adapters", { q: "shared" }).items
  eq(files.length, 2)
  eq(files.map(row => row.route), ["adapter:image-a:shared.safetensors", "adapter:image-b:shared.safetensors"])
  const data = liveData()
  eq(profileFor(data, fixture.catalog, "shared.safetensors", "image-a").adapter.sha256, "sha-a")
  eq(profileFor(data, fixture.catalog, "shared.safetensors", "image-b").adapter.sha256, "sha-b")
  // When loras_complete is false, missing checks and relink are paused and warning flag is exposed.
  put("adapters", "ghost", { schema: 1, id: "ghost", file: "gone.safetensors", label: "Ghost", default_scale: 0.8,
    default_sets: [], prompt_sets: [], last_seen_sha256: "sha-a" })
  fixture.catalog.loras_complete = false
  wb("refresh")
  eq(fixture.state.workbench.catalog_incomplete, true)
  wb("open", { value: { route: "adapter:ghost" } })
  eq(fixture.state.detail.catalog_incomplete, true)
  eq(fixture.state.detail.missing, false)
  eq(fixture.state.detail.relink, null)
  const plan = ok("plan", { prompt: "coast", adapters: [{ file: "gone.safetensors", scale: 0.8 }] })
  assert(plan.content.startsWith("Ready"))
  bad("save", { target: "adapter", path: "ghost", adapter: { relink_to: "shared.safetensors" } }, /paused/)
})
test("multi-model @<model> adapter keys support acknowledge and narrow-screen default_scale edits", () => {
  reset()
  fixture.catalog.models[1].image_capabilities.supports_loras = true
  fixture.catalog.loras = [
    { model: "image-a", name: "shared.safetensors", sha256: "sha-a-new", trigger_words: ["alpha"] },
    { model: "image-b", name: "shared.safetensors", sha256: "sha-b-new", trigger_words: ["beta"] },
  ]
  put("adapters", "shared", { schema: 1, id: "shared", file: "shared.safetensors", label: "Shared", default_scale: 0.7,
    default_sets: [], prompt_sets: [], last_seen_sha256: "sha-old" })
  wb("refresh")
  const rows = collection("adapters", { q: "shared" }).items
  eq(rows.map(row => row.id), ["shared@image-a", "shared@image-b"])
  // Acknowledge on image-b composite key writes image-b's sha256 without throwing Unknown adapter.
  ok("workbench", { op: "acknowledge", id: "shared@image-b" }, "ui")
  eq(fixture.collections.adapters.shared.value.last_seen_sha256, "sha-b-new")
  // Narrow-screen default_scale edit passes composite key + file and updates existing profile.
  ok("save", { target: "adapter", path: "shared@image-a", adapter: { file: "shared.safetensors", default_scale: 0.55 } }, "ui")
  eq(fixture.collections.adapters.shared.value.default_scale, 0.55)
})
test("agent studio.delete target images enforces calling session fence while ui gallery deletes globally", () => {
  composition()
  const gen = ok("generate", { recipe: "portraits", params: { seed: 91 } }).backend_task.items[0]
  const h1 = receiptFrom(gen, 51)
  const h2 = receiptFrom(gen, 52)
  assert(h1 && h2)
  // Removed studio.delete_images tool is rejected.
  bad("delete_images", { ordinals: [51] }, /Unknown Image Studio tool/, "agent", "session-51")
  // Agent without sessionUid fails closed and never falls back to global deletion.
  bad("delete", { target: "images", ordinals: [52] }, /active chat session/, "agent", null)
  bad("delete", { target: "images", ordinals: [52] }, /active chat session/, "agent", "   ")
  // Agent in session-51 cannot delete session-52's image.
  bad("delete", { target: "images", ordinals: [52] }, /unavailable in this chat/, "agent", "session-51")
  // Agent in session-51 can delete session-51's own image.
  ok("delete", { target: "images", ordinals: [51] }, "agent", "session-51")
  // UI caller can still delete session-52's image globally.
  ok("delete", { target: "images", ordinals: [52] }, "ui", null)
})
test("agent studio.upscale and studio.save keep enforce calling session fence while ui remains global", () => {
  composition()
  const gen = ok("generate", { recipe: "portraits", params: { seed: 95 } }).backend_task.items[0]
  const h1 = receiptFrom(gen, 1)
  const h2 = receiptFrom(gen, 2)
  assert(h1 && h2)
  // Agent without sessionUid fails closed on upscale and keep.
  bad("upscale", { image: "#1" }, /Image upscale requires an active chat session/, "agent", null)
  bad("save", { target: "keep", images: ["#1"], keep: true }, /active chat session/, "agent", null)
  // Agent in session-2 cannot upscale or change keep state of session-1's image.
  bad("upscale", { image: "#1" }, /unavailable in this chat/, "agent", "session-2")
  bad("save", { target: "keep", images: ["#1"], keep: true }, /unavailable in this chat/, "agent", "session-2")
  // Same-session agent succeeds.
  ok("upscale", { image: "#2", scale: 2 }, "agent", "session-2")
  ok("save", { target: "keep", images: ["#2"], keep: true }, "agent", "session-2")
  eq(fixture.pins[h2], true)
  // UI caller remains workspace-global without sessionUid.
  ok("upscale", { image: "#1", scale: 2 }, "ui", null)
  ok("save", { target: "keep", images: ["#1"], keep: true }, "ui", null)
  eq(fixture.pins[h1], true)
})
test("Save as and save_as_recipe reject duplicate recipe names", () => {
  composition()
  ok("workbench", { op: "switch", value: "portraits" }, "ui")
  bad("workbench", { op: "save", value: "Portraits" }, /already exists/, "ui")
  const gen = ok("generate", { recipe: "portraits", params: { seed: 92 } }).backend_task.items[0]
  receiptFrom(gen, 61)
  bad("workbench", { op: "save_as_recipe", image: "#61", value: "Portraits" }, /already exists/, "ui")
})
test("adapter detail preserves label without title override, exposes profile_label and per-file on_disk", () => {
  reset()
  fixture.catalog.models[1].image_capabilities.supports_loras = true
  fixture.catalog.loras = [
    { model: "image-a", name: "cinematic.safetensors", sha256: "sha-a", trigger_words: ["film"] },
    { model: "image-b", name: "cinematic.safetensors", sha256: "sha-b", trigger_words: ["film"] },
  ]
  put("adapters", "cinematic", { schema: 1, id: "cinematic", file: "cinematic.safetensors", label: "Cinematic Light", default_scale: 0.75, default_sets: [], prompt_sets: [] })
  put("adapters", "ghost", { schema: 1, id: "ghost", file: "gone.safetensors", label: "Ghost", default_scale: 0.5, default_sets: [], prompt_sets: [] })
  fixture.catalog.loras_complete = false
  wb("refresh")
  ok("workbench", { op: "open", value: { target: "adapter", path: "cinematic@image-a" } }, "ui")
  eq(fixture.state.detail.title, undefined)
  eq(fixture.state.detail.label, "Cinematic Light (image-a)")
  eq(fixture.state.detail.profile_label, "Cinematic Light")
  eq(fixture.state.detail.file_title, "cinematic.safetensors (image-a)")
  eq(fixture.state.detail.on_disk, true)
  eq(fixture.state.detail.missing, false)
  ok("workbench", { op: "open", value: { target: "adapter", path: "ghost" } }, "ui")
  eq(fixture.state.detail.title, undefined)
  eq(fixture.state.detail.label, "Ghost")
  eq(fixture.state.detail.on_disk, false)
  eq(fixture.state.detail.missing, false)
})
test("loras_complete false emits Create warning issue for enabled unverified adapter", () => {
  reset()
  fixture.catalog.loras = [{ model: "image-a", name: "present.safetensors", sha256: "sha-p" }]
  put("adapters", "ghost", { schema: 1, id: "ghost", file: "gone.safetensors", label: "Ghost", default_scale: 0.8, default_sets: [], prompt_sets: [] })
  ok("workbench", { op: "set_adapter", file: "gone.safetensors", value: { enabled: true, scale: 0.8 } }, "ui")
  fixture.catalog.loras_complete = false
  wb("refresh")
  const warnings = fixture.state.workbench.issues.filter(row => row.severity === "warning")
  eq(warnings.length, 1)
  eq(warnings[0].message, "'gone.safetensors' could not be verified because some adapter files could not be read.")
  eq(warnings[0].action, null)
  // Real backend /loras warnings still get the Turn off adapters action.
  wb("prompt", { value: "portrait" })
  fixture.planIssues = [{ severity: "warning", pointer: "/loras", message: "Adapter scale exceeds recommended range" }]
  wb("refresh")
  fixture.planIssues = null
  const backendWarn = fixture.state.workbench.issues.find(row => row.message.includes("recommended range"))
  eq(backendWarn.action, { op: "disable_adapters", label: "Turn off adapters" })
})
test("studio.read routes #image path and images array automatically when section is omitted or overview", () => {
  composition()
  const gen1 = ok("generate", { recipe: "portraits", params: { seed: 101 } }).backend_task.items[0]
  const gen2 = ok("generate", { recipe: "portraits", params: { seed: 102, cfg: 9 } }).backend_task.items[0]
  receiptFrom(gen1, 71)
  receiptFrom(gen2, 72)
  const single = ok("read", { path: "#71" })
  assert(single.content.includes("#71"))
  const diff = ok("read", { images: ["#71", "#72"] })
  assert(diff.content.includes("#71") && diff.content.includes("#72"))
  const overviewSingle = ok("read", { section: "overview", path: "#71" })
  assert(overviewSingle.content.includes("#71"))
})
test("batch studio.upscale plans once per unique source, preserves lineage and validates inputs", () => {
  composition()
  const gen1 = ok("generate", { recipe: "portraits", picks: { outfit: "cape" }, params: { seed: 201 } }).backend_task.items[0]
  const gen2 = ok("generate", { recipe: "portraits", picks: { outfit: "coat" }, params: { seed: 202 } }).backend_task.items[0]
  const h1 = receiptFrom(gen1, 81)
  const h2 = receiptFrom(gen2, 82)
  bad("upscale", {}, /at least one image/, "ui")
  bad("upscale", { image: "#81", images: ["#81"] }, /not both/, "ui")
  bad("upscale", { images: [] }, /1 to 16/, "ui")
  bad("upscale", { images: Array.from({ length: 17 }, () => "#81") }, /up to 16/, "ui")
  bad("upscale", { images: ["#81", "#999"] }, /unavailable/, "ui")
  const batch = ok("upscale", { images: ["#81", "#82"], scale: 4 }, "ui")
  eq(batch.backend_task.items.length, 2)
  eq(batch.backend_task.summary_header, "Upscale 2 images 4×")
  eq(batch.backend_task.items.map(item => item.input_blob), [h1, h2])
  eq(batch.backend_task.items.map(item => item.provenance.origin_ordinal), [81, 82])
  eq(batch.backend_task.items.map(item => item.provenance.derivation), ["upscale", "upscale"])
  eq(batch.backend_task.items.map(item => item.provenance.upscale_scale), [4, 4])
  eq(batch.backend_task.items.map(item => item.provenance.cell_label), ["4× of #81 / Cape", "4× of #82"])
  // Duplicate source images deduplicate vf.image.plan calls.
  const beforePlans = fixture.calls.filter(frame => frame.method === "vf.image.plan").length
  const deduped = ok("upscale", { images: ["#81", "#81"], scale: 2 }, "ui")
  const afterPlans = fixture.calls.filter(frame => frame.method === "vf.image.plan").length
  eq(deduped.backend_task.items.length, 2)
  eq(afterPlans - beforePlans, 1)
})
test("vary.target prompt compares prompts while keeping recipe, picks, adapters and honest seeds", () => {
  composition()
  const planned = ok("plan", {
    recipe: "portraits", picks: { outfit: "cape" }, negative_prompt: "blurry",
    params: { cfg: 6.5 }, vary: { target: "prompt", values: ["at dusk", "in rain"] },
  })
  assert(planned.content.includes("Prompt × 2 (seed random)"))
  assert(planned.content.includes("at dusk") && planned.content.includes("in rain"))
  const gen = ok("generate", {
    recipe: "portraits", picks: { outfit: "cape" }, negative_prompt: "blurry",
    params: { cfg: 6.5 }, vary: { target: "prompt", values: ["at dusk", "in rain"] },
  })
  eq(gen.backend_task.items.length, 2)
  const [a, b] = gen.backend_task.items
  eq(a.request.seed, b.request.seed)
  eq(a.request.cfg, 6.5)
  eq(b.request.cfg, 6.5)
  assert(a.request.prompt.includes("at dusk") && a.request.prompt.includes("velvet cape"))
  assert(b.request.prompt.includes("in rain") && b.request.prompt.includes("velvet cape"))
  assert(a.request.negative_prompt.includes("blurry") && b.request.negative_prompt.includes("blurry"))
  eq(a.request.loras, b.request.loras)
  eq([a.provenance.cell_label, b.provenance.cell_label], ["at dusk", "in rain"])
  bad("plan", { vary: { target: "prompt", values: ["valid", ""] } }, /Prompt is required/)
  bad("plan", { vary: { target: "prompt", values: ["valid", 123] } }, /Prompt is required/)
  bad("plan", { vary: { target: "prompt", values: ["only one"] } }, /2 to 16/)
  // UI Compare axis capitalizes parameter labels, uses | for Prompt, and collapses Prompt to Varies.
  wb("mode", { value: "compare" })
  eq(fixture.state.workbench.vary_targets, undefined)
  wb("vary_target", { value: "cfg" })
  wb("vary_target", { value: "prompt" })
  wb("vary_values", { value: "a cat, on sofa | a dog, in park" })
  eq(fixture.state.workbench.draft.vary.values, ["a cat, on sofa", "a dog, in park"])
  eq(fixture.state.workbench.vary_text, "a cat, on sofa | a dog, in park")
  // Round-tripping vary_text keeps 2 comma-containing prompts intact.
  wb("vary_values", { value: fixture.state.workbench.vary_text })
  eq(fixture.state.workbench.draft.vary.values, ["a cat, on sofa", "a dog, in park"])
  wb("mode", { value: "single" })
  eq(fixture.state.workbench.draft.mode, "single")
})
test("findCatalogLora does not cross-bind a single file belonging to another explicit model", () => {
  reset()
  fixture.catalog.models[1].image_capabilities.supports_loras = true
  fixture.catalog.loras = [{ model: "image-b", name: "only-b.safetensors", sha256: "sha-b" }]
  put("adapters", "only-b", { schema: 1, id: "only-b", file: "only-b.safetensors", label: "Only B", default_scale: 0.7, default_sets: [], prompt_sets: [] })
  ok("workbench", { op: "set_param", field: "model", value: "image-a" }, "ui")
  ok("workbench", { op: "set_adapter", file: "only-b.safetensors", value: { enabled: true, scale: 0.7 } }, "ui")
  const missing = fixture.state.workbench.issues.find(row => row.severity === "error" && row.message.includes("only-b.safetensors"))
  assert(missing, "image-a must report only-b.safetensors missing instead of binding image-b's entry")
  ok("workbench", { op: "set_param", field: "model", value: "image-b" }, "ui")
  const missingOnB = fixture.state.workbench.issues.find(row => row.severity === "error" && row.message.includes("only-b.safetensors"))
  eq(missingOnB, undefined)
})
test("Gallery adapter filter normalizes prefixed historical paths through fileName", () => {
  composition()
  const gen = ok("generate", { recipe: "portraits", params: { seed: 210 } }).backend_task.items[0]
  const legacy = {
    ...gen,
    provenance: {
      ...gen.provenance,
      adapters: [{ path: "./sub\\mira.safetensors", name: "./sub\\mira.safetensors", scale: 0.8 }],
      frozen_request: { ...gen.request, loras: [{ path: "./sub\\mira.safetensors", scale: 0.8 }] },
    },
  }
  receiptFrom(legacy, 120)
  eq(gallery({ adapter: "sub/mira.safetensors" }).items.map(row => row.ordinal), [120])
})
test("Gallery projects only kept images and upscale strips trailing scale", () => {
  composition()
  const item = { request: { seed: 7 }, provenance: { recipe_id: "portraits" } }
  for (let i = 1; i <= 5; i++) receiptFrom(item, i)
  wb("keep_image", { image: "#1", value: true })
  eq(gallery({ kept: true }).items.map(row => row.key), ["#1"])
  const batch = ok("upscale", { images: ["#1", "#2"], model: "upscale-a", scale: 4 }, "ui").backend_task
  eq(batch.summary_header, "Upscale 2 images 4×")
  eq(batch.items[0].provenance.group, "Upscale 2 images")
})
const encodeBytes = bytes => {
  let out = ""
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i], b1 = bytes[i + 1], b2 = bytes[i + 2]
    out += B64_CHARS[b0 >> 2] + B64_CHARS[((b0 & 3) << 4) | ((b1 ?? 0) >> 4)]
    out += b1 === undefined ? "=" : B64_CHARS[((b1 & 15) << 2) | ((b2 ?? 0) >> 6)]
    out += b2 === undefined ? "=" : B64_CHARS[b2 & 63]
  }
  return out
}
const encodeBase64Utf8 = value => {
  const bytes = []
  for (const ch of value) {
    const cp = ch.codePointAt(0)
    if (cp < 0x80) bytes.push(cp)
    else if (cp < 0x800) bytes.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f))
    else if (cp < 0x10000) bytes.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f))
    else bytes.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 0x3f), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f))
  }
  return encodeBytes(bytes)
}
test("Adapter Civitai lookup enforces two-step confirmation, SHA-256 hygiene, explicit apply and cleanup", () => {
  composition()
  const upperHash = "A1B2C3D4E5F60718293A4B5C6D7E8F90A1B2C3D4E5F60718293A4B5C6D7E8F90"
  const lowerHash = upperHash.toLowerCase()
  fixture.catalog.loras = [
    { model: "image-a", name: "valid.safetensors", sha256: upperHash, trigger_words: ["local"] },
    { model: "image-a", name: "short.safetensors", sha256: "not-a-sha256" },
    { model: "image-a", name: "other.safetensors", sha256: "b".repeat(64) },
  ]
  put("adapters", "valid", {
    schema: 1, id: "valid", file: "valid.safetensors", label: "My Custom Label",
    default_scale: 0.8, default_sets: ["keep"],
    prompt_sets: [{ id: "keep", label: "Keep", positive: "existing words", negative: "" }],
  })
  put("adapters", "missing", {
    schema: 1, id: "missing", file: "gone.safetensors", label: "Gone",
    default_scale: 1, default_sets: [], prompt_sets: [], last_seen_sha256: lowerHash,
  })
  const httpRequests = []
  fixture.httpHandler = params => {
    httpRequests.push(params)
    const payload = {
      name: "v2.0\x07\nfinal",
      baseModel: "SDXL 1.0",
      model: { name: "Film\tGrain\x00Pro Café" },
      trainedWords: [
        "  cinematic\nlighting  ",
        "CINEMATIC LIGHTING",
        "x".repeat(240),
        ...Array.from({ length: 40 }, (_, i) => `word_${i}`),
      ],
    }
    return { status: 200, headers: [["content-type", "application/json"]], body_base64: encodeBase64Utf8(JSON.stringify(payload)) }
  }
  wb("open", { value: { target: "adapter", path: "short.safetensors" } })
  eq(fixture.state.detail.civitai_eligible, false)
  eq(fixture.state.detail.civitai, null)
  wb("open", { value: { target: "adapter", path: "missing" } })
  eq(fixture.state.detail.civitai_eligible, false)
  wb("open", { value: { target: "adapter", path: "valid" } })
  eq(fixture.state.detail.civitai_eligible, true)
  eq(fixture.state.detail.civitai, null)
  eq(httpRequests.length, 0)
  bad("workbench", { op: "civitai_lookup", id: "valid" }, /Confirm the Civitai lookup/, "ui")
  eq(httpRequests.length, 0)
  wb("civitai_prepare", { id: "valid" })
  eq(fixture.state.detail.civitai, { stage: "confirm" })
  eq(httpRequests.length, 0)
  wb("civitai_dismiss")
  eq(fixture.state.detail.civitai, null)
  wb("civitai_prepare", { id: "valid" })
  wb("civitai_lookup", { id: "valid" })
  eq(httpRequests.length, 1)
  eq(httpRequests[0], {
    url: `https://civitai.com/api/v1/model-versions/by-hash/${lowerHash}`,
    method: "GET",
    headers: [["Accept", "application/json"]],
  })
  const match = fixture.state.detail.civitai
  eq(match.stage, "result")
  eq(match.model_name, "Film Grain Pro Café")
  eq(match.version_name, "v2.0 final")
  eq(match.base_model, "SDXL 1.0")
  eq(match.trained_words.length, 32)
  eq(match.trained_words[0], "cinematic lighting")
  eq(match.trained_words[1].length, 200)
  eq(match.label_applied, false)
  eq(match.triggers_applied, false)
  eq(fixture.collections.adapters.valid.value.label, "My Custom Label")
  eq(fixture.collections.adapters.valid.value.prompt_sets.length, 1)
  wb("civitai_apply", { id: "valid", field: "label" })
  eq(fixture.collections.adapters.valid.value.label, "Film Grain Pro Café")
  eq(fixture.state.detail.civitai.label_applied, true)
  eq(fixture.state.detail.civitai.triggers_applied, false)
  eq(fixture.collections.adapters.valid.value.prompt_sets.length, 1)
  wb("civitai_apply", { id: "valid", field: "triggers" })
  eq(fixture.collections.adapters.valid.value.prompt_sets.length, 2)
  eq(fixture.state.detail.civitai.triggers_applied, true)
  eq(fixture.collections.adapters.valid.value.prompt_sets[0].positive, "existing words")
  eq(fixture.collections.adapters.valid.value.prompt_sets[1].label, "Civitai triggers")
  assert(fixture.collections.adapters.valid.value.prompt_sets[1].positive.startsWith("cinematic lighting, "))
  wb("civitai_apply", { id: "valid", field: "triggers" })
  eq(fixture.collections.adapters.valid.value.prompt_sets.length, 2)
  wb("open", { value: { target: "slot", path: "Scene" } })
  eq(adapterLookup, null)
  wb("open", { value: { target: "adapter", path: "other.safetensors" } })
  eq(fixture.state.detail.civitai, null)
  fixture.httpHandler = () => ({ status: 404, headers: [], body_base64: encodeBase64Utf8("{\"error\":\"Model not found\"}") })
  wb("civitai_prepare", { id: "other.safetensors" })
  wb("civitai_lookup", { id: "other.safetensors" })
  eq(fixture.state.detail.civitai, { stage: "not_found", message: "No match found on Civitai for this checksum." })
  fixture.httpHandler = () => ({ status: 502, headers: [], body_base64: encodeBase64Utf8("<html><body>Bad Gateway</body></html>") })
  wb("civitai_prepare", { id: "other.safetensors" })
  wb("civitai_lookup", { id: "other.safetensors" })
  eq(fixture.state.detail.civitai, { stage: "error", message: "Civitai returned HTTP 502." })
  fixture.httpHandler = () => ({ status: 200, headers: [], body_base64: encodeBase64Utf8("<html>not json</html>") })
  wb("civitai_prepare", { id: "other.safetensors" })
  wb("civitai_lookup", { id: "other.safetensors" })
  eq(fixture.state.detail.civitai, { stage: "error", message: "Civitai returned an unreadable response." })
  fixture.httpHandler = () => { throw new Error("network_endpoint_denied") }
  wb("civitai_prepare", { id: "other.safetensors" })
  wb("civitai_lookup", { id: "other.safetensors" })
  eq(fixture.state.detail.civitai, { stage: "error", message: "Network access to civitai.com is blocked." })
  assert(collection("adapters").total > 0)
  wb("civitai_dismiss")
  eq(adapterLookup, null)
})
test("Civitai UTF-8 decoder, sanitizer, multi-model apply and manifest TLS stay safe", () => {
  composition()
  const hasLone = s => /\\ud[89a-f][0-9a-f]{2}/i.test(JSON.stringify(s))
  const edge = cleanCivitaiText("a".repeat(159) + "🎨", 160), cut = cleanCivitaiText("a".repeat(160) + "🎨", 160)
  eq([edge, hasLone(edge), cut, hasLone(cut), cleanCivitaiText("\ud800")], ["a".repeat(159) + "🎨", false, "a".repeat(160), false, null])
  const scrubbed = cleanCivitaiText("hi\u202e\u2066\u200b\ufeff\u{e0041}\ud800ok", 160)
  eq([scrubbed, /[\ud800-\udfff]/.test(scrubbed)], ["hiok", false])
  const cesu8 = decodeBase64Utf8(encodeBytes([0xed, 0xa0, 0x80]))
  eq([cesu8, /[\ud800-\udfff]/.test(cesu8), decodeBase64Utf8(encodeBytes([0xc0, 0xaf]))], ["\ufffd", false, "\ufffd\ufffd"])
  const parsed = JSON.parse(decodeBase64Utf8(encodeBytes([
    ...Array.from('{"model":{"name":"ok', c => c.charCodeAt(0)), 0xe2, 0x82, 0x22, ...Array.from("}}", c => c.charCodeAt(0)),
  ])))
  eq([parsed.model.name, hasLone(parsed)], ["ok\ufffd", false])
  fixture.catalog.loras = [
    { model: "image-a", name: "shared.safetensors", sha256: "d".repeat(64) },
    { model: "image-b", name: "shared.safetensors", sha256: "c".repeat(64) },
  ]
  fixture.httpHandler = () => ({ status: 200, headers: [], body_base64: encodeBase64Utf8(JSON.stringify({ model: { name: "Shared B" }, trainedWords: ["tag_b"] })) })
  wb("open", { value: { target: "adapter", path: "shared.safetensors@image-b" } })
  wb("civitai_prepare", { id: "shared.safetensors@image-b" })
  wb("civitai_lookup", { id: "shared.safetensors@image-b" })
  wb("civitai_apply", { id: "shared.safetensors@image-b", field: "label" })
  wb("civitai_apply", { id: "shared.safetensors@image-b", field: "triggers" })
  eq([fixture.state.detail.civitai.label_applied, fixture.state.detail.civitai.triggers_applied], [true, true])
  if (typeof require === "function") {
    const toml = require("node:fs").readFileSync(require("node:path").join(__dirname, "plugin.toml"), "utf8")
    const netSection = toml.match(/\[capabilities\.network\][\s\S]*?(?=\n\[|$)/)
    assert(netSection && netSection[0].includes('endpoints = ["civitai.com:443"]') && /\btls\s*=\s*true\b/.test(netSection[0]), "plugin.toml must pin civitai.com:443 with tls = true")
  }
})
test("Full scale 219 recipes, 1118 adapters, 35 parts and 1023 slot items keep every state publish under 60 KB", () => {
  reset()
  fixture.catalog.loras = Array.from({ length: 1118 }, (_, i) => ({
    name: `lora-${String(i).padStart(4, "0")}.safetensors`,
    model: "image-a",
    sha256: `sha-${i}`,
    trigger_words: [`trig_${i}`],
  }))
  for (let b = 0; b < 35; b++) {
    put("blocks", `part-${String(b).padStart(2, "0")}`, {
      schema: 1, id: `part-${String(b).padStart(2, "0")}`, name: `Scene Part ${b}`,
      overlayable: b < 25, positive: `cinematic scene ${b}, rain reflections`, negative: "",
      adapters: [], slots: [], defaults: {}, sequence: null, subject_ids: [], model_families: [], layout: b === 0 ? { regions: [] } : null,
    })
  }
  for (let s = 0; s < 35; s++) {
    const count = s < 8 ? 30 : 29
    const items = Array.from({ length: count }, (_, j) => ({
      id: `item-${s}-${j}`,
      label: `Option ${s}-${j}`,
      positive: `detailed prompt clause for slot ${s} option ${j} with cinematic lighting`,
      negative: `bad quality artifact ${s} ${j}`,
      loras: j === 0 ? [{ file: `lora-${String(s).padStart(4, "0")}.safetensors`, scale: 0.7 }] : [],
      slots: [],
    }))
    put("slots", `slot-${String(s).padStart(2, "0")}`, {
      schema: 1, id: `slot-${String(s).padStart(2, "0")}`, label: `Slot ${s}`, shared: true,
      selection: "single", allow_none: true, none_label: "None", default: [], items,
    })
  }
  for (let r = 0; r < 219; r++) {
    put("recipes", `recipe-${String(r).padStart(3, "0")}`, {
      schema: 1, id: `recipe-${String(r).padStart(3, "0")}`, name: `Character Preset ${r}`,
      model: "image-a",
      prefix: { positive: `masterpiece portrait preset ${r}, studio photography`, loras: [] },
      slots: [{ slot_id: `slot-${String(r % 35).padStart(2, "0")}` }],
      defaults: {}, suffix_positive: "high detail", params: {},
    })
  }
  for (let a = 0; a < 1118; a++) {
    put("adapters", `prof-${String(a).padStart(4, "0")}`, {
      schema: 1, id: `prof-${String(a).padStart(4, "0")}`,
      file: `lora-${String(a).padStart(4, "0")}.safetensors`,
      label: `Adapter Profile ${a}`, default_scale: 0.8, default_sets: ["main"],
      prompt_sets: [{ id: "main", label: "Main", positive: `style trigger ${a}`, negative: "" }],
    })
  }
  const totalItems = Object.values(fixture.collections.slots).reduce((sum, doc) => sum + doc.value.items.length, 0)
  eq(Object.keys(fixture.collections.recipes).length, 219)
  eq(Object.keys(fixture.collections.blocks).length, 35)
  eq(Object.keys(fixture.collections.adapters).length, 1118)
  eq(fixture.catalog.loras.length, 1118)
  eq(totalItems, 1023)
  wb("refresh")
  assert(collection("adapters", { q: "lora-00" }).total > 0)
  gallery({ q: "preset" })
  wb("open", { value: { target: "recipe", path: "recipe-000" } })
  assert(collection("adapters", { q: "lora-02" }).total > 0)
  const sizes = {}
  for (const [entity, payload] of Object.entries(fixture.state)) {
    const bytes = utf8Size(JSON.stringify(payload))
    sizes[entity] = bytes
    assert(bytes <= 60_000, `state.${entity} is ${bytes} bytes (limit 60000)`)
  }
  eq(fixture.state.counts.parts, 35)
  eq(fixture.state.counts.adapters, 1118)
  assert(sizes.counts < 128)
  assert(sizes.workbench < 24 * 1024)
})
test("Offline adapter save succeeds when vf.image.catalog is unavailable", () => {
  reset()
  const origMock = fixture.catalog
  fixture.catalog = null
  const savedMock = host.send
  // Simulate vf.image.catalog throwing an offline error while saving an adapter profile
  fixture.catalogError = true
  const res = ok("save", { target: "adapter", adapter: {
    file: "offline-style.safetensors", label: "Offline Style", default_scale: 0.75,
    prompt_sets: [{ id: "base", label: "Base", positive: "painterly ink" }],
  } })
  assert(res.content.includes("Offline Style"))
  const saved = Object.values(fixture.collections.adapters).find(doc => doc.value?.file === "offline-style.safetensors")
  assert(saved, "adapter doc should be persisted offline")
  eq(saved.value.label, "Offline Style")
  fixture.catalogError = false
  fixture.catalog = origMock
  assert(savedMock === host.send)
})
test("Adapter with weights off keeps explicitly requested use_sets words without loading lora", () => {
  composition()
  const plan = ok("plan", {
    recipe: "portraits",
    adapters: [{ file: "mix.safetensors", enabled: false, use_sets: ["coat"] }],
  })
  assert(plan.content.includes("knit texture"))
  assert(!plan.content.includes("mix.safetensors"))
  const zeroScale = ok("plan", {
    recipe: "portraits",
    adapters: [{ file: "mix.safetensors", scale: 0, use_sets: ["coat"] }],
  })
  assert(zeroScale.content.includes("knit texture"))
  const silent = ok("plan", {
    recipe: "portraits",
    adapters: [{ file: "mix.safetensors", enabled: false }],
  })
  assert(!silent.content.includes("knit texture"))
})
test("base workbench respects explicit args.recipe instead of swallowing it", () => {
  composition()
  ok("save", { target: "recipe", recipe: { name: "Landscapes", prefix: { positive: "misty mountains" } } })
  wb("switch", { value: "portraits" })
  const planned = ok("plan", { base: "workbench", recipe: "landscapes" })
  assert(planned.content.includes("misty mountains"), `expected landscapes prompt, got: ${planned.content}`)
  assert(!planned.content.includes("editorial portrait"), `should not use active workbench recipe: ${planned.content}`)
})
test("studio.delete supports target adapter with delete_preview impact and undo", () => {
  composition()
  const preview = ok("read", { section: "delete_preview", target: "adapter", path: "mix" })
  assert(preview.content.includes("- Mix"))
  assert(preview.content.includes("references will fall back"))
  const deleted = ok("delete", { target: "adapter", path: "mix" })
  assert(deleted.content.includes("Deleted") || deleted.content.includes("- Mix"))
  eq(fixture.collections.adapters.mix.value, null)
  ok("save", { target: "undo", change_id: fixture.records.at(-1).id })
  eq(fixture.collections.adapters.mix.value.file, "mix.safetensors")
})
test("Narrow-screen detail stays pinned after save, supports route open, and exposes image compare hashes", () => {
  composition()
  wb("open", { value: { target: "slot", path: "character" } })
  eq(fixture.state.detail.auto, false)
  eq(fixture.state.detail.route, "slot:character")
  ok("save", { target: "slot", path: "character", slot: { label: "Cast" } })
  eq(fixture.state.detail.target, "slot")
  eq(fixture.state.detail.route, "slot:character")
  eq(fixture.state.detail.label, "Cast")
  wb("open", { value: { target: "adapter", path: "mix.safetensors" } })
  eq(fixture.state.detail.route, "adapter:mix")
  ok("save", { target: "adapter", path: "mix", adapter: { label: "Mix Renamed" } })
  eq(fixture.state.detail.target, "adapter")
  eq(fixture.state.detail.route, "adapter:mix")
  eq(fixture.state.detail.label, "Mix Renamed")
  wb("delete_preview", { target: "adapter", path: "mix" })
  eq(fixture.state.delete_preview.target, "adapter")
  eq(fixture.state.delete_preview.path, fixture.state.detail.path)
  wb("open", { value: { route: "slot:character" } })
  eq(fixture.state.detail.target, "slot")
  eq(fixture.state.detail.key, "character")
  const gen = ok("generate", { recipe: "portraits", params: { count: 2 } })
  const hashA = receiptFrom(gen.backend_task.items[0], 2101)
  const hashB = receiptFrom(gen.backend_task.items[1], 2102)
  fixture.media[0].attachments.unshift(...fixture.media.pop().attachments)
  wb("open", { value: { target: "image", path: hashA } })
  eq(fixture.state.image.blob_hash, hashA)
  eq(fixture.state.image.compare_hashes, [hashA, hashB])
})
test("Adapter query searches stay independent", () => {
  realScaleLibrary()
  const first = { q: "catalog-002" }
  const second = { q: "catalog-003" }
  eq(collection("adapters", first).items[0].file, "catalog-002.safetensors")
  eq(collection("adapters", second).items[0].file, "catalog-003.safetensors")
  eq(collection("adapters", first).items[0].file, "catalog-002.safetensors")
})
test("Persistent scale 0 adapter with use_sets borrows words offline without missing file error", () => {
  composition()
  put("adapters", "offline-borrow", {
    schema: 1, id: "offline-borrow", file: "uninstalled.safetensors", label: "Offline Borrow",
    default_scale: 0.8, default_sets: [],
    prompt_sets: [{ id: "coat", label: "Coat", positive: "heavy wool coat", negative: "short sleeves" }],
  })
  ok("save", { target: "recipe", path: "portraits", recipe: {
    prefix: { positive: "editorial portrait", loras: [{ file: "uninstalled.safetensors", scale: 0, use_sets: ["coat"] }] },
  } })
  const planned = ok("plan", { recipe: "portraits" })
  assert(planned.content.startsWith("Ready"), `expected Ready plan, got: ${planned.content}`)
  assert(planned.content.includes("heavy wool coat"), `expected borrowed words, got: ${planned.content}`)
  assert(!planned.content.includes("uninstalled.safetensors"), `should not load uninstalled lora: ${planned.content}`)
})
test("base workbench with a different recipe switches cleanly while base defaults stays fresh", () => {
  composition()
  ok("save", { target: "recipe", recipe: { name: "Landscapes", prefix: { positive: "misty mountains" } } })
  wb("switch", { value: "landscapes" })
  wb("prompt", { value: "workbench run note" })
  wb("set_param", { field: "steps", value: 33 })
  wb("switch", { value: "portraits" })
  const fromWb = ok("plan", { base: "workbench", recipe: "landscapes" })
  assert(fromWb.content.includes("misty mountains"), `expected landscapes prompt, got: ${fromWb.content}`)
  assert(fromWb.content.includes("workbench run note"), `expected sticky workbench run note, got: ${fromWb.content}`)
  const fromDef = ok("plan", { base: "defaults", recipe: "landscapes" })
  assert(fromDef.content.includes("misty mountains"), `expected landscapes prompt, got: ${fromDef.content}`)
  assert(!fromDef.content.includes("workbench run note"), `leaked workbench note into defaults: ${fromDef.content}`)
  assert(!fromDef.content.includes("33 steps"), `leaked workbench steps into defaults: ${fromDef.content}`)
})

test("blocks CRUD, undo, cycle guard, overlayable picker split and detail projection", () => {
  reset()
  ok("save", { target: "block", block: { name: "MOSS Quality", overlayable: false, positive: "masterpiece, crisp lighting" } })
  ok("save", { target: "block", block: { name: "Rain Stop", overlayable: true, positive: "waiting at a bus stop in the rain", negative: "sunny" } })
  const list = ok("read", { section: "blocks" })
  assert(list.content.includes("MOSS Quality (moss-quality)"))
  assert(list.content.includes("Rain Stop (rain-stop) · shown in Create"))
  eq(ok("query", { op: "picker", scope: "add_part" }, "ui").items.map(row => row.id), ["rain-stop"])
  eq(collection("parts").items.map(row => row.id).sort(), ["moss-quality", "rain-stop"])
  wb("open", { value: { route: "block:rain-stop" } })
  eq(fixture.state.detail.target, "block")
  eq(fixture.state.detail.fields.show_in_create, true)
  eq(fixture.state.detail.fields.positive, "waiting at a bus stop in the rain")
  // Cycle detection: self-cycle and mutual cycle
  bad("save", { target: "block", path: "rain-stop", block: { sequence: [{ kind: "block", block_id: "rain-stop" }] } }, /cycle/i)
  ok("save", { target: "block", path: "moss-quality", block: { sequence: [{ kind: "block", block_id: "rain-stop" }] } })
  bad("save", { target: "block", path: "rain-stop", block: { sequence: [{ kind: "block", block_id: "moss-quality" }] } }, /cycle/i)
  // Cannot delete referenced block
  bad("delete", { target: "block", path: "rain-stop" }, /still used by MOSS Quality/)
  // Delete preview, delete and undo
  ok("save", { target: "block", path: "moss-quality", block: { sequence: null } })
  const prev = ok("read", { section: "delete_preview", target: "block", path: "rain-stop" })
  assert(prev.content.includes("- Rain Stop"))
  ok("delete", { target: "block", path: "rain-stop" })
  assert(fixture.collections.blocks["rain-stop"].value === null)
  const changeId = fixture.records.filter(r => r.payload.type === "change").slice(-1)[0].id
  ok("save", { target: "undo", change_id: changeId })
  assert(Boolean(fixture.collections.blocks["rain-stop"].value))
})

test("sequence join_before, neg_join_before, MOSS verbatim newlines and zero dangling separators", () => {
  reset()
  ok("save", { target: "block", block: { id: "lead", name: "Lead", positive: "A girl stands under a neon awning,\nrain dripping from her umbrella.", negative: "blurry," } })
  ok("save", { target: "block", block: { id: "empty-blk-1", name: "Empty 1", positive: "", negative: "" } })
  ok("save", { target: "block", block: { id: "empty-blk-2", name: "Empty 2", positive: "", negative: "" } })
  ok("save", { target: "block", block: { id: "tail", name: "Tail", positive: "Soft film grain, 35mm lens.", negative: "lowres" } })
  ok("save", { target: "recipe", recipe: {
    name: "MOSS Scene", model: "image-a",
    sequence: [
      { kind: "block", block_id: "empty-blk-1" },
      { kind: "block", block_id: "lead", join_before: "\n\n" },
      { kind: "block", block_id: "empty-blk-2", join_before: "\n\n", neg_join_before: " | " },
      { kind: "overlays" },
      { kind: "run_prompt", join_before: "\n" },
      { kind: "block", block_id: "tail", join_before: "\n\n", neg_join_before: ", " },
    ],
  } })
  // Reject pinned slots in new sequence writes. A slot row keeps its own None label.
  ok("save", { target: "slot", slot: { id: "mood", label: "Mood", items: [{ id: "calm", label: "Calm", positive: "calm" }] } })
  bad("save", { target: "recipe", path: "moss-scene", recipe: { sequence: [{ kind: "slot", slot_id: "mood", pinned: true }] } }, /Pinned/)
  ok("save", { target: "recipe", recipe: { id: "mood-row", name: "Mood row", sequence: [{ kind: "slot", slot_id: "mood", none_label: "Off" }, { kind: "inline", positive: "x" }] } })
  eq(fixture.collections.recipes["mood-row"].value.sequence, [{ kind: "slot", slot_id: "mood", none_label: "Off" }, { kind: "inline", id: "text", positive: "x" }])

  const res = resolveGeneration(
    fixture.collections, fixture.catalog,
    fixture.collections.recipes["moss-scene"].value,
    { ...emptyStage("moss-scene"), run_positive: "Warm reflection in puddles,\nquiet street." },
  )
  eq(res.request.prompt, "A girl stands under a neon awning,\nrain dripping from her umbrella.\nWarm reflection in puddles,\nquiet street.\n\nSoft film grain, 35mm lens.")
  // Explicit neg_join_before ", " does NOT strip trailing comma; default ", " DOES strip trailing comma
  eq(res.request.negative_prompt, "blurry,, lowres")

  // Default separator strips trailing English comma [ \t]*,[ \t]*$ without touching \n
  ok("save", { target: "block", block: { id: "a", name: "A", positive: "line one,\nline two,   " } })
  ok("save", { target: "block", block: { id: "b", name: "B", positive: "line three" } })
  ok("save", { target: "recipe", recipe: { name: "Default Join", sequence: [{ kind: "block", block_id: "a" }, { kind: "block", block_id: "b" }] } })
  const defRes = resolveGeneration(fixture.collections, fixture.catalog, fixture.collections.recipes["default-join"].value, emptyStage("default-join"))
  eq(defRes.request.prompt, "line one,\nline two, line three")
})

test("origin_key deduplicates same source while preserving inline, run_prompt and allow_repeat", () => {
  reset()
  ok("save", { target: "block", block: { id: "qual", name: "Quality", positive: "masterpiece" } })
  ok("save", { target: "block", block: { id: "wrap-a", name: "Wrap A", sequence: [{ kind: "block", block_id: "qual" }] } })
  ok("save", { target: "block", block: { id: "wrap-b", name: "Wrap B", sequence: [{ kind: "block", block_id: "qual" }] } })
  ok("save", { target: "block", block: { id: "wrap-c", name: "Wrap C", sequence: [{ kind: "block", block_id: "qual", allow_repeat: true }] } })
  ok("save", { target: "recipe", recipe: {
    name: "Dedup Check",
    sequence: [
      { kind: "block", block_id: "wrap-a" },
      { kind: "block", block_id: "wrap-b" },
      { kind: "block", block_id: "wrap-c" },
      { kind: "inline", positive: "masterpiece" },
      { kind: "run_prompt" },
    ],
  } })
  const res = resolveGeneration(
    fixture.collections, fixture.catalog,
    fixture.collections.recipes["dedup-check"].value,
    { ...emptyStage("dedup-check"), run_positive: "masterpiece" },
  )
  eq(res.request.prompt, "masterpiece, masterpiece, masterpiece, masterpiece")
  const onceRows = res.build.filter(r => r.once)
  eq(onceRows.length, 1)
  eq(onceRows[0].origin_key, "block:qual")
})

test("overlay @block/slot scope isolates same-named slots across recipe and overlays", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "expression", label: "Expression", shared: true, default: ["smile"],
    items: [
      { id: "smile", label: "Smile", positive: "gentle smile" },
      { id: "serious", label: "Serious", positive: "serious gaze" },
      { id: "surprised", label: "Surprised", positive: "wide eyes" },
    ],
  } })
  ok("save", { target: "block", block: {
    id: "scene-rain", name: "Rain", overlayable: true, positive: "rainy street",
    slots: [{ slot_id: "expression", mount_id: "expression", default: ["serious"] }],
  } })
  ok("save", { target: "recipe", recipe: {
    name: "Jia", model: "image-a",
    sequence: [
      { kind: "inline", positive: "jia portrait" },
      { kind: "slot", slot_id: "expression", mount_id: "expression" },
      { kind: "overlays" },
    ],
  } })
  wb("switch", { value: "jia" })
  wb("add_part", { value: "scene-rain" })
  wb("set_pick", { path: "expression", value: "smile" })
  wb("set_pick", { path: "@scene-rain/expression", value: "surprised" })
  eq(fixture.state.workbench.positive, "jia portrait, gentle smile, rainy street, wide eyes")
  assert(fixture.state.workbench.rows.some(r => r.key === "expression" && r.section === "recipe" && r.value === "smile"))
  assert(fixture.state.workbench.rows.some(r => r.key === "@scene-rain/expression" && r.section === "part" && r.value === "surprised"))
})

test("include_slots merges candidates, disambiguates collisions, keeps origin_key and rejects cycles", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "common-outfits", label: "Common outfits", shared: true, allow_none: true, default: [],
    items: [
      { id: "coat", label: "Common Coat", positive: "trench coat" },
      { id: "parka", label: "Parka", positive: "winter parka" },
    ],
  } })
  ok("save", { target: "slot", slot: {
    id: "jia-outfits", label: "Outfit", shared: true, allow_none: false, default: ["coat"],
    include_slots: ["common-outfits"],
    items: [{ id: "coat", label: "Cruise Coat", positive: "navy cruise coat" }],
  } })
  // Cycle check
  bad("save", { target: "slot", path: "common-outfits", slot: { include_slots: ["common-outfits"] } }, /cycle/i)
  bad("save", { target: "slot", path: "common-outfits", slot: { include_slots: ["jia-outfits"] } }, /cannot include other slots/i)

  ok("save", { target: "recipe", recipe: {
    name: "Jia",
    sequence: [
      { kind: "slot", slot_id: "jia-outfits", mount_id: "outfit" },
      { kind: "slot", slot_id: "common-outfits", mount_id: "extra" },
    ],
  } })
  const stage = { ...emptyStage("jia"), picks: { outfit: ["common-outfits:coat"], extra: ["coat"] } }
  const res = resolveGeneration(fixture.collections, fixture.catalog, fixture.collections.recipes.jia.value, stage)
  // Both picked the same true source item:common-outfits:coat, so second is deduped via origin_key!
  eq(res.request.prompt, "trench coat")
  eq(res.build.filter(r => r.once).length, 1)
  eq(res.build[0].origin_key, "item:common-outfits:coat")
  // Own items come before included items in options
  const outfitRow = res.rows.find(r => r.key === "outfit")
  eq(outfitRow.options.map(o => o.value), ["coat", "common-outfits:coat", "parka"])
})

test("auto_attach validates default_none, attaches automatically and respects include_slots and suppress_slots", () => {
  reset()
  bad("save", { target: "slot", slot: {
    id: "bad-auto", label: "Bad Auto", shared: true, allow_none: true, default: ["a"],
    auto_attach: { scope: "all", default_none: true },
    items: [{ id: "a", label: "A", positive: "a" }],
  } }, /must default to None/)
  ok("save", { target: "slot", slot: {
    id: "common-outfits", label: "Common outfits", shared: true, allow_none: true, default: [],
    auto_attach: { scope: "all", default_none: true },
    items: [{ id: "parka", label: "Parka", positive: "parka" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "pose", label: "Pose", shared: true, allow_none: true, default: [],
    auto_attach: { scope: "all", model_families: ["image-a"], default_none: true },
    items: [{ id: "wave", label: "Wave", positive: "waving hand" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "jia-outfit", label: "Outfit", shared: true, allow_none: false, default: ["cruise"],
    include_slots: ["common-outfits"],
    items: [{ id: "cruise", label: "Cruise coat", positive: "cruise coat" }],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "jia", name: "Jia", model: "image-a",
    sequence: [{ kind: "slot", slot_id: "jia-outfit", mount_id: "outfit" }],
  } })
  // common-outfits is absorbed by jia-outfit.include_slots; pose auto-attaches with default None!
  const res = resolveGeneration(fixture.collections, fixture.catalog, fixture.collections.recipes.jia.value, emptyStage("jia"))
  eq(res.rows.map(r => r.key), ["outfit", "pose"])
  eq(res.request.prompt, "cruise coat")
  // Suppressing pose hides it
  ok("save", { target: "recipe", path: "jia", recipe: { suppress_slots: ["pose"] } })
  const res2 = resolveGeneration(fixture.collections, fixture.catalog, fixture.collections.recipes.jia.value, emptyStage("jia"))
  eq(res2.rows.map(r => r.key), ["outfit"])
  wb("open", { value: { target: "recipe", path: "jia" } })
  eq(fixture.state.detail.everywhere, [{ slot_id: "pose", label: "Pose", on: false }])
})

test("stage switch preserves overlays and compatible picks, shows fallback note, overlay_memory and Save defaults", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "common-outfits", label: "Common", shared: true, allow_none: true, default: [],
    items: [{ id: "parka", label: "Parka", positive: "winter parka" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "jia-outfit", label: "Outfit", shared: true, allow_none: false, default: ["cruise"],
    include_slots: ["common-outfits"],
    items: [
      { id: "cruise", label: "Cruise coat", positive: "cruise coat" },
      { id: "dress", label: "Dress uniform", positive: "dress uniform" },
    ],
  } })
  ok("save", { target: "slot", slot: {
    id: "yi-outfit", label: "Outfit", shared: true, allow_none: false, default: ["school"],
    include_slots: ["common-outfits"],
    items: [{ id: "school", label: "School uniform", positive: "school uniform" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "rain", label: "Rain", shared: true, default: ["light"],
    items: [
      { id: "light", label: "Light", positive: "light rain" },
      { id: "heavy", label: "Heavy", positive: "heavy rain" },
    ],
  } })
  ok("save", { target: "block", block: {
    id: "rain-stop", name: "Rain stop", overlayable: true, positive: "bus stop",
    model_families: ["image-a"],
    slots: [{ slot_id: "rain", mount_id: "rain" }],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "jia", name: "Jia", model: "image-a",
    sequence: [{ kind: "inline", positive: "jia" }, { kind: "slot", slot_id: "jia-outfit", mount_id: "outfit" }, { kind: "overlays" }],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "yi", name: "Yi", model: "image-a",
    sequence: [{ kind: "inline", positive: "yi" }, { kind: "slot", slot_id: "yi-outfit", mount_id: "outfit" }, { kind: "overlays" }],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "anima-rec", name: "Anima", model: "image-b",
    sequence: [{ kind: "inline", positive: "anima" }, { kind: "overlays" }],
  } })

  wb("switch", { value: "jia" })
  wb("add_part", { value: "rain-stop" })
  wb("set_pick", { path: "@rain-stop/rain", value: "heavy" })
  // Remove and re-add restores @rain-stop/rain from overlay_memory
  wb("remove_part", { path: "part:0" })
  wb("add_part", { value: "rain-stop" })
  eq(fixture.state.workbench.rows.find(r => r.key === "@rain-stop/rain").value, "heavy")
  // Part rows always have trailing empty placeholder
  eq(fixture.state.workbench.part_rows.map(r => r.key), ["part:0"])

  // Pick common item Parka -> switch to Yi preserves Parka + Rain stop overlay!
  wb("set_pick", { path: "outfit", value: "parka" })
  wb("switch", { value: "yi" })
  eq(fixture.state.workbench.rows.find(r => r.key === "outfit").value, "parka")
  eq(fixture.state.workbench.part_rows[0].value, "rain-stop")
  eq(fixture.state.workbench.positive, "yi, winter parka, bus stop, heavy rain")

  // Pick exclusive item Dress uniform on Jia -> switch to Yi falls back with exact note
  wb("switch", { value: "jia" })
  wb("set_pick", { path: "outfit", value: "dress" })
  wb("switch", { value: "yi" })
  const outfitRow = fixture.state.workbench.rows.find(r => r.key === "outfit")
  eq(outfitRow.value, "school")
  eq(outfitRow.note, { tone: "info", text: "Dress uniform is not in Yi. Using School uniform.", action: null })
  // Editing the row clears the note
  wb("set_pick", { path: "outfit", value: "parka" })
  eq(fixture.state.workbench.rows.find(r => r.key === "outfit").note, null)

  // Save defaults saves ONLY recipe defaults, never swallows overlays
  eq(fixture.state.workbench.can_save_defaults, true)
  wb("save")
  eq(fixture.collections.recipes.yi.value.defaults.outfit, ["parka"])
  assert(!fixture.collections.recipes.yi.value.sequence.some(n => n.kind === "block"))
  eq(fixture.state.workbench.part_rows[0].value, "rain-stop")

  // Switch to incompatible model family: overlay stays with warning note + Remove action and emits no words
  wb("switch", { value: "anima-rec" })
  const part0 = fixture.state.workbench.part_rows[0]
  eq(part0.value, "rain-stop")
  eq(part0.note.tone, "warning")
  assert(part0.note.text.startsWith("Rain stop does not work with "))
  eq(part0.note.action.op, "remove_part")
  eq(fixture.state.workbench.positive, "anima")
  // Save defaults on a recipe that embeds the part keeps its edited picks for later overlays
  ok("save", { target: "recipe", recipe: {
    id: "rain-rec", name: "Rain recipe", model: "image-a",
    sequence: [{ kind: "inline", positive: "rain" }, { kind: "block", block_id: "rain-stop" }, { kind: "overlays" }],
  } })
  wb("switch", { value: "rain-rec" })
  fixture.collections.workbench.stage.value.overlay_memory = {}
  wb("set_pick", { path: "@rain-stop/rain", value: "heavy" })
  wb("save")
  eq(fixture.collections.workbench.stage.value.overlay_memory["rain-stop"], { "@rain-stop/rain": ["heavy"] })
})

test("R2: embedded part scoped defaults, auto_attach Save defaults/Save as, and sequence anchor guards", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "mood", label: "Mood", shared: true, default: ["calm"],
    items: [
      { id: "calm", label: "Calm", positive: "calm mood" },
      { id: "tense", label: "Tense", positive: "tense mood" },
    ],
  } })
  ok("save", { target: "slot", slot: {
    id: "pose", label: "Pose", shared: true, allow_none: true, default: [],
    auto_attach: { scope: "all", default_none: true },
    items: [{ id: "walk", label: "Walking", positive: "walking pose" }],
  } })
  ok("save", { target: "block", block: {
    id: "scene-part", name: "Scene Part", overlayable: true, positive: "city street",
    slots: [{ slot_id: "mood", mount_id: "mood" }], defaults: { mood: ["tense"] },
  } })
  // Guard duplicate run_prompt / overlays / block_id in recipe.sequence
  bad("save", { target: "recipe", recipe: {
    name: "Bad Dup Prompt", sequence: [{ kind: "run_prompt" }, { kind: "run_prompt" }],
  } }, /at most one 'This run'/)
  bad("save", { target: "recipe", recipe: {
    name: "Bad Dup Overlays", sequence: [{ kind: "overlays" }, { kind: "overlays" }],
  } }, /at most one 'Parts from Create'/)
  bad("save", { target: "recipe", recipe: {
    name: "Bad Dup Block", sequence: [{ kind: "block", block_id: "scene-part" }, { kind: "block", block_id: "scene-part" }],
  } }, /Duplicate part 'scene-part'/)

  ok("save", { target: "recipe", recipe: {
    name: "Duo Mood", model: "image-a",
    sequence: [
      { kind: "slot", slot_id: "mood", mount_id: "mood" },
      { kind: "block", block_id: "scene-part" },
      { kind: "overlays" },
      { kind: "run_prompt" },
    ],
  } })
  wb("switch", { value: "duo-mood" })
  // Embedded part cannot also be added as overlay
  bad("workbench", { op: "add_part", value: "scene-part" }, /already in this recipe/, "ui")
  // Own mood defaults to calm, embedded @scene-part/mood defaults to tense (from block.defaults)
  eq(fixture.state.workbench.rows.find(r => r.key === "mood").value, "calm")
  eq(fixture.state.workbench.rows.find(r => r.key === "@scene-part/mood").value, "tense")
  // Change both embedded part slot and auto_attach pose, then Save defaults & Save as
  wb("set_pick", { path: "@scene-part/mood", value: "calm" })
  wb("set_pick", { path: "pose", value: "walk" })
  eq(fixture.state.workbench.can_save_defaults, true)
  wb("save")
  eq(fixture.collections.recipes["duo-mood"].value.defaults["@scene-part/mood"], ["calm"])
  eq(fixture.collections.recipes["duo-mood"].value.defaults.pose, ["walk"])
  eq(fixture.state.workbench.rows.find(r => r.key === "@scene-part/mood").value, "calm")
  eq(fixture.state.workbench.rows.find(r => r.key === "pose").value, "walk")
  // Save as new recipe also succeeds cleanly
  wb("set_pick", { path: "mood", value: "tense" })
  wb("save", { value: "Duo Mood Copy" })
  eq(fixture.collections.recipes["duo-mood-copy"].value.defaults["@scene-part/mood"], ["calm"])
  eq(fixture.collections.recipes["duo-mood-copy"].value.defaults.pose, ["walk"])
})

test("R2: deleting common-outfits item prunes stage/memory/blocks without dropping overlay or auto_attach picks", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "common-outfits", label: "Common Outfits", shared: true, allow_none: true, default: [],
    items: [
      { id: "parka", label: "Parka", positive: "winter parka" },
      { id: "hoodie", label: "Hoodie", positive: "cozy hoodie" },
    ],
  } })
  ok("save", { target: "slot", slot: {
    id: "jia-outfits", label: "Outfit", shared: true, allow_none: false, default: ["dress"],
    include_slots: ["common-outfits"],
    items: [{ id: "dress", label: "Dress", positive: "dress uniform" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "pose", label: "Pose", shared: true, allow_none: true, default: [],
    auto_attach: { scope: "all", default_none: true },
    items: [{ id: "sit", label: "Sitting", positive: "sitting" }],
  } })
  ok("save", { target: "block", block: {
    id: "rain", name: "Rain", overlayable: true, positive: "rainy",
    slots: [{ slot_id: "common-outfits", mount_id: "wear" }],
  } })
  ok("save", { target: "recipe", recipe: {
    name: "Jia", model: "image-a",
    sequence: [{ kind: "slot", slot_id: "jia-outfits", mount_id: "outfit" }, { kind: "overlays" }],
  } })
  wb("switch", { value: "jia" })
  wb("add_part", { value: "rain" })
  wb("set_pick", { path: "outfit", value: "parka" })
  wb("set_pick", { path: "pose", value: "sit" })
  wb("set_pick", { path: "@rain/wear", value: "hoodie" })
  // Delete parka from common-outfits -> must not crash, must keep pose & @rain/wear!
  ok("delete", { target: "item", path: "common-outfits=parka" })
  eq(fixture.state.workbench.rows.find(r => r.key === "pose").value, "sit")
  eq(fixture.state.workbench.rows.find(r => r.key === "@rain/wear").value, "hoodie")
  eq(fixture.state.workbench.rows.find(r => r.key === "outfit").value, "dress")
})

test("R2: overlay set_pick back to slot.default stays selected and checkBlockGraph rejects bad defaults", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "weather", label: "Weather", shared: true, default: ["clear"],
    items: [
      { id: "clear", label: "Clear", positive: "clear sky" },
      { id: "storm", label: "Storm", positive: "thunderstorm" },
    ],
  } })
  // Block with no mounts cannot have dangling default keys
  bad("save", { target: "block", block: { id: "bad-blk", name: "Bad", defaults: { ghost: ["x"] } } }, /Unknown default path/)
  ok("save", { target: "block", block: {
    id: "city", name: "City", overlayable: true, positive: "city",
    slots: [{ slot_id: "weather", mount_id: "weather" }], defaults: { weather: ["storm"] },
  } })
  ok("save", { target: "recipe", recipe: { name: "Base", model: "image-a", prefix: { positive: "portrait" } } })
  wb("switch", { value: "base" })
  wb("add_part", { value: "city" })
  eq(fixture.state.workbench.rows.find(r => r.key === "@city/weather").value, "storm")
  // Picking slot.default ("clear") must NOT be deleted and snap back to block.defaults ("storm")
  wb("set_pick", { path: "@city/weather", value: "clear" })
  eq(fixture.state.workbench.rows.find(r => r.key === "@city/weather").value, "clear")
  assert(fixture.state.workbench.positive.includes("clear sky"))
})

test("R2: include_slots rejects private and 2-hop chains, and Compare sweeps included items", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "base-shared", label: "Base Shared", shared: true, allow_none: true, default: [],
    items: [
      { id: "coat", label: "Shared Coat", positive: "shared trench" },
      { id: "cape", label: "Cape", positive: "wool cape" },
    ],
  } })
  ok("save", { target: "slot", slot: {
    id: "mid-shared", label: "Mid Shared", shared: true, allow_none: false, default: ["coat"],
    include_slots: ["base-shared"],
    items: [{ id: "coat", label: "Own Coat", positive: "own coat" }],
  } })
  // 2-hop forward blocked
  bad("save", { target: "slot", slot: {
    id: "top-shared", label: "Top", shared: true, include_slots: ["mid-shared"], items: [],
  } }, /cannot include other slots/)
  // 2-hop reverse blocked
  ok("save", { target: "slot", slot: { id: "extra-shared", label: "Extra", shared: true, items: [] } })
  bad("save", { target: "slot", path: "base-shared", slot: { include_slots: ["extra-shared"] } }, /cannot include other slots/)
  // Private slot blocked
  ok("save", { target: "slot", slot: {
    id: "parent-slot", label: "Parent", shared: true,
    items: [{ id: "p1", label: "P1", slots: [{ label: "Priv Child", items: [{ label: "X" }] }] }],
  } })
  const privId = fixture.collections.slots["parent-slot"].value.items[0].slots[0].slot_id
  bad("save", { target: "slot", path: "extra-shared", slot: { include_slots: [privId] } }, /must be a shared slot/)

  // Compare sweep across own + included + disambiguated collision item
  ok("save", { target: "recipe", recipe: {
    name: "Sweep Rec", model: "image-a",
    sequence: [{ kind: "slot", slot_id: "mid-shared", mount_id: "outfit" }],
  } })
  const gen = ok("generate", {
    recipe: "sweep-rec",
    vary: { target: "outfit", values: ["coat", "base-shared:coat", "cape"] },
  })
  eq(gen.backend_task.items.map(i => i.request.prompt), ["own coat", "shared trench", "wool cape"])
})

test("R2: provenance.overlays, imageRows and Use settings keep included items and overlay slots without false deleted warnings", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "common-outfits", label: "Common", shared: true, allow_none: true, default: [],
    items: [{ id: "parka", label: "Parka", positive: "winter parka" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "jia-outfits", label: "Outfit", shared: true, allow_none: false, default: ["dress"],
    include_slots: ["common-outfits"],
    items: [{ id: "dress", label: "Dress", positive: "dress" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "rain-level", label: "Rain", shared: true, default: ["light"],
    items: [{ id: "light", label: "Light", positive: "light rain" }, { id: "heavy", label: "Heavy", positive: "heavy rain" }],
  } })
  ok("save", { target: "block", block: {
    id: "rain-stop", name: "Rain stop", overlayable: true, positive: "bus stop",
    slots: [{ slot_id: "rain-level", mount_id: "rain-level" }],
  } })
  ok("save", { target: "recipe", recipe: {
    name: "Jia", model: "image-a",
    sequence: [{ kind: "inline", positive: "jia" }, { kind: "slot", slot_id: "jia-outfits", mount_id: "outfit" }, { kind: "overlays" }],
  } })
  wb("switch", { value: "jia" })
  wb("add_part", { value: "rain-stop" })
  wb("set_pick", { path: "outfit", value: "parka" })
  wb("set_pick", { path: "@rain-stop/rain-level", value: "heavy" })
  const item = ok("generate", { base: "workbench", params: { seed: 42 } }).backend_task.items[0]
  eq(item.provenance.overlays.map(o => o.id), ["rain-stop"])
  receiptFrom(item)
  wb("open", { value: { target: "image", path: "#1284" } })
  // Zero false "deleted since #1284" warnings on included item or overlay slot!
  assert(fixture.state.image.rows.every(r => !r.note), `unexpected imageRows note: ${JSON.stringify(fixture.state.image.rows)}`)
  wb("switch", { value: "-untitled" })
  wb("use_settings", { image: "#1284" })
  eq(fixture.state.workbench.part_rows[0].value, "rain-stop")
  eq(fixture.state.workbench.rows.find(r => r.key === "outfit").value, "parka")
  eq(fixture.state.workbench.rows.find(r => r.key === "@rain-stop/rain-level").value, "heavy")
  eq(fixture.collections.workbench.stage.value.orphaned_picks, [])
})

test("R2: adapter refs count blocks once, relink and delete cover blocks, and stage is not double-counted", () => {
  reset()
  fixture.catalog.loras = [
    { name: "part-only.safetensors", model: "image-a", sha256: "sha-part" },
    { name: "stage-only.safetensors", model: "image-a", sha256: "sha-stage" },
  ]
  ok("save", { target: "block", block: {
    id: "lit", name: "Lighting", overlayable: true, positive: "rim light",
    adapters: [{ file: "part-only.safetensors", scale: 0.7 }],
  } })
  ok("save", { target: "adapter", adapter: { file: "part-only.safetensors", label: "Part LoRA" } })
  ok("save", { target: "recipe", recipe: { name: "Base", model: "image-a", prefix: { positive: "portrait" } } })
  wb("switch", { value: "base" })
  wb("set_adapter", { file: "stage-only.safetensors", value: { enabled: true, scale: 0.6 } })
  // No legacy draft-base mirror written
  assert(!fixture.collections.workbench["draft-base"]?.value)
  wb("refresh")
  const libAdapters = collection("adapters").items
  eq(libAdapters.find(a => a.file === "part-only.safetensors").uses, 1)
  eq(libAdapters.find(a => a.file === "stage-only.safetensors").uses, 1)
  // Relink part-only.safetensors
  fixture.catalog.loras = [
    { name: "part-renamed.safetensors", model: "image-a", sha256: "sha-part" },
    { name: "stage-only.safetensors", model: "image-a", sha256: "sha-stage" },
  ]
  ok("save", { target: "adapter", path: "part-only.safetensors", adapter: { relink_to: "part-renamed.safetensors" } })
  eq(fixture.collections.blocks.lit.value.adapters[0].file, "part-renamed.safetensors")
  // Delete preview / delete adapter reports block reference
  const delRes = ok("delete", { target: "adapter", path: "part-renamed.safetensors" })
  assert(delRes.content.includes("1 reference will fall back"))
})

test("R2: auto_attach before overlays, overlays join_before once, generate clears switch_notes, switch clears invalid Compare target", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "pose", label: "Pose", shared: true, allow_none: true, default: [],
    auto_attach: { scope: "all", default_none: true },
    items: [{ id: "stand", label: "Standing", positive: "standing pose" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "only-a", label: "Only A", shared: true, default: ["a1"],
    items: [{ id: "a1", label: "A1", positive: "a1" }, { id: "a2", label: "A2", positive: "a2" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "only-b", label: "Only B", shared: true, default: ["b1"],
    items: [{ id: "b1", label: "B1", positive: "b1" }],
  } })
  ok("save", { target: "block", block: { id: "p1", name: "P1", overlayable: true, positive: "part one" } })
  ok("save", { target: "block", block: { id: "p2", name: "P2", overlayable: true, positive: "part two" } })
  ok("save", { target: "recipe", recipe: {
    name: "Rec A", model: "image-a",
    sequence: [
      { kind: "inline", positive: "lead" },
      { kind: "slot", slot_id: "only-a", mount_id: "only-a" },
      { kind: "overlays", join_before: "\n\n" },
      { kind: "run_prompt", join_before: "\n" },
      { kind: "inline", positive: "tail" },
    ],
  } })
  ok("save", { target: "recipe", recipe: {
    name: "Rec B", model: "image-a",
    sequence: [{ kind: "slot", slot_id: "only-b", mount_id: "only-a" }, { kind: "overlays" }],
  } })
  wb("switch", { value: "rec-a" })
  wb("set_pick", { path: "pose", value: "stand" })
  wb("add_part", { value: "p1" })
  wb("add_part", { value: "p2" })
  wb("prompt", { value: "run words" })
  // auto_attach "standing pose" appears BEFORE overlays; overlays join_before "\n\n" applies ONLY before p1, p1->p2 uses ", "!
  eq(fixture.state.workbench.positive, "lead, a1, standing pose\n\npart one, part two\nrun words, tail")
  // Switch from Rec A (with Compare targeting only-a and non-default pick a2) to Rec B (where only-a has different slot)
  wb("set_pick", { path: "only-a", value: "a2" })
  wb("mode", { value: "compare" })
  wb("vary_target", { value: "pose" })
  wb("switch", { value: "rec-b" })
  // Switch note set on only-a because a2 is not in Rec B
  assert(Boolean(fixture.collections.workbench.stage.value.switch_notes["only-a"]))
  // Agent generate must NOT clear switch_notes; UI generate clears switch_notes
  wb("mode", { value: "single" })
  ok("generate", { base: "workbench", params: { seed: 9 } }, "agent")
  assert(Boolean(fixture.collections.workbench.stage.value.switch_notes["only-a"]))
  ok("generate", { base: "workbench", params: { seed: 9 } }, "ui")
  eq(fixture.collections.workbench.stage.value.switch_notes, {})
  // Compare target invalid in target recipe gets cleared on switch
  ok("save", { target: "recipe", recipe: { name: "Rec C", model: "image-a", prefix: { positive: "c" } } })
  wb("switch", { value: "rec-a" })
  wb("mode", { value: "compare" })
  wb("vary_target", { value: "only-a" })
  wb("switch", { value: "rec-c" })
  eq(fixture.collections.workbench.stage.value.vary, null)
})

test("R3: overlay already in switched recipe is suppressed cleanly, Save defaults works, and switch back restores overlay", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "rain-level", label: "Rain", shared: true, default: ["light"],
    items: [
      { id: "light", label: "Light", positive: "light rain" },
      { id: "heavy", label: "Heavy", positive: "heavy rain" },
    ],
  } })
  ok("save", { target: "block", block: {
    id: "rain-stop", name: "Rain stop", overlayable: true, positive: "bus stop",
    slots: [{ slot_id: "rain-level", mount_id: "rain-level" }],
  } })
  ok("save", { target: "recipe", recipe: {
    name: "Recipe A", model: "image-a",
    sequence: [{ kind: "inline", positive: "char a" }, { kind: "overlays" }],
  } })
  ok("save", { target: "recipe", recipe: {
    name: "Recipe B", model: "image-a",
    sequence: [{ kind: "inline", positive: "char b" }, { kind: "block", block_id: "rain-stop" }, { kind: "overlays" }],
  } })
  wb("switch", { value: "recipe-a" })
  wb("add_part", { value: "rain-stop" })
  eq(fixture.state.workbench.positive, "char a, bus stop, light rain")
  // Switch to Recipe B which already embeds rain-stop in its Order
  wb("switch", { value: "recipe-b" })
  const part0 = fixture.state.workbench.part_rows[0]
  eq(part0.value, "rain-stop")
  eq(part0.note, { tone: "info", text: "Rain stop is already in Recipe B.", action: { op: "remove_part", path: "part:0", label: "Remove" } })
  // Zero duplicate @rain-stop/rain-level rows; set_pick + Save defaults succeeds
  eq(fixture.state.workbench.rows.filter(r => r.key === "@rain-stop/rain-level").length, 1)
  wb("set_pick", { path: "@rain-stop/rain-level", value: "heavy" })
  eq(fixture.state.workbench.can_save_defaults, true)
  wb("save")
  eq(fixture.collections.recipes["recipe-b"].value.defaults["@rain-stop/rain-level"], ["heavy"])
  // Switch back to Recipe A -> overlay rain-stop resumes active without note
  wb("switch", { value: "recipe-a" })
  eq(fixture.state.workbench.part_rows[0].value, "rain-stop")
  eq(fixture.state.workbench.part_rows[0].note, null)
  assert(fixture.state.workbench.positive.includes("bus stop"))
})

test("R3: removing a slot from an embedded part prunes stale recipe defaults automatically", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "mood", label: "Mood", shared: true, default: ["calm"],
    items: [{ id: "calm", label: "Calm", positive: "calm" }, { id: "wild", label: "Wild", positive: "wild" }],
  } })
  ok("save", { target: "block", block: {
    id: "scene-part", name: "Scene", overlayable: false, positive: "street",
    slots: [{ slot_id: "mood", mount_id: "mood" }],
  } })
  ok("save", { target: "recipe", recipe: {
    name: "Street Rec", model: "image-a",
    sequence: [{ kind: "block", block_id: "scene-part" }],
    defaults: { "@scene-part/mood": ["wild"] },
  } })
  // Edit part to remove mood slot -> save must succeed and prune stale @scene-part/mood default from recipe
  ok("save", { target: "block", path: "scene-part", block: { slots: [], sequence: [{ kind: "inline", positive: "street" }] } })
  eq(fixture.collections.recipes["street-rec"].value.defaults, {})
})

test("subjects CRUD, same-name series disambiguation, aliases, lookup and delete undo", () => {
  reset()
  ok("save", { target: "subject", subject: { name: "Jia", series: "Starport Chronicle", aliases: ["甲", "Jia v2"] } })
  ok("save", { target: "subject", subject: { name: "Jia", series: "Harbor Nights", aliases: ["Harbor Jia"] } })
  const subjList = ok("read", { section: "subjects" })
  assert(subjList.content.includes("Jia · Starport Chronicle (jia)"))
  assert(subjList.content.includes("Jia · Harbor Nights (jia-2)"))
  bad("read", { section: "subjects", path: "Jia" }, /Ambiguous subject 'Jia'/)
  const one = ok("read", { section: "subjects", path: "Jia · Starport Chronicle" })
  assert(one.content.includes("aliases: 甲, Jia v2"))
  ok("save", { target: "block", block: { id: "jia-look", name: "Jia Appearance", positive: "short dark hair", subject_ids: ["jia"] } })
  ok("save", { target: "slot", slot: { id: "jia-outfits", label: "Outfits · Jia", shared: true, subject_ids: ["jia"], items: [{ id: "coat", label: "Cruise coat", positive: "navy cruise coat" }] } })
  ok("save", { target: "adapter", path: "jia-anima", adapter: { file: "characters/jia_v2.safetensors", label: "Jia (Anima v2)", subject_ids: ["jia"], aliases: ["jia_lora"] } })
  ok("save", { target: "recipe", recipe: { id: "jia-moss", name: "Jia · MOSS", model: "image-a", subject_ids: ["jia"], sequence: [{ kind: "block", block_id: "jia-look" }, { kind: "slot", slot_id: "jia-outfits" }] } })
  bad("save", { target: "block", block: { name: "Bad Part", positive: "x", subject_ids: ["nonexistent"] } }, /Subject 'nonexistent' does not exist/)
  const byAlias = ok("read", { section: "lookup", query: "甲" })
  assert(byAlias.content.includes("Jia · Starport Chronicle (jia)"))
  assert(byAlias.content.includes("Recipes: Jia · MOSS"))
  assert(byAlias.content.includes("Parts: Jia Appearance"))
  assert(byAlias.content.includes("Shared slots: Outfits · Jia"))
  assert(byAlias.content.includes("Adapters: Jia (Anima v2) (Not on disk)"))
  const bySharedName = ok("read", { section: "lookup", path: "Jia" })
  assert(bySharedName.content.includes("Jia · Starport Chronicle (jia)"))
  assert(bySharedName.content.includes("Jia · Harbor Nights (jia-2)"))
  const preview = ok("read", { section: "delete_preview", target: "subject", path: "jia" })
  assert(preview.content.includes("~ Unlinked recipe Jia · MOSS"))
  assert(preview.content.includes("~ Unlinked part Jia Appearance"))
  assert(preview.content.includes("~ Unlinked slot Outfits · Jia"))
  assert(preview.content.includes("~ Unlinked adapter Jia (Anima v2)"))
  ok("delete", { target: "subject", path: "jia" })
  eq(fixture.collections.subjects.jia.value, null)
  eq(fixture.collections.recipes["jia-moss"].value.subject_ids, [])
  eq(fixture.collections.blocks["jia-look"].value.subject_ids, [])
  eq(fixture.collections.slots["jia-outfits"].value.subject_ids, [])
  eq(fixture.collections.adapters["jia-anima"].value.subject_ids, [])
  const delChangeId = fixture.records.filter(r => r.payload.type === "change").at(-1).id
  ok("save", { target: "undo", change_id: delChangeId })
  eq(fixture.collections.subjects.jia.value.name, "Jia")
  eq(fixture.collections.recipes["jia-moss"].value.subject_ids, ["jia"])
  eq(fixture.collections.blocks["jia-look"].value.subject_ids, ["jia"])
  eq(fixture.collections.slots["jia-outfits"].value.subject_ids, ["jia"])
  eq(fixture.collections.adapters["jia-anima"].value.subject_ids, ["jia"])
})

test("offline adapters, recommended_scale, aliases, weights/use_sets decoupling and summary states", () => {
  reset()
  fixture.catalogError = true
  ok("save", { target: "adapter", path: "jia-off", adapter: {
    file: "characters/jia_v2.safetensors", label: "Jia (Anima v2)", model: "image-a",
    default_scale: 0.8, recommended_scale: 0.7, aliases: ["JiaAnima", "jia-v2"],
    prompt_sets: [{ id: "uniform", label: "Uniform", positive: "sailor uniform, pleated skirt" }],
    default_sets: ["uniform"],
  } })
  ok("save", { target: "adapter", path: "jia-alt", adapter: {
    file: "characters/jia_v2.safetensors", label: "Jia Alt", model: "image-b",
    default_scale: 0.9, recommended_scale: 0.65, aliases: ["shared-alias"],
  } })
  fixture.catalogError = false
  eq(fixture.collections.adapters["jia-off"].value.default_scale, 0.8)
  eq(fixture.collections.adapters["jia-off"].value.recommended_scale, 0.7)
  ok("save", { target: "adapter", path: "JiaAnima", adapter: { recommended_scale: 0.6 } })
  eq(fixture.collections.adapters["jia-off"].value.default_scale, 0.8)
  eq(fixture.collections.adapters["jia-off"].value.recommended_scale, 0.6)
  ok("save", { target: "adapter", path: "jia-off", adapter: { aliases: ["JiaAnima", "shared-alias"] } })
  bad("plan", { prompt: "portrait", adapters: [{ file: "shared-alias", weights: false, use_sets: ["uniform"] }] }, /Ambiguous adapter 'shared-alias'/)
  const borrowed = ok("plan", {
    prompt: "portrait",
    adapters: [{ file: "JiaAnima", weights: false, use_sets: ["uniform"] }],
  })
  assert(borrowed.content.startsWith("Ready"), borrowed.content)
  assert(borrowed.content.includes("sailor uniform, pleated skirt"))
  assert(!borrowed.content.includes("characters/jia_v2.safetensors"))
  ok("save", { target: "recipe", recipe: {
    id: "r-mix", name: "Mix Recipe", model: "image-a",
    prefix: { positive: "studio portrait", loras: [
      { file: "mix.safetensors", scale: 0.8 },
      { file: "characters/jia_v2.safetensors", weights: false, use_sets: ["uniform"] },
      { file: "missing-style.safetensors", scale: 0.6 },
    ] },
  } })
  wb("switch", { value: "r-mix" })
  eq(fixture.state.workbench.ready, false)
  eq(fixture.state.workbench.adapter_summary_parts.map(part => part.text).join(" · "), "1 missing · 1 on · 1 words only")
  const missIssue = fixture.state.workbench.issues.find(i => i.message === "missing-style.safetensors is not on disk.")
  assert(missIssue && missIssue.severity === "error")
  eq(missIssue.action, { op: "set_adapter", file: "missing-style.safetensors", value: { weights: false }, label: "Turn off weights" })
  eq(fixture.state.workbench.adapter_rows.filter(r => r.row_kind === "missing").map(r => r.text), ["missing-style.safetensors is not on disk."])
  const offRow = fixture.state.workbench.adapter_rows.find(r => r.file === "characters/jia_v2.safetensors" && r.row_kind === "controls")
  eq(offRow.weights, false)
  eq(offRow.on_disk, false)
  eq(offRow.on_disk, false)
  eq(offRow.missing, false)
  eq(offRow.marks.find(mark => mark.label === "Recommended").value, 0.6)
  wb("set_adapter", { file: missIssue.action.file, value: missIssue.action.value })
  eq(fixture.state.workbench.ready, true)
  eq(fixture.state.workbench.adapter_summary_parts.map(part => part.text).join(" · "), "1 on · 1 words only")
})

test("Subject search and adapters preserve detail links and gallery matches", () => {
  reset()
  ok("save", { target: "subject", subject: { id: "jia", name: "Jia", series: "Starport Chronicle", aliases: ["甲", "Jia v2", "Extra"] } })
  ok("save", { target: "block", block: { id: "rain-stop", name: "Rain Stop", overlayable: true, positive: "rainy bus stop", subject_ids: ["jia"] } })
  ok("save", { target: "block", block: { id: "win-layout", name: "Two at Window", overlayable: true, positive: "window", subject_ids: ["jia"], layout: { regions: [{ id: "main", label: "Main", rect: [0, 0, 1, 1] }] } } })
  ok("save", { target: "adapter", path: "jia-off", adapter: { file: "characters/jia_v2.safetensors", label: "Jia (Anima v2)", recommended_scale: 0.7, aliases: ["甲"], subject_ids: ["jia"] } })
  ok("save", { target: "recipe", recipe: { id: "jia-moss", name: "Jia · MOSS", model: "image-a", subject_ids: ["jia"], prefix: { positive: "portrait" } } })
  ok("save", { target: "recipe", recipe: { id: "plain-rec", name: "Plain", model: "image-a", prefix: { positive: "landscape" } } })
  eq(collection("subjects").items.map(({ id, label, uses }) => [id, label, uses]), [["jia", "Jia · Starport Chronicle", 4]])
  eq(collection("recipes", { q: "甲" }).items.map(row => row.id), ["jia-moss"])
  eq(collection("parts", { filter: { subject: "jia" } }).total, 2)
  wb("open", { value: { route: "subject:jia" } })
  eq(fixture.state.detail.target, "subject")
  eq(fixture.state.detail.profile_label, "Jia")
  eq(fixture.state.detail.fields, { name: "Jia", series: "Starport Chronicle", aliases: ["甲", "Jia v2", "Extra"] })
  eq(fixture.state.detail.links.recipes.map(x => x.label), ["Jia · MOSS"])
  eq(fixture.state.detail.links.parts.map(x => x.label), ["Rain Stop", "Two at Window"])
  eq(fixture.state.detail.links.adapters, [{ label: "Jia (Anima v2)", route: "adapter:jia-off", note: "Not on disk" }])
  wb("open", { value: { target: "adapter", path: "jia-off" } })
  eq(fixture.state.detail.fields, { file: "characters/jia_v2.safetensors", on_disk: false, aliases: ["甲"], default_scale: 1, recommended_scale: 0.7 })
  eq(fixture.state.detail.subjects, ["jia"])
  for (let i = 0; i < 55; i++) {
    fixture.catalog.loras.push({ model: "image-a", name: `extra-${String(i).padStart(2, "0")}.safetensors`, sha256: `s-${i}` })
  }
  const adapterQuery = { op: "picker", scope: "adapter", model: "image-a" }
  const unfiltered = ok("query", adapterQuery)
  assert(unfiltered.next_cursor)
  eq(unfiltered.items.length, 50)
  const justJia = ok("query", { ...adapterQuery, q: "甲" })
  eq(justJia.next_cursor, null)
  eq(justJia.items[0].file, "characters/jia_v2.safetensors")
  eq(justJia.items[0].on_disk, false)
  wb("switch", { value: "jia-moss" })
  wb("add_part", { value: "rain-stop" })
  const gen = ok("generate", { base: "workbench" })
  receiptFrom(gen.backend_task.items[0], 3101)
  eq(gallery({ query: "Rain Stop" }).items.length, 1)
  eq(gallery({ query: "甲" }).items.length, 1)
  eq(gallery({ query: "Starport Chronicle" }).items.length, 1)
  eq(gallery({ query: "nonexistent-subject-xyz" }).items.length, 0)
})

test("Use settings keeps the row of a part deleted since the image with a note", () => {
  reset()
  ok("save", { target: "block", block: { id: "gone", name: "Gone", overlayable: true, positive: "gone words" } })
  ok("save", { target: "recipe", recipe: { id: "r", name: "R", model: "image-a", sequence: [{ kind: "inline", positive: "r" }, { kind: "overlays" }] } })
  wb("switch", { value: "r" })
  wb("add_part", { value: "gone" })
  receiptFrom(ok("generate", { base: "workbench", params: { seed: 5 } }).backend_task.items[0], 7)
  ok("delete", { target: "block", path: "gone" })
  wb("use_settings", { image: "#7" })
  const row = fixture.state.workbench.part_rows[0]
  eq(row.note, { tone: "warning", action: { op: "remove_part", path: "part:0", label: "Remove" }, text: "Deleted since #7: Gone" })
  eq([row.label, row.can_edit, row.muted], ["Gone", false, true])
})
test("Part rows keep a hidden part visible and removing a varied part clears Compare", () => {
  reset()
  ok("save", { target: "slot", slot: { id: "light", label: "Light", default: ["soft"], items: [{ id: "soft", label: "Soft", positive: "soft" }, { id: "hard", label: "Hard", positive: "hard" }] } })
  ok("save", { target: "block", block: { id: "hidden", name: "Hidden", positive: "hidden words", slots: [{ slot_id: "light", mount_id: "light" }] } })
  ok("save", { target: "recipe", recipe: { id: "r", name: "R", model: "image-a", sequence: [{ kind: "inline", positive: "r" }, { kind: "overlays" }] } })
  wb("switch", { value: "r" })
  fixture.collections.workbench.stage.value.overlays = ["hidden"]
  wb("mode", { value: "compare" })
  wb("vary_target", { value: "@hidden/light" })
  eq(fixture.collections.workbench.stage.value.vary.target, "@hidden/light")
  const row = fixture.state.workbench.part_rows[0]
  eq([row.label, row.can_edit, row.status], ["Hidden", true, "Hidden"])
  eq(ok("query", { op: "picker", scope: "add_part", q: "hidden" }).items, [])
  wb("remove_part", { path: "part:0" })
  eq(fixture.collections.workbench.stage.value.vary, null)
})
test("Every worker module stays within 600 lines", () => {
  if (typeof require !== "function") return
  const { readdirSync, readFileSync } = require("node:fs")
  const dir = require("node:path").join(__dirname, "src")
  const modules = readdirSync(dir).filter(name => name.endsWith(".js"))
  assert(modules.length >= 11, `found ${modules.length} modules`)
  let total = 0
  let nonblank = 0
  let bytes = 0
  let longLines = 0
  for (const name of modules) {
    const source = readFileSync(`${dir}/${name}`, "utf8")
    const lines = source.trimEnd().split("\n")
    assert(lines.length <= 600, `src/${name} has ${lines.length} lines (limit 600)`)
    total += lines.length
    nonblank += lines.filter(line => line.trim()).length
    bytes += Buffer.byteLength(source)
    longLines += lines.filter(line => Buffer.byteLength(line) > 140).length
    assert(lines.every(line => (line.match(/;/g) ?? []).length < 3), `src/${name} packs several statements on one line`)
  }
  assert(total <= 7230, `total src lines ${total} exceeds 7230`)
  assert(nonblank <= 7071, "src exceeds 7071 nonblank lines: " + nonblank)
  assert(bytes / total <= 52, `mean bytes per line ${bytes / total} exceeds 52`)
  assert(longLines <= 108, `found ${longLines} lines over 140 bytes (limit 108)`)
})
for (const scale of [1, 2]) test(`Full scale x${scale} recipes, offline adapters, parts, slot items and subjects stay under 60 KB`, () => {
  reset()
  fixture.catalog.loras = []
  const pad = (n, w) => String(n).padStart(w, "0")
  const [nSubjects, nParts, nSlots, nRecipes, nAdapters] = [153, 35, 35, 219, 1118].map(n => n * scale)
  for (let sub = 0; sub < nSubjects; sub++) {
    put("subjects", `subj-${pad(sub, 3)}`, {
      schema: 1, id: `subj-${pad(sub, 3)}`, name: `Hero ${sub}`,
      series: `Series ${sub % 12}`, aliases: [`H${sub}`, `Alias${sub}`],
    })
  }
  for (let b = 0; b < nParts; b++) {
    put("blocks", `part-${pad(b, 2)}`, {
      schema: 1, id: `part-${pad(b, 2)}`, name: `Scene Part ${b}`,
      overlayable: b % 35 < 25, positive: `cinematic scene ${b}`, negative: "",
      adapters: [], slots: [], defaults: {}, sequence: null, subject_ids: [`subj-${pad(b % nSubjects, 3)}`],
      model_families: [], layout: b === 0 ? { regions: [] } : null,
    })
  }
  for (let s = 0; s < nSlots; s++) {
    const items = Array.from({ length: s % 35 < 8 ? 30 : 29 }, (_, j) => ({
      id: `item-${s}-${j}`, label: `Option ${s}-${j}`,
      positive: `prompt clause ${s} ${j}`, negative: "", loras: [], slots: [],
    }))
    put("slots", `slot-${pad(s, 2)}`, {
      schema: 1, id: `slot-${pad(s, 2)}`, label: `Slot ${s}`, shared: true,
      selection: "single", allow_none: true, none_label: "None", default: [], items,
      subject_ids: [`subj-${pad(s % nSubjects, 3)}`],
    })
  }
  for (let r = 0; r < nRecipes; r++) {
    put("recipes", `recipe-${pad(r, 3)}`, {
      schema: 1, id: `recipe-${pad(r, 3)}`, name: `Character Preset ${r}`,
      model: "image-a", subject_ids: [`subj-${pad(r % nSubjects, 3)}`],
      prefix: { positive: `portrait preset ${r}`, loras: [] },
      slots: [{ slot_id: `slot-${pad(r % nSlots, 2)}` }],
      defaults: {}, suffix_positive: "", params: {},
    })
  }
  for (let a = 0; a < nAdapters; a++) {
    put("adapters", `prof-${pad(a, 4)}`, {
      schema: 1, id: `prof-${pad(a, 4)}`,
      file: `offline-${pad(a, 4)}.safetensors`,
      label: `Offline Adapter ${a}`, model: "image-a", default_scale: 0.8, recommended_scale: 0.7,
      aliases: [`oa-${a}`], subject_ids: [`subj-${pad(a % nSubjects, 3)}`],
      default_sets: ["main"], prompt_sets: [{ id: "main", label: "Main", positive: `trigger ${a}`, negative: "" }],
    })
  }
  const totalItems = Object.values(fixture.collections.slots).reduce((sum, doc) => sum + doc.value.items.length, 0)
  eq(totalItems, 1023 * scale)
  wb("switch", { value: `recipe-${pad(nRecipes - 1, 3)}` })
  wb("open", { value: { route: "subject:subj-000" } })
  assert(collection("adapters", { q: "offline-01" }).total > 0)
  gallery({ q: "preset" })
  const sizes = {}
  for (const [entity, payload] of Object.entries(fixture.state)) {
    const bytes = utf8Size(JSON.stringify(payload))
    sizes[entity] = bytes
    assert(bytes <= 60_000, `state.${entity} is ${bytes} bytes (limit 60000)`)
  }
  eq(fixture.state.counts.subjects, nSubjects)
  eq(fixture.state.counts.recipes, nRecipes)
  eq(collection("subjects").total, nSubjects)
  eq(collection("recipes").total, nRecipes)
  assert(sizes.workbench < 24 * 1024, `state.workbench is ${sizes.workbench} bytes`)
  print(`# full-scale x${scale} state bytes: ${JSON.stringify(sizes)}`)
})

test("R2: gallery query and studio.read images handle shared aliases and multi-model adapters without throwing", () => {
  reset()
  fixture.catalog.models.push({ id: "image-c", kind: "image", display_name: "Image C", image_capabilities: { supports_loras: true } })
  fixture.catalog.loras = [
    { model: "image-a", name: "shared.safetensors", sha256: "sha-a" },
    { model: "image-c", name: "shared.safetensors", sha256: "sha-c" },
  ]
  ok("save", { target: "subject", subject: { id: "s-alpha", name: "Alpha", series: "World A", aliases: ["AA"] } })
  ok("save", { target: "subject", subject: { id: "s-beta", name: "Beta", series: "World B", aliases: ["BB"] } })
  ok("save", { target: "adapter", path: "prof-a", adapter: {
    file: "shared.safetensors", label: "Twin", model: "image-a", aliases: ["twin-alias"], subject_ids: ["s-alpha"],
  } })
  ok("save", { target: "adapter", path: "prof-c", adapter: {
    file: "shared.safetensors", label: "Twin", model: "image-c", aliases: ["twin-alias"], subject_ids: ["s-beta"],
  } })
  const genA = ok("generate", { prompt: "scene a", params: { model: "image-a" }, adapters: [{ file: "shared.safetensors", scale: 0.7 }] })
  receiptFrom(genA.backend_task.items[0], 4101)
  fixture.media[0].session_uid = "session-1"
  const genC = ok("generate", { prompt: "scene c", params: { model: "image-c" }, adapters: [{ file: "shared.safetensors", scale: 0.7 }] })
  receiptFrom(genC.backend_task.items[0], 4102, { effective: { model: "image-c", steps: 24, cfg: 4, sampler: "euler" } })
  fixture.media[0].session_uid = "session-1"
  eq(gallery({ query: "World A" }).items.map(row => row.ordinal), [4101])
  eq(gallery({ query: "World B" }).items.map(row => row.ordinal), [4102])
  const readA = ok("read", { section: "images", query: "World A" }, "agent", "session-1")
  assert(readA.content.includes("#4101") && !readA.content.includes("#4102"), readA.content)
  const readB = ok("read", { section: "images", query: "World B" }, "agent", "session-1")
  assert(readB.content.includes("#4102") && !readB.content.includes("#4101"), readB.content)
})

test("R2: Turn off weights keeps default trigger words offline while legacy enabled false drops words", () => {
  reset()
  fixture.catalog.loras = []
  ok("save", { target: "adapter", path: "off-trig", adapter: {
    file: "offline-hero.safetensors", label: "Offline Hero", default_scale: 0.8,
    prompt_sets: [{ id: "def", label: "Default", positive: "hero emblem, silver cape" }],
    default_sets: ["def"],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "r-off", name: "Hero Recipe", model: "image-a",
    prefix: { positive: "portrait", loras: [{ file: "offline-hero.safetensors" }] },
  } })
  wb("switch", { value: "r-off" })
  eq(fixture.state.workbench.ready, false)
  eq(fixture.state.workbench.adapter_summary_parts.map(part => part.text).join(" · "), "1 missing")
  const issue = fixture.state.workbench.issues.find(i => i.message === "offline-hero.safetensors is not on disk.")
  eq(issue.action, { op: "set_adapter", file: "offline-hero.safetensors", value: { weights: false }, label: "Turn off weights" })
  wb("set_adapter", { file: issue.action.file, value: issue.action.value })
  eq(fixture.state.workbench.ready, true)
  eq(fixture.state.workbench.adapter_summary_parts.map(part => part.text).join(" · "), "1 words only")
  assert(fixture.state.workbench.positive.includes("hero emblem, silver cape"))
  const row = fixture.state.workbench.adapter_rows.find(r => r.file === "offline-hero.safetensors" && r.row_kind === "controls")
  eq(row.missing, false)
  eq(row.on_disk, false)
  eq(row.weights, false)
  wb("set_adapter", { file: "offline-hero.safetensors", value: { enabled: false } })
  assert(!fixture.state.workbench.positive.includes("hero emblem, silver cape"))
  eq(fixture.state.workbench.adapter_summary_parts.map(part => part.text).join(" · "), "")
  wb("reset_adapter", { file: "offline-hero.safetensors" })
  fixture.catalog.loras = [{ model: "image-a", name: "available-hero.safetensors" }]
  wb("refresh")
  const options = ok("query", { op: "picker", category: "adapters", model: "image-a", filter: { on_disk: true } }).items
  eq(options.map(item => item.file), ["available-hero.safetensors"])
  const change = wb("set_adapter", { path: "offline-hero.safetensors", file: options[0].id, value: { weights: true } })
  eq(fixture.state.workbench.ready, true)
  wb(change.undo.args.op, { token: change.undo.args.token })
  eq(fixture.state.workbench.ready, false)
})

test("R2: same-file multi-model profiles isolate routes, disk siblings, search dedupe and relink_to", () => {
  reset()
  fixture.catalog.models[1].image_capabilities.supports_loras = true
  fixture.catalog.loras = [
    { model: "image-a", name: "dual.safetensors", sha256: "sha-da", trigger_words: ["trig-a"] },
    { model: "image-b", name: "dual.safetensors", sha256: "sha-db", trigger_words: ["trig-b"] },
  ]
  ok("save", { target: "adapter", path: "dual-a", adapter: {
    file: "dual.safetensors", label: "Dual A", model: "image-a", default_scale: 0.7,
    prompt_sets: [{ id: "pa", label: "PA", positive: "word-a" }], default_sets: ["pa"],
  } })
  // Unprofiled disk sibling image-b must not be swallowed when image-a is profiled.
  const fileItems = collection("adapters", { q: "dual" }).items
  eq(fileItems.length, 2)
  assert(fileItems.some(i => i.route === "adapter:dual-a" && i.model === "image-a"))
  assert(fileItems.some(i => i.route === "adapter:image-b:dual.safetensors" && i.model === "image-b"))
  // Duplicate (file, model) must be rejected.
  bad("save", { target: "adapter", path: "dual-a-dup", adapter: { file: "dual.safetensors", label: "Dup", model: "image-a" } }, /already has a profile/)
  // Saving second model profile creates a distinct profile without overwriting dual-a.
  ok("save", { target: "adapter", path: "dual-b", adapter: {
    file: "dual.safetensors", label: "Dual B", model: "image-b", default_scale: 0.9,
    prompt_sets: [{ id: "pb", label: "PB", positive: "word-b" }], default_sets: ["pb"],
  } })
  eq(fixture.collections.adapters["dual-a"].value.label, "Dual A")
  eq(fixture.collections.adapters["dual-b"].value.label, "Dual B")
  wb("open", { value: { route: "adapter:dual-a" } })
  eq(fixture.state.detail.label, "Dual A")
  eq(fixture.state.detail.sets.length, 1)
  wb("open", { value: { route: "adapter:dual-b" } })
  eq(fixture.state.detail.label, "Dual B")
  eq(fixture.state.detail.sets[0].id, "pb")
  // Create search prefers active model and exposes results alongside items; pickers.models present.
  ok("save", { target: "recipe", recipe: { id: "ra", name: "Rec A", model: "image-a", prefix: { positive: "a", loras: [{ file: "dual.safetensors" }] } } })
  ok("save", { target: "recipe", recipe: { id: "rb", name: "Rec B", model: "image-b", prefix: { positive: "b", loras: [{ file: "dual.safetensors" }] } } })
  wb("switch", { value: "rb" })
  eq(ok("query", { op: "picker", scope: "adapter", model: "image-b", q: "dual" }).items[0].label, "Dual B")
  assert(collection("models").items.some(m => m.id === "image-a"))
  // Relink image-a profile only rewrites image-a recipe and image-a block, leaving image-b recipe and block untouched.
  ok("save", { target: "block", block: { id: "blk-a", name: "Part A", positive: "pa", model_families: ["image-a"], adapters: [{ file: "dual.safetensors" }] } })
  ok("save", { target: "block", block: { id: "blk-b", name: "Part B", positive: "pb", model_families: ["image-b"], adapters: [{ file: "dual.safetensors" }] } })
  fixture.catalog.loras = [
    { model: "image-a", name: "dual-v2.safetensors", sha256: "sha-da" },
    { model: "image-b", name: "dual.safetensors", sha256: "sha-db" },
  ]
  ok("save", { target: "adapter", path: "dual-a", adapter: { relink_to: "dual-v2.safetensors" } })
  eq(fixture.collections.recipes.ra.value.prefix.loras[0].file, "dual-v2.safetensors")
  eq(fixture.collections.recipes.rb.value.prefix.loras[0].file, "dual.safetensors")
  eq(fixture.collections.blocks["blk-a"].value.adapters[0].file, "dual-v2.safetensors")
  eq(fixture.collections.blocks["blk-b"].value.adapters[0].file, "dual.safetensors")
})

test("R2: deleteSubject with 70 linked assets chunks commit and undo, Rename supports subject and block, saveSubject disambiguates", () => {
  reset()
  ok("save", { target: "subject", subject: { id: "mega", name: "Mega", series: "Saga", aliases: ["M"] } })
  for (let i = 0; i < 70; i++) {
    put("recipes", `rec-${i}`, {
      schema: 1, id: `rec-${i}`, name: `Rec ${i}`, model: "image-a",
      subject_ids: ["mega"], prefix: { positive: `p ${i}`, loras: [] }, slots: [], defaults: {}, params: {},
    })
  }
  const preview = ok("read", { section: "delete_preview", target: "subject", path: "mega" })
  assert(preview.content.includes("Undo available"), preview.content)
  ok("delete", { target: "subject", path: "mega" })
  eq(fixture.collections.subjects.mega?.value ?? null, null)
  eq(fixture.collections.recipes["rec-0"].value.subject_ids, [])
  eq(fixture.collections.recipes["rec-69"].value.subject_ids, [])
  const delChangeId = fixture.records.at(-1).id
  ok("save", { target: "undo", change_id: delChangeId })
  eq(fixture.collections.subjects.mega.value.name, "Mega")
  eq(fixture.collections.recipes["rec-0"].value.subject_ids, ["mega"])
  eq(fixture.collections.recipes["rec-69"].value.subject_ids, ["mega"])
  // Library Rename works for subject and block.
  ok("save", { target: "block", block: { id: "blk-1", name: "Old Part", positive: "sky" } })
  wb("edit_field", { target: "subject", id: "mega", field: "name", value: "Mega Prime" })
  eq(fixture.collections.subjects.mega.value.name, "Mega Prime")
  wb("edit_field", { target: "block", id: "blk-1", field: "name", value: "New Part" })
  eq(fixture.collections.blocks["blk-1"].value.name, "New Part")
  // saveSubject unique short name updates existing; duplicate (name, series) rejected; ambiguous short name rejected.
  ok("save", { target: "subject", subject: { name: "Mega Prime", aliases: ["MP"] } })
  eq(fixture.collections.subjects.mega.value.aliases, ["MP"])
  bad("save", { target: "subject", path: "mega-dup", subject: { name: "Mega Prime", series: "Saga" } }, /already exists/)
  ok("save", { target: "subject", subject: { name: "Mega Prime", series: "Other Saga" } })
  bad("save", { target: "subject", subject: { name: "Mega Prime", aliases: ["X"] } }, /Ambiguous subject/)
})

test("L1 migration parity: multiline, trailing comma, explicit join_before/neg_join_before, empty block zero dangling sep, origin_key dedup", () => {
  reset()
  ok("save", { target: "block", block: { id: "lead", name: "Lead", positive: "line one\nline two,", negative: "blurry," } })
  ok("save", { target: "block", block: { id: "empty-blk", name: "Empty", positive: "   ", negative: "" } })
  ok("save", { target: "block", block: { id: "tail", name: "Tail", positive: "soft light", negative: "lowres" } })
  ok("save", { target: "block", block: { id: "wrap-lead", name: "Wrap Lead", sequence: [{ kind: "block", block_id: "lead" }] } })
  ok("save", { target: "recipe", recipe: {
    id: "l1-rec", name: "L1 Parity", model: "image-a",
    sequence: [
      { kind: "block", block_id: "lead" },
      { kind: "block", block_id: "empty-blk", join_before: "\n\n", neg_join_before: " | " },
      { kind: "block", block_id: "tail" },
      { kind: "inline", positive: "explicit break", negative: "bad hands", join_before: "\n", neg_join_before: ", " },
      { kind: "block", block_id: "wrap-lead" },
      { kind: "inline", positive: "explicit break", join_before: " " },
      { kind: "run_prompt" },
    ],
  } })
  const planned = ok("plan", { base: "defaults", recipe: "l1-rec", prompt: "extra note" })
  // Default join strips boundary trailing comma on non-empty join; empty block emits zero dangling separator;
  // explicit join_before/neg_join_before preserved byte-for-byte; duplicate origin_key (block:lead) deduped; inline repeats allowed.
  eq(planned.positive, "line one\nline two, soft light\nexplicit break explicit break, extra note")
  eq(planned.negative, "blurry, lowres, bad hands")
  assert(planned.build.some(row => row.label === "Part · Lead" && row.once === true && row.deduped === true))
  // Explicit join_before preserves trailing comma byte-for-byte when not using default ", ".
  ok("save", { target: "recipe", recipe: {
    id: "l1-explicit", name: "L1 Explicit", model: "image-a",
    sequence: [
      { kind: "inline", positive: "alpha," },
      { kind: "inline", positive: "beta", join_before: "\n" },
    ],
  } })
  const exp = ok("plan", { base: "defaults", recipe: "l1-explicit" })
  eq(exp.positive, "alpha,\nbeta")
})

test("L2 migration parity: include_slots disambiguation, auto_attach suppression, @block/slot isolation, recipe switch, subjects lookup and offline adapter words", () => {
  reset()
  ok("save", { target: "subject", subject: { id: "jia", name: "Jia", series: "Starport", aliases: ["Jia-S"] } })
  ok("save", { target: "slot", slot: {
    id: "common-outfits", label: "Common Outfits", shared: true, allow_none: true, default: [],
    auto_attach: { scope: "all", default_none: true },
    items: [
      { id: "coat", label: "Rain Coat", positive: "yellow rain coat" },
      { id: "uniform", label: "Common Uniform", positive: "standard uniform" },
    ],
  } })
  ok("save", { target: "slot", slot: {
    id: "jia-outfits", label: "Outfit", shared: true, allow_none: false, default: ["coat"],
    include_slots: ["common-outfits"], subject_ids: ["jia"],
    items: [
      { id: "coat", label: "Cruise Coat", positive: "navy cruise coat" },
    ],
  } })
  ok("save", { target: "slot", slot: {
    id: "expr", label: "Expression", shared: true, allow_none: true, default: [],
    auto_attach: { scope: "all", default_none: true },
    items: [
      { id: "smile", label: "Smile", positive: "gentle smile" },
      { id: "serious", label: "Serious", positive: "serious gaze" },
    ],
  } })
  ok("save", { target: "block", block: {
    id: "rain-scene", name: "Rain Scene", overlayable: true, positive: "rainy street",
    slots: [{ slot_id: "expr", mount_id: "expr" }], defaults: { expr: ["serious"] },
  } })
  ok("save", { target: "adapter", path: "jia-off", adapter: {
    file: "offline/jia_v2.safetensors", label: "Jia Offline", aliases: ["jia-lora"],
    subject_ids: ["jia"], default_scale: 0.8, recommended_scale: 0.7, default_sets: ["look"],
    prompt_sets: [{ id: "look", label: "Look", positive: "silver braids, blue eyes" }],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "jia-rec", name: "Jia", model: "image-a", subject_ids: ["jia"],
    sequence: [
      { kind: "inline", positive: "portrait of Jia" },
      { kind: "slot", slot_id: "jia-outfits", mount_id: "outfit" },
      { kind: "overlays" },
      { kind: "run_prompt" },
    ],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "yi-rec", name: "Yi", model: "image-a",
    sequence: [
      { kind: "inline", positive: "portrait of Yi" },
      { kind: "slot", slot_id: "common-outfits", mount_id: "outfit", default: ["uniform"] },
      { kind: "overlays" },
      { kind: "run_prompt" },
    ],
  } })
  // include_slots disambiguates colliding id via common-outfits:coat; auto_attach suppresses common-outfits on jia-rec.
  wb("switch", { value: "jia-rec" })
  const outfitRow = fixture.state.workbench.rows.find(r => r.key === "outfit")
  const offers = ok("query", { op: "picker", scope: "slot", slot_id: outfitRow.slot_id }).items
  assert(offers.some(o => o.id === "coat" && o.label === "Cruise Coat"))
  assert(offers.some(o => o.id === "common-outfits:coat" && o.label === "Rain Coat"))
  assert(!fixture.state.workbench.rows.some(r => r.key === "common-outfits"))
  // Overlay same-name slot @rain-scene/expr isolated from recipe auto_attach expr.
  wb("add_part", { value: "rain-scene" })
  wb("set_pick", { path: "expr", value: "smile" })
  assert(fixture.state.workbench.positive.includes("gentle smile"))
  assert(fixture.state.workbench.positive.includes("serious gaze"))
  // Switch recipe: exclusive Cruise Coat falls back with note; overlay & shared expr preserved.
  wb("switch", { value: "yi-rec" })
  eq(fixture.state.workbench.rows.find(r => r.key === "expr").value, "smile")
  assert(fixture.state.workbench.part_rows.some(p => p.value === "rain-scene"))
  // Lookup by subject alias aggregates recipes, slots, adapters.
  const lookup = ok("read", { section: "lookup", query: "Jia-S" })
  assert(lookup.content.includes("Jia · Starport"))
  assert(lookup.content.includes("Jia Offline (Not on disk)"))
  // Offline adapter borrows words with weights: false and passes planning cleanly.
  const offPlan = ok("plan", {
    base: "defaults", recipe: "jia-rec",
    adapters: [{ file: "jia-lora", weights: false, use_sets: ["look"] }],
  })
  assert(offPlan.content.startsWith("Ready"), offPlan.content)
  assert(offPlan.positive.includes("silver braids, blue eyes"))
})

test("L3 migration parity: stateless studio.plan/generate, read(compose) matches selections, dropped_picks, lock_seed, zero stage mutation and delete fence", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "shared-wear", label: "Common", shared: true, allow_none: true, default: [],
    items: [{ id: "scarf", label: "Scarf", positive: "red scarf" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "a-only", label: "Style", shared: true, allow_none: false, default: ["velvet"],
    include_slots: ["shared-wear"],
    items: [{ id: "velvet", label: "Velvet", positive: "velvet cloak" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "b-only", label: "Style", shared: true, allow_none: false, default: ["linen"],
    include_slots: ["shared-wear"],
    items: [{ id: "linen", label: "Linen", positive: "linen shirt" }],
  } })
  ok("save", { target: "block", block: { id: "hidden-part", name: "Hidden Lens", overlayable: false, positive: "50mm lens" } })
  ok("save", { target: "block", block: {
    id: "rain-part", name: "Rain", overlayable: true, positive: "raindrops",
    slots: [{ slot_id: "shared-wear", mount_id: "acc" }], defaults: { acc: [] },
  } })
  ok("save", { target: "adapter", path: "film-a", adapter: {
    file: "mix.safetensors", label: "Film A", aliases: ["film-alias"], default_scale: 0.6,
    default_sets: ["grain"], prompt_sets: [{ id: "grain", label: "Grain", positive: "film grain" }],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "rec-a", name: "Alpha", model: "image-a",
    sequence: [{ kind: "inline", positive: "hero A" }, { kind: "slot", slot_id: "a-only", mount_id: "style" }, { kind: "overlays" }, { kind: "run_prompt" }],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "rec-b", name: "Beta", model: "image-a",
    sequence: [{ kind: "inline", positive: "hero B" }, { kind: "slot", slot_id: "b-only", mount_id: "style" }, { kind: "overlays" }, { kind: "run_prompt" }],
  } })
  wb("switch", { value: "rec-a" })
  wb("add_part", { value: "rain-part" })
  wb("set_pick", { path: "@rain-part/acc", value: "scarf" })
  const stageBefore = clone(fixture.collections.workbench.stage.value)
  // The editable rows select the same values as the complete composition.
  const composed = ok("read", { section: "compose", base: "workbench" })
  const selections = rows => rows.map(({ key, value }) => ({ key, value }))
  eq(selections(composed.rows), selections(fixture.state.workbench.rows))
  // Agent studio.plan with base: workbench + recipe: rec-b preserves overlays & drops incompatible velvet with explicit dropped_picks.
  const switchedPlan = ok("plan", {
    base: "workbench", recipe: "rec-b",
    picks: { style: "scarf" },
    adapters: [{ file: "film-alias", scale: 0.7 }],
  })
  assert(switchedPlan.positive.includes("hero B"))
  assert(switchedPlan.positive.includes("raindrops"))
  assert(switchedPlan.positive.includes("red scarf"))
  assert(switchedPlan.positive.includes("film grain"))
  // Agent can name non-overlayable block in overlays, and pass [] to clear overlays.
  const hiddenPlan = ok("plan", { base: "defaults", recipe: "rec-a", overlays: ["hidden-part"] })
  assert(hiddenPlan.positive.includes("50mm lens"))
  const clearedPlan = ok("plan", { base: "workbench", overlays: [] })
  assert(!clearedPlan.positive.includes("raindrops"))
  // Switch recipe dropping exclusive pick reports dropped_picks explicitly.
  wb("set_pick", { path: "style", value: "velvet" })
  // Force an explicit pick on stage (velvet is default, so test with a non-default exclusive item).
  ok("save", { target: "item", path: "a-only / Silk", item: { id: "silk", label: "Silk", positive: "silk robe" } })
  wb("set_pick", { path: "style", value: "silk" })
  const stageWithSilk = clone(fixture.collections.workbench.stage.value)
  const dropPlan = ok("plan", { base: "workbench", recipe: "rec-b" })
  eq(dropPlan.dropped_picks.length, 1)
  assert(dropPlan.dropped_picks[0].reason.includes("Silk is not in Beta. Using Linen."))
  // Generate #10 with seed 4242, then test base: "#10" with lock_seed true vs false.
  const gen10 = ok("generate", { base: "defaults", recipe: "rec-a", overlays: ["rain-part"], params: { seed: 4242 } }).backend_task.items[0]
  receiptFrom(gen10, 10)
  const lockedGen = ok("generate", { base: "#10", lock_seed: true }).backend_task.items[0]
  eq(lockedGen.request.seed, 4242)
  assert(lockedGen.request.prompt.includes("raindrops"))
  const unlockedPlan = ok("plan", { base: "#10" })
  assert(unlockedPlan.content.includes("Seed: random"))
  // Zero side effects on workbench stage from any agent plan/generate call.
  eq(fixture.collections.workbench.stage.value, stageWithSilk)
  assert(stageBefore)
  // Cross-session and no-session delete(target: "images") hard-rejected.
  bad("delete", { target: "images", ordinals: [10] }, /active chat session/, "agent", null)
  bad("delete", { target: "images", ordinals: [10] }, /unavailable in this chat/, "agent", "other-session")
  ok("delete", { target: "images", ordinals: [10] }, "agent", "session-10")
})

test("L4 migration parity: block.layout validation, region binding/override, zero residue, provenance.layout, unsupported_by_model and supports_regions", () => {
  reset()
  ok("save", { target: "slot", slot: {
    id: "guest", label: "Guest", shared: true, allow_none: false, default: ["cat"],
    items: [
      { id: "cat", label: "Window Cat", positive: "tabby cat on sill" },
      { id: "dog", label: "Guard Dog", positive: "corgi by window" },
    ],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "jia-win", name: "Jia", model: "image-a",
    sequence: [
      { kind: "inline", positive: "Jia in sweater", negative: "blurry face" },
      { kind: "slot", slot_id: "guest", mount_id: "guest" },
      { kind: "overlays" },
      { kind: "run_prompt" },
    ],
  } })
  // Validation rejects bad rect, duplicate region id, empty label, missing bound slot.
  bad("save", { target: "block", block: { id: "bad-rect", name: "Bad", layout: { regions: [{ id: "l", label: "Left", rect: [0.5, 0, 0.5, 1] }] } } }, /0 <= x0 < x1 <= 1/)
  bad("save", { target: "block", block: { id: "bad-dup", name: "Bad", layout: { regions: [{ id: "r", label: "A", rect: [0, 0, 0.5, 1] }, { id: "r", label: "B", rect: [0.5, 0, 1, 1] }] } } }, /Duplicate region/)
  bad("save", { target: "block", block: { id: "bad-slot", name: "Bad", layout: { regions: [{ id: "r", label: "A", rect: [0, 0, 1, 1], bind: "slot:nope" }] } } }, /missing slot/)
  ok("save", { target: "block", block: {
    id: "two-window", name: "Two at Window", overlayable: true,
    layout: {
      aspect: "16:9", background: "sunlit cafe window",
      regions: [
        { id: "left", label: "Left", rect: [0, 0, 0.5, 1], bind: "recipe" },
        { id: "right", label: "Right", rect: [0.5, 0, 1, 1], bind: "slot:guest", positive: "potted fern" },
      ],
    },
  } })
  ok("save", { target: "block", block: { id: "plain-part", name: "Plain Scene", overlayable: true, positive: "quiet hall" } })
  // Detail projection for block exposes detail.regions with read-only ASCII area (no dashes or semicolons).
  wb("open", { value: { target: "block", path: "two-window" } })
  eq(fixture.state.detail.regions.length, 2)
  eq(fixture.state.detail.regions[0].area, "x 0% to 50%, y 0% to 100%")
  eq(fixture.state.detail.regions[1].filled_by, "slot:guest")
  assert(!/[—–;]/.test(fixture.state.detail.regions[0].area))
  // Model without supports_regions: unsupported_by_model, ordered merge, NO fabricated spatial words, NO aspect warning, recipe not duplicated.
  wb("switch", { value: "jia-win" })
  wb("add_part", { value: "two-window" })
  wb("set_size", { value: "3:4" })
  eq(fixture.state.workbench.layout_note, "image-a does not place regions. Region words are added in order.")
  assert(!fixture.state.workbench.issues.some(i => /aspect|squeeze|ratio/i.test(i.message)))
  eq(fixture.state.workbench.positive, "sunlit cafe window, Jia in sweater, tabby cat on sill")
  assert(!/\b(left|right|top|bottom)\b/i.test(fixture.state.workbench.positive))
  // workbench.rows contains region and region_area rows.
  const regionRow = fixture.state.workbench.rows.find(r => r.key === "@two-window/region:right")
  const areaRow = fixture.state.workbench.rows.find(r => r.key === "@two-window/region:right:area")
  eq([regionRow.row_kind, regionRow.value, areaRow.row_kind, areaRow.value], ["region", "slot:guest", "region_area", "x 50% to 100%, y 0% to 100%"])
  // Per-run override changes right region to Its own words without mutating block default; switching to plain part leaves 0 residue.
  wb("set_pick", { path: "@two-window/region:right", value: "self" })
  eq(fixture.collections.blocks["two-window"].value.layout.regions[1].bind, "slot:guest")
  assert(fixture.state.workbench.positive.includes("potted fern"))
  wb("set_part", { path: "part:0", value: "plain-part" })
  eq(fixture.state.workbench.layout_note, "")
  assert(!fixture.state.workbench.rows.some(r => r.row_kind === "region" || r.row_kind === "region_area"))
  assert(!fixture.state.workbench.positive.includes("potted fern"))
  // Switching back restores overlay_memory region override.
  wb("set_part", { path: "part:0", value: "two-window" })
  eq(fixture.state.workbench.rows.find(r => r.key === "@two-window/region:right").value, "self")
  // Generate with unsupported_by_model freezes provenance.layout and image detail projects regions + layout_executed: false.
  const genDeg = ok("generate", { base: "workbench", params: { seed: 77 } }).backend_task.items[0]
  eq(genDeg.provenance.layout.layout_execution, "unsupported_by_model")
  eq(genDeg.provenance.layout.regions.length, 2)
  receiptFrom(genDeg, 20)
  wb("open", { value: { target: "image", path: "#20" } })
  eq(fixture.state.image.layout_executed, false)
  eq(fixture.state.image.regions.filter(r => r.kind === "region").map(r => r.label), ["Left", "Right"])
  // Model WITH supports_regions: true passes structured request.regions and sets layout_execution: "regions" & layout_executed: true.
  fixture.catalog.models.push({
    id: "image-regions", kind: "image", display_name: "Region Model",
    image_capabilities: { supports_regions: true, supports_negative_prompt: true, supports_loras: true },
  })
  const planReg = ok("plan", { base: "defaults", recipe: "jia-win", overlays: ["two-window"], params: { model: "image-regions" } })
  eq(planReg.layout_execution, "regions")
  eq(planReg.layout_note, "")
  const genReg = ok("generate", { base: "defaults", recipe: "jia-win", overlays: ["two-window"], params: { model: "image-regions", seed: 88 } }).backend_task.items[0]
  eq(genReg.request.prompt, "sunlit cafe window")
  eq(genReg.request.regions, [
    { id: "left", rect: [0, 0, 0.5, 1], prompt: "Jia in sweater", negative_prompt: "blurry face" },
    { id: "right", rect: [0.5, 0, 1, 1], prompt: "tabby cat on sill" },
  ])
  receiptFrom(genReg, 21)
  wb("open", { value: { target: "image", path: "#21" } })
  eq(fixture.state.image.layout_executed, true)
  eq(fixture.state.image.regions.slice(0, 2), [{ key: "0", kind: "region", label: "Left", filled_by: "This recipe" }, { key: "0:area", kind: "area", area: "x 0% to 50%, y 0% to 100%" }])
})

test("R2 regressions: embedded layout Save defaults, region #N restore, empty background, Create options, placement, multi-region note, summary/compose text and set_region_bind", () => {
  reset()
  fixture.catalog.models.push({
    id: "image-regions", kind: "image", display_name: "Region Model",
    image_capabilities: { supports_regions: true, supports_negative_prompt: true, supports_loras: true },
  })
  ok("save", { target: "slot", slot: {
    id: "guest", label: "Guest", shared: true, allow_none: false, default: ["cat"],
    items: [
      { id: "cat", label: "Window Cat", positive: "tabby cat," },
      { id: "dog", label: "Guard Dog", positive: "corgi dog" },
    ],
  } })
  ok("save", { target: "slot", slot: {
    id: "unmounted-empty", label: "Unmounted Empty", shared: true, allow_none: true, default: [],
    items: [{ id: "u1", label: "Extra", positive: "extra prop" }],
  } })
  ok("save", { target: "slot", slot: {
    id: "unmounted-lora", label: "Unmounted Lora", shared: true, allow_none: false, default: ["ul1"],
    items: [{ id: "ul1", label: "With Lora", positive: "glowing trim,", loras: [{ file: "fixture.safetensors", scale: 0.6 }] }],
  } })
  ok("save", { target: "slot", slot: {
    id: "only-in-a", label: "Only A", shared: true, allow_none: false, default: ["a1"],
    items: [
      { id: "a1", label: "Alpha", positive: "alpha glow" },
      { id: "a2", label: "Beta", positive: "beta glow" },
    ],
  } })
  ok("save", { target: "block", block: {
    id: "empty-layout", name: "Empty Layout", overlayable: true, layout: { regions: [] },
  } })
  assert(collection("parts").items.some(p => p.id === "empty-layout"))
  ok("save", { target: "block", block: {
    id: "emb-layout", name: "Embedded Split", positive: "frame border",
    slots: [{ slot_id: "guest", mount_id: "guest" }],
    layout: {
      aspect: "16:9", background: "",
      regions: [
        { id: "left", label: "Left", rect: [0, 0, 0.5, 1], bind: "recipe" },
        { id: "right", label: "Right", rect: [0.5, 0, 1, 1], bind: "slot:guest", positive: "fern" },
      ],
    },
  } })
  ok("save", { target: "recipe", recipe: {
    id: "rec-emb", name: "Embedded Rec", model: "image-regions",
    sequence: [
      { kind: "inline", positive: "Jia portrait" },
      { kind: "slot", slot_id: "only-in-a", mount_id: "only-in-a" },
      { kind: "block", block_id: "emb-layout" },
      { kind: "overlays" },
      { kind: "run_prompt" },
    ],
  } })
  ok("save", { target: "recipe", recipe: {
    id: "rec-other", name: "Other Rec", model: "image-a",
    sequence: [{ kind: "inline", positive: "Solo scene" }, { kind: "overlays" }, { kind: "run_prompt" }],
  } })
  // 1. Embedded layout block does NOT swallow its own body into bind: "recipe", and Save defaults does not crash or persist /region:.
  wb("switch", { value: "rec-emb" })
  const planEmb = ok("plan", { base: "workbench" })
  assert(planEmb.positive.includes("frame border"))
  assert(!planEmb.build.some(b => b.text === "Jia portrait"))
  wb("set_pick", { path: "@emb-layout/region:right", value: "self" })
  eq(fixture.state.workbench.can_save_defaults, false)
  wb("set_param", { field: "steps", value: 25 })
  eq(fixture.state.workbench.can_save_defaults, true)
  wb("save")
  eq(fixture.collections.recipes["rec-emb"].value.defaults["@emb-layout/region:right"], undefined)
  eq(fixture.state.workbench.rows.find(r => r.key === "@emb-layout/region:right").value, "self")
  // 2. Create dropdown excludes unmounted shared slots while block detail includes them.
  const createOpts = fixture.state.workbench.rows.find(r => r.key === "@emb-layout/region:right").options.map(o => o.value)
  assert(!createOpts.includes("slot:unmounted-empty"))
  wb("open", { value: { target: "block", path: "emb-layout" } })
  assert(fixture.state.detail.regions[0].filled_by_options.some(o => o.value === "slot:unmounted-empty"))
  // 3. Empty background (request.prompt === "") + supports_regions: true -> generate -> #N restore + Use settings + replay_of + upscale + aspect warning.
  ok("save", { target: "block", block: {
    id: "empty-bg-layout", name: "Empty BG Split", overlayable: true,
    layout: {
      aspect: "16:9", background: "",
      regions: [
        { id: "left", label: "Left", rect: [0, 0, 0.5, 1], bind: "recipe" },
        { id: "right", label: "Right", rect: [0.5, 0, 1, 1], bind: "slot:guest", positive: "fern" },
      ],
    },
  } })
  ok("save", { target: "recipe", recipe: {
    id: "rec-empty-bg", name: "Empty BG Rec", model: "image-regions",
    sequence: [{ kind: "inline", positive: "Jia portrait" }, { kind: "slot", slot_id: "guest", mount_id: "guest" }, { kind: "overlays" }, { kind: "run_prompt" }],
  } })
  wb("switch", { value: "rec-empty-bg" })
  wb("add_part", { value: "empty-bg-layout" })
  wb("set_pick", { path: "@empty-bg-layout/region:right", value: "self" })
  wb("set_size", { value: "3:4" })
  assert(fixture.state.workbench.issues.some(i => i.severity === "warning" && /16:9/.test(i.message) && !/[;—–]/.test(i.message)))
  const genEmptyBg = ok("generate", { base: "workbench", params: { seed: 91 } })
  const emptyItem = genEmptyBg.backend_task.items[0]
  eq(emptyItem.request.prompt, "")
  eq(emptyItem.provenance.layout.regions[1].bind, "self")
  receiptFrom(emptyItem, 30, { effective: { model: "image-regions", steps: 24, cfg: 4, sampler: "euler" } })
  const fromImgPlan = ok("plan", { base: "#30" })
  assert(fromImgPlan.layout_execution === "regions")
  wb("reset_pick", { path: "@empty-bg-layout/region:right" })
  wb("use_settings", { image: "#30" })
  eq(fixture.state.workbench.rows.find(r => r.key === "@empty-bg-layout/region:right").value, "self")
  ok("plan", { replay_of: "#30" })
  const upRes = ok("upscale", { image: "#30", scale: 2 }, "agent", "session-30")
  assert(upRes.backend_task.items[0].provenance.origin_request != null)
  wb("remove_part", { path: "part:0" })
  // 4. Region rows placed right after owning part, multi-region note, unsupported part note, and set_region_bind.
  ok("save", { target: "block", block: {
    id: "lay-1", name: "First Layout", overlayable: true,
    slots: [{ slot_id: "guest", mount_id: "guest" }],
    layout: { regions: [{ id: "a", label: "A", rect: [0, 0, 1, 1], positive: "first" }] },
  } })
  ok("save", { target: "block", block: {
    id: "plain-after", name: "Plain After", overlayable: true,
    slots: [{ slot_id: "guest", mount_id: "guest" }],
  } })
  ok("save", { target: "block", block: {
    id: "lay-2", name: "Second Layout", overlayable: true,
    layout: { regions: [{ id: "b", label: "B", rect: [0, 0, 1, 1], bind: "slot:unmounted-lora", positive: "second" }] },
  } })
  wb("switch", { value: "rec-other" })
  wb("add_part", { value: "lay-1" })
  wb("add_part", { value: "plain-after" })
  const rowKeys = fixture.state.workbench.rows.map(r => r.key)
  assert(rowKeys.indexOf("@lay-1/region:a") > rowKeys.indexOf("@lay-1/guest"))
  assert(rowKeys.indexOf("@lay-1/region:a:area") < rowKeys.indexOf("@plain-after/guest"))
  assert(fixture.state.workbench.part_rows[0].note?.text.includes("does not place regions"))
  wb("add_part", { value: "lay-2" })
  eq(fixture.state.workbench.part_rows[0].note?.text, "First Layout regions are replaced by Second Layout.")
  // Unmounted slot with LoRA triggers disk validation, and once on disk registers adapter; empty default does not throw.
  bad("generate", { base: "workbench", params: { seed: 92 } }, /fixture\.safetensors is not on disk/)
  fixture.catalog.loras.push({ model: "image-a", name: "fixture.safetensors", sha256: "lora-1" })
  const genLora = ok("generate", { base: "workbench", params: { seed: 92 } })
  eq(genLora.backend_task.items[0].request.loras.map(l => l.path), ["fixture.safetensors"])
  assert(genLora.content.includes("does not place regions"))
  assert(!ok("generate", { base: "workbench", params: { seed: 92 } }, "ui").content.includes("does not place regions"))
  wb("set_region_bind", { path: "lay-2", field: "b", value: "slot:unmounted-empty" })
  eq(fixture.collections.blocks["lay-2"].value.layout.regions[0].bind, "slot:unmounted-empty")
  // 5. generate summary and read(compose) content carry Dropped: lines and display names.
  wb("switch", { value: "rec-emb" })
  wb("set_pick", { path: "only-in-a", value: "a2" })
  const genDrop = ok("generate", { base: "workbench", recipe: "rec-other", params: { seed: 93 } })
  assert(genDrop.content.includes("Dropped:") && genDrop.backend_task.summary_header.includes("Dropped:"))
  const comp = ok("read", { section: "compose", base: "workbench", recipe: "rec-other" })
  assert(comp.content.includes("Dropped:") && comp.content.includes("Window Cat"))
  // 6. Persisted stale region override falls back safely without breaking refreshViews.
  wb("remove_part", { path: "part:2" })
  wb("remove_part", { path: "part:1" })
  wb("remove_part", { path: "part:0" })
  fixture.collections.workbench.stage.value.picks["@emb-layout/region:right"] = "slot:deleted-slot"
  wb("refresh")
  eq(fixture.state.workbench.rows.find(r => r.key === "@emb-layout/region:right").value, "slot:guest")
})
test("Library search matches names, aliases, series and subjects across all five groups", () => {
  reset()
  ok("save", { target: "subject", subject: { id: "jia", name: "Jia", series: "Starport", aliases: ["Tide"] } })
  ok("save", { target: "slot", path: "outfits", slot: { label: "Outfits", subject_ids: ["jia"], items: [{ id: "coat", label: "Coat", positive: "coat" }] } })
  ok("save", { target: "block", block: { id: "look", name: "Look", positive: "silver hair", subject_ids: ["jia"] } })
  ok("save", { target: "adapter", path: "jia-v2", adapter: { file: "jia.safetensors", label: "Jia v2", subject_ids: ["jia"] } })
  ok("save", { target: "recipe", recipe: { id: "jia-moss", name: "Jia MOSS", model: "image-a", subject_ids: ["jia"], prefix: { positive: "p" } } })
  ok("save", { target: "recipe", recipe: { id: "other", name: "Other", model: "image-a", prefix: { positive: "q" } } })
  eq(fixture.state.counts, { recipes: 2, parts: 1, slots: 1, subjects: 1, adapters: 3, models: 2 })
  eq(["recipes", "parts", "slots", "adapters", "subjects"].map(category =>
    collection(category, { q: "tide" }).items.map(row => row.route)),
  [["recipe:jia-moss"], ["block:look"], ["slot:outfits"], ["adapter:jia-v2"], ["subject:jia"]])
  eq([collection("recipes", { q: "Other" }).total, collection("subjects", { q: "Other" }).total], [1, 0])
})

test("Order edits rows by key, writes the order of an older recipe and keeps anchors", () => {
  composition()
  wb("open", { value: { target: "recipe", path: "portraits" } })
  const keys = () => fixture.state.detail.order.map(row => row.key)
  eq(keys(), ["text:prefix", "slot:character", "overlays", "run_prompt", "slot:scene", "text:suffix"])
  const order = (path, field, value = null) => wb("order", { target: "recipe", id: "portraits", path, field, value })
  order("slot:scene", "up")
  let recipe = fixture.collections.recipes.portraits.value
  eq([recipe.prefix, recipe.slots, recipe.suffix_positive], [{}, [], ""])
  eq(keys(), ["text:prefix", "slot:character", "overlays", "slot:scene", "run_prompt", "text:suffix"])
  order("slot:scene", "join", "line")
  order("slot:scene", "join", "comma")
  eq(fixture.collections.recipes.portraits.value.sequence[3], { kind: "slot", slot_id: "scene" })
  order("slot:scene", "join", "blank")
  eq(fixture.state.detail.order[3].join, "blank")
  order("slot:scene", "default", "market")
  order("slot:scene", "allow_none", false)
  order("text:prefix", "positive", "studio photo")
  wb("order_add", { target: "recipe", id: "portraits", field: "text", value: "soft rim light" })
  wb("order_add", { target: "recipe", id: "portraits", field: "new_slot", value: "Pose" })
  order("text:suffix", "remove")
  recipe = fixture.collections.recipes.portraits.value
  eq([recipe.defaults.scene, recipe.sequence[3].join_before, recipe.sequence[3].allow_none, recipe.sequence[0].positive],
    [["market"], "\n\n", false, "studio photo"])
  eq(keys().slice(-2), ["text:text", "slot:pose"])
  eq(fixture.collections.slots.pose.value.shared, true)
  bad("workbench", { op: "order", target: "recipe", id: "portraits", path: "overlays", field: "remove" }, /stays in every order/, "ui")
  bad("workbench", { op: "order", target: "recipe", id: "portraits", path: "missing", field: "up" }, /Choose a row/, "ui")
  const prompt = resolve().request.prompt
  assert(prompt.startsWith("studio photo, silver hair") && prompt.endsWith("silver star\n\nnight market, soft rim light"), prompt)
  // Recipe adapters move onto the first text row once the recipe has an order.
  wb("attach_adapter", { target: "recipe", id: "portraits", value: "raw.safetensors" })
  eq(fixture.collections.recipes.portraits.value.sequence[0].adapters, [{ file: "raw.safetensors", scale: null, use_sets: null }])
})

test("Detail fields save by name, guard Show in every recipe and list what links to each asset", () => {
  composition()
  ok("save", { target: "slot", path: "common", slot: { label: "Common", items: [{ id: "scarf", label: "Scarf", positive: "scarf" }] } })
  ok("save", { target: "subject", subject: { id: "mira", name: "Mira", series: "Harbor" } })
  const field = (target, id, name, value, extra = {}) => wb("edit_field", { target, id, field: name, value, ...extra })
  wb("open", { value: { target: "slot", path: "scene" } })
  eq(fixture.state.detail.also_offers_options.map(row => row.value), ["character", "common"])
  field("slot", "scene", "include_slots", ["common"])
  field("slot", "scene", "show_everywhere", true)
  eq([fixture.state.detail.errors, fixture.collections.slots.scene.value.auto_attach],
    [["A slot shown in every recipe must default to None."], undefined])
  eq(fixture.state.detail.link_rows.map(row => [row.group, row.label]), [["Used by", "Portraits"]])
  field("slot", "scene", "default", "")
  eq(fixture.state.detail.errors, [])
  field("slot", "scene", "show_everywhere", true)
  eq(fixture.collections.slots.scene.value.auto_attach, { scope: "all", model_families: [], default_none: true })
  field("slot", "scene", "model_families", ["full"])
  eq(fixture.collections.slots.scene.value.auto_attach.model_families, ["full"])
  field("recipe", "portraits", "subject_ids", ["mira"])
  field("subject", "mira", "aliases", "Mi, Tide")
  ok("save", { target: "block", block: { id: "look", name: "Look", positive: "a", subject_ids: ["mira"] } })
  field("block", "look", "show_in_create", true)
  field("block", "look", "positive", "silver look")
  wb("part_slots", { id: "look", field: "new_slot", value: "Pose" })
  wb("part_slots", { id: "look", field: "slot", value: "common" })
  wb("open", { value: { target: "block", path: "look" } })
  eq([fixture.state.detail.fields.show_in_create, fixture.state.detail.fields.positive, fixture.state.detail.mounts.map(row => row.key)],
    [true, "silver look", ["pose", "common"]])
  wb("part_slots", { id: "look", field: "remove", path: "pose" })
  wb("open", { value: { route: "subject:mira" } })
  eq([fixture.state.detail.aliases_text, fixture.state.detail.link_rows.map(row => `${row.group}/${row.label}`)],
    ["Mi, Tide", ["Recipes/Portraits", "Parts/Look"]])
  wb("open", { value: { target: "adapter", path: "mix" } })
  field("adapter", "mix", "recommended_scale", 0.6)
  eq([fixture.collections.adapters.mix.value.recommended_scale, fixture.state.detail.set_rows.map(set => set.default)], [0.6, [true, false]])
  bad("workbench", { op: "edit_field", target: "recipe", id: "portraits", field: "positive", value: "x" }, /editable field/, "ui")
})

test("Image details freeze each source with changed and deleted states and Save as recipe leaves parts out", () => {
  composition()
  ok("save", { target: "block", block: { id: "rain", name: "Rain", overlayable: true, positive: "heavy rain" } })
  wb("switch", { value: "portraits" })
  wb("add_part", { value: "rain" })
  const generated = ok("generate", { base: "workbench" }).backend_task.items[0]
  const hash = receiptFrom(generated, 7)
  ok("save", { target: "item", path: "character=mira", item: { positive: "white hair" } })
  ok("save", { target: "block", path: "rain", block: { positive: "light rain" } })
  wb("open", { value: { target: "image", path: hash } })
  const frozen = Object.fromEntries([...fixture.state.image.frozen].reverse().map(row => [row.label, [row.text, row.state]]))
  eq([frozen["Character · Mira"], frozen["Part · Rain"], frozen.Recipe], [["silver hair", "changed"], ["heavy rain", "changed"], ["photo", ""]])
  ok("delete", { target: "item", path: "scene=cafe" })
  wb("open", { value: { target: "image", path: hash } })
  eq(fixture.state.image.frozen.find(row => row.label === "Scene · Café").state, "deleted")
  eq(gallery({}).items[0]?.provenance.sources, undefined)
  wb("save_as_recipe", { image: hash, value: "Kept" })
  const kept = Object.values(fixture.collections.recipes).find(doc => doc.value?.name === "Kept").value
  assert(!kept.prefix.positive.includes("heavy rain") && kept.prefix.positive.startsWith("photo, silver hair"), kept.prefix.positive)
})

test("An image stores each long text once and settings read back the same as from a full copy", () => {
  const words = name => `${name} ${"雪原の港".repeat(400)}`
  const texts = ["scene", "part", "run"].map(words)
  const run = older => {
    composition()
    ok("save", { target: "item", path: "scene=cafe", item: { positive: texts[0] } })
    ok("save", { target: "block", block: { id: "rain", name: "Rain", overlayable: true, positive: texts[1] } })
    wb("switch", { value: "portraits" })
    wb("add_part", { value: "rain" })
    wb("set_pick", { path: "scene", value: "cafe" })
    wb("prompt", { value: texts[2] })
    const item = ok("generate", { base: "workbench", params: { seed: 5 } }).backend_task.items[0]
    const stored = item.provenance
    const full = hydrateProvenance(stored)
    for (const text of texts) eq(JSON.stringify(stored).split(text).length, 2)
    assert(utf8Size(JSON.stringify(stored)) < utf8Size(JSON.stringify(full)) / 2)
    assert(utf8Size(JSON.stringify(item.display)) < 450, JSON.stringify(item.display))
    eq(full.sources.filter(row => texts.includes(row.text)).length, 3)
    eq(hydrateProvenance(full), full)
    if (older) {
      item.provenance = clone(full)
      for (const pick of item.provenance.picks) for (const chosen of pick.items) chosen.mounts = []
    }
    const hash = receiptFrom(item, 7)
    ok("delete", { target: "item", path: "scene=cafe" })
    ok("save", { target: "item", path: "character=mira", item: { positive: "white hair" } })
    wb("open", { value: { target: "image", path: hash } })
    const { rows, frozen } = fixture.state.image
    wb("save_as_recipe", { image: hash, value: "Kept" })
    wb("use_settings", { image: hash })
    const stage = clone(fixture.collections.workbench.stage.value)
    for (const orphan of stage.orphaned_picks) for (const entry of orphan.entries) for (const chosen of entry.items) delete chosen.mounts
    for (const orphan of stage.orphaned_picks) delete orphan.item.mounts
    const recipe = Object.values(fixture.collections.recipes).find(doc => doc.value?.name === "Kept").value
    assert(recipe.prefix.positive.includes(texts[0]) && !recipe.prefix.positive.includes(texts[1]))
    eq(stage.orphaned_picks[0].item.payload.positive, texts[0])
    eq(stage.changed_picks.character[0].payload.positive, "silver hair")
    // A changed prompt no longer holds the old texts, and an upscale holds them in its origin.
    const modified = ok("generate", { modify_of: "#7", prompt: "harbor" }).backend_task.items[0].provenance
    const upscaled = ok("upscale", { image: "#7", model: "upscale-a" }, "ui").backend_task.items[0].provenance
    for (const text of texts) for (const row of [modified, upscaled]) eq(JSON.stringify(row).split(text).length, 2)
    return { rows, frozen, stage, recipe }
  }
  eq(run(false), run(true))
})
test("A compare of long prompts stores each prompt once and keeps its captions in a filtered gallery", () => {
  composition()
  const prompts = ["dawn", "dusk"].map(name => `${name} ${"雪原の港".repeat(400)}`)
  const vary = { target: "prompt", values: prompts }
  let ordinal = 7
  for (const base of [{ recipe: "portraits" }, { modify_of: "#7" }]) {
    const { items } = ok("generate", { ...base, vary }).backend_task
    for (const [index, item] of items.entries()) {
      eq(JSON.stringify(item.provenance).split(prompts[index]).length, 2)
      eq(hydrateProvenance(item.provenance).cell_label, prompts[index])
      receiptFrom(item, ordinal++)
    }
  }
  const shown = gallery({ q: "dusk" }).items.map(image => [image.ordinal, image.provenance.cell_label])
  eq(shown.map(row => row[0]), [10, 8])
  for (const [, label] of shown) assert(label.startsWith("dusk 雪原の港") && label.endsWith("…") && utf8Size(label) <= 96, label)
})
test("An image with a long prompt opens with cut texts, and its settings and recipe keep the full prompt", () => {
  for (const line of ["雪原の港".repeat(3500), Array(9).fill("雪原の港\n".repeat(290)).join("x")]) {
    composition()
    const prompt = line.trim()
    assert(utf8Size(prompt) > 30 * 1024)
    const hash = receiptFrom(ok("generate", { prompt }).backend_task.items[0], 7)
    wb("open", { value: { target: "image", path: hash } })
    const image = fixture.state.image
    assert(utf8Size(JSON.stringify(image)) <= 48 * 1024)
    assert(image.prompt.endsWith("…") && image.prompt.startsWith("雪原の港"))
    assert(image.frozen.every(row => utf8Size(row.text) <= 512))
    wb("use_settings", { image: hash })
    eq(fixture.state.workbench.run_positive, prompt)
    eq(fixture.collections.workbench.stage.value.run_positive, prompt)
    wb("save_as_recipe", { image: hash, value: "Long" })
    const recipe = Object.values(fixture.collections.recipes).find(doc => doc.value?.name === "Long").value
    assert(recipe.prefix.positive.includes(prompt))
    wb("open", { value: { target: "recipe", path: recipe.id } })
    assert(fixture.state.detail.order.some(row => row.positive === recipe.prefix.positive))
  }
})

test("Nested parts indent below their parent part in Build and rows", () => {
  reset()
  ok("save", { target: "slot", path: "light", slot: { label: "Light", default: ["soft"], items: [{ id: "soft", label: "Soft", positive: "soft light" }] } })
  ok("save", { target: "block", block: { id: "inner", name: "Inner", positive: "inner words", slots: [{ slot_id: "light" }] } })
  ok("save", { target: "block", block: { id: "outer", name: "Outer", overlayable: true, sequence: [{ kind: "inline", positive: "outer words" }, { kind: "block", block_id: "inner" }] } })
  ok("save", { target: "recipe", recipe: { id: "r", name: "R", model: "image-a", sequence: [{ kind: "overlays" }, { kind: "run_prompt" }] } })
  wb("switch", { value: "r" })
  wb("add_part", { value: "outer" })
  const depth = label => fixture.state.workbench.build.find(row => row.label === label).depth
  eq([depth("Part · Outer"), depth("Part · Inner"), depth("Light · Soft")], [0, 1, 2])
})
test("Order refuses pinned slots, keeps None labels, moves recipe adapters and prunes part defaults", () => {
  composition()
  fixture.collections.recipes.portraits.value.slots[1].none_label = "Not added"
  const before = clone(fixture.collections.recipes.portraits.value)
  fixture.collections.recipes.portraits.value.slots[0].pinned = true
  bad("workbench", { op: "order", target: "recipe", id: "portraits", path: "slot:scene", field: "up" }, /pinned slot. Replace it with a part/, "ui")
  eq(fixture.collections.recipes.portraits.value.slots[0].pinned, true)
  fixture.collections.recipes.portraits.value = before
  wb("attach_adapter", { target: "recipe", id: "portraits", value: "raw.safetensors" })
  wb("order", { target: "recipe", id: "portraits", path: "slot:scene", field: "up" })
  let recipe = fixture.collections.recipes.portraits.value
  eq(recipe.sequence.find(node => node.slot_id === "scene").none_label, "Not added")
  wb("order", { target: "recipe", id: "portraits", path: "text:prefix", field: "remove" })
  recipe = fixture.collections.recipes.portraits.value
  eq(recipe.sequence.find(node => node.kind === "inline").adapters.map(bind => bind.file), ["raw.safetensors"])
  wb("order", { target: "recipe", id: "portraits", path: "text:suffix", field: "remove" })
  eq(fixture.collections.recipes.portraits.value.sequence.find(node => node.kind === "inline"),
    { kind: "inline", id: "suffix", positive: "", adapters: [{ file: "raw.safetensors", scale: null, use_sets: null }] })
  // A part that loses a slot drops the defaults inside it.
  ok("save", { target: "block", block: { id: "look", name: "Look", positive: "a", slots: [{ slot_id: "scene" }], defaults: { scene: ["market"] } } })
  wb("part_slots", { id: "look", field: "remove", path: "scene" })
  eq(fixture.collections.blocks.look.value.defaults, {})
})

test("Detail edits of a file without a profile keep its model, and Open in Create adds a part once", () => {
  reset()
  fixture.catalog.models[1].image_capabilities.supports_loras = true
  fixture.catalog.loras = [
    { model: "image-a", name: "shared.safetensors", sha256: "sha-a" },
    { model: "image-b", name: "shared.safetensors", sha256: "sha-b" },
  ]
  wb("open", { value: { route: "adapter:image-b:shared.safetensors" } })
  wb("edit_field", { target: "adapter", id: fixture.state.detail.path, field: "recommended_scale", value: 0.5 })
  wb("new_group", { target: "adapter", id: "shared.safetensors@image-a", value: "Look" })
  const profiles = Object.values(fixture.collections.adapters).map(doc => [doc.value.file, doc.value.model, doc.value.recommended_scale, doc.value.prompt_sets.length])
  eq(profiles.sort(), [["shared.safetensors", "image-a", null, 1], ["shared.safetensors", "image-b", 0.5, 0]])
  ok("save", { target: "block", block: { id: "rain", name: "Rain", overlayable: true, positive: "rain" } })
  wb("add_part", { value: "rain" })
  wb("add_part", { value: "rain" })
  eq(fixture.collections.workbench.stage.value.overlays, ["rain"])
})

test("A region keeps the recipe words it took in for Frozen settings and Save as recipe", () => {
  composition()
  ok("save", { target: "block", block: { id: "pair", name: "Pair", overlayable: true, positive: "two figures",
    layout: { regions: [{ id: "left", label: "Left", rect: [0, 0, 0.5, 1], bind: "recipe" }] } } })
  wb("switch", { value: "portraits" })
  wb("add_part", { value: "pair" })
  const hash = receiptFrom(ok("generate", { base: "workbench" }).backend_task.items[0], 9)
  wb("open", { value: { target: "image", path: hash } })
  const rows = fixture.state.image.frozen
  assert(rows.some(row => row.label === "Recipe" && row.text === "photo" && row.state === ""), JSON.stringify(rows))
  assert(rows.every(row => row.state === ""), JSON.stringify(rows))
  wb("save_as_recipe", { image: hash, value: "Pairless" })
  const saved = Object.values(fixture.collections.recipes).find(doc => doc.value?.name === "Pairless").value
  assert(saved.prefix.positive.startsWith("photo, silver hair") && !saved.prefix.positive.includes("two figures"), saved.prefix.positive)
})
test("studio.save rejects unknown fields with the allowed list and reads back a saved sequence", () => {
  composition()
  for (const [target, path, value, allowed] of [
    ["recipe", "Portraits", { name: "Portraits", description: "x" }, "Allowed: id, name, model, sequence,"],
    ["block", "Sky", { name: "Sky", prompt: "x" }, "Allowed: id, name, overlayable,"],
    ["slot", "Scene", { label: "Scene", words: "x" }, "Allowed: id, label, shared,"],
    ["item", "Scene / Café", { prompt: "x" }, "Allowed: id, label, positive,"],
    ["adapter", "mix", { file: "mix.safetensors", weight: 1 }, "Allowed: id, file, label,"],
    ["subject", "Mira", { name: "Mira", description: "x" }, "Allowed: id, name, series, aliases"],
  ]) {
    const before = fixture.countBatches
    const result = call("save", { target, path, [target]: value })
    assert(result.is_error && result.content.includes(`Unknown ${target} field(s): `) && result.content.includes(allowed), result.content)
    eq(fixture.countBatches, before)
  }
  bad("save", { target: "recipe", recipe: "Night" }, /recipe must be an object/)
  bad("save", { target: "recipe", recipe: { name: "Night", sequence: [{ kind: "inline", prompt: "x" }] } },
    /Unknown inline sequence entry field\(s\): prompt\. Allowed: .*positive/)
  bad("save", { target: "block", block: { name: "Sky", sequence: [{ kind: "slot", slot: "scene" }] } },
    /Unknown slot sequence entry field\(s\): slot\. Allowed: .*slot_id/)
  eq(fixture.collections.recipes.night, undefined)
  for (const [target, path, value, pattern] of [
    ["slot", "Scene", { items: [{ label: "Dawn", prompt: "x" }] }, /Unknown item field\(s\): prompt\. Allowed: .*positive/],
    ["recipe", "Portraits", { prefix: { prompt: "x" } }, /Unknown prefix field\(s\): prompt\. Allowed: positive, negative, loras/],
    ["recipe", "Portraits", { slots: [{ slot_id: "scene", defaults: ["cafe"] }] }, /Unknown slot mount field\(s\): defaults\. Allowed: .*default,/],
    ["item", "Character / Mira", { slots: [{ label: "Mood", words: "x" }] }, /Unknown inline slot field\(s\): words\. Allowed: .*items/],
    ["adapter", "mix", { file: "mix.safetensors", prompt_sets: [{ id: "base", words: "x" }] }, /Unknown word group field\(s\): words\. Allowed: id, label, positive, negative/],
    ["item", "Scene / Café", { loras: [{ file: "mix.safetensors", weight: 1 }] }, /Unknown adapter binding field\(s\): weight\. Allowed: file, scale/],
  ]) {
    const before = fixture.countBatches
    bad("save", { target, path, [target]: value }, pattern)
    eq(fixture.countBatches, before)
  }
  ok("save", { target: "block", block: { id: "sky", name: "Sky", positive: "blue sky" } })
  ok("save", { target: "recipe", recipe: { name: "Night", model: "image-a", sequence: [
    { kind: "inline", positive: "night city\nsecond line" }, { kind: "block", block_id: "sky" },
    { kind: "slot", slot_id: "scene", default: ["market"] }, { kind: "run_prompt" },
  ] } })
  eq(fixture.collections.recipes.night.value.sequence.map(node => node.kind), ["inline", "block", "slot", "run_prompt"])
  eq(ok("read", { section: "recipes", path: "Night" }).content.split("\n"), [
    "Night (night) · image-a", "  Text: night city", "  Part · Sky", "  Slot · Scene: Night market", "  This run",
  ])
  const plan = ok("plan", { recipe: "Night", prompt: "rain" }).content
  assert(plan.includes("night city") && plan.includes("blue sky") && plan.includes("night market"), plan)
  // Adding a sequence to an older recipe or part clears the fields the sequence replaces.
  ok("save", { target: "recipe", path: "Portraits", recipe: { sequence: [
    { kind: "inline", positive: "photo" }, { kind: "slot", slot_id: "scene" }, { kind: "run_prompt" },
  ] } })
  const portraits = fixture.collections.recipes.portraits.value
  eq([portraits.prefix, portraits.slots, portraits.suffix_positive], [{}, [], ""])
  eq(ok("read", { section: "recipes", path: "Portraits" }).content.split("\n"), [
    "Portraits (portraits) · image-a", "  Text: photo", "  Slot · Scene: Café", "  This run",
  ])
  bad("save", { target: "recipe", path: "Portraits", recipe: { slots: [{ slot_id: "character" }] } },
    /Recipes with sequence cannot set prefix, slots or suffix_positive\. Edit sequence entries instead/)
  bad("save", { target: "recipe", path: "Portraits", recipe: { prefix: { positive: "film" } } }, /Recipes with sequence cannot set/)
  ok("save", { target: "block", path: "Sky", block: { slots: [], sequence: [{ kind: "inline", positive: "dusk sky" }, { kind: "slot", slot_id: "scene" }] } })
  eq(fixture.collections.blocks.sky.value.positive, "")
  eq(ok("read", { section: "blocks", path: "Sky" }).content.split("\n"), ["Sky (sky)", "  Text: dusk sky", "  Slot · Scene: Café"])
  bad("save", { target: "block", path: "Sky", block: { positive: "blue" } }, /Parts with sequence cannot set positive, negative or slots/)
})
test("studio.save stores the model id a recipe names by id or display name and rejects unknown models", () => {
  reset()
  fixture.catalog.models[0].display_name = "Anima Turbo"
  fixture.catalog.models[1].name = "Fixed Eight"
  const catalogCalls = () => fixture.calls.filter(frame => frame.method === "vf.image.catalog").length
  for (const [model, expected] of [
    ["image-a", "image-a"], ["Anima Turbo", "image-a"], ["  anima TURBO ", "image-a"], ["fixed eight", "image-b"],
    ["IMAGE-B", "image-b"], [null, null], ["", null], ["   ", null],
  ]) {
    ok("save", { target: "recipe", path: "picked", recipe: { name: "Picked", model } })
    eq(fixture.collections.recipes.picked.value.model, expected)
  }
  for (const [model, pattern] of [
    ["Anima", /Unknown model "Anima"\. Available: image-a, image-b/],
    ["upscale-a", /Unknown model "upscale-a"\. Available: image-a, image-b/],
  ]) {
    const before = fixture.countBatches
    bad("save", { target: "recipe", path: "picked", recipe: { model } }, pattern)
    eq(fixture.countBatches, before)
  }
  fixture.catalog.models[1].display_name = "Anima Turbo"
  bad("save", { target: "recipe", path: "picked", recipe: { model: "anima turbo" } }, /Ambiguous model "anima turbo"\. Available: image-a, image-b/)
  // Only a named model costs a catalog read during the save.
  const catalogReads = recipe => {
    const before = catalogCalls()
    ok("save", { target: "recipe", path: "picked", recipe })
    return catalogCalls() - before
  }
  const base = catalogReads({ suffix_positive: "late" })
  eq([catalogReads({ model: null }), catalogReads({ model: "" }), catalogReads({ model: "image-a" })], [base, base, base + 1])
  // Without a catalog the model id is stored as given.
  fixture.catalogError = true
  ok("save", { target: "recipe", path: "picked", recipe: { model: " Offline Model " } })
  eq(fixture.collections.recipes.picked.value.model, "Offline Model")
  fixture.catalogError = false
  fixture.catalog.models = fixture.catalog.models.filter(model => model.kind === "upscale")
  ok("save", { target: "recipe", path: "picked", recipe: { model: "image-z" } })
  eq(fixture.collections.recipes.picked.value.model, "image-z")
})
test("studio.query resident inverted index pages 2000 parts, intersects tokens, invalidates on conflicts/restarts and pages gallery", () => {
  reset()
  fixture.pagedDocs = true
  const kinds = ["scene", "camera", "effect", "model_default", "fragment"]
  for (let i = 0; i < 100; i++) put("subjects", `subj-${String(i).padStart(3, "0")}`, { schema: 1, id: `subj-${String(i).padStart(3, "0")}`, name: `Hero ${i}`, series: `Series ${i % 10}` })
  for (let i = 0; i < 300; i++) put("recipes", `rec-${String(i).padStart(3, "0")}`, { schema: 1, id: `rec-${String(i).padStart(3, "0")}`, name: `Recipe ${i}`, model: "image-a", slots: [], defaults: {}, params: {} })
  for (let i = 0; i < 2000; i++) {
    const id = `part-${String(i).padStart(4, "0")}`, kind = kinds[i % 5]
    const name = i === 10 || i === 11 ? "Tie Name" : `Part ${String(i).padStart(4, "0")}`
    const positive = i === 12 ? `${"a".repeat(119)}🌈emoji_tail` : `tok_${i} padding_${"x".repeat(40)}`
    put("blocks", id, { schema: 1, id, name, kind, overlayable: kind === "scene" || kind === "camera" || kind === "effect", positive, negative: "", slots: [], defaults: {}, subject_ids: i === 15 ? ["subj-007"] : [], model_families: kind === "model_default" ? ["full"] : [] })
  }
  const bigItems = Array.from({ length: 300 }, (_, i) => ({ id: `it-${String(i).padStart(3, "0")}`, label: `Item ${String(i).padStart(3, "0")}`, positive: `item_${i}`, blocks: i === 0 ? ["part-0004"] : [] }))
  put("slots", "big-slot", { schema: 1, id: "big-slot", label: "Big Slot", shared: true, selection: "single", allow_none: false, default: ["it-000"], items: bigItems })
  for (let i = 0; i < 150; i++) {
    const file = `lora-${String(i).padStart(3, "0")}.safetensors`
    if (i < 120) fixture.catalog.loras.push({ model: "image-a", name: file, sha256: `sha-${i}`, trigger_words: [`trig_${i}`] })
    if (i >= 30) put("adapters", `ad-${String(i).padStart(3, "0")}`, { schema: 1, id: `ad-${String(i).padStart(3, "0")}`, file, label: i < 40 ? "" : `Adapter ${i}`, model: "image-a", default_scale: 0.8, prompt_sets: i < 40 ? [] : [{ id: "main", label: "Main", positive: `trig_${i}`, negative: "" }], default_sets: i < 40 ? [] : ["main"] })
  }
  const listCallsBefore = fixture.calls.filter(c => c.method === "docs.list").length
  const seen = new Set(), pinned = ["part-0000", "part-1999"]
  let cursor = null, pages = 0, firstPage = null
  for (;;) {
    const res = ok("query", { op: "collection", category: "parts", limit: 50, selected: pinned, ...(cursor ? { cursor } : {}) })
    const parsedContent = JSON.parse(res.content)
    eq(parsedContent.total, res.total)
    if (!pages) {
      firstPage = res
      eq(res.total, 2000)
      eq(res.pinned_selected.map(r => r.id), pinned)
      eq(res.groups.reduce((sum, group) => sum + group.count, 0), 2000)
      for (const r of res.pinned_selected) seen.add(r.id)
    } else eq(res.pinned_selected.length, 0)
    for (const r of res.items) { assert(!seen.has(r.id), `dup ${r.id}`); seen.add(r.id) }
    pages++; if (!res.has_more) { eq(res.next_cursor, null); break }
    cursor = res.next_cursor
  }
  eq([seen.size, pages], [2000, 40])
  assert(fixture.calls.filter(c => c.method === "docs.list").length - listCallsBefore > 6, "cold load must page docs.list")
  // Changing selected invalidates cursor, while a plain workbench prompt edit does not.
  bad("query", { op: "collection", category: "parts", limit: 50, selected: ["part-0001"], cursor: firstPage.next_cursor }, /cursor expired|does not match/i)
  wb("prompt", { value: "draft only" })
  eq(ok("query", { op: "collection", category: "parts", limit: 50, selected: pinned, cursor: firstPage.next_cursor }).items.length, 50)
  // Inverted index tokens lookup, full positive (>120 chars) search, same-name cross-page cursor and emoji preview safe truncation.
  const tie = ok("query", { op: "collection", category: "parts", query: "Tie Name" })
  eq(tie.items.map(r => r.id), ["part-0010", "part-0011"])
  const tieP1 = ok("query", { op: "collection", category: "parts", query: "Tie Name", limit: 1 })
  eq([tieP1.items.map(r => r.id), tieP1.has_more], [["part-0010"], true])
  const tieP2 = ok("query", { op: "collection", category: "parts", query: "Tie Name", limit: 1, cursor: tieP1.next_cursor })
  eq([tieP2.items.map(r => r.id), tieP2.has_more], [["part-0011"], false])
  const emojiHit = ok("query", { op: "collection", category: "parts", query: "part-0012" }).items[0]
  assert(!/[\ud800-\udfff]$/.test(emojiHit.preview.replace(/…$/, "")), `split surrogate: ${emojiHit.preview}`)
  eq(ok("query", { op: "collection", category: "parts", query: "emoji_tail" }).items.map(r => r.id), ["part-0012"])
  eq(ok("query", { op: "collection", category: "parts", query: "Hero 7" }).items.map(r => r.id), ["part-0015"])
  // Only the index knows words past the preview.
  const savedTok = STUDIO_INDEX.tokens.get("emoji_tail")
  STUDIO_INDEX.tokens.delete("emoji_tail")
  eq(ok("query", { op: "collection", category: "parts", query: "emoji_tail" }).total, 0)
  STUDIO_INDEX.tokens.set("emoji_tail", savedTok)
  // Picker, scale counts, unregistered adapter detail and workbench adapter_overrides cursor invalidation.
  const addable = ok("query", { op: "picker", scope: "add_part", model: "image-a", limit: 10 })
  eq(addable.total, 1200)
  assert(addable.items.every(r => r.kind !== "fragment" && r.kind !== "model_default"))
  let slotCount = 0, sc = null
  do { const r = ok("query", { op: "picker", scope: "slot", slot_id: "big-slot", limit: 100, ...(sc ? { cursor: sc } : {}) }); slotCount += r.items.length; sc = r.next_cursor } while (sc)
  eq(slotCount, 300)
  eq(ok("query", { op: "collection", category: "recipes", limit: 5 }).total, 300)
  eq(ok("query", { op: "collection", category: "subjects", limit: 5 }).total, 100)
  eq(ok("query", { op: "collection", category: "adapters", filter: { file_missing: true }, limit: 50 }).total, 30)
  eq(ok("query", { op: "collection", category: "adapters", filter: { unregistered: true }, limit: 50 }).total, 32)
  const unregDetail = ok("query", { op: "detail", category: "adapters", id: "lora-000.safetensors" })
  eq(unregDetail.asset.file, "lora-000.safetensors")
  const adUses1 = ok("query", { op: "collection", category: "adapters", sort: "uses", limit: 5 })
  wb("set_adapter", { file: "lora-000.safetensors", value: { scale: 0.5 } })
  bad("query", { op: "collection", category: "adapters", sort: "uses", limit: 5, cursor: adUses1.next_cursor }, /cursor expired/i)
  // Incremental index update on commit, real CAS conflict invalidation and restart invalidation.
  ok("save", { target: "block", path: "part-2000", block: { name: "Part 2000", kind: "scene", positive: "fresh" } })
  const listCallsAfterSave = fixture.calls.filter(c => c.method === "docs.list").length
  const afterSavePage = ok("query", { op: "collection", category: "parts", limit: 5 })
  eq(afterSavePage.total, 2001)
  eq(fixture.calls.filter(c => c.method === "docs.list").length, listCallsAfterSave)
  bad("query", { op: "collection", category: "parts", cursor: firstPage.next_cursor }, /cursor expired/i)
  // Real CAS conflict on docs.batch invalidates index and picks up concurrent edits on retry.
  fixture.conflictsRemaining = 1
  fixture.collections.blocks["part-0001"].value.positive = "concurrent_token_xyz"
  fixture.collections.blocks["part-0001"].rev++
  ok("save", { target: "block", path: "part-2001", block: { name: "Part 2001", kind: "scene", positive: "after_cas" } })
  const afterCas = ok("query", { op: "collection", category: "parts", query: "concurrent_token_xyz" })
  eq(afterCas.items.map(r => r.id), ["part-0001"])
  bad("query", { op: "collection", category: "parts", limit: 5, cursor: afterSavePage.next_cursor }, /cursor expired/i)
  const det = ok("query", { op: "detail", category: "parts", id: "part-0004" })
  assert(det.used_by.some(u => (u.label ?? "").includes("Big Slot")), JSON.stringify(det.used_by))
  // Gallery query with global task receipt (task_id + include_global + before_task_id), 2 MiB mid-receipt split and 1024+ sparse scan.
  fixture.receiptSplitAt = 2
  fixture.media = [
    { task_id: "task-02", created_ms: 1700000000000, attachments: [
      { blob_hash: "b1", mime: "image/png", pinned: true, meta: { ordinal: 1, result: { effective: { model: "image-a", prompt: "neon rain" } }, provenance: { recipe_id: "rec-000", recipe_name: "Recipe 0" } } },
      { blob_hash: "b2", mime: "image/png", pinned: false, meta: { ordinal: 2, result: { effective: { model: "image-a", prompt: "neon sun" } }, provenance: { recipe_id: "rec-000", recipe_name: "Recipe 0" } } },
      { blob_hash: "b3", mime: "image/png", pinned: false, meta: { ordinal: 3, result: { effective: { model: "image-a", prompt: "neon fog" } }, provenance: { recipe_id: "rec-000", recipe_name: "Recipe 0" } } },
    ] },
    { call_node_id: 10, created_ms: 1699900000000, session_uid: "s1", attachments: [
      { blob_hash: "b4", mime: "image/png", pinned: true, meta: { ordinal: 4, result: { effective: { model: "image-a", prompt: "neon chat" } }, provenance: { recipe_id: "rec-000", recipe_name: "Recipe 0" } } },
    ] },
  ]
  const gAll = []
  let gc = null
  do {
    const gp = ok("query", { op: "gallery", query: "neon", limit: 1, ...(gc ? { cursor: gc } : {}) })
    eq(gp.has_more, Boolean(gp.next_cursor))
    gAll.push(...gp.items.map(i => `${i.source}:${i.hash}`))
    if (!gc) bad("query", { op: "gallery", query: "other", limit: 1, cursor: gp.next_cursor }, /cursor expired|does not match/i)
    gc = gp.next_cursor
  } while (gc)
  eq(gAll, ["studio:b1", "studio:b2", "studio:b3", "chat:b4"])
  eq(ok("query", { op: "gallery", source: "studio" }).items.map(i => i.hash), ["b1", "b2", "b3"])
  eq(ok("query", { op: "gallery", source: "chat", kept: true }).items.map(i => i.hash), ["b4"])
  // Verify chat tool receipts.list / lookup never pass include_global: true.
  const chatCallsBefore = fixture.calls.length
  ok("read", { section: "images" }, "agent", "s1")
  const chatListCall = fixture.calls.slice(chatCallsBefore).find(c => c.method === "receipts.list")
  eq([chatListCall.params.session_uid, Boolean(chatListCall.params.include_global)], ["s1", false])
  // gallery_dismiss accepts both positive integer call_node_id and string task_id (rejecting '|' or >64 chars).
  wb("gallery_dismiss", { value: 42 })
  wb("gallery_dismiss", { value: "task-failed-01" })
  eq(fixture.state.dismissed.keys, "|42|task-failed-01|")
  bad("workbench", { op: "gallery_dismiss", value: "bad|id" }, /Receipt id/i, "ui")
  bad("workbench", { op: "gallery_dismiss", value: "x".repeat(65) }, /Receipt id/i, "ui")
  fixture.receiptSplitAt = null
  // Sparse gallery: 1030 non-matching receipts before 1 matching receipt.
  fixture.media = Array.from({ length: 1031 }, (_, i) => ({
    call_node_id: 2000 - i, created_ms: 1700000000000 - i * 1000, session_uid: null,
    attachments: [{ blob_hash: `sp-${i}`, mime: "image/png", pinned: false, meta: { ordinal: i + 1, result: { effective: { model: "image-a", prompt: i === 1030 ? "rare_needle" : "common" } }, provenance: { recipe_id: "rec-000", recipe_name: "Recipe 0" } } }],
  }))
  for (const query of ["rare_needle", "#1031", "#1,031"]) {
    const sp1 = ok("query", { op: "gallery", query, limit: 10 })
    eq([sp1.items.length, sp1.has_more, Boolean(sp1.next_cursor)], [0, true, true])
    const sp2 = ok("query", { op: "gallery", query, limit: 10, cursor: sp1.next_cursor })
    eq([sp2.items.map(i => i.key), sp2.has_more, sp2.next_cursor], [["#1031"], false, null])
  }
})

test("block kinds, Show in Create double-toggle, model_default switching and non-overlayable part rejection", () => {
  reset()
  ok("save", { target: "block", path: "md-a", block: { name: "Full Default", kind: "model_default", position: "first", positive: "masterpiece", model_families: ["full"] } })
  ok("save", { target: "block", path: "md-b", block: { name: "Fixed Default", kind: "model_default", position: "last", positive: "turbo_tail", model_families: ["fixed"] } })
  ok("save", { target: "block", path: "frag-1", block: { name: "Frag", kind: "fragment", positive: "silver hair" } })
  ok("save", { target: "block", path: "scene-1", block: { name: "Rain", kind: "effect", positive: "raindrops" } })
  bad("workbench", { op: "add_part", value: "frag-1" }, /cannot be added/i, "ui")
  bad("workbench", { op: "add_part", value: "md-a" }, /cannot be added/i, "ui")
  bad("workbench", { op: "set_part", path: "part:new", value: "frag-1" }, /cannot be added/i, "ui")
  bad("plan", { base: "defaults", overlays: ["md-a"] }, /cannot be added/i)
  // Show in Create double-toggle keeps kind and overlayable in sync.
  wb("edit_field", { target: "block", id: "scene-1", field: "show_in_create", value: false })
  eq([fixture.collections.blocks["scene-1"].value.kind, fixture.collections.blocks["scene-1"].value.overlayable], ["fragment", false])
  wb("edit_field", { target: "block", id: "scene-1", field: "show_in_create", value: true })
  eq([fixture.collections.blocks["scene-1"].value.kind, fixture.collections.blocks["scene-1"].value.overlayable], ["scene", true])
  // model_default applies by model family and switches cleanly.
  wb("prompt", { value: "portrait" })
  eq(fixture.state.workbench.positive, "masterpiece, portrait")
  wb("set_param", { field: "model", value: "image-b" })
  eq(fixture.state.workbench.positive, "portrait, turbo_tail")
})

test("slot item shared fragments, after_positive without blocks and studio.save validation", () => {
  reset()
  ok("save", { target: "block", path: "f1", block: { name: "F1", kind: "fragment", positive: "silver hair", negative: "bad hair" } })
  ok("save", { target: "slot", path: "looks", block: undefined, slot: { label: "Looks", shared: true, selection: "single", allow_none: false, default: ["a"], items: [
    { id: "a", label: "A", positive: "alice", blocks: ["f1", "f1"], after_positive: "tail_a" },
    { id: "b", label: "B", positive: "bob", after_positive: "tail_b_only" },
  ] } })
  bad("save", { target: "slot", path: "bad-slot", slot: { label: "Bad", shared: true, items: [{ id: "x", label: "X", blocks: ["missing-block"] }] } }, /missing part/i)
  bad("save", { target: "block", path: "bad-kind", block: { name: "Bad", kind: "bogus" } }, /Invalid part kind/i)
  ok("save", { target: "recipe", path: "r1", recipe: { name: "R1", model: "image-a", slots: [{ slot_id: "looks", mount_id: "looks" }] } })
  wb("switch", { value: "r1" })
  eq(fixture.state.workbench.positive, "alice, silver hair, tail_a")
  wb("set_pick", { path: "looks", value: ["b"] })
  eq(fixture.state.workbench.positive, "bob, tail_b_only")
})

test("cross-subject switch prevents same-id bleed, preserves shared includes and prunes exited source adapters", () => {
  reset()
  put("slots", "shared-outfits", { schema: 1, id: "shared-outfits", label: "Shared Outfits", shared: true, selection: "single", allow_none: false, default: ["hoodie"], items: [{ id: "hoodie", label: "Hoodie", positive: "oversized hoodie" }] })
  put("slots", "look-a", { schema: 1, id: "look-a", label: "Look", shared: true, include_slots: ["shared-outfits"], selection: "single", allow_none: false, default: ["casual"], items: [
    { id: "casual", label: "A Casual", positive: "alice casual", loras: [{ file: "mix.safetensors", scale: 0.7 }] },
    { id: "formal", label: "A Formal", positive: "alice formal" },
  ] })
  put("slots", "look-b", { schema: 1, id: "look-b", label: "Look", shared: true, include_slots: ["shared-outfits"], selection: "single", allow_none: false, default: ["default-b"], items: [
    { id: "default-b", label: "B Default", positive: "bob default" },
    { id: "formal", label: "B Formal", positive: "bob formal" },
  ] })
  put("recipes", "alice", { schema: 1, id: "alice", name: "Alice", model: "image-a", slots: [{ slot_id: "look-a", mount_id: "look" }], defaults: {}, params: {} })
  put("recipes", "bob", { schema: 1, id: "bob", name: "Bob", model: "image-a", slots: [{ slot_id: "look-b", mount_id: "look" }], defaults: {}, params: {} })
  wb("switch", { value: "alice" })
  // preview_look + 2-axis weights/words + source vs standalone LoRA pruning across switch & Untitled.
  const pv = ok("query", { op: "preview_look", path: "look", item_id: "formal" })
  assert(pv.removes.adapters.some(a => a.file === "mix.safetensors") && pv.brings.words.includes("alice formal"))
  wb("set_adapter", { file: "mix.safetensors", value: { scale: 0.45, weights: false } })
  assert(fixture.state.workbench.positive.includes("file triggers"))
  // Stateless plan or Compare sweep changing picks must NOT resurrect exited from_source LoRA override.
  const statelessSwap = ok("plan", { base: "workbench", picks: { look: "formal" } })
  assert(!statelessSwap.positive.includes("file triggers"), "exited from_source LoRA must not resurrect in stateless plan")
  wb("set_adapter", { file: "raw.safetensors", value: { scale: 0.6 } })
  // Switching to Untitled with no explicit picks must still prune exited source LoRA and keep standalone LoRA.
  wb("switch", { value: "-untitled" })
  assert(!fixture.collections.workbench.stage.value.adapter_overrides["mix.safetensors"], "source LoRA must prune on switch to Untitled")
  assert(fixture.collections.workbench.stage.value.adapter_overrides["raw.safetensors"]?.standalone, "standalone LoRA persists")
  // remove_adapter on absent file is a no-op (does not inject ghost tombstone).
  wb("remove_adapter", { file: "mix.safetensors" })
  assert(!fixture.collections.workbench.stage.value.adapter_overrides["mix.safetensors"])
  // Cross-subject switch: Alice's 'formal' must NOT bleed into Bob's exclusive 'formal'.
  wb("switch", { value: "alice" })
  wb("set_pick", { path: "look", value: ["formal"] })
  wb("switch", { value: "bob" })
  assert(fixture.state.workbench.positive.includes("bob default") && !fixture.state.workbench.positive.includes("bob formal"))
  assert(fixture.collections.workbench.stage.value.switch_notes.look)
  // Shared include_slots item carries over across subjects.
  wb("switch", { value: "alice" })
  wb("set_pick", { path: "look", value: ["shared-outfits:hoodie"] })
  wb("switch", { value: "bob" })
  assert(fixture.state.workbench.positive.includes("oversized hoodie"))
})

test("reset_stage, clear_draft and stage_undo enforce single-use and revision checks", () => {
  reset()
  put("slots", "s1", { schema: 1, id: "s1", label: "Look", shared: true, selection: "single", allow_none: false, default: ["a"], items: [{ id: "a", label: "A", positive: "pa" }, { id: "b", label: "B", positive: "pb" }] })
  put("recipes", "r1", { schema: 1, id: "r1", name: "R1", model: "image-a", slots: [{ slot_id: "s1", mount_id: "look" }], defaults: {}, params: {} })
  wb("switch", { value: "r1" })
  wb("prompt", { value: "KEEP_POS" })
  wb("negative", { value: "KEEP_NEG" })
  wb("set_pick", { path: "look", value: ["b"] })
  const rs = wb("reset_stage")
  const rsJson = JSON.parse(rs.content)
  eq(Object.keys(rsJson.undo).sort(), ["args", "label", "tool"])
  eq([fixture.state.workbench.run_positive, fixture.state.workbench.run_negative], ["KEEP_POS", "KEEP_NEG"])
  assert(fixture.state.workbench.positive.includes("pa"))
  ok("workbench", rsJson.undo.args, "ui")
  assert(fixture.state.workbench.positive.includes("pb"))
  bad("workbench", rsJson.undo.args, /already used/i, "ui")
  // Post-edit rev mismatch rejects stale stage_undo token.
  const cd = wb("clear_draft")
  eq([fixture.state.workbench.run_positive, fixture.state.workbench.run_negative], ["", ""])
  wb("prompt", { value: "INTERVENING_EDIT" })
  bad("workbench", JSON.parse(cd.content).undo.args, /Stage changed since then/i, "ui")
})

test("Create state stays below 24 KiB with a large library and a long run", () => {
  reset()
  for (let index = 0; index < 2000; index++) {
    const id = `scene-${index}`
    put("blocks", id, { schema: 1, id, name: `Scene ${index}`, kind: "scene", overlayable: true, positive: `Place ${index}` })
  }
  for (let index = 0; index < 300; index++) {
    const id = `recipe-${index}`
    put("recipes", id, { schema: 1, id, name: `Recipe ${index}`, model: "image-a", prefix: { positive: `Portrait ${index}` } })
  }
  for (let index = 0; index < 150; index++) fixture.catalog.loras.push({ name: `style-${index}.safetensors`, model: "image-a" })
  wb("switch", { value: "recipe-299" })
  assert(utf8Size(JSON.stringify(fixture.state.workbench)) < 24 * 1024)
  const parts = ok("query", { op: "picker", scope: "add_part", limit: 50 })
  eq(parts.total, 2000)
  assert(parts.next_cursor)
  const prompt = "雪原の港".repeat(10 * 1024)
  wb("prompt", { value: prompt })
  const { run_positive, run_negative, ...metadata } = fixture.state.workbench
  eq(run_positive, prompt)
  eq(run_negative, "")
  assert(utf8Size(JSON.stringify(metadata)) < 24 * 1024)
})

test("Draft of a recipe keeps its stored profile and blocks missing weights", () => {
  composition()
  const generate = () => ok("generate", { base: "workbench" }, "ui").backend_task.items[0]
  wb("switch", { value: "portraits" })
  wb("tier", { value: "draft" })
  eq([fixture.state.workbench.tier, fixture.state.workbench.ready], [null, true])
  eq(generate().provenance.derivation, "single")
  ok("save", { target: "recipe", path: "portraits", recipe: { draft: { steps: 6, adapter_id: "missing.safetensors" } } })
  eq([fixture.state.workbench.tier, fixture.state.workbench.ready], ["draft", false])
  bad("generate", { base: "workbench" }, /needs 'missing.safetensors' adapter/, "ui")
  ok("save", { target: "recipe", path: "portraits", recipe: { draft: { steps: 8, cfg: 1, adapter_id: "mix.safetensors", adapter_scale: 0.8 } } })
  eq(fixture.state.workbench.ready, true)
  const draft = generate()
  eq([draft.request.steps, draft.request.cfg, draft.provenance.derivation, draft.provenance.draft], [8, 1, "draft", true])
  eq(draft.request.loras.find(lora => lora.path === "mix.safetensors").scale, 0.8)
  receiptFrom(draft, 1)
  const refined = ok("generate", { modify_of: "#1", params: { refine: true } }, "ui").backend_task.items[0]
  eq(refined.request.seed, draft.request.seed)
  eq(refined.request.steps, draft.provenance.standard_request.steps)
  eq(refined.request.loras, draft.provenance.standard_request.loras)
  wb("compare_row", { value: "steps" })
  wb("vary_values", { value: "10, 12" })
  const cells = ok("generate", { base: "workbench" }, "ui").backend_task.items
  eq(cells.map(item => [item.request.steps, hydrateProvenance(clone(item.provenance)).standard_request.steps]), [[10, 10], [12, 12]])
  wb("mode", { value: "single" })
  wb("tier", { value: "standard" })
  eq(generate().provenance.derivation, "single")
})

const PRECISION = { default: "auto", modes: [
  { name: "exact", steps: 50, sampler: "flow_euler", preview: false },
  { name: "auto", steps: 50, sampler: "flow_euler", preview: false },
  { name: "fast", steps: 30, sampler: "unipc", preview: false },
  { name: "veryfast", steps: 15, sampler: "unipc", preview: false },
] }
// Recipe `sea` uses a model with precision modes, `plain` one without them, and `sketch` stores a draft profile.
function precisionStudio() {
  reset()
  const caps = { steps: { default: 50, min: 50, max: 50, fixed: 50 }, cfg: { default: 3, min: 3, max: 3 },
    samplers: ["flow_euler"], supports_negative_prompt: true, supports_loras: false, weights_digest: "weights-1" }
  fixture.catalog.models.push(
    { id: "moss", kind: "image", image_capabilities: { ...caps, precision: clone(PRECISION) } },
    { id: "krea", kind: "image", image_capabilities: { ...caps, precision: null } },
    { id: "upscale-2x", name: "x2", kind: "upscale", image_capabilities: { native_scale: 2 } },
  )
  for (const [id, model] of [["sea", "moss"], ["plain", "krea"]]) put("recipes", id, {
    schema: 1, id, name: id, model, prefix: { positive: "a stormy sea" }, slots: [], defaults: {}, params: {},
  })
  put("recipes", "sketch", { ...fixture.collections.recipes.sea.value, id: "sketch", name: "sketch", model: "image-a", draft: { steps: 8, cfg: 1 } })
  wb("switch", { value: "sea" })
}
function draftStudio() {
  precisionStudio()
  wb("switch", { value: "sketch" })
  wb("set_param", { field: "steps", value: 30 })
  wb("tier", { value: "draft" })
}
const stageRun = () => ok("generate", { base: "workbench" }, "ui").backend_task.items
const derive = args => ok("generate", args).backend_task.items
const savedOf = item => hydrateProvenance(clone(item.provenance))
const overrides = () => fixture.collections.workbench.stage.value.param_overrides
// The receipt reports the settings that ran, as the service does.
function precisionReceipt(item, ordinal) {
  const { width, height, prompt_tokens, ...sampling } = mock("vf.image.plan", { request: item.request }).effective
  return receiptFrom(item, ordinal, { effective: { ...sampling, prompt: item.request.prompt, width, height } })
}
function samplingOf({ request }) { return [request.precision, request.steps, request.sampler] }

test("Precision offers the modes the service lists and follows their steps", () => {
  precisionStudio()
  const page = () => fixture.state.workbench
  eq(page().controls.precision_options, [{ value: "exact", label: "Exact" }, { value: "auto", label: "Auto" },
    { value: "fast", label: "Fast" }, { value: "veryfast", label: "Veryfast" }])
  eq([page().controls.precision, page().fixed_message, page().controls.has_steps, page().controls.has_sampler], ["auto", "Auto · 50 steps", false, false])
  eq(page().fixed_note, null)
  wb("set_param", { field: "precision", value: "fast" })
  eq([page().controls.precision, page().fixed_message, page().footer_steps, page().ready, page().modified], ["fast", "Fast · 30 steps", 30, true, true])
  eq(samplingOf(stageRun()[0]), ["fast", undefined, undefined])
  wb("set_param", { field: "precision", value: "veryfast" })
  eq([page().controls.precision, page().fixed_message, page().footer_steps], ["veryfast", "Veryfast · 15 steps", 15])
  fixture.catalog.models.find(model => model.id === "moss").image_capabilities.precision.modes[3].steps = 12
  wb("refresh")
  eq([page().footer_steps, page().ready], [12, true])
  wb("set_param", { field: "precision", value: "auto" })
  eq([page().modified, overrides()], [false, {}])
  eq("precision" in stageRun()[0].request, false)
  put("recipes", "sea", { ...fixture.collections.recipes.sea.value, params: { precision: "fast" } }, 2)
  wb("refresh")
  eq([page().controls.precision, page().modified], ["fast", false])
  wb("set_param", { field: "precision", value: "auto" })
  eq([page().fixed_message, samplingOf(stageRun()[0])], ["Auto · 50 steps", ["auto", undefined, undefined]])
  wb("set_param", { field: "precision", value: "fast" })
  eq([page().modified, samplingOf(stageRun()[0])], [false, ["fast", undefined, undefined]])
})
test("A skipped upscale stays skipped when Draft shows it as skipped", () => {
  draftStudio()
  const skipped = () => [fixture.collections.workbench.stage.value.skip_upscale_once, fixture.state.workbench.skip_upscale_once]
  wb("tier", { value: "standard" })
  wb("skip_upscale_once", { value: true })
  wb("tier", { value: "draft" })
  wb("skip_upscale_once", { value: false })
  eq(skipped(), [true, true])
  wb("tier", { value: "standard" })
  eq(skipped(), [true, true])
  wb("skip_upscale_once", { value: false })
  eq(skipped(), [false, false])
})
test("A model without precision modes hides Precision and never gets a precision", () => {
  const absent = item => eq("precision" in item.request, false)
  const hidden = () => {
    const { ready, controls, fixed_message, fixed_note } = fixture.state.workbench
    eq([ready, controls.precision_options, controls.precision ?? null, fixed_message], [true, [], null, "Fixed at 50 steps"])
    eq(fixed_note, fixed_message)
  }
  precisionStudio()
  wb("set_param", { field: "precision", value: "fast" })
  wb("set_param", { field: "model", value: "krea" })
  hidden()
  absent(stageRun()[0])
  wb("reset_param", { field: "model" })
  wb("set_param", { field: "precision", value: "fast" })
  wb("switch", { value: "plain" })
  hidden()
  absent(stageRun()[0])
  absent(derive({ recipe: "plain", params: { precision: "fast" } })[0])
  put("recipes", "sea", { ...fixture.collections.recipes.sea.value, params: { precision: "fast" } }, 2)
  wb("switch", { value: "sea" })
  wb("set_param", { field: "model", value: "krea" })
  hidden()
  absent(stageRun()[0])
  precisionStudio()
  wb("set_param", { field: "precision", value: "fast" })
  wb("compare_row", { value: "model" })
  wb("vary_values", { value: ["moss", "krea"] })
  eq(fixture.state.workbench.ready, true)
  const cells = stageRun()
  eq(cells.map(item => item.request.precision ?? null), ["fast", null])
  absent(cells[1])
  precisionReceipt(cells[0], 1)
  absent(derive({ modify_of: "#1", params: { model: "krea" } })[0])
  eq(derive({ modify_of: "#1", vary: { target: "model", values: ["moss", "krea"] } }).map(item => "precision" in item.request), [true, false])
})
test("Four drafts store their own standard request and leave the stage unchanged", () => {
  draftStudio()
  wb("set_param", { field: "upscale", value: "upscale-2x" })
  wb("set_param", { field: "count", value: 4 })
  const before = clone(overrides())
  eq([fixture.state.workbench.tier, fixture.state.workbench.skip_upscale_once], ["draft", true])
  const items = stageRun()
  eq(new Set(items.map(item => item.request.seed)).size, 4)
  for (const item of items) {
    const { draft, standard_request, retry_upscale, derivation } = savedOf(item)
    eq([item.request.steps, item.request.cfg, item.request.post_processors], [8, 1, undefined])
    eq([draft, derivation, retry_upscale ?? null, item.display.draft], [true, "draft", null, true])
    eq([standard_request.seed, standard_request.steps], [item.request.seed, 30])
    eq(standard_request.post_processors, [{ type: "upscale", weights: "upscale-2x" }])
  }
  eq(overrides(), before)
  wb("compare_row", { value: "model" })
  wb("vary_values", { value: ["image-a", "moss"] })
  eq([fixture.state.workbench.tier, fixture.state.workbench.ready], [null, true])
  assert(stageRun().every(item => !item.provenance.draft))
})
test("Refine makes a separate standard image with the same seed and the settings of its draft", () => {
  draftStudio()
  wb("set_param", { field: "upscale", value: "upscale-2x" })
  const [draft] = stageRun()
  receiptFrom(draft, 1)
  wb("prompt", { value: "a calm lake" })
  wb("set_param", { field: "steps", value: 40 })
  const refined = ok("generate", { modify_of: "#1", params: { refine: true } }, "ui").backend_task.items
  eq(refined.length, 1)
  eq([refined[0].request.seed, refined[0].request.prompt, refined[0].request.steps], [draft.request.seed, "a stormy sea", 30])
  eq(refined[0].request.post_processors, [{ type: "upscale", weights: "upscale-2x" }])
  const saved = savedOf(refined[0])
  eq([saved.draft ?? null, saved.standard_request ?? null], [null, null])
  eq([saved.parent_ordinal, saved.derivation, refined[0].display.draft ?? null], [1, "modify", null])
  eq(fixture.media[0].attachments[0].meta.ordinal, 1)
  receiptFrom(refined[0], 2)
  bad("generate", { modify_of: "#2", params: { refine: true } }, /Select an image made with Draft/)
})
test("Settings of a draft return to its standard settings", () => {
  draftStudio()
  receiptFrom(stageRun()[0], 1)
  for (const op of ["use_settings", "continue_as_it_was", "continue_current"]) {
    wb(op, { image: "#1" })
    eq([fixture.state.workbench.tier, overrides().steps, stageRun()[0].request.steps], ["standard", 30, 30])
    wb("clear_draft")
  }
  wb("save_as_recipe", { image: "#1", value: "Saved sketch" })
  eq(fixture.collections.recipes["saved-sketch"].value.params.steps, 30)
  eq(derive({ base: "#1" })[0].request.steps, 30)
})
test("Settings of an image return to the precision it chose", () => {
  precisionStudio()
  wb("set_param", { field: "precision", value: "fast" })
  precisionReceipt(stageRun()[0], 1)
  const restored = () => {
    const { controls, ready } = fixture.state.workbench
    eq([controls.precision, ready], ["fast", true])
    eq([overrides().precision, overrides().steps ?? null, overrides().sampler ?? null], ["fast", null, null])
    eq(samplingOf(stageRun()[0]), ["fast", undefined, undefined])
  }
  for (const op of ["use_settings", "continue_as_it_was", "continue_current"]) {
    wb(op, { image: "#1" })
    restored()
    wb("clear_draft")
  }
  wb("save_as_recipe", { image: "#1", value: "Saved sea" })
  const { params } = fixture.collections.recipes["saved-sea"].value
  eq([params.precision, params.steps ?? null, params.sampler ?? null], ["fast", null, null])
  eq(samplingOf(derive({ base: "#1" })[0]), ["fast", undefined, undefined])
  bad("generate", { base: "#1", params: { steps: 99 } }, /Steps out of range/)
  // An image with the model default stores no precision, so its settings keep none.
  wb("switch", { value: "sea" })
  precisionReceipt(stageRun()[0], 2)
  wb("use_settings", { image: "#2" })
  eq("precision" in overrides(), false)
  wb("save_as_recipe", { image: "#2", value: "Plain sea" })
  eq("precision" in fixture.collections.recipes["plain-sea"].value.params, false)
})
test("Saving a recipe drops sampling values that its precision sets", () => {
  precisionStudio()
  wb("set_param", { field: "precision", value: "fast" })
  const stage = fixture.collections.workbench.stage.value
  put("workbench", "stage", { ...stage, param_overrides: { ...stage.param_overrides, steps: 50, sampler: "flow_euler" } }, fixture.collections.workbench.stage.rev)
  ok("save", { target: "recipe", path: "sea", recipe: { params: { precision: "fast" } } })
  wb("save")
  const { params } = fixture.collections.recipes.sea.value
  eq([params.precision, params.steps ?? null, params.sampler ?? null], ["fast", null, null])
  eq([fixture.state.workbench.ready, fixture.state.workbench.modified], [true, false])
})
test("Images derived from a draft keep or drop the draft as the action asks", () => {
  draftStudio()
  const [draft] = stageRun()
  receiptFrom(draft, 1, { effective: { model: "image-a", steps: 8, cfg: 1, sampler: "euler" } })
  const varied = derive({ vary_of: "#1", params: { count: 2, upscale: "upscale-2x" } })
  for (const item of varied) {
    const { draft, standard_request } = savedOf(item)
    eq([draft, item.request.steps, item.request.post_processors ?? null], [true, 8, null])
    eq([standard_request.seed, standard_request.steps], [item.request.seed, 30])
    eq(standard_request.post_processors, [{ type: "upscale", weights: "upscale-2x" }])
  }
  assert(varied[0].request.seed !== varied[1].request.seed)
  const [modified] = derive({ modify_of: "#1", prompt: "a calm lake" })
  eq([modified.request.steps, savedOf(modified).draft ?? null, savedOf(modified).standard_request ?? null], [30, null, null])
  const [replay] = derive({ replay_of: "#1" })
  eq([replay.request.steps, replay.request.seed, savedOf(replay).draft], [8, draft.request.seed, true])
  const [upscaled] = ok("upscale", { image: "#1", scale: 2 }, "agent", "session-1").backend_task.items
  eq([upscaled.display.draft, upscaled.request.operation], [true, "upscale"])
  receiptFrom(upscaled, 2)
  const [refined] = derive({ modify_of: "#2", params: { refine: true } })
  eq([refined.request.steps, refined.request.seed, savedOf(refined).draft ?? null], [30, draft.request.seed, null])
})
test("Images derived from an image keep its precision and follow the current steps of the mode", () => {
  precisionStudio()
  wb("set_param", { field: "precision", value: "veryfast" })
  const [source] = stageRun()
  precisionReceipt(source, 1)
  const varied = derive({ vary_of: "#1", params: { count: 2, upscale: "upscale-2x" } })
  for (const item of varied) {
    eq([item.request.precision, item.request.post_processors], ["veryfast", [{ type: "upscale", weights: "upscale-2x" }]])
  }
  assert(varied[0].request.seed !== varied[1].request.seed)
  const [modified] = derive({ modify_of: "#1", prompt: "a calm lake" })
  eq([samplingOf(modified), savedOf(modified).derivation], [["veryfast", undefined, undefined], "modify"])
  const [replay] = derive({ replay_of: "#1" })
  eq([samplingOf(replay), replay.request.seed], [["veryfast", 15, "unipc"], source.request.seed])
  fixture.catalog.models.find(model => model.id === "moss").image_capabilities.precision.modes[3].steps = 12
  bad("generate", { replay_of: "#1" }, /Unsupported steps/)
  eq(samplingOf(derive({ vary_of: "#1", params: { count: 1 } })[0]), ["veryfast", undefined, undefined])
})
test("Every Compare cell of a draft can be refined", () => {
  draftStudio()
  wb("compare_row", { value: "prompt" })
  wb("vary_values", { value: ["a red boat", "a blue boat"] })
  eq(fixture.state.workbench.tier, "draft")
  const cells = stageRun()
  eq(cells.map(item => savedOf(item).derivation), ["compare", "compare"])
  receiptFrom(cells[1], 1)
  const [{ request }] = derive({ modify_of: "#1", params: { refine: true } })
  eq([request.prompt, request.seed, request.steps], [cells[1].request.prompt, cells[1].request.seed, 30])
})
test("Compare sweeps precision in new images and in changes to an image", () => {
  precisionStudio()
  precisionReceipt(stageRun()[0], 1)
  fixture.calls = []
  const sweep = derive({ recipe: "sea", vary: { target: "precision", values: ["exact", "fast", "veryfast"] } })
  eq(fixture.calls.filter(frame => frame.method === "vf.image.plan").length, 3)
  eq(sweep.map(samplingOf), [["exact", undefined, undefined], ["fast", undefined, undefined], ["veryfast", undefined, undefined]])
  const again = derive({ modify_of: "#1", vary: { target: "precision", values: ["exact", "veryfast"] } })
  eq(again.map(samplingOf), [["exact", undefined, undefined], ["veryfast", undefined, undefined]])
})
test("Veryfast is a fourth precision and makes no draft", () => {
  precisionStudio()
  const page = () => fixture.state.workbench
  wb("tier", { value: "draft" })
  wb("set_param", { field: "upscale", value: "upscale-2x" })
  wb("set_param", { field: "precision", value: "veryfast" })
  // Create shows the Draft and Standard choice only for a tier.
  eq([page().tier, page().ready, page().skip_upscale_once, page().fixed_message], [null, true, false, "Veryfast · 15 steps"])
  const params = { precision: "veryfast", upscale: "upscale-2x" }
  for (const [item] of [stageRun(), derive({ recipe: "sea", params })]) {
    const { draft = false, standard_request = null, derivation } = savedOf(item)
    eq([samplingOf(item), draft, standard_request, derivation], [["veryfast", undefined, undefined], false, null, "single"])
    eq(item.request.post_processors, [{ type: "upscale", weights: "upscale-2x" }])
  }
  precisionReceipt(stageRun()[0], 1)
  wb("open", { value: { target: "image", path: "#1" } })
  eq([fixture.state.image.draft, fixture.state.image.precision], [false, "Veryfast"])
  bad("generate", { modify_of: "#1", params: { refine: true } }, /Select an image made with Draft/)
  wb("skip_upscale_once", { value: true })
  eq(stageRun()[0].request.post_processors, undefined)
  bad("generate", { recipe: "sea", params: { precision: "turbo" } }, /Unsupported precision/)
  assert(ok("read", { section: "models" }).content.includes("moss · image · precision exact, auto, fast, veryfast"))
})
test("Image details and comparisons show precision only when every image has it", () => {
  precisionStudio()
  precisionReceipt(stageRun()[0], 1)
  wb("set_param", { field: "precision", value: "fast" })
  precisionReceipt(stageRun()[0], 2)
  receiptFrom(stageRun()[0], 3, { effective: { model: "moss", prompt: "a stormy sea" } })
  delete fixture.media[0].attachments[0].meta.provenance.frozen_request.precision
  const open = path => {
    wb("open", { value: { target: "image", path } })
    return [fixture.state.image.precision, fixture.state.image.draft]
  }
  eq([open("#1"), open("#2"), open("#3")], [["Auto", false], ["Fast", false], [null, false]])
  assert(ok("read", { images: ["#1", "#2"] }).content.includes("precision: #1=auto | #2=fast"))
  assert(!ok("read", { images: ["#2", "#3"] }).content.includes("precision"))
  wb("switch", { value: "sketch" })
  wb("tier", { value: "draft" })
  precisionReceipt(stageRun()[0], 4)
  eq(open("#4"), [null, true])
  eq(fixture.state.image.changed_since, [])
  wb("focus_image", { image: "#4" })
  eq(fixture.state.focus.images[0].draft, true)
  eq(gallery().items.map(item => Boolean(item.provenance.draft)), [true, false, false, false])
})
test("An older image of a model with precision modes varies with the model default", () => {
  precisionStudio()
  receiptFrom(stageRun()[0], 1, { effective: { model: "moss", prompt: "a stormy sea", steps: 50, cfg: 3, sampler: "flow_euler" } })
  fixture.catalog.models.find(model => model.id === "moss").image_capabilities.precision.default = "fast"
  eq(samplingOf(derive({ vary_of: "#1", params: { count: 1 } })[0]), [undefined, undefined, undefined])
  eq(samplingOf(derive({ modify_of: "#1", prompt: "a calm lake" })[0]), [undefined, undefined, undefined])
})
test("The newest image and a selected image offer Refine from the same draft mark", () => {
  if (typeof require !== "function") return
  const manifest = require("node:fs").readFileSync(require("node:path").join(__dirname, "plugin.toml"), "utf8")
  const stage = manifest.split("\n").find(line => line.includes("Use seed"))
  const newest = "$doc.media[0].attachments[0].meta.provenance.draft"
  assert(stage.includes(`$doc.focus.images[0].draft : ${newest}`), "the newest image has no draft check")
  assert(!manifest.includes('derivation == "draft"'))
  assert(manifest.split("\n").filter(line => line.includes('subtitle = \'{$item.provenance.draft')).length === 2, "tiles lack the draft mark")
})

test("Create quick edits publish the route and dismiss without leaving stale state", () => {
  composition()
  wb("open_drawer", { value: { route: "recipe:portraits" } })
  eq(fixture.state.drawer.route, "recipe:portraits")
  eq(fixture.state.detail.route, fixture.state.drawer.route)
  wb("close_drawer")
  eq(fixture.state.drawer, {})
})

test("Removed picks keep original order and block links distinguish collections", () => {
  const shirt = { id: "shirt", label: "Shirt" }
  const coat = { id: "coat", label: "Coat" }
  const picks = picksWithDeleted([], [shirt, coat].map(item => ({ path: "outfit", at: 0, entries: [{ path: "outfit", items: [item] }] })))
  eq(picks[0].items.map(item => item.id), ["shirt", "coat"])
  const block = { id: "rain", name: "Rain", kind: "scene" }
  const recipe = { id: "rain", name: "Rain recipe", sequence: [{ kind: "block", block_id: "rain" }] }
  const links = assetLinksProjection({ blocks: { rain: { value: block } }, recipes: { rain: { value: recipe } } }, {}, "block", { id: "rain" }, block)
  eq(links.recipes.map(row => row.route), ["recipe:rain"])
})

test("continue_as_it_was restores provenance losslessly without duplicating LoRA words while continue_current falls back on deleted required items", () => {
  reset()
  put("blocks", "frag-hair", { schema: 1, id: "frag-hair", name: "Hair Frag", kind: "fragment", positive: "silver hair", negative: "bad hair" })
  put("blocks", "ov-scene", { schema: 1, id: "ov-scene", name: "Scene", kind: "scene", overlayable: true, positive: "old rain", negative: "dry" })
  put("slots", "look-a", { schema: 1, id: "look-a", label: "Look", shared: true, selection: "single", allow_none: false, default: ["fallback"], items: [
    { id: "fallback", label: "Fallback", positive: "alice fallback" },
    { id: "casual", label: "Casual", positive: "alice casual", blocks: ["frag-hair"], after_positive: "after_tail", loras: [{ file: "mix.safetensors", scale: 0.8 }] },
  ] })
  put("recipes", "alice", { schema: 1, id: "alice", name: "Alice", model: "image-a", slots: [{ slot_id: "look-a", mount_id: "look" }], defaults: {}, params: { upscale: "upscale-a" } })
  wb("switch", { value: "alice" })
  wb("set_pick", { path: "look", value: ["casual"] })
  wb("add_part", { value: "ov-scene" })
  const firstGen = ok("generate", { base: "workbench", params: { seed: 5 } }, "ui")
  const origPrompt = firstGen.backend_task.items[0].request.prompt
  eq(firstGen.backend_task.items[0].request.post_processors, [{ type: "upscale", weights: "upscale-a" }])
  const imgRef = receiptFrom(firstGen.backend_task.items[0], 1)
  // Unchanged library must report changed_since == [].
  const cUnchanged = wb("continue_as_it_was", { image: imgRef })
  eq(JSON.parse(cUnchanged.content).changed_since, [])
  eq(fixture.state.workbench.positive, origPrompt)
  // Mutate fragment, overlay negative, and delete picked required item: continue_as_it_was stays lossless, continue_current falls back cleanly.
  ok("save", { target: "block", path: "frag-hair", block: { positive: "golden hair", negative: "ugly hair" } })
  ok("save", { target: "block", path: "ov-scene", block: { positive: "new storm", negative: "very dry" } })
  ok("delete", { target: "item", path: "look-a=casual" })
  const cOld = wb("continue_as_it_was", { image: imgRef })
  const cOldJson = JSON.parse(cOld.content)
  assert(cOldJson.changed_since.some(c => c.id === "frag-hair" && c.field === "positive" && c.status === "changed"))
  assert(cOldJson.changed_since.some(c => c.id === "ov-scene" && c.field === "negative" && c.status === "changed"))
  assert(cOldJson.changed_since.some(c => c.id === "look-a=casual" && c.status === "deleted"))
  eq(fixture.state.workbench.positive, origPrompt)
  wb("continue_current", { image: imgRef })
  eq(fixture.state.workbench.positive, "alice fallback, new storm")
  eq(fixture.collections.workbench.stage.value.orphaned_picks, [])
  // skip_upscale_once: preserved across plan/preview, ignored by agent, consumed on 1st valid UI generate, restored on 2nd UI generate.
  wb("skip_upscale_once", { value: true })
  ok("plan", { base: "workbench" }, "ui")
  eq(fixture.state.workbench.skip_upscale_once, true)
  const agentGen = ok("generate", { base: "workbench", params: { seed: 6 } }, "agent")
  eq(agentGen.backend_task.items[0].request.post_processors, [{ type: "upscale", weights: "upscale-a" }])
  const gen1 = ok("generate", { base: "workbench", params: { seed: 7 } }, "ui")
  eq(gen1.backend_task.items[0].request.post_processors, undefined)
  receiptFrom(gen1.backend_task.items[0], 1285)
  wb("open", { value: { target: "image", path: "#1285" } })
  eq(fixture.state.image.retry_upscale, { image: "#1285", model: "upscale-a" })
  const retry = ok("upscale", fixture.state.image.retry_upscale, "ui")
  eq(retry.backend_task.items[0].request.model, "upscale-a")
  receiptFrom(retry.backend_task.items[0], 1286)
  wb("open", { value: { target: "image", path: "#1286" } })
  eq(fixture.state.image.retry_upscale, null)
  eq(fixture.state.workbench.skip_upscale_once, false)
  const gen2 = ok("generate", { base: "workbench", params: { seed: 8 } }, "ui")
  eq(gen2.backend_task.items[0].request.post_processors, [{ type: "upscale", weights: "upscale-a" }])
})

test("fill_preview and fill_apply preserve existing prompt_sets, set default_sets for unregistered files and skip concurrently filled labels", () => {
  reset()
  const fpUnreg = ok("query", { op: "fill_preview", ids: ["mix.safetensors"] })
  eq(fpUnreg.entries.length, 1)
  const faUnreg = wb("fill_apply", { value: fpUnreg.entries })
  assert(JSON.parse(faUnreg.content).applied >= 2)
  const created = Object.values(fixture.collections.adapters).find(d => d.value.file === "mix.safetensors").value
  eq(created.default_sets, ["triggers"])
  // Existing adapter with negative-only prompt_set must preserve negative and label when fill_apply fills trigger_words.
  ok("save", { target: "adapter", path: "raw-manual", adapter: {
    file: "raw.safetensors", label: "Manual Raw", model: "image-a",
    prompt_sets: [{ id: "triggers", label: "Custom Trig", positive: "", negative: "keep_neg" }],
    default_sets: ["triggers"],
  } })
  const fpExisting = ok("query", { op: "fill_preview", ids: ["raw-manual"] })
  wb("fill_apply", { value: fpExisting.entries })
  const updatedRaw = fixture.collections.adapters["raw-manual"].value
  eq([updatedRaw.prompt_sets[0].label, updatedRaw.prompt_sets[0].negative], ["Custom Trig", "keep_neg"])
  assert(updatedRaw.prompt_sets[0].positive.includes("raw triggers"))
  // Re-applying stale preview reports already_filled conflict.
  const faRace = wb("fill_apply", { value: fpExisting.entries })
  assert(JSON.parse(faRace.content).conflicts.some(c => c.field === "trigger_words" && c.reason === "already_filled"))
})

test("kept_byte_len tracks multi-byte UTF-8 and trailing-comma byte ranges, 3-anchor auto_attach and fixed sampling stripping", () => {
  reset()
  put("blocks", "ov-rain", { schema: 1, id: "ov-rain", name: "Rain", kind: "effect", overlayable: true, positive: "raindrops,", negative: "" })
  put("slots", "auto-pre", { schema: 1, id: "auto-pre", label: "AutoPre", shared: true, auto_attach: { scope: "all", default_none: true, anchor: "before_prompt" }, selection: "single", allow_none: true, default: [], items: [{ id: "p1", label: "P1", positive: "ANCHOR_PRE" }] })
  put("slots", "auto-ov", { schema: 1, id: "auto-ov", label: "AutoOv", shared: true, auto_attach: { scope: "all", default_none: true, anchor: "overlays" }, selection: "single", allow_none: true, default: [], items: [{ id: "o1", label: "O1", positive: "ANCHOR_OV" }] })
  put("slots", "auto-tail", { schema: 1, id: "auto-tail", label: "AutoTail", shared: true, auto_attach: { scope: "all", default_none: true, anchor: "tail" }, selection: "single", allow_none: true, default: [], items: [{ id: "t1", label: "T1", positive: "ANCHOR_TAIL" }] })
  put("recipes", "r1", { schema: 1, id: "r1", name: "R1", model: "image-a", slots: [], defaults: {}, params: { steps: 24, cfg: 4, sampler: "euler" } })
  wb("switch", { value: "r1" })
  wb("add_part", { value: "ov-rain" })
  wb("prompt", { value: "中文🌈片段" })
  wb("set_pick", { path: "auto-pre", value: ["p1"] })
  wb("set_pick", { path: "auto-ov", value: ["o1"] })
  wb("set_pick", { path: "auto-tail", value: ["t1"] })
  // Order: anchor=before_prompt -> overlays ("raindrops,") -> anchor=overlays -> run_prompt -> anchor=tail.
  const pos = fixture.state.workbench.positive
  eq(pos, "ANCHOR_PRE, raindrops, ANCHOR_OV, 中文🌈片段, ANCHOR_TAIL")
  // Trailing comma stripped from "raindrops," must adjust its byte_end so byte slice matches ground truth.
  const utf8Bytes = str => {
    const out = []
    for (const ch of str) {
      const cp = ch.codePointAt(0)
      if (cp < 0x80) out.push(cp)
      else if (cp < 0x800) out.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f))
      else if (cp < 0x10000) out.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f))
      else out.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 0x3f), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f))
    }
    return out
  }
  const posBytes = utf8Bytes(pos)
  for (const row of fixture.state.workbench.build.filter(r => r.channel === "positive" && r.byte_start != null)) {
    eq(posBytes.slice(row.byte_start, row.byte_end), utf8Bytes(row.text.replace(/[ \t]*,[ \t]*$/, "")))
  }
  // Silent unlimited model has null kept_byte_len while a truncated model marks the UTF-8 byte boundary.
  eq(fixture.state.workbench.kept_byte_len, null)
  const runRow = fixture.state.workbench.build.find(r => r.label === "This run")
  fixture.planIssues = [{ severity: "warning", pointer: "/prompt", code: "prompt_truncated", message: "Prompt truncated", kept_byte_len: runRow.byte_start + 10 }]
  wb("set_param", { field: "seed", value: 42 })
  eq(fixture.state.workbench.kept_byte_len, runRow.byte_start + 10)
  const cutRow = fixture.state.workbench.build.find(r => r.label === "This run")
  eq([cutRow.cut_from_byte, cutRow.truncated], [10, false])
  assert(fixture.state.workbench.build.some(r => r.label.includes("AutoTail") && r.truncated === true))
  fixture.planIssues = null
  // Switching to fixed-sampling model strips steps/cfg/sampler from request.
  wb("set_param", { field: "model", value: "image-b" })
  const planFixed = ok("plan", { base: "workbench" })
  assert(planFixed.positive.includes("中文🌈片段"))
  const genFixed = ok("generate", { base: "workbench" })
  const reqFixed = genFixed.backend_task.items[0].request
  eq([reqFixed.steps, reqFixed.cfg, reqFixed.sampler], [undefined, undefined, undefined])
})

test("query groups keep the result order, leave out collapsed rows and return every row up to an anchor", () => {
  reset()
  const kinds = ["fragment", "scene", "camera"]
  for (let i = 0; i < 30; i++) put("blocks", `p${String(i).padStart(2, "0")}`, { schema: 1, id: `p${String(i).padStart(2, "0")}`, name: `Part ${String(i).padStart(2, "0")}`, kind: kinds[i % 3], positive: `word ${i}` })
  const ask = args => ok("query", { op: "collection", category: "parts", limit: 4, collapsed_groups: [], ...args })
  const walk = args => {
    const rows = []
    for (let cursor = null; ;) {
      const page = ask({ ...args, ...(cursor ? { cursor } : {}) })
      rows.push(...page.items)
      if (!page.has_more) return rows
      cursor = page.next_cursor
    }
  }
  const open = ask({})
  eq(open.groups, ["Scene", "Camera", "Fragment"].map(id => ({ id, label: id, group_id: id.toLowerCase(), count: 10 })))
  eq(open.group_counts, { Scene: 10, scene: 10, Camera: 10, camera: 10, Fragment: 10, fragment: 10 })
  eq([...new Set(walk({}).map(row => row.group))], ["Scene", "Camera", "Fragment"])
  const names = walk({}).map(row => row.id)
  eq(new Set(names).size, 30)
  // A collapsed group keeps its header count and sends no rows.
  const folded = ask({ collapsed_groups: ["fragment", "scene", "scene"] })
  eq([folded.total, folded.groups], [30, open.groups])
  eq([...new Set(walk({ collapsed_groups: ["Scene", "fragment"] }).map(row => row.group))], ["Camera"])
  // The same groups in another order continue the same list. Another set of groups does not.
  eq(ask({ collapsed_groups: ["scene", "fragment"], cursor: folded.next_cursor }).items.length, 4)
  bad("query", { op: "collection", category: "parts", limit: 4, collapsed_groups: ["scene"], cursor: folded.next_cursor }, /cursor expired/i)
  // A list without groups keeps its plain order and still names them in the order they appear.
  const plain = ok("query", { op: "collection", category: "parts", limit: 4 })
  eq([plain.items.map(row => row.id), plain.groups.map(group => group.id)], [["p00", "p01", "p02", "p03"], ["Fragment", "Scene", "Camera"]])
  const at = names.indexOf("p20")
  const deep = ask({ anchor_item_key: "p20" })
  eq(deep.items.map(row => row.id), names.slice(0, at - at % 4 + 4))
  eq(ask({ cursor: deep.next_cursor }).items.map(row => row.id), names.slice(at - at % 4 + 4, at - at % 4 + 8))
  for (const args of [{ anchor_item_key: "gone" }, { anchor_item_key: "p20", collapsed_groups: ["camera"] }, { anchor_item_key: "p20", query: "part 1" }]) {
    const { anchor_item_key: _anchor, ...rest } = args
    eq(ask(args).items, ask(rest).items)
  }
})

test("subject groups have one readable title each, and a title or an id collapses a group", () => {
  reset()
  // Two subjects read the same, one is named like the group of no subject, and one has its id.
  for (const [id, name] of [["z-id", "Aki"], ["a-id", "Aki"], ["b-id", "Shared"], ["shared", "Zoe"]]) put("subjects", id, { schema: 1, id, name })
  const owners = [["z-id"], ["a-id"], ["b-id"], ["shared"], [], ["gone"], ["gone", "z-id"]]
  for (const [i, subject_ids] of owners.entries()) put("blocks", `p${i}`, { schema: 1, id: `p${i}`, name: `Part ${i}`, kind: "scene", positive: "word", subject_ids })
  const ask = args => ok("query", { op: "collection", category: "parts", ...args })
  const titles = [["Aki (a-id)", 1], ["Aki (z-id)", 2], ["Shared (b-id)", 1], ["Zoe", 1], ["Shared", 2]]
  for (const args of [{ group: "subject" }, { group_by: "subject" }]) {
    const { groups, items } = ask(args)
    eq(groups.map(group => [group.id, group.count]), titles)
    eq([...new Set(items.map(row => row.group))], titles.map(([title]) => title))
    for (const { id, group_id } of groups) for (const name of [id, group_id]) {
      eq(ask({ ...args, collapsed_groups: [name] }).items.map(row => row.id), items.filter(row => row.group !== id).map(row => row.id))
    }
  }
})

test("a picker searches with q, filters by its chosen group and keeps the rows of a group together", () => {
  reset()
  const kinds = ["effect", "scene", "camera"]
  for (let i = 0; i < 9; i++) put("blocks", `p${i}`, { schema: 1, id: `p${i}`, name: `Part ${i}`, kind: kinds[i % 3], overlayable: true, positive: i < 6 ? "early word" : "late word" })
  const ask = args => ok("query", { op: "picker", scope: "add_part", ...args })
  const ids = args => ask(args).items.map(row => row.id)
  eq(ids({}), ["p1", "p4", "p7", "p2", "p5", "p8", "p0", "p3", "p6"])
  eq(ids({ q: "late" }), ["p7", "p8", "p6"])
  for (const group of ["Scene", "scene"]) eq([ids({ group }), ask({ group }).total, ids({ group, q: "word early" })], [["p1", "p4", "p7"], 3, ["p1", "p4"]])
  eq(ids({ group: "" }).length, 9)
  eq(ask({ path: "part:0", limit: 1 }).items[0].binding_path, "part:0")
  const page = ask({ group: "scene", limit: 2 })
  eq(ids({ group: "scene", limit: 2, cursor: page.next_cursor }), ["p7"])
  bad("query", { op: "picker", scope: "add_part", limit: 2, cursor: page.next_cursor }, /cursor expired/i)
  eq(ok("query", { op: "collection", category: "parts", filter: { group: "Camera" } }).items.map(row => row.id), ["p2", "p5", "p8"])
  fixture.media = ["neon rain", "plain sun"].map((prompt, i) => ({ call_node_id: 9 - i, created_ms: 9 - i, session_uid: "s1", attachments: [
    { blob_hash: `h${i}`, mime: "image/png", pinned: false, meta: { ordinal: i, result: { effective: { prompt } }, provenance: {} } }] }))
  eq(ok("query", { op: "gallery", q: "rain neon" }).items.map(row => row.hash), ["h0"])
})

test("a save brings writes of another process into the index, with and without a revision race", () => {
  reset()
  const part = (id, positive) => ({ schema: 1, id, name: id, kind: "scene", overlayable: true, positive, negative: "" })
  for (const id of ["part-a", "part-b", "part-c"]) put("blocks", id, part(id, "before"))
  const found = query => ok("query", { op: "collection", category: "parts", query }).items.map(row => row.id)
  const first = ok("query", { op: "collection", category: "parts", limit: 1 })
  put("blocks", "part-a", part("part-a", "outside"), 2)
  put("blocks", "part-d", part("part-d", "outside"))
  fixture.collections.blocks["part-c"] = { rev: 2, value: null }
  ok("save", { target: "block", path: "part-b", block: { positive: "inside" } })
  eq(fixture.countBatches, 1)
  eq([found("outside"), found("inside"), found("before")], [["part-a", "part-d"], ["part-b"], []])
  bad("query", { op: "collection", category: "parts", limit: 1, cursor: first.next_cursor }, /cursor expired/i)
  // Another process saves the same part between the read and the write of this save.
  fixture.beforeBatch = () => put("blocks", "part-b", { ...part("part-b", "raced"), negative: "theirs" }, 9)
  ok("save", { target: "block", path: "part-b", block: { positive: "mine" } })
  eq(fixture.countBatches, 3)
  eq([fixture.collections.blocks["part-b"].value.positive, fixture.collections.blocks["part-b"].value.negative], ["mine", "theirs"])
  eq([found("mine"), found("raced"), found("inside")], [["part-b"], [], []])
  // Opening an item reads its document, so a newer revision reaches the list as well.
  put("blocks", "part-a", part("part-a", "opened"), 3)
  eq(ok("query", { op: "detail", category: "parts", id: "part-a" }).asset.positive, "opened")
  eq(found("opened"), ["part-a"])
})

test("each workbench adapter use expires a uses cursor and other edits keep it", () => {
  const lora = file => ({ loras: [{ file, scale: null, use_sets: null }] })
  const file = "raw.safetensors"
  const use = {
    vary: { target: `adapter:${file}`, values: [] },
    frozen_word_overrides: { look: { a: { positive: "a", ...lora(file) } } },
    changed_picks: { look: [{ id: "a", payload: { positive: "a", ...lora(file) } }] },
    orphaned_picks: [{ key: "o", path: "look", entries: [{ items: [{ id: "a", label: "A", payload: lora(file) }] }] }],
    adapter_overrides: { [file]: { scale: 0.5 } },
    frozen_adapters: { [file]: { default_sets: [], prompt_sets: [] } },
  }
  for (const [field, value] of Object.entries(use)) {
    reset()
    const query = { op: "collection", category: "adapters", sort: "uses", limit: 1 }
    const first = ok("query", query)
    eq(first.items.map(row => row.id), ["mix.safetensors"])
    wb("prompt", { value: "words only" })
    eq(ok("query", { ...query, cursor: first.next_cursor }).items.map(row => row.id), [file])
    const stage = fixture.collections.workbench.stage
    put("workbench", "stage", { ...stage.value, [field]: value }, stage.rev + 1)
    wb("refresh")
    bad("query", { ...query, cursor: first.next_cursor }, /cursor expired/i)
    eq(ok("query", query).items.map(row => row.id), [file])
  }
})

test("chat tools never ask for global task images and pages always do", () => {
  composition()
  const generated = ok("generate", { recipe: "portraits", params: { seed: 5 } }).backend_task.items[0]
  receiptFrom(generated, 21)
  receiptFrom(generated, 22)
  const upscaled = ok("upscale", { image: "#22", scale: 2 }, "ui").backend_task.items[0]
  receiptFrom(upscaled, 23)
  receiptFrom(generated, 30)
  fixture.media[0].task_id = "task-30"
  const scopes = (tool, args, caller, session = null) => {
    fixture.calls = []
    ok(tool, args, caller, session)
    const calls = fixture.calls.filter(frame => ["receipts.list", "receipts.lookup", "receipts.delete_attachments"].includes(frame.method))
      .flatMap(frame => frame.params.selectors ?? [frame.params])
    assert(calls.length, `${tool} reads no receipts`)
    return [...new Set(calls.map(params => `${params.include_global ?? "-"}/${params.session_uid ?? "-"}`))]
  }
  // A chat reaches an image of another chat by number.
  for (const [tool, args] of [
    ["read", { section: "images", path: "#21" }], ["read", { section: "images", images: ["#21", "#22"] }],
    ["read", { section: "delete_preview", path: "portraits", target: "recipe" }], ["read", { section: "compose", base: "#23" }],
    ["plan", { base: "#21" }], ["plan", { base: "#23" }], ["plan", { replay_of: "#23" }], ["plan", { vary_of: "#21" }], ["plan", { modify_of: "#21", prompt: "new" }],
  ]) {
    eq([tool, args, scopes(tool, args, "agent", "session-21")], [tool, args, ["-/-"]])
    eq([tool, args, scopes(tool, args, "ui")], [tool, args, ["true/-"]])
  }
  eq(scopes("read", { section: "images" }, "agent", "session-21"), ["-/session-21"])
  eq(scopes("look", { images: ["#21"] }, "agent", "session-21"), ["-/session-21"])
  eq(scopes("upscale", { image: "#21" }, "agent", "session-21"), ["-/session-21"])
  eq(scopes("save", { target: "keep", images: ["#21"], keep: true }, "agent", "session-21"), ["-/session-21"])
  eq(scopes("save", { target: "keep", images: ["#21"], keep: false }, "ui"), ["true/-"])
  // With kept images on the page, a chat marks the listed ones and loads none.
  eq(scopes("save", { target: "keep", images: ["#21"], keep: true }, "ui"), ["true/-"])
  eq(gallery({ kept: true }).items.map(image => [image.ordinal, image.starred]), [[21, true]])
  eq(scopes("save", { target: "keep", images: ["#21"], keep: false }, "agent", "session-21"), ["-/session-21"])
  eq(gallery({ kept: true }).items.map(image => [image.ordinal, image.starred]), [])
  bad("read", { section: "images", path: "#30" }, /unavailable/, "agent", "session-21")
  ok("read", { section: "images", path: "#30" }, "ui")
  for (const [op, args] of [["open", { value: { target: "image", path: "#23" } }], ["keep_image", { image: "#30", value: true }], ["use_settings", { image: "#23" }],
    ["continue_as_it_was", { image: "#30" }], ["continue_current", { image: "#23" }], ["keep_image", { image: "#30", value: false }]]) {
    eq([op, scopes("workbench", { op, ...args }, "ui")], [op, ["true/-"]])
  }
  eq(scopes("delete", { target: "images", ordinals: [22] }, "agent", "session-22"), ["-/session-22"])
  eq(scopes("delete", { target: "images", ordinals: [30] }, "ui"), ["true/-"])
})

test("the index holds no prompt text and details read whole documents", () => {
  reset()
  const words = "marker_word, kept only in the document"
  put("blocks", "body", { schema: 1, id: "body", name: "Body", kind: "scene", overlayable: true, positive: `${"p".repeat(130)} ${words}`, negative: words,
    adapters: [{ file: "raw.safetensors", scale: null, use_sets: null }] })
  put("slots", "extra", { schema: 1, id: "extra", label: "Extra", shared: true, selection: "single", items: [item("e", "E", `${words} e`)], default: [] })
  put("slots", "looks", { schema: 1, id: "looks", label: "Looks", shared: true, selection: "single", include_slots: ["extra"], allow_none: true, default: [],
    items: [item("a", "A", `${words} かわいい`, { negative: words, after_positive: words })] })
  put("adapters", "mix", { schema: 1, id: "mix", file: "mix.safetensors", label: "Mix", default_sets: ["base"], prompt_sets: [{ id: "base", label: "Base", positive: words, negative: "" }] })
  put("recipes", "r", { schema: 1, id: "r", name: "R", prefix: { positive: words, loras: [{ file: "raw.safetensors", scale: null, use_sets: null }] }, suffix_positive: words, slots: [], defaults: {}, params: {} })
  eq(ok("query", { op: "collection", category: "parts", query: "marker_word document" }).items.map(row => row.id), ["body"])
  assert(!JSON.stringify([STUDIO_INDEX.collections, STUDIO_INDEX.entries]).includes("kept only"), "The index keeps prompt text")
  for (const [category, id, collection] of [["parts", "body", "blocks"], ["slots", "looks", "slots"], ["adapters", "mix", "adapters"], ["recipes", "r", "recipes"]]) {
    eq(ok("query", { op: "detail", category, id }).asset, fixture.collections[collection][id].value)
  }
  eq(ok("query", { op: "detail", category: "items", id: "looks=a" }).asset, fixture.collections.slots.looks.value.items[0])
  // The item picker shows and searches words, those of an included slot too.
  const pick = query => ok("query", { op: "picker", scope: "slot", slot_id: "looks", query }).items
  eq([pick("marker_word").map(row => row.id), pick("かわ").map(row => row.id)], [["a", "e"], ["a"]])
  assert(pick("marker_word")[1].preview.endsWith(" e"))
  eq(ok("query", { op: "fill_preview", ids: ["mix"] }).entries.flatMap(row => row.fields).find(row => row.field === "trigger_words").current, words)
  // A file without a profile names the same users that its row counts.
  const row = ok("query", { op: "collection", category: "adapters", query: "raw.safetensors" }).items[0]
  const detail = ok("query", { op: "detail", category: "adapters", id: "raw.safetensors" })
  eq([row.registered, row.uses, detail.used_by.map(link => link.route)], [false, 2, ["recipe:r", "block:body"]])
})

test("every search needs all words, and an adapter is found by its registered words", () => {
  reset()
  put("subjects", "s", { schema: 1, id: "s", name: "Mira Vale", series: "Harbor" })
  for (const [id, text] of [["part-c", "red coat"], ["part-d", "red hat, coat rack v1.5"]]) {
    put("blocks", id, { schema: 1, id, name: id, kind: "scene", positive: text })
    put("recipes", id, { schema: 1, id, name: text, slots: [], defaults: {}, params: {} })
    put("slots", id, { schema: 1, id, label: text, shared: true, selection: "single", default: [], items: [item("a", text, "words")] })
    put("adapters", id, { schema: 1, id, file: `${id}.safetensors`, label: id, prompt_sets: [{ id: "base", label: "Base", positive: text }], default_sets: [] })
  }
  put("adapters", "part-e", { schema: 1, id: "part-e", file: "part-e.safetensors", label: "part-e", prompt_sets: [{ id: "base", label: "Base", positive: "", negative: "blur" }], default_sets: [] })
  const ids = (category, query, more = {}) => ok("query", { op: "collection", category, query, ...more }).items.map(row => row.id)
  for (const category of ["parts", "recipes", "slots", "adapters"]) {
    eq([category, ids(category, "coat red").length, ids(category, "hat red"), ids(category, "red absent")], [category, 2, ["part-d"], []])
    eq(ids(category, "v1.5 hat"), ["part-d"])
  }
  eq([ids("parts", "part-c"), ids("subjects", "harbor mira"), ids("subjects", "mira absent")], [["part-c"], ["s"], []])
  eq([ids("slot_items", "hat red", { slot_id: "part-d" }), ids("slot_items", "hat absent", { slot_id: "part-d" })], [["a"], []])
  eq([ids("parts", "red k"), ids("parts", "red r").length], [[], 2])
  eq(ids("adapters", "", { filter: { needs_info: true } }).filter(id => id.startsWith("part-")), ["part-e"])
})

test("long text without spaces adds little to the index", () => {
  reset()
  const long = "x".repeat(36 * 1024)
  for (let i = 0; i < 20; i++) put("blocks", `p${i}`, { schema: 1, id: `p${i}`, name: `Part ${i}`, kind: "scene", positive: `n${i}y${long}`, layout: { background: long, regions: [{ id: "r", label: "R", rect: [0, 0, 1, 1], positive: long }] } })
  eq(ok("query", { op: "collection", category: "parts", query: `n7y${long}` }).items.map(row => row.id), ["p7"])
  assert(JSON.stringify([STUDIO_INDEX.collections, STUDIO_INDEX.entries, [...STUDIO_INDEX.tokens.keys()]]).length < 20 * 1024, "The index keeps long text")
})

test("a gallery page of a chat or task resumes at the same image after an earlier one is no longer kept", () => {
  const image = task => ordinal => ({ blob_hash: ordinal === 4 && !task ? "h1" : `h${ordinal}`, mime: "image/png", pinned: true, meta: { ordinal, result: {}, provenance: {} } })
  for (const task of [false, true]) for (const [removed, split, expected] of [[[], null, [2, 3, 4]], [[1, 2], 2, [3, 4]], [[1], null, [2, 3, 4]], [[2], null, [3, 4]], [[1, 2], null, [3, 4]], [[1, 2, 3, 4], null, []], [[1], 2, [2, 3, 4]]]) {
    reset()
    fixture.receiptSplitAt = split
    fixture.media = [
      { ...(task ? { task_id: "task-9" } : { call_node_id: 9, session_uid: "s1" }), created_ms: 1700000000000, attachments: [1, 2, 3, 4].map(image(task)) },
      { call_node_id: 8, created_ms: 1600000000000, session_uid: "s1", attachments: [image(task)(5)] },
    ]
    let page = ok("query", { op: "gallery", kept: true, limit: 1 })
    eq(page.items.map(row => row.ordinal), [1])
    for (const row of fixture.media[0].attachments) if (removed.includes(row.meta.ordinal)) row.pinned = false
    const rest = []
    while (page.next_cursor) {
      page = ok("query", { op: "gallery", kept: true, limit: 1, cursor: page.next_cursor })
      rest.push(...page.items.map(row => row.ordinal))
    }
    eq([task, removed, rest], [task, removed, [...expected, 5]])
  }
  fixture.receiptSplitAt = null
})

function multiPick() {
  reset()
  put("adapters", "mix", { schema: 1, id: "mix", file: "mix.safetensors", label: "Mix", default_scale: 1, default_sets: ["base"], prompt_sets: [
    { id: "base", label: "Base", positive: "old trigger", negative: "old avoid" }, { id: "extra", label: "Extra", positive: "extra trigger" }] })
  put("blocks", "fa", { schema: 1, id: "fa", name: "FA", kind: "fragment", positive: "frag a", negative: "avoid a" })
  put("blocks", "fb", { schema: 1, id: "fb", name: "FB", kind: "fragment", positive: "frag b", negative: "" })
  put("blocks", "ov", { schema: 1, id: "ov", name: "Ov", kind: "scene", overlayable: true, positive: "rain", adapters: [{ file: "raw.safetensors", scale: 0.5, use_sets: null }] })
  put("slots", "looks", testMount("looks", null, [
    item("a", "A", "item a", { blocks: ["fa"], after_positive: "tail a", loras: [{ file: "mix.safetensors", scale: 0.8, use_sets: null }] }),
    item("b", "B", "item b", { blocks: ["fb"], loras: [{ file: "mix.safetensors", scale: 0.8, use_sets: ["extra"] }] }),
    item("c", "C", "item c", { blocks: ["fa"], after_positive: "tail c" }),
  ], { selection: "multi", default: ["a", "b", "c"] }))
  put("recipes", "multi", { schema: 1, id: "multi", name: "Multi", model: "image-a", slots: [mount("looks")], defaults: {}, params: {} })
  wb("switch", { value: "multi" })
  wb("add_part", { value: "ov" })
  const made = ok("generate", { base: "workbench", params: { seed: 5 } }, "ui").backend_task.items[0]
  receiptFrom(made, 1)
  eq(made.request.prompt, "item a, old trigger, frag a, tail a, item b, extra trigger, frag b, item c, tail c, rain, raw triggers")
  return made.request
}
const continued = op => JSON.parse(wb(op, { image: "#1" }).content).changed_since

test("continuing several items as they were keeps the place and old words of each item, part and adapter", () => {
  const request = multiPick()
  const asItWas = () => {
    const plan = ok("generate", { base: "workbench" }, "ui").backend_task.items[0]
    eq([plan.request.prompt, plan.request.negative_prompt, plan.request.loras], [request.prompt, request.negative_prompt, request.loras])
    return plan
  }
  eq(continued("continue_as_it_was"), [])
  const again = asItWas()
  // Every source changes, then an item is deleted and the rest change order.
  const adapter = fixture.collections.adapters.mix.value
  put("adapters", "mix", { ...adapter, default_sets: ["extra"], prompt_sets: [{ id: "base", label: "Base", positive: "new trigger", negative: "" }, { id: "extra", label: "Extra", positive: "new extra" }] }, 2)
  fixture.catalog.loras[1].trigger_words = ["new raw"]
  for (const id of ["fa", "fb", "ov"]) put("blocks", id, { ...fixture.collections.blocks[id].value, positive: `new ${id}`, negative: "new avoid" }, 2)
  const [a, , c] = fixture.collections.slots.looks.value.items
  put("slots", "looks", { ...fixture.collections.slots.looks.value, items: [{ ...c, blocks: [] }, { ...a, positive: "new a", after_positive: "new tail" }], default: ["a"] }, 2)
  continued("continue_as_it_was")
  asItWas()
  // An image made from the restored stage restores the same words again.
  fixture.media = []
  receiptFrom(again, 1)
  continued("continue_as_it_was")
  asItWas()
  continued("continue_current")
  eq(fixture.state.workbench.positive, "item c, tail c, new a, new extra, new fa, new tail, new ov, new raw")
})

test("continuing an image without stored word groups takes adapter words from its sources", () => {
  const request = multiPick()
  const { provenance } = fixture.media[0].attachments[0].meta
  fixture.media[0].attachments[0].meta.provenance = { ...hydrateProvenance(provenance), adapter_words: undefined }
  eq(continued("continue_as_it_was"), [])
  put("adapters", "mix", { ...fixture.collections.adapters.mix.value, prompt_sets: [{ id: "base", label: "Base", positive: "new trigger" }, { id: "extra", label: "Extra", positive: "extra trigger" }] }, 2)
  const changes = continued("continue_as_it_was")
  eq(changes.map(row => [row.kind, row.id, row.field, row.was, row.now]), [["adapter", "mix", "positive", "old trigger", "new trigger"], ["adapter", "mix", "negative", "old avoid", ""]])
  eq(fixture.state.workbench.positive, request.prompt)
})

test("changed_since names an edited tail, an unbound part and changed adapter words", () => {
  for (const [change, expected] of [
    [items => { items[0].after_positive = "tail z" }, ["item", "looks=a", "after_positive", "tail a", "tail z"]],
    [items => { items[1].blocks = [] }, ["item", "looks=b", "blocks", "fb", ""]],
    [items => { items[2].negative = "added" }, ["item", "looks=c", "negative", "", "added"]],
    [items => { items[2].loras = [{ file: "raw.safetensors", scale: null, use_sets: null }] }, ["item", "looks=c", "loras", "", "raw.safetensors"]],
    [(_, sets) => { sets[0].positive = "new trigger" }, ["adapter", "mix", "positive", "old trigger", "new trigger"]],
  ]) {
    multiPick()
    const slot = clone(fixture.collections.slots.looks.value)
    const adapter = clone(fixture.collections.adapters.mix.value)
    change(slot.items, adapter.prompt_sets)
    put("slots", "looks", slot, 2)
    put("adapters", "mix", adapter, 2)
    eq(continued("continue_current").map(row => [row.kind, row.id, row.field, row.was, row.now]), [expected])
  }
})

test("an image from before stored bindings reports only real changes and keeps its words", () => {
  const request = multiPick()
  // The stored form from before items kept their bindings and tail and images kept adapter words.
  const { provenance } = fixture.media[0].attachments[0].meta
  Object.assign(provenance, { compact: 1, adapter_words: undefined })
  for (const { payload } of provenance.picks[0].items) for (const key of ["blocks", "after_positive"]) delete payload[key]
  const sameWords = () => eq([fixture.state.workbench.positive, fixture.state.workbench.negative], [request.prompt, request.negative_prompt])
  wb("open", { value: { target: "image", path: "#1" } })
  eq([continued("continue_as_it_was"), fixture.state.image.rows.filter(row => row.note)], [[], []])
  sameWords()
  wb("use_settings", { image: "#1" })
  eq(fixture.collections.workbench.stage.value.changed_picks, {})
  // An upscale stores the older image again and still does not claim that its items had no parts.
  const upscaled = ok("upscale", { image: "#1", model: "upscale-a" }, "ui").backend_task.items[0]
  for (const { payload } of hydrateProvenance(upscaled.provenance).picks[0].items) eq([payload.blocks, payload.after_positive], [null, null])
  // The adapter had other default words, and an item loses its part and tail.
  const adapter = fixture.collections.adapters.mix.value
  put("adapters", "mix", { ...adapter, default_sets: ["extra"] }, 2)
  eq(continued("continue_as_it_was").map(row => [row.id, row.field, row.was, row.now]), [["mix", "default_sets", "base", "extra"]])
  sameWords()
  const [a, b, c] = fixture.collections.slots.looks.value.items
  put("slots", "looks", { ...fixture.collections.slots.looks.value, items: [{ ...a, blocks: [], after_positive: "" }, b, c] }, 2)
  put("blocks", "fa", { ...fixture.collections.blocks.fa.value, positive: "new a" }, 2)
  eq(continued("continue_as_it_was").map(row => [row.id, row.field]), [["fa", "positive"], ["mix", "default_sets"]])
  sameWords()
  // A deleted item brings its part and tail back too.
  put("slots", "looks", { ...fixture.collections.slots.looks.value, items: [b, c], default: ["b"] }, 3)
  continued("continue_as_it_was")
  sameWords()
})

test("a deleted item stays in the second image made from an image as it was", () => {
  const request = multiPick()
  const looks = fixture.collections.slots.looks.value
  put("slots", "looks", { ...looks, items: [looks.items[0], looks.items[2]], default: ["a"] }, 2)
  for (let round = 0; round < 3; round++) {
    eq(continued("continue_as_it_was").map(row => [row.id, row.status]), [["looks=b", "deleted"]])
    const made = ok("generate", { base: "workbench" }, "ui").backend_task.items[0]
    eq([made.request.prompt, made.request.loras], [request.prompt, request.loras])
    eq(hydrateProvenance(made.provenance).picks.map(pick => [pick.path, pick.items.map(row => row.id)]), [["looks", ["a", "b", "c"]]])
    fixture.media = []
    receiptFrom(made, 1)
  }
})

test("items with one id from two slots keep their own old words", () => {
  reset()
  const save = (own, common, rev = 1) => {
    put("slots", "common", { schema: 1, id: "common", label: "Common", shared: true, selection: "multi", default: [], items: common ? [item("coat", "Common coat", common)] : [] }, rev)
    put("slots", "looks", testMount("looks", null, [item("hat", "Hat", "hat"), ...(own ? [item("coat", "Coat", own)] : [])], { selection: "multi", include_slots: ["common"], allow_none: true, default: [] }), rev)
  }
  save("red coat", "blue coat")
  put("recipes", "r", { schema: 1, id: "r", name: "R", model: "image-a", slots: [mount("looks")], defaults: {}, params: {} })
  wb("switch", { value: "r" })
  wb("set_pick", { path: "looks", value: ["coat", "common:coat"] })
  receiptFrom(ok("generate", { base: "workbench", params: { seed: 5 } }, "ui").backend_task.items[0], 1)
  save("new red", "new blue", 2)
  wb("use_settings", { image: "#1" })
  eq(fixture.state.workbench.positive, "new red, new blue")
  wb("use_old_words", { path: "looks" })
  eq(fixture.state.workbench.positive, "red coat, blue coat")
  eq([continued("continue_as_it_was").length, fixture.state.workbench.positive], [2, "red coat, blue coat"])
  // The other item with that id does not take the place of a deleted one.
  save(null, "new blue", 3)
  eq([continued("continue_as_it_was").map(row => row.status), fixture.state.workbench.positive], [["deleted", "changed"], "red coat, blue coat"])
  save(null, null, 4)
  wb("use_settings", { image: "#1" })
  const keys = fixture.collections.workbench.stage.value.orphaned_picks.map(row => row.key)
  eq(keys.length, 2)
  eq(new Set(keys).size, 2)
})

test("a part with only a background reports no change and adds its background once", () => {
  reset()
  put("blocks", "bg", { schema: 1, id: "bg", name: "Bg", kind: "scene", overlayable: true, positive: "", negative: "",
    layout: { background: "sunlit window", regions: [{ id: "r", label: "R", rect: [0, 0, 1, 1], positive: "fern", negative: "weeds" }] } })
  put("recipes", "r", { schema: 1, id: "r", name: "R", model: "image-a", prefix: { positive: "portrait" }, slots: [], defaults: {}, params: {} })
  wb("switch", { value: "r" })
  wb("add_part", { value: "bg" })
  const make = () => ok("generate", { base: "workbench", params: { seed: 5 } }, "ui").backend_task.items[0]
  const made = make()
  receiptFrom(made, 1)
  const { request } = made
  eq(request.prompt, "portrait, sunlit window, fern")
  eq(continued("continue_as_it_was"), [])
  const again = make().request
  eq([again.prompt, again.negative_prompt], [request.prompt, request.negative_prompt])
})

test("Gallery opens identical pixels by ordinal with their own recipe and retains the next image after deletion", () => {
  reset()
  const dimensions = { width: 896, height: 1152, seed: 7 }
  const first = receiptFrom({ request: dimensions, provenance: { recipe_id: "harbor", recipe_name: "Harbor" } }, 128)
  receiptFrom({ request: dimensions, provenance: { recipe_id: "ferry", recipe_name: "Ferry" } }, 129)
  fixture.media[0].attachments[0].blob_hash = first
  const rows = gallery({}).items
  eq(rows.map(row => [row.id, row.key, row.hash, row.starred, row.width, row.height]),
    [["#129", "#129", first, false, 896, 1152], ["#128", "#128", first, false, 896, 1152]])
  for (const [ref, label, prev, next] of [["#129", "Ferry", null, "#128"], ["#128", "Harbor", "#129", null]]) {
    wb("open", { value: { target: "image", path: ref, filters: {} } })
    eq(fixture.state.image.recipe_name, label)
    eq([fixture.state.image.navigation.prev, fixture.state.image.navigation.next ?? null], [prev, next])
  }
  ok("delete", { target: "images", images: ["#129"] }, "ui")
  eq(gallery({ anchor_item_key: "#129", limit: 1 }).items.map(row => row.key), ["#128"])
})

test("The library counts unused parts and filters by kind and model", () => {
  reset()
  for (const [id, kind, model] of [["used", "scene", "image-a"], ["unused", "scene", "image-a"], ["fixed", "camera", "image-b"]]) {
    ok("save", { target: "block", block: { id, name: id, kind, positive: id, model_families: [model] } })
  }
  ok("save", { target: "recipe", recipe: { name: "Recipe", sequence: [{ kind: "block", block_id: "used" }] } })
  const view = collection("parts", { kind: "scene", filter: { unused: true, model: "image-a" } })
  eq([view.total, view.items.map(row => row.id), fixture.state.counts.parts], [1, ["unused"], 3])
})

test("Negative prompt segments use their own UTF-8 cut report", () => {
  const rows = [
    { channel: "positive", byte_start: 0, byte_end: 7 },
    { channel: "negative", byte_start: 3, byte_end: 13 },
    { channel: "negative", byte_start: 15, byte_end: 21 },
  ]
  const report = { issues: [{ pointer: "/negative_prompt", kept_byte_len: 7 }] }
  eq(annotateKeptByteLen(rows, report), null)
  eq(rows.map(row => [row.truncated, row.cut_from_byte]), [[false, null], [false, 4], [true, null]])
  eq(imagePromptSegments("雪, 山", { issues: [{ pointer: "/negative_prompt", kept_byte_len: 3 }] }, "negative", 1024)[0].cut_from_byte, 3)
  eq(imagePromptSegments("雪, 山", null, "negative", 1024)[0].cut_from_byte, null)
})

test("Viewer restores UTF-8 cuts from planning after an image job completes", () => {
  reset()
  const prompt = "雪".repeat(5000)
  const negative_prompt = "山".repeat(1500)
  const promptIssues = [
    { pointer: "/prompt", kept_byte_len: 3003 },
    { pointer: "/negative_prompt", kept_byte_len: 303 },
  ]
  fixture.planIssues = [
    ...promptIssues.map(issue => ({ ...issue, severity: "warning", message: "Prompt truncated" })),
    { pointer: "/steps", kept_byte_len: 3, severity: "warning" },
    { pointer: "/prompt", kept_byte_len: -3, severity: "warning" },
    { pointer: "/negative_prompt", kept_byte_len: 1.5, severity: "warning" },
  ]
  const [item] = ok("generate", { prompt, negative_prompt, params: { seed: 7 } }).backend_task.items
  eq([item.request.prompt, item.request.negative_prompt], [prompt, negative_prompt])
  receiptFrom(clone(item), 1)
  const { result } = fixture.media[0].attachments[0].meta
  eq(result.issues, undefined)
  wb("open", { value: { target: "image", path: "#1" } })
  const { prompt_segments, negative_segments } = fixture.state.image
  for (const [segment, char, kept, limit] of [
    [prompt_segments[0], "雪", 3003, 12 * 1024],
    [negative_segments[0], "山", 303, 4 * 1024],
  ]) {
    const previewBytes = limit - limit % 3
    eq(segment.byte_end, previewBytes)
    eq(segment.cut_from_byte, kept)
    const encoded = encodeURIComponent(segment.text)
    const boundary = segment.cut_from_byte * 3
    eq(decodeURIComponent(encoded.slice(0, boundary)), char.repeat(kept / 3))
    eq(decodeURIComponent(encoded.slice(boundary)), char.repeat((previewBytes - kept) / 3 - 1) + "…")
  }
  eq(item.provenance.prompt_issues, promptIssues)
  eq(gallery({}).items[0].provenance.prompt_issues, undefined)
  result.issues = [{ pointer: "/steps", message: "clamped" }]
  const cutsFor = ordinal => {
    wb("open", { value: { target: "image", path: `#${ordinal}` } })
    const { prompt_segments, negative_segments } = fixture.state.image
    return [prompt_segments[0].cut_from_byte, negative_segments[0].cut_from_byte]
  }
  eq(cutsFor(1), [3003, 303])
  result.issues.push({ pointer: "/negative_prompt", kept_byte_len: 306 })
  eq(cutsFor(1), [3003, 306])
  result.issues.pop()
  fixture.planIssues = null
  const [upscaled] = ok("upscale", { image: "#1", model: "upscale-a", scale: 2 }, "ui").backend_task.items
  eq(upscaled.provenance.prompt_issues, promptIssues)
  receiptFrom(clone(upscaled), 2)
  eq(cutsFor(2), [3003, 303])
  const [edited] = ok("generate", { modify_of: "#1", prompt: "雪山", params: { seed: 8 } }).backend_task.items
  eq(edited.provenance.prompt_issues, undefined)
})

test("The image inspector exposes frozen words and current library differences", () => {
  reset()
  ok("save", { target: "block", block: { id: "coat", name: "Raincoat fabric", kind: "fragment", positive: "blue, glossy" } })
  ok("save", { target: "adapter", adapter: { id: "mix", file: "mix.safetensors", label: "Gown", default_scale: 0.8 } })
  ok("save", { target: "adapter", adapter: { id: "raw", file: "raw.safetensors", label: "Pose", default_scale: 1 } })
  ok("save", { target: "recipe", recipe: { name: "Harbor", sequence: [
    { kind: "block", block_id: "coat" },
    { kind: "inline", positive: "harbor", adapters: [{ file: "mix.safetensors" }, { file: "raw.safetensors" }] },
  ] } })
  const made = ok("generate", { recipe: "harbor" }).backend_task.items[0]
  receiptFrom(made, 128)
  eq(gallery({ q: "Raincoat fabric" }).items.map(item => item.key), ["#128"])
  ok("save", { target: "block", path: "coat", block: { positive: "red, glossy" } })
  ok("save", { target: "adapter", path: "mix", adapter: { default_scale: 0.7 } })
  fixture.catalog.loras = fixture.catalog.loras.filter(row => row.name !== "raw.safetensors")
  wb("open", { value: { target: "image", path: "#128" } })
  assert(fixture.state.image.prompt_segments[0].text.includes("blue, glossy"))
  eq(fixture.state.image.changed_since.length, 3)
  assert(fixture.state.image.changed_since.some(row => row.previous_value === "blue, glossy" && row.value === "red, glossy"))
  assert(fixture.state.image.changed_since.some(row => row.previous_value === "0.8" && row.value === "0.7"))
})

test("Recent changes and the image inspector show the same window around edited words", () => {
  reset()
  const common = "雪".repeat(103) + "\r\n峰"
  const tail = "谷".repeat(100)
  const before = common + "😀" + tail
  const after = common + "😃\n" + tail
  const save = positive => ok("save", { target: "block", block: {
    id: "coat", name: "Coat", kind: "fragment", positive,
  } })
  save(before)
  ok("save", { target: "recipe", recipe: { name: "Harbor", sequence: [{ kind: "block", block_id: "coat" }] } })
  receiptFrom(ok("generate", { recipe: "harbor" }).backend_task.items[0], 128)
  save(after)
  wb("open", { value: { target: "image", path: "#128" } })
  const { previous_value, value } = fixture.state.image.changed_since.find(row => row.badge === "positive")
  const recent = ok("read", { section: "changes" }).content
  for (const [line, marker] of [[previous_value, "😀"], [value, "😃↵"]]) {
    assert(line.startsWith("…") && line.endsWith("…"))
    assert(line.includes("↵峰" + marker) && !/[\r\n]/.test(line))
    assert(utf8Size(line) <= 256 && recent.includes(line))
  }
  const head = "…" + "雪".repeat(14) + "↵峰"
  const foot = "谷".repeat(16) + "…"
  eq([previous_value, value], [head + "😀" + foot, head + "😃↵" + foot])
  eq(clipDiffPair("blue", "red"), ["blue", "red"])
  const p = "a".repeat(253) + "\n"
  eq(clipDiffPair(p + "x", p + "y"), [p + "x", p + "y"])
  const [empty, only] = clipDiffPair("", "x\r\n".repeat(90))
  eq(empty, "")
  eq(only, "x↵".repeat(63) + "x…")
  eq(utf8Size(only), 256)
})

test("Continue as it was freezes recipe text while continuing with the current recipe uses its edit", () => {
  reset()
  ok("save", { target: "recipe", recipe: { name: "Harbor", prefix: { positive: "blue harbor" } } })
  const image = ok("generate", { recipe: "harbor" }).backend_task.items[0]
  receiptFrom(image, 128)
  ok("save", { target: "recipe", path: "harbor", recipe: { prefix: { positive: "red harbor" } } })
  for (const [op, expected] of [["continue_as_it_was", "blue harbor"], ["continue_current", "red harbor"]]) {
    wb(op, { image: "#128" })
    wb("prompt", { value: "a ferry" })
    const next = ok("generate", { base: "workbench" }, "ui").backend_task.items[0]
    eq(next.request.prompt, expected + ", a ferry")
    eq(next.provenance.parent_ordinal, 128)
  }
})

test("Gallery keeps deep anchors through a split receipt and resumes without skipping twins", () => {
  reset()
  const make = ordinal => receiptFrom({ request: {} }, ordinal)
  for (const ordinal of [...Array.from({ length: 218 }, (_, i) => 248 - i), 30, 29]) make(ordinal)
  fixture.media.reverse()
  // A four-slot task crosses the first-page boundary, in slot order.
  const batch = fixture.media.splice(47, 4)
  const attachments = batch.map((row, i) => ({
    ...row.attachments[0], slot: String(i), meta: { ...row.attachments[0].meta, ordinal: 149 + i },
  }))
  // Move the original ordinal owners below the batch to the now-vacant ordinals.
  for (const row of fixture.media) {
    const meta = row.attachments[0].meta
    if (meta.ordinal >= 149 && meta.ordinal <= 152) meta.ordinal += 49
  }
  fixture.media.splice(47, 0, { task_id: "four", created_ms: batch[0].created_ms, attachments })
  const newest = fixture.media.splice(fixture.media.findIndex(row => row.call_node_id === 30), 1)[0]
  newest.created_ms = 1000
  fixture.media.unshift(newest)
  attachments[2].blob_hash = attachments[1].blob_hash
  const keys = page => page.items.map(item => item.key)
  const collect = first => {
    const result = keys(first)
    let next = first.next_cursor
    while (next) {
      fixture.calls = []
      const page = gallery({ cursor: next })
      eq(fixture.calls.filter(call => call.method === "receipts.lookup").length, 0)
      assert(page.next_cursor !== next)
      result.push(...keys(page))
      next = page.next_cursor
    }
    return result
  }
  const first = gallery({})
  eq(fixture.calls.filter(call => call.method === "receipts.lookup").length, 0)
  const all = collect(first)
  eq(all.length, 220)
  eq(new Set(all).size, 220)
  eq(all[0], "#30")
  eq(all.slice(48, 52), ["#149", "#150", "#151", "#152"])
  for (const position of [50, 51, 52, 200, 201]) {
    const anchor = all[position - 1]
    fixture.calls = []
    const page = gallery({ anchor_item_key: anchor })
    eq(fixture.calls.filter(call => call.method === "receipts.lookup").length, 1)
    eq(keys(page), all.slice(0, Math.min(position, 200)))
    if (position === 201) eq(keys(gallery({ cursor: page.next_cursor }))[0], anchor)
    eq(collect(page), all)
  }
})

test("Gallery resumes after the same anchor across overlapping refreshes", () => {
  reset()
  const add = ordinal => receiptFrom({ request: {} }, ordinal)
  for (let ordinal = 132; ordinal <= 201; ordinal++) add(ordinal)

  for (const [added, firstCount, tailCount] of [
    [[], 50, 20],
    [[202, 203], 53, 19],
    [[204], 54, 19],
  ]) {
    added.forEach(add)
    const first = gallery(added.length ? { anchor_item_key: "#151" } : {})
    eq(first.items.length, firstCount)
    if (added.length) eq(first.items.at(-1).key, "#151")
    assert(first.next_cursor)
    const tail = gallery({ cursor: first.next_cursor })
    eq(tail.items.length, tailCount)
    eq(tail.items[0].key, added.length ? "#150" : "#151")
    eq(tail.items.at(-1).key, "#132")
    eq(tail.next_cursor, null)
    eq(new Set([...first.items, ...tail.items].map(item => item.key)).size, firstCount + tailCount)
  }

  for (let ordinal = 205; ordinal <= 332; ordinal++) add(ordinal)
  const capped = gallery({ anchor_item_key: "#132" })
  eq(capped.items.length, 200)
  eq(capped.items.at(-1).key, "#133")
  assert(capped.next_cursor)
  const tail = gallery({ cursor: capped.next_cursor })
  eq(tail.items.map(item => item.key), ["#132"])
  eq(tail.next_cursor, null)
})

test("Gallery retains the next older image when a deep anchor is unkept or deleted", () => {
  reset()
  for (let ordinal = 1; ordinal <= 220; ordinal++) {
    receiptFrom({ request: {} }, ordinal)
    fixture.media[0].attachments[0].pinned = true
  }
  fixture.media[50].attachments[0].pinned = false
  const anchor_item_key = "#170"
  const capture = args => gallery({ anchor_item_key, ...args })
  const unkept = capture({ kept: true })
  fixture.media.splice(50, 1)
  const deleted = capture({})
  for (const page of [unkept, deleted]) {
    eq(page.items.length, 51)
    eq(page.items.at(-1).key, "#169")
    assert(page.next_cursor)
  }
})

print(`1..${reports.length}`)
if (failures.length) throw new Error(failures.join("\n"))
