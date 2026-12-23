function* imageCatalog(optional = false) {
  try {
    const catalog = yield rpc("vf.image.catalog", {})
    return { models: catalog.models ?? [], loras: catalog.loras ?? [], loras_complete: catalog.loras_complete !== false }
  } catch (error) {
    if (!optional) throw error
    return { models: [], loras: [], loras_complete: true, error: error.message }
  }
}
// Applies `map` to each row of an image with the values that `compactProvenance` leaves out.
function mapProvenanceDefaults(provenance, map, version) {
  // The first compact form knew no bindings and tail of an item, so its images do not say whether an item had them.
  const later = version > 1 ? { blocks: [], after_positive: "" } : {}
  const next = { ...provenance }
  if (next.picks) next.picks = next.picks.map(pick => ({
    ...map(pick, { pinned: false, modified: false, selection_label: pick.items.map(item => item.label).join(", ") }),
    items: pick.items.map(item => ({ ...map(item, { candidate_id: item.id, origin_slot_id: pick.slot_id }),
      payload: map(item.payload ?? {}, { positive: "", negative: "", loras: [], ...later }) })),
  }))
  if (next.sources) next.sources = next.sources.map(row => map(row, { route: "", channel: "positive" }))
  return next
}
// An image stored before `compact` reads back as it was written.
function hydrateProvenance(provenance) {
  if (!provenance?.compact) return provenance
  const { compact, ...stored } = provenance
  return mapProvenanceTexts(mapProvenanceDefaults(stored, (row, defaults) => ({ ...defaults, ...row }), compact),
    (value, texts) => Array.isArray(value) ? texts[value[0]].slice(value[1], value[2]) : value)
}
function hydrateImage(image) {
  const provenance = hydrateProvenance(image.meta?.provenance)
  return provenance === image.meta?.provenance ? image : { ...image, meta: { ...image.meta, provenance } }
}
// Only a person on a page reaches the images of global tasks. A chat names one of its own images or any chat image by number.
function imageScope(caller, sessionUid = null) {
  return caller === "ui" ? { include_global: true } : sessionUid ? { session_uid: sessionUid } : {}
}
function* lookupImageOptional(image, scope) {
  if (typeof image === "number") return yield* lookupImageOptional(`#${seed(image)}`, scope)
  if (typeof image !== "string") fail("Enter an image number or blob hash")
  const ordinal = /^#([1-9]\d*)$/.exec(image)
  if (!ordinal && !/^[a-f\d]{64}$/i.test(image)) fail("Use an image number such as #1284 or a blob hash")
  const selector = ordinal ? { ordinal: seed(Number(ordinal[1])) } : { blob_hash: image.toLowerCase() }
  const reply = yield rpc("receipts.lookup", { ...selector, ...scope })
  if (!reply.found || !reply.attachment) return null
  const { meta: attached, ...attachment } = reply.attachment
  const meta = reply.meta ?? attached
  return { ...attachment, ...meta, ...(meta?.provenance ? { provenance: hydrateProvenance(meta.provenance) } : {}),
    receipt: reply.receipt, label: meta?.ordinal ? `#${meta.ordinal}` : image }
}
function* lookupImage(image, scope) {
  const found = yield* lookupImageOptional(image, scope)
  if (!found) fail(scope.session_uid ? `Image '${image}' is unavailable in this chat` : `Image '${image}' is unavailable`)
  return found
}
function* lookImages(args, sessionUid) {
  if (typeof sessionUid !== "string" || !sessionUid.trim()) fail("studio.look requires an active chat session")
  if (!Array.isArray(args.images) || !args.images.length || args.images.length > 4) fail("Inspect 1 to 4 images")
  const seen = new Set()
  const attachments = []
  const lines = []
  for (const ref of args.images) {
    const image = yield* lookupImageOptional(ref, { session_uid: sessionUid })
    if (!image) fail(`Image '${ref}' is unavailable in this chat`)
    if (!image.mime?.startsWith("image/")) fail(`'${ref}' is not an image`)
    const key = image.ordinal != null ? `#${image.ordinal}` : image.blob_hash
    if (seen.has(key)) continue
    seen.add(key)
    attachments.push({ blob_hash: image.blob_hash, mime: image.mime || "image/png", audience: "model_only" })
    const effective = image.result?.effective ?? {}
    const saved = image.provenance?.frozen_request ?? {}
    const width = image.width ?? effective.width ?? image.result?.width
    const height = image.height ?? effective.height ?? image.result?.height
    const model = effective.model ?? saved.model
    const recipe = image.provenance?.recipe_name
    lines.push([image.label, width && height ? `${width}x${height}` : null, model, recipe].filter(Boolean).join(" · "))
  }
  return { content: lines.join("\n"), attachments }
}
// An upscale names its direct parent and the first generated image up its chain. A deleted link resolves to null.
function* resolveUpscaleLineage(image, scope) {
  const parentOf = function* (child) {
    const ref = child.provenance?.parent_ordinal != null
      ? `#${child.provenance.parent_ordinal}` : child.provenance?.parent_blob_hash
    return ref ? yield* lookupImageOptional(ref, scope) : null
  }
  const parent = yield* parentOf(image)
  const identity = row => row.ordinal != null ? `#${row.ordinal}` : row.blob_hash
  const seen = new Set([identity(image)])
  let origin = parent
  while (origin?.provenance?.derivation === "upscale") {
    const key = identity(origin)
    if (seen.size > 8 || seen.has(key)) return { parent, origin: null }
    seen.add(key)
    origin = yield* parentOf(origin)
  }
  return { parent, origin }
}
function* lineageSource(image, scope) {
  if (image.provenance?.derivation !== "upscale") return image
  const { origin } = yield* resolveUpscaleLineage(image, scope)
  if (!origin) fail("Original image is unavailable")
  return origin
}
function* imageCount(scope) {
  let cursor = {}
  let images = 0
  for (;;) {
    const page = yield rpc("receipts.list", { with_attachments: true, summary: true, limit: 64, ...scope, ...cursor })
    const rows = page.receipts
    images += rows.reduce((total, row) => total + row.attachments.filter(item => item.mime.startsWith("image/")).length, 0)
    if (!page.next && rows.length < 64) return images
    const last = rows[rows.length - 1]
    cursor = page.next ?? (last.task_id
      ? { before_ms: last.created_ms, before_task_id: last.task_id }
      : { before_ms: last.created_ms, before_node_id: last.call_node_id })
  }
}

function issueActions(note) {
  if (note.action === false) return { ...note, action: null }
  if (note.action) return note
  if (note.pointer === "/loras") return { ...note, action: { op: "disable_adapters", label: "Turn off adapters" } }
  if (note.pointer === "/steps" || note.pointer === "/cfg" || note.pointer === "/sampler") {
    return { ...note, action: { op: "reset_param", field: note.pointer.slice(1), label: "Use model default" } }
  }
  return note
}
function usesLabel(count) { return count ? `${count} ${count === 1 ? "use" : "uses"}` : null }
function byText(a, b) { return a < b ? -1 : a > b ? 1 : 0 }
// Every adapter file on disk or with a profile, most referenced first. One refresh reads the same
// documents and catalog several times, so the last result is kept as long as those documents.
const adapterFilesMemo = new WeakMap()
function adapterFiles(data, catalog) {
  const memo = adapterFilesMemo.get(data)
  if (memo?.catalog === catalog) return memo.files
  const incomplete = catalog.loras_complete === false
  const counts = new Map()
  for (const collection of ["slots", "recipes", "blocks", "workbench"]) for (const doc of Object.values(data[collection])) {
    eachBinding(doc.value, collection, file => counts.set(file, (counts.get(file) ?? 0) + 1))
  }
  const byFile = new Map()
  for (const row of catalog.loras) {
    const file = fileName(row.name ?? row.file)
    const list = byFile.get(file)
    if (list) list.push(row)
    else byFile.set(file, [row])
  }
  const coveredAll = new Set()
  const coveredModel = new Set()
  const files = []
  const pushRow = (file, entry, adapter, multi) => {
    const references = counts.get(file) ?? (entry.id ? counts.get(entry.id) ?? 0 : 0)
    const relink = !adapter && !incomplete && entry.last_seen_sha256
      && catalog.loras.find(row => row.sha256 === entry.last_seen_sha256)
    const model = adapter?.model ?? entry.model ?? null
    const baseKey = entry.id ?? file
    const key = multi && model ? `${baseKey}@${model}` : baseKey
    const route = entry.id != null ? `adapter:${entry.id}` : (multi && model ? `adapter:${model}:${file}` : `adapter:${file}`)
    const label = multi && model ? `${entry.label} (${model})` : entry.label
    const file_title = multi && model ? `${file} (${model})` : (file || entry.label)
    files.push({
      file, key, route, label, profile_id: entry.id ?? null, profile_label: entry.label, file_title,
      on_disk: Boolean(adapter), references, uses: usesLabel(references), registered: entry.id != null,
      missing: !adapter && !incomplete, scale: entry.default_scale ?? 1,
      recommended_scale: entry.recommended_scale ?? null, aliases: entry.aliases ?? [],
      subject_ids: entry.subject_ids ?? [], groups: entry.prompt_sets.map(set => set.label).join(", "),
      checksum_changed: Boolean(adapter && entry.last_seen_sha256 && entry.last_seen_sha256 !== adapter.sha256),
      relink: relink ? relink.name ?? relink.file : null, checksum: adapter?.sha256,
      bytes: adapter?.bytes, model, trigger_words: adapter?.trigger_words?.join(", "),
    })
  }
  for (const doc of Object.values(data.adapters)) {
    const entry = doc.value
    const file = entry.file ?? ""
    if (file) {
      if (entry.model) coveredModel.add(`${file}\0${entry.model}`)
      else coveredAll.add(file)
    }
    const rows = file ? (byFile.get(file) ?? []) : []
    const matching = entry.model ? rows.filter(r => !r.model || r.model === entry.model) : rows
    const multi = matching.length > 1 && new Set(matching.map(r => r.model ?? "")).size > 1
    for (const adapter of (multi ? matching : [matching[0] ?? null])) pushRow(file, entry, adapter, multi)
  }
  for (const [file, rows] of byFile.entries()) {
    if (coveredAll.has(file)) continue
    const uncovered = rows.filter(r => !r.model || !coveredModel.has(`${file}\0${r.model}`))
    if (!uncovered.length) continue
    const multi = rows.length > 1 && new Set(rows.map(r => r.model ?? "")).size > 1
    for (const adapter of (multi ? uncovered : [uncovered[0] ?? null])) {
      pushRow(file, profileOf(file, null, adapter).entry, adapter, multi)
    }
  }
  files.sort((a, b) => b.references - a.references || byText(a.label, b.label) || byText(a.file, b.file) || byText(a.model ?? "", b.model ?? ""))
  adapterFilesMemo.set(data, { catalog, files })
  return files
}
function searchAdapters(files, query, model, scope) {
  const q = typeof query === "string" ? query.trim().toLowerCase() : ""
  const picked = new Map()
  if (scope !== "files") for (const row of files) {
    if (model && row.model && row.model !== model || !row.on_disk && !row.registered) continue
    const id = row.file || row.key
    const previous = picked.get(id)
    if (!previous || row.model === model && previous.model !== model) picked.set(id, row)
  }
  const pool = scope === "files" ? [...files].sort((a, b) => byText(a.file_title, b.file_title)) : [...picked.values()]
  const matched = q ? pool.filter(row =>
    [row.label, row.profile_label, row.file, row.file_title, row.model, row.trigger_words, ...(row.aliases ?? [])]
      .some(field => typeof field === "string" && field.toLowerCase().includes(q)))
    : pool
  const items = matched.slice(0, 50).map(row => {
    const item = {
      file: row.file, route: row.route, label: row.profile_label ?? row.label,
      on_disk: row.on_disk, model: row.model ?? null,
    }
    if (row.key !== row.file) item.key = row.key
    if (row.file_title !== row.file) item.file_title = row.file_title
    if (row.uses != null) item.uses = row.uses
    return item
  })
  return { query: typeof query === "string" ? query : "", scope, total: matched.length, more: matched.length > 50, results: items }
}
function adapterRow(file, rowKind, fields) {
  return { file, key: `${file}:${rowKind}`, row_kind: rowKind, ...fields }
}

function upscaleWeights(catalog, params) {
  const entries = models(catalog, "upscale")
  const legacy = entries.find(model => model.id === params.upscale)
  const factor = params.upscale_scale
  if (factor == null) return legacy?.id
  const matches = model => (model?.image_capabilities?.native_scale
    ?? Number(/(?:^|[-_ ])(?:x([24])|([24])x)(?:$|[-_ ])/i.exec(modelLabel(model) ?? "")?.slice(1, 3).find(Boolean))) === factor
  return (matches(legacy) ? legacy : entries.find(matches))?.id
}
function modelLabel(model) { return model?.display_name ?? model?.name ?? model?.id }
// A recipe stores a model id. A display name resolves to its id. A blank value clears the model.
// Without a catalog the id is kept as given.
function resolveModelId(catalog, value) {
  if (value == null || String(value).trim() === "") return null
  const trimmed = String(value).trim()
  const list = catalog ? models(catalog) : []
  if (!list.length || list.some(model => model.id === trimmed)) return trimmed
  const key = trimmed.toLowerCase()
  const hits = list.filter(model => [modelLabel(model), model.display_name, model.name, model.id]
    .some(name => typeof name === "string" && name.toLowerCase() === key))
  if (hits.length === 1) return hits[0].id
  fail(`${hits.length ? "Ambiguous" : "Unknown"} model "${trimmed}". Available: ${list.map(model => model.id).join(", ")}`)
}
function cfgText(value) { return Number.isInteger(value) ? value.toFixed(1) : String(value) }
// Pixels for each aspect preset, as the image backend rounds them.
function sizePresets(caps, params) {
  const multiple = Math.max(1, caps.size_multiple ?? 1)
  const side = params.max_side ?? 1024
  return (caps.aspect_presets ?? ["1:1", "4:3", "3:4", "16:9", "9:16"]).map(aspect => {
    const [num, den] = aspect.split(":").map(Number)
    const [width, height] = num >= den ? [side, Math.floor(side * den / num)] : [Math.floor(side * num / den), side]
    return { value: aspect, width: Math.floor(width / multiple) * multiple, height: Math.floor(height / multiple) * multiple }
  })
}
function defaultModelFor(catalog, recipe) {
  const configured = models(catalog)
  const wanted = recipe.params?.model ?? recipe.model
  return wanted ? configured.find(model => model.id === wanted) : configured.find(model => model.default) ?? (configured.length === 1 ? configured[0] : null)
}
function modelControls(catalog, resolved, draft, effective, defaultModel) {
  const caps = resolved.model?.image_capabilities ?? {}
  const params = resolved.params
  const choice = value => ({ value, label: value })
  const configured = models(catalog)
  const presets = sizePresets(caps, params)
  const pixels = ["pixels", "custom"].includes(params.size_mode) || (params.size_mode == null && (params.width != null || params.height != null))
  const width = params.width ?? resolved.model?.defaults?.width ?? 1024
  const height = params.height ?? resolved.model?.defaults?.height ?? 1024
  const preset = pixels ? presets.find(row => row.width === width && row.height === height) : null
  return {
    options: [{ value: "", label: defaultModel ? `Default · ${modelLabel(defaultModel)}` : "Default" },
      ...configured.map(model => ({ value: model.id, label: modelLabel(model) }))],
    single_model: configured.length === 1 ? modelLabel(configured[0]) : null,
    upscale_options: [{ value: "", label: "Off" }, ...models(catalog, "upscale").map(model => ({ value: model.id, label: modelLabel(model) }))],
    sampler_options: (caps.samplers ?? []).map(choice), aspect_options: [...presets.map(row => ({ value: row.value, label: `${row.value} · ${row.width} × ${row.height}` })), choice("Custom")],
    width: effective?.width ?? width,
    height: effective?.height ?? height,
    size: effective?.width && effective?.height ? `${effective.width} × ${effective.height}` : "",
    // Stored pixels name their preset. A size chosen as Custom stays Custom while it is edited.
    size_choice: draft.param_overrides?.size_mode === "custom" ? "Custom" : pixels ? preset?.value ?? "Custom" : params.aspect ?? "1:1",
    supports_negative: caps.supports_negative_prompt !== false, supports_loras: caps.supports_loras !== false,
    has_cfg: caps.cfg != null && caps.cfg.min !== caps.cfg.max, has_steps: caps.steps?.fixed == null,
    has_sampler: (caps.samplers ?? []).length > 1, fixed_steps: caps.steps?.fixed,
    steps_default: caps.steps?.default, cfg_default: caps.cfg?.default == null ? null : cfgText(caps.cfg.default), sampler_default: caps.samplers?.[0],
    active: resolved.request.model ?? "Default",
    params: { count: 1, size_mode: params.width != null || params.height != null ? "pixels" : "aspect", ...params, upscale: params.upscale ?? "" },
  }
}

const SHA256_RE = /^[0-9a-f]{64}$/i
const B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
function validSha256(value) {
  return typeof value === "string" && SHA256_RE.test(value) ? value.toLowerCase() : null
}
function cleanCivitaiText(value, maxLen = 200) {
  if (typeof value !== "string") return null
  const filtered = Array.from(value, ch => {
    const cp = ch.codePointAt(0)
    return cp >= 0xd800 && cp <= 0xdfff ? "" : ch
  }).join("")
  const cleaned = filtered
    .replace(/[\u0000-\u001f\u007f-\u009f]+/gu, " ")
    .replace(/[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u{e0000}-\u{e007f}]+/gu, "")
    .replace(/\s+/gu, " ")
    .trim()
  if (!cleaned) return null
  const chars = Array.from(cleaned)
  return (chars.length > maxLen ? chars.slice(0, maxLen).join("") : cleaned).trim() || null
}
function decodeBase64Utf8(input, maxBytes = 512 * 1024) {
  if (typeof input !== "string") return null
  const clean = input.replace(/\s+/g, "")
  if (!clean) return ""
  if (clean.length % 4 !== 0 || clean.length * 3 > maxBytes * 4 + 8) return null
  const bytes = []
  for (let i = 0; i < clean.length; i += 4) {
    const a = B64_CHARS.indexOf(clean[i])
    const b = B64_CHARS.indexOf(clean[i + 1])
    const c = clean[i + 2] === "=" ? -2 : B64_CHARS.indexOf(clean[i + 2])
    const d = clean[i + 3] === "=" ? -2 : B64_CHARS.indexOf(clean[i + 3])
    if (a < 0 || b < 0 || c === -1 || d === -1 || (c === -2 && d !== -2)) return null
    if ((c === -2 || d === -2) && i + 4 < clean.length) return null
    bytes.push((a << 2) | (b >> 4))
    if (c >= 0) bytes.push(((b & 15) << 4) | (c >> 2))
    if (d >= 0) bytes.push(((c & 3) << 6) | d)
    if (bytes.length > maxBytes) return null
  }
  let out = "", i = 0
  const cont = () => (i < bytes.length && (bytes[i] & 0xc0) === 0x80 ? bytes[i++] & 0x3f : -1)
  while (i < bytes.length) {
    const b0 = bytes[i++]
    if (b0 < 0x80) { out += String.fromCharCode(b0); continue }
    if (b0 >= 0xc2 && b0 <= 0xdf) {
      const b1 = cont()
      out += b1 >= 0 ? String.fromCharCode(((b0 & 0x1f) << 6) | b1) : "\ufffd"
    } else if (b0 >= 0xe0 && b0 <= 0xef) {
      const b1 = cont(), b2 = b1 >= 0 ? cont() : -1
      const cp = ((b0 & 0x0f) << 12) | (b1 << 6) | b2
      out += b2 >= 0 && cp >= 0x800 && (cp < 0xd800 || cp > 0xdfff) ? String.fromCharCode(cp) : "\ufffd"
    } else if (b0 >= 0xf0 && b0 <= 0xf4) {
      const b1 = cont(), b2 = b1 >= 0 ? cont() : -1, b3 = b2 >= 0 ? cont() : -1
      const cp = ((b0 & 0x07) << 18) | (b1 << 12) | (b2 << 6) | b3
      if (b3 >= 0 && cp >= 0x10000 && cp <= 0x10ffff) {
        const s = cp - 0x10000
        out += String.fromCharCode(0xd800 | (s >> 10), 0xdc00 | (s & 0x3ff))
      } else out += "\ufffd"
    } else out += "\ufffd"
  }
  return out
}
function civitaiErrorMessage(error) {
  const message = String(error?.message ?? error ?? "").toLowerCase()
  if (message.includes("denied") || message.includes("protected") || message.includes("rebinding")) {
    return "Network access to civitai.com is blocked."
  }
  if (message.includes("size_limit")) return "Civitai response was too large."
  if (message.includes("concurrency")) return "Too many network requests. Try again."
  if (message.includes("timeout") || message.includes("timed out")) return "Civitai lookup timed out. Try again."
  return "Civitai lookup failed. Check network access and try again."
}
function parseCivitaiResponse(response) {
  const status = Number(response?.status)
  if (status === 404) return { stage: "not_found", message: "No match found on Civitai for this checksum." }
  if (!Number.isFinite(status) || status < 200 || status >= 300) {
    return { stage: "error", message: status === 429 ? "Civitai rate limit reached. Try again later." : `Civitai returned HTTP ${Number.isFinite(status) ? status : "error"}.` }
  }
  const textBody = decodeBase64Utf8(response?.body_base64)
  if (textBody == null) return { stage: "error", message: "Civitai returned an unreadable response." }
  let parsed
  try { parsed = JSON.parse(textBody) } catch { return { stage: "error", message: "Civitai returned an unreadable response." } }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { stage: "error", message: "Civitai returned an unreadable response." }
  }
  const model_name = cleanCivitaiText(parsed.model?.name, 160)
  const version_name = cleanCivitaiText(parsed.name, 160)
  const base_model = cleanCivitaiText(parsed.baseModel, 80)
  const words = []
  const seen = new Set()
  if (Array.isArray(parsed.trainedWords)) {
    for (const item of parsed.trainedWords) {
      if (words.length >= 32) break
      const word = cleanCivitaiText(item, 200)
      if (!word) continue
      const key = word.toLowerCase()
      if (seen.has(key)) continue
      seen.add(key)
      words.push(word)
    }
  }
  const trigger_words = words.length ? words.join(", ") : null
  if (!model_name && !version_name && !base_model && !trigger_words) {
    return { stage: "not_found", message: "No match found on Civitai for this checksum." }
  }
  return { stage: "result", model_name, version_name, base_model, trigger_words, trained_words: words }
}
function resolveAdapterLibrary(data, catalog, path) {
  const files = adapterFiles(data, catalog)
  let library = files.find(item => item.profile_id === path || item.key === path || item.route === `adapter:${path}`)
  let file = library?.file
  if (!library) {
    const { path: basePath, model: pathModel } = splitAdapterPath(catalog, path)
    let row
    try { row = assetPath(data, basePath, "adapter") } catch (error) {
      if (error.message.startsWith("Ambiguous")) throw error
    }
    file = row?.doc.value.file ?? basePath
    library = (row?.id ? files.find(item => item.profile_id === row.id) : null)
      ?? files.find(item => item.file === file && (!pathModel || item.model === pathModel))
      ?? files.find(item => item.file === file)
  }
  return { library, file: file ?? "" }
}
function lookupMatchesAdapter(library, sha256) {
  return Boolean(adapterLookup && library && sha256
    && adapterLookup.file === library.file
    && (adapterLookup.model ?? null) === (library.model ?? null)
    && adapterLookup.sha256 === sha256)
}
function isMissingAsset(error) {
  return typeof error?.message === "string" && /^(Unknown |Missing |Slot '|Adapter '|Image ')/.test(error.message)
}

const DETAIL_FIELDS = {
  recipe: ["model", "subject_ids"],
  block: ["positive", "negative", "subject_ids", "model_families"],
  slot: ["selection", "default", "allow_none", "none_label", "subject_ids", "model_families", "include_slots"],
  adapter: ["aliases", "subject_ids", "default_scale", "recommended_scale"],
  subject: ["series", "aliases"],
}
// Fields each studio.save target accepts. Any other key fails instead of being dropped.
const SAVE_FIELDS = {
  recipe: ["id", "name", "model", "sequence", "prefix", "slots", "defaults", "params", "suffix_positive", "suppress_slots", "subject_ids", "draft"],
  block: ["id", "name", "overlayable", "kind", "position", "positive", "negative", "sequence", "slots", "defaults", "adapters", "loras", "layout", "subject_ids", "model_families"],
  slot: ["id", "label", "shared", "selection", "allow_none", "none_label", "model_families", "default", "include_slots", "auto_attach", "subject_ids", "items", "move_item"],
  item: ["id", "label", "positive", "negative", "blocks", "after_positive", "loras", "slots", "index"],
  adapter: ["id", "file", "label", "model", "default_scale", "recommended_scale", "aliases", "subject_ids", "prompt_sets", "default_sets", "acknowledge_sha256", "relink_to"],
  subject: ["id", "name", "series", "aliases"],
}
// Fields of the objects nested in a saved asset.
const MOUNT_FIELDS = ["slot_id", "mount_id", "label", "allow_none", "none_label", "default", "after_prompt", "pinned"]
const NESTED_FIELDS = {
  "slot mount": MOUNT_FIELDS, "inline slot": [...SAVE_FIELDS.slot, "mount_id", "pinned", "after_prompt"],
  prefix: ["positive", "negative", "loras"], "word group": ["id", "label", "positive", "negative"],
  "adapter binding": ["file", "scale", "use_sets", "weights", "enabled"],
}
function rejectUnknownKeys(input, allowed, label) {
  if (input == null || typeof input !== "object" || Array.isArray(input)) fail(`${label} must be an object`)
  const unknown = Object.keys(input).filter(key => !allowed.includes(key))
  if (unknown.length) fail(`Unknown ${label} field(s): ${unknown.join(", ")}. Allowed: ${allowed.join(", ")}`)
}
function rejectUnknownEntries(list, label) {
  if (Array.isArray(list)) for (const entry of list) rejectUnknownKeys(entry, NESTED_FIELDS[label], label)
}
// A recipe or part with a sequence keeps its words and slots there, so the older fields stay empty.
// Passing an older field as empty is allowed, so a caller can clear it while it adds a sequence.
function reconcileSequence(input, asset, label, cleared) {
  if (!Array.isArray(asset.sequence)) return
  const keys = Object.keys(cleared)
  if (keys.some(key => owns(input, key) && !same(input[key], cleared[key]))) {
    fail(`${label} with sequence cannot set ${keys.slice(0, -1).join(", ")} or ${keys.at(-1)}. Edit sequence entries instead`)
  }
  Object.assign(asset, cleared)
}
function orderLines(data, nodes, asset) {
  return orderProjection(data, nodes, asset).map(row => `  ${row.label}${row.value ? `: ${row.value}` : ""}`)
}
// One edit of one detail field. A slot shown in every recipe needs None as its default, so that edit waits.
function* editDetailField(data, args, caller) {
  const { target, field } = args
  detailErrors = null
  let value = field === "aliases" && typeof args.value === "string"
    ? args.value.split(",").map(alias => alias.trim()).filter(Boolean) : args.value
  let asset
  let saveAt = args.id
  try { asset = assetPath(data, args.id, target).doc.value } catch (error) {
    if (target !== "adapter" || error.message.startsWith("Ambiguous")) throw error
    // A file without a profile gets one for its own model, so a same-named file of another model stays apart.
    const { library, file } = resolveAdapterLibrary(data, yield* imageCatalog(true), args.id)
    asset = { file, ...(library?.model ? { model: library.model } : {}) }
    saveAt = library?.key ?? args.id
  }
  let patch
  if (field === "name") patch = { [["recipe", "block", "subject"].includes(target) ? "name" : "label"]: value }
  else if (field === "show_in_create" && target === "block") patch = { overlayable: Boolean(value) }
  else if (field === "everywhere" && target === "recipe") {
    const hidden = new Set(asset.suppress_slots ?? [])
    if (value) hidden.delete(args.path)
    else hidden.add(args.path)
    patch = { suppress_slots: [...hidden] }
  } else if (field === "show_everywhere" && target === "slot") {
    if (value && ((asset.default ?? []).length || asset.allow_none === false)) {
      detailErrors = { route: `slot:${asset.id}`, errors: ["A slot shown in every recipe must default to None."] }
      yield* detail(data, { target, path: asset.id }, yield* imageCatalog(true))
      return { content: detailErrors.errors[0] }
    }
    patch = { auto_attach: value ? { scope: "all", model_families: asset.model_families ?? [], default_none: true } : null }
  } else if ((DETAIL_FIELDS[target] ?? []).includes(field)) {
    patch = { [field]: value }
    if (field === "model_families" && asset.auto_attach) patch.auto_attach = { ...asset.auto_attach, model_families: value }
  } else fail("Choose an editable field")
  if (field === "default" && !Array.isArray(value)) patch.default = value ? [value] : []
  if (target === "adapter") Object.assign(patch, { file: asset.file }, asset.id == null && asset.model ? { model: asset.model } : {})
  return yield* saveTool(data, { target, path: saveAt, [target]: patch }, caller)
}

// Values the detail page reads that come from more than one asset.
function detailExtras(data, catalog, value) {
  const groups = value.target === "subject"
    ? [["Recipes", "recipes"], ["Parts", "parts"], ["Shared slots", "slots"], ["Adapters", "adapters"]]
    : [["Used by", "recipes"], ["Used by", "parts"], ["Used by", "slots"]]
  const self = value.target === "slot" ? data.slots[value.key]?.value : null
  const includedBy = self && Object.values(data.slots).some(doc => (doc.value.include_slots ?? []).includes(self.id))
  return {
    link_rows: groups.flatMap(([group, key]) => (value.links?.[key] ?? []).map((link, index) => ({ ...link, group, key: `${key}:${index}` }))),
    family_options: [...new Set(models(catalog).map(model => model.family).filter(Boolean))].map(family => ({ value: family, label: family })),
    also_offers_options: self ? documents(data, "slots").filter(row => (self.include_slots ?? []).includes(row.id) || (!includedBy
      && row.id !== self.id && row.doc.value.shared && !(row.doc.value.include_slots ?? []).length)).map(row => ({ value: row.id, label: row.label })) : [],
    aliases_text: (value.fields?.aliases ?? []).join(", "),
    sampling: Object.entries(value.target === "recipe" ? value.asset?.params ?? {} : {}).map(([key, param]) => `${key} ${param}`).join(" · "),
    errors: detailErrors && detailErrors.route === value.route ? detailErrors.errors : [],
    more: value.target !== "adapter" || Boolean(value.checksum || value.trigger_words || value.civitai_eligible || value.relink || value.checksum_changed || value.catalog_incomplete),
    order: value.order ?? [], everywhere: value.everywhere ?? [],
    region_rows: (value.regions ?? []).flatMap(region => [{ ...region, key: region.id, kind: "region" }, { key: `${region.id}:area`, kind: "area", area: region.area }]),
    set_rows: (value.target === "adapter" ? value.sets ?? [] : []).map(set => ({ ...set, default: (value.asset?.default_sets ?? []).includes(set.id) })),
  }
}

// A source of an old image shows the words it had then. Its state says whether the source differs now.
function frozenProjection(data, image) {
  const provenance = image.provenance ?? {}
  const recipe = data.recipes?.[provenance.recipe_id]?.value
  const inline = new Set(recipe ? recipeSequence(recipe).filter(node => node.kind === "inline").map(node => node.positive ?? "") : [])
  const stateOf = source => {
    const [kind, id = ""] = source.route.split(/:(.*)/s)
    if (kind === "recipe") return !recipe ? "deleted" : inline.has(source.text) ? "" : "changed"
    if (kind === "block") {
      const block = data.blocks?.[id]?.value
      return !block ? "deleted" : source.region || !source.label.startsWith("Part · ") || (block.positive ?? "") === source.text ? "" : "changed"
    }
    if (kind === "item") {
      const [slotId, itemId] = id.split("=")
      const item = data.slots?.[slotId]?.value.items.find(item => item.id === itemId)
      return !item ? "deleted" : (item.positive ?? "") === source.text ? "" : "changed"
    }
    const profile = kind === "adapter" && data.adapters?.[id]?.value
    return !profile || profile.prompt_sets.some(set => set.positive === source.text) ? "" : "changed"
  }
  return (provenance.sources ?? []).filter(source => source.channel === "positive").map((source, index) => ({
    key: `source:${index}`, label: source.label, text: clipText(source.text.split("\n")[0], 512), state: stateOf(source),
  }))
}

// Recipe adapters live on the recipe's first text row once it has an order.
function recipeAdapterNode(recipe) {
  if (!Array.isArray(recipe.sequence)) return recipe.prefix ?? {}
  return recipe.sequence.find(node => node.kind === "inline" && node.id === "prefix") ?? recipe.sequence.find(node => node.kind === "inline") ?? {}
}
function recipeAdapterPatch(recipe, loras) {
  if (!Array.isArray(recipe.sequence)) return { prefix: { ...recipe.prefix, loras } }
  const host = recipeAdapterNode(recipe)
  return { sequence: host.kind ? recipe.sequence.map(node => node === host ? { ...node, adapters: loras } : node)
    : [{ kind: "inline", id: "prefix", label: "Recipe", positive: "", adapters: loras }, ...recipe.sequence] }
}
// Removing a slot from a part drops the defaults that pointed into it.
function pruneBlockDefaults(mutation) {
  for (const edit of mutation.edits.values()) {
    const block = edit.collection === "blocks" ? edit.value : null
    if (!block?.defaults) continue
    const paths = new Set(blockSlotPaths(mutation.data, block).map(row => row.key))
    const defaults = Object.fromEntries(Object.entries(block.defaults).filter(([path]) => paths.has(path)))
    if (!same(defaults, block.defaults)) mutation.set("blocks", block.id, { ...block, defaults })
  }
}
