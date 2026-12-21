function* imageCatalog(optional = false) {
  try {
    const catalog = yield rpc("vf.image.catalog", {})
    return { models: catalog.models ?? [], loras: catalog.loras ?? [], loras_complete: catalog.loras_complete !== false }
  } catch (error) {
    if (!optional) throw error
    return { models: [], loras: [], loras_complete: true, error: error.message }
  }
}
function* lookupImageOptional(image, sessionUid = null) {
  if (typeof image === "number") return yield* lookupImageOptional(`#${seed(image)}`, sessionUid)
  if (typeof image !== "string") fail("Enter an image number or blob hash")
  const ordinal = /^#([1-9]\d*)$/.exec(image)
  if (!ordinal && !/^[a-f\d]{64}$/i.test(image)) fail("Use an image number such as #1284 or a blob hash")
  const selector = ordinal ? { ordinal: seed(Number(ordinal[1])) } : { blob_hash: image.toLowerCase() }
  if (sessionUid) selector.session_uid = sessionUid
  const reply = yield rpc("receipts.lookup", selector)
  if (!reply.found || !reply.attachment) return null
  const meta = reply.meta ?? reply.attachment.meta
  return { ...reply.attachment, ...meta, receipt: reply.receipt, label: meta?.ordinal ? `#${meta.ordinal}` : image }
}
function* lookupImage(image, sessionUid = null) {
  const found = yield* lookupImageOptional(image, sessionUid)
  if (!found) fail(sessionUid ? `Image '${image}' is unavailable in this chat` : `Image '${image}' is unavailable`)
  return found
}
function* lookImages(args, sessionUid) {
  if (typeof sessionUid !== "string" || !sessionUid.trim()) fail("studio.look requires an active chat session")
  if (!Array.isArray(args.images) || !args.images.length || args.images.length > 4) fail("Inspect 1 to 4 images")
  const seen = new Set()
  const attachments = []
  const lines = []
  for (const ref of args.images) {
    const image = yield* lookupImageOptional(ref, sessionUid)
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
function* resolveUpscaleLineage(image) {
  const parentOf = function* (child) {
    const ref = child.provenance?.parent_ordinal != null
      ? `#${child.provenance.parent_ordinal}` : child.provenance?.parent_blob_hash
    return ref ? yield* lookupImageOptional(ref) : null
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
function* lineageSource(image) {
  if (image.provenance?.derivation !== "upscale") return image
  const { origin } = yield* resolveUpscaleLineage(image)
  if (!origin) fail("Original image is unavailable")
  return origin
}
function* imageCount() {
  let cursor = {}
  let images = 0
  for (;;) {
    const page = yield rpc("receipts.list", { with_attachments: true, limit: 64, ...cursor })
    const rows = page.receipts
    images += rows.reduce((total, row) => total + row.attachments.filter(item => item.mime.startsWith("image/")).length, 0)
    if (rows.length < 64) return images
    const last = rows[rows.length - 1]
    cursor = { before_ms: last.created_ms, before_node_id: last.call_node_id }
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
// documents and catalog several times, so the last result is kept for those two values.
let adapterFilesMemo = null
function adapterFiles(data, catalog) {
  if (adapterFilesMemo?.data === data && adapterFilesMemo.catalog === catalog) return adapterFilesMemo.files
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
  adapterFilesMemo = { data, catalog, files }
  return files
}
// The choice menu searches label, value and badge, so one list serves every adapter picker.
function adapterChoices(files, catalog, model) {
  const usable = new Set(catalog.loras.filter(row => !model || !row.model || row.model === model).map(row => fileName(row.name ?? row.file)))
  const seen = new Set()
  const out = []
  for (const row of files) {
    if (!usable.has(row.file) || seen.has(row.file)) continue
    seen.add(row.file)
    out.push({ value: row.file, label: row.profile_label ?? row.label, badge: row.uses ?? undefined })
  }
  return out
}
function searchAdapters(files, catalog, query = "", model = null, scope = "create") {
  const q = typeof query === "string" ? query.trim().toLowerCase() : ""
  let pool
  if (scope === "files") {
    pool = [...files].sort((a, b) => byText(a.file_title, b.file_title))
  } else {
    const usable = new Set(catalog.loras.filter(row => !model || !row.model || row.model === model).map(row => fileName(row.name ?? row.file)))
    const picked = new Map()
    for (const row of files) {
      const modelOk = !model || !row.model || row.model === model
      const okDisk = row.file && usable.has(row.file) && modelOk
      const okOffline = row.registered && modelOk
      if (!okDisk && !okOffline) continue
      const dedupeKey = row.file || row.key
      const prev = picked.get(dedupeKey)
      if (!prev || (model && row.model === model && prev.model !== model)) picked.set(dedupeKey, row)
    }
    pool = [...picked.values()]
  }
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
  const more = matched.length > 50
  const out = { query: typeof query === "string" ? query : "", scope, total: matched.length, truncated: more, more, results: items }
  if (scope !== "create") out.items = items
  return out
}
function adapterRow(file, rowKind, fields) {
  return { file, key: `${file}:${rowKind}`, row_kind: rowKind, ...fields }
}

function modelLabel(model) { return model?.display_name ?? model?.name ?? model?.id }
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
function modelControls(catalog, resolved, draft, effective, defaultModel) {
  const caps = resolved.model?.image_capabilities ?? {}
  const params = resolved.params
  const choice = value => ({ value, label: value })
  const configured = models(catalog)
  const steps = effective?.steps ?? caps.steps?.fixed ?? params.steps ?? caps.steps?.default
  const cfg = effective?.cfg ?? params.cfg ?? caps.cfg?.default
  const sampler = effective?.sampler ?? params.sampler ?? caps.samplers?.[0]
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
    size: effective?.width && effective?.height ? `${effective.width} × ${effective.height}` : "",
    // Stored pixels name their preset. A size chosen as Custom stays Custom while it is edited.
    size_choice: draft.param_overrides?.size_mode === "custom" ? "Custom" : pixels ? preset?.value ?? "Custom" : params.aspect ?? "1:1",
    seed_mode: params.seed_policy === "fixed" || params.seed_policy !== "random" && params.seed != null ? "fixed" : "random",
    sampling_summary: [steps != null ? `${steps} steps` : null,
      cfg != null ? `CFG ${cfgText(cfg)}` : null, sampler].filter(Boolean).join(", "),
    supports_negative: caps.supports_negative_prompt !== false, supports_loras: caps.supports_loras !== false,
    has_cfg: caps.cfg != null && caps.cfg.min !== caps.cfg.max, has_steps: caps.steps?.fixed == null,
    has_sampler: (caps.samplers ?? []).length > 1, fixed_steps: caps.steps?.fixed,
    steps_default: caps.steps?.default, cfg_default: caps.cfg?.default == null ? null : cfgText(caps.cfg.default), sampler_default: caps.samplers?.[0],
    selected: draft.param_overrides?.model ?? "",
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
