let olderGallery = null
let galleryFilters = { kept: false, recipe: "", model: "", query: "", adapter: "" }
const gallerySelection = new Map()
const galleryDismissed = new Set()

function galleryFiltersActive(filters) {
  return Boolean(filters.kept || filters.recipe || filters.model || filters.query || filters.adapter)
}
function safeFileName(raw) {
  if (typeof raw !== "string" || !raw.trim()) return ""
  try { return fileName(raw) } catch { return raw.trim() }
}
function imageAdapters(image) {
  const meta = image.meta ?? image
  const result = meta?.result ?? {}
  const prov = meta?.provenance ?? {}
  const list = prov.adapters?.length ? prov.adapters : (result.loras?.length ? result.loras : (prov.frozen_request?.loras ?? []))
  return list.map(item => ({
    file: safeFileName(item.path ?? item.name ?? item.file ?? ""),
    name: safeFileName(item.name ?? item.path ?? item.file ?? ""),
  }))
}
function imageMatchesAdapter(image, adapter) {
  if (!adapter) return true
  const target = safeFileName(adapter)
  return imageAdapters(image).some(item => item.file === target || item.name === target)
}
function imageMatchesQuery(image, query) {
  const q = (query ?? "").trim().toLowerCase()
  if (!q) return true
  const meta = image.meta ?? image
  const prov = meta?.provenance ?? {}
  const effective = meta?.result?.effective ?? {}
  const saved = prov.frozen_request ?? {}
  const haystack = [
    effective.prompt, saved.prompt, effective.negative_prompt, saved.negative_prompt,
    prov.recipe_name, prov.cell_label, effective.model, saved.model,
    ...imageAdapters(image).flatMap(item => [item.file, item.name]),
  ].filter(Boolean).join("\n").toLowerCase()
  return haystack.includes(q)
}

function dismissedIdsFrom(data) {
  const ids = data?.workbench?.gallery_dismissed?.value?.ids
  return Array.isArray(ids) ? ids.filter(id => Number.isSafeInteger(id) && id >= 1) : []
}
function syncDismissed(data) {
  galleryDismissed.clear()
  for (const id of dismissedIdsFrom(data)) galleryDismissed.add(id)
}
function withDismissed(state) {
  return galleryDismissed.size ? { ...state, dismissed_keys: `|${[...galleryDismissed].join("|")}|` } : state
}

function* publishGallerySelection() {
  const images = [...gallerySelection.values()]
  const isProtected = images.some(image => image.pinned)
  const hints = []
  if (isProtected) hints.push("Kept images cannot be deleted. Unkeep them first.")
  if (images.length > 4) hints.push("Discuss and compare take up to 4 images.")
  if (images.length > MAX_IMAGES) hints.push("Upscale takes up to 16 images.")
  yield rpc("state.publish", { entity_id: "gallery_selection", state: {
    ordinals: images.map(image => image.ordinal),
    refs: images.map(image => `#${image.ordinal}`),
    ordinal_keys: `|${images.map(image => image.ordinal).join("|")}|`,
    ordinals_text: images.map(image => `#${image.ordinal}`).join(" "),
    hashes: images.map(image => image.blob_hash),
    labels: images.map(image => image.provenance?.cell_label ? `${image.label} / ${image.provenance.cell_label}` : image.label),
    protected: isProtected,
    note: hints.join(" "),
  } })
}

function galleryAttachment(image, row) {
  return { ...image, receipt: {
    call_node_id: row.call_node_id, session_uid: row.session_uid, branch_id: row.branch_id,
    summary: { session_title: row.summary?.session_title ?? null },
  }, meta: {
    ...image.meta, provenance: { ...image.meta?.provenance,
      picks: (image.meta?.provenance?.picks ?? []).map(pick => ({ ...pick,
        selection_label: pick.selection_label ?? (pick.items.map(item => item.label).join(", ") || "None"),
      })),
    },
  } }
}

function compactGalleryAttachment({ meta, ...image }) {
  return { ...image, meta: { ordinal: meta.ordinal,
    result: meta.result,
    provenance: { ...meta.provenance, picks: meta.provenance.picks.map(pick => ({
        path: pick.path, slot_label: pick.slot_label, depth: pick.depth, pinned: pick.pinned,
        selection_label: pick.selection_label,
      })),
    },
  } }
}

function* galleryPage(cursor, filters = galleryFilters, liveCount = null) {
  const limit = 16
  if (cursor && (!Number.isSafeInteger(cursor.before_ms) || !Number.isSafeInteger(cursor.before_node_id))) {
    fail("The gallery cursor is unavailable")
  }
  const { kept, recipe, model, query, adapter } = filters
  const active = galleryFiltersActive(filters)
  let state = { ...filters, images: [], next: null }
  // Search a bounded window even when a filter matches no recent receipts.
  scan: for (let page = 0; page < 16; page++) {
    const { receipts } = yield rpc("receipts.list", {
      ...cursor, with_attachments: true, pinned_only: kept, limit,
    })
    for (const [index, row] of receipts.entries()) {
      const next = { before_ms: row.created_ms, before_node_id: row.call_node_id }
      const matches = row.attachments.filter(image => image.mime.startsWith("image/") &&
        (!recipe || image.meta?.provenance?.recipe_id === recipe) &&
        (!model || (image.meta?.result?.effective?.model ?? image.meta?.provenance?.frozen_request?.model) === model) &&
        imageMatchesAdapter(image, adapter) &&
        imageMatchesQuery(image, query))
      const images = matches.map(image => galleryAttachment(image, row))
      let batch = [...state.images, ...images]
      if (utf8Size(JSON.stringify({ ...state, images: batch, next })) > 64 * 1024) {
        if (state.images.length) break scan
        batch = images.map(compactGalleryAttachment)
        if (utf8Size(JSON.stringify({ ...state, images: batch, next })) > 64 * 1024) fail("Older receipt is too large to display")
      }
      cursor = next
      state = { ...state, images: batch, next: receipts.length < limit && index === receipts.length - 1 ? null : next }
    }
    if (receipts.length < limit) {
      state.next = null
      break
    }
    if (state.images.length || !active || (kept && !recipe && !model && !query && !adapter)) break
  }
  if (liveCount != null) {
    state.live_count = liveCount
    state.total_count = liveCount + state.images.length
  }
  state = withDismissed(state)
  yield rpc("state.publish", { entity_id: "gallery", state })
  olderGallery = state
  const count = state.images.length
  return { content: count ? `Loaded ${count} images` : "No images found" }
}

function* editGallery(args, caller = "ui") {
  if (args.op === "gallery_dismiss") {
    const id = integer(args.value, 1, Number.MAX_SAFE_INTEGER, "Receipt id")
    yield* withCasRetry(function* (data) {
      const ids = dismissedIdsFrom(data).filter(existing => existing !== id)
      ids.push(id)
      const trimmed = ids.slice(-64)
      const mutation = new Mutation(data)
      mutation.set("workbench", "gallery_dismissed", { schema: 1, ids: trimmed })
      yield* commit(mutation, { lines: ["Dismissed"] }, caller, false)
      syncDismissed(data)
      const state = withDismissed(olderGallery ?? galleryFilters)
      if (olderGallery) olderGallery = state
      yield rpc("state.publish", { entity_id: "gallery", state })
      return { content: "Dismissed" }
    })
    return { content: "Dismissed" }
  }
  if (args.op === "gallery_more") {
    if (!args.value) fail("The gallery cursor is unavailable")
    const count = args.count == null ? null : integer(args.count, 0, 1024, "Recent image count")
    return yield* galleryPage(args.value, galleryFilters, count)
  }
  if (args.op === "gallery_filter") {
    if (!(args.field === "kept" && typeof args.value === "boolean"
      || ["recipe", "model", "query", "adapter"].includes(args.field) && typeof args.value === "string")) fail("Choose a gallery filter")
    const filters = { ...galleryFilters, [args.field]: args.value }
    let reply
    if (galleryFiltersActive(filters)) reply = yield* galleryPage(null, filters)
    else {
      yield rpc("state.publish", { entity_id: "gallery", state: withDismissed(filters) })
      olderGallery = null
      reply = { content: "Showing all images" }
    }
    galleryFilters = filters
    gallerySelection.clear()
    yield* publishGallerySelection()
    return reply
  }
  if (args.op === "gallery_clear") {
    gallerySelection.clear()
  } else if (args.op === "gallery_select") {
    const ordinal = integer(args.value, 1, Number.MAX_SAFE_INTEGER, "Image number")
    if (gallerySelection.has(ordinal)) gallerySelection.delete(ordinal)
    else {
      if (gallerySelection.size === 64) fail("Select up to 64 images")
      const image = yield* lookupImage(`#${ordinal}`)
      if (!image.mime.startsWith("image/")) fail("Select an image")
      gallerySelection.set(ordinal, image)
    }
  } else fail("Choose a gallery action")
  yield* publishGallerySelection()
  return { content: `${gallerySelection.size} selected` }
}

function* workbenchProjection(data, catalog) {
  const recipe = activeRecipe(data)
  const draft = draftFor(data, recipe.id)
  let resolved
  let report
  let length = 0
  try {
    resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
    const generated = generationItems(data, catalog, recipe, draft, Math.random, true)
    length = generated.cells.length
    report = yield* planItems(generated)
  } catch (error) {
    report = { valid: false, reports: [], issues: [issue(error.message, "", "error")] }
    resolved ??= { request: {}, params: {}, active: [], adapters: [], slot_rows: [{ key: "prompt", row_kind: "prompt" }], build: [] }
  }
  let issues = report.issues.map(issueActions)
  if (catalog.error) issues = [issue(catalog.error, "", "error"), ...issues]
  const effective = report.reports[0]?.effective
  const defaultId = recipe.params?.model ?? recipe.model ?? models(catalog).find(model => model.default)?.id
    ?? (models(catalog).length === 1 ? models(catalog)[0].id : undefined)
  const controls = modelControls(catalog, resolved, draft, effective, models(catalog).find(model => model.id === defaultId))
  const choice = value => ({ value, label: value })
  const varyTargets = [
    ...resolved.active.filter(slot => !slot.pinned).map(slot => ({ value: slot.key, label: slot.path })),
    ...resolved.adapters.filter(adapter => adapter.enabled && adapter.scale !== 0)
      .map(adapter => ({ value: `adapter:${adapter.file}`, label: adapter.label })),
    ...SWEEP_PARAMETERS.map(parameter => ({ value: parameter, label: parameter === "cfg" ? "CFG" : parameter[0].toUpperCase() + parameter.slice(1) })),
  ]
  const selectedTarget = draft.vary?.target
  controls.vary_placeholder = selectedTarget === "prompt"
    ? "2 to 16 prompts separated by |"
    : "2 to 16 comma-separated values"
  const varyOptions = resolved.active.find(slot => slot.key === selectedTarget)?.options
    ?? (selectedTarget === "model" ? models(catalog).map(model => choice(model.id))
      : selectedTarget === "sampler" ? controls.sampler_options : [])
  const blockers = issues.filter(note => note.severity === "error")
  const blocked = blockers.length
  const showNotes = issues.length > 1 || issues.length === 1 && blockers[0]?.message !== EMPTY_PROMPT_MESSAGE
  const summary = blocked === 1 ? blockers[0].message : blocked > 1 ? `${blocked} problems`
    : `${length} ${length === 1 ? "image" : "images"}`
  const detail = [
    effective?.width && effective?.height ? `${effective.width} × ${effective.height}` : null,
    report.peak_bytes ? `${(report.peak_bytes / 1e9).toFixed(1)} GB peak` : null,
    effective?.prompt_tokens != null ? `${effective.prompt_tokens} tokens` : null,
  ].filter(Boolean)
  const adaptersModified = Object.keys(draft.adapter_overrides ?? {}).length > 0
  const adapterRows = resolved.adapters.flatMap(row => {
    const { file, label, enabled, scale, modified, sources, prompt_sets, active_sets } = row
    const rows = [adapterRow(file, "controls", { label, enabled, scale, modified })]
    if (sources.length) rows.push(adapterRow(file, "sources", {
      source_summary: sources.map(source => source.label.replaceAll(" · ", " / ")).join(", "),
    }))
    if (prompt_sets.length) rows.push(adapterRow(file, "words", {
      active_sets, set_options: prompt_sets.map(set => ({ value: set.id, label: set.label })),
    }))
    return rows
  })
  return {
    recipe_id: recipe.id ?? "-untitled", recipe_name: recipe.name,
    modified: Object.keys(draft.picks ?? {}).length > 0 || Object.keys(draft.param_overrides ?? {}).length > 0
      || adaptersModified,
    adapters_modified: adaptersModified,
    draft: {
      mode: draft.mode, locked_from_image: draft.locked_from_image,
      run_positive: draft.run_positive, run_negative: draft.run_negative,
      param_overrides: draft.param_overrides, vary: draft.vary,
    },
    controls, adapter_rows: adapterRows,
    catalog_incomplete: catalog.loras_complete === false,
    slot_rows: resolved.slot_rows, build: resolved.build.map((row, index) => ({
      ...row, key: `word-${index}`, badge: row.badge ?? (row.deduped ? "duplicate" : row.pinned ? "pinned" : null),
    })),
    positive: resolved.request.prompt, negative: resolved.request.negative_prompt,
    vary_targets: varyTargets, vary_options: varyOptions, vary_values: draft.vary?.values?.map(String) ?? [],
    vary_text: draft.vary?.values?.join(selectedTarget === "prompt" ? " | " : ", ") ?? "",
    compare_count: draft.vary?.values?.length ? `${draft.vary.values.length} images` : "",
    compare_seed: selectedTarget !== "seed" ? resolved.request.seed ?? draft.compare_seed : null,
    build_summary: [effective?.prompt_tokens != null ? `${effective.prompt_tokens} tokens` : null,
      `${resolved.build.length} parts`].filter(Boolean).join("    "),
    adapters_summary: resolved.adapters.filter(row => row.enabled).map(row => `${row.label}  ${row.scale}`).join(", "),
    fixed_message: controls.fixed_steps == null ? null : `Fixed at ${controls.fixed_steps} steps`,
    summary, detail, issues, show_notes: showNotes, ready: report.valid && !catalog.error, length,
    generate_label: `Generate${length > 1 ? ` ${length}` : ""}`, primary_issue: issues[0] ?? null,
  }
}
function pickersProjection(data, catalog) {
  const recipeDocs = documents(data, "recipes")
  const files = adapterFiles(data, catalog)
  const galleryAdapters = new Map()
  for (const row of files) {
    if (row.references <= 0 && (!galleryFilters.adapter || row.file !== galleryFilters.adapter)) continue
    if (galleryAdapters.has(row.file)) continue
    if (galleryAdapters.size >= 200) break
    const entry = { value: row.file, label: row.profile_label ?? row.label }
    if (row.uses) entry.badge = row.uses
    galleryAdapters.set(row.file, entry)
  }
  if (galleryFilters.adapter && !galleryAdapters.has(galleryFilters.adapter)) {
    galleryAdapters.set(galleryFilters.adapter, { value: galleryFilters.adapter, label: galleryFilters.adapter })
  }
  return {
    recipes: [{ value: "-untitled", label: "Untitled" }, ...recipeDocs.map(row => {
      const entry = { value: row.id, label: row.label }
      if (row.doc.value.model) entry.badge = row.doc.value.model
      return entry
    })],
    gallery_recipes: [{ value: "", label: "All recipes" }, ...recipeDocs.map(row => ({ value: row.id, label: row.label }))],
    gallery_models: [{ value: "", label: "All models" }, ...models(catalog).map(model => ({ value: model.id, label: modelLabel(model) }))],
    gallery_adapters: [{ value: "", label: "All adapters" }, ...galleryAdapters.values()],
  }
}
function libraryProjection(data, catalog) {
  const countLabel = (count, unit) => `${count} ${unit}${count === 1 ? "" : "s"}`
  const files = adapterFiles(data, catalog)
  return {
    recipes: documents(data, "recipes").map(({ id, label, doc: { value } }) => ({
      key: id, label, count: countLabel(value.slots.length, "slot"),
    })),
    slots: documents(data, "slots").filter(row => row.doc.value.shared).map(({ id, label, doc: { value } }) => ({
      key: id, label, count: countLabel(value.items.length, "item"),
    })),
    adapters: files.filter(row => row.references > 0 || row.registered).slice(0, 40)
      .map(({ key, file, route, label, uses, missing, relink }) => ({
        key, file, route, label, uses, missing, relink,
      })),
    adapter_total: files.length,
    catalog_incomplete: catalog.loras_complete === false,
  }
}
let adapterSearchState = { create: "", detail: "", files: "" }
function* publishAdapterSearch(data, catalog, opts = {}) {
  const scope = opts.scope ?? null
  if (scope && Object.prototype.hasOwnProperty.call(adapterSearchState, scope) && opts.query != null) {
    adapterSearchState = { ...adapterSearchState, [scope]: typeof opts.query === "string" ? opts.query : "" }
  }
  const files = adapterFiles(data, catalog)
  const recipe = activeRecipe(data)
  const draft = draftFor(data, recipe.id)
  const createModel = draft.param_overrides?.model ?? recipe.params?.model ?? recipe.model
    ?? models(catalog).find(m => m.default)?.id ?? (models(catalog).length === 1 ? models(catalog)[0].id : null)
  const detailModel = shownDetail?.target === "recipe" ? (data.recipes[shownDetail.path]?.value?.model ?? null) : null
  const state = {
    create: searchAdapters(files, catalog, adapterSearchState.create, createModel, "create"),
    detail: searchAdapters(files, catalog, adapterSearchState.detail, detailModel, "detail"),
    files: searchAdapters(files, catalog, adapterSearchState.files, null, "files"),
  }
  yield rpc("state.publish", { entity_id: "adapter_search", state })
  return scope ? state[scope] : state
}
function changeText(payload) {
  return (payload.diff_lines ?? []).filter(line => !line.startsWith("~ ")).join("\n").replaceAll(" · ", ": ")
}

function* refreshViews() {
  const data = yield* assets()
  const catalog = yield* imageCatalog(true)
  const workbench = yield* workbenchProjection(data, catalog)
  yield rpc("state.publish", { entity_id: "workbench", state: workbench })
  yield rpc("state.publish", { entity_id: "pickers", state: pickersProjection(data, catalog) })
  yield rpc("state.publish", { entity_id: "library", state: libraryProjection(data, catalog) })
  yield* publishAdapterSearch(data, catalog)
  const records = yield* readRecords()
  const undone = new Set(records.filter(row => row.payload.type === "undone").map(row => row.payload.undone_of))
  const changes = records.filter(row => row.payload.type === "change").map(row => ({
    id: row.id, path: row.payload.path, caller: row.payload.caller === "ui" ? "You" : "Agent",
    diff: changeText(row.payload),
    undo_available: !row.payload.undo_unavailable && !undone.has(row.id), undone: undone.has(row.id),
  }))
  yield rpc("state.publish", { entity_id: "changes", state: changes })
  syncDismissed(data)
  if (galleryDismissed.size > 0) {
    const state = withDismissed(olderGallery ?? galleryFilters)
    if (olderGallery) olderGallery = state
    yield rpc("state.publish", { entity_id: "gallery", state })
  }
  if (!autoSelect && shownDetail) {
    try { yield* detail(data, shownDetail, catalog) } catch (error) {
      if (!isMissingAsset(error)) throw error
      shownDetail = null
      autoSelect = !selectedChange
    }
  }
  if (autoSelect) yield* selectDefault(data, changes, catalog)
}
// Two-column Library opens on the recipe loaded in Create, else the first recipe, else Recent changes.
// The flag lets a single column ignore it, so a phone does not open a page by itself.
function* selectDefault(data, changes, catalog) {
  const active = data.workbench.active?.value?.recipe_id
  const recipe = active != null && data.recipes[active] ? active : documents(data, "recipes")[0]?.id
  if (recipe != null) return yield* detail(data, { target: "recipe", path: recipe, auto: true }, catalog)
  shownDetail = null
  adapterLookup = null
  selectedChange = changes.length > 0
  yield rpc("state.publish", { entity_id: "detail", state: {} })
  yield rpc("state.publish", { entity_id: "change", state: selectedChange ? { recent: true, auto: true } : {} })
}

function imageRows(data, image) {
  const rows = []
  for (const entry of image.provenance?.picks ?? []) {
    const slot = data.slots[entry.slot_id]?.value
    const warnings = []
    for (const chosen of entry.items) {
      const current = slot?.items.find(item => item.id === chosen.id)
      if (!current) warnings.push(`${chosen.label} deleted since ${image.label}`)
      else if (!same(payloadOf(current), payloadOf(chosen.payload))) warnings.push(`${chosen.label} changed since ${image.label}`)
    }
    rows.push({
      key: entry.path, label: entry.slot_label, value: entry.selection_label ?? (entry.items.map(item => item.label).join(", ") || "None"),
      depth: entry.depth, badge: entry.pinned ? "pinned" : null, note: warnings.join(". "),
    })
  }
  return rows
}
// Read-only view tracking for Library detail redraws. Write paths never read this.
let shownDetail = null
let shownImage = []
let shownImageState = null
let selectedChange = false
let autoSelect = true
let adapterLookup = null

function* detail(data, args, catalog) {
  const { target, path } = args
  if (target !== "adapter" && target !== "image") adapterLookup = null
  let value
  if (target === "image") {
    const image = yield* lookupImage(path)
    catalog ??= yield* imageCatalog(true)
    const blockers = replayBlockers(image, catalog)
    const provenance = image.provenance ?? {}
    const effective = image.result?.effective ?? {}
    const saved = provenance.frozen_request ?? {}
    const originReq = provenance.origin_request ?? {}
    const upscale = provenance.derivation === "upscale"
    const scale = upscale ? provenance.upscale_scale ?? saved.scale ?? 2 : null
    const { parent, origin } = upscale ? yield* resolveUpscaleLineage(image) : { parent: null, origin: image }
    const missing = upscale && !parent
    const notes = [...(missing ? ["Original image is unavailable"] : []), ...blockers.map(row => row.message)]
    shownImage = [image, parent, origin].filter(Boolean).map(row => ({ ordinal: row.ordinal ?? null, blob_hash: row.blob_hash }))
    const width = image.width ?? effective.width ?? image.result?.width
    const height = image.height ?? effective.height ?? image.result?.height
    const seedVal = image.result?.seed ?? effective.seed ?? saved.seed ?? null
    const adapters = (saved.loras != null && provenance.adapters != null
      ? provenance.adapters
      : (image.result?.loras ?? saved.loras ?? [])).map((row, idx) => ({
      key: `${row.name ?? row.path ?? idx}:${idx}`,
      label: `${row.name ?? row.path} × ${row.scale}`,
    }))
    const receipt = image.receipt ?? {}
    const batch = receipt.attachments ?? []
    const compareHashes = batch.length >= 2 ? batch.slice(0, 4).map(row => row.blob_hash) : []
    const sessionTitle = receipt.summary?.session_title || "New session"
    const promptText = saved.prompt ?? originReq.prompt ?? ""
    const negText = saved.negative_prompt ?? originReq.negative_prompt ?? ""
    const parentAvailable = Boolean(parent)
    const settingsAvailable = Boolean(origin)
    value = {
      ...image,
      rows: imageRows(data, image),
      replay_note: notes.join("\n"),
      ref: image.ordinal != null ? `#${image.ordinal}` : image.blob_hash,
      title: image.ordinal != null ? `#${image.ordinal}` : "",
      recipe_name: provenance.recipe_name ?? "Image",
      summary_badge: `${image.ordinal != null ? `#${image.ordinal}` : ""}${upscale ? ` / ${scale}×` : ""}`,
      is_upscale: upscale,
      upscale_scale: scale,
      footer_summary: upscale && !(parentAvailable && settingsAvailable) ? "Original image unavailable" : "",
      session_title: sessionTitle,
      call_node_id: receipt.call_node_id ?? null,
      session_uid: receipt.session_uid ?? null,
      branch_id: receipt.branch_id ?? null,
      has_frozen: Boolean(provenance.frozen_request),
      model: effective.model ?? saved.model ?? null,
      size_text: width && height ? `${width} × ${height}` : null,
      seed: seedVal,
      steps: effective.steps ?? saved.steps ?? null,
      cfg: effective.cfg ?? saved.cfg ?? null,
      sampler: effective.sampler ?? saved.sampler ?? null,
      adapters,
      prompt: promptText,
      negative_prompt: negText,
      replay_available: !notes.length && Boolean(provenance.frozen_request || effective.prompt),
      settings_available: settingsAvailable,
      parent_available: parentAvailable,
      parent_hash: parent?.blob_hash ?? null,
      parent_ref: parent?.ordinal != null ? `#${parent.ordinal}` : parent?.blob_hash ?? null,
      parent_label: parent?.label ?? (!upscale ? null
        : provenance.parent_ordinal ? `#${provenance.parent_ordinal} unavailable` : "Unavailable"),
      compare_hashes: compareHashes,
    }
    shownImageState = value
  } else if (target === "new_item") {
    const slot = assetPath(data, path, "slot")
    value = { target, path, label: `New item in ${slot.label}` }
  } else if (target === "adapter") {
    catalog ??= yield* imageCatalog(true)
    const { library, file } = resolveAdapterLibrary(data, catalog, path)
    const asset = profileFor(data, catalog, file, library?.model).entry
    const sha256 = library?.on_disk ? validSha256(library.checksum) : null
    if (!lookupMatchesAdapter(library, sha256)) adapterLookup = null
    const civitai = adapterLookup
      ? (adapterLookup.state.stage === "result"
        ? {
          ...adapterLookup.state,
          label_applied: Boolean(adapterLookup.state.model_name && asset.label === adapterLookup.state.model_name),
          triggers_applied: Boolean(adapterLookup.state.trigger_words && asset.prompt_sets.some(group => (group.positive ?? "").trim() === adapterLookup.state.trigger_words)),
        }
        : adapterLookup.state)
      : null
    value = { ...asset, ...library, target, path: asset.id ?? file, route: library?.route ?? `adapter:${file}`,
      asset, label: library?.label ?? asset.label,
      profile_label: library?.profile_label ?? asset.label,
      groups: asset.prompt_sets.map(group => ({ value: group.id, label: group.label })),
      catalog_incomplete: catalog.loras_complete === false,
      civitai_eligible: Boolean(sha256),
      civitai,
    }
  } else {
    const row = assetPath(data, path, target, activeRecipe(data))
    const asset = row.item ?? row.doc.value
    const payload = target === "recipe" ? asset.prefix : asset
    const attached = payload?.loras ?? []
    const attachable = target === "recipe" || target === "item"
    if (attached.length || attachable) catalog ??= yield* imageCatalog(true)
    const adapterRows = attached.flatMap(({ file, scale, use_sets }) => {
      const { entry } = profileFor(data, catalog, file)
      const wordsMode = use_sets == null ? "default" : use_sets.length ? "custom" : "weights"
      const rows = [
        adapterRow(file, "controls", { label: entry.label ?? file, scale: scale ?? null }),
        adapterRow(file, "mode", { words_mode: wordsMode }),
      ]
      if (wordsMode === "custom") rows.push(adapterRow(file, "words", {
        active_sets: use_sets, set_options: entry.prompt_sets.map(set => ({ value: set.id, label: set.label })),
      }))
      return rows
    })
    const mounts = (asset.slots ?? []).map(mount => {
      const slot = data.slots[mount.slot_id]?.value
      const itemOptions = slot?.items.map(item => ({ label: item.label, value: item.id })) ?? []
      return {
        ...mount, label: mount.label ?? slot?.label ?? mount.slot_id, key: mountId(mount),
        summary: `${itemOptions.length} ${itemOptions.length === 1 ? "item" : "items"}`,
        item_labels: itemOptions.map(item => item.label).join(", "),
        path: `${row.key} / ${mountId(mount)}`,
        default: mount.default ?? slot?.default ?? [], none_label: mount.none_label ?? slot?.none_label ?? "None",
        allow_none: mount.allow_none ?? slot?.allow_none, options: itemOptions,
      }
    })
    const items = asset.items?.map((item, index) => ({
      id: item.id, label: item.label, index, previous: index - 1, next: index + 1, path: `${asset.id}=${item.id}`,
      last: index === asset.items.length - 1,
      subtitle: [...(item.slots ?? []).map(mount => data.slots[mount.slot_id]?.value.label ?? mount.slot_id),
        ...(item.loras ?? []).map(binding => binding.file)].join(", "),
    }))
    value = {
      target, path, route: `${target}:${row.key}`, label: row.label, asset, mounts, items, adapter_rows: adapterRows,
      key: row.key, used_in: target === "slot" ? mountedIn(data, row.id).join(", ") : "",
      shared_options: documents(data, "slots").filter(row => row.doc.value.shared)
        .map(row => ({ value: row.id, label: row.label })),
      title: target === "item" ? row.path : row.label,
      parent_slot: target === "item" ? row.doc.value.id : null,
      default_options: asset.items?.map(item => ({ label: item.label, value: item.id })) ?? [],
    }
  }
  if (target !== "image") {
    shownDetail = { target, path, auto: Boolean(args.auto) }
    autoSelect = Boolean(args.auto)
    value.auto = autoSelect
    if (selectedChange) {
      selectedChange = false
      yield rpc("state.publish", { entity_id: "change", state: {} })
    }
  }
  yield rpc("state.publish", { entity_id: target === "image" ? "image" : "detail", state: value })
  if (target === "recipe" || target === "item") yield* publishAdapterSearch(data, catalog ?? (yield* imageCatalog(true)))
  return { content: value.label }
}
