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
function imageMatchesQuery(image, query, data = null) {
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
    ...imageSubjectTokens(image, data),
  ].filter(Boolean).join("\n").toLowerCase()
  return queryWords(q).every(hit => hit(haystack))
}

function isDismissKey(id) {
  return (Number.isSafeInteger(id) && id >= 1)
    || (typeof id === "string" && id.length >= 1 && id.length <= 64 && id.trim() === id && !id.includes("|"))
}
function dismissedIdsFrom(data) {
  const ids = data?.workbench?.gallery_dismissed?.value?.ids
  return Array.isArray(ids) ? ids.filter(isDismissKey) : []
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

const DISPLAY_FIELDS = ["group", "group_meta", "cell_label", "recipe_name", "derivation", "upscale_scale"]
// What tiles, groups and captions read of an image. Lists carry this instead of the full provenance.
function imageDisplay(provenance) {
  const shown = {}
  for (const field of DISPLAY_FIELDS) if (provenance[field] != null) shown[field] = clipText(provenance[field])
  const { model, scale } = provenance.frozen_request ?? {}
  if (model != null || scale != null) shown.frozen_request = { model: clipText(model), scale }
  return shown
}
function clipText(value, limit = 96) {
  if (typeof value !== "string" || utf8Size(value) <= limit) return value
  let size = 3
  let end = 0
  for (const char of value) {
    size += utf8Size(char)
    if (size > limit) break
    end += char.length
  }
  return `${value.slice(0, end)}…`
}
function galleryAttachment(image, row) {
  const { ordinal, result = {}, provenance = {} } = image.meta ?? {}
  return { ...image, receipt: {
    call_node_id: row.call_node_id ?? null, task_id: row.task_id ?? null, session_uid: row.session_uid ?? null, branch_id: row.branch_id ?? null,
    summary: { session_title: row.summary?.session_title ?? null },
  }, meta: { ordinal, result: { seed: result?.seed, width: result?.width, height: result?.height,
    effective: { model: result?.effective?.model } }, provenance: imageDisplay(provenance ?? {}) } }
}

function* galleryPage(cursor, filters = galleryFilters, liveCount = null) {
  const limit = 16
  if (cursor && (!Number.isSafeInteger(cursor.before_ms) || (!Number.isSafeInteger(cursor.before_node_id) && typeof cursor.before_task_id !== "string"))) {
    fail("The gallery cursor is unavailable")
  }
  const { kept, recipe, model, query, adapter } = filters
  const active = galleryFiltersActive(filters)
  const queryData = query ? yield* assets(["recipes", "blocks", "slots", "adapters", "subjects"]) : null
  let state = { ...filters, images: [], next: null }
  // Search a bounded window even when a filter matches no recent receipts.
  scan: for (let page = 0; page < 16; page++) {
    const { receipts, next: rest = null } = yield rpc("receipts.list", {
      ...cursor, with_attachments: true, include_global: true, pinned_only: kept, limit, summary: !(recipe || model || query || adapter),
    })
    const last = !rest && receipts.length < limit
    for (const [index, row] of receipts.entries()) {
      const end = index === receipts.length - 1
      const next = end && rest || (row.task_id
        ? { before_ms: row.created_ms, before_task_id: row.task_id }
        : { before_ms: row.created_ms, before_node_id: row.call_node_id })
      const matches = row.attachments.map(hydrateImage).filter(image => image.mime.startsWith("image/") &&
        (!recipe || image.meta?.provenance?.recipe_id === recipe) &&
        (!model || (image.meta?.result?.effective?.model ?? image.meta?.provenance?.frozen_request?.model) === model) &&
        imageMatchesAdapter(image, adapter) &&
        imageMatchesQuery(image, query, queryData))
      const batch = [...state.images, ...matches.map(image => galleryAttachment(image, row))]
      if (state.images.length && utf8Size(JSON.stringify({ ...state, images: batch, next })) > 64 * 1024) break scan
      cursor = next
      state = { ...state, images: batch, next: last && end ? null : next }
    }
    if (last) {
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
    const raw = typeof args.value === "string" ? args.value.trim() : args.value
    const id = typeof raw === "string"
      ? (isDismissKey(raw) ? raw : fail("Receipt id must be a non-empty id up to 64 chars without '|'"))
      : integer(raw, 1, Number.MAX_SAFE_INTEGER, "Receipt id")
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
      const image = yield* lookupImage(`#${ordinal}`, imageScope("ui"))
      if (!image.mime.startsWith("image/")) fail("Select an image")
      gallerySelection.set(ordinal, image)
    }
  } else fail("Choose a gallery action")
  yield* publishGallerySelection()
  return { content: `${gallerySelection.size} selected` }
}

function* workbenchProjection(data, catalog) {
  const recipe = activeRecipe(data)
  const draft = stageFor(data)
  let resolved
  let report
  let generated
  try {
    resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
    generated = generationItems(data, catalog, recipe, draft, Math.random, true)
    report = yield* planItems(generated)
  } catch (error) {
    report = { valid: false, reports: [], issues: [issue(error.message, "", "error")] }
    resolved ??= { request: {}, params: {}, active: [], adapters: [], build: [] }
  }
  const issues = report.issues.map(issueActions)
  if (catalog.error) issues.unshift(issue(catalog.error, "", "error"))
  const length = generated?.cells.length ?? 0
  const effective = report.reports[0]?.effective
  const controls = modelControls(catalog, resolved, draft, effective, defaultModelFor(catalog, recipe))
  const selectedTarget = draft.vary?.target
  const blockers = issues.filter(note => note.severity === "error")
  const summary = blockers.length === 1 ? blockers[0].message : blockers.length > 1 ? `${blockers.length} problems`
    : `${length} ${length === 1 ? "image" : "images"}`
  const adaptersModified = Object.keys(draft.adapter_overrides ?? {}).length > 0
  const embeddedBlocks = recipeEmbeddedBlockIds(data, recipe)
  const recipePicksModified = Object.keys(draft.picks ?? {}).some(key => !isOverlayPath(draft, key, embeddedBlocks) && !/\/region:/.test(key))
  const defaultsModified = recipePicksModified || Object.keys(draft.param_overrides ?? {}).length > 0
  const modified = defaultsModified || adaptersModified || Boolean(draft.overlays?.length)
  const adapterRows = resolved.adapters.flatMap(row => {
    const { file, label, enabled, weights, scale, modified, sources, missing, on_disk } = row
    const { prompt_sets, active_sets, default_scale, recommended_scale } = row
    const source = sources[0]
    const fromSource = source && source.label !== "Recipe" && !source.path.startsWith("adapter:")
    return [adapterRow(file, "controls", {
      label, enabled, weights: Boolean(weights ?? enabled), scale, modified,
      source_summary: fromSource ? source.label.replace(/^(?:Part|Look) · /, "") : "",
      has_words: active_sets.length > 0, missing: Boolean(missing), on_disk: Boolean(on_disk), removed: Boolean(draft.adapter_overrides?.[file]?.removed),
      marks: [{ value: default_scale, label: "My default" }, { value: recommended_scale ?? sources.find(source => source.scale != null)?.scale ?? default_scale, label: "Recommended" }],
    }), missing && adapterRow(file, "missing", { text: `${file} is not on disk.` }), prompt_sets.length > 0 && adapterRow(file, "words", {
      active_sets, all_sets: prompt_sets.map(set => set.id), set_options: prompt_sets.map(set => ({ value: set.id, label: set.label })),
    })].filter(Boolean)
  })
  // The page edits the words of this run in full. Next to long ones its previews get shorter.
  const preview = utf8Size(`${draft.run_positive}${draft.run_negative}`) > 8 * 1024 ? 1024 : 3072
  const keptByteLen = annotateKeptByteLen(resolved.build, report)
  let remaining = 5120
  const buildRows = buildRowsFromResolved(resolved).map(row => {
    const text = clipText(row.text, Math.max(0, Math.min(preview, remaining)))
    remaining -= utf8Size(text)
    return { ...row, text }
  })
  const cuts = buildRows.filter(row => row.truncated || row.cut_from_byte != null).length
  const limit = effective?.max_prompt_tokens
  const cutModel = modelLabel(resolved.model) ?? controls.active
  const cutSource = cuts === 1 ? "1 source is cut." : `${cuts} sources are cut.`
  const cutNotice = cuts ? (limit ? `${cutModel} reads the first ${limit} tokens. ${cutSource}` : `${cutModel}: ${cutSource}`) : ""
  const compare = compareChoices(data, catalog, resolved, draft.vary)
  const upscale = resolved.params.upscale || resolved.params.upscale_scale ? `${resolved.params.upscale_scale ?? 2}x` : "off"

  const sourceCount = buildRows.filter(row => row.channel === "positive" && !row.caption && !row.deduped).length
  return {
    recipe_id: recipe.id ?? "-untitled", recipe_name: recipe.name,
    modified, can_save_defaults: recipe.id != null && defaultsModified,
    kept_byte_len: keptByteLen,
    skip_upscale_once: Boolean(draft.skip_upscale_once),
    run_positive: draft.run_positive, run_negative: draft.run_negative, tier: draft.tier ?? "standard",
    recipe_label: [...(recipe.subject_ids ?? []).map(id => data.subjects[id]?.value.name).filter(Boolean), recipe.name].join(" / "),
    footer_model: modelLabel(generated?.resolved.model ?? resolved.model) ?? controls.active,
    footer_steps: effective?.steps ?? generated?.profile?.steps ?? resolved.request.steps ?? controls.fixed_steps ?? controls.steps_default,
    draft_adapter: generated?.profile?.file ? `${generated.profile.file} ${generated.profile.scale.toFixed(1)}` : "",
    upscale, upscale_missing: upscale !== "off" && !resolved.request.post_processors && !draft.skip_upscale_once,
    cut_notice: cutNotice,
    regions: resolved.request.regions?.map(({ id, rect: [x, y, right, bottom] }) => ({
      id: `@${resolved.layout.block_id}/region:${id}`, x, y, w: right - x, h: bottom - y,
      label: resolved.layout.regions.find(region => region.id === id)?.label ?? id, tone: right - x < 0.15 ? "warning" : null,
    })) ?? [],
    part_rows: resolved.part_rows ?? [],
    rows: (resolved.rows ?? []).map(({ options, ...row }) => {
      const available = options ?? []
      const selected = available.filter(option => Array.isArray(row.value) ? row.value.includes(option.value) : row.value === option.value)
      return { ...row, selected_label: selected[0]?.label ?? row.value, choices: row.row_kind === "single" && available.length >= 2 && available.length <= 4
        ? available.map(({ value, label }) => ({ value, label })) : [],
        locked: Boolean(draft.locked_from_image && !row.modified),
        ...(row.row_kind === "multi" ? { chips: selected } : {}), ...(row.row_kind === "region" ? { options } : {}) }
    }),
    layout_note: resolved.layout_note ?? "",
    draft: { mode: draft.mode, locked_from_image: draft.locked_from_image, vary: draft.vary },
    controls, adapter_rows: adapterRows, catalog_incomplete: catalog.loras_complete === false,
    build: buildRows,
    positive: clipText(resolved.request.prompt, preview), negative: clipText(resolved.request.negative_prompt, preview),
    compare_target: compare.label ?? selectedTarget, compare_picker: compare.picker, vary_values: compare.chips.map(chip => chip.value),
    vary_text: draft.vary?.values?.join(selectedTarget === "prompt" ? " | " : ", ") ?? "",
    compare_count: draft.vary?.values?.length ? `${draft.vary.values.length} images` : "",
    prompt_summary: [
      { text: `${sourceCount} ${sourceCount === 1 ? "source" : "sources"}`, modified: false },
      ...(cuts ? [{ text: `${cuts} cut`, modified: true }] : []),
    ],
    model_words: clipText(resolved.build.filter(row => row.route?.startsWith("block:") && blockKind(data.blocks?.[row.route.slice(6)]?.value) === "model_default").map(row => row.text).join(", "), 160),
    compare_chips: compare.chips,
    adapter_summary_parts: adaptersSummary(resolved.adapters, adaptersModified),
    fixed_message: controls.fixed_steps == null ? null : `Fixed at ${controls.fixed_steps} steps`,
    summary, issues, ready: report.valid && !catalog.error,
    generate_label: `Generate${length > 1 ? ` ${length}` : ""}`, primary_issue: issues[0] ?? null,
  }
}
let adapterSearchState = { detail: "", files: "" }
function* publishAdapterSearch(data, catalog, opts = {}) {
  const scope = opts.scope ?? null
  if (scope && Object.prototype.hasOwnProperty.call(adapterSearchState, scope) && opts.query != null) {
    adapterSearchState = { ...adapterSearchState, [scope]: typeof opts.query === "string" ? opts.query : "" }
  }
  const files = adapterFiles(data, catalog)
  const detailModel = shownDetail?.target === "recipe" ? (data.recipes[shownDetail.path]?.value?.model ?? null) : null
  const state = {
    detail: searchAdapters(files, adapterSearchState.detail, detailModel, "detail"),
    files: searchAdapters(files, adapterSearchState.files, null, "files"),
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
  const active = stageFor(data).active_recipe_id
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
      const current = findLiveSlotEntry(data, slot, chosen)?.item
      if (!current) warnings.push(`${chosen.label} deleted since ${image.label}`)
      else if (payloadChanges(current, chosen.payload).length) warnings.push(`${chosen.label} changed since ${image.label}`)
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
    const image = yield* lookupImage(path, imageScope("ui"))
    catalog ??= yield* imageCatalog(true)
    const blockers = replayBlockers(image, catalog)
    const provenance = image.provenance ?? {}
    const effective = image.result?.effective ?? {}
    const saved = provenance.frozen_request ?? {}
    const originReq = provenance.origin_request ?? {}
    const upscale = provenance.derivation === "upscale"
    const scale = upscale ? provenance.upscale_scale ?? saved.scale ?? 2 : null
    const { parent, origin } = upscale ? yield* resolveUpscaleLineage(image, imageScope("ui")) : { parent: null, origin: image }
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
    // The page state holds what the page shows, with long texts cut. The full image stays behind `receipts.lookup`.
    const { provenance: _provenance, result: _result, receipt: _receipt, ...shown } = image
    value = {
      ...shown,
      rows: imageRows(data, image), frozen: frozenProjection(data, image),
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
      prompt: clipText(promptText, 12 * 1024),
      negative_prompt: clipText(negText, 4 * 1024),
      replay_available: !notes.length && Boolean(provenance.frozen_request || effective.prompt),
      settings_available: settingsAvailable,
      parent_available: parentAvailable,
      parent_hash: parent?.blob_hash ?? null,
      parent_ref: parent?.ordinal != null ? `#${parent.ordinal}` : parent?.blob_hash ?? null,
      parent_label: parent?.label ?? (!upscale ? null
        : provenance.parent_ordinal ? `#${provenance.parent_ordinal} unavailable` : "Unavailable"),
      compare_hashes: compareHashes,
      ...imageDetailLayout(provenance),
    }
    value = capLists(value, [["frozen"], ["rows"]], () => false, 48 * 1024)
    shownImageState = value
  } else if (target === "subject") {
    catalog ??= yield* imageCatalog(true)
    const row = assetPath(data, path, "subject")
    const asset = row.doc.value
    value = {
      target, path: row.id, key: row.id, route: `subject:${row.id}`, label: row.path, title: row.path,
      profile_label: asset.name, asset, can_open_in_create: false, fields: detailFieldsProjection("subject", asset),
      subjects: [], links: subjectLinksProjection(data, catalog, row.id),
    }
  } else if (target === "adapter") {
    catalog ??= yield* imageCatalog(true)
    const { library, file } = resolveAdapterLibrary(data, catalog, path)
    const asset = library?.profile_id && data.adapters[library.profile_id]
      ? data.adapters[library.profile_id].value
      : (library && !library.registered
        ? profileOf(file, null, findCatalogLora(catalog, file, library.model)).entry
        : profileFor(data, catalog, file, library?.model).entry)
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
    value = { ...asset, ...library, target, path: asset.id ?? library?.key ?? file, key: library?.key ?? asset.id ?? file,
      route: library?.route ?? `adapter:${asset.id ?? file}`, asset, label: library?.label ?? asset.label,
      profile_label: library?.profile_label ?? asset.label, can_open_in_create: false,
      fields: detailFieldsProjection("adapter", asset, library),
      subjects: asset.subject_ids ?? [],
      links: assetLinksProjection(data, catalog, "adapter", { id: asset.id ?? file }, asset),
      sets: asset.prompt_sets,
      groups: asset.prompt_sets.map(group => ({ value: group.id, label: group.label })),
      catalog_incomplete: catalog.loras_complete === false,
      civitai_eligible: Boolean(sha256),
      civitai,
    }
  } else {
    const row = assetPath(data, path, target, activeRecipe(data))
    const asset = row.item ?? row.doc.value
    const payload = target === "recipe" ? recipeAdapterNode(asset) : asset
    const attached = payload?.adapters ?? payload?.loras ?? []
    catalog ??= yield* imageCatalog(true)
    const detailModel = target === "recipe" ? (asset.params?.model ?? asset.model ?? null) : null
    const adapterRows = attached.flatMap(({ file, scale, use_sets }) => {
      const { entry } = profileFor(data, catalog, file, detailModel)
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
        item_labels: itemOptions.map(item => item.label).join(", "),
        value: itemOptions.filter(item => (mount.default ?? slot?.default ?? []).includes(item.value)).map(item => item.label).join(", "),
        path: `${row.key} / ${mountId(mount)}`,
      }
    })
    const items = asset.items?.map((item, index) => ({
      id: item.id, label: item.label, index, previous: index - 1, next: index + 1, path: `${asset.id}=${item.id}`,
      last: index === asset.items.length - 1, default: (asset.default ?? []).includes(item.id),
      subtitle: [...(item.slots ?? []).map(mount => data.slots[mount.slot_id]?.value.label ?? mount.slot_id),
        ...(item.loras ?? []).map(binding => binding.file)].join(", "),
    }))
    value = {
      target, path, route: `${target}:${row.key}`, label: row.label, asset, mounts, items, adapter_rows: adapterRows,
      key: row.key,
      fields: detailFieldsProjection(target, asset),
      subjects: asset.subject_ids ?? [],
      links: assetLinksProjection(data, catalog, target, row, asset),
      order: target === "recipe" ? orderProjection(data, recipeSequence(asset), asset)
        : (target === "block" && Array.isArray(asset.sequence) ? orderProjection(data, asset.sequence, asset) : []),
      everywhere: target === "recipe" ? everywhereProjection(data, asset, catalog) : [],
      regions: target === "block" ? blockDetailRegions(data, asset) : [],
      title: target === "item" ? row.path : row.label,
      parent_slot: target === "item" ? row.doc.value.id : null,
      default_options: asset.items?.map(item => ({ label: item.label, value: item.id })) ?? [],
    }
  }
  if (target !== "image") {
    Object.assign(value, detailExtras(data, catalog ?? (yield* imageCatalog(true)), value))
    if (target === "recipe" || target === "block") {
      // `order` and `fields` already carry these words.
      const { positive: _positive, negative: _negative, prefix: _prefix, sequence: _sequence, ...asset } = value.asset
      value.asset = asset
    }
    shownDetail = { target, path, auto: Boolean(args.auto) }
    autoSelect = Boolean(args.auto)
    value.auto = autoSelect
    if (selectedChange) {
      selectedChange = false
      yield rpc("state.publish", { entity_id: "change", state: {} })
    }
  }
  yield rpc("state.publish", { entity_id: target === "image" ? "image" : "detail", state: value })
  if (target === "recipe" || target === "item" || target === "block") yield* publishAdapterSearch(data, catalog ?? (yield* imageCatalog(true)))
  return { content: value.label }
}
