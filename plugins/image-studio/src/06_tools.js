function* deleteImages(args, scope) {
  const refs = args.images ?? args.ordinals?.map(value => `#${integer(value, 1, Number.MAX_SAFE_INTEGER, "Image number")}`)
    ?? (scope.include_global && args.path ? [args.path] : [])
  if (!Array.isArray(refs) || !refs.length || refs.length > 64) fail("Select 1 to 64 images")
  const selectors = []
  const hashes = new Set()
  const deletedOrdinals = new Set()
  for (const ref of new Set(refs)) {
    const image = yield* lookupImage(ref, scope)
    if (!image.mime.startsWith("image/")) fail("Select an image")
    if (image.pinned) fail("Kept images cannot be deleted. Unkeep them first.")
    if (image.ordinal != null) {
      selectors.push({ ordinal: image.ordinal, ...scope })
      deletedOrdinals.add(image.ordinal)
    } else {
      selectors.push({ blob_hash: image.blob_hash, ...scope })
      hashes.add(image.blob_hash)
    }
  }
  yield rpc("receipts.delete_attachments", { selectors })
  if (focusedImage && (deletedOrdinals.has(Number(focusedImage.id.slice(1))) || hashes.has(focusedImage.hash))) yield* publishFocus(null)
  if (shownImage.some(row => row.ordinal != null ? deletedOrdinals.has(row.ordinal) : hashes.has(row.blob_hash))) {
    shownImage = []
    shownImageState = null
    yield rpc("state.publish", { entity_id: "image", state: {} })
  }
  return { content: `Deleted ${selectors.length} ${selectors.length === 1 ? "image" : "images"}` }
}
const HISTORICAL_CONFLICTS = ["prompt", "negative_prompt", "picks", "recipe", "adapters", "vary", "base", "overlays", "lock_seed"]
function* historicalItems(args, catalog, preview, scope) {
  const replay = Boolean(args.replay_of)
  const mode = replay ? "replay_of" : "vary_of"
  const conflicts = HISTORICAL_CONFLICTS.filter(key => owns(args, key) && args[key] != null)
  if (conflicts.length) {
    fail(`${mode} keeps the image's settings, so it cannot take ${conflicts.join(", ")}. Leave ${conflicts.length === 1 ? "it" : "them"} out, or generate without ${mode}.`)
  }
  if (args.params != null) {
    const disallowed = Object.keys(args.params).filter(key =>
      args.params[key] != null && (replay || (key !== "count" && key !== "upscale")))
    if (disallowed.length) {
      fail(`${mode} keeps the image's settings, so it cannot override ${disallowed.join(", ")}. Leave ${disallowed.length === 1 ? "it" : "them"} out, or generate without ${mode}.`)
    }
  }
  const image = yield* lookupImage(args.replay_of ?? args.vary_of, scope)
  const { draft, standard_request } = image.provenance ?? {}
  let request = frozenRequest(image)
  const upscale = request.operation === "upscale"
  if (!replay && upscale) fail("Vary a generated image")
  if (replay && !upscale) seed(request.seed)
  if (!replay) request = stripFixedSamplingParams(request, models(catalog).find(model => model.id === request.model))
  const input = upscale ? image.provenance?.parent_blob_hash : undefined
  const parentRef = upscale
    ? (image.provenance?.parent_ordinal != null ? `#${image.provenance.parent_ordinal}` : input) : null
  const parent = parentRef ? yield* lookupImageOptional(parentRef, scope) : null
  if (upscale && !parent) fail("Original image is unavailable")
  const images = replay ? 1 : count(args.params?.count ?? 4)
  const cells = Array.from({ length: images }, () => {
    const copy = replay ? { ...request } : { ...request, seed: preview ? undefined : randomSeed() }
    const standard = !replay && draft ? { ...standard_request, seed: copy.seed } : null
    if (!replay && args.params && owns(args.params, "upscale")) {
      const target = standard ?? copy
      if (args.params.upscale) target.post_processors = [{ type: "upscale", weights: args.params.upscale }]
      else delete target.post_processors
    }
    return { item: {
      request: copy, input_blob: input,
      provenance: upscale ? { ...image.provenance, frozen_request: copy, derivation: "upscale",
        parent_ordinal: image.provenance?.parent_ordinal ?? parent.ordinal ?? null }
        : { ...image.provenance, frozen_request: copy, parent_blob_hash: image.blob_hash,
          parent_ordinal: image.ordinal ?? null,
          derivation: replay ? "replay" : "vary", cell_label: image.provenance?.cell_label ?? null,
          ...(standard ? { standard_request: standard } : {}) },
    } }
  })
  const issues = replayBlockers(image, catalog)
  return { cells, issues, summary: `${replay ? "Replay" : "Vary"} ${image.label}\n${choiceTree({
    name: image.provenance?.recipe_name,
  }, image.provenance?.picks ?? [])}` }
}
function planKey(item) {
  const { operation, model, prompt, negative_prompt, size, steps, cfg, sampler, precision, scale, loras, post_processors, regions } = item.request
  return JSON.stringify([operation, model, prompt, negative_prompt, size, steps, cfg, sampler, precision, scale, loras, post_processors, regions, item.input_blob])
}
function* planItems(generation) {
  const reports = []
  const seen = new Map()
  const issues = [...generation.issues]
  if (!issues.some(row => row.severity === "error")) {
    for (const { item } of generation.cells) {
      const key = planKey(item)
      if (!seen.has(key)) {
        const args = { request: item.request, input_blob: item.input_blob }
        const report = yield rpc("vf.image.plan", args)
        seen.set(key, report)
        issues.push(...(report.issues ?? []))
        if (!report.valid && !report.issues?.length) issues.push(issue("Image planning failed", "", "error"))
      }
      const report = seen.get(key)
      reports.push(report)
      const { width, height } = report.effective ?? {}
      if (width != null && height != null) item.provenance = { ...item.provenance, width, height }
      const promptIssues = (report.issues ?? [])
        .filter(({ pointer, kept_byte_len }) =>
          (pointer === "/prompt" || pointer === "/negative_prompt")
          && Number.isSafeInteger(kept_byte_len) && kept_byte_len >= 0)
        .map(({ pointer, kept_byte_len }) => ({ pointer, kept_byte_len }))
      if (promptIssues.length) item.provenance.prompt_issues = promptIssues
      else if (item.request.operation !== "upscale") delete item.provenance.prompt_issues
    }
  }
  const unique = [...new Map(issues.map(note => [JSON.stringify(note), note])).values()]
  const peak = Math.max(0, ...reports.map(report => report.estimated_memory?.peak_bytes ?? 0))
  return { valid: !unique.some(note => note.severity === "error"), issues: unique, peak_bytes: peak, reports }
}
function setRequestParam(request, field, value) {
  if (field === "precision") for (const key of ["steps", "sampler"]) delete request[key]
  if (value == null) delete request[field]
  else if (field === "seed") request.seed = seed(value)
  else if (field === "steps") request.steps = integer(value, 1, 0xffffffff, "Steps")
  else if (field === "cfg" && !Number.isFinite(value)) fail("CFG must be a number")
  else request[field] = field === "cfg" ? value : text(value, field)
}
const MODIFY_CONFLICTS = ["recipe", "picks", "base", "overlays", "lock_seed"]
function* modifyItems(data, catalog, args, preview, scope) {
  const conflicts = MODIFY_CONFLICTS.filter(key => owns(args, key) && args[key] != null)
  if (conflicts.length) {
    fail(`modify_of edits the image's settings, so it cannot take ${conflicts.join(", ")}. Leave ${conflicts.length === 1 ? "it" : "them"} out, or generate without modify_of.`)
  }
  const image = yield* lookupImage(args.modify_of, scope)
  const params = args.params ?? {}
  const refine = params.refine === true
  const base = refine ? image.provenance?.standard_request : standardRequest(image)
  if (!base || base.operation !== "generate") fail(refine ? "Select an image made with Draft" : "Modify a generated image")
  const issues = refine ? [] : replayBlockers(image, catalog)
  const targetModelId = params.model ?? base.model
  const targetModel = models(catalog).find(model => model.id === targetModelId)
  const request = { ...stripFixedSamplingParams(base, targetModel) }
  delete request.seed
  if (owns(args, "prompt") && args.prompt != null) request.prompt = args.prompt
  if (owns(args, "negative_prompt")) request.negative_prompt = args.negative_prompt ?? undefined
  if (params.model != null) request.model = params.model
  if (params.size_mode != null || params.aspect != null || params.width != null || params.height != null || params.max_side != null) {
    request.size = imageSize(params, targetModel)
  }
  for (const field of ["precision", "steps", "cfg", "sampler"]) if (owns(params, field)) setRequestParam(request, field, params[field])
  if (owns(params, "upscale")) {
    if (params.upscale) request.post_processors = [{ type: "upscale", weights: params.upscale }]
    else delete request.post_processors
  }
  if (Array.isArray(args.adapters)) {
    const loraMap = new Map((request.loras ?? []).map(layer => [fileName(layer.path), layer.scale]))
    for (const override of args.adapters) {
      const file = resolveAdapterKey(data, override.file ?? override.id ?? override.name, targetModelId).file
      if (override.weights === false || override.enabled === false || override.scale === 0) loraMap.delete(file)
      else {
        const defaultScale = profileFor(data, catalog, file, targetModelId).entry.default_scale ?? 1
        const scale = override.scale ?? loraMap.get(file) ?? defaultScale
        if (!Number.isFinite(scale)) fail(`Invalid scale for '${file}'`)
        loraMap.set(file, scale)
      }
    }
    request.loras = [...loraMap.entries()].map(([path, scale]) => ({ path, scale }))
  }
  const explicitSeed = params.seed != null ? seed(params.seed) : refine ? base.seed : undefined
  const { draft: _draft, standard_request: _standard, precision: _precision, ...source } = image.provenance ?? {}
  const provBase = {
    ...source, parent_blob_hash: image.blob_hash,
    parent_ordinal: image.ordinal ?? null, source_ordinal: image.ordinal ?? null, derivation: "modify",
  }
  const cell = (request, label) => {
    const model = models(catalog).find(model => model.id === request.model)
    const cellReq = args.vary?.target === "model" ? stripFixedSamplingParams(request, model) : request
    return { item: draftItem({ request: cellReq, label, provenance: {
      ...provBase, frozen_request: cellReq, cell_label: label ?? source.cell_label ?? null,
    } }, model) }
  }
  let cells
  let summary = `Modify ${image.label}\n${choiceTree({ name: image.provenance?.recipe_name }, image.provenance?.picks ?? [])}`
  if (args.vary) {
    const vary = args.vary
    if (!Array.isArray(vary.values) || vary.values.length < 2 || vary.values.length > MAX_IMAGES) fail("Compare needs 2 to 16 values")
    if (new Set(vary.values.map(value => JSON.stringify(value))).size !== vary.values.length) fail("Compare values must be distinct")
    const target = vary.target
    const isAdapter = typeof target === "string" && target.startsWith("adapter:")
    if (!isAdapter && !SWEEP_PARAMETERS.includes(target)) fail(`modify_of can vary ${SWEEP_PARAMETERS.join(", ")} or adapter:<file>`)
    const shared = target === "seed" ? undefined : explicitSeed ?? (preview ? undefined : randomSeed())
    const adapterFile = isAdapter ? fileName(target.slice(8)) : null
    cells = vary.values.map(value => {
      const cellReq = clone(request)
      if (shared != null) cellReq.seed = shared
      if (isAdapter) {
        if (!Number.isFinite(value)) fail("Adapter scale must be a number")
        const loras = (cellReq.loras ?? []).filter(layer => fileName(layer.path) !== adapterFile)
        if (value !== 0) loras.push({ path: adapterFile, scale: value })
        cellReq.loras = loras
      } else setRequestParam(cellReq, target, value ?? "")
      return cell(cellReq, String(value))
    })
    const seedNote = target === "seed" ? "" : shared == null ? " (seed random)" : ` (seed ${shared})`
    summary = `Modify ${image.label} · ${target === "cfg" ? "CFG" : target} × ${cells.length}${seedNote}`
  } else {
    const images = count(params.count ?? 1)
    cells = Array.from({ length: images }, (_, index) => {
      const value = explicitSeed == null
        ? (preview ? undefined : randomSeed())
        : (explicitSeed + index <= Number.MAX_SAFE_INTEGER ? explicitSeed + index : index - (Number.MAX_SAFE_INTEGER - explicitSeed) - 1)
      return cell({ ...request, seed: value })
    })
  }
  return { cells, issues, summary }
}
function* generateOrPlan(data, catalog, args, planOnly, caller = "agent") {
  const modes = ["replay_of", "vary_of", "modify_of"].filter(key => Boolean(args[key]))
  if (modes.length > 1) fail("Choose only one of replay_of, vary_of or modify_of")
  // A chat derives from any chat image by number, so its session does not limit the lookup.
  const scope = imageScope(caller)
  let generation
  let droppedPicks = []
  if (args.replay_of || args.vary_of) {
    generation = yield* historicalItems(args, catalog, planOnly, scope)
  } else if (args.modify_of) {
    generation = yield* modifyItems(data, catalog, args, planOnly, scope)
  } else {
    const resolvedBase = yield* resolveBaseState(data, catalog, args, scope)
    droppedPicks = resolvedBase.dropped_picks
    const runDraft = caller === "ui" ? resolvedBase.draft : { ...resolvedBase.draft, skip_upscale_once: false }
    generation = generationItems(data, catalog, resolvedBase.recipe, runDraft, Math.random, planOnly)
  }
  const report = yield* planItems(generation)
  if (planOnly) return formatPlanResult(generation, report, droppedPicks)
  if (!report.valid) fail(report.issues.map(note => note.message).join("\n"))
  let stageChanged = false
  if (caller === "ui" && args.base === "workbench" && !args.replay_of && !args.vary_of && !args.modify_of) {
    const currentStage = stageFor(data)
    if (Object.keys(currentStage.switch_notes ?? {}).length || currentStage.skip_upscale_once) {
      const mutation = new Mutation(data)
      writeStage(mutation, { ...currentStage, switch_notes: {}, skip_upscale_once: false })
      yield* commit(mutation, { lines: ["Cleared run flags"] }, "ui", false)
      stageChanged = true
    }
  }
  const firstLayoutNote = generation.cells[0]?.resolved?.layout_note ?? generation.resolved?.layout_note ?? ""
  const extraLines = caller === "ui" ? [] : [
    ...(firstLayoutNote ? [firstLayoutNote] : []),
    ...droppedPicks.map(drop => `Dropped: ${drop.reason}`),
  ]
  const summary = extraLines.length ? `${generation.summary}\n${extraLines.join("\n")}` : generation.summary
  if (caller === "ui" && focusedImage) yield* publishFocus(null)
  const task = backendTask(generation.cells.map(cell => cell.item), summary)
  if (stageChanged) task.stage_changed = true
  return droppedPicks.length ? { ...task, dropped_picks: droppedPicks } : task
}
function backendTask(items, summary) {
  const key = `studio-${Date.now()}-${nextSerial()}-${randomSeed()}`
  const title = summary.split("\n")[0]
  const { derivation } = items[0].provenance
  const groupTitle = derivation === "compare"
    ? title.replace(/ × \d+(?: \(seed \d+\))?$/, "")
    : derivation === "upscale" ? title.replace(/ \d+×$/, "") : title
  const count = items.length
  const sharedSeed = items[0].request.seed
  const groupMeta = [
    derivation === "compare" ? `${count} values` : "",
    derivation === "upscale" ? `${items[0].provenance.upscale_scale ?? items[0].request.scale ?? 2}×`
      : sharedSeed != null && (count === 1 || items.every(item => item.request.seed === sharedSeed)) ? `seed ${sharedSeed}` : "",
  ]
  for (const item of items) {
    const provenance = { ...item.provenance, group: groupTitle, group_meta: groupMeta }
    item.display = imageDisplay(provenance)
    item.provenance = compactProvenance(provenance)
  }
  return { content: summary, backend_task: {
    service: "vf.image", endpoint_path: "/vf/v1/image-jobs",
    idempotency_key: key, items, summary_header: summary,
  } }
}
function* upscaleImage(args, scope, caller) {
  const hasSingle = owns(args, "image") && args.image != null
  const hasBatch = owns(args, "images") && args.images != null
  if (hasSingle && hasBatch) fail("Pass either image or images, not both")
  if (!hasSingle && !hasBatch) fail("Choose at least one image to upscale")
  if (hasBatch) {
    if (!Array.isArray(args.images) || !args.images.length) fail("Choose 1 to 16 images to upscale")
    if (args.images.length > MAX_IMAGES) fail("Upscale up to 16 images at a time")
  }
  const refs = hasBatch ? args.images : [args.image]
  if (args.scale != null && ![2, 4].includes(args.scale)) fail("Choose 2× or 4×")
  const images = []
  for (const ref of refs) {
    const image = yield* lookupImage(ref, scope)
    if (!image.mime?.startsWith("image/")) fail(`'${ref}' is not an image`)
    images.push(image)
  }
  const items = images.map(image => {
    const request = { operation: "upscale", model: args.model, scale: args.scale }
    const source = image.provenance ?? {}
    const hasRegionsPrompt = Array.isArray(source.frozen_request?.regions)
      && source.frozen_request.regions.some(r => typeof r?.prompt === "string" && r.prompt.trim())
    const generated = source.frozen_request?.operation !== "upscale"
      && (Boolean(image.result?.effective?.prompt ?? source.frozen_request?.prompt) || hasRegionsPrompt)
    return { request, input_blob: image.blob_hash, provenance: {
      ...source, frozen_request: request, parent_blob_hash: image.blob_hash, parent_ordinal: image.ordinal ?? null,
      origin_blob_hash: source.derivation === "upscale" ? source.origin_blob_hash ?? null : image.blob_hash,
      origin_ordinal: source.derivation === "upscale" ? source.origin_ordinal ?? null : image.ordinal ?? null,
      derivation: "upscale", origin_request: source.origin_request ?? (generated ? frozenRequest(image) : null),
    } }
  })
  const report = yield* planItems({ cells: items.map(item => ({ item })), issues: [] })
  if (!report.valid) fail(report.issues.map(note => note.message).join("\n"))
  for (let index = 0; index < items.length; index++) {
    const scale = args.scale ?? report.reports[index]?.effective?.scale ?? 2
    const originOrdinal = items[index].provenance.origin_ordinal
    const tag = originOrdinal != null ? `${scale}× of #${originOrdinal}` : `${scale}×`
    const base = images[index].provenance?.cell_label?.replace(/^[24]×(?: of #\d+)?(?: \/ )?/, "") || null
    items[index].provenance = { ...items[index].provenance, upscale_scale: scale, cell_label: base ? `${tag} / ${base}` : tag }
  }
  const title = images.length === 1
    ? `Upscale ${images[0].label}${args.scale ? ` ${args.scale}×` : ""}`
    : `Upscale ${images.length} images${args.scale ? ` ${args.scale}×` : ""}`
  if (caller === "ui" && focusedImage) yield* publishFocus(null)
  return backendTask(items, title)
}
function* keepImages(args, scope) {
  if (!Array.isArray(args.images) || !args.images.length) fail("Choose at least one image")
  if (typeof args.keep !== "boolean") fail("Keep must be true or false")
  const images = []
  for (const reference of args.images) images.push(yield* lookupImage(reference, scope))
  for (const image of images) yield rpc("blobs.pin", { blob_hash: image.blob_hash, pinned: args.keep })
  const hashes = new Set(images.map(image => image.blob_hash))
  if (focusedImage && hashes.has(focusedImage.hash)) yield* publishFocus({ ...focusedImage, kept: args.keep })
  if (shownImageState && hashes.has(shownImageState.blob_hash)) {
    shownImageState = { ...shownImageState, pinned: args.keep }
    yield rpc("state.publish", { entity_id: "image", state: shownImageState })
  }
  return { content: images.map(image => `${image.label} ${args.keep ? "kept" : "unkept"}`).join("\n") }
}
function* saveTool(data, args, caller) {
  if (args.target === "undo") return yield* undoChange(data, args.change_id, caller)
  if (owns(SAVE_FIELDS, args.target)) rejectUnknownKeys(args[args.target] ?? {}, SAVE_FIELDS[args.target], args.target)
  const mutation = new Mutation(data)
  let change
  switch (args.target) {
    case "recipe": {
      const model = owns(args.recipe ?? {}, "model") ? args.recipe.model : null
      change = saveRecipe(mutation, args, model != null && String(model).trim() !== "" ? yield* imageCatalog(true) : null)
      break
    }
    case "block": change = saveBlock(mutation, args); break
    case "item": change = saveItem(mutation, args); break
    case "slot": {
      const input = args.slot ?? {}
      const row = findOrCreate(data, args.path ?? input.id, "slots", input.label)
      writeSlot(mutation, row.id, input, row.doc?.value)
      change = { path: row.path, lines: [`${row.doc ? "~" : "+"} ${row.path}`] }
      break
    }
    case "adapter": change = saveAdapter(mutation, yield* imageCatalog(true), args); break
    case "subject": change = saveSubject(mutation, args); break
    default: fail("Choose a recipe, part, slot, item, adapter, subject, image or change")
  }
  if (args.target === "item" || args.target === "recipe" || args.target === "block") pruneRemovedMountPaths(mutation, change.lines)
  checkGraph(data)
  change.lines = diffLines(mutation, change)
  return yield* commit(mutation, change, caller)
}
function imageSummaryFields(image) {
  const result = image.result ?? {}
  const effective = result.effective ?? {}
  const saved = image.provenance?.frozen_request ?? {}
  const width = image.width ?? effective.width ?? result.width
  const height = image.height ?? effective.height ?? result.height
  const loras = image.provenance?.adapters?.length
    ? image.provenance.adapters.map(layer => `${layer.name ?? layer.path} × ${layer.scale}`)
    : (result.loras?.length ? result.loras : (saved.loras ?? [])).map(layer => `${layer.name ?? layer.path} × ${layer.scale}`)
  return {
    model: effective.model ?? saved.model ?? null,
    size: width && height ? `${width}x${height}` : null,
    seed: result.seed ?? effective.seed ?? saved.seed ?? null,
    steps: effective.steps ?? saved.steps ?? null,
    cfg: effective.cfg ?? saved.cfg ?? null,
    sampler: effective.sampler ?? saved.sampler ?? null,
    precision: effective.precision ?? saved.precision ?? null,
    prompt: effective.prompt ?? saved.prompt ?? "",
    negative_prompt: effective.negative_prompt ?? saved.negative_prompt ?? "",
    adapters: loras.length ? loras.join(", ") : "none",
    recipe: image.provenance?.recipe_name ?? "Untitled",
    derivation: image.provenance?.derivation ?? "single",
    kept: Boolean(image.pinned),
  }
}
const DIFF_FIELDS = ["model", "size", "seed", "steps", "cfg", "sampler", "precision", "prompt", "negative_prompt", "adapters", "recipe"]
function* readImages(args, scope, sessionUid, data) {
  let compareRefs = Array.isArray(args.images) ? args.images : null
  if (!compareRefs && typeof args.path === "string" && /[\s,]/.test(args.path.trim())) {
    const parts = args.path.trim().split(/[\s,]+/).filter(Boolean)
    if (parts.length >= 2) compareRefs = parts
  }
  if (compareRefs) {
    if (compareRefs.length < 2 || compareRefs.length > 4) fail("Compare 2 to 4 images")
    const images = []
    for (const ref of compareRefs) images.push(yield* lookupImage(ref, scope))
    const rows = images.map(image => ({ label: image.label, fields: imageSummaryFields(image) }))
    const lines = [`Compare ${rows.map(row => row.label).join(" vs ")}`]
    const sameFields = []
    let diffCount = 0
    for (const field of DIFF_FIELDS) {
      // An older image does not store the precision it ran with.
      if (field === "precision" && rows.some(row => row.fields.precision == null)) continue
      const values = rows.map(row => row.fields[field] == null || row.fields[field] === "" ? "none" : String(row.fields[field]))
      if (values.every(value => value === values[0])) {
        if (values[0] !== "none") sameFields.push(`${field}=${values[0]}`)
      } else {
        diffCount++
        lines.push(`${field}: ${rows.map((row, i) => `${row.label}=${values[i]}`).join(" | ")}`)
      }
    }
    if (!diffCount) lines.push("No parameter differences")
    if (sameFields.length) lines.push(`Same: ${sameFields.join(", ")}`)
    return { content: lines.join("\n") }
  }
  if (args.path) {
    const image = yield* lookupImage(args.path.trim(), scope)
    const fields = imageSummaryFields(image)
    const lines = [
      `${image.label} · ${fields.recipe}${fields.model ? ` · ${fields.model}` : ""}${fields.size ? ` · ${fields.size}` : ""}`,
      `derivation: ${fields.derivation} · kept: ${fields.kept ? "yes" : "no"}`,
    ]
    const sampling = [
      fields.seed != null ? `seed ${fields.seed}` : null,
      fields.steps != null ? `steps ${fields.steps}` : null,
      fields.cfg != null ? `cfg ${fields.cfg}` : null,
      fields.sampler ? `sampler ${fields.sampler}` : null,
      fields.precision ? `precision ${fields.precision}` : null,
    ].filter(Boolean)
    if (sampling.length) lines.push(sampling.join(" · "))
    if (fields.adapters !== "none") lines.push(`adapters: ${fields.adapters}`)
    if (fields.prompt) lines.push(`prompt: ${fields.prompt}`)
    if (fields.negative_prompt) lines.push(`negative_prompt: ${fields.negative_prompt}`)
    return { content: lines.join("\n") }
  }
  if (typeof sessionUid !== "string" || !sessionUid.trim()) fail("Listing images requires an active chat session")
  const limit = 20
  let cursor = {}
  const lines = []
  scan: for (let page = 0; page < 4; page++) {
    const { receipts, next } = yield rpc("receipts.list", {
      ...cursor, with_attachments: true, session_uid: sessionUid, limit: 64, summary: !args.query,
    })
    for (const row of receipts) {
      for (const item of row.attachments) {
        if (!item.mime?.startsWith("image/")) continue
        if (!imageMatchesQuery(hydrateImage(item), args.query, data)) continue
        const meta = item.meta ?? {}
        const { model, seed } = imageSummaryFields(meta)
        const parts = [
          meta.ordinal != null ? `#${meta.ordinal}` : item.blob_hash.slice(0, 8),
          meta.provenance?.recipe_name ?? "Untitled",
          model,
          seed != null ? `seed ${seed}` : null,
          item.pinned ? "kept" : null,
        ].filter(Boolean)
        lines.push(parts.join(" · "))
        if (lines.length >= limit) break scan
      }
      cursor = { before_ms: row.created_ms, before_node_id: row.call_node_id }
    }
    if (next) cursor = next
    else if (receipts.length < 64) break
  }
  return { content: lines.join("\n") || "No images found" }
}
function* readTool(data, args, caller, sessionUid = null) {
  const scope = imageScope(caller)
  const section = args.section ?? "overview"
  if (section === "images" || (section === "overview" && (Array.isArray(args.images)
    || (typeof args.path === "string" && args.path.trim().startsWith("#"))))) {
    return yield* readImages(args, scope, sessionUid, data)
  }
  if (section === "delete_preview") {
    const mutation = new Mutation(data)
    const target = args.path
    const recipe = activeRecipe(data)
    const choices = [
      ...targetPaths(data, recipe, "slot"), ...targetPaths(data, recipe, "item"),
      ...documents(data, "recipes").map(row => ({ ...row, type: "recipe" })),
      ...documents(data, "blocks").map(row => ({ ...row, type: "block" })),
      ...documents(data, "adapters").map(row => ({ ...row, type: "adapter" })),
      ...documents(data, "subjects").map(row => ({ ...row, type: "subject" })),
    ]
    const row = args.target ? { type: args.target } : choose(target, choices, "asset")
    const change = deleteAsset(mutation, { target: row.type, path: target })
    const count = yield* imageCount(scope)
    let preflight = "Undo available"
    try {
      checkBatchedOps(mutation.operations(), "Deletion", Boolean(change.chunked))
      checkUndoSnapshot(mutation, change)
    } catch (error) {
      preflight = `Deletion blocked. ${error.message}`
    }
    return { content: [...change.lines, `${count} historical images unchanged`, preflight].join("\n") }
  }
  if (section === "compose") return yield* readCompose(data, yield* imageCatalog(true), args, scope)
  const catalog = ["overview", "adapters", "lookup", "models", "workbench"].includes(section) ? yield* imageCatalog(true) : null
  if (section === "lookup") return lookupSubjects(data, catalog, args)
  const depth = args.depth == null ? MAX_SLOT_DEPTH : integer(args.depth, 1, MAX_SLOT_DEPTH, "Depth")
  let lines = []
  if (section === "subjects") lines = readSubjects(data, args)
  if (section === "overview") lines = [
    `${Object.keys(data.recipes).length} recipes`, `${Object.keys(data.blocks ?? {}).length} parts`,
    `${Object.keys(data.slots).length} slots`,
    `${catalog.loras.length} adapter files`, `${models(catalog).length} image models`,
  ]
  if (section === "blocks") {
    const blocks = args.path ? [assetPath(data, args.path, "block").doc.value]
      : documents(data, "blocks").map(row => row.doc.value)
    for (const block of blocks) {
      lines.push(`${block.name} (${block.id})${block.overlayable ? " · shown in Create" : ""}`)
      if (Array.isArray(block.sequence)) lines.push(...orderLines(data, block.sequence, block))
      else {
        if (block.positive) lines.push(`  ${block.positive.split("\n")[0]}`)
        for (const mount of block.slots ?? []) lines.push(`  slot: ${mount.label ?? data.slots[mount.slot_id]?.value.label ?? mount.slot_id}`)
      }
    }
  }
  if (section === "recipes") {
    const recipes = args.path ? [recipeByName(data, args.path)] : documents(data, "recipes").map(row => row.doc.value)
    for (const recipe of recipes) {
      lines.push(`${recipe.name} (${recipe.id})${recipe.model ? ` · ${recipe.model}` : ""}`)
      if (Array.isArray(recipe.sequence)) lines.push(...orderLines(data, recipe.sequence, recipe))
      else for (const mount of recipe.slots) lines.push(`  ${mount.label ?? data.slots[mount.slot_id]?.value.label ?? mount.slot_id}${mount.pinned ? " · pinned" : ""}`)
    }
  }
  if (section === "slots" || args.path && section === "overview") {
    let entries = itemPaths(data)
    if (args.path) {
      let row
      try { row = assetPath(data, args.path, "item", activeRecipe(data)) } catch (error) {
        if (error.message.startsWith("Ambiguous")) throw error
        row = assetPath(data, args.path, "slot", activeRecipe(data))
      }
      entries = [row, ...entries.filter(entry => entry.key.startsWith(`${row.key}/`) || !row.item && entry.key.startsWith(`${row.key}=`))]
        .filter((entry, index, rows) => rows.findIndex(row => row.key === entry.key) === index)
    }
    for (const entry of entries) {
      const indent = (entry.key.match(/[/=]/g) ?? []).length
      if (Math.floor(indent / 2) >= depth) continue
      const words = entry.item ? [entry.item.positive, entry.item.negative].filter(Boolean).join(" / avoid ") : ""
      lines.push(`${"  ".repeat(indent)}${entry.label} (${entry.id})${words ? ` · ${words}` : ""}`)
    }
  }
  if (section === "adapters") {
    let rows = adapterFiles(data, catalog)
    if (args.path) rows = [choose(args.path, rows.map(row => ({ ...row, id: row.key, path: row.label, aliases: [row.file, ...(row.aliases ?? [])] })), "adapter")]
    for (const row of rows) {
      lines.push(`${row.label} (${row.file})${row.missing ? " · missing" : ""}`)
      const entry = (row.profile_id && data.adapters[row.profile_id]?.value) ?? profileFor(data, catalog, row.file || row.key, row.model).entry
      for (const group of entry.prompt_sets) lines.push(`  ${group.label} · ${group.positive ?? ""}`)
    }
  }
  if (section === "models") lines = catalog.models.map(model => {
    const caps = model.image_capabilities ?? {}
    const names = precisionSpec(model)?.modes.map(mode => mode.name).join(", ")
    const sampling = names ? ` · precision ${names}` : caps.steps?.fixed != null ? ` · fixed ${caps.steps.fixed} steps` : ""
    return `${model.id} · ${model.kind}${sampling}`
  })
  if (section === "changes") {
    const entries = yield* readRecords()
    const undone = new Set(entries.map(row => row.payload.undone_of))
    lines = entries.filter(row => row.payload.type === "change").flatMap(row =>
      [`#${row.id} · ${row.payload.path}${undone.has(row.id) ? " · undone" : ""}`, ...row.payload.diff_lines])
  }
  if (section === "workbench") {
    const recipe = activeRecipe(data)
    const draft = stageFor(data)
    const resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
    lines = [choiceTree(recipe, resolved.picks), resolved.request.prompt]
  }
  if (args.query) lines = lines.filter(line => line.toLowerCase().includes(args.query.toLowerCase()))
  return { content: lines.join("\n") || "No matches" }
}
const PARAMS = new Set(["model", "aspect", "size_mode", "max_side", "width", "height", "steps", "cfg", "sampler", "precision", "upscale", "seed", "seed_policy", "count"])
function setDraftParam(draft, field, value) {
  if (!PARAMS.has(field)) fail(`Unknown setting '${field}'`)
  if (value == null || value === "") delete draft.param_overrides[field]
  else {
    if (field === "seed") { seed(value); draft.param_overrides.seed_policy = "fixed" }
    if (field === "count") count(value)
    if (["width", "height", "max_side", "steps"].includes(field)) integer(value, 1, 0xffffffff, field)
    if (field === "cfg" && !Number.isFinite(value)) fail("CFG must be a number")
    draft.param_overrides[field] = value
  }
  if (field === "size_mode" && value === "aspect") {
    delete draft.param_overrides.width
    delete draft.param_overrides.height
  }
  const stale = { model: ["steps", "cfg", "sampler", "precision"], precision: ["steps", "sampler"] }[field] ?? []
  for (const key of stale) delete draft.param_overrides[key]
}
