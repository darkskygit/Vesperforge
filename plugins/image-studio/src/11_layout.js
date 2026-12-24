function formatRegionPercent(value) {
  return `${Math.round(value * 1000) / 10}%`
}
function formatRegionArea(rect) {
  return `x ${formatRegionPercent(rect[0])} to ${formatRegionPercent(rect[2])}, y ${formatRegionPercent(rect[1])} to ${formatRegionPercent(rect[3])}`
}
function normalizeLayout(layout) {
  if (!layout || typeof layout !== "object" || Array.isArray(layout)) fail("Part layout must be an object")
  let aspect = null
  if (layout.aspect != null && layout.aspect !== "") {
    if (typeof layout.aspect !== "string" || !/^\d+:\d+$/.test(layout.aspect.trim())) {
      fail("Layout aspect must look like 3:4")
    }
    aspect = layout.aspect.trim()
  }
  const background = layout.background == null ? "" : (typeof layout.background === "string" ? layout.background : fail("Layout background must be text"))
  if (!Array.isArray(layout.regions)) fail("Layout regions must be a list")
  const seen = new Set()
  const regions = layout.regions.map(region => {
    if (!region || typeof region !== "object" || Array.isArray(region)) fail("Layout regions must be objects")
    const id = idOf(region.id)
    if (seen.has(id)) fail(`Duplicate region '${id}'`)
    seen.add(id)
    const label = text(region.label, "Region label")
    if (!Array.isArray(region.rect) || region.rect.length !== 4 || region.rect.some(v => typeof v !== "number" || !Number.isFinite(v))) {
      fail(`Region '${id}' rect must be four finite numbers`)
    }
    const [x0, y0, x1, y1] = region.rect
    if (x0 < 0 || x1 > 1 || x0 >= x1 || y0 < 0 || y1 > 1 || y0 >= y1) {
      fail(`Region '${id}' rect must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1`)
    }
    let bind = null
    if (region.bind != null && region.bind !== "" && region.bind !== "self") {
      if (typeof region.bind !== "string") fail(`Region '${id}' bind must be text`)
      const trimmed = region.bind.trim()
      if (trimmed === "recipe") bind = "recipe"
      else if (trimmed.startsWith("slot:")) bind = `slot:${idOf(trimmed.slice(5))}`
      else fail(`Invalid region bind '${region.bind}'`)
    }
    const positive = region.positive == null ? "" : (typeof region.positive === "string" ? region.positive : fail(`Region '${id}' positive must be text`))
    const negative = region.negative == null ? "" : (typeof region.negative === "string" ? region.negative : fail(`Region '${id}' negative must be text`))
    return { id, label, rect: [x0, y0, x1, y1], bind, positive, negative }
  })
  return { aspect, background, regions }
}
function checkBlockLayout(data, block) {
  const layout = normalizeLayout(block.layout)
  for (const region of layout.regions) {
    if (region.bind?.startsWith("slot:")) {
      const slotId = region.bind.slice(5)
      if (!data.slots?.[slotId]) fail(`Region '${region.id}' in part '${block.id}' references missing slot '${slotId}'`)
    }
  }
}
function regionBindOptions(data, activeSlots = [], model = null, includeUnmounted = false, currentBind = null) {
  const options = [{ value: "recipe", label: "This recipe" }]
  const seen = new Set()
  for (const row of activeSlots) {
    const slotId = row.slot?.id ?? row.id
    if (!slotId || seen.has(slotId)) continue
    seen.add(slotId)
    options.push({ value: `slot:${slotId}`, label: row.label ?? row.slot?.label ?? slotId })
  }
  if (includeUnmounted) {
    for (const doc of Object.values(data.slots ?? {})) {
      const slot = doc.value
      if (!slot.shared || seen.has(slot.id)) continue
      if (model && !slotMatchesModel(slot, model)) continue
      seen.add(slot.id)
      options.push({ value: `slot:${slot.id}`, label: slot.label })
    }
  } else if (typeof currentBind === "string" && currentBind.startsWith("slot:")) {
    const slotId = currentBind.slice(5)
    const slot = data.slots?.[slotId]?.value
    if (slot && !seen.has(slot.id) && (!model || slotMatchesModel(slot, model))) {
      seen.add(slot.id)
      options.push({ value: `slot:${slot.id}`, label: slot.label })
    }
  }
  options.push({ value: "self", label: "Its own words" })
  return options
}
function regionBindLabel(data, bind, activeSlots = []) {
  if (bind === "recipe") return "This recipe"
  if (typeof bind === "string" && bind.startsWith("slot:")) {
    const slotId = bind.slice(5)
    const active = activeSlots.find(s => (s.slot?.id ?? s.id) === slotId)
    return active?.label ?? data.slots?.[slotId]?.value?.label ?? slotId
  }
  return "Its own words"
}
function resolveRegionBindInput(data, raw, options) {
  if (raw == null || raw === "" || raw === NONE) return "self"
  const val = Array.isArray(raw) ? raw[0] : raw
  if (val == null || val === "" || val === NONE) return "self"
  if (typeof val !== "string") fail("Region binding must be text")
  const norm = val.trim().toLowerCase()
  if (norm === "self" || norm === "its own words" || norm === "none") return "self"
  if (norm === "recipe" || norm === "this recipe") return "recipe"
  const exact = options.find(opt => opt.value === val.trim() || opt.label.toLowerCase() === norm)
  if (exact) return exact.value
  if (val.trim().startsWith("slot:")) {
    const slotId = idOf(val.trim().slice(5))
    if (!data.slots?.[slotId]) fail(`Unknown slot '${slotId}' for region binding`)
    return `slot:${slotId}`
  }
  const bySlotId = options.find(opt => opt.value === `slot:${norm}`)
  if (bySlotId) return bySlotId.value
  fail(`Unknown region binding '${val}'`)
}
function layoutNoteFor(layoutExecution, model, modelId) {
  if (layoutExecution !== "unsupported_by_model") return ""
  return `${modelLabel(model) ?? modelId ?? "This model"} does not place regions. Region words are added in order.`
}
function effectiveAspectRatio(params, model) {
  const sz = imageSize(params ?? {}, model)
  if (sz?.mode === "exact" && sz.width > 0 && sz.height > 0) return sz.width / sz.height
  if (sz?.mode === "aspect_preset" && sz.num > 0 && sz.den > 0) return sz.num / sz.den
  const w = model?.defaults?.width ?? 1024
  const h = model?.defaults?.height ?? 1024
  return w > 0 && h > 0 ? w / h : 1
}
function isValidRegionBind(data, bind, model) {
  if (bind === "self" || bind === "recipe") return true
  if (typeof bind === "string" && bind.startsWith("slot:")) {
    const slot = data.slots?.[bind.slice(5)]?.value
    return Boolean(slot && (!model || slotMatchesModel(slot, model)))
  }
  return false
}

function safeRegionBind(data, hasOverride, raw, defaultBind, options, model) {
  if (hasOverride) {
    try {
      const resolved = resolveRegionBindInput(data, raw, options)
      if (isValidRegionBind(data, resolved, model)) return resolved
    } catch {}
  }
  return isValidRegionBind(data, defaultBind, model) ? defaultBind : "self"
}

function finalizeLayout(data, state) {
  const { layoutBlocks, build, rows, partRows, active, overrides, model, modelId, params, issues, addSegment, binding } = state
  const validBlocks = []
  for (const entry of layoutBlocks) {
    const layout = normalizeLayout(entry.block.layout)
    if (layout.regions.length) validBlocks.push({ ...entry, layout })
  }
  if (!validBlocks.length) {
    return { layout_execution: "none", layout_note: "", layout: null, request_regions: null, active_regions: [] }
  }
  const activeEntry = validBlocks[validBlocks.length - 1]
  const { block, section, ownerKey, baseIndent, layout } = activeEntry
  const supportsRegions = model?.image_capabilities?.supports_regions === true
  const layoutExecution = supportsRegions ? "regions" : "unsupported_by_model"
  const layoutNote = layoutNoteFor(layoutExecution, model, modelId)
  if (validBlocks.length > 1 && Array.isArray(partRows)) {
    for (const earlier of validBlocks.slice(0, -1)) {
      if (earlier.section !== "part") continue
      const partRow = partRows.find(r => r.key === earlier.ownerKey)
      if (partRow && partRow.note == null) {
        partRow.note = { tone: "info", text: `${earlier.block.name} regions are replaced by ${block.name}.`, action: null }
      }
    }
  }
  if (layoutExecution === "unsupported_by_model" && section === "part" && Array.isArray(partRows)) {
    const partRow = partRows.find(r => r.key === ownerKey)
    if (partRow && partRow.note == null) partRow.note = { tone: "info", text: layoutNote, action: null }
  }
  if (supportsRegions && layout.aspect && Array.isArray(issues)) {
    const [lw, lh] = layout.aspect.split(":").map(Number)
    if (lw > 0 && lh > 0) {
      const targetRatio = lw / lh
      const actualRatio = effectiveAspectRatio(params, model)
      if (Math.abs(actualRatio - targetRatio) / targetRatio > 0.05) {
        issues.push(issue(`${block.name} is designed for ${layout.aspect} aspect ratio.`, "/size", "warning"))
      }
    }
  }
  const activeRegions = []
  const regionRows = []
  const effectiveRegions = layout.regions.map(region => {
    const key = `@${block.id}/region:${region.id}`
    const defaultBind = region.bind ?? "self"
    const baseOptions = regionBindOptions(data, active, model, false, defaultBind)
    const effectiveBind = safeRegionBind(data, owns(overrides, key), overrides[key], defaultBind, baseOptions, model)
    const options = effectiveBind !== defaultBind
      ? regionBindOptions(data, active, model, false, effectiveBind)
      : baseOptions
    const modified = effectiveBind !== defaultBind
    const area = formatRegionArea(region.rect)
    const filledBy = regionBindLabel(data, effectiveBind, active)
    regionRows.push({
      key, section, owner_key: ownerKey, row_kind: "region", label: region.label, slot_id: null,
      value: effectiveBind, options, depth: baseIndent, modified, note: null, edit: null,
    })
    regionRows.push({
      key: `${key}:area`, section, owner_key: ownerKey, row_kind: "region_area", label: "", slot_id: null,
      value: area, options: [], depth: baseIndent, modified: false, note: null, edit: null,
    })
    activeRegions.push({ key, block_id: block.id, region_id: region.id, label: region.label, path: `${block.name} / ${region.label}`, defaultBind, options })
    return { ...region, key, area, effectiveBind, filledBy }
  })
  const insertAt = activeEntry.endRowIndex != null ? Math.min(activeEntry.endRowIndex, rows.length) : rows.length
  rows.splice(insertAt, 0, ...regionRows)

  const boundSlots = new Set()
  let recipeBound = false
  for (const reg of effectiveRegions) {
    if (reg.effectiveBind === "recipe") recipeBound = true
    else if (reg.effectiveBind.startsWith("slot:")) boundSlots.add(reg.effectiveBind.slice(5))
  }

  const slotSegments = new Map()
  const recipeSegments = []
  const kept = []
  for (const seg of build) {
    const boundSlotId = seg.slot_ids?.find(id => boundSlots.has(id))
    if (boundSlotId) {
      const list = slotSegments.get(boundSlotId)
      if (list) list.push(seg)
      else slotSegments.set(boundSlotId, [seg])
      continue
    }
    const isSelfLayoutSeg = seg.path === `block:${block.id}` || (typeof seg.path === "string" && seg.path.startsWith(`@${block.id}/`))
    if (recipeBound && seg.scope === "recipe" && !isSelfLayoutSeg) {
      recipeSegments.push(seg)
      continue
    }
    kept.push(seg)
  }
  const consumed = build.filter(seg => !kept.includes(seg))
  build.splice(0, build.length, ...kept)
  const layoutScope = section === "part" ? "part" : "recipe"

  const recipePos = joinSegmentList(recipeSegments, "positive")
  const recipeNeg = joinSegmentList(recipeSegments, "negative")
  const bgSource = { path: `layout:${block.id}:background`, depth: baseIndent, label: `Part · ${block.name}`, route: `block:${block.id}`, scope: layoutScope, region: true }
  if (layout.background && layout.background.trim()) {
    addSegment(layout.background, bgSource, "positive", { originKey: `layout:${block.id}:background` })
  }

  const frozenRegions = []
  const requestRegions = []
  for (const reg of effectiveRegions) {
    let pos = ""
    let neg = ""
    if (reg.effectiveBind === "recipe") {
      pos = recipePos
      neg = recipeNeg
    } else if (reg.effectiveBind.startsWith("slot:")) {
      const slotId = reg.effectiveBind.slice(5)
      const segs = slotSegments.get(slotId)
      if (segs?.length) {
        pos = joinSegmentList(segs, "positive")
        neg = joinSegmentList(segs, "negative")
      } else {
        const slot = data.slots?.[slotId]?.value
        if (slot && slot.default?.length) {
          const picked = selectSlotEntries(slot, { allow_none: true }, slot.default, slot.label, data)
          pos = joinSegmentList(picked.map(e => ({ channel: "positive", text: e.item.positive })), "positive")
          neg = joinSegmentList(picked.map(e => ({ channel: "negative", text: e.item.negative })), "negative")
          if (binding) {
            for (const e of picked) {
              for (const lora of e.item.adapters ?? e.item.loras ?? []) {
                binding(lora, { path: `slot:${slot.id}`, depth: baseIndent, label: slot.label, route: `slot:${slot.id}` })
              }
            }
          }
        }
      }
    } else {
      pos = reg.positive ?? ""
      neg = reg.negative ?? ""
    }
    frozenRegions.push({
      id: reg.id, label: reg.label, bind: reg.effectiveBind, filled_by: reg.filledBy, area: reg.area,
      positive: pos, negative: neg,
    })
    if (layoutExecution === "regions") {
      requestRegions.push({
        id: reg.id, rect: reg.rect, prompt: pos,
        ...(neg ? { negative_prompt: neg } : {}),
      })
    } else {
      const regSource = { path: reg.key, depth: baseIndent, label: `${block.name} · ${reg.label}`, route: `block:${block.id}`, scope: layoutScope, region: true }
      addSegment(pos, regSource, "positive", { originKey: `layout:${block.id}:region:${reg.id}` })
      addSegment(neg, regSource, "negative", { originKey: `layout:${block.id}:region:${reg.id}` })
    }
  }

  const frozenLayout = {
    block_id: block.id, block_name: block.name, aspect: layout.aspect, background: layout.background,
    layout_execution: layoutExecution, regions: frozenRegions,
  }
  return {
    layout_execution: layoutExecution, layout_note: layoutNote, layout: frozenLayout,
    request_regions: layoutExecution === "regions" ? requestRegions : null,
    active_regions: activeRegions, consumed,
  }
}

function blockDetailRegions(data, block) {
  if (!block?.layout) return []
  const layout = normalizeLayout(block.layout)
  const options = regionBindOptions(data, [], null, true)
  return layout.regions.map(region => ({
    id: region.id,
    label: region.label,
    filled_by: region.bind ?? "self",
    filled_by_options: options,
    area: formatRegionArea(region.rect),
  }))
}

function imageDetailLayout(provenance) {
  const layout = provenance?.layout
  if (!layout || !Array.isArray(layout.regions)) return { regions: [], layout_executed: false }
  return {
    regions: layout.regions.flatMap((region, index) => [
      { key: `${index}`, kind: "region", label: region.label, filled_by: region.filled_by },
      { key: `${index}:area`, kind: "area", area: region.area },
    ]),
    layout_executed: layout.layout_execution === "regions",
  }
}

function adapterOptions(existing, input, data = null, model = null) {
  const overridden = dict(existing)
  if (input != null && !Array.isArray(input)) fail("Adapters must be a list")
  for (const adapter of input ?? []) {
    const file = data ? resolveAdapterKey(data, adapter.file ?? adapter.id ?? adapter.name, model).file : fileName(adapter.file)
    const next = assignFields({ ...overridden[file] }, adapter, ["weights", "enabled", "scale", "use_sets"])
    if (owns(adapter, "weights")) {
      next.weights = Boolean(adapter.weights)
      next.enabled = next.weights
      if (!next.weights) next.keep_words = true
      else delete next.keep_words
    } else if (owns(adapter, "enabled")) {
      next.enabled = Boolean(adapter.enabled)
      next.weights = next.enabled
      next.keep_words = false
    }
    overridden[file] = next
  }
  return overridden
}

function resolveOverlayIds(data, list) {
  if (!Array.isArray(list)) fail("Overlays must be a list")
  const out = []
  const seen = new Set()
  for (const raw of list) {
    const block = assetPath(data, raw, "block").doc.value
    if (blockKind(block) === "model_default") fail(`Part '${block.name}' (model_default) cannot be added as a scene/camera/effect part`)
    if (seen.has(block.id)) fail(`Part '${block.name}' is already added`)
    seen.add(block.id)
    out.push(block.id)
  }
  return out
}

function* resolveBaseState(data, catalog, args, scope) {
  const base = args.base ?? "defaults"
  let origin = EMPTY_RECIPE
  let draft = emptyStage()
  const droppedPicks = []
  if (base === "workbench") {
    origin = activeRecipe(data)
    draft = stageFor(data)
  } else if (typeof base === "string" && (/^#[1-9]\d*$/.test(base.trim()) || /^[a-f\d]{64}$/i.test(base.trim()))) {
    const image = yield* lineageSource(yield* lookupImage(base.trim(), scope), scope)
    draft = settingsFromImage(data, catalog, image)
    origin = data.recipes[draft.active_recipe_id]?.value ?? EMPTY_RECIPE
  } else if (base !== "defaults") {
    fail("Base must be 'defaults', 'workbench', or an image such as '#12'")
  }
  if (base === "workbench" ? args.lock_seed === false : args.lock_seed !== true) {
    delete draft.param_overrides.seed
    delete draft.param_overrides.seed_policy
    draft.locked_from_image = null
  }
  const recipe = args.recipe == null ? origin : recipeByName(data, args.recipe)
  if (base === "defaults") draft = emptyStage(recipe.id)
  else if (recipe.id !== origin.id) draft = switchStageRecipe(data, catalog, origin, draft, recipe, droppedPicks)
  if (owns(args, "overlays") && args.overlays !== undefined) {
    const nextOverlays = resolveOverlayIds(data, args.overlays)
    const allowed = new Set(nextOverlays)
    const embedded = recipeEmbeddedBlockIds(data, recipe)
    for (const key of Object.keys(draft.picks ?? {})) {
      if (!key.startsWith("@")) continue
      const slash = key.indexOf("/")
      const bid = slash > 1 ? key.slice(1, slash) : null
      if (bid && !allowed.has(bid) && !embedded.has(bid)) delete draft.picks[key]
    }
    draft.overlays = nextOverlays
  }

  const effectiveModel = args.params?.model ?? draft.param_overrides?.model ?? recipe.params?.model ?? recipe.model ?? null
  const model = models(catalog).find(model => model.id === effectiveModel)
  draft = {
    ...draft,
    mode: args.vary ? "compare" : draft.mode,
    vary: args.vary ?? draft.vary,
    run_positive: args.prompt ?? draft.run_positive,
    run_negative: args.negative_prompt ?? draft.run_negative,
    param_overrides: { ...stripFixedSamplingParams(draft.param_overrides, model), ...args.params },
    adapter_overrides: adapterOptions(draft.adapter_overrides, args.adapters, data, effectiveModel),
  }
  draft = draftWithPicks(data, catalog, recipe, draft, args.picks)
  return { recipe, draft, dropped_picks: droppedPicks }
}

function buildRowsFromResolved(resolved) {
  return (resolved?.build ?? []).map((row, index) => ({
    key: `word-${index}`, channel: row.channel, label: row.label, text: row.full_text ?? row.text, path: row.path,
    badge: row.badge ?? (row.once ? "once" : row.pinned ? "pinned" : null),
    once: Boolean(row.once), deduped: Boolean(row.deduped), depth: row.depth ?? 0, route: row.route ?? "",
    ...(row.byte_start != null ? { byte_start: row.byte_start, byte_end: row.byte_end } : {}),
    join_prefix: row.byte_start > 0 ? (row.join_before ?? ", ") : "", rendered_cut: row.cut_from_byte == null ? null : row.cut_from_byte + (row.byte_start > 0 ? utf8Size(row.join_before ?? ", ") : 0),
    ...(row.truncated != null ? { truncated: row.truncated } : {}),
    ...(row.cut_from_byte != null ? { cut_from_byte: row.cut_from_byte } : {}),
    ...(row.caption ? { caption: true } : {}), ...(row.pinned ? { pinned: true } : {}),
  }))
}

function formatPlanResult(generation, report, droppedPicks = []) {
  const first = generation.cells[0]?.resolved ?? generation.resolved ?? null
  const build = buildRowsFromResolved(first)
  const positive = first?.request?.prompt ?? generation.cells[0]?.item?.request?.prompt ?? ""
  const negative = first?.request?.negative_prompt ?? generation.cells[0]?.item?.request?.negative_prompt ?? ""
  const layoutExecution = first?.layout_execution ?? "none"
  const layoutNote = first?.layout_note ?? ""
  const missingWeights = (first?.adapters ?? []).filter(row => row.missing).map(row => ({
    file: row.file, label: row.label, relink_to: row.relink_to ?? null,
  }))
  const lines = [report.valid ? "Ready" : "Blocked", ...report.issues.map(note => note.message), generation.summary]
  if (!generation.summary.includes("(seed ") && generation.cells.some(cell => cell.item.request.operation !== "upscale")) {
    const seeds = generation.cells.map(cell => cell.item.request.seed)
    if (seeds.every(value => value == null)) lines.push("Seed: random")
    else if (seeds.every(value => value === seeds[0])) lines.push(`Seed: ${seeds[0]}`)
    else if (seeds.every(value => value != null)) lines.push(`Seed: ${seeds.join(", ")}`)
  }
  if (report.peak_bytes) lines.push(`Peak memory ${report.peak_bytes} bytes`)
  if (layoutExecution !== "none") lines.push(`Layout: ${layoutExecution}`)
  if (layoutNote) lines.push(layoutNote)
  for (const drop of droppedPicks) lines.push(`Dropped: ${drop.reason}`)
  for (const { resolved, item } of generation.cells) {
    if (item.label) lines.push(item.label)
    if (!resolved) continue
    lines.push(...resolved.build.map(row => `${"  ".repeat(row.depth)}${row.label} · ${row.channel === "negative" ? "Avoid: " : ""}${row.text}${row.deduped ? " (duplicate)" : ""}`))
    lines.push(...resolved.request.loras.map(adapter => `  Adapter ${adapter.path} × ${adapter.scale}`))
  }
  return {
    content: lines.join("\n"),
    build, positive, negative, dropped_picks: droppedPicks,
    layout_execution: layoutExecution, layout_note: layoutNote, missing_weights: missingWeights,
  }
}

function* readCompose(data, catalog, args, scope) {
  const composeArgs = {
    base: args.base ?? (args.recipe == null && args.path == null && args.overlays == null && args.picks == null ? "workbench" : "defaults"),
    recipe: args.recipe ?? args.path,
    overlays: args.overlays,
    picks: args.picks,
  }
  const { recipe, draft, dropped_picks } = yield* resolveBaseState(data, catalog, composeArgs, scope)
  const resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
  const lines = [`${recipe.name} (${recipe.id ?? "-untitled"})`]
  const activeParts = (resolved.part_rows ?? []).filter(row => row.value)
  if (activeParts.length) lines.push(`Parts: ${activeParts.map(row => row.label || row.value).join(", ")}`)
  if (resolved.layout_note) lines.push(resolved.layout_note)
  for (const drop of dropped_picks) lines.push(`Dropped: ${drop.reason}`)
  for (const row of resolved.rows) {
    const indent = "  ".repeat(row.depth ?? 0)
    if (row.row_kind === "region_area") {
      lines.push(`${indent}  ${row.value}`)
    } else if (row.row_kind === "region") {
      const opt = row.options.find(o => o.value === row.value)
      lines.push(`${indent}${row.label} (${row.key}): ${opt?.label ?? row.value} [${row.options.map(o => o.label).join(", ")}]`)
    } else {
      const opts = row.options.map(o => o.badge ? `${o.label} (${o.badge})` : o.label).join(", ")
      const labelOf = v => row.options.find(o => o.value === v)?.label ?? v
      const val = Array.isArray(row.value)
        ? (row.value.map(labelOf).join(", ") || "None")
        : (row.value ? labelOf(row.value) : "None")
      lines.push(`${indent}${row.label} (${row.key}): ${val}${opts ? ` [${opts}]` : ""}`)
    }
  }
  return {
    content: lines.join("\n"),
    recipe_id: recipe.id ?? "-untitled",
    recipe_name: recipe.name,
    part_rows: resolved.part_rows,
    rows: resolved.rows,
    dropped_picks,
    layout_execution: resolved.layout_execution,
    layout_note: resolved.layout_note,
  }
}

function pendingStrip(tasks) {
  return (Array.isArray(tasks) ? tasks : []).flatMap(task => {
    const batch = task.task_id ?? `node:${task.call_node_id}`
    return (task.items ?? []).filter(item => item.pending).map(item => ({
      id: `${batch}:${item.slot_id ?? item.slot}`, batch, task_id: task.task_id ?? item.task_id, slot_id: item.slot_id,
      key: `${batch}:${item.slot_id ?? item.slot}`, width: 4, height: 3, date: "In progress",
      pending: true, progress_text: task.total ? `Step ${task.completed}/${task.total}` : "Queued",
    }))
  })
}

let focusedImage = null
function* publishFocus(image) {
  focusedImage = image
  yield rpc("state.publish", { entity_id: "focus", state: image ? { images: [image] } : {} })
}

function* focusImage(ref, caller) {
  const image = yield* lookupImage(ref, imageScope(caller))
  const fields = imageSummaryFields(image)
  yield* publishFocus({
    id: image.label, hash: image.blob_hash, label: image.label, kept: fields.kept, seed: fields.seed,
    width: image.width ?? image.result?.effective?.width ?? image.provenance?.width,
    height: image.height ?? image.result?.effective?.height ?? image.provenance?.height,
    draft: Boolean(image.provenance?.draft), cfg: fields.cfg, steps: fields.steps,
  })
  return { content: image.label }
}

function saveDraft(mutation, catalog, recipe, draft, args) {
  const chosen = { ...recipe.params, ...draft.param_overrides }
  const model = chosen.model ?? recipe.model
  const params = { ...stripFixedSamplingParams(chosen, models(catalog).find(row => row.id === model)) }
  delete params.model
  if (params.size_mode === "custom") params.size_mode = "pixels"
  const embeddedBlocks = recipeEmbeddedBlockIds(mutation.data, recipe)
  const saveAs = args.name != null
  const parts = saveAs ? draft.overlays.filter(id => mutation.data.blocks[id] && !embeddedBlocks.has(id)) : []
  for (const id of parts) embeddedBlocks.add(id)
  const isStageOnly = path => isOverlayPath(draft, path, embeddedBlocks) || /\/region:/.test(path)
  const recipePicks = Object.fromEntries(Object.entries(draft.picks ?? {}).filter(([path]) => !isStageOnly(path)))
  const overlayPicks = Object.fromEntries(Object.entries(draft.picks ?? {}).filter(([path]) => isStageOnly(path)))
  const defaults = { ...recipe.defaults, ...recipePicks }
  // A deleted image pick is temporary. Retain the persisted default for that path.
  for (const orphan of draft.orphaned_picks ?? []) {
    if (owns(recipe.defaults, orphan.path)) defaults[orphan.path] = recipe.defaults[orphan.path]
    else delete defaults[orphan.path]
  }
  const name = saveAs ? text(args.name, "Recipe name") : recipe.name
  if (saveAs && Object.values(mutation.data.recipes).some(doc => normalizedPath(doc.value.name) === normalizedPath(name))) {
    fail("A recipe with that name already exists. Choose another name.")
  }
  const targetId = saveAs ? freshId(slug(name), id => owns(mutation.data.recipes, id)) : (recipe.id ?? slug(name))
  const patch = {
    name, model, defaults, params, draft: recipe.draft,
    suppress_slots: recipe.suppress_slots ?? [], subject_ids: recipe.subject_ids ?? [],
    ...(Array.isArray(recipe.sequence) ? { sequence: recipe.sequence }
      : { prefix: recipe.prefix, slots: recipe.slots, suffix_positive: recipe.suffix_positive }),
  }
  saveRecipe(mutation, { path: targetId, recipe: patch })
  let saved = mutation.data.recipes[targetId].value
  const overrides = { ...draft.adapter_overrides }
  if (saveAs) {
    const node = recipeAdapterNode(saved)
    const bindings = [...(node.adapters ?? node.loras ?? [])]
    for (const [file, { standalone, scale, weights, keep_words, use_sets }] of Object.entries(overrides)) {
      if (!standalone) continue
      bindings.push({ file, scale, weights, use_sets: keep_words === false ? [] : use_sets })
      delete overrides[file]
    }
    if (bindings.length) saved = { ...saved, ...recipeAdapterPatch(saved, normalizeBindings(bindings)) }
    if (parts.length || recipe.saved_parts?.length) saved = { ...saved, saved_parts: [...(recipe.saved_parts ?? []), ...parts] }
    mutation.set("recipes", saved.id, saved)
  }
  // Keep the edited picks of embedded parts so they return when a part is added on top of another recipe.
  const overlayMemory = { ...draft.overlay_memory }
  for (const id of embeddedBlocks) {
    const edited = Object.entries(recipePicks).filter(([path]) => path.startsWith(`@${id}/`))
    if (edited.length) overlayMemory[id] = { ...overlayMemory[id], ...clone(Object.fromEntries(edited)) }
  }
  const nextStage = {
    ...stageFor(mutation.data), ...draft, active_recipe_id: saved.id, overlay_memory: overlayMemory,
    overlays: draft.overlays.filter(id => !parts.includes(id)), adapter_overrides: overrides,
    picks: overlayPicks, switch_notes: {}, param_overrides: {}, orphaned_picks: [],
    frozen_word_overrides: {}, frozen_adapters: {}, changed_picks: {}, locked_from_image: null, source_blob: null,
  }
  writeStage(mutation, nextStage)
  return { path: saved.name, lines: [`+ Defaults for ${saved.name}`] }
}
