function resolveGeneration(data, catalog, recipe, draft, options = {}) {
  const params = { ...recipe.params, ...draft.param_overrides }
  const modelId = params.model ?? recipe.model ?? models(catalog).find(model => model.default)?.id ?? (models(catalog).length === 1 ? models(catalog)[0].id : undefined)
  const model = models(catalog).find(model => model.id === modelId)
  const issues = []
  const slotRows = []
  const active = []
  const picks = []
  const adapterMap = new Map()
  const adapterOverrides = dict(draft.adapter_overrides)
  const seenSets = new Map()
  const positive = new Set()
  const negative = new Set()
  const build = []
  const displayedOrphans = new Set()
  const overrides = dict(draft.picks)
  const visited = new Set()

  function addWords(value, source, channel) {
    const seen = channel === "positive" ? positive : negative
    const clauses = splitClauses(value).map(text => {
      const key = clauseKey(text)
      const deduped = seen.has(key)
      seen.add(key)
      return { text, deduped }
    })
    for (const clause of clauses) build.push({ ...source, channel, ...clause })
  }

  function binding(bind, source, recordSource = true) {
    const file = fileName(bind.file)
    const override = adapterOverrides[file]
    if (!adapterMap.has(file)) {
      const { entry } = profileFor(data, catalog, file, modelId)
      const defaultScale = entry.default_scale ?? 1
      const effectiveScale = override?.scale ?? bind.scale ?? defaultScale
      adapterMap.set(file, {
        file, label: entry.label ?? file, profile_id: entry.id, scale: effectiveScale, default_scale: defaultScale,
        sources: [], active_sets: [], prompt_sets: entry.prompt_sets ?? [],
        enabled: override?.enabled !== false && effectiveScale !== 0, modified: Boolean(override),
      })
    }
    const row = adapterMap.get(file)
    if (recordSource) row.sources.push({ path: source.path, label: source.label, scale: bind.scale ?? null, use_sets: bind.use_sets ?? null })
    if (bind.scale != null) {
      if (!Number.isFinite(bind.scale)) fail(`Invalid scale for '${file}'`)
      row.scale = bind.scale
      if (override?.enabled !== false && override?.scale == null) row.enabled = row.scale !== 0
    }
    const entry = profileFor(data, catalog, file, modelId).entry
    const borrowedSets = Array.isArray(override?.use_sets)
      ? override.use_sets
      : (bind.scale === 0 && Array.isArray(bind.use_sets) ? bind.use_sets : null)
    const weightsOff = !row.enabled || row.scale === 0
    if (weightsOff && !(borrowedSets && borrowedSets.length > 0)) return
    const sets = weightsOff ? borrowedSets : (bind.use_sets ?? entry.default_sets ?? [])
    const allowed = override?.use_sets
    if (!seenSets.has(file)) seenSets.set(file, new Set())
    const seen = seenSets.get(file)
    for (const id of sets) {
      if (seen.has(id) || (allowed && !allowed.includes(id))) continue
      seen.add(id)
      const set = row.prompt_sets.find(set => set.id === id)
      if (!set) {
        issues.push(issue(`Adapter '${file}' has no word group '${id}'`, "/loras", "error"))
        continue
      }
      row.active_sets.push(id)
      const origin = { ...source, badge: set.label, adapter: file }
      addWords(set.positive ?? "", origin, "positive")
      addWords(set.negative ?? "", origin, "negative")
    }
  }
  function payload(value, source) {
    addWords(value.positive ?? "", source, "positive")
    addWords(value.negative ?? "", source, "negative")
    for (const bind of value.loras ?? []) binding(bind, source)
  }
  function takeOrphanRows(path, depth) {
    const rows = []
    for (const orphan of draft.orphaned_picks ?? []) {
      if (displayedOrphans.has(orphan.key)) continue
      if (orphan.path !== path && (path !== null || visited.has(orphan.path))) continue
      displayedOrphans.add(orphan.key)
      const indent = path === null ? orphan.depth : depth
      const source = { path: orphan.path, depth: indent, label: orphan.label, orphan: true }
      const note = `Deleted since ${draft.locked_from_image}`
      issues.push(issue(`${orphan.label}: ${note}`, "/slots"))
      rows.push({
        row_kind: "orphan_field", key: orphan.key, depth: indent, label: orphan.label, note,
        detail: orphan.entries.flatMap(entry => entry.items.flatMap(item =>
          [item.payload.positive, item.payload.negative].filter(Boolean))).join(" · "),
        can_recreate: Boolean(data.slots[orphan.slot_id]),
      })
      for (const entry of orphan.entries) {
        for (const item of entry.items) payload(item.payload, { ...source, label: item.label })
      }
    }
    return rows
  }
  function visit(mount, path, names, depth, indent, ancestors) {
    const doc = data.slots[mount.slot_id]
    if (!doc || depth >= MAX_SLOT_DEPTH || ancestors.has(mount.slot_id)) {
      issues.push(issue(!doc ? `Missing slot '${mount.slot_id}'` : `Stopped expanding '${path}' at a cycle or depth limit`, "/slots"))
      return false
    }
    const slot = doc.value
    const label = mount.label ?? slot.label
    const full = [...names, label].join(" / ")
    const pinned = Boolean(mount.pinned)
    if (!slotMatchesModel(slot, model ?? (modelId && { id: modelId }))) {
      issues.push(issue(`${full} is not used with ${modelLabel(model) ?? modelId}`, "/model"))
      return false
    }
    visited.add(path)
    const wasRestored = draft.orphaned_picks?.some(orphan => orphan.path === path)
    const original = defaultsFor(recipe, slot, mount, path)
    const defaults = selection(slot, mount, original, full)
    const selected = !pinned && owns(overrides, path)
      ? selection(slot, wasRestored ? { ...mount, allow_none: true } : mount, overrides[path], full) : defaults
    if (pinned && !defaults.length) fail(`Pinned slot '${full}' needs a default`)
    const selectedIds = selected.map(item => item.id)
    const defaultIds = new Set(defaults.map(item => item.id))
    const modified = selectedIds.length !== defaultIds.size || selectedIds.some(id => !defaultIds.has(id))
    const source = { path, depth: indent, label, pinned, modified, shared: slot.shared }
    const ancestry = new Set(ancestors).add(slot.id)
    const hasChildren = item => item.slots?.some(child => Boolean(data.slots[child.slot_id]) && !ancestry.has(child.slot_id)
      && depth + 1 < MAX_SLOT_DEPTH && slotMatchesModel(data.slots[child.slot_id].value, model ?? (modelId && { id: modelId })))
    const mode = slot.selection ?? "single"
    const options = slot.items.map(item => ({
      value: item.id, label: item.label,
      badge: defaults.some(value => value.id === item.id) ? "default" : undefined,
    }))
    const allowNone = mount.allow_none ?? slot.allow_none
    const noneLabel = mount.none_label ?? slot.none_label ?? "None"
    if (allowNone || wasRestored) options.unshift({ value: NONE, label: noneLabel, badge: defaults.length ? undefined : "default" })
    const varied = draft.mode === "compare" && draft.vary?.target === path
    const changed = draft.changed_picks?.[path]?.filter(entry => selectedIds.includes(entry.id)) ?? []
    const hasOldWords = changed.length > 0 && !draft.frozen_word_overrides?.[path]
    const removed = takeOrphanRows(path, indent)
    const orphan = !pinned && !varied ? removed.shift() : null
    const changedNote = hasOldWords ? `Changed since ${draft.locked_from_image}` : null
    if (changedNote) issues.push(issue(`${full}: ${changedNote}`, "/slots"))
    const row = {
      key: path, row_kind: mode, depth: indent, label, slot_id: slot.id, options, modified, allow_none: allowNone,
      varies: varied, value: mode === "multi" ? selectedIds : selectedIds[0] ?? NONE,
      edit: selected.length === 1 ? `${slot.id}=${selected[0].id}` : null,
      note: [changedNote, orphan && `${orphan.note}: ${orphan.label}`].filter(Boolean).join(" · ") || null,
      use_old_words: hasOldWords, orphan,
    }
    if (!pinned) slotRows.push(mode === "single" && options.length === 1 && !varied && !row.note
      ? { ...row, row_kind: "caption", slot_label: label, value: options[0].label }
      : row)
    slotRows.push(...removed)
    if ((pinned || varied) && changedNote) {
      slotRows.push({ ...row, key: `history:${path}`, path, row_kind: "history_field", note: changedNote })
    }
    active.push({ id: slot.id, key: path, path: full, label, pinned, slot, mount, options, selectedIds })
    picks.push({
      path, depth: indent, slot_id: slot.id, slot_rev: doc.rev, slot_label: label, pinned, modified,
      selection_label: selected.map(item => item.label).join(", ") || noneLabel,
      items: selected.map(item => ({
        id: item.id, label: item.label,
        payload: draft.frozen_word_overrides?.[path]?.[item.id] ?? payloadOf(item),
        mounts: item.slots ?? [],
      })),
    })
    if (pinned) build.push({ ...source, text: selected.map(item => item.label).join(", "), caption: true })
    for (const item of selected) {
      const itemSource = { ...source, label: `${label} · ${item.label}` }
      payload(draft.frozen_word_overrides?.[path]?.[item.id] ?? item, itemSource)
      if (hasChildren(item) && (pinned || (mode === "multi" && selected.length > 1))) {
        slotRows.push({
          ...itemSource, key: `${path}=${item.id}`, row_kind: "caption", slot_label: label,
          value: item.label, edit: `${slot.id}=${item.id}`, badge: pinned ? "pinned" : null,
        })
      }
      for (const child of item.slots ?? []) {
        visit(child, childPath(path, item, child), [...names, label, item.label], depth + 1, indent + (pinned ? 0 : 1), ancestry)
      }
    }
    return true
  }

  payload(recipe.prefix ?? {}, { path: "prefix", depth: 0, label: "Recipe prefix" })
  for (const mount of (recipe.slots ?? []).filter(mount => !mount.after_prompt)) visit(mount, mountId(mount), [], 0, 0, new Set())
  for (const orphan of draft.orphaned_picks ?? []) {
    if (orphan.path.includes("/") || recipe.slots?.some(mount => mountId(mount) === orphan.path && !mount.after_prompt)) continue
    if (!recipe.slots?.some(mount => mountId(mount) === orphan.path)) slotRows.push(...takeOrphanRows(orphan.path, orphan.depth))
  }
  slotRows.push({ key: "prompt", row_kind: "prompt", depth: 0, label: "Prompt", varies: draft.mode === "compare" && draft.vary?.target === "prompt" })
  payload({ positive: draft.run_positive, negative: draft.run_negative }, { path: "prompt", depth: 0, label: "This run" })
  for (const mount of (recipe.slots ?? []).filter(mount => mount.after_prompt)) visit(mount, mountId(mount), [], 0, 0, new Set())
  slotRows.push(...takeOrphanRows(null, 0))
  payload({ positive: recipe.suffix_positive }, { path: "suffix", depth: 0, label: "Recipe suffix" })
  for (const [file, override] of Object.entries(adapterOverrides)) {
    const source = { path: `adapter:${file}`, depth: 0, label: "This run" }
    if (!adapterMap.has(file)) binding({ file, ...override }, source)
    else if (Array.isArray(override.use_sets)) binding({ file, use_sets: override.use_sets }, source, false)
    const row = adapterMap.get(file)
    if (override.scale != null) {
      if (!Number.isFinite(override.scale)) fail(`Invalid scale for '${file}'`)
      row.scale = override.scale
    }
  }
  const incomplete = catalog.loras_complete === false
  for (const row of adapterMap.values()) {
    const { entry, adapter } = profileFor(data, catalog, row.file, modelId)
    if (!adapter && row.enabled && row.scale !== 0) {
      if (!incomplete) {
        const relink = entry.last_seen_sha256 && catalog.loras.find(candidate => candidate.sha256 === entry.last_seen_sha256)
        issues.push(issue(`Adapter '${row.file}' is missing`, "/loras", "error", {
          op: "set_adapter", file: row.file, value: { enabled: false }, label: "Turn off",
        }))
        if (relink) row.relink_to = relink.name ?? relink.file
      } else {
        issues.push(issue(`'${row.file}' could not be verified because some adapter files could not be read.`, "/loras", "warning", false))
      }
    } else if (adapter && entry.last_seen_sha256 && adapter.sha256 && entry.last_seen_sha256 !== adapter.sha256) {
      issues.push(issue(`Checksum updated on disk for '${row.file}'`, "/loras", "warning", {
        op: "acknowledge", id: entry.id, label: "OK",
      }))
    }
  }
  for (const key of positive) {
    if (negative.has(key)) issues.push(issue(`'${key}' appears in both positive and negative words`, "/negative_prompt"))
  }
  const words = channel => build.filter(row => row.channel === channel && !row.deduped).map(row => row.text).join(", ")
  const request = {
    operation: "generate", model: modelId, prompt: words("positive"), negative_prompt: words("negative") || undefined,
    size: imageSize(params, model), steps: params.steps ?? undefined, cfg: params.cfg ?? undefined,
    sampler: params.sampler ?? undefined, seed: params.seed == null ? undefined : seed(params.seed),
    loras: [...adapterMap.values()].filter(row => row.enabled && row.scale !== 0).map(row => ({ path: row.file, scale: row.scale })),
  }
  if (params.upscale) request.post_processors = [{ type: "upscale", weights: params.upscale }]
  if (!request.prompt && !options.allowEmpty) issues.push(issue(EMPTY_PROMPT_MESSAGE, "/prompt", "error"))
  return { request, model, params, active, slot_rows: slotRows, adapters: [...adapterMap.values()], build, picks, issues }
}


function draftWithPicks(data, catalog, recipe, draft, input) {
  const picks = dict(draft.picks)
  const remaining = Object.entries(input ?? {})
  const applied = new Set()
  while (remaining.length) {
    const resolved = resolveGeneration(data, catalog, recipe, { ...draft, picks }, { allowEmpty: true })
    let candidate
    let failure
    for (const [index, pair] of remaining.entries()) {
      try {
        const slot = choose(pair[0], resolved.active, "slot")
        const depth = slot.key.split("/").length
        if (!candidate || candidate.depth > depth) candidate = { slot, depth, index }
      } catch (error) {
        failure ??= error
      }
    }
    if (!candidate) throw failure
    const { slot, index } = candidate
    if (slot.pinned) fail(`Slot '${slot.path}' is pinned in this recipe`)
    if (applied.has(slot.key)) fail(`Slot '${slot.path}' was selected more than once`)
    applied.add(slot.key)
    const [, value] = remaining.splice(index, 1)[0]
    picks[slot.key] = selection(slot.slot, slot.mount, value, slot.path).map(item => item.id)
  }
  if (applied.size) {
    const resolved = resolveGeneration(data, catalog, recipe, { ...draft, picks }, { allowEmpty: true })
    const active = new Set(resolved.active.map(slot => slot.key))
    for (const key of applied) if (!active.has(key)) fail(`Slot '${key}' is not active after applying picks`)
  }
  return { ...draft, picks }
}
function adapterOptions(existing, input) {
  const overridden = dict(existing)
  if (input != null && !Array.isArray(input)) fail("Adapters must be a list")
  for (const adapter of input ?? []) {
    const file = fileName(adapter.file)
    overridden[file] = assignFields({ ...overridden[file] }, adapter, ["enabled", "scale", "use_sets"])
  }
  return overridden
}
function choiceTree(recipe, picks) {
  return [recipe.name ?? "Untitled", ...picks.map(row => {
    const tag = row.pinned ? " · pinned" : row.modified ? "" : " · default"
    return `${"  ".repeat(row.depth + 1)}${row.slot_label} · ${row.items.map(item => item.label).join(", ") || "None"}${tag}`
  })].join("\n")
}
// A single image is named by the selections that differ from the recipe defaults, in tree order.
function choiceLabel(picks) {
  const names = picks.filter(row => row.modified && !row.pinned).map(row => row.selection_label)
  if (!names.length) return null
  return names.slice(0, 2).join(" · ") + (names.length > 2 ? ` +${names.length - 2}` : "")
}
function makeImageItem(data, recipe, draft, resolved, request, label, derivation) {
  const adapters = request.loras?.map(adapter => ({
    ...adapter, name: resolved.adapters.find(row => row.file === adapter.path)?.label ?? adapter.path,
  }))
  return {
    request, label, provenance: {
      recipe_id: recipe.id, recipe_name: recipe.name, recipe_rev: data.recipes[recipe.id]?.rev ?? null,
      picks: resolved.picks, run_positive: draft.run_positive, run_negative: draft.run_negative,
      param_overrides: draft.param_overrides, adapter_overrides: draft.adapter_overrides,
      adapters, frozen_request: request, parent_blob_hash: draft.source_blob ?? null, derivation,
      cell_label: label ?? choiceLabel(resolved.picks),
    },
  }
}
const SWEEP_PARAMETERS = ["prompt", "cfg", "steps", "sampler", "model", "seed"]
function varyTarget(resolved, target) {
  if (SWEEP_PARAMETERS.includes(target)) return { key: target, label: target === "cfg" ? "CFG" : target === "prompt" ? "Prompt" : target }
  if (target.startsWith("adapter:")) {
    const file = fileName(target.slice(8))
    const adapter = resolved.adapters.find(adapter => adapter.file === file && adapter.enabled && adapter.scale !== 0)
    if (!adapter) fail(`Adapter '${file}' is not active`)
    return { key: `adapter:${file}`, file, label: adapter.label }
  }
  const slot = choose(target, resolved.active, "slot")
  if (slot.pinned) fail(`Slot '${slot.path}' is pinned in this recipe`)
  return { key: slot.key, slot, label: slot.label }
}
function variedDraft(draft, target, value, sharedSeed) {
  const params = { ...draft.param_overrides, seed: sharedSeed }
  let label = String(value)
  if (target.slot) {
    const { slot, mount, path, key } = target.slot
    const items = selection(slot, mount, value, path)
    label = items.map(item => item.label).join(", ") || (mount.none_label ?? slot.none_label ?? "None")
    return {
      draft: { ...draft, picks: { ...draft.picks, [key]: items.map(item => item.id) }, param_overrides: params }, label,
    }
  }
  if (target.file) {
    if (!Number.isFinite(value)) fail("Adapter scale must be a number")
    return { draft: { ...draft, param_overrides: params, adapter_overrides: {
      ...draft.adapter_overrides, [target.file]: { ...draft.adapter_overrides?.[target.file], scale: value },
    } }, label }
  }
  if (target.key === "prompt") {
    const prompt = text(value, "Prompt")
    return { draft: { ...draft, run_positive: prompt, param_overrides: params }, label: prompt }
  }
  if (target.key === "seed") seed(value)
  if (target.key === "steps") integer(value, 1, 0xffffffff, "Steps")
  if (target.key === "cfg" && !Number.isFinite(value)) fail("CFG must be a number")
  if (["model", "sampler"].includes(target.key)) text(value, target.label)
  params[target.key] = value
  return { draft: { ...draft, param_overrides: params }, label }
}
function generationItems(data, catalog, recipe, draft, random = Math.random, preview = false) {
  // For model sweeps the selected model can make conditional slots appear or disappear.
  const resolved = resolveGeneration(data, catalog, recipe, draft)
  const issues = [...resolved.issues]
  let cells
  let summary = choiceTree(recipe, resolved.picks)
  const vary = draft.mode === "compare" ? draft.vary : null
  if (draft.mode === "compare" && !vary?.target) fail("Choose what to vary")
  if (vary) {
    if (!Array.isArray(vary.values) || vary.values.length < 2 || vary.values.length > MAX_IMAGES) fail("Compare needs 2 to 16 values")
    if (new Set(vary.values.map(value => JSON.stringify(value))).size !== vary.values.length) fail("Compare values must be distinct")
    const target = varyTarget(resolved, vary.target)
    const shared = target.key === "seed" ? undefined : resolved.request.seed ?? draft.compare_seed ?? (preview ? undefined : randomSeed(random))
    cells = vary.values.map(value => {
      const variant = variedDraft(draft, target, value, shared)
      const cell = resolveGeneration(data, catalog, recipe, variant.draft)
      return { resolved: cell, item: makeImageItem(data, recipe, variant.draft, cell, cell.request, variant.label, "compare") }
    })
    issues.splice(0, issues.length, ...cells.flatMap(cell => cell.resolved.issues))
    const seedNote = target.key === "seed" ? "" : shared == null ? " (seed random)" : ` (seed ${shared})`
    summary = `${target.label} × ${cells.length}${seedNote}\n${summary}`
  } else {
    const images = count(resolved.params.count)
    cells = Array.from({ length: images }, (_, index) => {
      const original = resolved.request.seed
      const value = original == null
        ? (preview ? undefined : randomSeed(random))
        : (original + index <= Number.MAX_SAFE_INTEGER ? original + index : index - (Number.MAX_SAFE_INTEGER - original) - 1)
      const request = { ...resolved.request, seed: value }
      return { resolved, item: makeImageItem(data, recipe, draft, resolved, request, undefined, "single") }
    })
  }
  return { resolved, cells, summary, issues }
}
function frozenRequest(image) {
  const result = image.result ?? {}
  const effective = result.effective ?? {}
  const saved = image.provenance?.frozen_request ?? {}
  const prompt = effective.prompt ?? saved.prompt
  if (!prompt && saved.operation !== "upscale") fail(`The original request for ${image.label} is unavailable`)
  if (saved.operation === "upscale") return { ...saved }
  const width = effective.width ?? result.width
  const height = effective.height ?? result.height
  return {
    ...saved, operation: "generate", model: effective.model ?? saved.model, prompt,
    negative_prompt: effective.negative_prompt ?? saved.negative_prompt,
    size: width && height ? { mode: "exact", width, height } : saved.size,
    steps: effective.steps ?? saved.steps, cfg: effective.cfg ?? saved.cfg, sampler: effective.sampler ?? saved.sampler,
    seed: result.seed ?? effective.seed ?? saved.seed,
    loras: result.loras?.map(lora => ({ path: lora.name ?? lora.path, scale: lora.scale })) ?? saved.loras,
  }
}
function replayBlockers(image, catalog) {
  const result = image.result ?? {}
  const frozen = result.effective ?? {}
  const modelId = frozen.model ?? image.provenance?.frozen_request?.model
  const model = catalog.models.find(model => model.id === modelId)
  const issues = []
  if (modelId && !model) {
    issues.push(issue(`Model '${modelId}' is unavailable`, "/model", "error"))
  }
  const digest = model?.image_capabilities?.weights_digest
  if (model && result.weights_digest && digest !== result.weights_digest) {
    issues.push(issue(`Weights for '${modelId}' have changed since ${image.label}`, "/model", "error"))
  }
  const incomplete = catalog.loras_complete === false
  for (const lora of result.loras ?? []) {
    const name = fileName(lora.name ?? lora.path)
    const found = findCatalogLora(catalog, name, modelId)
    if (found) {
      if (lora.sha256 && found.sha256 && found.sha256 !== lora.sha256) {
        issues.push(issue(`Adapter '${name}' has changed since ${image.label}`, "/loras", "error"))
      }
    } else if (!incomplete) {
      issues.push(issue(`Adapter '${name}' has changed since ${image.label}`, "/loras", "error"))
    }
  }
  return issues
}

function settingsFromImage(data, image) {
  const snapshot = image.provenance ?? {}
  const request = frozenRequest(image)
  if (request.operation !== "generate") fail("Use settings from a generated image")
  const recipe = data.recipes[snapshot.recipe_id]?.value ?? EMPTY_RECIPE
  const known = new Map(itemPaths(data, recipe).filter(row => row.type === "slot").map(row => [row.key, row]))
  const picks = dict()
  const changes = dict()
  const orphans = []
  const params = {
    ...snapshot.param_overrides, model: request.model, seed: request.seed, seed_policy: "fixed",
    size_mode: "pixels", width: request.size?.width, height: request.size?.height,
    steps: request.steps, cfg: request.cfg, sampler: request.sampler,
  }
  const restored = {
    ...draftFor({ workbench: {} }, recipe.id), locked_from_image: image.label, source_blob: image.blob_hash,
    picks, changed_picks: changes, orphaned_picks: orphans, param_overrides: params,
    run_positive: snapshot.run_positive ?? request.prompt, run_negative: snapshot.run_negative ?? request.negative_prompt ?? "",
    adapter_overrides: snapshot.adapter_overrides ?? {},
  }
  if (!snapshot.picks) return restored
  for (const entry of snapshot.picks) {
    const match = known.get(entry.path)
    const slot = match?.doc.value
    const selected = []
    for (const oldItem of entry.items) {
      const ancestor = orphans.find(orphan => entry.path.startsWith(`${orphan.path}=${orphan.item.id}/`))
      if (ancestor) {
        let row = ancestor.entries.find(row => row.path === entry.path)
        if (!row) ancestor.entries.push(row = { ...entry, items: [] })
        row.items.push(oldItem)
        continue
      }
      const item = slot?.items.find(item => item.id === oldItem.id)
      if (item) {
        selected.push(item.id)
        if (!same(payloadOf(item), payloadOf(oldItem.payload))) {
          const row = changes[entry.path] ??= []
          row.push({ id: item.id, payload: oldItem.payload })
        }
      } else {
        orphans.push({
          key: `orphan:${entry.path}=${oldItem.id}`, path: entry.path, depth: entry.depth,
          slot_id: slot?.id ?? entry.slot_id, label: `${entry.slot_label} · ${oldItem.label}`, item: oldItem,
          entries: [{ ...entry, items: [oldItem] }],
        })
      }
    }
    if (match && !match.mount.pinned) picks[entry.path] = selected
  }
  return restored
}
