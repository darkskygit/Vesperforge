function joinKindOf(sep) {
  if (sep == null || sep === ", ") return "comma"
  if (sep === " ") return "space"
  if (sep === "\n") return "line"
  if (sep === "\n\n") return "blank"
  if (sep === "") return "none"
  return "custom"
}

const SEQUENCE_FIELDS = {
  block: ["block_id"], slot: ["slot_id", "mount_id", "label", "allow_none", "none_label", "default", "pinned"],
  inline: ["id", "label", "positive", "negative", "adapters", "loras"], run_prompt: [], overlays: [],
}
function normalizeSequenceNode(node, forBlock = false) {
  if (!node || typeof node !== "object" || Array.isArray(node)) fail("Sequence entries must be objects")
  if (!owns(SEQUENCE_FIELDS, node.kind) || forBlock && ["run_prompt", "overlays"].includes(node.kind)) {
    fail(`Invalid sequence node kind '${node.kind}'`)
  }
  rejectUnknownKeys(node, ["kind", "join_before", "neg_join_before", "allow_repeat", ...SEQUENCE_FIELDS[node.kind]], `${node.kind} sequence entry`)
  const out = { kind: node.kind }
  const strings = node.kind === "inline" ? ["join_before", "neg_join_before", "positive", "negative"] : ["join_before", "neg_join_before"]
  for (const key of strings) {
    if (node[key] == null) continue
    if (typeof node[key] !== "string") fail(`${key} must be text`)
    out[key] = node[key]
  }
  if (node.allow_repeat != null) out.allow_repeat = Boolean(node.allow_repeat)
  if (node.kind === "block") {
    out.block_id = idOf(node.block_id)
  } else if (node.kind === "slot") {
    if (node.pinned) fail("Pinned slots are not supported in sequence. Use a part instead.")
    assignFields(out, { ...node, slot_id: idOf(node.slot_id) }, ["slot_id", "mount_id", "label", "allow_none", "none_label", "default"])
  } else if (node.kind === "inline") {
    if (node.id != null) out.id = idOf(node.id)
    if (node.label != null) out.label = text(node.label, "Inline label")
    const rawAdapters = owns(node, "adapters") ? node.adapters : node.loras
    if (rawAdapters != null) out.adapters = normalizeBindings(rawAdapters)
  }
  return out
}

// Every text row gets an id when it is saved, so Order addresses it by the same key afterwards.
function normalizeSequence(nodes, forBlock) {
  const out = nodes.map(node => normalizeSequenceNode(node, forBlock))
  for (const node of out) if (node.kind === "inline" && !node.id) node.id = freshId("text", id => out.some(other => other.id === id))
  return out
}
function recipeSequence(recipe) {
  const parts = (recipe.saved_parts ?? []).map(block_id => ({ kind: "block", block_id }))
  if (Array.isArray(recipe.sequence)) {
    const nodes = recipe.sequence.map(node => ({ ...node }))
    if (!nodes.some(node => node.kind === "overlays")) {
      const promptIdx = nodes.findIndex(node => node.kind === "run_prompt")
      if (promptIdx >= 0) nodes.splice(promptIdx, 0, { kind: "overlays" })
      else nodes.push({ kind: "overlays" })
    }
    nodes.splice(nodes.findIndex(node => node.kind === "overlays"), 0, ...parts)
    return nodes
  }
  const nodes = []
  const prefix = recipe.prefix ?? {}
  if (prefix.positive || prefix.negative || prefix.loras?.length) {
    nodes.push({
      kind: "inline", id: "prefix", label: "Recipe",
      positive: prefix.positive ?? "", negative: prefix.negative ?? "",
      adapters: prefix.loras ?? [],
    })
  }
  const slots = (recipe.slots ?? []).map(mount => ({ kind: "slot", ...mount }))
  nodes.push(...slots.filter(mount => !mount.after_prompt), ...parts, { kind: "overlays" }, { kind: "run_prompt" })
  nodes.push(...slots.filter(mount => mount.after_prompt))
  if (recipe.suffix_positive) {
    nodes.push({ kind: "inline", id: "suffix", label: "Recipe", positive: recipe.suffix_positive, negative: "" })
  }
  return nodes
}
function blockSequence(block) {
  if (Array.isArray(block.sequence)) return block.sequence.map(node => ({ ...node }))
  const nodes = []
  const adapters = block.adapters ?? block.loras ?? []
  if (block.positive || block.negative || adapters.length) {
    nodes.push({ kind: "block_body" })
  }
  for (const mount of block.slots ?? []) nodes.push({ kind: "slot", ...mount })
  return nodes
}
function effectiveSlotItems(data, slot) {
  const entries = []
  const used = new Set()
  for (const item of slot.items ?? []) {
    used.add(item.id)
    entries.push({ item, origin_slot_id: slot.id, candidate_id: item.id, is_included: false })
  }
  for (const incId of slot.include_slots ?? []) {
    const incSlot = data?.slots?.[incId]?.value
    if (!incSlot) continue
    for (const item of incSlot.items ?? []) {
      const candidateId = used.has(item.id) ? `${incId}:${item.id}` : item.id
      used.add(candidateId)
      entries.push({ item, origin_slot_id: incId, candidate_id: candidateId, is_included: true })
    }
  }
  return entries
}
function selectSlotEntries(slot, mount, raw, title, data = null) {
  const entries = effectiveSlotItems(data, slot)
  const name = typeof raw === "string" ? raw.trim().toLowerCase() : null
  const none = (mount.none_label ?? slot.none_label ?? "None").toLowerCase()
  const noItem = (name === "none" || name === none)
    && !entries.some(e => e.candidate_id === raw || e.item.id === raw || e.item.label.toLowerCase() === name)
  const values = raw == null || raw === NONE || noItem ? [] : Array.isArray(raw) ? raw : [raw]
  if (!values.length && !(mount.allow_none ?? slot.allow_none)) {
    if (slot.selection === "multi") fail(`Keep at least one item selected in '${title}'`)
    fail(`'${title}' needs a selection`)
  }
  if (slot.selection === "single" && values.length > 1) fail(`'${title}' takes one selection`)
  const candidates = entries.map(e => ({
    id: e.candidate_id, key: e.candidate_id, label: e.item.label, path: e.item.label,
    aliases: e.is_included ? [`${e.origin_slot_id}:${e.item.id}`] : [],
    entry: e,
  }))
  const picked = new Set(values.map(value => choose(value, candidates, "item").id))
  return entries.filter(e => picked.has(e.candidate_id))
}
function blockMatchesModel(block, model) {
  return !block.model_families?.length || !model
    || block.model_families.includes(model.family) || block.model_families.includes(model.id)
}
function autoAttachMatchesModel(slot, model) {
  if (!slot.auto_attach) return false
  const families = slot.auto_attach.model_families
  if (families?.length && model && !families.includes(model.family) && !families.includes(model.id)) return false
  return slotMatchesModel(slot, model)
}
function collectRecipeSlotIds(data, recipe) {
  const explicit = new Set()
  const absorbed = new Set()
  const seenBlocks = new Set()
  function walkSeq(nodes) {
    for (const node of nodes) {
      if (node.kind === "slot") {
        explicit.add(node.slot_id)
        const slot = data.slots[node.slot_id]?.value
        for (const incId of slot?.include_slots ?? []) absorbed.add(incId)
      } else if (node.kind === "block" && !seenBlocks.has(node.block_id)) {
        seenBlocks.add(node.block_id)
        const block = data.blocks?.[node.block_id]?.value
        if (block) walkSeq(blockSequence(block))
      }
    }
  }
  walkSeq(recipeSequence(recipe))
  return { explicit, absorbed }
}
function autoAttachMounts(data, recipe, model) {
  const { explicit, absorbed } = collectRecipeSlotIds(data, recipe)
  const suppressed = new Set(recipe.suppress_slots ?? [])
  const mounts = []
  for (const doc of Object.values(data.slots ?? {})) {
    const slot = doc.value
    if (!slot.shared || !slot.auto_attach) continue
    if (explicit.has(slot.id) || absorbed.has(slot.id) || suppressed.has(slot.id)) continue
    if (!autoAttachMatchesModel(slot, model)) continue
    mounts.push({ slot_id: slot.id, mount_id: slot.id, allow_none: true, default: [], auto_attached: true })
  }
  return mounts
}
function emptyStage(recipeId = null) {
  return {
    schema: 2, active_recipe_id: recipeId,
    overlays: [], overlay_memory: {}, picks: {}, switch_notes: {},
    mode: "single", locked_from_image: null, source_blob: null,
    frozen_word_overrides: {}, frozen_adapters: {}, changed_picks: {}, orphaned_picks: [],
    run_positive: "", run_negative: "", param_overrides: {}, adapter_overrides: {},
    skip_upscale_once: false, vary: null, compare_seed: null,
  }
}

function stageFor(data) {
  const saved = data.workbench?.stage?.value
  const id = (saved ? saved.active_recipe_id : data.workbench?.active?.value?.recipe_id) ?? null
  const { schema: _schema, recipe_id: _recipe, ...stage } = clone(saved ?? data.workbench?.[draftKey(id)]?.value ?? {})
  return { ...emptyStage(id), ...stage }
}

// Two slots can hold items with the same id, so stored words also name the slot of their item.
function wordKey(entry) { return `${entry.origin_slot_id}:${entry.item.id}` }
function isOverlayPath(draft, path, embeddedBlocks = null) {
  return (draft?.overlays ?? []).some(id => !embeddedBlocks?.has(id) && path.startsWith(`@${id}/`))
}

function findLiveSlotEntry(data, slot, chosen) {
  if (!slot) return null
  const entries = effectiveSlotItems(data, slot)
  if (chosen.origin_slot_id) return entries.find(e => e.origin_slot_id === chosen.origin_slot_id && e.item.id === chosen.id) ?? null
  const cid = chosen.candidate_id ?? chosen.id
  return entries.find(e => e.candidate_id === cid) ?? entries.find(e => e.item.id === chosen.id) ?? null
}

function recipeEmbeddedBlockIds(data, recipe) {
  const ids = new Set()
  function walk(nodes) {
    for (const node of nodes) {
      if (node.kind !== "block" || ids.has(node.block_id)) continue
      ids.add(node.block_id)
      const block = data.blocks?.[node.block_id]?.value
      if (block) walk(blockSequence(block))
    }
  }
  walk(recipeSequence(recipe))
  return ids
}

function writeStage(mutation, stage) {
  mutation.set("workbench", "stage", stage)
  const legacyKey = draftKey(stage.active_recipe_id)
  if (mutation.data.workbench?.[legacyKey]) mutation.set("workbench", legacyKey, null)
}

function saveOverlayPicks(stage, blockId) {
  const prefix = `@${blockId}/`
  if (stage.vary?.target?.startsWith(prefix)) stage.vary = null
  const saved = {}
  for (const [path, val] of Object.entries(stage.picks ?? {})) {
    if (path.startsWith(prefix)) {
      saved[path] = clone(val)
      delete stage.picks[path]
    }
  }
  if (Object.keys(saved).length) stage.overlay_memory[blockId] = saved
  else delete stage.overlay_memory[blockId]
}

function restoreOverlayPicks(stage, blockId) {
  const saved = stage.overlay_memory?.[blockId]
  if (!saved) return
  for (const [path, val] of Object.entries(saved)) stage.picks[path] = clone(val)
}

function applyStagePartOp(data, stage, args) {
  const overlays = [...(stage.overlays ?? [])]
  stage.overlays = overlays
  const resolveIndex = raw => {
    if (typeof raw === "number") return raw
    if (typeof raw === "string" && raw.startsWith("part:")) {
      const rest = raw.slice(5)
      if (rest === "new") return overlays.length
      const idx = Number(rest)
      if (Number.isSafeInteger(idx)) return idx
    }
    return overlays.indexOf(raw)
  }
  if (args.op === "add_part" || args.op === "set_part") {
    const adding = args.op === "add_part"
    const idx = adding ? overlays.length : resolveIndex(args.path ?? args.index)
    if (idx < 0 || idx > overlays.length) fail("Choose a part to replace")
    const oldId = overlays[idx]
    const block = args.value ? assetPath(data, args.value, "block").doc.value : null
    if (block) {
      assertOverlayableBlock(block)
      if (block.id === oldId || adding && overlays.includes(block.id)) return
      if (recipeEmbeddedBlockIds(data, activeRecipe(data)).has(block.id)) fail(`Part '${block.name}' is already in this recipe`)
      if (overlays.includes(block.id)) fail(`Part '${block.name}' is already added`)
    }
    if (oldId) saveOverlayPicks(stage, oldId)
    if (block) {
      overlays.splice(idx, 1, block.id)
      restoreOverlayPicks(stage, block.id)
    } else overlays.splice(idx, 1)
    return
  }
  if (args.op === "remove_part") {
    const idx = resolveIndex(args.path ?? args.value)
    if (idx < 0 || idx >= overlays.length) fail("Choose a part to remove")
    const [oldId] = overlays.splice(idx, 1)
    saveOverlayPicks(stage, oldId)
    return
  }
  if (args.op === "move_part") {
    const idx = resolveIndex(args.path)
    if (idx < 0 || idx >= overlays.length) fail("Choose a part to move")
    const target = args.index != null ? integer(args.index, 0, overlays.length - 1, "Part position")
      : Math.max(0, Math.min(overlays.length - 1, idx + Number(args.value ?? 0)))
    const [id] = overlays.splice(idx, 1)
    overlays.splice(target, 0, id)
  }
}

function switchStageRecipe(data, catalog, prevRecipe, prevStage, nextRecipe, droppedOut = null) {
  const prevModel = prevStage.param_overrides?.model ?? prevRecipe.params?.model ?? prevRecipe.model ?? null
  const nextModel = nextRecipe.params?.model ?? nextRecipe.model ?? null
  const nextParams = clone(prevStage.param_overrides ?? {})
  delete nextParams.model
  if (prevModel !== nextModel) {
    for (const key of ["steps", "cfg", "sampler", "precision"]) delete nextParams[key]
  }
  const nextModelObj = models(catalog).find(m => m.id === nextModel)
  const strippedParams = stripFixedSamplingParams(nextParams, nextModelObj)
  const nextStage = {
    ...clone(prevStage),
    active_recipe_id: nextRecipe.id,
    picks: {},
    switch_notes: {},
    param_overrides: strippedParams,
    skip_upscale_once: false,
    locked_from_image: null, source_blob: null,
    frozen_word_overrides: {}, frozen_adapters: {}, changed_picks: {}, orphaned_picks: [],
  }
  const prevEmbedded = recipeEmbeddedBlockIds(data, prevRecipe)
  const nextEmbedded = recipeEmbeddedBlockIds(data, nextRecipe)
  for (const [path, val] of Object.entries(prevStage.picks ?? {})) {
    if (isOverlayPath(prevStage, path, prevEmbedded)) nextStage.picks[path] = clone(val)
  }
  const prevEntries = Object.entries(prevStage.picks ?? {}).filter(([path]) => !isOverlayPath(prevStage, path, prevEmbedded))
  const nextResolved = nextRecipe.id ? resolveGeneration(data, catalog, nextRecipe, nextStage, { allowEmpty: true }) : null
  if (prevStage.mode === "compare" && prevStage.vary?.target) {
    const vt = prevStage.vary.target
    const keepVary = SWEEP_PARAMETERS.includes(vt) || vt.startsWith("adapter:")
      || Boolean(nextResolved?.active.some(s => s.key === vt))
    if (!keepVary) nextStage.vary = null
  }
  if (!prevEntries.length || !nextRecipe.id) {
    pruneExitedSourceAdapters(data, catalog, nextRecipe, nextStage)
    return nextStage
  }
  const prevResolved = resolveGeneration(data, catalog, prevRecipe, prevStage, { allowEmpty: true })
  for (const [path, rawVal] of prevEntries) {
    if (/\/region:/.test(path)) {
      const targetReg = nextResolved?.active_regions?.find(r => r.key === path)
      if (targetReg) {
        try {
          const bound = resolveRegionBindInput(data, rawVal, targetReg.options)
          if (bound !== targetReg.defaultBind) nextStage.picks[path] = bound
        } catch {}
      }
      continue
    }
    const prevSlot = prevResolved.active.find(s => s.key === path)
    const prevPick = prevResolved.picks.find(p => p.path === path)
    if (!prevSlot || !prevPick) continue
    const originSlots = new Set(prevPick.items.map(i => i.origin_slot_id ?? prevSlot.slot.id))
    let target = nextResolved.active.find(s => s.key === path && !s.pinned)
      ?? nextResolved.active.find(s => !s.pinned && !isOverlayPath(nextStage, s.key, nextEmbedded) && s.slot.id === prevSlot.slot.id)
    if (!target && originSlots.size) {
      target = nextResolved.active.find(s => !s.pinned && !isOverlayPath(nextStage, s.key, nextEmbedded)
        && (originSlots.has(s.slot.id) || (s.slot.include_slots ?? []).some(id => originSlots.has(id))))
    }
    if (!target) {
      if (droppedOut) {
        droppedOut.push({
          path, slot_label: prevSlot.label,
          dropped: prevPick.items.map(i => i.label), fallback: null,
          reason: `${prevSlot.label} is not in ${nextRecipe.name}.`,
        })
      }
      continue
    }
    const targetItems = effectiveSlotItems(data, target.slot)
    if (!prevPick.items.length) {
      if (target.mount.allow_none ?? target.slot.allow_none) {
        const defIds = nextResolved.picks.find(p => p.path === target.key)?.items.map(i => i.candidate_id ?? i.id) ?? []
        if (defIds.length) nextStage.picks[target.key] = []
      }
      continue
    }
    const kept = []
    const dropped = []
    for (const chosen of prevPick.items) {
      const origin = chosen.origin_slot_id ?? prevSlot.slot.id
      const match = targetItems.find(e => e.origin_slot_id === origin && e.item.id === chosen.id)
      if (match) kept.push(match.candidate_id)
      else dropped.push(chosen)
    }
    if (kept.length && !dropped.length) {
      const defIds = nextResolved.picks.find(p => p.path === target.key)?.items.map(i => i.candidate_id ?? i.id) ?? []
      if (!same(kept, defIds)) nextStage.picks[target.key] = kept
    } else if (dropped.length) {
      const targetPick = nextResolved.picks.find(p => p.path === target.key)
      const defLabel = targetPick?.items.map(i => i.label).join(", ") || "None"
      const reason = `${dropped[0].label} is not in ${nextRecipe.name}. Using ${defLabel}.`
      const subjectName = recipe => data.subjects[recipe.subject_ids?.[0]]?.value.name
      const previous = subjectName(prevRecipe)
      const next = subjectName(nextRecipe)
      const text = previous && next && previous !== next
        ? `${dropped[0].label} belongs to ${previous}. Using ${defLabel}.`
        : reason
      nextStage.switch_notes[target.key] = { tone: "info", text, action: null }
      if (droppedOut) {
        droppedOut.push({
          path: target.key, slot_label: target.label,
          dropped: dropped.map(d => d.label), fallback: defLabel, reason,
        })
      }
    }
  }
  pruneExitedSourceAdapters(data, catalog, nextRecipe, nextStage)
  return nextStage
}

function frozenRequest(image) {
  const result = image.result ?? {}
  const effective = result.effective ?? {}
  const saved = image.provenance?.frozen_request ?? {}
  const prompt = effective.prompt ?? saved.prompt
  const hasRegionsPrompt = Array.isArray(saved.regions) && saved.regions.some(r => typeof r?.prompt === "string" && r.prompt.trim())
  if (!prompt && !hasRegionsPrompt && saved.operation !== "upscale") fail(`The original request for ${image.label} is unavailable`)
  if (saved.operation === "upscale") return { ...saved }
  const width = effective.width ?? result.width
  const height = effective.height ?? result.height
  return {
    ...saved, operation: "generate", model: effective.model ?? saved.model, prompt: prompt ?? "",
    negative_prompt: effective.negative_prompt ?? saved.negative_prompt,
    size: width && height ? { mode: "exact", width, height } : saved.size,
    steps: effective.steps ?? saved.steps, cfg: effective.cfg ?? saved.cfg, sampler: effective.sampler ?? saved.sampler,
    seed: result.seed ?? effective.seed ?? saved.seed, ...(effective.precision ? { precision: effective.precision } : {}),
    loras: result.loras?.map(lora => ({ path: lora.name ?? lora.path, scale: lora.scale })) ?? saved.loras,
  }
}

function replayBlockers(image, catalog) {
  const result = image.result ?? {}
  const frozen = result.effective ?? {}
  const modelId = frozen.model ?? image.provenance?.frozen_request?.model
  const model = catalog.models.find(model => model.id === modelId)
  const issues = []
  if (modelId && !model) issues.push(issue(`Model '${modelId}' is unavailable`, "/model", "error"))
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

function settingsFromImage(data, catalog, image) {
  const snapshot = image.provenance ?? {}
  const request = standardRequest(image)
  if (request.operation !== "generate") fail("Use settings from a generated image")
  const recipe = data.recipes[snapshot.recipe_id]?.value ?? EMPTY_RECIPE
  const known = new Map(itemPaths(data, recipe).filter(row => row.type === "slot").map(row => [row.key, row]))
  const restoredOverlays = []
  const partNames = {}
  for (const entry of snapshot.overlays ?? []) {
    const id = typeof entry === "string" ? entry : entry?.id
    if (!id) continue
    const block = data.blocks?.[id]?.value
    // A deleted part keeps its row and its name so Create can say so and offer Remove.
    restoredOverlays.push(id)
    if (!block && entry?.name) partNames[id] = entry.name
    if (block) {
      for (const row of blockSlotPaths(data, block, `@${block.id}/`)) known.set(row.key, row)
    }
  }
  const picks = dict()
  const changes = dict()
  const orphans = []
  const params = {
    ...snapshot.param_overrides, model: request.model, seed: request.seed, seed_policy: "fixed",
    size_mode: "pixels", width: request.size?.width, height: request.size?.height,
    steps: request.steps, cfg: request.cfg, sampler: request.sampler,
  }
  // A precision nobody chose stays out of the settings, unless the recipe now stores one.
  const { precision } = snapshot.draft ? request : snapshot.frozen_request ?? {}
  params.precision = precision ?? (recipe.params?.precision == null ? undefined : request.precision ?? null)
  const model = models(catalog).find(model => model.id === request.model)
  const restored = {
    ...emptyStage(recipe.id), overlays: restoredOverlays, part_names: partNames,
    locked_from_image: image.label, source_blob: image.blob_hash,
    picks, changed_picks: changes, orphaned_picks: orphans, param_overrides: stripFixedSamplingParams(params, model),
    run_positive: snapshot.run_positive ?? request.prompt, run_negative: snapshot.run_negative ?? request.negative_prompt ?? "",
    adapter_overrides: snapshot.adapter_overrides ?? {},
  }
  const snapLayout = snapshot.layout
  if (snapLayout?.block_id && Array.isArray(snapLayout.regions)) {
    const liveBlock = data.blocks?.[snapLayout.block_id]?.value
    const activeIds = new Set([...restoredOverlays, ...recipeEmbeddedBlockIds(data, recipe)])
    if (liveBlock?.layout && activeIds.has(liveBlock.id)) {
      const liveLayout = normalizeLayout(liveBlock.layout)
      const liveById = new Map(liveLayout.regions.map(r => [r.id, r]))
      for (const savedReg of snapLayout.regions) {
        const liveReg = liveById.get(savedReg.id)
        const savedBind = savedReg.bind
        if (!liveReg || typeof savedBind !== "string") continue
        if (!isValidRegionBind(data, savedBind, null)) continue
        const defaultBind = liveReg.bind ?? "self"
        if (savedBind !== defaultBind) picks[`@${liveBlock.id}/region:${liveReg.id}`] = savedBind
      }
    }
  }
  if (!snapshot.picks) return restored
  for (const [at, entry] of imagePicks(snapshot).entries()) {
    const match = known.get(entry.path)
    const slot = match?.doc.value
    const selected = []
    for (const [index, oldItem] of entry.items.entries()) {
      const ancestor = orphans.find(orphan => entry.path.startsWith(`${orphan.path}=${orphan.item.id}/`))
      if (ancestor) {
        let row = ancestor.entries.find(row => row.path === entry.path)
        if (!row) ancestor.entries.push(row = { ...entry, items: [] })
        row.items.push(oldItem)
        continue
      }
      const live = findLiveSlotEntry(data, slot, oldItem)
      if (live) {
        selected.push(live.candidate_id)
        if (payloadChanges(live.item, snapshot.picks[at].items[index].payload).length) {
          const row = changes[entry.path] ??= []
          row.push({ id: wordKey(live), payload: oldItem.payload })
        }
      } else {
        orphans.push({
          key: `orphan:${entry.path}=${oldItem.origin_slot_id ?? entry.slot_id}:${oldItem.id}`, path: entry.path, depth: entry.depth,
          slot_id: slot?.id ?? entry.slot_id, label: `${entry.slot_label} · ${oldItem.label}`, item: oldItem,
          at: selected.length, entries: [{ ...entry, items: [oldItem] }],
        })
      }
    }
    if (match && !match.mount.pinned) picks[entry.path] = selected
  }
  return restored
}

const SWEEP_PARAMETERS = ["prompt", "cfg", "steps", "sampler", "precision", "model", "seed"]
function varyTarget(resolved, target) {
  if (SWEEP_PARAMETERS.includes(target)) return { key: target, label: target === "cfg" ? "CFG" : target === "prompt" ? "Prompt" : target }
  if (target.startsWith("added_part:")) {
    const part = resolved.part_rows.find(row => row.key === target.slice(11) && row.value)
    if (!part) fail("Choose an added part")
    return { key: target, part, label: part.kind_label }
  }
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
function variedDraft(data, draft, target, value, sharedSeed) {
  const params = { ...draft.param_overrides, seed: sharedSeed }
  let label = String(value)
  if (target.part) {
    const copy = { ...draft, picks: { ...draft.picks }, overlay_memory: { ...draft.overlay_memory }, param_overrides: params }
    applyStagePartOp(data, copy, { op: "set_part", path: target.part.key, value })
    return { draft: copy, label: data.blocks[value]?.value.name ?? label }
  }
  if (target.slot) {
    const { slot, mount, path, key } = target.slot
    const entries = selectSlotEntries(slot, mount, value, path, data)
    label = entries.map(e => e.item.label).join(", ") || (mount.none_label ?? slot.none_label ?? "None")
    return {
      draft: { ...draft, picks: { ...draft.picks, [key]: entries.map(e => e.candidate_id) }, param_overrides: params }, label,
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
  if (["model", "sampler", "precision"].includes(target.key)) text(value, target.label)
  if (target.key === "precision") for (const key of ["steps", "sampler"]) delete params[key]
  params[target.key] = value
  return { draft: { ...draft, param_overrides: params }, label }
}
