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
  const allowed = forBlock ? ["block", "slot", "inline"] : ["block", "slot", "inline", "run_prompt", "overlays"]
  if (!allowed.includes(node.kind)) fail(`Invalid sequence node kind '${node.kind}'`)
  rejectUnknownKeys(node, ["kind", "join_before", "neg_join_before", "allow_repeat", ...SEQUENCE_FIELDS[node.kind]], `${node.kind} sequence entry`)
  const out = { kind: node.kind }
  if (node.join_before != null) {
    if (typeof node.join_before !== "string") fail("join_before must be text")
    out.join_before = node.join_before
  }
  if (node.neg_join_before != null) {
    if (typeof node.neg_join_before !== "string") fail("neg_join_before must be text")
    out.neg_join_before = node.neg_join_before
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
    if (node.positive != null) {
      if (typeof node.positive !== "string") fail("positive must be text")
      out.positive = node.positive
    }
    if (node.negative != null) {
      if (typeof node.negative !== "string") fail("negative must be text")
      out.negative = node.negative
    }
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
  if (Array.isArray(recipe.sequence)) {
    const nodes = recipe.sequence.map(node => ({ ...node }))
    if (!nodes.some(node => node.kind === "overlays")) {
      const promptIdx = nodes.findIndex(node => node.kind === "run_prompt")
      if (promptIdx >= 0) nodes.splice(promptIdx, 0, { kind: "overlays" })
      else nodes.push({ kind: "overlays" })
    }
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
  for (const mount of (recipe.slots ?? []).filter(mount => !mount.after_prompt)) {
    nodes.push({ kind: "slot", ...mount })
  }
  nodes.push({ kind: "overlays" })
  nodes.push({ kind: "run_prompt" })
  for (const mount of (recipe.slots ?? []).filter(mount => mount.after_prompt)) {
    nodes.push({ kind: "slot", ...mount })
  }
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
    frozen_word_overrides: {}, changed_picks: {}, orphaned_picks: [],
    run_positive: "", run_negative: "", param_overrides: {}, adapter_overrides: {},
    skip_upscale_once: false, vary: null, compare_seed: null,
  }
}

function stageFor(data) {
  const saved = data.workbench?.stage?.value
  if (saved) {
    return {
      ...emptyStage(saved.active_recipe_id ?? null), ...saved,
      overlays: Array.isArray(saved.overlays) ? [...saved.overlays] : [],
      overlay_memory: saved.overlay_memory ? clone(saved.overlay_memory) : {},
      picks: saved.picks ? clone(saved.picks) : {},
      switch_notes: saved.switch_notes ? clone(saved.switch_notes) : {},
      param_overrides: saved.param_overrides ? clone(saved.param_overrides) : {},
      adapter_overrides: saved.adapter_overrides ? clone(saved.adapter_overrides) : {},
    }
  }
  const activeId = data.workbench?.active?.value?.recipe_id ?? null
  const legacy = draftFor(data, activeId)
  return {
    ...emptyStage(activeId),
    picks: clone(legacy.picks ?? {}),
    mode: legacy.mode ?? "single",
    locked_from_image: legacy.locked_from_image ?? null,
    source_blob: legacy.source_blob ?? null,
    frozen_word_overrides: clone(legacy.frozen_word_overrides ?? {}),
    changed_picks: clone(legacy.changed_picks ?? {}),
    orphaned_picks: clone(legacy.orphaned_picks ?? []),
    run_positive: legacy.run_positive ?? "",
    run_negative: legacy.run_negative ?? "",
    param_overrides: clone(legacy.param_overrides ?? {}),
    adapter_overrides: clone(legacy.adapter_overrides ?? {}),
    vary: legacy.vary ? clone(legacy.vary) : null,
    compare_seed: legacy.compare_seed ?? null,
  }
}

function isOverlayPath(draft, path, embeddedBlocks = null) {
  return (draft?.overlays ?? []).some(id => !embeddedBlocks?.has(id) && path.startsWith(`@${id}/`))
}

function findLiveSlotEntry(data, slot, chosen) {
  if (!slot) return null
  const entries = effectiveSlotItems(data, slot)
  if (chosen.origin_slot_id) {
    const byOrigin = entries.find(e => e.origin_slot_id === chosen.origin_slot_id && e.item.id === chosen.id)
    if (byOrigin) return byOrigin
  }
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
  mutation.set("workbench", "active", { schema: 1, recipe_id: stage.active_recipe_id })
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
  const embedded = recipeEmbeddedBlockIds(data, activeRecipe(data))
  if (args.op === "add_part") {
    const block = assetPath(data, args.value, "block").doc.value
    assertOverlayableBlock(block)
    if (embedded.has(block.id)) fail(`Part '${block.name}' is already in this recipe`)
    if (overlays.includes(block.id)) return
    overlays.push(block.id)
    restoreOverlayPicks(stage, block.id)
    return
  }
  if (args.op === "set_part") {
    const idx = resolveIndex(args.path ?? args.index)
    if (idx === overlays.length || idx < 0 && args.path === "part:new") {
      if (!args.value) return
      const block = assetPath(data, args.value, "block").doc.value
      assertOverlayableBlock(block)
      if (embedded.has(block.id)) fail(`Part '${block.name}' is already in this recipe`)
      if (overlays.includes(block.id)) fail(`Part '${block.name}' is already added`)
      overlays.push(block.id)
      restoreOverlayPicks(stage, block.id)
      return
    }
    if (idx < 0 || idx >= overlays.length) fail("Choose a part to replace")
    const oldId = overlays[idx]
    if (!args.value) {
      saveOverlayPicks(stage, oldId)
      overlays.splice(idx, 1)
      return
    }
    const block = assetPath(data, args.value, "block").doc.value
    assertOverlayableBlock(block)
    if (block.id === oldId) return
    if (embedded.has(block.id)) fail(`Part '${block.name}' is already in this recipe`)
    if (overlays.includes(block.id)) fail(`Part '${block.name}' is already added`)
    saveOverlayPicks(stage, oldId)
    overlays[idx] = block.id
    restoreOverlayPicks(stage, block.id)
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
    for (const key of ["steps", "cfg", "sampler"]) delete nextParams[key]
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
    frozen_word_overrides: {}, changed_picks: {}, orphaned_picks: [],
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
      nextStage.switch_notes[target.key] = { tone: "info", text: reason, action: null }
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

function settingsFromImage(data, image) {
  const snapshot = image.provenance ?? {}
  const request = frozenRequest(image)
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
  const restored = {
    ...emptyStage(recipe.id), overlays: restoredOverlays, part_names: partNames,
    locked_from_image: image.label, source_blob: image.blob_hash,
    picks, changed_picks: changes, orphaned_picks: orphans, param_overrides: params,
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
      const live = findLiveSlotEntry(data, slot, oldItem)
      if (live) {
        selected.push(live.candidate_id)
        if (!same(payloadOf(live.item), payloadOf(oldItem.payload))) {
          const row = changes[entry.path] ??= []
          row.push({ id: live.item.id, payload: oldItem.payload })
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
