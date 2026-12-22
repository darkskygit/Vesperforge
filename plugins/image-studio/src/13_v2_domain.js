const BLOCK_KINDS = ["scene", "camera", "effect", "model_default", "fragment"]
const BLOCK_POSITIONS = ["first", "last"]
const AUTO_ATTACH_ANCHORS = ["before_prompt", "overlays", "tail"]
const STAGE_UNDO_RING = []

function blockKind(block) {
  if (block && BLOCK_KINDS.includes(block.kind)) return block.kind
  return block?.overlayable === true ? "scene" : "fragment"
}
function isOverlayableKind(kind) { return kind === "scene" || kind === "camera" || kind === "effect" }
function assertOverlayableBlock(block) {
  if (block && !isOverlayableKind(blockKind(block))) {
    fail(`Part '${block.name ?? block.id}' (${blockKind(block)}) cannot be added as a scene/camera/effect part`)
  }
}

function normalizeBlockKindAndPosition(block, current, input) {
  if (owns(input, "kind")) {
    if (!BLOCK_KINDS.includes(input.kind)) fail(`Invalid part kind '${input.kind}'`)
    block.kind = input.kind
  } else if (owns(input, "overlayable")) {
    const curKind = blockKind(current)
    block.kind = input.overlayable ? (isOverlayableKind(curKind) ? curKind : "scene") : "fragment"
  } else {
    block.kind = blockKind(block)
  }
  block.overlayable = isOverlayableKind(block.kind)
  if (owns(input, "position")) {
    if (input.position == null) delete block.position
    else if (!BLOCK_POSITIONS.includes(input.position)) fail(`Invalid part position '${input.position}'`)
    else block.position = input.position
  }
}

function normalizeItemFragments(item, input) {
  if (owns(input, "blocks")) {
    if (!Array.isArray(input.blocks)) fail("Item blocks must be a list")
    item.blocks = input.blocks.map(idOf)
  }
  if (owns(input, "after_positive")) {
    if (input.after_positive != null && typeof input.after_positive !== "string") fail("after_positive must be text")
    item.after_positive = input.after_positive ?? ""
  }
}

function checkItemBlocks(data, item) {
  if (item.blocks != null) {
    if (!Array.isArray(item.blocks)) fail(`Item '${item.id}' blocks must be a list`)
    for (const bid of item.blocks) {
      if (!data.blocks?.[idOf(bid)]) fail(`Item '${item.id}' references missing part '${bid}'`)
    }
  }
  if (item.after_positive != null && typeof item.after_positive !== "string") {
    fail(`Item '${item.id}' after_positive must be text`)
  }
}

function* executeDocBatch(ops, chunked, mutation) {
  let result
  try {
    if (chunked && ops.length > 64) {
      result = []
      for (let i = 0; i < ops.length; i += 64) result.push(...(yield documentRpc("batch", { ops: ops.slice(i, i + 64) })))
    } else {
      result = yield documentRpc("batch", { ops })
    }
  } catch (error) {
    invalidateStudioIndex()
    throw error
  }
  if (Array.isArray(result)) {
    let idx = 0
    for (const edit of mutation.edits.values()) {
      const rev = result[idx++]?.rev
      const col = mutation.data[edit.collection]
      if (col && col[edit.key] && rev != null) col[edit.key].rev = rev
    }
  }
  updateIndexFromMutation(mutation, result)
  return result
}

function autoAttachAnchor(slot) {
  return AUTO_ATTACH_ANCHORS.includes(slot?.auto_attach?.anchor) ? slot.auto_attach.anchor : "before_prompt"
}

function modelDefaultBlocks(data, model) {
  if (!model) return []
  return Object.values(data.blocks ?? {})
    .map(d => d.value)
    .filter(b => blockKind(b) === "model_default" && b.model_families?.length && blockMatchesModel(b, model))
    .sort((a, b) => byText(a.id, b.id))
}

function emitItemFragments(data, item, itemSource, opts, addSegment) {
  for (const blockId of item.blocks ?? []) {
    const block = data.blocks?.[blockId]?.value
    if (!block) continue
    const src = { ...itemSource, label: `Part · ${block.name}`, route: `block:${block.id}` }
    addSegment(block.positive ?? "", src, "positive", { ...opts, originKey: `block:${block.id}` })
    addSegment(block.negative ?? "", src, "negative", { ...opts, originKey: `block:${block.id}` })
  }
  if (item.after_positive) {
    addSegment(item.after_positive, itemSource, "positive", { ...opts, originKey: null, allowRepeat: true })
  }
}

function stripFixedSamplingParams(params, model) {
  if (!params || !model?.image_capabilities) return params
  const caps = model.image_capabilities
  const next = { ...params }
  if (caps.steps?.fixed != null) delete next.steps
  if (caps.cfg == null || caps.cfg.min === caps.cfg.max) delete next.cfg
  if ((caps.samplers ?? []).length <= 1) delete next.sampler
  return next
}

function collectSourceAdapterFiles(data, catalog, recipe, draft) {
  const probe = { ...clone(draft), adapter_overrides: {} }
  return new Set(resolveGeneration(data, catalog, recipe, probe, { allowEmpty: true }).adapters.map(a => a.file))
}

function pruneExitedSourceAdapters(data, catalog, recipe, draft) {
  const overrides = draft.adapter_overrides
  if (!overrides || !Object.keys(overrides).length) return
  const active = collectSourceAdapterFiles(data, catalog, recipe, draft)
  for (const [file, ov] of Object.entries(overrides)) {
    if (ov?.from_source && !ov.standalone && !active.has(file)) delete overrides[file]
  }
}

function applyAdapterStageOp(data, catalog, recipe, draft, args) {
  const model = draft.param_overrides?.model ?? recipe.params?.model ?? recipe.model ?? null
  const file = resolveAdapterKey(data, args.file ?? args.id, model).file
  const fromSources = collectSourceAdapterFiles(data, catalog, recipe, draft)
  const prev = draft.adapter_overrides?.[file]
  if (args.op === "remove_adapter") {
    if (!fromSources.has(file) && !prev) return
    if (prev?.standalone && !fromSources.has(file)) {
      delete draft.adapter_overrides[file]
      return
    }
    draft.adapter_overrides[file] = {
      ...prev, weights: false, enabled: false, use_sets: [], keep_words: false, removed: true,
      from_source: fromSources.has(file) || Boolean(prev?.from_source),
      standalone: Boolean(prev?.standalone),
    }
    return
  }
  if (args.op === "restore_adapter") {
    if (prev?.removed) delete draft.adapter_overrides[file]
    return
  }
  const merged = adapterOptions(draft.adapter_overrides, [{ file, ...args.value }], data, model)
  const next = merged[file]
  if (fromSources.has(file) && !prev?.standalone) {
    next.from_source = true
    delete next.standalone
  } else if (!fromSources.has(file) && !prev?.from_source) {
    next.standalone = true
  }
  delete next.removed
  draft.adapter_overrides = merged
}

function pushStageUndo(beforeStage, afterRev, label) {
  const token = `undo-${Date.now()}-${nextSerial()}`
  STAGE_UNDO_RING.push({ token, before_stage: clone(beforeStage), after_rev: afterRev, label, used: false })
  if (STAGE_UNDO_RING.length > 8) STAGE_UNDO_RING.shift()
  return { label, tool: "studio.workbench", args: { op: "stage_undo", token } }
}

function* resetOrClearStage(data, mutation, op, caller) {
  const prev = stageFor(data)
  const next = emptyStage(prev.active_recipe_id)
  if (op === "reset_stage") {
    next.run_positive = prev.run_positive
    next.run_negative = prev.run_negative
    next.overlay_memory = clone(prev.overlay_memory ?? {})
  }
  writeStage(mutation, next)
  const label = op === "reset_stage" ? "Reset stage" : "Clear draft"
  yield* commit(mutation, { lines: [label] }, caller, false)
  const undo = pushStageUndo(prev, data.workbench?.stage?.rev ?? 0, label)
  return { content: JSON.stringify({ message: label, undo }), undo }
}

function* applyStageUndo(data, mutation, token, caller) {
  const entry = STAGE_UNDO_RING.find(row => row.token === token)
  if (!entry || entry.used) fail("Undo token is unavailable or already used")
  if ((data.workbench?.stage?.rev ?? 0) !== entry.after_rev) {
    fail("Stage changed since then. Undo is no longer valid.")
  }
  writeStage(mutation, entry.before_stage)
  yield* commit(mutation, { lines: [`Undid ${entry.label}`] }, caller, false)
  entry.used = true
  return { content: `Undid ${entry.label}` }
}

function computeChangedSince(data, catalog, image) {
  const prov = image.provenance ?? {}
  const changes = []
  const seenFrags = new Set()
  const seenDeleted = new Set()
  const modelId = image.result?.effective?.model ?? prov.frozen_request?.model ?? null
  for (const src of prov.sources ?? []) {
    if (!src.route?.startsWith("block:") || (src.channel !== "positive" && src.channel !== "negative")) continue
    const bid = src.route.slice(6)
    const key = `${bid}:${src.channel}`
    if (seenFrags.has(key)) continue
    seenFrags.add(key)
    const live = data.blocks?.[bid]?.value
    if (!live) {
      if (!seenDeleted.has(bid)) {
        seenDeleted.add(bid)
        changes.push({ kind: "part", id: bid, label: src.label, field: src.channel, was: src.text, now: null, status: "deleted" })
      }
    } else if (!Array.isArray(live.sequence)) {
      const liveText = src.channel === "positive" ? (live.positive ?? "") : (live.negative ?? "")
      if (liveText !== src.text) {
        changes.push({ kind: blockKind(live), id: bid, label: live.name, field: src.channel, was: src.text, now: liveText, status: "changed" })
      }
    }
  }
  for (const entry of prov.picks ?? []) {
    const slot = data.slots?.[entry.slot_id]?.value
    for (const chosen of entry.items ?? []) {
      const live = findLiveSlotEntry(data, slot, chosen)?.item
      if (!live) {
        changes.push({ kind: "item", id: `${entry.slot_id}=${chosen.id}`, label: chosen.label, field: "positive", was: chosen.payload?.positive ?? "", now: null, status: "deleted" })
      } else if (!same(payloadOf(live), payloadOf(chosen.payload ?? {}))) {
        changes.push({ kind: "item", id: `${entry.slot_id}=${chosen.id}`, label: live.label, field: "positive", was: chosen.payload?.positive ?? "", now: live.positive ?? "", status: "changed" })
      }
    }
  }
  for (const a of prov.adapters ?? []) {
    const file = safeFileName(a.path ?? a.name ?? "")
    const { entry, adapter } = profileFor(data, catalog, file, modelId)
    if (!adapter && catalog.loras_complete !== false) {
      changes.push({ kind: "adapter", id: entry.id ?? file, label: entry.label ?? file, field: "file", was: file, now: null, status: "file_missing" })
    }
  }
  return changes
}

function* continueFromImage(data, catalog, mutation, imageRef, mode, caller) {
  const prev = stageFor(data)
  const image = yield* lineageSource(yield* lookupImage(imageRef))
  const base = settingsFromImage(data, image)
  const model = models(catalog).find(m => m.id === base.param_overrides?.model)
  base.param_overrides = stripFixedSamplingParams(base.param_overrides, model)
  const changedSince = computeChangedSince(data, catalog, image)
  if (mode === "continue_as_it_was") {
    const frozen = dict()
    const sources = image.provenance?.sources ?? []
    for (const entry of image.provenance?.picks ?? []) {
      const row = dict()
      const pathSources = sources.filter(s => s.path === entry.path && !s.deduped && !s.route?.startsWith("adapter:"))
      const restPos = [], restNeg = []
      const ownPos = (entry.items ?? []).map(it => (it.payload?.positive ?? "").trim()).filter(Boolean)
      const ownNeg = (entry.items ?? []).map(it => (it.payload?.negative ?? "").trim()).filter(Boolean)
      for (const s of pathSources) {
        const txt = (s.full_text ?? s.text ?? "").trim()
        if (s.channel === "positive") {
          const i = ownPos.indexOf(txt)
          if (i >= 0 && !s.route?.startsWith("block:")) ownPos.splice(i, 1)
          else restPos.push({ ...s })
        } else if (s.channel === "negative") {
          const i = ownNeg.indexOf(txt)
          if (i >= 0 && !s.route?.startsWith("block:")) ownNeg.splice(i, 1)
          else restNeg.push({ ...s })
        }
      }
      const afterPos = joinSegmentListWithRanges(restPos, "positive")
      const afterNeg = joinSegmentListWithRanges(restNeg, "negative")
      for (let i = 0; i < (entry.items ?? []).length; i++) {
        const item = entry.items[i]
        const payload = clone(item.payload ?? {})
        if (i === (entry.items.length - 1)) {
          if (afterPos) payload.frozen_after_positive = afterPos
          if (afterNeg) payload.frozen_after_negative = afterNeg
        }
        payload.frozen_blocks = true
        row[item.id] = payload
      }
      if (Object.keys(row).length) frozen[entry.path] = row
      for (const orph of base.orphaned_picks ?? []) {
        if (orph.path !== entry.path) continue
        const lastEntry = orph.entries?.[orph.entries.length - 1]
        const lastItem = lastEntry?.items?.[lastEntry.items.length - 1]
        if (lastItem?.payload) {
          if (afterPos) lastItem.payload.frozen_after_positive = afterPos
          if (afterNeg) lastItem.payload.frozen_after_negative = afterNeg
        }
      }
    }
    const blockPaths = new Set(sources.filter(s => s.path?.startsWith("block:") && !s.deduped && !s.route?.startsWith("adapter:")).map(s => s.path))
    for (const bPath of blockPaths) {
      const bSources = sources.filter(s => s.path === bPath && !s.deduped && !s.route?.startsWith("adapter:"))
      frozen[bPath] = {
        positive: joinSegmentListWithRanges(bSources.map(s => ({ ...s })), "positive"),
        negative: joinSegmentListWithRanges(bSources.map(s => ({ ...s })), "negative"),
      }
    }
    base.frozen_word_overrides = frozen
  } else {
    const orphanPaths = new Set((base.orphaned_picks ?? []).map(o => o.path))
    for (const p of orphanPaths) {
      if (Array.isArray(base.picks?.[p]) && base.picks[p].length === 0) delete base.picks[p]
    }
    base.frozen_word_overrides = {}
    base.changed_picks = {}
    base.orphaned_picks = []
    base.locked_from_image = null
  }
  writeStage(mutation, { ...emptyStage(base.active_recipe_id), ...base })
  const label = mode === "continue_as_it_was"
    ? `Continue ${image.label} as it was`
    : `Continue ${image.label} with current recipe`
  yield* commit(mutation, { lines: [label] }, caller, false)
  const undo = pushStageUndo(prev, data.workbench?.stage?.rev ?? 0, label)
  return { content: JSON.stringify({ message: label, changed_since: changedSince, undo }), changed_since: changedSince, undo }
}

function joinSegmentListWithRanges(list, channel) {
  let acc = ""
  let bytePos = 0
  let prevRow = null
  for (const row of list) {
    if (row.channel !== channel || row.deduped) continue
    const seg = row.full_text ?? row.text
    if (!seg || !seg.trim()) continue
    if (!prevRow) {
      row.byte_start = 0
      acc = seg
      bytePos = utf8Size(seg)
      row.byte_end = bytePos
    } else if (row.join_before == null) {
      const trimmed = acc.replace(/[ \t]*,[ \t]*$/, "")
      const trimmedBytes = utf8Size(trimmed)
      if (trimmedBytes !== bytePos) prevRow.byte_end = trimmedBytes
      bytePos = trimmedBytes + 2
      row.byte_start = bytePos
      acc = trimmed + ", " + seg
      bytePos += utf8Size(seg)
      row.byte_end = bytePos
    } else {
      bytePos += utf8Size(row.join_before)
      row.byte_start = bytePos
      acc = acc + row.join_before + seg
      bytePos += utf8Size(seg)
      row.byte_end = bytePos
    }
    prevRow = row
  }
  return acc
}

function annotateKeptByteLen(build, report) {
  const issueRow = (report?.issues ?? []).find(row => row.pointer === "/prompt" && typeof row.kept_byte_len === "number")
  const kept = issueRow ? issueRow.kept_byte_len : null
  for (const row of build ?? []) {
    if (row.channel !== "positive" || row.byte_start == null) continue
    row.truncated = kept != null && row.byte_start >= kept
    row.cut_from_byte = kept != null && row.byte_start < kept && kept < row.byte_end ? kept - row.byte_start : null
  }
  return kept
}

function* makeOwnCopyOp(data, mutation, args, caller) {
  const row = assetPath(data, args.path, "item", activeRecipe(data))
  const slot = row.doc.value
  const item = row.item
  if (!item.blocks?.length) return { content: "No shared fragments to copy" }
  const seenBlocks = new Set()
  const posParts = [item.positive]
  const negParts = [item.negative]
  for (const bid of item.blocks) {
    if (seenBlocks.has(bid)) continue
    seenBlocks.add(bid)
    const block = data.blocks?.[bid]?.value
    if (!block) continue
    posParts.push(block.positive)
    negParts.push(block.negative)
  }
  posParts.push(item.after_positive)
  const next = {
    ...item,
    positive: posParts.filter(Boolean).join(", "),
    negative: negParts.filter(Boolean).join(", "),
  }
  delete next.blocks
  delete next.after_positive
  const idx = slot.items.indexOf(item)
  itemEdit(mutation, slot, next, idx, item, idx)
  checkGraph(data)
  return yield* commit(mutation, { path: row.path, lines: [`~ Own copy ${row.path}`] }, caller)
}

function resolveLiveAdapterDoc(data, entry) {
  if (entry.id && data.adapters?.[entry.id]?.value) return { id: entry.id, doc: data.adapters[entry.id].value }
  if (entry.file) {
    const match = Object.values(data.adapters ?? {}).map(d => d.value)
      .find(a => a.file === entry.file && (!entry.model || !a.model || a.model === entry.model))
    if (match) return { id: match.id, doc: match }
  }
  return { id: entry.id, doc: null }
}

function* fillApplyOp(data, catalog, mutation, args, caller) {
  const entries = Array.isArray(args.value) ? args.value : queryFillPreview(data, catalog, { ids: args.ids }).entries
  const conflicts = []
  let applied = 0
  for (const entry of entries) {
    const { id: liveId, doc } = resolveLiveAdapterDoc(data, entry)
    const patch = { file: entry.file }
    for (const f of entry.fields ?? []) {
      if (!f.will_fill) continue
      const liveFilled = f.field === "label"
        ? Boolean(doc?.label)
        : f.field === "model"
          ? Boolean(doc?.model)
          : adapterHasTriggerWords(doc)
      if (liveFilled) {
        conflicts.push({ id: liveId ?? entry.id, field: f.field, reason: "already_filled" })
        continue
      }
      if (f.field === "label") patch.label = f.suggested
      else if (f.field === "model") patch.model = f.suggested
      else if (f.field === "trigger_words") {
        if (doc?.prompt_sets?.length) {
          const sets = clone(doc.prompt_sets)
          const target = sets.find(s => s.id === "triggers") ?? sets.find(s => !(s.positive ?? "").trim())
          if (target) target.positive = f.suggested
          else sets.push({ id: "triggers", label: "Triggers", positive: f.suggested, negative: "" })
          patch.prompt_sets = sets
        } else {
          patch.prompt_sets = [{ id: "triggers", label: "Triggers", positive: f.suggested, negative: "" }]
          if (!doc) patch.default_sets = ["triggers"]
        }
      }
      applied++
    }
    if (Object.keys(patch).length > 1) saveAdapter(mutation, catalog, { path: liveId ?? entry.id, adapter: patch })
  }
  const res = applied
    ? yield* commit(mutation, { path: "Fill in adapters", lines: [`~ Filled ${applied} empty fields`] }, caller)
    : { content: "No empty fields to fill" }
  return { content: JSON.stringify({ message: res.content, applied, conflicts }), applied, conflicts }
}

function choiceLabel(picks) {
  const names = picks.filter(row => row.modified && !row.pinned).map(row => row.selection_label)
  if (!names.length) return null
  return names.slice(0, 2).join(" · ") + (names.length > 2 ? ` +${names.length - 2}` : "")
}

function orphanNote(text, orph) {
  return { tone: "warning", text, action: { op: "dismiss_orphan", path: orph.key, label: "Dismiss" }, recreate: orph.can_recreate ? orph.key : null }
}

function orphanRow(orph, section, ownerKey, slotId) {
  return {
    key: orph.key, section, owner_key: ownerKey, row_kind: "orphan_field", label: orph.label, slot_id: slotId,
    value: orph.detail ?? "", options: [], depth: orph.depth, modified: true, note: orphanNote(orph.note, orph), edit: null,
  }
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
      const variant = variedDraft(data, draft, target, value, shared)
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
