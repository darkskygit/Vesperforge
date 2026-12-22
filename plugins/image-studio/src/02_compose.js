function resolveGeneration(data, catalog, recipe, draft, options = {}) {
  const rawParams = { ...recipe.params, ...draft.param_overrides }
  const modelId = rawParams.model ?? recipe.model ?? models(catalog).find(model => model.default)?.id ?? (models(catalog).length === 1 ? models(catalog)[0].id : undefined)
  const model = models(catalog).find(model => model.id === modelId)
  const params = { ...stripFixedSamplingParams(recipe.params ?? {}, model), ...draft.param_overrides }
  const activeModel = model ?? (modelId && { id: modelId })
  const issues = []
  const rows = []
  const partRows = []
  const active = []
  const picks = []
  const layoutBlocks = []
  const adapterMap = new Map()
  const adapterOverrides = dict(draft.adapter_overrides)
  const seenSets = new Map()
  const seenPositiveOrigins = new Set()
  const seenNegativeOrigins = new Set()
  const build = []
  const displayedOrphans = new Set()
  const overrides = dict(draft.picks)
  const switchNotes = dict(draft.switch_notes)
  const overlays = Array.isArray(draft.overlays) ? draft.overlays : []
  const visited = new Set()

  function addSegment(raw, source, channel, opts = {}) {
    if (typeof raw !== "string" || !raw.trim()) return false
    const seen = channel === "positive" ? seenPositiveOrigins : seenNegativeOrigins
    const originKey = opts.allowRepeat ? null : (opts.originKey || null)
    const deduped = Boolean(originKey && seen.has(originKey))
    if (originKey) seen.add(originKey)
    let joinBefore = opts.joinBefore
    if (!deduped && opts.pendingJoin && joinBefore === undefined) {
      joinBefore = opts.pendingJoin[channel]
      opts.pendingJoin[channel] = undefined
    }
    build.push({
      ...source, channel, text: raw.split("\n")[0], full_text: raw,
      deduped, once: deduped, join_before: joinBefore, origin_key: originKey,
      scope: opts.scope ?? source.scope ?? null, slot_ids: opts.slotIds ?? source.slot_ids ?? null,
    })
    return !deduped
  }

  // An image keeps the word groups its adapters had. Groups it did not use stay as they are now.
  function adapterEntry(file) {
    const { entry } = profileFor(data, catalog, file, modelId)
    const frozen = draft.frozen_adapters?.[file]
    if (!frozen) return entry
    const sets = (entry.prompt_sets ?? []).map(set => frozen.prompt_sets.find(old => old.id === set.id) ?? set)
    for (const old of frozen.prompt_sets) if (!sets.includes(old)) sets.push(old)
    return { ...entry, default_sets: frozen.default_sets, prompt_sets: sets }
  }

  function binding(bind, source, recordSource = true, opts = {}) {
    const file = resolveAdapterKey(data, bind.file, modelId).file
    const override = adapterOverrides[file] ?? (bind.file !== file ? adapterOverrides[bind.file] : undefined)
    const ovW = override?.weights != null ? Boolean(override.weights) : override?.enabled
    const bdW = bind.weights != null ? Boolean(bind.weights) : bind.enabled
    if (!adapterMap.has(file)) {
      const entry = adapterEntry(file)
      const defaultScale = entry.default_scale ?? 1
      const effectiveScale = override?.scale ?? bind.scale ?? defaultScale
      const wOn = (ovW ?? bdW ?? true) !== false && effectiveScale !== 0
      adapterMap.set(file, {
        file, label: entry.label ?? file, profile_id: entry.id, scale: effectiveScale, default_scale: defaultScale,
        recommended_scale: entry.recommended_scale ?? null, sources: [], active_sets: [], default_sets: entry.default_sets ?? [], prompt_sets: entry.prompt_sets ?? [],
        weights: wOn, enabled: wOn, modified: Boolean(override),
      })
    }
    const row = adapterMap.get(file)
    if (recordSource) row.sources.push({ path: source.path, label: source.label, scale: bind.scale ?? null, use_sets: bind.use_sets ?? null })
    if (bind.scale != null) {
      if (!Number.isFinite(bind.scale)) fail(`Invalid scale for '${file}'`)
      row.scale = bind.scale
      if (ovW !== false && override?.scale == null) { row.weights = bdW !== false && row.scale !== 0; row.enabled = row.weights }
    }
    const entry = adapterEntry(file)
    const weightsOff = !row.weights || row.scale === 0
    const keepWords = Boolean(override?.keep_words || (override?.keep_words !== false && bdW === false && !owns(bind, "enabled")))
    const borrowed = Array.isArray(override?.use_sets) ? override.use_sets
      : keepWords ? (bind.use_sets ?? entry.default_sets ?? [])
      : ((bdW === false || bind.scale === 0) && Array.isArray(bind.use_sets) ? bind.use_sets : null)
    if (weightsOff && !(borrowed && borrowed.length > 0)) return
    const sets = weightsOff ? borrowed : (bind.use_sets ?? entry.default_sets ?? [])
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
      const origin = { ...source, label: `Adapter · ${row.label}`, badge: set.label, adapter: file, route: `adapter:${entry.id ?? file}` }
      const originKey = `aset:${entry.id ?? file}:${id}`
      addSegment(set.positive ?? "", origin, "positive", { originKey, allowRepeat: opts.allowRepeat, pendingJoin: opts.pendingJoin })
      addSegment(set.negative ?? "", origin, "negative", { originKey, allowRepeat: opts.allowRepeat, pendingJoin: opts.pendingJoin })
    }
  }
  function payload(value, source, opts = {}) {
    addSegment(value.positive ?? "", source, "positive", {
      originKey: opts.originKey, joinBefore: opts.joinBefore, allowRepeat: opts.allowRepeat, pendingJoin: opts.pendingJoin,
    })
    addSegment(value.negative ?? "", source, "negative", {
      originKey: opts.originKey, joinBefore: opts.negJoinBefore, allowRepeat: opts.allowRepeat, pendingJoin: opts.pendingJoin,
    })
    for (const bind of value.adapters ?? value.loras ?? []) binding(bind, source, true, opts)
  }
  function emitOrphan(orphan, depth) {
    const source = { path: orphan.path, depth, label: orphan.label, orphan: true, route: "" }
    for (const entry of orphan.entries) for (const item of entry.items) {
      const itemSource = { ...source, label: item.label }
      payload(item.payload, itemSource)
      emitItemFragments(data, draft, item.payload, itemSource, {}, addSegment)
    }
  }
  function takeOrphanRows(path, depth, emitNow = true) {
    const out = []
    for (const orphan of draft.orphaned_picks ?? []) {
      if (displayedOrphans.has(orphan.key)) continue
      if (orphan.path !== path && (path !== null || visited.has(orphan.path))) continue
      displayedOrphans.add(orphan.key)
      const indent = path === null ? orphan.depth : depth
      const note = `Deleted since ${draft.locked_from_image}`
      issues.push(issue(`${orphan.label}: ${note}`, "/slots"))
      out.push({
        row_kind: "orphan_field", key: orphan.key, depth: indent, label: orphan.label, note,
        detail: orphan.entries.flatMap(entry => entry.items.flatMap(item =>
          [item.payload.positive, item.payload.negative].filter(Boolean))).join(" · "),
        can_recreate: Boolean(data.slots[orphan.slot_id]),
      })
      if (emitNow) emitOrphan(orphan, indent)
    }
    return out
  }
  function visit(mount, path, names, depth, indent, ancestors, ctx = {}) {
    const doc = data.slots[mount.slot_id]
    if (!doc || depth >= MAX_SLOT_DEPTH || ancestors.has(mount.slot_id)) {
      issues.push(issue(!doc ? `Missing slot '${mount.slot_id}'` : `Stopped expanding '${path}' at a cycle or depth limit`, "/slots"))
      return false
    }
    const slot = doc.value
    const label = mount.label ?? slot.label
    const full = [...names, label].join(" / ")
    const pinned = Boolean(mount.pinned)
    if (!slotMatchesModel(slot, activeModel)) {
      issues.push(issue(`${full} is not used with ${modelLabel(model) ?? modelId}`, "/model"))
      return false
    }
    visited.add(path)
    const wasRestored = draft.orphaned_picks?.some(orphan => orphan.path === path)
    const original = ctx.blockDefaultsHost
      ? (ctx.section === "recipe" && owns(recipe.defaults, path) ? recipe.defaults[path]
        : defaultsFor(ctx.blockDefaultsHost, slot, mount, ctx.localPath ?? path))
      : defaultsFor(recipe, slot, mount, path)
    const defaultEntries = selectSlotEntries(slot, mount, original, full, data)
    const selectedEntries = !pinned && owns(overrides, path)
      ? selectSlotEntries(slot, wasRestored ? { ...mount, allow_none: true } : mount, overrides[path], full, data)
      : defaultEntries
    // Old words also keep the order in which the image used the items.
    if (draft.frozen_word_overrides?.[path] && !pinned && owns(overrides, path)) {
      selectedEntries.sort((a, b) => overrides[path].indexOf(a.candidate_id) - overrides[path].indexOf(b.candidate_id))
    }
    if (pinned && !defaultEntries.length) fail(`Pinned slot '${full}' needs a default`)
    const selectedIds = selectedEntries.map(e => e.candidate_id)
    const defaultIds = new Set(defaultEntries.map(e => e.candidate_id))
    const modified = selectedIds.length !== defaultIds.size || selectedIds.some(id => !defaultIds.has(id))
    const section = ctx.section ?? "recipe"
    const ownerKey = ctx.ownerKey ?? (recipe.id ?? "-untitled")
    const source = { path, depth: indent, label, pinned, modified, shared: slot.shared }
    const ancestry = new Set(ancestors).add(slot.id)
    const hasChildren = item => item.slots?.some(child => Boolean(data.slots[child.slot_id]) && !ancestry.has(child.slot_id)
      && depth + 1 < MAX_SLOT_DEPTH && slotMatchesModel(data.slots[child.slot_id].value, activeModel))
    const mode = slot.selection ?? "single"
    const allEntries = effectiveSlotItems(data, slot)
    const options = allEntries.map(e => ({
      value: e.candidate_id, label: e.item.label,
      badge: defaultEntries.some(d => d.candidate_id === e.candidate_id) ? "default" : undefined,
    }))
    const allowNone = mount.allow_none ?? slot.allow_none
    const noneLabel = mount.none_label ?? slot.none_label ?? "None"
    if (allowNone || wasRestored) options.unshift({ value: NONE, label: noneLabel, badge: defaultEntries.length ? undefined : "default" })
    const varied = draft.mode === "compare" && draft.vary?.target === path
    const changed = draft.changed_picks?.[path]?.filter(entry => selectedEntries.some(e => wordKey(e) === entry.id)) ?? []
    const hasOldWords = changed.length > 0 && !draft.frozen_word_overrides?.[path]
    // The words of a deleted item stay between the items it was chosen with.
    const deleted = (draft.orphaned_picks ?? []).filter(orphan => orphan.path === path && !displayedOrphans.has(orphan.key))
    const emitDeleted = before => { while (deleted.length && (deleted[0].at ?? 0) <= before) emitOrphan(deleted.shift(), indent) }
    const removed = takeOrphanRows(path, indent, false)
    const orphan = !pinned && !varied ? removed.shift() : null
    const changedNote = hasOldWords ? `Changed since ${draft.locked_from_image}` : null
    const switchNote = switchNotes[path] ?? null
    if (changedNote) issues.push(issue(`${full}: ${changedNote}`, "/slots"))
    const singleEntry = selectedEntries.length === 1 ? selectedEntries[0] : null
    const editRef = singleEntry ? `${singleEntry.origin_slot_id}=${singleEntry.item.id}` : null
    const structuredNote = switchNote
      ?? (changedNote ? { tone: "warning", text: changedNote, action: { op: "use_old_words", path, label: "Use old words" } }
        : orphan ? orphanNote(`${orphan.note}: ${orphan.label}`, orphan) : null)
    if (!pinned) {
      const caption = mode === "single" && options.length === 1 && !varied && !(switchNote?.text || changedNote || orphan)
      rows.push({
        key: path, section, owner_key: ownerKey, row_kind: caption ? "caption" : mode, label, slot_id: slot.id,
        value: caption ? options[0].label : mode === "multi" ? selectedIds : selectedIds[0] ?? NONE,
        options, depth: indent, modified, note: structuredNote, edit: editRef,
      })
    }
    rows.push(...removed.map(orph => orphanRow(orph, section, ownerKey, slot.id)))
    active.push({
      id: slot.id, key: path, path: full, label, pinned, slot, mount, options, selectedIds,
      defaultIds: defaultEntries.map(e => e.candidate_id),
    })
    picks.push({
      path, depth: indent, slot_id: slot.id, slot_rev: doc.rev, slot_label: label, pinned, modified,
      selection_label: selectedEntries.map(e => e.item.label).join(", ") || noneLabel,
      items: selectedEntries.map(e => ({
        id: e.item.id, candidate_id: e.candidate_id, origin_slot_id: e.origin_slot_id, label: e.item.label,
        payload: payloadOf(draft.frozen_word_overrides?.[path]?.[wordKey(e)] ?? e.item),
      })),
    })
    if (pinned) build.push({ ...source, text: selectedEntries.map(e => e.item.label).join(", "), caption: true, route: `slot:${slot.id}` })
    const slotPending = {
      positive: mount.join_before !== undefined ? mount.join_before : ctx.pendingJoin?.positive,
      negative: mount.neg_join_before !== undefined ? mount.neg_join_before : ctx.pendingJoin?.negative,
    }
    for (const [index, entry] of selectedEntries.entries()) {
      emitDeleted(index)
      const item = entry.item
      const itemSource = { ...source, label: `${label} · ${item.label}`, route: `item:${entry.origin_slot_id}=${item.id}`, scope: section, slot_ids: [...ancestry] }
      const words = draft.frozen_word_overrides?.[path]?.[wordKey(entry)] ?? item
      const segOpts = {
        originKey: `item:${entry.origin_slot_id}:${item.id}`, allowRepeat: Boolean(mount.allow_repeat || ctx.allowRepeat),
        pendingJoin: slotPending, scope: section, slotIds: [...ancestry],
      }
      payload(words, itemSource, segOpts)
      emitItemFragments(data, draft, words, itemSource, segOpts, addSegment)
      if (hasChildren(item) && (pinned || (mode === "multi" && selectedEntries.length > 1))) {
        rows.push({
          key: `${path}=${entry.candidate_id}`, section, owner_key: ownerKey, row_kind: "caption", label, slot_id: slot.id,
          value: item.label, options: [], depth: indent, modified: false, note: null, edit: `${entry.origin_slot_id}=${item.id}`,
        })
      }
      for (const child of item.slots ?? []) {
        const nextLocal = ctx.localPath ? childPath(ctx.localPath, item, child) : null
        visit(child, childPath(path, item, child), [...names, label, item.label], depth + 1, indent + (pinned ? 0 : 1), ancestry, {
          ...ctx, localPath: nextLocal, pendingJoin: slotPending,
        })
      }
    }
    emitDeleted(Infinity)
    if (ctx.pendingJoin) {
      if (slotPending.positive === undefined && mount.join_before === undefined) ctx.pendingJoin.positive = undefined
      if (slotPending.negative === undefined && mount.neg_join_before === undefined) ctx.pendingJoin.negative = undefined
    }
    return true
  }

  function visitBlock(blockId, node, ctx = {}, blockAncestors = new Set()) {
    const live = data.blocks?.[blockId]?.value
    const block = live && { ...live, ...draft.frozen_word_overrides?.[`block:${blockId}`], name: live.name }
    if (!block || blockAncestors.has(blockId) || blockAncestors.size >= MAX_SLOT_DEPTH) {
      issues.push(issue(!block ? `Missing part '${blockId}'` : `Stopped expanding part '${blockId}' at a cycle or depth limit`, "/slots"))
      return
    }
    if (!blockMatchesModel(block, activeModel)) {
      issues.push(issue(`${block.name} does not work with ${modelLabel(model) ?? modelId}.`, "/model"))
      return
    }
    const nextAncestors = new Set(blockAncestors).add(blockId)
    const scopePrefix = ctx.scopePrefix ? `${ctx.scopePrefix}${block.id}/` : `@${block.id}/`
    const pendingJoin = {
      positive: node.join_before !== undefined ? node.join_before : ctx.pendingJoin?.positive,
      negative: node.neg_join_before !== undefined ? node.neg_join_before : ctx.pendingJoin?.negative,
    }
    const allowRepeat = Boolean(node.allow_repeat || ctx.allowRepeat)
    const bodySource = { path: `block:${block.id}`, depth: Math.max(0, (ctx.baseIndent ?? 0) - 1), label: `Part · ${block.name}`, route: `block:${block.id}`, scope: ctx.section ?? "recipe" }
    const blockDefaultsHost = { defaults: block.defaults ?? {} }
    for (const inner of blockSequence(block)) {
      if (inner.kind === "block_body") {
        payload({ positive: block.positive, negative: block.negative, adapters: block.adapters ?? block.loras ?? [] }, bodySource, {
          originKey: `block:${block.id}`, allowRepeat, pendingJoin,
        })
      } else if (inner.kind === "block") {
        visitBlock(inner.block_id, inner, { ...ctx, scopePrefix, pendingJoin, allowRepeat, baseIndent: (ctx.baseIndent ?? 0) + 1 }, nextAncestors)
      } else if (inner.kind === "inline") {
        const inlinePending = {
          positive: inner.join_before !== undefined ? inner.join_before : pendingJoin.positive,
          negative: inner.neg_join_before !== undefined ? inner.neg_join_before : pendingJoin.negative,
        }
        payload(inner, { ...bodySource, label: inner.label ?? `Part · ${block.name}` }, {
          originKey: null, allowRepeat: true, pendingJoin: inlinePending,
        })
        if (inlinePending.positive === undefined && inner.join_before === undefined) pendingJoin.positive = undefined
        if (inlinePending.negative === undefined && inner.neg_join_before === undefined) pendingJoin.negative = undefined
      } else if (inner.kind === "slot") {
        const local = mountId(inner)
        const scopedPath = `${scopePrefix}${local}`
        visit(inner, scopedPath, [block.name], 0, ctx.baseIndent ?? 0, new Set(), {
          section: ctx.section ?? "recipe", ownerKey: ctx.ownerKey ?? (recipe.id ?? "-untitled"),
          blockDefaultsHost, localPath: local, pendingJoin, allowRepeat,
        })
      }
    }
    if (block.layout) {
      layoutBlocks.push({ block, section: ctx.section ?? "recipe", ownerKey: ctx.ownerKey ?? (recipe.id ?? "-untitled"), baseIndent: ctx.baseIndent ?? 0, endRowIndex: rows.length })
    }
    if (ctx.pendingJoin) {
      if (pendingJoin.positive === undefined && node.join_before === undefined) ctx.pendingJoin.positive = undefined
      if (pendingJoin.negative === undefined && node.neg_join_before === undefined) ctx.pendingJoin.negative = undefined
    }
  }

  const seq = recipeSequence(recipe)
  const autoMounts = autoAttachMounts(data, recipe, activeModel)
  const autoByAnchor = anchor => autoMounts.filter(m => autoAttachAnchor(data.slots[m.slot_id]?.value) === anchor)
  const visitAuto = anchor => autoByAnchor(anchor).forEach(m => visit(m, mountId(m), [], 0, 0, new Set(), { section: "recipe", ownerKey: recipe.id ?? "-untitled" }))
  const modelDefaults = modelDefaultBlocks(data, activeModel)
  for (const b of modelDefaults) if ((b.position ?? "first") === "first") visitBlock(b.id, {}, { section: "recipe", ownerKey: recipe.id ?? "-untitled", baseIndent: 0 })
  const explicitMountIds = new Set([...seq.filter(n => n.kind === "slot").map(mountId), ...autoMounts.map(mountId)])
  let beforePromptEmitted = false
  const emitBeforePrompt = () => { if (!beforePromptEmitted) { beforePromptEmitted = true; visitAuto("before_prompt") } }
  let promptEmitted = false
  for (const node of seq) {
    if (node.kind === "inline") {
      const label = node.label ?? "Recipe"
      const route = recipe.id ? `recipe:${recipe.id}` : ""
      payload(node, { path: node.id ?? "inline", depth: 0, label, route, scope: "recipe" }, {
        originKey: null, allowRepeat: true, joinBefore: node.join_before, negJoinBefore: node.neg_join_before, scope: "recipe",
      })
    } else if (node.kind === "block") {
      visitBlock(node.block_id, node, { section: "recipe", ownerKey: recipe.id ?? "-untitled", baseIndent: 0 })
    } else if (node.kind === "slot") {
      visit(node, mountId(node), [], 0, 0, new Set(), { section: "recipe", ownerKey: recipe.id ?? "-untitled" })
    } else if (node.kind === "overlays") {
      emitBeforePrompt()
      const embeddedBlocks = recipeEmbeddedBlockIds(data, recipe)
      const overlaysPending = { positive: node.join_before, negative: node.neg_join_before }
      for (const [idx, blockId] of overlays.entries()) {
        const partKey = `part:${idx}`
        const block = data.blocks?.[blockId]?.value
        const label = block?.name ?? draft.part_names?.[blockId] ?? blockId
        // The part menu lists only parts shown in Create, so a row keeps its own value as an option.
        const partRow = (tone, text) => partRows.push({
          key: partKey, value: blockId, label, depth: 0, can_remove: true, can_edit: Boolean(block),
          current_option: isOverlayableKind(blockKind(block)) ? [] : [{ value: blockId, label }],
          note: tone ? { tone, text, action: { op: "remove_part", path: partKey, label: "Remove" } } : null,
        })
        if (!block) {
          partRow("warning", draft.locked_from_image ? `Deleted since ${draft.locked_from_image}: ${label}` : `Part '${blockId}' is missing.`)
        } else if (embeddedBlocks.has(block.id)) {
          partRow("info", `${block.name} is already in ${recipe.name}.`)
        } else if (!blockMatchesModel(block, activeModel)) {
          partRow("warning", `${block.name} does not work with ${modelLabel(model) ?? modelId}.`)
        } else {
          partRow(null, null)
          visitBlock(block.id, {}, { section: "part", ownerKey: partKey, baseIndent: 1, pendingJoin: overlaysPending })
        }
      }
      partRows.push({ key: "part:new", value: "", label: "", depth: 0, note: null, can_remove: false })
      visitAuto("overlays")
    } else if (node.kind === "run_prompt") {
      emitBeforePrompt()
      for (const orphan of draft.orphaned_picks ?? []) {
        if (orphan.path.includes("/") || explicitMountIds.has(orphan.path)) continue
        const topOrphans = takeOrphanRows(orphan.path, orphan.depth)
        rows.push(...topOrphans.map(orph => orphanRow(orph, "recipe", recipe.id ?? "-untitled", orphan.slot_id)))
      }
      promptEmitted = true
      payload({ positive: draft.run_positive, negative: draft.run_negative }, { path: "prompt", depth: 0, label: "This run", route: "", scope: "recipe" }, {
        originKey: null, allowRepeat: true, joinBefore: node.join_before, negJoinBefore: node.neg_join_before, scope: "recipe",
      })
    }
  }
  if (!promptEmitted) {
    emitBeforePrompt()
    payload({ positive: draft.run_positive, negative: draft.run_negative }, { path: "prompt", depth: 0, label: "This run", route: "", scope: "recipe" }, {
      originKey: null, allowRepeat: true, scope: "recipe",
    })
  }
  visitAuto("tail")
  for (const b of modelDefaults) if (b.position === "last") visitBlock(b.id, {}, { section: "recipe", ownerKey: recipe.id ?? "-untitled", baseIndent: 0 })
  const tailOrphans = takeOrphanRows(null, 0)
  rows.push(...tailOrphans.map(orph => orphanRow(orph, "recipe", recipe.id ?? "-untitled", null)))
  const layoutRes = finalizeLayout(data, { layoutBlocks, build, rows, partRows, active, overrides, model, modelId, params, issues, addSegment, binding })
  for (const [file, override] of Object.entries(adapterOverrides)) {
    if (override?.from_source && !override.standalone && !adapterMap.has(file)) continue
    const source = { path: `adapter:${file}`, depth: 0, label: "This run", route: `adapter:${file}` }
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
    Object.assign(row, { on_disk: Boolean(adapter), missing: Boolean(!adapter && !incomplete && row.weights && row.scale !== 0), recommended_scale: entry.recommended_scale ?? null, subtitle: adapter ? row.file : "Not on disk" })
    if (!adapter && row.weights && row.scale !== 0) {
      if (!incomplete) {
        const relink = entry.last_seen_sha256 && catalog.loras.find(candidate => candidate.sha256 === entry.last_seen_sha256)
        issues.push(issue(`${row.file} is not on disk.`, "/loras", "error", {
          op: "set_adapter", file: row.file, value: { weights: false }, label: "Turn off weights",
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
  const request = {
    operation: "generate", model: modelId, prompt: joinSegmentList(build, "positive"), negative_prompt: joinSegmentList(build, "negative") || undefined,
    size: imageSize(params, model), steps: params.steps ?? undefined, cfg: params.cfg ?? undefined,
    sampler: params.sampler ?? undefined, seed: params.seed == null ? undefined : seed(params.seed),
    loras: [...adapterMap.values()].filter(row => row.enabled && row.scale !== 0).map(row => ({ path: row.file, scale: row.scale })),
    ...(layoutRes.request_regions ? { regions: layoutRes.request_regions } : {}),
  }
  if (params.upscale && !draft.skip_upscale_once) request.post_processors = [{ type: "upscale", weights: params.upscale }]
  const hasRegionPrompt = Boolean(layoutRes.request_regions?.some(r => r.prompt && r.prompt.trim()))
  if (!request.prompt && !hasRegionPrompt && !options.allowEmpty) issues.push(issue(EMPTY_PROMPT_MESSAGE, "/prompt", "error"))
  return {
    request, model, params, active, active_regions: layoutRes.active_regions,
    rows, part_rows: partRows, adapters: [...adapterMap.values()],
    build, picks, issues, layout_execution: layoutRes.layout_execution,
    layout_note: layoutRes.layout_note, layout: layoutRes.layout, consumed: layoutRes.consumed ?? [],
  }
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
      const reg = resolved.active_regions?.find(r => r.key === pair[0] || normalizedPath(r.path) === normalizedPath(pair[0]))
      if (reg) { candidate = { region: reg, depth: 0, index }; break }
      try {
        const slot = choose(pair[0], resolved.active, "slot")
        const depth = slot.key.split("/").length
        if (!candidate || candidate.depth > depth) candidate = { slot, depth, index }
      } catch (error) {
        failure ??= error
      }
    }
    if (!candidate) throw failure
    if (candidate.region) {
      const { region, index } = candidate
      if (applied.has(region.key)) fail(`Region '${region.path}' was selected more than once`)
      applied.add(region.key)
      const [, value] = remaining.splice(index, 1)[0]
      picks[region.key] = resolveRegionBindInput(data, value, region.options)
      continue
    }
    const { slot, index } = candidate
    if (slot.pinned) fail(`Slot '${slot.path}' is pinned in this recipe`)
    if (applied.has(slot.key)) fail(`Slot '${slot.path}' was selected more than once`)
    applied.add(slot.key)
    const [, value] = remaining.splice(index, 1)[0]
    picks[slot.key] = selectSlotEntries(slot.slot, slot.mount, value, slot.path, data).map(entry => entry.candidate_id)
  }
  if (applied.size) {
    const resolved = resolveGeneration(data, catalog, recipe, { ...draft, picks }, { allowEmpty: true })
    const activeKeys = new Set([...resolved.active.map(slot => slot.key), ...(resolved.active_regions ?? []).map(r => r.key)])
    for (const key of applied) if (!activeKeys.has(key)) fail(`Slot '${key}' is not active after applying picks`)
  }
  return { ...draft, picks }
}
function choiceTree(recipe, picks) {
  return [recipe.name ?? "Untitled", ...picks.map(row => {
    const tag = row.pinned ? " · pinned" : row.modified ? "" : " · default"
    return `${"  ".repeat(row.depth + 1)}${row.slot_label} · ${row.items.map(item => item.label).join(", ") || "None"}${tag}`
  })].join("\n")
}
// A single image is named by the selections that differ from the recipe defaults, in tree order.
function makeImageItem(data, recipe, draft, resolved, request, label, derivation) {
  const adapters = request.loras?.map(adapter => ({
    ...adapter, name: resolved.adapters.find(row => row.file === adapter.path)?.label ?? adapter.path,
  }))
  const overlays = (draft.overlays ?? []).map(id => {
    const doc = data.blocks?.[id]
    return { id, name: doc?.value.name ?? id, rev: doc?.rev ?? null }
  })
  return {
    request, label, provenance: {
      recipe_id: recipe.id, recipe_name: recipe.name, recipe_rev: data.recipes[recipe.id]?.rev ?? null,
      overlays, picks: picksWithDeleted(resolved.picks, draft.orphaned_picks), ...(resolved.layout ? { layout: resolved.layout } : {}),
      run_positive: draft.run_positive, run_negative: draft.run_negative,
      param_overrides: draft.param_overrides, adapter_overrides: draft.adapter_overrides,
      adapters, adapter_words: resolved.adapters.map(row => ({
        file: row.file, default_sets: row.default_sets, prompt_sets: row.prompt_sets.filter(set => row.active_sets.includes(set.id)),
      })), frozen_request: request, parent_blob_hash: draft.source_blob ?? null, derivation,
      // Words a region took in stay listed, so Frozen settings and Save as recipe still see them.
      sources: [...resolved.consumed ?? [], ...resolved.build].filter(row => !row.deduped && !row.caption && row.full_text).map(row => ({
        label: row.label, text: row.full_text, route: row.route ?? "", channel: row.channel, scope: row.scope, join_before: row.join_before,
        ...(row.path ? { path: row.path } : {}), ...(row.region ? { region: true } : {}),
      })),
      cell_label: label ?? choiceLabel(resolved.picks),
    },
  }
}
// An image stores each text once. A repeat becomes [index, start, end] into the texts before it, which
// start with the words of its request. `hydrateProvenance` walks the same rows and restores every value.
function mapProvenanceTexts(provenance, map) {
  const request = provenance.frozen_request?.operation === "upscale" ? provenance.origin_request : provenance.frozen_request
  const texts = [request, ...request?.regions ?? []].flatMap(row => [row?.prompt ?? "", row?.negative_prompt ?? ""])
  const walk = (row, ...fields) => {
    const next = { ...row }
    for (const field of fields) {
      if (row[field] == null) continue
      next[field] = map(row[field], texts)
      if (next[field] === row[field]) texts.push(row[field])
    }
    return next
  }
  const next = walk(provenance, "run_positive", "run_negative", "cell_label")
  if (next.sources) next.sources = next.sources.map(row => walk(row, "text"))
  if (next.layout) next.layout = { ...walk(next.layout, "background"), regions: next.layout.regions?.map(row => walk(row, "positive", "negative")) }
  if (next.picks) next.picks = next.picks.map(pick => ({ ...pick, items: pick.items.map(item => ({ ...item, payload: walk(item.payload, "positive", "negative") })) }))
  // These come last, because an image stored without them counts only the texts above.
  if (next.picks) next.picks = next.picks.map(pick => ({ ...pick, items: pick.items.map(item => ({ ...item, payload: walk(item.payload, "after_positive") })) }))
  if (next.adapter_words) next.adapter_words = next.adapter_words.map(row => ({ ...row, prompt_sets: row.prompt_sets.map(set => walk(set, "positive", "negative")) }))
  return next
}
function compactProvenance(provenance) {
  const once = mapProvenanceTexts(provenance, (value, texts) => {
    const index = value.length > 6 ? texts.findIndex(text => text.includes(value)) : -1
    if (index < 0) return value
    const start = texts[index].indexOf(value)
    const reference = [index, start, start + value.length]
    return JSON.stringify(reference).length < value.length + 2 ? reference : value
  })
  return { ...mapProvenanceDefaults(once, (row, defaults) => {
    const next = { ...row }
    // A key an older image never had stays apart from one that holds its default.
    for (const key of Object.keys(defaults)) {
      if (row[key] === undefined) next[key] = null
      else if (same(row[key], defaults[key])) delete next[key]
    }
    return next
  }, 2), compact: 2 }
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
function variedDraft(data, draft, target, value, sharedSeed) {
  const params = { ...draft.param_overrides, seed: sharedSeed }
  let label = String(value)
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
  if (["model", "sampler"].includes(target.key)) text(value, target.label)
  params[target.key] = value
  return { draft: { ...draft, param_overrides: params }, label }
}
