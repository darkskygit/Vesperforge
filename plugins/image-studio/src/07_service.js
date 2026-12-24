function* editWorkbench(data, args, caller) {
  if (caller !== "ui") fail("Workbench actions are available from Image Studio")
  if (["open_change", "show_changes"].includes(args.op)) {
    const { payload } = args.op === "open_change" ? yield* findChange(integer(args.value, 1, Number.MAX_SAFE_INTEGER, "Change id")) : {}
    const state = payload ? { title: payload.path, content: changeText(payload) } : { recent: true }
    shownDetail = null
    adapterLookup = null
    selectedChange = true
    autoSelect = false
    yield rpc("state.publish", { entity_id: "detail", state: {} })
    yield rpc("state.publish", { entity_id: "fill", state: {} })
    yield rpc("state.publish", { entity_id: "change", state })
    return { content: payload?.path ?? "Recent changes" }
  }
  if (args.op === "gallery_dismiss") return yield* dismissGalleryFailure(data, args.value, caller)
  if (args.op === "fill_preview" || args.op === "fill_dismiss") {
    const view = args.op === "fill_preview" ? queryFillPreview(data, yield* imageCatalog(true), args) : null
    if (view) {
      selectedChange = false
      yield rpc("state.publish", { entity_id: "change", state: {} })
    }
    const state = view ? { ids: args.ids, items: view.items, count: view.fill_count } : {}
    yield rpc("state.publish", { entity_id: "fill", state })
    return { content: view ? `${view.fill_count} empty fields` : "Dismissed" }
  }
  if (args.op === "civitai_dismiss") {
    adapterLookup = null
    if (shownDetail?.target === "adapter") yield* detail(data, shownDetail)
    return { content: "Dismissed" }
  }
  if (args.op === "civitai_prepare" || args.op === "civitai_lookup" || args.op === "civitai_apply") {
    const catalog = yield* imageCatalog(true)
    const key = args.id ?? args.file
    if (!key) fail("Select an adapter first")
    const { library } = resolveAdapterLibrary(data, catalog, key)
    const sha256 = library?.on_disk ? validSha256(library.checksum) : null
    if (!sha256) fail("This adapter file has no valid SHA-256 checksum")
    if (args.op !== "civitai_apply") {
      let state = { stage: "confirm" }
      if (args.op === "civitai_lookup") {
        if (!lookupMatchesAdapter(library, sha256) || adapterLookup.state.stage !== "confirm") {
          fail("Confirm the Civitai lookup before sending this checksum")
        }
        try {
          const response = yield rpc("net.http", {
            url: `https://civitai.com/api/v1/model-versions/by-hash/${sha256}`, method: "GET",
            headers: [["Accept", "application/json"]],
          })
          state = parseCivitaiResponse(response)
        } catch (error) {
          state = { stage: "error", message: civitaiErrorMessage(error) }
        }
      }
      adapterLookup = { file: library.file, model: library.model ?? null, sha256, state }
      yield* detail(data, { target: "adapter", path: library.key }, catalog)
      if (state.stage === "confirm") return { content: "Confirm Civitai lookup" }
      return { content: state.model_name ?? state.message ?? "Civitai lookup complete" }
    }
    if (!lookupMatchesAdapter(library, sha256) || adapterLookup.state.stage !== "result") {
      fail("Look up this adapter on Civitai first")
    }
    const address = { target: "adapter", path: library.key }
    const binding = { file: library.file, ...(library.model ? { model: library.model } : {}) }
    if (args.field === "label") {
      if (!adapterLookup.state.model_name) fail("No Civitai model name available")
      return yield* saveTool(data, { ...address, adapter: { ...binding, label: adapterLookup.state.model_name } }, caller)
    }
    if (args.field === "triggers") {
      if (!adapterLookup.state.trigger_words) fail("No Civitai trigger words available")
      const adapter = (library.profile_id && data.adapters[library.profile_id]?.value) ?? profileFor(data, catalog, library.file, library.model).entry
      if (adapter.prompt_sets.some(group => (group.positive ?? "").trim() === adapterLookup.state.trigger_words)) {
        yield* detail(data, { target: "adapter", path: library.key }, catalog)
        return { content: "Trigger words already added" }
      }
      const groups = [...adapter.prompt_sets]
      const id = freshId(slug("Civitai triggers"), candidate => groups.some(group => group.id === candidate))
      groups.push({ id, label: "Civitai triggers", positive: adapterLookup.state.trigger_words, negative: "" })
      return yield* saveTool(data, { ...address, adapter: { ...binding, prompt_sets: groups } }, caller)
    }
    fail("Choose a Civitai field to apply")
  }
  if (args.op === "edit_field") return yield* editDetailField(data, args, caller)
  if (["order", "order_add", "part_slots"].includes(args.op)) return yield* editStructure(data, args, caller)
  if (args.op === "open" || args.op === "open_drawer") {
    detailErrors = null
    const route = args.value?.route
    const colon = typeof route === "string" ? route.indexOf(":") : -1
    const target = colon > 0 ? route.slice(0, colon) : null
    if (route && !["recipe", "block", "slot", "item", "adapter", "subject", "model"].includes(target)) fail(`Unknown asset route '${route}'`)
    if (args.op === "open") yield rpc("state.publish", { entity_id: "fill", state: {} })
    const result = yield* detail(data, target ? { target, path: route.slice(colon + 1) } : args.value)
    if (args.op === "open_drawer") yield rpc("state.publish", { entity_id: "drawer", state: { route } })
    return result
  }
  if (args.op === "close_drawer") {
    yield rpc("state.publish", { entity_id: "drawer", state: {} })
    return { content: "Closed" }
  }
  if (args.op === "focus_image") return yield* focusImage(args.image, caller)
  if (args.op === "toggle_subject") {
    const asset = assetPath(data, args.id, args.target, activeRecipe(data)).doc.value
    const ids = asset.subject_ids ?? []
    const value = ids.includes(args.value) ? ids.filter(id => id !== args.value) : [...ids, args.value]
    return yield* editWorkbench(data, { ...args, op: "edit_field", field: "subject_ids", value }, caller)
  }
  if (args.op === "keep_image") return yield* keepImages({ images: [args.image], keep: args.value }, imageScope(caller))
  if (["new_item", "add_mount", "move_item", "new_group", "preview_set", "edit_group", "set_group_defaults",
    "attach_adapter", "edit_attached_adapter", "detach_adapter", "new_slot"].includes(args.op)) {
    return yield* editLibrary(data, args, caller)
  }
  if (args.op === "refresh") {
    yield* refreshViews()
    return { content: "Refreshed" }
  }
  if (args.op === "acknowledge" || args.op === "relink") return yield* saveTool(data, {
    target: "adapter", path: args.id, adapter: args.op === "relink" ? { relink_to: args.value } : { acknowledge_sha256: true },
  }, caller)
  const mutation = new Mutation(data)
  if (args.op === "reset_stage" || args.op === "clear_draft") {
    return yield* resetOrClearStage(data, mutation, args.op, caller)
  }
  if (args.op === "stage_undo") {
    return yield* applyStageUndo(data, mutation, args.token ?? args.value, caller)
  }
  if (args.op === "continue_as_it_was" || args.op === "continue_current") {
    return yield* continueFromImage(data, yield* imageCatalog(true), mutation, args.image, args.op, caller)
  }
  if (args.op === "fill_apply") {
    const result = yield* fillApplyOp(data, yield* imageCatalog(true), mutation, args, caller)
    yield rpc("state.publish", { entity_id: "fill", state: {} })
    return result
  }
  if (args.op === "use_settings" || args.op === "save_as_recipe") {
    const image = yield* lineageSource(yield* lookupImage(args.image, imageScope(caller)), imageScope(caller))
    const draft = settingsFromImage(data, yield* imageCatalog(true), image)
    if (args.op === "save_as_recipe") {
      const request = frozenRequest(image)
      const name = text(args.value, "Recipe name")
      if (Object.values(mutation.data.recipes).some(doc => normalizedPath(doc.value.name) === normalizedPath(name))) {
        fail("A recipe with that name already exists. Choose another name.")
      }
      const recipeId = freshId(slug(name), id => owns(data.recipes, id))
      const params = { ...draft.param_overrides }
      delete params.model
      saveRecipe(mutation, { path: recipeId, recipe: {
        name, model: request.model, params, prefix: {
          ...(image.provenance?.sources ? {
            positive: joinSegmentList(image.provenance.sources.filter(source => source.scope !== "part" && !source.region), "positive"),
            negative: joinSegmentList(image.provenance.sources.filter(source => source.scope !== "part" && !source.region), "negative"),
          } : { positive: request.prompt, negative: request.negative_prompt ?? "" }),
          loras: request.loras?.map(layer => ({ file: layer.path, scale: layer.scale, use_sets: [] })) ?? [],
        },
      } })
      checkGraph(data)
      return yield* commit(mutation, { path: name, lines: [`+ ${name}`] }, caller)
    }
    const restoredStage = { ...emptyStage(draft.active_recipe_id), ...draft }
    writeStage(mutation, restoredStage)
    return yield* commit(mutation, { lines: [`Loaded ${image.label}`] }, caller, false)
  }
  if (args.op === "switch") {
    const prevRecipe = activeRecipe(data)
    const prevStage = stageFor(data)
    const nextRecipe = recipeByName(data, args.value)
    const catalog = yield* imageCatalog(true)
    const nextStage = switchStageRecipe(data, catalog, prevRecipe, prevStage, nextRecipe)
    writeStage(mutation, nextStage)
    return yield* commit(mutation, { lines: [nextRecipe.name] }, caller, false)
  }
  if (args.op === "set_region_bind") {
    const found = assetPath(data, args.path, "block")
    const block = found.doc.value
    if (!block.layout) fail(`Part '${block.name}' has no regions`)
    const layout = normalizeLayout(block.layout)
    const regionId = idOf(args.field)
    const idx = layout.regions.findIndex(r => r.id === regionId)
    if (idx < 0) fail(`Unknown region '${regionId}' in part '${block.name}'`)
    const bound = resolveRegionBindInput(data, args.value, regionBindOptions(data, [], null, true))
    const nextRegions = layout.regions.map((r, i) => i === idx ? { ...r, bind: bound === "self" ? null : bound } : r)
    mutation.set("blocks", block.id, { ...block, layout: { ...layout, regions: nextRegions } })
    checkGraph(data)
    return yield* commit(mutation, { path: block.name, lines: [`~ ${block.name}`] }, caller)
  }
  const recipe = activeRecipe(data)
  const before = stageFor(data)
  let draft = clone(before)
  switch (args.op) {
    case "add_part":
    case "set_part":
    case "remove_part":
    case "move_part":
      applyStagePartOp(data, draft, args)
      if (args.op === "remove_part" || args.op === "set_part") {
        pruneExitedSourceAdapters(data, yield* imageCatalog(true), recipe, draft)
      }
      break
    case "mode":
      if (!["single", "compare"].includes(args.value)) fail("Choose Single or Compare")
      draft.mode = args.value
      if (draft.mode === "compare") draft.compare_seed ??= randomSeed()
      else draft.vary = null
      break
    case "unlock":
      draft.locked_from_image = null
      Object.assign(draft, { frozen_word_overrides: {}, frozen_adapters: {}, changed_picks: {} })
      break
    case "dismiss_slot_notice":
      delete draft.switch_notes?.[args.path]
      break
    case "prompt":
    case "negative":
      if (typeof args.value !== "string") fail("Enter text")
      draft[args.op === "prompt" ? "run_positive" : "run_negative"] = args.value
      break
    case "toggle_pick":
    case "set_pick": {
      const catalog = yield* imageCatalog(true)
      const resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
      const reg = resolved.active_regions?.find(r => r.key === args.path)
      if (reg) {
        const bound = resolveRegionBindInput(data, args.value, reg.options)
        if (bound === reg.defaultBind) delete draft.picks[reg.key]
        else draft.picks[reg.key] = bound
        break
      }
      const row = choose(args.path, resolved.active, "slot")
      if (row.pinned) fail(`Slot '${row.path}' is pinned in this recipe`)
      if (draft.mode === "compare" && draft.vary?.target === row.key) fail("Use Compare to change this slot")
      if (args.op === "toggle_pick") {
        const ids = row.selectedIds
        args = { ...args, value: ids.includes(args.value) ? ids.filter(id => id !== args.value) : [...ids, args.value] }
      }
      const value = Array.isArray(args.value) && args.value.includes(NONE) ? [] : args.value
      draft = draftWithPicks(data, catalog, recipe, draft, { [row.key]: value })
      if (same(draft.picks[row.key], row.defaultIds)) delete draft.picks[row.key]
      delete draft.frozen_word_overrides?.[row.key]
      delete draft.switch_notes?.[row.key]
      pruneExitedSourceAdapters(data, catalog, recipe, draft)
      break
    }
    case "reset_pick":
      delete draft.picks[args.path]
      delete draft.frozen_word_overrides?.[args.path]
      delete draft.switch_notes?.[args.path]
      pruneExitedSourceAdapters(data, yield* imageCatalog(true), recipe, draft)
      break
    case "set_size":
      if (args.value === "Custom") {
        // Custom starts from the pixels of the size in use.
        const catalog = yield* imageCatalog(true)
        const resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
        const size = resolved.request.size
        const preset = sizePresets(resolved.model?.image_capabilities ?? {}, resolved.params)
          .find(row => row.value === (resolved.params.aspect ?? "1:1"))
        if (resolved.params.width == null) draft.param_overrides.width = size?.mode === "exact" ? size.width : preset?.width
        if (resolved.params.height == null) draft.param_overrides.height = size?.mode === "exact" ? size.height : preset?.height
        setDraftParam(draft, "size_mode", "custom")
      } else {
        setDraftParam(draft, "size_mode", "aspect")
        setDraftParam(draft, "aspect", args.value)
      }
      break
    case "tier":
      if (!["draft", "standard"].includes(args.value)) fail("Choose Draft or Standard")
      draft.tier = args.value
      break
    case "set_seed_mode":
      if (!["random", "fixed"].includes(args.value)) fail("Choose Random or Fixed")
      setDraftParam(draft, "seed_policy", args.value)
      if (args.value === "random") draft.param_overrides.seed = null
      break
    case "set_param":
      if (args.field === "precision") {
        const { model } = resolveGeneration(data, yield* imageCatalog(true), recipe, draft, { allowEmpty: true })
        if (args.value === (recipe.params?.precision ?? precisionSpec(model)?.default)) args = { ...args, value: null }
      }
      setDraftParam(draft, args.field, args.value)
      if (args.field === "model") pruneExitedSourceAdapters(data, yield* imageCatalog(true), recipe, draft)
      break
    case "skip_upscale_once":
      if (draftTier(recipe, resolveGeneration(data, yield* imageCatalog(true), recipe, draft, { allowEmpty: true }).model, draft) === "draft") break
      draft.skip_upscale_once = Boolean(args.value)
      break
    case "reset_param":
      setDraftParam(draft, args.field, null)
      if (recipe.params?.[args.field] != null) draft.param_overrides[args.field] = null
      break
    case "set_adapter":
    case "remove_adapter":
    case "restore_adapter": {
      const catalog = yield* imageCatalog(true)
      if (args.op === "set_adapter" && args.path) applyAdapterStageOp(data, catalog, recipe, draft, { op: "remove_adapter", file: args.path })
      applyAdapterStageOp(data, catalog, recipe, draft, args)
      break
    }
    case "compare_adapter": {
      const catalog = yield* imageCatalog(true)
      const file = fileName(args.id ?? args.file)
      const activeModel = draft.param_overrides?.model ?? recipe.params?.model ?? recipe.model
      const { entry } = profileFor(data, catalog, file, activeModel)
      const defaultScale = Number.isFinite(entry.default_scale) && entry.default_scale > 0 ? entry.default_scale : 1
      const round = value => Math.round(value * 100) / 100
      const base = [0, 0.4, 0.7, 1]
      const scale = round(defaultScale)
      let values = base
      if (!base.includes(scale)) {
        const presets = defaultScale > 1 ? [0.4, 0.7, 1].map(value => round(value * defaultScale)) : [0.4, 0.7, 1]
        const nearest = presets.reduce((a, b) => Math.abs(b - scale) < Math.abs(a - scale) ? b : a)
        values = [...new Set([0, ...presets.filter(value => value !== nearest), scale])].sort((a, b) => a - b)
      }
      draft.mode = "compare"
      draft.compare_seed ??= randomSeed()
      draft.adapter_overrides = {
        ...draft.adapter_overrides,
        [file]: { ...draft.adapter_overrides?.[file], enabled: true, scale: defaultScale },
      }
      draft.vary = { target: `adapter:${file}`, values }
      break
    }
    case "reset_adapter": delete draft.adapter_overrides[args.file]; break
    case "disable_adapters": {
      const catalog = yield* imageCatalog(true)
      const resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
      for (const row of resolved.adapters) draft.adapter_overrides[row.file] = { ...draft.adapter_overrides[row.file], weights: false, enabled: false, keep_words: false }
      break
    }
    case "upscale_scale":
      if (!["off", "2x", "4x"].includes(args.value)) fail("Choose Off, 2x or 4x")
      if (args.value === "off") draft.param_overrides.upscale = null
      draft.param_overrides.upscale_scale = args.value === "off" ? null : Number(args.value[0])
      draft.skip_upscale_once = false
      break
    case "compare_row":
    case "vary_target": {
      const catalog = yield* imageCatalog(true)
      const resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
      const target = varyTarget(resolved, args.value)
      if (args.op === "compare_row") draft.mode = "compare"
      draft.vary = { target: target.key, values: [] }
      draft.compare_seed ??= randomSeed()
      break
    }
    case "toggle_vary_value":
    case "vary_values": {
      if (!draft.vary) fail("Choose what to vary")
      const target = draft.vary.target
      const current = draft.vary.values
      const input = args.op === "toggle_vary_value"
        ? (current.includes(args.value) ? current.filter(value => value !== args.value) : [...current, args.value])
        : args.value
      const values = typeof input === "string"
        ? (target === "prompt" ? input.split("|").map(part => part.trim()).filter(Boolean) : splitClauses(input))
        : input
      if (!Array.isArray(values) || values.length > MAX_IMAGES) fail("Compare supports up to 16 values")
      const numeric = ["seed", "cfg", "steps"].includes(target) || target.startsWith("adapter:")
      draft.vary.values = numeric ? values.map(value => {
        const number = Number(value)
        if (!Number.isFinite(number)) fail("Enter numeric Compare values")
        return number
      }) : values
      break
    }
    case "use_old_words": {
      const changed = draft.changed_picks?.[args.path]
      if (!changed?.length) fail("No frozen words for this selection")
      draft.frozen_word_overrides[args.path] = Object.fromEntries(changed.map(row => [row.id, row.payload]))
      break
    }
    case "dismiss_orphan": draft.orphaned_picks = draft.orphaned_picks.filter(row => row.key !== args.path); break
    case "recreate_item": {
      const orphan = draft.orphaned_picks.find(row => row.key === args.path)
      const slot = data.slots[orphan?.slot_id]?.value
      if (!orphan || !slot) fail("The original slot no longer exists")
      if (slot.items.some(item => item.id === orphan.item.id)) fail("An item already uses this id")
      const { payload } = orphan.item
      const item = { ...payload, blocks: (payload.blocks ?? []).filter(id => data.blocks[id]), id: orphan.item.id, label: orphan.item.label, slots: [] }
      itemEdit(mutation, slot, item, slot.items.length, null, null)
      draft.orphaned_picks = draft.orphaned_picks.filter(row => row.key !== args.path)
      draft.picks[orphan.path] = slot.selection === "multi"
        ? [...new Set([...(draft.picks[orphan.path] ?? []), item.id])] : [item.id]
      break
    }
    case "save": {
      const change = saveDraft(mutation, yield* imageCatalog(true), recipe, draft, { name: args.value })
      checkGraph(data)
      return yield* commit(mutation, change, caller)
    }
    case "delete_preview": {
      const result = yield* readTool(data, { section: "delete_preview", path: args.path, target: args.target }, caller)
      yield rpc("state.publish", { entity_id: "delete_preview", state: {
        path: args.path, target: args.target, route: `${args.target}:${args.path}`,
        content: result.content,
      } })
      return result
    }
    default: fail(`Unknown workbench action '${args.op}'`)
  }
  writeStage(mutation, draft)
  const result = yield* commit(mutation, { lines: ["Updated workbench"] }, caller, args.op === "recreate_item")
  if (!(["remove_part", "remove_adapter"].includes(args.op) || args.op === "set_adapter" && args.path) || same(before, draft)) return result
  const undo = pushStageUndo(before, data.workbench.stage.rev, args.op === "remove_part" ? "Remove part" : "Remove adapter")
  return { ...result, content: JSON.stringify({ message: result.content, undo }), undo }
}
function* editLibrary(data, args, caller) {
  const applied = function* (target, path, value) {
    return yield* saveTool(data, { target, path, [target]: value }, caller)
  }
  if (args.op === "new_item") {
    const row = assetPath(data, args.path, "slot", activeRecipe(data))
    const label = text(typeof args.value === "string" ? args.value : args.value?.label, "Item name")
    const value = typeof args.value === "object" ? args.value : {}
    return yield* saveTool(data, { target: "item", path: `${row.path} / ${label}`, item: { ...value, label } }, caller)
  }
  if (args.op === "move_item") {
    return yield* saveTool(data, { target: "item", path: args.path, item: { index: args.value } }, caller)
  }
  const target = args.target
  const subItemOp = ["preview_set", "edit_group"].includes(args.op)
  const path = subItemOp ? args.id : (args.id ?? args.path)
  if (!target || !path) fail("Specify target and path for Library edits")
  if (["new_group", "edit_group", "preview_set", "set_group_defaults"].includes(args.op)) {
    if (target !== "adapter") fail("Select an adapter first")
    let adapter
    let saveAt = path
    try { adapter = assetPath(data, path, "adapter").doc.value } catch (error) {
      if (error.message.startsWith("Ambiguous")) throw error
      const catalog = yield* imageCatalog(true)
      const { library, file } = resolveAdapterLibrary(data, catalog, path)
      adapter = { ...profileFor(data, catalog, file, library?.model).entry, ...(library?.model ? { model: library.model } : {}) }
      saveAt = library?.key ?? path
    }
    const at = patch => ({ file: adapter.file, ...(adapter.id == null && adapter.model ? { model: adapter.model } : {}), ...patch })
    const groups = [...adapter.prompt_sets]
    if (args.op === "preview_set") {
      const group = adapter.prompt_sets.find(group => group.id === args.path)
      if (!group) fail("Choose a word group")
      const row = { path: `${path}/${group.id}`, target: "adapter_set", content: `- ${adapter.label} / ${group.label}\nUndo available` }
      yield rpc("state.publish", { entity_id: "delete_preview", state: row })
      return { content: row.content }
    }
    if (args.op === "set_group_defaults") {
      return yield* applied("adapter", saveAt, at({ default_sets: args.value }))
    }
    if (args.op === "new_group") {
      const label = text(args.value, "Word group name")
      const id = freshId(slug(label), id => groups.some(group => group.id === id))
      groups.push({ id, label, positive: "", negative: "" })
    } else {
      const index = groups.findIndex(group => group.id === args.path)
      if (index < 0) fail("Choose a word group")
      groups[index] = assignFields({ ...groups[index] }, args.value, ["label", "positive", "negative"])
    }
    return yield* applied("adapter", saveAt, at({ prompt_sets: groups }))
  }
  const row = assetPath(data, path, target, activeRecipe(data))
  const asset = row.item ?? row.doc.value
  if (args.op === "new_slot" && target === "item") {
    const label = text(args.value, "Slot name")
    return yield* applied(target, path, { slots: [{ label, items: [] }] })
  }
  if (["attach_adapter", "edit_attached_adapter", "detach_adapter"].includes(args.op)) {
    if (!["item", "recipe", "block"].includes(target)) fail("Select a recipe, part or item first")
    const payload = target === "recipe" ? recipeAdapterNode(asset) : asset
    const loras = [...(payload.adapters ?? payload.loras ?? [])]
    const file = fileName(args.op === "attach_adapter" ? args.value : args.file)
    const index = loras.findIndex(bind => bind.file === file)
    if (args.op === "attach_adapter") {
      if (index >= 0) return { content: "Adapter already attached" }
      loras.push({ file, scale: null, use_sets: null })
    } else {
      if (index < 0) fail("Choose an attached adapter")
      if (args.op === "detach_adapter") loras.splice(index, 1)
      else if (args.field === "scale") loras[index] = { ...loras[index], scale: args.value }
      else if (args.field === "sets") loras[index] = { ...loras[index], use_sets: args.value }
      else if (args.field === "words_mode") {
        const detailModel = target === "recipe" ? (asset.params?.model ?? asset.model ?? null) : null
        const { entry } = profileFor(data, yield* imageCatalog(true), file, detailModel)
        const modes = { default: null, weights: [], custom: entry.default_sets?.length
          ? entry.default_sets : entry.prompt_sets.slice(0, 1).map(set => set.id) }
        if (!owns(modes, args.value)) fail("Choose an adapter word mode")
        if (args.value === "custom" && !entry.prompt_sets.length) fail("This adapter has no word groups")
        loras[index] = { ...loras[index], use_sets: modes[args.value] }
      } else fail("Choose an editable adapter field")
    }
    return yield* applied(target, path, target === "recipe" ? recipeAdapterPatch(asset, loras) : target === "block" ? { adapters: loras } : { loras })
  }
  if (target !== "item") fail("Select an item first")
  const slot = data.slots[args.value]?.value
  if (!slot?.shared) fail("Choose a shared slot")
  const mountIdValue = freshId(slot.id, id => (asset.slots ?? []).some(mount => mountId(mount) === id))
  return yield* applied(target, path, { slots: [{ slot_id: slot.id, mount_id: mountIdValue }] })
}
function* toolCall(name, args, caller, sessionUid = null) {
  if (!args || typeof args !== "object" || Array.isArray(args)) fail("Expected tool arguments")
  const activeSession = typeof sessionUid === "string" && sessionUid.trim() ? sessionUid.trim() : null
  if (name === "studio.upscale") {
    if (caller === "agent" && !activeSession) fail("Image upscale requires an active chat session")
    return yield* upscaleImage(args, imageScope(caller, activeSession), caller)
  }
  if (name === "studio.look") return yield* lookImages(args, activeSession)
  if (name === "studio.save" && args.target === "keep") {
    if (caller === "agent" && !activeSession) fail("Keeping images requires an active chat session")
    return yield* keepImages(args, imageScope(caller, activeSession))
  }
  switch (name) {
    case "studio.query": return yield* queryTool(args, caller)
    case "studio.read": return yield* readTool(yield* assets(), args, caller, activeSession)
    case "studio.save":
      if (args.target === "undo") return yield* saveTool(yield* assets(), args, caller)
      return yield* withCasRetry(data => saveTool(data, args, caller))
    case "studio.delete":
      if (args.target === "images") {
        if (caller === "agent" && !activeSession) fail("Deleting images requires an active chat session")
        return yield* deleteImages(args, imageScope(caller, activeSession))
      }
      return yield* withCasRetry(function* (data) {
        const mutation = new Mutation(data)
        const ids = args.ids ?? [args.path]
        if (!Array.isArray(ids) || !ids.length || ids.length > 64 || (args.ids && caller !== "ui")) fail("Select 1 to 64 assets")
        const changes = [...new Set(ids)].map(path => deleteAsset(mutation, { ...args, path }))
        const change = changes.length === 1 ? changes[0] : {
          path: `Delete ${changes.length} assets`, lines: changes.flatMap(row => row.lines),
        }
        const result = yield* commit(mutation, change, caller)
        yield rpc("state.publish", { entity_id: "delete_preview", state: {} })
        return result
      })
    case "studio.plan":
    case "studio.generate": return yield* generateOrPlan(yield* assets(), yield* imageCatalog(), args, name === "studio.plan", caller)
    case "studio.workbench":
      return yield* withCasRetry(data => editWorkbench(data, args, caller))
    default: fail(`Unknown Image Studio tool '${name}'`)
  }
}
// Finish a document read before starting the next mutation. A batch can
// update several collections, which the worker reads with separate RPCs.
const queue = []
const changedTools = new Set(["studio.save", "studio.delete", "studio.workbench"])
let running = false
let refreshQueued = false
function runNext() {
  if (running || (!queue.length && !refreshQueued)) return
  running = true
  if (!queue.length) {
    refreshQueued = false
    return drive(refreshViews(), () => {
      running = false
      runNext()
    })
  }
  const task = queue.shift()
  drive(toolCall(task.name, task.args, task.caller, task.session_uid), ({ stage_changed, ...result }) => {
    const needsRefresh = (changedTools.has(task.name) || Boolean(stage_changed)) && !result.is_error &&
      !["open", "open_drawer", "close_drawer", "focus_image", "open_change", "show_changes", "fill_preview", "fill_dismiss",
        "refresh", "delete_preview", "keep_image", "civitai_prepare", "civitai_lookup", "civitai_dismiss"].includes(task.args.op)
    const finish = () => {
      emit({ id: task.id, result: { is_error: false, ...result } })
      running = false
      runNext()
    }
    if (needsRefresh && task.caller === "ui") {
      refreshQueued = false
      return drive(refreshViews(), finish)
    }
    if (needsRefresh) refreshQueued = true
    finish()
  })
}
exports.service = ({ id, method, params, result, error }) => {
  if (!method) {
    acceptReply(id, result, error)
    return
  }
  if (method.startsWith("service.")) {
    emit({ id, result: { ok: true } })
    if (method === "service.init") {
      invalidateStudioIndex()
      running = true
      drive(publishFocus(null), () => {
        running = false
        refreshQueued = true
        runNext()
      })
    }
    return
  }
  if (method !== "tool.call") return
  const { name, args, caller = "agent", session_uid = null } = params
  queue.push({ id, name, args, caller, session_uid })
  runNext()
}
