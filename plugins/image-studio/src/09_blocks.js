function blockMountedIn(data, blockId) {
  const refs = []
  for (const { value: recipe } of Object.values(data.recipes ?? {})) {
    if ((recipe.sequence ?? []).some(node => node.kind === "block" && node.block_id === blockId)) {
      refs.push(recipe.name)
    }
  }
  for (const { value: block } of Object.values(data.blocks ?? {})) {
    if (block.id === blockId) continue
    if ((block.sequence ?? []).some(node => node.kind === "block" && node.block_id === blockId)) {
      refs.push(block.name)
    }
  }
  return refs
}

function saveBlock(mutation, args) {
  const input = args.block ?? {}
  const row = findOrCreate(mutation.data, args.path ?? input.id, "blocks", input.name)
  const current = row.doc?.value
  const block = assignFields(current ? { ...current } : {
    schema: 1, id: row.id, name: input.name, overlayable: false,
    positive: "", negative: "", adapters: [], slots: [], defaults: {},
    sequence: null, subject_ids: [], model_families: [], layout: null,
  }, input, ["name", "overlayable", "positive", "negative", "subject_ids", "model_families", "layout"])
  block.name = text(block.name, "Part name")
  normalizeBlockKindAndPosition(block, current, input)
  if (owns(input, "subject_ids")) block.subject_ids = normalizeSubjectIds(input.subject_ids)
  for (const key of ["positive", "negative"]) {
    if (block[key] != null && typeof block[key] !== "string") fail(`${key} must be text`)
  }
  if (owns(input, "adapters") || owns(input, "loras")) {
    block.adapters = normalizeBindings(owns(input, "adapters") ? input.adapters : input.loras)
  } else {
    block.adapters = normalizeBindings(block.adapters ?? [])
  }
  if (owns(input, "defaults")) {
    block.defaults = current ? mergeObject(current.defaults, input.defaults) : mergeObject({}, input.defaults)
  }
  if (owns(input, "slots")) {
    if (!Array.isArray(input.slots)) fail("Slots must be a list")
    rejectUnknownEntries(input.slots, "slot mount")
    block.slots = current
      ? mergeMounts(current.slots, input.slots, definition => {
        const key = mountId(definition)
        const existing = (current.slots ?? []).find(mount => mountId(mount) === key)
        return mountFrom({ ...existing, ...definition })
      })
      : input.slots.map(mountFrom)
  } else {
    block.slots = (block.slots ?? []).map(mountFrom)
  }
  if (owns(input, "sequence")) {
    if (input.sequence == null) block.sequence = null
    else {
      if (!Array.isArray(input.sequence)) fail("Sequence must be a list")
      block.sequence = normalizeSequence(input.sequence, true)
    }
  }
  if (owns(input, "layout")) {
    block.layout = input.layout == null ? null : normalizeLayout(input.layout)
  }
  reconcileSequence(input, block, "Parts", { positive: "", negative: "", slots: [] })
  mutation.set("blocks", block.id, block)
  return { path: block.name, lines: [`${current ? "~" : "+"} ${block.name}`] }
}

function deleteBlock(mutation, target, lines) {
  const data = mutation.data
  const refs = blockMountedIn(data, target.id)
  if (refs.length) fail(`'${target.path}' is still used by ${refs.join(", ")}. Remove it first.`)
  mutation.set("blocks", target.id, null)
  const stage = data.workbench?.stage?.value
  if (stage && ((stage.overlays ?? []).includes(target.id) || owns(stage.overlay_memory ?? {}, target.id))) {
    const next = clone(stage)
    next.overlays = (next.overlays ?? []).filter(id => id !== target.id)
    delete next.overlay_memory?.[target.id]
    for (const key of Object.keys(next.picks ?? {})) {
      if (key.startsWith(`@${target.id}/`)) delete next.picks[key]
    }
    mutation.set("workbench", "stage", next)
  }
}

function blockSlotPaths(data, block, prefix = "", seenBlocks = new Set()) {
  const paths = []
  function walk(mount, key, ancestors) {
    const doc = data.slots[mount.slot_id]
    if (!doc || ancestors.has(mount.slot_id) || ancestors.size >= MAX_SLOT_DEPTH) return
    const slot = doc.value
    const branch = new Set(ancestors).add(slot.id)
    paths.push({ type: "slot", id: slot.id, key, doc, mount })
    for (const entry of effectiveSlotItems(data, slot)) {
      for (const child of entry.item.slots ?? []) walk(child, childPath(key, entry.item, child), branch)
    }
  }
  function walkBlock(cur, curPrefix, seen) {
    if (!cur || seen.has(cur.id) || seen.size >= MAX_SLOT_DEPTH) return
    const nextSeen = new Set(seen).add(cur.id)
    for (const node of blockSequence(cur)) {
      if (node.kind === "slot") walk(node, `${curPrefix}${mountId(node)}`, new Set())
      else if (node.kind === "block") {
        const nested = data.blocks?.[node.block_id]?.value
        if (nested) walkBlock(nested, `${curPrefix}${nested.id}/`, nextSeen)
      }
    }
  }
  walkBlock(block, prefix, seenBlocks)
  return paths
}

function pruneBlockPicks(map, itemId, slotId, data, block, prefix, lines) {
  const next = dict(map)
  const known = new Map(blockSlotPaths(data, block, prefix).map(row => [row.key, row]))
  const removed = new Set([itemId, `${slotId}:${itemId}`])
  for (const [path, ids] of Object.entries(map ?? {})) {
    const mount = known.get(path)
    if (!mount) continue
    const matches = mount.id === slotId || (mount.doc.value.include_slots ?? []).includes(slotId)
    if (matches && ids.some(id => removed.has(id))) {
      const filtered = ids.filter(id => !removed.has(id))
      const allowNone = mount.mount.allow_none ?? mount.doc.value.allow_none
      next[path] = filtered.length || allowNone ? filtered : (mount.mount.default ?? mount.doc.value.default ?? [])
      if (next[path].some(id => removed.has(id))) next[path] = mount.doc.value.default
      lines.push(`- ${block.name} / ${path} default ${itemId}${!next[path].length ? " → None" : ""}`)
    }
  }
  return next
}

function pruneStageAfterItemDelete(mutation, itemId, slotId) {
  const data = mutation.data
  for (const [key, { value: draft }] of Object.entries(data.workbench)) {
    if (!key.startsWith("draft-")) continue
    const recipe = data.recipes[draft.recipe_id]?.value ?? EMPTY_RECIPE
    const picks = prunePicks(draft.picks, itemId, slotId, data, recipe, [])
    if (!same(picks, draft.picks)) mutation.set("workbench", key, { ...draft, picks })
  }
  const stage = data.workbench.stage?.value
  if (!stage) return
  const recipe = data.recipes[stage.active_recipe_id]?.value ?? EMPTY_RECIPE
  let picks = prunePicks(stage.picks, itemId, slotId, data, recipe, [])
  for (const blockId of stage.overlays ?? []) {
    const block = data.blocks?.[blockId]?.value
    if (block) picks = pruneBlockPicks(picks, itemId, slotId, data, block, `@${blockId}/`, [])
  }
  const memory = clone(stage.overlay_memory ?? {})
  for (const [blockId, saved] of Object.entries(memory)) {
    const block = data.blocks?.[blockId]?.value
    if (block) memory[blockId] = pruneBlockPicks(saved, itemId, slotId, data, block, `@${blockId}/`, [])
  }
  if (!same(picks, stage.picks) || !same(memory, stage.overlay_memory ?? {})) {
    mutation.set("workbench", "stage", { ...stage, picks, overlay_memory: memory })
  }
}

function checkBlockGraph(data, blockId, ancestors = []) {
  const block = data.blocks?.[blockId]?.value
  if (!block) fail(`Part '${blockId}' does not exist`)
  if (ancestors.includes(blockId)) fail(`Part cycle at '${blockId}'`)
  if (ancestors.length >= MAX_SLOT_DEPTH) fail(`Part '${blockId}' exceeds ${MAX_SLOT_DEPTH} levels`)
  const branch = [...ancestors, blockId]
  const mounts = []
  for (const node of blockSequence(block)) {
    if (node.kind === "block") checkBlockGraph(data, node.block_id, branch)
    else if (node.kind === "slot") mounts.push(node)
  }
  if (mounts.length) checkMounts(data, mounts, { ...EMPTY_RECIPE, defaults: block.defaults ?? {} }, null, [], "")
  const validPaths = new Map(blockSlotPaths(data, block).map(entry => [entry.key, entry]))
  for (const [path, selected] of Object.entries(block.defaults ?? {})) {
    const entry = validPaths.get(path)
    if (!entry) fail(`Unknown default path '${path}' in part '${block.id}'`)
    selection(entry.doc.value, entry.mount, selected, path, data)
  }
  if (block.layout != null) checkBlockLayout(data, block)
}

function checkIncludeSlots(data, slot) {
  const includes = slot.include_slots ?? []
  if (!Array.isArray(includes)) fail("include_slots must be a list")
  const seen = new Set()
  for (const incId of includes) {
    idOf(incId)
    if (incId === slot.id) fail(`Slot cycle in include_slots at '${slot.id}'`)
    if (seen.has(incId)) fail(`Duplicate include_slots entry '${incId}' in '${slot.id}'`)
    seen.add(incId)
    const target = data.slots[incId]?.value
    if (!target) fail(`Included slot '${incId}' does not exist`)
    if (!target.shared) fail(`Included slot '${incId}' must be a shared slot`)
    if ((target.include_slots ?? []).length > 0) fail(`Included slot '${incId}' cannot include other slots`)
  }
  if (includes.length > 0) {
    for (const other of Object.values(data.slots ?? {})) {
      if (other.value.id !== slot.id && (other.value.include_slots ?? []).includes(slot.id)) {
        fail(`Slot '${slot.id}' is included by '${other.value.id}' and cannot include other slots`)
      }
    }
  }
}

function checkAutoAttach(slot) {
  if (!slot.auto_attach) return
  if (typeof slot.auto_attach !== "object" || Array.isArray(slot.auto_attach)) fail("auto_attach must be an object")
  if (!slot.shared) fail("Only shared slots can be shown in every recipe")
  if (slot.auto_attach.scope != null && slot.auto_attach.scope !== "all") fail("Invalid auto_attach scope")
  if (slot.auto_attach.model_families != null && !Array.isArray(slot.auto_attach.model_families)) {
    fail("auto_attach model_families must be a list")
  }
  if (slot.auto_attach.anchor != null && !AUTO_ATTACH_ANCHORS.includes(slot.auto_attach.anchor)) {
    fail(`Invalid auto_attach anchor '${slot.auto_attach.anchor}'`)
  }
  if (slot.auto_attach.default_none !== true || slot.allow_none === false || (slot.default?.length ?? 0) > 0) {
    fail("A slot shown in every recipe must default to None.")
  }
}

function everywhereProjection(data, recipe, catalog) {
  const modelId = recipe.params?.model ?? recipe.model
  const model = catalog ? models(catalog).find(m => m.id === modelId) : (modelId ? { id: modelId } : null)
  const { explicit, absorbed } = collectRecipeSlotIds(data, recipe)
  const suppressed = new Set(recipe.suppress_slots ?? [])
  const rows = []
  for (const doc of Object.values(data.slots ?? {})) {
    const slot = doc.value
    if (!slot.shared || !slot.auto_attach) continue
    if (explicit.has(slot.id) || absorbed.has(slot.id)) continue
    if (!autoAttachMatchesModel(slot, model)) continue
    rows.push({ slot_id: slot.id, label: slot.label, on: !suppressed.has(slot.id) })
  }
  return rows
}

function detailFieldsProjection(target, asset, extra = null) {
  if (target === "recipe") return { model: asset.model ?? null }
  if (target === "block") {
    return {
      positive: asset.positive ?? "", negative: asset.negative ?? "",
      show_in_create: Boolean(asset.overlayable), works_with: asset.model_families ?? [],
    }
  }
  if (target === "slot") {
    return {
      selection: asset.selection ?? "single", default: asset.default ?? [],
      allow_none: asset.allow_none ?? true, none_label: asset.none_label ?? "None",
      show_everywhere: Boolean(asset.auto_attach),
      works_with: asset.auto_attach?.model_families ?? asset.model_families ?? [],
      also_offers: asset.include_slots ?? [],
    }
  }
  if (target === "adapter") {
    return {
      file: asset.file ?? "", on_disk: Boolean(extra?.on_disk),
      aliases: asset.aliases ?? [], default_scale: asset.default_scale ?? 1,
      recommended_scale: asset.recommended_scale ?? null,
    }
  }
  if (target === "subject") {
    return { name: asset.name ?? "", series: asset.series ?? "", aliases: asset.aliases ?? [] }
  }
  return {}
}

function samplingProjection(resolved, controls, draft, effective) {
  const params = controls.params ?? {}
  const caps = resolved.model?.image_capabilities ?? {}
  const steps = effective?.steps ?? caps.steps?.fixed ?? params.steps ?? caps.steps?.default
  const cfg = effective?.cfg ?? params.cfg ?? caps.cfg?.default
  const imgCount = count(params.count)
  const seedPart = controls.seed_mode === "fixed" && params.seed != null ? String(params.seed) : "Random"
  const parts = [
    params.upscale ? "2×" : null,
    seedPart,
    `${imgCount} ${imgCount === 1 ? "image" : "images"}`,
    steps != null ? `${steps} steps` : null,
    cfg != null && cfg !== caps.cfg?.default ? `CFG ${cfgText(cfg)}` : null,
  ].filter(Boolean)
  const overrides = draft.param_overrides ?? {}
  const samplingModified = ["steps", "cfg", "sampler", "seed", "seed_policy", "count", "upscale"]
    .some(key => overrides[key] != null && overrides[key] !== "")
  return { sampling_summary: parts.join(" · "), sampling_modified: samplingModified }
}

function pickersProjection(data, catalog) {
  const recipeDocs = documents(data, "recipes")
  const blockDocs = documents(data, "blocks")
  const sharedSlotDocs = documents(data, "slots").filter(row => row.doc.value.shared)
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
  const partEntry = row => {
    const entry = { value: row.id, label: row.label }
    const badge = partSubjectBadge(data, row.doc.value)
    if (badge) entry.badge = badge
    return entry
  }
  return capLists({
    recipes: [{ value: "-untitled", label: "Untitled" }, ...recipeDocs.map(row => {
      const entry = { value: row.id, label: row.label }
      const badge = recipeSubjectBadge(data, row.doc.value)
      if (badge) entry.badge = badge
      return entry
    })],
    // Parts shown in Create, then the rest. Together they are every part.
    parts: blockDocs.filter(row => isOverlayableKind(blockKind(row.doc.value))).map(partEntry),
    hidden_parts: blockDocs.filter(row => !isOverlayableKind(blockKind(row.doc.value))).map(partEntry),
    shared_slots: sharedSlotDocs.map(row => {
      const entry = { value: row.id, label: row.label }
      if (row.doc.value.auto_attach) entry.badge = "every recipe"
      return entry
    }),
    subjects: documents(data, "subjects").map(row => ({
      value: row.id, label: row.path, badge: (row.doc.value.aliases ?? []).slice(0, 2).join(", "),
    })),
    models: models(catalog).map(model => ({ value: model.id, label: modelLabel(model) })),
    gallery_adapters: [{ value: "", label: "All adapters" }, ...galleryAdapters.values()],
  }, [["subjects", "shared_slots", "hidden_parts"], ["parts", "recipes"]],
  (key, row) => key === "recipes" ? row.value === "-untitled" || row.value === (activeRecipe(data).id ?? "-untitled")
    : (key === "parts" || key === "hidden_parts") && (stageFor(data).overlays ?? []).includes(row.value))
}

const PUBLISH_LIMIT = 60000
// Trim lists, one group at a time and evenly within a group, until the published state fits the host limit.
// `keep` names rows that stay in any case. `capped` maps each trimmed list to its full length.
function capLists(state, groups, keep = () => false, limit = PUBLISH_LIMIT) {
  if (utf8Size(JSON.stringify(state)) <= limit) return state
  const full = Object.fromEntries(groups.flat().map(key => [key, state[key]]))
  const capped = {}
  for (const group of groups) {
    const fits = ratio => {
      for (const key of group) {
        const count = Math.floor(full[key].length * ratio)
        state[key] = full[key].filter((row, index) => index < count || keep(key, row))
      }
      return utf8Size(JSON.stringify({ ...state, capped: { ...capped, ...Object.fromEntries(group.map(key => [key, full[key].length])) } })) <= limit
    }
    let [low, high] = [0, 1]
    for (let step = 0; step < 12; step++) {
      const mid = (low + high) / 2
      if (fits(mid)) low = mid
      else high = mid
    }
    fits(low)
    for (const key of group) if (state[key].length < full[key].length) capped[key] = full[key].length
    state.capped = capped
    if (utf8Size(JSON.stringify(state)) <= limit) return state
  }
  fail("State is too large to display")
}

function diffLines(mutation, change) {
  const result = [...change.lines]
  const data = mutation.data
  const label = (collection, key) => data[collection][key]?.value.label
    ?? mutation.edits.get(`${collection}/${key}`)?.before?.value.label ?? key
  const words = (bind, profile) => bind.use_sets == null ? "Default words" : !bind.use_sets.length
    ? "Weights only" : bind.use_sets.map(id => profile?.prompt_sets.find(set => set.id === id)?.label ?? id).join(", ")
  const adapters = list => (list ?? []).map(bind => {
    const profile = Object.values(data.adapters).find(doc => doc.value.file === bind.file)?.value
    return `${profile?.label ?? bind.file} × ${bind.scale ?? "Inherit"} · ${words(bind, profile)}`
  }).join(", ")
  const slots = list => (list ?? []).map(mount => mount.label ?? label("slots", mount.slot_id)).join(", ")
  const fields = [
    ["label", "Name"], ["name", "Name"], ["positive", "Positive words"], ["negative", "Negative words"],
    ["loras", "Adapters", adapters], ["adapters", "Adapters", adapters], ["slots", "Slots", slots],
    ["suffix_positive", "Suffix words"], ["overlayable", "Show in Create"],
    ["model", "Model"], ["selection", "Selection"], ["allow_none", "Allow none"], ["none_label", "None label"],
    ["file", "File"], ["default_scale", "Default scale"], ["recommended_scale", "Recommended scale"], ["last_seen_sha256", "Checksum"],
    ["series", "Series"], ["aliases", "Aliases", list => (list ?? []).join(", ")],
    ["subject_ids", "Subjects", list => (list ?? []).map(id => data.subjects?.[id]?.value?.name ?? id).join(", ")],
  ]
  const emit = (caption, before, after) => {
    if (same(before, after)) return
    if (before != null && before !== "") result.push(`- ${caption} · ${before}`)
    if (after != null && after !== "") result.push(`+ ${caption} · ${after}`)
  }
  const changed = (before, after, prefix = "") => {
    for (const [key, caption, format = value => value] of fields) {
      if (!same(before?.[key], after?.[key])) emit(`${prefix}${caption}`, format(before?.[key]), format(after?.[key]))
    }
  }
  for (const edit of mutation.edits.values()) {
    if (edit.collection === "workbench") continue
    const previous = edit.before?.value
    const current = edit.value
    if (!current || !previous) {
      const value = current ?? previous
      const line = `${current ? "+" : "-"} ${value.label ?? value.name}`
      if (!result.some(existing => existing === line || existing.endsWith(` / ${value.label ?? value.name}`))) result.push(line)
      continue
    }
    if (edit.inverse?.item_id) {
      const itemId = edit.inverse.item_id
      const was = previous.items.find(item => item.id === itemId)
      const next = current.items.find(item => item.id === itemId)
      changed(was, next)
      const from = previous.items.indexOf(was)
      const to = current.items.indexOf(next)
      if (from >= 0 && to >= 0 && from !== to) result.push(`- Position ${from + 1}`, `+ Position ${to + 1}`)
      continue
    }
    changed(previous, current)
    changed(previous.prefix, current.prefix, "Prefix · ")
    if (current.items) {
      const names = slot => slot.default.map(id => slot.items.find(item => item.id === id)?.label ?? id).join(", ")
      emit("Defaults", names(previous), names(current))
      emit("Items", previous.items.map(item => item.label).join(", "), current.items.map(item => item.label).join(", "))
    }
    if (current.prompt_sets) {
      const sets = profile => profile.prompt_sets.map(set => `${set.label}: ${set.positive ?? ""}${set.negative ? ` · Avoid ${set.negative}` : ""}`).join("\n")
      emit("Word groups", sets(previous), sets(current))
    }
  }
  return result
}

// Library index and search, and Order editing.
let libraryQuery = ""
// A detail edit the backend refused, shown under its control until the next open or edit.
let detailErrors = null

function subjectWords(data, ids) {
  return (ids ?? []).flatMap(id => {
    const subject = data.subjects?.[id]?.value
    return subject ? [subject.name, subject.series, ...(subject.aliases ?? [])] : []
  })
}
function libraryMatch(fields) {
  const query = libraryQuery.trim().toLowerCase()
  return !query || fields.some(field => typeof field === "string" && field.toLowerCase().includes(query))
}

// Each group lists the rows that match the query. `totals` counts them before any row is left out.
function libraryProjection(data, catalog) {
  const countLabel = (count, unit) => `${count} ${unit}${count === 1 ? "" : "s"}`
  const slotCount = value => countLabel(Array.isArray(value.sequence)
    ? value.sequence.filter(node => node.kind === "slot").length : (value.slots ?? []).length, "slot")
  const rows = (collection, keep, row) => documents(data, collection).filter(entry => keep(entry.doc.value)
    && libraryMatch([entry.label, entry.path, ...entry.aliases, entry.doc.value.series, ...subjectWords(data, entry.doc.value.subject_ids)]))
    .map(entry => ({ key: entry.id, label: entry.path, ...row(entry.id, entry.doc.value) }))
  const groups = {
    recipes: rows("recipes", () => true, (id, value) => ({ route: `recipe:${id}`, count: slotCount(value) })),
    parts: rows("blocks", () => true, (id, value) => ({ route: `block:${id}`, count: slotCount(value) })),
    slots: rows("slots", value => value.shared, (id, value) => ({ route: `slot:${id}`, count: countLabel(value.items.length, "item") })),
    subjects: rows("subjects", () => true, id => ({ route: `subject:${id}`, count: countLabel(subjectAssetCount(data, id), "asset") })),
  }
  const files = adapterFiles(data, catalog)
  const adapters = files.filter(row => (row.references > 0 || row.registered)
    && libraryMatch([row.label, row.file, ...row.aliases, ...subjectWords(data, row.subject_ids)]))
  const totals = { ...Object.fromEntries(Object.entries(groups).map(([key, list]) => [key, list.length])), adapters: adapters.length }
  return capLists({
    ...groups, query: libraryQuery, totals, adapter_total: files.length, catalog_incomplete: catalog.loras_complete === false,
    adapters: adapters.slice(0, 28).map(({ key, file, route, label, uses, missing, relink }) => ({ key, file, route, label, uses, count: uses, missing, relink })),
  }, [["recipes", "subjects", "parts", "slots", "adapters"]])
}

function orderKey(node, index) {
  if (node.kind === "block") return `block:${node.block_id}`
  if (node.kind === "slot") return `slot:${mountId(node)}`
  if (node.kind === "inline") return node.id ? `text:${node.id}` : `text:#${index}`
  return node.kind
}
function orderProjection(data, nodes, asset) {
  return nodes.map((node, index) => {
    const row = {
      key: orderKey(node, index), kind: node.kind, label: "", value: "", first: index === 0, last: index === nodes.length - 1, removable: node.kind !== "overlays" && node.kind !== "run_prompt",
      join: joinKindOf(node.join_before), join_text: node.join_before ?? ", ", edit_route: "",
    }
    if (node.kind === "block") {
      return { ...row, label: `Part · ${data.blocks?.[node.block_id]?.value.name ?? node.block_id}`, edit_route: `block:${node.block_id}` }
    }
    if (node.kind === "slot") {
      const slot = data.slots?.[node.slot_id]?.value
      const entries = slot ? effectiveSlotItems(data, slot) : []
      const chosen = asset.defaults?.[mountId(node)] ?? node.default ?? slot?.default ?? []
      return {
        ...row, label: `Slot · ${node.label ?? slot?.label ?? node.slot_id}`, edit_route: `slot:${node.slot_id}`,
        value: entries.filter(entry => chosen.includes(entry.candidate_id)).map(entry => entry.item.label).join(", "),
        default_options: entries.map(entry => ({ value: entry.candidate_id, label: entry.item.label })), default: chosen,
        multi: slot?.selection === "multi", allow_none: node.allow_none ?? slot?.allow_none ?? true,
      }
    }
    if (node.kind === "inline") {
      return { ...row, label: "Text", value: (node.positive ?? "").split("\n")[0].slice(0, 60), positive: node.positive ?? "", negative: node.negative ?? "" }
    }
    return { ...row, label: node.kind === "overlays" ? "Parts from Create" : "This run" }
  })
}

function newSharedSlot(mutation, label) {
  const name = text(label, "Slot name")
  const id = freshId(slug(name), id => owns(mutation.data.slots, id))
  writeSlot(mutation, id, { label: name }, null)
  return id
}
function sharedSlotId(data, value) {
  const slot = data.slots[value]?.value
  if (!slot?.shared) fail("Choose a shared slot")
  return slot.id
}

const JOINS = { comma: null, space: " ", line: "\n", blank: "\n\n", none: "" }
// Order rows are addressed by key. The first edit of an older recipe writes its order and drops the old fields.
function editOrder(mutation, args) {
  const data = mutation.data
  const target = args.target === "block" ? "block" : "recipe"
  const row = assetPath(data, args.id, target)
  const asset = clone(row.doc.value)
  const legacy = target === "recipe" && !Array.isArray(asset.sequence)
  if (target === "block" && !Array.isArray(asset.sequence)) fail(`Part '${asset.name}' has no order`)
  if (legacy && (asset.slots ?? []).some(mount => mount.pinned)) fail("This recipe has a pinned slot. Replace it with a part before changing Order.")
  const nodes = target === "recipe" ? recipeSequence(asset) : asset.sequence.map(node => ({ ...node }))
  const index = nodes.map(orderKey).indexOf(args.path)
  const used = new Set(nodes.map(node => node.id).filter(Boolean))
  const fresh = base => {
    const id = freshId(base, id => used.has(id))
    used.add(id)
    return id
  }
  for (const node of nodes) {
    if (node.kind === "inline" && !node.id) node.id = fresh("text")
    if (node.kind === "slot") delete node.after_prompt
  }
  const node = nodes[index]
  const field = args.field
  if (args.op === "order_add") {
    if (field === "block") nodes.push({ kind: "block", block_id: assetPath(data, args.value, "block").id })
    else if (field === "slot" || field === "new_slot") {
      const slotId = field === "slot" ? sharedSlotId(data, args.value) : newSharedSlot(mutation, args.value)
      nodes.push({ kind: "slot", slot_id: slotId, mount_id: freshId(slotId, id => nodes.some(node => node.kind === "slot" && mountId(node) === id)) })
    } else if (field === "text") nodes.push({ kind: "inline", id: fresh("text"), positive: text(args.value, "Text") })
    else fail("Choose a part, a shared slot, a new slot or text")
  } else if (!node) fail("Choose a row in Order")
  else if (field === "up" || field === "down") {
    const to = index + (field === "up" ? -1 : 1)
    if (to >= 0 && to < nodes.length) [nodes[index], nodes[to]] = [nodes[to], nodes[index]]
  } else if (field === "remove") {
    if (node.kind === "overlays" || node.kind === "run_prompt") fail(`${node.kind === "overlays" ? "Parts from Create" : "This run"} stays in every order`)
    nodes.splice(index, 1)
    // Recipe adapters live on a text row, so they move to the next one or keep an empty row.
    if (target === "recipe" && node.kind === "inline" && node.adapters?.length) {
      const host = nodes.find(other => other.kind === "inline")
      if (host) host.adapters = [...(host.adapters ?? []), ...node.adapters]
      else nodes.splice(index, 0, { kind: "inline", id: node.id, positive: "", adapters: node.adapters })
    }
  } else if (field === "join") {
    if (!owns(JOINS, args.value)) fail("Choose how this row is joined")
    if (JOINS[args.value] == null) delete node.join_before
    else node.join_before = JOINS[args.value]
  } else if (field === "positive" || field === "negative") {
    if (node.kind !== "inline") fail("Only a Text row has its own words")
    node[field] = typeof args.value === "string" ? args.value : fail("Enter text")
  } else if (field === "allow_none" || field === "default") {
    if (node.kind !== "slot") fail("Only a slot row has a default")
    if (field === "allow_none") node.allow_none = Boolean(args.value)
    else asset.defaults = { ...asset.defaults, [mountId(node)]: Array.isArray(args.value) ? args.value : [args.value].filter(Boolean) }
  } else fail("Choose an Order setting")
  asset.sequence = normalizeSequence(nodes, target === "block")
  if (legacy) Object.assign(asset, { prefix: {}, slots: [], suffix_positive: "" })
  mutation.set(target === "recipe" ? "recipes" : "blocks", asset.id, asset)
  return { path: asset.name, lines: [`~ ${asset.name} / Order`] }
}

// A part without its own order keeps a plain list of slots.
function editPartSlots(mutation, args) {
  const block = clone(assetPath(mutation.data, args.id, "block").doc.value)
  const slots = block.slots ?? []
  if (args.field === "remove") {
    if (!slots.some(mount => mountId(mount) === args.path)) fail("Choose a slot of this part")
    block.slots = slots.filter(mount => mountId(mount) !== args.path)
  } else {
    const slotId = args.field === "slot" ? sharedSlotId(mutation.data, args.value) : newSharedSlot(mutation, args.value)
    block.slots = [...slots, { slot_id: slotId, mount_id: freshId(slotId, id => slots.some(mount => mountId(mount) === id)) }]
  }
  mutation.set("blocks", block.id, block)
  return { path: block.name, lines: [`~ ${block.name} / Slots`] }
}

function* editStructure(data, args, caller) {
  const mutation = new Mutation(data)
  const change = args.op === "part_slots" ? editPartSlots(mutation, args) : editOrder(mutation, args)
  pruneRemovedMountPaths(mutation, change.lines)
  pruneBlockDefaults(mutation)
  checkGraph(data)
  change.lines = diffLines(mutation, change)
  return yield* commit(mutation, change, caller)
}
