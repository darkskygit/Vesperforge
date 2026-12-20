class Mutation {
  constructor(data) {
    this.data = data
    this.edits = new Map()
  }

  set(collection, key, value, inverse = null) {
    const doc = this.data[collection][key]
    if (!doc && value == null) return
    if (doc && same(doc.value, value)) return
    const ref = `${collection}/${key}`
    const previous = this.edits.get(ref)
    const before = previous ? previous.before : doc
    const previousInverse = previous?.inverse
    const undo = !previous ? inverse
      : (inverse && previousInverse && inverse.item_id === previousInverse.item_id ? previousInverse : null)
    this.edits.set(ref, { collection, key, value, before, inverse: undo })
    if (value == null) delete this.data[collection][key]
    else this.data[collection][key] = { rev: before?.rev ?? 0, value }
  }

  operations() {
    return [...this.edits.values()].map(edit => ({
      collection: edit.collection, key: edit.key, expected_rev: edit.before?.rev ?? 0,
      ...(edit.value == null ? { op: "delete" } : { op: "put", value: edit.value }),
    }))
  }

  undoOps(result = []) {
    return [...this.edits.values()].map((edit, index) => ({
      ...(edit.inverse ?? { kind: "put_doc", prev_value: edit.before?.value ?? null }),
      doc_ref: { collection: edit.collection, key: edit.key },
      expected_after_rev: result[index]?.rev ?? Number.MAX_SAFE_INTEGER,
    }))
  }
}
function itemEdit(mutation, slot, value, index, previous, previousIndex, newDefault = slot.default) {
  const next = slot.items.filter(item => item.id !== (previous?.id ?? value?.id))
  if (value) next.splice(index, 0, value)
  mutation.set("slots", slot.id, { ...slot, items: next, default: newDefault }, {
    kind: previous ? "put_item" : "delete_item",
    item_id: previous?.id ?? value.id, prev_item: previous ?? null, prev_index: previousIndex,
    reset_defaults: !same(newDefault, slot.default) ? slot.default : undefined,
  })
}
function inlineMount(mutation, definition, owner, currentSlots = []) {
  if (definition.slot_id) return mountFrom(definition)
  const candidateId = definition.id ? idOf(definition.id) : slug(`${owner.item_id}-${definition.label}`)
  const existingMount = (currentSlots ?? []).find(mount => {
    const slot = mutation.data.slots[mount.slot_id]?.value
    return slot && !slot.shared && same(slot.owner, owner)
      && (slot.id === candidateId || (definition.label && slot.label === definition.label))
  })
  if (existingMount) {
    const existing = mutation.data.slots[existingMount.slot_id].value
    writeSlot(mutation, existing.id, { ...definition, shared: false }, existing, owner)
    return mountFrom({ ...existingMount, ...assignFields({}, definition, ["mount_id", "pinned", "after_prompt"]), slot_id: existing.id })
  }
  const id = freshId(candidateId, id => owns(mutation.data.slots, id))
  writeSlot(mutation, id, { ...definition, shared: false }, null, owner)
  return mountFrom({ slot_id: id, ...assignFields({}, definition, ["mount_id", "pinned", "after_prompt"]) })
}
function mergeObject(current, patch) {
  const merged = { ...(current ?? {}) }
  for (const [key, value] of Object.entries(patch ?? {})) {
    if (value === null) delete merged[key]
    else merged[key] = value
  }
  return merged
}
function mergeMounts(existing, incoming, build) {
  const merged = [...(existing ?? [])]
  for (const definition of incoming) {
    const next = build(definition)
    const key = mountId(next)
    const index = merged.findIndex(mount => mountId(mount) === key)
    if (index >= 0) merged[index] = next
    else merged.push(next)
  }
  return merged
}
function normalizeItem(mutation, slotId, current, input, fallbackId = null, options = {}) {
  const label = text(input.label ?? current?.label ?? fallbackId, "Item name")
  const id = current?.id ?? idOf(input.id ?? fallbackId ?? slug(label))
  const item = { ...normalizedPayload(current ?? {}, input), id, label }
  if (owns(input, "slots")) {
    if (!Array.isArray(input.slots)) fail("Child slots must be a list")
    const build = definition => inlineMount(mutation, definition, { slot_id: slotId, item_id: id }, current?.slots)
    item.slots = current && !options.replaceSlots ? mergeMounts(current.slots, input.slots, build) : input.slots.map(build)
  }
  return item
}
function writeSlot(mutation, id, input, current, owner = null) {
  const slot = assignFields(current ? { ...current } : {
    schema: 1, id, label: id, shared: owner == null, owner, selection: "single",
    allow_none: true, none_label: "None", model_families: [], default: [], items: [],
  }, input, ["label", "shared", "selection", "allow_none", "none_label", "model_families", "default"])
  slot.label = text(slot.label, "Slot name")
  if (slot.shared) slot.owner = null
  if (owns(input, "items")) {
    if (!Array.isArray(input.items)) fail("Slot items must be a list")
    if (current) {
      const merged = [...current.items]
      for (const definition of input.items) {
        const key = definition.id ?? slug(definition.label)
        const index = merged.findIndex(item => item.id === key)
        const next = normalizeItem(mutation, id, index >= 0 ? merged[index] : null, definition)
        if (index >= 0) merged[index] = next
        else merged.push(next)
      }
      slot.items = merged
    } else {
      slot.items = input.items.map(definition => normalizeItem(mutation, id, null, definition))
    }
  }
  if (input.move_item) {
    const previous = selection({ ...slot, selection: "single" }, {}, input.move_item.item, slot.label)[0]
    if (!previous) fail("Choose an item to move")
    const index = integer(input.move_item.index, 0, slot.items.length - 1, "Item position")
    return itemEdit(mutation, slot, previous, index, previous, slot.items.indexOf(previous))
  }
  mutation.set("slots", id, slot)
}

function ensureItemParent(mutation, parts) {
  const data = mutation.data
  const path = parts.join(" / ")
  try {
    return assetPath(data, path, "slot", activeRecipe(data)).doc
  } catch (error) {
    if (error.message.startsWith("Ambiguous") || parts.length < 3) throw error
  }

  const slotLabel = parts[parts.length - 1]
  const ownerPath = parts.slice(0, -1).join(" / ")
  let owner
  try {
    owner = assetPath(data, ownerPath, "item", activeRecipe(data))
  } catch (error) {
    if (error.message.startsWith("Ambiguous")) throw error
    const { value: parent } = ensureItemParent(mutation, parts.slice(0, -2))
    const label = parts[parts.length - 2]
    const id = freshId(slug(label), id => parent.items.some(item => item.id === id))
    const item = normalizeItem(mutation, parent.id, null, { label, id })
    itemEdit(mutation, parent, item, parent.items.length, null, null)
    owner = { doc: data.slots[parent.id], item }
  }
  const slot = owner.doc.value
  const mount = inlineMount(mutation, { label: slotLabel }, { slot_id: slot.id, item_id: owner.item.id })
  const index = slot.items.indexOf(owner.item)
  itemEdit(mutation, slot, { ...owner.item, slots: [...(owner.item.slots ?? []), mount] },
    index, owner.item, index)
  return data.slots[mount.slot_id]
}
function saveItem(mutation, args, options = {}) {
  const data = mutation.data
  const input = args.item ?? {}
  const path = text(args.path, "Item path")
  const parts = path.split("/").map(part => part.trim())
  let target
  try { target = assetPath(data, path, "item", activeRecipe(data)) } catch (error) {
    if (error.message.startsWith("Ambiguous")) throw error
  }
  if (!target && parts.length < 2) fail("Use a slot and item path to create an item")
  const name = parts.pop()
  const parent = target?.doc ?? ensureItemParent(mutation, parts)
  const slot = parent.value
  const previous = target?.item
  const index = previous ? slot.items.indexOf(previous) : slot.items.length
  const id = previous?.id ?? freshId(input.id ? idOf(input.id) : slug(name), id => slot.items.some(item => item.id === id))
  const value = normalizeItem(mutation, slot.id, previous, { label: previous?.label ?? name, ...input }, id, options)
  itemEdit(mutation, slot, value, input.index == null ? index :
    integer(input.index, 0, slot.items.length - Number(Boolean(previous)), "Item position"), previous, index)
  for (const child of previous?.slots ?? []) {
    if (!value.slots?.some(mount => mount.slot_id === child.slot_id)) deletePrivate(mutation, child.slot_id)
  }
  const displayPath = target?.path ?? `${slot.label} / ${value.label}`
  return { path: displayPath, lines: [`${previous ? "~" : "+"} ${displayPath}`] }
}
function saveRecipe(mutation, args, options = {}) {
  const input = args.recipe ?? {}
  const row = findOrCreate(mutation.data, args.path, "recipes", input.name)
  const current = row.doc?.value
  const recipe = assignFields(current ? { ...current } : {
    schema: 1, id: row.id, name: input.name, model: null, prefix: {}, slots: [], defaults: {},
    suffix_positive: "", params: {},
  }, input, ["name", "model", "suffix_positive"])
  recipe.name = text(recipe.name, "Recipe name")
  if (owns(input, "prefix")) {
    const mergedPrefix = current ? mergeObject(current.prefix, input.prefix) : mergeObject({}, input.prefix)
    recipe.prefix = normalizedPayload({}, mergedPrefix)
  } else {
    recipe.prefix = normalizedPayload({}, recipe.prefix ?? {})
  }
  if (owns(input, "params")) {
    recipe.params = current ? mergeObject(current.params, input.params) : mergeObject({}, input.params)
  }
  if (owns(input, "defaults")) {
    recipe.defaults = current ? mergeObject(current.defaults, input.defaults) : mergeObject({}, input.defaults)
  }
  if (owns(input, "slots")) {
    if (!Array.isArray(input.slots)) fail("Slots must be a list")
    recipe.slots = current && !options.replaceSlots
      ? mergeMounts(current.slots, input.slots, definition => {
        const key = mountId(definition)
        const existing = current.slots.find(mount => mountId(mount) === key)
        return mountFrom({ ...existing, ...definition })
      })
      : input.slots.map(mountFrom)
  } else {
    recipe.slots = recipe.slots.map(mountFrom)
  }
  mutation.set("recipes", recipe.id, recipe)
  return { path: recipe.name, lines: [`${current ? "~" : "+"} ${recipe.name}`] }
}
function deletePrivate(mutation, slotId, lines = []) {
  const slot = mutation.data.slots[slotId]?.value
  if (!slot || slot.shared) return
  for (const item of slot.items) for (const mount of item.slots ?? []) deletePrivate(mutation, mount.slot_id, lines)
  mutation.set("slots", slotId, null)
  lines.push(`- Private slot ${slot.label}`)
}
// Calls visit(file, rename) once for each adapter binding a document holds.
function eachBinding(value, collection, visit) {
  const list = items => { for (const item of items ?? []) visit(item.file, to => { item.file = to }) }
  if (collection === "slots") for (const item of value.items) list(item.loras)
  if (collection === "recipes") list(value.prefix?.loras)
  if (collection !== "workbench") return
  for (const key of ["frozen_word_overrides", "changed_picks"]) {
    for (const row of Object.values(value[key] ?? {})) {
      for (const entry of Object.values(row)) list((entry.payload ?? entry).loras)
    }
  }
  for (const orphan of value.orphaned_picks ?? []) for (const entry of orphan.entries) {
    for (const item of entry.items) list(item.payload.loras)
  }
  for (const file of Object.keys(value.adapter_overrides ?? {})) visit(file, to => {
    value.adapter_overrides[to] = { ...value.adapter_overrides[file], ...value.adapter_overrides[to] }
    delete value.adapter_overrides[file]
  })
  const target = value.vary?.target
  if (typeof target === "string" && target.startsWith("adapter:")) {
    visit(target.slice(8), to => { value.vary.target = `adapter:${to}` })
  }
}
function bindingReferences(value, collection, from, to) {
  let count = 0
  eachBinding(value, collection, (file, rename) => {
    if (file !== from) return
    count++
    if (to) rename(to)
  })
  return count
}
function splitAdapterPath(catalog, rawPath) {
  if (typeof rawPath !== "string") return { path: rawPath, model: null }
  const at = rawPath.lastIndexOf("@")
  if (at <= 0 || at === rawPath.length - 1) return { path: rawPath, model: null }
  const model = rawPath.slice(at + 1)
  const known = (catalog.loras ?? []).some(item => item.model === model)
    || (catalog.models ?? []).some(item => item.id === model)
  return known ? { path: rawPath.slice(0, at), model } : { path: rawPath, model: null }
}
function saveAdapter(mutation, catalog, args) {
  const input = args.adapter ?? {}
  const { path: basePath, model: pathModel } = splitAdapterPath(catalog, args.path)
  const row = findOrCreate(mutation.data, basePath, "adapters", input.file)
  const current = row.doc?.value
  const file = fileName(input.file ?? current?.file)
  if (current && file !== current.file) fail("Use Relink to change the adapter file")
  if (Object.values(mutation.data.adapters).some(doc => doc.value.id !== row.id && doc.value.file === file)) fail("This file already has an adapter profile")
  const disk = findCatalogLora(catalog, file, pathModel) ?? catalog.loras.find(item => (item.name ?? item.file) === file)
  const initial = profileFor(mutation.data, catalog, file, pathModel).entry
  const adapter = assignFields(current ? { ...current } : {
    ...initial, schema: 1, id: row.id, last_seen_sha256: disk?.sha256 ?? null,
  }, input, ["label", "default_scale"])
  if (owns(input, "prompt_sets")) {
    if (!Array.isArray(input.prompt_sets)) fail("Word groups must be lists")
    if (current) {
      const merged = [...current.prompt_sets]
      for (const group of input.prompt_sets) {
        const gid = idOf(group.id ?? slug(group.label))
        const next = { ...group, id: gid }
        const index = merged.findIndex(existing => existing.id === gid)
        if (index >= 0) merged[index] = { ...merged[index], ...next }
        else merged.push(next)
      }
      adapter.prompt_sets = merged
    } else {
      adapter.prompt_sets = input.prompt_sets.map(group => ({ ...group, id: idOf(group.id ?? slug(group.label)) }))
    }
  }
  if (owns(input, "default_sets")) {
    if (!Array.isArray(input.default_sets)) fail("Word groups must be lists")
    adapter.default_sets = [...input.default_sets]
  }
  if (!Array.isArray(adapter.prompt_sets) || !Array.isArray(adapter.default_sets)) fail("Word groups must be lists")
  if (adapter.default_scale != null && !Number.isFinite(adapter.default_scale)) fail("Default scale must be a number")
  const groups = new Set(adapter.prompt_sets.map(group => idOf(group.id)))
  if (groups.size !== adapter.prompt_sets.length || !adapter.default_sets.every(group => groups.has(group))) fail("Check adapter word group ids and defaults")
  if (input.acknowledge_sha256) {
    if (!disk?.sha256) fail("Adapter file is missing")
    adapter.last_seen_sha256 = disk.sha256
  }
  if (input.relink_to) {
    if (catalog.loras_complete === false) fail("Adapter relink is paused while adapter files are incomplete")
    const to = fileName(input.relink_to)
    if (to === file) fail("Choose a different file")
    if (disk) fail("The original adapter is still on disk")
    if (!adapter.last_seen_sha256 || !catalog.loras.some(candidate =>
      (candidate.name ?? candidate.file) === to && candidate.sha256 === adapter.last_seen_sha256)) {
      fail("Choose a replacement with the same checksum")
    }
    if (Object.values(mutation.data.adapters).some(doc => doc.value.file === to)) fail("The replacement already has an adapter profile")
    let places = 0
    for (const collection of ["slots", "recipes", "workbench"]) for (const [key, doc] of Object.entries(mutation.data[collection])) {
      const value = clone(doc.value)
      const refs = bindingReferences(value, collection, file, to)
      if (refs) mutation.set(collection, key, value)
      places += refs
    }
    adapter.file = to
    mutation.set("adapters", row.id, adapter)
    return { path: adapter.label, lines: [`- ${file}`, `+ ${to} (${places} places)`], relink: true }
  }
  mutation.set("adapters", row.id, adapter)
  return { path: adapter.label, lines: [`${current ? "~" : "+"} ${adapter.label}`] }
}

function mountedIn(data, slotId) {
  const references = []
  for (const { value: recipe } of Object.values(data.recipes)) {
    if (recipe.slots.some(mount => mount.slot_id === slotId)) references.push(recipe.name)
  }
  for (const { value: slot } of Object.values(data.slots)) {
    for (const item of slot.items) {
      if (item.slots?.some(mount => mount.slot_id === slotId)) references.push(`${slot.label} / ${item.label}`)
    }
  }
  return references
}
function prunePicks(map, itemId, slotId, data, recipe, lines) {
  const next = dict(map)
  const known = new Map(itemPaths(data, recipe).filter(row => row.type === "slot").map(row => [row.key, row]))
  for (const [path, ids] of Object.entries(map ?? {})) {
    const mount = known.get(path)
    if (!mount) delete next[path]
    else if (mount.id === slotId && ids.includes(itemId)) {
      const filtered = ids.filter(id => id !== itemId)
      const allowNone = mount.mount.allow_none ?? mount.doc.value.allow_none
      next[path] = filtered.length || allowNone ? filtered : defaultsFor(recipe, mount.doc.value, mount.mount, path)
      if (next[path].includes(itemId)) next[path] = mount.doc.value.default
      lines.push(`- ${recipe.name} / ${path} default ${itemId}${!next[path].length ? " → None" : ""}`)
    }
  }
  return next
}
function deleteItem(mutation, target, lines) {
  const data = mutation.data
  const slot = target.doc.value
  const itemId = target.item.id
  const remaining = slot.items.filter(item => item.id !== itemId)
  const pickReplacement = (defaults, allowNone, pinned = false) => {
    const next = defaults.filter(id => id !== itemId)
    return next.length || (allowNone && !pinned) || !remaining.length ? next : [remaining[0].id]
  }
  const newDefault = pickReplacement(slot.default, slot.allow_none)
  itemEdit(mutation, slot, null, 0, target.item, slot.items.indexOf(target.item), newDefault)

  function resetMounts(mounts, parent) {
    return mounts?.map(mount => {
      if (mount.slot_id !== slot.id || !mount.default?.includes(itemId)) return mount
      const next = pickReplacement(mount.default, mount.allow_none ?? slot.allow_none, mount.pinned)
      lines.push(`- ${parent} / ${mount.label ?? slot.label} default ${itemId}${next.length ? "" : " → None"}`)
      return { ...mount, default: next }
    })
  }
  for (const [id, { value }] of Object.entries(data.slots)) {
    const items = value.items.map(item => ({ ...item, slots: resetMounts(item.slots, `${value.label} / ${item.label}`) }))
      .map(item => item.slots === undefined ? Object.fromEntries(Object.entries(item).filter(([key]) => key !== "slots")) : item)
    if (!same(items, value.items)) mutation.set("slots", id, { ...value, items })
  }
  for (const [id, { value }] of Object.entries(data.recipes)) {
    const recipe = { ...value, slots: resetMounts(value.slots, value.name) }
    recipe.defaults = prunePicks(value.defaults, itemId, slot.id, data, recipe, lines)
    mutation.set("recipes", id, recipe)
  }
  for (const [key, { value: draft }] of Object.entries(data.workbench)) {
    if (!key.startsWith("draft-")) continue
    const recipe = data.recipes[draft.recipe_id]?.value ?? EMPTY_RECIPE
    const picks = prunePicks(draft.picks, itemId, slot.id, data, recipe, [])
    if (!same(picks, draft.picks)) mutation.set("workbench", key, { ...draft, picks })
  }
  for (const mount of target.item.slots ?? []) deletePrivate(mutation, mount.slot_id, lines)
}
function unmountSlot(mutation, args, lines) {
  const data = mutation.data
  const active = activeRecipe(data)
  const parts = text(args.path, "Mount path").split("/").map(part => part.trim())
  const name = parts.pop()
  if (!parts.length && !active.id) fail("Select a recipe before unmounting a slot")
  const path = parts.join(" / ") || active.id
  const [slotId, itemId] = path.split("=")
  const item = itemId && data.slots[slotId]?.value.items.find(item => item.id === itemId)
  const owner = item ? assetPath(data, path, "item", active) : choose(path, [
    ...documents(data, "recipes"), ...targetPaths(data, active, "item"),
  ], "mount owner")
  const asset = owner.item ?? owner.doc.value
  const selected = choose(name, (asset.slots ?? []).map(mount => {
    const label = mount.label ?? data.slots[mount.slot_id]?.value.label ?? mount.slot_id
    return { id: mount.slot_id, key: mountId(mount), label, path: label }
  }), "slot mount")
  const slots = asset.slots.filter(mount => mountId(mount) !== selected.key)
  if (owner.item) {
    const slot = owner.doc.value
    const index = slot.items.indexOf(owner.item)
    itemEdit(mutation, slot, { ...asset, slots }, index, owner.item, index)
    if (!slots.some(mount => mount.slot_id === selected.id)) deletePrivate(mutation, selected.id, lines)
  } else mutation.set("recipes", owner.id, { ...asset, slots })
  pruneRemovedMountPaths(mutation, lines)
  lines.push(`- Unmount ${owner.path} / ${selected.path}`)
}
function deleteAdapterSet(mutation, args, lines) {
  const parts = text(args.path, "Word group path").split("/").map(part => part.trim())
  const name = parts.pop()
  const target = assetPath(mutation.data, parts.join("/"), "adapter")
  const value = target.doc.value
  const group = choose(name, value.prompt_sets.map(set => ({ ...set, key: set.id, path: set.label })), "word group")
  mutation.set("adapters", target.id, { ...value,
    default_sets: value.default_sets.filter(id => id !== group.id),
    prompt_sets: value.prompt_sets.filter(set => set.id !== group.id),
  })
  lines.push(`- ${target.path} / ${group.label}`)
}
function deleteAdapter(mutation, target, lines) {
  const data = mutation.data
  const file = target.doc.value.file
  let refs = 0
  for (const collection of ["slots", "recipes", "workbench"]) {
    for (const doc of Object.values(data[collection])) refs += bindingReferences(doc.value, collection, file)
  }
  mutation.set("adapters", target.id, null)
  if (refs > 0) lines.push(`~ ${refs} ${refs === 1 ? "reference" : "references"} will fall back to file defaults`)
}
function deleteAsset(mutation, args) {
  const data = mutation.data
  const lines = []
  if (args.target === "unmount_slot") unmountSlot(mutation, args, lines)
  else if (args.target === "adapter_set") deleteAdapterSet(mutation, args, lines)
  else {
    if (!["recipe", "slot", "item", "adapter"].includes(args.target)) fail("Choose a recipe, slot, item, adapter, word group or mount")
    const target = assetPath(data, args.path, args.target, activeRecipe(data))
    lines.push(`- ${target.path}`)
    switch (args.target) {
      case "adapter":
        deleteAdapter(mutation, target, lines)
        break
      case "item":
        deleteItem(mutation, target, lines)
        break
      case "slot": {
        const references = mountedIn(data, target.id)
        if (references.length) fail(`'${target.path}' is still mounted by ${references.join(", ")}. Unmount it first.`)
        const slot = target.doc.value
        for (const item of slot.items) for (const mount of item.slots ?? []) deletePrivate(mutation, mount.slot_id, lines)
        mutation.set("slots", target.id, null)
        break
      }
      case "recipe":
        mutation.set("recipes", target.id, null)
        mutation.set("workbench", draftKey(target.id), null)
        if (data.workbench.active?.value.recipe_id === target.id) {
          mutation.set("workbench", "active", { schema: 1, recipe_id: null })
        }
        break
    }
  }
  checkGraph(data)
  return { path: lines[0]?.replace(/^[-+] /, "") ?? args.path, lines }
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
    ["loras", "Adapters", adapters], ["slots", "Slots", slots], ["suffix_positive", "Suffix words"],
    ["model", "Model"], ["selection", "Selection"], ["allow_none", "Allow none"], ["none_label", "None label"],
    ["file", "File"], ["default_scale", "Default scale"], ["last_seen_sha256", "Checksum"],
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
function pruneRemovedMountPaths(mutation, lines) {
  const data = mutation.data
  const previous = { ...data, slots: dict(data.slots) }
  for (const edit of mutation.edits.values()) {
    if (edit.collection !== "slots") continue
    if (edit.before) previous.slots[edit.key] = edit.before
    else delete previous.slots[edit.key]
  }
  for (const [id, doc] of Object.entries(data.recipes)) {
    const old = mutation.edits.get(`recipes/${id}`)?.before?.value ?? doc.value
    const before = new Set(itemPaths(previous, old).filter(row => row.type === "slot").map(row => row.key))
    const after = new Set(itemPaths(data, doc.value).filter(row => row.type === "slot").map(row => row.key))
    const present = ([path]) => !before.has(path) || after.has(path)
    const defaults = Object.fromEntries(Object.entries(doc.value.defaults ?? {}).filter(present))
    if (!same(defaults, doc.value.defaults)) {
      lines.push(`- Unmounted defaults in ${doc.value.name}`)
      mutation.set("recipes", id, { ...doc.value, defaults })
    }
    const key = draftKey(id)
    const draft = data.workbench[key]?.value
    if (draft) {
      const picks = Object.fromEntries(Object.entries(draft.picks ?? {}).filter(present))
      if (!same(picks, draft.picks)) mutation.set("workbench", key, { ...draft, picks })
    }
  }
}

function saveDraft(mutation, recipe, draft, args) {
  const params = { ...recipe.params, ...draft.param_overrides }
  const model = params.model ?? recipe.model
  delete params.model
  if (params.size_mode === "custom") params.size_mode = "pixels"
  const defaults = { ...recipe.defaults, ...draft.picks }
  // A deleted image pick is temporary. Retain the persisted default for that path.
  for (const orphan of draft.orphaned_picks ?? []) {
    if (owns(recipe.defaults, orphan.path)) defaults[orphan.path] = recipe.defaults[orphan.path]
    else delete defaults[orphan.path]
  }
  const saveAs = args.name != null
  const name = saveAs ? text(args.name, "Recipe name") : recipe.name
  if (saveAs && Object.values(mutation.data.recipes).some(doc => normalizedPath(doc.value.name) === normalizedPath(name))) {
    fail("A recipe with that name already exists. Choose another name.")
  }
  const targetId = saveAs ? freshId(slug(name), id => owns(mutation.data.recipes, id)) : (recipe.id ?? slug(name))
  saveRecipe(mutation, { path: targetId, recipe: { name, model, defaults, params,
    prefix: recipe.prefix, slots: recipe.slots, suffix_positive: recipe.suffix_positive,
  } })
  const saved = mutation.data.recipes[targetId].value
  mutation.set("workbench", "active", { schema: 1, recipe_id: saved.id })
  mutation.set("workbench", draftKey(saved.id), {
    ...draft, recipe_id: saved.id, picks: {}, param_overrides: {}, orphaned_picks: [],
    frozen_word_overrides: {}, changed_picks: {}, locked_from_image: null, source_blob: null,
  })
  if (saved.id !== recipe.id && recipe.id == null) mutation.set("workbench", draftKey(recipe.id), null)
  return { path: saved.name, lines: [`+ Defaults for ${saved.name}`] }
}

