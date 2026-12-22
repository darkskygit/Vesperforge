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
  rejectUnknownKeys(definition, NESTED_FIELDS[definition.slot_id ? "slot mount" : "inline slot"], definition.slot_id ? "slot mount" : "inline slot")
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
function normalizeItem(mutation, slotId, current, input, fallbackId = null) {
  rejectUnknownKeys(input, SAVE_FIELDS.item, "item")
  const label = text(input.label ?? current?.label ?? fallbackId, "Item name")
  const id = current?.id ?? idOf(input.id ?? fallbackId ?? slug(label))
  const item = { ...normalizedPayload(current ?? {}, input), id, label }
  normalizeItemFragments(item, input)
  if (owns(input, "slots")) {
    if (!Array.isArray(input.slots)) fail("Child slots must be a list")
    const build = definition => inlineMount(mutation, definition, { slot_id: slotId, item_id: id }, current?.slots)
    item.slots = current ? mergeMounts(current.slots, input.slots, build) : input.slots.map(build)
  }
  return item
}
function writeSlot(mutation, id, input, current, owner = null) {
  const slot = assignFields(current ? { ...current } : {
    schema: 1, id, label: id, shared: owner == null, owner, selection: "single",
    allow_none: true, none_label: "None", model_families: [], default: [], items: [],
    include_slots: [], auto_attach: null, subject_ids: [],
  }, input, ["label", "shared", "selection", "allow_none", "none_label", "model_families", "default", "include_slots", "auto_attach", "subject_ids"])
  if (owns(input, "subject_ids")) slot.subject_ids = normalizeSubjectIds(input.subject_ids)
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
function saveItem(mutation, args) {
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
  const value = normalizeItem(mutation, slot.id, previous, { label: previous?.label ?? name, ...input }, id)
  itemEdit(mutation, slot, value, input.index == null ? index :
    integer(input.index, 0, slot.items.length - Number(Boolean(previous)), "Item position"), previous, index)
  for (const child of previous?.slots ?? []) {
    if (!value.slots?.some(mount => mount.slot_id === child.slot_id)) deletePrivate(mutation, child.slot_id)
  }
  const displayPath = target?.path ?? `${slot.label} / ${value.label}`
  return { path: displayPath, lines: [`${previous ? "~" : "+"} ${displayPath}`] }
}
function saveRecipe(mutation, args, catalog = null) {
  const input = args.recipe ?? {}
  const row = findOrCreate(mutation.data, args.path ?? input.id, "recipes", input.name)
  const current = row.doc?.value
  const recipe = assignFields(current ? { ...current } : {
    schema: 1, id: row.id, name: input.name, model: null, prefix: {}, slots: [], defaults: {},
    suffix_positive: "", params: {}, suppress_slots: [], subject_ids: [],
  }, input, ["name", "model", "suffix_positive", "subject_ids"])
  recipe.name = text(recipe.name, "Recipe name")
  if (owns(input, "model")) recipe.model = resolveModelId(catalog, input.model)
  if (owns(input, "subject_ids")) recipe.subject_ids = normalizeSubjectIds(input.subject_ids)
  if (owns(input, "suppress_slots")) {
    if (!Array.isArray(input.suppress_slots)) fail("suppress_slots must be a list")
    recipe.suppress_slots = [...new Set(input.suppress_slots.map(idOf))]
  }
  if (owns(input, "sequence")) {
    if (input.sequence == null) delete recipe.sequence
    else {
      if (!Array.isArray(input.sequence)) fail("Sequence must be a list")
      recipe.sequence = normalizeSequence(input.sequence, false)
    }
  }
  if (owns(input, "prefix")) rejectUnknownKeys(input.prefix ?? {}, NESTED_FIELDS.prefix, "prefix")
  recipe.prefix = normalizedPayload({}, owns(input, "prefix") ? mergeObject(current?.prefix, input.prefix) : recipe.prefix ?? {})
  if (owns(input, "params")) {
    recipe.params = current ? mergeObject(current.params, input.params) : mergeObject({}, input.params)
  }
  if (owns(input, "defaults")) {
    recipe.defaults = current ? mergeObject(current.defaults, input.defaults) : mergeObject({}, input.defaults)
  }
  if (owns(input, "slots")) {
    if (!Array.isArray(input.slots)) fail("Slots must be a list")
    rejectUnknownEntries(input.slots, "slot mount")
    recipe.slots = current
      ? mergeMounts(current.slots, input.slots, definition => {
        const key = mountId(definition)
        const existing = current.slots.find(mount => mountId(mount) === key)
        return mountFrom({ ...existing, ...definition })
      })
      : input.slots.map(mountFrom)
  } else {
    recipe.slots = recipe.slots.map(mountFrom)
  }
  reconcileSequence(input, recipe, "Recipes", { prefix: {}, slots: [], suffix_positive: "" })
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
  if (collection === "blocks") {
    list(value.adapters)
    list(value.loras)
    for (const node of value.sequence ?? []) if (node.kind === "inline") list(node.adapters ?? node.loras)
  }
  if (collection === "recipes") {
    list(value.prefix?.loras)
    for (const node of value.sequence ?? []) if (node.kind === "inline") list(node.adapters ?? node.loras)
  }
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
  const { path: basePath, model: pathModel } = splitAdapterPath(catalog, args.path ?? input.id)
  const targetModel = owns(input, "model") ? (input.model?.trim() || null) : pathModel
  const row = findOrCreateAdapter(mutation.data, basePath, input, targetModel)
  const current = row.doc?.value
  const rawFile = input.file ?? current?.file ?? ""
  const file = rawFile ? fileName(rawFile) : ""
  if (current && current.file && file !== current.file) fail("Use Relink to change the adapter file")
  const effectiveModel = owns(input, "model") ? targetModel : (current?.model ?? targetModel ?? null)
  const disk = file ? (findCatalogLora(catalog, file, effectiveModel) ?? (!effectiveModel ? catalog.loras.find(item => (item.name ?? item.file) === file) : null)) : null
  const initial = file ? profileOf(file, null, disk).entry : profileOf("", null, null).entry
  const adapter = assignFields(current ? { ...current } : {
    ...initial, file, label: input.label ?? (file || row.id), model: effectiveModel, schema: 1, id: row.id, last_seen_sha256: disk?.sha256 ?? null,
  }, input, ["label", "default_scale"])
  applyAdapterMeta(adapter, input)
  if (owns(input, "prompt_sets")) {
    if (!Array.isArray(input.prompt_sets)) fail("Word groups must be lists")
    rejectUnknownEntries(input.prompt_sets, "word group")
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
    if (Object.values(mutation.data.adapters).some(doc => doc.value.id !== row.id && doc.value.file === to && (doc.value.model ?? null) === (adapter.model ?? null))) {
      fail("The replacement already has an adapter profile")
    }
    const places = relinkAdapterBindings(mutation, adapter, file, to)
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
    if ((recipe.slots ?? []).some(mount => mount.slot_id === slotId)
      || (recipe.sequence ?? []).some(node => node.kind === "slot" && node.slot_id === slotId)) references.push(recipe.name)
  }
  for (const { value: block } of Object.values(data.blocks ?? {})) {
    if ((block.slots ?? []).some(mount => mount.slot_id === slotId)
      || (block.sequence ?? []).some(node => node.kind === "slot" && node.slot_id === slotId)
      || (block.layout?.regions ?? []).some(region => region.bind === `slot:${slotId}`)) references.push(block.name)
  }
  for (const { value: slot } of Object.values(data.slots)) {
    if ((slot.include_slots ?? []).includes(slotId)) references.push(slot.label)
    for (const item of slot.items) {
      if (item.slots?.some(mount => mount.slot_id === slotId)) references.push(`${slot.label} / ${item.label}`)
    }
  }
  return references
}
function prunePicks(map, itemId, slotId, data, recipe, lines) {
  const next = dict(map)
  const known = new Map(itemPaths(data, recipe).filter(row => row.type === "slot").map(row => [row.key, row]))
  const removed = new Set([itemId, `${slotId}:${itemId}`])
  for (const [path, ids] of Object.entries(map ?? {})) {
    const mount = known.get(path)
    if (!mount) {
      if (path.startsWith("@")) continue
      delete next[path]
      continue
    }
    const matches = mount.id === slotId || (mount.doc.value.include_slots ?? []).includes(slotId)
    if (matches && ids.some(id => removed.has(id))) {
      const filtered = ids.filter(id => !removed.has(id))
      const allowNone = mount.mount.allow_none ?? mount.doc.value.allow_none
      next[path] = filtered.length || allowNone ? filtered : defaultsFor(recipe, mount.doc.value, mount.mount, path)
      if (next[path].some(id => removed.has(id))) next[path] = mount.doc.value.default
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
    const next = defaults.filter(id => id !== itemId && id !== `${slot.id}:${itemId}`)
    return next.length || (allowNone && !pinned) || !remaining.length ? next : [remaining[0].id]
  }
  const newDefault = pickReplacement(slot.default, slot.allow_none)
  itemEdit(mutation, slot, null, 0, target.item, slot.items.indexOf(target.item), newDefault)

  function resetMount(mount, parent) {
    const slotDoc = data.slots[mount.slot_id]?.value
    const matches = mount.slot_id === slot.id || (slotDoc?.include_slots ?? []).includes(slot.id)
    if (!matches || !mount.default?.some(id => id === itemId || id === `${slot.id}:${itemId}`)) return mount
    const allowNone = mount.allow_none ?? slotDoc?.allow_none ?? slot.allow_none
    const next = pickReplacement(mount.default, allowNone, mount.pinned)
    lines.push(`- ${parent} / ${mount.label ?? slotDoc?.label ?? slot.label} default ${itemId}${next.length ? "" : " → None"}`)
    return { ...mount, default: next }
  }
  const resetMounts = (mounts, parent) => mounts?.map(mount => resetMount(mount, parent))
  const resetSeq = (seq, parent) => seq?.map(node => node.kind === "slot" ? resetMount(node, parent) : node)
  for (const [id, { value }] of Object.entries(data.slots)) {
    const items = value.items.map(item => ({ ...item, slots: resetMounts(item.slots, `${value.label} / ${item.label}`) }))
      .map(item => item.slots === undefined ? Object.fromEntries(Object.entries(item).filter(([key]) => key !== "slots")) : item)
    if (!same(items, value.items)) mutation.set("slots", id, { ...value, items })
  }
  for (const [id, { value }] of Object.entries(data.blocks ?? {})) {
    const block = { ...value, slots: resetMounts(value.slots, value.name) }
    if (Array.isArray(value.sequence)) block.sequence = resetSeq(value.sequence, value.name)
    block.defaults = pruneBlockPicks(value.defaults, itemId, slot.id, data, block, "", lines)
    if (!same(block, value)) mutation.set("blocks", id, block)
  }
  for (const [id, { value }] of Object.entries(data.recipes)) {
    const recipe = { ...value, slots: resetMounts(value.slots, value.name) }
    if (Array.isArray(value.sequence)) recipe.sequence = resetSeq(value.sequence, value.name)
    recipe.defaults = prunePicks(value.defaults, itemId, slot.id, data, recipe, lines)
    mutation.set("recipes", id, recipe)
  }
  pruneStageAfterItemDelete(mutation, itemId, slot.id)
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
  for (const collection of ["slots", "recipes", "blocks", "workbench"]) {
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
    if (!["recipe", "slot", "item", "adapter", "block", "subject"].includes(args.target)) fail("Choose a recipe, part, slot, item, adapter, subject, word group or mount")
    const target = assetPath(data, args.path, args.target, activeRecipe(data))
    lines.push(`- ${target.path}`)
    switch (args.target) {
      case "subject": deleteSubject(mutation, target, lines); break
      case "block": deleteBlock(mutation, target, lines); break
      case "adapter": deleteAdapter(mutation, target, lines); break
      case "item": deleteItem(mutation, target, lines); break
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
        if (data.workbench.stage?.value?.active_recipe_id === target.id) {
          mutation.set("workbench", "stage", { ...data.workbench.stage.value, active_recipe_id: null })
        }
        break
    }
  }
  checkGraph(data)
  return { path: lines[0]?.replace(/^[-+] /, "") ?? args.path, lines, ...(args.target === "subject" ? { chunked: true } : {}) }
}

function pruneRemovedMountPaths(mutation, lines) {
  const data = mutation.data
  const previous = { ...data, slots: dict(data.slots), blocks: dict(data.blocks ?? {}) }
  for (const edit of mutation.edits.values()) {
    if (edit.collection !== "slots" && edit.collection !== "blocks") continue
    if (edit.before) previous[edit.collection][edit.key] = edit.before
    else delete previous[edit.collection][edit.key]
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
    const stage = data.workbench.stage?.value
    if (stage && stage.active_recipe_id === id) {
      const picks = Object.fromEntries(Object.entries(stage.picks ?? {}).filter(present))
      if (!same(picks, stage.picks)) mutation.set("workbench", "stage", { ...stage, picks })
    }
  }
}

function saveDraft(mutation, recipe, draft, args) {
  const params = { ...recipe.params, ...draft.param_overrides }
  const model = params.model ?? recipe.model
  delete params.model
  if (params.size_mode === "custom") params.size_mode = "pixels"
  const embeddedBlocks = recipeEmbeddedBlockIds(mutation.data, recipe)
  const isStageOnly = path => isOverlayPath(draft, path, embeddedBlocks) || /\/region:/.test(path)
  const recipePicks = Object.fromEntries(Object.entries(draft.picks ?? {}).filter(([path]) => !isStageOnly(path)))
  const overlayPicks = Object.fromEntries(Object.entries(draft.picks ?? {}).filter(([path]) => isStageOnly(path)))
  const defaults = { ...recipe.defaults, ...recipePicks }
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
  const patch = {
    name, model, defaults, params, suppress_slots: recipe.suppress_slots ?? [], subject_ids: recipe.subject_ids ?? [],
    ...(Array.isArray(recipe.sequence) ? { sequence: recipe.sequence }
      : { prefix: recipe.prefix, slots: recipe.slots, suffix_positive: recipe.suffix_positive }),
  }
  saveRecipe(mutation, { path: targetId, recipe: patch })
  const saved = mutation.data.recipes[targetId].value
  // Keep the edited picks of embedded parts so they return when a part is added on top of another recipe.
  const overlayMemory = { ...draft.overlay_memory }
  for (const id of embeddedBlocks) {
    const edited = Object.entries(recipePicks).filter(([path]) => path.startsWith(`@${id}/`))
    if (edited.length) overlayMemory[id] = { ...overlayMemory[id], ...clone(Object.fromEntries(edited)) }
  }
  const nextStage = {
    ...stageFor(mutation.data), ...draft, active_recipe_id: saved.id, overlay_memory: overlayMemory,
    picks: overlayPicks, switch_notes: {}, param_overrides: {}, orphaned_picks: [],
    frozen_word_overrides: {}, changed_picks: {}, locked_from_image: null, source_blob: null,
  }
  writeStage(mutation, nextStage)
  if (saved.id !== recipe.id && recipe.id == null) mutation.set("workbench", draftKey(recipe.id), null)
  return { path: saved.name, lines: [`+ Defaults for ${saved.name}`] }
}

