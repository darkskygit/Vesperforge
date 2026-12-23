const STUDIO_INDEX_PAGE_BYTES = 128 * 1024
const STUDIO_INDEX = {
  epoch: "", assetRev: 0, built: false, collections: {}, entries: {}, tokens: new Map(), bySubject: new Map(), queryMemo: null,
}

function newIndexEpoch() { return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}` }
function studioIndexRev() {
  if (!STUDIO_INDEX.epoch) STUDIO_INDEX.epoch = newIndexEpoch()
  return `${STUDIO_INDEX.epoch}:${STUDIO_INDEX.assetRev}`
}
function invalidateStudioIndex() {
  STUDIO_INDEX.epoch = newIndexEpoch()
  STUDIO_INDEX.built = false
  STUDIO_INDEX.collections = {}
  STUDIO_INDEX.entries = {}
  STUDIO_INDEX.tokens.clear()
  STUDIO_INDEX.bySubject.clear()
  STUDIO_INDEX.queryMemo = null
}

const INDEX_TOKEN_CHARS = 64
// A word keeps the hyphens, dots and underscores inside it. Only its start is stored, so text without spaces stays small.
function indexTokenize(parts) {
  const out = new Set()
  for (const part of parts) {
    if (typeof part !== "string") continue
    for (const word of part.toLowerCase().match(/[\p{L}\p{M}\p{N}]+(?:[-._]+[\p{L}\p{M}\p{N}]+)*/gu) ?? []) out.add(word.slice(0, INDEX_TOKEN_CHARS))
  }
  return [...out]
}
function queryText(args) { return String(args.query ?? args.q ?? "").trim().toLowerCase() }
// One test for each word of a query. Every search finds what passes all of them, in any order.
// A single letter or digit is part of almost every text, so it must start a word.
function queryWords(q) {
  const words = indexTokenize([q])
  return (words.length ? words : q.split(/\s+/).filter(Boolean)).map(word => {
    const start = /^[a-z0-9]$/.test(word) ? new RegExp(`(^|[^\\p{L}\\p{M}\\p{N}])${word}`, "u") : null
    return text => start ? start.test(text) : text.includes(word)
  })
}

// Copies a document value without its prompt words. The index keeps this copy, and a reader of the words gets the document.
function withoutWords(value) {
  if (Array.isArray(value)) return value.map(withoutWords)
  if (!value || typeof value !== "object") return value
  const next = {}
  for (const key of Object.keys(value)) {
    if (typeof value[key] !== "string" || !/(^|_)(positive|negative|background)$/.test(key)) next[key] = withoutWords(value[key])
  }
  return next
}

function indexEntryOf(collection, id, doc) {
  const v = doc.value
  const name = collection === "subjects" ? subjectDisplay(v) : (v.name ?? v.label ?? v.file ?? id)
  const kind = collection === "blocks" ? blockKind(v) : null
  const preview = collection === "blocks" ? clipText(v.positive ?? "", 120)
    : collection === "slots" ? clipText((v.items ?? []).slice(0, 4).map(i => i.label).join(", "), 120)
    : collection === "adapters" ? (v.file ?? "")
    : collection === "subjects" ? (v.series ?? "") : (v.model ?? "")
  const fields = [id, name, v.file, v.series, v.model, ...(v.aliases ?? []), v.positive, preview, ...(v.prompt_sets ?? []).map(set => set.positive)]
  return {
    id, key: `${collection}:${id}`, collection, name, name_lower: String(name).toLowerCase(), kind, model: v.model ?? null,
    subject_ids: v.subject_ids ?? [], preview,
    tokens: indexTokenize(fields), has_words: adapterHasTriggerWords(v),
  }
}

function indexInsert(entry) {
  (STUDIO_INDEX.entries[entry.collection] ??= dict())[entry.id] = entry
  for (const tok of entry.tokens) {
    let set = STUDIO_INDEX.tokens.get(tok)
    if (!set) STUDIO_INDEX.tokens.set(tok, set = new Set())
    set.add(entry.key)
  }
  for (const sid of entry.subject_ids) {
    let set = STUDIO_INDEX.bySubject.get(sid)
    if (!set) STUDIO_INDEX.bySubject.set(sid, set = new Set())
    set.add(entry.key)
  }
}

function indexRemove(collection, id) {
  const prev = STUDIO_INDEX.entries[collection]?.[id]
  if (!prev) return
  for (const [map, keys] of [[STUDIO_INDEX.tokens, prev.tokens], [STUDIO_INDEX.bySubject, prev.subject_ids]]) {
    for (const k of keys) {
      const set = map.get(k)
      if (set) { set.delete(prev.key); if (!set.size) map.delete(k) }
    }
  }
  delete STUDIO_INDEX.entries[collection][id]
}

function adapterUseKey(value) {
  const files = []
  if (value) eachBinding(value, "workbench", file => files.push(file))
  return files.sort().join("\n")
}

// Stores or removes one document. A workbench edit expires cursors only when it changes which adapters are in use.
function indexDoc(collection, id, doc) {
  const docs = STUDIO_INDEX.collections[collection] ??= dict()
  const before = docs[id]?.value
  indexRemove(collection, id)
  if (doc?.value == null) delete docs[id]
  else {
    docs[id] = { rev: doc.rev, value: withoutWords(doc.value) }
    if (collection !== "workbench") indexInsert(indexEntryOf(collection, id, doc))
  }
  if (collection === "adapters") adapterIndexMemo.delete(docs)
  if (collection === "workbench" && adapterUseKey(before) === adapterUseKey(docs[id]?.value)) return
  STUDIO_INDEX.assetRev++
  STUDIO_INDEX.queryMemo = null
}

function* readCollection(collection, visit) {
  for (let afterKey = null; ;) {
    const page = yield documentRpc("list", {
      collection, max_bytes: STUDIO_INDEX_PAGE_BYTES, ...(afterKey == null ? {} : { after_key: afterKey }),
    })
    const isPaged = Array.isArray(page?.items)
    for (const [id, doc] of isPaged ? page.items.map(row => [row.key, { rev: row.rev, value: row.value }]) : Object.entries(page ?? {})) {
      if (doc?.value != null) visit(id, doc)
    }
    if (!isPaged || !page.next_key) return
    afterKey = page.next_key
  }
}

function* ensureStudioIndex(refresh = false) {
  if (!refresh && STUDIO_INDEX.built) return STUDIO_INDEX.collections
  invalidateStudioIndex()
  for (const collection of COLLECTIONS) {
    STUDIO_INDEX.collections[collection] = dict()
    yield* readCollection(collection, (id, doc) => indexDoc(collection, id, doc))
  }
  STUDIO_INDEX.built = true
  return STUDIO_INDEX.collections
}

// Every full read of a collection brings in what another writer saved since the index read it.
function syncIndex(collection, docs) {
  if (!STUDIO_INDEX.built) return
  const held = STUDIO_INDEX.collections[collection]
  for (const id of Object.keys(held)) if (!docs[id]) indexDoc(collection, id, null)
  for (const [id, doc] of Object.entries(docs)) if (held[id]?.rev !== doc.rev) indexDoc(collection, id, doc)
}

function* assets(collections = COLLECTIONS) {
  const result = {}
  for (const collection of collections) {
    const docs = result[collection] = dict()
    yield* readCollection(collection, (id, doc) => { docs[id] = doc })
    syncIndex(collection, docs)
  }
  return result
}

function* readIndexed(collection, id) {
  const doc = yield documentRpc("get", { collection, key: id })
  if (doc?.rev !== STUDIO_INDEX.collections[collection]?.[id]?.rev) indexDoc(collection, id, doc)
  if (doc?.value == null) fail(`'${id}' was deleted`)
  return doc
}

function updateIndexFromMutation(mutation, batchResult) {
  if (!STUDIO_INDEX.built) return
  let idx = 0
  for (const edit of mutation.edits.values()) {
    const rev = batchResult?.[idx++]?.rev ?? ((edit.before?.rev ?? 0) + 1)
    indexDoc(edit.collection, edit.key, { rev, value: edit.value })
  }
}

function indexedIds(col, hit) {
  const prefix = `${col}:`
  const matched = new Set()
  for (const [tok, keys] of STUDIO_INDEX.tokens.entries()) {
    if (!hit(tok)) continue
    for (const k of keys) {
      const linked = k.startsWith(prefix) ? [k] : k.startsWith("subjects:") ? STUDIO_INDEX.bySubject.get(k.slice(9)) ?? [] : []
      for (const key of linked) if (key.startsWith(prefix)) matched.add(key.slice(prefix.length))
    }
  }
  return matched
}
// Tells whether an indexed document, or else the fields of its row, hold every word of the query.
function wordMatcher(data, col, q) {
  const words = queryWords(q).map(hit => ({ hit, ids: indexedIds(col, hit) }))
  return (id, fields, subjectIds = []) => {
    let text
    return words.every(({ hit, ids }) => ids.has(id) || hit(text ??= [...fields,
      ...subjectIds.map(sid => data.subjects?.[sid]?.value).filter(Boolean).flatMap(s => [s.name, s.series, ...(s.aliases ?? [])]),
    ].filter(Boolean).join("\n").toLowerCase()))
  }
}

function decodeQueryCursor(raw, expectedRev, expectedCondHash) {
  let p
  try { p = typeof raw === "string" ? JSON.parse(raw) : raw } catch { fail("Invalid query cursor") }
  if (!p || p.r !== expectedRev || p.c !== expectedCondHash || !Array.isArray(p.a) || p.a.length !== 3) {
    fail("Query cursor expired or does not match current filter")
  }
  const [rank, key0, id] = p.a
  return { rank, key0, id }
}

function compareRows(a, b, desc) {
  if (a.rank !== b.rank) return byText(a.rank, b.rank)
  if (a.key0 === b.key0) return byText(String(a.id), String(b.id))
  const cmp = typeof a.key0 === "number" && typeof b.key0 === "number" ? a.key0 - b.key0 : byText(String(a.key0), String(b.key0))
  return desc ? -cmp : cmp
}

// The heading of each group in the rows. Subjects sort by name before the fixed groups, which keep their own order.
// A subject shows its id only when another heading reads the same.
function queryGroups(data, rows, bySubject) {
  const groups = new Map()
  const subjects = bySubject ? Object.values(data.subjects ?? {}).map(doc => doc.value).sort((a, b) => byText(a.id, b.id)) : []
  const names = new Map([["Shared", 1]])
  for (const subject of subjects) names.set(subjectDisplay(subject), (names.get(subjectDisplay(subject)) ?? 0) + 1)
  const used = new Set(["Shared"])
  for (const subject of subjects) {
    let id = subjectDisplay(subject)
    if (names.get(id) > 1) id += ` (${subject.id})`
    while (used.has(id)) id += ` (${subject.id})`
    used.add(id)
    groups.set(subject.id, { id, label: id, group_id: subject.id, rank: `0${id.toLowerCase()}\n${subject.id}`, count: 0 })
  }
  for (const { group_id } of rows) {
    if (!groups.has(group_id)) {
      const at = [...BLOCK_KINDS, "on_disk", "missing", "exclusive", "shared"].indexOf(group_id)
      const label = group_id.replace(/^-/, "").replace(/_/g, " ")
      const id = label[0].toUpperCase() + label.slice(1)
      groups.set(group_id, { id, label: id, group_id, rank: `1${at < 0 ? group_id : at}`, count: 0 })
    }
    groups.get(group_id).count++
  }
  return groups
}

function countAssetUses(data, col, id) {
  if (col === "slots") return mountedIn(data, id).length
  if (col !== "blocks") return 0
  const count = (collection, hit) => Object.values(data[collection] ?? {}).filter(({ value }) => hit(value)).length
  return count("recipes", recipe => recipeSequence(recipe).some(node => node.kind === "block" && node.block_id === id))
    + count("blocks", block => block.id !== id && blockSequence(block).some(node => node.kind === "block" && node.block_id === id))
    + count("slots", slot => (slot.items ?? []).some(item => (item.blocks ?? []).includes(id)))
}

function queryCategory(args) {
  if (args.category === "blocks") return "parts"
  return args.category ?? ({ slot: "slot_items", look: "slot_items", adapter: "adapters", recipe: "recipes" }[args.scope] ?? "parts")
}

function queryScopeCandidates(data, catalog, args, q, bySubject) {
  const category = queryCategory(args)
  const filter = args.filter && typeof args.filter === "object" ? args.filter : {}
  const modelId = args.model ?? filter.model
  const model = modelId ? (models(catalog).find(m => m.id === modelId) ?? { id: modelId }) : null
  const needUses = args.sort === "uses"
  const col = category === "parts" ? "blocks" : category
  const matches = q ? wordMatcher(data, col, q) : () => true
  // A subject may itself have the id "shared".
  const noSubject = data.subjects?.shared ? "-shared" : "shared"
  const groupOf = (ids, fixed) => bySubject ? ids.find(id => data.subjects?.[id]) ?? noSubject : fixed
  const rows = []
  if (category === "models") return models(catalog).filter(model => matches(null, [model.id, modelLabel(model)]))
    .map(model => ({ id: model.id, label: modelLabel(model), group_id: "models", key0: modelLabel(model).toLowerCase() }))
  if (category === "slot_items") {
    const slot = data.slots?.[args.slot_id]?.value
    if (!slot) fail(`Slot '${args.slot_id}' does not exist`)
    for (const e of effectiveSlotItems(data, slot)) {
      if (!matches(null, [e.candidate_id, e.item.label, e.item.positive])) continue
      rows.push({
        id: e.candidate_id, label: e.item.label, group_id: e.is_included ? "shared" : "exclusive",
        origin_slot_id: e.origin_slot_id, item_id: e.item.id, is_included: e.is_included,
        preview: clipText(e.item.positive ?? "", 120), uses: 0,
        key0: needUses ? 0 : e.item.label.toLowerCase(),
      })
    }
    return rows
  }
  if (category === "adapters") {
    for (const f of adapterFiles(data, catalog)) {
      if (args.scope === "adapter" && !filter.all_models && model && f.model && f.model !== model.id) continue
      if (filter.unregistered && f.registered) continue
      if (filter.file_missing && !f.missing || filter.on_disk && !f.on_disk) continue
      if (filter.unused && f.references > 0) continue
      if (filter.needs_info && f.registered && f.profile_label && STUDIO_INDEX.entries.adapters?.[f.profile_id]?.has_words) continue
      if (filter.subject && !(f.subject_ids ?? []).includes(filter.subject)) continue
      if (!matches(f.profile_id, [f.key, f.label, f.file, f.model, f.trigger_words, ...f.aliases], f.subject_ids)) continue
      rows.push({
        id: f.key, file: f.file, label: f.label, group_id: groupOf(f.subject_ids, f.on_disk ? "on_disk" : "missing"),
        preview: f.groups || f.file, uses: f.references, on_disk: f.on_disk,
        registered: f.registered, missing: f.missing, model: f.model, subject_ids: f.subject_ids ?? [],
        key0: needUses ? f.references : f.label.toLowerCase(),
      })
    }
    return rows
  }
  for (const e of Object.values(STUDIO_INDEX.entries[col] ?? {})) {
    const doc = data[col]?.[e.id]?.value
    if (!doc) continue
    if (col === "blocks") {
      if (args.scope === "add_part" && !isOverlayableKind(e.kind)) continue
      if (args.scope === "fragment" && e.kind !== "fragment") continue
      if (args.kind && e.kind !== args.kind) continue
      if ((args.scope === "add_part" || filter.model) && model && !blockMatchesModel(doc, model)) continue
    }
    if (col === "slots" && !doc.shared && !filter.include_private) continue
    if (filter.subject && !(e.subject_ids ?? []).includes(filter.subject)) continue
    if (filter.needs_info && e.name && e.preview) continue
    if (!matches(e.id, [e.id, e.name, e.preview], e.subject_ids)) continue
    const uses = needUses ? countAssetUses(data, col, e.id) : 0
    rows.push({
      id: e.id, label: e.name, kind: e.kind, group_id: groupOf(e.subject_ids, e.kind ?? col), preview: e.preview,
      subject_ids: e.subject_ids, model: e.model,
      key0: needUses ? uses : e.name_lower, uses,
    })
  }
  return rows
}

function queryCollectionOrPicker(data, catalog, args) {
  const limit = integer(args.limit ?? 50, 1, 200, "Query limit")
  const q = queryText(args)
  const picker = args.op === "picker"
  const bySubject = (args.group_by ?? (picker ? null : args.group)) === "subject"
  const onlyGroup = (picker ? args.group : null) || (args.filter?.group ?? null)
  const sort = args.sort ?? "name"
  const desc = sort === "uses"
  const rev = studioIndexRev()
  const selectedIds = [...new Set([args.selected ?? []].flat().filter(Boolean))]
  const selectedSet = new Set(selectedIds)
  const collapsed = Array.isArray(args.collapsed_groups) ? [...new Set(args.collapsed_groups.map(String))].sort() : null
  const condHash = JSON.stringify([
    args.op, args.category ?? null, args.kind ?? null, args.scope ?? null, args.model ?? null,
    args.slot_id ?? null, q, args.filter ?? null, sort, args.group ?? null, args.group_by ?? null, [...selectedIds].sort(), collapsed,
  ])
  const after = args.cursor ? decodeQueryCursor(args.cursor, rev, condHash) : null
  // Cache sorted rows only for cursor continuation of the same rev and condHash.
  let view = STUDIO_INDEX.queryMemo
  if (!after || view?.rev !== rev || view.condHash !== condHash) {
    let all = queryScopeCandidates(data, catalog, args, q, bySubject)
    const groups = queryGroups(data, all, bySubject)
    // A page names a group by its heading. A caller can also pass the id behind it.
    const groupId = name => [...groups.values()].find(group => group.id === String(name))?.group_id ?? String(name)
    if (onlyGroup != null) all = all.filter(row => row.group_id === groupId(onlyGroup))
    // A list that shows groups keeps the rows of one group together.
    const grouped = picker || args.group != null || args.group_by != null || collapsed != null
    for (const row of all) {
      const group = groups.get(row.group_id)
      row.group = group.id
      row.rank = grouped ? group.rank : ""
    }
    all.sort((a, b) => compareRows(a, b, desc))
    const closed = new Set(collapsed?.map(groupId))
    view = {
      rev, condHash, total: all.length, pinned: all.filter(row => selectedSet.has(row.id)),
      rows: all.filter(row => !closed.has(row.group_id)),
      groups: [...new Set(all.map(row => groups.get(row.group_id)))].map(({ rank: _rank, ...group }) => group),
    }
    STUDIO_INDEX.queryMemo = view
  }
  const { rows, groups, total } = view
  let start = 0
  let end = limit
  if (after) {
    let hi = rows.length
    while (start < hi) {
      const mid = (start + hi) >> 1
      if (compareRows(rows[mid], after, desc) > 0) hi = mid
      else start = mid + 1
    }
    end = start + limit
  } else if (args.anchor_item_key != null && !selectedSet.has(args.anchor_item_key)) {
    const at = rows.findIndex(row => row.id === String(args.anchor_item_key))
    // The page replaces its list with this reply, so the rows before the anchor come along.
    if (at > 0) end = at - at % limit + limit
  }
  const strip = ({ key0: _k, rank: _r, ...item }) => args.path && picker ? { ...item, binding_path: args.path } : item
  const slice = rows.slice(start, end)
  const last = slice[slice.length - 1]
  const hasMore = start + slice.length < rows.length
  return {
    rev, total, groups, group_counts: Object.fromEntries(groups.flatMap(group => [[group.id, group.count], [group.group_id, group.count]])),
    pinned_selected: after ? [] : view.pinned.map(strip), items: slice.filter(row => !selectedSet.has(row.id)).map(strip),
    next_cursor: hasMore ? JSON.stringify({ r: rev, c: condHash, a: [last.rank, last.key0, last.id] }) : null, has_more: hasMore,
  }
}

// The words of one slot and of the slots it includes.
function* withSlotWords(data, id) {
  if (!data.slots[id]) return data
  const slots = dict(data.slots)
  slots[id] = yield* readIndexed("slots", id)
  for (const included of slots[id].value.include_slots ?? []) {
    if (slots[included]) slots[included] = yield* readIndexed("slots", included)
  }
  return { ...data, slots }
}

function queryPreviewLook(data, catalog, args) {
  const recipe = activeRecipe(data)
  const draft = stageFor(data)
  const draftRev = data.workbench?.stage?.rev ?? 0
  const resolvedNow = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
  const slotRow = choose(args.path ?? args.slot_id, resolvedNow.active, "slot")
  const nextDraft = draftWithPicks(data, catalog, recipe, clone(draft), { [slotRow.key]: args.item_id ?? args.value })
  pruneExitedSourceAdapters(data, catalog, recipe, nextDraft)
  const resolvedNext = resolveGeneration(data, catalog, recipe, nextDraft, { allowEmpty: true })
  const nowA = new Map(resolvedNow.adapters.map(a => [a.file, a]))
  const nextA = new Map(resolvedNext.adapters.map(a => [a.file, a]))
  const nowPick = resolvedNow.picks.find(p => p.path === slotRow.key)
  const nextPick = resolvedNext.picks.find(p => p.path === slotRow.key)
  const poseSlot = resolvedNext.active.find(s => s.key.startsWith(`${slotRow.key}=`)
    && (s.slot.id === "pose" || /(?:^|[-_])pose(?:$|[-_])/.test(s.slot.id) || /^(pose|姿势)$/i.test(s.label)))
  const nextWords = resolvedNext.build
    .filter(s => s.path === slotRow.key && s.channel === "positive" && !s.deduped && !s.route?.startsWith("adapter:"))
    .map(s => s.full_text ?? s.text).filter(Boolean)
  return {
    rev: studioIndexRev(), draft_rev: draftRev,
    brings: {
      words: nextWords,
      child_slots: resolvedNext.active.filter(s => s.key.startsWith(`${slotRow.key}=`)).map(s => ({ key: s.key, label: s.label })),
      adapters: [...nextA.values()].filter(a => !nowA.has(a.file) || a.scale !== nowA.get(a.file)?.scale)
        .map(a => ({ file: a.file, label: a.label, scale: a.scale })),
    },
    removes: {
      label: nowPick?.selection_label ?? null,
      adapters: [...nowA.values()].filter(a => !nextA.has(a.file)).map(a => ({ file: a.file, label: a.label })),
    },
    keeps: { overlays: draft.overlays ?? [], run_positive: draft.run_positive ?? "", run_negative: draft.run_negative ?? "" },
    pose: poseSlot ? { has_pose: true, slot_id: poseSlot.slot.id, path: poseSlot.key, label: poseSlot.label } : { has_pose: false },
  }
}

function* queryDetail(data, catalog, args) {
  const target = args.category === "parts" ? "block" : (args.category ?? args.target ?? "block").replace(/s$/, "")
  const rawId = args.id ?? args.path
  const file = target === "adapter" ? adapterFiles(data, catalog).find(f => f.key === rawId || f.profile_id === rawId || f.file === rawId) : null
  let row
  let asset
  if (file && !data.adapters[file.profile_id]) {
    row = { id: file.key }
    asset = file
  } else {
    row = file ? { id: file.profile_id, doc: data.adapters[file.profile_id] } : assetPath(data, rawId, target, activeRecipe(data))
    const { value } = yield* readIndexed(target === "item" ? "slots" : `${target}s`, row.doc.value.id)
    asset = row.item ? value.items.find(item => item.id === row.item.id) : value
  }
  const links = assetLinksProjection(data, catalog, target, row, asset)
  return { rev: studioIndexRev(), target, id: row.id, asset, used_by: [...links.recipes, ...links.parts, ...links.slots, ...links.adapters] }
}

function adapterHasTriggerWords(doc) {
  return Boolean(doc?.prompt_sets?.some(s => (s.positive ?? "").trim()))
}

function queryFillPreview(data, catalog, args) {
  const ids = Array.isArray(args.ids) && args.ids.length ? new Set(args.ids) : null
  const entries = []
  let fillCount = 0
  for (const f of adapterFiles(data, catalog)) {
    if (ids && !ids.has(f.key) && !ids.has(f.profile_id) && !ids.has(f.file)) continue
    const doc = f.profile_id ? data.adapters?.[f.profile_id]?.value : null
    const disk = f.file ? findCatalogLora(catalog, f.file, f.model) : null
    const fields = []
    const check = (field, current, suggested) => {
      const empty = current == null || current === ""
      const willFill = Boolean(empty && suggested != null && suggested !== "")
      if (willFill) fillCount++
      fields.push({ field, current: current ?? null, suggested: suggested ?? null, will_fill: willFill })
    }
    check("label", doc?.label ?? "", f.file ? f.file.replace(/^.*\//, "").replace(/\.[^.]+$/, "") : null)
    check(
      "trigger_words",
      adapterHasTriggerWords(doc) ? doc.prompt_sets.map(s => s.positive).filter(Boolean).join(", ") : "",
      disk?.trigger_words?.join(", ") ?? "",
    )
    check("model", doc?.model ?? "", disk?.model ?? "")
    if (fields.some(x => x.will_fill)) entries.push({ id: f.profile_id ?? f.key, file: f.file, model: f.model ?? null, fields })
  }
  return { rev: studioIndexRev(), entries, fill_count: fillCount }
}

function decodeGalleryCursor(raw, expectedCond) {
  let c
  try { c = typeof raw === "string" ? JSON.parse(raw) : raw } catch { fail("Invalid gallery cursor") }
  const list = c?.list
  const validList = list && typeof list === "object"
    && Number.isSafeInteger(list.before_ms)
    && (Number.isSafeInteger(list.before_node_id) || typeof list.before_task_id === "string")
  if (!c || c.c !== expectedCond || !validList || !Array.isArray(c.seen)) {
    fail("Gallery cursor expired or does not match current filter")
  }
  return c
}

function* queryGallery(data, args) {
  const limit = integer(args.limit ?? 50, 1, 200, "Gallery limit")
  const condHash = JSON.stringify([args.kept ? 1 : 0, args.source ?? null, args.recipe ?? null, args.model ?? null, args.adapter ?? null, queryText(args)])
  const parsed = args.cursor ? decodeGalleryCursor(args.cursor, condHash) : null
  const summary = !(args.recipe || args.model || queryText(args) || args.adapter)
  const items = args.op === "strip" && !args.cursor ? pendingStrip(args.tasks) : []
  const dateGroups = dict()
  let listCursor = parsed ? parsed.list : {}
  let skipRowKey = parsed?.row_key ?? null
  const returned = parsed?.seen ?? []
  let hasMore = false
  let resumeCursor = null
  scan: for (let pageIdx = 0; pageIdx < 16; pageIdx++) {
    const page = yield rpc("receipts.list", {
      with_attachments: true, include_global: true, pinned_only: Boolean(args.kept), limit: 64, summary, ...listCursor,
    })
    const rows = page.receipts ?? []
    const lastPage = !page.next && rows.length < 64
    for (let rIdx = 0; rIdx < rows.length; rIdx++) {
      const row = rows[rIdx]
      const endOfPage = rIdx === rows.length - 1
      const isTask = Boolean(row.task_id)
      const rowKey = isTask ? `task:${row.task_id}` : `node:${row.call_node_id}`
      const afterRowCursor = (endOfPage && page.next) ? page.next
        : (isTask ? { before_ms: row.created_ms, before_node_id: 0, before_task_id: row.task_id } : { before_ms: row.created_ms, before_node_id: row.call_node_id })
      const rowStartList = (rIdx === 0 && listCursor.after_slot != null) ? listCursor
        : (isTask ? { before_ms: row.created_ms, before_node_id: 0, before_task_id: row.task_id, after_slot: "" } : { before_ms: row.created_ms, before_node_id: row.call_node_id + 1 })
      // Images are known by number, so a page resumes at the right one after an earlier image leaves the list.
      const seen = skipRowKey === rowKey ? [...returned] : []
      const isChat = !isTask && Boolean(row.session_uid)
      if ((args.source === "chat" && !isChat) || (args.source === "studio" && isChat)) {
        listCursor = afterRowCursor
        skipRowKey = null
        continue
      }
      for (const raw of row.attachments ?? []) {
        if (!raw.mime?.startsWith("image/")) continue
        const image = hydrateImage(raw)
        const imageKey = image.meta?.ordinal ?? image.blob_hash
        if (seen.includes(imageKey)) continue
        if (args.recipe && image.meta?.provenance?.recipe_id !== args.recipe) continue
        if (args.model && (image.meta?.result?.effective?.model ?? image.meta?.provenance?.frozen_request?.model) !== args.model) continue
        if (!imageMatchesAdapter(image, args.adapter) || !imageMatchesQuery(image, queryText(args), data)) continue
        if (items.length >= limit && (items.length === 0 || items.at(-1)?.pending !== true)) {
          hasMore = true
          resumeCursor = { c: condHash, list: rowStartList, row_key: rowKey, seen }
          break scan
        }
        seen.push(imageKey)
        const ms = row.created_ms ?? 0
        const date = new Date(ms).toISOString().slice(0, 10)
        items.push({
          ...(args.op === "strip" ? {
            id: image.meta?.ordinal != null ? `#${image.meta.ordinal}` : image.blob_hash, hash: image.blob_hash,
            label: image.meta?.provenance?.cell_label ?? `#${image.meta?.ordinal}`, batch: rowKey, starred: Boolean(image.pinned),
            width: image.meta?.result?.effective?.width ?? image.meta?.provenance?.width ?? 1,
            height: image.meta?.result?.effective?.height ?? image.meta?.provenance?.height ?? 1,
          } : {}),
          ordinal: image.meta?.ordinal ?? null, blob_hash: image.blob_hash, pinned: Boolean(image.pinned),
          created_ms: ms, call_node_id: row.call_node_id ?? null, task_id: row.task_id ?? null, date,
          source: isChat ? "chat" : "studio", provenance: imageDisplay(image.meta?.provenance ?? {}),
        })
        dateGroups[date] = (dateGroups[date] ?? 0) + 1
      }
      listCursor = afterRowCursor
      skipRowKey = null
    }
    if (lastPage) break
    if (!rows.length) {
      if (page.next) listCursor = page.next
      else break
    }
    if (pageIdx === 15) {
      hasMore = true
      resumeCursor = { c: condHash, list: listCursor, row_key: null, seen: [] }
    }
  }
  const nextCursor = hasMore && resumeCursor ? JSON.stringify(resumeCursor) : null
  return { rev: studioIndexRev(), total: items.length, date_groups: dateGroups, items, next_cursor: nextCursor, has_more: hasMore }
}

function* queryTool(args) {
  const data = yield* ensureStudioIndex(Boolean(args.refresh))
  let payload
  if (args.op === "gallery" || args.op === "strip") payload = yield* queryGallery(data, args)
  else {
    const catalog = yield* imageCatalog(true)
    if (args.op === "collection" || args.op === "picker") {
      const source = queryCategory(args) === "slot_items" ? yield* withSlotWords(data, args.slot_id) : data
      payload = queryCollectionOrPicker(source, catalog, args)
    } else if (args.op === "preview_look") payload = queryPreviewLook(yield* assets(), catalog, args)
    else if (args.op === "detail") payload = yield* queryDetail(data, catalog, args)
    else if (args.op === "fill_preview") payload = queryFillPreview({ ...data, ...yield* assets(["adapters"]) }, catalog, args)
    else fail(`Unknown query operation '${args.op}'`)
  }
  return { ...payload, content: JSON.stringify(payload) }
}
