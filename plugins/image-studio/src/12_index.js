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

function indexTokenize(parts) {
  const out = new Set()
  for (const part of parts) {
    if (typeof part !== "string" || !part) continue
    for (const tok of part.toLowerCase().split(/[^a-z0-9\u4e00-\u9fff]+/u)) if (tok) out.add(tok)
  }
  return out
}

function indexEntryOf(collection, id, doc) {
  const v = doc.value
  const name = collection === "subjects" ? subjectDisplay(v) : (v.name ?? v.label ?? v.file ?? id)
  const kind = collection === "blocks" ? blockKind(v) : null
  const preview = collection === "blocks" ? clipText(v.positive ?? "", 120)
    : collection === "slots" ? clipText((v.items ?? []).slice(0, 4).map(i => i.label).join(", "), 120)
    : collection === "adapters" ? (v.file ?? "")
    : collection === "subjects" ? (v.series ?? "") : (v.model ?? "")
  const fields = [id, name, v.file, v.series, v.model, ...(v.aliases ?? []), v.positive, preview]
  return {
    id, key: `${collection}:${id}`, collection, name, name_lower: String(name).toLowerCase(), kind, model: v.model ?? null,
    subject_ids: v.subject_ids ?? [], preview,
    search_text: fields.filter(Boolean).join("\n").toLowerCase(),
    tokens: indexTokenize(fields),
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

function* loadCollectionPaged(collection, index = true) {
  const docs = dict()
  for (let afterKey = null; ;) {
    const req = afterKey == null
      ? { collection, max_bytes: STUDIO_INDEX_PAGE_BYTES }
      : { collection, max_bytes: STUDIO_INDEX_PAGE_BYTES, after_key: afterKey }
    const page = yield documentRpc("list", req)
    const isPaged = page && typeof page === "object" && Array.isArray(page.items)
    const pairs = isPaged
      ? page.items.map(r => [r.key, { rev: r.rev, value: r.value }])
      : Object.entries(page ?? {})
    for (const [id, doc] of pairs) {
      if (!doc || doc.value == null) continue
      docs[id] = doc
      if (index && collection !== "workbench") indexInsert(indexEntryOf(collection, id, doc))
    }
    if (!isPaged || !page.next_key) break
    afterKey = page.next_key
  }
  return docs
}

function* ensureStudioIndex(refresh = false) {
  if (!refresh && STUDIO_INDEX.built) return STUDIO_INDEX.collections
  invalidateStudioIndex()
  const cols = {}
  for (const collection of COLLECTIONS) cols[collection] = yield* loadCollectionPaged(collection)
  STUDIO_INDEX.collections = cols
  STUDIO_INDEX.built = true
  STUDIO_INDEX.assetRev++
  return cols
}

function updateIndexFromMutation(mutation, batchResult) {
  let assetTouched = false
  let idx = 0
  for (const edit of mutation.edits.values()) {
    const rev = batchResult?.[idx++]?.rev ?? ((edit.before?.rev ?? 0) + 1)
    if (edit.collection !== "workbench") assetTouched = true
    else if (edit.key === "stage" && !same(edit.before?.value?.adapter_overrides ?? {}, edit.value?.adapter_overrides ?? {})) {
      assetTouched = true
    }
    if (!STUDIO_INDEX.built) continue
    STUDIO_INDEX.collections[edit.collection] ??= dict()
    indexRemove(edit.collection, edit.key)
    if (edit.value == null) {
      delete STUDIO_INDEX.collections[edit.collection][edit.key]
    } else {
      const doc = { rev, value: clone(edit.value) }
      STUDIO_INDEX.collections[edit.collection][edit.key] = doc
      if (edit.collection !== "workbench") indexInsert(indexEntryOf(edit.collection, edit.key, doc))
    }
  }
  if (assetTouched) { STUDIO_INDEX.assetRev++; STUDIO_INDEX.queryMemo = null }
}

function indexedIdsForQuery(col, q) {
  const qTokens = [...indexTokenize([q])]
  if (!qTokens.length) return null
  const prefix = `${col}:`
  let hit = null
  for (const qt of qTokens) {
    const matched = new Set()
    for (const [tok, keys] of STUDIO_INDEX.tokens.entries()) {
      if (!tok.includes(qt)) continue
      for (const k of keys) {
        if (k.startsWith(prefix)) {
          matched.add(k.slice(prefix.length))
        } else if (k.startsWith("subjects:")) {
          const sid = k.slice(9)
          for (const linked of STUDIO_INDEX.bySubject.get(sid) ?? []) {
            if (linked.startsWith(prefix)) matched.add(linked.slice(prefix.length))
          }
        }
      }
    }
    hit = hit == null ? matched : new Set([...hit].filter(id => matched.has(id)))
    if (!hit.size) return hit
  }
  return hit
}

function decodeQueryCursor(raw, expectedRev, expectedCondHash) {
  let p
  try { p = typeof raw === "string" ? JSON.parse(raw) : raw } catch { fail("Invalid query cursor") }
  if (!p || p.r !== expectedRev || p.c !== expectedCondHash || !Array.isArray(p.a) || p.a.length !== 2) {
    fail("Query cursor expired or does not match current filter")
  }
  return p.a
}

function compareKeyId(aKey, aId, bKey, bId, desc = false) {
  if (aKey !== bKey) {
    const cmp = typeof aKey === "number" && typeof bKey === "number"
      ? aKey - bKey
      : byText(String(aKey), String(bKey))
    return desc ? -cmp : cmp
  }
  return byText(String(aId), String(bId))
}

function queryMatchesText(entry, q, data) {
  if (!q || entry.search_text.includes(q)) return true
  return (entry.subject_ids ?? []).some(sid => {
    const s = data.subjects?.[sid]?.value
    return s && [s.name, s.series, ...(s.aliases ?? [])].some(x => x && x.toLowerCase().includes(q))
  })
}

function countAssetUses(data, col, id) {
  if (col === "slots") return mountedIn(data, id).length
  if (col !== "blocks") return 0
  let uses = 0
  for (const { value: r } of Object.values(data.recipes ?? {})) if (recipeSequence(r).some(n => n.kind === "block" && n.block_id === id)) uses++
  for (const { value: b } of Object.values(data.blocks ?? {})) if (b.id !== id && blockSequence(b).some(n => n.kind === "block" && n.block_id === id)) uses++
  for (const { value: s } of Object.values(data.slots ?? {})) if ((s.items ?? []).some(it => (it.blocks ?? []).includes(id))) uses++
  return uses
}

function queryScopeCandidates(data, catalog, args, q) {
  const category = args.category === "blocks"
    ? "parts"
    : (args.category ?? (args.scope === "add_part" ? "parts"
      : args.scope === "slot" || args.scope === "look" ? "slot_items"
      : args.scope === "adapter" ? "adapters"
      : args.scope === "recipe" ? "recipes" : "parts"))
  const filter = args.filter && typeof args.filter === "object" ? args.filter : {}
  const modelId = args.model ?? filter.model
  const model = modelId ? (models(catalog).find(m => m.id === modelId) ?? { id: modelId }) : null
  const needUses = args.sort === "uses"
  const rows = []
  if (category === "slot_items") {
    const slot = data.slots?.[args.slot_id]?.value
    if (!slot) fail(`Slot '${args.slot_id}' does not exist`)
    for (const e of effectiveSlotItems(data, slot)) {
      rows.push({
        id: e.candidate_id, label: e.item.label, group: e.is_included ? "shared" : "exclusive",
        origin_slot_id: e.origin_slot_id, item_id: e.item.id, is_included: e.is_included,
        preview: clipText(e.item.positive ?? "", 120), uses: 0,
        key0: needUses ? 0 : e.item.label.toLowerCase(),
        search_text: `${e.candidate_id}\n${e.item.label}\n${e.item.positive ?? ""}`.toLowerCase(),
      })
    }
    return rows
  }
  if (category === "adapters") {
    for (const f of adapterFiles(data, catalog)) {
      if (args.scope === "adapter" && !filter.all_models && model && f.model && f.model !== model.id) continue
      if (filter.unregistered && f.registered) continue
      if (filter.file_missing && !f.missing) continue
      if (filter.unused && f.references > 0) continue
      if (filter.needs_info && f.registered && f.profile_label && f.groups) continue
      if (filter.subject && !(f.subject_ids ?? []).includes(filter.subject)) continue
      rows.push({
        id: f.key, file: f.file, label: f.label, group: f.on_disk ? "on_disk" : "missing",
        preview: f.groups || f.file, uses: f.references, on_disk: f.on_disk,
        registered: f.registered, missing: f.missing, model: f.model, subject_ids: f.subject_ids ?? [],
        key0: needUses ? f.references : f.label.toLowerCase(),
        search_text: [f.key, f.label, f.file, f.model, f.trigger_words, ...(f.aliases ?? [])]
          .filter(Boolean).join("\n").toLowerCase(),
      })
    }
    return rows
  }
  const col = category === "parts" ? "blocks" : category
  const colEntries = STUDIO_INDEX.entries[col] ?? {}
  const candidateIds = q ? indexedIdsForQuery(col, q) : null
  const entries = candidateIds ? [...candidateIds].map(id => colEntries[id]).filter(Boolean) : Object.values(colEntries)
  for (const e of entries) {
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
    const group = args.group === "subject" ? (e.subject_ids?.[0] ?? "shared") : (col === "blocks" ? e.kind : col)
    const uses = needUses ? countAssetUses(data, col, e.id) : 0
    rows.push({
      id: e.id, label: e.name, kind: e.kind, group, preview: e.preview,
      subject_ids: e.subject_ids, model: e.model, search_text: e.search_text,
      key0: needUses ? uses : e.name_lower, uses,
    })
  }
  return rows
}

function queryCollectionOrPicker(data, catalog, args) {
  const limit = integer(args.limit ?? 50, 1, 200, "Query limit")
  const q = typeof args.query === "string" ? args.query.trim().toLowerCase() : ""
  const sort = args.sort ?? "name"
  const desc = sort === "uses"
  const rev = studioIndexRev()
  const selectedIds = Array.isArray(args.selected) ? [...new Set(args.selected.filter(Boolean))] : []
  const selectedSet = new Set(selectedIds)
  const condHash = JSON.stringify([
    args.op, args.category ?? null, args.kind ?? null, args.scope ?? null, args.model ?? null,
    args.slot_id ?? null, q, args.filter ?? null, sort, args.group ?? null, [...selectedIds].sort(),
  ])
  const afterTuple = args.cursor ? decodeQueryCursor(args.cursor, rev, condHash) : null
  // Cache sorted rows only for cursor continuation of the same rev and condHash.
  const memo = STUDIO_INDEX.queryMemo
  let all, groupCounts
  if (afterTuple !== null && memo && memo.rev === rev && memo.condHash === condHash) {
    all = memo.all
    groupCounts = memo.groupCounts
  } else {
    all = queryScopeCandidates(data, catalog, args, q).filter(row => queryMatchesText(row, q, data))
    groupCounts = dict()
    for (const row of all) groupCounts[row.group] = (groupCounts[row.group] ?? 0) + 1
    all.sort((a, b) => compareKeyId(a.key0, a.id, b.key0, b.id, desc))
    STUDIO_INDEX.queryMemo = { rev, condHash, all, groupCounts }
  }
  const strip = ({ search_text: _s, key0: _k, ...item }) => item
  const pinnedSelected = !args.cursor && selectedIds.length ? all.filter(r => selectedSet.has(r.id)).map(strip) : []
  let startIdx = 0
  if (afterTuple) {
    let lo = 0, hi = all.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      const row = all[mid]
      if (compareKeyId(row.key0, row.id, afterTuple[0], afterTuple[1], desc) > 0) hi = mid
      else lo = mid + 1
    }
    startIdx = lo < all.length ? lo : -1
  }
  const slice = startIdx < 0 ? [] : all.slice(startIdx, startIdx + limit)
  const hasMore = startIdx >= 0 && startIdx + slice.length < all.length
  const nextCursor = hasMore && slice.length
    ? JSON.stringify({ r: rev, c: condHash, a: [slice[slice.length - 1].key0, slice[slice.length - 1].id] })
    : null
  return {
    rev, total: all.length, group_counts: groupCounts, pinned_selected: pinnedSelected,
    items: slice.filter(r => !selectedSet.has(r.id)).map(strip), next_cursor: nextCursor, has_more: hasMore,
  }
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

function queryDetail(data, catalog, args) {
  const target = args.category === "parts" ? "block" : (args.category ?? args.target ?? "block").replace(/s$/, "")
  const rawId = args.id ?? args.path
  if (target === "adapter") {
    const fileRow = adapterFiles(data, catalog).find(f => f.key === rawId || f.profile_id === rawId || f.file === rawId)
    if (fileRow && (!fileRow.profile_id || !data.adapters?.[fileRow.profile_id])) {
      return { rev: studioIndexRev(), target, id: fileRow.key, asset: fileRow, used_by: [] }
    }
    if (fileRow?.profile_id && data.adapters?.[fileRow.profile_id]) {
      const row = { id: fileRow.profile_id, doc: data.adapters[fileRow.profile_id] }
      const asset = row.doc.value
      const links = assetLinksProjection(data, catalog, target, row, asset)
      return { rev: studioIndexRev(), target, id: row.id, asset, used_by: [...links.recipes, ...links.parts, ...links.slots, ...links.adapters] }
    }
  }
  const row = assetPath(data, rawId, target, activeRecipe(data))
  const asset = row.item ?? row.doc.value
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
  if (!c || c.c !== expectedCond || !validList || !Number.isSafeInteger(c.skip) || c.skip < 0) {
    fail("Gallery cursor expired or does not match current filter")
  }
  return c
}

function* queryGallery(data, args) {
  const limit = integer(args.limit ?? 50, 1, 200, "Gallery limit")
  const condHash = JSON.stringify([args.kept ? 1 : 0, args.source ?? null, args.recipe ?? null, args.model ?? null, args.adapter ?? null, args.query ?? ""])
  const parsed = args.cursor ? decodeGalleryCursor(args.cursor, condHash) : null
  const summary = !(args.recipe || args.model || args.query || args.adapter)
  const items = []
  const dateGroups = dict()
  let listCursor = parsed ? parsed.list : {}
  let skipRowKey = parsed?.row_key ?? null
  let skipRemaining = parsed?.skip ?? 0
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
      const baseSkip = (skipRowKey != null && rowKey === skipRowKey) ? skipRemaining : 0
      const isChat = !isTask && Boolean(row.session_uid)
      if ((args.source === "chat" && !isChat) || (args.source === "studio" && isChat)) {
        listCursor = afterRowCursor
        skipRowKey = null
        skipRemaining = 0
        continue
      }
      let seenImages = 0
      for (const raw of row.attachments ?? []) {
        if (!raw.mime?.startsWith("image/")) continue
        seenImages++
        if (seenImages <= baseSkip) continue
        const image = hydrateImage(raw)
        if (args.recipe && image.meta?.provenance?.recipe_id !== args.recipe) continue
        if (args.model && (image.meta?.result?.effective?.model ?? image.meta?.provenance?.frozen_request?.model) !== args.model) continue
        if (!imageMatchesAdapter(image, args.adapter) || !imageMatchesQuery(image, args.query, data)) continue
        if (items.length === limit) {
          hasMore = true
          resumeCursor = { c: condHash, list: rowStartList, row_key: rowKey, skip: seenImages - 1 }
          break scan
        }
        const ms = row.created_ms ?? 0
        const date = new Date(ms).toISOString().slice(0, 10)
        items.push({
          ordinal: image.meta?.ordinal ?? null, blob_hash: image.blob_hash, pinned: Boolean(image.pinned),
          created_ms: ms, call_node_id: row.call_node_id ?? null, task_id: row.task_id ?? null, date,
          source: isChat ? "chat" : "studio", provenance: imageDisplay(image.meta?.provenance ?? {}),
        })
        dateGroups[date] = (dateGroups[date] ?? 0) + 1
      }
      listCursor = afterRowCursor
      skipRowKey = null
      skipRemaining = 0
    }
    if (lastPage) break
    if (!rows.length) {
      if (page.next) listCursor = page.next
      else break
    }
    if (pageIdx === 15) {
      hasMore = true
      resumeCursor = { c: condHash, list: listCursor, row_key: null, skip: 0 }
    }
  }
  const nextCursor = hasMore && resumeCursor ? JSON.stringify(resumeCursor) : null
  return { rev: studioIndexRev(), total: items.length, date_groups: dateGroups, items, next_cursor: nextCursor, has_more: hasMore }
}

function* queryTool(args) {
  const data = yield* ensureStudioIndex(Boolean(args.refresh))
  let payload
  if (args.op === "gallery") payload = yield* queryGallery(data, args)
  else {
    const catalog = yield* imageCatalog(true)
    if (args.op === "collection" || args.op === "picker") payload = queryCollectionOrPicker(data, catalog, args)
    else if (args.op === "preview_look") payload = queryPreviewLook(data, catalog, args)
    else if (args.op === "detail") payload = queryDetail(data, catalog, args)
    else if (args.op === "fill_preview") payload = queryFillPreview(data, catalog, args)
    else fail(`Unknown query operation '${args.op}'`)
  }
  return { ...payload, content: JSON.stringify(payload) }
}
