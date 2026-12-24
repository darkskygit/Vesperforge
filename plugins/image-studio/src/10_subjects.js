function normalizeAliases(value, label = "Aliases") {
  if (value == null) return []
  if (!Array.isArray(value)) fail(`${label} must be a list`)
  const out = []
  const seen = new Set()
  for (const raw of value) {
    if (typeof raw !== "string") fail(`${label} must be text`)
    const item = raw.trim()
    if (!item) continue
    const key = item.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    out.push(item)
  }
  return out
}

function normalizeSubjectIds(value) {
  if (value == null) return []
  if (!Array.isArray(value)) fail("Subjects must be a list")
  return [...new Set(value.map(idOf))]
}

function subjectDisplay(subject) {
  return subject.series ? `${subject.name} · ${subject.series}` : subject.name
}

function saveSubject(mutation, args) {
  const input = args.subject ?? {}
  const data = mutation.data
  let row = null
  if (args.path != null || input.id != null) {
    const raw = args.path ?? input.id
    const candidates = documents(data, "subjects")
    const normalized = normalizedPath(raw)
    const exactMatch = cand => cand.key === raw || normalizedPath(cand.path) === normalized
      || cand.aliases.some(alias => alias && normalizedPath(alias) === normalized)
    const matches = candidates.filter(cand => exactMatch(cand) || normalizedPath(cand.label) === normalized)
    if (matches.length === 1 && !exactMatch(matches[0]) && owns(input, "series")
      && (input.series ?? "").trim().toLowerCase() !== (matches[0].doc.value.series ?? "").toLowerCase()) {
      const id = freshId(slug(input.name ?? raw), id => owns(data.subjects, id))
      row = { id, path: input.name ?? raw, doc: null }
    } else if (matches.length) {
      row = choose(raw, matches, "subject")
    } else if (input.name != null) {
      const id = freshId(/^[a-z0-9][a-z0-9_-]{0,57}$/.test(raw) ? raw : slug(input.name), id => owns(data.subjects, id))
      row = { id, path: input.name, doc: null }
    } else {
      row = choose(raw, candidates, "subject")
    }
  } else {
    const name = text(input.name, "Subject name")
    const hasSeries = owns(input, "series")
    const series = input.series == null ? "" : typeof input.series === "string" ? input.series.trim() : fail("Subject series must be text")
    const all = Object.values(data.subjects ?? {})
    let match = all.find(doc => doc.value.name.toLowerCase() === name.toLowerCase()
      && (doc.value.series ?? "").toLowerCase() === series.toLowerCase())
    if (!match && !hasSeries) {
      const byName = all.filter(doc => doc.value.name.toLowerCase() === name.toLowerCase())
      if (byName.length === 1) match = byName[0]
      else if (byName.length > 1) {
        const opts = byName.map(doc => `'${subjectDisplay(doc.value)}'`).join(" or ")
        fail(`Ambiguous subject '${name}': choose ${opts}`)
      }
    }
    if (match) {
      row = { id: match.value.id, path: subjectDisplay(match.value), doc: match }
    } else {
      const base = slug(name)
      const id = freshId(base, id => owns(data.subjects, id))
      row = { id, path: series ? `${name} · ${series}` : name, doc: null }
    }
  }
  const current = row.doc?.value
  const subject = assignFields(current ? { ...current } : {
    schema: 1, id: row.id, name: input.name, series: "", aliases: [],
  }, input, ["name", "series", "aliases"])
  subject.name = text(subject.name, "Subject name")
  if (subject.series == null) subject.series = ""
  if (typeof subject.series !== "string") fail("Subject series must be text")
  subject.series = subject.series.trim()
  subject.aliases = normalizeAliases(subject.aliases, "Subject aliases")
  mutation.set("subjects", subject.id, subject)
  const display = subjectDisplay(subject)
  return { path: display, lines: [`${current ? "~" : "+"} ${display}`] }
}

function deleteSubject(mutation, target, lines) {
  const data = mutation.data
  const id = target.id
  const unlink = (collection, kind, nameOf) => {
    for (const [docId, doc] of Object.entries(data[collection] ?? {})) {
      const ids = doc.value.subject_ids ?? []
      if (!ids.includes(id)) continue
      mutation.set(collection, docId, { ...doc.value, subject_ids: ids.filter(entry => entry !== id) })
      lines.push(`~ Unlinked ${kind} ${nameOf(doc.value)}`)
    }
  }
  unlink("recipes", "recipe", v => v.name)
  unlink("blocks", "part", v => v.name)
  unlink("slots", "slot", v => v.label)
  unlink("adapters", "adapter", v => v.label ?? v.file ?? v.id)
  mutation.set("subjects", id, null)
}

function checkSubjectGraph(data) {
  const subjects = data.subjects ?? {}
  const seenSubjects = new Set()
  for (const [id, { value: subject }] of Object.entries(subjects)) {
    const name = text(subject.name, `Subject '${id}' name`)
    if (subject.series != null && typeof subject.series !== "string") fail(`Subject '${id}' series must be text`)
    if (subject.aliases != null && (!Array.isArray(subject.aliases) || subject.aliases.some(a => typeof a !== "string"))) {
      fail(`Subject '${id}' aliases must be a list of text`)
    }
    const skey = `${name.toLowerCase()}\0${(subject.series ?? "").trim().toLowerCase()}`
    if (seenSubjects.has(skey)) fail(`Subject '${subjectDisplay(subject)}' already exists`)
    seenSubjects.add(skey)
  }
  const seenAdapters = new Set()
  for (const { value: adapter } of Object.values(data.adapters ?? {})) {
    if (!adapter.file) continue
    const akey = `${adapter.file}\0${adapter.model ?? ""}`
    if (seenAdapters.has(akey)) fail(`Adapter '${adapter.file}'${adapter.model ? ` for '${adapter.model}'` : ""} already has a profile`)
    seenAdapters.add(akey)
  }
  for (const collection of ["recipes", "blocks", "slots", "adapters"]) {
    for (const { value } of Object.values(data[collection] ?? {})) {
      if (value.subject_ids == null) continue
      if (!Array.isArray(value.subject_ids)) fail(`subject_ids in '${value.id}' must be a list`)
      for (const sid of value.subject_ids) {
        if (!owns(subjects, sid)) fail(`Subject '${sid}' does not exist`)
      }
    }
  }
}

function subjectLinksProjection(data, catalog, subjectId) {
  const links = (collection, kind, describe) => Object.values(data[collection] ?? {})
    .map(doc => doc.value).filter(value => (value.subject_ids ?? []).includes(subjectId))
    .map(value => ({ route: `${kind}:${value.id}`, ...describe(value) }))
    .sort((a, b) => byText(a.label, b.label))
  return {
    recipes: links("recipes", "recipe", row => ({ label: row.name, note: row.model ?? "" })),
    parts: links("blocks", "block", row => ({ label: row.name, note: row.layout ? "regions" : "" })),
    slots: links("slots", "slot", row => ({ label: row.label, note: row.shared ? "" : "private" })),
    adapters: links("adapters", "adapter", row => ({
      label: row.label ?? row.file ?? row.id,
      note: catalog && row.file && findCatalogLora(catalog, row.file, row.model) ? "" : "Not on disk",
    })),
  }
}

function assetLinksProjection(data, catalog, target, row, asset) {
  if (target === "subject") return subjectLinksProjection(data, catalog, row.id)
  const file = asset?.file || row.id
  const mounts = value => [...(value.slots ?? []), ...(value.sequence ?? []).filter(node => node.kind === "slot")].some(node => node.slot_id === row.id)
  const uses = {
    slot: value => mounts(value) || (value.layout?.regions ?? []).some(region => region.bind === `slot:${row.id}`),
    block: (value, collection) => {
      if (collection === "blocks" && value.id === row.id) return false
      const sequence = collection === "recipes" ? recipeSequence(value) : blockSequence(value)
      return sequence.some(node => node.kind === "block" && node.block_id === row.id)
    },
    adapter: (value, collection) => bindingReferences(value, collection, file) > 0,
  }[target] ?? (() => false)
  const linked = (collection, kind) => Object.values(data[collection] ?? {}).filter(({ value }) => uses(value, collection))
    .map(({ value }) => ({ label: value.name ?? value.label, route: `${kind}:${value.id}`, note: "" }))
  const slots = target === "adapter" ? linked("slots", "slot") : []
  if (target === "slot" || target === "block") for (const { value } of Object.values(data.slots ?? {})) {
    if (target === "slot" && (value.include_slots ?? []).includes(row.id)) slots.push({ label: value.label, route: `slot:${value.id}`, note: "includes" })
    for (const item of value.items ?? []) {
      if (target === "slot" ? mounts({ slots: item.slots }) : (item.blocks ?? []).includes(row.id)) {
        slots.push({ label: `${value.label} / ${item.label}`, route: `item:${value.id}=${item.id}`, note: target === "slot" ? "" : "fragment" })
      }
    }
  }
  return { recipes: linked("recipes", "recipe"), parts: linked("blocks", "block"), slots, adapters: [] }
}

function readSubjects(data, args) {
  const list = args.path ? [assetPath(data, args.path, "subject").doc.value]
    : documents(data, "subjects").map(row => row.doc.value)
  return list.map(subject => {
    const aliases = subject.aliases?.length ? ` · aliases: ${subject.aliases.join(", ")}` : ""
    return `${subjectDisplay(subject)} (${subject.id})${aliases}`
  })
}

function lookupSubjects(data, catalog, args) {
  const raw = typeof args.path === "string" && args.path.trim() ? args.path.trim()
    : (typeof args.query === "string" ? args.query.trim() : "")
  const q = raw.toLowerCase()
  const all = Object.values(data.subjects ?? {}).map(doc => doc.value)
  const hits = q ? all.filter(subject =>
    [subject.id, subject.name, subject.series, ...(subject.aliases ?? [])]
      .some(field => typeof field === "string" && field.toLowerCase().includes(q)))
    : all
  hits.sort((a, b) => byText(subjectDisplay(a), subjectDisplay(b)) || byText(a.id, b.id))
  if (!hits.length) return { content: "No matches" }
  const lines = []
  for (const subject of hits) {
    const aliases = subject.aliases?.length ? ` · aliases: ${subject.aliases.join(", ")}` : ""
    lines.push(`${subjectDisplay(subject)} (${subject.id})${aliases}`)
    const links = subjectLinksProjection(data, catalog, subject.id)
    if (links.recipes.length) lines.push(`  Recipes: ${links.recipes.map(r => r.label).join(", ")}`)
    if (links.parts.length) lines.push(`  Parts: ${links.parts.map(p => p.label).join(", ")}`)
    if (links.slots.length) lines.push(`  Shared slots: ${links.slots.map(s => s.label).join(", ")}`)
    if (links.adapters.length) {
      lines.push(`  Adapters: ${links.adapters.map(a => a.note ? `${a.label} (${a.note})` : a.label).join(", ")}`)
    }
  }
  return { content: lines.join("\n") }
}

const adapterIndexMemo = new WeakMap()
function adapterIndex(data) {
  const adapters = data?.adapters ?? {}
  const memo = adapterIndexMemo.get(adapters)
  if (memo) return memo
  const byFile = new Map()
  const byNorm = new Map()
  const add = (map, key, entry) => {
    const list = map.get(key)
    if (list) { if (!list.includes(entry)) list.push(entry) }
    else map.set(key, [entry])
  }
  for (const doc of Object.values(adapters)) {
    const entry = doc.value
    if (entry.file) add(byFile, entry.file, entry)
    for (const raw of [entry.id, entry.file, entry.label, ...(entry.aliases ?? [])]) {
      if (typeof raw === "string" && raw.trim()) add(byNorm, normalizedPath(raw), entry)
    }
  }
  const index = { byFile, byNorm }
  adapterIndexMemo.set(adapters, index)
  return index
}

function matchingAdapterEntries(data, ref, imgModel = null) {
  if (typeof ref !== "string" || !ref.trim() || !data?.adapters) return []
  if (owns(data.adapters, ref)) return [data.adapters[ref].value]
  const idx = adapterIndex(data)
  const candidates = idx.byFile.get(ref) ?? idx.byNorm.get(normalizedPath(ref)) ?? []
  if (candidates.length <= 1) return candidates
  if (imgModel) {
    const exact = candidates.filter(entry => entry.model === imgModel)
    if (exact.length) return exact
    const generic = candidates.filter(entry => !entry.model)
    if (generic.length) return generic
  }
  return candidates
}

function resolveAdapterEntry(data, ref, model = null) {
  if (typeof ref !== "string" || !ref.trim()) return null
  const adapters = data?.adapters ?? {}
  if (owns(adapters, ref)) return adapters[ref].value
  const all = Object.values(adapters).map(doc => doc.value)
  const byFile = all.filter(entry => entry.file && entry.file === ref)
  if (byFile.length === 1) return byFile[0]
  if (byFile.length > 1) {
    if (model) {
      const exact = byFile.find(entry => entry.model === model)
      if (exact) return exact
      const generic = byFile.filter(entry => !entry.model)
      if (generic.length === 1) return generic[0]
    }
    return byFile.find(entry => !entry.model) ?? byFile[0]
  }
  const needle = normalizedPath(ref)
  const matched = all.filter(entry =>
    [entry.id, entry.file, entry.label, ...(entry.aliases ?? [])]
      .some(alias => typeof alias === "string" && alias.trim() && normalizedPath(alias) === needle))
  if (matched.length === 1) return matched[0]
  if (matched.length > 1) {
    if (model) {
      const exact = matched.filter(entry => entry.model === model)
      if (exact.length === 1) return exact[0]
      const generic = matched.filter(entry => !entry.model)
      if (generic.length === 1) return generic[0]
    }
    const opts = matched.map(entry => `'${entry.label ?? entry.file ?? entry.id}'`).join(" or ")
    fail(`Ambiguous adapter '${ref}': choose ${opts}`)
  }
  return null
}

function findOrCreateAdapter(data, basePath, input, targetModel) {
  const newRow = seed => {
    const id = freshId(slug(seed || "adapter"), cid => owns(data.adapters, cid))
    return { id, path: input.label ?? input.file ?? id, doc: null }
  }
  if (basePath != null) {
    if (owns(data.adapters, basePath)) {
      const doc = data.adapters[basePath]
      if (targetModel && doc.value.model && doc.value.model !== targetModel) {
        return newRow(`${input.file ?? doc.value.file ?? basePath}-${targetModel}`)
      }
      return { id: basePath, path: doc.value.label, doc }
    }
    const normalized = normalizedPath(basePath)
    const matches = documents(data, "adapters").filter(cand => cand.key === basePath
      || normalizedPath(cand.path) === normalized
      || cand.aliases.some(alias => alias && normalizedPath(alias) === normalized))
    if (matches.length) {
      if (targetModel) {
        const exact = matches.filter(m => m.doc.value.model === targetModel)
        if (exact.length === 1) return exact[0]
        const generic = matches.filter(m => !m.doc.value.model)
        if (generic.length === 1) return generic[0]
        if (!generic.length) return newRow(`${input.file ?? basePath}-${targetModel}`)
      }
      if (matches.length === 1) return matches[0]
      return choose(basePath, matches, "adapter")
    }
    return newRow(basePath)
  }
  if (input.file) {
    const file = fileName(input.file)
    const existing = Object.values(data.adapters ?? {}).find(doc =>
      doc.value.file === file && (doc.value.model ?? null) === (targetModel ?? null))
    if (existing) return { id: existing.value.id, path: existing.value.label, doc: existing }
  }
  return newRow(targetModel ? `${input.label ?? input.file ?? "adapter"}-${targetModel}` : (input.label ?? input.file ?? "adapter"))
}

function relinkAdapterBindings(mutation, adapter, file, to) {
  const hasSibling = adapter.model != null && Object.values(mutation.data.adapters)
    .some(doc => doc.value.id !== adapter.id && doc.value.file === file)
  const docModelMatches = (collection, key, value) => {
    if (!hasSibling) return true
    if (collection === "recipes") return (value.params?.model ?? value.model ?? null) === adapter.model
    if (collection === "blocks" || collection === "slots") return Array.isArray(value.model_families) && value.model_families.includes(adapter.model)
    if (collection === "workbench") {
      const rid = key === "stage" ? value.active_recipe_id : (key.startsWith("draft-") ? key.slice(6) : null)
      const rec = rid ? mutation.data.recipes?.[rid]?.value : null
      return (value.param_overrides?.model ?? rec?.params?.model ?? rec?.model ?? null) === adapter.model
    }
    return false
  }
  let places = 0
  for (const collection of ["slots", "recipes", "blocks", "workbench"]) {
    for (const [key, doc] of Object.entries(mutation.data[collection])) {
      if (!docModelMatches(collection, key, doc.value)) continue
      const value = clone(doc.value)
      const refs = bindingReferences(value, collection, file, to)
      if (refs) mutation.set(collection, key, value)
      places += refs
    }
  }
  return places
}

function resolveAdapterKey(data, raw, model = null) {
  const entry = resolveAdapterEntry(data, raw, model)
  if (entry) return { entry, file: entry.file || entry.id }
  return { entry: null, file: fileName(raw) }
}

function adaptersSummary(adapters, modified) {
  let on = 0
  let wordsOnly = 0
  let missing = 0
  for (const row of adapters ?? []) {
    const weightsOn = row.weights ?? Boolean(row.enabled && row.scale !== 0)
    if (weightsOn && row.missing) missing++
    else if (weightsOn) on++
    else if ((row.active_sets?.length ?? 0) > 0) wordsOnly++
  }
  return [
    missing ? `${missing} missing` : null,
    on ? `${on} on` : null,
    wordsOnly ? `${wordsOnly} words only` : null,
  ].filter(Boolean).map(text => ({ text, modified }))
}

function applyAdapterMeta(adapter, input) {
  if (owns(input, "recommended_scale")) {
    if (input.recommended_scale != null && !Number.isFinite(input.recommended_scale)) fail("Recommended scale must be a number")
    adapter.recommended_scale = input.recommended_scale ?? null
  }
  if (owns(input, "aliases")) adapter.aliases = normalizeAliases(input.aliases, "Adapter aliases")
  if (owns(input, "subject_ids")) adapter.subject_ids = normalizeSubjectIds(input.subject_ids)
  if (owns(input, "model")) {
    if (input.model != null && typeof input.model !== "string") fail("Adapter model must be text")
    adapter.model = input.model?.trim() || null
  }
  adapter.aliases ??= []
  adapter.subject_ids ??= []
  if (!owns(adapter, "recommended_scale")) adapter.recommended_scale = null
}

function imageSubjectTokens(image, data, idsOnly = false) {
  const meta = image.meta ?? image
  const prov = meta?.provenance ?? {}
  const tokens = []
  const subjectIds = new Set(prov.subject_ids ?? [])
  for (const overlay of prov.overlays ?? []) {
    if (typeof overlay === "string") {
      tokens.push(overlay)
      for (const sid of data?.blocks?.[overlay]?.value?.subject_ids ?? []) subjectIds.add(sid)
    } else if (overlay) {
      if (overlay.name) tokens.push(overlay.name)
      for (const sid of data?.blocks?.[overlay.id]?.value?.subject_ids ?? []) subjectIds.add(sid)
    }
  }
  if (data) {
    if (prov.recipe_id) {
      for (const sid of data.recipes?.[prov.recipe_id]?.value?.subject_ids ?? []) subjectIds.add(sid)
    }
    for (const pick of prov.picks ?? []) {
      for (const sid of data.slots?.[pick.slot_id]?.value?.subject_ids ?? []) subjectIds.add(sid)
    }
    const imgModel = meta?.result?.effective?.model ?? prov?.frozen_request?.model ?? null
    for (const item of imageAdapters(image)) {
      let entries = matchingAdapterEntries(data, item.file, imgModel)
      if (!entries.length && item.name && item.name !== item.file) entries = matchingAdapterEntries(data, item.name, imgModel)
      for (const entry of entries) {
        for (const sid of entry.subject_ids ?? []) subjectIds.add(sid)
      }
    }
    if (idsOnly) return subjectIds
    for (const sid of subjectIds) {
      const subject = data.subjects?.[sid]?.value
      if (!subject) continue
      tokens.push(subject.name)
      if (subject.series) tokens.push(subject.series)
      for (const alias of subject.aliases ?? []) tokens.push(alias)
    }
  }
  return idsOnly ? subjectIds : tokens
}

function draftProfile(data, catalog, recipe, resolved) {
  const profile = recipe.draft
  const model = profile.model_id ?? resolved.request.model
  if (!models(catalog).some(row => row.id === model)) fail(`Draft needs model '${model}', which is offline`)
  const steps = integer(profile.steps, 1, 250, "Draft steps")
  const file = profile.adapter_id == null ? null : resolveAdapterKey(data, profile.adapter_id, model).file
  if (file && !findCatalogLora(catalog, file, model)) fail(`Draft needs '${file}' adapter, which is not on disk`)
  const scale = profile.adapter_scale ?? 1
  if (!Number.isFinite(scale) || scale <= 0 || scale > 2) fail("Draft adapter strength must be between 0 and 2")
  if (profile.cfg != null && (!Number.isFinite(profile.cfg) || profile.cfg < 0)) fail("Draft CFG must be nonnegative")
  return { model, steps, cfg: profile.cfg, file, scale }
}

// The precision modes a model declares, or null when it takes no precision.
function precisionSpec(model) {
  const spec = model?.image_capabilities?.precision
  return spec?.modes?.length ? spec : null
}
function precisionLabel(name) { return name ? name[0].toUpperCase() + name.slice(1) : null }
function draftMode(model) { return precisionSpec(model)?.modes.find(mode => mode.preview) }

// A model sweep runs at standard settings because each model has its own modes.
function draftTier(recipe, model, draft) {
  if (draft.mode === "compare" && draft.vary?.target === "model") return null
  return recipe.draft || draftMode(model) ? draft.tier ?? "standard" : null
}

// A draft runs the preview mode without upscaling and stores the request that Refine runs.
function draftItem(item, model, drafting, standard) {
  const { request, provenance } = item
  const mode = draftMode(model)
  if (!standard && !(mode && (drafting || request.precision === mode.name))) return item
  const run = { ...request }
  delete run.post_processors
  if (!standard) {
    standard = { ...request }
    if (request.precision === mode.name) delete standard.precision
    run.precision = mode.name
  }
  const derivation = provenance.derivation === "single" ? "draft" : provenance.derivation
  return { ...item, request: run, provenance: { ...provenance, derivation, draft: true, precision: run.precision,
    frozen_request: run, retry_upscale: undefined, standard_request: { ...standard, seed: request.seed } } }
}

// The request of an image at its standard settings.
function standardRequest(image) {
  const request = frozenRequest(image)
  const { draft, standard_request } = image.provenance ?? {}
  return draft && request.operation !== "upscale" ? { ...standard_request, size: request.size } : request
}
function* galleryNeighbors(data, filters, ref) {
  let prev = null
  let cursor = null
  let reached = false
  do {
    const page = yield* queryGallery(data, { ...filters, op: "gallery", cursor, limit: 100 })
    for (const row of page.items) {
      if (reached) return { prev, next: row.ref, filters }
      if (row.ref === ref) reached = true
      else prev = row.ref
    }
    cursor = page.next_cursor
  } while (cursor)
  return reached ? { prev, filters } : null
}
