const EMPTY_PROMPT_MESSAGE = "Enter a prompt or choose a slot with words"

// Selection, request compilation, provenance and transaction preflight use plain values.
const {
  MAX_SLOT_DEPTH, MAX_IMAGES, NONE, COLLECTIONS, EMPTY_RECIPE, fail, clone,
  owns, same, dict, utf8Size, draftKey, draftFor, activeRecipe,
  idOf, slug, freshId, text, choose, documents, recipeByName,
  mountId, selection, defaultsFor, fileName, models, findCatalogLora, profileFor, profileOf, payloadOf,
  splitClauses, issue, integer, seed, count, imageSize, resolveGeneration, assignFields,
  normalizedPath, normalizedPayload, mountFrom, itemPaths, targetPaths, assetPath, findOrCreate, checkGraph,
  checkDocBatch, changeRecords, checkUndoSnapshot, randomSeed, draftWithPicks, adapterOptions, choiceTree,
  SWEEP_PARAMETERS, varyTarget, generationItems, frozenRequest, replayBlockers, settingsFromImage,
} = (() => {
  const MAX_SLOT_DEPTH = 4
  const MAX_IMAGES = 16
  const NONE = ""
  const COLLECTIONS = ["slots", "adapters", "recipes", "workbench"]
  const EMPTY_RECIPE = { id: null, name: "Untitled", slots: [], defaults: {}, params: {} }

  function fail(message) { throw new Error(message) }
  function clone(value) { return JSON.parse(JSON.stringify(value)) }
  function owns(value, key) { return Object.prototype.hasOwnProperty.call(value, key) }
  function same(a, b) {
    if (a === b) return true
    if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b)) return false
    const keys = Object.keys(a)
    return keys.length === Object.keys(b).length && keys.every(key => owns(b, key) && same(a[key], b[key]))
  }
  function dict(value) { return Object.assign(Object.create(null), value) }
  function utf8Size(value) {
    let size = 0
    for (const char of value) {
      const cp = char.codePointAt(0)
      size += cp < 128 ? 1 : cp < 2048 ? 2 : cp < 65536 ? 3 : 4
    }
    return size
  }

  function draftKey(id) { return `draft-${id ?? "-untitled"}` }
  function draftFor(data, id) {
    return {
      schema: 1, recipe_id: id, mode: "single", locked_from_image: null, picks: {},
      frozen_word_overrides: {}, orphaned_picks: [], run_positive: "", run_negative: "",
      param_overrides: {}, adapter_overrides: {}, vary: null,
      ...data.workbench[draftKey(id)]?.value,
    }
  }
  function activeRecipe(data) {
    const id = data.workbench.active?.value?.recipe_id
    return (id == null ? null : data.recipes[id]?.value) ?? EMPTY_RECIPE
  }
  function idOf(value) {
    if (typeof value !== "string" || !/^[a-z0-9][a-z0-9_-]{0,57}$/.test(value)) fail(`Invalid id '${value}'`)
    return value
  }
  function slug(value) {
    if (typeof value !== "string" || !value.trim()) fail("Enter a name")
    return value.normalize("NFKD").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 58) || "item"
  }
  function freshId(base, occupied) {
    if (!occupied(base)) return base
    for (let number = 2; ; number++) {
      const suffix = `-${number}`
      const id = base.slice(0, 58 - suffix.length) + suffix
      if (!occupied(id)) return id
    }
  }
  function text(value, label) {
    if (typeof value !== "string" || !value.trim()) fail(`${label} is required`)
    return value.trim()
  }
  function normalizedPath(path) {
    return text(path, "Path").split("/").map(segment => segment.trim()).join(" / ").toLowerCase()
  }
  function choose(path, candidates, kind) {
    const name = normalizedPath(path)
    const exact = candidates.filter(candidate => candidate.key === path)
    const full = candidates.filter(candidate => normalizedPath(candidate.path) === name)
    const short = candidates.filter(candidate => [candidate.id, candidate.label, ...(candidate.aliases ?? [])]
      .some(alias => alias && normalizedPath(alias) === name))
    const hits = exact.length ? exact : full.length ? full : short
    if (hits.length === 1) return hits[0]
    const options = (hits.length ? hits : candidates).map(candidate => `'${candidate.path}'`)
    fail(`${hits.length ? "Ambiguous" : "Unknown"} ${kind} '${path}'${options.length ? `: choose ${options.join(" or ")}` : ""}`)
  }
  function documents(data, collection) {
    return Object.entries(data[collection]).map(([id, doc]) => {
      const label = doc.value.name ?? doc.value.label ?? id
      return { id, key: id, label, path: label, doc, aliases: [doc.value.file] }
    })
  }
  function recipeByName(data, name) {
    return name == null || name === "-untitled" ? EMPTY_RECIPE : choose(name, documents(data, "recipes"), "recipe").doc.value
  }
  function mountId(mount) { return mount.mount_id ?? mount.slot_id }
  function childPath(path, item, mount) { return `${path}=${item.id}/${mountId(mount)}` }
  function selection(slot, mount, raw, title) {
    const name = typeof raw === "string" ? raw.trim().toLowerCase() : null
    const none = (mount.none_label ?? slot.none_label ?? "None").toLowerCase()
    const noItem = (name === "none" || name === none)
      && !slot.items.some(item => item.id === raw || item.label.toLowerCase() === name)
    const values = raw == null || raw === NONE || noItem ? [] : Array.isArray(raw) ? raw : [raw]
    if (!values.length && !(mount.allow_none ?? slot.allow_none)) {
      if (slot.selection === "multi") fail(`Keep at least one item selected in '${title}'`)
      fail(`'${title}' needs a selection`)
    }
    if (slot.selection === "single" && values.length > 1) fail(`'${title}' takes one selection`)
    const ids = new Set(values.map(value => choose(value, slot.items.map(item => ({
      id: item.id, key: item.id, label: item.label, path: item.label,
    })), "item").id))
    return slot.items.filter(item => ids.has(item.id))
  }
  function defaultsFor(recipe, slot, mount, path) {
    return (!mount.pinned ? recipe.defaults?.[path] : null) ?? mount.default ?? slot.default ?? []
  }
  function fileName(file) {
    file = text(file, "Adapter file").replace(/\\/g, "/")
    if (file.startsWith("/") || file.includes(":") || file.split("/").includes("..")) fail(`Invalid adapter file '${file}'`)
    const normalized = file.split("/").filter(part => part && part !== ".").join("/")
    if (!normalized) fail("Adapter file is required")
    return normalized
  }
  function models(catalog, kind = "image") {
    return catalog.models.filter(model => (model.kind ?? model.type ?? "image") === kind)
  }
  function indexLoras(catalog) {
    const byModelFile = new Map()
    const byFile = new Map()
    for (const item of catalog.loras ?? []) {
      const file = fileName(item.name ?? item.file)
      const key = `${item.model ?? ""}\0${file}`
      if (!byModelFile.has(key)) byModelFile.set(key, item)
      const list = byFile.get(file)
      if (list) list.push(item)
      else byFile.set(file, [item])
    }
    return { byModelFile, byFile }
  }
  function findCatalogLora(catalog, file, model) {
    const { byModelFile, byFile } = indexLoras(catalog)
    if (model) {
      const exact = byModelFile.get(`${model}\0${file}`)
      if (exact) return exact
    }
    const shared = byModelFile.get(`\0${file}`)
    if (shared) return shared
    const entries = byFile.get(file)
    if (!entries?.length) return undefined
    if (!model || !entries[0].model) return entries[0]
    return undefined
  }
  function profileFor(data, catalog, file, model) {
    const entry = Object.values(data.adapters).find(doc => doc.value.file === file)?.value
    const adapter = findCatalogLora(catalog, file, model)
    return profileOf(file, entry, adapter)
  }
  // A file without a profile reads as one with its own name, scale 1 and the file's trigger words.
  function profileOf(file, entry, adapter) {
    if (entry) return { entry, adapter }
    const words = adapter?.trigger_words ?? []
    return {
      adapter,
      entry: {
        file, label: file, default_scale: 1, default_sets: words.length ? ["default"] : [],
        prompt_sets: words.length ? [{ id: "default", label: "File triggers", positive: words.join(", ") }] : [],
      },
    }
  }
  function payloadOf(value) {
    return {
      positive: value.positive ?? "", negative: value.negative ?? "", loras: value.loras ?? [],
    }
  }
  function splitClauses(source) {
    const close = { "(": ")", "[": "]", "{": "}", '"': '"' }
    const stack = []
    const clauses = []
    let start = 0
    let escaped = false
    for (let index = 0; index < source.length; index++) {
      const char = source[index]
      if (escaped) { escaped = false; continue }
      if (char === "\\") { escaped = true; continue }
      const end = stack[stack.length - 1]
      if (end === char) stack.pop()
      else if (end !== '"' && owns(close, char)) stack.push(close[char])
      else if (!stack.length && (char === "," || char === "\n")) {
        const clause = source.slice(start, index).trim()
        if (clause) clauses.push(clause)
        start = index + 1
      }
    }
    const last = source.slice(start).trim()
    if (last) clauses.push(last)
    return clauses
  }
  function clauseKey(text) { return text.replace(/\s+/g, " ").replace(/[A-Z]/g, char => char.toLowerCase()) }
  function issue(message, pointer = "", severity = "warning", action = null) {
    return { severity, pointer, message, action }
  }
  function slotMatchesModel(slot, model) {
    return !slot.model_families?.length || !model || slot.model_families.includes(model.family ?? model.id)
  }
  function integer(value, min, max, label) {
    if (!Number.isSafeInteger(value) || value < min || value > max) fail(`${label} must be an integer from ${min} to ${max}`)
    return value
  }
  function seed(value) { return integer(value, 0, Number.MAX_SAFE_INTEGER, "Seed") }
  function count(value) { return integer(value ?? 1, 1, MAX_IMAGES, "Images") }
  function imageSize(params, model) {
    if (["pixels", "custom"].includes(params.size_mode) || (params.size_mode == null && (params.width != null || params.height != null))) {
      return {
        mode: "exact",
        width: integer(params.width ?? model?.defaults?.width ?? 1024, 1, 0xffffffff, "Width"),
        height: integer(params.height ?? model?.defaults?.height ?? 1024, 1, 0xffffffff, "Height"),
      }
    }
    if (params.aspect != null) {
      const match = /^(\d+):(\d+)$/.exec(params.aspect)
      if (!match) fail("Use an aspect such as 3:4")
      return {
        mode: "aspect_preset", num: integer(Number(match[1]), 1, 65535, "Aspect width"),
        den: integer(Number(match[2]), 1, 65535, "Aspect height"),
        max_side: integer(params.max_side ?? 1024, 1, 0xffffffff, "Maximum side"),
      }
    }
    return undefined
  }

  function resolveGeneration(data, catalog, recipe, draft, options = {}) {
    const params = { ...recipe.params, ...draft.param_overrides }
    const modelId = params.model ?? recipe.model ?? models(catalog).find(model => model.default)?.id ?? (models(catalog).length === 1 ? models(catalog)[0].id : undefined)
    const model = models(catalog).find(model => model.id === modelId)
    const issues = []
    const slotRows = []
    const active = []
    const picks = []
    const adapterMap = new Map()
    const adapterOverrides = dict(draft.adapter_overrides)
    const seenSets = new Map()
    const positive = new Set()
    const negative = new Set()
    const build = []
    const displayedOrphans = new Set()
    const overrides = dict(draft.picks)
    const visited = new Set()

    function addWords(value, source, channel) {
      const seen = channel === "positive" ? positive : negative
      const clauses = splitClauses(value).map(text => {
        const key = clauseKey(text)
        const deduped = seen.has(key)
        seen.add(key)
        return { text, deduped }
      })
      for (const clause of clauses) build.push({ ...source, channel, ...clause })
    }

    function binding(bind, source, recordSource = true) {
      const file = fileName(bind.file)
      const override = adapterOverrides[file]
      if (!adapterMap.has(file)) {
        const { entry, adapter } = profileFor(data, catalog, file, modelId)
        const scale = entry.default_scale ?? 1
        adapterMap.set(file, {
          file, label: entry.label ?? file, profile_id: entry.id, scale, default_scale: scale,
          sources: [], active_sets: [], prompt_sets: entry.prompt_sets ?? [],
          enabled: override?.enabled !== false && override?.scale !== 0, modified: Boolean(override),
        })
        const incomplete = catalog.loras_complete === false
        if (!adapter && adapterMap.get(file).enabled) {
          if (!incomplete) {
            const relink = entry.last_seen_sha256 && catalog.loras.find(candidate => candidate.sha256 === entry.last_seen_sha256)
            issues.push(issue(`Adapter '${file}' is missing`, "/loras", "error", {
              op: "set_adapter", file, value: { enabled: false }, label: "Turn off",
            }))
            if (relink) adapterMap.get(file).relink_to = relink.name ?? relink.file
          } else {
            issues.push(issue(`'${file}' could not be verified because some adapter files could not be read.`, "/loras", "warning", false))
          }
        } else if (adapter && entry.last_seen_sha256 && adapter.sha256 && entry.last_seen_sha256 !== adapter.sha256) {
          issues.push(issue(`Checksum updated on disk for '${file}'`, "/loras", "warning", {
            op: "acknowledge", id: entry.id, label: "OK",
          }))
        }
      }
      const row = adapterMap.get(file)
      if (recordSource) row.sources.push({ path: source.path, label: source.label, scale: bind.scale ?? null, use_sets: bind.use_sets ?? null })
      if (bind.scale != null) {
        if (!Number.isFinite(bind.scale)) fail(`Invalid scale for '${file}'`)
        row.scale = bind.scale
      }
      if (!row.enabled) return
      const entry = profileFor(data, catalog, file, modelId).entry
      const sets = bind.use_sets ?? entry.default_sets ?? []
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
        const origin = { ...source, badge: set.label, adapter: file }
        addWords(set.positive ?? "", origin, "positive")
        addWords(set.negative ?? "", origin, "negative")
      }
    }
    function payload(value, source) {
      addWords(value.positive ?? "", source, "positive")
      addWords(value.negative ?? "", source, "negative")
      for (const bind of value.loras ?? []) binding(bind, source)
    }
    function takeOrphanRows(path, depth) {
      const rows = []
      for (const orphan of draft.orphaned_picks ?? []) {
        if (displayedOrphans.has(orphan.key)) continue
        if (orphan.path !== path && (path !== null || visited.has(orphan.path))) continue
        displayedOrphans.add(orphan.key)
        const indent = path === null ? orphan.depth : depth
        const source = { path: orphan.path, depth: indent, label: orphan.label, orphan: true }
        const note = `Deleted since ${draft.locked_from_image}`
        issues.push(issue(`${orphan.label}: ${note}`, "/slots"))
        rows.push({
          row_kind: "orphan_field", key: orphan.key, depth: indent, label: orphan.label, note,
          detail: orphan.entries.flatMap(entry => entry.items.flatMap(item =>
            [item.payload.positive, item.payload.negative].filter(Boolean))).join(" · "),
          can_recreate: Boolean(data.slots[orphan.slot_id]),
        })
        for (const entry of orphan.entries) {
          for (const item of entry.items) payload(item.payload, { ...source, label: item.label })
        }
      }
      return rows
    }
    function visit(mount, path, names, depth, indent, ancestors) {
      const doc = data.slots[mount.slot_id]
      if (!doc || depth >= MAX_SLOT_DEPTH || ancestors.has(mount.slot_id)) {
        issues.push(issue(!doc ? `Missing slot '${mount.slot_id}'` : `Stopped expanding '${path}' at a cycle or depth limit`, "/slots"))
        return false
      }
      const slot = doc.value
      const label = mount.label ?? slot.label
      const full = [...names, label].join(" / ")
      const pinned = Boolean(mount.pinned)
      if (!slotMatchesModel(slot, model ?? (modelId && { id: modelId }))) {
        issues.push(issue(`${full} is not used with ${modelLabel(model) ?? modelId}`, "/model"))
        return false
      }
      visited.add(path)
      const wasRestored = draft.orphaned_picks?.some(orphan => orphan.path === path)
      const original = defaultsFor(recipe, slot, mount, path)
      const defaults = selection(slot, mount, original, full)
      const selected = !pinned && owns(overrides, path)
        ? selection(slot, wasRestored ? { ...mount, allow_none: true } : mount, overrides[path], full) : defaults
      if (pinned && !defaults.length) fail(`Pinned slot '${full}' needs a default`)
      const selectedIds = selected.map(item => item.id)
      const defaultIds = new Set(defaults.map(item => item.id))
      const modified = selectedIds.length !== defaultIds.size || selectedIds.some(id => !defaultIds.has(id))
      const source = { path, depth: indent, label, pinned, modified, shared: slot.shared }
      const ancestry = new Set(ancestors).add(slot.id)
      const hasChildren = item => item.slots?.some(child => Boolean(data.slots[child.slot_id]) && !ancestry.has(child.slot_id)
        && depth + 1 < MAX_SLOT_DEPTH && slotMatchesModel(data.slots[child.slot_id].value, model ?? (modelId && { id: modelId })))
      const mode = slot.selection ?? "single"
      const options = slot.items.map(item => ({
        value: item.id, label: item.label,
        badge: defaults.some(value => value.id === item.id) ? "default" : undefined,
      }))
      const allowNone = mount.allow_none ?? slot.allow_none
      const noneLabel = mount.none_label ?? slot.none_label ?? "None"
      if (allowNone || wasRestored) options.unshift({ value: NONE, label: noneLabel, badge: defaults.length ? undefined : "default" })
      const varied = draft.mode === "compare" && draft.vary?.target === path
      const changed = draft.changed_picks?.[path]?.filter(entry => selectedIds.includes(entry.id)) ?? []
      const hasOldWords = changed.length > 0 && !draft.frozen_word_overrides?.[path]
      const removed = takeOrphanRows(path, indent)
      const orphan = !pinned && !varied ? removed.shift() : null
      const changedNote = hasOldWords ? `Changed since ${draft.locked_from_image}` : null
      if (changedNote) issues.push(issue(`${full}: ${changedNote}`, "/slots"))
      const row = {
        key: path, row_kind: mode, depth: indent, label, slot_id: slot.id, options, modified, allow_none: allowNone,
        varies: varied, value: mode === "multi" ? selectedIds : selectedIds[0] ?? NONE,
        edit: selected.length === 1 ? `${slot.id}=${selected[0].id}` : null,
        note: [changedNote, orphan && `${orphan.note}: ${orphan.label}`].filter(Boolean).join(" · ") || null,
        use_old_words: hasOldWords, orphan,
      }
      if (!pinned) slotRows.push(mode === "single" && options.length === 1 && !varied && !row.note
        ? { ...row, row_kind: "caption", slot_label: label, value: options[0].label }
        : row)
      slotRows.push(...removed)
      if ((pinned || varied) && changedNote) {
        slotRows.push({ ...row, key: `history:${path}`, path, row_kind: "history_field", note: changedNote })
      }
      active.push({ id: slot.id, key: path, path: full, label, pinned, slot, mount, options, selectedIds })
      picks.push({
        path, depth: indent, slot_id: slot.id, slot_rev: doc.rev, slot_label: label, pinned, modified,
        selection_label: selected.map(item => item.label).join(", ") || noneLabel,
        items: selected.map(item => ({
          id: item.id, label: item.label,
          payload: draft.frozen_word_overrides?.[path]?.[item.id] ?? payloadOf(item),
          mounts: item.slots ?? [],
        })),
      })
      if (pinned) build.push({ ...source, text: selected.map(item => item.label).join(", "), caption: true })
      for (const item of selected) {
        const itemSource = { ...source, label: `${label} · ${item.label}` }
        payload(draft.frozen_word_overrides?.[path]?.[item.id] ?? item, itemSource)
        if (hasChildren(item) && (pinned || (mode === "multi" && selected.length > 1))) {
          slotRows.push({
            ...itemSource, key: `${path}=${item.id}`, row_kind: "caption", slot_label: label,
            value: item.label, edit: `${slot.id}=${item.id}`, badge: pinned ? "pinned" : null,
          })
        }
        for (const child of item.slots ?? []) {
          visit(child, childPath(path, item, child), [...names, label, item.label], depth + 1, indent + (pinned ? 0 : 1), ancestry)
        }
      }
      return true
    }

    payload(recipe.prefix ?? {}, { path: "prefix", depth: 0, label: "Recipe prefix" })
    for (const mount of (recipe.slots ?? []).filter(mount => !mount.after_prompt)) visit(mount, mountId(mount), [], 0, 0, new Set())
    for (const orphan of draft.orphaned_picks ?? []) {
      if (orphan.path.includes("/") || recipe.slots?.some(mount => mountId(mount) === orphan.path && !mount.after_prompt)) continue
      if (!recipe.slots?.some(mount => mountId(mount) === orphan.path)) slotRows.push(...takeOrphanRows(orphan.path, orphan.depth))
    }
    slotRows.push({ key: "prompt", row_kind: "prompt", depth: 0, label: "Prompt", varies: draft.mode === "compare" && draft.vary?.target === "prompt" })
    payload({ positive: draft.run_positive, negative: draft.run_negative }, { path: "prompt", depth: 0, label: "This run" })
    for (const mount of (recipe.slots ?? []).filter(mount => mount.after_prompt)) visit(mount, mountId(mount), [], 0, 0, new Set())
    slotRows.push(...takeOrphanRows(null, 0))
    payload({ positive: recipe.suffix_positive }, { path: "suffix", depth: 0, label: "Recipe suffix" })
    for (const [file, override] of Object.entries(adapterOverrides)) {
      const source = { path: `adapter:${file}`, depth: 0, label: "This run" }
      if (!adapterMap.has(file)) binding({ file, ...override }, source)
      else if (Array.isArray(override.use_sets)) binding({ file, use_sets: override.use_sets }, source, false)
      const row = adapterMap.get(file)
      if (override.scale != null) {
        if (!Number.isFinite(override.scale)) fail(`Invalid scale for '${file}'`)
        row.scale = override.scale
      }
    }
    for (const key of positive) {
      if (negative.has(key)) issues.push(issue(`'${key}' appears in both positive and negative words`, "/negative_prompt"))
    }
    const words = channel => build.filter(row => row.channel === channel && !row.deduped).map(row => row.text).join(", ")
    const request = {
      operation: "generate", model: modelId, prompt: words("positive"), negative_prompt: words("negative") || undefined,
      size: imageSize(params, model), steps: params.steps ?? undefined, cfg: params.cfg ?? undefined,
      sampler: params.sampler ?? undefined, seed: params.seed == null ? undefined : seed(params.seed),
      loras: [...adapterMap.values()].filter(row => row.enabled && row.scale !== 0).map(row => ({ path: row.file, scale: row.scale })),
    }
    if (params.upscale) request.post_processors = [{ type: "upscale", weights: params.upscale }]
    if (!request.prompt && !options.allowEmpty) issues.push(issue(EMPTY_PROMPT_MESSAGE, "/prompt", "error"))
    return { request, model, params, active, slot_rows: slotRows, adapters: [...adapterMap.values()], build, picks, issues }
  }

  function assignFields(current, patch, fields) {
    for (const key of fields) if (owns(patch, key)) current[key] = patch[key]
    return current
  }
  function normalizeBindings(bindings = []) {
    if (!Array.isArray(bindings)) fail("Adapters must be a list")
    return bindings.map(binding => {
      if (binding.scale != null && !Number.isFinite(binding.scale)) fail("Adapter scale must be a number")
      if (binding.use_sets != null && (!Array.isArray(binding.use_sets) || binding.use_sets.some(id => typeof id !== "string"))) {
        fail("Adapter word groups must be a list of names")
      }
      return { file: fileName(binding.file), scale: binding.scale ?? null, use_sets: binding.use_sets ?? null }
    })
  }
  function normalizedPayload(current, patch) {
    const value = assignFields({ ...current }, patch, ["positive", "negative"])
    for (const key of ["positive", "negative"]) {
      if (value[key] != null && typeof value[key] !== "string") fail(`${key} must be text`)
    }
    if (owns(patch, "loras")) value.loras = normalizeBindings(patch.loras)
    return value
  }
  function mountFrom(input) {
    return assignFields({ slot_id: idOf(input.slot_id) }, input,
      ["mount_id", "label", "allow_none", "none_label", "default", "after_prompt", "pinned"])
  }
  function itemPaths(data, recipe) {
    const paths = []
    function walk(mount, key, names, ancestors) {
      const doc = data.slots[mount.slot_id]
      if (!doc || ancestors.has(mount.slot_id) || ancestors.size >= MAX_SLOT_DEPTH) return
      const slot = doc.value
      const label = mount.label ?? slot.label
      const path = [...names, label].join(" / ")
      const branch = new Set(ancestors).add(slot.id)
      paths.push({ type: "slot", id: slot.id, key, label, path, doc, mount })
      for (const item of slot.items) {
        const itemPath = `${path} / ${item.label}`
        paths.push({ type: "item", id: item.id, key: `${key}=${item.id}`, label: item.label, path: itemPath, doc, item })
        for (const child of item.slots ?? []) walk(child, childPath(key, item, child), [...names, label, item.label], branch)
      }
    }
    const roots = recipe ? (recipe.slots ?? []) : Object.values(data.slots).filter(doc => doc.value.shared)
      .map(doc => ({ slot_id: doc.value.id }))
    for (const mount of roots) walk(mount, mountId(mount), [], new Set())
    return paths
  }
  function targetPaths(data, recipe, kind) {
    const all = itemPaths(data)
    const contextual = recipe ? itemPaths(data, recipe) : []
    const entries = [...contextual, ...all].filter(row => row.type === kind)
    const unique = new Map()
    for (const row of entries) {
      const key = `${row.key}\0${row.doc.value.id}`
      if (!unique.has(key)) unique.set(key, row)
    }
    return [...unique.values()]
  }
  function assetPath(data, path, target, recipe) {
    if (target === "recipe") return choose(path, documents(data, "recipes"), "recipe")
    if (target === "adapter") return choose(path, documents(data, "adapters"), "adapter")
    if (target === "slot" && data.slots[path]) {
      const doc = data.slots[path]
      return { id: path, key: path, label: doc.value.label, path: doc.value.label, doc }
    }
    if (target === "item" && typeof path === "string") {
      const [slotId, itemId] = path.split("=")
      const doc = data.slots[slotId]
      const item = path.split("=").length === 2 && doc?.value.items.find(item => item.id === itemId)
      if (item) return { id: item.id, key: path, label: item.label, path: `${doc.value.label} / ${item.label}`, doc, item }
    }
    return choose(path, targetPaths(data, recipe, target), target)
  }
  function findOrCreate(data, input, collection, name) {
    const candidates = documents(data, collection)
    const path = input ?? name
    const normalized = normalizedPath(path)
    const matches = candidates.filter(row => row.key === path || normalizedPath(row.label) === normalized
      || row.aliases.some(alias => alias && normalizedPath(alias) === normalized))
    if (matches.length) return choose(path, matches, collection.slice(0, -1))
    if (!name) return choose(path, candidates, collection.slice(0, -1))
    const id = freshId(/^[a-z0-9][a-z0-9_-]{0,57}$/.test(path) ? path : slug(name), id => owns(data[collection], id))
    return { id, path: name, doc: null }
  }

  function checkMounts(data, mounts, recipe, owner = null, ancestors = [], parent = "") {
    if (!Array.isArray(mounts)) fail("Slots must be a list")
    const ids = new Set()
    for (const mount of mounts) {
      const id = idOf(mountId(mount))
      if (ids.has(id)) fail(`Duplicate mount '${id}'`)
      ids.add(id)
      const path = parent ? `${parent}/${id}` : id
      const child = data.slots[mount.slot_id]?.value
      if (!child) fail(`Slot '${mount.slot_id}' does not exist`)
      if (!child.shared && !same(owner, child.owner)) fail(`Private slot '${child.label}' belongs to another item`)
      if (ancestors.includes(child.id)) fail(`Slot cycle at '${path}'`)
      if (ancestors.length >= MAX_SLOT_DEPTH) fail(`Slot '${path}' exceeds ${MAX_SLOT_DEPTH} levels`)
      if (owner && mount.after_prompt) fail("Only recipe slots can appear after the prompt")
      const defaults = selection(child, mount, defaultsFor(recipe, child, mount, path), path)
      if (mount.pinned && !defaults.length) fail(`Pinned slot '${path}' needs a default`)
      for (const item of child.items) {
        checkMounts(data, item.slots ?? [], recipe, { slot_id: child.id, item_id: item.id },
          [...ancestors, child.id], `${path}=${item.id}`)
      }
    }
  }
  function checkGraph(data) {
    for (const [id, { value: slot }] of Object.entries(data.slots)) {
      if (!["single", "multi"].includes(slot.selection)) fail(`Invalid selection mode for '${id}'`)
      if (!slot.shared && !data.slots[slot.owner?.slot_id]?.value.items.some(item =>
        item.id === slot.owner?.item_id && item.slots?.some(mount => mount.slot_id === id))) fail(`Private slot '${id}' needs an owner`)
      const keys = new Set(slot.items.map(item => idOf(item.id)))
      if (keys.size !== slot.items.length) fail(`Duplicate items in '${id}'`)
      selection(slot, {}, slot.default, slot.label)
      for (const item of slot.items) {
        checkMounts(data, item.slots ?? [], EMPTY_RECIPE, { slot_id: id, item_id: item.id }, [id], `${id}=${item.id}`)
      }
    }
    for (const { value: recipe } of Object.values(data.recipes)) {
      checkMounts(data, recipe.slots, recipe)
      const paths = new Map(itemPaths(data, recipe).filter(entry => entry.type === "slot").map(entry => [entry.key, entry]))
      for (const [path, selected] of Object.entries(recipe.defaults ?? {})) {
        const entry = paths.get(path)
        if (!entry) fail(`Unknown default path '${path}'`)
        if (entry.mount.pinned) fail(`Slot '${path}' is pinned`)
        selection(entry.doc.value, entry.mount, selected, path)
      }
    }
  }

  const MAX_BATCH_BYTES = 1024 * 1024
  const MAX_RECORD_BYTES = 60 * 1024
  const UNDO_TOO_LARGE = "Too large to store undo snapshot. This change cannot be undone."
  function checkDocBatch(ops, action = "Change") {
    if (ops.length > 64) fail(`${action} affects ${ops.length} documents. The atomic limit is 64.`)
    let size = 0
    for (const op of ops) {
      const bytes = utf8Size(JSON.stringify(op.value ?? null))
      if (bytes > 256 * 1024) fail(`Document '${op.collection}/${op.key}' exceeds 256 KiB`)
      size += bytes
    }
    if (size > MAX_BATCH_BYTES) fail(`${action} requires ${size} bytes. The atomic limit is 1 MiB.`)
  }
  function changeRecords(batchId, path, lines, caller, undoOps, now) {
    const record = payload => ({ stream: "changes", entity_id: batchId, ts_ms: now, payload })
    const header = { type: "change", batch_id: batchId, path, diff_lines: lines, caller }
    if (utf8Size(JSON.stringify({ ...header, undo_ops: undoOps })) <= MAX_RECORD_BYTES) {
      return [record({ ...header, undo_ops: undoOps })]
    }
    // The encoded snapshot can contain a single document larger than a record.
    const serialized = JSON.stringify(undoOps)
    const chunks = []
    let start = 0
    while (start < serialized.length && chunks.length < 63) {
      let end = Math.min(start + 15000, serialized.length)
      const last = serialized.charCodeAt(end - 1)
      if (end < serialized.length && last >= 0xd800 && last <= 0xdbff) end--
      const payload = { type: "undo_chunk", batch_id: batchId, index: chunks.length, data: serialized.slice(start, end) }
      if (utf8Size(JSON.stringify(payload)) > MAX_RECORD_BYTES) break
      chunks.push(record(payload))
      start = end
    }
    const frameBytes = utf8Size(JSON.stringify(chunks)) + utf8Size(JSON.stringify(header))
    if (start < serialized.length || utf8Size(JSON.stringify(header)) > MAX_RECORD_BYTES || frameBytes > 1900000) {
      return null
    }
    return [...chunks, record({ ...header, chunk_count: chunks.length })]
  }
  function checkUndoSnapshot(mutation, change) {
    const reservedId = "0".repeat(48)
    const records = changeRecords(reservedId, change.path, change.lines, "agent", mutation.undoOps(), Number.MAX_SAFE_INTEGER)
    if (!records) fail(UNDO_TOO_LARGE)
  }

  function randomSeed(random = Math.random) {
    return Math.floor(random() * 0x200000) * 0x100000000 + Math.floor(random() * 0x100000000)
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
        try {
          const slot = choose(pair[0], resolved.active, "slot")
          const depth = slot.key.split("/").length
          if (!candidate || candidate.depth > depth) candidate = { slot, depth, index }
        } catch (error) {
          failure ??= error
        }
      }
      if (!candidate) throw failure
      const { slot, index } = candidate
      if (slot.pinned) fail(`Slot '${slot.path}' is pinned in this recipe`)
      if (applied.has(slot.key)) fail(`Slot '${slot.path}' was selected more than once`)
      applied.add(slot.key)
      const [, value] = remaining.splice(index, 1)[0]
      picks[slot.key] = selection(slot.slot, slot.mount, value, slot.path).map(item => item.id)
    }
    if (applied.size) {
      const resolved = resolveGeneration(data, catalog, recipe, { ...draft, picks }, { allowEmpty: true })
      const active = new Set(resolved.active.map(slot => slot.key))
      for (const key of applied) if (!active.has(key)) fail(`Slot '${key}' is not active after applying picks`)
    }
    return { ...draft, picks }
  }
  function adapterOptions(existing, input) {
    const overridden = dict(existing)
    if (input != null && !Array.isArray(input)) fail("Adapters must be a list")
    for (const adapter of input ?? []) {
      const file = fileName(adapter.file)
      overridden[file] = assignFields({ ...overridden[file] }, adapter, ["enabled", "scale", "use_sets"])
    }
    return overridden
  }
  function choiceTree(recipe, picks) {
    return [recipe.name ?? "Untitled", ...picks.map(row => {
      const tag = row.pinned ? " · pinned" : row.modified ? "" : " · default"
      return `${"  ".repeat(row.depth + 1)}${row.slot_label} · ${row.items.map(item => item.label).join(", ") || "None"}${tag}`
    })].join("\n")
  }
  // A single image is named by the selections that differ from the recipe defaults, in tree order.
  function choiceLabel(picks) {
    const names = picks.filter(row => row.modified && !row.pinned).map(row => row.selection_label)
    if (!names.length) return null
    return names.slice(0, 2).join(" · ") + (names.length > 2 ? ` +${names.length - 2}` : "")
  }
  function makeImageItem(data, recipe, draft, resolved, request, label, derivation) {
    const adapters = request.loras?.map(adapter => ({
      ...adapter, name: resolved.adapters.find(row => row.file === adapter.path)?.label ?? adapter.path,
    }))
    return {
      request, label, provenance: {
        recipe_id: recipe.id, recipe_name: recipe.name, recipe_rev: data.recipes[recipe.id]?.rev ?? null,
        picks: resolved.picks, run_positive: draft.run_positive, run_negative: draft.run_negative,
        param_overrides: draft.param_overrides, adapter_overrides: draft.adapter_overrides,
        adapters, frozen_request: request, parent_blob_hash: draft.source_blob ?? null, derivation,
        cell_label: label ?? choiceLabel(resolved.picks),
      },
    }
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
  function variedDraft(draft, target, value, sharedSeed) {
    const params = { ...draft.param_overrides, seed: sharedSeed }
    let label = String(value)
    if (target.slot) {
      const { slot, mount, path, key } = target.slot
      const items = selection(slot, mount, value, path)
      label = items.map(item => item.label).join(", ") || (mount.none_label ?? slot.none_label ?? "None")
      return {
        draft: { ...draft, picks: { ...draft.picks, [key]: items.map(item => item.id) }, param_overrides: params }, label,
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
        const variant = variedDraft(draft, target, value, shared)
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
  function frozenRequest(image) {
    const result = image.result ?? {}
    const effective = result.effective ?? {}
    const saved = image.provenance?.frozen_request ?? {}
    const prompt = effective.prompt ?? saved.prompt
    if (!prompt && saved.operation !== "upscale") fail(`The original request for ${image.label} is unavailable`)
    if (saved.operation === "upscale") return { ...saved }
    const width = effective.width ?? result.width
    const height = effective.height ?? result.height
    return {
      ...saved, operation: "generate", model: effective.model ?? saved.model, prompt,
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
    if (modelId && !model) {
      issues.push(issue(`Model '${modelId}' is unavailable`, "/model", "error"))
    }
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
    const picks = dict()
    const changes = dict()
    const orphans = []
    const params = {
      ...snapshot.param_overrides, model: request.model, seed: request.seed, seed_policy: "fixed",
      size_mode: "pixels", width: request.size?.width, height: request.size?.height,
      steps: request.steps, cfg: request.cfg, sampler: request.sampler,
    }
    const restored = {
      ...draftFor({ workbench: {} }, recipe.id), locked_from_image: image.label, source_blob: image.blob_hash,
      picks, changed_picks: changes, orphaned_picks: orphans, param_overrides: params,
      run_positive: snapshot.run_positive ?? request.prompt, run_negative: snapshot.run_negative ?? request.negative_prompt ?? "",
      adapter_overrides: snapshot.adapter_overrides ?? {},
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
        const item = slot?.items.find(item => item.id === oldItem.id)
        if (item) {
          selected.push(item.id)
          if (!same(payloadOf(item), payloadOf(oldItem.payload))) {
            const row = changes[entry.path] ??= []
            row.push({ id: item.id, payload: oldItem.payload })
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

  return {
    MAX_SLOT_DEPTH, MAX_IMAGES, NONE, COLLECTIONS, EMPTY_RECIPE, fail, clone,
    owns, same, dict, utf8Size, draftKey, draftFor, activeRecipe,
    idOf, slug, freshId, text, choose, documents, recipeByName,
    mountId, selection, defaultsFor, fileName, models, findCatalogLora, profileFor, profileOf, payloadOf,
    splitClauses, issue, integer, seed, count, imageSize, resolveGeneration, assignFields,
    normalizedPath, normalizedPayload, mountFrom, itemPaths, targetPaths, assetPath, findOrCreate, checkGraph,
    checkDocBatch, changeRecords, checkUndoSnapshot, randomSeed, draftWithPicks, adapterOptions, choiceTree,
    SWEEP_PARAMETERS, varyTarget, generationItems, frozenRequest, replayBlockers, settingsFromImage,
  }
})()

// Asset mutations accumulate edits and inverse operations before calling SQLite.
const {
  Mutation, itemEdit, writeSlot, saveItem, saveRecipe, eachBinding, bindingReferences, splitAdapterPath, saveAdapter,
  mountedIn, deleteAsset, diffLines, pruneRemovedMountPaths, saveDraft,
} = (() => {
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
  function deleteAsset(mutation, args) {
    const data = mutation.data
    const lines = []
    if (args.target === "unmount_slot") unmountSlot(mutation, args, lines)
    else if (args.target === "adapter_set") deleteAdapterSet(mutation, args, lines)
    else {
      if (!["recipe", "slot", "item"].includes(args.target)) fail("Choose a recipe, slot, item, word group or mount")
      const target = assetPath(data, args.path, args.target, activeRecipe(data))
      lines.push(`- ${target.path}`)
      switch (args.target) {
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

  return {
    Mutation, itemEdit, writeSlot, saveItem, saveRecipe, eachBinding, bindingReferences, splitAdapterPath, saveAdapter,
    mountedIn, deleteAsset, diffLines, pruneRemovedMountPaths, saveDraft,
  }
})()

// The classic worker entry keeps all JSON-RPC frame handling behind this interface.
const {
  emit, rpc, drive, nextSerial, acceptReply,
} = (() => {
  const RPC = { next: 0, pending: new Map() }

  function emit(frame) { host.send(JSON.stringify({ jsonrpc: "2.0", ...frame })) }
  function rpc(method, params) { return { method, params } }
  function drive(iterator, done, value, error) {
    try {
      const step = error ? iterator.throw(new Error(error.message)) : iterator.next(value)
      if (step.done) return done(step.value)
      const id = `studio-${nextSerial()}`
      RPC.pending.set(id, (reply, failure) => drive(iterator, done, reply, failure))
      emit({ id, ...step.value })
    } catch (error) {
      done({ content: error.message, is_error: true })
    }
  }
  function nextSerial() { return ++RPC.next }

  function acceptReply(id, result, error) {
    const callback = RPC.pending.get(id)
    RPC.pending.delete(id)
    callback?.(result, error)
  }

  return {
    emit, rpc, drive, nextSerial, acceptReply,
  }
})()

// Tools and view projections use the domain values and host RPCs above.
const documentRpc = (method, args) => rpc(`docs.${method}`, { scope: "user", ...args })
function* assets(collections = COLLECTIONS) {
  const result = {}
  for (const collection of collections) result[collection] = dict(yield documentRpc("list", { collection }))
  return result
}

function* commit(mutation, change, caller, log = true) {
  const ops = mutation.operations()
  if (!ops.length) return { content: "No changes" }
  checkDocBatch(ops, change.relink ? "Relink" : "Change")
  const now = Date.now()
  const batchId = `${now}-${nextSerial()}-${Math.floor(Math.random() * 0x100000000)}`
  const makeRecords = result => changeRecords(batchId, change.path, change.lines, caller, mutation.undoOps(result), now)
  // Prepare with the longest safe revision before writing. A recreated document
  // may have a tombstone revision that the read interface does not return.
  if (log) checkUndoSnapshot(mutation, change)
  const result = yield documentRpc("batch", { ops })
  const lines = [...change.lines]
  if (log) {
    try {
      const records = makeRecords(result)
      yield rpc("records.append", { records })
    } catch {
      lines.push("Saved, but undo entry could not be recorded.")
    }
  }
  return { content: lines.join("\n") }
}
function* readRecords(query = {}) {
  return yield rpc("records.query", { stream: "changes", limit: 64, ...query })
}
function* findChange(changeId) {
  let beforeId
  for (;;) {
    const page = yield* readRecords({ before_id: beforeId })
    const entry = page.find(row => row.id === changeId)
    if (entry) return entry
    if (!page.length || page[page.length - 1].id < changeId) fail(`Change ${changeId} is unavailable`)
    beforeId = page[page.length - 1].id
  }
}
function* undoChange(data, changeId, caller) {
  integer(changeId, 1, Number.MAX_SAFE_INTEGER, "Change id")
  const record = yield* findChange(changeId)
  const entry = record.payload
  if (entry.type !== "change" || entry.undo_unavailable) fail(entry.undo_unavailable ?? "Choose a change to undo")
  const history = yield* readRecords({ entity_id: entry.batch_id, limit: 128 })
  if (history.some(row => row.payload.undone_of === changeId)) fail("This change was already undone")
  let inverse = entry.undo_ops
  if (!inverse) {
    const chunks = history.filter(row => row.payload.type === "undo_chunk").sort((a, b) => a.payload.index - b.payload.index)
    if (chunks.length !== entry.chunk_count || chunks.some((row, index) => row.payload.index !== index)) fail("Undo snapshot has expired")
    inverse = JSON.parse(chunks.map(row => row.payload.data).join(""))
  }
  const ops = inverse.map(inverse => {
    const { collection, key } = inverse.doc_ref
    const doc = data[collection][key]
    const stale = () => fail("Changed again since then. Inspect its page.")
    if (doc && doc.rev !== inverse.expected_after_rev) stale()
    let value
    if (inverse.kind === "put_doc") value = inverse.prev_value
    else {
      if (!doc) stale()
      const slot = doc.value
      const items = slot.items.filter(item => item.id !== inverse.item_id)
      if (inverse.kind === "put_item") items.splice(inverse.prev_index, 0, inverse.prev_item)
      value = { ...slot, items, default: inverse.reset_defaults ?? slot.default }
    }
    if (value == null) delete data[collection][key]
    else data[collection][key] = { rev: inverse.expected_after_rev + 1, value }
    return { collection, key, expected_rev: inverse.expected_after_rev,
      ...(value == null ? { op: "delete" } : { op: "put", value }),
    }
  })
  checkGraph(data)
  checkDocBatch(ops, "Undo")
  try {
    yield documentRpc("batch", { ops })
  } catch (error) {
    if (error.message.includes("revision changed")) fail("Changed again since then. Inspect its page.")
    throw error
  }
  try {
    yield rpc("records.append", { records: [{
      stream: "changes", entity_id: entry.batch_id, ts_ms: Date.now(),
      payload: { type: "undone", undone_of: changeId, path: entry.path, caller },
    }] })
  } catch {
    return { content: `Undo ${entry.path}\nSaved, but undo entry could not be recorded.` }
  }
  return { content: `Undo ${entry.path}` }
}

function* imageCatalog(optional = false) {
  try {
    const catalog = yield rpc("vf.image.catalog", {})
    return { models: catalog.models ?? [], loras: catalog.loras ?? [], loras_complete: catalog.loras_complete !== false }
  } catch (error) {
    if (!optional) throw error
    return { models: [], loras: [], loras_complete: true, error: error.message }
  }
}
function* lookupImageOptional(image, sessionUid = null) {
  if (typeof image === "number") return yield* lookupImageOptional(`#${seed(image)}`, sessionUid)
  if (typeof image !== "string") fail("Enter an image number or blob hash")
  const ordinal = /^#([1-9]\d*)$/.exec(image)
  if (!ordinal && !/^[a-f\d]{64}$/i.test(image)) fail("Use an image number such as #1284 or a blob hash")
  const selector = ordinal ? { ordinal: seed(Number(ordinal[1])) } : { blob_hash: image.toLowerCase() }
  if (sessionUid) selector.session_uid = sessionUid
  const reply = yield rpc("receipts.lookup", selector)
  if (!reply.found || !reply.attachment) return null
  const meta = reply.meta ?? reply.attachment.meta
  return { ...reply.attachment, ...meta, receipt: reply.receipt, label: meta?.ordinal ? `#${meta.ordinal}` : image }
}
function* lookupImage(image, sessionUid = null) {
  const found = yield* lookupImageOptional(image, sessionUid)
  if (!found) fail(sessionUid ? `Image '${image}' is unavailable in this chat` : `Image '${image}' is unavailable`)
  return found
}
function* lookImages(args, sessionUid) {
  if (typeof sessionUid !== "string" || !sessionUid.trim()) fail("studio.look requires an active chat session")
  if (!Array.isArray(args.images) || !args.images.length || args.images.length > 4) fail("Inspect 1 to 4 images")
  const seen = new Set()
  const attachments = []
  const lines = []
  for (const ref of args.images) {
    const image = yield* lookupImageOptional(ref, sessionUid)
    if (!image) fail(`Image '${ref}' is unavailable in this chat`)
    if (!image.mime?.startsWith("image/")) fail(`'${ref}' is not an image`)
    const key = image.ordinal != null ? `#${image.ordinal}` : image.blob_hash
    if (seen.has(key)) continue
    seen.add(key)
    attachments.push({ blob_hash: image.blob_hash, mime: image.mime || "image/png", audience: "model_only" })
    const effective = image.result?.effective ?? {}
    const saved = image.provenance?.frozen_request ?? {}
    const width = image.width ?? effective.width ?? image.result?.width
    const height = image.height ?? effective.height ?? image.result?.height
    const model = effective.model ?? saved.model
    const recipe = image.provenance?.recipe_name
    lines.push([image.label, width && height ? `${width}x${height}` : null, model, recipe].filter(Boolean).join(" · "))
  }
  return { content: lines.join("\n"), attachments }
}
// An upscale names its direct parent and the first generated image up its chain. A deleted link resolves to null.
function* resolveUpscaleLineage(image) {
  const parentOf = function* (child) {
    const ref = child.provenance?.parent_ordinal != null
      ? `#${child.provenance.parent_ordinal}` : child.provenance?.parent_blob_hash
    return ref ? yield* lookupImageOptional(ref) : null
  }
  const parent = yield* parentOf(image)
  const identity = row => row.ordinal != null ? `#${row.ordinal}` : row.blob_hash
  const seen = new Set([identity(image)])
  let origin = parent
  while (origin?.provenance?.derivation === "upscale") {
    const key = identity(origin)
    if (seen.size > 8 || seen.has(key)) return { parent, origin: null }
    seen.add(key)
    origin = yield* parentOf(origin)
  }
  return { parent, origin }
}
function* lineageSource(image) {
  if (image.provenance?.derivation !== "upscale") return image
  const { origin } = yield* resolveUpscaleLineage(image)
  if (!origin) fail("Original image is unavailable")
  return origin
}
function* imageCount() {
  let cursor = {}
  let images = 0
  for (;;) {
    const page = yield rpc("receipts.list", { with_attachments: true, limit: 64, ...cursor })
    const rows = page.receipts
    images += rows.reduce((total, row) => total + row.attachments.filter(item => item.mime.startsWith("image/")).length, 0)
    if (rows.length < 64) return images
    const last = rows[rows.length - 1]
    cursor = { before_ms: last.created_ms, before_node_id: last.call_node_id }
  }
}
let olderGallery = null
let galleryFilters = { kept: false, recipe: "", model: "", query: "", adapter: "" }
const gallerySelection = new Map()
const galleryDismissed = new Set()

function galleryFiltersActive(filters) {
  return Boolean(filters.kept || filters.recipe || filters.model || filters.query || filters.adapter)
}
function safeFileName(raw) {
  if (typeof raw !== "string" || !raw.trim()) return ""
  try { return fileName(raw) } catch { return raw.trim() }
}
function imageAdapters(image) {
  const meta = image.meta ?? image
  const result = meta?.result ?? {}
  const prov = meta?.provenance ?? {}
  const list = prov.adapters?.length ? prov.adapters : (result.loras?.length ? result.loras : (prov.frozen_request?.loras ?? []))
  return list.map(item => ({
    file: safeFileName(item.path ?? item.name ?? item.file ?? ""),
    name: safeFileName(item.name ?? item.path ?? item.file ?? ""),
  }))
}
function imageMatchesAdapter(image, adapter) {
  if (!adapter) return true
  const target = safeFileName(adapter)
  return imageAdapters(image).some(item => item.file === target || item.name === target)
}
function imageMatchesQuery(image, query) {
  const q = (query ?? "").trim().toLowerCase()
  if (!q) return true
  const meta = image.meta ?? image
  const prov = meta?.provenance ?? {}
  const effective = meta?.result?.effective ?? {}
  const saved = prov.frozen_request ?? {}
  const haystack = [
    effective.prompt, saved.prompt, effective.negative_prompt, saved.negative_prompt,
    prov.recipe_name, prov.cell_label, effective.model, saved.model,
    ...imageAdapters(image).flatMap(item => [item.file, item.name]),
  ].filter(Boolean).join("\n").toLowerCase()
  return haystack.includes(q)
}

function dismissedIdsFrom(data) {
  const ids = data?.workbench?.gallery_dismissed?.value?.ids
  return Array.isArray(ids) ? ids.filter(id => Number.isSafeInteger(id) && id >= 1) : []
}
function syncDismissed(data) {
  galleryDismissed.clear()
  for (const id of dismissedIdsFrom(data)) galleryDismissed.add(id)
}
function withDismissed(state) {
  return galleryDismissed.size ? { ...state, dismissed_keys: `|${[...galleryDismissed].join("|")}|` } : state
}

function* publishGallerySelection() {
  const images = [...gallerySelection.values()]
  const isProtected = images.some(image => image.pinned)
  const hints = []
  if (isProtected) hints.push("Kept images cannot be deleted. Unkeep them first.")
  if (images.length > 4) hints.push("Discuss and compare take up to 4 images.")
  if (images.length > MAX_IMAGES) hints.push("Upscale takes up to 16 images.")
  yield rpc("state.publish", { entity_id: "gallery_selection", state: {
    ordinals: images.map(image => image.ordinal),
    refs: images.map(image => `#${image.ordinal}`),
    ordinal_keys: `|${images.map(image => image.ordinal).join("|")}|`,
    ordinals_text: images.map(image => `#${image.ordinal}`).join(" "),
    hashes: images.map(image => image.blob_hash),
    labels: images.map(image => image.provenance?.cell_label ? `${image.label} / ${image.provenance.cell_label}` : image.label),
    protected: isProtected,
    note: hints.join(" "),
  } })
}

function galleryAttachment(image, row) {
  return { ...image, receipt: {
    call_node_id: row.call_node_id, session_uid: row.session_uid, branch_id: row.branch_id,
    summary: { session_title: row.summary?.session_title ?? null },
  }, meta: {
    ...image.meta, provenance: { ...image.meta?.provenance,
      picks: (image.meta?.provenance?.picks ?? []).map(pick => ({ ...pick,
        selection_label: pick.selection_label ?? (pick.items.map(item => item.label).join(", ") || "None"),
      })),
    },
  } }
}

function compactGalleryAttachment({ meta, ...image }) {
  return { ...image, meta: { ordinal: meta.ordinal,
    result: meta.result,
    provenance: { ...meta.provenance, picks: meta.provenance.picks.map(pick => ({
        path: pick.path, slot_label: pick.slot_label, depth: pick.depth, pinned: pick.pinned,
        selection_label: pick.selection_label,
      })),
    },
  } }
}

function* galleryPage(cursor, filters = galleryFilters, liveCount = null) {
  const limit = 16
  if (cursor && (!Number.isSafeInteger(cursor.before_ms) || !Number.isSafeInteger(cursor.before_node_id))) {
    fail("The gallery cursor is unavailable")
  }
  const { kept, recipe, model, query, adapter } = filters
  const active = galleryFiltersActive(filters)
  let state = { ...filters, images: [], next: null }
  // Search a bounded window even when a filter matches no recent receipts.
  scan: for (let page = 0; page < 16; page++) {
    const { receipts } = yield rpc("receipts.list", {
      ...cursor, with_attachments: true, pinned_only: kept, limit,
    })
    for (const [index, row] of receipts.entries()) {
      const next = { before_ms: row.created_ms, before_node_id: row.call_node_id }
      const matches = row.attachments.filter(image => image.mime.startsWith("image/") &&
        (!recipe || image.meta?.provenance?.recipe_id === recipe) &&
        (!model || (image.meta?.result?.effective?.model ?? image.meta?.provenance?.frozen_request?.model) === model) &&
        imageMatchesAdapter(image, adapter) &&
        imageMatchesQuery(image, query))
      const images = matches.map(image => galleryAttachment(image, row))
      let batch = [...state.images, ...images]
      if (utf8Size(JSON.stringify({ ...state, images: batch, next })) > 64 * 1024) {
        if (state.images.length) break scan
        batch = images.map(compactGalleryAttachment)
        if (utf8Size(JSON.stringify({ ...state, images: batch, next })) > 64 * 1024) fail("Older receipt is too large to display")
      }
      cursor = next
      state = { ...state, images: batch, next: receipts.length < limit && index === receipts.length - 1 ? null : next }
    }
    if (receipts.length < limit) {
      state.next = null
      break
    }
    if (state.images.length || !active || (kept && !recipe && !model && !query && !adapter)) break
  }
  if (liveCount != null) {
    state.live_count = liveCount
    state.total_count = liveCount + state.images.length
  }
  state = withDismissed(state)
  yield rpc("state.publish", { entity_id: "gallery", state })
  olderGallery = state
  const count = state.images.length
  return { content: count ? `Loaded ${count} images` : "No images found" }
}

function* editGallery(args, caller = "ui") {
  if (args.op === "gallery_dismiss") {
    const id = integer(args.value, 1, Number.MAX_SAFE_INTEGER, "Receipt id")
    yield* withCasRetry(function* (data) {
      const ids = dismissedIdsFrom(data).filter(existing => existing !== id)
      ids.push(id)
      const trimmed = ids.slice(-64)
      const mutation = new Mutation(data)
      mutation.set("workbench", "gallery_dismissed", { schema: 1, ids: trimmed })
      yield* commit(mutation, { lines: ["Dismissed"] }, caller, false)
      syncDismissed(data)
      const state = withDismissed(olderGallery ?? galleryFilters)
      if (olderGallery) olderGallery = state
      yield rpc("state.publish", { entity_id: "gallery", state })
      return { content: "Dismissed" }
    })
    return { content: "Dismissed" }
  }
  if (args.op === "gallery_more") {
    if (!args.value) fail("The gallery cursor is unavailable")
    const count = args.count == null ? null : integer(args.count, 0, 1024, "Recent image count")
    return yield* galleryPage(args.value, galleryFilters, count)
  }
  if (args.op === "gallery_filter") {
    if (!(args.field === "kept" && typeof args.value === "boolean"
      || ["recipe", "model", "query", "adapter"].includes(args.field) && typeof args.value === "string")) fail("Choose a gallery filter")
    const filters = { ...galleryFilters, [args.field]: args.value }
    let reply
    if (galleryFiltersActive(filters)) reply = yield* galleryPage(null, filters)
    else {
      yield rpc("state.publish", { entity_id: "gallery", state: withDismissed(filters) })
      olderGallery = null
      reply = { content: "Showing all images" }
    }
    galleryFilters = filters
    gallerySelection.clear()
    yield* publishGallerySelection()
    return reply
  }
  if (args.op === "gallery_clear") {
    gallerySelection.clear()
  } else if (args.op === "gallery_select") {
    const ordinal = integer(args.value, 1, Number.MAX_SAFE_INTEGER, "Image number")
    if (gallerySelection.has(ordinal)) gallerySelection.delete(ordinal)
    else {
      if (gallerySelection.size === 64) fail("Select up to 64 images")
      const image = yield* lookupImage(`#${ordinal}`)
      if (!image.mime.startsWith("image/")) fail("Select an image")
      gallerySelection.set(ordinal, image)
    }
  } else fail("Choose a gallery action")
  yield* publishGallerySelection()
  return { content: `${gallerySelection.size} selected` }
}

function* deleteImages(args, sessionUid = null) {
  if (!Array.isArray(args.ordinals) || !args.ordinals.length || args.ordinals.length > 64) fail("Select 1 to 64 images")
  const ordinals = [...new Set(args.ordinals.map(value => integer(value, 1, Number.MAX_SAFE_INTEGER, "Image number")))]
  const selectors = []
  const hashes = new Set()
  for (const ordinal of ordinals) {
    const image = yield* lookupImage(`#${ordinal}`, sessionUid)
    if (!image.mime.startsWith("image/")) fail("Select an image")
    if (image.pinned) fail("Kept images cannot be deleted. Unkeep them first.")
    selectors.push(sessionUid ? { ordinal, session_uid: sessionUid } : { ordinal })
    hashes.add(image.blob_hash)
  }
  const deletedOrdinals = new Set(ordinals)
  yield rpc("receipts.delete_attachments", { selectors })
  if (shownImage.some(row => row.ordinal != null ? deletedOrdinals.has(row.ordinal) : hashes.has(row.blob_hash))) {
    shownImage = []
    yield rpc("state.publish", { entity_id: "image", state: {} })
  }
  for (const ordinal of ordinals) gallerySelection.delete(ordinal)
  yield* publishGallerySelection()
  if (olderGallery) {
    olderGallery.images = olderGallery.images.filter(image => !ordinals.includes(image.meta.ordinal))
    if (olderGallery.live_count != null) olderGallery.total_count = olderGallery.live_count + olderGallery.images.length
    yield rpc("state.publish", { entity_id: "gallery", state: olderGallery })
  }
  return { content: `Deleted ${ordinals.length} ${ordinals.length === 1 ? "image" : "images"}` }
}

const HISTORICAL_CONFLICTS = ["prompt", "negative_prompt", "picks", "recipe", "adapters", "vary", "from_workbench"]
function* historicalItems(args, catalog, preview) {
  const replay = Boolean(args.replay_of)
  const mode = replay ? "replay_of" : "vary_of"
  const conflicts = HISTORICAL_CONFLICTS.filter(key => owns(args, key) && args[key] != null)
  if (conflicts.length) {
    fail(`${mode} keeps the image's settings, so it cannot take ${conflicts.join(", ")}. Leave ${conflicts.length === 1 ? "it" : "them"} out, or generate without ${mode}.`)
  }
  if (args.params != null) {
    const disallowed = Object.keys(args.params).filter(key =>
      args.params[key] != null && (replay || (key !== "count" && key !== "upscale")))
    if (disallowed.length) {
      fail(`${mode} keeps the image's settings, so it cannot override ${disallowed.join(", ")}. Leave ${disallowed.length === 1 ? "it" : "them"} out, or generate without ${mode}.`)
    }
  }
  const image = yield* lookupImage(args.replay_of ?? args.vary_of)
  const request = frozenRequest(image)
  const upscale = request.operation === "upscale"
  if (!replay && upscale) fail("Vary a generated image")
  if (replay && !upscale) seed(request.seed)
  const input = upscale ? image.provenance?.parent_blob_hash : undefined
  const parentRef = upscale
    ? (image.provenance?.parent_ordinal != null ? `#${image.provenance.parent_ordinal}` : input) : null
  const parent = parentRef ? yield* lookupImageOptional(parentRef) : null
  if (upscale && !parent) fail("Original image is unavailable")
  const images = replay ? 1 : count(args.params?.count ?? 4)
  const cells = Array.from({ length: images }, () => {
    const copy = replay ? { ...request } : { ...request, seed: preview ? undefined : randomSeed() }
    if (!replay && args.params && owns(args.params, "upscale")) {
      if (args.params.upscale) copy.post_processors = [{ type: "upscale", weights: args.params.upscale }]
      else delete copy.post_processors
    }
    // A replayed upscale is another upscale of the same parent, so it keeps that lineage.
    return { item: {
      request: copy, input_blob: input,
      provenance: upscale ? { ...image.provenance, frozen_request: copy, derivation: "upscale",
        parent_ordinal: image.provenance?.parent_ordinal ?? parent.ordinal ?? null }
        : { ...image.provenance, frozen_request: copy, parent_blob_hash: image.blob_hash,
          parent_ordinal: image.ordinal ?? null,
          derivation: replay ? "replay" : "vary", cell_label: image.provenance?.cell_label ?? null },
    } }
  })
  const issues = replayBlockers(image, catalog)
  return { cells, issues, summary: `${replay ? "Replay" : "Vary"} ${image.label}\n${choiceTree({
    name: image.provenance?.recipe_name,
  }, image.provenance?.picks ?? [])}` }
}
function planKey(item) {
  const { operation, model, prompt, negative_prompt, size, steps, cfg, sampler, scale, loras, post_processors } = item.request
  return JSON.stringify([operation, model, prompt, negative_prompt, size, steps, cfg, sampler, scale, loras, post_processors, item.input_blob])
}
function* planItems(generation) {
  const reports = []
  const seen = new Map()
  const issues = [...generation.issues]
  if (!issues.some(row => row.severity === "error")) {
    for (const { item } of generation.cells) {
      const key = planKey(item)
      if (!seen.has(key)) {
        const args = { request: item.request, input_blob: item.input_blob }
        const report = yield rpc("vf.image.plan", args)
        seen.set(key, report)
        issues.push(...(report.issues ?? []))
        if (!report.valid && !report.issues?.length) issues.push(issue("Image planning failed", "", "error"))
      }
      const report = seen.get(key)
      reports.push(report)
      const { width, height } = report.effective ?? {}
      if (width != null && height != null) item.provenance = { ...item.provenance, width, height }
    }
  }
  const unique = [...new Map(issues.map(note => [JSON.stringify(note), note])).values()]
  const peak = Math.max(0, ...reports.map(report => report.estimated_memory?.peak_bytes ?? 0))
  return { valid: !unique.some(note => note.severity === "error"), issues: unique, peak_bytes: peak, reports }
}
const MODIFY_CONFLICTS = ["recipe", "picks", "from_workbench"]
function* modifyItems(data, catalog, args, preview) {
  const conflicts = MODIFY_CONFLICTS.filter(key => owns(args, key) && args[key] != null)
  if (conflicts.length) {
    fail(`modify_of edits the image's settings, so it cannot take ${conflicts.join(", ")}. Leave ${conflicts.length === 1 ? "it" : "them"} out, or generate without modify_of.`)
  }
  const image = yield* lookupImage(args.modify_of)
  const base = frozenRequest(image)
  if (base.operation !== "generate") fail("Modify a generated image")
  const issues = replayBlockers(image, catalog)
  const params = args.params ?? {}
  const targetModelId = params.model ?? base.model
  const targetModel = models(catalog).find(model => model.id === targetModelId)
  const request = { ...base }
  delete request.seed
  if (owns(args, "prompt") && args.prompt != null) request.prompt = args.prompt
  if (owns(args, "negative_prompt")) request.negative_prompt = args.negative_prompt ?? undefined
  if (params.model != null) request.model = params.model
  if (params.size_mode != null || params.aspect != null || params.width != null || params.height != null || params.max_side != null) {
    request.size = imageSize(params, targetModel)
  }
  if (owns(params, "steps")) request.steps = params.steps == null ? undefined : integer(params.steps, 1, 0xffffffff, "Steps")
  if (owns(params, "cfg")) {
    if (params.cfg != null && !Number.isFinite(params.cfg)) fail("CFG must be a number")
    request.cfg = params.cfg ?? undefined
  }
  if (owns(params, "sampler")) request.sampler = params.sampler ?? undefined
  if (owns(params, "upscale")) {
    if (params.upscale) request.post_processors = [{ type: "upscale", weights: params.upscale }]
    else delete request.post_processors
  }
  if (Array.isArray(args.adapters)) {
    const loraMap = new Map((request.loras ?? []).map(layer => [fileName(layer.path), layer.scale]))
    for (const override of args.adapters) {
      const file = fileName(override.file)
      if (override.enabled === false || override.scale === 0) loraMap.delete(file)
      else {
        const defaultScale = profileFor(data, catalog, file, targetModelId).entry.default_scale ?? 1
        const scale = override.scale ?? loraMap.get(file) ?? defaultScale
        if (!Number.isFinite(scale)) fail(`Invalid scale for '${file}'`)
        loraMap.set(file, scale)
      }
    }
    request.loras = [...loraMap.entries()].map(([path, scale]) => ({ path, scale }))
  }
  const explicitSeed = params.seed != null ? seed(params.seed) : undefined
  const provBase = {
    ...image.provenance, parent_blob_hash: image.blob_hash,
    parent_ordinal: image.ordinal ?? null, source_ordinal: image.ordinal ?? null, derivation: "modify",
  }
  let cells
  let summary = `Modify ${image.label}\n${choiceTree({ name: image.provenance?.recipe_name }, image.provenance?.picks ?? [])}`
  if (args.vary) {
    const vary = args.vary
    if (!Array.isArray(vary.values) || vary.values.length < 2 || vary.values.length > MAX_IMAGES) fail("Compare needs 2 to 16 values")
    if (new Set(vary.values.map(value => JSON.stringify(value))).size !== vary.values.length) fail("Compare values must be distinct")
    const target = vary.target
    const isAdapter = typeof target === "string" && target.startsWith("adapter:")
    if (!isAdapter && !SWEEP_PARAMETERS.includes(target)) fail(`modify_of can vary ${SWEEP_PARAMETERS.join(", ")} or adapter:<file>`)
    const shared = target === "seed" ? undefined : explicitSeed ?? (preview ? undefined : randomSeed())
    const adapterFile = isAdapter ? fileName(target.slice(8)) : null
    cells = vary.values.map(value => {
      const cellReq = clone(request)
      if (shared != null) cellReq.seed = shared
      if (isAdapter) {
        if (!Number.isFinite(value)) fail("Adapter scale must be a number")
        const loras = (cellReq.loras ?? []).filter(layer => fileName(layer.path) !== adapterFile)
        if (value !== 0) loras.push({ path: adapterFile, scale: value })
        cellReq.loras = loras
      } else {
        if (target === "seed") cellReq.seed = seed(value)
        else if (target === "steps") cellReq.steps = integer(value, 1, 0xffffffff, "Steps")
        else if (target === "cfg") {
          if (!Number.isFinite(value)) fail("CFG must be a number")
          cellReq.cfg = value
        } else {
          cellReq[target] = text(value, target)
        }
      }
      const label = String(value)
      return { item: { request: cellReq, label, provenance: { ...provBase, frozen_request: cellReq, cell_label: label } } }
    })
    const seedNote = target === "seed" ? "" : shared == null ? " (seed random)" : ` (seed ${shared})`
    summary = `Modify ${image.label} · ${target === "cfg" ? "CFG" : target} × ${cells.length}${seedNote}`
  } else {
    const images = count(params.count ?? 1)
    cells = Array.from({ length: images }, (_, index) => {
      const value = explicitSeed == null
        ? (preview ? undefined : randomSeed())
        : (explicitSeed + index <= Number.MAX_SAFE_INTEGER ? explicitSeed + index : index - (Number.MAX_SAFE_INTEGER - explicitSeed) - 1)
      const cellReq = { ...request, seed: value }
      return { item: { request: cellReq, provenance: { ...provBase, frozen_request: cellReq, cell_label: image.provenance?.cell_label ?? null } } }
    })
  }
  return { cells, issues, summary }
}
function* generateOrPlan(data, catalog, args, planOnly) {
  const modes = ["replay_of", "vary_of", "modify_of"].filter(key => Boolean(args[key]))
  if (modes.length > 1) fail("Choose only one of replay_of, vary_of or modify_of")
  let generation
  if (args.replay_of || args.vary_of) {
    generation = yield* historicalItems(args, catalog, planOnly)
  } else if (args.modify_of) {
    generation = yield* modifyItems(data, catalog, args, planOnly)
  } else {
    const recipe = args.from_workbench ? activeRecipe(data) : recipeByName(data, args.recipe)
    let draft = args.from_workbench ? draftFor(data, recipe.id) : draftFor({ workbench: {} }, recipe.id)
    draft = {
      ...draft, mode: args.vary ? "compare" : draft.mode, vary: args.vary ?? draft.vary,
      run_positive: args.prompt ?? draft.run_positive, run_negative: args.negative_prompt ?? draft.run_negative,
      param_overrides: { ...draft.param_overrides, ...args.params },
      adapter_overrides: adapterOptions(draft.adapter_overrides, args.adapters),
    }
    draft = draftWithPicks(data, catalog, recipe, draft, args.picks)
    generation = generationItems(data, catalog, recipe, draft, Math.random, planOnly)
  }
  const report = yield* planItems(generation)
  if (planOnly) {
    const lines = [report.valid ? "Ready" : "Blocked", ...report.issues.map(note => note.message), generation.summary]
    if (!generation.summary.includes("(seed ") && generation.cells.some(cell => cell.item.request.operation !== "upscale")) {
      const seeds = generation.cells.map(cell => cell.item.request.seed)
      if (seeds.every(value => value == null)) lines.push("Seed: random")
      else if (seeds.every(value => value === seeds[0])) lines.push(`Seed: ${seeds[0]}`)
      else if (seeds.every(value => value != null)) lines.push(`Seed: ${seeds.join(", ")}`)
    }
    if (report.peak_bytes) lines.push(`Peak memory ${report.peak_bytes} bytes`)
    for (const { resolved, item } of generation.cells) {
      if (item.label) lines.push(item.label)
      if (resolved) {
        for (const row of resolved.build) {
          lines.push(`${"  ".repeat(row.depth)}${row.label} · ${row.channel === "negative" ? "Avoid: " : ""}${row.text}${row.deduped ? " (duplicate)" : ""}`)
        }
        for (const adapter of resolved.request.loras) lines.push(`  Adapter ${adapter.path} × ${adapter.scale}`)
      }
    }
    return { content: lines.join("\n") }
  }
  if (!report.valid) fail(report.issues.map(note => note.message).join("\n"))
  return backendTask(generation.cells.map(cell => cell.item), generation.summary)
}
function backendTask(items, summary) {
  const key = `studio-${Date.now()}-${nextSerial()}-${randomSeed()}`
  const title = summary.split("\n")[0]
  const { derivation } = items[0].provenance
  const groupTitle = derivation === "compare"
    ? title.replace(/ × \d+(?: \(seed \d+\))?$/, "")
    : derivation === "upscale" ? title.replace(/ \d+×$/, "") : title
  const count = items.length
  const sharedSeed = items[0].request.seed
  const groupMeta = [
    derivation === "compare" ? `${count} values` : "",
    derivation === "upscale" ? `${items[0].provenance.upscale_scale ?? items[0].request.scale ?? 2}×`
      : sharedSeed != null && (count === 1 || items.every(item => item.request.seed === sharedSeed)) ? `seed ${sharedSeed}` : "",
  ]
  const DISPLAY_FIELDS = ["group", "group_meta", "cell_label", "recipe_name", "derivation"]
  for (const item of items) {
    item.provenance = { ...item.provenance, group: groupTitle, group_meta: groupMeta }
    const display = {}
    for (const field of DISPLAY_FIELDS) {
      if (item.provenance[field] != null) display[field] = item.provenance[field]
    }
    if (utf8Size(JSON.stringify(display)) > 1024) {
      for (const field of ["cell_label", "group", "recipe_name"]) {
        if (typeof display[field] === "string" && display[field].length > 120) display[field] = display[field].slice(0, 120)
      }
      if (utf8Size(JSON.stringify(display)) > 1024) delete display.group_meta
    }
    item.display = display
  }
  return { content: summary, backend_task: {
    service: "vf.image", endpoint_path: "/vf/v1/image-jobs",
    idempotency_key: key, items, summary_header: summary,
  } }
}
function* upscaleImage(args, sessionUid = null) {
  const hasSingle = owns(args, "image") && args.image != null
  const hasBatch = owns(args, "images") && args.images != null
  if (hasSingle && hasBatch) fail("Pass either image or images, not both")
  if (!hasSingle && !hasBatch) fail("Choose at least one image to upscale")
  if (hasBatch) {
    if (!Array.isArray(args.images) || !args.images.length) fail("Choose 1 to 16 images to upscale")
    if (args.images.length > MAX_IMAGES) fail("Upscale up to 16 images at a time")
  }
  const refs = hasBatch ? args.images : [args.image]
  if (args.scale != null && ![2, 4].includes(args.scale)) fail("Choose 2× or 4×")
  const images = []
  for (const ref of refs) {
    const image = yield* lookupImage(ref, sessionUid)
    if (!image.mime?.startsWith("image/")) fail(`'${ref}' is not an image`)
    images.push(image)
  }
  const items = images.map(image => {
    const request = { operation: "upscale", model: args.model, scale: args.scale }
    const source = image.provenance ?? {}
    const generated = source.frozen_request?.operation !== "upscale"
      && Boolean(image.result?.effective?.prompt ?? source.frozen_request?.prompt)
    return { request, input_blob: image.blob_hash, provenance: {
      ...source, frozen_request: request, parent_blob_hash: image.blob_hash, parent_ordinal: image.ordinal ?? null,
      origin_blob_hash: source.derivation === "upscale" ? source.origin_blob_hash ?? null : image.blob_hash,
      origin_ordinal: source.derivation === "upscale" ? source.origin_ordinal ?? null : image.ordinal ?? null,
      derivation: "upscale", origin_request: source.origin_request ?? (generated ? frozenRequest(image) : null),
    } }
  })
  const report = yield* planItems({ cells: items.map(item => ({ item })), issues: [] })
  if (!report.valid) fail(report.issues.map(note => note.message).join("\n"))
  for (let index = 0; index < items.length; index++) {
    const scale = args.scale ?? report.reports[index]?.effective?.scale ?? 2
    const originOrdinal = items[index].provenance.origin_ordinal
    const tag = originOrdinal != null ? `${scale}× of #${originOrdinal}` : `${scale}×`
    const base = images[index].provenance?.cell_label?.replace(/^[24]×(?: of #\d+)?(?: \/ )?/, "") || null
    items[index].provenance = { ...items[index].provenance, upscale_scale: scale, cell_label: base ? `${tag} / ${base}` : tag }
  }
  const title = images.length === 1
    ? `Upscale ${images[0].label}${args.scale ? ` ${args.scale}×` : ""}`
    : `Upscale ${images.length} images${args.scale ? ` ${args.scale}×` : ""}`
  return backendTask(items, title)
}

function issueActions(note) {
  if (note.action === false) return { ...note, action: null }
  if (note.action) return note
  if (note.pointer === "/loras") return { ...note, action: { op: "disable_adapters", label: "Turn off adapters" } }
  if (note.pointer === "/steps" || note.pointer === "/cfg" || note.pointer === "/sampler") {
    return { ...note, action: { op: "reset_param", field: note.pointer.slice(1), label: "Use model default" } }
  }
  return note
}
function usesLabel(count) { return count ? `${count} ${count === 1 ? "use" : "uses"}` : null }
function byText(a, b) { return a < b ? -1 : a > b ? 1 : 0 }
// Every adapter file on disk or with a profile, most referenced first. One refresh reads the same
// documents and catalog several times, so the last result is kept for those two values.
let adapterFilesMemo = null
function adapterFiles(data, catalog) {
  if (adapterFilesMemo?.data === data && adapterFilesMemo.catalog === catalog) return adapterFilesMemo.files
  const incomplete = catalog.loras_complete === false
  const counts = new Map()
  for (const collection of ["slots", "recipes", "workbench"]) for (const doc of Object.values(data[collection])) {
    eachBinding(doc.value, collection, file => counts.set(file, (counts.get(file) ?? 0) + 1))
  }
  const profiles = new Map(Object.values(data.adapters).map(doc => [doc.value.file, doc.value]))
  const byFile = new Map()
  for (const row of catalog.loras) {
    const file = fileName(row.name ?? row.file)
    const list = byFile.get(file)
    if (list) list.push(row)
    else byFile.set(file, [row])
  }
  const allFiles = [...new Set([
    ...byFile.keys(), ...Object.values(data.adapters).map(doc => doc.value.file),
  ])]
  const files = []
  for (const file of allFiles) {
    const rows = byFile.get(file) ?? []
    const multi = rows.length > 1 && new Set(rows.map(row => row.model ?? "")).size > 1
    const entries = multi ? rows : [rows[0] ?? null]
    for (const adapter of entries) {
      const { entry } = profileOf(file, profiles.get(file), adapter)
      const references = counts.get(file) ?? 0
      const relink = !adapter && !incomplete && entry.last_seen_sha256
        && catalog.loras.find(row => row.sha256 === entry.last_seen_sha256)
      const model = adapter?.model ?? null
      const baseKey = entry.id ?? file
      const key = multi && model ? `${baseKey}@${model}` : baseKey
      const route = multi && model ? `adapter:${model}:${file}` : `adapter:${file}`
      const label = multi && model ? `${entry.label} (${model})` : entry.label
      const file_title = multi && model ? `${file} (${model})` : file
      files.push({
        file, key, route, label, profile_label: entry.label, file_title, on_disk: Boolean(adapter), references,
        uses: usesLabel(references), registered: entry.id != null, missing: !adapter && !incomplete,
        scale: entry.default_scale ?? 1, groups: entry.prompt_sets.map(set => set.label).join(", "),
        checksum_changed: Boolean(adapter && entry.last_seen_sha256 && entry.last_seen_sha256 !== adapter.sha256),
        relink: relink ? relink.name ?? relink.file : null, checksum: adapter?.sha256,
        bytes: adapter?.bytes, model, trigger_words: adapter?.trigger_words?.join(", "),
      })
    }
  }
  files.sort((a, b) => b.references - a.references || byText(a.label, b.label) || byText(a.file, b.file) || byText(a.model ?? "", b.model ?? ""))
  adapterFilesMemo = { data, catalog, files }
  return files
}
// The choice menu searches label, value and badge, so one list serves every adapter picker.
function adapterChoices(files, catalog, model) {
  const usable = new Set(catalog.loras.filter(row => !model || !row.model || row.model === model).map(row => fileName(row.name ?? row.file)))
  const seen = new Set()
  const out = []
  for (const row of files) {
    if (!usable.has(row.file) || seen.has(row.file)) continue
    seen.add(row.file)
    out.push({ value: row.file, label: row.profile_label ?? row.label, badge: row.uses ?? undefined })
  }
  return out
}
function adapterRow(file, rowKind, fields) {
  return { file, key: `${file}:${rowKind}`, row_kind: rowKind, ...fields }
}

function modelLabel(model) { return model?.display_name ?? model?.name ?? model?.id }
function cfgText(value) { return Number.isInteger(value) ? value.toFixed(1) : String(value) }
// Pixels for each aspect preset, as the image backend rounds them.
function sizePresets(caps, params) {
  const multiple = Math.max(1, caps.size_multiple ?? 1)
  const side = params.max_side ?? 1024
  return (caps.aspect_presets ?? ["1:1", "4:3", "3:4", "16:9", "9:16"]).map(aspect => {
    const [num, den] = aspect.split(":").map(Number)
    const [width, height] = num >= den ? [side, Math.floor(side * den / num)] : [Math.floor(side * num / den), side]
    return { value: aspect, width: Math.floor(width / multiple) * multiple, height: Math.floor(height / multiple) * multiple }
  })
}
function modelControls(catalog, resolved, draft, effective, defaultModel) {
  const caps = resolved.model?.image_capabilities ?? {}
  const params = resolved.params
  const choice = value => ({ value, label: value })
  const configured = models(catalog)
  const steps = effective?.steps ?? caps.steps?.fixed ?? params.steps ?? caps.steps?.default
  const cfg = effective?.cfg ?? params.cfg ?? caps.cfg?.default
  const sampler = effective?.sampler ?? params.sampler ?? caps.samplers?.[0]
  const presets = sizePresets(caps, params)
  const pixels = ["pixels", "custom"].includes(params.size_mode) || (params.size_mode == null && (params.width != null || params.height != null))
  const width = params.width ?? resolved.model?.defaults?.width ?? 1024
  const height = params.height ?? resolved.model?.defaults?.height ?? 1024
  const preset = pixels ? presets.find(row => row.width === width && row.height === height) : null
  return {
    options: [{ value: "", label: defaultModel ? `Default · ${modelLabel(defaultModel)}` : "Default" },
      ...configured.map(model => ({ value: model.id, label: modelLabel(model) }))],
    single_model: configured.length === 1 ? modelLabel(configured[0]) : null,
    upscale_options: [{ value: "", label: "Off" }, ...models(catalog, "upscale").map(model => ({ value: model.id, label: modelLabel(model) }))],
    sampler_options: (caps.samplers ?? []).map(choice), aspect_options: [...presets.map(row => ({ value: row.value, label: `${row.value} · ${row.width} × ${row.height}` })), choice("Custom")],
    size: effective?.width && effective?.height ? `${effective.width} × ${effective.height}` : "",
    // Stored pixels name their preset. A size chosen as Custom stays Custom while it is edited.
    size_choice: draft.param_overrides?.size_mode === "custom" ? "Custom" : pixels ? preset?.value ?? "Custom" : params.aspect ?? "1:1",
    seed_mode: params.seed_policy === "fixed" || params.seed_policy !== "random" && params.seed != null ? "fixed" : "random",
    sampling_summary: [steps != null ? `${steps} steps` : null,
      cfg != null ? `CFG ${cfgText(cfg)}` : null, sampler].filter(Boolean).join(", "),
    supports_negative: caps.supports_negative_prompt !== false, supports_loras: caps.supports_loras !== false,
    has_cfg: caps.cfg != null && caps.cfg.min !== caps.cfg.max, has_steps: caps.steps?.fixed == null,
    has_sampler: (caps.samplers ?? []).length > 1, fixed_steps: caps.steps?.fixed,
    steps_default: caps.steps?.default, cfg_default: caps.cfg?.default == null ? null : cfgText(caps.cfg.default), sampler_default: caps.samplers?.[0],
    selected: draft.param_overrides?.model ?? "",
    active: resolved.request.model ?? "Default",
    params: { count: 1, size_mode: params.width != null || params.height != null ? "pixels" : "aspect", ...params, upscale: params.upscale ?? "" },
  }
}
function* workbenchProjection(data, catalog) {
  const recipe = activeRecipe(data)
  const draft = draftFor(data, recipe.id)
  let resolved
  let report
  let length = 0
  try {
    resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
    const generated = generationItems(data, catalog, recipe, draft, Math.random, true)
    length = generated.cells.length
    report = yield* planItems(generated)
  } catch (error) {
    report = { valid: false, reports: [], issues: [issue(error.message, "", "error")] }
    resolved ??= { request: {}, params: {}, active: [], adapters: [], slot_rows: [{ key: "prompt", row_kind: "prompt" }], build: [] }
  }
  let issues = report.issues.map(issueActions)
  if (catalog.error) issues = [issue(catalog.error, "", "error"), ...issues]
  const effective = report.reports[0]?.effective
  const defaultId = recipe.params?.model ?? recipe.model ?? models(catalog).find(model => model.default)?.id
    ?? (models(catalog).length === 1 ? models(catalog)[0].id : undefined)
  const controls = modelControls(catalog, resolved, draft, effective, models(catalog).find(model => model.id === defaultId))
  const choice = value => ({ value, label: value })
  const varyTargets = [
    ...resolved.active.filter(slot => !slot.pinned).map(slot => ({ value: slot.key, label: slot.path })),
    ...resolved.adapters.filter(adapter => adapter.enabled && adapter.scale !== 0)
      .map(adapter => ({ value: `adapter:${adapter.file}`, label: adapter.label })),
    ...SWEEP_PARAMETERS.map(parameter => ({ value: parameter, label: parameter === "cfg" ? "CFG" : parameter[0].toUpperCase() + parameter.slice(1) })),
  ]
  const selectedTarget = draft.vary?.target
  controls.vary_placeholder = selectedTarget === "prompt"
    ? "2 to 16 prompts separated by |"
    : "2 to 16 comma-separated values"
  const varyOptions = resolved.active.find(slot => slot.key === selectedTarget)?.options
    ?? (selectedTarget === "model" ? models(catalog).map(model => choice(model.id))
      : selectedTarget === "sampler" ? controls.sampler_options : [])
  const blockers = issues.filter(note => note.severity === "error")
  const blocked = blockers.length
  const showNotes = issues.length > 1 || issues.length === 1 && blockers[0]?.message !== EMPTY_PROMPT_MESSAGE
  const summary = blocked === 1 ? blockers[0].message : blocked > 1 ? `${blocked} problems`
    : `${length} ${length === 1 ? "image" : "images"}`
  const detail = [
    effective?.width && effective?.height ? `${effective.width} × ${effective.height}` : null,
    report.peak_bytes ? `${(report.peak_bytes / 1e9).toFixed(1)} GB peak` : null,
    effective?.prompt_tokens != null ? `${effective.prompt_tokens} tokens` : null,
  ].filter(Boolean)
  const adaptersModified = Object.keys(draft.adapter_overrides ?? {}).length > 0
  const adapterRows = resolved.adapters.flatMap(row => {
    const { file, label, enabled, scale, modified, sources, prompt_sets, active_sets } = row
    const rows = [adapterRow(file, "controls", { label, enabled, scale, modified })]
    if (sources.length) rows.push(adapterRow(file, "sources", {
      source_summary: sources.map(source => source.label.replaceAll(" · ", " / ")).join(", "),
    }))
    if (prompt_sets.length) rows.push(adapterRow(file, "words", {
      active_sets, set_options: prompt_sets.map(set => ({ value: set.id, label: set.label })),
    }))
    return rows
  })
  return {
    recipe_id: recipe.id ?? "-untitled", recipe_name: recipe.name,
    modified: Object.keys(draft.picks ?? {}).length > 0 || Object.keys(draft.param_overrides ?? {}).length > 0
      || adaptersModified,
    adapters_modified: adaptersModified,
    draft: {
      mode: draft.mode, locked_from_image: draft.locked_from_image,
      run_positive: draft.run_positive, run_negative: draft.run_negative,
      param_overrides: draft.param_overrides, vary: draft.vary,
    },
    controls, adapter_rows: adapterRows,
    gallery_recipes: [{ value: "", label: "All recipes" }, ...documents(data, "recipes").map(row => ({ value: row.id, label: row.label }))],
    gallery_models: [{ value: "", label: "All models" }, ...models(catalog).map(model => ({ value: model.id, label: modelLabel(model) }))],
    gallery_adapters: [{ value: "", label: "All adapters" }, ...[...new Map(adapterFiles(data, catalog).map(row => [row.file, { value: row.file, label: row.profile_label ?? row.label }])).values()]],
    catalog_incomplete: catalog.loras_complete === false,
    recipes: [{ value: "-untitled", label: "Untitled" }, ...documents(data, "recipes").map(row => ({ value: row.id, label: row.label }))],
    adapter_options: adapterChoices(adapterFiles(data, catalog), catalog, resolved.request.model),
    slot_rows: resolved.slot_rows, build: resolved.build.map((row, index) => ({
      ...row, key: `word-${index}`, badge: row.badge ?? (row.deduped ? "duplicate" : row.pinned ? "pinned" : null),
    })),
    positive: resolved.request.prompt, negative: resolved.request.negative_prompt,
    vary_targets: varyTargets, vary_options: varyOptions, vary_values: draft.vary?.values?.map(String) ?? [],
    vary_text: draft.vary?.values?.join(selectedTarget === "prompt" ? " | " : ", ") ?? "",
    compare_count: draft.vary?.values?.length ? `${draft.vary.values.length} images` : "",
    compare_seed: selectedTarget !== "seed" ? resolved.request.seed ?? draft.compare_seed : null,
    build_summary: [effective?.prompt_tokens != null ? `${effective.prompt_tokens} tokens` : null,
      `${resolved.build.length} parts`].filter(Boolean).join("    "),
    adapters_summary: resolved.adapters.filter(row => row.enabled).map(row => `${row.label}  ${row.scale}`).join(", "),
    fixed_message: controls.fixed_steps == null ? null : `Fixed at ${controls.fixed_steps} steps`,
    summary, detail, issues, show_notes: showNotes, ready: report.valid && !catalog.error, length,
    generate_label: `Generate${length > 1 ? ` ${length}` : ""}`, primary_issue: issues[0] ?? null,
  }
}
function libraryProjection(data, catalog) {
  const countLabel = (count, unit) => `${count} ${unit}${count === 1 ? "" : "s"}`
  const files = adapterFiles(data, catalog)
  return {
    recipes: documents(data, "recipes").map(({ id, label, doc: { value } }) => ({
      key: id, route: `recipe:${id}`, label, model: modelLabel(models(catalog).find(model => model.id === value.model)) ?? value.model ?? "Default",
      count: countLabel(value.slots.length, "slot"),
      positive: value.prefix.positive ?? "", negative: value.prefix.negative ?? "", suffix: value.suffix_positive ?? "",
      slots: value.slots.map(mount => mount.label ?? data.slots[mount.slot_id]?.value.label ?? mount.slot_id).join(", "),
    })),
    slots: documents(data, "slots").filter(row => row.doc.value.shared).map(({ id, label, doc: { value } }) => ({
      key: id, route: `slot:${id}`, label, count: countLabel(value.items.length, "item"),
      selection: value.selection === "multi" ? "Multiple" : "Single",
      items: value.items.map(item => ({ key: `${id}=${item.id}`, label: item.label })),
    })),
    all_items: Object.values(data.slots).flatMap(({ value: slot }) => slot.items.map(item => ({
      key: `${slot.id}=${item.id}`, label: item.label, positive: item.positive ?? "", negative: item.negative ?? "",
    }))),
    // The sidebar lists the adapters this library uses or has a profile for. All files lists the rest.
    adapters: files.filter(row => row.references > 0 || row.registered),
    files: [...files].sort((a, b) => byText(a.file_title, b.file_title)).map(({ file, key, route, uses, file_title }) => (
      file_title !== file ? { file, key, route, uses, file_title } : { file, route, uses }
    )),
    adapter_total: files.length,
    catalog_incomplete: catalog.loras_complete === false,
  }
}
function changeText(payload) {
  return (payload.diff_lines ?? []).filter(line => !line.startsWith("~ ")).join("\n").replaceAll(" · ", ": ")
}

function* refreshViews() {
  const data = yield* assets()
  const catalog = yield* imageCatalog(true)
  const workbench = yield* workbenchProjection(data, catalog)
  yield rpc("state.publish", { entity_id: "workbench", state: workbench })
  yield rpc("state.publish", { entity_id: "library", state: libraryProjection(data, catalog) })
  const records = yield* readRecords()
  const undone = new Set(records.filter(row => row.payload.type === "undone").map(row => row.payload.undone_of))
  const changes = records.filter(row => row.payload.type === "change").map(row => ({
    id: row.id, path: row.payload.path, caller: row.payload.caller === "ui" ? "You" : "Agent",
    diff: changeText(row.payload),
    undo_available: !row.payload.undo_unavailable && !undone.has(row.id), undone: undone.has(row.id),
  }))
  yield rpc("state.publish", { entity_id: "changes", state: changes })
  syncDismissed(data)
  if (galleryDismissed.size > 0) {
    const state = withDismissed(olderGallery ?? galleryFilters)
    if (olderGallery) olderGallery = state
    yield rpc("state.publish", { entity_id: "gallery", state })
  }
  if (!autoSelect && shownDetail) {
    try { yield* detail(data, shownDetail, catalog) } catch (error) {
      if (!isMissingAsset(error)) throw error
      shownDetail = null
      autoSelect = !selectedChange
    }
  }
  if (autoSelect) yield* selectDefault(data, changes, catalog)
}
// Two-column Library opens on the recipe loaded in Create, else the first recipe, else Recent changes.
// The flag lets a single column ignore it, so a phone does not open a page by itself.
function* selectDefault(data, changes, catalog) {
  const active = data.workbench.active?.value?.recipe_id
  const recipe = active != null && data.recipes[active] ? active : documents(data, "recipes")[0]?.id
  if (recipe != null) return yield* detail(data, { target: "recipe", path: recipe, auto: true }, catalog)
  shownDetail = null
  adapterLookup = null
  selectedChange = changes.length > 0
  yield rpc("state.publish", { entity_id: "detail", state: {} })
  yield rpc("state.publish", { entity_id: "change", state: selectedChange ? { recent: true, auto: true } : {} })
}
function* keepImages(args, sessionUid = null) {
  if (!Array.isArray(args.images) || !args.images.length) fail("Choose at least one image")
  if (typeof args.keep !== "boolean") fail("Keep must be true or false")
  const images = []
  for (const reference of args.images) images.push(yield* lookupImage(reference, sessionUid))
  for (const image of images) yield rpc("blobs.pin", { blob_hash: image.blob_hash, pinned: args.keep })
  const hashes = new Set(images.map(image => image.blob_hash))
  const selected = [...gallerySelection.values()].filter(image => hashes.has(image.blob_hash))
  for (const image of selected) image.pinned = args.keep
  if (selected.length) yield* publishGallerySelection()
  if (galleryFilters.kept) yield* galleryPage()
  else if (olderGallery?.images.some(image => hashes.has(image.blob_hash))) {
    for (const image of olderGallery.images) if (hashes.has(image.blob_hash)) image.pinned = args.keep
    yield rpc("state.publish", { entity_id: "gallery", state: olderGallery })
  }
  return { content: images.map(image => `${image.label} ${args.keep ? "kept" : "unkept"}`).join("\n") }
}

function* saveTool(data, args, caller, options = {}) {
  if (args.target === "keep") return yield* keepImages(args)
  if (args.target === "undo") return yield* undoChange(data, args.change_id, caller)
  const mutation = new Mutation(data)
  let change
  switch (args.target) {
    case "recipe": change = saveRecipe(mutation, args, options); break
    case "item": change = saveItem(mutation, args, options); break
    case "slot": {
      const input = args.slot ?? {}
      const row = findOrCreate(data, args.path, "slots", input.label)
      writeSlot(mutation, row.id, input, row.doc?.value)
      change = { path: row.path, lines: [`${row.doc ? "~" : "+"} ${row.path}`] }
      break
    }
    case "adapter": change = saveAdapter(mutation, yield* imageCatalog(), args); break
    default: fail("Choose a recipe, slot, item, adapter, image or change")
  }
  if (args.target === "item" || args.target === "recipe") pruneRemovedMountPaths(mutation, change.lines)
  checkGraph(data)
  change.lines = diffLines(mutation, change)
  return yield* commit(mutation, change, caller)
}
function imageSummaryFields(image) {
  const result = image.result ?? {}
  const effective = result.effective ?? {}
  const saved = image.provenance?.frozen_request ?? {}
  const width = image.width ?? effective.width ?? result.width
  const height = image.height ?? effective.height ?? result.height
  const loras = image.provenance?.adapters?.length
    ? image.provenance.adapters.map(layer => `${layer.name ?? layer.path} × ${layer.scale}`)
    : (result.loras?.length ? result.loras : (saved.loras ?? [])).map(layer => `${layer.name ?? layer.path} × ${layer.scale}`)
  return {
    model: effective.model ?? saved.model ?? null,
    size: width && height ? `${width}x${height}` : null,
    seed: result.seed ?? effective.seed ?? saved.seed ?? null,
    steps: effective.steps ?? saved.steps ?? null,
    cfg: effective.cfg ?? saved.cfg ?? null,
    sampler: effective.sampler ?? saved.sampler ?? null,
    prompt: effective.prompt ?? saved.prompt ?? "",
    negative_prompt: effective.negative_prompt ?? saved.negative_prompt ?? "",
    adapters: loras.length ? loras.join(", ") : "none",
    recipe: image.provenance?.recipe_name ?? "Untitled",
    derivation: image.provenance?.derivation ?? "single",
    kept: Boolean(image.pinned),
  }
}
const DIFF_FIELDS = ["model", "size", "seed", "steps", "cfg", "sampler", "prompt", "negative_prompt", "adapters", "recipe"]
function* readImages(args, sessionUid) {
  let compareRefs = Array.isArray(args.images) ? args.images : null
  if (!compareRefs && typeof args.path === "string" && /[\s,]/.test(args.path.trim())) {
    const parts = args.path.trim().split(/[\s,]+/).filter(Boolean)
    if (parts.length >= 2) compareRefs = parts
  }
  if (compareRefs) {
    if (compareRefs.length < 2 || compareRefs.length > 4) fail("Compare 2 to 4 images")
    const images = []
    for (const ref of compareRefs) images.push(yield* lookupImage(ref))
    const rows = images.map(image => ({ label: image.label, fields: imageSummaryFields(image) }))
    const lines = [`Compare ${rows.map(row => row.label).join(" vs ")}`]
    const sameFields = []
    let diffCount = 0
    for (const field of DIFF_FIELDS) {
      const values = rows.map(row => row.fields[field] == null || row.fields[field] === "" ? "none" : String(row.fields[field]))
      if (values.every(value => value === values[0])) {
        if (values[0] !== "none") sameFields.push(`${field}=${values[0]}`)
      } else {
        diffCount++
        lines.push(`${field}: ${rows.map((row, i) => `${row.label}=${values[i]}`).join(" | ")}`)
      }
    }
    if (!diffCount) lines.push("No parameter differences")
    if (sameFields.length) lines.push(`Same: ${sameFields.join(", ")}`)
    return { content: lines.join("\n") }
  }
  if (args.path) {
    const image = yield* lookupImage(args.path.trim())
    const fields = imageSummaryFields(image)
    const lines = [
      `${image.label} · ${fields.recipe}${fields.model ? ` · ${fields.model}` : ""}${fields.size ? ` · ${fields.size}` : ""}`,
      `derivation: ${fields.derivation} · kept: ${fields.kept ? "yes" : "no"}`,
    ]
    const sampling = [
      fields.seed != null ? `seed ${fields.seed}` : null,
      fields.steps != null ? `steps ${fields.steps}` : null,
      fields.cfg != null ? `cfg ${fields.cfg}` : null,
      fields.sampler ? `sampler ${fields.sampler}` : null,
    ].filter(Boolean)
    if (sampling.length) lines.push(sampling.join(" · "))
    if (fields.adapters !== "none") lines.push(`adapters: ${fields.adapters}`)
    if (fields.prompt) lines.push(`prompt: ${fields.prompt}`)
    if (fields.negative_prompt) lines.push(`negative_prompt: ${fields.negative_prompt}`)
    return { content: lines.join("\n") }
  }
  if (typeof sessionUid !== "string" || !sessionUid.trim()) fail("Listing images requires an active chat session")
  const limit = 20
  let cursor = {}
  const lines = []
  scan: for (let page = 0; page < 4; page++) {
    const { receipts } = yield rpc("receipts.list", { ...cursor, with_attachments: true, session_uid: sessionUid, limit: 64 })
    for (const row of receipts) {
      for (const item of row.attachments) {
        if (!item.mime?.startsWith("image/")) continue
        if (!imageMatchesQuery(item, args.query)) continue
        const meta = item.meta ?? {}
        const effective = meta.result?.effective ?? {}
        const saved = meta.provenance?.frozen_request ?? {}
        const seedVal = meta.result?.seed ?? effective.seed ?? saved.seed
        const parts = [
          meta.ordinal != null ? `#${meta.ordinal}` : item.blob_hash.slice(0, 8),
          meta.provenance?.recipe_name ?? "Untitled",
          effective.model ?? saved.model,
          seedVal != null ? `seed ${seedVal}` : null,
          item.pinned ? "kept" : null,
        ].filter(Boolean)
        lines.push(parts.join(" · "))
        if (lines.length >= limit) break scan
      }
      cursor = { before_ms: row.created_ms, before_node_id: row.call_node_id }
    }
    if (receipts.length < 64) break
  }
  return { content: lines.join("\n") || "No images found" }
}
function* readTool(data, args, sessionUid = null) {
  const section = args.section ?? "overview"
  if (section === "images" || (section === "overview" && (Array.isArray(args.images)
    || (typeof args.path === "string" && args.path.trim().startsWith("#"))))) {
    return yield* readImages(args, sessionUid)
  }
  if (section === "delete_preview") {
    const mutation = new Mutation(data)
    const target = args.path
    const recipe = activeRecipe(data)
    const choices = [
      ...targetPaths(data, recipe, "slot"), ...targetPaths(data, recipe, "item"),
      ...documents(data, "recipes").map(row => ({ ...row, type: "recipe" })),
    ]
    const row = args.target ? { type: args.target } : choose(target, choices, "asset")
    const change = deleteAsset(mutation, { target: row.type, path: target })
    const count = yield* imageCount()
    let preflight = "Undo available"
    try {
      checkDocBatch(mutation.operations(), "Deletion")
      checkUndoSnapshot(mutation, change)
    } catch (error) {
      preflight = `Deletion blocked. ${error.message}`
    }
    return { content: [...change.lines, `${count} historical images unchanged`, preflight].join("\n") }
  }
  const catalog = ["overview", "adapters", "models", "workbench"].includes(section) ? yield* imageCatalog(true) : null
  const depth = args.depth == null ? MAX_SLOT_DEPTH : integer(args.depth, 1, MAX_SLOT_DEPTH, "Depth")
  let lines = []
  if (section === "overview") lines = [
    `${Object.keys(data.recipes).length} recipes`, `${Object.keys(data.slots).length} slots`,
    `${catalog.loras.length} adapter files`, `${models(catalog).length} image models`,
  ]
  if (section === "recipes") {
    const recipes = args.path ? [recipeByName(data, args.path)] : documents(data, "recipes").map(row => row.doc.value)
    for (const recipe of recipes) {
      lines.push(`${recipe.name} (${recipe.id})${recipe.model ? ` · ${recipe.model}` : ""}`)
      for (const mount of recipe.slots) lines.push(`  ${mount.label ?? data.slots[mount.slot_id]?.value.label ?? mount.slot_id}${mount.pinned ? " · pinned" : ""}`)
    }
  }
  if (section === "slots" || args.path && section === "overview") {
    let entries = itemPaths(data)
    if (args.path) {
      let row
      try { row = assetPath(data, args.path, "item", activeRecipe(data)) } catch (error) {
        if (error.message.startsWith("Ambiguous")) throw error
        row = assetPath(data, args.path, "slot", activeRecipe(data))
      }
      entries = [row, ...entries.filter(entry => entry.key.startsWith(`${row.key}/`) || !row.item && entry.key.startsWith(`${row.key}=`))]
        .filter((entry, index, rows) => rows.findIndex(row => row.key === entry.key) === index)
    }
    for (const entry of entries) {
      const indent = (entry.key.match(/[/=]/g) ?? []).length
      if (Math.floor(indent / 2) >= depth) continue
      const words = entry.item ? [entry.item.positive, entry.item.negative].filter(Boolean).join(" / avoid ") : ""
      lines.push(`${"  ".repeat(indent)}${entry.label} (${entry.id})${words ? ` · ${words}` : ""}`)
    }
  }
  if (section === "adapters") {
    let rows = adapterFiles(data, catalog)
    if (args.path) rows = [choose(args.path, rows.map(row => ({ ...row, id: row.key, path: row.label, aliases: [row.file] })), "adapter")]
    for (const row of rows) {
      lines.push(`${row.label} (${row.file})${row.missing ? " · missing" : ""}`)
      for (const group of profileFor(data, catalog, row.file).entry.prompt_sets) lines.push(`  ${group.label} · ${group.positive ?? ""}`)
    }
  }
  if (section === "models") lines = catalog.models.map(model => {
    const caps = model.image_capabilities ?? {}
    return `${model.id} · ${model.kind}${caps.steps?.fixed != null ? ` · fixed ${caps.steps.fixed} steps` : ""}`
  })
  if (section === "changes") {
    const entries = yield* readRecords()
    const undone = new Set(entries.map(row => row.payload.undone_of))
    lines = entries.filter(row => row.payload.type === "change").flatMap(row =>
      [`#${row.id} · ${row.payload.path}${undone.has(row.id) ? " · undone" : ""}`, ...row.payload.diff_lines])
  }
  if (section === "workbench") {
    const recipe = activeRecipe(data)
    const draft = draftFor(data, recipe.id)
    const resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
    lines = [choiceTree(recipe, resolved.picks), resolved.request.prompt]
  }
  if (args.query) lines = lines.filter(line => line.toLowerCase().includes(args.query.toLowerCase()))
  return { content: lines.join("\n") || "No matches" }
}

const PARAMS = new Set(["model", "aspect", "size_mode", "max_side", "width", "height", "steps", "cfg", "sampler", "upscale", "seed", "seed_policy", "count"])
function setDraftParam(draft, field, value) {
  if (!PARAMS.has(field)) fail(`Unknown setting '${field}'`)
  if (value == null || value === "") delete draft.param_overrides[field]
  else {
    if (field === "seed") { seed(value); draft.param_overrides.seed_policy = "fixed" }
    if (field === "count") count(value)
    if (["width", "height", "max_side", "steps"].includes(field)) integer(value, 1, 0xffffffff, field)
    if (field === "cfg" && !Number.isFinite(value)) fail("CFG must be a number")
    draft.param_overrides[field] = value
  }
  if (field === "size_mode" && value === "aspect") {
    delete draft.param_overrides.width
    delete draft.param_overrides.height
  }
  if (field === "model") for (const key of ["steps", "cfg", "sampler"]) delete draft.param_overrides[key]
}

function imageRows(data, image) {
  const rows = []
  for (const entry of image.provenance?.picks ?? []) {
    const slot = data.slots[entry.slot_id]?.value
    const warnings = []
    for (const chosen of entry.items) {
      const current = slot?.items.find(item => item.id === chosen.id)
      if (!current) warnings.push(`${chosen.label} deleted since ${image.label}`)
      else if (!same(payloadOf(current), payloadOf(chosen.payload))) warnings.push(`${chosen.label} changed since ${image.label}`)
    }
    rows.push({
      key: entry.path, label: entry.slot_label, value: entry.selection_label ?? (entry.items.map(item => item.label).join(", ") || "None"),
      depth: entry.depth, badge: entry.pinned ? "pinned" : null, note: warnings.join(". "),
    })
  }
  return rows
}
// Read-only view tracking for Library detail redraws. Write paths never read this.
let shownDetail = null
let shownImage = []
let selectedChange = false
let autoSelect = true
let adapterLookup = null
const SHA256_RE = /^[0-9a-f]{64}$/i
const B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
function validSha256(value) {
  return typeof value === "string" && SHA256_RE.test(value) ? value.toLowerCase() : null
}
function cleanCivitaiText(value, maxLen = 200) {
  if (typeof value !== "string") return null
  const filtered = Array.from(value, ch => {
    const cp = ch.codePointAt(0)
    return cp >= 0xd800 && cp <= 0xdfff ? "" : ch
  }).join("")
  const cleaned = filtered
    .replace(/[\u0000-\u001f\u007f-\u009f]+/gu, " ")
    .replace(/[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u{e0000}-\u{e007f}]+/gu, "")
    .replace(/\s+/gu, " ")
    .trim()
  if (!cleaned) return null
  const chars = Array.from(cleaned)
  return (chars.length > maxLen ? chars.slice(0, maxLen).join("") : cleaned).trim() || null
}
function decodeBase64Utf8(input, maxBytes = 512 * 1024) {
  if (typeof input !== "string") return null
  const clean = input.replace(/\s+/g, "")
  if (!clean) return ""
  if (clean.length % 4 !== 0 || clean.length * 3 > maxBytes * 4 + 8) return null
  const bytes = []
  for (let i = 0; i < clean.length; i += 4) {
    const a = B64_CHARS.indexOf(clean[i])
    const b = B64_CHARS.indexOf(clean[i + 1])
    const c = clean[i + 2] === "=" ? -2 : B64_CHARS.indexOf(clean[i + 2])
    const d = clean[i + 3] === "=" ? -2 : B64_CHARS.indexOf(clean[i + 3])
    if (a < 0 || b < 0 || c === -1 || d === -1 || (c === -2 && d !== -2)) return null
    if ((c === -2 || d === -2) && i + 4 < clean.length) return null
    bytes.push((a << 2) | (b >> 4))
    if (c >= 0) bytes.push(((b & 15) << 4) | (c >> 2))
    if (d >= 0) bytes.push(((c & 3) << 6) | d)
    if (bytes.length > maxBytes) return null
  }
  let out = "", i = 0
  const cont = () => (i < bytes.length && (bytes[i] & 0xc0) === 0x80 ? bytes[i++] & 0x3f : -1)
  while (i < bytes.length) {
    const b0 = bytes[i++]
    if (b0 < 0x80) { out += String.fromCharCode(b0); continue }
    if (b0 >= 0xc2 && b0 <= 0xdf) {
      const b1 = cont()
      out += b1 >= 0 ? String.fromCharCode(((b0 & 0x1f) << 6) | b1) : "\ufffd"
    } else if (b0 >= 0xe0 && b0 <= 0xef) {
      const b1 = cont(), b2 = b1 >= 0 ? cont() : -1
      const cp = ((b0 & 0x0f) << 12) | (b1 << 6) | b2
      out += b2 >= 0 && cp >= 0x800 && (cp < 0xd800 || cp > 0xdfff) ? String.fromCharCode(cp) : "\ufffd"
    } else if (b0 >= 0xf0 && b0 <= 0xf4) {
      const b1 = cont(), b2 = b1 >= 0 ? cont() : -1, b3 = b2 >= 0 ? cont() : -1
      const cp = ((b0 & 0x07) << 18) | (b1 << 12) | (b2 << 6) | b3
      if (b3 >= 0 && cp >= 0x10000 && cp <= 0x10ffff) {
        const s = cp - 0x10000
        out += String.fromCharCode(0xd800 | (s >> 10), 0xdc00 | (s & 0x3ff))
      } else out += "\ufffd"
    } else out += "\ufffd"
  }
  return out
}
function civitaiErrorMessage(error) {
  const message = String(error?.message ?? error ?? "").toLowerCase()
  if (message.includes("denied") || message.includes("protected") || message.includes("rebinding")) {
    return "Network access to civitai.com is blocked."
  }
  if (message.includes("size_limit")) return "Civitai response was too large."
  if (message.includes("concurrency")) return "Too many network requests. Try again."
  if (message.includes("timeout") || message.includes("timed out")) return "Civitai lookup timed out. Try again."
  return "Civitai lookup failed. Check network access and try again."
}
function parseCivitaiResponse(response) {
  const status = Number(response?.status)
  if (status === 404) return { stage: "not_found", message: "No match found on Civitai for this checksum." }
  if (!Number.isFinite(status) || status < 200 || status >= 300) {
    return { stage: "error", message: status === 429 ? "Civitai rate limit reached. Try again later." : `Civitai returned HTTP ${Number.isFinite(status) ? status : "error"}.` }
  }
  const textBody = decodeBase64Utf8(response?.body_base64)
  if (textBody == null) return { stage: "error", message: "Civitai returned an unreadable response." }
  let parsed
  try { parsed = JSON.parse(textBody) } catch { return { stage: "error", message: "Civitai returned an unreadable response." } }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { stage: "error", message: "Civitai returned an unreadable response." }
  }
  const model_name = cleanCivitaiText(parsed.model?.name, 160)
  const version_name = cleanCivitaiText(parsed.name, 160)
  const base_model = cleanCivitaiText(parsed.baseModel, 80)
  const words = []
  const seen = new Set()
  if (Array.isArray(parsed.trainedWords)) {
    for (const item of parsed.trainedWords) {
      if (words.length >= 32) break
      const word = cleanCivitaiText(item, 200)
      if (!word) continue
      const key = word.toLowerCase()
      if (seen.has(key)) continue
      seen.add(key)
      words.push(word)
    }
  }
  const trigger_words = words.length ? words.join(", ") : null
  if (!model_name && !version_name && !base_model && !trigger_words) {
    return { stage: "not_found", message: "No match found on Civitai for this checksum." }
  }
  return { stage: "result", model_name, version_name, base_model, trigger_words, trained_words: words }
}
function resolveAdapterLibrary(data, catalog, path) {
  const files = adapterFiles(data, catalog)
  let library = files.find(item => item.key === path || item.route === `adapter:${path}`)
  let file = library?.file
  if (!file) {
    const { path: basePath, model: pathModel } = splitAdapterPath(catalog, path)
    let row
    try { row = assetPath(data, basePath, "adapter") } catch (error) {
      if (error.message.startsWith("Ambiguous")) throw error
    }
    file = row?.doc.value.file ?? basePath
    library = files.find(item => item.file === file && (!pathModel || item.model === pathModel))
      ?? files.find(item => item.file === file)
  }
  return { library, file }
}
function lookupMatchesAdapter(library, sha256) {
  return Boolean(adapterLookup && library && sha256
    && adapterLookup.file === library.file
    && (adapterLookup.model ?? null) === (library.model ?? null)
    && adapterLookup.sha256 === sha256)
}
function isMissingAsset(error) {
  return typeof error?.message === "string" && /^(Unknown |Missing |Slot '|Adapter '|Image ')/.test(error.message)
}
function* detail(data, args, catalog) {
  const { target, path } = args
  if (target !== "adapter" && target !== "image") adapterLookup = null
  let value
  if (target === "image") {
    const image = yield* lookupImage(path)
    catalog ??= yield* imageCatalog(true)
    const blockers = replayBlockers(image, catalog)
    const provenance = image.provenance ?? {}
    const upscale = provenance.derivation === "upscale"
    const { parent, origin } = upscale ? yield* resolveUpscaleLineage(image) : { parent: null, origin: image }
    const missing = upscale && !parent
    const notes = [...(missing ? ["Original image is unavailable"] : []), ...blockers.map(row => row.message)]
    shownImage = [image, parent, origin].filter(Boolean).map(row => ({ ordinal: row.ordinal ?? null, blob_hash: row.blob_hash }))
    value = { ...image, rows: imageRows(data, image), replay_note: notes.join("\n"),
      ref: image.ordinal != null ? `#${image.ordinal}` : image.blob_hash,
      replay_available: !notes.length && Boolean(provenance.frozen_request || image.result?.effective?.prompt),
      settings_available: Boolean(origin), parent_available: Boolean(parent), parent_hash: parent?.blob_hash ?? null,
      parent_ref: parent?.ordinal != null ? `#${parent.ordinal}` : parent?.blob_hash ?? null,
      parent_label: parent?.label ?? (!upscale ? null
        : provenance.parent_ordinal ? `#${provenance.parent_ordinal} unavailable` : "Unavailable"),
      upscale_scale: upscale ? provenance.upscale_scale ?? provenance.frozen_request?.scale ?? 2 : null,
    }
  } else if (target === "new_item") {
    const slot = assetPath(data, path, "slot")
    value = { target, path, label: `New item in ${slot.label}` }
  } else if (target === "adapter") {
    catalog ??= yield* imageCatalog(true)
    const { library, file } = resolveAdapterLibrary(data, catalog, path)
    const asset = profileFor(data, catalog, file, library?.model).entry
    const sha256 = library?.on_disk ? validSha256(library.checksum) : null
    if (!lookupMatchesAdapter(library, sha256)) adapterLookup = null
    const civitai = adapterLookup
      ? (adapterLookup.state.stage === "result"
        ? {
          ...adapterLookup.state,
          label_applied: Boolean(adapterLookup.state.model_name && asset.label === adapterLookup.state.model_name),
          triggers_applied: Boolean(adapterLookup.state.trigger_words && asset.prompt_sets.some(group => (group.positive ?? "").trim() === adapterLookup.state.trigger_words)),
        }
        : adapterLookup.state)
      : null
    value = { ...asset, ...library, target, path: asset.id ?? file, asset, label: library?.label ?? asset.label,
      profile_label: library?.profile_label ?? asset.label,
      groups: asset.prompt_sets.map(group => ({ value: group.id, label: group.label })),
      catalog_incomplete: catalog.loras_complete === false,
      civitai_eligible: Boolean(sha256),
      civitai,
    }
  } else {
    const row = assetPath(data, path, target, activeRecipe(data))
    const asset = row.item ?? row.doc.value
    const payload = target === "recipe" ? asset.prefix : asset
    const attached = payload?.loras ?? []
    const attachable = target === "recipe" || target === "item"
    if (attached.length || attachable) catalog ??= yield* imageCatalog(true)
    const adapterRows = attached.flatMap(({ file, scale, use_sets }) => {
      const { entry } = profileFor(data, catalog, file)
      const wordsMode = use_sets == null ? "default" : use_sets.length ? "custom" : "weights"
      const rows = [
        adapterRow(file, "controls", { label: entry.label ?? file, scale: scale ?? null }),
        adapterRow(file, "mode", { words_mode: wordsMode }),
      ]
      if (wordsMode === "custom") rows.push(adapterRow(file, "words", {
        active_sets: use_sets, set_options: entry.prompt_sets.map(set => ({ value: set.id, label: set.label })),
      }))
      return rows
    })
    const mounts = (asset.slots ?? []).map(mount => {
      const slot = data.slots[mount.slot_id]?.value
      const itemOptions = slot?.items.map(item => ({ label: item.label, value: item.id })) ?? []
      return {
        ...mount, label: mount.label ?? slot?.label ?? mount.slot_id, key: mountId(mount),
        summary: `${itemOptions.length} ${itemOptions.length === 1 ? "item" : "items"}`,
        item_labels: itemOptions.map(item => item.label).join(", "),
        path: `${row.key} / ${mountId(mount)}`,
        default: mount.default ?? slot?.default ?? [], none_label: mount.none_label ?? slot?.none_label ?? "None",
        allow_none: mount.allow_none ?? slot?.allow_none, options: itemOptions,
      }
    })
    const items = asset.items?.map((item, index) => ({
      id: item.id, label: item.label, index, previous: index - 1, next: index + 1, path: `${asset.id}=${item.id}`,
      last: index === asset.items.length - 1,
      subtitle: [...(item.slots ?? []).map(mount => data.slots[mount.slot_id]?.value.label ?? mount.slot_id),
        ...(item.loras ?? []).map(binding => binding.file)].join(", "),
    }))
    value = {
      target, path, label: row.label, asset, mounts, items, adapter_rows: adapterRows,
      key: row.key, used_in: target === "slot" ? mountedIn(data, row.id).join(", ") : "",
      shared_options: documents(data, "slots").filter(row => row.doc.value.shared)
        .map(row => ({ value: row.id, label: row.label })),
      title: target === "item" ? row.path : row.label,
      parent_slot: target === "item" ? row.doc.value.id : null,
      default_options: asset.items?.map(item => ({ label: item.label, value: item.id })) ?? [],
      adapter_options: attachable ? adapterChoices(adapterFiles(data, catalog), catalog, target === "recipe" ? asset.model : null) : null,
    }
  }
  if (target !== "image") {
    shownDetail = { target, path, auto: Boolean(args.auto) }
    autoSelect = Boolean(args.auto)
    value.auto = autoSelect
    if (selectedChange) {
      selectedChange = false
      yield rpc("state.publish", { entity_id: "change", state: {} })
    }
  }
  yield rpc("state.publish", { entity_id: target === "image" ? "image" : "detail", state: value })
  return { content: value.label }
}
function* editWorkbench(data, args, caller) {
  if (caller !== "ui") fail("Workbench actions are available from Image Studio")
  if (args.op === "open_change") {
    const { payload } = yield* findChange(integer(args.value, 1, Number.MAX_SAFE_INTEGER, "Change id"))
    const content = changeText(payload)
    shownDetail = null
    adapterLookup = null
    yield rpc("state.publish", { entity_id: "detail", state: {} })
    selectedChange = true
    autoSelect = false
    yield rpc("state.publish", { entity_id: "change", state: { title: payload.path, content } })
    return { content: payload.path }
  }
  if (args.op === "show_changes" || args.op === "show_files") {
    shownDetail = null
    adapterLookup = null
    selectedChange = true
    autoSelect = false
    yield rpc("state.publish", { entity_id: "detail", state: {} })
    yield rpc("state.publish", { entity_id: "change", state: args.op === "show_files" ? { files: true } : { recent: true } })
    return { content: args.op === "show_files" ? "All files" : "Recent changes" }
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
    if (args.op === "civitai_prepare") {
      adapterLookup = { file: library.file, model: library.model ?? null, sha256, state: { stage: "confirm" } }
      yield* detail(data, { target: "adapter", path: library.key }, catalog)
      return { content: "Confirm Civitai lookup" }
    }
    if (args.op === "civitai_lookup") {
      if (!lookupMatchesAdapter(library, sha256) || adapterLookup.state.stage !== "confirm") {
        fail("Confirm the Civitai lookup before sending this checksum")
      }
      let state
      try {
        const response = yield rpc("net.http", {
          url: `https://civitai.com/api/v1/model-versions/by-hash/${sha256}`,
          method: "GET",
          headers: [["Accept", "application/json"]],
        })
        state = parseCivitaiResponse(response)
      } catch (error) {
        state = { stage: "error", message: civitaiErrorMessage(error) }
      }
      adapterLookup = { file: library.file, model: library.model ?? null, sha256, state }
      yield* detail(data, { target: "adapter", path: library.key }, catalog)
      return { content: state.model_name ?? state.message ?? "Civitai lookup complete" }
    }
    if (!lookupMatchesAdapter(library, sha256) || adapterLookup.state.stage !== "result") {
      fail("Look up this adapter on Civitai first")
    }
    if (args.field === "label") {
      if (!adapterLookup.state.model_name) fail("No Civitai model name available")
      return yield* saveTool(data, { target: "adapter", path: library.key, adapter: { file: library.file, label: adapterLookup.state.model_name } }, caller)
    }
    if (args.field === "triggers") {
      if (!adapterLookup.state.trigger_words) fail("No Civitai trigger words available")
      const adapter = profileFor(data, catalog, library.file, library.model).entry
      if (adapter.prompt_sets.some(group => (group.positive ?? "").trim() === adapterLookup.state.trigger_words)) {
        yield* detail(data, { target: "adapter", path: library.key }, catalog)
        return { content: "Trigger words already added" }
      }
      const groups = [...adapter.prompt_sets]
      const id = freshId(slug("Civitai triggers"), candidate => groups.some(group => group.id === candidate))
      groups.push({ id, label: "Civitai triggers", positive: adapterLookup.state.trigger_words, negative: "" })
      return yield* saveTool(data, { target: "adapter", path: library.key, adapter: { file: library.file, prompt_sets: groups } }, caller)
    }
    fail("Choose a Civitai field to apply")
  }
  if (args.op === "open") return yield* detail(data, args.value)
  if (args.op === "keep_image") return yield* keepImages({ images: [args.image], keep: args.value })
  if (["edit_detail", "new_item", "edit_mount", "move_mount", "add_mount", "move_item", "new_group",
    "preview_set", "edit_group", "set_group_defaults", "attach_adapter", "edit_attached_adapter",
    "detach_adapter", "new_slot", "edit_prefix"].includes(args.op)) {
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
  if (args.op === "use_settings" || args.op === "save_as_recipe") {
    const image = yield* lineageSource(yield* lookupImage(args.image))
    const draft = settingsFromImage(data, image)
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
          positive: request.prompt, negative: request.negative_prompt ?? "",
          loras: request.loras?.map(layer => ({ file: layer.path, scale: layer.scale, use_sets: [] })) ?? [],
        },
      } })
      checkGraph(data)
      return yield* commit(mutation, { path: name, lines: [`+ ${name}`] }, caller)
    }
    mutation.set("workbench", "active", { schema: 1, recipe_id: draft.recipe_id })
    mutation.set("workbench", draftKey(draft.recipe_id), draft)
    return yield* commit(mutation, { lines: [`Loaded ${image.label}`] }, caller, false)
  }
  if (args.op === "switch") {
    const recipe = recipeByName(data, args.value)
    mutation.set("workbench", "active", { schema: 1, recipe_id: recipe.id })
    return yield* commit(mutation, { lines: [recipe.name] }, caller, false)
  }
  const recipe = activeRecipe(data)
  let draft = clone(draftFor(data, recipe.id))
  switch (args.op) {
    case "mode":
      if (!["single", "compare"].includes(args.value)) fail("Choose Single or Compare")
      draft.mode = args.value
      if (draft.mode === "compare") draft.compare_seed ??= randomSeed()
      break
    case "prompt":
    case "negative":
      if (typeof args.value !== "string") fail("Enter text")
      draft[args.op === "prompt" ? "run_positive" : "run_negative"] = args.value
      break
    case "set_pick": {
      const catalog = yield* imageCatalog(true)
      const resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
      const row = choose(args.path, resolved.active, "slot")
      if (row.pinned) fail(`Slot '${row.path}' is pinned in this recipe`)
      if (draft.mode === "compare" && draft.vary?.target === row.key) fail("Use Compare to change this slot")
      const value = Array.isArray(args.value) && args.value.includes(NONE) ? [] : args.value
      draft = draftWithPicks(data, catalog, recipe, draft, { [row.key]: value })
      if (same(draft.picks[row.key], defaultsFor(recipe, row.slot, row.mount, row.key))) delete draft.picks[row.key]
      delete draft.frozen_word_overrides?.[row.key]
      break
    }
    case "reset_pick":
      delete draft.picks[args.path]
      delete draft.frozen_word_overrides?.[args.path]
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
    case "set_seed_mode":
      if (!["random", "fixed"].includes(args.value)) fail("Choose Random or Fixed")
      setDraftParam(draft, "seed_policy", args.value)
      if (args.value === "random") draft.param_overrides.seed = null
      break
    case "set_param": setDraftParam(draft, args.field, args.value); break
    case "reset_size":
      for (const field of ["size_mode", "aspect", "width", "height"]) delete draft.param_overrides[field]
      break
    case "reset_param":
      setDraftParam(draft, args.field, null)
      if (recipe.params?.[args.field] != null) draft.param_overrides[args.field] = null
      break
    case "set_adapter": draft.adapter_overrides = adapterOptions(draft.adapter_overrides, [{ file: args.file, ...args.value }]); break
    case "compare_adapter": {
      const catalog = yield* imageCatalog(true)
      const file = fileName(args.id ?? args.file)
      const activeModel = draft.param_overrides?.model ?? recipe.params?.model ?? recipe.model
      const { entry } = profileFor(data, catalog, file, activeModel)
      const defaultScale = Number.isFinite(entry.default_scale) && entry.default_scale > 0 ? entry.default_scale : 1
      const round2 = value => Math.round(value * 100) / 100
      const base = [0, 0.4, 0.7, 1]
      let values
      if (base.includes(round2(defaultScale))) {
        values = base
      } else if (defaultScale > 1) {
        values = [...new Set([0, round2(defaultScale * 0.4), round2(defaultScale * 0.7), round2(defaultScale)])].sort((a, b) => a - b)
      } else {
        const scaled = round2(defaultScale)
        const nonZero = [0.4, 0.7, 1]
        let dropIndex = 0
        for (let i = 1; i < nonZero.length; i++) {
          if (Math.abs(nonZero[i] - scaled) < Math.abs(nonZero[dropIndex] - scaled)) dropIndex = i
        }
        nonZero.splice(dropIndex, 1, scaled)
        values = [...new Set([0, ...nonZero])].sort((a, b) => a - b)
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
      for (const row of resolved.adapters) draft.adapter_overrides[row.file] = { ...draft.adapter_overrides[row.file], enabled: false }
      break
    }
    case "vary_target": {
      const catalog = yield* imageCatalog(true)
      const resolved = resolveGeneration(data, catalog, recipe, draft, { allowEmpty: true })
      const target = varyTarget(resolved, args.value)
      draft.vary = { target: target.key, values: [] }
      draft.compare_seed ??= randomSeed()
      break
    }
    case "vary_values": {
      if (!draft.vary) fail("Choose what to vary")
      const target = draft.vary.target
      const values = typeof args.value === "string"
        ? (target === "prompt" ? args.value.split("|").map(part => part.trim()).filter(Boolean) : splitClauses(args.value))
        : args.value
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
      const item = { ...orphan.item.payload, id: orphan.item.id, label: orphan.item.label, slots: [] }
      itemEdit(mutation, slot, item, slot.items.length, null, null)
      draft.orphaned_picks = draft.orphaned_picks.filter(row => row.key !== args.path)
      draft.picks[orphan.path] = slot.selection === "multi"
        ? [...new Set([...(draft.picks[orphan.path] ?? []), item.id])] : [item.id]
      break
    }
    case "save": {
      const change = saveDraft(mutation, recipe, draft, { name: args.value })
      checkGraph(data)
      return yield* commit(mutation, change, caller)
    }
    case "delete_preview": {
      const result = yield* readTool(data, { section: "delete_preview", path: args.path, target: args.target })
      yield rpc("state.publish", { entity_id: "delete_preview", state: {
        path: args.path, target: args.target, route: `${args.target}:${args.path}`,
        content: result.content,
      } })
      return result
    }
    default: fail(`Unknown workbench action '${args.op}'`)
  }
  mutation.set("workbench", draftKey(recipe.id), draft)
  return yield* commit(mutation, { lines: ["Updated workbench"] }, caller, args.op === "recreate_item")
}

function* editLibrary(data, args, caller) {
  const applied = function* (target, path, value, options = {}) {
    return yield* saveTool(data, { target, path, [target]: value }, caller, options)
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
  if (args.op === "edit_prefix" && args.target === "recipe" && !args.field) {
    const row = assetPath(data, args.id ?? args.path, "recipe")
    return yield* applied("recipe", row.id, { prefix: { ...row.doc.value.prefix, ...args.value } })
  }
  const target = args.target
  const subItemOp = ["move_mount", "edit_mount", "preview_set", "edit_group"].includes(args.op)
  const path = subItemOp ? args.id : (args.id ?? args.path)
  if (!target || !path) fail("Specify target and path for Library edits")
  if (args.op === "edit_detail") {
    if (args.field !== "label") fail("Choose an editable field")
    return yield* applied(target, path, { [target === "recipe" ? "name" : "label"]: args.value })
  }
  if (["new_group", "edit_group", "preview_set", "set_group_defaults"].includes(args.op)) {
    if (target !== "adapter") fail("Select an adapter first")
    let adapter
    try { adapter = assetPath(data, path, "adapter").doc.value } catch (error) {
      if (error.message.startsWith("Ambiguous")) throw error
      adapter = profileFor(data, yield* imageCatalog(), path).entry
    }
    const groups = [...adapter.prompt_sets]
    if (args.op === "preview_set") {
      const group = adapter.prompt_sets.find(group => group.id === args.path)
      if (!group) fail("Choose a word group")
      const row = { path: `${path}/${group.id}`, target: "adapter_set", content: `- ${adapter.label} / ${group.label}\nUndo available` }
      yield rpc("state.publish", { entity_id: "delete_preview", state: row })
      return { content: row.content }
    }
    if (args.op === "set_group_defaults") {
      return yield* applied("adapter", path, { file: adapter.file, default_sets: args.value })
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
    return yield* applied("adapter", path, { file: adapter.file, prompt_sets: groups })
  }
  const row = assetPath(data, path, target, activeRecipe(data))
  const asset = row.item ?? row.doc.value
  if (args.op === "edit_prefix" && target === "recipe") {
    return yield* applied(target, path, { prefix: { ...asset.prefix, [args.field]: args.value } })
  }
  if (args.op === "new_slot" && target === "item") {
    const label = text(args.value, "Slot name")
    return yield* applied(target, path, { slots: [{ label, items: [] }] })
  }
  if (["attach_adapter", "edit_attached_adapter", "detach_adapter"].includes(args.op)) {
    if (target !== "item" && target !== "recipe") fail("Select a recipe or item first")
    const payload = target === "recipe" ? asset.prefix : asset
    const loras = [...(payload.loras ?? [])]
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
        const { entry } = profileFor(data, yield* imageCatalog(true), file)
        const modes = { default: null, weights: [], custom: entry.default_sets?.length
          ? entry.default_sets : entry.prompt_sets.slice(0, 1).map(set => set.id) }
        if (!owns(modes, args.value)) fail("Choose an adapter word mode")
        if (args.value === "custom" && !entry.prompt_sets.length) fail("This adapter has no word groups")
        loras[index] = { ...loras[index], use_sets: modes[args.value] }
      } else fail("Choose an editable adapter field")
    }
    return yield* applied(target, path, target === "recipe" ? { prefix: { ...payload, loras } } : { loras })
  }
  if (!["recipe", "item"].includes(target)) fail("Select a recipe or item first")
  const mounts = [...(asset.slots ?? [])]
  if (args.op === "add_mount") {
    const slot = data.slots[args.value]?.value
    if (!slot?.shared) fail("Choose a shared slot")
    const mountIdValue = freshId(slot.id, id => mounts.some(mount => mountId(mount) === id))
    mounts.push({ slot_id: slot.id, mount_id: mountIdValue })
    return yield* applied(target, path, { slots: [{ slot_id: slot.id, mount_id: mountIdValue }] })
  }
  const index = mounts.findIndex(mount => mountId(mount) === args.path)
  if (index < 0) fail("Choose a mounted slot")
  const mount = mounts[index]
  if (args.op === "move_mount") {
    const to = Math.max(0, Math.min(mounts.length - 1, index + args.value))
    mounts.splice(index, 1)
    mounts.splice(to, 0, mount)
    return yield* applied(target, path, { slots: mounts }, { replaceSlots: true })
  }
  mounts[index] = mountFrom({ ...mount, ...args.value })
  return yield* applied(target, path, { slots: [mounts[index]] })
}

function isRevisionConflict(error) {
  return typeof error?.message === "string" && error.message.includes("revision changed")
}
function* withCasRetry(run) {
  for (let attempt = 0; ; attempt++) {
    const data = yield* assets()
    try {
      return yield* run(data)
    } catch (error) {
      if (isRevisionConflict(error)) {
        if (attempt < 2) continue
        fail("Another edit just saved. Try again.")
      }
      throw error
    }
  }
}

function* toolCall(name, args, caller, sessionUid = null) {
  if (!args || typeof args !== "object" || Array.isArray(args)) fail("Expected tool arguments")
  const activeSession = typeof sessionUid === "string" && sessionUid.trim() ? sessionUid.trim() : null
  if (name === "studio.upscale") {
    if (caller === "agent" && !activeSession) fail("Image upscale requires an active chat session")
    return yield* upscaleImage(args, caller === "agent" ? activeSession : null)
  }
  if (name === "studio.delete_images") {
    if (caller === "agent" && !activeSession) fail("Deleting images requires an active chat session")
    return yield* deleteImages(args, caller === "agent" ? activeSession : null)
  }
  if (name === "studio.look") return yield* lookImages(args, activeSession)
  if (name === "studio.workbench" && typeof args.op === "string" && args.op.startsWith("gallery_") && caller === "ui") return yield* editGallery(args, caller)
  if (name === "studio.save" && args.target === "keep") {
    if (caller === "agent" && !activeSession) fail("Keeping images requires an active chat session")
    return yield* keepImages(args, caller === "agent" ? activeSession : null)
  }
  switch (name) {
    case "studio.read": return yield* readTool(yield* assets(), args, activeSession)
    case "studio.save":
      if (args.target === "undo") return yield* saveTool(yield* assets(), args, caller)
      return yield* withCasRetry(data => saveTool(data, args, caller))
    case "studio.delete":
      return yield* withCasRetry(function* (data) {
        const mutation = new Mutation(data)
        const change = deleteAsset(mutation, args)
        const result = yield* commit(mutation, change, caller)
        yield rpc("state.publish", { entity_id: "delete_preview", state: {} })
        return result
      })
    case "studio.plan":
    case "studio.generate": return yield* generateOrPlan(yield* assets(), yield* imageCatalog(), args, name === "studio.plan")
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
  if (running) return
  if (!queue.length && !refreshQueued) return
  running = true
  if (!queue.length) {
    refreshQueued = false
    drive(refreshViews(), () => {
      running = false
      runNext()
    })
    return
  }
  const task = queue.shift()
  drive(toolCall(task.name, task.args, task.caller, task.session_uid), result => {
    emit({ id: task.id, result: { is_error: false, ...result } })
    running = false
    if (changedTools.has(task.name) && !result.is_error &&
      !task.args.op?.startsWith("gallery_") && !["open", "open_change", "show_changes", "show_files", "refresh", "delete_preview", "keep_image", "civitai_prepare", "civitai_lookup", "civitai_dismiss"].includes(task.args.op)) refreshQueued = true
    runNext()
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
      refreshQueued = true
      runNext()
    }
    return
  }
  if (method !== "tool.call") return
  const { name, args, caller = "agent", session_uid = null } = params
  queue.push({ id, name, args, caller, session_uid })
  runNext()
}
