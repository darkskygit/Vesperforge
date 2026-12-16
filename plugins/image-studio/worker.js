const store = { scope: "workspace", collection: "recipes", key: "catalog" }
const initial = [
  { id: "portrait", name: "Portrait", guidance: 6, prompt: "A studio portrait by a tall window\nSoft shadow, warm film grain" },
  { id: "coast", name: "Coast", guidance: 5, prompt: "An empty coast after rain\nLow clouds and a silver horizon" },
]
let next = 0
const pending = new Map()

function send(frame) { host.send(JSON.stringify({ jsonrpc: "2.0", ...frame })) }
function result(id, content, is_error = false) { send({ id, result: { content, is_error } }) }
function request(method, params, done) {
  const id = `studio-${++next}`
  pending.set(id, done)
  send({ id, method, params })
}

function revisionChanged(failure) { return failure?.message === "plugin document revision changed" }

function ensureCatalog(done) {
  request("docs.get", store, (doc, failure) => {
    if (doc || failure) return done(doc, failure)
    request("docs.put", { ...store, expected_rev: 0, value: initial }, (seed, rejected) => {
      if (revisionChanged(rejected)) return request("docs.get", store, done)
      done(seed, rejected)
    })
  })
}

function mutateCatalog(transform, done, retry = true) {
  ensureCatalog((doc, failure) => {
    if (failure) return done(failure.message, true)
    let mutation
    try { mutation = transform(doc.value, doc.rev) }
    catch (error) { return done(error.message, true) }
    request("docs.put", { ...store, expected_rev: doc.rev, value: mutation.value }, (_, rejected) => {
      if (revisionChanged(rejected)) {
        if (retry) return mutateCatalog(transform, done, false)
        return done("The recipes changed while saving. Try again.", true)
      }
      done(rejected?.message ?? mutation.content, Boolean(rejected))
    })
  })
}

function recipeFields({ name, prompt, guidance }, current) {
  if (name !== undefined) {
    name = typeof name === "string" ? name.trim() : ""
    if (!name) throw new Error("A recipe name is required")
    if ([...name].length > 80) throw new Error("A recipe name can have at most 80 characters")
    current.name = name
  }
  if (prompt !== undefined) {
    if (typeof prompt !== "string" || [...prompt].length > 2000) throw new Error("A prompt can have at most 2000 characters")
    current.prompt = prompt
  }
  if (guidance !== undefined) {
    if (!Number.isFinite(guidance) || guidance < 1 || guidance > 15) throw new Error("Guidance must be a number from 1 to 15")
    current.guidance = guidance
  }
  return current
}

exports.service = ({ id, method, params, result: reply, error }) => {
  if (!method) {
    const done = pending.get(id)
    pending.delete(id)
    done?.(reply, error)
    return
  }
  if (method === "service.init") {
    ensureCatalog((_, failure) => {
      if (failure) send({ id, error: failure })
      else send({ id, result: { ok: true } })
    })
    return
  }
  if (method.startsWith("service.")) {
    send({ id, result: { ok: true } })
    return
  }
  if (method !== "tool.call") return
  const { name, args } = params
  if (name === "studio.generate") {
    if (typeof args.prompt !== "string" || !args.prompt.trim()) return result(id, "A prompt is required", true)
    const request = { prompt: args.prompt }
    if (Number.isFinite(args.guidance)) request.cfg = args.guidance
    send({ id, result: { content: "Generating image", backend_task: {
      service: "vf.image", endpoint_path: "/vf/v1/image-jobs", request,
      idempotency_key: `studio-${Date.now()}-${++next}`,
    } } })
    return
  }
  const done = (content, error) => result(id, content, error)
  if (name === "studio.list_recipes") {
    return ensureCatalog((doc, failure) => {
      if (failure) done(failure.message, true)
      else done(JSON.stringify(doc.value))
    })
  }
  mutateCatalog((value, rev) => {
    if (name === "studio.create_recipe") {
      if (value.length >= 100) throw new Error("The catalog holds 100 recipes. Delete one first.")
      const recipe = recipeFields({ ...args, name: args.name ?? "" }, {
        id: `recipe-${rev + 1}`, prompt: "", guidance: 6,
      })
      return { value: [recipe, ...value], content: `Saved recipe ${recipe.name} with id ${recipe.id}` }
    }
    const index = value.findIndex(entry => entry.id === args.id)
    if (index < 0) throw new Error(`No recipe has the id ${args.id}`)
    const recipe = value[index]
    if (name === "studio.delete_recipe") {
      return { value: value.filter(entry => entry.id !== args.id), content: `Deleted recipe ${recipe.name}` }
    }
    if (args.name === undefined && args.prompt === undefined && args.guidance === undefined) {
      throw new Error("Pass a name, a prompt or a guidance value to change")
    }
    value[index] = recipeFields(args, { ...recipe })
    return { value, content: `Saved recipe ${value[index].name}` }
  }, done)
}
