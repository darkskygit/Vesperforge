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

exports.service = ({ id, method, params, result: reply, error }) => {
  if (!method) {
    const done = pending.get(id)
    pending.delete(id)
    done?.(reply, error)
    return
  }
  if (method === "service.init") {
    request("docs.get", store, (doc, failure) => {
      if (!doc && !failure) request("docs.put", { ...store, expected_rev: 0, value: initial }, () => {})
    })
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
  request("docs.get", store, (doc, failure) => {
    if (failure || !doc || doc.rev !== args.rev) return result(id, "Recipe changed. Open the latest revision.", true)
    const recipe = doc.value.find(entry => entry.id === args.id)
    if (!recipe) return result(id, "Recipe is missing", true)
    let value = doc.value
    if (name === "studio.delete_recipe") value = value.filter(entry => entry.id !== args.id)
    else if (name === "studio.edit_recipe" && (
      (["name", "prompt"].includes(args.field) && typeof args.value === "string" && args.value.trim()) ||
      (args.field === "guidance" && Number.isFinite(args.value) && args.value >= 1 && args.value <= 15)
    )) recipe[args.field] = args.value
    else return result(id, "Invalid recipe edit", true)
    request("docs.put", { ...store, expected_rev: doc.rev, value }, (_, failure) =>
      result(id, failure ? "Recipe changed. Open the latest revision." : "Recipe saved", Boolean(failure)))
  })
}
