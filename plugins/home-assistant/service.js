const devices = [
  { id: "lock.front_door", name: "Front Door", room: "Entrance", on: true, icon: "lock" },
  { id: "light.hall", name: "Hall Light", room: "Entrance", on: false, icon: "sun" },
  { id: "light.floor", name: "Floor Lamp", room: "Living Room", on: true, icon: "sun" },
  { id: "switch.fan", name: "Ceiling Fan", room: "Living Room", on: false, icon: "power" },
  { id: "light.counter", name: "Counter Lights", room: "Kitchen", on: true, icon: "sun" },
]
let next = 0
const pending = new Map()

function send(frame) { host.send(JSON.stringify({ jsonrpc: "2.0", ...frame })) }
function request(method, params, done = () => {}) {
  const id = `home-${++next}`
  pending.set(id, done)
  send({ id, method, params })
}
function view(device) {
  const lock = device.id.startsWith("lock.")
  return { ...device, readout: lock ? (device.on ? "Locked" : "Unlocked") : (device.on ? "On" : "Off"),
    verb: lock ? (device.on ? "Unlock" : "Lock") : (device.on ? "Turn off" : "Turn on") }
}
function publish() { request("state.publish", { entity_id: "devices", state: devices.map(view) }) }
function event(device, ts_ms) { return { stream: "events", entity_id: device.id, ts_ms, payload: view(device) } }

exports.service = ({ id, method, params, result, error }) => {
  if (!method) {
    const done = pending.get(id)
    pending.delete(id)
    done?.(result, error)
    return
  }
  if (method === "service.init") {
    request("state.get", { entity_id: "devices" }, (previous) => {
      for (const device of devices) {
        const old = previous?.find(entry => entry.id === device.id)
        if (old) device.on = old.on === true
      }
      publish()
    })
    request("records.query", { stream: "events", limit: 1 }, (events, failure) => {
      if (events?.length !== 0 || failure) return
      const now = Date.now()
      const records = Array.from({ length: 64 }, (_, i) => event(devices[i % devices.length], now - 60_000 * (64 - i)))
      request("records.append", { records })
    })
  }
  if (method.startsWith("service.")) {
    send({ id, result: { ok: true } })
    return
  }
  if (method !== "tool.call") return
  const device = devices.find(entry => entry.id === params.args.entity_id)
  if (!device || params.name !== "ha.set_device" || typeof params.args.on !== "boolean") {
    send({ id, result: { content: "Unknown reference device or state", is_error: true } })
    return
  }
  device.on = params.args.on
  publish()
  request("records.append", { records: [event(device, Date.now())] }, (_, failure) => {
    send({ id, result: { content: failure ? "Could not record device state" : view(device).readout, is_error: Boolean(failure) } })
  })
}
