import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const boot = readFileSync(new URL("../web/boot.js", import.meta.url), "utf8");
const turn = () => new Promise((resolve) => setImmediate(resolve));
const encoder = new TextEncoder();

function source(start, end) {
  const first = boot.indexOf(start);
  const last = boot.indexOf(end, first + start.length);
  assert(first >= 0 && last > first, `Cannot locate ${start}`);
  return boot.slice(first, last);
}

function browser(fetchResponse) {
  const timers = new Map();
  const listeners = new Map();
  const calls = [];
  const events = [];
  let now = 0;
  let serial = 0;
  const window = {
    addEventListener: (type, handler) => listeners.set(type, handler),
    setTimeout(handler, ms) {
      timers.set(++serial, { handler, at: now + ms });
      return serial;
    },
    clearTimeout: (id) => timers.delete(id),
  };
  const context = vm.createContext({
    AbortController, TextDecoder, window, console,
    addressLoad: null, addressGeneration: 0, connectionTarget: null,
    eventStream: null, reconnectSeconds: 1, reconnectTimer: null, reconnecting: false,
    canLoadImages: false, surfaceFrames: new Map(), lastModelsReachable: true,
    clearSceneImages() {}, scheduleRender() {}, scheduleDraftWrites() {}, syncUrlLocation() {},
    fetchSessionDiffAndWorktree() {}, teamPath: (id) => `/v1/teams/${id}`,
    branchPath: (session, branch) => `/v1/sessions/${session}/branches/${branch}`,
    dispatchAndExecute: (intent) => events.push(intent.type),
    fetch(url, options) {
      calls.push({ url, options, at: now });
      return fetchResponse(url, options);
    },
    client: {
      connection: "connected",
      last_seq: () => 0,
      team_last_seq: () => 0,
      active_session_uid: () => "example",
      active_branch_id: () => "main",
      begin_address_load() {},
      load_snapshot_json() {},
      set_connection_connected() { this.connection = "connected"; return true; },
      set_connection_reconnecting(seconds) { this.connection = "reconnecting"; events.push(seconds); },
      set_connection_auth_required() { this.connection = "auth"; },
      set_connection_unavailable(team) { this.connection = team ? "team unavailable" : "session unavailable"; },
      set_connection_error(message) { this.connection = message; },
      push_toast(message) { events.push(message); },
    },
  });
  vm.runInContext([
    source("function requireSignIn(", "async function fetchTurnDetail("),
    source("function errorMessage(", "// Sends a command"),
    source("function abortAddressLoad(", "// Open `/btw` streams"),
    source("async function openSseStream(", "function teamPath("),
    `async function executeIntent(intent, intentGeneration = addressGeneration) {
      const activeSid = "example", activeBid = "main";
      switch (intent.kind) {
        ${source('    case "reconnect_stream":', '    case "open_team":')}
        ${source('    case "host_command":', '    case "file_rollback":')}
      }
    }`,
  ].join("\n"), context);
  return {
    context, calls, events, listeners,
    async advance(ms) {
      const end = now + ms;
      while (true) {
        const next = [...timers].sort((a, b) => a[1].at - b[1].at)[0];
        if (!next || next[1].at > end) break;
        const [id, { handler, at }] = next;
        now = at;
        timers.delete(id);
        handler();
        await turn();
      }
      now = end;
    },
  };
}

function stream(chunks, open = false) {
  return new Response(new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      if (!open) controller.close();
    },
  }), { headers: { "Content-Type": "text/event-stream" } });
}

test("SSE decodes UTF-8 and CRLF across every byte, ignores comments, and resumes by id", async () => {
  assert.doesNotMatch(boot, /EventSource|\/recovery\/theme\.css/);
  const encoded = encoder.encode(": keep-alive\r\nid: 12\r\ndata: 中\rdata:  second\n\n"
    + "id: 1\x002\ndata: last\n\nid: 13\ndata: incomplete");
  const { context, calls } = browser(() => stream(Array.from(encoded, (byte) => Uint8Array.of(byte))));
  const frames = [];
  const cursor = { id: "8" };
  const options = () => ({ controller: new AbortController(), cursor, onEvent: (data) => frames.push(data) });
  const result = await context.openSseStream("/events", options());
  assert.equal(result.received, true);
  assert.deepEqual(frames, ["中\n second", "last"]);
  assert.equal(cursor.id, "12");
  assert.equal(calls[0].options.headers["Last-Event-ID"], "8");
  assert.equal(calls[0].options.headers.Accept, "text/event-stream");
  await context.openSseStream("/events", options());
  assert.equal(calls[1].options.headers["Last-Event-ID"], "12");
});

test("a frame or heartbeat earns one quiet retry, while empty streams back off", async () => {
  for (const first of ["data: {}\n\n", ": keep-alive\n\n", ""]) {
    let count = 0;
    const { context, calls, events, advance } = browser(() =>
      stream(count++ === 0 ? [encoder.encode(first)] : []));
    context.connectStream({ session: "example" }, "/events", 0, () => {});
    await turn();
    if (first) {
      assert.deepEqual(events, []);
      await advance(249);
      assert.equal(calls.length, 1);
      await advance(1);
      assert.deepEqual(calls.map((call) => call.at), [0, 250]);
    }
    assert.deepEqual(events, [1]);
    await advance(999);
    assert.equal(calls.length, first ? 2 : 1);
    await advance(1);
    assert.equal(events.at(-1), 2);
    context.closeEventStream();
  }
});

test("a stalled stream aborts and Reconnect and online take over a pending 16 second backoff", async () => {
  for (const trigger of ["button", "online"]) {
    const { context, calls, events, listeners, advance } = browser((url) => {
      if (url.includes("/branches/")) {
        return Response.json({ addr: { session: "example", branch: "main" }, models: ["model"] });
      }
      return stream([], calls.length === 1);
    });
    context.connectionTarget = { session: "example", branch: "main" };
    context.connectStream(context.connectionTarget, "/events", 0, () => {});
    await turn();
    await advance(44_999);
    assert.equal(calls[0].options.signal.aborted, false);
    await advance(1);
    assert.equal(calls[0].options.signal.reason.message, "sse_stall");
    await advance(1_000 + 2_000 + 4_000 + 8_000);
    assert.deepEqual(events, [1, 2, 4, 8, 16]);
    const originalTimer = calls.length;
    if (trigger === "button") await context.executeIntent({ kind: "reconnect_stream" });
    else listeners.get("online")();
    assert.equal(calls[originalTimer].at, 60_000);
    assert.equal(calls[originalTimer].url, "/v1/sessions/example/branches/main");
    await turn();
    const retiredCount = calls.filter((call) => call.url === "/events").length;
    await advance(16_001);
    assert.equal(calls.filter((call) => call.url === "/events").length, retiredCount);
    context.closeEventStream();
  }
});

test("HTTP errors, incompatible snapshots and stale actions reach the intended UI state", async () => {
  for (const target of [{ session: "example" }, { team: 7 }]) {
    for (const status of [401, 403, 404, 410, 500]) {
      const { context, calls, events, advance } = browser(() =>
        Response.json({ message: "Server unavailable" }, { status }));
      context.connectStream(target, "/events", 0, () => assert.fail("HTTP error dispatched as an event"));
      await turn();
      assert.equal(context.client.connection, status === 401 ? "auth" : status === 500
        ? "Server unavailable" : target.team ? "team unavailable" : "session unavailable");
      assert.deepEqual(events, [403, 404, 410].includes(status) ? ["sessions_stale"] : []);
      await advance(60_000);
      assert.equal(calls.length, 1);
    }
  }
  const { context, events } = browser(() =>
    Response.json({ addr: { session: "example", branch: "main" } }));
  context.client.load_snapshot_json = () => { throw new Error("old schema"); };
  assert.equal(await context.loadBranchSnapshot("example", "main"), false);
  assert.equal(context.client.connection, "The app was updated. Reload the page to continue.");
  context.client.connection = "connected";
  await context.executeIntent({ kind: "stale_host_view" });
  await context.executeIntent({ kind: "host_command", command: {
    type: "action", instance: "host", action_id: "test", op: "op", view_revision: 1,
    addr: { session: "other", branch: "main" },
  } });
  assert.equal(context.client.connection, "connected");
  assert.deepEqual(events, [
    "This action needs a current view. Refresh and try again.",
    "This action belongs to an earlier view. Refresh and try again.",
  ]);
});
