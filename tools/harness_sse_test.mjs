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

function viewportBrowser({ innerHeight = 844, height = innerHeight, onScheduleRender } = {}) {
  function target() {
    const listeners = new Map();
    return {
      style: {},
      addEventListener: (type, handler) => listeners.set(type, handler),
      fire: (type, event) => listeners.get(type)(event),
    };
  }
  const viewport = Object.assign(target(), { width: 390, height, offsetLeft: 0, offsetTop: 0, scale: 1 });
  const resets = [];
  const window = Object.assign(target(), {
    visualViewport: viewport, innerWidth: 390, innerHeight, devicePixelRatio: 2,
    clearTimeout() {}, scrollTo: (...xy) => resets.push(xy),
  });
  const stage = target();
  const canvas = Object.assign(target(), { setPointerCapture() {} });
  const overlayCanvas = target();
  const events = [];
  const renders = [];
  let pendingFrame = false;
  let paintCount = 0;
  const context = vm.createContext({
    window, stage, canvas, overlayCanvas,
    ctx: {}, octx: {}, overlayWarmed: true, overlayPainted: false, macKeyboard: false,
    addressLoad: null, securityDialogOpen: false, liveRegion: null, frameTimer: null, tickOnFrame: false,
    lastDpr: 2, imagesDirty: false, focusComposer: null, contentCommands: [], overlayCommands: [],
    InputAnchorPool: { ephemeralPurpose: "" },
    document: Object.assign(target(), { fonts: target(), documentElement: target() }),
    coarseQuery: target(), hoverQuery: target(), darkQuery: target(), reducedMotionQuery: target(),
    textarea: target(), ephemeralInput: target(), ephemeralTextarea: target(),
    updateInputModality() {}, leavePage() {}, flushDrafts() {},
    performance: { now: () => 0 }, syncLocalClock() {},
    syncAwayIcon() {}, syncDomAnchors() {}, syncPlates() {},
    paintLayer() { paintCount += 1; },
    scheduleRender() {
      pendingFrame = true;
      onScheduleRender?.();
    },
    dispatchAndExecute: (event) => events.push(event),
    client: {
      set_now_ms() {}, set_local_clock_ms() {}, take_turn_detail_request() {},
      render_frame_json(...size) {
        renders.push(size);
        return JSON.stringify({ content_unchanged: true, overlay_unchanged: true, scene: {} });
      },
    },
  });
  vm.runInContext([
    source("let stageViewport", "let lastDpr"),
    source("function syncViewport(", "const icons = new Map();"),
    source("function renderFrame(", "function paintLayer("),
    source("const CLICK_SLOP_PX", "function isPrimaryChord("),
    source("function wireDomListeners(", "let attachmentInput"),
    "wireDomListeners();",
  ].join("\n"), context);

  return {
    context, window, viewport, stage, canvas, overlayCanvas, events, renders, resets,
    get pendingFrame() { return pendingFrame; },
    get paintCount() { return paintCount; },
    renderFrame() {
      pendingFrame = false;
      context.renderFrame();
    },
  };
}

test("the stage and input share the visual viewport through keyboard and zoom changes", () => {
  let pendingFrame = false;
  const { context, window, viewport, stage, canvas, overlayCanvas, events, renders, resets } = viewportBrowser({
    onScheduleRender() { pendingFrame = true; },
  });

  function check(native, change, expected) {
    if (native) Object.assign(viewport, native);
    if (change) {
      pendingFrame = false;
      (window.visualViewport ?? window).fire(change);
      assert.equal(pendingFrame, true);
    }
    context.renderFrame();
    const [width, height, left, top] = expected;
    assert.deepEqual(renders.at(-1), [width, height, 2]);
    assert.deepEqual(stage.style, {
      width: `${width}px`, height: `${height}px`,
      transform: left || top ? `translate3d(${left}px, ${top}px, 0)` : "",
    });
    for (const layer of [canvas, overlayCanvas]) {
      assert.equal(layer.width, Math.round(width * 2));
      assert.equal(layer.height, Math.round(height * 2));
    }

    const point = { clientX: left + 30, clientY: top + 40 };
    const touch = { ...point, pointerType: "touch", pointerId: 1, button: 0, timeStamp: 0 };
    canvas.fire("pointermove", point);
    canvas.fire("pointerdown", touch);
    canvas.fire("pointermove", touch);
    window.fire("pointerup", touch);
    canvas.fire("wheel", { ...point, preventDefault() {}, deltaY: 60 });
    assert.deepEqual(events.splice(0).map(({ type, x, y }) => [type, x, y]), [
      ["pointer_move", 30, 40], ["touch_start", 30, 40], ["touch_move", 30, 40],
      ["touch_end", 30, 40], ["wheel", 30, 40],
    ]);
  }

  check(null, null, [390, 844, 0, 0]);
  check({ width: 385.5, height: 460.75, offsetLeft: 4.5, offsetTop: 112.25 }, "resize",
    [385.5, 460.75, 4.5, 112.25]);
  check({ offsetTop: 118.25 }, "scroll", [385.5, 460.75, 4.5, 118.25]);
  check({ width: 260, height: 310, scale: 1.5 }, "resize", [390, 844, 0, 0]);
  check({ width: 390, height: 460, offsetLeft: 0, offsetTop: 100, scale: 1 }, "resize", [390, 460, 0, 100]);
  check({ height: 844, offsetTop: 0 }, "resize", [390, 844, 0, 0]);
  delete window.visualViewport;
  window.innerHeight = 900;
  check(null, "resize", [390, 900, 0, 0]);
  assert.deepEqual(resets, [[0, 0], [0, 0], [0, 0], [0, 0]]);
});

test("window scroll clamps synchronously before the visual viewport scrolls", () => {
  const browser = viewportBrowser({ innerHeight: 714, height: 384 });
  const { window, stage, resets } = browser;
  window.scrollY = 330;
  window.fire("scroll");

  assert.deepEqual(resets, [[0, 0]]);
  assert.equal(browser.pendingFrame, true);
  browser.renderFrame();
  assert.deepEqual(stage.style, { width: "390px", height: "384px", transform: "" });
});

test("blur restores the stage before viewport resize and refocus fits the keyboard again", async () => {
  const browser = viewportBrowser({ innerHeight: 714, height: 384 });
  const { context: { document, textarea }, canvas, viewport, stage, renders } = browser;
  document.activeElement = textarea;
  viewport.offsetTop = 100;
  browser.renderFrame();
  assert.deepEqual(renders.at(-1), [390, 384, 2]);

  document.activeElement = canvas;
  textarea.fire("blur");
  await turn();
  assert.equal(browser.pendingFrame, true);
  browser.renderFrame();
  assert.deepEqual(renders.at(-1), [390, 714, 2]);
  assert.equal(stage.style.transform, "");

  const paintsAfterBlur = browser.paintCount;
  viewport.height = 714;
  viewport.offsetTop = 0;
  viewport.fire("resize");
  browser.renderFrame();
  assert.equal(stage.style.height, "714px");
  assert.equal(browser.paintCount, paintsAfterBlur);

  document.activeElement = textarea;
  textarea.fire("focus");
  viewport.height = 384;
  viewport.fire("resize");
  browser.renderFrame();
  document.activeElement = canvas;
  textarea.fire("blur");
  await turn();
  browser.renderFrame();
  assert.deepEqual(renders.at(-1), [390, 714, 2]);

  document.activeElement = textarea;
  textarea.fire("focus");
  assert.equal(browser.pendingFrame, true);
  browser.renderFrame();
  assert.deepEqual(renders.at(-1), [390, 384, 2]);
});

test("focus moving between text inputs keeps the keyboard viewport", async () => {
  const browser = viewportBrowser({ innerHeight: 714, height: 384 });
  const { context: { document, textarea, ephemeralInput }, renders } = browser;
  document.activeElement = textarea;
  browser.renderFrame();

  textarea.fire("blur");
  document.activeElement = ephemeralInput;
  ephemeralInput.fire("focus");
  await turn();
  assert.equal(browser.pendingFrame, false);
  browser.renderFrame();
  assert.deepEqual(renders, [[390, 384, 2], [390, 384, 2]]);
});

test("a canvas press keeps hit coordinates through keyboard blur until release", async () => {
  for (const [pointerType, start, end] of [
    ["touch", "touch_start", "touch_end"],
    ["mouse", "pointer_down", "pointer_up"],
  ]) {
    const browser = viewportBrowser({ innerHeight: 714, height: 384 });
    const { context: { document, textarea }, canvas, window, events, renders } = browser;
    document.activeElement = textarea;
    browser.renderFrame();

    const press = { clientX: 355, clientY: 352, pointerType, pointerId: 1, button: 0, timeStamp: 0 };
    canvas.fire("pointerdown", press);
    document.activeElement = canvas;
    textarea.fire("blur");
    await turn();
    assert.equal(browser.pendingFrame, false, pointerType);
    browser.renderFrame();
    assert.deepEqual(renders.at(-1), [390, 384, 2], pointerType);

    window.fire("pointerup", press);
    assert.deepEqual(events.filter(({ type }) => type === start || type === end)
      .map(({ type, x, y }) => [type, x, y]), [[start, 355, 352], [end, 355, 352]]);
    assert.equal(browser.pendingFrame, true, pointerType);
    browser.renderFrame();
    assert.deepEqual(renders.at(-1), [390, 714, 2], pointerType);
  }
});

test("pinch zoom returning close to one aligns the stage with the visual viewport", () => {
  const browser = viewportBrowser({ innerHeight: 714 });
  const { window, viewport, stage, renders, resets } = browser;
  Object.assign(viewport, { scale: 1.5, width: 260, height: 310, offsetLeft: 4.5, offsetTop: 112.25 });
  window.scrollY = 120;
  viewport.fire("resize");
  browser.renderFrame();
  assert.deepEqual(renders.at(-1), [390, 714, 2]);
  assert.deepEqual(resets, []);

  Object.assign(viewport, { scale: 1.0002, width: 389.75, height: 713.5, offsetLeft: 0.25, offsetTop: 0.5 });
  viewport.fire("resize");
  assert.deepEqual(resets, [[0, 0]]);
  browser.renderFrame();
  assert.deepEqual(renders.at(-1), [389.75, 713.5, 2]);
  assert.deepEqual(stage.style, {
    width: "389.75px", height: "713.5px", transform: "translate3d(0.25px, 0.5px, 0)",
  });
});

function browser(fetchResponse, onUiEvent = () => []) {
  const timers = new Map();
  const listeners = new Map();
  const calls = [];
  const events = [];
  const uiEvents = [];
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
    AbortController, TextDecoder, URLSearchParams, window, console,
    Date: { now: () => now }, performance: { now: () => now },
    addressLoad: null, addressGeneration: 0, connectionTarget: null,
    eventStream: null, reconnectSeconds: 1, reconnectTimer: null, reconnecting: false,
    canLoadImages: false, surfaceFrames: new Map(), lastModelsReachable: true,
    clearSceneImages() {}, scheduleRender() {}, scheduleDraftWrites() {}, syncUrlLocation() {},
    fetchSessionDiffAndWorktree() {},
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
      active_team_id: () => undefined,
      set_now_ms() {},
      dispatch_ui_event_json(raw) {
        const event = JSON.parse(raw);
        uiEvents.push(event);
        events.push(event.type);
        return JSON.stringify(onUiEvent(event));
      },
      begin_address_load() {},
      load_snapshot_json() {},
      set_connection_connected() { this.connection = "connected"; return true; },
      set_connection_reconnecting(seconds) { this.connection = "reconnecting"; events.push(seconds); },
      set_connection_auth_required() { this.connection = "auth"; },
      set_connection_unavailable(team) { this.connection = team ? "team unavailable" : "session unavailable"; },
      set_connection_error(message) { this.connection = message; },
      push_toast(message) { events.push(message); },
      release_sandbox_op() {},
    },
  });
  vm.runInContext([
    source("function jsonBody(", "function syncLocalClock("),
    source("async function dispatchAndExecute(", "async function fetchTurnDetail("),
    source("async function readHttpText(", "function abortAddressLoad("),
    source("function abortAddressLoad(", "// Open `/btw` streams"),
    source("const btwStreams", "let sessionListRequest"),
    source("async function postJsonWithStatus(", "// The address whose stream"),
    source("async function openSseStream(", "async function archiveTeam("),
  ].join("\n"), context);
  return {
    context, calls, events, uiEvents, listeners,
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

test("a reopened stream is live before its first frame, while HTTP errors never are", async () => {
  for (const [reply, state] of [["open", "connected"], [401, "auth"], [503, "Server unavailable"]]) {
    let count = 0;
    const { context, calls, events, advance } = browser(() => count++ !== 1 ? stream([])
      : reply === "open" ? stream([], true) : Response.json({ message: "Server unavailable" }, { status: reply }));
    context.connectStream({ session: "example" }, "/events", 0, () => {});
    await turn();
    assert.deepEqual([context.client.connection, context.reconnecting, events], ["reconnecting", true, [1]]);
    await advance(1_000);
    assert.deepEqual([calls.length, context.client.connection, context.reconnecting], [2, state, false]);
    if (reply !== "open") continue;
    await advance(45_000);
    assert.deepEqual([calls.length, events], [2, [1, 2]]);
    await advance(2_000);
    assert.deepEqual([calls.length, events], [3, [1, 2, 4]]);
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

const session = { session_uid: "example" };
const branch = { ...session, branch_id: "main" };
const member = { session_uid: "member", team_id: 7 };

test("HTTP intent fences reject stale requests and replies at each address scope", async () => {
  const cases = [
    [{ kind: "fetch_fs_dirs", seq: 1 }, ["generation"], "fs_dirs_loaded"],
    ...["plugin_view_state", "plugin_receipts", "plugin_query", "plugin_ui_call"].map((kind) =>
      [{ kind, ...session, plugin_id: "plugin", request: "view-request" }, ["generation"], "plugin_reply"]),
    [{ kind: "submit_global_plugin_task", plugin_id: "plugin", op_id: "op" }, [], "plugin_reply"],
    [{ kind: "cancel_global_plugin_task", plugin_id: "plugin", task_id: "task" }, [], "plugin_reply"],
    [{ kind: "revoke_session_rule", ...session, rule_id: "rule" }, ["generation", "session", "loading"], "session_rules_updated"],
    [{ kind: "restore_session_rule", ...session, rule_id: "rule" }, ["generation", "session", "loading"], "session_rules_updated"],
    [{ kind: "apply_worktree", ...session }, ["generation", "session", "loading"], "apply"],
    ...["select_model", "set_context_config", "compact"].map((kind) =>
      [{ kind, ...branch, command: { type: kind } }, ["generation", "session", "branch", "team", "loading"], "command"]),
    ...["select_model", "set_context_config", "compact"].map((kind) =>
      [{ kind, ...member, branch_id: "main", command: { type: kind } }, ["generation", "session", "team", "loading"], "team_snapshot"]),
    [{ kind: "load_member_patch", ...member }, ["generation", "session", "team", "loading"], "patch"],
    [{ kind: "load_member_peek", session_uid: "member" }, ["generation", "session", "team", "peek", "loading"], "peek"],
  ];
  for (const [intent, blockedBy, settled] of cases) {
    let body, reading;
    const { context, events, calls } = browser(() => ({
      ok: true, status: 200, text() { reading.resolve(); return body.promise; },
    }));
    for (const address of ["current", "generation", "session", "branch", "team", "peek", "loading"]) {
      for (const phase of ["before request", "awaiting response body"]) {
        if (intent.kind === "load_member_peek" && address === "team" && phase === "before request") continue;
        if (settled === "command" && ["select_model", "set_context_config", "compact"].includes(intent.kind) &&
          address === "team" && phase === "before request") continue;
        body = Promise.withResolvers();
        reading = Promise.withResolvers();
        events.length = calls.length = 0;
        context.addressGeneration = 0;
        context.addressLoad = null;
        const onTeam = intent.kind.startsWith("load_member_") || settled === "team_snapshot";
        Object.assign(context.client, {
          active_session_uid: () => "example",
          active_branch_id: () => "main",
          active_team_id: () => onTeam ? 7 : undefined,
          active_peek_session_uid: () => "member",
          handle_apply_patch_result_json: () => { events.push("apply"); return "[]"; },
          handle_action_response_json: () => events.push("command"),
          set_team_member_patch: () => events.push("patch"),
          set_member_peek_json: () => events.push("peek"),
        });
        context.loadBranchSnapshot = () => events.push("snapshot");
        context.loadTeamSnapshot = () => events.push("team_snapshot");
        const change = {
          current() {},
          generation: () => { context.addressGeneration += 1; },
          session: () => { context.client.active_session_uid = () => "other"; },
          branch: () => { context.client.active_branch_id = () => "topic"; },
          team: () => { context.client.active_team_id = () => onTeam ? 8 : 7; },
          peek: () => { context.client.active_peek_session_uid = () => "other"; },
          loading: () => { context.addressLoad = new AbortController(); },
        }[address];
        const blocked = blockedBy.includes(address) &&
          !(address === "session" && onTeam && phase === "before request");
        const label = `${intent.kind}, ${address}, ${phase}`;
        if (phase === "before request") change();
        const running = context.executeIntent(intent, 0);
        const sent = phase !== "before request" || !blocked;
        assert.equal(calls.length, Number(sent), label);
        if (sent) {
          await reading.promise;
          if (phase === "awaiting response body") change();
          body.resolve(JSON.stringify({ dirs: [], session_rules: [], status: "accepted" }));
        }
        await running;
        assert.deepEqual(events, blocked ? [] : settled === "command" ? ["command", "snapshot"] : [settled], label);
      }
    }
  }
});

test("HTTP 401 settles Wasm pending work before sign-in and suppresses follow-up intents", async () => {
  const cases = [
    [{ kind: "revert_session_diff", ...session, request: { path: "file.txt" } }, "handle_revert_diff_result_json"],
    [{ kind: "undo_session_diff_revert", ...session, undo_id: "undo" }, "handle_undo_diff_revert_result_json"],
    ...["start_review", "fetch_review", "cancel_review", "set_review_finding"].map((kind) =>
      [{ kind, ...branch, seq: 1 }, "handle_review_reply_json"]),
    [{ kind: "search_messages", query: "text", seq: 1 }, "message_search_loaded"],
    ...["plugin_view_state", "plugin_receipts", "plugin_ui_call", "submit_global_plugin_task", "cancel_global_plugin_task"].map((kind) =>
      [{ kind, ...session, plugin_id: "plugin", op_id: "op", request: 1 }, "plugin_reply"]),
    [{ kind: "stop_jobs", ...session }, "settle_jobs_json"],
    [{ kind: "refresh_jobs", ...branch, revision: 1 }, "refresh_jobs_json"],
    [{ kind: "retire_team_member", ...member }, "settle_team_retire"],
    [{ kind: "load_member_patch", ...member }, "set_team_member_patch"],
    [{ kind: "apply_team_member_patch", ...member, dry_run: false }, "handle_apply_patch_result_json"],
    [{ kind: "apply_worktree", ...session, dry_run: false }, "handle_apply_patch_result_json"],
    [{ kind: "new_session", cwd: "." }, "session_create_failed"],
    [{ kind: "check_archive_worktree", ...session }, "handle_archive_check_error"],
    ...["rollback_preflight", "rollback_undo_preflight"].map((kind) =>
      [{ kind, ...branch, tip: 1, record: 1 }, "handle_rollback_preflight_error"]),
    [{ kind: "rollback_diff", ...branch, path: "file.txt", from: "before", to: "current" }, "handle_rollback_diff_json"],
  ];
  for (const [intent, handler] of cases) {
    const replies = Promise.withResolvers();
    const next = [{ kind: "fetch_fs_dirs" }];
    const order = [];
    const { context, calls } = browser(async () => {
      await replies.promise;
      return Response.json({ message: "Sign in required." }, { status: 401 });
    }, (event) => {
      assert.equal(event.type, handler, intent.kind);
      if (handler === "message_search_loaded") assert.equal(event.response, null);
      if (handler === "plugin_reply") assert.equal(event.status, 401);
      order.push("settled");
      return next;
    });
    const sse = new AbortController();
    context.eventStream = sse;
    context.client.active_team_id = () => intent.team_id;
    context.client[handler] = () => { order.push("settled"); return JSON.stringify(next); };
    context.client.set_connection_auth_required = () => {
      assert.equal(sse.signal.aborted, true);
      order.push("sign-in");
    };
    context.loadBranchSnapshot = context.loadTeamSnapshot = () => assert.fail("Unexpected snapshot");
    const first = context.executeIntent(intent);
    const duplicate = context.executeIntent(intent);
    replies.resolve();
    await Promise.all([first, duplicate]);
    // Each reply about a global task counts, also after the first one asked for a sign-in.
    const late = intent.kind.endsWith("global_plugin_task") ? ["settled"] : [];
    assert.deepEqual(order, ["settled", "sign-in", ...late], intent.kind);
    assert.equal(context.addressGeneration, 1, intent.kind);
    assert.equal(calls.length, 2, intent.kind);
  }
});

test("HTTP transport errors settle local work without stopping the main SSE", async () => {
  const cases = [
    [{ kind: "revert_session_diff", ...session, request: { rev: 7n } }, "revert"],
    [{ kind: "plugin_ui_call", ...session, plugin_id: "plugin", args: { rev: 7n } }, "plugin_reply"],
    [{ kind: "search_messages", seq: 1, query: "text" }, "message_search_loaded"],
    [{ kind: "fetch_fs_dirs", seq: 1 }, "fs_dirs_loaded"],
  ];
  for (const [intent, settled] of cases) {
    const { context, calls, events, uiEvents } = browser((url) => {
      if (url === "/events") return stream([], true);
      throw new TypeError("offline");
    });
    context.client.handle_revert_diff_result_json = (uid, ok, status, payload) => {
      assert.equal(uid, session.session_uid);
      assert.equal(ok, false);
      assert.equal(status, 0);
      assert.match(JSON.parse(payload).message, /offline/);
      events.push("revert");
      return "[]";
    };
    context.connectStream({ session: "example" }, "/events", 0, () => {});
    await context.executeIntent(intent);
    assert.deepEqual(events, [settled]);
    assert.equal(context.client.connection, "connected");
    assert.equal(context.addressGeneration, 0);
    assert.equal(calls[0].options.signal.aborted, false);
    const request = calls[1].options;
    assert.equal(request.cache, "no-store");
    assert.equal(request.credentials, "same-origin");
    if (intent.request || intent.args) {
      assert.equal(request.headers["content-type"], "application/json");
      const body = JSON.parse(request.body);
      assert.equal((body.args ?? body).rev, 7);
    }
    if (settled === "plugin_reply") {
      assert.equal(uiEvents[0].status, 0);
      assert.equal(uiEvents[0].payload, "");
    }
    if (settled === "fs_dirs_loaded") assert.deepEqual(uiEvents[0].response, { dirs: [] });
    if (settled === "message_search_loaded") assert.equal(uiEvents[0].response, null);
    context.closeEventStream();
  }
});

test("Global plugin tasks send their exact requests and settle by operation or task", async () => {
  const plugin = { plugin_id: "audio/notes" };
  const receipts = { kind: "plugin_receipts", ...plugin, session_uid: "", request: "older", before_ms: "5" };
  for (const [intent, method, path, body, request] of [
    [{ kind: "submit_global_plugin_task", ...plugin, op_id: "op-1", tool: "analyze", args: { source: "studio" } },
      "POST", "tasks", { op_id: "op-1", tool: "analyze", args: { source: "studio" } }, "op-1"],
    [{ kind: "cancel_global_plugin_task", ...plugin, task_id: "t/1", slot_id: null }, "POST", "tasks/t%2F1/cancel", {}, "t/1"],
    [{ kind: "cancel_global_plugin_task", ...plugin, task_id: "t1", slot_id: "slot-01" },
      "POST", "tasks/t1/cancel", { slot_id: "slot-01" }, "t1"],
    [{ ...receipts, before_task_id: "t1" }, "GET", "receipts?before_ms=5&before_task_id=t1&limit=64", undefined, "older"],
    [{ ...receipts, before_node_id: "7" }, "GET", "receipts?before_ms=5&before_node_id=7&limit=64", undefined, "older"],
  ]) {
    const { context, calls, uiEvents } = browser(() => Response.json({ status: "queued" }));
    await context.executeIntent(intent);
    assert.deepEqual(calls.map(({ url, options }) => [url, options.method, options.body && JSON.parse(options.body)]),
      [[`/v1/plugins/audio%2Fnotes/${path}`, method, body]]);
    const [reply] = uiEvents;
    assert.deepEqual([reply.type, reply.plugin_id, reply.request, reply.status], ["plugin_reply", "audio/notes", request, 200]);
  }
});

test("Rail export, archive checks and job stops can act on a background session", async () => {
  const { context, events, calls, uiEvents } = browser(() => Response.json({ files: [] }));
  context.client.handle_archive_diff_check_json = (uid, raw) => {
    assert.equal(uid, "background");
    assert.deepEqual(JSON.parse(raw), { files: [] });
    events.push("archive");
    return "[]";
  };
  const target = { session_uid: "background", branch_id: "main" };
  await context.executeIntent({ kind: "fetch_export_snapshot", ...target, copy: true, title: "Background" });
  await context.executeIntent({ kind: "check_archive_worktree", ...target });
  await context.executeIntent({ kind: "stop_jobs", ...target });
  assert.deepEqual(events, ["export_snapshot_loaded", "archive", "sessions_stale"]);
  assert.deepEqual(calls.map(({ url }) => url), [
    "/v1/sessions/background/branches/main", "/v1/sessions/background/diff", "/v1/sessions/background/jobs/stop",
  ]);
  assert.deepEqual(uiEvents[0], {
    type: "export_snapshot_loaded", snapshot: '{"files":[]}', title: "Background", copy: true,
  });
});

test("team follows the Lead and aborts the one member stream when the preview changes", async () => {
  let peek = "lead";
  let settleOld;
  const oldSnapshot = new Promise((resolve) => { settleOld = resolve; });
  const loaded = [];
  let clears = 0;
  const makeSnapshot = uid => new Response(JSON.stringify({ addr: { session: uid, branch: "main" } }));
  const { context, calls } = browser(url => {
    if (url.includes("/events?")) return stream([], true);
    if (url.includes("/old/")) return oldSnapshot;
    return makeSnapshot("worker");
  });
  Object.assign(context.client, {
    active_team_id: () => 7,
    active_session_uid: () => "lead",
    active_peek_session_uid: () => peek,
    clear_peek_stream() { clears += 1; },
    load_peek_stream_json(uid) { loaded.push(uid); return 19; },
  });
  context.connectTeamEventStream(7);
  await turn();
  assert.deepEqual(calls.map(({ url }) => url), [
    "/v1/teams/7/events?after=0",
    "/v1/sessions/lead/branches/main/events?after=0",
  ]);

  peek = "old";
  const rejectedPreview = context.syncMemberPeek();
  const old = calls.at(-1);
  peek = "worker";
  await context.syncMemberPeek();
  assert.equal(old.options.signal.aborted, true);
  settleOld(makeSnapshot("old"));
  await rejectedPreview;
  assert.deepEqual(loaded, ["worker"]);

  const memberStream = calls.at(-1);
  assert.equal(memberStream.url, "/v1/sessions/worker/branches/main/events?after=19");
  await context.syncMemberPeek();
  assert.equal(calls.at(-1), memberStream);
  peek = undefined;
  await context.syncMemberPeek();
  assert.equal(memberStream.options.signal.aborted, true);
  assert.equal(clears, 2);
  assert.equal(calls[0].options.signal.aborted, false);
  assert.equal(calls[1].options.signal.aborted, false);
  context.closeEventStream();
  assert.equal(calls[0].options.signal.aborted, true);
  assert.equal(calls[1].options.signal.aborted, true);
});

test("the member preview deduplicates in-flight loads and retries failures on selection", async () => {
  const path = "/v1/sessions/worker/branches/main";
  for (const failure of ["HTTP 500", "fetch rejection"]) {
    let peek = "lead";
    const first = Promise.withResolvers();
    let attempts = 0;
    const { context, calls } = browser(url => {
      if (url.includes("/events?")) return stream([], true);
      assert.equal(url, path);
      return ++attempts === 1 ? first.promise : new Response("worker snapshot");
    });
    const loaded = [];
    const errors = [];
    context.console = { error: (...args) => errors.push(args) };
    Object.assign(context.client, {
      active_team_id: () => 7,
      active_session_uid: () => "lead",
      active_peek_session_uid: () => peek,
      pointer_changed: () => false,
      clear_peek_stream() {},
      load_peek_stream_json(uid, text) { loaded.push([uid, text]); return 19; },
    });
    try {
      context.connectTeamEventStream(7);
      peek = "worker";
      const pending = context.syncMemberPeek();
      await context.syncMemberPeek();
      assert.equal(attempts, 1, failure);
      if (failure === "HTTP 500") first.resolve(new Response(null, { status: 500 }));
      else first.reject(new TypeError("network down"));
      await pending;
      assert.deepEqual(loaded, [], failure);
      assert.deepEqual(errors.map(([, err]) => err.message), failure === "HTTP 500" ? [] : ["network down"]);

      await context.dispatchAndExecute({ type: "pointer_move", x: 1, y: 1 });
      await context.dispatchAndExecute({ type: "wheel", x: 1, y: 1 });
      assert.equal(attempts, 1, failure);
      await context.dispatchAndExecute({ type: "pointer_down", x: 1, y: 1 });
      assert.equal(attempts, 2, failure);
      await turn();
      assert.deepEqual(loaded, [["worker", "worker snapshot"]], failure);
      assert.deepEqual(calls.slice(2).map(({ url }) => url), [path, path, `${path}/events?after=19`], failure);
    } finally {
      context.closeEventStream();
    }
  }
});

test("rejected team worker context and model commands post /v1/commands and reload team snapshot", async () => {
  for (const kind of ["set_context_config", "compact", "select_model"]) {
    for (const payload of [
      { status: "rejected", reason: "member_busy" },
      { code: "invalid_state", message: "member busy" },
    ]) {
      const requests = [];
      const reloads = [];
      const leadResponses = [];
      const { context } = browser((url, init) => {
        requests.push({ url: String(url), method: init?.method || "GET" });
        return {
          ok: false,
          status: 409,
          async text() { return JSON.stringify(payload); },
        };
      });
      context.addressGeneration = 0;
      context.addressLoad = null;
      Object.assign(context.client, {
        active_session_uid: () => "lead-uid",
        active_branch_id: () => "main",
        active_team_id: () => 7,
        handle_action_response_json: (raw) => leadResponses.push(raw),
      });
      context.loadTeamSnapshot = (teamId, keep) => reloads.push([teamId, keep]);
      await context.executeIntent(
        { kind, session_uid: "worker-uid", branch_id: "main", team_id: 7, command: { type: kind } },
        0,
      );
      assert.deepEqual(requests, [{ url: "/v1/commands", method: "POST" }], `${kind} must post /v1/commands`);
      assert.deepEqual(leadResponses, [], `${kind} must not apply worker rejection to Lead state`);
      assert.deepEqual(reloads, [[7, true]], `${kind} must reload team snapshot on ${JSON.stringify(payload)}`);
    }
  }
});

test("a command reply settles only its own operation at the address that sent it", async () => {
  const command = { type: "action", instance: "host", action_id: "sandbox_keep_denied", op: "op-1", view_revision: 1,
    addr: { session: "example", branch: "main" } };
  const rejected = { status: "rejected", code: "denied", message: "No" };
  const stale = { status: "stale_view", expected_revision: 1, current_revision: 2 };
  const accepted = { status: "accepted", op_id: "op-1", rev: 2 };
  const moves = {
    none() {},
    generation: (context) => { context.addressGeneration += 1; },
    session: (context) => { context.client.active_session_uid = () => "other"; },
    branch: (context) => { context.client.active_branch_id = () => "topic"; },
    loading: (context) => { context.addressLoad = new AbortController(); },
  };
  const setup = (reply, status = 200) => {
    const log = [], body = Promise.withResolvers();
    const run = browser(() => ({ ok: status === 200, status, text: () => body.promise }));
    Object.assign(run.context.client, {
      handle_action_response_json: (raw, op) => log.push([JSON.parse(raw).status, op]),
      release_sandbox_op: (op) => log.push(["release", op]),
      set_connection_auth_required: () => log.push(["sign-in"]),
    });
    run.context.loadBranchSnapshot = (...address) => log.push(["snapshot", ...address]);
    return { ...run, log, answer: () => body.resolve(JSON.stringify(reply)) };
  };
  for (const [move, change] of Object.entries(moves)) {
    for (const reply of [rejected, stale, accepted]) {
      const label = `${move}, ${reply.status}`;
      const { context, calls, events, log, answer } = setup(reply);
      const running = context.executeIntent({ kind: "host_command", command }, 0);
      assert.equal(calls.length, 1, label);
      change(context);
      answer();
      await running;
      const here = [[reply.status, "op-1"], ...(reply === stale ? [["snapshot", "example", "main"]] : [])];
      assert.deepEqual(log, move === "none" ? here : reply === accepted ? [] : [["release", "op-1"]], label);
      assert.deepEqual(events, [], label);
    }
    if (move === "none") continue;
    const { context, calls, events, log } = setup(rejected);
    change(context);
    await context.executeIntent({ kind: "host_command", command }, 0);
    assert.equal(calls.length, 0, move);
    assert.deepEqual(log, [["release", "op-1"]], move);
    assert.deepEqual(events, ["This action belongs to an earlier view. Refresh and try again."], move);
  }

  const compact = setup(rejected);
  compact.answer();
  await compact.context.executeIntent({ kind: "compact", session_uid: "example", branch_id: "main",
    command: { type: "compact", op: "op-2" } });
  assert.deepEqual(compact.log, [["rejected", "op-2"]]);

  for (const [intent, settled] of [
    [{ kind: "keep_btw", session_uid: "example", branch_id: "main", req: 1, op_id: "op-3", question: "q", answer: "a" }, "btw_kept"],
    [{ kind: "resolve_approval", approval: { call_node_id: 2 }, decision: "allow" }, "approval_resolved"],
  ]) {
    for (const status of [401, 409]) {
      const { context, uiEvents, log, answer } = setup(rejected, status);
      answer();
      await context.executeIntent(intent);
      assert.deepEqual(log, status === 401 ? [["sign-in"]] : [], intent.kind);
      assert.deepEqual(uiEvents.map(({ type, ok, message }) => [type, ok, message]), [[settled, false, "No"]]);
    }
  }
});

const imageHash = (n) => n.toString(16).padStart(64, "0");
const imageAt = (n, y = 100, edge = 100) => ({ op: "image", hash: imageHash(n), rect: { x: 0, y, w: edge, h: edge } });
const range = (from, count) => Array.from({ length: count }, (_, i) => from + i);

// Runs the image cache over a 1000 by 800 stage. Each `size` blob decodes to counted bitmaps, and
// `hold` keeps the answer for one image open until its request aborts.
function imageBrowser({ size = 320, hold = () => false, reply = () => null } = {}) {
  const fetched = new Map();
  const signals = new Map();
  const bitmaps = [];
  const drawn = new Set();
  const bitmap = (hash, width) => {
    const made = { hash, width, height: width, closed: 0, close() { this.closed += 1; } };
    bitmaps.push(made);
    return made;
  };
  const page = browser((url, { signal }) => {
    const hash = url.match(/^\/blob\/([0-9a-f]{64})$/)?.[1];
    if (!hash) return stream([], true);
    const n = parseInt(hash, 16);
    fetched.set(n, (fetched.get(n) ?? 0) + 1);
    signals.set(n, signal);
    if (hold(n)) return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    return reply(n) ?? { ok: true, status: 200, headers: { get: () => "image/png" }, blob: async () => ({ hash }) };
  });
  const { context } = page;
  const paint = {
    save() {}, restore() {}, clip() {}, stroke() {}, beginPath() {}, roundRect() {}, globalAlpha: 1,
    drawImage: ({ hash, closed }) => { assert.equal(closed, 0); drawn.add(parseInt(hash, 16)); },
  };
  Object.assign(context, {
    paint, localPreviews: new Map(), stageViewport: { width: 1000, height: 800 }, devicePixelRatio: 2,
    imagesDirty: false, loadingSceneImages: false, imagePlaceholder: {}, drawIcon() {},
    reducedMotionQuery: { matches: true }, cachedAddress: null, flushDrafts() {},
    createImageBitmap: async (source, options) => bitmap(source.hash, options?.resizeWidth ?? source.width ?? size),
  });
  vm.runInContext([
    source("const MAX_SCENE_IMAGES", "// Local previews"),
    source("function dropSceneImage(", "function drawIcon("),
    source("function requireSignIn(", "async function readHttpText("),
    source("function leavePage(", "function returnToPage("),
    "canLoadImages = true; globalThis.images = sceneImages;",
  ].join("\n"), context);
  const sync = (content, overlay = []) => {
    context.imagesDirty = false;
    context.syncSceneImages(content, overlay);
  };
  return {
    ...page, bitmaps, drawn, signals, sync,
    entry: (n) => context.images.get(imageHash(n)),
    fetches: (n) => fetched.get(n) ?? 0,
    order: () => [...fetched.keys()],
    // Repeats the frame until no image waits, as the renders after each load do.
    async show(content, overlay = []) {
      do {
        sync(content, overlay);
        await turn();
      } while (context.loadingSceneImages || context.imagesDirty);
      drawn.clear();
      for (const cmd of [...content, ...overlay]) if (cmd.op === "image") context.drawSceneImage(paint, cmd);
    },
  };
}

test("images clipped off the screen never keep the ones on it from loading", async () => {
  const page = imageBrowser();
  const clip = { op: "push_clip", rect: { x: 0, y: 44, w: 1000, h: 700 } };
  const commands = [
    clip, ...range(1, 24).map((n) => imageAt(n, -60)), ...range(101, 40).map((n) => imageAt(n)), { op: "pop_clip" },
  ];
  await page.show(commands);
  assert.deepEqual(range(101, 40).filter((n) => !page.drawn.has(n)), []);
  assert.deepEqual(page.order().slice(0, 40), range(101, 40));
  assert.equal(page.entry(1).onScreen, false);

  // More images on the screen than the cache holds all load, and clipped ones find no free slot.
  await page.show([clip, imageAt(500, -60), ...range(601, 140).map((n) => imageAt(n)), { op: "pop_clip" }]);
  assert.deepEqual(range(601, 140).filter((n) => !page.drawn.has(n)), []);
  assert.equal(page.fetches(500), 0);

  // A moving layer keeps the clip around it, and its own clips do not end that clip early.
  const moving = imageBrowser();
  await moving.show([
    clip, { op: "push_layer", offset_x: 300, offset_y: 0, scale: 1, alpha: 1 },
    { op: "push_clip", rect: { x: 1200, y: 0, w: 10, h: 10 } }, imageAt(901), { op: "pop_clip" }, { op: "pop_layer" },
    imageAt(902, -60), { op: "pop_clip" }, imageAt(903, 20, 10),
  ]);
  assert.deepEqual([901, 902, 903].map((n) => moving.entry(n)?.onScreen), [true, false, true]);
});

test("a fast scroll aborts images it left behind and keeps the newest decoded ones", async () => {
  let held = false;
  const page = imageBrowser({ hold: (n) => held && n >= 200 && n < 210 });
  const screen = (from, count) => range(from, count).map((n) => imageAt(n));
  const live = (n) => page.bitmaps.find(({ hash, closed }) => hash === imageHash(n) && !closed);
  await page.show(screen(1, 20));
  await page.show(screen(21, 20));
  held = true;
  page.sync(screen(200, 10));
  await turn();
  const signal = page.signals.get(200);
  assert.deepEqual([signal.aborted, page.context.images.size], [false, 50]);
  await page.show(screen(301, 100));
  assert.deepEqual([signal.aborted, page.context.images.size], [true, 128]);
  assert.deepEqual(range(200, 10).map(page.fetches), [1, ...Array(9).fill(0)]);
  assert.deepEqual(range(301, 100).filter((n) => !page.drawn.has(n)), []);

  // The first screen is the oldest, so 12 of its 20 images made room.
  assert.deepEqual(range(1, 40).filter((n) => !live(n)), range(1, 12));
  await page.show(screen(21, 20));
  assert.deepEqual(range(21, 20).map(page.fetches), Array(20).fill(1));
  await page.show(screen(1, 1));
  assert.equal(page.fetches(1), 2);

  // Dropping a request that drew nothing needs no repaint.
  page.sync(screen(205, 1));
  await turn();
  page.sync(screen(1, 1));
  assert.deepEqual([page.signals.get(205).aborted, page.context.imagesDirty], [true, false]);
});

test("at most four full size images stay decoded, the overlay first, until they shrink or leave", async () => {
  let held = false;
  const page = imageBrowser({ size: 2000, hold: () => held });
  const large = range(1, 5).map((n) => imageAt(n, 100, 400));
  await page.show(large, [imageAt(9)]);
  assert.deepEqual([9, 1, 2, 3, 4, 5].map((n) => Boolean(page.entry(n).full)), [true, true, true, true, false, false]);
  const full = [9, 1, 2, 3].map((n) => page.entry(n).full);
  const small = range(1, 5).map((n) => page.entry(n).bitmap);
  assert.deepEqual([full, small].map((list) => list.map(({ width }) => width)), [Array(4).fill(2000), Array(5).fill(512)]);

  await page.show(range(1, 5).map((n) => imageAt(n)));
  assert.deepEqual(full.map(({ closed }) => closed), [1, 1, 1, 1]);
  assert.deepEqual(small.map(({ closed }) => closed), [0, 0, 0, 0, 0]);

  await page.show([large[0]]);
  const reopened = page.entry(1).full;
  await page.show([]);
  assert.deepEqual([reopened.closed, page.entry(1).full, page.entry(1).bitmap.closed], [1, null, 0]);

  // Leaving while the original still loads frees the loader for the next screen.
  held = true;
  page.sync([large[1]]);
  await turn();
  assert.equal(page.entry(2).fullWanted, true);
  held = false;
  await page.show([imageAt(20)]);
  assert.deepEqual([page.signals.get(2).aborted, page.drawn.has(20)], [true, true]);
});

test("clearing images and leaving the page close every bitmap and stop the open request", async () => {
  for (const leave of ["clearSceneImages", "leavePage"]) {
    let held = false;
    const page = imageBrowser({ size: 2000, hold: () => held });
    const large = imageAt(1, 100, 400);
    await page.show([large, imageAt(2)]);
    held = true;
    page.sync([large, imageAt(2), imageAt(3)]);
    await turn();
    page.context.imagesDirty = false;
    page.context[leave]();
    assert.deepEqual([page.context.images.size, page.context.imagesDirty, page.signals.get(3).aborted], [0, true, true], leave);
    assert.deepEqual(page.bitmaps.filter(({ closed }) => closed !== 1), [], leave);
  }
});

test("an image refused with 401 asks for sign-in, and a reopened stream retries failed images", async () => {
  const refused = imageBrowser({ reply: () => new Response("", { status: 401 }) });
  refused.sync([imageAt(1), imageAt(2)]);
  await turn();
  assert.deepEqual([refused.context.client.connection, refused.context.canLoadImages, refused.context.images.size], ["auth", false, 0]);
  assert.deepEqual([1, 2].map(refused.fetches), [1, 0]);

  let online = false;
  const page = imageBrowser({ reply: () => online ? null : new Response("", { status: 503 }) });
  await page.show([imageAt(1)]);
  await page.show([imageAt(1)]);
  assert.deepEqual([page.entry(1).state, page.fetches(1)], ["failed", 1]);
  online = true;
  page.context.connectStream({ session: "example" }, "/events", 0, () => {});
  await turn();
  assert.equal(page.context.imagesDirty, true);
  await page.show([imageAt(1)]);
  assert.deepEqual([page.drawn.has(1), page.fetches(1)], [true, 2]);
  page.context.closeEventStream();
});

test("sessionless global plugin stream delivers patches, handles 401/BFCache/reconnect, and yields to sessions", async () => {
  const patches = [];
  let renders = 0;
  let settingsReads = 0;
  let initialSessionCalls = 0;
  let status = 200;
  let mode = "open";
  const { context, calls, events, advance } = browser((url) => {
    if (url === "/v1/plugins/events") {
      if (status !== 200) return new Response("Unauthorized", { status });
      if (mode === "patch-and-close") {
        return stream([encoder.encode('data: {"plugin_id":"image-studio","live_state_seq":7}\n\n')], false);
      }
      return stream([encoder.encode('data: {"plugin_id":"image-studio","live_state_seq":8}\n\n')], true);
    }
    return stream([], true);
  });
  vm.runInContext(`let cachedAddress = null;\n${source("function leavePage(", "// The cursor is committed")}`, context);
  context.scheduleRender = () => { renders += 1; };
  context.readGlobalSettings = () => { settingsReads += 1; };
  context.openInitialSession = () => { initialSessionCalls += 1; };
  context.flushDrafts = () => {};
  context.client.ingest_plugin_patch_json = (raw) => { patches.push(JSON.parse(raw)); return true; };

  // clear_session_address connects /v1/plugins/events and dispatches event_stream_opened.
  await context.executeIntent({ kind: "clear_session_address" }, 0);
  await turn();
  assert.equal(calls.at(-1).url, "/v1/plugins/events");
  assert.equal(patches.at(-1).plugin_id, "image-studio");
  assert.ok(events.includes("event_stream_opened"));
  assert.ok(renders > 0);

  // leavePage + returnToPage reconnects /v1/plugins/events and refreshes settings without opening a session.
  const firstStream = calls.at(-1);
  context.leavePage();
  assert.equal(firstStream.options.signal.aborted, true);
  context.returnToPage();
  await turn();
  assert.equal(calls.at(-1).url, "/v1/plugins/events");
  assert.equal(settingsReads, 1);
  assert.equal(initialSessionCalls, 0);

  // reconnectNow on global target reconnects /v1/plugins/events without calling openInitialSession.
  context.reconnectNow();
  await turn();
  assert.equal(calls.at(-1).url, "/v1/plugins/events");
  assert.equal(settingsReads, 2);
  assert.equal(initialSessionCalls, 0);

  // Silent 250ms reconnect when server closes stream after activity (e.g. slow subscriber Lagged).
  mode = "patch-and-close";
  context.reconnectNow();
  await turn();
  const countBeforeRetry = calls.length;
  mode = "open";
  await advance(250);
  assert.equal(calls.length, countBeforeRetry + 1);
  assert.equal(calls.at(-1).url, "/v1/plugins/events");

  // Switching to a session stream aborts the global stream so no dual stream exists.
  const globalStream = calls.at(-1);
  context.connectEventStream("sess-1", "main");
  await turn();
  assert.equal(globalStream.options.signal.aborted, true);
  assert.equal(calls.at(-1).url, "/v1/sessions/sess-1/branches/main/events?after=0");

  // 401 on /v1/plugins/events requires sign-in.
  status = 401;
  context.connectGlobalEventStream();
  await turn();
  assert.equal(context.client.connection, "auth");
  context.closeEventStream();
});
