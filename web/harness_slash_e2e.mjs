#!/usr/bin/env node
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { EventEmitter, once } from "node:events";
import { realpathSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import {
  capture, chromePort, closeChrome, configureReplay, findChrome, fixtureOptions, launchChrome,
  observeWasmEvents, pressKey, replayFrameText, waitForWasmObserver, writeReplayFrame,
} from "../tools/harness_web_e2e.mjs";

const { harnessBin, webDir, screenshotsDir, replay } = await fixtureOptions("web/harness_slash_e2e.mjs", {
  slash: "1200x757", stream: "1200x757",
});

function launch(bin, args, announcement, env) {
  const child = spawn(bin, args, { env, stdio: ["ignore", "ignore", "pipe"] });
  let output = "";
  const ended = once(child, "exit").catch(() => null);
  const ready = new Promise((fulfill, reject) => {
    const timer = setTimeout(() => reject(new Error(`Timed out starting ${bin}\n${output}`)), 15_000);
    const fail = error => {
      clearTimeout(timer);
      reject(error);
    };
    child.once("error", fail);
    child.once("exit", (code, signal) => fail(new Error(`${bin} exited (${code ?? signal})\n${output}`)));
    child.stderr.setEncoding("utf8").on("data", chunk => {
      output = (output + chunk).slice(-16_384);
      const address = output.match(announcement)?.[1];
      if (address) {
        clearTimeout(timer);
        fulfill(address);
      }
    });
  });
  return {
    ready,
    async stop() {
      if (!Number.isSafeInteger(child.pid) || child.pid <= 0 || child.exitCode !== null || child.signalCode !== null) return;
      child.kill("SIGTERM");
      if (!await Promise.race([ended, delay(2000, false, { ref: false })])) {
        child.kill("SIGKILL");
        await ended;
      }
    },
  };
}

async function connectCdp(url) {
  const ws = new WebSocket(url);
  const pending = new Map();
  let next = 0;
  const errors = [];
  const events = new EventEmitter();
  const prompts = [];
  const responses = [];
  const snapshots = [];
  ws.addEventListener("message", ({ data }) => {
    const message = JSON.parse(data);
    const settle = pending.get(message.id);
    if (settle) {
      settle(message.error, message.result);
    } else if (message.method === "Runtime.exceptionThrown") {
      const detail = message.params.exceptionDetails;
      errors.push(detail.exception?.description ?? detail.text);
    } else if (message.method === "Fetch.requestPaused") {
      events.emit(message.method, message.params);
    } else if (message.method === "Page.loadEventFired") {
      events.emit(message.method);
    } else if (message.method === "Network.requestWillBeSent") {
      const { url, postData } = message.params.request;
      const path = new URL(url).pathname;
      if (path === "/v1/commands" && postData) {
        const command = JSON.parse(postData);
        if (command.type === "prompt") prompts.push(command);
      }
      if (/^\/v1\/sessions\/[^/]+\/branches\/[^/]+$/.test(path)) snapshots.push(path);
    } else if (message.method === "Network.responseReceived") {
      responses.push(message.params.response);
    }
  });
  ws.addEventListener("close", () => {
    for (const settle of pending.values()) settle({ message: "CDP socket closed" });
  });
  await new Promise((fulfill, reject) => {
    const timer = setTimeout(() => reject(new Error("CDP connection timed out")), 5000);
    ws.addEventListener("open", () => { clearTimeout(timer); fulfill(); }, { once: true });
    ws.addEventListener("error", () => { clearTimeout(timer); reject(new Error("CDP connection failed")); }, { once: true });
  });
  return {
    errors,
    events,
    prompts,
    responses,
    snapshots,
    close: () => ws.close(),
    send(method, params = {}) {
      return new Promise((fulfill, reject) => {
        const id = ++next;
        const finish = (error, result) => {
          clearTimeout(timer);
          pending.delete(id);
          if (error) reject(new Error(`${method}: ${error.message}`));
          else fulfill(result);
        };
        const timer = setTimeout(() => finish({ message: "CDP command timed out" }), 18_000);
        pending.set(id, finish);
        ws.send(JSON.stringify({ id, method, params }));
      });
    },
  };
}

const chrome = await findChrome();
const tmp = await mkdtemp(join(realpathSync(tmpdir()), "vf-slash-e2e-"));
const workspace = join(tmp, "workspace");
const otherWorkspace = join(tmp, "other-workspace");
const pluginDir = join(workspace, ".vf");
const manifestPath = join(pluginDir, "plugin.toml");
const mock = createServer(async (req, res) => {
  if (req.method !== "POST" || req.url !== "/v1/chat/completions") {
    res.writeHead(404).end();
    return;
  }
  for await (const _chunk of req) { /* consume the request */ }
  res.writeHead(200, { "content-type": "text/event-stream" });
  const chunk = (delta, finish_reason) => `data: ${JSON.stringify({
    id: "slash-fixture", object: "chat.completion.chunk", model: "slash-fixture",
    choices: [{ index: 0, delta, finish_reason }],
  })}\n\n`;
  if (replay?.scene === "stream") {
    writeReplayFrame(delta => res.write(chunk(delta, null)), replay.streamFrame);
    return;
  }
  res.end(chunk({ role: "assistant", content: "Fixture reply" }, "stop") + "data: [DONE]\n\n");
});

let harness;
let browser;
let cdp;
async function runSlash() {
  await Promise.all([mkdir(pluginDir, { recursive: true }), mkdir(otherWorkspace)]);
  await writeFile(manifestPath, `
id = "repo.slash"
version = "1"

[capabilities]
commands = ["audit", "tree"]

[[command]]
name = "audit"
description = "Review the current changes"
template = 'Review this fixture'

[[command]]
name = "tree"
description = "Shadowed tree"
template = 'This fixture must not send'

[[keybinding]]
chord = "Mod+Alt+J"
command = "audit"
`);

  mock.listen(0, "127.0.0.1");
  await once(mock, "listening");
  const env = { ...process.env, VF_HARNESS_API_KEY: "" };
  delete env.VF_HARNESS_TOKEN;
  harness = launch(harnessBin, [
    "serve", "--listen", "127.0.0.1:0", "--protocol", "chat", "--model", "slash-fixture",
    "--base-url", `http://127.0.0.1:${mock.address().port}/v1`,
    "--data-dir", join(tmp, "data"), ...(webDir === null ? [] : ["--web-dir", webDir]),
  ], /listening on (http:\/\/127\.0\.0\.1:\d+)/, env);
  browser = launchChrome(chrome, join(tmp, "chrome"), "1200,900");
  const [base, port] = await Promise.all([harness.ready, chromePort(browser)]);
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`, { signal: AbortSignal.timeout(5000) })).json();
  const tab = targets.find(target => target.type === "page");
  assert(tab, "Chromium started without a page");
  cdp = await connectCdp(tab.webSocketDebuggerUrl);
  await Promise.all(["Page", "Runtime", "Network"].map(domain => cdp.send(`${domain}.enable`)));
  if (replay) {
    await configureReplay(cdp, replay);
  } else {
    await cdp.send("Emulation.setEmulatedMedia", {
      features: [{ name: "prefers-color-scheme", value: "light" }],
    });
  }
  await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: `
    globalThis.slashFixture = { frame: null, events: [], forkReplies: [] };
    (${observeWasmEvents.toString()})(({ ev }) => slashFixture.events.push(ev));
    const requestFrame = window.requestAnimationFrame.bind(window);
    let pendingFrame = null;
    let activeFrame = null;
    window.requestAnimationFrame = callback => {
      if (pendingFrame === null) {
        // A native callback marks the start of the batch. Frame timestamps can repeat.
        pendingFrame = { renders: 0 };
        requestFrame(() => { pendingFrame = null; });
      }
      const frame = pendingFrame;
      return requestFrame(timestamp => {
        activeFrame = frame;
        try { callback(timestamp); } finally { activeFrame = null; }
      });
    };
    const fixtureParse = JSON.parse;
    JSON.parse = function (...args) {
      const out = fixtureParse.apply(this, args);
      if (out?.scene?.hit_regions) {
        const previous = slashFixture.frame?.scene;
        slashFixture.frame = { ...out, scene: {
          ...out.scene,
          commands: out.content_unchanged && previous ? previous.commands : out.scene.commands,
          overlay: out.overlay_unchanged && previous ? previous.overlay : out.scene.overlay,
        } };
        slashFixture.sequence = (slashFixture.sequence ?? 0) + 1;
        if (activeFrame === null) {
          slashFixture.outsideVsync = true;
        } else {
          activeFrame.renders += 1;
          slashFixture.maxPasses = Math.max(slashFixture.maxPasses ?? 0, activeFrame.renders);
        }
        if (slashFixture.frame.scene.overlay.some(item => item.op === "text" && item.text === "/recovery")) {
          slashFixture.firstRecoveryFrame ??= slashFixture.frame;
        }
      }
      if ((typeof out?.branch === "string" && Number.isSafeInteger(out.node) && Number.isSafeInteger(out.seq)) ||
          (out?.code === "invalid" && typeof out.message === "string" && out.message.includes("branch name is empty"))) {
        slashFixture.forkReplies.push(out);
      }
      return out;
    };
    performance.setResourceTimingBufferSize(2000);
  ` });

  async function api(path, body) {
    const response = await fetch(base + path, {
      signal: AbortSignal.timeout(5000),
      ...(body === undefined ? {} : {
        method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
      }),
    });
    assert.equal(response.status, 200, await response.clone().text());
    return response.json();
  }

  async function evaluate(expression) {
    const reply = await cdp.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    assert(!reply.exceptionDetails, reply.exceptionDetails?.exception?.description ?? "Browser evaluation failed");
    return reply.result.value;
  }

  async function visible(description, expression) {
    return evaluate(`new Promise((fulfill, reject) => {
      const start = document.timeline.currentTime;
      function check() {
        const observed = (${expression});
        if (observed) fulfill(observed);
        else if (document.timeline.currentTime - start > 15000) reject(Error(${JSON.stringify(`Missing ${description}`)}));
        else requestAnimationFrame(check);
      }
      check();
    })`);
  }

  const hit = (name) => `slashFixture.frame?.scene.hit_regions.find(item =>
    item.action === "composer:run_slash" && item.id.endsWith(${JSON.stringify(name)}))`;
  const hitId = id => `slashFixture.frame?.scene.hit_regions.find(item => item.id === ${JSON.stringify(id)} || item.action === ${JSON.stringify(id)})`;
  const branchPath = addr => `/v1/sessions/${encodeURIComponent(addr.session)}/branches/${encodeURIComponent(addr.branch)}`;
  const activeAddress = `(() => {
    const query = new URL(location.href).searchParams;
    // The Topbar branch chip names the branch once a session has more than one. A session with one
    // branch has only main.
    const active = (${hitId("topbar:branch")});
    return {
      session: query.get("session"), branch: query.get("branch") || "main",
      renderedBranch: active ? active.payload : "main",
    };
  })()`;
  const matchingAddress = address => `(() => {
    const active = ${activeAddress};
    return active.session === ${JSON.stringify(address.session)} &&
      active.branch === ${JSON.stringify(address.branch)} && active.renderedBranch === active.branch;
  })()`;
  const background = `(() => {
    const { commands, width, height } = slashFixture.frame.scene;
    return commands.find(item => item.op === "fill_rect" && item.rect.x === 0 && item.rect.y === 0 &&
      item.rect.w === width && item.rect.h === height)?.color;
  })()`;
  const defaultBackground = (await api("/assets/theme-tokens.json")).themes[replay?.theme ?? "light"].paper.hex;
  const addr = await api("/v1/sessions", { cwd: workspace });
  const other = await api("/v1/sessions", { cwd: otherWorkspace });

  async function loadedDocument(address, safe, responseStart) {
    await visible("interactive Wasm composer", `
      globalThis.slashFixture?.frame && (${matchingAddress(address)}) &&
      (new URL(location.href).searchParams.get("safe") === "1") === ${safe} &&
      slashFixture.frame.safe_mode === ${safe} &&
      !slashFixture.frame.composer_disabled && !slashFixture.frame.security_dialog_open &&
      performance.getEntriesByType("resource").some(entry =>
        new URL(entry.name).pathname === "/pkg/vf_web_bg.wasm" && (entry.responseStatus === 200 || entry.responseStatus === 304)) &&
      performance.getEntriesByType("resource").some(entry =>
        new URL(entry.name).pathname === ${JSON.stringify(branchPath(address))} && entry.responseStatus === 200)`);
    assert(cdp.responses.slice(responseStart).some(response =>
      new URL(response.url).pathname === "/pkg/vf_web_bg.wasm" && (response.status === 200 || response.status === 304)));
    await useSingleAgent();
  }

  // Every empty session starts as a team. These checks run a single agent, picked from the last
  // row of the permission menu as a person does.
  async function useSingleAgent() {
    const team = 'slashFixture.frame?.composer_placeholder === "Brief the team"';
    if (!(await evaluate(team))) return;
    await clickSettled("permission button", hitId("composer:perm_menu"));
    await clickSettled("Single agent row", hitId("launchpad:mode:single"));
    await visible("a single agent", `!(${team})`);
  }

  async function navigate(address) {
    const responseStart = cdp.responses.length;
    const result = await cdp.send("Page.navigate", { url: `${base}/?${new URLSearchParams(address)}` });
    assert(!result.errorText, result.errorText);
    await loadedDocument(address, false, responseStart);
  }

  async function toggleSafeMode(address, safe) {
    await click((await visible("host menu button", hitId("ring0:menu"))).rect);
    const toggle = await visible("Safe Mode row", hitId("host_menu:safe_mode"));
    const responseStart = cdp.responses.length;
    await Promise.all([
      once(cdp.events, "Page.loadEventFired", { signal: AbortSignal.timeout(15000) }),
      click(toggle.rect),
    ]);
    await loadedDocument(address, safe, responseStart);
  }

  async function assertBackground(color) {
    await visible(`viewport background ${color}`, `(${background}) === ${JSON.stringify(color)}`);
  }

  async function type(text) {
    assert(await evaluate(`(() => {
      const input = document.getElementById("vf-composer");
      input.focus();
      return document.activeElement === input;
    })()`));
    await cdp.send("Input.insertText", { text });
  }

  const key = (name, code) => pressKey(cdp, name, code);

  async function confirmExpansion(sent) {
    await visible("expanded draft with focus", `
      document.activeElement === document.getElementById("vf-composer") &&
      document.getElementById("vf-composer").value === "Review this fixture"`);
    assert.equal(cdp.prompts.length, sent);
    await key("Enter", 13);
    await turn(sent + 1);
  }

  async function click(rect) {
    const point = { x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 };
    await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", clickCount: 1, ...point });
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", clickCount: 1, ...point });
  }

  async function clickSettled(description, expression) {
    // The Pulse animation can move the Deck and its slash menu between CDP events.
    const target = await visible(description, `slashFixture.frame?.next_timer_ms == null && (${expression})`);
    await click(target.rect);
  }

  async function turn(count) {
    await visible(`completed turn ${count}`, `slashFixture.events.filter(event =>
      event.type === "run_state" && event.phase === "done").length === ${count}`);
    assert.equal(cdp.prompts.length, count);
    const request = cdp.prompts.at(-1);
    assert.deepEqual(request.addr, addr);
    assert.deepEqual(request.content, [{ type: "text", text: "Review this fixture" }]);
    const snapshot = await api(branchPath(addr));
    const users = snapshot.nodes.filter(node => node.kind === "user");
    assert.deepEqual(users.map(node => node.body), Array(count).fill("Review this fixture"));
  }

  // A draft left on a branch comes back after a reload, so this starts from an empty composer.
  async function typeFresh(text) {
    await evaluate(`(() => {
      const input = document.getElementById("vf-composer");
      input.value = "";
      input.dispatchEvent(new Event("input", { bubbles: true }));
    })()`);
    await type(text);
  }

  async function assertBuiltinsOnly() {
    await typeFresh("/");
    await visible("built-in tree command", hit("/tree"));
    assert.equal(await evaluate(`Boolean(${hit("/audit")})`), false);
  }

  await navigate(addr);
  await waitForWasmObserver(evaluate);
  if (replay) {
    if (replay.scene === "stream") {
      await type("What changed?");
      await key("Enter", 13);
      const answer = replayFrameText(replay.streamFrame);
      await visible(answer, `[...slashFixture.frame?.scene.commands ?? [], ...slashFixture.frame?.scene.overlay ?? []].some(item =>
        item.op === "text" && item.text.includes(${JSON.stringify(answer)}))`);
      assert((await api(branchPath(addr))).run, "The captured stream must still be running");
    } else {
      await type("/");
      await visible("project command and built-in tree", `(${hit("/audit")}) && (${hit("/tree")})`);
    }
    await capture(cdp, screenshotsDir, replay.scene, replay, addr.session);
    assert.deepEqual(cdp.errors, []);
    console.log(`PASS scene ${replay.scene}`);
    return;
  }
  await assertBackground(defaultBackground);
  await type("/aud");
  await visible("project command and description", `(${hit("/audit")}) &&
    [...slashFixture.frame.scene.commands, ...(slashFixture.frame.scene.overlay ?? [])].some(item => item.op === "text" && item.text.includes("Review the current changes"))`);
  await key("Tab", 9);
  await visible("Tab completion", 'document.getElementById("vf-composer").value === "/audit"');
  assert.equal(cdp.prompts.length, 0);
  await key("Enter", 13);
  await confirmExpansion(0);

  await type("/aud");
  await clickSettled("settled project command", hit("/audit"));
  await confirmExpansion(1);

  await type("/audit");
  await clickSettled("settled Composer Send", hitId("composer:send"));
  await confirmExpansion(2);

  const modifiers = await evaluate( '(navigator.userAgentData?.platform === "macOS" || /Macintosh|iPad|iPhone/.test(navigator.userAgent)) ? 5 : 3' );
  const shortcut = { key: "j", code: "KeyJ", modifiers, windowsVirtualKeyCode: 74 };
  await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", ...shortcut });
  await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", ...shortcut });
  await confirmExpansion(3);

  await type("/");
  await visible("built-in tree command", hit("/tree"));
  assert.equal(await evaluate(`[...slashFixture.frame.scene.commands, ...(slashFixture.frame.scene.overlay ?? [])].some(item =>
    item.op === "text" && item.text.includes("Shadowed tree"))`), false);
  // Queue invalidations in one browser task and observe the frame that consumes them.
  const passes = await evaluate(`new Promise(resolve => {
    const before = slashFixture.sequence;
    for (let i = 0; i < 3; i++) window.dispatchEvent(new Event("resize"));
    requestAnimationFrame(() => {
      const resizeRenders = slashFixture.sequence - before;
      requestAnimationFrame(() => resolve({
        resizeRenders,
        outsideVsync: slashFixture.outsideVsync ?? false,
        maxPasses: slashFixture.maxPasses,
      }));
    });
  })`);
  assert.deepEqual(passes, { resizeRenders: 1, outsideVsync: false, maxPasses: 1 },
    "Expected one render per VSync");

  // The synchronous width hook must fit real glyphs on the first frame and subsequent frames.
  await visible("unclipped command names on the first and subsequent frame", `(() => {
    if (!slashFixture.firstRecoveryFrame) return false;
    const ctx = document.getElementById("vf-layer-content").getContext("2d");
    const whole = frame => {
      const clips = [];
      const names = [];
      for (const item of [...frame.scene.commands, ...(frame.scene.overlay ?? [])]) {
        if (item.op === "push_clip") clips.push(item.rect);
        else if (item.op === "pop_clip") clips.pop();
        else if (item.op === "text" && item.text.startsWith("/") &&
          /^[a-z][a-z0-9_-]*$/i.test(item.text.slice(1))) {
          ctx.save();
          ctx.font = item.weight + " " + item.size + 'px system-ui, -apple-system, "Segoe UI", sans-serif';
          const right = item.x + ctx.measureText(item.text).actualBoundingBoxRight;
          ctx.restore();
          if (clips.some(clip => clip.x > item.x || clip.x + clip.w < right)) return null;
          names.push(item.text);
        }
      }
      return names.includes("/recovery") && names.includes("/tree") ? names : null;
    };
    return whole(slashFixture.firstRecoveryFrame) && whole(slashFixture.frame);
  })()`);
  await capture(cdp, screenshotsDir, "slash-project-command");
  const snapshot = await api(branchPath(addr));
  await api("/v1/commands", {
    type: "action", addr, instance: "host", op: "slash-fixture-disable",
    view_revision: snapshot.view_revision, action_id: "toggle_plugin_disabled",
    input: { plugin_id: "repo.slash", disabled: true },
  });
  await visible("disabled project command removed by SSE", `
    slashFixture.events.some(event => event.type === "doc_patch" && event.value?.disabled &&
      event.plugin_id === "repo.slash") && (${hit("/tree")}) && !(${hit("/audit")})`);
  await assertBackground(defaultBackground);
  await capture(cdp, screenshotsDir, "slash-builtins-only");
  await navigate(other);
  await assertBuiltinsOnly();
  await assertBackground(defaultBackground);

  await navigate(addr);
  await assertBuiltinsOnly();
  await assertBackground(defaultBackground);
  const disabled = await api(branchPath(addr));
  await api("/v1/commands", {
    type: "action", addr, instance: "host", op: "slash-fixture-enable",
    view_revision: disabled.view_revision, action_id: "toggle_plugin_disabled",
    input: { plugin_id: "repo.slash", disabled: false },
  });
  await visible("enabled project command restored by SSE", `
    slashFixture.events.some(event => event.type === "doc_patch" && event.value?.disabled === false &&
      event.plugin_id === "repo.slash") && (${hit("/audit")})`);
  await assertBackground(defaultBackground);
  await toggleSafeMode(addr, true);
  await assertBuiltinsOnly();
  await assertBackground(defaultBackground);
  await toggleSafeMode(addr, false);
  await assertBackground(defaultBackground);
  await typeFresh("/");
  await visible("re-enabled project command", hit("/audit"));
  await rm(manifestPath);
  await api(branchPath(addr));
  await visible("removed project command cleared by SSE", `
    slashFixture.events.some(event => event.type === "doc_patch" && event.value?.removed &&
      event.plugin_id === "repo.slash") && (${hit("/tree")}) && !(${hit("/audit")})`);
  await assertBackground(defaultBackground);

  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1200, height: 900, deviceScaleFactor: 1, mobile: false,
  });
  const draftInput = 'document.getElementById("vf-composer").value';
  await type("tree");
  await visible("tree command in the composer", `${draftInput} === "/tree" && (${hit("/tree")})`);
  await key("Enter", 13);
  await visible("empty draft and focused tree search", `
    slashFixture.frame.composer_text === "" &&
    document.activeElement?.getAttribute("aria-label") === "Search session tree"`);
  await key("Escape", 27);
  await visible("composer restores the empty draft", `${draftInput} === "" && !(${hitId("nav:panel")})`);
  const draft = "Draft kept on the source branch";

  await cdp.send("Fetch.enable", { patterns: [{ urlPattern: `${base}/v1/commands` }] });

  async function afterPaint() {
    await evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true))))");
  }

  async function assertAddress(address) {
    assert.deepEqual(await evaluate(activeAddress), { ...address, renderedBranch: address.branch });
  }

  async function pauseFork(source, at) {
    await evaluate('document.getElementById("vf-composer").select()');
    await type("/fork");
    await visible("built-in fork command", hit("/fork"));
    const replyIndex = await evaluate("slashFixture.forkReplies.length");
    const snapshotIndex = cdp.snapshots.length;
    const [paused] = await Promise.all([
      once(cdp.events, "Fetch.requestPaused", { signal: AbortSignal.timeout(5000) }),
      key("Enter", 13),
    ]);
    const [{ requestId, request }] = paused;
    assert.equal(request.method, "POST");
    const command = JSON.parse(request.postData);
    assert.equal(command.type, "fork");
    assert.deepEqual(command.addr, source);
    assert.equal(command.at, at);
    await afterPaint();
    await type(draft);
    await assertAddress(source);
    assert.deepEqual(cdp.snapshots.slice(snapshotIndex), []);
    return { requestId, command, replyIndex, snapshotIndex };
  }

  async function forkReply(fork) {
    const reply = await visible("fork response consumed by the browser", `slashFixture.forkReplies[${fork.replyIndex}]`);
    await afterPaint();
    return reply;
  }

  const source = await api(branchPath(addr));
  const rejected = await pauseFork(addr, source.head);
  assert.equal(await evaluate(draftInput), draft);
  // Keep the browser action real and ask the server to reject this one request.
  await cdp.send("Fetch.continueRequest", {
    requestId: rejected.requestId,
    postData: Buffer.from(JSON.stringify({ ...rejected.command, name: "" })).toString("base64"),
  });
  assert.equal((await forkReply(rejected)).code, "invalid");
  await assertAddress(addr);
  assert.equal(await evaluate(draftInput), draft);
  assert.deepEqual(cdp.snapshots.slice(rejected.snapshotIndex), []);
  assert.deepEqual((await api(branchPath(addr))).branches, source.branches);

  const accepted = await pauseFork(addr, source.head);
  await cdp.send("Fetch.continueRequest", { requestId: accepted.requestId });
  const receipt = await forkReply(accepted);
  const forked = { session: addr.session, branch: receipt.branch };
  assert.notEqual(forked.branch, accepted.command.name);
  assert.notEqual(forked.branch, addr.branch);
  await visible("checkout of the server-assigned fork", matchingAddress(forked));
  assert.deepEqual(cdp.snapshots.slice(accepted.snapshotIndex), [branchPath(forked)]);
  assert.equal((await api(branchPath(forked))).head, source.head);

  const stale = await pauseFork(forked, source.head);
  const checkout = await visible("the other session in the rail", `slashFixture.frame?.scene.hit_regions.find(
    item => item.action === "sessions:open" && item.payload === ${JSON.stringify(other.session)})`);
  await click(checkout.rect);
  await visible("other session active while Fork waits", matchingAddress(other));
  await cdp.send("Fetch.continueRequest", { requestId: stale.requestId });
  const late = await forkReply(stale);
  assert.notEqual(late.branch, addr.branch);
  assert.notEqual(late.branch, forked.branch);
  await assertAddress(other);
  assert.deepEqual(cdp.snapshots.slice(stale.snapshotIndex), [branchPath(other)]);
  assert.equal((await api(branchPath({ session: addr.session, branch: late.branch }))).head, source.head);
  assert.equal(cdp.prompts.length, 4);
  await cdp.send("Fetch.disable");
  assert.deepEqual(cdp.errors, []);
  console.log("PASS Wasm slash actions, default theme, and delayed fork navigation");
}

try {
  await runSlash();
} finally {
  const stopped = await Promise.allSettled([closeChrome(browser, cdp), harness?.stop()]);
  mock.closeAllConnections();
  await new Promise(fulfill => mock.close(fulfill));
  for (const result of stopped) {
    if (result.status === "rejected") throw result.reason;
  }
  await rm(tmp, { recursive: true, force: true });
}
