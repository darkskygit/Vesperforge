#!/usr/bin/env node
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { EventEmitter, once } from "node:events";
import { access, mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { parseArgs } from "node:util";

const { values } = parseArgs({ options: {
  "harness-bin": { type: "string" },
  "web-dir": { type: "string" },
  "screenshots-dir": { type: "string" },
} });
assert(values["harness-bin"],
  "Usage: node web/harness_slash_e2e.mjs --harness-bin PATH [--web-dir PATH]");
const harnessBin = resolve(values["harness-bin"]);
const webDir = values["web-dir"] === undefined ? null : resolve(values["web-dir"]);
const projectBackground = "#FFF8FD";
if (webDir !== null) {
  await Promise.all(["boot.js", "pkg/vf_web.js", "pkg/vf_web_bg.wasm"].map(path => access(join(webDir, path))));
}

async function chromeBinary() {
  const candidates = process.env.CHROME_BIN ? [process.env.CHROME_BIN] : [
    "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
  ];
  for (const candidate of candidates) {
    try {
      await access(candidate);
      return candidate;
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }
  throw new Error("Set CHROME_BIN to a Chromium executable");
}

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

const chrome = await chromeBinary();
const tmp = await mkdtemp(join(tmpdir(), "vf-slash-e2e-"));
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
  res.end(`data: ${JSON.stringify({
    id: "slash-fixture", object: "chat.completion.chunk", model: "slash-fixture",
    choices: [{ index: 0, delta: { role: "assistant", content: "Fixture reply" }, finish_reason: "stop" }],
  })}\n\ndata: [DONE]\n\n`);
});

let harness;
let browser;
let cdp;
try {
  await Promise.all([mkdir(pluginDir, { recursive: true }), mkdir(otherWorkspace)]);
  await writeFile(manifestPath, `
id = "repo.slash"
version = "1"

[[command]]
name = "review"
description = "Review the current changes"
template = 'Review this fixture'

[[command]]
name = "tree"
description = "Shadowed tree"
template = 'This fixture must not send'

[[keybinding]]
chord = "Mod+Alt+J"
command = "review"

[theme.colors]
background = "${projectBackground}"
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
  browser = launch(chrome, [
    "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=0",
    "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
    "--window-size=1200,900", `--user-data-dir=${join(tmp, "chrome")}`, "about:blank",
  ], /DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)/);
  const [base, port] = await Promise.all([harness.ready, browser.ready]);
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`, { signal: AbortSignal.timeout(5000) })).json();
  const tab = targets.find(target => target.type === "page");
  assert(tab, "Chromium started without a page");
  cdp = await connectCdp(tab.webSocketDebuggerUrl);
  await Promise.all(["Page", "Runtime", "Network"].map(domain => cdp.send(`${domain}.enable`)));
  await cdp.send("Network.setCacheDisabled", { cacheDisabled: true });
  await cdp.send("Emulation.setEmulatedMedia", {
    features: [{ name: "prefers-color-scheme", value: "light" }],
  });
  await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: `
    globalThis.slashFixture = { frame: null, events: [], forkReplies: [] };
    const fixtureParse = JSON.parse;
    JSON.parse = function (...args) {
      const out = fixtureParse.apply(this, args);
      if (out?.scene?.hit_regions) slashFixture.frame = out;
      if (out?.ev?.type) slashFixture.events.push(out.ev);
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
      const start = performance.now();
      function check() {
        const observed = (${expression});
        if (observed) fulfill(observed);
        else if (performance.now() - start > 15000) reject(Error(${JSON.stringify(`Missing ${description}`)}));
        else requestAnimationFrame(check);
      }
      check();
    })`);
  }

  const hit = (name) => `slashFixture.frame?.scene.hit_regions.find(item =>
    item.action === "composer:run_slash" && item.id.endsWith(${JSON.stringify(name)}))`;
  const hitId = id => `slashFixture.frame?.scene.hit_regions.find(item => item.id === ${JSON.stringify(id)})`;
  const branchPath = addr => `/v1/sessions/${encodeURIComponent(addr.session)}/branches/${encodeURIComponent(addr.branch)}`;
  const activeAddress = `(() => {
    const query = new URL(location.href).searchParams;
    const active = (${hitId("ring0:branch_chip")});
    return { session: query.get("session"), branch: query.get("branch") || "main", renderedBranch: active?.payload };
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
  const defaultBackground = (await api("/assets/theme-tokens.json")).themes.light.background.hex;
  assert.notEqual(projectBackground, defaultBackground);
  const addr = await api("/v1/sessions", { cwd: workspace });
  const other = await api("/v1/sessions", { cwd: otherWorkspace });

  async function loadedDocument(address, safe, responseStart) {
    await visible("interactive Wasm composer", `
      globalThis.slashFixture?.frame && (${matchingAddress(address)}) &&
      (new URL(location.href).searchParams.get("safe") === "1") === ${safe} &&
      slashFixture.frame.safe_mode === ${safe} &&
      !slashFixture.frame.composer_disabled && !slashFixture.frame.security_dialog_open &&
      performance.getEntriesByType("resource").some(entry =>
        new URL(entry.name).pathname === "/pkg/vf_web_bg.wasm" && entry.responseStatus === 200)`);
    assert(cdp.responses.slice(responseStart).some(response =>
      new URL(response.url).pathname === "/pkg/vf_web_bg.wasm" && response.status === 200));
  }

  async function navigate(address) {
    const responseStart = cdp.responses.length;
    const result = await cdp.send("Page.navigate", { url: `${base}/?${new URLSearchParams(address)}` });
    assert(!result.errorText, result.errorText);
    await loadedDocument(address, false, responseStart);
  }

  async function toggleSafeMode(address, safe) {
    const toggle = await visible("Safe Mode switch", hitId("ring0:safe_mode"));
    const responseStart = cdp.responses.length;
    await Promise.all([
      once(cdp.events, "Page.loadEventFired", { signal: AbortSignal.timeout(15000) }),
      click(toggle.rect),
    ]);
    await loadedDocument(address, safe, responseStart);
  }

  async function assertBackground(color) {
    assert.equal(await evaluate(background), color, "Rendered viewport background");
  }

  async function type(text) {
    assert(await evaluate(`(() => {
      const input = document.getElementById("vf-composer");
      input.focus();
      return document.activeElement === input;
    })()`));
    await cdp.send("Input.insertText", { text });
  }

  async function key(key, windowsVirtualKeyCode) {
    const event = { key, code: key, windowsVirtualKeyCode };
    await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", ...event });
    await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", ...event });
  }

  async function capture(name) {
    const directory = values["screenshots-dir"];
    if (!directory) return;
    await mkdir(directory, { recursive: true });
    const { data } = await cdp.send("Page.captureScreenshot", { format: "png" });
    await writeFile(join(directory, `${name}.png`), Buffer.from(data, "base64"));
  }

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

  async function assertBuiltinsOnly() {
    await type("/");
    await visible("built-in tree command", hit("/tree"));
    assert.equal(await evaluate(`Boolean(${hit("/review")})`), false);
  }

  await navigate(addr);
  await assertBackground(projectBackground);
  await type("/revi");
  await visible("project command and description", `(${hit("/review")}) &&
    slashFixture.frame.scene.commands.some(item => item.op === "text" && item.text.includes("Review the current changes"))`);
  await key("Tab", 9);
  await visible("Tab completion", 'document.getElementById("vf-composer").value === "/review"');
  assert.equal(cdp.prompts.length, 0);
  await key("Enter", 13);
  await confirmExpansion(0);

  await type("/revi");
  await click((await visible("clickable project command", hit("/review"))).rect);
  await confirmExpansion(1);

  await type("/review");
  const send = await visible("Composer Send", `slashFixture.frame.scene.hit_regions.find(
    item => item.action === "composer:send")`);
  await click(send.rect);
  await confirmExpansion(2);

  const modifiers = await evaluate('navigator.platform.includes("Mac") ? 5 : 3');
  const shortcut = { key: "j", code: "KeyJ", modifiers, windowsVirtualKeyCode: 74 };
  await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", ...shortcut });
  await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", ...shortcut });
  await confirmExpansion(3);

  await type("/");
  await visible("built-in tree command", hit("/tree"));
  assert.equal(await evaluate(`slashFixture.frame.scene.commands.some(item =>
    item.op === "text" && item.text.includes("Shadowed tree"))`), false);
  await visible("unclipped Recovery command after measuring its label", `(() => {
    const commands = slashFixture.frame.scene.commands;
    const index = commands.findIndex(item => item.op === "text" && item.text === "/recovery");
    const clip = commands[index - 1];
    if (clip?.op !== "push_clip") return false;
    const label = commands[index];
    const ctx = document.getElementById("vf-stage").getContext("2d");
    ctx.save();
    ctx.font = label.weight + " " + label.size + 'px system-ui, -apple-system, "Segoe UI", sans-serif';
    const right = ctx.measureText(label.text).actualBoundingBoxRight;
    ctx.restore();
    return clip.rect.x + clip.rect.w >= label.x + right;
  })()`);
  await capture("slash-project-command");
  const snapshot = await api(branchPath(addr));
  await api("/v1/commands", {
    type: "action", addr, instance: "host", op: "slash-fixture-disable",
    view_revision: snapshot.view_revision, action_id: "toggle_plugin_disabled",
    input: { plugin_id: "repo.slash", disabled: true },
  });
  await visible("disabled project command removed by SSE", `
    slashFixture.events.some(event => event.type === "doc_patch" && event.value?.disabled &&
      event.plugin_id === "repo.slash") && (${hit("/tree")}) && !(${hit("/review")})`);
  await assertBackground(defaultBackground);
  await capture("slash-builtins-only");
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
      event.plugin_id === "repo.slash") && (${hit("/review")})`);
  await assertBackground(projectBackground);
  await toggleSafeMode(addr, true);
  await assertBuiltinsOnly();
  await assertBackground(defaultBackground);
  await toggleSafeMode(addr, false);
  await assertBackground(projectBackground);
  await type("/");
  await visible("re-enabled project command", hit("/review"));
  await rm(manifestPath);
  await api(branchPath(addr));
  await visible("removed project command cleared by SSE", `
    slashFixture.events.some(event => event.type === "doc_patch" && event.value?.removed &&
      event.plugin_id === "repo.slash") && (${hit("/tree")}) && !(${hit("/review")})`);
  await assertBackground(defaultBackground);

  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1200, height: 900, deviceScaleFactor: 1, mobile: false,
  });
  const draftInput = 'document.getElementById("vf-composer").value';
  await type("tree");
  await visible("tree command in the composer", `${draftInput} === "/tree" && (${hit("/tree")})`);
  await key("Enter", 13);
  await visible("empty composer after opening the tree", `${draftInput} === ""`);
  const draft = "Draft kept on the source branch";
  await type(draft);

  await cdp.send("Fetch.enable", { patterns: [{ urlPattern: `${base}/v1/commands` }] });

  async function afterPaint() {
    await evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true))))");
  }

  async function assertAddress(address) {
    assert.deepEqual(await evaluate(activeAddress), { ...address, renderedBranch: address.branch });
  }

  async function pauseFork(source, at) {
    const button = await visible("tree Fork button", hitId("tree:fork_btn"));
    const replyIndex = await evaluate("slashFixture.forkReplies.length");
    const snapshotIndex = cdp.snapshots.length;
    const [paused] = await Promise.all([
      once(cdp.events, "Fetch.requestPaused", { signal: AbortSignal.timeout(5000) }),
      click(button.rect),
    ]);
    const [{ requestId, request }] = paused;
    assert.equal(request.method, "POST");
    const command = JSON.parse(request.postData);
    assert.equal(command.type, "fork");
    assert.deepEqual(command.addr, source);
    assert.equal(command.at, at);
    await afterPaint();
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
  const checkout = await visible("checkout of the original branch", hitId(`sidebar:branch:${addr.branch}`));
  await click(checkout.rect);
  await visible("original branch active while Fork waits", matchingAddress(addr));
  await cdp.send("Fetch.continueRequest", { requestId: stale.requestId });
  const late = await forkReply(stale);
  assert.notEqual(late.branch, addr.branch);
  assert.notEqual(late.branch, forked.branch);
  await assertAddress(addr);
  assert.deepEqual(cdp.snapshots.slice(stale.snapshotIndex), [branchPath(addr)]);
  assert.equal((await api(branchPath({ session: addr.session, branch: late.branch }))).head, source.head);
  assert.equal(cdp.prompts.length, 4);
  await cdp.send("Fetch.disable");
  assert.deepEqual(cdp.errors, []);
  console.log("PASS Wasm slash actions, rendered theme transitions, and delayed fork navigation");
} finally {
  cdp?.close();
  await Promise.all([browser?.stop(), harness?.stop()]);
  mock.closeAllConnections();
  await new Promise(fulfill => mock.close(fulfill));
  await rm(tmp, { recursive: true, force: true });
}
