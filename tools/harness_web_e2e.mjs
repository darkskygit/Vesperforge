#!/usr/bin/env node
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { access, mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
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
  "Usage: node tools/harness_web_e2e.mjs --harness-bin PATH [--web-dir PATH]");

const harnessBin = resolve(values["harness-bin"]);
const webDir = values["web-dir"] === undefined ? null : resolve(values["web-dir"]);
if (webDir !== null) {
  await Promise.all(["boot.js", "pkg/vf_web.js", "pkg/vf_web_bg.wasm"].map(path => access(join(webDir, path))));
}

async function findChrome() {
  const candidates = process.env.CHROME_BIN ? [process.env.CHROME_BIN] : [
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
  ];
  for (const path of candidates) {
    try {
      await access(path);
      return path;
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }
  throw new Error("Chromium was not found. Set CHROME_BIN to its executable.");
}

async function until(description, probe, ms = 15_000) {
  const deadline = performance.now() + ms;
  while (performance.now() < deadline) {
    const result = await probe();
    if (result) return result;
    await delay(40);
  }
  throw new Error(`Timed out waiting for ${description}`);
}

function launch(bin, args, options = {}) {
  const child = spawn(bin, args, { ...options, stdio: ["ignore", "ignore", "pipe"] });
  const processInfo = { child, output: "", exit: null };
  child.stderr.setEncoding("utf8").on("data", chunk => {
    processInfo.output = (processInfo.output + chunk).slice(-16_384);
  });
  processInfo.finished = new Promise(resolveFinished => {
    child.once("exit", (code, signal) => {
      processInfo.exit = `${code ?? signal}`;
      resolveFinished(true);
    });
    child.once("error", error => {
      processInfo.exit = error.message;
      resolveFinished(true);
    });
  });
  return processInfo;
}

async function stop(processInfo) {
  if (!processInfo || processInfo.exit !== null) return;
  processInfo.child.kill("SIGTERM");
  if (!await Promise.race([processInfo.finished, delay(2000, false, { ref: false })])) {
    processInfo.child.kill("SIGKILL");
    await processInfo.finished;
  }
}

function alive(processInfo, name) {
  assert.equal(processInfo.exit, null, `${name} exited: ${processInfo.output}`);
}

async function connectCdp(url, onEvent) {
  const ws = new WebSocket(url);
  const pending = new Map();
  let next = 0;
  ws.addEventListener("message", ({ data }) => {
    const message = JSON.parse(data);
    if (message.id) {
      const callback = pending.get(message.id);
      if (!callback) return;
      pending.delete(message.id);
      clearTimeout(callback.timer);
      if (message.error) callback.reject(new Error(JSON.stringify(message.error)));
      else callback.resolve(message.result);
    } else {
      onEvent(message.method, message.params, message.sessionId);
    }
  });
  ws.addEventListener("close", () => {
    for (const callback of pending.values()) {
      clearTimeout(callback.timer);
      callback.reject(new Error("Chromium closed the debugging connection"));
    }
    pending.clear();
  });
  await new Promise((opened, reject) => {
    const timer = setTimeout(() => reject(new Error("Chromium did not open its debugging socket")), 5000);
    ws.addEventListener("open", () => { clearTimeout(timer); opened(); }, { once: true });
    ws.addEventListener("error", () => {
      clearTimeout(timer);
      reject(new Error("Chromium debugging socket failed"));
    }, { once: true });
  });
  return {
    close: () => ws.close(),
    send(method, params = {}, sessionId = undefined) {
      return new Promise((resolveCall, reject) => {
        const id = ++next;
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`Chromium command timed out: ${method}`));
        }, 10_000);
        pending.set(id, { resolve: resolveCall, reject, timer });
        const payload = sessionId ? { id, method, params, sessionId } : { id, method, params };
        ws.send(JSON.stringify(payload));
      });
    },
  };
}

// Observe the render frame and the iframe's port without replacing any application or network code.
function observePage() {
  const observed = { frame: null, ready: [], events: [] };
  globalThis.harnessObservations = observed;
  const parse = JSON.parse;
  JSON.parse = function (...args) {
    const value = parse.apply(this, args);
    if (value?.scene?.hit_regions) observed.frame = value;
    if (value?.ev?.type) observed.events.push(value.ev);
    return value;
  };
  const Channel = globalThis.MessageChannel;
  globalThis.MessageChannel = class extends Channel {
    constructor() {
      super();
      this.port1.addEventListener("message", event => {
        if (event.data?.kind === "ready") observed.ready.push(event.data);
      });
    }
  };
}

const requests = [];
const mockErrors = [];
const mock = createServer(async (req, res) => {
  try {
    assert.equal(req.method, "POST");
    assert.equal(req.url, "/v1/chat/completions");
    let body = "";
    for await (const part of req) body += part;
    const input = JSON.parse(body);
    assert.equal(input.model, "mock-1");
    assert.equal(input.stream, true);
    assert(Array.isArray(input.messages));
    requests.push(input.messages);
    const last = input.messages.at(-1);
    const write = last.role === "user" && JSON.stringify(last.content).includes("Write the rollback fixture");
    const chunk = (delta, finish_reason, usage) => {
      res.write(`data: ${JSON.stringify({
        id: `fixture-${requests.length}`, object: "chat.completion.chunk",
        choices: [{ index: 0, delta, finish_reason }], usage,
      })}\n\n`);
    };
    res.writeHead(200, { "content-type": "text/event-stream" });
    if (write) {
      chunk({ role: "assistant", tool_calls: [{
        index: 0, id: "fixture-write", type: "function",
        function: { name: "write", arguments: JSON.stringify({ path: "fixture.txt", content: "after\n" }) },
      }] }, null);
    } else {
      chunk({ role: "assistant", content: `Fixture reply ${requests.length}` }, null);
    }
    chunk({}, write ? "tool_calls" : "stop", { prompt_tokens: 33, completion_tokens: 7, total_tokens: 40 });
    res.end("data: [DONE]\n\n");
  } catch (error) {
    mockErrors.push(error);
    if (!res.headersSent) res.writeHead(500);
    res.end("Invalid fixture request");
  }
});

const chromeBin = await findChrome();
const tmp = await mkdtemp(join(tmpdir(), "vf-harness-e2e-"));
const workspace = join(tmp, "workspace");
const profile = join(tmp, "chromium");
const token = "fictional-browser-fixture";
const system = "Follow this fictional browser fixture.";
const consoleErrors = [];
const pageErrors = [];
const network = new Map();
let chrome;
let server;
let cdp;
let base;
let readBranch;

try {
  await mkdir(workspace);
  await writeFile(join(workspace, "fixture.txt"), "before\n");
  mock.listen(0, "127.0.0.1");
  await once(mock, "listening");
  const model = `http://127.0.0.1:${mock.address().port}/v1`;

  async function startHarness(listen) {
    server = launch(harnessBin, [
      "serve", "--listen", listen, "--base-url", model, "--model", "mock-1", "--protocol", "chat",
      "--data-dir", join(tmp, "data"), ...(webDir === null ? [] : ["--web-dir", webDir]), "--permission-mode", "full-access",
    ], { env: { ...process.env, VF_HARNESS_TOKEN: token, VF_HARNESS_API_KEY: "" } });
    return until("harness listening address", () => {
      alive(server, "Harness");
      return server.output.match(/listening on (http:\/\/127\.0\.0\.1:\d+)/)?.[1];
    });
  }

  base = await startHarness("127.0.0.1:0");
  chrome = launch(chromeBin, [
    "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=0",
    "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
    "--window-size=1440,1000", `--user-data-dir=${profile}`, "about:blank",
  ]);
  const chromePort = await until("Chromium debugging port", async () => {
    alive(chrome, "Chromium");
    try {
      return (await readFile(join(profile, "DevToolsActivePort"), "utf8")).split("\n")[0];
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      return null;
    }
  });
  const tabs = await (await fetch(`http://127.0.0.1:${chromePort}/json/list`, { signal: AbortSignal.timeout(5000) })).json();
  const tab = tabs.find(target => target.type === "page");
  assert(tab, "Chromium started without a page");
  cdp = await connectCdp(tab.webSocketDebuggerUrl, (method, params, sessionId) => {
    if (method === "Target.attachedToTarget") {
      const child = params.sessionId;
      Promise.allSettled([
        cdp.send("Runtime.enable", {}, child),
        cdp.send("Network.enable", {}, child),
      ]).finally(() => cdp.send("Runtime.runIfWaitingForDebugger", {}, child).catch(() => {}));
    } else if (method === "Runtime.consoleAPICalled" && params.type === "error") {
      consoleErrors.push(params.args.map(arg => arg.value ?? arg.description).join(" "));
    } else if (method === "Runtime.exceptionThrown") {
      pageErrors.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
    } else if (method === "Network.requestWillBeSent") {
      const key = `${sessionId ?? ""}:${params.requestId}`;
      if (params.redirectResponse) {
        const { url, status } = params.redirectResponse;
        network.set(Symbol("redirect"), { url, status });
      }
      network.set(key, { url: params.request.url, body: params.request.postData });
    } else if (method === "Network.responseReceived") {
      const record = network.get(`${sessionId ?? ""}:${params.requestId}`);
      if (record) record.status = params.response.status;
    }
  });
  await Promise.all(["Page", "Runtime", "Network"].map(domain => cdp.send(`${domain}.enable`)));
  await cdp.send("Target.setAutoAttach", {
    autoAttach: true,
    waitForDebuggerOnStart: true,
    flatten: true,
  });
  await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: `(${observePage.toString()})();` });

  async function evaluate(expression) {
    const reply = await cdp.send("Runtime.evaluate", {
      expression, awaitPromise: true, returnByValue: true,
    });
    assert(!reply.exceptionDetails, reply.exceptionDetails?.exception?.description ?? "Browser evaluation failed");
    return reply.result.value;
  }

  async function navigate(path) {
    // Wait for the new document. A previous frame may share the same URL on reload.
    await evaluate("globalThis.harnessObservations = null");
    const result = await cdp.send("Page.navigate", { url: base + path });
    assert(!result.errorText, result.errorText);
    await until(`document at ${path}`, () => evaluate("Boolean(globalThis.harnessObservations && document.readyState === 'complete')"));
  }

  const pageApi = (path, options = {}) => evaluate(`(async () => {
    const response = await fetch(${JSON.stringify(path)}, ${JSON.stringify(options)});
    return { status: response.status, body: await response.text() };
  })()`);

  async function api(path, body) {
    const result = await pageApi(path, body === undefined ? {} : {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
    });
    assert.equal(result.status, 200, `${path}: ${result.body}`);
    return JSON.parse(result.body);
  }

  function responses(path) {
    return [...network.values()].filter(record => new URL(record.url).pathname === path && record.status);
  }

  function hit(action, payload) {
    return evaluate(`globalThis.harnessObservations?.frame?.scene.hit_regions.find(
      item => item.action === ${JSON.stringify(action)} &&
      (${JSON.stringify(payload ?? null)} === null || item.payload === ${JSON.stringify(payload ?? null)})
    ) ?? null`);
  }

  async function click(action, payload) {
    const region = await until(`visible ${action}${payload ? ` (${payload})` : ""}`, () => hit(action, payload));
    const x = region.rect.x + region.rect.w / 2;
    const y = region.rect.y + region.rect.h / 2;
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
    await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", clickCount: 1, x, y });
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", clickCount: 1, x, y });
  }

  async function canvasText(text) {
    return evaluate(`globalThis.harnessObservations?.frame?.scene.commands.some(
      item => item.op === "text" && item.text.includes(${JSON.stringify(text)})
    ) ?? false`);
  }

  async function commandTriggered(action, trigger) {
    const count = responses("/v1/commands").length;
    await trigger();
    const request = await until(`browser command ${action}`, () =>
      responses("/v1/commands").slice(count).find(entry => {
        if (!entry.body) return false;
        const body = JSON.parse(entry.body);
        return (body.action_id ?? body.type) === action;
      }));
    assert.equal(request.status, 200, request.body);
    return JSON.parse(request.body);
  }

  async function focusComposer() {
    await until("interactive composer", () => evaluate(`(() => {
      const frame = globalThis.harnessObservations?.frame;
      const composer = document.getElementById("vf-composer");
      return Boolean(frame && !frame.composer_disabled && !frame.security_dialog_open &&
        composer && !composer.disabled && composer.getClientRects().length);
    })()`));
    assert(await evaluate(`(() => {
      const composer = document.getElementById("vf-composer");
      composer.focus();
      return document.activeElement === composer;
    })()`), "composer did not receive focus");
  }

  async function prompt(text, answer) {
    await commandTriggered("prompt", async () => {
      await focusComposer();
      await cdp.send("Input.insertText", { text });
      await click("composer:send");
    });
    await until(answer, () => canvasText(answer));
    await until("committed model turn", async () => {
      const snap = await readBranch();
      return !snap.run && snap.nodes.some(node => node.kind === "assistant" && node.body.includes(answer));
    });
  }

  async function browserLogin(path = "/recovery") {
    await navigate(path);
    assert.equal(await evaluate("document.querySelector('form').getAttribute('action')"), "/auth/token");
    await evaluate(`document.querySelector('input[name=token]').value = ${JSON.stringify(token)}; document.querySelector('form').requestSubmit(); true`);
    await until("authenticated recovery", () => evaluate("document.querySelector('h1')?.textContent === 'Recovery'"));
  }

  await browserLogin();
  const addr = await api("/v1/sessions", { cwd: workspace, system_prompt: system });
  const otherWorkspace = join(tmp, "other-workspace");
  await mkdir(otherWorkspace);
  const otherSession = await api("/v1/sessions", { cwd: otherWorkspace });
  assert.notEqual(otherSession.session, addr.session);
  const appQuery = () => `/?${new URLSearchParams({ session: addr.session, branch: addr.branch })}`;
  const branchPath = () => `/v1/sessions/${addr.session}/branches/${addr.branch}`;
  readBranch = () => api(branchPath());
  await navigate(appQuery());
  await until("real Wasm and boot module", () =>
    responses("/pkg/vf_web_bg.wasm").some(entry => entry.status === 200) &&
    responses("/boot.js").some(entry => entry.status === 200));
  await until("browser event stream", () => responses(`${branchPath()}/events`).some(entry => entry.status === 200));
  await prompt("First browser prompt", "Fixture reply 1");
  await until("streaming token", () => evaluate("harnessObservations.events.some(event => event.type === 'token_delta' && event.delta.includes('Fixture reply 1'))"));
  await until("rendered context usage", () => canvasText("ctx: 40"));
  assert(requests[0].some(message => message.role === "system" && message.content === system));

  const surfacePath = "/plugins/demo-surface/surfaces/panel.html";
  const primarySurface = { version: "1.0", text: "First workspace surface", color: "rgb(17, 23, 31)" };
  const otherSurface = { version: "2.0", text: "Second workspace surface", color: "rgb(72, 86, 104)" };
  const reloadedSurface = { version: "1.1", text: "Reloaded workspace surface", color: "rgb(33, 61, 94)" };
  async function installSurface(root, { version, text, color }) {
    const plugin = join(root, ".vf", "plugins", "demo-surface");
    const surfaces = join(plugin, "surfaces");
    await mkdir(surfaces, { recursive: true });
    await writeFile(join(plugin, "plugin.toml"), `id = "demo-surface"
version = "${version}"
capabilities = ["L0", "L4"]
[[view]]
id = "panel"
title = "Demo Surface"
spec = { slot = { slot = "sidebar_right" }, root = { kind = "surface", surface_id = "panel", entrypoint = "${surfacePath}" } }
`);
    await writeFile(join(surfaces, "panel.html"), `<!doctype html><title>Demo Surface</title>
<link rel="stylesheet" href="./panel.css">
<script type="module" src="./panel.mjs"></script>
<p>${text}</p>`);
    await writeFile(join(surfaces, "panel.css"), `body { color: ${color}; }`);
    await writeFile(join(surfaces, "panel.mjs"), `addEventListener("message", event => {
  if (event.source === parent && event.data?.kind === "vf:init_port") {
    event.ports[0].postMessage({
      kind: "ready", surface: "demo-surface",
      text: document.querySelector("p").textContent, color: getComputedStyle(document.body).color,
    });
  }
});`);
  }
  function surfaceRegistration(branch) {
    return branch.plugins.find(entry => entry.plugin_id === "demo-surface");
  }
  async function openSurface({ text, color }) {
    if (!await evaluate("Boolean(document.querySelector('.vf-surface-frame'))")) {
      await click("panel:select_tab", "sidebar.right|demo-surface/panel");
    }
    await until(text, () => evaluate(`harnessObservations.ready.some(message =>
      message.surface === "demo-surface" && message.text === ${JSON.stringify(text)} &&
      message.color === ${JSON.stringify(color)})`));
  }
  const findAsset = (session, name) => [...network.values()].find(record => record.status === 200 &&
    new URL(record.url).pathname.startsWith(`/surfaces/${session}/`) &&
    new URL(record.url).pathname.endsWith(`/demo-surface/${name}`));

  await Promise.all([installSurface(workspace, primarySurface), installSurface(otherWorkspace, otherSurface)]);
  await navigate(appQuery());
  const discovered = surfaceRegistration(await readBranch());
  assert.equal(discovered?.needs_trust, true, JSON.stringify(discovered));
  await commandTriggered("trust_plugin", () => click("dialog:approve"));
  await openSurface(primarySurface);
  const assets = await Promise.all(["panel.html", "panel.css", "panel.mjs"].map(async name =>
    (await until(`HTTP 200 for ${name}`, () => findAsset(addr.session, name))).url));
  const scope = new URL(assets[0]).pathname.split("/")[3];
  assert.notEqual(scope, "local");
  const unauthenticated = await fetch(base + branchPath(), {
    headers: { authorization: `Bearer ${scope}` }, signal: AbortSignal.timeout(5000),
  });
  assert.equal(unauthenticated.status, 401, "surface ticket must not authenticate branch API requests");

  const otherQuery = `/?${new URLSearchParams(otherSession)}`;
  const otherBranch = `/v1/sessions/${otherSession.session}/branches/${otherSession.branch}`;
  await navigate(otherQuery);
  const otherRegistration = surfaceRegistration(await api(otherBranch));
  assert.equal(otherRegistration?.needs_trust, true, "trust must stay in the first workspace");
  assert.notEqual(otherRegistration.content_hash, discovered.content_hash);
  assert.equal((await pageApi(`${surfacePath}?session=${otherSession.session}`)).status, 403);
  await commandTriggered("trust_plugin", () => click("dialog:approve"));
  await openSurface(otherSurface);
  const otherAsset = await until("second workspace surface asset", () => findAsset(otherSession.session, "panel.html"));
  for (const [asset, from, to] of [
    [otherAsset.url, otherSession.session, addr.session],
    [assets[0], addr.session, otherSession.session],
  ]) {
    const crossed = new URL(asset).pathname.replace(`/surfaces/${from}/`, `/surfaces/${to}/`);
    assert.equal((await pageApi(crossed)).status, 403, "a surface ticket must stay in its workspace");
  }
  await navigate(appQuery());
  await openSurface(primarySurface);
  await click("ring0:toggle_health_popover");
  await click("health_pop:toggle_healthy");
  await click("health_pop:toggle_overflow", "demo-surface");
  await commandTriggered("toggle_plugin_disabled", () => click("ring0:disable_plugin", "demo-surface"));
  await until("disabled iframe removed", () => evaluate("!document.querySelector('.vf-surface-frame')"));
  for (const asset of assets) {
    assert.equal((await pageApi(asset)).status, 403);
  }
  assert.equal((await readBranch()).plugins.find(entry => entry.plugin_id === "demo-surface").disabled, true);

  await click("ring0:toggle_health_popover");
  await focusComposer();
  await cdp.send("Input.insertText", { text: "Draft kept through sign-in" });
  await until("unsent draft", () =>
    evaluate("document.getElementById('vf-composer').value === 'Draft kept through sign-in'"));
  const listen = new URL(base).host;
  await stop(server);
  assert.equal(await startHarness(listen), base);
  assert.equal((await pageApi(branchPath())).status, 401, "restart must invalidate the browser ticket");
  await until("session probe rejected after restart", () =>
    responses("/recovery/theme.css").some(record => record.status === 401));
  await until("sign-in guidance", () => canvasText("Sign in through Recovery"));
  assert.equal(await evaluate("document.getElementById('vf-composer').value"), "Draft kept through sign-in");
  await browserLogin("/recovery?" + new URLSearchParams(addr));
  await navigate(appQuery());
  await until("context usage retained after restart", () => canvasText("ctx: 40"));
  const afterRestart = await readBranch();
  assert.equal(afterRestart.usage.used, 40);
  assert.equal(afterRestart.plugins.find(entry => entry.plugin_id === "demo-surface").disabled, true);
  assert.equal((await pageApi(`${surfacePath}?session=${addr.session}`)).status, 403);
  await prompt("Second browser prompt", "Fixture reply 2");
  assert(requests[1].some(message => message.role === "system" && message.content === system));
  assert.equal((await readBranch()).nodes.filter(node => node.kind === "config").length, 1);

  await click("ring0:toggle_health_popover");
  await click("health_pop:toggle_overflow", "demo-surface");
  await commandTriggered("toggle_plugin_disabled", () => click("ring0:enable_plugin", "demo-surface"));
  await click("ring0:toggle_health_popover");
  await openSurface(primarySurface);

  const previousHash = surfaceRegistration(await readBranch()).content_hash;
  await installSurface(workspace, reloadedSurface);
  await click("ring0:toggle_health_popover");
  await click("health_pop:toggle_healthy");
  await commandTriggered("reload_plugin", () => click("ring0:reload_plugin"));
  const pending = await until("reload awaiting trust for the changed plugin", async () => {
    const plugin = surfaceRegistration(await readBranch());
    return plugin?.needs_trust && plugin.content_hash !== previousHash && plugin;
  });
  await commandTriggered("trust_plugin", () => click("dialog:approve"));
  await until("plugin reload settled in the browser", () => evaluate(`harnessObservations.events.some(event =>
    event.type === "doc_patch" && event.scope === "plugin_reload" && event.plugin_id === "demo-surface" &&
    event.value.status === "succeeded" && event.value.content_hash === ${JSON.stringify(pending.content_hash)})`));
  await until("new plugin active in the branch", async () => {
    const plugin = surfaceRegistration(await readBranch());
    return plugin?.needs_trust === false && plugin.content_hash === pending.content_hash;
  });
  await navigate(appQuery());
  await openSurface(reloadedSurface);
  assert.equal(surfaceRegistration(await api(otherBranch)).content_hash, otherRegistration.content_hash);

  await commandTriggered("set_stage_layout", async () => {
    await click("layout:open_gallery");
    await click("gallery:select", "2");
    await click("gallery:apply");
  });
  assert.deepEqual((await readBranch()).stage_layout, { source: "builtin", template_id: "workbench" });

  await click("ring0:branch_menu");
  await commandTriggered("fork", () => click("tree:fork"));
  addr.branch = await until("fork selected in browser", async () => {
    const branch = await evaluate("new URL(location.href).searchParams.get('branch')");
    return branch && branch !== "main" && branch;
  });
  const branches = (await readBranch()).branches.map(branch => branch.id);
  assert(branches.includes("main") && branches.includes(addr.branch));

  const recoveryPath = `/recovery?${new URLSearchParams(addr)}`;
  await navigate(recoveryPath);
  assert(await evaluate("document.body.textContent.includes('demo-surface')"));
  for (const label of ["Open app", "Safe app"]) {
    const preserved = await evaluate(`[...document.links].find(link => link.textContent === ${JSON.stringify(label)}).href`);
    assert.equal(new URL(preserved).searchParams.get("session"), addr.session);
    assert.equal(new URL(preserved).searchParams.get("branch"), addr.branch);
  }
  const reset = await evaluate(`(() => {
    const form = document.querySelector('form[action^="/recovery/stage-layout/reset"]');
    return { action: form.action, fields: [...new FormData(form)] };
  })()`);
  const postReset = (fields) => pageApi(reset.action, {
    method: "POST", redirect: "manual", headers: { "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams(fields).toString(),
  });
  assert.equal((await postReset(reset.fields.map(([key, value]) => [key, key === "nonce" ? "wrong" : value]))).status, 403);
  const resetResponse = await evaluate(`(async () => {
    const response = await fetch(${JSON.stringify(reset.action)}, {
      method: 'POST', body: new URLSearchParams(${JSON.stringify(reset.fields)})
    });
    return { url: response.url, redirected: response.redirected, status: response.status };
  })()`);
  assert.equal(resetResponse.status, 200);
  assert(resetResponse.redirected);
  assert(responses("/recovery/stage-layout/reset").some(record => record.status === 303),
    "valid layout reset should return 303");

  await navigate(appQuery());
  assert.equal((await readBranch()).stage_layout.template_id, "default");
  await prompt("Write the rollback fixture", "Fixture reply 4");
  assert.equal(await readFile(join(workspace, "fixture.txt"), "utf8"), "after\n");
  const writeNode = (await readBranch()).nodes.find(node => node.kind === "tool_call" && node.meta?.tool === "write");
  assert(writeNode, "model did not commit the tool call");
  await click("card:menu", String(writeNode.id));
  await click("rollback:open", String(writeNode.id));
  await until("rollback preflight", () => responses(`${branchPath()}/rollback/preflight`).some(entry => entry.status === 200));
  // The scene exposes the apply hit region only after the review is armed.
  await commandTriggered("file_rollback", () => click("rollback:apply"));
  await until("restored file contents", async () => await readFile(join(workspace, "fixture.txt"), "utf8") === "before\n");

  if (values["screenshots-dir"]) {
    const directory = values["screenshots-dir"];
    await mkdir(directory, { recursive: true });
    const { data } = await cdp.send("Page.captureScreenshot", { format: "png" });
    await writeFile(join(directory, "harness-session.png"), Buffer.from(data, "base64"));
  }
  await navigate(recoveryPath);
  const revokeForm = 'form[action="/recovery/sessions/revoke-all"]';
  assert.equal(await evaluate("Boolean(document.querySelector('script'))"), false);
  assert(
    await evaluate(`Boolean(document.querySelector(${JSON.stringify(revokeForm)}))`),
    "revoke-all form must appear on Recovery",
  );
  await evaluate(`document.querySelector(${JSON.stringify(revokeForm)}).requestSubmit(); true`);
  await until("sign-in after session revocation", () =>
    evaluate("document.querySelector('h1')?.textContent === 'Sign in'"));
  assert(responses("/recovery/sessions/revoke-all").some(record => record.status === 303));
  assert.equal((await pageApi(branchPath())).status, 401);
  await browserLogin(recoveryPath);
  assert.equal((await pageApi(branchPath())).status, 200);

  assert.deepEqual(mockErrors, []);
  assert.deepEqual(consoleErrors, [], "browser console.error calls");
  assert.deepEqual(pageErrors, [], "unhandled page errors");
  process.stdout.write("Harness browser checks passed\n");
} catch (error) {
  if (server?.output) process.stderr.write(server.output);
  if (consoleErrors.length || pageErrors.length) process.stderr.write(JSON.stringify({ consoleErrors, pageErrors }) + "\n");
  throw error;
} finally {
  if (cdp) {
    await cdp.send("Browser.close").catch(() => {});
    cdp.close();
  }
  await Promise.all([stop(chrome), stop(server)]);
  if (mock.listening) {
    mock.closeAllConnections();
    await new Promise((done, reject) => mock.close(error => error ? reject(error) : done()));
  }
  await rm(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
}
