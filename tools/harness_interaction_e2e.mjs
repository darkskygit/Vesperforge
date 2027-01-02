#!/usr/bin/env node
// Clicks every control a person uses in the workbench against a real harness and a fixture model,
// and checks that a still pointer over a control paints the same pixels on every frame.
// Wait on a settled predicate such as waitIdleFrames before asserting layout, animation or
// wrapping. Do not add new fixed waitFrames calls.
// Set VF_E2E_CPU_THROTTLE to a number greater than 1 to run under CDP CPU throttling.
import assert from "node:assert/strict";
import { once } from "node:events";
import { constants as fsConstants, realpathSync } from "node:fs";
import { cp, mkdir, mkdtemp, open as openFile, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { parseArgs, promisify } from "node:util";
import { execFile as execFileCb, spawn } from "node:child_process";
import { crc32, deflateSync } from "node:zlib";

import { chromePort, closeChrome, findChrome, launchChrome, observeWasmEvents, waitForWasmObserver } from "./harness_web_e2e.mjs";

const execFile = promisify(execFileCb);

const CODE_REPLY = [
  "我当前的运行目录是下面这个路径，这一段中文没有任何空格并且足够长，用来检查换行不会越过右侧边界也不会卡住页面的渲染循环，同时还要保证每一行的宽度都在正文的最大宽度以内。",
  "",
  "```rust",
  "fn main() {",
  "    println!(\"fixture\");",
  "}",
  "```",
  "",
  "结束 `inline` 代码，还有一个不成对的反引号 ` 在这里。",
].join("\n");
// The last reply of a multi step turn: GFM table with bold cells, a heading, lists, a quote and a
// fenced block, so every Markdown block shows up between real tool calls.
const FINAL_MD = [
  "## FINAL_TWO 结果",
  "",
  "| 工具 | 状态 | 说明 |",
  "|------|:----:|------|",
  "| **bash** | ✅ 正常 | 执行了 `ls`，这一格的中文说明足够长，需要在单元格里面逐字折行而不越过表格的右边界 |",
  "| **read** | ✅ 正常 | 读取了 `fixture.txt` |",
  "",
  "- **加粗** 列表项",
  "  - 嵌套 *斜体* 与 ~~删除线~~",
  "1. 第一步",
  "2. 第二步",
  "",
  "> 引用块里的 **重点**",
  "",
  "```sh",
  "ls -la",
  "```",
].join("\n");
const FAIL_MESSAGE = "The checkpoint adapter has no multimodal execution binding for this fixture request, so the image part cannot be read";

function launch(bin, args, options = {}) {
  const child = spawn(bin, args, { ...options, stdio: ["ignore", "ignore", "pipe"] });
  const info = { child, output: "", exit: null };
  child.stderr.setEncoding("utf8").on("data", chunk => {
    info.output = (info.output + chunk).slice(-16_384);
  });
  info.finished = new Promise(done => {
    child.once("exit", (code, signal) => { info.exit = `${code ?? signal}`; done(true); });
    child.once("error", error => { info.exit = error.message; done(true); });
  });
  return info;
}

async function stop(info) {
  if (!info || info.exit !== null) return;
  if (!Number.isSafeInteger(info.child.pid) || info.child.pid <= 0) return;
  info.child.kill("SIGTERM");
  if (!await Promise.race([info.finished, delay(2000, false, { ref: false })])) {
    info.child.kill("SIGKILL");
    await info.finished;
  }
}

// A 2 by 2 PNG of one color.
function solidPng(rgb) {
  const u32 = value => { const out = Buffer.alloc(4); out.writeUInt32BE(value); return out; };
  const chunk = (type, data) => {
    const body = Buffer.concat([Buffer.from(type), data]);
    return Buffer.concat([u32(data.length), body, u32(crc32(body))]);
  };
  const row = [0, ...rgb, ...rgb];
  return Buffer.concat([
    Buffer.from("89504e470d0a1a0a", "hex"),
    chunk("IHDR", Buffer.concat([u32(2), u32(2), Buffer.from([8, 2, 0, 0, 0])])),
    chunk("IDAT", deflateSync(Buffer.from([...row, ...row]))),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

async function until(description, probe, ms = 15_000) {
  const deadline = performance.now() + ms;
  while (performance.now() < deadline) {
    const result = await probe();
    if (result) return result;
    await delay(15);
  }
  throw new Error(`Timed out waiting for ${description}`);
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
      onEvent(message.method, message.params);
    }
  });
  await new Promise((opened, reject) => {
    ws.addEventListener("open", opened, { once: true });
    ws.addEventListener("error", () => reject(new Error("Chromium debugging socket failed")), { once: true });
  });
  return {
    close: () => ws.close(),
    send(method, params = {}, timeoutMs = 20_000) {
      return new Promise((resolveCall, reject) => {
        const id = ++next;
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`Chromium command timed out: ${method}`));
        }, timeoutMs);
        pending.set(id, { resolve: resolveCall, reject, timer });
        ws.send(JSON.stringify({ id, method, params }));
      });
    },
  };
}

// Runs in the page before boot.js. Records each frame, counts renders and hashes canvas pixels.
function observeFrames(observeWasmEvents) {
  // This suite drives a desktop mouse through CDP. Headless Linux can report no primary pointer.
  const matchMedia = window.matchMedia.bind(window);
  window.matchMedia = query => {
    const media = matchMedia(query);
    if (query === "(hover: hover)") Object.defineProperty(media, "matches", { value: true });
    return media;
  };
  const observed = { frame: null, renders: 0, renderMs: [], lastOutput: "", snapshotLoads: 0, pendingHttp: 0, viewStateReads: 0 };
  globalThis.vfObserved = observed;
  // Counts each fetch until its headers arrive and each whole-body read until it ends. The app
  // handles a response in the microtasks that follow, so a zero count seen by a later evaluation
  // means every answer already reached the client. An event stream counts only until it opens.
  const track = promise => {
    observed.pendingHttp += 1;
    const done = () => { observed.pendingHttp -= 1; };
    promise.then(done, done);
    return promise;
  };
  const fetch = window.fetch;
  window.fetch = function (...args) {
    // The resource timing buffer drops entries past its limit, so this count is the reliable one.
    if (new URL(args[0]?.url ?? args[0], location.href).pathname.endsWith("/view-state")) observed.viewStateReads += 1;
    return track(fetch.apply(this, args));
  };
  for (const name of ["text", "json", "blob", "arrayBuffer"]) {
    const read = Response.prototype[name];
    Response.prototype[name] = function () { return track(read.call(this)); };
  }
  observeWasmEvents(({ ev }) => {
    if (ev.type === "exec_output_delta") observed.lastOutput = ev.chunk;
  }, ({ WasmClient }) => {
    // A branch snapshot resets the open session's state. Wait for it before starting a step.
    const load = WasmClient.prototype.load_snapshot_json;
    WasmClient.prototype.load_snapshot_json = function (raw) {
      const out = load.call(this, raw);
      observed.snapshotLoads += 1;
      return out;
    };
  });
  const parse = JSON.parse;
  JSON.parse = function (...args) {
    const value = parse.apply(this, args);
    if (value?.scene?.hit_regions) {
      const previous = observed.frame?.scene;
      observed.frame = { ...value, scene: {
        ...value.scene,
        commands: value.content_unchanged && previous ? previous.commands : value.scene.commands,
        overlay: value.overlay_unchanged && previous ? previous.overlay : value.scene.overlay,
      } };
      observed.renders += 1;
    }
    return value;
  };
  globalThis.vfHashRegion = (x, y, w, h) => {
    const canvas = document.getElementById("vf-layer-content");
    const dpr = devicePixelRatio || 1;
    const ctx = canvas.getContext("2d");
    const data = ctx.getImageData(Math.round(x * dpr), Math.round(y * dpr),
      Math.max(1, Math.round(w * dpr)), Math.max(1, Math.round(h * dpr))).data;
    let hash = 2166136261;
    for (let i = 0; i < data.length; i += 1) hash = Math.imul(hash ^ data[i], 16777619) >>> 0;
    return hash;
  };
  // The images the content canvas shows now. A clear drops the ones it covers before they redraw.
  let drawnImages = [];
  const { clearRect, drawImage } = CanvasRenderingContext2D.prototype;
  CanvasRenderingContext2D.prototype.clearRect = function (x, y, w, h) {
    if (this.canvas.id === "vf-layer-content") {
      drawnImages = drawnImages.filter(image => image.y + image.h <= y || image.y >= y + h);
    }
    return clearRect.call(this, x, y, w, h);
  };
  CanvasRenderingContext2D.prototype.drawImage = function (source, ...at) {
    if (this.canvas.id === "vf-layer-content") {
      const [x, y, w, h] = at.slice(-4);
      drawnImages.push({ x, y, w, h });
    }
    return drawImage.call(this, source, ...at);
  };
  // Compares the images inside their clips with the drawn ones. `cells` holds the center of the
  // part of each one on the screen.
  globalThis.vfSceneImageStats = () => {
    const { commands, width, height } = observed.frame.scene;
    const clips = [{ left: 0, top: 0, right: width, bottom: height }];
    const cells = [];
    let layers = 0;
    let inScene = 0;
    let drawn = 0;
    for (const { op, rect, hash } of commands) {
      if (op === "push_layer") layers += 1;
      else if (op === "pop_layer") layers -= 1;
      else if (op === "pop_clip" && !layers) clips.pop();
      else if (op === "image" || (op === "push_clip" && !layers)) {
        const clip = clips.at(-1);
        const left = Math.max(clip.left, rect.x);
        const top = Math.max(clip.top, rect.y);
        const right = Math.min(clip.right, rect.x + rect.w);
        const bottom = Math.min(clip.bottom, rect.y + rect.h);
        if (op === "push_clip") { clips.push({ left, top, right, bottom }); continue; }
        inScene += 1;
        if (right - left < 2 || bottom - top < 2) continue;
        cells.push({ hash, rect, x: (left + right) / 2, y: (top + bottom) / 2 });
        if (drawnImages.some(({ x, y, w, h }) => Math.abs(x + w / 2 - rect.x - rect.w / 2) < 1 &&
          Math.abs(y + h / 2 - rect.y - rect.h / 2) < 1)) drawn += 1;
      }
    }
    return { in_scene: inScene, on_screen: cells.length, drawn_on_screen: drawn,
      distinct_on_screen: new Set(cells.map(({ hash }) => hash)).size, cells };
  };
}

const MOCK_MODELS = [
  { id: "mock-1", object: "model", context_window: 131072, max_position_embeddings: 131072,
    state: "loaded", resident_wired_bytes: 21400000000, active_lanes: 0, input_modalities: ["text", "image"] },
  { id: "mock-2", object: "model", context_window: 262144, max_position_embeddings: 262144 },
];

const PRECISION_MODES = [
  { name: "exact", steps: 50, sampler: "flow_euler", preview: false },
  { name: "auto", steps: 50, sampler: "flow_euler", preview: false },
  { name: "fast", steps: 30, sampler: "unipc", preview: false },
  { name: "veryfast", steps: 15, sampler: "unipc", preview: false },
];
// The service refuses a precision a model does not declare, and sampling values of another precision.
function samplingOf(request) {
  if (request.model !== "studio-precision") {
    return "precision" in request ? { refused: "precision" } : { cfg: request.cfg ?? 4, steps: request.steps ?? 24, sampler: "euler" };
  }
  const mode = PRECISION_MODES.find(mode => mode.name === (request.precision ?? "auto"));
  const refused = !mode ? "precision" : ["steps", "sampler"].find(field => request[field] != null && request[field] !== mode[field]);
  return refused ? { refused } : { cfg: 3, precision: mode.name, steps: mode.steps, sampler: mode.sampler };
}
function refuseSampling(res, field) {
  res.writeHead(400, { "content-type": "application/json" });
  res.end(JSON.stringify({ error: { message: `Unsupported ${field}`, param: `/${field}` } }));
}

function modelServer(state) {
  return createServer(async (req, res) => {
    try {
      if (req.method === "GET" && req.url === "/v1/models") {
        res.writeHead(200, { "content-type": "application/json" });
        const studioModels = state.studioReady ? [{
          id: "studio-image", kind: "image", family: "fixture", image_capabilities: {
            steps: { default: 24, min: 1, max: 50 }, cfg: { default: 4, min: 1, max: 12 },
            samplers: ["euler", "er_sde"], supports_loras: true, supports_negative_prompt: true,
            weights_digest: "fixture-weights",
          },
        }] : [];
        if (state.precisionReady) studioModels.push({
          id: "studio-precision", kind: "image", family: "fixture-precision", image_capabilities: {
            steps: { default: 50, min: 50, max: 50, fixed: 50 }, cfg: { default: 3, min: 3, max: 3 },
            samplers: ["flow_euler"], supports_loras: false, supports_negative_prompt: true,
            weights_digest: "fixture-weights", precision: { default: "auto", modes: PRECISION_MODES },
          },
        });
        res.end(JSON.stringify({ object: "list", wired_limit_bytes: 192000000000, data: [...MOCK_MODELS, ...studioModels] }));
        return;
      }
      // The harness reads one model snapshot while a chat response head is pending.
      const snapshot = req.method === "GET" && MOCK_MODELS.find(m => req.url === `/v1/models/${m.id}`);
      if (snapshot) {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify(snapshot));
        return;
      }
      if (req.method === "POST" && req.url === "/vf/v1/cache/probe") {
        for await (const _ of req) {}
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ status: "estimated", input_tokens: 1200, reusable_tokens: 900 }));
        return;
      }
      if (req.method === "GET" && req.url.startsWith("/vf/v1/loras")) {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ object: "list", data: [] }));
        return;
      }
      if (req.method === "POST" && req.url === "/vf/v1/image-jobs/plan") {
        let body = "";
        for await (const part of req) body += part;
        const request = JSON.parse(body);
        const { refused, ...sampling } = samplingOf(request);
        if (refused) { refuseSampling(res, refused); return; }
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ valid: true, issues: [],
          effective: { model: request.model, width: 320, height: 224, prompt_tokens: 12, ...(sampling.precision && sampling) },
          estimated_memory: { peak_bytes: 1200000000 } }));
        return;
      }
      if (req.method === "POST" && req.url === "/vf/v1/image-jobs") {
        let body = "";
        for await (const part of req) body += part;
        const request = JSON.parse(body);
        const { refused } = samplingOf(request);
        assert.equal(refused, undefined, `the service refuses ${refused}`);
        if (state.precisionReady) assert(Number.isSafeInteger(request.seed));
        else {
          assert.equal(request.cfg, 9);
          assert.equal(request.prompt, "Reference portrait, warm lamp, Window light");
          if (state.referenceVariant) assert(Number.isSafeInteger(request.seed) && request.seed !== 8208);
          else assert.equal(request.seed, 8208);
        }
        const id = `reference-${state.imageJobs.push({ request, status: "queued" })}`;
        res.writeHead(202, { "content-type": "application/json" });
        res.end(JSON.stringify({ id, status: "queued" }));
        return;
      }
      const imageJob = /^\/vf\/v1\/image-jobs\/(reference-(\d+))$/.exec(req.url);
      if (imageJob) {
        const job = state.imageJobs[imageJob[2] - 1];
        if (req.method === "DELETE") job.status = "cancelled";
        else if (job.status !== "cancelled") job.status = state.holdImages ? "running" : state.failImages ? "failed" : "completed";
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ id: imageJob[1], status: job.status,
          ...(job.status === "running" && { progress: { stage: "denoising", step: 12, total_steps: 28 } }),
          ...(job.status === "completed" && { asset_id: "reference", result: { elapsed_ms: 320, width: 320, height: 224, seed: job.request.seed,
            weights_digest: "fixture-weights", effective: { model: job.request.model, ...samplingOf(job.request) }, loras: [] } }) }));
        return;
      }
      if (req.method === "GET" && req.url === "/vf/v1/assets/reference") {
        res.writeHead(200, { "content-type": "image/png" });
        res.end(state.referenceImage);
        return;
      }
      if (req.method !== "POST" || req.url !== "/v1/chat/completions") {
        throw new Error("no mock route");
      }
      let body = "";
      for await (const part of req) body += part;
      const input = JSON.parse(body);
      state.requests.push(input);
      const last = JSON.stringify(input.messages?.at(-1)?.content ?? "");
      const lastUser = JSON.stringify(input.messages?.filter(m => m.role === "user").at(-1)?.content ?? "");
      // A review request carries the fixed review prompt. Its steps come from the test.
      const reviewing = input.messages?.some(m => m.role === "system" &&
        JSON.stringify(m.content ?? "").includes("You review a code change"));
      const processTurn = lastUser.includes("START_PROCESSES") || lastUser.includes("MORE_PROCESSES")
        || lastUser.includes("APPROVE_PROCESS") || lastUser.includes("SUCCESS_PROCESS");
      const userAt = input.messages.findLastIndex(m => m.role === "user");
      const toolReplies = input.messages.slice(userAt).filter(m => m.role === "tool");
      const fixtures = processTurn && (lastUser.includes("START_PROCESSES") ? [
        { call: ["write", { path: "process-notes.txt", content: "tracked process fixture\n" }] },
        { call: ["job_start", { command: "i=1; while [ \"$i\" -le 27 ]; do printf 'build line %02d\\n' \"$i\"; i=$((i + 1)); done; read first < fail-output.fifo; printf '实时输出 %0300d\\n' 0; read follow < fail-follow.fifo; printf 'FOLLOW_RESUMED\\n'; read exit_now < fail-exit.fifo; printf 'build failed\\n'; exit 1" }] },
        { call: ["job_start", { command: "printf 'worker booting\\n'; read ready < worker-ready.fifo; printf 'WAIT_READY\\n'; read stop < worker-hold.fifo" }] },
        { call: ["bash", { command: "printf 'FOREGROUND_LIVE\\n'; read finish < frontend.fifo; printf 'FOREGROUND_DONE\\n'" }] },
        { call: ["job_wait", {
          job_id: (() => {
            try { return JSON.parse(toolReplies[2]?.content ?? "{}").job_id; }
            catch { return ""; }
          })() || "",
          until_output: "WAIT_READY",
          timeout_ms: 120_000,
        }] },
        { text: "PROCESSES_READY" },
      ] : lastUser.includes("MORE_PROCESSES") ? [
        ...(lastUser.includes("rewind") ? [{ call: ["write", { path: "rewind-process.txt", content: "restore this entry\n" }] }] : []),
        { call: ["job_start", { command: "printf 'another watcher\\n'; read stop < worker-hold.fifo" }] },
        { call: ["job_start", { command: "printf 'watcher ready\\n'; read stop < worker-hold.fifo" }] },
        { text: "MORE_READY" },
      ] : lastUser.includes("SUCCESS_PROCESS") ? [
        { call: ["job_start", { command: "printf 'build complete\\n'; exit 0" }] },
        { text: "SUCCESS_READY" },
      ] : [
        { call: ["job_start", { command: "printf 'approved job\\n' > approved-process.txt; read stop < worker-hold.fifo" }] },
        { text: "APPROVAL_DONE" },
      ]);
      if (lastUser.includes("TEAM_WORKER_FAIL")) {
        if (await Promise.race([state.teamFailGate.then(() => false), once(res, "close").then(() => true)])) return;
        res.writeHead(501, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: "The release check failed" } }));
        return;
      }
      if (lastUser.includes("TEAM_LEAD_STREAM_HOLD")) {
        const closed = once(res, "close");
        res.writeHead(200, { "content-type": "text/event-stream" });
        const delta = (value, finish_reason = null) => res.write(`data: ${JSON.stringify({
          id: "lead-steer", object: "chat.completion.chunk",
          choices: [{ index: 0, delta: value, finish_reason }],
        })}\n\n`);
        delta({ role: "assistant", content: "Lead is working on the release checklist." });
        if (await Promise.race([state.teamLeadSteerGate.then(() => true), closed.then(() => false)])) {
          delta({ content: " Steer adopted." });
          delta({}, "stop");
          res.end("data: [DONE]\n\n");
        }
        return;
      }
      if (lastUser.includes("TEAM_MEMBER_STREAM_HOLD")) {
        const closed = once(res, "close");
        res.writeHead(200, { "content-type": "text/event-stream" });
        const delta = (value, finish_reason = null) => res.write(`data: ${JSON.stringify({
          id: "member-steer", object: "chat.completion.chunk",
          choices: [{ index: 0, delta: value, finish_reason }],
        })}\n\n`);
        delta({ role: "assistant", content: "Publisher is streaming the changelog." });
        if (await Promise.race([state.teamMemberSteerGate.then(() => true), closed.then(() => false)])) {
          delta({ content: " Member steer adopted." });
          delta({}, "stop");
          res.end("data: [DONE]\n\n");
        }
        return;
      }
      if (lastUser.includes("TEAM_WORKER_STOP")) {
        const closed = once(res, "close");
        res.writeHead(200, { "content-type": "text/event-stream" });
        const delta = value => res.write(`data: ${JSON.stringify({
          id: "publisher", object: "chat.completion.chunk",
          choices: [{ index: 0, delta: value, finish_reason: null }],
        })}\n\n`);
        delta({ role: "assistant", reasoning_content: "Review the release checklist." });
        if (await Promise.race([state.teamWriteGate.then(() => true), closed.then(() => false)])) {
          delta({ content: "The publisher is drafting the release notes." });
        }
        await closed;
        return;
      }
      const teamScript = lastUser.includes("TEAM_RELEASE_BRIEF") ? [
        { think: "Check the release before publishing.", call: ["start_member", { members: [
          { name: "Verifier", role: "Verify the release", brief: "TEAM_WORKER_FAIL" },
          { name: "Publisher", role: "Prepare the release", brief: "TEAM_WORKER_STOP" },
        ] }] },
        { call: ["send", { to: "user", body: "Both members are checking the release." }] },
        { call: ["send", { to: "user", body: "Which release should we publish?", needs_reply: true,
          options: [{ id: "ship", label: "Ship the build" }, { id: "hold", label: "Hold the build" }],
          allow_custom: true }] },
        { text: "Release options sent." },
      ] : lastUser.includes("(selected ship)") ? [
        { call: ["send", { to: "user", body: "The release answer reached the Lead." }] },
        { text: "Decision received." },
      ] : null;
      // Scripted turns: each step streams optional reasoning and text, then one call or the end.
      const script = reviewing ? state.reviewScript : teamScript || fixtures || (lastUser.includes("Use studio.generate") ? [
        { call: ["studio.generate", { prompt: "Reference portrait", params: { cfg: 9, seed: 8208 } }] },
        { text: "The reference image is ready." },
      ] : lastUser.includes("Save a recipe named Window Study") ? [
        { call: ["studio.save", { target: "recipe", recipe: { name: "Window Study", prefix: { positive: "Morning light on the floor" } } }] },
        { text: "Saved the Window Study recipe." },
      ] : lastUser.includes("DETAIL_RUN") ? [
        { think: Array.from({ length: 80 }, (_, i) => `Thought line ${i + 1}.`).join("\n"),
          call: ["bash", { command: "i=1; while [ \"$i\" -le 200 ]; do printf 'check line %03d\\n' \"$i\"; i=$((i+1)); done; exit 3" }] },
        { call: ["write", { path: "detail-notes.txt", content: "status: checked\noutput: reviewed\n" }] },
        { text: "Inspection complete. The notes record the result." },
      ] : lastUser.includes("TREE_ORIGINAL") || lastUser.includes("TREE_ALT") ? [
        { call: ["write", { path: "tree-proof.txt", content: lastUser.includes("TREE_ALT") ? "alternate\n" : "original\n" }] },
        { text: "Deployment notes updated." },
      ] : lastUser.includes("DETAIL_RAW") ? [
        { call: ["read", { path: "large-detail.txt" }] },
        { text: "Read complete." },
      ] : lastUser.includes("EDITS") ? [
        { think: "Write the notes, then run the check.", call: ["write", { path: "notes.txt", content: "one\ntwo\n" }] },
        { call: ["bash", { command: "echo checking; exit 3" }] },
        { text: "EDITS_DONE 写好了 `notes.txt`，检查命令失败了一次。" },
      ] : lastUser.includes("SANDBOX_WRITE") ? [
        { text: Array.from({ length: 60 }, (_, i) => `Checked entry ${i + 1}.`).join("\n\n"),
          call: ["write", { path: state.outsideFile, content: "outside\n" }] },
        { text: "The file stays as it was." },
      ] : lastUser.includes("ONE") ? [
        { call: ["read", { path: "fixture.txt" }] },
        { text: "ONE_DONE 里面只有一行 `before`。" },
      ] : lastUser.includes("SLOW") ? [
        { think: "Run the slow check.", text: "SLOW_NOTE 我先跑一下慢命令。", call: ["bash", { command: `cat ${JSON.stringify(state.slowGate)} > /dev/null; echo slow-done` }] },
        { text: "SLOW_DONE 跑完了。" },
      ] : null);
      if (script) {
        const step = script[toolReplies.length] ?? script.at(-1);
        // A step can wait for the test, or for the client to drop the request.
        if (step.wait && await Promise.race([step.wait.then(() => false), once(res, "close").then(() => true)])) return;
        res.writeHead(200, { "content-type": "text/event-stream" });
        let first = true;
        const chunk = (delta, finish_reason) => {
          res.write(`data: ${JSON.stringify({
            id: `fixture-${state.requests.length}`, object: "chat.completion.chunk",
            choices: [{ index: 0, delta: first ? { role: "assistant", ...delta } : delta, finish_reason }],
            usage: finish_reason ? { prompt_tokens: 3300, completion_tokens: 20, total_tokens: 3320 } : undefined,
          })}\n\n`);
          first = false;
        };
        if (step.think) for (const part of step.think.split(" ")) chunk({ reasoning_content: part + " " }, null);
        if (step.text) chunk({ content: step.text }, null);
        if (step.call) {
          chunk({ tool_calls: [{ index: 0, id: `fixture-${step.call[0]}-${state.requests.length}`, type: "function",
            function: { name: step.call[0], arguments: JSON.stringify(step.call[1]) } }] }, null);
          chunk({}, "tool_calls");
        } else {
          chunk({}, "stop");
        }
        res.end("data: [DONE]\n\n");
        return;
      }
      if (lastUser.includes("STREAM_TOOLS")) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        const chunk = (delta, finish_reason, usage) => res.write(`data: ${JSON.stringify({
          id: `fixture-stream-${state.requests.length}`, object: "chat.completion.chunk",
          choices: [{ index: 0, delta, finish_reason }], usage,
        })}\n\n`);
        if (toolReplies.length === 0) {
          res.flushHeaders();
          chunk({ role: "assistant", content: "Inspecting workspace files in parallel." }, null);
          const pad = " ".repeat(140);
          chunk({ tool_calls: [
            { index: 0, id: "st-1", type: "function", function: { name: "read", arguments: "{\"path\":\"fixture.txt\"}" } },
            { index: 1, id: "st-2", type: "function", function: { name: "search", arguments: "{\"pattern\":\"before\",\"path\":\".\"}" } },
            { index: 2, id: "st-3", type: "function", function: { name: "read", arguments: `{"path":"fixture.txt"${pad}` } },
            { index: 3, id: "st-4", type: "function", function: { name: "search", arguments: `{"pattern":"stream_probe","path":"."${pad}` } },
          ] }, null);
          await Promise.race([state.streamToolsGate.promise, once(res, "close")]);
          if (res.destroyed) return;
          chunk({ tool_calls: [
            { index: 2, function: { arguments: "}" } },
            { index: 3, function: { arguments: "}" } },
          ] }, null);
          chunk({}, "tool_calls", { prompt_tokens: 1200, completion_tokens: 40, total_tokens: 1240 });
        } else {
          chunk({ role: "assistant", content: "STREAM_TOOLS_DONE" }, null);
          chunk({}, "stop", { prompt_tokens: 1300, completion_tokens: 10, total_tokens: 1310 });
        }
        res.end("data: [DONE]\n\n");
        return;
      }
      if (lastUser.includes("TOOLS")) {
        // Three steps: reasoning, text and `bash`. Then reasoning and `read`. Then the final text.
        const userAt = input.messages.findLastIndex(m => m.role === "user");
        const step = input.messages.slice(userAt).filter(m => m.role === "tool").length;
        res.writeHead(200, { "content-type": "text/event-stream" });
        const chunk = (delta, finish_reason, usage) => res.write(`data: ${JSON.stringify({
          id: `fixture-${state.requests.length}`, object: "chat.completion.chunk",
          choices: [{ index: 0, delta, finish_reason }], usage,
        })}\n\n`);
        const call = (id, name, args) => chunk({ tool_calls: [{
          index: 0, id, type: "function", function: { name, arguments: JSON.stringify(args) } }] }, null);
        if (step < 2) {
          const thought = step === 0 ? "Look at the folder first." : "Now read the fixture file.";
          for (const [i, part] of thought.split(" ").entries()) {
            chunk(i === 0 ? { role: "assistant", reasoning_content: part + " " } : { reasoning_content: part + " " }, null);
          }
          if (step === 0) chunk({ content: "TEXT_ONE 我先看看当前目录。" }, null);
          if (step === 0) call(`fixture-bash-${state.requests.length}`, "bash", { command: "ls" });
          else call(`fixture-read-${state.requests.length}`, "read", { path: "fixture.txt" });
          chunk({}, "tool_calls", { prompt_tokens: 3300, completion_tokens: 20, total_tokens: 3320 });
        } else {
          for (const [i, part] of (FINAL_MD.match(/[\s\S]{1,32}/g) ?? []).entries()) {
            chunk(i === 0 ? { role: "assistant", content: part } : { content: part }, null);
          }
          chunk({}, "stop", { prompt_tokens: 3400, completion_tokens: 90, total_tokens: 3490 });
        }
        res.end("data: [DONE]\n\n");
        return;
      }
      if (input.messages?.some(m => m.role === "system" && String(m.content).startsWith("Write a short title"))) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { role: "assistant", content: "Fixture title" }, finish_reason: "stop" }] })}\n\n`);
        res.end("data: [DONE]\n\n");
        return;
      }
      if (last.includes("FAIL")) {
        res.writeHead(501, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: FAIL_MESSAGE } }));
        return;
      }
      res.writeHead(200, { "content-type": "text/event-stream" });
      const handoff = lastUser.includes("Stop the task here and write a handoff note.");
      let text = last.includes("CODE") ? CODE_REPLY : `Fixture reply ${state.requests.length}`;
      if (handoff) {
        res.flushHeaders();
        await Promise.race([state.handoffGate.promise, once(res, "close")]);
        if (res.destroyed) return;
        text = [
          "## Goal and acceptance\nVerify the image prompt reaches the model.",
          "## Corrections in force\nNone.",
          "## Done and evidence\nThe model received the image.",
          "## Files and side effects\nNone.",
          "## Open items and waits\nNone.",
          "## Next step\nContinue from the image reply.",
          "## Do not redo\nDo not resend the image.",
        ].join("\n\n");
      }
      const chunk = (delta, finish_reason, usage) => res.write(`data: ${JSON.stringify({
        id: `fixture-${state.requests.length}`, object: "chat.completion.chunk",
        choices: [{ index: 0, delta, finish_reason }], usage,
      })}\n\n`);
      const parts = text.match(/[\s\S]{1,24}/g) ?? [];
      for (const [i, part] of parts.entries()) {
        chunk(i === 0 ? { role: "assistant", content: part } : { content: part }, null);
      }
      chunk({}, "stop", {
        prompt_tokens: 3300, completion_tokens: 70, total_tokens: 3370,
        vf_timings: { queue_ms: 1.0, prefill_tokens: 3300, prefill_ms: 1000.0, prefill_tok_s: 3300.0, decode_ms: 1000.0, decode_tok_s: 70.0 },
      });
      res.end("data: [DONE]\n\n");
    } catch (error) {
      state.mockErrors.push(`${req.method} ${req.url}: ${error}`);
      if (!res.headersSent) res.writeHead(500);
      res.end();
    }
  });
}

async function main() {
  const { values } = parseArgs({ options: {
    "harness-bin": { type: "string" }, "web-dir": { type: "string" }, report: { type: "string" },
    shots: { type: "string" },
  } });
  const harnessBinRaw = values["harness-bin"] ?? process.env.VF_HARNESS_BIN;
  assert(harnessBinRaw, "Usage: node tools/harness_interaction_e2e.mjs [--harness-bin PATH | VF_HARNESS_BIN=PATH] [--web-dir DIR] [--report FILE] [--shots DIR]");
  const harnessBin = resolve(harnessBinRaw);
  const webDir = values["web-dir"] ? resolve(values["web-dir"]) : null;
  const tmp = await mkdtemp(join(realpathSync(tmpdir()), "vf-interaction-"));
  const slowGate = join(tmp, "slow.gate");
  await execFile("mkfifo", [slowGate]);
  const state = {
    requests: [], imageJobs: [], mockErrors: [], consoleErrors: [], pageErrors: [], slowGate, reviewScript: [],
    handoffGate: Promise.withResolvers(),
    streamToolsGate: Promise.withResolvers(),
  };
  let failTeamWorker, writeTeamWorker, releaseTeamLeadSteer, releaseTeamMemberSteer;
  state.teamFailGate = new Promise(resolve => { failTeamWorker = resolve; });
  state.teamWriteGate = new Promise(resolve => { writeTeamWorker = resolve; });
  state.teamLeadSteerGate = new Promise(resolve => { releaseTeamLeadSteer = resolve; });
  state.teamMemberSteerGate = new Promise(resolve => { releaseTeamMemberSteer = resolve; });
  const report = [];
  const failures = [];
  const log = line => { report.push(line); console.log(line); };
  const check = (ok, line) => {
    log(`${ok ? "PASS" : "FAIL"} ${line}`);
    if (!ok) failures.push(line);
  };
  const mock = modelServer(state);
  let server = null;
  let chrome = null;
  let cdp = null;
  try {
    mock.listen(0, "127.0.0.1");
    await once(mock, "listening");
    const model = `http://127.0.0.1:${mock.address().port}/v1`;
    const workspace = join(tmp, "workspace");
    await mkdir(workspace);
    // A sibling folder, because a grant never covers a folder that holds the workspace.
    state.outsideFile = join(tmp, "outside", "notes.txt");
    await mkdir(join(tmp, "outside"));
    await writeFile(join(workspace, "fixture.txt"), "before\n");
    const studioHome = join(tmp, "home");
    await mkdir(studioHome);
    const token = "fictional-interaction-fixture";
    server = launch(harnessBin, [
      "serve", "--listen", "127.0.0.1:0", "--base-url", model, "--model", "mock-1", "--model", "mock-2", "--protocol", "chat",
      "--data-dir", join(tmp, "data"), ...(webDir ? ["--web-dir", webDir] : []), "--permission-mode", "full-access",
    ], { env: { ...process.env, VESPERFORGE_HOME: studioHome, VF_HARNESS_TOKEN: token, VF_HARNESS_API_KEY: "" } });
    const base = await until("harness address", () => {
      assert.equal(server.exit, null, server.output);
      return server.output.match(/listening on (http:\/\/127\.0\.0\.1:\d+)/)?.[1];
    });
    chrome = launchChrome(await findChrome(), join(tmp, "chromium"), "1440,900");
    const port = await chromePort(chrome);
    const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    const tab = tabs.find(target => target.type === "page");
    cdp = await connectCdp(tab.webSocketDebuggerUrl, (method, params) => {
      if (method === "Runtime.consoleAPICalled" && params.type === "error") {
        state.consoleErrors.push(params.args.map(arg => arg.value ?? arg.description).join(" "));
      } else if (method === "Runtime.exceptionThrown") {
        state.pageErrors.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
      }
    });
    await Promise.all(["Page", "Runtime"].map(domain => cdp.send(`${domain}.enable`)));
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
    const cpuThrottle = Number(process.env.VF_E2E_CPU_THROTTLE);
    if (Number.isFinite(cpuThrottle) && cpuThrottle > 1) {
      await cdp.send("Emulation.setCPUThrottlingRate", { rate: cpuThrottle });
    }
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: `(${observeFrames.toString()})(${observeWasmEvents.toString()});` });

    const evaluate = async expression => {
      const reply = await cdp.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })
        .catch(async error => {
          // A page that stops answering leaves a picture and the expression it hung on.
          const pic = await cdp.send("Page.captureScreenshot", { format: "png" }, 5000).catch(() => null);
          if (pic && values.shots) await writeFile(join(values.shots, "hang.png"), Buffer.from(pic.data, "base64"));
          throw new Error(`${error.message} on ${expression.slice(0, 160)}`);
        });
      assert(!reply.exceptionDetails, reply.exceptionDetails?.exception?.description ?? "evaluation failed");
      return reply.result.value;
    };
    const navigate = async path => {
      await evaluate("globalThis.vfLeft = true");
      await cdp.send("Page.navigate", { url: base + path });
      await until(`document ${path}`, () => evaluate("!globalThis.vfLeft && document.readyState === 'complete'"));
    };
    const api = async (path, body, method = "POST") => evaluate(`(async () => {
      const r = await fetch(${JSON.stringify(path)}, ${JSON.stringify(body === undefined ? {} : {
        method, headers: { "content-type": "application/json" }, body: JSON.stringify(body) })});
      return { status: r.status, body: await r.text() };
    })()`).then(r => { assert.equal(r.status, 200, `${path}: ${r.body}`); return JSON.parse(r.body); });
    const hits = () => evaluate("vfObserved.frame?.scene.hit_regions ?? []");
    const hit = (action, payload) => evaluate(`(vfObserved.frame?.scene.hit_regions ?? []).findLast(
      h => h.action === ${JSON.stringify(action)} && (${JSON.stringify(payload ?? null)} === null || h.payload === ${JSON.stringify(payload ?? null)})) ?? null`);
    const waitFrames = (n = 2) => evaluate(`new Promise(done => {
      let left = ${n};
      const step = () => { if (--left <= 0) done(true); else requestAnimationFrame(step); };
      requestAnimationFrame(step);
    })`);
    const mac = process.platform === "darwin";
    const mod = mac ? 4 : 2;
    // On macOS the system turns a Command chord into an editing command, and a CDP key event skips
    // the system. The event names the command itself. A page that prevents the key still blocks it.
    const macEditCommands = { a: ["selectAll"], c: ["copy"] };
    const key = async (keyName, code, vk, modifiers = 0) => {
      const commands = mac && modifiers === mod ? macEditCommands[keyName] : undefined;
      await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: keyName, code, windowsVirtualKeyCode: vk, modifiers, commands });
      await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", key: keyName, code, windowsVirtualKeyCode: vk, modifiers });
      await waitFrames();
    };
    // The app times a double Escape with `performance.now()` against `ESCAPE_TWICE_MS` (400 ms).
    // Pinning that clock puts each press inside or outside the window by construction, so CDP round
    // trips on a loaded host cannot split a double press. Release keeps the clock monotonic.
    const ESCAPE_TWICE_MS = 400;
    const withPinnedClock = async body => {
      await evaluate(`(() => {
        const clock = window.vfPinnedClock = { at: Performance.prototype.now.call(performance) };
        Object.defineProperty(performance, "now", { configurable: true, value: () => clock.at });
      })()`);
      try {
        return await body(ms => evaluate(`window.vfPinnedClock.at += ${ms}`));
      } finally {
        await evaluate(`(() => {
          const last = window.vfPinnedClock.at;
          delete window.vfPinnedClock;
          Object.defineProperty(performance, "now", { configurable: true, value: () => {
            const now = Performance.prototype.now.call(performance);
            if (now < last) return last;
            delete performance.now;
            return now;
          } });
        })()`);
      }
    };
    // Settled means no request is in flight, no timer is armed and two frames pass without a render.
    // Frames alone are not enough: a response that lands after a quiet gap still renders.
    const waitIdleFrames = async label => {
      const settledRenders = "vfObserved.frame && vfObserved.frame.next_timer_ms == null && vfObserved.pendingHttp === 0 ? vfObserved.renders : -1";
      await until(`${label} settled`, async () => {
        const before = await evaluate(settledRenders);
        if (before < 0) return false;
        await waitFrames(2);
        return await evaluate(settledRenders) === before;
      }, 5000);
      const before = await evaluate("vfObserved.renders");
      await waitFrames(4);
      const after = await evaluate("vfObserved.renders");
      const nextTimer = await evaluate("vfObserved.frame?.next_timer_ms ?? null");
      return { renders: after - before, nextTimer };
    };
    const texts = () => evaluate("[...(vfObserved.frame?.scene.commands ?? []), ...(vfObserved.frame?.scene.overlay ?? [])].filter(c => c.op === 'text').map(c => c.text)");
    const hasText = async needle => (await texts()).some(t => t.includes(needle));
    const move = async (x, y) => cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
    const center = r => [r.rect.x + r.rect.w / 2, r.rect.y + r.rect.h / 2];
    const click = async (action, payload, overlapsComposer = false, modifiers = 0) => {
      // Waits until the control holds still for two frames, so a click never lands where the
      // control was before a layout change.
      const region = await until(`settled ${action}`, async () => {
        const first = await hit(action, payload);
        if (!first) return null;
        await evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))");
        const second = await hit(action, payload);
        if (!second || JSON.stringify(second.rect) !== JSON.stringify(first.rect)) return null;
        if (modifiers) {
          const [x, y] = center(second);
          const top = await evaluate(`(vfObserved.frame?.scene.hit_regions ?? []).findLast(h =>
            ${x} >= h.rect.x && ${x} <= h.rect.x + h.rect.w && ${y} >= h.rect.y && ${y} <= h.rect.y + h.rect.h)?.id`);
          if (top !== second.id) return null;
        }
        return second;
      }, 5000);
      let [x, y] = center(region);
      if (overlapsComposer) {
        const composer = await evaluate('document.getElementById("vf-composer").getBoundingClientRect().toJSON()');
        const { rect } = region;
        const left = Math.max(rect.x, composer.left);
        const top = Math.max(rect.y, composer.top);
        const right = Math.min(rect.x + rect.w, composer.right);
        const bottom = Math.min(rect.y + rect.h, composer.bottom);
        assert(left < right && top < bottom, `${action} ${payload ?? ""} must overlap the composer`);
        x = (left + right) / 2;
        y = (top + bottom) / 2;
      }
      await move(x, y);
      const dom = await evaluate(`(() => {
        const e = document.elementFromPoint(${x}, ${y});
        const r = document.getElementById("vf-composer").getBoundingClientRect();
        return { top: e ? (e.id || e.tagName) : null,
          overlaps: ${x} >= r.left && ${x} < r.right && ${y} >= r.top && ${y} < r.bottom };
      })()`);
      if (overlapsComposer) {
        assert(dom.overlaps, `${action} ${payload ?? ""} must overlap the composer at ${x},${y}`);
        assert.equal(dom.top, "vf-layer-content", `${action} ${payload ?? ""} DOM hit at ${x},${y}`);
        log(`PASS ${action} ${payload ?? ""} hits vf-layer-content inside the composer`);
      } else if (dom.top !== "vf-layer-content") {
        log(`NOTE ${action} at ${x},${y} is covered by ${dom.top}`);
      }
      const topHit = await evaluate(`(vfObserved.frame?.scene.hit_regions ?? []).findLast(h => ${x} >= h.rect.x && ${x} <= h.rect.x + h.rect.w && ${y} >= h.rect.y && ${y} <= h.rect.y + h.rect.h)?.action ?? null`);
      if (topHit !== action) log(`NOTE ${action} at ${x},${y} is under hit ${topHit}`);
      await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", clickCount: 1, x, y, modifiers });
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", clickCount: 1, x, y, modifiers });
      await evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))");
      return region;
    };
    // Live events can move a rail row after the hover lands, so hover the row where it is now
    // until it holds still and shows its menu button, then open the menu.
    const openRowMenu = async session => {
      const r = await until("rail row menu", async () => {
        const before = await hit("sessions:open", session);
        if (!before) return null;
        await move(before.rect.x + 30, before.rect.y + before.rect.h / 2);
        await waitFrames(2);
        const after = await hit("sessions:open", session);
        return JSON.stringify(after?.rect) === JSON.stringify(before.rect) && (await hit("sessions:menu", session)) ? after : null;
      }, 5000);
      await click("sessions:menu", session);
      return r;
    };
    // Records each dispatched event and the intents it returned, to check what a click asked for.
    const installTrace = () => evaluate(`(async () => {
      const { WasmClient } = await import("/pkg/vf_web.js");
      const proto = WasmClient.prototype;
      if (proto.__vfTraced) return;
      proto.__vfTraced = true;
      globalThis.vfTrace = [];
      const dispatch = proto.dispatch_ui_event_json;
      proto.dispatch_ui_event_json = function (raw) {
        vfObserved.client = this;
        const out = dispatch.call(this, raw);
        const ev = JSON.parse(raw);
        if (ev.type !== "tick" && ev.type !== "pointer_move") vfTrace.push([ev.type, out.slice(0, 1200)]);
        return out;
      };
    })()`);
    const shot = async name => {
      if (!values.shots) return;
      await mkdir(values.shots, { recursive: true });
      const { data } = await cdp.send("Page.captureScreenshot", { format: "png" });
      await writeFile(join(values.shots, `${name}.png`), Buffer.from(data, "base64"));
    };
    const sendPrompt = async text => {
      await until("interactive composer", () => evaluate(`(() => { const c = document.getElementById("vf-composer");
        return Boolean(vfObserved.frame && !vfObserved.frame.composer_disabled && c && c.getClientRects().length); })()`));
      await installTrace();
      await evaluate('document.getElementById("vf-composer").focus()');
      await cdp.send("Input.insertText", { text });
      await until("draft synced", () => evaluate(`document.getElementById("vf-composer").value === ${JSON.stringify(text)}`));
      const sent = state.requests.length;
      await click("composer:send");
      await until("Send submits the draft", async () =>
        state.requests.length > sent && (await evaluate('document.getElementById("vf-composer").value')) === "", 10_000);
    };

    const pasteImage = name => evaluate(`(async () => {
      const c = document.createElement("canvas");
      c.width = 640; c.height = 400;
      const g = c.getContext("2d");
      const grad = g.createLinearGradient(0, 0, 640, 400);
      grad.addColorStop(0, "#2463EB"); grad.addColorStop(1, "#E3B341");
      g.fillStyle = grad; g.fillRect(0, 0, 640, 400);
      g.fillStyle = "#fff"; g.fillRect(40, 40, 120, 80);
      const blob = await new Promise(r => c.toBlob(r, "image/png"));
      const dt = new DataTransfer();
      dt.items.add(new File([blob], ${JSON.stringify(name)}, { type: "image/png" }));
      const area = document.getElementById("vf-composer");
      area.focus();
      area.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
      return true;
    })()`);
    const uploadedTrayThumb = label => until(label, async () => {
      const thumb = await hit("viewer:open_draft");
      const uploading = await hit("composer:send_waiting");
      return thumb?.rect.h === 48 && !uploading ? thumb : null;
    }, 10_000);

    await navigate("/recovery");
    await evaluate(`document.querySelector('input[name=token]').value = ${JSON.stringify(token)}; document.querySelector('form').requestSubmit(); true`);
    await until("signed in", () => evaluate("document.querySelector('h1')?.textContent === 'Recovery'"));
    const codeSession = await api("/v1/sessions", { cwd: workspace });
    const failSession = await api("/v1/sessions", { cwd: workspace });
    // Every empty session starts as a team. A check of a single agent picks it from the last row of
    // the permission menu, as a person does.
    const teamPlaceholder = 'vfObserved.frame?.composer_placeholder === "Brief the team"';
    const useSingleAgent = async () => {
      await waitFrames();
      if (!(await evaluate(teamPlaceholder))) return;
      await click("composer:perm_menu");
      await click("launchpad:mode", "single");
      await until("a single agent", () => evaluate(`!(${teamPlaceholder})`));
    };
    const open = async (addr, { team = false } = {}) => {
      await navigate(`/?${new URLSearchParams({ session: addr.session, branch: addr.branch })}`);
      await waitForWasmObserver(evaluate);
      await until(`snapshot of ${addr.session}`, () => evaluate("vfObserved.snapshotLoads > 0"));
      if (!team) await useSingleAgent();
    };

    const dragReplyAcrossCode = async () => {
      const points = await evaluate(`(() => {
        const { commands } = vfObserved.frame.scene;
        const start = commands.find(c => c.op === "text" && c.text.startsWith("我当前的运行目录"));
        const end = commands.find(c => c.op === "text" && c.mono && c.text === "}");
        if (!start || !end) return null;
        const width = __vfMeasureText(end.text, end.size, end.mono, end.weight);
        return [start.x + 0.1, start.y + start.line_height / 2,
          end.x + width - 0.1, end.y + end.line_height / 2];
      })()`);
      assert(points, "rendered reply and last code glyph provide drag coordinates");
      const [x, y, endX, endY] = points;
      const pixel = `vfHashRegion(${x + 2}, ${y - 5}, 14, 10)`;
      await move(x, y);
      await waitFrames();
      assert.equal(await evaluate('document.getElementById("vf-layer-content").style.cursor'), "text");
      const before = await evaluate(pixel);
      await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", buttons: 1, clickCount: 1, x, y });
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", button: "left", buttons: 1, x: endX, y: endY });
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", clickCount: 1, x: endX, y: endY });
      await waitFrames();
      assert.equal(await evaluate("vfObserved.client.selection_text()"), CODE_REPLY.split("\n").slice(0, 2)
        .concat(CODE_REPLY.split("\n").slice(3, 6)).join("\n"));
      assert.notEqual(await evaluate(pixel), before, "the text selection changes the painted pixels");
      const highlights = await evaluate(`(() => {
        const frame = vfObserved.frame;
        const clips = [];
        const rects = [];
        for (const c of frame.scene.commands) {
          if (c.op === "push_clip") clips.push(c.rect);
          if (c.op === "pop_clip") clips.pop();
          if (c.op === "fill_rect" && c.radius === 0 && c.color.endsWith(", 0.22)")) {
            rects.push({ rect: c.rect, clip: clips.at(-1) });
          }
        }
        return { rects, deckY: frame.scene.hit_regions.find(h => h.id === "deck:bg")?.rect.y };
      })()`);
      assert(highlights.rects.length >= 4, "highlight spans the prose and the three code lines");
      for (const { rect, clip } of highlights.rects) {
        assert(clip && rect.y >= clip.y && rect.y + rect.h <= clip.y + clip.h,
          "the highlight stays inside the Work Stream clip");
        assert(rect.y + rect.h <= highlights.deckY, "the highlight ends above the Command Deck");
      }
    };
    const copyChord = () => key("c", "KeyC", 67, mod);

    // A real reply with Chinese prose, a fenced code block and an unpaired backtick.
    await open(codeSession);
    await sendPrompt("CODE 请回复中文和代码块");
    await until("code reply committed", async () => {
      const snap = await api(`/v1/sessions/${codeSession.session}/branches/${codeSession.branch}`);
      return !snap.run && snap.nodes.some(n => n.kind === "assistant" && n.body.includes("fixture"));
    }, 20_000);
    check(state.requests.length >= 1, "a real streamed reply reached the fixture model");
    await until("code reply on canvas", () => hasText("println"), 5000).catch(() => null);
    await shot("code-session");
    await cdp.send("Browser.grantPermissions", {
      origin: base, permissions: ["clipboardReadWrite", "clipboardSanitizedWrite"],
    });
    // The committed reply still eases into place, and a drag measured before it stops misses the text.
    await waitIdleFrames("code reply");
    await dragReplyAcrossCode();
    assert.equal(await evaluate("document.activeElement.id"), "vf-layer-content");
    await copyChord();
    assert.equal(await evaluate("navigator.clipboard.readText()"),
      await evaluate("vfObserved.client.selection_text()"), "Mod+C writes the exact canvas text");
    const editMenuCopy = await evaluate(`(() => {
      const data = new DataTransfer();
      const event = new ClipboardEvent("copy", { bubbles: true, cancelable: true, clipboardData: data });
      document.activeElement.dispatchEvent(event);
      return { handled: event.defaultPrevented, text: data.getData("text/plain") };
    })()`);
    assert.deepEqual(editMenuCopy, { handled: true, text: await evaluate("vfObserved.client.selection_text()") },
      "the browser Edit menu copy event uses the canvas text");
    const inputPoint = await evaluate(`(() => {
      const r = document.getElementById("vf-composer").getBoundingClientRect();
      return { x: r.x + 10, y: r.y + 10 };
    })()`);
    await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", clickCount: 1, ...inputPoint });
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", clickCount: 1, ...inputPoint });
    await waitFrames();
    assert.equal(await evaluate("document.activeElement.id"), "vf-composer");
    assert.equal(await evaluate("vfObserved.client.selection_text()"), "");
    assert.equal(await evaluate(`vfObserved.frame.scene.commands.some(c =>
      c.op === "fill_rect" && c.radius === 0 && c.color.endsWith(", 0.22)"))`), false);
    await cdp.send("Input.insertText", { text: "draft 中文" });
    await evaluate('document.getElementById("vf-composer").select()');
    await copyChord();
    assert.equal(await evaluate("navigator.clipboard.readText()"), "draft 中文",
      "the composer keeps native copy after clearing the canvas selection");
    await evaluate(`(() => {
      const composer = document.getElementById("vf-composer");
      composer.value = "";
      composer.dispatchEvent(new Event("input", { bubbles: true }));
    })()`);
    log("PASS canvas drag selection across Chinese prose and code, clipboard copy, and native composer copy");


    // A failed run, with the full reason readable.
    await open(failSession);
    await sendPrompt("FAIL with an image");
    await until("failed run", async () => {
      const snap = await api(`/v1/sessions/${failSession.session}/branches/${failSession.branch}`);
      return !snap.run;
    }, 20_000);
    await until("failure card rendered", () => hasText("multimodal"), 5000).catch(() => null);
    await shot("fail-session");

    // Switching to the session with prose and code renders quickly and goes idle.
    const switchStart = performance.now();
    await open(codeSession);
    await until("code session painted", () => hasText("println"), 5000).catch(() => null);
    const switchMs = performance.now() - switchStart;
    const textsNow = await texts();
    check(textsNow.some(t => t.includes("println")), `fenced code renders as a code block (switch ${switchMs.toFixed(0)} ms)`);
    const idleCheck = await waitIdleFrames("idle session");
    check(idleCheck.renders === 0 && idleCheck.nextTimer === null,
      `an idle session renders ${idleCheck.renders} frames after settling (next_timer_ms=${idleCheck.nextTimer})`);

    // Prose stays inside the canvas.
    const overflow = await evaluate(`(() => {
      const f = vfObserved.frame; const w = innerWidth;
      return f.scene.commands.filter(c => c.op === "text" && c.max_width == null && c.x > w).length;
    })()`);
    check(overflow === 0, `no text starts outside the viewport (${overflow})`);

    // Representative browser pixel check for hover stability under sub-pixel pointer jitter.
    // Exhaustive coverage across all deck/topbar controls lives in vf-web unit tests.
    const hoverStable = async (target, label) => {
      const [x, y] = center(target);
      await move(x, y);
      await until(`hover ${label} settled`, () => evaluate(
        "Boolean(vfObserved.frame && (vfObserved.frame.next_timer_ms == null || vfObserved.frame.next_timer_ms >= 100))",
      ), 3000);
      await waitFrames(2);
      const pad = 6;
      const rx = target.rect.x - pad;
      const ry = target.rect.y - pad;
      const rw = target.rect.w + 2 * pad;
      const rh = target.rect.h + 2 * pad;
      const hashes = new Set();
      for (let i = 0; i < 6; i += 1) {
        await move(x + (i % 2 ? 0.5 : -0.5), y);
        await waitFrames(1);
        hashes.add(await evaluate(`vfHashRegion(${rx}, ${ry}, ${rw}, ${rh})`));
      }
      check(hashes.size === 1, `hover ${label}: ${hashes.size} distinct pixel hashes across 6 jitter frames`);
    };
    const hoverTargets = (await hits()).filter(h => h.cursor === "pointer" &&
      ["composer:attach", "composer:pick_attachments", "composer:model_menu", "composer:toggle_model_menu",
        "composer:perm_menu", "composer:toggle_permission_menu", "composer:usage_menu", "composer:toggle_usage_popover",
        "topbar:cmdk", "topbar:sidebar", "ring0:toggle_host_menu", "topbar:details", "composer:send"].includes(h.action));
    check(hoverTargets.length >= 8, `workbench exposes ${hoverTargets.length} hoverable controls`);
    if (hoverTargets.length > 0) {
      await move(5, 5);
      await waitFrames(2);
      await hoverStable(hoverTargets[0], hoverTargets[0].action);
    }
    // Prompt actions appear while the pointer is over the prompt.
    await move(5, 5);
    await waitFrames(2);
    const promptCard = await hit("turn:hover");
    if (promptCard) {
      await move(promptCard.rect.x + 20, promptCard.rect.y + 10);
      const copy = await until("prompt copy action", () => hit("turn:copy"), 3000).catch(() => null);
      check(Boolean(copy), "prompt actions appear on hover");
      if (copy) await hoverStable(copy, "turn:copy");
    }
    await move(5, 5);


    // The failed session: the reason is readable in full and its recovery buttons are live.
    await open(failSession);
    await until("failure card", () => hasText("multimodal"), 5000).catch(() => null);
    const failTexts = (await texts()).join(" ");
    check(failTexts.includes("multimodal execution binding") && failTexts.includes("cannot be read"),
      "the failure card shows the whole model error");
    check(!failTexts.includes("has no m…"), "the model error is not cut short");
    for (const action of ["error:switch_model", "error:edit_prompt"]) {
      check(Boolean(await hit(action)), `failure card offers ${action}`);
    }
    await shot("fail-card");

    // The failed row: time, status mark and menu button never overlap.
    const rowGeometry = async uid => evaluate(`(() => {
      const f = vfObserved.frame;
      const row = f.scene.hit_regions.find(h => h.action === "sessions:open" && h.payload === ${JSON.stringify(uid)});
      if (!row) return null;
      const r = row.rect;
      const inRow = c => c.y >= r.y - 2 && c.y <= r.y + r.h;
      const ctx = document.createElement("canvas").getContext("2d");
      const texts = f.scene.commands.filter(c => c.op === "text" && inRow(c) && c.x > r.x + r.w * 0.55).map(c => {
        ctx.font = (c.weight || 400) + " " + c.size + "px " + (c.mono ? "ui-monospace, monospace" : "system-ui, sans-serif");
        return { text: c.text, x0: c.x, x1: c.x + ctx.measureText(c.text).width };
      });
      const icons = f.scene.commands.filter(c => c.op === "icon" && inRow(c.rect) && c.rect.x > r.x + r.w * 0.55)
        .map(c => ({ id: c.id, x0: c.rect.x, x1: c.rect.x + c.rect.w }));
      const red = c => ["#C62828", "#F47067"].includes(c.color);
      const strokes = f.scene.commands.filter(c => c.op === "line" && red(c) &&
        inRow({ y: c.y1 }) && inRow({ y: c.y2 }) && c.x1 > r.x + r.w * 0.55 &&
        c.x2 - c.x1 === 6 && Math.abs(c.y2 - c.y1) === 6);
      const [a, b] = strokes;
      const cross = strokes.length === 2 && a.x1 === b.x1 && a.x2 === b.x2 &&
        a.y1 === b.y2 && a.y2 === b.y1;
      const redDots = f.scene.commands.filter(c => c.op === "fill_rect" && red(c) && inRow(c.rect) &&
        c.rect.x > r.x + r.w * 0.55 && c.rect.w === 6 && c.rect.h === 6 && c.radius === 3).length;
      const failed = cross ? [{ x0: a.x1, x1: a.x2 }] : [];
      const more = f.scene.hit_regions.find(h => h.action === "sessions:menu" && h.payload === ${JSON.stringify(uid)});
      return { r, texts, icons, failed, strokes: strokes.length, redDots, more: more?.rect ?? null };
    })()`);
    const overlaps = g => {
      const items = [...g.texts, ...g.icons, ...g.failed];
      let bad = 0;
      for (let i = 0; i < items.length; i += 1) {
        for (let j = i + 1; j < items.length; j += 1) {
          if (items[i].x0 < items[j].x1 - 0.5 && items[j].x0 < items[i].x1 - 0.5) bad += 1;
        }
      }
      return bad;
    };
    await move(5, 5);
    const rest = await until("failed row at rest", async () => {
      const g = await rowGeometry(failSession.session);
      return g && g.failed.length === 1 && g.redDots === 0 ? g : null;
    }, 3000).catch(() => rowGeometry(failSession.session));
    check(rest && overlaps(rest) === 0 && rest.failed.length === 1 && rest.redDots === 0,
      `failed row at rest: ${JSON.stringify(rest?.texts.map(t => t.text))} + ${rest?.failed.length ?? 0} red cross(es), ${rest ? overlaps(rest) : "?"} overlaps`);
    if (rest) {
      await move(rest.r.x + 40, rest.r.y + rest.r.h / 2);
      const hovered = await until("failed row hovered", async () => {
        const g = await rowGeometry(failSession.session);
        return g && g.more && g.strokes === 0 && g.redDots === 0 ? g : null;
      }, 3000).catch(() => rowGeometry(failSession.session));
      check(hovered && hovered.more && overlaps(hovered) === 0 && hovered.strokes === 0 && hovered.redDots === 0,
        `failed row hovered: menu button alone, ${hovered ? overlaps(hovered) : "?"} overlaps`);
      await click("sessions:menu", failSession.session);
      check(Boolean(await hit("sessions:rename", failSession.session)) && Boolean(await hit("sessions:archive", failSession.session)),
        "row menu offers Rename and Archive");
      check(Boolean(await hit("sessions:copy_md", failSession.session)) && Boolean(await hit("sessions:export_md", failSession.session)),
        "row menu offers Copy as Markdown and Export Markdown");
      await shot("row-menu");
      await move(5, 5);
      await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", clickCount: 1, x: 900, y: 500 });
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", clickCount: 1, x: 900, y: 500 });
    }

    // Deck controls, menus and drawers on the code session.
    await open(codeSession);
    await until("deck", () => hit("composer:model_menu"), 5000);
    const intentsAfter = async fn => {
      await evaluate("globalThis.vfTrace = globalThis.vfTrace ?? []; vfTrace.length = 0");
      await fn();
      return evaluate("JSON.stringify(globalThis.vfTrace ?? [])");
    };
    await installTrace();
    const attachTrace = await intentsAfter(() => click("composer:attach"));
    check(attachTrace.includes("pick_attachments"), "+ opens the file picker");
    const replaceDraft = async text => {
      await evaluate('(() => { const c = document.getElementById("vf-composer"); c.focus(); c.select(); })()');
      if (text) {
        await cdp.send("Input.insertText", { text });
      } else {
        await key("Backspace", "Backspace", 8);
      }
      await until("draft rendered", () => evaluate(`vfObserved.frame?.composer_text === ${JSON.stringify(text)}`));
    };
    const draft = Array.from({ length: 9 }, (_, i) => `Draft line ${i + 1}`).join("\n");
    await replaceDraft(draft);
    check(await evaluate('document.getElementById("vf-composer").getBoundingClientRect().height > 120'),
      "the draft grows the native textarea to multiple lines");
    const codeBranch = `/v1/sessions/${codeSession.session}/branches/${codeSession.branch}`;
    await click("composer:perm_menu");
    await shot("permission-menu");
    await click("composer:set_permission", "ask", true);
    await until("permission switched", async () => (await api(codeBranch)).permissions?.mode === "ask");
    check(!(await hit("composer:set_permission", "ask")), "clicking Ask saves the permission and closes the menu");
    await click("composer:perm_menu");
    await click("composer:set_permission", "full-access", true);
    await until("permission restored", async () => (await api(codeBranch)).permissions?.mode === "full-access");
    await click("composer:model_menu");
    check(Boolean(await hit("composer:select_model", "mock-1")) && Boolean(await hit("composer:select_effort", "high")),
      "model menu lists the model and its efforts");
    await shot("model-menu");
    const pick = await intentsAfter(() => click("composer:select_effort", "high", true));
    check(pick.includes("select_model"), "picking an effort sends the selection");
    await until("effort shown in the deck", () => evaluate(`(() => {
      const scene = vfObserved.frame?.scene;
      const deck = scene?.hit_regions.find(hit => hit.id === "deck:bg")?.rect;
      return deck && scene.commands.some(c => c.op === "text" && c.text === "high"
        && c.x >= deck.x && c.x < deck.x + deck.w && c.y >= deck.y && c.y < deck.y + deck.h);
    })()`), 5000);
    check(true, "deck shows the picked effort");
    check(!(await hit("composer:select_effort", "low")), "the model menu closes after a pick");
    await click("composer:usage_menu");
    check(Boolean(await hit("composer:set_handoff", "80")), "context ruler opens its popover");
    await shot("context-popover");
    await click("composer:set_handoff", "80", true);
    await until("context preset saved", async () => (await api(codeBranch)).context?.ratio === 80);
    check(Boolean(await hit("composer:set_handoff", "80")), "picking a hand off point keeps the popover open while the line moves");
    await click("composer:usage_menu");
    check(!(await hit("composer:set_handoff", "80")), "the ruler closes its popover");
    await replaceDraft("/");
    const slashPopover = await until("slash completion above the composer", () => hit("composer:slash_menu"));
    check(await evaluate(`(() => {
      const composer = document.getElementById("vf-composer");
      return ${slashPopover.rect.y + slashPopover.rect.h} <= composer.getBoundingClientRect().top &&
        composer.style.pointerEvents === "auto";
    })()`), "slash completion above the composer keeps textarea pointer input");
    // A short viewport gives the slash list a scrollport above the Deck.
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 452, deviceScaleFactor: 2, mobile: false });
    await until("slash completion above the Deck in the short viewport", () => evaluate(`(() => {
      const scene = vfObserved.frame?.scene;
      const menu = scene?.hit_regions.find(h => h.id === "composer:slash_menu")?.rect;
      const deck = scene?.hit_regions.find(h => h.id === "deck:bg")?.rect;
      const composer = document.getElementById("vf-composer");
      return scene?.height === 452 && menu && deck && composer &&
        menu.y + menu.h <= deck.y - 4 &&
        menu.y + menu.h <= composer.getBoundingClientRect().top &&
        getComputedStyle(composer).pointerEvents === "auto";
    })()`));
    check(Boolean(await hit("composer:run_slash", "/tree")), "slash completion stays open after resizing");
    check(await evaluate('document.activeElement?.id === "vf-composer"'), "slash completion keeps the composer focused");
    await cdp.send("Input.imeSetComposition", { text: "b", selectionStart: 1, selectionEnd: 1 });
    await until("composing slash query", () => evaluate(`document.activeElement?.id === "vf-composer" &&
      document.activeElement.value === "/b" && vfTrace.some(([type]) => type === "composer_composition")`));
    await cdp.send("Input.insertText", { text: "b" });
    await until("committed slash query", () => evaluate(`vfObserved.frame?.composer_text === "/b" &&
      document.activeElement?.id === "vf-composer"`));
    check(Boolean(await hit("composer:run_slash", "/btw")) && !(await hit("composer:run_slash", "/tree")),
      "IME input filters slash completion without leaving the composer");
    await key("Backspace", "Backspace", 8);
    await until("unfiltered slash completion", () => hit("composer:run_slash", "/tree"));
    check(!(await hit("composer:run_slash", "/btw")), "the unfiltered slash list clips rows below its scrollport");
    const [slashX, slashY] = center(await hit("composer:slash_menu"));
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: slashX, y: slashY, deltaX: 0, deltaY: 452 });
    await until("scrolling reveals the full /btw row", async () => (await hit("composer:run_slash", "/btw"))?.rect.h === 30);
    await shot("slash-completion-scrolled");
    await click("composer:run_slash", "/btw");
    check(await evaluate(`document.activeElement?.id === "vf-composer" &&
      document.activeElement.value === "/btw " && getComputedStyle(document.activeElement).pointerEvents === "auto"`),
      "clicking slash completion inserts the command and keeps composer pointer input");
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
    await replaceDraft("");
    const railBefore = Boolean(await hit("sessions:new"));
    await click("topbar:sidebar");
    const railAfter = Boolean(await hit("sessions:new"));
    check(railBefore !== railAfter, `sidebar button toggles the rail (${railBefore} -> ${railAfter})`);
    await click("topbar:sidebar");
    await click("topbar:details");
    await until("details drawer", () => hasText("Details"), 3000).catch(() => null);
    const det = (await texts()).join(" ");
    check(det.includes("Details") && det.includes("Workspace") && det.includes("mock-1"), "details drawer shows the session");
    await until("details drawer settled", () => evaluate("vfObserved.frame?.next_timer_ms == null"), 3000).catch(() => null);
    await shot("details");
    await click("inspector:close");
    await until("details drawer closed", async () => !(await hit("inspector:close")), 3000).catch(() => null);
    check(!(await hit("inspector:close")), "details drawer closes");

    // Command palette: open, search, run with Enter, close.
    await move(900, 500);
    await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: "k", code: "KeyK", modifiers: mod, windowsVirtualKeyCode: 75 });
    await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", key: "k", code: "KeyK", modifiers: mod, windowsVirtualKeyCode: 75 });
    await until("palette", () => hit("palette:close"), 3000).catch(() => null);
    check(Boolean(await hit("palette:close")), "⌘K opens the palette");
    await cdp.send("Input.insertText", { text: "FAIL" });
    await until("palette search finds failed session", async () =>
      (await hits()).some(h => h.action === "sessions:open" && h.payload === failSession.session && h.rect.y < 400), 3000).catch(() => null);
    const paletteHits = (await hits()).filter(h => h.action === "sessions:open" && h.payload === failSession.session && h.rect.y < 400);
    check(paletteHits.length > 0, "palette search finds the failed session");
    await shot("palette");
    await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await until("palette ran", async () => !(await hit("palette:close")) &&
      (await evaluate("location.search")).includes(failSession.session), 5000).catch(() => null);
    check((await evaluate("location.search")).includes(failSession.session), "Enter runs the palette item");
    await click("topbar:cmdk");
    check(Boolean(await hit("palette:close")), "the ⌘K chip opens the palette");
    await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
    await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
    await until("palette closed", async () => !(await hit("palette:close")), 3000).catch(() => null);
    check(!(await hit("palette:close")), "Escape closes the palette");
    const clickAt = async (x, y) => {
      await move(x, y);
      await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", clickCount: 1, x, y });
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", clickCount: 1, x, y });
      await evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))");
    };
    // Text commands with their measured right edge, in page coordinates.
    const textBoxes = () => evaluate(`(() => {
      const ctx = document.createElement("canvas").getContext("2d");
      const f = vfObserved.frame?.scene;
      return [...(f?.commands ?? []), ...(f?.overlay ?? [])].filter(c => c.op === "text").map(c => {
        ctx.font = (c.italic ? "italic " : "") + (c.weight || 400) + " " + c.size + "px " + (c.mono ? "ui-monospace, monospace" : "system-ui, sans-serif");
        return { text: c.text, x: c.x, y: c.y, x1: c.x + ctx.measureText(c.text).width, weight: c.weight, max: c.max_width };
      });
    })()`);
    const resources = () => evaluate("performance.getEntriesByType('resource').length");
    const waitIdle = (addr, label) => until(label, async () => {
      const snap = await api(`/v1/sessions/${addr.session}/branches/${addr.branch}`);
      return !snap.run ? snap : null;
    }, 25_000);
    const waitJobWake = (addr, jobId, label) => until(label, async () => {
      const snap = await api(`/v1/sessions/${addr.session}/branches/${addr.branch}`);
      return !snap.run && snap.nodes.some(n => n.meta?.job_wake?.job_id === jobId) ? snap : null;
    }, 25_000);

    // A real multi step turn: reasoning, text and bash, then reasoning and read, then Markdown.
    const toolSession = await api("/v1/sessions", { cwd: workspace });
    await open(toolSession);
    await sendPrompt("TOOLS 在当前文件夹试用一下工具");
    const toolSnap = await waitIdle(toolSession, "tool turn done");
    check(toolSnap.nodes.filter(n => n.kind === "tool_call").length === 2, "the fixture turn ran bash and read");
    await open(toolSession);
    await until("final reply on canvas", () => hasText("FINAL_TWO"), 8000).catch(() => null);
    await waitFrames(2);
    // Closed by default: mid-turn prose splits the leading thought from the "3 steps" work row.
    const closedBoxes = await textBoxes();
    const stepsBox = closedBoxes.find(b => b.text === "steps");
    const countBox = closedBoxes.find(b => b.text === "3" && stepsBox && Math.abs(b.y + 10 - (stepsBox.y + 9)) < 4);
    const textOneY = closedBoxes.find(b => b.text.includes("TEXT_ONE"))?.y ?? NaN;
    const finalY = closedBoxes.find(b => b.text.includes("FINAL_TWO"))?.y ?? NaN;
    const workRow = await hit("turn:toggle_work");
    check(Boolean(stepsBox && countBox) && textOneY < stepsBox.y && stepsBox.y < finalY,
      `mid-turn prose splits the steps into "3 steps" above the answer (${textOneY} < ${stepsBox?.y} < ${finalY})`);
    check(workRow?.rect.h === 28, `the work row is one 28 px line (${workRow?.rect.h})`);
    const leaked = closedBoxes.filter(b => b.y > textOneY && b.y < finalY && (/^Thought|^Thinking/.test(b.text) || b.text === "ls" || b.text === "read"));
    check(leaked.length === 0, `no folded step shows while closed (${JSON.stringify(leaked.map(b => b.text))})`);
    await shot("collapsed");
    await click("turn:toggle_work");
    const foldSettled = () => evaluate("vfObserved.frame?.next_timer_ms == null");
    const hasExact = t => textBoxes().then(bs => bs.some(b => b.text === t));
    await until("steps expanded", async () => (await hasExact("ls")) && (await foldSettled()), 3000).catch(() => null);
    await waitFrames(2);
    const boxes = await textBoxes();
    const yOf = pred => boxes.find(pred)?.y ?? NaN;
    const thoughts = boxes.filter(b => /^Thought/.test(b.text));
    const order = [
      ["thought1", thoughts[0]?.y ?? NaN],
      ["text1", yOf(b => b.text.includes("TEXT_ONE"))],
      ["summary", yOf(b => b.text === "steps")],
      ["bash", yOf(b => b.text === "ls")],
      ["thought2", thoughts[1]?.y ?? NaN],
      ["read", yOf(b => b.text === "read")],
      ["final", yOf(b => b.text.includes("FINAL_TWO"))],
    ];
    log(`  order ${JSON.stringify(order)}`);
    check(order.every(([, y]) => Number.isFinite(y)) && order.every(([, y], i) => i === 0 || order[i - 1][1] < y),
      "opened: thought1 < text1 < summary < bash < thought2 < read < final text");
    // Each tool row shows how long the tool ran, from the result the kernel recorded.
    const lsY = yOf(b => b.text === "ls");
    const durations = boxes.filter(b => /^\d+(\.\d)?s$/.test(b.text) && Math.abs(b.y - lsY) < 6);
    check(durations.length === 1, `the bash row shows its run time (${JSON.stringify(durations.map(b => b.text))})`);
    check(thoughts.length === 2 && thoughts.every(t => /^Thought( \d+(\.\d)?s)?$/.test(t.text)) && thoughts[0].text !== "Thought",
      `thought rows show measured time only: ${JSON.stringify(thoughts.map(t => t.text))}`);
    const bashNode = toolSnap.nodes.find(n => n.kind === "tool_call" && n.meta?.tool === "bash");
    await click("turn:toggle_step", String(bashNode?.id));
    await until("bash output", async () => (await hasText("[exit 0]")) && (await foldSettled()), 3000).catch(() => null);
    const outBoxes = await textBoxes();
    const exitY = outBoxes.find(b => b.text === "[exit 0]")?.y ?? NaN;
    const lsOutY = outBoxes.find(b => b.text === "ls")?.y ?? NaN;
    const nextThoughtY = outBoxes.find(b => /^Thought/.test(b.text) && b.y > exitY)?.y ?? NaN;
    check(lsOutY < exitY && exitY < nextThoughtY,
      `a step row opens its own output in place (ls ${lsOutY} < exit ${exitY} < next thought ${nextThoughtY})`);
    await shot("expanded");
    await click("turn:toggle_step", String(bashNode?.id));
    await click("turn:toggle_work");
    const bashStepVisible = () => hits().then(hs => hs.some(h => h.action === "turn:toggle_step" && h.payload === String(bashNode?.id)));
    await until("steps folded", async () => !(await bashStepVisible()), 3000).catch(() => null);
    check(!(await bashStepVisible()) && (await hasText("steps")), "a second click folds the steps again");
    // The fold motion ends: a folded stream at rest paints no more frames.
    await move(5, 5);
    const foldIdle = await waitIdleFrames("folded stream");
    check(foldIdle.renders === 0 && foldIdle.nextTimer === null,
      `after folding, the stream renders ${foldIdle.renders} frames after settling (next_timer_ms=${foldIdle.nextTimer})`);
    check(!(await hits()).some(h => (h.action === "topbar:changes" || h.action === "diff:revert_file") && h.payload === "fixture.txt"),
      "the read call has no Diff chip");
    check(!boxes.some(b => b.text.includes("**") || b.text.includes("|---") || /^#+ /.test(b.text) || b.text.trim() === "|"),
      "no raw Markdown markers on canvas");
    check(boxes.some(b => b.text === "bash" && b.weight >= 600) && boxes.some(b => b.text === "加粗" && b.weight >= 600),
      "bold runs paint bold, in a table cell and in a list");
    const blockTexts = ["嵌套", "引用块", "la"].map(n => [n, boxes.some(b => b.text.includes(n))]);
    check(blockTexts.every(([, ok]) => ok), `lists, quotes and code blocks render ${JSON.stringify(blockTexts)}`);
    const streamRight = await evaluate("innerWidth");
    const past = boxes.filter(b => b.max == null && b.x1 > streamRight + 0.5);
    check(past.length === 0, `no text runs past the right edge (${JSON.stringify(past.slice(0, 3))})`);
    await shot("tools-markdown");

    // The real harness supplies both the inline detail and the full raw response.
    const detailSession = await api("/v1/sessions", { cwd: workspace });
    const longOutput = ("large read output " + "x".repeat(1000) + "\n").repeat(2100) + "RAW_OUTPUT_END\n";
    await writeFile(join(workspace, "large-detail.txt"), longOutput);
    await open(detailSession);
    await sendPrompt("DETAIL_RUN Verify the workspace checks and update the notes");
    const detailSnap = await waitIdle(detailSession, "turn detail fixture completed");
    const turnId = detailSnap.nodes.find(n => n.kind === "user").id;
    const detailSummary = detailSnap.turn_summaries.find(turn => turn.turn_node_id === turnId);
    assert(detailSummary, "the session path supplies per-turn telemetry");
    const canonical = await api(`/v1/sessions/${detailSession.session}/branches/${detailSession.branch}/turns/${turnId}?tip=${detailSummary.tip_node_id}`);
    assert(canonical.files.some(f => f.diff.path === "detail-notes.txt"),
      `expected a tracked write: ${JSON.stringify({ steps: canonical.steps.map(s => s.tool_calls.map(t =>
        [t.tool, t.output_total_bytes, t.is_error])), files: canonical.files.map(f => f.diff.path), failure: detailSnap.failure })}`);
    if (values.shots) {
      await mkdir(values.shots, { recursive: true });
      await writeFile(join(values.shots, "turn-detail-protocol.json"), JSON.stringify({
        snapshot: { addr: detailSnap.addr, head: detailSnap.head, nodes: detailSnap.nodes, rev: detailSnap.rev,
          branches: detailSnap.branches, turn_summaries: detailSnap.turn_summaries },
        detail: canonical,
      }, null, 2) + "\n");
    }
    const callId = tool => String(detailSnap.nodes.find(n => n.kind === "tool_call" && n.meta?.tool === tool).id);
    const thoughtId = String(detailSnap.nodes.find(n => n.kind === "reasoning").id);
    const openDetail = async () => {
      await click("turn:details", String(turnId));
      await until("turn summary and historical files", async () =>
        (await hasText("Prefill")) && (await hit("detail:file", "detail-notes.txt"))).catch(async error => {
        throw new Error(`${error.message}; canvas: ${JSON.stringify((await texts()).slice(-65))}, detail requests: ${
          await evaluate(`JSON.stringify(performance.getEntriesByType("resource").filter(r => r.name.includes("/turns/"))
            .map(r => [new URL(r.name).pathname, r.responseStatus]))`)}`);
      });
    };
    const drawerWheel = async deltaY => {
      const [x, y] = center(await hit("detail:back"));
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x, y: y + 160, deltaX: 0, deltaY });
      await waitFrames();
    };
    assert(!(await hasText("check line 200")), "the collapsed stream does not paint the final command line");
    await openDetail();
    assert(await hit("detail:copy", String(turnId)));
    assert(!(await hit("detail:menu")));
    const detailBoxes = await textBoxes();
    const stepsLabel = detailBoxes.find(box => box.text === "Steps");
    assert(stepsLabel && detailBoxes.some(box => box.text === "3" && box.x > stepsLabel.x && box.y === stepsLabel.y));
    const timeLabel = detailBoxes.find(box => box.text === "Time");
    const wall = timeLabel && detailBoxes.find(box => box.x > timeLabel.x &&
      Math.abs(box.y - timeLabel.y) < 1 && /^\d+\.\ds$/.test(box.text))?.text;
    assert(wall && detailBoxes.some(box => box.text === wall && box.x < timeLabel.x),
      "Time repeats the wall duration from the flow receipt");
    await click("detail:file", "detail-notes.txt");
    await until("historical diff", () => hasText("status: checked"));
    await shot("turn-detail-light");
    await click("detail:step", thoughtId);
    await until("reasoning text", () => hasText("Thought line 2"));
    await drawerWheel(1_600);
    await until("full reasoning beyond the stream cap", () => hasText("Thought line 80"));
    await drawerWheel(-100_000);
    await click("detail:step", thoughtId);
    await click("detail:step", callId("bash"));
    const lines = await until("first two command lines", async () => {
      const text = await textBoxes();
      const a = text.find(c => c.text === "check line 001");
      const b = text.find(c => c.text === "check line 002");
      return a && b ? [a, b] : null;
    });
    const [a, b] = lines;
    const x = a.x + 0.1, y = a.y + 10;
    const endX = b.x + await evaluate(`__vfMeasureText(${JSON.stringify(b.text)}, 12, true, 400)`) - 0.1;
    await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", buttons: 1, clickCount: 1, x, y });
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", button: "left", buttons: 1, x: endX, y: b.y + 10 });
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", x: endX, y: b.y + 10 });
    await waitFrames();
    const selectedText = "check line 001\ncheck line 002";
    assert.equal(await evaluate("vfObserved.client.selection_text()"), selectedText);
    await copyChord();
    await until("keyboard copy writes the selected lines", async () => (await evaluate("navigator.clipboard.readText()")) === selectedText);
    await evaluate(`(async () => {
      await navigator.clipboard.writeText("");
      window.addEventListener("contextmenu", ev => {
        window.__vfCtx = { id: ev.target?.id, prevented: ev.defaultPrevented };
      }, { once: true });
    })()`);
    await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "right", buttons: 2, clickCount: 1, x: x + 8, y });
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "right", buttons: 0, clickCount: 1, x: x + 8, y });
    assert.deepEqual(await until("canvas contextmenu event", () => evaluate("window.__vfCtx")),
      { id: "vf-layer-content", prevented: true });
    await until("canvas Copy menu", async () => (await hit("ctx:item", "0")) && (await texts()).includes("Copy"));
    assert.equal(await evaluate("vfObserved.client.selection_text()"), selectedText);
    await click("ctx:item", "0");
    await until("Copy menu closes", async () => !(await hits()).some(region => region.id === "ctx:bg"));
    assert.equal(await evaluate("vfObserved.client.selection_text()"), selectedText);
    await until("Copy writes the selected lines", async () => (await evaluate("navigator.clipboard.readText()")) === selectedText);
    await shot("turn-detail-selection");
    await evaluate('document.getElementById("vf-composer").focus()');
    await waitFrames();
    assert.equal(await evaluate("vfObserved.client.selection_text()"), "", "input focus clears drawer selection");
    await drawerWheel(100_000);
    await until("last command line in Details", () => hasText("check line 200")).catch(async error => {
      await shot("turn-detail-scroll-failure");
      const visible = (await texts()).filter(text => text.startsWith("check line "));
      throw new Error(`${error.message}; visible lines ${visible.at(0)} through ${visible.at(-1)}; expected last ${JSON.stringify(canonical.steps.flatMap(s =>
        s.tool_calls).find(t => t.tool === "bash").output.split("\n").slice(-3))}`);
    });
    await key("Escape", "Escape", 27);
    await until("Escape returns to session details", async () =>
      (await hasText("Workspace")) && !(await hit("detail:back")));
    log("PASS the real turn shows full reasoning and command output and copies selected lines");

    await navigate(`/?${new URLSearchParams({ session: detailSession.session, branch: detailSession.branch, theme: "dark" })}`);
    await openDetail();
    await click("detail:file", "detail-notes.txt");
    await until("reopened historical diff", () => hasText("status: checked"));
    await shot("turn-detail-dark");
    const rawSession = await api("/v1/sessions", { cwd: workspace });
    await open(rawSession);
    await sendPrompt("DETAIL_RAW Read the large test report");
    const rawSnap = await waitIdle(rawSession, "large output recorded");
    const rawTurn = rawSnap.nodes.find(n => n.kind === "user").id;
    const rawCall = rawSnap.nodes.find(n => n.kind === "tool_call" && n.meta?.tool === "read").id;
    const result = rawSnap.nodes.find(n => n.call_node_id === rawCall && n.kind === "tool_result");
    assert(result.body_truncated && Buffer.byteLength(result.body) <= 4096);
    const turnPath = `/v1/sessions/${rawSession.session}/turns/${rawTurn}`;
    const detail = await api(`${turnPath}?tip=${rawSnap.head}`);
    const read = detail.steps.flatMap(step => step.tool_calls).find(tool => tool.call_node_id === rawCall);
    assert(read.output.startsWith(result.body) && Buffer.byteLength(read.output) === result.body_bytes);
    const nextPage = read.output.match(/Pass offset=(\d+) to read more/);
    assert(nextPage && !read.output_truncated);
    await open(rawSession);
    await click("turn:details", String(rawTurn));
    await until("real read detail response", () => evaluate(`performance.getEntriesByType("resource").some(r =>
      new URL(r.name).pathname === ${JSON.stringify(turnPath)} && r.responseStatus === 200)`));
    await waitFrames();
    await click("detail:step", String(rawCall));
    await until("read window output", () => hit("detail:well", `${rawCall}:output`));
    await drawerWheel(100_000);
    await until("read window pagination hint beyond the inline preview", () => hasText(nextPage[0]));
    assert(!(await hit("detail:raw", String(result.id))));
    log("PASS a real read uses the 4 KiB path preview and restores the full ReadWindow with its next offset");

    await open(rawSession);
    const rawPath = `/v1/sessions/${rawSession.session}/nodes/${result.id}/raw`;
    const shownBytes = await evaluate(`(() => {
      const native = window.fetch;
      window.__vfTurnDetailFetch = native;
      const prefix = ("large read output " + "x".repeat(1000) + "\\n").repeat(2100).slice(0, 2 * 1024 * 1024);
      const tail = "\\nRAW_OUTPUT_END\\n";
      const totalBytes = 2_200_000;
      const padding = ("raw continuation " + "x".repeat(990) + "\\n").repeat(110);
      const wire = ${JSON.stringify(detail)};
      const call = wire.steps.flatMap(step => step.tool_calls).find(tool => tool.call_node_id === ${rawCall});
      Object.assign(call, { output: prefix, output_total_bytes: totalBytes, output_truncated: true });
      window.__vfTurnDetailReads = [];
      window.fetch = (input, options) => {
        const path = new URL(typeof input === "string" ? input : input.url, location.href).pathname;
        if (path === ${JSON.stringify(turnPath)}) {
          window.__vfTurnDetailReads.push("detail");
          return Promise.resolve(new Response(JSON.stringify(wire), { headers: { "content-type": "application/json" } }));
        }
        if (path === ${JSON.stringify(rawPath)}) {
          window.__vfTurnDetailReads.push("raw");
          return Promise.resolve(new Response(prefix + padding.slice(0, totalBytes - prefix.length - tail.length) + tail));
        }
        return native(input, options);
      };
      return totalBytes;
    })()`);
    try {
      await click("turn:details", String(rawTurn));
      await until("large turn detail response", () => evaluate('window.__vfTurnDetailReads.includes("detail")'));
      await waitFrames();
      await click("detail:step", String(rawCall));
      await until("large output preview", () => hit("detail:well", `${rawCall}:output`));
      await drawerWheel(100_000);
      const raw = await until("raw expansion on a large read", () => hit("detail:raw", String(result.id)));
      assert(!(await hasText("RAW_OUTPUT_END")));
      await click("detail:raw", raw.payload);
      await until("raw output returned", () => evaluate('window.__vfTurnDetailReads.includes("raw")'));
      await drawerWheel(100_000);
      await until("last line of raw output", () => hasText("RAW_OUTPUT_END"));
      await shot("turn-detail-raw");
      assert.deepEqual(await evaluate("window.__vfTurnDetailReads"), ["detail", "raw"]);
      log(`PASS the browser renders the last line of the ${shownBytes}-byte raw response fixture`);
    } finally {
      await evaluate("window.fetch = window.__vfTurnDetailFetch; delete window.__vfTurnDetailFetch; delete window.__vfTurnDetailReads");
    }
    const detailIdle = await waitIdleFrames("turn details");
    check(detailIdle.nextTimer === null && detailIdle.renders === 0, "turn details stay idle after the raw response");

    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
    await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: true });
    await open(detailSession);
    await click("turn:details", String(turnId));
    await until("narrow turn details", () => hit("detail:step", callId("bash")));
    await click("detail:menu");
    const detailHits = (await hits()).filter(h => /^(detail:(step|menu|back|copy|all)|turn:rewind|nav:show)$/.test(h.action));
    assert(detailHits.length && detailHits.every(h => h.rect.h >= 44), "narrow drawer actions have 44 px targets");
    const tapColor = await evaluate("getComputedStyle(document.getElementById('vf-layer-content')).webkitTapHighlightColor");
    assert.equal(tapColor, "rgba(0, 0, 0, 0)", "a tap never tints the canvas");
    await click("detail:menu");
    await shot("turn-detail-narrow");
    log("PASS reload restores the recorded detail and the 390 px drawer actions are at least 44 px tall");
    await key("Escape", "Escape", 27);
    await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: false });
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
    // Consequences show on a folded row: changed lines open Changes, a failed command marks it red.
    const editSession = await api("/v1/sessions", { cwd: workspace });
    await open(editSession);
    await sendPrompt("EDITS 写一个文件再跑检查");
    await waitIdle(editSession, "edit turn done");
    await open(editSession);
    await until("edit reply", () => hasText("EDITS_DONE"), 8000).catch(() => null);
    await waitFrames(2);
    const editTexts = await texts();
    const pill = await hit("topbar:changes");
    const editRow = await hit("turn:toggle_work");
    assert(editRow, "the collapsed edit turn has a work row");
    const redMarks = await evaluate(`(() => {
      const row = ${JSON.stringify(editRow.rect)};
      return (vfObserved.frame?.scene.commands ?? []).filter(c => c.op === "icon" && c.id === "x" &&
        c.rect.x >= row.x && c.rect.x + c.rect.w <= row.x + row.w &&
        c.rect.y >= row.y && c.rect.y + c.rect.h <= row.y + row.h).length;
    })()`);
    log(`  change pill ${JSON.stringify(pill?.payload)} red marks ${redMarks}`);
    check(editTexts.includes("3") && editTexts.includes("steps") && editTexts.includes("+2") && Boolean(pill),
      "a folded row with a file write shows +2 as a pill that opens Changes");
    check(redMarks === 1 && !editTexts.includes("exit 3"), "a failed command marks the folded row with one red cross and stays folded");
    await shot("edits-folded");
    await click("turn:toggle_work");
    await until("edits open", () => hasText("echo checking; exit 3"), 3000).catch(() => null);
    const openTexts = await texts();
    check(openTexts.includes("write") && openTexts.includes("echo checking; exit 3") && openTexts.includes("+2"),
      "opened, the write row shows its changed lines and the command row its command");
    await shot("edits-open");
    await click("topbar:changes", pill?.payload);
    await until("changes drawer open", async () => (await hits()).some(h => h.action === "diff:revert_file"), 3000).catch(() => null);
    check((await hits()).some(h => h.action === "diff:revert_file"), "the change pill opens the Changes drawer");
    await shot("edits-changes");
    const lineHit = (await hits()).find(h => h.action === "diff:mention_line");
    if (lineHit) {
      await click("diff:mention_line", lineHit.payload);
      await until("mention inserted", () => evaluate('(document.getElementById("vf-composer")?.value || "").includes(":L")'), 3000).catch(() => null);
      const val = await evaluate('document.getElementById("vf-composer")?.value || ""');
      check(val.includes("@") && val.includes(":L"), `clicking a diff line inserts mention into Deck (${val})`);
      await evaluate('const c = document.getElementById("vf-composer"); if (c) { c.value = ""; c.dispatchEvent(new Event("input", { bubbles: true })); }');
    }
    await click("topbar:details");
    await until("changes drawer closed", async () => !(await hits()).some(h => h.action === "diff:revert_file"), 3000).catch(() => null);
    check(!(await hits()).some(h => h.action === "diff:revert_file"), "the inspector button closes the Changes drawer");

    // Mid-width desktop layout (800x900): a docked right pane auto-collapses the rail, Mod+B opens
    // the rail as an overlay without closing the right pane, Escape closes only the overlay rail,
    // and picking another session switches sessions and collapses the overlay rail.
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 800, height: 900, deviceScaleFactor: 2, mobile: false });
    await until("800px desktop frame renders with a docked rail", async () =>
      (await evaluate("vfObserved.frame?.scene.width === 800")) &&
      Boolean(await hit("sessions:new")) && !(await hit("rail:scrim")));
    check(Boolean(await hit("sessions:new")) && !(await hit("rail:scrim")),
      "800x900 desktop docks the left rail without a scrim");
    await click("topbar:changes", pill?.payload);
    await until("800px right pane docks and collapses the rail", async () =>
      Boolean(await hit("inspector:close")) && Boolean(await hit("inspector:bg")) &&
      !(await hit("inspector:scrim")) && !(await hit("sessions:new")) && !(await hit("rail:scrim")));
    const midComposerReady = await evaluate(`(() => {
      const c = document.getElementById("vf-composer");
      return Boolean(c && !c.disabled && !c.inert && !c.classList.contains("vf-anchor-parked")
        && getComputedStyle(c).pointerEvents !== "none" && c.getClientRects().length
        && vfObserved.frame && !vfObserved.frame.composer_disabled);
    })()`);
    check(Boolean(await hit("inspector:close")) && !(await hit("inspector:scrim")) &&
      !(await hit("sessions:new")) && !(await hit("rail:scrim")) && midComposerReady,
      "800x900 docks the right pane, collapses the rail without a scrim, and keeps the composer interactive");
    await key("b", "KeyB", 66, mod);
    await until("Mod+B opens the overlay rail at 800px", async () =>
      Boolean(await hit("rail:scrim")) && Boolean(await hit("sessions:new")) && Boolean(await hit("inspector:close")));
    check(Boolean(await hit("rail:scrim")) && Boolean(await hit("sessions:new")) && Boolean(await hit("inspector:close")),
      "Mod+B opens the left rail as an overlay drawer without closing the docked right pane");
    await key("Escape", "Escape", 27);
    await until("Escape closes only the overlay rail at 800px", async () =>
      !(await hit("rail:scrim")) && !(await hit("sessions:new")) &&
      Boolean(await hit("inspector:close")) && !(await hit("inspector:scrim")) &&
      await evaluate("Boolean(vfObserved.frame && !vfObserved.frame.composer_disabled)"));
    check(!(await hit("rail:scrim")) && !(await hit("sessions:new")) &&
      Boolean(await hit("inspector:close")) && !(await hit("inspector:scrim")) &&
      await evaluate("Boolean(vfObserved.frame && !vfObserved.frame.composer_disabled)"),
      "Escape closes only the overlay rail, leaves the right pane docked, and restores composer input");
    await key("b", "KeyB", 66, mod);
    await until("Mod+B reopens the overlay rail with another session row", async () =>
      Boolean(await hit("rail:scrim")) && Boolean(await hit("sessions:open", detailSession.session)));
    await click("sessions:open", detailSession.session);
    await until("picking a session from the overlay rail switches sessions and closes the drawer", async () =>
      (await evaluate("location.search")).includes(detailSession.session) && !(await hit("rail:scrim")));
    check((await evaluate("location.search")).includes(detailSession.session) && !(await hit("rail:scrim")),
      "picking another session from the overlay rail switches sessions and collapses the drawer");
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
    await until("1440px desktop frame restored", () => evaluate("vfObserved.frame?.scene.width === 1440"));
    log("PASS 800x900 mid-width desktop docking, Mod+B overlay rail, Escape layering, and session switch");

    // One step is its own row, never wrapped in a work row.
    const oneSession = await api("/v1/sessions", { cwd: workspace });
    await open(oneSession);
    await sendPrompt("ONE 看看 fixture.txt 写了什么");
    await waitIdle(oneSession, "single step turn done");
    await open(oneSession);
    await until("single step reply", () => hasText("ONE_DONE"), 8000).catch(() => null);
    await waitFrames(2);
    check(!(await hit("turn:toggle_work")) && (await texts()).includes("read"), "a single step shows as its own row");
    await shot("single-step");
    // Rewind without file changes: the head moves back and the prompt returns. The first
    // turn remains on the visible path after this rewind.
    await sendPrompt("ONE 再看一次");
    await waitIdle(oneSession, "second single step turn done");
    await open(oneSession);
    await until("second reply", async () => (await texts()).filter(t => t.includes("ONE_DONE")).length >= 2, 8000).catch(() => null);
    await waitFrames(2);
    const oneBefore = await api(`/v1/sessions/${oneSession.session}/branches/${oneSession.branch}`);
    const onePrompt = oneBefore.nodes.filter(n => n.kind === "user").at(-1);
    const oneCard = await hit("turn:hover", String(onePrompt.id));
    await move(oneCard.rect.x + 20, oneCard.rect.y + 10);
    await until("rewind button", () => hit("turn:rewind", String(onePrompt.id)), 3000).catch(() => null);
    await click("turn:rewind", String(onePrompt.id));
    const rewound = await until("rewound", async () => {
      const snap = await api(`/v1/sessions/${oneSession.session}/branches/${oneSession.branch}`);
      return snap.head !== oneBefore.head ? snap : null;
    }, 5000).catch(() => null);
    check(Boolean(rewound) && !(await hit("rollback:cancel")), "a rewind with no file changes opens no dialog and moves the head");
    await until("rewind response loaded", () => hit("toast:action"));
    check((await evaluate('document.getElementById("vf-composer").value')) === onePrompt.body && (await hasText("Rewound")),
      "the prompt returns to the composer and the toast offers Undo");
    await shot("rewind-no-files");
    await key("z", "KeyZ", 90, mod);
    const undone = await until("rewind undone", async () => {
      const snap = await api(`/v1/sessions/${oneSession.session}/branches/${oneSession.branch}`);
      return snap.head === oneBefore.head ? snap : null;
    }, 5000).catch(() => null);
    check(Boolean(undone), "Undo puts the head back");

    // A draft survives a reload, and `↑` brings back an earlier prompt as a new message that
    // adds a turn on the same branch.
    const draftSession = await api("/v1/sessions", { cwd: workspace });
    await open(draftSession);
    const multiline = "ONE 草稿第二问\n第二行";
    for (const prompt of ["ONE 草稿第一问", multiline]) {
      await sendPrompt(prompt);
      await waitIdle(draftSession, prompt);
    }
    const draftPath = `/v1/sessions/${draftSession.session}/branches/${draftSession.branch}`;
    const draftKey = JSON.stringify(`vf.draft:${draftSession.session}:${draftSession.branch}`);
    const composerValue = () => evaluate('document.getElementById("vf-composer").value');
    const clearComposer = () => evaluate(`(() => {
      const composer = document.getElementById("vf-composer");
      composer.value = "";
      composer.dispatchEvent(new Event("input", { bubbles: true }));
      composer.focus();
    })()`);
    const arrowKey = async (name, expected) => {
      await key(name, name, name === "ArrowUp" ? 38 : 40);
      await until(`${name} shows ${JSON.stringify(expected)}`, async () => (await composerValue()) === expected, 5000);
    };
    await evaluate('document.getElementById("vf-composer").focus()');
    await cdp.send("Input.insertText", { text: "未发送的草稿" });
    await until("unsent draft synced", async () => (await composerValue()) === "未发送的草稿");
    await open(draftSession);
    await until("the draft comes back after a reload", async () => (await composerValue()) === "未发送的草稿", 5000);
    check(await evaluate(`JSON.parse(localStorage.getItem(${draftKey}))?.t === "未发送的草稿"`),
      "the draft text is stored under its session and branch");
    await clearComposer();
    await until("an empty draft leaves storage", () => evaluate(`localStorage.getItem(${draftKey}) === null`), 5000);
    // A recalled multiline prompt keeps the caret moves until the caret reaches its first line.
    const caretToFirstLine = async () => {
      await arrowKey("ArrowUp", multiline);
      await until("ArrowUp moves the caret to the first line", () => evaluate(
        `document.getElementById("vf-composer").selectionStart <= ${multiline.indexOf("\n")}`), 5000);
    };
    await arrowKey("ArrowUp", multiline);
    await caretToFirstLine();
    await arrowKey("ArrowUp", "ONE 草稿第一问");
    await arrowKey("ArrowUp", "ONE 草稿第一问");
    await arrowKey("ArrowDown", multiline);
    await arrowKey("ArrowDown", "");
    await arrowKey("ArrowUp", multiline);
    await caretToFirstLine();
    await arrowKey("ArrowUp", "ONE 草稿第一问");
    const draftBefore = await api(draftPath);
    const sentBefore = state.requests.length;
    await click("composer:send");
    await until("the recalled prompt sends", async () =>
      state.requests.length > sentBefore && (await composerValue()) === "", 10_000);
    const draftAfter = await waitIdle(draftSession, "recalled prompt done");
    const usersBefore = draftBefore.nodes.filter(n => n.kind === "user");
    const usersAfter = draftAfter.nodes.filter(n => n.kind === "user");
    check(usersAfter.length === usersBefore.length + 1 && usersAfter.at(-1).body === "ONE 草稿第一问" &&
      usersAfter.at(-1).parent_id === draftBefore.head && draftAfter.branches.length === draftBefore.branches.length,
      `a recalled prompt adds one turn and no branch (${draftBefore.branches.length} -> ${draftAfter.branches.length})`);
    await open(draftSession);
    await until("the sent draft stays gone after a reload", async () =>
      (await composerValue()) === "" && await evaluate(`localStorage.getItem(${draftKey}) === null`), 5000);

    // Mid-turn prose splits the live run so the remark renders above the running 28 px step row.
    const slowSession = await api("/v1/sessions", { cwd: workspace });
    await open(slowSession);
    await sendPrompt("SLOW 跑一个慢命令");
    const liveSeen = await until("live work row", async () => (await texts()).some(t => t.startsWith("cat ") || t.includes("slow-done")), 8000).catch(() => false);
    const liveTexts = await texts();
    const liveStepHits = (await hits()).filter(h => h.action === "turn:toggle_step");
    const liveRow = liveStepHits.at(-1);
    check(Boolean(liveSeen) && liveTexts.some(t => t.includes("SLOW_NOTE")) && liveRow?.rect.h === 28,
      "a live run keeps mid-turn prose visible above the 28 px running step row");
    await shot("running");
    // While the run works: typing turns the primary key into `Steer ↵` with a stop icon and `⌥↵ queue`
    // beside it, and `⌥↵` puts the draft in the tray.
    await evaluate('document.getElementById("vf-composer").focus()');
    await cdp.send("Input.insertText", { text: "QUEUED 跑完再说" });
    await until("draft synced", () => evaluate(`document.getElementById("vf-composer").value === "QUEUED 跑完再说"`));
    await until("steer key", async () => (await texts()).includes("Steer"), 3000).catch(() => null);
    const hintTexts = await texts();
    const steerHits = await hits();
    check(hintTexts.includes("Steer") && hintTexts.includes("queue") && !hintTexts.includes("Stop")
      && steerHits.some(h => h.action === "composer:stop") && steerHits.some(h => h.action === "composer:send"),
      "a running deck with a draft shows a stop icon, Steer ↵ and ⌥↵ queue");
    const optionEnter = async () => {
      await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: "Enter", code: "Enter", modifiers: 1, windowsVirtualKeyCode: 13 });
      await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", modifiers: 1, windowsVirtualKeyCode: 13 });
    };
    await optionEnter();
    const queuedRow = await until("queue row", async () => (await hits()).find(h => h.action === "queue:focus") ?? null, 3000).catch(() => null);
    check(Boolean(queuedRow) && (await evaluate('document.getElementById("vf-composer").value')) === "" && (await hasText("QUEUED")),
      "⌥↵ clears the draft into a queue row above the input");
    for (const n of [2, 3]) {
      await cdp.send("Input.insertText", { text: `QUEUED ${n} 跑完再说` });
      await until("draft synced", () => evaluate(`document.getElementById("vf-composer").value === "QUEUED ${n} 跑完再说"`));
      await optionEnter();
      await until("draft cleared", () => evaluate('document.getElementById("vf-composer").value === ""'));
    }
    await until("three queued rows", async () => (await hits()).filter(h => h.action === "queue:focus").length === 3, 3000).catch(() => null);
    await waitFrames(2);
    const queueRows = (await hits()).filter(h => h.action === "queue:focus");
    const tray = queueRows.reduce((top, h) => Math.min(top, h.rect.y), Infinity);
    const tail = (await textBoxes()).filter(b => b.text.includes("SLOW_NOTE")).map(b => b.y).at(-1) ?? NaN;
    check(queueRows.length === 3 && tail < tray, `three queued rows sit above the input and the stream tail stays above them (${tail} < ${tray})`);
    await shot("running-queued");
    const queuedSent = state.requests.length;
    if (liveRow?.payload) await click("turn:toggle_step", liveRow.payload);
    // Unblock the FIFO-gated bash step without blocking libuv if no reader is attached yet.
    await until("slow gate reader", async () => {
      try {
        const fh = await openFile(slowGate, fsConstants.O_WRONLY | fsConstants.O_NONBLOCK);
        try {
          await fh.writeFile("go\n");
        } finally {
          await fh.close();
        }
        return true;
      } catch (err) {
        if (err?.code === "ENXIO") return false;
        throw err;
      }
    }, 5000);
    await waitIdle(slowSession, "slow turn done");
    await until("slow reply", () => hasText("SLOW_DONE"), 5000).catch(() => null);
    const relayed = await until("queued follow-ups sent", async () => {
      const snap = await api(`/v1/sessions/${slowSession.session}/branches/${slowSession.branch}`);
      return !snap.run && snap.nodes.filter(n => n.kind === "user" && n.body.includes("QUEUED")).length === 3 ? snap : null;
    }, 25_000).catch(() => null);
    check(Boolean(relayed) && state.requests.length > queuedSent, "the queued follow-ups are sent one at a time when each run ends");
    await waitIdle(slowSession, "queued turns done");
    await until("queue tray empty", async () => !(await hits()).some(h => h.action === "queue:focus"), 3000).catch(() => null);
    check(!(await hits()).some(h => h.action === "queue:focus"), "the tray empties once the follow-up is sent");
    check((await texts()).some(t => /^Thought/.test(t)), "a row opened during the run stays open after it ends");
    await shot("running-opened-then-done");

    // A refused write parks its run on a card. The kernel, not the click, settles the card into a row.
    const sandboxSession = await api("/v1/sessions", { cwd: workspace });
    const sandboxAnswers = async () => (await hits()).filter(h => /^sandbox:(open_elevation|keep_denied)$/.test(h.action)).length;
    const sandboxRow = async (title, sentence) => {
      await until(`${title} row`, async () => (await sandboxAnswers()) === 0 && (await hits()).some(h => h.action === "step:sandbox"));
      const id = (await hits()).findLast(h => h.action === "step:sandbox").id.split(":").at(-1);
      if (!(await hit("sandbox:copy_details", id))) await click("turn:toggle_step", id);
      await until(`${title} sentence`, () => hasText(sentence));
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: 700, y: 300, deltaX: 0, deltaY: 10000 });
      await until(`${title} details above the composer`, async () => {
        const [copy, deck] = [await hit("sandbox:copy_details", id), await hit("deck:bg")];
        return copy && copy.rect.y + copy.rect.h <= deck.rect.y;
      });
      await waitIdleFrames(`${title} row`);
      await evaluate('navigator.clipboard.writeText("")');
      await click("sandbox:copy_details", id);
      const copied = await until(`${title} copied`, async () => {
        const text = await evaluate("navigator.clipboard.readText()");
        return text.includes(sentence) ? text : null;
      });
      check((await sandboxAnswers()) === 0 && !(await hasText("No single permission")), `${title}: the open row offers only Copy details`);
      return copied;
    };
    await open(sandboxSession);
    await sendPrompt("SANDBOX_WRITE first");
    await until("sandbox card", () => hit("sandbox:keep_denied"));
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: 700, y: 300, deltaX: 0, deltaY: -10000 });
    await until("sandbox card in the pulse", async () => (await hit("pulse:jump_approval")) && await hasText("Awaiting approval"));
    check((await sandboxAnswers()) === 0 && !(await hit("approval:allow_once")), "the pulse offers no inline answer to a sandbox denial");
    await click("pulse:jump_approval");
    await until("jump shows the sandbox card", () => hit("sandbox:keep_denied"));
    await evaluate(`(() => {
      const original = window.fetch;
      window.vfSandbox = { commands: 0, fail: true };
      window.fetch = (input, init) => {
        const path = new URL(typeof input === "string" ? input : input.url, location.href).pathname;
        if (path !== "/v1/commands") return original(input, init);
        vfSandbox.commands += 1;
        return vfSandbox.fail ? Promise.resolve(Response.json({}, { status: 500 })) : original(input, init);
      };
    })()`);
    await key("Enter", "Enter", 13, mod);
    check(await evaluate("vfSandbox.commands === 0"), "Mod+Enter sends nothing for a sandbox denial");
    await click("sandbox:keep_denied");
    await until("a failed answer enables the card again", async () =>
      (await evaluate("vfSandbox.commands === 1")) && (await sandboxAnswers()) === 2);
    await evaluate("vfSandbox.fail = false");
    await click("sandbox:open_elevation");
    await until("allow once dialog", () => hit("dialog:scrim"));
    await key("Escape", "Escape", 27);
    const keptSnap = await waitIdle(sandboxSession, "Escape keeps the denial");
    check(keptSnap.nodes.every(n => !n.meta?.ui_details?.sandbox?.grant && !n.meta?.ui_details?.sandbox_allowed_once),
      "Escape in the dialog keeps the write denied and lets the run end");
    check((await sandboxRow("denied", "The sandbox blocked this write.")).includes(state.outsideFile.split("/").at(-1)),
      "Copy details names the refused path");
    await open(sandboxSession);
    await sandboxRow("denied after a reload", "The sandbox blocked this write.");
    await sendPrompt("SANDBOX_WRITE second");
    await until("second sandbox card", () => hit("sandbox:keep_denied"));
    await click("composer:stop");
    await waitIdle(sandboxSession, "stopped on the sandbox card");
    await sandboxRow("denied after a stop", "The sandbox blocked this write.");
    const failedFixture = JSON.parse((await readFile(new URL("../web/fixtures/sandbox-protocol.json", import.meta.url), "utf8"))
      .replaceAll("sandbox-3", sandboxSession.session)).failed;
    // The page draws after its own loads only, so this load asks for the frame.
    await evaluate(`vfObserved.client.load_snapshot_json(${JSON.stringify(JSON.stringify(failedFixture))});
      window.dispatchEvent(new Event("resize"))`);
    const failedCall = failedFixture.nodes.find(n => n.kind === "tool_call").id;
    await until("sandbox failure drawn", async () => (await hits()).some(h => h.id === `step:sandbox:${failedCall}`));
    await waitIdleFrames("sandbox failure");
    await sandboxRow("failed", "The command may have run.");

    // The navigator reads a real causal tree, including the detached path left by rewind.
    const treeWorkspace = join(tmp, "tree-workspace");
    await mkdir(treeWorkspace);
    const treeSession = await api("/v1/sessions", { cwd: treeWorkspace });
    const treeBranch = `/v1/sessions/${treeSession.session}/branches/${treeSession.branch}`;
    await open(treeSession);
    for (const prompt of ["Review the release checklist", "TREE_ORIGINAL Check the deployment notes", "Verify the closing note"]) {
      await sendPrompt(prompt);
      await waitIdle(treeSession, prompt);
    }
    const original = await api(treeBranch);
    const [, second, last] = original.nodes.filter(n => n.kind === "user");
    const treeSearch = () => evaluate('document.activeElement?.getAttribute("aria-label") === "Search session tree"');
    const openWithSlash = async () => {
      await until("composer available for /tree", () => evaluate(`vfObserved.frame && !vfObserved.frame.composer_disabled &&
        document.getElementById("vf-composer").getAttribute("aria-hidden") !== "true"`));
      await evaluate('document.getElementById("vf-composer").focus()');
      await cdp.send("Input.insertText", { text: "/tree" });
      await until("/tree completion", () => hit("composer:run_slash", "/tree"));
      await key("Enter", "Enter", 13);
      await until("tree search focused", treeSearch);
    };
    await openWithSlash();
    await until("last prompt in the tree", () => hit("nav:row", String(last.id)));
    await key("Escape", "Escape", 27);
    await until("tree closed", async () => !(await hit("nav:panel")));
    await withPinnedClock(async advance => {
      await key("Escape", "Escape", 27);
      assert(!(await hit("nav:panel")), "one Escape only leaves the composer");
      await advance(ESCAPE_TWICE_MS + 1);
      await key("Escape", "Escape", 27);
      assert(!(await hit("nav:panel")), "a second Escape after the window does not open the tree");
      await advance(ESCAPE_TWICE_MS);
      await key("Escape", "Escape", 27);
    });
    await until("double Escape selects the last prompt", async () => await treeSearch() && await hasText("Leaves 1 turn"));
    await key("ArrowUp", "ArrowUp", 38);
    await until("rewind preview includes two turns and a file", async () =>
      await hasText("Leaves 2 turns") && await hit("nav:restore"));
    await click("nav:restore");
    await key("Enter", "Enter", 13);
    await until("rewind prefills the original prompt", () => evaluate(
      `document.getElementById("vf-composer").value === ${JSON.stringify(second.body)}`));
    const rewoundTree = await api(treeBranch);
    assert.deepEqual(rewoundTree.nodes.filter(n => n.kind === "user").map(n => n.id), [original.nodes.find(n => n.kind === "user").id]);
    await evaluate('document.getElementById("vf-composer").select()');
    await sendPrompt("TREE_ALT Check the deployment notes with the new checklist");
    const alternate = await waitIdle(treeSession, "alternate branch settled");
    const alternatePrompt = alternate.nodes.filter(n => n.kind === "user").at(-1);
    await sendPrompt("Record the rollout risks");
    const alternateTail = (await waitIdle(treeSession, "expanded side line settled")).nodes.filter(n => n.kind === "user").at(-1);
    await until("tree event adds the newest sibling", () => hasText("2/2"));
    await open(treeSession);
    await until("snapshot keeps sibling navigation after reload", () => hit("branch:prev_sibling", String(alternatePrompt.id)));
    assert.equal(await readFile(join(treeWorkspace, "tree-proof.txt"), "utf8"), "alternate\n");
    await click("branch:prev_sibling", String(alternatePrompt.id));
    await until("stream switches to the original line", async () =>
      (await api(treeBranch)).head === original.head && await hit("branch:next_sibling", String(second.id)));
    assert.equal(await readFile(join(treeWorkspace, "tree-proof.txt"), "utf8"), "alternate\n");
    assert(await hasText("1/2"));
    await shot("tree-stream-siblings");

    await click("nav:fork", String(second.id));
    await until("sibling count opens navigator at its prompt", async () => await treeSearch() && await hit("nav:commit"));
    await cdp.send("Input.insertText", { text: "new checklist" });
    await until("search finds the alternate prompt", async () =>
      await hit("nav:row", String(alternatePrompt.id)) && !(await hit("nav:row", String(second.id))));
    await key("l", "KeyL", 76, mod);
    await until("bookmark input focused", () => evaluate('document.activeElement?.getAttribute("aria-label") === "Bookmark label"'));
    await cdp.send("Input.insertText", { text: "发布确认" });
    await key("Enter", "Enter", 13);
    await until("bookmark is stored and redrawn", () => hasText("发布确认"));
    await key("Escape", "Escape", 27);
    await click("nav:filter", "2");
    await until("Labeled contains only the bookmarked row", async () =>
      (await hits()).filter(h => h.action === "nav:row").map(h => h.payload).join() === String(alternatePrompt.id));
    await clickAt(700, 700);
    await until("outside press closes the tree", async () => !(await hit("nav:panel")));
    await click("topbar:details");
    assert(!(await hit("inspector:tab", "trail")));
    check(true, "solo tree opens from slash, double Escape and sibling count; rewind, live siblings, reload, file isolation and labels pass");

    const moveTreeHead = async (target_node_id, placement) => api(
      `/v1/sessions/${treeSession.session}/tree/navigate?branch=${treeSession.branch}`, {
        target_node_id, placement, mode: "rewind_in_place", expected_rev: (await api(treeBranch)).rev,
      });
    await moveTreeHead(last.id, "before");
    await open(treeSession);
    await sendPrompt("Verify the backup checklist");
    const secondSide = (await waitIdle(treeSession, "second fork settled")).nodes.filter(n => n.kind === "user").at(-1);
    await moveTreeHead(original.head, "after");
    await open(treeSession);
    const showBothForks = async () => {
      await click("nav:fork", String(second.id));
      await click("nav:toggle", String(alternatePrompt.id));
      await click("nav:row", String(second.id));
      await until("both forks and the conflict preview", async () =>
        await hit("nav:row", String(secondSide.id)) && await hit("nav:row", String(alternateTail.id)) &&
        await hasText("1 file changed since") && await hasText("Leaves 2 turns") && await hasText("发布确认"));
    };
    await showBothForks();
    const users = [alternatePrompt.id, alternateTail.id, second.id, secondSide.id, last.id].map(String);
    const treeOrder = (await hits()).filter(h => h.action === "nav:row" && users.includes(h.payload)).map(h => h.payload);
    assert.deepEqual(treeOrder, users);
    check(true, "both forks place their side lines directly below the corresponding parent turn");

    if (values.shots) {
      for (const [theme, width, height, name] of [
        ["light", 1440, 900, "tree-two-forks-light"],
        ["dark", 390, 844, "tree-two-forks-narrow-dark"],
      ]) {
        await cdp.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 2, mobile: false });
        await navigate(`/?${new URLSearchParams({ session: treeSession.session, branch: treeSession.branch, theme })}`);
        await showBothForks();
        await move(width - 16, height / 2);
        await shot(name);
      }
      await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
    }

    await open(treeSession);
    await openWithSlash();
    await until("current tip is visible", () => hit("nav:row", String(original.head)));
    await key("Enter", "Enter", 13, mod);
    await until("Mod+Enter opens a new named branch", async () =>
      await evaluate(`new URLSearchParams(location.search).get("branch") !== ${JSON.stringify(treeSession.branch)}`) &&
      !(await hit("nav:panel")));
    assert.equal((await api(treeBranch)).head, original.head);

    await open(toolSession);
    // Every other popover closes on a click outside.
    for (const [opener, probe] of [["composer:model_menu", "composer:select_model"], ["composer:perm_menu", "composer:set_permission"],
      ["composer:usage_menu", "composer:set_handoff"]]) {
      await click(opener);
      const opened = Boolean(await hit(probe));
      await clickAt(700, 300);
      await until(`${opener} closed`, async () => !(await hit(probe)), 3000).catch(() => null);
      check(opened && !(await hit(probe)), `${opener} closes on a click outside`);
    }

    // Right drawer tabs.
    await click("topbar:details");
    for (const tab of ["details", "changes"]) {
      await click("inspector:tab", tab);
      const visible = await until(`drawer tab ${tab}`, async () => {
        const t = (await texts()).join(" | ");
        return tab === "details" ? t.includes("Workspace")
          : t.includes("No modified files") || (await hits()).some(h => h.action === "diff:revert_file");
      }, 3000).catch(() => null);
      check(visible, `drawer tab ${tab} shows its content`);
      await shot(`drawer-${tab}`);
    }
    await click("inspector:close");
    await until("drawer closed", async () => !(await hit("inspector:close")), 3000).catch(() => null);

    // The permission mode switches during the session, survives a reload and governs the next call.
    await click("composer:perm_menu");
    await shot("permission-menu-open");
    await click("composer:set_permission", "ask");
    await until("ask saved", async () => (await api(`/v1/sessions/${toolSession.session}/branches/${toolSession.branch}`)).permissions?.mode === "ask", 5000);
    check((await texts()).includes("Ask") && !(await hit("topbar:danger_badge")), "the deck shows Ask and the Full access badge goes away");
    await navigate(`/?${new URLSearchParams({ session: toolSession.session, branch: toolSession.branch })}`);
    await until("reloaded deck", () => hit("composer:perm_menu"), 8000);
    await until("Ask shown", () => hasText("Ask"), 3000).catch(() => null);
    check((await texts()).includes("Ask"), "Ask survives a reload");
    await click("topbar:details");
    await until("details Ask", () => hasText("Details"), 3000).catch(() => null);
    const detailText = (await texts()).join(" | ");
    check(/Approval \| Ask|Ask/.test(detailText), "the details drawer shows Ask");
    await click("inspector:close");
    await until("details closed", async () => !(await hit("inspector:close")), 3000).catch(() => null);
    await shot("permission-ask-after-reload");
    await sendPrompt("TOOLS ask before bash");
    const asked = await until("approval requested", async () =>
      (await api(`/v1/sessions/${toolSession.session}/branches/${toolSession.branch}`)).approvals?.length > 0, 15_000).catch(() => false);
    check(Boolean(asked), "in Ask the harness holds the next bash call for a person");
    await until("approval card", () => hit("approval:allow_once"), 5_000).catch(() => null);
    check(Boolean(await hit("approval:allow_once")), "in Ask the next bash call waits for approval");
    check(Boolean(await hit("approval:split_menu")), "rememberable bash approval renders split dropdown");
    const approvalBox = await hit("approval:allow_once");
    check(approvalBox && approvalBox.rect.y + approvalBox.rect.h <= 900, "the approval card stays on screen outside any fold");
    check(await hasText("TEXT_ONE"), "the remark before the held call stays readable above the approval card");
    await shot("permission-ask-approval");
    // A short stage puts the held card below the view once the stream scrolls to its top. The bar
    // then points at the card, keeps `Stop` and jumps back to it.
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 480, deviceScaleFactor: 2, mobile: false });
    await until("short stage", () => evaluate("innerHeight === 480"), 3000);
    await waitFrames(2);
    await move(700, 160);
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: 700, y: 160, deltaX: 0, deltaY: -10000 });
    const jumpBar = await until("approval pulse bar", () => hit("pulse:jump_approval"), 5000).catch(() => null);
    check(Boolean(jumpBar), "a held approval card scrolled out of view turns the Pulse Bar into a jump bar");
    const onStage = rect => rect.y >= 0 && rect.y + rect.h <= 480;
    const inBand = (r, band) => Math.abs(r.rect.y + r.rect.h / 2 - (band.rect.y + band.rect.h / 2)) < band.rect.h;
    const hidden = await hits();
    check(!hidden.some(h => h.action === "approval:allow_once" && !inBand(h, jumpBar ?? { rect: { y: -1e9, h: 1 } }) && onStage(h.rect)),
      "the held approval card itself is out of view");
    const barTexts = jumpBar ? (await textBoxes()).filter(b => Math.abs(b.y + 10 - (jumpBar.rect.y + jumpBar.rect.h / 2)) < jumpBar.rect.h).map(b => b.text) : [];
    check(barTexts.includes("Awaiting approval") && barTexts.includes("ls"),
      `the bar names the wait and previews the held command (${JSON.stringify(barTexts)})`);
    check(hidden.some(h => h.action === "approval:allow_once" && jumpBar && inBand(h, jumpBar)),
      "a short bash command that fits shows Allow once in the bar");
    check(hidden.some(h => h.action === "composer:stop") && !hidden.some(h => h.action.startsWith("composer:send")),
      "an approval out of view keeps Stop in the deck");
    await shot("permission-ask-approval-out-of-view");
    await click("pulse:jump_approval");
    const back = await until("approval card back in view", async () => {
      const now = await hits();
      return !now.some(h => h.action === "pulse:jump_approval") &&
        now.find(h => h.action === "approval:allow_once" && onStage(h.rect)) || null;
    }, 5000).catch(() => null);
    check(Boolean(back), "Jump scrolls the stream back to the held approval card and the bar closes");
    await shot("permission-ask-approval-jumped");
    await click("approval:allow_once");
    log(`  allowed at ${performance.now().toFixed(0)} ms`);
    await waitIdle(toolSession, "approved turn done");
    log(`  approved turn done at ${performance.now().toFixed(0)} ms`);
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
    await click("composer:perm_menu");
    await click("composer:set_permission", "full-access");
    await until("full access saved", async () => (await api(`/v1/sessions/${toolSession.session}/branches/${toolSession.branch}`)).permissions?.mode === "full-access", 5000);
    await until("Full access shown", () => hasText("Full access"), 3000).catch(() => null);
    check((await texts()).includes("Full access"), "switching back shows Full access");
    await shot("permission-full-access");

    // ⌘K and Rename: the DOM input draws the text, the canvas draws none under it.
    await move(900, 500);
    await click("topbar:cmdk");
    await until("palette open", () => hit("palette:close"), 3000);
    await shot("cmdk-open");
    check(!(await texts()).some(t => t.startsWith("Search")), "the open palette draws no canvas placeholder");
    await cdp.send("Input.insertText", { text: "TOOLS" });
    await waitFrames(2);
    const escChip = await hit("palette:close");
    const panel = await hit("palette:panel");
    // Only the query itself counts: the stream behind the scrim may have any text at that height.
    const inInput = (await textBoxes()).filter(b => escChip && panel && b.text.includes("TOOLS") && b.x > panel.rect.x && b.x < escChip.rect.x &&
      Math.abs(b.y + 10 - (escChip.rect.y + escChip.rect.h / 2)) < 14);
    check(inInput.length === 0, `the typed query is drawn once, by the input (${JSON.stringify(inInput.map(b => b.text))})`);
    await shot("cmdk-typed");
    await key("Escape", "Escape", 27);
    await until("palette closed", async () => !(await hit("palette:close")), 3000).catch(() => null);
    // `@` mention popup opens on `@` at token boundary and closes on Escape.
    const deck = await hit("composer:input");
    if (deck) {
      await click("composer:input");
      await cdp.send("Input.insertText", { text: "@" });
      await until("at mention popup", () => hit("mention:select"), 3000).catch(() => null);
      check(Boolean(await hit("mention:select")), "typing @ opens the unified mention popup");
      await key("Escape", "Escape", 27);
      await until("mention closed", async () => !(await hit("mention:select")), 3000).catch(() => null);
    }
    await move(5, 5);
    await waitFrames(2);
    const toolRow = await hit("sessions:open", toolSession.session);
    if (toolRow) {
      const menuRow = await openRowMenu(toolSession.session);
      await click("sessions:rename", toolSession.session);
      await until("rename field", () => evaluate("Boolean(document.querySelector('.vf-title-field'))"), 3000);
      await cdp.send("Input.insertText", { text: " renamed" });
      await waitFrames(2);
      const rowBox = menuRow.rect;
      const under = (await textBoxes()).filter(b => b.y >= rowBox.y - 2 && b.y <= rowBox.y + rowBox.h && b.x < rowBox.x + rowBox.w);
      check(under.length === 0, `no canvas text under the rename field (${JSON.stringify(under.map(b => b.text))})`);
      await shot("rename-active");
      await key("Escape", "Escape", 27);
    } else {
      check(false, "the tool session row is in the rail");
    }
    // A pasted image shows in the tray at once, uploads, goes out with the prompt, comes back as a
    // thumbnail in the stream and opens in the viewer at its own size.
    const imageSession = await api("/v1/sessions", { cwd: workspace });
    await open(imageSession);
    await until("interactive composer for the image", async () => {
      const state = await evaluate(`JSON.stringify({ ready: Boolean(vfObserved.frame && !vfObserved.frame.composer_disabled), search: location.search })`);
      return JSON.parse(state).ready;
    }, 15_000).catch(async error => {
      log(`NOTE image session: ${await evaluate("JSON.stringify({ frame: Boolean(vfObserved.frame), disabled: vfObserved.frame?.composer_disabled, search: location.search, ready: document.readyState })")}`);
      throw error;
    });
    await evaluate(`(async () => {
      const c = document.createElement("canvas");
      c.width = 640; c.height = 400;
      const g = c.getContext("2d");
      const grad = g.createLinearGradient(0, 0, 640, 400);
      grad.addColorStop(0, "#2463EB"); grad.addColorStop(1, "#E3B341");
      g.fillStyle = grad; g.fillRect(0, 0, 640, 400);
      g.fillStyle = "#fff"; g.fillRect(40, 40, 120, 80);
      const blob = await new Promise(r => c.toBlob(r, "image/png"));
      const dt = new DataTransfer();
      dt.items.add(new File([blob], "fixture-shot.png", { type: "image/png" }));
      const area = document.getElementById("vf-composer");
      area.focus();
      area.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
      return true;
    })()`);
    // The tray grows over 160 ms. Its thumbnail is read once it stands at full height.
    const trayThumb = await until("tray thumbnail", async () => {
      const t = await hit("viewer:open_draft");
      return t?.rect.h === 48 ? t : null;
    }, 5000).catch(() => null);
    check(trayThumb?.rect.w === 48 && trayThumb?.rect.h === 48, `the pasted image shows as a 48 px tray thumbnail (${JSON.stringify(trayThumb?.rect)})`);
    const tip = await evaluate(`vfObserved.frame?.scene.tooltips?.[${JSON.stringify(trayThumb?.id ?? "")}]?.label ?? ""`);
    check(tip.startsWith("fixture-shot.png  640×400  "), `the thumbnail's tooltip names the file and size (${tip})`);
    await until("upload done", () => hit("composer:send"), 10_000);
    await shot("image-tray");
    await sendPrompt("Fixture image prompt");
    await waitIdle(imageSession, "image turn done");
    const imageSnap = await api(`/v1/sessions/${imageSession.session}/branches/${imageSession.branch}`);
    const sentBlob = imageSnap.nodes.find(n => n.kind === "user")?.blobs?.[0];
    check(sentBlob?.mime === "image/png" && JSON.stringify(sentBlob?.image_size) === "[640,400]", "the prompt carries the image with its size");
    check(JSON.stringify(state.requests.at(-1)?.messages ?? "").includes("image_url"), "the model request carries the image");
    await open(imageSession);
    const streamThumb = await until("stream thumbnail", () => hit("viewer:open"), 8000).catch(() => null);
    check(streamThumb?.rect.h === 64 && streamThumb?.rect.w > 48 && streamThumb?.rect.w <= 112,
      `the prompt shows a 64 px thumbnail instead of a file chip (${JSON.stringify(streamThumb?.rect)})`);
    await shot("image-stream");
    await click("viewer:open");
    await until("viewer open", () => hit("viewer:close"), 3000);
    let viewerImage = await until("viewer image sized", async () => {
      const v = await hit("viewer:image");
      return v && v.rect.w === 640 && v.rect.h === 400 ? v : null;
    }, 3000).catch(() => hit("viewer:image"));
    check(viewerImage?.rect.w === 640 && viewerImage?.rect.h === 400, `the viewer fits a small image at its own size (${JSON.stringify(viewerImage?.rect)})`);
    const captionBoxes = await textBoxes();
    const dimensions = captionBoxes.find(box => box.text === "640×400");
    const bytes = dimensions && captionBoxes.find(box => box.y === dimensions.y && box.x > dimensions.x &&
      /^\d+(?:\.\d+)? KB$/.test(box.text));
    check(Boolean(dimensions && bytes), `the viewer shows the image's size and bytes (${dimensions?.text}, ${bytes?.text})`);
    await shot("image-viewer");
    await key("Escape", "Escape", 27);
    await until(
      "viewer closed",
      async () => !(await hit("viewer:close")) && !(await hit("viewer:image")) && !(await hit("viewer:closing")),
      3000,
    ).catch(() => null);
    check(
      !(await hit("viewer:close")) && !(await hit("viewer:image")) && !(await hit("viewer:closing")),
      "Escape closes the viewer",
    );

    // A handoff preset reaches the kernel and survives a reload.
    await click("composer:usage_menu");
    // The cache probe answer adds the `Cached` line and grows the popover upward, so the presets
    // hold still only after it lands.
    await until("cache line in the context popover", () => hasText("Cached"));
    await click("composer:set_handoff", "40");
    const saved = await until("preset saved", async () =>
      (await api(`/v1/sessions/${imageSession.session}/branches/${imageSession.branch}`)).context?.ratio === 40, 5000).catch(() => false);
    check(Boolean(saved), "the 40% preset is stored on the branch");
    await open(imageSession);
    await click("composer:usage_menu");
    await until("context popover with immediate handoff", async () => {
      const shown = await texts();
      return (await hit("composer:handoff_now")) && shown.includes("Context") && shown.includes("Cached");
    });
    const speedTexts = await texts();
    for (const label of ["Speed", "Session", "Last turn", "Prefill", "Decode", "Tokens", "3.3k tok/s", "70.0 tok/s", "3.3k / 70"]) {
      assert(speedTexts.includes(label), `The context popover must show ${label}: ${JSON.stringify(speedTexts)}`);
    }
    log("PASS the context popover shows session and last turn speed");
    await shot("context-popover-after-reload");
    try {
      await click("composer:handoff_now");
      await until("handoff in progress with the popover closed", async () =>
        !(await hit("composer:handoff_now")) && (await texts()).includes("Writing handoff"));
    } finally {
      state.handoffGate.resolve();
    }
    const summary = await until("committed handoff checkpoint", async () => {
      const snap = await api(`/v1/sessions/${imageSession.session}/branches/${imageSession.branch}`);
      return snap.nodes.find(node => node.kind === "compaction");
    });
    assert.equal(summary.meta.before, 3370);
    assert(summary.meta.after > 0);
    await until("handoff summary and token counts", async () => {
      const labels = await texts();
      return labels.includes("Summary") && labels.includes(`3.4k → ${summary.meta.after}`) && !labels.includes("Writing handoff");
    });
    log("PASS immediate handoff closes the popover and shows the committed summary");

    // The model menu shows the server's residency and wired memory.
    await click("composer:model_menu");
    await until("model residency", () => hasText("21.4 GB"), 3000).catch(() => null);
    const menuTexts = await texts();
    check(menuTexts.includes("21.4 GB") && menuTexts.includes("21.4 / 192 GB"), `the model menu shows resident memory and the limit (${menuTexts.filter(t => t.includes("GB")).join(", ")})`);
    await shot("model-menu-live");
    await clickAt(700, 300);

    // Source workspaces, unread arrivals, lazy archive, and all three restore paths.
    const appWeb = join(tmp, "app", "web");
    const libWeb = join(tmp, "lib", "web");
    await mkdir(appWeb, { recursive: true });
    await mkdir(libWeb, { recursive: true });
    await execFile("git", ["init", "-q", appWeb]);
    await execFile("git", ["-C", appWeb, "-c", "user.name=Fixture", "-c", "user.email=lin@example.com",
      "commit", "-q", "--allow-empty", "-m", "Create test repository"]);
    const appSession = await api("/v1/sessions", { cwd: appWeb });
    const libSession = await api("/v1/sessions", { cwd: libWeb });
    const isolated = await api("/v1/sessions", { cwd: appWeb, worktree: true });
    const railList = () => api("/v1/sessions?limit=100");
    const listed = async addr => (await railList()).sessions.find(row => row.uid === addr.session);
    const rename = async (addr, title) => api(`/v1/sessions/${addr.session}`,
      { title, expected_meta_rev: (await listed(addr)).meta_rev }, "PATCH");
    await rename(appSession, "Session grouping");
    await rename(libSession, "Library notes");
    await rename(isolated, "Isolated web changes");

    const group = path => hit("sessions:toggle_group", path);
    const row = addr => hit("sessions:open", addr.session);
    const rowMark = async (addr, size) => {
      const r = await row(addr);
      if (!r) return false;
      return evaluate(`vfObserved.frame.scene.commands.some(c =>
        c.op === "fill_rect" && c.rect.w === ${size} && c.rect.h === ${size} &&
        c.rect.x > ${r.rect.x + r.rect.w / 2} && c.rect.x < ${r.rect.x + r.rect.w} &&
        c.rect.y >= ${r.rect.y} && c.rect.y < ${r.rect.y + r.rect.h})`);
    };

    await open(appSession);
    await until("source groups and worktree", async () => (await group(appWeb)) && (await group(libWeb)) && (await row(isolated)));
    const sourcePositions = async () => [(await group(appWeb)).rect.y, (await group(libWeb)).rect.y];
    const beforeSelection = await sourcePositions();
    check(beforeSelection[0] < beforeSelection[1], "workspace groups sort by their displayed names");
    check(await hasText("app/web") && await hasText("lib/web"), "same-named workspace labels include their parent");
    const sourceHeader = await group(appWeb);
    await move(sourceHeader.rect.x + 24, sourceHeader.rect.y + sourceHeader.rect.h / 2);
    // The rail shortens a home directory to "~", so the label depends on where the temporary directory is.
    const appWebLabel = appWeb.replace(/^\/(?:home|Users)\/[^/]+(?=\/)/, "~");
    await until("workspace tooltip shows the path", () => evaluate(`(() => {
      const scene = vfObserved.frame?.scene;
      const path = ${JSON.stringify(appWebLabel)};
      return scene?.tooltips?.[${JSON.stringify(sourceHeader.id)}]?.label === path &&
        scene.overlay.some(c => c.op === "text" && (c.text === path ||
          (c.text.endsWith("…") && c.text.length >= 20 && path.startsWith(c.text.slice(0, -1)))));
    })()`));
    await shot("rail-workspace-tooltip");
    const isolatedBefore = await listed(isolated);
    check(isolatedBefore.source_workspace === appWeb && isolatedBefore.workspace !== appWeb &&
      !(await group(isolatedBefore.workspace)), "the isolated row uses the source group, not its own worktree");
    await click("sessions:toggle_group", appWeb);
    await until("the whole source workspace collapses", async () => !(await row(isolated)) && !(await row(appSession)));
    await open(appSession);
    await until("restored groups", () => group(appWeb));
    check(!(await row(isolated)) && !(await row(appSession)), "a reload preserves the source group's collapsed state");
    await click("sessions:toggle_group", appWeb);
    await until("source workspace expands", () => row(isolated));

    const libBefore = await listed(libSession);
    await api("/v1/commands", {
      type: "prompt", addr: libSession, op: "unread-rail-fixture", expected_head: null,
      content: [{ type: "text", text: "Update the library notes" }],
    });
    await waitIdle(libSession, "background library turn done");
    check((await listed(libSession)).updated_ms > libBefore.updated_ms, "the background turn advanced the library session");
    await sendPrompt("Refresh the grouping session");
    await waitIdle(appSession, "foreground turn done");
    await move(700, 400);
    await until("unread dot for the updated library row", () => rowMark(libSession, 6));
    await click("sessions:open", libSession.session);
    await until("library session opened", async () => (await evaluate("location.search")).includes(libSession.session));
    await move(700, 400);
    await until("opening the library session clears its unread dot", async () => await row(libSession) && !(await rowMark(libSession, 6)));
    const afterSelection = await sourcePositions();
    check(afterSelection[0] < afterSelection[1], "selecting the later workspace leaves the workspace order unchanged");

    const archiveHeader = () => hit("sessions:toggle_archived");
    const archiveReads = () => evaluate(`performance.getEntriesByType("resource").filter(
      e => new URL(e.name).search === "?archived=true&limit=50").length`);
    const archiveFromRow = async addr => {
      await openRowMenu(addr.session);
      await click("sessions:archive", addr.session);
      await until("Archived Undo toast and collapsed group", async () => (await archiveHeader()) && (await hit("toast:action")));
      check(await archiveReads() === 0 && !(await row(addr)), "archiving exposes a collapsed group without fetching it");
    };
    check(!(await archiveHeader()), "the rail has no archive header when the archive is empty");
    await archiveFromRow(appSession);
    await shot("rail-archive-undo");
    await click("toast:action");
    await until("Undo restored the session", async () => await row(appSession) && !(await archiveHeader()));
    check((await listed(appSession)).meta_rev > 1, "Undo restored the session through its current revision");

    await archiveFromRow(isolated);
    await click("sessions:toggle_archived");
    await until("archived worktree row loaded", () => row(isolated));
    check(await archiveReads() === 1, "the first expansion reads the archive once");
    await openRowMenu(isolated.session);
    const archiveMenu = (await hits()).filter(h => h.payload === isolated.session && [
      "sessions:unarchive", "sessions:copy_md", "sessions:export_md", "sessions:rename", "sessions:archive",
    ].includes(h.action)).map(h => h.action);
    assert.deepEqual(archiveMenu, ["sessions:unarchive", "sessions:copy_md", "sessions:export_md"]);
    await shot("rail-archive-menu");
    await click("sessions:unarchive", isolated.session);
    await until("menu restored the session and hid the archive", async () => await listed(isolated) && !(await archiveHeader()));
    check((await listed(isolated)).workspace === appWeb && !(await listed(isolated)).isolation, "the restored session has no stale worktree");

    await open(libSession);
    await until("restored isolated session is in the rail", () => row(isolated));
    await archiveFromRow(isolated);
    await evaluate(`(() => {
      const fetchList = window.fetch;
      const hold = new Promise(resolve => { window.releaseArchivedList = resolve; });
      window.fetch = async (input, options) => {
        if (new URL(input, location.href).searchParams.get("archived") !== "true") {
          return fetchList(input, options);
        }
        window.fetch = fetchList;
        const reply = await fetchList(input, options);
        window.heldArchivedList = true;
        await hold;
        return reply;
      };
    })()`);
    await click("sessions:toggle_archived");
    await until("archive response held", () => evaluate("window.heldArchivedList"));
    await click("sessions:open", appSession.session);
    await until("switched sessions during the archive read", async () =>
      (await evaluate("location.search")).includes(appSession.session));
    await evaluate("window.releaseArchivedList()");
    await until("archive read restarts and leaves the group expanded", async () =>
      (await archiveReads()) === 2 && (await row(isolated)));
    await click("sessions:open", isolated.session);
    await until("archived Topbar icon", () => hit("topbar:crumb", "archived"));
    await open(isolated);
    await until("archived Topbar icon and title on direct open", async () =>
      (await hit("topbar:crumb", "archived")) && (await hasText("Isolated web changes")));
    await until("collapsed archive after direct open", () => archiveHeader());
    check(await archiveReads() === 0 && !(await row(isolated)), "reloading an archived session keeps its badge and collapses the archive");
    await shot("rail-archive-session");
    const worktreeReads = () => evaluate(`performance.getEntriesByType("resource").filter(
      e => new URL(e.name).pathname.endsWith("/worktree")).length`);
    await until("initial worktree metadata read", async () => (await worktreeReads()) > 0);
    const initialReads = await worktreeReads();
    await sendPrompt("Continue the archived session");
    await waitIdle(isolated, "archived continuation done");
    await until("auto-restored row visible", async () => await row(isolated) && !(await hit("topbar:crumb", "archived")) && !(await archiveHeader()));
    await until("worktree metadata refreshed after restoration", async () => (await worktreeReads()) > initialReads);
    check((await listed(isolated)).workspace === appWeb, "sending restores the session in its source workspace");
    await move(700, 400);
    await waitFrames(2);
    await shot("rail-archive-restored");

    // The real job tools wait at named pipes so the browser sees each transition before it continues.
    const processWorkspace = join(tmp, "process-workspace");
    await mkdir(processWorkspace);
    const gates = ["fail-output", "fail-follow", "fail-exit", "worker-ready", "worker-hold", "frontend"];
    await execFile("mkfifo", gates.map(name => join(processWorkspace, `${name}.fifo`)));
    const release = name => until(`${name} reader`, async () => {
      let file;
      try {
        file = await openFile(join(processWorkspace, `${name}.fifo`), fsConstants.O_WRONLY | fsConstants.O_NONBLOCK);
        await file.writeFile("continue\n");
        return true;
      } catch (err) {
        if (err?.code === "ENXIO") return false;
        throw err;
      } finally {
        await file?.close();
      }
    });
    const processSession = await api("/v1/sessions", { cwd: processWorkspace });
    const processPath = `/v1/sessions/${processSession.session}/branches/${processSession.branch}`;
    const running = async () => (await api(processPath)).jobs.filter(job => job.status.state === "running");
    await open(processSession);
    await sendPrompt("Prepare the process workspace");
    await waitIdle(processSession, "process workspace ready");
    await sendPrompt("START_PROCESSES");
    await until("foreground bash shows its live output", () => hasText("FOREGROUND_LIVE"));
    await shot("process-foreground-output");
    await release("frontend");
    await until("job wait is on the Pulse Bar", () => hasText("Waiting"));
    await shot("process-waiting");
    await release("worker-ready");
    const procStart = await waitIdle(processSession, "start processes complete");
    const [failingJob, worker] = procStart.jobs;
    assert(failingJob && worker, "the model started two background jobs");
    await until("process chip", () => hit("proc:toggle"));
    await click("proc:toggle");
    await until("process popover lists both jobs", () => hit("proc:stop_all"));
    assert(await evaluate("vfObserved.frame.composer_disabled"));
    await key("Backspace", "Backspace", 8);
    assert.equal((await running()).length, 2, "opening the popover does not select or stop a process");
    await move(...center(await hit("proc:locate", failingJob.job_id)));
    await until("hover swaps the elapsed time for a stop button", async () =>
      (await hit("proc:stop", failingJob.job_id))?.rect.y < 150);
    await shot("process-popover-hover");
    await key("ArrowDown", "ArrowDown", 40);
    await key("Enter", "Enter", 13);
    await until("keyboard jumps to the command", async () => !(await hit("proc:stop_all"))
      && (await hit("proc:toggle_output", String(failingJob.call_node_id))));
    await release("fail-output");
    await until("the running background card receives a fresh line", async () => (await texts()).some(text => text.startsWith("实时输出 ")));
    await shot("process-running");
    await click("proc:toggle_output", String(failingJob.call_node_id));
    const output = await until("expanded output settles", async () => {
      const region = await hit("proc:output", String(failingJob.call_node_id));
      return region?.rect.h >= 410 ? region : null;
    });
    await shot("process-expanded");
    const [ox, oy] = center(output);
    await move(ox, oy);
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: ox, y: oy, deltaX: 0, deltaY: -1000 });
    await until("scrolling up shows older output", () => hasText("build line 01")).catch(async error => {
      await shot("process-scroll-failure");
      throw new Error(`${error.message}, rendered lines: ${(await texts()).filter(text => /^build line/.test(text)).join(", ")}`);
    });
    await shot("process-output-scrolled");
    await release("fail-follow");
    await until("another output chunk arrived while scrolled up", () =>
      evaluate('vfObserved.lastOutput.includes("FOLLOW_RESUMED")'));
    await waitFrames();
    assert(await hasText("build line 01"));
    assert(!(await texts()).includes("FOLLOW_RESUMED"));
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: ox, y: oy, deltaX: 0, deltaY: 1000 });
    await until("returning to the bottom resumes the live tail", async () => (await texts()).includes("FOLLOW_RESUMED"));
    await release("fail-exit");
    await waitJobWake(processSession, failingJob.job_id, "exit wake completed");
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: 400, y: 500, deltaX: 0, deltaY: 10000 });
    const wake = await until("exit wake is clickable", () => hit("proc:wake", String(failingJob.call_node_id)));
    await shot("process-wake");
    assert(wake.rect.h <= 28, "wake row fits within one line");
    await click("proc:wake", String(failingJob.call_node_id));
    await until("exit failure card and final output", async () => (await hasText("exited 1")) && (await hasText("build failed")));
    await shot("process-wake-located");

    await click("proc:toggle");
    await until("popover lists the one remaining worker", () => hit("proc:locate", worker.job_id));
    assert.equal(await hit("proc:stop_all"), null);
    await shot("process-popover-single");
    await move(...center(await hit("proc:locate", worker.job_id)));
    await until("worker Stop button is on the popover", async () =>
      (await hit("proc:stop", worker.job_id))?.rect.y < 150);
    await click("proc:stop", worker.job_id);
    await until("stopped worker disappears from the process list", async () =>
      !(await hit("proc:toggle")) && (await running()).length === 0);
    await shot("process-stopped");

    await sendPrompt("MORE_PROCESSES");
    await waitIdle(processSession, "two more processes are ready");
    await open(processSession);
    await until("short process tails on the desktop", async () => {
      const visible = await texts();
      return visible.includes("another watcher") && visible.includes("watcher ready")
        && (await hits()).filter(h => h.action === "proc:stop").length === 2;
    });
    await shot("process-compact-output");
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
    await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: true });
    for (const theme of ["light", "dark"]) {
      await navigate(`/?${new URLSearchParams({ session: processSession.session, branch: processSession.branch, theme })}`);
      const badge = await until(`390px ${theme} Full access badge`, () => hit("topbar:danger_badge"));
      const process = await until(`390px ${theme} process chip`, () => hit("proc:toggle"));
      assert.equal((await api(processPath)).permissions?.mode, "full-access");
      assert.equal((await running()).length, 2);
      for (const { rect } of [badge, process]) {
        assert(rect.w >= 44 && rect.h >= 44);
        assert(rect.y >= 0 && rect.y + rect.h <= 44);
      }
      assert(process.rect.x + process.rect.w <= badge.rect.x);
      assert((await hit("topbar:crumb")).rect.w >= 390 * 0.4);
      await shot(`process-390-${theme}`);
      const point = { x: process.rect.x + 0.5, y: process.rect.y + 0.5 };
      await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [point] });
      await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      const row = await until(`390px ${theme} list`, () => hit("proc:locate"));
      assert.equal(row.rect.x, 12);
      assert.equal(row.rect.w, 366);
      assert.equal(row.rect.h, 44);
      assert.equal((await hit("proc:stop", row.payload))?.rect.h, 44);
      assert(await hit("proc:stop_all"));
      await shot(`process-390-list-${theme}`);
    }
    log("PASS Full access and the 390px process list are both reachable in light and dark mode");
    await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: false });
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
    await open(processSession);
    await click("proc:toggle");
    await shot("process-popover-all");
    await click("proc:stop_all");
    await until("Stop all stops the remaining jobs", async () =>
      !(await hit("proc:toggle")) && (await running()).length === 0);

    await sendPrompt("MORE_PROCESSES for rewind");
    await waitIdle(processSession, "jobs that block rewind are running");
    await evaluate(`document.getElementById("vf-composer").focus()`);
    await cdp.send("Input.insertText", { text: "/rewind" });
    await until("rewind suggestion", () => hit("composer:run_slash", "/rewind"));
    await click("composer:run_slash", "/rewind");
    await until("preview with a tracked file", () => hit("nav:commit"));
    await click("nav:commit");
    await until("rewind shows the current session process block", () => hit("proc:stop_for_rollback"));
    assert(await hasText("2 background processes are running here."));
    assert.equal(await hit("rollback:apply"), null);
    await shot("process-rewind-blocked");
    await click("proc:stop_for_rollback");
    await until("rewind stop and recheck finishes", async () =>
      !(await hit("proc:stop_for_rollback")) && (await running()).length === 0 && (await hit("rollback:apply")));
    await shot("process-rewind-rechecked");
    if (await hit("rollback:cancel")) await click("rollback:cancel");
    await sendPrompt("SUCCESS_PROCESS");
    const successful = await until("exit zero was recorded", async () => {
      const jobs = (await api(processPath)).jobs;
      return jobs.find(job => job.status.state === "exited" && job.status.exit_code === 0);
    });
    await waitJobWake(processSession, successful.job_id, "successful wake completed");
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: 400, y: 500, deltaX: 0, deltaY: 10000 });
    await until("successful wake to locate", () => hit("proc:wake", String(successful.call_node_id)));
    await click("proc:wake", String(successful.call_node_id));
    await until("successful command card", () => hit("proc:toggle_output", String(successful.call_node_id)));
    await shot("process-exited-zero");

    await click("composer:perm_menu");
    await click("composer:set_permission", "ask");
    await until("process permission is ask", async () => (await api(processPath)).permissions?.mode === "ask");
    await sendPrompt("APPROVE_PROCESS");
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: 400, y: 500, deltaX: 0, deltaY: 10000 });
    await until("background approval card is visible", async () =>
      (await hit("approval:allow_once")) && (await texts()).includes("background"));
    await shot("process-approval");
    await click("approval:allow_once");
    await waitIdle(processSession, "approved process is running");
    await until("rail has current process session", () => row(processSession));
    await openRowMenu(processSession.session);
    await click("sessions:archive", processSession.session);
    await until("archive warns of the process", () => hasText("Archiving stops 1 process."));
    await shot("process-archive");
    await click("worktree:archive_cancel");

    if (values.shots) {
      // The core caps real sessions at four jobs and only generates an exit wake. Use
      // snapshot data to inspect the 12-process layout, a lost job and a match wake.
      const { identifier } = await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
        source: `(() => {
          const original = window.fetch;
          window.fetch = async (input, options) => {
            const response = await original(input, options);
            if (!location.search.includes("process-fixture") ||
                new URL(input, location.href).pathname !== ${JSON.stringify(processPath)} || !response.ok) return response;
            const snapshot = await response.json();
            const first = snapshot.jobs.find(job => job.job_id === ${JSON.stringify(successful.job_id)});
            const live = snapshot.jobs.find(job => job.status.state === "running");
            const fixture = new URLSearchParams(location.search).get("process-fixture");
            if (fixture === "lost") {
              first.status = { state: "lost" };
              const wake = snapshot.nodes.find(node => node.meta?.job_wake?.job_id === first.job_id);
              wake.meta.job_wake.reason = 'matched "ready"';
            } else {
              for (let index = 0; index < 11; index++) snapshot.jobs.push({
                ...live, job_id: "fixture-job-" + index, call_node_id: 50000 + index,
                command: "cargo watch -x 'test -p service-" + (index + 1) + "'",
              });
            }
            return new Response(JSON.stringify(snapshot), { headers: { "content-type": "application/json" } });
          };
        })()`,
      });
      await navigate(`/?${new URLSearchParams({ session: processSession.session, branch: processSession.branch, "process-fixture": "lost" })}`);
      await until("fixture match wake", () => hasText('matched "ready"'));
      await shot("process-fixture-match-wake");
      await click("proc:wake", String(successful.call_node_id));
      await until("fixture lost card", () => hasText("ended"));
      await shot("process-fixture-lost");

      await navigate(`/?${new URLSearchParams({ session: processSession.session, branch: processSession.branch, "process-fixture": "12" })}`);
      await click("proc:toggle");
      await until("fixture process list has twelve rows", async () =>
        (await hits()).filter(h => h.action === "proc:locate").length === 12);
      await shot("process-fixture-twelve");
      await cdp.send("Page.removeScriptToEvaluateOnNewDocument", { identifier });
      await open(processSession);
    }
    await click("proc:toggle");
    const remaining = (await running()).at(0);
    assert(remaining, "the approval started a process");
    await key("ArrowDown", "ArrowDown", 40);
    await key("Backspace", "Backspace", 8);
    await until("archive fixture process stopped", async () => (await running()).length === 0);
    log("PASS live foreground and background tails, wait, wake, single stop, stop all and rewind recheck");

    // Review: findings stream onto their lines, Steer and Dismiss act on them, Stop keeps what
    // came, a changed file drops its findings, and a partial review never reads as a full pass.
    const gitCommit = (dir, message) => execFile("git", ["-C", dir, "-c", "user.name=Fixture",
      "-c", "user.email=lin@example.com", "commit", "-q", "--allow-empty", "-m", message]);
    const reviewWs = join(tmp, "review");
    await mkdir(join(reviewWs, "src"), { recursive: true });
    await execFile("git", ["init", "-q", reviewWs]);
    await writeFile(join(reviewWs, "src", "net.rs"), "fn fetch() {\n    send()\n}\n");
    await execFile("git", ["-C", reviewWs, "add", "."]);
    await gitCommit(reviewWs, "Create review fixture");
    await writeFile(join(reviewWs, "src", "net.rs"),
      "fn fetch() {\n    let mut delay = 200;\n    for _ in 0..5 {\n        send();\n        delay *= 2;\n    }\n}\n");
    const reviewSession = await api("/v1/sessions", { cwd: reviewWs });
    const reviewOf = async addr => (await api(`/v1/sessions/${addr.session}/branches/${addr.branch}/review`)).review;
    const isReview = r => r.messages?.some(m => m.role === "system" && JSON.stringify(m.content ?? "").includes("You review a code change"));
    const openChanges = async () => {
      if (!(await hit("inspector:close"))) await click("topbar:changes");
      await until("Changes drawer", () => hit("inspector:close"));
    };
    let releaseSecond = () => {};
    state.reviewScript = [
      { call: ["report_finding", { severity: "issue", path: "src/net.rs", line: 5,
        body: "REVIEW_CAP The delay doubles without a cap, so the tenth retry waits 102 s. Clamp it." }] },
      { wait: new Promise(done => { releaseSecond = done; }),
        call: ["report_finding", { severity: "suggestion", path: "src/net.rs", line: 2, body: "REVIEW_NAME Name the first delay." }] },
      { text: "Two findings." },
    ];
    await open(reviewSession);
    await openChanges();
    await until("review key", () => hit("review:start"));
    await shot("review-key-ready");
    await click("review:start");
    await until("first finding streams while the review runs", async () =>
      (await hit("review:cancel")) && (await hasText("REVIEW_CAP")), 15_000);
    check(!(await hasText("REVIEW_NAME")), "the second finding waits for its own step");
    const capId = (await reviewOf(reviewSession)).findings.find(f => f.body.startsWith("REVIEW_CAP")).id;
    check(Boolean(await hit("review:toggle", capId)), "the streamed finding has a gutter dot on its line");
    await shot("review-running");
    const stopKey = await hit("review:cancel");
    await move(...center(stopKey));
    await waitFrames(2);
    await shot("review-key-stop-hover");
    await move(700, 400);
    releaseSecond();
    await until("review completed", async () => (await reviewOf(reviewSession)).status === "completed" &&
      (await hit("review:start")) && (await hasText("REVIEW_NAME")), 15_000);
    check(!(await hasText("No findings")), "a review with findings shows no No findings");
    await shot("review-findings");

    const nameId = (await reviewOf(reviewSession)).findings.find(f => f.body.startsWith("REVIEW_NAME")).id;
    const sentBeforeSteer = state.requests.length;
    await move(...center(await hit("review:focus", nameId)));
    await click("review:steer", nameId);
    await until("Steer puts a line reference and the finding in the Deck", () => evaluate(
      `document.getElementById("vf-composer").value.includes("@src/net.rs:L2 REVIEW_NAME Name the first delay.")`));
    await until("steered status stored", async () =>
      (await reviewOf(reviewSession)).findings.find(f => f.id === nameId).status === "steered");
    check(state.requests.length === sentBeforeSteer, "Steer sends nothing");
    await shot("review-steered");

    await move(...center(await hit("review:focus", capId)));
    await click("review:dismiss", capId);
    await until("Dismiss hides the card and offers Undo", async () => (await hit("toast:action")) &&
      !(await hit("review:focus", capId)) &&
      (await reviewOf(reviewSession)).findings.find(f => f.id === capId).status === "dismissed");
    await shot("review-dismiss-undo");
    await click("toast:action");
    await until("Undo opens the finding again", async () => (await hit("review:focus", capId)) &&
      (await reviewOf(reviewSession)).findings.find(f => f.id === capId).status === "open");

    state.reviewScript = [
      { call: ["report_finding", { severity: "issue", path: "src/net.rs", line: 3,
        body: "REVIEW_HOLD The loop retries a send that already failed." }] },
      { wait: new Promise(() => {}), text: "unreached" },
    ];
    await click("review:start");
    await until("the held review shows its finding", async () =>
      (await hit("review:cancel")) && (await hasText("REVIEW_HOLD")), 15_000);
    await click("topbar:changes");
    await until("Topbar spinner while the drawer is closed", async () => !(await hit("inspector:close")));
    await waitFrames(2);
    await shot("review-topbar-spinner");
    await openChanges();
    await click("review:cancel");
    await until("Stop keeps the findings that came", async () =>
      (await reviewOf(reviewSession)).status === "cancelled" && (await hit("review:start")) && (await hasText("REVIEW_HOLD")));

    await writeFile(join(reviewWs, "src", "net.rs"), "fn fetch() {\n    send_with_retry()\n}\n");
    await open(reviewSession);
    await openChanges();
    await until("a changed file drops its findings", async () =>
      (await hit("review:start")) && !(await hasText("REVIEW_HOLD")) && !(await hit("review:toggle")));

    state.reviewScript = [{ text: "NO_FINDINGS" }];
    await evaluate('(() => { const c = document.getElementById("vf-composer"); c.focus(); c.select(); })()');
    await cdp.send("Input.insertText", { text: "/review naming" });
    await until("slash draft synced", () => evaluate(`document.getElementById("vf-composer").value === "/review naming"`));
    await key("Enter", "Enter", 13);
    await until("No findings after a full review", () => hasText("No findings"), 15_000);
    check(state.requests.some(r => isReview(r) && JSON.stringify(r.messages).includes("naming")),
      "/review sends its focus with the review");
    await shot("review-no-findings");

    const bigWs = join(tmp, "review-big");
    await mkdir(bigWs, { recursive: true });
    await execFile("git", ["init", "-q", bigWs]);
    await gitCommit(bigWs, "Create large fixture");
    await writeFile(join(bigWs, "big.txt"),
      Array.from({ length: 6000 }, (_, i) => `line ${i} ${"x".repeat(40)}`).join("\n") + "\n");
    const bigSession = await api("/v1/sessions", { cwd: bigWs });
    state.reviewScript = [{ text: "NO_FINDINGS" }];
    await open(bigSession);
    await openChanges();
    await click("review:start");
    await until("partial review done", async () => (await reviewOf(bigSession))?.status === "completed" &&
      (await hit("review:start")), 15_000);
    check((await reviewOf(bigSession)).diff_truncated === true, "the large diff was cut for the review");
    check(!(await hasText("No findings")), "a partial review shows no No findings");
    // The click left the pointer on the key, and a press hides its tooltip until the pointer moves.
    await move(700, 400);
    await waitFrames(2);
    await move(...center(await hit("review:start")));
    await until("partial tooltip", () => evaluate(
      `vfObserved.frame?.scene.overlay.some(c => c.op === "text" && c.text === "Review covered part of the diff")`));
    await shot("review-partial-tooltip");
    await move(700, 400);

    // Launchpad inline workspace switcher: invalid path error, /v1/fs/dirs completion, and in-place switch.
    const wsSession = await api("/v1/sessions", { cwd: appWeb });
    await open(wsSession);
    await until("launchpad workspace row clickable", () => hit("launchpad:workspace_edit"));
    await click("launchpad:workspace_edit");
    await until("workspace inline input focused", () => evaluate(`(() => {
      const el = document.getElementById("vf-ephemeral-input");
      return Boolean(el && document.activeElement === el && !el.classList.contains("vf-anchor-parked"));
    })()`));
    const missingDir = join(tmp, "does-not-exist-dir");
    await evaluate(`(() => {
      const el = document.getElementById("vf-ephemeral-input");
      el.value = ${JSON.stringify(missingDir)};
      el.dispatchEvent(new Event("input", { bubbles: true }));
    })()`);
    await cdp.send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await until("inline No such directory error shown", () => hasText("No such directory"));
    const libPrefix = join(tmp, "lib") + "/";
    await evaluate(`(() => {
      const el = document.getElementById("vf-ephemeral-input");
      el.value = ${JSON.stringify(libPrefix)};
      el.dispatchEvent(new Event("input", { bubbles: true }));
    })()`);
    await until("fs dirs completion list shown", () => hit("launchpad:ws_pick", "0"));
    // The switch reloads the branch snapshot, which replaces the model catalog. The mocked catalog
    // below goes in only after that reload has landed.
    const snapshotLoads = await evaluate("vfObserved.snapshotLoads");
    await click("launchpad:ws_pick", "0");
    await until("workspace switched in place to libWeb", async () => (await listed(wsSession)).workspace === libWeb);
    await until("the switched workspace snapshot is loaded", () => evaluate(`vfObserved.snapshotLoads > ${snapshotLoads}`));

    // Empty model catalog and unreachable engine states with visibility-driven auto-recovery.
    await evaluate(`(() => {
      window.__vfOrigFetchModels = window.fetch;
      window.__vfMockModels = {
        models: [],
        wired_limit_bytes: null,
        reachable: true,
        config_path: "/Users/lin/.vesperforge/vesperforge.toml",
        endpoint: "http://127.0.0.1:8080/v1",
      };
      window.fetch = async (input, options) => {
        const url = new URL(typeof input === "string" ? input : input.url, location.href);
        if (url.pathname === "/v1/models" && window.__vfMockModels) {
          return new Response(JSON.stringify(window.__vfMockModels), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
        return window.__vfOrigFetchModels(input, options);
      };
    })()`);
    await click("composer:model_menu");
    await until("empty catalog notice and hidden deck controls", async () => {
      const hasCopy = Boolean(await hit("launchpad:copy_model_path"));
      const hasBlocked = Boolean(await hit("composer:send_blocked"));
      const noPill = !(await hit("composer:model_menu"));
      const noRuler = !(await hit("composer:usage_menu"));
      return hasCopy && hasBlocked && noPill && noRuler;
    });
    await evaluate(`(() => {
      window.__vfMockModels = {
        models: [],
        wired_limit_bytes: null,
        reachable: false,
        error: "connection refused",
        endpoint: "http://127.0.0.1:8080/v1",
      };
      document.dispatchEvent(new Event("visibilitychange"));
    })()`);
    await until("unreachable engine notice shown", () => hasText("http://127.0.0.1:8080/v1"));
    await evaluate(`(() => {
      window.__vfMockModels = null;
      window.fetch = window.__vfOrigFetchModels;
      document.dispatchEvent(new Event("visibilitychange"));
    })()`);
    await until("model catalog auto-recovered", () => hit("composer:model_menu"));

    // Fifty drafts of ASCII, CJK, long words, newlines and pasted lines, at two widths: the composer
    // grows by whole lines, its text field never scrolls before the limit and its height matches the
    // canvas deck. The Launchpad grows down, then moves up, then scrolls. The stream grows upward to
    // half the stage, then scrolls.
    const growWords = ["release", "checklist", "parser", "benchmark", "workspace", "deterministic"];
    const growCjk = "团队发布检查需要逐项核对构建产物与测试结果，确保没有遗漏。";
    const growSamples = [
      ...Array.from({ length: 10 }, (_, i) => ({ kind: "ascii", text: Array.from({ length: 6 + i * 9 }, (_, k) => growWords[k % 6]).join(" ") })),
      ...Array.from({ length: 10 }, (_, i) => ({ kind: "cjk", text: growCjk.repeat(2 + i * 3).slice(0, 30 + i * 70) })),
      ...Array.from({ length: 10 }, (_, i) => ({ kind: "long-word", text: `混合 mixed ${"supercalifragilistic".repeat(1 + i * 2)} 长词，then ${growCjk.slice(0, 10 + i * 3)} end` })),
      ...Array.from({ length: 10 }, (_, i) => ({ kind: "newline", text: Array.from({ length: 2 + i * 4 }, (_, k) => `line ${k}`).join("\n") })),
      ...Array.from({ length: 10 }, (_, i) => ({ kind: "paste", text: Array.from({ length: 1 + i * 5 }, (_, k) =>
        `${k}. ${growWords[k % 6]} 粘贴的第${k}行 ${"x".repeat((k % 7) * 9)}`).join("\n") })),
    ];
    check(growSamples.length === 50, "the autogrow gate covers 50 drafts");
    const setGrowDraft = async (text, paste) => {
      await evaluate(`(() => { const el = document.getElementById("vf-composer"); el.focus();
        el.value = ""; el.dispatchEvent(new Event("input", { bubbles: true })); return true; })()`);
      if (paste) {
        await cdp.send("Input.insertText", { text });
      } else {
        await evaluate(`(() => { const el = document.getElementById("vf-composer"); el.value = ${JSON.stringify(text)};
          el.setSelectionRange(el.value.length, el.value.length);
          el.dispatchEvent(new Event("input", { bubbles: true })); return true; })()`);
        await waitFrames(2);
        // Typing keeps the caret line in view. A script that sets the value scrolls to the caret itself.
        await evaluate('(() => { const el = document.getElementById("vf-composer"); el.scrollTop = el.scrollHeight; return true; })()');
      }
      await until("the draft renders", () => evaluate(`vfObserved.frame?.composer_text === ${JSON.stringify(text)}`));
    };
    const measureGrow = () => evaluate(`(() => {
      const el = document.getElementById("vf-composer");
      const frame = vfObserved.frame;
      const lh = parseFloat(el.style.lineHeight) || 22;
      const height = el.style.height, top = el.scrollTop;
      el.style.height = "0px";
      const lines = Math.max(1, Math.round(el.scrollHeight / lh));
      el.style.height = height; el.scrollTop = top;
      const hitRect = action => frame.scene.hit_regions.findLast(r => r.action === action)?.rect ?? null;
      return { lines, lh, scrolls: Boolean(frame.composer_scrolls), scrollTop: el.scrollTop,
        overflow: el.scrollHeight - el.clientHeight, clientH: el.clientHeight,
        anchor: frame.scene.dom_anchors.find(a => a.id === "vf-composer")?.rect ?? null,
        deck: hitRect("deck:bg"), title: hitRect("launchpad:workspace_edit"),
        fade: ["--vf-fade-top", "--vf-fade-bottom"].map(name => parseFloat(getComputedStyle(el).getPropertyValue(name)) || 0),
        vh: innerHeight };
    })()`);
    // A draft has settled once the field holds every line or the deck says it scrolls.
    const settledGrow = () => until("the composer settles on the draft", async () => {
      await waitFrames(2);
      const m = await measureGrow();
      return m.scrolls || m.clientH >= m.lines * m.lh - 0.5 ? m : null;
    }, 5000);
    const growHolds = (m, rest, launchpad) => {
      const problems = [];
      if (Math.abs(m.clientH - m.anchor.h) >= 1) problems.push(`field ${m.clientH} vs canvas ${m.anchor.h}`);
      if (!m.scrolls) {
        if (m.scrollTop !== 0 || m.overflow > 1) problems.push(`scrolled ${m.scrollTop} overflow ${m.overflow}`);
        if (m.clientH < m.lines * m.lh - 0.5) problems.push(`${m.lines} lines in ${m.clientH} px`);
        if (m.fade.some(px => px !== 0)) problems.push(`fade before the limit (${m.fade})`);
      } else if (m.fade[0] !== 12 || m.scrollTop <= 0) {
        problems.push(`the clipped top does not fade over 12 px (${m.fade}, scrolled ${m.scrollTop})`);
      }
      if (launchpad) {
        const floor = m.vh - 24;
        const grow = m.deck.h - rest.deck.h;
        if (Math.abs(grow / m.lh - Math.round(grow / m.lh)) > 0.01) problems.push(`deck grew ${grow} px`);
        const bottom = m.deck.y + m.deck.h;
        if (bottom < floor - 0.5 && Math.abs(m.deck.y - rest.deck.y) > 0.5) problems.push(`deck moved before the floor (${m.deck.y})`);
        if (bottom >= floor - 0.5 && Math.abs(bottom - floor) > 0.5) problems.push(`deck bottom ${bottom} past ${floor}`);
        const titleTop = m.title.y + 3.5;
        if (m.scrolls && (Math.abs(bottom - floor) > 0.5 || titleTop > 40 + 24 + m.lh || titleTop < 40 + 24 - 0.5)) {
          problems.push(`scrolls before both edges (title ${titleTop}, bottom ${bottom})`);
        }
        const roomLines = Math.floor((floor - (40 + 24 + 41) - rest.deck.h) / m.lh) + 2;
        if (m.scrolls !== (m.lines > roomLines)) problems.push(`scrolls ${m.scrolls} with ${m.lines} of ${roomLines} lines`);
      } else {
        const cap = Math.max(5, Math.floor((m.vh - 40) * 0.5 / m.lh));
        const shown = Math.min(m.lines, cap);
        if (Math.abs(m.anchor.h - rest.anchor.h - (shown - 1) * m.lh) > 0.5) problems.push(`field ${m.anchor.h} for ${shown} lines`);
        const bottom = m.anchor.y + m.anchor.h, restBottom = rest.anchor.y + rest.anchor.h;
        if (Math.abs(bottom - restBottom) > 0.5) problems.push(`the field bottom moved (${bottom} vs ${restBottom})`);
        if (m.scrolls !== (m.lines > cap)) problems.push(`scrolls ${m.scrolls} with ${m.lines} of ${cap} lines`);
      }
      return problems;
    };
    const runGrowGate = async (label, launchpad, shotPrefix) => {
      let phases = new Set();
      for (const [width, height] of [[1440, 900], [800, 900]]) {
        await cdp.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 2, mobile: false });
        await setGrowDraft(launchpad ? "" : "x", false);
        // A deck that still eases into place would skew the rest frame, so it waits until no timer is armed.
        await waitIdleFrames(`autogrow ${label} ${width}px rest`);
        const rest = await measureGrow();
        for (const [index, sample] of growSamples.entries()) {
          await setGrowDraft(sample.text, sample.kind === "paste");
          const m = await settledGrow();
          const problems = growHolds(m, rest, launchpad);
          check(problems.length === 0, `autogrow ${label} ${width}px sample ${index} ${sample.kind} ${m.lines} lines${problems.length ? `: ${problems.join(", ")}` : ""}`);
          if (launchpad) {
            const bottom = m.deck.y + m.deck.h;
            phases.add(m.scrolls ? "scroll" : bottom >= m.vh - 24.5 ? "up" : m.deck.h > rest.deck.h ? "down" : "rest");
          }
        }
      }
      if (launchpad) check(["rest", "down", "up", "scroll"].every(p => phases.has(p)), `autogrow ${label} reaches every Launchpad phase (${[...phases].join(", ")})`);
      await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
      for (const [name, lines] of shotPrefix ? [["a", 1], ["b", 8], ["c", 22], ["d", 60]] : []) {
        await setGrowDraft(Array.from({ length: lines }, (_, k) => `${k + 1}. ${growWords[k % 6]} ${growCjk.slice(0, 12)}`).join("\n"), false);
        await settledGrow();
        await shot(`${shotPrefix}-${name}`);
      }
      await setGrowDraft("", false);
    };
    const growSession = await api("/v1/sessions", { cwd: workspace });
    await open(growSession, { team: true });
    await until("the grow Launchpad starts as a team", () => evaluate(teamPlaceholder)).catch(async error => {
      log(`NOTE grow Launchpad: ${await evaluate("JSON.stringify({ placeholder: vfObserved.frame?.composer_placeholder, search: location.search, loads: vfObserved.snapshotLoads })")}`);
      throw error;
    });
    await runGrowGate("launchpad", true, "autogrow-launchpad");

    const solo = await api("/v1/sessions", { cwd: workspace });
    // Give the Rail its own title so the marker below identifies transcript content.
    await rename(solo, "Solo control session");
    await open(solo);
    await sendPrompt("SOLO_ONLY_REFERENCE");
    await until("solo reference visible", () => hasText("SOLO_ONLY_REFERENCE"));
    await waitIdle(solo, "solo reference turn done");
    await runGrowGate("stream", false, "autogrow-stream");
    // A first message from another client reaches the open team Launchpad over the event stream.
    const shared = await api("/v1/sessions", { cwd: workspace });
    await open(shared, { team: true });
    await until("the shared session starts as a team", () => evaluate(teamPlaceholder));
    const sharedLoads = await evaluate("vfObserved.snapshotLoads");
    await api("/v1/commands", {
      type: "prompt", addr: shared, op: "shared-first-message", expected_head: null,
      content: [{ type: "text", text: "SHARED_FIRST_MESSAGE" }],
    });
    await waitIdle(shared, "shared first turn done");
    await until("the streamed message ends team mode", async () =>
      await hasText("SHARED_FIRST_MESSAGE") && !(await evaluate(teamPlaceholder)));
    check(await evaluate("vfObserved.snapshotLoads") === sharedLoads, "team mode ends without a snapshot reload");
    await click("composer:perm_menu");
    await until("the permission menu lists single agent modes", () => hit("composer:permission_current"));
    check(!(await hit("launchpad:team_preset")) && !(await hit("launchpad:mode")), "the permission menu has no team presets");
    await key("Escape", "Escape", 27);
    await installTrace();
    await evaluate('document.getElementById("vf-composer").focus()');
    await cdp.send("Input.insertText", { text: "SHARED_FOLLOW_UP" });
    await until("shared follow-up drafted", () => evaluate('vfObserved.frame?.composer_text === "SHARED_FOLLOW_UP"'));
    await key("Enter", "Enter", 13);
    const sharedNodes = await until("the follow-up joins the same session", async () => {
      const { nodes } = await api(`/v1/sessions/${shared.session}/branches/${shared.branch}`);
      return nodes.some(n => n.kind === "user" && n.body.includes("SHARED_FOLLOW_UP")) && nodes;
    });
    check(sharedNodes.some(n => n.kind === "user" && n.body.includes("SHARED_FIRST_MESSAGE")) &&
      await evaluate('!new URLSearchParams(location.search).has("team") && !vfTrace.some(([, out]) => out.includes("create_team"))'),
      "the follow-up creates no team");
    await waitIdle(shared, "shared follow-up turn done");
    const teamLaunchpad = await api("/v1/sessions", { cwd: workspace });
    await open(teamLaunchpad, { team: true });
    await until("a new session starts as a team", () => evaluate(teamPlaceholder));
    check(!(await hasText("Start a team")) && Boolean(await hit("composer:attach")),
      "the team Launchpad has no mode chip and keeps the attach key");
    await click("composer:perm_menu");
    const switchRow = await until("the permission menu ends with Single agent", () => hit("launchpad:mode", "single"));
    const menuRows = (await hits()).filter(h => h.action === "launchpad:team_preset" || h.action === "launchpad:mode");
    check(menuRows.at(-1)?.payload === "single" && switchRow.rect.h === 30,
      "the team permission menu ends with a 30 px Single agent row");
    await shot("team-launchpad-permissions");
    await click("launchpad:mode", "single");
    await until("the switch closes the menu and the deck is a single agent", async () =>
      !(await hit("launchpad:mode", "single")) && await evaluate(`!(${teamPlaceholder})`));
    await click("composer:perm_menu");
    await until("the single agent menu ends with Team", () => hit("launchpad:mode", "team"));
    await shot("single-launchpad-permissions");
    await click("launchpad:mode", "team");
    await until("team composer back", () => evaluate(teamPlaceholder));
    await key("Escape", "Escape", 27);
    check(await evaluate(teamPlaceholder), "Escape keeps team mode");
    await installTrace();
    await click("composer:model_menu");
    await click("composer:select_effort", "high");
    await until("the selected effort keeps team mode", async () =>
      (await texts()).includes("high") && await evaluate(
        'vfObserved.frame?.composer_placeholder === "Brief the team" && !vfObserved.frame?.composer_disabled'));
    await pasteImage("team-brief.png");
    check(Boolean(await uploadedTrayThumb("the team brief shows its image in the tray")),
      "a pasted image lands in the team Launchpad tray and uploads");
    await shot("team-launchpad-attachment");
    const brief = "TEAM_RELEASE_BRIEF 团队发布检查";
    const beforeIme = state.requests.length;
    await until("team composer focused for IME", () => evaluate(`(() => {
      const el = document.getElementById("vf-composer");
      if (!el || el.disabled || el.inert || el.classList.contains("vf-anchor-parked")
          || el.style.pointerEvents === "none") return false;
      if (document.activeElement !== el) el.focus({ preventScroll: true });
      return document.activeElement === el && !el.disabled && !el.inert;
    })()`));
    await cdp.send("Input.imeSetComposition", { text: brief, selectionStart: brief.length, selectionEnd: brief.length });
    await until("team brief composing", () => evaluate(
      'vfTrace.some(([type]) => type === "composer_composition")'));
    await key("Enter", "Enter", 13);
    check(state.requests.length === beforeIme, "composing the team brief sends no request");
    await cdp.send("Input.insertText", { text: brief });
    await until("team brief committed", () => evaluate(
      `vfObserved.frame?.composer_text === ${JSON.stringify(brief)}`));
    await key("Enter", "Enter", 13);
    const teamId = await until("created team URL", () => evaluate(
      'Number(new URLSearchParams(location.search).get("team")) || null'));
    const teamPath = `/v1/teams/${teamId}`;
    const createdTeam = await api(teamPath);
    check(createdTeam.lead === teamLaunchpad.session, "the existing Launchpad session becomes the Lead");
    const createIntent = await evaluate('vfTrace.find(([, intents]) => intents.includes("create_team"))?.[1] ?? ""');
    check(createIntent.includes('"model":"mock-1"') && createIntent.includes('"effort":"high"'),
      "team creation sends the Launchpad model and effort");
    await until("the brief image reaches the Lead model", () =>
      state.requests.some(request => JSON.stringify(request.messages ?? "").includes("image_url")));
    const leadBrief = (await api(`/v1/sessions/${createdTeam.lead}/branches/main`)).nodes
      .find(node => node.kind === "user" && node.blobs?.length);
    check(leadBrief?.blobs?.[0]?.mime === "image/png", "team creation sends the brief's image to the Lead");
    check(Boolean(await until("the brief shows its thumbnail in the team stream", () => hit("viewer:open"), 8000)),
      "the brief shows its thumbnail in the team stream");
    await until("team brief, members and public messages are visible", async () => {
      const scene = (await texts()).join(" ");
      return ["团队发布检查", "verifier", "publisher", "Both members are checking the release.",
        "Which release should we publish?", "Ship the build"].every(value => scene.includes(value));
    });
    await until("Lead stream shows reasoning and its final prose in the right drawer", async () =>
      (await hits()).some(hit => hit.action === "team:peek_work" || hit.action === "team:peek_step") &&
      await hasText("Release options sent."));
    const publisher = (await api(teamPath)).members.find(member => member.name === "publisher");
    assert(publisher, "publisher joined the team");
    await click("team:peek", publisher.session);
    await until("publisher reasoning streams in the member drawer", () => hit("team:peek_step"));
    await click("team:peek_tab", "changes");
    await until("changes empty state belongs to Changes", () => hasText("No changes yet"));
    await click("team:peek_tab", "activity");
    await until("Activity restores the publisher trajectory", () => hit("team:peek_step"));
    writeTeamWorker();
    await until("publisher's text arrives and reports Writing", async () =>
      await hasText("The publisher is drafting the release notes.") &&
      (await api(teamPath)).members.find(member => member.session === publisher.session)?.activity?.kind === "writing");
    await click("inspector:close");
    check(!(await hasText("The publisher is drafting the release notes.")), "member prose stays out of the Lead canvas");
    const pickOption = await until("team option ready", async () => (await hits()).find(h =>
      h.action === "team:ask_option" && h.payload.endsWith(":0")));
    await click(pickOption.action, pickOption.payload);
    await until("selected option reaches the next Lead request", () =>
      state.requests.some(request => JSON.stringify(request.messages).includes("(selected ship)")));
    await until("answered team question renders as a post", async () =>
      await hasText("The release answer reached the Lead.") && await hasText("Ship the build") &&
      !(await hit("team:ask_option")));
    check((await hits()).some(h => h.action === "team:post_locate"), "the answer links to the question");
    failTeamWorker();
    await until("failed member run appears", async () => (await texts()).includes("failed"));
    await click("team:stop_all");
    await until("stopped member run appears", async () => (await texts()).includes("stopped"));

    await navigate(`/?team=${teamId}`);
    await until("team history survives reload", async () => {
      const scene = (await texts()).join(" ");
      return ["团队发布检查", "Ship the build", "failed", "stopped"].every(value => scene.includes(value));
    });
    // The team composer keeps its draft across a reload and steps through your own posts.
    await evaluate('document.getElementById("vf-composer").focus()');
    await cdp.send("Input.insertText", { text: "团队草稿" });
    await until("team draft synced", async () => (await composerValue()) === "团队草稿");
    await navigate(`/?team=${teamId}`);
    await until("the team draft comes back after a reload", async () => (await composerValue()) === "团队草稿", 5000);
    await clearComposer();
    await arrowKey("ArrowUp", brief);
    await arrowKey("ArrowDown", "");
    await until("team drawer opens by default on wide viewports", () => hit("inspector:tab", "team"));
    const teamTabs = (await hits()).filter(h => h.action === "inspector:tab").map(h => h.payload).sort();
    check(JSON.stringify(teamTabs) === JSON.stringify(["changes", "team"]), "the team drawer has Team and Changes tabs");

    await click("team:peek", createdTeam.lead);
    await click("deck:bg");
    await until("composer focused for Lead streaming steer", () => evaluate(
      'document.activeElement?.id === "vf-composer"'));
    await cdp.send("Input.insertText", { text: "TEAM_LEAD_STREAM_HOLD" });
    await until("Lead hold prompt synced", () => evaluate(
      'vfObserved.frame?.composer_text === "TEAM_LEAD_STREAM_HOLD"'));
    await key("Enter", "Enter", 13);
    await until("streaming Lead switches composer placeholder to Steer @Lead", async () =>
      await evaluate('vfObserved.frame?.composer_placeholder === "Steer @Lead"') &&
      Boolean(await hit("team:stop_all")));
    await click("deck:bg");
    await until("clicking deck:bg focuses composer while Lead streams", () => evaluate(
      'document.activeElement?.id === "vf-composer"'));
    await cdp.send("Input.insertText", { text: "STEER_LEAD_NOTE" });
    await until("Lead steer draft synced", () => evaluate(
      'vfObserved.frame?.composer_text === "STEER_LEAD_NOTE"'));
    check((await texts()).includes("Steer") && Boolean(await hit("composer:send")) && Boolean(await hit("team:stop_all")),
      "typing while Lead streams shows Steer and side Stop");
    await key("Enter", "Enter", 13);
    await until("Lead steer post committed", async () =>
      (await api(teamPath)).main.some(entry => entry.body === "STEER_LEAD_NOTE"));
    releaseTeamLeadSteer();
    await until("Lead finishes after steer gate opens", async () => !(await hit("team:stop_all")), 15_000);

    await click("team:peek", publisher.session);
    await click("deck:bg");
    await until("composer focused for publisher streaming steer", () => evaluate(
      'document.activeElement?.id === "vf-composer"'));
    await cdp.send("Input.insertText", { text: "TEAM_MEMBER_STREAM_HOLD" });
    await until("publisher hold prompt synced", () => evaluate(
      'vfObserved.frame?.composer_text === "TEAM_MEMBER_STREAM_HOLD"'));
    await key("Enter", "Enter", 13);
    await until("streaming publisher switches composer placeholder to Steer @publisher", async () =>
      await evaluate('vfObserved.frame?.composer_placeholder === "Steer @publisher"') &&
      Boolean(await hit("team:stop_all")));
    await click("deck:bg");
    await until("clicking deck:bg focuses composer while publisher streams", () => evaluate(
      'document.activeElement?.id === "vf-composer"'));
    await cdp.send("Input.insertText", { text: "STEER_PUBLISHER_NOTE" });
    await until("publisher steer draft synced", () => evaluate(
      'vfObserved.frame?.composer_text === "STEER_PUBLISHER_NOTE"'));
    check((await texts()).includes("Steer") && Boolean(await hit("composer:send")) && Boolean(await hit("team:stop_all")),
      "typing while peeking a running member shows Steer and side Stop");
    await key("Enter", "Enter", 13);
    await until("publisher steer post committed to publisher target", async () =>
      (await api(teamPath)).main.some(entry => entry.body === "STEER_PUBLISHER_NOTE" && entry.to === publisher.session));
    releaseTeamMemberSteer();
    await until("publisher finishes after steer gate opens", async () => !(await hit("team:stop_all")), 15_000);
    await click("team:peek", createdTeam.lead);

    await click("inspector:close");
    // A post to the Lead and a member carries its image, shows it at once and opens the viewer.
    await click("team:recipient_menu");
    await click("team:toggle_recipient", publisher.session);
    await key("Escape", "Escape", 27);
    await pasteImage("team-post.png");
    check(Boolean(await uploadedTrayThumb("the team post shows its image in the tray")),
      "a pasted image lands in the active team tray and uploads");
    await shot("team-active-attachment");
    await evaluate('document.getElementById("vf-composer").focus()');
    await cdp.send("Input.insertText", { text: "TEAM_POST_WITH_IMAGE" });
    await until("team post draft synced", async () => (await composerValue()) === "TEAM_POST_WITH_IMAGE");
    await click("composer:send");
    // The pending post draws its image at once. Once stored it takes its message id, so the
    // click waits for the stored post's thumbnail.
    const postThumb = await until("the stored team post draws its thumbnail", async () =>
      (await hits()).find(h => h.action === "viewer:open" && /^post:\d+:/.test(h.payload)), 8000);
    check(Boolean(postThumb), `the person's team post draws its image (${postThumb?.payload})`);
    const posted = (await api(teamPath)).main.find(entry => entry.body === "TEAM_POST_WITH_IMAGE");
    check(posted?.blobs?.[0]?.mime === "image/png", "the stored team post carries its image");
    await shot("team-post-thumbnail");
    await until("the woken Lead finishes before the thumbnail is clicked", async () => !(await hit("team:stop_all")), 30_000);
    await click("viewer:open", postThumb.payload);
    await until("viewer opens on the team post image", () => hit("viewer:close"), 3000);
    const postViewer = await until("team post image sized", async () => {
      const v = await hit("viewer:image");
      return v && v.rect.w === 640 && v.rect.h === 400 ? v : null;
    }, 3000);
    check(Boolean(postViewer), "the viewer shows the team post image at its own size");
    await shot("team-post-lightbox");
    await key("Escape", "Escape", 27);
    await until("team post viewer closed", async () => !(await hit("viewer:close")) && !(await hit("viewer:closing")), 3000);
    await open(solo);
    await until("solo returns independently", async () =>
      await hasText("SOLO_ONLY_REFERENCE") && !(await hasText("Which release should we publish?")));
    await evaluate(`(() => {
      window.vfTeamRequests = [];
      window.vfTeamStreams = new Set();
      window.vfTeamCommands = [];
      const nativeFetch = window.fetch;
      window.fetch = function(input, init) {
        const path = new URL(typeof input === "string" ? input : input.url, location.href).pathname;
        window.vfTeamRequests.push(path);
        if (path.endsWith("/events")) {
          window.vfTeamStreams.add(path);
          init.signal.addEventListener("abort", () => window.vfTeamStreams.delete(path), { once: true });
        }
        const reply = nativeFetch.call(this, input, init);
        if (path === "/v1/commands" && typeof init?.body === "string") {
          const { type, addr } = JSON.parse(init.body);
          reply.then(r => window.vfTeamCommands.push({ type, session: addr?.session, status: r.status }), () => {});
        }
        return reply;
      };
    })()`);
    await click("sessions:open", createdTeam.lead);
    await until("team stage reopens", () => hasText("Which release should we publish?"));
    check(!(await hasText("SOLO_ONLY_REFERENCE")), "switching from Solo leaves its text behind");
    check(await evaluate("vfObserved.frame?.title !== 'Solo control session'"),
      "the team topbar does not use the Solo title");
    await click("topbar:details");
    await withPinnedClock(async () => {
      await key("Escape", "Escape", 27);
      await key("Escape", "Escape", 27);
    });
    const treeShortcut = () => key("T", "KeyT", 84, mod | 8);
    await treeShortcut();
    const teamHitRegions = await hits();
    check(!teamHitRegions.some(({ action }) => /^(?:nav:|branch:|turn:(?:rewind|fork|edit|details)$|topbar:branch$)/.test(action)),
      "team stage has no Tree, Branch, Fork, Rewind or turn detail hits");
    const viewedMember = (await api(teamPath)).members.find(member => member.name === "publisher")
      ?? (await api(teamPath)).members.find(member => !member.lead);
    assert(viewedMember, "the current team has a member to preview");
    const leadEvents = `/v1/sessions/${createdTeam.lead}/branches/main/events`;
    await click("team:peek", createdTeam.lead);
    await until("Lead member preview opened from its existing branch", () => hit("team:peek_tab", "activity"));
    check((await evaluate("window.vfTeamRequests")).filter(path => path === leadEvents).length === 1,
      "opening Lead detail reuses its existing live branch");
    await click("team:message", createdTeam.lead);
    await until("Message Lead focuses the composer", () => evaluate(
      'vfObserved.frame?.composer_placeholder === "Message Lead" && document.activeElement?.id === "vf-composer"'));
    await click("team:peek", viewedMember.session);
    check(!(await hits()).some(({ action }) => action === "team:branch_member" || action.startsWith("nav:") || action === "turn:details"),
      "member preview has no Tree, Branch or turn detail hits");
    await shot("tree-team-isolation");
    const memberPath = `/v1/sessions/${viewedMember.session}/branches/main`;
    await until("exactly one member SSE while its preview is open", () => evaluate(
      `window.vfTeamStreams.has(${JSON.stringify(memberPath + "/events")}) && window.vfTeamStreams.size === 3`));
    await click("team:message", viewedMember.session);
    await until("Message member focuses the composer", () => evaluate(
      `vfObserved.frame?.composer_placeholder === ${JSON.stringify("Message " + viewedMember.name)} &&
        document.activeElement?.id === "vf-composer"`));
    const teamRequests = await evaluate("window.vfTeamRequests");
    check(!teamRequests.some(path => /\/(?:tree|turns)(?:\/|$)/.test(path)),
      "opening a team and its member preview issues no Tree or turn detail requests");
    await click("team:context", viewedMember.session);
    await until("worker context popover opened", () => hit("team:set_handoff", `${viewedMember.session}:80`));
    const commandsBefore = (await evaluate("window.vfTeamRequests")).filter(p => p === "/v1/commands").length;
    await click("team:set_handoff", `${viewedMember.session}:80`);
    await until("worker context preset persisted via POST /v1/commands", async () => {
      const count = (await evaluate("window.vfTeamRequests")).filter(p => p === "/v1/commands").length;
      const snap = await api(teamPath);
      const m = snap.members.find(x => x.session === viewedMember.session);
      return count > commandsBefore && m?.context_ratio === 80;
    });
    check(Boolean(await hit("team:peek", createdTeam.lead)), "worker context update keeps the app in Team view");
    await key("Escape", "Escape", 27);
    if (!(await hit("team:peek_turn_details"))) {
      const work = (await hits()).find(h => h.action === "team:peek_work");
      if (work) await click("team:peek_work", work.payload);
      const step = (await hits()).find(h => h.action === "team:peek_step");
      if (step) await click("team:peek_step", step.payload);
    }
    await until("worker peek exposes maximize key", () => hit("team:peek_turn_details"));
    const turnPrefix = `/v1/sessions/${viewedMember.session}/turns/`;
    await click("team:peek_turn_details");
    await until("worker TurnDetail opened and fetched once", async () =>
      Boolean(await hit("detail:back")) &&
      (await evaluate("window.vfTeamRequests")).some(p => p.startsWith(turnPrefix))
    );
    await click("detail:back");
    await until("back from TurnDetail restores Team split", () => hit("team:peek", viewedMember.session));
    const workerTurnGets = (await evaluate("window.vfTeamRequests")).filter(p => p.startsWith(turnPrefix)).length;
    check(workerTurnGets === 1, `finished worker TurnDetail fetches once (got ${workerTurnGets})`);
    // A member with real turns switches its model and hands off in place from the roster context popover.
    const memberCommand = type => evaluate(`window.vfTeamCommands.find(c => c.type === ${JSON.stringify(type)} &&
      c.session === ${JSON.stringify(viewedMember.session)})?.status ?? null`);
    assert((await api(memberPath)).nodes.some(node => node.kind === "user" || node.kind === "inject"),
      "the worker has a real turn before the switch");
    const memberBefore = (await api(teamPath)).members.find(m => m.session === viewedMember.session);
    await click("team:context", viewedMember.session);
    await until("worker context popover reopened", () => hit("team:context_popover"));
    await click("team:model_menu", viewedMember.session);
    const otherModel = await until("worker model menu lists another model", async () =>
      (await hits()).find(h => h.action === "team:select_model" && h.payload.startsWith(`${viewedMember.session}:`) &&
        h.payload !== `${viewedMember.session}:${memberBefore.model}`));
    const pickedModel = otherModel.payload.slice(viewedMember.session.length + 1);
    await click("team:select_model", otherModel.payload);
    await until(`worker model switches to ${pickedModel}`, async () => await memberCommand("select_model") !== null &&
      (await api(teamPath)).members.find(m => m.session === viewedMember.session)?.model === pickedModel);
    check(await memberCommand("select_model") === 200, `worker select_model returns 200 (got ${await memberCommand("select_model")})`);
    check(!(await hit("team:select_model")), "picking a model closes the worker model menu");
    if (!(await hit("team:context_popover"))) await click("team:context", viewedMember.session);
    await until("worker context popover offers Hand off now", () => hit("team:handoff_now", viewedMember.session));
    await click("team:handoff_now", viewedMember.session);
    const memberHandoff = await until("worker handoff checkpoint committed", async () =>
      (await api(memberPath)).nodes.find(node => node.kind === "compaction"));
    await until("worker compact command settles", async () => await memberCommand("compact") !== null);
    check(await memberCommand("compact") === 200, `worker compact returns 200 (got ${await memberCommand("compact")})`);
    check(memberHandoff.meta.after > 0, "the worker handoff records its new size");
    const memberAfter = (await api(teamPath)).members.find(m => m.session === viewedMember.session);
    check(memberAfter?.status !== "exited" && memberAfter?.model === pickedModel,
      "the worker keeps its session and picked model after the handoff");
    check(!(await hit("team:context_popover")), "Hand off now closes the worker context popover");
    await click("team:peek", createdTeam.lead);
    await until("switching back to Lead releases the member SSE", () => evaluate(
      `!window.vfTeamStreams.has(${JSON.stringify(memberPath + "/events")}) && window.vfTeamStreams.size === 2`));
    assert.equal((await api(memberPath)).member?.session_uid, viewedMember.session);
    await open({ session: viewedMember.session, branch: "main" });
    await until("read-only member snapshot loaded", () => evaluate(`vfObserved.frame &&
      performance.getEntriesByType("resource").some(e => new URL(e.name).pathname === ${JSON.stringify(memberPath)} &&
      e.responseStatus === 200)`));
    await withPinnedClock(async () => {
      await key("Escape", "Escape", 27);
      await key("Escape", "Escape", 27);
    });
    await treeShortcut();
    check(!(await hits()).some(({ action }) => /^(?:nav:|branch:|turn:rewind$|topbar:branch$)/.test(action)),
      "read-only member has no tree actions after double Escape and Mod+Shift+T");
    check(await evaluate(`!performance.getEntriesByType("resource").some(e =>
      new URL(e.name).pathname.split("/").includes("tree"))`), "read-only member issued zero tree requests");

    const pluginWorkspace = join(tmp, "reference-plugins");
    const installed = join(pluginWorkspace, ".vf", "plugins");
    await mkdir(installed, { recursive: true });
    await cp(new URL("../plugins/home-assistant", import.meta.url), join(installed, "home-assistant"), { recursive: true });
    await mkdir(join(installed, "recordings"));
    await writeFile(join(installed, "recordings", "plugin.toml"), `id = "recordings"
title = "Recordings"
version = "1.0.0"
entry = "service.js"
[capabilities]
slots = ["page"]
tools = [{ name = "recordings.find", class = "read", description = "Find recordings.", parameters = { type = "object" } }]
[service]
autostart = false
[[view]]
id = "mix"
title = "Mix"
[[view.spec.sections]]
kind = "section"
children = [
  { kind = "picker", trigger = "button", selected_label = "+ Add recording", query = { tool = "recordings.find" }, master_groups = "null", on_select = { kind = "set_local", key = "added", value = "$item.label" } },
  { kind = "notice", tone = "info", text = "Added {$local.added}", when = "$local.added != null" },
]
[[view]]
id = "takes"
title = "Takes"
[[view.spec.sections]]
kind = "section"
children = [
  { kind = "list", layout = { kind = "justified_rows" }, query = { tool = "recordings.find" }, selection_id = "takes", template = { kind = "item", title = "{$item.label}", action = { kind = "set_local", key = "opened", value = "$item.label" } }, selection_bar = [{ kind = "button", label = "Join", action = { kind = "set_local", key = "joined", value = "$item.keys" } }] },
  { kind = "notice", tone = "info", text = "Joined {$local.joined[0]}", when = "$local.joined != null" },
  { kind = "stage", images_expr = "$local.none", selection_list = "takes" },
]
[[view]]
id = "notes"
title = "Recording notes"
[[view.spec.sections]]
kind = "section"
title = "Take notes"
collapsible = true
open = false
children = [
  { kind = "input", value = "$local.note", placeholder = "Take note", on_submit = { kind = "set_local", key = "note" } },
  { kind = "notice", tone = "info", text = "Saved note: {$local.note}", when = "$local.note != null" },
  { kind = "image", src = "${sentBlob.content_hash}" },
]
`);
    await writeFile(join(installed, "recordings", "service.js"), `exports.service = ({ id, method, params }) => {
  const { q = "", group } = params?.args ?? {};
  const catalog = [
    { id: "Field recorder", label: "Field recorder", group: "Outside" },
    { id: "Room tone", label: "Room tone", group: "Inside" },
  ];
  const rows = catalog.filter(row => (!group || row.group === group) && row.label.toLowerCase().includes(q.toLowerCase()));
  const result = method === "tool.call" ? { content: JSON.stringify({
    items: rows.map(row => ({ ...row, hash: "${sentBlob.content_hash}", width: 640, height: 400 })),
    total: rows.length, groups: rows.map(row => ({ group: row.group, count: 1 })),
  }) } : { ok: true };
  host.send(JSON.stringify({ jsonrpc: "2.0", id, result }))
}
`);
    const pluginSession = await api("/v1/sessions", { cwd: pluginWorkspace });
    const pluginBranch = `/v1/sessions/${pluginSession.session}/branches/main`;
    const pluginPath = id => `/v1/sessions/${pluginSession.session}/plugins/${id}`;
    const pluginTab = async page => {
      if (!await hit("view:page", page)) await click("view:overflow");
      await click("view:page", page);
    };
    for (const id of ["home-assistant", "recordings"]) {
      const snapshot = await api(pluginBranch);
      const entry = snapshot.plugins.find(entry => entry.plugin_id === id);
      assert(entry?.needs_trust, `Missing ${id}`);
      await api("/v1/commands", { type: "action", addr: pluginSession, instance: "host", op: `trust-${id}`,
        view_revision: snapshot.view_revision, action_id: "trust_plugin", input: { plugin_id: id, content_hash: entry.content_hash } });
    }
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
    await open(pluginSession);
    const builtinStudio = (await api("/v1/settings")).global_plugins.find(entry => entry.plugin_id === "image-studio");
    assert(builtinStudio?.enabled && builtinStudio.origin === "user_global" && /^[a-f0-9]{64}$/.test(builtinStudio.content_hash),
      "Image Studio is listed in Settings with an empty plugin home");
    await until("desktop sidebar opens", () => hit("sessions:new"));
    await click("global:plugin", "image-studio");
    await until("built-in Image Studio opens to Untitled without installation", () => hasText("Untitled"));
    await until("Untitled shows the next step in the footer", () => hasText("Enter a prompt or choose a slot with words"));
    check(await hasText("Generate") && !(await hit("view:button", "footer/issue")) && !(await hit("view:button", "footer/primary")),
      "An empty prompt shows guidance and a disabled Generate button");
    state.studioReady = true;
    const studio = "/v1/plugins/image-studio";
    let studioOp = 0;
    const studioTool = async (tool, args, confirmed = false) => {
      const result = await api(`${studio}/ui-call`, { tool: `studio.${tool}`, args, confirmed, op_id: `studio-${++studioOp}` });
      assert.equal(result.is_error, false, JSON.stringify(result));
      return result;
    };
    const clickStudioRow = async (label, target = "view:button") => {
      const row = await until(`Image Studio action ${label}`, () => evaluate(`(() => {
        const scene = vfObserved.frame?.scene;
        const labels = [...(scene?.commands ?? []), ...(scene?.overlay ?? [])].filter(command => command.op === "text" && command.text === ${JSON.stringify(label)}) ?? [];
        if (!labels.length) return null;
        return scene.hit_regions.find(({ action, rect }) => action === ${JSON.stringify(target)} &&
          labels.some(copy => copy.x >= rect.x && copy.x < rect.x + rect.w && copy.y >= rect.y && copy.y < rect.y + rect.h)) ?? null;
      })()`));
      await click(row.action, row.payload);
    };
    const workbench = async () => (await api(`${studio}/view-state`)).live_state.workbench;
    await studioTool("save", { target: "slot", path: "scene", slot: {
      label: "Scene", default: ["cafe"], items: [
        { label: "Café", id: "cafe", positive: "warm lamp" },
        { label: "Market", id: "market", positive: "red lanterns" },
      ],
    } });
    await studioTool("save", { target: "recipe", path: "portrait", recipe: {
      name: "Portrait", model: "studio-image", prefix: { positive: "Reference portrait" },
      slots: [{ slot_id: "scene" }], params: { cfg: 9, seed: 8208 },
    } });
    await click("view:picker", "head0/lead");
    await clickStudioRow("Portrait", "view:picker_pick");
    await until("the recipe Picker switches the workbench", async () => (await workbench()).recipe_id === "portrait");
    log("PASS selecting Portrait in the recipe Picker switches Create to it");
    await studioTool("workbench", { op: "prompt", value: "Window light" });
    await clickStudioRow("Market");
    await until("the scene differs from the recipe", async () => (await workbench()).rows.find(row => row.key === "scene")?.value === "market");
    await clickStudioRow("Reset");
    await until("Reset restores the recipe and preserves This run", async () => {
      const draft = await workbench();
      return draft.rows.find(row => row.key === "scene")?.value === "cafe" && draft.run_positive === "Window light";
    });
    // The Undo toast dispatches "plugin:undo" from its visible action button.
    await clickStudioRow("Undo", "toast:action");
    await until("Undo restores the scene that Reset removed", async () =>
      (await workbench()).rows.find(row => row.key === "scene")?.value === "market");
    log("PASS the Reset toast restores the stage edit and leaves This run intact");
    await click("view:menu", "head0/a3/menu");
    await until("the recipe menu shows Edit recipe", () => hasText("Edit recipe…"));
    await click("view:button", "head0/a3/menu/1");
    await until("the recipe drawer opens in Create", async () =>
      (await api(`${studio}/view-state`)).live_state.drawer?.route === "recipe:portrait");
    const closeDrawer = await until("the drawer shows its close button", async () =>
      (await hits()).find(h => h.action === "view:dismiss_drawer" && h.rect.w < 100));
    await click("view:dismiss_drawer", closeDrawer.payload);
    await until("the recipe drawer closes in Create", async () =>
      !(await api(`${studio}/view-state`)).live_state.drawer?.route);
    log("PASS the fixed recipe menu opens the quick edit drawer and its close button clears the route");
    await clickStudioRow("Café");
    await until("the scene returns to Café", async () =>
      (await workbench()).rows.find(row => row.key === "scene")?.value === "cafe");
    await until("Generate becomes available after planning", () => hit("view:button", "footer/primary"));
    await shot("studio-create");

    state.referenceImage = Buffer.from(await evaluate(`(() => {
      const canvas = document.createElement("canvas");
      canvas.width = 320;
      canvas.height = 224;
      const context = canvas.getContext("2d");
      context.fillStyle = "#386980";
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.fillStyle = "#f4c36c";
      context.fillRect(32, 24, 112, 176);
      return canvas.toDataURL("image/png").split(",")[1];
    })()`), "base64");
    const requestsBeforeGenerate = state.requests.length;
    await api("/v1/commands", { type: "run_plugin_tool", addr: pluginSession, op: "studio-chat-image",
      plugin: "image-studio", tool: "studio.generate", args: { base: "workbench" }, summary: "Generate Portrait" });
    const imageReceipts = `${studio}/receipts?with_attachments=true&limit=64`;
    const generated = await until("Image Studio commits the first image", async () => {
      const rows = await api(imageReceipts);
      return rows.length ? rows : null;
    });
    await waitIdle(pluginSession, "direct image run ends");
    check(state.requests.length === requestsBeforeGenerate, "Generate does not call the chat model");
    check(generated[0].attachments.length === 1 && generated[0].attachments[0].meta.ordinal === 1,
      "global Image Studio commits an ordinal and receipt");
    const firstImage = generated[0].attachments[0];
    const zoom = await until("Create draws the stage zoom control", async () =>
      (await hits()).find(h => h.action === "view:stage_button" && h.payload.endsWith("/zoom")));
    await click("view:stage_button", zoom.payload);
    await until("stage switches to actual size", () => hasText("100%"));
    await click("view:stage_button", zoom.payload);
    await until("stage returns to Fit", () => hasText("Fit"));
    log("PASS the Create stage zoom switches to actual size and back to Fit");
    const galleryCell = ordinal => until(`Gallery shows image #${ordinal}`, async () =>
      (await hits()).find(h => h.action === "view:media_cell" && h.payload.endsWith(`/row/#${ordinal}`)));
    const openStudioImage = async ordinal => {
      const row = await galleryCell(ordinal);
      await click(row.action, row.payload);
      await until("the viewer opens with frozen controls", () => hasText("Continue as it was"));
    };
    await click("global:tab", "image-studio/gallery");
    const firstGalleryCell = await galleryCell(1);
    await click("view:query_header");
    check(!await hasText("Continue as it was"), "a Gallery date header keeps the gallery open");
    await move(...center(firstGalleryCell));
    const badge = await click("view:button", `${firstGalleryCell.payload}/control/0`);
    await until("Gallery Keep pins the image in place", async () =>
      (await api(imageReceipts))[0].attachments[0].pinned &&
      await evaluate(`vfObserved.frame?.scene.tooltips?.[${JSON.stringify(badge.id)}]?.label`) === "Unkeep");
    await shot("studio-gallery");
    await openStudioImage(1);
    await until("image page requests the stored blob", () => evaluate(
      `performance.getEntriesByName(location.origin + "/blob/${firstImage.blob_hash}")
        .some(entry => entry.initiatorType === "fetch" && entry.responseStatus === 200)`));
    await shot("studio-image");
    await click("global:back", "image-studio");
    await openStudioImage(1);
    await click("view:button", "footer/primary");
    await until("Continue as it was adopts the first image", async () =>
      (await api(`${studio}/view-state`)).live_state.workbench?.draft?.locked_from_image === "#1");
    await click("global:tab", "image-studio/gallery");
    await openStudioImage(1);
    state.referenceVariant = true;
    state.holdImages = true;
    const sessionList = async () => JSON.stringify((await api("/v1/sessions?limit=200")).sessions.map(row => row.uid).sort());
    const sessionsBefore = await sessionList();
    const chatNodes = (await api(pluginBranch)).nodes.length;
    const requestsBeforeVary = state.requests.length;
    await clickStudioRow("Vary");
    const railShows = (tip, progress) => evaluate(`(() => {
      const scene = vfObserved.frame?.scene;
      const row = scene?.hit_regions.find(h => h.action === "global:plugin" && h.payload === "image-studio");
      return Boolean(row) && scene.tooltips?.[row.id]?.label === ${JSON.stringify(tip)} && scene.commands.some(c => c.op === "text" &&
        c.text === ${JSON.stringify(progress)} && c.y >= row.rect.y && c.y < row.rect.y + row.rect.h);
    })()`);
    await click("global:tab", "image-studio/create");
    await until("the left rail shows the steps of the task", () => railShows("Running", "12/28"));
    await shot("studio-task");
    const waitingCell = await until("the strip shows a waiting image", async () =>
      (await hits()).find(h => h.action === "view:media_cell" && h.payload.endsWith(":slot-01")));
    await move(...center(waitingCell));
    const cancelSlot = await until("the waiting image can be cancelled on hover", async () =>
      (await hits()).find(h => h.action === "view:cancel_slot" && JSON.parse(h.payload)[1] === "slot-01"));
    await click("view:cancel_slot", cancelSlot.payload);
    await until("the cancelled image leaves the page", async () => !await hit("view:cancel_slot", cancelSlot.payload));
    await click("global:return");
    check(await railShows("Running", "12/28"), "the left rail keeps the progress in a conversation");
    state.holdImages = false;
    await until("the left rail marks the finished task", () => railShows("Finished", "Image Studio"));
    check((await waitIdleFrames("finished task mark")).nextTimer === null, "the finished task mark needs no frames");
    await shot("studio-task-finished");
    const [varied] = await api(imageReceipts);
    check(varied.task_id === JSON.parse(cancelSlot.payload)[0] && varied.attachments.length === 3 &&
      varied.summary.slots.map(slot => slot.status).join() === "done,cancelled,done,done", "Vary keeps the images that were not cancelled");
    await click("global:plugin", "image-studio");
    await until("the page clears the mark", () => railShows("Healthy", "Image Studio"));
    check(await sessionList() === sessionsBefore && (await api(pluginBranch)).nodes.length === chatNodes,
      "tasks leave every conversation as it is");
    check(state.requests.length === requestsBeforeVary, "Vary does not call the chat model");
    await click("global:tab", "image-studio/create");
    await until("Continue as it was marks the source image", () => hasText("as #1"));
    state.referenceVariant = false;
    state.holdImages = true;
    await navigate("/?page=image-studio/create");
    await waitForWasmObserver(evaluate);
    await click("view:button", "footer/primary");
    await until("a page without a conversation shows the steps", () => railShows("Running", "12/28"));
    await click("view:stop");
    const after = async ({ task_id }, path = imageReceipts) => {
      const [row] = await api(path);
      return row.task_id !== task_id && row;
    };
    const stopped = await until("Stop ends the task", () => after(varied, `${studio}/receipts?limit=64`));
    check(stopped.summary.task.cancelled && stopped.attachments.length === 0, "a stopped task leaves a receipt without images");
    state.holdImages = false;
    await until("Generate returns after Stop", async () => await hit("view:button", "footer/primary") && !await hit("view:stop"));
    await click("view:button", "footer/primary");
    const single = await until("the next task commits its image", () => after(varied));
    const { ordinal } = single.attachments[0].meta;
    await until("Results shows the image of the task", () => hasText(`#${ordinal}`));
    check(await sessionList() === sessionsBefore && await evaluate(`!new URL(location).searchParams.has("session")`),
      "tasks without a conversation open none");
    await click("global:tab", "image-studio/gallery");
    const sessionlessCell = await galleryCell(ordinal);
    const viewStateReads = () => evaluate("vfObserved.viewStateReads");
    const idleBefore = await waitIdleFrames("sessionless Gallery idle");
    check(idleBefore.nextTimer === null, "sessionless Gallery schedules zero polling timers");
    const readsBefore = await viewStateReads();
    check(readsBefore > 0, "the page counts the view-state read that opened it");
    const extTop = await api(`${studio}/tasks`, { op_id: "ext-gallery-top", tool: "studio.generate", args: { base: "workbench" } });
    assert(extTop.task_id, "external global task starts");
    const topUpdated = await until("external global task commits image at top", () => after(single));
    const topOrdinal = topUpdated.attachments[0].meta.ordinal;
    await galleryCell(topOrdinal);
    const readsAfterTop = await viewStateReads();
    check(readsAfterTop === readsBefore, "sessionless Gallery refreshes via /v1/plugins/events without view-state polling");
    await move(...center(await galleryCell(ordinal)));
    const keepSelect = await until("sessionless Gallery shows selection affordance", async () =>
      (await hits()).find(h => h.action === "view:query_select" && h.payload === sessionlessCell.payload));
    await click(keepSelect.action, keepSelect.payload);
    await until("sessionless Gallery marks 1 selected", () => hasText("1 selected"));
    const extSel = await api(`${studio}/tasks`, { op_id: "ext-gallery-sel", tool: "studio.generate", args: { base: "workbench" } });
    assert(extSel.task_id, "second external global task starts");
    const selUpdated = await until("second external global task commits image while selected", () => after(topUpdated));
    await galleryCell(selUpdated.attachments[0].meta.ordinal);
    check(await hasText("1 selected"), "external Gallery refresh preserves selection without a session");
    check((await waitIdleFrames("sessionless Gallery post-refresh idle")).nextTimer === null,
      "sessionless Gallery stays timer-free after live refresh");
    await click("view:query_clear");
    await open(pluginSession);
    await click("global:plugin", "image-studio");
    const kept = async () => (await api(imageReceipts)).flatMap(row => row.attachments).find(image => image.meta.ordinal === ordinal)?.pinned;
    await click("global:tab", "image-studio/gallery");
    await openStudioImage(ordinal);
    const viewed = async () => (await api(`${studio}/view-state`)).live_state.image;
    await until("the image of a task shows its number", () => hasText(`#${ordinal}`));
    const viewerReady = async ref => (await viewed()).ref === ref && await hasText(ref) && await hit("view:stage_image");
    const next = (await viewed()).navigation.next;
    check(Boolean(next) && next !== `#${ordinal}`, "Viewer has an older image in Gallery order");
    await key("ArrowRight", "ArrowRight", 39);
    await until("Viewer moves to the next Gallery image", () => viewerReady(next));
    await key("ArrowLeft", "ArrowLeft", 37);
    await until("Viewer returns to the previous Gallery image", () => viewerReady(`#${ordinal}`));
    await shot("studio-task-image");
    for (const pinned of [false, true, false]) { // It has the pixels of the first image, so it starts kept.
      const { id } = await click("view:button", "head0/a0");
      await until("Keep and Unkeep reach the image of a task", async () => await kept() === pinned &&
        await evaluate(`vfObserved.frame?.scene.tooltips?.[${JSON.stringify(id)}]?.label`) === (pinned ? "Unkeep" : "Keep"));
    }
    state.referenceVariant = true;
    await clickStudioRow("Vary");
    await until("Vary starts from the image of a task", async () => (await after(single)).attachments?.length === 4);
    await click("global:tab", "image-studio/gallery");
    const selectedImage = await galleryCell(ordinal);
    await move(...center(selectedImage));
    const selection = await until("Gallery shows the selection affordance", async () =>
      (await hits()).find(h => h.action === "view:query_select" && h.payload === selectedImage.payload));
    await click(selection.action, selection.payload);
    await click("view:query_clear");
    await move(...center(await galleryCell(ordinal)));
    await click(selection.action, selection.payload);
    await clickStudioRow("Delete");
    await until("Delete asks first", () => hit("view:confirm"));
    await key("Enter", "Enter", 13, mod);
    await until("Delete removes the image of a task", async () => await kept() === undefined && !((await hits()).some(h => h.action === "view:media_cell" && h.payload.endsWith(`/row/#${ordinal}`))));
    Object.assign(state, { referenceVariant: false, failImages: true });
    await click("global:tab", "image-studio/create");
    await click("view:button", "footer/primary");
    await click("global:tab", "image-studio/gallery");
    await until("Gallery names the failed task", () => hasText("Image generation failed"));
    await shot("studio-task-failed");
    await clickStudioRow("Dismiss");
    await until("Dismiss hides the failed task", async () => !await hasText("Image generation failed"));
    for (const [path, name] of [["catalog-alpha", "Catalog Alpha"], ["catalog-beta", "Catalog Beta"]]) {
      await studioTool("save", { target: "recipe", path, recipe: { name } });
    }
    await studioTool("workbench", { op: "refresh" });
    await evaluate(`(() => {
      const original = window.fetch;
      window.__vfRestoreLibraryFetch = () => { window.fetch = original; delete window.__vfRestoreLibraryFetch; };
      window.fetch = (input, init) => {
        const url = new URL(typeof input === "string" ? input : input.url, location.href);
        if (url.pathname === "/v1/plugins/image-studio/ui-call" && typeof init?.body === "string") {
          const { tool, args } = JSON.parse(init.body);
          if (tool === "studio.query" && args.op === "collection" && args.category === "recipes")
            return Promise.resolve(new Response('{"error":{"message":"Fixture query unavailable"}}', { status: 503 }));
        }
        return original(input, init);
      };
    })()`);
    await click("global:tab", "image-studio/library");
    await until("Library shows a retry for its failed collection", () => hit("view:query_retry"));
    await waitIdleFrames("failed Library collection");
    await evaluate("window.__vfRestoreLibraryFetch()");
    await click("view:query_retry");
    const rows = await until("Library shows all three recipes together", async () => {
      const frame = await hits();
      const rows = ["catalog-alpha", "catalog-beta", "portrait"].map(id => frame.find(h =>
        h.action === "view:query_row" && h.payload.endsWith(`/row/${id}`)));
      return rows.every(Boolean) ? rows : null;
    });
    for (const [row, modifiers, expected] of [[rows[0], mod, "1 selected"], [rows[2], 8, "3 selected"]]) {
      await click(row.action, row.payload, false, modifiers);
      await until(`Library shows ${expected}`, () => hasText(expected));
    }
    await click("view:query_clear");
    await key("/", "Slash", 191);
    await cdp.send("Input.insertText", { text: "Catalog Alpha" });
    await until("Slash opens the Library search", async () => await hasText("Catalog Alpha") && !await hasText("Catalog Beta"));
    await key("a", "KeyA", 65, mod);
    await key("Backspace", "Backspace", 8);
    await key("Enter", "Enter", 13);
    await until("Clearing Library search restores the results", () => hasText("Catalog Beta"));
    for (const path of ["catalog-alpha", "catalog-beta"])
      await studioTool("delete", { target: "recipe", path }, true);
    await until("Library returns to the original recipe", async () => await hasText("Portrait") && !await hasText("Catalog Beta"));
    // A reply can land before the frame that clears the old rows. Hold each frame for its replies to fix that order.
    // Keep the toolbar of the first grouped frame, because a later frame can hide a wrong one.
    const toolbar = await hit("view:button", "list0/a1");
    assert.equal(toolbar.rect.h, 24, "the Library toolbar starts at its full height");
    try {
      await evaluate(`(() => {
        const next = window.requestAnimationFrame;
        const cancel = window.cancelAnimationFrame;
        const held = new Map();
        window.__vfRestoreFrames = () => {
          Object.assign(window, { requestAnimationFrame: next, cancelAnimationFrame: cancel });
          delete window.__vfRestoreFrames;
          delete window.__vfGrouped;
        };
        // A held frame waits under a new id, so a cancel of its first id must reach that one.
        window.cancelAnimationFrame = id => { cancel(held.get(id) ?? id); held.delete(id); };
        window.requestAnimationFrame = draw => {
          const id = next(function hold(at) {
            if (vfObserved.pendingHttp) { held.set(id, next(hold)); return; }
            held.delete(id);
            draw(at);
            const hits = vfObserved.frame.scene.hit_regions;
            if (hits.some(h => h.action === "view:query_group"))
              window.__vfGrouped ??= hits.findLast(h => h.action === "view:button" && h.payload === "list0/a1")?.rect ?? {};
          });
          return id;
        };
      })()`);
      await clickStudioRow("By subject");
      const grouped = await until("Library shows its group", () => evaluate("window.__vfGrouped"));
      assert.deepEqual([grouped.y, grouped.h], [toolbar.rect.y, toolbar.rect.h], "grouping keeps the Library toolbar in place");
    } finally {
      await evaluate("window.__vfRestoreFrames?.()");
    }
    await click("view:query_group");
    await until("Library hides the folded group rows", async () => !await hit("view:query_row"));
    await click("view:query_group");
    await until("Library restores the group rows", () => hit("view:query_row"));
    for (const width of [640, 390]) {
      await cdp.send("Emulation.setDeviceMetricsOverride", { width, height: 844, deviceScaleFactor: 2, mobile: false });
      await until(`the ${width}px frame is active`, () => evaluate(`vfObserved.frame?.scene.width === ${width}`));
      await clickStudioRow("Portrait", "view:query_row");
      await until(`Library opens recipe details at the top at ${width}px`, () => hasText("Order"));
      await shot(`studio-library-detail-${width}`);
      await click("view:detail_back");
      await until("Library returns to its recipe list", async () =>
        await hasText("Portrait") && !await hasText("Order"));
    }
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 2, mobile: false });
    await studioTool("workbench", { op: "delete_preview", target: "recipe", path: "portrait" });
    await studioTool("delete", { target: "recipe", path: "portrait" }, true);
    await until("recipe deletion is reflected in Library", () => hasText("No matches"));
    assert.deepEqual((await api(`${studio}/view-state`)).live_state.delete_preview, {});
    const deleted = (await api(`${studio}/view-state`)).recent_records.changes.find(row => row.payload.type === "change");
    await studioTool("save", { target: "undo", change_id: deleted.id });
    await until("Undo restores the recipe", () => hasText("Portrait"));
    await shot("studio-library");
    Object.assign(state, { failImages: false, precisionReady: true });
    await studioTool("save", { target: "recipe", path: "harbor", recipe: {
      name: "Harbor", model: "studio-precision", prefix: { positive: "Harbor at dusk" },
    } });
    await studioTool("workbench", { op: "switch", value: "harbor" });
    await click("global:tab", "image-studio/create");
    await until("Advanced shows the default precision and its steps", () => hasText("Auto · 50 steps"));
    await studioTool("workbench", { op: "set_param", field: "precision", value: "fast" });
    await until("Advanced shows the chosen precision", () => hasText("Fast · 30 steps"));
    // The labels on the row of "Veryfast", from left to right.
    const segments = () => evaluate(`(() => {
      const labels = (vfObserved.frame?.scene.commands ?? []).filter(command => command.op === "text");
      const last = labels.find(command => command.text === "Veryfast");
      return last ? labels.filter(({ x, y }) => Math.abs(y - last.y) < 1 && x <= last.x)
        .sort((a, b) => a.x - b.x).map(command => command.text).slice(-4) : [];
    })()`);
    if (!(await segments()).length) await clickStudioRow("Advanced", "view:fold");
    await until("Advanced offers Veryfast", async () => (await segments()).length > 0);
    assert.deepEqual(await segments(), ["Exact", "Auto", "Fast", "Veryfast"]);
    // The strip above the footer marks older drafts, so only labels beside Generate count.
    const tierLabels = async () => {
      const { rect } = await hit("view:button", "footer/primary");
      return evaluate(`(vfObserved.frame?.scene.commands ?? []).filter(({ op, text, y }) => op === "text" &&
        ["Draft", "Standard"].includes(text) && y > ${rect.y - 8} && y < ${rect.y + rect.h + 8}).map(command => command.text)`);
    };
    check((await workbench()).tier === null && (await tierLabels()).length === 0, "a recipe without a draft profile offers no Draft");
    await clickStudioRow("Veryfast");
    await until("Veryfast plans its own steps", async () =>
      (await workbench()).controls.precision === "veryfast" && await hasText("Veryfast · 15 steps"));
    await shot("studio-veryfast");
    const jobsBefore = state.imageJobs.length;
    const [beforeVeryfast] = await api(imageReceipts);
    await click("view:button", "footer/primary");
    const veryfastRow = await until("Veryfast commits its image", () => after(beforeVeryfast));
    assert.deepEqual(state.imageJobs.slice(jobsBefore).map(({ request }) =>
      [request.model, request.precision, "steps" in request, "sampler" in request]), [["studio-precision", "veryfast", false, false]]);
    const veryfastImage = veryfastRow.attachments[0].meta;
    check(veryfastImage.result.effective.steps === 15 && !veryfastImage.provenance.draft, "Veryfast stores a full image without a draft mark");
    await until("Generate returns beside the Veryfast image and its Vary action", async () =>
      await hasText("Vary") && await hit("view:button", "footer/primary") && !await hit("view:stop"));
    const conflicting = await evaluate(`fetch("${studio}/tasks", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ op_id: "studio-conflict", tool: "studio.generate", args: { recipe: "harbor", params: { precision: "fast", steps: 50 } } }) })
      .then(async reply => ({ status: reply.status, text: await reply.text() }))`);
    check(conflicting.status === 400 && conflicting.text.includes("steps") && state.imageJobs.length === jobsBefore + 1, "a step count of another precision stops before a job starts");
    log("PASS each precision sends its own name without sampling values");
    await studioTool("save", { target: "recipe", path: "pier", recipe: {
      name: "Pier", model: "studio-image", prefix: { positive: "Pier at dawn" }, draft: { steps: 8 },
    } });
    await studioTool("workbench", { op: "switch", value: "pier" });
    await until("a draft profile offers Draft and a model without modes hides Precision", async () =>
      (await workbench()).controls.precision == null && !(await segments()).length && (await tierLabels()).join() === "Draft,Standard");
    await clickStudioRow("Draft");
    await until("Draft plans the steps of its profile", async () => (await workbench()).footer_steps === 8 && hasText("8 steps"));
    await click("view:button", "footer/primary");
    const drafted = await until("Draft commits its image", () => after(veryfastRow));
    const draftImage = drafted.attachments[0].meta;
    check(draftImage.provenance.draft === true && draftImage.result.effective.steps === 8, "the image stores its draft mark");
    await until("the newest image offers Refine before anyone selects it", async () => await hasText("Refine") && !await hasText("Vary"));
    await shot("studio-draft");
    await clickStudioRow("Refine");
    const refinedImage = (await until("Refine commits a separate image", () => after(drafted))).attachments[0].meta;
    check(refinedImage.ordinal !== draftImage.ordinal && refinedImage.result.seed === draftImage.result.seed &&
      refinedImage.provenance.draft === undefined, "Refine keeps the seed and drops the draft mark");
    assert.deepEqual(state.imageJobs.slice(jobsBefore + 1).map(({ request }) => request.steps), [8, undefined]);
    log("PASS Draft runs the profile of its recipe and Refine the standard settings");
    await studioTool("workbench", { op: "switch", value: "portrait" });
    await until("a recipe without a draft profile hides the tier", async () =>
      (await workbench()).tier === null && await hit("view:button", "footer/primary") && !await hasText("Standard"));
    await studioTool("workbench", { op: "refresh" });
    await click("global:return");
    await open(pluginSession);
    const wheelPlugin = async () => {
      const [x, y] = center(await hit("inspector:bg"));
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x, y, deltaX: 0, deltaY: 18000 });
      await waitFrames();
    };
    await click("topbar:cmdk");
    await cdp.send("Input.insertText", { text: "Devices" });
    await click("view:page", "home-assistant/devices");
    await until("room list", () => hasText("Front Door"));
    await shot("home-devices");
    await click("view:button", 's0/0/key:"lock.front_door"');
    await until("the device detail opens", () => hit("view:button", "s0/a0"));
    await click("view:back");
    await until("Back restores the device list", () => hit("view:button", 's0/0/key:"lock.front_door"'));
    await click("view:button", 's0/0/key:"lock.front_door"');
    await click("view:button", "s0/a0");
    await until("lock confirmation", () => hit("view:confirm"));
    await click("view:cancel");
    await until("Cancel closes confirmation and leaves the lock locked", async () =>
      !await hit("view:confirm") && await hasText("Locked"));
    await click("view:button", "s0/a0");
    await until("lock confirmation", () => hasText("Unlock Front Door?"));
    check(await hasText("lock always asks") && await hasText("Locked"), "lock confirmation keeps the device state and names its policy");
    await shot("home-lock-confirmation");
    await key("Enter", "Enter", 13, mod);
    await until("lock state arrived", () => hasText("Unlocked"));
    await pluginTab("home-assistant/events");
    const home = await api(`${pluginPath("home-assistant")}/view-state`);
    check(home.recent_records.events.length === 64, "Home Assistant exposes the latest 64 events");
    await wheelPlugin();
    await until("event list limit message", () => hasText("Showing the latest 64"));
    await shot("home-latest-events");
    await click("topbar:cmdk");
    await cdp.send("Input.insertText", { text: "Mix" });
    await click("view:page", "recordings/mix");
    await evaluate(`(() => {
      const original = window.fetch;
      const path = ${JSON.stringify(`${pluginPath("recordings")}/ui-call`)};
      window.fetch = (input, init) => {
        const url = new URL(typeof input === "string" ? input : input.url, location.href);
        if (url.pathname === path && typeof init?.body === "string" &&
            JSON.parse(init.body).tool === "recordings.find") {
          window.fetch = original;
          return Promise.resolve(new Response('{"error":{"message":"Recording query unavailable"}}', { status: 503 }));
        }
        return original(input, init);
      };
    })()`);
    await click("view:picker", "s0/0");
    await click("view:picker_retry", "s0/0/picker");
    await until("Retry restores the recording options", async () =>
      await hasText("Field recorder") && await hasText("Room tone") && !await hit("view:picker_retry"));
    await click("view:picker_group", "Inside");
    await until("Inside shows only indoor recordings", async () => await hasText("Room tone") && !await hasText("Field recorder"));
    await click("view:picker_group", "");
    await until("All restores both recording groups", async () => await hasText("Field recorder") && await hasText("Room tone"));
    await click("view:picker_search", "s0/0");
    await cdp.send("Input.insertText", { text: "room" });
    await until("the search narrows the list", async () => await hasText("Room tone") && !await hasText("Field recorder"));
    await click("view:picker_pick", "s0/0/picker/0");
    await until("the pick closes the picker and adds the recording", async () => await hasText("Added Room tone") && !await hit("view:picker_close"));
    await pluginTab("recordings/takes");
    const [cellX, cellY] = center(await until("the gallery shows its cells", () => hit("view:media_cell", "s0/0/row/Room tone")));
    for (const type of ["mousePressed", "mouseReleased"])
      await cdp.send("Input.dispatchMouseEvent", { type, button: "left", clickCount: 1, x: cellX, y: cellY, modifiers: mod });
    await until("a click with the primary modifier selects the cell", () => hasText("1 selected"));
    await move(...center(await hit("view:media_cell", "s0/0/row/Field recorder")));
    await click("view:query_select", "s0/0/row/Field recorder");
    const bar = await until("the checkbox adds the other cell", async () => await hasText("2 selected") && hit("view:selection_bar"));
    await clickAt(bar.rect.x + 4, bar.rect.y + 4);
    check(await hasText("2 selected"), "a click beside the batch buttons keeps the selection");
    const wipe = await until("the stage compares both images", async () => (await hits()).find(h => h.action === "view:stage_button" && h.payload.endsWith("/wipe")));
    await click("view:stage_button", wipe.payload);
    await until("Wipe offers the grid", () => hasText("Grid"));
    await click("view:button", "s0/0/selection/0");
    await until("Join receives the rows in list order and keeps them selected", async () =>
      await hasText("Joined Field recorder") && await hasText("2 selected"));
    await click("view:query_clear", "s0/0");
    await until("Clear removes the selection and its bar", async () =>
      !await hasText("2 selected") && !await hit("view:selection_bar"));
    await pluginTab("recordings/notes");
    await until("Take notes starts collapsed", async () => await hit("view:fold") && !await hit("view:edit"));
    await click("view:fold");
    await click("view:edit", "s0/0");
    await cdp.send("Input.insertText", { text: "Keep this take" });
    await key("Enter", "Enter", 13);
    await until("the edited note is shown", () => hasText("Saved note: Keep this take"));
    await click("view:image", sentBlob.content_hash);
    await until("the recording image opens in the viewer", () => hit("viewer:image"));
    await key("Escape", "Escape", 27);
    await until("the recording image viewer closes", async () => !await hit("viewer:close") && !await hit("viewer:closing"));
    await click("view:fold");
    await until("folding Take notes hides the editor and note", async () =>
      !await hit("view:edit") && !await hasText("Saved note: Keep this take"));
    check(await evaluate("document.querySelectorAll('iframe').length === 0"), "reference plugins use zero iframes");

    const { identifier: coldStudioFixture } = await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        const original = window.fetch;
        const ready = Promise.withResolvers();
        const viewState = ${JSON.stringify(studio + "/view-state")};
        const uiCall = ${JSON.stringify(studio + "/ui-call")};
        window.vfColdStudio = { reads: 0, running: false, onlineQuery: false, ready: ready.resolve };
        window.fetch = async (input, options) => {
          const path = new URL(typeof input === "string" ? input : input.url, location.href).pathname;
          if (path === uiCall && vfColdStudio.running) vfColdStudio.onlineQuery = true;
          const response = await original(input, options);
          if (path !== viewState || !response.ok) return response;
          if (++vfColdStudio.reads === 1) {
            const state = await response.json();
            return Response.json({ ...state, service_health: { state: "starting" }, active_tasks: [] });
          }
          await ready.promise;
          vfColdStudio.running = (await response.clone().json()).service_health.state === "running";
          return response;
        };
      })()`,
    });
    await navigate("/?page=image-studio%2Fgallery");
    await cdp.send("Page.removeScriptToEvaluateOnNewDocument", { identifier: coldStudioFixture });
    await until("the Gallery deep link shows its starting service", () => hasText("Starting service"));
    await evaluate("vfColdStudio.ready()");
    await until("the Gallery deep link rereads health and comes online", async () =>
      await evaluate("vfColdStudio.onlineQuery && vfObserved.snapshotLoads === 0") && !await hasText("Starting service"));
    await galleryCell(1);
    log("PASS the sessionless Gallery deep link recovers from starting service and shows its images");

    // Every image has its own color, so a cell with a placeholder or another image fails.
    const swatches = Array.from({ length: 96 }, (_, n) => [53, 97, 151].map(step => 30 + (n + 1) * step % 200));
    const swatchHashes = await evaluate(`Promise.all(${JSON.stringify(swatches.map(rgb => solidPng(rgb).toString("base64")))}
      .map(async png => {
        const body = Uint8Array.from(atob(png), char => char.charCodeAt(0));
        const reply = await fetch("/blob", { method: "POST", headers: { "content-type": "image/png" }, body });
        return (await reply.json()).hash;
      }))`);
    assert.equal(new Set(swatchHashes).size, swatches.length, "each swatch is stored under its own hash");
    const { identifier: swatchFixture } = await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        const original = window.fetch;
        window.vfSwatches = { fresh: [] };
        let known, template;
        window.fetch = async (input, options) => {
          const response = await original(input, options);
          const path = new URL(typeof input === "string" ? input : input.url, location.href).pathname;
          if (path !== ${JSON.stringify(studio + "/ui-call")} || !response.ok || JSON.parse(options.body).args?.op !== "gallery") return response;
          const reply = await response.json();
          const page = typeof reply.content === "string" ? JSON.parse(reply.content) : reply.content;
          // Images made after the page opened come first, as the service lists them. Every image has
          // the same shape, so a row always holds the same number of them.
          known ??= new Set(page.items.map(({ ref }) => ref));
          template ??= page.items[0];
          const fresh = page.items.filter(({ ref }) => !known.has(ref)).map(item => ({ ...item, width: 2, height: 2 }));
          vfSwatches.fresh = fresh.map(({ ref }) => ref);
          const swatches = ${JSON.stringify(swatchHashes)}.map((hash, index) => {
            const ordinal = 2000 - index;
            const ref = "#" + ordinal;
            return { ...template, id: ref, key: ref, ref, label: ref, ordinal, hash, width: 2, height: 2 };
          });
          const items = [...fresh, ...swatches];
          return Response.json({ ...reply, content: { ...page, items, total: items.length, next_cursor: null, has_more: false } });
        };
      })()`,
    });
    await navigate("/?page=image-studio%2Fgallery");
    await cdp.send("Page.removeScriptToEvaluateOnNewDocument", { identifier: swatchFixture });
    const allImagesDrawn = async (place, distinct, ready = () => true) => {
      const { cells, samples, ...stats } = await until(`Gallery ${place}: every image on the screen is drawn`, async () => {
        const seen = await evaluate(`(() => {
          if (!vfObserved.frame || vfObserved.pendingHttp !== 0) return null;
          const stats = vfSceneImageStats();
          const context = document.getElementById("vf-layer-content").getContext("2d");
          const samples = [stats.cells[0], stats.cells[16], stats.cells.at(-1)].filter(Boolean).map(({ hash, x, y }) => ({ hash,
            rgb: [...context.getImageData(Math.round(x * devicePixelRatio), Math.round(y * devicePixelRatio), 1, 1).data.slice(0, 3)] }));
          return { ...stats, samples };
        })()`);
        return seen && seen.on_screen > 16 && seen.drawn_on_screen === seen.on_screen && seen.distinct_on_screen >= distinct &&
          seen.samples.every(({ hash, rgb }) => String(rgb) === String(swatches[swatchHashes.indexOf(hash)])) && ready(seen.cells) && seen;
      });
      await shot(`studio-gallery-many-${place}`);
      log(`PASS Gallery ${place}: every image on the screen is drawn ${JSON.stringify(stats)}`);
      return cells;
    };
    const [topCell] = await allImagesDrawn("top", 24);
    // Scrolls until the date header covers part of the sixth row.
    await until("the sixth row scrolls under the date header", async () => {
      // An armed timer means the last wheel still moves the page.
      const y = await evaluate(`new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(
        vfObserved.frame.next_timer_ms != null ? null : (vfObserved.frame.scene.commands.find(({ op, hash }) =>
          op === "image" && hash === ${JSON.stringify(swatchHashes[35])})?.rect.y ?? 900)))))`);
      if (y === null) return false;
      if (Math.abs(y - 4) < 30) return true;
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: topCell.x, y: 500, deltaX: 0, deltaY: y - 4 });
      return false;
    });
    const [deepCell] = await allImagesDrawn("deep", 20, ([{ rect }]) => rect.y < 44 && rect.y + rect.h > 76);
    // The first image on the screen holds the scroll position when images arrive above it.
    const deepRef = `/row/#${2000 - swatchHashes.indexOf(deepCell.hash)}`;
    const deepHit = action => hits().then(rows => rows.find(h => h.action === action && h.payload.endsWith(deepRef)));
    await move(deepCell.x, deepCell.rect.y + deepCell.rect.h - 8);
    const deepSelect = await until("the deep image shows its selection control", () => deepHit("view:query_select"));
    await click(deepSelect.action, deepSelect.payload);
    await until("the deep image is selected", () => hasText("1 selected"));
    await move(5, 5);
    check((await waitIdleFrames("deep Gallery selection")).nextTimer === null, "the deep Gallery schedules no polling timer");
    const deepBefore = await deepHit("view:media_cell");
    const deepReads = await viewStateReads();
    check(deepReads > 0 && await evaluate("vfSwatches.fresh.length") === 0, "the deep Gallery is open without new images");
    // One new image for each column moves every older image down by a whole row, unless the page scrolls with them.
    const columns = (await hits()).filter(h => h.action === "view:media_cell" && h.rect.y === deepBefore.rect.y).length;
    assert(columns > 1, "the deep image shares its row");
    const [newest] = await api(imageReceipts);
    const deepTask = await api(`${studio}/tasks`, { op_id: "ext-gallery-deep", tool: "studio.generate",
      args: { recipe: "harbor", params: { count: columns } } });
    assert(deepTask.task_id, "the external task starts");
    const committed = await until("the external task commits its images", () => after(newest));
    const freshRefs = committed.attachments.map(({ meta }) => `#${meta.ordinal}`).sort();
    assert.equal(freshRefs.length, columns);
    await until("the event stream refreshes the deep Gallery", () =>
      evaluate(`JSON.stringify([...vfSwatches.fresh].sort()) === ${JSON.stringify(JSON.stringify(freshRefs))}`));
    check((await waitIdleFrames("deep Gallery refresh")).nextTimer === null, "the refreshed deep Gallery schedules no polling timer");
    const deepAfter = await deepHit("view:media_cell");
    const drift = deepAfter ? Math.abs(deepAfter.rect.y - deepBefore.rect.y) : Infinity;
    check(deepAfter?.rect.x === deepBefore.rect.x && drift <= 1, `a new row of ${columns} images above moves the selected image by ${drift}px`);
    check(await hasText("1 selected") && Boolean(await deepHit("view:query_select")), "the refresh keeps the deep image selected");
    check(await viewStateReads() === deepReads, "the deep Gallery refreshes without a view-state read");
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: topCell.x, y: 500, deltaX: 0, deltaY: -18000 });
    await until("the new images lead the Gallery", async () => {
      const leading = (await hits()).filter(h => h.action === "view:media_cell").slice(0, columns);
      return leading.length === columns && leading.every(h => freshRefs.some(ref => h.payload.endsWith(`/row/${ref}`)));
    });

    // Parallel streaming tool calls auto-expand with live summaries and byte counters, then settle cleanly.
    const streamToolsSession = await api("/v1/sessions", { cwd: workspace });
    await open(streamToolsSession);
    await sendPrompt("STREAM_TOOLS");
    const streamedTexts = await until("four streaming tool rows render live", async () => {
      const seen = await texts();
      const hasAll = seen.includes("fixture.txt")
        && seen.includes("before")
        && seen.includes("stream_probe")
        && seen.some(t => /^\d+(?:\.\d+)?\s*(?:B|KB)$/.test(t));
      return hasAll ? seen : null;
    }, 15_000);
    check(streamedTexts.includes("stream_probe"), "parallel streaming tool rows auto-expand with partial summaries and byte count");
    await shot("streaming-parallel-tools");
    state.streamToolsGate.resolve();
    await until("streaming tool turn settles", async () => {
      const snap = await api(`/v1/sessions/${streamToolsSession.session}/branches/${streamToolsSession.branch}`);
      return !snap.run && snap.nodes.some(n => n.kind === "assistant" && n.body.includes("STREAM_TOOLS_DONE"));
    }, 20_000);
    await until("settled streaming batch folds back", async () => {
      const seen = await texts();
      return seen.some(t => t.includes("STREAM_TOOLS_DONE")) && !seen.includes("stream_probe");
    }, 10_000);
    log("PASS parallel streaming tool calls render live, transition without flicker, and fold on settle");

    check(state.consoleErrors.length === 0, `console.error ${state.consoleErrors.length}: ${JSON.stringify(state.consoleErrors.slice(0, 5))}`);
    check(state.pageErrors.length === 0, `pageerror ${state.pageErrors.length}: ${JSON.stringify(state.pageErrors.slice(0, 5))}`);
    check(state.mockErrors.length === 0, `mock errors ${state.mockErrors.length}: ${JSON.stringify(state.mockErrors.slice(0, 5))}`);
    log(`hit actions ${JSON.stringify([...new Set((await hits()).map(h => h.action))])}`);
  } catch (error) {
    log(`ERROR ${error.stack}`);
    log(`requests ${state.requests.length} mock ${JSON.stringify(state.mockErrors)}`);
    log(`console ${JSON.stringify(state.consoleErrors.slice(0, 8))} page ${JSON.stringify(state.pageErrors.slice(0, 8))}`);
    log(`server ${server?.output.slice(-3000)}`);
    failures.push(String(error));
  } finally {
    if (values.report) await writeFile(values.report, report.join("\n") + "\n");
    await openFile(slowGate, fsConstants.O_WRONLY | fsConstants.O_NONBLOCK).then(fh => fh.close()).catch(() => {});
    await Promise.allSettled([closeChrome(chrome, cdp), stop(server)]);
    if (mock.listening) {
      mock.closeAllConnections();
      await new Promise(done => mock.close(done));
    }
    await rm(tmp, { recursive: true, force: true });
  }
  if (failures.length) {
    console.error(`${failures.length} checks failed`);
    process.exitCode = 1;
  }
}

await main();
