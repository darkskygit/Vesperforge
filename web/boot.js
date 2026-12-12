import init, { WasmClient } from "./pkg/vf_web.js";

const canvas = document.getElementById("vf-stage");
const ctx = canvas.getContext("2d");
const textarea = document.getElementById("vf-composer");
const surfacesRoot = document.getElementById("vf-surfaces");
const liveRegion = document.getElementById("vf-live-region");
const bootRing0 = document.getElementById("vf-boot-ring0");
const bootStatus = document.getElementById("vf-boot-status");

const params = new URLSearchParams(window.location.search);
const safeMode = params.get("safe") === "1";
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
const macKeyboard = navigator.platform.includes("Mac");

let client = null;
let eventSource = null;
let addressLoad = null;
let addressGeneration = 0;
let reconnectTimer = null;
let frameTimer = null;
let reconnectSeconds = 1;
let scheduledWidthCorrection = null;
let imeComposing = false;
let securityDialogOpen = false;
const MAX_IFRAME_QUEUE = 64;
const surfaceFrames = new Map();
const measuredKeys = new Set();

function createInstanceOpPrefix() {
  if (globalThis.crypto && typeof globalThis.crypto.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  if (globalThis.crypto && typeof globalThis.crypto.getRandomValues === "function") {
    const bytes = new Uint8Array(16);
    globalThis.crypto.getRandomValues(bytes);
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}

const instanceOpPrefix = createInstanceOpPrefix();

// Wasm exports a `u64` as a `BigInt`, which `JSON.stringify` refuses. Every request body goes
// through this so a revision or a cursor is always written as a JSON integer.
function jsonBody(value) {
  return JSON.stringify(value, (_key, v) => (typeof v === "bigint" ? Number(v) : v));
}

console.assert(jsonBody({ rev: 7n, nested: [1n] }) === '{"rev":7,"nested":[1]}', "jsonBody must write BigInt as a number");

function localClock() {
  const offsetMs = -new Date().getTimezoneOffset() * 60000;
  return { localMs: Date.now() + offsetMs, offsetMs };
}

function recoveryUrl(session, branch) {
  const url = new URL("/recovery", window.location.origin);
  if (session) url.searchParams.set("session", session);
  if (session && branch) url.searchParams.set("branch", branch);
  return url.pathname + url.search;
}

const bootRecovery = bootRing0?.querySelector('a[href="/recovery"]');
if (bootRecovery) bootRecovery.href = recoveryUrl(params.get("session"), params.get("branch") || "main");

function syncUrlLocation(sessionUid, branchId) {
  if (bootRecovery) bootRecovery.href = recoveryUrl(sessionUid, branchId);
  if (!window.history || typeof window.history.replaceState !== "function") return;
  const url = new URL(window.location.href);
  if (sessionUid) {
    url.searchParams.set("session", sessionUid);
  }
  if (branchId && branchId !== "main") {
    url.searchParams.set("branch", branchId);
  } else {
    url.searchParams.delete("branch");
  }
  window.history.replaceState(null, "", `${url.pathname}${url.search}${url.hash}`);
}

function isSafeSurfaceEntrypoint(ep) {
  if (typeof ep !== "string" || ep.length === 0 || ep.length > 512) return false;
  if (/[\x00-\x1f\x7f]/.test(ep)) return false;
  if (
    ep.startsWith("/v1/") ||
    ep.startsWith("/blob") ||
    ep.startsWith("/recovery") ||
    ep.includes(":") ||
    ep.includes("//") ||
    ep.includes("..") ||
    ep.includes("?") ||
    ep.includes("#") ||
    ep.includes("\\")
  ) {
    return false;
  }
  if (!ep.startsWith("/plugins/")) return false;
  const rest = ep.slice("/plugins/".length);
  const idx = rest.indexOf("/surfaces/");
  return idx > 0 && !rest.slice(0, idx).includes("/") && rest.slice(idx + "/surfaces/".length).length > 0;
}

function scheduleRender(widthCorrection = false) {
  if (!client) return;
  if (scheduledWidthCorrection !== null) {
    scheduledWidthCorrection &&= widthCorrection;
    return;
  }
  scheduledWidthCorrection = widthCorrection;
  window.requestAnimationFrame(() => {
    const widthCorrection = scheduledWidthCorrection;
    scheduledWidthCorrection = null;
    renderFrame(widthCorrection);
  });
}

function renderFrame(widthCorrection) {
  if (!client || !ctx) return;
  const w = window.innerWidth;
  const h = window.innerHeight;
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }

  let frame;
  try {
    client.set_now_ms(Math.floor(performance.now()));
    const clock = localClock();
    client.set_local_clock_ms(clock.localMs, clock.offsetMs);
    const rawFrame = client.render_frame_json(w, h, dpr);
    frame = JSON.parse(rawFrame);
  } catch (err) {
    console.error("render_frame failed", err);
    return;
  }
  document.title = frame.title || "VF Harness";
  securityDialogOpen = Boolean(frame.security_dialog_open);
  if (liveRegion && typeof frame.live_announcement === "string" && frame.live_announcement.length > 0) {
    liveRegion.textContent = "";
    liveRegion.textContent = frame.live_announcement;
  }
  window.clearTimeout(frameTimer);
  frameTimer = null;
  if (typeof frame.next_timer_ms === "number" && frame.next_timer_ms > 0) {
    frameTimer = window.setTimeout(() => {
      frameTimer = null;
      dispatchAndExecute({ type: "tick", now_ms: Math.floor(performance.now()) });
    }, frame.next_timer_ms);
  }

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const missingWidths = [];
  for (const cmd of frame.scene.commands) {
    drawCommand(ctx, cmd, missingWidths);
  }
  ctx.restore();

  if (missingWidths.length > 0) {
    try {
      client.set_measured_widths_json(jsonBody(missingWidths));
      if (!widthCorrection) scheduleRender(true);
    } catch (_) {}
  }

  canvas.style.cursor = frame.scene.cursor || "default";
  syncDomAnchors(frame);
  for (const intent of frame.intents || []) {
    executeIntent(intent).catch((err) => console.error("frame intent failed", err));
  }
}

function drawRoundedRect(c, rect, radius) {
  const r = Math.min(radius, rect.w * 0.5, rect.h * 0.5);
  c.beginPath();
  if (r <= 0) {
    c.rect(rect.x, rect.y, rect.w, rect.h);
  } else {
    c.roundRect(rect.x, rect.y, rect.w, rect.h, r);
  }
}

function drawCommand(c, cmd, missingWidths) {
  switch (cmd.op) {
    case "push_clip":
      c.save();
      c.beginPath();
      c.rect(cmd.rect.x, cmd.rect.y, cmd.rect.w, cmd.rect.h);
      c.clip();
      break;
    case "pop_clip":
      c.restore();
      break;
    case "fill_rect":
      c.fillStyle = cmd.color;
      drawRoundedRect(c, cmd.rect, cmd.radius);
      c.fill();
      break;
    case "stroke_rect":
      c.save();
      c.strokeStyle = cmd.color;
      c.lineWidth = cmd.width;
      if (cmd.dashed) c.setLineDash([4, 3]);
      drawRoundedRect(c, cmd.rect, cmd.radius);
      c.stroke();
      c.restore();
      break;
    case "line":
      c.strokeStyle = cmd.color;
      c.lineWidth = cmd.width;
      c.beginPath();
      c.moveTo(cmd.x1, cmd.y1);
      c.lineTo(cmd.x2, cmd.y2);
      c.stroke();
      break;
    case "text": {
      const fam = cmd.mono
        ? 'ui-monospace, "SF Mono", Menlo, Consolas, monospace'
        : 'system-ui, -apple-system, "Segoe UI", sans-serif';
      const style = cmd.italic ? "italic " : "";
      c.font = `${style}${cmd.weight} ${cmd.size}px ${fam}`;
      c.fillStyle = cmd.color;
      c.textBaseline = "top";
      if (cmd.max_width != null) {
        c.fillText(cmd.text, cmd.x, cmd.y, cmd.max_width);
      } else {
        c.fillText(cmd.text, cmd.x, cmd.y);
      }
      if (missingWidths.length < 64 && cmd.text.length > 0 && cmd.text.length < 120) {
        const key = `${cmd.size}|${cmd.mono ? 1 : 0}|${cmd.text}`;
        if (!measuredKeys.has(key)) {
          if (measuredKeys.size >= 2048) {
            measuredKeys.clear();
          }
          measuredKeys.add(key);
          missingWidths.push({
            text: cmd.text,
            size_px: cmd.size,
            mono: cmd.mono,
            width: c.measureText(cmd.text).width,
          });
        }
      }
      break;
    }
    case "spinner": {
      c.save();
      c.strokeStyle = cmd.color;
      c.lineWidth = 1.5;
      const start = (cmd.phase_deg * Math.PI) / 180;
      c.beginPath();
      c.arc(cmd.cx, cmd.cy, cmd.radius, start, start + Math.PI * 1.4);
      c.stroke();
      c.restore();
      break;
    }
  }
}

function deliverToSurfaceEntry(entry, msg) {
  if (!entry) return;
  if (securityDialogOpen || !entry.port) {
    if (entry.queue.length >= MAX_IFRAME_QUEUE) {
      entry.queue.shift();
      entry.overflowed = true;
    }
    entry.queue.push(msg);
    return;
  }
  entry.port.postMessage(msg);
}

function flushSurfaceQueue(entry) {
  if (!entry || !entry.port || securityDialogOpen) return;
  if (entry.overflowed) {
    entry.port.postMessage({ kind: "resync" });
  }
  while (entry.queue.length > 0) {
    entry.port.postMessage(entry.queue.shift());
  }
  entry.overflowed = false;
}

function extractPluginIdFromEntrypoint(ep) {
  const prefix = "/plugins/";
  if (!ep.startsWith(prefix)) return "";
  const rest = ep.slice(prefix.length);
  const idx = rest.indexOf("/surfaces/");
  return idx > 0 ? rest.slice(0, idx) : "";
}

function syncDomAnchors(frame) {
  let composerAnchor = null;
  const activeSurfaceIds = new Set();

  for (const anchor of frame.scene.dom_anchors) {
    if (anchor.kind.kind === "composer_textarea") {
      composerAnchor = anchor;
    } else if (anchor.kind.kind === "surface_iframe") {
      const ep = anchor.kind.entrypoint;
      if (!isSafeSurfaceEntrypoint(ep)) continue;
      const top = Math.max(28, anchor.rect.y);
      const bottom = anchor.rect.y + anchor.rect.h;
      const height = Math.max(0, bottom - top);
      const visible = anchor.visible && !securityDialogOpen && anchor.rect.w > 0 && height >= 16;

      activeSurfaceIds.add(anchor.id);
      const url = new URL(ep, window.location.origin);
      const session = client.active_session_uid();
      if (session) url.searchParams.set("session", session);
      let entry = surfaceFrames.get(anchor.id);
      if (entry && entry.iframe.src !== url.href) {
        entry.port?.close();
        entry.iframe.remove();
        surfaceFrames.delete(anchor.id);
        entry = null;
      }
      if (!entry && visible) {
        const iframe = document.createElement("iframe");
        iframe.className = "vf-surface-frame";
        iframe.setAttribute("sandbox", "allow-scripts");
        iframe.referrerPolicy = "no-referrer";
        iframe.src = url.href;
        entry = {
          iframe,
          surfaceId: anchor.kind.surface_id || "",
          pluginId: extractPluginIdFromEntrypoint(ep),
          port: null,
          queue: [],
          overflowed: false,
        };
        iframe.addEventListener("load", () => {
          if (!iframe.contentWindow) return;
          entry.port?.close();
          const channel = new MessageChannel();
          entry.port = channel.port1;
          channel.port1.start();
          iframe.contentWindow.postMessage({ kind: "vf:init_port" }, "*", [channel.port2]);
          flushSurfaceQueue(entry);
        });
        surfacesRoot.appendChild(iframe);
        surfaceFrames.set(anchor.id, entry);
      }
      if (entry) {
        const iframe = entry.iframe;
        iframe.style.display = visible ? "block" : "none";
        iframe.style.left = `${anchor.rect.x}px`;
        iframe.style.top = `${top}px`;
        iframe.style.width = `${anchor.rect.w}px`;
        iframe.style.height = `${height}px`;
        const isInert = Boolean(anchor.inert) || securityDialogOpen;
        iframe.style.pointerEvents = isInert ? "none" : "auto";
        iframe.inert = isInert;
        if (isInert) {
          iframe.setAttribute("inert", "");
        } else {
          iframe.removeAttribute("inert");
        }
        if (!securityDialogOpen) {
          flushSurfaceQueue(entry);
        }
      }
    }
  }

  for (const [id, entry] of surfaceFrames.entries()) {
    if (!activeSurfaceIds.has(id)) {
      if (entry.port && entry.port.close) {
        entry.port.close();
      }
      entry.iframe.remove();
      surfaceFrames.delete(id);
    }
  }

  if (composerAnchor && composerAnchor.visible && !frame.composer_disabled) {
    const top = Math.max(28, composerAnchor.rect.y);
    const height = Math.max(0, composerAnchor.rect.y + composerAnchor.rect.h - top);
    if (height >= 16) {
      textarea.style.display = "block";
      textarea.style.left = `${composerAnchor.rect.x}px`;
      textarea.style.top = `${top}px`;
      textarea.style.width = `${composerAnchor.rect.w}px`;
      textarea.style.height = `${height}px`;
      textarea.style.color = frame.composer_theme.foreground;
      textarea.style.fontFamily = frame.composer_theme.font_sans;
      textarea.style.fontSize = `${frame.composer_theme.font_size_px}px`;
      textarea.style.lineHeight = `${frame.composer_theme.line_height_px}px`;
      textarea.placeholder = frame.composer_placeholder;
      textarea.disabled = false;
      // During a layout move the textarea keeps its final rect and only its clip animates, so
      // the draft, caret, selection, undo stack and focus stay in place (section 14.5).
      const clip = frame.composer_clip;
      if (clip) {
        const t = Math.max(0, clip.y - top);
        const l = Math.max(0, clip.x - composerAnchor.rect.x);
        const b = Math.max(0, top + height - (clip.y + clip.h));
        const r = Math.max(0, composerAnchor.rect.x + composerAnchor.rect.w - (clip.x + clip.w));
        textarea.style.clipPath = `inset(${t}px ${r}px ${b}px ${l}px)`;
      } else {
        textarea.style.clipPath = "none";
      }
      if (!imeComposing && textarea.value !== frame.composer_text) {
        textarea.value = frame.composer_text;
      }
      return;
    }
  }
  textarea.disabled = true;
  textarea.style.display = "none";
}

async function dispatchAndExecute(uiEvent) {
  if (!client) return;
  let intents = [];
  try {
    client.set_now_ms(Math.floor(performance.now()));
    const rawIntents = client.dispatch_ui_event_json(jsonBody(uiEvent));
    intents = JSON.parse(rawIntents);
  } catch (err) {
    console.error("dispatch_ui_event failed", err);
    return;
  }
  scheduleRender();
  const generation = addressGeneration;
  for (const intent of intents) {
    await executeIntent(intent, generation);
  }
}

function branchPath(sessionUid, branchId) {
  return `/v1/sessions/${encodeURIComponent(sessionUid)}/branches/${encodeURIComponent(branchId || "main")}`;
}

function requireSignIn(generation) {
  if (!client || generation !== addressGeneration) return;
  closeEventStream();
  client.set_connection_error("Sign in through Recovery. Copy your draft first.");
  scheduleRender();
}

async function getText(url) {
  try {
    const res = await fetch(url);
    return { ok: res.ok, status: res.status, text: await res.text() };
  } catch (err) {
    return { ok: false, status: 0, text: jsonBody({ code: "transport", message: String(err) }) };
  }
}

function errorMessage(text, status) {
  try {
    const parsed = JSON.parse(text);
    if (parsed && parsed.message) return parsed.message;
  } catch (_) {}
  return status ? `HTTP ${status}` : "request failed";
}

// Sends a command whose answer a dedicated handler settles instead of the action response path.
async function sendSettledCommand(command, settle) {
  const generation = addressGeneration;
  const { status, data } = await postJsonWithStatus("/v1/commands", command);
  const ok = Boolean(data) && status >= 200 && status < 300 && !data.code && data.status !== "rejected";
  const body = data ? jsonBody(data) : jsonBody({ code: "transport", message: "Request failed" });
  try {
    settle(ok, body);
  } catch (err) {
    console.error("settle command failed", err);
  }
  if (status === 401) requireSignIn(generation);
  scheduleRender();
}

async function sendCommand(command) {
  const sentFrom = addressGeneration;
  const { status, data: resp } = await postJsonWithStatus("/v1/commands", command);
  if (client) {
    if (command && (command.type === "prompt" || command.type === "steer")) {
      const ok = Boolean(
        resp &&
          (status === 0 || (status >= 200 && status < 300)) &&
          !resp.code &&
          resp.status !== "rejected",
      );
      const retrySameOp =
        !ok &&
        (!resp ||
          status === 0 ||
          status >= 500 ||
          resp.code === "internal" ||
          /^http_5\d\d$/.test(resp.code || ""));
      const message = !resp
        ? "Request failed"
        : resp.message || (resp.code ? `Request failed (${resp.code})` : "");
      try {
        client.handle_prompt_response_json(
          jsonBody({
            op_id: command.op || "",
            ok,
            retry_same_op: retrySameOp,
            message,
          }),
        );
        scheduleRender();
      } catch (err) {
        console.error("handle_prompt_response failed", err);
      }
      if (status === 401) requireSignIn(sentFrom);
      return resp;
    }
    const effective = resp || {
      status: "rejected",
      code: "transport",
      message: "Request failed",
    };
    try {
      client.handle_action_response_json(jsonBody(effective));
      if (sentFrom === addressGeneration && !addressLoad && effective.status === "stale_view" && command.addr &&
          command.addr.session === client.active_session_uid() &&
          command.addr.branch === client.active_branch_id()) {
        await loadBranchSnapshot(command.addr.session, command.addr.branch);
      }
      scheduleRender();
    } catch (err) {
      console.error("handle_action_response failed", err);
    }
  }
  if (status === 401) requireSignIn(sentFrom);
  return resp;
}

async function loadBranchSnapshot(sessionUid, branchId) {
  if (!client || !sessionUid) return false;
  const branch = branchId || "main";
  addressLoad?.abort();
  const load = new AbortController();
  addressLoad = load;
  addressGeneration += 1;
  closeEventStream();
  client.begin_address_load();
  client.set_connection_reconnecting(1);
  scheduleRender();
  try {
    const resp = await fetch(
      `/v1/sessions/${encodeURIComponent(sessionUid)}/branches/${encodeURIComponent(branch)}`,
      { signal: load.signal },
    );
    if (addressLoad !== load) return false;
    if (resp.ok) {
      const snapText = await resp.text();
      if (addressLoad !== load) return false;
      const snap = JSON.parse(snapText);
      if (snap.addr?.session !== sessionUid || snap.addr?.branch !== branch) {
        throw new Error("Snapshot address did not match the selected branch");
      }
      const snapshotLastSeq = Math.max(0, Math.floor(Number(snap.last_seq) || 0));
      client.load_snapshot_json(snapText);
      const uid = client.active_session_uid() || sessionUid;
      const bid = client.active_branch_id() || branch;
      syncUrlLocation(uid, bid);
      connectEventStream(uid, bid, snapshotLastSeq);
      scheduleRender();
      return true;
    }
    if (resp.status === 401) {
      requireSignIn(addressGeneration);
    } else {
      client.set_connection_error(`HTTP ${resp.status}`);
    }
  } catch (err) {
    if (addressLoad !== load) return false;
    console.error("loadBranchSnapshot failed", err);
    client.set_connection_error(String(err));
  } finally {
    if (addressLoad === load) addressLoad = null;
  }
  scheduleRender();
  return false;
}

async function executeIntent(intent, intentGeneration = addressGeneration) {
  const activeSid = client ? client.active_session_uid() : "";
  const activeBid = client ? client.active_branch_id() : "main";

  switch (intent.kind) {
    case "focus_composer":
      requestAnimationFrame(() => {
        if (!textarea.disabled && !securityDialogOpen) textarea.focus({ preventScroll: true });
      });
      break;
    case "navigate_url":
      if (typeof intent.url === "string" && /^\/(?![\/\\])/.test(intent.url)) {
        const target = new URL(intent.url, window.location.origin);
        if (target.pathname === "/recovery") {
          window.location.assign(recoveryUrl(activeSid, activeBid));
        } else if (target.pathname === "/") {
          const current = new URL(window.location.href);
          for (const [k, v] of current.searchParams.entries()) {
            if (k !== "safe" && !target.searchParams.has(k)) {
              target.searchParams.set(k, v);
            }
          }
          window.location.assign(`${target.pathname}${target.search}${target.hash}`);
        } else {
          window.location.assign(intent.url);
        }
      }
      break;
    case "open_target":
      if (intent.target_kind === "url" && typeof intent.target === "string") {
        try {
          const u = new URL(intent.target);
          if (u.protocol === "https:" || u.protocol === "http:") {
            window.open(u.href, "_blank", "noopener,noreferrer");
          }
        } catch (_) {}
      }
      break;
    case "copy_text":
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(intent.text).catch(() => {});
      }
      break;
    case "send_message":
    case "resume_turn": {
      const content = [];
      if (intent.text) {
        content.push({ type: "text", text: intent.text });
      }
      for (const blob of intent.attachment_blobs || []) {
        if (blob && blob.hash) {
          content.push({
            type: "blob",
            hash: blob.hash,
            mime: blob.mime || "application/octet-stream",
          });
        }
      }
      const command = {
        addr: { session: intent.session_uid, branch: intent.branch_id },
        op: intent.op_id,
        content,
      };
      if (intent.kind === "resume_turn") {
        await sendCommand({ ...command, type: "steer", turn_key: intent.turn_key });
      } else {
        await sendCommand({ ...command, type: "prompt", expected_head: intent.head_node_id });
      }
      break;
    }
    case "stop_run":
      await sendCommand({
        type: "cancel",
        addr: { session: intent.session_uid, branch: intent.branch_id },
      });
      break;
    case "resolve_approval":
      await sendCommand({
        type: "resolve",
        approval: intent.approval,
        decision: intent.decision,
      });
      break;
    case "checkout_branch":
      await loadBranchSnapshot(intent.session_uid, intent.branch_id);
      break;
    case "fork_branch": {
      if (addressLoad || !client ||
          client.active_session_uid() !== intent.session_uid ||
          client.active_branch_id() !== intent.branch_id) break;
      const request = ++addressGeneration;
      const forkResp = await sendCommand({
        type: "fork",
        addr: { session: intent.session_uid, branch: intent.branch_id },
        op: intent.op_id,
        at: intent.node_id,
        name: intent.new_branch_name,
      });
      if (request === addressGeneration && forkResp?.branch && !forkResp.code) {
        await loadBranchSnapshot(intent.session_uid, forkResp.branch);
      }
      break;
    }
    case "move_head":
      await sendCommand({
        type: "move_head",
        addr: { session: intent.session_uid, branch: intent.branch_id },
        op: intent.op_id,
        to: intent.target_node_id,
        expected_rev: intent.expected_rev || 0,
      });
      break;
    case "host_command": {
      const command = intent.command;
      if (command?.type !== "action" || command.instance !== "host"
          || typeof command.action_id !== "string" || typeof command.op !== "string"
          || !Number.isSafeInteger(command.view_revision) || command.view_revision < 1) {
        break;
      }
      if (intentGeneration !== addressGeneration || addressLoad || !activeSid
          || command.addr?.session !== activeSid || command.addr?.branch !== activeBid) {
        client.set_connection_error("This action belongs to an earlier view. Refresh and try again.");
        scheduleRender();
        break;
      }
      await sendCommand(command);
      break;
    }
    case "stale_host_view":
      client.set_connection_error("This action needs a current view. Refresh and try again.");
      scheduleRender();
      break;
    case "set_stage_layout":
      await sendSettledCommand(
        {
          type: "set_stage_layout",
          addr: { session: intent.session_uid, branch: intent.branch_id },
          op: intent.op_id,
          layout: intent.layout,
        },
        (ok, body) => client.handle_stage_layout_response_json(intent.op_id, ok, body),
      );
      break;
    case "file_rollback":
      await sendSettledCommand(
        {
          type: "file_rollback",
          addr: { session: intent.session_uid, branch: intent.branch_id },
          op: intent.op_id,
          plan_id: intent.plan_id,
          plan_fp: intent.plan_fp,
          choices: intent.choices,
        },
        (ok, body) => client.handle_rollback_apply_response_json(intent.op_id, ok, body),
      );
      break;
    case "rollback_preflight":
    case "rollback_undo_preflight": {
      const query = new URLSearchParams();
      let route = "preflight";
      if (intent.kind === "rollback_preflight") {
        if (intent.anchor !== null && intent.anchor !== undefined) query.set("anchor", String(intent.anchor));
        query.set("tip", String(intent.tip));
      } else {
        route = "undo-preflight";
        query.set("record", String(intent.record));
      }
      const res = await getText(`${branchPath(intent.session_uid, intent.branch_id)}/rollback/${route}?${query}`);
      try {
        if (res.ok) {
          client.handle_rollback_plan_json(res.text);
        } else {
          client.handle_rollback_preflight_error(errorMessage(res.text, res.status));
        }
      } catch (err) {
        client.handle_rollback_preflight_error(String(err));
      }
      if (res.status === 401) requireSignIn(intentGeneration);
      scheduleRender();
      break;
    }
    case "rollback_diff": {
      const query = new URLSearchParams({
        plan: intent.plan_id,
        path: intent.path,
        from: intent.from,
        to: intent.to,
      });
      const res = await getText(`${branchPath(intent.session_uid, intent.branch_id)}/rollback/diff?${query}`);
      try {
        client.handle_rollback_diff_json(intent.path, intent.from, intent.to, res.ok, res.text);
      } catch (err) {
        console.error("rollback diff failed", err);
      }
      if (res.status === 401) requireSignIn(intentGeneration);
      scheduleRender();
      break;
    }
    case "fetch_compare_snapshot": {
      const res = await getText(branchPath(intent.session_uid, intent.branch_id));
      try {
        if (res.ok) {
          client.load_compare_snapshot_json(res.text);
        } else {
          client.handle_compare_snapshot_error(intent.branch_id, errorMessage(res.text, res.status));
        }
      } catch (err) {
        client.handle_compare_snapshot_error(intent.branch_id, String(err));
      }
      if (res.status === 401) requireSignIn(intentGeneration);
      scheduleRender();
      break;
    }
    case "download_blob":
      if (typeof intent.hash === "string" && /^[0-9a-zA-Z_-]+$/.test(intent.hash)) {
        const link = document.createElement("a");
        link.href = `/blob/${encodeURIComponent(intent.hash)}`;
        link.download = intent.file_name || intent.hash;
        link.rel = "noopener";
        document.body.appendChild(link);
        link.click();
        link.remove();
      }
      break;
    case "dispatch_action":
      if (intent.instance === "host") break;
      await sendCommand({
        type: "action",
        addr: { session: activeSid, branch: activeBid },
        op: intent.op_id,
        instance: intent.instance,
        view_revision: intent.view_revision,
        action_id: intent.action_id,
        input: intent.input,
      });
      break;
  }
}

async function postJsonWithStatus(url, body) {
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: jsonBody(body),
    });
    const text = await res.text();
    if (!res.ok) {
      if (text) {
        try {
          const parsed = JSON.parse(text);
          if (parsed && typeof parsed === "object" && (parsed.code || parsed.message || parsed.status)) {
            return { status: res.status, data: parsed };
          }
        } catch (_) {}
      }
      return {
        status: res.status,
        data: {
          status: "rejected",
          code: `http_${res.status}`,
          message: `HTTP ${res.status}`,
        },
      };
    }
    return { status: res.status, data: text ? JSON.parse(text) : null };
  } catch (err) {
    console.error("postJson failed", url, err);
    return { status: 0, data: null };
  }
}

function closeEventStream() {
  window.clearTimeout(reconnectTimer);
  reconnectTimer = null;
  eventSource?.close();
  eventSource = null;
}

function connectEventStream(sessionUid, branchId, minAfter = 0) {
  closeEventStream();
  const branch = branchId || "main";
  const clientSeq = client ? Number(client.last_seq()) : 0;
  const after = clientSeq > 0 ? clientSeq : minAfter;
  const url = `/v1/sessions/${encodeURIComponent(sessionUid)}/branches/${encodeURIComponent(branch)}/events?after=${after}`;
  const generation = addressGeneration;
  const source = new EventSource(url);
  eventSource = source;
  source.onopen = () => {
    if (eventSource !== source) return;
    reconnectSeconds = 1;
    if (client) {
      client.set_connection_connected();
      scheduleRender();
    }
  };
  source.onmessage = (ev) => {
    if (!client || eventSource !== source) return;
    try {
      client.ingest_event_json(ev.data);
      const env = JSON.parse(ev.data);
      const inner = env && env.ev;
      if (inner && inner.type === "doc_patch") {
        const msg = {
          kind: "doc_patch",
          scope: inner.scope,
          plugin_id: inner.plugin_id,
          branch_id: inner.branch_id || null,
          key: inner.key || null,
          value: inner.value,
        };
        for (const entry of surfaceFrames.values()) {
          if (entry.pluginId === inner.plugin_id && (inner.scope !== "surface" || !inner.key || inner.key === entry.surfaceId)) {
            deliverToSurfaceEntry(entry, msg);
          }
        }
      }
      scheduleRender();
    } catch (err) {
      console.error("ingest_event failed", err);
    }
  };
  source.onerror = () => {
    if (eventSource !== source) return;
    source.close();
    if (!client) return;
    client.set_connection_reconnecting(reconnectSeconds);
    scheduleRender();
    const waitMs = reconnectSeconds * 1000;
    reconnectSeconds = Math.min(reconnectSeconds * 2, 16);
    window.clearTimeout(reconnectTimer);
    reconnectTimer = window.setTimeout(async () => {
      if (eventSource !== source || generation !== addressGeneration) return;
      let status = 0;
      try {
        const response = await fetch("/recovery/theme.css", {
          cache: "no-store",
          credentials: "same-origin",
          signal: AbortSignal.timeout(5000),
        });
        status = response.status;
      } catch (_) {}
      if (eventSource !== source || generation !== addressGeneration) return;
      if (status === 401) {
        requireSignIn(generation);
        return;
      }
      connectEventStream(sessionUid, branch);
    }, waitMs);
  };
}

function normalizeShortcutKey(ev) {
  if (ev.altKey && /^Key[A-Z]$/.test(ev.code)) {
    return ev.code.slice(3).toLowerCase();
  }
  if (ev.altKey && /^Digit[0-9]$/.test(ev.code)) {
    return ev.code.slice(5);
  }
  return ev.key;
}

async function dispatchShortcutEvent(ev, modPrimary) {
  if (!client) return false;
  try {
    const altGraph = ev.getModifierState("AltGraph");
    const optionText = macKeyboard && ev.altKey && !ev.metaKey && !ev.ctrlKey && ev.target === textarea;
    client.set_now_ms(Math.floor(performance.now()));
    const res = JSON.parse(
      client.try_key_shortcut_json(
        jsonBody({
          mod_primary: modPrimary && !altGraph,
          ctrl: ev.ctrlKey && !altGraph,
          alt: ev.altKey && !altGraph,
          shift: ev.shiftKey,
          key: normalizeShortcutKey(ev),
          repeat: Boolean(ev.repeat),
          prefer_text: altGraph || optionText || ev.key === "Dead" || ev.key === "Process",
        }),
      ),
    );
    if (res.handled) {
      ev.preventDefault();
      scheduleRender();
      const generation = addressGeneration;
      for (const intent of res.intents || []) {
        await executeIntent(intent, generation);
      }
      return true;
    }
  } catch (err) {
    console.error("shortcut routing failed", err);
  }
  return false;
}

function wireDomListeners() {
  window.addEventListener("resize", () => scheduleRender());
  darkQuery.addEventListener("change", (ev) => {
    if (!client) return;
    client.set_dark_mode(ev.matches);
    scheduleRender();
  });
  reducedMotionQuery.addEventListener("change", (ev) => {
    if (!client) return;
    client.set_reduced_motion(ev.matches);
    scheduleRender();
  });

  canvas.addEventListener("mousemove", (ev) => {
    dispatchAndExecute({ type: "pointer_move", x: ev.clientX, y: ev.clientY });
  });
  canvas.addEventListener("pointerdown", (ev) => {
    dispatchAndExecute({ type: "pointer_down", x: ev.clientX, y: ev.clientY });
  });
  window.addEventListener("pointerup", (ev) => {
    dispatchAndExecute({ type: "pointer_up", x: ev.clientX, y: ev.clientY });
  });
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    dispatchAndExecute({ type: "wheel", x: ev.clientX, y: ev.clientY, delta_y: ev.deltaY });
  }, { passive: false });

  window.addEventListener("keydown", async (ev) => {
    if (document.activeElement === textarea || ev.isComposing || ev.keyCode === 229 || imeComposing) return;
    const modPrimary = macKeyboard ? ev.metaKey : ev.ctrlKey;
    await dispatchShortcutEvent(ev, modPrimary);
  });

  textarea.addEventListener("focus", () => {
    dispatchAndExecute({ type: "composer_focus", focused: true });
  });
  textarea.addEventListener("blur", () => {
    dispatchAndExecute({ type: "composer_focus", focused: false });
  });
  textarea.addEventListener("compositionstart", () => {
    imeComposing = true;
    dispatchAndExecute({ type: "composer_composition", active: true });
  });
  textarea.addEventListener("compositionend", () => {
    imeComposing = false;
    dispatchAndExecute({ type: "composer_composition", active: false });
    dispatchAndExecute({ type: "composer_input", text: textarea.value });
  });
  textarea.addEventListener("input", () => {
    dispatchAndExecute({ type: "composer_input", text: textarea.value });
  });
  textarea.addEventListener("keydown", async (ev) => {
    const modPrimary = macKeyboard ? ev.metaKey : ev.ctrlKey;
    if (ev.isComposing || ev.keyCode === 229 || imeComposing) {
      // Mod+Alt+0 is a Ring 0 key: it must reach the host during a composition, which defers
      // the reset to compositionend instead of dropping it.
      if (modPrimary && ev.altKey && ev.code === "Digit0") {
        await dispatchShortcutEvent(ev, modPrimary);
      }
      return;
    }
    const lowerKey = ev.key.toLowerCase();
    const isNativeEdit =
      modPrimary && !ev.altKey && !ev.shiftKey && ["a", "c", "v", "x", "z", "y"].includes(lowerKey);
    if ((modPrimary || ev.ctrlKey || ev.altKey) && !isNativeEdit) {
      if (await dispatchShortcutEvent(ev, modPrimary)) {
        return;
      }
    }

    if ((ev.key === "Enter" && !ev.shiftKey) ||
        ((ev.key === "Tab" || ev.key === "ArrowUp" || ev.key === "ArrowDown") &&
         client?.composer_has_slash_matches())) {
      ev.preventDefault();
    }
    if (ev.key === "Enter" && ev.repeat) return;
    dispatchAndExecute({
      type: "composer_key_down",
      key: ev.key,
      shift: ev.shiftKey,
      key_code: ev.keyCode || 0,
      is_composing: Boolean(ev.isComposing),
    });
  });

  textarea.addEventListener("paste", (ev) => {
    const files = Array.from(ev.clipboardData?.files || []);
    if (files.length === 0) return;
    ev.preventDefault();
    uploadAndAttachFiles(files, "composer_paste_files");
  });

  window.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dispatchAndExecute({ type: "stage_drag_over", active: true });
  });
  window.addEventListener("dragleave", (ev) => {
    if (
      !ev.relatedTarget ||
      ev.clientX <= 0 ||
      ev.clientY <= 0 ||
      ev.clientX >= window.innerWidth ||
      ev.clientY >= window.innerHeight
    ) {
      dispatchAndExecute({ type: "stage_drag_over", active: false });
    }
  });
  window.addEventListener("drop", (ev) => {
    ev.preventDefault();
    const files = Array.from(ev.dataTransfer?.files || []);
    uploadAndAttachFiles(files, "stage_drop_files");
  });
}

async function uploadAndAttachFiles(files, eventType) {
  const metas = files.map((file, idx) => ({
    id: `att-${Date.now()}-${idx}`,
    name: file.name || "attachment",
    mime: file.type || "application/octet-stream",
    byte_len: file.size || 0,
  }));
  await dispatchAndExecute({ type: eventType, files: metas });

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const meta = metas[i];
    const generation = addressGeneration;
    try {
      const res = await fetch("/blob", {
        method: "POST",
        headers: {
          "content-type": meta.mime,
          "x-file-name": encodeURIComponent(meta.name),
        },
        body: file,
      });
      if (!res.ok) {
        await dispatchAndExecute({
          type: "composer_attachment_updated",
          id: meta.id,
          state: { status: "failed", message: `HTTP ${res.status}` },
        });
        if (res.status === 401) requireSignIn(generation);
        continue;
      }
      const data = await res.json();
      await dispatchAndExecute({
        type: "composer_attachment_updated",
        id: meta.id,
        state: { status: "ready", recipe_hash: data.hash || "" },
      });
    } catch (err) {
      await dispatchAndExecute({
        type: "composer_attachment_updated",
        id: meta.id,
        state: { status: "failed", message: String(err) },
      });
    }
  }
}

async function boot() {
  try {
    await init();
    client = new WasmClient(darkQuery.matches, safeMode);
    client.set_control_is_mod(!macKeyboard);
    client.set_op_prefix(instanceOpPrefix);
    client.set_reduced_motion(reducedMotionQuery.matches);
    client.set_now_ms(Math.floor(performance.now()));
    if (bootRing0) {
      bootRing0.style.display = "none";
    }
    wireDomListeners();

    let sessionParam = params.get("session");
    let branchParam = params.get("branch") || "main";
    if (!sessionParam) {
      const generation = addressGeneration;
      const { status, data: opened } = await postJsonWithStatus("/v1/sessions", {
        cwd: params.get("cwd") || ".",
      });
      if (status === 401 && generation === addressGeneration) {
        requireSignIn(generation);
        return;
      }
      if (opened && opened.session) {
        sessionParam = opened.session;
        branchParam = opened.branch || branchParam;
      }
    }
    if (sessionParam) {
      await loadBranchSnapshot(sessionParam, branchParam);
    } else {
      client.set_connection_error("Unable to open session");
      scheduleRender();
    }
  } catch (err) {
    if (bootStatus) {
      bootStatus.textContent = `Client failed to boot (${err}). Open Recovery.`;
    }
  }
}

boot();
