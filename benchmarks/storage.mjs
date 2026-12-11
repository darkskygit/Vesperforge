import { execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import {
  closeSync, existsSync, mkdtempSync, openSync, readFileSync, readdirSync,
  realpathSync, renameSync, rmdirSync, unlinkSync, writeFileSync,
} from "node:fs";
import { dirname, join } from "node:path";
import { setTimeout } from "node:timers/promises";

function lockPath(root) {
  const directory = realpathSync(root);
  if (!existsSync(join(directory, ".git"))) return join(directory, ".vf-bench.lock");
  const gitDir = execFileSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], {
    cwd: directory, encoding: "utf8",
  }).trimEnd();
  return join(gitDir, "vf-bench.lock");
}

function removeOwner(file) {
  try {
    unlinkSync(file);
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
}

function recoverStaleOwner(lock) {
  const [owner] = readdirSync(lock);
  if (!owner) return true;
  const file = join(lock, owner);
  let record;
  try {
    record = JSON.parse(readFileSync(file, "utf8"));
  } catch (error) {
    if (error.code === "ENOENT") return true;
    throw error;
  }
  const { pid, startedAt } = record;
  if (!Number.isSafeInteger(pid) || pid <= 0 || pid > 0x7fffffff || !Number.isFinite(Date.parse(startedAt))) {
    throw new Error("Invalid benchmark lock owner at " + file);
  }
  try {
    process.kill(pid, 0);
    return false;
  } catch (error) {
    if (error.code === "EPERM") return false;
    if (error.code !== "ESRCH") throw error;
    removeOwner(file);
    return true;
  }
}

export async function withRepositoryLock(root, action) {
  const lock = lockPath(root);
  const candidate = mkdtempSync(join(dirname(lock), ".vf-bench-owner-"));
  const owner = process.pid + "-" + randomUUID() + ".json";
  const record = join(candidate, owner);
  const deadline = performance.now() + 5000;
  let acquired = false;
  try {
    writeFileSync(record, JSON.stringify({ pid: process.pid, startedAt: new Date().toISOString() }) + "\n", { mode: 0o600 });
    while (!acquired) {
      try {
        // POSIX rename replaces only an empty directory. Each owner removes only its own record.
        renameSync(candidate, lock);
        acquired = true;
      } catch (error) {
        if (error.code !== "EEXIST" && error.code !== "ENOTEMPTY") throw error;
        if (performance.now() >= deadline) throw new Error("Benchmark repository is locked at " + lock);
        if (!recoverStaleOwner(lock)) await setTimeout(25);
      }
    }
    return await action();
  } finally {
    if (acquired) removeOwner(join(lock, owner));
    else {
      removeOwner(record);
      rmdirSync(candidate);
    }
  }
}

export function replaceFiles(files) {
  const staged = [];
  try {
    for (const [file, content] of files) {
      const temp = file + "." + randomUUID() + ".tmp";
      const fd = openSync(temp, "wx", 0o644);
      staged.push([temp, file]);
      try {
        writeFileSync(fd, content);
      } finally {
        closeSync(fd);
      }
    }
    for (const [temp, file] of staged) renameSync(temp, file);
  } finally {
    for (const [temp] of staged) {
      try {
        unlinkSync(temp);
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
      }
    }
  }
}
