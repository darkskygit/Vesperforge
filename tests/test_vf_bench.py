"""Exercise the release runner without loading real weights or changing services."""

from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
import hashlib
import http.client
import io
import json
import os
import plistlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
from urllib.parse import urlsplit

from tools.bench_guard import GuardReport
from tools.vf_bench import cli, host, measure, receipt, release


def hardware(chip="Apple M5 Pro", memory=64):
    return {
        "machdep.cpu.brand_string": chip, "hw.memsize": str(memory << 30),
        "kern.osproductversion": "26.2", "vm.swapusage": "total = 2G used = 1G free = 1G",
    }


def bin_option(command, flag):
    return command[command.index(flag) + 1]


def launch_result(service=None, *, state="running", pid=421, child_pid=None, code=0):
    lines = []
    if service:
        lines = [f"{service} = {{", f"\tstate = {state}"]
        if pid is not None:
            lines.append(f"\tpid = {pid}")
        if child_pid is not None:
            lines.extend(("\tchildren = {", f"\t\tpid = {child_pid}", "\t}"))
        lines.append("}")
    return subprocess.CompletedProcess([], code, "\n".join(lines), "")


class CatalogTests(unittest.TestCase):
    def test_explicit_empty_stops_override_a_valid_target(self):
        panel = {
            "stops": ["8K", "32K"],
            "streamTargets": {"1": "32K", "4": "unknown"},
            "seriesStops": {"vf": {"1": []}},
        }
        self.assertEqual(measure.cell_plan(panel, "vf"), [])
        self.assertEqual(measure.cell_plan(panel, "vf_gguf"), [])

    @unittest.skipUnless(shutil.which("node"), "compares the runner with the Node benchmark plan")
    def test_all_catalog_plans_match_node_series_stops(self):
        catalog = cli.catalog_at(cli.ROOT)
        series_ids = sorted(set(cli.SERIES) | {
            series for machine in catalog["machines"] for panel in machine["panels"]
            for field in ("seriesTargets", "seriesStops") for series in panel.get(field, {})
        })
        result = subprocess.run(
            ["node", "--input-type=module", "-", json.dumps(series_ids)],
            input="""
                import { readFileSync } from "node:fs";
                import { seriesStops, streamWidths } from "./benchmarks/view.mjs";
                const catalog = JSON.parse(readFileSync("benchmarks/catalog.json", "utf8"));
                const ids = JSON.parse(process.argv[2]);
                const plans = Object.fromEntries(catalog.machines.flatMap(machine =>
                  machine.panels.flatMap(panel => ids.map(series => [
                    [machine.id, panel.id, series].join("/"),
                    streamWidths.flatMap(width => seriesStops(panel, series, width)
                      .map(stop => width + ":" + stop)),
                  ]))));
                console.log(JSON.stringify(plans));
            """,
            cwd=cli.ROOT, capture_output=True, text=True, timeout=15, check=True,
        )
        expected = json.loads(result.stdout)
        plans = {
            f"{machine['id']}/{panel['id']}/{series}": [cell.name for cell in measure.cell_plan(panel, series)]
            for machine in catalog["machines"] for panel in machine["panels"] for series in series_ids
        }
        self.assertEqual(plans, expected)
        self.assertEqual(plans["m5-ultra/qwen4/vf_gguf"], [
            "1:8K", "1:128K", "1:1M", "4:8K", "4:128K", "4:1M",
        ])
        self.assertEqual(plans["m5-max/qwen4/vf_gguf"], ["1:8K", "1:128K", "4:8K", "4:128K"])
        self.assertEqual(plans["m5-ultra/moss/vf_gguf"], [])

    @unittest.skipUnless(shutil.which("node"), "checks release scope through the Node verifier")
    def test_release_scope_pass_through_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            for rel in ("benchmarks", "README.md", "site/public/og.png", "site/src/brand.js"):
                source, destination = cli.ROOT / rel, repo / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                if source.is_dir():
                    shutil.copytree(source, destination, dirs_exist_ok=True)
                else:
                    shutil.copy2(source, destination)

            snapshot_path = repo / "benchmarks/results/m5-ultra/qwen4.json"
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            for stream in snapshot["series"]["vf_gguf"]["streams"].values():
                for cell in stream.values():
                    cell["engineVersion"] = "0.0.29"
                    cell["provenance"] = {"source": "legacy_imported_0065b411"}
                    cell.pop("checkpoint", None)
            snapshot_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")

            def verify(*options):
                return subprocess.run(
                    [sys.executable, "-B", str(Path(cli.__file__)), *options, "--repo", str(repo)],
                    capture_output=True, text=True, timeout=15,
                )

            scope = ("--machine", "m5-ultra", "--model", "qwen4", "--series", "vf_gguf")
            passing = verify("status", "--release", "v0.0.29", *scope)
            self.assertEqual(passing.returncode, 0, passing.stderr)
            self.assertIn("v0.0.29 has 0 benchmark gaps", passing.stdout)
            for command, code in (("status", 1), ("verify", 0)):
                with self.subTest(command=command):
                    missing = verify(command, "--release", "v0.0.35", *scope)
                    self.assertEqual(missing.returncode, code, missing.stderr)
                    gaps = [line for line in missing.stdout.splitlines() if "/W=" in line]
                    self.assertEqual(len(gaps), 6)
                    self.assertTrue(all(line.startswith("m5-ultra/qwen4/vf_gguf/") for line in gaps))
                    for unknown in (("--machine", "unknown"), ("--model", "unknown"), ("--series", "unknown"),
                                    ("--machine", "m5-ultra", "--model", "moss", "--series", "vf_gguf")):
                        rejected = verify(command, "--release", "v0.0.35", *unknown)
                        self.assertEqual(rejected.returncode, 1, rejected.stdout)
                        self.assertIn("matches no benchmark series", rejected.stderr)
                    self.assertEqual(verify(command, *scope).returncode, 1)
                    self.assertEqual(verify(command, "--release", "", *scope).returncode, 1)


PROMPT_TOKEN_RANGES = {
    "8K": [6000, 12000], "32K": [24000, 40960], "64K": [49152, 81920],
    "128K": [98304, 163840], "200K": [175000, 225000], "256K": [229376, 294912],
    "512K": [458752, 589824], "1M": [950000, 1048576],
}


def moss_run(**fields):
    """Fields that every official MOSS receipt reports for the run and for each image."""
    return {
        "precision": {"requested": "auto", "used": "auto"}, "full_steps": 50, "cached_steps": 0,
        "probe_fallbacks": 0, "nonfinite_fallbacks": 0,
    } | fields


def moss_record(**fields):
    return {
        "model": "moss-image", "width": 1024, "height": 1024, "steps": 50, "seconds": 23.5, "sampler": "euler",
        "cfg": 3.0, "shift": 5.0, "d1c_fp32_edge_steps": 0, "fast_cache_delta": None,
        "precision": {"requested": "auto", "used": "auto"},
    } | fields


class RunnerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.model = self.root / "checkpoint"
        self.model.mkdir()
        (self.model / "weights").write_bytes(b"weights")
        self.fixtures = self.root / "fixtures"
        self.fixtures.mkdir()
        (self.fixtures / "prompt.txt").write_text("A blue square on a white canvas", encoding="utf-8")
        for stop in ("8K", "64K"):
            directory = self.fixtures / stop
            directory.mkdir()
            for width in (1, 4):
                (directory / f"w{width}.jsonl").write_text("".join(
                    json.dumps({"prompt": f"A fictional test prompt {index} at {stop}"}) + "\n" for index in range(width)
                ), encoding="utf-8")
        self.output = self.root / "receipt.json"
        source = cli.ROOT / "benchmarks"
        (self.repo / "benchmarks").mkdir()
        self.catalog_path = self.repo / "benchmarks/catalog.json"
        self.catalog = json.loads((source / "catalog.json").read_text())
        self.catalog["promptTokenRanges"] = PROMPT_TOKEN_RANGES.copy()
        self.catalog_path.write_text(json.dumps(self.catalog))
        self.hardware = stack.enter_context(mock.patch.object(host, "sysctl", side_effect=hardware().__getitem__))
        self.dev_state = stack.enter_context(mock.patch.object(host, "dev_state", return_value=(0.25, set())))
        self.omlx_endpoint = stack.enter_context(mock.patch.object(host, "online_omlx", return_value=None))
        stack.enter_context(mock.patch.object(Path, "home", return_value=self.root))
        self.download = stack.enter_context(mock.patch.object(cli, "fetch_release", side_effect=self.package))
        self.engine = stack.enter_context(mock.patch.object(measure.bench_guard, "run_guarded",
                                                           side_effect=self.text_engine))

    def package(self, tag, _expected, staging, *, image=False, cache=None):
        if image and tag == "v0.0.55":
            legacy = staging / "bin/vesperforge-image"
            legacy.parent.mkdir()
            legacy.touch()
        return release.Release(staging, "c" * 64, ("e" if image else "d") * 64, f"vesperforge {tag[1:]}")

    def text_engine(self, command, **options):
        requests = [json.loads(row) for row in Path(bin_option(command, "--requests")).read_text().splitlines()]
        width = int(bin_option(command, "--streams"))
        conversion = requests[0]["id"] == "conversion"
        self.assertNotIn("--json", command)
        self.assertNotIn("--context-length", command)
        self.assertEqual(bin_option(command, "--precision"), "auto")
        self.assertTrue(options["pass_fds"])
        self.assertEqual(options["max_phys_footprint_gib"], 52)
        self.assertGreater(options["timeout_s"], 0)
        self.assertFalse(any(key.startswith("VESPERFORGE_") for key in options["env"]))
        self.assertEqual(len(requests), 1 if conversion else 2 * width)
        self.assertTrue(all(row["ignore_eos"] is True for row in requests))
        if conversion:
            self.assertEqual(requests[0]["max_tokens"], 1)
        else:
            self.assertEqual({row["max_tokens"] for row in requests[:width]}, {16 if width == 1 else 4})
            self.assertEqual(len({row["prompt"] for row in requests[:width]}), 1)
        out = options["stdout"]
        rows = []
        for index, request in enumerate(requests):
            warm = request.get("warmup", False)
            timing = 2 if warm else 10 + index - (0 if conversion else width)
            if "prompt_ids" in request:
                input_tokens = len(request["prompt_ids"])
            elif warm or conversion:
                input_tokens = 19
            else:
                base = 65536 if request["prompt"].endswith(" at 64K") else 8192
                input_tokens = getattr(self, "input_tokens", base + index - width)
            row = {
                "type": "request", "id": request["id"], "status": "completed",
                "input_tokens": input_tokens,
                "output_tokens": request["max_tokens"] if warm or conversion else getattr(self, "output_tokens", 128),
                "admitted_s": timing, "first_token_s": timing + 2, "last_token_s": timing + 6,
                "text": "/Users/example/private prompt",
            }
            if warm:
                row["warmup"] = True
            rows.append(row)
        for row in reversed(rows):
            out.write(json.dumps(row) + "\n")
        summary = {
            "type": "summary", "completed": len(requests), "failed": 0,
            "physical_peak_bytes": 20 << 30, "swap_increase_bytes": 0,
            "tg_union": 1000, "native_tg_active": 2000,
        }
        summary.update(getattr(self, "summary_fields", {}))
        out.write(json.dumps(summary) + "\n")
        return GuardReport(0, 10, getattr(self, "external_swap", 0))

    def command(self, *, model="q27", series="vf", cells="1:8K", model_path=None, machine="m5-pro", extra=()):
        return self.invoke(
            "run", "--repo", str(self.repo), "--machine", machine, "--model", model, "--series", series,
            "--release", "v99.0.0", "--model-path", str(model_path or self.model),
            "--fixtures-dir", str(self.fixtures),
            "--out", str(self.output), "--cells", cells, "--cleanup", *extra,
        )

    def invoke(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def read_receipt(self):
        return json.loads(self.output.read_text(encoding="utf-8"))

    def set_public_checkpoints(self, model, checkpoints):
        machine = next(row for row in self.catalog["machines"] if row["id"] == "m5-pro")
        panel = next(row for row in machine["panels"] if row["id"] == model)
        panel["publicCheckpoints"] = checkpoints
        self.catalog_path.write_text(json.dumps(self.catalog))

    def test_preflight_rejects_64_gib_for_ultra_and_surfaces_load_and_processes(self):
        code, stdout, _ = self.invoke("preflight", "--repo", str(self.repo), "--machine", "m5-ultra")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(stdout)["status"], "ERROR")
        self.assertIn("detected m5-pro", stdout)
        self.dev_state.return_value = (4.0, {"cargo", "irrelevant"})
        code, stdout, _ = self.invoke("preflight", "--repo", str(self.repo))
        state = json.loads(stdout)
        self.assertEqual((code, state["status"], state["swapUsedMib"]), (2, "YIELD_TO_DEV", 1024))
        self.assertEqual(state["competitors"], ["cargo"])
        self.assertEqual(state["abortGiB"], 52)

    def test_preflight_yields_for_online_omlx_with_work_or_unknown_listener(self):
        self.omlx_endpoint.return_value = urlsplit("http://127.0.0.1:18027/health")
        counts = dict.fromkeys(("active_requests", "waiting_requests", "models_loading"), 0)
        with (
            mock.patch.object(host, "omlx_pid", return_value=421) as listener,
            mock.patch.object(host, "omlx_request") as status,
        ):
            for key in (None, *counts):
                with self.subTest(key=key):
                    status.return_value = counts if key is None else counts | {key: 1}
                    code, stdout, _ = self.invoke("preflight", "--repo", str(self.repo))
                    state = json.loads(stdout)
                    if key is None:
                        self.assertEqual((code, state["status"], state["omlx"]), (0, "READY", "online"))
                    else:
                        self.assertEqual((code, state["status"]), (2, "YIELD_TO_DEV"))
            listener.side_effect = host.HostBusy("Could not identify a single oMLX listener")
            status.reset_mock()
            code, stdout, _ = self.invoke("preflight", "--repo", str(self.repo))
            self.assertEqual((code, json.loads(stdout)["status"]), (2, "YIELD_TO_DEV"))
            status.assert_not_called()

    def test_omlx_starting_mid_cell_never_publishes_the_affected_cell(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        for cell in (1, 2):
            with self.subTest(cell=cell):
                self.engine.reset_mock()
                self.omlx_endpoint.side_effect = [None] * (2 * cell + 1) + [endpoint]
                code, stdout, error = self.command(cells="1:8K,4:8K")
                state = json.loads(stdout.splitlines()[-1])
                self.assertEqual((code, state["status"]), (2, "YIELD_TO_DEV"), error)
                self.assertIn("oMLX is running", state["reason"])
                self.assertEqual(self.engine.call_count, cell)
                if cell == 1:
                    self.assertFalse(self.output.exists())
                else:
                    self.assertEqual([row["streams"] for row in self.read_receipt()["cells"]], [1])

    def test_dry_run_validates_selectors_and_never_downloads_or_publishes(self):
        for model, series, cells in (
            ("q27", "vf", ""), ("q27", "vf", "1:16K"), ("q27", "vf", "4:200K"),
            ("anima-base", "vf_gguf", "1:512x512"), ("q27", "vf", "1:8K,1:8K"),
            ("moss", "vf", "1:2048x2048"),
        ):
            with self.subTest(model=model, series=series, cells=cells):
                self.assertEqual(self.command(model=model, series=series, cells=cells, extra=("--dry-run",))[0], 1)
        code, stdout, _ = self.command(model="moss", cells="1:512x512", extra=("--dry-run",))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["cells"], ["1:512×512"])
        self.assertEqual(self.command(extra=("--sync-docs",))[0], 1)
        self.assertEqual(self.command(extra=("--binary", "custom"))[0], 1)
        self.assertEqual(self.invoke(
            "run", "--repo", str(self.repo), "--machine", "m5-pro", "--model", "q27",
            "--model-path", "checkpoint", "--fixtures-dir", "fixtures", "--dry-run", "--binary", "custom",
        )[0], 0)
        self.assertFalse(self.output.exists())
        self.download.assert_not_called()

    def test_text_run_uses_timed_lanes_admission_and_interval_union(self):
        with mock.patch.dict(os.environ, {"VESPERFORGE_TEST": "ignore"}):
            code, _, stderr = self.command(cells="1:8K,4:8K")
        self.assertEqual(code, 0, stderr)
        payload = self.read_receipt()
        self.assertEqual(set(payload), {
            "machine", "model", "series", "releaseTag", "tarballSha256", "binarySha256", "cells",
        })
        one, four = payload["cells"]
        self.assertEqual(one["metrics"]["ttft_min"], 2)
        self.assertEqual(four["metrics"], {
            "ttft_min": 2, "ttft_max": 5, "e2e": 9, "prefill": 32774 / 5,
            "decode": 508 / 7, "tg_active": None, "memory": 20,
        })
        self.assertEqual(one["inputTokens"], [8192])
        self.assertEqual(four["inputTokens"], [8192, 8193, 8194, 8195])
        for cell in (one, four):
            self.assertEqual(cell["outputTokens"], [128] * cell["streams"])
            self.assertRegex(cell["cellDigest"], r"^[a-f0-9]{64}$")
            self.assertRegex(cell["measuredAt"], r"Z$")
            self.assertEqual(cell["swapDeltaMib"], 0)
        self.assertNotEqual(one["cellDigest"], four["cellDigest"])
        self.assertNotIn("private prompt", self.output.read_text())

    def test_release_requires_all_128_output_tokens_before_saving(self):
        code, _, error = self.command(extra=("--max-tokens", "2"))
        self.assertEqual(code, 1, error)
        self.assertIn("require 128 output tokens", error)
        self.engine.assert_not_called()
        self.output_tokens = 2
        code, _, error = self.command()
        self.assertEqual(code, 1, error)
        self.assertIn("measured-0 generated 2 of 128 required tokens", error)
        self.assertFalse(self.output.exists())

    def test_summary_completed_includes_warmups(self):
        self.summary_fields = {"completed": 4}
        code, _, error = self.command(cells="4:8K")
        self.assertEqual(code, 1, error)
        self.assertIn("did not report a complete successful batch", error)
        self.assertFalse(self.output.exists())

    def test_receipt_without_token_evidence_cannot_resume(self):
        self.assertEqual(self.command()[0], 0)
        payload = self.read_receipt()
        for key in ("inputTokens", "outputTokens"):
            del payload["cells"][0][key]
        self.output.write_text(json.dumps(payload))
        self.engine.reset_mock()
        code, _, error = self.command()
        self.assertEqual(code, 1, error)
        self.assertIn("Existing receipt failed validation", error)
        self.engine.assert_not_called()
        code, _, error = self.command(extra=("--overwrite",))
        self.assertEqual(code, 0, error)
        self.assertEqual(self.read_receipt()["cells"][0]["outputTokens"], [128])

    def test_raw_ids_outside_range_stop_before_inference_or_gguf_conversion(self):
        (self.model / "test.gguf").write_bytes(b"GGUF")
        (self.fixtures / "8K/w1.jsonl").write_text('{"prompt_ids":[1,2]}\n')
        for series in ("vf", "vf_gguf"):
            with self.subTest(series=series):
                code, _, error = self.command(series=series)
                self.assertEqual(code, 1, error)
                self.assertIn("1:8K measured-0 has 2 input tokens. Expected 6000 to 12000", error)
                self.engine.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_cli_counts_for_text_use_closed_catalog_bounds(self):
        for count, code in ((5999, 1), (6000, 0), (12000, 0), (12001, 1), (True, 1), (8192.5, 1)):
            with self.subTest(count=count):
                self.output.unlink(missing_ok=True)
                self.engine.reset_mock()
                self.input_tokens = count
                actual, _, error = self.command()
                self.assertEqual(actual, code, error)
                self.engine.assert_called_once()
                if code:
                    self.assertFalse(self.output.exists())
                else:
                    self.assertEqual(self.read_receipt()["cells"][0]["inputTokens"], [count])

    def test_fixed_text_input_counts_apply_only_to_main_series(self):
        machine = next(machine for machine in self.catalog["machines"] if machine["id"] == "m5-pro")
        panel = next(panel for panel in machine["panels"] if panel["id"] == "q27")
        panel["fixedInputTokens"] = {"8K": 7936}
        self.catalog_path.write_text(json.dumps(self.catalog))
        (self.model / "test.gguf").write_bytes(b"GGUF")
        code, _, error = self.command()
        self.assertEqual(code, 1)
        self.assertIn("8192 input tokens. Expected 7936", error)
        self.assertFalse(self.output.exists())
        code, _, error = self.command(series="vf_gguf")
        self.assertEqual(code, 0, error)
        self.assertEqual(self.read_receipt()["cells"][0]["inputTokens"], [8192])
        (self.fixtures / "8K/w1.jsonl").write_text(json.dumps({"prompt_ids": [1] * 7936}) + "\n")
        code, _, error = self.command(extra=("--overwrite",))
        self.assertEqual(code, 0, error)
        self.assertEqual(self.read_receipt()["cells"][0]["inputTokens"], [7936])

    def test_failed_request_reports_category_and_threshold_without_body(self):
        def engine(_command, **options):
            for row in (
                {"type": "request", "id": "measured-0", "status": "error", "stop_reason": "context_limit",
                 "error_detail": "line 2: context length must be within 1..=262144. private detail"},
                {"type": "request", "id": "private identifier", "status": "error", "stop_reason": "private reason",
                 "error_detail": "private body"},
            ):
                options["stdout"].write(json.dumps(row) + "\n")
            options["stderr"].write(b"Batch ended with no requests or with request errors\n")
            return GuardReport(1, 10, 0)

        self.engine.side_effect = engine
        code, _, error = self.command()
        self.assertEqual(code, 1, error)
        log, = (self.repo / "target/vf-bench").glob("run-*/stderr.log")
        for diagnostic in (log.read_text(), error):
            self.assertIn("Request measured-0 failed with context_limit. Context limit 262144 tokens", diagnostic)
            self.assertIn("Request unknown failed with unknown", diagnostic)
            self.assertNotIn("private", diagnostic.replace(str(log), ""))
        self.assertFalse(self.output.exists())

    def test_unmanaged_omlx_is_checked_around_conversion_and_each_cell(self):
        (self.model / "test.gguf").write_bytes(b"GGUF")
        self.omlx_endpoint.return_value = urlsplit("http://127.0.0.1:18027/health")
        idle = dict(active_requests=0, waiting_requests=0, models_loading=0, models_loaded=0,
                    model_memory_used=0, total_requests=0, uptime_seconds=12345)
        agents = [(Path("omlx.plist"), "test.omlx", None)]
        for change_at, engine_calls, saved in ((None, 3, 2), (2, 1, 0), (6, 3, 1)):
            with (
                self.subTest(change_at=change_at),
                mock.patch.object(host, "omlx_pid", return_value=421),
                mock.patch.object(host, "omlx_launch_agents", return_value=agents),
                mock.patch.object(host, "omlx_request") as status,
                mock.patch.object(host, "launchctl", return_value=launch_result(code=1)) as launch,
                mock.patch.object(host, "time") as clock,
            ):
                self.engine.reset_mock()
                self.output.unlink(missing_ok=True)
                clock.monotonic.return_value = 100.0
                snapshot = [idle for _ in range(7)]
                if change_at is not None:
                    snapshot[change_at] = dict(idle, total_requests=1)
                status.side_effect = snapshot
                code, stdout, error = self.command(series="vf_gguf", cells="1:8K,4:8K")
                self.assertEqual(code, 0 if change_at is None else 2, (stdout, error))
                self.assertEqual(self.engine.call_count, engine_calls)
                self.assertEqual(status.call_count, 7 if change_at is None else change_at + 1)
                self.assertEqual([call.args[0] for call in launch.call_args_list], ["print", "print"])
                if saved:
                    self.assertEqual(len(self.read_receipt()["cells"]), saved)
                else:
                    self.assertFalse(self.output.exists())
                if change_at is not None:
                    self.assertIn("request total changed", stdout)

    def test_fixture_layout_prefers_width_rows_and_skips_embedded_warmups(self):
        flat = self.fixtures / "8K.jsonl"
        flat.write_text("".join(json.dumps(row) + "\n" for row in [
            {"warmup": True, "prompt": "legacy warmup"},
            {"prompt_ids": [1, 2]},
            {"prompt": "flat second"},
            {"prompt": "flat third"},
            {"warmup": True},
            {"prompt": "flat fourth"},
            {"prompt": "flat extra"},
        ]))
        explicit = self.fixtures / "8K/w4.jsonl"
        explicit.write_text('{"warmup":true}\n' + explicit.read_text())
        cell = measure.Cell(4, "8K")
        self.assertEqual(measure.request_rows(self.fixtures, cell, 8, (1, 8))[4]["prompt"], "A fictional test prompt 0 at 8K")
        explicit.write_text(explicit.read_text() + '{"prompt":"one too many"}\n')
        with self.assertRaisesRegex(ValueError, "needs 4 measured fixture rows"):
            measure.request_rows(self.fixtures, cell, 8, (1, 8))
        explicit.unlink()
        rows = measure.request_rows(self.fixtures, cell, 8, (1, 8))
        self.assertEqual([row.get("prompt", row.get("prompt_ids")) for row in rows[4:]],
                         [[1, 2], "flat second", "flat third", "flat fourth"])
        self.assertEqual(measure.request_rows(self.fixtures, measure.Cell(1, "8K"), 8, (1, 8))[1]["prompt"],
                         "A fictional test prompt 0 at 8K")
        (self.fixtures / "8K/w1.jsonl").unlink()
        self.assertEqual(measure.request_rows(self.fixtures, measure.Cell(1, "8K"), 8, (1, 8))[1]["prompt_ids"], [1, 2])
        flat.write_text('{"prompt":"too few"}\n')
        with self.assertRaisesRegex(ValueError, "needs 4 measured fixture rows"):
            measure.request_rows(self.fixtures, cell, 8, (1, 8))
        flat.unlink()
        code, _, error = self.command(cells="4:8K")
        self.assertEqual(code, 1)
        self.assertIn(str(flat), error)
        self.engine.assert_not_called()

    def test_receipt_uses_catalog_stop_order_even_when_selected_in_reverse(self):
        code, _, error = self.command(cells="1:64K,1:8K")
        self.assertEqual(code, 0, error)
        self.assertEqual([row["stop"] for row in self.read_receipt()["cells"]], ["8K", "64K"])

    def test_input_and_output_overlap_is_rejected_in_both_directions(self):
        for path in (self.model, self.model / "cache", self.model.parent):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "outside"):
                cli.reject_input_output_overlap(path, (self.model, self.fixtures))
        cli.reject_input_output_overlap(self.root / "other", (self.model, self.fixtures))
        self.assertEqual(self.command(extra=("--quant-cache", str(self.model.parent)))[0], 1)
        self.download.assert_not_called()

    def test_failure_reports_stderr_tail_and_retains_only_local_diagnostics(self):
        def engine(command, **options):
            if bin_option(command, "--streams") == "1":
                return self.text_engine(command, **options)
            options["stderr"].write(b"first line\n1\n2\n3\n4\nerror: kernel failed\n")
            return GuardReport(5, 10, 0)

        self.engine.side_effect = engine
        code, _, error = self.command(cells="1:8K,4:8K")
        self.assertEqual(code, 1)
        log, = (self.repo / "target/vf-bench").glob("run-*/stderr.log")
        self.assertIn(str(log), error)
        self.assertIn("error: kernel failed", error)
        self.assertNotIn("first line", error)
        self.assertIn("first line", log.read_text())
        self.assertFalse((log.parent / "requests.jsonl").exists())
        self.assertEqual(len(self.read_receipt()["cells"]), 1)
        self.assertNotIn("kernel failed", self.output.read_text())
        self.assertNotIn("stderr.log", self.output.read_text())

    def test_load_from_conversion_and_prior_cells_settles_before_measurement(self):
        (self.model / "test.gguf").write_bytes(b"GGUF")
        self.dev_state.side_effect = [
            (0.25, set()), (0.25, set()),
            (4.0, set()), (3.75, set()),
            (6.0, set()), (0.25, set()),
        ]
        clock = mock.Mock()
        clock.monotonic.return_value = 0
        with mock.patch.object(host, "time", clock):
            code, _, error = self.command(series="vf_gguf", cells="1:8K,4:8K")
        self.assertEqual(code, 0, error)
        self.assertEqual(self.engine.call_count, 3)
        self.assertEqual(clock.sleep.call_args_list, [mock.call(5), mock.call(5)])
        self.assertEqual(len({
            bin_option(call.args[0], "--quant-cache") for call in self.engine.call_args_list
        }), 1)

    def test_krea_weights_must_match_selected_series(self):
        for series, quantized, accepted in (
            ("vf", 0, False), ("vf", True, False), ("vf", 2, True),
            ("vf_bf16", 3, False), ("vf_bf16", None, False), ("vf_bf16", 0, True),
        ):
            with self.subTest(series=series, quantized=quantized):
                def engine(command, **kwargs):
                    Path(bin_option(command, "--output")).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
                    json.dump({
                        "model": "krea2", "width": 512, "height": 512, "steps": 8, "seconds": 12,
                        "sampler": "euler",
                        "quantized_dit_layers": quantized,
                    }, kwargs["stdout"])
                    return GuardReport(0, 14, 0)

                self.engine.side_effect = engine
                self.output.unlink(missing_ok=True)
                code, _, error = self.command(model="krea2", series=series, cells="1:512x512")
                self.assertEqual(code, 0 if accepted else 1, error)
                if not accepted:
                    self.assertIn("weights do not match", error)
                    self.assertFalse(self.output.exists())

    def test_cli_dispatches_all_subcommands(self):
        self.assertEqual(self.invoke("preflight", "--repo", str(self.repo))[0], 0)
        self.assertEqual(self.command(extra=("--dry-run",))[0], 0)
        code, result, error = self.invoke("fetch-release", "--release", "v99.0.0", "--out-dir", str(self.root))
        self.assertEqual(code, 0, error)
        cache = json.loads(result)["cache_dir"]
        code, _, error = self.command(extra=("--release-cache", cache))
        self.assertEqual(code, 0, error)
        self.assertEqual(self.download.call_args.kwargs["cache"], Path(cache))
        self.assertTrue(Path(cache).is_dir())
        with mock.patch.object(cli, "project", return_value=0) as project:
            for args, script, flags in (
                (("ingest", str(self.output), "--sync-docs", "--expected-prev", "old", "--force"),
                 "ingest", (self.output, "--sync-docs", "--expected-prev", "old", "--force")),
                (("sync-docs", "--check"), "sync-docs", ("--check",)),
                (("verify", "--online"), "verify", ("--online",)),
                (("status", "--release", "v99.0.0"), "verify", ("status", "--release", "v99.0.0")),
            ):
                with self.subTest(command=args[0]):
                    self.assertEqual(self.invoke(*args, "--repo", str(self.repo))[0], 0)
                    project.assert_called_with(self.repo, script, *flags)

    def test_preflight_matches_mac_model_identifiers(self):
        for model, chip, memory, identifier, cap in (
            ("m5-ultra", "Apple M5 Ultra", 256, "Mac17,15", 218),
            ("m5-max", "Apple M5 Max", 64, "Mac17,14", 52),
        ):
            with self.subTest(model=model):
                info = hardware(chip, memory) | {"hw.model": identifier}
                self.hardware.side_effect = info.__getitem__
                code, result, _ = self.invoke("preflight", "--repo", str(self.repo), "--machine", model)
                self.assertEqual(code, 0, result)
                self.assertEqual(json.loads(result)["abortGiB"], cap)
                info["hw.model"] = "Mac17,99"
                self.assertEqual(self.invoke("preflight", "--repo", str(self.repo), "--machine", model)[0], 1)

    def test_symlink_lock_and_receipt_are_rejected(self):
        target = self.root / "outside"
        target.write_text("untouched")
        cache = self.root / ".cache/vesperforge-bench"
        cache.mkdir(mode=0o700, parents=True)
        lock = cache / "host.lock"
        lock.symlink_to(target)
        self.assertEqual(self.command()[0], 1)
        self.download.assert_not_called()
        lock.unlink()
        self.output.symlink_to(target)
        code, _, error = self.command(extra=("--overwrite",))
        self.assertEqual(code, 1)
        self.assertIn("regular file", error)
        self.assertEqual(target.read_text(), "untouched")
        self.assertTrue(self.output.is_symlink())
        self.engine.assert_not_called()

    def test_duplicate_width_four_prompts_stop_before_launch(self):
        rows = self.fixtures / "8K" / "w4.jsonl"
        rows.write_text((json.dumps({"prompt_ids": [1] * 8192}) + "\n") * 4)
        code, _, stderr = self.command(cells="4:8K")
        self.assertEqual(code, 1)
        self.assertIn("must be distinct", stderr)
        self.engine.assert_not_called()

    def test_external_or_internal_swap_and_guard_failures_stop_remaining_cells(self):
        for external, internal in ((0.25, 0), (0.0, 1)):
            with self.subTest(external=external, internal=internal):
                self.external_swap = external
                self.summary_fields = {"swap_increase_bytes": internal}
                code, _, stderr = self.command(cells="1:8K,4:8K")
                self.assertEqual(code, 1)
                self.assertIn("memory or swap", stderr)
                self.engine.assert_called_once()
                self.engine.reset_mock()
                self.assertFalse(self.output.exists())
        for report in (GuardReport(-15, 53, 0, ["memory guard"]), GuardReport(5, 10, 0)):
            with self.subTest(report=report):
                self.engine.side_effect = None
                self.engine.return_value = report
                self.assertEqual(self.command(cells="1:8K,4:8K")[0], 1)
                self.engine.assert_called_once()
                self.engine.reset_mock()

    def gguf_shards(self):
        shards = tuple(self.model / f"weights-q4-{index:05}-of-00003.gguf" for index in range(1, 4))
        for index in (2, 0, 1):
            shards[index].write_bytes(b"GGUF" + bytes([index]))
        return shards

    def test_gguf_directory_and_each_shard_share_the_full_weight_fingerprint(self):
        first, *rest = self.gguf_shards()
        code, _, error = self.command(series="vf_gguf")
        self.assertEqual(code, 0, error)
        self.assertEqual(self.engine.call_count, 2)
        for call in self.engine.call_args_list:
            self.assertEqual(bin_option(call.args[0], "--model"), str(first))
        original = self.output.read_bytes()

        other = self.model / "weights-q5.gguf"
        other.write_bytes(b"other weights")
        self.engine.reset_mock()
        for shard in (first, *rest):
            with self.subTest(shard=shard.name):
                code, _, error = self.command(series="vf_gguf", model_path=shard)
                self.assertEqual(code, 0, error)
        other.write_bytes(b"replaced other weights")
        self.assertEqual(self.command(series="vf_gguf", model_path=rest[-1])[0], 0)
        self.engine.assert_not_called()
        self.assertEqual(self.output.read_bytes(), original)

        rest[-1].write_bytes(b"GGUF\x03")
        code, _, error = self.command(series="vf_gguf", model_path=first)
        self.assertEqual(code, 1, error)
        self.assertIn("Existing receipt failed validation", error)
        self.engine.assert_not_called()
        self.assertEqual(self.output.read_bytes(), original)

    def test_gguf_rejects_missing_shards_and_ambiguous_directories_before_launch(self):
        first, middle, last = self.gguf_shards()
        middle.unlink()
        for source in (self.model, last):
            with self.subTest(source=source.name):
                code, _, error = self.command(series="vf_gguf", model_path=source)
                self.assertEqual(code, 1, error)
                self.assertIn("missing a regular shard file", error)
                self.assertIn(middle.name, error)
        middle.write_bytes(b"GGUF")
        (self.model / "weights-q5-00001-of-00002.gguf").write_bytes(b"GGUF")
        code, _, error = self.command(series="vf_gguf")
        self.assertEqual(code, 1, error)
        self.assertIn("multiple checkpoints", error)
        invalid = first.with_name("weights-00004-of-00003.gguf")
        invalid.write_bytes(b"GGUF")
        code, _, error = self.command(series="vf_gguf", model_path=invalid)
        self.assertEqual(code, 1, error)
        self.assertIn("Invalid GGUF shard filename", error)
        self.download.assert_not_called()
        self.engine.assert_not_called()

    def test_gguf_overlap_protects_all_shards_and_link_targets(self):
        first, _, last = self.gguf_shards()
        blob = self.root / "weight-blob"
        last.rename(blob)
        last.symlink_to(blob)
        original = blob.read_bytes()
        for source, destination in ((first, last), (first, blob), (last, first)):
            with self.subTest(source=source.name, destination=destination.name):
                code, _, error = self.command(
                    series="vf_gguf", model_path=source, extra=("--out", str(destination)),
                )
                self.assertEqual(code, 1, error)
                self.assertIn("must be outside the model", error)
        self.assertEqual(blob.read_bytes(), original)
        self.download.assert_not_called()
        self.engine.assert_not_called()

        adjacent = self.model / "receipt.json"
        code, _, error = self.command(
            series="vf_gguf", model_path=last, extra=("--out", str(adjacent)),
        )
        self.assertEqual(code, 0, error)
        self.assertTrue(adjacent.is_file())
        self.assertEqual(bin_option(self.engine.call_args.args[0], "--model"), str(first))

    def test_gguf_refuses_a_shard_change_during_conversion_or_measurement(self):
        first, _, last = self.gguf_shards()
        for changed_at in (1, 2):
            with self.subTest(changed_at=changed_at):
                self.engine.reset_mock()

                def engine(command, **kwargs):
                    result = self.text_engine(command, **kwargs)
                    if self.engine.call_count == changed_at:
                        last.write_bytes(last.read_bytes() + b"!")
                    return result

                self.engine.side_effect = engine
                code, _, error = self.command(series="vf_gguf", model_path=first)
                self.assertEqual(code, 1, error)
                self.assertIn("Benchmark inputs changed during the run", error)
                self.assertEqual(self.engine.call_count, changed_at)
                self.assertFalse(self.output.exists())

    def test_gguf_prewarm_and_cleanup_preserve_external_cache(self):
        cache = self.root / "cache"
        cache.mkdir()
        marker = cache / "keep"
        marker.write_text("external")
        (self.model / "test.gguf").write_bytes(b"GGUF")
        extra = ("--quant-cache", str(cache))
        self.download.side_effect = RuntimeError("download failed")
        self.assertEqual(self.command(series="vf_gguf", extra=extra)[0], 1)
        self.assertEqual(marker.read_text(), "external")
        self.download.side_effect = self.package
        code, _, error = self.command(series="vf_gguf", extra=extra)
        self.assertEqual(code, 0, error)
        self.assertEqual(marker.read_text(), "external")
        self.assertEqual(self.engine.call_count, 2)
        for call in self.engine.call_args_list:
            self.assertEqual(bin_option(call.args[0], "--quant-cache"), str(cache))
        self.assertEqual(list((self.repo / "target" / "vf-bench").iterdir()), [])

    def test_default_gguf_cache_has_an_ownership_marker_and_is_cleaned(self):
        (self.model / "test.gguf").write_bytes(b"GGUF")
        paths = []

        def engine(command, **kwargs):
            path = Path(bin_option(command, "--quant-cache"))
            self.assertTrue((path / ".vf-bench-owned").is_file())
            paths.append(path)
            return self.text_engine(command, **kwargs)

        self.engine.side_effect = engine
        self.assertEqual(self.command(series="vf_gguf")[0], 0)
        self.assertEqual(len(paths), 2)
        self.assertEqual(paths[0], paths[1])
        self.assertFalse(paths[0].exists())

    def test_image_profiles_pass_only_supported_flags_and_record_cli_seconds(self):
        for tag, name, steps, cfg, model_kind in (
            ("v0.0.55", "moss", "50", "3.0", "moss-image"),
            ("v0.0.56", "moss", "50", "3.0", "moss-image"),
            ("v0.0.56", "anima-turbo", "10", "1.0", "anima"),
            ("v0.0.56", "anima-base", "30", "4.0", "anima"),
            ("v0.0.56", "krea2", "8", "1.0", "krea2"),
            ("v0.0.56", "minimax-h3-image", "6", None, "minimax-h3-image"),
        ):
            with self.subTest(tag=tag, model=name):
                def engine(command, **kwargs):
                    prefix = ("vesperforge-image",) if tag == "v0.0.55" else ("vesperforge", "image")
                    self.assertEqual((Path(command[0]).name, *command[1:len(prefix)]), prefix)
                    self.assertEqual(command[len(prefix)], "--model")
                    if cfg is None:
                        for flag in ("--steps", "--sampler", "--cfg"):
                            self.assertNotIn(flag, command)
                    else:
                        self.assertEqual(bin_option(command, "--steps"), steps)
                        self.assertEqual(bin_option(command, "--cfg"), cfg)
                        self.assertEqual(bin_option(command, "--sampler"), "euler")
                    self.assertEqual(bin_option(command, "--seed"), "42")
                    self.assertEqual("--precision" in command, name == "moss")
                    self.assertEqual("--variant" in command, name == "krea2")
                    self.assertEqual("--shift" in command, name in ("moss", "anima-turbo", "anima-base"))
                    if name == "moss":
                        self.assertEqual(bin_option(command, "--precision"), "auto")
                    self.assertNotIn("--queue", command)
                    self.assertNotIn("--schedule", command)
                    Path(bin_option(command, "--output")).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
                    record = {"model": model_kind, "width": 512, "height": 512,
                              "steps": int(steps), "seconds": 23.5, "quantized_dit_layers": 2}
                    if cfg is not None:
                        record["sampler"] = "euler"
                    if name == "moss":
                        record = moss_record(width=512, height=512, **moss_run(seed=42))
                    json.dump(record, kwargs["stdout"])
                    return GuardReport(0, 14, 0)
                self.engine.side_effect = engine
                if cfg is None:
                    catalog_path = self.repo / "benchmarks/catalog.json"
                    catalog = json.loads(catalog_path.read_text())
                    machine = next(item for item in catalog["machines"] if item["id"] == "m5-pro")
                    machine["panels"].append({
                        "id": name, "modality": "image", "stops": ["512×512"], "streamTargets": {"1": "512×512"},
                    })
                    catalog_path.write_text(json.dumps(catalog))
                code, _, error = self.command(model=name, cells="1:512x512", extra=("--release", tag, "--overwrite"))
                self.assertEqual(code, 0, error)
                payload = self.read_receipt()
                self.assertEqual(payload["binarySha256"], "e" * 64)
                cell = payload["cells"][0]
                self.assertEqual(cell["metrics"], {"seconds": 23.5, "memory": 14})
                self.assertTrue({"inputTokens", "outputTokens"}.isdisjoint(cell))
                self.assertGreater(cell["wallSeconds"], 0)

    def test_image_profile_passes_component_overrides_for_minimax_h3(self):
        catalog_path = self.repo / "benchmarks/catalog.json"
        catalog = json.loads(catalog_path.read_text())
        machine = next(item for item in catalog["machines"] if item["id"] == "m5-pro")
        machine["panels"].append({
            "id": "minimax-h3-image", "modality": "image",
            "stops": ["512×512", "1024×1024"], "streamTargets": {"1": "1024×1024"},
        })
        catalog_path.write_text(json.dumps(catalog))
        blobs = self.root / "hf-blobs"
        blobs.mkdir()
        blob = blobs / "deadbeef01234567"
        blob.write_bytes(b"fixture")
        tf = self.model / "h3_nvfp4.safetensors"
        tf.symlink_to(blob)
        te = self.model / "qwen3_vl_nvfp4.safetensors"
        vae = self.model / "h3_vae_fp16.safetensors"
        tok = self.model / "tokenizer.json"
        for path in (te, vae, tok):
            path.write_bytes(b"fixture")
        seen = {}

        def engine(command, **kwargs):
            for flag in ("--transformer", "--text-encoder", "--vae", "--tokenizer"):
                seen[flag] = Path(bin_option(command, flag))
            Path(bin_option(command, "--output")).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
            json.dump({"model": "minimax-h3-image", "width": 512, "height": 512,
                       "steps": 6, "seconds": 19.2}, kwargs["stdout"])
            return GuardReport(0, 28, 0)

        self.engine.side_effect = engine
        code, _, error = self.command(
            model="minimax-h3-image", cells="1:512x512",
            extra=(
                "--release", "v0.0.56", "--overwrite",
                "--transformer", str(tf), "--text-encoder", str(te),
                "--vae", str(vae), "--tokenizer", str(tok),
            ),
        )
        self.assertEqual(code, 0, error)
        # Symlink filename (.safetensors) must be preserved rather than resolved to blobs/<hash>.
        self.assertEqual(seen, {
            "--transformer": tf.parent.resolve() / tf.name,
            "--text-encoder": te.resolve(),
            "--vae": vae.resolve(),
            "--tokenizer": tok.resolve(),
        })
        self.assertEqual(seen["--transformer"].suffix, ".safetensors")

        # Modifying an external component between cells must fail verification before writing cell 2.
        ext_tf = self.root / "external_h3_nvfp4.safetensors"
        ext_tf.write_bytes(b"v1-bytes")
        calls = 0

        def tamper_engine(command, **kwargs):
            nonlocal calls
            calls += 1
            width = int(bin_option(command, "--width"))
            height = int(bin_option(command, "--height"))
            Path(bin_option(command, "--output")).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
            json.dump({"model": "minimax-h3-image", "width": width, "height": height,
                       "steps": 6, "seconds": 19.2}, kwargs["stdout"])
            if calls == 1:
                ext_tf.write_bytes(b"v2-tampered-bytes")
            return GuardReport(0, 28, 0)

        self.engine.side_effect = tamper_engine
        code, _, error = self.command(
            model="minimax-h3-image", cells="1:512x512,1:1024x1024",
            extra=(
                "--release", "v0.0.56", "--overwrite",
                "--transformer", str(ext_tf), "--text-encoder", str(te),
                "--vae", str(vae), "--tokenizer", str(tok),
            ),
        )
        self.assertEqual(code, 1)
        self.assertIn("Benchmark inputs changed during the run", error)
        self.assertEqual(calls, 1)

        # Retargeting an external symlink from blob-A to blob-B between cells (leaving blob-A intact) must also fail.
        blob_a = blobs / "blob_a_unchanged"
        blob_b = blobs / "blob_b_replacement"
        blob_a.write_bytes(b"blob-a-bytes")
        blob_b.write_bytes(b"blob-b-bytes-longer")
        ext_link = self.root / "external_h3_link.safetensors"
        ext_link.symlink_to(blob_a)
        link_calls = 0

        def retarget_engine(command, **kwargs):
            nonlocal link_calls
            link_calls += 1
            width = int(bin_option(command, "--width"))
            height = int(bin_option(command, "--height"))
            Path(bin_option(command, "--output")).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
            json.dump({"model": "minimax-h3-image", "width": width, "height": height,
                       "steps": 6, "seconds": 19.2}, kwargs["stdout"])
            if link_calls == 1:
                ext_link.unlink()
                ext_link.symlink_to(blob_b)
            return GuardReport(0, 28, 0)

        self.engine.side_effect = retarget_engine
        code, _, error = self.command(
            model="minimax-h3-image", cells="1:512x512,1:1024x1024",
            extra=(
                "--release", "v0.0.56", "--overwrite",
                "--transformer", str(ext_link), "--text-encoder", str(te),
                "--vae", str(vae), "--tokenizer", str(tok),
            ),
        )
        self.assertEqual(code, 1)
        self.assertIn("Benchmark inputs changed during the run", error)
        self.assertEqual(link_calls, 1)

    def set_image_queue_plan(self, *, machine="m5-ultra", model="moss", series="vf", stop="1024×1024"):
        host_row = next(row for row in self.catalog["machines"] if row["id"] == machine)
        panel = next(row for row in host_row["panels"] if row["id"] == model)
        panel.setdefault("seriesStops", {}).setdefault(series, {})["4"] = [stop]
        self.catalog_path.write_text(json.dumps(self.catalog))
        spec = host_row["hwMatch"]
        self.hardware.side_effect = (
            hardware(spec["chip"], spec["memoryGiB"]) | {"hw.model": spec.get("modelIdentifier")}
        ).__getitem__

    def moss_queue_output(self, command):
        self.assertEqual((Path(command[0]).name, command[1]), ("vesperforge", "image"))
        self.assertNotIn("--output", command)
        self.assertNotIn("--seed", command)
        for flag, value in (("--width", "1024"), ("--height", "1024"), ("--steps", "50"),
                            ("--cfg", "3.0"), ("--shift", "5.0"), ("--sampler", "euler"),
                            ("--precision", "auto")):
            self.assertEqual(bin_option(command, flag), value)
        queue = Path(bin_option(command, "--queue"))
        prompt = Path(bin_option(command, "--prompt-file"))
        self.assertEqual(prompt.read_text(), (self.fixtures / "prompt.txt").read_text())
        jobs = json.loads(queue.read_text())
        self.assertEqual([job["seed"] for job in jobs], [42, 43, 44, 45])
        outputs = [Path(job["output"]) for job in jobs]
        self.assertEqual(len(set(outputs)), 4)
        self.assertTrue(all(path.parent == queue.parent and path.suffix == ".png" for path in outputs))
        for output in outputs:
            output.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
        record = moss_record(
            mode="serial_model_reuse", batch_size=1, seconds=100,
            images=[dict(job, seconds=12, **moss_run()) for job in jobs],
        )
        return record, [queue, prompt, *outputs]

    def test_moss_image_queue_uses_whole_run_timing_and_resumes_across_cell_filters(self):
        self.set_image_queue_plan()
        paths = []

        def engine(command, **kwargs):
            self.assertEqual(kwargs["max_phys_footprint_gib"], 218)
            if "--queue" in command:
                record, files = self.moss_queue_output(command)
                paths.extend(files)
            else:
                self.assertEqual(bin_option(command, "--seed"), "42")
                Path(bin_option(command, "--output")).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
                record = moss_record(**moss_run(seed=42))
            json.dump(record, kwargs["stdout"])
            return GuardReport(0, 37.5, 0)

        self.engine.side_effect = engine
        with mock.patch.object(measure, "time") as clock:
            clock.monotonic.side_effect = (2, 112)
            code, _, stderr = self.command(machine="m5-ultra", model="moss", cells="4:1024x1024")
        self.assertEqual(code, 0, stderr)
        self.engine.assert_called_once()
        queue = self.read_receipt()["cells"][0]
        self.assertEqual((queue["streams"], queue["stop"]), (4, "1024×1024"))
        self.assertEqual(queue["metrics"], {"seconds": 25, "memory": 37.5})
        self.assertEqual(queue["wallSeconds"], 110)
        self.assertTrue(all(not path.exists() for path in paths))

        code, _, stderr = self.command(machine="m5-ultra", model="moss", cells="1:1024x1024")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(self.engine.call_count, 2)
        single, saved_queue = self.read_receipt()["cells"]
        self.assertEqual(single["metrics"]["seconds"], 23.5)
        self.assertEqual(saved_queue, queue)
        with mock.patch.object(measure, "MOSS_QUEUE_SEEDS", (42, 43, 44, 46)):
            code, _, stderr = self.command(machine="m5-ultra", model="moss", cells="1:1024x1024")
        self.assertEqual(code, 1, stderr)
        self.assertIn("Existing receipt failed validation", stderr)
        self.assertEqual(self.engine.call_count, 2)

    def test_moss_image_queue_rejects_invalid_evidence_and_cleans_up(self):
        self.set_image_queue_plan()
        for case, edit, message in (
            ("mode", lambda record: record.update(mode="batch"), "planned serial queue"),
            ("batch", lambda record: record.update(batch_size=4), "planned serial queue"),
            ("count", lambda record: record["images"].pop(), "planned serial queue"),
            ("order", lambda record: record["images"].reverse(), "planned queue image"),
            ("seed", lambda record: record["images"][1].update(seed=42), "MOSS image 2 did not use seed 43"),
            ("image time", lambda record: record["images"][1].update(seconds=0), "planned queue image"),
            ("queue time", lambda record: record.update(seconds=float("inf")), "invalid duration"),
            ("PNG", None, "nonempty PNG"),
        ):
            with self.subTest(case=case):
                paths = []

                def engine(command, **kwargs):
                    record, files = self.moss_queue_output(command)
                    paths.extend(files)
                    if edit:
                        edit(record)
                    else:
                        files[-1].write_bytes(b"\x89PNG\r\n\x1a\n")
                    json.dump(record, kwargs["stdout"])
                    return GuardReport(0, 37.5, 0)

                self.engine.reset_mock()
                self.engine.side_effect = engine
                code, _, stderr = self.command(machine="m5-ultra", model="moss", cells="4:1024x1024,1:1024x1024")
                self.assertEqual(code, 1, stderr)
                self.assertIn(message, stderr)
                self.engine.assert_called_once()
                self.assertFalse(self.output.exists())
                self.assertTrue(all(not path.exists() for path in paths))

    def test_moss_single_and_queue_share_official_run_admission(self):
        self.set_image_queue_plan()
        exact = {"requested": "auto", "used": "exact"}
        fast = {"requested": "auto", "used": "fast"}
        run_cases = (
            ("sampler", {"sampler": "unipc"}, "planned euler sampler"),
            ("reduced steps", {"steps": 30}, "planned model, size and steps"),
            ("cfg", {"cfg": 1.0}, "planned cfg"),
            ("shift", {"shift": 3.0}, "planned shift"),
            ("run precision", {"precision": fast}, "planned precision"),
            *((f"{tier} preset", {"precision": {"requested": tier, "used": "auto"}, "steps": steps, "sampler": "unipc"},
               "planned model, size and steps") for tier, steps in (("fast", 30), ("veryfast", 15))),
            *((f"{tier} at 50 Euler steps", {"precision": {"requested": tier, "used": "auto"}}, "planned precision")
              for tier in ("fast", "veryfast")),
            ("cache delta", {"fast_cache_delta": 0.1}, "approximation or adapter"),
            ("missing cache delta", {"fast_cache_delta": ...}, "approximation or adapter"),
            ("edge steps", {"d1c_fp32_edge_steps": 2}, "approximation or adapter"),
            ("adapter", {"loras": [{"path": "example.safetensors"}]}, "approximation or adapter"),
            ("duration", {"seconds": 0}, "invalid duration"),
        )
        row_cases = (
            ("seed", {"seed": 7}, "did not use seed"),
            ("exact", {"precision": exact}, "planned precision"),
            ("fast", {"precision": fast}, "planned precision"),
            *((f"requested {tier}", {"precision": {"requested": tier, "used": "auto"}}, "planned precision")
              for tier in ("fast", "veryfast")),
            ("missing precision", {"precision": ...}, "planned precision"),
            ("short run", {"full_steps": 49}, "all 50 denoising steps"),
            ("missing steps", {"full_steps": ...}, "all 50 denoising steps"),
            *((name, {name: value}, f"zero {name}") for name in measure.MOSS_APPROXIMATION_COUNTERS
              for value in (1, False, ...)),
        )

        def edit(target, changes):
            for name, value in changes.items():
                if value is ...:
                    target.pop(name, None)
                else:
                    target[name] = value

        cases = [("official", None, {}, None)]
        cases += [(name, "run", changes, message) for name, changes, message in run_cases]
        cases += [(name, "row", changes, message) for name, changes, message in row_cases]
        for cells in ("1:1024x1024", "4:1024x1024"):
            for case, target, changes, message in cases:
                with self.subTest(cells=cells, case=case, changes=changes):
                    def engine(command, **kwargs):
                        if "--queue" in command:
                            record, _ = self.moss_queue_output(command)
                            row = record["images"][-1]
                        else:
                            Path(bin_option(command, "--output")).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
                            row = record = moss_record(**moss_run(seed=42))
                        edit(row if target == "row" else record, changes)
                        json.dump(record, kwargs["stdout"])
                        return GuardReport(0, 37.5, 0)

                    self.engine.side_effect = engine
                    self.output.unlink(missing_ok=True)
                    code, _, stderr = self.command(machine="m5-ultra", model="moss", cells=cells)
                    self.assertEqual(code, 0 if message is None else 1, stderr)
                    self.assertEqual(self.output.exists(), message is None)
                    if message is not None:
                        self.assertIn(message, stderr)

    def test_moss_resume_requires_the_same_admission_version(self):
        def engine(command, **kwargs):
            Path(bin_option(command, "--output")).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
            json.dump(moss_record(width=512, height=512, **moss_run(seed=42)), kwargs["stdout"])
            return GuardReport(0, 14, 0)

        def run(version):
            def digest(value):
                if version is None:
                    # Receipts written before the field existed have no version in their fingerprint.
                    value = value | {"cli": {k: v for k, v in value["cli"].items() if k != "admissionVersion"}}
                return receipt.digest(value)

            self.engine.reset_mock()
            with mock.patch.object(measure, "MOSS_ADMISSION_VERSION", version), \
                    mock.patch.object(cli, "digest", side_effect=digest):
                return self.command(model="moss", cells="1:512x512")

        self.engine.side_effect = engine
        current = measure.MOSS_ADMISSION_VERSION
        for saved, resumed in (
            (current, current), (None, current), (current, None), (current, current + 1), (current + 1, current),
        ):
            with self.subTest(saved=saved, resumed=resumed):
                self.output.unlink(missing_ok=True)
                code, _, stderr = run(saved)
                self.assertEqual(code, 0, stderr)
                self.engine.assert_called_once()
                before = self.output.read_bytes()
                code, _, stderr = run(resumed)
                self.assertEqual(code, 0 if saved == resumed else 1, stderr)
                if saved != resumed:
                    self.assertIn("Existing receipt failed validation", stderr)
                self.engine.assert_not_called()
                self.assertEqual(self.output.read_bytes(), before)

    def test_moss_used_precision_follows_the_panel_checkpoint(self):
        cell = measure.Cell(1, "1024×1024")
        output = self.root / "image.png"
        output.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
        for machine, used, accepted in (
            ("m5-pro", "auto", True), ("m5-pro", "exact", False),
            ("m6", "exact", False), ("m6", "auto", True), ("m6", "fast", False),
        ):
            with self.subTest(machine=machine, used=used):
                record = moss_record(**moss_run(seed=42, precision={"requested": "auto", "used": used}))
                expected = nullcontext() if accepted else self.assertRaisesRegex(ValueError, "precision")
                with expected:
                    measure.image_metrics(
                        record, cell, measure.IMAGES["moss"], (output,), 7, series="vf", machine=machine,
                    )

    def test_moss_image_queue_cleans_up_after_guard_stops_the_run(self):
        self.set_image_queue_plan()
        paths = []

        def engine(command, **kwargs):
            _, files = self.moss_queue_output(command)
            paths.extend(files)
            files[-1].unlink()
            return GuardReport(-15, 219, 0, ["memory guard"])

        self.engine.side_effect = engine
        code, _, stderr = self.command(machine="m5-ultra", model="moss", cells="4:1024x1024,1:1024x1024")
        self.assertEqual(code, 1, stderr)
        self.assertIn("Benchmark guard stopped the cell", stderr)
        self.engine.assert_called_once()
        self.assertFalse(self.output.exists())
        self.assertTrue(all(not path.exists() for path in paths))

    def test_image_queue_rejects_other_multi_image_cells_before_launch(self):
        for machine, model, series, stop in (
            ("m5-pro", "moss", "vf", "1024×1024"),
            ("m5-ultra", "moss", "vf", "512×512"),
            ("m5-ultra", "moss", "vf_bf16", "1024×1024"),
            ("m5-ultra", "anima-turbo", "vf", "1024×1024"),
        ):
            with self.subTest(machine=machine, model=model, series=series, stop=stop):
                self.set_image_queue_plan(machine=machine, model=model, series=series, stop=stop)
                for extra in ((), ("--dry-run",)):
                    code, _, stderr = self.command(machine=machine, model=model, series=series,
                                                   cells=f"4:{stop}", extra=extra)
                    self.assertEqual(code, 1, stderr)
                    self.assertIn("no multi-image adapter", stderr)
        self.download.assert_not_called()
        self.engine.assert_not_called()

    def test_model_content_keeps_receipts_from_buffered_hashes(self):
        with mock.patch.object(cli, "sha256_model_file", release.sha256_file):
            code, _, stderr = self.command()
            self.assertEqual(code, 0, stderr)
        original = self.output.read_bytes()

        with mock.patch.object(cli, "sha256_model_file", wraps=release.sha256_model_file) as hash_model:
            code, _, stderr = self.command()
            self.assertEqual(code, 0, stderr)
        hash_model.assert_called_once_with(self.model / "weights")
        self.engine.assert_called_once()
        self.assertEqual(self.output.read_bytes(), original)

    def test_checkpoint_rejects_unapproved_inputs_before_host_checks(self):
        approved = "Example/Model + Example/Adapter"
        private = "Example/Uncensored-Model"
        path = "/Users/example/weights"
        self.set_public_checkpoints("q27", {
            "vf": [approved, private, path, "Model"],
            "vf_gguf": ["Example/GGUF"],
        })
        for value, options in (
            ("", {"machine": "auto"}), (" ", {}), (approved.lower(), {}), (" " + approved, {}),
            ("Example/Model", {}), ("Example/Adapter + Example/Model", {}),
            ("Example/Model+Example/Adapter", {}), ("Example/GGUF", {}),
            ("Model", {}), (private, {"machine": "auto"}), (path, {}),
            ("https://huggingface.co/Example/Model", {}), ("lin@example.com", {}),
            (approved, {"series": "vf_gguf"}), (approved, {"model": "moss"}),
            (approved, {"machine": "m5-max"}),
        ):
            with self.subTest(value=value, options=options):
                code, stdout, stderr = self.command(**options, extra=("--checkpoint", value))
                self.assertEqual(code, 1, stderr)
                self.assertEqual(stdout, "")
                if value.strip():
                    self.assertNotIn(value, stderr)
        self.hardware.assert_not_called()
        self.omlx_endpoint.assert_not_called()
        self.download.assert_not_called()
        self.engine.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_checkpoint_stays_with_measured_cells_and_binds_resume_fingerprint(self):
        approved = "Example/Model + Example/Adapter"
        other = "Example/Original"
        self.set_public_checkpoints("q27", {"vf": [approved, other]})
        code, _, stderr = self.command()
        self.assertEqual(code, 0, stderr)
        legacy = self.output.read_bytes()
        self.assertNotIn("checkpoint", self.read_receipt())
        code, _, stderr = self.command()
        self.assertEqual(code, 0, stderr)
        self.assertEqual(self.output.read_bytes(), legacy)

        checkpoint = ("--checkpoint", approved)
        self.assertEqual(self.command(extra=checkpoint)[0], 1)
        self.assertEqual(self.output.read_bytes(), legacy)
        self.engine.assert_called_once()
        code, _, stderr = self.command(cells="4:8K", extra=(*checkpoint, "--overwrite"))
        self.assertEqual(code, 0, stderr)
        saved = self.output.read_bytes()
        payload = self.read_receipt()
        self.assertEqual(payload["checkpoint"], approved)
        self.assertEqual([cell["streams"] for cell in payload["cells"]], [4])
        self.assertNotIn("checkpoint", payload["cells"][0])

        code, _, stderr = self.command(machine="auto", cells="4:8K", extra=checkpoint)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(self.output.read_bytes(), saved)
        self.assertEqual(self.command(cells="4:8K")[0], 1)
        self.assertEqual(self.output.read_bytes(), saved)
        payload["checkpoint"] = other
        self.output.write_text(json.dumps(payload))
        code, _, stderr = self.command(cells="4:8K", extra=("--checkpoint", other))
        self.assertEqual(code, 1, stderr)
        self.assertIn("Existing receipt failed validation", stderr)
        self.assertEqual(self.engine.call_count, 2)

    def test_resume_reuses_exact_content_and_refuses_modified_inputs_or_evidence(self):
        self.assertEqual(self.command()[0], 0)
        original = self.output.read_bytes()
        self.assertEqual(self.command()[0], 0)
        self.engine.assert_called_once()
        self.assertEqual(self.command(extra=("--max-tokens", "64"))[0], 1)
        self.assertEqual(self.output.read_bytes(), original)
        for field, value in (
            ("inputTokens", [8193]), ("inputTokens", [True]), ("inputTokens", [11999, 11999]),
            ("inputTokens", [1]), ("outputTokens", [127]), ("outputTokens", [128.0]),
        ):
            with self.subTest(field=field, value=value):
                payload = json.loads(original)
                payload["cells"][0][field] = value
                self.output.write_text(json.dumps(payload))
                self.assertEqual(self.command()[0], 1)
        payload = json.loads(original)
        payload["cells"][0]["metrics"]["decode"] += 1
        self.output.write_text(json.dumps(payload))
        self.assertEqual(self.command()[0], 1)
        self.engine.assert_called_once()
        self.output.write_bytes(original)
        self.catalog["promptTokenRanges"]["8K"] = [6500, 12000]
        self.catalog_path.write_text(json.dumps(self.catalog))
        self.assertEqual(self.command()[0], 1)
        self.catalog["promptTokenRanges"]["8K"] = PROMPT_TOKEN_RANGES["8K"]
        self.catalog_path.write_text(json.dumps(self.catalog))
        (self.model / "weights").write_bytes(b"WEIGHTS")
        self.assertEqual(self.command()[0], 1)
        self.assertEqual(self.command(extra=("--overwrite",))[0], 0)
        self.assertNotEqual(self.output.read_bytes(), original)

    @unittest.skipUnless(shutil.which("node"), "checks the repository projector with Node")
    def test_receipt_resumes_and_ingests_through_real_node_projector(self):
        if "promptTokenRanges" not in cli.catalog_at(cli.ROOT):
            self.skipTest("Requires the companion catalog and projector changes")
        for file in ("benchmarks", "README.md", "site/public/og.png", "site/src/brand.js"):
            source, destination = cli.ROOT / file, self.repo / file
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination)
        code, _, error = self.command()
        self.assertEqual(code, 0, error)
        original = self.output.read_bytes()
        code, _, error = self.command(extra=("--ingest-repo", str(self.repo), "--sync-docs"))
        self.assertEqual(code, 0, error)
        self.assertEqual(self.output.read_bytes(), original)
        self.engine.assert_called_once()
        verify = subprocess.run(
            ["node", "benchmarks/verify.mjs"], cwd=self.repo, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(verify.returncode, 0, verify.stderr)
        result = json.loads((self.repo / "benchmarks/results/m5-pro/q27.json").read_text())
        projected = result["series"]["vf"]["streams"]["1"]["8K"]
        self.assertEqual(projected["engineVersion"], "99.0.0")
        measured = self.read_receipt()["cells"][0]
        for field in ("cellDigest", "inputTokens", "outputTokens"):
            self.assertEqual(projected["provenance"][field], measured[field])

    def test_partial_ingest_uses_only_saved_cells_and_preserves_failure_exit(self):
        def engine(command, **options):
            if bin_option(command, "--streams") == "4":
                return GuardReport(4, 10, 0)
            return self.text_engine(command, **options)

        self.engine.side_effect = engine
        with mock.patch.object(cli, "ingest", return_value=0) as ingest:
            code, _, stderr = self.command(cells="1:8K,4:8K", extra=("--ingest-repo", str(self.repo)))
            self.assertEqual(code, 1, stderr)
            ingest.assert_not_called()
            code, _, stderr = self.command(
                cells="1:8K,4:8K", extra=("--ingest-repo", str(self.repo), "--allow-partial-ingest"),
            )
            self.assertEqual(code, 1, stderr)
            ingest.assert_called_once_with(self.repo, self.output, sync=False)
        self.assertEqual([row["streams"] for row in self.read_receipt()["cells"]], [1])

    def test_cross_process_lock_returns_busy_and_keeps_the_lock_file(self):
        with host.host_lock():
            code, stdout, _ = self.command()
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(stdout)["status"], "YIELD_TO_DEV")
            result = subprocess.run(
                [sys.executable, "-B", "-c",
                 "from tools.vf_bench.host import host_lock, HostBusy\n"
                 "try:\n    with host_lock(): pass\nexcept HostBusy:\n    raise SystemExit(2)"],
                cwd=cli.ROOT, env=os.environ | {"HOME": str(self.root)}, timeout=10,
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
        self.assertTrue((self.root / ".cache/vesperforge-bench/host.lock").is_file())
        self.download.assert_not_called()


class ModelDigestTests(unittest.TestCase):
    def test_model_digest_hashes_empty_files_and_aligned_and_partial_blocks(self):
        block = 1024 * 1024
        payload = b"a" * block + b"b" * block + b"tail"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights"
            for size in (0, 4, block, block + 16 * 1024, len(payload)):
                with self.subTest(size=size):
                    data = payload[:size]
                    path.write_bytes(data)
                    self.assertEqual(release.sha256_model_file(path), hashlib.sha256(data).hexdigest())

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS F_NOCACHE")
    def test_model_digest_fails_on_premature_short_reads_and_closes_the_file(self):
        class ShortRead(io.FileIO):
            def readinto(self, buffer):
                return 1

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights"
            path.write_bytes(b"synthetic weights")
            source = ShortRead(path, "r")
            with mock.patch.object(Path, "open", return_value=source):
                with self.assertRaisesRegex(OSError, "Short read while hashing a model file"):
                    release.sha256_model_file(path)
            self.assertTrue(source.closed)


class HostAndArchiveTests(unittest.TestCase):
    def test_process_scan_finds_interpreted_and_native_competitors(self):
        commands = "\n".join(command.replace(" ", " 1 ", 1) for command in [
            "50 python3 python3 -m vllm.entrypoints.api_server",
            "51 python3 /opt/bench/bin/python3 /opt/bench/bin/omlx serve --port 18027",
            "52 python3 python3 -m sglang.launch_server",
            "53 uv uv run mflux-generate",
            "54 python3 python3 tools/lossy_gate.py",
            "55 native_model_check ./target/native_model_check",
            "56 clang /usr/bin/clang -c fixture.c",
            "57 clang++ /usr/bin/clang++ -c fixture.cc",
            "58 sd-cli /opt/bench/bin/sd-cli",
            "59 sd /opt/bench/bin/sd",
            "60 python3 python3 tools/vf_bench/cli.py run --model-path /fixture/vesperforge-local",
            "61 sh /bin/sh tools/bench run --model-path /fixture/vesperforge-wrapper",
            "62 cargo cargo test",
            "63 python3 python3 -m tools.vf_bench.cli run",
            "64 vim vim tools/sd-cli",
            "65 python3 python3 -c inspect vesperforge-unrelated",
        ])
        with (
            mock.patch.object(host.os, "getpid", return_value=62),
            mock.patch.object(host.os, "getloadavg", return_value=(0.25, 0.0, 0.0)),
            mock.patch.object(host.subprocess, "run", return_value=mock.Mock(stdout=commands)) as ps,
        ):
            load, names = host.dev_state()
        self.assertEqual(load, 0.25)
        self.assertEqual(ps.call_args.args[0], ["/bin/ps", "-ww", "-axo", "pid=,ppid=,comm=,args="])
        expected = ["clang", "clang++", "lossy_gate.py", "mflux-generate", "native_model_check",
                    "omlx", "sd", "sd-cli", "sglang.launch_server", "vllm.entrypoints.api_server"]
        self.assertEqual(host.competitors(names), expected)
        with mock.patch.object(host.subprocess, "run", return_value=mock.Mock(stdout=commands)):
            _, remaining = host.dev_state(ignored_pid=51)
        self.assertNotIn("omlx", host.competitors(remaining))
        self.assertIn("native_model_check", host.competitors(remaining))

    def test_process_scan_excludes_only_the_tracked_uv_parent_chain(self):
        tracked = [
            "41 1 uvx uvx omlx serve",
            "42 41 uv uv run omlx serve",
            "43 42 python3 python3 /opt/bench/bin/omlx serve",
        ]
        unrelated = ["45 1 uv uv run omlx serve", "46 45 python3 python3 /opt/bench/bin/omlx serve"]
        for other in ([], unrelated[:1], unrelated):
            with (
                self.subTest(other=other),
                mock.patch.object(host.os, "getpid", return_value=90),
                mock.patch.object(host.subprocess, "run", return_value=mock.Mock(stdout="\n".join(tracked + other))),
            ):
                _, names = host.dev_state(ignored_pid=43)
                self.assertEqual(host.competitors(names), ["omlx"] if other else [])
                _, unproven = host.dev_state(ignored_pid=44)
                self.assertEqual(host.competitors(unproven), ["omlx"])

    def test_load_settling_stops_on_deadline_or_competitor(self):
        for sample, now in (((5, set()), [0, 91]), ((5, {"cargo"}), [0])):
            with (
                self.subTest(sample=sample),
                mock.patch.object(host, "dev_state", return_value=sample),
                mock.patch.object(host, "time") as clock,
            ):
                clock.monotonic.side_effect = now
                with self.assertRaises(host.HostBusy):
                    host.require_idle(4, settle_s=90)
                clock.sleep.assert_not_called()

    def test_compute_overrides_are_removed_from_engine_environment(self):
        with mock.patch.dict(os.environ, {
            "VESPERFORGE_EXPERIMENT": "1", "DYLD_LIBRARY_PATH": "/fixture",
            "MLX_METAL_FAST_SYNCH": "1", "METAL_DEBUG_ERROR_MODE": "1", "MTL_DEBUG_LAYER": "1",
            "VF_BENCH_OMLX_API_KEY": "example-token", "PATH": "/fixture/bin",
        }, clear=True):
            self.assertEqual(release.clean_env(), {"PATH": "/fixture/bin"})

    def test_omlx_connection_refused_and_unknown_states_differ(self):
        with (
            mock.patch.object(host, "omlx_launch_agents", return_value=[]),
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(http.client, "HTTPConnection") as connection,
        ):
            request = connection.return_value
            request.connect.side_effect = ConnectionRefusedError
            self.assertFalse(host.omlx_online())
            request.connect.side_effect = TimeoutError
            with self.assertRaisesRegex(RuntimeError, "Unknown oMLX"):
                host.omlx_online()
            request.connect.side_effect = None
            request.getresponse.return_value.status = 503
            with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                host.omlx_online()

    def test_omlx_ports_include_all_valid_plists_and_defaults(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(host, "launchctl") as launch,
            mock.patch.object(host, "omlx_request", return_value=None) as probe,
        ):
            home = Path(directory)
            agents = home / "Library/LaunchAgents"
            agents.mkdir(parents=True)
            for label, args in (
                ("a.omlx", ["--port", "9876"]),
                ("b.omlx", ["--port=8765"]),
                ("c.omlx", ["--port", "8000"]),
                ("invalid.omlx", ["--port=xyz"]),
            ):
                (agents / f"{label}.plist").write_bytes(plistlib.dumps({"Label": label, "ProgramArguments": args}))
            (agents / "broken.omlx.plist").write_text("<plist><dict>")

            with mock.patch.object(Path, "home", return_value=home):
                with host.OmlxPauseGuard().paused() as watch:
                    self.assertIsNone(watch)
                self.assertEqual([call.args[0].port for call in probe.call_args_list], [9876, 8765, 8000, 18027])

                probe.side_effect = lambda endpoint: endpoint.port == 18027
                self.assertEqual(host.online_omlx().port, 18027)
                probe.side_effect = lambda endpoint: endpoint.port in (18027, 9876)
                with self.assertRaisesRegex(host.HostBusy, "Multiple oMLX endpoints"):
                    host.online_omlx()
                probe.reset_mock()
                self.assertIsNone(host.online_omlx("http://localhost:8080/custom"))
                self.assertEqual([call.args[0].port for call in probe.call_args_list], [8080])
                launch.assert_not_called()

    def test_omlx_uses_user_domain_and_checks_status_before_bootout(self):
        with tempfile.TemporaryDirectory() as directory:
            plist = Path(directory) / "test.omlx.plist"
            plist.write_bytes(plistlib.dumps({
                "Label": "example.omlx", "ProgramArguments": ["omlx", "serve", "--port", "18027"],
            }))
            headers = mock.patch.dict(os.environ, {
                "VF_BENCH_OMLX_PLIST": str(plist), "VF_BENCH_OMLX_API_KEY": "example-token",
            }, clear=True)
            owner = "user/501/example.omlx"
            with (
                headers,
                mock.patch.object(os, "getuid", return_value=501),
                mock.patch.object(http.client, "HTTPConnection") as connection,
                mock.patch.object(host, "omlx_pid", side_effect=[421, 421, 801]),
                mock.patch.object(host, "launchctl", side_effect=[
                    launch_result("gui/501/example.omlx", state="not running", pid=None, child_pid=421),
                    launch_result(owner), launch_result(owner), launch_result(), launch_result(),
                    launch_result(owner, pid=801),
                ]) as launch,
            ):
                service = connection.return_value
                service.connect.side_effect = [None, None, ConnectionRefusedError, ConnectionRefusedError, None]
                service.getresponse.return_value.status = 200
                service.getresponse.return_value.read.return_value = (
                    b'{"active_requests":0,"waiting_requests":0,"models_loading":0}'
                )
                with host.OmlxPauseGuard().paused("http://127.0.0.1:18027/health"):
                    self.assertEqual(launch.call_args, mock.call("bootout", owner))
                self.assertEqual(launch.call_args_list, [
                    mock.call("print", "gui/501/example.omlx"),
                    mock.call("print", owner),
                    mock.call("print", owner),
                    mock.call("bootout", owner),
                    mock.call("bootstrap", "user/501", str(plist.resolve())),
                    mock.call("print", owner),
                ])
                self.assertEqual(connection.call_args_list, [mock.call("127.0.0.1", 18027, timeout=2)] * 5)
                self.assertIn(mock.call("GET", "/api/status", headers={"Authorization": "Bearer example-token"}),
                              service.request.call_args_list)

    def test_omlx_monitor_only_for_unmatched_or_ambiguous_launch_agents(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        agents = [(Path("a.omlx.plist"), "a.omlx", None), (Path("b.omlx.plist"), "b.omlx", None)]
        idle = dict(active_requests=0, waiting_requests=0, models_loading=0, models_loaded=0,
                    model_memory_used=0, total_requests=0, uptime_seconds=20)
        for state, pid in (("not running", None), ("running", None), ("running", 422), ("running", 421)):
            with (
                self.subTest(state=state, pid=pid),
                mock.patch.object(host, "online_omlx", return_value=endpoint),
                mock.patch.object(host, "omlx_pid", return_value=421),
                mock.patch.object(host, "omlx_launch_agents", return_value=agents),
                mock.patch.object(host, "dev_state", return_value=(0, set())),
                mock.patch.object(host, "omlx_request", return_value=idle),
                mock.patch.object(host, "launchctl", side_effect=lambda _, service:
                                  launch_result(service, state=state, pid=pid, child_pid=421)) as launch,
            ):
                with host.OmlxPauseGuard().paused() as watch:
                    self.assertEqual(watch.pid, 421)
                self.assertEqual([call.args[0] for call in launch.call_args_list], ["print"] * 4)

    def test_omlx_active_waiting_or_loading_refuses_to_stop(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        for busy in ("active_requests", "waiting_requests", "models_loading"):
            counts = dict.fromkeys(("active_requests", "waiting_requests", "models_loading"), 0)
            counts[busy] = 1
            with (
                self.subTest(busy=busy),
                mock.patch.object(host, "online_omlx", return_value=endpoint),
                mock.patch.object(host, "omlx_pid", return_value=421),
                mock.patch.object(host, "omlx_launch_agents", return_value=[(Path("omlx.plist"), "test.omlx", None)]),
                mock.patch.object(host, "omlx_request", return_value=counts) as request,
                mock.patch.object(host, "launchctl", side_effect=[
                    launch_result(f"gui/{os.getuid()}/test.omlx"), launch_result(code=1),
                ]) as launch,
            ):
                with self.assertRaises(host.HostBusy):
                    with host.OmlxPauseGuard().paused():
                        self.fail("Measurement started with an in-flight request")
                request.assert_called_once_with(endpoint, status=True)
                self.assertEqual([call.args[0] for call in launch.call_args_list], ["print", "print"])

    def test_unmanaged_omlx_rejects_work_memory_and_unknown_counters(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        idle = dict(active_requests=0, waiting_requests=0, models_loading=0, models_loaded=0,
                    model_memory_used=0, total_requests=0, uptime_seconds=20)
        for fields, failure in (
            ({"active_requests": 1}, host.HostBusy),
            ({"models_loaded": 1}, host.HostBusy),
            ({"model_memory_used": 2048}, host.HostBusy),
            ({"model_memory_used": None}, RuntimeError),
            ({"uptime_seconds": None}, RuntimeError),
        ):
            with (
                self.subTest(fields=fields),
                mock.patch.object(host, "online_omlx", return_value=endpoint),
                mock.patch.object(host, "omlx_pid", return_value=421),
                mock.patch.object(host, "omlx_launch_agents", return_value=[]),
                mock.patch.object(host, "dev_state", return_value=(0, set())),
                mock.patch.object(host, "omlx_request", return_value=idle | fields),
                mock.patch.object(host, "launchctl") as launch,
            ):
                with self.assertRaises(failure):
                    with host.OmlxPauseGuard().paused():
                        self.fail("Measurement started without a proven idle oMLX listener")
                launch.assert_not_called()

    def test_unmanaged_omlx_requires_same_continuously_running_listener(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        idle = dict(active_requests=0, waiting_requests=0, models_loading=0, models_loaded=0,
                    model_memory_used=0, total_requests=7, uptime_seconds=20)
        with (
            mock.patch.object(host, "online_omlx", return_value=endpoint) as online,
            mock.patch.object(host, "omlx_pid", return_value=421) as pid,
            mock.patch.object(host, "dev_state", return_value=(0, set())) as devices,
            mock.patch.object(host, "omlx_request", return_value=idle) as status,
            mock.patch.object(host, "time") as clock,
        ):
            clock.monotonic.side_effect = [100, 100.2, 7300.5, 7300.7, 7310, 7310.2]
            watch = host.OmlxWatch(None, endpoint, 421)
            status.return_value = dict(idle, uptime_seconds=7219)
            watch.check()
            status.return_value = dict(idle, uptime_seconds=7227)
            with self.assertRaisesRegex(host.HostBusy, "uptime"):
                watch.check()
            devices.return_value = (0, {"omlx-server"})
            with self.assertRaisesRegex(host.HostBusy, "Another oMLX"):
                watch.check()
            pid.return_value = 422
            with self.assertRaisesRegex(host.HostBusy, "listener changed"):
                watch.check()
            online.return_value = None
            with self.assertRaisesRegex(host.HostBusy, "listener changed"):
                watch.check()

    def test_omlx_pid_requires_a_single_positive_tcp_listener(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        with mock.patch.object(host.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, "421\n", "")
            self.assertEqual(host.omlx_pid(endpoint), 421)
            for code, stdout, stderr in (
                (0, "", ""), (0, "0", ""), (0, "-1", ""), (0, "421\n422\n", ""),
                (1, "", ""), (0, "421", "permission denied"),
            ):
                with self.subTest(code=code, stdout=stdout, stderr=stderr):
                    run.return_value = subprocess.CompletedProcess([], code, stdout, stderr)
                    with self.assertRaisesRegex(host.HostBusy, "single oMLX listener"):
                        host.omlx_pid(endpoint)
            for error in (PermissionError, subprocess.TimeoutExpired(["lsof"], 5)):
                run.side_effect = error
                with self.assertRaisesRegex(host.HostBusy, "single oMLX listener"):
                    host.omlx_pid(endpoint)

    def test_omlx_rechecks_owner_before_pause(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        counts = dict.fromkeys(("active_requests", "waiting_requests", "models_loading"), 0)
        agent = (Path("omlx.plist"), "test.omlx", None)
        owner = f"gui/{os.getuid()}/test.omlx"
        with (
            mock.patch.object(host, "online_omlx", return_value=endpoint),
            mock.patch.object(host, "omlx_pid", return_value=421),
            mock.patch.object(host, "omlx_request", return_value=counts),
            mock.patch.object(host, "omlx_launch_agents", return_value=[agent]),
            mock.patch.object(host, "launchctl", side_effect=[
                launch_result(owner), launch_result(code=1), launch_result(owner, pid=422, child_pid=421),
            ]) as launch,
        ):
            with self.assertRaisesRegex(host.HostBusy, "launch agent changed"):
                with host.OmlxPauseGuard().paused():
                    self.fail("Measurement started after the launch agent changed")
            self.assertEqual([call.args[0] for call in launch.call_args_list], ["print"] * 3)

    def test_omlx_failed_bootout_or_still_online_prevents_measurement(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        counts = dict.fromkeys(("active_requests", "waiting_requests", "models_loading"), 0)
        agent = (Path("omlx.plist"), "test.omlx", None)
        owner = f"gui/{os.getuid()}/test.omlx"
        for bootout in (1, 0):
            calls = [launch_result(owner), launch_result(code=1), launch_result(owner),
                     launch_result(code=bootout), launch_result(owner)]
            with (
                self.subTest(bootout=bootout),
                mock.patch.object(host, "online_omlx", return_value=endpoint),
                mock.patch.object(host, "omlx_pid", return_value=421),
                mock.patch.object(host, "omlx_request", side_effect=lambda _, status=False: counts if status else True),
                mock.patch.object(host, "omlx_launch_agents", return_value=[agent]),
                mock.patch.object(host, "launchctl", side_effect=calls) as launch,
                mock.patch.object(host.time, "monotonic", side_effect=[0, 11]),
            ):
                with self.assertRaisesRegex(RuntimeError, "Could not pause|did not reach"):
                    with host.OmlxPauseGuard().paused():
                        self.fail("Measurement started while oMLX was online")
                self.assertNotIn("bootstrap", [call.args[0] for call in launch.call_args_list])

    def test_omlx_restore_does_not_bootstrap_over_another_listener(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        counts = dict.fromkeys(("active_requests", "waiting_requests", "models_loading"), 0)
        agent = (Path("omlx.plist"), "test.omlx", None)
        owner = f"gui/{os.getuid()}/test.omlx"
        with (
            mock.patch.object(host, "online_omlx", return_value=endpoint),
            mock.patch.object(host, "omlx_pid", side_effect=[421, 421, 422]),
            mock.patch.object(host, "omlx_request", side_effect=[counts, None, True]),
            mock.patch.object(host, "omlx_launch_agents", return_value=[agent]),
            mock.patch.object(host, "launchctl", side_effect=[
                launch_result(owner), launch_result(code=1), launch_result(owner), launch_result(),
                launch_result(owner, state="not running", pid=None),
            ]) as launch,
        ):
            with self.assertRaisesRegex(host.HostBusy, "does not own the listener during restoration"):
                with host.OmlxPauseGuard().paused():
                    pass
            self.assertEqual([call.args[0] for call in launch.call_args_list],
                             ["print", "print", "print", "bootout", "print"])

    def test_omlx_restore_failure_is_reported(self):
        endpoint = urlsplit("http://127.0.0.1:18027/health")
        counts = dict.fromkeys(("active_requests", "waiting_requests", "models_loading"), 0)
        agent = (Path("omlx.plist"), "test.omlx", None)
        owner = f"gui/{os.getuid()}/test.omlx"
        with (
            mock.patch.object(host, "online_omlx", return_value=endpoint),
            mock.patch.object(host, "omlx_pid", return_value=421),
            mock.patch.object(host, "omlx_request", side_effect=[counts, None, None]),
            mock.patch.object(host, "omlx_launch_agents", return_value=[agent]),
            mock.patch.object(host, "launchctl", side_effect=[
                launch_result(owner), launch_result(code=1), launch_result(owner), launch_result(),
                launch_result(code=1),
            ]) as launch,
        ):
            with self.assertRaisesRegex(RuntimeError, "Could not restore"):
                with host.OmlxPauseGuard().paused():
                    pass
            self.assertEqual([call.args[0] for call in launch.call_args_list],
                             ["print", "print", "print", "bootout", "bootstrap"])

    def test_release_checks_sha_version_and_layout(self):
        for version, image_binary in (("0.0.55", "vesperforge-image"), ("0.0.56", "vesperforge")):
            root_name = f"vesperforge-{version}-aarch64-apple-darwin"
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                archive = root / "fixture.tar.gz"
                files = ("bin/vesperforge", "lib/libmlx.dylib", "lib/libjaccl.dylib",
                         "lib/mlx.metallib", "include/mlx/runtime.h")
                if image_binary == "vesperforge-image":
                    files += ("bin/vesperforge-image",)
                with tarfile.open(archive, "w:gz") as tar:
                    for filename in files:
                        member = tarfile.TarInfo(f"{root_name}/{filename}")
                        if filename.startswith("bin/"):
                            version_line = f"{Path(filename).name} {version}"
                            contents = f"#!/bin/sh\nprintf '%s\\n' '{version_line}'\n".encode("ascii")
                        else:
                            contents = b"fixture"
                        member.size = len(contents)
                        member.mode = 0o755 if filename.startswith("bin/") else 0o644
                        tar.addfile(member, io.BytesIO(contents))
                sha = hashlib.sha256(archive.read_bytes()).hexdigest()

                def download(url, path):
                    self.assertIn(f"/v{version}/", url)
                    if path.suffix == ".sha256":
                        path.write_text(f"{sha}  {root_name}.tar.gz\n", encoding="ascii")
                    else:
                        shutil.copyfile(archive, path)

                with mock.patch.object(release, "download", side_effect=download) as fetch:
                    with release.owned_directory(root, "asset-") as stage:
                        with self.assertRaisesRegex(ValueError, "does not match"):
                            release.fetch_release(f"v{version}", "f" * 64, stage)
                        asset = release.fetch_release(f"v{version}", sha, stage, image=True)
                        self.assertEqual(asset.tarball_sha256, sha)
                        self.assertEqual(asset.binary(True).name, image_binary)
                        self.assertEqual(asset.binary_sha256, release.sha256_file(asset.root / "bin" / image_binary))
                        self.assertEqual(asset.binary(False).name, "vesperforge")
                        self.assertEqual(asset.version, f"vesperforge {version}")
                        self.assertTrue((asset.root / "include/mlx/runtime.h").is_file())
                        asset.binary(True).write_bytes(b"modified extraction")
                        fetch.reset_mock()
                        with release.owned_directory(root, "cached-") as reused:
                            cached = release.fetch_release(f"v{version}", sha, reused, image=True, cache=stage)
                            self.assertEqual(cached.binary_sha256, asset.binary_sha256)
                        fetch.assert_not_called()
                        self.assertEqual(asset.binary(True).read_bytes(), b"modified extraction")
                        (stage / (root_name + ".tar.gz")).write_bytes(b"modified archive")
                        with release.owned_directory(root, "cached-") as reused:
                            with self.assertRaisesRegex(ValueError, "does not match"):
                                release.fetch_release(f"v{version}", sha, reused, cache=stage)

    def test_tar_rejects_traversal_and_links(self):
        cases = [("/absolute", tarfile.REGTYPE), ("package/../escaped", tarfile.REGTYPE),
                 ("package/symlink", tarfile.SYMTYPE), ("package/hardlink", tarfile.LNKTYPE)]
        for name, kind in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                archive = root / "unsafe.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    member = tarfile.TarInfo(name)
                    member.type = kind
                    member.linkname = "../escaped"
                    tar.addfile(member)
                with self.assertRaisesRegex(ValueError, "unsafe"):
                    release.extract(archive, root, "package")

    def test_launcher_never_calls_system_python_without_clt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "test home"
            system = root / "system"
            brew = root / "brew"
            local = home / ".local/bin"
            managed = home / ".local/share/uv/python/cpython-3.12-macos-aarch64-none/bin"
            for folder in (system, brew, local, managed):
                folder.mkdir(parents=True)
            (system / "dirname").symlink_to(shutil.which("dirname"))
            launcher = root / "bench"
            source = (cli.ROOT / "tools/bench").read_text()
            source = source.replace("/opt/homebrew/bin", str(brew))
            source = source.replace("/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", str(system))
            source = source.replace("/usr/bin/xcode-select", str(system / "xcode-select"))
            source = source.replace("/usr/bin/python3", str(system / "python3"))
            launcher.write_text(source)

            def script(path, text):
                path.write_text("#!/bin/sh\n" + text + "\n")
                path.chmod(0o755)

            script(system / "xcode-select", "exit 1")
            marker = home / "system-started"
            script(system / "python3", ': > "$HOME/system-started"')
            env = os.environ | {"HOME": str(home), "PATH": str(system)}
            cmd = ["/bin/sh", str(launcher), "preflight", "argument with spaces"]

            def launch():
                return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=5)

            def assert_no_python():
                result = launch()
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("requires Python", result.stderr)
                self.assertFalse(marker.exists())

            def assert_selected(name):
                result = launch()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines()[-2:],
                                 [f"{name}:preflight", f"{name}:argument with spaces"])
                self.assertFalse(marker.exists())

            assert_no_python()
            script(managed / "python3", 'printf "managed:%s\\n" "$@"')
            (managed / "python3").chmod(0o644)
            assert_no_python()
            script(managed / "python3", '[ "$2" != "-c" ] || exit 1\nprintf "old:%s\\n" "$@"')
            assert_no_python()
            script(managed / "python3", 'printf "managed:%s\\n" "$@"')
            assert_selected("managed")
            script(local / "python3", 'printf "local:%s\\n" "$@"')
            assert_selected("local")
            script(brew / "python3", 'printf "brew:%s\\n" "$@"')
            assert_selected("brew")
            caller_path = root / "caller-bin"
            caller_path.mkdir()
            env["PATH"] = str(caller_path)
            script(caller_path / "uv", 'printf "uv:%s\\n" "$@"')
            assert_selected("uv")

    def test_package_prose_and_decoded_receipt_values_pass_redaction_rules(self):
        private = re.compile(r"/(?:Users|home|Volumes)/|uncensored|abliterated|[;·]", re.IGNORECASE)
        for path in (cli.ROOT / "tools/vf_bench").glob("*.py"):
            with self.subTest(path=path.name):
                self.assertIsNone(private.search(path.read_text()))
        for hidden in (
            "/Users/example/a", "/home/example/a", "/Volumes/example", "/private/var/example",
            "/var/folders/example", "Uncensored", "Abliterated", "lin@example.com",
            "\u00b7", "\u2022", "\u22c5", "a—b", "a–b", ";",
            "0.1.2.3", "10.0.0.1", "100.64.0.1", "127.0.0.1", "169.254.0.1", "172.31.0.1", "192.168.0.1",
            "[::]", "[::1]", "[fd00::1]", "[fe80::1]", "[::ffff:c0a8:1]",
        ):
            for payload in ({hidden: "x"}, {"text": [hidden]}):
                with self.subTest(hidden=hidden), self.assertRaises(ValueError):
                    receipt.check_public(json.loads(json.dumps(payload)))
        receipt.check_public(["8.8.8.8", "[2001:db8::1]", "v99.0.0", "session handoff", "—", "–"])
        previous_deny = os.environ.get("VF_BENCH_DENY")
        os.environ["VF_BENCH_DENY"] = "acme_secret\ncodename-x{1,3}\\b"
        try:
            for denied in ("ACME_SECRET tag", "codename-xx build"):
                for payload in ({denied: "x"}, {"text": [denied]}):
                    with self.subTest(denied=denied), self.assertRaises(ValueError):
                        receipt.check_public(json.loads(json.dumps(payload)))
            receipt.check_public(["acme public", "codename-xxxx"])
            os.environ["VF_BENCH_DENY"] = "[unclosed"
            with self.assertRaisesRegex(ValueError, "VF_BENCH_DENY"):
                receipt.check_public(["ok"])
        finally:
            if previous_deny is None:
                os.environ.pop("VF_BENCH_DENY", None)
            else:
                os.environ["VF_BENCH_DENY"] = previous_deny
