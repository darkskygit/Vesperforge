import base64
from contextlib import redirect_stdout
import http.server
import io
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import zlib

from tools import validate


FAKE_CLI = r'''
import argparse
import json
from pathlib import Path
import re
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--prompt", required=True)
parser.add_argument("--image")
parser.add_argument("--model")
parser.add_argument("--max-tokens", type=int)
parser.add_argument("--dry-run", action="store_true")
parser.add_argument("--json", action="store_true", required=True)
args = parser.parse_args()
if args.dry_run:
    marker = "<|vision_start|><|image_pad|><|vision_end|>" if args.image else ""
    print(json.dumps({"prompt": marker + args.prompt, "prompt_tokens": 2,
                      "token_ids": [10, 11], "eos_token_ids": [12]}))
elif args.model and Path(args.model).name == "broken":
    print("native load failed", file=sys.stderr)
    sys.exit(7)
else:
    assert args.max_tokens == 48
    count = 2
    if "from top to bottom" in args.prompt:
        answer = json.dumps(re.findall(r"Row [0-9]+: (\w+-\d+)", args.prompt))
        count = 20
    elif args.image and Path(args.image).name == "03.png":
        answer = json.dumps(["triangle", "circle", "square"])
        count = 9
    elif args.image:
        answer = "red." if Path(args.image).name == "01.png" else "blue."
    else:
        answer = re.search(r"North gate code: (\w+)", args.prompt)[1] + "."
    if args.model and Path(args.model).name == "short":
        count = 2
    print(json.dumps({"text": answer, "prompt_tokens": 15,
                      "generated_tokens": count, "stop_reason": "eos"}))
'''


def pixels(path):
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    chunks = {}
    offset = 8
    while offset < len(raw):
        size, kind = struct.unpack_from(">I4s", raw, offset)
        data_start = offset + 8
        chunks[kind] = raw[data_start:data_start + size]
        offset += size + 12
    width, height = struct.unpack_from(">II", chunks[b"IHDR"])
    decoded = zlib.decompress(chunks[b"IDAT"])
    assert len(decoded) == (width * 3 + 1) * height

    def pixel(x, y):
        start = y * (width * 3 + 1) + 1 + x * 3
        return tuple(decoded[start:start + 3])

    return pixel


class HarnessTests(unittest.TestCase):

    def setUp(self):
        validate.VALIDATION.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(prefix=".test-", dir=validate.VALIDATION)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.runs = self.root / "runs"
        validation = patch.object(validate, "VALIDATION", self.runs)
        validation.start()
        self.addCleanup(validation.stop)
        self.binary = self.root / "vesperforge"
        self.binary.write_text(f"#!{sys.executable}\n" + FAKE_CLI, encoding="utf-8")
        self.binary.chmod(0o700)

    def run_harness(self, *args, exit_code=0):
        before = set(self.runs.glob("*/report.json"))
        output = io.StringIO()
        with redirect_stdout(output):
            status = validate.main(list(map(str, args)))
        self.assertEqual(status, exit_code, output.getvalue())
        paths = set(self.runs.glob("*/report.json")) - before
        self.assertEqual(len(paths), 1)
        path = paths.pop()
        return path, json.loads(path.read_text())

    def test_fixture_shapes_and_swap(self):
        path, report = self.run_harness("fixtures")
        first, second, distractor, _, shapes = report["inputs"][2:]
        self.assertEqual(first["prompt"], second["prompt"])
        self.assertEqual(first["image_sha256"], distractor["image_sha256"])
        a = pixels(path.parent / first["image"])
        b = pixels(path.parent / second["image"])
        self.assertEqual((a(60, 80), b(60, 80)), ((220, 28, 35), (21, 75, 219)))
        self.assertEqual((a(160, 80), b(160, 80)), ((21, 75, 219), (220, 28, 35)))
        self.assertEqual(a(2, 2), b(2, 2))
        grayscale = pixels(path.parent / shapes["image"])
        for x in (45, 112, 179):
            self.assertEqual(grayscale(x, 80), (20, 20, 20))
        self.assertEqual(grayscale(15, 50), (248, 248, 248))
        self.assertEqual(grayscale(150, 52), (20, 20, 20))

    def test_cli_dry_run_and_failure_artifacts(self):
        _, dry = self.run_harness("dry-run", "--binary", self.binary)
        self.assertEqual([outcome["status"] for outcome in dry["results"]], ["pass"] * 7)

        path, failed = self.run_harness("candidate", "--binary", self.binary,
                                        "--model", self.root / "broken", exit_code=1)
        self.assertEqual([outcome["status"] for outcome in failed["results"]], ["error"] * 7)
        self.assertIn("status 7", failed["results"][0]["error"])
        self.assertEqual((path.parent / "text-a" / "stderr.txt").read_text(), "native load failed\n")

    def test_scores_only_excludes_generated_text_and_logs(self):
        path, report = self.run_harness("candidate", "--scores-only", "--binary", self.binary)
        self.assertEqual([outcome["status"] for outcome in report["results"]], ["pass"] * 7)
        self.assertTrue(all("text" not in row and "answer" not in row for row in report["results"]))
        self.assertEqual({entry.name for entry in path.parent.iterdir()}, {"report.json", "fixtures"})

    def test_correct_sequence_requires_multiple_generated_tokens(self):
        _, report = self.run_harness("candidate", "--binary", self.binary,
                                     "--model", self.root / "short", exit_code=1)
        for outcome in report["results"][-2:]:
            self.assertEqual(outcome["status"], "wrong")
            self.assertIn("generated tokens", outcome["detail"])

    def test_reference_and_offline_comparison(self):
        requests = []

        class Reference(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                content = body["messages"][0]["content"]
                if isinstance(content, str) and "from top to bottom" in content:
                    answer = json.dumps(re.findall(r"Row [0-9]+: (\w+-\d+)", content))
                elif isinstance(content, str):
                    answer = re.search(r"North gate code: (\w+)", content)[1]
                elif "stale note" in content[1]["text"]:
                    answer = "green"
                else:
                    uri = content[0]["image_url"]["url"]
                    answer = image_answers[uri]
                response = json.dumps({
                    "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 20 if answer.startswith("[") else 1},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, _format, *_args):
                pass

        candidate_path, _ = self.run_harness("candidate", "--binary", self.binary)
        image_answers = {
            "data:image/png;base64," + base64.b64encode(
                (candidate_path.parent / "fixtures" / filename).read_bytes()).decode("ascii"): answer
            for filename, answer in (
                ("01.png", "red"), ("02.png", "blue"),
                ("03.png", json.dumps(["triangle", "circle", "square"])),
            )
        }
        with http.server.HTTPServer(("127.0.0.1", 0), Reference) as reference:
            server = threading.Thread(target=reference.serve_forever, daemon=True)
            server.start()
            try:
                reference_path, result = self.run_harness(
                    "reference", "--url", f"http://127.0.0.1:{reference.server_port}/v1/chat/completions",
                    "--model", "local-test", exit_code=1
                )
            finally:
                reference.shutdown()
                server.join()

        self.assertEqual(len(requests), 7)
        for request in requests:
            self.assertEqual(request["temperature"], 0)
            self.assertEqual(request["max_tokens"], 48)
            self.assertFalse(request["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(result["results"][4]["status"], "wrong")
        self.assertEqual({entry.name for entry in reference_path.parent.iterdir()},
                         {"report.json", "fixtures"})
        comparison_path, comparison = self.run_harness("compare", candidate_path, reference_path)
        self.assertEqual([row["outcome"] for row in comparison["results"]],
                         ["both_pass"] * 4 + ["candidate_only"] + ["both_pass"] * 2)
        self.run_harness("fixtures")
        current = json.loads((self.runs / "current.json").read_text())
        self.assertEqual(self.runs / current["report"], comparison_path)
        self.assertEqual((current["mode"], current["status"]), ("compare", "pass"))


if __name__ == "__main__":
    unittest.main()
