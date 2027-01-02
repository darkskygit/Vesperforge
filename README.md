# Vesperforge

Native long-context text, image and multi-session inference for Apple silicon.

Vesperforge runs mixture-of-experts and dense language models, image generation
and super-resolution on one Mac. It ships as a prebuilt command-line tool, an
OpenAI-compatible server and a coding agent with a Web client.

[Website and benchmarks](https://vesperforge.dev) |
[Quickstart](#quickstart) |
[Documentation](#documentation)

<!-- benchmarks:hero -->
Qwen4-35B-A3B on a 256 GB Mac Studio with Apple M5 Ultra, at 1M tokens of context per session:

| Sessions | Prefill | Decode | Peak memory |
| --: | --: | --: | --: |
| 1 | 8,062.2 tok/s | 287.9 tok/s | 62.9 GiB |
| 4 | 7,501.9 tok/s | 368.5 tok/s | 126.9 GiB |
<!-- /benchmarks:hero -->

## Highlights

- **Full context.** Sessions can use the whole context window that a checkpoint
  declares, 1M tokens and more. The memory budget is the only other limit.
- **Shared batches.** Concurrent sessions share each read of the model weights
  and keep speculative decoding on. A long prompt does not block a short one.
- **Bounded memory.** Large embedding tables stay in memory while there is room
  and stream from disk when memory gets tight. Active sessions keep running.
- **Reusable prompts.** The command line and the server can store prompt
  prefixes on disk and restore them, so a repeated prompt skips that work.
- **One install.** Text, vision, image generation, super-resolution, the HTTP
  server and the agent come in one package. Python is not required.

## Quickstart

Vesperforge needs Apple silicon and macOS 26.2 or newer. It is tuned for
M5-series chips. It also runs on M1 to M4, with lower performance on some paths.

### Install

```sh
brew tap darkskygit/vesperforge https://github.com/darkskygit/Vesperforge
brew install vesperforge
```

You can also download the archive and its `.sha256` file from
[GitHub releases](https://github.com/darkskygit/Vesperforge/releases). Check it
with `shasum -a 256 -c`, unpack it and run the tools in `bin/`. Keep the unpacked
directory together, because the tools load Apple MLX from `lib/` and `include/`.

### Ask a model

Download a supported checkpoint first. Vesperforge does not distribute weights.

```sh
vesperforge --model ~/models/Qwen4-35B-A3B \
  --prompt 'Explain unified memory in two sentences.'
```

Attach a picture with `--image`:

```sh
vesperforge --model ~/models/Qwen4-35B-A3B \
  --image photo.png --prompt 'Describe this photo.'
```

See the [command-line guide](docs/cli.md) for sampling, JSON output and batches.

### Start the server

```sh
vesperforge serve --model ~/models/Qwen4-35B-A3B --model-id qwen4 --port 8080
```

Then call it from another terminal, or point any OpenAI client at
`http://127.0.0.1:8080/v1`:

```sh
curl http://127.0.0.1:8080/v1/responses \
  -H 'content-type: application/json' \
  -d '{"model": "qwen4", "input": "Hello"}'
```

To serve several models, list them in a configuration file and pass it with
`--config serve.toml`. See the [operations guide](docs/operations.md).

### Generate an image

```sh
vesperforge image --model ~/models/Krea-2 --variant turbo \
  --prompt 'A stone lighthouse above calm turquoise water at sunrise.' \
  --output lighthouse.png
```

See the [image guide](docs/images.md) for image options and super-resolution.

### Run the agent

Keep the server running, then start the agent and open `http://127.0.0.1:7878`:

```sh
vesperforge-harness serve --base-url http://127.0.0.1:8080/v1 --model qwen4
```

The agent works with any compatible model endpoint and does not need MLX. If the
endpoint serves one request at a time, add `--streams 1` so that team runs share
it fairly. See
[agent installation and startup](docs/harness/architecture.md#12-distribution-and-source-builds).

## Supported models

| Model | Type | Context or size | Inputs | Weights |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | Mixture of experts | 1M tokens | Text, images | SafeTensors, GGUF |
| Qwen3.8-Flash-Next | Mixture of experts | 1M tokens | Text, images | SafeTensors, GGUF |
| GLM-5.3-Flash | Mixture of experts | 200K to 1M tokens | Text, images | SafeTensors, GGUF |
| DeepSeek-V4.1-Flash | Mixture of experts | 200K to 1M tokens | Text | SafeTensors |
| Ling-3.2-air | Mixture of experts | 1M tokens | Text | SafeTensors |
| Inkling-2-Mini | Looped mixture of experts | 1M tokens | Text | SafeTensors |
| ERNIE-5.5-Flash-Preview | Mixture of experts | 200K to 1M tokens | Text | SafeTensors |
| Qwen3.8-27B | Dense | 262K to 1M tokens | Text, images | SafeTensors, GGUF |
| MOSS-Image | Image generation | 1024 × 1024 | Text to image | SafeTensors, LoRA |
| MiniMax-H3-Image | Image generation | 1024 × 1024 | Text to image | SafeTensors |
| Anima (Base, Turbo, 2.9B) | Image generation | 1024 × 1024 | Text to image | SafeTensors, LoRA |
| Krea 2 (Raw, Turbo) | Image generation | 1024 × 1024 | Text to image | SafeTensors, LoRA |
| Real-ESRGAN, Real-CUGAN | Super-resolution | 2×, 3×, 4× | Image to image | SafeTensors, PyTorch |

- Image input needs a SafeTensors checkpoint. GGUF checkpoints accept text only.
- Official DeepSeek-V4.1-Flash weights need one conversion with
  `vesperforge quantize` before they load.
- Image sizes are defaults. Other sizes work within the limits of each model.

See [models and checkpoints](docs/models.md) for formats, quantization layouts,
model notes and conversion.

## Performance and precision

Published numbers come from official release binaries with default settings.
Each result records the engine version and the checkpoint when they are known.
Text prefill counts prompt tokens, and decode counts generated tokens across all
sessions. Peak memory is the physical footprint of the whole process.

| `--precision` | Use it for | Behavior |
| --- | --- | --- |
| `auto` (default) | Daily use | Exact kernels, plus a short list of faster paths checked against a reference |
| `exact` | Reproducible runs | The same input gives the same tokens at every batch width |
| `fast` | Reserved for more certified paths | Same as `auto` for text today |
| `veryfast` | Faster long-context prefill | Certified higher-throughput paths such as DeepSeek-V4.1 INT8 prefill, inheriting `fast` and `auto` elsewhere |

Compare models, Macs and other runtimes at
[vesperforge.dev](https://vesperforge.dev). The data is in
[`benchmarks/results/`](benchmarks/results/), and the method is in the
[benchmark guide](docs/benchmarks.md). To measure your own Mac, run
`vesperforge probe`.

## Documentation

**Use Vesperforge**

- [Command line](docs/cli.md): prompts, batches, precision and speculative decoding
- [Models and checkpoints](docs/models.md): formats, model notes and conversion
- [Images](docs/images.md): image generation, super-resolution and image jobs
- [Operations](docs/operations.md): server configuration, memory and storage
- [Text API](docs/text-api.md): Responses, Chat Completions and WebSocket contracts

**Use and extend the agent**

- [Agent architecture](docs/harness/architecture.md): sessions, plugins, sandbox and startup
- [Agent design system](docs/harness/design-system.md): layout, components and keyboard map

**Understand the engine**

- [Architecture](docs/architecture.md): batching, precision rules and memory
- [Runtime](docs/runtime.md): scheduler, commit order and prompt snapshots
- [Context store](docs/context-store.md): the on-disk format for prompt prefixes
- [Benchmarks](docs/benchmarks.md): method, metrics and reproduction
- [Probe](docs/probe.md): kernel and memory measurements for one Mac

## Build from source

You need Apple silicon, Rust 1.92 or newer and the Apple MLX headers and
libraries. The first command fetches the MLX version that the release uses.

```sh
tools/release.sh mlx target && export MLX_ROOT="$PWD/target/mlx"
cargo build --workspace --bins --release --locked
DYLD_LIBRARY_PATH="$MLX_ROOT/lib" cargo test --workspace --lib --bins --tests --release --locked
```

Binaries go to `target/release/`. Without `MLX_ROOT`, the build looks for the MLX
that ships inside an installed [oMLX](https://github.com/jundot/omlx) app. To
build the agent with its Web client, follow the
[source build steps](docs/harness/architecture.md#12-distribution-and-source-builds).

## License

Vesperforge is licensed under the GNU Affero General Public License v3.0 only
(`AGPL-3.0-only`). See [LICENSE](LICENSE). Code under `native/vendor/` keeps its
upstream Apache-2.0 or MIT license. [THIRD_PARTY.md](THIRD_PARTY.md) lists
dependencies and their licenses.
