#!/usr/bin/env python3
"""Create an indexed Vesperforge decode overlay. Requires NumPy."""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

import numpy as np


GROUP = 64
GIB = 1 << 30
SHARD_LIMIT = 4 * GIB
OVERLAY_LIMIT = 15 * GIB
CHUNK_ELEMENTS = 1 << 19
PARTS = ("weight", "scales", "biases")
INDEX_NAME = "model.safetensors.index.json"
DTYPES = {"U32": "<u4", "BF16": "<u2", "F16": "<f2", "F32": "<f4"}
PROFILES = {"hi6": 6, "hi5": 5, "hi4": 4}
FAMILIES = {"glm5_next": "glm53", "qwen4_exp": "flash"}
GLM_LAYER = r"model\.language_model\.layers\.(\d+)\."
FLASH_LAYER = r"language_model\.model\.layers\.(\d+)\."
GLM_HOT = re.compile(
    GLM_LAYER
    + r"(self_attn\.(?:[qkvo]_proj|g_a_proj|q_[ab]_proj|kv_a_proj_with_mqa)"
      r"|mlp\.(?:gate|up|down)_proj)"
)
FLASH_HOT = re.compile(
    FLASH_LAYER
    + r"(self_attn\.[qkvo]_proj|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))"
)


def hot_prefix(prefix, family, layers):
    match = (GLM_HOT if family == "glm53" else FLASH_HOT).fullmatch(prefix)
    if not match or int(match[1]) >= layers:
        return False
    if family == "glm53":
        layer, leaf = int(match[1]), match[2]
        if leaf.startswith("mlp."):
            return layer < 3
    return True


def unpack_codes(weight, bits):
    width = weight.shape[-1] * 32 // bits
    positions = np.arange(width, dtype=np.uint32) * bits
    words, shifts = positions // 32, positions % 32
    codes = weight[:, words] >> shifts
    cross = shifts + bits > 32
    codes[:, cross] |= weight[:, words[cross] + 1] << (32 - shifts[cross])
    return codes & ((1 << bits) - 1)


def pack_codes(codes, bits):
    # A group of 32 codes occupies exactly bits consecutive little-endian words.
    # Q6 is also four codes per three bytes and Q5 eight codes per five bytes.
    blocks = codes.reshape(codes.shape[0], -1, 32).astype(np.uint32, copy=False)
    words = np.zeros((*blocks.shape[:2], bits), dtype="<u4")
    for i in range(32):
        word, shift = divmod(i * bits, 32)
        words[..., word] |= blocks[..., i] << shift
        if shift + bits > 32:
            words[..., word + 1] |= blocks[..., i] >> (32 - shift)
    return words.reshape(codes.shape[0], -1)


def fp32(values, dtype):
    if dtype == "BF16":
        return (values.astype(np.uint32) << 16).view(np.float32)
    return values.astype(np.float32, copy=False)


def store_float(values, dtype):
    if dtype == "BF16":
        words = values.view(np.uint32)
        # Round to nearest, ties to even, before discarding the low 16 bits.
        return ((words + 0x7FFF + ((words >> 16) & 1)) >> 16).astype("<u2")
    return values.astype(DTYPES[dtype])


def dequantize(weight, scale, bias, bits, group, dtype):
    codes = unpack_codes(weight, bits).reshape(*scale.shape, group)
    dense = codes.astype(np.float32) * fp32(scale, dtype)[..., None]
    dense += fp32(bias, dtype)[..., None]
    return dense.reshape(weight.shape[0], -1)


def quantize(dense, bits, dtype):
    # Match MLX affine_quantize on FP32 input, then store coefficients in the
    # original checkpoint dtype so MLX keeps the activation dtype on decode.
    groups = dense.reshape(dense.shape[0], -1, GROUP)
    low, high = groups.min(axis=-1), groups.max(axis=-1)
    prefer_low = np.abs(low) > np.abs(high)
    bins = (1 << bits) - 1
    scale = np.maximum((high - low) / np.float32(bins), np.float32(1e-7))
    scale = np.where(prefer_low, scale, -scale)
    edge = np.where(prefer_low, low, high)
    q0 = np.rint(edge / scale)
    np.divide(edge, q0, out=scale, where=q0 != 0)
    bias = np.where(q0 == 0, np.float32(0), edge)
    codes = np.clip(np.rint((groups - bias[..., None]) / scale[..., None]), 0, bins)
    return (pack_codes(codes.astype(np.uint32).reshape(dense.shape), bits),
            store_float(scale, dtype), store_float(bias, dtype))


@dataclass(frozen=True)
class Tensor:
    path: Path
    offset: int
    dtype: str
    shape: tuple

    def mmap(self):
        return np.memmap(self.path, mode="r", offset=self.offset,
                         dtype=DTYPES[self.dtype], shape=self.shape)


def read_tensor(path, name, headers):
    if path not in headers:
        with path.open("rb") as source:
            size = struct.unpack("<Q", source.read(8))[0]
            if size > 100_000_000:
                raise ValueError(f"invalid safetensors header length in {path}")
            headers[path] = (8 + size, json.loads(source.read(size)), path.stat().st_size)
    start, header, file_size = headers[path]
    desc = header[name]
    shape, dtype = tuple(desc["shape"]), desc["dtype"]
    first, last = desc["data_offsets"]
    if (dtype not in DTYPES or len(shape) != 2 or min(shape) <= 0
            or not 0 <= first <= last <= file_size - start
            or last - first != math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize):
        raise ValueError(f"invalid affine matrix tensor {name}")
    return Tensor(path, start + first, dtype, shape)


@dataclass(frozen=True)
class Projection:
    prefix: str
    parts: tuple
    source_bits: int
    source_group: int
    bits: int
    width: int

    def descriptors(self):
        rows = self.parts[0].shape[0]
        dtype = self.parts[1].dtype
        width = self.width // GROUP
        for suffix, columns, kind in zip(PARTS, (self.width * self.bits // 32, width, width),
                                         ("U32", dtype, dtype)):
            yield f"{self.prefix}.fast.{suffix}", (rows, columns), kind


def plan_projections(config, names, source, family, bits, include, exclude):
    text = config.get("text_config", config)
    layers = text.get("num_hidden_layers", 45 if family == "glm53" else 48)
    quant = config.get("quantization", config.get("quantization_config", {}))
    headers = {}
    for name in sorted(names):
        if not name.endswith(".weight"):
            continue
        prefix = name.removesuffix(".weight")
        if (not hot_prefix(prefix, family, layers)
                or (include and not include.search(prefix))
                or (exclude and exclude.search(prefix))):
            continue
        keys = tuple(f"{prefix}.{part}" for part in PARTS)
        if keys[1] not in names and keys[2] not in names:
            continue
        spec = quant.get(prefix, quant)
        group = spec.get("group_size", quant.get("group_size", GROUP))
        if spec.get("mode", quant.get("mode", "affine")) != "affine":
            continue
        if group not in (32, 64, 128):
            raise ValueError(f"invalid source affine group size for {prefix}")
        parts = tuple(read_tensor(source / names[key], key, headers) for key in keys)
        weight, scale, bias = parts
        width = scale.shape[1] * group
        source_bits, remainder = divmod(weight.shape[1] * 32, width)
        if (remainder or source_bits not in (2, 3, 4, 5, 6, 8)
                or weight.dtype != "U32" or scale.dtype == "U32"
                or scale.dtype != bias.dtype or scale.shape != bias.shape
                or weight.shape[0] != scale.shape[0]
                or spec.get("bits", source_bits) != source_bits):
            raise ValueError(f"invalid source affine geometry for {prefix}")
        if source_bits > bits and width % GROUP == 0:
            yield Projection(prefix, parts, source_bits, group, bits, width)


def shard_layout(shard):
    header = {}
    offset = 0
    for proj in shard:
        for name, shape, dtype in proj.descriptors():
            nbytes = math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
    body = json.dumps(header, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 8)
    return header, struct.pack("<Q", len(body)) + body, offset


def plan_shards(projections, limit):
    shard = []
    for proj in projections:
        _, header, payload = shard_layout([*shard, proj])
        if len(header) + payload > limit:
            if shard:
                yield shard
            shard = []
            _, header, payload = shard_layout([proj])
            if len(header) + payload > limit:
                raise ValueError(f"affine triplet exceeds shard limit: {proj.prefix}")
        shard.append(proj)
    if shard:
        yield shard


def write_projection(out, base, header, proj):
    weight, scale, bias = (part.mmap() for part in proj.parts)
    dtype = proj.parts[1].dtype
    offsets = [header[name]["data_offsets"][0] for name, _, _ in proj.descriptors()]
    # Bound the FP32 working set independently of the checkpoint and shard sizes.
    chunk_rows = max(1, CHUNK_ELEMENTS // proj.width)
    error2 = reference2 = max_error = 0.0
    for first in range(0, weight.shape[0], chunk_rows):
        rows = slice(first, first + chunk_rows)
        dense = dequantize(weight[rows], scale[rows], bias[rows],
                           proj.source_bits, proj.source_group, dtype)
        if not np.isfinite(dense).all():
            raise ValueError(f"non-finite source weight {proj.prefix}")
        arrays = quantize(dense, proj.bits, dtype)
        diff = dequantize(*arrays, proj.bits, GROUP, dtype) - dense
        if not np.isfinite(diff).all():
            raise ValueError(f"non-finite quantization result {proj.prefix}")
        error2 += float(np.sum(np.square(diff, dtype=np.float64)))
        reference2 += float(np.sum(np.square(dense, dtype=np.float64)))
        max_error = max(max_error, float(np.abs(diff).max()))
        for offset, array in zip(offsets, arrays):
            out.seek(base + offset + first * array.strides[0])
            out.write(memoryview(array).cast("B"))
    return {
        "original_bits": proj.source_bits,
        "original_group_size": proj.source_group,
        "new_bits": proj.bits,
        "group_size": GROUP,
        "frobenius_rel_err": math.sqrt(error2 / reference2) if reference2 else 0.0,
        "max_abs_err": max_error,
        "bytes_added": sum(header[name]["data_offsets"][1] - header[name]["data_offsets"][0]
                           for name, _, _ in proj.descriptors()),
    }


def repack(source, output, profile, family="auto", include=None, exclude=None,
           *, shard_limit=SHARD_LIMIT, overlay_limit=OVERLAY_LIMIT):
    source, output = Path(source).resolve(), Path(output).absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"overlay path already exists: {output}")
    config = json.loads((source / "config.json").read_text())
    if family == "auto":
        family = FAMILIES.get(config.get("model_type"))
        if family is None:
            raise ValueError("could not detect glm53 or flash from config.json")
    index = json.loads((source / INDEX_NAME).read_text())
    names = dict(index["weight_map"])
    if any(".fast." in name for name in names):
        raise ValueError("expected a source checkpoint without overlay companions")
    originals = sorted(set(names.values()))
    for shard in originals:
        if (Path(shard).name != shard or not shard.endswith(".safetensors")
                or not (source / shard).is_file()):
            raise ValueError(f"invalid or missing source shard: {shard}")
    projections = plan_projections(config, names, source, family, PROFILES[profile],
                                   re.compile(include) if include else None,
                                   re.compile(exclude) if exclude else None)
    shards = list(plan_shards(projections, shard_limit))
    if not shards:
        raise ValueError(f"no hot affine tensors above {PROFILES[profile]} bits matched")
    metadata = [path for path in source.iterdir() if path.is_file() and (
        path.name in {"config.json", "generation_config.json", "preprocessor_config.json",
                      "processor_config.json", "chat_template.jinja", "vocab.json", "merges.txt",
                      "special_tokens_map.json", "added_tokens.json"}
        or (path.name.startswith("tokenizer") and path.suffix != ".safetensors")
    )]
    manifest = {"family": family, "profile": profile, "tensors": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hot-overlay-", dir=output.parent) as staging:
        stage = Path(staging)
        bytes_added = sum(path.stat().st_size for path in metadata)
        for number, shard in enumerate(shards, 1):
            filename = f"overlay-hot-{number:05d}-of-{len(shards):05d}.safetensors"
            if filename in originals:
                raise ValueError(f"overlay shard name collides with input: {filename}")
            header, prefix, payload = shard_layout(shard)
            bytes_added += len(prefix) + payload
            if bytes_added > overlay_limit:
                raise ValueError("overlay exceeds derived disk budget")
            with (stage / filename).open("wb") as out:
                out.write(prefix)
                for proj in shard:
                    manifest["tensors"][proj.prefix] = write_projection(out, len(prefix), header, proj)
            names.update(dict.fromkeys(header, filename))
        for path in metadata:
            shutil.copyfile(path, stage / path.name)
        for shard in originals:
            os.symlink(os.path.relpath(source / shard, output.parent.resolve() / output.name),
                       stage / shard)
        index["weight_map"] = names
        index_meta = index.setdefault("metadata", {})
        added_tensor_bytes = sum(t["bytes_added"] for t in manifest["tensors"].values())
        if isinstance(index_meta.get("total_size"), int):
            index_meta["total_size"] += added_tensor_bytes
        index_bytes = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode()
        manifest["total_tensor_bytes_added"] = added_tensor_bytes
        manifest["total_bytes_added"] = bytes_added + len(index_bytes)
        # The manifest includes its own length in the final total.
        while True:
            body = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
            total = bytes_added + len(index_bytes) + len(body)
            if total == manifest["total_bytes_added"]:
                break
            manifest["total_bytes_added"] = total
        if total > overlay_limit:
            raise ValueError("overlay exceeds derived disk budget")
        (stage / INDEX_NAME).write_bytes(index_bytes)
        (stage / "overlay_manifest.json").write_bytes(body)
        stage.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--output-overlay", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--family", choices=("auto", "glm53", "flash"), default="auto")
    parser.add_argument("--include-regex", help="restrict the hot allowlist by tensor prefix")
    parser.add_argument("--exclude-regex", help="exclude matching tensor prefixes")
    args = parser.parse_args()
    try:
        manifest = repack(args.source_model, args.output_overlay, args.profile, args.family,
                          args.include_regex, args.exclude_regex)
    except (OSError, ValueError, KeyError, re.error, struct.error) as error:
        parser.exit(1, f"repack_hot_overlay: {error}\n")
    print(f"Wrote {len(manifest['tensors'])} companions ({manifest['total_bytes_added']:,} bytes)")


if __name__ == "__main__":
    main()
