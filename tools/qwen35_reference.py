"""Write parity data for two decoder layers of the installed Qwen3.8-27B."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache, KVCache
from mlx_vlm.models.qwen3_5.config import TextConfig
from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer

from attention_reference import bind_weights, load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    text = TextConfig.from_dict(config["text_config"])
    layers = (
        (0, (9, 11, 12), ArraysCache(2)),
        (3, (254, 260, 261), KVCache()),
    )
    prefixes = tuple(f"language_model.model.layers.{layer}." for layer, _, _ in layers)
    weights = load_weights(args.checkpoint, prefixes)
    fixture = dict(weights)
    metadata = {}
    mx.random.seed(903)

    for (index, cuts, cache), prefix in zip(layers, prefixes):
        layer = Qwen3_5DecoderLayer(text, index)
        bind_weights(layer, prefix, weights, config["quantization"], metadata)
        x = mx.random.normal((cuts[-1], text.hidden_size), dtype=mx.bfloat16)
        t = mx.arange(cuts[-1], dtype=mx.int32)
        positions = mx.stack([t, t // 3 + 11, t // 2 + 2], axis=-1)
        fixture[f"x_{index}"] = x
        fixture[f"positions_{index}"] = positions

        start = 0
        for end in cuts:
            mask = "causal" if index == 3 and end - start > 1 else None
            y = layer(
                x[None, start:end],
                mask=mask,
                cache=cache,
                position_ids=positions[start:end].T[:, None, :],
            )
            fixture[f"y_{index}_{end}"] = y[0]
            mx.eval(y)
            start = end

    mx.save_safetensors(str(args.output), fixture, metadata)


if __name__ == "__main__":
    main()
