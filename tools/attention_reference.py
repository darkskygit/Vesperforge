"""Write a two-layer parity fixture from an installed oMLX and Flash-Next checkpoint."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch


def load_weights(checkpoint, layer_prefixes):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    by_shard = {}
    for name, shard in index["weight_map"].items():
        if name.startswith(layer_prefixes):
            by_shard.setdefault(shard, []).append(name)

    weights = {}
    for shard, names in sorted(by_shard.items()):
        tensors = mx.load(str(checkpoint / shard))
        weights.update({name: tensors[name] for name in names})
    return weights


def bind_weights(module, prefix, weights, quant, metadata):
    names = [(name, tensor) for name, tensor in weights.items() if name.startswith(prefix)]
    for name, _ in names:
        if name.endswith(".scales"):
            full = name.removesuffix(".scales")
            opts = quant.get(full, quant)
            group_size, bits = opts["group_size"], opts["bits"]
            metadata[full] = f"{group_size},{bits}"
            linear = module
            for field in full.removeprefix(prefix).split("."):
                parent, linear = linear, getattr(linear, field)
            setattr(parent, field, linear.to_quantized(group_size, bits))
    module.load_weights([(name.removeprefix(prefix), tensor) for name, tensor in names])
    module.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", action="store_true", help="include a full native QSA tile")
    args = parser.parse_args()

    if not apply_mlx_vlm_qwen4_exp_compat_patch():
        raise RuntimeError("Could not activate the installed oMLX Qwen4-Exp reference")
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from mlx_vlm.models.qwen4_exp.language import (
        QSAKVCache,
        Qwen4ExpAttention,
        Qwen4ExpGatedDeltaNet,
    )

    config = json.loads((args.checkpoint / "config.json").read_text())
    text = TextConfig.from_dict(config["text_config"])
    gdn_prefix = "language_model.model.layers.0.linear_attn."
    qsa_prefix = "language_model.model.layers.3.self_attn."
    weights = load_weights(args.checkpoint, (gdn_prefix, qsa_prefix))
    metadata = {}
    gdn, qsa = Qwen4ExpGatedDeltaNet(text), Qwen4ExpAttention(text)
    bind_weights(gdn, gdn_prefix, weights, config["quantization"], metadata)
    bind_weights(qsa, qsa_prefix, weights, config["quantization"], metadata)

    mx.random.seed(71)
    gdn_x = mx.random.normal((13, text.hidden_size), dtype=mx.bfloat16)
    qsa_rows = 2122 if args.native else 2062
    qsa_x = mx.random.normal((qsa_rows, text.hidden_size), dtype=mx.bfloat16)
    tokens = mx.arange(qsa_x.shape[0], dtype=mx.int32)
    # Distinct axes also exercise pooling at each block's first token.
    positions = mx.stack([tokens, tokens // 3 + 21, tokens // 5 + tokens % 7], axis=-1)
    rope = positions.T[:, None, :]

    fixture = {
        **weights,
        "gdn_x": gdn_x,
        "qsa_x": qsa_x,
        "positions": positions,
    }
    recurrent = ArraysCache(2)
    for start, stop in ((0, 9), (9, 12), (12, 13)):
        output = gdn(gdn_x[None, start:stop], cache=recurrent)
        fixture[f"gdn_after_{stop}"] = output[0]
        mx.eval(output, *recurrent.cache)
    fixture["gdn_state"] = recurrent[1]

    cache = QSAKVCache()
    cutoffs = (0, 2050, qsa_rows - 2, qsa_rows - 1, qsa_rows)
    for start, stop in zip(cutoffs, cutoffs[1:]):
        output = qsa(
            qsa_x[None, start:stop],
            mask="causal" if stop - start > 1 else None,
            cache=cache,
            position_ids=rope[..., start:stop],
        )
        fixture[f"qsa_after_{stop}"] = output[0]
        mx.eval(output)
    indexer = qsa.indexer
    fixture["qsa_pooled_keys"] = cache.pooled_indexer_keys(
        indexer.compress_ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
    )[0]
    # Keep the exact mask after the final query to verify the selected blocks.
    index_qk = indexer.index_qk_proj(qsa_x[None, -1:]).reshape(1, 1, 5, 128)
    query = indexer.q_layernorm(index_qk[:, :, :4]).transpose(0, 2, 1, 3)
    query = indexer._apply_rope(query, rope[..., -1:]).astype(mx.float32)
    pooled = fixture["qsa_pooled_keys"].astype(mx.float32)
    scores = query @ pooled.T
    fixture["qsa_last_mask"] = indexer.aligned_row_mask(scores, tokens.size).reshape(-1)
    mx.save_safetensors(str(args.output), fixture, metadata)


if __name__ == "__main__":
    main()
