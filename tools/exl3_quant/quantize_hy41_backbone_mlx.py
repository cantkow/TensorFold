#!/usr/bin/env python3
"""Quantize Hy4.1-flash BF16 backbone + Engram tables to MLX affine (4-bit or 8-bit)
while hardlinking existing 3.0 bpw EXL3 routed expert shards verbatim.

Matches zig/src/families/hy4_flash/weights.zig and engram_rows.zig exactly:
  - Backbone linears (embed_tokens, lm_head, attention, sparse indexer projections,
    layer-0 dense MLP, routed_expert_{down,up}_proj, shared_experts, engram value/key projs):
      MLX affine, group_size=64, bits in {4, 8}.
  - Engram multi_head_embedding.embedding tables (4 shards, [rows, 96]):
      MLX affine, group_size=32, bits in {4, 8}.
  - Hardlinked verbatim: experts-L*.safetensors, backbone-dfly.safetensors, backbone-vision.safetensors.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_np_safetensors


G64_EXACT = {
    "model.embed_tokens.weight",
    "lm_head.weight",
}

G64_SUFFIXES = (
    ".self_attn.q_a_proj.weight",
    ".self_attn.q_b_proj.weight",
    ".self_attn.kv_a_proj_with_mqa.weight",
    ".self_attn.kv_b_proj.weight",
    ".self_attn.linear_gate.weight",
    ".self_attn.o_proj.weight",
    ".self_attn.compressed_indexer.token_key_projection.weight",
    ".self_attn.compressed_indexer.query_projection.weight",
    ".self_attn.compressed_indexer.head_weight_projection.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
    ".mlp.routed_expert_down_proj.weight",
    ".mlp.routed_expert_up_proj.weight",
    ".mlp.shared_experts.gate_proj.weight",
    ".mlp.shared_experts.up_proj.weight",
    ".mlp.shared_experts.down_proj.weight",
    ".engram_layer.value_proj.weight",
    ".engram_layer.key_projs.0.weight",
    ".engram_layer.key_projs.1.weight",
    ".engram_layer.key_projs.2.weight",
    ".engram_layer.key_projs.3.weight",
)

ENGRAM_TABLE_SUFFIX = ".engram_layer.multi_head_embedding.embedding.weight"


def should_quantize_g64(name: str) -> bool:
    if name.startswith("model.dfly_layers.") or name.startswith("vit."):
        return False
    if name in G64_EXACT:
        return True
    return name.endswith(G64_SUFFIXES)


def quantize_backbone_shard(src: Path, dst: Path, bits: int) -> tuple[dict[str, str], int, int]:
    tensors = mx.load(str(src))
    out: dict[str, mx.array] = {}
    q_count = 0
    keep_count = 0
    for name, arr in tensors.items():
        if should_quantize_g64(name):
            assert arr.dtype == mx.bfloat16, f"Expected bf16 for {name}, got {arr.dtype}"
            assert arr.ndim == 2 and arr.shape[1] % 64 == 0, f"Bad shape {arr.shape} for {name}"
            base = name[: -len(".weight")]
            wq, scales, biases = mx.quantize(arr, group_size=64, bits=bits)
            mx.eval(wq, scales, biases)
            out[base + ".weight"] = wq
            out[base + ".scales"] = scales.astype(mx.bfloat16)
            out[base + ".biases"] = biases.astype(mx.bfloat16)
            q_count += 1
        else:
            out[name] = arr
            keep_count += 1
    mx.save_safetensors(str(dst), out)
    mx.clear_cache()
    wmap = {k: dst.name for k in out.keys()}
    return wmap, q_count, keep_count


def quantize_engram_shard(src: Path, dst: Path, bits: int, chunk_rows: int = 2_000_000) -> dict[str, str]:
    """Chunked MLX affine quantization (group_size=32) for large BF16 Engram embedding shards."""
    import torch
    from safetensors.torch import save_file as save_torch_safetensors

    t0 = time.perf_counter()
    with safe_open(str(src), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        assert len(keys) == 1 and keys[0].endswith(ENGRAM_TABLE_SUFFIX), f"Unexpected keys in {src.name}: {keys}"
        key = keys[0]
        sl = f.get_slice(key)
        rows, cols = sl.get_shape()
        assert cols == 96, f"Expected Engram width 96, got {cols}"
        words_per_row = cols * bits // 32
        groups_per_row = cols // 32

        # Allocate compact CPU output tensors (uint32 stored via int32 view for torch? Wait: torch has uint32 in 2.15!)
        w_out = torch.empty((rows, words_per_row), dtype=torch.uint32)
        s_out = torch.empty((rows, groups_per_row), dtype=torch.bfloat16)
        b_out = torch.empty((rows, groups_per_row), dtype=torch.bfloat16)

        for start in range(0, rows, chunk_rows):
            end = min(rows, start + chunk_rows)
            # Load BF16 chunk as raw uint16 -> mx.bfloat16 without float32 bloat
            chunk_bf16 = sl[start:end]
            chunk_u16 = chunk_bf16.view(torch.uint16).numpy()
            mx_arr = mx.array(chunk_u16).view(mx.bfloat16)
            wq, sc, bi = mx.quantize(mx_arr, group_size=32, bits=bits)
            sc = sc.astype(mx.bfloat16)
            bi = bi.astype(mx.bfloat16)
            mx.eval(wq, sc, bi)

            w_out[start:end] = torch.from_numpy(np.array(wq, copy=False))
            s_out[start:end] = torch.from_numpy(np.array(sc.view(mx.uint16), copy=False)).view(torch.bfloat16)
            b_out[start:end] = torch.from_numpy(np.array(bi.view(mx.uint16), copy=False)).view(torch.bfloat16)
            del chunk_bf16, chunk_u16, mx_arr, wq, sc, bi
            mx.clear_cache()

    base = key[: -len(".weight")]
    out_tensors = {
        base + ".weight": w_out,
        base + ".scales": s_out,
        base + ".biases": b_out,
    }
    save_torch_safetensors(out_tensors, str(dst))
    dt = time.perf_counter() - t0
    sz_gib = dst.stat().st_size / (1024**3)
    print(f"  [engram] {src.name}: {rows:,}x{cols} -> {bits}-bit g32 ({sz_gib:.2f} GiB) in {dt:.1f}s", flush=True)
    return {k: dst.name for k in out_tensors.keys()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source Hy4.1-flash-EXL3-3.0bpw directory")
    ap.add_argument("--dst", required=True, help="Output directory")
    ap.add_argument("--bits", type=int, required=True, choices=[4, 6, 8])
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    src_index = json.loads((src / "model.safetensors.index.json").read_text())
    src_wmap: dict[str, str] = src_index["weight_map"]

    # Group source tensors by shard
    shards: dict[str, list[str]] = {}
    for k, fname in src_wmap.items():
        shards.setdefault(fname, []).append(k)

    new_wmap: dict[str, str] = {}
    total_q = 0
    total_keep = 0

    for fname in sorted(shards.keys()):
        src_p = src / fname
        dst_p = dst / fname
        if fname.startswith("experts-") or fname in ("backbone-dfly.safetensors", "backbone-vision.safetensors"):
            if dst_p.exists():
                dst_p.unlink()
            os.link(src_p, dst_p)
            for k in shards[fname]:
                new_wmap[k] = fname
        elif fname.startswith("engram-"):
            wmap = quantize_engram_shard(src_p, dst_p, args.bits)
            new_wmap.update(wmap)
        elif fname.startswith("backbone-"):
            wmap, qc, kc = quantize_backbone_shard(src_p, dst_p, args.bits)
            new_wmap.update(wmap)
            total_q += qc
            total_keep += kc
        else:
            raise ValueError(f"Unexpected shard: {fname}")

    print(f"Backbone quantized: {total_q} projections ({args.bits}-bit g64), {total_keep} non-linear tensors kept verbatim", flush=True)

    # Compute total size of all safetensors files
    total_size = sum((dst / fn).stat().st_size for fn in sorted(set(new_wmap.values())))
    new_index = {
        "metadata": {"total_size": total_size},
        "weight_map": new_wmap,
    }
    (dst / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2, sort_keys=True) + "\n")

    # Copy metadata files
    for meta in ("LICENSE", "chat_template.jinja", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        sp = src / meta
        if sp.exists():
            shutil.copy2(sp, dst / meta)

    # Write updated config.json with MLX affine top-level quantization block + EXL3 metadata
    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization"] = {"bits": args.bits, "group_size": 64, "mode": "affine"}
    qcfg = dict(cfg.get("quantization_config") or {})
    qcfg["backbone_dtype"] = f"mlx_affine_{args.bits}bit_g64"
    qcfg["engram_dtype"] = f"mlx_affine_{args.bits}bit_g32"
    cfg["quantization_config"] = qcfg
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"]["quantization_config"] = qcfg
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    dt = time.perf_counter() - t_start
    print(f"DONE {args.bits}-bit backbone -> {dst} ({len(new_wmap):,} tensors, {total_size/1024**3:.2f} GiB logical) in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
