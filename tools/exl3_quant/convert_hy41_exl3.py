#!/usr/bin/env python3
"""Streaming layer-by-layer Hessian-calibrated BF16 -> EXL3 3.0 bpw (mul1) converter for Hy4.1-flash.

Memory-bounded (<16 GiB peak RAM) on Apple Silicon unified memory (512 GB):
  - Streams 1 layer at a time from official lossless BF16 tencent/Hy4.1-flash.
  - Propagates 65,536 multi-domain + Hy4.1 XML tool-calling calibration tokens (128 x 512) through exact
    4-stream IHC + Engram (L1/11/21/31) + MLA (with learnable sink & sigmoid gate) + Dense/LatentMoE on MPS.
  - Collects exact latent Hessian H_gu = Z^T Z / N_toks [1536, 1536] and exact per-expert shrunk
    H_down = act_e^T act_e [1536, 1536] (tau=256) using already-quantized gate_q/up_q + clamped SwiGLU (10.0)
    with full sequential error compensation into layer L+1.
  - Preserves ALL non-MoE weights verbatim in lossless BF16/F32: embed_tokens, lm_head, hc_head, MLA,
    compressed DSA indexer, IHC, L0 dense MLP, shared experts, LatentMoE down/up/router, 5L DFly2.1 drafter,
    27L SigLIP2 ViT, and 4x BF16 Engram tables (zero-copy APFS cloned on same volume).
  - Emits split EXL3 mul1 routed experts (`model.layers.L.mlp.experts.E.{gate,up,down}_proj.{trellis,suh,svh,mul1}`)
    compatible with both Metal 4 NAX and CUDA SM12.1 (TP=1/2/4).
  - Crash-safe and layer-resumable via atomic shard writes and saved 4-stream hidden state.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.hy41_cal import (  # noqa: E402
    DEFAULT_CAL_DIR,
    HY41_SUPPORT_FILES,
    ShardedReader,
    apfs_clone_or_copy,
    build_hy41_calibration_tokens,
    clamped_swiglu,
    forward_engram_hy41_mps,
    forward_mla_hy41_mps,
    ihc_add_mps,
    ihc_collapse_mps,
    rms_norm,
    route_hy41,
)
from tools.fitq2_quant.glm_loop_plan import shrink_moe_down_hessians  # noqa: E402


def _default_exl3_lib() -> Path:
    env = os.environ.get("TF_EXL3_QUANT_LIB")
    if env:
        return Path(env)
    cand = Path.home() / "ling33-quant-work" / "lib" / "libtf_exl3_quant.dylib"
    if cand.is_file():
        return cand
    return _ROOT / "zig-out" / "lib" / "libtf_exl3_quant.dylib"


def atomic_save_safetensors(tensors: Dict[str, torch.Tensor], dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    save_file(tensors, str(tmp))
    os.replace(tmp, dst)


def finalize_index_and_config(
    out_dir: Path,
    src_cfg: dict,
    bits: float,
    codebook: str,
    engram_layers_0idx: List[int],
) -> Dict[str, object]:
    """Scan all output safetensors shards, build model.safetensors.index.json, and write config.json."""
    weight_map: Dict[str, str] = {}
    total_size = 0
    shards = sorted(p for p in out_dir.glob("*.safetensors") if not p.name.endswith(".tmp"))
    for sp in shards:
        with sp.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if k in weight_map:
                raise ValueError(f"Duplicate tensor {k} in {sp.name} and {weight_map[k]}")
            weight_map[k] = sp.name
            total_size += int(v["data_offsets"][1]) - int(v["data_offsets"][0])

    idx_doc = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    tmp_idx = out_dir / "model.safetensors.index.json.tmp"
    tmp_idx.write_text(json.dumps(idx_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_idx, out_dir / "model.safetensors.index.json")

    cfg = deepcopy(src_cfg)
    qcfg = {
        "quant_method": "exl3",
        "bits": float(bits),
        "codebook": str(codebook),
        "experts_only": True,
        "backbone_dtype": "bfloat16",
        "engram_dtype": "bfloat16",
    }
    cfg["quantization_config"] = qcfg
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["quantization_config"] = dict(qcfg)
    tmp_cfg = out_dir / "config.json.tmp"
    tmp_cfg.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_cfg, out_dir / "config.json")
    return {"shards": len(shards), "tensors": len(weight_map), "total_bytes": total_size}


def verify_forward_bf16(src_dir: Path, device: torch.device) -> None:
    """Quick 1-sequence BF16 forward pass check (verifies IHC, Engram, MLA, LatentMoE math end-to-end)."""
    from tokenizers import Tokenizer

    t0 = time.monotonic()
    cfg = json.loads((src_dir / "config.json").read_text())
    tc = cfg["text_config"]
    tok = Tokenizer.from_file(str(src_dir / "tokenizer.json"))
    prompt = "The capital of France is"
    ids = tok.encode(prompt, add_special_tokens=True).ids
    cal_ids = torch.tensor([ids], dtype=torch.long)
    B, T = cal_ids.shape
    H = int(tc["hidden_size"])
    eps = float(tc["rms_norm_eps"])
    gate_eps = float(tc["hc_eps"])
    post_mag = float(tc["hc_magnitude"])
    engram_0idx = {int(x) - 1 for x in tc["engram_layer_ids"]}
    swiglu_lim = float(tc["swiglu_limit"])
    dense_layers = int(tc["first_k_dense_replace"])

    reader = ShardedReader(src_dir, max_open=4)
    embed_w = reader.get_bf16("model.embed_tokens.weight")
    x4 = embed_w[cal_ids].view(T, 1, H).expand(T, 4, H).clone()
    del embed_w

    for li in range(int(tc["num_hidden_layers"])):
        p = f"model.layers.{li}."
        if li in engram_0idx:
            x4, _ = forward_engram_hy41_mps(x4, cal_ids, reader, li, tc, device)
        col_a, post_a = ihc_collapse_mps(
            x4,
            reader.get_f32(p + "hc_attn_layer.hc_pre.hc_fn"),
            reader.get_f32(p + "hc_attn_layer.hc_pre.hc_base"),
            reader.get_f32(p + "hc_attn_layer.hc_pre.hc_scale"),
            eps, gate_eps, post_mag, device,
        )
        h_attn = rms_norm(col_a.view(B, T, H), reader.get_bf16(p + "input_layernorm.weight"), eps)
        attn_out, _ = forward_mla_hy41_mps(h_attn, reader, li, tc, device, micro_batch=1)
        x4 = ihc_add_mps(x4, attn_out.view(T, H), post_a, reader.get_bf16(p + "self_attn.post_proj_norm.weight"), eps, device)

        col_m, post_m = ihc_collapse_mps(
            x4,
            reader.get_f32(p + "hc_mlp_layer.hc_pre.hc_fn"),
            reader.get_f32(p + "hc_mlp_layer.hc_pre.hc_base"),
            reader.get_f32(p + "hc_mlp_layer.hc_pre.hc_scale"),
            eps, gate_eps, post_mag, device,
        )
        h_mlp = rms_norm(col_m, reader.get_bf16(p + "post_attention_layernorm.weight"), eps)
        mp = p + "mlp."
        if li < dense_layers:
            wg = reader.get_bf16(mp + "gate_proj.weight", device)
            wu = reader.get_bf16(mp + "up_proj.weight", device)
            wd = reader.get_bf16(mp + "down_proj.weight", device)
            hm = h_mlp.to(device)
            act = clamped_swiglu(F.linear(hm, wg), F.linear(hm, wu), 0.0)
            y_m = F.linear(act, wd).cpu()
            out_norm = reader.get_bf16(mp + "post_fc2_norm.weight")
        else:
            gate_w = reader.get_bf16(mp + "gate.weight")
            bias = reader.get_f32(mp + "gate.e_score_correction_bias")
            picks, rweights = route_hy41(h_mlp, gate_w, bias, tc)
            w_ld = reader.get_bf16(mp + "routed_expert_down_proj.weight", device)
            w_lu = reader.get_bf16(mp + "routed_expert_up_proj.weight", device)
            w_sg = reader.get_bf16(mp + "shared_experts.gate_proj.weight", device)
            w_su = reader.get_bf16(mp + "shared_experts.up_proj.weight", device)
            w_sd = reader.get_bf16(mp + "shared_experts.down_proj.weight", device)
            hm = h_mlp.to(device)
            z = F.linear(hm, w_ld)
            sh = F.linear(clamped_swiglu(F.linear(hm, w_sg), F.linear(hm, w_su), 0.0), w_sd).float().cpu()
            gu_slice = reader.get_slice(mp + "experts.gate_up_proj")
            dn_slice = reader.get_slice(mp + "experts.down_proj")
            mix = torch.zeros((T, z.shape[1]), dtype=torch.float32)
            for ti in range(T):
                zt = z[ti : ti + 1]
                for ki in range(picks.shape[1]):
                    eid = int(picks[ti, ki].item())
                    wt = float(rweights[ti, ki].item())
                    gu = gu_slice[eid].to(device=device, dtype=torch.bfloat16)
                    dn = dn_slice[eid].to(device=device, dtype=torch.bfloat16)
                    act_e = clamped_swiglu(F.linear(zt, gu[:1536]), F.linear(zt, gu[1536:]), swiglu_lim)
                    mix[ti] += F.linear(act_e, dn).float().cpu().squeeze(0) * wt
            routed = F.linear(mix.to(device=device, dtype=torch.bfloat16), w_lu).float().cpu()
            y_m = (routed + sh).to(torch.bfloat16)
            out_norm = reader.get_bf16(mp + "combine_output_norm.weight")
        x4 = ihc_add_mps(x4, y_m, post_m, out_norm, eps, device)

    col_h, _ = ihc_collapse_mps(
        x4,
        reader.get_f32("model.hc_head.hc_head_fn"),
        reader.get_f32("model.hc_head.hc_head_base"),
        reader.get_f32("model.hc_head.hc_head_scale"),
        eps, gate_eps, post_mag, device,
    )
    h_final = rms_norm(col_h[-1:], reader.get_bf16("model.norm.weight"), eps).to(device)
    lm_head = reader.get_bf16("lm_head.weight", device)
    logits = F.linear(h_final, lm_head).float().cpu().squeeze(0)
    top5 = torch.topk(logits, 5)
    print(f"[verify] prompt={prompt!r} ({len(ids)} toks) in {time.monotonic()-t0:.1f}s:")
    for val, tid in zip(top5.values.tolist(), top5.indices.tolist()):
        print(f"  id={tid:6d} logit={val:8.3f} tok={tok.decode([tid])!r}")
    reader.close()


def convert(args: argparse.Namespace) -> None:
    src_dir = Path(args.source).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir = out_dir / "_cal_state"
    state_dir.mkdir(exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() and not args.cpu_cal else "cpu")
    if args.verify_only:
        verify_forward_bf16(src_dir, device)
        return

    cfg = json.loads((src_dir / "config.json").read_text())
    tc = cfg["text_config"]
    num_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    dense_layers = int(tc["first_k_dense_replace"])
    num_experts = int(tc["n_routed_experts"])
    latent_dim = int(tc["routed_expert_hidden_size"])
    moe_inter = int(tc["moe_intermediate_size"])
    vocab_size = int(tc["vocab_size"])
    eps = float(tc["rms_norm_eps"])
    gate_eps = float(tc["hc_eps"])
    post_mag = float(tc["hc_magnitude"])
    swiglu_lim = float(tc["swiglu_limit"])
    engram_0idx = [int(x) - 1 for x in tc["engram_layer_ids"]]
    engram_set = set(engram_0idx)

    print(
        f"Hy4.1-flash streaming EXL3 converter: {num_layers}L H={hidden} L={latent_dim} E={num_experts} inter={moe_inter}",
        flush=True,
    )
    print(
        f"  source={src_dir}\n  output={out_dir}\n  device={device} bits={args.bits} codebook={args.codebook} "
        f"batch_experts={args.batch_experts} swiglu_limit={swiglu_lim} tool_cal_frac={args.tool_cal_frac}",
        flush=True,
    )

    reader = ShardedReader(src_dir, max_open=4)
    lib_path = Path(args.exl3_lib).resolve()
    lib_root = lib_path.parents[2]
    if (lib_root / "tools" / "exl3_quant" / "bridge.py").is_file() and str(lib_root) not in sys.path:
        sys.path.insert(0, str(lib_root))
    from tools.exl3_quant.bridge import Exl3MetalQuantizer

    quantizer = Exl3MetalQuantizer(lib_path=str(lib_path), workspace_mib=args.workspace_mib)
    print(f"  exl3_lib={quantizer.lib_path} fast_sram={args.fast_sram} refine={args.refine_pass}", flush=True)

    # Copy support files
    for fname in HY41_SUPPORT_FILES:
        src_f = src_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, out_dir / fname)

    # Calibration tokens
    cal_ids_path = state_dir / "cal_ids.pt"
    if cal_ids_path.is_file():
        cal_ids = torch.load(cal_ids_path, weights_only=True)
    else:
        cal_ids = build_hy41_calibration_tokens(
            src_dir, Path(args.cal_dir), args.cal_rows, args.cal_cols, vocab_size, tool_cal_frac=args.tool_cal_frac
        )
        torch.save(cal_ids, cal_ids_path)
    B, T = cal_ids.shape
    N_toks = B * T
    print(
        f"  calibration tokens: {B} x {T} = {N_toks:,} "
        f"(avg {N_toks * tc['num_experts_per_tok'] / num_experts:.1f} toks/expert)",
        flush=True,
    )

    # 1. Globals shard
    globals_shard = out_dir / "backbone-globals.safetensors"
    if not globals_shard.is_file():
        print("[globals] writing embed_tokens, norm, lm_head, hc_head...", flush=True)
        g_tensors = {
            "model.embed_tokens.weight": reader.get_raw("model.embed_tokens.weight").to(torch.bfloat16).contiguous(),
            "model.norm.weight": reader.get_raw("model.norm.weight").to(torch.bfloat16).contiguous(),
            "lm_head.weight": reader.get_raw("lm_head.weight").to(torch.bfloat16).contiguous(),
            "model.hc_head.hc_head_base": reader.get_raw("model.hc_head.hc_head_base").contiguous(),
            "model.hc_head.hc_head_fn": reader.get_raw("model.hc_head.hc_head_fn").contiguous(),
            "model.hc_head.hc_head_scale": reader.get_raw("model.hc_head.hc_head_scale").contiguous(),
        }
        atomic_save_safetensors(g_tensors, globals_shard)
        del g_tensors

    # 2. DFly2.1 drafter shard (verbatim BF16)
    dfly_shard = out_dir / "backbone-dfly.safetensors"
    dfly_keys = reader.keys_with_prefix("model.dfly_layers.")
    if dfly_keys and not dfly_shard.is_file():
        print(f"[dfly2.1] copying {len(dfly_keys)} DFly2.1 drafter tensors verbatim...", flush=True)
        d_tensors = {k: reader.get_raw(k).contiguous() for k in dfly_keys}
        atomic_save_safetensors(d_tensors, dfly_shard)
        del d_tensors

    # 3. SigLIP2 ViT vision shard (verbatim BF16)
    vision_shard = out_dir / "backbone-vision.safetensors"
    vis_keys = reader.keys_with_prefix("vit.")
    if vis_keys and not vision_shard.is_file():
        print(f"[vision] copying {len(vis_keys)} SigLIP2 ViT tensors verbatim...", flush=True)
        v_tensors = {k: reader.get_raw(k).contiguous() for k in vis_keys}
        atomic_save_safetensors(v_tensors, vision_shard)
        del v_tensors

    # 4. Zero-copy APFS clone of the 4 single-key BF16 Engram embedding shards
    for eli in engram_0idx:
        ekey = f"model.layers.{eli}.engram_layer.multi_head_embedding.embedding.weight"
        src_shard = src_dir / reader.shard_of(ekey)
        dst_shard = out_dir / f"engram-L{eli:02d}.safetensors"
        apfs_clone_or_copy(src_shard, dst_shard)
    print(f"[engram] cloned 4 verbatim BF16 Engram shards (layers {engram_0idx})", flush=True)

    # 5. Resume scan across layers
    start_layer = 0
    x4_cpu: Optional[torch.Tensor] = None
    for li in range(num_layers - 1, -1, -1):
        bb_ok = (out_dir / f"backbone-L{li:02d}.safetensors").is_file()
        ex_ok = (li < dense_layers) or (out_dir / f"experts-L{li:02d}.safetensors").is_file()
        st_path = state_dir / f"X4_after_L{li:02d}.pt"
        if bb_ok and ex_ok and st_path.is_file():
            start_layer = li + 1
            x4_cpu = torch.load(st_path, weights_only=True)
            print(f"[resume] resuming at layer {start_layer}/{num_layers} from {st_path.name}", flush=True)
            break

    if x4_cpu is None:
        embed_w = reader.get_raw("model.embed_tokens.weight").to(torch.bfloat16)
        x4_cpu = embed_w[cal_ids].view(N_toks, 1, hidden).expand(N_toks, 4, hidden).clone()
        del embed_w
        gc.collect()

    mul1_val = struct.unpack("<i", struct.pack("<I", 0x83DCD12D))[0]
    mcg_val = struct.unpack("<i", struct.pack("<I", 0xCBAC1FED))[0]
    marker_name = "mul1" if args.codebook == "mul1" else ("mcg" if args.codebook == "mcg" else None)
    marker_val = mul1_val if args.codebook == "mul1" else mcg_val
    stats_path = out_dir / "quant_stats.jsonl"
    t_total = time.monotonic()
    end_layer = num_layers if args.end_layer <= 0 else min(num_layers, args.end_layer)

    for li in range(start_layer, end_layer):
        t0 = time.monotonic()
        p = f"model.layers.{li}."
        bb_tensors: Dict[str, torch.Tensor] = {}

        # Optional Engram layer before attention
        if li in engram_set:
            x4_cpu, eng_bb = forward_engram_hy41_mps(x4_cpu, cal_ids, reader, li, tc, device)
            bb_tensors.update(eng_bb)
            del eng_bb

        # IHC Attention collapse + MLA + post_proj_norm + IHC add
        hc_a_fn = reader.get_raw(p + "hc_attn_layer.hc_pre.hc_fn").contiguous()
        hc_a_base = reader.get_raw(p + "hc_attn_layer.hc_pre.hc_base").contiguous()
        hc_a_scale = reader.get_raw(p + "hc_attn_layer.hc_pre.hc_scale").contiguous()
        in_norm = reader.get_raw(p + "input_layernorm.weight").to(torch.bfloat16).contiguous()
        bb_tensors[p + "hc_attn_layer.hc_pre.hc_fn"] = hc_a_fn
        bb_tensors[p + "hc_attn_layer.hc_pre.hc_base"] = hc_a_base
        bb_tensors[p + "hc_attn_layer.hc_pre.hc_scale"] = hc_a_scale
        bb_tensors[p + "input_layernorm.weight"] = in_norm

        col_a, post_a = ihc_collapse_mps(x4_cpu, hc_a_fn, hc_a_base, hc_a_scale, eps, gate_eps, post_mag, device)
        h_attn = rms_norm(col_a.view(B, T, hidden), in_norm, eps)
        del col_a
        attn_out, attn_bb = forward_mla_hy41_mps(h_attn, reader, li, tc, device, micro_batch=args.micro_batch)
        bb_tensors.update(attn_bb)
        o_norm = attn_bb[p + "self_attn.post_proj_norm.weight"]
        del h_attn, attn_bb
        x4_cpu = ihc_add_mps(x4_cpu, attn_out.view(N_toks, hidden), post_a, o_norm, eps, device)
        del attn_out, post_a
        t_attn = time.monotonic() - t0

        # IHC MLP collapse + post_attention_layernorm
        hc_m_fn = reader.get_raw(p + "hc_mlp_layer.hc_pre.hc_fn").contiguous()
        hc_m_base = reader.get_raw(p + "hc_mlp_layer.hc_pre.hc_base").contiguous()
        hc_m_scale = reader.get_raw(p + "hc_mlp_layer.hc_pre.hc_scale").contiguous()
        post_norm = reader.get_raw(p + "post_attention_layernorm.weight").to(torch.bfloat16).contiguous()
        bb_tensors[p + "hc_mlp_layer.hc_pre.hc_fn"] = hc_m_fn
        bb_tensors[p + "hc_mlp_layer.hc_pre.hc_base"] = hc_m_base
        bb_tensors[p + "hc_mlp_layer.hc_pre.hc_scale"] = hc_m_scale
        bb_tensors[p + "post_attention_layernorm.weight"] = post_norm

        col_m, post_m = ihc_collapse_mps(x4_cpu, hc_m_fn, hc_m_base, hc_m_scale, eps, gate_eps, post_mag, device)
        h_flat = rms_norm(col_m, post_norm, eps)  # [N_toks, hidden] bf16
        del col_m

        mp = p + "mlp."
        if li < dense_layers:
            wg = reader.get_bf16(mp + "gate_proj.weight", device)
            wu = reader.get_bf16(mp + "up_proj.weight", device)
            wd = reader.get_bf16(mp + "down_proj.weight", device)
            fc2_norm = reader.get_raw(mp + "post_fc2_norm.weight").to(torch.bfloat16).contiguous()
            y_flat = torch.empty_like(h_flat)
            for r0 in range(0, N_toks, 4096):
                r1 = min(N_toks, r0 + 4096)
                hb = h_flat[r0:r1].to(device)
                act = clamped_swiglu(F.linear(hb, wg), F.linear(hb, wu), 0.0)
                y_flat[r0:r1] = F.linear(act, wd).cpu()
            x4_cpu = ihc_add_mps(x4_cpu, y_flat, post_m, fc2_norm, eps, device)
            bb_tensors[mp + "gate_proj.weight"] = wg.cpu().contiguous()
            bb_tensors[mp + "up_proj.weight"] = wu.cpu().contiguous()
            bb_tensors[mp + "down_proj.weight"] = wd.cpu().contiguous()
            bb_tensors[mp + "post_fc2_norm.weight"] = fc2_norm
            atomic_save_safetensors(bb_tensors, out_dir / f"backbone-L{li:02d}.safetensors")
            del wg, wu, wd, y_flat, bb_tensors, h_flat, post_m
            print(f"[L{li:02d}/{num_layers-1}] Dense | {time.monotonic()-t0:.1f}s (attn {t_attn:.1f}s)", flush=True)
        else:
            gate_w = reader.get_raw(mp + "gate.weight").to(torch.bfloat16).contiguous()
            bias = reader.get_raw(mp + "gate.e_score_correction_bias").float().contiguous()
            comb_norm = reader.get_raw(mp + "combine_output_norm.weight").to(torch.bfloat16).contiguous()
            w_ld = reader.get_raw(mp + "routed_expert_down_proj.weight").to(torch.bfloat16).contiguous()
            w_lu = reader.get_raw(mp + "routed_expert_up_proj.weight").to(torch.bfloat16).contiguous()
            w_sg = reader.get_raw(mp + "shared_experts.gate_proj.weight").to(torch.bfloat16).contiguous()
            w_su = reader.get_raw(mp + "shared_experts.up_proj.weight").to(torch.bfloat16).contiguous()
            w_sd = reader.get_raw(mp + "shared_experts.down_proj.weight").to(torch.bfloat16).contiguous()

            bb_tensors[mp + "gate.weight"] = gate_w
            bb_tensors[mp + "gate.e_score_correction_bias"] = bias
            bb_tensors[mp + "combine_output_norm.weight"] = comb_norm
            bb_tensors[mp + "routed_expert_down_proj.weight"] = w_ld
            bb_tensors[mp + "routed_expert_up_proj.weight"] = w_lu
            bb_tensors[mp + "shared_experts.gate_proj.weight"] = w_sg
            bb_tensors[mp + "shared_experts.up_proj.weight"] = w_su
            bb_tensors[mp + "shared_experts.down_proj.weight"] = w_sd
            atomic_save_safetensors(bb_tensors, out_dir / f"backbone-L{li:02d}.safetensors")
            del bb_tensors

            # Compute shared expert output AND latent input z = h_flat @ w_ld^T on MPS
            w_ld_d = w_ld.to(device)
            w_sg_d, w_su_d, w_sd_d = w_sg.to(device), w_su.to(device), w_sd.to(device)
            z_flat = torch.empty((N_toks, latent_dim), dtype=torch.bfloat16)
            sh_out = torch.empty((N_toks, hidden), dtype=torch.float32)
            h_f32_dev = torch.zeros((latent_dim, latent_dim), device=device, dtype=torch.float32)
            for r0 in range(0, N_toks, 4096):
                r1 = min(N_toks, r0 + 4096)
                hb = h_flat[r0:r1].to(device)
                zb = F.linear(hb, w_ld_d)
                z_flat[r0:r1] = zb.cpu()
                zbf = zb.float()
                h_f32_dev.addmm_(zbf.T, zbf)
                sh_act = clamped_swiglu(F.linear(hb, w_sg_d), F.linear(hb, w_su_d), 0.0)
                sh_out[r0:r1] = F.linear(sh_act, w_sd_d).float().cpu()
                del hb, zb, zbf, sh_act
            h_gu = (h_f32_dev.cpu().double() / float(N_toks)).contiguous().numpy()
            del h_f32_dev, w_ld_d, w_sg_d, w_su_d, w_sd_d
            if device.type == "mps":
                torch.mps.empty_cache()

            # Exact routing on h_flat
            picks, rweights = route_hy41(h_flat, gate_w, bias, tc)
            del h_flat
            flat_e = picks.view(-1)
            flat_w = rweights.view(-1)
            flat_tok = torch.arange(N_toks, dtype=torch.long).repeat_interleave(int(tc["num_experts_per_tok"]))
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e[order]
            sorted_tok = flat_tok[order]
            sorted_w = flat_w[order]
            counts = torch.bincount(sorted_e, minlength=num_experts).tolist()
            offsets = [0]
            for cnt in counts:
                offsets.append(offsets[-1] + cnt)

            # Read stacked BF16 routed experts for this layer once (~6.75 GiB)
            gu_all = reader.get_raw(mp + "experts.gate_up_proj")  # [512, 3072, 1536] bf16
            dn_all = reader.get_raw(mp + "experts.down_proj")     # [512, 1536, 1536] bf16

            exp_tensors: Dict[str, torch.Tensor] = {}
            gu_snrs: List[float] = []
            dn_snrs: List[float] = []
            mix_acc = torch.zeros((N_toks, latent_dim), dtype=torch.float32)

            prep_gu = quantizer.prepare_hessian(
                h_gu,
                k_orig=latent_dim,
                bits=args.bits,
                codebook=args.codebook,
                transpose_nk=True,
                out_scales=True,
                seed=args.seed + li * 1009,
                suh_alpha=args.suh_alpha,
                intra_tile_weights=args.intra_tile_weights,
                block_actorder=args.block_actorder,
                workspace_mib=args.workspace_mib,
            )

            try:
                for e0 in range(0, num_experts, args.batch_experts):
                    e1 = min(num_experts, e0 + args.batch_experts)
                    be = e1 - e0
                    w_gu_list: List[np.ndarray] = []
                    for e in range(e0, e1):
                        w_gu_list.append(gu_all[e, :moe_inter, :].float().contiguous().numpy())
                        w_gu_list.append(gu_all[e, moe_inter:, :].float().contiguous().numpy())

                    qt_gus = quantizer.quantize_batch_prepared(
                        prep_gu,
                        w_gu_list,
                        bits=args.bits,
                        codebook=args.codebook,
                        transpose_nk=True,
                        out_scales=True,
                        refit_svh=True,
                        fast_sram=args.fast_sram,
                        refine_pass=args.refine_pass,
                        per_group_g=args.per_group_g,
                        intra_tile_weights=args.intra_tile_weights,
                        block_actorder=args.block_actorder,
                        workspace_mib=args.workspace_mib,
                        seed=args.seed + li * 1009 + e0,
                        return_weight_q=True,
                    )
                    del w_gu_list

                    act_list: List[Optional[torch.Tensor]] = []
                    tok_list: List[Optional[torch.Tensor]] = []
                    wt_list: List[Optional[torch.Tensor]] = []
                    w_dn_list: List[np.ndarray] = []
                    h_dn_raw = np.empty((be, moe_inter, moe_inter), dtype=np.float64)
                    dn_cnts = np.empty(be, dtype=np.int64)

                    for j, e in enumerate(range(e0, e1)):
                        ep = f"{mp}experts.{e}."
                        qt_g = qt_gus[2 * j]
                        qt_u = qt_gus[2 * j + 1]
                        gu_snrs.append(qt_g.stats.snr_db)
                        gu_snrs.append(qt_u.stats.snr_db)
                        for pname, qt_p in (("gate_proj", qt_g), ("up_proj", qt_u)):
                            stem = ep + pname
                            exp_tensors[stem + ".trellis"] = torch.from_numpy(
                                np.frombuffer(qt_p.trellis_bytes, dtype=np.int16).reshape(qt_p.trellis_shape).copy()
                            )
                            exp_tensors[stem + ".suh"] = torch.from_numpy(
                                np.frombuffer(qt_p.suh_bytes, dtype=np.float16).copy()
                            )
                            exp_tensors[stem + ".svh"] = torch.from_numpy(
                                np.frombuffer(qt_p.svh_bytes, dtype=np.float16).copy()
                            )
                            if marker_name is not None:
                                exp_tensors[stem + "." + marker_name] = torch.tensor(marker_val, dtype=torch.int32)

                        s0, s1 = offsets[e], offsets[e + 1]
                        m_e = s1 - s0
                        dn_cnts[j] = m_e
                        if m_e > 0:
                            tok_ids = sorted_tok[s0:s1]
                            wt_e = sorted_w[s0:s1]
                            z_e = z_flat[tok_ids].to(device)
                            g_e = F.linear(z_e, torch.from_numpy(qt_g.weight_q).to(device=device, dtype=torch.bfloat16))
                            u_e = F.linear(z_e, torch.from_numpy(qt_u.weight_q).to(device=device, dtype=torch.bfloat16))
                            act_e = clamped_swiglu(g_e, u_e, swiglu_lim)
                            if m_e >= 8:
                                af = act_e.float()
                                h_dn_raw[j] = ((af.T @ af).cpu().double() / float(m_e)).numpy()
                                del af
                            else:
                                h_dn_raw[j] = np.eye(moe_inter, dtype=np.float64)
                            del z_e, g_e, u_e
                            act_list.append(act_e)
                            tok_list.append(tok_ids)
                            wt_list.append(wt_e)
                        else:
                            h_dn_raw[j] = np.eye(moe_inter, dtype=np.float64)
                            act_list.append(None)
                            tok_list.append(None)
                            wt_list.append(None)
                        w_dn_list.append(dn_all[e].float().contiguous().numpy())
                    del qt_gus

                    h_dn_shrunk, _ = shrink_moe_down_hessians(
                        h_dn_raw, n_samples=dn_cnts, tau=args.diag_shrink_tau, sigma_reg=0.0
                    )
                    h_dn_list = [h_dn_shrunk[j].astype(np.float32, copy=False) for j in range(be)]
                    qt_dns = quantizer.quantize_batch(
                        w_dn_list,
                        h_dn_list,
                        bits=args.bits,
                        codebook=args.codebook,
                        transpose_nk=True,
                        out_scales=True,
                        refit_svh=True,
                        fast_sram=args.fast_sram,
                        refine_pass=args.refine_pass,
                        per_group_g=args.per_group_g,
                        intra_tile_weights=args.intra_tile_weights,
                        block_actorder=args.block_actorder,
                        workspace_mib=args.workspace_mib,
                        seed=args.seed + li * 1009 + 500 + e0,
                        return_weight_q=True,
                    )
                    del w_dn_list, h_dn_list, h_dn_raw, h_dn_shrunk

                    for j, e in enumerate(range(e0, e1)):
                        ep = f"{mp}experts.{e}.down_proj"
                        qt_d = qt_dns[j]
                        dn_snrs.append(qt_d.stats.snr_db)
                        exp_tensors[ep + ".trellis"] = torch.from_numpy(
                            np.frombuffer(qt_d.trellis_bytes, dtype=np.int16).reshape(qt_d.trellis_shape).copy()
                        )
                        exp_tensors[ep + ".suh"] = torch.from_numpy(
                            np.frombuffer(qt_d.suh_bytes, dtype=np.float16).copy()
                        )
                        exp_tensors[ep + ".svh"] = torch.from_numpy(
                            np.frombuffer(qt_d.svh_bytes, dtype=np.float16).copy()
                        )
                        if marker_name is not None:
                            exp_tensors[ep + "." + marker_name] = torch.tensor(marker_val, dtype=torch.int32)
                        act_e = act_list[j]
                        if act_e is not None:
                            w_dq = torch.from_numpy(qt_d.weight_q).to(device=device, dtype=torch.bfloat16)
                            y_e = F.linear(act_e, w_dq).float().cpu() * wt_list[j].unsqueeze(-1)
                            mix_acc.index_add_(0, tok_list[j], y_e)
                            del w_dq, y_e, act_e
                    del qt_dns, act_list, tok_list, wt_list
                    if e1 % 64 == 0 or e1 == num_experts:
                        print(
                            f"  [L{li:02d}] experts {e1}/{num_experts} ({time.monotonic()-t0:.1f}s) "
                            f"gu={float(np.mean(gu_snrs)):.2f}dB dn={float(np.mean(dn_snrs)):.2f}dB",
                            flush=True,
                        )
            finally:
                prep_gu.close()
                del gu_all, dn_all

            # Project latent mix_acc -> hidden via routed_expert_up_proj + shared_out -> combine_output_norm -> IHC add
            w_lu_d = w_lu.to(device)
            y_branch = torch.empty((N_toks, hidden), dtype=torch.bfloat16)
            for r0 in range(0, N_toks, 4096):
                r1 = min(N_toks, r0 + 4096)
                mb = mix_acc[r0:r1].to(device=device, dtype=torch.bfloat16)
                routed_b = F.linear(mb, w_lu_d).float().cpu()
                y_branch[r0:r1] = (routed_b + sh_out[r0:r1]).to(torch.bfloat16)
            del w_lu_d, mix_acc, sh_out, z_flat
            x4_cpu = ihc_add_mps(x4_cpu, y_branch, post_m, comb_norm, eps, device)
            del y_branch, post_m

            atomic_save_safetensors(exp_tensors, out_dir / f"experts-L{li:02d}.safetensors")
            del exp_tensors

            dt = time.monotonic() - t0
            mean_gu = float(np.mean(gu_snrs))
            mean_dn = float(np.mean(dn_snrs))
            rec = {
                "layer": li,
                "bits": args.bits,
                "codebook": args.codebook,
                "attn_s": round(t_attn, 2),
                "total_s": round(dt, 2),
                "gu_snr_db": round(mean_gu, 3),
                "dn_snr_db": round(mean_dn, 3),
                "min_expert_toks": int(min(counts)),
                "max_expert_toks": int(max(counts)),
            }
            with stats_path.open("a") as sf:
                sf.write(json.dumps(rec) + "\n")
            eta_min = (end_layer - 1 - li) * dt / 60.0
            print(
                f"[L{li:02d}/{num_layers-1}] EXL3({args.bits:.1f}bpw {args.codebook}) | {dt:.1f}s (attn {t_attn:.1f}s) | "
                f"gu={mean_gu:.2f}dB dn={mean_dn:.2f}dB | toks/E=[{min(counts)},{max(counts)}] | ETA {eta_min:.1f}m",
                flush=True,
            )

        st_cur = state_dir / f"X4_after_L{li:02d}.pt"
        st_tmp = state_dir / f"X4_after_L{li:02d}.pt.tmp"
        torch.save(x4_cpu, st_tmp)
        os.replace(st_tmp, st_cur)
        if li > 0:
            prev = state_dir / f"X4_after_L{li-1:02d}.pt"
            if prev.is_file():
                prev.unlink()
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    if end_layer == num_layers:
        print("[finalize] building model.safetensors.index.json and config.json...", flush=True)
        info = finalize_index_and_config(out_dir, cfg, args.bits, args.codebook, engram_0idx)
        if not args.keep_cal_state:
            shutil.rmtree(state_dir, ignore_errors=True)
        print(
            f"DONE: {info['shards']} shards, {info['tensors']:,} tensors, "
            f"{info['total_bytes'] / (1 << 30):.2f} GiB in {(time.monotonic() - t_total) / 60:.1f} min -> {out_dir}",
            flush=True,
        )

    reader.close()
    quantizer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="Source official BF16 Hy4.1-flash dir")
    ap.add_argument("--output", required=True, help="Destination EXL3 checkpoint dir")
    ap.add_argument("--exl3-lib", default=str(_default_exl3_lib()), help="Path to libtf_exl3_quant.dylib")
    ap.add_argument("--cal-dir", default=str(DEFAULT_CAL_DIR), help="Directory with standard_cal_data")
    ap.add_argument("--cal-rows", type=int, default=128)
    ap.add_argument("--cal-cols", type=int, default=512)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--batch-experts", type=int, default=16)
    ap.add_argument("--bits", type=float, default=3.0)
    ap.add_argument("--codebook", default="mul1", choices=("mul1", "mcg"))
    ap.add_argument("--suh-alpha", type=float, default=0.0)
    ap.add_argument("--diag-shrink-tau", type=float, default=256.0)
    ap.add_argument("--tool-cal-frac", type=float, default=0.25)
    ap.add_argument("--fast-sram", action="store_true", default=True)
    ap.add_argument("--no-fast-sram", dest="fast_sram", action="store_false")
    ap.add_argument("--refine-pass", action="store_true", default=False)
    ap.add_argument("--no-refine-pass", dest="refine_pass", action="store_false")
    ap.add_argument("--per-group-g", action="store_true", default=False)
    ap.add_argument("--intra-tile-weights", action="store_true", default=False)
    ap.add_argument("--block-actorder", action="store_true", default=False)
    ap.add_argument("--workspace-mib", type=int, default=2048)
    ap.add_argument("--end-layer", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu-cal", action="store_true")
    ap.add_argument("--keep-cal-state", action="store_true")
    ap.add_argument("--verify-only", action="store_true", help="Run 1-prompt BF16 forward sanity check and exit")
    args = ap.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
