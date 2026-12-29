#!/usr/bin/env python3
"""Streaming layer-by-layer Hessian-calibrated BF16 -> FITQ 2.0 (fq3, 3.0 bpw) converter for Hy4.1-flash.

Memory-bounded (<16 GiB peak RAM) on Apple Silicon unified memory (512 GB):
  - Streams 1 layer at a time from official lossless BF16 tencent/Hy4.1-flash.
  - Propagates 65,536 multi-domain + Hy4.1 XML tool-calling calibration tokens (128 x 512) through exact
    4-stream IHC + Engram (L1/11/21/31) + MLA + Dense/LatentMoE on MPS.
  - Collects exact latent Hessian H_gu = Z^T Z / N_toks [1536, 1536] (trace-normalized) and exact per-expert
    shrunk H_down = act_e^T act_e [1536, 1536] (tau=256) using already-quantized gate_q/up_q + clamped SwiGLU (10.0)
    with sequential error compensation into layer L+1.
  - Skips SwiGLU channel balancing because Hy4.1-flash applies swiglu_limit = 10.0 to all routed experts.
  - Preserves ALL non-MoE tensors verbatim in lossless BF16/F32: embed_tokens, lm_head, hc_head, MLA,
    compressed DSA indexer, IHC, L0 dense MLP, shared experts, LatentMoE down/up/router, 5L DFly2.1 drafter,
    27L SigLIP2 ViT, and 4x BF16 Engram tables (zero-copy APFS cloned on same volume so disk delta is ~70 GiB).
  - Emits a spec-conformant FITQ 2.0 container (256B/16KiB aligned zero-copy mmap safetensors shards,
    signed fitq_manifest.json, model.safetensors.index.json, updated config.json, and all support files).
  - Crash-safe and layer-resumable via atomic unit shards under `.shards/` and saved 4-stream hidden state.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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
from tools.fitq2_quant.bridge import (  # noqa: E402
    DEAD_OUTPUT_ABSMAX,
    Fitq2MetalQuantizer,
    derive_sign_in,
    sign_in_record_name,
    v2_code_name,
)
from tools.fitq2_quant.container import Fitq2ContainerWriter  # noqa: E402
from tools.fitq2_quant.container_io import (  # noqa: E402
    A8_BLOCK_DEFAULT,
    INDEX,
    MANIFEST,
    SNAPSHOT,
    _atomic_write_bytes,
    _fsync_dir,
    config_document,
    manifest_bytes,
    weights_sha256,
)
from tools.fitq2_quant.glm_loop_plan import (  # noqa: E402
    shrink_moe_down_hessians,
    trace_normalize_hessian,
    write_unit_shards,
)

HY41_NAMES: Dict[str, str] = {
    "embedding": "model.embed_tokens.weight",
    "experts": "model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
    "head": "lm_head.weight",
    "layers": "model.layers.{layer}",
}


def _default_fitq2_lib() -> Path:
    env = os.environ.get("TF_FITQ2_QUANT_LIB")
    if env:
        return Path(env)
    cand = Path.home() / "ling33-quant-work" / "lib" / "libtf_fitq2_quant.dylib"
    if cand.is_file():
        return cand
    return _ROOT / "zig-out" / "lib" / "libtf_fitq2_quant.dylib"


def _has_dead_outputs(w_nk: np.ndarray) -> bool:
    return bool(np.any(np.max(np.abs(w_nk), axis=1) <= DEAD_OUTPUT_ABSMAX))


def _sha256_file_and_tensor(path: Path, key: str) -> Tuple[int, int, str, str, List[int], str]:
    """Return (file_bytes, data_offset, file_sha256, tensor_sha256, shape, dtype) streaming in 16 MiB chunks."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        hlen_bytes = f.read(8)
        hlen = struct.unpack("<Q", hlen_bytes)[0]
        hdr_bytes = f.read(hlen)
        hdr = json.loads(hdr_bytes)
        info = hdr[key]
        off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        data_offset = 8 + hlen
        h_file = hashlib.sha256()
        h_file.update(hlen_bytes)
        h_file.update(hdr_bytes)
        h_ten = hashlib.sha256()
        pos = 0
        rem = file_size - data_offset
        while rem > 0:
            chunk = f.read(min(16 * 1024 * 1024, rem))
            if not chunk:
                break
            h_file.update(chunk)
            c0 = max(pos, off0)
            c1 = min(pos + len(chunk), off1)
            if c1 > c0:
                h_ten.update(memoryview(chunk)[c0 - pos : c1 - pos])
            pos += len(chunk)
            rem -= len(chunk)
    return file_size, data_offset, h_file.hexdigest(), h_ten.hexdigest(), list(info["shape"]), str(info["dtype"])


def _finalize_hy41_fitq2(
    out_dir: Path,
    shards_dir: Path,
    *,
    source_config: Mapping[str, Any],
    support_files_dir: Path,
    expected_units: Sequence[str],
    engram_shards: Sequence[Tuple[int, str, Path]],
    summary_extra: Mapping[str, Any],
) -> Dict[str, Any]:
    """Assemble streamed FITQ 2.0 unit shards + zero-copy APFS-cloned BF16 Engram shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    unit_metas: List[Dict[str, Any]] = []
    missing = []
    for uid in expected_units:
        mp = shards_dir / f"{uid}.meta.json"
        if not mp.is_file():
            missing.append(uid)
        else:
            unit_metas.append(json.loads(mp.read_text()))
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} unit meta files: {missing[:10]}")

    total_shards = sum(len(um["shards"]) for um in unit_metas) + len(engram_shards)
    shards_meta: List[Dict[str, Any]] = []
    tensors_doc: Dict[str, Dict[str, Any]] = {}
    tensor_sha256: Dict[str, str] = {}
    weight_map: Dict[str, str] = {}
    total_payload_bytes = 0
    unit_stats: Dict[str, Any] = {}

    global_si = 0
    for um in unit_metas:
        uid = um["unit_id"]
        unit_stats[uid] = um.get("stats") or {}
        local_to_global: Dict[int, Tuple[int, str]] = {}
        for li, sm in enumerate(um["shards"]):
            final_fname = f"model-{global_si + 1:05d}-of-{total_shards:05d}.safetensors"
            src_sf = shards_dir / sm["local_file"]
            dst_sf = out_dir / final_fname
            if src_sf.is_file():
                os.replace(src_sf, dst_sf)
            elif not dst_sf.is_file():
                raise FileNotFoundError(f"Missing shard file {src_sf} (and {dst_sf})")
            shards_meta.append(
                {
                    "file": final_fname,
                    "bytes": int(sm["bytes"]),
                    "data_offset": int(sm["data_offset"]),
                    "sha256": str(sm["sha256"]),
                    "group": str(sm["group"]),
                }
            )
            local_to_global[li] = (global_si, final_fname)
            global_si += 1

        for tname, rec in um["tensors"].items():
            if tname in tensors_doc:
                raise ValueError(f"Duplicate tensor record during finalize: {tname}")
            rec_copy = deepcopy(rec)
            lsi = int(rec_copy.pop("local_shard"))
            gsi, _ = local_to_global[lsi]
            rec_copy["shard"] = gsi
            tensors_doc[tname] = rec_copy

        for tname, sha in um["tensor_sha256"].items():
            tensor_sha256[tname] = sha

        for st_name, lsi in um["part_to_local_shard"].items():
            _, fname = local_to_global[int(lsi)]
            weight_map[st_name] = fname

        total_payload_bytes += int(um["total_payload_bytes"])

    # Attach the 4 APFS-cloned verbatim BF16 Engram shards into model.safetensors.index.json + fitq_manifest.json
    for eli, ekey, src_shard in engram_shards:
        final_fname = f"model-{global_si + 1:05d}-of-{total_shards:05d}.safetensors"
        dst_sf = out_dir / final_fname
        apfs_clone_or_copy(src_shard, dst_sf)
        fbytes, doff, fsha, tsha, shape, dtype = _sha256_file_and_tensor(dst_sf, ekey)
        shards_meta.append(
            {
                "file": final_fname,
                "bytes": fbytes,
                "data_offset": doff,
                "sha256": fsha,
                "group": "engram",
            }
        )
        tensors_doc[ekey] = {
            "kind": "exact",
            "layer": int(eli),
            "role": "engram",
            "shape": shape,
            "dtype": dtype,
            "shard": global_si,
            "parts": {"data": ekey},
        }
        tensor_sha256[ekey] = tsha
        weight_map[ekey] = final_fname
        total_payload_bytes += fbytes - doff
        global_si += 1

    cfg_doc = config_document(source_config)
    if isinstance(cfg_doc.get("text_config"), dict):
        cfg_doc["text_config"]["quantization_config"] = dict(cfg_doc["quantization_config"])
    cfg_bytes = (json.dumps(cfg_doc, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    csha = hashlib.sha256(cfg_bytes).hexdigest()
    w_sha = weights_sha256(tensor_sha256, tensors_doc)

    meta_doc: Dict[str, Any] = {
        "snapshot": SNAPSHOT,
        "partial": None,
        "names": dict(HY41_NAMES),
        "shards": shards_meta,
        "tensor_sha256": tensor_sha256,
        "weights_sha256": w_sha,
        "a8_block_size": A8_BLOCK_DEFAULT,
        "model": {
            "model_type": str(source_config.get("model_type", "hy_v4_flash")),
            "config_sha256": csha,
        },
    }
    index_doc = {
        "metadata": {"total_size": int(total_payload_bytes)},
        "weight_map": weight_map,
    }
    _atomic_write_bytes(
        out_dir / INDEX,
        (json.dumps(index_doc, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8"),
    )
    _atomic_write_bytes(out_dir / "config.json", cfg_bytes)
    _atomic_write_bytes(out_dir / MANIFEST, manifest_bytes(meta_doc, tensors_doc))
    for fname in HY41_SUPPORT_FILES:
        src_f = support_files_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, out_dir / fname)
    _atomic_write_bytes(
        out_dir / "conversion_stats.json",
        (
            json.dumps(
                {
                    "weights_sha256": w_sha,
                    "records": len(tensors_doc),
                    "shards": len(shards_meta),
                    "total_payload_bytes": total_payload_bytes,
                    **dict(summary_extra),
                    "units": unit_stats,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8"),
    )
    _fsync_dir(out_dir)
    return {
        "output_dir": str(out_dir),
        "weights_sha256": w_sha,
        "shards": len(shards_meta),
        "records": len(tensors_doc),
        "total_payload_bytes": total_payload_bytes,
    }


def convert(args: argparse.Namespace) -> None:
    src_dir = Path(args.source).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / ".shards"
    shards_dir.mkdir(exist_ok=True)
    state_dir = out_dir / "_cal_state"
    state_dir.mkdir(exist_ok=True)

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

    expert_code = v2_code_name(args.code)
    max_shard_bytes = int(args.max_shard_mib) * 1024 * 1024
    device = torch.device("mps" if torch.backends.mps.is_available() and not args.cpu_cal else "cpu")

    print(
        f"Hy4.1-flash streaming FITQ 2.0 converter: {num_layers}L H={hidden} L={latent_dim} E={num_experts} inter={moe_inter}",
        flush=True,
    )
    print(
        f"  source={src_dir}\n  output={out_dir}\n  device={device} code={expert_code} "
        f"keep={args.keep} sigma_reg={args.sigma_reg} swiglu_limit={swiglu_lim} "
        f"batch_experts={args.batch_experts} tool_cal_frac={args.tool_cal_frac}",
        flush=True,
    )

    reader = ShardedReader(src_dir, max_open=4)
    quantizer = Fitq2MetalQuantizer(lib_path=args.fitq2_lib, use_mps=(device.type == "mps"))
    print(f"  fitq2_lib={quantizer.lib_path}", flush=True)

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

    # 1. Globals + DFly2.1 + SigLIP2 ViT exact unit
    if not (shards_dir / "globals.meta.json").is_file():
        t_g0 = time.monotonic()
        gw = Fitq2ContainerWriter()
        gw.add_exact("model.embed_tokens.weight", reader.get_raw("model.embed_tokens.weight").to(torch.bfloat16).contiguous(), layer=-1, role="native", group="core")
        gw.add_exact("model.norm.weight", reader.get_raw("model.norm.weight").to(torch.bfloat16).contiguous(), layer=-1, role="native", group="core")
        gw.add_exact("lm_head.weight", reader.get_raw("lm_head.weight").to(torch.bfloat16).contiguous(), layer=-1, role="head", group="core")
        for hk in ("model.hc_head.hc_head_base", "model.hc_head.hc_head_fn", "model.hc_head.hc_head_scale"):
            gw.add_exact(hk, reader.get_raw(hk).contiguous(), layer=-1, role="native", group="core")
        dfly_keys = reader.keys_with_prefix("model.dfly_layers.")
        for k in dfly_keys:
            gw.add_exact(k, reader.get_raw(k).contiguous(), layer=-1, role="dfly", group="dfly")
        vis_keys = reader.keys_with_prefix("vit.")
        for k in vis_keys:
            gw.add_exact(k, reader.get_raw(k).contiguous(), layer=-1, role="vision", group="vision")
        meta_g = write_unit_shards(
            gw, shards_dir, "globals", max_shard_bytes=max_shard_bytes,
            extra_stats={"sec": round(time.monotonic() - t_g0, 2), "dfly_tensors": len(dfly_keys), "vision_tensors": len(vis_keys)},
        )
        print(
            f"[globals] done in {time.monotonic()-t_g0:.1f}s (dfly={len(dfly_keys)}, vision={len(vis_keys)}, shards={len(meta_g['shards'])})",
            flush=True,
        )
        del gw

    # 2. Resume scan across layers
    start_layer = 0
    x4_cpu: Optional[torch.Tensor] = None
    for li in range(num_layers - 1, -1, -1):
        meta_ok = (shards_dir / f"layer_{li:02d}.meta.json").is_file()
        st_path = state_dir / f"X4_after_L{li:02d}.pt"
        if meta_ok and st_path.is_file():
            start_layer = li + 1
            x4_cpu = torch.load(st_path, weights_only=True)
            print(f"[resume] resuming at layer {start_layer}/{num_layers} from {st_path.name}", flush=True)
            break

    if x4_cpu is None:
        embed_w = reader.get_raw("model.embed_tokens.weight").to(torch.bfloat16)
        x4_cpu = embed_w[cal_ids].view(N_toks, 1, hidden).expand(N_toks, 4, hidden).clone()
        del embed_w
        gc.collect()

    stats_path = out_dir / "quant_stats.jsonl"
    t_total = time.monotonic()
    end_layer = num_layers if args.end_layer <= 0 else min(num_layers, args.end_layer)

    for li in range(start_layer, end_layer):
        t0 = time.monotonic()
        p = f"model.layers.{li}."
        writer = Fitq2ContainerWriter()

        # Optional Engram layer before attention (embedding itself is attached at finalize via APFS clone)
        if li in engram_set:
            x4_cpu, eng_bb = forward_engram_hy41_mps(x4_cpu, cal_ids, reader, li, tc, device)
            for k, v in eng_bb.items():
                writer.add_exact(k, v, layer=li, role="engram", group="core")
            del eng_bb

        # IHC Attention collapse + MLA + post_proj_norm + IHC add
        hc_a_fn = reader.get_raw(p + "hc_attn_layer.hc_pre.hc_fn").contiguous()
        hc_a_base = reader.get_raw(p + "hc_attn_layer.hc_pre.hc_base").contiguous()
        hc_a_scale = reader.get_raw(p + "hc_attn_layer.hc_pre.hc_scale").contiguous()
        in_norm = reader.get_raw(p + "input_layernorm.weight").to(torch.bfloat16).contiguous()
        writer.add_exact(p + "hc_attn_layer.hc_pre.hc_fn", hc_a_fn, layer=li, role="native", group="core")
        writer.add_exact(p + "hc_attn_layer.hc_pre.hc_base", hc_a_base, layer=li, role="native", group="core")
        writer.add_exact(p + "hc_attn_layer.hc_pre.hc_scale", hc_a_scale, layer=li, role="native", group="core")
        writer.add_exact(p + "input_layernorm.weight", in_norm, layer=li, role="native", group="core")

        col_a, post_a = ihc_collapse_mps(x4_cpu, hc_a_fn, hc_a_base, hc_a_scale, eps, gate_eps, post_mag, device)
        h_attn = rms_norm(col_a.view(B, T, hidden), in_norm, eps)
        del col_a
        attn_out, attn_bb = forward_mla_hy41_mps(h_attn, reader, li, tc, device, micro_batch=args.micro_batch)
        o_norm = attn_bb[p + "self_attn.post_proj_norm.weight"]
        for k, v in attn_bb.items():
            writer.add_exact(k, v, layer=li, role="native", group="core")
        del h_attn, attn_bb
        x4_cpu = ihc_add_mps(x4_cpu, attn_out.view(N_toks, hidden), post_a, o_norm, eps, device)
        del attn_out, post_a
        t_attn = time.monotonic() - t0

        # IHC MLP collapse + post_attention_layernorm
        hc_m_fn = reader.get_raw(p + "hc_mlp_layer.hc_pre.hc_fn").contiguous()
        hc_m_base = reader.get_raw(p + "hc_mlp_layer.hc_pre.hc_base").contiguous()
        hc_m_scale = reader.get_raw(p + "hc_mlp_layer.hc_pre.hc_scale").contiguous()
        post_norm = reader.get_raw(p + "post_attention_layernorm.weight").to(torch.bfloat16).contiguous()
        writer.add_exact(p + "hc_mlp_layer.hc_pre.hc_fn", hc_m_fn, layer=li, role="native", group="core")
        writer.add_exact(p + "hc_mlp_layer.hc_pre.hc_base", hc_m_base, layer=li, role="native", group="core")
        writer.add_exact(p + "hc_mlp_layer.hc_pre.hc_scale", hc_m_scale, layer=li, role="native", group="core")
        writer.add_exact(p + "post_attention_layernorm.weight", post_norm, layer=li, role="native", group="core")

        col_m, post_m = ihc_collapse_mps(x4_cpu, hc_m_fn, hc_m_base, hc_m_scale, eps, gate_eps, post_mag, device)
        h_flat = rms_norm(col_m, post_norm, eps)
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
            writer.add_exact(mp + "gate_proj.weight", wg.cpu().contiguous(), layer=li, role="native", group="core")
            writer.add_exact(mp + "up_proj.weight", wu.cpu().contiguous(), layer=li, role="native", group="core")
            writer.add_exact(mp + "down_proj.weight", wd.cpu().contiguous(), layer=li, role="native", group="core")
            writer.add_exact(mp + "post_fc2_norm.weight", fc2_norm, layer=li, role="native", group="core")
            write_unit_shards(
                writer, shards_dir, f"layer_{li:02d}", max_shard_bytes=max_shard_bytes,
                extra_stats={"layer": li, "dense": True, "sec": round(time.monotonic() - t0, 2)},
            )
            del wg, wu, wd, y_flat, writer, h_flat, post_m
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

            writer.add_exact(mp + "gate.weight", gate_w, layer=li, role="native", group="core")
            writer.add_exact(mp + "gate.e_score_correction_bias", bias, layer=li, role="native", group="core")
            writer.add_exact(mp + "combine_output_norm.weight", comb_norm, layer=li, role="native", group="core")
            writer.add_exact(mp + "routed_expert_down_proj.weight", w_ld, layer=li, role="native", group="core")
            writer.add_exact(mp + "routed_expert_up_proj.weight", w_lu, layer=li, role="native", group="core")
            writer.add_exact(mp + "shared_experts.gate_proj.weight", w_sg, layer=li, role="native", group="core")
            writer.add_exact(mp + "shared_experts.up_proj.weight", w_su, layer=li, role="native", group="core")
            writer.add_exact(mp + "shared_experts.down_proj.weight", w_sd, layer=li, role="native", group="core")

            # Compute shared expert output AND latent input z = h_flat @ w_ld^T + H_gu on MPS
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
            h_gu = trace_normalize_hessian((h_f32_dev.cpu().double() / float(N_toks)).contiguous().numpy())
            del h_f32_dev, w_ld_d, w_sg_d, w_su_d, w_sd_d
            if device.type == "mps":
                torch.mps.empty_cache()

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

            # Shared sign_in vectors (128-aligned FWHT) for gate/up and down
            si_gu_name = sign_in_record_name(li, "experts", latent_dim)
            si_gu_vec = derive_sign_in(si_gu_name, latent_dim, seed=args.seed)
            si_dn_name = sign_in_record_name(li, "down", moe_inter)
            si_dn_vec = derive_sign_in(si_dn_name, moe_inter, seed=args.seed)

            gu_all = reader.get_raw(mp + "experts.gate_up_proj")  # [512, 3072, 1536] bf16
            dn_all = reader.get_raw(mp + "experts.down_proj")     # [512, 1536, 1536] bf16

            gu_snrs: List[float] = []
            dn_snrs: List[float] = []
            mix_acc = torch.zeros((N_toks, latent_dim), dtype=torch.float32)
            base = f"{mp}experts"

            for e0 in range(0, num_experts, args.batch_experts):
                e1 = min(num_experts, e0 + args.batch_experts)
                be = e1 - e0
                ws_gu: List[np.ndarray] = []
                cs_gu: List[str] = []
                ns_gu: List[str] = []
                w_dn_raw: List[np.ndarray] = []

                for e in range(e0, e1):
                    ep = f"{base}.{e}."
                    wg = gu_all[e, :moe_inter, :].float().contiguous().numpy()
                    wu = gu_all[e, moe_inter:, :].float().contiguous().numpy()
                    wd = dn_all[e].float().contiguous().numpy()
                    c_gu = "plain8" if (_has_dead_outputs(wg) or _has_dead_outputs(wu)) else expert_code
                    ws_gu.extend([wg, wu])
                    cs_gu.extend([c_gu, c_gu])
                    ns_gu.extend([ep + "gate_proj.weight", ep + "up_proj.weight"])
                    w_dn_raw.append(wd)

                out_gu = quantizer.quantize_batch_same_H(
                    ws_gu, h_gu, cs_gu,
                    sign_in=si_gu_vec, out_signs_keys=ns_gu,
                    seed=args.seed, sigma_reg=args.sigma_reg, keep=args.keep,
                    refit=True, compute_h_metric=False, return_w_q=True,
                )
                del ws_gu

                act_list: List[Optional[torch.Tensor]] = []
                tok_list: List[Optional[torch.Tensor]] = []
                wt_list: List[Optional[torch.Tensor]] = []
                h_dn_raw = np.empty((be, moe_inter, moe_inter), dtype=np.float64)
                dn_cnts = np.empty(be, dtype=np.int64)
                cs_dn: List[str] = []
                ns_dn: List[str] = []

                for j, e in enumerate(range(e0, e1)):
                    ep = f"{base}.{e}."
                    rec_g, met_g = out_gu[2 * j]
                    rec_u, met_u = out_gu[2 * j + 1]
                    gu_snrs.append(float(met_g["snr_db"]))
                    gu_snrs.append(float(met_u["snr_db"]))
                    writer.add_linear(ep + "gate_proj.weight", rec_g, layer=li, role="expert", sign_in_name=si_gu_name, group="experts")
                    writer.add_linear(ep + "up_proj.weight", rec_u, layer=li, role="expert", sign_in_name=si_gu_name, group="experts")

                    s0, s1 = offsets[e], offsets[e + 1]
                    m_e = s1 - s0
                    dn_cnts[j] = m_e
                    if m_e > 0:
                        tok_ids = sorted_tok[s0:s1]
                        wt_e = sorted_w[s0:s1]
                        z_e = z_flat[tok_ids].to(device)
                        g_e = F.linear(z_e, torch.from_numpy(met_g["weight_q"]).to(device=device, dtype=torch.bfloat16))
                        u_e = F.linear(z_e, torch.from_numpy(met_u["weight_q"]).to(device=device, dtype=torch.bfloat16))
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
                    cs_dn.append("plain8" if _has_dead_outputs(w_dn_raw[j]) else expert_code)
                    ns_dn.append(ep + "down_proj.weight")
                del out_gu

                h_dn_shrunk, _ = shrink_moe_down_hessians(
                    h_dn_raw, n_samples=dn_cnts, tau=args.diag_shrink_tau, sigma_reg=0.0
                )
                hs_dn = [h_dn_shrunk[j] for j in range(be)]
                out_dn = quantizer.quantize_batch_distinct_H(
                    w_dn_raw, hs_dn, cs_dn,
                    sign_in=si_dn_vec, out_signs_keys=ns_dn,
                    seed=args.seed, sigma_reg=args.sigma_reg, keep=args.keep,
                    refit=True, compute_h_metric=False, return_w_q=True,
                )
                del w_dn_raw, h_dn_raw, h_dn_shrunk, hs_dn

                for j, e in enumerate(range(e0, e1)):
                    ep = f"{base}.{e}."
                    rec_d, met_d = out_dn[j]
                    dn_snrs.append(float(met_d["snr_db"]))
                    writer.add_linear(ep + "down_proj.weight", rec_d, layer=li, role="expert", sign_in_name=si_dn_name, group="experts")
                    act_e = act_list[j]
                    if act_e is not None:
                        w_dq = torch.from_numpy(met_d["weight_q"]).to(device=device, dtype=torch.bfloat16)
                        y_e = F.linear(act_e, w_dq).float().cpu() * wt_list[j].unsqueeze(-1)
                        mix_acc.index_add_(0, tok_list[j], y_e)
                        del w_dq, y_e, act_e
                del out_dn, act_list, tok_list, wt_list

            del gu_all, dn_all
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

            dt = time.monotonic() - t0
            mean_gu = float(np.mean(gu_snrs))
            mean_dn = float(np.mean(dn_snrs))
            rec = {
                "layer": li,
                "code": expert_code,
                "attn_s": round(t_attn, 2),
                "total_s": round(dt, 2),
                "gu_snr_db": round(mean_gu, 3),
                "dn_snr_db": round(mean_dn, 3),
                "min_expert_toks": int(min(counts)),
                "max_expert_toks": int(max(counts)),
            }
            write_unit_shards(writer, shards_dir, f"layer_{li:02d}", max_shard_bytes=max_shard_bytes, extra_stats=rec)
            with stats_path.open("a") as sf:
                sf.write(json.dumps(rec) + "\n")
            eta_min = (end_layer - 1 - li) * dt / 60.0
            print(
                f"[L{li:02d}/{num_layers-1}] FITQ2({expert_code}) | {dt:.1f}s (attn {t_attn:.1f}s) | "
                f"gu={mean_gu:.2f}dB dn={mean_dn:.2f}dB | toks/E=[{min(counts)},{max(counts)}] | ETA {eta_min:.1f}m",
                flush=True,
            )
            del writer, h_gu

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
        print("[finalize] assembling FITQ 2.0 container, APFS-cloning Engram shards, writing manifest + index...", flush=True)
        expected_units = ["globals"] + [f"layer_{li:02d}" for li in range(num_layers)]
        engram_shards = [
            (eli, f"model.layers.{eli}.engram_layer.multi_head_embedding.embedding.weight",
             src_dir / reader.shard_of(f"model.layers.{eli}.engram_layer.multi_head_embedding.embedding.weight"))
            for eli in engram_0idx
        ]
        summary = _finalize_hy41_fitq2(
            out_dir,
            shards_dir,
            source_config=cfg,
            support_files_dir=src_dir,
            expected_units=expected_units,
            engram_shards=engram_shards,
            summary_extra={"expert_code": expert_code, "keep": args.keep, "sigma_reg": args.sigma_reg},
        )
        if not args.keep_cal_state:
            shutil.rmtree(state_dir, ignore_errors=True)
            shutil.rmtree(shards_dir, ignore_errors=True)
        print(
            f"DONE: {summary['shards']} shards, {summary['records']:,} records, "
            f"{summary['total_payload_bytes'] / (1 << 30):.2f} GiB in {(time.monotonic() - t_total) / 60:.1f} min -> {out_dir}",
            flush=True,
        )

    reader.close()
    quantizer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="Source official BF16 Hy4.1-flash dir")
    ap.add_argument("--output", required=True, help="Destination FITQ 2.0 checkpoint dir")
    ap.add_argument("--fitq2-lib", default=str(_default_fitq2_lib()), help="Path to libtf_fitq2_quant.dylib")
    ap.add_argument("--cal-dir", default=str(DEFAULT_CAL_DIR), help="Directory with standard_cal_data")
    ap.add_argument("--cal-rows", type=int, default=128)
    ap.add_argument("--cal-cols", type=int, default=512)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--batch-experts", type=int, default=16)
    ap.add_argument("--code", default="fq3", help="FITQ 2.0 expert code (default: fq3 = 3.0 bpw)")
    ap.add_argument("--keep", type=int, default=64, choices=(16, 32, 64, 128, 256, 512, 1024))
    ap.add_argument("--sigma-reg", type=float, default=0.025)
    ap.add_argument("--diag-shrink-tau", type=float, default=256.0)
    ap.add_argument("--tool-cal-frac", type=float, default=0.25)
    ap.add_argument("--max-shard-mib", type=int, default=4096)
    ap.add_argument("--end-layer", type=int, default=0)
    ap.add_argument("--seed", type=int, default=787)
    ap.add_argument("--cpu-cal", action="store_true")
    ap.add_argument("--keep-cal-state", action="store_true")
    args = ap.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
