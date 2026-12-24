#!/usr/bin/env python3
"""Distributed, layer-streaming Metal GPU FITQ 2.0 quantizer for zai-org/GLM-5.4-BF16.

Supports running multiple M5 Ultra workers concurrently against shared NAS storage:
  1. --build-plan: computes deterministic sensitivity-weighted 3.0 bpw mixed plan from Hessians.
  2. --worker: claims ready BF16 layers via atomic lockdirs on NAS, quantizes on Metal GPU,
     and streams each finished aligned FITQ 2.0 layer shard directly into <out-dir>/.shards/.
  3. --finalize: renames streamed shards to model-XXXXX-of-YYYYY.safetensors and writes the
     signed fitq_manifest.json, model.safetensors.index.json, config.json, and support files.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.fitq2_quant.bridge import (  # noqa: E402
    DEAD_OUTPUT_ABSMAX,
    ROTATION,
    Fitq2MetalQuantizer,
    LinearRecord,
    derive_sign_in,
    sign_in_record_name,
    v2_code_name,
)
from tools.fitq2_quant.container import Fitq2ContainerWriter  # noqa: E402
from tools.fitq2_quant.glm_loop_plan import (  # noqa: E402
    SafeShardReader,
    adaptive_eb_shrink_hessians,
    build_glm_loop_code_plan,
    compute_swiglu_scales,
    finalize_streamed_container,
    load_code_plan,
    load_glm_down_hessians,
    load_glm_h1,
    partition_unit_keys,
    release_lock,
    save_code_plan,
    shrink_moe_down_hessians,
    trace_normalize_hessian,
    try_claim_lock,
    unit_shards_ready,
    write_unit_shards,
)


def _has_dead_outputs(w_nk: np.ndarray) -> bool:
    return bool(np.any(np.max(np.abs(w_nk), axis=1) <= DEAD_OUTPUT_ABSMAX))


def _is_full_dead_blocks_only(w_nk: np.ndarray, rot_out: int = ROTATION) -> bool:
    n = int(w_nk.shape[0])
    dead = np.max(np.abs(w_nk), axis=1) <= DEAD_OUTPUT_ABSMAX
    for lo in range(0, n, rot_out):
        blk = dead[lo : lo + rot_out]
        if np.any(blk) and not np.all(blk):
            return False
    return True


def _quantize_or_exact(
    quantizer: Fitq2MetalQuantizer,
    writer: Fitq2ContainerWriter,
    name: str,
    tensor: torch.Tensor,
    h_mat: Optional[np.ndarray],
    code: str,
    *,
    layer: int,
    role: str,
    sign_in_name: str,
    group: str,
    seed: int,
    sigma_reg: float,
    keep: int,
) -> Dict[str, Any]:
    if code == "bf16" or tensor.ndim != 2:
        writer.add_exact(name, tensor, layer=layer, role=role, group=group)
        return {"code": "exact", "snr_db": float("inf")}
    n, k = int(tensor.shape[0]), int(tensor.shape[1])
    if n % ROTATION != 0 or k % ROTATION != 0:
        writer.add_exact(name, tensor, layer=layer, role=role, group=group)
        return {"code": "exact", "snr_db": float("inf")}

    w_np = tensor.float().numpy()
    use_code = v2_code_name(code)
    if _has_dead_outputs(w_np):
        if _is_full_dead_blocks_only(w_np, ROTATION):
            use_code = "plain8"
        else:
            writer.add_exact(name, tensor, layer=layer, role=role, group=group)
            return {"code": "exact_dead_fallback", "snr_db": float("inf")}

    rec, met = quantizer.quantize_matrix(
        w_np,
        h_mat,
        use_code,
        sign_in_key=sign_in_name,
        out_signs_key=name,
        seed=seed,
        sigma_reg=sigma_reg,
        keep=keep,
        refit=True,
    )
    writer.add_linear(name, rec, layer=layer, role=role, sign_in_name=sign_in_name, group=group)
    return {"code": use_code, **met}


def _dense_quant_spec(key: str, layer: int) -> Optional[Tuple[str, str]]:
    """Return (hess_kind, stack_name) if this non-expert layer weight should be FITQ2 quantized, else None."""
    pfx = f"model.language_model.layers.{layer}."
    if not key.startswith(pfx) or ".mlp.experts." in key:
        return None
    rel = key[len(pfx) :]
    table = {
        "self_attn.q_a_proj.weight": ("in", "attn_in"),
        "self_attn.indexer.wk.weight": ("in", "attn_in"),
        "self_attn.q_b_proj.weight": ("q_lora", "q_lora"),
        "self_attn.indexer.wq_b.weight": ("q_lora", "q_lora"),
        "self_attn.kv_b_proj.weight": ("none", "kv_lora"),
        "self_attn.o_proj.weight": ("none", "o_proj"),
        "mlp.gate_proj.weight": ("gate_up", "mlp_in"),
        "mlp.up_proj.weight": ("gate_up", "mlp_in"),
        "mlp.down_proj.weight": ("dense_down", "mlp_down"),
        "mlp.shared_experts.gate_proj.weight": ("gate_up", "mlp_in"),
        "mlp.shared_experts.up_proj.weight": ("gate_up", "mlp_in"),
        "mlp.shared_experts.down_proj.weight": ("shared_down", "shared_down"),
        "eh_proj.weight": ("none", "eh_proj"),
    }
    return table.get(rel)


def quantize_globals_unit(
    quantizer: Fitq2MetalQuantizer,
    reader: SafeShardReader,
    keys: Sequence[str],
    hess_dir: Optional[Path],
    shards_dir: Path,
    *,
    lm_head_code: str,
    hidden: int,
    seed: int,
    sigma_reg: float,
    keep: int,
    max_shard_bytes: int,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    tensors = reader.read_tensors_for_keys(keys)
    writer = Fitq2ContainerWriter()
    head_h = trace_normalize_hessian(load_glm_h1(hess_dir, "lm_head.h.bin", hidden))
    head_met: Dict[str, Any] = {}

    for k in sorted(keys):
        t = tensors[k]
        if k == "lm_head.weight":
            si_name = sign_in_record_name(-1, "head", int(t.shape[1]))
            head_met = _quantize_or_exact(
                quantizer, writer, k, t, head_h, lm_head_code,
                layer=-1, role="head", sign_in_name=si_name, group="core",
                seed=seed, sigma_reg=sigma_reg, keep=keep,
            )
        elif k.startswith("model.visual."):
            writer.add_exact(k, t, layer=-1, role="vision", group="vision")
        else:
            writer.add_exact(k, t, layer=-1, role="native", group="core")

    head_h_rel = float(head_met.get("hessian_weighted_relative_error", 0.0))
    head_h_snr = round(-10.0 * math.log10(max(head_h_rel, 1e-30)), 2) if head_h_rel > 0.0 else None
    stats = {
        "sec": round(time.monotonic() - t0, 2),
        "lm_head_code": head_met.get("code", lm_head_code),
        "lm_head_snr_db": round(float(head_met.get("snr_db", 0.0)), 2) if np.isfinite(head_met.get("snr_db", 0.0)) else None,
        "lm_head_h_snr_db": head_h_snr,
    }
    meta = write_unit_shards(writer, shards_dir, "globals", max_shard_bytes=max_shard_bytes, extra_stats=stats)
    del tensors, head_h, writer
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    print(
        f"[globals] done in {stats['sec']:.1f}s lm_head={stats['lm_head_code']} "
        f"(frob={stats['lm_head_snr_db']}dB H={stats['lm_head_h_snr_db']}dB) shards={len(meta['shards'])}",
        flush=True,
    )
    return stats


def quantize_layer_unit(
    quantizer: Fitq2MetalQuantizer,
    reader: SafeShardReader,
    layer: int,
    keys: Sequence[str],
    hess_dir: Optional[Path],
    code_plan: Mapping[Tuple[int, int, str], str],
    shards_dir: Path,
    *,
    num_experts: int,
    hidden: int,
    inter: int,
    dense_inter: int,
    dense_layers: int,
    dense_code: str,
    seed: int,
    sigma_reg: float,
    keep: int,
    batch_experts: int,
    swiglu_balance: bool,
    adaptive_eb: bool,
    diag_shrink_tau: float,
    max_shard_bytes: int,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    t_io0 = time.monotonic()
    tensors = reader.read_tensors_for_keys(keys)
    io_sec = time.monotonic() - t_io0

    writer = Fitq2ContainerWriter()
    is_moe = layer >= dense_layers

    # Load and trace-normalize layer Hessians (MTP layer 78 falls back cleanly to H=I)
    h_in = trace_normalize_hessian(load_glm_h1(hess_dir, f"layer_{layer:02d}_in.h.bin", hidden))
    h_ql = trace_normalize_hessian(load_glm_h1(hess_dir, f"layer_{layer:02d}_q_lora.h.bin", 2048))
    h_gu = trace_normalize_hessian(load_glm_h1(hess_dir, f"layer_{layer:02d}_gate_up.h.bin", hidden))
    h_dd = trace_normalize_hessian(load_glm_h1(hess_dir, f"layer_{layer:02d}_dense_down.h.bin", dense_inter)) if not is_moe else None
    h_sd = trace_normalize_hessian(load_glm_h1(hess_dir, f"layer_{layer:02d}_shared_down.h.bin", inter)) if is_moe else None

    hess_map = {
        "in": h_in,
        "q_lora": h_ql,
        "gate_up": h_gu,
        "dense_down": h_dd,
        "shared_down": h_sd,
        "none": None,
    }

    # 1) Non-expert layer tensors (attention, norms, router, dense MLP / shared experts)
    dense_snrs: List[float] = []
    for k in sorted(keys):
        if ".mlp.experts." in k:
            continue
        t = tensors[k]
        spec = _dense_quant_spec(k, layer)
        if spec is None:
            writer.add_exact(k, t, layer=layer, role="native", group="core")
        else:
            h_kind, stack = spec
            si_name = sign_in_record_name(layer, stack, int(t.shape[1]))
            met = _quantize_or_exact(
                quantizer, writer, k, t, hess_map[h_kind], dense_code,
                layer=layer, role="core", sign_in_name=si_name, group="core",
                seed=seed, sigma_reg=sigma_reg, keep=keep,
            )
            if "snr_db" in met and np.isfinite(met["snr_db"]):
                dense_snrs.append(float(met["snr_db"]))
        del tensors[k]

    # 2) Routed MoE experts (256 experts x {gate_proj, up_proj, down_proj})
    gu_snrs: List[float] = []
    dn_snrs: List[float] = []
    gu_h_snrs: List[float] = []
    dn_h_snrs: List[float] = []
    eb_stats: Dict[str, float] = {}

    if is_moe:
        base = f"model.language_model.layers.{layer}.mlp.experts"
        h_dn_all, dn_counts = load_glm_down_hessians(hess_dir, layer, num_experts, inter)
        if h_dn_all is not None:
            if diag_shrink_tau > 0.0:
                h_dn_all, eb_stats = shrink_moe_down_hessians(
                    h_dn_all, n_samples=dn_counts, tau=diag_shrink_tau, sigma_reg=0.0
                )
            elif adaptive_eb:
                h_dn_all, eb_stats = adaptive_eb_shrink_hessians(h_dn_all, n_samples=dn_counts)
            else:
                for e in range(num_experts):
                    hn = trace_normalize_hessian(h_dn_all[e])
                    h_dn_all[e] = hn if hn is not None else np.eye(inter, dtype=np.float64)

        # Apply exact SwiGLU channel balancing per expert (in float64) before quantization
        g_mats: List[np.ndarray] = []
        u_mats: List[np.ndarray] = []
        d_mats: List[np.ndarray] = []
        for e in range(num_experts):
            kg = f"{base}.{e}.gate_proj.weight"
            ku = f"{base}.{e}.up_proj.weight"
            kd = f"{base}.{e}.down_proj.weight"
            wg = tensors.pop(kg).float().numpy()
            wu = tensors.pop(ku).float().numpy()
            wd = tensors.pop(kd).float().numpy()
            if swiglu_balance:
                h_e = h_dn_all[e] if h_dn_all is not None else None
                s = compute_swiglu_scales(wd, h_e)
                wu = (wu.astype(np.float64) * s[:, None]).astype(np.float32)
                wd = (wd.astype(np.float64) / s[None, :]).astype(np.float32)
                if h_dn_all is not None:
                    h_dn_all[e] = (s[:, None] * h_dn_all[e]) * s[None, :]
            g_mats.append(wg)
            u_mats.append(wu)
            d_mats.append(wd)

        si_gu_name = sign_in_record_name(layer, "experts", hidden)
        si_gu_vec = derive_sign_in(si_gu_name, hidden, seed=seed)
        si_dn_name = sign_in_record_name(layer, "down", inter)
        si_dn_vec = derive_sign_in(si_dn_name, inter, seed=seed)

        # Batch gate_proj + up_proj sharing h_gu and si_gu_vec
        for e0 in range(0, num_experts, batch_experts):
            e1 = min(num_experts, e0 + batch_experts)
            ws_b: List[np.ndarray] = []
            cs_b: List[str] = []
            ns_b: List[str] = []
            for e in range(e0, e1):
                c_gu = v2_code_name(code_plan[(layer, e, "gu")])
                wg, wu = g_mats[e], u_mats[e]
                if _has_dead_outputs(wg) or _has_dead_outputs(wu):
                    c_gu = "plain8"
                ws_b.extend([wg, wu])
                cs_b.extend([c_gu, c_gu])
                ns_b.extend([f"{base}.{e}.gate_proj.weight", f"{base}.{e}.up_proj.weight"])
            sample_h = (e0 == 0) and (h_gu is not None)
            out_b = quantizer.quantize_batch_same_H(
                ws_b, h_gu, cs_b, sign_in=si_gu_vec, out_signs_keys=ns_b,
                seed=seed, sigma_reg=sigma_reg, keep=keep, refit=True, compute_h_metric=sample_h,
            )
            for nm, (rec, met) in zip(ns_b, out_b):
                writer.add_linear(nm, rec, layer=layer, role="expert", sign_in_name=si_gu_name, group="experts")
                gu_snrs.append(float(met["snr_db"]))
                if sample_h and met.get("hessian_metric_status") == "ok":
                    hr = float(met.get("hessian_weighted_relative_error", 0.0))
                    if hr > 0.0:
                        gu_h_snrs.append(-10.0 * math.log10(max(hr, 1e-30)))
            # Free source numpy arrays progressively
            for e in range(e0, e1):
                g_mats[e] = np.empty(0, dtype=np.float32)
                u_mats[e] = np.empty(0, dtype=np.float32)

        # Batch down_proj across batch_experts (per-expert h_dn_all[e], shared si_dn_vec)
        for e0 in range(0, num_experts, batch_experts):
            e1 = min(num_experts, e0 + batch_experts)
            ws_d: List[np.ndarray] = []
            hs_d: List[Optional[np.ndarray]] = []
            cs_d: List[str] = []
            ns_d: List[str] = []
            for e in range(e0, e1):
                c_dn = v2_code_name(code_plan[(layer, e, "down")])
                wd = d_mats[e]
                if _has_dead_outputs(wd):
                    c_dn = "plain8"
                ws_d.append(wd)
                hs_d.append(h_dn_all[e] if h_dn_all is not None else None)
                cs_d.append(c_dn)
                ns_d.append(f"{base}.{e}.down_proj.weight")
            sample_h_dn = (e0 == 0) and (h_dn_all is not None)
            out_d = quantizer.quantize_batch_distinct_H(
                ws_d, hs_d, cs_d, sign_in=si_dn_vec, out_signs_keys=ns_d,
                seed=seed, sigma_reg=sigma_reg, keep=keep, refit=True, compute_h_metric=sample_h_dn,
            )
            for nm, (rec, met) in zip(ns_d, out_d):
                writer.add_linear(nm, rec, layer=layer, role="expert", sign_in_name=si_dn_name, group="experts")
                dn_snrs.append(float(met["snr_db"]))
                if sample_h_dn and met.get("hessian_metric_status") == "ok":
                    hr = float(met.get("hessian_weighted_relative_error", 0.0))
                    if hr > 0.0:
                        dn_h_snrs.append(-10.0 * math.log10(max(hr, 1e-30)))
            for e in range(e0, e1):
                d_mats[e] = np.empty(0, dtype=np.float32)
        del g_mats, u_mats, d_mats, h_dn_all

    t_wr0 = time.monotonic()
    stats = {
        "layer": layer,
        "io_sec": round(io_sec, 2),
        "dense_snr_db": round(float(np.mean(dense_snrs)), 2) if dense_snrs else None,
        "gu_snr_db": round(float(np.mean(gu_snrs)), 2) if gu_snrs else None,
        "dn_snr_db": round(float(np.mean(dn_snrs)), 2) if dn_snrs else None,
        "gu_h_snr_db": round(float(np.mean(gu_h_snrs)), 2) if gu_h_snrs else None,
        "dn_h_snr_db": round(float(np.mean(dn_h_snrs)), 2) if dn_h_snrs else None,
        **{k: round(v, 4) for k, v in eb_stats.items()},
    }
    meta = write_unit_shards(writer, shards_dir, f"layer_{layer:02d}", max_shard_bytes=max_shard_bytes, extra_stats=stats)
    del tensors, writer, h_in, h_ql, h_gu, h_dd, h_sd, hess_map
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    wr_sec = time.monotonic() - t_wr0
    tot_sec = time.monotonic() - t0
    print(
        f"[L{layer:02d}] {tot_sec:.1f}s (io={io_sec:.1f}s wr={wr_sec:.1f}s) "
        f"dense={stats['dense_snr_db']}dB "
        f"gu={stats['gu_snr_db']}dB(H={stats['gu_h_snr_db']}dB) "
        f"dn={stats['dn_snr_db']}dB(H={stats['dn_h_snr_db']}dB) "
        f"shards={len(meta['shards'])}",
        flush=True,
    )
    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    os.umask(0o000)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--hess-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--plan-json", type=Path, required=True)
    ap.add_argument("--locks-dir", type=Path, default=None)
    ap.add_argument("--worker-id", type=str, default=socket.gethostname())
    ap.add_argument("--build-plan", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--units", type=str, default=None, help="Optional comma-separated explicit units (e.g. layer_00,layer_03)")
    ap.add_argument("--wait-bf16", action="store_true", help="Poll until remaining BF16 shards land on NAS")
    ap.add_argument("--target-bpw", type=float, default=3.0)
    ap.add_argument("--expert-codes", type=str, default="fq2p5,fq3,fq3p5,fq4")
    ap.add_argument("--dense-code", choices=("fq6", "plain8", "bf16"), default="fq6")
    ap.add_argument("--lm-head-code", choices=("fq6", "plain8", "bf16"), default="fq6")
    ap.add_argument("--mtp-code", type=str, default="fq3")
    ap.add_argument("--keep", type=int, default=256, choices=(64, 128, 256, 512, 1024))
    ap.add_argument("--sigma-reg", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=787)
    ap.add_argument("--batch-experts", type=int, default=8)
    ap.add_argument("--max-shard-mib", type=int, default=4096)
    ap.add_argument("--no-swiglu-balance", dest="swiglu_balance", action="store_false", default=True)
    ap.add_argument("--diag-shrink-tau", type=float, default=256.0)
    ap.add_argument("--adaptive-eb", dest="adaptive_eb", action="store_true", default=False)
    ap.add_argument("--no-adaptive-eb", dest="adaptive_eb", action="store_false")
    args = ap.parse_args(argv)

    cfg = json.loads((args.bf16_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    num_layers = int(tc["num_hidden_layers"])  # 78
    mtp_layers = int(tc.get("num_nextn_predict_layers", 1))
    total_layers = num_layers + mtp_layers  # 79 (0..78)
    dense_layers = int(tc.get("first_k_dense_replace", 3))
    num_experts = int(tc["n_routed_experts"])  # 256
    hidden = int(tc["hidden_size"])  # 6144
    inter = int(tc["moe_intermediate_size"])  # 2048
    dense_inter = int(tc["intermediate_size"])  # 12288
    loop_start = int(tc.get("loop_prelude_layers", 26))
    loop_end = loop_start + int(tc.get("loop_layers", 28))

    if args.build_plan:
        if args.hess_dir is None:
            raise ValueError("--build-plan requires --hess-dir")
        codes = [v2_code_name(c.strip()) for c in args.expert_codes.split(",") if c.strip()]
        plan, summary = build_glm_loop_code_plan(
            args.hess_dir,
            num_layers=num_layers,
            dense_layers=dense_layers,
            loop_start=loop_start,
            loop_end=loop_end,
            num_experts=num_experts,
            hidden=hidden,
            inter=inter,
            target_bpw=args.target_bpw,
            allowed_codes=codes,
            mtp_layer=num_layers,
            mtp_code=args.mtp_code,
        )
        args.plan_json.parent.mkdir(parents=True, exist_ok=True)
        save_code_plan(args.plan_json, plan, summary)
        print(f"[plan] saved {args.plan_json}: {json.dumps(summary)}", flush=True)
        if not args.worker and not args.finalize:
            return 0

    bf_wm = json.loads((args.bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
    unit_keys = partition_unit_keys(bf_wm, total_layers=total_layers)
    all_units = ["globals"] + [f"layer_{l:02d}" for l in range(total_layers)]
    shards_dir = args.out_dir / ".shards"
    locks_dir = args.locks_dir if args.locks_dir is not None else (args.out_dir / ".locks")

    if args.worker:
        code_plan, plan_summary = load_code_plan(args.plan_json)
        print(f"[worker {args.worker_id}] loaded plan {args.plan_json}: {plan_summary}", flush=True)
        quantizer = Fitq2MetalQuantizer(use_mps=True)
        reader = SafeShardReader(args.bf16_dir, bf_wm)
        target_units = [u.strip() for u in args.units.split(",") if u.strip()] if args.units else list(all_units)
        max_shard_bytes = int(args.max_shard_mib) * 1024 * 1024

        while True:
            pending = [u for u in target_units if not (shards_dir / f"{u}.meta.json").is_file()]
            if not pending:
                print(f"[worker {args.worker_id}] all {len(target_units)} target units complete.", flush=True)
                break

            claimed_any = False
            waiting_bf16 = 0
            for uid in pending:
                if not unit_shards_ready(args.bf16_dir, bf_wm, unit_keys[uid]):
                    waiting_bf16 += 1
                    continue
                lock_path = try_claim_lock(locks_dir, uid, args.worker_id)
                if lock_path is None:
                    continue
                claimed_any = True
                try:
                    if (shards_dir / f"{uid}.meta.json").is_file():
                        continue
                    print(f"[worker {args.worker_id}] claimed {uid} ({len(unit_keys[uid])} tensors)", flush=True)
                    if uid == "globals":
                        quantize_globals_unit(
                            quantizer, reader, unit_keys[uid], args.hess_dir, shards_dir,
                            lm_head_code=args.lm_head_code, hidden=hidden,
                            seed=args.seed, sigma_reg=args.sigma_reg, keep=args.keep,
                            max_shard_bytes=max_shard_bytes,
                        )
                    else:
                        li = int(uid.split("_")[1])
                        quantize_layer_unit(
                            quantizer, reader, li, unit_keys[uid], args.hess_dir, code_plan, shards_dir,
                            num_experts=num_experts, hidden=hidden, inter=inter, dense_inter=dense_inter,
                            dense_layers=dense_layers, dense_code=args.dense_code,
                            seed=args.seed, sigma_reg=args.sigma_reg, keep=args.keep,
                            batch_experts=args.batch_experts, swiglu_balance=args.swiglu_balance,
                            adaptive_eb=args.adaptive_eb, diag_shrink_tau=args.diag_shrink_tau,
                            max_shard_bytes=max_shard_bytes,
                        )
                finally:
                    release_lock(lock_path)
                break

            if not claimed_any:
                if args.wait_bf16 and pending:
                    print(
                        f"[worker {args.worker_id}] {len(pending)} units pending ({waiting_bf16} waiting on BF16 download, "
                        f"rest locked by peers); sleeping 30s...",
                        flush=True,
                    )
                    time.sleep(30)
                else:
                    print(
                        f"[worker {args.worker_id}] no claimable ready units ({len(pending)} pending, {waiting_bf16} waiting BF16); exiting.",
                        flush=True,
                    )
                    break

    if args.finalize:
        _, plan_summary = load_code_plan(args.plan_json)
        summary = finalize_streamed_container(
            args.out_dir,
            shards_dir,
            source_config=cfg,
            support_files_dir=args.bf16_dir,
            expected_units=all_units,
            code_plan_summary=plan_summary,
        )
        print(
            f"[FINALIZED] FITQ 2.0 checkpoint at {args.out_dir}: {summary['records']} records, "
            f"{summary['shards']} shards, {summary['total_payload_bytes'] / 1e9:.2f} GB, "
            f"weights_sha256={summary['weights_sha256'][:16]}...",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
