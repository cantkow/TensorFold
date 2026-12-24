#!/usr/bin/env python3
"""Native Metal GPU FITQ 2.0 quantizer for Qwen4-35B-A3B (uniform or mixed-BPW)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.fitq2_quant.bridge import (  # noqa: E402
    DEAD_OUTPUT_ABSMAX,
    ROTATION,
    V2_CODES,
    Fitq2MetalQuantizer,
    LinearRecord,
    derive_sign_in,
    sign_in_record_name,
    v2_code_name,
)
from tools.fitq2_quant.container import Fitq2ContainerWriter  # noqa: E402
from tools.fitq2_quant.qwen4_plan import (  # noqa: E402
    QWEN4_NAMES,
    _load_layer_cache,
    _save_layer_cache,
    _score_layer_experts,
    adaptive_eb_shrink_hessians,
    allocate_expert_codes,
    compute_swiglu_scales,
    load_dense_hessians,
    load_down_hessians,
    load_gate_up_hessian,
    load_h_bin_path,
    shrink_moe_down_hessians,
    trace_normalize_hessian,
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
    """Quantize a 2D [N, K] tensor into FITQ 2.0, falling back cleanly to plain8/exact on dead rows."""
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


def quantize_qwen4_layer_experts(
    quantizer: Fitq2MetalQuantizer,
    bf16_dir: Path,
    bf_wm: Mapping[str, str],
    hess_dir: Optional[Path],
    layer: int,
    code_plan: Mapping[Tuple[int, int, str], str],
    *,
    seed: int = 787,
    sigma_reg: float = 0.025,
    keep: int = 512,
    batch_experts: int = 16,
    swiglu_balance: bool = True,
    adaptive_eb: bool = False,
    moe_shrink_tau: float = 256.0,
    cache_dir: Optional[Path] = None,
) -> Tuple[Dict[str, LinearRecord], Dict[str, Dict[str, Any]], Dict[str, float]]:
    """Quantize all 256 routed experts of Qwen4 layer `layer` into FITQ 2.0 LinearRecords."""
    cache_path = (cache_dir / f"experts_L{layer:02d}.npz") if cache_dir is not None else None
    if cache_path is not None:
        cached = _load_layer_cache(cache_path)
        if cached is not None:
            print(f"[L{layer:02d}] resumed {len(cached[0])} expert records from cache", flush=True)
            return cached[0], cached[1], {"resumed": 1.0}

    t0 = time.monotonic()
    base = f"model.language_model.layers.{layer}.mlp.experts"
    gu_key = f"{base}.gate_up_proj"
    dn_key = f"{base}.down_proj"
    with safe_open(bf16_dir / bf_wm[gu_key], framework="pt") as f:
        gu_all = f.get_tensor(gu_key).float().numpy()
    with safe_open(bf16_dir / bf_wm[dn_key], framework="pt") as f:
        dn_all = f.get_tensor(dn_key).float().numpy()

    num_experts, two_inter, hidden = gu_all.shape
    inter = two_inter // 2
    assert dn_all.shape == (num_experts, hidden, inter)

    h_gu, _ = load_gate_up_hessian(hess_dir, layer, hidden)
    h_gu = trace_normalize_hessian(h_gu)
    h_dn_all, dn_counts = load_down_hessians(hess_dir, layer, num_experts, inter)

    eb_stats: Dict[str, float] = {}
    if h_dn_all is not None:
        if moe_shrink_tau > 0.0:
            h_dn_all, eb_stats = shrink_moe_down_hessians(
                h_dn_all, n_samples=dn_counts, tau=moe_shrink_tau, sigma_reg=0.0
            )
        elif adaptive_eb:
            h_dn_all, eb_stats = adaptive_eb_shrink_hessians(h_dn_all, n_samples=dn_counts)

    if swiglu_balance:
        for e in range(num_experts):
            h_e = h_dn_all[e] if h_dn_all is not None else None
            s = compute_swiglu_scales(dn_all[e], h_e)
            gu_all[e, inter:, :] = (gu_all[e, inter:, :].astype(np.float64) * s[:, None]).astype(np.float32)
            dn_all[e] = (dn_all[e].astype(np.float64) / s[None, :]).astype(np.float32)
            if h_dn_all is not None:
                h_dn_all[e] = (s[:, None] * h_dn_all[e]) * s[None, :]

    records: Dict[str, LinearRecord] = {}
    metas: Dict[str, Dict[str, Any]] = {}
    gu_snrs: List[float] = []
    dn_snrs: List[float] = []

    si_gu_name = sign_in_record_name(layer, "experts", hidden)
    si_gu_vec = derive_sign_in(si_gu_name, hidden, seed=seed)
    si_dn_name = sign_in_record_name(layer, "down", inter)
    si_dn_vec = derive_sign_in(si_dn_name, inter, seed=seed)

    # Batch gate_proj + up_proj across batch_experts sharing H_gu and si_gu_vec.
    for e0 in range(0, num_experts, batch_experts):
        e1 = min(num_experts, e0 + batch_experts)
        ws_batch: List[np.ndarray] = []
        codes_batch: List[str] = []
        names_batch: List[str] = []
        for e in range(e0, e1):
            c_gu = v2_code_name(code_plan[(layer, e, "gu")])
            w_gate = gu_all[e, :inter, :]
            w_up = gu_all[e, inter:, :]
            if _has_dead_outputs(w_gate) or _has_dead_outputs(w_up):
                c_gu = "plain8"
            ws_batch.extend([w_gate, w_up])
            codes_batch.extend([c_gu, c_gu])
            names_batch.extend([f"{base}.{e}.gate_proj.weight", f"{base}.{e}.up_proj.weight"])
        out_batch = quantizer.quantize_batch_same_H(
            ws_batch, h_gu, codes_batch, sign_in=si_gu_vec, out_signs_keys=names_batch,
            seed=seed, sigma_reg=sigma_reg, keep=keep, refit=True, compute_h_metric=False,
        )
        for nm, (rec, met) in zip(names_batch, out_batch):
            records[nm] = rec
            metas[nm] = {"layer": layer, "role": "expert", "sign_in_name": si_gu_name, "group": "experts"}
            gu_snrs.append(float(met["snr_db"]))

    # Batch down_proj across batch_experts (distinct per-expert H_down, shared si_dn_vec).
    for e0 in range(0, num_experts, batch_experts):
        e1 = min(num_experts, e0 + batch_experts)
        ws_dn: List[np.ndarray] = []
        hs_dn: List[Optional[np.ndarray]] = []
        codes_dn: List[str] = []
        names_dn: List[str] = []
        for e in range(e0, e1):
            c_dn = v2_code_name(code_plan[(layer, e, "down")])
            w_dn = dn_all[e]
            if _has_dead_outputs(w_dn):
                c_dn = "plain8"
            ws_dn.append(w_dn)
            hs_dn.append(h_dn_all[e] if h_dn_all is not None else None)
            codes_dn.append(c_dn)
            names_dn.append(f"{base}.{e}.down_proj.weight")
        out_dn = quantizer.quantize_batch_distinct_H(
            ws_dn, hs_dn, codes_dn, sign_in=si_dn_vec, out_signs_keys=names_dn,
            seed=seed, sigma_reg=sigma_reg, keep=keep, refit=True, compute_h_metric=False,
        )
        for nm, (rec, met) in zip(names_dn, out_dn):
            records[nm] = rec
            metas[nm] = {"layer": layer, "role": "expert", "sign_in_name": si_dn_name, "group": "experts"}
            dn_snrs.append(float(met["snr_db"]))

    if cache_path is not None:
        _save_layer_cache(cache_path, records, metas)

    dt = time.monotonic() - t0
    stats = {
        "sec": round(dt, 2),
        "gu_snr_db": round(float(np.mean(gu_snrs)), 2),
        "dn_snr_db": round(float(np.mean(dn_snrs)), 2),
        **{k: round(v, 4) for k, v in eb_stats.items()},
    }
    print(
        f"[L{layer:02d}] {dt:.1f}s ({num_experts} experts) "
        f"gu_snr={stats['gu_snr_db']:.2f}dB dn_snr={stats['dn_snr_db']:.2f}dB",
        flush=True,
    )
    return records, metas, stats


def _extract_layer_index(key: str) -> int:
    if key.startswith("model.language_model.layers."):
        rest = key[len("model.language_model.layers.") :]
        dot = rest.find(".")
        if dot > 0 and rest[:dot].isdigit():
            return int(rest[:dot])
    return -1


def _is_dense_quant_candidate(key: str) -> bool:
    if not key.startswith("model.language_model.layers.") or ".mlp.experts." in key:
        return False
    suffixes = (
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".linear_attn.in_proj_qkv.weight",
        ".linear_attn.in_proj_z.weight",
        ".linear_attn.out_proj.weight",
        ".mlp.shared_expert.gate_proj.weight",
        ".mlp.shared_expert.up_proj.weight",
        ".mlp.shared_expert.down_proj.weight",
    )
    return key.endswith(suffixes)


def quantize_ple_fp8_records(
    bf16_dir: Path,
    bf_wm: Mapping[str, str],
    writer: Fitq2ContainerWriter,
) -> None:
    """Quantize the 128 Qwen4 PLE ngram_embedding shards to per-tensor FP8 E4M3 exact records."""
    ng_keys = sorted(k for k in bf_wm if "ngram_embedding.shard_" in k)
    if not ng_keys:
        return
    amax = 0.0
    by_shard: Dict[str, List[str]] = {}
    for k in ng_keys:
        by_shard.setdefault(bf_wm[k], []).append(k)
    for sh, keys in sorted(by_shard.items()):
        with safe_open(bf16_dir / sh, framework="pt") as f:
            for k in keys:
                m = float(f.get_tensor(k).abs().max().item())
                if m > amax:
                    amax = m
    scale = torch.tensor([max(amax / 448.0, 1e-12)], dtype=torch.float32)
    inv_scale = 1.0 / float(scale.item())
    scale_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    writer.add_exact(scale_key, scale, layer=1, role="ple", group="ple")
    for sh, keys in sorted(by_shard.items()):
        with safe_open(bf16_dir / sh, framework="pt") as f:
            for k in keys:
                fp8 = (f.get_tensor(k).float() * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                writer.add_exact(k, fp8, layer=1, role="ple", group="ple")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--hessian-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("uniform", "mixed"), default="mixed")
    ap.add_argument("--uniform-code", type=str, default="fq4")
    ap.add_argument("--target-bpw", type=float, default=3.5)
    ap.add_argument("--expert-codes", type=str, default="fq2,fq2p5,fq3,fq3p5,fq4")
    ap.add_argument("--dense-code", choices=("fq6", "bf16"), default="bf16")
    ap.add_argument("--lm-head-code", choices=("fq6", "bf16"), default="bf16")
    ap.add_argument("--ple", choices=("bf16", "fp8"), default="fp8")
    ap.add_argument("--keep", type=int, default=512, choices=(64, 128, 256, 512, 1024))
    ap.add_argument("--sigma-reg", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=787)
    ap.add_argument("--batch-experts", type=int, default=16)
    ap.add_argument("--swiglu-balance", action="store_true", default=True)
    ap.add_argument("--no-swiglu-balance", dest="swiglu_balance", action="store_false")
    ap.add_argument("--adaptive-eb", action="store_true", default=False)
    ap.add_argument("--no-adaptive-eb", dest="adaptive_eb", action="store_false")
    ap.add_argument("--moe-shrink-tau", type=float, default=256.0)
    ap.add_argument("--max-layers", type=int, default=None, help="Limit layers for quick smoke tests.")
    ap.add_argument("--resume", action="store_true", help="Cache/resume per-layer encoded records.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-shard-mib", type=int, default=4096)
    args = ap.parse_args(argv)

    cfg = json.loads((args.bf16_dir / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg["num_hidden_layers"])
    num_experts = int(text_cfg["num_experts"])
    hidden = int(text_cfg["hidden_size"])
    inter = int(text_cfg["moe_intermediate_size"])
    run_layers = min(num_layers, int(args.max_layers)) if args.max_layers is not None else num_layers
    bf_wm = json.loads((args.bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]

    if args.mode == "uniform":
        ucode = v2_code_name(args.uniform_code)
        code_plan = {
            (li, e, p): ucode
            for li in range(run_layers)
            for e in range(num_experts)
            for p in ("gu", "down")
        }
    else:
        ladder = [v2_code_name(c.strip()) for c in args.expert_codes.split(",") if c.strip()]
        scores = _score_layer_experts(
            args.bf16_dir, bf_wm, args.hessian_dir, num_layers, run_layers, num_experts, inter, hidden
        )
        code_plan = allocate_expert_codes(scores, ladder, args.target_bpw)

    code_hist: Dict[str, int] = {}
    tot_bits, tot_p = 0.0, 0
    for (li, e, p), c in code_plan.items():
        code_hist[c] = code_hist.get(c, 0) + 1
        np_unit = (2 * inter * hidden) if p == "gu" else (hidden * inter)
        tot_bits += float(np_unit) * float(V2_CODES[c]["bits"])
        tot_p += np_unit
    eff_bpw = tot_bits / max(tot_p, 1)
    print(
        f"[plan] layers=0..{run_layers - 1}/{num_layers} mode={args.mode} "
        f"effective_expert_bpw={eff_bpw:.3f} dist={dict(sorted(code_hist.items()))}",
        flush=True,
    )

    cache_dir = (args.out_dir.parent / f".{args.out_dir.name}.fitq2_cache") if args.resume else None
    writer = Fitq2ContainerWriter()
    layer_stats: Dict[str, Any] = {}
    t_all = time.monotonic()

    with Fitq2MetalQuantizer() as quantizer:
        for li in range(run_layers):
            recs, metas, st = quantize_qwen4_layer_experts(
                quantizer, args.bf16_dir, bf_wm, args.hessian_dir, li, code_plan,
                seed=args.seed, sigma_reg=args.sigma_reg, keep=args.keep,
                batch_experts=args.batch_experts, swiglu_balance=args.swiglu_balance,
                adaptive_eb=args.adaptive_eb, moe_shrink_tau=args.moe_shrink_tau,
                cache_dir=cache_dir,
            )
            for name in sorted(recs):
                m = metas[name]
                writer.add_linear(
                    name, recs[name], layer=m["layer"], role=m["role"],
                    sign_in_name=m["sign_in_name"], group=m["group"],
                )
            layer_stats[f"L{li:02d}"] = st

        other_keys = [
            k
            for k in sorted(bf_wm)
            if not (k.startswith("model.language_model.layers.") and ".mlp.experts." in k)
            and "ngram_embedding.shard_" not in k
        ]
        by_shard: Dict[str, List[str]] = {}
        for k in other_keys:
            li = _extract_layer_index(k)
            if li >= run_layers:
                continue
            by_shard.setdefault(bf_wm[k], []).append(k)

        dense_h_cache: Dict[int, Dict[str, np.ndarray]] = {}
        head_h = (
            load_h_bin_path(args.hessian_dir / "lm_head.h.bin", hidden)
            if args.hessian_dir is not None
            else None
        )
        for sh, keys in sorted(by_shard.items()):
            with safe_open(args.bf16_dir / sh, framework="pt") as f:
                for k in keys:
                    t = f.get_tensor(k)
                    li = _extract_layer_index(k)
                    if k == "lm_head.weight":
                        si_name = sign_in_record_name(-1, "head", int(t.shape[1]))
                        _quantize_or_exact(
                            quantizer, writer, k, t, head_h, args.lm_head_code,
                            layer=-1, role="head", sign_in_name=si_name, group="core",
                            seed=args.seed, sigma_reg=args.sigma_reg, keep=args.keep,
                        )
                    elif _is_dense_quant_candidate(k):
                        if li not in dense_h_cache:
                            dense_h_cache[li] = load_dense_hessians(args.hessian_dir, li)
                        pfx = f"model.language_model.layers.{li}."
                        rel = k[len(pfx) : -len(".weight")] if k.startswith(pfx) and k.endswith(".weight") else ""
                        h_dense = dense_h_cache[li].get(rel)
                        si_name = sign_in_record_name(li, "core", int(t.shape[1]))
                        _quantize_or_exact(
                            quantizer, writer, k, t, h_dense, args.dense_code,
                            layer=li, role="core", sign_in_name=si_name, group="core",
                            seed=args.seed, sigma_reg=args.sigma_reg, keep=args.keep,
                        )
                    else:
                        grp = "vision" if k.startswith("model.visual.") else "native"
                        writer.add_exact(k, t, layer=li, role=grp, group=grp)

        if args.max_layers is None:
            if args.ple == "fp8":
                quantize_ple_fp8_records(args.bf16_dir, bf_wm, writer)
            else:
                ng_keys = sorted(k for k in bf_wm if "ngram_embedding.shard_" in k)
                by_sh: Dict[str, List[str]] = {}
                for k in ng_keys:
                    by_sh.setdefault(bf_wm[k], []).append(k)
                for sh, keys in sorted(by_sh.items()):
                    with safe_open(args.bf16_dir / sh, framework="pt") as f:
                        for k in keys:
                            writer.add_exact(k, f.get_tensor(k), layer=1, role="ple", group="ple")

    partial_meta = (
        {"layers": list(range(run_layers)), "ends": True}
        if run_layers < num_layers
        else None
    )
    summary = writer.write(
        args.out_dir,
        names=QWEN4_NAMES,
        config=cfg,
        model_type=str(cfg.get("model_type", "qwen4_moe")),
        partial=partial_meta,
        max_shard_bytes=int(args.max_shard_mib) * 1024 * 1024,
        overwrite=args.overwrite,
        support_files_dir=args.bf16_dir,
    )
    (args.out_dir / "conversion_stats.json").write_text(
        json.dumps(
            {
                "effective_expert_bpw": round(eff_bpw, 4),
                "code_histogram": code_hist,
                "weights_sha256": summary["weights_sha256"],
                "records": summary["records"],
                "shards": len(summary["shards"]),
                "elapsed_sec": round(time.monotonic() - t_all, 2),
                "layers": layer_stats,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        f"[DONE] FITQ 2.0 checkpoint at {args.out_dir}: {summary['records']} records, "
        f"{len(summary['shards'])} shard(s), weights_sha256={summary['weights_sha256'][:16]}... "
        f"in {(time.monotonic() - t_all) / 60.0:.2f} min",
        flush=True,
    )
    return 0


__all__ = [
    "QWEN4_NAMES",
    "adaptive_eb_shrink_hessians",
    "allocate_expert_codes",
    "compute_swiglu_scales",
    "load_dense_hessians",
    "load_down_hessians",
    "load_gate_up_hessian",
    "load_h_bin_path",
    "main",
    "quantize_ple_fp8_records",
    "quantize_qwen4_layer_experts",
    "shrink_moe_down_hessians",
]


if __name__ == "__main__":
    sys.exit(main())
