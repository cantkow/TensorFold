#!/usr/bin/env python3
"""Exact multi-domain BF16-vs-EXL3 logit KL, PPL, and Top-1/Top-5 evaluator for Qwen3.8-27B via MLX."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from mlx_lm.models.qwen3_5 import Model, ModelArgs

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from tools.exl3_quant.bridge import dequantize_exl3

NORM_SHIFT_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def build_eval_fixtures(model_dir: Path, cal_dir: Path, cache_dir: Path, seq_len: int = 2048) -> Dict[str, Path]:
    """Tokenize held-out tail slices (last seq_len tokens) of wiki, code, technical, multilingual."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok = None
    out: Dict[str, Path] = {}
    for name, fname in (
        ("wiki", "wiki.utf8"),
        ("code", "code.utf8"),
        ("technical", "technical.utf8"),
        ("multilingual", "multilingual.utf8"),
    ):
        npy = cache_dir / f"qwen35_eval_{name}_{seq_len}.npy"
        if not npy.is_file():
            if tok is None:
                tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
            text = (cal_dir / fname).read_text(encoding="utf-8")
            tail_txt = text[-max(seq_len * 16, 40000) :]
            ids = tok.encode(tail_txt, add_special_tokens=False)[-seq_len:]
            np.save(npy, np.asarray(ids, dtype="<u4"))
        out[name] = npy
    return out


def torch_to_mx_bf16(t: torch.Tensor) -> mx.array:
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.uint16).contiguous().numpy()).view(mx.bfloat16)
    return mx.array(t.float().numpy(), dtype=mx.bfloat16)


def load_qwen35_mlx(model_dir: Path) -> Model:
    """Load a Qwen3.8-27B BF16 or stock EXL3 checkpoint into an MLX qwen3_5.Model."""
    t0 = time.monotonic()
    cfg = json.loads((model_dir / "config.json").read_text())
    args = ModelArgs.from_dict(cfg)
    model = Model(args)
    wm: Dict[str, str] = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: Dict[str, List[str]] = {}
    for k, sh in wm.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        by_shard.setdefault(sh, []).append(k)

    # Identify EXL3 prefixes (trellis + suh + svh + optional marker)
    trellis_bases = {k[: -len(".trellis")] for k in wm if k.endswith(".trellis") and not k.startswith("mtp.")}
    raw_tensors: Dict[str, torch.Tensor] = {}
    for sh, keys in sorted(by_shard.items()):
        with safe_open(model_dir / sh, framework="pt") as f:
            for k in keys:
                raw_tensors[k] = f.get_tensor(k)

    mx_weights: List[tuple[str, mx.array]] = []
    # Map HF names ("model.language_model.*") to MLX Model names ("language_model.model.*")
    def to_mlx_key(hf_key: str) -> str:
        if hf_key == "lm_head.weight":
            return "language_model.lm_head.weight"
        if hf_key.startswith("model.language_model."):
            return "language_model.model." + hf_key[len("model.language_model.") :]
        return hf_key

    def _deq_one(base: str) -> tuple[str, mx.array]:
        tr = raw_tensors[f"{base}.trellis"].numpy()
        su = raw_tensors[f"{base}.suh"].numpy()
        sv = raw_tensors[f"{base}.svh"].numpy()
        cb = "mcg" if f"{base}.mcg" in raw_tensors else ("mul1" if f"{base}.mul1" in raw_tensors else "inst3")
        w_q = dequantize_exl3(
            tr.tobytes(), su.tobytes(), sv.tobytes(),
            k_pad=tr.shape[0] * 16, n_pad=tr.shape[1] * 16, bits=tr.shape[2] / 16.0,
            codebook=cb, transpose_nk=True,
        )
        return to_mlx_key(f"{base}.weight"), mx.array(w_q, dtype=mx.bfloat16)

    with ThreadPoolExecutor(max_workers=8) as pool:
        mx_weights.extend(pool.map(_deq_one, sorted(trellis_bases)))

    for k, t in raw_tensors.items():
        if any(k.endswith(s) for s in (".trellis", ".suh", ".svh", ".mul1", ".mcg")):
            continue
        arr = torch_to_mx_bf16(t)
        if k.endswith("conv1d.weight") and arr.shape[-1] != 1:
            arr = arr.moveaxis(2, 1)
        elif any(k.endswith(s) for s in NORM_SHIFT_SUFFIXES) and arr.ndim == 1:
            arr = arr + 1.0
        mx_weights.append((to_mlx_key(k), arr))

    del raw_tensors
    model.load_weights(mx_weights, strict=False)
    model.eval()
    mx.eval(model.parameters())
    print(f"[load] {model_dir.name} ({len(trellis_bases)} EXL3 tensors) in {time.monotonic()-t0:.1f}s", flush=True)
    return model


def eval_logits_mlx(model: Model, ids: np.ndarray, out_bin: Path) -> torch.Tensor:
    t0 = time.monotonic()
    x = mx.array(ids[None, :].astype(np.int32))
    logits = model.language_model(x)[0]  # [seq_len, vocab] bf16
    mx.eval(logits)
    u16 = np.asarray(logits.view(mx.uint16))
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    u16.tofile(out_bin)
    print(f"  [fwd] {out_bin.name}: {len(ids)} toks in {time.monotonic()-t0:.1f}s", flush=True)
    return torch.from_numpy(u16.copy()).view(torch.bfloat16)


def load_cached_logits(path: Path, n_tok: int, vocab: int) -> torch.Tensor:
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16).reshape(n_tok, vocab).copy()).view(torch.bfloat16)


def score_logits(ref: torch.Tensor, cand: torch.Tensor, ids: np.ndarray) -> Dict[str, float]:
    n = ref.shape[0]
    targets = torch.tensor(ids[1:].astype(np.int64), dtype=torch.long)
    kl_vals = np.empty(n, dtype=np.float64)
    nll_r = np.empty(n - 1, dtype=np.float64)
    nll_c = np.empty(n - 1, dtype=np.float64)
    t1 = np.empty(n, dtype=np.bool_)
    t5 = np.empty(n, dtype=np.bool_)
    for i0 in range(0, n, 128):
        i1 = min(n, i0 + 128)
        r, c = ref[i0:i1].float(), cand[i0:i1].float()
        lp, lq = torch.log_softmax(r, dim=-1), torch.log_softmax(c, dim=-1)
        kl_vals[i0:i1] = (lp.exp() * (lp - lq)).sum(dim=-1).double().numpy()
        rt1 = r.argmax(dim=-1)
        t1[i0:i1] = (rt1 == c.argmax(dim=-1)).numpy()
        t5[i0:i1] = (c.topk(5, dim=-1).indices == rt1.unsqueeze(-1)).any(dim=-1).numpy()
        j1 = min(n - 1, i1)
        if j1 > i0:
            idx = torch.arange(j1 - i0)
            tgt = targets[i0:j1]
            nll_r[i0:j1] = (-lp[: j1 - i0][idx, tgt]).double().numpy()
            nll_c[i0:j1] = (-lq[: j1 - i0][idx, tgt]).double().numpy()
    pr, pc = math.exp(float(nll_r.mean())), math.exp(float(nll_c.mean()))
    return {
        "kl": float(kl_vals.mean()), "ppl_ref": pr, "ppl": pc,
        "delta_ppl_pct": (pc - pr) / pr * 100.0,
        "top1_pct": float(t1.mean() * 100.0), "top5_pct": float(t5.mean() * 100.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bf16-dir", type=Path, default=Path.home() / "models/Qwen3.8-27B")
    ap.add_argument("--cal-dir", type=Path, default=Path.home() / "exl3-work/standard_cal_data")
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / "exl3-work/qwen35_eval_cache")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--model", action="append", required=True, help="LABEL=PATH (repeatable)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    vocab = int(json.loads((args.bf16_dir / "config.json").read_text())["text_config"]["vocab_size"])
    fixtures = build_eval_fixtures(args.bf16_dir, args.cal_dir, args.cache_dir, args.seq_len)
    toks = {dom: np.load(npy) for dom, npy in fixtures.items()}

    ref_bins = {dom: args.cache_dir / f"ref_bf16__{dom}_{args.seq_len}.bin" for dom in fixtures}
    if any(not p.is_file() for p in ref_bins.values()):
        bf_model = load_qwen35_mlx(args.bf16_dir)
        for dom, p in ref_bins.items():
            if not p.is_file():
                eval_logits_mlx(bf_model, toks[dom], p)
        del bf_model
        mx.clear_cache()
        gc.collect()
    refs = {dom: load_cached_logits(p, len(toks[dom]), vocab) for dom, p in ref_bins.items()}

    rows: List[Dict[str, object]] = []
    for spec in args.model:
        label, path_str = spec.split("=", 1)
        mdir = Path(path_str)
        cand_bins = {dom: args.cache_dir / f"{label}__{dom}_{args.seq_len}.bin" for dom in fixtures}
        if args.force or any(not p.is_file() for p in cand_bins.values()):
            cm = load_qwen35_mlx(mdir)
            for dom, p in cand_bins.items():
                if args.force or not p.is_file():
                    eval_logits_mlx(cm, toks[dom], p)
            del cm
            mx.clear_cache()
            gc.collect()
        doms = {dom: score_logits(refs[dom], load_cached_logits(p, len(toks[dom]), vocab), toks[dom]) for dom, p in cand_bins.items()}
        avg = {
            "kl": float(np.mean([v["kl"] for v in doms.values()])),
            "top1_pct": float(np.mean([v["top1_pct"] for v in doms.values()])),
            "top5_pct": float(np.mean([v["top5_pct"] for v in doms.values()])),
            "delta_ppl_pct": float(np.mean([v["delta_ppl_pct"] for v in doms.values()])),
        }
        rows.append({"label": label, "model_dir": str(mdir), "avg": avg, "domains": doms})

    print(f"\n=== QWEN3.8-27B HELD-OUT 4-DOMAIN EVAL ({args.seq_len} tok/domain vs BF16) ===")
    print(f"{'Variant':<26} {'AvgKL':>8} {'Top1':>7} {'dPPL%':>7} | {'wiki':>8} {'code':>8} {'tech':>8} {'multi':>8}")
    for r in rows:
        a, d = r["avg"], r["domains"]
        print(
            f"{r['label']:<26} {a['kl']:8.5f} {a['top1_pct']:6.2f}% {a['delta_ppl_pct']:+6.2f}% | "
            f"{d['wiki']['kl']:8.5f} {d['code']['kl']:8.5f} {d['technical']['kl']:8.5f} {d['multilingual']['kl']:8.5f}"
        )
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
