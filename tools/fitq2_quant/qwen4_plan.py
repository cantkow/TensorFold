"""Qwen4-35B-A3B Hessian I/O, Empirical Bayes shrinkage, SwiGLU balancing, and mixed-BPW allocation."""
from __future__ import annotations

import heapq
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open

from .bridge import V2_CODES, LinearRecord, v2_code_name


QWEN4_NAMES: Dict[str, str] = {
    "embedding": "model.language_model.embed_tokens.weight",
    "experts": "model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
    "head": "lm_head.weight",
    "layers": "model.language_model.layers.{layer}",
}


# ---------------------------------------------------------------------------- Hessian I/O & shrinkage
def load_gate_up_hessian(hess_dir: Optional[Path], layer: int, hidden: int) -> Tuple[Optional[np.ndarray], int]:
    """Load layer_XX_gate_up.h.bin (TFEXL3H1 format) if present; return (H_f64, n_samples)."""
    if hess_dir is None:
        return None, 0
    path = hess_dir / f"layer_{layer:02d}_gate_up.h.bin"
    if not path.is_file():
        return None, 0
    raw = path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"Truncated Hessian file {path}")
    magic, k, n_samples = struct.unpack_from("<8sIQ", raw, 0)
    if magic != b"TFEXL3H1":
        raise ValueError(f"Bad Hessian magic in {path}: {magic!r}")
    if int(k) != int(hidden):
        raise ValueError(f"Hessian dim {k} != hidden {hidden} in {path}")
    arr = np.frombuffer(raw, dtype="<f8", offset=20, count=k * k).reshape(k, k).copy()
    return arr, int(n_samples)


def load_down_hessians(
    hess_dir: Optional[Path],
    layer: int,
    num_experts: int,
    inter: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load per-expert down_proj Hessians from TFEXL3HD layer_XX_down_all.h.bin or raw layer_XX_down.bin."""
    if hess_dir is None:
        return None, None
    p_hd = hess_dir / f"layer_{layer:02d}_down_all.h.bin"
    if p_hd.is_file():
        raw = p_hd.read_bytes()
        if len(raw) >= 16 and raw[:8] == b"TFEXL3HD":
            n_exp, dim = struct.unpack_from("<II", raw, 8)
            if int(n_exp) != num_experts or int(dim) != inter:
                raise ValueError(f"TFEXL3HD shape ({n_exp}, {dim}) != ({num_experts}, {inter}) in {p_hd}")
            mat_bytes = num_experts * inter * inter * 8
            cnt_bytes = num_experts * 8
            rem = len(raw) - 16
            if rem == cnt_bytes + mat_bytes:
                counts = np.frombuffer(raw, dtype="<u8", offset=16, count=num_experts).astype(np.int64).copy()
                mats = np.frombuffer(raw, dtype="<f8", offset=16 + cnt_bytes, count=num_experts * inter * inter)
                return mats.reshape(num_experts, inter, inter).copy(), counts
            if rem == mat_bytes:
                mats = np.frombuffer(raw, dtype="<f8", offset=16, count=num_experts * inter * inter)
                return mats.reshape(num_experts, inter, inter).copy(), None
            if len(raw) == 24 + cnt_bytes + mat_bytes:
                counts = np.frombuffer(raw, dtype="<u8", offset=24, count=num_experts).astype(np.int64).copy()
                mats = np.frombuffer(raw, dtype="<f8", offset=24 + cnt_bytes, count=num_experts * inter * inter)
                return mats.reshape(num_experts, inter, inter).copy(), counts
            raise ValueError(f"Unexpected TFEXL3HD byte length {len(raw)} in {p_hd}")
        raise ValueError(f"Unrecognized header in {p_hd}: {raw[:8]!r}")

    p_raw = hess_dir / f"layer_{layer:02d}_down.bin"
    if p_raw.is_file():
        mats = np.fromfile(p_raw, dtype="<f8").reshape(num_experts, inter, inter)
        cnt_path = hess_dir / f"layer_{layer:02d}_down_counts.npy"
        if not cnt_path.is_file():
            cnt_path = hess_dir / f"layer_{layer:02d}_counts.npy"
        counts = np.load(cnt_path).astype(np.int64) if cnt_path.is_file() else None
        return mats, counts
    return None, None


def load_h_bin_path(path: Optional[Path], expected_k: int) -> Optional[np.ndarray]:
    if path is None or not path.is_file():
        return None
    raw = path.read_bytes()
    if len(raw) < 20:
        return None
    magic, k, _ = struct.unpack_from("<8sIQ", raw, 0)
    if magic != b"TFEXL3H1" or int(k) != int(expected_k):
        return None
    return np.frombuffer(raw, dtype="<f8", offset=20, count=k * k).reshape(k, k).copy()


def load_dense_hessians(hess_dir: Optional[Path], layer: int) -> Dict[str, np.ndarray]:
    if hess_dir is None or layer < 0:
        return {}
    path = hess_dir / f"layer_{layer:02d}_dense_h.npz"
    if not path.is_file():
        return {}
    data = np.load(path)
    return {k: data[k].astype(np.float64) for k in data.files}


def trace_normalize_hessian(h: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Symmetrize and scale H so trace(H)/d == 1.0 (invariant for LDLQ, avoids tiny-trace underflow)."""
    if h is None:
        return None
    h_sym = 0.5 * (h + h.T)
    d = int(h_sym.shape[0])
    tr = float(np.trace(h_sym)) / float(max(d, 1))
    if not math.isfinite(tr) or tr <= 0.0:
        return None
    return np.ascontiguousarray(h_sym / tr, dtype=np.float64)


def shrink_moe_down_hessians(
    h_all: np.ndarray,
    n_samples: Optional[Sequence[int]] = None,
    tau: float = 256.0,
    sigma_reg: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Trace-normalized per-expert diagonal shrinkage on [E, d, d] down_proj Hessians.

    Shrinks each expert's off-diagonal covariance toward its own diag(H_e) rather than
    cross-expert averages (independent SwiGLU neurons across experts have ~0 alignment).
    Leaves diagonal damping to _prepare_ldlq_factor by default (sigma_reg=0.0) to avoid
    double damping.
    """
    n_exp, d, _ = h_all.shape
    out = np.empty_like(h_all, dtype=np.float64)
    weights = np.empty(n_exp, dtype=np.float64)
    for e in range(n_exp):
        h_sym = 0.5 * (h_all[e] + h_all[e].T)
        tr_sum = float(np.trace(h_sym))
        tr = tr_sum / float(d)
        if not math.isfinite(tr) or tr <= 0.0:
            out[e] = np.eye(d, dtype=np.float64)
            weights[e] = 1.0
            continue
        h_norm = h_sym / tr
        toks = int(n_samples[e]) if n_samples is not None else 0
        if toks > 0:
            w_d = float(tau) / (float(toks) + float(tau))
        else:
            frob2 = float(np.sum(h_norm * h_norm))
            reff = float(d * d) / max(frob2, 1e-30)
            w_d = float(np.clip(24.0 / (reff + 24.0), 0.10, 0.85))
        diag_h = np.diag(np.maximum(np.diag(h_norm), 0.0))
        h_blend = (1.0 - w_d) * h_norm + w_d * diag_h
        if sigma_reg > 0.0:
            h_blend[np.diag_indices(d)] += float(sigma_reg)
        out[e] = h_blend
        weights[e] = w_d
    return out, {
        "moe_shrink_w_avg": float(weights.mean()) if n_exp > 0 else 0.0,
        "moe_shrink_w_max": float(weights.max()) if n_exp > 0 else 0.0,
    }


def adaptive_eb_shrink_hessians(
    h_all: np.ndarray,
    reff_pivot: float = 24.0,
    min_lam_mean: float = 0.08,
    max_lam_mean: float = 0.80,
    lam_eye_base: float = 0.08,
    lam_eye_scale: float = 0.18,
    n_samples: Optional[Sequence[int]] = None,
    n_pivot: float = 256.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Effective-rank adaptive Empirical Bayes shrinkage toward trace-matched layer mean."""
    n_exp, dim, _ = h_all.shape
    h_mean = h_all.mean(axis=0)
    tr_mean = max(float(np.trace(h_mean)) / float(dim), 1e-12)
    eye = np.eye(dim, dtype=np.float64)
    out = np.empty_like(h_all, dtype=np.float64)
    lams = np.empty(n_exp, dtype=np.float64)
    reffs = np.empty(n_exp, dtype=np.float64)
    for e in range(n_exp):
        h_e = 0.5 * (h_all[e] + h_all[e].T)
        tr_sum = float(np.trace(h_e))
        tr_e = max(tr_sum / float(dim), 1e-12)
        frob2 = float(np.sum(h_e * h_e))
        reff = (tr_sum * tr_sum) / max(frob2, 1e-30) if tr_sum > 1e-12 else 0.0
        reffs[e] = reff
        lam = float(reff_pivot) / (reff + float(reff_pivot))
        if n_samples is not None:
            lam_n = float(n_pivot) / (float(max(int(n_samples[e]), 0)) + float(n_pivot))
            lam = max(lam, lam_n)
        lam = float(np.clip(lam, min_lam_mean, max_lam_mean))
        lams[e] = lam
        lam_eye = float(lam_eye_base) + float(lam_eye_scale) * lam
        if tr_sum <= 1e-12:
            out[e] = h_mean + lam_eye * tr_mean * eye
        else:
            h_m_scaled = h_mean * (tr_e / tr_mean)
            out[e] = (1.0 - lam) * h_e + lam * h_m_scaled + lam_eye * tr_e * eye
    return out, {
        "lam_mean_avg": float(lams.mean()) if n_exp > 0 else 0.0,
        "reff_med": float(np.median(reffs)) if n_exp > 0 else 0.0,
    }


def compute_swiglu_scales(
    w_dn_nk: np.ndarray,
    h_dn: Optional[np.ndarray],
    alpha_h: float = -0.15,
    alpha_w: float = 0.5,
) -> np.ndarray:
    """Exact BF16-invariant SwiGLU channel scaling s_j (W_up[j] *= s_j, W_down[:, j] /= s_j)."""
    crms = np.maximum(np.sqrt(np.mean(w_dn_nk.astype(np.float64) ** 2, axis=0)), 1e-8)
    med_r = float(np.median(crms))
    if h_dn is not None:
        raw_diag = np.maximum(np.diag(h_dn).astype(np.float64), 0.0)
        pos = raw_diag[raw_diag > 0.0]
        if pos.size > 0:
            med_d = float(np.median(pos))
            diag = np.maximum(raw_diag, 1e-6 * med_d)
            s = ((crms / med_r) ** alpha_w) * ((diag / med_d) ** alpha_h)
        else:
            s = (crms / med_r) ** alpha_w
    else:
        s = (crms / med_r) ** alpha_w
    s = np.clip(s, 0.1, 10.0)
    s = s / math.exp(float(np.mean(np.log(s))))
    return s.astype(np.float64)


# ---------------------------------------------------------------------------- mixed-BPW allocator
def allocate_expert_codes(
    layer_scores: Dict[Tuple[int, int, str], Tuple[float, int]],
    allowed_codes: Sequence[str],
    target_bpw: float,
) -> Dict[Tuple[int, int, str], str]:
    """Rate-distortion greedy allocator mapping (layer, expert, part) to a FITQ 2.0 code."""
    ladder = sorted((v2_code_name(c) for c in allowed_codes), key=lambda c: float(V2_CODES[c]["bits"]))
    if not ladder:
        raise ValueError("allowed_codes cannot be empty")
    bits_list = [float(V2_CODES[c]["bits"]) for c in ladder]
    keys = sorted(layer_scores.keys())
    total_params = sum(layer_scores[k][1] for k in keys)
    if total_params <= 0:
        return {k: ladder[0] for k in keys}

    idx_map = {k: 0 for k in keys}
    used_bits = float(total_params) * bits_list[0]
    budget_bits = float(total_params) * float(target_bpw)

    if len(ladder) == 1 or used_bits >= budget_bits:
        return {k: ladder[0] for k in keys}

    heap: List[Tuple[float, Tuple[int, int, str], int]] = []
    for k in keys:
        sens, n_p = layer_scores[k]
        b0, b1 = bits_list[0], bits_list[1]
        gain = sens * ((2.0 ** (-2.0 * b0)) - (2.0 ** (-2.0 * b1)))
        cost = float(n_p) * (b1 - b0)
        heapq.heappush(heap, (-(gain / max(cost, 1e-30)), k, 1))

    while heap and used_bits < budget_bits:
        _, k, nxt = heapq.heappop(heap)
        cur = idx_map[k]
        if nxt != cur + 1:
            continue
        _, n_p = layer_scores[k]
        delta_bits = float(n_p) * (bits_list[nxt] - bits_list[cur])
        if used_bits + delta_bits > budget_bits + 1e-6 * budget_bits:
            continue
        idx_map[k] = nxt
        used_bits += delta_bits
        if nxt + 1 < len(ladder):
            sens, _ = layer_scores[k]
            b0, b1 = bits_list[nxt], bits_list[nxt + 1]
            gain = sens * ((2.0 ** (-2.0 * b0)) - (2.0 ** (-2.0 * b1)))
            cost = float(n_p) * (b1 - b0)
            heapq.heappush(heap, (-(gain / max(cost, 1e-30)), k, nxt + 1))

    return {k: ladder[idx_map[k]] for k in keys}


def _score_layer_experts(
    bf16_dir: Path,
    bf_wm: Mapping[str, str],
    hess_dir: Optional[Path],
    num_layers: int,
    max_layers: int,
    num_experts: int,
    inter: int,
    hidden: int,
) -> Dict[Tuple[int, int, str], Tuple[float, int]]:
    """Score every (layer, expert, 'gu'|'down') unit by depth, routing count, H trace, and weight norm."""
    scores: Dict[Tuple[int, int, str], Tuple[float, int]] = {}
    gu_params = 2 * inter * hidden
    dn_params = hidden * inter
    for li in range(max_layers):
        depth_w = (
            1.85
            if (li <= 2 or li >= num_layers - 3)
            else (1.35 if (li <= 5 or li >= num_layers - 6) else 1.0)
        )
        h_gu, _ = load_gate_up_hessian(hess_dir, li, hidden)
        tr_gu = max(float(np.trace(h_gu)) / float(hidden), 1e-6) if h_gu is not None else 1.0
        h_dn_all, dn_counts = load_down_hessians(hess_dir, li, num_experts, inter)

        base = f"model.language_model.layers.{li}.mlp.experts"
        gu_key = f"{base}.gate_up_proj"
        dn_key = f"{base}.down_proj"
        with safe_open(bf16_dir / bf_wm[gu_key], framework="pt") as f:
            gu_t = f.get_tensor(gu_key).float()
            gu_norms = torch.linalg.vector_norm(gu_t.reshape(num_experts, -1), dim=1).numpy()
        with safe_open(bf16_dir / bf_wm[dn_key], framework="pt") as f:
            dn_t = f.get_tensor(dn_key).float()
            dn_norms = torch.linalg.vector_norm(dn_t.reshape(num_experts, -1), dim=1).numpy()

        med_gu = max(float(np.median(gu_norms)), 1e-6)
        med_dn = max(float(np.median(dn_norms)), 1e-6)
        med_cnt = max(
            float(np.median(dn_counts[dn_counts > 0])) if (dn_counts is not None and np.any(dn_counts > 0)) else 1.0,
            1.0,
        )
        if h_dn_all is not None:
            tr_dns = np.array([max(float(np.trace(h_dn_all[e])) / float(inter), 0.0) for e in range(num_experts)])
            pos_trs = tr_dns[tr_dns > 0.0]
            med_tr_dn = float(np.median(pos_trs)) if pos_trs.size > 0 else 1.0
        else:
            tr_dns = None
            med_tr_dn = 1.0

        for e in range(num_experts):
            cnt_f = ((float(dn_counts[e]) + 1.0) / med_cnt) ** 0.25 if dn_counts is not None else 1.0
            rel_tr_dn = max(float(tr_dns[e]) / med_tr_dn, 1e-3) if tr_dns is not None else 1.0
            # Normalize traces per layer so cross-layer variance drift does not starve early layers.
            s_gu = depth_w * cnt_f * ((float(gu_norms[e]) / med_gu) ** 0.30) * 0.90
            s_dn = depth_w * cnt_f * (rel_tr_dn ** 0.20) * ((float(dn_norms[e]) / med_dn) ** 0.30) * 1.25
            scores[(li, e, "gu")] = (s_gu, gu_params)
            scores[(li, e, "down")] = (s_dn, dn_params)
    return scores


# ---------------------------------------------------------------------------- resume cache helpers
def _save_layer_cache(
    cache_path: Path,
    records: Mapping[str, LinearRecord],
    meta_records: Mapping[str, Dict[str, Any]],
) -> None:
    arrays: Dict[str, np.ndarray] = {}
    index_doc: Dict[str, Dict[str, Any]] = {}
    for idx, (name, rec) in enumerate(sorted(records.items())):
        pfx = f"r{idx}"
        arrays[f"{pfx}_s_row"] = rec.s_row
        if rec.sign_in is not None:
            arrays[f"{pfx}_sign_in"] = rec.sign_in
        if rec.out_signs is not None:
            arrays[f"{pfx}_out_signs"] = rec.out_signs
        if rec.streams is not None:
            arrays[f"{pfx}_streams"] = rec.streams
        if rec.q is not None:
            arrays[f"{pfx}_q"] = rec.q
        index_doc[name] = {
            "pfx": pfx,
            "code": rec.code,
            "shape": list(rec.shape),
            "unit": rec.unit,
            "effort": rec.effort,
            "dead_outputs": list(rec.dead_outputs),
            **meta_records[name],
        }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = cache_path.with_name(cache_path.name + ".tmp.npz")
    np.savez(tmp_npz, **arrays)
    os.replace(tmp_npz, cache_path)
    meta_path = cache_path.with_suffix(".json")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    tmp_meta.write_text(json.dumps(index_doc, sort_keys=True))
    os.replace(tmp_meta, meta_path)


def _load_layer_cache(
    cache_path: Path,
) -> Optional[Tuple[Dict[str, LinearRecord], Dict[str, Dict[str, Any]]]]:
    meta_path = cache_path.with_suffix(".json")
    if not (cache_path.is_file() and meta_path.is_file()):
        return None
    index_doc = json.loads(meta_path.read_text())
    npz = np.load(cache_path)
    recs: Dict[str, LinearRecord] = {}
    metas: Dict[str, Dict[str, Any]] = {}
    for name, info in index_doc.items():
        pfx = info["pfx"]
        recs[name] = LinearRecord(
            code=info["code"],
            shape=(int(info["shape"][0]), int(info["shape"][1])),
            s_row=npz[f"{pfx}_s_row"],
            sign_in=npz[f"{pfx}_sign_in"] if f"{pfx}_sign_in" in npz else None,
            out_signs=npz[f"{pfx}_out_signs"] if f"{pfx}_out_signs" in npz else None,
            streams=npz[f"{pfx}_streams"] if f"{pfx}_streams" in npz else None,
            q=npz[f"{pfx}_q"] if f"{pfx}_q" in npz else None,
            unit=info["unit"],
            effort=info["effort"],
            dead_outputs=tuple(int(x) for x in info["dead_outputs"]),
        )
        metas[name] = {
            "layer": int(info["layer"]),
            "role": str(info["role"]),
            "sign_in_name": info["sign_in_name"],
            "group": str(info["group"]),
        }
    return recs, metas
