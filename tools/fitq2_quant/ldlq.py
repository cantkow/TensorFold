"""FITQ 2.0 LDLQ factorization, FP64 scale refit, dead-output policy, and single-matrix encoders."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .spec import (
    DEAD_OUTPUT_ABSMAX,
    FP32_NORMAL_MIN,
    REFIT_CLAMP,
    ROTATION,
    SCALE_FLOOR,
    V2_CODES,
    LinearRecord,
    _as_sign_f32,
    _rotate_hessian_f64,
    _rotate_weight_nk,
    derive_sign_in,
    derive_sign_out,
    pack_signs,
    unit_value,
)


def _floor_row_scale_f32(s: np.ndarray) -> np.ndarray:
    s32 = np.asarray(s, dtype=np.float32)
    if not np.all(np.isfinite(s32)):
        raise ValueError("non-finite FITQ row scale")
    return np.where(s32 < np.float32(FP32_NORMAL_MIN), np.float32(SCALE_FLOOR), s32).astype(np.float32)


def _rms_row_scale(w_rot_nk: np.ndarray) -> np.ndarray:
    """FP64 RMS over K per row, rounded once to FP32 and floored to normal FP32."""
    n, k = w_rot_nk.shape
    chunk = max(1, min(n, (16 << 20) // max(1, k * 8)))
    parts: List[np.ndarray] = []
    for r0 in range(0, n, chunk):
        blk = w_rot_nk[r0 : r0 + chunk].astype(np.float64, copy=False)
        rms = np.sqrt(np.mean(blk * blk, axis=1)).astype(np.float32)
        parts.append(rms)
    return _floor_row_scale_f32(np.concatenate(parts, axis=0))


def _prepare_ldlq_factor(
    h_rot_f64: Optional[np.ndarray],
    k: int,
    sigma_reg: float,
    block_size: int,
) -> Tuple[Optional[np.ndarray], np.ndarray, float]:
    """Return (L_fb_f32, G_undamped_f64, reg_addend) for right-to-left block LDLQ."""
    if h_rot_f64 is None:
        return None, np.eye(k, dtype=np.float64), 0.0
    g = np.ascontiguousarray(0.5 * (h_rot_f64 + h_rot_f64.T), dtype=np.float64)
    diag_mean = float(np.trace(g)) / float(max(k, 1))
    if not math.isfinite(diag_mean) or diag_mean <= 1e-12:
        return None, np.eye(k, dtype=np.float64), 0.0

    reg = max(float(sigma_reg), 1e-6) * diag_mean
    chol = None
    for _ in range(16):
        h_reg = g.copy()
        h_reg[np.diag_indices(k)] += reg
        try:
            chol = np.linalg.cholesky(h_reg)
            break
        except np.linalg.LinAlgError:
            reg *= 2.0
    if chol is None:
        return None, np.eye(k, dtype=np.float64), 0.0

    if block_size == 1:
        inv_d = 1.0 / np.diag(chol)
        l_fb = chol * inv_d[None, :]
        np.fill_diagonal(l_fb, 0.0)
        return np.ascontiguousarray(l_fb, dtype=np.float32), g, reg

    # 16-wide block LDLQ: L_fb[B_b, B_a] = C[B_b, B_a] @ inv(C[B_a, B_a]) for b > a.
    l_fb = np.zeros((k, k), dtype=np.float64)
    for a0 in range(0, k, block_size):
        a1 = a0 + block_size
        if a1 >= k:
            break
        c_aa = chol[a0:a1, a0:a1]
        rhs = chol[a1:, a0:a1].T
        l_fb[a1:, a0:a1] = np.linalg.solve(c_aa.T, rhs).T
    return np.ascontiguousarray(l_fb, dtype=np.float32), g, reg


def _refit_row_scales_trellis(
    w_rot_nk: np.ndarray,
    q_base_nk: np.ndarray,
    s_row: np.ndarray,
    g_f64: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Closed-form FP64 Hessian-weighted row-scale refit for trellis codes."""
    n, k = w_rot_nk.shape
    s64 = s_row.astype(np.float64)
    a = np.empty(n, dtype=np.float64)
    g_vec = np.empty(n, dtype=np.float64)
    e_vec = np.empty(n, dtype=np.float64)

    chunk = max(16, min(n, (32 << 20) // max(1, k * 8)))
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        qc = q_base_nk[r0:r1].astype(np.float64)
        xc = w_rot_nk[r0:r1].astype(np.float64) - qc
        xg = xc @ g_f64
        qg = qc @ g_f64
        e_vec[r0:r1] = np.sum(xc * xg, axis=1)
        g_vec[r0:r1] = np.sum(qc * xg, axis=1)
        a[r0:r1] = np.sum(qc * qg, axis=1)

    live = (a > 0.0) & np.isfinite(a) & np.isfinite(g_vec)
    ratio = 1.0 + g_vec / np.where(live, a, 1.0)
    ratio = np.clip(ratio, REFIT_CLAMP[0], REFIT_CLAMP[1])
    s_cand_f32 = (s64 * ratio).astype(np.float32)
    s_cand = s_cand_f32.astype(np.float64)
    ok = live & np.isfinite(s_cand) & (s_cand >= FP32_NORMAL_MIN)
    delta = s_cand / s64 - 1.0
    change = delta * (delta * a - 2.0 * g_vec)
    accept = ok & (change < 0.0) & (e_vec + change >= 0.0)
    new_s = np.where(accept, s_cand_f32, s_row).astype(np.float32)
    return new_s, int(np.sum(accept))


def _refit_row_scales_plain8(
    w_rot_nk: np.ndarray,
    u8_nk: np.ndarray,
    s_row: np.ndarray,
    g_f64: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Closed-form FP64 Hessian-weighted row-scale refit for plain8 (FP32 2-step clamp)."""
    n, k = w_rot_nk.shape
    s32 = s_row.astype(np.float32)
    s64 = s32.astype(np.float64)
    q_int = u8_nk.astype(np.float64) - 128.0
    q_base = q_int * s64[:, None]
    qhw = np.empty(n, dtype=np.float64)
    qhq = np.empty(n, dtype=np.float64)
    e_base = np.empty(n, dtype=np.float64)

    chunk = max(16, min(n, (32 << 20) // max(1, k * 8)))
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        qc = q_int[r0:r1]
        wc = w_rot_nk[r0:r1].astype(np.float64)
        qg = qc @ g_f64
        qhw[r0:r1] = np.sum(qg * wc, axis=1)
        qhq[r0:r1] = np.sum(qg * qc, axis=1)
        diff = wc - q_base[r0:r1]
        e_base[r0:r1] = np.sum((diff @ g_f64) * diff, axis=1)

    live = (qhw > 0.0) & (qhq > 0.0) & np.isfinite(qhw) & np.isfinite(qhq)
    raw = np.where(live, qhw / np.where(live, qhq, 1.0), s64).astype(np.float32)
    denom = np.maximum(s32, np.float32(1e-30))
    ratio = np.clip((raw / denom).astype(np.float32), np.float32(REFIT_CLAMP[0]), np.float32(REFIT_CLAMP[1]))
    s_cand_f32 = (s32 * ratio).astype(np.float32)
    s_cand = s_cand_f32.astype(np.float64)
    ok = live & np.isfinite(s_cand) & (s_cand >= FP32_NORMAL_MIN)

    e_delta = (s_cand * s_cand - s64 * s64) * qhq - 2.0 * (s_cand - s64) * qhw
    accept = ok & (e_delta < 0.0) & (e_base + e_delta >= 0.0)
    new_s = np.where(accept, s_cand_f32, s32).astype(np.float32)
    return new_s, int(np.sum(accept))


def _check_dead_outputs(
    w_nk: np.ndarray,
    code_name: str,
    rot_out: int,
    allow_inexact_dead_outputs: bool,
) -> Tuple[Tuple[int, ...], List[Tuple[int, int]]]:
    n = int(w_nk.shape[0])
    row_amax = np.max(np.abs(w_nk), axis=1)
    dead = tuple(int(i) for i in np.flatnonzero(row_amax <= DEAD_OUTPUT_ABSMAX))
    if not dead:
        return (), []
    dead_set = set(dead)
    full_dead: List[Tuple[int, int]] = []
    partial_dead: List[int] = []
    for lo in range(0, n, rot_out):
        hi = lo + rot_out
        in_blk = [r for r in range(lo, hi) if r in dead_set]
        if not in_blk:
            continue
        if len(in_blk) == rot_out:
            full_dead.append((lo, hi))
        else:
            partial_dead.extend(in_blk)
    if code_name != "plain8":
        if not allow_inexact_dead_outputs:
            raise ValueError(
                f"refusing to pack {code_name} projection with {len(dead)} dead output row(s) "
                f"(first: {list(dead[:8])}): trellis tiles cannot decode exact zero rows"
            )
        return dead, []
    if partial_dead and not allow_inexact_dead_outputs:
        raise ValueError(
            f"refusing to pack plain8 projection with {len(partial_dead)} dead output row(s) "
            f"inside live {rot_out}-row rotation block(s) (first: {partial_dead[:8]})"
        )
    return dead, full_dead


def _resolve_signs(
    n: int,
    k: int,
    rot_in: int,
    rot_out: int,
    sign_in: Any,
    sign_in_key: Optional[str],
    out_signs: Any,
    out_signs_key: Optional[str],
    seed: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if rot_in > 1:
        s_in = (
            _as_sign_f32(sign_in, k)
            if sign_in is not None
            else derive_sign_in(sign_in_key or f"default.in.k{k}", k, seed=seed)
        )
    else:
        s_in = None
    if rot_out > 1:
        s_out = (
            _as_sign_f32(out_signs, n)
            if out_signs is not None
            else derive_sign_out(out_signs_key or f"default.out.n{n}", n, seed=seed)
        )
    else:
        s_out = None
    return s_in, s_out


def _compute_metrics(
    w_rot_nk: np.ndarray,
    q_rot_nk: np.ndarray,
    g_f64: np.ndarray,
    refit_accepted: int,
    *,
    compute_h_metric: bool = True,
) -> Dict[str, Any]:
    diff = q_rot_nk.astype(np.float64) - w_rot_nk.astype(np.float64)
    w64 = w_rot_nk.astype(np.float64)
    frob_num = float(np.sum(diff * diff))
    frob_den = float(np.sum(w64 * w64))
    rel_err = frob_num / max(frob_den, 1e-30)
    if compute_h_metric:
        h_num = float(np.sum((diff @ g_f64) * diff))
        h_den = float(np.sum((w64 @ g_f64) * w64))
        h_rel = h_num / max(h_den, 1e-30) if h_den > 1e-30 else rel_err
    else:
        h_rel = rel_err
    snr_db = -10.0 * math.log10(max(rel_err, 1e-30))
    return {
        "relative_error": rel_err,
        "hessian_weighted_relative_error": h_rel,
        "snr_db": snr_db,
        "refit_accepted": refit_accepted,
        "hessian_metric_status": "ok" if math.isfinite(h_rel) else "invalid",
    }


def _to_f32_2d(w_nk: Any, label: str = "weight") -> np.ndarray:
    arr = (
        w_nk.detach().cpu().to(torch.float32).numpy()
        if (torch is not None and isinstance(w_nk, torch.Tensor))
        else np.asarray(w_nk, dtype=np.float32)
    )
    if arr.ndim != 2:
        raise ValueError(f"expected 2D [N, K] {label}, got {arr.shape}")
    return arr


def _to_h_f64(H: Any) -> Optional[np.ndarray]:
    if H is None:
        return None
    if torch is not None and isinstance(H, torch.Tensor):
        return H.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(H, dtype=np.float64)


def _prepare_batch_common(
    ws_nk: Any,
    codes_or_code: Any,
    *,
    require_same_n: bool,
    rot_in: int,
    sign_in: Any,
    sign_in_key: Optional[str],
    seed: int,
    v2_code_name_fn: Callable[[Any], str],
) -> Tuple[List[np.ndarray], List[str], int, Optional[int], Optional[np.ndarray], Optional[np.ndarray], Dict[str, List[int]]]:
    m = len(ws_nk)
    if isinstance(codes_or_code, (str, int, float)):
        codes = [v2_code_name_fn(codes_or_code)] * m
    else:
        codes = [v2_code_name_fn(c) for c in codes_or_code]
        if len(codes) != m:
            raise ValueError(f"codes length {len(codes)} != ws_nk length {m}")
    ws_np: List[np.ndarray] = []
    n_common: Optional[int] = None
    k_common: Optional[int] = None
    for idx, w in enumerate(ws_nk):
        arr = _to_f32_2d(w, f"ws_nk[{idx}]")
        n_i, k_i = int(arr.shape[0]), int(arr.shape[1])
        if k_common is None:
            n_common, k_common = n_i, k_i
        elif k_i != k_common or (require_same_n and n_i != n_common):
            want = (n_common, k_common) if require_same_n else f"K={k_common}"
            raise ValueError(f"ws_nk[{idx}] shape {arr.shape} != {want}")
        ws_np.append(arr)
    assert k_common is not None
    if rot_in > 1:
        s_in = (
            _as_sign_f32(sign_in, k_common)
            if sign_in is not None
            else derive_sign_in(sign_in_key or f"default.in.k{k_common}", k_common, seed=seed)
        )
        s_in_packed = pack_signs(s_in)
    else:
        s_in = s_in_packed = None
    by_code: Dict[str, List[int]] = {}
    for i, c in enumerate(codes):
        by_code.setdefault(c, []).append(i)
    return ws_np, codes, k_common, n_common, s_in, s_in_packed, by_code


def quantize_plain8_impl(
    w_nk: Any,
    H: Any = None,
    *,
    use_mps: bool = False,
    sign_in: Any = None,
    sign_in_key: Optional[str] = None,
    out_signs: Any = None,
    out_signs_key: Optional[str] = None,
    seed: int = 787,
    sigma_reg: float = 0.025,
    refit: bool = True,
    rot_in: int = ROTATION,
    rot_out: int = ROTATION,
    effort: str = "default",
    allow_inexact_dead_outputs: bool = False,
) -> Tuple[LinearRecord, Dict[str, Any]]:
    """Quantize [N, K] matrix with FITQ 2.0 plain8 (1-col blocked lazy GPTQ + FP32 scale refit)."""
    w_arr = _to_f32_2d(w_nk)
    n, k = int(w_arr.shape[0]), int(w_arr.shape[1])
    if n <= 0 or k <= 0 or n % max(16, rot_out) != 0 or k % max(16, rot_in) != 0:
        raise ValueError(f"plain8 shape {(n, k)} must be aligned to rot=({rot_in}, {rot_out}) and 16")

    dead_outputs, full_dead = _check_dead_outputs(w_arr, "plain8", rot_out, allow_inexact_dead_outputs)
    w_clean = np.ascontiguousarray(w_arr, dtype=np.float32).copy()
    for lo, hi in full_dead:
        w_clean[lo:hi, :] = 0.0

    s_in, s_out = _resolve_signs(
        n, k, rot_in, rot_out, sign_in, sign_in_key, out_signs, out_signs_key, seed
    )
    w_rot = _rotate_weight_nk(w_clean, s_in, s_out, rot_in, rot_out, use_mps=use_mps)
    h_np = _to_h_f64(H)
    h_rot = None if h_np is None else _rotate_hessian_f64(h_np, s_in, rot_in)
    l_fb, g_f64, _ = _prepare_ldlq_factor(h_rot, k, sigma_reg, block_size=1)

    s_row = _floor_row_scale_f32(np.max(np.abs(w_rot), axis=1) / np.float32(127.0))
    inv_s = (1.0 / s_row.astype(np.float64)).astype(np.float32)

    u8_out = np.empty((n, k), dtype=np.uint8)
    q_rot = np.empty((n, k), dtype=np.float32)
    w_work = w_rot.copy()
    blk = 128

    for c1 in range(k, 0, -blk):
        c0 = max(0, c1 - blk)
        w_blk = w_work[:, c0:c1].copy()
        q_blk = np.empty_like(w_blk)
        for col in range(c1 - 1, c0 - 1, -1):
            lc = col - c0
            u_col = np.clip(np.rint(w_blk[:, lc] * inv_s) + 128.0, 1.0, 255.0).astype(np.uint8)
            u8_out[:, col] = u_col
            qv = (u_col.astype(np.float32) - np.float32(128.0)) * s_row
            q_blk[:, lc] = qv
            if l_fb is not None and lc > 0:
                err = qv - w_rot[:, col]
                w_blk[:, :lc] -= err[:, None] * l_fb[col, c0:col][None, :]
        q_rot[:, c0:c1] = q_blk
        if l_fb is not None and c0 > 0:
            err_blk = q_blk - w_rot[:, c0:c1]
            w_work[:, :c0] -= err_blk @ l_fb[c0:c1, :c0]

    accepted = 0
    if refit:
        s_row, accepted = _refit_row_scales_plain8(w_rot, u8_out, s_row, g_f64)
        q_rot = (u8_out.astype(np.float32) - np.float32(128.0)) * s_row[:, None]

    if full_dead:
        if s_out is not None:
            s_out = s_out.copy()
        for lo, hi in full_dead:
            u8_out[lo:hi, :] = 128
            s_row[lo:hi] = np.float32(SCALE_FLOOR)
            q_rot[lo:hi, :] = 0.0
            if s_out is not None:
                s_out[lo:hi] = 1.0

    metrics = _compute_metrics(w_rot, q_rot, g_f64, accepted)
    rec = LinearRecord(
        code="plain8",
        shape=(n, k),
        s_row=np.ascontiguousarray(s_row, dtype="<f4"),
        sign_in=pack_signs(s_in) if s_in is not None else None,
        out_signs=pack_signs(s_out) if s_out is not None else None,
        streams=None,
        q=np.ascontiguousarray(u8_out, dtype=np.uint8),
        unit=None,
        effort=str(effort),
        dead_outputs=dead_outputs,
    )
    return rec, metrics


def quantize_trellis_with_factor_impl(
    encode_tiles_fn: Callable[..., Tuple[np.ndarray, Optional[np.ndarray]]],
    w_rot: np.ndarray,
    l_fb: Optional[np.ndarray],
    g_f64: np.ndarray,
    cname: str,
    *,
    use_mps: bool = False,
    s_in: Optional[np.ndarray],
    s_out: Optional[np.ndarray],
    keep: int,
    refit: bool,
    effort: str,
    dead_outputs: Tuple[int, ...],
    compute_metrics: bool = True,
    return_q_rot: bool = False,
) -> Tuple[Any, ...]:
    """Run right-to-left 16-wide block LDLQ with Metal tile encoding and FP64 row-scale refit."""
    n, k = w_rot.shape
    tk, tn = k // 16, n // 16
    w_tile = V2_CODES[cname]["words"]
    s_row = _rms_row_scale(w_rot)
    inv_s = (1.0 / s_row.astype(np.float64)).astype(np.float32)

    streams = np.empty((tk, tn, w_tile), dtype=np.uint32)
    q_norm_all = np.empty((n, k), dtype=np.float32)
    q_rot = np.empty((n, k), dtype=np.float32)
    w_work = w_rot.copy()

    use_mps_ldlq = (
        use_mps
        and torch is not None
        and torch.backends.mps.is_available()
        and l_fb is not None
        and n * k >= 2 * 1024 * 1024
    )
    if use_mps_ldlq:
        dev = torch.device("mps")
        l_fb_t = torch.from_numpy(l_fb).to(dev)
        w_work_t = torch.from_numpy(w_work).to(dev)
        w_rot_t = torch.from_numpy(w_rot).to(dev)
    else:
        l_fb_t = w_work_t = w_rot_t = None

    for bi in range(tk - 1, -1, -1):
        c0, c1 = bi * 16, (bi + 1) * 16
        blk = w_work_t[:, c0:c1].cpu().numpy() if use_mps_ldlq else w_work[:, c0:c1]
        x_tiles = np.ascontiguousarray(blk * inv_s[:, None], dtype=np.float32).reshape(tn, 256)
        st_blk, q_norm_blk = encode_tiles_fn(x_tiles, cname, keep=keep, return_q=True)
        assert q_norm_blk is not None
        streams[bi, :, :] = st_blk
        q_norm_2d = q_norm_blk.reshape(n, 16)
        q_norm_all[:, c0:c1] = q_norm_2d
        q_blk = q_norm_2d * s_row[:, None]
        q_rot[:, c0:c1] = q_blk

        if l_fb is not None and bi > 0:
            if use_mps_ldlq:
                err_t = torch.from_numpy(q_blk).to(dev) - w_rot_t[:, c0:c1]
                w_work_t[:, :c0].addmm_(err_t, l_fb_t[c0:c1, :c0], beta=1.0, alpha=-1.0)
            else:
                err = q_blk - w_rot[:, c0:c1]
                w_work[:, :c0] -= err @ l_fb[c0:c1, :c0]

    accepted = 0
    if refit:
        s_row, accepted = _refit_row_scales_trellis(w_rot, q_rot, s_row, g_f64)
        if accepted > 0:
            q_rot = q_norm_all * s_row[:, None]

    metrics = _compute_metrics(w_rot, q_rot, g_f64, accepted) if compute_metrics else {}
    rec = LinearRecord(
        code=cname,
        shape=(n, k),
        s_row=np.ascontiguousarray(s_row, dtype="<f4"),
        sign_in=pack_signs(s_in) if s_in is not None else None,
        out_signs=pack_signs(s_out) if s_out is not None else None,
        streams=np.ascontiguousarray(streams, dtype="<u4"),
        q=None,
        unit=unit_value(cname),
        effort=str(effort),
        dead_outputs=dead_outputs,
    )
    if return_q_rot:
        return rec, metrics, q_rot
    return rec, metrics
