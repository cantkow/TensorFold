"""Python ctypes bridge to libtf_fitq2_quant.dylib with MPS FWHT, block LDLQ, and FP64 scale refit."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .ldlq import (
    _check_dead_outputs,
    _compute_metrics,
    _floor_row_scale_f32,
    _prepare_batch_common,
    _prepare_ldlq_factor,
    _refit_row_scales_plain8,
    _refit_row_scales_trellis,
    _resolve_signs,
    _rms_row_scale,
    _to_f32_2d,
    _to_h_f64,
    quantize_plain8_impl,
    quantize_trellis_with_factor_impl,
)
from .spec import (
    ALL_V2_CODES,
    CODE_TO_ID,
    DEAD_OUTPUT_ABSMAX,
    FP32_NORMAL_MIN,
    ID_TO_CODE,
    PACKED_V2_CODES,
    REFIT_CLAMP,
    ROTATION,
    SCALE_FLOOR,
    V1_FORBIDDEN_CODES,
    V2_CODES,
    WIDTH_TO_V2_CODE,
    LinearRecord,
    _as_sign_f32,
    _rotate_hessian_f64,
    _rotate_weight_nk,
    decode_matrix_original,
    decode_matrix_rotated,
    decode_tile_u32,
    derive_sign_in,
    derive_sign_out,
    fwht_128,
    fwht_f64,
    pack_signs,
    sign_in_record_name,
    unit_hex,
    unit_value,
    unpack_signs,
    v2_code_name,
)


def _default_dylib_path() -> Path:
    env = os.environ.get("TF_FITQ2_QUANT_LIB")
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "zig-out" / "lib" / "libtf_fitq2_quant.dylib"


class Fitq2MetalQuantizer:
    """ctypes wrapper around libtf_fitq2_quant.dylib plus full FITQ 2.0 matrix quantization."""

    def __init__(self, lib_path: Optional[Union[str, Path]] = None, *, use_mps: bool = False) -> None:
        path = Path(lib_path) if lib_path is not None else _default_dylib_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"libtf_fitq2_quant.dylib not found at {path}; build it via zig build fitq2-quant-lib"
            )
        self.lib_path = path
        self.use_mps = bool(use_mps)
        lib = ctypes.CDLL(str(path))

        lib.tf_fitq2_quant_create.argtypes = []
        lib.tf_fitq2_quant_create.restype = ctypes.c_void_p

        lib.tf_fitq2_quant_destroy.argtypes = [ctypes.c_void_p]
        lib.tf_fitq2_quant_destroy.restype = None

        lib.tf_fitq2_quant_code_words.argtypes = [ctypes.c_uint32]
        lib.tf_fitq2_quant_code_words.restype = ctypes.c_uint32

        lib.tf_fitq2_quant_encode_tiles.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.tf_fitq2_quant_encode_tiles.restype = ctypes.c_int

        lib.tf_fitq2_quant_decode_tiles.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.tf_fitq2_quant_decode_tiles.restype = ctypes.c_int

        lib.tf_fitq2_quant_last_error.argtypes = [ctypes.c_void_p]
        lib.tf_fitq2_quant_last_error.restype = ctypes.c_char_p

        self._lib = lib
        self._ctx = lib.tf_fitq2_quant_create()
        if not self._ctx:
            err = lib.tf_fitq2_quant_last_error(None)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            raise RuntimeError(f"tf_fitq2_quant_create failed: {msg}")

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.tf_fitq2_quant_destroy(self._ctx)
            self._ctx = None

    def __enter__(self) -> "Fitq2MetalQuantizer":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _last_error(self) -> str:
        raw = self._lib.tf_fitq2_quant_last_error(self._ctx)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def encode_tiles(
        self,
        x_f32: np.ndarray,
        code: Any,
        *,
        keep: int = 512,
        return_q: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Encode [B, 256] normalized FP32 tiles on Metal GPU into uint32 [B, W] + FP32 [B, 256]."""
        if not self._ctx:
            raise RuntimeError("Fitq2MetalQuantizer is closed")
        cname = v2_code_name(code)
        if cname == "plain8":
            raise ValueError("encode_tiles is for packed trellis codes 0..14, not plain8")
        cid = CODE_TO_ID[cname]
        w_tile = V2_CODES[cname]["words"]

        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        if x.ndim == 3 and x.shape[1:] == (16, 16):
            x = x.reshape(-1, 256)
        if x.ndim != 2 or x.shape[1] != 256:
            raise ValueError(f"expected x_f32 shape [B, 256], got {x.shape}")
        n_tiles = int(x.shape[0])
        streams = np.empty((n_tiles, w_tile), dtype=np.uint32)
        q_out = np.empty((n_tiles, 256), dtype=np.float32) if return_q else None

        x_ptr = x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        s_ptr = streams.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        q_ptr = q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if q_out is not None else ctypes.POINTER(ctypes.c_float)()

        rc = self._lib.tf_fitq2_quant_encode_tiles(
            self._ctx, x_ptr, n_tiles, cid, int(keep), s_ptr, q_ptr
        )
        if rc != 0:
            raise RuntimeError(f"tf_fitq2_quant_encode_tiles({cname}, rc={rc}): {self._last_error()}")
        return streams, q_out

    def decode_tiles(self, streams_u32: np.ndarray, code: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Decode uint32 [B, W] tiles via C-ABI reference decoder into (q_u8 [B, 256], w_norm [B, 256])."""
        cname = v2_code_name(code)
        if cname == "plain8":
            raise ValueError("decode_tiles is for packed trellis codes 0..14, not plain8")
        cid = CODE_TO_ID[cname]
        w_tile = V2_CODES[cname]["words"]
        s = np.ascontiguousarray(streams_u32, dtype=np.uint32)
        if s.ndim != 2 or s.shape[1] != w_tile:
            raise ValueError(f"expected streams shape [B, {w_tile}], got {s.shape}")
        n_tiles = int(s.shape[0])
        q_u8 = np.empty((n_tiles, 256), dtype=np.uint8)
        w_norm = np.empty((n_tiles, 256), dtype=np.float32)
        rc = self._lib.tf_fitq2_quant_decode_tiles(
            self._ctx,
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n_tiles,
            cid,
            q_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"tf_fitq2_quant_decode_tiles({cname}, rc={rc}): {self._last_error()}")
        return q_u8, w_norm

    def quantize_plain8(
        self,
        w_nk: Any,
        H: Any = None,
        *,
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
        return quantize_plain8_impl(
            w_nk, H, use_mps=self.use_mps, sign_in=sign_in, sign_in_key=sign_in_key,
            out_signs=out_signs, out_signs_key=out_signs_key, seed=seed, sigma_reg=sigma_reg,
            refit=refit, rot_in=rot_in, rot_out=rot_out, effort=effort,
            allow_inexact_dead_outputs=allow_inexact_dead_outputs,
        )

    def quantize_matrix(
        self,
        w_nk: Any,
        H: Any = None,
        code: Any = "fq4",
        *,
        sign_in: Any = None,
        sign_in_key: Optional[str] = None,
        out_signs: Any = None,
        out_signs_key: Optional[str] = None,
        seed: int = 787,
        sigma_reg: float = 0.025,
        keep: int = 512,
        refit: bool = True,
        rot_in: int = ROTATION,
        rot_out: int = ROTATION,
        effort: str = "default",
        allow_inexact_dead_outputs: bool = False,
    ) -> Tuple[LinearRecord, Dict[str, Any]]:
        """Quantize one [N, K] matrix into a FITQ 2.0 LinearRecord and metrics dict."""
        cname = v2_code_name(code)
        if cname == "plain8":
            return self.quantize_plain8(
                w_nk, H, sign_in=sign_in, sign_in_key=sign_in_key, out_signs=out_signs,
                out_signs_key=out_signs_key, seed=seed, sigma_reg=sigma_reg, refit=refit,
                rot_in=rot_in, rot_out=rot_out, effort=effort,
                allow_inexact_dead_outputs=allow_inexact_dead_outputs,
            )

        w_arr = _to_f32_2d(w_nk)
        n, k = int(w_arr.shape[0]), int(w_arr.shape[1])
        if n <= 0 or k <= 0 or n % max(16, rot_out) != 0 or k % max(16, rot_in) != 0:
            raise ValueError(f"{cname} shape {(n, k)} must be aligned to rot=({rot_in}, {rot_out}) and 16")

        dead_outputs, _ = _check_dead_outputs(w_arr, cname, rot_out, allow_inexact_dead_outputs)
        s_in, s_out = _resolve_signs(
            n, k, rot_in, rot_out, sign_in, sign_in_key, out_signs, out_signs_key, seed
        )
        w_rot = _rotate_weight_nk(w_arr, s_in, s_out, rot_in, rot_out, use_mps=self.use_mps)
        h_np = _to_h_f64(H)
        h_rot = None if h_np is None else _rotate_hessian_f64(h_np, s_in, rot_in)
        l_fb, g_f64, _ = _prepare_ldlq_factor(h_rot, k, sigma_reg, block_size=16)

        rec, met = quantize_trellis_with_factor_impl(
            self.encode_tiles, w_rot, l_fb, g_f64, cname, use_mps=self.use_mps,
            s_in=s_in, s_out=s_out, keep=keep, refit=refit, effort=effort,
            dead_outputs=dead_outputs,
        )
        return rec, met

    def quantize_batch_same_H(
        self,
        ws_nk: Sequence[Any],
        H: Any,
        codes_or_code: Union[Any, Sequence[Any]],
        *,
        sign_in: Any = None,
        sign_in_key: Optional[str] = None,
        out_signs_list: Optional[Sequence[Any]] = None,
        out_signs_keys: Optional[Sequence[Optional[str]]] = None,
        seed: int = 787,
        sigma_reg: float = 0.025,
        keep: int = 512,
        refit: bool = True,
        rot_in: int = ROTATION,
        rot_out: int = ROTATION,
        effort: str = "default",
        allow_inexact_dead_outputs: bool = False,
        compute_h_metric: bool = True,
        return_w_q: bool = False,
    ) -> List[Tuple[LinearRecord, Dict[str, Any]]]:
        """Batch-quantize multiple [N_i, K] matrices sharing one Hessian and input sign stream."""
        m = len(ws_nk)
        if m == 0:
            return []
        ws_np, codes, k_common, _, s_in, s_in_packed, by_code = _prepare_batch_common(
            ws_nk, codes_or_code, require_same_n=False, rot_in=rot_in,
            sign_in=sign_in, sign_in_key=sign_in_key, seed=seed, v2_code_name_fn=v2_code_name,
        )

        h_np = _to_h_f64(H)
        h_rot = None if h_np is None else _rotate_hessian_f64(h_np, s_in, rot_in)
        has_trellis = any(c != "plain8" for c in codes)
        l_fb_16, g_f64, _ = (
            _prepare_ldlq_factor(h_rot, k_common, sigma_reg, block_size=16)
            if has_trellis
            else (None, np.eye(k_common, dtype=np.float64), 0.0)
        )

        results: List[Optional[Tuple[LinearRecord, Dict[str, Any]]]] = [None] * m

        for cname, idxs in by_code.items():
            if cname == "plain8":
                for i in idxs:
                    os_arg = out_signs_list[i] if out_signs_list is not None else None
                    os_key = out_signs_keys[i] if out_signs_keys is not None else f"batch.{i}.out.n{ws_np[i].shape[0]}"
                    results[i] = self.quantize_plain8(
                        ws_np[i], H, sign_in=s_in, out_signs=os_arg, out_signs_key=os_key,
                        seed=seed, sigma_reg=sigma_reg, refit=refit, rot_in=rot_in,
                        rot_out=rot_out, effort=effort,
                        allow_inexact_dead_outputs=allow_inexact_dead_outputs,
                    )
                continue

            w_rots: List[np.ndarray] = []
            s_outs: List[Optional[np.ndarray]] = []
            dead_list: List[Tuple[int, ...]] = []
            ns: List[int] = []
            for i in idxs:
                n_i = int(ws_np[i].shape[0])
                dead_i, _ = _check_dead_outputs(ws_np[i], cname, rot_out, allow_inexact_dead_outputs)
                dead_list.append(dead_i)
                os_arg = out_signs_list[i] if out_signs_list is not None else None
                os_key = out_signs_keys[i] if out_signs_keys is not None else f"batch.{i}.out.n{n_i}"
                _, s_out_i = _resolve_signs(n_i, k_common, 1, rot_out, None, None, os_arg, os_key, seed)
                s_outs.append(s_out_i)
                w_rots.append(_rotate_weight_nk(ws_np[i], s_in, s_out_i, rot_in, rot_out, use_mps=self.use_mps))
                ns.append(n_i)

            w_cat = np.ascontiguousarray(np.concatenate(w_rots, axis=0), dtype=np.float32)
            rec_cat, _, q_rot_cat = quantize_trellis_with_factor_impl(
                self.encode_tiles, w_cat, l_fb_16, g_f64, cname, use_mps=self.use_mps,
                s_in=s_in, s_out=None, keep=keep, refit=refit, effort=effort,
                dead_outputs=(), compute_metrics=False, return_q_rot=True,
            )
            assert rec_cat.streams is not None

            row_off = 0
            for local_idx, orig_i in enumerate(idxs):
                n_i = ns[local_idx]
                tn0, tn1 = row_off // 16, (row_off + n_i) // 16
                rec_i = LinearRecord(
                    code=cname,
                    shape=(n_i, k_common),
                    s_row=np.ascontiguousarray(rec_cat.s_row[row_off : row_off + n_i], dtype="<f4"),
                    sign_in=s_in_packed.copy() if s_in_packed is not None else None,
                    out_signs=pack_signs(s_outs[local_idx]) if s_outs[local_idx] is not None else None,
                    streams=np.ascontiguousarray(rec_cat.streams[:, tn0:tn1, :], dtype="<u4"),
                    q=None,
                    unit=unit_value(cname),
                    effort=str(effort),
                    dead_outputs=dead_list[local_idx],
                )
                met_i = _compute_metrics(
                    w_rots[local_idx], q_rot_cat[row_off : row_off + n_i], g_f64, 0,
                    compute_h_metric=compute_h_metric,
                )
                if return_w_q:
                    wq_i = np.ascontiguousarray(q_rot_cat[row_off : row_off + n_i], dtype=np.float32)
                    if rot_in > 1 and s_in is not None:
                        wq_i = fwht_128(wq_i, rot_in, use_mps=self.use_mps) * s_in[None, :]
                    if rot_out > 1 and s_outs[local_idx] is not None:
                        wq_i = np.ascontiguousarray(
                            fwht_128(np.ascontiguousarray(wq_i.T), rot_out, use_mps=self.use_mps).T
                        ) * s_outs[local_idx][:, None]
                    met_i["weight_q"] = np.ascontiguousarray(wq_i, dtype=np.float32)
                results[orig_i] = (rec_i, met_i)
                row_off += n_i

        return [r for r in results if r is not None]

    def quantize_batch_distinct_H(
        self,
        ws_nk: Sequence[Any],
        hs_kk: Sequence[Any],
        codes_or_code: Union[Any, Sequence[Any]],
        *,
        sign_in: Any = None,
        sign_in_key: Optional[str] = None,
        out_signs_list: Optional[Sequence[Any]] = None,
        out_signs_keys: Optional[Sequence[Optional[str]]] = None,
        seed: int = 787,
        sigma_reg: float = 0.025,
        keep: int = 512,
        refit: bool = True,
        rot_in: int = ROTATION,
        rot_out: int = ROTATION,
        effort: str = "default",
        allow_inexact_dead_outputs: bool = False,
        compute_h_metric: bool = True,
        return_w_q: bool = False,
    ) -> List[Tuple[LinearRecord, Dict[str, Any]]]:
        """Batch-quantize same-shape [N, K] matrices with distinct per-matrix Hessians."""
        m = len(ws_nk)
        if m == 0:
            return []
        if len(hs_kk) != m:
            raise ValueError(f"hs_kk length {len(hs_kk)} != ws_nk length {m}")
        ws_np, _, k_common, n_common, s_in, s_in_packed, by_code = _prepare_batch_common(
            ws_nk, codes_or_code, require_same_n=True, rot_in=rot_in,
            sign_in=sign_in, sign_in_key=sign_in_key, seed=seed, v2_code_name_fn=v2_code_name,
        )
        assert n_common is not None

        results: List[Optional[Tuple[LinearRecord, Dict[str, Any]]]] = [None] * m

        tk, tn = k_common // 16, n_common // 16
        for cname, idxs in by_code.items():
            if cname == "plain8":
                for i in idxs:
                    os_arg = out_signs_list[i] if out_signs_list is not None else None
                    os_key = out_signs_keys[i] if out_signs_keys is not None else f"batch.{i}.out.n{n_common}"
                    results[i] = self.quantize_plain8(
                        ws_np[i], hs_kk[i], sign_in=s_in, out_signs=os_arg, out_signs_key=os_key,
                        seed=seed, sigma_reg=sigma_reg, refit=refit, rot_in=rot_in,
                        rot_out=rot_out, effort=effort,
                        allow_inexact_dead_outputs=allow_inexact_dead_outputs,
                    )
                continue

            b_cnt = len(idxs)
            w_tile = int(V2_CODES[cname]["words"])
            w_rots = np.empty((b_cnt, n_common, k_common), dtype=np.float32)
            s_rows = np.empty((b_cnt, n_common), dtype=np.float32)
            inv_s = np.empty((b_cnt, n_common), dtype=np.float32)
            l_fbs = np.zeros((b_cnt, k_common, k_common), dtype=np.float32)
            has_fb = np.zeros(b_cnt, dtype=np.bool_)
            g_f64s: List[np.ndarray] = []
            s_outs: List[Optional[np.ndarray]] = []
            dead_list: List[Tuple[int, ...]] = []

            for li, orig_i in enumerate(idxs):
                dead_i, _ = _check_dead_outputs(ws_np[orig_i], cname, rot_out, allow_inexact_dead_outputs)
                dead_list.append(dead_i)
                os_arg = out_signs_list[orig_i] if out_signs_list is not None else None
                os_key = out_signs_keys[orig_i] if out_signs_keys is not None else f"batch.{orig_i}.out.n{n_common}"
                _, s_out_i = _resolve_signs(n_common, k_common, 1, rot_out, None, None, os_arg, os_key, seed)
                s_outs.append(s_out_i)
                wr = _rotate_weight_nk(ws_np[orig_i], s_in, s_out_i, rot_in, rot_out, use_mps=self.use_mps)
                w_rots[li] = wr
                sr = _rms_row_scale(wr)
                s_rows[li] = sr
                inv_s[li] = np.float32(1.0) / sr
                h_np = _to_h_f64(hs_kk[orig_i])
                h_rot = None if h_np is None else _rotate_hessian_f64(h_np, s_in, rot_in)
                l_fb_i, g_f64_i, _ = _prepare_ldlq_factor(h_rot, k_common, sigma_reg, block_size=16)
                if l_fb_i is not None:
                    l_fbs[li] = l_fb_i
                    has_fb[li] = True
                g_f64s.append(g_f64_i)

            streams_all = np.empty((b_cnt, tk, tn, w_tile), dtype=np.uint32)
            q_norm_all = np.empty((b_cnt, n_common, k_common), dtype=np.float32)
            q_rot_all = np.empty((b_cnt, n_common, k_common), dtype=np.float32)
            w_work = w_rots.copy()

            any_fb = bool(np.any(has_fb))
            use_mps_bmm = (
                self.use_mps and torch is not None and torch.backends.mps.is_available()
                and any_fb and b_cnt >= 2
            )
            if use_mps_bmm:
                dev = torch.device("mps")
                l_fbs_t = torch.from_numpy(l_fbs).to(dev)
                w_work_t = torch.from_numpy(w_work).to(dev)
                w_rots_t = torch.from_numpy(w_rots).to(dev)
            else:
                l_fbs_t = w_work_t = w_rots_t = None

            for bi in range(tk - 1, -1, -1):
                c0, c1 = bi * 16, (bi + 1) * 16
                blk = w_work_t[:, :, c0:c1].cpu().numpy() if use_mps_bmm else w_work[:, :, c0:c1]
                x_tiles = np.ascontiguousarray(blk * inv_s[:, :, None], dtype=np.float32).reshape(b_cnt * tn, 256)
                st_blk, q_norm_blk = self.encode_tiles(x_tiles, cname, keep=keep, return_q=True)
                assert q_norm_blk is not None
                streams_all[:, bi, :, :] = st_blk.reshape(b_cnt, tn, w_tile)
                q_norm_3d = q_norm_blk.reshape(b_cnt, n_common, 16)
                q_norm_all[:, :, c0:c1] = q_norm_3d
                q_blk = q_norm_3d * s_rows[:, :, None]
                q_rot_all[:, :, c0:c1] = q_blk
                if any_fb and bi > 0:
                    if use_mps_bmm:
                        err_t = torch.from_numpy(q_blk).to(dev) - w_rots_t[:, :, c0:c1]
                        w_work_t[:, :, :c0].baddbmm_(err_t, l_fbs_t[:, c0:c1, :c0], beta=1.0, alpha=-1.0)
                    else:
                        for li in range(b_cnt):
                            if has_fb[li]:
                                err_i = q_blk[li] - w_rots[li, :, c0:c1]
                                w_work[li, :, :c0] -= err_i @ l_fbs[li, c0:c1, :c0]

            for li, orig_i in enumerate(idxs):
                sr_i, qr_i, accepted = s_rows[li], q_rot_all[li], 0
                if refit:
                    sr_i, accepted = _refit_row_scales_trellis(w_rots[li], qr_i, sr_i, g_f64s[li])
                    if accepted > 0:
                        qr_i = q_norm_all[li] * sr_i[:, None]
                met_i = _compute_metrics(
                    w_rots[li], qr_i, g_f64s[li], accepted, compute_h_metric=compute_h_metric
                )
                if return_w_q:
                    wq_i = np.ascontiguousarray(qr_i, dtype=np.float32)
                    if rot_in > 1 and s_in is not None:
                        wq_i = fwht_128(wq_i, rot_in, use_mps=self.use_mps) * s_in[None, :]
                    if rot_out > 1 and s_outs[li] is not None:
                        wq_i = np.ascontiguousarray(
                            fwht_128(np.ascontiguousarray(wq_i.T), rot_out, use_mps=self.use_mps).T
                        ) * s_outs[li][:, None]
                    met_i["weight_q"] = np.ascontiguousarray(wq_i, dtype=np.float32)
                rec_i = LinearRecord(
                    code=cname,
                    shape=(n_common, k_common),
                    s_row=np.ascontiguousarray(sr_i, dtype="<f4"),
                    sign_in=s_in_packed.copy() if s_in_packed is not None else None,
                    out_signs=pack_signs(s_outs[li]) if s_outs[li] is not None else None,
                    streams=np.ascontiguousarray(streams_all[li], dtype="<u4"),
                    q=None,
                    unit=unit_value(cname),
                    effort=str(effort),
                    dead_outputs=dead_list[li],
                )
                results[orig_i] = (rec_i, met_i)

        return [r for r in results if r is not None]


__all__ = [
    "ALL_V2_CODES",
    "CODE_TO_ID",
    "DEAD_OUTPUT_ABSMAX",
    "FP32_NORMAL_MIN",
    "ID_TO_CODE",
    "PACKED_V2_CODES",
    "REFIT_CLAMP",
    "ROTATION",
    "SCALE_FLOOR",
    "V1_FORBIDDEN_CODES",
    "V2_CODES",
    "WIDTH_TO_V2_CODE",
    "Fitq2MetalQuantizer",
    "LinearRecord",
    "decode_matrix_original",
    "decode_matrix_rotated",
    "decode_tile_u32",
    "derive_sign_in",
    "derive_sign_out",
    "fwht_128",
    "fwht_f64",
    "pack_signs",
    "sign_in_record_name",
    "unit_hex",
    "unit_value",
    "unpack_signs",
    "v2_code_name",
]
