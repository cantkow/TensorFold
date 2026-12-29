"""FITQ 2.0 safetensors shard I/O, alignment, hashing, manifest signing, and verification helpers."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .bridge import (
    ROTATION,
    LinearRecord,
    decode_matrix_rotated,
    fwht_f64,
    unpack_signs,
)


SNAPSHOT: str = "2.0-dev"
TILE_ORDER: str = "input_major"
MANIFEST: str = "fitq_manifest.json"
INDEX: str = "model.safetensors.index.json"
ALIGN: int = 256
SHARD_ALIGN: int = 16384
A8_BLOCK_DEFAULT: int = 128

QUANTIZATION_CONFIG: Dict[str, str] = {
    "quant_method": "fitq",
    "version": SNAPSHOT,
    "tile_order": TILE_ORDER,
    "manifest": MANIFEST,
}
SHARD_METADATA: Dict[str, str] = {
    "format": "fitq",
    "version": SNAPSHOT,
    "tile_order": TILE_ORDER,
    "manifest": MANIFEST,
}

_ALIGNED_PART_FIELDS: frozenset[str] = frozenset({"streams", "u8", "s_row", "scale"})

_NP_TO_ST_DTYPE: Dict[np.dtype, str] = {
    np.dtype("bool"): "BOOL",
    np.dtype("uint8"): "U8",
    np.dtype("int8"): "I8",
    np.dtype("<u2"): "U16",
    np.dtype("<i2"): "I16",
    np.dtype("<f2"): "F16",
    np.dtype("<u4"): "U32",
    np.dtype("<i4"): "I32",
    np.dtype("<f4"): "F32",
    np.dtype("<u8"): "U64",
    np.dtype("<i8"): "I64",
    np.dtype("<f8"): "F64",
}

_TORCH_TO_ST_DTYPE: Dict[Any, str] = {}
if torch is not None:
    _TORCH_TO_ST_DTYPE = {
        torch.bool: "BOOL",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.int16: "I16",
        torch.uint16: "U16",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.int32: "I32",
        torch.uint32: "U32",
        torch.float32: "F32",
        torch.int64: "I64",
        torch.uint64: "U64",
        torch.float64: "F64",
    }
    if hasattr(torch, "float8_e4m3fn"):
        _TORCH_TO_ST_DTYPE[torch.float8_e4m3fn] = "F8_E4M3"
    if hasattr(torch, "float8_e5m2"):
        _TORCH_TO_ST_DTYPE[torch.float8_e5m2] = "F8_E5M2"


@dataclass
class _PendingPart:
    st_name: str
    field: str
    dtype: str
    shape: List[int]
    data: bytes

    @property
    def needs_align(self) -> bool:
        return len(self.data) >= ALIGN or self.field in _ALIGNED_PART_FIELDS


@dataclass
class _PendingRecord:
    name: str
    record: Dict[str, Any]
    parts: List[_PendingPart]
    group: str
    layer: int


def _check_s_row_normal_f32(s_row: np.ndarray, n: int, *, label: str = "s_row") -> np.ndarray:
    sr = np.ascontiguousarray(s_row, dtype="<f4").reshape(-1)
    if sr.size != n:
        raise ValueError(f"{label}: expected {n} float32 row scales, got {sr.size}")
    u = sr.view("<u4")
    exp = (u >> np.uint32(23)) & np.uint32(0xFF)
    sign = (u >> np.uint32(31)) & np.uint32(1)
    if np.any(exp == 0xFF):
        raise ValueError(f"{label}: non-finite (NaN/Inf) float32 row scale")
    if np.any(exp == 0):
        raise ValueError(f"{label}: zero or subnormal float32 row scale")
    if np.any(sign != 0):
        raise ValueError(f"{label}: negative float32 row scale")
    return sr


def verify_dead_outputs(
    record: LinearRecord,
    *,
    rot_in: int = ROTATION,
    rot_out: int = ROTATION,
) -> None:
    """Verify via FP64 unrotation that every row in record.dead_outputs reconstructs to exact 0.0."""
    if not record.dead_outputs:
        return
    n, k = record.shape
    dead = sorted(set(int(r) for r in record.dead_outputs))
    if any(r < 0 or r >= n for r in dead):
        raise ValueError(f"dead_outputs indices out of range for N={n}: {dead[:8]}")

    blocks = sorted({r // rot_out for r in dead})
    s_row_np = np.asarray(record.s_row, dtype=np.float32).reshape(n)
    si_vec = unpack_signs(record.sign_in, k) if rot_in > 1 else None
    so_vec = unpack_signs(record.out_signs, n) if rot_out > 1 else None

    if record.code == "plain8":
        assert record.q is not None
        q_np = np.asarray(record.q, dtype=np.uint8)
        for blk in blocks:
            lo, hi = blk * rot_out, (blk + 1) * rot_out
            rot_blk = (q_np[lo:hi].astype(np.float32) - np.float32(128.0)) * s_row_np[lo:hi, None]
            x = rot_blk.astype(np.float64)
            if rot_in > 1:
                assert si_vec is not None
                x = fwht_f64(x, rot_in) * si_vec[None, :]
            if rot_out > 1:
                assert so_vec is not None
                x = np.ascontiguousarray(fwht_f64(np.ascontiguousarray(x.T), rot_out).T) * so_vec[lo:hi, None]
            orig_blk = x.astype(np.float32)
            bad = [r for r in dead if lo <= r < hi and not np.all(orig_blk[r - lo] == 0.0)]
            if bad:
                max_abs = float(np.max(np.abs(orig_blk[[r - lo for r in bad]])))
                raise ValueError(
                    f"dead output rows {bad[:8]} in plain8 fail exact-zero reconstruction (max abs {max_abs:.3e})"
                )
    else:
        assert record.streams is not None
        st_np = np.asarray(record.streams)
        for blk in blocks:
            lo, hi = blk * rot_out, (blk + 1) * rot_out
            t_lo, t_hi = lo // 16, hi // 16
            rot_blk = decode_matrix_rotated(st_np[:, t_lo:t_hi, :], s_row_np[lo:hi], record.code, unit=record.unit)
            x = rot_blk.astype(np.float64)
            if rot_in > 1:
                assert si_vec is not None
                x = fwht_f64(x, rot_in) * si_vec[None, :]
            if rot_out > 1:
                assert so_vec is not None
                x = np.ascontiguousarray(fwht_f64(np.ascontiguousarray(x.T), rot_out).T) * so_vec[lo:hi, None]
            orig_blk = x.astype(np.float32)
            bad = [r for r in dead if lo <= r < hi and not np.all(orig_blk[r - lo] == 0.0)]
            if bad:
                max_abs = float(np.max(np.abs(orig_blk[[r - lo for r in bad]])))
                raise ValueError(
                    f"dead output rows {bad[:8]} in {record.code} fail exact-zero reconstruction (max abs {max_abs:.3e})"
                )


def weights_sha256(tensor_sha256: Mapping[str, str], tensors: Mapping[str, Mapping[str, Any]]) -> str:
    """Normative FITQ 2.0 float-free, layout-invariant weights_sha256 (FORMAT_2_DEV.md section 1.2)."""
    logical: Dict[str, Dict[str, Any]] = {}
    for name, rec in tensors.items():
        ent: Dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and type(v) in (int, float):
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"non-finite unit for {name!r}: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    payload = json.dumps(
        {"tensor_sha256": dict(tensor_sha256), "tensors": logical},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def manifest_bytes(meta: Mapping[str, Any], tensors: Mapping[str, Mapping[str, Any]]) -> bytes:
    """Build canonical ASCII fitq_manifest.json bytes with signed meta.signature."""
    root = {
        "format": "FITQ",
        "version": 2,
        "tile_order": TILE_ORDER,
        "meta": {**dict(meta), "signature": "0" * 64},
        "tensors": dict(tensors),
    }
    text = json.dumps(
        root, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    placeholder = b'"signature":"' + b"0" * 64 + b'"'
    if text.count(placeholder) != 1:
        raise ValueError("manifest signature placeholder is not unique")
    sig = hashlib.sha256(text).hexdigest().encode("ascii")
    return text.replace(placeholder, b'"signature":"' + sig + b'"')


def config_document(source_config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return a copy of config.json with quantization_config set to the four FITQ 2.0 keys."""
    cfg = deepcopy(dict(source_config)) if source_config is not None else {}
    cfg["quantization_config"] = dict(QUANTIZATION_CONFIG)
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict) and "quantization_config" in text_cfg:
        text_cfg["quantization_config"] = dict(QUANTIZATION_CONFIG)
    return cfg


def copy_model_support_files(src_dir: Path, dst_dir: Path) -> List[str]:
    """Copy tokenizer, processor, chat template, generation config, and LICENSE files."""
    copied: List[str] = []
    candidates = (
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "chat_template.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "LICENSE",
    )
    tok_compat = src_dir / "tokenizer-compat"
    for fname in candidates:
        src = src_dir / fname
        if fname == "tokenizer.json" and (tok_compat / fname).is_file():
            src = tok_compat / fname
        elif not src.is_file() and (tok_compat / fname).is_file():
            src = tok_compat / fname
        if src.is_file():
            shutil.copy2(src, dst_dir / fname)
            copied.append(fname)
    return copied


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _exact_to_bytes_dtype_shape(data: Any) -> Tuple[bytes, str, List[int]]:
    if torch is not None and isinstance(data, torch.Tensor):
        t = data.detach().cpu().contiguous()
        st_dt = _TORCH_TO_ST_DTYPE.get(t.dtype)
        if st_dt is None:
            raise ValueError(f"unsupported exact tensor dtype {t.dtype}")
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        elif hasattr(torch, "float8_e4m3fn") and t.dtype == torch.float8_e4m3fn:
            raw = t.view(torch.uint8).numpy().tobytes()
        elif hasattr(torch, "float8_e5m2") and t.dtype == torch.float8_e5m2:
            raw = t.view(torch.uint8).numpy().tobytes()
        elif t.dtype == torch.bool:
            raw = t.to(torch.uint8).numpy().tobytes()
        else:
            np_a = t.numpy()
            if np_a.dtype.byteorder == ">":
                np_a = np_a.astype(np_a.dtype.newbyteorder("<"))
            raw = np_a.tobytes()
        return raw, st_dt, [int(d) for d in t.shape]

    arr = np.ascontiguousarray(data)
    dt = arr.dtype
    if dt.byteorder == ">":
        arr = arr.astype(dt.newbyteorder("<"))
        dt = arr.dtype
    st_dt = _NP_TO_ST_DTYPE.get(dt)
    if st_dt is None:
        raise ValueError(f"unsupported exact ndarray dtype {arr.dtype}")
    raw = arr.astype(np.uint8).tobytes() if st_dt == "BOOL" else arr.tobytes()
    return raw, st_dt, [int(d) for d in arr.shape]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.EBADF):
                raise
    finally:
        os.close(fd)


def write_aligned_shard(path: Path, recs: Sequence[_PendingRecord]) -> Tuple[int, int, str]:
    """Write one 256B/16KiB-aligned safetensors shard atomically."""
    large_parts: List[_PendingPart] = []
    small_parts: List[_PendingPart] = []
    for r in recs:
        for p in r.parts:
            if p.needs_align:
                large_parts.append(p)
            else:
                small_parts.append(p)

    header: Dict[str, Any] = {"__metadata__": dict(SHARD_METADATA)}
    chunks: List[bytes] = []
    cursor = 0
    pad_idx = 0

    for part in large_parts + small_parts:
        if part.needs_align:
            rem = cursor % ALIGN
            if rem:
                pad_n = ALIGN - rem
                pad_name = f"__fitq_pad_{pad_idx}"
                pad_idx += 1
                header[pad_name] = {
                    "dtype": "U8",
                    "shape": [pad_n],
                    "data_offsets": [cursor, cursor + pad_n],
                }
                chunks.append(b"\x00" * pad_n)
                cursor += pad_n
        start = cursor
        end = cursor + len(part.data)
        header[part.st_name] = {
            "dtype": part.dtype,
            "shape": list(part.shape),
            "data_offsets": [start, end],
        }
        chunks.append(part.data)
        cursor = end

    shard_pad = 0
    data_offset = 0
    header_bytes = b""
    for _ in range(4):
        hdr_try = dict(header)
        if shard_pad > 0:
            hdr_try["__fitq_shard_pad"] = {
                "dtype": "U8",
                "shape": [shard_pad],
                "data_offsets": [cursor, cursor + shard_pad],
            }
        raw_hdr = json.dumps(
            hdr_try, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        hlen = _align_up(8 + len(raw_hdr), ALIGN) - 8
        new_data_offset = 8 + hlen
        total_no_pad = new_data_offset + cursor
        rem = total_no_pad % SHARD_ALIGN
        new_shard_pad = (SHARD_ALIGN - rem) if rem else 0
        if new_shard_pad == shard_pad and new_data_offset == data_offset:
            header_bytes = raw_hdr + b" " * (hlen - len(raw_hdr))
            break
        shard_pad = new_shard_pad
        data_offset = new_data_offset
    else:
        raise RuntimeError("failed to converge on 256B/16KiB FITQ 2.0 shard alignment")

    if shard_pad > 0:
        chunks.append(b"\x00" * shard_pad)
    total_bytes = data_offset + cursor + shard_pad
    assert data_offset % ALIGN == 0 and total_bytes % SHARD_ALIGN == 0

    h = hashlib.sha256()
    prefix = struct.pack("<Q", len(header_bytes))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(prefix)
        h.update(prefix)
        f.write(header_bytes)
        h.update(header_bytes)
        for blk in chunks:
            f.write(blk)
            h.update(blk)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return total_bytes, data_offset, h.hexdigest()
