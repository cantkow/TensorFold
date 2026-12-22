"""FITQ 2.0 code specifications, SHA-256 sign streams, FWHT rotation, and pure-NumPy decoders."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


ROTATION: int = 128
SCALE_FLOOR: float = 2.0 ** -14
FP32_NORMAL_MIN: float = 2.0 ** -126
DEAD_OUTPUT_ABSMAX: float = 1e-30
REFIT_CLAMP: Tuple[float, float] = (0.8, 1.25)

_M32: int = 0xFFFFFFFF
_K0: Tuple[int, int, int, int] = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_K1: Tuple[int, int, int, int] = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

V1_FORBIDDEN_CODES: frozenset[str] = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})

# Canonical 16-code FITQ 2.0 specification (FORMAT_2_DEV.md section 2).
V2_CODES: Dict[str, Dict[str, Any]] = {
    "fq0p5":  {"id": 0,  "bits": 0.5,  "V": 16, "L": 32, "kS": 8,  "f_bits": 0, "fam": "v16_lin",  "cmax": 3,  "sc": 1, "delta": 0, "W_C": 4,  "words": 4,  "centre": 1.5,   "unit_bits": 0x3F40BFF2},
    "fq0p75": {"id": 1,  "bits": 0.75, "V": 16, "L": 32, "kS": 12, "f_bits": 0, "fam": "v16_tern", "cmax": 2,  "sc": 1, "delta": 0, "W_C": 6,  "words": 6,  "centre": 1.0,   "unit_bits": 0x3FA43882},
    "fq1":    {"id": 2,  "bits": 1.0,  "V": 8,  "L": 32, "kS": 8,  "f_bits": 0, "fam": "u4_v8",    "cmax": 15, "sc": 1, "delta": 0, "W_C": 8,  "words": 8,  "centre": 7.5,   "unit_bits": 0x3E56958A},
    "fq1p25": {"id": 3,  "bits": 1.25, "V": 8,  "L": 32, "kS": 10, "f_bits": 0, "fam": "q2_v8",    "cmax": 30, "sc": 1, "delta": 0, "W_C": 10, "words": 10, "centre": 15.0,  "unit_bits": 0x3E18AD25},
    "fq1p5":  {"id": 4,  "bits": 1.5,  "V": 8,  "L": 32, "kS": 12, "f_bits": 0, "fam": "q2_v8",    "cmax": 30, "sc": 1, "delta": 0, "W_C": 12, "words": 12, "centre": 15.0,  "unit_bits": 0x3E19EED5},
    "fq1p75": {"id": 5,  "bits": 1.75, "V": 4,  "L": 32, "kS": 7,  "f_bits": 0, "fam": "q2",       "cmax": 30, "sc": 1, "delta": 0, "W_C": 14, "words": 14, "centre": 15.0,  "unit_bits": 0x3E24ED9B},
    "fq2":    {"id": 6,  "bits": 2.0,  "V": 4,  "L": 32, "kS": 8,  "f_bits": 0, "fam": "q3",       "cmax": 45, "sc": 1, "delta": 0, "W_C": 16, "words": 16, "centre": 22.5,  "unit_bits": 0x3E004030},
    "fq2p5":  {"id": 7,  "bits": 2.5,  "V": 4,  "L": 32, "kS": 10, "f_bits": 0, "fam": "q3",       "cmax": 45, "sc": 1, "delta": 0, "W_C": 20, "words": 20, "centre": 22.5,  "unit_bits": 0x3E05617A},
    "fq3":    {"id": 8,  "bits": 3.0,  "V": 4,  "L": 32, "kS": 8,  "f_bits": 1, "fam": "q2",       "cmax": 30, "sc": 1, "delta": 8, "W_C": 16, "words": 24, "centre": 19.0,  "unit_bits": 0x3E18A01C},
    "fq3p5":  {"id": 9,  "bits": 3.5,  "V": 4,  "L": 24, "kS": 6,  "f_bits": 2, "fam": "q2",       "cmax": 30, "sc": 1, "delta": 4, "W_C": 12, "words": 28, "centre": 21.0,  "unit_bits": 0x3E14F4B8},
    "fq4":    {"id": 10, "bits": 4.0,  "V": 4,  "L": 32, "kS": 8,  "f_bits": 2, "fam": "q3",       "cmax": 45, "sc": 1, "delta": 4, "W_C": 16, "words": 32, "centre": 28.5,  "unit_bits": 0x3DF62ACF},
    "fq4p5":  {"id": 11, "bits": 4.5,  "V": 4,  "L": 32, "kS": 10, "f_bits": 2, "fam": "q3",       "cmax": 45, "sc": 1, "delta": 4, "W_C": 20, "words": 36, "centre": 28.5,  "unit_bits": 0x3DFCE181},
    "fq5":    {"id": 12, "bits": 5.0,  "V": 4,  "L": 32, "kS": 8,  "f_bits": 3, "fam": "q3",       "cmax": 45, "sc": 4, "delta": 7, "W_C": 16, "words": 40, "centre": 114.5, "unit_bits": 0x3D073D59},
    "fq5p5":  {"id": 13, "bits": 5.5,  "V": 4,  "L": 24, "kS": 6,  "f_bits": 4, "fam": "q3",       "cmax": 45, "sc": 3, "delta": 4, "W_C": 12, "words": 44, "centre": 97.5,  "unit_bits": 0x3D1DDC2B},
    "fq6":    {"id": 14, "bits": 6.0,  "V": 4,  "L": 32, "kS": 8,  "f_bits": 4, "fam": "q4",       "cmax": 60, "sc": 3, "delta": 4, "W_C": 16, "words": 48, "centre": 120.0, "unit_bits": 0x3D116618},
    "plain8": {"id": 15, "bits": 8.0,  "V": 0,  "L": 0,  "kS": 0,  "f_bits": 0, "fam": "plain8",   "cmax": 0,  "sc": 1, "delta": 0, "W_C": 0,  "words": 0,  "centre": 128.0, "unit_bits": None},
}

PACKED_V2_CODES: Tuple[str, ...] = tuple(k for k in V2_CODES if k != "plain8")
ALL_V2_CODES: Tuple[str, ...] = tuple(V2_CODES.keys())
CODE_TO_ID: Dict[str, int] = {k: int(v["id"]) for k, v in V2_CODES.items()}
ID_TO_CODE: Dict[int, str] = {int(v["id"]): k for k, v in V2_CODES.items()}
WIDTH_TO_V2_CODE: Dict[float, str] = {float(v["bits"]): k for k, v in V2_CODES.items()}


def v2_code_name(code_or_bits: Any) -> str:
    """Resolve a FITQ 2.0 code name, integer id (0..15), or bit width to its canonical name."""
    if isinstance(code_or_bits, str):
        if code_or_bits in V1_FORBIDDEN_CODES:
            raise ValueError(f"FITQ 1.0 code {code_or_bits!r} is illegal in FITQ 2.0 (use {ALL_V2_CODES})")
        if code_or_bits in V2_CODES:
            return code_or_bits
        raise ValueError(f"unknown FITQ 2.0 code {code_or_bits!r}; expected one of {ALL_V2_CODES}")
    if isinstance(code_or_bits, (int, float)) and not isinstance(code_or_bits, bool):
        fv = float(code_or_bits)
        if fv in WIDTH_TO_V2_CODE:
            return WIDTH_TO_V2_CODE[fv]
        raise ValueError(f"unsupported FITQ 2.0 bit width {code_or_bits!r}")
    raise ValueError(f"unsupported FITQ 2.0 code descriptor {code_or_bits!r}")


def unit_value(code_or_bits: Any) -> Optional[float]:
    """Return exact normative FP32 unit value for a packed FITQ 2.0 code, or None for plain8."""
    name = v2_code_name(code_or_bits)
    ub = V2_CODES[name]["unit_bits"]
    if ub is None:
        return None
    return float(struct.unpack(">f", struct.pack(">I", int(ub)))[0])


def unit_hex(code_or_bits: Any) -> Optional[str]:
    """Return 8-hex-digit big-endian binary32 unit string for a packed code, or None for plain8."""
    name = v2_code_name(code_or_bits)
    ub = V2_CODES[name]["unit_bits"]
    return None if ub is None else f"{int(ub):08x}"


# ---------------------------------------------------------------------------- sign streams & Hadamard
def sign_in_record_name(layer: int, stack: str, k: int) -> str:
    """Canonical shared input sign record name (`L<l>.in.<stack>.k<K>`)."""
    if not isinstance(stack, str) or not stack:
        raise ValueError("stack must be a non-empty string")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return f"L{int(layer)}.in.{stack}.k{k}"


def derive_sign_in(key: str, k: int, *, seed: int = 787) -> np.ndarray:
    """Deterministic +-1 float32 [k] input signs from (key, k, seed) via SHA-256."""
    if not isinstance(key, str) or not key:
        raise ValueError("sign_in key must be a non-empty string")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    nbytes = (k + 7) // 8
    raw = bytearray()
    counter = 0
    prefix = f"fitq2.sign_in|{int(seed)}|{k}|{key}|".encode("utf-8")
    while len(raw) < nbytes:
        raw.extend(hashlib.sha256(prefix + struct.pack("<I", counter)).digest())
        counter += 1
    bits = np.unpackbits(np.frombuffer(raw[:nbytes], dtype=np.uint8), bitorder="little")[:k]
    return np.where(bits != 0, -1.0, 1.0).astype(np.float32)


def derive_sign_out(key: str, n: int, *, seed: int = 787) -> np.ndarray:
    """Deterministic +-1 float32 [n] output signs from (key, n, seed) via SHA-256."""
    if not isinstance(key, str) or not key:
        raise ValueError("sign_out key must be a non-empty string")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    nbytes = (n + 7) // 8
    raw = bytearray()
    counter = 0
    prefix = f"fitq2.sign_out|{int(seed)}|{n}|{key}|".encode("utf-8")
    while len(raw) < nbytes:
        raw.extend(hashlib.sha256(prefix + struct.pack("<I", counter)).digest())
        counter += 1
    bits = np.unpackbits(np.frombuffer(raw[:nbytes], dtype=np.uint8), bitorder="little")[:n]
    return np.where(bits != 0, -1.0, 1.0).astype(np.float32)


def pack_signs(signs: Any) -> np.ndarray:
    """Pack a 1D +-1 sign vector of length n into LSB-first uint32[(n + 31) // 32]."""
    arr = signs.detach().cpu().numpy() if (torch is not None and isinstance(signs, torch.Tensor)) else np.asarray(signs)
    flat = arr.reshape(-1)
    n = int(flat.size)
    if n <= 0:
        raise ValueError("pack_signs expects a non-empty sign vector")
    if not np.all((flat == 1) | (flat == -1)):
        raise ValueError("FITQ 2.0 signs must be strictly +-1 (zero signs cannot be encoded)")
    neg = flat == -1
    nw = (n + 31) // 32
    padded = np.zeros(nw * 32, dtype=np.uint32)
    padded[:n] = neg.astype(np.uint32)
    bit_pos = np.arange(32, dtype=np.uint32)
    words = (padded.reshape(nw, 32) << bit_pos[None, :]).sum(axis=1, dtype=np.uint32)
    return np.ascontiguousarray(words, dtype="<u4")


def unpack_signs(words: Any, n: int) -> np.ndarray:
    """Unpack LSB-first uint32 sign words into float64[n] of +-1.0; refuses dirty unused high bits."""
    if n <= 0:
        raise ValueError(f"sign vector length must be positive, got {n}")
    arr = words.detach().cpu().numpy() if (torch is not None and isinstance(words, torch.Tensor)) else np.asarray(words)
    if arr.dtype == np.int32:
        arr = arr.view(np.uint32)
    elif arr.dtype != np.uint32:
        raise ValueError(f"packed signs must be uint32 (or int32 view), got {arr.dtype}")
    w = np.ascontiguousarray(arr, dtype="<u4").reshape(-1)
    nw = (n + 31) // 32
    if w.size != nw:
        raise ValueError(f"expected {nw} uint32 sign words for n={n}, got {w.size}")
    if n % 32 and (int(w[-1]) >> (n % 32)) != 0:
        raise ValueError("unused high bits in packed FITQ 2.0 sign words must be zero")
    idx = np.arange(n, dtype=np.int64)
    bits = (w[idx // 32] >> np.uint32(idx % 32)) & np.uint32(1)
    return np.where(bits != 0, -1.0, 1.0).astype(np.float64)


def _as_sign_f32(vec: Any, length: int) -> np.ndarray:
    if torch is not None and isinstance(vec, torch.Tensor):
        arr = vec.detach().cpu().numpy()
    else:
        arr = np.asarray(vec)
    nw = (length + 31) // 32
    if arr.dtype in (np.uint32, np.int32) and arr.size == nw:
        return unpack_signs(arr, length).astype(np.float32)
    flat = np.asarray(arr, dtype=np.float32).reshape(length)
    if not np.all((flat == 1.0) | (flat == -1.0)):
        raise ValueError("sign vector entries must be strictly +1 or -1")
    return np.ascontiguousarray(flat, dtype=np.float32)


def fwht_f64(x: np.ndarray, block: int = ROTATION) -> np.ndarray:
    """Exact FP64 orthonormal Sylvester Hadamard transform along the last axis."""
    arr = np.asarray(x, dtype=np.float64)
    if block == 1:
        return arr.copy()
    if block < 1 or (block & (block - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a power of 2 >= 1, got {block}")
    orig_shape = arr.shape
    n = int(orig_shape[-1])
    if n % block != 0:
        raise ValueError(f"last axis length {n} is not divisible by block {block}")
    m = int(arr.size // n)
    y = arr.reshape(m, n // block, block)
    h = 1
    while h < block:
        y = y.reshape(m, n // block, block // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return (y.reshape(orig_shape) / math.sqrt(block)).copy()


_HAD_CACHE_MPS: Dict[int, Any] = {}
_HAD_CACHE_NP32: Dict[int, np.ndarray] = {}


def _hadamard_matrix_f32(block: int) -> np.ndarray:
    mat = _HAD_CACHE_NP32.get(block)
    if mat is None:
        h = np.ones((1, 1), dtype=np.float64)
        while h.shape[0] < block:
            h = np.block([[h, h], [h, -h]])
        mat = np.ascontiguousarray(h / math.sqrt(block), dtype=np.float32)
        _HAD_CACHE_NP32[block] = mat
    return mat


def fwht_128(x: Any, block: int = ROTATION, *, use_mps: bool = True) -> np.ndarray:
    """Orthonormal Sylvester Hadamard transform along the last axis (MPS-accelerated when available)."""
    if block == 1:
        if torch is not None and isinstance(x, torch.Tensor):
            return x.detach().cpu().to(torch.float32).numpy().copy()
        return np.asarray(x, dtype=np.float32).copy()
    if block < 1 or (block & (block - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a power of 2 >= 1, got {block}")

    is_tensor = torch is not None and isinstance(x, torch.Tensor)
    arr = x.detach().cpu().to(torch.float32).numpy() if is_tensor else np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    n = int(orig_shape[-1])
    if n % block != 0:
        raise ValueError(f"last axis length {n} is not divisible by block {block}")

    if use_mps and torch is not None and torch.backends.mps.is_available() and arr.size >= 65536:
        dev = torch.device("mps")
        h_mat = _HAD_CACHE_MPS.get(block)
        if h_mat is None:
            h_mat = torch.from_numpy(_hadamard_matrix_f32(block)).to(dev)
            _HAD_CACHE_MPS[block] = h_mat
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)
        y = (t.reshape(-1, block) @ h_mat).reshape(orig_shape)
        return y.cpu().numpy()

    if block <= 256:
        h_mat = _hadamard_matrix_f32(block)
        y = (np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, block) @ h_mat).reshape(orig_shape)
        return np.ascontiguousarray(y, dtype=np.float32)
    return fwht_f64(arr, block).astype(np.float32)


def _rotate_weight_nk(
    w_nk: np.ndarray,
    s_in: Optional[np.ndarray],
    s_out: Optional[np.ndarray],
    rot_in: int,
    rot_out: int,
    use_mps: bool = True,
) -> np.ndarray:
    """Compute W_rot = H_out @ diag(s_out) @ W @ diag(s_in) @ H_in in FP32/FP64."""
    w = np.ascontiguousarray(w_nk, dtype=np.float32)
    if rot_in > 1:
        assert s_in is not None
        w = w * s_in[None, :]
        w = fwht_128(w, rot_in, use_mps=use_mps)
    if rot_out > 1:
        assert s_out is not None
        w = w * s_out[:, None]
        w = np.ascontiguousarray(fwht_128(np.ascontiguousarray(w.T), rot_out, use_mps=use_mps).T)
    return np.ascontiguousarray(w, dtype=np.float32)


def _rotate_hessian_f64(h_kk: np.ndarray, s_in: Optional[np.ndarray], rot_in: int) -> np.ndarray:
    """Compute H_rot = H_in @ diag(s_in) @ H_sym @ diag(s_in) @ H_in in FP64."""
    h = np.asarray(h_kk, dtype=np.float64)
    h = 0.5 * (h + h.T)
    if rot_in > 1:
        assert s_in is not None
        s64 = s_in.astype(np.float64)
        h = (s64[:, None] * h) * s64[None, :]
        h = fwht_f64(h, rot_in)
        h = fwht_f64(np.ascontiguousarray(h.T), rot_in).T
        h = 0.5 * (h + h.T)
    return np.ascontiguousarray(h, dtype=np.float64)


# ---------------------------------------------------------------------------- data record & decoders
@dataclass(frozen=True)
class LinearRecord:
    """One FITQ 2.0 encoded linear projection in native input-major order."""

    code: str
    shape: Tuple[int, int]
    s_row: np.ndarray
    sign_in: Optional[np.ndarray]
    out_signs: Optional[np.ndarray]
    streams: Optional[np.ndarray] = None
    q: Optional[np.ndarray] = None
    unit: Optional[float] = None
    effort: str = "default"
    dead_outputs: Tuple[int, ...] = ()


def decode_tile_u32(words: Sequence[int], code: Any) -> np.ndarray:
    """Independent scalar bit-by-bit FITQ 2.0 tile decoder (FORMAT_2_DEV.md sections 2 and 3)."""
    cname = v2_code_name(code)
    if cname == "plain8":
        raise ValueError("decode_tile_u32 is for packed trellis codes, not plain8")
    sp = V2_CODES[cname]
    L, kS, fb, fam, sc, delta = sp["L"], sp["kS"], sp["f_bits"], sp["fam"], sp["sc"], sp["delta"]
    V = sp["V"]
    steps = 256 // V
    ring_bits = steps * kS
    wc = (ring_bits + 31) // 32
    w_ints = [int(w) & _M32 for w in words]
    bits = [(w_ints[i >> 5] >> (31 - (i & 31))) & 1 for i in range(ring_bits)]
    fw = w_ints[wc:]
    q_out = np.empty(256, dtype=np.uint8)
    idx = 0
    for t in range(steps):
        x = 0
        for bi in range(kS * (t + 1) - L, kS * (t + 1)):
            x = (x << 1) | bits[bi % ring_bits]
        A = (x * _K0[t & 3]) & _M32
        B = (x * _K1[t & 3]) & _M32
        if fam in ("v16_lin", "v16_tern", "u4_v8", "q2_v8"):
            for v in range(V):
                quad, e = v >> 2, v & 3
                if fam == "v16_lin":
                    c = (A >> (8 * e + 2 * quad)) & 3
                elif fam == "v16_tern":
                    two = (A >> (8 * e + 2 * quad)) & 3
                    c = (two & 1) + (two >> 1)
                elif fam == "u4_v8":
                    c = (A >> (8 * e + 4 * quad)) & 15
                else:
                    X = A if quad == 0 else B
                    c = ((X >> (8 * e)) & 15) + ((X >> (8 * e + 4)) & 15)
                q_out[idx] = sc * c
                idx += 1
            continue
        for v in range(4):
            c = ((A >> (8 * v)) & 15) + ((A >> (8 * v + 4)) & 15)
            if fam in ("q3", "q4"):
                c += (B >> (8 * v)) & 15
            if fam == "q4":
                c += (B >> (8 * v + 4)) & 15
            if fb == 0:
                fv = 0
            elif fb != 3:
                per = 8 // fb
                fv = (fw[t // per] >> (8 * v + fb * (t % per))) & ((1 << fb) - 1)
            else:
                g, r = t >> 3, t & 7
                u0, u1, u2 = fw[3 * g], fw[3 * g + 1], fw[3 * g + 2]
                if r < 6:
                    u_sel = (u0, u1, u2)[r >> 1]
                    fv = (u_sel >> (8 * v + 3 * (r & 1))) & 7
                elif r == 6:
                    fv = ((u0 >> (8 * v + 6)) & 3) | (((u1 >> (8 * v + 6)) & 1) << 2)
                else:
                    fv = ((u1 >> (8 * v + 7)) & 1) | (((u2 >> (8 * v + 6)) & 3) << 1)
            q_out[idx] = sc * c + delta * fv
            idx += 1
    return q_out


def decode_matrix_rotated(
    streams_or_q: Any,
    s_row: Any,
    code: Any,
    *,
    unit: Optional[float] = None,
) -> np.ndarray:
    """Pure-NumPy FP32 FITQ 2.0 rotated matrix [N, K] reconstruction (bit-exact with spec)."""
    cname = v2_code_name(code)
    arr = streams_or_q.detach().cpu().numpy() if (torch is not None and isinstance(streams_or_q, torch.Tensor)) else np.asarray(streams_or_q)
    sr = np.ascontiguousarray(
        s_row.detach().cpu().numpy() if (torch is not None and isinstance(s_row, torch.Tensor)) else s_row,
        dtype=np.float32,
    ).reshape(-1)

    if cname == "plain8":
        if arr.dtype != np.uint8 or arr.ndim != 2:
            raise ValueError(f"plain8 expects uint8 [N, K], got {arr.dtype} {arr.shape}")
        n, k = arr.shape
        if sr.size != n:
            raise ValueError(f"plain8 s_row length {sr.size} != N={n}")
        return np.ascontiguousarray((arr.astype(np.float32) - np.float32(128.0)) * sr[:, None], dtype=np.float32)

    if arr.dtype == np.int32:
        arr = arr.view(np.uint32)
    if arr.dtype != np.uint32 or arr.ndim != 3:
        raise ValueError(f"{cname} expects uint32 [K/16, N/16, W], got {arr.dtype} {arr.shape}")
    sp = V2_CODES[cname]
    tk, tn, w = arr.shape
    if w != sp["words"]:
        raise ValueError(f"{cname} expects {sp['words']} u32 words/tile, got {w}")
    n, k = tn * 16, tk * 16
    if sr.size != n:
        raise ValueError(f"{cname} s_row length {sr.size} != N={n}")

    u_f32 = np.float32(unit_value(cname) if unit is None else unit)
    centre = np.float32(sp["centre"])
    out = np.empty((n, k), dtype=np.float32)
    for ti in range(tk):
        for tj in range(tn):
            q = decode_tile_u32(arr[ti, tj], cname).astype(np.float32).reshape(16, 16)
            val = np.float32((q - centre) * u_f32)
            out[tj * 16 : (tj + 1) * 16, ti * 16 : (ti + 1) * 16] = val * sr[tj * 16 : (tj + 1) * 16, None]
    return np.ascontiguousarray(out, dtype=np.float32)


def decode_matrix_original(
    streams_or_q: Any,
    s_row: Any,
    code: Any,
    *,
    sign_in: Any = None,
    out_signs: Any = None,
    rot_in: int = ROTATION,
    rot_out: int = ROTATION,
    unit: Optional[float] = None,
) -> np.ndarray:
    """Full FITQ 2.0 unrotation in FP64 rounded once to FP32: diag(s_out) H_out W~ H_in diag(s_in)."""
    rot = decode_matrix_rotated(streams_or_q, s_row, code, unit=unit)
    n, k = rot.shape
    if (rot_in == 1) != (sign_in is None):
        raise ValueError(f"sign_in must be None iff rot_in == 1 (got rot_in={rot_in})")
    if (rot_out == 1) != (out_signs is None):
        raise ValueError(f"out_signs must be None iff rot_out == 1 (got rot_out={rot_out})")
    x = rot.astype(np.float64)
    if rot_in > 1:
        si = unpack_signs(sign_in, k)
        x = fwht_f64(x, rot_in) * si[None, :]
    if rot_out > 1:
        so = unpack_signs(out_signs, n)
        x = np.ascontiguousarray(fwht_f64(np.ascontiguousarray(x.T), rot_out).T) * so[:, None]
    return np.ascontiguousarray(x.astype(np.float32))
