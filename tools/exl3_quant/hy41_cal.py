#!/usr/bin/env python3
"""Exact Hy4.1-flash streaming calibration forward pass (IHC + Engram + MLA + LatentMoE).

Used by both convert_hy41_exl3.py and convert_hy41_fitq2.py for sequential layer-by-layer
Hessian collection on Apple Silicon MPS (<16 GiB peak RAM).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

DEFAULT_CAL_DIR = Path(
    os.environ.get("TF_CAL_DIR", str(Path.home() / "exl3-work" / "standard_cal_data"))
)

HY41_SUPPORT_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "LICENSE",
)

# Exact PCG64 multipliers from zig/src/families/hy4_flash/engram.zig (1-indexed layer IDs).
ENGRAM_MULTIPLIERS: Dict[int, Tuple[int, int, int]] = {
    2: (81853575799317, 39690085502883, 24229915018165),
    12: (19457948045719, 44729556510419, 84779352922315),
    22: (72974230057307, 21530602121221, 55998057243097),
    32: (29128509562787, 16745155128523, 22474588302733),
}

ENGRAM_RMS_EPS: float = float(2.0 ** -23)
MLA_SCORE_SCALE: float = 0.0625  # 1 / sqrt(192 + 64)


def apfs_clone_or_copy(src: Path, dst: Path) -> None:
    """Zero-copy APFS clone (`cp -c`) when on the same APFS volume, else atomic copy."""
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        res = subprocess.run(["cp", "-c", str(src), str(tmp)], capture_output=True)
        if res.returncode == 0:
            os.replace(tmp, dst)
            return
    except OSError:
        pass
    if tmp.exists():
        tmp.unlink()
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


class ShardedReader:
    """Bounded open-handle reader over a sharded safetensors checkpoint."""

    def __init__(self, model_dir: Path, max_open: int = 4):
        self.model_dir = model_dir
        self.max_open = max_open
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        else:
            single = model_dir / "model.safetensors"
            with safe_open(single, framework="pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: Dict[str, object] = {}
        self._order: List[str] = []

    def contains(self, key: str) -> bool:
        return key in self.weight_map

    def shard_of(self, key: str) -> str:
        return self.weight_map[key]

    def keys_with_prefix(self, prefix: str) -> List[str]:
        return sorted(k for k in self.weight_map if k.startswith(prefix))

    def _open(self, fname: str):
        if fname in self._handles:
            return self._handles[fname]
        while len(self._order) >= self.max_open:
            evict = self._order.pop(0)
            self._handles.pop(evict, None)
        h = safe_open(self.model_dir / fname, framework="pt")
        self._handles[fname] = h
        self._order.append(fname)
        return h

    def get_raw(self, key: str) -> torch.Tensor:
        return self._open(self.weight_map[key]).get_tensor(key)

    def get_slice(self, key: str):
        return self._open(self.weight_map[key]).get_slice(key)

    def get_bf16(self, key: str, device: Optional[torch.device] = None) -> torch.Tensor:
        t = self.get_raw(key).to(torch.bfloat16)
        return t.to(device) if device is not None else t

    def get_f32(self, key: str, device: Optional[torch.device] = None) -> torch.Tensor:
        t = self.get_raw(key).float()
        return t.to(device) if device is not None else t

    def close(self) -> None:
        self._handles.clear()
        self._order.clear()


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """HYV4FlashRMSNorm: bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w)."""
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (xf * inv).to(torch.bfloat16).float()
    return (normed * w.float()).to(torch.bfloat16)


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    g = gate.float()
    u = up.float()
    if limit > 0.0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return (F.silu(g) * u).to(torch.bfloat16)


def _build_hy41_tool_cal_rows(tok, n_rows: int, cal_cols: int) -> List[List[int]]:
    """Synthesize diverse multi-turn Hy4.1-flash XML tool-calling and thinking traces."""
    if n_rows <= 0:
        return []
    rng = random.Random(20261227)
    dirs = ("app", "core", "services", "jobs", "storage", "api", "net", "legacy", "cli", "pkg")
    nouns = (
        "worker", "cursor", "socket", "handle", "packet", "queue", "session", "buffer", "signal", "cache",
        "shard", "ledger", "router", "config", "schema", "stream", "token", "index", "client", "window",
    )
    hs = "<\uff5chy_start:opensource\uff5c>"
    hm = "<\uff5chy_middle:opensource\uff5c>"
    he = "<\uff5chy_end:opensource\uff5c>"
    rm = "<\uff5creasoning_mode:opensource\uff5c>"
    tb, te = "<think:opensource>", "</think:opensource>"
    tcs_b, tcs_e = "<tool_calls:opensource>", "</tool_calls:opensource>"
    tc_b, tc_e = "<tool_call:opensource>", "</tool_call:opensource>"
    ak_b, ak_e = "<arg_key:opensource>", "</arg_key:opensource>"
    av_b, av_e = "<arg_value:opensource>", "</arg_value:opensource>"
    tr_b, tr_e = "<tool_response:opensource>", "</tool_response:opensource>"

    tool_defs = (
        '{"type": "function", "function": {"name": "read_file", "description": "Read a file by path.", '
        '"parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}\n'
        '{"type": "function", "function": {"name": "list_files", "description": "List repository files.", '
        '"parameters": {"type": "object", "properties": {}}}}\n'
        '{"type": "function", "function": {"name": "submit_answer", "description": "Submit verified integer.", '
        '"parameters": {"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]}}}'
    )

    rows: List[List[int]] = []
    buf: List[int] = []
    ep = 0
    while len(rows) < n_rows:
        ep += 1
        think_on = (ep % 2 == 0)
        p0 = "app/main.py"
        p1 = f"{rng.choice(dirs)}/{rng.choice(nouns)}_{rng.choice(nouns)}.py"
        p2 = f"{rng.choice(dirs)}/{rng.choice(nouns)}_{rng.choice(nouns)}.py"
        p3 = f"{rng.choice(dirs)}/{rng.choice(nouns)}_{rng.choice(nouns)}.py"
        v1, v2, v3 = rng.randint(10, 999), rng.randint(10, 999), rng.randint(10, 999)
        flist = "\n".join(sorted({p0, p1, p2, p3, f"{rng.choice(dirs)}/{rng.choice(nouns)}.py"}))
        th0 = "Read app/main.py and list the workspace files first." if think_on else ""
        th1 = f"app/main.py points to {p1}. Inspect {p1}." if think_on else ""
        th2 = f"{p1} has old value {v1} and redirects to {p2}. Follow to {p2}." if think_on else ""
        th3 = f"{p2} redirects to {p3}. Read {p3} to verify the live constant." if think_on else ""
        th4 = f"{p3} defines the live value {v3}. Call submit_answer with {v3}." if think_on else ""
        mode_tag = f"{rm}high" if think_on else f"{rm}no_think"
        conv = (
            f"{hs}system\nYou are a concise coding agent. Available tools:\n{tool_defs}\n{mode_tag}{he}"
            f"{hs}user\nFind the live value of RETRY_LIMIT starting from {p0} and submit it.{he}"
            f"{hs}assistant\n{tb}{th0}{te}{hm}{tcs_b}"
            f"{tc_b}read_file{ak_b}path{ak_e}{av_b}{p0}{av_e}{tc_e}"
            f"{tc_b}list_files{tc_e}{tcs_e}{he}"
            f"{hs}tool\n{tr_b}# RETRY_LIMIT moved to {p1}\ndef main(): return run(RETRY_LIMIT){tr_e}"
            f"{tr_b}{flist}{tr_e}{he}"
            f"{hs}assistant\n{tb}{th1}{te}{hm}{tcs_b}"
            f"{tc_b}read_file{ak_b}path{ak_e}{av_b}{p1}{av_e}{tc_e}{tcs_e}{he}"
            f"{hs}tool\n{tr_b}RETRY_LIMIT = {v1}  # superseded: moved to {p2}{tr_e}{he}"
            f"{hs}assistant\n{tb}{th2}{te}{hm}{tcs_b}"
            f"{tc_b}read_file{ak_b}path{ak_e}{av_b}{p2}{av_e}{tc_e}{tcs_e}{he}"
            f"{hs}tool\n{tr_b}RETRY_LIMIT = {v2}  # superseded: moved to {p3}{tr_e}{he}"
            f"{hs}assistant\n{tb}{th3}{te}{hm}{tcs_b}"
            f"{tc_b}read_file{ak_b}path{ak_e}{av_b}{p3}{av_e}{tc_e}{tcs_e}{he}"
            f"{hs}tool\n{tr_b}RETRY_LIMIT = {v3}  # live value{tr_e}{he}"
            f"{hs}assistant\n{tb}{th4}{te}{hm}{tcs_b}"
            f"{tc_b}submit_answer{ak_b}value{ak_e}{av_b}{v3}{av_e}{tc_e}{tcs_e}{he}"
            f"{hs}tool\n{tr_b}submitted{tr_e}{he}"
            f"{hs}assistant\n{tb}{te}{hm}Submitted {v3}.{he}"
        )
        ids = tok.encode(conv, add_special_tokens=False).ids
        buf.extend(ids)
        while len(buf) >= cal_cols and len(rows) < n_rows:
            rows.append(buf[:cal_cols])
            buf = buf[cal_cols:]
    return rows[:n_rows]


def build_hy41_calibration_tokens(
    model_dir: Path,
    cal_dir: Path,
    cal_rows: int,
    cal_cols: int,
    vocab_size: int,
    tool_cal_frac: float = 0.25,
) -> torch.Tensor:
    """Build [cal_rows, cal_cols] int64 calibration tokens from standard_cal_data + Hy4.1 tool traces."""
    from tokenizers import Tokenizer

    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file() or not cal_dir.is_dir():
        raise FileNotFoundError(f"Need {tok_path} and {cal_dir}")
    tok = Tokenizer.from_file(str(tok_path))

    tool_rows = int(round(cal_rows * max(0.0, min(0.5, tool_cal_frac))))
    base_rows = cal_rows - tool_rows

    sources = [
        ("c4.utf8", 0.30),
        ("wiki.utf8", 0.25),
        ("code.utf8", 0.25),
        ("technical.utf8", 0.10),
        ("multilingual.utf8", 0.05),
        ("tiny.utf8", 0.05),
    ]
    rows: List[List[int]] = []
    for fname, frac in sources:
        fp = cal_dir / fname
        if not fp.is_file():
            continue
        want = max(1, int(round(base_rows * frac)))
        text = fp.read_text(encoding="utf-8", errors="replace")
        ids = tok.encode(text, add_special_tokens=False).ids
        stride = max(cal_cols, (len(ids) - cal_cols) // max(1, want))
        got = 0
        for pos in range(0, max(0, len(ids) - cal_cols + 1), stride):
            rows.append(ids[pos : pos + cal_cols])
            got += 1
            if got >= want:
                break

    if len(rows) < base_rows:
        text = (cal_dir / "wiki.utf8").read_text(encoding="utf-8", errors="replace")
        ids = tok.encode(text, add_special_tokens=False).ids
        pos = 137
        while len(rows) < base_rows and pos + cal_cols <= len(ids):
            rows.append(ids[pos : pos + cal_cols])
            pos += cal_cols

    rows = rows[:base_rows]
    rows.extend(_build_hy41_tool_cal_rows(tok, tool_rows, cal_cols))
    rng = random.Random(42)
    rng.shuffle(rows)
    arr = torch.tensor(rows[:cal_rows], dtype=torch.long)
    arr.clamp_(0, vocab_size - 1)
    return arr


@torch.no_grad()
def ihc_collapse_mps(
    x4_cpu: torch.Tensor,
    project: torch.Tensor,
    bias: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    gate_eps: float,
    post_mag: float,
    device: torch.device,
    chunk: int = 4096,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact Hy4.1 IHC collapse matching zig/kernels/metal/hy4_flash/ihc.metal.

    x4_cpu: [N, 4, H] bf16
    project: [G, 4*H] f32 (G=8 for layer sub-blocks, G=4 for hc_head)
    bias: [G] f32
    scale: [G//4] f32
    Returns: (collapsed [N, H] bf16, post [N, 4] f32 or None when G==4)
    """
    N, S, H = x4_cpu.shape
    assert S == 4
    wide = 4 * H
    G = project.shape[0]
    proj_d = project.to(device=device, dtype=torch.float32)
    bias_d = bias.to(device=device, dtype=torch.float32)
    scale_d = scale.to(device=device, dtype=torch.float32)

    collapsed = torch.empty((N, H), dtype=torch.bfloat16)
    post = torch.empty((N, 4), dtype=torch.float32) if G == 8 else None

    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        xb = x4_cpu[r0:r1].to(device=device, dtype=torch.float32)
        xf = xb.reshape(r1 - r0, wide)
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        dots = xf @ proj_d.T  # [m, G]
        mix = dots * inv
        sc = scale_d.repeat_interleave(4)  # [G]
        gates = torch.sigmoid(mix * sc + bias_d)
        pre = gates[:, :4] + gate_eps  # [m, 4]
        col = torch.einsum("ms,msh->mh", pre, xb).to(torch.bfloat16)
        collapsed[r0:r1] = col.cpu()
        if post is not None:
            post[r0:r1] = (post_mag * gates[:, 4:] + gate_eps).cpu()
        del xb, xf, inv, dots, mix, gates, pre, col

    del proj_d, bias_d, scale_d
    return collapsed, post


@torch.no_grad()
def ihc_add_mps(
    x4_cpu: torch.Tensor,
    branch_cpu: torch.Tensor,
    post_cpu: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    device: torch.device,
    chunk: int = 4096,
) -> torch.Tensor:
    """Exact Hy4.1 post-norm + IHC 4-stream residual update matching ihc.metal."""
    N, S, H = x4_cpu.shape
    w_d = out_norm_w.to(device=device, dtype=torch.float32)
    out = torch.empty_like(x4_cpu)
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        xb = x4_cpu[r0:r1].to(device=device, dtype=torch.float32)
        bb = branch_cpu[r0:r1].to(device=device, dtype=torch.float32)
        pb = post_cpu[r0:r1].to(device=device, dtype=torch.float32)
        inv = torch.rsqrt(bb.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = ((bb * inv).to(torch.bfloat16).float() * w_d).to(torch.bfloat16).float()
        upd = xb + pb.unsqueeze(-1) * normed.unsqueeze(1)
        out[r0:r1] = upd.to(torch.bfloat16).cpu()
        del xb, bb, pb, inv, normed, upd
    del w_d
    return out


def _engram_hash_windows(
    cal_ids: torch.Tensor,
    lookup_table: np.ndarray,
    layer_num_1idx: int,
    tc: dict,
) -> np.ndarray:
    """Compute [B*T, 16] uint32 Engram table row indices matching engram.zig + engram_hash.zig."""
    B, T = cal_ids.shape
    pad = int(tc["engram_pad_id"])
    ids_np = cal_ids.numpy().astype(np.int64)
    # Build lag-0, lag-1, lag-2 token windows per sequence (matching forward.zig).
    w0 = ids_np
    w1 = np.empty_like(ids_np)
    w1[:, 0] = pad
    w1[:, 1:] = ids_np[:, :-1]
    w2 = np.empty_like(ids_np)
    w2[:, :2] = pad
    w2[:, 2:] = ids_np[:, :-2]

    tbl_len = lookup_table.shape[0]
    n0 = lookup_table[np.where((w0 >= 0) & (w0 < tbl_len), w0, pad)].astype(np.uint64).reshape(-1)
    n1 = lookup_table[np.where((w1 >= 0) & (w1 < tbl_len), w1, pad)].astype(np.uint64).reshape(-1)
    n2 = lookup_table[np.where((w2 >= 0) & (w2 < tbl_len), w2, pad)].astype(np.uint64).reshape(-1)

    m0, m1, m2 = ENGRAM_MULTIPLIERS[layer_num_1idx]
    mask64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    r0 = (n0 * np.uint64(m0)) & mask64
    r1 = r0 ^ ((n1 * np.uint64(m1)) & mask64)
    r2 = r1 ^ ((n2 * np.uint64(m2)) & mask64)

    groups = tc["engram_layer_head_vocab_sizes"][str(layer_num_1idx)]
    primes = [int(p) for grp in groups for p in grp]
    offsets = []
    acc = 0
    for p in primes:
        offsets.append(acc)
        acc += p

    N = B * T
    out = np.empty((N, 16), dtype=np.uint32)
    for head in range(8):
        out[:, head] = (r1 % np.uint64(primes[head]) + np.uint64(offsets[head])).astype(np.uint32)
        out[:, 8 + head] = (r2 % np.uint64(primes[8 + head]) + np.uint64(offsets[8 + head])).astype(np.uint32)
    return out


@torch.no_grad()
def forward_engram_hy41_mps(
    x4_cpu: torch.Tensor,
    cal_ids: torch.Tensor,
    reader: ShardedReader,
    layer: int,
    tc: dict,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Exact Hy4.1 Engram layer matching engram.zig + engram.metal.

    Reads only unique hashed rows from the 29.5 GiB BF16 embedding shard via PySlice (<1 GiB RAM).
    Returns updated x4_cpu [N, 4, H] and dict of all non-embedding Engram tensors for this layer.
    """
    layer_num = layer + 1  # 1-indexed in config.json (2, 12, 22, 32)
    ep = f"model.layers.{layer}.engram_layer."
    N, S, H = x4_cpu.shape

    lookup_t = reader.get_raw(ep + "lookup_table")
    lookup_np = lookup_t.numpy().astype(np.uint32)
    rows_idx = _engram_hash_windows(cal_ids, lookup_np, layer_num, tc)  # [N, 16] uint32

    uniq_rows, inv_idx = np.unique(rows_idx.reshape(-1), return_inverse=True)
    emb_key = ep + "multi_head_embedding.embedding.weight"
    shard_path = reader.model_dir / reader.shard_of(emb_key)
    # Direct pread on the single-key BF16 safetensors file avoids loading 29.5 GiB into RAM.
    import struct
    with shard_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data_base = 8 + hlen + int(hdr[emb_key]["data_offsets"][0])
        row_bytes = 96 * 2  # 96 bf16 values per row
        uniq_buf = bytearray(len(uniq_rows) * row_bytes)
        mv = memoryview(uniq_buf)
        for i, r in enumerate(uniq_rows):
            f.seek(data_base + int(r) * row_bytes)
            f.readinto(mv[i * row_bytes : (i + 1) * row_bytes])
    uniq_t = torch.frombuffer(uniq_buf, dtype=torch.bfloat16).view(len(uniq_rows), 96).clone()
    raw_emb = uniq_t[torch.from_numpy(inv_idx)].view(N, 16, 96)  # [N, 16, 96] bf16
    del uniq_t, uniq_buf, inv_idx, uniq_rows, rows_idx

    # Load all small Engram weights (and preserve verbatim in bb_tensors)
    bb: Dict[str, torch.Tensor] = {ep + "lookup_table": lookup_t.contiguous()}
    head_gammas = []
    for h in range(16):
        g = reader.get_raw(f"{ep}lookup_per_head_norms.{h}.weight").to(torch.bfloat16).contiguous()
        bb[f"{ep}lookup_per_head_norms.{h}.weight"] = g
        head_gammas.append(g)
    gamma_all = torch.stack(head_gammas, dim=0).to(device=device, dtype=torch.float32)  # [16, 96]

    vp_w = reader.get_raw(ep + "value_proj.weight").to(torch.bfloat16).contiguous()
    vp_b = reader.get_raw(ep + "value_proj.bias").to(torch.bfloat16).contiguous()
    pre_gamma = reader.get_raw(ep + "unified_pre_gamma").to(torch.bfloat16).contiguous()
    bb[ep + "value_proj.weight"] = vp_w
    bb[ep + "value_proj.bias"] = vp_b
    bb[ep + "unified_pre_gamma"] = pre_gamma

    k_ws, k_bs, nk_ws, nq_ws, hc_sc = [], [], [], [], []
    for s in range(4):
        kw = reader.get_raw(f"{ep}key_projs.{s}.weight").to(torch.bfloat16).contiguous()
        kb = reader.get_raw(f"{ep}key_projs.{s}.bias").to(torch.bfloat16).contiguous()
        nk = reader.get_raw(f"{ep}norm_key.{s}.weight").to(torch.bfloat16).contiguous()
        nq = reader.get_raw(f"{ep}norm_query.{s}.weight").to(torch.bfloat16).contiguous()
        sc = reader.get_raw(f"{ep}unified_per_hc_scales.{s}").to(torch.bfloat16).contiguous()
        bb[f"{ep}key_projs.{s}.weight"] = kw
        bb[f"{ep}key_projs.{s}.bias"] = kb
        bb[f"{ep}norm_key.{s}.weight"] = nk
        bb[f"{ep}norm_query.{s}.weight"] = nq
        bb[f"{ep}unified_per_hc_scales.{s}"] = sc
        k_ws.append(kw.to(device))
        k_bs.append(kb.to(device=device, dtype=torch.float32))
        nk_ws.append(nk.to(device=device, dtype=torch.float32))
        nq_ws.append(nq.to(device=device, dtype=torch.float32))
        hc_sc.append(sc.to(device=device, dtype=torch.float32))

    vp_wd = vp_w.to(device)
    vp_bd = vp_b.to(device=device, dtype=torch.float32)
    pre_gd = pre_gamma.to(device=device, dtype=torch.float32)
    inv_sqrt_h = 1.0 / math.sqrt(float(H))

    out_x4 = torch.empty_like(x4_cpu)
    chunk = 2048
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        raw_b = raw_emb[r0:r1].to(device=device, dtype=torch.float32)  # [m, 16, 96]
        inv_e = torch.rsqrt(raw_b.pow(2).mean(dim=-1, keepdim=True) + ENGRAM_RMS_EPS)
        emb_b = ((raw_b * inv_e) * gamma_all).to(torch.bfloat16).reshape(r1 - r0, 1536)

        v = (F.linear(emb_b, vp_wd).float() + vp_bd).to(torch.bfloat16).float()
        v_inv = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + ENGRAM_RMS_EPS)
        signal = ((v * v_inv).to(torch.bfloat16).float() * pre_gd).to(torch.bfloat16).float()

        xb = x4_cpu[r0:r1].to(device=device, dtype=torch.float32)  # [m, 4, H]
        out_b = torch.empty_like(xb)
        for s in range(4):
            ks = (F.linear(emb_b, k_ws[s]).float() + k_bs[s]).to(torch.bfloat16).float()
            qs = xb[:, s, :]
            k_inv = torch.rsqrt(ks.pow(2).mean(dim=-1, keepdim=True) + ENGRAM_RMS_EPS)
            q_inv = torch.rsqrt(qs.pow(2).mean(dim=-1, keepdim=True) + ENGRAM_RMS_EPS)
            kn = ((ks * k_inv) * nk_ws[s]).to(torch.bfloat16).float()
            qn = ((qs * q_inv) * nq_ws[s]).to(torch.bfloat16).float()
            dot = (kn * qn).to(torch.bfloat16).float().sum(dim=-1, keepdim=True)
            scaled = (dot * inv_sqrt_h).to(torch.bfloat16).float()
            signed_sqrt = torch.where(
                scaled == 0.0,
                torch.zeros_like(scaled),
                torch.copysign(torch.sqrt(scaled.abs().clamp(min=1e-6)), scaled),
            )
            gate = torch.sigmoid(signed_sqrt).to(torch.bfloat16).float()
            delta = (gate * signal + hc_sc[s] * signal).to(torch.bfloat16).float()
            out_b[:, s, :] = (qs + delta).to(torch.bfloat16).float()
        out_x4[r0:r1] = out_b.to(torch.bfloat16).cpu()
        del raw_b, inv_e, emb_b, v, v_inv, signal, xb, out_b

    del raw_emb, gamma_all, vp_wd, vp_bd, pre_gd, k_ws, k_bs, nk_ws, nq_ws, hc_sc
    return out_x4, bb


def _apply_adjacent_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply adjacent-pair RoPE (matching rope.zig): pairs (2i, 2i+1)."""
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack((y0, y1), dim=-1).flatten(-2).to(torch.bfloat16)


@torch.no_grad()
def forward_mla_hy41_mps(
    h_norm_cpu: torch.Tensor,
    reader: ShardedReader,
    layer: int,
    tc: dict,
    device: torch.device,
    micro_batch: int = 8,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Exact Hy4.1 MLA attention (sliding or sparse; exact causal for T <= 512) + sink + linear_gate."""
    ap = f"model.layers.{layer}.self_attn."
    B, T, H = h_norm_cpu.shape
    ltype = tc["layer_types"][layer]
    is_sliding = (ltype == "sliding_attention")
    n_heads = int(tc["swa_num_attention_heads"] if is_sliding else tc["num_attention_heads"])
    q_lora = int(tc["q_lora_rank"])
    kv_lora = int(tc["kv_lora_rank"])
    nope = int(tc["qk_nope_head_dim"])
    rope_d = int(tc["qk_rope_head_dim"])
    v_dim = int(tc["v_head_dim"])
    eps = float(tc["rms_norm_eps"])
    theta = float(tc["rope_parameters"][ltype]["rope_theta"])
    win = int(tc.get("sliding_window", 512))

    # Load MLA weights (and preserve verbatim in bb)
    w_qa = reader.get_raw(ap + "q_a_proj.weight").to(torch.bfloat16).contiguous()
    w_qa_n = reader.get_raw(ap + "q_a_layernorm.weight").to(torch.bfloat16).contiguous()
    w_qb = reader.get_raw(ap + "q_b_proj.weight").to(torch.bfloat16).contiguous()
    w_kva = reader.get_raw(ap + "kv_a_proj_with_mqa.weight").to(torch.bfloat16).contiguous()
    w_kva_n = reader.get_raw(ap + "kv_a_layernorm.weight").to(torch.bfloat16).contiguous()
    w_kvb = reader.get_raw(ap + "kv_b_proj.weight").to(torch.bfloat16).contiguous()
    w_lg = reader.get_raw(ap + "linear_gate.weight").to(torch.bfloat16).contiguous()
    w_o = reader.get_raw(ap + "o_proj.weight").to(torch.bfloat16).contiguous()
    sinks = reader.get_raw(ap + "learnable_sink_param").float().contiguous()
    o_norm = reader.get_raw(ap + "post_proj_norm.weight").to(torch.bfloat16).contiguous()

    bb: Dict[str, torch.Tensor] = {
        ap + "q_a_proj.weight": w_qa,
        ap + "q_a_layernorm.weight": w_qa_n,
        ap + "q_b_proj.weight": w_qb,
        ap + "kv_a_proj_with_mqa.weight": w_kva,
        ap + "kv_a_layernorm.weight": w_kva_n,
        ap + "kv_b_proj.weight": w_kvb,
        ap + "linear_gate.weight": w_lg,
        ap + "o_proj.weight": w_o,
        ap + "learnable_sink_param": sinks,
        ap + "post_proj_norm.weight": o_norm,
    }
    # Also copy compressed indexer tensors verbatim for sparse/all layers
    for k in reader.keys_with_prefix(ap + "compressed_indexer."):
        bb[k] = reader.get_raw(k).contiguous()

    # Move compute weights to MPS
    w_qa_d = w_qa.to(device)
    w_qa_nd = w_qa_n.to(device)
    w_qb_d = w_qb.to(device)
    w_kva_d = w_kva.to(device)
    w_kva_nd = w_kva_n.to(device)
    w_kvb_d = w_kvb.to(device).view(n_heads, nope + v_dim, kv_lora)
    w_k_nope_d = w_kvb_d[:, :nope, :].contiguous()
    w_v_d = w_kvb_d[:, nope:, :].contiguous()
    w_lg_d = w_lg.to(device)
    w_o_d = w_o.to(device)
    sinks_d = sinks.to(device)

    # Adjacent-pair RoPE tables for positions 0..T-1
    pairs = rope_d // 2
    freqs = 1.0 / (theta ** (torch.arange(pairs, device=device, dtype=torch.float32) / float(pairs)))
    pos = torch.arange(T, device=device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)  # [T, pairs]
    cos_q = torch.cos(ang).view(1, 1, T, pairs)
    sin_q = torch.sin(ang).view(1, 1, T, pairs)
    cos_k = torch.cos(ang).view(1, T, pairs)
    sin_k = torch.sin(ang).view(1, T, pairs)

    # Causal (+ sliding window if T > win) attention mask
    q_idx = torch.arange(T, device=device)[:, None]
    k_idx = torch.arange(T, device=device)[None, :]
    allowed = k_idx <= q_idx
    if is_sliding and T > win:
        allowed = allowed & ((q_idx - k_idx) < win)
    attn_mask = torch.where(allowed, torch.zeros((T, T), device=device), torch.full((T, T), float("-inf"), device=device))

    out_cpu = torch.empty((B, T, H), dtype=torch.bfloat16)
    for b0 in range(0, B, micro_batch):
        b1 = min(B, b0 + micro_batch)
        mb = b1 - b0
        xb = h_norm_cpu[b0:b1].to(device)  # [mb, T, H] bf16

        qa = rms_norm(F.linear(xb, w_qa_d), w_qa_nd, eps)
        qb = F.linear(qa, w_qb_d).view(mb, T, n_heads, nope + rope_d).transpose(1, 2)  # [mb, nh, T, 256]
        q_nope = qb[..., :nope]
        q_rope = _apply_adjacent_rope(qb[..., nope:], cos_q, sin_q)

        # Absorb w_k_nope into q_nope -> q_lat [mb, nh, T, 512]
        q_lat = torch.einsum("bhtd,hdl->bhtl", q_nope.float(), w_k_nope_d.float()).to(torch.bfloat16)

        kva = F.linear(xb, w_kva_d)  # [mb, T, 576]
        kv_lat = rms_norm(kva[..., :kv_lora], w_kva_nd, eps)  # [mb, T, 512]
        k_rope = _apply_adjacent_rope(kva[..., kv_lora:], cos_k, sin_k)  # [mb, T, 64]

        # Scores: (q_lat @ kv_lat^T + q_rope @ k_rope^T) * 0.0625
        scores = (
            torch.einsum("bhtl,bsl->bhts", q_lat.float(), kv_lat.float())
            + torch.einsum("bhtr,bsr->bhts", q_rope.float(), k_rope.float())
        ) * MLA_SCORE_SCALE
        scores = scores + attn_mask.view(1, 1, T, T)

        # Softmax with learnable sink logit per head (zero value contribution)
        sink_col = sinks_d.view(1, n_heads, 1, 1).expand(mb, n_heads, T, 1)
        scores_ext = torch.cat([scores, sink_col], dim=-1)
        probs = torch.softmax(scores_ext, dim=-1)[..., :-1]  # [mb, nh, T, T]

        # Weighted sum of latent kv -> project through w_v ([nh, v_dim, kv_lora])
        ctx_lat = torch.einsum("bhts,bsl->bhtl", probs, kv_lat.float()).to(torch.bfloat16)
        ctx_v = torch.einsum("bhtl,hvl->bhtv", ctx_lat.float(), w_v_d.float()).to(torch.bfloat16)
        ctx_flat = ctx_v.transpose(1, 2).reshape(mb, T, n_heads * v_dim)

        # Elementwise sigmoid gate
        gate = torch.sigmoid(F.linear(xb, w_lg_d).float())
        gated = (ctx_flat.float() * gate).to(torch.bfloat16)
        out_cpu[b0:b1] = F.linear(gated, w_o_d).cpu()
        del xb, qa, qb, q_nope, q_rope, q_lat, kva, kv_lat, k_rope, scores, scores_ext, probs, ctx_lat, ctx_v, ctx_flat, gate, gated

    del w_qa_d, w_qa_nd, w_qb_d, w_kva_d, w_kva_nd, w_kvb_d, w_k_nope_d, w_v_d, w_lg_d, w_o_d, sinks_d
    return out_cpu, bb


@torch.no_grad()
def route_hy41(
    h_flat: torch.Tensor,
    gate_w: torch.Tensor,
    bias: torch.Tensor,
    tc: dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Hy4.1 sigmoid top-16 router with bias selection + topk normalization + scaling factor."""
    top_k = int(tc["num_experts_per_tok"])
    scale = float(tc["routed_scaling_factor"])
    logits = F.linear(h_flat.float(), gate_w.float())
    scores = torch.sigmoid(logits)
    sel = scores + bias.float().unsqueeze(0)
    _, picks = torch.topk(sel, k=top_k, dim=-1, largest=True, sorted=True)
    wts = torch.gather(scores, dim=-1, index=picks)
    wts = (wts / (wts.sum(dim=-1, keepdim=True) + 1e-20)) * scale
    return picks, wts
