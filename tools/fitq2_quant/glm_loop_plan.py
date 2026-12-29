"""GLM-5.4 (glm_loop) Hessian I/O, network-safe BF16 tensor reader, mixed-BPW plan, and streaming FITQ 2.0 shards."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .bridge import ROTATION, V2_CODES, LinearRecord, v2_code_name
from .container import Fitq2ContainerWriter
from .container_io import (
    A8_BLOCK_DEFAULT,
    INDEX,
    MANIFEST,
    SNAPSHOT,
    _atomic_write_bytes,
    _fsync_dir,
    config_document,
    copy_model_support_files,
    manifest_bytes,
    weights_sha256,
    write_aligned_shard,
)
from .qwen4_plan import (
    adaptive_eb_shrink_hessians,
    allocate_expert_codes,
    compute_swiglu_scales,
    load_h_bin_path,
    shrink_moe_down_hessians,
    trace_normalize_hessian,
)


GLM_LOOP_NAMES: Dict[str, str] = {
    "embedding": "model.language_model.embed_tokens.weight",
    "experts": "model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
    "head": "lm_head.weight",
    "layers": "model.language_model.layers.{layer}",
}

_ST_DTYPE_INFO: Dict[str, Tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "U8": (torch.uint8, 1),
    "I8": (torch.int8, 1),
    "U16": (torch.uint16, 2),
    "I16": (torch.int16, 2),
    "U32": (torch.uint32, 4),
    "I32": (torch.int32, 4),
    "U64": (torch.uint64, 8),
    "I64": (torch.int64, 8),
    "BOOL": (torch.bool, 1),
}


class SafeShardReader:
    """Network-mount-safe safetensors reader using plain file read() (no mmap SIGBUS over SMB/NFS)."""

    def __init__(self, model_dir: Path, weight_map: Mapping[str, str]) -> None:
        self.model_dir = Path(model_dir)
        self.weight_map = weight_map
        self._headers: Dict[str, Tuple[int, Dict[str, Any]]] = {}

    def _get_header(self, shard_name: str) -> Tuple[int, Dict[str, Any]]:
        hit = self._headers.get(shard_name)
        if hit is not None:
            return hit
        path = self.model_dir / shard_name
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        val = (8 + int(hdr_len), hdr)
        self._headers[shard_name] = val
        return val

    def read_tensors_for_keys(self, keys: Sequence[str]) -> Dict[str, torch.Tensor]:
        """Read a batch of keys grouped by shard in ascending file offset order."""
        by_shard: Dict[str, List[str]] = {}
        for k in keys:
            by_shard.setdefault(self.weight_map[k], []).append(k)
        out: Dict[str, torch.Tensor] = {}
        for shard_name, skeys in sorted(by_shard.items()):
            base, hdr = self._get_header(shard_name)
            items = [(int(hdr[k]["data_offsets"][0]), int(hdr[k]["data_offsets"][1]), k) for k in skeys]
            items.sort()
            path = self.model_dir / shard_name
            with open(path, "rb") as f:
                for off0, off1, k in items:
                    meta = hdr[k]
                    dt_str = meta["dtype"]
                    shape = [int(d) for d in meta["shape"]]
                    tdtype, elem_b = _ST_DTYPE_INFO[dt_str]
                    nbytes = off1 - off0
                    expected = int(math.prod(shape)) * elem_b if shape else elem_b
                    if nbytes != expected:
                        raise IOError(f"{k}: byte len {nbytes} != expected {expected}")
                    f.seek(base + off0)
                    buf = bytearray(nbytes)
                    mv = memoryview(buf)
                    got = 0
                    while got < nbytes:
                        n = f.readinto(mv[got:])
                        if not n:
                            raise EOFError(f"Short read for {k} in {shard_name}: {got}/{nbytes}")
                        got += n
                    t = torch.frombuffer(buf, dtype=tdtype).reshape(shape).clone()
                    out[k] = t
        return out


# ---------------------------------------------------------------------------- Hessian I/O (TFEXL3H1 & TFGLHD32)
def load_glm_h1(hess_dir: Optional[Path], fname: str, expected_k: int) -> Optional[np.ndarray]:
    if hess_dir is None:
        return None
    return load_h_bin_path(hess_dir / fname, expected_k)


def _read_tfglhd32(path: Path) -> Tuple[int, int, Dict[int, Tuple[int, np.ndarray]]]:
    """Read one rank's TFGLHD32 file -> (layer, dim, {expert_id: (count, H_f32)})."""
    out: Dict[int, Tuple[int, np.ndarray]] = {}
    with open(path, "rb") as f:
        hdr = f.read(24)
        if len(hdr) < 24 or hdr[:8] != b"TFGLHD32":
            raise ValueError(f"Bad TFGLHD32 header in {path}")
        layer, _rank, dim, n_owned = struct.unpack_from("<IIII", hdr, 8)
        mat_bytes = int(dim) * int(dim) * 4
        for _ in range(int(n_owned)):
            ehdr = f.read(12)
            if len(ehdr) < 12:
                raise EOFError(f"Truncated expert header in {path}")
            eid, cnt = struct.unpack_from("<IQ", ehdr, 0)
            raw = f.read(mat_bytes)
            if len(raw) != mat_bytes:
                raise EOFError(f"Truncated matrix for L{layer} E{eid} in {path}")
            mat = np.frombuffer(raw, dtype="<f4").reshape(int(dim), int(dim)).copy()
            out[int(eid)] = (int(cnt), mat)
    return int(layer), int(dim), out


def load_glm_down_hessians(
    hess_dir: Optional[Path],
    layer: int,
    num_experts: int,
    inter: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load paired rank0 + rank1 TFGLHD32 down_proj Hessians -> (H_f64[E, inter, inter], counts[E])."""
    if hess_dir is None:
        return None, None
    p0 = hess_dir / f"layer_{layer:02d}_down_rank0.f32.bin"
    p1 = hess_dir / f"layer_{layer:02d}_down_rank1.f32.bin"
    if not (p0.is_file() and p1.is_file()):
        return None, None
    l0, d0, m0 = _read_tfglhd32(p0)
    l1, d1, m1 = _read_tfglhd32(p1)
    if l0 != layer or l1 != layer or d0 != inter or d1 != inter:
        raise ValueError(f"Mismatched TFGLHD32 header for L{layer}: ({l0},{d0}) / ({l1},{d1})")
    overlap = set(m0.keys()) & set(m1.keys())
    if overlap:
        raise ValueError(f"L{layer}: overlapping experts between rank0 and rank1: {sorted(overlap)[:8]}")
    merged = {**m0, **m1}
    if len(merged) != num_experts:
        missing = sorted(set(range(num_experts)) - set(merged.keys()))
        raise ValueError(f"L{layer}: expected {num_experts} experts, got {len(merged)} (missing {missing[:8]})")
    h_all = np.empty((num_experts, inter, inter), dtype=np.float64)
    counts = np.empty(num_experts, dtype=np.int64)
    for e in range(num_experts):
        cnt, mat = merged[e]
        counts[e] = cnt
        h_all[e] = mat.astype(np.float64)
    return h_all, counts


def _trace_from_tfglhd32(path: Path) -> Dict[int, Tuple[int, float]]:
    """Fast scan of expert (count, mean_diag_trace) from TFGLHD32 without keeping matrices in RAM."""
    out: Dict[int, Tuple[int, float]] = {}
    with open(path, "rb") as f:
        hdr = f.read(24)
        if len(hdr) < 24 or hdr[:8] != b"TFGLHD32":
            raise ValueError(f"Bad TFGLHD32 header in {path}")
        _layer, _rank, dim, n_owned = struct.unpack_from("<IIII", hdr, 8)
        d = int(dim)
        mat_bytes = d * d * 4
        for _ in range(int(n_owned)):
            eid, cnt = struct.unpack_from("<IQ", f.read(12), 0)
            raw = f.read(mat_bytes)
            mat = np.frombuffer(raw, dtype="<f4").reshape(d, d)
            tr = float(np.trace(mat, dtype=np.float64)) / float(d)
            out[int(eid)] = (int(cnt), max(tr, 0.0))
    return out


# ---------------------------------------------------------------------------- GLM-5.4 mixed-BPW code plan
def build_glm_loop_code_plan(
    hess_dir: Path,
    *,
    num_layers: int = 78,
    dense_layers: int = 3,
    loop_start: int = 26,
    loop_end: int = 54,
    num_experts: int = 256,
    hidden: int = 6144,
    inter: int = 2048,
    target_bpw: float = 3.0,
    allowed_codes: Sequence[str] = ("fq2p5", "fq3", "fq3p5", "fq4"),
    mtp_layer: int = 78,
    mtp_code: str = "fq3",
    summary_json: Optional[Path] = None,
) -> Tuple[Dict[Tuple[int, int, str], str], Dict[str, Any]]:
    """Compute sensitivity-allocated mixed-BPW plan for GLM-5.4 routed MoE experts."""
    scores: Dict[Tuple[int, int, str], Tuple[float, int]] = {}
    gu_params = 2 * inter * hidden
    dn_params = hidden * inter

    precomputed = None
    if summary_json is not None and summary_json.is_file():
        precomputed = json.loads(summary_json.read_text())
    elif (hess_dir.parent / "hessian_summary.json").is_file():
        precomputed = json.loads((hess_dir.parent / "hessian_summary.json").read_text())

    for li in range(dense_layers, num_layers):
        # Looped middle layers execute twice per token -> highest sensitivity multiplier.
        if loop_start <= li < loop_end:
            depth_w = 1.45
        elif li < dense_layers + 3 or li >= num_layers - 3:
            depth_w = 1.35
        elif li < dense_layers + 6 or li >= num_layers - 6:
            depth_w = 1.15
        else:
            depth_w = 1.0

        if precomputed is not None and str(li) in precomputed.get("down", {}):
            dn_raw = precomputed["down"][str(li)]
            dn_info = {int(k): (int(v[0]), max(float(v[1]), 0.0)) for k, v in dn_raw.items()}
            pos_cnts = [c for c, _ in dn_info.values() if c > 0]
            med_cnt = max(float(np.median(pos_cnts)) if pos_cnts else 1.0, 1.0)
            pos_trs = [t for _, t in dn_info.values() if t > 0.0]
            med_tr_dn = max(float(np.median(pos_trs)) if pos_trs else 1.0, 1e-30)
        else:
            p0 = hess_dir / f"layer_{li:02d}_down_rank0.f32.bin"
            p1 = hess_dir / f"layer_{li:02d}_down_rank1.f32.bin"
            if p0.is_file() and p1.is_file():
                dn_info = {**_trace_from_tfglhd32(p0), **_trace_from_tfglhd32(p1)}
                pos_cnts = [c for c, _ in dn_info.values() if c > 0]
                med_cnt = max(float(np.median(pos_cnts)) if pos_cnts else 1.0, 1.0)
                pos_trs = [t for _, t in dn_info.values() if t > 0.0]
                med_tr_dn = max(float(np.median(pos_trs)) if pos_trs else 1.0, 1e-30)
            else:
                dn_info = None
                med_cnt = 1.0
                med_tr_dn = 1.0

        for e in range(num_experts):
            if dn_info is not None and e in dn_info:
                cnt, tr_dn = dn_info[e]
                cnt_f = ((float(cnt) + 1.0) / med_cnt) ** 0.25
                rel_tr_dn = max(tr_dn / med_tr_dn, 1e-3)
            else:
                cnt_f, rel_tr_dn = 1.0, 1.0
            # Normalize traces per layer so depth variance growth (~1e-8 -> 5e-2) never starves early layers.
            s_gu = depth_w * cnt_f * 0.90
            s_dn = depth_w * cnt_f * (rel_tr_dn ** 0.20) * 1.25
            scores[(li, e, "gu")] = (s_gu, gu_params)
            scores[(li, e, "down")] = (s_dn, dn_params)

    plan = allocate_expert_codes(scores, allowed_codes, target_bpw)

    # MTP Layer 78 routed experts: uniform mtp_code
    mc = v2_code_name(mtp_code)
    for e in range(num_experts):
        plan[(mtp_layer, e, "gu")] = mc
        plan[(mtp_layer, e, "down")] = mc

    hist: Dict[str, int] = {}
    tot_bits = 0.0
    tot_params = 0
    reg_bits: Dict[str, float] = {"early": 0.0, "loop": 0.0, "late": 0.0, "other": 0.0}
    reg_params: Dict[str, int] = {"early": 0, "loop": 0, "late": 0, "other": 0}
    for (li, e, part), code in plan.items():
        hist[code] = hist.get(code, 0) + 1
        np_cnt = gu_params if part == "gu" else dn_params
        b = float(V2_CODES[code]["bits"])
        tot_bits += b * np_cnt
        tot_params += np_cnt
        if li < num_layers:
            if loop_start <= li < loop_end:
                rk = "loop"
            elif li < dense_layers + 3:
                rk = "early"
            elif li >= num_layers - 3:
                rk = "late"
            else:
                rk = "other"
            reg_bits[rk] += b * np_cnt
            reg_params[rk] += np_cnt

    summary = {
        "target_bpw": target_bpw,
        "effective_expert_bpw": round(tot_bits / max(tot_params, 1), 4),
        "early_boundary_bpw": round(reg_bits["early"] / max(reg_params["early"], 1), 4),
        "loop_region_bpw": round(reg_bits["loop"] / max(reg_params["loop"], 1), 4),
        "late_boundary_bpw": round(reg_bits["late"] / max(reg_params["late"], 1), 4),
        "non_loop_bpw": round(reg_bits["other"] / max(reg_params["other"], 1), 4),
        "code_histogram": dict(sorted(hist.items())),
        "mtp_code": mc,
    }
    return plan, summary


def save_code_plan(path: Path, plan: Mapping[Tuple[int, int, str], str], summary: Mapping[str, Any]) -> None:
    doc = {
        "summary": dict(summary),
        "plan": {f"{li}:{e}:{part}": code for (li, e, part), code in sorted(plan.items())},
    }
    _atomic_write_bytes(path, (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def load_code_plan(path: Path) -> Tuple[Dict[Tuple[int, int, str], str], Dict[str, Any]]:
    doc = json.loads(path.read_text())
    plan: Dict[Tuple[int, int, str], str] = {}
    for k, code in doc["plan"].items():
        li_s, e_s, part = k.split(":")
        plan[(int(li_s), int(e_s), part)] = str(code)
    return plan, dict(doc.get("summary") or {})


# ---------------------------------------------------------------------------- Streaming per-unit FITQ 2.0 shards
def write_unit_shards(
    writer: Fitq2ContainerWriter,
    shards_dir: Path,
    unit_id: str,
    *,
    max_shard_bytes: int = 4096 * 1024 * 1024,
    extra_stats: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Write one work unit's records as aligned FITQ 2.0 shard(s) + metadata JSON directly into shards_dir."""
    shards_dir.mkdir(parents=True, exist_ok=True)
    planned = writer._plan_shards(max_shard_bytes)
    unit_shards: List[Dict[str, Any]] = []
    tensors_doc: Dict[str, Dict[str, Any]] = {}
    tensor_sha256: Dict[str, str] = {}
    part_to_local_shard: Dict[str, int] = {}
    total_payload_bytes = 0

    for si, (grp, recs) in enumerate(planned):
        fname = f"{unit_id}.s{si:02d}.safetensors"
        tmp_path = shards_dir / (fname + ".tmp")
        final_path = shards_dir / fname
        nbytes, doff, shard_sha = write_aligned_shard(tmp_path, recs)
        os.replace(tmp_path, final_path)
        unit_shards.append({
            "local_file": fname,
            "bytes": int(nbytes),
            "data_offset": int(doff),
            "sha256": shard_sha,
            "group": grp,
        })
        for r in recs:
            rec_entry = deepcopy(r.record)
            rec_entry["local_shard"] = si
            tensors_doc[r.name] = rec_entry
            part_by_field = {p.field: p for p in r.parts}
            th = hashlib.sha256()
            for field in sorted(part_by_field):
                part = part_by_field[field]
                th.update(part.data)
                part_to_local_shard[part.st_name] = si
                total_payload_bytes += len(part.data)
                part.data = b""
            tensor_sha256[r.name] = th.hexdigest()

    meta_doc = {
        "unit_id": unit_id,
        "shards": unit_shards,
        "tensors": tensors_doc,
        "tensor_sha256": tensor_sha256,
        "part_to_local_shard": part_to_local_shard,
        "total_payload_bytes": int(total_payload_bytes),
        "stats": dict(extra_stats or {}),
    }
    meta_path = shards_dir / f"{unit_id}.meta.json"
    _atomic_write_bytes(meta_path, (json.dumps(meta_doc, sort_keys=True) + "\n").encode("utf-8"))
    return meta_doc


def finalize_streamed_container(
    out_dir: Path,
    shards_dir: Path,
    *,
    source_config: Mapping[str, Any],
    support_files_dir: Path,
    expected_units: Sequence[str],
    code_plan_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble all streamed unit shards in out_dir into a spec-conformant FITQ 2.0 container."""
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

    # Count total shards across all units
    total_shards = sum(len(um["shards"]) for um in unit_metas)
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
            shards_meta.append({
                "file": final_fname,
                "bytes": int(sm["bytes"]),
                "data_offset": int(sm["data_offset"]),
                "sha256": str(sm["sha256"]),
                "group": str(sm["group"]),
            })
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

    cfg_doc = config_document(source_config)
    cfg_bytes = (json.dumps(cfg_doc, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    csha = hashlib.sha256(cfg_bytes).hexdigest()
    w_sha = weights_sha256(tensor_sha256, tensors_doc)

    meta_doc: Dict[str, Any] = {
        "snapshot": SNAPSHOT,
        "partial": None,
        "names": dict(GLM_LOOP_NAMES),
        "shards": shards_meta,
        "tensor_sha256": tensor_sha256,
        "weights_sha256": w_sha,
        "a8_block_size": A8_BLOCK_DEFAULT,
        "model": {
            "model_type": str(source_config.get("model_type", "glm_loop")),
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
    copy_model_support_files(support_files_dir, out_dir)
    _atomic_write_bytes(
        out_dir / "conversion_stats.json",
        (
            json.dumps(
                {
                    "weights_sha256": w_sha,
                    "records": len(tensors_doc),
                    "shards": len(shards_meta),
                    "total_payload_bytes": total_payload_bytes,
                    "code_plan": dict(code_plan_summary or {}),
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


def extract_layer_index(key: str) -> int:
    if key.startswith("model.language_model.layers."):
        rest = key[len("model.language_model.layers.") :]
        dot = rest.find(".")
        if dot > 0 and rest[:dot].isdigit():
            return int(rest[:dot])
    return -1


def partition_unit_keys(weight_map: Mapping[str, str], total_layers: int = 79) -> Dict[str, List[str]]:
    units: Dict[str, List[str]] = {"globals": []}
    for li in range(total_layers):
        units[f"layer_{li:02d}"] = []
    for k in sorted(weight_map.keys()):
        li = extract_layer_index(k)
        if 0 <= li < total_layers:
            units[f"layer_{li:02d}"].append(k)
        else:
            units["globals"].append(k)
    return units


def unit_shards_ready(bf16_dir: Path, weight_map: Mapping[str, str], keys: Sequence[str]) -> bool:
    return all((bf16_dir / sh).exists() for sh in {weight_map[k] for k in keys})


def try_claim_lock(locks_dir: Path, unit_id: str, worker_id: str) -> Optional[Path]:
    locks_dir.mkdir(parents=True, exist_ok=True)
    lp = locks_dir / f"{unit_id}.lock"
    try:
        os.mkdir(lp)
    except FileExistsError:
        return None
    (lp / "owner.txt").write_text(f"{worker_id} pid={os.getpid()}\n")
    return lp


def release_lock(lp: Optional[Path]) -> None:
    if lp is None:
        return
    try:
        for child in lp.iterdir():
            child.unlink(missing_ok=True)
        lp.rmdir()
    except OSError:
        pass


__all__ = [
    "GLM_LOOP_NAMES",
    "SafeShardReader",
    "adaptive_eb_shrink_hessians",
    "build_glm_loop_code_plan",
    "compute_swiglu_scales",
    "extract_layer_index",
    "finalize_streamed_container",
    "load_code_plan",
    "load_glm_down_hessians",
    "load_glm_h1",
    "partition_unit_keys",
    "release_lock",
    "save_code_plan",
    "shrink_moe_down_hessians",
    "trace_normalize_hessian",
    "try_claim_lock",
    "unit_shards_ready",
    "write_unit_shards",
]
