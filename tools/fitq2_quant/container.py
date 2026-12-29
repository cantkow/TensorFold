"""Spec-conformant FITQ 2.0 safetensors container writer (FORMAT_2_DEV.md)."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .bridge import (
    ROTATION,
    V2_CODES,
    LinearRecord,
    sign_in_record_name,
    unit_value,
    unpack_signs,
    v2_code_name,
)
from .container_io import (
    A8_BLOCK_DEFAULT,
    ALIGN,
    INDEX,
    MANIFEST,
    QUANTIZATION_CONFIG,
    SHARD_ALIGN,
    SHARD_METADATA,
    SNAPSHOT,
    TILE_ORDER,
    _PendingPart,
    _PendingRecord,
    _atomic_write_bytes,
    _check_s_row_normal_f32,
    _exact_to_bytes_dtype_shape,
    _fsync_dir,
    config_document,
    copy_model_support_files,
    manifest_bytes,
    verify_dead_outputs,
    weights_sha256,
    write_aligned_shard,
)


class Fitq2ContainerWriter:
    """Standalone FITQ 2.0 safetensors container writer conforming to FORMAT_2_DEV.md."""

    _write_shard = staticmethod(write_aligned_shard)

    def __init__(self) -> None:
        self._records: Dict[str, _PendingRecord] = {}
        self._signs_data: Dict[str, Tuple[int, int, bytes, str, int]] = {}

    def _register_signs(self, sign_name: str, n: int, block: int, raw: bytes, group: str, layer: int) -> None:
        existing = self._signs_data.get(sign_name)
        if existing is not None:
            ex_n, ex_b, ex_raw, _, _ = existing
            if ex_n != n or ex_b != block or ex_raw != raw:
                raise ValueError(
                    f"shared sign_in record {sign_name!r} mismatch: existing (n={ex_n}, block={ex_b}) "
                    f"differs from new (n={n}, block={block}) or has different sign bits"
                )
            return
        if sign_name in self._records:
            raise ValueError(f"sign record name {sign_name!r} collides with an existing tensor record")
        self._signs_data[sign_name] = (n, block, raw, group, layer)
        nw = (n + 31) // 32
        st_name = f"{sign_name}.signs"
        rec = {
            "kind": "signs",
            "layer": int(layer),
            "role": "signs",
            "shape": [int(n)],
            "n": int(n),
            "block": int(block),
            "parts": {"bits": st_name},
        }
        self._records[sign_name] = _PendingRecord(
            name=sign_name,
            record=rec,
            parts=[_PendingPart(st_name, "bits", "U32", [nw], raw)],
            group=group,
            layer=int(layer),
        )

    def add_linear(
        self,
        name: str,
        record: LinearRecord,
        *,
        layer: int,
        role: str = "core",
        sign_in_name: Optional[str] = None,
        rot_in: int = ROTATION,
        rot_out: int = ROTATION,
        group: Optional[str] = None,
    ) -> None:
        """Add one FITQ 2.0 encoded LinearRecord with fail-closed validation."""
        if name in self._records:
            raise ValueError(f"duplicate record {name!r}")
        code_name = v2_code_name(record.code)
        n, k = int(record.shape[0]), int(record.shape[1])
        if n <= 0 or k <= 0 or n % 16 != 0 or k % 16 != 0:
            raise ValueError(f"{name}: shape {(n, k)} must have positive 16-aligned dimensions")
        for side, dim in (("rot_in", rot_in), ("rot_out", rot_out)):
            if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1 or (dim & (dim - 1)) != 0:
                raise ValueError(f"{name}: {side}={dim!r} must be a power of 2 >= 1")
        if k % rot_in != 0 or n % rot_out != 0:
            raise ValueError(f"{name}: shape {(n, k)} not divisible by rot=({rot_in}, {rot_out})")

        if record.dead_outputs:
            verify_dead_outputs(record, rot_in=rot_in, rot_out=rot_out)

        grp = group if group is not None else ("experts" if role == "expert" else "core")
        s_row_np = _check_s_row_normal_f32(np.asarray(record.s_row), n, label=f"{name}.s_row")
        s_row_bytes = s_row_np.tobytes()

        parts_map: Dict[str, str] = {"s_row": f"{name}.s_row"}
        pending_parts: List[_PendingPart] = [
            _PendingPart(f"{name}.s_row", "s_row", "F32", [n], s_row_bytes),
        ]

        if code_name == "plain8":
            if record.q is None or record.streams is not None:
                raise ValueError(f"{name}: plain8 record must provide q and leave streams=None")
            q_np = np.asarray(record.q)
            if q_np.dtype != np.uint8 or tuple(q_np.shape) != (n, k):
                raise ValueError(f"{name}: plain8 q must be uint8 {(n, k)}, got {q_np.dtype} {q_np.shape}")
            q_bytes = np.ascontiguousarray(q_np, dtype=np.uint8).tobytes()
            parts_map["u8"] = f"{name}.q"
            pending_parts.insert(0, _PendingPart(f"{name}.q", "u8", "U8", [n, k], q_bytes))
        else:
            if record.streams is None or record.q is not None:
                raise ValueError(f"{name}: packed {code_name} must provide streams and leave q=None")
            st_np = np.asarray(record.streams)
            if st_np.dtype == np.int32:
                st_np = st_np.view(np.uint32)
            w_tile = V2_CODES[code_name]["words"]
            if st_np.dtype != np.uint32 or tuple(st_np.shape) != (k // 16, n // 16, w_tile):
                raise ValueError(
                    f"{name}: {code_name} streams must be uint32 {(k // 16, n // 16, w_tile)}, "
                    f"got {st_np.dtype} {st_np.shape}"
                )
            st_bytes = np.ascontiguousarray(st_np, dtype="<u4").tobytes()
            parts_map["streams"] = f"{name}.streams"
            pending_parts.insert(
                0,
                _PendingPart(f"{name}.streams", "streams", "U32", [k // 16, n // 16, w_tile], st_bytes),
            )

        if rot_out > 1:
            if record.out_signs is None:
                raise ValueError(f"{name}: out_signs required when rot_out={rot_out} > 1")
            unpack_signs(record.out_signs, n)
            os_np = np.asarray(record.out_signs)
            if os_np.dtype == np.int32:
                os_np = os_np.view(np.uint32)
            nw_out = (n + 31) // 32
            os_bytes = np.ascontiguousarray(os_np, dtype="<u4").reshape(nw_out).tobytes()
            parts_map["out_signs"] = f"{name}.out_signs"
            pending_parts.append(_PendingPart(f"{name}.out_signs", "out_signs", "U32", [nw_out], os_bytes))
        elif record.out_signs is not None:
            raise ValueError(f"{name}: out_signs must be None when rot_out == 1")

        if rot_in > 1:
            if record.sign_in is None:
                raise ValueError(f"{name}: sign_in required when rot_in={rot_in} > 1")
            unpack_signs(record.sign_in, k)
            si_np = np.asarray(record.sign_in)
            if si_np.dtype == np.int32:
                si_np = si_np.view(np.uint32)
            nw_in = (k + 31) // 32
            si_bytes = np.ascontiguousarray(si_np, dtype="<u4").reshape(nw_in).tobytes()
            si_key = sign_in_name if sign_in_name is not None else sign_in_record_name(layer, grp, k)
            self._register_signs(si_key, k, rot_in, si_bytes, grp, layer)
        else:
            if record.sign_in is not None:
                raise ValueError(f"{name}: sign_in must be None when rot_in == 1")
            si_key = None

        if code_name == "plain8":
            rec_doc: Dict[str, Any] = {
                "kind": "plain8",
                "layer": int(layer),
                "role": str(role),
                "shape": [n, k],
                "rot_in": int(rot_in),
                "rot_out": int(rot_out),
                "sign_in": si_key,
                "parts": parts_map,
            }
        else:
            unit_f = unit_value(code_name) if record.unit is None else float(record.unit)
            assert unit_f is not None
            if not (math.isfinite(unit_f) and unit_f > 0.0 and float(np.float32(unit_f)) == unit_f):
                raise ValueError(f"{name}: unit {unit_f!r} is not a positive exact FP32 value")
            rec_doc = {
                "kind": "packed",
                "layer": int(layer),
                "role": str(role),
                "shape": [n, k],
                "code": code_name,
                "effort": str(record.effort),
                "unit": unit_f,
                "rot_in": int(rot_in),
                "rot_out": int(rot_out),
                "sign_in": si_key,
                "tile_order": TILE_ORDER,
                "parts": parts_map,
            }

        self._records[name] = _PendingRecord(
            name=name,
            record=rec_doc,
            parts=pending_parts,
            group=grp,
            layer=int(layer),
        )

    def add_exact(
        self,
        name: str,
        data: Any,
        *,
        layer: int = -1,
        role: str = "native",
        group: str = "native",
    ) -> None:
        """Add an exact (unquantized) tensor record."""
        if name in self._records:
            raise ValueError(f"duplicate record {name!r}")
        raw, st_dt, shape = _exact_to_bytes_dtype_shape(data)
        if not raw:
            raise ValueError(f"{name}: exact tensor cannot be empty")
        rec_doc = {
            "kind": "exact",
            "layer": int(layer),
            "role": str(role),
            "shape": shape,
            "dtype": st_dt,
            "parts": {"data": name},
        }
        self._records[name] = _PendingRecord(
            name=name,
            record=rec_doc,
            parts=[_PendingPart(name, "data", st_dt, shape, raw)],
            group=str(group),
            layer=int(layer),
        )

    def _plan_shards(self, max_shard_bytes: Optional[int]) -> List[Tuple[str, List[_PendingRecord]]]:
        if not self._records:
            raise ValueError("Fitq2ContainerWriter has no records to write")
        ordered = [self._records[k] for k in sorted(self._records)]
        if max_shard_bytes is None:
            groups = sorted({r.group for r in ordered})
            grp_label = groups[0] if len(groups) == 1 else "core"
            return [(grp_label, ordered)]
        if max_shard_bytes <= 0:
            raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")
        by_group: Dict[str, Dict[int, List[_PendingRecord]]] = {}
        for r in ordered:
            by_group.setdefault(r.group, {}).setdefault(r.layer, []).append(r)
        shards: List[Tuple[str, List[_PendingRecord]]] = []
        for grp in sorted(by_group):
            cur: List[_PendingRecord] = []
            cur_bytes = 0
            for lyr in sorted(by_group[grp]):
                unit_recs = by_group[grp][lyr]
                unit_bytes = sum(len(p.data) for r in unit_recs for p in r.parts)
                if unit_bytes > max_shard_bytes:
                    if cur:
                        shards.append((grp, cur))
                        cur, cur_bytes = [], 0
                    for r in unit_recs:
                        r_bytes = sum(len(p.data) for p in r.parts)
                        if cur and cur_bytes + r_bytes > max_shard_bytes:
                            shards.append((grp, cur))
                            cur, cur_bytes = [], 0
                        cur.append(r)
                        cur_bytes += r_bytes
                    continue
                if cur and cur_bytes + unit_bytes > max_shard_bytes:
                    shards.append((grp, cur))
                    cur, cur_bytes = [], 0
                cur.extend(unit_recs)
                cur_bytes += unit_bytes
            if cur:
                shards.append((grp, cur))
        return shards

    def write(
        self,
        output_dir: str | os.PathLike[str],
        *,
        names: Optional[Mapping[str, str]] = None,
        config: Optional[Mapping[str, Any]] = None,
        model_type: Optional[str] = None,
        config_sha256: Optional[str] = None,
        required_features: Optional[Sequence[str]] = None,
        partial: Optional[Dict[str, Any]] = None,
        a8_block_size: Optional[int] = A8_BLOCK_DEFAULT,
        max_shard_bytes: Optional[int] = None,
        overwrite: bool = False,
        support_files_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Write a complete FITQ 2.0 directory atomically with manifest, index, and config."""
        out_path = Path(output_dir)
        resolved_out = out_path.resolve()
        parent = resolved_out.parent
        manifest_path = out_path / MANIFEST
        if out_path.exists():
            if not out_path.is_dir():
                raise FileExistsError(f"output path {out_path} exists and is not a directory")
            if not overwrite:
                if manifest_path.exists() or any(out_path.iterdir()):
                    raise FileExistsError(
                        f"refusing to overwrite existing directory at {out_path} without overwrite=True"
                    )

        default_names = {
            "embedding": "model.embed_tokens.weight",
            "experts": "model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
            "head": "lm_head.weight",
            "layers": "model.layers.{layer}",
        }
        names_doc = dict(default_names if names is None else names)
        if set(names_doc) != {"embedding", "experts", "head", "layers"} or not all(
            isinstance(v, str) and v for v in names_doc.values()
        ):
            raise ValueError("meta.names must map embedding/experts/head/layers to non-empty strings")

        req_feats: List[str] = []
        if required_features is not None:
            req_feats = sorted(set(str(f) for f in required_features))
            if any(not f for f in req_feats):
                raise ValueError("meta.required_features must contain only non-empty strings")

        cfg_doc = config_document(config)
        cfg_bytes = (json.dumps(cfg_doc, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
        model_doc: Optional[Dict[str, str]] = None
        if model_type is not None or config_sha256 is not None:
            mt = model_type
            if mt is None and isinstance(config, Mapping) and isinstance(config.get("model_type"), str):
                mt = config["model_type"]
            if not isinstance(mt, str) or not mt:
                raise ValueError("meta.model requires non-empty model_type when config_sha256 is set")
            csha = hashlib.sha256(cfg_bytes).hexdigest() if config_sha256 is None else str(config_sha256)
            if not re.fullmatch(r"[0-9a-f]{64}", csha):
                raise ValueError(f"meta.model.config_sha256 must be 64 lowercase hex digits, got {csha!r}")
            model_doc = {"model_type": mt, "config_sha256": csha}

        planned = self._plan_shards(max_shard_bytes)
        n_shards = len(planned)
        shard_files = (
            ["model.safetensors"]
            if n_shards == 1
            else [f"model-{i:05d}-of-{n_shards:05d}.safetensors" for i in range(1, n_shards + 1)]
        )

        parent.mkdir(parents=True, exist_ok=True)
        dir_mode = stat.S_IMODE(resolved_out.stat().st_mode) if resolved_out.exists() else 0o755
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{resolved_out.name}.fitq2-stage-", dir=parent))
        os.chmod(stage_dir, dir_mode)

        try:
            shards_meta: List[Dict[str, Any]] = []
            tensors_doc: Dict[str, Dict[str, Any]] = {}
            tensor_sha256: Dict[str, str] = {}
            weight_map: Dict[str, str] = {}
            total_payload_bytes = 0

            for si, ((grp, recs), fname) in enumerate(zip(planned, shard_files)):
                nbytes, doff, shard_sha = write_aligned_shard(stage_dir / fname, recs)
                shards_meta.append({
                    "file": fname,
                    "bytes": nbytes,
                    "data_offset": doff,
                    "sha256": shard_sha,
                    "group": grp,
                })
                for r in recs:
                    rec_entry = deepcopy(r.record)
                    rec_entry["shard"] = si
                    tensors_doc[r.name] = rec_entry
                    part_by_field = {p.field: p for p in r.parts}
                    th = hashlib.sha256()
                    for field in sorted(part_by_field):
                        part = part_by_field[field]
                        th.update(part.data)
                        weight_map[part.st_name] = fname
                        total_payload_bytes += len(part.data)
                        part.data = b""
                    tensor_sha256[r.name] = th.hexdigest()

            w_sha = weights_sha256(tensor_sha256, tensors_doc)
            meta_doc: Dict[str, Any] = {
                "snapshot": SNAPSHOT,
                "partial": partial,
                "names": names_doc,
                "shards": shards_meta,
                "tensor_sha256": tensor_sha256,
                "weights_sha256": w_sha,
                "a8_block_size": a8_block_size,
            }
            if req_feats:
                meta_doc["required_features"] = req_feats
            if model_doc is not None:
                meta_doc["model"] = model_doc

            index_doc = {
                "metadata": {"total_size": total_payload_bytes},
                "weight_map": weight_map,
            }
            _atomic_write_bytes(
                stage_dir / INDEX,
                (json.dumps(index_doc, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8"),
            )
            _atomic_write_bytes(stage_dir / "config.json", cfg_bytes)
            _atomic_write_bytes(stage_dir / MANIFEST, manifest_bytes(meta_doc, tensors_doc))
            if support_files_dir is not None:
                copy_model_support_files(support_files_dir, stage_dir)
            _fsync_dir(stage_dir)

            if not resolved_out.exists():
                os.rename(stage_dir, resolved_out)
            elif not any(resolved_out.iterdir()):
                os.replace(stage_dir, resolved_out)
            else:
                backup_dir = Path(tempfile.mkdtemp(prefix=f".{resolved_out.name}.fitq2-old-", dir=parent))
                os.rmdir(backup_dir)
                os.rename(resolved_out, backup_dir)
                try:
                    os.rename(stage_dir, resolved_out)
                except BaseException:
                    os.rename(backup_dir, resolved_out)
                    raise
                _fsync_dir(parent)
                shutil.rmtree(backup_dir)
            _fsync_dir(parent)
        except BaseException:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        return {
            "output_dir": str(out_path),
            "weights_sha256": w_sha,
            "shards": shards_meta,
            "records": len(tensors_doc),
        }


__all__ = [
    "A8_BLOCK_DEFAULT",
    "ALIGN",
    "INDEX",
    "MANIFEST",
    "QUANTIZATION_CONFIG",
    "SHARD_ALIGN",
    "SHARD_METADATA",
    "SNAPSHOT",
    "TILE_ORDER",
    "Fitq2ContainerWriter",
    "config_document",
    "copy_model_support_files",
    "manifest_bytes",
    "verify_dead_outputs",
    "weights_sha256",
]
