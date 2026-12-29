#!/usr/bin/env python3
"""Assemble a signed FITQ 2.0 Hy4.1-flash checkpoint with MLX-affine (4/6/8-bit)
backbone + Engram shards hardlinked from an EXL3-dense checkpoint and FITQ 2.0
routed expert shards hardlinked (or copied) from a FITQ 2.0 checkpoint.

Writes canonical compact JSON `fitq_manifest.json` (no trailing newline) with
verified shard SHA-256, `tensor_sha256`, `weights_sha256`, and `signature`, plus
`model.safetensors.index.json` and `config.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import time
from pathlib import Path


LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def parse_safetensors_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def hash_file_and_tensors(path: Path) -> tuple[int, int, str, dict[str, tuple[str, list[int], str]]]:
    """Single sequential pass over a safetensors shard: returns (file_bytes, data_offset, file_sha256, {tname: (dtype, shape, sha256)})."""
    fsize = path.stat().st_size
    data_offset, hdr = parse_safetensors_header(path)
    entries = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        off0, off1 = v["data_offsets"]
        entries.append((off0, off1, k, v["dtype"], v["shape"]))
    entries.sort(key=lambda x: x[0])

    fhash = hashlib.sha256()
    t_hashes: dict[str, tuple[str, list[int], str]] = {}
    with path.open("rb") as f:
        # Hash header prefix
        hdr_bytes = f.read(data_offset)
        fhash.update(hdr_bytes)
        pos = 0
        for off0, off1, k, dtype, shape in entries:
            if off0 > pos:
                gap = f.read(off0 - pos)
                fhash.update(gap)
                pos = off0
            th = hashlib.sha256()
            rem = off1 - off0
            while rem > 0:
                chunk = f.read(min(rem, 16 * 1024 * 1024))
                if not chunk:
                    raise RuntimeError(f"Short read in {path} for {k}")
                fhash.update(chunk)
                th.update(chunk)
                rem -= len(chunk)
            pos = off1
            t_hashes[k] = (dtype, shape, th.hexdigest())
        while True:
            tail = f.read(16 * 1024 * 1024)
            if not tail:
                break
            fhash.update(tail)
    return fsize, data_offset, fhash.hexdigest(), t_hashes


def shard_group(fname: str) -> str:
    if fname == "backbone-dfly.safetensors":
        return "dfly"
    if fname == "backbone-vision.safetensors":
        return "vision"
    if fname.startswith("engram-"):
        return "engram"
    return "core"


def tensor_layer_and_role(name: str, group: str) -> tuple[int, str]:
    if group == "dfly" or name.startswith("model.dfly_layers."):
        return -1, "dfly"
    if group == "vision" or name.startswith("vit."):
        return -1, "vision"
    if name.startswith("lm_head."):
        return -1, "head"
    m = LAYER_RE.match(name)
    layer = int(m.group(1)) if m else -1
    if ".engram_layer." in name:
        return layer, "engram"
    return layer, "native"


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_weights_sha256(tensor_sha256: dict[str, str], tensors: dict[str, dict]) -> str:
    """Matches zig/src/core/fitq2.zig:weightsSha256 byte for byte."""
    ts_str = canonical_json(tensor_sha256)
    h = hashlib.sha256()
    h.update(b'{"tensor_sha256":')
    h.update(ts_str.encode("utf-8"))
    h.update(b',"tensors":{')
    for ti, k in enumerate(sorted(tensors.keys())):
        if ti > 0:
            h.update(b",")
        h.update(canonical_json(k).encode("utf-8"))
        h.update(b":{")
        rec = tensors[k]
        first = True
        for rk in sorted(rec.keys()):
            if rk in ("parts", "shard"):
                continue
            if not first:
                h.update(b",")
            first = False
            rv = rec[rk]
            if rk == "unit" and isinstance(rv, (int, float)) and not isinstance(rv, bool):
                u32 = struct.unpack("<I", struct.pack("<f", float(rv)))[0]
                h.update(f'"unit":"{u32:08x}"'.encode("utf-8"))
            else:
                h.update(canonical_json(rk).encode("utf-8"))
                h.update(b":")
                h.update(canonical_json(rv).encode("utf-8"))
        h.update(b"}")
    h.update(b"}}")
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq-src", required=True, help="Source Hy4.1-flash-FITQ2-3.0bpw dir (or dir with fitq_manifest.json + expert shards)")
    ap.add_argument("--dense-src", required=True, help="Source EXL3 dense{bits}bpw dir holding quantized backbone + engram + dfly + vision shards")
    ap.add_argument("--dst", required=True, help="Destination FITQ 2.0 dense{bits}bpw directory")
    ap.add_argument("--bits", type=int, required=True, choices=[4, 6, 8])
    args = ap.parse_args()

    t0 = time.perf_counter()
    fitq_src = Path(args.fitq_src)
    dense_src = Path(args.dense_src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    src_manifest = json.loads((fitq_src / "fitq_manifest.json").read_text())
    src_shards = src_manifest["meta"]["shards"]
    src_tensors = src_manifest["tensors"]
    src_tsha = src_manifest["meta"]["tensor_sha256"]

    # 1. Gather non-expert shards from dense_src
    dense_index = json.loads((dense_src / "model.safetensors.index.json").read_text())
    dense_wmap: dict[str, str] = dense_index["weight_map"]
    non_expert_files = sorted({fn for fn in dense_wmap.values() if not fn.startswith("experts-")})

    new_shards: list[dict] = []
    new_tensors: dict[str, dict] = {}
    new_tsha: dict[str, str] = {}
    new_wmap: dict[str, str] = {}

    print(f"Linking and hashing {len(non_expert_files)} dense/engram/dfly/vision shards from {dense_src}...", flush=True)
    for fn in non_expert_files:
        sp = dense_src / fn
        dp = dst / fn
        link_or_copy(sp, dp)
        shard_idx = len(new_shards)
        grp = shard_group(fn)
        fsize, doff, fsha, t_hashes = hash_file_and_tensors(dp)
        new_shards.append({
            "bytes": fsize,
            "data_offset": doff,
            "file": fn,
            "group": grp,
            "sha256": fsha,
        })
        for tname, (dtype, shape, tsha) in t_hashes.items():
            layer, role = tensor_layer_and_role(tname, grp)
            new_tensors[tname] = {
                "dtype": dtype,
                "kind": "exact",
                "layer": layer,
                "parts": {"data": tname},
                "role": role,
                "shape": shape,
                "shard": shard_idx,
            }
            new_tsha[tname] = tsha
            new_wmap[tname] = fn

    # 2. Link FITQ 2.0 expert shards verbatim and reuse their manifest metadata + hashes
    old_to_new_shard: dict[int, int] = {}
    for old_idx, sh in enumerate(src_shards):
        if sh["group"] != "experts":
            continue
        fn = sh["file"]
        sp = fitq_src / fn
        if not sp.exists():
            raise FileNotFoundError(f"Missing FITQ expert shard: {sp}")
        dp = dst / fn
        link_or_copy(sp, dp)
        new_idx = len(new_shards)
        old_to_new_shard[old_idx] = new_idx
        new_shards.append(dict(sh))
        # Add safetensors part names to model.safetensors.index.json as well
        _, hdr = parse_safetensors_header(dp)
        for k in hdr.keys():
            if k != "__metadata__":
                new_wmap[k] = fn

    expert_rec_count = 0
    for tname, rec in src_tensors.items():
        old_sh = rec.get("shard")
        if old_sh in old_to_new_shard:
            rec_copy = dict(rec)
            rec_copy["shard"] = old_to_new_shard[old_sh]
            new_tensors[tname] = rec_copy
            new_tsha[tname] = src_tsha[tname]
            expert_rec_count += 1

    print(f"Linked {len(old_to_new_shard)} FITQ expert shards ({expert_rec_count:,} packed/signs records).", flush=True)

    # 3. Copy tokenizer / template metadata files
    for meta in ("LICENSE", "chat_template.jinja", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        sp = dense_src / meta
        if sp.exists():
            shutil.copy2(sp, dst / meta)

    # 4. Write config.json with BOTH FITQ 2.0 quantization_config AND MLX affine quantization
    cfg = json.loads((fitq_src / "config.json").read_text())
    cfg["quantization"] = {"bits": args.bits, "group_size": 64, "mode": "affine"}
    qcfg = dict(cfg.get("quantization_config") or {})
    qcfg["quant_method"] = "fitq"
    qcfg["manifest"] = "fitq_manifest.json"
    qcfg["tile_order"] = "input_major"
    qcfg["backbone_dtype"] = f"mlx_affine_{args.bits}bit_g64"
    qcfg["engram_dtype"] = f"mlx_affine_{args.bits}bit_g32"
    cfg["quantization_config"] = qcfg
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"]["quantization_config"] = qcfg
    cfg_bytes = (json.dumps(cfg, indent=2) + "\n").encode("utf-8")
    (dst / "config.json").write_bytes(cfg_bytes)
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()

    # 5. Write model.safetensors.index.json (used by engram_pack.locateAffineTable)
    total_size = sum(sh["bytes"] for sh in new_shards)
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_wmap}, indent=2, sort_keys=True) + "\n"
    )

    # 6. Compute weights_sha256 and canonical signed fitq_manifest.json (no trailing newline!)
    weights_sha = compute_weights_sha256(new_tsha, new_tensors)
    z64 = "0" * 64
    manifest = {
        "format": "FITQ",
        "meta": {
            "a8_block_size": src_manifest["meta"].get("a8_block_size", 128),
            "model": {
                "config_sha256": cfg_sha,
                "model_type": "hy_v4_flash",
            },
            "names": src_manifest["meta"]["names"],
            "partial": None,
            "shards": new_shards,
            "signature": z64,
            "snapshot": src_manifest["meta"].get("snapshot", "2.0-dev"),
            "tensor_sha256": new_tsha,
            "weights_sha256": weights_sha,
        },
        "tensors": new_tensors,
        "tile_order": "input_major",
        "version": 2,
    }
    unsigned_text = canonical_json(manifest)
    sig_hex = hashlib.sha256(unsigned_text.encode("utf-8")).hexdigest()
    needle = f'"signature":"{z64}"'
    assert unsigned_text.count(needle) == 1
    signed_text = unsigned_text.replace(needle, f'"signature":"{sig_hex}"', 1)
    (dst / "fitq_manifest.json").write_bytes(signed_text.encode("utf-8"))

    dt = time.perf_counter() - t0
    print(f"DONE FITQ 2.0 + {args.bits}-bit backbone -> {dst} ({len(new_shards)} shards, {len(new_tensors):,} records, {total_size/1024**3:.2f} GiB logical) in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
