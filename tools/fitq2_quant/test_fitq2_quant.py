#!/usr/bin/env python3
"""End-to-end verification and M5 Ultra throughput benchmark for the native Metal FITQ 2.0 quantizer.

Tests:
  1. Normative FORMAT_2_DEV.md weights_sha256 test vector (single == sharded).
  2. Sign packing/unpacking, dirty-pad refusal, zero-sign refusal, SHA-256 derive_sign_in.
  3. Metal GPU encode + C-ABI CPU decode == independent scalar NumPy/FP64 oracle across all 16 codes.
  4. Synthetic Gaussian/Wishart [128, 128] and [256, 256] quantization relative MSE and
     Hessian-weighted relative MSE <= _MAX_SOURCE_REL_ERR across all 16 codes (fq0p5..fq6, plain8).
  5. Batched quantize_batch_same_H solo vs batched parity (uniform and mixed codes).
  6. Non-finite target overflow (1e20) refusal and large-finite (1e17) exact encode.
  7. Dead-output policy (trellis refusal, plain8 full-dead-block exact zero, isolated-row refusal).
  8. Multi-shard and single-shard Fitq2ContainerWriter alignment, zero-pad, signature,
     weights_sha256 invariance, illegal v1 refusal, and disk round-trip decode.
  9. Apple M5 Ultra tiles/sec throughput benchmark for fq2p5, fq3, fq3p5, fq4, fq6 at keep=512.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.fitq2_quant import (  # noqa: E402
    ALIGN,
    ALL_V2_CODES,
    INDEX,
    MANIFEST,
    PACKED_V2_CODES,
    QUANTIZATION_CONFIG,
    ROTATION,
    SCALE_FLOOR,
    SHARD_ALIGN,
    SHARD_METADATA,
    Fitq2ContainerWriter,
    Fitq2MetalQuantizer,
    LinearRecord,
    decode_matrix_original,
    decode_matrix_rotated,
    derive_sign_in,
    pack_signs,
    sign_in_record_name,
    unpack_signs,
    v2_code_name,
    verify_dead_outputs,
    weights_sha256,
)
from tools.fitq2_quant.quantize_qwen4 import allocate_expert_codes  # noqa: E402
from tools.fitq2_quant.qwen4_plan import (  # noqa: E402
    compute_swiglu_scales,
    shrink_moe_down_hessians,
    trace_normalize_hessian,
)
from tools.fitq2_quant.glm_loop_plan import build_glm_loop_code_plan  # noqa: E402


# Exact tight ~1.5x measured Gaussian/Wishart relative MSE bounds from upstream test_exl3_fitq2.py.
MAX_SOURCE_REL_ERR: dict[str, float] = {
    "fq0p5":  0.87,
    "fq0p75": 0.62,
    "fq1":    0.47,
    "fq1p25": 0.34,
    "fq1p5":  0.24,
    "fq1p75": 0.18,
    "fq2":    0.125,
    "fq2p5":  0.065,
    "fq3":    0.032,
    "fq3p5":  0.016,
    "fq4":    0.008,
    "fq4p5":  0.004,
    "fq5":    0.002,
    "fq5p5":  0.00125,
    "fq6":    0.00055,
    "plain8": 0.00008,
}


def _read_st_header(path: Path) -> tuple[dict, int, int]:
    sz = path.stat().st_size
    with path.open("rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        raw = f.read(hlen)
    return json.loads(raw.decode("utf-8")), 8 + hlen, sz


def test_normative_weights_sha256_vector() -> None:
    tensor_sha = {
        "L0.in.q": "11" * 32,
        "model.layers.0.self_attn.q_proj.weight": "22" * 32,
    }
    tensors_single = {
        "L0.in.q": {
            "kind": "signs", "layer": 0, "role": "signs", "shape": [16],
            "n": 16, "block": 16, "shard": 0, "parts": {"bits": "L0.in.q.signs"},
        },
        "model.layers.0.self_attn.q_proj.weight": {
            "kind": "packed", "layer": 0, "role": "attn", "shape": [16, 16],
            "code": "fq0p5", "effort": "1x", "unit": 0.7529288530349731,
            "rot_in": 16, "rot_out": 1, "sign_in": "L0.in.q",
            "tile_order": "input_major", "shard": 0,
            "parts": {"streams": "s0", "s_row": "r0"},
        },
    }
    tensors_sharded = {
        "L0.in.q": {**tensors_single["L0.in.q"], "shard": 1, "parts": {"bits": "other.signs"}},
        "model.layers.0.self_attn.q_proj.weight": {
            **tensors_single["model.layers.0.self_attn.q_proj.weight"],
            "shard": 3, "parts": {"streams": "s3", "s_row": "r3"},
        },
    }
    want = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
    assert weights_sha256(tensor_sha, tensors_single) == want
    assert weights_sha256(tensor_sha, tensors_sharded) == want
    print("[PASS] normative FORMAT_2_DEV.md weights_sha256 vector")


def test_sign_packing_and_derivation() -> None:
    for n in (16, 32, 48, 128, 130):
        rng = np.random.default_rng(n)
        s = rng.choice([-1.0, 1.0], size=n)
        packed = pack_signs(s)
        assert packed.dtype == np.uint32 and packed.shape == ((n + 31) // 32,)
        if n % 32:
            assert (int(packed[-1]) >> (n % 32)) == 0
        assert np.array_equal(unpack_signs(packed, n), s)

    try:
        unpack_signs(np.array([0xFFFFFFFF], dtype=np.uint32), 16)
        raise AssertionError("expected ValueError for dirty unused sign bits")
    except ValueError:
        pass

    try:
        pack_signs(np.array([1.0, 0.0, -1.0]))
        raise AssertionError("expected ValueError for zero sign")
    except ValueError:
        pass

    s1 = derive_sign_in("L3.in.core.k128", 128, seed=787)
    s2 = derive_sign_in("L3.in.core.k128", 128, seed=787)
    assert np.array_equal(s1, s2) and np.all((s1 == 1.0) | (s1 == -1.0))
    print("[PASS] sign packing, validation, and SHA-256 derivation")


def test_all_16_codes_mse_and_oracle(q: Fitq2MetalQuantizer) -> None:
    print("\n--- Testing all 16 FITQ 2.0 codes on [128, 128] and [256, 256] Gaussian/Wishart ---")
    print(f"{'Code':8s} | {'Shape':9s} | {'RelMSE':10s} | {'H-RelMSE':10s} | {'Bound':9s} | {'SNR dB':7s} | Status")
    print("-" * 74)

    for idx, code in enumerate(ALL_V2_CODES):
        for shape in ((128, 128), (256, 256)):
            n, k = shape
            rng = np.random.default_rng(20261220 + idx * 100 + n)
            w = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
            acts = rng.standard_normal((512, k)).astype(np.float32)
            H = (acts.T @ acts).astype(np.float64) / 512.0
            skey = sign_in_record_name(0, "core", k)

            keep = 512 if n == 128 else 256
            rec, met = q.quantize_matrix(w, H, code, sign_in_key=skey, out_signs_key=f"p.{code}.{n}", keep=keep)

            src = rec.q if code == "plain8" else rec.streams
            assert src is not None
            rot_oracle = decode_matrix_rotated(src, rec.s_row, code, unit=rec.unit)

            # For packed codes, verify C-ABI CPU decoder matches pure-NumPy oracle bit-for-bit.
            if code != "plain8":
                tk, tn, wt = src.shape
                _, w_norm_c = q.decode_tiles(src.reshape(tk * tn, wt), code)
                rot_c = (
                    w_norm_c.reshape(tk, tn, 16, 16)
                    .transpose(1, 2, 0, 3)
                    .reshape(n, k)
                    * rec.s_row[:, None]
                )
                assert np.array_equal(rot_c.view(np.uint32), rot_oracle.view(np.uint32)), (
                    f"{code} C-ABI decode != pure-NumPy oracle"
                )

            orig = decode_matrix_original(
                src, rec.s_row, code,
                sign_in=rec.sign_in, out_signs=rec.out_signs,
                rot_in=ROTATION, rot_out=ROTATION, unit=rec.unit,
            )
            diff = orig.astype(np.float64) - w.astype(np.float64)
            w64 = w.astype(np.float64)
            rel = float(np.sum(diff * diff) / np.sum(w64 * w64))
            h_rel = float(np.sum((diff @ H) * diff) / np.sum((w64 @ H) * w64))
            bound = MAX_SOURCE_REL_ERR[code]
            snr = -10.0 * math.log10(max(rel, 1e-30))
            ok = (rel < bound) and (h_rel < bound)
            print(
                f"{code:8s} | {n:3d}x{k:<5d} | {rel:10.6f} | {h_rel:10.6f} | {bound:9.5f} | {snr:7.2f} | "
                f"{'PASS' if ok else 'FAIL'}"
            )
            assert rel < bound, f"{code} {shape} rel MSE {rel:.6e} >= {bound}"
            assert h_rel < bound, f"{code} {shape} Hessian rel MSE {h_rel:.6e} >= {bound}"
            assert met["hessian_metric_status"] == "ok"


def test_batched_parity_and_mixed(q: Fitq2MetalQuantizer) -> None:
    rng = np.random.default_rng(4242)
    n, k = 128, 128
    ws = [(rng.standard_normal((n, k)) * 0.05).astype(np.float32) for _ in range(3)]
    acts = rng.standard_normal((512, k)).astype(np.float32)
    H = (acts.T @ acts).astype(np.float64) / 512.0
    skey = sign_in_record_name(0, "experts", k)
    os_keys = [f"m.{i}" for i in range(3)]

    # Uniform batch == solo bit-for-bit.
    solos = [
        q.quantize_matrix(w, H, "fq4", sign_in_key=skey, out_signs_key=ok, keep=128)[0]
        for w, ok in zip(ws, os_keys)
    ]
    batched = q.quantize_batch_same_H(ws, H, "fq4", sign_in_key=skey, out_signs_keys=os_keys, keep=128)
    for s_rec, (b_rec, _) in zip(solos, batched):
        assert np.array_equal(s_rec.streams, b_rec.streams)
        assert np.array_equal(s_rec.s_row.view(np.uint32), b_rec.s_row.view(np.uint32))
        assert np.array_equal(s_rec.sign_in, b_rec.sign_in)
        assert np.array_equal(s_rec.out_signs, b_rec.out_signs)

    # Mixed codes in one shared-H batch.
    mixed_codes = ["fq2p5", "fq4", "plain8"]
    mixed_res = q.quantize_batch_same_H(ws, H, mixed_codes, sign_in_key=skey, out_signs_keys=os_keys, keep=128)
    for want_c, (rec, met) in zip(mixed_codes, mixed_res):
        assert rec.code == want_c
        assert met["relative_error"] < MAX_SOURCE_REL_ERR[want_c]
    print("[PASS] quantize_batch_same_H solo/batched bit-exactness and mixed-code batching")


def test_overflow_refusal_and_large_finite(q: Fitq2MetalQuantizer) -> None:
    rng = np.random.default_rng(1051)
    x = (rng.standard_normal((4, 256)) * 4.0).astype(np.float32)
    x_big = x.copy()
    x_big[1, 12] = np.float32(1e17)
    st, q_out = q.encode_tiles(x_big, "fq1", keep=64)
    assert st.shape == (4, 8) and q_out is not None and np.all(np.isfinite(q_out))

    x_over = x.copy()
    x_over[2, 21] = np.float32(1e20)
    try:
        q.encode_tiles(x_over, "fq1", keep=64)
        raise AssertionError("expected RuntimeError on 1e20 overflow tile")
    except RuntimeError as exc:
        assert "NoFinitePath" in str(exc) or "rc=-5" in str(exc)
    print("[PASS] overflowing target (1e20) refused cleanly; large finite (1e17) encoded")


def test_dead_outputs_and_container_writer(q: Fitq2MetalQuantizer) -> None:
    rng = np.random.default_rng(777)
    H = np.eye(128, dtype=np.float64)

    # 1. Dead output policy.
    w_dead_blk = np.zeros((256, 128), dtype=np.float32)
    w_dead_blk[:128] = (rng.standard_normal((128, 128)) * 0.05).astype(np.float32)
    r_p8_dead, _ = q.quantize_matrix(w_dead_blk, H, "plain8", sign_in_key="L0.in.core.k128")
    assert r_p8_dead.dead_outputs == tuple(range(128, 256))
    assert np.all(r_p8_dead.q[128:256] == 128)
    assert np.all(r_p8_dead.s_row[128:256] == np.float32(SCALE_FLOOR))
    verify_dead_outputs(r_p8_dead)

    w_iso = (rng.standard_normal((128, 128)) * 0.05).astype(np.float32)
    w_iso[7] = 0.0
    try:
        q.quantize_matrix(w_iso, H, "plain8")
        raise AssertionError("expected ValueError on isolated dead row in plain8")
    except ValueError:
        pass
    try:
        q.quantize_matrix(w_iso, H, "fq4", keep=16)
        raise AssertionError("expected ValueError on dead row in trellis fq4")
    except ValueError:
        pass

    # 2. Illegal FITQ 1.0 codes refused.
    for v1 in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"):
        try:
            v2_code_name(v1)
            raise AssertionError(f"expected ValueError for v1 code {v1}")
        except ValueError:
            pass

    # 3. Single-shard vs multi-shard container writer round-trip.
    w = (rng.standard_normal((128, 128)) * 0.05).astype(np.float32)
    r_fq4, _ = q.quantize_matrix(w, H, "fq4", sign_in_key="L0.in.core.k128", out_signs_key="q_proj", keep=64)
    r_fq6, _ = q.quantize_matrix(w, H, "fq6", sign_in_key="L0.in.core.k128", out_signs_key="k_proj", keep=64)
    r_p8, _ = q.quantize_matrix(w, H, "plain8", sign_in_key="L0.in.core.k128", out_signs_key="down_proj")
    norm = torch.ones(128, dtype=torch.bfloat16)

    def _populate() -> Fitq2ContainerWriter:
        wr = Fitq2ContainerWriter()
        wr.add_linear("model.layers.0.self_attn.q_proj.weight", r_fq4, layer=0, role="core",
                      sign_in_name="L0.in.core.k128", group="core")
        wr.add_linear("model.layers.0.self_attn.k_proj.weight", r_fq6, layer=0, role="core",
                      sign_in_name="L0.in.core.k128", group="core")
        wr.add_linear("model.layers.1.mlp.experts.0.down_proj.weight", r_p8, layer=1, role="expert",
                      sign_in_name="L0.in.core.k128", group="experts")
        wr.add_exact("model.norm.weight", norm, layer=-1, role="norm", group="native")
        return wr

    with tempfile.TemporaryDirectory(prefix="fitq2_test_") as td:
        tmp = Path(td)
        out_single = _populate().write(tmp / "single", config={"model_type": "qwen4_moe"}, model_type="qwen4_moe")
        out_multi = _populate().write(tmp / "multi", config={"model_type": "qwen4_moe"}, model_type="qwen4_moe", max_shard_bytes=16384)
        assert out_single["weights_sha256"] == out_multi["weights_sha256"]
        assert len(out_single["shards"]) == 1 and len(out_multi["shards"]) >= 3

        for folder in (tmp / "single", tmp / "multi"):
            m_raw = (folder / MANIFEST).read_bytes()
            m_doc = json.loads(m_raw.decode("utf-8"))
            assert m_doc["format"] == "FITQ" and m_doc["version"] == 2 and m_doc["tile_order"] == "input_major"
            sig = m_doc["meta"]["signature"]
            zeroed = m_raw.replace(f'"signature":"{sig}"'.encode(), b'"signature":"' + b"0" * 64 + b'"')
            assert hashlib.sha256(zeroed).hexdigest() == sig
            assert weights_sha256(m_doc["meta"]["tensor_sha256"], m_doc["tensors"]) == m_doc["meta"]["weights_sha256"]

            cfg = json.loads((folder / "config.json").read_text())
            assert cfg["quantization_config"] == QUANTIZATION_CONFIG
            cfg_sha = hashlib.sha256((folder / "config.json").read_bytes()).hexdigest()
            assert m_doc["meta"]["model"] == {"model_type": "qwen4_moe", "config_sha256": cfg_sha}

            idx_doc = json.loads((folder / INDEX).read_text())
            for sm in m_doc["meta"]["shards"]:
                sp = folder / sm["file"]
                hdr, doff, sz = _read_st_header(sp)
                assert doff == sm["data_offset"] and doff % ALIGN == 0
                assert sz == sm["bytes"] and sz % SHARD_ALIGN == 0
                assert hashlib.sha256(sp.read_bytes()).hexdigest() == sm["sha256"]
                assert hdr["__metadata__"] == SHARD_METADATA
                raw_data = sp.read_bytes()[doff:]
                for tname, ent in hdr.items():
                    if tname == "__metadata__":
                        continue
                    s0, s1 = ent["data_offsets"]
                    if tname.startswith("__fitq_"):
                        assert not any(raw_data[s0:s1])
                        assert tname not in idx_doc["weight_map"]
                    else:
                        assert idx_doc["weight_map"][tname] == sm["file"]
                        if (s1 - s0) >= ALIGN or tname.endswith((".streams", ".q", ".s_row")):
                            assert s0 % ALIGN == 0

            # Disk decode round-trip check on q_proj (fq4).
            from safetensors import safe_open
            q_rec = m_doc["tensors"]["model.layers.0.self_attn.q_proj.weight"]
            q_sh = folder / m_doc["meta"]["shards"][q_rec["shard"]]["file"]
            si_rec = m_doc["tensors"][q_rec["sign_in"]]
            si_sh = folder / m_doc["meta"]["shards"][si_rec["shard"]]["file"]
            with safe_open(q_sh, framework="numpy") as f:
                st_disk = f.get_tensor(q_rec["parts"]["streams"])
                sr_disk = f.get_tensor(q_rec["parts"]["s_row"])
                os_disk = f.get_tensor(q_rec["parts"]["out_signs"])
            with safe_open(si_sh, framework="numpy") as f:
                si_disk = f.get_tensor(si_rec["parts"]["bits"])
            w_hat = decode_matrix_original(
                st_disk, sr_disk, q_rec["code"],
                sign_in=si_disk, out_signs=os_disk, unit=q_rec["unit"],
            )
            rel = float(np.sum((w_hat - w) ** 2) / np.sum(w ** 2))
            assert rel < MAX_SOURCE_REL_ERR["fq4"]

    # 4. Mixed-BPW allocator sanity test.
    fake_scores = {(li, e, p): (1.0 + 0.1 * li + 0.01 * e, 1024) for li in range(4) for e in range(16) for p in ("gu", "down")}
    plan = allocate_expert_codes(fake_scores, ["fq2", "fq2p5", "fq3", "fq3p5", "fq4"], target_bpw=3.0)
    from tools.fitq2_quant.bridge import V2_CODES
    avg_b = float(np.mean([V2_CODES[c]["bits"] for c in plan.values()]))
    assert 2.95 <= avg_b <= 3.01, f"unexpected allocated avg bpw {avg_b}"
    print("[PASS] dead-output policy, Fitq2ContainerWriter (single + multi-shard), disk round-trip, allocator")


def benchmark_m5_ultra(q: Fitq2MetalQuantizer, n_tiles: int = 2048, keep: int = 512) -> None:
    print(f"\n--- Apple M5 Ultra Metal Throughput Benchmark ({n_tiles} tiles, keep={keep}) ---")
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((n_tiles, 256)).astype(np.float32)
    print(f"{'Code':8s} | {'Keep':5s} | {'Tiles':6s} | {'Time ms':9s} | {'Tiles/sec':11s} | {'M weights/s':11s}")
    print("-" * 64)
    for code in ("fq2p5", "fq3", "fq3p5", "fq4", "fq6"):
        # Warmup
        q.encode_tiles(x[:128], code, keep=keep, return_q=True)
        t0 = time.perf_counter()
        q.encode_tiles(x, code, keep=keep, return_q=True)
        dt = time.perf_counter() - t0
        tps = n_tiles / dt
        mwps = (n_tiles * 256.0) / dt / 1e6
        print(f"{code:8s} | {keep:5d} | {n_tiles:6d} | {dt * 1000.0:9.2f} | {tps:11.1f} | {mwps:11.2f}")


def test_hessian_shrinkage_and_glm_loop_plan() -> None:
    rng = np.random.default_rng(20261224)
    # 1. Trace-normalized per-expert diagonal shrinkage preserves tiny traces and isolates experts.
    d = 32
    a0 = rng.standard_normal((64, d)) * 1e-4  # trace ~ 1e-8 (early GLM-5.4 layer scale)
    a1 = rng.standard_normal((64, d)) * 1e-1  # trace ~ 1e-2 (late layer scale)
    h_all = np.stack([(a0.T @ a0) / 64.0, (a1.T @ a1) / 64.0], axis=0)
    h_sh, st = shrink_moe_down_hessians(h_all, n_samples=[256, 768], tau=256.0, sigma_reg=0.0)
    for i in range(2):
        assert abs(float(np.trace(h_sh[i])) / d - 1.0) < 1e-6
    assert abs(st["moe_shrink_w_avg"] - 0.5 * (0.5 + 0.25)) < 1e-6

    # Verify cross-expert isolation: scaling or permuting expert 1 must not alter expert 0.
    h_all_mod = h_all.copy()
    h_all_mod[1] = np.eye(d) * 50.0
    h_sh2, _ = shrink_moe_down_hessians(h_all_mod, n_samples=[256, 768], tau=256.0, sigma_reg=0.0)
    assert np.allclose(h_sh[0], h_sh2[0], atol=1e-12)

    # Verify compute_swiglu_scales is scale-invariant on tiny-trace Hessians (no 1e-12 clamp).
    w_dn = (rng.standard_normal((64, d)) * 0.02).astype(np.float32)
    s_tiny = compute_swiglu_scales(w_dn, h_all[0])
    s_unit = compute_swiglu_scales(w_dn, trace_normalize_hessian(h_all[0]))
    assert np.allclose(s_tiny, s_unit, rtol=1e-5, atol=1e-5)

    # 2. Per-layer normalized GLM-5.4 plan must not starve early low-variance layers.
    with tempfile.TemporaryDirectory(prefix="glm_plan_test_") as td:
        tp = Path(td)
        summ = {"gate_up": {}, "down": {}}
        for li in range(3, 21):
            scale = 1e-8 * (10.0 ** ((li - 3) * 0.45))  # ~8 orders of magnitude depth drift
            summ["gate_up"][str(li)] = {"mean_diag": scale * 100.0}
            summ["down"][str(li)] = {str(e): [500 + 20 * e, scale * (1.0 + 0.1 * e)] for e in range(4)}
        sp = tp / "hessian_summary.json"
        sp.write_text(json.dumps(summ))
        plan, ps = build_glm_loop_code_plan(
            tp,
            num_layers=21,
            dense_layers=3,
            loop_start=9,
            loop_end=15,
            num_experts=4,
            hidden=128,
            inter=128,
            target_bpw=2.0,
            allowed_codes=("fq1p75", "fq2", "fq3"),
            mtp_layer=21,
            mtp_code="fq3",
            summary_json=sp,
        )
        assert ps["early_boundary_bpw"] > ps["non_loop_bpw"], f"early boundary not boosted: {ps}"
        assert ps["loop_region_bpw"] >= ps["early_boundary_bpw"], f"loop region under-weighted: {ps}"
        assert abs(ps["early_boundary_bpw"] - ps["late_boundary_bpw"]) < 0.05, f"depth drift bias: {ps}"
    print("[PASS] per-expert diagonal shrinkage, SwiGLU scale invariance, and normalized GLM-5.4 plan")


def main() -> int:
    test_normative_weights_sha256_vector()
    test_sign_packing_and_derivation()
    test_hessian_shrinkage_and_glm_loop_plan()
    with Fitq2MetalQuantizer() as q:
        test_all_16_codes_mse_and_oracle(q)
        test_batched_parity_and_mixed(q)
        test_overflow_refusal_and_large_finite(q)
        test_dead_outputs_and_container_writer(q)
        benchmark_m5_ultra(q, n_tiles=2048, keep=512)
    print("\nALL FITQ 2.0 QUANTIZER TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
