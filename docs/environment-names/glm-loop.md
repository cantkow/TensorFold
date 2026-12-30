# GLM-5.4 Metal runtime environment settings

- `TF_GLM_LOOP_KV_MODE` selects the full-context MLA KV cache and indexer key format for native Metal GLM-5.4 (`glm_loop`) serving. Accepted values are `bf16` (default when `--kv8` is unset), `q8` (group-32 INT8 MLA latent + INT8 WHT indexer keys, 672 B/tok + 132 B/tok; also selected by `--kv8`), and `q4` (WHT-32 group-32 INT4 MLA latent + INT8 WHT indexer keys, 416 B/tok + 132 B/tok). Any other non-empty value is refused at startup.
- `TF_GLM_LOOP_WIRED_GIB` sets an explicit Metal wired residency cap in GiB (`1..4096`) for GLM-5.4 serving, overriding the default 420 GiB cap on EXL3 and RDMA deployments. Any other non-empty value is refused at startup.
- `TF_GLM_LOOP_DFLASH2_QUANT` selects load-time GPU quantization for GLM-5.4 DFlash2 drafter linear weights (`bf16` default, `q8` symmetric per-32 INT8, `q4` affine per-32 INT4). Drafter weights never affect target verification parity (`drafted == plain` remains bit-exact). Any other non-empty value is refused at startup.
- `TF_GLM_LOOP_EXL3_NAX_DENSE` enables (`1`, default on Metal 4 devices when headroom allows) or disables (`0`, `false`, `off`) one-shot GPU K-repacking of GLM-5.4 EXL3 dense, shared-expert, and `lm_head` projections for 0-ULP row-invariant Metal 4 NAX `m8..m64` execution.
- `TF_GLM_LOOP_EXL3_NAX_MOE` enables (`1`, default on Metal 4 devices) or disables (`0`, `false`, `off`) streaming zero-RAM-doubling layer-by-layer GPU K-repacking of GLM-5.4 EXL3 routed MoE experts (`2.0/2.5/3.0/4.0 bpw` `mul1`/`mcg`) into K-contiguous Metal 4 NAX buffers with immediate shard unmap.
- `TF_GLM_LOOP_KVB_MXFP8` enables (`1`, default on Metal 4 devices for EXL3 checkpoints) or disables (`0`, `false`, `off`) load-time GPU quantization of verbatim BF16 MLA `kv_b_proj` matrices to OCP MXFP8 (E4M3FN + UE8M0, group 32), cutting `kv_b` footprint and decode bandwidth in half.
- `TF_GLM_LOOP_PROFILE` enables (`1`) optional per-stage GPU timing (`embed_norms`, `attn`, `dense_mlp`, `moe`, `lm_head`) on 1-row and 8-row passes inside `tf-glm-loop-check`. Disabled (`0`) by default with zero runtime overhead.

See the [inventory](../environment-names.md).

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `TF_GLM_LOOP_DFLASH2_QUANT` | release, tool, test | other |
| `TF_GLM_LOOP_EXL3_NAX_DENSE` | release, tool, test | other |
| `TF_GLM_LOOP_EXL3_NAX_MOE` | release, tool, test | other |
| `TF_GLM_LOOP_KVB_MXFP8` | release, tool, test | other |
| `TF_GLM_LOOP_KV_MODE` | release, tool, test | other |
| `TF_GLM_LOOP_PROFILE` | release, tool, test | other |
| `TF_GLM_LOOP_WIRED_GIB` | release, tool, test | other |
