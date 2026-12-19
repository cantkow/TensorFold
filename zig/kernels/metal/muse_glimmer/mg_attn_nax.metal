// Muse Glimmer 1.5 Metal 4 NAX FlashAttention for prefill (32Q / 2KV, head_dim=128, full NoPE & sliding-2048 ring).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#define DH 128
#define NQ 32
#define KVH 2
#define G 16
#define SCALE 0.08838834764831845f

// Full-attention NoPE prefill
#define TF_PROMPT_ATTENTION mg_attn_prefill_nax_full
#define WINDOW 0
#define RING 0
#include "../core/prompt_attention_nax.metal"
#undef TF_PROMPT_ATTENTION
#undef WINDOW
#undef RING
#endif
