// Muse Glimmer 1.5 Metal 4 NAX FlashAttention for sliding-window ring prefill (32Q / 2KV, head_dim=128).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#define DH 128
#define NQ 32
#define KVH 2
#define G 16
#define SCALE 0.08838834764831845f
#define TF_RUNTIME_WINDOW 1
#define TF_PROMPT_ATTENTION mg_attn_prefill_nax_slide
#include "../core/prompt_attention_nax.metal"
#endif
