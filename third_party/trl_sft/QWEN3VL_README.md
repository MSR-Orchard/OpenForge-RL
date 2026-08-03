# Multimodal SFT (`train_mm_sft.py`)

SFT for Qwen3-VL (e.g. Qwen3-VL-8B-Instruct) on multimodal agent trajectories
(OSWorld), using TRL `SFTTrainer` + DeepSpeed. Launch via
`examples/hf_sft/train_mm_sft_osworld2.sh`.

The samples are long and image-heavy (up to ~20 screenshots → ~160k vision
patches → ~44k tokens per sequence), which surfaced several issues on the
8×B200 box. This README documents the non-obvious changes that make it train
in **~2 hours/epoch instead of ~9 days**.

## TL;DR of changes

| # | Change | Where | Why |
|---|--------|-------|-----|
| 1 | **Vision patch-embed `Conv3d` → `F.linear`** | `train_mm_sft.py` (monkeypatch before model load) | **The big one.** On B200/sm_100 the patch-embed `Conv3d` hits a cuDNN fallback that takes **~49 s to embed ONE image** (the 27 vision transformer blocks take ~0.1 s total). Since its `kernel_size == stride`, that conv is exactly a per-patch linear projection, so we reshape the conv weight and run `F.linear`, bypassing cuDNN. Proven **bit-identical in fp32** (forward + backward), ~10⁶× faster on that op. |
| 2 | **On-the-fly tokenization in the collator** (`collate_fn_onthefly`) | `train_mm_sft.py` | The original pre-tokenizing `.map()` cache was untenable: per-sample `pixel_values` are hundreds of MB, which overflow pyarrow's int32 list-offset limit and would produce a ~1.8 TB cache. Instead the raw dataset (messages/images/tools columns) is kept and the processor runs in the dataloader workers. `remove_unused_columns=False` + `dataset_kwargs={"skip_prepare_dataset": True}` keep the raw columns alive. |
| 3 | **Liger fused cross-entropy** (`use_liger_kernel=True` + `apply_liger_kernel_to_qwen3_vl()`) | `train_mm_sft.py` | At ~44k seq × 151,936 vocab, the standard CE materializes a 16 GB (bf16) / 33 GB (fp32) logits tensor per sequence. Liger's `fused_linear_cross_entropy` computes the loss without ever forming it. The `use_liger_kernel=True` flag also makes TRL skip its logits-based `mean_token_accuracy` block (which would crash on `logits=None`). Side effect: `mean_token_accuracy` is no longer logged. |
| 4 | **DeepSpeed ZeRO-2** (`deepspeed_zero2_config.yaml`) | launch script | An 8B model fits easily on 183 GB B200s, so ZeRO-3's per-layer parameter all-gather is unnecessary overhead. ZeRO-2 keeps params replicated; only optimizer + grads are sharded. |
| 5 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | launch script | Avoids allocator fragmentation/free-remalloc churn from large transient tensors. |
| 6 | `attn_implementation=flash_attention_2` | launch script | Fastest LLM attention here (benchmarked faster than SDPA); vision attention is fine on either once #1 is applied. |

## Run

```bash
# from repo root
bash examples/hf_sft/train_mm_sft_osworld2.sh
```
(Delete the run's `output_dir` first if relaunching — the script aborts if it exists.)

## Validation

Single isolated B200, worst-case sample (44k tokens / 163k patches), full fwd+bwd:

| | before | after |
|---|---|---|
| vision patch-embed (1 image) | ~49 s | ~0 s |
| fwd+bwd (1 heavy sample) | >17 min (timeout) | **12.6 s** |
| step time | ~32 min | seconds |
| epoch | ~8.8 days | **~2 h** |

`Conv3d` vs `F.linear` equivalence (fp32, TF32 disabled): forward / grad-input /
grad-bias **bit-identical (Δ=0)**; grad-weight relative Δ = 6e-7 (float
summation order — far below bf16 training precision). The fix changes which
kernel runs, not the math.

## Notes / gotchas

- The slowdown looked like NCCL spin / OOM (GPUs at ~195 W, 0% mem-BW, one CPU
  core pegged per rank) but was purely the single slow vision op. Memory, the
  dataloader, the attention backend, and the data/resolution were all fine.
- Liger's Qwen3-VL forward defaults to `skip_logits=True` only while the model is
  in training mode. `train_mm_sft.py` uses a small `LigerSFTTrainer` subclass to
  force `skip_logits=True` for eval as well; otherwise eval materializes the full
  `[seq, vocab]` logits tensor and can OOM.
- Reproduced upstream (unresolved): hiyouga/LlamaFactory#9380.
- Keep image resolution as-is — it must match inference-time resolution.
