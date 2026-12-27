# A1 – Inference speed: NCM vs. AR (RTX 3060 12 GB, shared, Nov 2026)

**Models**
- **NCM:** official TinyStories checkpoint (generator 88.6M, 12 levels, fixed canvas of 128 tokens). The tokenizer decoder (codes → tokens) is included in every timing.
- **AR, same shape:** GPT-2 12×768, vocab 8192, 91.5M, random weights. It is forced to produce exactly L tokens.
- **AR, TinyStories-33M:** the real trained model (4 layers, 68.5M), eager only.

**Measurement:** fp32, 5 repetitions, median. Foreign GPU load is logged per point. Raw data: `raw/a1.json`, `raw/a1b.json`, `raw/a1c.json`.

## ms per batch

| batch | length | NCM eager | NCM CUDA graph | AR HF `generate` | AR lean loop | AR CUDA graph | **fair factor (graph vs graph)** | eager factor (as in issue #26) |
|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 214 | 51 | 232 | 221 | 34 | **0.67×** | 1.09× |
| 1 | 32 | 214 | 51 | 464 | 427 | 69 | **1.34×** | 2.17× |
| 1 | 64 | 214 | 51 | 926 | 843 | 133 | **2.60×** | 4.35× |
| 1 | 128 | 214 | 51 | 1 850 | 1 666 | 266 | **5.19×** | 8.70× |
| 16 | 16 | 447 | 425 | 238 | 223 | 80 | 0.19× | 0.53× |
| 16 | 32 | 447 | 425 | 473 | 439 | 160 | 0.38× | 1.06× |
| 16 | 64 | 447 | 425 | 946 | 863 | 320 | 0.75× | 2.12× |
| 16 | 128 | 447 | 425 | 1 894 | 1 710 | 637 | 1.50× | 4.24× |
| 64 | 16 | 1 599 | 1 596 | 238 | 223 | 209 | 0.13× | 0.15× |
| 64 | 128 | 1 599 | 1 596 | 1 902 | 1 735 | 1 660 | **1.04×** | 1.21× |

The eager factors come from the A1 run itself; they can differ by 1–3 % from the A1b rows.

## Findings
1. **Without CUDA graphs the AR loop is launch-bound.** On our slow host CPU (an old Xeon), its time is almost flat from batch 1 to 64 (~15 ms per token). About 40 % of the eager "8.7×" at batch 1 is therefore framework overhead, not an advantage of the method.
2. **Fair comparison (both sides captured as CUDA graphs):**
   - At batch 1 and 128 tokens, NCM is **5.2× faster**.
   - At 16 tokens, **AR is faster** (0.67×).
   - Break-even is ~24 tokens at batch 1 and between 64 and 128 tokens at batch 16.
3. **From batch ~64 on, both are equally fast.** The GPU is saturated, and NCM recomputes its whole canvas at each of its 12 levels.
4. **NCM always pays for the full canvas.** A real AR stops at EOS; our AR was always forced to length L, which favours NCM.

## Limits
- The GPU is shared, and foreign load is logged per point. Runs were stable (median ≈ minimum ± 1 %).
- fp32, no FlashAttention, no `torch.compile`. On a fast host CPU or an H100 (as in the paper: CUDA graphs + KV cache) the numbers will differ.
- For the NCM CUDA graph we disabled `prefix_pad_id`. With prefix = EOS ≠ pad this does not change the output.
