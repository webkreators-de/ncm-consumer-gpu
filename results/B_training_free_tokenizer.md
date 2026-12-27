# B – A training-free NCM tokenizer (RTX 3060 12 GB, shared, Nov–Dec 2026)

**Question:** can the NCM tokenizer (multi-scale residual VQ-VAE) be built **without a single gradient step**, and is it then a good substrate for the generator?

Code: `code/kmeans_tok.py`. Raw data: `raw/b/`. The narrative is in the paper, Section 6.

## Method
- **Embedding:** random, each row centred and scaled to equal norm. The encoder is the plain lookup, with no positional embedding.
- **Codebooks:** residual k-means per level, using the official schedule (12 levels, 1 … 128 positions, 4096 codes, last level optionally 8192). Fitted on 2,500 windows with 20 iterations.
- **Decoder:** the block is set to the identity (attention and MLP output projections = 0), the final LayerNorm weight to 1, and the output layer to E. With centred equal-norm rows, argmax after LayerNorm equals nearest-token decoding.
- **Check:** in all runs, the decoder agreed with nearest-token decoding on 100 % of tokens. The checkpoint loads into the unmodified upstream `VQVAE`.
- **Pitfall:** the generator's heads must have `codebooks[1:]` outputs. The upstream default is 4096 everywhere, which fails (device-side assert) with an 8192-code last level.

## B1 – Reconstruction, TinyStories (20,000 validation windows, 3 seeds per k-means variant)
| token accuracy after k levels | k=1 | k=4 | k=6 | k=8 | k=12 | build time |
|---|---|---|---|---|---|---|
| barrier: most frequent token | 7.7 % | | | | | – |
| official tokenizer (trained) | 7.6 % | 32.2 % | 64.8 % | 92.3 % | ≈100 % | hours |
| k-means, D=384 | 7.7 % | 18.4 % | 30.7 % | 52.2 % | 95.9 % ± 0.1 | 75 s |
| k-means, D=768 | 7.7 % | 18.4 % | 30.8 % | 52.3 % | 95.7 % ± 0.1 | 119 s |
| **k-means, D=384, last level 8192** | 7.7 % | 18.4 % | 30.7 % | 52.2 % | **96.7 % ± 0.04** | 80 s |

| unused codes | coarse levels 1–4 | fine levels 5–12 |
|---|---|---|
| official | 17 % | 1 % |
| k-means | 33 % | 8 % |

## B2 – Free text, TinyStories (as A2: 6×384 generator, 240 min, 2 seeds, lr 1e-2)
| Gen-PPL, first 48 tokens | 15 min | 60 min | 120 min | 240 min |
|---|---|---|---|---|
| AR | 33.8 | 29.9 | 28.8 | **27.7** |
| NCM, official tokenizer | 164 | 125 | 103 | **91** |
| NCM, k-means tokenizer | 295 | 256 | 199 | **173** |

After 240 min (48 tokens):

| | entropy | 4-gram novelty | stutter |
|---|---|---|---|
| real text | 3.28 | 0.19 | 0.2 % |
| NCM, official tokenizer | 3.20 | 0.45 | 3.6 % |
| NCM, k-means tokenizer | 3.27 | 0.57 | 4.0 % |

The validation loss is not comparable between tokenizers, because the target codes differ.

## B3 – Facts → German sentence (WebNLG-de, as A3: 120 min, 3 seeds)
The k-means tokenizer took 19 s to build and reaches 99.0 % dev reconstruction. The trained tokenizer reaches 99.55 % after 15 min.

| minute | NCM, trained tokenizer: BLEU / faithful | NCM, k-means tokenizer: BLEU / faithful | AR: BLEU / faithful |
|---|---|---|---|
| 15 | 23.5 / 42.8 % | 19.9 / 38.8 % | 37.0 / 92.4 % |
| 60 | 28.9 / 60.2 % | 24.8 / 54.8 % | 37.2 / 94.9 % |
| 120 | **30.5 / 66.4 %** | **26.7 / 61.8 %** | 37.2 / 94.7 % |

- k-means seeds: BLEU 25.9 / 28.0 / 26.2. Seed 1 ran under foreign load (13.4k steps against ≈22.2k).
- chrF: 59.9 (k-means) vs 62.1 (trained).

## B4 – German free text
- **Corpus:** SkySyrup/tinystories_german, `argos-translate.txt`. It is a mix of translated and LLM-generated stories: 85,209 stories after cleaning and 19.0M training tokens with our own byte-level BPE-8192.
- **Training:** overlapping windows (stride 16), 120 min per run, 2 seeds per arm, lr chosen by a 15-min pre-run (AR 3e-3, NCM 1e-2).
- **Judge:** Qwen2.5-1.5B (`JUDGE_BS=8`). German Gen-PPL values are not comparable to English ones, only ratios are.

**Reconstruction, German k-means tokenizer:**

| k=8 | k=12 | build time |
|---|---|---|
| 50.0 % | 94.9 % ± 0.2 | 38 s |

That is 1.8 points below English at k=12. The most-frequent-token barrier is 6.4 %.

| Gen-PPL, first 48 tokens | 15 min | 30 min | 60 min | 120 min |
|---|---|---|---|---|
| AR | 34.7 | 30.7 | 27.8 | **26.3** |
| NCM, k-means tokenizer (mean of 2 seeds) | 334 | 251 | 215 | **190** |
| NCM, seed 2 only | 318 | 230 | 197 | 177 |

Barriers at 48 tokens:

| | Gen-PPL |
|---|---|
| real text | 15.8 |
| words shuffled | 277 |
| one sentence ×10 | 3.7 |

- NCM seed 1 ran under heavy foreign load and made 5.2k steps; seed 2 made 11.0k.
- The AR validation loss fell monotonically (2.46 → 2.32 → 2.20 → 2.10), so there is no overfitting within 120 min.

## Reading
1. **The tool works.** Reconstruction reaches 95–97 % in under 2 minutes, in English and German, and the checkpoint is upstream-compatible.
2. **It is a worse substrate for generation than a trained tokenizer:**
   - slightly worse for facts → sentence (−3.8 BLEU);
   - clearly worse for free text (≈2× Gen-PPL).

   The deficit sits in the coarse levels (31 % vs 65 % after 6 levels), which a free-running generator has to invent itself.
3. **The language seems to change little.** NCM:AR is 7.2× in German and 6.2× in English on the same kind of tokenizer. This is not a controlled comparison: judges, budgets and data size differ.
