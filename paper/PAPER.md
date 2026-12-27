# Next-Concept Models on a Consumer GPU: Speed, Quality at Equal Compute, a Training-Free Tokenizer, and a Sudoku Sanity Check

**Heiko (webkreators)** · Independent research note · 27 December 2026
Code and raw results: this repository (MIT). All experiments on one shared NVIDIA RTX 3060 (12 GB).

---

## Abstract

Next-Concept Modeling (NCM; HazyResearch, 2026) generates text coarse-to-fine: a multi-scale residual VQ-VAE turns a 128-token window into 12 levels of codes, and a generator predicts each level for all positions in one pass. We ran four independent experiments on a single, shared consumer GPU and pre-registered our predictions before each run.

1. **Speed.** We put both sides into CUDA graphs. At batch 1 and 128 output tokens, NCM is **5.2×** faster than a same-shape autoregressive (AR) transformer. It is *slower* below ~24 tokens and equal from batch ~64 on. About 40 % of the commonly quoted eager speed-up is AR framework overhead.
2. **Quality at equal compute.** With the same body (6×384), the same data and the same wall-clock budget, AR is clearly better at this scale (≈11M-parameter body, 2–4 hours of training).
   - TinyStories: Gen-PPL on the first 48 tokens is 27.7 for AR against 84–95 for NCM; real text scores 19.5.
   - German facts-to-sentence (WebNLG-de): BLEU 37.2 vs 30.5, placeholder faithfulness 95 % vs 66 %.
   - NCM stutters about 17–19× more often (first 48 tokens).
3. **A training-free NCM tokenizer.** We build an upstream-compatible NCM tokenizer **without any gradient step**: random centred embeddings, residual k-means per level, and an identity decoder whose argmax equals nearest-token decoding.
   - It reconstructs 96.7 % of tokens (English) and 94.9 % (German) in under 2 minutes, and it loads unchanged into the official code.
   - As a substrate for the generator it is worse than a trained tokenizer: −3.8 BLEU on facts-to-sentence, about 2× Gen-PPL on free text.
4. **Sudoku sanity check.** We reproduce the paper's Sudoku result exactly (86.15 % vs 86.1 % on "hard").
   - Two textbook deduction rules *without search* solve about as many puzzles (85.5 % / 90.0 %).
   - With 5–7 fewer clues than in training, the NCM specialist falls below those rules (30–38 % vs 47 %).
   - A local 8B LLM solves 0 % without tools. With a solver tool it solves only 22–58 %, mostly because it copies the 81 digits into the tool call wrongly.

Our pre-registered predictions were right slightly less than half of the time (15 hits, 17 misses). Section 8 lists every one we wrote down, misses included.

---

## 1 Introduction

NCM (arXiv 2610.14162; code at github.com/HazyResearch/ncm, MIT) reports large speed-ups over diffusion language models at similar quality, and strong Sudoku results for a 25M-parameter model. Three questions came up in the upstream issue tracker and are left open by the paper:

- How large is the speed-up against an AR baseline that gets the same low-overhead treatment?
- How do NCM and AR compare *at equal compute* on small hardware?
- What does the expensive tokenizer training actually buy?

We answer them on hardware many people own, and we add a sanity check of the Sudoku claim, which is often retold as "a small specialist beats large LLMs".

**Contributions.**
- **(A)** A fair speed measurement, plus two equal-wall-clock quality comparisons, one unconditional (English) and one conditional (German), with blind barriers and a blind two-rater check.
- **(B)** `kmeans_tok.py`: a training-free NCM tokenizer that loads into the unmodified upstream `VQVAE`, evaluated on English and German.
- **(S1)** A Sudoku study:
  - an exact reproduction of the paper's number;
  - a rule-based blind barrier;
  - out-of-distribution sets;
  - a local LLM with and without a solver tool.
- All code, all raw scores and our predictions, including the wrong ones.

**Related independent work.** G. Meola's *ncm-12gb* (github.com/janlu89/ncm-12gb, MIT; upstream issue #30) trains both NCM stages from scratch on a 12 GB GPU. It documents a training recipe and the remaining gap to the official tokenizer (1.39× at short budgets, 1.10× at long budgets).

That work and ours are complementary:
- Meola studies *how to train NCM well* on small hardware.
- We compare NCM *against AR at equal compute*, measure speed, test German, build a tokenizer with *zero* gradient steps, and probe the Sudoku claim.

Meola's finding that data-initialised (k-means) codebooks halve Gen-PPL relative to random initialisation fits our observation: k-means alone gets surprisingly far, but training still matters.

## 2 Setup common to all experiments

- **Hardware:** one RTX 3060 (12 GB) in an older Xeon workstation (HP Z820).
  - The GPU was **shared** with other jobs. Foreign load was logged per run, and wall-clock numbers are "under foreign load".
  - Every process ran with a per-process memory limit.
- **Code base:** HazyResearch/ncm at commit `c702742` (14 Oct 2026). Upstream ships no training code (issue #10), so all training loops are ours.
  - Official checkpoints: the TinyStories release of October 2026, downloaded 12 Nov 2026.
  - The Sudoku release, downloaded 2 Dec 2026 (after the authors' 23 Nov update).
- **Budgets** count *pure training seconds*; sampling and validation are excluded.
- **Learning rates** were tuned per arm on 15-minute pre-runs, each arm judged by its own validation loss. The exception is A3, where both arms use 3e-4 so that the dev set stays a clean test set.
- **Scoring rules we followed:**
  - Gen-PPL is never reported alone. Entropy, 4-gram novelty, a stutter rate (directly repeated words) and length always come with it.
  - The same meter is run on three barriers: real text, word-shuffled text, and one sentence repeated 10×.
  - AR always writes the full window, so we also score every text, barriers included, on its first 48 tokens ("cut48").
- **Pre-registration:** predictions were written into a dated plan before each block of runs and were not edited afterwards.

## 3 A1 — Inference speed

**Models.**
- NCM: the official TinyStories model (88.6M generator, 12 levels, 128-token canvas), with the tokenizer decoder included in the timing.
- AR: GPT-2 12×768, vocabulary 8192, 91.5M parameters, random weights, forced to exactly L tokens. This favours NCM, because a real AR stops at EOS.
- fp32, median of 5 repetitions. Both sides measured eagerly *and* as CUDA graphs.

| batch | length | NCM (graph) ms | AR (graph) ms | NCM speed-up, graph vs graph | eager speed-up (as often quoted) |
|---|---|---|---|---|---|
| 1 | 16 | 51 | 34 | **0.67×** | 1.09× |
| 1 | 32 | 51 | 69 | 1.34× | 2.17× |
| 1 | 64 | 51 | 133 | 2.60× | 4.35× |
| 1 | 128 | 51 | 266 | **5.19×** | 8.70× |
| 16 | 128 | 425 | 637 | 1.50× | 4.24× |
| 64 | 128 | 1 596 | 1 660 | **1.04×** | 1.21× |

![Fig. 1](figures/fig1_speed.png)

*Fig. 1: NCM speed-up over AR when both run as CUDA graphs.*

**Findings.**
- Without CUDA graphs, the AR loop is launch-bound on our host CPU: ~15 ms per token, almost flat from batch 1 to 64.
- NCM is a real win for **single requests with long outputs**. It is no win for short outputs (break-even ~24 tokens at batch 1) or for saturated batches. NCM always pays for its full canvas, at every one of its 12 levels.

## 4 A2 — Unconditional quality at equal wall-clock (TinyStories)

**Setup.**
- Same body for both arms: 6 layers × 384, ≈10.6M non-embedding parameters.
- Same 3M pre-drawn 128-token windows, batch 64, AdamW, 300 warm-up steps, time-based cosine decay, bf16.
- **240 minutes** per run, 2 seeds per arm.
- NCM trains on the official **frozen** tokenizer, whose training cost is not charged to NCM. Codes are pre-computed. Code corruption follows the released LM1B config (per-sample rate ~U(0,1), level 0 untouched).
- Learning rates:
  - AR 1e-3, best of {3e-4, 1e-3, 3e-3};
  - NCM 1e-3 and, after the grid proved too narrow, 1e-2, best of {3e-4 … 1e-2}.

| after 240 min | steps | Gen-PPL cut48 | Gen-PPL full | entropy | 4-gram novelty | stutter |
|---|---|---|---|---|---|---|
| AR | 130 k | **27.7** | 19.0 | 3.44 | 0.23 | 0.2 % |
| NCM, lr 1e-3 | 22.6 k | 89.1 | 72.9 | 3.19 | 0.45 | 3.2 % |
| NCM, lr 1e-2 | 21.9 k | 91.0 | 73.6 | 3.20 | 0.45 | 3.6 % |
| *real text* | | *19.5* | *12.2* | *3.28* | *0.19* | *0.2 %* |
| *words shuffled* | | *943* | *596* | *3.28* | *0.98* | *1.6 %* |
| *one sentence ×10* | | *4.1* | *1.9* | *2.02* | *0.45* | *6.4 %* |

![Fig. 2](figures/fig2_genppl.png)

*Fig. 2: Gen-PPL over training time. The k-means curve belongs to Section 6.*

**Findings.**
- AR reaches 1.4× the Gen-PPL of real text; NCM reaches about 4.6×. NCM's higher novelty comes with a stutter rate *above word-shuffled text*, so most "new" 4-grams are errors.
- An NCM step costs ~5.8× an AR step here, because the generator processes 641 code positions instead of 128 tokens. In 240 minutes NCM makes 22k steps, AR 130k.
- The gap shrinks slowly over training but does not close within the budget.

**Caveat on the recipe.** Meola (ncm-12gb) reports that, at small budgets, a retuned recipe lowers Gen-PPL substantially, mostly through the learning rate. The retuned recipe uses constant corruption 0.5, FlexAttention and lr 1e-3 instead of lr 3e-4.
- We already searched the learning rate up to 1e-2, and NCM's curve is flat from 3e-3 on.
- We did not test constant corruption. A better NCM recipe could narrow the gap.
- Our generator is also much smaller than Meola's (6×384 vs 12×768), so the absolute numbers are not comparable.

## 5 A3 — Conditional generation at equal wall-clock (facts → German sentence)

**Setup.**
- WebNLG-de (enriched v1.5) with placeholders: 15,494 training pairs, 794 dev entries with all references.
- Both arms use a 6×384 body, a facts prefix of ≤ 96 tokens, answers of ≤ 64 tokens, lr 3e-4, **120 minutes**, 3 seeds, greedy decoding.
- NCM uses its own 11-level tokenizer: k-means initialisation plus 15 minutes of training (not charged), reaching 99.55 % dev reconstruction (from our tokenizer run; that log is not in the package).
- *Faithful* means the output contains exactly the input's placeholders.

| 120 min, mean of 3 seeds | BLEU | chrF | faithful |
|---|---|---|---|
| AR | **37.2** | **65.8** | **94.7 %** |
| NCM, trained tokenizer | 30.5 | 62.1 | 66.4 % |

| faithful by number of facts | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| AR | 100 | 100 | 99 | 97 | 88 | 52 | 9 |
| NCM | 100 | 91 | 69 | 36 | 15 | 3 | 0 |

**Blind check.**
- Sample: 30 dev items with 2–5 facts whose combination of relations never occurs in training, with outputs shuffled into A/B.
- Rule: "correct" only if every fact is right, nothing is invented and the German is understandable.
- Raters: rater 1 saved its ratings before unblinding; rater 2 was a fresh agent with no context or key. They agree on 58 of 60 judgements.

| | rater 1 | rater 2 | both correct |
|---|---|---|---|
| AR | 5/30 | 6/30 | 5/30 |
| NCM | 0/30 | 1/30 | 0/30 |

Placeholder faithfulness is only an **upper bound** on correctness: AR is 95 % faithful but only 17–20 % correct on unseen relation combinations.

## 6 B — A training-free NCM tokenizer

### 6.1 Method (`code/kmeans_tok.py`)

1. **Embedding.** A random token embedding *E* (dimension 384). Each row is centred and scaled to equal norm. The encoder is the plain lookup, without positional embedding.
2. **Codebooks.** Residual k-means per level, on the official multi-scale schedule: 12 levels with 1 … 128 positions and 4096 codes per level, the last level optionally 8192. Fitted on 2,500 windows with 20 iterations.
3. **Decoder.** The decoder block is set to the identity (attention and MLP output projections = 0), the final LayerNorm weight to 1, and the output layer = *E*. With centred equal-norm rows, the argmax after LayerNorm is exactly the nearest token. We verified this on 100 % of tokens in every run.

The result is a checkpoint that the **unmodified** upstream `VQVAE` loads, with zero gradient steps. One pitfall: the generator's heads must be sized to the codebooks of levels 1…n (`codebooks[1:]`); the upstream default assumes 4096 everywhere.

### 6.2 B1/B4 — Reconstruction

| token accuracy after k levels | k=1 | k=4 | k=6 | k=8 | k=12 | build time |
|---|---|---|---|---|---|---|
| most frequent token (barrier) | 7.7 % | | | | | – |
| official tokenizer (trained) | 7.6 % | 32.2 % | 64.8 % | 92.3 % | **≈100 %** | hours of training |
| k-means, D=384 | 7.7 % | 18.4 % | 30.7 % | 52.2 % | 95.9 % | 75 s |
| k-means, D=768 | 7.7 % | 18.4 % | 30.8 % | 52.3 % | 95.7 % | 119 s |
| **k-means, D=384, last level 8192** | 7.7 % | 18.4 % | 30.7 % | 52.2 % | **96.7 %** | 80 s |
| same, German (B4; most-frequent-token barrier 6.4 %) | 6.6 % | 17.1 % | 28.7 % | 50.0 % | **94.9 %** | 38 s |

The English rows are on TinyStories (20,000 validation windows, 3 seeds). The German row uses our own BPE-8192 on a German children's-story corpus (3,000 windows, 3 seeds).

![Fig. 3](figures/fig3_recon.png)

*Fig. 3: Reconstruction from the first k levels.*

The deficit sits in the **coarse levels**: after 6 levels, k-means recovers 31 % against 65 % for the trained tokenizer. k-means also leaves more codes unused: 33 % at levels 1–4 against 17 %, and 8 % at levels 5–12 against 1 %.

### 6.3 B2/B3/B4 — Generators on the training-free tokenizer

| | training-free tokenizer | trained tokenizer | AR |
|---|---|---|---|
| B3 facts → German sentence, 120 min (BLEU / faithful) | 26.7 / 61.8 % | 30.5 / 66.4 % | 37.2 / 94.7 % |
| B2 TinyStories, 240 min, Gen-PPL cut48 | 173 | 91 | 27.7 |
| B4 German free text, 120 min, Gen-PPL cut48 (judge: Qwen2.5-1.5B) | 190 | – | 26.3 |

Details:
- **B3:** the seeds are 25.9 / 28.0 / 26.2 BLEU, all below the trained-tokenizer seeds (30.5–30.7), so the gap is real. The lowest seed ran under foreign load and made only 13.4k steps (others ≈22.2k).
- **B2:** novelty is 0.57 against 0.45 (real text 0.19), and stutter is unchanged (4.0 % vs 3.6 %). Stutter is a property of the generator, not of the tokenizer.
- **B4:** the ratio NCM:AR is 7.2× in German against 6.2× in English with the same kind of tokenizer.
  - The ratio is similar across languages, which suggests that the tokenizer matters more than the language. This is not a controlled test: judges, budgets and data size differ, and German has no trained-tokenizer arm.
  - The AR did not overfit: validation loss fell monotonically to 120 minutes.
  - One NCM seed ran under heavy foreign load and made only half the steps; the other seed alone gives 177.

**Interpretation.** A free-running generator has to invent the coarse levels itself, which is exactly where the training-free tokenizer is weak. In data-to-text, the input pins the content and the loss is small. The tool is useful for **fast experiments** (seconds instead of hours, upstream-compatible), but it does not replace tokenizer training when quality matters.

## 7 S1 — Sudoku sanity check

**Question.** The NCM paper reports 86.1 % solved on "hard" Sudoku (30 clues), against 1.0 % for a 25M AR model writing left-to-right. Does this show planning ability, and does a small specialist beat a general LLM?

**Sets.**
- **P:** the paper's test boards, 2,000 per difficulty.
- **F:** fresh puzzles from our own generator with unique solutions, 200 per difficulty, sealed by md5 before the run.
- **X:** out-of-distribution sets with 25 and 23 clues, 200 each. A 20-clue set was not reachable with our generator.

**Arms.**
- **S0:** two textbook rules without search, applied until fixpoint: "naked single" (the cell has one candidate) and "hidden single" (the digit fits in only one place).
- **S1:** an exact backtracking solver in pure Python.
- **S2:** the official NCM checkpoint per difficulty, greedy and hard decisions, at the code base above.
- **S3:** qwen3:8b via Ollama without tools, with thinking on and off.
- **S4:** qwen3:8b with a `solve(grid)` tool.

| solved (%) | P easy | P medium | P hard | F easy | F medium | F hard | X 25 clues | X 23 clues |
|---|---|---|---|---|---|---|---|---|
| S0 two rules, no search | 99.9 | 98.8 | **85.5** | 100 | 97.5 | **90.0** | 47.0 | 47.5 |
| S1 exact solver (CPU; median ≈2 ms in-distribution, 14 ms on X 23) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| **S2 NCM** | 99.4 | 96.4 | **86.15** | 100 | 93.5 | **88.5** | **37.5** | **30.5** |
| *NCM, paper* | *99.5* | *96.5* | *86.1* | | | | | |
| S3 qwen3:8b, no tool | | | | 0 | 0 | 0 | | |
| S3 with thinking (12k-token budget) | | | | | | 0 | | |
| S4 qwen3:8b + solver tool | | | | 58 | 36 | 22 | | |

The X columns use the "hard" NCM checkpoint; the "medium" checkpoint reaches 21.0 / 12.0 % there (`raw/sudoku/s2_ncm_mittel_x.json`). The qwen arms used 100 puzzles per set.

![Fig. 4](figures/fig4_sudoku.png)

*Fig. 4: Fresh Sudoku sets.*

**Findings.**
1. **Exact reproduction:** 86.15 % vs 86.1 %.
2. **NCM sits at the level of two deduction rules without search** on both P and F (within +0.65 / −1.5 points on "hard").
   - Per puzzle it is *not* a rule imitation. On P-hard, NCM solves 144 puzzles the rules miss and misses 130 that the rules solve.
   - Since the 23 Nov 2026 update, the authors' README reports 90.05 % on "hard" with *soft decisions*, which we did not evaluate. That is still within 5 points of the rule barrier on P (85.5 %).
3. **Brittle out of distribution.** With 5–7 fewer clues than in training, NCM drops to 30–38 %, below the two rules (47 %). The solver stays at 100 %.
4. **The specialist beats a general 8B model without tools by a wide margin:** 88.5 % vs 0 %, at a fraction of the memory (156 MB loaded, 1.2 GB peak, vs ~6.3 GB). The specialist itself is beaten by a ~100-line solver: 100 %, median ≈2 ms on the CPU for in-distribution boards (14 ms median, 0.6 s max on X 23), against NCM's 16 ms per board at batch 128 and 151 ms at batch 1.
5. **Tool use fails at the hand-over, not at the decision.** qwen3:8b calls the tool in 95–99 % of cases but copies the 81 digits correctly only 57 / 35 / 22 % of the time; 16 / 25 / 33 % of the S4 runs also ended at the token limit. Passing data *by reference* (letting the framework forward the original grid) is the obvious fix. We did not measure it.

**Reading.** "A small specialist beats a large model" is true here only when the large model has no tools, and only for in-distribution puzzles. It is not evidence for global planning: two rules without search match the result. For closed, checkable tasks, an exact program beats both.

## 8 Predictions vs. results

| block | prediction | result | |
|---|---|---|---|
| A1 | speed-up at batch 1 / 128 tokens 6–9× | eager 8.7×, fair (graph) 5.2× | ✓ eager / ✗ fair |
| A1 | break-even 12–24 tokens; batch 64: 0.5–1.2× | ~24; 1.04× | ✓ |
| A1 | batch 1 / 16 tokens: 0.8–1.5× | eager 1.09×, fair 0.67× | ✓ eager / ✗ fair |
| A2 | NCM:AR steps per minute 0.7–1.3× | 0.17× | ✗ |
| A2 | Gen-PPL AR 15–30, NCM 40–120 (full length) | 18–20 / 68–78 | ✓ |
| A2 | NCM stutters 3–10× more | ≈17–19× (48 tok), up to ~30× full length | ✗ |
| A3 | NCM BLEU 26–32, faithful 45–65 % | 30.5 / 66.4 % | ✓ / ✗ (just above) |
| A3 | AR correct in blind check 60–85 % | 17–20 % | ✗ |
| B1 | k-means build ≤ 60 s | 75–120 s | ✗ |
| B1 | k=12: D384 95–97 %, D768 97–99 % | 95.9 / 95.7 % | ✓ / ✗ |
| B1 | dead codes < 5 % | 33 % coarse, 8 % fine | ✗ |
| B1 | decoder trick exact on 100 % | 100 % | ✓ |
| B2 | Gen-PPL ≤ 1.5× trained tokenizer | 1.9× | ✗ |
| B3 | BLEU 28–31, faithful 60–67 % | 26.7 / 61.8 % | ✗ / ✓ |
| B4 | German reconstruction 1–3 pts below English | −1.8 | ✓ |
| B4 | AR overfits from 60 min on (50 %) | no overfitting | ✗ |
| B4 | NCM:AR ×3–5 | ×7.2 | ✗ |
| S1 | NCM on P: 98–100 / 94–98 / 82–90 % | 99.4 / 96.4 / 86.15 | ✓ |
| S1 | two rules on F: 98–100 / 90–99 / 75–90 % | 100 / 97.5 / 90.0 | ✓ |
| S1 | NCM OOD (25 clues) 30–70 % | 37.5 % | ✓ |
| S1 | qwen3:8b no tool 0–15 % | 0 % | ✓ |
| S1 | qwen3:8b with tool 90–100 % | 22–58 % | ✗ |
| S1 | exact solver median < 10 ms | ≤ 2.2 ms, but 14 ms on X 23 | ✓ / ✗ |
| S1 | NCM 15–80 ms per board at batch 1 | 151 ms | ✗ |
| S1 | qwen3:8b time per puzzle 20–300 s | 49–62 s; 315 s with thinking | ✓ / ✗ |

Most misses lean the same way: we were too optimistic about NCM's training efficiency, about the training-free tokenizer, and about LLM tool use.

## 9 Limitations

- **Scale.** Small models: an ≈11M body in A2/A3, trained for 2–4 hours. We make no claim about large models or long training, a question the NCM paper also leaves open.
- **Shared GPU.** All timings are under logged foreign load. Three runs lost many steps to it:
  - A3 AR seed 1 made 29.8k steps against ≈61.7k for seeds 2 and 3. The blind check used this seed, which disadvantages AR.
  - B3 k-means seed 1 made 13.4k steps against ≈22.2k.
  - B4 NCM seed 1 made 5.2k steps against 11.0k.
- **Seeds rule.** The A2 plan said to add a third seed if two seeds differ by more than 10 %. NCM at lr 1e-3 (94.7 vs 83.5 at 48 tokens, 12.6 %) did not get one.
- **Learning-rate grids.** The best AR learning rate in B4 (3e-3) sits at the edge of its grid.
- **Recipe.** We used our own training loops. A better NCM recipe (Section 4) may narrow the gaps. The A3 tokenizer was trained with code that predates upstream fix #20 (EMA cluster-size initialisation).
- **Few seeds.** 2–3 seeds per arm. The blind check covers 30 items with an AI rater pair, not human annotators.
- **Judges.** Gen-PPL depends on the judge model: GPT-2-large for English, Qwen2.5-1.5B for German. German and English Gen-PPL values are therefore not comparable; only ratios are.
- **German corpus.** The free-text corpus (SkySyrup/tinystories_german, `argos-translate.txt`) turned out to mix translated stories with LLM-generated ones. It is not parallel to TinyStories.
- **Sudoku.** S2 used hard decisions at the October code base. Our F/X sets come from our own generator, not the paper's. The qwen runs used temperature 0 and a 12k-token thinking budget.

## 10 Conclusion

On a consumer GPU, NCM delivers what its design promises: low latency for single, long, fixed-length outputs. At equal compute and small scale, it writes clearly worse text than a same-shape AR model, in English and in German, unconditionally and conditionally.

Its tokenizer can be built without training in seconds and still loads into the official code, which is handy for experiments. But the trained tokenizer's coarse levels matter for generation quality.

The Sudoku result reproduces exactly. On inspection it matches two simple deduction rules and breaks just outside the training distribution. A small specialist does beat an 8B LLM that has no tools, and an exact solver beats both.

## Reproducibility and licences

- **Code:** `code/` (MIT). `run_all.sh` covers A, `run_b.sh` and `run_b4.sh` cover B, and `code/sudoku/` covers S1. Paths are configured through environment variables.
- **Raw scores:** in `results/raw/`.
- **Upstream:** HazyResearch/ncm (MIT) at `c702742`, with the official checkpoints from hazyresearch/ncm-checkpoints.
- **Data we do not redistribute:**
  - WebNLG-de (CC BY-NC-SA 4.0): numbers and code only; no data, outputs or weights.
  - The German story corpus: numbers and code only.
  - The paper's Sudoku boards: numbers only.
  - Our own Sudoku sets (F, X) are included in `code/sudoku/sets/` with md5 sums, and `code/sudoku/saetze_bauen.py` regenerates them from fixed seeds.
- **AI assistance:** experiments, analysis and this write-up were carried out with Claude (Anthropic) as a research assistant under the author's direction. The blind second rater in A3 was a separate, context-free model instance.

## References

- HazyResearch. *Next-Concept Modeling.* arXiv 2610.14162, 2026. Code: github.com/HazyResearch/ncm.
- G. Meola. *Training a Next-Concept Model on a single 12 GB GPU.* Research note v0.3, 2026. github.com/janlu89/ncm-12gb, doi:10.5281/zenodo.24749412.
- R. Eldan, Y. Li. *TinyStories.* 2023.
- WebNLG challenge data, German enriched version (v1.5), CC BY-NC-SA 4.0.
