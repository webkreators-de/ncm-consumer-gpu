# Next-Concept Models on a consumer GPU

Independent measurements of [Next-Concept Modeling (NCM)](https://arxiv.org/abs/2610.14162)
([code](https://github.com/HazyResearch/ncm), MIT) on a single, shared RTX 3060 (12 GB):
speed and quality against autoregressive (AR) transformers of the same shape, a **training-free NCM tokenizer**, and a
**Sudoku sanity check** of the paper's headline result.

📄 **Paper:** [`paper/paper.pdf`](paper/paper.pdf) (Markdown: [`paper/PAPER.md`](paper/PAPER.md))

## Results in one table

| question | AR | NCM |
|---|---|---|
| A1: ms for 128 tokens, batch 1, both as CUDA graph | 266 | **51** (5.2× faster) |
| A1: ms for 16 tokens, batch 1 | **34** | 51 (AR faster) |
| A1: batch 64, 128 tokens | 1 660 | 1 596 (equal) |
| A2: Gen-PPL after 240 min, first 48 tokens (real text: 19.5) | **27.7** | 84–95 |
| A3: facts → German sentence, BLEU / placeholder faithfulness | **37.2 / 95 %** | 30.5 / 66 % |
| A3: blind check, unseen fact combinations, both raters say correct | **5/30** | 0/30 |

| training-free tokenizer (B) | k-means, 0 gradient steps | official / trained |
|---|---|---|
| reconstruction, all 12 levels (English / German) | 96.7 % / 94.9 % in < 2 min | ≈100 % after hours of training |
| loads into the unmodified upstream `VQVAE` | yes | yes |
| generator on it: facts → sentence BLEU | 26.7 | 30.5 |
| generator on it: TinyStories Gen-PPL (48 tok, 240 min) | 173 | 91 |

| Sudoku, solved % (S1) | paper boards, hard | fresh, hard | fresh, 23 clues (OOD) |
|---|---|---|---|
| NCM, official 25M checkpoint | 86.15 (paper: 86.1) | 88.5 | 30.5 |
| two textbook rules, **no search** | 85.5 | 90.0 | 47.5 |
| exact solver (CPU, median ≈2 ms; 14 ms on 23 clues) | 100 | 100 | 100 |
| qwen3:8b, no tool / with solver tool | – | 0 / 22 | – |

**In short:**
- NCM is a real speed win for **single requests with long outputs** (> ~24 tokens). It is no win for short outputs
  or large batches, and about 40 % of the often-quoted 8–9× is AR framework overhead.
- At equal training time on this scale, NCM writes clearly worse text than AR, in English and German.
- An NCM tokenizer can be built **without training** in seconds (`code/kmeans_tok.py`). It works, but generators
  on it are worse than on a trained tokenizer, most likely because its coarse levels carry less meaning.
- The Sudoku result reproduces exactly, but it matches two deduction rules without search and breaks with a few
  clues fewer than in training. A small specialist beats an 8B LLM *without tools*; an exact solver beats both.
  With a solver tool, the 8B LLM fails at copying the grid into the call, not at deciding to use the tool.

Details: [`results/`](results/) (one file per block), raw scores in `results/raw/`.

## Related work
[G. Meola, *ncm-12gb*](https://github.com/janlu89/ncm-12gb) trains both NCM stages from scratch on a 12 GB GPU and
documents a training recipe and the gap to the official tokenizer. It is complementary to this repository: there,
how to train NCM well on small hardware; here, NCM against AR at equal compute, speed, German, a zero-gradient
tokenizer, and the Sudoku check.

## What we did to keep it fair
- **Speed:**
  - Both sides were timed eagerly *and* as CUDA graphs.
  - NCM's tokenizer decoder is included in the time.
  - AR is forced to the full length, which favours NCM.
- **Training:**
  - Same body (6×384), same data windows, batch 64 and optimizer for both arms.
  - Budget counted in pure training seconds.
  - Learning rates tuned per arm on a short pre-run; NCM was tuned further after we found the first grid too narrow.
- **Scoring:**
  - Gen-PPL is never reported alone; entropy, novelty, stutter and length come with it.
  - The same meter is run on three blind barriers (real text, word-shuffled text, one sentence ×10).
  - A length-controlled re-score covers the fact that AR always writes the full window.
- **Blind checks:**
  - Sudoku: a rule-based barrier, and fresh puzzle sets sealed by md5 before the run.
  - A3: blind A/B items, rater 1's judgements saved before unblinding, rater 2 a fresh agent without context.
- **Predictions:** written down before the runs. The paper lists all of them: 15 hits, 17 misses.

## Reproduce

```bash
git clone https://github.com/HazyResearch/ncm            # NCM_REPO (we used commit c702742)
# official TinyStories checkpoint -> NCM_CKPT, TinyStories BPE-8192 .bin files -> TS_DATA (see the NCM README)
# WebNLG-de (Castro Ferreira et al., INLG 2018): https://github.com/ThiagoCF05/webnlg  (data/v1.5/de) -> WEBNLG_DE
cd code
NCM_REPO=... NCM_CKPT=... TS_DATA=... WEBNLG_DE=... bash run_all.sh      # A1-A3, about 3 days on a 3060
bash run_b.sh                                                            # B1-B3 (after A)
python b4_text.py argos-translate.txt work/b4/data                       # B4 corpus (SkySyrup/tinystories_german)
bash run_b4.sh                                                           # B4
```

The Sudoku study has its own scripts and notes in [`code/sudoku/`](code/sudoku/).

**Environment:** PyTorch 2.5.1 (CUDA 12.1), transformers 4.55.4, sacrebleu, tokenizers.

**Notes:**
- Every process runs under a hard memory limit (`MEM_LIMIT_GB`), because our machine is shared.
- Jobs wait until enough GPU memory is free.
- Upstream ships no training code, so `a2_train.py` and `a3/a3_train.py` contain our own training loops.
- `run_all.sh` picks each learning rate automatically from the pre-runs. Our published NCM runs differ: `ncm_s*`
  used lr 1e-3 (best of the first, narrower grid) and `ncm2_s*` used lr 1e-2 (after widening it). To repeat them
  exactly, call `a2_train.py ncm <lr> 240 <seed> <name> 15,30,60,120,240` by hand.
- `paper/make_figures.py` redraws the four figures from `results/raw/`, and `paper/build_pdf.py` renders the PDF.
- `run_all.sh` picks each learning rate automatically from the pre-runs. Our published NCM runs differ: `ncm_s*`
  used lr 1e-3 (best of the first, narrower grid) and `ncm2_s*` used lr 1e-2 (after widening it). To repeat them
  exactly, call `a2_train.py ncm <lr> 240 <seed> <name> 15,30,60,120,240` by hand.
- `paper/make_figures.py` redraws the four figures from `results/raw/`, and `paper/build_pdf.py` renders the PDF.

| file | what it does |
|---|---|
| `a1_speed.py` | eager matrix: length {16,32,64,128} × batch {1,4,16,64}, NCM vs. AR (same shape) vs. TinyStories-33M |
| `a1b_overhead.py` | AR three ways: `generate()`, lean loop with KV cache, CUDA graph |
| `a1c_ncm_graph.py` | NCM eager vs. the whole generate + decode captured as one CUDA graph |
| `a2_prepare.py` | draws 128-token windows, pre-computes NCM codes with the frozen tokenizer |
| `a2_train.py` | trains one arm for a fixed wall-clock budget, saves samples per checkpoint |
| `a2_score.py` | Gen-PPL + entropy + novelty + stutter + barriers (`CUT_TOKENS` for length control, `JUDGE` for the judge model) |
| `a3/a3_prepare.py` | WebNLG-de → placeholder pairs + compact vocabulary |
| `a3/a3_train.py` | NCM tokenizer (`tok`, `tokkm`), NCM generator (`gen`), AR (`ar`); BLEU/chrF/faithfulness per checkpoint |
| `a3/a3_blind.py` | builds the blind A/B rating sheet for unseen fact combinations |
| `kmeans_tok.py` | **training-free NCM tokenizer**: windows of token ids in, upstream-loadable `tokenizer.pt` out |
| `b1_recon.py` | token accuracy after k levels, official vs. k-means variants |
| `b4_text.py` | cleans the German story corpus and trains a byte-level BPE-8192 |
| `sudoku/` | puzzle sets, rule barrier, exact solver, NCM and LLM arms (see its README) |

## Honesty notes
- **Scale and hardware:**
  - The models are small (≈11M body) and trained for hours, not days.
  - The GPU is shared, so timings are "under foreign load" (logged per point).
  - We do not know whether any of this transfers to large models.
- **Advantages given to NCM:**
  - In A2, NCM uses the official, pre-trained tokenizer.
  - In A3, the 15 minutes of NCM tokenizer training are not charged to NCM.
- **Recipe:** our NCM training loop is our own. Meola (ncm-12gb) found that a retuned recipe helps a lot at small
  budgets, mostly via the learning rate, which we searched up to 1e-2.
- **Blind check:** the raters are AI models (two independent Claude instances), not human annotators, and the item
  count is small (30).
- **Data licences:** for WebNLG-de (CC BY-NC-SA 4.0), the German story corpus and the paper's Sudoku boards we
  publish numbers and code only, with no data, model outputs or weights. The raw scores do include a few TinyStories
  samples, and `code/sudoku/sets/` holds our own generated puzzles.
- **AI assistance:** the experiments and write-up were done with Claude (Anthropic) as a research assistant.

## License
MIT (see `LICENSE`). Built on HazyResearch/ncm (MIT).

Made by [webkreators](https://webkreators.de) · November–December 2026
