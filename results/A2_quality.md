# A2 – Language-model quality at equal wall-clock (TinyStories, RTX 3060 12 GB, shared, Nov 2026)

## Setup
- **Same for both arms:**
  - body: 6 layers × 384, ≈10.6M non-embedding parameters;
  - data: 3M pre-drawn 128-token windows;
  - batch: 64;
  - optimizer: AdamW (wd 0.01, β = 0.9/0.95, clip 1.0);
  - schedule: 300 warm-up steps, time-based cosine decay to 10 %;
  - bf16 autocast;
  - budget: **240 minutes of pure training time** (sampling and validation excluded).
- **NCM:**
  - trains on the official, **frozen** TinyStories tokenizer, which is an advantage for NCM: its tokenizer training is not charged;
  - codes are pre-computed once;
  - code corruption as in the released LM1B config (per-sample rate ~U(0,1), level 0 untouched);
  - upstream ships no training code, so the training loop is ours.
- **AR:** GPT-2 6×384, vocab 8192, input `[EOS] + window`.
- **Samples:** 128 unconditional samples per checkpoint, temperature 1, no top-k or top-p.
- **Scores:** Gen-PPL (GPT-2-large), unigram entropy, 4-gram novelty against 500k training windows, stutter rate (share of directly repeated words).
- **The same meter on three barriers:**
  - real validation text;
  - the same text word-shuffled;
  - one sentence repeated 10×.

### Learning rates (15-min pre-runs, seed 0, each arm judged by its own validation loss)
| | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|
| AR | 1.80 | **1.71** | 1.71 | – |
| NCM (loss on codes) | 5.99 | 5.25 | 4.97 | **4.96** |

We first ran NCM with 1e-3. The 3e-3 check showed this was too low, so we re-ran both NCM seeds with 1e-2. Both NCM settings are reported. The NCM curve is flat from 3e-3 on.

## Results after 240 minutes (2 seeds per arm)
**Length control.** AR always writes 128 tokens, while NCM and real text end at EOS. The main column therefore scores every text, barriers included, on its **first 48 tokens**. Full-length numbers are shown for reference.

| | steps | Gen-PPL (48 tok) | Gen-PPL (full) | entropy (48 tok) | 4-gram novelty | stutter |
|---|---|---|---|---|---|---|
| AR, lr 1e-3 | 130 k | **27.6 / 27.8** | 18.3 / 19.7 | 3.44 | 0.23 | 0.2 % |
| NCM, lr 1e-3 | 22.6 k | 94.7 / 83.5 | 77.6 / 68.2 | 3.14 / 3.23 | 0.44–0.47 | 3.0–3.4 % |
| NCM, lr 1e-2 | 22 k | 93.9 / 88.1 | 75.4 / 71.7 | 3.21 / 3.19 | 0.44–0.46 | 3.6 % |
| *barrier: real text* | | *19.5* | *12.2* | *3.28* | *0.19* | *0.2 %* |
| *barrier: words shuffled* | | *943* | *596* | *3.28* | *0.98* | *1.6 %* |
| *barrier: one sentence ×10* | | *4.1* | *1.9* | *2.02* | *0.45* | *6.4 %* |

Over training (Gen-PPL at 48 tokens, mean of 2 seeds): AR 34 → 28; NCM (lr 1e-3) 179 → 89. The gap shrinks, but slowly.

## Findings
1. **AR comes close to real text.** Its Gen-PPL is 1.4× that of real text, and its entropy and novelty are about the same. **NCM sits at ~4.5× real text**, with slightly lower entropy.
2. **NCM's higher novelty is not a strength.** It comes with a stutter rate 15–30× that of AR (depending on length control), which is *higher than word-shuffled text*. Most "new" 4-grams are errors.
3. **Tuning is not the issue.** The better learning rate lowers NCM's validation loss a little but leaves Gen-PPL unchanged.
4. **Length control matters, but not much.** The gap shrinks from ×3.8 (full length) to ×3.2.
5. **Cost per step.** An NCM step costs ~5.8× an AR step here: the generator works on 641 code positions instead of 128 tokens. In 240 minutes NCM makes 22k steps, AR 130k.

## Our predictions (written before the runs) vs. results
| prediction | result | |
|---|---|---|
| steps per minute NCM:AR 0.7–1.3× | 0.17× | ✗ |
| Gen-PPL AR 15–30 | 18–20 (full), 28 (48 tok) | ✓ |
| Gen-PPL NCM 40–120 | 68–78 (full), 84–95 (48 tok) | ✓ |
| gap shrinks but does not close | yes | ✓ |
| NCM stutters 3–10× more often | 15–28× | ✗ (worse) |

## Limits
- Small models (~11M body), 4 hours each, one shared GPU.
  - Foreign load is logged.
  - One NCM run hit OOM under foreign load and was repeated with micro-batch 32 (same batch of 64 via gradient accumulation).
- Gen-PPL depends on the judge model (GPT-2-large); stutter is a simple word-repeat measure.
- We do not know whether this changes for large models and long training.
