# A3 – Conditional generation at equal wall-clock: facts → German sentence (WebNLG-de, Nov 2026)

## Setup
- **Data:** WebNLG-de (enriched, v1.5) with placeholders (AGENT-1, PATIENT-1, BRIDGE-1 …).
  - 15,494 training pairs (facts → one German template sentence).
  - 794 dev entries with all references.
  - Compact vocabulary of 2,724 Qwen3 token ids.
  - Script: `code/a3/a3_prepare.py`.
  - The data is CC BY-NC-SA 4.0, so we publish numbers and code only, no data, outputs or weights.
- **Shared setup:** same body (6×384) for both arms, linearised facts as prefix (≤ 96 tokens), answer ≤ 64 tokens, batch 64, AdamW lr 3e-4.
  - The learning rate was not tuned, so that the dev set stays a clean test set.
  - Budget: **120 minutes** of pure training time, 3 seeds per arm, greedy decoding.
- **NCM:**
  - own tokenizer (11 levels [1,4,8,14,20,26,32,40,48,56,64], residual k-means initialisation + 15 min training, dev reconstruction 99.55 %; this time is *not* charged to NCM);
  - codes pre-computed once;
  - level 0 predicted (`predict_level0=true`).
- **AR:** GPT-2 6×384 with the facts as prompt.
- **Parameters:** NCM 15.5M trainable, AR 11.8M.

## Automatic scores (mean of 3 seeds, dev, n = 794)
**Faithful** = the output contains exactly the input's placeholders.

| minute | AR BLEU | AR chrF | AR faithful | NCM BLEU | NCM chrF | NCM faithful | NCM stutter (word) | NCM stutter (in-word) |
|---|---|---|---|---|---|---|---|---|
| 5 | 35.8 | 63.9 | 81.3 % | 15.4 | 43.0 | 30.8 % | 10.7 % | 6.7 % |
| 15 | 37.0 | 65.6 | 92.4 % | 23.5 | 53.9 | 42.8 % | 6.3 % | 2.9 % |
| 30 | 36.8 | 65.5 | 93.6 % | 25.9 | 57.8 | 51.8 % | 4.8 % | 2.1 % |
| 60 | 37.2 | 65.5 | 94.9 % | 28.9 | 60.7 | 60.2 % | 3.4 % | 1.4 % |
| 120 | **37.2** | **65.8** | **94.7 %** | **30.5** | **62.1** | **66.4 %** | 2.7 % | 0.9 % |

- AR stutter is ≤ 0.12 % at every checkpoint.
- Steps after 120 min: AR ~51k, NCM ~22k.
- The seeds agree closely: BLEU AR 36.2–37.7, NCM 30.5–30.7.

**Faithfulness by number of facts (120 min):**

| facts | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| AR | 100 % | 100 % | 99 % | 97 % | 88 % | 52 % | 9 % |
| NCM | 100 % | 91 % | 69 % | 36 % | 15 % | 3 % | 0 % |

AR is saturated after ~15 minutes. NCM is still improving at 120 minutes, but the gap widens sharply with the number of facts.

## Blind check (two raters)
- **Sample:** 30 dev entries with 2–5 facts whose *combination of relations never occurs in training*. AR and NCM outputs (seed 1, 120 min) were shuffled into A/B without model names.
- **Strict rule:** "correct" only if every fact is stated with the right placeholders, nothing is invented and the German is understandable.
- **Raters:** rater 1 (Claude, ratings saved before unblinding) and rater 2 (a fresh agent without context or key).

| | rater 1 | rater 2 | both "correct" |
|---|---|---|---|
| AR | 5/30 (17 %) | 6/30 (20 %) | 5/30 |
| NCM | 0/30 (0 %) | 1/30 (3 %) | 0/30 |

The raters agree on 58 of 60 judgements.

**Lesson:** placeholder faithfulness is only an *upper bound*. AR reaches 95 % on it, but only 17–20 % of its sentences on unseen fact combinations are actually correct. Most errors are swapped relations or a missing fact. Both models struggle here; NCM almost never succeeds.

## Our predictions vs. results
| prediction | result | |
|---|---|---|
| NCM 120 min BLEU 26–32, faithful 45–65 % | 30.5 / 66.4 % | ✓ (faithful at the edge) |
| AR BLEU 36–39, faithful ≥ 93 % | 37.2 / 94.7 % | ✓ |
| blind check NCM ≤ 50 % | 0–3 % | ✓ |
| blind check AR 60–85 % | 17–20 % | ✗ (far lower) |

## Limits
- Tiny models, one learning rate for both arms, 2 hours each.
- The blind check covers only 30 hard items (unseen relation combinations) with an AI rater pair, not human annotators.
