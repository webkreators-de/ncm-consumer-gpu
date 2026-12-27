# S1 – Sudoku sanity check (RTX 3060 12 GB + CPU, Dec 2026)

**Question:** the NCM paper reports 86.1 % solved on "hard" Sudoku (30 clues) with a 25M-parameter model, against 1.0 % for a same-size AR model writing left to right.
- Does that show planning?
- Does a small specialist beat a general LLM?

Code: `code/sudoku/`. Raw summaries: `raw/sudoku/`. The narrative is in the paper, Section 7.

## Sets
| set | source | size |
|---|---|---|
| P easy / medium / hard | the paper's test boards (40 / 35 / 30 clues), hazyresearch/ncm-datasets | 2,000 each |
| F easy / medium / hard | our own generator, unique solutions, md5-sealed before the run | 200 each |
| X 25 / X 23 | our own generator, fewer clues than in training (out of distribution) | 200 each |

A 20-clue set was planned but was not reachable with our generator.

## Arms
- **S0:** two textbook rules without search, until fixpoint: naked single, hidden single.
- **S1:** an exact backtracking solver in pure Python.
- **S2:** the official NCM checkpoint per difficulty, at upstream commit `c702742`, with greedy, hard decisions.
- **S3:** qwen3:8b via Ollama, temperature 0, no tool. Thinking off (8k-token limit), plus one run with thinking on (12k).
- **S4:** qwen3:8b with a `solve(grid)` tool.

## Results – solved (%)
| arm | P easy | P medium | P hard | F easy | F medium | F hard | X 25 | X 23 |
|---|---|---|---|---|---|---|---|---|
| S0 two rules, no search | 99.9 | 98.8 | 85.5 | 100 | 97.5 | 90.0 | 47.0 | 47.5 |
| S1 exact solver | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| S2 NCM | 99.4 | 96.4 | **86.15** | 100 | 93.5 | 88.5 | 37.5 | 30.5 |
| *NCM, paper* | *99.5* | *96.5* | *86.1* | | | | | |
| S3 qwen3:8b, no tool | | | | 0 | 0 | 0 | | |
| S3 with thinking | | | | | | 0 | | |
| S4 qwen3:8b + tool | | | | 58 | 36 | 22 | | |

- The X columns use the "hard" checkpoint; the "medium" checkpoint gets 21.0 / 12.0 % there (`raw/sudoku/s2_ncm_mittel_x.json`).
- The qwen arms used 100 puzzles per set.

## Which puzzles does each solve? NCM vs the two rules
| set | both | NCM only | rules only | neither |
|---|---|---|---|---|
| P medium (2,000) | 1,914 | 14 | 62 | 10 |
| P hard (2,000) | 1,579 | 144 | 130 | 147 |
| F hard (200) | 165 | 12 | 15 | 8 |
| X 25 (200) | 52 | 23 | 42 | 83 |
| X 23 (200) | 40 | 21 | 55 | 84 |

## qwen3:8b in detail (100 puzzles per set)
| | easy | medium | hard |
|---|---|---|---|
| S3: cells correct | 53 % | 48 % | 42 % |
| S3: clues altered (of 100) | 54 | 56 | 60 |
| S3: hit the 8,192-token limit | 24 | 24 | 23 |
| S3: median time per puzzle | 62 s | 62 s | 49 s |
| S3 with thinking: hit the 12k limit without an answer | – | – | 100 of 100 (median 315 s) |
| S4: tool called | 99 | 96 | 95 |
| S4: **grid passed to the tool correctly** | 57 | 35 | 22 |
| S4: solved | 58 | 36 | 22 |
| S4: median time per puzzle | 6.4 s | 7.3 s | 7.7 s |

## Speed and memory
| | load time | VRAM after load / peak | per board, batch 128 | per board, batch 1 |
|---|---|---|---|---|
| NCM (RTX 3060, old Xeon host) | 1.0 s | 156 MB / 1.2 GB | 16 ms | 151 ms |
| exact solver (CPU) | – | – | median ≈2 ms (in-distribution), 14 ms on X 23 | same |
| qwen3:8b | – | ~6.3 GB | – | 50–60 s without tool, ~7 s with tool |

## Reading
1. **The paper's number reproduces exactly** (86.15 vs 86.1 %).
2. **NCM lands at the level of two deduction rules without search.** It is not a pure rule imitation: per puzzle, each solves some that the other misses. It is still no evidence for planning.
   - The authors' README (since 23 Nov 2026) reports 90.05 % on hard with soft decisions, which we did not evaluate. That is still within 5 points of the rule barrier on P.
3. **The specialist is brittle.** With 5–7 fewer clues than in training, it falls below the two rules.
4. **A small specialist beats an 8B LLM without tools** (88.5 vs 0 % on F hard, with 156 MB loaded and a 1.2 GB peak against ~6.3 GB). A short exact solver beats both.
5. **With a tool, the LLM fails at the hand-over, not the decision.** It calls the tool almost always but copies the 81 digits wrongly in most cases; 16 / 25 / 33 % of the runs also hit the token limit. Passing data by reference is the obvious fix (not measured).
