# Sudoku sanity check (S1)

Scripts for `results/S1_sudoku.md`. File and variable names are German. This table maps the names to what they do.

| file | what it does |
|---|---|
| `saetze_bauen.py` | builds the fresh sets F (40/35/30 clues) and X_25 with seed 2026120201, and X_23 with `... 2026120223 x23`; writes jsonl and an md5 list. Our exact sets are in `sets/` (md5 in `sets/MD5.txt`) |
| `blind_schranke.py` | S0 barrier: naked single + hidden single until fixpoint, no search |
| `loeser_referenz.py` | S1: exact backtracking solver (pure Python) |
| `cpu_arme.py` | runs S0 and S1 over a set and writes a summary row |
| `p_konvert.py` | converts the paper's test boards (hazyresearch/ncm-datasets, `sudoku/*`) to our jsonl format |
| `ncm_lauf.py` | S2: official NCM Sudoku checkpoint per difficulty on a set (solved %, valid grids, ms per board, VRAM) |
| `qwen_arm.py` | S3/S4: qwen3:8b via an Ollama endpoint, with or without a `solve(grid)` tool (`--endpunkt` = endpoint, `--modell` = model, `--satz` = set) |
| `ueberlapp.py` | per-puzzle overlap: solved by NCM, by the rules, by both or by neither |
| `s1_queue.sh`, `s2_queue.sh` | the job queues we used; both stop at the first error |

Words you will see:

| German | English |
|---|---|
| Satz | set |
| leicht / mittel / schwer | easy / medium / hard |
| geloest | solved |
| gueltig | valid |
| Zellen | cells |
| Regeln | rules |
| Löser | solver |
| Werkzeug | tool |
| Denken | thinking |

**Running the queues:** `s1_queue.sh` (CPU arms + qwen, endpoint from `OLLAMA_ENDPOINT`) and `s2_queue.sh` (NCM)
run from this folder. `s2_queue.sh` expects `$NCM` to contain `venv/` (Python with torch), `ncm/` (the upstream
repository), `artifacts/sudoku/{easy,medium,hard}` and `data/sudoku/` (both from Hugging Face, see below). The
"medium" checkpoint on the X sets (21.0 / 12.0 %) was an extra run of `ncm_lauf.py` with `--satz sets/X_25.jsonl
--satz sets/X_23.jsonl`.

**Inputs not included:**
- The official checkpoints (`hazyresearch/ncm-checkpoints`, `sudoku/*`).
- The paper's boards (`hazyresearch/ncm-datasets`, `sudoku/*`).
- An Ollama server with `qwen3:8b`.

Check that the endpoint answers sensibly before a long run. One of our servers returned word salad.
