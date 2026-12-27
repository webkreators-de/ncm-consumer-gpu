"""Redraw the four paper figures from results/raw (Sudoku and A1 values are the tables in the paper)."""
import json, os, re, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(HERE, "..", "results", "raw")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C = {"ar": "#1f5fa8", "ncm": "#c0392b", "km": "#e08e0b", "real": "#555555", "rule": "#7f8c8d",
     "solver": "#27ae60", "qwen": "#8e44ad"}

# --- Fig 1: A1 fair speed factor (NCM vs AR, both CUDA graphs) ---
L = [16, 32, 64, 128]
f1 = [0.67, 1.34, 2.60, 5.19]; f16 = [0.19, 0.38, 0.75, 1.50]
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(L, f1, "o-", color=C["ncm"], label="batch 1")
ax.plot(L, f16, "s-", color=C["km"], label="batch 16")
ax.plot([128], [1.04], "^", color=C["real"], label="batch 64")
ax.axhline(1, color="k", lw=0.8, ls="--")
ax.set_xscale("log", base=2); ax.set_xticks(L); ax.set_xticklabels(L)
ax.set_xlabel("output length (tokens)"); ax.set_ylabel("NCM speed-up over AR (×)")
ax.set_title("A1: speed, both sides as CUDA graphs (RTX 3060)")
ax.text(17, 1.12, "AR faster below the line", fontsize=8, color="#333")
ax.legend(frameon=False); fig.savefig(f"{OUT}/fig1_speed.png"); plt.close(fig)

# --- Fig 2: Gen-PPL (first 48 tokens) over training time, TinyStories ---
def runs(files):
    R = {}
    for f in files:
        for k, v in json.load(open(os.path.join(E, f)))["runs"].items():
            R[k] = v
    return R
R = runs(["a2_scores_cut48.json", "b/b2_scores_cut48.json"])
def curve(prefix):
    rs = [v for k, v in R.items() if re.fullmatch(prefix + r"_s\d", k)]
    mins = sorted({p["minute"] for r in rs for p in r["points"]})
    return mins, [np.mean([p["genppl"] for r in rs for p in r["points"] if p["minute"] == m]) for m in mins]
fig, ax = plt.subplots(figsize=(5, 3.2))
for key, lab, col in [("ar", "AR (same body)", C["ar"]), ("ncm2", "NCM, official tokenizer", C["ncm"]),
                      ("kmncm", "NCM, training-free tokenizer", C["km"])]:
    m, y = curve(key); ax.plot(m, y, "o-", color=col, label=lab)
real = json.load(open(os.path.join(E, "a2_scores_cut48.json")))["barriers"]["real_text"]["genppl"]
ax.axhline(real, color=C["real"], ls=":", label=f"real text ({real:.1f})")
ax.set_xscale("log", base=2); ax.set_xticks([15, 30, 60, 120, 240]); ax.set_xticklabels([15, 30, 60, 120, 240])
ax.set_yscale("log"); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_yticks([20, 30, 50, 100, 200, 300]); ax.set_yticklabels([20, 30, 50, 100, 200, 300])
ax.set_xlabel("pure training time (minutes)"); ax.set_ylabel("Gen-PPL, first 48 tokens (lower is better)")
ax.set_title("A2/B2: TinyStories, equal wall-clock, 2 seeds each")
ax.legend(frameon=False, fontsize=8); fig.savefig(f"{OUT}/fig2_genppl.png"); plt.close(fig)

# --- Fig 3: reconstruction accuracy vs number of levels ---
b1 = json.load(open(os.path.join(E, "b/b1_recon.json"))); b4 = json.load(open(os.path.join(E, "b/b4_recon.json")))
k = np.arange(1, 13)
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(k, 100 * np.array(b1["variants"]["official"]["acc"]), "o-", color=C["ncm"], label="official (trained), English")
km = np.mean([x["acc"] for x in b1["variants"]["km_d384_last8192"]], axis=0)
ax.plot(k, 100 * km, "s-", color=C["km"], label="k-means, 0 gradient steps, English")
kd = np.mean([x["acc"] for x in b4["variants"]["km_d384_last8192"]], axis=0)
ax.plot(k, 100 * kd, "^--", color=C["ar"], label="k-means, 0 gradient steps, German")
ax.axhline(100 * b1["barrier_most_frequent_token"], color=C["real"], ls=":", label="most frequent token")
ax.set_xlabel("levels used (of 12)"); ax.set_ylabel("token accuracy (%)"); ax.set_xticks(k)
ax.set_title("B1/B4: reconstruction from the first k levels")
ax.legend(frameon=False, fontsize=8); fig.savefig(f"{OUT}/fig3_recon.png"); plt.close(fig)

# --- Fig 4: Sudoku, solved (%) ---
sets = ["easy\n(40 clues)", "medium\n(35)", "hard\n(30)", "25 clues\n(OOD)", "23 clues\n(OOD)"]
data = [("exact solver (CPU, ~2 ms)", [100, 100, 100, 100, 100], C["solver"]),
        ("two simple rules, no search", [100, 97.5, 90.0, 47.0, 47.5], C["rule"]),
        ("NCM, official 25M checkpoint", [100, 93.5, 88.5, 37.5, 30.5], C["ncm"]),
        ("qwen3:8b + solver tool", [58, 36, 22, np.nan, np.nan], C["qwen"]),
        ("qwen3:8b, no tool", [0, 0, 0, np.nan, np.nan], C["ar"])]
x = np.arange(len(sets)); w = 0.16
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for i, (lab, ys, col) in enumerate(data):
    ax.bar(x + (i - 2) * w, ys, w, label=lab, color=col)
ax.set_xticks(x); ax.set_xticklabels(sets); ax.set_ylabel("solved (%)"); ax.set_ylim(0, 105)
ax.set_title("S1: fresh Sudoku sets (200 each; qwen: 100 each, OOD not run)")
ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.savefig(f"{OUT}/fig4_sudoku.png"); plt.close(fig)
print("figures written:", sorted(os.listdir(OUT)))
