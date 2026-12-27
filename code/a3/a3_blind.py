"""A3 blind check: 30 dev entries whose relation combination never occurs in training (sizes 2-5),
AR and NCM output (seed 1, 120 min) shuffled as A/B. Writes a rating sheet without model names
and a separate key. Raters answer per output: correct (all facts, nothing invented, readable German) yes/no.

  python a3_blind.py <data.pkl> <hyps_dir> <out_dir>
"""
import sys, json, pickle, random, os

data_p, hyp_dir, out = sys.argv[1:4]
d = pickle.load(open(data_p, "rb"))
seen = {tuple(sorted(r for _, r, _ in e["tripel"])) for e in d["train_eintraege"]}
ar = json.load(open(f"{hyp_dir}/hyps_ar_s1_120.json", encoding="utf-8"))
ncm = json.load(open(f"{hyp_dir}/hyps_gen_s1_120.json", encoding="utf-8"))
rng = random.Random(20261123)
pool = {}
for i, e in enumerate(d["dev"]):
    rels = tuple(sorted(r for _, r, _ in e["tripel"]))
    if 2 <= e["groesse"] <= 5 and rels not in seen:
        pool.setdefault(e["groesse"], []).append(i)
pick = []
for size, n in ((2, 7), (3, 8), (4, 8), (5, 7)):
    pick += rng.sample(pool[size], min(n, len(pool[size])))
rng.shuffle(pick)
os.makedirs(out, exist_ok=True)
sheet, key = ["# Blind sheet A3 (facts -> German sentence)\n",
              "Per output: **correct** = every fact stated with the right placeholders, nothing invented, "
              "understandable German. Placeholders (AGENT-1 ...) count as names. One line per output: `No A yes|no`.\n"], {}
for k, i in enumerate(pick, 1):
    e = d["dev"][i]
    pair = [("ar", ar[i]), ("ncm", ncm[i])]; rng.shuffle(pair)
    key[k] = dict(dev_index=i, size=e["groesse"], A=pair[0][0], B=pair[1][0])
    facts = "\n".join(f"  - {a} | {r} | {b}" for a, r, b in e["tripel"])
    sheet.append(f"## {k}\nFacts:\n{facts}\n\n- **A:** {pair[0][1]}\n- **B:** {pair[1][1]}\n")
open(f"{out}/blind_sheet.md", "w", encoding="utf-8").write("\n".join(sheet))
json.dump(key, open(f"{out}/blind_key.json", "w"), indent=1)
print("entries", len(pick), "pool sizes", {s: len(v) for s, v in pool.items()})
