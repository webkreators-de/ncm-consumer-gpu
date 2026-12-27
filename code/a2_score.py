"""A2 step 3: score saved samples. Never read Gen-PPL alone: entropy, novelty, stutter and length come with it,
and the same meter is applied to three blind barriers (real text, word-shuffled text, one sentence repeated 10x).

  python a2_score.py <out.json> <run_tag> [<run_tag> ...]
"""
import os, json, math, random, re, sys, glob
from collections import Counter
from common import *
import numpy as np
from evaluation.gen_ppl import generation_perplexity
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT, TAGS = sys.argv[1], sys.argv[2:]
tk, _ = load_official_tokenizer()
EOS, PAD = tk.pre_tokenizer.eos_token_id, tk.pre_tokenizer.pad_token_id
JUDGE = os.environ.get("JUDGE", "gpt2-large")          # B4 (German): a multilingual judge, e.g. Qwen/Qwen2.5-1.5B
JCACHE = os.environ.get("JUDGE_CACHE") or None
gtok = AutoTokenizer.from_pretrained(JUDGE, cache_dir=JCACHE)
glm = AutoModelForCausalLM.from_pretrained(JUDGE, torch_dtype=torch.float16, cache_dir=JCACHE).to(dev).eval()

# ---- 4-gram index of the training windows (novelty = share of sample 4-grams never seen in training) ----
tr = np.load(f"{WORK}/train_tokens.npy", mmap_mode="r")
N_IDX = min(len(tr), int(os.environ.get("NOVELTY_WINDOWS", "500000")))
P1, P2, P3 = np.uint64(8192), np.uint64(8192 ** 2), np.uint64(8192 ** 3)


def grams4(a):   # a: (n, L) uint16 -> unique uint64 codes of all 4-grams
    a = a.astype(np.uint64)
    return a[:, :-3] * P3 + a[:, 1:-2] * P2 + a[:, 2:-1] * P1 + a[:, 3:]


idx_parts = [np.unique(grams4(np.asarray(tr[i:i + 50000]))) for i in range(0, N_IDX, 50000)]
IDX = np.unique(np.concatenate(idx_parts)); del idx_parts
print("4-gram index", len(IDX), flush=True)


def novelty(ids_list):
    v = []
    for ids in ids_list:
        if len(ids) < 4:
            continue
        g = grams4(np.array([ids], dtype=np.uint16))[0]
        pos = np.searchsorted(IDX, g).clip(max=len(IDX) - 1)
        v.append(float(np.mean(IDX[pos] != g)))
    return float(np.mean(v)) if v else float("nan")


def clean(ids):
    ids = list(ids)
    if EOS in ids:
        ids = ids[:ids.index(EOS)]
    ids = [t for t in ids if t not in (EOS, PAD)]
    return ids[:CUT] if CUT else ids


CUT = int(os.environ.get("CUT_TOKENS", "0"))   # length control: score every text (also barriers) on its first CUT tokens


def entropy(ids):
    c, m = Counter(ids), len(ids)
    return -sum(v / m * math.log(v / m) for v in c.values()) if m else 0.0


WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*" if os.environ.get("PRE_TOK") else r"[a-z']+")   # German: umlauts


def stutter(text):
    w = WORD.findall(text.lower())
    return sum(a == b for a, b in zip(w, w[1:])) / max(1, len(w) - 1), len(w)


def score_texts(texts, ids_list):
    texts = [t if t.strip() else "." for t in texts]
    with torch.no_grad():
        ppl = generation_perplexity(glm, gtok, [""] * len(texts), texts, batch_size=int(os.environ.get("JUDGE_BS", "32")), device=dev).mean_ppl
    st = [stutter(t) for t in texts]
    return dict(genppl=float(ppl), entropy=float(np.mean([entropy(i) for i in ids_list])),
                novelty_4gram=novelty(ids_list), stutter_rate=float(np.mean([s[0] for s in st])),
                share_with_stutter=float(np.mean([s[0] > 0 for s in st])),
                words=float(np.mean([s[1] for s in st])), tokens=float(np.mean([len(i) for i in ids_list])),
                n=len(texts))


res = {"barriers": {}, "runs": {}}
va = np.load(f"{WORK}/val_tokens.npy")[:128]
real_ids = [clean(r) for r in va.tolist()]
real = [tk.pre_tokenizer.decode(i) for i in real_ids]
rng = random.Random(3)
shuf = []
for t in real:
    w = t.split(); rng.shuffle(w); shuf.append(" ".join(w))
rep = [(t.split(".")[0] + ". ") * 10 for t in real]
for name, texts in (("real_text", real), ("word_shuffled", shuf), ("one_sentence_x10", rep)):
    ids = [tk.pre_tokenizer.encode(t)[:CUT or 128] for t in texts]
    if CUT:
        texts = [tk.pre_tokenizer.decode(i) for i in ids]
    res["barriers"][name] = score_texts(texts, ids)
    print(name, res["barriers"][name], flush=True)

for tag in TAGS:
    d = f"{WORK}/runs/{tag}"
    log = json.load(open(f"{d}/log.json"))
    rows = []
    for f in sorted(glob.glob(f"{d}/samples_*.json"), key=lambda p: int(re.findall(r"(\d+)\.json", p)[0])):
        minute = int(re.findall(r"(\d+)\.json", f)[0])
        ids = [clean(r) for r in json.load(open(f))]
        texts = [tk.pre_tokenizer.decode(i) for i in ids]
        r = score_texts(texts, ids); r["minute"] = minute
        ck = [c for c in log["checkpoints"] if int(c["minute"]) == minute]
        if ck:
            r.update(step=ck[0]["step"], val_loss=ck[0]["val_loss"])
        r["examples"] = texts[:3]
        rows.append(r); print(tag, minute, {k: v for k, v in r.items() if k != "examples"}, flush=True)
    res["runs"][tag] = dict(arm=log["arm"], lr=log["lr"], seed=log["seed"], steps=log["steps"],
                            params_trainable_M=log["params_trainable_M"],
                            params_non_embedding_M=log["params_trainable_non_embedding_M"], points=rows)
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print("DONE", OUT)
