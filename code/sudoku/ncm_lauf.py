"""S1 Arm S2: offizieller NCM-Sudoku-Checkpoint auf beliebigen Saetzen (Paper-Pickles oder eigene JSONL).
Kern wie ncm/scripts/eval_shard.py (gierig, 12 Ebenen), plus Zeit- und Lade-Messung.
Aufruf (im ncm-Ordner, NCM_ROOT gesetzt):
  python ncm_lauf.py --stufe hard --ck <artifacts/sudoku/hard> --satz <datei> [--satz ...] --aus <json>
Satz: *.pickle-Paar (puzzles.pickle; solutions.pickle daneben) oder *.jsonl (puzzle/solution 81 Zeichen).
"""
import argparse, json, os, pickle, sys, time
import torch
from omegaconf import OmegaConf
sys.path.insert(0, os.environ.get("NCM_ROOT", os.getcwd()))
from models.next_concept import NextConceptTransformer
from tokenization.vqvae_tokenizer import VQVAETokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--stufe", required=True)
ap.add_argument("--ck", required=True)
ap.add_argument("--satz", action="append", required=True)
ap.add_argument("--aus", required=True)
ap.add_argument("--bs", type=int, default=128)
a = ap.parse_args()

t0 = time.time()
CFG = OmegaConf.load(os.path.join(a.ck, "config.yaml"))
CFG.tokenizer.vqvae.checkpoint_path = os.path.join(a.ck, CFG.checkpoints.tokenizer)
tk = VQVAETokenizer.from_config(CFG.tokenizer)
tk.vqvae = tk.vqvae.cuda().eval()
net = NextConceptTransformer(vqvae_local=tk.vqvae, config=CFG.model).cuda()
sd = torch.load(os.path.join(a.ck, CFG.checkpoints.generator), map_location="cpu", weights_only=False)
net.load_state_dict(sd["model"], strict=True)
net.eval()
torch.cuda.synchronize()
ladezeit = time.time() - t0
P = int(CFG.model.prefix_len)
PT = tk.pre_tokenizer
G = CFG.generation


def text_aus_81(s):
    """81 Zeichen (0 = leer) -> Paper-Textform. Format wird gegen die Paper-Pickles geprueft (pruefe_format)."""
    zeilen = ["".join("_" if c == "0" else c for c in s[r * 9:r * 9 + 9]) for r in range(9)]
    return zeilen


def lade(pfad):
    if pfad.endswith(".pickle"):
        items = pickle.load(open(pfad, "rb"))
        refs = pickle.load(open(pfad.replace("puzzles.pickle", "solutions.pickle"), "rb"))
        return [list(x) for x in items], [r if isinstance(r, str) else PT.decode(r, skip_special_tokens=True) for r in refs]
    rs = [json.loads(z) for z in open(pfad, encoding="utf-8") if z.strip()]
    items, refs = [], []
    for r in rs:
        items.append(PT.encode(FORMAT_PUZ(text_aus_81(r["puzzle"]))))
        refs.append(FORMAT_SOL(text_aus_81(r["solution"])))
    return items, refs


# Format laut Paper-Pickles (02.12. geprueft): Raetsel "<BOS>" + 9 Zeilen mit "|" + "<BOS>" (91 Token),
# Loesung 9 Zeilen mit "|" (89 Token). Selbstprobe unten gegen die Paper-Pickles.
FORMAT_PUZ = lambda z: "B" + "|".join(z) + "B"
FORMAT_SOL = lambda z: "|".join(z)


def selbstprobe():
    ppath = [p for p in a.satz if p.endswith(".pickle")]
    if not ppath:
        return
    items = pickle.load(open(ppath[0], "rb"))[:50]
    for it in items:
        txt = PT.decode(it, skip_special_tokens=True).replace("|", "")
        s81 = "".join("0" if c == "_" else c for c in txt)
        assert len(s81) == 81, s81
        assert PT.encode(FORMAT_PUZ(text_aus_81(s81))) == list(it), "Formatfehler eigene Kodierung"
    print("Selbstprobe Format ok (50 Paper-Raetsel)", flush=True)


def gen(batch):
    x = torch.tensor([(it[:P] + [PT.pad_token_id or 0] * P)[:P] for it in batch], device="cuda")
    with torch.no_grad():
        g = net.generate(None, x, temperature=float(G.temperature), top_k=int(G.top_k), top_p=float(G.top_p),
                         cfg_scale=float(G.cfg_scale), cfg_null_eos=PT.eos_token_id)
        _, zl = tk.vqvae.vq.idx_to_zhats(g, return_zlevels=True)
        ids = tk.vqvae.decoder(zl[-1]).argmax(-1).tolist()
    return [PT.decode(r, skip_special_tokens=True) for r in ids]


def gueltig(t):
    g = t.replace("|", "")
    if len(g) != 81 or not g.isdigit() or "0" in g:
        return False
    rows = [g[i * 9:i * 9 + 9] for i in range(9)]
    cols = ["".join(r[j] for r in rows) for j in range(9)]
    boxes = ["".join(rows[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)) for br in (0, 3, 6) for bc in (0, 3, 6)]
    return all(sorted(x) == list("123456789") for x in rows + cols + boxes)


erg = {"stufe": a.stufe, "ladezeit_s": round(ladezeit, 2),
       "vram_nach_laden_MB": round(torch.cuda.memory_allocated() / 2**20, 1), "saetze": {}}
selbstprobe()
erg["gpu_frei_MB_start"] = round(torch.cuda.mem_get_info()[0] / 2**20)
# Aufwaermen + Batch-1-Zeit
items0, _ = lade(a.satz[0])
gen(items0[:1])
torch.cuda.synchronize()
t = time.time()
for it in items0[:20]:
    gen([it])
torch.cuda.synchronize()
erg["ms_je_brett_batch1"] = round(1000 * (time.time() - t) / 20, 1)

for pfad in a.satz:
    items, refs = lade(pfad)
    hyps = []
    torch.cuda.synchronize()
    t = time.time()
    for s in range(0, len(items), a.bs):
        hyps += gen(items[s:s + a.bs])
    torch.cuda.synchronize()
    dauer = time.time() - t
    n = len(items)
    cell = sum(sum(x == y for x, y in zip(h.replace("|", ""), r.replace("|", ""))) / 81 for h, r in zip(hyps, refs)) / n
    erg["saetze"][os.path.basename(os.path.dirname(pfad)) + "/" + os.path.basename(pfad)] = {
        "n": n, "geloest_%": round(100 * sum(h == r for h, r in zip(hyps, refs)) / n, 2),
        "zellen_%": round(100 * cell, 2), "gueltig_%": round(100 * sum(gueltig(h) for h in hyps) / n, 2),
        "ms_je_brett_batch": round(1000 * dauer / n, 2), "beispiel": hyps[0], "beispiel_ref": refs[0]}
    print(json.dumps(erg["saetze"]), flush=True)
    with open(a.aus.replace(".json", "") + "_" + os.path.basename(pfad).split(".")[0] + "_" +
              os.path.basename(os.path.dirname(pfad)) + "_roh.jsonl", "w") as f:
        for k, (h, r) in enumerate(zip(hyps, refs)):
            f.write(json.dumps({"k": k, "geloest": h == r, "hyp": h}) + "\n")
erg["vram_spitze_MB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
json.dump(erg, open(a.aus, "w"), indent=1)
print(json.dumps(erg, indent=1))
