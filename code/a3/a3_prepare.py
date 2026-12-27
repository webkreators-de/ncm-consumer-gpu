"""A3 step 1: WebNLG-de (enriched, v1.5) -> placeholder pairs + compact vocabulary (Qwen3 tokenizer).

Writes data.pkl: vocabulary, training pairs (facts -> one German template sentence), dev entries with all
references. Only templates that contain exactly the entry's placeholders are kept ("faithful" references).
WebNLG-de is CC BY-NC-SA 4.0: do not redistribute data.pkl or anything trained on it.

  python a3_prepare.py <webnlg/data/v1.5/de> <out.pkl>

(Key names inside the pickle are kept from our first, German-language run so that older files stay readable:
 groesse = size, tripel = triples, vorlagen = templates, vorspann = linearised facts, unvollst = incomplete.)
"""
import os, sys, glob, re, pickle, collections
import xml.etree.ElementTree as ET
from transformers import AutoTokenizer

SRC, OUT = sys.argv[1], sys.argv[2]
TAG = re.compile(r"\b(?:AGENT|PATIENT|BRIDGE)-\d+\b")
P_MAX, L_MAX = 96, 64            # facts (prefix) length, canvas length incl. EOS


def load(split):
    out = []
    for f in sorted(glob.glob(f"{SRC}/{split}/*triples/*.xml")):
        for e in ET.parse(f).getroot().iter("entry"):
            emap = {}
            for ent in e.iter("entity"):
                t, name = [x.strip() for x in ent.text.split("|", 1)]
                emap[name] = t
            trip = []
            for mt in e.find("modifiedtripleset").iter("mtriple"):
                s, p, o = [x.strip() for x in mt.text.split("|")]
                trip.append((emap.get(s, s), p, emap.get(o, o)))
            tags = sorted({x for t in trip for x in (t[0], t[2]) if TAG.fullmatch(x)})
            templates = []
            for lex in e.iter("lex"):
                tp = lex.find("template")
                if tp is not None and tp.text and tp.text.strip():
                    templates.append(" ".join(tp.text.split()))
            out.append(dict(eid=f"{split}/{os.path.basename(f)}/{e.get('eid')}", kat=e.get("category"),
                            groesse=int(e.get("size")), tripel=trip, tags=tags, emap={v: k for k, v in emap.items()},
                            vorlagen=templates,
                            unvollst=any(not TAG.fullmatch(x) for t in trip for x in (t[0], t[2]))))
    return out


def linearise(trip):
    return " ; ".join(f"{s} | {p} | {o}" for s, p, o in trip)


def faithful(v, tags):
    return sorted(set(TAG.findall(v))) == tags


tr, dv = load("train"), load("dev")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
stat = collections.Counter()
pairs, dev = [], []
for e in tr:
    pv = tok(linearise(e["tripel"]))["input_ids"]
    for v in e["vorlagen"]:
        stat["train_templates"] += 1
        if not faithful(v, e["tags"]):
            stat["train_unfaithful_dropped"] += 1; continue
        target = tok(v)["input_ids"]
        if len(pv) > P_MAX or len(target) > L_MAX - 1:
            stat["train_too_long"] += 1; continue
        pairs.append((pv, target, e["eid"]))
for e in dv:
    pv = tok(linearise(e["tripel"]))["input_ids"]
    refs = [v for v in e["vorlagen"] if faithful(v, e["tags"])]
    stat["dev_entries"] += 1
    if not refs:
        stat["dev_without_faithful_ref"] += 1; continue
    if len(pv) > P_MAX:
        stat["dev_prefix_too_long"] += 1; continue
    dev.append(dict(e, vorspann_ids=pv, refs=refs, vorspann=linearise(e["tripel"])))

# compact vocabulary: all Qwen token ids used by training pairs and dev inputs (dev references are NOT added)
count = collections.Counter(t for p, z, _ in pairs for t in p + z)
for d in dev:
    count.update(d["vorspann_ids"])
SPECIAL = ["<pad>", "<eos>", "<unk>"]
vocab = SPECIAL + [t for t, _ in count.most_common()]
stat.update(vocab=len(vocab), train_pairs=len(pairs), dev_usable=len(dev))
print(dict(stat))
pickle.dump(dict(vocab_qwen=vocab, spez=SPECIAL, train=pairs, dev=dev, train_eintraege=tr, stat=dict(stat),
                 P_MAX=P_MAX, L_MAX=L_MAX), open(OUT, "wb"))
